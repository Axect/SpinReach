"""Physical energy, importance weighting and the on-policy score gradient."""

import math
from numbers import Integral
import torch


class NonFiniteTraining(FloatingPointError):
    """A divergent numerical trial, not an infrastructure or configuration failure."""


def checked_grad_norm(model, limit=1.0):
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit)
    if not torch.isfinite(norm):
        raise NonFiniteTraining("nonfinite gradient norm")
    return norm


def validation_ess(action):
    if not torch.isfinite(action).all():
        raise NonFiniteTraining("nonfinite validation log weights")
    return ess_fraction(-action)


def hamiltonian(x, edges, q):
    a, b = x[:, edges[0]], x[:, edges[1]]
    if q == 2:
        v = a * b
    elif q == 3:
        v = a == b
    else:
        v = torch.cos((a - b) * (2 * math.pi / q))
    return -v.sum(1, dtype=torch.float32)


def score(logq, h, beta, alpha):
    action = logq.detach() + beta * h
    advantage = (action - action.mean()) * (len(h) / (len(h) - 1))
    return (advantage * logq).mean() + alpha * (h + logq / beta).var(), action.var()


def variational_loss(
    model, spins: torch.Tensor, beta: float, *, alpha: float = 0.0
) -> torch.Tensor:
    """Score surrogate for one on-policy batch at one beta, not a free energy estimate."""
    if len(spins) < 2 or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("need at least two samples and nonnegative finite alpha")
    if not isinstance(beta, (float, int)) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("one positive finite beta is required per batch")
    lp = model(spins, beta)
    if not torch.isfinite(lp).all():
        raise ValueError("nonfinite log probability; check the pinned spin")
    return score(lp, model.energy(spins), beta, alpha)[0]


def ess_fraction(log_weights: torch.Tensor) -> torch.Tensor:
    """Normalized importance ESS over the last dimension, with arbitrary batch axes."""
    if log_weights.ndim == 0 or not log_weights.numel() or not torch.isfinite(log_weights).all():
        raise ValueError("expected finite, nonempty log weights")
    w = log_weights.double().softmax(-1)
    return 1 / (w.size(-1) * w.square().sum(-1))


@torch.no_grad()
def evaluate(model, spins: torch.Tensor, beta: float, *, observables=None, reweight=False):
    """Mean observables on one physical batch. Reweight only fresh draws from this model."""
    if not isinstance(beta, (float, int)) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("provide one positive finite beta")
    x = model._flat(spins)
    if not len(x) or not (x[:, 0] == int(model.lattice.q == 2)).all():
        raise ValueError("expected nonempty pinned configurations")
    energy = hamiltonian(x, model.edges, model.lattice.q).double()
    values = {"energy_per_site": energy / model.lattice.n_sites}
    for name, fn in (observables or {}).items():
        if name in values or name == "ess_fraction":
            raise ValueError(f"reserved observable: {name}")
        value = fn(x)
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != energy.shape
            or value.is_complex()
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"{name} must return one finite real value per configuration")
        values[name] = value.double()
    if not reweight:
        return {name: v.mean() for name, v in values.items()}
    logw = -beta * energy - model(x, beta).double()
    if not torch.isfinite(logw).all():
        raise ValueError("nonfinite importance weights")
    weights = logw.softmax(0)
    result = {name: weights.dot(v) for name, v in values.items()}
    result["ess_fraction"] = 1 / (len(x) * weights.square().sum())
    return result


def mixed_difference(
    model,
    spins: torch.Tensor,
    beta: float,
    pair: tuple[int, int],
    states: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Rectangular log-density contrast at two free raster sites, one per background."""
    a, b = pair
    q = model.lattice.q
    if a == b or not (0 < a < model.lattice.n_sites and 0 < b < model.lattice.n_sites):
        raise ValueError("choose two distinct free sites")
    s, t = states if states is not None else ((1, -1) if q == 2 else (0, q // 2))
    allowed = (-1, 1) if q == 2 else range(q)
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v not in allowed for v in (s, t)):
        raise ValueError("choose valid integer spin states")
    if s == t:
        raise ValueError("contrast states must differ")
    x = model._flat(spins)
    if not (x[:, 0] == int(q == 2)).all():
        raise ValueError("background outside the pinned sector")
    y = x.repeat(4, 1)
    variants = y.view(4, len(x), -1)
    variants[:, :, a] = x.new_tensor([s, t, s, t])[:, None]
    variants[:, :, b] = x.new_tensor([s, t, t, s])[:, None]
    aa, bb, ab, ba = model(y, beta).double().chunk(4)
    return aa + bb - ab - ba
