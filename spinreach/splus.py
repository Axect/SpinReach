"""SPlus (Frans, Levine & Abbeel, doi:10.52202/085713-5790) and the exponential
HyperbolicLR schedule (Kim, arXiv:2407.15200) for temperature-conditioned spin models.
"""

import math
from collections.abc import Callable
from typing import overload
import numpy as np
import torch

from .physics import NonFiniteTraining, checked_grad_norm, validation_ess, hamiltonian, score

INTERVALS = {
    "ising2d": (0.1, 2.0),
    "ising3d": (0.1, 0.5),
    "potts3": (0.6, 3.0),
    "clock12": (0.5, 3.0),
}


def validation_grid(system):
    grid = np.geomspace(*INTERVALS[system], 8).tolist()
    if system == "ising3d":
        grid.extend((0.2225, 0.23))
    return tuple(grid)


def rate(epoch, total, legacy=False, *, initial=None):
    """Exponential hyperbolic schedule with upper bound 1.1 times the horizon."""
    start, floor = (0.2, 1e-5) if legacy else (0.4, 0.01)
    t = epoch / total
    factor = (start / floor) ** ((math.sqrt((1 - t) * (1.2 - t)) - math.sqrt(1.2)) / 1.1)
    return (start if initial is None else initial) * factor


class ExpHyperbolicLR(torch.optim.lr_scheduler.LRScheduler):
    """Exponential hyperbolic decay, stepped after each completed epoch."""

    def __init__(self, optimizer, total_epochs: int, last_epoch: int = -1):
        if type(total_epochs) is not int or total_epochs < 1:
            raise ValueError("total_epochs must be a positive integer")
        self.total_epochs = total_epochs
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        return [
            rate(min(self.last_epoch, self.total_epochs), self.total_epochs, initial=base)
            for base in self.base_lrs
        ]


class SPlus(torch.optim.Optimizer):
    """Take the sign of momentum in lagged gradient covariance eigenbases."""

    def __init__(self, parameters, lr=0.4, eps=1e-10):
        if not all(math.isfinite(v) and v > 0 for v in (lr, eps)):
            raise ValueError("lr and eps must be positive finite values")
        super().__init__(parameters, {"lr": lr, "eps": eps, "updates": 0})

    @staticmethod
    def _basis(cov, eps):
        for shift in (eps, 1e-6, 1e-4, 1e-2):
            regular = cov.clone()
            regular.diagonal().add_(shift)
            try:
                return torch.linalg.eigh(regular).eigenvectors
            except RuntimeError as error:
                if shift == 1e-2 or "converge" not in str(error):
                    raise
        raise RuntimeError("eigenbasis unavailable")

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            group["updates"] += 1
            step = group["updates"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                    state["axes"] = {
                        i: [p.new_zeros(n, n), torch.eye(n, device=p.device, dtype=p.dtype)]
                        for i, n in enumerate(p.shape)
                        if p.ndim == 2 and n < 10000
                    }
                axes = state["axes"]
                u = state["momentum"].lerp_(g, 0.1)
                for i, (_, basis) in axes.items():
                    u = u @ basis if i else basis.T @ u
                u = u.sign()
                for i, (cov, basis) in axes.items():
                    u = u @ basis.T if i else basis @ u
                    side = g.T if i else g
                    cov.lerp_(side @ side.T, 0.001)
                    if step == 1 or step % 100 == 0:
                        axes[i][1] = self._basis(cov, group["eps"])
                eta = group["lr"] * (
                    2 / sum(p.shape) if p.ndim == 2 and max(p.shape) <= 10000 else 0.001
                )
                p.add_(u, alpha=-eta)
                p.mul_(1 - 0.01 * eta)
        return loss


class AdaptiveSchedule:
    """Draw eight log-spaced-bin temperatures per update. Persist the variance history."""

    def __init__(self, system, device, legacy=False):
        self.legacy = legacy
        self.variance = torch.ones(32 if legacy else 64, device=device)
        self.lo, hi = INTERVALS[system]
        self.slope = math.log(hi / self.lo) / len(self.variance)

    def state_dict(self):
        # Epoch and total horizon live in the enclosing checkpoint and config.
        return {"variance": self.variance}

    def load_state_dict(self, state):
        self.variance.copy_(state["variance"])

    def _within_bins(self, slots, offset):
        # FP32 addition can round the last coordinate to len(variance).
        return self.lo * torch.exp(self.slope * (slots + offset)), slots

    def draw(self, epoch, generator=None):
        device = self.variance.device
        if epoch < 20:
            coordinate = len(self.variance) * torch.rand(8, device=device, generator=generator)
            return self.lo * torch.exp(self.slope * coordinate), coordinate.long()
        prob = (self.variance + 1e-6) ** (1 if self.legacy else 2)
        if not torch.isfinite(prob).all():
            raise NonFiniteTraining("nonfinite temperature weights")
        slots = torch.multinomial(prob, 8, replacement=True, generator=generator)
        return self._within_bins(slots, torch.rand(8, device=device, generator=generator))

    def observe(self, slots, variances):
        # Duplicate bins update sequentially, not by a last-write-wins scatter.
        for slot, value in zip(slots.tolist(), variances):
            self.variance[slot].lerp_(value, 0.05)


def epoch_step(
    model,
    optimizer,
    schedule,
    epoch,
    total,
    initial,
    batch,
    steps,
    alpha,
    grid,
    *,
    train_rng=None,
    val_rng=None,
    lr_scheduler=None,
):
    """One adaptive epoch. Sum the eight score gradients before clipping once."""
    if lr_scheduler is None:
        optimizer.param_groups[0]["lr"] = rate(epoch, total, schedule.legacy, initial=initial)
    lr = optimizer.param_groups[0]["lr"]
    device = grid.device
    q = model.lattice.q
    peak = torch.zeros((), device=device)
    action = torch.zeros_like(peak)
    model.train()
    for _ in range(steps):
        beta, slots = schedule.draw(epoch, train_rng)
        x = model.sample(8 * batch, beta.repeat_interleave(batch), generator=train_rng)
        h = hamiltonian(x, model.edges, q)
        model.zero_grad(set_to_none=True)
        variances = []
        for b, s, e in zip(beta, x.split(batch), h.split(batch)):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lp = model.log_prob(s, b)
                loss, var = score(lp, e, b, alpha)
                action += (lp.detach() + b * e).mean()
            loss.backward()
            variances.append(var)
        schedule.observe(slots, variances)
        norm = checked_grad_norm(model)
        peak = torch.maximum(peak, norm)
        optimizer.step()
    if lr_scheduler is not None:
        lr_scheduler.step()
    model.eval()
    with torch.no_grad():
        expanded = grid.repeat_interleave(batch)
        x = model.sample(len(grid) * batch, expanded, generator=val_rng)
        h = hamiltonian(x, model.edges, q)
        lp = torch.cat([model.log_prob(s, b) for s, b in zip(x.split(batch), grid)])
        val = (lp + expanded * h).mean()
        ess = validation_ess((lp.double() + expanded.double() * h).reshape(len(grid), batch))
    return dict(
        lr=lr,
        train_loss=action.item() / (8 * steps),
        val_loss=val.item(),
        ess=ess.mean().item(),
        max_grad_norm=peak.item(),
    )
