"""Matched 4³ periodic Ising comparison. No trained outputs are bundled."""

import json
from importlib.resources import files
from math import log

import numpy as np
import torch

from .checkpoint import load_model
from .lattice import Lattice, spans
from .models import LatticeGPT
from .physics import ess_fraction, mixed_difference

BETA_C = 0.221654626
BETAS = (0.1, 0.15, 0.18, 0.2, BETA_C, 0.25, 0.3, 0.4)


def pearson(beta):
    """Pinned log Z and energy/site from Pearson, Phys. Rev. B 26, 6285 (1982), Table II."""
    half = json.loads(files("spinreach").joinpath("pearson.json").read_text())
    counts = half + half[-2::-1]
    if sum(counts) != 2**64:
        raise ValueError("invalid density of states")
    energies = 4 * np.arange(len(counts)) - 192
    terms = np.asarray(counts, float) * np.exp(-beta * energies)
    return log(terms.sum() / 2), terms @ energies / terms.sum() / 64


def summarize(beta, energy, logq):
    logz, reference = pearson(beta)
    action = logq.double() + beta * energy.double()
    return dict(
        beta=beta,
        ess=ess_fraction(-action).item(),
        reverse_kl=action.mean().item() + logz,
        kl_se=action.std().item() / len(action) ** 0.5,
        energy_per_site=energy.double().mean().item() / 64,
        exact_energy_per_site=reference,
    )


def check_pair(below, threshold):
    expected = Lattice(4, system="ising3d", order="kr")
    for model, width in ((below, 22), (threshold, 23)):
        lat = model.lattice
        if not (
            isinstance(model, LatticeGPT)
            and not model.legacy
            and lat.system == expected.system
            and lat.L == 4
            and lat.boundary == "periodic"
            and np.array_equal(lat.perm, expected.perm)
            and model.width == width
            and model.depth == 1
            and model.hidden_dim == 192
            and model.heads == 6
        ):
            raise ValueError(
                f"expected periodic 4³ KR LatticeGPT, depth 1, hidden_dim 192, heads 6, width {width}"
            )


def bond_diagnostic(model, backgrounds):
    """Test every free bond with the same 16 configurations, then compare to geometry."""
    lat = model.lattice
    edges = lat.edges[(lat.edges != lat.perm[0]).all(1)]
    rho = torch.stack(
        [mixed_difference(model, backgrounds, BETA_C, tuple(e)).abs().max() for e in edges]
    ) / (4 * BETA_C)
    if not torch.isfinite(rho).all():
        raise ValueError("nonfinite interaction contrast")
    values = rho.cpu().numpy()
    lost = values <= 1e-3
    predicted = spans(lat.perm, edges) > model.reach
    return dict(
        bonds=len(edges),
        missing=edges[lost].tolist(),
        predicted=edges[predicted].tolist(),
        matches_geometry=bool(np.array_equal(lost, predicted)),
        min_within=float(values[~predicted].min()),
        max_beyond=float(values[predicted].max()) if predicted.any() else None,
    )


@torch.inference_mode()
def compare(below, threshold, *, device="cpu", count=65536, seed=12345, training_seed=125):
    """Compare portable exports, resetting the same independent generator per model and beta."""
    if count < 2:
        raise ValueError("at least two draws per beta required")
    models = [load_model(path, device=device) for path in (below, threshold)]
    check_pair(*models)
    rng = torch.Generator(device=device)
    results = {}
    for model in models:
        grid = []
        for beta in BETAS:
            rng.manual_seed(seed)
            energies, logq = [], []
            for i in range(0, count, 8192):
                x = model.sample(min(8192, count - i), beta, generator=rng)
                energies.append(model.energy(x))
                logq.extend(model(chunk, beta) for chunk in x.split(1024))
            grid.append(summarize(beta, torch.cat(energies), torch.cat(logq)))
        backgrounds = model.sample(
            16, BETA_C, generator=rng.manual_seed(2026102800 + training_seed)
        )
        results[model.reach] = dict(grid=grid, presence=bond_diagnostic(model, backgrounds))
    return dict(
        samples_per_beta=count,
        draw_seed=seed,
        probe_seed=2026102800 + training_seed,
        models=results,
    )
