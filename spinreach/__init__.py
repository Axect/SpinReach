"""SpinReach: autoregressive PyTorch models for discrete spin lattices."""

from .lattice import Lattice, bonds, geometry, order, spans
from .models import LatticeGPT, WindowMLP
from .config import RunConfig
from .checkpoint import load_model, save_model
from .physics import ess_fraction, mixed_difference, variational_loss, evaluate
from .splus import SPlus, ExpHyperbolicLR
from .training import preflight, train

__all__ = [
    "Lattice",
    "LatticeGPT",
    "WindowMLP",
    "RunConfig",
    "bonds",
    "geometry",
    "order",
    "spans",
    "load_model",
    "save_model",
    "ess_fraction",
    "mixed_difference",
    "variational_loss",
    "preflight",
    "train",
    "SPlus",
    "ExpHyperbolicLR",
    "evaluate",
]
