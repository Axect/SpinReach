"""An on-policy run has a physical target instead of a dataset loader."""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path

from .lattice import Lattice
from .models import LatticeGPT, Sampler, WindowMLP, validate_dimensions
from .splus import INTERVALS, validation_grid


@dataclass(frozen=True)
class RunConfig:
    data: Lattice
    net: str = "LatticeGPT"
    width: int | None = None
    depth: int = 1
    betas: tuple[float, ...] | None = None
    batch_size: int = 64
    epochs: int = 100
    steps_per_epoch: int = 16
    lr: float | None = None
    alpha: float | None = None
    seeds: tuple[int, ...] = (42,)
    device: str = "cpu"
    wandb: bool = False
    recipe: str = "splus"
    hidden_dim: int | None = None
    heads: int | None = None
    rng_mode: str = "split"

    def __post_init__(self):
        if isinstance(self.data, dict):
            object.__setattr__(self, "data", Lattice(**self.data))
        if not isinstance(self.data, Lattice):
            raise ValueError("data must describe a lattice")
        if self.rng_mode not in ("split", "shared"):
            raise ValueError("rng_mode must be split or shared")
        if self.recipe not in ("adamw", "splus"):
            raise ValueError("recipe must be adamw or splus")
        paper = self.recipe == "splus"
        if self.betas is None:
            object.__setattr__(self, "betas", validation_grid(self.data.system))
        if self.lr is None:
            object.__setattr__(self, "lr", 0.4 if paper else 0.001)
        if self.alpha is None:
            object.__setattr__(
                self, "alpha", (0.01 if self.data.q == 2 else 0.05) if paper else 0.0
            )
        for name in ("seeds", "betas"):
            items = getattr(self, name)
            if not isinstance(items, (tuple, list)) or not items:
                raise ValueError(f"{name} must be a nonempty sequence")
            object.__setattr__(self, name, tuple(items))
        self.validate_semantics()

    def validate_semantics(self):
        if self.net not in ("LatticeGPT", "WindowMLP"):
            raise ValueError("net must be LatticeGPT or WindowMLP")
        if self.hidden_dim is None:
            object.__setattr__(self, "hidden_dim", 512 if self.net == "WindowMLP" else 192)
        if self.net == "LatticeGPT" and self.heads is None:
            object.__setattr__(self, "heads", 6)
        if self.net == "WindowMLP" and self.heads is not None:
            raise ValueError("heads controls attention only")
        validate_dimensions(self.hidden_dim, self.heads)
        if self.net == "WindowMLP" and self.depth != 1:
            raise ValueError("depth controls attention only")
        if (
            any(
                type(n) is not int or n < 1
                for n in (self.batch_size, self.epochs, self.steps_per_epoch, self.depth)
            )
            or self.batch_size < 2
        ):
            raise ValueError("positive integer counts required; batch_size >= 2")
        if self.width is not None and (
            type(self.width) is not int or not 1 <= self.width <= self.data.n_sites
        ):
            raise ValueError("width must be in [1, number of sites]")
        if (
            self.betas is None
            or self.lr is None
            or any(
                type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                for x in (*self.betas, self.lr)
            )
        ):
            raise ValueError("betas and lr must be positive finite numbers")
        if (
            self.alpha is None
            or type(self.alpha) not in (int, float)
            or not math.isfinite(self.alpha)
            or self.alpha < 0
        ):
            raise ValueError("alpha must be finite and nonnegative")
        if any(type(s) is not int or not 0 <= s < 2**63 for s in self.seeds) or len(
            set(self.seeds)
        ) != len(self.seeds):
            raise ValueError("use unique nonnegative integer seeds below 2**63")
        if type(self.wandb) is not bool:
            raise ValueError("wandb must be a boolean")
        if not isinstance(self.device, str) or not (
            self.device in ("cpu", "cuda")
            or (self.device.startswith("cuda:") and self.device[5:].isdigit())
        ):
            raise ValueError("device must be cpu, cuda or cuda:N")

    @classmethod
    def from_yaml(cls, path, *, recipe=None, lr=None, width=None, device=None):
        import yaml

        data = yaml.safe_load(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError("expected a YAML mapping")
        if device is not None:
            data["device"] = device
        if width is not None:
            data["width"] = width
        cfg = cls(**data)
        return cfg.with_recipe(cfg.recipe if recipe is None else recipe, lr=lr)

    def with_recipe(self, recipe: str, *, lr=None, alpha=None):
        """Keep the physical grid, resetting optimizer-specific defaults when switching."""
        if recipe == self.recipe:
            if lr is None and alpha is None:
                return self
            lr = self.lr if lr is None else lr
            alpha = self.alpha if alpha is None else alpha
        return replace(self, recipe=recipe, lr=lr, alpha=alpha)

    @property
    def training_beta_range(self):
        if self.recipe == "splus":
            return INTERVALS[self.data.system]
        assert self.betas is not None
        return min(self.betas), max(self.betas)

    @property
    def optimizer_name(self):
        return "SPlus" if self.recipe == "splus" else "AdamW"

    @property
    def scheduler_name(self):
        return "ExpHyperbolicLR" if self.recipe == "splus" else "CosineAnnealingLR"

    @property
    def fingerprint(self):
        fields = asdict(self)
        if self.rng_mode == "shared":
            fields.pop("rng_mode")
        if self.hidden_dim == (512 if self.net == "WindowMLP" else 192):
            fields.pop("hidden_dim")
        if self.heads in (None, 6):
            fields.pop("heads")
        # Existing AdamW checkpoints predate the optional recipe field.
        if self.recipe == "adamw":
            fields.pop("recipe")
        payload = json.dumps(fields, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    def model(self) -> Sampler:
        assert self.hidden_dim is not None
        if self.net == "WindowMLP":
            return WindowMLP(self.data, width=self.width, hidden_dim=self.hidden_dim)
        assert self.heads is not None
        return LatticeGPT(
            self.data,
            width=self.width,
            depth=self.depth,
            hidden_dim=self.hidden_dim,
            heads=self.heads,
        )
