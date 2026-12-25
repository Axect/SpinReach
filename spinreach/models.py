"""Physical spins in raster order externally, token IDs in scan order internally."""

import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator

import torch
from torch import nn
from torch.nn import functional as F
from .lattice import Lattice
from .physics import NonFiniteTraining, hamiltonian


def temperature():
    return nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, 64))


class Adaptive(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(64, 2 * hidden)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, c):
        gain, shift = self.proj(c).chunk(2, -1)
        return self.norm(x) * (1 + gain) + shift


class Layer(nn.Module):
    def __init__(self, normalized, hidden, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.adaln1 = Adaptive(hidden)
        self.W_q, self.W_k, self.W_v, self.W_o = (nn.Linear(hidden, hidden) for _ in range(4))
        if normalized:
            self.q_norm, self.k_norm = nn.RMSNorm(self.head_dim), nn.RMSNorm(self.head_dim)
            self.qk_log_scale = nn.Parameter(torch.full((heads, 1, 1), math.log(self.head_dim) / 2))
        self.adaln2 = Adaptive(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, 4 * hidden), nn.GELU(), nn.Linear(4 * hidden, hidden)
        )

    def forward(self, x, c, bias, cache=None, step=0):
        y = self.adaln1(x, c)
        q, k, v = (
            p(y).unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
            for p in (self.W_q, self.W_k, self.W_v)
        )
        if hasattr(self, "q_norm"):
            q = self.q_norm(q) * (self.qk_log_scale.exp() / math.sqrt(self.head_dim))
            k = self.k_norm(k)
        if cache is not None:
            slot = step % cache.size(3)
            cache[0, :, :, slot] = k.squeeze(2)
            cache[1, :, :, slot] = v.squeeze(2)
            k, v = cache[:, :, :, : step + 1].unbind()
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.W_o(att.transpose(1, 2).flatten(2))
        return x + self.ffn(self.adaln2(x, c))


def validate_dimensions(hidden, heads):
    if type(hidden) is not int or hidden < 1:
        raise ValueError("hidden_dim must be a positive integer")
    if heads is not None and (type(heads) is not int or heads < 1 or hidden % heads):
        raise ValueError("heads must be positive and divide hidden_dim")


def _ising_probability(z, finite):
    finite.logical_and_(torch.isfinite(z).all())
    return torch.sigmoid(z[:, 1] - z[:, 0])


class Sampler(nn.Module, ABC):
    pos_embed: nn.Parameter
    scan_perm: torch.Tensor
    scan_inv_perm: torch.Tensor
    temp_mlp: nn.Sequential
    training_beta_range: tuple[float, float] | None = None

    @abstractmethod
    def full(self, x, c) -> torch.Tensor:
        """Return unscaled logits for all scan positions."""

    @abstractmethod
    def decode(self, x, c) -> Iterator[tuple[int, torch.Tensor]]:
        """Yield unscaled next-state logits, consuming the prefix in x."""

    edges: torch.Tensor

    def __init__(self, lattice: Lattice, width: int | None, depth: int, hidden: int, heads=None):
        super().__init__()
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        if width is None:
            width = 1 + math.ceil((lattice.threshold - 1) / depth)
        if type(width) is not int or not 1 <= width <= lattice.n_sites:
            raise ValueError("width must be between 1 and the number of sites")
        validate_dimensions(hidden, heads)
        self.hidden_dim = hidden
        self.lattice = lattice
        self.width = width
        self.depth = depth
        self.register_buffer("edges", torch.tensor(lattice.edges.T), persistent=False)
        self.register_buffer("scan_perm", torch.tensor(lattice.perm))
        self.register_buffer("scan_inv_perm", self.scan_perm.argsort())

    def load(self, path):
        state = torch.load(path, weights_only=True, map_location="cpu")
        for k in ("scan_perm", "scan_inv_perm"):
            if not torch.equal(state[k], getattr(self, k).cpu()):
                raise ValueError(f"wrong generation order: {k}")
        self.load_state_dict(state, strict=True)
        self.training_beta_range = None
        return self.eval()

    @property
    def reach(self) -> int:
        return 1 + self.depth * (self.width - 1)

    def _flat(self, spins: torch.Tensor):
        if spins.ndim < 2 or tuple(spins.shape[1:]) not in (
            (self.lattice.n_sites,),
            (self.lattice.L,) * self.lattice.dim,
        ):
            raise ValueError("expected a batch of flat or lattice-shaped configurations")
        x = spins.flatten(1)
        q = self.lattice.q
        valid = (x.abs() == 1) if q == 2 else ((x >= 0) & (x < q) & (x == x.long()))
        if not bool(valid.all()):
            raise ValueError("invalid physical spin value")
        return x.long()

    def energy(self, spins: torch.Tensor) -> torch.Tensor:
        """Return the physical Hamiltonian, including every bond to the fixed spin."""
        return hamiltonian(self._flat(spins), self.edges, self.lattice.q)

    def _beta(self, beta, n):
        b = torch.as_tensor(beta, device=self.scan_perm.device, dtype=self.pos_embed.dtype)
        if b.ndim > 1 or b.numel() not in (1, n) or not bool((torch.isfinite(b) & (b > 0)).all()):
            raise ValueError("beta must be positive and finite, scalar or one value per sample")
        if self.training_beta_range is not None:
            lo, hi = self.training_beta_range
            if bool(((b < lo) | (b > hi)).any()):
                warnings.warn(
                    f"beta outside the training range [{lo}, {hi}]; extrapolating",
                    UserWarning,
                    stacklevel=3,
                )
        return b.reshape(-1, 1, 1)

    def forward(self, spins: torch.Tensor, beta) -> torch.Tensor:
        """Differentiable log probability of each full configuration under the pinned law."""
        x = self._flat(spins)[:, self.scan_perm]
        if self.lattice.q == 2:
            x = (x + 1) // 2
        beta = self._beta(beta, len(x))
        logits = self.full(x, self.temp_mlp(1 / beta)) * beta.clamp(0.1, 2)
        lp = logits[:, 1:].log_softmax(-1).gather(-1, x[:, 1:, None]).squeeze(-1).sum(1)
        return lp.masked_fill(x[:, 0] != int(self.lattice.q == 2), -torch.inf)

    def log_prob(self, spins: torch.Tensor, beta) -> torch.Tensor:
        return self(spins, beta)

    @torch.no_grad()
    def sample(self, n: int, beta, *, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw n independent flat configurations from the model, not the exact target."""
        if type(n) is not int or n < 1:
            raise ValueError("n must be a positive integer")
        r = self.lattice
        b = self._beta(beta, n)
        x = self.scan_perm.new_empty(n, len(self.scan_perm))
        x[:, 0] = int(r.q == 2)
        c = self.temp_mlp(1 / b)
        scale = b.clamp(0.1, 2).squeeze(-1)
        # Accumulate on device; a host check per spin would serialize CUDA decode.
        finite = torch.ones((), dtype=torch.bool, device=x.device) if r.q == 2 else None
        for i, z in self.decode(x, c):
            if i:
                z = z * scale
                if r.q == 2:
                    assert finite is not None
                    probability = _ising_probability(z, finite)
                    x[:, i] = torch.rand(n, device=x.device, generator=generator) < probability
                else:
                    probabilities = z.softmax(-1)
                    if not torch.isfinite(probabilities).all():
                        raise NonFiniteTraining("nonfinite categorical probabilities")
                    x[:, i] = torch.multinomial(probabilities, 1, generator=generator).flatten()
        if finite is not None and not finite:
            raise NonFiniteTraining("nonfinite Ising logits")
        x = x[:, self.scan_inv_perm]
        return 2 * x - 1 if r.q == 2 else x


class Backbone(nn.Module):
    def __init__(self, depth, legacy, hidden, heads):
        super().__init__()
        self.blocks = nn.ModuleList(Layer(not legacy, hidden, heads) for _ in range(depth))
        self.final_norm = nn.LayerNorm(hidden)


class LatticeGPT(Sampler):
    _circ_angles: torch.Tensor

    def __init__(
        self,
        lattice: Lattice,
        *,
        width: int | None = None,
        depth: int = 1,
        legacy: bool = False,
        hidden_dim: int = 192,
        heads: int = 6,
    ):
        if heads is None:
            raise ValueError("heads must be a positive integer")
        super().__init__(lattice, width, depth, hidden_dim, heads)
        self.heads = heads
        self.legacy = legacy
        self.tok_embed = nn.Embedding(lattice.q, hidden_dim)
        if lattice.q == 12:
            self.register_buffer("_circ_angles", 2 * torch.pi * torch.arange(12).float() / 12)
            self.circ_proj = nn.Linear(2, hidden_dim)
        self.pos_embed = nn.Parameter(0.02 * torch.randn(lattice.n_sites, hidden_dim))
        self.rel_pos_bias_table = nn.Parameter(
            torch.empty(heads, (lattice.L // 2 + 1) ** lattice.dim)
        )
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)
        self.temp_mlp = temperature()
        self.backbone = Backbone(depth, legacy, hidden_dim, heads)
        self.output_head = nn.Linear(hidden_dim, lattice.q)

    def embedding(self):
        if self.lattice.q == 12:
            a = self._circ_angles
            return self.circ_proj(torch.stack((a.cos(), a.sin()), 1))
        return self.tok_embed.weight

    def bias(self, i, j):
        L = self.lattice.L
        a = self.scan_perm[i]
        b = self.scan_perm[j if self.legacy else (j - 1).clamp_min(0)]
        index = 0
        for power in reversed(range(self.lattice.dim)):
            d = ((a // L**power) % L - (b // L**power) % L).abs()
            index = index * (L // 2 + 1) + torch.minimum(d, L - d)
        return self.rel_pos_bias_table[:, index]

    def head(self, x):
        return self.output_head(self.backbone.final_norm(x))

    def full(self, x, c):
        i = torch.arange(x.size(1), device=x.device)
        gap = i[:, None] - i
        bias = self.bias(i[:, None], i).masked_fill((gap < 0) | (gap >= self.width), -torch.inf)
        h = F.pad(self.embedding()[x[:, :-1]], (0, 0, 1, 0)) + self.pos_embed[: x.size(1)]
        for layer in self.backbone.blocks:
            h = layer(h, c, bias)
        return self.head(h)

    def decode(self, x, c):
        # Ring slots retain physical order in memory. Label each by its latest time.
        w = min(self.width, x.size(1))
        slots = torch.arange(w, device=x.device)
        buffers = self.pos_embed.new_empty(
            self.depth, 2, len(x), self.heads, w, self.hidden_dim // self.heads
        )
        emb = self.embedding()
        for i in range(x.size(1)):
            h = self.pos_embed[i].expand(len(x), 1, -1)
            if i:
                h = h + emb[x[:, i - 1 : i]]
            j = i - (i - slots[: i + 1]) % w
            bias = self.bias(i, j)[:, None, :]
            for layer, cache in zip(self.backbone.blocks, buffers):
                h = layer(h, c, bias, cache, i)
            yield i, self.head(h[:, 0])


class WindowMLP(Sampler):
    def __init__(self, lattice: Lattice, *, width: int | None = None, hidden_dim: int = 512):
        super().__init__(lattice, width, 1, hidden_dim)
        self.w_in = nn.Linear(self.width * (lattice.q + 1), hidden_dim)
        self.pos_embed = nn.Parameter(0.02 * torch.randn(lattice.n_sites, hidden_dim))
        self.temp_mlp = temperature()
        self.cond_in = nn.Linear(64, hidden_dim)
        self.hidden = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim)])
        self.cond_hidden = nn.ModuleList([nn.Linear(64, hidden_dim)])
        self.w_out = nn.Linear(hidden_dim, lattice.q)

    def project(self, windows, pos, c):
        onehot = F.one_hot(windows, self.lattice.q + 1).flatten(-2).to(self.w_in.weight.dtype)
        h = F.gelu(self.w_in(onehot) + pos + self.cond_in(c))
        return self.w_out(F.gelu(self.hidden[0](h) + self.cond_hidden[0](c)))

    def full(self, x, c):
        w = self.width
        windows = F.pad(x[:, :-1], (w, 0), value=self.lattice.q).unfold(1, w, 1)
        return self.project(windows, self.pos_embed[: x.size(1)], c)

    def decode(self, x, c):
        w = self.width
        for i in range(1, x.size(1)):
            past = x[:, max(0, i - w) : i]
            if i < w:
                past = F.pad(past, (w - i, 0), value=self.lattice.q)
            yield i, self.project(past, self.pos_embed[i], c[:, 0])
