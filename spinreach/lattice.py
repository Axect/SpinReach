"""Finite spin lattices and contiguous reach geometry."""

from dataclasses import dataclass
from functools import cached_property
import itertools
import numpy as np

ORDERS = ("raster", "zigzag", "diagonal", "hilbert", "folded", "spiral", "morton", "riordan")


def order(L, name, dim=2):
    name = {
        "folded-shell": "spiral",
        "folded-row": "folded",
        "snake": "zigzag",
        "kr": "riordan",
    }.get(name, name)
    if L < 3 or dim not in (2, 3) or name not in ORDERS:
        raise ValueError((L, name, dim))
    if dim == 3 and name not in ("raster", "riordan"):
        raise ValueError("only raster and riordan in 3D")
    if name == "riordan" and L % 2:
        raise ValueError("KR requires even L")
    if name in ("hilbert", "morton") and L & (L - 1):
        raise ValueError("power of two required")
    if name == "hilbert":
        points = [(0, 0)]
        k = 1
        while k < L:
            points = (
                [(x, y) for y, x in points]
                + [(y + k, x) for y, x in points]
                + [(y + k, x + k) for y, x in points]
                + [(k - 1 - x, 2 * k - 1 - y) for y, x in points]
            )
            k *= 2
        return np.array([y * L + x for y, x in points])

    def key(site):
        z = tuple(t if t <= L // 2 else t - L for t in site)
        d = sum(map(abs, z))
        if name == "riordan":
            return (d, *(-int(t > 0) for t in reversed(z)), *(-abs(t) for t in z))
        i, j = site
        if name == "spiral":
            return d, -z[0], -z[1]
        if name == "folded":
            return min(2 * i, 2 * (L - i) - 1), j
        if name == "diagonal":
            return i + j, i
        if name == "zigzag":
            return i, -j if i % 2 else j
        return sum(
            (((i >> b) & 1) * 2 + ((j >> b) & 1)) << (2 * b) for b in range(L.bit_length() - 1)
        )

    if name == "raster":
        return np.arange(L**dim)
    sites = itertools.product(range(L), repeat=dim)
    return np.asarray(np.ravel_multi_index(np.asarray(sorted(sites, key=key)).T, (L,) * dim))


def bonds(L, boundary="periodic", dim=2):
    if L < 3 or dim not in (2, 3) or boundary not in ("open", "periodic", "wrap_h", "wrap_v"):
        raise ValueError((L, boundary, dim))
    if dim == 3 and boundary not in ("open", "periodic"):
        raise ValueError("cubic boundaries must be periodic or open")
    grid = np.arange(L**dim).reshape((L,) * dim)
    parts = []
    for axis in range(dim):
        wrap = boundary == "periodic" or axis == {"wrap_h": dim - 1, "wrap_v": dim - 2}.get(
            boundary
        )
        x = np.moveaxis(grid, axis, 0)
        parts.append(np.stack((x, np.roll(x, -1, 0)), -1)[: L if wrap else L - 1].reshape(-1, 2))
    return np.concatenate(parts)


def spans(perm, edges):
    rank = np.argsort(perm)
    return np.abs(rank[edges[:, 0]] - rank[edges[:, 1]])


def geometry(perm, edges, pinned=False):
    """One active interval per past vertex, not one per crossing edge."""
    rank = np.argsort(perm)
    a, b = np.sort(rank[edges], axis=1).T
    if pinned:
        a, b = a[a != 0], b[a != 0]
    last = np.arange(len(perm))
    np.maximum.at(last, a, b)
    active = np.cumsum(1 - np.bincount(last, minlength=len(perm)))
    R = int((b - a).max(initial=0))
    return dict(R=R, frontier=int(active.max(initial=0)), longest=int(np.sum(b - a == R)))


@dataclass(frozen=True)
class Lattice:
    """Square or cubic lattice. Site zero is pinned in the sampler, not removed from energy."""

    L: int
    system: str = "ising2d"
    order: str = "raster"
    boundary: str = "periodic"

    def __post_init__(self):
        if type(self.L) is not int or self.L < 3:
            raise ValueError("L must be an integer >= 3")
        if self.system not in ("ising2d", "ising3d", "potts3", "clock12"):
            raise ValueError(f"unknown system: {self.system}")
        self.perm
        self.edges

    @property
    def dim(self):
        return 3 if self.system == "ising3d" else 2

    @property
    def q(self):
        return {"potts3": 3, "clock12": 12}.get(self.system, 2)

    @property
    def n_sites(self):
        return self.L**self.dim

    @cached_property
    def perm(self):
        """Generation step to flat raster index."""
        return order(self.L, self.order, self.dim)

    @cached_property
    def edges(self):
        return bonds(self.L, self.boundary, self.dim)

    @cached_property
    def threshold(self):
        """Maximum bond span between free spins."""
        return geometry(self.perm, self.edges, pinned=True)["R"]
