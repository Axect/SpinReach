# SpinReach

[![arXiv:2612.40083](https://img.shields.io/badge/arXiv-2612.40083-b31b1b.svg)](https://arxiv.org/abs/2612.40083) [![Interactive Blog](https://img.shields.io/badge/Interactive-Blog-0077B6.svg)](https://axect.github.io/posts/neural-sampler/)

**How many past spins does a neural sampler need?** On the same periodic 16 × 16 lattice, the answer can be **240 or 31**. Only the generation order changes.

SpinReach is a PyTorch library for autoregressive sampling on **Ising, Potts and clock** lattices. Find the required window before training, learn directly from a Hamiltonian, and measure which interactions survive.

[Quick start](#quick-start) · [Python API](API.md) · [Research guide](GUIDE.md) · [Optuna](GUIDE.md#hyperparameter-search) · [Rust monitor](#watch-a-run)

![The same 16 by 16 lattice in three generation orders. At reach 31, raster leaves 15 free bonds out of reach, folded-row leaves 223, and folded-shell leaves none.](assets/orders.svg)

Read the colors from light to dark. $R$ is the longest gap, in generation steps, between directly interacting spins. In raster order, the first and last rows are neighbors across the periodic boundary but **240 steps apart**. Folded-shell order brings every interacting pair within 31 steps.

## What does a shorter window buy you?

![Measured sampling time per site and peak allocated GPU memory versus lattice side length. At 128 by 128, folded-shell is 15 times faster and uses one thirty-fourth of the memory of raster.](assets/sampling-cost.svg)

At **128 × 128**, the shortest covering window shrinks from **16,256 to 255**. With fewer cached keys and values to read at each step, sampling a batch of 1,024 configurations took **4.07 s instead of 60.62 s**. Peak allocated memory fell from **22.8 to 0.67 GiB**.

*[Paper benchmark](#research-and-license), not a timing of this package. Untrained one-layer models, FP32, one RTX 5090, each order at its own threshold. [Measurement protocol](GUIDE.md#how-much-faster-can-sampling-get)*

## What if you cut just one more spin?

For folded-shell order on a 16 × 16 periodic square, shortening the reach from 31 to 30 puts **28 bonds** out of reach. The drop in normalized effective sample size (ESS) appears in all three spin systems.

![Three paired seeds per system. Mean normalized ESS at reach 30 versus 31 is 0.146 versus 0.992 for Ising, 0.048 versus 0.973 for Potts, and 0.023 versus 0.965 for clock.](assets/threshold.svg)

*Each line pairs models by base seed. Numbers are three-seed means. The [study](#research-and-license) evaluates Ising and Potts at their critical temperatures and clock at T = 0.89. For clock, each point is the lower-validation-loss run of two. [Seed selection and evaluation](GUIDE.md#one-step-across-the-threshold)*

**The rule:** let $R(\pi)$ be the longest direct interaction span in generation order $\pi$. Assume a finite lattice, finite spin states and finite pairwise energies. Each bond must genuinely couple its endpoints: its energy cannot be a sum of two single-spin terms. At any finite positive temperature, an exact factorization using only the last $r$ spins exists **if and only if** $r \ge R(\pi)$. This is a geometric threshold, not a guarantee of successful training. [Why the rule works](GUIDE.md#what-the-figures-measure)

## Quick start

From the source checkout with Python 3.10+ and a suitable PyTorch build:

```sh
python -m pip install .
spinreach geometry 16 --order folded-shell
# {"R": 31, "frontier": 31, "longest": 28}
```

Find the affected bonds on CPU, without weights or training data:

```python
from spinreach import Lattice, LatticeGPT, spans

lat = Lattice(16, order="folded-shell")
free = lat.edges[(lat.edges != lat.perm[0]).all(axis=1)]
print(free[spans(lat.perm, free) > 30])  # 28 pairs of raster indices

model = LatticeGPT(lat, depth=2)  # picks the smallest covering width
print(model.width, model.reach)   # 16 31
```

Train a small CPU example with **SPlus + ExpHyperbolicLR** (or add `--recipe adamw` for AdamW + cosine):

```sh
spinreach preflight configs/ising.yaml
spinreach train configs/ising.yaml --output runs/ising
spinreach sample runs/ising/42/model.pt --beta 0.44 --count 128 --output spins.npy
```

[Configure and resume training](GUIDE.md#pick-a-training-recipe) · [Estimate observables](API.md#evaluate-observables) · [Write a custom loop](API.md#write-your-own-loop)

## Watch a run

```sh
cargo install --locked --path tools/monitor
spinreach monitor runs/ising/42
```

![SpinReach terminal monitor with training and validation loss, learning rate and gradient norm from a recorded run.](assets/monitor.png)

The optional Rust monitor reads local training logs and Optuna studies. The preview shows the 1,000-epoch 3D Ising run at reach 23. Training loss averages over adaptively drawn temperatures, so it need not decrease or track fixed-grid validation loss. [Explore a search](GUIDE.md#rust-terminal-monitor) or [repeat the 3D Ising check](GUIDE.md#reproduce-the-3d-ising-comparison) against an exact partition function.

## Research and license

The sampling and ESS figures summarize results from Tae-Geun Kim-Morgen, Lingxiao Wang and Guo-Liang Ma, [*Geometric Memory Thresholds and Hidden Bias in Learning Equilibrium States*](https://arxiv.org/abs/2612.40083), arXiv:2612.40083 (2026). See the [research guide](GUIDE.md) for the experiments, conventions and algorithm references.

SpinReach builds on [Axect’s PyTorch Template](https://github.com/Axect/pytorch_template). Its YAML configuration, preflight checks and Optuna workflow follow the template's design, rewritten for on-policy spin sampling. The Rust terminal monitor and predicted-final-loss pruning rule are adapted from its code. The template is not a runtime dependency.

[Software citation](CITATION.cff) · [MIT license](LICENSE) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
