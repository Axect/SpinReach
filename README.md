# SpinReach

**How much of the past does a neural sampler need to represent an equilibrium distribution?**

On a periodic 16 × 16 square lattice, the answer can be **240 spins or 31**. The Hamiltonian is the same. What changes is the order in which the sampler generates the spins.

SpinReach is a PyTorch library for designing and testing autoregressive samplers for Ising, Potts and clock systems. Compute the required reach before training, train directly from a Hamiltonian, and probe the interactions learned by the model.

[Quick start](#install-from-source) · [Python API](API.md) · [Training](#train-and-use-a-model) · [Optuna](#hyperparameter-search) · [Rust monitor](#rust-terminal-monitor) · [3D worked example](#reproduce-the-3d-ising-comparison)

## Same lattice, same reach. Which interactions survive?

![Generation steps on the same periodic 16 by 16 lattice. At reach 31, raster leaves 15 bonds out of reach, folded-row leaves 223, and folded-shell leaves none.](assets/orders.svg)

In raster order, spins in the first and last rows are neighbors across the periodic boundary, yet the sampler generates them 240 steps apart. Folding the rows brings the longest bond down to 32 steps. Folding distance shells brings it down to 31.

**Why does one step matter?** Suppose each conditional can use only the last $r$ spins. Write $R(\pi)$ for the longest span of a directly interacting pair in generation order $\pi$. For finite-state pairwise systems with finite energies, the exact equilibrium law at any finite positive temperature admits such a factorization if and only if

$$
r \ge R(\pi).
$$

Below this threshold, no conditional factor contains both ends of a longer bond. The learned distribution can still correlate the two spins indirectly, but it cannot reproduce their direct coupling. The threshold depends on geometry, not on the correlation length. Meeting it makes exact representation possible in the unrestricted windowed family; it does not guarantee that a particular network will learn the target.

At **fixed reach 31**, folded-row misses 223 of the 508 bonds between free spins, even though its longest bond exceeds the window by just one step. Folded-shell covers all 508. In *Geometric Memory Thresholds and Hidden Bias in Learning Equilibrium States*, the corresponding single-layer Ising models at the bulk critical temperature had normalized effective sample size (ESS) **at most 0.004** for folded-row and **at least 0.99** for folded-shell across three seeds per order. These are measurements from the study. The maps above show geometry alone, with the first spin fixed.

## Install from source

Use Python 3.10+ and install the PyTorch build appropriate for your device first. From the source directory, run the geometry check on CPU. It needs no dataset, trained weights or account.

```sh
python -m pip install .
spinreach doctor
spinreach geometry 16 --order raster
spinreach geometry 16 --order folded-row
spinreach geometry 16 --order folded-shell
```

`R` is the longest span after pinning the first spin. `longest` counts bonds at that span. `frontier` counts the largest number of past spins still adjacent to future spins. To identify **every** bond beyond a chosen reach, use the Python API:

```python
from spinreach import Lattice, spans

for order in ("raster", "folded-row", "folded-shell"):
    lat = Lattice(16, order=order)
    free = lat.edges[(lat.edges != lat.perm[0]).all(axis=1)]
    missing = free[spans(lat.perm, free) > 31]
    print(order, lat.threshold, len(missing))

# raster       240   15
# folded-row    32  223
# folded-shell  31    0
```

The library depends on PyTorch, NumPy and PyYAML. `python -m spinreach` and `spinreach` expose the same commands. The example configs and optional Rust monitor sources are in the source distribution, not the Python wheel. See [Contributing](CONTRIBUTING.md) for development and tests.

## Score a configuration

```python
import torch
from spinreach import Lattice, LatticeGPT, mixed_difference

lattice = Lattice(4, system='ising2d', boundary='periodic', order='folded-shell')
model = LatticeGPT(lattice, depth=2)
print(lattice.threshold, model.width, model.reach)  # 7 4 7

spins = torch.ones(2, 4, 4, dtype=torch.long)
spins[1, 1, 1] = -1
print(model.energy(spins))             # [-32, -24] in units of J=1
log_q = model(spins, beta=0.44)        # one differentiable log probability per row
contrast = mixed_difference(model, spins, 0.44, (1, 2)) / 4
```

A newly constructed model is untrained. Its `energy` uses the physical Hamiltonian, but its log probabilities and conditional interactions are **not** predictions of equilibrium until you train and validate it. For Ising the contrast above is the dimensionless conditional coupling at fixed background, equal to beta times J for a target nearest-neighbor bond at equilibrium. The same API accepts `WindowMLP(lattice, width=7)` instead of `LatticeGPT`.

* `system`: `ising2d`, `ising3d`, `potts3`, `clock12`. The first raster site is fixed to +1 for Ising (states -1 and +1), or 0 for Potts and clock (integer states starting at zero). The pinned spin contributes to energy but not to log probability. A configuration with the wrong pin has log probability `-inf`.
* `L` is the side length, at least 3. Inputs are `[batch, L**dim]` or `[batch, L, L]` / `[batch, L, L, L]` in physical raster order. Use the same device as the model. `beta` is positive inverse temperature, a scalar or one value per configuration for scoring and sampling.
* Orders: `raster`, `snake`, `diagonal`, `folded-row`, `folded-shell`, `hilbert`, `morton`, `kr`. Hilbert and Morton need powers of two. Karakhanyan-Riordan (`kr`) needs even L. Cubes support `raster` and `kr`. Boundaries are `periodic`, `open`, and in 2D also `wrap_h` (columns) or `wrap_v` (rows).
* Reach is `1 + depth * (width - 1)`. With width omitted the sampler picks the smallest width covering the longest free bond. This removes a structural obstruction, not an optimization barrier. Set a smaller width to study missing interactions. `spinreach geometry` reports the pinned graph by default; `--unpinned` measures the full graph.

## Train and use a model

`configs/ising.yaml` is a small example, not a tuned recipe. `data` describes the physical system. Training draws its own configurations and requires no dataset. Start with the fixed-input preflight, which computes gradients but never samples or updates weights.

```sh
spinreach preflight configs/ising.yaml --device cpu
spinreach train configs/ising.yaml --output runs/ising
# After interruption, use the same config and output directory:
spinreach train configs/ising.yaml --output runs/ising --resume
spinreach sample runs/ising/42/model.pt --beta 0.44 --count 128 --seed 23 --output spins.npy
spinreach score runs/ising/42/model.pt spins.npy --beta 0.44
```

### Physics conventions

Each physical nearest-neighbor bond is counted once, including bonds to site zero. All couplings are one; there is no external field. The pinned target is proportional to `exp(-beta * H)` with the following energies:

- Ising: `H = -sum(s_i * s_j)`, spins in `{-1, +1}`.
- Potts: `H = -sum(1[s_i == s_j])`, not the simplex dot-product convention.
- Clock: `H = -sum(cos(2*pi*(s_i-s_j)/12))`.

`sample` and `score` process at most `--batch-size` configurations per batch (default 128). Sampling reserves a new output name before drawing, respects the process umask and publishes the completed `.npy` by atomic rename without requiring hard links. ESS is normalized once across all batches. Keep the seed **and** batch size fixed for repeatable draws. `train`, `preflight` and `hpo` accept `--device cpu` or `--device cuda:N`. CUDA SPlus preflight checks native BF16 support and runs the likelihood with the training precision.

### Pick a training recipe

**SPlus + ExpHyperbolicLR is the default** in Python and the CLI. Select a pair with `recipe: splus` or `recipe: adamw` in YAML, or override it without editing a file:

```sh
spinreach preflight configs/ising.yaml --recipe adamw
spinreach train configs/ising.yaml --recipe adamw --output runs/adamw
```

```python
from spinreach import Lattice, RunConfig, train

cfg = RunConfig(Lattice(4), recipe="splus")  # or recipe="adamw"
alternative = cfg.with_recipe("adamw")  # same physical grid, AdamW defaults
# train(cfg, "runs/custom")
```

| Recipe | Optimizer and schedule | Initial LR | Training betas | Default variance penalty |
|---|---|---:|---|---:|
| `splus` | SPlus, ExpHyperbolicLR | 0.4 | 8 adaptive draws per update | 0.01 Ising, 0.05 otherwise |
| `adamw` | AdamW, cosine | 0.001 | fixed `betas` | 0 |

Switching recipes with `--recipe` or `cfg.with_recipe(...)` resets `lr` and `alpha` to the new defaults. An explicit `--lr` takes precedence. Do not switch with `dataclasses.replace`: it copies resolved hyperparameters verbatim. Remove explicit `lr` and `alpha` when switching manually in YAML if you want defaults. `preflight` shows the resolved pair, learning rate, training range, validation betas and reach. Resume with the same options.

For SPlus, `betas` controls **validation only**. Training draws log-uniform inverse temperatures for 20 epochs, then samples 64 log bins with probabilities proportional to squared running action variances. The intervals are [0.1, 2] for 2D Ising, [0.1, 0.5] for 3D Ising, [0.6, 3] for Potts and [0.5, 3] for clock. Sum the eight leave-one-out score gradients before clipping. ExpHyperbolicLR uses an upper bound of 1.1 times the epoch budget and a floor of initial LR divided by 40. CUDA uses BF16 for the likelihood during training, with FP32 sampling and TF32 off. CPU uses FP32.

AdamW averages the score gradients over the fixed grid. If `betas` is omitted, both recipes use the system's eight geometrically spaced validation points spanning the corresponding interval, with 0.2225 and 0.23 added for 3D Ising. AdamW trains at these discrete points; SPlus trains over the interval. For both recipes `val_loss` is the estimated dimensionless variational free energy, not the gradient surrogate. `ess` is the mean of per-temperature normalized importance ESS estimates. `score` does not report ESS for arbitrary user input. High ESS is not proof that all physical couplings are present.

Each seed gets `run.json`, `metrics.csv`, `latest_model.pt`, a full snapshot every 100 epochs and a portable final `model.pt`. Resume checks identity and restores optimizer, scheduler, random states and adaptive temperature history. The last checkpoint commits the epoch. A single uncommitted CSV row is removed on restart; missing committed rows are an error. Before the first checkpoint, a matching interrupted run starts from epoch zero. A completely unknown output path is rejected. Do not reuse a run directory for another configuration.

If the reservation changes or the final rename fails, the error gives the location of the completed sample file. A hard kill may leave a zero-byte sample reservation or a hidden staging file such as `.run.json.<hex>` or `.latest_model.pt.<hex>`. Confirm that no writer is active, then move only the orphaned file aside before retrying. Never remove the committed checkpoint or its CSV.

New full checkpoints are private. New inference exports respect the process umask (for example `umask 027` for group read). Exports from training carry the training beta range; sampling or scoring beyond it emits a warning. A point inside the range need not be a training point. Earlier exports may not carry this metadata. Logging is local. `wandb: true` requires the `tracking` extra and uses offline mode only.

```python
import torch
from spinreach import load_model, ess_fraction

model = load_model('runs/ising/42/model.pt', device='cpu')
with torch.no_grad():
    x = model.sample(128, beta=0.44)  # flat physical spins, shape (128, 16)
    log_w = -0.44 * model.energy(x) - model.log_prob(x, 0.44)
    print(ess_fraction(log_w))
```

For a custom loop, `variational_loss(model, x, beta)` takes at least two fresh on-policy samples at **one** beta. Call `backward()` on its result, not on the raw sample mean of the action. `save_model(model, path)` preserves the lattice, order, attention width and learned parameters. Only load trusted files.

## Reproduce the 3D Ising comparison

The opening example fixes the reach and changes the order. Here we fix the order and change the reach. We use a small periodic 4 × 4 × 4 Ising cube because its exact partition function is available, so you can check reverse KL as well as local interactions. The Karakhanyan-Riordan (KR) order gives a threshold of 23.

![Four slices of the cube. Each has one interior bond and one periodic bond spanning 23 generation steps.](assets/reach.svg)

In the first slice, steps 24 and 47 are spatial neighbors, as are 14 and 37 across the periodic boundary. Both pairs fall outside reach 22. Use the same seed and training budget for both runs. These are full 1,000-epoch jobs. `preflight` alone can run on CPU without training.

```sh
spinreach preflight configs/ising3d_l4.yaml --width 22 --device cpu
spinreach preflight configs/ising3d_l4.yaml --width 23 --device cpu
spinreach train configs/ising3d_l4.yaml --width 22 --output runs/r22
spinreach train configs/ising3d_l4.yaml --width 23 --output runs/r23
spinreach compare-l4 runs/r22/125/model.pt runs/r23/125/model.pt --device cuda:0 > comparison.json
```

`compare-l4` uses 65,536 draws per model at each of eight inverse temperatures, resetting the same draw seed per model and temperature. Reduce `--count` for a smoke check, not for quantitative comparisons. It computes ESS, reverse KL and energy per site from the draws. Exact pinned log Z uses the density-of-states coefficients from Pearson, *Phys. Rev. B* **26**, 6285 (1982), Table II. The sampled KL estimate can be slightly negative. The independent bond test fixes 16 shared backgrounds per model at beta 0.221654626. It labels a bond absent if the largest absolute mixed log difference divided by `4 * beta` is at most 0.001. The geometry mask is compared **after** the measurement.

### Measurement protocol

| Reach | Energy per site | Normalized ESS | Reverse KL (nats) | Missing bonds |
|---:|---:|---:|---:|---:|
| 22 | −1.293627 | 0.806272 | 0.093079 | 8 / 186 |
| 23 | −1.293612 | 0.998973 | 0.000612 | 0 / 186 |

At β = 0.221654626, both models gave nearly the same energy per site (exact value −1.293228). The local test identified exactly the eight highlighted bonds as missing at reach 22 and none at 23.

This table uses final weights from the commands above, with offline tracking enabled for the recorded runs. Both runs used seed 125, one LatticeGPT layer, 192 hidden units, six heads, SPlus with ExpHyperbolicLR, 16 updates per epoch and 512 samples per training temperature. Training and validation used separate random streams (`rng_mode: split`). The hardware was NVIDIA L40 with PyTorch 2.5.1 and CUDA 12.4.

At β = 0.221654626, the estimated Monte Carlo standard errors of reverse KL were 0.001629 and 0.000125 nats for reaches 22 and 23, respectively. These quantify uncertainty across draws, not across training seeds. The estimates use the pinned law and natural logarithms. A finite probe can miss a weak interaction; a bond beyond the reach has zero mixed difference by construction, up to numerical error.

To check the figure, compare `models["22"].presence.missing` with `models["22"].presence.predicted` in `comparison.json`. Both lists use flat raster indices. The figure labels the endpoints by their zero-based generation steps, given by `Lattice(4, system="ising3d", order="kr").perm.argsort()`. Only the highlighted bonds and the in-plane grid are drawn. This example tests one lattice and order, not a full replication of every experiment.

## Hyperparameter search

Install `python -m pip install -e '.[hpo]'` in the checkout. The first command validates the base training YAML and search YAML, shows the ranges and warns about high AdamW learning rates. It does not start training, propose a trial or create a database. `configs/hpo.yaml` uses an SPlus learning-rate range. If you use `--recipe adamw`, change the search range too (for example 0.0001 to 0.003); explicit search parameters override the base recipe.

```sh
spinreach hpo configs/ising.yaml configs/hpo.yaml --check
spinreach hpo configs/ising.yaml configs/hpo.yaml --output runs/hpo
spinreach hpo-report --db runs/hpo/study.db --study ising-window --top-k 3
```

The example minimizes the final epoch's `val_loss`, averaged over all configured training seeds. Each epoch is reported to Optuna only after every seed has reached it. With sequential seeds, pruning can save work on the last seed only. `pfl` compares predicted final losses with the worst forecast among the top completed trials after warmup. To maximize normalized ESS instead, set `metric: ess`, `direction: maximize`, `pruner: median` (or `none`). The lattice and betas are fixed. ESS searches also require a fixed batch size because the estimator depends on the number of draws.

Use `tpe`, `random` or `grid`. The search keys are `lr`, `alpha`, `width`, `depth` and `batch_size`. Integer and float ranges accept `step` or `log: true`, not both. Grid search requires explicit categorical choices. `hpo-report --importance` requests fANOVA on completed trials. Ranking excludes failed and pruned trials. The report flags optima within 5% of a numeric search boundary.

`best` ranks noisy final validation estimates, not true performance. Reports include per-seed scores and their standard error when at least two seeds are available. The example uses just one seed and 32 samples per beta. Re-evaluate the top candidates with new seeds and larger independent evaluation batches before selecting a winner.

Each study writes Optuna state to `study.db`, and each trial writes `<study>/trial-NNNNNN/config.yaml`, aggregate `metrics.csv` and per-seed run folders next to the database. Use `--resume` to continue to the total budget, including failed and pruned trials. Only the budget can change. Nonfinite gradients or weights fail the affected trial; infrastructure failures such as OOM stop the search. Resume does not replay an unfinished trial or guarantee identical future suggestions.

A RUNNING trial blocks resume. **Only after verifying that its worker has stopped**, mark that specific trial failed. This action is irreversible and keeps its artifacts. For example, for trial 7:

```sh
spinreach hpo-fail-trial --db runs/hpo/study.db --study ising-window --trial 7 --confirm-stopped
spinreach hpo configs/ising.yaml configs/hpo.yaml --output runs/hpo --resume
```

## Rust terminal monitor

Install once from the source checkout or source distribution with Cargo. Python wheels do not bundle a platform binary. Put Cargo's bin directory on `PATH`.

```sh
cargo install --locked --path tools/monitor
spinreach monitor --root runs --list
spinreach monitor runs/ising/42
spinreach monitor --hpo runs/hpo/study.db --study ising-window
```

`--list` returns JSON when piped. Give a seed directory or its `metrics.csv` for training, or use `--hpo` to discover databases under `--root`. The HPO monitor opens SQLite read-only and follows aggregate curves relative to the database, independent of the current directory. For multi-study databases specify `--study`. `--interval` is in milliseconds. Use `--y-min` and `--y-max` for objective bounds.

Tab and arrow keys switch charts. Training shows losses, learning rate, gradient norm and a tab for each extra metric such as ESS. HPO has Overview, Parameters, Best Trial and Trials. Use up/down and Enter on Trials to inspect a trial, Esc to return, `l` for log scaling (symmetric for signed objectives), `+`/`-` to zoom, `r` to reset and `q` to exit.

The Rust monitor and the predicted-loss rule are adapted from Axect's MIT-licensed `pytorch_template` revision `9267c4b8eb9a2a6e79bdd20bfce013ec370d2195`. See `tools/monitor/LICENSE` for the upstream notice.

## Research and license

SpinReach implements the following algorithms in its own PyTorch code, following the spin-study training conventions rather than importing another optimizer package. The optimizer uses lagged covariance eigenbases, and the schedule uses the exponential variant of HyperbolicLR.

- K. Frans, S. Levine and P. Abbeel, [A Stable Whitening Optimizer for Efficient Neural Network Training](https://doi.org/10.52202/085713-5790), NeurIPS 2025.
- T.-G. Kim, [HyperbolicLR: Epoch Insensitive Learning Rate Scheduler](https://arxiv.org/abs/2407.15200), arXiv:2407.15200.

Use [CITATION.cff](CITATION.cff) for software attribution. The public example does not need the authors' experiment registry, archive paths or model weights. See the [changelog](CHANGELOG.md) for release scope.

The independent SpinReach code is [MIT licensed](LICENSE). That grant does not cover the paper, third-party implementations, research data or model weights.
