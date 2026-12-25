# Contributing to SpinReach

Start with a small reproducible case. Include the operating system, Python and PyTorch versions, device, recipe, configuration and seed. Report the first failing command and expected behavior. Do not upload credentials, large checkpoints or private datasets.

## Development

Use a new virtual environment and install the PyTorch build for your device. From the source root:

```sh
python -m pip install -e '.[test,hpo]'
python -m pytest -q
spinreach preflight configs/ising.yaml --device cpu
spinreach preflight configs/ising3d_l4.yaml --device cpu --width 22
spinreach hpo configs/ising.yaml configs/hpo.yaml --check
```

Keep changes focused. Add deterministic tests for behavior, not a particular learned weight or statistical outcome. If you change a user-facing command, update its help, example and changelog. A training change should distinguish the objective from its gradient estimator and explain whether earlier checkpoints remain compatible. State the validation grid and sample count when comparing ESS. Use paired seeds, and do not present a single training seed as an uncertainty estimate across runs.

## Rust monitor

From `tools/monitor`, run `cargo fmt --check` and `cargo test --locked`. For UI changes exercise the live terminal with training CSVs and a read-only Optuna database. Include both negative losses and maximization studies when changing plots or rankings.

## Distribution check

In a clean copy with an empty `dist/` directory, install `build` and `twine`, then run:

```sh
python -m build
python -m twine check --strict dist/*
python tools/check_distribution.py dist
```

Test the wheel outside the checkout. The hosted CPU smoke script `tools/smoke_training.py` invokes the installed CLI and performs actual short training and sampling. It is separate from the fixed-input unit tests. Do not include generated run folders, machine-specific paths or unlicensed artifacts. Contributions to the software are under the MIT license. Preserve upstream copyright notices.
