# Changelog

## Unreleased (0.1.0)

### Added

- Public `SPlus`, `ExpHyperbolicLR`, custom optimizer and scheduler factories, configurable hidden sizes and attention heads, and `evaluate` for user observables.

- PyTorch LatticeGPT and WindowMLP for pinned Ising, three-state Potts and twelve-state clock systems.
- Generation orders, reach geometry, log probabilities, sampling, mixed differences and normalized importance ESS.
- Configurable training, portable inference exports, resumable checkpoints, local metrics, optional offline tracking and Optuna search.
- A Rust terminal monitor for training curves and Optuna studies.
- A 4³ Ising example comparing widths 22 and 23 with exact thermodynamic references and a bond-presence diagnostic.

### Changed

- Short terminal charts reduce the number of vertical tick labels to avoid overlapping exponents.

- New training runs use isolated training and validation streams. Earlier checkpoints keep shared draws. Use `rng_mode: shared` for legacy studies.
- Nonfinite Ising logits reject a batch. Cubic boundaries, contrast states and Optuna seed limits are validated.
- The monitor plots numeric categorical choices, resolves one-sided limits before zooming, and rounds durations once.

- SPlus with ExpHyperbolicLR and adaptive training temperatures is now the default. Use `--recipe adamw` for the previous fixed-grid AdamW and cosine workflow. When resuming an earlier AdamW run, specify `recipe: adamw` and keep its original hyperparameters. If the earlier configuration omitted `betas`, set `betas: [0.44]` explicitly before resuming.
- Checkpoints are staged beside their destinations so a separate output mount is supported.

- Recipe switching resets optimizer defaults and preserves the physical grid. AdamW uses a system-specific default grid.
- Resuming repairs an interrupted CSV append. HPO isolates nonfinite trials and supports explicit recovery of stopped workers.
- Inference streams batches and warns about extrapolation from recorded training ranges. Portable exports respect the umask.
- The terminal monitor ranks completed trials first and handles calendar boundaries and signed chart scales.

The distribution includes no trained models or private experiment registry.
