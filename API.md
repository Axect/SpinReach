# SpinReach Python API

Install from source as described in [README](README.md). All examples use the public `spinreach` namespace. The spin variables are physical values in raster order, not embedding indices. Keep tensors and generators on the model device.

## Build and score

```python
import torch
import spinreach as sr

lat = sr.Lattice(4, system='ising2d', order='folded-shell')
model = sr.LatticeGPT(lat, hidden_dim=48, heads=3, depth=2)
x = torch.ones(2, 16, dtype=torch.long)
x[1, 5] = -1
log_q = model(x, beta=0.44)
print(model.reach, model.energy(x), log_q)
```

`LatticeGPT` defaults to `hidden_dim=192`, `heads=6`, `depth=1`. The embedding dimension must be divisible by the head count. The feed-forward dimension is four times the embedding dimension. `WindowMLP(lat, hidden_dim=512)` has no attention heads. Both accept `width` (history window), which is independent of hidden size. Omit it for the smallest covering window. `RunConfig` and training YAML accept the same `hidden_dim` and `heads` fields. `compare-l4` requires the reference architecture, not the small model above.

`model(x, beta)` and `model.log_prob(x, beta)` return a differentiable `[batch]` tensor. `model.sample(n, beta, generator=...)` returns `[n, sites]` integer spins. `save_model(model, path)` exports architecture and weights; `load_model(path, device='cpu')` restores them in evaluation mode. Only load trusted files.

## Evaluate observables

```python
mag = {'abs_m': lambda spins: spins.double().mean(1).abs()}
print(sr.evaluate(model, x, 0.44, observables=mag))
```

`evaluate` always includes `energy_per_site`. Each callable receives a flat pinned batch of physical spins and returns one real number per row on the same device. The result is a dictionary of scalar tensors. By default these are empirical means, **not** predictions of thermal equilibrium. Use a single beta per call. The magnetization example is for Ising only.

```python
probe = torch.Generator(device='cpu').manual_seed(12345)
draws = model.sample(128, 0.44, generator=probe)
result = sr.evaluate(model, draws, 0.44, observables=mag, reweight=True)
print(result['energy_per_site'], result['abs_m'], result['ess_fraction'])
```

Use `reweight=True` only for fresh independent draws from the supplied model at this beta. The estimator normalizes `exp(-beta * energy - log_q)` over the entire input batch. It is self-normalized and can be biased at finite sample size. Do not average separately normalized batches. The ESS fraction describes these weights, not the accuracy of every observable. `mixed_difference(model, x, beta, (i, j), states=(s, t))` compares two distinct free raster sites at two valid integer states.

## Write your own loop

This is a fixed-temperature example, not the adaptive eight-temperature training recipe. The public optimizer and scheduler also work with ordinary dense real PyTorch parameters.

```python
optimizer = sr.SPlus(model.parameters(), lr=0.4, eps=1e-10)
scheduler = sr.ExpHyperbolicLR(optimizer, total_epochs=10)
rng = torch.Generator(device='cpu').manual_seed(42)
model.train()
for epoch in range(10):
    batch = model.sample(32, 0.44, generator=rng)
    optimizer.zero_grad(set_to_none=True)
    loss = sr.variational_loss(model, batch, 0.44, alpha=0.01)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
```

`variational_loss` is a gradient surrogate. Use at least two fresh on-policy configurations and one scalar beta. `ExpHyperbolicLR` scales each group's initial LR by the same exponential hyperbolic factor. Step once after each epoch. Beyond the specified horizon the factor stays at its endpoint. Save both state dictionaries in your own loop. The built-in SPlus recipe uses `eps=1e-10` for Ising and `1e-8` otherwise.

## Customize the built-in trainer

```python
import torch
import spinreach as sr

cfg = sr.RunConfig(sr.Lattice(4), recipe='adamw', lr=0.01, betas=(0.44,),
                   hidden_dim=48, heads=3, epochs=5)

def make_pair(model, cfg):
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9)
    return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)

paths = sr.train(cfg, 'runs/custom', optimization=make_pair,
                 optimization_id='sgd-m0.9-step2-g0.5')
```

The factory is called once per seed after moving the model to the target device. Return a fresh optimizer and a scheduler bound to it. They must support `step()` without arguments and tensor/primitive state dictionaries. The recipe still controls temperatures, precision, gradient aggregation and penalty defaults. Metrics report the first group's LR. The factory replaces only the optimizer and LR schedule. Use the same factory and ID with `resume=True`. Change the ID whenever the factory's settings change: SpinReach does not fingerprint Python code. Custom factories are a Python feature, not executable YAML.

## Randomness and checkpoints

New runs use `rng_mode: split`. Each seed has a training generator for temperature and spin draws and a separate validation generator; both states are checkpointed. Changing only the SPlus validation grid no longer shifts training draws. AdamW also uses the grid for training. A different grid is a different run, not a resume override. For your own evaluation, pass an independent generator as above.

`rng_mode: shared` preserves the old global draw sequence. Standalone training recognizes earlier `run.json` files on resume. Set `rng_mode: shared` explicitly to continue an old Optuna study. Do not mix the two protocols in one study. Identical seeds do not guarantee bitwise equality across different devices, dependency versions or kernels.
