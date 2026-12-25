"""On-policy training and checkpointing for fixed and adaptive temperatures."""

import csv
from contextlib import contextmanager
import math
import os
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform
import random

import numpy as np
import torch

from . import checkpoint as ckpt
from .config import RunConfig
from .physics import NonFiniteTraining, checked_grad_norm, validation_ess, score
from .splus import AdaptiveSchedule, SPlus, epoch_step


def tracking(config):
    if not config.wandb:
        return None
    try:
        import wandb
    except ModuleNotFoundError as exc:
        if exc.name != "wandb":
            raise
        raise ValueError("wandb: true requires spinreach[tracking]") from exc
    return wandb


@contextmanager
def execution(config, device):
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use --device cpu or install a CUDA build")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"unavailable CUDA device: {device}")
    if config.recipe != "splus" or device.type != "cuda":
        yield False
        return
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported() or (
            not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8
        ):
            raise ValueError("CUDA SPlus requires native BF16 support")
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.backends.cudnn.flags(enabled=True, benchmark=True, allow_tf32=False):
                yield True
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous


def preflight(config: RunConfig, device=None):
    """Check both passes on fixed inputs. Does not sample, update weights or write files."""
    device = torch.device(device or config.device)
    tracking(config)
    with execution(config, device) as amp, torch.random.fork_rng(devices=[]):
        model = config.model().to(device)
        lat = model.lattice
        x = torch.full((2, lat.n_sites), int(lat.q == 2), device=device, dtype=torch.long)
        x[1, 1::2] = -1 if lat.q == 2 else 1
        assert config.betas is not None
        beta = config.betas[0]
        energy = model.energy(x)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            lp = model(x, beta)
            loss, _ = score(lp, energy, beta, config.alpha)
        loss.backward()
        norm = checked_grad_norm(model, float("inf"))
        if not torch.isfinite(lp).all() or not torch.isfinite(loss):
            raise ValueError("nonfinite preflight")
        return dict(
            device=str(device),
            recipe=config.recipe,
            optimizer=config.optimizer_name,
            scheduler=config.scheduler_name,
            initial_lr=config.lr,
            rng_mode=config.rng_mode,
            hidden_dim=config.hidden_dim,
            heads=config.heads,
            validation_betas=config.betas,
            training_beta_range=config.training_beta_range,
            likelihood_precision="bf16" if amp else "fp32",
            parameters=sum(p.numel() for p in model.parameters()),
            width=model.width,
            reach=model.reach,
            threshold=lat.threshold,
            below_threshold=model.reach < lat.threshold,
            gradient_norm=norm.item(),
        )


def predict_final_loss(losses, epochs):
    """Shifted exponential forecast from the template, including negative losses."""
    n = len(losses)
    if n < 10:
        return float(losses[-1])
    alpha = 2 / (min(n // 3, 20) + 1)
    ema = [float(losses[0])]
    for value in losses[1:]:
        ema.append(ema[-1] + alpha * (value - ema[-1]))
    i, j = n // 3, 2 * n // 3
    d1, d2 = ema[i] - ema[j], ema[j] - ema[-1]
    if min(abs(d1), abs(d2)) < 1e-15:
        return ema[-1]
    ratio = d2 / d1
    if 0 < ratio < 1:
        estimate = ema[i] - d1 * (1 - ratio ** ((epochs - i) / (j - i))) / (1 - ratio)
    else:
        span = min(n - 1, 10)
        estimate = ema[-1] + (ema[-1] - ema[-1 - span]) * max(0, epochs - n) / (2 * span)
    return float(estimate) if np.isfinite(estimate) else ema[-1]


class CSVLogger:
    def __init__(self, path, start, *, recovering=False):
        self.path = path
        self.columns = None
        self.history = []
        if not start and not recovering:
            return
        if not path.exists():
            if start:
                raise ValueError("metrics.csv is missing for a committed checkpoint")
            return
        # The CSV is fsynced before latest_model.pt. A crash can leave at most
        # one uncommitted row, possibly partial. Never discard committed rows.
        lines = path.read_bytes().splitlines(keepends=True)
        if len(lines) > start + 2:
            raise ValueError("metrics.csv too far ahead of checkpoint; refusing to truncate")
        if start:
            if len(lines) < start + 1 or not lines[start].endswith(b"\n"):
                raise ValueError("missing committed metrics.csv row")
            reader = csv.DictReader(line.decode() for line in lines[: start + 1])
            self.columns = reader.fieldnames
            if not self.columns or not {"epoch", "val_loss"}.issubset(self.columns):
                raise ValueError("invalid metrics.csv header")
            for epoch, row in enumerate(reader, 1):
                if row["epoch"] != str(epoch) or None in row or not all(row.values()):
                    raise ValueError("metrics.csv and checkpoint disagree")
                self.history.append(float(row["val_loss"]))
            if len(self.history) != start:
                raise ValueError("missing committed metrics.csv row")
        keep = start + 1 if start else 0
        if len(lines) > keep:
            with ckpt.atomic_writer(path) as stream:
                stream.writelines(lines[:keep])

    def __call__(self, row):
        with self.path.open("a", newline="") as stream:
            if self.columns and "grad_norm" in self.columns:
                row = {
                    key: row["max_grad_norm" if key == "grad_norm" else key] for key in self.columns
                }
            writer = csv.DictWriter(stream, fieldnames=self.columns or row.keys())
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())


def train(
    config: RunConfig,
    output,
    *,
    resume=False,
    callbacks=(),
    optimization=None,
    optimization_id=None,
):
    """Fit each seed separately. Callbacks receive one dictionary per completed epoch."""
    if optimization is not None:
        if (
            not callable(optimization)
            or not isinstance(optimization_id, str)
            or not optimization_id.strip()
        ):
            raise ValueError("custom optimization requires a factory and a stable optimization_id")
    elif optimization_id is not None:
        raise ValueError("optimization_id requires an optimization factory")
    output = Path(output)
    if resume and not any((output / str(s)).is_dir() for s in config.seeds):
        raise ValueError("no seed folders to resume; check --output")
    tracker_module = tracking(config)
    with execution(config, torch.device(config.device)):
        if resume and config.rng_mode == "split":
            # Use one protocol for every seed, including seeds not started before interruption.
            for s in config.seeds:
                metadata = output / str(s) / "run.json"
                if metadata.is_file() and "rng_mode" not in json.loads(metadata.read_text()):
                    config = replace(config, rng_mode="shared")
                    break
        return _fit(
            config, output, resume, callbacks, tracker_module, optimization, optimization_id
        )


def _adam_epoch(config, model, optimizer, scheduler, train_rng, val_rng):
    model.train()
    peak_norm = torch.zeros((), device=config.device)
    action_sum = torch.zeros((), device=config.device)
    for _ in range(config.steps_per_epoch):
        optimizer.zero_grad(set_to_none=True)
        for beta in config.betas:
            x = model.sample(config.batch_size, beta, generator=train_rng)
            lp, energy = model(x, beta), model.energy(x)
            action_sum += (lp.detach() + beta * energy).mean()
            loss, _ = score(lp, energy, beta, config.alpha)
            (loss / len(config.betas)).backward()
        norm = checked_grad_norm(model)
        peak_norm = torch.maximum(peak_norm, norm)
        optimizer.step()
    lr = optimizer.param_groups[0]["lr"]
    scheduler.step()
    model.eval()
    with torch.no_grad():
        values = []
        for beta in config.betas:
            x = model.sample(config.batch_size, beta, generator=val_rng)
            action = model(x, beta) + beta * model.energy(x)
            values.append(torch.stack([action.mean(), validation_ess(action)]))
        val, ess = torch.stack(values).mean(0).tolist()
    return dict(
        lr=lr,
        train_loss=action_sum.item() / (config.steps_per_epoch * len(config.betas)),
        val_loss=val,
        ess=ess,
        max_grad_norm=peak_norm.item(),
    )


def _streams(device, seed):
    # Match the first legacy draw after model initialization, then isolate validation.
    state = torch.get_rng_state() if device == "cpu" else torch.cuda.get_rng_state(device)
    return dict(
        train=torch.Generator(device=device).set_state(state),
        validation=torch.Generator(device=device).manual_seed(seed ^ 0x5EEDBEEF),
    )


def _fit(
    config: RunConfig, output, resume, callbacks, tracker_module, optimization, optimization_id
):
    assert config.betas is not None and config.lr is not None
    paths = []
    for seed in config.seeds:
        folder = Path(output) / str(seed)
        existing = resume and folder.is_dir()
        restarting = existing and (folder / "latest_model.pt").is_file()
        if existing and not restarting and any(folder.iterdir()):
            metadata = folder / "run.json"
            if (
                not metadata.is_file()
                or (folder / "model.pt").exists()
                or any(folder.glob("epoch-*.pt"))
            ):
                raise ValueError(f"missing checkpoint or unrelated seed directory: {folder}")
            saved = json.loads(metadata.read_text())
            if (
                saved.get("config_hash") != config.fingerprint
                or saved.get("seed") != seed
                or saved.get("optimization_id") != optimization_id
            ):
                raise ValueError("cannot restart epoch zero: run identity mismatch")
        folder.mkdir(parents=True, exist_ok=existing)
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        model = config.model().to(config.device)
        streams = {} if config.rng_mode == "shared" else _streams(config.device, seed)
        grid = None
        adaptive = config.recipe == "splus"
        if optimization is not None:
            optimizer, custom_schedule = optimization(model, config)
            if custom_schedule.optimizer is not optimizer:
                raise ValueError("scheduler must use the supplied optimizer")
        elif adaptive:
            optimizer = SPlus(model.parameters(), config.lr, 1e-10 if config.data.q == 2 else 1e-8)
            custom_schedule = None
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
            custom_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.epochs)
        if adaptive:
            scheduler = AdaptiveSchedule(config.data.system, config.device)
            grid = torch.tensor(config.betas, device=config.device, dtype=torch.float32)
        else:
            scheduler = custom_schedule
        state_options = dict(
            streams=streams,
            lr_scheduler=custom_schedule if adaptive else None,
            optimization_id=optimization_id,
        )
        if restarting:
            start = ckpt.resume(folder, config, seed, model, optimizer, scheduler, **state_options)
        else:
            start = 0
            provenance = dict(
                config=asdict(config),
                config_hash=config.fingerprint,
                seed=seed,
                python=platform.python_version(),
                torch=str(torch.__version__),
                numpy=np.__version__,
                cuda=torch.version.cuda,
                optimizer=type(optimizer).__name__,
                scheduler=(
                    type(custom_schedule).__name__
                    if custom_schedule is not None
                    else config.scheduler_name
                ),
                optimization_id=optimization_id,
                rng_mode=config.rng_mode,
            )
            if not (folder / "run.json").exists():
                with ckpt.atomic_writer(folder / "run.json") as stream:
                    stream.write((json.dumps(provenance, indent=2) + "\n").encode())
        train_rng, val_rng = streams.get("train"), streams.get("validation")
        export = folder / "model.pt"
        paths.append(export)
        logger = CSVLogger(folder / "metrics.csv", start, recovering=existing)
        if start == config.epochs and export.is_file():
            continue
        loggers = list(callbacks)
        history = logger.history
        tracker = None
        if tracker_module is not None:

            tracker = tracker_module.init(
                project="spinreach", dir=str(folder), mode="offline", config=asdict(config)
            )
            loggers.append(tracker.log)
        try:
            for i in range(start, config.epochs):
                if grid is None:
                    metrics = _adam_epoch(config, model, optimizer, scheduler, train_rng, val_rng)
                else:
                    metrics = epoch_step(
                        model,
                        optimizer,
                        scheduler,
                        i,
                        config.epochs,
                        config.lr,
                        config.batch_size,
                        config.steps_per_epoch,
                        config.alpha,
                        grid,
                        train_rng=train_rng,
                        val_rng=val_rng,
                        lr_scheduler=custom_schedule,
                    )
                if not all(math.isfinite(v) for v in metrics.values()):
                    raise NonFiniteTraining("nonfinite epoch metrics")
                history.append(metrics["val_loss"])
                row = dict(
                    seed=seed,
                    epoch=i + 1,
                    **metrics,
                    predicted_final_loss=predict_final_loss(history, config.epochs),
                )
                logger(row)
                ckpt.checkpoint(
                    folder, config, seed, model, optimizer, scheduler, i + 1, row, **state_options
                )
                for callback in loggers:
                    callback(row.copy())
            model.training_beta_range = config.training_beta_range
            ckpt.save_model(model, export)
        finally:
            if tracker is not None:
                tracker.finish()
    return paths
