"""Tensor-only loading. A model export records its geometry, unlike a bare state dict."""

from dataclasses import asdict
from contextlib import contextmanager
import os
from pathlib import Path
import random
import secrets

import numpy as np
import torch

from .config import RunConfig
from .lattice import Lattice
from .models import LatticeGPT, Sampler, WindowMLP


@contextmanager
def atomic_writer(path, *, mode=0o600, exclusive=False):
    """Stage next to the destination and close before publishing, also on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(f".{path.name}.{secrets.token_hex(12)}")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    reservation = None
    if exclusive:
        # Reserve before generating even one draw. No hard-link support needed.
        with os.fdopen(os.open(path, flags, mode), "wb") as reserved:
            reservation = os.fstat(reserved.fileno())
    elif path.exists():
        mode = path.stat().st_mode & 0o777

    def owns_reservation():
        if reservation is None:
            return False
        try:
            current = path.lstat()
        except FileNotFoundError:
            return False
        return current.st_size == 0 and os.path.samestat(reservation, current)

    try:
        fd = os.open(stage, flags, mode)
        keep_stage = False
        try:
            with os.fdopen(fd, "wb") as stream:
                yield stream
                stream.flush()
                os.fsync(stream.fileno())
            if exclusive:
                keep_stage = True
                if not owns_reservation():
                    raise FileExistsError(
                        f"output reservation changed: {path}; completed draws kept at {stage}"
                    )
            try:
                os.replace(stage, path)
            except OSError as exc:
                if exclusive:
                    raise OSError(f"{exc}; completed draws kept at {stage}") from exc
                raise
            reservation = None
        finally:
            if not keep_stage:
                stage.unlink(missing_ok=True)
    finally:
        if owns_reservation():
            path.unlink(missing_ok=True)


def atomic_save(payload, path, *, mode=0o600):
    with atomic_writer(path, mode=mode) as stream:
        torch.save(payload, stream)


def save_model(model: Sampler, path):
    """Export just the trained law and construction parameters for inference."""
    args = {"width": model.width, "hidden_dim": model.hidden_dim}
    if isinstance(model, LatticeGPT):
        args.update(depth=model.depth, legacy=model.legacy, heads=model.heads)
    elif not isinstance(model, WindowMLP):
        raise TypeError("unsupported model")
    atomic_save(
        dict(
            format="spinreach.model.v1",
            lattice=asdict(model.lattice),
            architecture=type(model).__name__,
            options=args,
            training_beta_range=model.training_beta_range,
            state=model.state_dict(),
        ),
        path,
        mode=0o666,
    )


def load_model(path, *, device="cpu") -> Sampler:
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data.get("format") != "spinreach.model.v1":
        raise ValueError("expected SpinReach model export, not a training checkpoint")
    lattice = Lattice(**data["lattice"])
    cls = {"LatticeGPT": LatticeGPT, "WindowMLP": WindowMLP}[data["architecture"]]
    with torch.random.fork_rng(devices=[]):
        model = cls(lattice, **data["options"])
    state = data["state"]
    for key in ("scan_perm", "scan_inv_perm"):
        if not torch.equal(state[key], getattr(model, key)):
            raise ValueError("inconsistent scan order")
    model.load_state_dict(state, strict=True, assign=True)
    model.training_beta_range = data.get("training_beta_range")
    return model.to(device).eval()


def capture_rng(device):
    kind, keys, pos, flag, normal = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, np.asarray(keys).tolist(), pos, flag, normal),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None,
    )


def restore_rng(state, device):
    random.setstate(state["python"])
    kind, keys, pos, flag, normal = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, flag, normal))
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def checkpoint(
    directory,
    config: RunConfig,
    seed,
    model,
    optimizer,
    scheduler,
    epoch,
    metrics,
    *,
    streams=None,
    lr_scheduler=None,
    optimization_id=None,
):
    payload = dict(
        format="spinreach.training.v1",
        config_hash=config.fingerprint,
        seed=seed,
        epoch=epoch,
        metrics=metrics,
        model_state_dict=model.state_dict(),
        optimizer_state_dict=optimizer.state_dict(),
        scheduler_state_dict=scheduler.state_dict(),
        rng_states=capture_rng(config.device),
        streams={k: g.get_state() for k, g in (streams or {}).items()},
        lr_state=lr_scheduler.state_dict() if lr_scheduler is not None else None,
        optimization_id=optimization_id,
    )
    if epoch and epoch % 100 == 0:
        atomic_save(payload, directory / f"epoch-{epoch}.pt")
    atomic_save(payload, directory / "latest_model.pt")


def resume(
    directory,
    config: RunConfig,
    seed,
    model,
    optimizer,
    scheduler,
    *,
    streams=None,
    lr_scheduler=None,
    optimization_id=None,
):
    saved = torch.load(directory / "latest_model.pt", weights_only=True, map_location="cpu")
    if (
        saved.get("format") != "spinreach.training.v1"
        or saved["config_hash"] != config.fingerprint
        or saved["seed"] != seed
        or saved.get("optimization_id") != optimization_id
    ):
        raise ValueError("resume checkpoint, seed or configuration mismatch")
    model.load_state_dict(saved["model_state_dict"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    scheduler.load_state_dict(saved["scheduler_state_dict"])
    if streams is not None:
        if not saved.get("streams"):
            streams.clear()  # Older runs used the global stream for both phases.
        else:
            for name, g in streams.items():
                g.set_state(saved["streams"][name])
    if lr_scheduler is not None:
        lr_scheduler.load_state_dict(saved["lr_state"])
    restore_rng(saved["rng_states"], config.device)
    return saved["epoch"]
