"""Local SpinReach tools. No command schedules jobs or publishes data."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
import yaml

from . import RunConfig, Lattice, geometry, load_model, preflight, train
from .inference import infer


def doctor():
    return dict(
        python=sys.version.split()[0],
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda_available=torch.cuda.is_available(),
        cuda_build=torch.version.cuda,
    )


def execute(args):
    if args.cmd == "monitor":
        from .monitor import launch

        return launch(args)
    if args.cmd in ("hpo", "hpo-report", "hpo-fail-trial"):
        try:
            from . import hpo
        except ModuleNotFoundError as e:
            if e.name != "optuna":
                raise
            raise ValueError("install spinreach[hpo] to use Optuna") from e
        if args.cmd == "hpo-fail-trial":
            return hpo.fail_trial(args.db, args.study, args.trial)
        if args.cmd == "hpo-report":
            return hpo.report(args.db, args.study, args.top_k, args.importance)
        base = RunConfig.from_yaml(args.config, recipe=args.recipe, device=args.device)
        search = hpo.OptimizeConfig.from_yaml(args.search)
        search.validate(base)
        warnings = search.warnings(base)
        for warning in warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if args.check:
            return dict(
                study=search.study_name,
                optimizer=base.optimizer_name,
                scheduler=base.scheduler_name,
                metric=search.metric,
                direction=search.direction,
                trials=search.trials,
                seeds=base.seeds,
                rng_mode=base.rng_mode,
                parameters=search.search_space,
                warnings=warnings,
            )
        return hpo.optimize(base, search, args.output, resume=args.resume)
    if args.cmd == "doctor":
        return doctor()
    if (
        args.cmd in ("compare-l4", "sample", "score")
        and args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise ValueError("CUDA is unavailable; use --device cpu")
    if args.cmd == "compare-l4":
        from .l4 import compare

        return compare(
            args.below,
            args.threshold,
            device=args.device,
            count=args.count,
            seed=args.seed,
            training_seed=args.training_seed,
        )
    if args.cmd == "geometry":
        lat = Lattice(args.size, args.system, args.order, args.boundary)
        return geometry(lat.perm, lat.edges, pinned=not args.unpinned)
    if args.cmd in ("train", "preflight"):
        config = RunConfig.from_yaml(
            args.config, recipe=args.recipe, lr=args.lr, width=args.width, device=args.device
        )
        if args.cmd == "preflight":
            return preflight(config, args.device)
        return {"models": [str(p) for p in train(config, args.output, resume=args.resume)]}
    model = load_model(args.model, device=args.device)
    if args.cmd == "sample":
        return infer(
            model,
            args.beta,
            batch_size=args.batch_size,
            output=args.output,
            count=args.count,
            seed=args.seed,
        )
    return infer(model, args.beta, batch_size=args.batch_size, source=args.spins)


def main():
    p = argparse.ArgumentParser(prog="spinreach", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="show the current runtime")
    hpo = sub.add_parser("hpo", help="search a fixed physical target with Optuna")
    hpo.add_argument("config", type=Path)
    hpo.add_argument("search", type=Path)
    hpo.add_argument("--output", type=Path, default=Path("runs/hpo"))
    hpo.add_argument(
        "--resume", action="store_true", help="continue up to the configured total trial count"
    )
    hpo.add_argument(
        "--check", action="store_true", help="validate without creating a study or training"
    )
    report = sub.add_parser("hpo-report", help="rank completed trials and report study status")
    report.add_argument("--db", type=Path, default=Path("runs/hpo/study.db"))
    report.add_argument("--study")
    report.add_argument("--top-k", type=int, default=5)
    report.add_argument("--importance", action="store_true", help="compute fANOVA importances")
    fail = sub.add_parser(
        "hpo-fail-trial", help="mark one confirmed stopped worker's RUNNING trial as failed"
    )
    fail.add_argument("--db", type=Path, required=True)
    fail.add_argument("--study", required=True)
    fail.add_argument("--trial", type=int, required=True)
    fail.add_argument(
        "--confirm-stopped",
        action="store_true",
        required=True,
        help="confirm that the worker no longer runs; this cannot be undone",
    )
    monitor = sub.add_parser("monitor", help="open the Rust training or HPO dashboard")
    monitor.add_argument("path", nargs="?", type=Path)
    monitor.add_argument("--root", type=Path, default=Path("runs"))
    monitor.add_argument("--list", action="store_true")
    monitor.add_argument("--hpo", nargs="?", const="", metavar="DB")
    monitor.add_argument("--study")
    monitor.add_argument(
        "--interval", type=int, default=500, help="refresh interval in milliseconds"
    )
    monitor.add_argument("--y-min", type=float)
    monitor.add_argument("--y-max", type=float)
    pair = sub.add_parser("compare-l4", help="compare 4³ Ising KR models at widths 22 and 23")
    pair.add_argument("below", type=Path, help="width 22 portable export")
    pair.add_argument("threshold", type=Path, help="width 23 portable export")
    pair.add_argument("--device", default="cpu")
    pair.add_argument("--count", type=int, default=65536, help="samples per model and beta")
    pair.add_argument("--seed", type=int, default=12345, help="evaluation draw seed")
    pair.add_argument(
        "--training-seed",
        type=int,
        default=125,
        help="seed used to derive the separate bond probe stream",
    )
    g = sub.add_parser("geometry", help="measure the reach threshold and frontier")
    g.add_argument("size", type=int)
    g.add_argument(
        "--system", default="ising2d", choices=("ising2d", "ising3d", "potts3", "clock12")
    )
    g.add_argument(
        "--order",
        default="raster",
        help="raster, snake, diagonal, hilbert, morton, folded-row, folded-shell or kr",
    )
    g.add_argument(
        "--boundary", default="periodic", choices=("periodic", "open", "wrap_h", "wrap_v")
    )
    g.add_argument("--unpinned", action="store_true")
    check = sub.add_parser(
        "preflight", help="validate YAML and differentiate a fixed two-input batch"
    )
    check.add_argument("config", type=Path)
    fit = sub.add_parser("train", help="train an on-policy model for each configured seed")
    fit.add_argument("config", type=Path)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--resume", action="store_true")
    for cmd in (check, fit, hpo):
        cmd.add_argument("--device", help="override the YAML device (cpu, cuda or cuda:N)")
        cmd.add_argument(
            "--recipe",
            choices=("splus", "adamw"),
            help="SPlus + ExpHyperbolicLR (default) or AdamW + cosine",
        )
    for cmd in (check, fit):
        cmd.add_argument("--width", type=int, help="override the attention or input width")
        cmd.add_argument("--lr", type=float, help="override the recipe's initial learning rate")
    for cmd, help_text in [
        ("sample", "draw spins from an exported model"),
        ("score", "evaluate configurations from a .npy file"),
    ]:
        s = sub.add_parser(cmd, help=help_text)
        s.add_argument("model", type=Path)
        s.add_argument("--device", default="cpu")
        s.add_argument("--beta", required=True, type=float)
        s.add_argument(
            "--batch-size",
            type=int,
            default=128,
            help="maximum draws or scored configurations per batch",
        )
        if cmd == "sample":
            s.add_argument("--count", type=int, required=True)
            s.add_argument("--seed", type=int, default=42)
            s.add_argument("--output", type=Path, required=True)
        else:
            s.add_argument("spins", type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(execute(args), allow_nan=False))
    except torch.cuda.OutOfMemoryError as exc:
        p.error(f"GPU out of memory; reduce the batch size or select another device: {exc}")
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        FloatingPointError,
        ImportError,
        yaml.YAMLError,
    ) as exc:
        p.error(str(exc))
