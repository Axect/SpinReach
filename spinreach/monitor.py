"""Resolve local run files, then replace the CLI process with the Rust TUI."""

import csv
import os
from pathlib import Path
import shutil
import sys


def list_runs(root):
    paths = sorted(Path(root).rglob("metrics.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    results = []
    for path in paths:
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if not {"epoch", "val_loss", "lr"}.issubset(reader.fieldnames or []):
                continue
            row = None
            for item in reader:
                if item.get("epoch", "").isdigit() and item.get("val_loss"):
                    row = item
            if row:
                results.append(
                    dict(
                        path=str(path),
                        epoch=int(row["epoch"]),
                        val_loss=row["val_loss"],
                        metrics=reader.fieldnames,
                    )
                )
    return results


def choose(paths):
    if len(paths) == 1:
        return paths[0]
    if not paths:
        raise ValueError("no matching run or database")
    if not sys.stdin.isatty():
        raise ValueError("select a path explicitly")
    for i, p in enumerate(paths, 1):
        print(f"{i:3} {p}")
    index = int(input("Select number: "))
    if not 1 <= index <= len(paths):
        raise ValueError("invalid selection")
    return paths[index - 1]


def launch(args):
    root = args.root
    if args.interval < 1:
        raise ValueError("interval must be positive")
    flags = ["--interval", str(args.interval)]
    if args.hpo is not None:
        if args.path or args.list:
            raise ValueError("use --hpo instead of a training CSV")
        path = Path(args.hpo) if args.hpo else choose(sorted(root.rglob("*.db")))
        flags += ["--hpo", str(path)]
        for name, value in [("study", args.study), ("y-min", args.y_min), ("y-max", args.y_max)]:
            if value is not None:
                flags.append(f"--{name}={value}")
    else:
        if args.study or args.y_min is not None or args.y_max is not None:
            raise ValueError("study and objective bounds require --hpo")
        if args.list:
            records = list_runs(args.path or root)
            if not sys.stdin.isatty() or not sys.stdout.isatty():
                return records
            path = Path(choose([r["path"] for r in records]))
        elif args.path:
            path = args.path / "metrics.csv" if args.path.is_dir() else args.path
        else:
            raise ValueError("provide a path, --list or --hpo")
        flags.append(str(path))
    if not path.is_file():
        raise FileNotFoundError(path)
    binary = shutil.which("spinreach-monitor")
    if not binary:
        raise ValueError("install the Rust TUI: cargo install --locked --path tools/monitor")
    os.execv(binary, [binary, *flags])
