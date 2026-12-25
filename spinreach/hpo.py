"""Optuna adapter. No dynamic imports or executable expressions in search recipes."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean, stdev

import yaml
import optuna
from optuna.trial import TrialState

from .config import RunConfig
from .training import CSVLogger, predict_final_loss, train, tracking
from .physics import NonFiniteTraining


@dataclass(frozen=True)
class OptimizeConfig:
    study_name: str
    trials: int
    search_space: dict
    seed: int = 42
    metric: str = "val_loss"
    direction: str = "minimize"
    sampler: str = "tpe"
    pruner: str = "pfl"
    n_startup_trials: int = 10
    n_warmup_epochs: int = 10
    top_k: int = 10

    @classmethod
    def from_yaml(cls, path):
        data = yaml.safe_load(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError("expected an HPO mapping")
        return cls(**data)

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.study_name):
            raise ValueError("use a simple study name, not a path")
        if (self.metric, self.direction) not in [("val_loss", "minimize"), ("ess", "maximize")]:
            raise ValueError("minimize val_loss or maximize ess")
        if self.sampler not in ("tpe", "random", "grid") or self.pruner not in (
            "pfl",
            "median",
            "none",
        ):
            raise ValueError("unsupported sampler or pruner")
        if self.pruner == "pfl" and self.metric != "val_loss":
            raise ValueError("PFL predicts loss; use median or none for ESS")
        for name in ("trials", "seed", "n_startup_trials", "n_warmup_epochs", "top_k"):
            n = getattr(self, name)
            if type(n) is not int or n < int(name in ("trials", "top_k")):
                raise ValueError(f"invalid {name}")
        if self.seed >= 2**32:
            raise ValueError("Optuna seed must be below 2**32")
        if not isinstance(self.search_space, dict) or not self.search_space:
            raise ValueError("search_space must be a nonempty mapping")
        for name, spec in self.search_space.items():
            if name not in ("width", "depth", "batch_size", "lr", "alpha") or not isinstance(
                spec, dict
            ):
                raise ValueError(f"unsupported search field: {name}")
            kind = spec.get("type")
            if kind == "categorical":
                choices = spec.get("choices")
                if set(spec) != {"type", "choices"} or not isinstance(choices, list) or not choices:
                    raise ValueError(f"invalid choices for {name}")
                continue
            if kind not in ("int", "float") or self.sampler == "grid":
                raise ValueError("use categorical choices for grid, int or float otherwise")
            if name in ("width", "depth", "batch_size") and kind != "int":
                raise ValueError(f"{name} must be integral")
            if (
                set(spec) - {"type", "min", "max", "step", "log"}
                or not {"min", "max"} <= spec.keys()
            ):
                raise ValueError(f"invalid range for {name}")
            lo, hi = spec["min"], spec["max"]
            step = spec.get("step", 1 if kind == "int" else None)
            log = spec.get("log", False)
            for v in (lo, hi, step) if step is not None else (lo, hi):
                if (
                    type(v) not in (int, float)
                    or not math.isfinite(v)
                    or (kind == "int" and type(v) is not int)
                ):
                    raise ValueError(f"invalid numeric value in {name}")
            if type(log) is not bool or hi < lo or (log and (lo <= 0 or "step" in spec)):
                raise ValueError(f"invalid log scale or bounds for {name}")
            if step is not None and (
                step <= 0
                or not math.isclose((hi - lo) / step, round((hi - lo) / step), abs_tol=1e-10)
            ):
                raise ValueError(f"step must divide the range for {name}")

    def validate(self, base: RunConfig):
        if self.metric == "ess" and "batch_size" in self.search_space:
            raise ValueError("ESS comparisons require a fixed evaluation batch size")
        for name, spec in self.search_space.items():
            for value in spec.get("choices", [spec.get("min"), spec.get("max")]):
                if type(value) not in (int, float):
                    raise ValueError(f"non-numeric {name}")
                replace(base, **{name: value})

    def warnings(self, base):
        lr = self.search_space.get("lr", {})
        upper = max(lr["choices"]) if "choices" in lr else lr.get("max", base.lr)
        if base.recipe == "adamw" and upper >= 0.1:
            return ["AdamW search includes lr >= 0.1; check that this is not an SPlus range."]
        return []

    def suggest(self, trial, base):
        values = {}
        for name, spec in self.search_space.items():
            if spec["type"] == "categorical":
                values[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                fn = trial.suggest_int if spec["type"] == "int" else trial.suggest_float
                values[name] = fn(
                    name,
                    spec["min"],
                    spec["max"],
                    **{k: spec[k] for k in ("step", "log") if k in spec},
                )
        return replace(base, **values)


class PFLPruner(optuna.pruners.BasePruner):
    """Use persisted completed curves, so restart does not reset the comparison set."""

    def __init__(self, config, epochs):
        self.config = config
        self.epochs = epochs

    def prune(self, study, trial):
        step = trial.last_step
        if step is None or step <= self.config.n_warmup_epochs or step >= self.epochs:
            return False
        completed = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if not completed or len(completed) < self.config.n_startup_trials:
            return False
        top = sorted(completed, key=lambda t: t.values[0] if t.values else math.inf)[
            : self.config.top_k
        ]

        def prediction(t):
            return predict_final_loss(
                [v for _, v in sorted(t.intermediate_values.items())], self.epochs
            )

        return prediction(trial) > max(prediction(t) for t in top)


class TrialMetrics:
    """Only report an epoch when every configured seed has reached it."""

    def __init__(self, trial, base, metric, folder):
        self.trial = trial
        self.config = base
        self.metric = metric
        self.pending = {}
        self.history = []
        self.logger = CSVLogger(folder / "metrics.csv", 0)
        self.value = None

    def __call__(self, row):
        epoch = row["epoch"]
        values = self.pending.setdefault(epoch, {})
        if row["seed"] not in self.config.seeds or row["seed"] in values:
            raise ValueError("unexpected seed or duplicate epoch")
        values[row["seed"]] = row
        if len(values) != len(self.config.seeds):
            return
        if epoch != len(self.history) + 1:
            raise ValueError("out-of-order trial history")
        aggregate = {
            key: fmean(r[key] for r in values.values())
            for key in ("train_loss", "val_loss", "lr", "ess", "max_grad_norm")
        }
        del self.pending[epoch]
        self.history.append(aggregate["val_loss"])
        self.value = aggregate[self.metric]
        if not all(map(math.isfinite, aggregate.values())):
            raise NonFiniteTraining("nonfinite HPO metrics")
        if epoch == self.config.epochs:
            scores = [float(values[s][self.metric]) for s in self.config.seeds]
            self.trial.set_user_attr("seed_values", scores)
        self.logger(
            dict(
                epoch=epoch,
                **aggregate,
                predicted_final_loss=predict_final_loss(self.history, self.config.epochs),
            )
        )
        self.trial.report(self.value, step=epoch)
        if epoch < self.config.epochs and self.trial.should_prune():
            raise optuna.TrialPruned()


def storage_url(path):
    return "sqlite:///" + str(Path(path).resolve())


def open_study(base, search, root, resume):
    search.validate(base)
    root = Path(root)
    db = root / "study.db"
    if resume and not db.is_file():
        raise FileNotFoundError(db)
    root.mkdir(parents=True, exist_ok=True)
    spec = asdict(search)
    spec.pop("trials")
    fingerprint = sha256(json.dumps([base.fingerprint, spec], sort_keys=True).encode()).hexdigest()
    url = storage_url(db)
    prior = None
    if db.exists():
        names = optuna.study.get_all_study_names(storage=url)
        if search.study_name in names:
            if not resume:
                raise ValueError("study already exists; use --resume")
            prior = optuna.load_study(study_name=search.study_name, storage=url)
            if (
                "rng_mode" not in prior.user_attrs.get("base_config", {})
                and base.rng_mode != "shared"
            ):
                raise ValueError("earlier study: set rng_mode: shared to resume")
            if prior.user_attrs.get("fingerprint") != fingerprint:
                raise ValueError("study configuration mismatch")
            if prior.get_trials(states=(TrialState.RUNNING,)):
                raise ValueError(
                    "study has RUNNING trials; verify worker status before using hpo-fail-trial"
                )
        elif resume:
            raise ValueError("unknown study")
    count = len(prior.trials) if prior else 0
    seed = (search.seed + count) % 2**32
    if search.sampler == "grid":
        sampler = optuna.samplers.GridSampler(
            {k: d["choices"] for k, d in search.search_space.items()}, seed=search.seed
        )
    elif search.sampler == "random":
        sampler = optuna.samplers.RandomSampler(seed=seed)
    else:
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=search.n_startup_trials)
    if search.pruner == "pfl":
        pruner = PFLPruner(search, base.epochs)
    elif search.pruner == "median":
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=search.n_startup_trials, n_warmup_steps=search.n_warmup_epochs
        )
    else:
        pruner = optuna.pruners.NopPruner()
    if prior:
        return optuna.load_study(
            study_name=search.study_name, storage=url, sampler=sampler, pruner=pruner
        )
    study = optuna.create_study(
        study_name=search.study_name,
        storage=url,
        direction=search.direction,
        sampler=sampler,
        pruner=pruner,
    )
    study.set_user_attr("fingerprint", fingerprint)
    study.set_user_attr("metric", search.metric)
    study.set_user_attr("base_config", asdict(base))
    study.set_user_attr("search", spec)
    return study


def fail_trial(db, name, number):
    """Mark exactly one operator-confirmed interrupted trial failed, preserving its files."""
    if not Path(db).is_file():
        raise FileNotFoundError(db)
    url = storage_url(db)
    if name not in optuna.study.get_all_study_names(storage=url):
        raise ValueError("unknown study")
    study = optuna.load_study(study_name=name, storage=url)
    if not any(t.number == number for t in study.get_trials(states=(TrialState.RUNNING,))):
        raise ValueError("specified trial is not RUNNING")
    result = study.tell(number, state=TrialState.FAIL)
    return dict(study=name, trial=result.number, state=result.state.name)


def optimize(base: RunConfig, search: OptimizeConfig, output, *, resume=False):
    root = Path(output)
    tracking(base)
    study = open_study(base, search, root, resume)

    def objective(trial):
        cfg = search.suggest(trial, base)
        group = f"{search.study_name}/trial-{trial.number:06d}"
        trial.set_user_attr("group_name", group)
        folder = root / group
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
        metrics = TrialMetrics(trial, cfg, search.metric, folder)
        train(cfg, folder, callbacks=(metrics,))
        if len(metrics.history) != cfg.epochs or metrics.value is None:
            raise ValueError("incomplete objective")
        return metrics.value

    remaining = max(0, search.trials - len(study.trials))
    if remaining and not (
        isinstance(study.sampler, optuna.samplers.GridSampler) and study.sampler.is_exhausted(study)
    ):
        study.optimize(objective, n_trials=remaining, catch=(NonFiniteTraining,))
    return summarize(study, search.top_k)


def summarize(study, limit) -> dict:
    if limit < 1:
        raise ValueError("top-k must be positive")
    trials = study.trials
    completed = [t for t in trials if t.state == TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value, reverse=study.direction.name == "MAXIMIZE")
    top = []
    for t in completed[:limit]:
        scores = t.user_attrs.get("seed_values", [])
        top.append(
            dict(
                number=t.number,
                value=t.value,
                params=t.params,
                group=t.user_attrs.get("group_name"),
                seed_values=scores,
                seed_se=stdev(scores) / math.sqrt(len(scores)) if len(scores) > 1 else None,
            )
        )
    boundaries = []
    if completed:
        best = completed[0]
        for name, d in best.distributions.items():
            if (
                isinstance(
                    d,
                    (optuna.distributions.IntDistribution, optuna.distributions.FloatDistribution),
                )
                and d.high > d.low
            ):
                rel = (best.params[name] - d.low) / (d.high - d.low)
                if rel <= 0.05 or rel >= 0.95:
                    boundaries.append({"parameter": name, "side": "low" if rel <= 0.05 else "high"})
    return dict(
        study=study.study_name,
        metric=study.user_attrs.get("metric"),
        direction=study.direction.name.lower(),
        counts=Counter(t.state.name for t in trials),
        total=len(trials),
        best=top[0] if top else None,
        top=top,
        boundaries=boundaries,
        selection_note="Ranking uses final validation estimates. Re-evaluate finalists with fresh seeds and larger samples.",
    )


def report(db, name=None, top_k=5, importance=False) -> dict:
    if not Path(db).is_file():
        raise FileNotFoundError(db)
    url = storage_url(db)
    names = optuna.study.get_all_study_names(storage=url)
    if not name and len(names) == 1:
        name = names[0]
    if name not in names:
        raise ValueError(f"choose --study from {names}")
    study = optuna.load_study(study_name=name, storage=url)
    result = summarize(study, top_k)
    if importance:
        if result["counts"]["COMPLETE"] < 2:
            raise ValueError("parameter importance needs at least two completed trials")
        evaluator = optuna.importance.FanovaImportanceEvaluator(seed=0)
        result["importance"] = optuna.importance.get_param_importances(study, evaluator=evaluator)
    return result
