"""Exercise persisted Optuna trials without training, sampling or a search."""

from dataclasses import replace
import csv
import pytest
import optuna
from optuna.trial import TrialState, create_trial
from spinreach import RunConfig, Lattice
from spinreach.hpo import OptimizeConfig, open_study, report, TrialMetrics, PFLPruner
from spinreach.monitor import list_runs


def recipe():
    return OptimizeConfig(
        "small",
        5,
        {"width": {"type": "int", "min": 2, "max": 6}},
        n_startup_trials=1,
        n_warmup_epochs=1,
    )


def test_invalid_search():
    replace(recipe(), seed=2**32 - 1).validate(RunConfig(Lattice(3)))
    with pytest.raises(ValueError, match="seed"):
        replace(recipe(), seed=2**32)
    base = RunConfig(Lattice(3))
    for spec in (
        {"width": {"type": "int", "min": 1, "max": 10}},
        {"lr": {"type": "float", "min": 0, "max": 1, "log": True}},
        {"epochs": {"type": "categorical", "choices": [1, 2]}},
        {"width": {"type": "int", "min": 2, "max": 5, "step": 2}},
    ):
        with pytest.raises(ValueError):
            replace(recipe(), search_space=spec).validate(base)
    with pytest.raises(ValueError):
        replace(recipe(), metric="ess", direction="maximize")
    with pytest.raises(ValueError):
        replace(recipe(), study_name="../outside")
    with pytest.raises(ValueError, match="fixed evaluation"):
        replace(
            recipe(),
            metric="ess",
            direction="maximize",
            pruner="none",
            search_space={"batch_size": {"type": "int", "min": 8, "max": 32}},
        ).validate(base)


def test_storage_and_rank(tmp_path):
    config = RunConfig(Lattice(3))
    spec = replace(recipe(), metric="ess", direction="maximize", pruner="none")
    study = open_study(config, spec, tmp_path, False)
    db = tmp_path / "study.db"
    assert report(db)["best"] is None
    for w, v in [(3, 0.1), (6, 0.8)]:
        study.add_trial(
            create_trial(
                value=v,
                params={"width": w},
                distributions={"width": optuna.distributions.IntDistribution(2, 6)},
            )
        )
    study.add_trial(create_trial(state=TrialState.PRUNED, value=0.99))
    result = report(db, top_k=1)
    assert result["best"]["number"] == 1 and result["best"]["value"] == 0.8
    assert result["boundaries"] == [{"parameter": "width", "side": "high"}]
    assert result["counts"] == {"COMPLETE": 2, "PRUNED": 1}
    assert len(open_study(config, replace(spec, trials=8), tmp_path, True).trials) == 3
    with pytest.raises(ValueError, match="mismatch"):
        open_study(replace(config, lr=0.2), spec, tmp_path, True)
    with pytest.raises(ValueError, match="already exists"):
        open_study(config, spec, tmp_path, False)
    open_study(config, replace(spec, study_name="second"), tmp_path, False)
    with pytest.raises(ValueError, match="choose"):
        report(db)
    assert report(db, "small")["best"]["number"] == 1


def test_epoch_aggregation_and_pruning(tmp_path):
    cfg = RunConfig(Lattice(3), seeds=(5, 9), epochs=3)
    spec = recipe()
    study = open_study(cfg, spec, tmp_path, False)
    trial = study.ask()
    metrics = TrialMetrics(trial, cfg, spec.metric, tmp_path)
    for seed, values in [(5, [-2.0, -3.0, -4.0]), (9, [-3.0, -4.0, -5.0])]:
        for epoch, loss in enumerate(values, 1):
            metrics(
                dict(
                    seed=seed,
                    epoch=epoch,
                    lr=0.01,
                    ess=0.9,
                    max_grad_norm=2.0,
                    train_loss=loss + 0.1,
                    val_loss=loss,
                )
            )
        if seed == 5:
            assert metrics.value is None
    study.tell(trial, metrics.value)
    assert study.best_trial.intermediate_values == {1: -2.5, 2: -3.5, 3: -4.5}
    assert list_runs(tmp_path)[0]["epoch"] == 3
    with (tmp_path / "metrics.csv").open() as f:
        assert float(list(csv.DictReader(f))[-1]["train_loss"]) == pytest.approx(-4.4)
    pruner = PFLPruner(spec, 3)
    for vals, expected in [
        ({1: 0.0}, False),
        ({1: 0.0, 2: -1.0}, True),
        ({1: 0.0, 2: -6.0}, False),
    ]:
        candidate = create_trial(state=TrialState.RUNNING, intermediate_values=vals)
        assert pruner.prune(study, candidate) == expected


def test_recover_only_requested_running_trial(tmp_path):
    from spinreach.hpo import fail_trial

    cfg = RunConfig(Lattice(3))
    study = open_study(cfg, recipe(), tmp_path, False)
    first, second = study.ask(), study.ask()
    with pytest.raises(ValueError, match="RUNNING"):
        open_study(cfg, recipe(), tmp_path, True)
    result = fail_trial(tmp_path / "study.db", "small", second.number)
    assert result["state"] == "FAIL" and study.trials[first.number].state == TrialState.RUNNING
    with pytest.raises(ValueError, match="not RUNNING"):
        fail_trial(tmp_path / "study.db", "small", second.number)
    study.tell(first, -1.0)
    assert open_study(cfg, recipe(), tmp_path, True).best_value == -1.0


def test_adamw_search_warning():
    spec = replace(recipe(), search_space={"lr": {"type": "float", "min": 0.1, "max": 0.6}})
    cfg = RunConfig(Lattice(3))
    assert not spec.warnings(cfg)
    assert "AdamW" in spec.warnings(cfg.with_recipe("adamw"))[0]


def test_numerical_failure_isolation():
    import torch
    from spinreach.physics import NonFiniteTraining, checked_grad_norm, validation_ess

    study = optuna.create_study()

    def objective(trial):
        layer = torch.nn.Linear(1, 1, bias=False)
        layer.weight.grad = torch.tensor([[float("nan") if trial.number == 0 else 0.5]])
        return checked_grad_norm(layer).item()

    study.optimize(objective, n_trials=2, catch=(NonFiniteTraining,))
    assert [t.state for t in study.trials] == [TrialState.FAIL, TrialState.COMPLETE]
    with pytest.raises(NonFiniteTraining):
        validation_ess(torch.tensor([float("inf")]))
