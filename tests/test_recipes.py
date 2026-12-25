"""Deterministic recipe, optimizer arithmetic, and checkpoint checks. No spin draws."""

from pathlib import Path
import json
import math
import pickle
import sys

import pytest
import torch

from spinreach import Lattice, RunConfig, checkpoint, cli, geometry
from spinreach.l4 import check_pair, pearson, summarize
from spinreach.splus import AdaptiveSchedule, SPlus, rate

CONFIGS = Path(__file__).parents[1] / "configs"


def test_recipe_resolution(tmp_path):
    cfg = RunConfig(Lattice(3))
    assert (cfg.recipe, cfg.lr, cfg.alpha) == ("splus", 0.4, 0.01)
    assert len(cfg.betas or ()) == 8
    source = tmp_path / "custom.yaml"
    source.write_text("data: {L: 4}\nrecipe: splus\nlr: 0.3\nalpha: 0.05\n")
    switched = RunConfig.from_yaml(source, recipe="adamw")
    assert (switched.lr, switched.alpha, switched.betas) == (0.001, 0.0, cfg.betas)
    assert RunConfig.from_yaml(source, recipe="adamw", lr=0.002).lr == 0.002
    assert RunConfig.from_yaml(source, recipe="splus").lr == 0.3
    assert switched.fingerprint != RunConfig.from_yaml(source).fingerprint
    with pytest.raises(ValueError, match="recipe"):
        RunConfig(Lattice(3), recipe="unknown")


@pytest.mark.parametrize(
    "args,optimizer,scheduler,lr",
    [
        ((), "SPlus", "ExpHyperbolicLR", 0.4),
        (("--recipe", "adamw"), "AdamW", "CosineAnnealingLR", 0.001),
    ],
)
def test_cli_recipe(args, optimizer, scheduler, lr, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["spinreach", "preflight", str(CONFIGS / "ising.yaml"), *args])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert (result["optimizer"], result["scheduler"], result["initial_lr"]) == (
        optimizer,
        scheduler,
        lr,
    )


def test_adaptive_resume_uses_sequential_bin_updates(tmp_path):
    cfg = RunConfig(Lattice(3), epochs=1000)
    schedule = AdaptiveSchedule("ising2d", "cpu")
    schedule.observe(torch.tensor([3, 3]), [torch.tensor(3.0), torch.tensor(5.0)])
    # A two-element tensor and a prescribed gradient check the first SPlus step analytically.
    layer = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1)
    opt = SPlus(layer.parameters(), 0.4, 1e-10)
    layer.weight.grad = torch.tensor([[1.0, -1.0], [0.0, 1.0]])
    opt.step()
    torch.testing.assert_close(layer.weight, torch.tensor([[0.8, 1.2], [1.0, 0.8]]) * 0.998)
    checkpoint.checkpoint(tmp_path, cfg, 42, layer, opt, schedule, 100, {})
    restored = torch.nn.Linear(2, 2, bias=False)
    restored_opt = SPlus(restored.parameters(), 0.4, 1e-10)
    restored_schedule = AdaptiveSchedule("ising2d", "cpu")
    assert checkpoint.resume(tmp_path, cfg, 42, restored, restored_opt, restored_schedule) == 100
    assert restored_schedule.variance[3].item() == pytest.approx(1.295)
    assert restored_opt.param_groups[0]["updates"] == 1
    for p, o in [(layer.weight, opt), (restored.weight, restored_opt)]:
        p.grad = torch.tensor([[0.5, 0.0], [0.1, -0.4]])
        o.step()
    torch.testing.assert_close(layer.weight, restored.weight)
    assert rate(0, 1000) == 0.4 and rate(100, 1000) == rate(200, 2000)
    assert rate(999, 1000) == pytest.approx(0.010648344877349867)


def test_failed_atomic_save_preserves_previous_file(tmp_path):
    target = tmp_path / "snapshot.pt"
    checkpoint.atomic_save({"epoch": 7}, target)
    with pytest.raises((AttributeError, pickle.PicklingError)):
        checkpoint.atomic_save({"invalid": lambda: None}, target)
    assert torch.load(target, weights_only=True) == {"epoch": 7}
    assert list(tmp_path.iterdir()) == [target]


def test_l4_setup_and_exact_reference():
    a, b = [RunConfig.from_yaml(CONFIGS / "ising3d_l4.yaml", width=w) for w in (22, 23)]
    assert len(a.betas or ()) == 10
    lat = a.data
    assert geometry(lat.perm, lat.edges, pinned=True)["longest"] == 8
    models = a.model(), b.model()
    check_pair(*models)
    with pytest.raises(ValueError, match="width 22"):
        check_pair(*reversed(models))
    logz, e = pearson(0)
    assert logz == pytest.approx(63 * math.log(2)) and e == pytest.approx(0, abs=1e-12)
    summary = summarize(0.2, torch.tensor([-64.0, -128.0]), torch.tensor([-20.0, -10.0]))
    assert summary["energy_per_site"] == -1.5
    assert summary["reverse_kl"] == pytest.approx(pearson(0.2)[0] - 34.2)
    assert 0.5 < summary["ess"] < 1


@pytest.mark.parametrize("system", ["ising2d", "ising3d", "potts3", "clock12"])
def test_recipe_switch_preserves_target(system):
    cfg = RunConfig(Lattice(4, system=system))
    alt = cfg.with_recipe("adamw")
    assert alt.betas == cfg.betas and alt.training_beta_range == pytest.approx(
        cfg.training_beta_range
    )
    assert (alt.lr, alt.alpha) == (0.001, 0.0)
    assert alt.with_recipe("splus") == cfg
    if system == "ising3d":
        assert alt.betas and 0.2225 in alt.betas
        assert RunConfig.from_yaml(CONFIGS / "ising3d_l4.yaml", recipe="adamw").betas == alt.betas


def test_last_bin_rounding_preserves_integer_slot():
    schedule = AdaptiveSchedule("ising3d", "cpu")
    slots = torch.tensor([31, 63])
    offset = torch.full((2,), 1 - 2**-24, dtype=torch.float32)
    assert float((slots + offset)[-1]) == 64.0
    beta, indices = schedule._within_bins(slots, offset)
    schedule.observe(indices, [torch.tensor(5.0), torch.tensor(3.0)])
    assert beta[-1].item() == pytest.approx(0.5)
    assert schedule.variance[63].item() == pytest.approx(1.1)
    assert schedule.variance[31].item() == pytest.approx(1.2)


@pytest.mark.parametrize("tail", [b"2,0.2\n", b"2,0.", b""])
def test_uncommitted_csv_tail_recovered(tmp_path, tail):
    from spinreach.training import CSVLogger

    p = tmp_path / "metrics.csv"
    p.write_bytes(b"epoch,val_loss\n1,-2\n" + tail)
    logger = CSVLogger(p, 1)
    assert logger.history == [-2.0]
    logger(dict(epoch=2, val_loss=-3))
    assert p.read_text().splitlines() == ["epoch,val_loss", "1,-2", "2,-3"]
    committed = p.read_bytes()
    with pytest.raises(ValueError, match="committed"):
        CSVLogger(p, 3)
    assert p.read_bytes() == committed


def test_first_epoch_tail_and_missing_resume(tmp_path):
    from spinreach.training import CSVLogger, train

    p = tmp_path / "metrics.csv"
    p.write_bytes(b"epoch,val_loss\n1,-")
    CSVLogger(p, 0, recovering=True)(dict(epoch=1, val_loss=-1))
    assert p.read_text().splitlines() == ["epoch,val_loss", "1,-1"]
    with pytest.raises(ValueError, match="no seed folders"):
        train(RunConfig(Lattice(3)), tmp_path / "typo", resume=True)
    assert not (tmp_path / "typo").exists()


def test_public_scheduler_and_split_restart(tmp_path):
    import spinreach as sr
    from spinreach.training import _streams

    cfg = RunConfig(Lattice(3), epochs=5)
    layer = torch.nn.Linear(2, 2)
    opt = sr.SPlus([{"params": [layer.weight], "lr": 0.2}, {"params": [layer.bias], "lr": 0.1}])
    sched = sr.ExpHyperbolicLR(opt, 5)
    opt.step()
    sched.step()
    assert sched.get_last_lr() == pytest.approx([rate(1, 5, initial=v) for v in (0.2, 0.1)])
    streams = _streams("cpu", 42)
    original = streams["train"].get_state()
    streams["validation"].manual_seed(7)
    assert torch.equal(original, streams["train"].get_state())
    adaptive = AdaptiveSchedule("ising2d", "cpu")
    options = dict(streams=streams, lr_scheduler=sched, optimization_id="custom")
    checkpoint.checkpoint(tmp_path, cfg, 42, layer, opt, adaptive, 1, {}, **options)
    for g in streams.values():
        g.manual_seed(9)
    opt.step()
    sched.step()
    with pytest.raises(ValueError, match="mismatch"):
        checkpoint.resume(tmp_path, cfg, 42, layer, opt, adaptive)
    checkpoint.resume(tmp_path, cfg, 42, layer, opt, adaptive, **options)
    assert torch.equal(original, streams["train"].get_state())
    assert streams["validation"].initial_seed() == 7
    assert sched.last_epoch == 1 and opt.param_groups[0]["lr"] == pytest.approx(
        rate(1, 5, initial=0.2)
    )


def test_historical_run_identity(tmp_path):
    import hashlib
    from dataclasses import asdict, replace
    from spinreach.training import _streams

    cfg = RunConfig(Lattice(3), rng_mode="shared")
    fields = asdict(cfg)
    for field in ("rng_mode", "hidden_dim", "heads"):
        fields.pop(field)
    old = hashlib.sha256(
        json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert cfg.fingerprint == old != replace(cfg, rng_mode="split").fingerprint
    layer = torch.nn.Linear(1, 1)
    opt = SPlus(layer.parameters())
    schedule = AdaptiveSchedule("ising2d", "cpu")
    checkpoint.checkpoint(tmp_path, cfg, 42, layer, opt, schedule, 1, {})
    streams = _streams("cpu", 42)
    checkpoint.resume(tmp_path, cfg, 42, layer, opt, schedule, streams=streams)
    assert not streams
