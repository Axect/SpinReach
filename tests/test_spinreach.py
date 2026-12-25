from dataclasses import replace
from pathlib import Path
import json
import sys

import numpy as np
import pytest
import torch

import spinreach as sr
from spinreach import checkpoint, cli


def test_geometry_and_energy():
    torus = sr.Lattice(4, order="folded-shell")
    assert torus.threshold == 7
    assert sr.Lattice(4, order="snake").threshold == 13
    assert sr.Lattice(4, boundary="open").threshold == 4
    model = sr.LatticeGPT(torus, depth=2)
    assert (model.width, model.reach) == (4, 7)
    x = torch.ones(2, 4, 4)
    x[1, 0, 0] = -1
    assert model.energy(x).tolist() == [-32, -24]
    result = model(x, 0.4)
    assert torch.isfinite(result[0]) and torch.isneginf(result[1])
    with pytest.raises(ValueError, match="beta"):
        model(x, [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="spin value"):
        model(x * 0.5, 0.4)


@pytest.mark.parametrize("system,pin", [("ising2d", 1), ("potts3", 0), ("clock12", 0)])
def test_inference_export_is_self_contained(system, pin, tmp_path):
    model = sr.WindowMLP(sr.Lattice(3, system=system, boundary="open"), width=2).eval()
    x = torch.full((2, 9), pin)
    path = tmp_path / "model.pt"
    sr.save_model(model, path)
    restored = sr.load_model(path)
    assert restored.lattice == model.lattice and restored.reach == 2
    torch.testing.assert_close(restored(x, [0.3, 0.5]), model.log_prob(x, [0.3, 0.5]))
    assert restored.energy(x).tolist() == [-12, -12]
    assert sr.mixed_difference(restored, x, 0.4, (1, 8)).abs().max() < 1e-5
    with pytest.raises(ValueError):
        sr.mixed_difference(restored, x, 0.4, (0, 1))


def test_fixed_batch_preflight_preserves_rng():
    cfg = sr.RunConfig.from_yaml(Path(__file__).parents[1] / "configs/ising.yaml")
    before = torch.get_rng_state()
    result = sr.preflight(cfg, "cpu")
    assert result["threshold"] == 7 and not result["below_threshold"]
    assert torch.equal(before, torch.get_rng_state())
    for options in (
        {"width": 0},
        {"betas": [0.0]},
        {"net": "WindowMLP", "depth": 2},
        {"seeds": [42, 42]},
        {"batch_size": 1},
    ):
        with pytest.raises(ValueError):
            replace(cfg, **options)


def test_resume_identity_without_training(tmp_path):
    cfg = sr.RunConfig(sr.Lattice(3), net="WindowMLP", epochs=2, recipe="adamw")
    model = cfg.model()
    opt = torch.optim.AdamW(model.parameters())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2)
    original = model.pos_embed.detach().clone()
    checkpoint.checkpoint(tmp_path, cfg, 42, model, opt, sched, 1, {"val_loss": -1.0})
    with torch.no_grad():
        model.pos_embed.zero_()
    for other, key in [(replace(cfg, lr=0.1), 42), (cfg, 43)]:
        with pytest.raises(ValueError, match="mismatch"):
            checkpoint.resume(tmp_path, other, key, model, opt, sched)
    assert checkpoint.resume(tmp_path, cfg, 42, model, opt, sched) == 1
    torch.testing.assert_close(model.pos_embed, original)
    with pytest.raises(ValueError, match="export"):
        sr.load_model(tmp_path / "latest_model.pt")


def test_cli_scores_fixed_inputs(tmp_path, monkeypatch, capsys):
    model = sr.LatticeGPT(sr.Lattice(3))
    sr.save_model(model, tmp_path / "export.pt")
    np.save(tmp_path / "fixed.npy", np.ones((2, 3, 3), dtype=np.int8))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "spinreach",
            "score",
            str(tmp_path / "export.pt"),
            str(tmp_path / "fixed.npy"),
            "--beta",
            "0.4",
        ],
    )
    cli.main()
    output = json.loads(capsys.readouterr().out)
    assert output["mean_energy"] == -18 and output["n"] == 2
    assert "ess_fraction" not in output
    assert sr.ess_fraction(torch.tensor([100.0, 100.0])).item() == 1.0


@pytest.mark.parametrize("system", ["ising2d", "ising3d", "potts3", "clock12"])
def test_cached_logits_and_reach(system):
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(7)
        lat = sr.Lattice(4, system=system, order="kr")
        net = sr.LatticeGPT(lat, width=3, depth=2).eval()
        tokens = (torch.arange(lat.n_sites)[None, :] + int(lat.q == 2)) % lat.q
        c = net.temp_mlp(torch.ones(1, 1, 1))
        logits = net.full(tokens, c)
        for i, z in net.decode(tokens, c):
            torch.testing.assert_close(z, logits[:, i], atol=2e-6, rtol=2e-5)
        changed = tokens.clone()
        changed[0, 2] = (changed[0, 2] + 1) % lat.q
        other = net.full(changed, c)
        torch.testing.assert_close(other[:, :3], logits[:, :3])
        last = 2 + net.reach
        assert not torch.allclose(other[:, last], logits[:, last])
        torch.testing.assert_close(other[:, last + 1 :], logits[:, last + 1 :])


def test_streaming_and_export_range(tmp_path):
    from spinreach.inference import infer, reduce_batches
    import io

    model = sr.WindowMLP(sr.Lattice(3), width=2).eval()
    model.training_beta_range = (0.1, 0.5)
    path = tmp_path / "model.pt"
    sr.save_model(model, path)
    restored = sr.load_model(path)
    x = torch.ones((5, 9), dtype=torch.long)
    x[1::2, 1::2] = -1
    with pytest.warns(UserWarning, match="extrapolating"):
        restored(x, 0.6)
    with torch.inference_mode():
        buf = io.BytesIO()
        reduced = reduce_batches(restored, 0.25, x.split(2), buf)
        lp = restored(x, 0.25)
        assert reduced["ess_fraction"] == pytest.approx(
            sr.ess_fraction(-0.25 * restored.energy(x) - lp).item(), abs=1e-6
        )
        assert buf.getvalue() == x.numpy().tobytes()
        np.save(tmp_path / "bank.npy", x.numpy())
        assert infer(restored, 0.25, batch_size=2, source=tmp_path / "bank.npy")[
            "mean_log_prob"
        ] == pytest.approx(lp.mean().item())
    with pytest.raises(FileExistsError):
        infer(restored, 0.25, batch_size=2, output=path, count=4)


def test_checkpoint_and_model_permissions(tmp_path):
    import os

    if os.name != "posix":
        pytest.skip("POSIX file modes")
    previous = os.umask(0o027)
    try:
        sr.save_model(sr.WindowMLP(sr.Lattice(3), width=2), tmp_path / "model.pt")
        checkpoint.atomic_save({"epoch": 1}, tmp_path / "latest_model.pt")
    finally:
        os.umask(previous)
    assert (tmp_path / "model.pt").stat().st_mode & 0o777 == 0o640
    assert (tmp_path / "latest_model.pt").stat().st_mode & 0o777 == 0o600


def test_output_reservation_without_hardlinks(tmp_path, monkeypatch):
    import os
    from spinreach.inference import save_draws

    model = sr.WindowMLP(sr.Lattice(3), width=2).eval()
    x = torch.ones((3, 9), dtype=torch.long)
    target = tmp_path / "draws.npy"
    with monkeypatch.context() as ctx, torch.inference_mode():
        ctx.delattr(os, "link", raising=False)
        previous = os.umask(0o027)
        try:
            save_draws(model, 0.4, x.split(2), target, len(x))
        finally:
            os.umask(previous)
    np.testing.assert_array_equal(np.load(target, allow_pickle=False), x.numpy())
    if os.name == "posix":
        assert target.stat().st_mode & 0o777 == 0o640
    content = target.read_bytes()
    with pytest.raises(FileExistsError):
        save_draws(model, 0.4, [], target, 3)
    assert target.read_bytes() == content


def test_failed_draw_reservation_cleanup(tmp_path):
    target = tmp_path / "sample.npy"
    with pytest.raises(InterruptedError):
        with checkpoint.atomic_writer(target, exclusive=True) as f:
            assert target.stat().st_size == 0
            f.write(b"partial")
            raise InterruptedError("interrupted draw")
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileExistsError):
        with checkpoint.atomic_writer(target, exclusive=True) as f:
            target.write_bytes(b"other writer")
            f.write(b"ours")
    assert target.read_bytes() == b"other writer"
    (recovered,) = tmp_path.glob(".sample.npy.*")
    assert recovered.read_bytes() == b"ours"


@pytest.mark.parametrize("network", ["WindowMLP", "LatticeGPT"])
def test_custom_architecture_roundtrip(tmp_path, network):
    cfg = sr.RunConfig(
        sr.Lattice(3),
        net=network,
        hidden_dim=24,
        heads=3 if network == "LatticeGPT" else None,
        width=3,
    )
    model = cfg.model().eval()
    x = torch.ones((2, 9), dtype=torch.long)
    x[1, 3] = -1
    sr.save_model(model, tmp_path / "small.pt")
    restored = sr.load_model(tmp_path / "small.pt")
    torch.testing.assert_close(restored(x, 0.4), model(x, 0.4))
    with torch.inference_mode():
        tokens = (x + 1) // 2
        cond = restored.temp_mlp(torch.ones(2, 1, 1))
        logits = restored.full(tokens, cond)
        for i, z in restored.decode(tokens, cond):
            torch.testing.assert_close(z, logits[:, i], atol=2e-6, rtol=2e-5)


def test_input_limits_and_invalid_logits():
    from spinreach.models import _ising_probability

    for boundary in ("wrap_v", "wrap_h"):
        with pytest.raises(ValueError, match="cubic"):
            sr.bonds(4, boundary, 3)
    with pytest.raises(ValueError, match="divide"):
        sr.LatticeGPT(sr.Lattice(4), hidden_dim=16, heads=3)
    model = sr.WindowMLP(sr.Lattice(3), hidden_dim=8)
    for states in [(1.2, -1), (1, 0), (True, -1)]:
        with pytest.raises(ValueError, match="integer spin"):
            sr.mixed_difference(model, torch.ones(1, 9), 0.4, (2, 3), states)
    for bad in (torch.nan, torch.inf, -torch.inf):
        finite = torch.tensor(True)
        _ising_probability(torch.tensor([[0.0, bad]]), finite)
        assert _ising_probability(torch.zeros(1, 2), finite).item() == 0.5
        assert not finite


def test_observables_and_importance_weights():
    model = sr.WindowMLP(sr.Lattice(3), hidden_dim=8)
    with torch.no_grad():
        model.w_out.weight.zero_()
        model.w_out.bias.zero_()
    x = torch.ones(2, 3, 3, dtype=torch.long)
    x[1, 1, 1] = -1
    obs = {"center": lambda b: b[:, 4]}
    raw = sr.evaluate(model, x, 0.25, observables=obs)
    assert raw["center"] == 0 and raw["energy_per_site"].item() == pytest.approx(-14 / 9)
    weighted = sr.evaluate(model, x, 0.25, observables=obs, reweight=True)
    assert weighted["center"].item() == pytest.approx(np.tanh(1.0))
    assert weighted["ess_fraction"].item() == pytest.approx(1 / (1 + np.tanh(1.0) ** 2))
    with pytest.raises(ValueError, match="one finite"):
        sr.evaluate(model, x, 0.25, observables={"bad": lambda b: b})
    with pytest.raises(ValueError, match="pinned"):
        sr.evaluate(model, -x, 0.25)
