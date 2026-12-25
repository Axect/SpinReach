"""Short CPU integration exercise for CI, not a scientific measurement."""

from pathlib import Path
from functools import partial
import subprocess
import json
import tempfile
import yaml
import torch
from spinreach import RunConfig, train, load_model


def cli(*args):
    return json.loads(subprocess.check_output(["spinreach", *map(str, args)], text=True))


def main(root):
    config = root / "tiny.yaml"
    config.write_text(
        yaml.safe_dump(
            dict(
                data=dict(system="ising3d", L=4, order="kr"),
                epochs=2,
                batch_size=2,
                steps_per_epoch=1,
                betas=[0.22],
                seeds=[125],
                device="cpu",
            )
        )
    )

    def stop_after_one(row):
        if row["epoch"] == 1:
            raise InterruptedError("stop after checkpoint")

    models = []
    for recipe, width in [("splus", 22), ("splus", 23), ("adamw", 23)]:
        out = root / f"{recipe}-{width}"
        args = ("train", config, "--recipe", recipe, "--width", width, "--output", out)
        (path,) = cli(*args)["models"]
        assert Path(path).is_file() and (out / "125/latest_model.pt").is_file()
        if width == 23:
            interrupted = root / f"interrupted-{recipe}"
            cfg = RunConfig.from_yaml(config, recipe=recipe, width=width)

            try:
                train(cfg, interrupted, callbacks=[stop_after_one])
            except InterruptedError:
                pass
            else:
                raise AssertionError("training did not stop")
            # A crash while appending the next epoch leaves a torn CSV record.
            metrics = interrupted / "125/metrics.csv"
            with metrics.open("ab") as f:
                f.write(b"125,2,0.")
            (resumed,) = cli(
                "train",
                config,
                "--recipe",
                recipe,
                "--width",
                width,
                "--output",
                interrupted,
                "--resume",
            )["models"]
            assert metrics.read_bytes() == (out / "125/metrics.csv").read_bytes()
            torch.testing.assert_close(
                load_model(resumed).state_dict(), load_model(path).state_dict(), rtol=0, atol=0
            )
        models.append(path)
    # Exercise the production catch policy: one FP32 gradient norm overflows,
    # then the other grid point must still complete. No mocked trainer.
    search = root / "search.yaml"
    search.write_text(
        yaml.safe_dump(
            dict(
                study_name="numerics",
                trials=2,
                seed=42,
                sampler="grid",
                pruner="none",
                search_space={"alpha": {"type": "categorical", "choices": [0.01, 1e30]}},
            )
        )
    )
    result = cli("hpo", config, search, "--output", root / "study")
    assert result["counts"] == {"FAIL": 1, "COMPLETE": 1}
    assert result["best"]["params"]["alpha"] == 0.01
    from dataclasses import replace
    from spinreach import WindowMLP, Lattice
    from spinreach.physics import NonFiniteTraining

    invalid = WindowMLP(Lattice(3), hidden_dim=8)
    with torch.no_grad():
        invalid.w_out.bias.fill_(torch.nan)
    try:
        invalid.sample(2, 0.4)
    except NonFiniteTraining:
        pass
    else:
        raise AssertionError("invalid Ising logits returned spins")
    small = RunConfig(
        Lattice(3), hidden_dim=12, heads=3, batch_size=3, steps_per_epoch=1, epochs=2, betas=(0.2,)
    )

    def make_pair(model, cfg):
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
        return opt, torch.optim.lr_scheduler.StepLR(opt, 1)

    custom = partial(train, optimization=make_pair, optimization_id="sgd-step1")
    for recipe in ("adamw", "splus"):
        base = small.with_recipe(recipe)
        (full,) = custom(base, root / recipe)
        interrupted = root / f"partial-{recipe}"
        try:
            custom(base, interrupted, callbacks=[stop_after_one])
        except InterruptedError:
            pass
        else:
            raise AssertionError("custom training did not stop")
        (restored,) = custom(base, interrupted, resume=True)
        torch.testing.assert_close(
            load_model(full).state_dict(), load_model(restored).state_dict(), rtol=0, atol=0
        )
        if recipe == "splus":
            (changed,) = custom(replace(small, betas=(0.2, 0.3)), root / "other-grid")
            torch.testing.assert_close(
                load_model(full).state_dict(), load_model(changed).state_dict(), rtol=0, atol=0
            )
    draws = root / "samples.npy"
    sampled = cli(
        "sample", models[1], "--beta", 0.22, "--count", 11, "--batch-size", 4, "--output", draws
    )
    rescored = cli("score", models[1], draws, "--beta", 0.22, "--batch-size", 3)
    assert sampled["n"] == rescored["n"] == 11
    assert abs(sampled["mean_log_prob"] - rescored["mean_log_prob"]) < 1e-4
    result = cli("compare-l4", *models[:2], "--count", 8)
    for width in (22, 23):
        arm = result["models"][str(width)]
        assert len(arm["grid"]) == 8 and all(0 < row["ess"] <= 1.000001 for row in arm["grid"])
        assert len(arm["presence"]["predicted"]) == (8 if width == 22 else 0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
        main(Path(d))
