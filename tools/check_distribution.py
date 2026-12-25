"""Validate the public release archives without importing or extracting them."""

from pathlib import Path
import sys
import tarfile
import zipfile


def audit(dist):
    (wheel,) = dist.glob("*.whl")
    (source,) = dist.glob("*.tar.gz")
    required = {
        "spinreach/__init__.py",
        "spinreach/cli.py",
        "spinreach/splus.py",
        "spinreach/l4.py",
        "spinreach/pearson.json",
        "spinreach/inference.py",
    }
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        assert required <= names, required - names
        assert any(p.endswith("/licenses/LICENSE") for p in names)
        for p in names:
            assert p.split("/")[0].endswith(".dist-info") or (
                p.startswith("spinreach/") and (p.endswith(".py") or p == "spinreach/pearson.json")
            ), p
    with tarfile.open(source) as tar:
        members = tar.getmembers()
        assert not any(m.issym() or m.islnk() for m in members)
        names = {m.name.split("/", 1)[1] for m in members if m.isfile()}
        public = required | {
            "CITATION.cff",
            "CONTRIBUTING.md",
            "CHANGELOG.md",
            "LICENSE",
            "README.md",
            "API.md",
            "GUIDE.md",
            "assets/sampling-cost.svg",
            "assets/threshold.svg",
            "assets/monitor.png",
            "assets/reach.svg",
            "assets/orders.svg",
            "configs/ising3d_l4.yaml",
            "configs/ising.yaml",
            "configs/hpo.yaml",
            "tools/monitor/LICENSE",
            "tools/monitor/Cargo.toml",
            "tools/monitor/Cargo.lock",
            "tools/monitor/src/main.rs",
            "tools/monitor/src/hpo/mod.rs",
            "tools/monitor/src/hpo/views.rs",
            "tests/test_hpo.py",
            "tests/test_spinreach.py",
            "tests/test_recipes.py",
        }
        assert public <= names, public - names
        allowed = public | {
            "PKG-INFO",
            "MANIFEST.in",
            "pyproject.toml",
            "setup.cfg",
            "tools/check_distribution.py",
            "tools/smoke_training.py",
        }
        for p in names:
            if p in allowed or p.startswith("spinreach.egg-info/"):
                continue
            assert (p.startswith("spinreach/") and p.endswith(".py")) or (
                p.startswith("tools/monitor/src/") and p.endswith(".rs")
            ), p
    print("Public wheel and source archive passed")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
