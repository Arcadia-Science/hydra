"""Shared conventions for the pub 1 data producers: output paths, manifests, claims, mockup plotting.

Each producer writes to <outputs>/pub1/<figure>/ (hydra_jacobian.config.outputs_dir(), $HYDRA_OUTPUTS; gitignored):
  - its data files (CSV / NPZ / JSON);
  - manifest.json: every data file's name, SHA-256, and row count (CSV) or array shapes (NPZ) or top-level keys (JSON),
    plus the git commit, the environment, and the config values used. Copied to pub1/manifests/<figure>.json
    (committed; $HYDRA_MANIFESTS overrides the directory).
  - claims.json: every number the pub text or captions state from that figure, as {name, value, pub_text_location}.
    tests/test_pub_claims.py checks each against tests/pub_claims_expected.json.
Mockups (the plot steps: fig*_plot.py and plot.py) go to <outputs>/pub1/<figure>/mockups/ and are not in the manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hydra_jacobian.config import REPO_ROOT, manifests_dir, outputs_dir


def out_dir(figure: str) -> Path:
    d = outputs_dir() / "pub1" / figure
    d.mkdir(parents=True, exist_ok=True)
    return d


def mockup_dir(figure: str) -> Path:
    d = out_dir(figure) / "mockups"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cell(v: Any) -> Any:
    """CSV cell: numpy scalars as Python values, floats at full precision (repr), NaN as empty."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return "" if np.isnan(v) else repr(v)
    return v


def write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows([[_cell(v) for v in row] for row in rows])
    return path


def write_json(path: Path, obj: Any) -> Path:
    path.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n")
    return path


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.name
    raise TypeError(f"not JSON serializable: {type(o)}")


def _describe(path: Path) -> dict[str, Any]:
    d: dict[str, Any] = {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    if path.suffix == ".csv":
        with open(path, newline="") as f:
            d["rows"] = sum(1 for _ in csv.reader(f)) - 1
    elif path.suffix == ".npz":
        with np.load(path) as z:
            d["arrays"] = {k: list(z[k].shape) for k in z.files}
    elif path.suffix == ".json":
        obj = json.loads(path.read_text())
        d["keys"] = sorted(obj) if isinstance(obj, dict) else f"list[{len(obj)}]"
    return d


def environment() -> dict[str, str]:
    import scipy
    import torch

    cpu = platform.processor() or platform.machine()
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                             check=True).stdout.strip() or cpu
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
            "python": sys.version.split()[0], "os": platform.platform(), "cpu": cpu}


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                             check=True).stdout.strip()
        # pub1/manifests/ is excluded: each producer rewrites its own copy there during a run.
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!pub1/manifests"],
                               cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_manifest(figure: str, files: Sequence[Path], config: Mapping[str, Any]) -> Path:
    manifest = {"figure": figure, "git_commit": git_commit(), "environment": environment(),
                "config": dict(config), "files": [_describe(Path(p)) for p in sorted(files, key=lambda p: Path(p).name)]}
    path = write_json(out_dir(figure) / "manifest.json", manifest)
    mdir = manifests_dir()
    mdir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, mdir / f"{figure}.json")
    return path


def write_claims(figure: str, claims: Sequence[Mapping[str, Any]]) -> Path:
    names = [c["name"] for c in claims]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate claim names in {figure}")
    for c in claims:
        if set(c) != {"name", "value", "pub_text_location"}:
            raise ValueError(f"claim must have name, value, pub_text_location: {c}")
    return write_json(out_dir(figure) / "claims.json", list(claims))


def claim(name: str, value: Any, location: str) -> dict[str, Any]:
    return {"name": name, "value": value, "pub_text_location": location}


def network_floors() -> dict[str, Any]:
    """The Part 2 per-network floors and comparisons, from pub1/part2_boolean/network_floors.py's last run:
    {"floors": {network key: floor}, "comparisons": {comparison id: {..., "floor": larger of the two floors}}}."""
    path = outputs_dir() / "pub1" / "network_floors" / "network_floors.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run python -m pub1.part2_boolean.network_floors first")
    return json.loads(path.read_text())


# ---------------------------------------------------------------- mockups (plot steps only)


def plot_style() -> str:
    """Apply arcadia-pycolor styling if installed; return which style is in use."""
    try:
        import arcadia_pycolor as apc  # type: ignore[import-not-found]

        apc.mpl.setup()
        return "arcadia-pycolor"
    except Exception:  # noqa: BLE001  (missing package or API differences: fall back to defaults)
        return "matplotlib defaults"


def save_mockup(fig: Any, figure: str, stem: str) -> list[Path]:
    d = mockup_dir(figure)
    paths = [d / f"{stem}.svg", d / f"{stem}.png"]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], dpi=200, bbox_inches="tight")
    return paths


def panel_label(ax: Any, letter: str) -> None:
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="left")
