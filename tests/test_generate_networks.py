"""The Part 2 boolean networks regenerate from pub1/part2_boolean/generate_networks/ (make networks).

Runs the five generation scripts in order (Phase 3 reads Phase 2's output) into a temporary $HYDRA_OUTPUTS, then
compares every shipped file in src/hydra_jacobian/data/boolean_networks/ with its regenerated copy. Each script runs in
its own process, as under make, so each starts from a fresh legacy NumPy random state.

On macOS arm64 (where the shipped files were generated) all 39 files are byte-identical (SHA-256). On other platforms
the network and metadata files are still byte-identical, but the five files of sample statistics (STATS: float32 means
and differences over 10,000 samples) differ in the last bits, because float32 reductions round differently with other
SIMD widths and float32 exp differs in the last bit (seen on Linux x86_64 in CI). Those are compared as JSON: same
structure and non-float values, floats within FLOAT_TOL, and fractions of samples above a threshold (frac_*) within
FRAC_TOL, since a sample within float32 rounding of the threshold can land on either side (1-2 of 10,000 in CI).
"""

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from hydra_jacobian.config import REPO_ROOT

SHIPPED = REPO_ROOT / "src" / "hydra_jacobian" / "data" / "boolean_networks"
SCRIPTS = ["generate_redundancy_phase2", "generate_redundancy_phase3", "generate_redundancy_phase3_extended",
           "generate_phase3_function_isolation", "generate_phase3_relabel_sanity"]
N_SHIPPED = 39
STATS = {"redundancy_phase2/cross_variant_summary.json", "redundancy_phase2/validation.json",
         "redundancy_phase3/validation.json", "redundancy_phase3/validation_extended.json",
         "redundancy_phase3/validation_function_isolation.json"}
FLOAT_TOL = {"rel_tol": 1e-5, "abs_tol": 1e-7}
FRAC_TOL = 5 / 10_000  # five samples
REFERENCE = platform.system() == "Darwin" and platform.machine() == "arm64"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_mismatches(a, b, where: str = "") -> list[str]:
    """Paths at which two parsed JSON values differ (floats within FLOAT_TOL, frac_* within FRAC_TOL, count as equal)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return [f"{where}: keys differ"]
        return [m for k in a for m in _json_mismatches(a[k], b[k], f"{where}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: lengths differ"]
        return [m for i, (x, y) in enumerate(zip(a, b, strict=True)) for m in _json_mismatches(x, y, f"{where}[{i}]")]
    if isinstance(a, float) and isinstance(b, float):
        tol = {"rel_tol": 0.0, "abs_tol": FRAC_TOL} if where.rsplit("/", 1)[-1].startswith("frac_") else FLOAT_TOL
        return [] if math.isclose(a, b, **tol) else [f"{where}: {a!r} != {b!r}"]
    return [] if type(a) is type(b) and a == b else [f"{where}: {a!r} != {b!r}"]


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("outputs")
    env = {**os.environ, "HYDRA_OUTPUTS": str(out)}
    for script in SCRIPTS:
        subprocess.run([sys.executable, "-m", f"pub1.part2_boolean.generate_networks.{script}"], cwd=REPO_ROOT,
                       env=env, check=True, capture_output=True)
    return out / "pub1" / "networks"


def _shipped() -> list[str]:
    return sorted(str(p.relative_to(SHIPPED)) for p in SHIPPED.glob("redundancy_phase*/*") if p.is_file())


def test_every_shipped_file_is_regenerated(regenerated):
    shipped = _shipped()
    assert len(shipped) == N_SHIPPED
    assert STATS <= set(shipped)
    missing = [p for p in shipped if not (regenerated / p).exists()]
    assert not missing, f"not regenerated: {missing}"


def test_networks_and_metadata_byte_identical(regenerated):
    differ = [p for p in _shipped() if p not in STATS and _sha256(regenerated / p) != _sha256(SHIPPED / p)]
    assert not differ, f"regenerated files differ from the shipped ones: {differ}"


def test_sample_statistics(regenerated):
    if REFERENCE:
        differ = [p for p in sorted(STATS) if _sha256(regenerated / p) != _sha256(SHIPPED / p)]
        assert not differ, f"regenerated files differ from the shipped ones (macOS arm64): {differ}"
    else:
        bad = {p: m for p in sorted(STATS) if (m := _json_mismatches(json.loads((SHIPPED / p).read_text()),
                                                                     json.loads((regenerated / p).read_text())))}
        assert not bad, f"sample statistics differ beyond {FLOAT_TOL} (frac_*: {FRAC_TOL}): {bad}"
