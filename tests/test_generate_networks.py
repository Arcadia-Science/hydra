"""The Part 2 boolean networks regenerate byte-identically from pub1/part2_boolean/generate_networks/ (make networks).

Runs the five generation scripts in order (Phase 3 reads Phase 2's output) into a temporary $HYDRA_OUTPUTS, then
compares the SHA-256 of every shipped file in src/hydra_jacobian/data/boolean_networks/ with its regenerated copy.
Each script runs in its own process, as under make, so each starts from a fresh legacy NumPy random state.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

from hydra_jacobian.config import REPO_ROOT

SHIPPED = REPO_ROOT / "src" / "hydra_jacobian" / "data" / "boolean_networks"
SCRIPTS = ["generate_redundancy_phase2", "generate_redundancy_phase3", "generate_redundancy_phase3_extended",
           "generate_phase3_function_isolation", "generate_phase3_relabel_sanity"]
N_SHIPPED = 39


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_networks_regenerate_byte_identical(tmp_path):
    env = {**os.environ, "HYDRA_OUTPUTS": str(tmp_path)}
    for script in SCRIPTS:
        subprocess.run([sys.executable, "-m", f"pub1.part2_boolean.generate_networks.{script}"], cwd=REPO_ROOT,
                       env=env, check=True, capture_output=True)
    out = tmp_path / "pub1" / "networks"
    shipped = sorted(p.relative_to(SHIPPED) for p in SHIPPED.glob("redundancy_phase*/*") if p.is_file())
    assert len(shipped) == N_SHIPPED
    missing = [str(p) for p in shipped if not (out / p).exists()]
    assert not missing, f"not regenerated: {missing}"
    differ = [str(p) for p in shipped if _sha256(out / p) != _sha256(SHIPPED / p)]
    assert not differ, f"regenerated files differ from the shipped ones: {differ}"
