"""pub1 producer outputs vs the ORIGINAL exports (tests/fixtures/pub1_originals, from scripts/make_golden_pub1.py).

Skipped for a figure whose outputs do not exist yet (run `make all-data`). Columns present in the original are compared
in order: numbers at 1e-12, everything else exactly. Producers may add columns. Documented exceptions (decisions) are
listed per file in SKIP_COLUMNS (not compared) and TOLERANCE (looser absolute tolerance).
"""

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hydra_jacobian.config import outputs_dir

FIX = Path(__file__).parent / "fixtures" / "pub1_originals"
OUT = outputs_dir() / "pub1"
ATOL = 1e-12
# (figure dir, produced file, original file)
FILES = [
    ("fig4", "fig4c_pc_vs_width.csv", "function_a_polytope_count_vs_width.csv"),
    ("fig3", "fig3_same_quadrant_orthogonal_stats.csv", "same_quadrant_orthogonal_stats.csv"),
    ("fig5", "fig5d_polytope_collapse.csv", "fig5d_polytope_collapse.csv"),
    ("fig6", "fig6_sij_fingerprints.csv", "fig6_sij_fingerprints.csv"),
    ("fig7", "fig7ab_matched_sij.csv", "fig7ab_matched_sij.csv"),
    ("fig7", "fig7c_jacobian_map.csv", "fig7c_jacobian_map.csv"),
    ("fig7", "fig7d_confusion.csv", "fig7d_confusion.csv"),
    ("fig7", "fig7e_redundancy.csv", "fig7e_redundancy.csv"),
    ("fig8", "fig8a_local_duplication.csv", "fig8a_local_duplication.csv"),
    ("fig8", "fig8b_sij_distributions.csv", "fig8b_sij_distributions.csv"),
    ("fig8", "fig8b_matched.csv", "fig8b_matched.csv"),
    ("fig10_11_12", "fig10a_polytope_pairs.csv", "fig10a_polytope_pairs.csv"),
    ("fig10_11_12", "fig10bc_polytopes.csv", "fig10bc_polytopes.csv"),
    ("fig10_11_12", "fig10bc_staircase.csv", "fig10bc_staircase.csv"),
    ("fig10_11_12", "fig10d_polytopes_per_mode.csv", "fig10d_polytopes_per_mode.csv"),
    ("fig10_11_12", "fig10e_active_units.csv", "fig10e_active_units.csv"),
    ("fig10_11_12", "fig10fgh_ablations.csv", "fig10fgh_ablations.csv"),
]
SKIP_COLUMNS: dict[str, list[str]] = {}
# The original renormalized mode centers (sensor_vis.compute_mode_centers) before arccos; the port does not, so a mode
# whose center dot product rounds to one step below 1 reads arccos(1 - 2^-53) = 8.5e-7 deg instead of 0 (4.3e-7 deg in
# a median of two); far below the 0.5 deg grid resolution (tests/test_cited_checks.py).
TOLERANCE: dict[str, dict[str, float]] = {"fig10fgh_ablations.csv": {"median_mode_shift_deg": 1e-6,
                                                                     "worst_mode_shift_deg": 1e-6}}


def original(name: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(gzip.decompress((FIX / f"{name}.gz").read_bytes())))


@pytest.mark.parametrize("figure, produced, orig", FILES, ids=[f[1] for f in FILES])
def test_matches_original_export(figure, produced, orig):
    path = OUT / figure / produced
    if not path.exists():
        pytest.skip(f"{path} not found (run make all-data)")
    new, old = pd.read_csv(path), original(orig)
    assert len(new) == len(old), (len(new), len(old))
    for col in old.columns:
        if col in SKIP_COLUMNS.get(produced, []):
            continue
        assert col in new.columns, col
        a, b = new[col], old[col]
        if pd.api.types.is_numeric_dtype(b) and pd.api.types.is_numeric_dtype(a):
            tol = TOLERANCE.get(produced, {}).get(col, ATOL)
            np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=0, atol=tol, equal_nan=True,
                                       err_msg=f"{produced}:{col}")
        else:
            assert (a.fillna("").astype(str) == b.fillna("").astype(str)).all(), f"{produced}:{col}"
