"""Regenerate tests/fixtures/ablation_golden.npz from the ORIGINAL hydra/ ablation outputs.

For regeneration only; not part of the test suite. Reads hydra/ and never writes to it (no imports from hydra/,
so no bytecode).

The Part 3 originals are expensive end to end (scripts/function_a/single_unit_ablation.py also computes per-network
sampling floors and ring sweeps for 480 ablations), so the golden values are their stored outputs, written by those
scripts:
  - results/function_a/single_unit_ablation/ablation_results.csv (single_unit_ablation.main, 480 rows): the
    per-ablation columns hydra_jacobian.ablation.single_unit_ablations reproduces.
  - results/tier2/stage_n_and_or_backup/stage_n_data.npz (stage_n_and_or_backup.main): inputs, node values A and B,
    carrier, intact and B-ablated Jacobians, matched-input S_ij.
  - data/fig8a_local_duplication.csv (export_fig8_data.panel_8a): the "along" label per input.
Network weights for Part 3 come from tests/fixtures/polytopes_golden.npz.

Usage (from the repository root): python scripts/make_golden_ablation.py [path/to/hydra]
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "ablation_golden.npz"
INT_COLS = ["seed", "width", "layer", "unit", "n_active_inputs", "Pc_before", "Pc_after", "n_CP_merges", "n_CP_splits",
            "P_before", "P_after", "n_CP_affected"]
FLOAT_COLS = ["frac_changed", "max_abs_dJ", "frac_dead", "median_norm_ratio", "max_pred_error",
              "n_changed_outside_halfplane", "dW", "floor_p95"]
BOOL_COLS = ["never_active", "CP_consistency", "prediction_exact"]


def main() -> None:
    out: dict[str, np.ndarray] = {}
    with open(HYDRA / "results/function_a/single_unit_ablation/ablation_results.csv") as f:
        rows = list(csv.DictReader(f))
    for c in INT_COLS:
        out[f"p3_{c}"] = np.array([int(float(r[c])) for r in rows])
    for c in FLOAT_COLS:
        out[f"p3_{c}"] = np.array([float(r[c]) if r[c] != "" else np.nan for r in rows])
    for c in BOOL_COLS:
        out[f"p3_{c}"] = np.array([r[c] == "True" for r in rows])
    out["p3_prediction"] = np.array([r["prediction"] for r in rows])

    n = np.load(HYDRA / "results/tier2/stage_n_and_or_backup/stage_n_data.npz")
    for k in ("inputs", "A", "B", "carrier", "J", "J_ablB", "sij_ablB", "f", "f_ablB"):
        out[f"n_{k}"] = n[k]
    with open(HYDRA / "data/fig8a_local_duplication.csv") as f:
        out["fig8a_along"] = np.array([r["along"] for r in csv.DictReader(f)])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays, {len(rows)} ablation rows)")


if __name__ == "__main__":
    main()
