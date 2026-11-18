"""Table 1 data producer: dW, matched-input S_ij, output differences, and truth-table corners for eight network pairs.

Canonical source(s) in the original research code:
  - scripts/tier2/stage_e_pwl_ladder.py  — the eight pairs (rungs R1-R8), dW and matched-input cosine (pwl, float64)
  - scripts/tier2/stage_j_output_baseline.py  — output differences per rung
  - scripts/tier2/stage_l_truth_tables.py  — exact outputs at the 16 truth-table corners
  - scripts/tier2/stage_f_pwl_noise_floor.py  — the AND_mean N2_duplicate sampling floor (0.00102)
  (scripts/tier2/phase3_full_matrix_analysis.py, the scaffold's candidate, is a smooth float32 analysis of different
  networks and did not produce Table 1.)

Reads: boolnet_data_root ($HYDRA_BOOLNET_DATA); inputs default_rng(42).uniform(0, 1, (2000, 8)); floor draws
  SeedSequence(42).spawn(20); dead threshold 1e-10; output-difference tolerance 1e-10.
Writes: table1.csv, table1_meta.json, manifest.json, claims.json

Status: PORTED (Table 1 rule, migration map: pwl, float64, shared 2,000 inputs, AND_mean N2_duplicate floor).
"""

from __future__ import annotations

import numpy as np

from hydra_jacobian import booleannet as bn
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.distances import boolean_input_draws, dw, dw_ratio, sampling_floor
from hydra_jacobian.similarity import matched_sij, sij_values, unit_jacobians
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

FIGURE = "table1"
N_INPUTS, SEED, DEAD, DF_TOL = 2000, 42, 1e-10, 1e-10
LOC = "Table 1 (pub draft line 210-219)"
# (row, label, network A, network B, pub "same continuous function?")
PAIRS = [
    (1, "AND_mean: N2_duplicate vs. N2_duplicate (control)", "phase2_AND_mean_N2", "phase2_AND_mean_N2", True),
    (2, "AND_mean: N2_duplicate vs. N2_duplicate_alt", "phase2_AND_mean_N2", "phase3_AND_mean_N2rewired", True),
    (3, "OR_mean: N2_duplicate vs. N2_duplicate_alt", "phase3_OR_mean_N2", "phase3_OR_mean_N2rewired", True),
    (4, "OR_or: N2_duplicate vs. N2_distinct", "phase3_OR_or_N2", "phase3_OR_or_N2rewired2", True),
    (5, "AND_mean: N2_duplicate vs. N2_distinct", "phase2_AND_mean_N2", "phase3_AND_mean_N2rewired2", False),
    (6, "OR_mean: N2_duplicate vs. N2_distinct", "phase3_OR_mean_N2", "phase3_OR_mean_N2rewired2", False),
    (7, "AND_or: N2_duplicate vs. N2_distinct", "phase2_AND_or_N2", "phase3_AND_or_N2rewired2", False),
    (8, "XOR_mean: N2_duplicate vs. N2_duplicate_alt", "phase2_XOR_mean_N2", "phase3_XOR_mean_N2rewired", False),
]
FLOOR_NETWORK = "phase2_AND_mean_N2"


def floor(root) -> float:
    net = bn.load_network(FLOOR_NETWORK, root=root)
    values = [sij_values(unit_jacobians(bn.jacobians(net, x), DEAD)[0])
              for x in boolean_input_draws(n_draws=20, n_inputs=N_INPUTS, dim=net.n_inputs, seed=SEED)]
    return sampling_floor(values).floor


def compare(net_a: bn.BooleanNetwork, net_b: bn.BooleanNetwork, x: np.ndarray) -> dict:
    J_a, J_b = bn.jacobians(net_a, x), bn.jacobians(net_b, x)
    U_a, live_a = unit_jacobians(J_a, DEAD)
    U_b, live_b = unit_jacobians(J_b, DEAD)
    if not (live_a.all() and live_b.all()):
        raise ValueError(f"{net_a.name} / {net_b.name}: dead inputs (Methods: no input was dead in any intact network)")
    df = np.abs(bn.outputs(net_a, x) - bn.outputs(net_b, x))
    corners = bn.corners(net_a)
    assert np.array_equal(corners, bn.corners(net_b))
    differ = bn.outputs(net_a, corners) != bn.outputs(net_b, corners)
    return {"dW": dw(sij_values(U_a), sij_values(U_b)), "median_matched_sij": float(np.median(matched_sij(J_a, J_b, DEAD))),
            "mean_output_difference": float(df.mean()), "frac_inputs_output_differs": float((df > DF_TOL).mean()),
            "max_output_difference": float(df.max()), "differing_corners": int(differ.sum()),
            "differing_corner_list": ["".join(str(int(v)) for v in c[net_a.causal_inputs()]) for c in corners[differ]]}


def main() -> None:
    root = boolnet_data_root()
    x = np.random.default_rng(SEED).uniform(0.0, 1.0, (N_INPUTS, 8))
    fl = floor(root)
    rows, claims, meta = [], [], {"floor": fl, "floor_network": FLOOR_NETWORK, "rows": []}
    for row, label, a, b, pub_same in PAIRS:
        r = compare(bn.load_network(a, root=root), bn.load_network(b, root=root), x)
        r["dW_over_floor"] = dw_ratio(r["dW"], fl)
        r["same_continuous_function"] = r["max_output_difference"] <= DF_TOL
        rows.append([row, label, a, b, r["same_continuous_function"], r["differing_corners"], r["dW"],
                     r["dW_over_floor"], r["median_matched_sij"], r["mean_output_difference"],
                     r["frac_inputs_output_differs"], r["max_output_difference"]])
        meta["rows"].append({"row": row, "label": label, "network_a": a, "network_b": b, **r})
        loc = f"{LOC}, row {row} ({label})"
        claims += [claim(f"row{row}_same_continuous_function", bool(r["same_continuous_function"]), loc),
                   claim(f"row{row}_differing_corners", r["differing_corners"], loc),
                   claim(f"row{row}_dW_x_floor", r["dW_over_floor"], loc),
                   claim(f"row{row}_median_matched_sij", r["median_matched_sij"], loc),
                   claim(f"row{row}_mean_output_difference", r["mean_output_difference"], loc),
                   claim(f"row{row}_frac_inputs_output_differs", r["frac_inputs_output_differs"], loc)]
        print(row, label, {k: v for k, v in r.items() if k != "differing_corner_list"}, flush=True)
    nonzero = [m["dW_over_floor"] for m in meta["rows"] if m["dW"] > 0]
    claims += [claim("dW_range_min_x_floor", min(nonzero), "Text after Table 1 (line 225): 'ranged from 22 to 175 times'"),
               claim("dW_range_max_x_floor", max(nonzero), "Text after Table 1 (line 225): 'ranged from 22 to 175 times'")]
    d = out_dir(FIGURE)
    files = [write_csv(d / "table1.csv", ["row", "pair", "network_a", "network_b", "same_continuous_function",
                                          "differing_corners", "dW", "dW_over_floor", "median_matched_sij",
                                          "mean_output_difference", "frac_inputs_output_differs",
                                          "max_output_difference"], rows),
             write_json(d / "table1_meta.json", meta)]
    write_manifest(FIGURE, files, {"n_inputs": N_INPUTS, "input_seed": SEED, "substrate": "pwl", "dtype": "float64",
                                   "dead_threshold": DEAD, "output_difference_tolerance": DF_TOL,
                                   "floor": {"network": FLOOR_NETWORK, "n_draws": 20, "seed": SEED, "quantile": 0.95},
                                   "boolnet_data_root": "$HYDRA_BOOLNET_DATA"})
    write_claims(FIGURE, claims)


if __name__ == "__main__":
    main()
