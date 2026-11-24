"""Fig 8 data producer: local duplication in AND_or N2_distinct (a) and the three-input XOR groupings (b).

Canonical source(s) in the original research code:
  - scripts/tier2/export_fig8_data.py  — Fig 8 data export (layout reproduced)
  - scripts/tier2/stage_n_and_or_backup.py  — A, B, carrier (8a)
  - scripts/tier2/stage_m_xor_grouping.py  — XOR groupings, S_ij, matched-input S_ij, dW, floor (8b)

Reads: boolnet_data_root; inputs default_rng(42).uniform(0, 1, (2000, 8)) (8a) and (2000, 7) (8b); XOR floor draws
  SeedSequence(42).spawn(20) on grouping A.
Writes: fig8a_local_duplication.csv, fig8b_sij_distributions.csv, fig8b_matched.csv, fig8_meta.json, manifest.json,
  claims.json

Status: PORTED. Thresholds as the original export: zero / non-zero 1e-12, output difference 1e-9, snap 1e-6.
Revised (reviewer revision A3): the pub no longer states dW as a multiple of the floor (0.74×); below detection is dW
below the xor3_A floor, which is the larger of the two groupings' floors (network_floors.py, comparison
fig8b_xor_groupings).
"""

from __future__ import annotations

import numpy as np
import torch

from hydra_jacobian import booleannet as bn
from hydra_jacobian.ablation import carrier, followed_input
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.distances import boolean_input_draws, dw, dw_ratio, sampling_floor
from hydra_jacobian.similarity import matched_sij, sij_values, unit_jacobians
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

FIGURE = "fig8"
ZERO_TOL, NNZ_TOL, DF_TOL, SNAP_TOL, DEAD = 1e-12, 1e-12, 1e-9, 1e-6, 1e-10
XOR_GRID = {"-1": -1.0, "-1/3": -1 / 3, "1/3": 1 / 3, "1": 1.0}
X = ["x0", "x1", "x2", "x3"]


def snap(s: np.ndarray) -> np.ndarray:
    vals = np.array(list(XOR_GRID.values()))
    dist = np.abs(s[:, None] - vals[None, :])
    lab = np.array(list(XOR_GRID))[dist.argmin(1)].astype(object)
    lab[dist.min(1) > SNAP_TOL] = "off_grid"
    lab[np.isnan(s)] = "NaN"
    return lab


def main() -> None:
    root = boolnet_data_root()
    d, meta = out_dir(FIGURE), {}

    # 8a
    net = bn.load_network("phase3_AND_or_N2rewired2", root=root)
    x8 = np.random.default_rng(42).uniform(0.0, 1.0, (2000, 8))
    J = bn.jacobians(net, x8, causal_only=False)[:, 0, :]
    nnz = (np.abs(J) > NNZ_TOL).sum(1)
    along = followed_input(J, ZERO_TOL)
    with torch.no_grad():
        v = bn.forward(net, torch.as_tensor(x8)).numpy()
    a_val, b_val = v[:, 8], v[:, 9]
    car = carrier(a_val, b_val)
    rows_a = [[k, f"x{along[k]}" if along[k] >= 0 else "none", a_val[k], b_val[k], car[k], int(nnz[k])] for k in range(len(x8))]
    crosstab = {f"x{a}": {c: int(((along == a) & (car == c)).sum()) for c in ("A", "tie", "B")} for a in range(4)}
    outer = np.isin(along, [0, 3])
    meta["8a"] = {"crosstab_along_x_carrier": crosstab, "frac_determined_from_intact": float(outer.mean()),
                  "frac_needs_intervention": float(np.isin(along, [1, 2]).mean()), "frac_ties": float((car == "tie").mean()),
                  "zero_jacobian_count": int((along < 0).sum())}

    # 8b
    x7 = np.random.default_rng(42).uniform(0.0, 1.0, (2000, 7))
    nets = {"XOR(XOR(x0,x1),x2)": bn.xor_grouping_network("A"), "XOR(x0,XOR(x1,x2))": bn.xor_grouping_network("B")}
    Jx = {k: bn.jacobians(n, x7) for k, n in nets.items()}
    S = {k: sij_values(unit_jacobians(j, DEAD)[0]) for k, j in Jx.items()}
    dist_rows = []
    for name, s in S.items():
        lab = snap(s)
        dist_rows += [[name, label, val, int((lab == label).sum()), float((lab == label).mean())]
                      for label, val in XOR_GRID.items()]
    (na, ja), (nb, jb) = Jx.items()
    cos = matched_sij(ja, jb, dead_threshold=ZERO_TOL)
    fa, fb = bn.outputs(nets[na], x7), bn.outputs(nets[nb], x7)
    diff = np.abs(fa - fb)
    rows_b = [[k, *x7[k], cos[k], fa[k], fb[k], diff[k], *ja[k, 0], *jb[k, 0]] for k in range(len(x7))]
    xa = bn.xor_grouping_network("A")
    floor = sampling_floor([sij_values(unit_jacobians(bn.jacobians(xa, xr), DEAD)[0])
                            for xr in boolean_input_draws(dim=xa.n_inputs)]).floor
    dw_ab = dw(S[na], S[nb])
    clab = snap(cos)
    corners = [bn.outputs(n, bn.corners(n)) for n in nets.values()]
    meta["8b"] = {"dW": dw_ab, "floor_p95": floor, "dW_over_floor": dw_ratio(dw_ab, floor),
                  "matched_counts": {k: int((clab == k).sum()) for k in list(XOR_GRID) + ["off_grid", "NaN"]},
                  "n_rerouted": int((clab != "1").sum()), "truth_tables_identical": bool(np.array_equal(*corners)),
                  "n_output_differs": int((diff > DF_TOL).sum())}

    files = [write_csv(d / "fig8a_local_duplication.csv", ["input_idx", "along", "A", "B", "carrier", "n_nonzero"], rows_a),
             write_csv(d / "fig8b_sij_distributions.csv", ["network", "sij_value_label", "sij_value", "n_pairs", "fraction"],
                       dist_rows),
             write_csv(d / "fig8b_matched.csv", ["input_idx", "x0", "x1", "x2"] + [f"noise{k}" for k in range(4)]
                       + ["matched_sij", "out_1", "out_2", "abs_output_diff"] + [f"J1_{c}" for c in range(3)]
                       + [f"J2_{c}" for c in range(3)], rows_b),
             write_json(d / "fig8_meta.json", meta)]
    write_manifest(FIGURE, files, {"n_inputs": 2000, "input_seed": 42, "substrate": "pwl", "zero_tol": ZERO_TOL,
                                   "nnz_tol": NNZ_TOL, "output_difference_tol": DF_TOL, "snap_tol": SNAP_TOL,
                                   "dead_threshold": DEAD, "xor_floor": {"network": "xor3_A", "n_draws": 20, "seed": 42},
                                   "boolnet_data_root": "$HYDRA_BOOLNET_DATA"})
    m8a, m8b = meta["8a"], meta["8b"]
    ca, cb = "Fig 8 caption (a)", "Fig 8 caption (b)"
    used = {k for k, n in m8b["matched_counts"].items() if n > 0}
    write_claims(FIGURE, [
        claim("a_frac_determined_from_intact", m8a["frac_determined_from_intact"], ca + "; text line 251: '17%'"),
        claim("a_frac_needs_intervention", m8a["frac_needs_intervention"], ca + "; text line 251: '83%'"),
        claim("a_x0_row_A_always_wins", crosstab["x0"]["tie"] == crosstab["x0"]["B"] == 0, ca),
        claim("a_x3_row_B_always_wins", crosstab["x3"]["tie"] == crosstab["x3"]["A"] == 0, ca),
        claim("a_frac_pathways_identical", m8a["frac_ties"], "Text line 251: 'identical values at half of all inputs'"),
        claim("b_dW", m8b["dW"], cb + ": 'dW = 0.0077'"),
        claim("b_below_detection", m8b["dW_over_floor"] < 1, cb + ": 'below detection'"),
        claim("b_n_rerouted", m8b["n_rerouted"], cb + ": '1,345 of 2,000 inputs are routed differently'"),
        claim("b_matched_values_are_minus_third_third_one", used == {"-1/3", "1/3", "1"}, cb + ": '(Sij = −1/3, 1/3, 1)'"),
        claim("b_identical_truth_tables", m8b["truth_tables_identical"], cb + ": 'identical truth tables'"),
        claim("b_xor_sampling_floor", floor, "Methods, Sij, dW, and the sampling floor: '(0.0104)'"),
    ])
    print(meta)


if __name__ == "__main__":
    main()
