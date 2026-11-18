"""Fig 7 data producer: matched-input S_ij (a, b), the Jacobian map of N2_distinct (c), Jacobian vs output classification
(d), and pathway-B redundancy in AND_or N2_distinct (e).

Canonical source(s) in the original research code:
  - scripts/tier2/export_fig7_data.py  — Fig 7 data export (layout reproduced)
  - scripts/tier2/stage_e_pwl_ladder.py, stage_j_output_baseline.py, stage_n_and_or_backup.py  — the stored arrays it read

Reads: boolnet_data_root; inputs default_rng(42).uniform(0, 1, (2000, 8)).
Writes: fig7ab_matched_sij.csv, fig7c_jacobian_map.csv, fig7d_confusion.csv, fig7e_redundancy.csv, fig7_meta.json,
  manifest.json, claims.json

Status: PORTED. Thresholds as the original export: zero Jacobian ||J|| < 1e-12 (matched_sij dead_threshold), non-zero
Jacobian entry |J| > 1e-12, output difference |Δf| > 1e-9; S_ij snapped to {0, 1} within 1e-6 for panel e counts.
"""

from __future__ import annotations

import numpy as np
import torch

from hydra_jacobian import booleannet as bn
from hydra_jacobian.ablation import carrier, pathway_ablation_value
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.similarity import matched_sij
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

FIGURE = "fig7"
ZERO_TOL, NNZ_TOL, DF_TOL, SNAP_TOL = 1e-12, 1e-12, 1e-9, 1e-6
NODE_A, NODE_B = 8, 9


def main() -> None:
    root = boolnet_data_root()
    x = np.random.default_rng(42).uniform(0.0, 1.0, (2000, 8))
    net = {k: bn.load_network(k, root=root) for k in ("phase2_AND_mean_N2", "phase3_AND_mean_N2rewired2",
                                                       "phase2_XOR_mean_N2", "phase3_XOR_mean_N2rewired",
                                                       "phase3_AND_or_N2rewired2")}
    J = {k: bn.jacobians(n, x) for k, n in net.items()}
    d, meta, rows_ab = out_dir(FIGURE), {"panels": {}}, []
    s = {}
    for panel, a, b in (("7a", "phase2_AND_mean_N2", "phase3_AND_mean_N2rewired2"),
                        ("7b", "phase2_XOR_mean_N2", "phase3_XOR_mean_N2rewired")):
        s[panel] = matched_sij(J[a], J[b], dead_threshold=ZERO_TOL)
        zero = np.isnan(s[panel])
        rows_ab += [[panel, k, v, bool(z)] for k, (v, z) in enumerate(zip(s[panel], zero))]
        meta["panels"][panel] = {"net1": a, "net2": b, "zero_jacobian_count": int(zero.sum())}
    s_ref = matched_sij(J["phase2_AND_mean_N2"], J["phase2_AND_mean_N2"], dead_threshold=ZERO_TOL)

    # c: full 8-input Jacobian of N2_distinct; d: vs output difference to N2_duplicate
    Jc = bn.jacobians(net["phase3_AND_mean_N2rewired2"], x, causal_only=False)[:, 0, :]
    nnz = (np.abs(Jc) > NNZ_TOL).sum(1)
    df = np.abs(bn.outputs(net["phase3_AND_mean_N2rewired2"], x) - bn.outputs(net["phase2_AND_mean_N2"], x))
    differs = df > DF_TOL

    # e: AND_or N2_distinct, B -> 0 (OR combiner)
    eo = net["phase3_AND_or_N2rewired2"]
    with torch.no_grad():
        v = bn.forward(eo, torch.as_tensor(x)).numpy()
    a_val, b_val = v[:, NODE_A], v[:, NODE_B]
    car = carrier(a_val, b_val)
    status = np.select([car == "B", car == "A", car == "tie"], ["B_essential", "B_redundant", "tie"], "?")
    J_int = J["phase3_AND_or_N2rewired2"]
    J_ablB = bn.jacobians(eo, x, ablate={NODE_B: pathway_ablation_value("OR")})
    J_ablA = bn.jacobians(eo, x, ablate={NODE_A: pathway_ablation_value("OR")})
    se = matched_sij(J_int, J_ablB, dead_threshold=ZERO_TOL)
    se_a = matched_sij(J_int, J_ablA, dead_threshold=ZERO_TOL)
    norm_int, norm_abl = np.linalg.norm(J_int[:, 0], axis=1), np.linalg.norm(J_ablB[:, 0], axis=1)
    f0 = bn.outputs(eo, x)
    unchanged_b = np.abs(bn.outputs(eo, x, ablate={NODE_B: 0.0}) - f0) <= DF_TOL
    unchanged_a = np.abs(bn.outputs(eo, x, ablate={NODE_A: 0.0}) - f0) <= DF_TOL

    files = [
        write_csv(d / "fig7ab_matched_sij.csv", ["panel", "input_idx", "sij", "zero_jacobian"], rows_ab),
        write_csv(d / "fig7c_jacobian_map.csv", ["input_idx"] + [f"x{k}" for k in range(8)] + [f"J{k}" for k in range(8)]
                  + ["n_nonzero"], [[i, *x[i], *Jc[i], int(nnz[i])] for i in range(len(x))]),
        write_csv(d / "fig7d_confusion.csv", ["input_idx", "n_nonzero", "output_differs", "abs_output_diff"],
                  [[i, int(nnz[i]), bool(differs[i]), df[i]] for i in range(len(x))]),
        write_csv(d / "fig7e_redundancy.csv", ["input_idx", "A", "B", "status", "sij", "norm_J_intact", "norm_J_ablated",
                                               "zero_jacobian"],
                  [[i, a_val[i], b_val[i], status[i], se[i], norm_int[i], norm_abl[i], bool(np.isnan(se[i]))] for i in range(len(x))]),
    ]
    one, half = np.abs(s["7a"] - 1) <= SNAP_TOL, np.abs(s["7a"] - 1 / np.sqrt(2)) <= SNAP_TOL
    e0, e1 = np.abs(se) <= SNAP_TOL, np.abs(se - 1) <= SNAP_TOL
    a0, a1 = np.abs(se_a) <= SNAP_TOL, np.abs(se_a - 1) <= SNAP_TOL
    meta["panels"].update({
        "7a": {**meta["panels"]["7a"], "n_sij_1": int(one.sum()), "n_sij_inv_sqrt2": int(half.sum()),
               "n_other": int((~one & ~half).sum()), "reference_self_n_sij_1": int((np.abs(s_ref - 1) <= SNAP_TOL).sum())},
        "7b": {**meta["panels"]["7b"], "median": float(np.nanmedian(s["7b"])),
               "frac_rerouted": float((np.abs(s["7b"] - 1) > SNAP_TOL).mean())},
        "7c": {"n_nonzero_counts": {str(k): int((nnz == k).sum()) for k in sorted(set(nnz.tolist()))},
               "zero_jacobian_count": int((np.linalg.norm(Jc, axis=1) < ZERO_TOL).sum()),
               "max_abs_noncausal_entry": float(np.abs(Jc[:, 4:]).max())},
        "7d": {"crosstab": {f"n_nonzero={a}": {f"output_differs={b}": int(((nnz == a) & (differs == b)).sum())
                                               for b in (False, True)} for a in sorted(set(nnz.tolist()))},
               "n_output_differs": int(differs.sum())},
        "7e": {"status_counts": {k: int((status == k).sum()) for k in ("B_essential", "B_redundant", "tie")},
               "n_sij_0": int(e0.sum()), "n_sij_1": int(e1.sum()), "n_sij_1_A_carries": int((e1 & (car == "A")).sum()),
               "n_sij_1_tie": int((e1 & (car == "tie")).sum()), "n_sij_0_B_carries": int((e0 & (car == "B")).sum()),
               "ablate_A": {"n_sij_0": int(a0.sum()), "n_sij_1": int(a1.sum())},
               "every_input_has_backup": bool((unchanged_a | unchanged_b).all()),
               "frac_either_removable": float((unchanged_a & unchanged_b).mean())}})
    files.append(write_json(d / "fig7_meta.json", meta))
    write_manifest(FIGURE, files, {"n_inputs": 2000, "input_seed": 42, "substrate": "pwl", "zero_tol": ZERO_TOL,
                                   "nnz_tol": NNZ_TOL, "output_difference_tol": DF_TOL, "snap_tol": SNAP_TOL,
                                   "ablate_value_OR": 0.0, "boolnet_data_root": "$HYDRA_BOOLNET_DATA"})
    m = meta["panels"]
    c7 = "Fig 7 caption"
    n1 = m["7c"]["n_nonzero_counts"]
    xt = m["7d"]["crosstab"]
    write_claims(FIGURE, [
        claim("a_n_sij_1", m["7a"]["n_sij_1"], c7 + " (a); text line 235"),
        claim("a_n_sij_inv_sqrt2", m["7a"]["n_sij_inv_sqrt2"], c7 + " (a); text line 235: 'rotated by exactly 45°'"),
        claim("a_n_other", m["7a"]["n_other"], c7 + " (a): 'Every input is either…'"),
        claim("a_reference_self_all_1", m["7a"]["reference_self_n_sij_1"], c7 + " (a): 'all 2,000 inputs fall at Sij = 1'"),
        claim("b_median_matched_sij", m["7b"]["median"], c7 + " (b); text line 235"),
        claim("b_frac_rerouted", m["7b"]["frac_rerouted"], c7 + " (b): 'Nearly every input is rerouted'"),
        claim("c_n_one_entry", n1.get("1", 0), c7 + " (c)"),
        claim("c_n_two_entries", n1.get("2", 0), c7 + " (c)"),
        claim("d_one_entry_same_output", xt["n_nonzero=1"]["output_differs=False"], c7 + " (d)"),
        claim("d_two_entries_different_output", xt["n_nonzero=2"]["output_differs=True"], c7 + " (d)"),
        claim("d_disagreements", xt["n_nonzero=1"]["output_differs=True"] + xt["n_nonzero=2"]["output_differs=False"],
              c7 + " (d): 'Zero of 2,000 inputs disagree'"),
        claim("d_n_output_differs", m["7d"]["n_output_differs"], "Text line 237: 'differs … at 1,008 of 2,000 inputs'"),
        claim("e_n_sij_0", m["7e"]["n_sij_0"], c7 + " (e); text line 241"),
        claim("e_n_sij_1", m["7e"]["n_sij_1"], c7 + " (e); text line 241"),
        claim("e_n_sij_1_A_carries", m["7e"]["n_sij_1_A_carries"], c7 + " (e)"),
        claim("e_n_sij_1_tie", m["7e"]["n_sij_1_tie"], c7 + " (e)"),
        claim("e_sij_0_exactly_B_carries", m["7e"]["n_sij_0_B_carries"] == m["7e"]["n_sij_0"]
              == m["7e"]["status_counts"]["B_essential"], c7 + " (e): 'At 510 inputs, Sij = 0: … B was essential'"),
        claim("e_ablate_A_mirror", m["7e"]["ablate_A"]["n_sij_0"] == m["7e"]["status_counts"]["B_redundant"]
              and m["7e"]["ablate_A"]["n_sij_1"] == m["7e"]["status_counts"]["B_essential"] + m["7e"]["status_counts"]["tie"],
              "Text line 241: 'Removing A gave the mirror result'"),
        claim("e_every_input_has_backup", m["7e"]["every_input_has_backup"],
              "Text line 241: 'Every input had a backup in at least one direction'"),
        claim("e_frac_either_pathway_removable", m["7e"]["frac_either_removable"],
              "Text line 241: 'at half of all inputs, either pathway could be removed'"),
    ])
    print(m)


if __name__ == "__main__":
    main()
