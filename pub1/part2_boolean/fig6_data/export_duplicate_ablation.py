"""Fig 6 / Part 2 limits data producer: ablating either pathway of an N2_duplicate network.

Text (line 251, Part 2 limits): "In AND_or N2_duplicate, removing either pathway leaves the Jacobian unchanged at every
input, so the intact network looks exactly like one with a single pathway (Figure 6c)." Checked directly: AND_or
N2_duplicate (phase2_AND_or_N2), A (node 8) and B (node 9) each ablated to 0 (the OR ablation value), at the Figure 6
inputs.

Figure 6c shows AND_mean N2_duplicate (phase2_AND_mean_N2), where the same ablation (to 0.5, the MEAN value) does change
the Jacobian: it halves it at every input, exactly, so directions, S_ij, and dW are unchanged (pub text revision, notes not distributed).

Canonical source(s) in the original research code:
  - (none: new check) The ablation follows pub1/part2_boolean/fig6_data/export.py (inputs, substrate, ablation values,
    dead threshold) and hydra_jacobian.ablation.pathway_ablation_value.

Reads: boolnet_data_root; inputs default_rng(42).uniform(0, 1, (2000, 8)) (the Figure 6 inputs).
Writes (<outputs>/pub1/fig6_duplicate_ablation/): fig6_duplicate_ablation.csv, fig6_duplicate_ablation_meta.json,
  manifest.json, claims.json

Status: NEW producer.
"""

from __future__ import annotations

import numpy as np

from hydra_jacobian import booleannet as bn
from hydra_jacobian.ablation import pathway_ablation_value
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.distances import dw
from hydra_jacobian.similarity import sij_values, unit_jacobians
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

FIGURE = "fig6_duplicate_ablation"
NETS = {"AND_or": ("phase2_AND_or_N2", "OR"), "AND_mean": ("phase2_AND_mean_N2", "MEAN")}
NODES = {"A": 8, "B": 9}
DEAD = 1e-10


def main() -> None:
    root = boolnet_data_root()
    x = np.random.default_rng(42).uniform(0.0, 1.0, (2000, 8))
    rows, meta = [], {}
    for label, (net_name, combiner) in NETS.items():
        net = bn.load_network(net_name, root=root)
        value = pathway_ablation_value(combiner)
        J0 = bn.jacobians(net, x)[:, 0, :]
        U0, live0 = unit_jacobians(J0, DEAD)
        s0 = sij_values(U0)
        for path, node in NODES.items():
            Ja = bn.jacobians(net, x, ablate={node: value})[:, 0, :]
            Ua, livea = unit_jacobians(Ja, DEAD)
            r = {"network": net_name, "combiner": combiner, "ablated": path, "node": node, "value": value,
                 "max_abs_dJ": float(np.abs(Ja - J0).max()),
                 "max_abs_J_ablated_minus_half_J_intact": float(np.abs(Ja - 0.5 * J0).max()),
                 "same_live_inputs": bool(np.array_equal(live0, livea)),
                 "max_abs_dU": float(np.abs(Ua - U0).max()) if np.array_equal(live0, livea) else float("nan"),
                 "dW_intact_vs_ablated": dw(s0, sij_values(Ua)), "n_live": int(live0.sum())}
            meta[f"{label}_ablate_{path}"] = r
            rows.append([label, net_name, path, node, value, r["max_abs_dJ"], r["max_abs_J_ablated_minus_half_J_intact"],
                         r["max_abs_dU"], r["dW_intact_vs_ablated"], r["n_live"]])
    d = out_dir(FIGURE)
    files = [write_csv(d / "fig6_duplicate_ablation.csv",
                       ["network", "network_file", "ablated_pathway", "node", "ablation_value", "max_abs_dJ",
                        "max_abs_J_ablated_minus_half_J_intact", "max_abs_dU", "dW_intact_vs_ablated", "n_live"], rows),
             write_json(d / "fig6_duplicate_ablation_meta.json", meta)]
    write_manifest(FIGURE, files, {"networks": {k: v[0] for k, v in NETS.items()}, "nodes": NODES, "n_inputs": 2000,
                                   "input_seed": 42, "substrate": "pwl", "dead_threshold": DEAD,
                                   "boolnet_data_root": "$HYDRA_BOOLNET_DATA"})
    t251 = "Text (line 251, Part 2 limits): 'removing either pathway leaves the Jacobian unchanged at every input'"
    m29 = "Fig 6c; pub text revision (notes not distributed): AND_mean N2_duplicate ablation halves J, directions and dW unchanged"
    write_claims(FIGURE, [
        claim("and_or_dup_ablate_A_max_abs_dJ", meta["AND_or_ablate_A"]["max_abs_dJ"], t251),
        claim("and_or_dup_ablate_B_max_abs_dJ", meta["AND_or_ablate_B"]["max_abs_dJ"], t251),
        claim("and_mean_dup_ablate_A_max_abs_J_minus_half_J", meta["AND_mean_ablate_A"]["max_abs_J_ablated_minus_half_J_intact"], m29),
        claim("and_mean_dup_ablate_B_max_abs_J_minus_half_J", meta["AND_mean_ablate_B"]["max_abs_J_ablated_minus_half_J_intact"], m29),
        claim("and_mean_dup_ablate_A_max_abs_dU", meta["AND_mean_ablate_A"]["max_abs_dU"], m29),
        claim("and_mean_dup_ablate_B_max_abs_dU", meta["AND_mean_ablate_B"]["max_abs_dU"], m29),
        claim("and_mean_dup_ablate_B_dW", meta["AND_mean_ablate_B"]["dW_intact_vs_ablated"], m29),
    ])
    print(meta)


if __name__ == "__main__":
    main()
