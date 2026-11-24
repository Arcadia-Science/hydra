"""Fig 5 data producer: polytopes of AND_mean N2_distinct before and after ablating pathway B, with the input count per
polytope (bar heights).

Canonical source(s) in the original research code:
  - scripts/tier2/stage_c_ablation.py  — intact and B-ablated Jacobians (node 9 -> 0.5, pwl, float64)
  - scripts/tier2/fig5d_polytope_collapse.py  — polytope classes and input counts (results/tier2/part2_figures/
    fig5d_polytope_collapse.csv, layout reproduced)

Reads: boolnet_data_root; inputs default_rng(42).uniform(0, 1, (2000, 8)).
Writes: fig5d_polytope_collapse.csv, fig5_meta.json, manifest.json, claims.json

Status: PORTED. Polytopes are hydra_jacobian.polytopes.jacobian_classes (Chebyshev, eps 1e-12; the Methods definition); the
original counted rounded unit directions, which gives the same classes (port notes, not distributed).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from hydra_jacobian import booleannet as bn
from hydra_jacobian.ablation import pathway_ablation_value
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.polytopes import jacobian_classes
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

FIGURE = "fig5"
NETWORK, NODE_B = "phase3_AND_mean_N2rewired2", 9
A_SUP, B_SUP = [0, 1, 2], [1, 2, 3]  # A = min(x0, x1, x2), B = min(x1, x2, x3)
X = ["x0", "x1", "x2", "x3"]


def follows(x: np.ndarray, support: list[int]) -> np.ndarray:
    """Input each pathway follows: argmin over its causal inputs (labels from the wiring; validation only)."""
    return np.asarray(support)[np.argmin(x[:, support], axis=1)]


def main() -> None:
    net = bn.load_network(NETWORK, root=boolnet_data_root())
    x = np.random.default_rng(42).uniform(0.0, 1.0, (2000, 8))
    ablate = {NODE_B: pathway_ablation_value("MEAN")}
    lab_full = jacobian_classes(bn.jacobians(net, x))
    lab_abl = jacobian_classes(bn.jacobians(net, x, ablate=ablate))
    a, b = follows(x, A_SUP), follows(x, B_SUP)
    full_map = Counter(zip(lab_full.tolist(), zip(a.tolist(), b.tolist())))
    abl_map = Counter(zip(lab_abl.tolist(), a.tolist()))
    one_to_one = all(len({k[0] for k in m}) == len(m) == len({k[1] for k in m}) for m in (full_map, abl_map))
    intact = {lab: n for (_, lab), n in full_map.items()}
    ablated = {lab: n for (_, lab), n in abl_map.items()}
    rows = [["intact", X[i], X[j], intact[(i, j)]] for i, j in sorted(intact)]
    rows += [["ablated_B", X[i], "", ablated[i]] for i in sorted(ablated)]
    d = out_dir(FIGURE)
    meta = {"network": NETWORK, "ablation": {"node": NODE_B, "value": ablate[NODE_B]}, "n_inputs": len(x),
            "n_polytopes_intact": int(lab_full.max() + 1), "n_polytopes_ablated": int(lab_abl.max() + 1),
            "classes_one_to_one_with_follow_labels": one_to_one,
            "mechanically_possible_combinations": len(A_SUP) * len(B_SUP)}
    files = [write_csv(d / "fig5d_polytope_collapse.csv", ["state", "A_follows", "B_follows", "n_inputs"], rows),
             write_json(d / "fig5_meta.json", meta)]
    write_manifest(FIGURE, files, {"network": NETWORK, "n_inputs": 2000, "input_seed": 42, "substrate": "pwl",
                                   "ablate_node": NODE_B, "ablate_value": ablate[NODE_B], "pc_eps": 1e-12,
                                   "boolnet_data_root": "$HYDRA_BOOLNET_DATA"})
    loc = "Fig 5 caption (c, d) and text (lines 163, 184, 186)"
    write_claims(FIGURE, [
        claim("n_polytopes_intact", meta["n_polytopes_intact"], loc),
        claim("n_polytopes_after_ablating_B", meta["n_polytopes_ablated"], loc),
        claim("mechanically_possible_combinations", meta["mechanically_possible_combinations"], loc),
        claim("polytopes_match_follow_combinations", one_to_one, loc),
        claim("n_inputs_total", int(sum(r[3] for r in rows if r[0] == "intact")), loc + ": 'of 2,000'"),
    ])
    print(meta, rows)


if __name__ == "__main__":
    main()
