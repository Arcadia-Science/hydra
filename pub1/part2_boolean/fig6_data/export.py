"""Fig 6 data producer: S_ij fingerprints of AND_mean N2_duplicate and N2_distinct, intact and with pathway B ablated, with
dW against the larger of the intact and ablated networks' sampling floors.

Canonical source(s) in the original research code:
  - scripts/tier2/export_fig6_sij_fingerprints.py  — Fig 6 data export (layout reproduced)
  - scripts/tier2/stage_h_sij_ablation_figure.py  — S_ij counts, dW (stage H)
  - hydra_git scripts/revisions_2026-11/t2_boolean_floors.py  — per-network floors, larger of the two (reviewer revision
    A3; floors from pub1/part2_boolean/network_floors.py)

Reads: boolnet_data_root; inputs default_rng(42).uniform(0, 1, (2000, 8)); per-network floors from network_floors.json
  (run pub1.part2_boolean.network_floors first).
Writes: fig6_sij_fingerprints.csv, fig6_meta.json, manifest.json, claims.json

Status: PORTED. Revised: per-network floors replace the single AND_mean N2_duplicate floor (0.00102), and the
ablation comparison reports raw dW and the floor instead of a multiple of the floor.
"""

from __future__ import annotations

import numpy as np

from hydra_jacobian import booleannet as bn
from hydra_jacobian.ablation import pathway_ablation_value
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.distances import dw
from hydra_jacobian.similarity import sij_values, unit_jacobians
from pub1._common import (
    claim,
    network_floors,
    out_dir,
    write_claims,
    write_csv,
    write_json,
    write_manifest,
)

FIGURE = "fig6"
NETS = {"N2_duplicate": "phase2_AND_mean_N2", "N2_distinct": "phase3_AND_mean_N2rewired2"}
NODE_B, DEAD, TOL = 9, 1e-10, 1e-6
GRID = {"0": 0.0, "1/2": 0.5, "1/sqrt2": 1 / np.sqrt(2), "1": 1.0}


def grid_counts(s: np.ndarray) -> tuple[dict[str, int], int]:
    vals = np.array(list(GRID.values()))
    dist = np.abs(s[:, None] - vals[None, :])
    on = dist.min(1) <= TOL
    nearest = dist.argmin(1)
    return {k: int(np.sum(on & (nearest == i))) for i, k in enumerate(GRID)}, int((~on).sum())


def main() -> None:
    root = boolnet_data_root()
    x = np.random.default_rng(42).uniform(0.0, 1.0, (2000, 8))
    ablate = {NODE_B: pathway_ablation_value("MEAN")}
    values, meta = {}, {"conditions": {}}
    for name, net_name in NETS.items():
        net = bn.load_network(net_name, root=root)
        for state, abl in (("intact", None), ("B_ablated", ablate)):
            U, live = unit_jacobians(bn.jacobians(net, x, ablate=abl), DEAD)
            values[(name, state)] = sij_values(U)
            meta["conditions"][f"{name}_{state}"] = {"network": net_name, "n_live": int(live.sum())}
    comps = network_floors()["comparisons"]
    floors = {"N2_duplicate": comps["fig6_duplicate_ablation"], "N2_distinct": comps["fig6_distinct_ablation"]}
    rows, fr = [], {}
    for name in NETS:
        for state in ("intact", "B_ablated"):
            s = values[(name, state)]
            counts, off = grid_counts(s)
            fr[(name, state)] = {k: c / s.size for k, c in counts.items()}
            meta["conditions"][f"{name}_{state}"].update({"n_pairs": int(s.size), "off_grid": off, "counts": counts})
            rows += [[f"{name}_{state}", lab, GRID[lab], counts[lab], counts[lab] / s.size] for lab in GRID]
    dw_dup = dw(values[("N2_duplicate", "intact")], values[("N2_duplicate", "B_ablated")])
    dw_dis = dw(values[("N2_distinct", "intact")], values[("N2_distinct", "B_ablated")])
    for name, d_ in (("N2_duplicate", dw_dup), ("N2_distinct", dw_dis)):
        if d_ != floors[name]["dW"]:
            raise ValueError(f"{name}: dW differs from network_floors.json (rerun network_floors)")
    meta.update({"dW": {"N2_duplicate_intact_to_ablated": dw_dup, "N2_distinct_intact_to_ablated": dw_dis},
                 "floor": {name: {k: f[k] for k in ("floor_1", "floor_2", "floor", "above_floor")}
                           for name, f in floors.items()},
                 "floor_rule": "dW above floor if dW > max(intact floor, ablated floor)",
                 "ablation": {"node": NODE_B, "value": ablate[NODE_B]}, "grid_tolerance": TOL})
    d = out_dir(FIGURE)
    files = [write_csv(d / "fig6_sij_fingerprints.csv", ["condition", "sij_value_label", "sij_value", "n_pairs", "fraction"],
                       rows), write_json(d / "fig6_meta.json", meta)]
    write_manifest(FIGURE, files, {"networks": NETS, "n_inputs": 2000, "input_seed": 42, "substrate": "pwl",
                                   "dead_threshold": DEAD, "ablate_node": NODE_B, "ablate_value": ablate[NODE_B],
                                   "grid_tolerance": TOL,
                                   "floor": "per network (network_floors.json); dW compared against the larger of the two",
                                   "boolnet_data_root": "$HYDRA_BOOLNET_DATA"})
    cb, cd, txt = "Fig 6 caption (b)", "Fig 6 caption (c, d)", "Text (line 204)"
    di, da = fr[("N2_distinct", "intact")], fr[("N2_distinct", "B_ablated")]
    oi = meta["conditions"]["N2_distinct_intact"]["off_grid"]
    write_claims(FIGURE, [
        claim("distinct_intact_mass_only_at_0_half_inv_sqrt2_1", oi == 0 and all(v > 0 for v in di.values()), cb),
        claim("distinct_ablated_fraction_at_half", da["1/2"], cd + "; " + txt + ": '1/√2 and 1/2 disappeared entirely'"),
        claim("distinct_ablated_fraction_at_inv_sqrt2", da["1/sqrt2"], cd + "; " + txt),
        claim("distinct_ablated_only_0_and_1", meta["conditions"]["N2_distinct_B_ablated"]["off_grid"] == 0
              and da["1/2"] == 0 and da["1/sqrt2"] == 0, txt + ": 'leaving only 1 and 0'"),
        claim("duplicate_dW_intact_vs_B_ablated", dw_dup, cd + ": 'dW = 0'; " + txt),
        claim("distinct_dW_intact_vs_B_ablated", dw_dis, cd + "; " + txt + ": dW 0.138 (reviewer revision A3)"),
        claim("distinct_floor", floors["N2_distinct"]["floor"],
              cd + "; " + txt + ": against the larger floor, 0.0126 (intact N2_distinct; reviewer revision A3)"),
        claim("distinct_above_floor", floors["N2_distinct"]["above_floor"], cd + "; " + txt),
    ])
    print({k: v for k, v in meta.items() if k != "conditions"})


if __name__ == "__main__":
    main()
