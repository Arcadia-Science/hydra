"""Fig 6 data producer: S_ij fingerprints of AND_mean N2_duplicate and N2_distinct, intact and with pathway B ablated, with
dW against the sampling floor.

Canonical source(s) in the original research code:
  - scripts/tier2/export_fig6_sij_fingerprints.py  — Fig 6 data export (layout reproduced)
  - scripts/tier2/stage_h_sij_ablation_figure.py  — S_ij counts, dW (stage H)
  - scripts/tier2/stage_f_pwl_noise_floor.py  — the AND_mean N2_duplicate floor

Reads: boolnet_data_root; inputs default_rng(42).uniform(0, 1, (2000, 8)); floor draws SeedSequence(42).spawn(20).
Writes: fig6_sij_fingerprints.csv, fig6_meta.json, manifest.json, claims.json

Status: PORTED.
"""

from __future__ import annotations

import numpy as np

from hydra_jacobian import booleannet as bn
from hydra_jacobian.ablation import pathway_ablation_value
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.distances import boolean_input_draws, dw, dw_ratio, sampling_floor
from hydra_jacobian.similarity import sij_values, unit_jacobians
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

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
    floor_net = bn.load_network(NETS["N2_duplicate"], root=root)
    floor = sampling_floor([sij_values(unit_jacobians(bn.jacobians(floor_net, xr), DEAD)[0])
                            for xr in boolean_input_draws(dim=floor_net.n_inputs)]).floor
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
    meta.update({"sampling_floor_p95": floor, "dW": {"N2_duplicate_intact_to_ablated": dw_dup,
                                                     "N2_distinct_intact_to_ablated": dw_dis},
                 "dW_over_floor": {"N2_duplicate": dw_ratio(dw_dup, floor), "N2_distinct": dw_ratio(dw_dis, floor)},
                 "ablation": {"node": NODE_B, "value": ablate[NODE_B]}, "grid_tolerance": TOL})
    d = out_dir(FIGURE)
    files = [write_csv(d / "fig6_sij_fingerprints.csv", ["condition", "sij_value_label", "sij_value", "n_pairs", "fraction"],
                       rows), write_json(d / "fig6_meta.json", meta)]
    write_manifest(FIGURE, files, {"networks": NETS, "n_inputs": 2000, "input_seed": 42, "substrate": "pwl",
                                   "dead_threshold": DEAD, "ablate_node": NODE_B, "ablate_value": ablate[NODE_B],
                                   "grid_tolerance": TOL, "floor": {"network": NETS["N2_duplicate"], "n_draws": 20,
                                                                    "seed": 42, "quantile": 0.95},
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
        claim("distinct_dW_intact_vs_B_ablated_x_floor", meta["dW_over_floor"]["N2_distinct"],
              cd + ": '136× the sampling floor'; " + txt),
        claim("sampling_floor", floor, "Methods, Sij, dW, and the sampling floor: '(0.00102)'"),
    ])
    print({k: v for k, v in meta.items() if k != "conditions"})


if __name__ == "__main__":
    main()
