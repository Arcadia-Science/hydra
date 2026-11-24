"""Part 2 per-network sampling floors (data producer): one floor per network, and each comparison's dW against the larger
of its two networks' floors (Table 1, the Fig 6 ablations, the Fig 8b XOR groupings).

Canonical source(s) in the research code:
  - hydra_git scripts/revisions_2026-11/t2_boolean_floors.py  — per-network floors and the larger-of-two-floors rule
    (reviewer revisions 2026-11; reference values in tests/fixtures/network_floors_reference.json)
  - scripts/tier2/stage_f_pwl_noise_floor.py, scripts/tier2/stage_m_xor_grouping.py  — the floor statistic and draws

Reads: boolnet_data_root; floor draws boolean_input_draws (SeedSequence(42).spawn(20), 2,000 inputs, dim = the
  network's input count); raw dW inputs default_rng(42).uniform(0, 1, (2000, dim)), as Table 1, Fig 6, and Fig 8.
  pwl, float64, dead threshold 1e-10; pathway B (node 9) ablated to the MEAN value 0.5.
Writes: network_floors.json, network_floors.csv, floor_pair_dws.npz, comparisons.csv, manifest.json, claims.json.
  table1_data.py and fig6_data/export.py read network_floors.json (pub1._common.network_floors), so this producer
  runs first (make part2-data).

Status: NEW (port of t2_boolean_floors.py; floors bit-identical to it, tests/test_network_floors.py).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from hydra_jacobian import booleannet as bn
from hydra_jacobian.ablation import pathway_ablation_value
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.distances import boolean_input_draws, dw, sampling_floor
from hydra_jacobian.similarity import sij_values, unit_jacobians
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest
from pub1.part2_boolean.table1_data import PAIRS

FIGURE = "network_floors"
N_INPUTS, SEED, DEAD, N_DRAWS = 2000, 42, 1e-10, 20
NODE_B = 9  # pathway B (fig6_data/export.py)
WORKERS = 4  # each worker holds 20 draws of ~2M S_ij values; more workers gain little and use more memory
COMPARISONS = [(f"table1_row{r}", label, a, b) for r, label, a, b, _ in PAIRS] + [
    ("fig6_distinct_ablation", "AND_mean N2_distinct: intact vs. pathway B ablated", "phase3_AND_mean_N2rewired2",
     "phase3_AND_mean_N2rewired2|B_ablated"),
    ("fig6_duplicate_ablation", "AND_mean N2_duplicate: intact vs. pathway B ablated", "phase2_AND_mean_N2",
     "phase2_AND_mean_N2|B_ablated"),
    ("fig8b_xor_groupings", "Three-input XOR: XOR(XOR(x0,x1),x2) vs. XOR(x0,XOR(x1,x2))", "xor3_A", "xor3_B"),
]
NETWORKS = sorted({k for _, _, a, b in COMPARISONS for k in (a, b)} | {"xor3_C"})


def build(key: str) -> tuple[bn.BooleanNetwork, dict[int, float] | None]:
    """A network key is a network name, or '<name>|B_ablated' for that network with pathway B ablated."""
    name, _, state = key.partition("|")
    net = bn.xor_grouping_network(name[-1]) if name.startswith("xor3_") else bn.load_network(name, root=boolnet_data_root())
    return net, ({NODE_B: pathway_ablation_value("MEAN")} if state == "B_ablated" else None)


def floor_job(key: str) -> dict:
    import torch

    torch.set_num_threads(1)
    net, ablate = build(key)
    values, n_dead = [], []
    for x in boolean_input_draws(n_draws=N_DRAWS, n_inputs=N_INPUTS, dim=net.n_inputs, seed=SEED):
        U, live = unit_jacobians(bn.jacobians(net, x, ablate=ablate), DEAD)
        values.append(sij_values(U))
        n_dead.append(int((~live).sum()))
    fr = sampling_floor(values)
    return {"key": key, "floor": fr.floor, "pair_dws": fr.pair_dws, "max_dead_in_a_draw": max(n_dead)}


def raw_dw(key_a: str, key_b: str) -> float:
    (net_a, abl_a), (net_b, abl_b) = build(key_a), build(key_b)
    x = np.random.default_rng(SEED).uniform(0.0, 1.0, (N_INPUTS, net_a.n_inputs))
    return dw(sij_values(unit_jacobians(bn.jacobians(net_a, x, ablate=abl_a), DEAD)[0]),
              sij_values(unit_jacobians(bn.jacobians(net_b, x, ablate=abl_b), DEAD)[0]))


def main() -> None:
    with ProcessPoolExecutor(max_workers=min(WORKERS, os.cpu_count() or 1)) as ex:
        res = {r["key"]: r for r in ex.map(floor_job, NETWORKS)}
    floors = {k: res[k]["floor"] for k in NETWORKS}
    comps, rows = {}, []
    for cid, label, a, b in COMPARISONS:
        d = raw_dw(a, b)
        fl = max(floors[a], floors[b])
        comps[cid] = {"label": label, "network_1": a, "network_2": b, "dW": d, "floor_1": floors[a],
                      "floor_2": floors[b], "floor": fl, "above_floor": d > fl}
        rows.append([cid, label, a, b, d, floors[a], floors[b], fl, d > fl])
        print(cid, d, fl, flush=True)
    d_out = out_dir(FIGURE)
    pair_dws = d_out / "floor_pair_dws.npz"
    np.savez_compressed(pair_dws, **{k.replace("|", "__"): res[k]["pair_dws"] for k in NETWORKS})
    files = [write_json(d_out / "network_floors.json", {"floors": floors, "comparisons": comps}),
             write_csv(d_out / "network_floors.csv", ["network", "floor_p95", "pair_dw_min", "pair_dw_median",
                                                      "pair_dw_max", "max_dead_inputs_in_a_draw"],
                       [[k, floors[k], res[k]["pair_dws"].min(), float(np.median(res[k]["pair_dws"])),
                         res[k]["pair_dws"].max(), res[k]["max_dead_in_a_draw"]] for k in NETWORKS]),
             pair_dws,
             write_csv(d_out / "comparisons.csv", ["comparison", "label", "network_1", "network_2", "dW", "floor_1",
                                                   "floor_2", "floor", "above_floor"], rows)]
    write_manifest(FIGURE, files, {"n_draws": N_DRAWS, "n_inputs": N_INPUTS, "seed": SEED, "quantile": 0.95,
                                   "substrate": "pwl", "dtype": "float64", "dead_threshold": DEAD,
                                   "ablate_node": NODE_B, "ablate_value": pathway_ablation_value("MEAN"),
                                   "rule": "dW above floor if dW > max(floor_1, floor_2)",
                                   "boolnet_data_root": "$HYDRA_BOOLNET_DATA"})
    loc = "Methods, Sij, dW, and the sampling floor (per-network floors, reviewer revision A3)"
    write_claims(FIGURE, [claim("floor_min", min(floors.values()), loc + ": floors range from 0.00075"),
                          claim("floor_max", max(floors.values()), loc + ": to 0.0136")])


if __name__ == "__main__":
    main()
