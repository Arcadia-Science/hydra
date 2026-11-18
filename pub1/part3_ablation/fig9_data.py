"""Fig 9 data producer: single-unit ablation prediction checks (never-active, second-layer closed form, first-layer
half-plane, polytope-wide response) for the 15 ReLU networks.

Canonical source(s) in the original research code:
  - scripts/function_a/single_unit_ablation.py  — single-unit ablation and prediction tests
    (results/function_a/single_unit_ablation/ablation_results.csv; reproduced row by row in tests/test_pub_numbers.py)

Reads: released checkpoints ($HYDRA_MODELS, ReLU W in {8, 16, 24}, seeds 0-4); the 10,000 shared inputs.
Writes: fig9_ablations.csv (one row per ablation), fig9_networks.csv (per network), fig9_meta.json, manifest.json,
  claims.json

Status: PORTED.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

SEEDS, WIDTHS = (0, 1, 2, 3, 4), (8, 16, 24)
FIGURE = "fig9"


def run_network(args: tuple[int, int]) -> dict:
    import torch

    torch.set_num_threads(1)
    from hydra_jacobian.ablation import ablated_jacobians, changed_inputs, single_unit_ablations
    from hydra_jacobian.jacobian import uniform_inputs
    from hydra_jacobian.mlp import checkpoint_path, load
    from hydra_jacobian.polytopes import activation_patterns

    seed, W = args
    Ws = load(checkpoint_path("relu", W, seed))[0].weights()
    X = uniform_inputs()
    rows, info = single_unit_ablations(Ws, X)
    pat = activation_patterns(Ws, X)
    J = ablated_jacobians(Ws, X)
    active_cps_all_changed = []
    for r in rows:
        u = (r.layer - 1) * W + r.unit
        if r.never_active:
            continue
        changed = changed_inputs(J, ablated_jacobians(Ws, X, r.layer, r.unit))
        active_cps_all_changed.append(bool(changed[pat[:, u]].all()))
    return {"seed": seed, "W": W, "rows": [{"seed": seed, "W": W, **asdict(r)} for r in rows],
            "info": {"seed": seed, "W": W, **{k: v for k, v in info.items() if k != "never_active"},
                     "n_never_active": len(info["never_active"]),
                     "every_active_polytope_changed": all(active_cps_all_changed)}}


def main() -> None:
    import pandas as pd

    from pub1._common import claim, out_dir, write_claims, write_json, write_manifest

    jobs = [(s, w) for s in SEEDS for w in WIDTHS]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as ex:
        results = sorted(ex.map(run_network, jobs), key=lambda r: (r["seed"], r["W"]))
    rows = pd.DataFrame([r for res in results for r in res["rows"]])
    nets = pd.DataFrame([res["info"] for res in results])
    d = out_dir(FIGURE)
    rows.to_csv(d / "fig9_ablations.csv", index=False)
    nets.to_csv(d / "fig9_networks.csv", index=False)
    never = rows[rows.never_active]
    l2 = rows[(rows.layer == 2) & ~rows.never_active]
    l1 = rows[rows.layer == 1]
    meta = {"n_ablations": len(rows), "n_never_active": len(never), "never_active_layers": sorted(set(never.layer)),
            "never_active_max_abs_dJ": float(never.max_abs_dJ.max()), "n_second_layer_active": len(l2),
            "second_layer_all_exact": bool(l2.prediction_exact.all()), "second_layer_max_error": float(l2.max_pred_error.max()),
            "n_first_layer": len(l1), "first_layer_never_active": int(l1.never_active.sum()),
            "first_layer_changes_outside_halfplane": int(l1.n_changed_outside_halfplane.sum()),
            "polytope_wide_all": bool(rows.CP_consistency.all()),
            "every_active_polytope_changed": bool(nets.every_active_polytope_changed.all()),
            "min_abs_preactivation_range": [float(nets.min_abs_preact.min()), float(nets.min_abs_preact.max())],
            "min_abs_preactivation_l1": float(nets.min_abs_preact_l1.min()),
            "min_abs_preactivation_l2_excl_h1_zero": float(nets.min_abs_preact_l2_excl_h1_zero.min()),
            "n_inputs_all_l1_off_total": int(nets.n_inputs_all_l1_off.sum()),
            "Pc_jacobian_equals_patterns_all": bool((nets.Pc_jac == nets.Pc_act).all())}
    files = [d / "fig9_ablations.csv", d / "fig9_networks.csv", write_json(d / "fig9_meta.json", meta)]
    write_manifest(FIGURE, files, {"seeds": SEEDS, "widths": WIDTHS, "n_inputs": 10_000, "input_seed": 0,
                                   "change_tolerance": 1e-12, "dead_threshold": 1e-10, "models": "$HYDRA_MODELS"})
    t = "Part 3 text (lines 269-281)"
    write_claims(FIGURE, [
        claim("n_ablations", meta["n_ablations"], t + ": '480 ablations in total'"),
        claim("never_active_units", meta["n_never_active"], t + ": 'All 31 never-active units'"),
        claim("never_active_jacobians_unchanged", meta["never_active_max_abs_dJ"] == 0.0, t),
        claim("second_layer_ablations", meta["n_second_layer_active"], t + ": 'all 209 second-layer ablations'"),
        claim("second_layer_prediction_exact_all", meta["second_layer_all_exact"], t),
        claim("second_layer_max_error", meta["second_layer_max_error"], t + ": 'maximum error of 3.3 × 10⁻¹⁶'"),
        claim("first_layer_ablations", meta["n_first_layer"], t + ": 'all 240 first-layer ablations'"),
        claim("first_layer_changes_outside_halfplane", meta["first_layer_changes_outside_halfplane"], t),
        claim("polytope_wide_response_all", meta["polytope_wide_all"], t + ": 'held in all 480 ablations'"),
        claim("no_input_on_switching_boundary", meta["min_abs_preactivation_l1"] > 0
              and meta["min_abs_preactivation_l2_excl_h1_zero"] > 0,
              "Methods, Single-unit ablation: 'To confirm that no input lay on a unit's switching boundary, we recorded "
              "the minimum absolute pre-activation'"),
        claim("every_active_polytope_changed", meta["every_active_polytope_changed"],
              t + ": 'every polytope in which an ablated unit was active changed'"),
    ])
    print(meta)


if __name__ == "__main__":
    main()
