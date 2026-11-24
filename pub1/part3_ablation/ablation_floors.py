"""Part 3 per-ablation floors (data producer): for each of the 480 single-unit ablations, the sampling floor of the
ablated network as well as the intact one, and dW against the larger of the two.

Canonical source(s) in the research code:
  - hydra_git scripts/revisions_2026-11/t3_ablation_floors.py and t3_resume.py  — ablated floors (fast sorted-draw
    floor) and the larger-of-two-floors verdicts (reviewer revisions 2026-11, A4; reference values in
    tests/fixtures/ablation_floors_reference.csv.gz)
  - scripts/function_a/single_unit_ablation.py  — the intact floors, raw dW, and floor draws

Reads: $HYDRA_MODELS (ReLU W = 8, 16, 24, seeds 0-4); raw dW on the first 2,000 of uniform_inputs() (as
  fig10_11_12_data/export.py); floor draws mlp_input_draws() (20 draws of 2,000 inputs, torch seeds 60,000 + r), for
  the intact network and for each ablation; dead threshold 1e-10.
Writes: ablation_floors.csv, ablation_floors_meta.json, manifest.json, claims.json

Floors use sampling_floor_sorted (each draw sorted once). A network (intact or ablated) with dead inputs in some floor
draws has draws of different sizes; those floors use sampling_floor (scipy). The two agree to about 1e-17, and the intact floors
equal Fig 10-12's (scipy) floors to 1e-15 (tests/test_ablation_floors.py).

Not part of make all-data or pub-check (about 15 min on an Apple M2): run make part3-floors.

Status: NEW (port of t3_ablation_floors.py / t3_resume.py: floors, dW, and verdicts; the MSE and polytope columns of
the revision analysis are in Fig 9 and Figs 10-12).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

FIGURE = "ablation_floors"
SEEDS, WIDTHS, N_DW, DEAD = (0, 1, 2, 3, 4), (8, 16, 24), 2000, 1e-10
WORKERS = 4  # each worker holds 20 sorted draws of ~2M S_ij values (~320 MB)


def floor_of(weights, layer: int | None = None, unit: int | None = None) -> tuple[float, str]:
    """Sampling floor of the network (ablated at layer/unit if given): (floor, "sorted" or "scipy")."""
    from hydra_jacobian.ablation import ablated_jacobians
    from hydra_jacobian.distances import mlp_input_draws, sampling_floor, sampling_floor_sorted
    from hydra_jacobian.similarity import sij_values, unit_jacobians

    draws = []
    for x in mlp_input_draws():
        U, _ = unit_jacobians(ablated_jacobians(weights, x, layer, unit), DEAD)
        if len(U) < 2:
            raise ValueError(f"layer {layer} unit {unit}: fewer than 2 live inputs in a floor draw")
        v = sij_values(U)
        v.sort()
        draws.append(v)
    if len({v.size for v in draws}) == 1:
        return sampling_floor_sorted(draws).floor, "sorted"
    return sampling_floor(draws).floor, "scipy"


def weights_of(seed: int, w: int) -> list[np.ndarray]:
    from hydra_jacobian.mlp import checkpoint_path, load

    return load(checkpoint_path("relu", w, seed))[0].weights()


def intact_job(args: tuple[int, int]) -> tuple[tuple[int, int], float, str]:
    import torch

    torch.set_num_threads(1)
    seed, w = args
    return (seed, w), *floor_of(weights_of(seed, w))


def layer_job(args: tuple[int, int, int, float]) -> list[list]:
    """Every ablation in one layer of one network."""
    import torch

    torch.set_num_threads(1)
    from hydra_jacobian.ablation import ablated_jacobians
    from hydra_jacobian.distances import dw
    from hydra_jacobian.jacobian import uniform_inputs
    from hydra_jacobian.similarity import sij_values, unit_jacobians

    seed, w, layer, floor_intact = args
    Ws = weights_of(seed, w)
    X = uniform_inputs()
    s0 = sij_values(unit_jacobians(ablated_jacobians(Ws, X[:N_DW]), DEAD)[0])
    z1 = X @ Ws[0].T
    active = (z1 > 0) if layer == 1 else (np.maximum(z1, 0) @ Ws[1].T > 0)
    rows = []
    for k in range(w):
        d = dw(s0, sij_values(unit_jacobians(ablated_jacobians(Ws, X[:N_DW], layer, k), DEAD)[0]))
        fa, method = floor_of(Ws, layer, k)
        fl = max(floor_intact, fa)
        rows.append([w, seed, layer, k, bool(active[:, k].any()), d, floor_intact, fa, fl, d > fl, d > floor_intact,
                     method])
    return rows


def main() -> None:
    nets = [(s, w) for w in WIDTHS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(WORKERS, os.cpu_count() or 1)) as ex:
        intact = {key: (f, m) for key, f, m in ex.map(intact_job, nets)}
        jobs = sorted([(s, w, layer, intact[(s, w)][0]) for s, w in nets for layer in (1, 2)], key=lambda j: -j[1])
        rows = sorted((r for res in ex.map(layer_job, jobs) for r in res), key=lambda r: (r[0], r[1], r[2], r[3]))
    fi = np.array([r[6] for r in rows])
    fa = np.array([r[7] for r in rows])
    above_max = np.array([r[9] for r in rows])
    above_intact = np.array([r[10] for r in rows])
    active = np.array([r[4] for r in rows])
    higher = fa > fi
    summary = {"n_ablations": len(rows), "n_ablated_floor_higher": int(higher.sum()),
               "n_ablated_floor_equal": int((fa == fi).sum()), "n_ablated_floor_equal_never_active":
               int(((fa == fi) & ~active).sum()), "frac_ablated_floor_higher": float(higher.mean()),
               "median_floor_ratio": float(np.median(fa / fi)), "n_above_larger_floor": int(above_max.sum()),
               "n_above_intact_floor": int(above_intact.sum()),
               "verdicts_identical": bool(np.array_equal(above_max, above_intact)),
               "n_scipy_floors_ablated": sum(r[11] == "scipy" for r in rows),
               "intact_floors_scipy": [f"W{w} seed {s}" for (s, w), (_, m) in intact.items() if m == "scipy"]}
    d = out_dir(FIGURE)
    files = [write_csv(d / "ablation_floors.csv", ["W", "seed", "layer", "unit", "unit_active", "dW", "floor_intact",
                                                   "floor_ablated", "floor", "above_floor", "above_intact_floor",
                                                   "floor_ablated_method"], rows),
             write_json(d / "ablation_floors_meta.json", summary)]
    write_manifest(FIGURE, files, {"widths": list(WIDTHS), "seeds": list(SEEDS), "n_dW_inputs": N_DW,
                                   "dead_threshold": DEAD, "floor": {"n_draws": 20, "n_inputs": 2000,
                                                                     "base_seed": 60_000, "quantile": 0.95},
                                   "rule": "dW above floor if dW > max(intact floor, ablated floor)",
                                   "models": "$HYDRA_MODELS"})
    loc = "Part 3 text and Methods (per-ablation floors, reviewer revision A4)"
    write_claims(FIGURE, [
        claim("frac_ablated_floor_higher", summary["frac_ablated_floor_higher"],
              loc + ": the ablated network's floor exceeds the intact floor in 78% of ablations"),
        claim("median_floor_ratio", summary["median_floor_ratio"], loc + ": by a median factor of 1.16"),
        claim("n_above_floor", summary["n_above_larger_floor"], loc + ": 423 ablations above the floor"),
        claim("verdicts_same_against_either_floor", summary["verdicts_identical"],
              loc + ": every verdict is the same against the intact floor and the larger floor"),
    ])
    print(summary)


if __name__ == "__main__":
    main()
