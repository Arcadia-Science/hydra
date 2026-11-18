"""Part 3 data producer: can a single-unit ablation overturn an orthogonal pathway relationship? For every orthogonal
polytope pair (|S_pq| < 0.05) in the 15 ReLU networks, the largest |S| after any single-unit ablation.

Methods, "Comparing polytopes": "We recorded, for each orthogonal pair, the largest |Sij| produced by any single
ablation." Used in the Discussion (line 337): single units can "overturn the relationships between its pathways" near
w*, and "with added capacity, the same modes become harder to disrupt".

Canonical source(s) in the original research code:
  - scripts/function_a/part3_distributed_routing.py:98 run (Part B)  — orthogonal pairs, closed-form layer-2 and
    measured layer-1 ablations, part3_orthogonal_ablation.csv (S_after per pair and ablation)
  - scripts/function_a/part3_summary_figures.py  — the 0.9 cutoff for "max |S_after| > 0.9"

Definitions (as the original):
  Polytope (CP): activation pattern of the 10,000 shared inputs (= Jacobian class at eps 1e-12; asserted).
  S_pq = cos(J(p), J(q)) with J(p) the Jacobian of polytope p; orthogonal: |S_pq| < 0.05 (both Jacobians live).
  Layer-2 unit k: closed form, J_abl = J - d2_k w3_k (W2[k] D1) W1 (hydra_jacobian.ablation.second_layer_prediction); its
    agreement with the measured (autograd) ablated Jacobians is recorded in the meta.
  Layer-1 unit k: measured Jacobians of the ablated network. A polytope keeps one Jacobian if all its inputs agree
    within 1e-12 (Chebyshev); if it splits, its direction is the mean unit Jacobian over its inputs (dead ones,
    ||J|| < 1e-10, excluded).
  S after = cos of the two ablated polytope directions (NaN if either is dead); per pair, the maximum |S| over the
    network's 2W single-unit ablations.

Reads: released checkpoints ($HYDRA_MODELS, ReLU W in {8, 16, 24}, seeds 0-4); the 10,000 shared inputs
  (hydra_jacobian.jacobian.uniform_inputs).
Writes (<outputs>/pub1/fig10_11_12_orthogonal/): orthogonal_pairs_max_abs_s.csv, orthogonal_overturn_meta.json,
  manifest.json, claims.json

Status: NEW producer (ported from Part B of the original).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

SEEDS, WIDTHS = (0, 1, 2, 3, 4), (8, 16, 24)
ORTH, CUTOFF, EPS, DEAD = 0.05, 0.9, 1e-12, 1e-10
FIGURE = "fig10_11_12_orthogonal"


def cosv(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na >= DEAD and nb >= DEAD else float("nan")


def polytope_directions(Ja: np.ndarray, members: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per polytope: its single ablated Jacobian, or (if it split) the mean unit Jacobian of its live inputs."""
    from hydra_jacobian.similarity import unit_jacobians

    single = np.array([np.abs(Ja[m] - Ja[m[0]]).max() <= EPS for m in members])
    norms = np.linalg.norm(Ja, axis=1)
    out = np.full((len(members), Ja.shape[1]), np.nan)
    for c, m in enumerate(members):
        if single[c]:
            out[c] = Ja[m[0]]
        else:
            live = m[norms[m] >= DEAD]
            if live.size:
                out[c] = unit_jacobians(Ja[live], DEAD)[0].mean(axis=0)
    return out, single


def run_network(args: tuple[int, int]) -> dict:
    import torch

    torch.set_num_threads(1)
    from hydra_jacobian.ablation import ablated_jacobians, second_layer_prediction
    from hydra_jacobian.jacobian import uniform_inputs
    from hydra_jacobian.mlp import checkpoint_path, load
    from hydra_jacobian.polytopes import activation_patterns, jacobian_classes, same_partition

    seed, W = args
    model, _ = load(checkpoint_path("relu", W, seed))
    Ws = model.weights()
    X = uniform_inputs()
    pat = activation_patterns(Ws, X)
    J = ablated_jacobians(Ws, X)
    pat_u, pid = np.unique(pat, axis=0, return_inverse=True)
    pid = pid.ravel()
    assert same_partition(pid, jacobian_classes(J))
    n_cp = pat_u.shape[0]
    members = [np.flatnonzero(pid == c) for c in range(n_cp)]
    first = np.array([m[0] for m in members])
    JC = J[first]
    orth = [(p, q, s) for p, q in combinations(range(n_cp), 2)
            if not np.isnan(s := cosv(JC[p], JC[q])) and abs(s) < ORTH]
    best = {(p, q): (-1.0, float("nan"), 0, 0) for p, q, _ in orth}  # |S| max, S at max, layer, unit
    n_nan = dict.fromkeys(best, 0)
    closed_err, splits = 0.0, 0
    for layer in (1, 2):
        for k in range(W):
            Ja = ablated_jacobians(Ws, X, layer, k)
            if layer == 2:
                Jp = second_layer_prediction(Ws, X, J, k)
                closed_err = max(closed_err, float(np.abs(Jp - Ja).max()))
                dirs = Jp[first]
            else:
                dirs, single = polytope_directions(Ja, members)
                splits += int((~single).sum())
            for p, q, _ in orth:
                s1 = cosv(dirs[p], dirs[q])
                if np.isnan(s1):
                    n_nan[(p, q)] += 1
                elif abs(s1) > best[(p, q)][0]:
                    best[(p, q)] = (abs(s1), s1, layer, k)
    rows = [[f"seed{seed}_W{W}", W, seed, p, q, s0, best[(p, q)][0] if best[(p, q)][0] >= 0 else float("nan"),
             best[(p, q)][1], best[(p, q)][2], best[(p, q)][3], n_nan[(p, q)]] for p, q, s0 in orth]
    info = {"seed": seed, "W": W, "Pc": n_cp, "orthogonal_pairs": len(orth), "max_closed_form_err_layer2": closed_err,
            "layer1_polytope_splits": splits}
    return {"seed": seed, "W": W, "rows": rows, "info": info}


def main() -> None:
    import pandas as pd

    from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

    jobs = [(s, w) for w in WIDTHS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as ex:
        results = sorted(ex.map(run_network, jobs), key=lambda r: (r["W"], r["seed"]))
    cols = ["network_id", "W", "seed", "poly_p", "poly_q", "S_pq", "max_abs_S_after", "S_after_at_max",
            "layer_at_max", "unit_at_max", "n_ablations_dead"]
    rows = [row for r in results for row in r["rows"]]
    df = pd.DataFrame(rows, columns=cols)
    if df.max_abs_S_after.isna().any():
        raise ValueError("an orthogonal pair has no live ablated direction under any ablation")
    per_w, per_net = {}, {}
    for w in WIDTHS:
        g = df[df.W == w].max_abs_S_after
        q = g.quantile([0.25, 0.5, 0.75, 0.95])
        per_w[w] = {"n_pairs": int(g.size), "frac_gt_cutoff": float((g > CUTOFF).mean()), "n_gt_cutoff": int((g > CUTOFF).sum()),
                    "median": float(q[0.5]), "q25": float(q[0.25]), "q75": float(q[0.75]), "p95": float(q[0.95]),
                    "max": float(g.max()), "min": float(g.min()),
                    "histogram_edges": np.linspace(0, 1, 21).tolist(),
                    "histogram_counts": np.histogram(g, bins=np.linspace(0, 1, 21))[0].tolist()}
    for (w, s), g in df.groupby(["W", "seed"]):
        per_net[f"seed{s}_W{w}"] = {"n_pairs": int(len(g)), "frac_gt_cutoff": float((g.max_abs_S_after > CUTOFF).mean())}
    d = out_dir(FIGURE)
    files = [write_csv(d / "orthogonal_pairs_max_abs_s.csv", cols, rows)]
    meta = {"per_W": per_w, "per_network": per_net, "networks": {f"seed{r['seed']}_W{r['W']}": r["info"] for r in results},
            "max_closed_form_err_layer2": max(r["info"]["max_closed_form_err_layer2"] for r in results),
            "definitions": {"orthogonal": f"|S_pq| < {ORTH}", "cutoff": f"max |S_after| > {CUTOFF}",
                            "layer2": "closed form (second_layer_prediction)",
                            "layer1": "measured; split polytope -> mean unit Jacobian of its live inputs"}}
    files.append(write_json(d / "orthogonal_overturn_meta.json", meta))
    write_manifest(FIGURE, files, {"seeds": SEEDS, "widths": WIDTHS, "n_inputs": 10_000, "input_seed": 0,
                                   "orthogonal_threshold": ORTH, "cutoff": CUTOFF, "eps": EPS, "dead_threshold": DEAD,
                                   "models": "$HYDRA_MODELS"})
    loc = ("Methods, Comparing polytopes: 'the largest |Sij| produced by any single ablation'; Discussion (line 337): "
           "'single units can rotate its modes and overturn the relationships between its pathways'")
    write_claims(FIGURE, [claim(f"frac_orthogonal_pairs_max_abs_S_gt_0.9_W{w}", per_w[w]["frac_gt_cutoff"], loc)
                          for w in WIDTHS]
                 + [claim(f"n_orthogonal_pairs_W{w}", per_w[w]["n_pairs"], loc) for w in WIDTHS])
    print({w: {k: v for k, v in s.items() if not k.startswith("histogram")} for w, s in per_w.items()},
          "closed-form err", meta["max_closed_form_err_layer2"])


if __name__ == "__main__":
    main()
