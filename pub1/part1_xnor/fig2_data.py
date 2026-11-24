"""Fig 2 data producer: Jacobian field of a·b and of the network (d), output and Jacobian vs a·b and [b, a] (f),
quadrant-sorted S_ij matrix (g), and S_ij by quadrant relation over the 10,000 shared inputs.

Canonical source(s) in the original research code:
  - notebooks/validate_pairwise_func_a_noise.py:167-250  — quadrant-sorted S_ij (500 inputs, stable sort by
    quadrant code 2·[a > 0] + [b > 0]); replaced by a float64 500-input subset of the shared inputs (decision
    2026-11-03)
  - scripts/diagnose_jacobian_reconstruction.py, scripts/diagnose_silu_func_a.py:211-214,518-519  — output vs a·b
    and Jacobian cosine (hydra_jacobian.mlp.learned_function_metrics); the originals used 500 held-out inputs
    (torch seed 42, hydra_jacobian.mlp.heldout_inputs)
  - scripts/function_a/plot_fig2c_mlp_vs_analytical_n2000.py  — the held-out inputs used here (2,000,
    np.random.default_rng(2026).uniform(-1, 1)) and R² for ReLU W = 16 seed 0 (reviewer revision A6)
  - Jacobian field and S_ij by quadrant relation: NEW producers (no original)

Reads: $HYDRA_MODELS via pub1.part1_xnor.train (ReLU W = 16 seed 0; all networks for the learned-function table);
  hydra_jacobian.jacobian.uniform_inputs() (10,000, torch seed 0); held-out inputs
  np.random.default_rng(2026).uniform(-1, 1, (2000, 2)).
Writes: fig2d_jacobian_field.csv, fig2f_output_vs_target.csv, fig2f_learned_function.csv, fig2g_sij_matrix.npz,
  fig2_sij_by_quadrant.csv, fig2_meta.json, manifest.json, claims.json

Subset rule (panel g): the first 500 of the 10,000 shared inputs (an i.i.d. uniform draw), stable-sorted by the
original's quadrant code 2·[a > 0] + [b > 0] (order (−,−), (−,+), (+,−), (+,+)), original order within a quadrant.

Status: PORTED. Revised: the learned-function check uses the 2,000 held-out inputs of the Fig 2c original instead of
the 500 (torch seed 42) of diagnose_silu_func_a.py (reviewer revision A6).
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from hydra_jacobian import mlp
from hydra_jacobian.jacobian import model_jacobians, uniform_inputs
from hydra_jacobian.similarity import unit_jacobians
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest
from pub1.part1_xnor.train import load, model_path

FIGURE = "fig2"
WIDTH, SEED, ACT = 16, 0, "relu"
DEAD = 1e-6
N_HELDOUT, HELDOUT_SEED = 2000, 2026
N_SUBSET, GRID_N = 500, 30
NEAR_ZERO = 0.05
W_STAR = {"relu": 8, "silu": 4}  # the Fig 4e w* (tests/test_cited_checks.py)
QUAD_NAMES = ["(-,-)", "(-,+)", "(+,-)", "(+,+)"]
HELDOUT = f"{N_HELDOUT:,}, np.random.default_rng({HELDOUT_SEED}).uniform(-1, 1)"


def quadrant_code(X: np.ndarray) -> np.ndarray:
    return 2 * (X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)


def relation(qi: int, qj: int) -> str:
    """same / adjacent (one sign differs) / opposite (both differ)."""
    return ("same", "adjacent", "adjacent", "opposite")[qi ^ qj]


def sij_by_relation(U: np.ndarray, q: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {"same": [], "adjacent": [], "opposite": []}
    for qi in range(4):
        for qj in range(qi, 4):
            S = np.clip(U[q == qi] @ U[q == qj].T, -1.0, 1.0)
            out[relation(qi, qj)].append(S[np.triu_indices_from(S, 1)] if qi == qj else S.ravel())
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> None:
    d = out_dir(FIGURE)
    net = load(ACT, WIDTH, SEED)
    meta: dict = {"network": {"activation": ACT, "width": WIDTH, "seed": SEED,
                              "checkpoint": model_path(ACT, WIDTH, SEED).name}}

    # d: analytical and network Jacobians on a 30 x 30 grid of cell centres
    g = -1.0 + (np.arange(GRID_N) + 0.5) * 2.0 / GRID_N
    ga, gb = np.meshgrid(g, g)
    grid = np.stack([ga.ravel(), gb.ravel()], axis=1)
    j_grid = model_jacobians(net, grid)[:, 0, :]
    rows_d = [[grid[k, 0], grid[k, 1], grid[k, 1], grid[k, 0], j_grid[k, 0], j_grid[k, 1]] for k in range(len(grid))]

    # f: output vs a·b, Jacobian vs [b, a] on the held-out inputs
    xh = np.random.default_rng(HELDOUT_SEED).uniform(-1.0, 1.0, (N_HELDOUT, 2))
    m64 = copy.deepcopy(net).double().eval()
    with torch.no_grad():
        f_h = m64(torch.as_tensor(xh)).reshape(-1).numpy()
    j_h = model_jacobians(net, xh)[:, 0, :]
    ref = xh[:, ::-1]
    cos_h = np.einsum("ij,ij->i", j_h, ref) / (np.linalg.norm(j_h, axis=1) * np.linalg.norm(ref, axis=1))
    rows_f = [[xh[k, 0], xh[k, 1], f_h[k], xh[k, 0] * xh[k, 1], j_h[k, 0], j_h[k, 1], cos_h[k]] for k in range(len(xh))]
    var_ab = float(np.var(xh[:, 0] * xh[:, 1]))
    rows_lf, lf = [], {}
    for act in mlp.ACTIVATIONS:
        for w in sorted({w for a, w, _, _ in mlp.inventory() if a == act}):
            for s in range(5):
                m = mlp.learned_function_metrics(load(act, w, s), xh)
                r2 = 1.0 - m["output_mse"] / var_ab
                rows_lf.append([act, w, s, m["output_mse"], r2, m["jacobian_cosine"], m["jacobian_cosine_median"],
                                m["n_excluded"]])
                lf[(act, w, s)] = (m["output_mse"], r2, m["jacobian_cosine"])
    summ = {}
    for act, ws in W_STAR.items():
        v = np.array([x for (a, w, _), x in lf.items() if a == act and w >= ws])
        summ[act] = {"widths_at_or_above_w_star": sorted({w for (a, w, _) in lf if a == act and w >= ws}),
                     "n_networks": len(v), "output_mse_min": v[:, 0].min(), "output_mse_max": v[:, 0].max(),
                     "output_mse_median": float(np.median(v[:, 0])), "r2_min": v[:, 1].min(), "r2_max": v[:, 1].max(),
                     "r2_median": float(np.median(v[:, 1])), "jacobian_cosine_min": v[:, 2].min(),
                     "jacobian_cosine_max": v[:, 2].max(), "jacobian_cosine_median": float(np.median(v[:, 2]))}
    meta["learned_function"] = {"heldout": HELDOUT, "var_ab": var_ab, **summ}

    # g: S_ij on the 500-input subset, quadrant-sorted; S_ij by quadrant relation on all 10,000
    X = uniform_inputs()
    J = model_jacobians(net, X)
    U, live = unit_jacobians(J, DEAD)
    if not live.all():
        raise ValueError(f"{int((~live).sum())} dead inputs at threshold {DEAD}")
    q = quadrant_code(X)
    idx = np.argsort(q[:N_SUBSET], kind="stable")
    u_sub = U[idx]
    t_sub = X[idx][:, ::-1] / np.linalg.norm(X[idx], axis=1, keepdims=True)
    s_net, s_true = np.clip(u_sub @ u_sub.T, -1.0, 1.0), np.clip(t_sub @ t_sub.T, -1.0, 1.0)
    npz = d / "fig2g_sij_matrix.npz"
    np.savez_compressed(npz, input_index=idx, x=X[idx], quadrant=q[idx], sij_network=s_net, sij_analytical=s_true)

    t_all = X[:, ::-1] / np.linalg.norm(X, axis=1, keepdims=True)
    rel_net, rel_true = sij_by_relation(U, q), sij_by_relation(t_all, q)
    edges = np.linspace(-1.0, 1.0, 81)
    rows_q, by_rel = [], {}
    for name, rel in (("network", rel_net), ("analytical", rel_true)):
        for r, s in rel.items():
            hist = np.histogram(s, bins=edges)[0]
            rows_q += [[name, r, edges[b], edges[b + 1], int(hist[b]), hist[b] / s.size] for b in range(len(hist))]
            by_rel[f"{name}_{r}"] = {"n_pairs": int(s.size), "median": float(np.median(s)), "mean": float(s.mean()),
                                     "frac_abs_lt_0.05": float((np.abs(s) < NEAR_ZERO).mean()),
                                     "frac_gt_0.95": float((s > 0.95).mean()), "frac_lt_-0.95": float((s < -0.95).mean())}
    meta["sij_by_quadrant_relation"] = by_rel
    meta["panel_g"] = {"n_inputs": N_SUBSET, "subset": f"first {N_SUBSET} of uniform_inputs(), stable-sorted by "
                       "quadrant code 2*[a>0]+[b>0]", "quadrant_counts": {QUAD_NAMES[c]: int((q[idx] == c).sum())
                                                                           for c in range(4)}}

    files = [write_csv(d / "fig2d_jacobian_field.csv", ["a", "b", "Jstar_a", "Jstar_b", "J_a", "J_b"], rows_d),
             write_csv(d / "fig2f_output_vs_target.csv", ["a", "b", "output", "ab", "J_a", "J_b", "cos_J_Jstar"], rows_f),
             write_csv(d / "fig2f_learned_function.csv", ["activation", "width", "seed", "output_mse", "r2",
                                                          "jacobian_cosine_mean", "jacobian_cosine_median",
                                                          "n_excluded"], rows_lf),
             npz,
             write_csv(d / "fig2_sij_by_quadrant.csv", ["jacobian", "quadrant_relation", "bin_lo", "bin_hi", "n_pairs",
                                                        "fraction"], rows_q),
             write_json(d / "fig2_meta.json", meta)]
    write_manifest(FIGURE, files, {"network": meta["network"], "inputs": "uniform_inputs(): 10,000, torch seed 0",
                                   "heldout": HELDOUT, "dtype": "float64",
                                   "dead_threshold": DEAD, "panel_g_subset": meta["panel_g"]["subset"],
                                   "grid": f"{GRID_N} x {GRID_N} cell centres on [-1, 1]^2", "w_star": W_STAR,
                                   "models": "$HYDRA_MODELS"})
    rn, ra = by_rel, summ
    loc_g = "Text line 92 (Figure 2g)"
    loc_lf = "Part 1 text line 80 and Methods 'Training' [FILL] (proposed pub text revision)"
    write_claims(FIGURE, [
        claim("g_same_quadrant_median_sij", rn["network_same"]["median"], loc_g + ": 'same quadrant tend to have Sij near 1'"),
        claim("g_opposite_quadrant_median_sij", rn["network_opposite"]["median"],
              loc_g + ": 'diagonally opposite quadrants tend to have Sij near −1'"),
        claim("g_same_quadrant_near_zero_exceeds_analytical",
              rn["network_same"]["frac_abs_lt_0.05"] > rn["analytical_same"]["frac_abs_lt_0.05"],
              "Text lines 92-94: 'many pairs … Sij near 0, even … same quadrant'; 'the trained network exaggerates this'"),
        claim("c_relu_w16_seed0_r2", lf[(ACT, WIDTH, SEED)][1],
              "Fig 2c: 'R² = 0.958' (2,000 held-out inputs; reviewer revision A6)"),
        claim("relu_output_mse_median", ra["relu"]["output_mse_median"], loc_lf + ": 'output MSE ≈ 0.005'"),
        claim("relu_r2_median", ra["relu"]["r2_median"], loc_lf + ": 'R² ≈ 0.96'"),
        claim("relu_jacobian_cosine_median", ra["relu"]["jacobian_cosine_median"], loc_lf + ": 'mean cosine of ≈ 0.89'"),
        claim("silu_output_mse_max", ra["silu"]["output_mse_max"], loc_lf + ": 'MSE about 1e-5'"),
        claim("silu_jacobian_cosine_min", ra["silu"]["jacobian_cosine_min"], loc_lf + ": 'cosine ≥ 0.9999'"),
    ])
    print({k: v for k, v in meta.items() if k != "sij_by_quadrant_relation"})
    print({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in by_rel.items()})


if __name__ == "__main__":
    main()
