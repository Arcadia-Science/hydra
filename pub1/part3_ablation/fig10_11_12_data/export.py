"""Figs 10-12 data producer: Part 3 distributed-routing arrays (polytope pairs, sectors and staircase, mode support,
mode stability, dW vs floor) for the 15 ReLU networks.

Canonical source(s) in the original research code:
  - scripts/function_a/export_fig10_data.py  — Figs 10-12 data export (column layout reproduced)
  - scripts/function_a/part3_distributed_routing.py:98 run  — pairs, 100,000-angle ring sweep (adjacency, sector
    midpoints), mode support, per-ablation mode shifts and output change
  - scripts/function_a/part3_summary_figures.py:148 sectors_primary  — sectors of the primary network (Fig 10b, c)
  - scripts/function_a/single_unit_ablation.py  — dW (first 2,000 inputs) and per-network sampling floors

Reads: released checkpoints ($HYDRA_MODELS, ReLU W in {8, 16, 24}, seeds 0-4); the 10,000 shared inputs
  (hydra_jacobian.jacobian.uniform_inputs); floor draws torch seeds 60,000 + r (hydra_jacobian.distances.mlp_input_draws).
Writes: fig10a_polytope_pairs.csv, fig10bc_polytopes.csv, fig10bc_staircase.csv, fig10d_polytopes_per_mode.csv,
  fig10e_active_units.csv, fig10fgh_ablations.csv, fig10_meta.json, manifest.json, claims.json

Status: PORTED (pub figure numbering: Fig 10 = pairs and staircase (a-c), Fig 11 = mode support (a, b),
Fig 12 = ablation effects; the original file names keep the "fig10" prefix).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np

SEEDS, WIDTHS, PRIMARY = (0, 1, 2, 3, 4), (8, 16, 24), (0, 16)
N_ANG = 100_000
EPS, DEAD, N_DW = 1e-12, 1e-10, 2000
FIG5 = (5156, 6736)  # the Figure 3 example pair (inputs of the 10,000)
FIGURE = "fig10_11_12"


def nid(seed: int, w: int) -> str:
    return f"seed{seed}_W{w}"


def s_bin(s: float) -> str:
    if np.isnan(s):
        return "dead"
    if s < -0.95:
        return "antiparallel"
    if s > 0.95:
        return "parallel"
    return "orthogonal" if abs(s) < 0.05 else "intermediate"


def cosv(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na >= DEAD and nb >= DEAD else float("nan")


def ang_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def ring_runs(weights, ang: np.ndarray, key_of_pattern) -> list[tuple[int, int, int]]:
    """Runs of identical activation patterns along the unit circle: (id, start index, length), wrapping."""
    from hydra_jacobian.polytopes import activation_patterns

    rp = activation_patterns(weights, np.stack([np.cos(ang), np.sin(ang)], 1))
    rid = key_of_pattern(rp)
    starts = np.flatnonzero(rid != np.roll(rid, 1))
    return [(int(rid[a]), int(a), int(b - a)) for a, b in zip(starts, np.r_[starts[1:], starts[0] + len(ang)])]


def modes_of(J: np.ndarray):
    """Mode centers (P, 2) and per-input labels (-1 = dead, ||J|| < 1e-10), Methods procedure."""
    from hydra_jacobian.modes import functional_polytopes
    from hydra_jacobian.similarity import unit_jacobians

    U, live = unit_jacobians(J, DEAD)
    lab = np.full(len(J), -1)
    if not len(U):
        return np.zeros((0, 2)), lab
    m = functional_polytopes(U)
    lab[live] = m.labels
    return m.centers, lab


def run_network(args: tuple[int, int]) -> dict:
    import torch

    torch.set_num_threads(1)
    from scipy.optimize import linear_sum_assignment

    from hydra_jacobian.ablation import ablated_jacobians
    from hydra_jacobian.distances import dw, mlp_input_draws, sampling_floor
    from hydra_jacobian.jacobian import uniform_inputs
    from hydra_jacobian.mlp import checkpoint_path, load
    from hydra_jacobian.polytopes import activation_patterns, jacobian_classes, same_partition
    from hydra_jacobian.similarity import sij_values, unit_jacobians

    seed, W = args
    model, _ = load(checkpoint_path("relu", W, seed))
    Ws = model.weights()
    W1, W2, W3 = Ws
    w3 = W3[0]
    X = uniform_inputs()
    pat = activation_patterns(Ws, X)
    J = ablated_jacobians(Ws, X)
    pat_u, pid = np.unique(pat, axis=0, return_inverse=True)
    pid = pid.ravel()
    assert same_partition(pid, jacobian_classes(J))
    n_cp = pat_u.shape[0]
    JC = np.stack([J[pid == c][0] for c in range(n_cp)])
    index = {p.tobytes(): c for c, p in enumerate(pat_u)}

    def key_of(rp: np.ndarray) -> np.ndarray:
        return np.array([index.get(p.tobytes(), -1) for p in rp])

    # ring sweep: adjacency and sector midpoints (part3_distributed_routing)
    ang = np.linspace(0, 2 * np.pi, N_ANG, endpoint=False)
    runs = ring_runs(Ws, ang, key_of)
    mid = np.full(n_cp, np.nan)
    for c, a, n in runs:
        if c >= 0:
            mid[c] = np.degrees(ang[(a + n // 2) % N_ANG]) if n % 2 else np.degrees(ang[a % N_ANG] + (n / 2) * 2 * np.pi / N_ANG)
    mid = np.mod(mid, 360)
    adj = {(min(runs[t][0], runs[(t + 1) % len(runs)][0]), max(runs[t][0], runs[(t + 1) % len(runs)][0]))
           for t in range(len(runs)) if runs[t][0] >= 0 and runs[(t + 1) % len(runs)][0] >= 0
           and runs[t][0] != runs[(t + 1) % len(runs)][0]}
    pairs = []
    for p, q in combinations(range(n_cp), 2):
        s = cosv(JC[p], JC[q])
        pairs.append((nid(seed, W), W, p, q, s, (p, q) in adj, int((pat_u[p] != pat_u[q]).sum()), np.isnan(s)))

    # modes, intact and per ablation; output change; dW vs floor
    centers0, flab0 = modes_of(J)
    target = X[:, 0] * X[:, 1]

    def fwd(mvec: np.ndarray) -> np.ndarray:
        h1 = np.maximum(X @ W1.T, 0) * mvec[:W]
        return (np.maximum(h1 @ W2.T, 0) * mvec[W:]) @ w3

    f0 = fwd(np.ones(2 * W))
    s0 = sij_values(unit_jacobians(J[:N_DW], DEAD)[0])
    floor = sampling_floor([sij_values(unit_jacobians(ablated_jacobians(Ws, x), DEAD)[0]) for x in mlp_input_draws()]).floor
    abl, hungarian_differs = [], 0
    for layer in (1, 2):
        for k in range(W):
            u = (layer - 1) * W + k
            Ja = ablated_jacobians(Ws, X, layer, k)
            centers1, _ = modes_of(Ja)
            shift = [min(ang_deg(c0, c1) for c1 in centers1) for c0 in centers0] if len(centers1) else [np.nan]
            if len(centers1) == len(centers0) and len(centers0):
                cost = np.degrees(np.arccos(np.clip(centers0 @ centers1.T, -1, 1)))
                r, c = linear_sum_assignment(cost)
                hungarian_differs += int(not np.allclose(np.sort(cost[r, c]), np.sort(shift), atol=1e-12))
            mvec = np.ones(2 * W)
            mvec[u] = 0
            fa = fwd(mvec)
            sa = sij_values(unit_jacobians(Ja[:N_DW], DEAD)[0])
            d = dw(s0, sa) if len(sa) else float("nan")
            abl.append({"W": W, "network_id": nid(seed, W), "seed": seed, "layer": layer, "unit": k,
                        "unit_active": bool(pat[:, u].any()), "P_before": len(centers0), "P_after": len(centers1),
                        "worst_mode_shift_deg": float(np.max(shift)), "median_mode_shift_deg": float(np.median(shift)),
                        "dW": d, "floor_p95": floor, "dW_over_floor": d / floor,
                        "mse_vs_target": float(np.mean((fa - target) ** 2)), "mse_intact": float(np.mean((f0 - target) ** 2)),
                        "output_msd": float(np.mean((fa - f0) ** 2))})

    # mode support
    cp_mode = np.array([np.bincount(flab0[pid == c][flab0[pid == c] >= 0], minlength=len(centers0)).argmax()
                        if (flab0[pid == c] >= 0).any() else -1 for c in range(n_cp)])
    support = [(W, nid(seed, W), mi, int((cp_mode == mi).sum())) for mi in range(len(centers0))]
    cps = [(W, nid(seed, W), c, int(pat_u[c, W:].sum()), int(cp_mode[c])) for c in range(n_cp)]
    out = {"seed": seed, "W": W, "pairs": pairs, "abl": abl, "support": support, "cps": cps,
           "info": {"Pc": n_cp, "ring_sectors": len(runs), "ring_sectors_unsampled": sum(r[0] < 0 for r in runs),
                    "P": len(centers0), "floor_p95": floor, "hungarian_vs_nearest_differ": hungarian_differs,
                    "centers_deg": [float(np.degrees(np.arctan2(c[1], c[0]))) for c in centers0]}}
    if (seed, W) == PRIMARY:
        out["primary"] = primary_sectors(Ws, centers0, key_of)
    return out


def primary_sectors(Ws, centers0: np.ndarray, key_of) -> dict:
    """Fig 10b, c: sectors of the primary network on linspace(-pi, pi, 100000) (part3_summary_figures.sectors_primary)."""
    from hydra_jacobian.ablation import ablated_jacobians
    from hydra_jacobian.jacobian import uniform_inputs
    from hydra_jacobian.polytopes import activation_patterns

    ang = np.linspace(-np.pi, np.pi, N_ANG, endpoint=False)
    ring = np.stack([np.cos(ang), np.sin(ang)], 1)
    rp = activation_patterns(Ws, ring)
    rkey = np.unique(rp, axis=0, return_inverse=True)[1].ravel()
    starts = np.flatnonzero(rkey != np.roll(rkey, 1))
    Jr = ablated_jacobians(Ws, ring)
    secs = []
    for a0, a1 in zip(starts, np.r_[starts[1:], starts[0] + N_ANG]):
        idx = np.arange(a0, a1) % N_ANG
        Jc = Jr[idx[len(idx) // 2]]
        assert np.abs(Jr[idx] - Jc).max() <= EPS
        phi0 = np.degrees(ang[a0 % N_ANG])
        u = Jc / np.linalg.norm(Jc)
        secs.append({"phi0": phi0, "phi1": phi0 + 360 * (a1 - a0) / N_ANG,
                     "theta": float(np.degrees(np.arctan2(Jc[1], Jc[0]))), "mode": int(np.argmax(centers0 @ u)),
                     "cp_id": int(key_of(rp[idx[:1]])[0])})
    X = uniform_inputs()
    phis = [float(np.degrees(np.arctan2(X[i, 1], X[i, 0]))) for i in FIG5]

    def sec_of(phi: float) -> int:
        return next(k for k, s in enumerate(secs) if (s["phi0"] <= phi < s["phi1"]) or (s["phi0"] <= phi + 360 < s["phi1"]))

    ki, kj = sec_of(phis[0]), sec_of(phis[1])
    k0, k1 = sorted((ki, kj))
    band = list(range(k0, k1 + 1))
    th_band = np.degrees(np.unwrap(np.radians([secs[k]["theta"] for k in band])))
    th_band -= 360 * np.floor((np.median(th_band) + 180) / 360)
    if th_band.min() < -90:
        th_band += 360
    th_of = dict(zip(band, th_band))
    transitional = set(band[1:-1])
    poly = [(k, s["phi0"], s["phi1"], s["theta"], th_of.get(k, np.nan), s["mode"], k in transitional, k in (ki, kj),
             s["cp_id"]) for k, s in enumerate(secs)]
    phi = np.linspace(-180, 180, 2000)
    k_at = np.array([sec_of(p if p < 180 else p - 360) for p in phi])
    theta = np.array([secs[k]["theta"] for k in k_at])
    lo, hi = min(phis) - 4, max(phis) + 4
    stair = [(phi[i], theta[i], u, int(k_at[i]), secs[k_at[i]]["mode"], k_at[i] in transitional,
              (90 - phi[i] + 180) % 360 - 180, 90 - phi[i], lo <= phi[i] <= hi)
             for i, u in enumerate(np.degrees(np.unwrap(np.radians(theta))))]
    steps = np.abs(np.diff(th_band))
    return {"poly": poly, "stair": stair,
            "meta": {"n_sectors": len(secs), "n_sectors_not_hit_by_inputs": sum(s["cp_id"] < 0 for s in secs),
                     "figure3_pair_phi_deg": phis, "figure3_pair_sectors": [ki, kj], "n_transitional": len(transitional),
                     "panel_c_window_deg": [lo, hi], "largest_step_deg": float(steps.max())}}


def main() -> None:
    import pandas as pd

    from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest

    jobs = [(s, w) for w in WIDTHS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as ex:
        results = sorted(ex.map(run_network, jobs), key=lambda r: (r["seed"], r["W"]))
    d = out_dir(FIGURE)
    pairs = [p for r in results for p in r["pairs"]]
    abl = pd.DataFrame([a for r in results for a in r["abl"]])
    support = [s for r in results for s in r["support"]]
    cps = [c for r in results for c in r["cps"]]
    prim = next(r["primary"] for r in results if (r["seed"], r["W"]) == PRIMARY)
    abl["P_unchanged"] = abl.P_after == abl.P_before
    abl["in_panel_f"] = abl.P_unchanged
    abl["in_panel_g"] = abl.unit_active & (abl.dW_over_floor > 0)
    abl["in_panel_h"] = True
    fgh_cols = ["W", "network_id", "layer", "unit", "unit_active", "P_before", "P_after", "P_unchanged",
                "worst_mode_shift_deg", "median_mode_shift_deg", "dW", "floor_p95", "dW_over_floor", "in_panel_f",
                "in_panel_g", "in_panel_h", "mse_vs_target", "mse_intact", "output_msd"]
    files = [
        write_csv(d / "fig10a_polytope_pairs.csv", ["network_id", "W", "poly_i", "poly_j", "sij", "adjacent", "hamming",
                                                    "involves_zero_jacobian"],
                  pairs),
        write_csv(d / "fig10bc_polytopes.csv", ["polytope_id", "phi_start", "phi_end", "theta_deg", "theta_deg_panel_c",
                                                "mode_id", "is_transitional", "is_figure5_endpoint", "cp_id"],
                  prim["poly"]),
        write_csv(d / "fig10bc_staircase.csv", ["phi_deg", "theta_deg", "theta_deg_unwrapped", "polytope_id", "mode_id",
                                                "is_transitional", "analytical_theta_deg", "analytical_theta_deg_unwrapped",
                                                "in_panel_c_window"],
                  prim["stair"]),
        write_csv(d / "fig10d_polytopes_per_mode.csv", ["W", "network_id", "mode_id", "n_polytopes"], support),
        write_csv(d / "fig10e_active_units.csv", ["W", "network_id", "polytope_id", "n_active_layer2", "mode_id"], cps),
    ]
    abl[fgh_cols].to_csv(d / "fig10fgh_ablations.csv", index=False)
    files.append(d / "fig10fgh_ablations.csv")

    adjacent = [p for p in pairs if p[5]]
    bins = {b: sum(s_bin(p[4]) == b for p in adjacent) for b in ("parallel", "intermediate", "orthogonal", "antiparallel",
                                                                  "dead")}
    sup = pd.DataFrame(support, columns=["W", "network_id", "mode_id", "n_polytopes"])
    cpdf = pd.DataFrame(cps, columns=["W", "network_id", "polytope_id", "n_active_layer2", "mode_id"])
    per_w = {}
    for w in WIDTHS:
        g = abl[abl.W == w]
        f = g[g.in_panel_f]
        per_w[w] = {"median_polytopes_per_mode": float(sup[sup.W == w].n_polytopes.median()),
                    "median_active_l2_per_polytope": float(cpdf[cpdf.W == w].n_active_layer2.median()),
                    "median_worst_mode_shift_deg": float(f.worst_mode_shift_deg.median()),
                    "median_per_mode_shift_deg": float(f.median_mode_shift_deg.median()),
                    "median_dW_over_floor": float(g[g.in_panel_g].dW_over_floor.median()),
                    "P_unchanged": f"{int(g.P_unchanged.sum())}/{len(g)}"}
    changed_p = abl[~abl.P_unchanged]
    unsampled = [r["info"]["ring_sectors_unsampled"] for r in results]
    meta = {"networks": {nid(r["seed"], r["W"]): r["info"] for r in results}, "adjacent_pairs": len(adjacent),
            "adjacent_bins": bins, "adjacent_single_unit": sum(p[6] == 1 for p in adjacent), "per_W": per_w,
            "P_changed": changed_p[["W", "seed", "layer", "unit", "P_before", "P_after"]].to_dict("records"),
            "error_factor_median": float((abl.mse_vs_target / abl.mse_intact).median()),
            "hungarian_vs_nearest_differ_total": sum(r["info"]["hungarian_vs_nearest_differ"] for r in results),
            "ring_sectors_unsampled_range": [min(unsampled), max(unsampled)], "primary": prim["meta"],
            "angular_sweep": {"n_angles": N_ANG, "step_deg": 360 / N_ANG}}
    files.append(write_json(d / "fig10_meta.json", meta))
    write_manifest(FIGURE, files, {"seeds": SEEDS, "widths": WIDTHS, "n_inputs": 10_000, "input_seed": 0,
                                   "n_angles": N_ANG, "eps": EPS, "dead_threshold": DEAD, "n_dW_inputs": N_DW,
                                   "floor": {"n_draws": 20, "n_inputs": N_DW, "base_seed": 60_000, "quantile": 0.95},
                                   "models": "$HYDRA_MODELS"})
    t10, t11, t12 = "Fig 10 text (line 287)", "Fig 11 text (line 293)", "Fig 12 text (lines 299-301)"
    claims = [
        claim("adjacent_pairs_single_unit_fraction", meta["adjacent_single_unit"] / len(adjacent), t10),
        claim("adjacent_pairs_parallel", bins["parallel"], t10),
        claim("adjacent_pairs_intermediate", bins["intermediate"], t10),
        claim("adjacent_pairs_orthogonal", bins["orthogonal"], t10),
        claim("median_polytopes_per_mode_W8", per_w[8]["median_polytopes_per_mode"], t11),
        claim("median_polytopes_per_mode_W24", per_w[24]["median_polytopes_per_mode"], t11),
        claim("median_active_l2_units_per_polytope_W8", per_w[8]["median_active_l2_per_polytope"], t11),
        claim("median_active_l2_units_per_polytope_W24", per_w[24]["median_active_l2_per_polytope"], t11),
        claim("P_unchanged_ablations", int(abl.P_unchanged.sum()), t12),
        claim("P_changed_all_first_layer_W8", bool(len(changed_p) == 3 and (changed_p.layer == 1).all()
                                                   and (changed_p.W == 8).all()), t12),
        claim("median_worst_mode_rotation_deg_W8", per_w[8]["median_worst_mode_shift_deg"], t12),
        claim("median_worst_mode_rotation_deg_W24", per_w[24]["median_worst_mode_shift_deg"], t12),
        claim("median_error_factor_vs_target", meta["error_factor_median"], t12),
        claim("median_dW_over_floor_W24", per_w[24]["median_dW_over_floor"], t12),
        claim("typical_mode_rotation_deg_W24", per_w[24]["median_per_mode_shift_deg"], t12),
        claim("median_dW_over_floor_min_across_widths", min(v["median_dW_over_floor"] for v in per_w.values()),
              t12 + ": 'The median dW … was >> 5 times the sampling floor across all widths' (placeholder; pub text revision, notes not distributed)"),
        claim("unsampled_sectors_per_network_max", max(unsampled), "Methods, Comparing polytopes: '0–8 sectors per network'"),
        claim("unsampled_sectors_per_network_min", min(unsampled), "Methods, Comparing polytopes: '0–8 sectors per network'"),
    ]
    write_claims(FIGURE, claims)
    print({k: v for k, v in meta.items() if k not in ("networks",)})


if __name__ == "__main__":
    main()
