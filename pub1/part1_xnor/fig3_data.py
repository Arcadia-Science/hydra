"""Fig 3 data producer: a same-quadrant input pair routed through near-orthogonal pathways (a, b), their activation
patterns (c), and the Jacobian-class vs activation-pattern partition with its tolerance sweep (d).

Canonical source(s) in the original research code:
  - scripts/function_a/same_quadrant_orthogonal.py  — same-quadrant |S_ij| < 0.05 pairs, the example pair (closest
    pair in input space), stats over seeds 0-4 x widths {4, 8, 12, 16, 24} (same_quadrant_orthogonal_stats.csv,
    layout reproduced)
  - scripts/validate_jacobian_pc.py  — Jacobian classes vs activation patterns, Pc over a tolerance sweep (W16 seed 0)

Reads: $HYDRA_MODELS via pub1.part1_xnor.train (ReLU and SiLU, seeds 0-4, W in {4, 8, 12, 16, 24}); inputs
  hydra_jacobian.jacobian.uniform_inputs() (10,000, torch seed 0).
Writes: fig3a_polytope_map.csv, fig3b_pair_zoom.csv, fig3bc_pair.csv, fig3d_pc_vs_eps.csv,
  fig3_same_quadrant_orthogonal_stats.csv, fig3_meta.json, manifest.json, claims.json

Status: PORTED. Methods "Orthogonal pathways within a quadrant": |a|, |b| >= 0.02, dead ||J|| < 1e-6, |S_ij| < 0.05;
the example pair is the closest near-orthogonal pair in input space (Methods [FILL] -> edit #26).
"""

from __future__ import annotations

import copy

import numpy as np
import torch

from hydra_jacobian.jacobian import model_jacobians, uniform_inputs
from hydra_jacobian.polytopes import (
    PC_EPS,
    activation_patterns,
    jacobian_classes,
    pattern_classes,
    pc_curve,
    same_partition,
)
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest
from pub1.part1_xnor.train import load

FIGURE = "fig3"
PRIMARY = (0, 16)  # (seed, width)
SEEDS, WIDTHS = (0, 1, 2, 3, 4), (4, 8, 12, 16, 24)
AXIS_EXCL, S_TOL, DEAD = 0.02, 0.05, 1e-6
EPS_SWEEP = np.logspace(-17, 1, 181)
HELD_RANGE = (1e-17, 1e-5)
MAP_RES, ZOOM_RES = 200, 150
QNAMES = ["Q3", "Q4", "Q2", "Q1"]  # code [a > 0] + 2 [b > 0], as the original


def quadrant(X: np.ndarray) -> np.ndarray:
    return (X[:, 0] > 0).astype(int) + 2 * (X[:, 1] > 0).astype(int)


def unit(J: np.ndarray) -> np.ndarray:
    return J / np.linalg.norm(J, axis=1, keepdims=True)


def near_orthogonal(J: np.ndarray, X: np.ndarray, keep: np.ndarray, lab: np.ndarray | None) -> tuple[dict, dict | None]:
    """Same-quadrant pairs among kept, live inputs; with lab (ReLU), the per-pair statistics and the closest pair."""
    live = keep & (np.linalg.norm(J, axis=1) >= DEAD)
    q, side = quadrant(X), np.sign(np.abs(X[:, 0]) - np.abs(X[:, 1]))
    t_unit = unit(X[:, ::-1])
    n_pairs = n_near = 0
    opp, diff, tcos = [], [], []
    best = (np.inf, -1, -1)
    for c in range(4):
        idx = np.flatnonzero(live & (q == c))
        iu, ju = np.triu_indices(len(idx), 1)
        U = unit(J[idx])
        cs = np.einsum("ij,ij->i", U[iu], U[ju])
        m = np.abs(cs) < S_TOL
        n_pairs += len(cs)
        n_near += int(m.sum())
        if lab is None or not m.any():
            continue
        i, j = idx[iu[m]], idx[ju[m]]
        opp.append(side[i] != side[j])
        diff.append(lab[i] != lab[j])
        tcos.append(np.einsum("ij,ij->i", t_unit[i], t_unit[j]))
        dist = np.linalg.norm(X[i] - X[j], axis=1)
        k = int(np.argmin(dist))
        if dist[k] < best[0]:
            best = (float(dist[k]), int(i[k]), int(j[k]))
    row = {"n_live": int(live.sum()), "n_same_quadrant_pairs": n_pairs, "n_near_orth": n_near,
           "frac_near_orth": n_near / n_pairs}
    if lab is None:
        return row, None
    o, dc, t = np.concatenate(opp), np.concatenate(diff), np.concatenate(tcos)
    row.update({"seam_frac": float(o.mean()), "diff_class_frac": float(dc.mean()), "true_cos_median": float(np.median(t)),
                "true_cos_p5": float(np.percentile(t, 5)), "true_cos_p95": float(np.percentile(t, 95))})
    return row, {"dist": best[0], "i": best[1], "j": best[2]}


def grid(lo: np.ndarray, hi: np.ndarray, res: int) -> np.ndarray:
    ga, gb = np.meshgrid(np.linspace(lo[0], hi[0], res), np.linspace(lo[1], hi[1], res))
    return np.stack([ga.ravel(), gb.ravel()], axis=1)


def main() -> None:
    d = out_dir(FIGURE)
    X = uniform_inputs()
    keep = (np.abs(X) >= AXIS_EXCL).all(axis=1)
    true_row, _ = near_orthogonal(X[:, ::-1].copy(), X, keep, None)
    stats, primary = [], {}
    for s in SEEDS:
        for w in WIDTHS:
            relu, silu = load("relu", w, s), load("silu", w, s)
            Jr, Js = model_jacobians(relu, X)[:, 0, :], model_jacobians(silu, X)[:, 0, :]
            lab = jacobian_classes(Jr, PC_EPS)
            r_row, ex = near_orthogonal(Jr, X, keep, lab)
            s_row, _ = near_orthogonal(Js, X, keep, None)
            for sub, row in (("relu", r_row), ("silu", s_row), ("true", true_row)):
                stats.append({"substrate": sub, "seed": s, "width": w, **row})
            if (s, w) == PRIMARY:
                primary = {"model": relu, "J": Jr, "lab": lab, "ex": ex}
            print(f"seed {s} W {w}: relu {r_row['frac_near_orth']:.4f}  silu {s_row['frac_near_orth']:.2e}", flush=True)

    seed, width = PRIMARY
    net, J, lab, ex = primary["model"], primary["J"], primary["lab"], primary["ex"]
    W = net.weights()
    pat = activation_patterns(W, X)
    plab = pattern_classes(pat)
    curve = pc_curve(J, EPS_SWEEP)
    held = (EPS_SWEEP >= HELD_RANGE[0] * (1 - 1e-9)) & (EPS_SWEEP <= HELD_RANGE[1] * (1 + 1e-9))
    pc_eps = int(lab.max() + 1)

    i, j = ex["i"], ex["j"]
    xi, xj = X[i], X[j]
    ui, uj = unit(J[[i, j]])
    ti, tj = unit(X[[i, j], ::-1])
    phi = np.degrees(np.arctan2(np.abs(X[[i, j], 0]), np.abs(X[[i, j], 1])) - np.pi / 4)
    sep_deg = float(np.degrees(np.arccos(np.clip(ti @ tj, -1.0, 1.0))))
    with torch.no_grad():
        f = copy.deepcopy(net).double()(torch.as_tensor(X[[i, j]])).reshape(-1).numpy()
    switched = np.flatnonzero(pat[i] != pat[j])
    pair = {"i": i, "j": j, "x_i": xi, "x_j": xj, "quadrant": QNAMES[quadrant(X[[i]])[0]], "input_distance": ex["dist"],
            "sij_network": float(np.clip(ui @ uj, -1, 1)), "sij_analytical": float(np.clip(ti @ tj, -1, 1)),
            "analytical_angle_deg": sep_deg, "angle_from_diagonal_deg": phi, "opposite_diagonal_sides":
            bool(np.sign(phi[0]) != np.sign(phi[1])), "class_i": int(lab[i]), "class_j": int(lab[j]),
            "J_i": J[i], "J_j": J[j], "output_i": f[0], "output_j": f[1],
            "pattern_i": "".join("1" if b else "0" for b in pat[i]), "pattern_j": "".join("1" if b else "0" for b in pat[j]),
            "switched_units": [f"L{1 + u // width}.{u % width}" for u in switched]}

    # a: polytope map and Jacobians on a grid; b: zoom around the pair
    pts_map = grid(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), MAP_RES)
    JG = model_jacobians(net, pts_map)[:, 0, :]
    mid, h = (xi + xj) / 2, max(4.0 * ex["dist"], 0.06)
    pts_zoom = grid(mid - h, mid + h, ZOOM_RES)
    JZ = model_jacobians(net, pts_zoom)[:, 0, :]
    pz = activation_patterns(W, pts_zoom)
    tag = np.where((pz == pat[i]).all(1), "i", np.where((pz == pat[j]).all(1), "j", ""))

    files = [
        write_csv(d / "fig3a_polytope_map.csv", ["a", "b", "J_a", "J_b", "polytope"],
                  [[*pts_map[k], *JG[k], int(c)] for k, c in enumerate(pattern_classes(activation_patterns(W, pts_map)))]),
        write_csv(d / "fig3b_pair_zoom.csv", ["a", "b", "J_a", "J_b", "polytope", "pair_polytope"],
                  [[*pts_zoom[k], *JZ[k], int(c), tag[k]] for k, c in enumerate(pattern_classes(pz))]),
        write_csv(d / "fig3bc_pair.csv", ["input", "input_idx", "a", "b", "J_a", "J_b", "Jstar_a", "Jstar_b", "output",
                                          "ab", "angle_from_diagonal_deg", "jacobian_class", "pattern_layer1",
                                          "pattern_layer2"],
                  [[n, k, X[k, 0], X[k, 1], J[k, 0], J[k, 1], X[k, 1], X[k, 0], f[m], X[k, 0] * X[k, 1], phi[m],
                    int(lab[k]), pair[f"pattern_{n}"][:width], pair[f"pattern_{n}"][width:]]
                   for m, (n, k) in enumerate((("i", i), ("j", j)))]),
        write_csv(d / "fig3d_pc_vs_eps.csv", ["eps", "pc"], [[e, int(c)] for e, c in zip(EPS_SWEEP, curve)]),
        write_csv(d / "fig3_same_quadrant_orthogonal_stats.csv",
                  ["substrate", "seed", "width", "n_live", "n_same_quadrant_pairs", "n_near_orth", "frac_near_orth",
                   "seam_frac", "diff_class_frac", "true_cos_median", "true_cos_p5", "true_cos_p95"],
                  [[r.get(k, np.nan) for k in ("substrate", "seed", "width", "n_live", "n_same_quadrant_pairs",
                                               "n_near_orth", "frac_near_orth", "seam_frac", "diff_class_frac",
                                               "true_cos_median", "true_cos_p5", "true_cos_p95")] for r in stats]),
    ]
    prim = next(r for r in stats if r["substrate"] == "relu" and (r["seed"], r["width"]) == PRIMARY)
    meta = {"network": {"activation": "relu", "width": width, "seed": seed}, "pair": pair,
            "partition": {"pc_jacobian_eps_1e-12": pc_eps, "pc_activation_patterns": int(plab.max() + 1),
                          "same_partition": same_partition(lab, plab),
                          "n_inputs_assigned_differently": 0 if same_partition(lab, plab) else None,
                          "pc_constant_over_1e-17_to_1e-5": bool((curve[held] == pc_eps).all()),
                          "eps_plateau": [float(EPS_SWEEP[curve == pc_eps].min()), float(EPS_SWEEP[curve == pc_eps].max())]},
            "primary_stats": prim}
    files.append(write_json(d / "fig3_meta.json", meta))
    write_manifest(FIGURE, files, {"primary": {"activation": "relu", "width": width, "seed": seed},
                                   "stats_networks": {"seeds": SEEDS, "widths": WIDTHS, "activations": ["relu", "silu"]},
                                   "inputs": "uniform_inputs(): 10,000, torch seed 0", "dtype": "float64",
                                   "axis_exclusion": AXIS_EXCL, "near_orthogonal_tol": S_TOL, "dead_threshold": DEAD,
                                   "pc_eps": PC_EPS, "eps_sweep": "logspace(-17, 1, 181)",
                                   "example_pair": "closest near-orthogonal same-quadrant pair in input space",
                                   "map_grid": f"{MAP_RES} x {MAP_RES} on [-1, 1]^2",
                                   "zoom_grid": f"{ZOOM_RES} x {ZOOM_RES}, half-width max(4 * distance, 0.06)",
                                   "models": "$HYDRA_MODELS"})
    lb, lp = "Text line 104 (Figure 3b)", "Text line 102 (Figure 3c, d)"
    write_claims(FIGURE, [
        claim("b_pair_angle_apart_deg", sep_deg, lb + ": 'two inputs sit 12° apart'"),
        claim("b_pair_same_quadrant", bool(quadrant(X[[i]])[0] == quadrant(X[[j]])[0]), lb + ": 'in the same quadrant'"),
        claim("b_pair_opposite_diagonal_sides", pair["opposite_diagonal_sides"], lb + ": 'on opposite sides of the diagonal'"),
        claim("b_analytical_sij", pair["sij_analytical"], lb + ": 'nearly parallel (Sij = 0.975)'"),
        claim("b_network_sij", pair["sij_network"], lb + ": 'almost orthogonal Jacobians (Sij = −0.036)'"),
        claim("b_different_polytopes", pair["class_i"] != pair["class_j"], "Text line 104: 'in different polytopes'"),
        claim("c_n_units_switch", len(switched), "Text line 104: 'several hidden units switching state'"),
        claim("d_pathways_W16_seed0", pc_eps, lp + ": 'the same 57 pathways across 10,000 inputs'"),
        claim("d_pattern_pathways_W16_seed0", int(plab.max() + 1), lp + ": 'both methods identified the same 57'"),
        claim("d_same_partition", meta["partition"]["same_partition"], lp + ": 'no input assigned differently'"),
        claim("d_count_held_1e-17_to_1e-5", meta["partition"]["pc_constant_over_1e-17_to_1e-5"],
              lp + ": 'this count held for any tolerance between 10⁻¹⁷ and 10⁻⁵'"),
    ])
    print({k: v for k, v in meta.items() if k != "pair"}, {k: pair[k] for k in ("i", "j", "sij_network", "sij_analytical",
                                                                                  "analytical_angle_deg", "switched_units")})


if __name__ == "__main__":
    main()
