"""Fig 4 data producer: the width sweep. Jacobian fields per network (a, b), classical polytope count Pc vs width (c),
von Mises density of Jacobian directions and functional polytopes P (d), cross-seed field stability and w* (e).

Canonical source(s) in the original research code:
  - scripts/plot_function_a_polytope_count_vs_width.py  — Fig 4c points (data/function_a_polytope_count_vs_width.csv,
    layout reproduced); Pc from scripts/function_a/pc_vs_width_reg.py on the released checkpoints plus the
    regularization-sweep baseline W = 32 (released in models/ with the others)
  - scripts/function_a/landscape_across_seeds_relu_export.py  — Fig 4d networks (ReLU W 8, 16, 24 x seeds 0-4);
    regenerated with the Methods procedure (hydra_jacobian.modes) on the shared inputs (decision 2026-11-04; the display path
    is not ported)
  - notebooks/field_stability_calibration.ipynb  — Fig 4e; recomputed on the shared inputs with the joint w*
    (hydra_jacobian.capacity; decision 2026-11-04)
  - Jacobian fields (a, b) and the density curves (d): NEW producers (no saved original)

Reads: $HYDRA_MODELS via pub1.part1_xnor.train (ReLU W in {2, 4, 6, 8, 10, 12, 16, 24, 32, 48}, SiLU W in {2, ..., 24},
  seeds 0-4); inputs hydra_jacobian.jacobian.uniform_inputs() (10,000, torch seed 0).
Writes: fig4ab_fields.npz, fig4c_pc_vs_width.csv, fig4_networks.csv, fig4d_density.csv, fig4d_modes.csv,
  fig4e_field_stability.csv, fig4_meta.json, manifest.json, claims.json

Status: PORTED. Pc: Jacobian classes at eps 1e-12. P: Methods procedure, dead threshold 1e-6. w*: joint criterion
(median raw-Jacobian Grassmannian, k = 2, <= 0.3 AND mean direction cosine >= 0.95, at that width and every larger
width), W in {2, ..., 24}.
"""

from __future__ import annotations

import numpy as np

from hydra_jacobian.capacity import field_stability, minimum_capacity
from hydra_jacobian.jacobian import model_jacobians, uniform_inputs
from hydra_jacobian.modes import circle_grid, functional_polytopes, vmf_density
from hydra_jacobian.polytopes import PC_EPS, pc
from hydra_jacobian.similarity import unit_jacobians
from pub1._common import claim, out_dir, write_claims, write_csv, write_json, write_manifest
from pub1.part1_xnor.train import load, model_path

FIGURE = "fig4"
SEEDS = (0, 1, 2, 3, 4)
WIDTHS = {"relu": (2, 4, 6, 8, 10, 12, 16, 24, 32, 48), "silu": (2, 4, 6, 8, 10, 12, 16, 24)}
FIG4C_WIDTHS = (2, 4, 8, 16, 24, 32, 48)  # the original Fig 4c points
FIG4D_WIDTHS = (8, 16, 24)
FIG4E_WIDTHS = (2, 4, 6, 8, 10, 12, 16, 24)
DEAD = 1e-6
AXIS_TOL_DEG = 1.5
GRID_N = 100


def main() -> None:
    d = out_dir(FIGURE)
    X = uniform_inputs()
    g = -1.0 + (np.arange(GRID_N) + 0.5) * 2.0 / GRID_N
    ga, gb = np.meshgrid(g, g)
    grid = np.stack([ga.ravel(), gb.ravel()], axis=1)
    circle = circle_grid()
    theta = np.degrees(np.arctan2(circle[:, 1], circle[:, 0]))

    fields: dict[str, dict[int, dict[int, np.ndarray]]] = {"relu": {}, "silu": {}}
    arrays = {"grid": grid}
    net_rows, dens_rows, mode_rows, nets = [], [], [], {}
    for act, widths in WIDTHS.items():
        for w in widths:
            for s in SEEDS:
                net = load(act, w, s)
                J = model_jacobians(net, X)
                if w in FIG4E_WIDTHS:
                    fields[act].setdefault(w, {})[s] = J
                arrays[f"{act}_w{w}_s{s}"] = model_jacobians(net, grid)[:, 0, :]
                U, live = unit_jacobians(J, DEAD)
                m = functional_polytopes(U)
                pc_count = pc(J, PC_EPS)
                n_distinct = len(np.unique(J.reshape(len(J), -1), axis=0))
                ang = (m.angles_deg + 360.0) % 360.0
                dev = np.abs(((ang + 45.0) % 90.0) - 45.0)
                axes = sorted((np.round(ang / 90.0) % 4).astype(int).tolist())
                nets[(act, w, s)] = {"pc": pc_count, "P": m.P, "n_distinct": n_distinct, "axes": axes,
                                     "max_axis_dev": float(dev.max())}
                net_rows.append([act, w, s, model_path(act, w, s).name, int(live.sum()), pc_count if act == "relu" else "",
                                 n_distinct, m.P, m.n_surviving, m.bandwidth, m.kappa,
                                 pc_count / m.P if act == "relu" else "", w in FIG4C_WIDTHS and act == "relu",
                                 w in FIG4D_WIDTHS and act == "relu", w in FIG4E_WIDTHS])
                dens = vmf_density(circle, U, np.full(len(U), 1.0 / len(U)), m.kappa)
                dens_rows += [[act, w, s, theta[k], dens[k]] for k in range(len(circle))]
                mode_rows += [[act, w, s, k, m.angles_deg[k], m.centers[k, 0], m.centers[k, 1], m.masses[k],
                               float(np.mean(m.labels == k)), dev[k]] for k in range(m.P)]
            print(f"{act} W {w}: Pc {[nets[(act, w, s)]['pc'] for s in SEEDS]}  P {[nets[(act, w, s)]['P'] for s in SEEDS]}",
                  flush=True)

    grass, cos, wstar, plateau = {}, {}, {}, {}
    stab_rows = []
    for act in WIDTHS:
        grass[act], cos[act] = field_stability(fields[act])
        wstar[act] = minimum_capacity(grass[act], cos[act])
        pairs = [(a, b) for a in SEEDS for b in SEEDS if a < b]
        for w in FIG4E_WIDTHS:
            stab_rows += [[act, w, a, b, grass[act][w][k], cos[act][w][k]] for k, (a, b) in enumerate(pairs)]
        plateau[act] = {w: float(np.median(grass[act][w])) for w in FIG4E_WIDTHS if wstar[act] is not None and w >= wstar[act]}

    npz = d / "fig4ab_fields.npz"
    np.savez_compressed(npz, **arrays)
    pc_mean = {w: float(np.mean([nets[("relu", w, s)]["pc"] for s in SEEDS])) for w in WIDTHS["relu"]}
    mono_fig = all(pc_mean[a] < pc_mean[b] for a, b in zip(FIG4C_WIDTHS, FIG4C_WIDTHS[1:]))
    mono_all = all(pc_mean[a] < pc_mean[b] for a, b in zip(WIDTHS["relu"], WIDTHS["relu"][1:]))
    fig4d = [("relu", w, s) for w in FIG4D_WIDTHS for s in SEEDS]
    p_relu = {f"W{w}": [nets[("relu", w, s)]["P"] for s in SEEDS] for w in WIDTHS["relu"]}
    p_silu = {f"W{w}": [nets[("silu", w, s)]["P"] for s in SEEDS] for w in WIDTHS["silu"]}
    meta = {"width_ranges": {act: [min(ws), max(ws)] for act, ws in WIDTHS.items()},
            "widths": {act: list(ws) for act, ws in WIDTHS.items()},
            "fig4c": {"widths": list(FIG4C_WIDTHS), "pc_mean_by_width": pc_mean, "monotonic_fig4c_widths": mono_fig,
                      "monotonic_all_widths": mono_all,
                      "silu_all_jacobians_distinct": all(nets[("silu", w, s)]["n_distinct"] == len(X)
                                                         for w in WIDTHS["silu"] for s in SEEDS)},
            "fig4d": {"networks": [f"relu_w{w}_s{s}" for _, w, s in fig4d],
                      "P": {f"relu_w{w}_s{s}": nets[("relu", w, s)]["P"] for _, w, s in fig4d},
                      "max_axis_deviation_deg": max(nets[k]["max_axis_dev"] for k in fig4d),
                      "all_four_axes": all(nets[k]["axes"] == [0, 1, 2, 3] for k in fig4d),
                      "P_relu_by_width": p_relu, "P_silu_by_width": p_silu},
            "fig4e": {"widths": list(FIG4E_WIDTHS), "w_star": wstar, "plateau_median_grassmannian": plateau,
                      "median_grassmannian": {act: {w: float(np.median(grass[act][w])) for w in FIG4E_WIDTHS} for act in WIDTHS},
                      "mean_cosine": {act: {w: float(np.mean(cos[act][w])) for w in FIG4E_WIDTHS} for act in WIDTHS}}}
    files = [
        npz,
        write_csv(d / "fig4c_pc_vs_width.csv", ["width", "seed", "polytope_count"],
                  [[w, s, nets[("relu", w, s)]["pc"]] for w in FIG4C_WIDTHS for s in SEEDS]),
        write_csv(d / "fig4_networks.csv", ["activation", "width", "seed", "checkpoint", "n_live", "pc", "n_distinct_jacobians",
                                            "P", "n_surviving_peaks", "bandwidth", "kappa", "R", "in_fig4c", "in_fig4d",
                                            "in_fig4e"], net_rows),
        write_csv(d / "fig4d_density.csv", ["activation", "width", "seed", "theta_deg", "density"], dens_rows),
        write_csv(d / "fig4d_modes.csv", ["activation", "width", "seed", "mode", "angle_deg", "center_x", "center_y",
                                          "mass_first_assignment", "fraction_assigned", "deviation_from_axis_deg"], mode_rows),
        write_csv(d / "fig4e_field_stability.csv", ["activation", "width", "seed_a", "seed_b", "grassmannian",
                                                    "mean_direction_cosine"], stab_rows),
        write_json(d / "fig4_meta.json", meta),
    ]
    write_manifest(FIGURE, files, {"widths": meta["widths"], "seeds": SEEDS, "fig4c_widths": FIG4C_WIDTHS,
                                   "fig4d_widths": FIG4D_WIDTHS, "fig4e_widths": FIG4E_WIDTHS,
                                   "inputs": "uniform_inputs(): 10,000, torch seed 0", "dtype": "float64", "pc_eps": PC_EPS,
                                   "dead_threshold": DEAD, "w_star": "joint: median Grassmannian (k = 2) <= 0.3 and mean "
                                   "cosine >= 0.95 at that width and every larger width",
                                   "field_grid": f"{GRID_N} x {GRID_N} cell centres on [-1, 1]^2",
                                   "models": "$HYDRA_MODELS; ReLU W = 32 from pub1/part1_xnor/train.py"})
    f4 = meta["fig4c"]
    lc, ld, le = "Text line 122 (Figure 4c)", "Text line 130 (Figure 4d)", "Text line 124 (Figure 4e)"
    rp, sp = plateau["relu"].values(), plateau["silu"].values()
    write_claims(FIGURE, [
        claim("ab_width_range_relu", "{}-{}".format(*meta["width_ranges"]["relu"]),
              "Text line 120: 'We swept the hidden layer width from 4 to 24 neurons' (pub text revision, notes not distributed)"),
        claim("ab_width_range_silu", "{}-{}".format(*meta["width_ranges"]["silu"]),
              "Text line 120 and SiLU paragraph: '[2 or 4] to 24' (pub text revision, notes not distributed)"),
        claim("ab_seeds_per_width", len(SEEDS), "Text line 120: 'training five seeds at each width'"),
        claim("c_pc_increases_monotonically", f4["monotonic_fig4c_widths"], lc + ": 'increased monotonically'"),
        claim("c_pc_increases_monotonically_all_widths", f4["monotonic_all_widths"], lc),
        claim("c_silu_all_jacobians_distinct", f4["silu_all_jacobians_distinct"],
              "Methods 'Classical polytopes (Pc)': 'no two sampled inputs shared a Jacobian'"),
        claim("d_relu_P_all_4", all(v == 4 for v in meta["fig4d"]["P"].values()),
              ld + ": 'the ReLU network has four functional polytopes … stable across seeds and widths'"),
        claim("d_modes_along_axes", meta["fig4d"]["all_four_axes"], ld + ": 'they point along the axes (0°, 90°, 180°, 270°)'"),
        claim("d_max_mode_deviation_from_axis_deg", meta["fig4d"]["max_axis_deviation_deg"], ld + " (tolerance 1.5°)"),
        claim("d_relu_P_4_at_every_width_from_8", all(v == 4 for k, ps in p_relu.items() if int(k[1:]) >= 8 for v in ps),
              "Text line 122: 'the number of dominant Jacobian directions stays the same as width increases'"),
        claim("e_w_star_relu", wstar["relu"], le + ": 'stop changing at around eight neurons per layer'"),
        claim("e_w_star_silu", wstar["silu"], "Pub text revision, notes not distributed (SiLU w* = 4)"),
        claim("e_relu_plateau_min", min(rp), le + ": 'plateauing … at a small nonzero value for ReLU'"),
        claim("e_relu_plateau_max", max(rp), le),
        claim("e_silu_plateau_max", max(sp), le + ": 'plateauing near zero for SiLU'"),
    ])
    print({k: v for k, v in meta.items() if k not in ("fig4e",)}, meta["fig4e"]["w_star"], plateau)


if __name__ == "__main__":
    main()
