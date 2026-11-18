"""Figs 10-12 data producer (plot step): mockup panels for the designer from the exported data only.

Canonical source(s) in the original research code:
  - scripts/function_a/part3_summary_figures.py  — fig2 (Fig 10), fig3 (Fig 11), fig4 (Fig 12) panel layouts

Reads: outputs/pub1/fig10_11_12/fig10*.csv (export.py); never recomputes data.
Writes: outputs/pub1/fig10_11_12/mockups/fig10.{svg,png}, fig11.{svg,png}, fig12.{svg,png} (not in the manifest)

Status: PORTED (mockups only; panel letters lowercase; arcadia-pycolor if installed).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig10_11_12"
WIDTHS = (8, 16, 24)


def strip(ax, df: pd.DataFrame, col: str, ylabel: str) -> None:
    for i, w in enumerate(WIDTHS):
        v = df[df.W == w][col].to_numpy(float)
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=6, alpha=0.4)
        ax.errorbar(i, np.median(v), yerr=[[np.median(v) - v.min()], [v.max() - np.median(v)]], fmt="o", color="k",
                    capsize=4)
    ax.set_xticks(range(len(WIDTHS)), [f"W = {w}" for w in WIDTHS])
    ax.set_ylabel(ylabel)


def main() -> None:
    style = plot_style()
    d = out_dir(FIGURE)
    pairs = pd.read_csv(d / "fig10a_polytope_pairs.csv")
    poly = pd.read_csv(d / "fig10bc_polytopes.csv")
    stair = pd.read_csv(d / "fig10bc_staircase.csv")
    sup = pd.read_csv(d / "fig10d_polytopes_per_mode.csv")
    cps = pd.read_csv(d / "fig10e_active_units.csv")
    abl = pd.read_csv(d / "fig10fgh_ablations.csv")

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(16, 4.6))
    bins = np.linspace(-1, 1, 41)
    a.hist(pairs.sij.dropna(), bins=bins, density=True, alpha=0.5, label="all polytope pairs")
    a.hist(pairs[pairs.adjacent].sij.dropna(), bins=bins, density=True, alpha=0.7, label="adjacent pairs")
    a.set_xlabel("S_pq")
    a.set_ylabel("density")
    a.legend(frameon=False)
    for _, s in poly.iterrows():
        b.plot([s.phi_start, s.phi_end], [s.theta_deg, s.theta_deg], lw=3, color=f"C{int(s.mode_id)}")
    b.plot(stair.phi_deg, stair.analytical_theta_deg, "k--", lw=0.8, label="analytical [b, a]")
    b.set_xlabel("input angle (deg)")
    b.set_ylabel("Jacobian direction (deg)")
    b.legend(frameon=False)
    win = stair[stair.in_panel_c_window]
    band = poly[poly.theta_deg_panel_c.notna()]
    for _, s in band.iterrows():
        b_lo, b_hi = max(s.phi_start, win.phi_deg.min()), min(s.phi_end, win.phi_deg.max())
        c.plot([b_lo, b_hi], [s.theta_deg_panel_c] * 2, lw=4, color="C3" if s.is_transitional else f"C{int(s.mode_id)}")
    c.plot(win.phi_deg, win.analytical_theta_deg_unwrapped - 360 * np.round((win.analytical_theta_deg_unwrapped
                                                                              - band.theta_deg_panel_c.median()) / 360),
           "k--", lw=0.8)
    c.set_xlabel("input angle (deg)")
    c.set_ylabel("Jacobian direction (deg)")
    for ax, letter in zip((a, b, c), "abc"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 10 mockup ({style})", fontsize=9)
    save_mockup(fig, FIGURE, "fig10")
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    strip(a, sup, "n_polytopes", "polytopes per mode")
    strip(b, cps[cps.mode_id >= 0], "n_active_layer2", "active second-layer units per polytope")
    for ax, letter in zip((a, b), "ab"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 11 mockup ({style})", fontsize=9)
    save_mockup(fig, FIGURE, "fig11")
    plt.close(fig)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.4))
    f = abl[abl.in_panel_f]
    a.boxplot([f[f.W == w].worst_mode_shift_deg for w in WIDTHS], tick_labels=[f"W = {w}" for w in WIDTHS])
    a.set_ylabel("worst-case mode rotation (deg)")
    g = abl[abl.in_panel_g]
    b.boxplot([g[g.W == w].dW_over_floor for w in WIDTHS], tick_labels=[f"W = {w}" for w in WIDTHS])
    b.set_yscale("log")
    b.axhline(1, color="k", lw=0.8, ls=":")
    b.set_ylabel("dW / sampling floor")
    c.bar([f"W = {w}" for w in WIDTHS], [abl[abl.W == w].P_unchanged.mean() for w in WIDTHS])
    c.set_ylabel("fraction of ablations with P unchanged")
    for ax, letter in zip((a, b, c), "bcd"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 12 mockup ({style}; panel a is a schematic)", fontsize=9)
    save_mockup(fig, FIGURE, "fig12")
    plt.close(fig)


if __name__ == "__main__":
    main()
