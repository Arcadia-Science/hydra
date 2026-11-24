"""Fig 4 data producer (plot step): mockup panels (a-e) for the designer from the exported data only.

Reads: outputs/pub1/fig4/fig4*.csv, fig4ab_fields.npz, fig4_meta.json (fig4_data.py); never recomputes data.
Writes: outputs/pub1/fig4/mockups/fig4.{svg,png} (not in the manifest)

Status: NEW (mockups only; panel letters lowercase; arcadia-pycolor if installed).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig4"
FIELD_WIDTHS = (4, 8, 24)
STEP = 7  # quiver every STEP-th grid point per axis


def main() -> None:
    style = plot_style()
    d = out_dir(FIGURE)
    fields = np.load(d / "fig4ab_fields.npz")
    pc = pd.read_csv(d / "fig4c_pc_vs_width.csv")
    dens = pd.read_csv(d / "fig4d_density.csv")
    modes = pd.read_csv(d / "fig4d_modes.csv")
    stab = pd.read_csv(d / "fig4e_field_stability.csv")
    w_star = json.loads((d / "fig4_meta.json").read_text())["fig4e"]["w_star"]
    fig = plt.figure(figsize=(22, 9), layout="constrained")
    sub = fig.add_gridspec(2, 6)
    grid = fields["grid"]
    n = int(round(np.sqrt(len(grid))))
    keep = (np.arange(n)[:, None] % STEP == 0) & (np.arange(n)[None, :] % STEP == 0)
    keep = keep.ravel()
    field_axes = []
    for row, act in enumerate(("relu", "silu")):
        for col, w in enumerate(FIELD_WIDTHS):
            ax = fig.add_subplot(sub[row, col])
            J = fields[f"{act}_w{w}_s0"]
            ax.quiver(grid[keep, 0], grid[keep, 1], J[keep, 0], J[keep, 1], angles="xy", width=0.004)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{act} W = {w}, seed 0", fontsize=9)
            field_axes.append(ax)
    ax_c = fig.add_subplot(sub[0, 3])
    ax_c.scatter(pc.width, pc.polytope_count, s=10, alpha=0.6)
    mean = pc.groupby("width").polytope_count.mean()
    ax_c.plot(mean.index, mean.to_numpy(), color="0.3", lw=1)
    ax_c.set_yscale("log")
    ax_c.set_xlabel("hidden width W (ReLU)")
    ax_c.set_ylabel("classical polytopes Pc")
    ax_d = fig.add_subplot(sub[0, 4:])
    for i, w in enumerate(sorted(dens[dens.activation == "relu"].width.unique())):
        s = dens[(dens.activation == "relu") & (dens.width == w) & (dens.seed == 0)]
        ax_d.plot(s.theta_deg, s.density + 2 * i, lw=1, label=f"W = {w}")
        m = modes[(modes.activation == "relu") & (modes.width == w) & (modes.seed == 0)]
        ax_d.vlines(m.angle_deg, 2 * i, 2 * i + 1.5, color="C3", lw=0.6)
    ax_d.set_xticks([-180, -90, 0, 90, 180])
    ax_d.set_xlabel("Jacobian direction (deg)")
    ax_d.set_ylabel("von Mises density (offset by width; seed 0)")
    ax_d.legend(frameon=False, fontsize=6, ncol=2)
    ax_e = fig.add_subplot(sub[1, 3:])
    for act, marker in (("relu", "o"), ("silu", "s")):
        s = stab[stab.activation == act]
        ax_e.scatter(s.width, s.grassmannian, s=8, marker=marker, alpha=0.4, label=f"{act} (w* = {w_star[act]})")
        med = s.groupby("width").grassmannian.median()
        ax_e.plot(med.index, med.to_numpy(), lw=1)
    ax_e.axhline(0.3, color="0.4", ls="--", lw=0.8)
    ax_e.set_xlabel("hidden width W")
    ax_e.set_ylabel("Grassmannian distance between seeds")
    ax_e.legend(frameon=False, fontsize=7)
    for ax, letter in zip((field_axes[0], field_axes[3], ax_c, ax_d, ax_e), "abcde"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 4 mockup ({style})", fontsize=9)
    save_mockup(fig, FIGURE, "fig4")
    plt.close(fig)


if __name__ == "__main__":
    main()
