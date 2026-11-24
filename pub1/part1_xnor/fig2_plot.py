"""Fig 2 data producer (plot step): mockup panels (d, f, g) for the designer from the exported data only.

Reads: outputs/pub1/fig2/fig2*.csv, fig2g_sij_matrix.npz (fig2_data.py); never recomputes data.
Writes: outputs/pub1/fig2/mockups/fig2.{svg,png} (not in the manifest)

Status: NEW (mockups only; panel letters lowercase; arcadia-pycolor if installed).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig2"


def main() -> None:
    style = plot_style()
    d = out_dir(FIGURE)
    field = pd.read_csv(d / "fig2d_jacobian_field.csv")
    ovt = pd.read_csv(d / "fig2f_output_vs_target.csv")
    lf = pd.read_csv(d / "fig2f_learned_function.csv")
    g = np.load(d / "fig2g_sij_matrix.npz")
    byq = pd.read_csv(d / "fig2_sij_by_quadrant.csv")
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.5), layout="constrained")
    (a_true, a_net, a_out, a_lf), (a_g_true, a_g_net, a_q, a_off) = axes
    for ax, (u, v), title in ((a_true, ("Jstar_a", "Jstar_b"), "analytical J* = [b, a]"),
                              (a_net, ("J_a", "J_b"), "network J (ReLU W = 16, seed 0)")):
        ax.quiver(field.a, field.b, field[u], field[v], angles="xy", width=0.003)
        ax.set_aspect("equal")
        ax.set_xlabel("a")
        ax.set_ylabel("b")
        ax.set_title(title, fontsize=9)
    a_out.scatter(ovt.ab, ovt.output, s=4, alpha=0.5)
    a_out.plot([-1, 1], [-1, 1], color="0.3", lw=0.8, ls="--")
    a_out.set_xlabel("a·b")
    a_out.set_ylabel("network output")
    a_out.set_title(f"held-out inputs (n = {len(ovt)})", fontsize=9)
    for act, marker in (("relu", "o"), ("silu", "s")):
        s = lf[lf.activation == act]
        a_lf.scatter(s.width, s.r2, s=10, marker=marker, alpha=0.6, label=act)
    a_lf.set_xscale("log", base=2)
    a_lf.set_xlabel("hidden width W")
    a_lf.set_ylabel("R² of output vs a·b")
    a_lf.legend(frameon=False, fontsize=7)
    for ax, key, title in ((a_g_true, "sij_analytical", "analytical S_ij"), (a_g_net, "sij_network", "network S_ij")):
        im = ax.imshow(g[key], cmap="RdBu", vmin=-1, vmax=1, interpolation="nearest")
        edges = np.flatnonzero(np.diff(g["quadrant"])) + 0.5
        for e in edges:
            ax.axhline(e, color="k", lw=0.5)
            ax.axvline(e, color="k", lw=0.5)
        ax.set_title(f"{title}, {len(g['quadrant'])} inputs sorted by quadrant", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=[a_g_true, a_g_net], shrink=0.8, label="S_ij")
    for (jac, rel), s in byq.groupby(["jacobian", "quadrant_relation"]):
        a_q.step(s.bin_lo, s.fraction, where="post", ls="-" if jac == "network" else ":", label=f"{jac}, {rel}")
    a_q.set_xlabel("S_ij")
    a_q.set_ylabel("fraction of pairs")
    a_q.legend(frameon=False, fontsize=7)
    a_off.axis("off")
    for ax, letter in zip((a_true, a_out, a_g_true), "dfg"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 2 mockup ({style})", fontsize=9)
    save_mockup(fig, FIGURE, "fig2")
    plt.close(fig)


if __name__ == "__main__":
    main()
