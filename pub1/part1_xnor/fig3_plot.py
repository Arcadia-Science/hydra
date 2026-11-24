"""Fig 3 data producer (plot step): mockup panels (a-d) for the designer from the exported data only.

Reads: outputs/pub1/fig3/fig3*.csv (fig3_data.py); never recomputes data.
Writes: outputs/pub1/fig3/mockups/fig3.{svg,png} (not in the manifest)

Status: NEW (mockups only; panel letters lowercase; arcadia-pycolor if installed).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig3"


def grid_image(ax, df: pd.DataFrame, col: str, cmap: str = "tab20") -> None:
    """Polytope ids on the exported regular grid, as an image (ids cycle through the colormap)."""
    a, b = np.unique(df.a), np.unique(df.b)
    img = df.sort_values(["b", "a"])[col].to_numpy(float).reshape(len(b), len(a))
    ax.imshow(img % 20, origin="lower", extent=(a[0], a[-1], b[0], b[-1]), cmap=cmap, interpolation="nearest")


def main() -> None:
    style = plot_style()
    d = out_dir(FIGURE)
    pmap = pd.read_csv(d / "fig3a_polytope_map.csv")
    zoom = pd.read_csv(d / "fig3b_pair_zoom.csv")
    pair = pd.read_csv(d / "fig3bc_pair.csv", dtype={"pattern_layer1": str, "pattern_layer2": str})
    pc = pd.read_csv(d / "fig3d_pc_vs_eps.csv")
    stats = pd.read_csv(d / "fig3_same_quadrant_orthogonal_stats.csv")
    fig, axes = plt.subplots(1, 5, figsize=(25, 4.6), layout="constrained")
    grid_image(axes[0], pmap, "polytope")
    axes[0].set_xlabel("a")
    axes[0].set_ylabel("b")
    axes[0].set_title("polytopes (ReLU W = 16, seed 0)", fontsize=9)
    grid_image(axes[1], zoom, "polytope")
    for _, r in pair.iterrows():
        axes[1].scatter(r.a, r.b, s=30, color="k", zorder=3)
        axes[1].annotate("", (r.a + 0.01 * r.J_a, r.b + 0.01 * r.J_b), (r.a, r.b),
                         arrowprops={"arrowstyle": "->", "color": "C3"})
        axes[1].annotate("", (r.a + 0.01 * r.Jstar_a, r.b + 0.01 * r.Jstar_b), (r.a, r.b),
                         arrowprops={"arrowstyle": "->", "color": "0.4", "ls": "--"})
    axes[1].set_xlabel("a")
    axes[1].set_ylabel("b")
    axes[1].set_title("example pair: network J (red), J* (gray)", fontsize=9)
    axes[2].axis("off")
    rows = [[r.input, f"({r.a:.3f}, {r.b:.3f})", str(r.jacobian_class), r.pattern_layer1, r.pattern_layer2]
            for _, r in pair.iterrows()]
    table = axes[2].table(cellText=rows, colLabels=["input", "(a, b)", "class", "layer 1", "layer 2"],
                          colWidths=[0.1, 0.24, 0.1, 0.28, 0.28], loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 2.0)
    axes[2].set_title("activation patterns of the pair", fontsize=9)
    axes[3].semilogx(pc.eps, pc.pc, drawstyle="steps-post")
    axes[3].axvspan(1e-17, 1e-5, color="0.9", zorder=0)
    axes[3].set_xlabel("tolerance ε")
    axes[3].set_ylabel("Jacobian classes (Pc)")
    for sub, marker in (("relu", "o"), ("silu", "s")):
        s = stats[stats.substrate == sub]
        axes[4].scatter(s.width, s.frac_near_orth, s=10, marker=marker, alpha=0.6, label=sub)
    axes[4].set_xlabel("hidden width W")
    axes[4].set_ylabel("same-quadrant pairs with |S_ij| < 0.05")
    axes[4].legend(frameon=False, fontsize=7)
    for ax, letter in zip(axes, "abcd"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 3 mockup ({style})", fontsize=9)
    save_mockup(fig, FIGURE, "fig3")
    plt.close(fig)


if __name__ == "__main__":
    main()
