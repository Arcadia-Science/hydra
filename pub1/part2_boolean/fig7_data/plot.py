"""Fig 7 data producer (plot step): mockup panels (a-e) for the designer from the exported data only.

Canonical source(s) in the original research code:
  - scripts/tier2/part2_figures_matched_input.py, part2_figure_reference_free_v2.py  — matched-input panels

Reads: outputs/pub1/fig7/fig7*.csv; never recomputes data.
Writes: outputs/pub1/fig7/mockups/fig7.{svg,png} (not in the manifest)

Status: PORTED (mockups only).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig7"


def main() -> None:
    style = plot_style()
    d = out_dir(FIGURE)
    ab = pd.read_csv(d / "fig7ab_matched_sij.csv")
    c = pd.read_csv(d / "fig7c_jacobian_map.csv")
    cd = pd.read_csv(d / "fig7d_confusion.csv")
    e = pd.read_csv(d / "fig7e_redundancy.csv")
    fig, axes = plt.subplots(1, 5, figsize=(24, 4.4))
    for ax, panel in zip(axes[:2], ("7a", "7b")):
        ax.hist(ab[ab.panel == panel].sij.dropna(), bins=60, range=(-1, 1))
        ax.set_xlabel("matched-input S_ij")
        ax.set_ylabel("inputs")
    axes[0].set_title("AND_mean N2_duplicate vs N2_distinct", fontsize=9)
    axes[1].set_title("XOR_mean N2_duplicate vs N2_duplicate_alt", fontsize=9)
    for n, color in ((1, "0.6"), (2, "C2")):
        g = c[c.n_nonzero == n]
        axes[2].scatter(g.x0 - g.x2, g.x1 - g.x3, s=4, color=color, label=f"{n} nonzero entr{'y' if n == 1 else 'ies'} "
                        f"({len(g)})")
    axes[2].set_xlabel("x0 − x2")
    axes[2].set_ylabel("x1 − x3")
    axes[2].legend(frameon=False, fontsize=7)
    ct = pd.crosstab(cd.n_nonzero, cd.output_differs)
    axes[3].imshow(ct.to_numpy(), cmap="Greys")
    for (i, j), v in pd.DataFrame(ct.to_numpy()).stack().items():
        axes[3].text(j, i, str(v), ha="center", va="center", color="C3")
    axes[3].set_xticks(range(ct.shape[1]), [f"output differs = {v}" for v in ct.columns])
    axes[3].set_yticks(range(ct.shape[0]), [f"{v} nonzero" for v in ct.index])
    for status, color in (("B_essential", "C1"), ("B_redundant", "C0"), ("tie", "C2")):
        g = e[e.status == status]
        axes[4].scatter(g.A - g.B, g.sij, s=4, color=color, label=f"{status} ({len(g)})")
    axes[4].set_xlabel("A − B")
    axes[4].set_ylabel("matched-input S_ij (intact vs B ablated)")
    axes[4].legend(frameon=False, fontsize=7)
    for ax, letter in zip(axes, "abcde"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 7 mockup ({style})", fontsize=9)
    save_mockup(fig, FIGURE, "fig7")
    plt.close(fig)


if __name__ == "__main__":
    main()
