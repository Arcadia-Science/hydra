"""Fig 8 data producer (plot step): mockup panels (a, b) for the designer from the exported data only.

Canonical source(s) in the original research code:
  - scripts/tier2/part2_figure_invisible.py  — "What is invisible to hydra" panels

Reads: outputs/pub1/fig8/fig8*.csv; never recomputes data.
Writes: outputs/pub1/fig8/mockups/fig8.{svg,png} (not in the manifest)

Status: PORTED (mockups only).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig8"


def main() -> None:
    style = plot_style()
    d = out_dir(FIGURE)
    a = pd.read_csv(d / "fig8a_local_duplication.csv")
    dist = pd.read_csv(d / "fig8b_sij_distributions.csv")
    m = pd.read_csv(d / "fig8b_matched.csv")
    fig, (ax_a, ax_b1, ax_b2) = plt.subplots(1, 3, figsize=(15, 4.2))
    ct = pd.crosstab(a.along, a.carrier).reindex(columns=["A", "tie", "B"], fill_value=0)
    ax_a.imshow(ct.to_numpy(), cmap="Blues")
    for (i, j), v in pd.DataFrame(ct.to_numpy()).stack().items():
        ax_a.text(j, i, str(v), ha="center", va="center")
    ax_a.set_xticks(range(3), ["A carries", "tie", "B carries"])
    ax_a.set_yticks(range(len(ct)), [f"A follows {v}" for v in ct.index])
    for i, (net, g) in enumerate(dist.groupby("network", sort=False)):
        ax_b1.bar([k + (i - 0.5) * 0.4 for k in range(len(g))], g.fraction, 0.4, label=net)
    ax_b1.set_xticks(range(len(g)), ["−1", "−1/3", "1/3", "1"])
    ax_b1.set_ylabel("fraction of input pairs")
    ax_b1.legend(frameon=False, fontsize=7)
    ax_b2.hist(m.matched_sij, bins=60, range=(-1, 1))
    ax_b2.set_xlabel("matched-input S_ij")
    ax_b2.set_ylabel("inputs")
    for ax, letter in ((ax_a, "a"), (ax_b1, "b"), (ax_b2, "b")):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 8 mockup ({style})", fontsize=9)
    save_mockup(fig, FIGURE, "fig8")
    plt.close(fig)


if __name__ == "__main__":
    main()
