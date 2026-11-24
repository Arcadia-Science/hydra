"""Fig 6 data producer (plot step): mockup panels (b-d) for the designer from the exported data only.

Canonical source(s) in the original research code:
  - scripts/tier2/stage_h_sij_ablation_figure.py  — S_ij fingerprint panels

Reads: outputs/pub1/fig6/fig6_sij_fingerprints.csv, fig6_meta.json; never recomputes data.
Writes: outputs/pub1/fig6/mockups/fig6.{svg,png} (not in the manifest)

Status: PORTED (mockups only).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig6"
LABELS = ["0", "1/2", "1/sqrt2", "1"]


def bars(ax, df, conditions, hatches, title):
    x = np.arange(len(LABELS))
    w = 0.8 / len(conditions)
    for i, (cond, hatch) in enumerate(zip(conditions, hatches)):
        g = df[df.condition == cond].set_index("sij_value_label").loc[LABELS]
        ax.bar(x + (i - (len(conditions) - 1) / 2) * w, g.fraction, w, hatch=hatch, label=cond.replace("_", " "),
               color=f"C{0 if 'duplicate' in cond else 1}", alpha=0.85, edgecolor="k")
    ax.set_xticks(x, ["0", "1/2", "1/√2", "1"])
    ax.set_xlabel("S_ij")
    ax.set_ylabel("fraction of input pairs")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=7)


def main() -> None:
    style = plot_style()
    d = out_dir(FIGURE)
    df = pd.read_csv(d / "fig6_sij_fingerprints.csv")
    meta = json.loads((d / "fig6_meta.json").read_text())
    fig, (b, c, dd) = plt.subplots(1, 3, figsize=(15, 4.2))
    bars(b, df, ["N2_distinct_intact"], [""], "N2_distinct intact")
    bars(c, df, ["N2_duplicate_intact", "N2_duplicate_B_ablated"], ["", "//"],
         f"N2_duplicate: dW = {meta['dW']['N2_duplicate_intact_to_ablated']:g}")
    bars(dd, df, ["N2_duplicate_intact", "N2_distinct_intact", "N2_distinct_B_ablated"], ["", "", "//"],
         f"N2_distinct intact → ablated: dW = {meta['dW']['N2_distinct_intact_to_ablated']:.3f} "
         f"(floor {meta['floor']['N2_distinct']['floor']:.4f})")
    for ax, letter in zip((b, c, dd), "bcd"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 6 mockup ({style}; panel a is a schematic)", fontsize=9)
    save_mockup(fig, FIGURE, "fig6")
    plt.close(fig)


if __name__ == "__main__":
    main()
