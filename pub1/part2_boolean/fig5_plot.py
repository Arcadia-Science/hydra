"""Fig 5 data producer (plot step): mockup of panel d for the designer from the exported data only. Panels a-c are
schematics (no data).

Reads: outputs/pub1/fig5/fig5d_polytope_collapse.csv (fig5_data.py); never recomputes data.
Writes: outputs/pub1/fig5/mockups/fig5.{svg,png} (not in the manifest)

Status: NEW (mockups only; panel letters lowercase; arcadia-pycolor if installed).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig5"
A_COLORS = {"x0": "C0", "x1": "C1", "x2": "C2"}


def main() -> None:
    style = plot_style()
    df = pd.read_csv(out_dir(FIGURE) / "fig5d_polytope_collapse.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, gridspec_kw={"width_ratios": [7, 3]})
    for ax, state, title in ((axes[0], "intact", "intact (A follows, B follows)"),
                             (axes[1], "ablated_B", "pathway B ablated (A follows)")):
        s = df[df.state == state]
        labels = [f"({a}, {b})" if state == "intact" else a for a, b in zip(s.A_follows, s.B_follows.fillna(""))]
        ax.bar(range(len(s)), s.n_inputs, color=[A_COLORS[a] for a in s.A_follows])
        ax.set_xticks(range(len(s)), labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"{title}: {len(s)} polytopes", fontsize=9)
    axes[0].set_ylabel(f"inputs (of {df[df.state == 'intact'].n_inputs.sum():,})")
    panel_label(axes[0], "d")
    fig.suptitle(f"Fig 5 mockup ({style}); AND_mean N2_distinct", fontsize=9)
    save_mockup(fig, FIGURE, "fig5")
    plt.close(fig)


if __name__ == "__main__":
    main()
