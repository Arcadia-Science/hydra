"""Fig 9 data producer (plot step): mockup panels (a-d) for the designer from the exported data only.

Reads: outputs/pub1/fig9/fig9_ablations.csv (fig9_data.py); never recomputes data.
Writes: outputs/pub1/fig9/mockups/fig9.{svg,png} (not in the manifest)

Status: NEW (mockups only; panel letters lowercase; arcadia-pycolor if installed).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pub1._common import out_dir, panel_label, plot_style, save_mockup  # noqa: E402

FIGURE = "fig9"
WIDTHS = (8, 16, 24)


def main() -> None:
    style = plot_style()
    df = pd.read_csv(out_dir(FIGURE) / "fig9_ablations.csv")
    never = df[df.never_active]
    second = df[~df.never_active & (df.layer == 2)]
    first = df[~df.never_active & (df.layer == 1)]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4), layout="constrained")
    groups = [("never active", never, never.frac_changed == 0),
              ("second layer", second, second.prediction_exact),
              ("first layer", first, first.n_changed_outside_halfplane == 0)]
    held = [int(ok.sum()) for _, _, ok in groups]
    total = [len(g) for _, g, _ in groups]
    axes[0].bar(range(3), total, color="0.85", label="ablations")
    axes[0].bar(range(3), held, width=0.5, label="prediction held")
    axes[0].set_xticks(range(3), [name for name, _, _ in groups])
    axes[0].set_ylabel("single-unit ablations")
    axes[0].legend(frameon=False, fontsize=7)
    err = second.max_pred_error.to_numpy(float)
    axes[1].hist(np.where(err > 0, err, 1e-17), bins=np.logspace(-17, -14, 31))
    axes[1].set_xscale("log")
    axes[1].set_xlabel("max |J_ablated − closed-form prediction| (0 plotted at 1e-17)")
    axes[1].set_ylabel("second-layer ablations")
    for i, w in enumerate(WIDTHS):
        for layer, marker in ((1, "o"), (2, "s")):
            v = df[(df.W == w) & (df.layer == layer)].frac_changed.to_numpy(float)
            x = 3 * i + layer - 1 + np.random.default_rng(i).uniform(-0.2, 0.2, len(v))
            axes[2].scatter(x, v, s=6, marker=marker, alpha=0.5, color=f"C{layer - 1}",
                            label=f"layer {layer}" if i == 0 else None)
    axes[2].set_xticks([3 * i + 0.5 for i in range(3)], [f"W = {w}" for w in WIDTHS])
    axes[2].set_ylabel("fraction of inputs whose Jacobian changed")
    axes[2].legend(frameon=False, fontsize=7)
    active = df[~df.never_active]
    axes[3].scatter(active.Pc_before, active.Pc_after, s=6, alpha=0.4)
    lim = [0, max(active.Pc_before.max(), active.Pc_after.max()) * 1.05]
    axes[3].plot(lim, lim, color="0.4", ls="--", lw=0.8)
    axes[3].set_xlabel("Pc intact")
    axes[3].set_ylabel("Pc after ablation")
    for ax, letter in zip(axes, "abcd"):
        panel_label(ax, letter)
    fig.suptitle(f"Fig 9 mockup ({style}); ReLU W = 8, 16, 24, seeds 0-4", fontsize=9)
    save_mockup(fig, FIGURE, "fig9")
    plt.close(fig)


if __name__ == "__main__":
    main()
