"""Part 1 (Figs 2-4) and Part 3 models: locate released checkpoints, or retrain with hydra_jacobian.mlp.train.

The pub1 producers default to the RELEASED checkpoints, read from $HYDRA_MODELS through hydra_jacobian.mlp
(checkpoints/func_a_seed{S}_{W}x{W}.pt for ReLU, checkpoints_silu/ for SiLU): ReLU W in {2, 4, 6, 8, 10, 12, 16, 24, 48},
SiLU W in {2, ..., 24}, seeds 0-4 (85 networks). Fig 4c also shows ReLU W = 32, which is not in that set: the original
used the no-regularization baseline of scripts/train_reg_sweeps.py (outputs/checkpoints_reg/baseline/relu/), trained
with the same loop and recipe. This script retrains it (`--widths 32`); the retrained W = 32 seeds 0-4 are bit-identical
to those baseline checkpoints in the README environment (and the baseline W = 48 checkpoints are bit-identical to the
released W = 48). Bit-identical retraining is expected only in the environment recorded in the README ("Reproducing");
elsewhere, use released checkpoints.

Canonical source(s) in the original research code:
  - scripts/train_field_stability_checkpoints.py:62 build_and_train  — the loop that trained every checkpoint
    (ported as hydra_jacobian.mlp.train; src/hydra_jac/train.py and mlp_experiments/ were not used)
  - scripts/train_reg_sweeps.py  — baseline (no regularization) W = 32, 48 used by Fig 4c

Reads: $HYDRA_MODELS (released checkpoints, read-only)
Writes: <outputs>/pub1/models/checkpoints[_silu]/func_a_seed{S}_{W}x{W}.pt (never into $HYDRA_MODELS)

Usage:
  python -m pub1.part1_xnor.train --activation relu --widths 32            # train what Fig 4c needs
  python -m pub1.part1_xnor.train --activation relu --widths 16 --check    # retrain and compare to released

Status: PORTED (thin wrapper over hydra_jacobian.mlp.train / hydra_jacobian.mlp.save).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from hydra_jacobian import mlp
from hydra_jacobian.config import models_dir, outputs_dir

SEEDS = (0, 1, 2, 3, 4)
RELEASED_WIDTHS = {"relu": (2, 4, 6, 8, 10, 12, 16, 24, 48), "silu": (2, 4, 6, 8, 10, 12, 16, 24)}
TRAINED_HERE = {"relu": (32,)}  # widths the producers need that are not released


def trained_root() -> Path:
    return outputs_dir() / "pub1" / "models"


def model_path(activation: str, width: int, seed: int) -> Path:
    """Released checkpoint if present, else one trained by this script; raise if neither exists."""
    for root in (models_dir(), trained_root()):
        p = mlp.checkpoint_path(activation, width, seed, root=root)
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint for {activation} W={width} seed={seed}; run "
                            f"python -m pub1.part1_xnor.train --activation {activation} --widths {width}")


def load(activation: str, width: int, seed: int) -> mlp.MLP:
    return mlp.load(model_path(activation, width, seed))[0]


def same_weights(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--activation", choices=mlp.ACTIVATIONS, required=True)
    ap.add_argument("--widths", type=int, nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--check", action="store_true", help="compare each retrained model to the released checkpoint")
    ap.add_argument("--force", action="store_true", help="retrain even if a trained checkpoint exists")
    args = ap.parse_args()
    for w in args.widths:
        for s in args.seeds:
            out = mlp.checkpoint_path(args.activation, w, s, root=trained_root())
            if out.exists() and not (args.force or args.check):
                print(f"{args.activation} W={w} seed={s}: exists ({out.name})")
                continue
            t0 = time.time()
            r = mlp.train(w, s, args.activation)
            msg = f"{args.activation} W={w} seed={s}: {r.epochs_run} epochs, val MSE {r.val_mse:.6g}, {time.time() - t0:.0f} s"
            if args.check:
                ref = mlp.checkpoint_path(args.activation, w, s)
                msg += f"; bit-identical to released: {same_weights(r.model, mlp.load(ref)[0])}"
            out.parent.mkdir(parents=True, exist_ok=True)
            mlp.save(r, out, s)
            print(msg, flush=True)


if __name__ == "__main__":
    main()
