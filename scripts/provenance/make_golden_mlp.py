"""Regenerate tests/fixtures/mlp_golden.npz from the ORIGINAL hydra/ training code.

For regeneration only; not part of the test suite. Reads hydra/ and never writes to it (bytecode writing is
disabled). Full-length retraining of the stored checkpoints is checked separately (tests/test_mlp.py, reference platform only); this fixture
holds short runs that the test suite can repeat in about a second.

Originals, executed from source text with ast (the training script mkdirs output directories and imports
hydra_jac at module level):
  - scripts/train_field_stability_checkpoints.py: build_and_train and its constants (NOISE_SIGMA, N_TRAIN,
    BATCH_SIZE, EPOCHS, LR, EARLY_STOP_PATIENCE, EARLY_STOP_MIN_DELTA, VAL_FRACTION). EPOCHS / EARLY_STOP_PATIENCE
    are overridden per run in the namespace (build_and_train reads them as globals).
  - src/hydra_jac/model.py: MLP, softplus_beta.

Runs (activation, width, seed, epochs, patience): (relu, 4, 0, 5, 100), (silu, 4, 0, 5, 100), (relu, 16, 1, 3, 100),
(relu, 2, 0, 60, 3) (the last stops early). Keys: run{i}_layers{k} (state dict), run{i}_epochs, run{i}_train_mse,
run{i}_val_mse, runs_meta (JSON).

Usage (from the repository root): python scripts/make_golden_mlp.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (name used by the original sources)

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "mlp_golden.npz"
RUNS = [("relu", 4, 0, 5, 100), ("silu", 4, 0, 5, 100), ("relu", 16, 1, 3, 100), ("relu", 2, 0, 60, 3)]


def load(rel: str, names: set[str], ns: dict) -> dict:
    path = HYDRA / rel
    nodes = []
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
            nodes.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets):
            nodes.append(n)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    missing = names - set(ns)
    if missing:
        raise RuntimeError(f"{rel}: not found: {sorted(missing)}")
    return ns


def main() -> None:
    base = {"torch": torch, "nn": nn, "F": F, "np": np}
    mdl = load("src/hydra_jac/model.py", {"MLP", "softplus_beta"}, {**base, "__name__": "hydra_jac_model_extracted"})
    tr = load("scripts/train_field_stability_checkpoints.py",
              {"build_and_train", "NOISE_SIGMA", "N_TRAIN", "BATCH_SIZE", "EPOCHS", "LR", "EARLY_STOP_PATIENCE",
               "EARLY_STOP_MIN_DELTA", "VAL_FRACTION"}, {**base, "MLP": mdl["MLP"]})
    out: dict[str, np.ndarray] = {}
    meta = []
    for i, (act, w, seed, epochs, patience) in enumerate(RUNS):
        tr["EPOCHS"], tr["EARLY_STOP_PATIENCE"] = epochs, patience
        model, epochs_run, train_mse, val_mse = tr["build_and_train"](w, seed, act)
        for k, v in model.state_dict().items():
            out[f"run{i}_{k.replace('.', '_')}"] = v.numpy()
        out[f"run{i}_epochs"] = np.array(epochs_run)
        out[f"run{i}_train_mse"], out[f"run{i}_val_mse"] = np.array(train_mse), np.array(val_mse)
        meta.append({"activation": act, "width": w, "seed": seed, "epochs": epochs, "patience": patience})
        print(meta[-1], "epochs_run", epochs_run, "val", val_mse, flush=True)
    out["runs_meta"] = np.array(json.dumps(meta))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays)")


if __name__ == "__main__":
    main()
