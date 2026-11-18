"""Regenerate tests/fixtures/capacity_golden.npz from the ORIGINAL hydra/ field-stability code.

For regeneration only; not part of the test suite. Reads hydra/ (code, checkpoints, stored summaries) and never
writes to it (bytecode writing is disabled).

Fig 4e data: notebooks/field_stability_calibration.ipynb cells 6-10 call
field_stability.field_stability_across_widths on X_test = default_rng(999).uniform(-1, 1, (2000, 2)) for
W in {2, 4, 6, 8, 10, 12, 16, 24} x seeds 0-4, both activations, and write
outputs/field_stability/{relu,silu}_summary.json; scripts/function_a/remake_grassmannian_relu.py (the pub panel)
reads relu_summary.json and finds w* with find_wstar (median over the 10 seed pairs <= 0.3 at that width and all
larger widths).

Originals, executed from source text with ast:
  - src/field_stability.py: extract_jacobians (+ its try/except _HAS_VMAP, _JACOBIAN_BACKEND), per_sample_cosine,
    grassmannian_distance, field_stability_across_seeds, field_stability_across_widths, _summarize, _METRIC_FUNCS
    inputs, identify_wstar, _JOINT_GATING_METRICS, _METRIC_ORDER.
  - scripts/function_a/remake_grassmannian_relu.py: find_wstar, GRASS_THRESHOLD.
  - src/hydra_jac/model.py: MLP, softplus_beta.
Run with metrics = ("cosine", "grassmannian") (the two joint-gating metrics; "rank" is diagnostic only).

Fixture keys: x999 (2000, 2); for act in {relu, silu}, width w, pair (a, b): grass_{act}_w{w}_{a}{b},
cos_{act}_w{w}_{a}{b} (pair means); stored_grass_{act}_w{w}_{a}{b} from the summary JSON; ReLU W 48 (trained but
not in the Fig 4e sweep) computed the same way; identify_wstar outputs; find_wstar on medians; what-if: Grassmannian
on unit-normalized Jacobians (rows dead in either seed, ||J|| < 1e-6, dropped) per pair.
Network weights are read from the checkpoints; tests take them from polytopes_golden.npz.

Usage (from the repository root): python scripts/make_golden_capacity.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import copy
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (name used by the original sources)
from scipy.stats import spearmanr
from torch.func import jacrev, vmap

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "capacity_golden.npz"
WIDTHS = [2, 4, 6, 8, 10, 12, 16, 24]
SEEDS = [0, 1, 2, 3, 4]


def binds(node: ast.stmt, names: set[str]) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name in names
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id in names for tgt in node.targets for t in ast.walk(tgt))
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id in names
    if isinstance(node, ast.Try):
        return any(binds(n, names) for n in node.body)
    return False


def load(rel: str, names: set[str], ns: dict) -> dict:
    path = HYDRA / rel
    nodes = [n for n in ast.parse(path.read_text()).body if binds(n, names)]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    missing = names - set(ns)
    if missing:
        raise RuntimeError(f"{rel}: not found: {sorted(missing)}")
    return ns


def unit_grass(J_a: np.ndarray, J_b: np.ndarray, k: int = 2) -> float:
    a, b = J_a.reshape(len(J_a), -1), J_b.reshape(len(J_b), -1)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    keep = (na >= 1e-6) & (nb >= 1e-6)
    ua, _, _ = np.linalg.svd(a[keep] / na[keep, None], full_matrices=False)
    ub, _, _ = np.linalg.svd(b[keep] / nb[keep, None], full_matrices=False)
    inner = ua[:, :k].T @ ub[:, :k]
    return float(np.sqrt(max(0.0, k - np.linalg.norm(inner, "fro") ** 2)))


def main() -> None:
    base = {"np": np, "torch": torch, "nn": nn, "F": F, "copy": copy, "vmap": vmap, "jacrev": jacrev,
            "itertools": itertools, "spearmanr": spearmanr, "Any": Any, "Literal": Literal,
            "__name__": "field_stability_extracted"}
    fs = load("src/field_stability.py",
              {"extract_jacobians", "_HAS_VMAP", "_JACOBIAN_BACKEND", "per_sample_cosine", "grassmannian_distance",
               "per_sample_rank_correlation", "_METRIC_FUNCS", "_summarize", "field_stability_across_seeds",
               "field_stability_across_widths", "identify_wstar", "_JOINT_GATING_METRICS", "_METRIC_ORDER"}, dict(base))
    rm = load("scripts/function_a/remake_grassmannian_relu.py", {"find_wstar", "GRASS_THRESHOLD"}, dict(base))
    mdl = load("src/hydra_jac/model.py", {"MLP", "softplus_beta"}, {**base, "__name__": "hydra_jac_model_extracted"})

    x = np.random.default_rng(999).uniform(-1.0, 1.0, (2000, 2)).astype(np.float64)
    out: dict[str, Any] = {"x999": x}

    def model(act: str, s: int, w: int):
        sub = "checkpoints" if act == "relu" else "checkpoints_silu"
        ckpt = torch.load(HYDRA / "outputs" / sub / f"func_a_seed{s}_{w}x{w}.pt", map_location="cpu", weights_only=True)
        m = mdl["MLP"](2, [w, w], 1, activation=act)
        m.load_state_dict(ckpt["state_dict"])
        return m.eval()

    summary = {}
    for act in ("relu", "silu"):
        widths = WIDTHS + ([48] if act == "relu" else [])
        models = {w: {s: model(act, s, w) for s in SEEDS} for w in widths}
        res = fs["field_stability_across_widths"](models, torch.from_numpy(x), metrics=("cosine", "grassmannian"))
        stored = json.loads((HYDRA / "outputs" / "field_stability" / f"{act}_summary.json").read_text())
        stored_g = {(r["width"], tuple(r["seed_pair"])): r["mean"] for r in stored["rows"] if r["metric"] == "grassmannian"}
        for (metric, w, (a, b)), v in res.items():
            key = f"{'grass' if metric == 'grassmannian' else 'cos'}_{act}_w{w}_{a}{b}"
            out[key] = np.array(v["mean"])
            if metric == "grassmannian" and w in WIDTHS:
                out[f"stored_grass_{act}_w{w}_{a}{b}"] = np.array(stored_g[(w, (a, b))])
        jac = {w: {s: fs["extract_jacobians"](models[w][s], x) for s in SEEDS} for w in widths}
        for w in widths:
            for a, b in itertools.combinations(SEEDS, 2):
                out[f"ugrass_{act}_w{w}_{a}{b}"] = np.array(unit_grass(jac[w][a], jac[w][b]))
        sweep = {k: v for k, v in res.items() if k[1] in WIDTHS}
        iw = fs["identify_wstar"](sweep)
        med = np.array([np.median([float(out[f"grass_{act}_w{w}_{a}{b}"]) for a, b in itertools.combinations(SEEDS, 2)])
                        for w in WIDTHS])
        med_all = np.array([np.median([float(out[f"grass_{act}_w{w}_{a}{b}"]) for a, b in itertools.combinations(SEEDS, 2)])
                            for w in widths])
        umed = np.array([np.median([float(out[f"ugrass_{act}_w{w}_{a}{b}"]) for a, b in itertools.combinations(SEEDS, 2)])
                         for w in widths])
        summary[act] = {
            "identify_wstar": iw,
            "find_wstar_fig4e_widths": rm["find_wstar"](WIDTHS, med),
            "find_wstar_all_trained_widths": rm["find_wstar"](widths, med_all),
            "find_wstar_unit_normalized": rm["find_wstar"](widths, umed),
            "median_by_width": dict(zip(widths, np.round(med_all, 6).tolist())),
            "unit_median_by_width": dict(zip(widths, np.round(umed, 6).tolist())),
            "max_abs_diff_vs_stored_json": max(abs(float(out[f"grass_{act}_w{w}_{a}{b}"]) - stored_g[(w, (a, b))])
                                               for w in WIDTHS for a, b in itertools.combinations(SEEDS, 2)),
        }
        print(act, json.dumps(summary[act], default=str, indent=1), flush=True)
    out["summary_json"] = np.array(json.dumps(summary, default=str))
    out["grass_threshold"] = np.array(rm["GRASS_THRESHOLD"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays)")


if __name__ == "__main__":
    main()
