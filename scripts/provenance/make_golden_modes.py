"""Regenerate tests/fixtures/modes_golden.npz from the ORIGINAL hydra/ mode-finding code.

For regeneration only; not part of the test suite. Reads hydra/ (code, checkpoints) and never writes to it
(bytecode writing is disabled).

Originals, executed from source text with ast:
  - src/hydra_jac/mode_counting.py: _normalize_weights, silverman_bandwidth, _grid_and_adjacency (and its
    sphere helpers), _vmf_log_norm_const, _vmf_kde_density, _persistent_peaks, kde_mode_centers_and_masses,
    and the module constants.
  - src/hydra_jac/sensor_vis.py: compute_mode_centers, assign_inputs_to_functional_polytopes.
  - src/functional_polytope.py: unit_jacobians (DEAD_THRESHOLD).
  - scripts/function_a/validate_jacobian_pc.py: sample_inputs, jacobians.
  - scripts/function_a/single_unit_ablation.py: n_fp (DEAD = 1e-10), the Part 3 P.
  - Fig 4d pipeline (notebooks/redundancy_graph_visualization_func_a.ipynb cell 29, as re-run by
    scripts/function_a/landscape_across_seeds_relu_export.py): redundancy_graph.classical_labels_from_model,
    field_stability.extract_jacobians, functional_polytope.unit_jacobians,
    redundancy_graph.polytope_representative_direction, _group_angles_sizes, _group_kde_curve,
    _group_mode_angles, _circular_peak_indices; direction_distribution.vonmises_kde.
  - src/hydra_jac/model.py: MLP, softplus_beta.
Two functions import siblings inside their bodies (compute_mode_centers: `from hydra_jac.mode_counting import
kde_mode_centers_and_masses`; _group_kde_curve: `from direction_distribution import vonmises_kde`). Those
names are served from stub modules holding the extracted originals, so the real packages, and their
imports of Arcadia's internal boolean-network generator (commit b2df955) and matplotlib, are never imported.

Per checkpoint (45 ReLU, 40 SiLU) at the 10,000 Part 1 inputs:
  methods_*: kde_mode_centers_and_masses on functional_polytope.unit_jacobians(J) (dead 1e-6): P, centers,
    masses, Silverman bandwidth; compute_mode_centers gives the same centers.
  sua_P (ReLU only): single_unit_ablation.n_fp(J) (dead 1e-10).
Fig 4d networks (ReLU W in {8, 16, 24}, seeds 0-4): the landscape pipeline's mode angles (degrees) on its own
  inputs, default_rng(999).uniform(-1, 1, (500, 2)), bandwidth 0.3.
Primary network (ReLU seed 0, W 16): functional-polytope labels of the live inputs (assign_inputs_... with the
  kept centers).

Usage (from the repository root): python scripts/make_golden_modes.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import copy
import logging
import re
import sys
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (name used by the original sources)
from scipy.signal import find_peaks
from scipy.spatial import cKDTree
from scipy.special import i0e, ive
from torch.func import jacrev, vmap

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "modes_golden.npz"
FIG4D = [(s, w) for w in (8, 16, 24) for s in range(5)]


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


def stub(name: str, **attrs: Any) -> None:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    if "." in name:
        parent = name.rsplit(".", 1)[0]
        sys.modules.setdefault(parent, types.ModuleType(parent))


def main() -> None:
    base = {"np": np, "torch": torch, "nn": nn, "F": F, "copy": copy, "vmap": vmap, "jacrev": jacrev,
            "cKDTree": cKDTree, "ive": ive, "i0e": i0e, "defaultdict": defaultdict, "Any": Any,
            "find_peaks": find_peaks, "logger": logging.getLogger("mode_counting_extracted")}
    mc = load("src/hydra_jac/mode_counting.py",
              {"_normalize_weights", "silverman_bandwidth", "_fibonacci_sphere", "_random_sphere_points", "_knn_edges",
               "_grid_and_adjacency", "_vmf_log_norm_const", "_vmf_kde_density", "_persistent_peaks",
               "kde_mode_centers_and_masses", "PERSISTENCE_HEIGHT_FRAC", "PERSISTENCE_MIN_FRAC", "GRID_N_2D",
               "GRID_N_3D", "GRID_KNN_3D", "GRID_N_HIGHD", "GRID_KNN_HIGHD"}, dict(base))
    stub("hydra_jac.mode_counting", kde_mode_centers_and_masses=mc["kde_mode_centers_and_masses"])
    sv = load("src/hydra_jac/sensor_vis.py", {"compute_mode_centers", "assign_inputs_to_functional_polytopes"},
              dict(base))
    fp = load("src/functional_polytope.py", {"unit_jacobians", "DEAD_THRESHOLD"}, dict(base))
    vpc = load("scripts/function_a/validate_jacobian_pc.py", {"sample_inputs", "jacobians", "SAMPLE_SEED",
                                                             "N_SAMPLES"}, dict(base))
    sua = load("scripts/function_a/single_unit_ablation.py", {"n_fp", "DEAD"},
               {**base, "compute_mode_centers": sv["compute_mode_centers"]})
    dd = load("src/direction_distribution.py", {"vonmises_kde"}, dict(base))
    stub("direction_distribution", vonmises_kde=dd["vonmises_kde"])
    rg = load("src/hydra_jac/redundancy_graph.py",
              {"classical_labels_from_model", "polytope_representative_direction", "_pca_2d", "_group_angles_sizes",
               "_group_kde_curve", "_group_mode_angles", "_circular_peak_indices"}, dict(base))
    fs = load("src/field_stability.py", {"extract_jacobians", "_HAS_VMAP", "_JACOBIAN_BACKEND"},
              {**base, "__name__": "field_stability_extracted"})
    mdl = load("src/hydra_jac/model.py", {"MLP", "softplus_beta"}, {**base, "__name__": "hydra_jac_model_extracted"})

    x = vpc["sample_inputs"]()
    x999 = np.random.default_rng(999).uniform(-1, 1, (500, 2))
    out: dict[str, np.ndarray] = {}
    names = []
    for act, sub in (("relu", "checkpoints"), ("silu", "checkpoints_silu")):
        for path in sorted((HYDRA / "outputs" / sub).glob("func_a_seed*_*x*.pt")):
            m = re.fullmatch(r"func_a_seed(\d+)_(\d+)x\d+\.pt", path.name)
            if not m:
                continue
            seed, width = int(m.group(1)), int(m.group(2))
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            model = mdl["MLP"](2, [width, width], 1, activation=act)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            key = f"{act}_s{seed}_w{width}"
            names.append(key)
            J = vpc["jacobians"](copy.deepcopy(model).double().eval().forward, x)
            U = fp["unit_jacobians"](J)
            live = ~np.isnan(U).any(axis=1)
            centers, masses = mc["kde_mode_centers_and_masses"](U)
            cmc = sv["compute_mode_centers"](U)
            assert np.array_equal(cmc, centers / np.linalg.norm(centers, axis=1, keepdims=True))
            out[f"{key}_centers"], out[f"{key}_masses"] = centers, masses
            out[f"{key}_bandwidth"] = np.array(mc["silverman_bandwidth"](U))
            out[f"{key}_n_live"] = np.array(int(live.sum()))
            if act == "relu" and width in (8, 16, 24):
                out[f"{key}_sua_P"] = np.array(sua["n_fp"](J))
            if (seed, width, act) == (0, 16, "relu"):
                out["primary_labels"] = sv["assign_inputs_to_functional_polytopes"](U[live], cmc)
            if act == "relu" and (seed, width) in FIG4D:
                labels = rg["classical_labels_from_model"](model, x999)
                J999 = fs["extract_jacobians"](model, x999)
                u999 = fp["unit_jacobians"](J999)
                reps = rg["polytope_representative_direction"](x999, u999, labels)
                angles, sizes = rg["_group_angles_sizes"](reps)
                grid, dens = rg["_group_kde_curve"](angles, sizes, bandwidth=0.3)
                out[f"{key}_fig4d_mode_deg"] = np.array(sorted(float(np.degrees(a))
                                                               for a in rg["_group_mode_angles"](grid, dens)))
            ang = np.degrees(np.arctan2(centers[:, 1], centers[:, 0]))
            print(f"{key:16s} P={len(centers)} h={float(out[f'{key}_bandwidth']):.4f} centers_deg={np.round(ang, 2)}"
                  + (f" sua_P={int(out[f'{key}_sua_P'])}" if f"{key}_sua_P" in out else "")
                  + (f" fig4d_modes={np.round(out[f'{key}_fig4d_mode_deg'], 1)}" if f"{key}_fig4d_mode_deg" in out
                     else ""), flush=True)
    out["networks"] = np.array(names)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays)")


if __name__ == "__main__":
    main()
