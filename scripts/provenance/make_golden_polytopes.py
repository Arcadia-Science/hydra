"""Regenerate tests/fixtures/polytopes_golden.npz from the ORIGINAL hydra/ polytope code.

For regeneration only; not part of the test suite. Reads hydra/ (code, checkpoints, stored results) and
never writes to it (bytecode writing is disabled).

Originals, executed from source text with ast (their modules import matplotlib, sibling scripts, or the
hydra_jac package __init__, which imports Arcadia's internal boolean-network generator [commit b2df955]):
  - scripts/function_a/validate_jacobian_pc.py: sample_inputs, jacobians, relu_patterns, label_rows,
    merge_heights, pc_from_heights, labels_at_eps, contingency; SAMPLE_SEED, N_SAMPLES, EPS_REF, EPS_CURVE.
  - scripts/function_a/single_unit_ablation.py: pc_labels (EPS), patterns.
  - src/hydra_jac/redundancy_graph.py: classical_labels_from_model (float32 activation patterns).
  - src/hydra_jac/model.py: MLP, softplus_beta.
  - scripts/tier2/stage_d_pc_epsilon.py: pc_curve, EPS.
  - scripts/tier2/fig5d_polytope_collapse.py: classes.  scripts/tier2/stage_i_ablation_sij_figure.py: unit,
    directions.  scripts/tier2/stage_m_xor_grouping.py: pc, PC_EPS.

Part 1 / Part 3: every checkpoint outputs/checkpoints/func_a_seed{0-4}_{W}x{W}.pt (ReLU, 45) and
outputs/checkpoints_silu/ (SiLU, 40), at the 10,000 Part 1 inputs (sample_inputs). Per network:
  Pc_jac (merge_heights + pc_from_heights at EPS_REF), Pc_act (distinct relu_patterns rows), contingency
  "identical", single_unit_ablation.pc_labels partition == labels_at_eps partition, and the number of inputs
  whose float32 classical_labels_from_model pattern differs from the float64 relu_patterns pattern.
  SiLU: number of exact-unique Jacobian rows (Pc at EPS_REF is not computed: 10,000 unique rows).
  Primary network (ReLU seed 0, W 16): labels_at_eps and pattern labels, and Pc over EPS_CURVE.
Part 2 (stored results, read-only): stage_a_phase2_f64 AND_mean N2 Jacobians (pwl, smooth) with stage D's
  pc_curve; stage_c_ablation J_full / J_ablateB with fig5d's and stage I's direction counts and stage M's pc;
  stage_m_xor_grouping J_A, J_B, J_C with stage M's pc.

Usage (from the repository root): python scripts/make_golden_polytopes.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import copy
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (name used by the original sources)
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from torch.func import jacrev, vmap

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "polytopes_golden.npz"


def load(rel: str, names: set[str], ns: dict) -> dict:
    path = HYDRA / rel
    nodes = []
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
            nodes.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names
                                               for tgt in n.targets for t in ast.walk(tgt)):
            nodes.append(n)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    missing = names - set(ns)
    if missing:
        raise RuntimeError(f"{rel}: not found: {sorted(missing)}")
    return ns


def main() -> None:
    base = {"np": np, "torch": torch, "nn": nn, "F": F, "copy": copy, "vmap": vmap, "jacrev": jacrev,
            "linkage": linkage, "pdist": pdist, "fcluster": fcluster}
    vpc = load("scripts/function_a/validate_jacobian_pc.py",
               {"sample_inputs", "jacobians", "relu_patterns", "label_rows", "merge_heights", "pc_from_heights",
                "labels_at_eps", "contingency", "SAMPLE_SEED", "N_SAMPLES", "EPS_REF", "EPS_CURVE"}, dict(base))
    sua = load("scripts/function_a/single_unit_ablation.py", {"pc_labels", "patterns", "EPS"}, dict(base))
    rg = load("src/hydra_jac/redundancy_graph.py", {"classical_labels_from_model"}, dict(base))
    mdl = load("src/hydra_jac/model.py", {"MLP", "softplus_beta"}, {**base, "__name__": "hydra_jac_model_extracted"})
    sd = load("scripts/tier2/stage_d_pc_epsilon.py", {"pc_curve", "EPS"}, dict(base))
    f5 = load("scripts/tier2/fig5d_polytope_collapse.py", {"classes"}, dict(base))
    si = load("scripts/tier2/stage_i_ablation_sij_figure.py", {"unit", "directions"}, dict(base))
    sm = load("scripts/tier2/stage_m_xor_grouping.py", {"pc", "PC_EPS"}, dict(base))

    x = vpc["sample_inputs"]()
    out: dict[str, np.ndarray] = {"eps_curve": vpc["EPS_CURVE"], "eps_ref": np.array(vpc["EPS_REF"])}
    rows = []
    for act, sub in (("relu", "checkpoints"), ("silu", "checkpoints_silu")):
        for path in sorted((HYDRA / "outputs" / sub).glob("func_a_seed*_*x*.pt")):
            m = re.fullmatch(r"func_a_seed(\d+)_(\d+)x\d+\.pt", path.name)
            if not m:
                continue
            seed, width = int(m.group(1)), int(m.group(2))
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            assert ckpt["activation"] == act and ckpt["hidden_dims"] == [width, width]
            model = mdl["MLP"](2, [width, width], 1, activation=act)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            key = f"{act}_s{seed}_w{width}"
            for i in range(3):
                out[f"{key}_w{i}"] = ckpt["state_dict"][f"layers.{i}.weight"].numpy()
            m64 = copy.deepcopy(model).double().eval()
            J = vpc["jacobians"](m64.forward, x)
            row = {"act": act, "seed": seed, "width": width, "n_unique_J": len(np.unique(J, axis=0))}
            if act == "relu":
                heights, inv = vpc["merge_heights"](J)
                row["pc_jac"] = vpc["pc_from_heights"](heights, row["n_unique_J"], vpc["EPS_REF"])
                lab_jac = vpc["labels_at_eps"](J, vpc["EPS_REF"])
                bits, _ = vpc["relu_patterns"](m64, x)
                lab_act = vpc["label_rows"](bits)
                row["pc_act"] = int(lab_act.max() + 1)
                row["identical"] = vpc["contingency"](lab_jac, lab_act)["identical"]
                sua_lab = sua["pc_labels"](J)
                row["sua_same_partition"] = vpc["contingency"](vpc["label_rows"](sua_lab[:, None]), lab_jac)["identical"]
                bits_np = sua["patterns"]([lin.weight.detach().double() for lin in model.layers], x.numpy())[2]
                row["patterns_np_equal_torch"] = bool(np.array_equal(bits_np, bits))
                lab32 = rg["classical_labels_from_model"](model, x.numpy())
                c32 = vpc["contingency"](lab32, lab_act)
                row["f32_patterns_same_partition"] = c32["identical"]
                row["pc_act_f32"] = int(lab32.max() + 1)
                if (seed, width) == (0, 16):
                    out["primary_lab_jac"], out["primary_lab_act"] = lab_jac, lab_act
                    out["primary_pc_curve"] = np.array([vpc["pc_from_heights"](heights, row["n_unique_J"], e)
                                                        for e in vpc["EPS_CURVE"]])
            rows.append(row)
            print(row, flush=True)
    out["networks"] = np.array([f"{r['act']}_s{r['seed']}_w{r['width']}" for r in rows])
    for k in ("n_unique_J", "pc_jac", "pc_act", "pc_act_f32"):
        out[f"tab_{k}"] = np.array([r.get(k, -1) for r in rows])
    for k in ("identical", "sua_same_partition", "patterns_np_equal_torch", "f32_patterns_same_partition"):
        out[f"tab_{k}"] = np.array([bool(r.get(k, False)) for r in rows])

    res = HYDRA / "results" / "tier2"
    out["eps_part2"] = sd["EPS"]
    for s in ("pwl", "smooth"):
        J = np.load(res / "stage_a_phase2_f64" / f"phase2_AND_mean_N2_autograd_f64_{s}.npz")["jacobians"][:, 0, :]
        out[f"n2_{s}_J"] = J
        out[f"n2_{s}_pc_curve"] = sd["pc_curve"](J)[0]
    c = np.load(res / "stage_c_ablation" / "step_c_ablation.npz")
    for k, name in (("J_full", "intact"), ("J_ablateB", "ablB")):
        J = c[k][:, 0, :]
        out[f"fig5_{name}_J"] = J
        out[f"fig5_{name}_n_fig5d"] = np.array(len(set(f5["classes"](J))))
        out[f"fig5_{name}_n_stage_i"] = np.array(len(si["directions"](si["unit"](J))))
        out[f"fig5_{name}_pc_stage_m"] = np.array(sm["pc"](J))
    mz = np.load(res / "stage_m_xor_grouping" / "stage_m_data.npz")
    for g in "ABC":
        out[f"xor_{g}_J"] = mz[f"J_{g}"]
        out[f"xor_{g}_pc"] = np.array(sm["pc"](mz[f"J_{g}"]))
        assert int(out[f"xor_{g}_pc"]) == int(mz[f"Pc_{g}"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays)")
    relu = [r for r in rows if r["act"] == "relu"]
    print("ReLU Pc_jac != Pc_act:", [(r["seed"], r["width"], r["pc_jac"], r["pc_act"]) for r in relu
                                    if r["pc_jac"] != r["pc_act"]])
    print("ReLU partitions not identical:", [(r["seed"], r["width"]) for r in relu if not r["identical"]])
    print("float32 patterns differ from float64:", [(r["seed"], r["width"], r["pc_act_f32"], r["pc_act"]) for r in relu
                                                    if not r["f32_patterns_same_partition"]])
    print("SiLU n_unique_J:", sorted({r["n_unique_J"] for r in rows if r["act"] == "silu"}))
    print("Fig 5:", {k: int(v) for k, v in out.items() if k.startswith("fig5_") and v.ndim == 0})
    print("primary Pc curve plateau:", {float(e): int(p) for e, p in zip(out["eps_curve"], out["primary_pc_curve"])
                                        if 1e-18 < e < 1e-3 and int(p) != 57} or "57 everywhere in (1e-18, 1e-3)")


if __name__ == "__main__":
    main()
