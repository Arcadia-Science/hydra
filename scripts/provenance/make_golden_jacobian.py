"""Regenerate tests/fixtures/jacobian_golden.npz from the ORIGINAL hydra/ Jacobian code.

For regeneration only; not part of the test suite. Reads hydra/ and never writes to it (bytecode
writing is disabled).

Originals, executed from their source text with ast (importing them would pull in matplotlib, the
hydra_jac package __init__ with Arcadia's internal boolean-network generator [commit b2df955], or torch-level module side effects):
  - scripts/function_a/validate_jacobian_pc.py: sample_inputs, jacobians, and the constants
    SAMPLE_SEED, N_SAMPLES.
  - src/field_stability.py: extract_jacobians, with its module-level try/except that sets _HAS_VMAP
    and its _JACOBIAN_BACKEND global.
  - src/hydra_jac/model.py: MLP and softplus_beta (the network class the checkpoints were saved from).
Checkpoints (read-only, torch.load(weights_only=True)): outputs/checkpoints/func_a_seed0_16x16.pt (ReLU)
and outputs/checkpoints_silu/func_a_seed0_16x16.pt (SiLU), the pub's primary W = 16, seed 0 networks.

Each network is evaluated as its original caller did:
  - validate_jacobian_pc: model = copy.deepcopy(model).double().eval(); jacobians(model.forward, x)
  - field_stability: extract_jacobians(model, x) (it makes its own float64 eval copy)

Keys: inputs (10,000 x 2, sample_inputs()); {act}_w0, {act}_w1, {act}_w2 (float32 checkpoint weights);
{act}_J_vpc (N, 2) flattened; {act}_J_fs (N, 1, 2); {act}_f (N,) float64 forward outputs.
act in {relu, silu}.

Usage (from the repository root): python scripts/make_golden_jacobian.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (name used by the original MLP source)
from torch.func import jacrev, vmap

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "jacobian_golden.npz"
CKPTS = {"relu": "outputs/checkpoints/func_a_seed0_16x16.pt",
         "silu": "outputs/checkpoints_silu/func_a_seed0_16x16.pt"}


def binds(node: ast.stmt, names: set[str]) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name in names
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id in names for tgt in node.targets for t in ast.walk(tgt))
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id in names
    if isinstance(node, ast.Try):
        return any(binds(n, names) for n in node.body + [s for h in node.handlers for s in h.body])
    return False


def load(rel: str, names: set[str], ns: dict) -> dict:
    path = HYDRA / rel
    mod = ast.parse(path.read_text())
    nodes = [n for n in mod.body if binds(n, names)]
    found = set()
    for n in nodes:
        for m in ast.walk(n):
            if isinstance(m, (ast.FunctionDef, ast.ClassDef)):
                found.add(m.name)
            elif isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                found.add(m.id)
    if names - found:
        raise RuntimeError(f"{rel}: not found: {sorted(names - found)}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def main() -> None:
    base = {"np": np, "torch": torch, "nn": nn, "F": F, "copy": copy, "jacrev": jacrev, "vmap": vmap}
    vpc = load("scripts/function_a/validate_jacobian_pc.py",
               {"sample_inputs", "jacobians", "SAMPLE_SEED", "N_SAMPLES"}, dict(base))
    fs = load("src/field_stability.py", {"extract_jacobians", "_HAS_VMAP", "_JACOBIAN_BACKEND"},
              {**base, "__name__": "field_stability_extracted"})
    mdl = load("src/hydra_jac/model.py", {"MLP", "softplus_beta"}, {**base, "__name__": "hydra_jac_model_extracted"})

    x = vpc["sample_inputs"]()
    out: dict[str, np.ndarray] = {"inputs": x.numpy()}
    for act, rel in CKPTS.items():
        ckpt = torch.load(HYDRA / rel, map_location="cpu", weights_only=True)
        assert ckpt["activation"] == act and ckpt["hidden_dims"] == [16, 16]
        model = mdl["MLP"](ckpt["input_dim"], ckpt["hidden_dims"], ckpt["output_dim"], activation=act)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        for i in range(3):
            out[f"{act}_w{i}"] = ckpt["state_dict"][f"layers.{i}.weight"].numpy()

        m64 = copy.deepcopy(model).double().eval()
        out[f"{act}_J_vpc"] = vpc["jacobians"](m64.forward, x)
        out[f"{act}_J_fs"] = fs["extract_jacobians"](model, x.numpy())
        with torch.no_grad():
            out[f"{act}_f"] = m64(x).reshape(-1).numpy()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays)")
    for act in CKPTS:
        print(f"  {act}: |J_vpc - J_fs| max = {np.abs(out[f'{act}_J_vpc'] - out[f'{act}_J_fs'][:, 0]).max()!r}")


if __name__ == "__main__":
    main()
