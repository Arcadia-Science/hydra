"""Regenerate tests/fixtures/booleannet_golden.npz from the ORIGINAL hydra/ boolean-network code, and
compare the original per-input Jacobian backend with hydra's vmap(jacrev) on every network.

For regeneration only; not part of the test suite. Reads hydra/ and the boolnet data directory
(hydra_jacobian.config.boolnet_data_root()) and writes to neither (bytecode writing is disabled).

Originals, executed from source text with ast (the scripts import each other, matplotlib, and
hard-coded data paths at module level):
  - scripts/tier2/torch_boolnet.py: all functions (smooth gates, causal_indices_of).
  - scripts/tier2/torch_boolnet_pwl.py: all functions (pwl gates).
  - scripts/tier2/stage_a_phase2_autograd_f64.py: apply_rule_substrate, network_forward_substrate,
    extract_jacobians, and constants DTYPE, N_SAMPLES, TEMPERATURE, RNG_SEED, TARGET_MAP.
  - scripts/tier2/stage_c_ablation.py: network_forward_ablate, jacobians (globals SUBSTRATE,
    TARGET_NODE, ABLATE_VALUE set per condition).
  - scripts/tier2/stage_m_xor_grouping.py: build, N_NOISE, NETS.

Networks: every redundancy_phase2/phase2_*_N*.json and redundancy_phase3/phase3_*_N*.json except
phase3_AND_mean_N2_relabeled (no target in the generator metadata; not a pub-1 network), plus the
three XOR groupings A, B, C. Targets: phase2 from TARGET_MAP[variant]; phase3 from the metadata files.
Conditions: intact; and, when the target's parents are nodes [8, 9] (pathways A and B), each pathway
ablated to 0.5 (MEAN combiner) or 0.0 (OR combiner), as in the pub's Pathway ablation.
Substrates: pwl and smooth (T = 1.0). Inputs: default_rng(42).uniform(0, 1, (2000, n_inputs)), the
pub's shared Part 2 draw (n_inputs = 8, or 7 for the XOR networks).

Originals are evaluated as their scripts did: intact via extract_jacobians (per-input
torch.autograd.functional.jacobian on network_forward_substrate); ablated via stage_c's jacobians on
network_forward_ablate. Backend comparison: hydra_jacobian.booleannet.jacobians / outputs on the same
networks and inputs, all 2,000 inputs, full input dimensions.

Fixture keys: networks_json (list of generator dicts with name, target), inputs8, inputs7 (first 200
rows); per run r: run{r}_f, run{r}_J (original, first 200 inputs, full input dims); runs_meta (JSON
list of {net, substrate, ablate}); backend_max_abs_dJ, backend_max_abs_df (per run, all 2,000 inputs).

Usage (from the repository root): python scripts/make_golden_booleannet.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import torch

sys.dont_write_bytecode = True

from hydra_jacobian import booleannet as bn  # noqa: E402
from hydra_jacobian.config import boolnet_data_root  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "booleannet_golden.npz"
N_FIXTURE = 200
EXCLUDE = {"phase3_AND_mean_N2_relabeled"}


def extract(rel: str, names: set[str] | None, ns: dict) -> dict:
    """Exec top-level defs (all if names is None) and assignments binding `names` from rel."""
    path = HYDRA / rel
    nodes = []
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, ast.FunctionDef) and (names is None or n.name in names):
            nodes.append(n)
        elif isinstance(n, ast.Assign) and names is not None and any(
                isinstance(t, ast.Name) and t.id in names for tgt in n.targets for t in ast.walk(tgt)):
            nodes.append(n)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def main() -> None:
    base = {"torch": torch, "np": np, "json": json, "Path": Path, "Any": Any, "Optional": Optional}
    tb = SimpleNamespace(**{k: v for k, v in extract("scripts/tier2/torch_boolnet.py", None, dict(base)).items()
                            if callable(v)})
    pwl = SimpleNamespace(**{k: v for k, v in extract("scripts/tier2/torch_boolnet_pwl.py", None, dict(base)).items()
                             if callable(v)})
    p2ns = extract("scripts/tier2/stage_a_phase2_autograd_f64.py",
                   {"apply_rule_substrate", "network_forward_substrate", "extract_jacobians", "DTYPE", "N_SAMPLES",
                    "TEMPERATURE", "RNG_SEED", "TARGET_MAP"}, {**base, "tb": tb, "pwl": pwl})
    p2 = SimpleNamespace(**p2ns)
    scns = extract("scripts/tier2/stage_c_ablation.py", {"network_forward_ablate", "jacobians"}, {**base, "p2": p2})
    smns = extract("scripts/tier2/stage_m_xor_grouping.py", {"build", "N_NOISE", "NETS"}, dict(base))

    root = boolnet_data_root()
    nets: list[tuple[str, dict, int, Any]] = []  # (name, dict, target, hydra net)
    for phase in ("phase2", "phase3"):
        for path in sorted((root / f"redundancy_{phase}").glob(f"{phase}_*_N*.json")):
            name = path.stem
            if name in EXCLUDE:
                continue
            d = json.loads(path.read_text())
            if phase == "phase2":
                target = p2.TARGET_MAP[name.split("_", 3)[3]]
                hnet = bn.load_network(name, root=root)
                assert hnet.target == target, (name, hnet.target, target)
            else:
                hnet = bn.load_network(name, root=root)
                target = hnet.target
            nets.append((name, d, target, hnet))
    for g in ("A", "B", "C"):
        _, _, inner, outer = smns["NETS"][g]
        d = smns["build"](inner, outer)
        nets.append((f"xor3_{g}", d, 4, bn.xor_grouping_network(g)))

    rng_inputs = {k: np.random.default_rng(p2.RNG_SEED).uniform(0.0, 1.0, (p2.N_SAMPLES, k)).astype(np.float64)
                  for k in (7, 8)}
    out: dict[str, Any] = {"inputs8": rng_inputs[8][:N_FIXTURE], "inputs7": rng_inputs[7][:N_FIXTURE]}
    runs_meta, max_dj, max_df = [], [], []
    t0 = time.time()
    r = 0
    for name, d, target, hnet in nets:
        assert hnet.to_dict()["parents"] == d["parents"], name
        n_in = sum(1 for p in d["parents"] if not p)
        x = rng_inputs[n_in]
        conds: list[dict[int, float]] = [{}]
        if sorted(d["parents"][target]) == [8, 9]:
            val = 0.5 if (d["rules"][target] or {}).get("type", "").upper() == "MEAN" else 0.0
            conds += [{8: val}, {9: val}]
        for sub in ("pwl", "smooth"):
            for cond in conds:
                if not cond:
                    J = p2.extract_jacobians(d, target, x, sub)
                    with torch.no_grad():
                        f = p2.network_forward_substrate(d, torch.tensor(x), sub)[:, target].numpy()
                else:
                    (node, val), = cond.items()
                    scns.update(SUBSTRATE=sub, TARGET_NODE=target, ABLATE_VALUE=val)
                    J = scns["jacobians"](d, x, list(range(n_in)), node)[:, 0, :]
                    with torch.no_grad():
                        f = scns["network_forward_ablate"](d, torch.tensor(x), sub, ablate_node=node,
                                                           ablate_value=val)[:, target].numpy()
                Jn = bn.jacobians(hnet, x, substrate=sub, causal_only=False, ablate=cond)[:, 0, :]
                fn = bn.outputs(hnet, x, substrate=sub, ablate=cond)
                out[f"run{r}_J"], out[f"run{r}_f"] = J[:N_FIXTURE], f[:N_FIXTURE]
                runs_meta.append({"net": name, "substrate": sub, "ablate": {str(k): v for k, v in cond.items()}})
                max_dj.append(float(np.abs(J - Jn).max()))
                max_df.append(float(np.abs(f - fn).max()))
                print(f"[{time.time() - t0:6.0f}s] run {r:3d} {name:40s} {sub:6s} {cond}  "
                      f"max|dJ| = {max_dj[-1]:.3g}  max|df| = {max_df[-1]:.3g}", flush=True)
                r += 1

    out["networks_json"] = np.array(json.dumps([{"name": nm, "target": t, **d} for nm, d, t, _ in nets]))
    out["runs_meta"] = np.array(json.dumps(runs_meta))
    out["backend_max_abs_dJ"] = np.array(max_dj)
    out["backend_max_abs_df"] = np.array(max_df)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    print(f"wrote {OUT} ({r} runs, {len(nets)} networks)")
    print(f"backend: max |dJ| over all runs = {max(max_dj)!r}; max |df| = {max(max_df)!r}")


if __name__ == "__main__":
    main()
