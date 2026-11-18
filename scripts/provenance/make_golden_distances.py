"""Regenerate tests/fixtures/distances_golden.npz from the ORIGINAL hydra/ dW and floor code.

For regeneration only; not part of the test suite. Like make_golden_similarity.py, this is allowed
to read hydra/ and never writes to it (bytecode writing is disabled).

Every original is executed from its source text with ast, because importing the modules would pull
in torch-based networks, matplotlib rcParams, sibling stage scripts, or (for hydra_jac.distances) the
hydra_jac package __init__, which imports Arcadia's internal boolean-network generator (commit b2df955):
  - src/hydra_jac/distances.py: wasserstein_distance and its `_scipy_w1` import, verbatim.
  - scripts/tier2/stage_f_pwl_noise_floor.py main: the `children = ...` / `draws = ...` statements
    (draws) and the `pairs` / `dW` / `floor_p95` statements (floor), verbatim.
  - scripts/tier2/stage_m_xor_grouping.py main: `children`, the per-child `xr = ...` statement,
    and the `pairs` / `floor_dW` / `floor_p95` statements, verbatim.
  - scripts/function_a/single_unit_ablation.py floor_p95: the per-r `g = ...` / `Xr = ...`
    statements, its helper w1, the `d = ...` statement and its return expression, verbatim.
  Module constants (N_REP, ROOT_SEED, N_FLOOR, FLOOR_BASE, N_DW, and stage_a_phase2_autograd_f64's
  N_SAMPLES) are taken from the same source files.

Fixture contents:
  dw_{name}_a, dw_{name}_b, dw_{name}: original wrapper on default_rng(0) arrays (identical,
    shifted normals, [-1, 1]-bounded S_ij-like, unequal sizes).
  draws_stage_f, draws_stage_m, draws_sua: first 3 original draws (dims 8, 7, 2).
  vd_{set}_{i}: synthetic value_draws (20 per set) from default_rng(1); sets "unequal" (sizes
    1,500-2,500) and "equal" (all 2,000; exercises single_unit_ablation's equal-size w1 branch).
  floor_{orig}_{set}, pairdw_{orig}_{set}: each original floor statistic on each set,
    orig in {stage_f, stage_m, sua}. single_unit_ablation's statements receive sorted draws, as
    sij_sorted produced them in the original.

Usage (from the repository root): python scripts/make_golden_distances.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wasserstein_distance

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "distances_golden.npz"


def tree(rel: str) -> tuple[ast.Module, str]:
    path = HYDRA / rel
    src = path.read_text()
    return ast.parse(src), str(path)


def top_level(mod: ast.Module, names: set[str]) -> list[ast.stmt]:
    """Top-level defs, assignments, and from-imports that bind any of `names`."""
    out: list[ast.stmt] = []
    for n in mod.body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            out.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names
                                               for tgt in n.targets for t in ast.walk(tgt)):
            out.append(n)
        elif isinstance(n, ast.ImportFrom) and any((a.asname or a.name) in names for a in n.names):
            out.append(n)
    return out


def func(mod: ast.Module, name: str) -> ast.FunctionDef:
    return next(n for n in mod.body if isinstance(n, ast.FunctionDef) and n.name == name)


def assigns_in(fn: ast.FunctionDef, target: str) -> ast.stmt:
    """The single assignment to `target` anywhere inside `fn` (loops included)."""
    hits = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == target for t in n.targets)]
    if len(hits) != 1:
        raise RuntimeError(f"{fn.name}: expected one assignment to {target}, found {len(hits)}")
    return hits[0]


def run(stmts: list[ast.stmt], ns: dict, filename: str) -> dict:
    exec(compile(ast.Module(body=stmts, type_ignores=[]), filename, "exec"), ns)
    return ns


def const(mod: ast.Module, name: str, filename: str) -> object:
    return run(top_level(mod, {name}), {}, filename)[name]


def value_sets() -> dict[str, list[np.ndarray]]:
    rng = np.random.default_rng(1)
    sets = {}
    for name in ("unequal", "equal"):
        draws = []
        for _ in range(20):
            n = 2000 if name == "equal" else int(rng.integers(1500, 2501))
            draws.append(np.clip(rng.normal(0.3, 0.45, n), -1.0, 1.0))
        sets[name] = draws
    return sets


def main() -> None:
    import torch

    out: dict[str, np.ndarray] = {}

    # dW wrapper
    dmod, dfile = tree("src/hydra_jac/distances.py")
    wrap = run(top_level(dmod, {"_scipy_w1", "wasserstein_distance"}), {"np": np}, dfile)["wasserstein_distance"]
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 1.0, 3000)
    arrays = {
        "identical": (base, base.copy()),
        "shifted": (rng.normal(0.0, 1.0, 3000), rng.normal(0.7, 1.3, 3000)),
        "bounded": (np.clip(rng.normal(0.2, 0.5, 4000), -1, 1), np.clip(rng.normal(0.25, 0.5, 4000), -1, 1)),
        "unequal": (np.clip(rng.normal(0.0, 0.6, 2500), -1, 1), np.clip(rng.normal(0.1, 0.6, 1700), -1, 1)),
    }
    for name, (a, b) in arrays.items():
        out[f"dw_{name}_a"], out[f"dw_{name}_b"] = a, b
        out[f"dw_{name}"] = np.array(wrap(a, b))

    # stage_f
    fmod, ffile = tree("scripts/tier2/stage_f_pwl_noise_floor.py")
    p2mod, p2file = tree("scripts/tier2/stage_a_phase2_autograd_f64.py")

    class P2:
        N_SAMPLES = const(p2mod, "N_SAMPLES", p2file)

    fmain = func(fmod, "main")
    ns = run(top_level(fmod, {"N_REP", "ROOT_SEED"}), {"np": np, "p2": P2, "n_inputs": 8}, ffile)
    run([assigns_in(fmain, "children"), assigns_in(fmain, "draws")], ns, ffile)
    out["draws_stage_f"] = np.stack(ns["draws"][:3])
    f_floor = [assigns_in(fmain, "pairs"), assigns_in(fmain, "dW"), assigns_in(fmain, "floor_p95")]

    # stage_m
    mmod, mfile = tree("scripts/tier2/stage_m_xor_grouping.py")
    mmain = func(mmod, "main")
    ns = run(top_level(mmod, {"N_REP", "ROOT_SEED"}), {"np": np, "p2": P2, "n_in": 7}, mfile)
    run([assigns_in(mmain, "children")], ns, mfile)
    xr_stmt = assigns_in(mmain, "xr")
    m_draws = []
    for c in ns["children"][:3]:
        ns["c"] = c
        m_draws.append(run([xr_stmt], ns, mfile)["xr"])
    out["draws_stage_m"] = np.stack(m_draws)
    m_floor = [assigns_in(mmain, "pairs"), assigns_in(mmain, "floor_dW"), assigns_in(mmain, "floor_p95")]

    # single_unit_ablation
    smod, sfile = tree("scripts/function_a/single_unit_ablation.py")
    sfn = func(smod, "floor_p95")
    sconst = run(top_level(smod, {"N_FLOOR", "FLOOR_BASE", "N_DW"}), {}, sfile)
    ns = {"torch": torch, **sconst}
    s_draws = []
    for r in range(3):
        ns["r"] = r
        run([assigns_in(sfn, "g"), assigns_in(sfn, "Xr")], ns, sfile)
        s_draws.append(ns["Xr"].numpy())
    out["draws_sua"] = np.stack(s_draws)
    ret = next(n for n in sfn.body if isinstance(n, ast.Return))
    s_ns = run(top_level(smod, {"w1"}), {"np": np, "wasserstein_distance": wasserstein_distance,
                                          "combinations": combinations, **sconst}, sfile)
    d_stmt = assigns_in(sfn, "d")
    ret_expr = compile(ast.Expression(body=ret.value), sfile, "eval")  # type: ignore[arg-type]

    # floors on synthetic value draws
    for set_name, draws in value_sets().items():
        for i, v in enumerate(draws):
            out[f"vd_{set_name}_{i}"] = v
        ns = {"np": np, "combinations": combinations, "wasserstein_distance": wasserstein_distance,
              "N_REP": 20, "S": draws}
        run(f_floor, ns, ffile)
        out[f"floor_stage_f_{set_name}"], out[f"pairdw_stage_f_{set_name}"] = np.array(ns["floor_p95"]), ns["dW"]
        ns = {"np": np, "combinations": combinations, "wasserstein_distance": wasserstein_distance,
              "N_REP": 20, "S_rep": draws}
        run(m_floor, ns, mfile)
        out[f"floor_stage_m_{set_name}"], out[f"pairdw_stage_m_{set_name}"] = np.array(ns["floor_p95"]), ns["floor_dW"]
        s_ns["S"] = [np.sort(v) for v in draws]
        run([d_stmt], s_ns, sfile)
        floor, d = eval(ret_expr, s_ns)
        out[f"floor_sua_{set_name}"], out[f"pairdw_sua_{set_name}"] = np.array(floor), d

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays)")
    for k in sorted(out):
        if k.startswith("floor_"):
            print(f"  {k} = {float(out[k])!r}")


if __name__ == "__main__":
    main()
