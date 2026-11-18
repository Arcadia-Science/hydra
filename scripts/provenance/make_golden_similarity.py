"""Regenerate tests/fixtures/similarity_golden.npz from the ORIGINAL hydra/ similarity functions.

For regeneration only; not part of the test suite. This is the only file in this repository allowed
to import from hydra/. It reads hydra/ and never writes to it (bytecode writing is disabled).

Originals:
  - src/functional_polytope.py: unit_jacobians, pairwise_similarity (imported via sys.path).
  - scripts/tier2/export_fig7_data.py: matched_cos (+ its helper norms).
  - scripts/tier2/stage_n_and_or_backup.py: matched_cos (+ its constant COS_EPS).
  The two scripts import heavy modules with side effects at module level (torch, matplotlib
  rcParams, sibling stage scripts), so their functions are extracted verbatim from source with
  ast and executed in a namespace holding only numpy.

Inputs (rng = np.random.default_rng(0)), each with 5 rows set exactly to zero:
  2d: J_a, J_b of shape (200, 2); 8d: (200, 8); 3d: (50, 1, 4) matrix Jacobians.
  tiny: J_a = J_b = [[1e-9, 0.0]] (the epsilon divergence case).

Keys: {case}_J_a, {case}_J_b, {case}_unit (original unit_jacobians of J_a, NaN dead rows),
{case}_pairwise (original pairwise_similarity of {case}_unit), {case}_matched_fig7,
{case}_matched_stagen. The stage_n copy raises ValueError on 3-D input, so 3d_matched_stagen is
absent and 3d_matched_stagen_error holds the message.

Usage (from the repository root): python scripts/make_golden_similarity.py [path/to/hydra]
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "similarity_golden.npz"


def extract(path: Path, names: list[str]) -> dict:
    """Exec the top-level defs/assignments named in `names` from `path`, verbatim."""
    src = path.read_text()
    nodes = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            nodes.append(node)
    found = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in nodes}  # type: ignore[union-attr]
    missing = set(names) - found
    if missing:
        raise RuntimeError(f"{path}: not found: {sorted(missing)}")
    ns: dict = {"np": np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns


def make_inputs() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(0)
    cases = {}
    for name, shape in (("2d", (200, 2)), ("8d", (200, 8)), ("3d", (50, 1, 4))):
        J_a = rng.standard_normal(shape)
        J_b = rng.standard_normal(shape)
        J_a[rng.choice(shape[0], 5, replace=False)] = 0.0
        J_b[rng.choice(shape[0], 5, replace=False)] = 0.0
        cases[name] = (J_a, J_b)
    tiny = np.array([[1e-9, 0.0]])
    cases["tiny"] = (tiny, tiny.copy())
    return cases


def main() -> None:
    sys.path.insert(0, str(HYDRA / "src"))
    import functional_polytope as fp  # noqa: E402

    fig7 = extract(HYDRA / "scripts/tier2/export_fig7_data.py", ["norms", "matched_cos"])
    stagen = extract(HYDRA / "scripts/tier2/stage_n_and_or_backup.py", ["COS_EPS", "matched_cos"])

    out: dict[str, np.ndarray] = {}
    for name, (J_a, J_b) in make_inputs().items():
        out[f"{name}_J_a"], out[f"{name}_J_b"] = J_a, J_b
        unit = fp.unit_jacobians(J_a)
        out[f"{name}_unit"] = unit
        out[f"{name}_pairwise"] = fp.pairwise_similarity(unit)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"{name}_matched_fig7"] = fig7["matched_cos"](J_a, J_b)
        try:
            out[f"{name}_matched_stagen"] = stagen["matched_cos"](J_a, J_b)
        except ValueError as e:
            out[f"{name}_matched_stagen_error"] = np.array(str(e))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print(f"wrote {OUT} ({len(out)} arrays)")


if __name__ == "__main__":
    main()
