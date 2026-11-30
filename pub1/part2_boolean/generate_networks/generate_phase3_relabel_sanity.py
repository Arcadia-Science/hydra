"""
Network generation for hydra pub 1, built on the Arcadia Science boolean-network generator by David Mets.

Generate a node-relabeled copy of phase 2 AND_mean N2 (equivalence sanity check).

Pure DAG index permutation, no computational change. sigma (an involution):
  6 <-> 7    (L2 <-> L3)
  8 <-> 9    (A  <-> B)
  11 <-> 13  (noise)
All other indices fixed (inputs 0-3, L0=4, L1=5, target=10, noise 12, 14).

Relabeled node sigma(i) carries old node i's rule and parents [sigma(p) for p in
parents(i)], in the ORIGINAL parent order, so every rule sees its operands in the
same order (bitwise-identical products/means expected, not just equal-in-exact-
arithmetic). Feedforward constraint (parent < child) holds under sigma.

  original  : L2=6=AND(0,1,2) L3=7=AND(1,2,3) A=8=AND(4,5) B=9=AND(6,7) T=10=MEAN(8,9)
  relabeled : 6=AND(1,2,3) 7=AND(0,1,2) 8=AND(7,6) 9=AND(4,5) T=10=MEAN(9,8)

Data: 10000 samples, uniform inputs, seed=42, discrete + continuous (phase 3
conventions). generate_data draws input values per input node index, so noise
columns 11 and 13 receive the same draws by index in both files; the noise
nodes have no children, so this is immaterial to every computed node.

Output: <outputs>/pub1/networks/redundancy_phase3/
  phase3_AND_mean_N2_relabeled.json
  phase3_AND_mean_N2_relabeled_{discrete,continuous}.npz
  phase3_relabel_sanity_metadata.json
"""

import json

import numpy as np

from pub1.part2_boolean.generate_networks import networks_dir
from pub1.part2_boolean.generate_networks._vendor.generator import generate_data
from pub1.part2_boolean.generate_networks._vendor.network import Network
from pub1.part2_boolean.generate_networks.generate_redundancy_phase3 import (
    CORNER_LABELS,
    evaluate_at_corners,
    exact_boolean_target,
)

PHASE2_DIR = networks_dir("redundancy_phase2")
OUT_DIR = networks_dir("redundancy_phase3")
BASE = PHASE2_DIR / "phase2_AND_mean_N2.json"
PREFIX = "phase3_AND_mean_N2_relabeled"

SWAPS = [(6, 7), (8, 9), (11, 13)]
TARGET = 10
N_SAMPLES = 10000
SEED = 42


def make_sigma(n: int) -> list[int]:
    sigma = list(range(n))
    for a, b in SWAPS:
        sigma[a], sigma[b] = b, a
    return sigma


def relabel(net: Network, sigma: list[int]) -> Network:
    parents: list = [None] * net.n
    rules: list = [None] * net.n
    for i in range(net.n):
        parents[sigma[i]] = [sigma[p] for p in net.parents[i]]
        rules[sigma[i]] = None if net.rules[i] is None else dict(net.rules[i])
    return Network(n=net.n, parents=parents, rules=rules)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    net = Network.from_json(BASE)
    assert net.n == 15, f"expected 15 nodes, got {net.n}"
    assert net.parents[8] == [4, 5] and net.parents[9] == [6, 7] and net.parents[10] == [8, 9]
    assert net.input_indices() == [0, 1, 2, 3, 11, 12, 13, 14]
    print(f"Base: {BASE}  {net}  target={TARGET} rule={net.rules[TARGET]}")

    sigma = make_sigma(net.n)
    assert all(sigma[sigma[i]] == i for i in range(net.n))
    rel = relabel(net, sigma)
    assert sigma[TARGET] == TARGET

    print("\nRelabeling sigma (old -> new): " +
          ", ".join(f"{i}->{sigma[i]}" for i in range(net.n) if sigma[i] != i))
    print(f"{'node':>4}  {'original':<22} {'relabeled':<22}")
    for i in range(net.n):
        fmt = lambda nw, k: ("input" if not nw.parents[k]  # noqa: E731
                             else f"{nw.rules[k]['type']}({','.join(map(str, nw.parents[k]))})")
        print(f"{i:>4}  {fmt(net, i):<22} {fmt(rel, i):<22}")

    rel.to_json(OUT_DIR / f"{PREFIX}.json")
    created = [OUT_DIR / f"{PREFIX}.json"]

    checks = {}
    for mode in ("discrete", "continuous"):
        inp_o, out_o = generate_data(net, n_samples=N_SAMPLES, mode=mode,
                                     input_distribution="uniform", seed=SEED)
        inp_r, out_r = generate_data(rel, n_samples=N_SAMPLES, mode=mode,
                                     input_distribution="uniform", seed=SEED)
        path = OUT_DIR / f"{PREFIX}_{mode}.npz"
        np.savez_compressed(path, inputs=inp_r, outputs=out_r)
        created.append(path)

        p2 = np.load(PHASE2_DIR / f"phase2_AND_mean_N2_{mode}.npz")
        computed = [i for i in range(net.n) if net.parents[i]]
        # out_r[:, sigma[i]] is old node i under relabeling
        node_diff = float(max(np.abs(out_r[:, sigma[i]] - out_o[:, i]).max() for i in computed))
        checks[mode] = {
            "inputs_identical_by_column": bool(np.array_equal(inp_o, inp_r)),
            "phase2_npz_reproduced": bool(np.array_equal(p2["inputs"], inp_o)
                                          and np.array_equal(p2["outputs"], out_o)),
            "target_max_abs_diff": float(np.abs(out_r[:, TARGET] - out_o[:, TARGET]).max()),
            "all_computed_nodes_max_abs_diff_under_sigma": node_diff,
        }
        c = checks[mode]
        print(f"\n  {path.name}")
        print(f"    inputs identical (by column) to original draw: {c['inputs_identical_by_column']}")
        print(f"    original draw reproduces phase 2 npz exactly: {c['phase2_npz_reproduced']}")
        print(f"    target max|relabeled - original| = {c['target_max_abs_diff']:.3g}")
        print(f"    all computed nodes, max|out_rel[:, sigma(i)] - out_orig[:, i]| = {node_diff:.3g}")

    tt = {}
    for mode in ("discrete", "continuous"):
        a = evaluate_at_corners(net, mode)[:, TARGET]
        b = evaluate_at_corners(rel, mode)[:, TARGET]
        tt[mode] = (a, b)
    e_o, e_r = exact_boolean_target(net, TARGET), exact_boolean_target(rel, TARGET)
    tt_identical = bool(np.array_equal(tt["discrete"][0], tt["discrete"][1]))
    print("\nTruth table, 16 corners of inputs 0-3 (x0 most significant):")
    print(f"  original  (discrete rules): {''.join(str(int(v)) for v in tt['discrete'][0])}")
    print(f"  relabeled (discrete rules): {''.join(str(int(v)) for v in tt['discrete'][1])}")
    print(f"  identical: {tt_identical}   exact-arithmetic identical: {bool(np.array_equal(e_o, e_r))}"
          f"   continuous-rule max|diff| at corners: "
          f"{float(np.abs(tt['continuous'][0] - tt['continuous'][1]).max()):.3g}")

    meta = {
        "base_network": f"data/redundancy_phase2/{BASE.name}",  # the original's relative path, as recorded
        "variant": "N2_relabeled",
        "G_type": "AND", "combiner_type": "MEAN", "target_node": TARGET, "n_nodes": 15,
        "relabeling_sigma_old_to_new": sigma,
        "swaps": SWAPS,
        "parent_order": "original operand order preserved: parents(sigma(i)) = [sigma(p) for p in parents(i)]",
        "experimental_role": "pure node relabeling; computation identical (equivalence sanity check)",
        "n_samples": N_SAMPLES, "seed": SEED, "input_distribution": "uniform",
        "data_checks": checks,
        "truth_table_corner_order": CORNER_LABELS,
        "truth_table_original": [int(v) for v in tt["discrete"][0]],
        "truth_table_relabeled": [int(v) for v in tt["discrete"][1]],
        "truth_table_identical": tt_identical,
    }
    with open(OUT_DIR / "phase3_relabel_sanity_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    created.append(OUT_DIR / "phase3_relabel_sanity_metadata.json")

    print("\nCreated files:")
    for p in created:
        print(f"  {p.resolve()}")


if __name__ == "__main__":
    main()
