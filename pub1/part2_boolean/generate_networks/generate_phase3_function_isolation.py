"""
Network generation for hydra pub 1, built on the Arcadia Science boolean-network generator by David Mets.

Generate Phase 3 function-isolation networks: AND N2rewired with a controlled
function break from a single gate-rule change at the A path node.

Builds 4 networks: G=AND x 2 combiners (OR, MEAN) x 2 break mechanisms:

  N2rewired_brokenXOR  (n=15): AND N2rewired topology (A=G(L0,L3), B=G(L1,L2)),
                               A path node 8 rule AND -> XOR
  N2rewired_brokenOR   (n=15): same topology, A path node 8 rule AND -> OR
                               (network stays fully monotone)

Mechanism selection (exhaustive search, all {AND,OR,XOR} assignments to nodes
4-9 of AND N2rewired, 729 per combiner; see run log 2026-10-05):
  - The proposed L2 AND->XOR swap breaks 1 corner under OR (0011) and 0 under MEAN.
  - No assignment breaks exactly 4 corners under MEAN in both the package
    discrete rule (mean > 0.5, i.e. AND of two binary parents) and exact
    arithmetic ((A+B)/2); no assignment breaks exactly 4 discrete corners
    under both combiners; the XOR N2rewired corner set
    {0110,0111,1110,1111} is unreachable under either combiner.
  - A-gate AND->XOR and AND->OR each break exactly {0111,1100,1101,1110}
    under OR (discrete and exact). Under MEAN they disagree between discrete
    and exact arithmetic: XOR swap 1 discrete (1111) / 5 exact; OR swap
    0 discrete / 4 exact. Both are built; discrete-vs-exact disagreement is
    flagged in the metadata (hydra reads the continuous Jacobian, which tracks
    the exact-arithmetic target, not the discrete truth table).

Reference networks (read only): phase 2 AND N2, phase 3 AND N2rewired.

10000 samples, uniform inputs, seed=42, discrete and continuous modes.
Output: <outputs>/pub1/networks/redundancy_phase3/phase3_AND_<combiner>_N2rewired_broken{XOR,OR}*
        <outputs>/pub1/networks/redundancy_phase3/phase3_function_isolation_metadata.json
        <outputs>/pub1/networks/redundancy_phase3/validation_function_isolation.json
"""

import copy
import json

import numpy as np

from pub1.part2_boolean.generate_networks import networks_dir
from pub1.part2_boolean.generate_networks._vendor.generator import generate_data
from pub1.part2_boolean.generate_networks._vendor.network import Network
from pub1.part2_boolean.generate_networks.generate_redundancy_phase3 import (
    CORNER_LABELS,
    build_N2_rewired,
    evaluate_at_corners,
    exact_boolean_target,
    validate_network,
)

PHASE2_DIR = networks_dir("redundancy_phase2")
PHASE3_DIR = networks_dir("redundancy_phase3")

TARGET = 10
A_NODE = 8
A_PARENTS = [4, 7]
B_PARENTS = [5, 6]
MECHANISMS = {"brokenXOR": "XOR", "brokenOR": "OR"}   # variant suffix -> new A-gate rule
COMBINERS = ["OR", "MEAN"]


def build_broken(combiner_type: str, a_gate: str) -> Network:
    net, target = build_N2_rewired("AND", combiner_type)
    assert target == TARGET
    rules = copy.deepcopy(net.rules)
    rules[A_NODE] = {"type": a_gate}
    return Network(n=net.n, parents=net.parents, rules=rules)


def diff_corners(a: np.ndarray, b: np.ndarray) -> list[str]:
    return [CORNER_LABELS[i] for i in range(len(CORNER_LABELS)) if a[i] != b[i]]


def tables(net: Network) -> dict:
    return {
        "discrete": evaluate_at_corners(net, "discrete")[:, TARGET],
        "exact": exact_boolean_target(net, TARGET),
        "continuous": evaluate_at_corners(net, "continuous")[:, TARGET],
    }


def main() -> None:
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    n_samples, seed = 10000, 42
    meta_entries, validation, created = [], [], []

    for comb in COMBINERS:
        cl = comb.lower()
        net_n2 = Network.from_json(PHASE2_DIR / f"phase2_AND_{cl}_N2.json")
        net_rw = Network.from_json(PHASE3_DIR / f"phase3_AND_{cl}_N2rewired.json")
        t_n2, t_rw = tables(net_n2), tables(net_rw)
        rw_pres = not diff_corners(t_n2["discrete"], t_rw["discrete"])
        rw_pres_exact = not diff_corners(t_n2["exact"], t_rw["exact"])

        print(f"\n{'=' * 70}\nAND_{cl}\n{'=' * 70}")
        print(f"  corners (x0..x3)         : {' '.join(CORNER_LABELS)}")
        fmt_d = lambda t: " ".join(f"{int(v):>4d}" for v in t)          # noqa: E731
        fmt_e = lambda t: " ".join(f"{v:>4.2g}" for v in t)             # noqa: E731
        print(f"  N2            discrete   : {fmt_d(t_n2['discrete'])}")
        print(f"  N2rewired     discrete   : {fmt_d(t_rw['discrete'])}")
        print(f"  N2            exact      : {fmt_e(t_n2['exact'])}")
        print(f"  N2rewired     exact      : {fmt_e(t_rw['exact'])}")
        print(f"  N2rewired vs N2: function_preserved discrete={rw_pres} exact={rw_pres_exact}")

        for variant, a_gate in MECHANISMS.items():
            net = build_broken(comb, a_gate)
            assert net.parents[8] == A_PARENTS and net.parents[9] == B_PARENTS
            prefix = f"phase3_AND_{cl}_N2rewired_{variant}"
            net.to_json(PHASE3_DIR / f"{prefix}.json")
            created.append(PHASE3_DIR / f"{prefix}.json")

            t = tables(net)
            d_disc = diff_corners(t_n2["discrete"], t["discrete"])
            d_exact = diff_corners(t_n2["exact"], t["exact"])
            d_disc_rw = diff_corners(t_rw["discrete"], t["discrete"])
            d_exact_rw = diff_corners(t_rw["exact"], t["exact"])
            disagree = d_disc != d_exact
            print(f"  {variant:13s} discrete   : {fmt_d(t['discrete'])}")
            print(f"  {variant:13s} exact      : {fmt_e(t['exact'])}")
            print(f"    vs N2: discrete differing ({len(d_disc)}) = {d_disc}")
            print(f"           exact    differing ({len(d_exact)}) = {d_exact}"
                  + ("  [DISCRETE/EXACT DISAGREE]" if disagree else ""))
            print(f"    vs N2rewired: discrete = {d_disc_rw}, exact = {d_exact_rw}")

            for mode in ("discrete", "continuous"):
                inputs, outputs = generate_data(net, n_samples=n_samples, mode=mode,
                                                input_distribution="uniform", seed=seed)
                np.savez_compressed(PHASE3_DIR / f"{prefix}_{mode}.npz", inputs=inputs, outputs=outputs)
                created.append(PHASE3_DIR / f"{prefix}_{mode}.npz")
                val = validate_network(f"{prefix}_{mode}", outputs, TARGET)
                ref = np.load(PHASE3_DIR / f"phase3_AND_{cl}_N2rewired_{mode}.npz")
                val["shared_inputs_with_N2rewired"] = bool(np.array_equal(ref["inputs"], inputs))
                val["target_mean_abs_diff_vs_N2rewired"] = float(
                    np.abs(ref["outputs"][:, TARGET] - outputs[:, TARGET]).mean())
                validation.append(val)
                s = val["target_stats"]
                print(f"    {mode:10s} target mean={s['mean']:.4f} std={s['std']:.4f} "
                      f"frac>0.5={s['frac_gt_0.5']:.4f}"
                      + ("  [NEAR-CONSTANT]" if val["near_constant_flag"] else "")
                      + f"  shared inputs w/ N2rewired={val['shared_inputs_with_N2rewired']}"
                      f"  mean|target - N2rewired|={val['target_mean_abs_diff_vs_N2rewired']:.4f}")

            meta_entries.append({
                "G_type": "AND",
                "combiner_type": comb,
                "variant": f"N2rewired_{variant}",
                "target_node": TARGET,
                "n_nodes": 15,
                "A_path_node": 8,
                "B_path_node": 9,
                "A_parents": A_PARENTS,
                "B_parents": B_PARENTS,
                "mechanism": f"A path node 8 gate swapped from AND to {a_gate}",
                "rules_non_AND": {"8": a_gate, "10": comb},
                "function_check": "exhaustive truth table over inputs 0-3; discrete = package "
                                  "discrete rules (MEAN: mean > 0.5); exact = exact-arithmetic "
                                  "gates with MEAN = arithmetic mean",
                "truth_table_corner_order": CORNER_LABELS,
                "truth_table_N2_discrete": [int(v) for v in t_n2["discrete"]],
                "truth_table_N2rewired_discrete": [int(v) for v in t_rw["discrete"]],
                "truth_table_broken_discrete": [int(v) for v in t["discrete"]],
                "exact_target_N2": t_n2["exact"].tolist(),
                "exact_target_N2rewired": t_rw["exact"].tolist(),
                "exact_target_broken": t["exact"].tolist(),
                "N2rewired_function_preserved_vs_N2": rw_pres,
                "N2rewired_function_preserved_vs_N2_exact": rw_pres_exact,
                "function_preserved_vs_N2": len(d_disc) == 0,
                "differing_corners": d_disc,
                "n_differing_corners": len(d_disc),
                "function_preserved_vs_N2_exact": len(d_exact) == 0,
                "differing_corners_exact": d_exact,
                "n_differing_corners_exact": len(d_exact),
                "differing_corners_vs_N2rewired": d_disc_rw,
                "differing_corners_vs_N2rewired_exact": d_exact_rw,
                "discrete_exact_disagree": disagree,
                "notes": (
                    "Discrete and exact-arithmetic break sets disagree: the continuous target "
                    "(read by hydra's Jacobians) changes at corners the discrete truth table "
                    "does not register." if disagree else
                    "Discrete and exact-arithmetic break sets agree."
                ),
            })

    meta = {"description": "Phase 3 function isolation: AND N2rewired + A-gate rule swap",
            "networks": meta_entries}
    with open(PHASE3_DIR / "phase3_function_isolation_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    with open(PHASE3_DIR / "validation_function_isolation.json", "w") as f:
        json.dump(validation, f, indent=2)
    created += [PHASE3_DIR / "phase3_function_isolation_metadata.json",
                PHASE3_DIR / "validation_function_isolation.json"]

    print(f"\n{'=' * 70}\nValidation summary\n{'=' * 70}")
    for m in meta_entries:
        print(f"  AND_{m['combiner_type'].lower():4s} {m['variant']:22s} "
              f"N2rewired preserved={m['N2rewired_function_preserved_vs_N2']}  "
              f"broken preserved: discrete={m['function_preserved_vs_N2']} "
              f"({m['n_differing_corners']} corners), exact={m['function_preserved_vs_N2_exact']} "
              f"({m['n_differing_corners_exact']} corners)"
              + ("  [DISAGREE]" if m["discrete_exact_disagree"] else "")
              + ("" if m["n_differing_corners"] == 4 else "  [discrete != 4 corners]"))
    print("\nCreated files:")
    for p in created:
        print(f"  {p.resolve()}")


if __name__ == "__main__":
    main()
