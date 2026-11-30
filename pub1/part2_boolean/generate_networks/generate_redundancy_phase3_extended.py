"""
Network generation for hydra pub 1, built on the Arcadia Science boolean-network generator by David Mets.

Generate the Phase 3 extended redundancy dataset: additional A/B groupings of
the shared L0-L3 layer, and OR-gate configs.

Builds 8 networks (n=15, target=10, same node layout as phase 2 N2):

  AND_or, AND_mean:  N2rewired2                      (2 networks)
  OR_or,  OR_mean:   N2, N2rewired, N2rewired2       (6 networks)

A/B groupings of L0=G(0,1), L1=G(2,3), L2=G(0,1,2), L3=G(1,2,3):
  N2          A = G(L0, L1), B = G(L2, L3)   (phase 2 build_N2)
  N2rewired   A = G(L0, L3), B = G(L1, L2)   (phase 3 build_N2_rewired)
  N2rewired2  A = G(L0, L2), B = G(L1, L3)   (new here)

Input coverage differs across groupings: under N2 and N2rewired, A and B each
depend on all of x0-x3; under N2rewired2, A depends on {x0,x1,x2} only and B on
{x1,x2,x3} only. Function preservation vs N2 is therefore NOT implied by G
being associative/symmetric; it is determined per config by an exhaustive
truth-table check over inputs 0-3 (package discrete rules -- note discrete
MEAN is mean > 0.5, i.e. AND of two binary parents -- plus a secondary
exact-arithmetic check with MEAN as the arithmetic mean) and recorded in the
metadata. XOR is not extended here.

Reuses build_N2 (phase 2 generator) and build_N2_rewired, truth_table_comparison,
compute_stats, validate_network (phase 3 generator). Phase 2 / phase 3 scripts
and existing data files are not modified; new metadata and validation go to
phase3_extended_metadata.json / validation_extended.json.

10000 samples, uniform inputs, seed=42, discrete and continuous modes.
Output: <outputs>/pub1/networks/redundancy_phase3/
"""

import json
from pathlib import Path

import numpy as np

from pub1.part2_boolean.generate_networks import networks_dir
from pub1.part2_boolean.generate_networks._vendor.generator import generate_data
from pub1.part2_boolean.generate_networks._vendor.network import Network
from pub1.part2_boolean.generate_networks.generate_redundancy_phase2 import build_N2
from pub1.part2_boolean.generate_networks.generate_redundancy_phase3 import (
    CORNER_LABELS,
    build_N2_rewired,
    truth_table_comparison,
    validate_network,
)

A_PARENTS = {"N2": [4, 5], "N2rewired": [4, 7], "N2rewired2": [4, 6]}
B_PARENTS = {"N2": [6, 7], "N2rewired": [5, 6], "N2rewired2": [5, 7]}
L_INPUTS = {4: {0, 1}, 5: {2, 3}, 6: {0, 1, 2}, 7: {1, 2, 3}}


# ---------------------------------------------------------------------------
# Network constructor
# ---------------------------------------------------------------------------

def build_N2_rewired2(g_type: str, combiner_type: str) -> tuple[Network, int]:  # noqa: N802 (network names N1, N2)
    """
    Second A/B regrouping of the shared upstream layer (n=15).

    Nodes:
      0,1,2,3 — inputs
      4       — G(0,1)     L0
      5       — G(2,3)     L1
      6       — G(0,1,2)   L2
      7       — G(1,2,3)   L3
      8       — G(4,6)     A path  (L0, L2)  — depends on x0,x1,x2 only
      9       — G(5,7)     B path  (L1, L3)  — depends on x1,x2,x3 only
      10      — combiner(8,9)  target
      11-14   — noise inputs
    """
    net, target = build_N2(g_type, combiner_type)
    parents = [list(p) for p in net.parents]
    parents[8] = [4, 6]
    parents[9] = [5, 7]
    return Network(n=15, parents=parents, rules=list(net.rules)), target


BUILDERS = {"N2": build_N2, "N2rewired": build_N2_rewired, "N2rewired2": build_N2_rewired2}


def input_coverage(parents: list[int]) -> list[int]:
    return sorted(set().union(*(L_INPUTS[p] for p in parents)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    output_dir = networks_dir("redundancy_phase3")
    output_dir.mkdir(parents=True, exist_ok=True)

    plan = [
        ("AND", "OR", ["N2rewired2"]),
        ("AND", "MEAN", ["N2rewired2"]),
        ("OR", "OR", ["N2", "N2rewired", "N2rewired2"]),
        ("OR", "MEAN", ["N2", "N2rewired", "N2rewired2"]),
    ]
    n_samples = 10000
    seed = 42

    created: list[Path] = []
    metadata, validation, tt_rows = [], [], []

    for g_type, combiner_type, to_build in plan:
        combiner_lower = combiner_type.lower()
        config = f"{g_type}_{combiner_lower}"
        print(f"\n{'='*65}")
        print(f"Config: G={g_type}, combiner={combiner_type}  (building {', '.join(to_build)})")
        print(f"{'='*65}")

        # Reference N2: phase 2 file for AND (already generated), freshly built for OR.
        nets = {v: BUILDERS[v](g_type, combiner_type)[0] for v in ("N2", "N2rewired", "N2rewired2")}
        if g_type == "AND":
            nets["N2"] = Network.from_json(networks_dir("redundancy_phase2") / f"phase2_{config}_N2.json")
            nets["N2rewired"] = Network.from_json(output_dir / f"phase3_{config}_N2rewired.json")
        target = 10

        tts = {v: truth_table_comparison(nets["N2"], nets[v], target) for v in ("N2rewired", "N2rewired2")}
        tt_rows.append({
            "config": config,
            "N2": "".join(map(str, tts["N2rewired"]["truth_table_N2"])),
            "N2rewired": "".join(map(str, tts["N2rewired"]["truth_table_N2rewired"])),
            "N2rewired2": "".join(map(str, tts["N2rewired2"]["truth_table_N2rewired"])),
            "all_three_equivalent": tts["N2rewired"]["function_preserved"] and tts["N2rewired2"]["function_preserved"],
            "all_three_equivalent_exact": (tts["N2rewired"]["function_preserved_exact_arithmetic"]
                                           and tts["N2rewired2"]["function_preserved_exact_arithmetic"]),
            "rw2_differing": tts["N2rewired2"]["differing_corners"],
            "rw2_differing_exact": tts["N2rewired2"]["differing_corners_exact_arithmetic"],
        })

        n2_cont = None
        for variant in ("N2", "N2rewired", "N2rewired2"):
            if variant not in to_build:
                continue
            net = nets[variant]
            prefix = f"phase3_{config}_{variant}"
            net.to_json(output_dir / f"{prefix}.json")
            created.append(output_dir / f"{prefix}.json")

            for mode in ("discrete", "continuous"):
                inputs, outputs = generate_data(net, n_samples=n_samples, mode=mode,
                                                input_distribution="uniform", seed=seed)
                np.savez_compressed(output_dir / f"{prefix}_{mode}.npz", inputs=inputs, outputs=outputs)
                created.append(output_dir / f"{prefix}_{mode}.npz")
                label = f"{prefix}_{mode}"
                val = validate_network(label, outputs, target)

                if mode == "continuous":
                    if variant == "N2":
                        n2_cont = (inputs, outputs)
                    else:
                        ref_in, ref_out = n2_cont if n2_cont is not None else (
                            np.load(networks_dir("redundancy_phase2") / f"phase2_{config}_N2_continuous.npz")["inputs"],
                            np.load(networks_dir("redundancy_phase2") / f"phase2_{config}_N2_continuous.npz")["outputs"])
                        diff = np.abs(ref_out[:, target] - outputs[:, target])
                        val["vs_N2_continuous"] = {"shared_inputs": bool(np.array_equal(ref_in, inputs)),
                                                   "target_mean_abs_diff": float(diff.mean()),
                                                   "target_max_abs_diff": float(diff.max())}
                validation.append(val)

                s, a, b = val["target_stats"], val["A_path_node8"], val["B_path_node9"]
                flag = "  [NEAR-CONSTANT]" if val["near_constant_flag"] else ""
                print(f"  {label}")
                print(f"    target (node {target}): mean={s['mean']:.4f}  std={s['std']:.4f}"
                      f"  min={s['min']:.4f}  max={s['max']:.4f}  frac>0.5={s['frac_gt_0.5']:.4f}{flag}")
                print(f"    A (node 8): mean={a['mean']:.4f}  std={a['std']:.4f}")
                print(f"    B (node 9): mean={b['mean']:.4f}  std={b['std']:.4f}")
                print(f"    mean|a-b|={val['symmetry_mean_abs_diff']:.6f}  max|a-b|={val['symmetry_max_abs_diff']:.6f}"
                      + ("  [A/B STATS MATCH <1e-6]" if val["AB_stats_match_flag"] else ""))
                if "vs_N2_continuous" in val:
                    c = val["vs_N2_continuous"]
                    print(f"    vs N2 (continuous, shared inputs={c['shared_inputs']}): "
                          f"target mean|diff|={c['target_mean_abs_diff']:.6f}  max|diff|={c['target_max_abs_diff']:.6f}")

            tt = tts.get(variant)
            metadata.append({
                "G_type": g_type, "combiner_type": combiner_type, "variant": variant,
                "target_node": target, "n_nodes": 15, "layer1_nodes": [4, 5, 6, 7],
                "A_path_node": 8, "B_path_node": 9,
                "A_parents": A_PARENTS[variant], "B_parents": B_PARENTS[variant],
                "A_parents_in_N2": A_PARENTS["N2"], "B_parents_in_N2": B_PARENTS["N2"],
                "A_input_coverage": input_coverage(A_PARENTS[variant]),
                "B_input_coverage": input_coverage(B_PARENTS[variant]),
                "shared_inputs": [0, 1, 2, 3],
                "reference_N2": ("data/redundancy_phase2/phase2_" if g_type == "AND" else
                                 "data/redundancy_phase3/phase3_") + f"{config}_N2.json",
                "function_preserved_vs_N2": True if tt is None else tt["function_preserved"],
                "function_check": "exhaustive truth table over inputs 0-3, package discrete rules "
                                  "(discrete MEAN = mean > 0.5)",
                "differing_corners": [] if tt is None else tt["differing_corners"],
                "function_preserved_vs_N2_exact_arithmetic": True if tt is None else tt["function_preserved_exact_arithmetic"],
                "differing_corners_exact_arithmetic": [] if tt is None else tt["differing_corners_exact_arithmetic"],
                "truth_table_corner_order": CORNER_LABELS,
                "truth_table": (tts["N2rewired"]["truth_table_N2"] if tt is None else tt["truth_table_N2rewired"]),
                "notes": "reference network" if variant == "N2" else "",
            })

    with open(output_dir / "phase3_extended_metadata.json", "w") as f:
        json.dump({"networks": metadata}, f, indent=2)
    created.append(output_dir / "phase3_extended_metadata.json")
    with open(output_dir / "validation_extended.json", "w") as f:
        json.dump(validation, f, indent=2)
    created.append(output_dir / "validation_extended.json")

    print(f"\n{'='*65}")
    print("Truth tables at the target (corner order x0x1x2x3, x0 most significant; package discrete rules)")
    print(f"{'='*65}")
    for r in tt_rows:
        print(f"  {r['config']:9s} N2         : {r['N2']}")
        print(f"  {'':9s} N2rewired  : {r['N2rewired']}")
        print(f"  {'':9s} N2rewired2 : {r['N2rewired2']}")
        print(f"  {'':9s} all_three_equivalent = {r['all_three_equivalent']}"
              + (f"   (N2rewired2 differs at {r['rw2_differing']})" if r["rw2_differing"] else ""))
        print(f"  {'':9s} exact-arithmetic (MEAN = arithmetic mean): all_three_equivalent = "
              f"{r['all_three_equivalent_exact']}"
              + (f"   (N2rewired2 differs at {r['rw2_differing_exact']})" if r["rw2_differing_exact"] else ""))
    fails = [r["config"] for r in tt_rows if not r["all_three_equivalent"]]
    print(f"\nFunction-preservation failures (discrete rules): {fails if fails else 'none'}")

    print("\nCreated files:")
    for p in created:
        print(f"  {p.resolve()}")
    n_json = sum(p.suffix == ".json" for p in created)
    n_npz = sum(p.suffix == ".npz" for p in created)
    print(f"\nPhase 3 extended complete. Output: {output_dir}/")
    print(f"  New networks: {len(metadata)}")
    print(f"  New NPZ files: {n_npz}")
    print(f"  New JSON files: {n_json} ({len(metadata)} network specs + metadata + validation)")


if __name__ == "__main__":
    main()
