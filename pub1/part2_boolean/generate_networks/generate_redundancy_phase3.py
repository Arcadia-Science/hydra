"""
Network generation for hydra pub 1, built on the Arcadia Science boolean-network generator by David Mets.

Generate Phase 3 redundancy dataset: A/B parent-permuted (rewired) N2 networks.

Builds 4 networks: 2 gate types (XOR, AND) x 2 combiner types (OR, MEAN) x 1 variant:

  N2rewired  (n=15): same shared upstream L0-L3 as phase 2 N2, but the A and B
                     paths draw on a different pairing of L nodes

Topology summary:
  phase 2 N2:  L0=G(0,1) L1=G(2,3) L2=G(0,1,2) L3=G(1,2,3),
               A=G(L0,L1), B=G(L2,L3), target=combiner(A,B)
  N2rewired:   L0-L3 identical,
               A=G(L0,L3), B=G(L1,L2), target=combiner(A,B),
               noise 11-14, target=10

Purpose: routing reorganization at the A/B assignment level. N2rewired shares
L0-L3 with phase 2 N2 but differs in which two L nodes feed A and which feed B.
Whether this preserves the boolean function is NOT implied by G's symmetry
(symmetry permits reordering within a gate, not re-pairing across gates); it
is determined here by an exhaustive truth-table check over inputs 0-3 and
recorded in the metadata:
  AND: every A/B node reduces to x0&x1&x2&x3 -> function preserved
       (routing differs x function preserved; family-2 test).
  XOR: A/B become x0^x2^x3 / x0^x1^x3 instead of parity4 / x0^x3 -> function
       differs (routing differs x function differs; "both differ" control).

Only N2rewired is built; phase 2 N1minimal / N1shared / N2 are already
generated (<outputs>/pub1/networks/redundancy_phase2/) and are read here only as the N2
reference for truth tables and the shared-sample target comparison.

10000 samples, uniform inputs, seed=42, discrete and continuous modes.
Output: <outputs>/pub1/networks/redundancy_phase3/
"""

import json
from itertools import product
from pathlib import Path

import numpy as np

from pub1.part2_boolean.generate_networks import networks_dir
from pub1.part2_boolean.generate_networks._vendor.generator import generate_data
from pub1.part2_boolean.generate_networks._vendor.network import Network
from pub1.part2_boolean.generate_networks._vendor.rules import apply_rule

PHASE2_DIR = networks_dir("redundancy_phase2")

A_PARENTS_N2 = [4, 5]
B_PARENTS_N2 = [6, 7]
A_PARENTS_REWIRED = [4, 7]
B_PARENTS_REWIRED = [5, 6]

CORNERS = list(product([0, 1], repeat=4))          # x0 most significant
CORNER_LABELS = ["".join(map(str, c)) for c in CORNERS]


# ---------------------------------------------------------------------------
# Network constructor
# ---------------------------------------------------------------------------

def build_N2_rewired(g_type: str, combiner_type: str) -> tuple[Network, int]:  # noqa: N802 (network names N1, N2)
    """
    Rewired redundant shared-upstream network (n=15).

    Nodes:
      0,1,2,3 — inputs
      4       — G(0,1)     L0
      5       — G(2,3)     L1
      6       — G(0,1,2)   L2
      7       — G(1,2,3)   L3
      8       — G(4,7)     A path  (L0, L3)  — REWIRED (N2: L0, L1)
      9       — G(5,6)     B path  (L1, L2)  — REWIRED (N2: L2, L3)
      10      — combiner(8,9)  target
      11-14   — noise inputs
    """
    parents = [
        [],          # 0 input
        [],          # 1 input
        [],          # 2 input
        [],          # 3 input
        [0, 1],      # 4 L0
        [2, 3],      # 5 L1
        [0, 1, 2],   # 6 L2
        [1, 2, 3],   # 7 L3
        [4, 7],      # 8 A path (L0, L3)
        [5, 6],      # 9 B path (L1, L2)
        [8, 9],      # 10 combiner — target
        [],          # 11 noise
        [],          # 12 noise
        [],          # 13 noise
        [],          # 14 noise
    ]
    rules = [
        None,
        None,
        None,
        None,
        {"type": g_type},
        {"type": g_type},
        {"type": g_type},
        {"type": g_type},
        {"type": g_type},
        {"type": g_type},
        {"type": combiner_type},
        None,
        None,
        None,
        None,
    ]
    return Network(n=15, parents=parents, rules=rules), 10


# ---------------------------------------------------------------------------
# Truth tables
# ---------------------------------------------------------------------------

def evaluate_at_corners(net: Network, mode: str) -> np.ndarray:
    """All node values at the 16 boolean corners of inputs 0-3 (noise inputs
    set to 0; they have no children). Uses the package's own rules."""
    values = np.zeros((len(CORNERS), net.n), dtype=np.float32)
    values[:, :4] = np.array(CORNERS, dtype=np.float32)
    for node_idx in net.compute_order():
        plist = net.parents[node_idx]
        if len(plist) == 0:
            continue
        values[:, node_idx] = apply_rule(net.rules[node_idx], values[:, plist], mode=mode)
    return values


def exact_boolean_target(net: Network, target: int) -> np.ndarray:
    """Exact-arithmetic corner evaluation: G nodes as exact boolean gates,
    combiner OR as boolean OR, MEAN as arithmetic mean (values in {0, .5, 1})."""
    gates = {
        "XOR": lambda v: int(sum(v) % 2),
        "AND": lambda v: int(all(v)),
        "OR": lambda v: int(any(v)),
        "MEAN": lambda v: float(np.mean(v)),
    }
    out = []
    for c in CORNERS:
        vals = [None] * net.n
        for i in range(4):
            vals[i] = c[i]
        for node_idx in net.compute_order():
            plist = net.parents[node_idx]
            if len(plist) == 0:
                vals[node_idx] = vals[node_idx] if vals[node_idx] is not None else 0
                continue
            vals[node_idx] = gates[net.rules[node_idx]["type"].upper()]([vals[p] for p in plist])
        out.append(vals[target])
    return np.array(out, dtype=np.float64)


def truth_table_comparison(net_n2: Network, net_rw: Network, target: int) -> dict:
    d_n2 = evaluate_at_corners(net_n2, "discrete")[:, target]
    d_rw = evaluate_at_corners(net_rw, "discrete")[:, target]
    c_n2 = evaluate_at_corners(net_n2, "continuous")[:, target]
    c_rw = evaluate_at_corners(net_rw, "continuous")[:, target]
    e_n2 = exact_boolean_target(net_n2, target)
    e_rw = exact_boolean_target(net_rw, target)
    diff = [CORNER_LABELS[i] for i in range(len(CORNERS)) if d_n2[i] != d_rw[i]]
    diff_exact = [CORNER_LABELS[i] for i in range(len(CORNERS)) if e_n2[i] != e_rw[i]]
    return {
        "corner_order": CORNER_LABELS,
        "truth_table_N2": [int(v) for v in d_n2],
        "truth_table_N2rewired": [int(v) for v in d_rw],
        "function_preserved": len(diff) == 0,
        "differing_corners": diff,
        "exact_arithmetic_target_N2": e_n2.tolist(),
        "exact_arithmetic_target_N2rewired": e_rw.tolist(),
        "function_preserved_exact_arithmetic": len(diff_exact) == 0,
        "differing_corners_exact_arithmetic": diff_exact,
        "continuous_rule_target_at_corners_N2": [float(v) for v in c_n2],
        "continuous_rule_target_at_corners_N2rewired": [float(v) for v in c_rw],
        "continuous_at_corners_max_abs_diff": float(np.max(np.abs(c_n2 - c_rw))),
    }


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def build_metadata(configs: list[dict]) -> dict:
    networks = []
    for cfg in configs:
        tt = cfg["truth_tables"]
        preserved = tt["function_preserved"]
        entry = {
            "G_type": cfg["g_type"],
            "combiner_type": cfg["combiner_type"],
            "variant": "N2rewired",
            "target_node": 10,
            "n_nodes": 15,
            "layer1_nodes": [4, 5, 6, 7],
            "A_path_node": 8,
            "B_path_node": 9,
            "A_parents_in_N2": A_PARENTS_N2,
            "B_parents_in_N2": B_PARENTS_N2,
            "A_parents_in_N2rewired": A_PARENTS_REWIRED,
            "B_parents_in_N2rewired": B_PARENTS_REWIRED,
            "shared_inputs": [0, 1, 2, 3],
            "function_preserved_from_N2": preserved,
            "function_check": "exhaustive truth table over inputs 0-3, package discrete rules",
            "differing_corners_vs_N2": tt["differing_corners"],
            "truth_table_corner_order": tt["corner_order"],
            "truth_table_N2": tt["truth_table_N2"],
            "truth_table_N2rewired": tt["truth_table_N2rewired"],
            "function_preserved_exact_arithmetic": tt["function_preserved_exact_arithmetic"],
            "differing_corners_exact_arithmetic": tt["differing_corners_exact_arithmetic"],
            "experimental_role": ("routing differs x function preserved (family-2 test)" if preserved
                                  else "routing differs x function differs (both-differ control)"),
            "notes": (
                "Boolean function identical to phase 2 N2 at all 16 corners; continuous Jacobian "
                "differs due to composition through different upstream L nodes." if preserved else
                "Boolean function differs from phase 2 N2 at the listed corners: re-pairing L nodes "
                "across A/B is not a symmetry of G. Continuous Jacobian also differs."
            ),
        }
        networks.append(entry)
    return {"networks": networks}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def compute_stats(arr: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "frac_gt_0.5": float(np.mean(arr > 0.5)),
    }


def validate_network(label: str, outputs: np.ndarray, target_node: int) -> dict:
    target_vals = outputs[:, target_node]
    stats = compute_stats(target_vals)
    a = outputs[:, 8]
    b = outputs[:, 9]
    abs_diff = np.abs(a - b)
    a_stats, b_stats = compute_stats(a), compute_stats(b)
    return {
        "label": label,
        "target_node": target_node,
        "target_stats": stats,
        "near_constant_flag": stats["std"] < 0.05,
        "A_path_node8": a_stats,
        "B_path_node9": b_stats,
        "symmetry_mean_abs_diff": float(np.mean(abs_diff)),
        "symmetry_max_abs_diff": float(np.max(abs_diff)),
        # A and B take different upstream L nodes; matching stats would indicate a rewiring bug.
        "AB_stats_match_flag": all(abs(a_stats[k] - b_stats[k]) < 1e-6 for k in a_stats),
    }


def compare_to_phase2(prefix2: str, inputs: np.ndarray, outputs: np.ndarray, target: int) -> dict | None:
    path = PHASE2_DIR / f"{prefix2}_continuous.npz"
    if not path.exists():
        return None
    d = np.load(path)
    shared = bool(np.array_equal(d["inputs"], inputs))
    diff = np.abs(d["outputs"][:, target] - outputs[:, target])
    return {
        "phase2_file": f"data/redundancy_phase2/{path.name}",  # the original's relative path, as recorded
        "shared_inputs": shared,
        "target_mean_abs_diff": float(diff.mean()),
        "target_max_abs_diff": float(diff.max()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    output_dir = networks_dir("redundancy_phase3")
    output_dir.mkdir(parents=True, exist_ok=True)

    configs_spec = [
        ("XOR", "OR"),
        ("XOR", "MEAN"),
        ("AND", "OR"),
        ("AND", "MEAN"),
    ]

    n_samples = 10000
    seed = 42

    all_metadata_configs = []
    validation_records = []
    created: list[Path] = []
    nets: dict = {}
    near_constant: list[str] = []

    for g_type, combiner_type in configs_spec:
        combiner_lower = combiner_type.lower()

        print(f"\n{'='*65}")
        print(f"Config: G={g_type}, combiner={combiner_type}")
        print(f"{'='*65}")

        net, target = build_N2_rewired(g_type, combiner_type)
        nets[(g_type, combiner_type)] = net
        variant = "N2rewired"
        prefix = f"phase3_{g_type}_{combiner_lower}_{variant}"
        net.to_json(output_dir / f"{prefix}.json")
        created.append(output_dir / f"{prefix}.json")

        prefix2 = f"phase2_{g_type}_{combiner_lower}_N2"
        net_n2 = Network.from_json(PHASE2_DIR / f"{prefix2}.json")
        tt = truth_table_comparison(net_n2, net, target)

        for mode in ("discrete", "continuous"):
            inputs, outputs = generate_data(
                net, n_samples=n_samples, mode=mode,
                input_distribution="uniform", seed=seed,
            )
            np.savez_compressed(
                output_dir / f"{prefix}_{mode}.npz",
                inputs=inputs, outputs=outputs,
            )
            created.append(output_dir / f"{prefix}_{mode}.npz")
            label = f"{prefix}_{mode}"
            val = validate_network(label, outputs, target)

            flag = "  [NEAR-CONSTANT]" if val["near_constant_flag"] else ""
            if val["near_constant_flag"]:
                near_constant.append(label)
            s = val["target_stats"]
            a = val["A_path_node8"]
            b = val["B_path_node9"]
            print(f"  {label}")
            print(f"    target (node {target}): mean={s['mean']:.4f}  std={s['std']:.4f}"
                  f"  min={s['min']:.4f}  max={s['max']:.4f}  frac>0.5={s['frac_gt_0.5']:.4f}{flag}")
            print(f"    A (node 8): mean={a['mean']:.4f}  std={a['std']:.4f}")
            print(f"    B (node 9): mean={b['mean']:.4f}  std={b['std']:.4f}")
            print(f"    mean|a-b|={val['symmetry_mean_abs_diff']:.6f}  "
                  f"max|a-b|={val['symmetry_max_abs_diff']:.6f}"
                  + ("  [A/B STATS MATCH <1e-6: CHECK REWIRING]" if val["AB_stats_match_flag"] else ""))

            if mode == "continuous":
                cmp = compare_to_phase2(prefix2, inputs, outputs, target)
                val["vs_phase2_N2_continuous"] = cmp
                if cmp is None:
                    print("    vs phase 2 N2: phase 2 continuous data not found")
                else:
                    susp = (tt["function_preserved"] and cmp["target_mean_abs_diff"] > 0.05)
                    val["vs_phase2_suspicious_flag"] = susp
                    print(f"    vs phase 2 N2 (continuous, shared inputs={cmp['shared_inputs']}): "
                          f"target mean|diff|={cmp['target_mean_abs_diff']:.6f}  "
                          f"max|diff|={cmp['target_max_abs_diff']:.6f}"
                          + ("  [SUSPICIOUS: >0.05 with function preserved]" if susp else ""))
            validation_records.append(val)

        print(f"    truth table vs phase 2 N2 (discrete rules, 16 corners): "
              f"function_preserved={tt['function_preserved']}"
              + (f"  differing corners={tt['differing_corners']}" if tt["differing_corners"] else ""))
        print(f"      N2        : {''.join(map(str, tt['truth_table_N2']))}")
        print(f"      N2rewired : {''.join(map(str, tt['truth_table_N2rewired']))}")
        print(f"      exact-arithmetic check: preserved={tt['function_preserved_exact_arithmetic']}"
              + (f"  differing={tt['differing_corners_exact_arithmetic']}"
                 if tt["differing_corners_exact_arithmetic"] else ""))
        print(f"      continuous rules at corners: max|N2 - N2rewired|="
              f"{tt['continuous_at_corners_max_abs_diff']:.6f}")

        all_metadata_configs.append({
            "g_type": g_type, "combiner_type": combiner_type, "truth_tables": tt,
        })

    # Save metadata
    metadata = build_metadata(all_metadata_configs)
    with open(output_dir / "phase3_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    created.append(output_dir / "phase3_metadata.json")

    # Save validation
    with open(output_dir / "validation.json", "w") as f:
        json.dump(validation_records, f, indent=2)
    created.append(output_dir / "validation.json")

    print(f"\n{'='*65}")
    print(f"Phase 3 complete. Output: {output_dir}/")
    print(f"  Networks:  {len(all_metadata_configs)} ({len(configs_spec)} configs x N2rewired)")
    print(f"  NPZ files: {len(all_metadata_configs) * 2} (discrete + continuous per network)")
    print(f"  JSON files: {len(all_metadata_configs)} network specs + metadata + validation")
    print(f"{'='*65}\n")

    print("Sanity checks:")
    for (g_type, combiner_type), net in nets.items():
        pa, pb = net.parents[8], net.parents[9]
        ok = pa == A_PARENTS_REWIRED and pb == B_PARENTS_REWIRED
        print(f"  config={g_type}_{combiner_type.lower()}: parents(A)={pa}, parents(B)={pb}, "
              f"target={combiner_type.lower()}(8,9)" + ("" if ok else "  [MISMATCH vs [4,7]/[5,6]]"))
    for m in metadata["networks"]:
        print(f"  {m['G_type']}_{m['combiner_type'].lower()}: function_preserved_from_N2="
              f"{m['function_preserved_from_N2']} -> {m['experimental_role']}")
    if near_constant:
        print(f"  NEAR-CONSTANT targets: {near_constant}")
    else:
        print("  No near-constant targets.")
    print("\nNote: N2rewired is function-preserving vs phase 2 N2 for G=AND only (exhaustive truth "
          "table). For G=XOR the boolean function differs. Continuous Jacobians differ in both cases "
          "due to composition through different upstream L nodes.")

    print("\nCreated files:")
    for p in created:
        print(f"  {p.resolve()}")


if __name__ == "__main__":
    main()
