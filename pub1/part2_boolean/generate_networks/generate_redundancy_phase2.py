"""
Network generation for hydra pub 1, built on the Arcadia Science boolean-network generator by David Mets.

Generate Phase 2 redundancy dataset: shared-upstream-divergent-processing networks.

Builds 12 networks: 2 gate types (XOR, AND) x 2 combiner types (OR, MEAN) x 3 variants:

  N1_shared  (n=13): shared upstream nodes L0-L3, single A path to target
  N1_minimal (n=9):  direct inputs -> G (no upstream processing)
  N2         (n=15): shared upstream L0-L3, A and B paths through different L pairs,
                     merged by combiner

Topology summary:
  N1_shared:  inputs 0-3, L0=G(0,1) L1=G(2,3) L2=G(0,1,2) L3=G(1,2,3),
              A=G(L0,L1), noise 9-12, target=8
  N1_minimal: inputs 0-3, A=G(0,1,2,3), noise 5-8, target=4
  N2:         inputs 0-3, L0-L3 same as above,
              A=G(L0,L1), B=G(L2,L3), combiner=combiner(A,B),
              noise 11-14, target=10

10000 samples, uniform inputs, seed=42, discrete and continuous modes.
Output: <outputs>/pub1/networks/redundancy_phase2/
"""

import json

import numpy as np

from pub1.part2_boolean.generate_networks import networks_dir
from pub1.part2_boolean.generate_networks._vendor.generator import generate_data
from pub1.part2_boolean.generate_networks._vendor.network import Network

# ---------------------------------------------------------------------------
# Network constructors
# ---------------------------------------------------------------------------

def build_N1_shared(g_type: str) -> tuple[Network, int]:  # noqa: N802 (network names N1, N2)
    """
    Shared-upstream single-path control (n=13).

    Nodes:
      0,1,2,3 — inputs
      4       — G(0,1)     L0
      5       — G(2,3)     L1
      6       — G(0,1,2)   L2  (present, unused downstream)
      7       — G(1,2,3)   L3  (present, unused downstream)
      8       — G(4,5)     A path (target)
      9-12    — noise inputs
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
        [4, 5],      # 8 A path — target
        [],          # 9 noise
        [],          # 10 noise
        [],          # 11 noise
        [],          # 12 noise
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
        None,
        None,
        None,
        None,
    ]
    return Network(n=13, parents=parents, rules=rules), 8


def build_N1_minimal(g_type: str) -> tuple[Network, int]:  # noqa: N802 (network names N1, N2)
    """
    Minimal single-path control (n=9): direct inputs -> G, no upstream processing.

    Nodes:
      0,1,2,3 — inputs
      4       — G(0,1,2,3)  A path (target)
      5-8     — noise inputs
    """
    parents = [
        [],             # 0 input
        [],             # 1 input
        [],             # 2 input
        [],             # 3 input
        [0, 1, 2, 3],  # 4 A path — target
        [],             # 5 noise
        [],             # 6 noise
        [],             # 7 noise
        [],             # 8 noise
    ]
    rules = [
        None,
        None,
        None,
        None,
        {"type": g_type},
        None,
        None,
        None,
        None,
    ]
    return Network(n=9, parents=parents, rules=rules), 4


def build_N2(g_type: str, combiner_type: str) -> tuple[Network, int]:  # noqa: N802 (network names N1, N2)
    """
    Redundant shared-upstream network (n=15).

    Nodes:
      0,1,2,3 — inputs
      4       — G(0,1)     L0
      5       — G(2,3)     L1
      6       — G(0,1,2)   L2
      7       — G(1,2,3)   L3
      8       — G(4,5)     A path  (L0, L1)
      9       — G(6,7)     B path  (L2, L3)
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
        [4, 5],      # 8 A path
        [6, 7],      # 9 B path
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
# Metadata
# ---------------------------------------------------------------------------

def build_metadata(configs: list[dict]) -> dict:
    networks = []
    for cfg in configs:
        entry = {
            "G_type": cfg["g_type"],
            "combiner_type": cfg["combiner_type"],
            "variant": cfg["variant"],
            "n_nodes": cfg["n_nodes"],
            "target_node": cfg["target_node"],
        }
        if cfg["variant"] in ("N1shared", "N2"):
            entry["layer1_nodes"] = [4, 5, 6, 7]
        if cfg["variant"] == "N2":
            entry["A_path_node"] = 8
            entry["B_path_node"] = 9
            entry["A_upstream_leaves"] = [0, 1, 2, 3]
            entry["B_upstream_leaves"] = [0, 1, 2, 3]
            entry["shared_inputs"] = [0, 1, 2, 3]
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


def validate_network(
    label: str,
    outputs: np.ndarray,
    target_node: int,
    is_n2: bool,
) -> dict:
    target_vals = outputs[:, target_node]
    stats = compute_stats(target_vals)
    result = {
        "label": label,
        "target_node": target_node,
        "target_stats": stats,
        "near_constant_flag": stats["std"] < 0.05,
    }
    if is_n2:
        a = outputs[:, 8]
        b = outputs[:, 9]
        abs_diff = np.abs(a - b)
        result["A_path_node8"] = compute_stats(a)
        result["B_path_node9"] = compute_stats(b)
        result["symmetry_mean_abs_diff"] = float(np.mean(abs_diff))
        result["symmetry_max_abs_diff"] = float(np.max(abs_diff))
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    output_dir = networks_dir("redundancy_phase2")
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

    # Cross-variant summary: keyed by (g_type, combiner) -> {variant -> {mode -> stats}}
    cross_variant: dict = {}

    for g_type, combiner_type in configs_spec:
        combiner_lower = combiner_type.lower()
        config_key = f"{g_type}_{combiner_lower}"
        cross_variant[config_key] = {}

        print(f"\n{'='*65}")
        print(f"Config: G={g_type}, combiner={combiner_type}")
        print(f"{'='*65}")

        # ---- N1_shared ------------------------------------------------
        net, target = build_N1_shared(g_type)
        variant = "N1shared"
        prefix = f"phase2_{g_type}_{combiner_lower}_{variant}"
        net.to_json(output_dir / f"{prefix}.json")
        cross_variant[config_key][variant] = {}

        for mode in ("discrete", "continuous"):
            inputs, outputs = generate_data(
                net, n_samples=n_samples, mode=mode,
                input_distribution="uniform", seed=seed,
            )
            np.savez_compressed(
                output_dir / f"{prefix}_{mode}.npz",
                inputs=inputs, outputs=outputs,
            )
            label = f"{prefix}_{mode}"
            val = validate_network(label, outputs, target, is_n2=False)
            validation_records.append(val)
            cross_variant[config_key][variant][mode] = val["target_stats"]

            flag = "  [NEAR-CONSTANT]" if val["near_constant_flag"] else ""
            s = val["target_stats"]
            print(f"  {label}")
            print(f"    target (node {target}): mean={s['mean']:.4f}  std={s['std']:.4f}"
                  f"  min={s['min']:.4f}  max={s['max']:.4f}  frac>0.5={s['frac_gt_0.5']:.4f}{flag}")

        all_metadata_configs.append({
            "g_type": g_type, "combiner_type": combiner_type,
            "variant": variant, "n_nodes": net.n, "target_node": target,
        })

        # ---- N1_minimal -----------------------------------------------
        net, target = build_N1_minimal(g_type)
        variant = "N1minimal"
        prefix = f"phase2_{g_type}_{combiner_lower}_{variant}"
        net.to_json(output_dir / f"{prefix}.json")
        cross_variant[config_key][variant] = {}

        for mode in ("discrete", "continuous"):
            inputs, outputs = generate_data(
                net, n_samples=n_samples, mode=mode,
                input_distribution="uniform", seed=seed,
            )
            np.savez_compressed(
                output_dir / f"{prefix}_{mode}.npz",
                inputs=inputs, outputs=outputs,
            )
            label = f"{prefix}_{mode}"
            val = validate_network(label, outputs, target, is_n2=False)
            validation_records.append(val)
            cross_variant[config_key][variant][mode] = val["target_stats"]

            flag = "  [NEAR-CONSTANT]" if val["near_constant_flag"] else ""
            s = val["target_stats"]
            print(f"  {label}")
            print(f"    target (node {target}): mean={s['mean']:.4f}  std={s['std']:.4f}"
                  f"  min={s['min']:.4f}  max={s['max']:.4f}  frac>0.5={s['frac_gt_0.5']:.4f}{flag}")

        all_metadata_configs.append({
            "g_type": g_type, "combiner_type": combiner_type,
            "variant": variant, "n_nodes": net.n, "target_node": target,
        })

        # ---- N2 -------------------------------------------------------
        net, target = build_N2(g_type, combiner_type)
        variant = "N2"
        prefix = f"phase2_{g_type}_{combiner_lower}_{variant}"
        net.to_json(output_dir / f"{prefix}.json")
        cross_variant[config_key][variant] = {}

        for mode in ("discrete", "continuous"):
            inputs, outputs = generate_data(
                net, n_samples=n_samples, mode=mode,
                input_distribution="uniform", seed=seed,
            )
            np.savez_compressed(
                output_dir / f"{prefix}_{mode}.npz",
                inputs=inputs, outputs=outputs,
            )
            label = f"{prefix}_{mode}"
            val = validate_network(label, outputs, target, is_n2=True)
            validation_records.append(val)
            cross_variant[config_key][variant][mode] = val["target_stats"]

            flag = "  [NEAR-CONSTANT]" if val["near_constant_flag"] else ""
            s = val["target_stats"]
            a = val["A_path_node8"]
            b = val["B_path_node9"]
            print(f"  {label}")
            print(f"    target (node {target}): mean={s['mean']:.4f}  std={s['std']:.4f}"
                  f"  min={s['min']:.4f}  max={s['max']:.4f}  frac>0.5={s['frac_gt_0.5']:.4f}{flag}")
            print(f"    A (node 8): mean={a['mean']:.4f}  std={a['std']:.4f}")
            print(f"    B (node 9): mean={b['mean']:.4f}  std={b['std']:.4f}")
            print(f"    mean|a-b|={val['symmetry_mean_abs_diff']:.6f}  "
                  f"max|a-b|={val['symmetry_max_abs_diff']:.6f}")

        all_metadata_configs.append({
            "g_type": g_type, "combiner_type": combiner_type,
            "variant": variant, "n_nodes": net.n, "target_node": target,
        })

    # Cross-variant comparison tables
    print(f"\n{'='*65}")
    print("CROSS-VARIANT COMPARISON (target node stats)")
    print(f"{'='*65}")
    for config_key, variants in cross_variant.items():
        print(f"\n  Config: {config_key}")
        header = f"  {'variant':<12} {'mode':<12} {'mean':>7} {'std':>7} {'frac>0.5':>9}"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for variant in ("N1shared", "N1minimal", "N2"):
            for mode in ("discrete", "continuous"):
                s = variants[variant][mode]
                print(f"  {variant:<12} {mode:<12} {s['mean']:>7.4f} {s['std']:>7.4f} {s['frac_gt_0.5']:>9.4f}")

    # Save metadata
    metadata = build_metadata(all_metadata_configs)
    with open(output_dir / "phase2_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Save validation
    with open(output_dir / "validation.json", "w") as f:
        json.dump(validation_records, f, indent=2)

    # Save cross-variant summary
    with open(output_dir / "cross_variant_summary.json", "w") as f:
        json.dump(cross_variant, f, indent=2)

    print(f"\n{'='*65}")
    print(f"Phase 2 complete. Output: {output_dir}/")
    print(f"  Networks:  {len(all_metadata_configs)}")
    print(f"  NPZ files: {len(all_metadata_configs) * 2}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
