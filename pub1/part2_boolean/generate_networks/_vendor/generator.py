"""
Adapted from the Arcadia Science boolean-network generator by David Mets (not yet publicly released), commit b2df955.

Data generation from boolean networks.
"""


import numpy as np

from .network import Network
from .rules import apply_rule


def generate_data(
    network: Network,
    n_samples: int,
    mode: str = "discrete",
    temperature: float = 1.0,
    input_distribution: str = "uniform",
    distribution_params: dict | None = None,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate input-output data from a boolean network.

    Args:
        network: Network specification
        n_samples: Number of samples to generate
        mode: "discrete" for binary outputs, "continuous" for sigmoid-relaxed
        temperature: Temperature parameter for continuous mode (lower = steeper)
        input_distribution: Distribution for input nodes ("uniform": Uniform on [0, 1])
        distribution_params: Unused (kept for the original signature)
        seed: Random seed for reproducibility

    Returns:
        inputs: (n_samples, n) array of node values (inputs only for input nodes)
        outputs: (n_samples, n) array of all node values after computation
    """
    if seed is not None:
        np.random.seed(seed)

    if mode not in ["discrete", "continuous"]:
        raise ValueError(f"mode must be 'discrete' or 'continuous', got: {mode}")

    # Initialize node values
    values = np.zeros((n_samples, network.n), dtype=np.float32)

    # Generate input values
    input_indices = network.input_indices()

    if input_distribution == "uniform":
        for i in input_indices:
            values[:, i] = np.random.uniform(0, 1, n_samples)
    else:
        raise ValueError(
            f"Unknown input_distribution: {input_distribution}. "
            f"Available: uniform"
        )

    # Store input values
    inputs = values.copy()

    # Compute non-input nodes in topological order
    compute_order = network.compute_order()

    for node_idx in compute_order:
        parent_list = network.parents[node_idx]

        # Skip input nodes
        if len(parent_list) == 0:
            continue

        # Get parent values
        parent_values = values[:, parent_list]

        # Apply rule (guaranteed not None since we skipped input nodes)
        rule_spec = network.rules[node_idx]
        assert rule_spec is not None, f"Node {node_idx} has parents but no rule"
        values[:, node_idx] = apply_rule(
            rule_spec, parent_values, mode=mode, temperature=temperature
        )

    outputs = values

    return inputs, outputs
