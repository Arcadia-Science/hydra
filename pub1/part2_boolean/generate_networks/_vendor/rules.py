"""
Adapted from the Arcadia Science boolean-network generator by David Mets (not yet publicly released), commit b2df955.

Boolean rule implementations with discrete and continuous versions.

Each rule type supports:
- Discrete mode: Returns binary {0, 1} outputs
- Continuous mode: Returns sigmoid-relaxed [0, 1] outputs with temperature parameter
"""

from collections.abc import Callable
from typing import Any

import numpy as np


def sigmoid(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Sigmoid activation function with temperature parameter.

    Args:
        x: Input values
        temperature: Controls steepness (lower = steeper, closer to discrete)

    Returns:
        Values in [0, 1]
    """
    # Clip to avoid overflow
    z = np.clip(x / temperature, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


# ==============================================================================
# AND Rule
# ==============================================================================

def and_discrete(inputs: np.ndarray) -> np.ndarray:
    """
    Discrete AND: Output 1 if ALL inputs > 0.5, else 0.

    Args:
        inputs: (n_samples, n_parents) array of parent values

    Returns:
        (n_samples,) binary array
    """
    return np.all(inputs > 0.5, axis=1).astype(np.float32)


def and_continuous(inputs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Continuous AND: Sigmoid-relaxed product.

    Uses product of sigmoids, applied with temperature.

    Args:
        inputs: (n_samples, n_parents) array
        temperature: Relaxation parameter

    Returns:
        (n_samples,) array in [0, 1]
    """
    # Shift inputs to [-3, 3] range for sigmoid
    scaled = (inputs - 0.5) * 6
    # Apply sigmoid to each input with temperature
    sig_inputs = sigmoid(scaled, temperature=temperature)
    # Product
    return np.prod(sig_inputs, axis=1)


# ==============================================================================
# OR Rule
# ==============================================================================

def or_discrete(inputs: np.ndarray) -> np.ndarray:
    """
    Discrete OR: Output 1 if ANY input > 0.5, else 0.

    Args:
        inputs: (n_samples, n_parents) array

    Returns:
        (n_samples,) binary array
    """
    return np.any(inputs > 0.5, axis=1).astype(np.float32)


def or_continuous(inputs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Continuous OR: 1 - product(1 - sigmoid(x_i)).

    Args:
        inputs: (n_samples, n_parents) array
        temperature: Relaxation parameter

    Returns:
        (n_samples,) array in [0, 1]
    """
    scaled = (inputs - 0.5) * 6
    sig_inputs = sigmoid(scaled, temperature=1.0)
    # OR as 1 - product of complements
    prod_complements = np.prod(1 - sig_inputs, axis=1)
    return 1.0 - prod_complements


# ==============================================================================
# XOR Rule
# ==============================================================================

def xor_discrete(inputs: np.ndarray) -> np.ndarray:
    """
    Discrete XOR (parity): Output 1 if ODD number of inputs > 0.5, else 0.

    Args:
        inputs: (n_samples, n_parents) array

    Returns:
        (n_samples,) binary array
    """
    count = np.sum(inputs > 0.5, axis=1)
    return (count % 2).astype(np.float32)


def xor_continuous(inputs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Continuous XOR: Iterative pairwise XOR approximation.

    Uses: XOR(a,b) ≈ a + b - 2*a*b (in [0,1])

    Args:
        inputs: (n_samples, n_parents) array
        temperature: Relaxation parameter

    Returns:
        (n_samples,) array in [0, 1]
    """
    scaled = (inputs - 0.5) * 6
    sig_inputs = sigmoid(scaled, temperature=temperature)

    # Iteratively XOR all inputs
    result = sig_inputs[:, 0]
    for i in range(1, sig_inputs.shape[1]):
        a = result
        b = sig_inputs[:, i]
        # XOR approximation: a + b - 2ab
        result = a + b - 2 * a * b

    return result


# ==============================================================================
# MEAN Rule
# ==============================================================================

def mean_discrete(inputs: np.ndarray) -> np.ndarray:
    """
    Discrete MEAN: Output 1 if mean of inputs > 0.5, else 0.

    Args:
        inputs: (n_samples, n_parents) array of parent values

    Returns:
        (n_samples,) binary array
    """
    return ((inputs[:, 0] + inputs[:, 1]) / 2 > 0.5).astype(np.float32)


def mean_continuous(inputs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Continuous MEAN: Arithmetic mean across parents.

    Args:
        inputs: (n_samples, n_parents) array of parent values
        temperature: Unused; kept for interface consistency

    Returns:
        (n_samples,) array of mean values
    """
    return np.mean(inputs, axis=1).astype(np.float32)


# ==============================================================================
# Rule Registry
# ==============================================================================

class RuleRegistry:
    """Registry mapping rule names to implementation functions."""

    _RULES: dict[str, dict[str, Callable]] = {
        "AND": {
            "discrete": and_discrete,
            "continuous": and_continuous,
        },
        "OR": {
            "discrete": or_discrete,
            "continuous": or_continuous,
        },
        "XOR": {
            "discrete": xor_discrete,
            "continuous": xor_continuous,
        },
        "MEAN": {
            "discrete": mean_discrete,
            "continuous": mean_continuous,
        },
    }

    @classmethod
    def get_rule(cls, rule_type: str, mode: str = "discrete") -> Callable:
        """
        Get rule implementation function.

        Args:
            rule_type: One of "AND", "OR", "XOR", "MEAN"
            mode: Either "discrete" or "continuous"

        Returns:
            Rule function

        Raises:
            ValueError: If rule_type or mode not recognized
        """
        if rule_type not in cls._RULES:
            raise ValueError(
                f"Unknown rule type: {rule_type}. "
                f"Available: {list(cls._RULES.keys())}"
            )
        if mode not in ["discrete", "continuous"]:
            raise ValueError(f"Mode must be 'discrete' or 'continuous', got: {mode}")

        return cls._RULES[rule_type][mode]


def apply_rule(
    rule_spec: dict[str, Any],
    inputs: np.ndarray,
    mode: str = "discrete",
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Apply a rule to inputs.

    Args:
        rule_spec: Dict with 'type'
        inputs: (n_samples, n_parents) array
        mode: "discrete" or "continuous"
        temperature: Temperature for continuous mode

    Returns:
        (n_samples,) array of outputs
    """
    rule_type = rule_spec["type"].upper()
    rule_fn = RuleRegistry.get_rule(rule_type, mode)

    if mode == "discrete":
        return rule_fn(inputs)
    else:
        return rule_fn(inputs, temperature)
