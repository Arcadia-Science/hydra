"""Compare S_ij distributions with the Wasserstein-1 distance dW and its sampling floor.

Canonical source(s) in the original research code:
  - src/hydra_jac/distances.py:16  — canonical dW wrapper (scipy.stats.wasserstein_distance)
  - scripts/tier2/stage_f_pwl_noise_floor.py:main  — canonical template for sampling_floor (net-new home)
  - scripts/tier2/stage_m_xor_grouping.py:main  — three-input XOR floor (same statistic, dim 7)
  - scripts/function_a/single_unit_ablation.py:floor_p95  — Part 3 per-network floors

Pub 1 Methods reference: "S_ij, dW, and the sampling floor" (Part 2);
  "Routing shift, output change, and dead inputs" (Part 3).

Status: PORTED (from src/hydra_jac/distances.py wasserstein_distance; the floor statistic and
draw schemes of scripts/tier2/stage_f_pwl_noise_floor.py, scripts/tier2/stage_m_xor_grouping.py,
and scripts/function_a/single_unit_ablation.py).

The floor statistic, common to all three originals: dW for every unordered pair of draws
(C(20, 2) = 190), then the 95th percentile with numpy's default linear interpolation
(np.percentile(d, 95), computed here as the identical np.quantile(d, 0.95, method="linear")).
Systems and Jacobians are outside this module: callers build one sij_values array per draw
(hydra_jacobian.similarity.unit_jacobians with the right dead_threshold, then sij_values).

Behavior changes vs. the original research code:
  - dw always calls scipy.stats.wasserstein_distance. single_unit_ablation.floor_p95 used
    mean(|sort(a) - sort(b)|) when the two draws had equal size; the two are mathematically
    identical and differed by at most 8.7e-19 in testing.
  - dw raises ValueError on an empty input (single_unit_ablation returned NaN; scipy raised a
    generic error) and on NaN input (scipy and the hydra/ wrapper returned NaN). The message
    names the argument. sampling_floor raises on an empty or NaN draw and names its index.
  - S_ij values come from hydra_jacobian.similarity.sij_values, which clips to [-1, 1]. The floor
    originals did not clip, so values like 1 + 2.2e-16 are now exactly 1.0.
  - stage_m_xor_grouping asserted that no row was dead rather than dropping dead rows; the new
    pipeline drops them via unit_jacobians. No effect on Stage M's network (it has no dead rows).
  - dw_ratio raises at floor <= 0 or non-finite floor; the originals divided directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.stats import wasserstein_distance as _scipy_w1


def _check_values(x: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    if np.isnan(a).any():
        raise ValueError(f"{name} contains NaN ({int(np.isnan(a).sum())} values)")
    return a


def dw(values_a: np.ndarray, values_b: np.ndarray) -> float:
    """Wasserstein-1 distance between two 1-D empirical distributions (e.g. two sij_values).

    Exact, sample-based: float(scipy.stats.wasserstein_distance(values_a, values_b)), as the
    hydra/ wrapper. Raises ValueError if either input is empty or contains NaN; filter dead rows
    upstream with hydra_jacobian.similarity.unit_jacobians.
    """
    a = _check_values(values_a, "values_a")
    b = _check_values(values_b, "values_b")
    return float(_scipy_w1(a, b))


@dataclass(frozen=True, eq=False)
class FloorResult:
    """Sampling floor of dW for one system.

    floor: the `quantile` quantile of pair_dws.
    pair_dws: dW for every unordered pair of draws, in itertools.combinations order; length C(k, 2).
    n_draws: k, the number of independent draws.
    quantile: the quantile used (0.95 in the pub).
    """

    floor: float
    pair_dws: np.ndarray
    n_draws: int
    quantile: float


def sampling_floor(value_draws: Sequence[np.ndarray], quantile: float = 0.95) -> FloorResult:
    """Sampling floor: the `quantile` quantile of dW over all pairs of independent draws.

    Args:
        value_draws: one 1-D S_ij-value array per independent input draw from the SAME system
            (pub: 20 draws of 2,000 inputs, so 190 pairs).
        quantile: in [0, 1]. Linear interpolation (numpy default), as np.percentile(d, 95) in
            the originals.

    Raises:
        ValueError: fewer than 2 draws, quantile outside [0, 1], or a draw that is empty or
            contains NaN (the message gives the draw index).
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    draws = []
    for i, v in enumerate(value_draws):
        try:
            draws.append(_check_values(v, f"value_draws[{i}]"))
        except ValueError as e:
            raise ValueError(f"draw {i}: {e}") from None
    k = len(draws)
    if k < 2:
        raise ValueError(f"need at least 2 draws, got {k}")
    pair_dws = np.array([float(_scipy_w1(draws[i], draws[j])) for i, j in combinations(range(k), 2)])
    floor = float(np.quantile(pair_dws, quantile, method="linear"))
    return FloorResult(floor=floor, pair_dws=pair_dws, n_draws=k, quantile=float(quantile))


def sampling_floor_sorted(sorted_draws: Sequence[np.ndarray], quantile: float = 0.95) -> FloorResult:
    """sampling_floor for equal-size draws that are already sorted ascending.

    For two empirical distributions of the same size n, W1 is mean(|sort(a) - sort(b)|), so each draw is sorted once
    instead of once per pair (scipy sorts both arrays on every call). Same pairs, order, and quantile as
    sampling_floor; the two agree to about 1e-17 (summation order) (tests/test_distances.py). Ported from the
    fast_floor of the Part 3 per-ablation floor revision; single_unit_ablation.floor_p95 used the same shortcut.

    Args:
        sorted_draws: one 1-D S_ij-value array per draw, each sorted ascending, all the same size (e.g. np.sort of
            sij_values, with no dead inputs dropped unevenly between draws).
        quantile: as sampling_floor.

    Raises:
        ValueError: as sampling_floor, plus draws of different sizes or a draw that is not sorted ascending.
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")
    draws = []
    for i, v in enumerate(sorted_draws):
        try:
            a = _check_values(v, f"sorted_draws[{i}]")
        except ValueError as e:
            raise ValueError(f"draw {i}: {e}") from None
        if np.any(a[1:] < a[:-1]):
            raise ValueError(f"draw {i} is not sorted ascending")
        draws.append(a)
    k = len(draws)
    if k < 2:
        raise ValueError(f"need at least 2 draws, got {k}")
    sizes = {a.size for a in draws}
    if len(sizes) != 1:
        raise ValueError(f"draws differ in size ({sorted(sizes)}); use sampling_floor")
    pair_dws = np.array([float(np.mean(np.abs(draws[i] - draws[j]))) for i, j in combinations(range(k), 2)])
    floor = float(np.quantile(pair_dws, quantile, method="linear"))
    return FloorResult(floor=floor, pair_dws=pair_dws, n_draws=k, quantile=float(quantile))


def dw_ratio(dw_value: float, floor: float) -> float:
    """dW as a multiple of the sampling floor: dw_value / floor (how the pub reports dW).

    Raises ValueError if floor is 0, negative, or not finite.
    """
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"floor must be finite and > 0, got {floor}")
    return float(dw_value) / float(floor)


def boolean_input_draws(
    n_draws: int = 20, n_inputs: int = 2000, dim: int = 8, seed: int = 42
) -> list[np.ndarray]:
    """Independent input draws for the Part 2 boolean-network floors.

    Reproduces stage_f_pwl_noise_floor (dim 8) and stage_m_xor_grouping (dim 7) exactly:
    np.random.SeedSequence(seed).spawn(n_draws), then for each child
    np.random.default_rng(child).uniform(0.0, 1.0, (n_inputs, dim)), float64. dim counts all
    network inputs (noise inputs included); causal columns are selected after differentiation.

    Pub 1 Methods: "S_ij, dW, and the sampling floor".
    """
    children = np.random.SeedSequence(seed).spawn(n_draws)
    return [np.random.default_rng(c).uniform(0.0, 1.0, (n_inputs, dim)).astype(np.float64) for c in children]


def mlp_input_draws(n_draws: int = 20, n_inputs: int = 2000, base_seed: int = 60000) -> list[np.ndarray]:
    """Independent input draws for the Part 3 per-network MLP floors (2-D inputs).

    Reproduces single_unit_ablation.floor_p95 exactly: for r in range(n_draws),
    torch.Generator().manual_seed(base_seed + r), then
    torch.rand(n_inputs, 2, generator=g, dtype=torch.float64) * 2.0 - 1.0 (U[-1, 1)),
    returned as float64 numpy arrays.

    Pub 1 Methods: "Routing shift, output change, and dead inputs". Uses
    hydra_jacobian.jacobian.uniform_inputs, the same scheme as the Part 1 inputs.
    """
    from hydra_jacobian.jacobian import uniform_inputs

    return [uniform_inputs(n_inputs, 2, base_seed + r) for r in range(n_draws)]
