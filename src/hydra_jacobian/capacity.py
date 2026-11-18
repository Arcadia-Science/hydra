"""Measure field stability across seeds and widths and identify the minimum capacity w*.

Canonical source(s) in the original research code:
  - src/field_stability.py:444 identify_wstar  — canonical w* detection (direction-based)
  - src/field_stability.py  — extract_jacobians, field_stability_across_seeds, field_stability_across_widths
  - src/hydra_jac/metrics.py  — principal_angles, grassmannian_distance, subspace_similarity
  - src/field_stability.py:157 grassmannian_distance  — the distance behind Fig 4e
  - scripts/function_a/remake_grassmannian_relu.py:51 find_wstar  — the Fig 4e w* criterion

Pub 1 Methods reference: "Field stability and minimum capacity (w*)".

Status: PORTED (from src/field_stability.py grassmannian_distance (chordal) and the cross-seed pairing of
field_stability_across_seeds; scripts/function_a/remake_grassmannian_relu.py find_wstar).

w* (pub definition, decided 2026-11-04): the smallest trained width at which, at that width and every larger
trained width, (1) the median over seed pairs of the chordal Grassmannian distance between raw-Jacobian fields
(k = 2) is <= 0.3, AND (2) the mean per-sample direction cosine across seed pairs is >= 0.95. Seeds 0-4 (10 pairs)
evaluated on the shared inputs (hydra_jacobian.jacobian.uniform_inputs(): 10,000 inputs, torch seed 0).

Invariances:
  - per-sample direction cosine: invariant to any positive rescaling of J at each input (direction only).
  - raw-field Grassmannian: the subspace of R^N spanned by the stacked (N, D) Jacobian matrix is invariant to any
    global invertible linear map of the gradients (J -> J A for one invertible A, so also global rotations and
    scalings), but NOT to per-input rescaling (rescaling rows changes the column space).

Behavior changes vs. the original research code:
  - The joint criterion is the default of minimum_capacity. Fig 4e's panel used the Grassmannian alone
    (remake_grassmannian_relu.find_wstar, median); field_stability.identify_wstar used the joint gate with mean
    aggregation. On the Fig 4e data and on the shared inputs every variant gives ReLU 8, SiLU 4.
  - Fig 4e is recomputed on the shared 10,000 torch-seed-0 inputs (was 2,000 inputs, default_rng(999)); w* and the
    plateau claims are unchanged (port notes, not distributed).
  - direction_cosines keeps field_stability.per_sample_cosine's dead-input convention (both zero -> 1, one zero ->
    0) as the default and clips to [-1, 1]; dead_threshold makes "zero" explicit (default 0.0: exact zeros, as the
    original). Counting only inputs live in both seeds would give a ReLU cosine-only w* of 4.
  - grassmannian_distance raises on non-finite input, mismatched shapes, or k < 1 (the original clipped k silently
    to the matrix dimensions; that clipping is kept for k larger than the dimensions). Only the chordal metric is
    ported.
  - unit=True is an option, not used for any pub number (see grassmannian_distance).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

GRASSMANNIAN_THRESHOLD = 0.3
COSINE_THRESHOLD = 0.95


def _rows(J: np.ndarray) -> np.ndarray:
    a = np.asarray(J, dtype=np.float64)
    if a.ndim < 2 or a.shape[0] == 0:
        raise ValueError(f"J must have shape (N, ...) with N > 0, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("J contains NaN or inf")
    return a.reshape(a.shape[0], -1)


def grassmannian_distance(
    J_a: np.ndarray, J_b: np.ndarray, k: int | None = None, unit: bool = False, dead_threshold: float = 1e-6
) -> float:
    """Chordal Grassmannian distance sqrt(k - ||Ua_k^T Ub_k||_F^2) between the top-k left singular subspaces
    (in sample space R^N) of two Jacobian fields evaluated at the same N inputs.

    Args:
        J_a, J_b: (N, D) or (N, out, in) Jacobians at the same inputs; rows are flattened.
        k: subspace dimension, default min(D, 5) (k = 2 for Function A), clipped to min(N, D).
        unit: False (pub): raw Jacobians. True: unit-normalize each row after dropping rows with
            ||J|| < dead_threshold in either field. Not used for the pub: at k = D the unit-field subspace is invariant
            to global rotation and reflection of the direction field, and the 0.3 threshold was calibrated on
            raw-Jacobian distances. (The raw-field subspace is invariant to any global invertible linear map, rotations
            included; the per-sample cosine in the joint criterion is what detects a globally rotated field.)
    Returns:
        Distance in [0, sqrt(k)].
    """
    a, b = _rows(J_a), _rows(J_b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if unit:
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        keep = (na >= dead_threshold) & (nb >= dead_threshold)
        if not keep.any():
            raise ValueError("no row is live in both fields")
        a, b = a[keep] / na[keep, None], b[keep] / nb[keep, None]
    if k is None:
        k = min(a.shape[1], 5)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    k = min(k, a.shape[0], a.shape[1])
    ua, _, _ = np.linalg.svd(a, full_matrices=False)
    ub, _, _ = np.linalg.svd(b, full_matrices=False)
    inner = ua[:, :k].T @ ub[:, :k]
    return float(np.sqrt(max(0.0, k - np.linalg.norm(inner, "fro") ** 2)))


def cross_seed_distances(
    jacobians_by_seed: Mapping[int, np.ndarray], k: int | None = None, unit: bool = False
) -> dict[tuple[int, int], float]:
    """grassmannian_distance for every pair of seeds (sorted seed order, itertools.combinations)."""
    seeds = sorted(jacobians_by_seed)
    if len(seeds) < 2:
        raise ValueError("need at least 2 seeds")
    return {(a, b): grassmannian_distance(jacobians_by_seed[a], jacobians_by_seed[b], k=k, unit=unit)
            for a, b in combinations(seeds, 2)}


def direction_cosines(J_a: np.ndarray, J_b: np.ndarray, dead_threshold: float = 0.0) -> np.ndarray:
    """Per-input cosine between two Jacobian fields at the same inputs, clipped to [-1, 1]; (N,).

    Invariant to positive rescaling of J at each input. Dead inputs (||J|| <= dead_threshold; default exact zeros):
    dead in both -> 1.0 (both report no sensitivity), dead in one -> 0.0 (disagreement), as
    field_stability.per_sample_cosine.
    """
    a, b = _rows(J_a), _rows(J_b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    dead_a, dead_b = na <= dead_threshold, nb <= dead_threshold
    out = np.zeros(a.shape[0])
    live = ~dead_a & ~dead_b
    out[live] = np.clip(np.einsum("ij,ij->i", a[live], b[live]) / (na[live] * nb[live]), -1.0, 1.0)
    out[dead_a & dead_b] = 1.0
    return out


def cross_seed_cosines(jacobians_by_seed: Mapping[int, np.ndarray]) -> dict[tuple[int, int], float]:
    """Mean direction_cosines for every pair of seeds (sorted seed order)."""
    seeds = sorted(jacobians_by_seed)
    if len(seeds) < 2:
        raise ValueError("need at least 2 seeds")
    return {(a, b): float(direction_cosines(jacobians_by_seed[a], jacobians_by_seed[b]).mean())
            for a, b in combinations(seeds, 2)}


def field_stability(
    fields_by_width: Mapping[int, Mapping[int, np.ndarray]], k: int | None = None, unit: bool = False
) -> tuple[dict[int, list[float]], dict[int, list[float]]]:
    """Per width, the cross-seed Grassmannian distances and mean direction cosines (one value per seed pair).

    fields_by_width: {width: {seed: J}} with every network evaluated at the same inputs.
    """
    grass, cos = {}, {}
    for w in sorted(fields_by_width):
        grass[w] = list(cross_seed_distances(fields_by_width[w], k=k, unit=unit).values())
        cos[w] = list(cross_seed_cosines(fields_by_width[w]).values())
    return grass, cos


def _check_by_width(values_by_width: Mapping[int, Sequence[float]], name: str) -> dict[int, np.ndarray]:
    if not values_by_width:
        raise ValueError(f"{name} is empty")
    out = {}
    for w, v in values_by_width.items():
        d = np.asarray(v, dtype=np.float64)
        if d.size == 0 or not np.isfinite(d).all():
            raise ValueError(f"{name}, width {w}: values must be a non-empty finite array")
        out[w] = d
    return out


def minimum_capacity(
    grassmannian_by_width: Mapping[int, Sequence[float]] | None,
    cosine_by_width: Mapping[int, Sequence[float]] | None = None,
    criterion: str = "joint",
    grassmannian_threshold: float = GRASSMANNIAN_THRESHOLD,
    cosine_threshold: float = COSINE_THRESHOLD,
    statistic: str = "median",
) -> int | None:
    """w*: the smallest width at which the criterion holds at that width and at every larger width present.

    criterion "joint" (pub default): statistic(Grassmannian) <= grassmannian_threshold AND mean(cosine) >=
    cosine_threshold. "grassmannian" or "cosine": that metric alone (Fig 4e's panel used "grassmannian" with
    statistic "median"). statistic: "median" (pub) or "mean" aggregation of the Grassmannian over seed pairs; the
    cosine is always the mean over pairs. Returns None if no width qualifies.
    """
    if criterion not in ("joint", "grassmannian", "cosine"):
        raise ValueError(f"criterion must be 'joint', 'grassmannian', or 'cosine', got {criterion!r}")
    if statistic not in ("median", "mean"):
        raise ValueError(f"statistic must be 'median' or 'mean', got {statistic!r}")
    stat = np.median if statistic == "median" else np.mean
    checks: list[dict[int, bool]] = []
    widths: set[int] | None = None
    if criterion in ("joint", "grassmannian"):
        if grassmannian_by_width is None:
            raise ValueError(f"criterion {criterion!r} needs grassmannian_by_width")
        g = _check_by_width(grassmannian_by_width, "grassmannian_by_width")
        checks.append({w: bool(stat(d) <= grassmannian_threshold) for w, d in g.items()})
        widths = set(g)
    if criterion in ("joint", "cosine"):
        if cosine_by_width is None:
            raise ValueError(f"criterion {criterion!r} needs cosine_by_width")
        c = _check_by_width(cosine_by_width, "cosine_by_width")
        checks.append({w: bool(np.mean(d) >= cosine_threshold) for w, d in c.items()})
        if widths is not None and widths != set(c):
            raise ValueError("grassmannian_by_width and cosine_by_width cover different widths")
        widths = set(c)
    assert widths is not None
    order = sorted(widths)
    ok = {w: all(ch[w] for ch in checks) for w in order}
    for i, w in enumerate(order):
        if all(ok[x] for x in order[i:]):
            return w
    return None
