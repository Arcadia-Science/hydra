"""Partition inputs into classical polytopes (Pc) by Jacobian equivalence and activation pattern.

Canonical source(s) in the original research code:
  - src/functional_polytope.py  — core partitioning (pairwise_similarity, functional_partition, single_linkage_partition, classical_partition_from_relu, redundancy_ratio)
  - src/hydra_jac/redundancy_graph.py:65 classical_labels_from_model  — dominant-usage classical-labels API (61 call sites)
  - scripts/function_a/validate_jacobian_pc.py: label_rows, merge_heights, pc_from_heights, labels_at_eps,
    relu_patterns, contingency  — the Pc used by every Part 1 / Part 3 producer
  - scripts/function_a/single_unit_ablation.py: pc_labels, patterns  — Part 3
  - scripts/tier2/stage_d_pc_epsilon.py: pc_curve  — Part 2 Pc(eps) sweep

Pub 1 Methods reference: "Classical polytopes (Pc)", "Redundancy (R)"; (Part 2) "Polytopes".

Status: PORTED (from scripts/function_a/validate_jacobian_pc.py, scripts/function_a/single_unit_ablation.py,
scripts/tier2/stage_d_pc_epsilon.py; activation patterns as validate_jacobian_pc.relu_patterns).

Methods: two inputs share a classical polytope if their Jacobians agree in every entry to within eps
(Chebyshev distance), chained transitively by single-linkage clustering; Pc is the number of classes;
eps = 1e-12 in float64. Validation: activation patterns (sign of every hidden pre-activation, ties
inactive). R = Pc / P.

Behavior changes vs. the original research code:
  - jacobian_classes finds the classes as connected components of the graph "Chebyshev distance
    <= eps" (scipy cKDTree.query_pairs, p = inf) over the exact-unique Jacobian rows, instead of
    scipy single linkage + fcluster(t = eps, criterion = "distance"). The two are the same partition
    by definition of single linkage; this avoids the O(n^2) distance matrix (SiLU networks have 10,000
    unique rows). pc_curve keeps the linkage merge heights (needed for many eps at once). Both are
    checked against the originals.
  - Class labels are relabelled 0..Pc-1 in order of first appearance; the originals returned
    fcluster's arbitrary ids (1-based in single_unit_ablation, 0-based in validate_jacobian_pc).
  - activation_patterns works from the weight matrices in float64. hydra_jac's
    classical_labels_from_model and functional_polytope.classical_partition_from_relu evaluated the
    model in float32; on all 45 ReLU checkpoints at the 10,000 Part 1 inputs the float32 and float64
    patterns are identical (port notes, not distributed), so no count changes.
  - redundancy_ratio takes the two counts and raises on non-positive values; the original took label
    arrays and returned NaN for substrates without a classical partition (the pub leaves R undefined for
    SiLU; callers do not compute it).
  - Fig 5 / Stage I counted polytopes as distinct unit Jacobian directions rounded to 10 decimals; the
    pub-1 port uses jacobian_classes (the Methods definition). Both give 7 (intact) and 3 (pathway B
    ablated) on AND_mean N2_distinct.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

PC_EPS = 1e-12


def _flat(J: np.ndarray) -> np.ndarray:
    J = np.asarray(J, dtype=np.float64)
    if J.ndim < 2 or J.shape[0] == 0:
        raise ValueError(f"J must have shape (N, ...) with N > 0, got {J.shape}")
    if not np.isfinite(J).all():
        raise ValueError("J contains NaN or inf")
    return J.reshape(J.shape[0], -1)


def first_appearance_labels(labels: np.ndarray) -> np.ndarray:
    """Relabel an integer partition as 0..k-1 in order of first appearance."""
    _, first, inv = np.unique(np.asarray(labels), return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[inv.ravel()]


def jacobian_classes(J: np.ndarray, eps: float = PC_EPS) -> np.ndarray:
    """Classical-polytope labels (N,) from Jacobians: single linkage under Chebyshev distance at eps.

    Exact-duplicate rows are merged first; distinct rows are joined when their Chebyshev distance is
    <= eps, transitively. Labels are 0..Pc-1 in order of first appearance. J: (N, ...) float64, flattened.
    """
    if not eps >= 0.0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    flat = _flat(J)
    uniq, inv = np.unique(flat, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = len(uniq)
    if n == 1:
        return np.zeros(flat.shape[0], dtype=np.int64)
    pairs = cKDTree(uniq).query_pairs(r=eps, p=np.inf, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else \
        coo_matrix((n, n))
    _, comp = connected_components(graph, directed=False)
    return first_appearance_labels(comp[inv])


def pc(J: np.ndarray, eps: float = PC_EPS) -> int:
    """Number of classical polytopes Pc at tolerance eps (pub: eps = 1e-12)."""
    return int(jacobian_classes(J, eps).max() + 1)


def merge_heights(J: np.ndarray) -> tuple[np.ndarray, int]:
    """Single-linkage (Chebyshev) merge heights over the exact-unique Jacobian rows, and their count.

    Pc(eps) = n_unique - #(heights <= eps). Memory is O(n_unique^2).
    """
    uniq = np.unique(_flat(J), axis=0)
    if len(uniq) == 1:
        return np.zeros(0), 1
    return linkage(pdist(uniq, metric="chebyshev"), method="single")[:, 2], len(uniq)


def pc_curve(J: np.ndarray, eps_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Pc at each tolerance (pub: Part 1 logspace(-17, 1, 181); Part 2 logspace(-18, -1, 40))."""
    heights, n_unique = merge_heights(J)
    eps = np.asarray(eps_values, dtype=np.float64)
    if eps.ndim != 1 or eps.size == 0 or (eps < 0).any():
        raise ValueError("eps_values must be a non-empty 1-D array of values >= 0")
    return np.array([n_unique - int(np.sum(heights <= e)) for e in eps], dtype=np.int64)


def activation_patterns(weights: Sequence[np.ndarray], X: np.ndarray) -> np.ndarray:
    """Hidden-unit states of a bias-free ReLU MLP: (N, total_hidden) bool, True where pre-activation > 0.

    weights: [W1, W2, ..., W_out] with W_k of shape (out_k, in_k) (torch nn.Linear layout); the last
    matrix is the output layer and has no units. Ties (pre-activation exactly 0) are inactive, as in
    the pub. Computed in float64.
    """
    if len(weights) < 2:
        raise ValueError("need at least one hidden layer and an output layer")
    h = np.asarray(X, dtype=np.float64)
    if h.ndim != 2:
        raise ValueError(f"X must have shape (N, in_dim), got {h.shape}")
    states = []
    for W in weights[:-1]:
        z = h @ np.asarray(W, dtype=np.float64).T
        states.append(z > 0)
        h = np.maximum(z, 0.0)
    return np.concatenate(states, axis=1)


def pattern_classes(patterns: np.ndarray) -> np.ndarray:
    """Activation-pattern polytope labels (N,): one class per distinct pattern, first-appearance order."""
    p = np.asarray(patterns)
    if p.ndim != 2:
        raise ValueError(f"patterns must have shape (N, n_units), got {p.shape}")
    _, inv = np.unique(p, axis=0, return_inverse=True)
    return first_appearance_labels(inv.ravel())


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True if label arrays a and b define the same partition (bijection between their classes)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    if a.shape != b.shape:
        raise ValueError(f"label arrays differ in length: {a.shape} vs {b.shape}")
    return bool(np.array_equal(first_appearance_labels(a), first_appearance_labels(b)))


def redundancy_ratio(pc_count: int, p_count: int) -> float:
    """R = Pc / P, the average number of distinct pathways per functional polytope (ReLU only)."""
    if pc_count < 1 or p_count < 1:
        raise ValueError(f"Pc and P must be >= 1, got Pc = {pc_count}, P = {p_count}")
    return pc_count / p_count
