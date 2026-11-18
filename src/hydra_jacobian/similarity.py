"""Compute pairwise Jacobian similarity S_ij and matched-input S_ij between two systems.

Canonical source(s) in the original research code:
  - src/functional_polytope.py:85 pairwise_similarity  — canonical pairwise Sij
  - scripts/tier2/export_fig7_data.py:69 matched_cos  — net-new canonical home for matched_sij (also in stage_n_and_or_backup.py:98, byte-near-identical)

Pub 1 Methods reference: "Pairwise Jacobian similarity (S_ij)".

Status: PORTED (from src/functional_polytope.py unit_jacobians + pairwise_similarity;
scripts/tier2/export_fig7_data.py matched_cos).

Behavior changes vs. the original research code:
  - matched_sij uses the exact cosine with no epsilon in the denominator, matching
    export_fig7_data.matched_cos. stage_n_and_or_backup.matched_cos added 1e-16. Rows with
    ||J|| < dead_threshold return NaN before any division, so a denominator epsilon is
    unnecessary, and it biases small-but-live Jacobians (both = [1e-9, 0] gave ~0.0099, not 1).
  - matched_sij returns NaN at dead rows. The stage_n_and_or_backup.py copy returned 0.0, and
    the export_fig7_data.py copy returned NaN with a numpy warning; this version gives NaN with
    no warning.
  - matched_sij flattens matrix Jacobians (N, out, in). The stage_n copy raised a ValueError
    on them.
  - unit_jacobians drops dead rows and returns a live mask. The original kept them in place
    as all-NaN rows.
  - pairwise_sij never sees dead rows, so the original pairwise_similarity convention
    (dead vs. dead = +1, dead vs. live = -1) is intentionally not carried over.
  - All functions cast inputs to float64. Both matched_cos copies kept the input dtype.
  - pairwise_sij, sij_values, and matched_sij clip to [-1, 1]. pairwise_similarity clipped too,
    but the floor originals (stage_f_pwl_noise_floor, stage_m_xor_grouping,
    single_unit_ablation) and export_fig7_data.matched_cos did not: two parallel Jacobians can
    give 1 + 2.2e-16, which now becomes exactly 1.0.
"""

from __future__ import annotations

import numpy as np

# Rows per block in the chunked sij_values path, and the n above which it is used.
_CHUNK_ROWS = 512
_MAX_DENSE = 4_000


def _flatten(J: np.ndarray) -> np.ndarray:
    J = np.asarray(J, dtype=np.float64)
    if J.ndim < 2:
        raise ValueError(f"Jacobians must have shape (N, ...), got {J.shape}")
    return J.reshape(J.shape[0], -1)


def unit_jacobians(J: np.ndarray, dead_threshold: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Flatten and L2-normalize a batch of Jacobians, excluding dead inputs.

    Args:
        J: (N, D) or (N, out_dim, in_dim) Jacobians; any trailing shape is flattened.
        dead_threshold: inputs with ||J|| < dead_threshold have no direction and are
            excluded. The pub uses 1e-6 for the Part 1 MLPs and 1e-10 for the Part 2
            boolean networks and the Part 3 dead-input counts, so callers must pass it
            explicitly when it matters.

    Returns:
        (U, live_mask): U is (n_live, D) unit vectors of the live inputs, in input order;
        live_mask is (N,) bool. Dead inputs are dropped from U, never zeroed.
    """
    flat = _flatten(J)
    norms = np.linalg.norm(flat, axis=1)
    live = norms >= dead_threshold
    return flat[live] / norms[live, None], live


def pairwise_sij(U: np.ndarray) -> np.ndarray:
    """(n, n) cosine matrix S_ij of unit vectors, clipped to [-1, 1].

    Memory is n^2 float64: n = 10,000 is ~800 MB. Prefer sij_values for large n.
    """
    U = np.asarray(U, dtype=np.float64)
    return np.clip(U @ U.T, -1.0, 1.0)


def sij_values(U: np.ndarray) -> np.ndarray:
    """Condensed upper-triangle S_ij values (k = 1), length n(n-1)/2. This is what dW consumes.

    Order matches U[np.triu_indices(n, 1)] of pairwise_sij(U). n = 2,000 gives 1,999,000
    values (fine). For n > 4,000 the values are computed in row blocks without
    materializing the full (n, n) matrix.
    """
    U = np.asarray(U, dtype=np.float64)
    n = U.shape[0]
    if n <= _MAX_DENSE:
        return pairwise_sij(U)[np.triu_indices(n, 1)]
    out = np.empty(n * (n - 1) // 2, dtype=np.float64)
    pos = 0
    for i0 in range(0, n, _CHUNK_ROWS):
        i1 = min(i0 + _CHUNK_ROWS, n)
        block = np.clip(U[i0:i1] @ U[i0:].T, -1.0, 1.0)
        for r in range(i1 - i0):
            row = block[r, r + 1:]
            out[pos:pos + row.size] = row
            pos += row.size
    return out


def matched_sij(J_a: np.ndarray, J_b: np.ndarray, dead_threshold: float = 1e-6) -> np.ndarray:
    """Per-input cosine between two systems' Jacobians evaluated at the same inputs.

    Args:
        J_a, J_b: Jacobians of the same shape, (N, D) or (N, out_dim, in_dim); flattened.
        dead_threshold: rows where either ||J_a|| or ||J_b|| is below this are NaN.
            See unit_jacobians for the values the pub uses.

    Returns:
        (N,) cosines in [-1, 1], NaN where either Jacobian is dead. Live rows are computed as
        sum(J_a * J_b) / (||J_a|| ||J_b||) with no epsilon, as in export_fig7_data.matched_cos,
        then clipped to [-1, 1].
    """
    a, b = _flatten(J_a), _flatten(J_b)
    if a.shape != b.shape:
        raise ValueError(f"J_a and J_b must have the same shape, got {a.shape} and {b.shape}")
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    live = (na >= dead_threshold) & (nb >= dead_threshold)
    out = np.full(a.shape[0], np.nan)
    cos = np.einsum("ij,ij->i", a[live], b[live]) / (na[live] * nb[live])
    out[live] = np.clip(cos, -1.0, 1.0)
    return out
