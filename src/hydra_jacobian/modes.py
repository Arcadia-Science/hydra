"""Count functional polytopes (P) as modes of the distribution of unit Jacobian directions.

Canonical source(s) in the original research code:
  - src/hydra_jac/mode_counting.py  — effective_modes_mass_weighted (K*), Silverman bandwidth
  - src/hydra_jac/sensor_vis.py  — compute_mode_centers, assign_inputs_to_functional_polytopes
  - src/direction_distribution.py  — vonmises_kde, direction field extraction

Pub 1 Methods reference: "Functional polytopes (P)"; (Part 3) "Mode support and mode stability".

Status: PORTED (from src/hydra_jac/mode_counting.py silverman_bandwidth, _grid_and_adjacency (D = 2),
_vmf_log_norm_const, _vmf_kde_density, _persistent_peaks, kde_mode_centers_and_masses, and
src/hydra_jac/sensor_vis.py compute_mode_centers, assign_inputs_to_functional_polytopes).

Methods (all parameters checked against the code; tests/test_cited_checks.py; behavior in tests/test_modes.py): a von Mises kernel at each live
input's unit Jacobian direction, uniform weights; concentration kappa = 1/h^2 with the D-dimensional Silverman
bandwidth h = sigma * [4 / ((D + 2) n_eff)]^(1/(D+4)), h >= 1e-3, sigma = root-mean per-coordinate standard
deviation of the unit vectors, n_eff = N; density on a 720-point equispaced circle grid; peaks by
superlevel-set persistence, discarding peaks with height < 10% or persistence < 15% of the maximum density;
each live input assigned to the surviving peak with the highest cosine; peaks ordered by assigned mass;
P = smallest number of peaks whose cumulative mass reaches 90%; every input then labelled with its nearest
kept peak (including inputs first assigned to a discarded peak).

Behavior changes vs. the original research code:
  - Live inputs only: callers pass the unit vectors from hydra_jacobian.similarity.unit_jacobians (with the
    analysis's dead threshold: 1e-6 Part 1, 1e-10 Part 3). The originals dropped all-NaN rows internally.
    NaN or empty input raises (the original returned h = 1e-3 for an empty input).
  - D = 2 (circle) only. The original also gridded S^2 (Fibonacci lattice) and S^(D-1), D > 3 (random
    points + k-NN graph); no pub-1 P is computed for D != 2.
  - The original's sigma floor (sigma >= 1e-6) is kept; it only matters when all unit vectors coincide.
  - No logging side effect.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import ive

GRID_N = 720
HEIGHT_FRAC = 0.10
PERSISTENCE_FRAC = 0.15
MASS_THRESHOLD = 0.90
MIN_BANDWIDTH = 1e-3
_MIN_SIGMA = 1e-6


def _check_units(U: np.ndarray) -> np.ndarray:
    U = np.asarray(U, dtype=np.float64)
    if U.ndim != 2 or U.shape[0] == 0:
        raise ValueError(f"U must be (n_live, D) with n_live > 0, got {U.shape}")
    if not np.isfinite(U).all():
        raise ValueError("U contains NaN or inf; pass live unit vectors (hydra_jacobian.similarity.unit_jacobians)")
    return U


def _weights(weights: np.ndarray | None, n: int) -> np.ndarray:
    if weights is None:
        return np.full(n, 1.0 / n)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.shape[0] != n or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be n non-negative finite values with a positive sum")
    return w / w.sum()


def silverman_bandwidth(U: np.ndarray, weights: np.ndarray | None = None) -> float:
    """h = sigma * [4 / ((D + 2) n_eff)]^(1/(D+4)), floored at 1e-3.

    sigma = sqrt(mean over coordinates of the weighted variance) of the unit vectors (floored at 1e-6);
    n_eff = 1 / sum(w^2) (= N for uniform weights).
    """
    X = _check_units(U)
    n, d = X.shape
    w = _weights(weights, n)
    mean = w @ X
    var = w @ (X - mean) ** 2
    sigma = max(float(np.sqrt(np.mean(var))), _MIN_SIGMA)
    n_eff = 1.0 / np.sum(w**2)
    h = sigma * (4.0 / ((d + 2) * n_eff)) ** (1.0 / (d + 4))
    return float(max(h, MIN_BANDWIDTH))


def circle_grid(n: int = GRID_N) -> np.ndarray:
    """n equispaced unit vectors at theta = linspace(-pi, pi, n, endpoint=False); (n, 2)."""
    theta = np.linspace(-np.pi, np.pi, n, endpoint=False)
    return np.stack([np.cos(theta), np.sin(theta)], axis=1)


def vmf_density(query: np.ndarray, U: np.ndarray, w: np.ndarray, kappa: float) -> np.ndarray:
    """Weighted von Mises-Fisher kernel mixture density at query points (unit vectors, any D)."""
    d = U.shape[1]
    v = d / 2.0 - 1.0
    log_c = v * np.log(kappa) - (d / 2.0) * np.log(2 * np.pi) - np.log(ive(v, kappa)) - kappa
    log_kernel = kappa * (query @ U.T) + log_c
    max_log = log_kernel.max(axis=1, keepdims=True)
    return np.exp(max_log[:, 0]) * (w[None, :] * np.exp(log_kernel - max_log)).sum(axis=1)


def persistent_peaks(density: np.ndarray, edges: list[tuple[int, int]]) -> list[dict]:
    """Superlevel-set persistence (union-find, highest density first) over a grid graph.

    Returns one {"root", "height", "persistence", "members"} per local maximum; the surviving basin has
    persistence = inf. Grid points are processed in np.argsort(-density) order, as the original.
    """
    n = len(density)
    order = np.argsort(-density)
    parent: dict[int, int] = {}
    height: dict[int, float] = {}
    members: dict[int, list[int]] = {}
    persistence: dict[int, float] = {}
    snapshot: dict[int, list[int]] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adjacency: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    processed = np.zeros(n, dtype=bool)
    for idx in order:
        idx = int(idx)
        processed[idx] = True
        roots = {find(nb) for nb in adjacency[idx] if processed[nb]}
        if not roots:
            parent[idx] = idx
            height[idx] = float(density[idx])
            members[idx] = [idx]
            continue
        ranked = sorted(roots, key=lambda r: -height[r])
        top = ranked[0]
        for r in ranked[1:]:
            persistence[r] = height[r] - float(density[idx])
            snapshot[r] = members.pop(r)
            parent[r] = top
        parent[idx] = top
        members[top].append(idx)
    for r, m in members.items():
        persistence[r] = float("inf")
        snapshot[r] = m
    return [{"root": r, "height": height[r], "persistence": persistence[r], "members": m} for r, m in snapshot.items()]


@dataclass(frozen=True, eq=False)
class Modes:
    """Functional polytopes of one Jacobian field.

    centers: (P, 2) kept peak directions (grid points), by decreasing mass.
    masses: (P,) input mass of each kept peak under the first assignment (to all surviving peaks).
    labels: (n_live,) index into centers of each live input's nearest kept peak (functional polytope labels).
    bandwidth, kappa: h and 1/h^2.
    n_surviving: peaks that cleared the 10% height / 15% persistence cutoffs.
    """

    centers: np.ndarray
    masses: np.ndarray
    labels: np.ndarray
    bandwidth: float
    kappa: float
    n_surviving: int

    @property
    def P(self) -> int:  # noqa: N802  (pub notation)
        return int(len(self.centers))

    @property
    def angles_deg(self) -> np.ndarray:
        """Center directions in degrees, atan2(y, x), in (-180, 180]."""
        return np.degrees(np.arctan2(self.centers[:, 1], self.centers[:, 0]))


def functional_polytopes(
    U: np.ndarray,
    weights: np.ndarray | None = None,
    mass_threshold: float = MASS_THRESHOLD,
    bandwidth: float | None = None,
) -> Modes:
    """P, mode centers, and functional-polytope labels from live unit Jacobians U (n_live, 2).

    Pub Methods "Functional polytopes (P)": weights None (uniform), mass_threshold 0.9, Silverman bandwidth.
    """
    X = _check_units(U)
    n, d = X.shape
    if d != 2:
        raise ValueError(f"only D = 2 (circle) is supported, got D = {d}")
    if not 0.0 < mass_threshold <= 1.0:
        raise ValueError(f"mass_threshold must be in (0, 1], got {mass_threshold}")
    w = _weights(weights, n)
    h = silverman_bandwidth(X, weights) if bandwidth is None else float(bandwidth)
    if not h > 0:
        raise ValueError(f"bandwidth must be > 0, got {h}")
    kappa = 1.0 / h**2
    grid = circle_grid()
    edges = [(i, (i + 1) % GRID_N) for i in range(GRID_N)]
    density = vmf_density(grid, X, w, kappa)
    peaks = persistent_peaks(density, edges)
    max_h = max(p["height"] for p in peaks)
    surviving = [p for p in peaks if p["height"] >= HEIGHT_FRAC * max_h
                 and (np.isinf(p["persistence"]) or p["persistence"] >= PERSISTENCE_FRAC * max_h)]
    centers = np.array([grid[p["root"]] for p in surviving])
    first = np.argmax(X @ centers.T, axis=1)
    mass = np.array([w[first == k].sum() for k in range(len(surviving))])
    order = np.argsort(-mass)
    k = min(int(np.searchsorted(np.cumsum(mass[order]), mass_threshold) + 1), len(surviving))
    kept = order[:k]
    kept_centers = centers[kept]
    labels = np.argmax(X @ kept_centers.T, axis=1).astype(np.int64)
    return Modes(centers=kept_centers, masses=mass[kept], labels=labels, bandwidth=h, kappa=kappa,
                 n_surviving=len(surviving))


def assign_to_centers(U: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Nearest center (max cosine) for each row of U; centers need not be unit length."""
    X = _check_units(U)
    c = np.asarray(centers, dtype=np.float64)
    norms = np.linalg.norm(c, axis=1, keepdims=True)
    if c.ndim != 2 or c.shape[0] == 0 or (norms == 0).any():
        raise ValueError("centers must be (K, D), K > 0, with non-zero rows")
    return np.argmax(X @ (c / norms).T, axis=1).astype(np.int64)
