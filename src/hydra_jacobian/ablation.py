"""Ablate single units or pathways and test the predictions of the polytope decomposition.

Canonical source(s) in the original research code:
  - scripts/function_a/single_unit_ablation.py  — single-unit MLP ablation + closed-form prediction tests
  - scripts/function_a/validate_jacobian_pc.py  — polytope-decomposition prediction validation
  - scripts/tier2/stage_n_and_or_backup.py  — pathway ablation for boolean networks

Pub 1 Methods reference: (Part 3) "Single-unit ablation", "Predictions from the polytope decomposition",
  "Routing shift, output change, and dead inputs"; (Part 2) "Pathway ablation".

Status: PORTED (from scripts/function_a/single_unit_ablation.py make_ops, patterns, run_network (ablation, the four
predictions, merges / splits, P, dead fraction, norm ratio); scripts/tier2/stage_n_and_or_backup.py carrier labels;
scripts/tier2/export_fig8_data.py panel_8a "along" labels). Pathway ablation itself is hydra_jacobian.booleannet's `ablate`.

Part 3 (bias-free ReLU, two hidden layers, J(p) = w3^T D2(p) W2 D1(p) W1): a hidden unit is ablated by forcing its
post-activation to 0 in the forward pass; Jacobians are recomputed at the same inputs (vmap + jacrev, float64). An
input's Jacobian has changed if ||J_abl - J||_inf > 1e-12 (Chebyshev; the Pc tolerance). Predictions:
  never-active unit (inactive at every input): no Jacobian changes;
  second-layer unit k: J_abl = J - d2_k w3_k (W2[k, :] D1) W1 at every input (closed form);
  first-layer unit k: every changed input lies in the half-plane W1[k, :] . x > 0;
  polytope-wide response: every intact polytope (Pc class) is entirely changed or entirely unchanged.

Behavior changes vs. the original research code:
  - Weights are passed as numpy matrices (hydra_jacobian.mlp.MLP.weights()), and the masked forward is built for any number
    of hidden layers; the original hard-coded two. The closed-form prediction requires exactly two hidden layers.
  - P after ablation uses hydra_jacobian.modes on live inputs (dead 1e-10, as single_unit_ablation.n_fp); an ablation that
    leaves no live input reports P = 0, as the original.
  - dW uses hydra_jacobian.distances.dw on hydra_jacobian.similarity.sij_values (clipped S_ij; scipy W1); the original used unclipped
    S_ij and mean |sort(a) - sort(b)| for equal sizes (<= 1e-16 apart; port notes, not distributed).
  - Diagnostics of the original that no pub-1 number uses (ring-sweep boundaries, cosine summaries, step-4 pair
    table) are not ported here; the angular sweep belongs to the Part 3 producers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from hydra_jacobian.jacobian import jacobians
from hydra_jacobian.modes import functional_polytopes
from hydra_jacobian.polytopes import PC_EPS, activation_patterns, jacobian_classes
from hydra_jacobian.similarity import unit_jacobians

CHANGE_EPS = PC_EPS  # Chebyshev tolerance for "the Jacobian changed" (pub: 1e-12)
DEAD = 1e-10  # Part 3 dead-input threshold


def _torch_weights(weights: Sequence[np.ndarray]) -> list[torch.Tensor]:
    if len(weights) < 2:
        raise ValueError("need at least one hidden layer and an output layer")
    return [torch.as_tensor(np.asarray(W), dtype=torch.float64) for W in weights]


def hidden_sizes(weights: Sequence[np.ndarray]) -> list[int]:
    return [int(np.asarray(W).shape[0]) for W in weights[:-1]]


def unit_mask(weights: Sequence[np.ndarray], layer: int, unit: int) -> np.ndarray:
    """All-ones mask over the hidden units (layers concatenated) with one unit set to 0. layer is 1-based."""
    sizes = hidden_sizes(weights)
    if not 1 <= layer <= len(sizes) or not 0 <= unit < sizes[layer - 1]:
        raise ValueError(f"no unit {unit} in hidden layer {layer} (sizes {sizes})")
    mask = np.ones(sum(sizes))
    mask[sum(sizes[:layer - 1]) + unit] = 0.0
    return mask


def masked_forward(weights: Sequence[np.ndarray], mask: np.ndarray | None = None) -> Callable[[torch.Tensor], torch.Tensor]:
    """f(x) of a bias-free ReLU MLP with hidden post-activations multiplied by `mask` (float64); scalar output."""
    Ws = _torch_weights(weights)
    sizes = hidden_sizes(weights)
    m = torch.ones(sum(sizes), dtype=torch.float64) if mask is None else torch.as_tensor(mask, dtype=torch.float64)
    if m.shape != (sum(sizes),):
        raise ValueError(f"mask must have {sum(sizes)} entries, got {tuple(m.shape)}")
    bounds = np.cumsum([0, *sizes])

    def f(x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, W in enumerate(Ws[:-1]):
            h = torch.relu(W @ h) * m[bounds[i]:bounds[i + 1]]
        return (Ws[-1] @ h)[0]

    return f


def ablated_jacobians(weights: Sequence[np.ndarray], X: np.ndarray, layer: int | None = None,
                      unit: int | None = None) -> np.ndarray:
    """(N, D) Jacobians of the network with one hidden unit ablated (layer, unit), or intact if both are None."""
    mask = None if layer is None and unit is None else unit_mask(weights, int(layer or 0), int(unit or 0))
    return jacobians(masked_forward(weights, mask), X)[:, 0, :]


def second_layer_prediction(weights: Sequence[np.ndarray], X: np.ndarray, J: np.ndarray, unit: int) -> np.ndarray:
    """Closed-form J_abl for ablating second-layer unit k: J - d2_k w3_k (W2[k, :] D1) W1 (two hidden layers)."""
    if len(weights) != 3:
        raise ValueError("the closed form needs exactly two hidden layers")
    W1, W2, W3 = (np.asarray(W, dtype=np.float64) for W in weights)
    X = np.asarray(X, dtype=np.float64)
    z1 = X @ W1.T
    z2 = np.maximum(z1, 0) @ W2.T
    d1 = (z1 > 0).astype(float)
    d2k = (z2[:, unit] > 0).astype(float)
    return J - (W3[0, unit] * d2k)[:, None] * ((W2[unit][None, :] * d1) @ W1)


def first_layer_halfplane(weights: Sequence[np.ndarray], X: np.ndarray, unit: int) -> np.ndarray:
    """Inputs where first-layer unit k is active: W1[k, :] . x > 0 (bias-free, so a half-plane)."""
    return np.asarray(X, dtype=np.float64) @ np.asarray(weights[0], dtype=np.float64)[unit] > 0


def changed_inputs(J: np.ndarray, J_abl: np.ndarray, eps: float = CHANGE_EPS) -> np.ndarray:
    """||J_abl - J||_inf > eps per input."""
    a, b = np.asarray(J, dtype=np.float64), np.asarray(J_abl, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return np.abs(b - a).reshape(len(a), -1).max(axis=1) > eps


def polytope_wide(changed: np.ndarray, labels: np.ndarray) -> bool:
    """True if every class of `labels` is entirely changed or entirely unchanged."""
    changed, labels = np.asarray(changed, dtype=bool), np.asarray(labels)
    return bool(all(np.unique(changed[labels == c]).size == 1 for c in np.unique(labels)))


def merges_and_splits(labels_before: np.ndarray, labels_after: np.ndarray) -> tuple[int, int]:
    """(merges, splits) between two partitions of the same inputs, as single_unit_ablation:
    splits = intact classes spread over > 1 class after; merges = Pc_before - Pc_after + splits."""
    a, b = np.asarray(labels_before), np.asarray(labels_after)
    splits = int(sum(np.unique(b[a == c]).size > 1 for c in np.unique(a)))
    return int(np.unique(a).size - np.unique(b).size + splits), splits


def _p(J: np.ndarray) -> int:
    U, _ = unit_jacobians(J, dead_threshold=DEAD)
    return functional_polytopes(U).P if len(U) else 0


@dataclass(frozen=True)
class UnitAblation:
    """One single-unit ablation (fields named as single_unit_ablation's ablation_results.csv)."""

    layer: int
    unit: int
    never_active: bool
    n_active_inputs: int
    Pc_before: int  # noqa: N815
    Pc_after: int  # noqa: N815
    n_CP_merges: int  # noqa: N815
    n_CP_splits: int  # noqa: N815
    P_before: int  # noqa: N815
    P_after: int  # noqa: N815
    frac_changed: float
    max_abs_dJ: float  # noqa: N815
    frac_dead: float
    median_norm_ratio: float
    CP_consistency: bool  # noqa: N815
    n_CP_affected: int  # noqa: N815
    prediction: str
    prediction_exact: bool
    max_pred_error: float
    n_changed_outside_halfplane: int


def single_unit_ablations(weights: Sequence[np.ndarray], X: np.ndarray) -> tuple[list[UnitAblation], dict]:
    """Ablate every hidden unit of a bias-free two-hidden-layer ReLU MLP at inputs X and test the four predictions.

    Returns (rows, network info). Info: Pc (Jacobian and activation-pattern counts), P, the minimum absolute pre-activation
    over all inputs and units, and its refinements as in the original (layer 1; layer 2 over inputs with some layer-1 unit
    active, since an input with every layer-1 unit off has layer-2 pre-activations of exactly 0), never-active units.
    """
    X = np.asarray(X, dtype=np.float64)
    sizes = hidden_sizes(weights)
    if len(sizes) != 2:
        raise ValueError("single_unit_ablations needs exactly two hidden layers")
    W1, W2 = (np.asarray(W, dtype=np.float64) for W in weights[:2])
    z1 = X @ W1.T
    z2 = np.maximum(z1, 0) @ W2.T
    pat = activation_patterns(weights, X)
    J = ablated_jacobians(weights, X)
    lab = jacobian_classes(J)
    pc_before = int(lab.max() + 1)
    p_before = _p(J)
    norm_j = np.linalg.norm(J, axis=1)
    live0 = norm_j >= DEAD
    info = {"Pc_jac": pc_before, "Pc_act": int(np.unique(pat, axis=0).shape[0]), "P": p_before,
            "min_abs_preact": float(min(np.abs(z1).min(), np.abs(z2).min())),
            "min_abs_preact_l1": float(np.abs(z1).min()),
            "min_abs_preact_l2_excl_h1_zero": float(np.abs(z2[(z1 > 0).any(axis=1)]).min()),
            "n_inputs_all_l1_off": int((~(z1 > 0).any(axis=1)).sum()),
            "never_active": [int(u) for u in np.flatnonzero(~pat.any(axis=0))],
            "n_dead_intact": int((~live0).sum())}
    rows = []
    for layer, width in ((1, sizes[0]), (2, sizes[1])):
        for k in range(width):
            u = (layer - 1) * sizes[0] + k
            Ja = ablated_jacobians(weights, X, layer, k)
            d_jac = np.abs(Ja - J).max(axis=1)
            changed = d_jac > CHANGE_EPS
            lab_a = jacobian_classes(Ja)
            merges, splits = merges_and_splits(lab, lab_a)
            na = np.linalg.norm(Ja, axis=1)
            n_active = int(pat[:, u].sum())
            outside = 0
            if n_active == 0:
                kind, err = "unchanged", float(d_jac.max())
                exact = bool(d_jac.max() == 0)
            elif layer == 2:
                J_pred = second_layer_prediction(weights, X, J, k)
                e = np.abs(Ja - J_pred).max(axis=1)
                pred_changed = np.abs(J - J_pred).max(axis=1) > CHANGE_EPS
                kind, err = "closed form (fact b)", float(e.max())
                exact = bool(err <= CHANGE_EPS and np.array_equal(changed, pred_changed) and splits == 0)
            else:
                outside = int((changed & ~first_layer_halfplane(weights, X, k)).sum())
                kind, err, exact = "support in half-plane (fact c)", float("nan"), outside == 0
            rows.append(UnitAblation(
                layer=layer, unit=k, never_active=n_active == 0, n_active_inputs=n_active, Pc_before=pc_before,
                Pc_after=int(lab_a.max() + 1), n_CP_merges=merges, n_CP_splits=splits, P_before=p_before,
                P_after=_p(Ja), frac_changed=float(changed.mean()), max_abs_dJ=float(d_jac.max()),
                frac_dead=float((na < DEAD).mean()), median_norm_ratio=float(np.median(na[live0] / norm_j[live0])),
                CP_consistency=polytope_wide(changed, lab), n_CP_affected=int(np.unique(lab[changed]).size),
                prediction=kind, prediction_exact=exact, max_pred_error=err, n_changed_outside_halfplane=outside))
    return rows, info


# ---------------------------------------------------------------- Part 2: pathway ablation labels


def pathway_ablation_value(combiner: str) -> float:
    """Constant that replaces an ablated pathway (pub: 0.5 under MEAN, 0 under OR)."""
    values = {"MEAN": 0.5, "OR": 0.0}
    if combiner.upper() not in values:
        raise ValueError(f"combiner must be MEAN or OR, got {combiner!r}")
    return values[combiner.upper()]


def carrier(a_values: np.ndarray, b_values: np.ndarray) -> np.ndarray:
    """Which pathway carries the output under an OR (max) combiner: "A" if A > B, "B" if B > A, else "tie" (exact)."""
    a, b = np.asarray(a_values, dtype=np.float64), np.asarray(b_values, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("A and B values must have the same shape")
    return np.where(a > b, "A", np.where(b > a, "B", "tie"))


def followed_input(J: np.ndarray, zero_threshold: float = 1e-12) -> np.ndarray:
    """Index of the input the intact Jacobian points along (argmax |J|), -1 where ||J|| < zero_threshold."""
    J = np.asarray(J, dtype=np.float64).reshape(len(J), -1)
    along = np.abs(J).argmax(axis=1)
    along[np.linalg.norm(J, axis=1) < zero_threshold] = -1
    return along
