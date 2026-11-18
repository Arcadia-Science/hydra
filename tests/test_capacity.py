"""Tests for hydra_jacobian.capacity."""

from pathlib import Path

import numpy as np
import pytest

from hydra_jacobian import capacity as cap
from hydra_jacobian.jacobian import model_jacobians

from ._nets import BiasFreeMLP

ATOL = 1e-12
FIX = Path(__file__).parent / "fixtures"
SEEDS = [0, 1, 2, 3, 4]
FIG4E_WIDTHS = [2, 4, 6, 8, 10, 12, 16, 24]
# A field whose Jacobian matrix is numerically rank-deficient (sigma_min / sigma_max below RANK_TOL) has a top-2
# subspace whose second direction is set by rounding, so its Grassmannian distance differs across platforms (BLAS, CPU)
# by up to the full range: a 1e-13 relative perturbation moves these pairs by 1e-5 to 1.0, and every other pair by
# under 3e-12. Parity is checked to ATOL only for well-conditioned pairs; the rank-deficient ones (all ReLU W = 2, from
# seed 3's rank-1 raw field and rank-1 unit fields) are pinned below so the exclusion cannot grow silently.
RANK_TOL = 1e-10
# Well-conditioned pairs: the distance is sqrt(k - ||.||^2), so small distances amplify rounding by cancellation
# (CI: 8.1e-4 differed by 1.9e-12, 2.3e-9 relative). Parity is relative for distances, with an ATOL floor.
RTOL_GRASS = 1e-6
RANK_DEFICIENT = {
    False: {("relu", 2, 0, 3), ("relu", 2, 1, 3), ("relu", 2, 2, 3), ("relu", 2, 3, 4)},
    True: {("relu", 2, 0, 2), ("relu", 2, 0, 3), ("relu", 2, 0, 4), ("relu", 2, 1, 3), ("relu", 2, 2, 3),
           ("relu", 2, 3, 4)},
}


def rank_deficient(J_a: np.ndarray, J_b: np.ndarray, unit: bool, dead_threshold: float = 1e-6) -> bool:
    """True if either field (as grassmannian_distance sees it) has sigma_min / sigma_max < RANK_TOL."""
    a, b = J_a.reshape(len(J_a), -1), J_b.reshape(len(J_b), -1)
    if unit:
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        keep = (na >= dead_threshold) & (nb >= dead_threshold)
        a, b = a[keep] / na[keep, None], b[keep] / nb[keep, None]
    ratios = [(s := np.linalg.svd(m, compute_uv=False))[-1] / s[0] for m in (a, b)]
    return min(ratios) < RANK_TOL


@pytest.fixture(scope="module")
def golden():
    return np.load(FIX / "capacity_golden.npz")


@pytest.fixture(scope="module")
def fields(golden):
    """{(act, width): {seed: J}} at the Fig 4e inputs, from the checkpoint weights."""
    g = np.load(FIX / "polytopes_golden.npz")
    out = {}
    for act, widths in (("relu", FIG4E_WIDTHS + [48]), ("silu", FIG4E_WIDTHS)):
        for w in widths:
            out[(act, w)] = {s: model_jacobians(BiasFreeMLP([g[f"{act}_s{s}_w{w}_w{i}"] for i in range(3)], act),
                                                golden["x999"]) for s in SEEDS}
    return out


@pytest.fixture(scope="module")
def distances(fields):
    return {key: cap.cross_seed_distances(js) for key, js in fields.items()}


# ---------------------------------------------------------------- parity with hydra/


def test_distances_match_original_and_stored_fig4e_values(golden, fields, distances):
    deficient = set()
    for (act, w), d in distances.items():
        assert len(d) == 10
        for (a, b), v in d.items():
            if rank_deficient(fields[(act, w)][a], fields[(act, w)][b], unit=False):
                deficient.add((act, w, a, b))
                assert 0.0 <= v <= np.sqrt(2) + ATOL, (act, w, a, b)
                continue
            assert v == pytest.approx(float(golden[f"grass_{act}_w{w}_{a}{b}"]), rel=RTOL_GRASS, abs=ATOL), (act, w, a, b)
            if w in FIG4E_WIDTHS:
                assert v == pytest.approx(float(golden[f"stored_grass_{act}_w{w}_{a}{b}"]), rel=RTOL_GRASS, abs=ATOL)
    assert deficient == RANK_DEFICIENT[False]


def test_unit_variant_matches_recorded_what_if(golden, fields):
    deficient = set()
    for (act, w), js in fields.items():
        for a, b in [(a, b) for a in SEEDS for b in SEEDS if a < b]:
            expected = float(golden[f"ugrass_{act}_w{w}_{a}{b}"])
            if (act, w, a, b) == ("relu", 2, 0, 1):
                # No input is live in both networks (26% live each); the what-if returned sqrt(2) on empty input.
                assert expected == pytest.approx(np.sqrt(2), abs=ATOL)
                with pytest.raises(ValueError, match="live in both"):
                    cap.grassmannian_distance(js[a], js[b], unit=True)
                continue
            v = cap.grassmannian_distance(js[a], js[b], unit=True)
            if rank_deficient(js[a], js[b], unit=True):
                deficient.add((act, w, a, b))
                assert 0.0 <= v <= np.sqrt(2) + ATOL, (act, w, a, b)
                continue
            assert v == pytest.approx(expected, rel=RTOL_GRASS, abs=ATOL), (act, w, a, b)
    assert deficient == RANK_DEFICIENT[True]


def test_cosines_match_original_per_sample_cosine(golden, fields):
    for (act, w), js in fields.items():
        for (a, b), v in cap.cross_seed_cosines(js).items():
            assert v == pytest.approx(float(golden[f"cos_{act}_w{w}_{a}{b}"]), abs=ATOL), (act, w, a, b)


def test_wstar_matches_original_criteria(golden, fields, distances):
    import json

    summary = json.loads(str(golden["summary_json"]))
    for act in ("relu", "silu"):
        grass = {w: list(d.values()) for (a, w), d in distances.items() if a == act and w in FIG4E_WIDTHS}
        cos = {w: list(cap.cross_seed_cosines(fields[(act, w)]).values()) for w in grass}
        iw = summary[act]["identify_wstar"]
        assert cap.minimum_capacity(grass, criterion="grassmannian") == summary[act]["find_wstar_fig4e_widths"]
        assert cap.minimum_capacity(grass, criterion="grassmannian", statistic="mean") == iw["per_metric_wstar"]["grassmannian"]
        assert cap.minimum_capacity(None, cos, criterion="cosine") == iw["per_metric_wstar"]["cosine"]
        assert cap.minimum_capacity(grass, cos, statistic="mean") == iw["joint_wstar"]
        assert cap.minimum_capacity(grass, cos) == iw["joint_wstar"]  # median joint (pub default) = mean joint


# ---------------------------------------------------------------- definitions


def test_identical_fields_distance_zero_and_symmetric():
    rng = np.random.default_rng(0)
    J_a, J_b = rng.standard_normal((300, 2)), rng.standard_normal((300, 2))
    assert cap.grassmannian_distance(J_a, J_a) == pytest.approx(0.0, abs=1e-7)
    assert cap.grassmannian_distance(J_a, J_b) == pytest.approx(cap.grassmannian_distance(J_b, J_a), abs=ATOL)


def test_orthogonal_subspaces_give_sqrt_k():
    J_a = np.zeros((4, 2))
    J_a[0, 0], J_a[1, 1] = 1.0, 1.0
    J_b = np.zeros((4, 2))
    J_b[2, 0], J_b[3, 1] = 1.0, 1.0
    assert cap.grassmannian_distance(J_a, J_b) == pytest.approx(np.sqrt(2), abs=ATOL)
    assert cap.grassmannian_distance(J_a, J_b, k=1) == pytest.approx(1.0, abs=ATOL)


def test_default_k_is_two_for_function_a():
    J = np.random.default_rng(1).standard_normal((50, 1, 2))
    assert cap.grassmannian_distance(J, J[::-1].copy()) == cap.grassmannian_distance(J, J[::-1].copy(), k=2)


def test_global_scale_invariant_but_raw_rows_are_not():
    """Raw-Jacobian distance is invariant to one global scale but not to per-input rescaling; unit=True is."""
    rng = np.random.default_rng(2)
    J = rng.standard_normal((200, 2))
    scales = rng.uniform(0.1, 10.0, (200, 1))
    assert cap.grassmannian_distance(J, 7.0 * J) == pytest.approx(0.0, abs=1e-7)
    assert cap.grassmannian_distance(J, scales * J) > 0.05
    assert cap.grassmannian_distance(J, scales * J, unit=True) == pytest.approx(0.0, abs=1e-7)


def test_minimum_capacity_requires_persistence():
    d = {2: [1.0], 4: [0.2], 6: [0.5], 8: [0.25], 16: [0.1]}
    assert cap.minimum_capacity(d, criterion="grassmannian") == 8
    assert cap.minimum_capacity({2: [1.0], 4: [0.9]}, criterion="grassmannian") is None
    assert cap.minimum_capacity({4: [0.1, 0.2, 0.9]}, criterion="grassmannian") == 4  # median 0.2
    assert cap.minimum_capacity({4: [0.1, 0.2, 0.9]}, criterion="grassmannian", statistic="mean") is None  # mean 0.4


def test_joint_criterion_needs_both():
    grass = {4: [0.1], 8: [0.1], 16: [0.1]}
    cos = {4: [0.90], 8: [0.97], 16: [0.99]}
    assert cap.minimum_capacity(grass, criterion="grassmannian") == 4
    assert cap.minimum_capacity(None, cos, criterion="cosine") == 8
    assert cap.minimum_capacity(grass, cos) == 8
    with pytest.raises(ValueError):
        cap.minimum_capacity(grass)
    with pytest.raises(ValueError):
        cap.minimum_capacity(grass, {4: [0.99]})


def test_direction_cosine_conventions_and_rescaling_invariance():
    J_a = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    J_b = np.array([[0.0, 2.0], [0.0, 0.0], [3.0, 0.0], [5.0, 5.0]])
    np.testing.assert_allclose(cap.direction_cosines(J_a, J_b), [0.0, 1.0, 0.0, 1.0], atol=ATOL)
    rng = np.random.default_rng(3)
    J = rng.standard_normal((100, 2))
    np.testing.assert_allclose(cap.direction_cosines(J, rng.uniform(0.1, 10, (100, 1)) * J), 1.0, atol=ATOL)


def test_raw_grassmannian_invariant_to_global_linear_maps():
    rng = np.random.default_rng(4)
    J = rng.standard_normal((300, 2))
    A = np.array([[2.0, 0.7], [-0.3, 0.5]])
    assert cap.grassmannian_distance(J, J @ A) == pytest.approx(0.0, abs=1e-7)
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])  # global 90-degree rotation of the field
    assert cap.grassmannian_distance(J, J @ rot) == pytest.approx(0.0, abs=1e-7)


def test_errors():
    with pytest.raises(ValueError):
        cap.grassmannian_distance(np.ones((3, 2)), np.ones((4, 2)))
    with pytest.raises(ValueError):
        cap.grassmannian_distance(np.array([[np.nan, 1.0]]), np.ones((1, 2)))
    with pytest.raises(ValueError):
        cap.grassmannian_distance(np.ones((3, 2)), np.ones((3, 2)), k=0)
    with pytest.raises(ValueError):
        cap.grassmannian_distance(np.zeros((3, 2)), np.ones((3, 2)), unit=True)
    with pytest.raises(ValueError):
        cap.cross_seed_distances({0: np.ones((3, 2))})
    with pytest.raises(ValueError):
        cap.minimum_capacity({})
    with pytest.raises(ValueError):
        cap.minimum_capacity({4: [0.1]}, statistic="max")
