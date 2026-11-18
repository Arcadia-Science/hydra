"""Tests for hydra_jacobian.similarity."""

from pathlib import Path

import numpy as np
import pytest

from hydra_jacobian.similarity import matched_sij, pairwise_sij, sij_values, unit_jacobians

ATOL = 1e-12
GOLDEN = Path(__file__).parent / "fixtures" / "similarity_golden.npz"
CASES = ["2d", "8d", "3d"]

E = np.eye(4)
H01 = (E[0] + E[1]) / np.sqrt(2)
H12 = (E[1] + E[2]) / np.sqrt(2)
H23 = (E[2] + E[3]) / np.sqrt(2)


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN)


def sij(v: np.ndarray, w: np.ndarray) -> float:
    return float(matched_sij(v[None], w[None])[0])


# ---------------------------------------------------------------- parity with hydra/


@pytest.mark.parametrize("case", CASES)
def test_pairwise_sij_matches_original_on_live_rows(golden, case):
    U, live = unit_jacobians(golden[f"{case}_J_a"])
    orig_live = ~np.isnan(golden[f"{case}_unit"]).any(axis=1)
    np.testing.assert_array_equal(live, orig_live)
    expected = golden[f"{case}_pairwise"][np.ix_(live, live)]
    np.testing.assert_allclose(pairwise_sij(U), expected, rtol=0, atol=ATOL)


@pytest.mark.parametrize("case", CASES)
def test_matched_sij_matches_fig7_matched_cos_on_live_rows(golden, case):
    s = matched_sij(golden[f"{case}_J_a"], golden[f"{case}_J_b"])
    live = ~np.isnan(s)
    assert live.sum() >= golden[f"{case}_J_a"].shape[0] - 10
    np.testing.assert_allclose(s[live], golden[f"{case}_matched_fig7"][live], rtol=0, atol=ATOL)


@pytest.mark.parametrize("case", ["2d", "8d"])
def test_matched_sij_matches_stagen_matched_cos_where_norms_ge_1e6(golden, case):
    J_a, J_b = golden[f"{case}_J_a"], golden[f"{case}_J_b"]
    ok = (np.linalg.norm(J_a, axis=1) >= 1e-6) & (np.linalg.norm(J_b, axis=1) >= 1e-6)
    s = matched_sij(J_a, J_b)
    np.testing.assert_allclose(s[ok], golden[f"{case}_matched_stagen"][ok], rtol=0, atol=ATOL)


def test_matched_sij_diverges_from_stagen_on_tiny_jacobians(golden):
    """Documented divergence: stage_n's 1e-16 epsilon biases small-but-live Jacobians."""
    J_a, J_b = golden["tiny_J_a"], golden["tiny_J_b"]  # both [[1e-9, 0]]
    np.testing.assert_allclose(golden["tiny_matched_stagen"], [1e-18 / (1e-18 + 1e-16)], atol=ATOL)
    assert golden["tiny_matched_stagen"][0] == pytest.approx(0.0099, abs=1e-4)
    assert matched_sij(J_a, J_b, dead_threshold=1e-12)[0] == pytest.approx(1.0, abs=ATOL)
    assert np.isnan(matched_sij(J_a, J_b)[0])  # below the default 1e-6 threshold


def test_stagen_original_rejects_matrix_jacobians(golden):
    assert "3d_matched_stagen" not in golden.files
    assert "einstein sum" in str(golden["3d_matched_stagen_error"])


# ---------------------------------------------------------------- analytical (Box 1, Box 2)


@pytest.mark.parametrize(
    "v, w, expected",
    [
        (E[0], E[0], 1.0),
        (E[0], H01, 1 / np.sqrt(2)),
        (H01, H12, 0.5),
        (E[0], E[3], 0.0),
        (H01, H23, 0.0),
        (H12, -H12, -1.0),
    ],
    ids=["same", "along-vs-halfway", "halfway-sharing-one", "disjoint-axes", "disjoint-halfway", "antiparallel"],
)
def test_box_values(v, w, expected):
    assert sij(v, w) == pytest.approx(expected, abs=ATOL)
    U, _ = unit_jacobians(np.stack([v, w]))
    assert pairwise_sij(U)[0, 1] == pytest.approx(expected, abs=ATOL)


def test_magnitude_invariance():
    v, w = np.array([0.3, -1.2, 0.5, 2.0]), np.array([1.0, 0.4, -0.7, 0.1])
    assert sij(3 * v, w) == pytest.approx(sij(v, w), abs=ATOL)


def test_xnor_analytical_jacobians():
    a, b = 0.6, 0.2
    J1 = np.array([b, a])  # J = [b, a] at (a, b) = (0.6, 0.2)
    J2 = np.array([a, b])  # J = [b, a] at (a, b) = (0.2, 0.6)
    expected = 2 * a * b / (a**2 + b**2)
    assert expected == pytest.approx(0.6, abs=ATOL)
    assert sij(J1, J2) == pytest.approx(expected, abs=ATOL)


# ---------------------------------------------------------------- structure


def test_pairwise_sij_symmetric_unit_diagonal():
    U, _ = unit_jacobians(np.random.default_rng(1).standard_normal((60, 5)))
    S = pairwise_sij(U)
    np.testing.assert_allclose(S, S.T, rtol=0, atol=ATOL)
    np.testing.assert_allclose(np.diag(S), 1.0, rtol=0, atol=ATOL)


def test_sij_values_length_and_order():
    U, _ = unit_jacobians(np.random.default_rng(2).standard_normal((37, 3)))
    vals = sij_values(U)
    assert vals.shape == (37 * 36 // 2,)
    np.testing.assert_allclose(vals, pairwise_sij(U)[np.triu_indices(37, 1)], rtol=0, atol=ATOL)


def test_sij_values_chunked_equals_dense():
    n = 5_000  # > 4,000: chunked path
    U, _ = unit_jacobians(np.random.default_rng(3).standard_normal((n, 2)))
    vals = sij_values(U)
    assert vals.shape == (n * (n - 1) // 2,)
    np.testing.assert_allclose(vals, pairwise_sij(U)[np.triu_indices(n, 1)], rtol=0, atol=ATOL)


def test_dead_rows_excluded_and_nan():
    J_a = np.random.default_rng(4).standard_normal((10, 1, 3))
    J_b = np.random.default_rng(5).standard_normal((10, 1, 3))
    J_a[[2, 7]] = 0.0
    J_b[4] = 1e-7  # norm < 1e-6
    U, live = unit_jacobians(J_a)
    assert U.shape == (8, 3)
    np.testing.assert_array_equal(np.flatnonzero(~live), [2, 7])
    np.testing.assert_allclose(np.linalg.norm(U, axis=1), 1.0, rtol=0, atol=ATOL)
    s = matched_sij(J_a, J_b)
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(s)), [2, 4, 7])


def test_matched_sij_no_warning_on_zero_rows():
    J = np.zeros((3, 2))
    with np.errstate(all="raise"):
        assert np.isnan(matched_sij(J, J)).all()


# Two identical non-unit vectors whose unclipped cosine is 1 + 2.2e-16 in float64.
OVERSHOOT = np.array([0.64, 1.38, 0.26])


def test_overshoot_vector_exceeds_one_before_clipping():
    n = np.linalg.norm(OVERSHOOT)
    assert np.einsum("i,i->", OVERSHOOT, OVERSHOOT) / (n * n) > 1.0
    u = OVERSHOOT / n
    assert u @ u > 1.0


def test_matched_sij_clipped_to_unit_interval(golden):
    J = np.stack([OVERSHOOT, -OVERSHOOT, OVERSHOOT])
    s = matched_sij(J, np.stack([OVERSHOOT, OVERSHOOT, -OVERSHOOT]))
    np.testing.assert_array_equal(s, [1.0, -1.0, -1.0])
    for case in CASES:
        s = matched_sij(golden[f"{case}_J_a"], golden[f"{case}_J_b"])
        v = s[~np.isnan(s)]
        assert v.size and np.all((v >= -1.0) & (v <= 1.0))


def test_sij_values_clipped_to_unit_interval():
    U, _ = unit_jacobians(np.stack([OVERSHOOT, OVERSHOOT, -OVERSHOOT]))
    np.testing.assert_array_equal(sij_values(U), [1.0, -1.0, -1.0])
    rng = np.random.default_rng(6)
    base = rng.standard_normal((30, 3))
    for n_rep in (2, 140):  # dense path (n = 60) and chunked path (n = 4,200)
        U, _ = unit_jacobians(np.tile(base, (n_rep, 1)))
        v = sij_values(U)
        assert np.all((v >= -1.0) & (v <= 1.0))


def test_matched_sij_shape_mismatch():
    with pytest.raises(ValueError):
        matched_sij(np.ones((3, 2)), np.ones((4, 2)))
