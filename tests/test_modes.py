"""Tests for hydra_jacobian.modes."""

from pathlib import Path

import numpy as np
import pytest

from hydra_jacobian import modes
from hydra_jacobian.jacobian import model_jacobians, uniform_inputs
from hydra_jacobian.similarity import unit_jacobians

from ._nets import BiasFreeMLP

ATOL = 1e-12
FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def golden():
    return np.load(FIX / "modes_golden.npz")


@pytest.fixture(scope="module")
def nets():
    g = np.load(FIX / "polytopes_golden.npz")
    return {str(k): [g[f"{k}_w{i}"] for i in range(3)] for k in g["networks"]}


@pytest.fixture(scope="module")
def x():
    return uniform_inputs()


def jac(nets, key, x):
    return model_jacobians(BiasFreeMLP(nets[key], key.split("_")[0]), x)


def at_angles(deg, n_each):
    t = np.radians(np.repeat(np.asarray(deg, dtype=float), n_each))
    return np.stack([np.cos(t), np.sin(t)], axis=1)


# ---------------------------------------------------------------- parity with hydra/


def test_all_networks_match_originals(golden, nets, x):
    assert len(golden["networks"]) == 85
    for key in map(str, golden["networks"]):
        U, live = unit_jacobians(jac(nets, key, x), dead_threshold=1e-6)
        assert live.sum() == int(golden[f"{key}_n_live"]), key
        m = modes.functional_polytopes(U)
        np.testing.assert_allclose(m.centers, golden[f"{key}_centers"], rtol=0, atol=ATOL, err_msg=key)
        np.testing.assert_allclose(m.masses, golden[f"{key}_masses"], rtol=0, atol=ATOL, err_msg=key)
        assert m.bandwidth == pytest.approx(float(golden[f"{key}_bandwidth"]), abs=ATOL), key


def test_primary_labels_match_original(golden, nets, x):
    U, _ = unit_jacobians(jac(nets, "relu_s0_w16", x), dead_threshold=1e-6)
    np.testing.assert_array_equal(modes.functional_polytopes(U).labels, golden["primary_labels"])


def test_part3_p_with_dead_threshold_1e10_matches_single_unit_ablation(golden, nets, x):
    for w in (8, 16, 24):
        for s in range(5):
            key = f"relu_s{s}_w{w}"
            U, _ = unit_jacobians(jac(nets, key, x), dead_threshold=1e-10)
            assert modes.functional_polytopes(U).P == int(golden[f"{key}_sua_P"]), key


# ---------------------------------------------------------------- Methods parameters


def test_silverman_formula():
    rng = np.random.default_rng(0)
    U = at_angles(rng.uniform(0, 360, 500), 1)
    sigma = np.sqrt(np.mean(U.var(axis=0)))
    expected = sigma * (4 / (4 * 500)) ** (1 / 6)
    assert modes.silverman_bandwidth(U) == pytest.approx(expected, abs=ATOL)
    assert modes.silverman_bandwidth(at_angles([10.0], 50)) == modes.MIN_BANDWIDTH


def test_four_axis_clusters_give_p4_on_axes():
    U = at_angles([0, 90, 180, 270], 250)
    m = modes.functional_polytopes(U)
    assert m.P == 4 and m.n_surviving == 4
    np.testing.assert_allclose(np.sort((m.angles_deg + 360) % 360), [0, 90, 180, 270], atol=1e-9)
    np.testing.assert_allclose(m.masses, 0.25, atol=ATOL)


def test_ninety_percent_mass_rule_and_reassignment():
    """Masses 0.50 / 0.30 / 0.12 / 0.08: all four peaks survive; 0.50 + 0.30 < 0.9 <= 0.92, so P = 3, and the
    inputs of the discarded 250-degree peak are relabelled to the nearest kept peak (180 degrees)."""
    U = np.concatenate([at_angles([0], 500), at_angles([90], 300), at_angles([180], 120), at_angles([250], 80)])
    m = modes.functional_polytopes(U)
    assert m.n_surviving == 4 and m.P == 3
    np.testing.assert_allclose(m.masses, [0.5, 0.3, 0.12], atol=ATOL)
    kept_deg = (m.angles_deg + 360) % 360
    np.testing.assert_allclose(kept_deg, [0, 90, 180], atol=1e-9)
    np.testing.assert_array_equal(m.labels[-80:], 2)
    assert modes.functional_polytopes(U, mass_threshold=0.75).P == 2


def test_height_and_persistence_cutoffs():
    U = np.concatenate([at_angles([0], 1000), at_angles([180], 60)])  # second peak ~6% of the first
    assert modes.functional_polytopes(U).n_surviving == 1
    U = np.concatenate([at_angles([0], 1000), at_angles([180], 400)])
    assert modes.functional_polytopes(U).n_surviving == 2


def test_density_integrates_to_one_on_grid():
    U = at_angles(np.random.default_rng(1).uniform(0, 360, 300), 1)
    grid = modes.circle_grid()
    d = modes.vmf_density(grid, U, np.full(300, 1 / 300), kappa=40.0)
    assert d.sum() * 2 * np.pi / modes.GRID_N == pytest.approx(1.0, abs=1e-9)
    assert len(grid) == 720


def test_per_input_equals_per_polytope_weighted():
    """Methods: one kernel per input (uniform) = one kernel per polytope weighted by input fraction."""
    u_inputs = np.concatenate([at_angles([5], 300), at_angles([95], 100), at_angles([200], 100)])
    u_poly = at_angles([5, 95, 200], 1)
    a = modes.functional_polytopes(u_inputs, bandwidth=0.15)
    b = modes.functional_polytopes(u_poly, weights=np.array([0.6, 0.2, 0.2]), bandwidth=0.15)
    np.testing.assert_allclose(a.centers, b.centers, rtol=0, atol=ATOL)
    np.testing.assert_allclose(a.masses, b.masses, atol=ATOL)


def test_assign_to_centers():
    U = at_angles([1, 89, 181], 1)
    np.testing.assert_array_equal(modes.assign_to_centers(U, 3 * at_angles([0, 90, 180], 1)), [0, 1, 2])


@pytest.mark.parametrize("U", [np.zeros((0, 2)), np.array([[np.nan, 0.0]]), np.ones((3, 3)) / np.sqrt(3)])
def test_bad_inputs_raise(U):
    with pytest.raises(ValueError):
        modes.functional_polytopes(U)


def test_bad_args_raise():
    U = at_angles([0, 90], 10)
    with pytest.raises(ValueError):
        modes.functional_polytopes(U, mass_threshold=0.0)
    with pytest.raises(ValueError):
        modes.functional_polytopes(U, weights=np.ones(3))
    with pytest.raises(ValueError):
        modes.assign_to_centers(U, np.zeros((1, 2)))
