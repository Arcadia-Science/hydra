"""Tests for hydra_jacobian.distances.sampling_floor_sorted: the floor from pre-sorted, equal-size draws matches the
scipy path (sampling_floor) to 1e-15, on synthetic draws and on S_ij draws of a boolean network and an ablated MLP."""

import numpy as np
import pytest

from hydra_jacobian import booleannet as bn
from hydra_jacobian import mlp
from hydra_jacobian.ablation import ablated_jacobians
from hydra_jacobian.config import boolnet_data_root
from hydra_jacobian.distances import (
    boolean_input_draws,
    mlp_input_draws,
    sampling_floor,
    sampling_floor_sorted,
)
from hydra_jacobian.similarity import sij_values, unit_jacobians

TOL = 1e-15


def assert_same_floor(draws: list[np.ndarray]) -> None:
    slow = sampling_floor(draws)
    fast = sampling_floor_sorted([np.sort(v) for v in draws])
    assert fast.n_draws == slow.n_draws and fast.quantile == slow.quantile
    np.testing.assert_allclose(fast.pair_dws, slow.pair_dws, rtol=0, atol=TOL)
    assert abs(fast.floor - slow.floor) <= TOL


@pytest.mark.parametrize("kind", ["normal", "bounded", "ties"])
def test_matches_scipy_on_synthetic_draws(kind):
    rng = np.random.default_rng(7)
    if kind == "normal":
        draws = [rng.normal(0.1 * i, 1.0, 5000) for i in range(20)]
    elif kind == "bounded":
        draws = [np.clip(rng.normal(0.5, 0.6, 5000), -1, 1) for _ in range(20)]
    else:
        draws = [rng.choice([-1.0, -1 / 3, 0.0, 1 / 3, 1 / np.sqrt(2), 1.0], 5000) for _ in range(20)]
    assert_same_floor(draws)


def test_matches_scipy_on_boolean_network_draws():
    net = bn.load_network("phase3_AND_mean_N2rewired2", root=boolnet_data_root())
    draws = [sij_values(unit_jacobians(bn.jacobians(net, x), 1e-10)[0])
             for x in boolean_input_draws(n_inputs=400, dim=net.n_inputs)]
    assert_same_floor(draws)


def test_matches_scipy_on_ablated_mlp_draws():
    Ws = mlp.load(mlp.checkpoint_path("relu", 16, 0))[0].weights()
    draws = []
    for x in mlp_input_draws(n_inputs=400):
        U, live = unit_jacobians(ablated_jacobians(Ws, x, 2, 3), 1e-10)
        assert live.all()
        draws.append(sij_values(U))
    assert_same_floor(draws)


def test_identical_draws_give_zero():
    v = np.sort(np.random.default_rng(0).uniform(-1, 1, 100))
    r = sampling_floor_sorted([v, v.copy(), v.copy()])
    assert r.floor == 0.0 and np.all(r.pair_dws == 0.0)


def test_raises_on_unequal_sizes():
    with pytest.raises(ValueError, match="differ in size"):
        sampling_floor_sorted([np.arange(3.0), np.arange(4.0)])


def test_raises_on_unsorted_draw_with_index():
    with pytest.raises(ValueError, match="draw 1 is not sorted"):
        sampling_floor_sorted([np.arange(3.0), np.array([0.0, 2.0, 1.0])])


def test_raises_on_nan_and_too_few_draws():
    with pytest.raises(ValueError, match="draw 0"):
        sampling_floor_sorted([np.array([np.nan, 1.0]), np.arange(2.0)])
    with pytest.raises(ValueError, match="at least 2"):
        sampling_floor_sorted([np.arange(3.0)])
