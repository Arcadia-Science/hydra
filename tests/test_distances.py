"""Tests for hydra_jacobian.distances."""

from math import comb
from pathlib import Path

import numpy as np
import pytest

from hydra_jacobian.distances import (
    FloorResult,
    boolean_input_draws,
    dw,
    dw_ratio,
    mlp_input_draws,
    sampling_floor,
)

ATOL = 1e-12
GOLDEN = Path(__file__).parent / "fixtures" / "distances_golden.npz"
DW_CASES = ["identical", "shifted", "bounded", "unequal"]
SETS = ["unequal", "equal"]
ORIGINALS = ["stage_f", "stage_m", "sua"]


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN)


def value_draws(golden, set_name: str) -> list[np.ndarray]:
    return [golden[f"vd_{set_name}_{i}"] for i in range(20)]


# ---------------------------------------------------------------- parity with hydra/


@pytest.mark.parametrize("case", DW_CASES)
def test_dw_matches_original_wrapper(golden, case):
    got = dw(golden[f"dw_{case}_a"], golden[f"dw_{case}_b"])
    assert got == pytest.approx(float(golden[f"dw_{case}"]), abs=ATOL)


def test_boolean_input_draws_reproduce_stage_f(golden):
    draws = boolean_input_draws(n_draws=20, n_inputs=2000, dim=8, seed=42)
    assert len(draws) == 20
    for i in range(3):
        assert np.array_equal(draws[i], golden["draws_stage_f"][i])


def test_boolean_input_draws_reproduce_stage_m(golden):
    draws = boolean_input_draws(n_draws=20, n_inputs=2000, dim=7, seed=42)
    for i in range(3):
        assert np.array_equal(draws[i], golden["draws_stage_m"][i])


def test_mlp_input_draws_reproduce_single_unit_ablation(golden):
    draws = mlp_input_draws(n_draws=20, n_inputs=2000, base_seed=60000)
    assert len(draws) == 20 and draws[0].dtype == np.float64
    for i in range(3):
        assert np.array_equal(draws[i], golden["draws_sua"][i])


@pytest.mark.parametrize("orig", ORIGINALS)
@pytest.mark.parametrize("set_name", SETS)
def test_sampling_floor_matches_original(golden, orig, set_name):
    res = sampling_floor(value_draws(golden, set_name))
    assert res.floor == pytest.approx(float(golden[f"floor_{orig}_{set_name}"]), abs=ATOL)
    np.testing.assert_allclose(res.pair_dws, golden[f"pairdw_{orig}_{set_name}"], rtol=0, atol=ATOL)


# ---------------------------------------------------------------- properties


def test_dw_identical_is_exactly_zero():
    a = np.random.default_rng(10).normal(size=500)
    assert dw(a, a) == 0.0


def test_dw_symmetric():
    rng = np.random.default_rng(11)
    a, b = rng.normal(size=300), rng.normal(0.4, 2.0, size=450)
    assert dw(a, b) == dw(b, a)


@pytest.mark.parametrize("c", [0.25, -0.7, 1.5])
def test_dw_constant_shift(c):
    a = np.random.default_rng(12).uniform(-1, 1, 400)
    assert dw(a, a + c) == pytest.approx(abs(c), abs=ATOL)


def test_dw_point_masses_at_plus_minus_one():
    assert dw(np.full(10, 1.0), np.full(7, -1.0)) == pytest.approx(2.0, abs=ATOL)


def test_sampling_floor_pairs_and_quantile():
    rng = np.random.default_rng(13)
    draws = [rng.uniform(-1, 1, rng.integers(100, 200)) for _ in range(20)]
    res = sampling_floor(draws)
    assert isinstance(res, FloorResult)
    assert res.n_draws == 20 and res.quantile == 0.95
    assert res.pair_dws.shape == (comb(20, 2),) == (190,)
    assert res.floor == np.quantile(res.pair_dws, 0.95)
    assert res.floor == np.percentile(res.pair_dws, 95)
    assert sampling_floor(draws, quantile=0.5).floor == np.median(res.pair_dws)


@pytest.mark.parametrize("which", ["values_a", "values_b"])
def test_dw_raises_on_nan(which):
    a, b = np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.5])
    bad = np.array([0.1, np.nan])
    args = (bad, b) if which == "values_a" else (a, bad)
    with pytest.raises(ValueError, match=which):
        dw(*args)


@pytest.mark.parametrize("which", ["values_a", "values_b"])
def test_dw_raises_on_empty(which):
    a, empty = np.array([0.1, 0.2]), np.array([])
    args = (empty, a) if which == "values_a" else (a, empty)
    with pytest.raises(ValueError, match=f"{which} is empty"):
        dw(*args)


def test_sampling_floor_raises_on_empty_draw_with_index():
    draws = [np.array([0.1, 0.2]), np.array([0.3]), np.array([]), np.array([0.4])]
    with pytest.raises(ValueError, match=r"draw 2"):
        sampling_floor(draws)


def test_sampling_floor_raises_on_nan_draw_with_index():
    draws = [np.array([0.1, 0.2]), np.array([0.3, np.nan]), np.array([0.4])]
    with pytest.raises(ValueError, match=r"draw 1"):
        sampling_floor(draws)


def test_sampling_floor_needs_two_draws():
    with pytest.raises(ValueError):
        sampling_floor([np.array([0.1, 0.2])])


def test_dw_ratio():
    assert dw_ratio(0.0102, 0.00102) == pytest.approx(10.0, abs=ATOL)


@pytest.mark.parametrize("floor", [0.0, -1e-3, float("nan"), float("inf")])
def test_dw_ratio_raises_on_bad_floor(floor):
    with pytest.raises(ValueError):
        dw_ratio(0.01, floor)
