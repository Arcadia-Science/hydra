"""Tests for hydra_jacobian.ablation."""

from pathlib import Path

import numpy as np
import pytest
import torch

from hydra_jacobian import ablation as ab
from hydra_jacobian.distances import dw
from hydra_jacobian.jacobian import uniform_inputs
from hydra_jacobian.similarity import matched_sij, sij_values, unit_jacobians

from ._nets import BiasFreeMLP

ATOL = 1e-12
FIX = Path(__file__).parent / "fixtures"
COMPARE_INT = ["n_active_inputs", "Pc_before", "Pc_after", "n_CP_merges", "n_CP_splits", "P_before", "P_after",
               "n_CP_affected"]
COMPARE_FLOAT = ["frac_changed", "max_abs_dJ", "frac_dead", "median_norm_ratio"]


@pytest.fixture(scope="module")
def golden():
    return np.load(FIX / "ablation_golden.npz")


@pytest.fixture(scope="module")
def weights():
    g = np.load(FIX / "polytopes_golden.npz")
    return lambda s, w: [g[f"relu_s{s}_w{w}_w{i}"].astype(np.float64) for i in range(3)]


def golden_rows(golden, seed, width):
    m = (golden["p3_seed"] == seed) & (golden["p3_width"] == width)
    return np.flatnonzero(m)


def assert_row_matches(golden, i, r):
    assert r.layer == golden["p3_layer"][i] and r.unit == golden["p3_unit"][i]
    assert r.never_active == bool(golden["p3_never_active"][i])
    assert r.CP_consistency == bool(golden["p3_CP_consistency"][i])
    assert r.prediction_exact == bool(golden["p3_prediction_exact"][i]) and r.prediction == golden["p3_prediction"][i]
    for c in COMPARE_INT:
        assert getattr(r, c) == golden[f"p3_{c}"][i], (c, r)
    if r.layer == 1:  # the original leaves the half-plane count empty for second-layer units
        assert r.n_changed_outside_halfplane == golden["p3_n_changed_outside_halfplane"][i]
    for c in COMPARE_FLOAT + ["max_pred_error"]:
        a, b = getattr(r, c), float(golden[f"p3_{c}"][i])
        assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, abs=ATOL), (c, a, b)


# ---------------------------------------------------------------- parity with hydra/ (one network; all 480 in test_pub_numbers)


def test_w8_seed0_all_units_match_original(golden, weights):
    rows, info = ab.single_unit_ablations(weights(0, 8), uniform_inputs())
    idx = golden_rows(golden, 0, 8)
    assert len(rows) == len(idx) == 16
    for i, r in zip(idx, rows):
        assert_row_matches(golden, i, r)
    assert info["Pc_jac"] == info["Pc_act"]


@pytest.mark.parametrize("layer, unit", [(1, 3), (2, 5), (2, 11)])
def test_dw_matches_original_for_sample_ablations(golden, weights, layer, unit):
    """Routing shift dW on the first 2,000 of the 10,000 inputs (dead 1e-10), W16 seed 0."""
    x = uniform_inputs()[:2000]
    Ws = weights(0, 16)
    s0 = sij_values(unit_jacobians(ab.ablated_jacobians(Ws, x), 1e-10)[0])
    sa = sij_values(unit_jacobians(ab.ablated_jacobians(Ws, x, layer, unit), 1e-10)[0])
    i = next(j for j in golden_rows(golden, 0, 16) if golden["p3_layer"][j] == layer and golden["p3_unit"][j] == unit)
    assert dw(s0, sa) == pytest.approx(float(golden["p3_dW"][i]), abs=ATOL)


def test_part2_labels_match_stage_n_and_fig8a(golden):
    c = ab.carrier(golden["n_A"], golden["n_B"])
    np.testing.assert_array_equal(c, golden["n_carrier"])
    along = ab.followed_input(golden["n_J"])
    np.testing.assert_array_equal(np.where(along >= 0, np.char.add("x", along.astype(str)), "none"), golden["fig8a_along"])
    s = matched_sij(golden["n_J"], golden["n_J_ablB"], dead_threshold=1e-10)
    live = ~np.isnan(s)
    np.testing.assert_allclose(s[live], golden["n_sij_ablB"][live], rtol=0, atol=ATOL)


# ---------------------------------------------------------------- definitions


def test_intact_masked_forward_equals_model(weights):
    Ws = weights(1, 16)
    x = uniform_inputs(300, seed=3)
    m = BiasFreeMLP([W.astype(np.float32) for W in Ws]).double()
    with torch.no_grad():
        f_model = m(torch.as_tensor(x)).reshape(-1).numpy()
    f = ab.masked_forward(Ws)
    f_mask = np.array([float(f(torch.as_tensor(r))) for r in x])
    np.testing.assert_allclose(f_mask, f_model, rtol=0, atol=ATOL)


def test_closed_form_on_random_network():
    rng = np.random.default_rng(0)
    Ws = [rng.standard_normal((6, 2)), rng.standard_normal((5, 6)), rng.standard_normal((1, 5))]
    x = rng.uniform(-1, 1, (400, 2))
    J = ab.ablated_jacobians(Ws, x)
    for k in range(5):
        np.testing.assert_allclose(ab.ablated_jacobians(Ws, x, 2, k), ab.second_layer_prediction(Ws, x, J, k),
                                   rtol=0, atol=ATOL)
    for k in range(6):
        changed = ab.changed_inputs(J, ab.ablated_jacobians(Ws, x, 1, k))
        assert not (changed & ~ab.first_layer_halfplane(Ws, x, k)).any()


def test_never_active_unit_changes_nothing():
    W1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])  # unit 2 never active (pre-activation 0, ties inactive)
    Ws = [W1, np.ones((2, 3)), np.ones((1, 2))]
    x = uniform_inputs(100, seed=4)
    assert not ab.changed_inputs(ab.ablated_jacobians(Ws, x), ab.ablated_jacobians(Ws, x, 1, 2)).any()


def test_polytope_wide_and_merges_splits():
    labels = np.array([0, 0, 1, 1, 2])
    assert ab.polytope_wide(np.array([1, 1, 0, 0, 1], bool), labels)
    assert not ab.polytope_wide(np.array([1, 0, 0, 0, 1], bool), labels)
    assert ab.merges_and_splits(labels, np.array([0, 0, 0, 0, 2])) == (1, 0)
    assert ab.merges_and_splits(labels, np.array([0, 3, 1, 1, 2])) == (0, 1)


def test_pathway_labels():
    np.testing.assert_array_equal(ab.carrier([0.3, 0.5, 0.2], [0.1, 0.5, 0.4]), ["A", "tie", "B"])
    assert ab.pathway_ablation_value("MEAN") == 0.5 and ab.pathway_ablation_value("or") == 0.0
    np.testing.assert_array_equal(ab.followed_input(np.array([[0.0, 1.0], [0.0, 0.0], [-2.0, 1.0]])), [1, -1, 0])


def test_errors():
    Ws = [np.ones((3, 2)), np.ones((2, 3)), np.ones((1, 2))]
    with pytest.raises(ValueError):
        ab.unit_mask(Ws, 3, 0)
    with pytest.raises(ValueError):
        ab.unit_mask(Ws, 1, 3)
    with pytest.raises(ValueError):
        ab.second_layer_prediction([np.ones((3, 2)), np.ones((1, 3))], np.ones((1, 2)), np.ones((1, 2)), 0)
    with pytest.raises(ValueError):
        ab.pathway_ablation_value("XOR")
    with pytest.raises(ValueError):
        ab.changed_inputs(np.ones((2, 2)), np.ones((3, 2)))
