"""Tests for hydra_jacobian.polytopes."""

from pathlib import Path

import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from hydra_jacobian import polytopes as pt
from hydra_jacobian.jacobian import model_jacobians, uniform_inputs

from ._nets import BiasFreeMLP

GOLDEN = Path(__file__).parent / "fixtures" / "polytopes_golden.npz"


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN)


@pytest.fixture(scope="module")
def x():
    return uniform_inputs()


def weights(golden, key: str) -> list[np.ndarray]:
    return [golden[f"{key}_w{i}"] for i in range(3)]


def jac(golden, key: str, x: np.ndarray) -> np.ndarray:
    return model_jacobians(BiasFreeMLP(weights(golden, key), key.split("_")[0]), x)


@pytest.fixture(scope="module")
def table(golden):
    return {str(n): i for i, n in enumerate(golden["networks"])}


# ---------------------------------------------------------------- parity with hydra/


def test_fixture_covers_all_checkpoints(table):
    assert sum(k.startswith("relu") for k in table) == 45 and sum(k.startswith("silu") for k in table) == 40


def test_relu_pc_and_patterns_match_originals_all_networks(golden, table, x):
    for key, i in table.items():
        if not key.startswith("relu"):
            continue
        J = jac(golden, key, x)
        lab_jac = pt.jacobian_classes(J)
        lab_act = pt.pattern_classes(pt.activation_patterns(weights(golden, key), x))
        assert lab_jac.max() + 1 == golden["tab_pc_jac"][i], key
        assert lab_act.max() + 1 == golden["tab_pc_act"][i], key
        assert pt.same_partition(lab_jac, lab_act) == bool(golden["tab_identical"][i]), key


def test_primary_partitions_match_originals(golden, x):
    J = jac(golden, "relu_s0_w16", x)
    assert pt.same_partition(pt.jacobian_classes(J), golden["primary_lab_jac"])
    assert pt.same_partition(pt.pattern_classes(pt.activation_patterns(weights(golden, "relu_s0_w16"), x)),
                             golden["primary_lab_act"])
    np.testing.assert_array_equal(pt.pc_curve(J, golden["eps_curve"]), golden["primary_pc_curve"])


def test_silu_every_input_its_own_class(golden, table, x):
    """Methods: for SiLU, no two sampled inputs shared a Jacobian at float64 precision (Pc undefined)."""
    for key, i in table.items():
        if key.startswith("silu"):
            assert golden["tab_n_unique_J"][i] == 10_000
            assert pt.pc(jac(golden, key, x)) == 10_000, key


@pytest.mark.parametrize("substrate", ["pwl", "smooth"])
def test_part2_pc_curve_matches_stage_d(golden, substrate):
    got = pt.pc_curve(golden[f"n2_{substrate}_J"], golden["eps_part2"])
    np.testing.assert_array_equal(got, golden[f"n2_{substrate}_pc_curve"])
    assert len(golden["eps_part2"]) == 40


@pytest.mark.parametrize("g", ["A", "B", "C"])
def test_xor_grouping_pc_matches_stage_m(golden, g):
    assert pt.pc(golden[f"xor_{g}_J"]) == int(golden[f"xor_{g}_pc"]) == 4


# ---------------------------------------------------------------- stated counts (pub)


def test_w16_seed0_57_pathways_both_methods(golden, x):
    """Pub: W = 16, seed 0: Jacobian classes and activation patterns give the same 57 pathways."""
    J = jac(golden, "relu_s0_w16", x)
    lab_jac = pt.jacobian_classes(J)
    lab_act = pt.pattern_classes(pt.activation_patterns(weights(golden, "relu_s0_w16"), x))
    assert lab_jac.max() + 1 == 57 and pt.same_partition(lab_jac, lab_act)


def test_w16_seed0_count_holds_from_1e_17_to_1e_5(golden):
    """Pub: the count (57) held for any tolerance between 1e-17 and 1e-5."""
    eps, curve = golden["eps_curve"], golden["primary_pc_curve"]
    window = (eps >= 1e-17) & (eps <= 1e-5)
    assert window.sum() > 50 and np.all(curve[window] == 57)
    assert curve[eps > 1.5e-5].max() < 57  # first drop: 56 at 1.58e-5


def test_fig5_seven_polytopes_collapse_to_three(golden):
    """Pub: seven polytopes in AND_mean N2_distinct; three after ablating pathway B (all three definitions)."""
    for name, n in (("intact", 7), ("ablB", 3)):
        assert pt.pc(golden[f"fig5_{name}_J"]) == n
        assert int(golden[f"fig5_{name}_n_fig5d"]) == int(golden[f"fig5_{name}_n_stage_i"]) == n


def test_small_width_mismatch_is_only_the_dead_class(golden, table, x):
    """W <= 6: where Pc_jac < Pc_act, the only class spanning several patterns is J = 0."""
    for key, i in table.items():
        if key.startswith("relu") and not golden["tab_identical"][i]:
            J = jac(golden, key, x)[:, 0]
            lab_jac = pt.jacobian_classes(J)
            lab_act = pt.pattern_classes(pt.activation_patterns(weights(golden, key), x))
            merged = [c for c in range(lab_jac.max() + 1) if len(np.unique(lab_act[lab_jac == c])) > 1]
            assert len(merged) == 1 and np.all(J[lab_jac == merged[0]] == 0.0), key
            assert int(key.split("_w")[1]) <= 6


# ---------------------------------------------------------------- definitions


def test_single_linkage_chains_transitively():
    J = np.array([[0.0], [0.9e-12], [1.8e-12], [5.0]])
    np.testing.assert_array_equal(pt.jacobian_classes(J), [0, 0, 0, 1])
    assert pt.pc(J, eps=0.5e-12) == 4


def test_classes_equal_linkage_fcluster_partition():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 3, (40, 3)).astype(float) * 1e-11
    J = np.repeat(base, 5, axis=0) + rng.choice([0.0, 4e-13], size=(200, 3))
    for eps in (1e-13, 5e-13, 1e-12, 2e-11):
        ref = fcluster(linkage(pdist(J, metric="chebyshev"), method="single"), t=eps, criterion="distance")
        assert pt.same_partition(pt.jacobian_classes(J, eps), ref)
        assert pt.pc(J, eps) == pt.pc_curve(J, [eps])[0] == len(np.unique(ref))


def test_labels_first_appearance_order():
    J = np.array([[2.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    np.testing.assert_array_equal(pt.jacobian_classes(J), [0, 1, 0, 2])


def test_single_class_and_matrix_jacobians():
    J = np.ones((10, 1, 3))
    np.testing.assert_array_equal(pt.jacobian_classes(J), 0)
    assert pt.pc(J) == 1
    np.testing.assert_array_equal(pt.pc_curve(J, [1e-12, 1.0]), [1, 1])


def test_activation_pattern_ties_are_inactive():
    W1 = np.array([[1.0, -1.0], [1.0, 0.0]])
    Ws = [W1, np.eye(2), np.ones((1, 2))]
    states = pt.activation_patterns(Ws, np.array([[0.5, 0.5], [0.0, 1.0]]))
    np.testing.assert_array_equal(states[:, :2], [[False, True], [False, False]])


def test_same_partition():
    assert pt.same_partition([0, 0, 1, 2], [5, 5, 3, 9])
    assert not pt.same_partition([0, 0, 1, 1], [0, 1, 1, 1])
    with pytest.raises(ValueError):
        pt.same_partition([0, 1], [0, 1, 2])


def test_redundancy_ratio():
    assert pt.redundancy_ratio(57, 4) == 14.25
    for bad in ((0, 4), (57, 0)):
        with pytest.raises(ValueError):
            pt.redundancy_ratio(*bad)


@pytest.mark.parametrize("J", [np.zeros((0, 2)), np.zeros(3), np.array([[np.nan, 0.0]])])
def test_bad_jacobians_raise(J):
    with pytest.raises(ValueError):
        pt.jacobian_classes(J)


def test_bad_args_raise():
    with pytest.raises(ValueError):
        pt.jacobian_classes(np.ones((3, 2)), eps=-1.0)
    with pytest.raises(ValueError):
        pt.pc_curve(np.ones((3, 2)), [])
    with pytest.raises(ValueError):
        pt.activation_patterns([np.ones((1, 2))], np.ones((3, 2)))
