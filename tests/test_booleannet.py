"""Tests for hydra_jacobian.booleannet."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hydra_jacobian import booleannet as bn
from hydra_jacobian.booleannet import BooleanNetwork

ATOL = 1e-12
GOLDEN = Path(__file__).parent / "fixtures" / "booleannet_golden.npz"


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN)


@pytest.fixture(scope="module")
def networks(golden):
    out = {}
    for d in json.loads(str(golden["networks_json"])):
        out[d["name"]] = BooleanNetwork.from_dict(d, target=d["target"], name=d["name"])
    return out


@pytest.fixture(scope="module")
def runs(golden):
    return json.loads(str(golden["runs_meta"]))


def two_input(rule: str) -> BooleanNetwork:
    return BooleanNetwork("g", ((), (), (0, 1)), (None, None, rule), target=2)


# ---------------------------------------------------------------- parity with hydra/


def test_fixture_covers_all_networks_and_conditions(networks, runs):
    assert len(networks) == 31  # 12 phase 2 + 16 phase 3 + 3 XOR groupings
    assert {r["substrate"] for r in runs} == {"pwl", "smooth"}
    assert sum(bool(r["ablate"]) for r in runs) > 0


def test_jacobians_and_outputs_match_originals(golden, networks, runs):
    worst_jac = worst_out = 0.0
    for i, r in enumerate(runs):
        net = networks[r["net"]]
        X = golden["inputs7"] if net.n_inputs == 7 else golden["inputs8"]
        ablate = {int(k): v for k, v in r["ablate"].items()}
        J = bn.jacobians(net, X, substrate=r["substrate"], causal_only=False, ablate=ablate)[:, 0, :]
        f = bn.outputs(net, X, substrate=r["substrate"], ablate=ablate)
        worst_jac = max(worst_jac, float(np.abs(J - golden[f"run{i}_J"]).max()))
        worst_out = max(worst_out, float(np.abs(f - golden[f"run{i}_f"]).max()))
    assert worst_jac <= ATOL and worst_out <= ATOL


def test_backend_check_vmap_equals_autograd_functional(golden):
    """Recorded by scripts/make_golden_booleannet.py on all 2,000 pub inputs, every network and condition."""
    assert float(golden["backend_max_abs_dJ"].max()) <= ATOL
    assert float(golden["backend_max_abs_df"].max()) <= ATOL


def test_round_trip_dict(networks):
    for net in networks.values():
        again = BooleanNetwork.from_dict(net.to_dict(), target=net.target, name=net.name)
        assert again.parents == net.parents and again.rules == net.rules


# ---------------------------------------------------------------- relaxations (Methods)


@pytest.mark.parametrize(
    "rule, fn",
    [("AND", min), ("OR", max), ("XOR", lambda a, b: abs(a - b)), ("MEAN", lambda a, b: (a + b) / 2)],
)
def test_pwl_gates(rule, fn):
    X = np.random.default_rng(0).uniform(0, 1, (50, 2))
    got = bn.outputs(two_input(rule), X, substrate="pwl")
    np.testing.assert_allclose(got, [fn(a, b) for a, b in X], rtol=0, atol=ATOL)


@pytest.mark.parametrize("rule", ["AND", "OR", "XOR"])
@pytest.mark.parametrize("substrate", ["pwl", "smooth"])
def test_gates_agree_with_logic_at_corners(rule, substrate):
    logic = {"AND": lambda a, b: a & b, "OR": lambda a, b: a | b, "XOR": lambda a, b: a ^ b}[rule]
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    got = bn.outputs(two_input(rule), X, substrate=substrate)
    expected = [logic(int(a), int(b)) for a, b in X]
    tol = ATOL if substrate == "pwl" else 0.1  # smooth gates only approach 0/1 (sigma(+-3) = 0.047 / 0.953)
    np.testing.assert_allclose(got, expected, rtol=0, atol=tol)


def test_smooth_forms():
    X = np.random.default_rng(1).uniform(0, 1, (40, 3))
    s = 1 / (1 + np.exp(-6 * (X - 0.5)))
    net = BooleanNetwork("g3", ((), (), (), (0, 1, 2)), (None, None, None, "AND"), target=3)
    np.testing.assert_allclose(bn.outputs(net, X, substrate="smooth"), s.prod(axis=1), rtol=0, atol=ATOL)
    net = BooleanNetwork("g3", ((), (), (), (0, 1, 2)), (None, None, None, "OR"), target=3)
    np.testing.assert_allclose(bn.outputs(net, X, substrate="smooth"), 1 - (1 - s).prod(axis=1), rtol=0, atol=ATOL)
    net = BooleanNetwork("g3", ((), (), (), (0, 1, 2)), (None, None, None, "XOR"), target=3)
    r = s[:, 0]
    for k in (1, 2):
        r = r + s[:, k] - 2 * r * s[:, k]
    np.testing.assert_allclose(bn.outputs(net, X, substrate="smooth"), r, rtol=0, atol=ATOL)


def test_smooth_or_is_de_morgan_dual_of_and():
    """Methods: under the smooth relaxation, OR(x) = 1 - AND(1 - x)."""
    X = np.random.default_rng(2).uniform(0, 1, (100, 2))
    or_ = bn.outputs(two_input("OR"), X, substrate="smooth")
    and_ = bn.outputs(two_input("AND"), 1 - X, substrate="smooth")
    np.testing.assert_allclose(or_, 1 - and_, rtol=0, atol=ATOL)


def test_pwl_and_jacobian_selects_argmin():
    X = np.random.default_rng(3).uniform(0, 1, (30, 2))
    J = bn.jacobians(two_input("AND"), X)[:, 0, :]
    np.testing.assert_array_equal(J, np.eye(2)[X.argmin(axis=1)])


# ---------------------------------------------------------------- three-input XOR networks (Methods)


@pytest.mark.parametrize("g", ["A", "B", "C"])
def test_xor_groupings_are_parity_at_corners(g):
    """Methods: all outputs at the eight corners exactly 0 or 1 (parity); noise inputs 0 or 1."""
    net = bn.xor_grouping_network(g)
    for noise in (0.0, 1.0):
        X = bn.corners(net, noise_value=noise)
        assert X.shape == (8, 7)
        np.testing.assert_array_equal(bn.outputs(net, X), X[:, :3].sum(axis=1) % 2)


@pytest.mark.parametrize("g", ["A", "B", "C"])
def test_xor_grouping_jacobians_are_plus_minus_one(g):
    net = bn.xor_grouping_network(g)
    X = np.random.default_rng(4).uniform(0, 1, (200, 7))
    J = bn.jacobians(net, X)
    assert J.shape == (200, 1, 3) and net.causal_inputs() == [0, 1, 2]
    np.testing.assert_array_equal(np.abs(J), 1.0)


def test_xor_grouping_b_is_a_with_inputs_permuted():
    X = np.random.default_rng(5).uniform(0, 1, (100, 7))
    Xp = X.copy()
    Xp[:, [0, 1, 2]] = X[:, [2, 1, 0]]
    np.testing.assert_array_equal(bn.outputs(bn.xor_grouping_network("B"), X),
                                  bn.outputs(bn.xor_grouping_network("A"), Xp))


# ---------------------------------------------------------------- pathway ablation (Methods)


def test_mean_combiner_ablation_jacobian_independent_of_constant(networks):
    net = networks["phase3_AND_mean_N2rewired2"]
    X = np.random.default_rng(6).uniform(0, 1, (300, 8))
    J1 = bn.jacobians(net, X, ablate={9: 0.5})
    J2 = bn.jacobians(net, X, ablate={9: 0.123})
    np.testing.assert_array_equal(J1, J2)


def test_or_combiner_ablation_to_zero_leaves_remaining_pathway(networks):
    net = networks["phase3_AND_or_N2rewired2"]
    X = np.random.default_rng(7).uniform(0, 1, (300, 8))
    with torch.no_grad():
        a = bn.forward(net, torch.as_tensor(X), ablate={9: 0.0})[:, 8].numpy()
    np.testing.assert_array_equal(bn.outputs(net, X, ablate={9: 0.0}), a)


def test_ablated_node_blocks_gradient(networks):
    net = networks["phase2_AND_mean_N2"]
    X = np.random.default_rng(8).uniform(0, 1, (100, 8))
    J = bn.jacobians(net, X, ablate={8: 0.5, 9: 0.5})
    np.testing.assert_array_equal(J, 0.0)


# ---------------------------------------------------------------- structure and errors


def test_causal_inputs(networks):
    assert networks["phase2_AND_mean_N1minimal"].causal_inputs() == [0, 1, 2, 3]
    assert networks["phase2_AND_mean_N2"].causal_inputs() == [0, 1, 2, 3]
    assert networks["phase2_AND_mean_N2"].n_inputs == 8
    J = bn.jacobians(networks["phase2_AND_mean_N2"], np.random.default_rng(9).uniform(0, 1, (50, 8)),
                     causal_only=False)
    np.testing.assert_array_equal(J[:, 0, 4:], 0.0)


def test_load_network_from_root(tmp_path, networks):
    folder = tmp_path / "redundancy_phase2"
    folder.mkdir()
    d = networks["phase2_AND_mean_N2"].to_dict()
    (folder / "phase2_AND_mean_N2.json").write_text(json.dumps(d))
    (folder / "phase2_metadata.json").write_text(json.dumps(
        {"networks": [{"G_type": "AND", "combiner_type": "MEAN", "variant": "N2", "target_node": 10}]}))
    net = bn.load_network("phase2_AND_mean_N2", root=tmp_path)
    assert net.target == 10 and net.meta["variant"] == "N2" and net.parents == networks["phase2_AND_mean_N2"].parents
    assert bn.load_network("phase2_AND_mean_N2", root=tmp_path, target=8).target == 8
    (folder / "phase2_AND_or_N2.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="metadata"):
        bn.load_network("phase2_AND_or_N2", root=tmp_path)
    with pytest.raises(ValueError, match="parse"):
        bn.load_network("AND_mean_N2", root=tmp_path)


def test_invalid_networks_raise():
    with pytest.raises(ValueError, match="unsupported rule"):
        BooleanNetwork("x", ((), (0,)), (None, "IDENTITY"), target=1)
    with pytest.raises(ValueError, match="cycle"):
        BooleanNetwork("x", ((), (0, 2), (1,)), (None, "AND", "AND"), target=2)
    with pytest.raises(ValueError, match="target"):
        BooleanNetwork("x", ((), ()), (None, None), target=1)


def test_invalid_calls_raise():
    net = two_input("AND")
    with pytest.raises(ValueError):
        bn.jacobians(net, np.zeros((3, 3)))
    with pytest.raises(ValueError):
        bn.outputs(net, np.zeros((3, 2)), substrate="sigmoid")
    with pytest.raises(ValueError):
        bn.outputs(net, np.zeros((3, 2)), ablate={0: 0.5})
    with pytest.raises(ValueError):
        bn.xor_grouping_network("D")
