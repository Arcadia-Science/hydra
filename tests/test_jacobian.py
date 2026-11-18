"""Tests for hydra_jacobian.jacobian."""

from pathlib import Path

import numpy as np
import pytest
import torch

from hydra_jacobian.jacobian import jacobians, model_jacobians, uniform_inputs

from ._nets import BiasFreeMLP

ATOL = 1e-12
GOLDEN = Path(__file__).parent / "fixtures" / "jacobian_golden.npz"
ACTS = ["relu", "silu"]


@pytest.fixture(scope="module")
def golden():
    return np.load(GOLDEN)


def net(golden, act: str) -> BiasFreeMLP:
    return BiasFreeMLP([golden[f"{act}_w{i}"] for i in range(3)], act)


# ---------------------------------------------------------------- parity with hydra/


def test_uniform_inputs_reproduce_sample_inputs(golden):
    x = uniform_inputs()
    assert x.dtype == np.float64 and x.shape == (10_000, 2)
    assert np.array_equal(x, golden["inputs"])


@pytest.mark.parametrize("act", ACTS)
def test_model_jacobians_match_validate_jacobian_pc(golden, act):
    J = model_jacobians(net(golden, act), golden["inputs"])
    assert J.shape == (10_000, 1, 2) and J.dtype == np.float64
    np.testing.assert_allclose(J.reshape(len(J), -1), golden[f"{act}_J_vpc"], rtol=0, atol=ATOL)


@pytest.mark.parametrize("act", ACTS)
def test_model_jacobians_match_field_stability(golden, act):
    J = model_jacobians(net(golden, act), golden["inputs"])
    np.testing.assert_allclose(J, golden[f"{act}_J_fs"], rtol=0, atol=ATOL)


@pytest.mark.parametrize("act", ACTS)
def test_test_network_reproduces_original_outputs(golden, act):
    """Guards the test-local MLP: same float64 outputs as hydra_jac.model.MLP."""
    m = net(golden, act).double().eval()
    with torch.no_grad():
        f = m(torch.as_tensor(golden["inputs"])).reshape(-1).numpy()
    np.testing.assert_allclose(f, golden[f"{act}_f"], rtol=0, atol=ATOL)


# ---------------------------------------------------------------- analytical


def test_xnor_analytical_jacobian():
    """f(a, b) = a * b has J = [b, a] (pub: J* = [b, a])."""
    x = uniform_inputs(200, 2, seed=5)
    J = jacobians(lambda v: v[0] * v[1], x)
    assert J.shape == (200, 1, 2)
    np.testing.assert_allclose(J[:, 0], x[:, ::-1], rtol=0, atol=ATOL)


def test_linear_map_jacobian_is_the_matrix():
    A = np.random.default_rng(7).standard_normal((3, 4))
    A_t = torch.as_tensor(A)
    J = jacobians(lambda v: A_t @ v, np.random.default_rng(8).standard_normal((5, 4)))
    assert J.shape == (5, 3, 4)
    np.testing.assert_allclose(J, np.broadcast_to(A, (5, 3, 4)), rtol=0, atol=ATOL)


def test_relu_homogeneity_f_equals_j_dot_x(golden):
    """Bias-free ReLU: f(x) = J(x) . x exactly (Euler, degree 1)."""
    x = golden["inputs"]
    J = model_jacobians(net(golden, "relu"), x)
    np.testing.assert_allclose(np.einsum("nij,nj->ni", J, x)[:, 0], golden["relu_f"], rtol=0, atol=ATOL)


def test_relu_jacobian_is_scale_invariant(golden):
    """Bias-free ReLU: activation patterns are constant along rays, so J(c x) = J(x) for c > 0."""
    x = golden["inputs"][:500]
    m = net(golden, "relu")
    np.testing.assert_array_equal(model_jacobians(m, x), model_jacobians(m, 0.37 * x))


# ---------------------------------------------------------------- structure


@pytest.mark.parametrize("act", ACTS)
def test_chunked_equals_unchunked(golden, act):
    m, x = net(golden, act), golden["inputs"][:2_500]
    np.testing.assert_allclose(model_jacobians(m, x, chunk=1000), model_jacobians(m, x), rtol=0, atol=ATOL)


def test_model_jacobians_does_not_modify_model(golden):
    m = net(golden, "relu").train()
    before = [p.detach().clone() for p in m.parameters()]
    model_jacobians(m, golden["inputs"][:10])
    assert m.training
    assert all(p.dtype == torch.float32 for p in m.parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, m.parameters()))


def test_uniform_inputs_bounds_and_seeds():
    x = uniform_inputs(5_000, 3, seed=11)
    assert x.shape == (5_000, 3) and x.min() >= -1.0 and x.max() < 1.0
    assert np.array_equal(x, uniform_inputs(5_000, 3, seed=11))
    assert not np.array_equal(x, uniform_inputs(5_000, 3, seed=12))


def test_jacobians_accepts_torch_input():
    x = uniform_inputs(20, 2, seed=1)
    fn = lambda v: (v**2).sum()  # noqa: E731
    np.testing.assert_array_equal(jacobians(fn, torch.as_tensor(x)), jacobians(fn, x))


@pytest.mark.parametrize("X", [np.zeros((0, 2)), np.zeros(3), np.zeros((2, 2, 2))])
def test_jacobians_rejects_bad_shapes(X):
    with pytest.raises(ValueError):
        jacobians(lambda v: v.sum(), X)


def test_jacobians_rejects_bad_chunk():
    with pytest.raises(ValueError):
        jacobians(lambda v: v.sum(), np.zeros((3, 2)), chunk=0)
