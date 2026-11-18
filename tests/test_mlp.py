"""Tests for hydra_jacobian.mlp."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hydra_jacobian import config, mlp

from ._nets import BiasFreeMLP
from ._platform import ON_REFERENCE_PLATFORM

ATOL = 1e-12
# Float32 training: results agree across platforms to ~1e-7 relative, not bit for bit (BLAS, CPU, torch build).
RTOL_F32 = 1e-6
ATOL_F32_WEIGHTS = 1e-7  # float32 epsilon scale, for weights near 0
FIX = Path(__file__).parent / "fixtures"
MODELS = config.models_dir()
NEEDS_MODELS = pytest.mark.skipif(not (MODELS / "checkpoints").is_dir(),
                                  reason=f"trained checkpoints not found at $HYDRA_MODELS ({MODELS})")


@pytest.fixture(scope="module")
def golden():
    return np.load(FIX / "mlp_golden.npz")


# ---------------------------------------------------------------- parity with hydra/


def test_training_reproduces_original_loop(golden):
    for i, r in enumerate(json.loads(str(golden["runs_meta"]))):
        res = mlp.train(r["width"], r["seed"], r["activation"],
                        mlp.TrainConfig(epochs=r["epochs"], patience=r["patience"]))
        assert res.epochs_run == int(golden[f"run{i}_epochs"]), r
        assert res.train_mse == pytest.approx(float(golden[f"run{i}_train_mse"]), rel=RTOL_F32), r
        assert res.val_mse == pytest.approx(float(golden[f"run{i}_val_mse"]), rel=RTOL_F32), r
        for k, v in res.model.state_dict().items():
            np.testing.assert_allclose(v.numpy(), golden[f"run{i}_{k.replace('.', '_')}"], rtol=RTOL_F32,
                                       atol=ATOL_F32_WEIGHTS, err_msg=f"{r} {k}")


def test_early_stopping_path_covered(golden):
    meta = json.loads(str(golden["runs_meta"]))
    i = next(j for j, r in enumerate(meta) if r["patience"] == 3)
    assert int(golden[f"run{i}_epochs"]) < meta[i]["epochs"]


@pytest.mark.parametrize("act", ["relu", "silu"])
def test_forward_matches_original_model(act):
    g = np.load(FIX / "jacobian_golden.npz")
    m = BiasFreeMLP([g[f"{act}_w{i}"] for i in range(3)], act).double().eval()
    with torch.no_grad():
        f = m(torch.as_tensor(g["inputs"])).reshape(-1).numpy()
    np.testing.assert_allclose(f, g[f"{act}_f"], rtol=0, atol=ATOL)


def test_methods_training_settings():
    c = mlp.TrainConfig()
    assert (c.n_inputs, c.val_fraction, c.noise_sigma, c.batch_size, c.epochs, c.lr, c.patience, c.min_delta) == \
        (10_000, 0.2, 0.05, 128, 1000, 1e-3, 100, 1e-7)
    m = mlp.MLP(2, [16, 16], 1)
    assert all(layer.bias is None for layer in m.layers)
    assert all(p.dtype == torch.float32 for p in m.parameters())


# ---------------------------------------------------------------- checkpoints


def test_save_load_roundtrip(tmp_path):
    res = mlp.train(4, 0, "silu", mlp.TrainConfig(epochs=2))
    path = tmp_path / "m.pt"
    mlp.save(res, path, seed=0)
    model, meta = mlp.load(path)
    assert meta["epochs_run"] == 2 and meta["activation"] == "silu" and meta["hidden_dims"] == [4, 4]
    for a, b in zip(model.state_dict().values(), res.model.state_dict().values()):
        assert torch.equal(a, b)


def test_load_original_format_and_inventory(tmp_path):
    m = mlp.MLP(2, [8, 8], 1, "relu")
    original = {"state_dict": m.state_dict(), "hidden_dims": [8, 8], "activation": "relu", "input_dim": 2,
                "output_dim": 1, "seed": 3, "train_mse": 0.1, "val_mse": 0.2}  # hydra_jac.checkpoints.save_model keys
    path = mlp.checkpoint_path("relu", 8, 3, root=tmp_path)
    assert path == tmp_path / "checkpoints" / "func_a_seed3_8x8.pt"
    path.parent.mkdir()
    torch.save(original, path)
    loaded, meta = mlp.load(path)
    assert meta["val_mse"] == 0.2 and not loaded.training
    assert mlp.inventory(tmp_path) == [("relu", 8, 3, path)]
    assert mlp.checkpoint_path("silu", 4, 1, root=tmp_path).parent.name == "checkpoints_silu"


# ---------------------------------------------------------------- learned-function check


class _Exact(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x[..., 0] * x[..., 1]).unsqueeze(-1)


def test_learned_function_metrics_exact_model():
    r = mlp.learned_function_metrics(_Exact(), mlp.heldout_inputs())
    assert r["output_mse"] == 0.0 and r["jacobian_cosine"] == pytest.approx(1.0, abs=ATOL) and r["n_excluded"] == 0


def test_heldout_inputs_are_the_original_eval_points():
    torch.manual_seed(42)
    expected = (torch.rand(500, 2) * 2.0 - 1.0).double().numpy()
    assert np.array_equal(mlp.heldout_inputs(), expected)


def test_errors():
    with pytest.raises(ValueError):
        mlp.MLP(2, [4], 1, activation="tanh")
    with pytest.raises(ValueError):
        mlp.train(0, 0)
    with pytest.raises(ValueError):
        mlp.checkpoint_path("gelu", 4, 0)


# ---------------------------------------------------------------- stored checkpoints (read-only, $HYDRA_MODELS)


@NEEDS_MODELS
def test_inventory_matches_trained_widths():
    grid = {(a, w, s) for a, w, s, _ in mlp.inventory()}
    expected = {("relu", w, s) for w in (2, 4, 6, 8, 10, 12, 16, 24, 32, 48) for s in range(5)} | \
        {("silu", w, s) for w in (2, 4, 6, 8, 10, 12, 16, 24) for s in range(5)}
    assert grid == expected and len(grid) == 90


@NEEDS_MODELS
@ON_REFERENCE_PLATFORM
@pytest.mark.parametrize("act, epochs", [("relu", 622), ("silu", 309)])
def test_retraining_w16_seed0_matches_released(act, epochs):
    """Retraining stops at the released epoch and matches the released weights. The stopping epoch is an integer set
    by float32 early-stopping comparisons, so it can shift off the reference platform; the test runs only there."""
    stored, meta = mlp.load(mlp.checkpoint_path(act, 16, 0))
    res = mlp.train(16, 0, act)
    assert res.epochs_run == epochs
    assert res.val_mse == pytest.approx(meta["val_mse"], rel=RTOL_F32)
    assert res.train_mse == pytest.approx(meta["train_mse"], rel=RTOL_F32)
    for a, b in zip(res.model.state_dict().values(), stored.state_dict().values()):
        np.testing.assert_allclose(a.numpy(), b.numpy(), rtol=RTOL_F32, atol=ATOL_F32_WEIGHTS)
