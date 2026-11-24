"""Checks that docstrings and claim notes cite as evidence, run from the shipped checkpoints, networks, and fixtures.

Each test names the statement it backs (module or producer, and what the statement says).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hydra_jacobian import booleannet as bn
from hydra_jacobian import capacity as cap
from hydra_jacobian import mlp, modes
from hydra_jacobian.ablation import ablated_jacobians, pathway_ablation_value
from hydra_jacobian.config import boolnet_data_root, outputs_dir
from hydra_jacobian.distances import dw
from hydra_jacobian.jacobian import model_jacobians, uniform_inputs
from hydra_jacobian.polytopes import activation_patterns, jacobian_classes, same_partition
from hydra_jacobian.similarity import unit_jacobians

from ._nets import BiasFreeMLP

FIX = Path(__file__).parent / "fixtures"
EXPECTED = json.loads((Path(__file__).parent / "pub_claims_expected.json").read_text())["claims"]


def expected(key: str):
    return EXPECTED[key]["pub_value"]


# ---------------------------------------------------------------- Part 1


def test_float32_and_float64_activation_patterns_identical_on_every_relu_checkpoint():
    """polytopes.py: the originals evaluated the model in float32; activation_patterns works in float64. On every
    released ReLU checkpoint, at the 10,000 shared inputs, the two give identical patterns."""
    x = uniform_inputs()
    relu = [(w, s, p) for act, w, s, p in mlp.inventory() if act == "relu"]
    assert len(relu) == 50
    for w, s, path in relu:
        model, _ = mlp.load(path)
        h, states = torch.from_numpy(x).float(), []
        with torch.no_grad():
            for layer in model.layers[:-1]:
                z = layer(h)
                states.append((z > 0).numpy())
                h = torch.relu(z)
        np.testing.assert_array_equal(np.concatenate(states, axis=1), activation_patterns(model.weights(), x),
                                      err_msg=f"W{w} seed {s}")


@pytest.fixture(scope="module")
def fields_rng999():
    """Raw Jacobian fields of the Fig 4e networks at the original Fig 4e inputs (2,000, default_rng(999))."""
    x999 = np.load(FIX / "capacity_golden.npz")["x999"]
    np.testing.assert_array_equal(x999, np.random.default_rng(999).uniform(-1, 1, (2000, 2)))
    g = np.load(FIX / "polytopes_golden.npz")
    widths = (2, 4, 6, 8, 10, 12, 16, 24)
    return {act: {w: {s: model_jacobians(BiasFreeMLP([g[f"{act}_s{s}_w{w}_w{i}"] for i in range(3)], act), x999)
                      for s in range(5)} for w in widths} for act in ("relu", "silu")}


def test_fig4e_w_star_and_plateau_unchanged_on_original_inputs(fields_rng999):
    """capacity.py and fig4_data.py: Fig 4e is computed on the shared 10,000 inputs (torch seed 0); on the original
    2,000 inputs (default_rng(999)) w* and the plateau claims are the same."""
    for act in ("relu", "silu"):
        f = fields_rng999[act]
        grass = {w: list(cap.cross_seed_distances(js).values()) for w, js in f.items()}
        cos = {w: list(cap.cross_seed_cosines(js).values()) for w, js in f.items()}
        w_star = cap.minimum_capacity(grass, cos)
        assert w_star == expected(f"fig4/e_w_star_{act}"), act
        plateau = [float(np.median(grass[w])) for w in grass if w >= w_star]
        if act == "relu":
            assert min(plateau) >= expected("fig4/e_relu_plateau_min")
            assert max(plateau) <= expected("fig4/e_relu_plateau_max")
        else:
            assert max(plateau) <= expected("fig4/e_silu_plateau_max")


def test_fig2_w_star_is_the_fig4e_w_star():
    """fig2_data.py: the learned-function summary splits networks at w*, ReLU 8 and SiLU 4 (Fig 4e claims)."""
    from pub1.part1_xnor.fig2_data import W_STAR

    assert W_STAR == {"relu": expected("fig4/e_w_star_relu"), "silu": expected("fig4/e_w_star_silu")}


def test_training_settings_match_methods():
    """mlp.py: Methods "Training" items as implemented."""
    c = mlp.TrainConfig()
    assert (c.n_inputs, c.val_fraction, c.noise_sigma, c.batch_size) == (10_000, 0.2, 0.05, 128)
    assert (c.epochs, c.lr, c.patience, c.min_delta) == (1000, 1e-3, 100, 1e-7)
    net = mlp.MLP(2, [16, 16], 1, "relu")
    assert len(net.hidden_dims) == 2 and all(layer.bias is None for layer in net.layers)
    x = torch.tensor([[0.5, -0.25]])
    assert mlp.target(x).item() == -0.125


def test_mode_parameters_match_methods():
    """modes.py: Methods "Functional polytopes (P)" parameters as implemented (behavior in tests/test_modes.py)."""
    assert (modes.GRID_N, modes.HEIGHT_FRAC, modes.PERSISTENCE_FRAC) == (720, 0.10, 0.15)
    assert (modes.MASS_THRESHOLD, modes.MIN_BANDWIDTH) == (0.90, 1e-3)


# ---------------------------------------------------------------- Part 2


def test_vmap_jacobians_equal_per_input_autograd_on_every_network_and_condition():
    """booleannet.py: Jacobians use vmap(jacrev) instead of the originals' per-input
    torch.autograd.functional.jacobian loop; max |difference| 0 for pwl and below 1e-14 for smooth (first 100 of
    the pub inputs per run; all 2,000 in tests/test_booleannet.py::test_backend_check_vmap_equals_autograd_functional)."""
    golden = np.load(FIX / "booleannet_golden.npz")
    nets = {d["name"]: bn.BooleanNetwork.from_dict(d, target=d["target"], name=d["name"])
            for d in json.loads(str(golden["networks_json"]))}
    worst = {"pwl": 0.0, "smooth": 0.0}
    for r in json.loads(str(golden["runs_meta"])):
        net = nets[r["net"]]
        X = (golden["inputs7"] if net.n_inputs == 7 else golden["inputs8"])[:100]
        ablate = {int(k): v for k, v in r["ablate"].items()}
        J = bn.jacobians(net, X, substrate=r["substrate"], causal_only=False, ablate=ablate)[:, 0, :]

        def f(x: torch.Tensor) -> torch.Tensor:
            return bn.forward(net, x.unsqueeze(0), r["substrate"], ablate, 1.0)[0, net.target]  # noqa: B023

        J_loop = np.stack([torch.autograd.functional.jacobian(f, torch.from_numpy(x)).numpy() for x in X])
        worst[r["substrate"]] = max(worst[r["substrate"]], float(np.abs(J - J_loop).max()))
    assert worst["pwl"] == 0.0 and worst["smooth"] < 1e-14, worst


def test_fig5_rounded_unit_directions_give_the_same_classes():
    """fig5_data.py: the original counted distinct unit Jacobian directions rounded to 10 decimals; the port uses
    jacobian_classes. Both give the same partition, intact (7 classes) and with pathway B ablated (3)."""
    net = bn.load_network("phase3_AND_mean_N2rewired2", root=boolnet_data_root())
    x = np.random.default_rng(42).uniform(0.0, 1.0, (2000, 8))
    for ablate, n in ((None, 7), ({9: pathway_ablation_value("MEAN")}, 3)):
        J = bn.jacobians(net, x, ablate=ablate)[:, 0, :]
        U = J / np.linalg.norm(J, axis=1, keepdims=True)
        rounded = np.unique(np.round(U, 10), axis=0, return_inverse=True)[1].ravel()
        labels = jacobian_classes(J)
        assert labels.max() + 1 == rounded.max() + 1 == n
        assert same_partition(labels, rounded)


# ---------------------------------------------------------------- Part 3


def test_ablation_dw_equals_original_unclipped_sorted_difference():
    """ablation.py: dW uses clipped S_ij and scipy's W1; the original used unclipped S_ij and
    mean |sort(a) - sort(b)| (equal sizes). Every ablation of ReLU W = 8, seed 0 (first 2,000 shared inputs, dead
    1e-10): the two agree to within 1e-16."""
    model, _ = mlp.load(mlp.checkpoint_path("relu", 8, 0))
    Ws, x = model.weights(), uniform_inputs()[:2000]

    def sij(J: np.ndarray, clip: bool) -> np.ndarray:
        U = unit_jacobians(J, 1e-10)[0]
        S = U @ U.T
        return (np.clip(S, -1, 1) if clip else S)[np.triu_indices(len(U), 1)]

    J0 = ablated_jacobians(Ws, x)
    a_clip, a_raw = sij(J0, True), np.sort(sij(J0, False))
    worst = 0.0
    for layer in (1, 2):
        for unit in range(8):
            J = ablated_jacobians(Ws, x, layer, unit)
            b_raw = sij(J, False)
            if len(b_raw) != len(a_raw):
                continue  # the original's shortcut applied only to equal sizes
            worst = max(worst, abs(dw(a_clip, sij(J, True)) - float(np.mean(np.abs(a_raw - np.sort(b_raw))))))
    assert worst <= 1e-16, worst


def test_mode_shift_differences_are_one_rounding_step_of_arccos():
    """tests/test_pub1_parity.py: the original renormalized mode centers before arccos and the port does not, so the
    mode-shift columns differ only where a center dot product rounds to one step below 1: by arccos(1 - 2^-53) in
    degrees (8.5e-7), or half of it in a median of two. This is why they are compared at 1e-6."""
    import gzip
    import io

    path = outputs_dir() / "pub1" / "fig10_11_12" / "fig10fgh_ablations.csv"
    if not path.exists():
        pytest.skip(f"{path} not found (run make part3-data)")
    new = pd.read_csv(path)
    old = pd.read_csv(io.BytesIO(gzip.decompress((FIX / "pub1_originals" / "fig10fgh_ablations.csv.gz").read_bytes())))
    step = float(np.degrees(np.arccos(1.0 - 2.0**-53)))
    n_differ = 0
    for col in ("median_mode_shift_deg", "worst_mode_shift_deg"):
        diff = np.abs(new[col].to_numpy(float) - old[col].to_numpy(float))
        differ = diff > 1e-12
        n_differ += int(differ.sum())
        assert np.all(np.isclose(diff[differ], step, rtol=0, atol=1e-12)
                      | np.isclose(diff[differ], step / 2, rtol=0, atol=1e-12)), col
    assert n_differ > 0
