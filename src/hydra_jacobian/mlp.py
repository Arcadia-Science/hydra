"""Define and train the bias-free ReLU / SiLU MLPs used as Part 1 and Part 3 systems.

Canonical source(s) in the original research code:
  - src/hydra_jac/model.py  — bias-free MLP, ReLU/SiLU
  - src/hydra_jac/train.py  — deterministic training loop with early stopping
  - src/hydra_jac/mlp_experiments/  — XOR-specific helpers (logic.py, data.py)
  - scripts/train_field_stability_checkpoints.py:62 build_and_train  — the loop that trained the checkpoints
    (identical copies: scripts/retrain_capacity_sweep_with_checkpoints.py:51; W = 48 via
    scripts/function_a/pc_vs_width_relu.py, which imports it)
  - src/hydra_jac/checkpoints.py  — checkpoint format (state_dict + metadata)

Pub 1 Methods reference: "System: XNOR MLP", "Training".

Status: PORTED (from src/hydra_jac/model.py MLP (relu, silu), scripts/train_field_stability_checkpoints.py
build_and_train, src/hydra_jac/checkpoints.py format). hydra_jac/train.py and mlp_experiments/ are not ported:
no pub-1 checkpoint was trained with them.

Methods "Training" (all items match the code; port notes, not distributed): target f(a, b) = a * b; bias-free MLP, two hidden
layers of width W, scalar output; ReLU or SiLU; Adam, lr 1e-3, no weight decay; MSE; batch 128; up to 1,000 epochs
with early stopping on validation MSE (patience 100, min delta 1e-7); float32 on CPU; torch.manual_seed(seed) before
data generation, model initialization, and optimizer construction; 10,000 inputs uniform on [-1, 1]^2, the first
2,000 a clean validation set; per-batch N(0, 0.05^2) input noise on training batches, clamped to [-1, 1], target
recomputed on the perturbed input; the model at the stopping epoch is returned (not the best-validation model).

Checkpoints are read from hydra_jacobian.config.models_dir() ($HYDRA_MODELS), laid out as in hydra/outputs:
checkpoints/func_a_seed{S}_{W}x{W}.pt (ReLU) and checkpoints_silu/ (SiLU).

Behavior changes vs. the original research code:
  - Activations limited to "relu" and "silu" (hydra_jac.model.MLP also had leaky_relu and softplus_beta; no pub-1
    network uses them).
  - train() returns the stopping epoch with the model; the original checkpoint format does not store it (it is
    recorded in the sweep JSONs). save() adds "epochs_run" to the metadata; load() reads either format.
  - load() uses torch.load(weights_only=True) and checks the metadata against the state dict.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

from hydra_jacobian.config import models_dir
from hydra_jacobian.jacobian import model_jacobians

ACTIVATIONS = ("relu", "silu")
CHECKPOINT_DIRS = {"relu": "checkpoints", "silu": "checkpoints_silu"}


class MLP(nn.Module):
    """Bias-free MLP: input_dim -> hidden_dims[0] -act-> ... -> hidden_dims[-1] -act-> output_dim.

    Same parameter layout (`layers.{i}.weight`) and forward as hydra_jac.model.MLP.
    """

    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int = 1, activation: str = "relu") -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
        dims = [input_dim, *hidden_dims, output_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(len(dims) - 1)])
        self.input_dim, self.output_dim = input_dim, output_dim
        self.hidden_dims = list(hidden_dims)
        self.activation = activation
        self._act: Callable[[torch.Tensor], torch.Tensor] = F.relu if activation == "relu" else F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self._act(x)
        return x

    def weights(self) -> list[np.ndarray]:
        """Weight matrices as float64 numpy, (out, in) each (for hydra_jacobian.polytopes.activation_patterns)."""
        return [layer.weight.detach().double().numpy() for layer in self.layers if isinstance(layer, nn.Linear)]


def target(x: torch.Tensor) -> torch.Tensor:
    """Function A: f(a, b) = a * b, as an (N, 1) column."""
    return (x[:, 0] * x[:, 1]).unsqueeze(1)


@dataclass(frozen=True)
class TrainConfig:
    """Methods "Training" settings."""

    n_inputs: int = 10_000
    val_fraction: float = 0.2
    noise_sigma: float = 0.05
    batch_size: int = 128
    epochs: int = 1000
    lr: float = 1e-3
    patience: int = 100
    min_delta: float = 1e-7


@dataclass(frozen=True, eq=False)
class TrainResult:
    model: MLP
    epochs_run: int
    train_mse: float
    val_mse: float


def train(width: int, seed: int, activation: str = "relu", config: TrainConfig = TrainConfig()) -> TrainResult:
    """Train a bias-free 2 -> [width, width] -> 1 MLP on Function A (scripts/train_field_stability_checkpoints.py)."""
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    torch.manual_seed(seed)
    all_inputs = torch.rand(config.n_inputs, 2) * 2.0 - 1.0
    all_targets = target(all_inputs)
    n_val = int(config.n_inputs * config.val_fraction)
    val_inputs, val_targets = all_inputs[:n_val], all_targets[:n_val]
    train_inputs = all_inputs[n_val:]

    torch.manual_seed(seed)
    model = MLP(2, [width, width], 1, activation=activation)
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    n = len(train_inputs)
    best_val, patience = float("inf"), 0
    final_train = final_val = float("inf")
    for epoch in range(config.epochs):
        model.train()
        perm = torch.randperm(n)
        loss_sum, n_batches = 0.0, 0
        for start in range(0, n, config.batch_size):
            x = train_inputs[perm[start:start + config.batch_size]]
            xn = (x + torch.randn_like(x) * config.noise_sigma).clamp(-1.0, 1.0)
            optimizer.zero_grad()
            loss = F.mse_loss(model(xn), target(xn))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            n_batches += 1
        final_train = loss_sum / n_batches
        model.eval()
        with torch.no_grad():
            final_val = F.mse_loss(model(val_inputs), val_targets).item()
        if final_val < best_val - config.min_delta:
            best_val, patience = final_val, 0
        else:
            patience += 1
            if patience >= config.patience:
                return TrainResult(model, epoch + 1, final_train, final_val)
    return TrainResult(model, config.epochs, final_train, final_val)


def checkpoint_path(activation: str, width: int, seed: int, root: Path | str | None = None) -> Path:
    """<root>/checkpoints[_silu]/func_a_seed{seed}_{width}x{width}.pt, root = hydra_jacobian.config.models_dir()."""
    if activation not in CHECKPOINT_DIRS:
        raise ValueError(f"activation must be one of {tuple(CHECKPOINT_DIRS)}, got {activation!r}")
    base = Path(root) if root is not None else models_dir()
    return base / CHECKPOINT_DIRS[activation] / f"func_a_seed{seed}_{width}x{width}.pt"


def save(result: TrainResult, path: Path | str, seed: int) -> None:
    """Save in the hydra_jac checkpoint format, plus "epochs_run"."""
    m = result.model
    torch.save({"state_dict": m.state_dict(), "hidden_dims": m.hidden_dims, "activation": m.activation,
                "input_dim": m.input_dim, "output_dim": m.output_dim, "seed": seed,
                "train_mse": result.train_mse, "val_mse": result.val_mse, "epochs_run": result.epochs_run}, Path(path))


def load(path: Path | str) -> tuple[MLP, dict[str, Any]]:
    """Load a checkpoint (read-only) into an eval-mode MLP; returns (model, metadata without the state dict)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    model = MLP(int(meta["input_dim"]), list(meta["hidden_dims"]), int(meta["output_dim"]), str(meta["activation"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.eval(), meta


def inventory(root: Path | str | None = None) -> list[tuple[str, int, int, Path]]:
    """(activation, width, seed, path) for every func_a checkpoint under root, sorted."""
    import re

    base = Path(root) if root is not None else models_dir()
    out = []
    for act, sub in CHECKPOINT_DIRS.items():
        for p in sorted((base / sub).glob("func_a_seed*_*x*.pt")):
            m = re.fullmatch(r"func_a_seed(\d+)_(\d+)x(\d+)\.pt", p.name)
            if m and m.group(2) == m.group(3):
                out.append((act, int(m.group(2)), int(m.group(1)), p))
    return sorted(out, key=lambda r: (r[0], r[1], r[2]))


def heldout_inputs(n: int = 500, seed: int = 42) -> np.ndarray:
    """Held-out evaluation inputs of the original learned-function check (scripts/diagnose_silu_func_a.py):
    torch.manual_seed(seed); torch.rand(n, 2) * 2 - 1 (float32), returned as float64."""
    torch.manual_seed(seed)
    return (torch.rand(n, 2) * 2.0 - 1.0).double().numpy()


def learned_function_metrics(model: nn.Module, X: np.ndarray) -> dict[str, float]:
    """Check that a network learned f(a, b) = a * b at inputs X (float64 evaluation).

    output_mse: mean (f(x) - a b)^2. jacobian_cosine: mean cos(J(x), [b, a]) (the original's metric).
    jacobian_cosine_median: median of the same. Rows where J or [b, a] is zero are excluded from the cosines.
    """
    X = np.asarray(X, dtype=np.float64)
    m64 = copy.deepcopy(model).double().eval()
    with torch.no_grad():
        f = m64(torch.as_tensor(X)).reshape(-1).numpy()
    J = model_jacobians(model, X)[:, 0, :]
    ref = X[:, ::-1]
    nj, nr = np.linalg.norm(J, axis=1), np.linalg.norm(ref, axis=1)
    keep = (nj > 0) & (nr > 0)
    cos = np.einsum("ij,ij->i", J[keep], ref[keep]) / (nj[keep] * nr[keep])
    return {"output_mse": float(np.mean((f - X[:, 0] * X[:, 1]) ** 2)), "jacobian_cosine": float(cos.mean()),
            "jacobian_cosine_median": float(np.median(cos)), "n_excluded": int((~keep).sum())}
