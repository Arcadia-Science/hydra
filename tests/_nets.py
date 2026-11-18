"""Shared test helpers: build a hydra_jacobian.mlp.MLP from weight matrices (e.g. checkpoint weights stored in fixtures)."""

import numpy as np
import torch

from hydra_jacobian.mlp import MLP


class BiasFreeMLP(MLP):
    """hydra_jacobian.mlp.MLP with the given weights [W1, ..., W_out] (torch nn.Linear layout, (out, in))."""

    def __init__(self, weights: list[np.ndarray], activation: str = "relu") -> None:
        super().__init__(weights[0].shape[1], [W.shape[0] for W in weights[:-1]], weights[-1].shape[0], activation)
        with torch.no_grad():
            for layer, W in zip(self.layers, weights):
                layer.weight.copy_(torch.as_tensor(np.asarray(W)))
