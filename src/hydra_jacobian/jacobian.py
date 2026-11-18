"""Extract per-input input-output Jacobians of a system in batch, in float64.

Canonical source(s) in the original research code:
  - src/hydra_jac/jacobian.py  — batched Jacobian extraction (vmap+jacrev, f64)
  - src/hydra_jac/verify.py  — homogeneity checks
  - scripts/function_a/validate_jacobian_pc.py:78 sample_inputs, :83 jacobians  — the Part 1 inputs and
    extraction used by the pub-1 producers
  - src/field_stability.py:58 extract_jacobians  — model wrapper (float64 eval copy), Fig 4

Pub 1 Methods reference: "Jacobian extraction".

Status: PORTED (from scripts/function_a/validate_jacobian_pc.py sample_inputs + jacobians and
src/field_stability.py extract_jacobians). hydra_jac/jacobian.py (autoencoder-only) and
hydra_jac/verify.py are not ported: no pub-1 producer calls them.

Methods: Jacobians J(x_i) = df/dx by reverse-mode autodiff, torch.func.vmap(torch.func.jacrev(f)),
in float64, on an evaluation-mode copy of the model; Part 1 inputs are 10,000 draws uniform on
[-1, 1]^2 from torch seed 0, shared by every network.

Behavior changes vs. the original research code:
  - Jacobians are always returned as (N, out_dim, in_dim) float64 numpy arrays.
    validate_jacobian_pc.jacobians returned them flattened to (N, out_dim * in_dim);
    hydra_jacobian.similarity.unit_jacobians flattens, so S_ij is unchanged.
  - model_jacobians always works on a float64 eval-mode deep copy; the caller's model is never
    modified. (validate_jacobian_pc left the copy to the caller; hydra_jac.batch_jacobians
    defaulted to float32 and called eval() on the caller's model.)
  - No per-sample torch.autograd.functional.jacobian fallback and no backend print
    (field_stability.extract_jacobians had both); torch >= 2.0 always provides torch.func.
  - uniform_inputs returns float64 numpy instead of a torch tensor; the values are bit-identical
    to sample_inputs.
  - Optional row chunking (as single_unit_ablation's 20,000-row chunks); results are identical to
    the unchunked call.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import torch
from torch.func import jacrev, vmap


def uniform_inputs(n: int = 10_000, dim: int = 2, seed: int = 0) -> np.ndarray:
    """Inputs uniform on [-1, 1)^dim from a seeded torch generator, float64.

    torch.Generator().manual_seed(seed), torch.rand(n, dim, float64) * 2.0 - 1.0. The defaults are
    the pub's Part 1 inputs (validate_jacobian_pc.sample_inputs): 10,000 inputs, torch seed 0.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, dim, generator=g, dtype=torch.float64) * 2.0 - 1.0
    return x.numpy()


def jacobians(
    fn: Callable[[torch.Tensor], torch.Tensor],
    X: np.ndarray | torch.Tensor,
    chunk: int | None = None,
) -> np.ndarray:
    """Jacobians of `fn` at each row of X via torch.func.vmap(torch.func.jacrev(fn)), float64.

    Args:
        fn: maps one float64 input of shape (in_dim,) to an output of any shape (scalar, (out,),
            ...). Must accept float64; use model_jacobians for an nn.Module.
        X: (N, in_dim) inputs; converted to a float64 tensor.
        chunk: optional number of rows per vmap call (None = all rows at once).

    Returns:
        (N, out_dim, in_dim) float64, out_dim = number of output elements (1 for scalar output).
    """
    X_t = torch.as_tensor(X, dtype=torch.float64)
    if X_t.ndim != 2:
        raise ValueError(f"X must have shape (N, in_dim), got {tuple(X_t.shape)}")
    n, in_dim = X_t.shape
    if n == 0:
        raise ValueError("X is empty")
    if chunk is not None and chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    jac = vmap(jacrev(fn))
    step = n if chunk is None else chunk
    parts = []
    with torch.no_grad():
        for s in range(0, n, step):
            parts.append(jac(X_t[s:s + step]).reshape(min(step, n - s), -1, in_dim))
    return torch.cat(parts).detach().cpu().numpy().astype(np.float64)


def model_jacobians(
    model: torch.nn.Module,
    X: np.ndarray | torch.Tensor,
    chunk: int | None = None,
) -> np.ndarray:
    """Jacobians of an nn.Module at each row of X, on a float64 eval-mode deep copy.

    The model's forward must accept a single unbatched input of shape (in_dim,). Output is
    flattened per input, so scalar, (1,), and (out,) outputs all work.

    Returns:
        (N, out_dim, in_dim) float64.
    """
    m64 = copy.deepcopy(model).double().eval()

    def f(x: torch.Tensor) -> torch.Tensor:
        return m64(x).reshape(-1)

    return jacobians(f, X, chunk=chunk)
