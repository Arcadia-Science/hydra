"""Resolve data, model, and output locations from the environment.

Canonical source(s) in the original research code:
  - NEW  — no precursor. Resolves HYDRA_BOOLNET_DATA, HYDRA_MODELS, HYDRA_OUTPUTS, HYDRA_MANIFESTS from env with sensible defaults.

Pub 1 Methods reference: (none; infrastructure).

Status: IMPLEMENTED (new module; nothing to port).

Behavior changes vs. the original research code:
  - The originals hard-coded absolute paths (e.g. stage_a_phase2_autograd_f64.BOOLNET); these
    functions read environment variables instead, with repo-relative defaults.
"""

from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser() if value else default


def boolnet_data_root() -> Path:
    """Boolean-network directory (holds redundancy_phase2/, redundancy_phase3/).

    $HYDRA_BOOLNET_DATA, default: the networks shipped with the package (hydra_jacobian/data/boolean_networks,
    read through importlib.resources, so it also works from an installed wheel).
    """
    return _path("HYDRA_BOOLNET_DATA", packaged_networks())


def packaged_networks() -> Path:
    """The pub 1 boolean networks included in the package (redundancy_phase2/, redundancy_phase3/)."""
    root = files("hydra_jacobian") / "data" / "boolean_networks"
    if not isinstance(root, Path):
        raise RuntimeError("hydra_jacobian is not installed as a directory; set HYDRA_BOOLNET_DATA")
    return root


def models_dir() -> Path:
    """Trained-model directory: the released checkpoints, laid out as checkpoints/ (ReLU) and checkpoints_silu/ (SiLU).

    $HYDRA_MODELS, default <repo>/models.
    """
    return _path("HYDRA_MODELS", REPO_ROOT / "models")


def manifests_dir() -> Path:
    """Where producers copy each figure's manifest. $HYDRA_MANIFESTS, default <repo>/pub1/manifests (tracked)."""
    return _path("HYDRA_MANIFESTS", REPO_ROOT / "pub1" / "manifests")


def outputs_dir() -> Path:
    """Scratch / figure output directory. $HYDRA_OUTPUTS, default <repo>/outputs."""
    return _path("HYDRA_OUTPUTS", REPO_ROOT / "outputs")
