"""Tests for hydra_jacobian.config."""

from pathlib import Path

import pytest

from hydra_jacobian import config


@pytest.mark.parametrize(
    "fn, var",
    [(config.boolnet_data_root, "HYDRA_BOOLNET_DATA"), (config.models_dir, "HYDRA_MODELS"),
     (config.outputs_dir, "HYDRA_OUTPUTS"), (config.manifests_dir, "HYDRA_MANIFESTS")],
)
def test_env_overrides_default(monkeypatch, tmp_path, fn, var):
    monkeypatch.setenv(var, str(tmp_path))
    assert fn() == tmp_path


def test_defaults(monkeypatch):
    for var in ("HYDRA_BOOLNET_DATA", "HYDRA_MODELS", "HYDRA_OUTPUTS", "HYDRA_MANIFESTS"):
        monkeypatch.delenv(var, raising=False)
    assert config.boolnet_data_root() == config.REPO_ROOT / "src" / "hydra_jacobian" / "data" / "boolean_networks"
    assert (config.boolnet_data_root() / "redundancy_phase2").is_dir()
    assert config.models_dir() == config.REPO_ROOT / "models"
    assert config.outputs_dir() == config.REPO_ROOT / "outputs"
    assert config.manifests_dir() == config.REPO_ROOT / "pub1" / "manifests"
    assert (config.REPO_ROOT / "pyproject.toml").exists()


def test_tilde_expanded(monkeypatch):
    monkeypatch.setenv("HYDRA_MODELS", "~/somewhere")
    assert config.models_dir() == Path.home() / "somewhere"
