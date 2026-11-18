"""Tests for the pub1 producer conventions (pub1/_common.py)."""

import json

import numpy as np
import pytest

from pub1 import _common


@pytest.fixture
def out(monkeypatch, tmp_path):
    monkeypatch.setenv("HYDRA_OUTPUTS", str(tmp_path))
    monkeypatch.setenv("HYDRA_MANIFESTS", str(tmp_path / "manifests"))
    return tmp_path


def test_manifest_and_claims(out):
    d = _common.out_dir("figX")
    assert d == out / "pub1" / "figX"
    csv_path = _common.write_csv(d / "a.csv", ["x", "y"], [[1, 2], [3, 4]])
    np.savez(d / "b.npz", m=np.zeros((3, 2)))
    _common.write_json(d / "c.json", {"k": np.float64(1.5)})
    _common.write_manifest("figX", [csv_path, d / "b.npz", d / "c.json"], {"seed": 42})
    m = json.loads((d / "manifest.json").read_text())
    assert [f["name"] for f in m["files"]] == ["a.csv", "b.npz", "c.json"]
    assert m["files"][0]["rows"] == 2 and m["files"][1]["arrays"] == {"m": [3, 2]} and m["files"][2]["keys"] == ["k"]
    assert set(m["environment"]) == {"torch", "numpy", "scipy", "python", "os", "cpu"} and m["config"] == {"seed": 42}
    assert (out / "manifests" / "figX.json").read_text() == (d / "manifest.json").read_text()
    _common.write_claims("figX", [_common.claim("n", 3, "line 1")])
    assert json.loads((d / "claims.json").read_text()) == [{"name": "n", "value": 3, "pub_text_location": "line 1"}]
    with pytest.raises(ValueError):
        _common.write_claims("figX", [_common.claim("n", 3, "l"), _common.claim("n", 4, "l")])
