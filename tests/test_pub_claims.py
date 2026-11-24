"""Every number the pub states, as written by the pub1 producers' claims.json, against the pub's value.

Expected values and comparison rules: tests/pub_claims_expected.json. A figure whose outputs do not exist yet is skipped
(run `make all-data` or `make pub-check`).
"""

import json
import math
from pathlib import Path

import pytest

from hydra_jacobian.config import outputs_dir

EXPECTED = json.loads((Path(__file__).parent / "pub_claims_expected.json").read_text())["claims"]
OUT = outputs_dir() / "pub1"
FIGURES = sorted({k.split("/", 1)[0] for k in EXPECTED})


def _matches(value, pub_value, match: str) -> bool:
    kind, _, arg = match.partition(":")
    if kind == "exact":
        return value == pub_value
    if kind == "decimals":
        return round(float(value), int(arg)) == pytest.approx(float(pub_value), abs=0.5 * 10 ** -(int(arg) + 2))
    if kind == "percent":
        return round(100 * float(value)) == pub_value
    if kind == "abs":
        return abs(float(value) - float(pub_value)) <= float(arg)
    if kind == "approx_rel":
        return math.isclose(float(value), float(pub_value), rel_tol=float(arg))
    if kind == "ge":
        return float(value) >= float(pub_value)
    if kind == "le":
        return float(value) <= float(pub_value)
    if kind == "range":
        lo, hi = (float(v) for v in arg.split(","))
        return lo <= float(value) <= hi
    raise ValueError(f"unknown match {match!r}")


def _produced(figure: str) -> dict:
    path = OUT / figure / "claims.json"
    if not path.exists():
        pytest.skip(f"{path} not found (run make all-data)")
    return {c["name"]: c for c in json.loads(path.read_text())}


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_claim(key):
    figure, name = key.split("/", 1)
    produced = _produced(figure)
    assert name in produced, f"{figure} did not produce claim {name!r}"
    exp = EXPECTED[key]
    got = produced[name]["value"]
    assert _matches(got, exp["pub_value"], exp["match"]), f"{key}: produced {got!r}, pub states {exp['pub_value']!r}"


@pytest.mark.parametrize("figure", FIGURES)
def test_every_produced_claim_has_an_expectation(figure):
    produced = _produced(figure)
    missing = sorted(n for n in produced if f"{figure}/{n}" not in EXPECTED)
    assert not missing, f"{figure}: claims without a pub value in pub_claims_expected.json: {missing}"
