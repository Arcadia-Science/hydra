"""Part 2 per-network floors (pub1/part2_boolean/network_floors.py) against the research repo's revision analysis
(tests/fixtures/network_floors_reference.json, from t2_boolean_floors.py).

The producer's outputs are compared exactly (same draws, same scipy path); skipped until it has run
(make part2-data). One floor is also recomputed here so the parity holds without the outputs.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from hydra_jacobian.config import outputs_dir
from pub1.part2_boolean import network_floors as nfl

REF = json.loads((Path(__file__).parent / "fixtures" / "network_floors_reference.json").read_text())
OUT = outputs_dir() / "pub1" / "network_floors"


def test_comparisons_and_networks_match_the_reference():
    assert sorted(nfl.NETWORKS) == sorted(REF["floors"])
    assert {cid: (a, b) for cid, _, a, b in nfl.COMPARISONS} == {
        cid: (c["network_1"], c["network_2"]) for cid, c in REF["comparisons"].items()}


def test_one_floor_recomputed_is_bit_identical():
    r = nfl.floor_job("phase3_AND_mean_N2rewired2|B_ablated")
    assert r["floor"] == REF["floors"]["phase3_AND_mean_N2rewired2|B_ablated"]
    assert np.array_equal(r["pair_dws"], REF["pair_dws"]["phase3_AND_mean_N2rewired2|B_ablated"])


@pytest.fixture(scope="module")
def produced():
    path = OUT / "network_floors.json"
    if not path.exists():
        pytest.skip(f"{path} not found (run make part2-data)")
    return json.loads(path.read_text()), np.load(OUT / "floor_pair_dws.npz")


def test_floors_and_pair_dws_equal_the_reference(produced):
    nf, pair = produced
    assert nf["floors"] == REF["floors"]
    for k, v in REF["pair_dws"].items():
        assert np.array_equal(pair[k.replace("|", "__")], v), k


def test_comparisons_equal_the_reference(produced):
    nf, _ = produced
    for cid, ref in REF["comparisons"].items():
        got = nf["comparisons"][cid]
        assert (got["dW"], got["floor"], got["above_floor"]) == (ref["dW"], ref["floor"], ref["above_floor"]), cid


def test_every_verdict_is_the_same_against_the_old_single_floor(produced):
    """The per-network floors change no above/below verdict from the single AND_mean N2_duplicate floor (Table 1, Fig 6),
    or from the xor3_A floor (Fig 8b)."""
    nf, _ = produced
    for cid, c in nf["comparisons"].items():
        old = nf["floors"]["xor3_A" if cid.startswith("fig8b") else "phase2_AND_mean_N2"]
        assert c["above_floor"] == (c["dW"] > old), cid
