"""Part 3 per-ablation floors (pub1/part3_ablation/ablation_floors.py) against the research repo's revision analysis
(tests/fixtures/ablation_floors_reference.csv.gz, from t3_ablation_floors.py / t3_resume.py) and the Fig 10-12 floors.

The producer's outputs are skipped until it has run (make part3-floors). One intact and one ablated floor are also
recomputed here.
"""

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hydra_jacobian.config import outputs_dir
from pub1.part3_ablation import ablation_floors as af

FIX = Path(__file__).parent / "fixtures"
TOL = 1e-15  # sorted-draw vs scipy floors differ by summation order only
KEY = ["W", "seed", "layer", "unit"]


def _csv_gz(path: Path) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(gzip.decompress(path.read_bytes())), float_precision="round_trip")


REF = _csv_gz(FIX / "ablation_floors_reference.csv.gz").set_index(KEY).sort_index()


def test_recomputed_intact_and_ablated_floor_match_the_reference():
    Ws = af.weights_of(0, 16)
    (_, fi, m_i), (fa, m_a) = af.intact_job((0, 16)), af.floor_of(Ws, 2, 3)
    assert m_i == m_a == "sorted"
    ref = REF.loc[(16, 0, 2, 3)]
    assert abs(fi - ref.floor_intact) <= TOL and abs(fa - ref.floor_ablated) <= TOL


@pytest.fixture(scope="module")
def produced() -> pd.DataFrame:
    path = outputs_dir() / "pub1" / "ablation_floors" / "ablation_floors.csv"
    if not path.exists():
        pytest.skip(f"{path} not found (run make part3-floors)")
    return pd.read_csv(path, float_precision="round_trip").set_index(KEY).sort_index()


def test_every_ablation_matches_the_reference(produced):
    assert produced.index.equals(REF.index) and len(produced) == 480
    assert (produced.unit_active == REF.unit_active).all()
    for col in ("dW", "floor_intact", "floor_ablated"):
        assert np.abs(produced[col] - REF[col]).max() <= TOL, col
    assert np.abs(produced["floor"] - REF.max_floor).max() <= TOL
    assert (produced.above_floor == REF.above_max_floor).all()


def test_intact_floors_equal_the_fig10_floors(produced):
    orig = _csv_gz(FIX / "pub1_originals" / "fig10fgh_ablations.csv.gz")
    orig["seed"] = orig.network_id.str.extract(r"seed(\d+)_W")[0].astype(int)
    stored = orig.groupby(["W", "seed"]).floor_p95.first()
    got = produced.groupby(["W", "seed"]).floor_intact.first()
    assert np.abs(got - stored.loc[got.index]).max() <= TOL


def test_never_active_ablations_have_exactly_the_intact_floor(produced):
    """Ablating a unit that is never active leaves every Jacobian unchanged, so both floors come from identical draws."""
    never = produced[~produced.unit_active]
    assert len(never) == 31 and (never.floor_ablated == never.floor_intact).all()
