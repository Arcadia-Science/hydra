"""Library-level pub-1 checks that are not a single figure's claims (those live in each producer's claims.json and
tests/test_pub_claims.py): the Part 3 ablation rows row by row against the original. The Fig 4d / 4e checks moved to
pub1/part1_xnor/fig4_data.py claims (d_relu_P_all_4, d_modes_along_axes, d_max_mode_deviation_from_axis_deg,
e_w_star_relu, e_w_star_silu, e_*_plateau_*).
"""

import pytest

# ---------------------------------------------------------------- Part 3: single-unit ablation (15 ReLU networks)


def _part3_rows():
    from pathlib import Path

    import numpy as np

    from hydra_jacobian.ablation import single_unit_ablations
    from hydra_jacobian.jacobian import uniform_inputs

    g = np.load(Path(__file__).parent / "fixtures" / "polytopes_golden.npz")
    x = uniform_inputs()
    out = []
    for w in (8, 16, 24):
        for s in range(5):
            rows, _ = single_unit_ablations([g[f"relu_s{s}_w{w}_w{i}"].astype(np.float64) for i in range(3)], x)
            out += [(s, w, r) for r in rows]
    return out


@pytest.fixture(scope="module")
def part3():
    return _part3_rows()


def test_part3_rows_match_original_ablation_results(part3):
    from pathlib import Path

    import numpy as np

    from .test_ablation import assert_row_matches

    golden = np.load(Path(__file__).parent / "fixtures" / "ablation_golden.npz")
    assert len(part3) == len(golden["p3_seed"]) == 480
    index = {(int(golden["p3_seed"][i]), int(golden["p3_width"][i]), int(golden["p3_layer"][i]), int(golden["p3_unit"][i])): i
             for i in range(480)}
    assert len(index) == 480
    for s, w, r in part3:
        assert_row_matches(golden, index[(s, w, r.layer, r.unit)], r)
