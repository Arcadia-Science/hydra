"""Copy the ORIGINAL pub 1 data exports into tests/fixtures/pub1_originals/ (gzip) for producer parity tests.

For regeneration only; not part of the test suite. Reads hydra/ and never writes to it (no imports from hydra/).
Sources: hydra/data/fig{6,7,8,10}*.{csv,json} (scripts/tier2/export_fig{6,7,8}_*.py,
scripts/function_a/export_fig10_data.py), results/tier2/part2_figures/fig5d_polytope_collapse.csv
(scripts/tier2/fig5d_polytope_collapse.py), outputs/function_a/same_quadrant_orthogonal_stats.csv
(scripts/function_a/same_quadrant_orthogonal.py; Fig 3), and data/function_a_polytope_count_vs_width.csv
(scripts/plot_function_a_polytope_count_vs_width.py; Fig 4c).

Usage (from the repository root): python scripts/make_golden_pub1.py [path/to/hydra]
"""

from __future__ import annotations

import gzip
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
HYDRA = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1] / "hydra"
OUT = HERE.parent / "tests" / "fixtures" / "pub1_originals"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    srcs = sorted((HYDRA / "data").glob("fig*.csv")) + sorted((HYDRA / "data").glob("fig*_meta.json"))
    srcs.append(HYDRA / "results/tier2/part2_figures/fig5d_polytope_collapse.csv")
    srcs.append(HYDRA / "outputs/function_a/same_quadrant_orthogonal_stats.csv")
    srcs.append(HYDRA / "data/function_a_polytope_count_vs_width.csv")
    for p in srcs:
        (OUT / (p.name + ".gz")).write_bytes(gzip.compress(p.read_bytes(), mtime=0))
        print(p.relative_to(HYDRA))
    print(f"wrote {len(srcs)} files to {OUT}")


if __name__ == "__main__":
    main()
