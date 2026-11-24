"""Write docs/pub_claims.md: every pub-1 claim (from outputs/pub1/<figure>/claims.json) with its pub location, produced
value, expected pub value (tests/pub_claims_expected.json), producer, and status; plus the pub statements no producer
covers (classified) and the thresholds chosen for qualitative claims, both from docs/pub_claims_review.json.

Run after `make all-data` (or `make pub-check`). Usage (from the repository root): python scripts/pub_claims_table.py
"""

from __future__ import annotations

import json
import sys

from hydra_jacobian.config import REPO_ROOT, outputs_dir

sys.path.insert(0, str(REPO_ROOT))
from tests.test_pub_claims import _matches  # noqa: E402, I001  (the test's comparison rules; one code path)

PRODUCERS = {
    "fig2": "pub1/part1_xnor/fig2_data.py", "fig3": "pub1/part1_xnor/fig3_data.py", "fig4": "pub1/part1_xnor/fig4_data.py",
    "fig5": "pub1/part2_boolean/fig5_data.py", "fig6": "pub1/part2_boolean/fig6_data/export.py",
    "fig7": "pub1/part2_boolean/fig7_data/export.py", "fig8": "pub1/part2_boolean/fig8_data/export.py",
    "table1": "pub1/part2_boolean/table1_data.py", "network_floors": "pub1/part2_boolean/network_floors.py",
    "fig9": "pub1/part3_ablation/fig9_data.py", "ablation_floors": "pub1/part3_ablation/ablation_floors.py",
    "fig10_11_12": "pub1/part3_ablation/fig10_11_12_data/export.py",
    "fig6_duplicate_ablation": "pub1/part2_boolean/fig6_data/export_duplicate_ablation.py",
    "fig10_11_12_orthogonal": "pub1/part3_ablation/fig10_11_12_data/export_orthogonal_overturn.py",
}
ORDER = ["fig2", "fig3", "fig4", "fig5", "fig6", "fig6_duplicate_ablation", "table1", "network_floors", "fig7", "fig8",
         "fig9", "fig10_11_12", "fig10_11_12_orthogonal", "ablation_floors"]

# Uncovered pub statements (with their classification) and the thresholds chosen for qualitative claims live in a
# data file, so the generated sections are edited there, not here.
REVIEW = REPO_ROOT / "docs" / "pub_claims_review.json"
CLASSES = {"NEEDS PRODUCER", "COVERED ELSEWHERE", "QUALITATIVE", "LITERATURE", "METHODS EDIT"}


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def _cell(v: object) -> str:
    return str(v).replace("|", "\\|")


def _threshold(exp: dict) -> tuple[str, list[float]]:
    """Display form of a ge/le/abs/range expectation and its cutoff(s)."""
    kind, _, arg = exp["match"].partition(":")
    v = float(exp["pub_value"])
    if kind == "ge":
        return f"≥ {v:.10g}", [v]
    if kind == "le":
        return f"≤ {v:.10g}", [v]
    if kind == "abs":
        t = float(arg)
        return f"{v:.10g} ± {t:.10g}", [v - t, v + t]
    if kind == "range":
        lo, hi = (float(x) for x in arg.split(","))
        return f"{lo:.10g} to {hi:.10g}", [lo, hi]
    raise ValueError(f"threshold rows need a ge/le/abs/range match, got {exp['match']!r}")


def review_sections(expected: dict, produced: dict) -> list[str]:
    review = json.loads(REVIEW.read_text())
    frac = float(review["close_call_fraction"])
    unc = review["uncovered"]
    bad = [u["classification"] for u in unc if u["classification"] not in CLASSES]
    if bad:
        raise ValueError(f"unknown classification(s) {bad} in {REVIEW.name}")
    counts = {c: sum(u["classification"] == c for u in unc) for c in sorted(CLASSES)}
    lines = ["", "## Uncovered", "",
             f"Pub statements no claim checks directly, from `docs/{REVIEW.name}`. COVERED ELSEWHERE rows are kept for",
             "traceability; the note cites the claim or test that supports them.", "",
             "| Pub location | Statement | Classification | Status | Note |", "|---|---|---|---|---|"]
    for u in unc:
        status = "covered" if u["classification"] == "COVERED ELSEWHERE" else "uncovered"
        lines.append(f"| {_cell(u['location'])} | {_cell(u['statement'])} | {u['classification']} | {status} | "
                     f"{_cell(u['note'])} |")
    lines += ["", "Classification counts: " + ", ".join(f"{c} {n}" for c, n in counts.items()) + "."]
    lines += ["", "## Thresholds for author review", "",
              "Every threshold chosen for a qualitative (or proposed-wording) statement in",
              "`tests/pub_claims_expected.json`. Close call: the observed value is within "
              f"{frac:.0%} of a cutoff (|observed − cutoff| ≤ {frac:g}·|cutoff|).", "",
              "| Claim | Pub phrase | Pub location | Threshold | Observed | Close call | Rationale |",
              "|---|---|---|---|---|---|---|"]
    listed = set()
    for t in review["thresholds"]:
        key = t["key"]
        listed.add(key)
        if key not in expected:
            raise KeyError(f"{REVIEW.name}: {key} is not in tests/pub_claims_expected.json")
        shown, cutoffs = _threshold(expected[key])
        c = produced.get(key)
        if c is None:
            obs, loc, close = "not run", "—", "—"
        else:
            o = float(c["value"])
            obs, loc = f"{o:.6g}", _cell(c["pub_text_location"])
            close = "close call" if any(abs(o - k) <= frac * abs(k) for k in cutoffs) else ""
        lines.append(f"| `{key}` | {_cell(t['phrase'])} | {loc} | {shown} | {obs} | {close} | {_cell(t['rationale'])} |")
    excluded = {e["key"]: e["reason"] for e in review.get("threshold_excluded", [])}
    missing = [k for k, e in expected.items() if e["match"].partition(":")[0] in ("ge", "le", "abs", "range")
               and k not in listed and k not in excluded]
    if missing:
        raise KeyError(f"ge/le/abs/range expectations neither listed nor excluded in {REVIEW.name}: {missing}")
    if excluded:
        lines += ["", "Not listed (stated numbers, not chosen thresholds): "
                  + "; ".join(f"`{k}` ({r})" for k, r in excluded.items()) + "."]
    return lines


def main() -> None:
    expected = json.loads((REPO_ROOT / "tests" / "pub_claims_expected.json").read_text())["claims"]
    out = outputs_dir() / "pub1"
    lines = ["# Pub 1 claims", "",
             "**Locations cite the pre-publication draft** (its line numbers and section names); they are to be "
             "updated to published figure references.", "",
             "Generated by `scripts/pub_claims_table.py` from `outputs/pub1/<figure>/claims.json` and",
             "`tests/pub_claims_expected.json` (the same comparison as `tests/test_pub_claims.py`). \"Pub value\" is the",
             "value the test expects; where it differs from the current draft, the note says so.",
             "", "| Claim | Pub location | Value | Pub value (match) | Producer | Status |", "|---|---|---|---|---|---|"]
    n_pass = n_fail = 0
    produced: dict = {}
    for fig in ORDER:
        path = out / fig / "claims.json"
        if not path.exists():
            lines.append(f"| {fig}/* | — | — | — | `{PRODUCERS[fig]}` | not run |")
            continue
        for c in json.loads(path.read_text()):
            key = f"{fig}/{c['name']}"
            produced[key] = c
            exp = expected.get(key)
            if exp is None:
                status = "no expectation"
            elif _matches(c["value"], exp["pub_value"], exp["match"]):
                status, n_pass = "pass", n_pass + 1
            else:
                status, n_fail = "FAIL", n_fail + 1
            pub = "—" if exp is None else f"{_fmt(exp['pub_value'])} ({exp['match']})" + (
                f"; {exp['note']}" if exp.get("note") else "")
            loc = c["pub_text_location"].replace("|", "\\|")
            lines.append(f"| `{key}` | {loc} | {_fmt(c['value'])} | {pub} | `{PRODUCERS[fig]}` | {status} |")
    lines += ["", f"{n_pass} pass, {n_fail} fail."]
    lines += review_sections(expected, produced)
    (REPO_ROOT / "docs" / "pub_claims.md").write_text("\n".join(lines) + "\n")
    print(f"{n_pass} pass, {n_fail} fail; wrote docs/pub_claims.md")


if __name__ == "__main__":
    main()
