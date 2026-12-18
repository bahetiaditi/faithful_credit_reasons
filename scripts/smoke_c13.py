"""C13: the model card draft, generated from results/ (validation numbers only).

    python scripts/smoke_c13.py            # build docs/MODEL_CARD.md from results/
    python scripts/smoke_c13.py --local    # also measure feature coverage by month on the 50k sample in data/

The coverage check looks for data-source changes inside the data: for the
features S0 and G2 rely on most, the share of applications with a value, month by
month; a change of 15 points or more between consecutive months (both with 500+
sampled applications) is listed. C12's reason drift found S0's top reason almost
absent before June 2019; this is how to see whether the data changed then.

Pass condition (REFERENCE.md C13): every Section 5.6 heading filled or marked pending.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import polars as pl

from fcr.config import load_config, repo_root, resolve_path
from fcr.eval.model_card import HEADINGS, PENDING, Evidence, missing_sections, render
from fcr.runinfo import changed_since, git_commit

COVERAGE_STEP = 0.15
MIN_MONTH_CASES = 500
TOP_G2 = 30


def models_dataset_commit(root: Path) -> str | None:
    """The dataset the production model was trained on, as C11 recorded it with the threshold.
    results/c07 only says which build was last committed there, which can lag (it did until C14)."""
    path = root / "results/c11/thresholds.json"
    return json.loads(path.read_text()).get("dataset_commit") if path.is_file() else None


def c07_consistency(root: Path) -> str | None:
    """A problem message if results/c07 describes a different dataset build than the models were trained on."""
    expected = models_dataset_commit(root)
    path = root / "results/c07/dataset_manifest.json"
    if expected is None or not path.is_file():
        return None
    built = json.loads(path.read_text())["commit"]
    if built != expected:
        return (f"results/c07 is from the {built} build but the models were trained on {expected}: commit the "
                f"c07_results.zip of the {expected} build (fcr-build output) so the card's feature counts match")
    return None


def coverage_check(root: Path, data_dir: Path) -> tuple[list[dict], list[dict], list[str]]:
    sample = pl.read_parquet(data_dir / "sample.parquet")
    s0 = json.loads((root / "results/c08/s0_metrics.json").read_text())["features"]
    with (root / "results/c10/g2_importance.csv").open() as f:
        g2 = [r["feature"] for r in csv.DictReader(f)][:TOP_G2]
    wanted = list(dict.fromkeys(s0 + g2))
    present = [f for f in wanted if f in sample.columns]
    missing = [f for f in wanted if f not in sample.columns]
    monthly = (sample.with_columns(pl.col("date_decision").cast(pl.String).str.slice(0, 7).alias("month"))
               .group_by("month").agg(pl.len().alias("cases"), *[pl.col(f).is_not_null().mean().alias(f) for f in present])
               .sort("month"))
    rows, breaks = [], []
    for f in present:
        prev = None
        for r in monthly.select("month", "cases", f).iter_rows(named=True):
            rows.append({"feature": f, "month": r["month"], "cases": r["cases"], "coverage": r[f]})
            if prev and prev["cases"] >= MIN_MONTH_CASES and r["cases"] >= MIN_MONTH_CASES \
                    and abs(r[f] - prev[f]) >= COVERAGE_STEP:
                breaks.append({"feature": f, "month": r["month"], "before": prev[f], "after": r[f],
                               "change": r[f] - prev[f], "cases_before": prev["cases"], "cases_after": r["cases"]})
            prev = r
    return rows, breaks, missing


# Results that depend on the reason-group map, the recourse levers or the explanation code. If any input of a result
# changed after the commit it was produced at, the result describes an older map and must be rerun.
_EXPLAIN = ["configs/reason_groups.yaml", "src/fcr/explain"]
EXPLAIN_INPUTS = {
    "c15": _EXPLAIN,
    "c16": _EXPLAIN + ["configs/recourse.yaml"],
    "c17": _EXPLAIN + ["configs/recourse.yaml"],
    "c17_1": _EXPLAIN,
    # C18 runs the verifier on template letters: it imports fcr.generate.template only, not the LLM-letter modules
    # (letters.py, devrun.py, grounded.py), whose C24 changes do not touch what C18 computes.
    "c18": _EXPLAIN + ["configs/recourse.yaml", "configs/verifier.yaml", "src/fcr/verify",
                       "src/fcr/generate/template.py"],
    "c23": _EXPLAIN + ["src/fcr/eval/llm_set.py"],
    "c23_1": _EXPLAIN + ["configs/recourse.yaml"],
}


def stale_explain_results(root: Path) -> tuple[list[str], list[str]]:
    """(problems, notes): explanation results produced before a change to the map, levers or explanation code."""
    problems, notes = [], []
    for name, inputs in EXPLAIN_INPUTS.items():
        path = root / "results" / name / f"{name}_summary.json"
        if not path.is_file():
            continue
        commit = json.loads(path.read_text()).get("commit", "")
        changed = changed_since(commit, inputs, root)
        if changed is None:
            notes.append(f"results/{name}: produced at {commit or 'an unknown commit'}, which git cannot compare")
        elif changed:
            problems.append(f"results/{name} were produced at {commit}, before later changes to the reason-group map, "
                            "levers or explanation code: rerun it on Kaggle at the current commit")
    return problems, notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", action="store_true", help="also run the coverage check on data/sample.parquet")
    args = parser.parse_args()
    root = repo_root()
    cfg = load_config()
    print(f"commit {git_commit()}")
    failures: list[str] = []

    if args.local:
        data_dir = resolve_path(cfg.paths.local_data_dir)
        if not (data_dir / "sample.parquet").is_file():
            print(f"no sample in {data_dir}; install it with smoke_c07.py --local --bundle <fcr_sample.zip>")
            return 1
        manifest = json.loads((data_dir / "dataset_manifest.json").read_text())
        expected = models_dataset_commit(root)
        if manifest["commit"] != expected:
            print(f"NOTE: the sample was built at {manifest['commit']}, the models were trained on {expected}; "
                  "install the newest fcr_sample.zip for an exact match")
        rows, breaks, missing = coverage_check(root, data_dir)
        out = root / "results" / "c13"
        out.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows).write_csv(out / "coverage_by_month.csv")
        pl.DataFrame(breaks, schema={"feature": pl.String, "month": pl.String, "before": pl.Float64, "after": pl.Float64,
                                     "change": pl.Float64, "cases_before": pl.Int64, "cases_after": pl.Int64}
                     ).write_csv(out / "coverage_breaks.csv")
        print(f"\n== Coverage by month ({len({r['feature'] for r in rows})} features of S0 and G2's top {TOP_G2}; "
              f"steps of {COVERAGE_STEP:.0%}+ between months with {MIN_MONTH_CASES}+ sampled applications)")
        for b in sorted(breaks, key=lambda b: -abs(b["change"]))[:12]:
            print(f"  {b['feature']:<46} {b['month']}  {b['before']:.0%} -> {b['after']:.0%}")
        if not breaks:
            print("  none")
        if missing:
            print(f"  not in this sample (older build): {', '.join(missing)}")

    stale = c07_consistency(root)
    if stale:
        failures.append(stale)
    old, notes = stale_explain_results(root)
    failures += old
    for n in notes:
        print(f"NOTE: {n}")
    card = render(Evidence.load(root), git_commit())
    problems = missing_sections(card)
    failures += problems
    path = root / "docs" / "MODEL_CARD.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(card)
    print(f"\n== Model card: {path} ({len(card):,} characters)")
    for h in HEADINGS:
        body = card.split(f"## {h}\n", 1)[1].split("\n## ", 1)[0].strip()
        state = "pending" if body.startswith(PENDING) else "filled"
        print(f"  {h:<46} {state}")
    if "test-week" in card.lower() and "C23" not in card:
        failures.append("the card mentions test-week results without deferring them to C23")

    print("\n== Result")
    if failures:
        print("SMOKE FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
