"""C12: monitoring on validation weeks: weekly Gini, PSI, reason drift, fairness slices.

    python scripts/smoke_c12.py                 # on Kaggle: fcr-build output + the models Dataset from C11
    python scripts/smoke_c12.py --local
    python scripts/smoke_c12.py --synthetic

Uses the three calibrated models and thresholds C11 saved (refits nothing on
Kaggle). Test weeks are never read; the test-week versions of these tables come
with the final evaluation (C23).

    weekly Gini     per validation week, per model; slope and residual spread reported separately
    PSI             the production score and its 30 highest-gain features, training weeks
                    against each validation month
    reason drift    S0's first adverse reason (points below maximum) by month, training and
                    validation; the same table for SHAP reasons follows in C16
    fairness        approval rate, adverse impact ratio, default rate and mean PD by age band,
                    sex, family status and disability-coded income type, for each model at its
                    own threshold (measurement only, Section 5.5)

Writes c12_results.zip (aggregates only): weekly_gini.csv, gini_trend.json,
weekly_gini.png, psi.csv, psi.png, reason_drift.csv, fairness.csv, c12_summary.json.

Pass condition (REFERENCE.md C12): tables and figures on validation weeks only.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter

import numpy as np
import polars as pl

from fcr.config import load_config
from fcr.data.dataset import LEVELS
from fcr.eval import figures
from fcr.eval import monitoring as mon
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import NAMES, PRODUCTION, load_suite
from fcr.runinfo import git_commit, peak_rss_gb

TOP_PSI_FEATURES = 30
REASON_SAMPLE_PER_MONTH = 20000
ATTRIBUTES = ("age_band", "sex", "family_status", "disability_income_type")


def month(df: pl.DataFrame) -> pl.Series:
    return df["date_decision"].cast(pl.String).str.slice(0, 7)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    run = open_run(load_config(), mode_from_args(args))
    if run is None:
        return 1
    cfg, table, train, validation = run.cfg, run.table, run.train, run.validation
    for frame in (train, validation):
        assert_no_test(frame, cfg)
    print(f"mode: {run.label}   commit {git_commit()}   features {run.directory}")
    print(f"dataset built at {table.manifest['commit']}; train {train.height:,} / validation {validation.height:,}")
    features = table.features
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    for name, m in suite.models.items():
        print(f"  {name}: {m.source}   threshold: raw >= {m.threshold.raw_threshold:.4f} (tau {m.threshold.tau:.2%})")
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here (no saved model); numbers are for exercising the code")
    failures: list[str] = []

    raw = {n: {"train": suite.models[n].raw(train), "validation": suite.models[n].raw(validation)} for n in NAMES}
    y_val = validation["target"].to_numpy()

    # --- weekly Gini -------------------------------------------------------------------
    weekly, trends = {}, {}
    print("\n== Weekly Gini on validation weeks (slope and residual spread reported separately)")
    print(f"  {'model':<6}{'weeks':>6}{'mean':>8}{'min':>8}{'max':>8}{'slope/week':>12}{'resid sd':>10}")
    for n in NAMES:
        weekly[n] = mon.weekly_gini(validation["WEEK_NUM"].to_numpy(), y_val, raw[n]["validation"])
        trends[n] = mon.gini_trend(weekly[n])
        t = trends[n]
        print(f"  {n:<6}{t['weeks']:>6}{t['mean_gini']:>8.3f}{t.get('min_gini', float('nan')):>8.3f}"
              f"{t.get('max_gini', float('nan')):>8.3f}{t['slope_per_week']:>+12.4f}{t['residual_sd']:>10.4f}")
    lo, hi = cfg.split.validation_weeks
    weeks_seen = set().union(*(set(w["week"].to_list()) for w in weekly.values()))
    if not weeks_seen <= set(range(lo, hi + 1)):
        failures.append(f"weekly Gini includes weeks outside validation: {sorted(weeks_seen - set(range(lo, hi + 1)))}")
    t_train = mon.gini_trend(mon.weekly_gini(train["WEEK_NUM"].to_numpy(), train["target"].to_numpy(), raw[PRODUCTION]["train"]))
    print(f"  for context, {PRODUCTION} on training weeks (in-sample): mean {t_train['mean_gini']:.3f}, "
          f"slope {t_train['slope_per_week']:+.4f}, resid sd {t_train['residual_sd']:.4f}")

    # --- PSI -------------------------------------------------------------------------------
    booster = suite.production.booster
    if booster is not None:
        gain = dict(zip(booster.feature_name(), booster.feature_importance("gain")))
        top = sorted(features, key=lambda f: -gain.get(f, 0.0))[:TOP_PSI_FEATURES]
    else:
        top = features[:TOP_PSI_FEATURES]
    val_months = sorted(month(validation).unique().to_list())
    train_month, val_month = month(train), month(validation)
    psi_rows = []
    score_train = pl.Series(raw[PRODUCTION]["train"])
    for m in val_months:
        mask = val_month == m
        psi_rows.append({"name": "score", "kind": "score", "month": m, "cases": int(mask.sum()),
                         "psi": mon.psi(score_train, pl.Series(raw[PRODUCTION]["validation"][mask.to_numpy()]))})
        part = validation.filter(mask)
        for f in top:
            kind = "category" if f in categorical else "numeric"
            psi_rows.append({"name": f, "kind": kind, "month": m, "cases": part.height,
                             "psi": mon.psi(train[f], part[f], kind)})
    psi_df = pl.DataFrame(psi_rows)
    worst = psi_df.group_by("name").agg(pl.col("psi").max(), pl.col("month").sort_by("psi").last().alias("worst_month"))
    print(f"\n== PSI: training weeks against each validation month ({', '.join(val_months)}); "
          f"score + {len(top)} highest-gain features of {PRODUCTION}")
    score_line = psi_df.filter(pl.col("name") == "score").sort("month")
    print("  score: " + "   ".join(f"{r['month']} {r['psi']:.3f} ({mon.psi_band(r['psi'])})" for r in score_line.iter_rows(named=True)))
    bands = Counter(mon.psi_band(v) for v in worst.filter(pl.col("name") != "score")["psi"].to_list())
    print(f"  features at their worst month: {bands.get('stable', 0)} stable, {bands.get('moderate shift', 0)} moderate, "
          f"{bands.get('major shift', 0)} major")
    for r in worst.filter(pl.col("name") != "score").sort("psi", descending=True).head(6).iter_rows(named=True):
        print(f"    {r['name']:<46} {r['psi']:.3f} in {r['worst_month']} ({mon.psi_band(r['psi'])})")

    # --- reason drift (S0) ------------------------------------------------------------
    s0m = suite.models["S0"]
    both = pl.concat([train.with_columns(pl.lit("train").alias("period")),
                      validation.with_columns(pl.lit("validation").alias("period"))], how="vertical_relaxed")
    both = both.with_columns(month(both).alias("month"))
    rng = np.random.default_rng(cfg.project.seed)
    drift_rows = []
    for (m, period), part in sorted(both.group_by("month", "period"), key=lambda kv: kv[0]):
        if part.height > REASON_SAMPLE_PER_MONTH:
            part = part[np.sort(rng.choice(part.height, REASON_SAMPLE_PER_MONTH, replace=False)).tolist()]
        rejected = part.filter(pl.Series(s0m.rejects(part)))
        if rejected.height == 0:
            continue
        first = Counter(r[0][0] for r in s0m.s0.reasons(rejected, cfg.explain.max_reasons) if r)
        for f, c in first.items():
            drift_rows.append({"month": m, "period": period, "sampled": part.height, "rejected": rejected.height,
                               "feature": f, "first_reason_share": c / rejected.height})
    drift = pl.DataFrame(drift_rows)
    top_reasons = (drift.group_by("feature").agg(pl.col("first_reason_share").mean()).sort("first_reason_share", descending=True)
                   .head(4)["feature"].to_list())
    pivot = drift.filter(pl.col("feature").is_in(top_reasons)).pivot(on="feature", index=["month", "period"],
                                                                      values="first_reason_share").sort("month").fill_null(0)
    print(f"\n== Reason drift: S0's first adverse reason by month (share of that month's S0 rejections)")
    print("  month    period      " + "".join(f"{f[:22]:>24}" for f in top_reasons))
    for r in pivot.iter_rows(named=True):
        print(f"  {r['month']}  {r['period']:<11} " + "".join(f"{r.get(f, 0):>24.1%}" for f in top_reasons))

    # --- fairness slices --------------------------------------------------------------------
    slices = run.table.slices.join(validation.select("case_id"), on="case_id", how="semi")
    val_slices = validation.select("case_id", "target").join(slices, on="case_id", how="left").with_columns(
        mon.age_band(pl.col("age_years")).alias("age_band"),
        pl.col("disability_income_type").cast(pl.String).replace({"true": "disability-coded", "false": "other"}))
    fair_rows = []
    for n in NAMES:
        approved = ~suite.models[n].threshold.rejects(raw[n]["validation"])
        frame = val_slices.with_columns(pl.Series("approved", approved),
                                        pl.Series("pd", suite.models[n].calibrator.predict(raw[n]["validation"])))
        for a in ATTRIBUTES:
            fair_rows.append(mon.slice_table(frame, a).with_columns(pl.lit(n).alias("model")))
    fairness = pl.concat(fair_rows, how="vertical_relaxed").select("model", pl.exclude("model"))
    print(f"\n== Fairness slices on validation weeks ({PRODUCTION} at its threshold; measurement only)")
    print(f"  {'attribute':<24}{'group':<22}{'cases':>8}{'approved':>10}{'AIR':>7}{'default':>9}{'mean PD':>9}")
    for r in fairness.filter(pl.col("model") == PRODUCTION).iter_rows(named=True):
        flag = "  < 4/5" if r["below_four_fifths"] else ("  (too small to judge)" if not r["judged"] else "")
        air = f"{r['adverse_impact_ratio']:.2f}" if r["adverse_impact_ratio"] is not None else "-"
        print(f"  {r['attribute']:<24}{r['group']:<22}{r['cases']:>8,}{r['approval_rate']:>10.1%}{air:>7}"
              f"{r['default_rate']:>9.2%}{r['mean_pd']:>9.2%}{flag}")
    flagged = fairness.filter(pl.col("below_four_fifths"))
    print(f"  groups below the four-fifths line, any model: {flagged.height} "
          f"({', '.join(sorted(set(f'{r[0]}:{r[1]}' for r in flagged.select('model', 'group').iter_rows())))})"
          if flagged.height else "  no judged group below the four-fifths line for any model")
    overall = 1 - suite.production.threshold.rejects(raw[PRODUCTION]["validation"]).mean()
    if abs(overall - cfg.model.target_approval_rate) > 0.002 and run.mode == "real":
        failures.append(f"validation approval {overall:.4f} differs from C11's target; models or data changed")
    if set(fairness["attribute"].unique()) != set(ATTRIBUTES):
        failures.append("a fairness attribute is missing")

    # --- write ----------------------------------------------------------------------------
    results = run.work / "c12_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    pl.concat([w.with_columns(pl.lit(n).alias("model")) for n, w in weekly.items()]).write_csv(results / "weekly_gini.csv")
    (results / "gini_trend.json").write_text(json.dumps({**trends, f"{PRODUCTION}_train_in_sample": t_train}, indent=1))
    figures.plot_weekly_gini(weekly, results / "weekly_gini.png", "Weekly Gini on validation weeks (out-of-time)")
    psi_df.write_csv(results / "psi.csv")
    figures.plot_psi(worst.select("name", "psi"), results / "psi.png",
                     f"Population stability of the {PRODUCTION} score and its top {len(top)} features")
    drift.write_csv(results / "reason_drift.csv")
    fairness.write_csv(results / "fairness.csv")
    summary = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label,
               "models": {n: m.source for n, m in suite.models.items()}, "gini_trend": trends,
               "score_psi": {r["month"]: r["psi"] for r in score_line.iter_rows(named=True)},
               "features_psi_bands": dict(bands), "fairness_flags": flagged.height,
               "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
               "failures": failures}
    (results / "c12_summary.json").write_text(json.dumps(summary, indent=1))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)

    print(f"\nbundle: {bundle}   elapsed {summary['elapsed_s']}s   peak memory {summary['peak_memory_gb']} GB")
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
