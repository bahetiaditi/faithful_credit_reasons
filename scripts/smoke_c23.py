"""C23: the one-time test-week model run, and the frozen LLM evaluation set (Sections 7.1, 7.5).

    python scripts/smoke_c23.py                 # on Kaggle: fcr-build output + the models Dataset (minutes)
    python scripts/smoke_c23.py --local         # on the Mac: re-derives the LLM set from the sample, checks it
    python scripts/smoke_c23.py --synthetic

Test weeks (78-91) are read here for the first time. Nothing is fitted or tuned: S0, G1 and G2 are scored with the
calibrators and thresholds C11 fitted on validation weeks, and the numbers are reported beside validation's.

Part 1, the models on test weeks (Kaggle; locally the sample's test rows exercise the code only):
    discrimination  ROC-AUC, Gini, PR-AUC, KS; validation beside test
    calibration     Brier, ECE, observed rate against mean PD, calibration slope and intercept
    decision        approval rate at each model's validation threshold, default rate among the approved, defaults
                    caught (rejected)
    weekly Gini     per test week; slope and residual spread
    PSI             the production score, training weeks against each test month and validation against test; its
                    30 highest-gain features, validation against test
    fairness        approval rate, adverse impact ratio, default rate and mean PD by age band, sex, family status and
                    disability-coded income type, each model at its own threshold (measurement only, Section 5.5)

Part 2, the LLM evaluation set (fcr.eval.llm_set): 300 rejected test-week applicants of the 50k sample, stratified
by top-1 reason group, explained exactly as the Mac explains them (references from the sample's training rows), and
the 15 hand-annotated applicants among them. Only fingerprints and stratum counts are written to results; ids never
leave Kaggle. On Kaggle the same 300 are also explained against production G2's full-data references (C14), and
the agreement of their reasons is reported: it measures how far the Mac's explanations, which C24 verifies against,
are from the production setup's. On the Mac, --local re-derives the set and must match results/c23's fingerprints;
it then writes the ids to data/c23_llm_set.json (local only) for C24.

Used once (Section 7.5): on Kaggle the run refuses if results/c23/c23_summary.json is already committed, unless
FCR_C23_RERUN=1 (for an interrupted or failed run; the summary records it). Claim 3 on test weeks follows in C23.1.

Writes c23_results.zip (aggregates only): c23_summary.json, test_metrics.csv, weekly_gini_test.csv, psi_test.csv,
fairness_test.csv, llm_set_strata.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from fcr.config import load_config, repo_root
from fcr.data.dataset import LEVELS
from fcr.eval import llm_set as LS
from fcr.eval import monitoring as mon
from fcr.eval.metrics import discrimination
from fcr.explain import groups as grp
from fcr.explain.pipeline import attribute, prepare
from fcr.models import calibration as cal
from fcr.models.guard import assert_no_test
from fcr.models.runs import open_final
from fcr.models.suite import NAMES, PRODUCTION, load_suite
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify.verifier import VerifierConfig

TOP_PSI_FEATURES = 30
ATTRIBUTES = ("age_band", "sex", "family_status", "disability_income_type")
COMMITTED = Path("results") / "c23" / "c23_summary.json"
LOCAL_SET = Path("data") / "c23_llm_set.json"


def month(df: pl.DataFrame) -> pl.Series:
    return df["date_decision"].cast(pl.String).str.slice(0, 7)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    mode_name = "synthetic" if args.synthetic else "local" if args.local else "real"
    committed = repo_root() / COMMITTED
    rerun = os.environ.get("FCR_C23_RERUN", "").strip() == "1"
    if mode_name == "real" and committed.is_file() and not rerun:
        print(f"{COMMITTED} is committed: the test weeks have been read once already (Section 7.5). "
              "Set FCR_C23_RERUN=1 only to repeat an interrupted or failed run.")
        return 1
    cfg = load_config()
    fr = open_final(cfg, mode_name)
    if fr is None:
        return 1
    run, test = fr.run, fr.test
    cfg = run.cfg
    for frame in (run.train, run.validation):
        assert_no_test(frame, cfg)
    lo, hi = cfg.split.test_weeks
    print(f"mode: {run.label}   commit {git_commit()}   features {run.directory}" + ("   (RERUN)" if rerun else ""))
    print(f"dataset built at {run.table.manifest['commit']}; train {run.train.height:,} / validation "
          f"{run.validation.height:,} / test {test.height:,} (weeks {test['WEEK_NUM'].min()}-{test['WEEK_NUM'].max()})")
    failures: list[str] = []
    if test.height == 0:
        print("no test rows")
        return 1
    if test["WEEK_NUM"].min() < lo or test["WEEK_NUM"].max() > hi:
        failures.append(f"test rows outside weeks {lo}-{hi}")
    features = run.table.features
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    for name, m in suite.models.items():
        print(f"  {name}: {m.source}   threshold: raw >= {m.threshold.raw_threshold:.4f} (tau {m.threshold.tau:.2%})")
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here; the numbers exercise the code only")
    exercise = run.mode != "real"

    # --- part 1: the models on test weeks ----------------------------------------------------------------------
    raw = {n: {"validation": suite.models[n].raw(run.validation), "test": suite.models[n].raw(test)} for n in NAMES}
    ys = {"validation": run.validation["target"].to_numpy(), "test": test["target"].to_numpy()}
    rows = []
    for n in NAMES:
        m = suite.models[n]
        for split in ("validation", "test"):
            r, y = raw[n][split], ys[split]
            rej = m.threshold.rejects(r)
            rows.append({"model": n, "split": split, **discrimination(y, r),
                         **{f"cal_{k}": v for k, v in cal.report(m.calibrator.predict(r), y).items() if k != "cases"},
                         "approval_rate": float(1 - rej.mean()),
                         "approved_default_rate": float(y[~rej].mean()) if (~rej).any() else float("nan"),
                         "defaults_caught": float(rej[y == 1].mean()) if (y == 1).any() else float("nan")})
    metrics = pl.DataFrame(rows)
    print(f"\n== The models on test weeks, validation beside it (calibrators and thresholds from C11)"
          + ("   [sample rows: exercises the code only]" if exercise else ""))
    print(f"  {'model':<6}{'split':<12}{'cases':>10}{'ROC-AUC':>9}{'PR-AUC':>8}{'Brier':>9}{'ECE':>8}{'obs':>8}"
          f"{'mean PD':>9}{'slope':>7}{'approved':>10}{'appr. def':>10}{'caught':>8}")
    for r in rows:
        print(f"  {r['model']:<6}{r['split']:<12}{r['cases']:>10,}{r['roc_auc']:>9.4f}{r['pr_auc']:>8.4f}"
              f"{r['cal_brier']:>9.5f}{r['cal_ece']:>8.4f}{r['cal_observed_rate']:>8.2%}{r['cal_mean_pd']:>9.2%}"
              f"{r['cal_slope']:>7.2f}{r['approval_rate']:>10.1%}{r['approved_default_rate']:>10.2%}"
              f"{r['defaults_caught']:>8.1%}")
    by = {(r["model"], r["split"]): r for r in rows}
    print("  test minus validation ROC-AUC: " + ", ".join(
        f"{n} {by[(n, 'test')]['roc_auc'] - by[(n, 'validation')]['roc_auc']:+.4f}" for n in NAMES))

    weekly, trends = {}, {}
    print("\n== Weekly Gini on test weeks")
    print(f"  {'model':<6}{'weeks':>6}{'mean':>8}{'min':>8}{'max':>8}{'slope/week':>12}{'resid sd':>10}")
    for n in NAMES:
        weekly[n] = mon.weekly_gini(test["WEEK_NUM"].to_numpy(), ys["test"], raw[n]["test"])
        trends[n] = t = mon.gini_trend(weekly[n])
        print(f"  {n:<6}{t['weeks']:>6}{t['mean_gini']:>8.3f}{t.get('min_gini', float('nan')):>8.3f}"
              f"{t.get('max_gini', float('nan')):>8.3f}{t['slope_per_week']:>+12.4f}{t['residual_sd']:>10.4f}")
    weeks_seen = set().union(*(set(w["week"].to_list()) for w in weekly.values()))
    if not weeks_seen <= set(range(lo, hi + 1)):
        failures.append(f"weekly Gini includes weeks outside the test weeks: {sorted(weeks_seen - set(range(lo, hi + 1)))}")

    prod = suite.production
    raw_train = prod.raw(run.train)
    psi_rows = []
    test_month = month(test)
    for mth in sorted(test_month.unique().to_list()):
        mask = (test_month == mth).to_numpy()
        psi_rows.append({"name": "score", "kind": "score", "against": "train", "month": mth, "cases": int(mask.sum()),
                         "psi": mon.psi(pl.Series(raw_train), pl.Series(raw[PRODUCTION]["test"][mask]))})
    psi_rows.append({"name": "score", "kind": "score", "against": "validation", "month": "all", "cases": test.height,
                     "psi": mon.psi(pl.Series(raw[PRODUCTION]["validation"]), pl.Series(raw[PRODUCTION]["test"]))})
    if prod.booster is not None:
        gain = dict(zip(prod.booster.feature_name(), prod.booster.feature_importance("gain")))
        top = sorted(features, key=lambda f: -gain.get(f, 0.0))[:TOP_PSI_FEATURES]
    else:
        top = features[:TOP_PSI_FEATURES]
    for f in top:
        kind = "category" if f in categorical else "numeric"
        psi_rows.append({"name": f, "kind": kind, "against": "validation", "month": "all", "cases": test.height,
                         "psi": mon.psi(run.validation[f], test[f], kind)})
    psi_df = pl.DataFrame(psi_rows)
    print(f"\n== PSI of the {PRODUCTION} score and its top {len(top)} features")
    print("  score, training weeks against each test month: " + "   ".join(
        f"{r['month']} {r['psi']:.3f}" for r in psi_df.filter((pl.col("name") == "score") & (pl.col("against") == "train"))
        .iter_rows(named=True)))
    sv = psi_df.filter((pl.col("name") == "score") & (pl.col("against") == "validation"))["psi"][0]
    print(f"  score, validation against test: {sv:.3f} ({mon.psi_band(sv)})")
    feats = psi_df.filter(pl.col("name") != "score")
    bands = Counter(mon.psi_band(v) for v in feats["psi"].to_list())
    print(f"  features, validation against test: {bands.get('stable', 0)} stable, {bands.get('moderate shift', 0)} "
          f"moderate, {bands.get('major shift', 0)} major")
    for r in feats.sort("psi", descending=True).head(5).iter_rows(named=True):
        print(f"    {r['name']:<46} {r['psi']:.3f} ({mon.psi_band(r['psi'])})")

    test_slices = test.select("case_id", "target").join(fr.test_slices, on="case_id", how="left").with_columns(
        mon.age_band(pl.col("age_years")).alias("age_band"),
        pl.col("disability_income_type").cast(pl.String).replace({"true": "disability-coded", "false": "other"}))
    fair_rows = []
    for n in NAMES:
        approved = ~suite.models[n].threshold.rejects(raw[n]["test"])
        frame = test_slices.with_columns(pl.Series("approved", approved),
                                         pl.Series("pd", suite.models[n].calibrator.predict(raw[n]["test"])))
        for a in ATTRIBUTES:
            fair_rows.append(mon.slice_table(frame, a).with_columns(pl.lit(n).alias("model")))
    fairness = pl.concat(fair_rows, how="vertical_relaxed").select("model", pl.exclude("model"))
    print(f"\n== Fairness slices on test weeks ({PRODUCTION} at its threshold; measurement only)")
    print(f"  {'attribute':<24}{'group':<22}{'cases':>8}{'approved':>10}{'AIR':>7}{'default':>9}{'mean PD':>9}{'obs/pred':>9}")
    for r in fairness.filter(pl.col("model") == PRODUCTION).iter_rows(named=True):
        air = f"{r['adverse_impact_ratio']:.2f}" if r["adverse_impact_ratio"] is not None else "-"
        flag = "  < 4/5" if r["below_four_fifths"] else ("  (too small to judge)" if not r["judged"] else "")
        op = r["default_rate"] / r["mean_pd"] if r["mean_pd"] else float("nan")
        print(f"  {r['attribute']:<24}{r['group']:<22}{r['cases']:>8,}{r['approval_rate']:>10.1%}{air:>7}"
              f"{r['default_rate']:>9.2%}{r['mean_pd']:>9.2%}{op:>9.2f}{flag}")
    if set(fairness["attribute"].unique()) != set(ATTRIBUTES):
        failures.append("a fairness attribute is missing")

    # --- part 2: the LLM evaluation set ------------------------------------------------------------------------
    ids = fr.sample_ids.to_frame("case_id")
    sample_train = run.train.join(ids, on="case_id", how="semi")
    sample_test = test.join(ids, on="case_id", how="semi")
    gmap = grp.GroupMap.load()
    assignment = grp.assign(gmap, features, run.registry,
                            fallback="application_details" if run.mode == "synthetic" else None)
    es, gphi = LS.explain_sample(prod, sample_train, sample_test, cfg, assignment)
    strata = LS.strata_of(gphi, assignment.group_ids)
    want, annotate_n = cfg.evaluation.llm_eval_n, cfg.evaluation.annotate_per_condition
    n = want
    if len(strata) < want:
        if run.mode == "synthetic":
            n = len(strata)
        else:
            failures.append(f"only {len(strata)} rejected test-week applicants in the sample; the set needs {want}")
            n = len(strata)
    S = LS.draw(es.rows["case_id"], strata, n, min(annotate_n, n), cfg.project.seed)
    ref = es.refs[LS.REFERENCE]
    nameable = np.array([g.customer_nameable for g in gmap.groups])
    in_set = es.rows["case_id"].is_in(S.case_ids).to_numpy()
    k = VerifierConfig.load().top_k
    named = grp.adverse_sets(gphi[in_set], k, nameable)
    print(f"\n== The LLM evaluation set: {len(S.case_ids)} of {len(strata):,} rejected test-week applicants in the "
          f"sample ({sample_test.height:,} sample test rows), stratified by top-1 reason group")
    print(f"  fingerprint {S.fingerprint}; hand-annotated subset {len(S.annotate_ids)} ({S.annotate_fingerprint}); "
          f"references: R-approved from the sample's {sample_train.height:,} training rows ({ref.fingerprint})")
    print(f"  {'stratum (top-1 group)':<34}{'nameable':>9}{'population':>12}{'drawn':>7}")
    for s, pop in sorted(S.population.items(), key=lambda kv: -kv[1]):
        nm = gmap.group(s).customer_nameable if s != "none" else False
        print(f"  {s:<34}{'yes' if nm else 'no':>9}{pop:>12,}{S.drawn.get(s, 0):>7}")
    other_info = float(np.isin(grp.adverse_sets(gphi[in_set], k), np.flatnonzero(~nameable)).any(axis=1).mean())
    print(f"  drawn applicants with a non-nameable group among their top 4 (letters must disclose 'other "
          f"information'): {other_info:.0%}; with fewer than 4 nameable reasons: {float((named < 0).any(axis=1).mean()):.0%}")

    agreement = None
    if run.mode == "real":
        rows300 = sample_test.filter(pl.col("case_id").is_in(S.case_ids)).sort("case_id")
        es_full = attribute(prepare(prod, run.train, rows300, cfg), prod, names=(LS.REFERENCE,))
        gphi_full = grp.group_attributions(es_full.phis[LS.REFERENCE], assignment)
        if es_full.rows["case_id"].to_list() != sorted(S.case_ids):
            failures.append("the full-reference explanation did not cover exactly the 300")
        else:
            agreement = {"references_full": es_full.refs[LS.REFERENCE].fingerprint,
                         "references_sample": ref.fingerprint,
                         "nameable": grp.compare_sets(gphi_full, gphi[in_set], k, nameable),
                         "all_groups": grp.compare_sets(gphi_full, gphi[in_set], k)}
            a, b = agreement["nameable"], agreement["all_groups"]
            print(f"  the same 300 against production's full-data references ({agreement['references_full']}): "
                  f"top-4 nameable reasons Jaccard {a[f'mean_top{k}_jaccard']:.3f}, identical {a[f'top{k}_identical_share']:.0%}, "
                  f"first reason agrees {a['first_reason_agreement']:.0%}; over all groups "
                  f"{b[f'mean_top{k}_jaccard']:.3f} / {b[f'top{k}_identical_share']:.0%} / {b['first_reason_agreement']:.0%}")
    if run.mode == "local":
        if committed.is_file():
            frozen = json.loads(committed.read_text())["llm_set"]
            for key in ("fingerprint", "annotate_fingerprint"):
                if frozen[key] != getattr(S, key):
                    failures.append(f"the re-derived set's {key} {getattr(S, key)} differs from the frozen "
                                    f"{frozen[key]} (results/c23): the Mac and Kaggle explanations disagree")
            if not failures:
                print(f"  matches the frozen set in {COMMITTED}")
        else:
            print(f"  NOTE: {COMMITTED} not found; nothing to check against (run on Kaggle first)")
        out = repo_root() / LOCAL_SET
        out.write_text(json.dumps({"fingerprint": S.fingerprint, "annotate_fingerprint": S.annotate_fingerprint,
                                   "case_ids": S.case_ids, "annotate_ids": S.annotate_ids}, indent=1))
        print(f"  ids written for C24 (local only, never committed): {out}")

    # --- write -------------------------------------------------------------------------------------------------
    summary = {
        "commit": git_commit(), "dataset_commit": run.table.manifest["commit"], "mode": run.label, "rerun": rerun,
        "test_weeks": [lo, hi], "test_cases": test.height,
        "models": {n: {"source": suite.models[n].source, "raw_threshold": suite.models[n].threshold.raw_threshold}
                   for n in NAMES},
        "metrics": {f"{r['model']}_{r['split']}": r for r in rows},
        "weekly_gini_test": trends, "psi_score_validation_test": sv,
        "psi_features_validation_test_bands": dict(bands),
        "fairness_flags": fairness.filter(pl.col("below_four_fifths")).height,
        "llm_set": {**S.summary(), "rejected_sample_test_applicants": len(strata), "sample_test_rows": sample_test.height,
                    "sample_training_rows": sample_train.height, "references_sample": ref.fingerprint,
                    "other_information_share": other_info},
        "reference_agreement": agreement,
        "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
        "failures": failures}
    results = (run.work if run.mode == "real" else Path(tempfile.mkdtemp(prefix="fcr_c23_"))) / "c23_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    metrics.write_csv(results / "test_metrics.csv")
    pl.concat([w.with_columns(pl.lit(n).alias("model")) for n, w in weekly.items()]).write_csv(results / "weekly_gini_test.csv")
    psi_df.write_csv(results / "psi_test.csv")
    fairness.write_csv(results / "fairness_test.csv")
    with (results / "llm_set_strata.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stratum", "customer_nameable", "population", "drawn"])
        for s, pop in sorted(S.population.items()):
            w.writerow([s, gmap.group(s).customer_nameable if s != "none" else False, pop, S.drawn.get(s, 0)])
    (results / "c23_summary.json").write_text(json.dumps(summary, indent=1, default=float))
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
