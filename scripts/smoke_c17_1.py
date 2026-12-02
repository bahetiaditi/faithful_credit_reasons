"""C17.1: refit ablations on G2 - the training window (C13), protected proxies (C15.1-C15.2) and lender outputs (C15.2).

    python scripts/smoke_c17_1.py                 # on Kaggle: fcr-build output + the models Dataset (about 1.5 hours)
    python scripts/smoke_c17_1.py --local
    python scripts/smoke_c17_1.py --synthetic

Each variant is G2 refit exactly as in C10/C17 (tuned parameters from results/c10, the 79 confirmed monotone
directions, early stopping on validation), changing one thing:

    production       the saved G2, as loaded (the reference point; nothing refit)
    june_2019        training weeks from 2019-06-01 only: before June 2019 the bureau's closed-contract fields are
                     almost entirely missing (C13), so "missing" meant "not collected yet" in early training weeks
    no_proxies       without the features that carry protected characteristics by proxy and are hidden from letters:
                     language1_981M (national origin, C15.1) and the household group (children, related persons,
                     family-status change flag; C15.2 independent review): a group being unnameable does not make
                     scoring it acceptable
    no_offer_terms   without the lender's own outputs that feed the model: the maximum annuity offered and the
                     interest rate (C15.2 review: possibly circular, since risk-based pricing reflects the lender's view)
    june_2019_no_proxies    the training window and no_proxies together

Every variant, the production model included, is measured by the same code on validation weeks: ROC-AUC, PR-AUC,
then a sigmoid calibration fitted on validation (as C11 chose for G2), a threshold at the 85% approval target,
and C12's slices: approval, adverse impact ratio, and observed over predicted default by age band, sex, family
status and disability-coded income type. Test weeks are never read.

Decision, fixed before the run: the study keeps the saved G2 as its production model whatever these numbers say,
because C14-C17 and the evaluation to come are measured on it. The variants are reported as costs and gains, and the
model card states what a deployment should change. Nothing here is saved as a model.

Writes c17_1_results.zip (aggregates only): c17_1_summary.json, variants.csv, group_calibration.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time

import numpy as np
import polars as pl

from fcr.config import load_config, repo_root, resolve_path
from fcr.data.dataset import LEVELS
from fcr.eval import monitoring as mon
from fcr.eval.metrics import discrimination
from fcr.models import calibration as cal
from fcr.models import gbm, monotone
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import QUICK, load_suite
from fcr.runinfo import git_commit, peak_rss_gb

WINDOW_START = "2019-06-01"
LANGUAGE = "language1_981M"
OFFER_SOURCES = ("maxannuity_4075009A", "eir_270L")
ATTRIBUTES = ("age_band", "sex", "family_status", "disability_income_type")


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
    real = run.label.startswith("REAL")
    print(f"mode: {run.label}   commit {git_commit()}   features {run.directory}")
    print(f"dataset built at {table.manifest['commit']}; train {train.height:,} / validation {validation.height:,}")
    features = table.features
    failures: list[str] = []
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    g2 = suite.production
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here (no saved model); numbers exercise the code only")

    if real:
        params = json.loads((repo_root() / "results/c10/g2_metrics.json").read_text())["final_params"]
        with (repo_root() / "results/c10/monotone_check.csv").open() as fh:
            directions = {r["feature"]: int(r["declared"]) for r in csv.DictReader(fh) if r["status"] == "confirmed"}
    else:
        params = QUICK
        d = monotone.load_directions(resolve_path("configs/monotone_directions.yaml"))
        recs, _ = monotone.check_against_data(train, monotone.assign(features, run.registry, d))
        directions = monotone.confirmed(recs)

    from fcr.explain import groups as grp
    assignment = grp.assign(grp.GroupMap.load(), features, run.registry,
                            fallback="application_details" if run.label.startswith("SYNTHETIC") else None)
    language = [f for f in features if (run.registry[f].get("source") or "") == LANGUAGE]
    proxies = language + assignment.members("household_and_related_persons")
    offer = [f for f in features if (run.registry[f].get("source") or "") in OFFER_SOURCES]
    if real and not language:
        failures.append(f"{LANGUAGE} is not among the model features")
    late = train.filter(pl.col("date_decision").cast(pl.String) >= WINDOW_START)
    print(f"  training weeks from {WINDOW_START}: {late.height:,} of {train.height:,} cases "
          f"({late.height / train.height:.0%}); defaults {late['target'].mean():.2%} against {train['target'].mean():.2%}")
    print(f"  proxies dropped in the no_proxies variants ({len(proxies)}): {', '.join(proxies) or 'none in this dataset'}")
    print(f"  lender outputs dropped in no_offer_terms ({len(offer)}): {', '.join(offer) or 'none in this dataset'}")

    y = validation["target"].to_numpy()
    slices = run.table.slices.join(validation.select("case_id"), on="case_id", how="semi")
    val_slices = validation.select("case_id", "target").join(slices, on="case_id", how="left").with_columns(
        mon.age_band(pl.col("age_years")).alias("age_band"),
        pl.col("disability_income_type").cast(pl.String).replace({"true": "disability-coded", "false": "other"}))

    def measure(name: str, raw_val: np.ndarray, extra: dict) -> tuple[dict, pl.DataFrame]:
        disc = discrimination(y, raw_val)
        c = cal.fit(raw_val, y, "sigmoid")
        pd_ = c.predict(raw_val)
        thr = cal.set_threshold(raw_val, c, cfg.model.target_approval_rate)
        approved = ~thr.rejects(raw_val)
        frame = val_slices.with_columns(pl.Series("approved", approved), pl.Series("pd", pd_))
        sl = pl.concat([mon.slice_table(frame, a) for a in ATTRIBUTES], how="vertical_relaxed")
        sl = sl.with_columns((pl.col("default_rate") / pl.col("mean_pd")).alias("observed_over_predicted"),
                             pl.lit(name).alias("variant"))
        judged = sl.filter(pl.col("judged") & (pl.col("group") != "unknown"))
        spread = (judged.group_by("attribute").agg((pl.col("observed_over_predicted").max()
                                                    - pl.col("observed_over_predicted").min()).alias("spread")))
        row = {"variant": name, **extra, "roc_auc": disc["roc_auc"], "pr_auc": disc["pr_auc"], "gini": disc["gini"],
               "brier": float(np.mean((pd_ - y) ** 2)), "ece": cal.ece(pd_, y),
               "approval": float(approved.mean()), "defaults_caught": float(y[~approved].sum() / max(y.sum(), 1)),
               "below_four_fifths": int(sl["below_four_fifths"].sum()),
               **{f"calibration_spread_{r['attribute']}": r["spread"] for r in spread.iter_rows(named=True)}}
        return row, sl

    rows, slice_frames = [], []
    r, s = measure("production", g2.raw(validation), {"train_cases": train.height, "features": len(features),
                                                       "rounds": None, "seconds": 0.0})
    rows.append(r)
    slice_frames.append(s)

    variants = [("june_2019", late, features), ("no_proxies", train, [f for f in features if f not in proxies]),
                ("no_offer_terms", train, [f for f in features if f not in offer]),
                ("june_2019_no_proxies", late, [f for f in features if f not in proxies])]
    print(f"\n== Refits ({len(variants)} variants of G2; tuned parameters and {len(directions)} monotone directions)")
    for name, tr, feats in variants:
        t0 = time.perf_counter()
        cats = {f for f in feats if f in categorical}
        dtr = gbm.dataset(tr, feats, cats, levels)
        dva = gbm.dataset(validation, feats, cats, levels, reference=dtr)
        extra = {"monotone_constraints": monotone.constraint_vector(feats, directions),
                 "monotone_constraints_method": "intermediate"}
        b = gbm.fit(dtr, dva, params, cfg.model.gbm, cfg.project.seed, extra=extra)
        raw_val = b.predict(gbm.lgb_frame(validation, feats, cats, levels), num_iteration=b.best_iteration,
                            raw_score=True)
        secs = time.perf_counter() - t0
        r, s = measure(name, raw_val, {"train_cases": tr.height, "features": len(feats), "rounds": b.best_iteration,
                                       "seconds": round(secs, 1)})
        rows.append(r)
        slice_frames.append(s)
        print(f"  {name:<24} {tr.height:>9,} training cases, {len(feats)} features: {b.best_iteration} rounds in {secs:.0f}s")
        del dtr, dva, b

    var = pl.DataFrame(rows)
    sl = pl.concat(slice_frames, how="vertical_relaxed")
    base = rows[0]
    print(f"\n== Validation weeks (each variant calibrated and thresholded by the same code; production as saved)")
    print(f"  {'variant':<24}{'ROC-AUC':>9}{'d AUC':>8}{'PR-AUC':>8}{'Brier':>10}{'ECE':>8}{'caught':>8}"
          f"{'sex o/p spread':>16}{'age o/p spread':>16}")
    for r in rows:
        print(f"  {r['variant']:<24}{r['roc_auc']:>9.4f}{r['roc_auc'] - base['roc_auc']:>+8.4f}{r['pr_auc']:>8.4f}"
              f"{r['brier']:>10.5f}{r['ece']:>8.4f}{r['defaults_caught']:>8.1%}"
              f"{r.get('calibration_spread_sex', float('nan')):>16.2f}{r.get('calibration_spread_age_band', float('nan')):>16.2f}")
    print("\n== Observed over predicted default by group (1.00 = calibrated within the group)")
    piv = (sl.filter(pl.col("judged") & (pl.col("group") != "unknown") & pl.col("attribute").is_in(["sex", "age_band"]))
           .pivot(on="variant", index=["attribute", "group"], values="observed_over_predicted").sort("attribute", "group"))
    names = [r["variant"] for r in rows]
    print(f"  {'attribute':<12}{'group':<14}" + "".join(f"{n[:22]:>24}" for n in names))
    for r in piv.iter_rows(named=True):
        print(f"  {r['attribute']:<12}{r['group']:<14}" + "".join(f"{(r.get(n) or float('nan')):>24.2f}" for n in names))
    flags = sl.filter(pl.col("below_four_fifths"))
    print(f"  groups below the four-fifths line: {flags.height}" + (
        f" ({', '.join(sorted(set(f'{v}:{g}' for v, g in flags.select('variant', 'group').iter_rows())))})" if flags.height else ""))

    results = run.work / "c17_1_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    var.write_csv(results / "variants.csv")
    sl.write_csv(results / "group_calibration.csv")
    summ = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label,
            "window_start": WINDOW_START, "proxy_features": proxies, "offer_features": offer, "monotone_directions": len(directions),
            "variants": rows, "decision": "the study keeps the saved G2; variants are reported as costs and gains",
            "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
            "failures": failures}
    (results / "c17_1_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)
    print(f"\nbundle: {bundle}   elapsed {summ['elapsed_s']}s   peak memory {summ['peak_memory_gb']} GB")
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
