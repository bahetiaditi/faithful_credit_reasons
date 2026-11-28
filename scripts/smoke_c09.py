"""C9: G1, an unconstrained LightGBM with a bounded Optuna search, plus the static_0 leakage probe.

    python scripts/smoke_c09.py                 # on Kaggle, with fcr-features attached
    python scripts/smoke_c09.py --local [--trials 8]
    python scripts/smoke_c09.py --synthetic

Search: `model.optuna_trials` trials on a stratified training subsample, each
early-stopped on validation AUC; the best parameters are refit on all training
weeks at the final learning rate (min_data_in_leaf scaled to the row count).
The test rows are removed right after the dataset is verified, and every frame
handed to LightGBM is re-checked, so the run proves it never read a test week.

Leakage probe (planned in C5.1): the data snapshot was taken up to ~30 days after
each decision, so static_0 summaries named "last..." may hold post-decision
activity. G1 is refit without them; their gain share and the AUC change are
reported. A large drop from a small, recent-looking group is the warning sign.

Writes to <work>/models/: g1.txt (LightGBM model) and g1.json (features, levels,
parameters, metrics). Writes c09_results.zip (aggregates only): g1_metrics.json,
g1_trials.csv, g1_importance.csv, leakage_probe.json, c09_summary.json.

Pass condition (REFERENCE.md C9): validation ROC-AUC and PR-AUC recorded; an
assertion proves the test weeks were never read.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zipfile

import numpy as np
import polars as pl

from fcr.config import load_config
from fcr.data.dataset import LEVELS
from fcr.data.split import stratified_sample
from fcr.eval.metrics import discrimination
from fcr.models import gbm
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.runinfo import git_commit, peak_rss_gb

AUC_SANE = (0.65, 0.90)
PROBE_WARN = {"auc_drop": 0.02, "gain_share": 0.25}


def _s0_validation_auc(work) -> float | None:
    bundle = work / "c08_results.zip"
    if not bundle.is_file():
        return None
    with zipfile.ZipFile(bundle) as z:
        return json.loads(z.read("s0_metrics.json"))["validation"]["roc_auc"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--trials", type=int, help="override model.optuna_trials (quick local runs)")
    args = parser.parse_args()
    started = time.perf_counter()
    run = open_run(load_config(), mode_from_args(args))
    if run is None:
        return 1
    cfg, table, train, validation = run.cfg, run.table, run.train, run.validation
    gcfg = cfg.model.gbm
    trials = args.trials or (4 if run.mode == "synthetic" else cfg.model.optuna_trials)
    print(f"mode: {run.label}   commit {git_commit()}   features {run.directory}")
    print(f"dataset built at {table.manifest['commit']}; test rows removed after verification; "
          f"train {train.height:,} / validation {validation.height:,}")
    failures: list[str] = []

    features = table.features
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    tune_rows = min(gcfg.tuning_sample_cases, train.height)
    tune_frame = stratified_sample(train, tune_rows, cfg.project.seed, by=("target",)) if tune_rows < train.height else train
    for name, frame in (("train", train), ("tuning sample", tune_frame), ("validation", validation)):
        assert_no_test(frame, cfg)   # raises HeldOutWeeksTouched
    first_test_week = cfg.split.test_weeks[0]
    test_rows_seen = sum(int((f["WEEK_NUM"] >= first_test_week).sum()) for f in (train, tune_frame, validation))
    print(f"features: {len(features)} ({len(categorical)} categorical)   tuning on {tune_frame.height:,} training cases "
          f"({tune_frame['target'].mean():.2%} defaults)")

    t = time.perf_counter()
    dtune = gbm.dataset(tune_frame, features, categorical, levels)
    dvalid_tune = gbm.dataset(validation, features, categorical, levels, reference=dtune)
    search = gbm.tune(dtune, dvalid_tune, gcfg, trials, cfg.project.seed)
    done = sum(r["state"] == "COMPLETE" for r in search.trials)
    pruned = sum(r["state"] == "PRUNED" for r in search.trials)
    print(f"\n== Search: {len(search.trials)} trials in {time.perf_counter() - t:.0f}s "
          f"({done} complete, {pruned} pruned) at learning rate {gcfg.tuning_learning_rate}")
    print(f"  best validation AUC {search.best_auc:.4f} at {search.best_iteration} rounds")
    for k, v in search.best_params.items():
        print(f"    {k:<18} {v:.4g}" if isinstance(v, float) else f"    {k:<18} {v}")
    del dtune, dvalid_tune

    params = gbm.scale_to_rows(search.best_params, tune_frame.height, train.height)
    t = time.perf_counter()
    dtrain = gbm.dataset(train, features, categorical, levels)
    dvalid = gbm.dataset(validation, features, categorical, levels, reference=dtrain)
    g1 = gbm.fit(dtrain, dvalid, params, gcfg, cfg.project.seed)
    print(f"\n== G1 refit on all training weeks: {g1.best_iteration} rounds at learning rate "
          f"{gcfg.final_learning_rate} in {time.perf_counter() - t:.0f}s (min_data_in_leaf {params['min_data_in_leaf']})")

    metrics = {}
    for name, d in (("train", train), ("validation", validation)):
        metrics[name] = discrimination(d["target"].to_numpy(), gbm.predict(g1, d, features, categorical, levels))
        m = metrics[name]
        print(f"  {name:<11} cases {m['cases']:>9,}  defaults {m['defaults']:>6,}   ROC-AUC {m['roc_auc']:.4f}  "
              f"Gini {m['gini']:.4f}  PR-AUC {m['pr_auc']:.4f}  KS {m['ks']:.4f}")
    s0_auc = _s0_validation_auc(run.work)
    if s0_auc is not None:
        print(f"  S0 scorecard validation ROC-AUC {s0_auc:.4f}  ->  G1 adds {metrics['validation']['roc_auc'] - s0_auc:+.4f}")

    imp = gbm.importance(g1)
    family_gain = (imp.with_columns(pl.col("feature").replace_strict({f: run.registry[f]["family"] for f in features})
                                    .alias("family")).group_by("family").agg(pl.col("gain_share").sum())
                   .sort("gain_share", descending=True))
    print("\n== Gain by table family")
    for r in family_gain.iter_rows(named=True):
        print(f"  {r['family']:<20}{r['gain_share']:>8.1%}")
    print("\n== Top 15 features by gain")
    for r in imp.head(15).iter_rows(named=True):
        print(f"  {r['feature']:<48}{r['gain_share']:>8.2%}{r['splits']:>8}")

    probe = gbm.probe_features(features, run.registry, gcfg.leakage_probe_family, gcfg.leakage_probe_pattern)
    probe_share = float(imp.filter(pl.col("feature").is_in(probe))["gain_share"].sum())
    print(f"\n== Leakage probe: {len(probe)} {gcfg.leakage_probe_family} features matching "
          f"'{gcfg.leakage_probe_pattern}' hold {probe_share:.1%} of G1's gain")
    probe_result = {"features": probe, "gain_share": probe_share}
    if probe:
        rest = [f for f in features if f not in set(probe)]
        t = time.perf_counter()
        d_tr = gbm.dataset(train, rest, categorical & set(rest), levels)
        d_va = gbm.dataset(validation, rest, categorical & set(rest), levels, reference=d_tr)
        without = gbm.fit(d_tr, d_va, params, gcfg, cfg.project.seed)
        auc_without = discrimination(validation["target"].to_numpy(),
                                     gbm.predict(without, validation, rest, categorical & set(rest), levels))["roc_auc"]
        drop = metrics["validation"]["roc_auc"] - auc_without
        probe_result |= {"validation_auc_with": metrics["validation"]["roc_auc"], "validation_auc_without": auc_without,
                         "auc_drop": drop, "refit_seconds": round(time.perf_counter() - t, 1)}
        print(f"  validation ROC-AUC with {metrics['validation']['roc_auc']:.4f}, without {auc_without:.4f} "
              f"(drop {drop:+.4f})")
        top = imp.filter(pl.col("feature").is_in(probe)).head(5)
        for r in top.iter_rows(named=True):
            print(f"    {r['feature']:<46}{r['gain_share']:>8.2%}")
        alarm = drop > PROBE_WARN["auc_drop"] and probe_share > PROBE_WARN["gain_share"]
        probe_result["verdict"] = ("WARN: a small recent-looking group carries the model; investigate before C10"
                                   if alarm else "no sign that these summaries carry post-decision information")
        print(f"  {probe_result['verdict']}")
        del d_tr, d_va

    # checks
    lo, hi = AUC_SANE
    if run.mode != "synthetic" and not lo <= metrics["validation"]["roc_auc"] <= hi:
        failures.append(f"validation AUC {metrics['validation']['roc_auc']:.3f} outside {AUC_SANE}")
    if test_rows_seen:
        failures.append("test rows reached model development")
    gap = metrics["train"]["roc_auc"] - metrics["validation"]["roc_auc"]
    if run.mode == "real" and gap > 0.10:
        print(f"\nNOTE: train AUC exceeds validation by {gap:.3f}; the search may favour deep trees")

    models = run.work / "models"
    meta = {"model": "G1", "commit": git_commit(), "dataset_commit": table.manifest["commit"],
            "dataset_config_fingerprint": table.manifest["config_fingerprint"], "features": features,
            "categorical": sorted(categorical), "levels": {f: levels[f] for f in categorical if f in levels},
            "params": {**gbm.FIXED, **params, "learning_rate": gcfg.final_learning_rate},
            "best_iteration": g1.best_iteration, "metrics": metrics}
    path = gbm.save(g1, models, "g1", meta)
    results = run.work / "c09_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    (results / "g1_metrics.json").write_text(json.dumps({**metrics, "s0_validation_auc": s0_auc,
        "search": {"trials": len(search.trials), "complete": done, "pruned": pruned, "best_auc": search.best_auc,
                   "best_iteration": search.best_iteration, "best_params": search.best_params,
                   "tuning_rows": tune_frame.height}, "final_params": params, "best_iteration": g1.best_iteration},
        indent=1))
    pl.DataFrame(search.trials).write_csv(results / "g1_trials.csv")
    imp.write_csv(results / "g1_importance.csv")
    (results / "leakage_probe.json").write_text(json.dumps(probe_result, indent=1))
    summary = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label,
               "validation_roc_auc": metrics["validation"]["roc_auc"], "validation_pr_auc": metrics["validation"]["pr_auc"],
               "train_roc_auc": metrics["train"]["roc_auc"], "test_rows_seen": test_rows_seen,
               "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
               "failures": failures}
    (results / "c09_summary.json").write_text(json.dumps(summary, indent=1))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)

    print(f"\nmodel: {path}   bundle: {bundle}")
    print(f"test rows seen by any model: {test_rows_seen}")
    print(f"elapsed {summary['elapsed_s']}s   peak memory {summary['peak_memory_gb']} GB")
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
