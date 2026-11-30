"""C10: G2, LightGBM with monotone constraints from configs/monotone_directions.yaml.

    python scripts/smoke_c10.py                 # on Kaggle: fcr-build output + fcr-models (for G1) attached
    python scripts/smoke_c10.py --local [--trials 8]
    python scripts/smoke_c10.py --synthetic

Steps:
1. Match the declared directions to features; check each against training weeks
   (Spearman with default, default rate by quantile bin). Only confirmed
   directions are enforced; the rest are reported and left unconstrained.
2. Same Optuna search as G1 (same space, trials and subsample, so the G1-G2 gap
   measures monotonicity, not tuning), with `monotone_constraints`; refit on all
   training weeks.
3. Verify: for 1,000 sampled validation applicants, vary each constrained feature
   over its training quantiles; G2's probability of default must never move against
   the declared direction. The same curves are scored with G1 to measure how often
   an unconstrained model breaks them (claim 3 evidence).

Writes models/g2.txt + g2.json (and carries G1 forward into models/ if it was
loaded from an input). Writes c10_results.zip (aggregates only):
    monotone_check.csv, monotone_bins.csv, ice_violations.csv,
    g2_metrics.json, g2_trials.csv, g2_importance.csv, c10_summary.json

Pass condition (REFERENCE.md C10): zero monotonicity violations on 1,000 sampled
ICE curves; G1-G2 AUC gap recorded.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter

import polars as pl

from fcr.config import load_config, resolve_path
from fcr.data.dataset import LEVELS
from fcr.data.split import stratified_sample
from fcr.eval.metrics import discrimination
from fcr.models import gbm, monotone
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.store import carry_forward, load_model, locate_model
from fcr.runinfo import git_commit, peak_rss_gb

ICE_CASES, ICE_GRID = 1000, 20
METHOD = "intermediate"     # LightGBM's monotone method: stricter splits than "basic", cheaper than "advanced"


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

    # 1. directions
    directions = monotone.load_directions(resolve_path("configs/monotone_directions.yaml"))
    assigned = monotone.assign(features, run.registry, directions)
    records, bins = monotone.check_against_data(train, assigned)
    enforced = monotone.confirmed(records)
    status = Counter(r["status"].split(":")[0] for r in records)
    print(f"\n== Directions: {len(assigned)} features matched by {len(directions.rules)} rules")
    for s, n in status.most_common():
        print(f"  {n:>4}  {s}")
    by_rule = Counter(r["rule"] for r in records if r["status"] == "confirmed")
    for rule in directions.rules:
        print(f"    {rule.direction:+d}  {rule.name:<42} {by_rule.get(rule.name, 0):>3} enforced")
    for r in records:
        if r["status"] != "confirmed":
            rho = f"{r['spearman']:+.4f}" if r["spearman"] is not None else "n/a"
            print(f"  not enforced: {r['feature']:<40} declared {r['declared']:+d}  spearman {rho}  ({r['status']})")
    vector = monotone.constraint_vector(features, enforced)
    extra = {"monotone_constraints": vector, "monotone_constraints_method": METHOD}

    # 2. search and refit, exactly as G1
    tune_rows = min(gcfg.tuning_sample_cases, train.height)
    tune_frame = stratified_sample(train, tune_rows, cfg.project.seed, by=("target",)) if tune_rows < train.height else train
    for frame in (train, tune_frame, validation):
        assert_no_test(frame, cfg)
    t = time.perf_counter()
    dtune = gbm.dataset(tune_frame, features, categorical, levels)
    dvalid_tune = gbm.dataset(validation, features, categorical, levels, reference=dtune)
    search = gbm.tune(dtune, dvalid_tune, gcfg, trials, cfg.project.seed, extra=extra)
    done = sum(r["state"] == "COMPLETE" for r in search.trials)
    print(f"\n== Search: {len(search.trials)} trials in {time.perf_counter() - t:.0f}s ({done} complete), "
          f"{sum(v != 0 for v in vector)} constrained features, method {METHOD}")
    print(f"  best validation AUC {search.best_auc:.4f} at {search.best_iteration} rounds")
    del dtune, dvalid_tune
    params = gbm.scale_to_rows(search.best_params, tune_frame.height, train.height)
    t = time.perf_counter()
    dtrain = gbm.dataset(train, features, categorical, levels)
    dvalid = gbm.dataset(validation, features, categorical, levels, reference=dtrain)
    g2 = gbm.fit(dtrain, dvalid, params, gcfg, cfg.project.seed, extra=extra)
    print(f"\n== G2 refit on all training weeks: {g2.best_iteration} rounds in {time.perf_counter() - t:.0f}s")
    del dtrain, dvalid

    def predict_g2(df):
        return gbm.predict(g2, df, features, categorical, levels)

    metrics = {}
    for name, d in (("train", train), ("validation", validation)):
        metrics[name] = discrimination(d["target"].to_numpy(), predict_g2(d))
        m = metrics[name]
        print(f"  {name:<11} cases {m['cases']:>9,}  defaults {m['defaults']:>6,}   ROC-AUC {m['roc_auc']:.4f}  "
              f"Gini {m['gini']:.4f}  PR-AUC {m['pr_auc']:.4f}  KS {m['ks']:.4f}")

    # G1, for the gap and the ICE comparison
    g1_path = locate_model("g1", run.work)
    g1 = g1_meta = predict_g1 = None
    gap = None
    if g1_path is None:
        print("\nG1 not found (attach the fcr-models Dataset); the G1-G2 gap and G1 curves are skipped")
    else:
        g1, g1_meta = load_model(g1_path)
        if g1_meta["features"] != features:
            print(f"\nG1 at {g1_path} was trained on different features (dataset {g1_meta['dataset_commit']}); comparison skipped")
            g1 = None
        else:
            if g1_meta["dataset_commit"] != table.manifest["commit"]:
                print(f"\nNOTE: G1 was trained on dataset {g1_meta['dataset_commit']}, this is {table.manifest['commit']}; "
                      "same features, so it is compared, but rebuild G1 before the final evaluation")
            g1_cats, g1_levels = set(g1_meta["categorical"]), {**levels, **g1_meta.get("levels", {})}

            def predict_g1(df):
                return g1.predict(gbm.lgb_frame(df, features, g1_cats, g1_levels))

            g1_val = discrimination(validation["target"].to_numpy(), predict_g1(validation))
            gap = g1_val["roc_auc"] - metrics["validation"]["roc_auc"]
            metrics["g1_validation"] = g1_val
            print(f"\n== G1 vs G2 on validation: ROC-AUC {g1_val['roc_auc']:.4f} vs {metrics['validation']['roc_auc']:.4f} "
                  f"(monotonicity costs {gap:+.4f}); PR-AUC {g1_val['pr_auc']:.4f} vs {metrics['validation']['pr_auc']:.4f}")
            if run.mode == "real":
                carry_forward(g1_path, run.work)

    # 3. ICE verification
    t = time.perf_counter()
    ice = monotone.ice_violations(predict_g2, validation, train, enforced, ICE_CASES, ICE_GRID, cfg.project.seed)
    ice = ice.rename({"violating_curves": "g2_violating_curves", "material_curves": "g2_material_curves",
                      "worst_step": "g2_worst_step"})
    if predict_g1 is not None:
        g1_ice = monotone.ice_violations(predict_g1, validation, train, enforced, ICE_CASES, ICE_GRID, cfg.project.seed)
        ice = ice.join(g1_ice.select("feature", pl.col("violating_curves").alias("g1_violating_curves"),
                                     pl.col("material_curves").alias("g1_material_curves"),
                                     pl.col("worst_step").alias("g1_worst_step")), on="feature", how="left")
    total_curves = int(ice["curves"].sum()) if ice.height else 0
    g2_bad = int(ice["g2_violating_curves"].sum()) if ice.height else 0
    print(f"\n== ICE check: {ice.height} constrained features x up to {ICE_CASES} validation applicants x "
          f"{ICE_GRID}-point grids ({total_curves:,} curves) in {time.perf_counter() - t:.0f}s")
    print(f"  G2 curves moving against the declared direction: {g2_bad:,}")
    if "g1_violating_curves" in ice.columns:
        g1_bad = int(ice["g1_violating_curves"].sum())
        g1_material = int(ice["g1_material_curves"].sum())
        print(f"  G1 curves moving against the declared direction: {g1_bad:,} ({g1_bad / max(total_curves, 1):.1%}); "
              f"by more than {monotone.MATERIAL_STEP:.1%} PD: {g1_material:,} ({g1_material / max(total_curves, 1):.1%})")
        worst = ice.sort("g1_violating_curves", descending=True).head(8)
        for r in worst.iter_rows(named=True):
            print(f"    {r['feature']:<46} G1 {r['g1_violating_curves']:>5} of {r['curves']} "
                  f"({r['g1_material_curves']:>4} material, worst {r['g1_worst_step']:.2%} PD)   G2 {r['g2_violating_curves']}")
    if g2_bad:
        failures.append(f"G2 has {g2_bad} ICE curves against a declared direction")
    if not enforced:
        failures.append("no direction was confirmed, so G2 is unconstrained")

    imp = gbm.importance(g2)
    lo, hi = 0.65, 0.90
    if run.mode != "synthetic" and not lo <= metrics["validation"]["roc_auc"] <= hi:
        failures.append(f"validation AUC {metrics['validation']['roc_auc']:.3f} outside ({lo}, {hi})")

    meta = {"model": "G2", "commit": git_commit(), "dataset_commit": table.manifest["commit"],
            "dataset_config_fingerprint": table.manifest["config_fingerprint"], "features": features,
            "categorical": sorted(categorical), "levels": {f: levels[f] for f in categorical if f in levels},
            "monotone_directions": enforced, "monotone_method": METHOD,
            "params": {**gbm.FIXED, **params, "learning_rate": gcfg.final_learning_rate},
            "best_iteration": g2.best_iteration, "metrics": metrics}
    path = gbm.save(g2, run.work / "models", "g2", meta)
    results = run.work / "c10_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    pl.DataFrame(records).write_csv(results / "monotone_check.csv")
    if bins.height:
        bins.write_csv(results / "monotone_bins.csv")
    ice.write_csv(results / "ice_violations.csv")
    pl.DataFrame(search.trials).write_csv(results / "g2_trials.csv")
    imp.write_csv(results / "g2_importance.csv")
    (results / "g2_metrics.json").write_text(json.dumps({**metrics, "g1_minus_g2_auc": gap,
        "search": {"trials": len(search.trials), "best_auc": search.best_auc, "best_params": search.best_params},
        "final_params": params, "best_iteration": g2.best_iteration, "enforced": len(enforced)}, indent=1))
    summary = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label,
               "validation_roc_auc": metrics["validation"]["roc_auc"], "g1_minus_g2_auc": gap,
               "enforced_directions": len(enforced), "ice_curves": total_curves, "g2_violating_curves": g2_bad,
               "g1_violating_curves": int(ice["g1_violating_curves"].sum()) if "g1_violating_curves" in ice.columns else None,
               "g1_material_curves": int(ice["g1_material_curves"].sum()) if "g1_material_curves" in ice.columns else None,
               "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
               "failures": failures}
    (results / "c10_summary.json").write_text(json.dumps(summary, indent=1))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)

    print(f"\nmodel: {path}   bundle: {bundle}")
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
