"""C11: calibrate S0, G1 and G2 on validation weeks and set the decision threshold.

    python scripts/smoke_c11.py                 # on Kaggle: fcr-build output + fcr-models (G1, G2) attached
    python scripts/smoke_c11.py --local
    python scripts/smoke_c11.py --synthetic

Each model's raw log-odds are mapped to a calibrated PD with the configured
method (`model.calibration_method`), fitted on all validation weeks. Calibration
quality is reported out-of-fold within validation (5 folds), so the "after"
numbers are never measured on the rows the map was fitted on; Platt scaling is
reported alongside as a comparison. The production model is G2 (C10: monotone at
a cost of 0.002 AUC). Its threshold puts `model.target_approval_rate` of
validation applicants below it: reject when raw log-odds >= s_tau (Section 5.3).

S0 is refit here (deterministic, as in C8) and saved, since C8 kept no model file.
Locally and on synthetic data, G1 and G2 are fitted quickly with fixed parameters
when no saved model is found; on Kaggle they must be attached.

Writes models/<m>_calibration.json for each model, models/production.json and
models/s0.pkl, carries G1 and G2 forward, and writes c11_results.zip (aggregates):
    calibration_metrics.csv, reliability.csv, reliability.png, thresholds.json, c11_summary.json

Pass condition (REFERENCE.md C11): ECE and Brier before and after; tau hits the
configured approval rate.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time

import numpy as np
import polars as pl

from fcr.config import load_config, resolve_path
from fcr.data.dataset import LEVELS
from fcr.eval import figures
from fcr.models import calibration as cal
from fcr.models import gbm, monotone
from fcr.models.runs import mode_from_args, open_run
from fcr.models.scorecard import build_s0
from fcr.models.store import carry_forward, load_model, locate_model
from fcr.runinfo import git_commit, peak_rss_gb

PRODUCTION = "G2"
FOLDS = 5
APPROVAL_TOLERANCE = 0.001
QUICK = {"num_leaves": 31, "min_data_in_leaf": 50}


def _quick_gbm(run, features, categorical, levels, constrained: bool):
    extra = None
    if constrained:
        directions = monotone.load_directions(resolve_path("configs/monotone_directions.yaml"))
        records, _ = monotone.check_against_data(run.train, monotone.assign(features, run.registry, directions))
        extra = {"monotone_constraints": monotone.constraint_vector(features, monotone.confirmed(records)),
                 "monotone_constraints_method": "intermediate"}
    dtr = gbm.dataset(run.train, features, categorical, levels)
    dva = gbm.dataset(run.validation, features, categorical, levels, reference=dtr)
    return gbm.fit(dtr, dva, QUICK, run.cfg.model.gbm, run.cfg.project.seed, extra=extra)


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
    method = cfg.model.calibration_method
    target = cfg.model.target_approval_rate
    print(f"mode: {run.label}   commit {git_commit()}   features {run.directory}")
    print(f"dataset built at {table.manifest['commit']}; train {train.height:,} / validation {validation.height:,}   "
          f"calibration: {method}, fitted on validation weeks; approval target {target:.0%}")
    failures: list[str] = []
    notes: list[str] = []
    features = table.features
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    models_dir = run.work / "models"

    # --- the three models' raw log-odds -------------------------------------
    raw: dict[str, dict[str, np.ndarray]] = {}
    for name, constrained in (("G1", False), ("G2", True)):
        path = locate_model(name.lower(), run.work)
        if path is None:
            if run.mode == "real":
                print(f"{name} not found: attach the fcr-models Dataset holding {name.lower()}.txt")
                return 1
            booster = _quick_gbm(run, features, categorical, levels, constrained)
            print(f"{name}: no saved model, fitted quickly with fixed parameters ({booster.best_iteration} rounds)")
            mcats, mlevels = categorical, levels
        else:
            booster, meta = load_model(path)
            if meta["features"] != features:
                failures.append(f"{name} at {path} was trained on different features")
                continue
            mcats, mlevels = set(meta["categorical"]), {**levels, **meta.get("levels", {})}
            print(f"{name}: {path} (trained on dataset {meta['dataset_commit']})")
            if run.mode == "real":
                carry_forward(path, run.work)
        raw[name] = {s: booster.predict(gbm.lgb_frame(d, features, mcats, mlevels), raw_score=True)
                     for s, d in (("train", train), ("validation", validation))}

    s0_path = locate_model("s0", run.work, suffix=".pkl")
    if s0_path is not None:
        s0 = pickle.loads(s0_path.read_bytes())
        print(f"S0: {s0_path}")
    else:
        t = time.perf_counter()
        candidates = [f for f in features if not (cfg.model.scorecard.exclude_masked and run.registry[f]["source_suffix"] == "M")]
        s0, _ = build_s0(train, candidates, {f for f in candidates if f in categorical}, cfg.model.scorecard, cfg.project.seed)
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "s0.pkl").write_bytes(pickle.dumps(s0))
        (models_dir / "s0.json").write_text(json.dumps({"model": "S0", "commit": git_commit(),
            "dataset_commit": table.manifest["commit"], "features": s0.features}, indent=1))
        print(f"S0: refit in {time.perf_counter() - t:.0f}s ({len(s0.features)} features, as in C8) and saved")
    raw["S0"] = {s: cal.logit(s0.pd(d)) for s, d in (("train", train), ("validation", validation))}

    # --- calibrate ---------------------------------------------------------------
    y = {"train": train["target"].to_numpy(), "validation": validation["target"].to_numpy()}
    rows, rel_rows, panels, thresholds, chosen = [], [], {}, {}, {}
    print(f"\n== Calibration (validation: {y['validation'].mean():.2%} observed default rate; fitted maps scored "
          f"out-of-fold, {FOLDS} folds; chosen by lowest Brier)")
    print(f"  {'model':<6}{'stage':<22}{'mean PD':>9}{'Brier':>10}{'log loss':>10}{'ECE':>9}{'slope':>8}{'intercept':>11}")
    for name in ("S0", "G1", "G2"):
        if name not in raw:
            continue
        rv = raw[name]["validation"]
        candidates = cal.CANDIDATES if method == "auto" else (method,)
        chosen_method, oof = cal.choose(rv, y["validation"], FOLDS, cfg.project.seed,
                                        candidates=tuple(dict.fromkeys(("none", *candidates))))
        chosen[name] = chosen_method
        stages = {"train, raw": (cal.sigmoid(raw[name]["train"]), y["train"]),
                  "validation, raw": (oof["none"], y["validation"])}
        for m in ("sigmoid", "isotonic"):
            if m in oof:
                stages[f"validation, {m}"] = (oof[m], y["validation"])
        for stage, (p, yy) in stages.items():
            m = cal.report(p, yy)
            mark = "  <- chosen" if stage == f"validation, {chosen_method}" or (chosen_method == "none" and stage == "validation, raw") else ""
            rows.append({"model": name, "stage": stage, "chosen": bool(mark), **m})
            print(f"  {name:<6}{stage:<22}{m['mean_pd']:>9.2%}{m['brier']:>10.5f}{m['log_loss']:>10.4f}"
                  f"{m['ece']:>9.4f}{m['slope']:>8.2f}{m['intercept']:>11.2f}{mark}")
            if stage.startswith("validation"):
                r = cal.reliability(p, yy)
                rel_rows += [{"model": name, "stage": stage, "bin": i, "mean_pd": float(a), "observed": float(b),
                              "cases": int(c)} for i, (a, b, c) in enumerate(zip(r["mean_pd"], r["observed"], r["cases"]))]
        after_stage = "validation, raw" if chosen_method == "none" else f"validation, {chosen_method}"
        panels[f"{name}: {chosen_method} calibration"] = {
            "before (raw model)": cal.reliability(*stages["validation, raw"]),
            "after (out-of-fold)": cal.reliability(*stages[after_stage])}
        before = next(r for r in rows if r["model"] == name and r["stage"] == "validation, raw")
        after = next(r for r in rows if r["model"] == name and r["stage"] == after_stage)
        if after["brier"] > before["brier"] + 1e-9:
            failures.append(f"{name}: the chosen calibration has a worse Brier score than the raw model")

        final = cal.fit(rv, y["validation"], chosen_method)
        pd_sorted = final.predict(np.sort(rv))
        if np.any(np.diff(pd_sorted) < -1e-12):
            failures.append(f"{name}: calibrated PD is not monotone in the raw score")
        th = cal.set_threshold(rv, final, target)
        thresholds[name] = th
        cal.save(models_dir / f"{name.lower()}_calibration.json", name, final, th,
                 {"fitted_on": "validation weeks", "chosen_by": "lowest out-of-fold Brier" if method == "auto" else "config",
                  "dataset_commit": table.manifest["commit"], "commit": git_commit()})

    # --- the production threshold ------------------------------------------------
    th = thresholds[PRODUCTION]
    rv = raw[PRODUCTION]["validation"]
    rejected = th.rejects(rv)
    expected = int(round((1 - target) * len(rv)))
    print(f"\n== Decision threshold ({PRODUCTION}, the production model)")
    print(f"  reject when raw log-odds >= {th.raw_threshold:.4f}   (tau = calibrated PD {th.tau:.2%} at that point)")
    print(f"  validation: {int((~rejected).sum()):,} approved / {int(rejected.sum()):,} rejected = "
          f"{th.achieved_approval:.3%} approved (target {target:.0%})")
    rej_y = y["validation"][rejected]
    print(f"  default rate: approved {y['validation'][~rejected].mean():.2%}, rejected {rej_y.mean():.2%}; "
          f"rejected share of all validation defaults {rej_y.sum() / y['validation'].sum():.1%}")
    print(f"  train weeks at the same threshold: {(~th.rejects(raw[PRODUCTION]['train'])).mean():.1%} approved "
          f"(higher-risk pre-pandemic population)")
    for name in ("S0", "G1"):
        if name in thresholds:
            t = thresholds[name]
            print(f"  for reference, {name}: tau {t.tau:.2%}, catches "
                  f"{y['validation'][t.rejects(raw[name]['validation'])].sum() / y['validation'].sum():.1%} of defaults")
    if abs(th.achieved_approval - target) > APPROVAL_TOLERANCE:
        failures.append(f"approval {th.achieved_approval:.4f} misses target {target} by more than {APPROVAL_TOLERANCE}")
    if abs(int(rejected.sum()) - expected) > 1:
        failures.append(f"{int(rejected.sum())} rejected, expected {expected}")
    production = {"model": PRODUCTION, "calibration": f"{PRODUCTION.lower()}_calibration.json",
                  "raw_threshold": th.raw_threshold, "tau": th.tau, "approval_target": target,
                  "achieved_validation_approval": th.achieved_approval, "decision": "reject if raw log-odds >= raw_threshold",
                  "dataset_commit": table.manifest["commit"], "commit": git_commit()}
    (models_dir / "production.json").write_text(json.dumps(production, indent=1))

    results = run.work / "c11_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    pl.DataFrame(rows).write_csv(results / "calibration_metrics.csv")
    pl.DataFrame(rel_rows).write_csv(results / "reliability.csv")
    figures.plot_reliability(panels, results / "reliability.png")
    (results / "thresholds.json").write_text(json.dumps(
        {**production, "per_model": {k: v.__dict__ for k, v in thresholds.items()}}, indent=1))
    summary = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label,
               "method": method, "chosen": chosen, "tau": th.tau, "raw_threshold": th.raw_threshold,
               "achieved_approval": th.achieved_approval,
               "ece": {r["model"]: {"before": None, "after": None} for r in rows},
               "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
               "failures": failures}
    for r in rows:
        if r["stage"] == "validation, raw":
            summary["ece"][r["model"]]["before"] = r["ece"]
        if r["chosen"]:
            summary["ece"][r["model"]]["after"] = r["ece"]
    (results / "c11_summary.json").write_text(json.dumps(summary, indent=1))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)

    print(f"\nmodels: {models_dir}   bundle: {bundle}")
    print(f"elapsed {summary['elapsed_s']}s   peak memory {summary['peak_memory_gb']} GB")
    for n in notes:
        print(f"NOTE: {n}")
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
