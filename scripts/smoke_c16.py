"""C16: recourse search on G2, confirmed by re-scoring the model (Section 6.4).

    python scripts/smoke_c16.py                 # on Kaggle: fcr-build output + the models Dataset
    python scripts/smoke_c16.py --local
    python scripts/smoke_c16.py --synthetic

Uses the saved G2 and its threshold; refits nothing. Test weeks are never read. The applicants are C14's and
C15's: the same 5,000 rejected validation applicants (fcr.explain.pipeline), checked by fingerprint against
results/c15 on the real data.

    levers       configs/recourse.yaml: five consistent changes, bounded by the 5th-95th percentile of the
                 training applicants G2 approves; every lever feature in a mutable or partly mutable group
    search       per lever the smallest flipping change (grid, then bisection), then the cheapest pair for
                 applicants no single lever helps (fcr.explain.recourse)
    checks       every returned recourse re-scores below the threshold (C16 exit criterion: 100%); no matrix
                 cell outside the levers and their ratios changes; the matrix path scores exactly as G2 does
    reasons      whether the advice matches a reason the letter states (C15's nameable adverse set, R-approved)
    monotone     whether G2's score fell steadily along each lever's path, the property monotone constraints
                 are meant to give recourse (the G1 comparison is C17)

Writes c16_results.zip (aggregates only): c16_summary.json, lever_summary.csv, recourse_by_lever.png.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import polars as pl

from fcr.config import load_config, repo_root
from fcr.data.dataset import LEVELS
from fcr.eval import figures
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.explain.pipeline import attribute, prepare
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION, load_suite
from fcr.runinfo import git_commit, peak_rss_gb

TOL = 1e-9
SHOW = 5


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
    failures: list[str] = []
    synthetic = run.label.startswith("SYNTHETIC")
    rcfg = rec.RecourseConfig.load()
    gmap = grp.GroupMap.load()
    assignment = grp.assign(gmap, features, run.registry, fallback="application_details" if synthetic else None)
    fgroup = dict(zip(features, assignment.feature_group))

    missing = {lv.id: [c for c in lv.columns if c not in fgroup] for lv in rcfg.levers}
    missing = {k: v for k, v in missing.items() if v}
    if missing and synthetic:
        trimmed = []
        for lv in rcfg.levers:
            if lv.kind == "set":
                keep = {c: v for c, v in lv.set.items() if c in fgroup}
                if keep:
                    trimmed.append(lv.model_copy(update={"set": keep}))
            elif lv.anchor in fgroup:
                trimmed.append(lv.model_copy(update={"features": [c for c in lv.features if c in fgroup]}))
        print(f"  NOTE: the synthetic fixture lacks some lever features; levers trimmed to what it has "
              f"({len(trimmed)} of {len(rcfg.levers)} kept)")
        rcfg = rcfg.model_copy(update={"levers": trimmed})
    elif missing:
        failures.append(f"lever features missing from the model: {missing}")
    lever_groups = {}
    for lv in rcfg.levers:
        gs = {fgroup[c] for c in lv.columns}
        immutable = [g for g in gs if gmap.group(g).mutability == "immutable"]
        if immutable and not synthetic:
            failures.append(f"{lv.id} changes features of immutable groups {immutable}")
        lever_groups[lv.id] = gs
    if failures:
        return finish(failures, None, started)

    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    model = suite.production
    thr = model.threshold.raw_threshold
    print(f"  {PRODUCTION}: {model.source}   reject if raw >= {thr:.4f} (tau {model.threshold.tau:.2%})")
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here (no saved model); numbers exercise the code only")

    t0 = time.perf_counter()
    es = attribute(prepare(model, train, validation, cfg), model, names=("approved_near_threshold",))
    print(f"  {es.rows.height:,} of {es.rejected:,} rejected validation applicants; explained set {es.fingerprint} "
          f"({time.perf_counter() - t0:.0f}s with R-approved attributions)")
    c15 = repo_root() / "results/c15/c15_summary.json"
    if run.label.startswith("REAL") and c15.is_file():
        was = json.loads(c15.read_text())["explained"]["fingerprint"]
        print(f"  explained set vs C15 {was}: {'same applicants' if was == es.fingerprint else 'DIFFERENT'}")
        if was != es.fingerprint:
            failures.append(f"explained applicants differ from C15 ({es.fingerprint} vs {was})")

    def score(M: np.ndarray) -> np.ndarray:
        return np.asarray(model.booster.predict(M, raw_score=True), dtype=float)

    # the matrix path must score exactly as the model's own frame path
    gap = float(np.abs(score(es.X) - es.raw).max())
    print(f"  matrix scoring vs G2's own scores on the explained applicants: max difference {gap:.1e}")
    if gap > TOL:
        failures.append(f"scoring the encoded matrix differs from G2's frame scoring by {gap:.2e}")

    # bounds from the approved training population
    approved = train.filter(pl.Series(es.raw_train < thr))
    targets = rec.lever_targets(rcfg, approved)
    sp = rec.build_space(rcfg, features, [r.model_dump() if hasattr(r, "model_dump") else r for r in cfg.features.ratios],
                         es.X, targets)
    print(f"\n== Levers (bounds: {rcfg.bounds['low']:.0%}-{rcfg.bounds['high']:.0%} of {approved.height:,} approved training applicants)")
    for lv in rcfg.levers:
        tgt = f"target {targets[lv.id]:,.4g}" if lv.id in targets else "set " + ", ".join(f"{k}={v:g}" for k, v in lv.set.items())
        print(f"  {lv.id:<22}{lv.kind:<11}{tgt:<26} applies to {sp.applicable[lv.id].mean():6.1%}   groups {sorted(lever_groups[lv.id])}")

    t0 = time.perf_counter()
    res = rec.search(sp, es.X, score, thr, rcfg)
    secs = time.perf_counter() - t0
    n = es.rows.height
    has = np.array([bool(b) for b in res.best])
    n_single = sum(1 for b in res.best if b and len(b["levers"]) == 1)
    n_pair = sum(1 for b in res.best if b and len(b["levers"]) == 2)
    conf = float(res.confirmed[has].mean()) if has.any() else 1.0
    print(f"\n== Recourse ({secs:.0f}s)")
    print(f"  found for {has.mean():.1%} of applicants: one lever {n_single / n:.1%}, two levers {n_pair / n:.1%}, none {1 - has.mean():.1%}")
    print(f"  re-scored below the threshold: {conf:.1%} of returned recourse; matrix cells changed outside the levers: {res.changed_outside}")
    if conf < 1.0:
        failures.append(f"only {conf:.2%} of returned recourse re-scores below the threshold")
    if res.changed_outside:
        failures.append(f"{res.changed_outside} cells changed outside lever and ratio columns")

    # does the advice match a stated reason?
    nameable = np.array([g.customer_nameable for g in gmap.groups])
    gphi = grp.group_attributions(es.phis["approved_near_threshold"], assignment)
    sets = grp.adverse_sets(gphi, cfg.explain.max_reasons, nameable)
    gid = [g.id for g in gmap.groups]
    stated = [{gid[j] for j in row if j >= 0} for row in sets]
    tied_best = [bool(b) and any(lever_groups[l] & stated[i] for l in b["levers"]) for i, b in enumerate(res.best)]
    tied_any = [any(np.isfinite(res.single_t[lv.id][i]) and lever_groups[lv.id] & stated[i] for lv in rcfg.levers)
                for i in range(n)]
    print(f"  the cheapest recourse acts on a stated reason for {np.mean(tied_best):.1%} of applicants; some single-lever "
          f"recourse does for {np.mean(tied_any):.1%}")

    rows = []
    print(f"\n  {'lever':<22}{'applies':>8}{'flips alone':>12}{'median change':>15}{'monotone path':>15}{'on a stated reason':>20}")
    for lv in rcfg.levers:
        app = sp.applicable[lv.id]
        t = res.single_t[lv.id]
        ok = np.isfinite(t)
        change = rec.relative_change(sp, lv, t)
        med = float(np.nanmedian(change[ok])) if ok.any() and lv.kind != "set" else None
        mono = res.monotone[lv.id][app]
        on_reason = float(np.mean([bool(lever_groups[lv.id] & stated[i]) for i in np.flatnonzero(ok)])) if ok.any() else None
        r = {"lever": lv.id, "action": lv.action, "kind": lv.kind, "groups": ",".join(sorted(lever_groups[lv.id])),
             "applies_share": float(app.mean()), "flips_alone_share": float(ok.mean()),
             "flips_alone_share_of_applicable": float(ok[app].mean()) if app.any() else None,
             "median_relative_change": med, "median_t": float(np.median(t[ok])) if ok.any() else None,
             "monotone_path_share": float(mono.mean()) if mono.size else None,
             "chosen_share": float(np.mean([bool(b) and lv.id in b["levers"] for b in res.best])),
             "flips_on_stated_reason_share": on_reason}
        rows.append(r)
        fmt = lambda v, f: "-" if v is None else format(v, f)
        print(f"  {lv.id:<22}{r['applies_share']:>8.1%}{r['flips_alone_share']:>12.1%}{fmt(med, '+.1%'):>15}"
              f"{fmt(r['monotone_path_share'], '.1%'):>15}{fmt(on_reason, '.1%'):>20}")
        if not synthetic and lv.kind != "set" and r["monotone_path_share"] is not None and r["monotone_path_share"] < 1.0:
            print(f"    note: G2's score rose somewhere along {lv.id} for {1 - r['monotone_path_share']:.1%} of applicants "
                  "(lever features without a monotone constraint)")

    print(f"\n== {SHOW} applicants (no case ids, no feature values)")
    for i in range(min(SHOW, n)):
        b = res.best[i]
        if not b:
            print(f"  #{i + 1} raw {es.raw[i]:+.3f}: no recourse within the bounds and two levers")
            continue
        parts = []
        for lid, t in b["levers"].items():
            lv = next(x for x in rcfg.levers if x.id == lid)
            ch = rec.relative_change(sp, lv, np.array([t]), np.array([i]))[0] if lv.kind != "set" else None
            parts.append(f"{lid} t={t:.3f}" + (f" ({ch:+.1%})" if ch is not None and np.isfinite(ch) else ""))
        print(f"  #{i + 1} raw {es.raw[i]:+.3f} -> {b['raw']:+.3f} (threshold {thr:+.3f}) via {' + '.join(parts)}"
              f"; re-scored {'below' if res.confirmed[i] else 'NOT below'}")

    results = run.work / "c16_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    table_out = pl.DataFrame(rows)
    table_out.write_csv(results / "lever_summary.csv")
    figures.plot_shares(table_out.select(pl.col("action").alias("label"), pl.col("flips_alone_share").alias("value")),
                        results / "recourse_by_lever.png",
                        f"{PRODUCTION}: rejected applicants one lever alone would get approved",
                        "Share of rejected validation applicants (change within the approved 5th-95th percentile)")
    summ = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label, "model": PRODUCTION,
            "model_source": model.source, "raw_threshold": thr,
            "explained": {"explained": n, "rejected": es.rejected, "fingerprint": es.fingerprint},
            "approved_training_applicants": approved.height, "targets": targets,
            "recourse_share": float(has.mean()), "single_lever_share": n_single / n, "pair_share": n_pair / n,
            "confirmed_share": conf, "changed_outside": res.changed_outside, "matrix_scoring_gap": gap,
            "cheapest_on_stated_reason_share": float(np.mean(tied_best)),
            "any_single_on_stated_reason_share": float(np.mean(tied_any)),
            "search_seconds": round(secs, 1), "levers": rows,
            "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
            "failures": failures}
    (results / "c16_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)
    return finish(failures, bundle, started)


def finish(failures: list[str], bundle, started: float) -> int:
    if bundle:
        print(f"\nbundle: {bundle}   elapsed {time.perf_counter() - started:.1f}s   peak memory {peak_rss_gb():.2f} GB")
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
