"""C14: interventional TreeSHAP on G2 against two reference populations, R-all and R-approved (Section 6.1).

    python scripts/smoke_c14.py                 # on Kaggle: fcr-build output + the models Dataset from C11
    python scripts/smoke_c14.py --local
    python scripts/smoke_c14.py --synthetic

Uses the saved G2 and its threshold (refits nothing on Kaggle). Test weeks are never read.

    references    R-all: 1,000 random training applicants. R-approved: 1,000 training applicants G2
                  approves whose score is in the riskiest 10% of approvals (just below tau). Seeded, and
                  recorded by a fingerprint of their case ids so later commits reuse exactly these rows.
    explained     rejected validation applicants (G2 at tau), up to evaluation.deterministic_explain_max
    attributions  fcr.explain.treeshap: exact interventional TreeSHAP on the raw log-odds, written here
                  because shap's interventional mode does not accept categorical splits

Checks (the C14 exit criterion is the first):
    additivity    attributions + base value equal G2's raw log-odds for every explained applicant
    leaves        the parsed trees send every row to the leaf LightGBM's own pred_leaf reports
    base value    equals the mean raw score of the reference rows
    sign          against R-approved every rejected applicant's attributions sum to more than 0, since
                  each scores above tau and each reference row below it

Writes c14_results.zip (aggregates only): c14_summary.json, attribution_by_feature.csv,
reference_attribution.png. No applicant-level attribution leaves Kaggle.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time

import numpy as np
import polars as pl

from fcr.config import load_config
from fcr.data.dataset import LEVELS
from fcr.eval import figures
from fcr.explain import summary as ssum
from fcr.explain.reference import LABELS, NAMES, draw_references
from fcr.explain.treeshap import Ensemble, interventional_shap
from fcr.models import gbm
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION, load_suite
from fcr.runinfo import git_commit, peak_rss_gb

ADDITIVITY_TOL = 1e-6
LEAF_CHECK_ROWS = 2000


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
    model = suite.production
    print(f"  {PRODUCTION}: {model.source}   reject if raw >= {model.threshold.raw_threshold:.4f} (tau {model.threshold.tau:.2%})")
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here (no saved model); numbers exercise the code only")
    failures: list[str] = []
    k = cfg.explain.max_reasons
    masked = np.array([run.registry[f]["source_suffix"] == "M" for f in features])
    protected = set(cfg.protected.columns) | set(cfg.protected.proxy_columns)
    leaked = [f for f in features if run.registry[f].get("source") in protected]
    if leaked:
        failures.append(f"protected or proxy columns among the model features: {leaked[:5]}")

    # --- references (training weeks) ------------------------------------------------------
    t0 = time.perf_counter()
    raw_train = model.raw(train)
    refs = draw_references(train, raw_train, model.threshold.raw_threshold, cfg.explain, cfg.project.seed)
    print(f"\n== Reference populations (training weeks; scored in {time.perf_counter() - t0:.0f}s)")
    for r in refs.values():
        band = (f", band raw {r.band[0]:.3f} to {r.band[1]:.3f}" if r.band else "")
        print(f"  {r.label:<11} {r.rows.height:>5,} rows from {r.pool_cases:>9,}{band}; mean PD "
              f"{model.calibrator.predict(np.array([r.raw.mean()]))[0]:.2%} at the mean raw score; "
              f"fingerprint {r.fingerprint}")

    # --- explicands: rejected validation applicants ---------------------------------------------
    raw_val = model.raw(validation)
    rejected_idx = np.flatnonzero(model.threshold.rejects(raw_val))
    cap = cfg.evaluation.deterministic_explain_max
    rng = np.random.default_rng(cfg.project.seed)
    pick = np.sort(rng.choice(rejected_idx, size=min(cap, rejected_idx.size), replace=False))
    explained = validation[pick.tolist()]
    raw_x = raw_val[pick]
    print(f"\n== Explaining {explained.height:,} of {rejected_idx.size:,} rejected validation applicants "
          f"(cap {cap:,}; {validation.height:,} validation applicants)")

    ens = Ensemble.from_booster(model.booster)
    if ens.feature_names != features:
        failures.append("the booster's feature order differs from the dataset's")
    X = ens.encode(explained, model.categorical, model.levels)

    # --- leaf check: parsed trees route rows exactly as LightGBM does ------------------------------
    sub = explained.head(LEAF_CHECK_ROWS)
    lgb_leaves = model.booster.predict(gbm.lgb_frame(sub, features, model.categorical, model.levels), pred_leaf=True)
    ours = ens.leaves(X[:sub.height])
    leaf_mismatch = float((ours != np.asarray(lgb_leaves).reshape(ours.shape)).mean())
    print(f"  {len(ens.trees):,} trees, deepest leaf path {max(len(p) for t in ens.trees for p in t.paths)} splits; "
          f"leaf routing vs LightGBM pred_leaf on {sub.height:,} rows x {len(ens.trees):,} trees: "
          f"{'identical' if leaf_mismatch == 0 else f'{leaf_mismatch:.4%} differ'}")
    if leaf_mismatch:
        failures.append(f"parsed trees route {leaf_mismatch:.4%} of (row, tree) pairs differently from LightGBM")

    # --- attributions ------------------------------------------------------------------------
    phis, per_ref, feature_rows = {}, {}, []
    print(f"\n== Interventional TreeSHAP on {PRODUCTION}, raw log-odds")
    print(f"  {'reference':<11}{'seconds':>8}{'base raw':>10}{'base PD':>9}{'max |additivity err|':>22}"
          f"{'min sum phi':>13}{f'top-{k} share':>12}{'masked share':>14}")
    for name in NAMES:
        ref = refs[name]
        R = ens.encode(ref.rows, model.categorical, model.levels)
        t0 = time.perf_counter()
        phi, base = interventional_shap(ens, X, R)
        secs = time.perf_counter() - t0
        err = float(np.abs(phi.sum(axis=1) + base - raw_x).max())
        base_err = abs(base - float(ref.raw.mean()))
        conc = ssum.concentration(phi, masked, k)
        phis[name] = phi
        per_ref[name] = {"reference": ref.summary(), "seconds": round(secs, 1), "base_raw": base,
                         "base_pd": float(model.calibrator.predict(np.array([base]))[0]),
                         "max_additivity_error": err, "base_vs_reference_mean_error": base_err, **conc}
        print(f"  {ref.label:<11}{secs:>8.0f}{base:>10.4f}{per_ref[name]['base_pd']:>9.2%}{err:>22.2e}"
              f"{conc['min_sum_phi']:>13.4f}{conc[f'mean_top{k}_share_of_positive']:>12.1%}"
              f"{conc['mean_masked_share_of_positive']:>14.1%}")
        if err > ADDITIVITY_TOL:
            failures.append(f"{ref.label}: attributions + base miss the raw score by up to {err:.2e} (tolerance {ADDITIVITY_TOL})")
        if base_err > ADDITIVITY_TOL:
            failures.append(f"{ref.label}: base value {base:.6f} differs from the reference rows' mean raw score")
        if name == "approved_near_threshold" and conc["min_sum_phi"] <= 0:
            failures.append("against R-approved some rejected applicant's attributions do not sum above 0")
        ft = ssum.feature_table(phi, features, masked, k).with_columns(pl.lit(ref.label).alias("reference"))
        feature_rows.append(ft)

    cmp = ssum.compare(phis["all"], phis["approved_near_threshold"], k)
    by_feature = pl.concat(feature_rows).select("reference", pl.exclude("reference"))
    print(f"\n== Does the reference change the answer? (feature level; the pre-registered group-level M2 is C17)")
    print(f"  same first feature under R-all and R-approved: {cmp['first_feature_agreement']:.1%} of applicants; "
          f"mean Jaccard of the top-{k} positive features {cmp[f'mean_top{k}_jaccard']:.2f}; "
          f"identical top-{k} set {cmp[f'top{k}_identical_share']:.1%}")
    print(f"\n== Top features by mean push toward default (R-approved), with R-all alongside")
    lead = by_feature.filter(pl.col("reference") == LABELS["approved_near_threshold"]).head(10)
    other = dict(by_feature.filter(pl.col("reference") == LABELS["all"]).select("feature", "mean_positive_phi").iter_rows())
    print(f"  {'feature':<46}{'masked':>7}{'R-approved':>12}{'R-all':>9}{'first (R-appr.)':>17}")
    for r in lead.iter_rows(named=True):
        print(f"  {r['feature']:<46}{'yes' if r['masked'] else '':>7}{r['mean_positive_phi']:>12.4f}"
              f"{other[r['feature']]:>9.4f}{r['first_share']:>17.1%}")

    # --- write ----------------------------------------------------------------------------
    results = run.work / "c14_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    by_feature.write_csv(results / "attribution_by_feature.csv")
    figures.plot_reference_attribution(
        by_feature.select("feature", "reference", "mean_positive_phi"), results / "reference_attribution.png",
        f"{PRODUCTION}: push toward default per feature, rejected validation applicants")
    summ = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label,
            "model": PRODUCTION, "model_source": model.source, "method": "interventional TreeSHAP (fcr.explain.treeshap), raw log-odds",
            "raw_threshold": model.threshold.raw_threshold, "tau": model.threshold.tau,
            "explained": {"split": "validation", "rejected": int(rejected_idx.size), "explained": int(explained.height),
                          "cap": cap, "seed": cfg.project.seed},
            "trees": len(ens.trees), "leaf_mismatch_share": leaf_mismatch, "leaf_check_rows": sub.height,
            "additivity_tolerance": ADDITIVITY_TOL, "max_reasons": k, "masked_features": int(masked.sum()),
            "n_features": len(features), "references": per_ref, "reference_comparison": cmp,
            "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
            "failures": failures}
    (results / "c14_summary.json").write_text(json.dumps(summ, indent=1))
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
