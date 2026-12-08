"""C17: explanation stability and the claim-3 ablations M1-M3 on the validation-week rejected sample (Section 7).

    python scripts/smoke_c17.py                 # on Kaggle: fcr-build output + the models Dataset (about 3-4 hours)
    python scripts/smoke_c17.py --local [--seeds 2 --draws 2]
    python scripts/smoke_c17.py --synthetic
    python scripts/smoke_c17.py --test-weeks    # C23.1, on Kaggle: claim 3 on the test weeks (the final run)

With --test-weeks (C23.1) the applicants are up to 5,000 rejected TEST-week applicants (same seeded draw), read through
fcr.models.runs.open_final; everything else, the models, seeds, draws, references and the rule, is unchanged. It is
part of the one-time final evaluation: on Kaggle it refuses if results/c23_1 is already committed, unless
FCR_C23_RERUN=1 (an interrupted or failed run). Writes c23_1_results.zip with c23_1_summary.json in place of c17's.

The applicants are C14-C16's 5,000 rejected validation applicants (fingerprint checked against results/c16).
Test weeks are never read. The reference rows are production G2's R-all and R-approved (C14 fingerprints), held
fixed for every model, so that only the model varies.

Definitions, fixed before the first real run (Section 7.2):
    reasons            the true adverse set: top 4 nameable groups (C15); for M3, the top 4 raw features
    seed stability     each model refit with `evaluation.stability_seeds` other seeds (same tuned parameters, same
                       constraints, early-stopped on validation as in C9/C10) against the production model:
                       mean Jaccard of the reasons, first-reason agreement, identical sets
    perturbation       amount (A-suffix) features x (1 +/- `evaluation.perturbation_share`), each cell a random sign,
                       ratios rescaled consistently; production model and reference fixed; same metrics
    recourse validity  range validity: share of single-lever recourse for which every larger change along the same
                       lever is also approved (fcr.explain.recourse.range_validity), C16's levers and bounds, each
                       model with its own threshold and its own approved training population
    path monotonicity  share of applicants whose score never rises along a lever (C16)

Claim 3 (Section 7.3), provisional on validation weeks; C23 repeats it on test weeks:
    M1 (G1 instead of G2)          effect = G2 minus G1 in range validity (per lever, pooled) and in seed and
                                   perturbation stability (R-approved, groups)
    M2 (R-all instead of R-approved) effect = R-approved minus R-all in seed and perturbation stability
    supported if any effect >= 10 points; falsified if every effect < 5 points; else inconclusive.
M3 (raw features instead of groups) is reported with the same stability metrics; it is not part of the claim-3 rule.

Seed models are cached in the run's working directory as they are fitted, so an interrupted run resumes; seed models
found under an attached input's c17_models/ folder (a Dataset made from an earlier C17 output) are used instead of
refitting (C15.2 rerun). Their feature list must match the dataset's.

Writes c17_results.zip (aggregates only): c17_summary.json, stability.csv, recourse_m1.csv, stability.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from fcr.config import load_config, repo_root, resolve_path
from fcr.data.dataset import KAGGLE_INPUT_ROOT, LEVELS
from fcr.eval import figures
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.explain import stability as stab
from fcr.explain import summary as ssum
from fcr.explain.pipeline import prepare
from fcr.explain.reference import LABELS, NAMES
from fcr.explain.treeshap import Ensemble, interventional_shap
from fcr.models import gbm, monotone
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_final, open_run
from fcr.models.suite import QUICK, load_suite
from fcr.runinfo import git_commit, peak_rss_gb


def attached_model(name: str) -> list:
    """A seed model from an attached input: under a c17_models/ folder first, else anywhere (a Dataset version
    uploaded with the files flat). Seed models depend only on the data and the tuned parameters, not the map."""
    if not KAGGLE_INPUT_ROOT.is_dir():
        return []
    return sorted(KAGGLE_INPUT_ROOT.glob(f"**/c17_models/{name}")) or sorted(KAGGLE_INPUT_ROOT.glob(f"**/{name}"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--seeds", type=int, help="refits per model (default evaluation.stability_seeds)")
    parser.add_argument("--draws", type=int, help="perturbation draws (default evaluation.stability_seeds)")
    parser.add_argument("--test-weeks", action="store_true", help="C23.1: explain rejected test-week applicants")
    args = parser.parse_args()
    started = time.perf_counter()
    on_test = args.test_weeks
    tag = "c23_1" if on_test else "c17"
    rerun = os.environ.get("FCR_C23_RERUN", "").strip() == "1"
    if on_test and mode_from_args(args) == "real" and (repo_root() / "results/c23_1/c23_1_summary.json").is_file() \
            and not rerun:
        print("results/c23_1 is committed: claim 3 has been run on the test weeks once already (Section 7.5). "
              "Set FCR_C23_RERUN=1 only to repeat an interrupted or failed run.")
        return 1
    if on_test:
        fr = open_final(load_config(), mode_from_args(args))
        run = fr.run if fr is not None else None
    else:
        run = open_run(load_config(), mode_from_args(args))
    if run is None:
        return 1
    cfg, table, train, validation = run.cfg, run.table, run.train, run.validation
    explained_split = fr.test if on_test else validation
    weeks = "test" if on_test else "validation"
    for frame in (train, validation):
        assert_no_test(frame, cfg)
    real = run.label.startswith("REAL")
    synthetic = run.label.startswith("SYNTHETIC")
    n_seeds = args.seeds or cfg.evaluation.stability_seeds
    n_draws = args.draws or cfg.evaluation.stability_seeds
    share = cfg.evaluation.perturbation_share
    k = cfg.explain.max_reasons
    print(f"mode: {run.label}   commit {git_commit()}   features {run.directory}")
    print(f"dataset built at {table.manifest['commit']}; train {train.height:,} / validation {validation.height:,}; "
          f"{n_seeds} seeds, {n_draws} perturbation draws of +/-{share:.0%}")
    features = table.features
    failures: list[str] = []
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    gmap = grp.GroupMap.load()
    assignment = grp.assign(gmap, features, run.registry, fallback="application_details" if synthetic else None)
    nameable = np.array([g.customer_nameable for g in gmap.groups])
    suite = load_suite(run, features, categorical, levels)
    g2, g1 = suite.models["G2"], suite.models["G1"]
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here (no saved model); numbers exercise the code only")

    # --- the applicants and the fixed references (production G2's, as in C14-C16) ---------------------------------
    es = prepare(g2, train, explained_split, cfg)
    print(f"  {es.rows.height:,} of {es.rejected:,} rejected {weeks}-week applicants; explained set {es.fingerprint}")
    c16 = repo_root() / "results/c16/c16_summary.json"
    if real and c16.is_file() and not on_test:
        was = json.loads(c16.read_text())["explained"]["fingerprint"]
        if was != es.fingerprint:
            failures.append(f"explained applicants differ from C16 ({es.fingerprint} vs {was})")
        print(f"  explained set vs C16 {was}: {'same applicants' if was == es.fingerprint else 'DIFFERENT'}")
    if failures:
        return finish(failures, None, started)

    # --- seed refits (cached) ---------------------------------------------------------------------------------------
    seeds = [cfg.project.seed + 1 + i for i in range(n_seeds)]
    cache = run.work / "c17_models"
    cache.mkdir(parents=True, exist_ok=True)
    params = {"G1": QUICK, "G2": QUICK}
    if real:
        params = {"G1": json.loads((repo_root() / "results/c09/g1_metrics.json").read_text())["final_params"],
                  "G2": json.loads((repo_root() / "results/c10/g2_metrics.json").read_text())["final_params"]}
        with (repo_root() / "results/c10/monotone_check.csv").open() as fh:
            directions = {r["feature"]: int(r["declared"]) for r in csv.DictReader(fh) if r["status"] == "confirmed"}
    else:
        d = monotone.load_directions(resolve_path("configs/monotone_directions.yaml"))
        recs, _ = monotone.check_against_data(train, monotone.assign(features, run.registry, d))
        directions = monotone.confirmed(recs)
    extra = {"G1": None, "G2": {"monotone_constraints": monotone.constraint_vector(features, directions),
                                "monotone_constraints_method": "intermediate"}}
    print(f"\n== Seed refits: G1 and G2 x {n_seeds} seeds {seeds} ({len(directions)} monotone directions for G2)")
    if not real:
        print("  NOTE: quick-fit parameters use no row or feature subsampling, so seeds change nothing here; the real "
              "G1 and G2 parameters subsample (C9, C10)")
    boosters = {("G2", None): g2.booster, ("G1", None): g1.booster}
    dsets = None
    for name in ("G2", "G1"):
        for s in seeds:
            path = cache / f"{name.lower()}_seed{s}.txt"
            attached = attached_model(path.name)
            if path.is_file() or attached:
                src = path if path.is_file() else attached[0]
                boosters[(name, s)] = lgb.Booster(model_file=str(src))
                print(f"  {name} seed {s}: {'cached' if src == path else f'from attached input {src}'}")
                continue
            if dsets is None:
                dtr = gbm.dataset(train, features, categorical, levels)
                dsets = (dtr, gbm.dataset(validation, features, categorical, levels, reference=dtr))
            t0 = time.perf_counter()
            b = gbm.fit(dsets[0], dsets[1], params[name], cfg.model.gbm, s, extra=extra[name])
            b.save_model(str(path), num_iteration=b.best_iteration)
            boosters[(name, s)] = lgb.Booster(model_file=str(path))
            print(f"  {name} seed {s}: {b.best_iteration} rounds in {time.perf_counter() - t0:.0f}s")
    dsets = None

    # --- attributions and reasons for every variant -------------------------------------------------------------------
    sets_g, sets_f = {}, {}          # (model, seed, draw, ref) -> adverse sets (groups) / top-k features
    ratios_spec = [r.model_dump() for r in cfg.features.ratios]
    col = {f: j for j, f in enumerate(features)}
    amount_cols = [col[f] for f in features if run.registry[f]["source_suffix"] == "A" and f not in categorical]
    ratio_cols = [(col[r["name"]], col.get(r["numerator"]), col.get(r["denominator"]))
                  for r in ratios_spec if r["name"] in col]

    encoded = {}

    def matrix(booster) -> np.ndarray:
        """The explained applicants encoded with this model's own stored categories."""
        ens = Ensemble.from_booster(booster)
        return ens.encode(es.rows, g2.categorical, g2.levels)

    def reasons(booster, X_override=None, key=None):
        ens = Ensemble.from_booster(booster)
        X = matrix(booster) if X_override is None else X_override
        for ref in NAMES:
            R = ens.encode(es.refs[ref].rows, g2.categorical, g2.levels)
            phi, _ = interventional_shap(ens, X, R)
            gphi = grp.group_attributions(phi, assignment)
            sets_g[key + (ref,)] = grp.adverse_sets(gphi, k, nameable)
            sets_f[key + (ref,)] = ssum.top_positive(phi, k)

    t0 = time.perf_counter()
    for (name, s), b in boosters.items():
        reasons(b, key=(name, s, None))
    for name in ("G2", "G1"):
        for d in range(n_draws):
            base_X = encoded.setdefault(name, matrix(boosters[(name, None)]))
            Xp = stab.perturb(base_X, amount_cols, ratio_cols, share, np.random.default_rng(cfg.project.seed + 100 + d))
            reasons(boosters[(name, None)], Xp, key=(name, None, d))
    print(f"\n== Attributions: {len(sets_g)} variant x reference combinations in {time.perf_counter() - t0:.0f}s")

    rows = []
    for name in ("G2", "G1"):
        for ref in NAMES:
            for level, store in (("groups", sets_g), ("features", sets_f)):
                base = store[(name, None, None, ref)]
                seeds_s = stab.summarise(base, [store[(name, s, None, ref)] for s in seeds])
                pert_s = stab.summarise(base, [store[(name, None, d, ref)] for d in range(n_draws)])
                rows.append({"model": name, "reference": LABELS[ref], "level": level, "kind": "seeds", **seeds_s})
                rows.append({"model": name, "reference": LABELS[ref], "level": level, "kind": "perturbation", **pert_s})
        for level, store in (("groups", sets_g), ("features", sets_f)):
            m2 = stab.compare(store[(name, None, None, "approved_near_threshold")], store[(name, None, None, "all")])
            rows.append({"model": name, "reference": "R-approved vs R-all", "level": level, "kind": "references",
                         "n": 1, "jaccard_min": m2["jaccard"], **m2})
    st = pl.DataFrame(rows)
    print(f"  {'model':<6}{'reference':<21}{'level':<10}{'kind':<14}{'Jaccard':>9}{'min':>7}{'first':>8}{'identical':>11}")
    for r in st.iter_rows(named=True):
        print(f"  {r['model']:<6}{r['reference']:<21}{r['level']:<10}{r['kind']:<14}{r['jaccard']:>9.3f}"
              f"{r['jaccard_min']:>7.3f}{r['first_agreement']:>8.1%}{r['identical']:>11.1%}")

    # --- M1 recourse: the same levers under G1 and G2 -----------------------------------------------------------------
    rcfg = rec.RecourseConfig.load()
    fset = set(features)
    if synthetic:
        trimmed = []
        for lv in rcfg.levers:
            if lv.kind == "set":
                keep = {c: v for c, v in lv.set.items() if c in fset}
                if keep:
                    trimmed.append(lv.model_copy(update={"set": keep}))
            elif lv.anchor in fset:
                trimmed.append(lv.model_copy(update={"features": [c for c in lv.features if c in fset]}))
        rcfg = rcfg.model_copy(update={"levers": trimmed})
    rec_rows, pooled = [], {}
    print(f"\n== M1 recourse under each model's own threshold and approved population")
    for name, model in (("G2", g2), ("G1", g1)):
        thr = model.threshold.raw_threshold
        raw_train = es.raw_train if name == "G2" else model.raw(train)
        approved = train.filter(pl.Series(raw_train < thr))
        ens = Ensemble.from_booster(model.booster)
        X = ens.encode(es.rows, model.categorical, model.levels)

        def score(M, b=model.booster):
            return np.asarray(b.predict(M, raw_score=True), dtype=float)

        rejected = score(X) >= thr
        Xr = X[rejected]
        sp = rec.build_space(rcfg, features, ratios_spec, Xr, rec.lever_targets(rcfg, approved))
        res = rec.search(sp, Xr, score, thr, rcfg)
        rv = rec.range_validity(sp, Xr, res, score, thr, rcfg.grid_points)
        has = np.array([bool(b) for b in res.best])
        all_rv = np.concatenate([v[np.isfinite(v)] for v in rv.values()]) if rv else np.array([])
        pooled[name] = float(all_rv.mean()) if all_rv.size else None
        conf = float(res.confirmed[has].mean()) if has.any() else 1.0
        if conf < 1.0:
            failures.append(f"{name}: only {conf:.2%} of recourse re-scores below the threshold")
        print(f"  {name}: {rejected.sum():,} of the {X.shape[0]:,} rejected by {name}; recourse for {has.mean():.1%}; "
              f"re-scored {conf:.1%}; range-valid {pooled[name]:.1%} of single-lever recourse" if pooled[name] is not None
              else f"  {name}: no single-lever recourse")
        for lv in rcfg.levers:
            app = sp.applicable[lv.id]
            t = res.single_t[lv.id]
            ok = np.isfinite(t)
            v = rv[lv.id][np.isfinite(rv[lv.id])]
            r = {"model": name, "lever": lv.id, "rejected": int(rejected.sum()), "applies_share": float(app.mean()),
                 "flips_alone_share": float(ok.mean()),
                 "monotone_path_share": float(res.monotone[lv.id][app].mean()) if app.any() else None,
                 "range_valid_share": float(v.mean()) if v.size else None, "range_valid_n": int(v.size)}
            rec_rows.append(r)
            fmt = lambda x, f: "-" if x is None else format(x, f)
            print(f"    {lv.id:<22} applies {r['applies_share']:6.1%}  flips {r['flips_alone_share']:6.1%}  "
                  f"monotone {fmt(r['monotone_path_share'], '6.1%')}  range-valid {fmt(r['range_valid_share'], '6.1%')} (n={v.size})")
    rm = pl.DataFrame(rec_rows)

    # --- claim 3 ----------------------------------------------------------------------------------------------------
    def get(model, ref, level, kind):
        return st.filter((pl.col("model") == model) & (pl.col("reference") == ref) & (pl.col("level") == level)
                         & (pl.col("kind") == kind))["jaccard"][0]

    appr, alls = LABELS["approved_near_threshold"], LABELS["all"]
    effects = {
        "M1 range validity (G2 - G1)": (pooled["G2"] - pooled["G1"]) if None not in (pooled["G2"], pooled["G1"]) else None,
        "M1 seed stability (G2 - G1)": get("G2", appr, "groups", "seeds") - get("G1", appr, "groups", "seeds"),
        "M1 perturbation stability (G2 - G1)": get("G2", appr, "groups", "perturbation") - get("G1", appr, "groups", "perturbation"),
        "M2 seed stability (R-approved - R-all)": get("G2", appr, "groups", "seeds") - get("G2", alls, "groups", "seeds"),
        "M2 perturbation stability (R-approved - R-all)": get("G2", appr, "groups", "perturbation") - get("G2", alls, "groups", "perturbation"),
    }
    m3 = {"M3 seed stability (groups - features)": get("G2", appr, "groups", "seeds") - get("G2", appr, "features", "seeds"),
          "M3 perturbation stability (groups - features)": get("G2", appr, "groups", "perturbation") - get("G2", appr, "features", "perturbation")}
    verdict = stab.verdict(effects)
    c10 = json.loads((repo_root() / "results/c10/c10_summary.json").read_text()) if real else {}
    print(f"\n== Claim 3 ({'test weeks, the final verdict' if on_test else 'provisional, validation weeks; C23.1 repeats on test weeks'}): "
          f"{verdict.upper()}")
    for name, v in {**effects, **m3}.items():
        print(f"  {name:<50}{'-' if v is None else format(v * 100, '+.1f') + ' points'}")
    if c10:
        print(f"  context from C10: monotonicity costs {c10['g1_minus_g2_auc']:.4f} validation AUC; ICE curves against the "
              f"declared direction: G2 {c10['g2_violating_curves']:,} of {c10['ice_curves']:,}, G1 {c10['g1_violating_curves']:,}")

    # --- write ----------------------------------------------------------------------------------------------------------
    results = run.work / f"{tag}_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    st.write_csv(results / "stability.csv")
    rm.write_csv(results / "recourse_m1.csv")
    fig = (st.filter((pl.col("kind") != "references") & (pl.col("reference") == appr))
           .with_columns(pl.format("{} - {}", pl.col("kind"), pl.col("level")).alias("label"))
           .select("label", pl.col("model").alias("series"), pl.col("jaccard").alias("value")))
    figures.plot_paired(fig, results / "stability.png",
                        "Reason stability under retraining seeds and +/-1% perturbations (R-approved)",
                        "Mean Jaccard of each applicant's top 4 reasons against the production model")
    summ = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label, "weeks": weeks,
            "rerun": rerun if on_test else None,
            "explained": {"explained": es.rows.height, "rejected": es.rejected, "fingerprint": es.fingerprint},
            "seeds": seeds, "draws": n_draws, "perturbation_share": share, "monotone_directions": len(directions),
            "range_validity_pooled": pooled, "effects": effects, "m3": m3, "claim3_verdict": verdict,
            "claim3_rule": "supported if any effect >= 10 points; falsified if all < 5; else inconclusive (Section 7.3)",
            "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
            "failures": failures}
    (results / f"{tag}_summary.json").write_text(json.dumps(summ, indent=1, default=float))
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
