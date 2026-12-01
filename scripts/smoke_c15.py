"""C15: reason groups and the true adverse set on G2 (Sections 3.1 and 6.2).

    python scripts/smoke_c15.py                 # on Kaggle: fcr-build output + the models Dataset
    python scripts/smoke_c15.py --local [--definitions data/feature_definitions.csv]
    python scripts/smoke_c15.py --synthetic

Uses the saved G2 and its threshold; refits nothing. Test weeks are never read.

    map           configs/reason_groups.yaml applied to the dataset's features: every feature in exactly one
                  group, no rule unused, every masked feature in a non-nameable group
    attributions  C14's set-up through fcr.explain.pipeline (same references, same 5,000 rejected
                  validation applicants); reference fingerprints must equal results/c14's on the real data
    groups        group attribution = sum of members' attributions; groups + base value = raw log-odds
    adverse set   top 4 groups with positive attribution: over all groups, and over nameable groups only
    hand check    10 applicants: each adverse-set group re-derived by summing its members by name, an
                  independent path from the matrix product; printed without case ids or feature values

--definitions (local only) also writes data/reason_group_review.csv: feature, group, rule and the
competition's description, for hand review. It stays in data/, outside git.

Writes c15_results.zip (aggregates only): c15_summary.json, group_summary.csv, group_members.csv,
group_attribution.png.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from fcr.config import load_config, repo_root
from fcr.data.dataset import LEVELS
from fcr.eval import figures
from fcr.explain import groups as grp
from fcr.explain.pipeline import attribute, prepare
from fcr.explain.reference import LABELS, NAMES
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION, load_suite
from fcr.runinfo import git_commit, peak_rss_gb

TOL = 1e-6
HAND_CHECK = 10


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--definitions", type=Path, help="feature_definitions.csv, to write a local review sheet")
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
    k = cfg.explain.max_reasons

    # --- the map ----------------------------------------------------------------------------
    gmap = grp.GroupMap.load()
    synthetic = run.label.startswith("SYNTHETIC")
    assignment = grp.assign(gmap, features, run.registry, fallback="application_details" if synthetic else None)
    print(f"\n== Reason-group map: {len(gmap.groups)} groups, {len(gmap.rules)} rules, {len(features)} features")
    dead = assignment.dead_rules()
    if assignment.unmatched and synthetic:
        print(f"  NOTE: {len(assignment.unmatched)} invented synthetic columns match no real rule; "
              "put in application_details for this run only")
    elif assignment.unmatched:
        failures.append(f"{len(assignment.unmatched)} features match no rule: {assignment.unmatched[:8]}")
    if dead and not synthetic:
        failures.append(f"rules that match no model feature: {dead}")
    masked_named = [f for f, g in zip(features, assignment.feature_group)
                    if g and run.registry[f]["source_suffix"] == "M" and gmap.group(g).customer_nameable]
    if masked_named:
        failures.append(f"masked features in nameable groups: {masked_named[:5]}")
    counts = {g.id: len(assignment.members(g.id)) for g in gmap.groups}
    empty = [g for g, c in counts.items() if c == 0]
    print(f"  every feature in exactly one group: {'yes' if not assignment.unmatched else 'NO'}; "
          f"rules unused: {len(dead)}; groups with no feature here: {len(empty)}")
    print(f"  {'group':<31}{'features':>9}  {'mutability':<15}{'nameable':>9}")
    for g in gmap.groups:
        print(f"  {g.id:<31}{counts[g.id]:>9}  {g.mutability:<15}{'yes' if g.customer_nameable else 'no':>9}")
    if args.definitions:
        write_review(args.definitions, assignment, run.registry)
    if failures:
        return finish(failures, None, started)

    # --- attributions (C14's set-up) ------------------------------------------------------------
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    model = suite.production
    print(f"\n  {PRODUCTION}: {model.source}   reject if raw >= {model.threshold.raw_threshold:.4f} (tau {model.threshold.tau:.2%})")
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here (no saved model); numbers exercise the code only")
    t0 = time.perf_counter()
    es = attribute(prepare(model, train, validation, cfg), model)
    print(f"  {es.rows.height:,} of {es.rejected:,} rejected validation applicants explained against "
          f"{', '.join(LABELS[n] for n in NAMES)} in {time.perf_counter() - t0:.0f}s; explained set {es.fingerprint}")
    c14 = repo_root() / "results/c14/c14_summary.json"
    if run.label.startswith("REAL") and c14.is_file():
        prev = json.loads(c14.read_text())
        same_data = prev.get("dataset_commit") == table.manifest["commit"]
        for name in NAMES:
            was = prev["references"][name]["reference"]["fingerprint"]
            now = es.refs[name].fingerprint
            print(f"  {LABELS[name]} fingerprint {now} vs C14 {was}: {'same rows' if now == was else 'DIFFERENT'}")
            if same_data and now != was:
                failures.append(f"{LABELS[name]} is not the C14 reference ({now} vs {was})")

    # --- groups and adverse sets ----------------------------------------------------------------
    nameable = np.array([g.customer_nameable for g in gmap.groups])
    gphis, per_ref, rows_out = {}, {}, []
    print(f"\n== Group attributions and the true adverse set (top {k} positive groups)")
    for name in NAMES:
        gphi = grp.group_attributions(es.phis[name], assignment)
        err = float(np.abs(gphi.sum(axis=1) + es.bases[name] - es.raw).max())
        if err > TOL:
            failures.append(f"{LABELS[name]}: group attributions + base miss the raw score by {err:.2e}")
        gphis[name] = gphi
        rows, overall = grp.summarise(gphi, assignment, k)
        per_ref[name] = {**overall, "max_additivity_error": err, "base_raw": es.bases[name]}
        rows_out += [{"reference": LABELS[name], **r} for r in rows]
        sizes = overall["adverse_set_size_counts"]
        print(f"  {LABELS[name]:<11} additivity {err:.1e}; top-{k} groups hold "
              f"{overall[f'mean_top{k}_share_of_positive']:.1%} of the push ({overall[f'mean_top{k}_share_of_positive_nameable']:.1%} "
              f"nameable only); non-nameable groups hold {overall['non_nameable_share_of_positive']:.1%}, are in "
              f"{overall['adverse_set_has_non_nameable_share']:.1%} of adverse sets and first for "
              f"{overall['first_reason_non_nameable_share']:.1%}; something changeable in "
              f"{overall['adverse_set_has_changeable_share']:.1%} of letters; set sizes {sizes}")
    table_out = pl.DataFrame(rows_out)
    print(f"\n  {'group':<31}{'R-appr. first':>14}{'R-appr. in set':>15}{'R-all first':>12}{'share of push':>15}")
    appr = table_out.filter(pl.col("reference") == LABELS["approved_near_threshold"]).sort("first_reason_share_nameable", descending=True)
    alls = {r["group"]: r for r in table_out.filter(pl.col("reference") == LABELS["all"]).iter_rows(named=True)}
    for r in appr.iter_rows(named=True):
        print(f"  {r['group']:<31}{r['first_reason_share_nameable']:>14.1%}{r['in_adverse_set_share_nameable']:>15.1%}"
              f"{alls[r['group']]['first_reason_share_nameable']:>12.1%}{r['share_of_positive']:>15.1%}")
    cmp = {"all_groups": grp.compare_sets(gphis["all"], gphis["approved_near_threshold"], k),
           "nameable_groups": grp.compare_sets(gphis["all"], gphis["approved_near_threshold"], k, nameable)}
    c = cmp["nameable_groups"]
    print(f"\n== Does the reference change the reasons? (group level, nameable; stability across seeds and perturbations is C17)")
    print(f"  same first reason under R-all and R-approved: {c['first_reason_agreement']:.1%}; mean Jaccard of the "
          f"adverse sets {c[f'mean_top{k}_jaccard']:.2f}; identical sets {c[f'top{k}_identical_share']:.1%}")

    # --- hand check: re-derive 10 adverse sets by name ----------------------------------------------
    print(f"\n== Hand check: {HAND_CHECK} applicants under R-approved (no case ids, no feature values)")
    phi = es.phis["approved_near_threshold"]
    gphi = gphis["approved_near_threshold"]
    sets = grp.adverse_sets(gphi, k, nameable)
    col = {f: j for j, f in enumerate(features)}
    worst = 0.0
    for i in range(min(HAND_CHECK, phi.shape[0])):
        parts = []
        for gi in sets[i][sets[i] >= 0]:
            gid = gmap.groups[gi].id
            by_name = sum(phi[i, col[f]] for f in assignment.members(gid))
            worst = max(worst, abs(by_name - gphi[i, gi]))
            top = max(assignment.members(gid), key=lambda f: phi[i, col[f]])
            parts.append(f"{gid} {gphi[i, gi]:+.3f} (by name {by_name:+.3f}; largest member {top} {phi[i, col[top]]:+.3f})")
        print(f"  #{i + 1:<2} raw {es.raw[i]:+.3f} = base {es.bases['approved_near_threshold']:+.3f} + {gphi[i].sum():+.3f}")
        for j, p in enumerate(parts, 1):
            print(f"       {j}. {p}")
    print(f"  largest difference between the matrix sum and the by-name sum: {worst:.1e}")
    if worst > TOL:
        failures.append(f"group sums by name differ from the matrix sums by {worst:.2e}")

    # --- write ------------------------------------------------------------------------------
    results = run.work / "c15_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    table_out.write_csv(results / "group_summary.csv")
    pl.DataFrame({"feature": features, "group": assignment.feature_group,
                  "rule": assignment.rule_index}).write_csv(results / "group_members.csv")
    label = {g.id: g.customer_label for g in gmap.groups}
    fig_table = table_out.select(pl.col("group").replace_strict(label).alias("feature"), "reference",
                                 pl.col("share_of_positive").alias("mean_positive_phi"))
    figures.plot_reference_attribution(fig_table, results / "group_attribution.png",
                                       f"{PRODUCTION}: share of the push toward default by reason group",
                                       top=len(gmap.groups),
                                       xlabel="Share of all positive group attribution, rejected validation applicants",
                                       percent=True)
    summ = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label,
            "model": PRODUCTION, "model_source": model.source, "groups": len(gmap.groups), "rules": len(gmap.rules),
            "features": len(features), "group_feature_counts": counts, "max_reasons": k,
            "explained": {"split": "validation", "rejected": es.rejected, "explained": es.rows.height,
                          "fingerprint": es.fingerprint},
            "reference_fingerprints": {n: es.refs[n].fingerprint for n in NAMES},
            "references": per_ref, "reference_comparison": cmp, "hand_check_max_difference": worst,
            "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
            "failures": failures}
    (results / "c15_summary.json").write_text(json.dumps(summ, indent=1))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)
    return finish(failures, bundle, started)


def write_review(definitions: Path, assignment: grp.Assignment, registry: dict) -> None:
    from fcr.data.loader import read_feature_definitions
    defs = read_feature_definitions(definitions)
    out = repo_root() / "data" / "reason_group_review.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "feature", "source", "stat", "rule", "definition"])
        for f, g, r in sorted(zip(assignment.features, assignment.feature_group, assignment.rule_index),
                              key=lambda t: (t[1], t[0])):
            src = registry[f].get("source") or ""
            w.writerow([g, f, src, registry[f].get("stat"), r, defs.get(src, "")])
    print(f"  review sheet (local only, not committed): {out}")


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
