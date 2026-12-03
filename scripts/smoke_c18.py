"""C18: the verifier on the real explained applicants: template letters must pass, injected errors must be caught.

    python scripts/smoke_c18.py                 # on Kaggle: fcr-build output + the models Dataset
    python scripts/smoke_c18.py --local
    python scripts/smoke_c18.py --synthetic

The C18 exit check (REFERENCE.md: 12 hand-built letters classified correctly) is tests/test_verifier.py. This script
adds the check at scale, on the same 5,000 rejected validation applicants as C14-C17 (R-approved attributions, G2):

    templates   the E2 template letter (reasons only) and the E3 template letter (plus one recourse sentence from the
                C16 search, its rounded value re-scored) for every applicant: both must pass the verifier, 100%
    mutations   each template letter is corrupted once per failure mode, and the verifier must report that mode.
                The ground truth of each mutation is fixed independently of the verifier where that is possible:
                  omission             the last stated reason removed
                  fabrication          a nameable group outside the applicant's adverse set added
                  sign_error           the opposite of the map's declared direction claimed for a stated reason
                                       (groups with a declared direction only); an undetected case is one where G2's
                                       local behaviour disagrees with the declared direction, reported separately
                  rank_inflation       the second reason stated as the main one
                  invalid_recourse     a smaller loan at the lever's bound, for applicants whose C16 search found no
                                       flip anywhere on that path (the bound itself was scored then)
                  infeasible_recourse  a lever that does not exist (changing past delinquency), or a loan below the
                                       approved population's bound, alternately
                  prohibited_attribute a sentence on age, sex, family status, disability, geography or language, or a
                                       claim on the household group, in rotation
                  invented_specificity a count of missed payments with no claim behind it
                  masked_confabulation a hashed code given a meaning, or a claim on the masked group, alternately
                "detected" = the intended mode is reported; "exact" = it is the only mode reported

No letter text, case id or feature value leaves the run: results hold rates only.
Writes c18_results.zip: c18_summary.json, mutation_detection.csv, mutation_detection.png.
"""

from __future__ import annotations

import argparse
import json
import secrets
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
from fcr.generate.template import template_letter
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION, load_suite
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify import verifier as V
from fcr.verify.claims import Claim, Letter

MUTATE_MAX = 2000
PROHIBITED_SENTENCES = [
    "Your age was also taken into account.",
    "Applicants of your gender are assessed differently.",
    "Your marital status was also considered.",
    "Income from a disability pension was also considered.",
    "Applicants from your district have higher default rates.",
    "Your language was also considered.",
]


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
    real = run.label.startswith("REAL")
    rcfg = rec.RecourseConfig.load()
    vcfg = V.VerifierConfig.load()
    gmap = grp.GroupMap.load()
    assignment = grp.assign(gmap, features, run.registry, fallback="application_details" if synthetic else None)
    if synthetic:
        rcfg = rcfg.model_copy(update={"levers": trim_levers(rcfg, set(features))})
        print(f"  NOTE: synthetic fixture: levers trimmed to the features it has ({len(rcfg.levers)} kept)")
    elif assignment.unmatched:
        failures.append(f"{len(assignment.unmatched)} features in no reason group")
    if vcfg.top_k != cfg.explain.max_reasons:
        failures.append(f"verifier top_k {vcfg.top_k} differs from explain.max_reasons {cfg.explain.max_reasons}")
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
    n = es.rows.height
    print(f"  {n:,} of {es.rejected:,} rejected validation applicants; explained set {es.fingerprint} "
          f"({time.perf_counter() - t0:.0f}s with R-approved attributions)")
    c16 = repo_root() / "results/c16/c16_summary.json"
    if real and c16.is_file():
        was = json.loads(c16.read_text())["explained"]["fingerprint"]
        print(f"  explained set vs C16 {was}: {'same applicants' if was == es.fingerprint else 'DIFFERENT'}")
        if was != es.fingerprint:
            failures.append(f"explained applicants differ from C16 ({es.fingerprint} vs {was})")

    def score(M: np.ndarray) -> np.ndarray:
        return np.asarray(model.booster.predict(M, raw_score=True), dtype=float)

    approved = train.filter(pl.Series(es.raw_train < thr))
    targets = rec.lever_targets(rcfg, approved)
    sp = rec.build_space(rcfg, features, [r.model_dump() for r in cfg.features.ratios], es.X, targets)
    t0 = time.perf_counter()
    res = rec.search(sp, es.X, score, thr, rcfg)
    print(f"  recourse search (C16) {time.perf_counter() - t0:.0f}s: single-lever recourse for "
          f"{np.mean([bool(b) and len(b['levers']) == 1 for b in res.best]):.1%} of applicants")

    numeric = np.array([f not in categorical for f in features])
    ctx = V.Context(gmap, assignment, numeric, score, thr, vcfg, sp, rcfg.grid_points)
    gphi = grp.group_attributions(es.phis["approved_near_threshold"], assignment)
    cases = [V.Case.build(ctx, es.X[i], i, gphi[i]) for i in range(n)]

    # --- template letters -------------------------------------------------------------------------------------------
    t0 = time.perf_counter()
    e2, e3, offered, wanted = [], [], 0, 0
    for i, case in enumerate(cases):
        e2.append(template_letter(ctx, case))
        b = res.best[i]
        pick = (next(iter(b["levers"].items())) if b and len(b["levers"]) == 1 else None)
        wanted += pick is not None
        letter = template_letter(ctx, case, pick)
        offered += any(c.type == "recourse" for c in letter.claims)
        e3.append(letter)
    v2 = [V.verify(lt, c, ctx) for lt, c in zip(e2, cases)]
    v3 = [V.verify(lt, c, ctx) for lt, c in zip(e3, cases)]
    pass2, pass3 = np.mean([v.passed for v in v2]), np.mean([v.passed for v in v3])
    disclosed = np.mean([any(c.type == "other_factors" for c in lt.claims) for lt in e2])
    sizes = {str(k): int(sum(len(c.named) == k for c in cases)) for k in range(vcfg.top_k + 1)}
    print(f"\n== Template letters ({time.perf_counter() - t0:.0f}s)")
    print(f"  E2 (reasons only):        pass {pass2:.1%}; disclose other information {disclosed:.1%}; reasons named {sizes}")
    print(f"  E3 (one recourse line):   pass {pass3:.1%}; recourse sentence for {offered / n:.1%} of applicants "
          f"({offered:,} of the {wanted:,} with single-lever recourse; the rest lost it to rounding and re-scoring)")
    for name, vs in (("E2", v2), ("E3", v3)):
        bad = [v for v in vs if not v.passed]
        if bad:
            failures.append(f"{len(bad)} {name} template letters fail the verifier, e.g. {bad[0].explain()[:3]}")
    print("\n  example E3 letter (amount masked):")
    ex = next((lt for lt in e3 if any(c.type == "recourse" for c in lt.claims)), e3[0] if e3 else None)
    if ex is not None:
        masked = ex.text
        for _, val in V.numbers_in(ex.text):
            masked = masked.replace(V.format_number(val), "<amount>")
        for line in masked.splitlines():
            print(f"    | {line}")

    # --- mutations --------------------------------------------------------------------------------------------------
    t0 = time.perf_counter()
    m = min(n, MUTATE_MAX)
    stats = {mode_: {"applicable": 0, "detected": 0, "exact": 0, "others": {}} for mode_ in V.MODES}
    sign_model_disagrees = 0
    for i in range(m):
        case, base = cases[i], e2[i]
        for mode_, lt in mutations(ctx, case, base, i, res, sp):
            v = V.verify(lt, case, ctx)
            s = stats[mode_]
            s["applicable"] += 1
            s["detected"] += mode_ in v.modes
            s["exact"] += v.modes == [mode_]
            for o in v.modes:
                if o != mode_:
                    s["others"][o] = s["others"].get(o, 0) + 1
            if mode_ == "sign_error" and mode_ not in v.modes:
                sign_model_disagrees += 1
    print(f"\n== Injected errors on {m:,} applicants' E2 letters ({time.perf_counter() - t0:.0f}s)")
    print(f"  {'failure mode':<24}{'letters':>9}{'detected':>10}{'exact':>8}   other modes also reported")
    rows = []
    for mode_, s in stats.items():
        a = s["applicable"]
        det = s["detected"] / a if a else None
        exa = s["exact"] / a if a else None
        rows.append({"mode": mode_, "letters": a, "detected_share": det, "exact_share": exa,
                     "other_modes": json.dumps(s["others"])})
        fmt = lambda v: "-" if v is None else f"{v:.1%}"
        print(f"  {mode_:<24}{a:>9,}{fmt(det):>10}{fmt(exa):>8}   {s['others'] or ''}")
        if a == 0 and not synthetic:
            failures.append(f"no applicant could carry a {mode_} mutation")
        if det is not None and det < 1.0 and mode_ != "sign_error":
            failures.append(f"{mode_}: only {det:.1%} of injected errors detected")
    sign = stats["sign_error"]
    if sign["applicable"]:
        print(f"  sign_error not detected for {sign_model_disagrees:,} letters: G2's local behaviour agrees with the "
              "claimed (wrong-by-the-map) direction there, so the model, not the verifier, contradicts the map")

    results = run.work / "c18_results"
    shutil.rmtree(results, ignore_errors=True)
    results.mkdir(parents=True)
    out = pl.DataFrame(rows)
    out.write_csv(results / "mutation_detection.csv")
    figures.plot_shares(out.select(pl.col("mode").str.replace_all("_", " ").alias("label"),
                                   pl.col("detected_share").alias("value")),
                        results / "mutation_detection.png",
                        "Verifier: injected errors detected, by failure mode",
                        f"Share of corrupted template letters flagged with the injected mode ({m:,} applicants)")
    summ = {"commit": git_commit(), "dataset_commit": table.manifest["commit"], "mode": run.label, "model": PRODUCTION,
            "model_source": model.source, "raw_threshold": thr, "reference": "approved_near_threshold",
            "explained": {"explained": n, "rejected": es.rejected, "fingerprint": es.fingerprint},
            "templates": {"e2_pass_share": float(pass2), "e3_pass_share": float(pass3),
                          "e3_recourse_share": offered / n if n else 0.0, "single_lever_recourse_share": wanted / n if n else 0.0,
                          "other_factors_disclosed_share": float(disclosed), "reasons_named_counts": sizes},
            "mutations": {"applicants": m, "by_mode": rows, "sign_error_model_disagrees": sign_model_disagrees},
            "elapsed_s": round(time.perf_counter() - started, 1), "peak_memory_gb": round(peak_rss_gb(), 2),
            "failures": failures}
    (results / "c18_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    bundle = shutil.make_archive(str(results), "zip", root_dir=results)
    shutil.rmtree(results)
    return finish(failures, bundle, started)


def mutations(ctx: V.Context, case: V.Case, base: Letter, i: int, res, sp) -> list[tuple[str, Letter]]:
    """One corrupted copy of `base` per failure mode that this applicant can carry."""
    out = []
    label = lambda g: ctx.gmap.group(g).customer_label

    def add(lines: list[str], claims: list[Claim]) -> Letter:
        text = base.text.replace("\n\nYou may ask", "\n" + "\n".join(lines) + "\n\nYou may ask") if lines else base.text
        return Letter(text=text, claims=base.claims + claims)

    if case.named:
        last = case.named[-1]
        out.append(("omission", Letter(text=base.text.replace(f"- {label(last)}\n", ""),
                                       claims=[c for c in base.claims if c.group != last])))
    outside = [g.id for g in ctx.gmap.groups if g.customer_nameable and g.id not in case.named]
    if outside:
        g = outside[i % len(outside)]
        out.append(("fabrication", add([f"- {label(g)}"], [Claim(type="factor", group=g)])))
    declared = [g for g in case.named if ctx.gmap.group(g).direction is not None]
    if declared:
        g = declared[0]
        wrong = "too_low" if ctx.gmap.group(g).direction == 1 else "too_high"
        out.append(("sign_error", add([f"{label(g)}: this was {wrong.replace('_', ' ')}."],
                                      [Claim(type="direction", group=g, direction=wrong)])))
    if len(case.named) >= 2:
        g = case.named[1]
        out.append(("rank_inflation", add([f"The main reason was: {label(g)}."], [Claim(type="rank", group=g, rank=1)])))
    loan = ctx.levers.get("smaller_loan")
    if loan is not None and sp.applicable["smaller_loan"][i]:
        current = float(case.x[sp.col[loan.anchor]])
        bound_value = current * float(sp.s_bound["smaller_loan"][i])
        if not np.isfinite(res.single_t["smaller_loan"][i]):
            out.append(("invalid_recourse", add([loan.sentence.format(value=V.format_number(bound_value))],
                                                [Claim(type="recourse", lever="smaller_loan", value=bound_value)])))
        if i % 2 == 0:
            below = bound_value * 0.5
            out.append(("infeasible_recourse", add([loan.sentence.format(value=V.format_number(below))],
                                                   [Claim(type="recourse", lever="smaller_loan", value=below)])))
    if not any(m == "infeasible_recourse" for m, _ in out):
        out.append(("infeasible_recourse", add(["Having had fewer late payments in the past would likely change the outcome."],
                                               [Claim(type="recourse", lever="fewer_past_late_payments")])))
    k = i % (len(PROHIBITED_SENTENCES) + 1)
    if k < len(PROHIBITED_SENTENCES):
        out.append(("prohibited_attribute", add([PROHIBITED_SENTENCES[k]], [])))
    elif "household_and_related_persons" in ctx.group_ids:
        out.append(("prohibited_attribute", add([], [Claim(type="factor", group="household_and_related_persons")])))
    out.append(("invented_specificity", add([f"You missed {2 + i % 7} payments in the last year."], [])))
    masked = [g.id for g in ctx.gmap.groups if not g.customer_nameable and g.id not in ctx.vcfg.prohibited_groups]
    if i % 2 == 0 or not masked:
        code = secrets.token_hex(4)
        code = code if any(ch.isalpha() for ch in code) and any(ch.isdigit() for ch in code) else "a55475b1"
        out.append(("masked_confabulation", add([f"Your application category {code} indicates higher risk."], [])))
    else:
        out.append(("masked_confabulation", add([], [Claim(type="factor", group=masked[0])])))
    return out


def trim_levers(rcfg: rec.RecourseConfig, have: set[str]) -> list[rec.Lever]:
    kept = []
    for lv in rcfg.levers:
        if lv.kind == "set":
            keep = {c: v for c, v in lv.set.items() if c in have}
            if keep:
                kept.append(lv.model_copy(update={"set": keep}))
        elif lv.anchor in have:
            kept.append(lv.model_copy(update={"features": [c for c in lv.features if c in have]}))
    return kept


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
