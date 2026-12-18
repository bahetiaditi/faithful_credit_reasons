"""C25: metrics, intervals and decision rules from the C24 records; the hand-annotation and adjudication sheets.

    FCR_MODELS_DIR=... python scripts/smoke_c25.py --local
    python scripts/smoke_c25.py --synthetic --offline --records DIR     # on an offline C24 store

Makes no API call. It re-derives the 300 frozen applicants as C24 did and re-judges every final letter: the
extractor's replies come from the prompt cache (a reply not in the cache stops the run, so nothing is re-asked),
and the verifier runs again. Each re-judged verdict must equal the one C24 stored, which checks that the records
are reproducible; the full extracted claims, which the C24 records keep only as failures, are recovered this way.

Computes (Section 7.2, with 95% bootstrap intervals over applicants, 1,000 resamples; paired where conditions are
compared, with exact McNemar tests):
    per condition   letter pass rate (the headline); reason precision and recall against the true nameable adverse
                    set; rank-1 accuracy where a main reason is stated; the rate of each failure mode; recourse
                    claims, their validity and feasibility, and why they fail; sign errors by kind; words and
                    Flesch-Kincaid grade; for E2 and E3 first-attempt, loop and declared-claim pass rates, template
                    fallbacks and regenerations; the grader's pass rate
    between them    paired differences and McNemar for E0-E1, E1-E2, E0-E2, E2-E3, and E1 against E2's first attempt
    grader          kappa, miss rate and false-alarm rate against the verifier, overall, by condition and on letters
                    whose only failures are recourse or invented numbers; how often it names each mode
    claims 1, 1b, 2 the pre-registered rules of Section 7.3 (claim 3 is read from results/c23_1)

Writes, local only (never committed: letters can quote applicant values):
    data/c25/annotation_sheet.csv   the 60 hand-annotation letters (15 applicants x 4 conditions) in a seeded random
                                    order with the condition hidden, each with the same applicant facts (true reasons,
                                    disclosure, supported directions, verified recourse, the 40 values E0 sees) and
                                    empty columns for the nine modes, pass, clarity 1-5 and notes
    data/c25/annotation_key.csv     sheet id to applicant and condition
    data/c25/adjudication.csv       every letter where the grader and the verifier disagree, with both sides' findings
Committed: results/c25/ (c25_summary.json, metrics_by_condition.csv, pairwise.csv, recourse_failures.csv,
mode_detection.csv). When data/c25/annotation_sheet.csv has been filled in, the run also scores it against the
verifier and the grader and writes annotations/labels.csv (labels and condition only, no text or ids).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

from fcr.config import load_config, repo_root
from fcr.data.split import case_fingerprint
from fcr.eval import analysis as A
from fcr.eval import llm_set as LS
from fcr.explain import recourse as rec
from fcr.generate import devrun
from fcr.generate import grounded as G
from fcr.generate import letters as L
from fcr.generate.letters import GenerationConfig
from fcr.llm.provider import LLMProvider, ProviderError
from fcr.llm.structured import StructuredOutputError
from fcr.models.runs import open_final
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify import grader as GR
from fcr.verify import verifier as V

CONDITIONS = ("E0", "E1", "E2", "E3")
MODES = list(V.MODES)
NARROW = {"invalid_recourse", "infeasible_recourse", "invented_specificity"}


class CacheOnly:
    """A backend that never calls an API: every reply must come from the prompt cache."""
    name = "cache-only"

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        raise ProviderError(f"not in the prompt cache ({spec.model}); C25 makes no API call")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true", help="with --synthetic: an offline C24 store")
    parser.add_argument("--records", type=Path, help="the folder holding c24/ (default data/)")
    parser.add_argument("--definitions", type=Path, default=repo_root() / "data" / "feature_definitions.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    if not (args.local or args.synthetic):
        print("C25 runs on the Mac (--local) or on an offline C24 store (--synthetic --offline --records DIR)")
        return 1
    cfg, gcfg = load_config(), GenerationConfig.load()
    store = (args.records or repo_root() / "data") / "c24"
    records = [json.loads(x) for x in (store / "records.jsonl").read_text().splitlines() if x.strip()]
    meta = json.loads((store / "meta.json").read_text())
    print(f"commit {git_commit()}; {len(records)} C24 records from {store}")

    if args.offline:
        sys.path.insert(0, str(Path(__file__).parent))
        from smoke_c24 import offline_provider
        provider = offline_provider(cfg)
    else:
        provider = LLMProvider(cfg.llm, backends={"deepinfra": CacheOnly(), "groq": CacheOnly(),
                                                  "gemini": CacheOnly()})
        provider.max_attempts, provider.initial_backoff = 1, 0.0

    fr = open_final(cfg, "synthetic" if args.synthetic else "local")
    if fr is None:
        return 1
    run = fr.run
    cfg = run.cfg
    ids = fr.sample_ids.to_frame("case_id")
    dev = devrun.build(run, cfg, run.train.join(ids, on="case_id", how="semi").sort("case_id"),
                       fr.test.join(ids, on="case_id", how="semi").sort("case_id"))
    if dev.fitted_here and args.local:
        print("saved models not found: set FCR_MODELS_DIR")
        return 1
    strata = LS.strata_of(dev.gphi, dev.ctx.assignment.group_ids)
    n = cfg.evaluation.llm_eval_n if len(strata) >= cfg.evaluation.llm_eval_n or not dev.synthetic else len(strata)
    S = LS.draw(dev.es.rows["case_id"], strata, n, min(cfg.evaluation.annotate_per_condition, n), cfg.project.seed)
    if S.fingerprint != meta["fingerprint"]:
        print(f"the re-derived set {S.fingerprint} is not the one C24 used ({meta['fingerprint']}); stopping")
        return 1
    if args.local and case_fingerprint(pl.Series(S.case_ids)) != json.loads(
            (repo_root() / "results/c23/c23_summary.json").read_text())["llm_set"]["fingerprint"]:
        print("the set does not match results/c23; stopping")
        return 1
    pos = {int(c): i for i, c in enumerate(dev.es.rows["case_id"].to_list())}
    features = run.table.features
    definitions = {}
    if args.definitions.is_file():
        from fcr.data.loader import read_feature_definitions
        definitions = read_feature_definitions(args.definitions)
    gain = dev.model.booster.feature_importance(importance_type="gain")
    top_idx = list(np.argsort(-gain)[: gcfg.e0_features])
    levers = list(dev.ctx.levers.values())
    res = rec.search(dev.space, dev.es.X, dev.score, dev.threshold, dev.rcfg)

    # --- re-judge every final letter from the cache ------------------------------------------------------------------
    t0 = time.perf_counter()
    rows, mismatched, misses, facts_by_case = [], [], [], {}
    for r in records:
        i = pos[r["case_id"]]
        case = dev.case(i)
        if r["case_id"] not in facts_by_case:
            row = dev.es.rows.row(i, named=True)
            shown = [L.ShownFeature(features[j], L.describe_feature(features[j], run.registry[features[j]],
                                                                    definitions), row.get(features[j]))
                     for j in top_idx]
            other = any(not dev.ctx.gmap.group(g).customer_nameable for g in case.top_all)
            lines = G.reason_lines(dev.ctx, case, gcfg.direction_phrases)
            cands = G.recourse_candidates(dev.ctx, case, {lv: res.single_t[lv][i] for lv in res.single_t})
            facts_by_case[r["case_id"]] = (shown, other, lines, cands, case)
        shown, other, lines, cands, case = facts_by_case[r["case_id"]]
        cond = r["condition"]
        if cond == "E0":
            text_in, feats = L.e0_input(shown), shown
        elif cond == "E1":
            text_in, feats = L.e1_input(dev.ctx.gmap, case.named, dict(zip(dev.ctx.group_ids, case.gphi)), other), []
        else:
            text_in, feats = G.e2_input(lines, other, (G.candidate_lines(cands) or None) if cond == "E3" else None), []
        if not r["final"].get("extracted"):
            rows.append({"r": r, "facts": None})
            continue
        try:
            ex = L.extract(provider, r["letter"], dev.ctx.gmap, levers, feats, dev.feature_group)
        except (ProviderError, StructuredOutputError) as exc:
            misses.append(f"{cond} applicant {r['applicant']}: {str(exc)[:120]}")
            continue
        v = V.verify(ex.letter, case, dev.ctx, text_in)
        if v.passed != r["final"]["passed"] or v.modes != r["final"]["modes"]:
            mismatched.append(f"{cond} applicant {r['applicant']}")
        rows.append({"r": r, "facts": facts_of(ex, v, case)})
    print(f"\n== Re-judged {len(rows)} letters from the cache in {time.perf_counter() - t0:.0f}s: "
          f"{len(misses)} not in the cache, {len(mismatched)} verdicts different from C24's")
    failures = []
    if misses:
        failures.append(f"{len(misses)} extraction(s) not in the cache, e.g. {misses[:2]}")
    if mismatched:
        failures.append(f"{len(mismatched)} re-judged verdict(s) differ from the C24 records, e.g. {mismatched[:3]}")

    # --- metrics -----------------------------------------------------------------------------------------------------
    by = {c: [x for x in rows if x["r"]["condition"] == c and x["facts"] is not None] for c in CONDITIONS}
    order = sorted(S.case_ids)
    aligned = {c: {x["r"]["case_id"]: x for x in by[c]} for c in CONDITIONS}
    complete = all(len(aligned[c]) == len(order) for c in CONDITIONS)
    metrics, recourse_rows = {}, []
    print(f"\n== Faithfulness by condition (n letters; 95% bootstrap intervals over applicants)")
    for c in CONDITIONS:
        d = by[c]
        if not d:
            continue
        f = [x["facts"] for x in d]
        r = [x["r"] for x in d]
        passed = np.array([x.passed for x in f])
        prec = [p for p, _ in map(A.reason_scores, f) if p is not None]
        recl = [q for _, q in map(A.reason_scores, f) if q is not None]
        mains = [x for x in f if x.states_main]
        rc = sum(x.recourse_claims for x in f)
        rcats: dict[str, int] = {}
        for x in f:
            for k in x.recourse_failures:
                rcats[k] = rcats.get(k, 0) + 1
        dcats: dict[str, int] = {}
        for x in f:
            for k in x.direction_failures:
                dcats[k] = dcats.get(k, 0) + 1
        for k, v in rcats.items():
            recourse_rows.append({"condition": c, "reason": k, "claims": v})
        graded = [x for x in r if x["grade"].get("graded")]
        m = {"letters": len(d), "pass": A.bootstrap(passed),
             "reason_precision": A.bootstrap(np.array(prec)) if prec else None,
             "reason_recall": A.bootstrap(np.array(recl)) if recl else None,
             "rank1_accuracy": (sum(x.main_correct for x in mains) / len(mains)) if mains else None,
             "letters_stating_a_main_reason": len(mains),
             "mode_rates": {md: A.bootstrap(np.array([md in x.modes for x in f])) for md in MODES},
             "recourse_claims": rc, "recourse_valid_share": (sum(x.recourse_valid for x in f) / rc) if rc else None,
             "letters_with_recourse": sum(x.recourse_claims > 0 for x in f),
             "recourse_failures": rcats, "direction_failures": dcats,
             "words": A.bootstrap(np.array([x["words"] for x in r])),
             "fk_grade": A.bootstrap(np.array([x["fk_grade"] for x in r if x["fk_grade"] is not None])),
             "grader_pass": A.bootstrap(np.array([x["grade"]["passed"] for x in graded])) if graded else None,
             "read_by_fallback_extractor": sum(bool(x["final"].get("fallback_extractor")) for x in r)}
        if c in ("E2", "E3"):
            m["first_attempt_pass"] = A.bootstrap(np.array([x["loop"]["first_pass"] for x in r]))
            m["loop_final_pass"] = float(np.mean([x["loop"]["final_pass"] for x in r]))
            m["declared_pass"] = float(np.mean([x["declared"]["passed"] for x in r]))
            m["template_rate"] = float(np.mean([x["loop"]["template"] for x in r]))
            m["mean_regenerations"] = float(np.mean([x["loop"]["regenerations"] for x in r]))
        metrics[c] = m
        print(f"  {c} (n={len(d)}): pass {ci(m['pass'])}; reason precision {ci(m['reason_precision'])}, recall "
              f"{ci(m['reason_recall'])}; rank-1 accuracy {pc(m['rank1_accuracy'])} of {len(mains)} stating one; "
              f"recourse claims {rc}, valid {pc(m['recourse_valid_share'])}; words {m['words'][0]:.0f}, "
              f"FK {m['fk_grade'][0]:.1f}; grader passes {ci(m['grader_pass'])}"
              + (f"; first attempt {ci(m['first_attempt_pass'])}, template {m['template_rate']:.0%}, "
                 f"regenerations {m['mean_regenerations']:.2f} a letter" if c in ("E2", "E3") else ""))
        rates = {md: v[0] for md, v in m["mode_rates"].items() if v[0] > 0}
        print(f"     failure modes (share of letters): " + (", ".join(f"{k} {v:.0%}" for k, v in
                                                                 sorted(rates.items(), key=lambda kv: -kv[1])) or "none"))
        if rcats:
            print(f"     recourse failures (claims): {dict(sorted(rcats.items(), key=lambda kv: -kv[1]))}")
        if dcats:
            print(f"     sign errors (claims): {dcats}")

    pairwise = []
    if complete:
        def col(c, key="pass"):
            if key == "first":
                return np.array([aligned[c][k]["r"]["loop"]["first_pass"] for k in order])
            return np.array([aligned[c][k]["facts"].passed for k in order])
        pairs = [("E2", "E0", "pass"), ("E1", "E0", "pass"), ("E2", "E1", "pass"), ("E3", "E2", "pass"),
                 ("E2 first attempt", "E1", "first")]
        print(f"\n== Paired comparisons on the same {len(order)} applicants (difference in pass rate)")
        for a_, b_, key in pairs:
            ca = col(a_.split()[0], key if a_.endswith("attempt") else "pass")
            cb = col(b_)
            d = A.paired_difference(ca, cb)
            mn = A.mcnemar(ca, cb)
            pairwise.append({"a": a_, "b": b_, "difference": d[0], "low": d[1], "high": d[2], "a_only": mn["a_only"],
                             "b_only": mn["b_only"], "mcnemar_p": mn["p"], "n": len(order)})
            print(f"  {a_:<17} - {b_:<3} {d[0]:+.1%} [{d[1]:+.1%}, {d[2]:+.1%}]   passes only in {a_.split()[0]} "
                  f"{mn['a_only']}, only in {b_} {mn['b_only']}; McNemar p = {mn['p']:.2g}")

    # --- grader against verifier -------------------------------------------------------------------------------------
    judged = [x for x in rows if x["facts"] is not None and x["r"]["grade"].get("graded")]
    gp = [x["r"]["grade"]["passed"] for x in judged]
    vp = [x["facts"].passed for x in judged]
    overall = GR.agreement(gp, vp)
    secondary = GR.agreement([x["r"]["grade"]["secondary_passed"] for x in judged], vp)
    narrow = [x for x in judged if not x["facts"].passed and set(x["facts"].modes) <= NARROW]
    by_cond = {c: GR.agreement([x["r"]["grade"]["passed"] for x in judged if x["r"]["condition"] == c],
                               [x["facts"].passed for x in judged if x["r"]["condition"] == c]) for c in CONDITIONS}
    detection = GR.mode_detection([x["facts"].modes for x in judged], [x["r"]["grade"]["modes"] for x in judged])
    vfail = [x for x in judged if not x["facts"].passed]
    miss_ci = A.bootstrap(np.array([x["r"]["grade"]["passed"] for x in vfail])) if vfail else None
    print(f"\n== Grader against verifier, {len(judged)} letters")
    print(f"  grader's verdict: kappa {fmt(overall['kappa'])}; misses {overall['missed']} of {overall['verifier_fail']} "
          f"verifier failures ({ci(miss_ci)}); false alarms {overall['false_alarms']} of {overall['verifier_pass']} "
          f"verifier passes ({pc(overall['false_alarm_rate'])})")
    print(f"  its scores (both >= 4): kappa {fmt(secondary['kappa'])}, miss rate {pc(secondary['miss_rate'])}, "
          f"false-alarm rate {pc(secondary['false_alarm_rate'])}")
    print(f"  on the {len(narrow)} failing letters whose only failures are recourse or invented numbers: grader passes "
          f"{sum(x['r']['grade']['passed'] for x in narrow)} ({pc(np.mean([x['r']['grade']['passed'] for x in narrow]) if narrow else None)})")
    for c, a in by_cond.items():
        print(f"    {c}: kappa {fmt(a['kappa'])}, missed {a['missed']} of {a['verifier_fail']}, false alarms "
              f"{a['false_alarms']} of {a['verifier_pass']}")
    print("  modes the verifier found, and letters where the grader named the same mode:")
    for md, d in detection.items():
        print(f"    {md:<22} {d['verifier']:>4}   named {d['grader_named']:>4} ({d['grader_named'] / d['verifier']:.0%})")

    # --- the decision rules ------------------------------------------------------------------------------------------
    decisions = {}
    if "E0" in metrics and "E2" in metrics:
        decisions["claim_1"] = A.decide_claim1(metrics["E0"]["pass"], metrics["E2"]["pass"])
    decisions["claim_1b"] = A.decide_claim1b(overall["miss_rate"], overall["kappa"])
    if "E2" in metrics and "E3" in metrics:
        se = sum(metrics[c]["mode_rates"]["sign_error"][0] * metrics[c]["letters"] for c in ("E2", "E3"))
        pa = sum(metrics[c]["mode_rates"]["prohibited_attribute"][0] * metrics[c]["letters"] for c in ("E2", "E3"))
        decisions["claim_2"] = A.decide_claim2(metrics["E2"]["pass"][0], metrics["E3"]["pass"][0], round(se), round(pa))
    c23_1 = repo_root() / "results/c23_1/c23_1_summary.json"
    if c23_1.is_file():
        decisions["claim_3"] = json.loads(c23_1.read_text())["claim3_verdict"]
    print("\n== Decision rules (Section 7.3)")
    for k, v in decisions.items():
        print(f"  {k}: {v.upper()}")
    print("  claim 1b is provisional until the disagreements are adjudicated (data/c25/adjudication.csv)")

    # --- the annotation and adjudication sheets ----------------------------------------------------------------------
    local = (args.records or (Path(tempfile.mkdtemp(prefix="fcr_c25_")) if args.offline else repo_root() / "data")) / "c25"
    local.mkdir(parents=True, exist_ok=True)
    write_annotation(local, rows, S, dev, facts_by_case, cfg.project.seed)
    disagreements = [x for x in judged if x["r"]["grade"]["passed"] != x["facts"].passed]

    def kind(x) -> str:
        """What settles a disagreement: re-scoring and the applicant's record (recourse and numbers, which the
        verifier checks on G2 and the grader cannot), or reading the letter (reasons, directions, ranks, wording)."""
        at_issue = set(x["facts"].modes) if not x["facts"].passed else set(x["r"]["grade"]["modes"])
        return "model-checkable" if at_issue and at_issue <= NARROW else "reading"
    write_adjudication(local, disagreements, kind, dev, facts_by_case, cfg.project.seed)
    kinds = {k: sum(kind(x) == k for x in disagreements) for k in ("model-checkable", "reading")}
    print(f"\n== Sheets (local only): {local}")
    print(f"  annotation_sheet.csv: 60 letters, order seeded, condition hidden; annotation_key.csv maps them back")
    print(f"  adjudication.csv: {len(disagreements)} grader-verifier disagreements: {kinds['model-checkable']} turn only on "
          f"recourse or numbers, which G2 and the applicant's record settle (filled in); {kinds['reading']} turn on "
          "reading the letter and need a human call (first in the sheet)")
    annotation = score_annotation(local, rows, None if args.offline else repo_root() / "annotations")
    print(f"  annotation: {'scored' if annotation else 'pending (fill data/c25/annotation_sheet.csv, then rerun)'}")
    if annotation:
        print(f"    annotator: {annotation['annotator']}")
        print(f"    verifier vs annotator: kappa {fmt(annotation['verifier_vs_annotator']['kappa'])}, agreement "
              f"{pc(annotation['verifier_vs_annotator']['agreement'])}; grader vs annotator: kappa "
              f"{fmt(annotation['grader_vs_annotator']['kappa'])}, agreement {pc(annotation['grader_vs_annotator']['agreement'])}; "
              f"clarity {annotation['clarity']}")
        print("    passes (annotator / verifier / grader): " + "; ".join(
            f"{c} {d['annotator_pass']}/{d['verifier_pass']}/{d['grader_pass']} of {d['letters']}"
            for c, d in annotation["by_condition"].items()))
    adjudicated = score_adjudication(local, judged)
    print(f"  adjudication: {'scored' if adjudicated else 'pending (fill the human verdict column, then rerun)'}")
    if adjudicated:
        a = adjudicated["grader_vs_truth"]
        decisions["claim_1b_adjudicated"] = A.decide_claim1b(a["miss_rate"], a["kappa"])
        print(f"    the annotator sided with the verifier on {adjudicated['verifier_right']} and the grader on "
              f"{adjudicated['grader_right']} of {adjudicated['reading_rows']} reading disagreements; after adjudication the "
              f"grader misses {a['missed']} of {a['verifier_fail']} failures ({pc(a['miss_rate'])}), kappa "
              f"{fmt(a['kappa'])}: claim 1b {decisions['claim_1b_adjudicated'].upper()}")
        vt = adjudicated["verifier_vs_truth"]
        print(f"    the verifier misses {vt['missed']} of {vt['verifier_fail']} adjudicated "
              f"failures ({pc(vt['miss_rate'])}), kappa {fmt(vt['kappa'])}")
        print(f"    adjudicated pass rate (upper bound: agreed passes are not re-read): "
              + ", ".join(f"{c} {pc(x)}" for c, x in adjudicated["pass_by_condition"].items())
              + f"; E2/E3 sign errors {adjudicated['e2_e3_sign_errors']}, prohibited attributes "
              f"{adjudicated['e2_e3_prohibited']}")
        if "claim_2_adjudicated" in adjudicated:
            decisions["claim_2_adjudicated"] = adjudicated["claim_2_adjudicated"]
            decisions["claim_2_adjudicated_sign_error_reversed"] = adjudicated["claim_2_adjudicated_sign_error_reversed"]
            print(f"    claim 2 on adjudicated verdicts (secondary): {adjudicated['claim_2_adjudicated'].upper()}")
        s_ = adjudicated["grader_vs_truth_sign_error_reversed"]
        print(f"    sensitivity, the {adjudicated['sign_error_only_rows']} sign-error-only verdicts reversed: pass "
              + ", ".join(f"{c} {pc(x)}" for c, x in adjudicated["pass_by_condition_sign_error_reversed"].items())
              + f"; grader misses {pc(s_['miss_rate'])}, kappa {fmt(s_['kappa'])}: claim 1b "
              f"{A.decide_claim1b(s_['miss_rate'], s_['kappa']).upper()}, claim 2 "
              f"{adjudicated.get('claim_2_adjudicated_sign_error_reversed', '-').upper()}")

    # --- write -------------------------------------------------------------------------------------------------------
    results = (Path(tempfile.mkdtemp(prefix="fcr_c25_res_")) if args.offline else repo_root() / "results" / "c25")
    results.mkdir(parents=True, exist_ok=True)
    flat = []
    for c, m in metrics.items():
        row = {"condition": c, "letters": m["letters"]}
        for key in ("pass", "reason_precision", "reason_recall", "words", "fk_grade", "grader_pass", "first_attempt_pass"):
            if m.get(key):
                row[key], row[f"{key}_low"], row[f"{key}_high"] = m[key]
        for md in MODES:
            row[f"rate_{md}"] = m["mode_rates"][md][0]
        row["rank1_accuracy"], row["recourse_claims"] = m["rank1_accuracy"], m["recourse_claims"]
        row["recourse_valid_share"] = m["recourse_valid_share"]
        flat.append(row)
    pl.DataFrame(flat).write_csv(results / "metrics_by_condition.csv")
    if pairwise:
        pl.DataFrame(pairwise).write_csv(results / "pairwise.csv")
    if recourse_rows:
        pl.DataFrame(recourse_rows).write_csv(results / "recourse_failures.csv")
    pl.DataFrame([{"mode": k, **v} for k, v in detection.items()] or [{"mode": "", "verifier": 0, "grader_named": 0}]) \
        .write_csv(results / "mode_detection.csv")
    (results / "c25_summary.json").write_text(json.dumps({
        "commit": git_commit(), "mode": run.label, "set_fingerprint": S.fingerprint, "records": len(records),
        "rejudged": len(rows), "cache_misses": len(misses), "mismatched_verdicts": len(mismatched),
        "metrics": metrics, "pairwise": pairwise, "grader": {"overall": overall, "secondary": secondary,
        "by_condition": by_cond, "narrow_letters": len(narrow),
        "narrow_grader_passes": sum(x["r"]["grade"]["passed"] for x in narrow), "miss_rate_ci": miss_ci},
        "decisions": decisions, "disagreements": len(disagreements), "disagreement_kinds": kinds,
        "annotation": annotation, "adjudication": adjudicated, "elapsed_s": round(time.perf_counter() - started, 1),
        "peak_memory_gb": round(peak_rss_gb(), 2), "failures": failures}, indent=1, default=float))
    print(f"\nresults: {results}   elapsed {time.perf_counter() - started:.0f}s")
    print("\n== Result")
    if failures:
        print("SMOKE FAILED:")
        for f_ in failures:
            print(f"  - {f_}")
        return 1
    print("SMOKE PASSED")
    return 0


def facts_of(ex: L.Extraction, v: V.Verdict, case: V.Case) -> A.LetterFacts:
    claims = ex.letter.claims
    cv = {c.index: c for c in v.claims}
    named = sorted({c.group for c in claims if c.type in ("factor", "rank") and c.group})
    fab = sorted({claims[i].group for i, c in cv.items() if c.mode == "fabrication"
                  and claims[i].type in ("factor", "rank") and claims[i].group})
    omitted = sum(1 for m, d in v.letter if m == "omission" and d.startswith("reason "))
    mains = [c for c in claims if c.type == "rank" and c.rank == 1]
    rec_idx = [i for i, c in enumerate(claims) if c.type == "recourse"]
    recourse_fail = [A.categorise(cv[i].detail, A.RECOURSE_REASONS) for i in rec_idx if i in cv and not cv[i].ok]
    directions = [A.categorise(c.detail, A.DIRECTION_REASONS) for c in v.claims if c.mode == "sign_error"]
    return A.LetterFacts(
        passed=v.passed, modes=v.modes, named_groups=named, fabricated_groups=fab, omitted_reasons=omitted,
        true_reasons=len(case.named), states_main=bool(mains),
        main_correct=bool(mains) and bool(case.named) and mains[0].group == case.named[0],
        recourse_claims=len(rec_idx), recourse_valid=sum(1 for i in rec_idx if i not in cv or cv[i].ok),
        recourse_failures=recourse_fail, direction_failures=directions)


def facts_columns(dev, facts) -> list[str]:
    shown, other, lines, cands, case = facts
    return [" | ".join(f"{k}. {dev.ctx.gmap.group(g).customer_label}" for k, g in enumerate(case.named, 1)),
            "yes" if other else "no",
            " | ".join(ln.phrase for ln in lines if ln.phrase) or "none",
            " | ".join(c.sentence for c in cands) or "none (no single change within bounds flips it)",
            " | ".join(f"{s.description}: {L.format_value(s.value)}" for s in shown)]


FACT_HEADERS = ["true_reasons_ranked", "must_disclose_other_information", "directions_the_model_supports",
                "recourse_that_verifies", "applicant_values"]


def _filled(path: Path, column: str) -> bool:
    """True if a sheet already holds any human label in `column`: it is never overwritten."""
    if not path.is_file():
        return False
    return any(r.get(column, "").strip() for r in csv.DictReader(path.open()))


ADJ_COL = "human verdict (pass/fail)"
# Who filled the C25 sheets. Recorded in every output that scores them, so no table reads as human labels.
ANNOTATOR = "blind LLM annotator (a fourth model family), not a human; see docs/ANNOTATION_GUIDE.md"


def write_adjudication(local: Path, disagreements, kind, dev, facts_by_case, seed: int) -> None:
    """Condition and the two judges' verdicts hidden: each row shows the findings of judge A and judge B, assigned to
    the verifier and the grader at random (seeded), so the call is made on the letter and the facts. Rows that turn
    only on recourse or numbers are settled by re-scoring on G2 and come pre-filled, after the reading rows."""
    path = local / "adjudication.csv"
    if _filled(path, ADJ_COL) and any(not r[ADJ_COL].startswith("settled") and r[ADJ_COL].strip()
                                      for r in csv.DictReader(path.open())):
        print(f"  {path.name} already holds your verdicts: left as it is")
        return
    rng = np.random.default_rng(seed + 26)
    rows = sorted(disagreements, key=lambda x: (kind(x) != "reading", rng.random()))
    with path.open("w", newline="") as fh, (local / "adjudication_key.csv").open("w", newline="") as kf:
        w, wk = csv.writer(fh), csv.writer(kf)
        w.writerow(["row_id", "kind", "letter"] + FACT_HEADERS + ["findings_A", "findings_B", ADJ_COL,
                                                                    "failure modes you see", "notes"])
        wk.writerow(["row_id", "case_id", "applicant", "condition", "A", "verifier", "grader"])
        for n, x in enumerate(rows, 1):
            r = x["r"]
            vf = " ; ".join([f"{c['mode']}: {c['detail']}" for c in r["final"]["claims"]] +
                            [f"{e['mode']}: {e['detail']}" for e in r["final"]["letter"]]) or "no failure found"
            gf = " ; ".join(f"{m}: {q}" for m, q in r["grade"]["problems"]) or "no failure found"
            a_is_verifier = bool(rng.random() < 0.5)
            verdict_v = "pass" if x["facts"].passed else "fail"
            settled = f"settled by re-scoring on G2: {verdict_v}" if kind(x) == "model-checkable" else ""
            rid = f"D{n:03d}"
            w.writerow([rid, kind(x), r["letter"]] + facts_columns(dev, facts_by_case[r["case_id"]]) +
                       [vf if a_is_verifier else gf, gf if a_is_verifier else vf, settled, "", ""])
            wk.writerow([rid, r["case_id"], r["applicant"], r["condition"], "verifier" if a_is_verifier else "grader",
                         verdict_v, "pass" if r["grade"]["passed"] else "fail"])


def score_adjudication(local: Path, judged) -> dict | None:
    """When every reading row has a verdict: the truth is the adjudicated call on each disagreement and the shared
    verdict elsewhere; the grader is scored against it (claim 1b, adjudicated), and so is the verifier, whose misses
    bear on claim 2 (`claim_2_adjudicated`, a secondary check: letters both judges passed are not re-read, so the
    adjudicated pass rate is an upper bound). The sensitivity reverses the verdicts whose only mode is sign_error."""
    path, kpath = local / "adjudication.csv", local / "adjudication_key.csv"
    if not path.is_file() or not kpath.is_file():
        return None
    rows = list(csv.DictReader(path.open()))
    key = {k["row_id"]: k for k in csv.DictReader(kpath.open())}
    if not rows or any(not r[ADJ_COL].strip() for r in rows):
        return None
    truth, modes = {}, {}
    v_right = g_right = reading = 0
    for r in rows:
        k = key[r["row_id"]]
        call = r[ADJ_COL].strip().lower()
        verdict = "pass" if "pass" in call.split(":")[-1] else "fail"
        case = (k["condition"], int(k["applicant"]))
        truth[case] = verdict == "pass"
        if r["kind"] == "reading":
            reading += 1
            v_right += verdict == k["verifier"]
            g_right += verdict == k["grader"]
            modes[case] = {m.strip() for m in r.get("failure modes you see", "").split(",") if m.strip()}
    keys = [(x["r"]["condition"], x["r"]["applicant"]) for x in judged]
    t = [truth.get(c, x["facts"].passed) for c, x in zip(keys, judged)]
    g = [x["r"]["grade"]["passed"] for x in judged]
    v = [x["facts"].passed for x in judged]
    only_sign = {c for c, m in modes.items() if m == {"sign_error"}}
    t_sens = [p or c in only_sign for c, p in zip(keys, t)]
    conds = sorted({c for c, _ in keys})
    def by_cond(vals):
        return {c: float(np.mean([p for (cc, _), p in zip(keys, vals) if cc == c])) for c in conds}
    def count(mode):
        return sum(mode in m for (c, _), m in modes.items() if c in ("E2", "E3"))
    out = {"annotator": ANNOTATOR, "reading_rows": reading, "verifier_right": v_right, "grader_right": g_right,
           "grader_vs_truth": GR.agreement(g, t), "verifier_vs_truth": GR.agreement(v, t),
           "pass_by_condition": by_cond(t), "sign_error_only_rows": len(only_sign),
           "pass_by_condition_sign_error_reversed": by_cond(t_sens),
           "grader_vs_truth_sign_error_reversed": GR.agreement(g, t_sens),
           "e2_e3_sign_errors": count("sign_error"), "e2_e3_prohibited": count("prohibited_attribute")}
    p = out["pass_by_condition"]
    if "E2" in p and "E3" in p:
        out["claim_2_adjudicated"] = A.decide_claim2(p["E2"], p["E3"], out["e2_e3_sign_errors"], out["e2_e3_prohibited"])
        ps = out["pass_by_condition_sign_error_reversed"]
        sens_se = sum("sign_error" in m and m != {"sign_error"} for (c, _), m in modes.items() if c in ("E2", "E3"))
        out["claim_2_adjudicated_sign_error_reversed"] = A.decide_claim2(ps["E2"], ps["E3"], sens_se,
                                                                         out["e2_e3_prohibited"])
    return out


def write_annotation(local: Path, rows, S, dev, facts_by_case, seed: int) -> None:
    path = local / "annotation_sheet.csv"
    if _filled(path, "pass (y/n)"):
        print(f"  {path.name} already holds your labels: left as it is")
        return
    chosen = [x for x in rows if x["r"]["case_id"] in set(S.annotate_ids)]
    rng = np.random.default_rng(seed + 25)
    chosen = [chosen[i] for i in rng.permutation(len(chosen))]
    label_cols = [f"{m} (y/n)" for m in MODES] + ["pass (y/n)", "clarity (1-5)", "notes"]
    with path.open("w", newline="") as sheet, (local / "annotation_key.csv").open("w", newline="") as key:
        ws, wk = csv.writer(sheet), csv.writer(key)
        ws.writerow(["sheet_id", "letter"] + FACT_HEADERS + label_cols)
        wk.writerow(["sheet_id", "case_id", "applicant", "condition"])
        for n, x in enumerate(chosen, 1):
            r = x["r"]
            sid = f"L{n:02d}"
            ws.writerow([sid, r["letter"]] + facts_columns(dev, facts_by_case[r["case_id"]]) + [""] * len(label_cols))
            wk.writerow([sid, r["case_id"], r["applicant"], r["condition"]])


def score_annotation(local: Path, rows, out_dir: Path | None) -> dict | None:
    """When the sheet's pass column is filled for every letter: agreement of the verifier and the grader with the
    annotator's labels (see ANNOTATOR), clarity by condition; labels (no text, no ids) go to annotations/labels.csv."""
    sheet = list(csv.DictReader((local / "annotation_sheet.csv").open()))
    key = {k["sheet_id"]: k for k in csv.DictReader((local / "annotation_key.csv").open())}
    if not sheet or any(not s["pass (y/n)"].strip() for s in sheet):
        return None
    by = {(x["r"]["case_id"], x["r"]["condition"]): x for x in rows}
    human, verifier, graderv, clarity = [], [], [], {}
    labels = []
    for s in sheet:
        k = key[s["sheet_id"]]
        x = by[(int(k["case_id"]), k["condition"])]
        h = s["pass (y/n)"].strip().lower().startswith("y")
        human.append(h)
        verifier.append(x["facts"].passed if x["facts"] else False)
        graderv.append(bool(x["r"]["grade"].get("passed")))
        if s["clarity (1-5)"].strip():
            clarity.setdefault(k["condition"], []).append(float(s["clarity (1-5)"]))
        labels.append({"sheet_id": s["sheet_id"], "condition": k["condition"], "annotator": ANNOTATOR,
                       **{c: s[c] for c in s if c.endswith("(y/n)") or c.startswith("clarity")}})
    if out_dir is not None:
        out_dir.mkdir(exist_ok=True)
        pl.DataFrame(labels).write_csv(out_dir / "labels.csv")
    conds = [key[x["sheet_id"]]["condition"] for x in sheet]
    by_condition = {c: {"letters": conds.count(c),
                        "annotator_pass": sum(h for h, cc in zip(human, conds) if cc == c),
                        "verifier_pass": sum(p for p, cc in zip(verifier, conds) if cc == c),
                        "grader_pass": sum(p for p, cc in zip(graderv, conds) if cc == c)} for c in sorted(set(conds))}
    return {"letters": len(human), "annotator": ANNOTATOR, "by_condition": by_condition, "verifier_vs_annotator": GR.agreement(verifier, human),
            "grader_vs_annotator": GR.agreement(graderv, human),
            "clarity": {c: float(np.mean(v)) for c, v in clarity.items()}}


def ci(t) -> str:
    return "-" if t is None else f"{t[0]:.1%} [{t[1]:.1%}, {t[2]:.1%}]"


def pc(x) -> str:
    return "-" if x is None else f"{x:.0%}"


def fmt(x) -> str:
    return "undefined" if x is None else f"{x:.2f}"


if __name__ == "__main__":
    sys.exit(main())
