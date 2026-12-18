"""C26: the report figures and the four case studies.

    python scripts/smoke_c26.py                                   # figures only, from committed results/
    FCR_MODELS_DIR=... python scripts/smoke_c26.py --local         # figures and case studies, on the Mac
    python scripts/smoke_c26.py --synthetic                        # the G1 case on fixtures (code check only)

Figures (results/c26/figures/, captions in results/c26/FIGURES.md) read only committed aggregates: results/c25 and
results/c23_1. Makes no API call.

Case studies (--local; docs/CASE_STUDIES.md, results/c26/figures/case4_g1_recourse.png, results/c26/c26_summary.json),
each chosen by a fixed rule stated in the document:
    1  a clean pass: an annotated E3 letter that the verifier, the grader and the annotator all pass
    2  a persuasive-but-wrong E0 letter: the annotated E0 letter the grader scored highest
    3  a masked-feature confabulation: an E0 letter the verifier failed for it, preferring one the grader missed
    4  invalid recourse under G1: an LLM-set applicant whose single-lever recourse under G1 is not range-valid,
       with G2 on the same lever beside it (recomputed from the saved models and the sample)
Cases 1 to 3 read data/c24/records.jsonl and the C25 annotation sheet and key (local only). Every number in a quoted
text is replaced by [n] unless it is a verified recourse amount; no case id, sheet id or recorded value is printed.
Read docs/CASE_STUDIES.md before committing it.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

from fcr.config import load_config, repo_root
from fcr.data.dataset import LEVELS
from fcr.eval import cases as CS
from fcr.eval import report_figures as F
from fcr.explain import recourse as rec
from fcr.explain.treeshap import Ensemble
from fcr.generate.devrun import trim_levers
from fcr.models.runs import open_final
from fcr.models.suite import load_suite
from fcr.runinfo import git_commit, peak_rss_gb

OUT = Path("results") / "c26"
FIG = OUT / "figures"

CAPTIONS = {
    "faithfulness.png": (
        "Faithful letters by condition",
        "Share of the 300 letters per condition that pass. Blue: the verifier's verdict on the final letter (the "
        "pre-registered primary measure), with 95% bootstrap intervals over applicants; hollow blue: E2 and E3 before "
        "any regeneration. Orange: the LLM grader's own verdict. Green: the adjudicated verdict, which replaces both "
        "judges' verdicts on the 402 letters where they disagreed with a blind LLM annotator's call; it is an upper "
        "bound, since letters both judges passed were not re-read. The dashed line is claim 2's falsification line. "
        "E2 and E3's 100% is true by construction, since the final check reuses the verifier that drove the regeneration; "
        "the first attempt (83%, 86%) and the adjudicated 89-90% are the independent readings."),
    "failure_modes.png": (
        "Failure modes the verifier found",
        "Share of each condition's 300 letters with each failure mode, on the verifier's verdict. A letter can have "
        "several. Giving the writer the true reasons (E1) removes almost all fabrication and omission but not bad "
        "recourse; grounding plus verification (E2, E3) removes every mode the verifier can see. The adjudication "
        "found failures it cannot see in E2 and E3 (generic advice, 'your credit history is limited'); see the "
        "faithfulness figure."),
    "grader_detection.png": (
        "What the LLM grader names",
        "For each failure mode, the letters where the verifier found it, and the share of those where the grader "
        "(DeepSeek-V3.2, given the applicant's attribution table, the true reasons and the supported directions) named "
        "the same mode. It catches failures visible in the text and its inputs; it almost never catches recourse that "
        "does not apply or numbers that are not in the record, which need the model or the record to check."),
    "judges.png": (
        "Both judges against the adjudicated verdicts",
        "All 1,200 letters, taking the adjudicated verdict on the 402 disagreements and the shared verdict elsewhere. "
        "The grader misses fewer failing letters than claim 1b predicted (13%, under the 25% line, so claim 1b is "
        "inconclusive) but fails 39% of passing letters. The verifier almost never fails a good letter and misses 15% "
        "of failing ones, mostly E2 and E3 letters with generic advice or an unsupported 'limited'. Adjudication by a "
        "blind LLM annotator; human agreement with it was not measured."),
    "cost.png": (
        "The readability cost of faithfulness",
        "Mean words per letter and Flesch-Kincaid grade, with 95% bootstrap intervals. Claim 2 expected a small "
        "readability cost; there is none on these measures: grounded letters are less than half as long and about "
        "two grades easier. The blind annotator's clarity ratings (1-5) on 15 letters per condition were E0 3.5, E1 "
        "4.0, E2 3.9, E3 4.1."),
    "recourse_failures.png": (
        "Why ungrounded recourse advice fails",
        "Recourse claims in E0 and E1 letters that fail the verifier, by reason. 'Lever does not apply' is advice the "
        "applicant cannot act on (clearing arrears they do not have); 'no amount' means no change within the approved "
        "population's bounds would flip the decision. Every recourse claim in E2 (5) and E3 (194) letters re-scores "
        "as approved."),
    "claim3.png": (
        "Claim 3 on test weeks",
        "The pre-registered effects of the monotone constraints (M1, G2 minus G1) and the SHAP reference population "
        "(M2), in percentage points of range validity and reason stability, against claim 3's thresholds. None reaches "
        "5 points, so claim 3 is falsified on test weeks, as on validation. Grey: the effect of grouping features into "
        "reasons (M3), measured beside the rule; on seed stability it is the one choice that matters (+18.7)."),
}


def figures(root: Path) -> list[str]:
    c25 = json.loads((root / "results/c25/c25_summary.json").read_text())
    c23_1 = json.loads((root / "results/c23_1/c23_1_summary.json").read_text())
    det = [{"mode": r["mode"], "verifier": int(r["verifier"]), "grader_named": int(r["grader_named"])}
           for r in csv.DictReader((root / "results/c25/mode_detection.csv").open())]
    rf = [{"condition": r["condition"], "reason": r["reason"], "claims": int(r["claims"])}
          for r in csv.DictReader((root / "results/c25/recourse_failures.csv").open())]
    m, adj, fig = c25["metrics"], c25.get("adjudication"), root / FIG
    F.faithfulness(m, adj, fig / "faithfulness.png")
    F.failure_modes(m, fig / "failure_modes.png")
    F.grader_detection(det, fig / "grader_detection.png")
    if adj:
        F.judges(adj, fig / "judges.png")
    F.cost(m, fig / "cost.png")
    F.recourse_failures(rf, m, fig / "recourse_failures.png")
    F.claim3(c23_1["effects"], c23_1["m3"], fig / "claim3.png")
    made = sorted(p.name for p in fig.glob("*.png") if not p.name.startswith("case"))
    lines = ["# C26 figures", "", "Generated by `scripts/smoke_c26.py` from `results/c25` and `results/c23_1`; "
             f"commit {git_commit()}.", ""]
    for name in CAPTIONS:
        if name in made:
            t, c = CAPTIONS[name]
            lines += [f"## {t}", "", f"![{t}](figures/{name})", "", c, ""]
    (root / OUT / "FIGURES.md").write_text("\n".join(lines))
    return made


def g1_case(mode: str, root: Path, cfg) -> tuple[CS.RecourseCase | None, dict]:
    fr = open_final(cfg, mode)
    if fr is None:
        raise SystemExit(1)
    run = fr.run
    cfg = run.cfg
    ids = fr.sample_ids.to_frame("case_id")
    sample_train = run.train.join(ids, on="case_id", how="semi").sort("case_id")
    sample_test = fr.test.join(ids, on="case_id", how="semi").sort("case_id")
    if mode == "local":
        keep = json.loads((root / "data" / "c23_llm_set.json").read_text())["case_ids"]
        rows = sample_test.filter(pl.col("case_id").is_in(keep)).sort("case_id")
    else:
        rows = sample_test
    features = run.table.features
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    if suite.fitted_here and mode == "local":
        print("The saved models were not found: set FCR_MODELS_DIR to the folder holding g1.txt and g2.txt")
        raise SystemExit(1)
    rcfg = rec.RecourseConfig.load()
    if mode == "synthetic":
        rcfg = rcfg.model_copy(update={"levers": trim_levers(rcfg, set(features))})
    ratios = [r.model_dump() for r in cfg.features.ratios]
    per = {}
    for name in ("G1", "G2"):
        m = suite.models[name]
        X = Ensemble.from_booster(m.booster).encode(rows, m.categorical, m.levels)

        def score(M, b=m.booster):
            return np.asarray(b.predict(M, raw_score=True), dtype=float)
        per[name] = {"m": m, "X": X, "score": score, "thr": m.threshold.raw_threshold}
    rej = np.ones(rows.height, dtype=bool)
    for p in per.values():
        rej &= p["score"](p["X"]) >= p["thr"]
    for name, p in per.items():
        approved = sample_train.filter(pl.Series(p["m"].raw(sample_train) < p["thr"]))
        Xr = p["X"][rej]
        p["Xr"] = Xr
        p["sp"] = rec.build_space(rcfg, features, ratios, Xr, rec.lever_targets(rcfg, approved))
        p["res"] = rec.search(p["sp"], Xr, p["score"], p["thr"], rcfg)
        p["rv"] = rec.range_validity(p["sp"], Xr, p["res"], p["score"], p["thr"], rcfg.grid_points)
    g1 = per["G1"]
    grid = np.linspace(0, 1, rcfg.grid_points)
    bad_share = {}
    for lv in g1["sp"].levers:
        t = g1["res"].single_t[lv.id]
        share = np.zeros(len(t))
        for i in np.flatnonzero(np.isfinite(t)):
            pts = grid[grid > t[i]]
            if pts.size:
                s = np.array([g1["score"](rec.apply(g1["sp"], g1["Xr"][i:i + 1], {lv.id: np.array([g])},
                                                    np.array([i])))[0] for g in pts])
                share[i] = float(np.mean(s >= g1["thr"]))
        bad_share[lv.id] = share
    has_g1 = np.zeros(int(rej.sum()), dtype=bool)
    invalid = np.zeros(int(rej.sum()), dtype=bool)
    for lv_id, v in g1["rv"].items():
        has_g1 |= np.isfinite(v)
        invalid |= v == 0
    stats = {"llm_set": rows.height, "rejected_by_both": int(rej.sum()), "g1_single_lever_recourse": int(has_g1.sum()),
             "g1_range_invalid": int(invalid.sum()),
             "g1_range_invalid_by_lever": {k: int((v == 0).sum()) for k, v in g1["rv"].items()}}
    graded = {lv.id for lv in g1["sp"].levers if lv.kind != "set"}
    pick = CS.choose_g1({k: v for k, v in g1["rv"].items() if k in graded}, g1["res"].single_t, bad_share)
    if pick is None:
        return None, stats
    lv_id, i = pick
    lever = next(lv for lv in g1["sp"].levers if lv.id == lv_id)
    fine = np.linspace(0, 1, 41)
    curves = {}
    for name, p in per.items():
        if lv_id not in {lv.id for lv in p["sp"].levers} or not p["sp"].applicable[lv_id][i]:
            curves[name] = (np.array([]), np.array([]))
            continue
        lvp = next(lv for lv in p["sp"].levers if lv.id == lv_id)
        s = np.array([p["score"](rec.apply(p["sp"], p["Xr"][i:i + 1], {lv_id: np.array([g])}, np.array([i])))[0]
                      for g in fine])
        rel = rec.relative_change(p["sp"], lvp, fine, np.full(fine.size, i))
        curves[name] = (rel, s - p["thr"])
    t1 = g1["res"].single_t[lv_id][i]
    rel_flip = float(rec.relative_change(g1["sp"], lever, np.array([t1]), np.array([i]))[0])
    pts = grid[grid > t1]
    bad = [float(rec.relative_change(g1["sp"], lever, np.array([g]), np.array([i]))[0]) for g in pts
           if g1["score"](rec.apply(g1["sp"], g1["Xr"][i:i + 1], {lv_id: np.array([g])}, np.array([i])))[0] >= g1["thr"]]
    g2 = per["G2"]
    t2 = g2["res"].single_t.get(lv_id, np.full(int(rej.sum()), np.nan))[i]
    rv2 = g2["rv"].get(lv_id, np.full(int(rej.sum()), np.nan))[i]
    case = CS.RecourseCase(lv_id, rel_flip, bad, curves["G1"][0], curves["G1"][1], curves["G2"][0], curves["G2"][1],
                           bool(np.isfinite(t2)), None if not np.isfinite(rv2) else bool(rv2),
                           int(invalid.sum()), int(has_g1.sum()))
    stats["case4"] = {"lever": lv_id, "rel_at_flip_g1": rel_flip, "rel_rejected_again_g1": bad,
                      "g2_flips": case.g2_flips, "g2_range_valid": case.g2_range_valid}
    return case, stats


MODES = ["omission", "fabrication", "sign_error", "rank_inflation", "invalid_recourse", "infeasible_recourse",
         "prohibited_attribute", "invented_specificity", "masked_confabulation"]


def diagnostics(root: Path, records: list[dict], letters: list[CS.Letter]) -> dict:
    """Two audits of the verifier, aggregates only. Which protected terms its lexicon matched, by condition (and how
    many letters were failed only for 'age' used as the verb in 'age off'); and, on the 60 annotated letters, its
    agreement with the annotator mode by mode."""
    terms: dict[tuple[str, str], int] = {}
    age_verb = {c: 0 for c in ("E0", "E1", "E2", "E3")}
    age_verb_sole = {c: 0 for c in ("E0", "E1", "E2", "E3")}
    only_lexicon = {c: 0 for c in ("E0", "E1", "E2", "E3")}
    for r in records:
        hits = sorted({c["detail"] for c in r["final"].get("letter", []) if c["mode"] == "prohibited_attribute"})
        for h in hits:
            terms[(r["condition"], h)] = terms.get((r["condition"], h), 0) + 1
        group_hits = [c for c in r["final"].get("claims", []) if c["mode"] == "prohibited_attribute"]
        if hits and not group_hits and all(h.startswith("age: age") for h in hits) and CS.age_only_as_verb(r["letter"]):
            age_verb[r["condition"]] += 1
            if set(r["final"].get("modes", [])) == {"prohibited_attribute"}:
                age_verb_sole[r["condition"]] += 1
        if hits and not group_hits:
            only_lexicon[r["condition"]] += 1
    rows = [{"condition": c, "term": t, "letters": n} for (c, t), n in sorted(terms.items(), key=lambda kv: (kv[0][0], -kv[1]))]
    pl.DataFrame(rows or [{"condition": "", "term": "", "letters": 0}]).write_csv(root / OUT / "prohibited_terms.csv")
    agree = []
    for m in MODES:
        v = [m in x.record["final"].get("modes", []) for x in letters]
        a = [x.annotator.get(f"{m} (y/n)", "").strip().lower().startswith("y") for x in letters]
        agree.append({"mode": m, "verifier": sum(v), "annotator": sum(a), "both": sum(p and q for p, q in zip(v, a)),
                      "verifier_only": sum(p and not q for p, q in zip(v, a)),
                      "annotator_only": sum(q and not p for p, q in zip(v, a))})
    pl.DataFrame(agree).write_csv(root / OUT / "mode_agreement.csv")
    return {"prohibited_letters_lexicon_only": only_lexicon, "prohibited_age_as_verb_only": age_verb,
            "failed_only_on_age_as_verb": age_verb_sole,
            "top_terms": {c: [(t, n) for (cc, t), n in sorted(terms.items(), key=lambda kv: -kv[1]) if cc == c][:6]
                          for c in ("E0", "E1", "E2", "E3")},
            "mode_agreement_60": agree}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    root = repo_root()
    cfg = load_config()
    failures: list[str] = []
    print(f"commit {git_commit()}")
    if args.synthetic:
        case, stats = g1_case("synthetic", root, cfg)
        print(f"== G1 case on fixtures: {json.dumps(stats, default=float)}")
        if case is not None:
            F.g1_case(case, Path("/tmp/fcr_c26_case4.png"))
        print("SMOKE PASSED")
        return 0

    made = figures(root)
    print(f"== Figures: {len(made)} in {FIG}: {', '.join(made)}; captions in {OUT / 'FIGURES.md'}")
    summary = {"commit": git_commit(), "figures": made}
    if args.local:
        records = [json.loads(x) for x in (root / "data/c24/records.jsonl").read_text().splitlines() if x.strip()]
        sheet = list(csv.DictReader((root / "data/c25/annotation_sheet.csv").open()))
        key = list(csv.DictReader((root / "data/c25/annotation_key.csv").open()))
        if any(not s.get("pass (y/n)", "").strip() for s in sheet):
            failures.append("the annotation sheet is not fully labelled")
        letters = CS.join(sheet, key, records)
        c1, c2, c3 = CS.pick_clean_pass(letters), CS.pick_persuasive_e0(letters), CS.pick_masked(records)
        case4, stats = g1_case("local", root, cfg)
        diag = diagnostics(root, records, letters)
        summary["verifier_audit"] = diag
        parts = [
            "# Case studies", "",
            f"Generated by `scripts/smoke_c26.py --local` at commit {git_commit()} from the C24 letters, the C25 "
            "annotation sheet and the saved models. Each case is chosen by the rule stated under its heading, not by "
            "reading the letters. To keep applicant data out of the repository, every number in a quoted letter, "
            "finding or grader quote is shown as [n] unless it is an amount in the applicant's verified recourse (a "
            "rounded target the model produced); recorded values, case ids and sheet ids are not printed. The "
            "annotator's labels come from a blind LLM annotator, not a person (docs/ANNOTATION_GUIDE.md).", ""]
        same = c1 is not None and c2 is not None and c1.applicant == c2.applicant
        if c1:
            parts.append(CS.render_letter_case(
                "Case 1: a clean pass",
                "Chosen as the annotated E3 letter that the verifier, the grader and the annotator all pass, preferring "
                "one that offers a verified amount, then the grader's highest scores, then the lowest applicant number.",
                c1, "Every statement in it is either a true reason in its own label's words or a direction the model "
                "supports"
                + (", and its one offer is an amount the model re-scores as approved." if CS.amounts(
                    c1.facts["recourse_that_verifies"]) & {m.group(0).replace(",", "") for m in CS.NUMBER.finditer(c1.text)}
                   else ". No single change within the approved population's bounds would get this applicant approved, "
                   "so the letter offers none, as it should; no annotated E3 letter that all three judges pass offers "
                   "an amount." if not CS.amounts(c1.facts["recourse_that_verifies"]) else ".")))
        else:
            failures.append("no annotated E3 letter passes all three judges")
        if c2:
            parts.append(CS.render_letter_case(
                "Case 2: persuasive but wrong",
                "Chosen as the annotated E0 letter the grader scored highest on accuracy plus completeness (every E0 "
                "letter fails), then the most failure modes, then the lowest applicant number."
                + (" It is the same applicant as Case 1." if same else ""),
                c2, "E0 was given the model's 40 most important features (the same 40 for every applicant) with this "
                "applicant's values and descriptions, the way an "
                "ungrounded production pipeline would be. The letter reads as a plausible notice; what the model "
                "actually weighed is in the facts above."
                + (" One finding is the verifier's own error: its protected-term lexicon matched \"age\" in \"age off "
                   "your record\", and the annotator did not mark a protected attribute. Across the 1,200 letters, "
                   f"{sum(diag['prohibited_age_as_verb_only'].values())} were flagged for a protected attribute on that "
                   "match alone (results/c26/prohibited_terms.csv lists every term the lexicon matched)."
                   if CS.age_only_as_verb(c2.text) else "")))
        else:
            failures.append("no annotated E0 letter")
        if c3:
            parts.append(CS.render_masked(c3))
        else:
            failures.append("no E0 letter with masked-field confabulation")
        if case4:
            F.g1_case(case4, root / FIG / "case4_g1_recourse.png")
            parts.append(CS.render_g1(case4, "../results/c26/figures/case4_g1_recourse.png"))
        else:
            failures.append("no range-invalid G1 recourse in the LLM set")
        (root / "docs" / "CASE_STUDIES.md").write_text("\n".join(parts))
        summary["case4"] = stats
        summary["cases_written"] = [bool(c1), bool(c2), bool(c3), bool(case4)]
        print(f"== Case studies: {sum(summary['cases_written'])} of 4 in docs/CASE_STUDIES.md; G1 recourse: "
              f"{stats['g1_range_invalid']} of {stats['g1_single_lever_recourse']} applicants with a single-lever "
              f"recourse under G1 have one that is not range-valid ({stats['g1_range_invalid_by_lever']})")
        if case4:
            c4 = stats["case4"]
            print(f"   case 4: {c4['lever']}, G1 flips at {c4['rel_at_flip_g1']:+.0%}, rejected again at "
                  f"{', '.join(f'{r:+.0%}' for r in c4['rel_rejected_again_g1'])}; G2 flips: {c4['g2_flips']}, "
                  f"range-valid: {c4['g2_range_valid']}")
        print("== Verifier audit")
        print(f"   letters failed for a protected attribute on the term lexicon alone: {diag['prohibited_letters_lexicon_only']}")
        print(f"   ... of which only 'age' as the verb in 'age off/out': {diag['prohibited_age_as_verb_only']}")
        print(f"   ... and failed on nothing else (would pass without it): {diag['failed_only_on_age_as_verb']}")
        for c, tt in diag["top_terms"].items():
            print(f"   {c} top terms: {tt}")
        print("   on the 60 annotated letters, mode by mode (verifier / annotator / both):")
        for a in diag["mode_agreement_60"]:
            print(f"     {a['mode']:<22} {a['verifier']:>3} / {a['annotator']:>3} / {a['both']:>3}")
        print("   read docs/CASE_STUDIES.md before committing it")
    summary.update({"failures": failures, "elapsed_s": round(time.perf_counter() - started, 1),
                    "peak_memory_gb": round(peak_rss_gb(), 2)})
    (root / OUT / "c26_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n== Result")
    if failures:
        print("SMOKE FAILED:")
        for f_ in failures:
            print(f"  - {f_}")
        return 1
    print("SMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
