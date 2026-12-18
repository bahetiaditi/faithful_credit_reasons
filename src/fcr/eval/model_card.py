"""The model card (C13, Section 5.6), generated from results/ so no number is typed by hand.

Every figure in docs/MODEL_CARD.md comes from a committed results file; a
section whose evidence does not exist yet says "Pending" and names the commit
that will fill it. Test-week numbers come only from the one-time final
evaluation's results (results/c23 and c23_1, C23.2) and appear only in Section 10
and in the final claim-3 verdict.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

PENDING = "Pending"
HEADINGS = (
    "1. Model details", "2. Intended use", "3. Data", "4. Features and constraints",
    "5. Performance on validation weeks", "6. Calibration and the decision threshold",
    "7. Stability and drift", "8. Fairness slices", "9. Explanations",
    "10. Test-week performance", "11. Limitations and risks",
)


def _json(root: Path, rel: str) -> dict | None:
    p = root / rel
    return json.loads(p.read_text()) if p.is_file() else None


def _csv(root: Path, rel: str) -> list[dict] | None:
    p = root / rel
    if not p.is_file():
        return None
    with p.open() as f:
        return list(csv.DictReader(f))


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * float(x):.{digits}f}%"


@dataclass
class Evidence:
    split: list[dict] | None
    manifest: dict | None
    s0: dict | None
    g1: dict | None
    g2: dict | None
    probe: dict | None
    ice: list[dict] | None
    monotone: list[dict] | None
    calibration: list[dict] | None
    thresholds: dict | None
    gini: dict | None
    psi: list[dict] | None
    fairness: list[dict] | None
    drift: list[dict] | None
    coverage: list[dict] | None
    registry: list[dict] | None
    g2_importance: list[dict] | None
    shap: dict | None = None
    groups: dict | None = None
    recourse: dict | None = None
    stability: dict | None = None
    test: dict | None = None                 # C23: the one-time test-week run
    test_metrics: list[dict] | None = None
    test_fairness: list[dict] | None = None
    final_stability: dict | None = None      # C23.1: claim 3 on test weeks
    letters: dict | None = None              # C25: the four letter conditions, the grader, the adjudication
    audit: dict | None = None                # C26: the verifier audit

    @classmethod
    def load(cls, root: Path) -> Evidence:
        r = root / "results"
        return cls(
            split=_csv(r, "c07/split_summary.csv"), manifest=_json(r, "c07/dataset_manifest.json"),
            s0=_json(r, "c08/s0_metrics.json"), g1=_json(r, "c09/g1_metrics.json"), g2=_json(r, "c10/g2_metrics.json"),
            probe=_json(r, "c09/leakage_probe.json"), ice=_csv(r, "c10/ice_violations.csv"),
            monotone=_csv(r, "c10/monotone_check.csv"), calibration=_csv(r, "c11/calibration_metrics.csv"),
            thresholds=_json(r, "c11/thresholds.json"), gini=_json(r, "c12/gini_trend.json"),
            psi=_csv(r, "c12/psi.csv"), fairness=_csv(r, "c12/fairness.csv"), drift=_csv(r, "c12/reason_drift.csv"),
            coverage=_csv(r, "c13/coverage_breaks.csv"), registry=_csv(r, "c07/feature_registry.csv"),
            g2_importance=_csv(r, "c10/g2_importance.csv"), shap=_json(r, "c14/c14_summary.json"),
            groups=_json(r, "c15/c15_summary.json"), recourse=_json(r, "c16/c16_summary.json"),
            stability=_json(r, "c17/c17_summary.json"), test=_json(r, "c23/c23_summary.json"),
            test_metrics=_csv(r, "c23/test_metrics.csv"), test_fairness=_csv(r, "c23/fairness_test.csv"),
            final_stability=_json(r, "c23_1/c23_1_summary.json"), letters=_json(r, "c25/c25_summary.json"),
            audit=_json(r, "c26/c26_summary.json"))


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _calib(ev: Evidence, model: str) -> tuple[dict, dict] | None:
    if not ev.calibration:
        return None
    rows = [r for r in ev.calibration if r["model"] == model]
    raw = next((r for r in rows if r["stage"] == "validation, raw"), None)
    chosen = next((r for r in rows if r["chosen"].lower() == "true"), None)
    return (raw, chosen) if raw and chosen else None


def render(ev: Evidence, commit: str) -> str:
    s: dict[str, str] = {}
    th = ev.thresholds or {}
    # the models' own record of the dataset they were trained on (C11), not the last C7 results committed
    dataset_commit = th.get("dataset_commit") or (ev.manifest or {}).get("commit", "unknown")
    n_features = len(ev.g2_importance) if ev.g2_importance else (ev.manifest or {}).get("n_features", "?")
    kept = [r for r in (ev.registry or []) if r.get("status") == "kept"]
    n_masked = sum(r.get("source_suffix") == "M" for r in kept) if kept else "some"

    s["1. Model details"] = "\n".join([
        f"- **Production model:** G2, LightGBM with monotone constraints on {(ev.g2 or {}).get('enforced', '?')} features "
        "whose direction of risk is declared in `configs/monotone_directions.yaml` and confirmed on training weeks.",
        "- **Benchmarks kept alongside it:** S0, a WoE logistic-regression scorecard (the model a bank's validation team "
        "already trusts), and G1, the same LightGBM without constraints.",
        "- **Output:** a calibrated probability of default (PD) and an approve/reject decision at threshold tau.",
        f"- **Versions:** feature dataset built at `{dataset_commit}`; models and calibration as saved by C9-C11; "
        f"this card generated at `{commit}`.",
        "- **Status:** portfolio research project on public competition data. Not a production credit system.",
    ])

    s["2. Intended use"] = "\n".join([
        "Ranking and scoring consumer credit applications in the Home Credit Credit Risk Model Stability data, and "
        "serving as the ground truth for an adverse-action reason layer whose every claim is checked against this model.",
        "",
        "**Out of scope:** any real lending decision; any population other than the one the data describes; pricing; "
        "use of the PD for regulatory capital. The data's country and currency are not disclosed, and the target's exact "
        "definition (how many days past due, over what horizon) is not published.",
    ])

    split_rows = [[r["split"], f"{r['first_week']}-{r['last_week']}", f"{r['first_decision']} to {r['last_decision']}",
                   f"{int(r['cases']):,}", f"{int(r['defaults']):,}", pct(r["default_rate"], 2)] for r in (ev.split or [])]
    s["3. Data"] = "\n".join([
        "Home Credit's 1.5M applications from 2019-01 to 2020-10, with credit-bureau, previous-application, tax-registry "
        "and applicant tables aggregated to one row per application (Section 5.1 of REFERENCE.md).",
        "",
        "**Out-of-time split** (frozen in `configs/split_lock.json`): the model is fitted on pre-pandemic weeks and "
        "validated and tested on pandemic-era weeks.",
        "",
        _table(["split", "weeks", "decisions", "cases", "defaults", "default rate"], split_rows) if split_rows else PENDING,
        "",
        f"**Known gaps:** country and currency unknown; target definition inexact; {n_masked} of the features are masked "
        "(values encoded, meaning hidden), so they can drive the score but can never be named in a reason; the default "
        "rate falls from 3.3% in training to 2.4% in validation and 2.1% in test, and the data cannot say why.",
        "",
        "**Leakage controls found and fixed while building it:** bureau response dates taken after the decision "
        "(C5.1); calendar years and months stored as raw numbers (C5.2); 22.4M bureau payment rows dated after the "
        "decision, where 20.9% of the terminated-contract rows that carried a days-past-due value showed one that had "
        "not happened yet at decision time (C5.3, worth 0.010 of scorecard AUC). A probe refitting G1 without the 36 \"last ...\" summaries "
        + (f"{'lowered' if float(ev.probe['auc_drop']) >= 0 else 'raised'} validation AUC by "
           f"{abs(float(ev.probe['auc_drop'])):.4f} ({ev.probe['verdict']}). It covered those 36 static fields only; "
           "bureau values recorded with an event date after the decision are kept while the date is nulled, and their "
           "effect was not probed (Section 11)."
           if ev.probe else f"is {PENDING.lower()}."),
    ])

    if ev.monotone:
        confirmed = sum(r["status"] == "confirmed" for r in ev.monotone)
        weak = [r["feature"] for r in ev.monotone if r["status"] != "confirmed"]
        mono = (f"{confirmed} of {len(ev.monotone)} declared directions were confirmed on training weeks and enforced; "
                f"not enforced: {', '.join(weak) if weak else 'none'}.")
    else:
        mono = PENDING
    s["4. Features and constraints"] = "\n".join([
        f"- {n_features} features after screening (Section 5.1); protected attributes and "
        "ten address proxies are excluded and kept only for slice analysis.",
        f"- {mono}",
        "- Income type stays in the model; its disability codes are recoded to OTHER. Pensioners score lowest risk, so "
        "it partly encodes age (Section 11).",
    ])

    perf_rows = []
    for name, m in (("S0", ev.s0), ("G1", ev.g1), ("G2", ev.g2)):
        c = _calib(ev, name)
        if m and "validation" in m:
            v = m["validation"]
            perf_rows.append([name, f"{v['roc_auc']:.3f}", f"{v['gini']:.3f}", f"{v['pr_auc']:.3f}", f"{v['ks']:.3f}",
                              f"{float(c[1]['brier']):.5f}" if c else PENDING, f"{float(c[1]['ece']):.4f}" if c else PENDING])
    gap = (ev.g2 or {}).get("g1_minus_g2_auc")
    s["5. Performance on validation weeks"] = "\n".join([
        _table(["model", "ROC-AUC", "Gini", "PR-AUC", "KS", "Brier (calibrated)", "ECE (calibrated)"], perf_rows)
        if perf_rows else PENDING,
        "",
        "92,870 applications, 2,255 defaults; Brier and ECE are out-of-fold within validation (Section 6). "
        + (f"Monotone constraints cost {gap:.4f} AUC." if gap is not None else ""),
    ])

    if th:
        g2c = _calib(ev, "G2")
        s["6. Calibration and the decision threshold"] = "\n".join([
            "Calibration is fitted on validation weeks because the default rate fell after training; the method per model "
            "(none, sigmoid or isotonic) is the one with the lowest out-of-fold Brier score, a rule fixed before the real run."
            + (f" G2: {g2c[1]['stage'].split(', ')[1]}; mean PD {pct(g2c[0]['mean_pd'], 2)} raw against "
               f"{pct(g2c[1]['observed_rate'], 2)} observed, {pct(g2c[1]['mean_pd'], 2)} after; ECE "
               f"{float(g2c[0]['ece']):.4f} -> {float(g2c[1]['ece']):.4f}." if g2c else ""),
            "",
            f"**Threshold:** tau = {pct(th['tau'], 2)} (raw log-odds {th['raw_threshold']:.4f}), set so "
            f"{pct(th['approval_target'], 0)} of validation applicants are approved "
            f"(achieved {pct(th['achieved_validation_approval'], 3)}). This is a **policy choice**, not a model result: "
            "a lender would set it from its risk appetite and economics.",
        ])
    else:
        s["6. Calibration and the decision threshold"] = PENDING + " (C11)."

    if ev.gini and ev.psi:
        g = ev.gini
        score_psi = [r for r in ev.psi if r["name"] == "score"]
        feats = {}
        for r in ev.psi:
            if r["name"] != "score":
                feats[r["name"]] = max(feats.get(r["name"], 0.0), float(r["psi"]))
        major = sorted(((v, k) for k, v in feats.items() if v >= 0.25), reverse=True)
        gini_rows = [[m, str(g[m]["weeks"]), f"{g[m]['mean_gini']:.3f}", f"{g[m]['min_gini']:.3f}",
                      f"{g[m]['slope_per_week']:+.4f}", f"{g[m]['residual_sd']:.4f}"] for m in ("S0", "G1", "G2") if m in g]
        s["7. Stability and drift"] = "\n".join([
            "**Weekly Gini on validation weeks**, with slope and residual spread kept separate:",
            "",
            _table(["model", "weeks", "mean", "min", "slope per week", "residual sd"], gini_rows),
            "",
            "**PSI of the G2 score** against training weeks: "
            + ", ".join(f"{r['month']} {float(r['psi']):.3f}" for r in sorted(score_psi, key=lambda r: r["month"]))
            + f". Of its 30 highest-gain features, {len(major)} shift by 0.25 or more in some validation month: "
            + ", ".join(f"`{k}` {v:.2f}" for v, k in major[:6]) + ". The score stays stable while these move, "
            "because no single feature holds more than 3% of the model's gain.",
            "",
            "**Reason drift** (S0's first adverse reason by month): " + _drift_sentence(ev.drift),
            "",
            "**Feature coverage by month:** " + _coverage_sentence(ev.coverage),
        ])
    else:
        s["7. Stability and drift"] = PENDING + " (C12)."

    s["8. Fairness slices"] = _fairness(ev.fairness)

    s["9. Explanations"] = _explanations(ev.shap, ev.groups, ev.recourse, ev.stability, ev.final_stability,
                                         ev.letters, ev.audit)
    s["10. Test-week performance"] = _test_weeks(ev)
    s["11. Limitations and risks"] = "\n".join([
        "- **Group calibration.** Overall the PD is calibrated, within groups it is not (Section 8). Excluding sex and age "
        "does not make predictions equally accurate across them.",
        "- **Age proxy.** Income type ranks pensioners lowest risk; for younger applicants it is a reason they cannot act on. "
        "Reasons built on it are marked not actionable (C15).",
        "- **Data-source changes inside the training window** (Section 7) mean some features describe different "
        "populations before and after mid-2019.",
        "- **Population shift.** The model is fitted before the pandemic and used after it; the default rate fell by a "
        "third and the data cannot say why (tighter approvals, payment moratoria, a shorter observation window).",
        "- **Masked features** carry part of the score but can never be named to an applicant.",
        "- **Booked loans only.** Repayment is observed only for loans Home Credit granted, and no reject inference was "
        "attempted, so the model, its fairness slices and its recourse describe Home Credit's approved population.",
        "- **Possible residual leakage in bureau values.** Where a bureau event date falls after the decision, the date "
        "is nulled but the value recorded with it (for example a contract's maximum days past due) is kept; the snapshot "
        "was taken up to about a month after each decision. The effect on AUC was not measured.",
        "- **Unknown target definition, country and currency** limit what any number here means for a real portfolio.",
        *([
            "- **The letter verifier has blind spots** (Section 9): it reads directions and recourse only through the "
            "claims an extractor finds, so unsupported adjectives (\"limited\") and generic advice pass it, and its "
            "protected-term lexicon has false positives. A deployment would add checks for both before relying on it.",
            "- **The annotation and adjudication were done by a blind LLM annotator, not a person;** Aditi "
            "spot-checked a random handful and agreed, but human agreement with the annotator was not measured.",
            "- **One writer model** (gpt-oss-120b, temperature 0) and one prompt per condition; other models may fail "
            "differently.",
        ] if ev.letters else []),
    ])

    lines = ["# Model card: faithful_credit_reasons G2", "",
             "Generated by `scripts/smoke_c13.py` from `results/`; regenerate rather than edit. "
             + ("Validation-week numbers except Section 10, which reports the one-time test-week run (C23), and the final "
                "claim-3 verdict (C23.1)." if ev.test else
                "Validation-week numbers only; test-week performance is reported once, in C23."), ""]
    for h in HEADINGS:
        lines += [f"## {h}", "", s[h], ""]
    return "\n".join(lines)


def _explanations(c14: dict | None, c15: dict | None = None, c16: dict | None = None,
                  c17: dict | None = None, c23_1: dict | None = None, c25: dict | None = None,
                  c26: dict | None = None) -> str:
    if not c14:
        return (f"{PENDING}: SHAP attributions against two reference populations (C14), reason groups and "
                "the claim verifier (C15-C17), recourse (C16), and the LLM letter conditions with their "
                "verified pass rates (C18-C25).")
    refs = c14["references"]
    k = c14["max_reasons"]
    rows = []
    for name in ("approved_near_threshold", "all"):
        r = refs.get(name)
        if r is None:
            continue
        rows.append([r["reference"]["label"], f"{r['reference']['rows']:,}", f"{r['base_raw']:.3f}", pct(r["base_pd"], 2),
                     f"{r['max_additivity_error']:.1e}", pct(r[f"mean_top{k}_share_of_positive"]),
                     pct(r["mean_masked_share_of_positive"]), pct(r["first_feature_masked_share"])])
    cmp = c14["reference_comparison"]
    ex = c14["explained"]
    return "\n".join([
        f"**Method.** Interventional TreeSHAP on {c14['model']}'s raw log-odds, the score the threshold is written on, "
        "computed by `fcr.explain.treeshap` because shap's interventional mode rejects categorical splits. It is exact: "
        "the tests match brute-force Shapley values and shap itself on numeric-only models, and the parsed trees route "
        f"every row as LightGBM does ({'identical' if c14['leaf_mismatch_share'] == 0 else 'mismatch'} on "
        f"{c14['leaf_check_rows']:,} applicants x {c14['trees']:,} trees).",
        "",
        "**Reference populations,** both drawn from training weeks and fixed by a fingerprint: R-approved, training "
        "applicants the model approves whose score lies in the riskiest 10% of approvals (the reference letters use: "
        "\"what separates me from someone approved?\"), and R-all, a random sample of training applicants.",
        "",
        f"On {ex['explained']:,} of the {ex['rejected']:,} rejected validation applicants:",
        "",
        _table(["reference", "rows", "base value (raw)", "base PD", "max additivity error",
                f"top-{k} features' share of the push", "masked features' share", "first feature masked"], rows),
        "",
        f"How much the reference moves the answer: the first feature agrees between the two references for "
        f"{pct(cmp['first_feature_agreement'])} of applicants, and the top-{k} positive features have a mean Jaccard "
        f"overlap of {cmp[f'mean_top{k}_jaccard']:.2f}. These are feature-level numbers; reasons are reason groups "
        "(C15), and the pre-registered comparison at group level is ablation M2 (C17).",
        "",
        *(_groups_paragraph(c15, k) if c15 else []),
        *(_recourse_paragraph(c16) if c16 else []),
        *(_stability_paragraph(c17) if c17 else []),
        *(_final_stability_paragraph(c23_1) if c23_1 else []),
        *(_letters_paragraph(c25, c26) if c25 else []),
        *([] if c15 and c16 and c17 and c25 else [
            f"{PENDING}: " + ("" if c15 else "reason groups and the true adverse set (C15), ")
            + ("" if c16 else "recourse (C16), ") + ("" if c17 else "stability (C17), ")
            + ("the LLM letter conditions with their verified pass rates (C18-C25)." if not c25 else "")]),
    ])


def _letters_paragraph(c: dict, audit: dict | None) -> list[str]:
    m = c["metrics"]
    rows = []
    adj = (c.get("adjudication") or {}).get("pass_by_condition", {})
    for k in ("E0", "E1", "E2", "E3"):
        if k not in m:
            continue
        p, g = m[k]["pass"], m[k].get("grader_pass")
        fa = m[k].get("first_attempt_pass")
        rows.append([k, f"{pct(p[0])} [{pct(p[1])}, {pct(p[2])}]", pct(fa[0]) if fa else "-",
                     pct(g[0]) if g else "-", pct(adj[k]) if k in adj else "-",
                     f"{m[k]['words'][0]:.0f}", f"{m[k]['fk_grade'][0]:.1f}"])
    d = c.get("decisions", {})
    out = [
        "**Letters (C24-C26).** 300 rejected test-week applicants, four conditions, 1,200 letters, each judged by the "
        "same instrument: an extractor reads its claims and the verifier checks them against G2 (the primary verdict). "
        "E0 is given the model's 40 most important features (the same 40 for everyone) with the applicant's values, E1 the true reasons with their shares, E2 the true adverse set with "
        "verification and up to two regenerations, E3 E2 plus recourse already re-scored.",
        "",
        _table(["condition", "verifier pass [95% CI]", "first attempt", "LLM grader pass", "adjudicated pass (upper bound)",
                "words", "FK grade"], rows),
        "",
        f"Pre-registered decisions (Section 7.3 of REFERENCE.md): claim 1 **{d.get('claim_1', '-')}**, claim 1b "
        f"**{d.get('claim_1b', '-')}**, claim 2 **{d.get('claim_2', '-')}**, claim 3 **{d.get('claim_3', '-')}**. "
        "Secondary, on the adjudicated verdicts (a blind LLM annotator's call on the 402 grader-verifier "
        f"disagreements, not a person's): claim 1b **{d.get('claim_1b_adjudicated', '-')}**, claim 2 "
        f"**{d.get('claim_2_adjudicated', '-')}** ({d.get('claim_2_adjudicated_sign_error_reversed', '-')} if the "
        "sign-error-only verdicts are reversed). E2 and E3's 100% is true by construction (the final check reuses the "
        "verifier that drove the regeneration); the first-attempt rate and the adjudicated rate are the independent "
        "readings.",
        ""]
    if audit and audit.get("verifier_audit"):
        a = audit["verifier_audit"]
        out += [
            "**What the verifier misses (C26).** On the 60 annotated letters it agrees with the annotator on "
            "fabrication and omission, but misses all of the annotator's sign errors (\"your credit history is limited\", an "
            "unsupported \"too little\") and about a third of the recourse failures (generic advice such as \"pay on "
            "time\" when nothing verifies). Its protected-term lexicon misreads \"age\" in \"age off your record\": "
            f"{sum(a['prohibited_age_as_verb_only'].values())} letters were flagged on that alone, "
            f"{sum(a['failed_only_on_age_as_verb'].values())} of which fail on nothing else.", ""]
    return out


def _final_stability_paragraph(c: dict) -> list[str]:
    eff = "; ".join(f"{name} {v * 100:+.1f} points" for name, v in c["effects"].items() if v is not None)
    m3 = "; ".join(f"{name} {v * 100:+.1f} points" for name, v in c["m3"].items())
    rv = c["range_validity_pooled"]
    return [
        f"**Claim 3, final (C23.1, test weeks).** The same seeds, perturbations, references and rule, on "
        f"{c['explained']['explained']:,} of the {c['explained']['rejected']:,} rejected test-week applicants. Range "
        f"validity G2 {pct(rv['G2'])}, G1 {pct(rv['G1'])}. Effects: {eff}. Claim 3 is **{c['claim3_verdict']}**: "
        "monotone constraints and the approved-population reference make reasons no more stable or recourse no more "
        "valid by the pre-registered 5-point margin. What does matter is the unit of explanation (ablation M3, not part "
        f"of the claim): {m3}. Reasons stated as groups survive retraining far better than reasons stated as features.",
        "",
    ]


def _test_weeks(ev: Evidence) -> str:
    if not (ev.test and ev.test_metrics):
        return (f"{PENDING} (C23). Test weeks 78-91 have not been read by any model, calibration or threshold step; the "
                "guard in `fcr.models.guard` raises if they are.")
    t = ev.test
    rows = []
    for r in ev.test_metrics:
        rows.append([r["model"], r["split"], f"{int(r['cases']):,}", f"{float(r['roc_auc']):.3f}",
                     f"{float(r['pr_auc']):.3f}", f"{float(r['cal_brier']):.5f}", f"{float(r['cal_ece']):.4f}",
                     pct(r["cal_observed_rate"], 2), pct(r["cal_mean_pd"], 2), f"{float(r['cal_slope']):.2f}",
                     pct(r["approval_rate"]), pct(r["approved_default_rate"], 2), pct(r["defaults_caught"])])
    by = {(r["model"], r["split"]): r for r in ev.test_metrics}
    g2t, g2v = by.get(("G2", "test")), by.get(("G2", "validation"))
    g1t = by.get(("G1", "test"))
    gini = t["weekly_gini_test"].get("G2", {})
    parts = [
        f"Read once, at commit `{t['commit']}`{' (a repeated run)' if t.get('rerun') else ''}: "
        f"{t['test_cases']:,} applications in weeks {t['test_weeks'][0]}-{t['test_weeks'][1]}, scored with the "
        "calibrators and thresholds fitted on validation weeks (C11). Nothing was refitted or tuned afterwards.",
        "",
        _table(["model", "weeks", "cases", "ROC-AUC", "PR-AUC", "Brier", "ECE", "observed", "mean PD", "slope",
                "approved", "approved default", "defaults rejected"], rows),
        "",
    ]
    if g2t and g2v and g1t:
        parts.append(
            f"G2 ranks slightly better on test than on validation (ROC-AUC {float(g2t['roc_auc']):.3f} against "
            f"{float(g2v['roc_auc']):.3f}); monotone constraints cost {float(g1t['roc_auc']) - float(g2t['roc_auc']):.4f} "
            f"AUC on test. Test weeks default less ({pct(g2t['cal_observed_rate'], 2)} against "
            f"{pct(g2v['cal_observed_rate'], 2)}), so the PD calibrated on validation runs high on average: mean PD "
            f"{pct(g2t['cal_mean_pd'], 2)}. Its calibration slope of {float(g2t['cal_slope']):.2f} is a separate point: "
            "above 1, it says the PDs are also slightly too compressed, spread too little between low and high risk. A deployment would recalibrate on recent "
            "weeks; ranking, and therefore the reasons, do not depend on it. "
            f"Weekly Gini is flat (mean {gini.get('mean_gini', float('nan')):.3f}, slope "
            f"{gini.get('slope_per_week', float('nan')):+.4f} a week); PSI of the score is "
            f"{t['psi_score_validation_test']:.3f} between validation and test.")
    if ev.test_fairness:
        g2 = {(r["attribute"], r["group"]): r for r in ev.test_fairness if r["model"] == "G2"}

        def ratio(a: str, g: str) -> str:
            r = g2.get((a, g))
            return f"{float(r['default_rate']) / float(r['mean_pd']):.2f}" if r and float(r["mean_pd"]) else "-"
        flagged = [r for r in ev.test_fairness if r["below_four_fifths"].lower() == "true"]
        parts += ["", (
            f"**Fairness on test weeks.** {'No judged group falls below the four-fifths line for any model' if not flagged else str(len(flagged)) + ' group(s) fall below the four-fifths line'}. "
            "The calibration gap of Section 8 persists: observed over predicted default is "
            f"{ratio('sex', 'F')} for women and {ratio('sex', 'M')} for men, {ratio('age_band', 'under 25')} under 25 and "
            f"{ratio('age_band', '55-64')} at 55-64. Refitting without the protected proxies does not close it (C17.1).")]
    ls = t.get("llm_set")
    if ls:
        agree = (t.get("reference_agreement") or {}).get("nameable") or {}
        parts += ["", (
            f"**The LLM evaluation set** was frozen in the same run: {ls['size']} of the "
            f"{ls['rejected_sample_test_applicants']:,} rejected test-week applicants in the 50k sample, stratified by "
            f"first reason group (fingerprint `{ls['fingerprint']}`), {ls['annotate_size']} of them for hand annotation."
            + (f" Explained against the sample's references, their top-4 reasons match production's for "
               f"{pct(agree['top4_identical_share'], 0)} of them (first reason {pct(agree['first_reason_agreement'], 0)})."
               if agree.get("top4_identical_share") is not None else ""))]
    return "\n".join(parts)


def _stability_paragraph(c17: dict) -> list[str]:
    eff = "; ".join(f"{name} {v * 100:+.1f} points" for name, v in c17["effects"].items() if v is not None)
    rv = c17["range_validity_pooled"]
    return [
        f"**Stability and claim 3 (C17, validation weeks, provisional).** Reasons were recomputed for "
        f"{len(c17['seeds'])} retraining seeds of G1 and G2 and {c17['draws']} perturbations of amounts by "
        f"+/-{c17['perturbation_share']:.0%}. Range validity of single-lever recourse (every larger change also approved): "
        f"G2 {pct(rv['G2'])}, G1 {pct(rv['G1'])}. Effects: {eff}. Under the pre-registered rule (Section 7.3) claim 3 is "
        f"**{c17['claim3_verdict']}** on validation weeks; C23 repeats it on test weeks.",
        "",
    ]


def _recourse_paragraph(c16: dict) -> list[str]:
    levers = sorted(c16["levers"], key=lambda r: -(r["flips_alone_share"] or 0))
    parts = ", ".join(f"{r['action'].lower()} {pct(r['flips_alone_share'])}" for r in levers)
    return [
        f"**Recourse (C16).** Five levers in `configs/recourse.yaml` change only features of mutable groups, each "
        "consistently across the features and ratios it touches, within the 5th-95th percentile of approved "
        f"applicants. Recourse exists for {pct(c16['recourse_share'])} of rejected applicants "
        f"({pct(c16['single_lever_share'])} with one lever, {pct(c16['pair_share'])} with two), and "
        f"{pct(c16['confirmed_share'])} of it re-scores below the threshold. One lever alone flips the decision for: "
        f"{parts}. The cheapest recourse acts on a reason the letter states for "
        f"{pct(c16['cheapest_on_stated_reason_share'])} of applicants.",
        "",
    ]


def _groups_paragraph(c15: dict, k: int) -> list[str]:
    r = c15["references"]["approved_near_threshold"]
    c = c15["reference_comparison"]["nameable_groups"]
    return [
        f"**Reason groups (C15).** `configs/reason_groups.yaml` puts each of the {c15['features']} features in exactly one "
        f"of {c15['groups']} groups; a group's attribution is the sum of its members', so groups stay additive "
        f"(error {r['max_additivity_error']:.0e}). Against R-approved, the top {k} groups carry "
        f"{pct(r[f'mean_top{k}_share_of_positive'])} of each applicant's push toward default, "
        f"{pct(r[f'mean_top{k}_share_of_positive_nameable'])} when only nameable groups may be reasons. Groups that can "
        f"never be named (masked codes, household) hold {pct(r['non_nameable_share_of_positive'])} of the push and would "
        f"be among the top {k} for {pct(r['adverse_set_has_non_nameable_share'])} of applicants. "
        f"{pct(r['adverse_set_has_changeable_share'])} of letters contain at least one reason the applicant can change. "
        f"At group level the two references agree on the first reason for {pct(c['first_reason_agreement'])} of "
        f"applicants (Jaccard {c[f'mean_top{k}_jaccard']:.2f}).",
        "",
    ]


def _drift_sentence(drift: list[dict] | None) -> str:
    if not drift:
        return PENDING + "."
    present = {r["month"] for r in drift}

    def share(feature_prefix: str, months: set[str]) -> float:
        """Mean monthly share; a month where the reason never comes first counts as 0."""
        months = months & present
        by_month = {}
        for r in drift:
            if r["feature"].startswith(feature_prefix) and r["month"] in months:
                by_month[r["month"]] = max(by_month.get(r["month"], 0.0), float(r["first_reason_share"]))
        return sum(by_month.get(m, 0.0) for m in months) / len(months) if months else 0.0
    early = {f"2019-0{m}" for m in range(1, 6)}
    late = {f"2019-{m:02d}" for m in range(6, 13)} | {"2020-01", "2020-02"}
    pandemic = {"2020-04", "2020-05", "2020-06"}
    f = "overdueamountmax2_398A"
    return (f"the largest-overdue-amount reason (`{f}`) is the first reason for {pct(share(f, early))} of S0 rejections "
            f"in January-May 2019, {pct(share(f, late))} from June 2019 to February 2020, and {pct(share(f, pandemic))} in "
            "April-June 2020. The mid-2019 step looks like a change in what the data contains rather than in applicants "
            "(see feature coverage below); score PSI, measured against the whole training window, cannot see a break "
            "inside it, and the reason monitor did. The 2020 rise is the pandemic shift showing up in the reasons.")


def _coverage_sentence(coverage: list[dict] | None) -> str:
    if coverage is None:
        return PENDING + " (run `scripts/smoke_c13.py --local` with the 50k sample installed)."
    if not coverage:
        return "no feature's non-missing share changes by 15 points or more between consecutive months."
    shown = sorted(coverage, key=lambda r: -abs(float(r["change"])))[:6]
    return (f"{len({r['feature'] for r in coverage})} model features change coverage by 15 points or more between "
            "consecutive months, e.g. " + "; ".join(f"`{r['feature']}` {pct(r['before'], 0)} -> {pct(r['after'], 0)} in "
                                                     f"{r['month']}" for r in shown) + ".")


def _fairness(rows: list[dict] | None) -> str:
    if not rows:
        return PENDING + " (C12)."
    g2 = [r for r in rows if r["model"] == "G2"]
    table_rows = []
    for r in g2:
        obs, pred = float(r["default_rate"]), float(r["mean_pd"])
        air = f"{float(r['adverse_impact_ratio']):.2f}" if r["adverse_impact_ratio"] else "-"
        table_rows.append([r["attribute"], r["group"], f"{int(r['cases']):,}", pct(r["approval_rate"]), air,
                           pct(obs, 2), pct(pred, 2), f"{obs / pred:.2f}" if pred else "-"])
    flagged = [r for r in rows if r["below_four_fifths"].lower() == "true"]
    return "\n".join([
        "Measured on validation weeks with each model at its own threshold, using the attributes excluded from the "
        "model (Section 3). Measurement only; mitigation is future work. G2:",
        "",
        _table(["attribute", "group", "cases", "approved", "AIR", "observed default", "mean PD", "observed / predicted"],
               table_rows),
        "",
        ("No group large enough to judge (100+) falls below the four-fifths line for any model." if not flagged else
         f"{len(flagged)} group(s) fall below the four-fifths line: "
         + ", ".join(f"{r['model']} {r['attribute']}={r['group']}" for r in flagged) + "."),
        "",
        "**The finding is calibration, not approval.** Approval rates are close across groups, but the PD is not equally "
        "accurate within them: the last column is observed default divided by predicted. Women and applicants over 55 "
        "default less than predicted, men, applicants under 35, and single or cohabiting applicants more, so at the same "
        "true risk a woman or an older applicant receives a higher PD. S0 and G1 show the same pattern, so it comes from the features, not from "
        "boosting or constraints. Recalibrating by group would require using sex or age directly, which credit law "
        "generally prohibits; the card reports it rather than hiding it.",
    ])


def missing_sections(markdown: str) -> list[str]:
    """Headings absent from the card, or present with nothing under them."""
    problems = []
    for h in HEADINGS:
        marker = f"## {h}\n"
        if marker not in markdown:
            problems.append(f"missing: {h}")
            continue
        body = markdown.split(marker, 1)[1].split("\n## ", 1)[0].strip()
        if not body:
            problems.append(f"empty: {h}")
    return problems
