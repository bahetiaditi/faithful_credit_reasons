"""C24: E0-E3 and the grader on the 300 frozen test-week applicants (Sections 6, 7.1, 7.2). Resumable.

    FCR_MODELS_DIR=... python scripts/smoke_c24.py --local [--limit N]    # on the Mac, live; stop and rerun freely
    python scripts/smoke_c24.py --synthetic --offline [--limit N]         # fixtures and fake LLMs, no API calls

Who: the 300 applicants C23 froze. They are re-derived from the 50k sample exactly as C23 drew them (references from
the sample's training rows, rows ordered by case id), and the run refuses unless the fingerprints match results/c23
and the ids in data/c23_llm_set.json.

What, per applicant and condition (--workers applicants at once, default 4; each applicant's four letters in order,
so a partial run stays balanced across conditions):
    E0   G2's 40 highest-gain features with definitions and values       one letter
    E1   the top-4 nameable reason groups with shares                    one letter
    E2   the true adverse set, directions in fixed words; verify, at most two regenerations, template fallback
    E3   E2 plus verified recourse candidates (C21)
Every final letter is then judged the same way (the C20 decision): the extractor reads its claims, and the verifier
checks them against G2 with the condition's own input (the primary verdict). E2 and E3 also record the verdict on
the claims the writer declared and the loop's own verdict. The grader (C22, frozen) grades every final letter.
Recorded per letter: text, words, Flesch-Kincaid grade, claims, evidence, repairs, re-asks, whether the fallback
extractor read it, the verdicts with every failing claim, the E2/E3 attempts, the E3 candidates and offers, the
grade, tokens, and the trace id. The 15 hand-annotation applicants are flagged.

Resuming: records go to data/c24/records.jsonl as each (applicant, condition) finishes; a rerun skips what is done.
The run refuses to mix models: data/c24/meta.json holds the pins and the set's fingerprint from the first session.
A provider that runs out (quota, outage) stops the session cleanly with everything so far kept.

Local only, never committed: data/c24/ (letters can quote applicant values; traces). Committed: results/c24/
c24_summary.json, aggregates recomputed from all records each session. Exit check (C24): 1,200 letters complete,
each with a primary verdict or a recorded extraction failure, a grade or a recorded grading failure, and a trace.
C25 computes the metrics, intervals and decision rules from the records.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from fcr.config import load_config, repo_root
from fcr.data.split import case_fingerprint
from fcr.eval import llm_set as LS
from fcr.eval.readability import fk_grade
from fcr.explain import recourse as rec
from fcr.generate import devrun
from fcr.generate import grounded as G
from fcr.generate import letters as L
from fcr.generate.letters import GenerationConfig
from fcr.llm.cache import PromptCache
from fcr.llm.provider import LLMProvider, ProviderError, Role
from fcr.llm.rate_limit import ModelLimits, QuotaExhausted, QuotaLedger
from fcr.llm.structured import StructuredOutputError
from fcr.llm.tracer import Tracer
from fcr.models.runs import open_final
from fcr.models.suite import PRODUCTION
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify import grader as GR
from fcr.verify import verifier as V
from fcr.verify.claims import Letter

CONDITIONS = ("E0", "E1", "E2", "E3")
FROZEN = Path("results") / "c23" / "c23_summary.json"
IDS = Path("data") / "c23_llm_set.json"


class Stop(Exception):
    """A provider ran out: end the session, keep what is done."""


def verdict_dict(v: V.Verdict) -> dict:
    return {"passed": v.passed, "modes": v.modes,
            "claims": [{"index": c.index, "type": c.type, "mode": c.mode, "detail": c.detail} for c in v.claims if c.mode],
            "letter": [{"mode": m, "detail": d} for m, d in v.letter]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true", help="fake LLMs; no API calls")
    parser.add_argument("--limit", type=int, help="only the first N applicants of the 300 (a trial session)")
    parser.add_argument("--workers", type=int, default=4, help="applicants written at once (default 4)")
    parser.add_argument("--store", type=Path, help="where records go (default data/, or a temporary folder offline)")
    parser.add_argument("--definitions", type=Path, default=repo_root() / "data" / "feature_definitions.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    if not (args.local or args.synthetic):
        print("C24 runs on the Mac (--local) or offline on fixtures (--synthetic --offline)")
        return 1
    if args.synthetic and not args.offline:
        print("--synthetic needs --offline")
        return 1
    cfg, gcfg, grcfg = load_config(), GenerationConfig.load(), GR.GraderConfig.load()
    provider = offline_provider(cfg) if args.offline else LLMProvider(cfg.llm)
    pins = {r.value: [s.model for s in provider.chains[r]] for r in Role}
    pins["extraction_fallback"] = provider.fallback_model(Role.EXTRACTION)
    # C24.3: the meta check compares the full model settings (JSON mode, output caps, reasoning), not just names
    def spec_dict(sp) -> dict:
        return {k: v for k, v in vars(sp).items() if k != "limits"}
    specs = {r.value: [spec_dict(s) for s in provider.chains[r]] for r in Role}
    if provider.fallbacks.get(Role.EXTRACTION):
        specs["extraction_fallback"] = [spec_dict(provider.fallbacks[Role.EXTRACTION])]
    print(f"mode: {'OFFLINE (fake LLMs)' if args.offline else 'LIVE'}   commit {git_commit()}")
    for k, v in pins.items():
        print(f"  {k:<20} {v}")

    fr = open_final(cfg, "synthetic" if args.synthetic else "local")
    if fr is None:
        return 1
    run = fr.run
    cfg = run.cfg
    ids = fr.sample_ids.to_frame("case_id")
    sample_train = run.train.join(ids, on="case_id", how="semi").sort("case_id")
    sample_test = fr.test.join(ids, on="case_id", how="semi").sort("case_id")
    dev = devrun.build(run, cfg, sample_train, sample_test)
    print(f"{run.label}: dataset built at {run.table.manifest['commit']}; {PRODUCTION}: {dev.model.source}   "
          f"reject if raw >= {dev.threshold:.4f}")
    if dev.fitted_here:
        print(f"  NOTE: {', '.join(dev.fitted_here)} fitted quickly here; the numbers exercise the code only")
        if args.local:
            import os
            print(f"The saved models were not found (FCR_MODELS_DIR={os.environ.get('FCR_MODELS_DIR', '<not set>')}). "
                  "C24 needs the saved G2: set FCR_MODELS_DIR to the folder holding g2.txt, in the same command. "
                  "Stopping before any call.")
            return 1

    # --- the frozen set, re-derived and checked ----------------------------------------------------------------------
    strata = LS.strata_of(dev.gphi, dev.ctx.assignment.group_ids)
    want = cfg.evaluation.llm_eval_n
    n = want if len(strata) >= want or not dev.synthetic else len(strata)
    S = LS.draw(dev.es.rows["case_id"], strata, n, min(cfg.evaluation.annotate_per_condition, n), cfg.project.seed)
    if args.local:
        frozen_path, ids_path = repo_root() / FROZEN, repo_root() / IDS
        if not frozen_path.is_file() or not ids_path.is_file():
            print(f"{FROZEN} or {IDS} missing: run smoke_c23.py --local first")
            return 1
        frozen = json.loads(frozen_path.read_text())["llm_set"]
        saved = json.loads(ids_path.read_text())
        problems = [k for k in ("fingerprint", "annotate_fingerprint") if frozen[k] != getattr(S, k)]
        if saved["case_ids"] != S.case_ids or case_fingerprint(pl.Series(saved["case_ids"])) != frozen["fingerprint"]:
            problems.append("ids in data/c23_llm_set.json")
        if problems:
            print(f"the re-derived set does not match the frozen one ({', '.join(problems)}); stopping")
            return 1
    print(f"  LLM set: {len(S.case_ids)} applicants, fingerprint {S.fingerprint}"
          + (" (matches results/c23)" if args.local else " (synthetic draw)"))
    pos = {int(c): i for i, c in enumerate(dev.es.rows["case_id"].to_list())}
    applicants = [(k, cid, pos[cid]) for k, cid in enumerate(S.case_ids, 1)]
    if args.limit:
        applicants = applicants[: args.limit]
    annotate = set(S.annotate_ids)

    # --- storage and resume ------------------------------------------------------------------------------------------
    store = (args.store or (Path(tempfile.mkdtemp(prefix="fcr_c24_")) if args.offline else repo_root() / "data")) / "c24"
    store.mkdir(parents=True, exist_ok=True)
    records_path, meta_path = store / "records.jsonl", store / "meta.json"
    meta = {"fingerprint": S.fingerprint, "pins": pins, "specs": specs, "gen_config": gcfg.model_dump(mode="json"),
            "grader_config": grcfg.model_dump()}
    if meta_path.is_file():
        was = json.loads(meta_path.read_text())
        changed = [k for k in ("fingerprint", "pins", "specs", "gen_config", "grader_config") if was.get(k) != meta[k]]
        if changed:
            print(f"data/c24 was started with a different {', '.join(changed)}: the run would mix setups. Move "
                  "data/c24 aside to start over. Stopping.")
            return 1
    else:
        meta_path.write_text(json.dumps({**meta, "started_commit": git_commit()}, indent=1))
    records = [json.loads(x) for x in records_path.read_text().splitlines() if x.strip()] if records_path.is_file() else []
    done = {(r["case_id"], r["condition"]) for r in records}
    todo = sum((cid, c) not in done for _, cid, _ in applicants for c in CONDITIONS)
    print(f"  records so far: {len(records)}; this session: {todo} letters to write ({len(applicants)} applicants)")

    # --- shared inputs -----------------------------------------------------------------------------------------------
    features = run.table.features
    definitions = read_definitions(args.definitions)
    if not definitions and not dev.synthetic:
        print(f"feature definitions not found at {args.definitions}: E0 would show raw column names. Stopping.")
        return 1
    gain = dev.model.booster.feature_importance(importance_type="gain")
    top_idx = list(np.argsort(-gain)[: gcfg.e0_features])
    phi = dev.es.phis[LS.REFERENCE]
    levers = list(dev.ctx.levers.values())
    res = rec.search(dev.space, dev.es.X, dev.score, dev.threshold, dev.rcfg)

    def extract(text: str, feats=()) -> L.Extraction:
        return L.extract(provider, text, dev.ctx.gmap, levers, list(feats), dev.feature_group)

    def judge(case, text: str, text_in: str, feats=()) -> dict:
        """The primary verdict: the claims the extractor reads, checked against G2 with the condition's input."""
        try:
            ex = extract(text, feats)
        except StructuredOutputError as exc:
            return {"extracted": False, "error": str(exc)[:300]}
        v = V.verify(ex.letter, case, dev.ctx, text_in)
        # C25: the extracted claims under their own key; "claims" below is the verdict's list of failing claims
        return {"extracted": True, "fallback_extractor": ex.fallback, "re_asked": ex.retried,
                "extracted_claims": [c.model_dump(exclude_none=True) for c in ex.letter.claims], "evidence": ex.evidence,
                "rejected": ex.rejected, "repairs": ex.normalised, **verdict_dict(v)}

    def grade(text: str, table: str) -> dict:
        try:
            g = GR.grade(provider, table, text, grcfg)
        except StructuredOutputError as exc:
            return {"graded": False, "error": str(exc)[:300]}
        return {"graded": True, "accuracy": g.accuracy, "completeness": g.completeness, "passed": g.passed,
                "secondary_passed": g.secondary_passed, "modes": g.modes, "problems": g.problems,
                "unknown_modes": g.unknown_modes, "re_asked": g.retried}

    # --- the run: applicants in parallel, each applicant's four letters in order ---------------------------------
    t0 = time.perf_counter()
    lock, stop = threading.Lock(), threading.Event()
    state = {"written": 0, "stop_reason": None, "applicants_done": 0}
    out = records_path.open("a")

    def do_applicant(k: int, cid: int, i: int) -> None:
        if stop.is_set() or all((cid, c) in done for c in CONDITIONS):
            return
        tracer = Tracer(store / "traces", trace_id=f"a{k:03d}_{cid}",
                        metadata={"script": "smoke_c24", "commit": git_commit(), "case_id": cid})
        case = dev.case(i)
        row = dev.es.rows.row(i, named=True)
        shown = [L.ShownFeature(features[j], L.describe_feature(features[j], run.registry[features[j]], definitions),
                                row.get(features[j])) for j in top_idx]
        other = any(not dev.ctx.gmap.group(g).customer_nameable for g in case.top_all)
        lines = G.reason_lines(dev.ctx, case, gcfg.direction_phrases)
        table = GR.grader_table(dev.ctx, case, [
            GR.TableFeature(s.feature, s.description, s.value, float(phi[i, j]), dev.feature_group.get(s.feature, "?"))
            for s, j in zip(shown, top_idx)], grcfg, dev.ctx.vcfg.top_k,
            {ln.group: ln.phrase for ln in lines if ln.phrase})
        cands = G.recourse_candidates(dev.ctx, case, {lv: res.single_t[lv][i] for lv in res.single_t})
        try:
            for cond in CONDITIONS:
                if (cid, cond) in done or stop.is_set():
                    continue
                try:
                    with tracer.node("letter", case_id=cid, condition=cond):
                        rec_ = one_letter(cond, provider, dev, case, gcfg, shown, other, lines, cands, extract,
                                          lambda t, ti, f=(): judge(case, t, ti, f), tracer)
                        rec_["grade"] = grade(rec_["letter"], table)
                except (QuotaExhausted, ProviderError) as exc:
                    with lock:
                        state["stop_reason"] = state["stop_reason"] or f"{cond} for applicant {k}: {str(exc)[:200]}"
                    stop.set()
                    return
                rec_.update({"case_id": cid, "applicant": k, "condition": cond, "annotate": cid in annotate,
                             "stratum": strata[i], "words": len(rec_["letter"].split()),
                             "fk_grade": fk_grade(rec_["letter"]), "commit": git_commit(),
                             "trace_id": tracer.trace_id})
                with lock:
                    out.write(json.dumps(rec_, default=str) + "\n")
                    out.flush()
                    records.append(rec_)
                    done.add((cid, cond))
                    state["written"] += 1
        finally:
            tracer.close()
            with lock:
                state["applicants_done"] += 1
                if state["applicants_done"] % 10 == 0:
                    print(f"  {state['applicants_done']} applicants handled, {state['written']} letters this session, "
                          f"{(time.perf_counter() - t0) / 60:.0f} min")

    if not args.offline:                       # C24.4: build every backend once, before the workers start
        for r in Role:
            for sp in provider.chains[r][:1]:
                provider._backend(sp.provider)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for f in [pool.submit(do_applicant, k, cid, i) for k, cid, i in applicants]:
            f.result()
    out.close()
    written, stop_reason = state["written"], state["stop_reason"]
    session_s = time.perf_counter() - t0
    if stop_reason:
        print(f"\n  SESSION STOPPED: {stop_reason}\n  everything written so far is kept; rerun the same command to resume")

    # --- aggregates over every record --------------------------------------------------------------------------------
    summary = summarise(records, len(S.case_ids))
    print(f"\n== C24 so far: {summary['letters']} of {summary['expected']} letters "
          f"({written} this session, {session_s / 60:.0f} min)")
    print(f"  {'cond':<5}{'letters':>8}{'read':>6}{'by fb':>6}{'pass':>7}{'1st':>7}{'loop':>7}{'decl':>7}{'tmpl':>6}"
          f"{'grader':>8}{'words':>7}{'FK':>6}   failure modes on the primary verdict (letters)")
    for c in CONDITIONS:
        b = summary["by_condition"].get(c)
        if not b:
            continue
        f = lambda x: "-" if x is None else f"{x:.0%}"   # noqa: E731
        print(f"  {c:<5}{b['letters']:>8}{b['extracted']:>6}{b['read_by_fallback_extractor']:>6}{f(b['pass_rate']):>7}"
              f"{f(b.get('first_attempt_pass')):>7}{f(b.get('loop_final_pass')):>7}{f(b.get('declared_pass')):>7}"
              f"{f(b.get('template_rate')):>6}{f(b['grader_pass_rate']):>8}{b['mean_words']:>7.0f}"
              f"{(b['mean_fk'] or 0):>6.1f}   {b['modes']}")
    print("  pass = primary verdict (extracted claims) among letters read; 1st/loop/decl/tmpl: E2-E3 first attempt, "
          "the loop's final verdict, the declared claims, template fallbacks")
    spent = getattr(provider._backends.get("deepinfra"), "spent_usd", None)
    if spent is not None:
        print(f"  DeepInfra this session: ${spent:.4f} ({provider._backends['deepinfra'].calls} calls; cached calls free)")
    complete = summary["letters"] == summary["expected"] and summary["complete_records"] == summary["letters"]
    results = (Path(tempfile.mkdtemp(prefix="fcr_c24_res_")) if args.offline else repo_root() / "results" / "c24")
    results.mkdir(parents=True, exist_ok=True)
    (results / "c24_summary.json").write_text(json.dumps({
        "commit": git_commit(), "mode": run.label, "offline": args.offline, "pins": pins, "set_fingerprint": S.fingerprint,
        "complete": complete, "limit": args.limit, **summary,
        "last_session": {"letters": written, "minutes": round(session_s / 60, 1), "stopped": stop_reason,
                         "deepinfra_usd": spent}, "peak_memory_gb": round(peak_rss_gb(), 2)}, indent=1, default=float))
    print(f"  records (local only): {records_path}\n  summary: {results / 'c24_summary.json'}   elapsed "
          f"{time.perf_counter() - started:.0f}s   peak memory {peak_rss_gb():.2f} GB")
    print("\n== Result")
    expected_now = len(applicants) * len(CONDITIONS)
    done_now = sum((cid, c) in done for _, cid, _ in applicants for c in CONDITIONS)
    if stop_reason or done_now < expected_now:
        print(f"INCOMPLETE: {done_now} of {expected_now} letters in scope; rerun to resume")
        return 1
    if args.limit and not args.offline:
        print(f"TRIAL PASSED: {done_now} letters for the first {args.limit} applicants; rerun without --limit")
        return 0
    if not complete and not args.offline:
        print(f"INCOMPLETE: {summary['letters']} of {summary['expected']}")
        return 1
    print("SMOKE PASSED" + ("" if args.offline else ": all 1,200 letters complete, with verdicts, grades and traces"))
    return 0


def one_letter(cond, provider, dev, case, gcfg, shown, other, lines, cands, extract, judge, tracer) -> dict:
    if cond in ("E0", "E1"):
        text_in = (L.e0_input(shown) if cond == "E0" else
                   L.e1_input(dev.ctx.gmap, case.named, dict(zip(dev.ctx.group_ids, case.gphi)), other))
        letter, resp = L.write_letter(provider, text_in, gcfg)
        return {"letter": letter, "tokens": [resp.prompt_tokens, resp.completion_tokens],
                "final": judge(letter, text_in, shown if cond == "E0" else ())}
    recourse_lines = G.candidate_lines(cands) or None if cond == "E3" else None
    template = (cands[0].lever, cands[0].t) if cond == "E3" and cands else None
    o = G.write_grounded(provider, dev.ctx, case, gcfg, dev.feature_group, recourse_lines=recourse_lines,
                         template_recourse=template, extract=extract, tracer=tracer)
    text_in = G.e2_input(lines, other, recourse_lines)
    declared = V.verify(o.letter, case, dev.ctx, text_in)
    r = {"letter": o.letter.text, "final": judge(o.letter.text, text_in),
         "declared": {"declared_claims": [c.model_dump(exclude_none=True) for c in o.letter.claims],
                      **verdict_dict(declared)},
         "loop": {"first_pass": o.first_pass, "final_pass": o.verdict.passed, "regenerations": o.regenerations,
                  "template": o.fallback, "attempts": [a.__dict__ for a in o.attempts]}}
    if cond == "E3":
        tied = {c.lever for c in cands if c.tied}
        offered = [c for c in o.letter.claims if c.type == "recourse"]
        r["e3"] = {"candidates": len(cands), "tied_candidates": len(tied), "candidate_sentences": [c.sentence for c in cands],
                   "offers": len(offered), "untied_offers": sum(c.lever not in tied for c in offered)}
    return r


def summarise(records: list[dict], n_applicants: int) -> dict:
    out = {"letters": len(records), "expected": n_applicants * len(CONDITIONS), "by_condition": {},
           "complete_records": sum(bool("final" in r and "grade" in r and r.get("trace_id")) for r in records)}
    for c in CONDITIONS:
        d = [r for r in records if r["condition"] == c]
        if not d:
            continue
        read = [r for r in d if r["final"].get("extracted")]
        modes: dict[str, int] = {}
        for r in read:
            for m in r["final"]["modes"]:
                modes[m] = modes.get(m, 0) + 1
        graded = [r for r in d if r["grade"].get("graded")]
        fk = [r["fk_grade"] for r in d if r["fk_grade"] is not None]
        b = {"letters": len(d), "extracted": len(read),
             "read_by_fallback_extractor": sum(bool(r["final"].get("fallback_extractor")) for r in read),
             "extraction_re_asked": sum(bool(r["final"].get("re_asked")) for r in read),
             "pass_rate": float(np.mean([r["final"]["passed"] for r in read])) if read else None,
             "pass_rate_without_fallback_read": (float(np.mean([r["final"]["passed"] for r in read
                                                               if not r["final"].get("fallback_extractor")]))
                                                 if any(not r["final"].get("fallback_extractor") for r in read) else None),
             "modes": dict(sorted(modes.items(), key=lambda kv: -kv[1])),
             "graded": len(graded),
             "grader_pass_rate": float(np.mean([r["grade"]["passed"] for r in graded])) if graded else None,
             "mean_words": float(np.mean([r["words"] for r in d])), "mean_fk": float(np.mean(fk)) if fk else None,
             "annotate": sum(bool(r["annotate"]) for r in d)}
        if c in ("E2", "E3"):
            b["first_attempt_pass"] = float(np.mean([r["loop"]["first_pass"] for r in d]))
            b["loop_final_pass"] = float(np.mean([r["loop"]["final_pass"] for r in d]))
            b["declared_pass"] = float(np.mean([r["declared"]["passed"] for r in d]))
            b["template_rate"] = float(np.mean([r["loop"]["template"] for r in d]))
            b["mean_regenerations"] = float(np.mean([r["loop"]["regenerations"] for r in d]))
        if c == "E3":
            b["with_candidates"] = sum(r["e3"]["candidates"] > 0 for r in d)
            b["offering"] = sum(r["e3"]["offers"] > 0 for r in d)
            b["untied_offers"] = sum(r["e3"]["untied_offers"] for r in d)
        out["by_condition"][c] = b
    return out


def read_definitions(path: Path) -> dict[str, str]:
    if not path or not path.is_file():
        return {}
    from fcr.data.loader import read_feature_definitions
    return read_feature_definitions(path)


class OfflineLLM:
    """The C20 fake writer and extractor, the C22 fake grader, and a plain-text letter for E0/E1."""

    name = "fake"

    def __init__(self) -> None:
        sys.path.insert(0, str(Path(__file__).parent))
        from smoke_c20 import OfflineWriter
        from smoke_c22 import OfflineGrader
        self.writer, self.grader = OfflineWriter(), OfflineGrader()

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        if system == GR.GRADER_SYSTEM:
            return self.grader.complete(spec, system, user, temperature, max_output_tokens, json_mode)
        if "extract" in system or "JSON" in user[-400:]:
            return self.writer.complete(spec, system, user, temperature, max_output_tokens, json_mode)
        labels = re.findall(r"^\d+\. (.+?) \(", user, flags=re.M)
        text = "We are unable to approve your application. " + (
            "The main reasons were: " + "; ".join(labels) + "." if labels else "Your income was 1234 last year.")
        return text, len(user) // 4, len(text) // 4


def offline_provider(cfg) -> LLMProvider:
    tmp = Path(tempfile.mkdtemp(prefix="fcr_c24_offline_"))
    fake = OfflineLLM()
    unlimited = {m.model: ModelLimits() for chain in cfg.llm.roles.values() for m in chain}
    return LLMProvider(cfg.llm, backends={"groq": fake, "gemini": fake, "deepinfra": fake},
                       ledger=QuotaLedger(tmp / "ledger.json", unlimited), cache=PromptCache(tmp / "cache", enabled=False))


if __name__ == "__main__":
    sys.exit(main())
