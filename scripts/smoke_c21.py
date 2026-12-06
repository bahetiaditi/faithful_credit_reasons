"""C21: condition E3, E2 plus recourse candidates already re-scored by the model.

    FCR_MODELS_DIR=... python scripts/smoke_c21.py --local
    python scripts/smoke_c21.py --synthetic --offline        # no API calls

For each dev applicant (the same 10 as C19 and C20), the C16 search finds every single-lever change that flips the
decision within the approved population's bounds; each becomes a candidate sentence whose amount is rounded for a
letter and re-scored at that exact point (fcr.generate.template.recourse_claim). The writer sees the E2 input plus
these candidates, each labelled as acting on a stated reason or not, and may offer one or more, amounts exactly as
given. The loop is C20's: verified on the declared claims and on the claims the extractor reads in the text, at most
two regenerations, then the template letter with the first candidate.

Exit check (REFERENCE.md, C21): every recourse sentence in the final letters re-scores valid. Checked directly: each
recourse claim, declared or read from the text, is re-scored with the verifier's own recourse check.
Also reported: applicants with at least one candidate, candidates tied to a stated reason, letters that offer
recourse and how many of those offers are untied, first-attempt and final pass, regenerations, fallbacks.

Writes data/c21_dev_letters.jsonl (local, never committed) and results/c21/c21_summary.json (a live run only).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from fcr.config import load_config, repo_root
from fcr.explain import recourse as rec
from fcr.generate import devrun
from fcr.generate import grounded as G
from fcr.generate import letters as L
from fcr.generate.letters import GenerationConfig
from fcr.llm.provider import LLMProvider, Role
from fcr.llm.rate_limit import QuotaExhausted
from fcr.llm.structured import StructuredOutputError
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify import verifier as V


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true", help="fake LLM backend; no API calls")
    args = parser.parse_args()
    started = time.perf_counter()
    if not (args.local or args.synthetic):
        print("C21 runs on the Mac (--local) or offline on fixtures (--synthetic --offline)")
        return 1
    cfg, gcfg = load_config(), GenerationConfig.load()
    failures: list[str] = []
    if args.offline:
        sys.path.insert(0, str(Path(__file__).parent))
        from smoke_c20 import offline_provider
        provider = offline_provider(cfg)
    else:
        provider = LLMProvider(cfg.llm)
    print(f"mode: {'OFFLINE (fake LLM)' if args.offline else 'LIVE'}   commit {git_commit()}   "
          f"writer {[s.model for s in provider.chains[Role.GENERATION]]}")
    run = open_run(cfg, mode_from_args(args))
    if run is None:
        return 1
    dev = devrun.build(run, cfg)
    print(f"{run.label}: dataset built at {run.table.manifest['commit']}; {PRODUCTION}: {dev.model.source}   "
          f"reject if raw >= {dev.threshold:.4f}")
    if dev.fitted_here:
        print(f"  NOTE: {', '.join(dev.fitted_here)} fitted quickly here; verifier pass rates exercise the code only")
    pick = devrun.dev_pick(dev.es.rows.height, gcfg)
    levers = list(dev.ctx.levers.values())

    def extract(text: str) -> L.Extraction:
        return L.extract(provider, text, dev.ctx.gmap, levers, [], dev.feature_group)

    t0 = time.perf_counter()
    res = rec.search(dev.space, dev.es.X, dev.score, dev.threshold, dev.rcfg)
    print(f"  recourse search (C16) on {dev.es.rows.height:,} rejected applicants in {time.perf_counter() - t0:.0f}s")

    t0 = time.perf_counter()
    rows, out, not_written, unread = [], [], [], []
    final_by_fallback = 0
    checked = valid = 0
    for k, i in enumerate(pick, 1):
        case = dev.case(i)
        cands = G.recourse_candidates(dev.ctx, case, {lv: res.single_t[lv][i] for lv in res.single_t})
        template_pick = (cands[0].lever, cands[0].t) if cands else None
        try:
            o = G.write_grounded(provider, dev.ctx, case, gcfg, dev.feature_group,
                                 recourse_lines=G.candidate_lines(cands) or None, template_recourse=template_pick,
                                 extract=extract)
        except QuotaExhausted as exc:
            not_written.append(f"#{k}: {str(exc)[-100:]}")
            continue
        offered = [c for c in o.letter.claims if c.type == "recourse"]
        read = []
        if not o.fallback:
            try:
                final = extract(o.letter.text)
                final_by_fallback += final.fallback
                read = [c for c in final.letter.claims if c.type == "recourse"]
            except StructuredOutputError as exc:
                unread.append(f"#{k}: {exc}")
        for c in offered + read:
            checked += 1
            mode_, _, _ = V.check_recourse(dev.ctx, case, c)
            valid += mode_ is None
        tied_ids = {c.lever for c in cands if c.tied}
        rows.append({"candidates": len(cands), "tied_candidates": sum(c.tied for c in cands),
                     "offers": len(offered), "untied_offers": sum(c.lever not in tied_ids for c in offered),
                     "first_pass": o.first_pass, "final_pass": o.verdict.passed, "regenerations": o.regenerations,
                     "fallback": o.fallback, "first_modes": o.attempts[0].modes,
                     "unextracted": sum(a.extraction_failed for a in o.attempts),
                     "by_fallback": sum(a.extraction_fallback for a in o.attempts),
                     "words": len(o.letter.text.split())})
        out.append({"applicant": k, "letter": o.letter.text, "fallback": o.fallback,
                    "candidates": [c.sentence for c in cands],
                    "claims": [c.model_dump(exclude_none=True) for c in o.letter.claims],
                    "attempts": [a.__dict__ for a in o.attempts]})
    n = len(rows)
    print(f"\n== E3 on {len(pick)} rejected validation applicants ({time.perf_counter() - t0:.0f}s)")
    for f in not_written:
        print(f"  NOT WRITTEN {f}")
    if not_written:
        failures.append(f"{len(not_written)} E3 letters could not be written (provider unavailable or out of quota)")
    for f in unread:
        print(f"  FINAL LETTER NOT EXTRACTED {f} (its recourse checked on the declared claims only)")
    summary = {}
    if n:
        first_modes: dict[str, int] = {}
        for r in rows:
            for m in r["first_modes"]:
                first_modes[m] = first_modes.get(m, 0) + 1
        with_cands = sum(r["candidates"] > 0 for r in rows)
        offering = sum(r["offers"] > 0 for r in rows)
        offers = sum(r["offers"] for r in rows)
        summary = {"applicants": n, "with_candidates": with_cands,
                   "candidates": int(sum(r["candidates"] for r in rows)),
                   "tied_candidates": int(sum(r["tied_candidates"] for r in rows)),
                   "letters_offering_recourse": offering, "recourse_offers": offers,
                   "untied_offers": int(sum(r["untied_offers"] for r in rows)),
                   "recourse_claims_checked": checked, "recourse_claims_valid": valid,
                   "final_letters_not_extracted": len(unread),
                   "final_letters_read_by_fallback_extractor": final_by_fallback,
                   "attempts_not_extracted": int(sum(r["unextracted"] for r in rows)),
                   "attempts_read_by_fallback_extractor": int(sum(r["by_fallback"] for r in rows)),
                   "first_pass": float(np.mean([r["first_pass"] for r in rows])),
                   "final_pass": float(np.mean([r["final_pass"] for r in rows])),
                   "regenerations": int(sum(r["regenerations"] for r in rows)),
                   "fallbacks": int(sum(r["fallback"] for r in rows)), "first_attempt_modes": first_modes,
                   "mean_words": float(np.mean([r["words"] for r in rows]))}
        print(f"  candidates: {summary['candidates']} for {with_cands} of {n} applicants "
              f"({summary['tied_candidates']} act on a stated reason)")
        print(f"  letters offering recourse: {offering} of {n} ({offers} offers, {summary['untied_offers']} untied)")
        print(f"  first-attempt pass {summary['first_pass']:.0%}, final pass {summary['final_pass']:.0%}; "
              f"{summary['regenerations']} regenerations, {summary['fallbacks']} template fallbacks; "
              f"{summary['mean_words']:.0f} words on average")
        print(f"  failure modes of first attempts (letters): {first_modes or 'none'}")
        print(f"  extraction: attempts not read {summary['attempts_not_extracted']}, read by the fallback extractor "
              f"{summary['attempts_read_by_fallback_extractor']}; final letters not read {len(unread)}, read by the "
              f"fallback extractor {final_by_fallback}")
        print(f"  exit check: {valid} of {checked} recourse claims in the final letters (declared and read from the "
              "text) re-score valid")
        if valid < checked:
            failures.append(f"{checked - valid} recourse claims in final letters do not re-score valid")
        if summary["final_pass"] < 1.0:
            failures.append("some final E3 letters fail the verifier")
        print("\n  E3 letters in full (amounts are recourse targets, not the applicant's values)")
        for r in out:
            tag = " (template fallback)" if r["fallback"] else f" ({len(r['attempts']) - 1} regeneration(s))"
            print(f"  --- E3 #{r['applicant']}{tag}; {len(r['candidates'])} candidate(s)")
            for line in r["letter"].splitlines():
                if line.strip():
                    print(f"    | {line}")
    local = repo_root() / "data" / "c21_dev_letters.jsonl"
    local.parent.mkdir(exist_ok=True)
    local.write_text("\n".join(json.dumps(r, default=str) for r in out))
    print(f"\n  letters and every attempt (local only, never committed): {local}")
    spent = getattr(provider._backends.get("deepinfra"), "spent_usd", None)
    if spent is not None and not args.offline:
        print(f"  DeepInfra: ${spent:.4f} spent this run")
    results = Path(tempfile.mkdtemp(prefix="fcr_c21_")) if args.offline else repo_root() / "results" / "c21"
    results.mkdir(parents=True, exist_ok=True)
    (results / "c21_summary.json").write_text(json.dumps({
        "commit": git_commit(), "mode": run.label, "offline": args.offline, "model_source": dev.model.source,
        "writer": [s.model for s in provider.chains[Role.GENERATION]], "e3_dev": summary,
        "deepinfra_usd": spent if not args.offline else None,
        "elapsed_s": round(time.perf_counter() - started, 1), "failures": failures}, indent=1, default=float))
    print(f"\nresults: {results}   elapsed {time.perf_counter() - started:.1f}s   peak memory {peak_rss_gb():.2f} GB")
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
