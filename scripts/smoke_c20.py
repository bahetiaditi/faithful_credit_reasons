"""C20: condition E2 (grounded letter plus its own claims), verify, regenerate (at most 2), template fallback.

    FCR_MODELS_DIR=... python scripts/smoke_c20.py --local
    python scripts/smoke_c20.py --synthetic --offline        # no API calls: a fake writer exercises the loop

Every attempt is verified twice (C20.1): on the claims the writer declares, and on the claims the independent
extractor reads in the letter text, the instrument E0 and E1 are judged by. An attempt passes only if both pass.

Exit checks (REFERENCE.md, C20):
    regeneration   for one dev applicant, the first reply is corrupted after generation (a sentence on age is added);
                   the trace must show the verifier failing that attempt, a "retry" decision, and a later attempt
    fallback       for another, every reply is corrupted; the loop must end in the template letter, which passes
Also run, on the same 10 dev applicants as C19: E2 as it would run in C24 (first-attempt and final pass rates,
regenerations, fallbacks, failure modes of first attempts, which directions the writer was offered and how many
of those only the map's declared direction supports). Indicative only: the comparison is C24's, on 300 applicants.

Writes data/c20_dev_letters.jsonl and data/traces/ (local, never committed) and results/c20/c20_summary.json
(aggregates; a live run only).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from fcr.config import load_config, repo_root
from fcr.generate import devrun
from fcr.generate import grounded as G
from fcr.generate import letters as L
from fcr.generate.letters import GenerationConfig
from fcr.llm.cache import PromptCache
from fcr.llm.provider import LLMProvider, Role
from fcr.llm.rate_limit import ModelLimits, QuotaExhausted, QuotaLedger
from fcr.llm.tracer import EventType, TraceReader, Tracer
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify.claims import Letter

AGE = "Your age was also taken into account."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true", help="fake LLM backend; no API calls")
    args = parser.parse_args()
    started = time.perf_counter()
    if not (args.local or args.synthetic):
        print("C20 runs on the Mac (--local) or offline on fixtures (--synthetic --offline)")
        return 1
    cfg, gcfg = load_config(), GenerationConfig.load()
    failures: list[str] = []
    provider = offline_provider(cfg) if args.offline else LLMProvider(cfg.llm)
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
        # the independent reader (C20.1): E2 is judged on what its text says, as E0 and E1 are; its evidence quotes
        # go back to the writer with the findings (C20.3)
        return L.extract(provider, text, dev.ctx.gmap, levers, [], dev.feature_group)
    trace_dir = repo_root() / "data" / "traces"
    tracer = Tracer(trace_dir, metadata={"script": "smoke_c20", "commit": git_commit(), "offline": args.offline})

    # --- exit check 1: an injected failure triggers a regeneration -------------------------------------------------
    def first_only(n: int, letter: Letter) -> Letter | None:
        return Letter(text=letter.text + " " + AGE, claims=letter.claims) if n == 0 else None

    def every_time(n: int, letter: Letter) -> Letter | None:
        return Letter(text=letter.text + " " + AGE, claims=letter.claims)

    print("\n== Exit checks")
    with tracer.node("injected_regeneration", applicant=1):
        o1 = G.write_grounded(provider, dev.ctx, dev.case(pick[0]), gcfg, dev.feature_group, inject=first_only,
                              tracer=tracer, extract=extract)
    a0 = o1.attempts[0]
    ok1 = a0.injected and not a0.passed and "prohibited_attribute" in a0.modes and len(o1.attempts) >= 2
    print(f"  regeneration: attempt 0 injected, verifier {'fail' if not a0.passed else 'pass'} {a0.modes}; "
          f"{o1.regenerations} regeneration(s); final {'template fallback' if o1.fallback else 'LLM letter'} "
          f"{'passes' if o1.verdict.passed else 'FAILS'}")
    if not ok1:
        failures.append("an injected failure did not trigger a regeneration")
    with tracer.node("forced_fallback", applicant=2):
        o2 = G.write_grounded(provider, dev.ctx, dev.case(pick[1]), gcfg, dev.feature_group, inject=every_time,
                              tracer=tracer, extract=extract)
    ok2 = o2.fallback and o2.verdict.passed and len(o2.attempts) == 3
    print(f"  fallback: {len(o2.attempts)} attempts all injected and failed; template sent: {o2.fallback}; "
          f"template passes: {o2.verdict.passed}")
    if not ok2:
        failures.append("the template fallback did not fire, or did not pass, when every attempt failed")
    tracer.close()
    reader = TraceReader.load(tracer.path)
    events = reader.of_type(EventType.DECISION)
    chosen = [e.get("payload", {}).get("chosen") for e in reader.decisions("regenerate")]
    retries = [c for c in chosen if c == "retry"]
    fallbacks = [c for c in chosen if c == "template_fallback"]
    print(f"  trace {tracer.path.name}: {len(events)} decisions, {len(retries)} retry, {len(fallbacks)} template "
          "fallback")
    if not retries or not fallbacks:
        failures.append("the trace does not record both a retry and a template fallback")

    # --- E2 on the dev applicants -----------------------------------------------------------------------------------
    t0 = time.perf_counter()
    rows, out, not_written = [], [], []
    offered = by_map = 0
    for k, i in enumerate(pick, 1):
        case = dev.case(i)
        lines = G.reason_lines(dev.ctx, case, gcfg.direction_phrases)
        offered += sum(r.direction is not None for r in lines)
        by_map += sum(r.settled_by_map for r in lines)
        try:
            o = G.write_grounded(provider, dev.ctx, case, gcfg, dev.feature_group, extract=extract)
        except QuotaExhausted as exc:
            not_written.append(f"#{k}: {str(exc)[-100:]}")
            continue
        rows.append({"first_pass": o.first_pass, "final_pass": o.verdict.passed, "regenerations": o.regenerations,
                     "fallback": o.fallback, "first_modes": o.attempts[0].modes,
                     "first_declared": o.attempts[0].declared_modes, "first_extracted": o.attempts[0].extracted_modes,
                     "undeclared": sum(len(a.undeclared) for a in o.attempts),
                     "unextracted": sum(a.extraction_failed for a in o.attempts),
                     "by_fallback": sum(a.extraction_fallback for a in o.attempts),
                     "words": len(o.letter.text.split()), "claims": len(o.letter.claims)})
        out.append({"applicant": k, "letter": o.letter.text, "fallback": o.fallback,
                    "claims": [c.model_dump(exclude_none=True) for c in o.letter.claims],
                    "attempts": [a.__dict__ for a in o.attempts]})
    n = len(rows)
    print(f"\n== E2 on {len(pick)} rejected validation applicants ({time.perf_counter() - t0:.0f}s)")
    for f in not_written:
        print(f"  NOT WRITTEN {f}")
    if not_written:
        failures.append(f"{len(not_written)} E2 letters could not be written (provider unavailable or out of quota)")
    summary = {}
    if n:
        first_modes: dict[str, int] = {}
        declared_only: dict[str, int] = {}
        extracted_only: dict[str, int] = {}
        for r in rows:
            for m in r["first_modes"]:
                first_modes[m] = first_modes.get(m, 0) + 1
            for m in r["first_declared"]:
                declared_only[m] = declared_only.get(m, 0) + 1
            for m in r["first_extracted"]:
                extracted_only[m] = extracted_only.get(m, 0) + 1
        summary = {"applicants": n, "first_pass": float(np.mean([r["first_pass"] for r in rows])),
                   "final_pass": float(np.mean([r["final_pass"] for r in rows])),
                   "regenerations": int(sum(r["regenerations"] for r in rows)),
                   "fallbacks": int(sum(r["fallback"] for r in rows)),
                   "first_attempt_modes": first_modes, "first_attempt_modes_declared": declared_only,
                   "first_attempt_modes_extracted": extracted_only,
                   "undeclared_claims": int(sum(r["undeclared"] for r in rows)),
                   "attempts_not_extracted": int(sum(r["unextracted"] for r in rows)),
                   "attempts_read_by_fallback_extractor": int(sum(r["by_fallback"] for r in rows)),
                   "mean_words": float(np.mean([r["words"] for r in rows])),
                   "directions_offered": offered, "directions_offered_by_map_only": by_map}
        print(f"  first-attempt pass {summary['first_pass']:.0%}, final pass {summary['final_pass']:.0%}; "
              f"{summary['regenerations']} regenerations, {summary['fallbacks']} template fallbacks; "
              f"{summary['mean_words']:.0f} words on average")
        print(f"  failure modes of first attempts (letters): {first_modes or 'none'}")
        print(f"    judged on the declared claims: {declared_only or 'none'}; on the claims read from the text: "
              f"{extracted_only or 'none'}; claims in the text but not declared, all attempts: "
              f"{summary['undeclared_claims']}; attempts the extractor could not read (judged on declared claims "
              f"only): {summary['attempts_not_extracted']}; attempts read by the fallback extractor: "
              f"{summary['attempts_read_by_fallback_extractor']}")
        print(f"  directions offered to the writer: {offered} of {4 * len(pick)} reasons, each in fixed words "
              f"(configs/generation.yaml); {by_map} of those only by the map's declared direction")
        if summary["final_pass"] < 1.0:
            failures.append("some final E2 letters fail the verifier (the template fallback should prevent this)")
        print("\n  E2 letters in full (E2 is shown no applicant values)")
        for r in out:
            tag = " (template fallback)" if r["fallback"] else f" ({len(r['attempts']) - 1} regeneration(s))"
            print(f"  --- E2 #{r['applicant']}{tag}")
            for line in r["letter"].splitlines():
                if line.strip():
                    print(f"    | {line}")
    local = repo_root() / "data" / "c20_dev_letters.jsonl"
    local.parent.mkdir(exist_ok=True)
    local.write_text("\n".join(json.dumps(r, default=str) for r in out))
    print(f"\n  letters and every attempt (local only, never committed): {local}")

    gen = [a for r in out for a in r["attempts"]]
    tokens = {"prompt": float(np.mean([a["prompt_tokens"] for a in gen])) if gen else 0.0,
              "completion": float(np.mean([a["completion_tokens"] for a in gen])) if gen else 0.0, "calls": len(gen)}
    print(f"\n== Tokens per E2 attempt: {tokens['prompt']:.0f} prompt / {tokens['completion']:.0f} completion "
          f"({tokens['calls']} attempts; cached attempts count what they cost when made)")
    spent = getattr(provider._backends.get("deepinfra"), "spent_usd", None)
    if spent is not None and not args.offline:
        print(f"  DeepInfra: ${spent:.4f} spent this run")
    results = (Path(tempfile.mkdtemp(prefix="fcr_c20_")) if args.offline else repo_root() / "results" / "c20")
    results.mkdir(parents=True, exist_ok=True)
    (results / "c20_summary.json").write_text(json.dumps({
        "commit": git_commit(), "mode": run.label, "offline": args.offline, "model_source": dev.model.source,
        "writer": [s.model for s in provider.chains[Role.GENERATION]],
        "exit_checks": {"regeneration_triggered": ok1, "fallback_fired_and_passed": ok2,
                        "trace_retries": len(retries), "trace_fallbacks": len(fallbacks)},
        "e2_dev": summary, "tokens": tokens, "deepinfra_usd": spent if not args.offline else None,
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


class OfflineWriter:
    """Writes a valid E2 reply from the reasons in its prompt: the loop, the parsing and the trace, without an API."""

    name = "fake"

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        if "extract" in system:
            letter = user.split("<<<", 1)[1].rsplit(">>>", 1)[0]
            groups = re.findall(r"^- (\w+): (.+?) \(", user, flags=re.M)
            found = sorted(((letter.find(lab), g) for g, lab in groups if lab in letter))
            claims = [{"type": "rank", "group": g, "rank": 1} if i == 0 else {"type": "factor", "group": g}
                      for i, (_, g) in enumerate(found)]
            if "Other information" in letter:
                claims.append({"type": "other_factors"})
            for lever, sentence in re.findall(r'^- (\w+): .+?\. Example: "(.+?)"$', user, flags=re.M):
                head = sentence.split("X")[0].strip()
                hit = re.search(re.escape(head) + r"\s*([\d,]+)", letter) if "X" in sentence else None
                if hit:
                    claims.append({"type": "recourse", "lever": lever, "value": float(hit.group(1).replace(",", ""))})
                elif "X" not in sentence and sentence.split(" would")[0] in letter:
                    claims.append({"type": "recourse", "lever": lever})
            reply = json.dumps({"claims": claims})
            return reply, len(user) // 4, len(reply) // 4
        reasons = re.findall(r"^\d+\. \[(\w+)\] (.+?) \(", user, flags=re.M)
        claims = [{"type": "rank", "group": g, "rank": 1} if i == 0 else {"type": "factor", "group": g}
                  for i, (g, _) in enumerate(reasons)]
        text = "We cannot approve your application. The main reasons were: " + "; ".join(lab for _, lab in reasons)
        if "cannot be described to the applicant" in user:
            text += ". Other information in your credit file also contributed"
            claims.append({"type": "other_factors"})
        text += "."
        offer = re.search(r'^- \[(\w+)(?:, value ([-\d.e+]+))?\] "(.+?)" \(', user, flags=re.M)
        if offer:                       # E3: offer the first verified candidate, exactly as given
            text += " " + offer.group(3)
            claim = {"type": "recourse", "lever": offer.group(1)}
            if offer.group(2):
                claim["value"] = float(offer.group(2))
            claims.append(claim)
        reply = json.dumps({"letter": text, "claims": claims})
        return reply, len(user) // 4, len(reply) // 4


def offline_provider(cfg) -> LLMProvider:
    tmp = Path(tempfile.mkdtemp(prefix="fcr_c20_offline_"))
    fake = OfflineWriter()
    unlimited = {m.model: ModelLimits() for chain in cfg.llm.roles.values() for m in chain}
    return LLMProvider(cfg.llm, backends={"groq": fake, "gemini": fake, "deepinfra": fake},
                       ledger=QuotaLedger(tmp / "ledger.json", unlimited), cache=PromptCache(tmp / "cache", enabled=False))


if __name__ == "__main__":
    sys.exit(main())
