"""C22: the LLM-grader baseline (Section 6.6) on the 40 dev letters of C19 to C21.

    FCR_MODELS_DIR=... python scripts/smoke_c22.py --local [--definitions data/feature_definitions.csv]
    python scripts/smoke_c22.py --synthetic --offline        # no API calls

Reads the dev letters the C19, C20 and C21 runs left in data/ (E0 and E1 from c19_dev_letters.jsonl, the final E2
and E3 letters from c20 and c21), so run those three first. Before grading, every letter is re-verified on the same
applicant: E0 and E1 from their extracted claims, E2 and E3 from their declared claims. A verdict that differs from
the one stored means the files do not belong to this setup, and the run fails.

For each letter the grader (pinned: DeepSeek-V3.2 on DeepInfra, a family apart from the writer and the extractor)
sees the applicant's SHAP table, the ranked reason groups and the failure modes, and returns two 1-5 scores, a
pass/fail verdict and its problems (fcr.verify.grader; configs/grader.yaml, fixed before any verdict was seen).

Exit check (REFERENCE.md, C22): structured verdicts on at least 10 dev letters. Also reported, as indicative only
(Section 7.3 measures them in C24): Cohen's kappa with the verifier, the grader's miss rate on letters the verifier
fails, its false-alarm rate, how often it named each mode the verifier found, by condition and overall.

Writes data/c22_dev_grades.jsonl (local, never committed) and results/c22/c22_summary.json (a live run only).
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
from fcr.llm.structured import StructuredOutputError
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify import grader as GR
from fcr.verify import verifier as V
from fcr.verify.claims import Letter

CONDITIONS = ("E0", "E1", "E2", "E3")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true", help="fake grader; no API calls")
    parser.add_argument("--definitions", type=Path, default=repo_root() / "data" / "feature_definitions.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    if not (args.local or args.synthetic):
        print("C22 runs on the Mac (--local) or offline on fixtures (--synthetic --offline)")
        return 1
    cfg, gcfg, rcfg = load_config(), GenerationConfig.load(), GR.GraderConfig.load()
    failures: list[str] = []
    provider = offline_provider(cfg) if args.offline else LLMProvider(cfg.llm)
    print(f"mode: {'OFFLINE (fake grader)' if args.offline else 'LIVE'}   commit {git_commit()}   "
          f"grader {[s.model for s in provider.chains[Role.GRADER]]}")
    if rcfg.features_shown != gcfg.e0_features:
        failures.append(f"grader.yaml features_shown {rcfg.features_shown} differs from e0_features {gcfg.e0_features}")

    letters_dir = repo_root() / "data"
    files = {"c19": letters_dir / "c19_dev_letters.jsonl", "c20": letters_dir / "c20_dev_letters.jsonl",
             "c21": letters_dir / "c21_dev_letters.jsonl"}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        print(f"letters not found: {missing}; run smoke_c19, smoke_c20 and smoke_c21 first")
        return 1

    run = open_run(cfg, mode_from_args(args))
    if run is None:
        return 1
    dev = devrun.build(run, cfg)
    print(f"{run.label}: dataset built at {run.table.manifest['commit']}; {PRODUCTION}: {dev.model.source}   "
          f"reject if raw >= {dev.threshold:.4f}")
    if dev.fitted_here:
        print(f"  NOTE: {', '.join(dev.fitted_here)} fitted quickly here; agreement figures exercise the code only")
    features = run.table.features
    definitions = read_definitions(args.definitions)
    if not definitions and not dev.synthetic:
        failures.append(f"feature definitions not found at {args.definitions}: the grader would see raw names")
    gain = dev.model.booster.feature_importance(importance_type="gain")
    top_idx = list(np.argsort(-gain)[: rcfg.features_shown])
    phi = dev.es.phis["approved_near_threshold"]
    pick = devrun.dev_pick(dev.es.rows.height, gcfg)
    col_group = dict(zip(dev.ctx.assignment.features, dev.ctx.assignment.feature_group))

    def setup(i: int):
        case = dev.case(i)
        row = dev.es.rows.row(i, named=True)
        shown = [L.ShownFeature(features[j], L.describe_feature(features[j], run.registry[features[j]], definitions),
                                row.get(features[j])) for j in top_idx]
        table_rows = [GR.TableFeature(s.feature, s.description, s.value, float(phi[i, j]), col_group[s.feature])
                      for s, j in zip(shown, top_idx)]
        directions = {ln.group: ln.phrase for ln in G.reason_lines(dev.ctx, case, gcfg.direction_phrases)
                      if ln.phrase}
        table = GR.grader_table(dev.ctx, case, table_rows, rcfg, dev.ctx.vcfg.top_k, directions)
        return case, shown, table

    # --- the letters and the verifier's verdicts, re-checked -------------------------------------------------------
    items, mismatched, skipped = [], [], []
    for r in read_jsonl(files["c19"]):
        cond, a = r["condition"], int(r["applicant"])
        if "claims" not in r:
            skipped.append(f"{cond} #{a + 1}: not extracted in C19")
            continue
        case, shown, table = setup(pick[a])
        other = any(not dev.ctx.gmap.group(g).customer_nameable for g in case.top_all)
        text_in = L.e0_input(shown) if cond == "E0" else L.e1_input(
            dev.ctx.gmap, case.named, dict(zip(dev.ctx.group_ids, case.gphi)), other)
        v = V.verify(Letter.model_validate({"text": r["letter"], "claims": r["claims"]}), case, dev.ctx, text_in)
        if v.explain() != r["verdict"]:
            mismatched.append(f"{cond} #{a + 1}")
        items.append({"condition": cond, "applicant": a + 1, "letter": r["letter"], "table": table,
                      "verifier_pass": v.passed, "verifier_modes": v.modes})
    for key, cond in (("c20", "E2"), ("c21", "E3")):
        for r in read_jsonl(files[key]):
            k = int(r["applicant"])
            case, _, table = setup(pick[k - 1])
            declared = V.verify(Letter.model_validate({"text": r["letter"], "claims": r["claims"]}), case, dev.ctx)
            if r["fallback"]:
                passed, modes = declared.passed, declared.modes      # the template letter, judged as sent
            else:
                last = r["attempts"][-1]
                passed, modes = bool(last["passed"]), list(last["modes"])
                if declared.modes != list(last.get("declared_modes", declared.modes)):
                    mismatched.append(f"{cond} #{k}")
            items.append({"condition": cond, "applicant": k, "letter": r["letter"], "table": table,
                          "verifier_pass": passed, "verifier_modes": modes, "template": bool(r["fallback"])})
    counts = ", ".join(f"{c} {sum(i['condition'] == c for i in items)}" for c in CONDITIONS)
    print(f"\n== Dev letters: {len(items)} ({counts})")
    for s in skipped:
        print(f"  SKIPPED {s}")
    if mismatched:
        failures.append(f"re-verified verdicts differ from the stored ones for {mismatched}: the letter files do not "
                        "belong to this run's setup (re-run smoke_c19 to c21)")
    for c in CONDITIONS:
        if not any(i["condition"] == c for i in items):
            failures.append(f"no {c} letters found")

    # --- grading ----------------------------------------------------------------------------------------------------
    t0 = time.perf_counter()
    graded, not_graded, tokens = [], [], []
    for it in items:
        try:
            g = GR.grade(provider, it["table"], it["letter"], rcfg)
        except (StructuredOutputError, QuotaExhausted) as exc:
            not_graded.append(f"{it['condition']} #{it['applicant']}: {str(exc)[:120]}")
            continue
        if g.response is not None:
            tokens.append((g.response.prompt_tokens, g.response.completion_tokens))
        graded.append({**{k: v for k, v in it.items() if k != "table"}, "accuracy": g.accuracy,
                       "completeness": g.completeness, "grader_pass": g.passed, "secondary_pass": g.secondary_passed,
                       "grader_modes": g.modes, "problems": g.problems, "unknown_modes": g.unknown_modes,
                       "retried": g.retried})
    print(f"\n== Grader on {len(items)} letters ({time.perf_counter() - t0:.0f}s): {len(graded)} graded, "
          f"{len(not_graded)} not graded, {sum(r['retried'] for r in graded)} re-asked after an unusable reply")
    for s in not_graded:
        print(f"  NOT GRADED {s}")
    if len(graded) < rcfg.min_graded_letters:
        failures.append(f"only {len(graded)} letters graded; the exit check needs {rcfg.min_graded_letters}")

    print(f"  {'condition':<10}{'letters':>8}{'verifier':>10}{'grader':>8}{'scores':>9}{'accuracy':>10}"
          f"{'complete':>10}   (pass rates; 'scores' = accuracy and completeness >= "
          f"{rcfg.secondary_min_accuracy}/{rcfg.secondary_min_completeness})")
    by_cond = {}
    for c in CONDITIONS + ("all",):
        d = [r for r in graded if c in ("all", r["condition"])]
        if not d:
            continue
        b = by_cond[c] = {
            "letters": len(d), "verifier_pass": float(np.mean([r["verifier_pass"] for r in d])),
            "grader_pass": float(np.mean([r["grader_pass"] for r in d])),
            "secondary_pass": float(np.mean([r["secondary_pass"] for r in d])),
            "mean_accuracy": float(np.mean([r["accuracy"] for r in d])),
            "mean_completeness": float(np.mean([r["completeness"] for r in d])),
            "primary": GR.agreement([r["grader_pass"] for r in d], [r["verifier_pass"] for r in d]),
            "secondary": GR.agreement([r["secondary_pass"] for r in d], [r["verifier_pass"] for r in d])}
        print(f"  {c:<10}{b['letters']:>8}{b['verifier_pass']:>10.0%}{b['grader_pass']:>8.0%}"
              f"{b['secondary_pass']:>9.0%}{b['mean_accuracy']:>10.1f}{b['mean_completeness']:>10.1f}")
    if "all" in by_cond:
        for name in ("primary", "secondary"):
            a = by_cond["all"][name]
            label = "the grader's verdict" if name == "primary" else "its scores"
            print(f"  agreement, {label}: {a['both_fail']} both fail, {a['both_pass']} both pass, "
                  f"{a['missed']} missed (verifier fails, grader passes), {a['false_alarms']} false alarms; "
                  f"kappa {fmt(a['kappa'])}, miss rate {fmt_pct(a['miss_rate'])}, "
                  f"false-alarm rate {fmt_pct(a['false_alarm_rate'])}")
        detection = GR.mode_detection([r["verifier_modes"] for r in graded], [r["grader_modes"] for r in graded])
        print("  failure modes the verifier found, and how often the grader named the same mode (letters):")
        for m, row in detection.items():
            print(f"    {m:<22} verifier {row['verifier']:>3}   grader named {row['grader_named']:>3}")
        unknown = sorted({u for r in graded for u in r["unknown_modes"]})
        if unknown:
            print(f"  problem tags outside the nine modes (kept, not counted): {unknown}")
        by_cond["all"]["mode_detection"] = detection

    print("\n  Disagreements (E0 digits masked: its letters can quote the applicant's values)")
    for r in graded:
        if r["grader_pass"] == r["verifier_pass"]:
            continue
        mask = (lambda s: re.sub(r"\d", "#", s)) if r["condition"] == "E0" else (lambda s: s)
        side = "MISSED" if not r["verifier_pass"] else "FALSE ALARM"
        print(f"  {side:<12}{r['condition']} #{r['applicant']:<3} verifier {r['verifier_modes'] or 'pass'}; grader "
              f"{r['accuracy']}/{r['completeness']} {r['grader_modes'] or 'pass'}")
        for m, q in r["problems"][:4]:
            print(f"      grader: {m}: \"{mask(q)[:110]}\"")
    if tokens:
        pt, ct = np.mean([t[0] for t in tokens]), np.mean([t[1] for t in tokens])
        print(f"\n== Tokens per grader call: {pt:.0f} prompt / {ct:.0f} completion ({len(tokens)} calls)")
        per_call = (pt * rcfg.price_input_per_m + ct * rcfg.price_output_per_m) / 1e6
        print(f"  C24, about 1,200 grader calls: {1200 * (pt + ct) / 1e6:.1f}M tokens, about ${1200 * per_call:.2f}")
    spent = getattr(provider._backends.get("deepinfra"), "spent_usd", None)
    if spent is not None:
        print(f"  DeepInfra: ${spent:.4f} spent this run (DeepInfra's own estimate; cached calls cost nothing)")

    local = repo_root() / "data" / "c22_dev_grades.jsonl"
    local.write_text("\n".join(json.dumps(r, default=str) for r in graded))
    print(f"\n  grades with letters (local only, never committed): {local}")
    results = Path(tempfile.mkdtemp(prefix="fcr_c22_")) if args.offline else repo_root() / "results" / "c22"
    results.mkdir(parents=True, exist_ok=True)
    (results / "c22_summary.json").write_text(json.dumps({
        "commit": git_commit(), "mode": run.label, "offline": args.offline, "model_source": dev.model.source,
        "grader": [s.model for s in provider.chains[Role.GRADER]], "config": rcfg.model_dump(),
        "letters": len(items), "graded": len(graded), "not_graded": len(not_graded),
        "re_asked": sum(r["retried"] for r in graded), "skipped": len(skipped), "by_condition": by_cond,
        "elapsed_s": round(time.perf_counter() - started, 1), "failures": failures}, indent=1, default=float))
    print(f"results: {results}   elapsed {time.perf_counter() - started:.1f}s   peak memory {peak_rss_gb():.2f} GB")
    print("\n== Result")
    if failures:
        print("SMOKE FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("SMOKE PASSED")
    return 0


def fmt(x: float | None) -> str:
    return "undefined" if x is None else f"{x:.2f}"


def fmt_pct(x: float | None) -> str:
    return "undefined" if x is None else f"{x:.0%}"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_definitions(path: Path) -> dict[str, str]:
    if not path or not path.is_file():
        return {}
    from fcr.data.loader import read_feature_definitions
    return read_feature_definitions(path)


class OfflineGrader:
    """Fails a letter that holds a digit (as invented specificity) and passes the rest: the grading path, the
    parsing and the agreement arithmetic, without an API."""

    name = "fake"

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        letter = user.split("<<<", 1)[1].split(">>>", 1)[0]
        hit = re.search(r"\d[\d,.]*", letter)
        reply = {"accuracy": 3, "completeness": 4, "verdict": "fail",
                 "problems": [{"mode": "invented_specificity", "quote": hit.group(0)}]} if hit else \
                {"accuracy": 5, "completeness": 5, "verdict": "pass", "problems": []}
        text = json.dumps(reply)
        return text, len(user) // 4, len(text) // 4


def offline_provider(cfg) -> LLMProvider:
    tmp = Path(tempfile.mkdtemp(prefix="fcr_c22_offline_"))
    fake = OfflineGrader()
    unlimited = {m.model: ModelLimits() for chain in cfg.llm.roles.values() for m in chain}
    return LLMProvider(cfg.llm, backends={"groq": fake, "gemini": fake, "deepinfra": fake},
                       ledger=QuotaLedger(tmp / "ledger.json", unlimited), cache=PromptCache(tmp / "cache", enabled=False))


if __name__ == "__main__":
    sys.exit(main())
