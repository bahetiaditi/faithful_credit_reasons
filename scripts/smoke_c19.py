"""C19: conditions E0 and E1 (free-text letters) and the claim extractor, on the Mac with the pinned models.

    python scripts/smoke_c19.py --local [--definitions data/feature_definitions.csv]
    python scripts/smoke_c19.py --synthetic --offline     # no API calls: a fake backend exercises the code

Set FCR_MODELS_DIR to a folder holding the models Dataset's models/ files (g2.txt, g2.json, g2_calibration.json,
g2_threshold.json ...) to write letters for the saved G2; without it G2 is fitted quickly on the sample.

Exit checks (REFERENCE.md, C19):
    extractor   on the hand-labelled letters (tests/fixtures/extractor_gold.yaml, 35 claims), claim recall and
                precision both reach 0.90 (configs/generation.yaml, fixed before the first live extraction)
    dev         for 10 rejected validation-week applicants of the 50k sample, E0 and E1 letters are written,
                extracted into claims that all parse, and verified. Pass rates on 10 applicants are indicative only;
                the comparison is C24's, on 300 test-week applicants.

Also measured: tokens per call for each role, which sets how many days the C24 run takes within the free tiers.

What leaves the Mac: the E0 prompt sends 40 of a sample applicant's feature values (no case id) to the generation
API, as Section 7.1 plans; nothing else applicant-level does. Letters are written to data/c19_dev_letters.jsonl
(gitignored) for reading by hand. A live run writes results/c19/c19_summary.json: the gold-letter accuracy (the gold
letters are invented, not applicants) and aggregates only.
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
import polars as pl

from fcr.config import load_config, repo_root
from fcr.data.dataset import LEVELS
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.explain.pipeline import attribute, prepare
from fcr.generate import letters as L
from fcr.llm.cache import PromptCache
from fcr.llm.provider import LLMProvider, Role
from fcr.llm.rate_limit import QuotaLedger
from fcr.llm.structured import StructuredOutputError
from fcr.llm.rate_limit import QuotaExhausted
from fcr.models.guard import assert_no_test
from fcr.models.runs import mode_from_args, open_run
from fcr.models.suite import PRODUCTION, load_suite
from fcr.runinfo import git_commit, peak_rss_gb
from fcr.verify import verifier as V
from fcr.verify.claims import Claim

TYPES = ("factor", "rank", "direction", "recourse", "quantity", "other_factors")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--local", action="store_true")
    parser.add_argument("--offline", action="store_true", help="fake LLM backend; no API calls")
    parser.add_argument("--definitions", type=Path, default=repo_root() / "data" / "feature_definitions.csv")
    args = parser.parse_args()
    started = time.perf_counter()
    if not (args.local or args.synthetic):
        print("C19 runs on the Mac (--local) or offline on fixtures (--synthetic --offline); LLM keys never go to Kaggle")
        return 1
    cfg = load_config()
    gcfg = L.GenerationConfig.load()
    gmap = grp.GroupMap.load()
    rcfg = rec.RecourseConfig.load()
    gold = L.load_gold()
    failures: list[str] = []
    tokens = {r.value: [] for r in Role}

    provider = offline_provider(cfg, gold + L.load_gold(gcfg.holdout_path)) if args.offline else LLMProvider(cfg.llm)
    print(f"mode: {'OFFLINE (fake LLM)' if args.offline else 'LIVE'}   commit {git_commit()}")
    for role in Role:
        backup = getattr(provider, "fallback_model", lambda r: None)(role)
        print(f"  {role.value:<11} {[s.model for s in provider.chains[role]]}"
              + (f"   fallback after three unusable replies: {backup}" if backup else ""))

    # --- extractor accuracy on the hand-labelled letters ------------------------------------------------------------
    registry = load_registry_groups(gmap)
    scores = {}
    for name, path in (("development", gcfg.gold_path), ("held-out", gcfg.holdout_path)):
        letters = L.load_gold(path)
        scores[name] = score_extractor(provider, letters, gmap, rcfg.levers, registry, name, tokens, failures)
    held = scores["held-out"]
    if held["recall"] < gcfg.gold_min_recall or held["precision"] < gcfg.gold_min_precision:
        failures.append(f"extractor on the held-out letters: recall {held['recall']:.1%} / precision "
                        f"{held['precision']:.1%} below {gcfg.gold_min_recall:.0%} / {gcfg.gold_min_precision:.0%}")

    # --- E0 and E1 on dev applicants --------------------------------------------------------------------------------
    run = open_run(cfg, mode_from_args(args))
    if run is None:
        return 1
    train, validation = run.train, run.validation
    for frame in (train, validation):
        assert_no_test(frame, cfg)
    features = run.table.features
    synthetic = run.label.startswith("SYNTHETIC")
    print(f"\n{run.label}: dataset built at {run.table.manifest['commit']}; validation {validation.height:,}")
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    model = suite.production
    thr = model.threshold.raw_threshold
    print(f"  {PRODUCTION}: {model.source}   reject if raw >= {thr:.4f}")
    if suite.fitted_here:
        print(f"  NOTE: {', '.join(suite.fitted_here)} fitted quickly here (set FCR_MODELS_DIR for the saved models); "
              "verifier pass rates exercise the code only")
    assignment = grp.assign(gmap, features, run.registry, fallback="application_details" if synthetic else None)
    if synthetic:
        rcfg = rcfg.model_copy(update={"levers": trim_levers(rcfg, set(features))})
    es = attribute(prepare(model, train, validation, cfg), model, names=("approved_near_threshold",))

    def score(M: np.ndarray) -> np.ndarray:
        return np.asarray(model.booster.predict(M, raw_score=True), dtype=float)

    approved = train.filter(pl.Series(es.raw_train < thr))
    sp = rec.build_space(rcfg, features, [r.model_dump() for r in cfg.features.ratios], es.X,
                         rec.lever_targets(rcfg, approved))
    numeric = np.array([f not in categorical for f in features])
    ctx = V.Context(gmap, assignment, numeric, score, thr, V.VerifierConfig.load(), sp, rcfg.grid_points)
    gphi = grp.group_attributions(es.phis["approved_near_threshold"], assignment)

    definitions = read_definitions(args.definitions)
    gain = model.booster.feature_importance(importance_type="gain")
    top = [features[j] for j in np.argsort(-gain)[: gcfg.e0_features]]
    print(f"  E0 shows G2's top {len(top)} features by gain; definitions "
          f"{'from ' + str(args.definitions) if definitions else f'not found at {args.definitions} (feature names shown)'}")
    if not definitions and not synthetic:
        failures.append(f"feature definitions not found at {args.definitions}: E0 would show raw column names")

    rng = np.random.default_rng(gcfg.dev_seed)
    pick = sorted(rng.choice(es.rows.height, size=min(gcfg.dev_applicants, es.rows.height), replace=False).tolist())
    dev, out_letters, dev_failed = [], [], []
    t0 = time.perf_counter()
    for i in pick:
        case = V.Case.build(ctx, es.X[i], i, gphi[i])
        row = es.rows.row(i, named=True)
        shown = [L.ShownFeature(f, L.describe_feature(f, run.registry[f], definitions), row.get(f)) for f in top]
        other = any(not gmap.group(g).customer_nameable for g in case.top_all)
        inputs = {"E0": (L.e0_input(shown), shown),
                  "E1": (L.e1_input(gmap, case.named, dict(zip(ctx.group_ids, gphi[i])), other), [])}
        for cond, (text_in, feats) in inputs.items():
            letter, resp = L.write_letter(provider, text_in, gcfg)
            tokens["generation"].append(usage(resp))
            try:
                ex = L.extract(provider, letter, gmap, rcfg.levers, feats, dict(zip(assignment.features,
                                                                                     assignment.feature_group)))
            except StructuredOutputError as exc:
                failures.append(f"{cond}: extraction did not parse ({str(exc)[:120]})")
                continue
            except QuotaExhausted as exc:
                dev_failed.append(f"{cond} #{len(out_letters) // 2 + 1}: {why(exc)}")
                out_letters.append({"condition": cond, "applicant": len(out_letters) // 2, "letter": letter,
                                    "not_extracted": why(exc)})
                continue
            tokens["extraction"].append(usage(ex.response))
            v = V.verify(ex.letter, case, ctx, text_in)
            dev.append({"condition": cond, "words": len(letter.split()), "claims": len(ex.letter.claims),
                        "fallback": ex.fallback,
                        "rejected": len(ex.rejected), "normalised": len(ex.normalised), "passed": v.passed,
                        "modes": v.modes, "details": v.explain()})
            out_letters.append({"condition": cond, "applicant": len(out_letters) // 2, "letter": letter,
                                "claims": [c.model_dump(exclude_none=True) for c in ex.letter.claims],
                                "evidence": ex.evidence, "rejected": ex.rejected, "normalised": ex.normalised,
                                "verdict": v.explain()})
    print(f"\n== E0 and E1 on {len(pick)} rejected validation applicants ({time.perf_counter() - t0:.0f}s)")
    for f in dev_failed:
        print(f"  NOT EXTRACTED {f}")
    if dev_failed:
        failures.append(f"{len(dev_failed)} dev letters could not be extracted (provider unavailable or out of quota)")
    print(f"  {'condition':<10}{'letters':>8}{'words':>7}{'claims':>8}{'invalid':>9}{'pass':>7}   failure modes (letters)")
    by_cond = {}
    for cond in ("E0", "E1"):
        d = [r for r in dev if r["condition"] == cond]
        if not d:
            print(f"  {cond:<10}{0:>8}   (no letter extracted)")
            by_cond[cond] = {"letters": 0}
            continue
        modes: dict[str, int] = {}
        for r in d:
            for m in r["modes"]:
                modes[m] = modes.get(m, 0) + 1
        by_cond[cond] = {"letters": len(d), "mean_words": float(np.mean([r["words"] for r in d])),
                         "mean_claims": float(np.mean([r["claims"] for r in d])),
                         "invalid_items": int(sum(r["rejected"] for r in d)),
                         "pass_share": float(np.mean([r["passed"] for r in d])), "modes": modes}
        b = by_cond[cond]
        b["no_claims"] = int(sum(r["claims"] == 0 for r in d))
        print(f"  {cond:<10}{b['letters']:>8}{b['mean_words']:>7.0f}{b['mean_claims']:>8.1f}{b['invalid_items']:>9}"
              f"{b['pass_share']:>7.0%}   {dict(sorted(modes.items(), key=lambda kv: -kv[1]))}")
        b["normalised_items"] = int(sum(r["normalised"] for r in d))
        b["read_by_fallback"] = int(sum(r["fallback"] for r in d))
        if b["read_by_fallback"]:
            print(f"    {b['read_by_fallback']} letter(s) read by the fallback extractor after three unusable replies")
        if b["invalid_items"] or b["normalised_items"]:
            print(f"    {b['invalid_items']} extracted item(s) were not valid claims and {b['normalised_items']} were "
                  "repaired by the fixed rules; both are listed in the local file")
    print("\n  E1 letters in full (E1 is shown no applicant values, so its letters hold none to leak)")
    for r in out_letters:
        if r["condition"] == "E1" and "letter" in r:
            print(f"  --- E1 #{r['applicant'] + 1}")
            for line in r["letter"].splitlines():
                if line.strip():
                    print(f"    | {line}")
    print("\n  Verdicts per letter (E0 details with digits masked: they can quote the applicant's values)")
    for n, r in enumerate(dev):
        lines = r["details"] or ["passed"]
        for line in lines:
            line = re.sub(r"\d", "#", line) if r["condition"] == "E0" else line
            print(f"    {r['condition']} #{n // 2 + 1:<3} {line[:150]}")
    local_out = repo_root() / "data" / "c19_dev_letters.jsonl"
    local_out.parent.mkdir(exist_ok=True)
    local_out.write_text("\n".join(json.dumps(r) for r in out_letters))
    print(f"  letters, claims and verdicts for reading by hand (local only, never committed): {local_out}")

    # --- token budget -----------------------------------------------------------------------------------------------
    print("\n== Tokens per call (prompt / completion; cached calls count what they cost when made)")
    budget = {}
    for role, rows in tokens.items():
        if rows:
            p, c = np.mean([r[0] for r in rows]), np.mean([r[1] for r in rows])
            budget[role] = {"calls": len(rows), "prompt": float(p), "completion": float(c),
                            "cached": int(sum(r[2] for r in rows))}
            print(f"  {role:<11} {len(rows):>3} calls   {p:>6.0f} / {c:>5.0f}   ({budget[role]['cached']} from cache)")
    if "generation" in budget:
        spec = provider.chains[Role.GENERATION][0]
        per = budget["generation"]["prompt"] + budget["generation"]["completion"]
        planned = 1800 * per
        tpd = spec.limits.tpd if spec.limits else None
        if tpd:
            days = planned / tpd
            print(f"  C24 generation, about 1,800 calls (1,200 letters + up to 600 regenerations) at {per:,.0f} "
                  f"tokens: {planned / 1e6:.1f}M tokens, about {days:.0f} days at {spec.model}'s {tpd:,} tokens a day")
        else:
            days = 0.0
            print(f"  C24 generation, about 1,800 calls at {per:,.0f} tokens: {planned / 1e6:.1f}M tokens on "
                  f"{spec.provider} (no daily cap)")
        budget["c24_generation_days"] = days
    print(provider.quota_report())
    spent = getattr(provider._backends.get("deepinfra"), "spent_usd", None)
    if spent is not None:
        print(f"  DeepInfra: {provider._backends['deepinfra'].calls} calls, ${spent:.4f} spent "
              "(DeepInfra's own estimate per response; cached calls cost nothing)")
        budget["deepinfra_usd"] = spent

    # a live run writes its aggregates straight into results/c19 (C19 runs on the Mac, not on Kaggle)
    results = (Path(tempfile.mkdtemp(prefix="fcr_c19_")) / "c19_results" if args.offline
               else repo_root() / "results" / "c19")
    results.mkdir(parents=True, exist_ok=True)
    summ = {"commit": git_commit(), "mode": run.label, "offline": args.offline, "model_source": model.source,
            "models": {r.value: [s.model for s in provider.chains[r]] for r in Role},
            "extractor": scores,
            "dev": {"applicants": len(pick), "by_condition": by_cond}, "tokens": budget,
            "elapsed_s": round(time.perf_counter() - started, 1), "failures": failures}
    (results / "c19_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(f"\nresults: {results}   elapsed {time.perf_counter() - started:.1f}s   peak memory {peak_rss_gb():.2f} GB")
    print("\n== Result")
    if failures:
        print("SMOKE FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("SMOKE PASSED")
    return 0


def load_registry_groups(gmap: grp.GroupMap) -> dict[str, str]:
    """feature -> reason group for every feature the committed registry keeps (the extractor sometimes names a
    feature where a group belongs; the map, not the extractor, decides which group that is)."""
    import csv
    path = repo_root() / "results" / "c07" / "feature_registry.csv"
    if not path.is_file():
        return {}
    with path.open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "kept"]
    registry = {r["feature"]: r for r in rows}
    a = grp.assign(gmap, list(registry), registry, fallback="application_details")
    return dict(zip(a.features, a.feature_group))


def score_extractor(provider, letters, gmap, levers, feature_group, name, tokens, failures) -> dict:
    t0 = time.perf_counter()
    per_type = {t: {"gold": 0, "pred": 0, "matched": 0} for t in TYPES}
    tot_g = tot_p = tot_m = repaired = retried = backed = 0
    rows, failed = [], []
    print(f"\n== Extractor on the {name} letters ({len(letters)} letters, "
          f"{sum(len(g['claims']) for g in letters)} claims)")
    for item in letters:
        try:
            ex = L.extract(provider, item["text"], gmap, levers, item["shown"], feature_group)
        except StructuredOutputError as exc:
            failures.append(f"{name} {item['id']}: extraction did not parse ({str(exc)[:120]})")
            continue
        except QuotaExhausted as exc:
            # every attempt failed: out of quota, or the provider unavailable (503) or empty. Count it and go on;
            # the cache keeps every call that succeeded, so a rerun only repeats the failed ones.
            failed.append(f"{item['id']}: {why(exc)}")
            print(f"  {item['id']:<36} NOT EXTRACTED: {why(exc)}")
            continue
        tokens["extraction"].append(usage(ex.response))
        repaired += sum(not n.startswith("re-asked") for n in ex.normalised)
        retried += ex.retried
        backed += ex.fallback
        m, missed, spurious = L.match_claims(ex.letter.claims, item["claims"])
        tot_g, tot_p, tot_m = tot_g + len(item["claims"]), tot_p + len(ex.letter.claims), tot_m + m
        for t in TYPES:
            g_t = [c for c in item["claims"] if c.type == t]
            p_t = [c for c in ex.letter.claims if c.type == t]
            per_type[t]["gold"] += len(g_t)
            per_type[t]["pred"] += len(p_t)
            per_type[t]["matched"] += L.match_claims(p_t, g_t)[0]
        rows.append({"letter": item["id"], "gold": len(item["claims"]), "extracted": len(ex.letter.claims),
                     "matched": m, "missed": [show(c) for c in missed], "spurious": [show(c) for c in spurious],
                     "rejected": ex.rejected, "repaired": ex.normalised})
        flag = "" if not (missed or spurious or ex.rejected) else "   <-"
        print(f"  {item['id']:<36} gold {len(item['claims']):>2}  extracted {len(ex.letter.claims):>2}  matched {m:>2}{flag}")
        for c in missed:
            print(f"      missed   {show(c)}")
        for c in spurious:
            print(f"      spurious {show(c)}")
        for r in ex.rejected:
            print(f"      invalid  {r}")
        for note in ex.normalised:
            print(f"      repaired {note}")
    if failed:
        failures.append(f"{len(failed)} of the {name} letters could not be extracted (provider unavailable or out "
                        "of quota); rerun to complete them")
    recall, precision = tot_m / max(tot_g, 1), tot_m / max(tot_p, 1)
    print(f"  claims: recall {recall:.1%}, precision {precision:.1%} ({tot_m} of {tot_g} gold, {tot_p} extracted; "
          f"{repaired} items repaired by the fixed rules; {retried} letters re-asked after an unusable reply, "
          f"{backed} of them read by the fallback extractor; "
          f"{time.perf_counter() - t0:.0f}s)")
    for t, s in per_type.items():
        if s["gold"] or s["pred"]:
            print(f"    {t:<14} gold {s['gold']:>2}  extracted {s['pred']:>2}  matched {s['matched']:>2}")
    return {"letters": len(letters), "not_extracted": failed, "claims": tot_g, "extracted": tot_p, "matched": tot_m, "recall": recall,
            "precision": precision, "repaired_items": repaired, "letters_re_asked": retried, "letters_read_by_fallback": backed, "by_type": per_type, "by_letter": rows}


def why(exc: Exception) -> str:
    """The provider's reason, short: quota, 503 high demand, or an empty response."""
    text = str(exc)
    if "UNAVAILABLE" in text or "high demand" in text:
        return "provider unavailable (503, high demand)"
    if "empty response" in text:
        return "empty response"
    if "tokens used today" in text or "requests used today" in text:
        return "daily quota exhausted"
    return text[-100:]


def usage(resp) -> tuple[int, int, bool]:
    return (resp.prompt_tokens, resp.completion_tokens, resp.from_cache) if resp else (0, 0, False)


def show(c: Claim) -> str:
    return json.dumps(c.model_dump(exclude_none=True, exclude_defaults=False))


def read_definitions(path: Path) -> dict[str, str]:
    if not path or not path.is_file():
        return {}
    from fcr.data.loader import read_feature_definitions
    return read_feature_definitions(path)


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


class OfflineBackend:
    """Deterministic stand-in for both providers: gold letters extract to their labels, other letters to the
    reason groups whose customer labels they quote; letters are built from the E1 reasons or a fixed E0 sentence."""

    def __init__(self, name: str, gold: list[dict], gmap: grp.GroupMap) -> None:
        self.name, self.gmap = name, gmap
        self.gold = {g["text"].strip(): g["claims"] for g in gold}

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        if "extract" in system:
            letter = user.split("<<<", 1)[1].rsplit(">>>", 1)[0].strip()
            claims = self.gold.get(letter)
            if claims is None:
                claims = [Claim(type="factor", group=g.id) for g in self.gmap.groups if g.customer_label in letter]
            dumped = [c.model_dump(exclude_none=True) for c in claims]
            for d in dumped:
                if d["type"] != "recourse":
                    d.pop("wording", None)
            text = json.dumps({"claims": dumped})
        else:
            labels = re.findall(r"^\d+\. (.+?) \(", user, flags=re.M)
            text = ("We cannot approve your application. The reasons were: " + "; ".join(labels) + "."
                    if labels else "We cannot approve your application because of your payment history.")
        return text, len(user) // 4, len(text) // 4


def offline_provider(cfg, gold: list[dict]) -> LLMProvider:
    tmp = Path(tempfile.mkdtemp(prefix="fcr_c19_offline_"))
    fake = OfflineBackend("fake", gold, grp.GroupMap.load())
    # no limits: the fake has no quota, and the live ledger is never touched
    from fcr.llm.rate_limit import ModelLimits
    unlimited = {m.model: ModelLimits() for chain in cfg.llm.roles.values() for m in chain}
    return LLMProvider(cfg.llm, backends={"groq": fake, "gemini": fake, "deepinfra": fake}, ledger=QuotaLedger(tmp / "ledger.json", unlimited),
                       cache=PromptCache(tmp / "cache", enabled=False))


if __name__ == "__main__":
    sys.exit(main())
