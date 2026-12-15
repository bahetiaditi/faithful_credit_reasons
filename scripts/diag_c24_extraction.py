"""C24.2 diagnostic: why the pinned extractor (Gemma) could not read letters the fallback (Qwen) then read.

    FCR_MODELS_DIR=... python scripts/diag_c24_extraction.py

Reads data/c24/records.jsonl and, for every final letter the fallback extractor read, rebuilds the exact extraction
prompt and prints Gemma's cached first reply to it (unusable replies are cached; empty ones are not). E0 digits are
masked. Makes no API call. Local only; prints, writes nothing.
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np

from fcr.config import load_config, repo_root
from fcr.generate import devrun
from fcr.generate import letters as L
from fcr.llm.cache import PromptCache
from fcr.llm.provider import LLMProvider, Role
from fcr.models.runs import open_final


def main() -> int:
    path = repo_root() / "data" / "c24" / "records.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    hit = [r for r in records if r["final"].get("fallback_extractor")]
    print(f"{len(records)} records; {len(hit)} read by the fallback extractor; "
          f"{sum(r['final'].get('re_asked', False) for r in records)} re-asked")
    for c in ("E0", "E1", "E2", "E3"):
        d = [r for r in records if r["condition"] == c]
        print(f"  {c}: {len(d)} letters, {sum(r['final'].get('fallback_extractor', False) for r in d)} by fallback, "
              f"mean words {np.mean([r['words'] for r in d]) if d else 0:.0f}")
    if not hit:
        return 0
    cfg = load_config()
    fr = open_final(cfg, "local")
    run = fr.run
    ids = fr.sample_ids.to_frame("case_id")
    dev = devrun.build(run, cfg, run.train.join(ids, on="case_id", how="semi").sort("case_id"),
                       fr.test.join(ids, on="case_id", how="semi").sort("case_id"))
    if dev.fitted_here:
        print("saved models not found: set FCR_MODELS_DIR")
        return 1
    provider = LLMProvider(cfg.llm)
    spec = provider.chains[Role.EXTRACTION][0]
    gcfg = L.GenerationConfig.load()
    features = run.table.features
    definitions = {}
    dpath = repo_root() / "data" / "feature_definitions.csv"
    if dpath.is_file():
        from fcr.data.loader import read_feature_definitions
        definitions = read_feature_definitions(dpath)
    gain = dev.model.booster.feature_importance(importance_type="gain")
    top = [features[j] for j in np.argsort(-gain)[: gcfg.e0_features]]
    pos = {int(c): i for i, c in enumerate(dev.es.rows["case_id"].to_list())}
    levers = list(dev.ctx.levers.values())
    for r in hit:
        shown = []
        if r["condition"] == "E0":
            row = dev.es.rows.row(pos[r["case_id"]], named=True)
            shown = [L.ShownFeature(f, L.describe_feature(f, run.registry[f], definitions), row.get(f)) for f in top]
        system, user = L.extraction_prompt(r["letter"], dev.ctx.gmap, levers, shown)
        key = PromptCache.make_key(model=spec.model, system=system, user=user, temperature=cfg.llm.default_temperature,
                                   max_output_tokens=spec.max_output_tokens, json_mode=spec.supports_json_mode)
        cached = provider.cache.get(key)
        mask = (lambda s: re.sub(r"\d", "#", s)) if r["condition"] == "E0" else (lambda s: s)
        print(f"\n--- {r['condition']} applicant {r['applicant']} ({r['words']} words)")
        print(f"  notes: {r['final'].get('repairs', [])[:3]}")
        if cached is None:
            print("  Gemma's first reply is not cached (an empty reply, or a different prompt)")
        else:
            text = cached.text
            print(f"  Gemma's first reply: {len(text)} characters, {cached.completion_tokens} completion tokens")
            print("  head: " + mask(text[:300]).replace("\n", " "))
            print("  tail: " + mask(text[-200:]).replace("\n", " "))
    return 0


if __name__ == "__main__":
    sys.exit(main())
