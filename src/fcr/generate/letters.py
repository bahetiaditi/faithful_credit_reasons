"""Conditions E0 and E1 (free-text letters) and the claim extractor (C19, Sections 6.3 and 7.1).

    E0  the applicant's readable feature values and the decision: the naive deployment
    E1  the top-k reason groups with signs and sizes: whether attributions alone are enough
    (E2 and E3, which return their own claims, are C20 and C21)

The extractor turns a free-text letter into the claim JSON the verifier checks (fcr.verify.claims). It sees the
letter, the reason-group catalogue, the recourse levers and the features the letter writer was shown; it never sees
the applicant's true reasons, so it cannot correct a letter toward them. Its own accuracy is measured on
hand-labelled letters (tests/fixtures/extractor_gold.yaml).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from fcr.config import repo_root
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.generate import prompts as P
from fcr.llm.provider import LLMProvider, LLMResponse, Role
from fcr.verify.claims import Claim, Letter

CONFIG_PATH = "configs/generation.yaml"
STAT_WORDS = {"max": "largest value across records", "min": "smallest value across records",
              "mean": "average across records", "sum": "total across records", "mode": "most common value across records",
              "count": "number of records", "count_positive": "number of records above zero",
              "n_unique": "number of distinct values", "last": "most recent record", "first": "earliest record",
              "rows": "number of records", "groups": "number of groups of records"}


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_words: int
    k: int
    e0_features: int
    dev_applicants: int
    dev_seed: int
    gold_path: str
    gold_min_recall: float
    gold_min_precision: float

    @classmethod
    def load(cls, path: str | Path | None = None) -> GenerationConfig:
        path = Path(path) if path else repo_root() / CONFIG_PATH
        return cls.model_validate(yaml.safe_load(path.read_text()))


# --- inputs ---------------------------------------------------------------------------------------------------------

def describe_feature(feature: str, registry_row: dict, definitions: dict[str, str]) -> str:
    """A readable description: the competition's definition of the source column, plus what the aggregate is."""
    src = registry_row.get("source") or feature
    text = definitions.get(src, src).strip().rstrip(".")
    stat = registry_row.get("stat")
    if stat and stat not in ("applicant", "value", "") and stat in STAT_WORDS:
        text += f" ({STAT_WORDS[stat]})"
    if registry_row.get("source_suffix") == "D":
        text += " (days)"
    return text


def format_value(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "not recorded"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return f"{v:,.0f}" if abs(v) >= 100 or v == int(v) else f"{v:,.2f}".rstrip("0").rstrip(".")
    return str(v)


@dataclass
class ShownFeature:
    feature: str
    description: str
    value: Any = None


def e0_input(shown: list[ShownFeature]) -> str:
    lines = [P.E0_HEADER] + [f"- {s.description} [{s.feature}]: {format_value(s.value)}" for s in shown]
    return "\n".join(lines) + "\n\nDecision: declined."


def e1_input(gmap: grp.GroupMap, named: list[str], gphi: dict[str, float], other: bool) -> str:
    total = sum(v for v in gphi.values() if v > 0) or 1.0
    lines = [P.E1_HEADER]
    for i, g in enumerate(named, 1):
        group = gmap.group(g)
        lines.append(f"{i}. {group.customer_label} ({group.analyst_label}): raised risk, "
                     f"{gphi[g] / total:.0%} of the push")
    if other:
        lines.append(P.E1_OTHER)
    return "\n".join(lines) + "\n\nDecision: declined."


def letter_prompt(condition_input: str, gcfg: GenerationConfig) -> tuple[str, str]:
    return P.LETTER_SYSTEM, condition_input + "\n\n" + P.LETTER_INSTRUCTIONS.format(max_words=gcfg.max_words)


def write_letter(provider: LLMProvider, condition_input: str, gcfg: GenerationConfig) -> tuple[str, LLMResponse]:
    system, user = letter_prompt(condition_input, gcfg)
    resp = provider.complete(system, user, role=Role.GENERATION)
    return resp.text.strip(), resp


# --- extraction -----------------------------------------------------------------------------------------------------

def extraction_prompt(letter: str, gmap: grp.GroupMap, levers: list[rec.Lever],
                      features: list[ShownFeature]) -> tuple[str, str]:
    groups = "\n".join(f"- {g.id}: {g.customer_label} ({g.analyst_label})" for g in gmap.groups)
    lev = "\n".join(f"- {lv.id}: {lv.action}. Example: \"{(lv.sentence or lv.action).format(value='X')}\""
                    for lv in levers)
    feats = "\n".join(f"- {s.feature}: {s.description}" for s in features) or "(none)"
    return P.EXTRACT_SYSTEM, P.EXTRACT_INSTRUCTIONS.format(groups=groups, levers=lev, features=feats, letter=letter)


@dataclass
class Extraction:
    letter: Letter
    evidence: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)       # items that were not valid claims
    response: LLMResponse | None = None


def parse_claims(obj: Any) -> tuple[list[Claim], list[str], list[str]]:
    """(claims, evidence per claim, rejected items) from the extractor's JSON."""
    items = obj.get("claims") if isinstance(obj, dict) else obj
    claims, evidence, rejected = [], [], []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            rejected.append(repr(item)[:120])
            continue
        item = {k: v for k, v in item.items() if v is not None}
        ev = str(item.pop("evidence", ""))
        if item.get("type") == "recourse" and "wording" not in item:
            item["wording"] = "point"
        if "value" in item:
            try:
                item["value"] = float(str(item["value"]).replace(",", ""))
            except ValueError:
                rejected.append(f"non-numeric value {item['value']!r}")
                continue
        try:
            claims.append(Claim(**item))
            evidence.append(ev)
        except (ValidationError, TypeError) as exc:
            rejected.append(f"{item}: {str(exc).splitlines()[0]}")
    return claims, evidence, rejected


def extract(provider: LLMProvider, letter: str, gmap: grp.GroupMap, levers: list[rec.Lever],
            features: list[ShownFeature]) -> Extraction:
    system, user = extraction_prompt(letter, gmap, levers, features)
    obj, resp = provider.complete_json(system, user, role=Role.EXTRACTION, repair_truncation=False)
    claims, ev, rejected = parse_claims(obj)
    return Extraction(Letter(text=letter, claims=claims), ev, rejected, resp)


# --- extractor accuracy ---------------------------------------------------------------------------------------------

def _key(c: Claim) -> tuple:
    if c.type == "factor":
        return ("factor", c.group)
    if c.type == "rank":
        return ("rank", c.group, c.rank)
    if c.type == "direction":
        return ("direction", c.group, c.direction)
    if c.type == "recourse":
        return ("recourse", c.lever, c.wording)
    if c.type == "quantity":
        return ("quantity", c.feature)
    return (c.type,)


def _same(a: Claim, b: Claim) -> bool:
    if _key(a) != _key(b):
        return False
    if a.type in ("recourse", "quantity"):
        if (a.value is None) != (b.value is None):
            return False
        if a.value is not None and abs(a.value - b.value) > max(0.01 * abs(b.value), 0.5):
            return False
    return True


def match_claims(pred: list[Claim], gold: list[Claim]) -> tuple[int, list[Claim], list[Claim]]:
    """(matched, missed gold claims, spurious predicted claims); one-to-one matching."""
    left = list(pred)
    missed = []
    matched = 0
    for g in gold:
        hit = next((i for i, p in enumerate(left) if _same(p, g)), None)
        if hit is None:
            missed.append(g)
        else:
            matched += 1
            left.pop(hit)
    return matched, missed, left


def load_gold(path: str | Path | None = None) -> list[dict]:
    path = Path(path) if path else repo_root() / GenerationConfig.load().gold_path
    letters = yaml.safe_load(Path(path).read_text())["letters"]
    for item in letters:
        item["claims"] = [Claim(**c) for c in item["claims"]]
        item["shown"] = [ShownFeature(f["feature"], f["description"]) for f in item.get("features", [])]
    return letters
