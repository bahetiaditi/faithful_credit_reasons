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
import re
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
    holdout_path: str
    direction_phrases: dict[str, dict[str, str]] = {}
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
                      features: list[ShownFeature],
                      phrases: dict[str, dict[str, str]] | None = None) -> tuple[str, str]:
    """`phrases`: configs/generation.yaml direction_phrases (C20.3). They tell the extractor what too_high and
    too_low mean for each group, in the same words the grounded writer is given ("too recent" is too_low for
    recent_delinquency: too few days since the missed payment)."""
    if phrases is None:
        phrases = GenerationConfig.load().direction_phrases
    groups = "\n".join(f"- {g.id}: {g.customer_label} ({g.analyst_label})" for g in gmap.groups)
    directions = "\n".join(f"- {g}: " + "; ".join(f'{d} means "{w}"' for d, w in ws.items())
                           for g, ws in phrases.items()) or "(none)"
    lev = "\n".join(f"- {lv.id}: {lv.action}. Example: \"{(lv.sentence or lv.action).format(value='X')}\""
                    for lv in levers)
    feats = "\n".join(f"- {s.feature}: {s.description}" for s in features) or "(none)"
    return P.EXTRACT_SYSTEM, P.EXTRACT_INSTRUCTIONS.format(groups=groups, levers=lev, features=feats,
                                                           directions=directions, letter=letter)


@dataclass
class Extraction:
    letter: Letter
    evidence: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)       # items that were not valid claims
    normalised: list[str] = field(default_factory=list)     # items repaired by the fixed rules in parse_claims
    response: LLMResponse | None = None
    retried: bool = False                                   # the first reply was unusable and was re-asked (C20.4)
    fallback: bool = False                                  # read by the fallback extractor (C21.3)


# The keys each claim type takes; anything else the extractor sends is dropped (it fills unused keys with "unknown").
FIELDS = {"factor": {"group"}, "rank": {"group", "rank"}, "direction": {"group", "direction"},
          "recourse": {"lever", "value", "wording"}, "quantity": {"feature", "value"}, "other_factors": set()}
# Deterministic checks on the extractor's own evidence quote (C19.3). A bound word next to a recourse amount makes it
# range wording; a direction claim whose quote has no word of direction is dropped (the prompt forbids inferring one).
BOUND = re.compile(r"\b(under|below|less than|lower than|at most|up to|no more than|not more than|at least|more than|"
                   r"over|above|exceeding|or more|or less|or lower|or higher)\b", re.I)
DIRECTION_WORDS = re.compile(r"\b(too|high|higher|low|lower|enough|insufficient|sufficient|excessive|large|larger|"
                             r"small|smaller|short|shorter|many|few|much|little|exceed\w*|limited|heavy)\b", re.I)
RANK_WORDS = {"main": 1, "primary": 1, "first": 1, "most important": 1, "principal": 1, "second": 2, "third": 3,
              "fourth": 4, "fifth": 5}


def parse_claims(obj: Any, levers: list[rec.Lever] | None = None,
                 feature_group: dict[str, str] | None = None) -> tuple[list[Claim], list[str], list[str], list[str]]:
    """(claims, evidence per claim, rejected items, normalisations) from the extractor's JSON.

    A few fixed, deterministic repairs, each recorded so its rate can be reported: keys a claim type does not take
    are dropped; rank words become numbers ("main" -> 1); a "reason" item becomes a rank or factor claim, plus a
    direction claim when it carries one; a feature id given as a group becomes that feature's reason group (the
    map decides, not the extractor); a lever that takes no value takes no value or range wording either. Two checks
    use the extractor's own evidence quote: a bound word ("under", "at least") makes a recourse amount range wording,
    and a direction claim whose quote states no direction is dropped. Anything still invalid is rejected and
    reported, never guessed."""
    feature_group = feature_group or {}
    takes_value = {lv.id: "{value}" in (lv.sentence or "") for lv in (levers or [])}
    items = obj.get("claims") if isinstance(obj, dict) else obj
    claims, evidence, rejected, notes = [], [], [], []

    def add(item: dict, ev: str) -> None:
        try:
            claims.append(Claim(**item))
            evidence.append(ev)
        except (ValidationError, TypeError) as exc:
            rejected.append(f"{item}: {str(exc).splitlines()[0]}")

    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            rejected.append(repr(item)[:120])
            continue
        item = {k: v for k, v in item.items() if v is not None}
        ev = str(item.pop("evidence", ""))
        t = str(item.get("type", "")).strip().lower()
        if isinstance(item.get("rank"), str):
            word = item["rank"].strip().lower()
            item["rank"] = RANK_WORDS.get(word, int(word) if word.isdigit() else None)
            if item["rank"] is None:
                item.pop("rank")
            else:
                notes.append(f"rank word {word!r} -> {item['rank']}")
        if t == "reason":
            t = "rank" if isinstance(item.get("rank"), int) else "factor"
            notes.append(f"type 'reason' -> {t}")
            if item.get("direction") in ("too_high", "too_low") and item.get("group"):
                add({"type": "direction", "group": item["group"], "direction": item["direction"]}, ev)
                notes.append("direction split from a 'reason' item")
        if t not in FIELDS:
            rejected.append(f"{item}: unknown claim type {t!r}")
            continue
        extra = set(item) - FIELDS[t] - {"type"}
        if extra:
            notes.append(f"{t}: dropped keys {sorted(extra)}")
        item = {"type": t, **{k: v for k, v in item.items() if k in FIELDS[t]}}
        if item.get("group") in feature_group:
            notes.append(f"feature {item['group']} given as a group -> {feature_group[item['group']]}")
            item["group"] = feature_group[item["group"]]
        if t == "direction" and ev and not DIRECTION_WORDS.search(ev):
            notes.append(f"direction on {item.get('group')} dropped: its evidence states no direction")
            continue
        if t == "recourse":
            item.setdefault("wording", "point")
            if item["wording"] == "point" and "value" in item and BOUND.search(ev):
                notes.append(f"recourse {item.get('lever')}: wording point -> range (bound word in the evidence)")
                item["wording"] = "range"
            if takes_value.get(item.get("lever"), True) is False:
                if "value" in item:
                    notes.append(f"recourse {item['lever']}: value {item.pop('value')!r} dropped (lever takes none)")
                if item["wording"] != "point":
                    notes.append(f"recourse {item['lever']}: wording {item['wording']!r} -> point (lever takes none)")
                    item["wording"] = "point"
        if "value" in item:
            try:
                item["value"] = float(str(item["value"]).replace(",", ""))
            except ValueError:
                rejected.append(f"{item}: non-numeric value {item['value']!r}")
                continue
        add(item, ev)
    return claims, evidence, rejected, notes


TEMPERATURE_RETRY = 0.3

RETRY_NOTE = (
    "\n\n---\nYour previous reply was not usable: {why}. Read the letter again and reply with JSON only, in the "
    'form {{"claims": [ ... ]}}, one object per claim the letter makes.'
)


def _claim_list(obj: Any) -> bool:
    return (isinstance(obj, dict) and isinstance(obj.get("claims"), list)
            and all(isinstance(i, dict) for i in obj["claims"]))


def _unusable(obj: Any, letter: str) -> str:
    """Why an extractor reply cannot be taken at face value, or "" (C20.4). Gemma at temperature 0 sometimes falls
    into a repetition loop and returns a bare number (it parsed to -1 four times in one run) or an empty list for a
    letter that plainly gives reasons; taken as read, an empty list would turn into four omissions charged to the
    letter."""
    if not _claim_list(obj):
        return "it was not a list of claim objects"
    if not obj["claims"] and len(letter.split()) >= 25:
        return "it listed no claims, although the letter gives reasons for its decision"
    return ""


def _read(provider: LLMProvider, system: str, user: str, letter: str, fallback: bool) -> tuple[Any, LLMResponse, bool, bool]:
    """Up to three tries with one model: as asked, re-asked with a note, then re-asked at a low temperature.
    Returns (reply, response, re-asked, re-asked warm); raises StructuredOutputError if all three are unusable."""
    from fcr.llm.structured import StructuredOutputError

    kw = {"fallback": True} if fallback else {}
    obj, resp = provider.complete_json(system, user, role=Role.EXTRACTION, repair_truncation=False, **kw)
    why = _unusable(obj, letter)
    if not why:
        return obj, resp, False, False
    obj, resp = provider.complete_json(system, user + RETRY_NOTE.format(why=why), role=Role.EXTRACTION,
                                       repair_truncation=False, **kw)
    why = _unusable(obj, letter)
    if not why or _claim_list(obj):
        return obj, resp, True, False
    # C21: a repetition loop at temperature 0 repeats on the same prompt; one last try at a low temperature
    # breaks it. Recorded in the notes, so its rate is reported with the re-asks.
    obj, resp = provider.complete_json(system, user + RETRY_NOTE.format(why=why), role=Role.EXTRACTION,
                                       repair_truncation=False, temperature=TEMPERATURE_RETRY, **kw)
    why = _unusable(obj, letter)
    if why and not _claim_list(obj):
        raise StructuredOutputError(f"extractor reply unusable three times: {why}", str(obj)[:200])
    return obj, resp, True, True


def extract(provider: LLMProvider, letter: str, gmap: grp.GroupMap, levers: list[rec.Lever],
            features: list[ShownFeature], feature_group: dict[str, str] | None = None) -> Extraction:
    """One extraction, re-asked when the reply is unusable (see _read). If the pinned extractor still cannot read
    the letter and a fallback extractor is pinned (C21.3), the fallback reads it, with the same three tries, and the
    extraction is marked; otherwise StructuredOutputError: the letter counts as not extracted, never as a letter
    with no claims."""
    from fcr.llm.structured import StructuredOutputError

    system, user = extraction_prompt(letter, gmap, levers, features)
    used_fallback = False
    try:
        obj, resp, retried, warm = _read(provider, system, user, letter, fallback=False)
    except StructuredOutputError as exc:
        backup = getattr(provider, "fallback_model", lambda role: None)(Role.EXTRACTION)
        if not backup:
            raise
        why_pinned = str(exc)[:200]
        obj, resp, retried, warm = _read(provider, system, user, letter, fallback=True)
        used_fallback = True
    claims, ev, rejected, notes = parse_claims(obj, levers, feature_group)
    if retried:
        notes = ["re-asked once: the first reply was unusable"] + notes
    if warm:
        notes = [f"re-asked again at temperature {TEMPERATURE_RETRY}: the second reply was unusable too"] + notes
    if used_fallback:
        notes = [f"re-asked: read by the fallback extractor {resp.model} after three unusable replies "
                 f"({why_pinned})"] + notes
    return Extraction(Letter(text=letter, claims=claims), ev, rejected, notes, resp, retried or used_fallback,
                      used_fallback)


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
    if not Path(path).is_absolute():
        path = repo_root() / path
    letters = yaml.safe_load(Path(path).read_text())["letters"]
    for item in letters:
        item["claims"] = [Claim(**c) for c in item["claims"]]
        item["shown"] = [ShownFeature(f["feature"], f["description"]) for f in item.get("features", [])]
    return letters
