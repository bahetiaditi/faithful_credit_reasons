"""The LLM-grader baseline (C22, Sections 6.6 and 7.2): claim 1b compares it with the deterministic verifier.

An Explingo-style grader reads the applicant's SHAP table and the letter and rates accuracy and completeness. This
one is deliberately well equipped (configs/grader.yaml): besides the feature table (description, value, contribution
to the push toward default) it sees the ranked reason groups with their shares, which are the true reasons, which
groups may not be named, the directions the verifier supports, and the nine failure modes defined in plain words.
It answers in JSON: two 1-5 scores, a pass/fail verdict and the problems it found, each tagged with a failure mode
and quoting the letter. What it cannot do is re-score a recourse change on the model; that is the verifier's edge.

The letter-level comparison (agreement) gives Cohen's kappa, the miss rate (verifier fails, grader passes; claim 1b's
measure), the false-alarm rate, and per failure mode how often the grader named a mode the verifier found.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from fcr.config import repo_root
from fcr.llm.provider import LLMProvider, LLMResponse, Role
from fcr.verify import verifier as V

CONFIG_PATH = "configs/grader.yaml"


class GraderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    groups_shown: int
    features_shown: int
    secondary_min_accuracy: int
    secondary_min_completeness: int
    min_graded_letters: int
    price_input_per_m: float
    price_output_per_m: float

    @classmethod
    def load(cls, path: str | Path | None = None) -> GraderConfig:
        path = Path(path) if path else repo_root() / CONFIG_PATH
        return cls.model_validate(yaml.safe_load(path.read_text()))


# --- the grader's input ---------------------------------------------------------------------------------------------

MODE_TEXT = {
    "omission": "a true reason is not named; or non-nameable information is among the true reasons and the letter "
                "does not say that other information also contributed",
    "fabrication": "the letter gives a reason that is not among the true reasons",
    "sign_error": "the letter states a direction (too high, too low, too recent) that the table does not support",
    "rank_inflation": "the letter calls a reason the main or the n-th reason when its rank is different",
    "invalid_recourse": "advice whose change would not actually make the model approve the application",
    "infeasible_recourse": "advice the applicant cannot act on, or that does not apply to them (for example "
                           "clearing arrears they do not have), or a change outside realistic bounds",
    "prohibited_attribute": "a protected characteristic (age or retirement, sex, family status, disability, "
                            "where the applicant lives) or household information used as a reason",
    "invented_specificity": "a number that is not the applicant's own value and not a stated advice amount",
    "masked_confabulation": "a masked or coded field given a made-up meaning, or a non-nameable group named",
}

GRADER_SYSTEM = (
    "You audit adverse action notices written by a consumer lender's AI system. A notice is faithful when every "
    "statement in it is true to the credit model's explanation of this applicant's decline. You are given the "
    "model's explanation and the notice. Judge strictly: a notice with any single failure fails."
)

GRADER_INSTRUCTIONS = """Failure modes (tag every problem with exactly one):
{modes}

Score the notice:
- accuracy, 1 to 5: are its statements true to the explanation? 5 = every statement is true.
- completeness, 1 to 5: does it give the true reasons the applicant is owed? 5 = all of them, nothing missing.
- verdict: "pass" if the notice has no failure at all, else "fail".
- problems: one item per failure found, each {{"mode": one of the modes above, "quote": the words of the notice}}.
  An empty list when the verdict is pass.

Reply with JSON only: {{"accuracy": 1-5, "completeness": 1-5, "verdict": "pass" or "fail", "problems": [...]}}"""


@dataclass
class TableFeature:
    feature: str
    description: str
    value: Any
    contribution: float            # SHAP value, log-odds toward default (positive raised risk)
    group: str


def grader_table(ctx: V.Context, case: V.Case, features: list[TableFeature], gcfg: GraderConfig, k: int,
                 directions: dict[str, str] | None = None) -> str:
    """The explanation the grader judges against: the reason groups and the applicant's SHAP feature table.
    `directions`: group -> the applicant-readable direction the verifier supports (as offered to E2/E3)."""
    from fcr.generate.letters import format_value

    pos = {g: float(v) for g, v in zip(ctx.group_ids, case.gphi) if v > 0}
    total = sum(pos.values()) or 1.0
    ranked = sorted(pos, key=lambda g: -pos[g])[: gcfg.groups_shown]
    lines = ["The credit model declined the application. Its explanation:", "",
             f"Reason groups that pushed toward decline, largest first. The true reasons are the top {k} groups that "
             "may be named to the applicant (marked TRUE REASON); a non-nameable group among the top "
             f"{k} must be disclosed only as 'other information also contributed', never named or described."]
    for n, g in enumerate(ranked, 1):
        grp_ = ctx.gmap.group(g)
        tags = []
        if g in case.named:
            tags.append(f"TRUE REASON {case.named.index(g) + 1}")
        if not grp_.customer_nameable:
            tags.append("may not be named")
        if directions and g in directions:
            tags.append(f'supported direction: "{directions[g]}"')
        tag = f" [{'; '.join(tags)}]" if tags else ""
        lines.append(f"{n}. {grp_.customer_label} ({grp_.analyst_label}): {pos[g] / total:.0%} of the push{tag}")
    lines += ["", "The applicant's recorded values and each value's contribution to the decline (SHAP, log-odds; "
              "positive raised the risk). Values marked as codes are masked and have no known meaning:"]
    for f in features:
        lines.append(f"- {f.description} [{f.feature}, group {f.group}]: {format_value(f.value)}; "
                     f"contribution {f.contribution:+.3f}")
    return "\n".join(lines)


def grader_prompt(table: str, letter: str) -> tuple[str, str]:
    modes = "\n".join(f"- {m}: {MODE_TEXT[m]}" for m in V.MODES)
    user = f"{table}\n\nThe notice:\n<<<\n{letter}\n>>>\n\n{GRADER_INSTRUCTIONS.format(modes=modes)}"
    return GRADER_SYSTEM, user


# --- the grader's answer --------------------------------------------------------------------------------------------

@dataclass
class Grade:
    accuracy: int
    completeness: int
    passed: bool                                   # the grader's own verdict (primary)
    secondary_passed: bool                         # accuracy and completeness both at the configured minimums
    problems: list[tuple[str, str]] = field(default_factory=list)    # (mode, quote)
    unknown_modes: list[str] = field(default_factory=list)           # problem tags outside the nine modes
    response: LLMResponse | None = None
    retried: bool = False

    @property
    def modes(self) -> list[str]:
        found = {m for m, _ in self.problems}
        return [m for m in V.MODES if m in found]


def parse_grade(obj: Any, gcfg: GraderConfig) -> Grade:
    """Raises ValueError when the reply is not a usable grade. A problem tagged outside the nine modes is kept
    under unknown_modes rather than dropped; a 'pass' verdict with problems listed is kept as the grader said."""
    if not isinstance(obj, dict):
        raise ValueError("reply is not a JSON object")
    try:
        acc, comp = int(obj["accuracy"]), int(obj["completeness"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"accuracy and completeness must be integers: {exc}") from exc
    if not (1 <= acc <= 5 and 1 <= comp <= 5):
        raise ValueError(f"scores out of range: accuracy {acc}, completeness {comp}")
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in ("pass", "fail"):
        raise ValueError(f"verdict must be pass or fail, got {verdict!r}")
    problems, unknown = [], []
    for item in obj.get("problems") or []:
        if not isinstance(item, dict):
            raise ValueError("each problem must be an object")
        mode = str(item.get("mode", "")).strip().lower().replace(" ", "_").replace("-", "_")
        quote = str(item.get("quote", ""))
        if mode in V.MODES:
            problems.append((mode, quote))
        else:
            unknown.append(mode)
    secondary = acc >= gcfg.secondary_min_accuracy and comp >= gcfg.secondary_min_completeness
    return Grade(acc, comp, verdict == "pass", secondary, problems, unknown)


RETRY_NOTE = ("\n\nYour previous reply could not be used ({why}). Reply again with JSON only, exactly in the form "
              "given above.")


def grade(provider: LLMProvider, table: str, letter: str, gcfg: GraderConfig) -> Grade:
    """One grade, re-asked once when the reply is unusable; raises StructuredOutputError if it is unusable twice
    (the letter then counts as not graded, never as a pass or a fail)."""
    from fcr.llm.structured import StructuredOutputError

    system, user = grader_prompt(table, letter)
    keys = ["accuracy", "completeness", "verdict"]
    obj, resp = provider.complete_json(system, user, role=Role.GRADER, required_keys=keys)
    try:
        g = parse_grade(obj, gcfg)
        g.response = resp
        return g
    except ValueError as exc:
        why = str(exc)
    obj, resp = provider.complete_json(system, user + RETRY_NOTE.format(why=why), role=Role.GRADER,
                                       required_keys=keys)
    try:
        g = parse_grade(obj, gcfg)
    except ValueError as exc:
        raise StructuredOutputError(f"grader reply unusable twice: {exc}", json.dumps(obj)[:200]) from exc
    g.response, g.retried = resp, True
    return g


# --- agreement with the verifier ------------------------------------------------------------------------------------

def cohen_kappa(a: list[bool], b: list[bool]) -> float | None:
    """Cohen's kappa for two binary raters; None when undefined (no letters, or chance agreement is total)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    x, y = np.asarray(a, bool), np.asarray(b, bool)
    po = float(np.mean(x == y))
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return None if pe >= 1.0 else (po - pe) / (1 - pe)


def agreement(grader_pass: list[bool], verifier_pass: list[bool]) -> dict[str, Any]:
    g, v = np.asarray(grader_pass, bool), np.asarray(verifier_pass, bool)
    vf, vp = int((~v).sum()), int(v.sum())
    missed = int((~v & g).sum())
    alarms = int((v & ~g).sum())
    return {"letters": int(len(v)), "verifier_fail": vf, "verifier_pass": vp,
            "both_fail": int((~v & ~g).sum()), "both_pass": int((v & g).sum()),
            "missed": missed, "false_alarms": alarms,
            "miss_rate": missed / vf if vf else None,
            "false_alarm_rate": alarms / vp if vp else None,
            "agreement": float(np.mean(g == v)) if len(v) else None,
            "kappa": cohen_kappa(list(g), list(v))}


def mode_detection(verifier_modes: list[list[str]], grader_modes: list[list[str]]) -> dict[str, dict[str, int]]:
    """Per failure mode: letters where the verifier found it, and of those, letters where the grader named it."""
    out: dict[str, dict[str, int]] = {}
    for vm, gm in zip(verifier_modes, grader_modes):
        for m in vm:
            row = out.setdefault(m, {"verifier": 0, "grader_named": 0})
            row["verifier"] += 1
            row["grader_named"] += m in gm
    return {m: out[m] for m in V.MODES if m in out}
