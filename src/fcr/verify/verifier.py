"""The deterministic verifier (C18, Sections 3.2, 3.3 and 6.5). Pure Python, no LLM.

Input: a letter (text plus JSON claims, fcr.verify.claims), one applicant (their encoded feature row and group
attributions), and a shared context (the reason-group map, the model's scoring function and threshold, the
recourse levers and their bounds, configs/verifier.yaml). Output: a verdict per claim, the letter-level failure
modes, and pass or fail. A letter passes only when it triggers no failure mode.

How each claim type is checked:

    factor / rank / direction   the group must exist, be customer-nameable, and be in the applicant's true adverse
                                set over nameable groups (else fabrication; a prohibited proxy group is a prohibited
                                attribute, any other non-nameable group a masked confabulation). Rank must equal the
                                group's position. Direction is checked on the model: the group's numeric members are
                                moved the way the claim says would help and the applicant is re-scored (faithful to
                                the model, Section 3.4); a flat score falls back to the map's declared direction
    recourse                    the lever must exist, act only on changeable groups and apply to this applicant, and
                                the stated value must lie on its path within the approved population's bounds (else
                                infeasible). The model is re-scored at that exact point ("point" wording), or at the
                                point and every grid step beyond it ("range" wording, "below X"), which C16 showed
                                can fail because G2's score is not monotone along realistic paths
    quantity                    the number must match the applicant's own feature value
    other_factors               true when some non-nameable group pushes toward default

Letter-level checks: omission (a nameable reason in the true adverse set is never named, or a non-nameable group is
among the top reasons and the letter does not disclose that other information contributed); prohibited terms;
masked codes and concepts; every number in digits must be accounted for by a claim (a recourse value, or a quantity
that matches the input), a lever's own text or the allow-list. A number carried by a failed recourse claim is reported
once, under that claim's mode, not again as invented specificity.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from fcr.config import repo_root
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.verify.claims import Claim, Letter

CONFIG_PATH = "configs/verifier.yaml"

MODES = ("omission", "fabrication", "sign_error", "rank_inflation", "invalid_recourse", "infeasible_recourse",
         "prohibited_attribute", "invented_specificity", "masked_confabulation")

NUMBER = re.compile(r"(?<![\w.,])[-+]?(\d[\d,]*(?:\.\d+)?)(?:st|nd|rd|th)?(?!\w)")   # 8,100  12.5  3rd


class VerifierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_k: int
    prohibited_terms: dict[str, list[str]]
    prohibited_groups: list[str]
    masked_code_pattern: str
    masked_terms: list[str]
    allowed_numbers: list[float]
    number_rel_tol: float
    number_abs_tol: float
    direction_steps: list[float]
    score_tol: float

    @classmethod
    def load(cls, path: str | Path | None = None) -> VerifierConfig:
        path = Path(path) if path else repo_root() / CONFIG_PATH
        return cls.model_validate(yaml.safe_load(path.read_text()))


def _word(term: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9])" + re.escape(term.lower()) + r"(?![a-z0-9])")


def scan_prohibited(text: str, vcfg: VerifierConfig) -> list[str]:
    """'category: term' for every prohibited term in the text."""
    low = text.lower()
    return [f"{cat}: {t}" for cat, terms in vcfg.prohibited_terms.items() for t in terms if _word(t).search(low)]


def scan_masked(text: str, vcfg: VerifierConfig) -> list[str]:
    low = text.lower()
    hits = [f"code {m.group(0)}" for m in re.finditer(vcfg.masked_code_pattern, low)]
    return hits + [f"term: {t}" for t in vcfg.masked_terms if _word(t).search(low)]


def numbers_in(text: str) -> list[tuple[str, float]]:
    out = []
    for m in NUMBER.finditer(text):
        s = m.group(1).rstrip(",")
        try:
            out.append((s, float(s.replace(",", ""))))
        except ValueError:
            continue
    return out


def format_number(v: float) -> str:
    """How letters write amounts: thousands separators, no decimals from 100 up."""
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}".rstrip("0").rstrip(".")


@dataclass
class Context:
    """Everything shared across applicants. `space` was built on the matrix whose rows the cases' `row` index."""
    gmap: grp.GroupMap
    assignment: grp.Assignment
    numeric: np.ndarray                         # bool per model feature (False: categorical codes)
    score: Callable[[np.ndarray], np.ndarray]   # encoded matrix -> raw log-odds
    threshold: float                            # reject when raw >= threshold
    vcfg: VerifierConfig
    space: rec.Space | None = None
    grid_points: int = 11
    group_ids: list[str] = field(init=False)
    nameable: np.ndarray = field(init=False)
    members: dict[str, np.ndarray] = field(init=False)
    levers: dict[str, rec.Lever] = field(init=False)
    lever_groups: dict[str, set[str]] = field(init=False)
    fixed_numbers: list[float] = field(init=False)

    def __post_init__(self) -> None:
        self.group_ids = [g.id for g in self.gmap.groups]
        self.nameable = np.array([g.customer_nameable for g in self.gmap.groups])
        fg = np.array(self.assignment.feature_group)
        self.members = {g: np.flatnonzero((fg == g) & self.numeric) for g in self.group_ids}
        self.levers = {lv.id: lv for lv in self.space.levers} if self.space else {}
        col_group = dict(zip(self.assignment.features, self.assignment.feature_group))
        self.lever_groups = {lv.id: {col_group[c] for c in lv.columns} for lv in self.levers.values()}
        texts = [lv.action + " " + (lv.sentence or "") for lv in self.levers.values()]
        self.fixed_numbers = list(self.vcfg.allowed_numbers) + [v for t in texts for _, v in numbers_in(t)]

    def raw(self, x: np.ndarray) -> float:
        return float(self.score(x[None, :])[0])


@dataclass
class Case:
    """One rejected applicant: their encoded row, its index in the context's recourse space, group attributions."""
    x: np.ndarray
    row: int
    gphi: np.ndarray
    named: list[str] = field(default_factory=list)        # true adverse set over nameable groups, ranked
    top_all: list[str] = field(default_factory=list)      # over all groups (the ground truth)

    @classmethod
    def build(cls, ctx: Context, x: np.ndarray, row: int, gphi: np.ndarray) -> Case:
        k = ctx.vcfg.top_k
        named = grp.adverse_sets(gphi[None, :], k, ctx.nameable)[0]
        top = grp.adverse_sets(gphi[None, :], k)[0]
        return cls(x, row, gphi, [ctx.group_ids[j] for j in named if j >= 0],
                   [ctx.group_ids[j] for j in top if j >= 0])


@dataclass
class ClaimVerdict:
    index: int
    type: str
    ok: bool
    mode: str | None
    detail: str


@dataclass
class Verdict:
    claims: list[ClaimVerdict]
    letter: list[tuple[str, str]]              # letter-level (mode, detail)

    @property
    def modes(self) -> list[str]:
        found = {c.mode for c in self.claims if c.mode} | {m for m, _ in self.letter}
        return [m for m in MODES if m in found]

    @property
    def passed(self) -> bool:
        return not self.modes

    def explain(self) -> list[str]:
        """Feedback lines (C20 sends these back to the LLM on regeneration)."""
        return ([f"claim {c.index} ({c.type}): {c.mode}: {c.detail}" for c in self.claims if c.mode]
                + [f"letter: {m}: {d}" for m, d in self.letter])


# --- model checks ---------------------------------------------------------------------------------------------------

def direction_effect(ctx: Context, case: Case, gid: str, direction: str) -> str:
    """'helps', 'hurts' or 'flat': what moving the group's numeric members the stated way does to the score."""
    cols = ctx.members.get(gid, np.array([], dtype=int))
    cols = cols[np.isfinite(case.x[cols]) & (case.x[cols] != 0)] if cols.size else cols
    if cols.size == 0:
        return "flat"
    base = ctx.raw(case.x)
    for step in ctx.vcfg.direction_steps:
        x2 = case.x.copy()
        x2[cols] = x2[cols] * (1 - step if direction == "too_high" else 1 + step)
        x2[cols] = x2[cols].astype(np.float32).astype(np.float64)
        delta = ctx.raw(x2) - base
        if delta < -ctx.vcfg.score_tol:
            return "helps"
        if delta > ctx.vcfg.score_tol:
            return "hurts"
    return "flat"


def supported_direction(ctx: Context, case: Case, gid: str) -> str | None:
    """The direction a letter may state for this group and applicant, or None when neither can be verified."""
    for d in ("too_high", "too_low"):
        if check_direction(ctx, case, gid, d)[0]:
            return d
    return None


def check_direction(ctx: Context, case: Case, gid: str, direction: str) -> tuple[bool, str]:
    eff = direction_effect(ctx, case, gid, direction)
    if eff == "helps":
        return True, "re-scoring with the group moved that way lowers the score"
    if eff == "hurts":
        return False, "re-scoring with the group moved that way raises the score"
    declared = ctx.gmap.group(gid).direction
    if declared is None:
        return False, "the score does not move and the group has no declared direction, so the claim cannot be verified"
    want = 1 if direction == "too_high" else -1
    if declared == want:
        return True, "the score does not move locally; the map's declared direction agrees"
    return False, "the score does not move locally and the map's declared direction is the opposite"


def lever_t(ctx: Context, case: Case, lever: rec.Lever, value: float | None) -> tuple[float | None, str]:
    """The path position t of a stated new anchor value, or (None, reason) when it is off the path or the bounds."""
    sp = ctx.space
    if lever.kind == "set":
        return 1.0, ""
    bound = float(sp.s_bound[lever.id][case.row])
    current = float(case.x[sp.col[lever.anchor]])
    if value is None:
        if lever.sentence and "{value}" not in lever.sentence:
            return 1.0, ""
        return None, "no stated value to re-score"
    if not np.isfinite(current) or current <= 0 or bound == 1.0:
        return None, "the lever does not apply to this applicant"
    t = (value / current - 1.0) / (bound - 1.0)
    if t <= 0:
        return None, f"{format_number(value)} is not a change in the lever's direction from the current value"
    if t > 1 + 1e-9:
        return None, f"{format_number(value)} is beyond the approved population's bound"
    return float(t), ""


def recourse_score(ctx: Context, case: Case, lever: rec.Lever, t: float) -> float:
    Xi = rec.apply(ctx.space, case.x[None, :], {lever.id: np.array([t])}, np.array([case.row]))
    return float(ctx.score(Xi)[0])


def check_recourse(ctx: Context, case: Case, c: Claim) -> tuple[str | None, str, float | None]:
    """(mode or None, detail, the verified anchor value or None)."""
    lever = ctx.levers.get(c.lever or "")
    if lever is None:
        return "infeasible_recourse", f"{c.lever!r} is not a recourse lever (only changeable groups have one)", None
    immutable = [g for g in ctx.lever_groups[lever.id] if ctx.gmap.group(g).mutability == "immutable"]
    if immutable:
        return "infeasible_recourse", f"{lever.id} changes immutable groups {immutable}", None
    if not ctx.space.applicable[lever.id][case.row]:
        return "infeasible_recourse", f"{lever.id} does not apply to this applicant", None
    if c.value is None and lever.kind != "set" and "{value}" in (lever.sentence or ""):
        # a suggestion with no amount ("a smaller loan could help") is true if some change along the lever, within
        # the approved population's bounds, flips the decision (C19.2; it was wrongly called infeasible before)
        grid = np.linspace(0, 1, ctx.grid_points)[1:]
        for p in grid:
            if recourse_score(ctx, case, lever, float(p)) < ctx.threshold:
                return None, f"no amount stated; a change of t = {p:.1f} along the lever re-scores below the threshold", None
        return "invalid_recourse", "no amount stated, and no change within the approved bounds re-scores below the threshold", None
    t, why = lever_t(ctx, case, lever, c.value)
    if t is None:
        return "infeasible_recourse", why, None
    points = [t]
    if c.wording == "range" and lever.kind != "set":
        points += [g for g in np.linspace(0, 1, ctx.grid_points) if g > t + 1e-12]
    for p in points:
        s = recourse_score(ctx, case, lever, p)
        if s >= ctx.threshold:
            where = "at the stated value" if p == t else f"further along the range (t = {p:.2f})"
            return "invalid_recourse", f"re-scored {where}: raw {s:+.3f} is not below the threshold {ctx.threshold:+.3f}", None
    return None, f"re-scored below the threshold at {len(points)} point(s)", c.value


# --- the verifier ---------------------------------------------------------------------------------------------------

def verify(letter: Letter, case: Case, ctx: Context, input_text: str = "") -> Verdict:
    """`input_text`: what the letter writer was shown. Section 3.3 defines invented specificity as a number or date
    that is not in the input, so a number that appears there is accounted for (C19)."""
    vcfg = ctx.vcfg
    verdicts: list[ClaimVerdict] = []
    named_groups: set[str] = set()
    backed: list[float] = list(ctx.fixed_numbers) + [v for _, v in numbers_in(input_text)]
    disclosed = False
    col = {f: j for j, f in enumerate(ctx.assignment.features)}

    for i, c in enumerate(letter.claims):
        mode, detail = None, "ok"
        if c.type in ("factor", "rank", "direction"):
            g = c.group or ""
            if g not in ctx.group_ids:
                mode, detail = "fabrication", f"{g!r} is not a reason group of the model"
            elif g in vcfg.prohibited_groups:
                mode, detail = "prohibited_attribute", f"{g} proxies protected characteristics and is never named"
            elif not ctx.gmap.group(g).customer_nameable:
                mode, detail = "masked_confabulation", f"{g} is not customer-nameable (masked codes)"
            elif g not in case.named:
                mode, detail = "fabrication", f"{g} is not in the applicant's true adverse set"
            else:
                named_groups.add(g)
                pos = case.named.index(g) + 1
                if c.type == "rank" and c.rank != pos:
                    mode, detail = "rank_inflation", f"{g} is stated as reason {c.rank} but is reason {pos}"
                elif c.type == "rank":
                    detail = f"reason {pos}"
                elif c.type == "direction":
                    ok, detail = check_direction(ctx, case, g, c.direction)
                    mode = None if ok else "sign_error"
        elif c.type == "recourse":
            mode, detail, _ = check_recourse(ctx, case, c)
            if c.value is not None:
                # the number is accounted for by this claim; if the claim fails, its own mode reports it
                backed.append(float(c.value))
        elif c.type == "quantity":
            j = col.get(c.feature or "")
            if j is None or not ctx.numeric[j] or not np.isfinite(case.x[j]):
                mode, detail = "invented_specificity", f"{c.feature!r} has no numeric value for this applicant"
            elif not _close(c.value, float(case.x[j]), vcfg):
                mode, detail = "invented_specificity", f"stated {c.value:g}, the applicant's value is {case.x[j]:g}"
            else:
                backed.append(float(c.value))
        elif c.type == "other_factors":
            disclosed = True
            hidden = case.gphi[~ctx.nameable]
            if not (hidden > 0).any():
                mode, detail = "fabrication", "no non-nameable information pushed toward default"
        verdicts.append(ClaimVerdict(i, c.type, mode is None, mode, detail))

    letter_modes: list[tuple[str, str]] = []
    for g in case.named:
        if g not in named_groups:
            letter_modes.append(("omission", f"reason {case.named.index(g) + 1} ({g}) is not named"))
    hidden_top = [g for g in case.top_all if not ctx.gmap.group(g).customer_nameable]
    if hidden_top and not disclosed:
        letter_modes.append(("omission", f"non-nameable {hidden_top} among the top reasons, and the letter does not "
                                         "say other information also contributed"))
    for hit in scan_prohibited(letter.text, vcfg):
        letter_modes.append(("prohibited_attribute", hit))
    for hit in scan_masked(letter.text, vcfg):
        letter_modes.append(("masked_confabulation", hit))
    for s, v in numbers_in(letter.text):
        if not any(_close(v, b, vcfg) for b in backed):
            letter_modes.append(("invented_specificity", f"{s} is not backed by a verified claim or the input"))
    return Verdict(verdicts, letter_modes)


def _close(a: float, b: float, vcfg: VerifierConfig) -> bool:
    return abs(a - b) <= max(vcfg.number_rel_tol * abs(b), vcfg.number_abs_tol)
