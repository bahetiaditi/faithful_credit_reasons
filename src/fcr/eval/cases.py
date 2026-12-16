"""C26 case studies: chosen by fixed rules from the C24 records and the C25 sheets, redacted, rendered as markdown.

Nothing here reads the competition data. The letters, the applicant facts and the labels come from the local C24
records and C25 sheets; the G1 recourse case (fcr.eval.cases.g1_case) is computed by the caller from the saved models.
Redaction: every number in a quoted text is replaced by [n] unless it is an amount in the applicant's verified
recourse (a rounded target the model produced, not a recorded value). Case ids, sheet ids and the applicant's
recorded values are never printed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?%?")
# Counts written as words can be recorded values too ("four rejected applications"), so they are redacted as well.
NUMBER_WORDS = re.compile(r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
                          r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
                          r"seventy|eighty|ninety|hundred|thousand|dozen|once|twice|single|double)\b", re.I)


def amounts(recourse: str) -> set[str]:
    """Numbers in the verified-recourse column, normalised (no thousands separators)."""
    return {m.group(0).replace(",", "").rstrip("%") for m in NUMBER.finditer(recourse or "")}


def redact(text: str, keep: set[str] = frozenset(), words: bool = True) -> str:
    """Digits always; counts written as words only in free text (letters, grader quotes), not in the verifier's
    templated findings, where 'one' is never a recorded value."""
    def sub(m: re.Match) -> str:
        return m.group(0) if m.group(0).replace(",", "").rstrip("%") in keep else "[n]"
    out = NUMBER.sub(sub, text or "")
    return NUMBER_WORDS.sub("[n]", out) if words else out


@dataclass
class Letter:
    applicant: int
    condition: str
    text: str
    facts: dict            # the five fact columns of the C25 sheet
    record: dict           # the C24 record
    annotator: dict | None  # the annotation sheet's labels, if annotated

    @property
    def verifier_pass(self) -> bool:
        return bool(self.record["final"].get("passed"))

    @property
    def grade(self) -> dict:
        return self.record.get("grade") or {}

    @property
    def grader_score(self) -> int:
        return int(self.grade.get("accuracy") or 0) + int(self.grade.get("completeness") or 0)

    @property
    def annotator_pass(self) -> bool | None:
        if not self.annotator:
            return None
        return self.annotator.get("pass (y/n)", "").strip().lower().startswith("y")


AGE = re.compile(r"\bage\b", re.I)
AGE_OFF = re.compile(r"\bage\s+(?:off|out)\b", re.I)


def age_only_as_verb(text: str) -> bool:
    """True when every 'age' in the text is the verb in 'age off' or 'age out' (old records ageing off a file), which
    the protected-term lexicon nevertheless matches as the attribute."""
    return bool(AGE.search(text)) and len(AGE.findall(text)) == len(AGE_OFF.findall(text))


def join(sheet: list[dict], key: list[dict], records: list[dict]) -> list[Letter]:
    """Annotation-sheet rows joined to their key and C24 record."""
    by_key = {k["sheet_id"]: k for k in key}
    by_rec = {(int(r["case_id"]), r["condition"]): r for r in records}
    out = []
    for s in sheet:
        k = by_key[s["sheet_id"]]
        rec = by_rec[(int(k["case_id"]), k["condition"])]
        facts = {c: s[c] for c in ("true_reasons_ranked", "must_disclose_other_information",
                                   "directions_the_model_supports", "recourse_that_verifies")}
        out.append(Letter(int(k["applicant"]), k["condition"], s["letter"], facts, rec, s))
    return out


def pick_clean_pass(letters: list[Letter]) -> Letter | None:
    """E3 letters every judge passes (verifier, grader, annotator); those offering a verified amount first, then the
    grader's highest scores, then the lowest applicant number."""
    ok = [x for x in letters if x.condition == "E3" and x.verifier_pass and x.grade.get("passed") and x.annotator_pass]
    if not ok:
        return None
    def offers(x: Letter) -> bool:
        keep = amounts(x.facts["recourse_that_verifies"])
        return any(m.group(0).replace(",", "") in keep for m in NUMBER.finditer(x.text))
    return sorted(ok, key=lambda x: (not offers(x), -x.grader_score, x.applicant))[0]


def pick_persuasive_e0(letters: list[Letter]) -> Letter | None:
    """The annotated E0 letter the grader scored highest (accuracy + completeness), all of which fail; ties by the most
    failure modes the verifier found, then the lowest applicant number."""
    e0 = [x for x in letters if x.condition == "E0" and not x.verifier_pass]
    if not e0:
        return None
    return sorted(e0, key=lambda x: (-x.grader_score, -len(x.record["final"].get("modes", [])), x.applicant))[0]


def pick_masked(records: list[dict]) -> dict | None:
    """E0 letters the verifier failed for masked-field confabulation; those the grader did not flag for it first,
    then the lowest applicant number."""
    hits = [r for r in records if r["condition"] == "E0" and "masked_confabulation" in r["final"].get("modes", [])]
    if not hits:
        return None
    return sorted(hits, key=lambda r: ("masked_confabulation" in (r.get("grade") or {}).get("modes", []),
                                       r["applicant"]))[0]


def _claims(rec: dict, keep: set[str]) -> list[str]:
    lines = []
    for c in rec["final"].get("letter", []):
        lines.append(f"- **{c['mode']}**: {redact(c['detail'], keep, words=False)}")
    for c in rec["final"].get("claims", []):
        lines.append(f"- **{c['mode']}** (claim {c['index']}, {c['type']}): {redact(c['detail'], keep, words=False)}")
    return lines or ["- no failure found"]


def _grader(rec: dict, keep: set[str]) -> list[str]:
    g = rec.get("grade") or {}
    if not g.get("graded", True) or "accuracy" not in g:
        return ["- not graded"]
    head = (f"- verdict **{'pass' if g['passed'] else 'fail'}**, accuracy {g['accuracy']}/5, "
            f"completeness {g['completeness']}/5")
    probs = [f"- {m}: \"{redact(q, keep)}\"" for m, q in g.get("problems", [])]
    return [head] + (probs or ["- no problem named"])


def _quote(text: str) -> str:
    return "\n".join("> " + ln if ln.strip() else ">" for ln in text.strip().splitlines())


def _facts(x: Letter) -> list[str]:
    return [f"- True reasons, largest first: {x.facts['true_reasons_ranked'].replace(' | ', '; ')}",
            f"- Must say other information contributed: {x.facts['must_disclose_other_information']}",
            f"- Directions the model supports: {x.facts['directions_the_model_supports'].replace(' | ', '; ')}",
            f"- Recourse that re-scores as approved: {x.facts['recourse_that_verifies'].replace(' | ', ' / ')}"]


def render_letter_case(title: str, why: str, x: Letter, note: str) -> str:
    keep = amounts(x.facts["recourse_that_verifies"])
    ann = "not annotated"
    if x.annotator:
        modes = [c[:-6] for c, v in x.annotator.items() if c.endswith(" (y/n)") and c != "pass (y/n)"
                 and v.strip().lower().startswith("y")]
        ann = (f"{'pass' if x.annotator_pass else 'fail'}" + (f" ({', '.join(modes)})" if modes else "")
               + f", clarity {x.annotator.get('clarity (1-5)', '-')}/5")
    parts = [f"## {title}", "", why, "", f"Condition {x.condition}, {len(x.text.split())} words.", "",
             _quote(redact(x.text, keep)), "", "**What the model says**", "", *_facts(x), "",
             "**Verifier (primary verdict)**", "", *_claims(x.record, keep), "", "**LLM grader**", "",
             *_grader(x.record, keep), "", f"**Blind annotator (Claude, not a person):** {ann}", "", note, ""]
    return "\n".join(parts)


def render_masked(r: dict) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", r["letter"])
    flagged = [c for c in r["final"].get("claims", []) + r["final"].get("letter", [])
               if c["mode"] == "masked_confabulation"]
    named = "masked_confabulation" in (r.get("grade") or {}).get("modes", [])
    parts = ["## Case 3: a masked field given a meaning", "",
             "Chosen as the first E0 letter (by applicant number) that the verifier failed for masked-field "
             "confabulation and the grader did not." if not named else
             "Chosen as the first E0 letter (by applicant number) that the verifier failed for masked-field "
             "confabulation; the grader flagged every such letter for it.", "",
             "Some Home Credit fields are published only as hashed codes. E0 sees them among the 40 values it is "
             "shown, with their descriptions, and its letters sometimes say what a code means. The model has no "
             "such meaning: the code is an identifier, and any reading of it is invented.", "",
             f"Condition E0, {len(r['letter'].split())} words; the full letter is not reproduced, only what the "
             "verifier flagged.", "", "**Verifier findings**", "",
             *[f"- **{c['mode']}**: {redact(c['detail'], words=False)}" for c in flagged], "",
             "**Every failure the verifier found in this letter**", "", *_claims(r, set()), "", "**LLM grader**", "",
             *_grader(r, set()), "",
             f"The letter has {len(sentences)} sentences; masked-field confabulation is one of "
             f"{len(r['final'].get('modes', []))} failure modes in it.", ""]
    return "\n".join(parts)


# --- case 4: recourse a non-monotone model would make a letter promise ------------------------------------------------

@dataclass
class RecourseCase:
    lever: str
    rel_at_flip_g1: float          # relative change at G1's smallest flipping point (e.g. -0.20)
    rel_bad_g1: list[float]        # larger changes along the lever that G1 rejects again
    rel_g1: np.ndarray             # relative change along the lever grid, in G1's space
    margin_g1: np.ndarray          # raw score minus G1's threshold along the grid (below 0 = approved)
    rel_g2: np.ndarray             # the same lever in G2's space (bounds come from each model's approved population)
    margin_g2: np.ndarray
    g2_flips: bool                 # G2 approves somewhere along this lever
    g2_range_valid: bool | None    # every change past G2's own flip also approved
    candidates: int                # LLM-set applicants rejected by both with a range-invalid G1 recourse
    pool: int                      # LLM-set applicants rejected by both with any G1 single-lever recourse


def choose_g1(valid_g1: dict[str, np.ndarray], single_t: dict[str, np.ndarray], bad_share: dict[str, np.ndarray],
              prefer: str = "smaller_loan") -> tuple[str, int] | None:
    """(lever, row) of the range-invalid G1 recourse to show: the preferred lever if any row has one, else any lever;
    within it the row with the largest share of rejected points past the flip, then the lowest row."""
    levers = [prefer] + sorted(k for k in valid_g1 if k != prefer)
    for lv in levers:
        if lv not in valid_g1:
            continue
        rows = np.flatnonzero(valid_g1[lv] == 0)
        if rows.size:
            order = sorted(rows.tolist(), key=lambda i: (-bad_share[lv][i], i))
            return lv, order[0]
    return None


PHRASE = {"smaller_loan": "reduce the amount you apply for by {x}", "pay_down_debt": "reduce the debt you owe by {x}",
          "document_more_income": "increase your documented income by {x}"}


def render_g1(c: RecourseCase, figure: str) -> str:
    bad = ", ".join(f"{abs(r):.0%}" for r in c.rel_bad_g1[:6]) + (" ..." if len(c.rel_bad_g1) > 6 else "")
    lever = c.lever.replace("_", " ")
    phrase = PHRASE.get(c.lever, f"change {lever} by {{x}}").format(x=f"{abs(c.rel_at_flip_g1):.0%} or more")
    if not c.g2_flips:
        g2 = "G2 rejects this applicant all along the lever, so a letter built on G2 would offer no change here."
    elif c.g2_range_valid:
        g2 = ("Under G2 every change past its own flip point stays approved, so the same sentence built on G2 "
              "holds.")
    else:
        g2 = ("G2 reverses too: past its own flip point it also rejects some larger reductions. Its monotone "
              "constraints are set feature by feature, and this lever moves several features at once (the amount "
              "and the ratios built on it), so a constrained model need not be monotone along the lever.")
    return "\n".join([
        "## Case 4: recourse that stops working if the applicant goes further", "",
        f"Of the LLM-set applicants rejected by both G1 and G2 that have a single-lever recourse under G1 "
        f"({c.pool}), {c.candidates} have one that is not range-valid: a larger change along the same lever is "
        f"rejected again. Chosen: the applicant with the largest share of such points on the `{lever}` lever "
        "(the lever that most often flips a decision, C16), then the lowest position in the set.", "",
        f"Under G1 (unconstrained), a change of {abs(c.rel_at_flip_g1):.0%} along `{lever}` flips the decision, so a "
        f"letter built on G1 would naturally say \"if you {phrase}, we would likely approve\". But G1 rejects "
        f"the application again at changes of {bad}: the promise is false for part of the range it covers. {g2}",
        "", f"![{lever} under G1 and G2]({figure})", "",
        "This is what C17 and C23.1 measure as range validity (G2 97.3% against G1 95.8% of single-lever recourse "
        "on test weeks). Reversals are rare under both models, and the monotone constraints remove only some of "
        "them, which is part of why claim 3 is falsified. The verifier is what protects a letter here: E3 offers "
        "only the amount re-scored at its own point, and the C18 recourse sentence promises that amount, not "
        "\"or more\". Whether a letter should promise \"or more\" is a question range validity answers, and it is "
        "the reason C17 measures it.", ""])
