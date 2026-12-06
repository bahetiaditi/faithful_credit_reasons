"""Conditions E2 and E3: grounded letters that return their own claims, verified and regenerated (C20, C21).

    E2  the writer is shown only the applicant's true adverse set (nameable groups, ranked, with customer labels),
        which direction, if any, the verifier can support for each reason, and whether other information
        contributed. It returns the letter and the claims the letter makes, as JSON.
    E3  E2 plus recourse candidates already re-scored by the model (C21).

The loop (Section 6.5): verify the reply; if it fails, send the verifier's findings back and ask for a corrected
reply, at most `max_regenerations` times; if every attempt fails, send the template letter (fcr.generate.template),
which is correct by construction. Every attempt and every decision is traced.

Telling the writer which direction the verifier can support settles the C18 open decision on direction claims for
grounded conditions: a direction is offered only where the model's score moves the stated way (or, where it does not
move, where the map's declared direction agrees), so a grounded letter never has to guess.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fcr.explain import recourse as rec
from fcr.generate import prompts as P
from fcr.generate.letters import GenerationConfig, parse_claims
from fcr.generate.template import template_letter
from fcr.llm.provider import LLMProvider, Role
from fcr.llm.structured import StructuredOutputError
from fcr.verify import verifier as V
from fcr.verify.claims import Letter


@dataclass
class ReasonLine:
    group: str
    label: str
    direction: str | None          # the direction the writer may state, or None
    phrase: str | None = None      # the words it must use (configs/generation.yaml direction_phrases)
    settled_by_map: bool = False   # True when only the map's declared direction supports it (score did not move)


def reason_lines(ctx: V.Context, case: V.Case, phrases: dict[str, dict[str, str]] | None = None) -> list[ReasonLine]:
    """A direction is offered only where the verifier supports it AND the group has applicant-readable words for
    it (C20.1). Without `phrases` no direction is offered at all."""
    lines = []
    for g in case.named:
        words = (phrases or {}).get(g, {})
        d = V.supported_direction(ctx, case, g) if words else None
        if d is not None and d not in words:
            d = None
        by_map = d is not None and V.direction_effect(ctx, case, g, d) == "flat"
        lines.append(ReasonLine(g, ctx.gmap.group(g).customer_label, d, words.get(d) if d else None, by_map))
    return lines


@dataclass
class Candidate:
    """One verified recourse option for E3 (C21): the lever, the sentence the writer may use (its amount rounded for a
    letter and re-scored at that exact point), the claim it makes, and whether it acts on a stated reason."""
    lever: str
    sentence: str
    claim: Any
    tied: bool
    t: float


def recourse_candidates(ctx: V.Context, case: V.Case, single_t: dict[str, float]) -> list[Candidate]:
    """Every single-lever change the C16 search found for this applicant, as letter sentences that re-score below the
    threshold. `single_t`: lever -> the path position of its first crossing (NaN where the lever does not flip).

    Untied advice (a lever whose group is not a stated reason) is kept and labelled, as the open decision proposed:
    Regulation B asks for accurate reasons, not for advice that matches them, and C24 reports both shares."""
    import math

    from fcr.generate.template import recourse_claim

    out = []
    for lever_id, t in single_t.items():
        if lever_id not in ctx.levers or t is None or not math.isfinite(t):
            continue
        got = recourse_claim(ctx, case, lever_id, float(t))
        if got is None:
            continue
        tied = bool(ctx.lever_groups.get(lever_id, set()) & set(case.named))
        out.append(Candidate(lever_id, got[0], got[1], tied, float(t)))
    return sorted(out, key=lambda c: (not c.tied, c.t))


def candidate_lines(cands: list[Candidate]) -> list[str]:
    lines = []
    for c in cands:
        value = f", value {c.claim.value:g}" if c.claim.value is not None else ""
        about = "acts on one of the reasons above" if c.tied else "does not act on the reasons above"
        lines.append(f"- [{c.lever}{value}] \"{c.sentence}\" ({about})")
    return lines


def e2_input(lines: list[ReasonLine], other: bool, recourse_lines: list[str] | None = None) -> str:
    out = [P.E2_HEADER]
    for i, r in enumerate(lines, 1):
        if r.direction is None:
            allow = "state no direction for this reason"
        else:
            allow = f"you may say, in these words: \"{r.phrase}\"; direction {r.direction}"
        out.append(f"{i}. [{r.group}] {r.label} ({allow})")
    if other:
        out.append(P.E1_OTHER + " Say so in the letter, without describing it.")
    if recourse_lines:
        out.append("\nChanges that the model confirms would change the decision (each re-scored); you may offer one or "
                   "more, with the amount exactly as given:")
        out.extend(recourse_lines)
    else:
        out.append("\nOffer no change that could alter the decision: none is given here.")
    return "\n".join(out) + "\n\nDecision: declined."


def e2_prompt(condition_input: str, gcfg: GenerationConfig) -> tuple[str, str]:
    user = (condition_input + "\n\n" + P.LETTER_INSTRUCTIONS.format(max_words=gcfg.max_words)
            .replace("Reply with the letter text only.", "") + "\n\n" + P.E2_OUTPUT)
    return P.LETTER_SYSTEM, user


@dataclass
class Attempt:
    number: int                    # 0 = first attempt, 1.. = regenerations
    passed: bool
    modes: list[str]
    problems: list[str]
    repaired: list[str] = field(default_factory=list)
    injected: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    declared_modes: list[str] = field(default_factory=list)    # verifying the claims the writer declared
    extracted_modes: list[str] = field(default_factory=list)   # verifying the claims the extractor reads in the text
    undeclared: list[str] = field(default_factory=list)        # claims in the text that the writer did not declare
    extraction_failed: bool = False                            # the extractor could not read the letter
    extraction_fallback: bool = False                          # read by the fallback extractor (C21.3)


@dataclass
class Outcome:
    letter: Letter
    verdict: V.Verdict
    attempts: list[Attempt]
    fallback: bool                 # the template letter was sent

    @property
    def first_pass(self) -> bool:
        return bool(self.attempts) and self.attempts[0].passed

    @property
    def regenerations(self) -> int:
        return max(0, len(self.attempts) - 1)


def parse_reply(obj: Any, levers: list[rec.Lever], feature_group: dict[str, str]) -> tuple[Letter | None, list[str], str]:
    """(letter or None, repairs, why it is unusable)."""
    if not isinstance(obj, dict) or not isinstance(obj.get("letter"), str) or not obj["letter"].strip():
        return None, [], "the reply has no letter text"
    claims, _, rejected, notes = parse_claims(obj, levers, feature_group)
    if rejected:
        return None, notes, "some claims are not valid: " + "; ".join(rejected[:3])
    return Letter(text=obj["letter"].strip(), claims=claims), notes, ""


def write_grounded(provider: LLMProvider, ctx: V.Context, case: V.Case, gcfg: GenerationConfig,
                   feature_group: dict[str, str], *, recourse_lines: list[str] | None = None,
                   template_recourse: tuple[str, float] | None = None, max_regenerations: int = 2,
                   inject: Callable[[int, Letter], Letter | None] | None = None, tracer: Any = None,
                   extract: Callable[[str], Any] | None = None) -> Outcome:
    """Run the verify-and-regenerate loop for one applicant. `inject(attempt, letter)` may return a corrupted letter
    (the C20 exit check: a regeneration triggered by an injected failure, and a forced fallback).

    `extract(text)` reads the claims in the letter text with the independent extractor (C20.1). An attempt then
    passes only if both the declared claims and the extracted claims pass: a writer cannot hide advice or a reason
    by leaving it out of its own claim list, and E2/E3 are judged by the same instrument as E0/E1."""
    other = any(not ctx.gmap.group(g).customer_nameable for g in case.top_all)
    text_in = e2_input(reason_lines(ctx, case, gcfg.direction_phrases), other, recourse_lines)
    system, base_user = e2_prompt(text_in, gcfg)
    attempts: list[Attempt] = []
    previous, problems = None, []
    levers = list(ctx.levers.values())
    for n in range(max_regenerations + 1):
        user = base_user if previous is None else base_user + "\n\n" + P.REGENERATE.format(
            previous=previous, problems="\n".join(f"- {p}" for p in problems))
        try:
            obj, resp = provider.complete_json(system, user, role=Role.GENERATION, repair_truncation=False)
            letter, repaired, unusable = parse_reply(obj, levers, feature_group)
            raw_reply = resp.text
        except StructuredOutputError as exc:
            letter, repaired, unusable, resp, raw_reply = None, [], f"the reply is not JSON ({exc})", None, ""
        injected = False
        if letter is not None and inject is not None:
            corrupted = inject(n, letter)
            if corrupted is not None:
                letter, injected = corrupted, True
                raw_reply = _reply_json(corrupted)
        declared_modes, extracted_modes, undeclared = [], [], []
        extraction_failed = extraction_fallback = False
        if letter is None:
            verdict = None
            problems = [unusable]
            modes = ["unparseable"]
            passed = False
        else:
            verdict = V.verify(letter, case, ctx, text_in)
            problems = verdict.explain()
            declared_modes = verdict.modes
            passed = verdict.passed
            read = None
            if extract is not None:
                try:
                    read = extract(letter.text)
                except StructuredOutputError:
                    # the extractor could not read this letter (twice): judge the attempt on its declared claims
                    # alone and flag it, so C24 can report results with and without such letters (Section 7.3)
                    extraction_failed = True
            if read is not None:
                extraction_fallback = bool(getattr(read, "fallback", False))
                read_letter = getattr(read, "letter", read)
                evidence = list(getattr(read, "evidence", []))
                xv = V.verify(read_letter, case, ctx, text_in)
                extracted_modes = xv.modes
                gaps = _undeclared(read_letter.claims, letter.claims)
                undeclared = [_show(c) for c in gaps]
                problems = problems + [p for p in _text_problems(xv, read_letter, evidence) if p not in problems]
                for c in gaps:
                    i = read_letter.claims.index(c)
                    quote = f' ("{evidence[i]}")' if i < len(evidence) and evidence[i] else ""
                    problems.append(f"the letter text{quote} makes a claim your claim list leaves out: {_show(c)}")
                passed = passed and xv.passed
            modes = sorted(set(declared_modes) | set(extracted_modes), key=V.MODES.index)
        att = Attempt(n, passed, modes, problems, repaired, injected,
                      resp.prompt_tokens if resp else 0, resp.completion_tokens if resp else 0,
                      declared_modes, extracted_modes, undeclared, extraction_failed, extraction_fallback)
        attempts.append(att)
        if tracer is not None:
            tracer.decision("verifier", chosen="pass" if att.passed else "fail", alternatives=["pass", "fail"],
                            inputs={"attempt": n, "modes": modes, "injected": injected})
        if att.passed:
            return Outcome(letter, verdict, attempts, fallback=False)
        if tracer is not None:
            last = n == max_regenerations
            tracer.decision("regenerate", chosen="template_fallback" if last else "retry",
                            alternatives=["retry", "template_fallback"],
                            rationale=f"attempt {n} failed: {', '.join(modes)}")
        previous = raw_reply
    fallback = template_letter(ctx, case, template_recourse)
    return Outcome(fallback, V.verify(fallback, case, ctx, text_in), attempts, fallback=True)


def _text_problems(verdict: V.Verdict, read: Letter, evidence: list[str]) -> list[str]:
    """The extractor's findings, written so the writer can act on them: each claim-level problem quotes the words of
    the letter it was read from (the writer never sees the extractor's claim numbers; C20.3)."""
    out = []
    for c in verdict.claims:
        if not c.mode:
            continue
        quote = evidence[c.index] if c.index < len(evidence) and evidence[c.index] else ""
        claim = _show(read.claims[c.index])
        where = f'the sentence "{quote}"' if quote else "a sentence of the letter"
        out.append(f"{where} is read as the claim [{claim}], which fails: {c.mode}: {c.detail}")
    out += [f"the letter text: {m}: {d}" for m, d in verdict.letter]
    return out


def _undeclared(read: list, declared: list) -> list:
    """Claims the extractor reads in the text that the writer's own list does not cover. A reason counts as covered
    whether declared as a factor or a rank (the two readers may differ on whether it was called the main one)."""
    def covers(d, r) -> bool:
        if r.type in ("factor", "rank"):
            return d.type in ("factor", "rank") and d.group == r.group
        if r.type == "direction":
            return d.type == "direction" and d.group == r.group and d.direction == r.direction
        if r.type == "recourse":
            return d.type == "recourse" and d.lever == r.lever
        if r.type == "quantity":
            return d.type == "quantity" and d.feature == r.feature
        return d.type == r.type
    return [r for r in read if not any(covers(d, r) for d in declared)]


def _show(c) -> str:
    return ", ".join(f"{k}={v}" for k, v in c.model_dump(exclude_none=True).items() if k != "wording" or v != "point")


def _reply_json(letter: Letter) -> str:
    import json
    return json.dumps({"letter": letter.text, "claims": [c.model_dump(exclude_none=True) for c in letter.claims]})
