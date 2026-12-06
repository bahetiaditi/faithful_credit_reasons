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
    direction: str | None          # the direction the verifier supports, or None
    settled_by_map: bool = False   # True when only the map's declared direction supports it (score did not move)


def reason_lines(ctx: V.Context, case: V.Case) -> list[ReasonLine]:
    lines = []
    for g in case.named:
        d = V.supported_direction(ctx, case, g)
        by_map = d is not None and V.direction_effect(ctx, case, g, d) == "flat"
        lines.append(ReasonLine(g, ctx.gmap.group(g).customer_label, d, by_map))
    return lines


def e2_input(lines: list[ReasonLine], other: bool, recourse_lines: list[str] | None = None) -> str:
    out = [P.E2_HEADER]
    for i, r in enumerate(lines, 1):
        if r.direction is None:
            allow = "state no direction for this reason"
        else:
            allow = f"you may say the applicant's value was {r.direction.replace('_', ' ')}"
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
                   inject: Callable[[int, Letter], Letter | None] | None = None, tracer: Any = None) -> Outcome:
    """Run the verify-and-regenerate loop for one applicant. `inject(attempt, letter)` may return a corrupted letter
    (the C20 exit check: a regeneration triggered by an injected failure, and a forced fallback)."""
    other = any(not ctx.gmap.group(g).customer_nameable for g in case.top_all)
    text_in = e2_input(reason_lines(ctx, case), other, recourse_lines)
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
        if letter is None:
            verdict = None
            problems = [unusable]
            modes = ["unparseable"]
        else:
            verdict = V.verify(letter, case, ctx, text_in)
            problems = verdict.explain()
            modes = verdict.modes
        att = Attempt(n, verdict is not None and verdict.passed, modes, problems, repaired, injected,
                      resp.prompt_tokens if resp else 0, resp.completion_tokens if resp else 0)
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


def _reply_json(letter: Letter) -> str:
    import json
    return json.dumps({"letter": letter.text, "claims": [c.model_dump(exclude_none=True) for c in letter.claims]})
