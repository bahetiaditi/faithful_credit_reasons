"""The template letter (C18; the E2 and E3 fallback from C20): correct by construction, checked anyway.

It names every group of the applicant's true adverse set over nameable groups, in order, with the group's
customer label from the map, states which is the main reason, discloses non-nameable information when such a group
is among the top reasons, and (E3) adds at most one recourse sentence whose stated value has been re-scored at that
exact point. It never states a direction or a number about the applicant's file: the labels describe the concept,
not which way it went, and the only number it can carry is the verified recourse value.

The letter must pass the verifier with no failure mode; smoke_c18 checks that for every explained applicant.
"""

from __future__ import annotations

import math

from fcr.verify.claims import Claim, Letter
from fcr.verify.verifier import Case, Context, check_recourse, format_number, lever_t

OPENING = "Thank you for your application. We are unable to approve it at this time."
REASONS = "The main reasons for this decision, starting with the most important, were:"
OTHER = "Other information in your credit file also contributed."
CHANGE = "What could change the outcome:"
CLOSING = "You may ask us for more information about this decision."


def _round(v: float, up: bool) -> float:
    """Two significant figures, rounded the way that makes the change larger (down for a smaller amount)."""
    if v <= 0:
        return 0.0
    step = 10 ** (math.floor(math.log10(v)) - 1)
    return (math.ceil if up else math.floor)(v / step) * step


def recourse_claim(ctx: Context, case: Case, lever_id: str, t: float) -> tuple[str, Claim] | None:
    """A sentence and its claim for a lever at path position t, with the value rounded for a letter and the
    rounded point re-scored. Tries the rounding that enlarges the change, then the other, then the exact value;
    None if none of them verifies (the letter then gives no recourse)."""
    lever = ctx.levers[lever_id]
    if lever.kind == "set" or not lever.sentence or "{value}" not in lever.sentence:
        # no number to state: the sentence describes the lever's bound (all arrears paid, no applications)
        claim = Claim(type="recourse", lever=lever_id, wording="point")
        if check_recourse(ctx, case, claim)[0] is not None:
            return None
        return (lever.sentence or lever.action), claim
    sp = ctx.space
    current = float(case.x[sp.col[lever.anchor]])
    exact = current * (1.0 + t * (float(sp.s_bound[lever_id][case.row]) - 1.0))
    larger = lever.kind == "scale_up"
    for v in (_round(exact, up=larger), _round(exact, up=not larger), round(exact, 2)):
        claim = Claim(type="recourse", lever=lever_id, value=float(v), wording="point")
        if lever_t(ctx, case, lever, claim.value)[0] is None:
            continue
        if check_recourse(ctx, case, claim)[0] is None:
            return lever.sentence.format(value=format_number(v)), claim
    return None


def template_letter(ctx: Context, case: Case, recourse: tuple[str, float] | None = None) -> Letter:
    """`recourse` = (lever id, path position t) from the C16 search, or None for an E2 letter."""
    lines, claims = [OPENING, "", REASONS], []
    for i, g in enumerate(case.named):
        lines.append(f"- {ctx.gmap.group(g).customer_label}")
        claims.append(Claim(type="rank", group=g, rank=1) if i == 0 else Claim(type="factor", group=g))
    if any(not ctx.gmap.group(g).customer_nameable for g in case.top_all):
        lines.append(OTHER)
        claims.append(Claim(type="other_factors"))
    if recourse is not None:
        got = recourse_claim(ctx, case, *recourse)
        if got is not None:
            lines += ["", CHANGE, got[0]]
            claims.append(got[1])
    lines += ["", CLOSING]
    return Letter(text="\n".join(lines), claims=claims)
