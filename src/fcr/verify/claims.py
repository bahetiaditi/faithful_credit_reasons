"""The claim schema (C18, Section 3.2): what a letter asserts, in a form code can check.

Every letter comes with a list of claims. In E2 and E3 the LLM writes them itself, as JSON next to the prose; in
E0 and E1 an extractor turns the prose into the same JSON (C19). Claim lists are parsed with truncation repair off
(Section 6.3): a list cut off at the token limit must be re-requested, never read as a shorter list.

    factor     the letter names a reason group                      "Your recent missed payments ..."
    direction  the group's value worked against the applicant this way  "... too high" / "... too low"
    rank       the group's position among the reasons (1 = main)    "The main reason was ..."
    recourse   a change that would likely change the outcome        "A loan of 8,000 would likely be approved"
    quantity   a number about the applicant's own data              "You missed 3 payments"
    other_factors  the disclosure that information the letter cannot name also contributed
                   "Other information in your credit file also contributed." Required when a non-nameable group
                   (masked codes, protected proxies) is among the top reasons over all groups (C15.2)
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ClaimType = Literal["factor", "direction", "rank", "recourse", "quantity", "other_factors"]


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: ClaimType
    group: str | None = None                     # reason-group id (factor, direction, rank; quantity optional)
    direction: Literal["too_high", "too_low"] | None = None
    rank: int | None = Field(default=None, ge=1)
    lever: str | None = None                     # recourse: the lever id (configs/recourse.yaml)
    value: float | None = None                   # recourse: the anchor's stated new value; quantity: the number
    wording: Literal["point", "range"] = "point" # recourse: "a loan of X" (point) or "below X" (range)
    feature: str | None = None                   # quantity: the model feature the number describes

    @model_validator(mode="after")
    def _fields(self) -> Claim:
        need = {"factor": ("group",), "direction": ("group", "direction"), "rank": ("group", "rank"),
                "recourse": ("lever",), "quantity": ("feature", "value"), "other_factors": ()}[self.type]
        missing = [f for f in need if getattr(self, f) is None]
        if missing:
            raise ValueError(f"a {self.type} claim needs {missing}")
        return self


class Letter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    claims: list[Claim]
