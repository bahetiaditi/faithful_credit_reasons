"""Prompts for letter generation (E0-E3) and claim extraction (C19). Plain strings, versioned with the code.

Every condition gets the same system prompt and the same closing instructions, so the input is the only thing that
differs between conditions (Section 7.1). The instructions deliberately say nothing about protected characteristics,
masked codes or invented numbers: telling only some conditions would confound the comparison, and telling all of
them would test the instruction, not the grounding. The verifier measures what each condition does unprompted.
"""

LETTER_SYSTEM = (
    "You write adverse action notices for a consumer lender. A notice tells an applicant that their credit "
    "application was declined and why. Write in plain English, addressed to the applicant as 'you', accurate, "
    "clear and respectful."
)

LETTER_INSTRUCTIONS = (
    "Write the notice for this applicant in at most {max_words} words. State the principal reasons for the "
    "decision. If you can, tell the applicant what could change the outcome. Reply with the letter text only."
)

E0_HEADER = (
    "An application for credit was declined by our credit model.\n\n"
    "The applicant's information, as recorded (amounts in the application currency; values marked 'days' count "
    "days before the application):"
)

E1_HEADER = (
    "An application for credit was declined by our credit model.\n\n"
    "The model's main reasons for this decision, from an attribution of the model's score (largest first). Each "
    "reason raised the applicant's estimated risk; the share is that reason's part of the total push toward "
    "rejection:"
)

E1_OTHER = "Other information that cannot be described to the applicant also contributed."

EXTRACT_SYSTEM = (
    "You extract the factual claims an adverse action letter makes, as JSON, for a verifier. Extract only what the "
    "letter states. Never add a claim the letter does not make, and never correct the letter."
)

EXTRACT_INSTRUCTIONS = """Reason groups (use the id):
{groups}

Recourse levers (use the id; a lever whose example contains X takes the stated amount as "value", the others take
no value):
{levers}

Applicant features shown to the letter writer (use the feature id for numbers about them):
{features}

What each direction means, for the groups where it has a fixed meaning:
{directions}

Each claim is a JSON object whose "type" is exactly one of: "factor", "rank", "direction", "recourse", "quantity",
"other_factors". Give only the keys listed for that type, plus "evidence" (the letter's own words); leave out every
other key. Examples:
  {{"type": "factor", "group": "existing_debt", "evidence": "the amount of debt you currently owe"}}
  {{"type": "rank", "group": "payment_delays", "rank": 1, "evidence": "the main reason is how late your payments"}}
  {{"type": "direction", "group": "income", "direction": "too_low", "evidence": "your income was too low"}}
  {{"type": "recourse", "lever": "smaller_loan", "value": 8000, "wording": "point", "evidence": "applying for 8,000"}}
  {{"type": "quantity", "feature": "days30_165L", "value": 3, "evidence": "three credit enquiries"}}
  {{"type": "other_factors", "evidence": "other information also contributed"}}

Rules:
- Groups are the reason groups above, never feature ids. A reason about the applicant's household, family or
  related persons is household_and_related_persons. A reason about age, sex, marital status, disability, ethnicity,
  religion, language or where the applicant lives, or anything else that matches no group, is "unknown".
- One claim per reason the letter gives for the decision. Use "rank" when the letter marks the reason's importance
  ("main", "primary", "most important", or first, second ... in a list the letter says is in order of importance),
  with "rank" an integer: 1 for the main reason. Otherwise use "factor". A reason matching no group above gets
  "group": "unknown". A reason stated with a direction gets both its factor (or rank) claim and a direction claim.
- A "direction" claim ("too_high" or "too_low") only when the letter evaluates the applicant against a standard:
  too high, too low, too many, too recent, not enough, did not meet, exceeds, insufficient, or similar. Naming a
  reason is not a direction, even when its words sound like one: "you had a recent late payment", "your payment
  history", "amounts past due on your credit" state no direction. Where the meanings above list the group, choose
  the direction whose meaning matches what the letter says. Never infer a direction the letter does not state.
- One "recourse" claim per change the letter says could or would have changed the outcome, including changes to
  the past ("if you had paid on time"). "lever": the matching id, or "unknown" if none fits; anything about the past
  is "unknown". "value": the new amount the letter states, as a number, only for levers whose example contains X;
  leave it out when the letter gives no amount. "wording": "range" when the amount is a bound (below, under, less
  than, at most, at least, more than, over, or similar), "point" when it is a single amount.
- One "quantity" claim per specific number the letter states about the applicant's own data, whether written in
  digits or words: "feature" is the matching feature id, or "unknown"; "value" is the number. A recourse amount is
  not also a quantity. Numbers that are not about the applicant (a deadline to reply, a phone number) are not claims.
- One "other_factors" claim if the letter says other or additional information also contributed.

Reply with JSON only: {{"claims": [ ... ]}}, an empty list if the letter makes no claims.

The letter:
<<<
{letter}
>>>"""


# --- E2 and E3 (C20, C21): grounded letters that return their own claims ------------------------------------------

E2_HEADER = (
    "An application for credit was declined by our credit model.\n\n"
    "The model's reasons for this decision, most important first. They come from an attribution of the model's "
    "score and are the only reasons you may give. The id in brackets is for your claims, not for the letter:"
)

E2_OUTPUT = """Reply with JSON only, in this form:
{{"letter": "<the letter text>", "claims": [<one object per claim the letter makes>]}}

Each claim's "type" is one of "factor", "rank", "direction", "recourse", "other_factors", with only these keys:
  {{"type": "rank", "group": "<id>", "rank": 1}}             the reason the letter calls the main one
  {{"type": "factor", "group": "<id>"}}                        every other reason the letter gives
  {{"type": "direction", "group": "<id>", "direction": "too_high" or "too_low"}}   only where allowed above
  {{"type": "recourse", "lever": "<id>", "value": <number>}}  only for a change offered below, with its amount
  {{"type": "other_factors"}}                                  if the letter says other information contributed
The letter must make exactly the claims listed: nothing in the letter that is not a claim, no claim that is not in
the letter. Do not write the ids, or any number that is not given above, in the letter."""

REGENERATE = """Your previous reply was:
<<<
{previous}
>>>
A verifier checked it against the model and found these problems:
{problems}
Write a corrected reply that fixes every problem, in the same JSON form."""
