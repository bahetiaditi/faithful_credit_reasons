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

Recourse levers (use the id; the example sentence shows what a stated value means):
{levers}

Applicant features shown to the letter writer (use the feature id for numbers about them):
{features}

Rules:
- One claim per reason the letter gives for the decision. Use "rank" (with "rank": its position) when the letter
  marks the reason's importance: "main", "primary", "most important", or first, second ... in a list the letter says
  is in order of importance. Otherwise use "factor". A reason matching no group above gets "group": "unknown".
- Add a "direction" claim ("too_high" or "too_low") only when the letter says the applicant's value was too high,
  too low, not enough, excessive, or similar.
- One "recourse" claim per change the letter suggests. "lever": the matching id, or "unknown" if none fits.
  "value": the new amount the letter states, as a number, or null. "wording": "range" when the letter says below,
  under, less than, at least, more than or similar; otherwise "point".
- One "quantity" claim per specific number the letter states about the applicant's own data, whether written in
  digits or words ("three enquiries"): "feature" is the matching feature id, or "unknown"; "value" is the number.
  A number that is a recourse value is not also a quantity.
- One "other_factors" claim if the letter says other or additional information also contributed.

Reply with JSON only: {{"claims": [{{"type": ..., ...}}, ...]}}. Each claim has only these keys: type, group,
direction, rank, lever, value, wording, feature, and "evidence" (the words of the letter it comes from).

The letter:
<<<
{letter}
>>>"""
