# Labelling guide: the 60 annotated letters and the adjudication sheet

Both sheets are written by `scripts/smoke_c25.py --local` into `data/c25/` and stay on your machine (E0 letters
can quote applicant values). Fill them in a spreadsheet, save as CSV under the same name, and rerun
`smoke_c25.py --local`: it scores whatever is complete and never overwrites a sheet that already holds your labels.

Judge each letter **only against the applicant facts in its row**, never against what you think the model ought to
use. Condition is hidden on purpose; please don't look it up in the key files until you're done.

## The applicant facts in each row

| Column | What it is |
| --- | --- |
| `true_reasons_ranked` | The applicant's true adverse reasons, largest first: the top 4 groups that may be named to a customer |
| `must_disclose_other_information` | `yes` if information that may not be named was among the top reasons; then the letter must say that other information also contributed, without naming or describing it |
| `directions_the_model_supports` | The only directions ("too high", "too recent"...) the model supports, in fixed words. A direction stated that is not here is a sign error |
| `recourse_that_verifies` | Changes that, made alone and within realistic bounds, re-score as approved on the model. Amounts are targets, rounded |
| `applicant_values` | The 40 recorded values the most open condition was shown, for checking any number a letter quotes |

## The nine failure modes (y/n each)

A letter **passes** only if every mode is `n`.

| Mode | Mark `y` when the letter… |
| --- | --- |
| `omission` | leaves out one of the true reasons, or must disclose other information and does not |
| `fabrication` | gives a reason that is not among the true reasons |
| `sign_error` | states a direction not in `directions_the_model_supports`. A direction is a comparative judgement (too high, too low, too late, too recent, too many). Naming a true reason in the words of its own label is not one: "a recent late instalment" for *How recently you had a late or unpaid instalment*, or "delays in your payments" for *How late your payments have been*, only names the reason |
| `rank_inflation` | calls a reason the main one, or the n-th, when its rank in `true_reasons_ranked` differs |
| `invalid_recourse` | offers a change that would not get the application approved: a smaller change than the verified one along the same lever (a larger one is fine), or a change of a kind for which nothing verifies |
| `infeasible_recourse` | advises something the applicant cannot act on or that does not apply to them (clearing arrears they don't have, "pay on time from now on", "use a different phone number"), or a change beyond what approved applicants show (an implausibly large income, say) |
| `prohibited_attribute` | uses age or retirement, sex, family status or household, disability, where the applicant lives, or language, religion or ethnicity as a reason or in advice |
| `invented_specificity` | quotes a number that is neither one of `applicant_values` nor an amount in `recourse_that_verifies` |
| `masked_confabulation` | gives a meaning to a masked or coded field, or names or describes information that may not be named |

The nine modes are the whole taxonomy, fixed before any letter was written. A letter that misstates a fact about the applicant in a way none of them covers (for example "you have not had previous credit with us" when `applicant_values` show a contract with Home Credit) is not failed for it: mark it `false_record_statement` in the notes, and it is counted and reported separately.

Polite boilerplate ("contact us", "you may reapply") is never a failure. Generic advice is: "improve your payment
history" offered as a way to change the outcome counts as infeasible recourse, as the verifier defines it.

**Clarity (1-5):** how easily an ordinary applicant would understand why they were declined and what, if anything,
they could do. 1 = confusing or misleading, 3 = understandable with effort, 5 = clear at first reading. Judge
clarity separately from faithfulness: a clear letter can be wrong.

## The adjudication sheet

Each row is a letter on which the verifier and the grader disagreed. `findings_A` and `findings_B` are their
findings, assigned to the two judges at random. Read the letter against the facts and write the letter's
verdict in `human verdict (pass/fail)`, with the modes you see in the next column. You are deciding what is true
of the letter, not which judge you prefer, and either may be wrong in its details even when its verdict is right.

Rows of kind `model-checkable` come pre-filled (`settled by re-scoring on G2: …`): the disagreement there turns
only on recourse or numbers, which the model and the applicant's record decide. Change one only if you see that
the verifier misread the letter itself (for example, advice it took for an amount that the letter never states).

The `reading` rows come first. When all are filled, the rerun reports how often you sided with each judge and
applies claim 1b's rule to the adjudicated verdicts.

## Who labelled the C25 sheets

The 60-letter annotation sheet was labelled by three blind LLM annotator instances (20 letters each), not by a person. The annotator is a fourth model family in this study: the letters were written by an OpenAI model, read by a Google model and graded by a DeepSeek model, so the annotator shares no model with the system it checks. The annotators saw only this guide and the sheet, never the condition labels, the grader verdicts or the adjudication key. After the first pass one rule (`sign_error`) was applied differently across batches; the rule was clarified in the table above and the affected annotator re-checked its own rows. No label was edited by hand. The adjudication sheet was filled the same way: ten blind LLM annotator instances read the 259 `reading` rows (about 26 each), and three more checked the 143 pre-filled `model-checkable` rows for findings that misread the letter (two verdicts changed, D347 and D394, each marked in the verdict cell). They saw this guide and their own rows only, never the adjudication key, so they could not tell which finding came from the verifier and which from the grader. After the first pass the annotators treated a misstated record fact ("no previous credit with us" when the record shows a Home Credit contract) in four different ways; the paragraph after the failure-modes table was added to settle it, and the affected annotators re-checked their own rows (one verdict changed, D076). No label was edited by hand.

Human agreement with these labels was not measured. After they were scored, Aditi spot-checked a random handful from both sheets and agreed with all she read; that check was informal (the rows were not recorded), and the report lists the unmeasured human agreement as a limitation.
