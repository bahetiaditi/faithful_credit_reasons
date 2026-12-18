# Can an LLM write a faithful credit rejection letter?

*faithful_credit_reasons: measuring LLM-written adverse-action reasons against the model that made the decision.*
Aditi Baheti, December 2026. Code, results and the full specification: [README](../README.md),
[REFERENCE.md](../REFERENCE.md), [model card](MODEL_CARD.md), [case studies](CASE_STUDIES.md).

## Summary

A lender that rejects a credit application must tell the applicant the principal reasons, and those reasons must
accurately describe what its model actually scored. Banks would like LLMs to write these letters. This project asks
whether an LLM's letter is *faithful to the model*, and answers by using the model itself as ground truth. A
verifier reads the claims a letter makes (a reason, its direction, its rank, a number, a piece of advice), using an
LLM extractor, and then checks each one in code against the model, re-scoring the application for any advice ("applying for 11,000 instead
would likely change the outcome").

The model is a LightGBM credit default model, with monotone constraints on 79 features, trained out-of-time on Home Credit's 1.5 million applications
(test ROC-AUC 0.867). Four letter-writing conditions were run on the same 300 rejected test-week applicants, from an
LLM given the raw application (E0) to one that only puts code-chosen, verified facts into words (E2, E3). Three claims
were tested against rules fixed before any letter was written:

| Claim | Pre-registered verdict | What the numbers say |
| --- | --- | --- |
| 1. Ungrounded LLM letters are fluent but unfaithful | **Supported** | 0 of 300 E0 letters pass; 17% when the LLM is given the true reasons (E1); 83% at the first attempt when it only verbalises verified facts (E2), 100% after verify-and-regenerate |
| 1b. An LLM grader under-detects their errors | **Inconclusive** | Pooled over all letters the grader misses 13-16% of failing ones (the rule needed 25%); on E1 alone it misses 34%. It almost never sees infeasible advice or invented numbers (2-3%), and it fails 39% of good letters |
| 2. Grounding plus verification makes letters faithful, at a small readability cost | **Supported** on the verifier; **falsified** on the adjudicated verdicts | 83% of E2 and 86% of E3 letters pass at the first attempt; 100% after verify-and-regenerate, but that final 100% is checked by the same verifier that drove the regeneration. An independent reading puts them at 89-90% (an upper bound). No readability cost: grounded letters are half as long and two grades easier |
| 3. Upstream ML choices (monotone constraints, the SHAP reference) set explanation quality | **Falsified** | Every effect is under 2 points; the one design choice that matters is reporting reasons as groups, not features (+18.7 points of stability) |

The result I would defend in an interview is narrower and more useful than the headline: **letting code decide the
reasons and the LLM only phrase them removes fabrication, omission and invalid advice almost entirely, but a verifier
built on extracted claims has blind spots of its own, and a letter is only as faithful as the checks behind it.**

## 1. The problem

US Regulation B requires that the reasons in a rejection letter "relate to and accurately describe the factors
actually considered or scored by the creditor", and the CFPB has said that a complex model does not excuse a lender
from this. India's regulator is moving towards lifecycle model-risk rules that cover AI models. Either way, *is this
explanation true to the model?* is a governance question, not a style question.

Prior work on LLM explanations of model decisions (Explingo, XAIStories) turns SHAP values into narratives and grades
them with another LLM that reads the narrative against the SHAP table. Two things are missing. Nobody checks the
claims against the model itself, so advice like "reducing your debt would get you approved" goes unverified even
though only re-scoring can confirm it. And users find these narratives convincing whether or not they are right;
in credit, a convincing wrong reason is a compliance failure.

## 2. The model the letters must be faithful to

**Data.** Home Credit's Credit Risk Model Stability benchmark: 1,526,659 applications decided between January 2019
and October 2020, with bureau, previous-application and applicant tables aggregated to one row per application. The
split is out-of-time: training on weeks 0-63 (pre-pandemic), validation on 64-77, test on 78-91. The default rate
falls from 3.3% to 2.1% across the split, and the data cannot say why. Three leakage problems were found and fixed
while building the features: bureau retrieval dates recorded after the decision, calendar years stored as raw numbers,
and, the one that mattered, 22.4 million bureau payment rows dated after the decision, worth 0.010 of scorecard AUC.

**Whose outcomes these are.** Home Credit only observes repayment for loans it granted, so every application here
was approved by Home Credit at the time. The "rejected applicants" in this study are applications this model would
reject at its own cut-off, not people the lender actually turned away. That is the standard limitation of building a
scorecard on booked loans (no reject inference was attempted), and it means the fairness and recourse numbers describe
this model's decisions on Home Credit's approved population.

**Models.** Three are kept side by side: S0, a weight-of-evidence logistic scorecard (the model a bank's validation
team already trusts); G1, LightGBM on 453 features; and G2, the same with monotone constraints on the 79 features
whose direction of risk was declared and confirmed on training weeks. G2 is the production model. On the test weeks,
read once at the end, G2 reaches ROC-AUC 0.867 (G1 0.868, S0 0.807); the constraints cost 0.0008 of AUC. The
probability of default is calibrated on validation weeks and runs slightly high on test (mean 2.46% against 2.12%
observed), and the threshold (PD 4.37%) is set to approve 85% of validation applicants, a policy choice. No judged
group falls below the four-fifths approval line, but calibration differs by group (observed over predicted default
0.71 for women, 1.14 for men, 1.78 under 25), and dropping the protected proxies does not close the gap. The
[model card](MODEL_CARD.md) has the rest.

## 3. Turning a model into checkable reasons

**Attributions.** Interventional TreeSHAP on G2's log-odds, implemented from scratch because the shap library refuses
interventional mode for models with categorical splits (the implementation matches brute-force Shapley values to
1e-15). The reference population is explicit: *R-approved*, training applicants the model approved but only just,
which answers the applicant's real question, "what separates me from someone who was approved?".

**Reason groups.** A reviewed map puts each of the 453 features into one of 27 groups a customer can understand
("How late your payments have been", "The amount and terms of the credit you applied for"), each with a mutability
and a nameable flag. A group's attribution is the sum of its members', so it stays exact. Masked fields (published
only as hashed codes) and household composition (a proxy for family status) can never be named; when they rank among
the top reasons, the letter must say that other information also contributed. The **true adverse set** is the top 4
groups pushing towards default: the ground truth every letter is scored against.

**Recourse.** Five levers, each a consistent change across every feature it touches (apply for a smaller amount, pay
down debt, clear arrears, pause applications for 30 days, document more income), bounded by what approved applicants
look like. For each rejected applicant the search finds the smallest change on each lever that flips the decision,
confirmed by re-scoring. Recourse exists for half of rejected applicants.

**The faithfulness contract.** A letter passes if and only if every checkable claim in it is true of the model and
no failure mode is triggered. Nine failure modes are defined: omission (a true reason missing), fabrication (a reason
not in the adverse set), sign error (an unsupported direction), rank inflation, invalid recourse (does not flip on
re-score), infeasible recourse (cannot apply to this applicant), a protected attribute, invented specificity (a number
not in the record) and masked-field confabulation (giving a hashed code a meaning). The verifier is plain Python: an
LLM extractor reads the letter's claims into JSON, and code checks each one against the model.

## 4. Four ways to write the letter

| | The writer is given | It must output | What it isolates |
| --- | --- | --- | --- |
| **E0** | The model's 40 most important features overall (by gain, the same 40 for everyone), with this applicant's values and descriptions | A free-text letter | The naive deployment: "here is the application, write the rejection" |
| **E1** | The true reasons with their shares | A free-text letter | Whether knowing the right reasons is enough |
| **E2** | The true adverse set and supported directions only | A letter plus its claims as JSON; verified, regenerated up to twice with the errors, then a template | Whether making the LLM a verbaliser makes letters faithful |
| **E3** | E2 plus recourse sentences already re-scored | As E2 | Whether actionable advice can be made faithful too |

The writer is gpt-oss-120b at temperature 0 for every condition. The conditions differ in their instructions as well
as their inputs: E2 and E3 are told these are the only reasons they may give and to write no number they were not
given, which E0 and E1 are not, so part of the grounding effect below is the instruction, not only the input. The
extractor is Gemma 4 31B (recall and precision 97.1% on a held-out set of 34 claims in hand-built test letters, not
measured on the study's own letters), with Qwen3-235B as a counted fallback that was never needed in the final run. An Explingo-style
grader, DeepSeek-V3.2, grades every letter; it was built to be strong rather than a straw man, seeing the applicant's
attribution table, the true reasons marked, the groups that may not be named and the directions the model supports.
Using four model families (OpenAI writes, Google reads, DeepSeek grades, and a fourth, below, adjudicates) keeps any
judge from sharing a model with what it judges. The whole run, 1,200 letters and 3,170 calls, took 127 minutes and
cost $1.58.

## 5. Protocol

The 300 applicants were drawn from the rejected test-week applicants, stratified by their first reason, and frozen by
fingerprint before any letter was written; 15 of them, in all four conditions, form the annotated subset. Every
threshold in the decision rules below was committed beforehand. Intervals are 95% percentile bootstraps over
applicants; conditions are compared on the same applicants with exact McNemar tests.

| Claim | Supported if | Falsified if |
| --- | --- | --- |
| 1 | E0's pass rate is at least 20 points below E2's, intervals not overlapping | E0 passes at least 90% |
| 1b | The grader misses at least 25% of verifier-confirmed failures | Cohen's kappa with the verifier is at least 0.8 |
| 2 | E2 and E3 pass at least 95%, with no sign errors and no protected attributes | E2 passes under 90% |
| 3 | A monotone-constraint or reference effect of at least 10 points | No effect reaches 5 points |

Where the grader and the verifier disagree (402 of the 1,200 letters), a third reading decides. The plan was to
adjudicate by hand. In the event, the 60 annotated letters and all 402 disagreements were labelled by **blind LLM
annotators**, from a fourth model family: each saw only a written labelling guide and its own rows, never the
condition or which judge said what. Of the 402, the 143 that turn only on recourse or numbers came pre-filled with the
answer re-scoring the model gives, and were checked for misreadings rather than labelled from scratch. Two rules were clarified mid-way when annotators applied them unevenly, and the affected annotators
re-checked their own rows; no label was edited by hand. I spot-checked a random handful and agreed with all of them,
but human agreement with the annotator was not measured, and every adjudicated number below carries that caveat.

## 6. Results

### Claim 1: ungrounded letters are unfaithful (supported)

![Faithful letters by condition](../results/c26/figures/faithfulness.png)

Not one of the 300 E0 letters passes. They read like ordinary rejection notices (see Case 2), but their stated
reasons match the model's only a third of the time (precision 35.7%, recall 37.3%), and they fail in every way at
once: fabrication 98%, omission 97%, infeasible advice 93%, numbers not in the record 83%, invalid advice 71%, a
protected attribute 35% (mostly "retired", copied from the income-type value). Giving the writer the true reasons
(E1) fixes the reasons (precision and recall 99%) but not the advice: only 16% of its 732 recourse claims re-score as
valid, and 17% of letters pass. Making the LLM a verbaliser (E2) changes this: 83% of E2 letters pass at the first
attempt, before any regeneration, 66 points above E1 [60, 71] on the same applicants. That is the effect of grounding
(the input and the stricter instructions together), before the loop. After verify-and-regenerate, every E2 and E3
letter passes the verifier; claim 2 below says what that final 100% is worth.

![Failure modes by condition](../results/c26/figures/failure_modes.png)

![Why ungrounded recourse fails](../results/c26/figures/recourse_failures.png)

Bad advice is the failure that survives knowing the right reasons. In E1 the largest category is advice that is not
a lever at all ("pay on time"), then advice that does not apply to this applicant (clearing arrears they do not have),
then changes that no amount within realistic bounds would make work. Every recourse claim in E2 (5) and E3 (194)
letters re-scores as approved.

### Claim 1b: an LLM grader under-detects errors (inconclusive)

![What the grader names](../results/c26/figures/grader_detection.png)

At the letter level the grader is better than the claim predicted: it misses 86 of the 550 letters the verifier
fails (15.6% [12.7, 18.5]), under the 25% bar, with kappa 0.35, so the pre-registered rule is inconclusive. Read by
failure mode, the gap the claim was about is plain. The grader names omission and fabrication almost every time
(97%, 90%), because those are visible in the text it is given. It names infeasible recourse in 3% of the letters that
have it and invented numbers in 2%, because seeing those needs the applicant's record or the model. Its letter-level
miss rate looks good because E0 letters fail in so many ways that it catches them on reasons; every one of its misses
is an E1 letter whose only failure is advice. Within E1, the one condition where the verifier both passes and fails
letters, the grader misses 86 of 250 failing letters (34.4%) with kappa -0.03, above the 25% bar; the pre-registered
rule pools all conditions, so this is a secondary reading, not the verdict. It also fails 49% of the letters the
verifier passes, mostly by calling verified recourse amounts invalid. Part of that is the baseline's design: it is told
to fail advice that does not work but is not shown which changes re-score as approved, so its errors run in both
directions.

![Both judges against the adjudicated verdicts](../results/c26/figures/judges.png)

Against the adjudicated verdicts the picture is the same: the grader misses 13% of failing letters (kappa 0.48), and
claim 1b stays inconclusive.

### Claim 2: grounding plus verification (supported on the verifier, falsified on adjudication)

The number to lead with is the first attempt: **83% of E2 and 86% of E3 letters pass before any regeneration.** After
up to two regenerations, every letter passes the verifier, with no sign error and no protected attribute it can see,
so the pre-registered rule says supported. But that final 100% is true by construction: the last check reads the final
letter with the same extractor and verifier that decided the loop, so it can only confirm the loop's own last verdict.
It shows the loop always terminates in a letter the verifier accepts, not that the letter is faithful. Two independent
readings disagree. On the 30 annotated E2 and E3 letters, drawn at random before the run, the blind annotator passes
25 (83%). The annotators failed 64 E2 and E3
letters that the verifier passed, putting the adjudicated pass rate at **89% for E2 and 90% for E3**, below the 90%
line that falsifies the claim, with 35 sign errors. That rate is an upper bound, since letters both judges passed were
never re-read.

Two blind spots account for nearly all of it. The first is **"your credit history is limited"**: the true reason is
"Length and extent of your credit history", the model supports no direction for it, and "limited" asserts "too
little". The extractor does not read an adjective as a direction claim, so the verifier never sees it. The second is
**generic advice** ("improve your payment history") offered when no change would get the applicant approved: the
extractor does not read it as recourse. If "limited" is not counted as a direction, the 33 verdicts that rest on it
alone reverse, E2 and E3 pass 95%, and claim 2 is inconclusive rather than falsified. I report both, and I did not
change the verifier after seeing the results, because that would mean re-running the letters it judged.

![The readability cost of faithfulness](../results/c26/figures/cost.png)

The "small readability cost" in claim 2 turned out to be no cost at all on these measures. Grounded letters are less
than half as long (73-78 words against 175-179) and about two grades easier to read (Flesch-Kincaid 7.2 against 9.1).
The annotator's clarity ratings (1-5) were similar across conditions (E0 3.5, E1 4.0, E2 3.9, E3 4.1).

### Claim 3: upstream ML choices (falsified)

![Claim 3 on test weeks](../results/c26/figures/claim3.png)

On 5,000 rejected test-week applicants, monotone constraints (G2 against G1) change range validity, the share of
recourse where every larger change also stays approved, by +1.6 points, and the stability of reasons under retraining
and small perturbations by under 2 points. The reference population (R-approved against R-all) moves stability by
about 1 point. No effect reaches 5 points, so claim 3 is falsified, on validation weeks as on test weeks. What does
matter is the unit of explanation: reasons reported as groups survive retraining 18.7 points better than reasons
reported as single features. That was measured beside the claim, not as part of it, and part of it is mechanical:
a top 4 drawn from 27 groups overlaps more by chance than a top 4 drawn from 453 features, and the comparison is not
chance-corrected.

Case 4 shows why the monotone effect is small. On the 300 letter applicants, only 2 of the 103 with a single-change
recourse under G1 have one that reverses further along the lever, and in the one shown, G2 reverses too: its
constraints are set feature by feature, while cutting the loan amount also moves the ratios built on it. What protects
a letter here is not the model but the sentence: E3 offers only the exact amount that was re-scored ("Applying for
11,000 instead"), never "11,000 or less".

## 7. What the verifier gets wrong

The verifier is the instrument behind claims 1 and 2, so its errors matter. Three audits:

- **Against the annotator on the 60 annotated letters**, the cleanest comparison because every one of them was read
  from scratch, the verifier agrees with the annotator on 88% of letters, kappa 0.77. It agrees on every fabrication (15 of 15) and on the
  annotator's 13 omissions, flagging 2 more the annotator did not, and on protected attributes (7 of its 8). It misses all 12 of the annotator's sign errors and a third of the
  recourse failures: the two blind spots above. On invented numbers the two disagree both ways (8 verifier-only, 5
  annotator-only).
- **Against the adjudicated verdicts**, it misses 15% of failing letters and almost never fails a good one (1 of 552);
  kappa 0.83. That kappa flatters it: 143 of the 402 adjudicated letters were settled by re-scoring the model, which
  the verifier also does, and the 798 letters both judges agreed on were never re-read.
- **Its protected-term lexicon has false positives.** It matched "age" in "allow recent rejections to *age off* your
  record" in 25 letters, 21 of them in E1, which makes E1's protected-attribute rate 10.3% as measured but 3.3% in
  fact. Three E1 letters fail on that match alone, so E1's true pass rate is 17.7% rather than 16.7%. No claim
  decision changes.

These are the checks I would add first in a deployment: read adjectives on the reasons as direction claims, treat any
advice sentence as a recourse claim that must verify, and replace the word list with a check that knows "age off"
from "your age".

## 8. Case studies

[docs/CASE_STUDIES.md](CASE_STUDIES.md) has four letters, each chosen by a stated rule rather than by reading them,
with every recorded number redacted. A clean E3 pass that offers no advice because none would work. The E0 letter the
grader rated highest, which reads as a plausible notice while omitting the model's top reason and inventing two
others. An E0 letter that gives a masked field a meaning, which the grader did not flag. And the G1 recourse that
stops working if the applicant goes further.

## 9. Limitations

- **The adjudicator is an AI.** The annotation and adjudication were done by blind LLM annotators with a written
  guide, not by a person, and only spot-checked by me. The annotator is a model family apart from the three under
  study, but a measured human agreement rate is the first thing to add, and the adjudication labels themselves stay
  local with the letters.
- **The model is built on booked loans.** Outcomes exist only for loans Home Credit granted; no reject inference was
  attempted, so "rejected applicants" are approved loans this model would reject.
- **Some bureau values may still carry post-decision information.** Where a bureau event date fell after the
  decision, the build nulls the date but keeps the value recorded with it (for example a contract's maximum days past
  due). The bureau snapshot was taken up to about a month after each decision, so some of these values may include a
  few weeks of later behaviour. Its effect on AUC was not measured; the fix is to null those values too and refit,
  which was left out of this study.
- **The claim extractor was validated on 34 hand-built claims,** not on the study's own letters, and both of the
  verifier's blind spots come from what it is told to extract.
- **Some analyses were added after the results.** The adjudicated claim-2 decision, the sign-error sensitivity, the
  verifier audit and the mode-level reading of the grader are secondary analyses chosen after seeing the
  pre-registered ones. They are labelled as such and change no pre-registered verdict.
- **One writer model, one prompt per condition, temperature 0.** Other models, or the same one sampled, may fail
  differently.
- **The letter set is drawn from a 50,000-application sample,** because applicant-level data could not leave the
  competition environment otherwise; its top-4 reasons match the full-data reasons for 93% of applicants.
- **The verifier is my own instrument,** and E2 and E3 were regenerated against it. The first-attempt rates and the
  adjudication are the independent checks.
- **Unknown country, currency and exact target definition** limit what any number means for a real portfolio, and the
  model is fitted before the pandemic and used after it.

## 10. What I would do next

Measure human agreement with the annotator on a seeded sample that includes letters both judges passed. Null the
post-decision bureau values and refit, reporting the change in AUC. Measure the extractor on claims hand-labelled from
the study's own letters. Close the verifier's two blind spots and re-run the
letters, reporting it as a new experiment rather than a fix to this one. Run E2 with two or three other writer models
to see whether the remaining failures belong to the method or to gpt-oss. Add a "range-valid" check so a letter may
promise "or more" only when every larger change also re-scores as approved.

## Reproducing

Every number here comes from a committed results file produced by a numbered smoke script (`scripts/smoke_cNN.py`);
the build log in [REFERENCE.md](../REFERENCE.md) records each run, its commit and its output. Tests run on synthetic,
competition-shaped fixtures with no download. The competition data, the 50,000-application sample, the letters and the
annotation sheets are not redistributed.
