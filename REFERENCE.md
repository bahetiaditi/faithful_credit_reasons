# Project 3 — Faithful Credit Reasons: Reference

Nov 26, 2026 · @aditi

## 0. How to use this document

This is the single source of truth for Project 3. Read Sections 1–3 once before writing code; they hold the thesis and the contract everything else serves. Sections 4–8 are the technical specification. Section 10 is the commit plan, worked through linearly. Sections 12–14 are for shipping and interviewing. Amend this document whenever reality diverges from it, including when something did not work.

There is no deadline. Phases are ordered by dependency, not calendar; a phase is done when its exit criteria are met.

**Repository name:** `faithful_credit_reasons`. It states the thesis in three words and reads well as a resume link. The Python package inside it is fcr.

### 0.1 Working method: git + Kaggle

**Decision: code lives in git from commit 1, as a tested Python package. Kaggle notebooks are thin drivers that install that package at a pinned commit and run the heavy jobs.** Notebooks are committed into `notebooks/` as each phase finishes, not dumped at the end.

Why not run everything in notebooks and upload at the end:

- Commit history is part of the portfolio. Interviewers who open the repo see how the work was built; one end-of-project notebook dump erases that signal.
- Notebook logic cannot be imported. The explanation layer (Section 6) must call the exact feature pipeline and model that the ML layer trained; a shared package guarantees that, copy-pasted cells do not.
- Notebooks resist tests and clean diffs, and Project 2's commit-plus-smoke workflow already works for you.

How the two halves connect:

1. Every commit is a logical unit with `pytest` passing on your MacBook. Tests use **synthetic fixtures generated in code** that mimic the competition schema, so a clean clone tests without the data.
2. Data-heavy smoke runs happen on Kaggle. A driver notebook clones the repo, checks out the pinned commit, installs the pinned lock (requirements.txt, so Kaggle runs the same versions as the Mac), then runs `pip install -e`, executes `scripts/smoke_cNN.py`, and you paste the output back (exact cell in `notebooks/README.md`). Pinning the SHA makes every Kaggle run traceable to a commit. A plain `pip install git+…` was the first plan, but it copies only the package, so `configs/` and `scripts/` would be missing. Kaggle notebooks need **Internet: On** in settings, which requires a phone-verified account.
3. Heavy artifacts (feature parquet, trained models, attribution tables) are saved as **private Kaggle Datasets**, versioned, and attached to later notebooks. Only small derived results (metrics JSON, figures, tables) go into git.
4. For local iteration, a Kaggle script exports a **stratified sample of about 50k cases** as parquet that you download into a gitignored `data/` folder.
5. Raw competition data never enters git. Competition data is typically licensed for competition use; check the rules page before publishing any derived dataset.

The per-commit delivery stays as in Project 2: changed files as a zip with repo-relative paths, the full command set, you run tests and smoke and paste output back, and this document is amended after every commit.

### 0.2 Where things stand (handover, 2026-11-30)

**Phases 0, 1 and 2 are done (C1–C13), and so is C14; the last pushed commit is 48992d2 (C15–C17 rerun on the revised map, C17.1 and C18 results); Phase 3 is done.** The feature dataset in use is the C5.3 rebuild, built at **a04a6f3** (453 features after screening). G1, G2 and S0 were all trained on it, as recorded in results/c09, c10 and c11 (dataset\_commit a04a6f3). The production model is G2, the monotone LightGBM, with sigmoid calibration and τ = 4.37% (raw log-odds threshold −2.9466; 85.0% approved).

**Kaggle.** The notebook fcr-build runs smoke\_c05 and then smoke\_c07 --clean-working, and its output holds fcr\_features/ and fcr\_sample.zip. The notebook fcr-models takes three inputs: the fcr-build output, the Dataset fcr\_models\_dataset (saved models: g1, g2, s0.pkl and the calibration JSONs) and the competition. After any commit that saves new models, make a New Version of fcr\_models\_dataset from the fcr-models output. Scripts find models through $FCR\_MODELS\_DIR and features through $FCR\_FEATURES\_DIR, and otherwise search /kaggle/input.

**Local (Mac).** The repo has a .venv. Install the 50k sample with smoke\_c07.py --local --bundle \~/Downloads/fcr\_sample.zip; it goes to data/ and is never committed. Run python -m pytest -q before each commit (387 tests pass with C14.1).

**Next, in order:**

1. Done in C14.1 (4cea053): fix the model-card test that collided with the committed results/c14, and make lgb\_frame map category values outside the training levels to missing explicitly (pandas 3 deprecates the silent version; scores do not change).
2. C14 is done (build log). Additivity holds to 4e-14 on 5,000 rejected validation applicants. The top 4 features carry only 21% of each applicant's push toward default, so the C15 reason groups carry the explanation.
3. Phase 3 is done, and it holds on the revised map (48992d2): claim 3 is provisionally falsified on validation weeks (C17), and grouping (M3) is the upstream choice that mattered. C15.2 and C17.1 are done: the map has had an independent review (a human sign-off column stays open in docs/REASON\_GROUPS\_REVIEW.md), and the refits show the protected proxies can be dropped at no cost without closing the calibration gap. Phase 4 has started: C18 (claim schema, verifier, prohibited lexicon, template letter) is done, with every template letter passing and every injected failure mode caught. C19 (conditions E0 and E1 and the claim extractor) is delivered; it runs on the Mac with the pinned models.
4. The June-2019 training-window ablation, any time before C23.
5. Phases 4–6 (C18–C28) as in Section 10.

**Each commit follows the same steps.** The code is delivered as a zip with repo-relative paths, and Mac commands come with no inline # comments. The user runs them and pastes the output back, then REFERENCE.md is re-exported from this doc and the commit-log row in Section 10 is filled with the real results. Only aggregates go in results/, and no applicant-level data leaves Kaggle except the 50k sample.

## 1. Thesis

### 1.1 The one-sentence version

Lenders must tell rejected applicants reasons that accurately describe the factors their model actually scored, and banks now want LLMs to write those reasons; this project builds an out-of-time-validated credit default model on Home Credit's 2024 stability benchmark plus an LLM reason-writing layer, and **uses the model itself as ground truth** to measure whether LLM-written explanations are faithful — then shows which design choices, in the model and in the generation pipeline, make them so.

### 1.2 Why the obvious version is not worth building

"Home Credit + LightGBM + SHAP plots" is one of the most common credit portfolio projects on Kaggle. "An LLM turns SHAP values into plain English" also already exists as published work (Explingo, XAIStories; Section 2.3). Building either again is a competent tutorial, not a differentiator.

### 1.3 What is actually unsolved

Prior LLM-narrative work grades narratives with another LLM, checking the text against the SHAP table. Two gaps remain:

- **Nobody checks the claims against the model.** A narrative can match the SHAP table and still give recourse advice ("lowering your debt by X would get you approved") that is false when you re-score the model. Only the model can verify that.
- **Fluency hides unfaithfulness.** Users find LLM narratives convincing whether or not they are right (Section 2.3). In credit, a convincing wrong reason is a compliance failure, not a style issue.

Credit adds constraints general XAI work ignores: masked or hashed features that cannot be named to a customer, protected attributes that must never appear as a reason, and the choice of reference population, which silently changes which reasons come out.

### 1.4 The three claims this project will make

1. **Ungrounded LLM explanations of credit decisions are fluent but measurably unfaithful.** They produce sign errors, fabricated factors and invalid recourse, and an LLM grader under-detects these relative to model-in-the-loop verification. *(Measured: faithfulness metrics, Section 7; grader-vs-verifier agreement.)*
2. **Structured grounding plus deterministic verification makes explanations faithful at a small readability cost.** *(Measured: conditions E0–E3.)*
3. **Explanation quality depends on ML design choices upstream.** Monotone constraints and the reference population change reason stability and recourse validity, at a measurable AUC cost. *(Measured: ablations M1–M3, Section 7.4.)*

Claim 3 is what makes this an ML-plus-GenAI project rather than an LLM bolted onto a Kaggle model: the explanation layer's quality is shown to depend on decisions made in the model.

## 2. Why banks care, and where this sits

The US rule for rejection reasons is, in effect, a faithfulness requirement: reasons must match what the model actually scored. India's regulator is moving toward lifecycle model-risk rules that explicitly cover AI/ML. Both make "is this explanation true to the model?" a governance question, which is exactly what this project measures.

### 2.1 Regulatory anchors

| Source | Jurisdiction | What it says | What it means here |
| --- | --- | --- | --- |
| [Regulation B commentary, §1002.9(b)(2)](https://www.consumerfinance.gov/rules-policy/regulations/1002/2023-08-29/interp-9/) | US | Specific reasons must relate to and accurately describe the factors actually considered or scored by the creditor | The faithfulness contract (Section 3) operationalises this sentence |
| [Regulation B commentary (2026-06-30 version)](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-06-30/interp-9/) | US | No fixed number of reasons is mandated, but more than four is unlikely to help the applicant | Letters carry at most 4 principal reasons |
| [CFPB Circular 2022-03](https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms) | US | Complex algorithms do not excuse a creditor from giving specific, accurate reasons | Motivates using a complex model *and* proving its reasons are accurate. Check the circular's current status before citing it in interviews |
| [RBI FREE-AI Committee Report](https://www.rbi.org.in/scriptS/PublicationReportDetails.aspx?ID=1306) (13 Aug 2025) | India | 7 sutras and 26 recommendations; sutras include Understandable by Design, Accountability, Fairness and Equity | Interview framing for Indian banks: "aligned with", never "compliant with" |
| [RBI draft Guidance on Model Risk Management](https://www.rbi.org.in/SCRIPTs/BS_PressReleaseDisplay.aspx?prid=63006) (24 Jun 2026) | India | Lifecycle model-risk principles covering validation, monitoring and change management, including third-party and AI/ML models; comments closed 24 Jul 2026 | The model card and monitoring in Section 5 mirror these lifecycle stages. Check whether it has been finalised |

Open question: whether RBI's Fair Practices Code requires lenders to give rejection reasons in writing. Verify the current text before using it as an Indian analogue to Regulation B.

### 2.2 What a bank interviewer recognises

- **Out-of-time validation and drift**, the way model validation teams test credit models.
- **Monotone constraints and reason codes**, the language of scorecard practitioners.
- **Calibrated probability of default (PD)**, because PDs feed pricing and provisioning, not just ranking.
- **A model card with limitations**, the artifact a model-risk reviewer asks for first.
- **Faithful customer communication**, the exact worry that blocks GenAI deployment in regulated lending.

### 2.3 Prior work and the gap

| Work | What it did | Gap this project fills |
| --- | --- | --- |
| [Explingo](https://arxiv.org/abs/2412.05145) (Zytek et al., IEEE BigData 2024) | An LLM Narrator turns SHAP explanations into narratives; an LLM Grader scores accuracy, completeness, fluency and conciseness | Grading is LLM-on-text. We verify every claim against the model, including re-scoring for recourse, and test whether an LLM grader misses errors |
| [XAIStories (Martens et al., 2025), as summarised here](https://arxiv.org/pdf/2605.23867) | Users found SHAP and counterfactual narratives more convincing than raw explanations in 93% and 90% of cases | Convincing is not correct; we measure persuasive-but-unfaithful output directly (condition E0) |
| [FinRegLab / Stanford GSB white paper](https://finreglab.org/wp-content/uploads/2023/07/FRL-ML-EWP_July2023.pdf) (Jul 2023) | Compared explainability tools on whether they gave consistent answers to the same question about the same underwriting model, including for adverse action | We extend the consistency question to the LLM layer and to upstream modelling choices (claim 3) |

Also relevant: the counterfactual and recourse literature (Wachter et al. 2017; Ustun et al. 2019; DiCE, Mothilal et al. 2020) and the Shapley-baseline literature (Sundararajan & Najmi 2020), listed in Section 14. MIT's write-up of Explingo notes that adding more style guidelines to the narrator made it more likely to introduce errors ([MIT News](https://alumcommunity.mit.edu/news/1086934)). That is a direct motivation for letting the LLM only verbalise, never decide, in condition E2.

## 3. The faithfulness contract

**An explanation is faithful if and only if every checkable claim in it is true of the model, and the checks are run by code against the model, not by an LLM reading the text.** This is the analogue of Project 2's agency contract: it is falsifiable, it is decided before any results exist, and the project can fail it.

### 3.1 Objects

For applicant *i* the system holds:

- the trained model *f*, its calibrated PD *p(x)*, and the decision threshold *τ* (reject if *p ≥ τ*);
- the TreeSHAP attribution vector *φᵢ* in log-odds space, computed against a stated reference population *R* (Section 6.1);
- a **reason-group map** *G* that bundles raw features into human concepts (for example, all days-past-due features into "recent missed payments"). A group's attribution is the sum of its members' attributions;
- the **true adverse set**: the top *k ≤ 4* groups with positive attribution (pushing toward default), ranked by size.

The true adverse set is computed deterministically. It is the ground truth every generated explanation is scored against.

### 3.2 Claim types and how each is verified

| Claim type | Example in a letter | Verified by | Passes when |
| --- | --- | --- | --- |
| Factor | "Your recent missed payments affected the decision" | Lookup in the true adverse set | The group is in the set |
| Direction | "Your outstanding debt is too high" | Sign of the instance's attribution, plus a local check that moving the feature that way lowers *p(x)* | Both agree with the stated direction |
| Rank | "The main reason was…" | Position in the true adverse set | The group is ranked 1 |
| Recourse | "Reducing outstanding debt below X would likely change the outcome" | **Re-scoring the model** with that one change | New *p < τ*, and the change is feasible (Section 6.4) |
| Quantity | "You missed 3 payments" | The applicant's actual feature values | The number matches the input |
| Prohibited | Any mention of age, sex, family status or disability-related income type | Lexicon plus structured-output check | Never present |

Claims come out of the LLM as structured JSON (claim type, reason-group ID, direction, value) alongside the prose. For conditions where the LLM writes free text (E0, E1), a separate extractor turns prose into the same JSON, and its extraction accuracy is itself spot-checked by hand.

### 3.3 Named failure modes

1. **Omission**: a true top reason is missing from the letter.
2. **Fabrication**: a factor appears that is not in the adverse set, or not in the model at all.
3. **Sign error**: the direction is backwards ("too low" when higher values raise risk).
4. **Rank inflation**: a minor factor is presented as the main reason.
5. **Invalid recourse**: the suggested change does not flip the decision when the model is re-scored.
6. **Infeasible recourse**: the suggestion requires changing something immutable or unrealistic (age, past delinquency).
7. **Prohibited attribute**: a protected characteristic appears as a reason.
8. **Invented specificity**: a number or date that is not in the input.
9. **Masked-feature confabulation**: the LLM gives a hashed category a made-up meaning (Section 4.3).

### 3.4 Two levels of faithfulness, stated honestly

Factor, direction and rank claims are faithful **to the attribution**. TreeSHAP's attributions sum exactly to the model's output, but their meaning depends on the reference population, so this level is only as good as that choice. Recourse claims are faithful **to the model's behaviour**: re-scoring needs no attribution method at all. Keeping the two levels separate is what lets the project say which errors come from the LLM and which come from the explanation method.

### 3.5 What would falsify the claims

- If the ungrounded condition E0 already meets the faithfulness bar (Section 7.3), claim 1 fails, and we report it.
- If an LLM grader agrees with the deterministic verifier at Cohen's κ ≥ 0.8, the "graders under-detect errors" part of claim 1 fails, and we report it.
- If monotone constraints and the reference population change neither reason stability nor recourse validity, claim 3 fails, and we report it.

## 4. Dataset analysis: Home Credit – Credit Risk Model Stability

**The training base holds 1,526,659 applications with a 3.14% default rate, decided between January 2019 and October 2020 across 92 weekly buckets (WEEK\_NUM 0–91).** Features are spread over roughly 30 training tables at three depths. The competition's hidden test set is not available, so every reported number comes from an out-of-time split we cut from the training weeks. Figures below are from a public ETL write-up ([Zheng, 2024](https://jzheng1995.github.io/homecredit/01-home-credit-etl)) and competition summaries; C4 re-derives every one of them from the raw files.

### 4.1 Structure

- **Depth 0**: one row per `case_id` (static application and credit-bureau summary data).
- **Depth 1**: many rows per `case_id`, indexed by `num_group1` (previous applications, bureau contracts, related persons).
- **Depth 2**: indexed by `num_group1` and `num_group2` (for example, payment histories within each previous contract). Depth 1 and 2 must be aggregated to case level ([Plaksha project summary](https://ai3011.plaksha.edu.in/Spring%202024/PDFs/Krishna%20Sharma.pdf)).
- Files follow `{split}_{family}_{depth}[_{chunk}]`. Some families are **split by rows** across numbered chunks (`credit_bureau_a_2_0` … `_10`) that share columns and must be concatenated. The digit after the family name is the depth, so `person_1` and `person_2` are a depth-1 and a depth-2 table, not column splits (corrected in C1; the ETL write-up misread this). `fcr.data.naming` encodes the convention and fails loudly on any name that breaks it.
- A `feature_definitions.csv` file maps every column to a text description. It is the raw material for the reason-group map (Section 6.2).

| Table family | Depth | Content | Role in this project |
| --- | --- | --- | --- |
| `base` | 0 | `case_id`, `date_decision`, `MONTH`, `WEEK_NUM`, `target` | Labels and the time axis for splits |
| `static_0_*` | 0 | Internal application data | Core features |
| `static_cb_0` | 0 | Credit-bureau summary | Core features; some columns almost entirely missing |
| `applprev_1_*`, `applprev_2` | 1, 2 | Previous applications with this lender | Behavioural history |
| `person_1`, `person_2` | 1, 2 | Applicant and related persons | Contains protected attributes (Section 4.4) |
| `credit_bureau_a_1_*`, `_a_2_*` | 1, 2 | External bureau contracts and payment history | Largest tables; heaviest aggregation |
| `credit_bureau_b_1`, `_b_2` | 1, 2 | Second bureau source | Behavioural history |
| `debitcard_1`, `deposit_1`, `other_1` | 1 | Account relationships | Minor features |
| `tax_registry_a/b/c_1` | 1 | Tax-registry records | Income-verification signals |

### 4.2 Column-name suffixes are transformation codes

The last letter of each column name tells you how the raw value was transformed ([Plaksha project summary](https://ai3011.plaksha.edu.in/Spring%202024/PDFs/Krishna%20Sharma.pdf)):

| Suffix | Meaning | Handling |
| --- | --- | --- |
| P | Days-past-due transform | Numeric; aggregate max/mean/last |
| A | Amount transform | Numeric; ratios to income or credit amount |
| D | Date | Convert to days before `date_decision`; never use raw dates |
| M | Masked categorical (hashed values) | Encode as categorical; **cannot be named to a customer** |
| T, L | Unspecified transforms | Inspect individually |

### 4.3 Data facts that shape the design

- **Imbalance:** 47,994 defaults out of 1,526,659 (3.14%), verified in C3. PR-AUC and calibration matter as much as ROC-AUC.
- **Missing values are nulls.** C4 counted zero empty strings in the parquet files; the ETL write-up's "(Empty string)" was an artefact of its CSV import. Of 464 feature columns, 62 are more than 95% missing (screened out), 140 are 50–95% missing and 173 under 10% (row level).
- **Masked placeholder:** `a55475b1` is the most frequent value in 53 of 63 masked columns, with a median share of 82%. No real category behaves like that, so it is read as null (`features.masked_missing_values` in the config). Masked values still can never be named to a customer, which is why failure mode 9 exists.
- **Dates:** all 57 date columns are ISO strings and all parse. Extremes include 1900-01-01, 1900-01-15 and 2098-01-15 (bureau contract end dates), which look like sentinels; C5 counts them before treating them as missing. 38 of 57 date columns hold values after the last decision date: some are scheduled dates (contract end, maturity) that may lie in the future, others are event dates (approval, creation, activation, last payment) that must not.
- **Target definition:** at least one unpaid payment within a set period, with day and amount tolerances (per the organisers' forum answer quoted in the ETL write-up). We do not know the exact window, which goes in the model card's limitations.
- **Metric gaming:** competitors gamed the official stability metric's slope term by adjusting test scores ([W&B write-up](https://wandb.ai/byyoung3/ml-news/reports/My-First-Kaggle-Challenge-Lessons-Learned--Vmlldzo3MDY0MTU3)). We report mean weekly Gini, its slope and residual spread as separate numbers, and never post-process scores by week.

### 4.4 Protected and sensitive attributes

C4 searched every column's name, definition and category values. It found 12 columns that carry a protected attribute: two sex columns (`sex_738L`, `gender_992L`, values F and M), five birth dates (`birth_259D`, `birthdate_87D`, `birthdate_574D`, `dateofbirth_337D`, `dateofbirth_342D`) and five family or marital status columns (`familystate_447L`, `familystate_726L`, `maritalst_703L`, and the masked `maritalst_385M`, `maritalst_893M`). Income type `incometype_1044T` was found only through its values `HANDICAPPED`, `HANDICAPPED_2` and `HANDICAPPED_3`, a disability proxy. One match, `equalitydataagreement_891L`, flags a change in socio-demographic data; it was reviewed and is not a protected attribute.

**Decision:** the 12 are excluded from the model's features and kept *only* for slice analysis. Income type stays a feature, because salaried, pensioner and self-employed carry real repayment information, but its disability codes are recoded to OTHER in the model matrix. None can ever appear as a reason (failure mode 7). The lists live in `configs/config.yaml`, and a test fails if a future EDA run flags a column that no list covers. Dropping a column does not remove proxies ("retired pensioner" carries age), which is why the slice analysis exists. Ablation M4 reports the AUC cost of exclusion.

**Proxies (C6).** Ten address columns are excluded as well: district and ZIP code of the current, contact, employer, registered and previous addresses (full list in `protected.proxy_columns`). Location is the textbook proxy for protected groups (redlining), and "your district" could never be given to a customer as a reason anyway. The columns are masked, so their predictive value cannot be inspected; ablation M4 measures the cost of excluding them together with the protected columns. The feature registry records each exclusion as `excluded:protected` or `excluded:proxy`, and a test fails if any feature built from either list reaches the model matrix.

**Income type and age (C8).** In the S0 scorecard, retired pensioners get the most points for income type (2.0% default rate in training, against 4.0% for employees), so "income type" is the first reason for 34% of declined validation applicants, and in practice it reads as "you are not a pensioner": an age proxy. On the final C8 dataset (a04a6f3) S0 no longer selects income type, because adding it flips another coefficient's sign, but G1 ranks it tenth by gain (1.8%), so the concern carries into the gradient-boosted models and their SHAP reasons. Regulation B lets an empirically derived system use age as long as older applicants are not scored down, so this is permitted, and income type carries real repayment information, so it stays. But it is a reason the applicant cannot act on. Three consequences: the reason-group map (C15) marks it not actionable and recourse never proposes changing it; the fairness slices (C12) report approval by age band; and the model card states it.

### 4.5 Out-of-time split

| Split | WEEK\_NUM | Decision dates | Applications | Defaults (rate) | Used for |
| --- | --- | --- | --- | --- | --- |
| Train | 0–63 | 1 Jan 2019 – 23 Mar 2020 | 1,282,082 | 42,524 (3.32%) | Fitting models |
| Validation | 64–77 | 24 Mar – 29 Jun 2020 | 92,870 | 2,255 (2.43%) | Early stopping, calibration, choosing τ |
| Test | 78–91 | 30 Jun – 5 Oct 2020 | 151,707 | 3,215 (2.12%) | Reported numbers; touched once |

Measured in C4; boundary dates are each week's first decision date. The WHO's pandemic declaration (11 Mar 2020) falls in week 63, the last training week, so the model is fitted entirely on pre-pandemic applications and validated and tested entirely on pandemic-era ones. That is a hard but realistic test. The cost is a small validation set: 2,255 defaults, with weekly volume down to 825 in week 68. Decision (C7): keep this boundary. Calibration and the threshold are then chosen on the same pandemic-era population the test set measures, which is the question a bank deploying a model actually faces; the cost is the small validation set, which the bootstrap intervals in Section 7.5 carry. The split is frozen in configs/split\_lock.json before any model is trained: week ranges, case and default counts, and a fingerprint of each split's case ids. Every load of the feature table checks it, so a changed config or a rebuilt table cannot move cases between splits.

### 4.6 Compute

C3 and C4 measured the scale: 17 families and 464 feature columns, with `credit_bureau_a_2` alone at 188.3M rows. Building the schema registry peaked at 16.5 GB of Kaggle's 31.3 GB. No case's rows span two chunk files in any chunked family, so C5 aggregates chunk by chunk and concatenates the results, which is exact. All raw-to-feature work runs on Kaggle with Polars lazy frames; the case-level feature table is saved as a private Kaggle Dataset and as a 50k-case sample for local work.

### 4.7 What changes over time

C4 found three kinds of drift; the figures are in `results/c04/figures/`.

- **Default rate.** It rises from 2.79% (Jan–Jun 2019) to 3.30% (Jul–Dec 2019) and 4.44% (Jan–mid Mar 2020), then drops to 2.61% in the first pandemic weeks and 2.12% in test. Calibration is therefore fitted on validation weeks, never on train. The data cannot say why the rate fell (tighter approvals, payment moratoria and a shorter observation window are all candidates); the model card says so.
- **Volume.** Weekly applications fell from 15–18k in early 2020 to 825 in week 68 (late April) and recovered to 12–18k by September.
- **Which tables exist for an applicant.** The three tax registries are one source supplied in turn by three providers: c covers Jan–Sep 2019, a covers Aug 2019–Apr 2020, b covers Apr 2020 onwards. Train has almost no registry b data and test has only b, so modelled separately their features would encode time rather than risk. C6 therefore harmonises them into one set (amount, date, employer). Bureau coverage also rises, from 55% in Jan 2019 to over 95%; `static_cb_0` goes from 69% to 100%; `person_2` falls from 100% to 46% by Oct 2020; and `other_1` appears only in 2020. These feed the PSI monitoring in Section 5.4 and are expected to surface as reason drift.

## 5. ML layer

**Three models are built on the same features: a logistic-regression scorecard (the industry benchmark), an unconstrained LightGBM, and a LightGBM with monotone constraints.** All three are calibrated, judged out-of-time, and documented in a model card. The goal is not to win the leaderboard; it is a model a validation team would accept, which the explanation layer can then be tested against.

For scale: one public student project reported test ROC-AUC of about 0.78 with LightGBM on this data ([Erdős Institute slides](https://erdosinstitute.org/_files/ugd/cfa4f1_d40a575c4123496087d3aa78018431c6.pdf)). Treat that as a sanity range, not a target.

### 5.1 Feature engineering

1. **Concatenate and aggregate per chunk.** Chunk files of a family are concatenated lazily; heavy families are aggregated one chunk at a time, which is exact because no case spans two chunks (C4).
2. **Clean first.** Read `a55475b1` as null in masked columns and treat sentinel dates (before 1901, or 2090 and later) as missing. C5 found 950 sentinel values in bureau contract dates and 3 in a birth date. Disability-coded income types are recoded in C6.
3. **Leakage control by date role** (`configs/date_roles.yaml`). Every date column has exactly one role. *Event* dates (the default) record something that already happened; a value after the case's own `date_decision` is set to null. *Scheduled* dates (contract end, maturity, first due date) may lie in the future and are kept. *Retrieval* timestamps record when the lender pulled data from a provider while processing the application, typically days after `date_decision`; they are dropped and never used. *Anchors* date a record's creation; a record whose anchor is after `date_decision` is dropped whole. Every date becomes days before `date_decision`. A test, and the real-data smoke run, assert that no event-date feature is negative. The retrieval role was added in C5.1, after the first real build showed bureau response dates almost entirely after the decision and an anchor on such a timestamp dropping half the tax registry. C5.1's lag profile then showed that every event-date column's post-decision values fall within 30 days of the decision, so the data snapshot was taken up to about a month after each application. Nulling those values is right, but pre-aggregated static\_0 fields (for example last-payment or days-past-due summaries) may already include up to a month of post-decision activity and cannot be cleaned row by row. This residual leakage risk is probed in C9 (train with and without the suspect static\_0 summaries and compare validation AUC and attribution), and the result goes in the model card. Dates split into a year column and a month column (T suffix) escaped these rules until C5.2: a raw year encodes the calendar (2018 is two years ago for a 2020 applicant, one for a 2019 one), a month alone means nothing, and one payment-year column reached 2021, after every decision. C5.2 composes each of the eight pairs into one date at the end of its month, then applies the event-date rules; end of month is the cautious choice, so anything in the decision month counts as possibly after it. Pairs were matched by name and confirmed by identical missingness, and the build re-checks that on every row. C5.3: the composed payment months then showed 28% of active-contract payment-history rows (18.5M) dated after the decision, mostly 3–12 months after, so they now anchor that table and such rows are dropped whole rather than having only their date nulled; the build reports how many dropped rows carried positive days past due, which says whether they were schedule entries or post-decision behaviour. They were both: 22.4M rows dropped, most with no days-past-due value, but 20.9% of the terminated-contract rows and 4.4% of the active-contract rows that had one showed positive days past due after the decision. Removing them lowered S0's validation AUC from 0.799 to 0.789, the measured size of that leak.
4. **Harmonise the tax registries.** Clean each provider's table with its own date rules, then map registries a, b and c onto one schema (amount, employer) before aggregating, so the features describe the applicant rather than which provider was active (Section 4.7). The merged schema has no date: registry a's only date is a retrieval timestamp, so a merged date would exist only for b and c and its absence would reveal the period.
5. **Aggregate depth 1 and 2** to case level. Numeric: count, mean, min, max (no "last" value: what `num_group1`'s order means is not documented); P-suffix (days past due) also gets the count of positive values. Booleans: share true. Categorical: mode and number of distinct non-null values. Every family: rows per case; depth 2 also distinct `num_group1`. `person_1` keeps the applicant's own row (`num_group1` = 0) and counts related persons, rather than averaging the applicant with relatives. Date roles (event, scheduled, anchor) are in `configs/date_roles.yaml`.
6. **Screen** (C6). Every statistic is measured on training weeks only, so validation and test never shape the feature set. In order: exclude protected and proxy columns (Section 4.4); drop features more than 95% missing; drop near-constant features (fewer than 1,000 non-null training rows differ from the most common value; a share rule at 99.5% dropped rare but populated delinquency features, see C6.1); then drop one of each numeric pair with |Spearman ρ| > 0.95. The correlation screen runs a fast rank-matrix pass over a 200k-case training sample and confirms every flagged pair with an exact pairwise-complete Spearman, because filling missing values can fake a correlation between two sparse columns. Of a confirmed pair it keeps the less-missing feature; ties go to the more explainable statistic (a table's row count beats a column's non-null count, because "number of previous applications" can be said to a customer). A feature that has already caused a drop is never dropped later, so every dropped feature names one that is kept. The configured ratios always win their ties, because each is a reason a lender actually gives ("excessive obligations in relation to income"); the raw amount that ranks the same way is dropped instead. Screening on training weeks also removes tables that exist only later: other\_1 appears only in 2020 and the two credit\_bureau\_b tables cover 2% of training cases, so all three are over 97.9% missing in training and contribute no features. Categorical features keep their 50 most frequent training levels; the rest become `__other__`. Every candidate, kept or not, gets a row in the feature registry with its family, source column, statistic, status and evidence (missing share, top share, ρ and partner).
7. **Ratios.** Four affordability ratios from A-suffix amounts: instalment to income, credit to income, total debt to income (income is the applicant's own row in person\_1) and instalment to credit. They are both predictive and explainable. A ratio is null when its denominator is missing, zero or negative, never infinite; a ratio whose inputs are absent is skipped, not faked. Ratios pass the same screens as every other feature.

Correlation pruning is an explanation decision as much as a modelling one. Shapley attributions split credit among correlated features, so near-duplicates make individual reasons look weaker and less stable than they are. Reason groups (Section 6.2) fix the remainder.

### 5.2 Models

| ID | Model | Why it is here |
| --- | --- | --- |
| S0 | WoE-binned logistic-regression scorecard on about 30 features (`optbinning`) | The benchmark banks still respect; its "points below maximum" reason codes are the classical reference for comparing SHAP-based reasons |
| G1 | LightGBM, unconstrained | Accuracy ceiling for this feature set |
| G2 | LightGBM with `monotone_constraints` on features with a clear economic direction | The candidate production model; tests whether monotonicity costs accuracy and improves explanations (claim 3) |

Rules that apply to all three:

- **No resampling and no class weighting by default.** Both distort probabilities; imbalance is handled by early stopping on AUC and by calibration afterwards.
- **Monotone directions come from a written table** (feature group → expected direction, with a one-line reason each), cross-checked against univariate default rates on train. A direction the data contradicts is investigated, not forced.
- **Tuning:** a modest Optuna search for G1 and G2 on the validation weeks, with a fixed trial budget in config. The test weeks are never used.

**How S0 is built (C8).** All on training weeks. Every non-masked feature is binned with optbinning (numeric bins forced monotone, so each feature's points move one way) and ranked by information value (IV). Features enter by IV through two gates: their WoE may correlate at most 0.6 with any chosen feature, and refitting with them added must keep every coefficient negative (higher WoE means lower risk). A positive coefficient means collinearity has flipped a sign, so the feature would *add* points for worse behaviour, which no reason code can explain; on the 50k sample this gate rejected 46 of the late-payment family. IV outside 0.02–0.5 is left out, the upper bound as a leakage alarm. Masked features are left out because a scorecard reason must be nameable. Points: 600 at 50:1 good:bad odds, 20 points to double the odds. Reasons are points below the maximum: for each feature, the points lost against the most any training applicant received; the four largest losses are the reasons.

**S0 on the real data (C8, final dataset a04a6f3).** 29 features; validation ROC-AUC 0.789 (Gini 0.577, KS 0.428) on 92,870 cases, train 0.770. Validation scoring above train is not overfitting (a scorecard has too few parameters for that); the validation weeks are a different population, with fewer defaults. First reasons among the 13,931 applicants below the provisional 85%-approval cutoff: largest overdue amount 45%, total amount of closed contracts 24%, maximum days past due on an active contract 23%. On the earlier dataset (3833f48) income type was the first reason for 34%; after the C5.3 rebuild the sign gate rejects it (adding it flips another coefficient), so S0 no longer uses it, while G1 still ranks it tenth by gain (Section 4.4).

**How G1 is built (C9).** LightGBM on all 451 features, including masked ones (Section 6.2 routes those to generic reason groups). Optuna TPE runs `model.optuna_trials` trials (40) on a 300k stratified training subsample at learning rate 0.1, each early-stopped on validation AUC and pruned against the median trial. The best parameters are refit on all training weeks at learning rate 0.05, with `min_data_in_leaf` scaled by the row ratio so the refit does not grow finer leaves than the search tested. Categories are encoded with C6's training levels, so codes mean the same in every split. The same run refits G1 without the 36 static\_0 "last" summaries (the C5.1 leakage probe) and reports their gain share and the AUC change.

**G1 on the real data (C9, dataset a04a6f3).** Validation ROC-AUC 0.853 (Gini 0.705, PR-AUC 0.169, KS 0.558), train 0.891, so G1 adds 0.064 AUC over S0 and PR-AUC rises from 0.097 to 0.169. The search's best trials sit near the upper bounds of `min_data_in_leaf` (3,000) and `lambda_l2` (30): the data wants heavy regularisation, but the top five trials differ by under 0.001 AUC, so the bounds were left as they are and G2 uses the same space for a like-for-like comparison. Refit: 914 rounds, `min_data_in_leaf` 8,334 after scaling. Gain is spread thinly: static\_0 34%, credit\_bureau\_a\_1 33%, previous applications 11%; no feature holds more than 3.1%. Two masked features (financial institution) are in the top 12, which Section 6.2 routes to generic reason groups. Leakage probe: the 36 static\_0 "last" summaries hold 9.9% of the gain and removing them changes validation AUC by 0.0007, so there is no sign they carry post-decision information. Test rows seen: 0.

**How G2 is built (C10).** `configs/monotone_directions.yaml` declares the expected direction for nine groups with a clear economic meaning (days past due, overdue amounts, late instalments, recent rejections and applications, affordability ratios: risk rises; instalments paid early, income, time since the last delinquency, length of employment: risk falls), each with a one-line reason. Groups whose sign is ambiguous without the column definition ("days before due") or that measure history length (row counts) are deliberately left out. Every matched feature is checked on training weeks: its Spearman correlation with default must have the declared sign, and default rate by quantile bin is saved for inspection; anything else is left unconstrained and listed. On the 50k sample 76 of 79 matched features were confirmed; the other three, including declared income, have |ρ| below 0.007, so in this population declared income says almost nothing about default. G2 is LightGBM with those 76 directions as `monotone_constraints` (method "intermediate"), tuned exactly as G1. The check: for 1,000 validation applicants, each constrained feature is varied over 20 training quantiles, and G2's PD must never move against the declared direction. On the sample, G2 had 0 of 76,000 such curves wrong and G1 had 51% wrong (12.8% by more than 0.1 percentage points of PD, up to 5 points), at no measurable AUC cost.

### 5.3 Calibration and the decision threshold

The probability of default (PD) must be a real probability, because pricing and provisioning use it directly. Calibration is fitted on the validation weeks only: the default rate falls from 3.3% in training to 2.4% in validation (Section 4.7), so a map fitted on training weeks would keep the models' upward bias. Each model gets one of three maps (none, Platt/sigmoid, isotonic), chosen by a rule fixed before the real run (C11): **the lowest out-of-fold Brier score on validation weeks**, ties to the simpler map. Because the same weeks also set the threshold, every "after" number is out-of-fold (5 folds within validation), never measured on the rows the map was fitted on. We report Brier score, log loss, expected calibration error (ECE, 20 equal-count bins, since almost every PD is below 10%), calibration slope and intercept, and a reliability diagram per model. On the real validation weeks (C11) the rule chose sigmoid for all three models: isotonic had slightly lower ECE but slightly higher Brier, with differences in the fifth decimal. G2's mean PD on validation falls from 2.74% raw to 2.43% calibrated, exactly the observed rate; out-of-fold ECE 0.0035 → 0.0016, slope 1.00, intercept 0.00. The production threshold is raw log-odds ≥ −2.947, τ = 4.37%: 85.001% of validation applicants approved, the rejected group defaults at 10.1% against 1.1% for the approved, and it holds 62.5% of all validation defaults (G1 64.0%, S0 51.2% at their own 85% thresholds).

The decision threshold τ is a **policy choice, not an ML result**. It is set so the validation-week approval rate equals a configured target (default 85%), and the model card says so. Everything in the explanation layer is computed for applicants with PD ≥ τ. In code the rule is written on the production model's raw log-odds: reject when raw ≥ s\_τ, where s\_τ is the midpoint between the last approved and first rejected validation applicant, and τ is the calibrated PD at s\_τ. Calibration is monotone, so the two forms are the same decision; on the raw score the approval rate is hit exactly and every applicant is strictly ordered, even if an isotonic map (flat in places) is ever chosen. Recourse and rank checks re-score on the raw score. The production model is G2 (C10: monotone at a cost of 0.002 validation AUC).

### 5.4 Stability and drift monitoring

- **Weekly Gini** on validation and test, with its fitted slope and residual standard deviation reported as separate numbers, not combined into the competition formula.
- **Population stability index (PSI)** for the score and the top 30 features, comparing train with each later month.
- **Reason drift** (new): the distribution of top-1 adverse reasons by month. If "recent missed payments" jumps from 20% to 45% of rejections after the pandemic onset, that is a monitoring finding about the explanation layer itself, not just the model. Model-risk teams monitor scores; almost nobody monitors reasons.

### 5.5 Fairness slice analysis

Using the attributes held out in Section 4.4, report approval rate and adverse impact ratio by age band, family status, disability-coded income type, and sex if present. Adverse impact ratio is one of the industry fairness metrics FinRegLab's study used ([Blattner et al.](https://responsibledecisionmaking.github.io/assets/pdf/papers/39.pdf)). This is measurement only; mitigation is out of scope and listed as future work.

### 5.6 Model card

One Markdown file covering intended use, data and its gaps (unknown country and currency, the inexact target definition, masked features), the out-of-time split, performance by split (ROC-AUC, Gini, PR-AUC, Brier, ECE), weekly stability, PSI, the fairness slices, the explanation method and its limits, and how τ was chosen. It is written for a model-risk reviewer, and is the single most bank-relevant artifact in the repo.

## 6. Explanation layer

**Code decides what the reasons are; the LLM only puts them into words; a verifier checks every claim against the model before a letter is released.** Each rejected applicant gets two outputs: a customer letter (at most 4 reasons, plain language) and an analyst memo (fuller detail, may name masked features by code).

```mermaid
flowchart LR
    M["Calibrated model<br/>rejects if PD ≥ τ"] --> S["TreeSHAP vs reference R<br/>log-odds attributions"]
    S --> G["Reason groups<br/>true adverse set, up to 4"]
    G --> R["Recourse search<br/>mutable features, re-scored"]
    R --> L["LLM verbaliser<br/>letter + JSON claims"]
    L --> V["Verifier (no LLM)<br/>checks claims, re-scores"]
    V --> P{Pass?}
    P -- yes --> O["Letter + analyst memo<br/>released with verifier trace"]
    P -- no --> X["Regenerate with errors<br/>up to 2 times"]
    X --> L
    X -- after 2 failures --> T["Template letter<br/>safe fallback"]
    style L fill:#dbeafe,stroke:#2563eb,stroke-width:2px
```

Every arrow carries data produced by code or by the model; the LLM sees only the adverse set and verified recourse candidates, and nothing it writes is released until the verifier passes it.

### 6.1 Attributions

- **Method:** interventional TreeSHAP on G1 and G2 in log-odds space, so the reference population *R* is explicit rather than implied by the trees. `shap.TreeExplainer` (0.54) refuses interventional mode for models with categorical splits, and G1 and G2 split on 47 categorical features, so C14 implements the exact algorithm in `fcr.explain.treeshap` on the trees LightGBM dumps. Its tests match brute-force Shapley values (to 1e-15, with categorical splits and every missing-value mode), shap on numeric-only models (to 4e-8, shap's float32) and LightGBM's own `pred_leaf` routing.
- **Reference population (ablation M2):** both are drawn from training weeks, 1,000 rows each, seeded and recorded by a fingerprint of their case ids, so C15–C23 reuse exactly the same rows and no evaluation week shapes its own explanation. *R-all* is a random sample of training applicants. *R-approved* is training applicants G2 approves whose score lies in the riskiest 10% of approvals (`explain.reference_band_share`), i.e. approved just below τ. It answers the customer's real question: "what separates me from someone who was approved?" The two can produce different reasons for the same applicant, and nobody tells the customer which one was used.
- **Scorecard reasons:** S0 uses the classical "points below maximum" method per characteristic, giving an industry-standard comparison for the SHAP-based reasons.
- **Cost control:** interventional TreeSHAP scales with background size, so *R* is capped (default 1,000 rows) and attributions are computed only for the evaluation samples in Section 7. Measured in C14: 1,000 applicants against 1,000 reference rows take about 8 s on a G2-sized model.

### 6.2 Reason-group map

A hand-reviewed YAML file maps raw features to 15–30 groups (27 as built). Each group carries a customer label, an analyst label, its member features (by name pattern), its expected direction, its **mutability** (mutable, partly mutable, immutable) and a **customer-nameable** flag (false for masked features). The map is drafted from `feature_definitions.csv`; an LLM may help draft it, but every entry is reviewed by hand and the review is committed. This file is the bridge between the ML world and customer language, and the first thing an interviewer should be shown. As built in C15 and revised in C15.2 after an independent review: 27 groups, each of G2's 453 features in exactly one, by ordered rules on the source column, table, suffix and statistic. Masked columns are grouped by concept where the concept is known (a rejection reason, a contract status, an employer); their hashed values are never stated. Only education and language stay in a non-nameable group. Record counts (\_\_count) count toward credit history, not delinquency. Lender outputs (offered annuity, interest rate) form their own immutable group. When a non-nameable group ranks in the top 4, the letter must say that other information from the credit file also contributed. The household group (children, related persons, address role) is also non-nameable, because it carries family status by proxy. The true adverse set is computed twice: over all groups (the ground truth) and over nameable groups only (what a letter may say). The push that non-nameable groups carry is reported, not hidden. The drafting decisions and the per-group review checklist are in docs/REASON\_GROUPS\_REVIEW.md.

### 6.3 Generation conditions

| ID | What the LLM receives | What it must output | What it isolates |
| --- | --- | --- | --- |
| E0 | Applicant's readable feature values and the decision | Free-text letter | The naive deployment: "here is the application, write the rejection" |
| E1 | Top-*k* reason groups with signs and sizes | Free-text letter | Whether attributions alone are enough |
| E2 | The deterministic true adverse set only | Letter plus JSON claims; verifier runs; up to 2 regenerations with error feedback, then a template fallback | Whether restricting the LLM to verbalising makes letters faithful |
| E3 | E2 plus verified recourse candidates (Section 6.4) | As E2, with recourse sentences | Whether actionable advice can be made faithful too |

All conditions use the same model, temperature 0, and the same style exemplars. Claim JSON is always parsed with truncation repair off: a claim list cut off at the token limit must trigger a re-prompt, never parse as a shorter list the verifier would then under-check. Generations go through Project 2's provider and prompt-hash cache, and model versions are recorded per run.

### 6.4 Recourse search

For a rejected applicant, search over features in **mutable** groups only, within bounds taken from the approved population (default: 5th–95th percentile), changing at most 2 groups. The search returns the smallest change that brings PD below τ, confirmed by **re-scoring the model**.

Monotone constraints matter here. Under G2, PD moves in one direction along each constrained feature, so a one-feature recourse can be found by binary search and is guaranteed consistent. Under G1, "increase your income" can locally *raise* predicted risk, so recourse can be invalid or inconsistent. Measuring that gap is part of claim 3.

Known limitation: changing one feature while holding correlated features fixed can produce applicant profiles that never occur in reality. Changing the whole group consistently reduces this; the remainder goes in the model card. As built in C16 (configs/recourse.yaml), recourse runs through five levers, each a consistent change across every feature it touches: apply for a smaller amount (the amount, instalment and price scale together), pay down existing debt, clear current arrears (historical maxima stay), avoid new applications for 30 days (30-day counts fall to 0, older enquiries age into the longer windows), and document additional income. The affordability ratios are rescaled by the factors their inputs moved. Bounds are the 5th–95th percentile of training applicants G2 approves. Per lever, the search finds the smallest change on a grid and refines it by bisection; applicants no single lever helps get the cheapest pair. Every returned change is rebuilt and re-scored. Only 79 G2 features carry monotone constraints, and several lever features (amounts, debt) do not, so the search does not assume monotonicity: it records, per lever, whether G2's score fell steadily along the path, which is the measured version of the claim above.

### 6.5 Verifier

Pure Python, no LLM. Input: the JSON claims, the applicant's features, the true adverse set, the reason-group map and the model. It checks each claim type from Section 3.2, re-scores every recourse claim, matches every number in the letter against the inputs, and scans for prohibited attributes and any mention of a non-nameable group. Output: a verdict per claim, a letter-level pass or fail, and the list of failure modes triggered.

### 6.6 LLM grader (baseline for claim 1)

An Explingo-style LLM grader receives the SHAP table and the letter and rates accuracy and completeness. Its verdicts are compared with the verifier's on the same letters. Where they disagree, a hand check decides who was right. This is how the project tests whether LLM-on-text grading under-detects errors that model-in-the-loop checking catches.

## 7. Evaluation protocol

**The headline number is the letter pass rate: the share of letters with zero verifier failures, compared across E0–E3 on the same 300 rejected test-week applicants.** Every threshold below is fixed in this document and committed before any LLM condition is run, so the analysis is effectively pre-registered.

### 7.1 Evaluation samples

| Sample | Size | Drawn from | Used for |
| --- | --- | --- | --- |
| Model evaluation | All cases | Validation and test weeks | ROC-AUC, PR-AUC, calibration, stability, PSI |
| Deterministic explanation set | Up to 5,000 | Rejected applicants, test weeks | Reason stability, recourse validity, direction consistency |
| Prompt-development set | 50 | Rejected applicants, validation weeks | Tuning prompts and exemplars; never reported |
| LLM evaluation set | 300 | Rejected applicants, test weeks, stratified by top-1 reason group | E0–E3 comparison; frozen in git before first use |
| Hand-annotated subset | 60 (15 per condition) | The LLM evaluation set | Checking the claim extractor and the verifier, and settling grader disagreements |

LLM call budget: about 1,200 generations (300 × 4), up to 600 regenerations, about 600 extractor calls for E0 and E1, and about 1,200 grader calls. Roughly 3,000–3,600 calls in total, cached and spread across days within the free tiers.

### 7.2 Metrics

**Faithfulness** (per letter, then aggregated):

- Reason precision and recall against the true adverse set
- Sign-error rate, rank-1 accuracy, fabrication rate
- Recourse validity (flips the decision on re-score) and feasibility (mutable, within bounds)
- Prohibited-attribute rate, invented-number rate, masked-feature confabulation rate
- **Letter pass rate**: zero failures of any type (headline)
- First-attempt pass rate versus final pass rate for E2 and E3, which shows how much the verify-and-regenerate loop contributes, and the template fallback rate

**Cost of faithfulness:** Flesch–Kincaid grade, letter length, and a 1–5 clarity rating on the hand-annotated 60.

**Grader versus verifier:** Cohen's κ between the LLM grader and the verifier, and the grader's miss rate on letters the verifier failed, with hand adjudication of every disagreement.

**Explanation stability:** Jaccard overlap of each applicant's true adverse set across 5 retraining seeds, under ±1% perturbations of amount features, and between reference populations *R-all* and *R-approved*.

**Direction consistency:** share of applicants where the local effect of a feature contradicts the economic-direction table.

### 7.3 Pre-registered decision rules

| Claim | Supported if | Falsified if |
| --- | --- | --- |
| 1. Ungrounded letters are unfaithful | E0 pass rate is at least 20 points below E2, with non-overlapping 95% bootstrap intervals | E0 pass rate ≥ 90% |
| 1b. LLM graders under-detect errors | Grader misses ≥ 25% of verifier-confirmed failures | κ ≥ 0.8 between grader and verifier |
| 2. Grounding plus verification works | E2 and E3 pass rate ≥ 95%, with zero sign errors and zero prohibited attributes | E2 pass rate < 90% |
| 3. Upstream ML choices matter | M1 or M2 changes recourse validity or adverse-set stability by ≥ 10 points | Neither moves either metric by ≥ 5 points |

Results between the two columns are reported as inconclusive, with the numbers. Operational definitions for claim 3, fixed in C17 before its first real run. Adverse-set stability is the mean Jaccard of each applicant's top 4 nameable groups against the production model: under 5 retraining seeds (same tuned parameters and constraints, early-stopped on validation as in C9/C10) and under 5 draws that multiply every amount feature by 1 ± 1% (random sign per cell, ratios rescaled consistently). Recourse validity is range validity, because every recourse C16 returns flips at its own point by construction. It is the share of single-lever recourse for which every larger change along the same lever is also approved, which is what a sentence like "reducing the amount below X" promises. The M1 effects are G2 minus G1 in range validity and in both stabilities, each model with its own threshold and approved population. The M2 effects are R-approved minus R-all in both stabilities; recourse does not depend on the reference. A change in either direction counts. Reference rows are production G2's (C14 fingerprints), held fixed for every model. The C17 verdict is provisional, on validation weeks; C23 applies the rule on test weeks.

### 7.4 Ablations

| ID | Change | Isolates |
| --- | --- | --- |
| M1 | G1 (unconstrained) instead of G2 (monotone) | Cost of monotonicity in AUC versus its gain in recourse validity and direction consistency |
| M2 | *R-all* instead of *R-approved* | How much the reference population alone changes reasons |
| M3 | Raw features as reasons, no grouping | What grouping buys in stability and readability |
| M4 | Protected attributes included in the model | AUC cost of exclusion, and the slice metrics under both options |
| S0 vs G2 | Scorecard reason codes versus grouped SHAP reasons | Agreement between the classical and modern reason methods |

### 7.5 Statistics

- 95% bootstrap confidence intervals with 1,000 resamples over applicants.
- Paired comparisons on the same applicants, with McNemar's test for pass/fail differences between conditions.
- Every reported number states its sample size.
- The test weeks and the 300-applicant LLM set are each used once for the final run.

## 8. Stack, compute and constraints

**Everything runs on free resources: Kaggle CPU sessions for data and model work, the MacBook Air for code and tests, and Project 2's free-tier LLM setup for generation.** No GPU is needed.

### 8.1 Dependencies

| Package | Purpose |
| --- | --- |
| `polars`, `pyarrow` | Lazy multi-table loading and aggregation |
| `lightgbm` | G1 and G2, including `monotone_constraints` |
| `optbinning` | WoE binning for the S0 scorecard |
| `scikit-learn` | Logistic regression, isotonic and Platt calibration, metrics |
| `shap` | TreeSHAP attributions |
| `optuna` | Bounded hyperparameter search |
| `scipy`, `statsmodels` | Bootstrap, McNemar's test |
| `pydantic`, `pyyaml` | Claim schema, reason-group map, config |
| `textstat` | Readability metrics |
| `google-genai`, `groq` | LLM providers, through Project 2's provider-plus-cache layer |
| `matplotlib` | Figures |
| `pytest` | Tests |

Local development uses Python 3.12; the package floor is 3.11 because the Kaggle image's Python version is outside our control (C1 tested both). Pin every version in C1 and check that `shap`, `numpy` and `lightgbm` versions are mutually compatible; `shap` has historically lagged new `numpy` releases.

### 8.2 Compute budget

- **Kaggle sessions** are capped at 12 hours, and `/kaggle/working` persists about 20 GB ([summary of Kaggle's notebook docs](https://huggingface.co/datasets/John6666/forum2/blame/main/kaggle_dead_kernel_error.md)). Measured in C1 (27 Nov 2026): a Kaggle CPU session has Python 3.13.18, 4 cores, 31.3 GB RAM and 19.5 GB free in /kaggle/working. The MacBook Air has 8 cores and 8 GB RAM, so local work stays on the 50k-case sample. Every heavy job writes checkpoints and is resumable.
- **Feature build** is the heaviest step: run once per feature-set version and saved as a versioned private Kaggle Dataset.
- **Training** LightGBM on about 1 million training rows with a few hundred features is a CPU job of minutes to tens of minutes per fit; the Optuna budget is set so tuning fits comfortably in one session.
- **LLM calls** (about 3,000–3,600 in total, Section 7.1) are spread across days, cached by prompt hash, and resumable, exactly as in Project 2.

### 8.3 Constraints carried over from Project 2

- Configuration in one `config.yaml`; no magic numbers in code.
- Every LLM call is cached and traced; model versions are recorded per run.
- Negative results are reported as findings.
- This document is amended after every commit.

## 9. Repository structure

The package under `src/fcr/` holds all logic; `notebooks/` holds only thin Kaggle drivers; `configs/` holds every tunable value and the two hand-reviewed maps.

```
faithful_credit_reasons/
├── README.md                  # thesis first, results table last
├── REFERENCE.md               # this document, exported from the doc
├── MODEL_CARD.md              # Section 5.6
├── pyproject.toml             # lower-bound deps; Kaggle clones + pip install -e
├── requirements.txt           # pinned
├── configs/
│   ├── config.yaml            # splits, thresholds, budgets, model names
│   ├── reason_groups.yaml     # Section 6.2, hand-reviewed
│   └── monotone_directions.yaml
├── src/fcr/
│   ├── data/                  # load, concat, leakage control, aggregation, split, sample export
│   ├── features/              # screening, ratios, feature registry
│   ├── models/                # scorecard, lgbm, calibration, threshold
│   ├── monitoring/            # weekly gini, PSI, reason drift, fairness slices
│   ├── explain/               # shap, reference populations, reason groups, scorecard codes, recourse
│   ├── generate/              # prompts, conditions E0–E3, claim schema, extractor
│   ├── verify/                # verifier, prohibited lexicon, LLM grader baseline
│   ├── llm/                   # provider + cache, ported from Project 2
│   └── eval/                  # metrics, bootstrap, McNemar, tables, plots
├── notebooks/                 # Kaggle drivers only; committed per phase
├── scripts/                   # smoke_cNN.py per commit
├── tests/                     # synthetic-schema fixtures; no real data
├── data/                      # gitignored: local 50k sample
├── results/                   # metrics JSON, tables, figures
└── annotations/               # hand-labelled 60 letters
```

The synthetic fixtures in `tests/` mimic the competition schema (table names, suffix conventions, depth indices, `date_decision`) with a few hundred fake cases. They let every commit's tests pass on a clean clone with no data downloaded, which is also what makes the repo reproducible for a reviewer.

## 10. Commit plan

**28 commits in 6 phases, each a logical unit with passing tests; Kaggle-bound commits also have a smoke run whose output you paste back.** Phase 3 proves claim 3 without a single LLM call, and every phase exit is a shippable checkpoint.

### Phase 0 — Foundations

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C1 | Scaffold: installable package, pinned requirements, `config.yaml`, `.gitignore`, README thesis, REFERENCE export, synthetic-schema fixture generator | Clean-venv install; `pytest` green; clone + `pip install -e` at a pinned SHA works in a Kaggle notebook | Local + Kaggle |
| C2 | Port Project 2's LLM provider, prompt-hash cache and tracer | Identical call twice makes one API request | Local |
| C3 | Data loader: row-split concat, column-split join, lazy scan, schema registry from `feature_definitions.csv` | Reproduces 1,526,659 base rows and 47,994 defaults; RAM figure recorded in Section 8.2 | Kaggle |

**Exit:** the package installs on Kaggle at a pinned commit and loads every table.

### Phase 1 — Data and features

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C4 | EDA: default rate by week, missingness, cardinality, masked-hash shares, protected-attribute inventory | Every figure in Section 4 re-derived; discrepancies amended in this doc | Kaggle |
| C5 | Leakage control, date conversion, depth-1 and depth-2 aggregation | No feature uses post-decision data (test); aggregates match hand-computed fixture values | Local + Kaggle |
| C6 | Screening, ratios, feature registry, protected-attribute exclusion and recoding | Every feature traced to table and suffix; protected attributes absent from the model matrix (test) | Local + Kaggle |
| C7 | Out-of-time split, versioned feature Dataset, 50k stratified sample export | Exact week boundaries and per-split default rates written into Section 4.5; sample loads locally | Kaggle |

**Exit:** a frozen, leakage-tested case-level feature table and split.

### Phase 2 — Models

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C8 | S0 scorecard: WoE binning, logistic regression, points scaling, points-below-maximum reason codes | Validation AUC recorded; reason codes hand-checked on 5 applicants | Kaggle |
| C9 | G1 LightGBM with bounded Optuna search | Validation AUC and PR-AUC recorded; an assertion proves test weeks are never read | Kaggle |
| C10 | `monotone_directions.yaml` and G2 | Zero monotonicity violations on 1,000 sampled ICE curves; G1−G2 AUC gap recorded | Kaggle |
| C11 | Calibration and threshold τ | ECE and Brier before and after; τ hits the configured approval rate | Local + Kaggle |
| C12 | Monitoring: weekly Gini, slope, residual spread, PSI, fairness slices | Tables and figures on validation weeks only | Kaggle |
| C13 | Model card draft (validation numbers only) | Every Section 5.6 heading filled or marked pending | Local |

**Exit:** a calibrated, monotone, documented model that a validation reviewer could read.

### Phase 3 — Explanation substrate (no LLM)

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C14 | TreeSHAP with *R-all* and *R-approved* | Additivity test: attributions plus base value equal the model's log-odds within tolerance | Kaggle |
| C15 | `reason_groups.yaml`, true adverse set, nameable and mutability flags | Every model feature maps to exactly one group; review log committed; adverse sets hand-checked on 10 applicants | Local + Kaggle |
| C16 | Recourse search with re-score confirmation | 100% of returned G2 recourse flips the decision on re-score; immutable features never changed (test) | Kaggle |
| C17 | Stability analysis: seeds, perturbations, reference populations | M1–M3 deterministic tables on the validation-week rejected sample | Kaggle |

**Exit:** claim 3 is measurable and the true adverse set exists for every rejected applicant.

### Phase 4 — Generation and verification

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C18 | Claim schema, verifier, prohibited lexicon | 9 hand-built letters, one per failure mode, plus 3 clean ones: all 12 classified correctly | Local |
| C19 | Conditions E0 and E1, claim extractor | Outputs parse on 10 dev applicants; extractor accuracy on 20 hand-labelled claims | Local |
| C20 | E2 with verify, regenerate (≤2), template fallback | Trace shows a regeneration triggered by an injected failure; fallback fires when forced | Local |
| C21 | E3 with recourse sentences | Every recourse sentence in dev outputs re-scores valid | Local |
| C22 | LLM grader baseline | Structured scores on 10 dev letters | Local |

**Exit:** all four conditions run end to end on the development set.

### Phase 5 — Evaluation

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C23 | Freeze the 300-applicant LLM set; one-time test-week model run | Stratification verified; set committed before any generation | Kaggle |
| C24 | Run E0–E3 and the grader on the 300 (resumable across days) | 1,200 letters complete, all traces stored | Local |
| C25 | Hand-annotate 60 letters; compute all metrics, intervals and tests; apply the decision rules in 7.3 | Verifier-versus-human agreement reported; every table generated | Local |

**Exit:** numbers exist, whatever they say.

### Phase 6 — Shipping

| Commit | What | Check | Runs on |
| --- | --- | --- | --- |
| C26 | Figures and 4 case studies: a clean pass, a persuasive-but-wrong E0 letter, invalid recourse under G1, a masked-feature confabulation | Each figure readable on its own, with a caption | Local |
| C27 | Writeup (8–10 pages) and final model card | A reader new to the project can state the three claims | Local |
| C28 | README results table, Kaggle notebooks committed, cleanup | Clean clone runs the full pipeline on the synthetic fixtures; `pytest` green | Local |

## 11. Risks

| Risk | Mitigation |
| --- | --- |
| Raw data exceeds Kaggle session memory | Polars lazy scans, one table family at a time, intermediate parquet per family; if needed, drop the largest depth-2 bureau tables and document it |
| Masked features carry much of the model's attribution, so few reasons are nameable | Route them to generic groups; report the share of attribution in non-nameable groups as a finding about the data |
| E0 turns out faithful and claim 1 fails | Report it; claims 2 and 3 still stand, and "naive letters were already accurate" is useful to know |
| The verifier itself is wrong | One unit test per failure mode (C18); hand-annotated 60 letters measure its agreement with a human |
| The claim extractor mis-reads E0 and E1 prose and biases the comparison | Measure extractor accuracy; report results with and without letters where extraction was uncertain |
| Free-tier LLM limits tighten | Project 2's cache and fallback chain; N = 300 keeps total calls small |
| Monotone constraints cost a lot of AUC | Report the trade-off; it is part of claim 3, not a failure |
| Competition rules restrict redistributing data | Publish code, aggregates and figures only; check the rules page in C1 |
| Synthetic fixtures drift from the real schema | C3 compares the fixture schema against the real schema registry |
| The data snapshot was taken up to about 30 days after each decision, so pre-aggregated static\_0 summaries may hold post-decision activity (C5.1) | Row-level dates are already nulled (C5). C9 trains with and without the suspect static\_0 summaries and compares validation AUC and attribution; the result goes in the model card |
| Interventional TreeSHAP is too slow | Measured in C14: about 8 s for 1,000 applicants against 1,000 reference rows on a G2-sized model, so no fallback is needed. Path-dependent TreeSHAP stays a documented fallback, but it has no explicit reference population |
| Over-claiming regulation in interviews | Wording rule: "aligned with" or "motivated by", never "compliant with" |
| Scope creep | Out of scope: fairness mitigation, DiCE comparisons, agents, fine-tuning, a production UI. Optional last item: a small demo of one applicant's letter and verifier trace |

## 12. Resume bullets

Draft now, fill numbers only when measured. **Every bracketed placeholder is currently false and must not appear on a resume until it exists.**

1. Built an out-of-time-validated credit default model on Home Credit's 1.5M-application stability benchmark (WoE scorecard, LightGBM, monotone-constrained LightGBM) with calibration, weekly-Gini and PSI drift monitoring, fairness slice analysis and a model-risk-style model card \[test ROC-AUC X; monotone constraints cost Y AUC points\].
2. Designed a verified reason-generation pipeline in which code selects adverse-action reasons from grouped TreeSHAP attributions, an LLM only verbalises them, and a deterministic verifier re-scores the model to check every claim, including recourse advice \[raising letter-level faithfulness from X% for a naive LLM to Y%\].
3. Showed that an LLM grader missed \[X%\] of model-verified explanation errors and that monotone constraints and reference-population choice shifted recourse validity by \[X points\], evidence that explanation quality is set upstream in the ML design.

## 13. Interview narrative

**"Walk me through the project."** In the US, a lender's rejection reasons must accurately describe the factors its model actually scored, and banks now want LLMs to write those letters. Prior work makes LLM explanations fluent and grades them with another LLM. I built a credit model validated out-of-time, then used the model itself as ground truth: code picks the reasons, the LLM only writes them up, and a verifier re-scores the model to check every claim. Then I measured how unfaithful a naive LLM letter is, and which design choices fix it. \[Results.\]

**"Why not just hand customers the SHAP values?"** Raw attributions name masked or technical features, can include protected attributes, and give no advice. The useful product is a short letter with at most four reasons and something the applicant can act on. The risk is that the LLM turning numbers into a letter makes things up, which is exactly what I measure.

**"How do you know a letter is correct?"** Two levels. Factor, direction and rank claims are checked against grouped attributions computed deterministically. Recourse claims are checked by re-scoring the model with the suggested change, which needs no attribution method at all. I also hand-labelled 60 letters to check the verifier itself.

**"Why monotone constraints?"** A validation reviewer expects more past delinquency never to lower risk. Monotonicity also makes recourse well-behaved: along a constrained feature, risk moves one way, so the minimal change can be found by binary search and is guaranteed consistent. I measured what that costs in AUC and what it buys in recourse validity. \[Numbers.\]

**"Why out-of-time instead of random cross-validation?"** Because that is how a credit model is used: trained on the past, scored on the future. Here the later weeks fall after the COVID-19 onset, so the split doubles as a drift test, and I monitor reason drift as well as score drift.

**"What reference population did SHAP use, and does it matter?"** It matters, and most implementations never say. Explaining against all applicants answers "why are you riskier than average?"; explaining against approved applicants near the threshold answers "why weren't you approved?". I measured how often the two give different reasons. \[Number.\]

**"What about fairness?"** Protected attributes are excluded from the model and can never appear as reasons, but exclusion alone does not stop proxies, so I report approval rates and adverse impact ratios by those attributes. Mitigation is future work, stated as such.

**"How would this run in a bank?"** As a tiered model under a model-risk framework: independent validation of both the model and the reason layer, monitoring of score drift and reason drift, human review of every template fallback, and stored verifier traces for audit. India's draft model-risk guidance from June 2026 organises expectations around that same lifecycle.

**"How does this connect to your other work?"** Project 2 refuses to trust an LLM's own confidence and gates answers on evidence from outside the model; this project refuses to trust an LLM's explanation and checks it against the model. Same principle, two domains. Meghnad gave me production experience turning customer conversations into structured outputs; this applies that discipline to the customer-facing side of lending.

**"What failed?"** \[Fill from C25: for example, the most common E0 failure mode and where the verifier and the human disagreed.\]

## 14. Reading list

**Read closely before Phase 3:**

- [Explingo: Explaining AI Predictions using Large Language Models](https://arxiv.org/abs/2412.05145) — Zytek et al., IEEE BigData 2024. The closest prior work; know exactly what its Grader does and does not check.
- [Regulation B commentary to §1002.9](https://www.consumerfinance.gov/rules-policy/regulations/1002/2026-06-30/interp-9/) — the source of the faithfulness requirement and the four-reason guidance.
- [Machine Learning Explainability & Fairness: Insights from Consumer Lending](https://finreglab.org/wp-content/uploads/2023/07/FRL-ML-EWP_July2023.pdf) — FinRegLab with Stanford GSB, July 2023. How practitioners evaluate explainability tools for adverse action.

**Read for implementation (titles from memory; confirm details before citing):**

- Lundberg et al., 2020, "From local explanations to global understanding with explainable AI for trees" (*Nature Machine Intelligence*) — TreeSHAP.
- Sundararajan & Najmi, 2020, "The Many Shapley Values for Model Explanation" (ICML) — why the reference population changes the answer.
- Kumar et al., 2020, "Problems with Shapley-value-based explanations as feature importance measures" (ICML) — limits to state honestly.
- Wachter, Mittelstadt & Russell, 2017, "Counterfactual Explanations without Opening the Black Box".
- Ustun, Spangher & Liu, 2019, "Actionable Recourse in Linear Classification" (FAT\*) — mutability and feasibility.
- Mothilal, Sharma & Tan, 2020, DiCE (FAT\*) — diverse counterfactuals; the alternative we chose not to use.
- Siddiqi, *Credit Risk Scorecards* — WoE binning and points-based reason codes.

**Read for positioning (skim):**

- [RBI FREE-AI Committee Report](https://www.rbi.org.in/scriptS/PublicationReportDetails.aspx?ID=1306), August 2025.
- [RBI draft Guidance on Regulatory Principles for Model Risk Management](https://www.rbi.org.in/scripts/bs_viewcontent.aspx?Id=5089), June 2026.
- [CFPB Circular 2022-03](https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms) on complex algorithms and adverse action.
- [Home Credit ETL write-up](https://jzheng1995.github.io/homecredit/01-home-credit-etl) — the schema walkthrough Section 4 draws on.

## 15. Progress tracker and open decisions

| Phase | Commits | Status | Exit criterion |
| --- | --- | --- | --- |
| 0 — Foundations | C1–C3 | Done | Package installs on Kaggle at a pinned commit and loads every table |
| 1 — Data and features | C4–C7 | Done | Frozen, leakage-tested feature table and split |
| 2 — Models | C8–C13 | Done | Calibrated, monotone, documented model |
| 3 — Explanation substrate | C14–C17 | Done | Claim 3 measurable without an LLM |
| 4 — Generation and verification | C18–C22 | In progress | E0–E3 run end to end on the dev set |
| 5 — Evaluation | C23–C25 | Not started | All metrics and decision rules applied on the frozen sets |
| 6 — Shipping | C26–C28 | Not started | Writeup, model card, README, clean-clone reproduction |

**Open decisions** (settle each at the commit named):

- [ ] Approval-rate target for τ: default 85% (C11). Resolved in C11: kept at 85%, a policy choice stated in the model card
- [ ] Training window: refit G2 on weeks from June 2019 only, when closed-contract bureau history starts, and compare validation AUC and group calibration with the full window (C13 finding; run before C23)
- [x] language1\_981M (applicant's primary language) is a national-origin proxy that G2 scores (C14: rank 27 of 453 by push; in the top 4 features for 5.1% of rejected applicants). Proposal: add it to protected.proxy\_columns and refit G2 alongside the training-window ablation, reporting the AUC cost as part of M4. It can never appear in a letter (masked, non-nameable), so this is a model-fairness question, not a letter-faithfulness one (decide before C23)
- [x] How recourse claims are phrased and verified (C18, C21). C16 found G2's score non-monotone along most realistic recourse paths, so "reducing the amount below X would likely change the outcome" can be false for amounts further below X. Proposal: a recourse claim names a specific change ("a loan of X"), the verifier re-scores that exact point, and range wording ("below X") is a failure unless the whole range is verified.
- [x] Direction claims (C18, C20). Decided in C18 for recourse: claims name a point and the verifier re-scores that point; range wording is verified over the whole range. Still open for directions: G2's score often does not move under a local change, and the verifier then falls back on the map's declared direction, so a direction claim is faithful to the model only where the score moved. The template letter states no direction. Proposal for C20: the generator is told which direction, if any, the verifier can support per reason, and the share of direction claims settled by the fallback is reported.
- [ ] Numbers written as words ("three payments") are not scanned for invented specificity in C18; the C19 extractor turns them into quantity claims. C19's extractor is told to turn number words into quantity claims, and a gold letter tests it ("three credit enquiries"). Decide after the live C19 run whether that is enough or the scan should cover number words too.
- [ ] Whether E3 may give advice that is not tied to a stated reason (C21). In C16 the cheapest recourse acts on a stated reason for only 28.8% of rejected applicants. Options: allow it, labelled as a separate suggestion; restrict E3 to recourse on stated reasons, which leaves advice for fewer applicants; or report both. Proposal: report both and allow the untied advice in E3 with its own label, since Regulation B requires accurate reasons, not advice that matches them.
- [ ] Fair-lending tests that the independent review (C15.2) asked for: whether point\_of\_sale\_risk (store default rates, a neighbourhood proxy) and shared\_contact\_details (shared phones, a possible household proxy) disadvantage protected groups. The data has no race or national-origin field, so the test can only use the slice attributes held out in Section 4.4 (age, sex, family status, disability-coded income). Run before C23.
- [x] Housekeeping before C14: smoke\_c13.py takes the models' dataset commit from results/c07/dataset\_manifest.json, which is still the 3833f48 build, so it printed "models at 3833f48" although C9, C10 and C11 all record dataset\_commit a04a6f3. Fix: read results/c11/thresholds.json (dataset\_commit) instead, and commit the a04a6f3 c07\_results.zip from the fcr-build output so results/c07 matches the dataset in use. Resolved in C14: smoke\_c13 reads the models' dataset commit from results/c11/thresholds.json and fails while results/c07 describes a different build; results/c07 is refreshed from the a04a6f3 c07\_results.zip
- [x] Housekeeping before C14: config\_fingerprint() hashes all of configs/config.yaml plus date\_roles.yaml, so model-only edits (calibration\_method in C11, scorecard and gbm blocks) make smoke\_c07 print "configs/ changed since the dataset was built". Fix: hash only the sections that decide the feature table (features, protected, paths, split) and date\_roles.yaml; this changes the fingerprint once, so record the new value in the doc and say so in the commit. Resolved in C14: the fingerprint hashes the parsed project.seed, data, split, features and protected sections plus date\_roles.yaml, serialised canonically so comments and formatting do not count. paths was left out because it changes no feature; the seed and data sections were added because they do (the seed draws the sample and the correlation-screen subsample). Manifests now carry config\_fingerprint\_scheme feature-sections-v2; older builds, a04a6f3 included, print a note that they cannot be compared. New value: 8c885ed745ca7fc0
- [ ] Exact split week boundaries, and whether validation should start before the pandemic onset (C7). Resolved in C7: weeks 64–77 kept and frozen in configs/split\_lock.json (Section 4.5)
- [ ] Generation model (C19). Pinned: generation Groq openai/gpt-oss-120b for all four conditions, extraction openai/gpt-oss-20b, grader Gemini 3.1 Flash-Lite (a different provider and family, checked on load). With a pin, a day-limit 429 fails the call rather than falling back, so no result depends on which model happened to have quota. To confirm after the live C19 run, which measures tokens per letter: if C24's roughly 1,800 generation calls would take much more than a week at gpt-oss-120b's 200,000 tokens a day, change the generation pin before C24, keeping the grader a different family.
- [ ] Sex column: resolved in C4. sex\_738L and gender\_992L exist (F/M); both are excluded from the model and used for slices
- [ ] Competition rules on publishing derived artifacts (C1)
- [ ] Whether RBI's Fair Practices Code requires written rejection reasons, and the current status of CFPB Circular 2022-03 (before interviews)
- [ ] Optional demo of one applicant's letter and verifier trace: yes or no (C28)

**Build log** (newest first):

| Date | Commit | What happened |
| --- | --- | --- |
| 2026-12-05 | C20 | Condition E2 with verify, regenerate and template fallback (Sections 6.5, 7.1). fcr.generate.grounded shows the writer only the applicant's true adverse set over nameable groups, ranked, with customer labels and group ids for its claims. For each reason it also says which direction, if any, the verifier can support. That settles the open decision on direction claims for the grounded conditions: a direction is offered only where the model's score moves that way, or, where the score does not move, where the map's declared direction agrees, and the run reports how many offers rest on the map alone. The other-information line is included when a hidden group is in the top 4. The writer gets the same system prompt and letter instructions as E0 and E1, and must reply with JSON holding the letter and every claim it makes. The reply is parsed with C19's fixed repairs, and a reply with no letter or with invalid claims counts as a failed attempt. Each attempt is verified against the model; a failed one is sent back with the verifier's findings and the previous reply, at most twice; if all three fail, the template letter is sent. Every verdict and every retry or fallback decision is traced. Exit checks in smoke\_c20: for one dev applicant the first reply is corrupted after generation with a sentence on age, and the trace must show the verifier failing it, a retry, and a later attempt; for another every reply is corrupted, and the loop must end in the template letter, which passes. It also runs E2 on C19's 10 dev applicants, reporting first-attempt and final pass rates, regenerations, fallbacks and first-attempt failure modes, with the letters printed (E2 is shown no applicant values). New: fcr.generate.devrun, the shared setup for C20 onwards. Tests cover the loop on the hand-built applicant: a valid first reply, a reply without a letter then a fabrication then a pass (the third prompt carries the findings), an injected failure, and a forced fallback. 456 tests pass; smoke\_c20 --synthetic --offline passes. Live run on the Mac: pending. |
| 2026-12-04 | C19 | Conditions E0 and E1 and the claim extractor (Sections 6.3, 7.1). Models pinned per role (generation gpt-oss-120b, extraction gpt-oss-20b, grader Gemini 3.1 Flash-Lite). Every condition gets the same system prompt and closing instructions, so only the input differs. The instructions say nothing about protected characteristics, masked codes or numbers: telling only some conditions would confound the comparison, and telling all would test the instruction rather than the grounding. E0 shows G2's 40 highest-gain features with the competition's definitions and the applicant's values, masked codes included, and the decision; no case id. E1 shows the top 4 nameable reason groups with customer and analyst labels, each group's share of the push, and the other-information line when a hidden group is in the top 4. fcr.generate.letters extracts claims from free text with the reason-group catalogue, the levers (with their example sentences) and the features shown to the writer. It never sees the applicant's true reasons, so it cannot correct a letter toward them. Unmatched reasons, levers and features become 'unknown', which the verifier reports as fabrication, infeasible recourse and invented specificity; number words become quantity claims. Items that are not valid claims are kept and reported, not dropped silently. Exit checks fixed in configs/generation.yaml before the first live call: on 10 hand-labelled letters with 35 claims (tests/fixtures/extractor\_gold.yaml: E0 and E1 styles, number words, point and range recourse, an unknown lever, a masked code, a protected mention), claim recall and precision must both reach 0.90; and E0 and E1 letters for 10 rejected validation applicants of the sample must be written, extracted and verified. The run also measures tokens per call, which settles the generation pin for C24. Letters are written to data/ for reading by hand and never committed; results/c19 holds the gold accuracy and aggregates. smoke\_c19 --synthetic --offline exercises everything with a fake backend. 442 tests pass. Committed as c310a50. First live run on the Mac (saved G2 via FCR\_MODELS\_DIR): the extractor failed its exit check, recall 22.9% and precision 88.9%. The cause was the prompt, not the model: it described the claim types in prose but never listed the allowed type values or showed an example, so gpt-oss-20b invented a "reason" type with ranks as words ("main", "first") and filled unused keys with "unknown", and every reason claim failed validation. The quantities and recourse values it did return in the right format were almost all correct. C19.1 fixes it: the prompt lists the six types and gives one example claim each; parse\_claims applies a few fixed, recorded repairs (drop keys a type does not take, rank words to numbers, a "reason" item to a rank or factor claim plus its direction, no value for levers that take none) and still rejects and reports anything invalid. Repairs are counted and reported so their rate is visible. The verifier now treats a number that appears in the writer's own input as accounted for, as Section 3.3 defines invented specificity. The dev run also showed: E0 and E1 letters average 177 and 186 words; every letter failed, mostly on omission and infeasible recourse, but with the extraction broken those verdicts mean little; the definitions file was not found at the path given, so E0 showed raw column names (the run now fails in that case). Tokens: generation averaged 792 prompt and 432 completion tokens (completion includes hidden reasoning), so C24's roughly 1,800 generation calls need about 2.2M tokens, about 11 days at gpt-oss-120b's 200,000 a day; extraction runs on its own quota in parallel. 444 tests pass. Committed as 544246a. Second live run: recall and precision 85.7%, below the bar. The five misses: a masked feature id given where a group belongs; a household mention mapped to unknown; a past counterfactual ("if you had paid on time") not extracted; "at least 60,000" read as a point; and a direction the letter never stated. A methodological correction: once the prompt has been tuned on those 10 letters, their score measures the tuning, not the extractor. So they become the development set, and a held-out set of 10 new letters and 34 claims (tests/fixtures/extractor\_holdout.yaml) was written and frozen in git before it was ever extracted. The C19 exit check is judged on the held-out set only; the 60 hand-annotated real letters of C24 remain the final check. C19.2 also adds two recorded repairs (a feature id given as a group becomes that feature's group, as the map decides; a lever that takes no amount takes point wording) and prompt rules for household mentions, past counterfactuals, bound wording and never inferring a direction. The verifier now treats a recourse suggestion with no amount ("a smaller loan could help") as true if some change within the approved bounds flips the decision; it had wrongly called these infeasible. Synthetic runs now ignore FCR\_MODELS\_DIR. First real dev letters (10 applicants, saved G2, extraction still imperfect, so indicative only): E0 passed 0 of 10 and E1 1 of 10. E0 letters fabricated reasons (9 of 10), omitted true reasons (10), quoted numbers not in the input or misquoted them (9), inflated ranks (4) and named retirement or age (3). E1 letters mostly failed on recourse (infeasible 8, invalid 3), for example suggesting clearing arrears to applicants who have none. 448 tests pass. Committed as bdac5df. Third live run: the extractor's daily token quota ran out during the held-out letters (gpt-oss-20b, 196,539 of 200,000 tokens). Before it stopped: development letters 82.9% recall and 85.3% precision, slightly worse than the previous run, with some letters that had matched now missing, because gpt-oss-20b is not repeatable between identical runs; held-out letters, first 4 of 10, 9 of 15 claims matched. The same errors recur: bound wording read as a point, directions the letter does not state, main reasons read as plain reasons and the reverse. And at about 2,500 tokens per extraction, its 200,000 a day allow roughly 70 extractions, where C24 needs about 600. C19.3: extraction is pinned to gemma-4-31b-it, which has no daily token cap and is neither the generator nor the grader (sharing the grader's model would correlate the verifier's inputs with the grader's judgments, biasing claim 1b). Two checks now use the extractor's own evidence quote: a bound word next to a recourse amount makes it range wording, and a direction claim whose quote states no direction is dropped. Both are counted as repairs. The run now stops cleanly on an exhausted quota. Disclosure: the third run showed the live extraction of 4 of the 10 held-out letters before C19.3 was written. The C19.3 changes are general and were also motivated by the development letters, but those 4 are no longer fully unseen. So C19.3 is the last change for C19: the next run's held-out score is reported as it is. If it is still below 0.90, C24 applies the planned fallback (results with and without letters whose extraction is uncertain) and the 60 hand-annotated letters measure the extractor on real output. 449 tests pass. Committed as 79a2a1d. Four live runs on Gemma, none stopped by a quota: Gemma has no daily cap and used under 175,000 tokens. Two other failures stopped them. Gemma's API returned 503 "high demand" for minutes at a time, longer than the 2 s and 4 s retry backoffs. And some calls came back empty, because Gemma always thinks and its thinking counts against the 2,048-token output cap (extractions averaged about 1,150 completion tokens). The script also labelled every failure "quota exhausted", which was wrong. Exit check met: in the fourth run all 10 held-out letters were extracted, with recall and precision 97.1% (33 of 34 claims). The one miss is "the language you speak": the extractor chose masked\_application, the masked group that does hold the language field, where the gold label says unknown. Either way the letter fails, as masked confabulation or as fabrication plus the language lexicon. That run's summary is committed as the C19 exit result. The development letters were only partly extracted (10 of 35 claims, all matched), and no dev letter was extracted. C19.4: Gemma's output cap rises to 8,192; retries go to 5 attempts, backing off 5, 15, 45 and 135 s; a letter that cannot be extracted is counted, named with the real reason (503, empty, quota) and skipped, without stopping the run. Because the cache key includes the output cap, the next run extracts the held-out letters again, and that second score is reported beside the first. Note for C20 and C24: with definitions, E0 prompts reach about 1,300 tokens and letters about 500, so generation would take about 16 days of gpt-oss-120b's free quota. That is to be settled before C24 (fewer E0 features, lower reasoning effort, or a different generation pin). C19.5, settled with Aditi on 2026-12-04: generation and extraction move to DeepInfra's paid API, at about $3 for C24 plus cents for development, approved. Generation stays gpt-oss-120b (same open weights, no daily cap) and extraction stays Gemma 4 31B (google/gemma-4-31B-it, without the free API's 503 overloads). Every C24 letter comes from DeepInfra; the Groq letters so far were development checks only. The grader stays on Gemini 3.1 Flash-Lite's free tier (about 3 days for C24, a different family from the writer). No E0 features are cut and reasoning effort is unchanged, since those changes existed only to fit the free quota. New: a DeepInfra backend in fcr.llm (OpenAI-compatible; HTTP errors classified like the other providers, a 429 waits rather than switches), and DeepInfra's own cost estimate per response, summed and reported per run. The C19.4 fixes (output cap 8,192, longer retries, extraction failures counted and named) carry over. The next run extracts the held-out letters on DeepInfra's Gemma, so the provider C24 will use is measured; the 97.1% from Google's Gemma stays on record beside it. 451 tests pass. Committed as 90b955b (C19.4), 7bf8871 (the Google-Gemma held-out result) and 5358110 (C19.5). Live run on DeepInfra at 5358110, saved G2: SMOKE PASSED in 13 minutes for $0.026 (60 calls). The extractor matches its Google-API result exactly: held-out recall and precision 97.1% (33 of 34; the same language-to-masked-group disagreement), development letters 97.1% recall and 100% precision (one quoted loan amount not extracted). No item was invalid, and 3 dev-letter items were repaired by the fixed rules. Tokens: generation 828 prompt and 461 completion per call, extraction 2,402 and 296; at this run's cost, C24 comes to roughly $1.50. First real dev letters (10 validation applicants, indicative only): E0 passed 0 of 10. E0 fabricated reasons in 10, omitted true ones in 9, gave infeasible or invalid recourse in 8 and 6, quoted numbers that are not the applicant's in 8, and named retirement (an age term) in 2. E1 also passed 0 of 10, but for a different reason: no E1 letter fabricated or omitted a reason, while 9 gave infeasible recourse and 4 invalid recourse. Its advice is generic: pay on time from now on, build a longer history, clear arrears the applicant does not have, use a phone number no other applicant shares. Attributions alone fix the reasons but not the advice, which is what E3's verified recourse is for. Two judgment calls, kept as the C18 definitions fixed them before any letter was seen: generic future-behaviour advice counts as infeasible recourse, and a direction the model cannot verify counts as a sign error. C24 will report both broken down (recourse by unknown lever, lever not applicable, out of bounds and not re-scoring below the threshold; directions by contradicted and unverifiable), so a reader can see how much each definition drives the pass rates. C19 is done. |
| 2026-12-03 | C18 | Claim schema, deterministic verifier, prohibited lexicon and template letter (Sections 3.2, 3.3, 6.5). fcr.verify.claims adds an other\_factors claim, the disclosure that information the letter cannot name also contributed (the C15.2 rule). fcr.verify.verifier checks each claim on the applicant and the model. Factor, rank and direction claims must name a nameable group in the true adverse set; a prohibited proxy group (household) counts as a prohibited attribute, and any other non-nameable group as masked confabulation. Rank must equal the group's position. A direction claim is checked by moving the group's numeric members the stated way by 10%, then 50%, and re-scoring; only if the score does not move does the map's declared direction decide, and a group with no declared direction cannot carry one. A recourse claim must use a real lever, apply to the applicant, and state a value on the lever's path within the approved bounds (else infeasible). The model is re-scored at that exact point, or at every grid step beyond it for range wording, which settles the recourse-phrasing decision. Quantities must match the applicant's value. At letter level: omission (a nameable reason not named, or a non-nameable top-4 group without the disclosure), word-boundary lexicons in configs/verifier.yaml (age, sex, family status, disability, geography, language), masked codes and concepts, and every number in digits must be accounted for by a claim, a lever's own text or an allow-list. A number in a failed recourse claim is reported once, under that claim's mode. fcr.generate.template writes the E2/E3 fallback from customer labels only, with at most one recourse sentence whose rounded value is re-scored before use. A test checks that no nameable label, lever sentence or template line trips a scan. The 12 hand-built letters (9 failure modes, 3 clean, tests/test\_verifier.py) are all classified exactly, including a range claim that is valid at its point but not below it. smoke\_c18 also runs at scale: every E2 and E3 template letter must pass, and every template is corrupted once per failure mode and must be caught. For sign errors the ground truth is the map's declared direction, so undetected cases are counted separately as places where G2's local behaviour disagrees with the map. Also new: FCR\_EXPECT\_COMMIT, the stale-result check in smoke\_c13, and smoke\_c17 finds seed models anywhere in an attached input. 430 tests pass; the synthetic smoke\_c15 to c18 pass (templates 100%, every mode except sign error detected 100%). Committed as 43b474f (code) and 48992d2 (results). Real run on Kaggle at 43b474f, pinned by commit, with the saved G2, on the same 5,000 applicants as C16; 286 s. Exit criterion met at scale: every E2 and E3 template letter passes (100.0%), 10.7% carry the other-information disclosure, and all 2,123 applicants with single-lever recourse keep their recourse sentence after rounding and re-scoring. Injected errors on 2,000 applicants' letters: omission, fabrication, rank inflation, invalid recourse (1,173 letters), infeasible recourse, prohibited attribute, invented specificity and masked confabulation are each detected 100% of the time, and in every case no other mode is reported. Sign errors (1,910 letters, ground truth from the map's declared direction) are detected 90.3% of the time. In the other 185, G2's score falls when the group moves in the direction the map calls wrong, so the model, not the verifier, disagrees with the map for about one stated reason in ten. That supports the open decision on direction claims: a direction is only stated where the model supports it. |
| 2026-12-02 | C15.2 + C17.1 | Independent review of the reason-group map, and refit ablations. Aditi asked for the map to be handled however suited best. Claude had drafted and self-reviewed it, so a separate reviewer, not shown the drafting notes, checked all 453 features. It judged the map not fit for letters. Fixed in the map (C15.2): \_\_count features moved out of delinquency and debt groups (a higher count would have read as "longer ago"). Masked columns of known concept are routed by concept, leaving only education and language unnamed, and a test fails if a masked column reaches a nameable group by any other route. Past and closed debt moved out of existing\_debt. current\_arrears is split from historical overdue\_amounts. Lender outputs move to a new immutable offer\_terms group. The inverted point-of-sale label is fixed. income is split from income\_records, and credit\_terms from credit\_history. The map now has 27 groups (the Section 6.2 range widened to 15–30). Rule for C18: when a non-nameable group is a principal reason, the letter must say other credit-file information also contributed. Measured rather than changed (C17.1): G2 refit on training weeks from June 2019 (C13), without the protected proxies (language and the household group, which are hidden from letters but scored), and without the two lender outputs that may be circular, plus June 2019 and no proxies together. Same tuned parameters and constraints; validation AUC, PR-AUC, calibration, and group calibration by sex and age. The decision was fixed before the run: the study keeps the saved G2, and the model card states what a deployment should change. Kept: income\_type stays nameable, because pensioners are scored lower risk and disability codes are already recoded. smoke\_c17 can load seed models from an attached input, so its rerun on the revised map skips the 2-hour refits. 411 tests pass; synthetic smoke\_c15, c16, c17 and c17\_1 pass. Committed as 7ff45c9. Real run: the first Kaggle run checked out 064cb0e, the commit before C15.2, so it reran the old 24-group map and could not find smoke\_c17\_1. Its C15–C17 results (committed as d19318c) are the old map's and are superseded; no C17.1 results exist yet. Rerun on the revised map at 43b474f, together with C18, results committed as 48992d2. C15 on 27 groups: same applicants and reference fingerprints as C14, additivity 1.8e-14. The top 4 groups hold 68.2% of the push (R-approved). Non-nameable groups fell from 9.4% of the push to 4.5%, from 31.7% of adverse sets to 10.7%, and from 3.3% of first reasons to 0.2%: routing masked columns by concept worked. Letters with something changeable fell from 81.9% to 59.7%, as intended, because past debt and historical arrears no longer count as changeable. First reasons: payment\_delays 43.8%, requested\_credit 9.8%, existing\_debt 6.8%, previous\_rejections 6.2%, credit\_history 5.4%; the new offer\_terms group (lender outputs) is first for 3.8%. The references agree on the first reason for 88.1%. C16 is unchanged except that clear\_arrears now acts on current\_arrears; the cheapest recourse acts on a stated reason for 29.9% (was 28.8%). C17 holds: claim 3 FALSIFIED (M1 range validity +0.9, seed +1.6, perturbation +0.4; M2 −1.1 and −0.2), M3 grouping +19.3 points of seed stability. C17.1, the four refits of G2 (full data, 79 directions): June-2019 training 0.8524 validation AUC (+0.0017), no proxies 0.8507 (−0.0000), no lender outputs 0.8522 (+0.0015), June 2019 without proxies 0.8492 (−0.0015); PR-AUC, Brier and ECE move as little. Group calibration is unchanged in every variant: observed over predicted default 0.80 for women and 1.33 for men, 1.70 under 25 and about 0.62 from 55. So the protected proxies can be removed at no cost, but removing them does not close the calibration gap, which comes from elsewhere. As fixed before the run, the study keeps the saved G2; the model card says a deployment should drop the proxies and consider June-2019 training. From C18, every script refuses to run when FCR\_EXPECT\_COMMIT names a different commit, and smoke\_c13 fails while any committed explanation result predates a change to its map, levers or code. |
| 2026-12-02 | C17 | Stability and the claim-3 ablations M1–M3 on the C14–C16 rejected validation sample. Definitions are fixed in Section 7.3 before the first real run. smoke\_c17 refits G1 and G2 with 5 other seeds, using the tuned parameters from results/c09 and c10 and the 79 confirmed directions from monotone\_check.csv for G2. Both models subsample features (49% and 52%) and rows (97% and 94%), so seeds genuinely vary. Refits are cached in the working directory so an interrupted run resumes. It recomputes reasons for every model and seed against both references (fixed to production G2's rows), plus 5 ±1% amount perturbations of each production model. It runs C16's levers under G1 and G2, each with its own threshold and approved population, and measures range validity and path monotonicity. It reports M3, groups against raw features, with the same stability metrics. It applies the Section 7.3 rule provisionally. New: fcr.explain.stability, recourse.range\_validity, figures.plot\_paired, and a C17 paragraph in the model card. A synthetic test confirms that range validity catches a path that turns back to rejection. 411 tests pass; the synthetic smoke\_c17 passes. Expected Kaggle time is about 3–4 hours, mostly the 10 refits. Committed as 78a33a0 (code) and 064cb0e (results). Real run on Kaggle at 78a33a0: 3.2 hours, peak 19.4 GB. Ten refits took 9–20 minutes each, with 655–1,746 rounds; attributions for 44 variant × reference combinations took 65 minutes. It covered the same 5,000 applicants as C16. Result: claim 3 is FALSIFIED on validation weeks under the pre-registered rule, because every M1 and M2 effect is under 5 points. M1, G2 minus G1: range validity +0.9 points (96.8% against 95.9%), seed stability +2.5, perturbation stability +0.2. M2, R-approved minus R-all: seed stability −1.3, perturbation stability −0.3. Both models' recourse is almost always range-valid: their paths dip but rarely cross back above the threshold. What did move: (1) G2's score is monotone along each lever more often than G1's (smaller loan 47% against 36%, debt 60% against 40%, arrears 100% against 60%, income 26% against 14%). That is a real effect of the constraints, but path monotonicity is not the pre-registered metric and is reported as exploratory. (2) M3: grouping raises seed stability by 18.9 points (top-4 Jaccard 0.83 for groups against 0.65 for raw features under G2; 0.81 against 0.60 under G1). Raw-feature reasons for the same applicant differ substantially between equally good retrains, and groups absorb most of that. M3 is outside the claim-3 rule, so it does not rescue the claim; it is the main upstream finding. Perturbations of ±1% barely move reasons for any variant (Jaccard 0.98). C23 applies the rule again on test weeks. |
| 2026-12-02 | C16 | Recourse search with re-score confirmation (Section 6.4). configs/recourse.yaml defines five levers, smaller\_loan, pay\_down\_debt, clear\_arrears, pause\_applications and document\_more\_income, each moving its features and the affordability ratios together. Bounds are the 5th–95th percentile of the training applicants G2 approves. fcr.explain.recourse works on the encoded matrix and scores it with the booster directly; a test, and the smoke run on the real explained set, check that this equals G2's own frame scoring. Changed values are rounded to float32, as model inputs are. The search runs a grid of 11 steps per lever, bisects inside the first crossing to 1/1280 of the path, then tries the cheapest pair (6×6 grid) for applicants no single lever flips. Pairs are searched only for rejected applicants: a test caught the search offering pairs to approved rows. Every returned change is rebuilt and re-scored, and the run fails unless 100% re-score below the threshold or if any cell outside the levers and ratios changes. A test fails if any lever feature belongs to an immutable reason group (the C16 exit criterion). The run also reports whether G2's score fell monotonically along each lever's path, and whether the cheapest recourse acts on a reason the letter states. It explains the same 5,000 applicants as C15, checked by fingerprint. 406 tests pass; the synthetic smoke\_c14, c15 and c16 pass. Committed as 8417ea5 (code) and 54da85a (results). Real run on Kaggle at 8417ea5 with the saved G2. It covered the same 5,000 applicants as C15; matrix scoring matched G2's own scores exactly, 100% of returned recourse re-scored below the threshold, and no cell outside the levers changed. Bounds came from 1,039,855 approved training applicants: a smaller loan down to 10,150, debt and arrears down to 0, income up to 120,000. Recourse exists for 50.1% of rejected applicants (one lever 42.5%, two levers 7.6%) and for 49.9% there is none within the bounds and two levers. Alone, a smaller loan flips 35.5% (median change −39%), paying down debt 16.9% (−54%; it applies to the 42% with debt), documenting more income 4.5% (+51%), pausing applications 3.5% and clearing arrears 0.5% (it applies to only 6.3%). Finding 1, for claim 3: G2's monotone constraints do not make realistic recourse monotone. Along the smaller-loan path the score rose somewhere for 52.7% of applicants, along pay-down-debt for 40.5%, along more-income for 74.0%. Only the levers made of constrained features had monotone paths: clearing arrears 100%, pausing applications 92.8%. Each lever moves unconstrained features (amounts, debt, declared income) together with constrained ratios. Section 6.4's statement that G2 recourse is guaranteed consistent therefore holds only for single constrained features, not for the consistent changes an applicant would make. C17 measures the same paths under G1. Finding 2: reasons and advice diverge. The cheapest recourse acts on a reason the letter states for only 28.8% of applicants, because most first reasons are delinquency history, which cannot be changed, while most recourse is "borrow less". Caveat: on a non-monotone path the search finds the first crossing at grid resolution (one tenth of the path), so "smallest" means smallest up to that resolution. Validity is unaffected, since every result is re-scored. |
| 2026-12-02 | C15.1 | Review pass of the reason-group map: Claude checked all 453 features against feature\_definitions.csv. Four corrections. (1) inittransactioncode\_279L, a previous application's transaction type, moved from requested\_credit to previous\_credit\_with\_lender; the rule's pattern was too broad. (2) equalitydataagreement\_891L, a flag for sudden changes in socio-demographic data including family status, moved to the non-nameable household group. (3) repayment\_track\_record now has a null direction and the label "Your record of repaying credit", because it also holds payment amounts. (4) shared\_contact\_details is relabelled to cover employer details. The three moved features rank 301, 352 and 394 of 453 by push, so results barely change, but smoke\_c15 is rerun so results/c15 matches the map. One model-level finding: language1\_981M, the applicant's primary language, is a national-origin proxy (protected under ECOA). It is masked, so it never appears in a letter, but G2 scores it: in C14 it ranks 27th of 453 by push and is among the top 4 features for 5.1% of rejected applicants. Logged as an open decision. docs/REASON\_GROUPS\_REVIEW.md records the pass, with a separate human sign-off column. Committed as 173a109 (map) and 6521650 (results). Rerun on Kaggle at 173a109 with the saved G2: same explained applicants and reference fingerprints as C14, additivity 1.8e-14, and the hand check matched by name to 2e-16. As expected, the corrections moved nothing material. Every share is within 0.1 point of C15: the top 4 groups hold 69.3% of the push, non-nameable groups 9.4%, and the references agree on the first reason for 87.9% of applicants. |
| 2026-12-01 | C15 | Reason groups and the true adverse set (Sections 3.1, 6.2). configs/reason\_groups.yaml has 24 groups and 29 ordered rules, drafted from feature\_definitions.csv. All 453 features match exactly one group, every rule is used, and no masked feature is nameable; tests enforce all three on the committed a04a6f3 registry. Non-nameable groups: masked\_bureau, masked\_application, and household\_and\_related\_persons, a family-status proxy. Immutable groups that are still nameable: income\_type (the age proxy) and shared\_contact\_details (mobilephncnt\_593L). point\_of\_sale\_risk is nameable, because the store's default rate is a factor actually scored. fcr.explain.pipeline repeats C14's references and explained applicants exactly; smoke\_c15 compares the reference fingerprints with results/c14. Group attributions are sums of their members' attributions, so groups stay additive. The adverse set is the top 4 positive groups, over all groups and over nameable ones. A hand check re-derives 10 applicants' groups by summing members by name (synthetic: matches to 2e-16). docs/REASON\_GROUPS\_REVIEW.md records 13 judgment calls and a review checklist per group. Found while checking inputs: the fcr-models notebook had a wrong dataset attached in place of the competition. No result is affected. From C9 on, the models scripts read only the fcr-build output and the models Dataset. Only smoke\_c08 reads the competition, for printout labels, and C8 ran before the notebooks split. The competition locator matches the competition's slug, so it cannot pick up another dataset. Every run since also verified the feature table's hashes, split lock and dataset commit a04a6f3. 399 tests pass; the synthetic smoke\_c14 and c15 pass. Committed as a979b2a (code) and 64d0277 (results). The Mac --local run used the 50k sample with quick-fit models, so its numbers only exercise the code; the real run is the Kaggle one at a979b2a with the saved G2. In that run, the same 5,000 rejected validation applicants were explained against references whose fingerprints are identical to C14's. Groups are additive to machine precision, and every adverse set holds 4 positive groups. The top 4 groups carry 69.3% of each applicant's push toward default (R-approved), against 21% for the top 4 features in C14, which is the quantitative case for grouping. Restricted to nameable groups, they carry 67.6%. Non-nameable groups hold 9.4% of the push, would be among the top 4 for 31.7% of applicants, and would be the first reason for 3.3%. 81.9% of letters contain a reason the applicant can change, but only 34.5% lead with one. First reasons under R-approved, nameable: payment\_delays 41.0%, requested\_credit 15.1%, existing\_debt 8.0%, recent\_delinquency 6.6%, recent\_enquiries 6.2%, shared\_contact\_details 5.2%. income\_type, the age proxy, is never first but sits in 9.3% of adverse sets. The reference changes the reasons at group level too: the same first reason for 87.8% of applicants, mean Jaccard 0.85, identical sets for 62.7%. Pre-registered M2 needs ≥ 10 points of change in stability or recourse validity; C17 measures that properly. |
| 2026-12-01 | C14.1 | The model-card test now tolerates a committed results/c14; it had failed in 353d011 because the Mac commands did not stop on a failing test, and the commit commands are now chained with && so they do. gbm.lgb\_frame sets category values outside the training levels to missing explicitly. pandas did this silently before; pandas 3 deprecates that and a later version will raise. Scores are unchanged, and a new test pins the behaviour. Committed as 4cea053; 387 tests pass. |
| 2026-11-30 | C14 | Interventional TreeSHAP on G2 (Section 6.1), plus the two housekeeping fixes. shap 0.54 refuses interventional attributions for any model with categorical splits; it allows only path-dependent mode, which has no explicit reference population. G2 splits on 47 categorical features, so fcr.explain.treeshap implements exact interventional TreeSHAP on LightGBM's dumped trees. Tests match brute-force Shapley values to 1e-15 (categorical splits, NaN, zero-as-missing, no missing handling), shap on numeric models to 4e-8, and LightGBM's pred\_leaf exactly. On a G2-sized model (1,009 trees, 23 leaves, 450 features), 1,000 applicants against 1,000 references take 8 s. References come from training weeks, 1,000 rows each: R-all at random, R-approved from the riskiest 10% of training approvals (new explain.reference\_band\_share). smoke\_c14 explains up to 5,000 rejected validation applicants against both. It checks additivity (tolerance 1e-6 on raw log-odds), leaf routing, the base value, and that every sum against R-approved is positive. It writes feature-level aggregates only, and the model card's Explanations section fills from them. Housekeeping: smoke\_c13 takes the models' dataset commit from results/c11 and fails while results/c07 is from another build; config\_fingerprint narrowed (new value 8c885ed745ca7fc0). 386 tests pass; the synthetic runs of smoke\_c07, c12 and c14 pass. Committed as 12645bf (code) and 353d011 (results). The results commit went in with one failing test: test\_model\_card collided with the real results/c14. That test is fixed in C14.1. Real run on fcr-models at 12645bf with the saved G2. R-approved was drawn from 103,986 training approvals with raw scores from −3.370 to −2.947; the mean PD at the mean score is 3.52%, against 1.19% for R-all. 5,000 of 13,930 rejected validation applicants were explained, at 48–50 s per reference. Leaf routing matched LightGBM exactly on 2,000 applicants × 1,009 trees. The largest additivity error is 3.6e-14 against R-all and 1.8e-14 against R-approved. Every sum against R-approved is positive (minimum 0.225). The run took 235 s with a peak of 12.9 GB. Findings, at feature level. (1) The push toward default is spread thin: a median of about 200 features push each rejected applicant toward default, and the top 4 carry 21% of it. Four feature-level reasons would describe a fifth of the decision, so the reason groups of C15 are required, not optional. (2) Masked features carry 7.7% of the push and are the first feature for 3.1% of applicants under R-approved. That is smaller than the risk in Section 11 feared. (3) The reference moves the answer less than expected: the same first feature for 83.3% of applicants, top-4 Jaccard 0.82, an identical top-4 set for 56.9%. M2 at group level (C17) will say whether that holds. (4) The most common first feature under R-approved is mobilephncnt\_593L, at 18.0%. The competition's definitions describe it as the number of persons sharing the applicant's mobile number; C15 confirms this from feature\_definitions.csv. It is not something a letter can ask an applicant to change. (5) Income type, the age proxy in Section 4.4, ranks eighth by mean push and is the first feature for 1.2% of applicants. |
| 2026-11-30 | C13 | Model card draft (docs/MODEL\_CARD.md), generated from results/ so no number is typed by hand; sections without evidence say Pending and name the commit that fills them; test-week performance deferred to C23. A coverage check on the 50k sample explained C12's reason-drift step: bureau fields about closed contracts (their total amount, worst-arrears dates, financial institution) go from about 1% to 76-80% coverage in June 2019, and others start in March or September 2019. For the first five training months the data has almost no closed-contract history, so in training "missing" means "not collected yet" before June 2019 and "no closed contracts" after it, while validation and test only ever have the second meaning. Logged as a limitation and as a planned ablation (G2 trained from June 2019). Committed as d853264; 371 tests pass. Local run on the a04a6f3 sample (the same dataset the models were trained on): the card builds at 9,922 characters with 9 of 11 sections filled (Explanations pending C14+, Test-week performance pending C23). The coverage check covers 50 features (S0's plus G2's top 30) and found 12 steps of 15 points or more: overdueamountmax2\_398A, financialinstitution\_382M, dpdmax\_757P, overdueamountmaxdateym\_994D and dpdmaxdateym\_896D go from 1% to 80% in June 2019; totalamount\_6A from 1% to 76% and numberofoverdueinstlmaxdat\_148D from 1% to 56% in the same month; amtinstpaidbefduel24m\_4187115A (0% to 43%) and maxdbddpdtollast6m\_4187119P (0% to 30%) start in March 2019; avgdbdtollast24m\_4525197P goes from 6% to 57% in September 2019; overdueamountmaxdateym\_2D goes from 51% to 80% in February 2019. Two warnings in that run were false alarms, both logged under open decisions: the "models at 3833f48" note read a stale results/c07 manifest, and the "configs/ changed" note fires because the fingerprint hashes all of config.yaml, not only its feature settings. |
| 2026-11-30 | C12 | Monitoring on validation weeks (Sections 5.4, 5.5), using the saved models and thresholds and refitting nothing: weekly Gini per model with slope and residual spread reported separately; PSI of the G2 score and its 30 highest-gain features, training weeks against each validation month; reason drift as S0's first reason by month (SHAP reasons follow in C16); approval rate, adverse impact ratio, default rate and mean PD by age band, sex, family status and disability-coded income type, each model at its own threshold. A shared loader returns the three calibrated models from the models Dataset (or fits them quickly off Kaggle, labelled as such). On the 50k sample: score PSI at most 0.06; tax-registry amounts shift sharply (PSI above 3) despite C5's harmonisation; men and women are approved at the same rate (85%) though men's observed default rate is 2.6 times women's at the same mean PD, worth checking on the full data. 366 tests pass. Real run on the saved models: weekly Gini over 14 validation weeks G2 mean 0.695 (min 0.604), slope +0.0023 per week, residual sd 0.044, so no decay; score PSI at most 0.030 in every validation month; 7 of G2's top 30 features shift by 0.25 or more (masked financial-institution modes, bureau date summaries, employment start date), yet the score holds because no feature carries more than 3% of the gain. No group below the four-fifths line for any model. The finding is calibration within groups: observed over predicted default is 0.80 for women and 1.33 for men, 1.70 under 25 and about 0.62 from 55, in all three models, so at equal true risk women and older applicants get a higher PD. Reason drift found S0's top reason (largest overdue amount, closed contracts) at 2% of rejections in January to May 2019 and 34% from June, a step the score PSI cannot see. |
| 2026-11-30 | C11 | Calibration and the threshold (Section 5.3). Method per model chosen by lowest out-of-fold Brier among none, sigmoid and isotonic, a rule set after the sample showed isotonic overfitting 3,042 validation cases and before any real number. Decision written on G2's raw log-odds so the 85% approval rate is exact; tau reported as the calibrated PD there. S0 is refit and saved as s0.pkl (C8 kept no file); the model store now handles any file type. Saved per model: calibration map and threshold; production.json names G2. On the 50k sample: sigmoid chosen for all three; G2 validation approval 85.01%, rejected share of defaults 62% (S0 49%, G1 61%). 359 tests pass. Real run: sigmoid chosen for S0, G1 and G2; τ = 4.37%, 85.001% approved, 62.5% of validation defaults caught; S0 refit in 454 s; 12 min, peak 14.6 GB. The models Dataset now holds G1, G2, S0, three calibrations and production.json. |
| 2026-11-30 | C10 | G2 (Section 5.2): directions file with nine rules, data check on training weeks, LightGBM with the confirmed directions as monotone constraints, ICE verification on 1,000 validation applicants per constrained feature, scored with G1 as well. A model store finds earlier models in the run's output or any attached input and copies them into the new output, so each models Dataset version holds every model so far. On the 50k sample: 76 directions enforced, G2 0 wrong-way curves of 76,000, G1 51% (12.8% material), G1 0.795 vs G2 0.796 AUC. 349 tests pass. Real run on dataset a04a6f3: 79 of 80 matched directions confirmed (declared income again too weak, ρ +0.0035) and enforced; search 40 trials in 35 min, refit 1,009 rounds; validation ROC-AUC 0.851 vs G1 0.853 (monotonicity costs 0.002), PR-AUC 0.166 vs 0.169. ICE: G2 0 of 79,000 curves against a declared direction; G1 67.2%, of which 13.2% by more than 0.1 percentage points of PD (worst 3.9 points). G2 becomes the production model. |
| 2026-11-28 | C9.1 | Kaggle unzips every .zip in a notebook's output when it becomes a Dataset, so fcr\_sample.zip left a sample-only manifest at the Dataset root and the locator stopped there. It now accepts only a directory that holds the full table. The models notebook reads the fcr-build notebook's output directly as an input; a Dataset assembled from the downloaded zips can only ever hold the sample, by design. |
| 2026-11-27 | C9 | G1 LightGBM (Section 5.2): bounded Optuna search on a training subsample, refit on all training weeks, model saved for later commits. Every frame handed to LightGBM is re-checked for test weeks and the run reports test rows seen (0). Leakage probe: G1 refit without the static\_0 "last" summaries. On the 50k sample with 8 trials: validation ROC-AUC 0.795; the 36 probe features hold 8.2% of the gain and removing them changes validation AUC by +0.001, so no sign of post-decision information. From here on, building features and training models are separate Kaggle notebooks (fcr-build, fcr-models), so each output becomes its own Dataset. 340 tests pass. Real run on dataset a04a6f3: 40 trials in 31 min (28 complete, 12 pruned), best search AUC 0.843; refit 914 rounds in 15 min; validation ROC-AUC 0.853, PR-AUC 0.169, against S0's 0.789; probe drop 0.0007; test rows seen 0; 74 min, peak 17.3 GB. |
| 2026-11-27 | C5.3 | The composed payment months anchor credit\_bureau\_a\_2: payment-history rows dated after the decision (C5.2 run: 18.5M active-contract and 4.2M closed-contract rows) are dropped whole instead of only having the date nulled, since their days-past-due values still fed the aggregates. The build now reports, per days-past-due column, how many anchor-dropped rows carried positive values. Requires another fcr-features version. Real run at a04a6f3: the anchor dropped 22.4M of 188.3M payment rows (11.9%). Most carried no days-past-due value (future schedule entries), but of those that did, 20.9% of terminated-contract rows (839k of 4.0M) and 4.4% of active-contract rows (183k of 4.1M) showed positive days past due: payment behaviour after the decision, which had been feeding the aggregates. It was real leakage, and its size is measurable: the S0 scorecard, rebuilt by the same code on the two datasets, fell from validation ROC-AUC 0.799 (3833f48, before C5.3) to 0.789 (a04a6f3, after), and the only change between those datasets is this anchor. Every model from C9 on is trained on a04a6f3. |
| 2026-11-27 | C8 | S0 scorecard (Section 5.2): optbinning WoE bins, sign-constrained forward selection by IV, L2 logistic regression, PDO points, points-below-maximum reasons. A guard removes the test rows right after the dataset is verified and raises if a test week reaches model code. First attempt dropped wrong-sign features after fitting and lost 10 of 30 slots; backfilling then never converged because each replacement was another collinear late-payment feature, hence the sign gate inside selection. On the pre-C5.2 50k sample: 30 features, validation ROC-AUC 0.774 (74 defaults, so wide uncertainty), top first reasons employment start date missing, days past due, income type, total amount. The new raw-calendar check failed that sample on two year features, as intended. 333 tests pass. Real run on dataset 3833f48: 30 features, validation ROC-AUC 0.799 / Gini 0.598 / PR-AUC 0.105, train 0.776; selection took 154 s and peaked at 14.5 GB; all five hand-checked applicants re-derive exactly. Finding: income type is the first reason for 34% of declines because pensioners score highest, an age proxy (Section 4.4). |
| 2026-11-27 | C5.2 | Found while building S0: the top scorecard reason on the sample was the calendar year of the largest overdue amount, with the most recent bin (2018.85 and later) scoring as riskier, which is the calendar, not the applicant. Eight year and month column pairs across credit\_bureau\_a\_1, a\_2 and b\_1 are now composed into end-of-month dates and follow the event-date rules (Section 5.1). Pairs confirmed by identical case-level missingness on the sample; the build fails if a pair disagrees on more than 1% of rows. Synthetic generator v6 carries one real-named pair. Requires a dataset rebuild: fcr-features gets a new version; the split and its lock do not change. Real run at 3833f48: all eight pairs composed with zero missingness mismatches and zero invalid months; 949 candidate features, 451 kept. |
| 2026-11-27 | C7.1 | Sample bug: polars stores group counts as UInt32, and under NumPy 2's type promotion count × 50,000 stayed UInt32 and wrapped. Train non-defaults (1,239,558 × 50,000) came out as 1,211 instead of 40,597; the small default strata did not overflow, which is why their counts were right. Synthetic data (2,000 rows) never reached the limit. Fixed by casting to float64, plus an assertion that the allocation sums to n and a regression test at a size that overflows. Lesson for later commits: any arithmetic on polars counts at real-data scale casts first. |
| 2026-11-27 | C7 | Split frozen with validation at weeks 64–77 (Section 4.5), in configs/split\_lock.json with a case fingerprint per split. Feature table written as a versioned dataset for a private Kaggle Dataset, fcr-features: a manifest with commit, config fingerprint, feature list, file hashes and the split lock, plus a 50k sample stratified by split × target for local work (data/, never git). Every load verifies hashes, columns and split. C5 runs as its own process before C7 on Kaggle so the two memory peaks (18 GB, 16 GB) never stack. 316 tests pass. Real run at f8e4911: the split reproduces Section 4.5 exactly (1,282,082 / 92,870 / 151,707 cases; 42,524 / 2,255 / 3,215 defaults) and its lock is committed; the full table is 1,526,659 cases × 467 features (483 MB), and reloads with every check passing. With C6.1, 467 features are kept (450 before). The smoke check failed the sample: 4,989 cases instead of 50,000, with default rates of 53% in train (C7.1). After C7.1 at fb71b79: 50,000 sample cases with default rates of 3.32% / 2.43% / 2.11% against 3.32% / 2.43% / 2.12% in full; registry, manifest, split summary and lock committed under results/c07. Phase 1 exit criterion met. |
| 2026-11-27 | C6.1 | Near-constant rule changed from a 99.5% top-value share to a count: at least 1,000 training rows must differ from the most common value. The share rule had dropped 28 delinquency features (previous-application days past due, overdue amounts and instalments, total overdue debt) that still had 1,100–5,000 informative training cases. Every other constant drop has 237 or fewer, so 1,000 sits in a natural gap, chosen without looking at the target. Configured ratios now always win correlation ties: debt-to-income had lost to raw current debt at ρ = 0.995, but obligations relative to income is the reason a lender gives. Real numbers come with the C7 run. |
| 2026-11-27 | C6 | Screening, ratios, feature registry, protected and proxy exclusion. Ten address district and ZIP columns added as proxies (Section 4.4). All screens run on training weeks only (Section 5.1). Correlation ties go to the more explainable statistic, and a feature that caused a drop is never dropped later, so every drop names a kept feature (a test caught the chained case). Four ratios; categories capped at 50 training levels. Reviewed anchor-drop expectations in date\_roles.yaml (registry c 22%) so the C5 warning fires only on a new surprise. Tests tie proxy and ratio columns to the real schema. 298 tests pass. Real run at dd43195: 985 candidates; 450 kept, 268 dropped as missing, 183 as correlated, 58 as near-constant; 13 protected and 13 proxy features excluded; 47 category features (7 capped at 50 levels); 1,526,659 cases, 0.47 GB, 88 s, peak 16.2 GB. Review of the registry found two rules too blunt (C6.1). |
| 2026-11-27 | C5.1 | New retrieval date role (bureau response, assignment and refresh dates; registry a's record date): dropped, never used. A per-column lag profile showed every retrieval column 100% after the decision (mostly 8–30 days) and registry a's record date constant within each case. Every event column's post-decision values fall within 30 days, so the snapshot was taken up to about a month after each decision; the residual risk for pre-aggregated static\_0 fields is in Sections 5.1 and 11. Re-run at 879f840: 981 features, 262 s, peak 18.35 GB; tax\_registry\_1 covers 999,789 cases; anchors drop 7.3% of registry b and 21.7% of registry c, whose last month is processed after the decision (the drop working as intended). 278 tests pass. |
| 2026-11-27 | C5 | Leakage control and aggregation on the real data: dates parsed, sentinels nulled, future event values nulled, every date converted to days before the decision; depth 1 and 2 aggregated chunk by chunk; tax registries harmonised. 981 candidate features, 873 numeric, 97 categorical, 11 boolean; 65 over 95% missing. Finding: anchoring registry a on its record date dropped 53% of its rows, because that date is when the lender pulled the data, not when the deduction happened. Fixed in C5.1. |
| 2026-11-27 | C4.1 | C4 results committed under `results/c04/`. Config now records C4's decisions: 12 protected columns (was 3), income type kept with disability codes recoded, `a55475b1` read as null, one reviewed false positive. Tests tie the config to the committed schema: every protected column must exist, and every column the inventory flagged must be decided. Synthetic generator v2 matches the real data: nulls instead of empty strings, chunks cut at case boundaries, a sex column. Section 4 rewritten from measured figures; new Section 4.7 on drift; feature-engineering steps for leakage by date role and tax-registry harmonisation. 243 tests pass. |
| 2026-11-27 | C4 | EDA on the real data at c531cdc, 112 s, peak 16.5 GB. Split sizes 1,282,082 / 92,870 / 151,707 with default rates 3.32% / 2.43% / 2.12%; the pandemic declaration falls in week 63, the last training week. Zero empty strings; 62 columns over 95% missing. `a55475b1` tops 53 of 63 masked columns. Protected inventory found sex and gender columns, five birth dates, five family/marital columns and disability codes in income type. The tax registries cover successive periods (c, then a, then b). No case spans chunks in any family. All 57 date columns parse; 38 have values after the last decision date. |
| 2026-11-27 | C3 | Real data loads and matches the published figures exactly: 1,526,659 base rows, 47,994 defaults (3.14%), decisions 2019-01-01 to 2020-10-05. 17 families, 464 feature columns; every column follows the suffix convention and has a definition; no duplicate keys, no case\_ids outside base, no chunk type conflicts. All 57 D (date) columns are stored as strings; L columns mix Float64 (143), String (31) and Boolean (13). credit\_bureau\_a\_2 has 188.3M rows (about 136 per case); the registry check alone peaked at 16.1 GB of Kaggle's 31 GB. Coverage varies widely: credit\_bureau\_b reaches 36,500 cases (2.4%), the three tax registries 458k, 151k and 482k. |
| 2026-11-27 | C2 | Ported Project 2's provider, quota ledger, prompt cache, JSON repair and tracer into `fcr.llm` (google-genai 2.22 to 3.6.1 checked). Roles are generation, extraction and grader; config validation rejects a grader that shares a model with generation. JSON truncation repair can be switched off, and claim lists use it off. Tracer generalised to a generic `decision` event. 216 tests pass. Live smoke at 749386d: 4 of 5 models answer, cache and fallback work on real Groq calls; gemma-4-31b-it returned 503 UNAVAILABLE (provider overload) and stays as the last extraction fallback. Both projects share API quotas but keep separate ledgers. |
| 2026-11-27 | C1.1 | Kaggle mounts the competition at `/kaggle/input/competitions/<slug>`. Config fixed; `fcr.data.paths.locate_competition_dir` falls back to known layouts. With the pinned lock, Kaggle (Python 3.13) runs identical versions to the Mac and passes all 71 tests. |
| 2026-11-27 | C1 | Built in clean Python 3.12 and 3.11 venvs; Mac (3.12.5) and Kaggle (3.13.18) smoke pass. Added `fcr.data.naming` early so fixtures and the C3 loader share one definition. Finding: a loose install left Kaggle on different major versions (polars 1.35 vs 2.2, pandas 2.3 vs 3.1), so Kaggle now installs the pinned lock. |
