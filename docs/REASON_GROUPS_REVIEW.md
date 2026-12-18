# Reason-group map: drafting notes and review log

`configs/reason_groups.yaml` maps each of G2's 453 features to exactly one of 27 reason groups (24 before the C15.2 revision) (C15, Section 6.2).
An LLM coding assistant drafted it from the competition's `feature_definitions.csv`, which stays out of git. Each group must be
reviewed by hand before C18 uses the groups in letters (Section 6.2). The tests enforce the mechanics: every
feature is in one group, no rule is unused, and masked features are never nameable. The judgment calls below
are what a human reviewer has to check.

To review with the descriptions alongside, run this once locally. It writes `data/reason_group_review.csv`,
which is never committed:

    python scripts/smoke_c15.py --local --definitions data/feature_definitions.csv

## Judgment calls

1. **Masked columns go to two generic, non-nameable groups, whatever the column means.** For example, `rejectreason_755M` is a
   rejection reason, but its values are hashed codes, so no letter can say which reason (failure mode 9).
   Bureau-side codes go to `masked_bureau` and everything else to `masked_application`.
2. **`household_and_related_persons` is not nameable.** It holds the number of children, related persons and their roles,
   and the address role. Family status itself is protected and excluded from the model (Section 4.4), and these
   features carry it by proxy. A letter citing "your household" would point at family status. The group's attribution
   is still counted and reported, so the push it carries is visible rather than silently dropped.
3. **Income type is its own group and is immutable.** It is the age proxy identified in Section 4.4. It may be named, as
   Regulation B permits, but recourse never proposes changing it.
4. **`shared_contact_details` is nameable but immutable.** `mobilephncnt_593L` is the number of persons sharing the
   applicant's mobile number, and it was the most common first feature in C14 (18% of applicants under R-approved).
   It is a genuine scored factor, close to the identity-verification reasons lenders already give, but it is nothing
   an applicant can act on.
5. **`point_of_sale_risk` is nameable.** It holds the store's first-payment-default rates, so part of the decision rests on where the
   applicant applied rather than on the applicant. Regulation B asks for the factors actually scored, so hiding it
   would be unfaithful. This is worth a sentence in the writeup.
6. **Delinquency is split into four groups:** how late (`payment_delays`), how many instalments (`overdue_instalments`),
   how much money (`overdue_amounts`) and how recently (`recent_delinquency`). Together they carry the largest
   share of the push, and specific reasons are what Regulation B asks for. The risk is that correlated groups share
   credit between them, which C17's stability analysis will show.
7. **Days-before-due columns (`dbd`) sit with days past due.** They measure the same thing, payment timing, with the sign
   flipped. The group's direction is +1, and a letter states each applicant's own sign.
8. **Debt on closed contracts counts as existing debt** (`outstandingamount_354A`, `totaloutstanddebtvalue_668A`). An amount still
   outstanding on a closed contract is debt the applicant owes.
9. **Tax-registry amounts and tax-deduction counts go to `income`,** as evidence of earned income.
10. **Incoming-payment counts go to `repayment_track_record`** (`cntincpaycont9m_3716944L`, `cntpmts24_3658933L`).
    "Incoming" is read from the lender's side, meaning the client's repayments.
11. **`annuity_to_credit__ratio` goes to `affordability`,** although C10 left it without a monotone constraint, because its
    direction depends on the loan term.
12. **The catch-alls are large:** the rest of the previous-applications tables goes to `previous_credit_with_lender` (49
    features after the C15 review), and the rest of the bureau tables goes to `credit_history` (74). These are broad concepts. If either
    turns out to dominate adverse sets, splitting it (for example closed and active contracts) is a candidate change.
13. **`requested_credit` and `affordability` are mutable:** a smaller amount or a longer term is a change the applicant can make.
    Which members recourse may move, and within what bounds, is decided in C16.

## Review pass, 2026-12-02 (C15.1)

The assistant went through all 453 features against `feature_definitions.csv`, group by group, after the real C15 run.
It found four problems and one model-level concern, and the map now has the four corrections:

- **`inittransactioncode_279L` was in `requested_credit`.** It is the type of the first transaction on a *previous*
  application. The rule's pattern `^inittransaction` was too broad. Both statistics now go to `previous_credit_with_lender`.
- **`equalitydataagreement_891L` was nameable, in `application_details`.** It flags sudden changes in socio-demographic data,
  family status included, so naming it could reveal a change in family status. It now sits in the non-nameable
  `household_and_related_persons`. Its push is negligible (rank 394 of 453 in C14).
- **`repayment_track_record` had direction -1 and the label "paid on time or early".** The group also holds payment *amounts*
  (average and maximum instalment, total settled), which have no single direction. The direction is now null and the
  label is "Your record of repaying credit".
- **`shared_contact_details` named only the applicant's phone and documents.** It also holds employer-level signals: other
  clients sharing the employer's phone, and recent applications from the same employer. The label now says
  "contact or employer details".
- **Concern for the model, not the map: `language1_981M` (the applicant's primary language) is a national-origin proxy.**
  National origin is protected under ECOA. The feature is masked, so it lands in a non-nameable group and can never
  appear in a letter, but G2 does score it. In C14 it ranks 27th of 453 by push toward default and is among the top 4
  features for 5.1% of rejected applicants. It is logged as an open decision: add it to `protected.proxy_columns`
  and measure the cost when G2 is refit for the training-window ablation.

Kept after review: `maxdpdinstlnum_3546846P` (the instalment number at the worst delay) stays in `payment_delays`, though it
measures position rather than lateness. `numberofoverdueinstlmax_1039L` stays in `overdue_instalments`: its definition
reads "number of outstanding instalments", but its name and its statistics are those of a maximum overdue count, so the
definition looks mislabelled. `status_219L` and `lastst_736L` (previous application status) stay in `previous_rejections`,
although a status can also be "approved"; the group has no fixed direction for that reason.

## Independent review, 2026-12-02 (C15.2)

A separate reviewer, which had not drafted the map and was not shown these notes, checked all 453 features against
their definitions. It judged the map not fit for letters as it stood. Every high-severity issue is either fixed
in the map or measured in the C17.1 refit:

| Issue raised | Decision |
| --- | --- |
| `__count` features (how many records exist) sat in delinquency and debt groups; in `recent_delinquency` (direction -1) a higher count would read as "longer ago" | Fixed: counts go to `credit_history`, `previous_credit_with_lender` or `household_and_related_persons` by table; `__count_positive` (a real delinquency count) stays |
| Masked columns of known concept (rejection reasons, contract status, employer, purpose) were dumped in generic groups, so a top-4 masked group gave an inaccurate or vague letter | Fixed: routed by concept through explicit rules (values are never stated, failure mode 9); only education and language stay masked; `masked_bureau` removed. A test fails if a masked column reaches a nameable group by any other route |
| What a letter says when a non-nameable group is a principal reason | Rule for C18: the letter must disclose that other credit-file information also contributed; omitting that is an omission failure |
| `existing_debt` ("currently owe", mutable) held closed-contract debt and past peaks | Fixed: those moved to `credit_history`; `existing_debt` now holds only current balances |
| `overdue_amounts` (partly mutable) was mostly closed or peak amounts | Fixed: split into `current_arrears` (partly mutable, the clear-arrears lever) and `overdue_amounts` (historical, immutable) |
| `requested_credit` held lender outputs (maximum annuity offered, interest rate, cross-sell flag, application process) | Fixed in the map: new immutable group `offer_terms`. Measured in C17.1: a G2 variant without the two lender outputs that could be circular |
| `point_of_sale_risk` label read the wrong way ("repayment rates" for default rates) and is a neighbourhood proxy | Fixed label: "Late-payment rates among other customers of the store where you applied". Kept nameable (a factor actually scored); a disparate-impact test is logged as open |
| Protected proxies are hidden from letters but still scored (language, household features, family-status change flag) | Measured in C17.1: a G2 variant without them. The study keeps the saved G2 (decision fixed before the refit) so Phases 3-5 stay comparable; the model card states what a deployment should drop |
| `income_type` nameable although an age, pension and disability proxy | Kept nameable and immutable. Pensioners are scored lower risk, not higher (not disfavoured); disability codes are already recoded to OTHER in the model (Section 4.4); C12 found no age band below the four-fifths line |
| `income` direction -1 covered counts, dates and old income | Fixed: split into `income` (amounts, -1) and `income_records` (counts, dates, earlier stated income; no direction, immutable) |
| `annuity_to_credit__ratio` has no clear direction | Fixed: moved to `requested_credit` (no direction) |
| `credit_history` catch-all mixed terms and distress signals | Fixed: `credit_terms` (rates, limits, collateral, schedules, prolongations) split out; `maxdpdinstlnum` (a position, not days late) moved to `credit_history` |
| Smaller relabels | Done: `current_instalments` "size and number", `active_credit_count` now includes contracts opened in 3 months (moved from enquiries), `previous_rejections` relabelled "outcome of your previous applications", `application_details` relabelled and gains `homephncnt`, `banking_relationship` relabelled to include contact history |
| Left as is, noted | `shared_contact_details` may proxy household (shared phones): fair-lending test logged as open. `numberofoverdueinstlmax_1039L` definition conflict and `firstquarter`..`fourthquarter` meaning: unresolved, members kept where their names put them |

## Review log

The first column records the assistant's pass against the definitions. The second is for a human reviewer, since the map
is meant to be checked by someone other than its author (Section 6.2). Groups marked * changed in the review pass
and are the ones most worth a second look.

Groups after C15.2: the table below predates the revision; the independent review above supersedes it as the
second check, and the human sign-off column remains open for anyone who reviews the map later.

| Group | Assistant review, 2026-12-02 | Human sign-off | Notes |
| --- | --- | --- | --- |
| payment_delays | [x] | [ ] | dbd columns share the group, sign flipped; maxdpdinstlnum is a position, kept |
| overdue_instalments | [x] | [ ] | 1039L definition looks mislabelled (see above) |
| overdue_amounts | [x] | [ ] | |
| recent_delinquency | [x] | [ ] | dates of worst or last delinquency; direction -1 (longer ago, lower risk) |
| repayment_track_record * | [x] | [ ] | direction set to null; label broadened |
| existing_debt | [x] | [ ] | includes balances still owed on closed contracts |
| current_instalments | [x] | [ ] | |
| active_credit_count | [x] | [ ] | |
| credit_history | [x] | [ ] | broad (74): terms, dates, limits, rates, collateral of bureau contracts |
| recent_enquiries | [x] | [ ] | |
| previous_rejections | [x] | [ ] | status columns can also mean approved; direction null |
| previous_credit_with_lender * | [x] | [ ] | gained inittransactioncode_279L |
| income | [x] | [ ] | tax-registry evidence; assignment date and request type are weak members |
| affordability | [x] | [ ] | |
| requested_credit * | [x] | [ ] | lost inittransactioncode_279L |
| employment | [x] | [ ] | |
| shared_contact_details * | [x] | [ ] | label broadened to employer details |
| income_type | [x] | [ ] | age proxy (Section 4.4): nameable, never recourse |
| household_and_related_persons * | [x] | [ ] | gained equalitydataagreement_891L |
| application_details * | [x] | [ ] | lost equalitydataagreement_891L; 3 features, negligible push |
| banking_relationship | [x] | [ ] | |
| point_of_sale_risk | [x] | [ ] | the store's default rates; nameable on purpose |
| masked_bureau | [x] | [ ] | |
| masked_application | [x] | [ ] | holds language1_981M, a national-origin proxy (open decision) |
