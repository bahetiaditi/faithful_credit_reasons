# Reason-group map: drafting notes and review log

`configs/reason_groups.yaml` maps each of G2's 453 features to exactly one of 24 reason groups (C15, Section 6.2).
Claude drafted it from the competition's `feature_definitions.csv`, which stays out of git. Each group must be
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
12. **The catch-alls are large:** the rest of the previous-applications tables goes to `previous_credit_with_lender` (55
    features), and the rest of the bureau tables goes to `credit_history` (74). These are broad concepts. If either
    turns out to dominate adverse sets, splitting it (for example closed and active contracts) is a candidate change.
13. **`requested_credit` and `affordability` are mutable:** a smaller amount or a longer term is a change the applicant can make.
    Which members recourse may move, and within what bounds, is decided in C16.

## Review log

Tick each group after checking its members in `data/reason_group_review.csv` against its labels, direction,
mutability and nameable flag. Record any change in the map, and note it here.

| Group | Reviewed | Notes |
| --- | --- | --- |
| payment_delays | [ ] | |
| overdue_instalments | [ ] | |
| overdue_amounts | [ ] | |
| recent_delinquency | [ ] | |
| repayment_track_record | [ ] | |
| existing_debt | [ ] | |
| current_instalments | [ ] | |
| active_credit_count | [ ] | |
| credit_history | [ ] | |
| recent_enquiries | [ ] | |
| previous_rejections | [ ] | |
| previous_credit_with_lender | [ ] | |
| income | [ ] | |
| affordability | [ ] | |
| requested_credit | [ ] | |
| employment | [ ] | |
| shared_contact_details | [ ] | |
| income_type | [ ] | |
| household_and_related_persons | [ ] | |
| application_details | [ ] | |
| banking_relationship | [ ] | |
| point_of_sale_risk | [ ] | |
| masked_bureau | [ ] | |
| masked_application | [ ] | |
