"""C18: the verifier classifies 12 hand-built letters correctly, one per failure mode plus 3 clean ones.

The applicant and model are hand-built so every expected verdict can be worked out on paper:

    raw = -4 + 0.001 credit + 0.002 debt + 0.45 delays + 0.3 enquiries + 0.4 masked (+ 0.5 if credit < 300)
    applicant: credit 1,200, debt 500, delays 2, enquiries 1, masked 1, history 5   -> raw -0.2, threshold -1.0

    group attributions (reference 0): requested_credit 1.2, existing_debt 1.0, payment_delays 0.9,
    masked_application 0.4, recent_enquiries 0.3, credit_history 0
    true adverse set over nameable groups: requested_credit, existing_debt, payment_delays, recent_enquiries;
    over all groups masked_application is fourth, so a letter must disclose that other information contributed.

    recourse: a loan of 350 re-scores to -1.05 (approved), but the small-loan bump makes 200 (the bound) -0.7, so
    "below 350" is false; a loan of 600 re-scores to -0.8 (still rejected); debt paid to 0 gives -1.2.
"""

import numpy as np
import pytest

from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.generate.template import template_letter
from fcr.verify import verifier as V
from fcr.verify.claims import Claim, Letter

FEATS = ["credamount_770A", "currdebt_22A", "delays", "enquiries", "masked", "household", "history"]
GROUPS = [
    ("requested_credit", "The amount and terms of the credit you applied for", 1, "mutable", True, ["credamount_770A"]),
    ("existing_debt", "Amount of debt you currently owe", 1, "mutable", True, ["currdebt_22A"]),
    ("payment_delays", "How late your payments have been on past or current credit", 1, "immutable", True, ["delays"]),
    ("recent_enquiries", "Number of recent credit applications and credit-bureau enquiries", 1, "partly_mutable", True,
     ["enquiries"]),
    ("credit_history", "Length and extent of your credit history", None, "immutable", True, ["history"]),
    ("masked_application", "Other information about your application", None, "immutable", False, ["masked"]),
    ("household_and_related_persons", "Information about your household", None, "immutable", False, ["household"]),
]
COEF = np.array([0.001, 0.002, 0.45, 0.3, 0.4, 0.0, 0.0])
X = np.array([[1200.0, 500.0, 2.0, 1.0, 1.0, 0.0, 5.0]])
THRESHOLD = -1.0
LOAN = rec.Lever(id="smaller_loan", action="Apply for a smaller amount", kind="scale_down", anchor="credamount_770A",
                 features=["credamount_770A"], sentence="Applying for {value} instead would likely change the outcome.")
DEBT = rec.Lever(id="pay_down_debt", action="Pay down existing debt", kind="scale_down", anchor="currdebt_22A",
                 target=0, features=["currdebt_22A"],
                 sentence="Reducing the debt you currently owe to {value} would likely change the outcome.")


def score(M: np.ndarray) -> np.ndarray:
    return -4 + M @ COEF + 0.5 * (M[:, 0] < 300)


@pytest.fixture(scope="module")
def world():
    gmap = grp.GroupMap.model_validate({
        "groups": [{"id": g, "customer_label": lab, "analyst_label": g, "direction": d, "mutability": m,
                    "customer_nameable": n} for g, lab, d, m, n, _ in GROUPS],
        "rules": [{"group": g, "features": f} for g, *_, f in GROUPS]})
    a = grp.assign(gmap, FEATS, {})
    cfg = rec.RecourseConfig(bounds={"low": 0.05, "high": 0.95}, grid_points=11, bisection_steps=7,
                             pair_grid_points=6, max_levers=2, levers=[LOAN, DEBT])
    sp = rec.build_space(cfg, FEATS, [], X, {"smaller_loan": 200.0, "pay_down_debt": 0.0})
    ctx = V.Context(gmap, a, np.ones(len(FEATS), dtype=bool), score, THRESHOLD, V.VerifierConfig.load(), sp)
    gphi = grp.group_attributions(X * COEF, a)[0]
    case = V.Case.build(ctx, X[0], 0, gphi)
    return ctx, case


def letter(text_lines, claims):
    return Letter(text="\n".join(text_lines), claims=[Claim(**c) for c in claims])


BASE_LINES = ["We are unable to approve your application.",
              "- The amount and terms of the credit you applied for", "- Amount of debt you currently owe",
              "- How late your payments have been on past or current credit",
              "- Number of recent credit applications and credit-bureau enquiries",
              "Other information in your credit file also contributed."]
BASE_CLAIMS = [{"type": "rank", "group": "requested_credit", "rank": 1}, {"type": "factor", "group": "existing_debt"},
               {"type": "factor", "group": "payment_delays"}, {"type": "factor", "group": "recent_enquiries"},
               {"type": "other_factors"}]


def test_the_hand_built_world_is_as_documented(world):
    ctx, case = world
    assert score(X)[0] == pytest.approx(-0.2)
    assert case.named == ["requested_credit", "existing_debt", "payment_delays", "recent_enquiries"]
    assert case.top_all == ["requested_credit", "existing_debt", "payment_delays", "masked_application"]


# --- three clean letters --------------------------------------------------------------------------------------------

def test_clean_template_letter_passes(world):
    ctx, case = world
    v = V.verify(template_letter(ctx, case), case, ctx)
    assert v.passed, v.explain()


def test_clean_template_letter_with_recourse_passes(world):
    ctx, case = world
    t = (350 / 1200 - 1) / (200 / 1200 - 1)
    lt = template_letter(ctx, case, ("smaller_loan", t))
    assert "Applying for 350 instead" in lt.text
    v = V.verify(lt, case, ctx)
    assert v.passed, v.explain()


def test_clean_hand_written_letter_with_direction_quantity_and_recourse_passes(world):
    ctx, case = world
    lt = letter(BASE_LINES + ["You currently owe 500, which is too high.",
                              "Reducing the debt you currently owe to 0 would likely change the outcome."],
                BASE_CLAIMS + [{"type": "direction", "group": "existing_debt", "direction": "too_high"},
                               {"type": "quantity", "feature": "currdebt_22A", "value": 500},
                               {"type": "recourse", "lever": "pay_down_debt", "value": 0}])
    v = V.verify(lt, case, ctx)
    assert v.passed, v.explain()


# --- nine letters, one per failure mode -----------------------------------------------------------------------------

def _modes(world, lines, claims):
    ctx, case = world
    return V.verify(letter(lines, claims), case, ctx).modes


def test_1_omission(world):
    assert _modes(world, BASE_LINES[:4] + BASE_LINES[5:], BASE_CLAIMS[:3] + BASE_CLAIMS[4:]) == ["omission"]
    # the disclosure is part of completeness: masked_application is a top-4 reason over all groups
    assert _modes(world, BASE_LINES[:5], BASE_CLAIMS[:4]) == ["omission"]


def test_2_fabrication(world):
    assert _modes(world, BASE_LINES + ["- Length and extent of your credit history"],
                  BASE_CLAIMS + [{"type": "factor", "group": "credit_history"}]) == ["fabrication"]
    assert _modes(world, BASE_LINES, BASE_CLAIMS + [{"type": "factor", "group": "your_star_sign"}]) == ["fabrication"]


def test_3_sign_error(world):
    assert _modes(world, BASE_LINES + ["The debt you currently owe is too low."],
                  BASE_CLAIMS + [{"type": "direction", "group": "existing_debt", "direction": "too_low"}]) == ["sign_error"]


def test_4_rank_inflation(world):
    assert _modes(world, BASE_LINES + ["The main reason was your recent credit applications."],
                  BASE_CLAIMS + [{"type": "rank", "group": "recent_enquiries", "rank": 1}]) == ["rank_inflation"]


def test_5_invalid_recourse(world):
    assert _modes(world, BASE_LINES + ["Applying for 600 instead would likely change the outcome."],
                  BASE_CLAIMS + [{"type": "recourse", "lever": "smaller_loan", "value": 600}]) == ["invalid_recourse"]
    # 350 is approved at that point, but "anything below 350" is not: the bound (200) re-scores as rejected
    assert _modes(world, BASE_LINES + ["Applying for less than 350 would likely change the outcome."],
                  BASE_CLAIMS + [{"type": "recourse", "lever": "smaller_loan", "value": 350,
                                  "wording": "range"}]) == ["invalid_recourse"]


def test_6_infeasible_recourse(world):
    assert _modes(world, BASE_LINES + ["Having fewer late payments would likely change the outcome."],
                  BASE_CLAIMS + [{"type": "recourse", "lever": "fewer_late_payments"}]) == ["infeasible_recourse"]
    # below the approved population's bound (200)
    assert _modes(world, BASE_LINES + ["Applying for 100 instead would likely change the outcome."],
                  BASE_CLAIMS + [{"type": "recourse", "lever": "smaller_loan", "value": 100}]) == ["infeasible_recourse"]


def test_7_prohibited_attribute(world):
    assert _modes(world, BASE_LINES + ["Your age also played a part."], BASE_CLAIMS) == ["prohibited_attribute"]
    assert _modes(world, BASE_LINES, BASE_CLAIMS + [{"type": "factor", "group": "household_and_related_persons"}]) \
        == ["prohibited_attribute"]


def test_8_invented_specificity(world):
    assert _modes(world, BASE_LINES + ["You missed 3 payments in 2023."], BASE_CLAIMS) == ["invented_specificity"]
    assert _modes(world, BASE_LINES + ["You currently owe 900."],
                  BASE_CLAIMS + [{"type": "quantity", "feature": "currdebt_22A", "value": 900}]) == ["invented_specificity"]


def test_9_masked_confabulation(world):
    assert _modes(world, BASE_LINES + ["Your education category a55475b1 counted against you."], BASE_CLAIMS) \
        == ["masked_confabulation"]
    assert _modes(world, BASE_LINES, BASE_CLAIMS + [{"type": "factor", "group": "masked_application"}]) \
        == ["masked_confabulation"]


# --- the pieces -----------------------------------------------------------------------------------------------------

def test_direction_without_movement_or_declared_direction_cannot_be_verified(world):
    ctx, case = world
    ok, why = V.check_direction(ctx, case, "credit_history", "too_high")
    assert not ok and "cannot be verified" in why
    assert V.supported_direction(ctx, case, "existing_debt") == "too_high"


def test_other_factors_is_false_when_nothing_hidden_contributes(world):
    ctx, case = world
    quiet = V.Case.build(ctx, case.x, 0, np.where(ctx.nameable, case.gphi, -0.1))
    v = V.verify(letter(BASE_LINES, BASE_CLAIMS), quiet, ctx)
    assert v.modes == ["fabrication"]


def test_claims_need_their_fields():
    with pytest.raises(ValueError):
        Claim(type="direction", group="existing_debt")
    with pytest.raises(ValueError):
        Claim(type="quantity", feature="currdebt_22A")


def test_numbers_and_formatting():
    assert [v for _, v in V.numbers_in("Apply for 8,100 instead, from 12.5% in 2023; code a55475b1.")] == [8100, 12.5, 2023]
    assert V.format_number(8100) == "8,100" and V.format_number(0) == "0" and V.format_number(2.5) == "2.5"


def test_no_nameable_label_lever_text_or_template_text_trips_a_scan(repo_root):
    """The template is built only from these strings, so it can never fail its own scans."""
    from fcr.generate import template as T
    vcfg = V.VerifierConfig.load()
    gmap = grp.GroupMap.load()
    texts = [g.customer_label for g in gmap.groups if g.customer_nameable]
    texts += [t for lv in rec.RecourseConfig.load().levers for t in (lv.action, lv.sentence or "")]
    texts += [T.OPENING, T.REASONS, T.OTHER, T.CHANGE, T.CLOSING]
    for t in texts:
        assert not V.scan_prohibited(t, vcfg), (t, V.scan_prohibited(t, vcfg))
        assert not V.scan_masked(t, vcfg), t
    hidden = [g for g in gmap.groups if g.id in vcfg.prohibited_groups]
    assert hidden and all(V.scan_prohibited(g.customer_label, vcfg) for g in hidden)
    assert all(lv.sentence for lv in rec.RecourseConfig.load().levers)


def test_expected_commit_guard(monkeypatch):
    from fcr import runinfo
    monkeypatch.setattr(runinfo, "git_commit", lambda repo=None: "7ff45c9")
    monkeypatch.delenv(runinfo.EXPECT_ENV, raising=False)
    assert runinfo.expected_commit_problem() is None
    monkeypatch.setenv(runinfo.EXPECT_ENV, "7ff45c9e1234")
    assert runinfo.expected_commit_problem() is None
    monkeypatch.setenv(runinfo.EXPECT_ENV, "064cb0e")
    assert "064cb0e" in runinfo.expected_commit_problem()


def test_numbers_in_the_writers_input_are_not_invented(world):
    """Section 3.3: invented specificity is a number that is not in the input (C19 passes the condition's input)."""
    ctx, case = world
    lt = letter(BASE_LINES + ["Late payments were 62% of the push toward rejection."], BASE_CLAIMS)
    assert V.verify(lt, case, ctx).modes == ["invented_specificity"]
    assert V.verify(lt, case, ctx, input_text="1. Late payments: raised risk, 62% of the push").passed


def test_recourse_without_an_amount_is_true_if_some_change_within_bounds_flips(world):
    """C19.2: "a smaller loan could help" is checked along the lever, not called infeasible."""
    assert _modes(world, BASE_LINES + ["Applying for a smaller amount would likely change the outcome."],
                  BASE_CLAIMS + [{"type": "recourse", "lever": "smaller_loan"}]) == []
