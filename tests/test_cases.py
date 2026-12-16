import json

import numpy as np

from fcr.config import repo_root
from fcr.eval import cases as CS
from fcr.eval import report_figures as F

MODES = ["omission", "fabrication", "sign_error", "rank_inflation", "invalid_recourse", "infeasible_recourse",
         "prohibited_attribute", "invented_specificity", "masked_confabulation"]


def test_redact_keeps_only_verified_amounts():
    keep = CS.amounts("Applying for 11,000 instead would likely change the outcome.")
    assert keep == {"11000"}
    out = CS.redact("You owe 1,576 days and 3.5% more; apply for 11,000 or 12 times less.", keep)
    assert out == "You owe [n] days and [n] more; apply for 11,000 or [n] times less."
    assert CS.redact("E0 and E2 stay", set()) == "E0 and E2 stay"


def _sheet_row(sid, letter, passed, recourse="none"):
    row = {"sheet_id": sid, "letter": letter, "true_reasons_ranked": "1. A | 2. B",
           "must_disclose_other_information": "no", "directions_the_model_supports": "none",
           "recourse_that_verifies": recourse, "applicant_values": "x: 1,234",
           "pass (y/n)": "y" if passed else "n", "clarity (1-5)": "4", "notes": ""}
    for m in MODES:
        row[f"{m} (y/n)"] = "n" if passed else ("y" if m == "fabrication" else "n")
    return row


def _record(cid, cond, passed, acc, comp, gpass, modes=()):
    return {"case_id": cid, "applicant": cid, "condition": cond, "letter": "text",
            "final": {"passed": passed, "modes": list(modes), "claims": [], "letter": []},
            "grade": {"graded": True, "accuracy": acc, "completeness": comp, "passed": gpass,
                      "modes": [], "problems": []}}


def test_picks_follow_their_rules():
    sheet = [_sheet_row("L1", "We cannot approve. Apply for 9,000 instead.", True, "Applying for 9,000 instead."),
             _sheet_row("L2", "We cannot approve.", True),
             _sheet_row("L3", "You earn 1,234 a month.", False),
             _sheet_row("L4", "Your history is short.", False)]
    key = [{"sheet_id": "L1", "case_id": "7", "applicant": "7", "condition": "E3"},
           {"sheet_id": "L2", "case_id": "3", "applicant": "3", "condition": "E3"},
           {"sheet_id": "L3", "case_id": "7", "applicant": "7", "condition": "E0"},
           {"sheet_id": "L4", "case_id": "3", "applicant": "3", "condition": "E0"}]
    records = [_record(7, "E3", True, 4, 4, True), _record(3, "E3", True, 5, 5, True),
               _record(7, "E0", False, 3, 3, False, ["fabrication"]),
               _record(3, "E0", False, 3, 3, False, ["fabrication", "omission"])]
    letters = CS.join(sheet, key, records)
    c1 = CS.pick_clean_pass(letters)
    assert c1.applicant == 7          # offers a verified amount, so it wins over the higher-scored letter
    c2 = CS.pick_persuasive_e0(letters)
    assert c2.applicant == 3          # tie on grader score, more failure modes
    text = CS.render_letter_case("Case 2", "why", letters[2], "note")
    assert "1,234" not in text and "[n]" in text
    assert "fabrication" in text and "Blind annotator (Claude, not a person)" in text


def test_masked_pick_prefers_grader_miss():
    a = _record(5, "E0", False, 1, 1, False, ["masked_confabulation"])
    b = _record(9, "E0", False, 1, 1, False, ["masked_confabulation"])
    a["grade"]["modes"] = ["masked_confabulation"]
    b["final"]["claims"] = [{"index": 2, "type": "reason", "mode": "masked_confabulation",
                             "detail": "reads code 1a2b3c as employer 42"}]
    r = CS.pick_masked([a, b, _record(1, "E1", False, 1, 1, False, ["omission"])])
    assert r["applicant"] == 9
    text = CS.render_masked(r)
    assert "42" not in text and "did not." in text


def test_choose_g1_prefers_smaller_loan_and_worst_row():
    valid = {"smaller_loan": np.array([1, 0, 0, np.nan]), "pay_down_debt": np.array([0, np.nan, 1, 1])}
    share = {"smaller_loan": np.array([0, 0.2, 0.5, 0]), "pay_down_debt": np.array([0.9, 0, 0, 0])}
    assert CS.choose_g1(valid, {}, share) == ("smaller_loan", 2)
    assert CS.choose_g1({"pay_down_debt": valid["pay_down_debt"]}, {}, share) == ("pay_down_debt", 0)
    assert CS.choose_g1({"smaller_loan": np.array([1.0, np.nan])}, {}, share) is None


def test_report_figures_render_from_committed_results(tmp_path):
    c25 = json.loads((repo_root() / "results/c25/c25_summary.json").read_text())
    c23 = json.loads((repo_root() / "results/c23_1/c23_1_summary.json").read_text())
    assert F.faithfulness(c25["metrics"], c25.get("adjudication"), tmp_path / "a.png").stat().st_size > 10_000
    assert F.failure_modes(c25["metrics"], tmp_path / "b.png").is_file()
    assert F.claim3(c23["effects"], c23["m3"], tmp_path / "c.png").is_file()
    case = CS.RecourseCase("smaller_loan", -0.2, [-0.4, -0.5], np.linspace(0, -0.8, 5), np.array([.3, -.1, .2, .3, .4]),
                           np.linspace(0, -0.8, 5), np.array([.3, -.1, -.2, -.3, -.4]), True, True, 4, 20)
    assert F.g1_case(case, tmp_path / "d.png").is_file()
    text = CS.render_g1(case, "d.png")
    assert "reduce the amount you apply for by 20% or more" in text and "40%, 50%" in text


def test_number_words_and_age_verb():
    assert CS.redact("four rejected applications and two loans", set()) == "[n] rejected applications and [n] loans"
    assert CS.age_only_as_verb("allow recent rejections to age off your record")
    assert not CS.age_only_as_verb("your age and rejections that age off")
    assert not CS.age_only_as_verb("no protected words here")


def test_render_g1_when_g2_also_reverses():
    case = CS.RecourseCase("smaller_loan", -0.47, [-0.74, -0.83], np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3),
                           True, False, 2, 103)
    text = CS.render_g1(case, "x.png")
    assert "G2 reverses too" in text and "by construction" not in text and "(103), 2 have" in text
