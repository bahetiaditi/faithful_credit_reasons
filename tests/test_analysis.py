"""C25: intervals, paired tests, failure categories and the pre-registered decision rules."""

import numpy as np
import pytest

from fcr.eval import analysis as A


def test_bootstrap_brackets_the_estimate_and_is_seeded():
    v = np.array([1] * 30 + [0] * 70)
    est, lo, hi = A.bootstrap(v)
    assert est == pytest.approx(0.3) and lo < 0.3 < hi and 0.18 < lo and hi < 0.42
    assert A.bootstrap(v) == (est, lo, hi)
    assert A.bootstrap(np.ones(50))[1:] == (1.0, 1.0)


def test_paired_difference_and_mcnemar():
    a = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1] * 10, bool)
    b = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 1] * 10, bool)
    d, lo, hi = A.paired_difference(a, b)
    assert d == pytest.approx(0.5) and lo < 0.5 < hi and lo > 0.3
    m = A.mcnemar(a, b)
    assert (m["a_only"], m["b_only"]) == (50, 0) and m["p"] < 1e-10
    assert A.mcnemar(np.array([1, 0], bool), np.array([0, 1], bool))["p"] == pytest.approx(1.0)
    assert A.mcnemar(np.array([1, 1, 0], bool), np.array([0, 1, 0], bool))["p"] == pytest.approx(1.0)


def test_failure_details_are_categorised():
    r = A.RECOURSE_REASONS
    assert A.categorise("'unknown' is not a recourse lever (only changeable groups have one)", r).startswith("not a lever")
    assert A.categorise("clear_arrears does not apply to this applicant", r) == "lever does not apply"
    assert A.categorise("re-scored at the stated value: raw -2.229 is not below the threshold -2.947", r) == \
        "stated amount does not flip"
    assert A.categorise("no amount stated, and no change within the approved bounds re-scores below the threshold",
                        r) == "no amount, nothing in bounds flips"
    d = A.DIRECTION_REASONS
    assert A.categorise("the score does not move and the group has no declared direction, so the claim cannot be "
                        "verified", d).startswith("unverifiable")
    assert A.categorise("re-scoring with the group moved that way raises the score", d) == "contradicted by the model"


def test_reason_precision_and_recall():
    f = A.LetterFacts(False, ["fabrication", "omission"], ["a", "b", "c", "d"], ["d"], 1, 4, True, True, 0, 0, [], [])
    assert A.reason_scores(f) == (0.75, 0.75)
    g = A.LetterFacts(True, [], [], [], 0, 4, False, False, 0, 0, [], [])
    assert A.reason_scores(g) == (None, 1.0)


def test_decision_rules_follow_section_7_3():
    assert A.decide_claim1((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)) == "supported"
    assert A.decide_claim1((0.92, 0.9, 0.95), (1.0, 1.0, 1.0)) == "falsified"
    assert A.decide_claim1((0.70, 0.6, 0.92), (0.95, 0.9, 0.98)) == "inconclusive"     # intervals overlap
    assert A.decide_claim1((0.70, 0.6, 0.85), (0.95, 0.9, 0.98)) == "supported"
    assert A.decide_claim1b(0.30, 0.5) == "supported"
    assert A.decide_claim1b(0.30, 0.85) == "falsified"
    assert A.decide_claim1b(0.10, 0.5) == "inconclusive"
    assert A.decide_claim2(1.0, 1.0, 0, 0) == "supported"
    assert A.decide_claim2(1.0, 1.0, 1, 0) == "inconclusive"
    assert A.decide_claim2(0.85, 1.0, 0, 0) == "falsified"
