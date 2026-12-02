"""C17: stability metrics, perturbation, the claim-3 rule, and range validity of recourse."""

import numpy as np
import pytest

from fcr.explain import recourse as rec
from fcr.explain import stability as stab


def test_jaccard_and_compare():
    a = np.array([[0, 1, 2, 3], [0, 1, -1, -1], [-1, -1, -1, -1]])
    b = np.array([[3, 2, 1, 0], [0, 2, -1, -1], [-1, -1, -1, -1]])
    assert stab.jaccard(a, b).tolist() == [1.0, pytest.approx(1 / 3), 1.0]
    c = stab.compare(a, b)
    assert c["first_agreement"] == pytest.approx(2 / 3) and c["identical"] == pytest.approx(2 / 3)
    s = stab.summarise(a, [a, b])
    assert s["n"] == 2 and s["jaccard_min"] == pytest.approx((1 + 1 / 3 + 1) / 3)


def test_perturb_moves_amounts_by_share_and_ratios_consistently():
    X = np.array([[100.0, 50.0, 2.0, 7.0], [200.0, 40.0, 5.0, np.nan]])   # num, den, ratio = num/den, other
    out = stab.perturb(X, [0, 1], [(2, 0, 1)], 0.01, np.random.default_rng(0))
    f0, f1 = out[:, 0] / X[:, 0], out[:, 1] / X[:, 1]
    assert np.all(np.isin(np.round(f0, 6), [0.99, 1.01])) and np.all(np.isin(np.round(f1, 6), [0.99, 1.01]))
    np.testing.assert_allclose(out[:, 2], X[:, 2] * f0 / f1, rtol=1e-6)
    assert out[0, 3] == 7.0 and np.isnan(out[1, 3])
    np.testing.assert_allclose(stab.perturb(X, [0], [(2, 0, None)], 0.01, np.random.default_rng(1))[:, 2] / X[:, 2],
                               stab.perturb(X, [0], [(2, 0, None)], 0.01, np.random.default_rng(1))[:, 0] / X[:, 0],
                               rtol=1e-6)


def test_claim3_rule():
    assert stab.verdict({"a": 0.12, "b": 0.0}) == "supported"
    assert stab.verdict({"a": -0.11}) == "supported"           # a change either way counts (Section 7.3)
    assert stab.verdict({"a": 0.04, "b": -0.049}) == "falsified"
    assert stab.verdict({"a": 0.07, "b": 0.0}) == "inconclusive"
    assert stab.verdict({"a": None, "b": 0.02}) == "falsified"


def test_range_validity_catches_a_non_monotone_path():
    lv = rec.Lever(id="smaller_loan", action="a", kind="scale_down", anchor="amt", features=["amt"], scales_raw=[])
    cfg = rec.RecourseConfig(bounds={"low": 0.05, "high": 0.95}, grid_points=11, bisection_steps=8,
                             pair_grid_points=6, max_levers=1, levers=[lv])
    X = np.array([[1000.0], [1000.0]])
    sp = rec.build_space(cfg, ["amt"], [], X, {"smaller_loan": 0.0})

    def score(M):    # approved below 700, all the way down: range-valid
        return np.where(M[:, 0] < 700, -1.0, 1.0)

    def score2(M):   # approved only between 500 and 700: going further turns the decision back
        a = M[:, 0]
        return np.where((a < 700) & (a > 500), -1.0, 1.0)

    res = rec.search(sp, X, score, 0.0, cfg)
    rv = rec.range_validity(sp, X, res, score, 0.0, 11)["smaller_loan"]
    assert rv.tolist() == [1.0, 1.0]
    res2 = rec.search(sp, X, score2, 0.0, cfg)
    assert np.isfinite(res2.single_t["smaller_loan"]).all()
    rv2 = rec.range_validity(sp, X, res2, score2, 0.0, 11)["smaller_loan"]
    assert rv2.tolist() == [0.0, 0.0]                           # going further turns the decision back
    assert res2.monotone["smaller_loan"].tolist() == [0.0, 0.0]
