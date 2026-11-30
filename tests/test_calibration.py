"""C11: calibration maps, the method choice, calibration metrics and the decision threshold."""

import numpy as np
import pytest

from fcr.eval.figures import plot_reliability
from fcr.models import calibration as cal

N = 40000


@pytest.fixture(scope="module")
def shifted():
    """A model whose log-odds are right in ranking but one unit too high (as after a base-rate fall)."""
    rng = np.random.default_rng(0)
    true_logit = rng.normal(-3.7, 1.0, N)
    y = (rng.random(N) < cal.sigmoid(true_logit)).astype(int)
    return true_logit + 1.0, y, true_logit


@pytest.mark.parametrize("method", ["none", "sigmoid", "isotonic"])
def test_maps_are_monotone_and_round_trip(shifted, method, tmp_path):
    raw, y, _ = shifted
    c = cal.fit(raw, y, method)
    grid = np.linspace(raw.min() - 1, raw.max() + 1, 500)
    p = c.predict(grid)
    assert np.all(np.diff(p) >= -1e-12) and p.min() >= 0 and p.max() <= 1
    th = cal.set_threshold(raw, c, 0.85)
    cal.save(tmp_path / "c.json", "G2", c, th)
    again, th2, meta = cal.load(tmp_path / "c.json")
    assert np.allclose(again.predict(grid), p) and th2 == th and meta["model"] == "G2"


def test_calibration_fixes_a_base_rate_shift(shifted):
    raw, y, _ = shifted
    before = cal.report(cal.sigmoid(raw), y)
    for method in ("sigmoid", "isotonic"):
        after = cal.report(cal.out_of_fold(raw, y, method, 5, 1), y)
        assert after["ece"] < before["ece"] / 3
        assert after["brier"] < before["brier"]
        assert abs(after["mean_pd"] - y.mean()) < 0.002


def test_choose_prefers_a_fitted_map_when_the_raw_model_is_off(shifted):
    raw, y, _ = shifted
    best, oof = cal.choose(raw, y, 5, 1)
    assert best in ("sigmoid", "isotonic")
    assert set(oof) == {"none", "sigmoid", "isotonic"}
    assert np.array_equal(oof["none"], cal.sigmoid(raw)), "no fitting, so the raw PD is its own out-of-fold PD"


def test_out_of_fold_is_never_better_than_in_sample(shifted):
    raw, y, _ = shifted
    in_sample = cal.ece(cal.fit(raw, y, "isotonic").predict(raw), y)
    assert cal.ece(cal.out_of_fold(raw, y, "isotonic", 5, 1), y) >= in_sample


def test_metrics_on_a_calibrated_model(shifted):
    _, y, true_logit = shifted
    m = cal.report(cal.sigmoid(true_logit), y)
    assert m["ece"] < 0.004
    assert m["slope"] == pytest.approx(1.0, abs=0.08) and m["intercept"] == pytest.approx(0.0, abs=0.3)
    r = cal.reliability(cal.sigmoid(true_logit), y, bins=20)
    assert r["cases"].sum() == N and r["cases"].max() - r["cases"].min() <= 1


def test_threshold_hits_the_approval_rate_exactly(shifted):
    raw, y, _ = shifted
    c = cal.fit(raw, y, "sigmoid")
    th = cal.set_threshold(raw, c, 0.85)
    assert th.achieved_approval == pytest.approx(0.85, abs=1 / N)
    assert int(th.rejects(raw).sum()) == round(0.15 * N)
    assert th.tau == pytest.approx(float(c.predict(np.array([th.raw_threshold]))[0]))
    # with a strictly increasing map, "raw >= s_tau" and "PD >= tau" are the same rule
    assert np.array_equal(th.rejects(raw), c.predict(raw) >= th.tau)


def test_threshold_with_ties_at_the_boundary_stays_exact():
    raw = np.array([0.0] * 50 + [1.0] * 50)
    th = cal.set_threshold(raw, cal.Calibrator("none"), 0.5)
    assert th.achieved_approval == 0.5 and int(th.rejects(raw).sum()) == 50


def test_reliability_figure_is_written(shifted, tmp_path):
    raw, y, _ = shifted
    panels = {"G2: sigmoid calibration": {
        "before (raw model)": cal.reliability(cal.sigmoid(raw), y),
        "after (out-of-fold)": cal.reliability(cal.out_of_fold(raw, y, "sigmoid", 5, 1), y)}}
    path = plot_reliability(panels, tmp_path / "r.png")
    assert path.stat().st_size > 10_000
