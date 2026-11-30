"""C12: weekly Gini, PSI, fairness slices, and finding saved artifacts."""

import numpy as np
import polars as pl
import pytest

from fcr.eval import monitoring as mon
from fcr.eval.figures import plot_psi, plot_weekly_gini


def test_weekly_gini_skips_weeks_without_both_outcomes_and_trends_are_separate():
    rng = np.random.default_rng(0)
    weeks = np.repeat(np.arange(10), 400)
    y = (rng.random(len(weeks)) < 0.1).astype(int)
    y[weeks == 3] = 0
    signal = 0.2 + 0.08 * weeks                    # discrimination improves by week
    risk = y * signal + rng.normal(0, 0.2, len(weeks))
    w = mon.weekly_gini(weeks, y, risk)
    assert 3 not in w["week"].to_list() and w.height == 9
    t = mon.gini_trend(w)
    assert t["slope_per_week"] > 0 and t["residual_sd"] > 0 and t["weeks"] == 9


def test_psi_is_zero_for_the_same_population_and_large_for_a_shift():
    rng = np.random.default_rng(1)
    a = pl.Series(rng.normal(size=20000))
    assert mon.psi(a, pl.Series(rng.normal(size=20000))) < 0.01
    assert mon.psi(a, pl.Series(rng.normal(1.0, 1.0, 20000))) > 0.25
    with_gaps = pl.Series(np.where(rng.random(20000) < 0.3, np.nan, rng.normal(size=20000))).fill_nan(None)
    assert mon.psi(a, with_gaps) > 0.25, "a jump in missingness is a shift"
    assert mon.psi_band(0.05) == "stable" and mon.psi_band(0.2) == "moderate shift" and mon.psi_band(0.3) == "major shift"


def test_categorical_psi_counts_unseen_levels():
    e = pl.Series(["a"] * 500 + ["b"] * 500)
    assert mon.psi(e, pl.Series(["a"] * 500 + ["b"] * 500), "category") < 1e-9
    assert mon.psi(e, pl.Series(["a"] * 500 + ["new"] * 500), "category") > 1.0


def test_age_bands():
    df = pl.DataFrame({"age": [21.0, 25.0, 44.9, 64.99, 65.0, None]})
    bands = df.with_columns(mon.age_band(pl.col("age")).alias("band"))["band"].to_list()
    assert bands == ["under 25", "25-34", "35-44", "55-64", "65 and over", "unknown"]


def test_slice_table_judges_only_large_groups_against_the_best_judged_one():
    rows = ([("A", True)] * 900 + [("A", False)] * 100 +        # 90% approved
            [("B", True)] * 600 + [("B", False)] * 400 +        # 60%: AIR 0.67
            [("C", True)] * 10)                                  # 100% but too small to judge
    df = pl.DataFrame({"g": [r[0] for r in rows], "approved": [r[1] for r in rows],
                       "target": [0] * len(rows), "pd": [0.02] * len(rows)})
    t = {r["group"]: r for r in mon.slice_table(df, "g").iter_rows(named=True)}
    assert t["A"]["adverse_impact_ratio"] == pytest.approx(1.0)
    assert t["B"]["adverse_impact_ratio"] == pytest.approx(600 / 1000 / 0.9)
    assert t["B"]["below_four_fifths"] and not t["A"]["below_four_fifths"]
    assert not t["C"]["judged"] and not t["C"]["below_four_fifths"]


def test_figures_are_written(tmp_path):
    w = pl.DataFrame({"week": [64, 65, 66], "gini": [0.7, 0.68, 0.72]})
    assert plot_weekly_gini({"S0": w, "G2": w}, tmp_path / "g.png", "t").stat().st_size > 5000
    p = pl.DataFrame({"name": ["score", "f1", "f2"], "psi": [0.03, 0.4, 0.12]})
    assert plot_psi(p, tmp_path / "p.png", "t").stat().st_size > 5000


def test_artifacts_are_found_next_to_the_model_then_in_inputs(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import fcr.models.suite as suite
    inputs = tmp_path / "input"
    mounted = inputs / "datasets" / "me" / "fcr-models-dataset" / "models"
    mounted.mkdir(parents=True)
    (mounted / "g2_calibration.json").write_text("{}")
    near = tmp_path / "near"
    near.mkdir()
    monkeypatch.setattr(suite, "KAGGLE_INPUT_ROOT", inputs)
    run = SimpleNamespace(work=tmp_path / "work")
    assert suite.find_artifact("g2_calibration.json", run) == mounted / "g2_calibration.json"
    (near / "g2_calibration.json").write_text("{}")
    assert suite.find_artifact("g2_calibration.json", run, near=near) == near / "g2_calibration.json"
    assert suite.find_artifact("missing.json", run) is None
