"""C16: recourse levers act only on mutable groups, move ratios consistently, and the search is minimal and confirmed."""

import csv

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from fcr.config import load_config
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.explain.treeshap import Ensemble
from fcr.models import gbm

RATIOS = [{"name": "annuity_to_income__ratio", "numerator": "annuity_780A", "denominator": "mainoccupationinc_384A__applicant"},
          {"name": "credit_to_income__ratio", "numerator": "credamount_770A", "denominator": "mainoccupationinc_384A__applicant"},
          {"name": "debt_to_income__ratio", "numerator": "totaldebt_9A", "denominator": "mainoccupationinc_384A__applicant"},
          {"name": "annuity_to_credit__ratio", "numerator": "annuity_780A", "denominator": "credamount_770A"}]


def test_levers_only_touch_mutable_groups_of_real_features(repo_root):
    """The C16 exit check: immutable features are never changed. Every lever feature is a model feature and
    belongs to a mutable or partly mutable reason group."""
    with (repo_root / "results/c07/feature_registry.csv").open() as fh:
        reg = {r["feature"]: r for r in csv.DictReader(fh)}
    kept = [f for f, r in reg.items() if r["status"] == "kept"]
    gmap = grp.GroupMap.load()
    a = grp.assign(gmap, kept, reg)
    fgroup = dict(zip(a.features, a.feature_group))
    cfg = rec.RecourseConfig.load()
    assert len(cfg.levers) == 5
    for lv in cfg.levers:
        for c in lv.columns:
            assert c in fgroup, f"{lv.id}: {c} is not a model feature"
            assert gmap.group(fgroup[c]).mutability != "immutable", f"{lv.id}: {c} is in {fgroup[c]}"
    ratios = [r.model_dump() for r in load_config().features.ratios]
    raw_inputs = {r["numerator"] for r in ratios} | {r["denominator"] for r in ratios}
    for lv in cfg.levers:
        assert set(lv.scales_raw) <= raw_inputs


def test_lever_validation():
    with pytest.raises(ValidationError):
        rec.Lever(id="x", action="a", kind="set", features=["f"], set={"f": 0})
    with pytest.raises(ValidationError):
        rec.Lever(id="x", action="a", kind="scale_down", anchor="g", features=["f"])


def _space(levers, X, targets, features):
    cfg = rec.RecourseConfig(bounds={"low": 0.05, "high": 0.95}, grid_points=11, bisection_steps=10,
                             pair_grid_points=6, max_levers=2, levers=levers)
    return cfg, rec.build_space(cfg, features, RATIOS, X, targets)


FEATS = ["credamount_770A", "annuity_780A", "mainoccupationinc_384A__applicant", "currdebt_22A", "days30_165L",
         "annuity_to_income__ratio", "credit_to_income__ratio", "debt_to_income__ratio", "annuity_to_credit__ratio", "other"]
LOAN = rec.Lever(id="smaller_loan", action="a", kind="scale_down", anchor="credamount_770A",
                 features=["credamount_770A", "annuity_780A"], scales_raw=["credamount_770A", "annuity_780A"])
DEBT = rec.Lever(id="pay_down_debt", action="a", kind="scale_down", anchor="currdebt_22A", features=["currdebt_22A"],
                 scales_raw=["totaldebt_9A"])
INCOME = rec.Lever(id="document_more_income", action="a", kind="scale_up", anchor="mainoccupationinc_384A__applicant",
                   features=["mainoccupationinc_384A__applicant"], scales_raw=["mainoccupationinc_384A__applicant"])
PAUSE = rec.Lever(id="pause_applications", action="a", kind="set", set={"days30_165L": 0})


def _X():
    # credit 1000, annuity 100, income 500, debt 400 (totaldebt 400), 3 enquiries
    row = [1000, 100, 500, 400, 3, 100 / 500, 1000 / 500, 400 / 500, 100 / 1000, 7.0]
    return np.array([row, [200, 20, 500, 0, np.nan, 0.04, 0.4, 0.0, 0.1, 7.0]], dtype=float)


def test_apply_moves_levers_and_ratios_consistently():
    X = _X()
    cfg, sp = _space([LOAN, DEBT, INCOME, PAUSE], X, {"smaller_loan": 500, "pay_down_debt": 100,
                                                       "document_more_income": 1000}, FEATS)
    assert sp.applicable["smaller_loan"].tolist() == [True, False]        # already below the target
    assert sp.applicable["pay_down_debt"].tolist() == [True, False]       # no debt to pay
    assert sp.applicable["pause_applications"].tolist() == [True, False]  # missing stays missing
    out = rec.apply(sp, X, {"smaller_loan": np.array([1.0, 0.0])})
    assert out[0, 0] == 500 and out[0, 1] == 50
    assert out[0, 5] == pytest.approx(50 / 500) and out[0, 6] == pytest.approx(500 / 500)
    assert out[0, 8] == pytest.approx(0.1)                                # annuity/credit: both halved
    assert out[0, 7] == pytest.approx(0.8)                                # debt ratio untouched
    out = rec.apply(sp, X, {"pay_down_debt": np.array([1.0, 1.0]), "document_more_income": np.array([1.0, 0.0])})
    assert out[0, 3] == 100 and out[0, 2] == 1000
    assert out[0, 7] == pytest.approx(100 / 1000, rel=1e-6)               # debt down 4x, income up 2x
    assert out[0, 5] == pytest.approx(100 / 1000, rel=1e-6)
    out = rec.apply(sp, X, {"pause_applications": np.array([1.0, 1.0])})
    assert out[0, 4] == 0 and np.isnan(out[1, 4])
    assert (out[:, 9] == 7.0).all()


def test_search_is_minimal_confirmed_and_uses_pairs_when_needed():
    rng = np.random.default_rng(0)
    n = 60
    X = np.column_stack([rng.uniform(800, 3000, n), rng.uniform(80, 300, n), rng.uniform(300, 900, n),
                         rng.uniform(0, 2000, n), rng.integers(0, 5, n).astype(float),
                         np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n)])
    X[:, 5] = X[:, 1] / X[:, 2]
    X[:, 6] = X[:, 0] / X[:, 2]
    X[:, 7] = X[:, 3] / X[:, 2]
    X[:, 8] = X[:, 1] / X[:, 0]

    def score(M):   # a monotone toy model on the ratios and enquiries
        return 2.0 * M[:, 6] + 1.5 * M[:, 7] + 0.3 * np.nan_to_num(M[:, 4]) - 4.0

    thr = 0.0
    cfg, sp = _space([LOAN, DEBT, INCOME, PAUSE], X, {"smaller_loan": 600, "pay_down_debt": 0,
                                                       "document_more_income": 1000}, FEATS)
    res = rec.search(sp, X, score, thr, cfg)
    assert res.changed_outside == 0
    with_rec = [i for i, b in enumerate(res.best) if b]
    assert with_rec and res.confirmed[with_rec].all()
    for lv in cfg.levers:
        assert np.nanmin(np.where(sp.applicable[lv.id], res.monotone[lv.id], 1)) == 1   # a monotone model
        t = res.single_t[lv.id]
        for i in np.flatnonzero(np.isfinite(t)):
            if lv.kind == "set":
                continue
            assert score(rec.apply(sp, X[i:i + 1], {lv.id: np.array([t[i]])}, np.array([i])))[0] < thr
            before = max(t[i] - 2 ** -9, 0.0)
            assert score(rec.apply(sp, X[i:i + 1], {lv.id: np.array([before])}, np.array([i])))[0] >= thr
    rejected = score(X) >= thr
    assert all(not b for b, r in zip(res.best, rejected) if not r)              # approved rows get nothing
    assert any(b and len(b["levers"]) == 2 for b in res.best), "the toy data should need some pairs"
    for b in res.best:
        if b and len(b["levers"]) == 2:
            i = res.best.index(b)
            assert all(not np.isfinite(res.single_t[lv.id][i]) for lv in cfg.levers)


def test_matrix_scoring_equals_frame_scoring_with_categories():
    """smoke_c16 scores the encoded matrix directly; it must equal G2's own frame path."""
    rng = np.random.default_rng(2)
    n = 2000
    df = pl.DataFrame({"num": rng.normal(size=n).astype(np.float32), "cat": rng.choice(["a", "b", "c", "zz"], n),
                       "target": rng.integers(0, 2, n)})
    df = df.with_columns((pl.col("target") | (pl.col("num") > 0.7).cast(pl.Int64)).alias("target"))
    feats, cats, levels = ["num", "cat"], {"cat"}, {"cat": ["a", "b", "c"]}
    booster = lgb.train({"objective": "binary", "verbosity": -1, "num_leaves": 7, "max_cat_to_onehot": 2,
                         "min_data_per_group": 10, "seed": 0}, gbm.dataset(df, feats, cats, levels), 30)
    ens = Ensemble.from_booster(booster)
    M = ens.encode(df, cats, levels)
    frame = gbm.lgb_frame(df, feats, cats, levels)
    np.testing.assert_allclose(booster.predict(M, raw_score=True), booster.predict(frame, raw_score=True), atol=1e-12)


def test_lever_targets_use_approved_quantiles():
    cfg = rec.RecourseConfig.load()
    approved = pl.DataFrame({c: np.arange(1, 101, dtype=float) for lv in cfg.levers for c in lv.columns})
    t = rec.lever_targets(cfg, approved)
    assert t["smaller_loan"] == pytest.approx(5.95)        # 5th percentile of 1..100
    assert t["document_more_income"] == pytest.approx(95.05)
    assert t["clear_arrears"] == 0.0                       # fixed target
    assert "pause_applications" not in t
