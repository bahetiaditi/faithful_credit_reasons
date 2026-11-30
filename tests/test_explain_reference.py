"""C14: reference populations, attribution aggregates, and encoding through the project's own frame builder."""

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from fcr.config import load_config
from fcr.explain import summary as ssum
from fcr.explain.reference import draw_references
from fcr.explain.treeshap import Ensemble, interventional_shap
from fcr.models import gbm


def _train(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    return pl.DataFrame({"case_id": np.arange(n) + 10, "x": rng.normal(size=n)}), rng.normal(size=n)


def test_references_are_sized_seeded_and_r_approved_sits_just_below_the_threshold():
    cfg = load_config().explain
    train, raw = _train()
    thr = float(np.quantile(raw, 0.85))
    refs = draw_references(train, raw, thr, cfg, seed=42)
    again = draw_references(train, raw, thr, cfg, seed=42)
    assert {r.rows.height for r in refs.values()} == {cfg.shap_background_rows}
    assert refs["all"].fingerprint == again["all"].fingerprint
    assert refs["approved_near_threshold"].fingerprint == again["approved_near_threshold"].fingerprint
    appr = refs["approved_near_threshold"]
    assert (appr.raw < thr).all()
    approved = raw[raw < thr]
    assert appr.raw.min() >= np.quantile(approved, 1 - cfg.reference_band_share) - 1e-12
    assert appr.pool_cases == pytest.approx(cfg.reference_band_share * approved.size, abs=2)
    assert refs["all"].fingerprint != draw_references(train, raw, thr, cfg, seed=7)["all"].fingerprint


def test_small_pools_give_everything_and_no_approvals_raise():
    cfg = load_config().explain
    train, raw = _train(300)
    refs = draw_references(train, raw, float(np.quantile(raw, 0.85)), cfg, seed=1)
    assert refs["all"].rows.height == 300
    with pytest.raises(ValueError):
        draw_references(train, raw, float(raw.min()) - 1, cfg, seed=1)
    with pytest.raises(ValueError):
        draw_references(train, raw[:10], 0.0, cfg, seed=1)


def test_aggregates():
    phi = np.array([[0.5, 0.2, -0.1, 0.0], [0.1, 0.4, 0.3, -0.2], [-0.1, -0.2, 0.0, 0.0]])
    masked = np.array([False, True, False, False])
    top = ssum.top_positive(phi, 2)
    assert top.tolist() == [[0, 1], [1, 2], [-1, -1]]
    ft = ssum.feature_table(phi, ["a", "b", "c", "d"], masked, 2)
    row_b = ft.filter(pl.col("feature") == "b").row(0, named=True)
    assert row_b["first_share"] == pytest.approx(1 / 3) and row_b["top2_share"] == pytest.approx(2 / 3)
    conc = ssum.concentration(phi, masked, 2)
    assert conc["rows_with_positive_attribution"] == 2
    assert conc["mean_top2_share_of_positive"] == pytest.approx((1.0 + 0.7 / 0.8) / 2)
    assert conc["mean_masked_share_of_positive"] == pytest.approx((0.2 / 0.7 + 0.4 / 0.8) / 2)
    cmp = ssum.compare(phi, phi[:, [1, 0, 2, 3]], 2)
    assert cmp["first_feature_agreement"] == pytest.approx(1 / 3)       # only the all-negative row agrees (-1 == -1)
    assert cmp["mean_top2_jaccard"] == pytest.approx((1 + 1 / 3 + 1) / 3)


def test_encoding_through_lgb_frame_routes_like_lightgbm():
    """The polars -> lgb_frame -> matrix path the smoke script uses, with unseen levels and nulls."""
    rng = np.random.default_rng(3)
    n = 3000
    levels = {"cat": ["a", "b", "c"]}
    df = pl.DataFrame({"num": rng.normal(size=n), "cat": rng.choice(["a", "b", "c", "__other__"], n),
                       "target": rng.integers(0, 2, n)})
    df = df.with_columns(pl.when(pl.col("num") > 1.5).then(None).otherwise(pl.col("cat")).alias("cat"),
                         (pl.col("target") | (pl.col("num") > 0.8).cast(pl.Int64)).alias("target"))
    feats, cats = ["num", "cat"], {"cat"}
    booster = lgb.train({"objective": "binary", "verbosity": -1, "num_leaves": 7, "max_cat_to_onehot": 2,
                         "min_data_per_group": 10, "seed": 0}, gbm.dataset(df, feats, cats, levels), 20)
    ens = Ensemble.from_booster(booster)
    unseen = pl.DataFrame({"num": [0.1, None], "cat": ["zzz", None], "target": [0, 0]})
    test = pl.concat([df.head(500), unseen])
    M = ens.encode(test, cats, levels)
    frame = gbm.lgb_frame(test, feats, cats, levels)
    assert (ens.leaves(M) == booster.predict(frame, pred_leaf=True)).all()
    phi, base = interventional_shap(ens, M, ens.encode(df.tail(300), cats, levels))
    np.testing.assert_allclose(phi.sum(axis=1) + base, booster.predict(frame, raw_score=True), atol=1e-10)
