"""C9: LightGBM helpers (encoding, search, refit, save/load, leakage-probe selection)."""

import lightgbm as lgb
import numpy as np
import polars as pl
import pytest

from fcr.config import load_config
from fcr.eval.metrics import discrimination
from fcr.features.screen import OTHER_LEVEL
from fcr.models import gbm

N = 4000


@pytest.fixture(scope="module")
def gcfg(repo_root):
    return load_config(repo_root / "configs" / "config.yaml").model.gbm.model_copy(
        update={"max_rounds": 300, "early_stopping_rounds": 20, "n_jobs": 2})


@pytest.fixture(scope="module")
def frames():
    def make(n, seed):
        r = np.random.default_rng(seed)
        dpd = r.exponential(10, n) * (r.random(n) < 0.4)
        status = r.choice(["A", "B", OTHER_LEVEL], n, p=[0.6, 0.3, 0.1])
        logit = -3 + 0.05 * dpd + np.where(status == "B", 0.7, 0.0)
        y = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
        return pl.DataFrame({"case_id": np.arange(n), "WEEK_NUM": r.integers(0, 64, n), "target": y,
                             "dpd_1P": dpd, "status_2L": status, "noise_3L": r.normal(size=n)})
    return make(N, 1), make(N // 2, 2)


FEATS = ["dpd_1P", "status_2L", "noise_3L"]
CATS = {"status_2L"}
LEVELS = {"status_2L": ["A", "B"]}


def test_categories_keep_the_same_code_in_every_frame(frames):
    a = gbm.lgb_frame(frames[0], FEATS, CATS, LEVELS)["status_2L"]
    b = gbm.lgb_frame(frames[1].head(5), FEATS, CATS, LEVELS)["status_2L"]
    assert list(a.cat.categories) == ["A", "B", OTHER_LEVEL] == list(b.cat.categories)
    assert gbm.lgb_frame(frames[0], FEATS, CATS, LEVELS)["dpd_1P"].dtype == np.float32


def test_search_fit_and_predict(frames, gcfg):
    train, valid = frames
    dtr = gbm.dataset(train, FEATS, CATS, LEVELS)
    dva = gbm.dataset(valid, FEATS, CATS, LEVELS, reference=dtr)
    s = gbm.tune(dtr, dva, gcfg, n_trials=3, seed=1)
    assert len(s.trials) == 3 and 0.5 < s.best_auc <= 1 and s.best_iteration > 0
    assert set(s.best_params) == {"num_leaves", "min_data_in_leaf", "feature_fraction", "bagging_fraction",
                                  "lambda_l2", "lambda_l1", "cat_smooth"}
    b = gbm.fit(dtr, dva, s.best_params, gcfg, seed=1)
    auc = discrimination(valid["target"].to_numpy(), gbm.predict(b, valid, FEATS, CATS, LEVELS))["roc_auc"]
    assert auc > 0.6
    imp = gbm.importance(b)
    assert imp["gain_share"].sum() == pytest.approx(1.0) and imp["feature"][0] == "dpd_1P"


def test_the_search_is_reproducible(frames, gcfg):
    train, valid = frames
    dtr = gbm.dataset(train, FEATS, CATS, LEVELS)
    dva = gbm.dataset(valid, FEATS, CATS, LEVELS, reference=dtr)
    a = gbm.tune(dtr, dva, gcfg, n_trials=2, seed=7)
    b = gbm.tune(dtr, dva, gcfg, n_trials=2, seed=7)
    assert a.best_params == b.best_params and a.best_auc == b.best_auc


def test_saved_model_reloads_and_predicts_identically(frames, gcfg, tmp_path):
    train, valid = frames
    dtr = gbm.dataset(train, FEATS, CATS, LEVELS)
    dva = gbm.dataset(valid, FEATS, CATS, LEVELS, reference=dtr)
    b = gbm.fit(dtr, dva, {"num_leaves": 15, "min_data_in_leaf": 50}, gcfg, seed=1)
    path = gbm.save(b, tmp_path, "g1", {"features": FEATS})
    again = lgb.Booster(model_file=str(path))
    x = gbm.lgb_frame(valid, FEATS, CATS, LEVELS)
    assert np.allclose(again.predict(x), gbm.predict(b, valid, FEATS, CATS, LEVELS))
    assert (tmp_path / "g1.json").is_file()


def test_leaf_size_scales_with_rows():
    p = gbm.scale_to_rows({"min_data_in_leaf": 100, "num_leaves": 31}, 300_000, 1_200_000)
    assert p == {"min_data_in_leaf": 400, "num_leaves": 31}
    assert gbm.scale_to_rows({"min_data_in_leaf": 100}, 500, 500) == {"min_data_in_leaf": 100}


def test_probe_selects_by_family_and_source_name():
    reg = {"a": {"family": "static_0", "source": "lastrejectdate_50D"},
           "b": {"family": "static_0", "source": "maxdpdlast24m_143P"},
           "c": {"family": "static_0", "source": "credamount_770A"},
           "d": {"family": "applprev_1", "source": "lastupdate_1112D"}}
    assert gbm.probe_features(list(reg), reg, "static_0", "(?i)last") == ["a", "b"]


def test_lgb_frame_reads_values_outside_the_training_levels_as_missing():
    import warnings

    import pandas as pd
    import polars as pl

    from fcr.models.gbm import OTHER_LEVEL, lgb_frame
    df = pl.DataFrame({"c": ["a", "zzz", None, OTHER_LEVEL, "b"], "x": [1.0, 2.0, None, 4.0, 5.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame = lgb_frame(df, ["c", "x"], {"c"}, {"c": ["a", "b"]})
    assert list(frame["c"].cat.categories) == ["a", "b", OTHER_LEVEL]
    assert frame["c"].isna().tolist() == [False, True, True, False, False]
    assert frame["c"].cat.codes.tolist() == [0, -1, -1, 2, 1]
    assert isinstance(frame["c"].dtype, pd.CategoricalDtype)
