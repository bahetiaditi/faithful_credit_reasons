"""C14: interventional TreeSHAP is exact, including categorical splits and every missing-value mode."""

import itertools
import math

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from fcr.explain.treeshap import Ensemble, encode_frame, interventional_shap


def _frame(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "a": rng.normal(size=n).astype(np.float32),
        "b": rng.normal(size=n).astype(np.float32),
        "c": pd.Categorical(rng.choice(list("xyzwv"), n), categories=list("xyzwv") + ["__other__"]),
        "d": rng.normal(size=n).astype(np.float32),
        "e": pd.Categorical(rng.choice(list("pq"), n), categories=["p", "q", "__other__"]),
    })
    X.loc[rng.random(n) < 0.3, "b"] = np.nan
    X.loc[rng.random(n) < 0.1, "c"] = np.nan
    X.loc[rng.random(n) < 0.2, "a"] = 0.0
    y = ((X.a + (X.c == "x") * 1.0 + np.nan_to_num(X.b) + (X.e == "p") * 0.5 + rng.normal(size=n) * 0.5) > 1).astype(int)
    return X, y.to_numpy()


def _booster(X, y, **extra) -> lgb.Booster:
    params = {"objective": "binary", "verbosity": -1, "num_leaves": 15, "max_cat_to_onehot": 2,
              "min_data_per_group": 20, "cat_smooth": 1, "seed": 0, **extra}
    return lgb.train(params, lgb.Dataset(X, y, categorical_feature=["c", "e"]), 25)


def _raw_from_matrix(booster, X: pd.DataFrame, M: np.ndarray) -> np.ndarray:
    """LightGBM's own raw score for rows given as the encoded matrix (hybrid rows in brute force)."""
    cols = {}
    for i, c in enumerate(X.columns):
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            codes = np.where(np.isnan(M[:, i]), -1, M[:, i]).astype(int)
            cols[c] = pd.Categorical.from_codes(codes, categories=X[c].cat.categories)
        else:
            cols[c] = M[:, i].astype(np.float32)
    return booster.predict(pd.DataFrame(cols), raw_score=True)


def _brute_force(booster, X, x: np.ndarray, R: np.ndarray) -> np.ndarray:
    p = len(x)
    phi = np.zeros(p)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for size in range(p):
            w = math.factorial(size) * math.factorial(p - size - 1) / math.factorial(p)
            for S in itertools.combinations(others, size):
                without = R.copy()
                without[:, list(S)] = x[list(S)]
                with_j = without.copy()
                with_j[:, j] = x[j]
                phi[j] += w * (_raw_from_matrix(booster, X, with_j) - _raw_from_matrix(booster, X, without)).mean()
    return phi


@pytest.mark.parametrize("missing", [{}, {"zero_as_missing": True}, {"use_missing": False}])
def test_matches_brute_force_shapley_with_categorical_splits(missing):
    X, y = _frame(3000, 0)
    booster = _booster(X, y, **missing)
    ens = Ensemble.from_booster(booster)
    assert any(c is not None for t in ens.trees for c in t.categories), "the model must split on a category"
    M = encode_frame(X, ens.pandas_categorical)
    R = M[np.random.default_rng(1).choice(len(M), 20, replace=False)]
    phi, base = interventional_shap(ens, M[:4], R)
    for i in range(4):
        np.testing.assert_allclose(phi[i], _brute_force(booster, X, M[i], R), atol=1e-10)


def test_additivity_and_base_value():
    X, y = _frame(3000, 2)
    booster = _booster(X, y)
    ens = Ensemble.from_booster(booster)
    M = encode_frame(X, ens.pandas_categorical)
    R = M[-200:]
    phi, base = interventional_shap(ens, M[:300], R, batch=64)
    raw = booster.predict(X.iloc[:300], raw_score=True)
    np.testing.assert_allclose(phi.sum(axis=1) + base, raw, atol=1e-10)
    assert base == pytest.approx(booster.predict(X.iloc[-200:], raw_score=True).mean(), abs=1e-10)


def test_leaf_routing_matches_lightgbm():
    X, y = _frame(2000, 3)
    for missing in ({}, {"zero_as_missing": True}, {"use_missing": False}):
        booster = _booster(X, y, **missing)
        ens = Ensemble.from_booster(booster)
        M = encode_frame(X, ens.pandas_categorical)
        assert (ens.leaves(M) == booster.predict(X, pred_leaf=True)).all()
        np.testing.assert_allclose(ens.raw(M), booster.predict(X, raw_score=True), atol=1e-10)


def test_matches_shap_on_a_numeric_model():
    shap = pytest.importorskip("shap")
    rng = np.random.default_rng(4)
    A = rng.normal(size=(3000, 6)).astype(np.float32)
    A[rng.random(A.shape) < 0.2] = np.nan
    X = pd.DataFrame(A, columns=[f"f{i}" for i in range(6)])
    y = (np.nan_to_num(A[:, :3]).sum(axis=1) + rng.normal(size=3000) > 0.5).astype(int)
    booster = lgb.train({"objective": "binary", "verbosity": -1, "num_leaves": 23, "seed": 0}, lgb.Dataset(X, y), 40)
    ens = Ensemble.from_booster(booster)
    M = encode_frame(X, None)
    R = M[:100]          # shap subsamples backgrounds above 100 rows, so stay at 100
    phi, base = interventional_shap(ens, M[500:600], R)
    explainer = shap.TreeExplainer(booster, data=pd.DataFrame(R, columns=X.columns),
                                   feature_perturbation="interventional", model_output="raw")
    expected = explainer.shap_values(pd.DataFrame(M[500:600], columns=X.columns))
    np.testing.assert_allclose(phi, expected, atol=1e-6)     # shap computes in float32
    assert base == pytest.approx(float(np.ravel(explainer.expected_value)[0]), abs=1e-9)


def test_unused_features_get_zero_and_reference_equal_to_explicand_gives_zero():
    X, y = _frame(2000, 5)
    X["unused"] = np.float32(1.0)
    booster = _booster(X, y)
    ens = Ensemble.from_booster(booster)
    M = encode_frame(X, ens.pandas_categorical)
    phi, _ = interventional_shap(ens, M[:50], M[:50])
    assert np.all(phi[:, list(X.columns).index("unused")] == 0)
    single, _ = interventional_shap(ens, M[:1], M[:1])
    np.testing.assert_allclose(single, 0, atol=1e-12)


def test_stump_and_constant_trees():
    X, y = _frame(1000, 6)
    booster = lgb.train({"objective": "binary", "verbosity": -1, "num_leaves": 2, "seed": 0},
                        lgb.Dataset(X, y, categorical_feature=["c", "e"]), 5)
    ens = Ensemble.from_booster(booster)
    M = encode_frame(X, ens.pandas_categorical)
    phi, base = interventional_shap(ens, M[:20], M[100:150])
    np.testing.assert_allclose(phi.sum(axis=1) + base, booster.predict(X.iloc[:20], raw_score=True), atol=1e-10)


def test_wrong_shapes_and_empty_reference_raise():
    X, y = _frame(1000, 7)
    ens = Ensemble.from_booster(_booster(X, y))
    M = encode_frame(X, ens.pandas_categorical)
    with pytest.raises(ValueError):
        interventional_shap(ens, M[:5, :3], M[:5])
    with pytest.raises(ValueError):
        interventional_shap(ens, M[:5], M[:0])
