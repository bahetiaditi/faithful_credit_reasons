"""G1 (and, in C10, G2): LightGBM fitted on training weeks, tuned on validation weeks.

The search is deliberately modest (Section 5.2): a fixed number of Optuna trials,
each trained on a stratified training subsample at a fast learning rate and
early-stopped on validation AUC. The best parameters are then refit on every
training week at a slower rate. No resampling and no class weights: both
distort probabilities, and calibration comes later (C11).

Categories are encoded with the training levels from C6 (plus `__other__`), so a
category's code means the same thing in every split and every later run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import polars as pl

from fcr.config import GBMConfig
from fcr.features.screen import OTHER_LEVEL

FIXED = {
    "objective": "binary", "metric": "auc", "verbosity": -1, "deterministic": True,
    "force_col_wise": True, "max_bin": 255, "bagging_freq": 1, "max_cat_to_onehot": 4,
}


def lgb_frame(df: pl.DataFrame, features: list[str], categorical: set[str], levels: dict[str, list[str]]) -> pd.DataFrame:
    """Numbers as float32; categories as pandas Categoricals over the fixed training levels."""
    cols = {}
    for f in features:
        if f in categorical:
            cats = list(levels.get(f, [])) + [OTHER_LEVEL]
            # A value outside the training levels becomes missing, as pandas has always done here; written out
            # because pandas 3 deprecates doing it silently and a later version will raise (C14.1).
            values = df[f].cast(pl.String)
            values = values.set(~values.is_in(cats), None)
            cols[f] = pd.Categorical(values.to_list(), categories=cats)
        else:
            cols[f] = df[f].cast(pl.Float32).to_numpy()
    return pd.DataFrame(cols)


def dataset(df: pl.DataFrame, features: list[str], categorical: set[str], levels: dict,
            reference: lgb.Dataset | None = None) -> lgb.Dataset:
    return lgb.Dataset(
        lgb_frame(df, features, categorical, levels), label=df["target"].to_numpy(),
        categorical_feature=[f for f in features if f in categorical], reference=reference,
        params={"feature_pre_filter": False, "max_bin": FIXED["max_bin"], "verbosity": -1},
        free_raw_data=False,
    )


def search_space(trial: optuna.Trial) -> dict:
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 50, 3000, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
        "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 100.0, log=True),
    }


def _pruning_callback(trial: optuna.Trial, every: int = 50):
    def callback(env: lgb.callback.CallbackEnv) -> None:
        if env.iteration % every or not env.evaluation_result_list:
            return
        auc = env.evaluation_result_list[0][2]
        trial.report(auc, env.iteration)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return callback


@dataclass
class Search:
    best_params: dict
    best_auc: float
    best_iteration: int
    trials: list[dict] = field(default_factory=list)


def tune(dtrain: lgb.Dataset, dvalid: lgb.Dataset, cfg: GBMConfig, n_trials: int, seed: int,
         extra: dict | None = None) -> Search:
    """Optuna TPE over `search_space`; every trial early-stops on validation AUC."""
    extra = extra or {}

    def objective(trial: optuna.Trial) -> float:
        params = {**FIXED, **search_space(trial), **extra, "learning_rate": cfg.tuning_learning_rate,
                  "seed": seed, "num_threads": cfg.n_jobs}
        booster = lgb.train(params, dtrain, num_boost_round=cfg.max_rounds, valid_sets=[dvalid],
                            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False),
                                       _pruning_callback(trial)])
        trial.set_user_attr("best_iteration", booster.best_iteration)
        return float(booster.best_score["valid_0"]["auc"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=100))
    study.optimize(objective, n_trials=n_trials, timeout=cfg.tuning_timeout_minutes * 60)
    trials = [{"trial": t.number, "state": t.state.name, "validation_auc": t.value,
               "best_iteration": t.user_attrs.get("best_iteration"), **t.params} for t in study.trials]
    best = study.best_trial
    return Search(dict(best.params), float(best.value), int(best.user_attrs["best_iteration"]), trials)


def scale_to_rows(params: dict, tuned_rows: int, full_rows: int) -> dict:
    """min_data_in_leaf is a row count, so a value chosen on a subsample is scaled up for the full fit;
    otherwise the refit would grow much finer leaves than the search ever tested."""
    out = dict(params)
    if "min_data_in_leaf" in out and tuned_rows < full_rows:
        out["min_data_in_leaf"] = int(round(out["min_data_in_leaf"] * full_rows / tuned_rows))
    return out


def fit(dtrain: lgb.Dataset, dvalid: lgb.Dataset, params: dict, cfg: GBMConfig, seed: int,
        extra: dict | None = None) -> lgb.Booster:
    """Refit at the final learning rate, early-stopped on validation."""
    full = {**FIXED, **params, **(extra or {}), "learning_rate": cfg.final_learning_rate,
            "seed": seed, "num_threads": cfg.n_jobs}
    return lgb.train(full, dtrain, num_boost_round=cfg.max_rounds, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)])


def importance(booster: lgb.Booster) -> pl.DataFrame:
    gain = booster.feature_importance("gain")
    split = booster.feature_importance("split")
    total = gain.sum() or 1.0
    return pl.DataFrame({"feature": booster.feature_name(), "gain": gain, "gain_share": gain / total,
                         "splits": split}).sort("gain", descending=True)


def probe_features(features: list[str], registry: dict[str, dict], family: str, pattern: str) -> list[str]:
    rx = re.compile(pattern)
    return [f for f in features if registry[f]["family"] == family and rx.search(registry[f]["source"] or "")]


def save(booster: lgb.Booster, directory: Path, name: str, meta: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(directory / f"{name}.txt"), num_iteration=booster.best_iteration)
    (directory / f"{name}.json").write_text(json.dumps(meta, indent=1))
    return directory / f"{name}.txt"


def predict(booster: lgb.Booster, df: pl.DataFrame, features: list[str], categorical: set[str],
            levels: dict) -> np.ndarray:
    return booster.predict(lgb_frame(df, features, categorical, levels), num_iteration=booster.best_iteration)
