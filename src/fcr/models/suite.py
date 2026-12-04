"""The three calibrated models with their thresholds, as every script from C12 on needs them.

On Kaggle (`real` mode) everything is loaded from the models Dataset that C11
wrote: g1.txt, g2.txt, s0.pkl, <m>_calibration.json and production.json; nothing
is refit, so every later number is about the same models. Locally and on
synthetic data, missing pieces are fitted quickly (fixed LightGBM parameters,
sigmoid calibration on validation weeks) so the scripts can be exercised end to
end; those numbers are labelled as such and never reported.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

from fcr.config import resolve_path
from fcr.models import calibration as cal
from fcr.models import gbm, monotone
from fcr.models.scorecard import S0, build_s0
from fcr.data.dataset import KAGGLE_INPUT_ROOT
from fcr.models.store import locate_model

NAMES = ("S0", "G1", "G2")
PRODUCTION = "G2"
QUICK = {"num_leaves": 31, "min_data_in_leaf": 50}


@dataclass
class Scored:
    name: str
    raw: Callable[[pl.DataFrame], np.ndarray]     # log-odds of default
    calibrator: cal.Calibrator
    threshold: cal.Threshold
    source: str                                   # where it came from: a path, or "quick fit"
    s0: S0 | None = None
    booster: object | None = None                 # LightGBM models only
    categorical: set[str] | None = None           # LightGBM models only: how raw() encodes its input,
    levels: dict | None = None                    # so explainers can build exactly the same matrix (C14)

    def pd(self, df: pl.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.raw(df))

    def rejects(self, df: pl.DataFrame) -> np.ndarray:
        return self.threshold.rejects(self.raw(df))


@dataclass
class Suite:
    models: dict[str, Scored]
    fitted_here: list[str] = field(default_factory=list)

    @property
    def production(self) -> Scored:
        return self.models[PRODUCTION]


def find_artifact(filename: str, run, near: Path | None = None) -> Path | None:
    """A file in models/: next to `near` (the model it belongs to), then this run's output,
    then any attached Kaggle input."""
    for directory in (near, run.work / "models"):
        if directory is not None and (directory / filename).is_file():
            return directory / filename
    if KAGGLE_INPUT_ROOT.is_dir():
        for depth in range(1, 8):
            found = sorted(KAGGLE_INPUT_ROOT.glob("/".join(["*"] * depth) + f"/models/{filename}"))
            if found:
                return found[0]
    return None


def load_suite(run, features: list[str], categorical: set[str], levels: dict) -> Suite:
    suite, fitted = {}, []
    for name in NAMES:
        booster = None
        if name == "S0":
            path = locate_model("s0", run.work, suffix=".pkl", use_env=run.mode != "synthetic")
            s0 = pickle.loads(path.read_bytes()) if path else None
            if s0 is None:
                if run.mode == "real":
                    raise FileNotFoundError("s0.pkl not found: attach the models Dataset written by C11")
                cands = [f for f in features if not (run.cfg.model.scorecard.exclude_masked
                                                     and run.registry[f]["source_suffix"] == "M")]
                s0, _ = build_s0(run.train, cands, {f for f in cands if f in categorical},
                                 run.cfg.model.scorecard, run.cfg.project.seed)
                fitted.append(name)

            def raw_fn(df, s0=s0):
                return cal.logit(s0.pd(df))
            source = str(path) if path else "quick fit"
        else:
            path = locate_model(name.lower(), run.work, use_env=run.mode != "synthetic")
            if path is not None:
                import lightgbm as lgb
                booster = lgb.Booster(model_file=str(path))
                meta = json.loads(path.with_suffix(".json").read_text())
                if meta["features"] != features:
                    raise ValueError(f"{name} at {path} was trained on different features")
                mcats, mlevels = set(meta["categorical"]), {**levels, **meta.get("levels", {})}
                source = str(path)
            elif run.mode == "real":
                raise FileNotFoundError(f"{name.lower()}.txt not found: attach the models Dataset written by C11")
            else:
                extra = None
                if name == "G2":
                    d = monotone.load_directions(resolve_path("configs/monotone_directions.yaml"))
                    recs, _ = monotone.check_against_data(run.train, monotone.assign(features, run.registry, d))
                    extra = {"monotone_constraints": monotone.constraint_vector(features, monotone.confirmed(recs)),
                             "monotone_constraints_method": "intermediate"}
                dtr = gbm.dataset(run.train, features, categorical, levels)
                dva = gbm.dataset(run.validation, features, categorical, levels, reference=dtr)
                booster = gbm.fit(dtr, dva, QUICK, run.cfg.model.gbm, run.cfg.project.seed, extra=extra)
                mcats, mlevels, source = categorical, levels, "quick fit"
                fitted.append(name)
            s0 = None

            def raw_fn(df, booster=booster, mcats=mcats, mlevels=mlevels):
                return booster.predict(gbm.lgb_frame(df, features, mcats, mlevels), raw_score=True)

        cal_path = find_artifact(f"{name.lower()}_calibration.json", run,
                                 near=path.parent if path is not None and source != "quick fit" else None)
        found = None
        if cal_path is not None:
            c, t, _ = cal.load(cal_path)
            found = (c, t)
        if found is None:
            if run.mode == "real":
                raise FileNotFoundError(f"{name.lower()}_calibration.json not found: attach the models Dataset written by C11")
            rv = raw_fn(run.validation)
            c = cal.fit(rv, run.validation["target"].to_numpy(), "sigmoid")
            found = (c, cal.set_threshold(rv, c, run.cfg.model.target_approval_rate))
        lgbm = name != "S0"
        suite[name] = Scored(name, raw_fn, found[0], found[1], source, s0, booster if lgbm else None,
                             mcats if lgbm else None, mlevels if lgbm else None)
    return Suite(suite, fitted)
