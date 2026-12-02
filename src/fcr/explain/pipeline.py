"""The explanation set-up shared by C15 onwards: references, explained applicants, attributions.

It repeats C14's choices exactly (same seeds, same draws), so every later commit explains the
same rejected validation applicants against the same reference rows; the reference fingerprints
are compared with results/c14 on the real data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from fcr.config import Config
from fcr.data.split import case_fingerprint
from fcr.explain.reference import NAMES, Reference, draw_references
from fcr.explain.treeshap import Ensemble, interventional_shap


@dataclass
class ExplainSet:
    ens: Ensemble
    refs: dict[str, Reference]
    rows: pl.DataFrame              # the explained applicants
    raw: np.ndarray                 # their raw log-odds under the model
    X: np.ndarray                   # their encoded feature matrix
    rejected: int                   # rejected applicants in the split they were drawn from
    raw_train: np.ndarray | None = None   # the model's raw score on every training row (C16: approved bounds)
    phis: dict[str, np.ndarray] = field(default_factory=dict)
    bases: dict[str, float] = field(default_factory=dict)

    @property
    def fingerprint(self) -> str:
        return case_fingerprint(self.rows["case_id"])


def prepare(model, train: pl.DataFrame, split: pl.DataFrame, cfg: Config) -> ExplainSet:
    """References from training weeks; rejected applicants of `split`, capped and seeded as in C14."""
    raw_train = model.raw(train)
    refs = draw_references(train, raw_train, model.threshold.raw_threshold, cfg.explain, cfg.project.seed)
    raw_split = model.raw(split)
    rejected = np.flatnonzero(model.threshold.rejects(raw_split))
    cap = cfg.evaluation.deterministic_explain_max
    rng = np.random.default_rng(cfg.project.seed)
    pick = np.sort(rng.choice(rejected, size=min(cap, rejected.size), replace=False))
    rows = split[pick.tolist()]
    ens = Ensemble.from_booster(model.booster)
    X = ens.encode(rows, model.categorical, model.levels)
    return ExplainSet(ens, refs, rows, raw_split[pick], X, int(rejected.size), raw_train=raw_train)


def attribute(es: ExplainSet, model, names: tuple[str, ...] = NAMES) -> ExplainSet:
    for name in names:
        R = es.ens.encode(es.refs[name].rows, model.categorical, model.levels)
        es.phis[name], es.bases[name] = interventional_shap(es.ens, es.X, R)
    return es
