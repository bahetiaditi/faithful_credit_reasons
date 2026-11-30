"""The two reference populations SHAP attributions are measured against (Section 6.1, ablation M2).

    all                      R-all: a random sample of training applicants. Answers "why are you
                             riskier than the average applicant?"
    approved_near_threshold  R-approved: training applicants the production model approves whose
                             score lies in the riskiest `reference_band_share` of approvals, i.e.
                             just below tau. Answers the applicant's real question: "what separates
                             me from someone who was approved?"

Both are drawn from training weeks, never from validation or test, so the same
references serve the validation-week analysis now and the test-week run in C23,
and no evaluation week shapes its own explanation. Draws are seeded and recorded
by a fingerprint of their case ids, so a later commit can confirm it explains
against exactly the same rows without any applicant id leaving Kaggle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from fcr.config import ExplainConfig
from fcr.data.split import case_fingerprint

NAMES = ("all", "approved_near_threshold")
LABELS = {"all": "R-all", "approved_near_threshold": "R-approved"}


@dataclass
class Reference:
    name: str
    rows: pl.DataFrame           # the reference applicants (feature rows)
    raw: np.ndarray              # their raw log-odds under the model the references were drawn for
    pool_cases: int              # how many applicants the sample was drawn from
    band: tuple[float, float] | None = None   # raw-score band, for R-approved

    @property
    def label(self) -> str:
        return LABELS[self.name]

    @property
    def fingerprint(self) -> str:
        return case_fingerprint(self.rows["case_id"])

    def summary(self) -> dict:
        return {"name": self.name, "label": self.label, "rows": self.rows.height, "pool_cases": self.pool_cases,
                "fingerprint": self.fingerprint, "raw_min": float(self.raw.min()), "raw_max": float(self.raw.max()),
                "raw_mean": float(self.raw.mean()),
                "band": list(self.band) if self.band is not None else None}


def _sample(n_pool: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_pool, size=min(n, n_pool), replace=False))


def draw_references(train: pl.DataFrame, raw_train: np.ndarray, raw_threshold: float, cfg: ExplainConfig,
                    seed: int) -> dict[str, Reference]:
    """R-all and R-approved from the training weeks, `cfg.shap_background_rows` each."""
    if train.height != len(raw_train):
        raise ValueError("raw_train must hold one score per training row")
    n = cfg.shap_background_rows
    idx_all = _sample(train.height, n, seed)
    refs = {"all": Reference("all", train[idx_all.tolist()], raw_train[idx_all], train.height)}

    approved = np.flatnonzero(raw_train < raw_threshold)
    if approved.size == 0:
        raise ValueError("no training applicant is approved at this threshold")
    floor = float(np.quantile(raw_train[approved], 1.0 - cfg.reference_band_share))
    band = approved[raw_train[approved] >= floor]
    pick = band[_sample(band.size, n, seed + 1)]
    refs["approved_near_threshold"] = Reference("approved_near_threshold", train[pick.tolist()], raw_train[pick],
                                                int(band.size), (floor, float(raw_threshold)))
    return refs
