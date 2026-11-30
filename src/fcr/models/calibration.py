"""Calibration and the decision threshold (C11, Section 5.3).

Calibration is fitted on validation weeks only: the default rate falls from 3.3%
in training to 2.4% in validation (Section 4.7), so a model's raw probabilities
are biased upwards there and a map fitted on training weeks would keep that bias.
Because the same weeks also choose the threshold, calibration quality is reported
out-of-fold (5 folds within validation), never on the rows the map was fitted on.

The decision is made on the model's raw log-odds: reject when raw >= s_tau, where
s_tau puts the configured share of validation applicants below it. Isotonic maps
are flat in places, so the same rule written on calibrated PD ("reject if
p >= tau") cannot hit an approval rate exactly and leaves ties; on the raw score it
is exact and strictly ordered, which is what recourse and rank checks need.
tau = calibrated PD at s_tau is reported for reading, and the calibrated PD is the
number a lender would price and provision with.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

Method = Literal["none", "isotonic", "sigmoid"]
CANDIDATES: tuple[Method, ...] = ("none", "sigmoid", "isotonic")
EPS = 1e-6


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


@dataclass
class Calibrator:
    """Maps a model's raw log-odds to a calibrated probability of default."""
    method: Method
    x: list[float] = field(default_factory=list)     # isotonic knots (raw log-odds)
    y: list[float] = field(default_factory=list)     # isotonic PD at each knot
    a: float = 0.0                                   # sigmoid: PD = sigmoid(a * raw + b)
    b: float = 0.0

    def predict(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        if self.method == "none":
            return sigmoid(raw)
        if self.method == "sigmoid":
            return sigmoid(self.a * raw + self.b)
        return np.clip(np.interp(raw, self.x, self.y), 0.0, 1.0)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> Calibrator:
        return cls(**d)


def fit(raw: np.ndarray, y: np.ndarray, method: Method) -> Calibrator:
    raw, y = np.asarray(raw, dtype=float), np.asarray(y, dtype=float)
    if method == "none":
        return Calibrator("none")
    if method == "sigmoid":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(raw.reshape(-1, 1), y)
        return Calibrator("sigmoid", a=float(lr.coef_[0, 0]), b=float(lr.intercept_[0]))
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(raw, y)
    return Calibrator("isotonic", x=iso.X_thresholds_.tolist(), y=iso.y_thresholds_.tolist())


def out_of_fold(raw: np.ndarray, y: np.ndarray, method: Method, folds: int, seed: int) -> np.ndarray:
    """Calibrated PD for each row from a map fitted on the other folds."""
    raw, y = np.asarray(raw, dtype=float), np.asarray(y)
    fold = np.random.default_rng(seed).permutation(len(raw)) % folds
    out = np.empty(len(raw))
    for k in range(folds):
        test = fold == k
        out[test] = fit(raw[~test], y[~test], method).predict(raw[test])
    return out


def choose(raw: np.ndarray, y: np.ndarray, folds: int, seed: int,
           candidates: tuple[Method, ...] = CANDIDATES) -> tuple[Method, dict[str, np.ndarray]]:
    """The candidate with the lowest out-of-fold Brier score, and every candidate's out-of-fold PD.

    "none" needs no fitting, so its validation PD is already honest; the fitted
    methods are scored on folds they were not fitted on. Ties go to the simpler
    method (the order of `candidates`).
    """
    y = np.asarray(y, dtype=float)
    oof = {m: out_of_fold(raw, y, m, folds, seed) for m in candidates}
    brier = {m: float(np.mean((p - y) ** 2)) for m, p in oof.items()}
    best = min(candidates, key=lambda m: (round(brier[m], 10), candidates.index(m)))
    return best, oof


# --- measurement -------------------------------------------------------------

def reliability(pd_: np.ndarray, y: np.ndarray, bins: int = 20) -> dict[str, np.ndarray]:
    """Equal-count bins by predicted PD: mean prediction, observed rate, count per bin.

    Equal-count rather than equal-width, because almost every PD is below 10%:
    equal-width bins would put nearly all applicants in the first one.
    """
    pd_, y = np.asarray(pd_, dtype=float), np.asarray(y, dtype=float)
    order = np.argsort(pd_, kind="stable")
    groups = np.array_split(order, bins)
    return {"mean_pd": np.array([pd_[g].mean() for g in groups]),
            "observed": np.array([y[g].mean() for g in groups]),
            "cases": np.array([len(g) for g in groups])}


def ece(pd_: np.ndarray, y: np.ndarray, bins: int = 20) -> float:
    r = reliability(pd_, y, bins)
    return float(np.sum(r["cases"] * np.abs(r["observed"] - r["mean_pd"])) / r["cases"].sum())


def calibration_line(pd_: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of logit(observed) on logit(predicted); (1, 0) is perfect."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(pd_).reshape(-1, 1), np.asarray(y))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def report(pd_: np.ndarray, y: np.ndarray, bins: int = 20) -> dict[str, float]:
    pd_, y = np.asarray(pd_, dtype=float), np.asarray(y, dtype=float)
    p = np.clip(pd_, EPS, 1 - EPS)
    slope, intercept = calibration_line(pd_, y)
    return {"cases": int(len(y)), "observed_rate": float(y.mean()), "mean_pd": float(pd_.mean()),
            "brier": float(np.mean((pd_ - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "ece": ece(pd_, y, bins), "slope": slope, "intercept": intercept}


# --- threshold -----------------------------------------------------------------

@dataclass
class Threshold:
    approval_target: float
    raw_threshold: float          # s_tau: reject when raw log-odds >= this
    tau: float                    # calibrated PD at s_tau, for reading
    achieved_approval: float      # on the validation weeks it was set on

    def rejects(self, raw: np.ndarray) -> np.ndarray:
        return np.asarray(raw, dtype=float) >= self.raw_threshold


def set_threshold(raw_validation: np.ndarray, calibrator: Calibrator, approval_target: float) -> Threshold:
    """The lowest raw score whose rejection leaves `approval_target` of validation applicants approved."""
    raw = np.sort(np.asarray(raw_validation, dtype=float))
    k = int(round(approval_target * len(raw)))          # approve the k lowest-risk applicants
    k = min(max(k, 1), len(raw) - 1)
    # midpoint between the last approved and first rejected score; ties at the boundary are
    # resolved by moving to the next distinct value so the rule stays exact
    lo, hi = raw[k - 1], raw[k]
    s = (lo + hi) / 2 if hi > lo else np.nextafter(hi, np.inf)
    achieved = float(np.mean(raw < s))
    return Threshold(approval_target, float(s), float(calibrator.predict(np.array([s]))[0]), achieved)


def save(path: Path, model: str, calibrator: Calibrator, threshold: Threshold | None, extra: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "calibrator": calibrator.to_json(),
                                "threshold": asdict(threshold) if threshold else None, **(extra or {})}, indent=1))
    return path


def load(path: Path) -> tuple[Calibrator, Threshold | None, dict]:
    d = json.loads(Path(path).read_text())
    t = Threshold(**d["threshold"]) if d.get("threshold") else None
    return Calibrator.from_json(d["calibrator"]), t, d
