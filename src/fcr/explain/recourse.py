"""Recourse search with re-score confirmation (C16, Section 6.4).

For each rejected applicant: the smallest change, through the levers in configs/recourse.yaml, that brings
the model's raw log-odds below the decision threshold. Every candidate is scored by the model itself,
so a returned recourse is valid by construction, and it is re-scored once more from scratch before it
is reported.

    levers     consistent changes across features (and the ratios built from them), bounded by the approved
               population's quantiles; only features of mutable or partly mutable reason groups
    single     per lever, the smallest t in [0, 1] that flips the decision: a grid, then bisection inside the
               first crossing. Along the way it records whether the score fell monotonically with t, which
               is what monotone constraints should buy (Section 6.4, claim 3)
    pairs      for applicants no single lever helps, the cheapest pair on a coarser grid (cost t1 + t2)

Everything works on the encoded matrix (fcr.explain.treeshap.Ensemble.encode); the model scores it
directly with booster.predict. Changed values are rounded to float32, as the model's own input frames
are, so the matrix path and the frame path give identical scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fcr.config import repo_root

CONFIG_PATH = "configs/recourse.yaml"
MONO_TOL = 1e-9


class Lever(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    action: str
    kind: Literal["scale_down", "scale_up", "set"]
    anchor: str | None = None
    target: float | None = None
    features: list[str] = Field(default_factory=list)
    set: dict[str, float] = Field(default_factory=dict)
    scales_raw: list[str] = Field(default_factory=list)
    sentence: str | None = None      # C18: the letter's recourse sentence; {value} is the anchor's new value

    @model_validator(mode="after")
    def _shape(self) -> Lever:
        if self.kind == "set":
            if not self.set or self.features:
                raise ValueError(f"{self.id}: a set lever lists `set`, not `features`")
        elif not self.anchor or not self.features or self.anchor not in self.features:
            raise ValueError(f"{self.id}: a scale lever needs features with the anchor among them")
        return self

    @property
    def columns(self) -> list[str]:
        return list(self.set) if self.kind == "set" else list(self.features)


class RecourseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bounds: dict[Literal["low", "high"], float]
    grid_points: int = Field(ge=3)
    bisection_steps: int = Field(ge=0)
    pair_grid_points: int = Field(ge=2)
    max_levers: Literal[1, 2]
    levers: list[Lever]

    @classmethod
    def load(cls, path: str | Path | None = None) -> RecourseConfig:
        path = Path(path) if path else repo_root() / CONFIG_PATH
        return cls.model_validate(yaml.safe_load(path.read_text()))


@dataclass
class Space:
    """Where each lever acts in the model matrix, and the bound of its path per applicant."""
    features: list[str]
    col: dict[str, int]
    ratios: list[tuple[int, str, str]]          # (ratio column, numerator raw, denominator raw)
    levers: list[Lever]
    s_bound: dict[str, np.ndarray] = field(default_factory=dict)   # per lever: scale at t = 1 (scale kinds)
    applicable: dict[str, np.ndarray] = field(default_factory=dict)


def lever_targets(cfg: RecourseConfig, approved: pl.DataFrame) -> dict[str, float]:
    """The approved population's bound for each scale lever's anchor (or its fixed target)."""
    out = {}
    for lv in cfg.levers:
        if lv.kind == "set":
            continue
        if lv.target is not None:
            out[lv.id] = float(lv.target)
            continue
        q = cfg.bounds["low"] if lv.kind == "scale_down" else cfg.bounds["high"]
        val = approved[lv.anchor].cast(pl.Float64).drop_nulls().quantile(q, interpolation="linear")
        out[lv.id] = float("nan") if val is None else float(val)
    return out


def build_space(cfg: RecourseConfig, features: list[str], ratios: list[dict], X: np.ndarray,
                targets: dict[str, float]) -> Space:
    col = {f: j for j, f in enumerate(features)}
    missing = [c for lv in cfg.levers for c in lv.columns if c not in col]
    if missing:
        raise ValueError(f"lever features not in the model: {missing}")
    rat = [(col[r["name"]], r["numerator"], r["denominator"]) for r in ratios if r["name"] in col]
    sp = Space(list(features), col, rat, list(cfg.levers))
    for lv in cfg.levers:
        if lv.kind == "set":
            cur = np.stack([X[:, col[c]] for c in lv.set], axis=1)
            val = np.array(list(lv.set.values()))
            sp.applicable[lv.id] = (np.nan_to_num(cur, nan=-np.inf) > val).any(axis=1)
            continue
        anchor = X[:, col[lv.anchor]]
        tgt = targets[lv.id]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(anchor > 0, tgt / anchor, np.nan)
        if lv.kind == "scale_down":
            ok = np.isfinite(s) & (s < 1) & (s >= 0)
        else:
            ok = np.isfinite(s) & (s > 1)
        sp.s_bound[lv.id] = np.where(ok, s, 1.0)
        sp.applicable[lv.id] = ok
    return sp


def apply(sp: Space, X: np.ndarray, moves: dict[str, np.ndarray], rows: np.ndarray | None = None) -> np.ndarray:
    """X with each lever moved to its t (one t per row). `rows` says which applicants X's rows are (default all),
    so each row uses its own bound. Ratios are rescaled by the factor their inputs moved."""
    out = X.copy()
    rows = np.arange(X.shape[0]) if rows is None else rows
    factor: dict[str, np.ndarray] = {}
    for lv in sp.levers:
        t = moves.get(lv.id)
        if t is None:
            continue
        if lv.kind == "set":
            on = t >= 0.5
            for c, v in lv.set.items():
                j = sp.col[c]
                out[:, j] = np.where(on & (out[:, j] > v), v, out[:, j])
            continue
        s = 1.0 + t * (sp.s_bound[lv.id][rows] - 1.0)
        for c in lv.features:
            j = sp.col[c]
            out[:, j] = out[:, j] * s
        for raw in lv.scales_raw:
            factor[raw] = factor.get(raw, 1.0) * s
    for j, num, den in sp.ratios:
        f = factor.get(num, 1.0) / factor.get(den, 1.0)
        if not np.isscalar(f) or f != 1.0:
            out[:, j] = out[:, j] * f
    touched = sorted({sp.col[c] for lv in sp.levers if lv.id in moves for c in lv.columns} | {j for j, _, _ in sp.ratios})
    out[:, touched] = out[:, touched].astype(np.float32).astype(np.float64)
    return out


@dataclass
class Result:
    single_t: dict[str, np.ndarray]          # per lever: smallest flipping t, NaN if none within bounds
    single_raw: dict[str, np.ndarray]        # raw score at that t
    monotone: dict[str, np.ndarray]          # per lever: score non-increasing along the grid (applicable rows)
    best: list[dict]                         # per applicant: {"levers": {...}, "cost", "raw"} or {} if none
    confirmed: np.ndarray                    # re-scored below the threshold, per applicant with a recourse
    changed_outside: int                     # matrix cells changed outside lever and ratio columns (must be 0)


def search(sp: Space, X: np.ndarray, score, threshold: float, cfg: RecourseConfig) -> Result:
    """score(matrix) -> raw log-odds. Reject when raw >= threshold, as in fcr.models.calibration."""
    n = X.shape[0]
    grid = np.linspace(0, 1, cfg.grid_points)
    single_t, single_raw, mono = {}, {}, {}
    for lv in sp.levers:
        ok = sp.applicable[lv.id]
        t_best = np.full(n, np.nan)
        r_best = np.full(n, np.nan)
        mono_l = np.full(n, np.nan)
        rows = np.flatnonzero(ok)
        if rows.size:
            ts = [0.0, 1.0] if lv.kind == "set" else list(grid)
            Xs = X[rows]
            scores = np.stack([score(apply(sp, Xs, {lv.id: np.full(rows.size, t)}, rows)) for t in ts], axis=1)
            mono_l[rows] = (np.diff(scores, axis=1) <= MONO_TOL).all(axis=1)
            below = scores < threshold
            first = np.where(below.any(axis=1), below.argmax(axis=1), -1)
            hit = first > 0
            lo = np.array(ts)[np.maximum(first - 1, 0)]
            hi = np.array(ts)[np.maximum(first, 0)]
            if lv.kind != "set":
                for _ in range(cfg.bisection_steps):
                    mid = (lo + hi) / 2
                    s_mid = score(apply(sp, Xs, {lv.id: mid}, rows))
                    go_down = hit & (s_mid < threshold)
                    hi = np.where(go_down, mid, hi)
                    lo = np.where(hit & ~go_down, mid, lo)
            final = score(apply(sp, Xs, {lv.id: hi}, rows))
            good = hit & (final < threshold)
            t_best[rows[good]] = hi[good]
            r_best[rows[good]] = final[good]
        single_t[lv.id], single_raw[lv.id], mono[lv.id] = t_best, r_best, mono_l

    best: list[dict] = [{} for _ in range(n)]
    for i in range(n):
        cands = [(single_t[lv.id][i], lv.id) for lv in sp.levers if np.isfinite(single_t[lv.id][i])]
        if cands:
            t, lid = min(cands)
            best[i] = {"levers": {lid: float(t)}, "cost": float(t), "raw": float(single_raw[lid][i])}

    if cfg.max_levers >= 2:
        rejected = score(X) >= threshold          # only rejected applicants need recourse
        todo = np.array([i for i in range(n) if not best[i] and rejected[i]], dtype=int)
        pg = np.linspace(0, 1, cfg.pair_grid_points)
        for a, b in combinations(sp.levers, 2):
            rows = todo[sp.applicable[a.id][todo] & sp.applicable[b.id][todo]] if todo.size else todo
            if rows.size == 0:
                continue
            ga = [0.0, 1.0] if a.kind == "set" else list(pg[1:])
            gb = [0.0, 1.0] if b.kind == "set" else list(pg[1:])
            for ta in ga:
                for tb in gb:
                    if ta == 0 or tb == 0:
                        continue
                    s = score(apply(sp, X[rows], {a.id: np.full(rows.size, ta), b.id: np.full(rows.size, tb)}, rows))
                    for r, val in zip(rows, s):
                        cost = ta + tb
                        if val < threshold and (not best[r] or (len(best[r]["levers"]) == 2 and cost < best[r]["cost"])):
                            best[r] = {"levers": {a.id: ta, b.id: tb}, "cost": cost, "raw": float(val)}

    # confirmation: rebuild every returned change from scratch and re-score it
    confirmed = np.zeros(n, dtype=bool)
    outside = 0
    allowed = {sp.col[c] for lv in sp.levers for c in lv.columns} | {j for j, _, _ in sp.ratios}
    with_rec = [i for i in range(n) if best[i]]
    for i in with_rec:
        moves = {lid: np.array([t]) for lid, t in best[i]["levers"].items()}
        Xi = apply(sp, X[i:i + 1], moves, np.array([i]))
        confirmed[i] = score(Xi)[0] < threshold
        diff = np.flatnonzero(~((Xi[0] == X[i]) | (np.isnan(Xi[0]) & np.isnan(X[i]))))
        outside += int(len(set(diff.tolist()) - allowed))
    return Result(single_t, single_raw, mono, best, confirmed, outside)


def relative_change(sp: Space, lever: Lever, t: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """The anchor's relative change at t (e.g. -0.25 = a quarter smaller); NaN for set levers."""
    if lever.kind == "set":
        return np.full(len(t), np.nan)
    rows = np.arange(len(t)) if rows is None else rows
    return t * (sp.s_bound[lever.id][rows] - 1.0)


def range_validity(sp: Space, X: np.ndarray, res: Result, score, threshold: float, grid_points: int) -> dict[str, np.ndarray]:
    """Per lever: for applicants with single-lever recourse at t*, whether every larger change along the same
    lever (t* and each grid point above it, up to the bound) is also approved. NaN where there is no recourse.

    This is "recourse validity" as C17 measures it: every returned recourse flips at its own point by construction,
    so what can fail is the sentence a letter would build on it ("reducing the amount below X ..."), which promises
    that going further also works.
    """
    grid = np.linspace(0, 1, grid_points)
    out = {}
    for lv in sp.levers:
        t = res.single_t[lv.id]
        rows = np.flatnonzero(np.isfinite(t))
        ok = np.full(X.shape[0], np.nan)
        if rows.size:
            good = np.ones(rows.size, dtype=bool)
            for g in grid:
                sel = g > t[rows]
                if not sel.any():
                    continue
                r = rows[sel]
                s = score(apply(sp, X[r], {lv.id: np.full(r.size, g)}, r))
                good[np.flatnonzero(sel)[s >= threshold]] = False
            ok[rows] = good
        out[lv.id] = ok
    return out
