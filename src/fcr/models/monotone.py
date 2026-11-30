"""Monotone directions for G2 (C10): declared, checked against the data, enforced, then verified.

1. `assign` matches `configs/monotone_directions.yaml` rules to features.
2. `check_against_data` computes, on training weeks, the Spearman correlation of
   each matched feature with default and the default rate by decile. A declared
   direction the data contradicts is recorded and left unconstrained.
3. `constraint_vector` turns the confirmed directions into LightGBM's
   `monotone_constraints` (+1 / -1 / 0 per feature, in feature order).
4. `ice_violations` re-checks the trained model: for sampled applicants, vary one
   constrained feature over a grid of its training quantiles and confirm the
   predicted probability of default never moves against the declared direction.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

ICE_TOLERANCE = 1e-12
WEAK_RHO = 0.01   # |Spearman| below this is "no clear association", not a contradiction
MATERIAL_STEP = 0.001   # a wrong-way move of more than 0.1 percentage points of PD is one a reader would notice


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    direction: Literal[1, -1]
    sources: str | None = None
    exclude: str | None = None
    features: tuple[str, ...] = ()
    suffix: tuple[str, ...] = ()
    stats: tuple[str, ...] = Field(min_length=1)
    reason: str

    def matches(self, feature: str, info: dict) -> bool:
        if info.get("stat") not in self.stats:
            return False
        if self.features and feature in self.features:
            return True
        source = info.get("source") or ""
        if self.sources is None or not re.search(self.sources, source):
            return False
        if self.exclude and re.search(self.exclude, source):
            return False
        return not self.suffix or info.get("source_suffix") in self.suffix


class Directions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rules: tuple[Rule, ...]


def load_directions(path: str | Path) -> Directions:
    return Directions.model_validate(yaml.safe_load(Path(path).read_text()))


def assign(features: list[str], registry: dict[str, dict], directions: Directions) -> dict[str, tuple[int, str]]:
    """feature -> (direction, rule name) for numeric, non-masked features a rule matches."""
    out = {}
    for f in features:
        info = registry[f]
        if info.get("kind") != "numeric" or info.get("source_suffix") == "M":
            continue
        for rule in directions.rules:
            if rule.matches(f, info):
                out[f] = (rule.direction, rule.name)
                break
    return out


def check_against_data(train: pl.DataFrame, assigned: dict[str, tuple[int, str]],
                       deciles: int = 10) -> tuple[list[dict], pl.DataFrame]:
    """Spearman with default on training weeks, and default rate by decile, per matched feature."""
    records, rates = [], []
    y = pl.col("target").cast(pl.Float64)
    for f, (direction, rule) in assigned.items():
        d = train.select(pl.col(f).cast(pl.Float64).alias("x"), y.alias("y")).drop_nulls()
        rec = {"feature": f, "rule": rule, "declared": direction, "non_null": d.height}
        if d.height < 100 or d["x"].n_unique() < 2:
            rec |= {"spearman": None, "status": "too little data: left unconstrained"}
            records.append(rec)
            continue
        rho = d.select(pl.corr("x", "y", method="spearman")).item()
        rec["spearman"] = float(rho) if rho is not None else None
        if rho is not None and np.sign(rho) == direction:
            rec["status"] = "confirmed"
        elif rho is None or abs(rho) < WEAK_RHO:
            rec["status"] = "too weak to confirm: left unconstrained"
        else:
            rec["status"] = "contradicted: left unconstrained, investigate"
        records.append(rec)
        # quantile bins that keep tied values together (most of these features are mostly zero)
        x = d["x"].to_numpy()
        edges = np.unique(np.quantile(x, np.linspace(0, 1, deciles + 1)[1:-1]))
        q = d.with_columns(pl.Series("bin", np.searchsorted(edges, x, side="left")))
        r = (q.group_by("bin").agg(pl.len().alias("cases"), pl.col("y").mean().alias("default_rate"),
                                   pl.col("x").min().alias("from"), pl.col("x").max().alias("to"))
             .sort("from").with_row_index("decile").with_columns(pl.lit(f).alias("feature")))
        rates.append(r.select("feature", pl.col("decile").cast(pl.Int32), "from", "to", "cases", "default_rate"))
    return records, (pl.concat(rates) if rates else pl.DataFrame())


def confirmed(records: list[dict]) -> dict[str, int]:
    return {r["feature"]: r["declared"] for r in records if r["status"] == "confirmed"}


def constraint_vector(features: list[str], directions: dict[str, int]) -> list[int]:
    return [int(directions.get(f, 0)) for f in features]


def ice_violations(predict, frame: pl.DataFrame, train: pl.DataFrame, directions: dict[str, int],
                   n_cases: int, grid_points: int, seed: int) -> pl.DataFrame:
    """Per constrained feature: how many of n_cases ICE curves move against the declared direction.

    `predict(df) -> np.ndarray` gives the probability of default. The grid is the
    feature's training quantiles (unique values), so every point is a value real
    applicants have.
    """
    rng = np.random.default_rng(seed)
    sample = frame[np.sort(rng.choice(frame.height, size=min(n_cases, frame.height), replace=False)).tolist()]
    rows = []
    for f, direction in directions.items():
        values = train[f].drop_nulls().cast(pl.Float64)
        if values.n_unique() < 2:
            continue
        grid = np.unique(np.quantile(values.to_numpy(), np.linspace(0, 1, grid_points)))
        if len(grid) < 2:
            continue
        dtype = frame.schema[f]
        expanded = sample.select(pl.exclude(f)).join(
            pl.DataFrame({f: pl.Series(grid).cast(dtype)}), how="cross").select(frame.columns)
        pd_ = predict(expanded).reshape(sample.height, len(grid))
        steps = np.diff(pd_, axis=1) * direction       # must be >= 0 along the declared direction
        bad = (steps < -ICE_TOLERANCE).any(axis=1)
        material = (steps < -MATERIAL_STEP).any(axis=1)
        rows.append({"feature": f, "direction": direction, "grid_points": len(grid), "curves": sample.height,
                     "violating_curves": int(bad.sum()), "material_curves": int(material.sum()),
                     "worst_step": float(-steps.min()) if bad.any() else 0.0})
    return pl.DataFrame(rows, schema={"feature": pl.String, "direction": pl.Int64, "grid_points": pl.Int64,
                                      "curves": pl.Int64, "violating_curves": pl.Int64, "material_curves": pl.Int64,
                                      "worst_step": pl.Float64})
