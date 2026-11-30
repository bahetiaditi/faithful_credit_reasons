"""Stability, drift and fairness measurement (C12, Sections 5.4 and 5.5).

Everything here measures; nothing changes a model. `risk` is any score where
higher means riskier (raw log-odds or PD).
"""

from __future__ import annotations

import numpy as np
import polars as pl

PSI_EPS = 1e-4
PSI_BINS = 10
AIR_FLAG = 0.8              # the four-fifths rule
MIN_GROUP = 100             # groups smaller than this are reported but not judged
AGE_BANDS = [(0, 25, "under 25"), (25, 35, "25-34"), (35, 45, "35-44"), (45, 55, "45-54"),
             (55, 65, "55-64"), (65, 200, "65 and over")]


# --- weekly Gini ------------------------------------------------------------------

def weekly_gini(week: np.ndarray, y: np.ndarray, risk: np.ndarray) -> pl.DataFrame:
    """Gini (2 AUC - 1) per week; weeks without both outcomes are skipped."""
    from sklearn.metrics import roc_auc_score
    df = pl.DataFrame({"week": week, "y": y, "risk": risk})
    rows = []
    for (w,), g in df.group_by("week", maintain_order=False):
        yy = g["y"].to_numpy()
        if 0 < yy.sum() < len(yy):
            rows.append({"week": int(w), "cases": len(yy), "defaults": int(yy.sum()),
                         "gini": 2 * roc_auc_score(yy, g["risk"].to_numpy()) - 1})
    return pl.DataFrame(rows).sort("week")


def gini_trend(weekly: pl.DataFrame) -> dict[str, float]:
    """Slope of Gini per week and the standard deviation of residuals around that line, reported separately
    (the competition combined them into one score; a reviewer wants to see each)."""
    x, g = weekly["week"].to_numpy().astype(float), weekly["gini"].to_numpy()
    if len(x) < 3:
        return {"weeks": len(x), "mean_gini": float(np.mean(g)) if len(g) else float("nan"),
                "slope_per_week": float("nan"), "residual_sd": float("nan")}
    slope, intercept = np.polyfit(x, g, 1)
    resid = g - (slope * x + intercept)
    return {"weeks": len(x), "mean_gini": float(g.mean()), "min_gini": float(g.min()), "max_gini": float(g.max()),
            "slope_per_week": float(slope), "residual_sd": float(resid.std(ddof=2))}


# --- population stability --------------------------------------------------------

def _shares(codes: np.ndarray, n_bins: int) -> np.ndarray:
    counts = np.bincount(codes, minlength=n_bins).astype(float)
    return counts / max(counts.sum(), 1.0)


def psi(expected: pl.Series, actual: pl.Series, kind: str = "numeric", bins: int = PSI_BINS) -> float:
    """Population stability index of `actual` against `expected` (the training distribution).

    Numeric: bins at the expected quantiles, plus one bin for missing. Categorical:
    one bin per expected level, one for unseen levels, one for missing.
    PSI = sum (a - e) * ln(a / e) with shares floored at 1e-4.
    """
    if kind == "category":
        levels = expected.drop_nulls().cast(pl.String).unique().sort().to_list()
        index = {v: i for i, v in enumerate(levels)}

        def codes(s):
            v = s.cast(pl.String).to_list()
            return np.array([len(levels) + 1 if x is None else index.get(x, len(levels)) for x in v])
        n = len(levels) + 2
    else:
        e = expected.cast(pl.Float64).drop_nulls().to_numpy()
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)[1:-1])) if len(e) else np.array([])

        def codes(s):
            v = s.cast(pl.Float64).to_numpy()
            out = np.searchsorted(edges, v, side="right")
            out[np.isnan(v)] = len(edges) + 1
            return out
        n = len(edges) + 2
    pe = np.maximum(_shares(codes(expected), n), PSI_EPS)
    pa = np.maximum(_shares(codes(actual), n), PSI_EPS)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_band(value: float) -> str:
    return "stable" if value < 0.1 else "moderate shift" if value < 0.25 else "major shift"


# --- fairness slices ---------------------------------------------------------------

def age_band(age: pl.Expr) -> pl.Expr:
    expr = pl.lit("unknown")
    for lo, hi, label in reversed(AGE_BANDS):
        expr = pl.when((age >= lo) & (age < hi)).then(pl.lit(label)).otherwise(expr)
    return pl.when(age.is_null()).then(pl.lit("unknown")).otherwise(expr)


def slice_table(df: pl.DataFrame, attribute: str) -> pl.DataFrame:
    """Approval rate and adverse impact ratio per group of `attribute`.

    `df` needs: the attribute column, `approved` (bool), `target`, `pd`. The adverse
    impact ratio compares each group's approval rate with the most-approved group
    among those large enough to judge (n >= MIN_GROUP). Default rates and mean PD
    sit beside it, so a gap in approval can be read against a gap in observed risk.
    """
    g = (df.with_columns(pl.col(attribute).cast(pl.String).fill_null("unknown").alias("group"))
         .group_by("group").agg(
             pl.len().alias("cases"), pl.col("approved").mean().alias("approval_rate"),
             pl.col("target").mean().alias("default_rate"), pl.col("pd").mean().alias("mean_pd"),
             pl.col("target").filter(pl.col("approved")).mean().alias("approved_default_rate")))
    judged = g.filter(pl.col("cases") >= MIN_GROUP)
    best = judged["approval_rate"].max() if judged.height else None
    return (g.with_columns(
                ((pl.col("approval_rate") / best) if best else pl.lit(None)).cast(pl.Float64).alias("adverse_impact_ratio"),
                (pl.col("cases") >= MIN_GROUP).alias("judged"))
            .with_columns(((pl.col("adverse_impact_ratio") < AIR_FLAG) & pl.col("judged")).alias("below_four_fifths"),
                          pl.lit(attribute).alias("attribute"))
            .select("attribute", "group", "cases", "approval_rate", "adverse_impact_ratio", "below_four_fifths",
                    "judged", "default_rate", "approved_default_rate", "mean_pd")
            .sort("group"))
