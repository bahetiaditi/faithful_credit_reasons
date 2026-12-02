"""Explanation stability (C17, Section 7.2; ablations M1-M3).

All comparisons are between two versions of the same applicant's reasons: the true adverse set (top 4 nameable
groups, as a letter states them) or, for M3, the top 4 raw features. Sets are -1 padded index arrays, as
fcr.explain.groups.adverse_sets and fcr.explain.summary.top_positive return them.

    seeds          the model refit with other seeds, everything else equal, against the production model
    perturbation   amount (A-suffix) features multiplied by 1 +/- `share`, each cell an independent random sign,
                   ratios rescaled by the factors their inputs moved; the model and reference stay fixed
    references     R-all against R-approved for the same model (M2)
"""

from __future__ import annotations

import numpy as np


def jaccard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row Jaccard of two -1 padded index sets (1.0 when both are empty)."""
    out = np.empty(a.shape[0])
    for i, (ra, rb) in enumerate(zip(a, b)):
        sa, sb = set(ra[ra >= 0].tolist()), set(rb[rb >= 0].tolist())
        u = sa | sb
        out[i] = len(sa & sb) / len(u) if u else 1.0
    return out


def compare(base: np.ndarray, other: np.ndarray) -> dict:
    j = jaccard(base, other)
    return {"jaccard": float(j.mean()), "first_agreement": float((base[:, 0] == other[:, 0]).mean()),
            "identical": float((j == 1.0).mean())}


def summarise(base: np.ndarray, others: list[np.ndarray]) -> dict:
    """Mean over the alternatives (seeds or draws) of each comparison, with the worst alternative's Jaccard."""
    rs = [compare(base, o) for o in others]
    return {"n": len(rs), "jaccard": float(np.mean([r["jaccard"] for r in rs])),
            "jaccard_min": float(min(r["jaccard"] for r in rs)),
            "first_agreement": float(np.mean([r["first_agreement"] for r in rs])),
            "identical": float(np.mean([r["identical"] for r in rs]))}


def perturb(X: np.ndarray, amount_cols: list[int], ratios: list[tuple[int, int | None, int | None]], share: float,
            rng: np.random.Generator) -> np.ndarray:
    """X with each amount cell scaled by 1 +/- share (random sign), and each ratio column rescaled by
    factor(numerator) / factor(denominator) for inputs that are model columns (None = not a model feature)."""
    out = X.copy()
    factor = np.ones_like(X)
    signs = rng.choice([-1.0, 1.0], size=(X.shape[0], len(amount_cols)))
    factor[:, amount_cols] = 1.0 + share * signs
    out[:, amount_cols] = X[:, amount_cols] * factor[:, amount_cols]
    for j, num, den in ratios:
        f = (factor[:, num] if num is not None else 1.0) / (factor[:, den] if den is not None else 1.0)
        out[:, j] = X[:, j] * f
    touched = sorted(set(amount_cols) | {j for j, _, _ in ratios})
    out[:, touched] = out[:, touched].astype(np.float32).astype(np.float64)
    return out


def verdict(effects: dict[str, float], support: float = 0.10, falsify: float = 0.05) -> str:
    """Section 7.3, claim 3: supported if any effect reaches `support` (10 points); falsified if none reaches
    `falsify` (5 points); otherwise inconclusive. Effects are absolute differences in shares."""
    vals = [abs(v) for v in effects.values() if v is not None and np.isfinite(v)]
    if any(v >= support for v in vals):
        return "supported"
    if vals and all(v < falsify for v in vals):
        return "falsified"
    return "inconclusive"
