"""Aggregates of attribution matrices (C14): what goes into results/, never applicant rows.

Feature level only. Reasons are reason *groups* (C15), so these numbers describe the
raw material the groups will be built from: how concentrated the push toward default
is, how much of it sits in masked features that can never be named, and how much the
choice of reference population moves the top features.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def top_positive(phi: np.ndarray, k: int) -> np.ndarray:
    """(n, k) indices of each row's k largest positive attributions, -1 where fewer than k are positive."""
    order = np.argsort(-phi, axis=1, kind="stable")[:, :k]
    vals = np.take_along_axis(phi, order, axis=1)
    return np.where(vals > 0, order, -1)


def feature_table(phi: np.ndarray, features: list[str], masked: np.ndarray, k: int) -> pl.DataFrame:
    """Per feature: mean attribution, mean |attribution|, mean push toward default, share of rows where it
    is the first or among the top-k positive features."""
    top = top_positive(phi, k)
    n = phi.shape[0]
    first = np.bincount(top[:, 0][top[:, 0] >= 0], minlength=len(features)) / n
    flat = top[top >= 0]
    in_top = np.bincount(flat, minlength=len(features)) / n
    return pl.DataFrame({
        "feature": features, "masked": masked.astype(bool),
        "mean_phi": phi.mean(axis=0), "mean_abs_phi": np.abs(phi).mean(axis=0),
        "mean_positive_phi": np.clip(phi, 0, None).mean(axis=0),
        "first_share": first, f"top{k}_share": in_top,
    }).sort("mean_positive_phi", descending=True)


def concentration(phi: np.ndarray, masked: np.ndarray, k: int) -> dict:
    """How the push toward default is spread: share of each row's positive attribution held by its top k
    features, by masked features, and how often the first feature is masked."""
    pos = np.clip(phi, 0, None)
    total = pos.sum(axis=1)
    ok = total > 0
    topk = -np.sort(-pos, axis=1)[:, :k].sum(axis=1)
    first = np.argmax(phi, axis=1)
    n_pos = (phi > 0).sum(axis=1)
    return {
        "rows": int(phi.shape[0]),
        "rows_with_positive_attribution": int(ok.sum()),
        "median_positive_features": float(np.median(n_pos)),
        f"mean_top{k}_share_of_positive": float((topk[ok] / total[ok]).mean()) if ok.any() else None,
        "mean_masked_share_of_positive": float((pos[:, masked].sum(axis=1)[ok] / total[ok]).mean()) if ok.any() else None,
        "first_feature_masked_share": float(masked[first].mean()),
        "mean_sum_phi": float(phi.sum(axis=1).mean()),
        "min_sum_phi": float(phi.sum(axis=1).min()),
    }


def compare(phi_a: np.ndarray, phi_b: np.ndarray, k: int) -> dict:
    """Same applicants, two references: first-feature agreement and mean Jaccard of the top-k positive sets."""
    ta, tb = top_positive(phi_a, k), top_positive(phi_b, k)
    jac = []
    for ra, rb in zip(ta, tb):
        sa, sb = set(ra[ra >= 0].tolist()), set(rb[rb >= 0].tolist())
        union = sa | sb
        jac.append(len(sa & sb) / len(union) if union else 1.0)
    jac = np.array(jac)
    return {"rows": int(phi_a.shape[0]), "first_feature_agreement": float((ta[:, 0] == tb[:, 0]).mean()),
            f"mean_top{k}_jaccard": float(jac.mean()), f"top{k}_identical_share": float((jac == 1.0).mean())}
