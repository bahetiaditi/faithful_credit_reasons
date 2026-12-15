"""C25: the metrics, intervals and decision rules of Sections 7.2, 7.3 and 7.5, computed from the C24 records.

Pure functions over per-letter rows (one row per applicant and condition), so every number can be tested on small
hand-built cases. Intervals are 95% percentile bootstraps with 1,000 resamples over applicants (Section 7.5); a
comparison between conditions resamples applicants once for both, so it is paired. McNemar's test is exact
(two-sided binomial on the discordant pairs).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

B, SEED, ALPHA = 1000, 20, 0.05

RECOURSE_REASONS = [            # (category, pattern in the verifier's detail), first match wins
    ("not a lever (generic advice)", r"is not a recourse lever"),
    ("lever does not apply", r"does not apply to this applicant"),
    ("changes an immutable group", r"changes immutable groups"),
    ("wrong direction", r"not a change in the lever's direction"),
    ("beyond the approved bounds", r"beyond the approved population's bound"),
    ("no amount, nothing in bounds flips", r"no amount stated, and no change"),
    ("stated amount does not flip", r"re-scored .* is not below the threshold"),
]
DIRECTION_REASONS = [
    ("unverifiable (score flat, no declared direction)", r"cannot be verified"),
    ("contradicted by the map", r"declared direction is the opposite"),
    ("contradicted by the model", r"raises the score|opposite|contradict"),
]


def categorise(detail: str, table: list[tuple[str, str]]) -> str:
    for name, pattern in table:
        if re.search(pattern, detail):
            return name
    return "other"


def bootstrap(values: np.ndarray, stat=np.mean, b: int = B, seed: int = SEED) -> tuple[float, float, float]:
    """(estimate, low, high) over resamples of the rows (applicants)."""
    v = np.asarray(values, dtype=float)
    est = float(stat(v)) if len(v) else float("nan")
    if len(v) == 0:
        return est, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(b, len(v)))
    boots = np.array([stat(v[i]) for i in idx])
    lo, hi = np.nanpercentile(boots, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return est, float(lo), float(hi)


def paired_difference(a: np.ndarray, b_: np.ndarray, b: int = B, seed: int = SEED) -> tuple[float, float, float]:
    """mean(a) - mean(b) with applicants resampled once for both (a and b aligned by applicant)."""
    a, b_ = np.asarray(a, float), np.asarray(b_, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(b, len(a)))
    boots = a[idx].mean(axis=1) - b_[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(a.mean() - b_.mean()), float(lo), float(hi)


def mcnemar(a: np.ndarray, b_: np.ndarray) -> dict:
    """Exact McNemar on paired pass/fail: discordant counts and the two-sided binomial p-value."""
    a, b_ = np.asarray(a, bool), np.asarray(b_, bool)
    n10, n01 = int((a & ~b_).sum()), int((~a & b_).sum())
    n = n10 + n01
    if n == 0:
        return {"a_only": n10, "b_only": n01, "p": 1.0}
    k = min(n10, n01)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"a_only": n10, "b_only": n01, "p": p}


@dataclass
class LetterFacts:
    """What the metrics need from one judged letter (built by smoke_c25 from the records and a re-verification)."""
    passed: bool
    modes: list[str]
    named_groups: list[str]          # distinct reason groups the letter names (factor and rank claims)
    fabricated_groups: list[str]     # of those, the ones the verifier marked as fabrication
    omitted_reasons: int             # true nameable reasons not named
    true_reasons: int                # size of the true nameable adverse set
    states_main: bool                # the letter names a reason as the main (rank 1) one
    main_correct: bool
    recourse_claims: int
    recourse_valid: int              # recourse claims with no failure
    recourse_failures: list[str]     # categories of failing recourse claims
    direction_failures: list[str]    # categories of sign errors


def reason_scores(f: LetterFacts) -> tuple[float | None, float | None]:
    """(precision, recall) of the named reasons against the true nameable adverse set."""
    prec = None if not f.named_groups else 1 - len(f.fabricated_groups) / len(f.named_groups)
    rec_ = None if not f.true_reasons else (f.true_reasons - f.omitted_reasons) / f.true_reasons
    return prec, rec_


def decide_claim1(e0: tuple, e2: tuple) -> str:
    """Claim 1: E0 at least 20 points below E2 with non-overlapping intervals; falsified if E0 >= 90%."""
    if e0[0] >= 0.90:
        return "falsified"
    if e2[0] - e0[0] >= 0.20 and e0[2] < e2[1]:
        return "supported"
    return "inconclusive"


def decide_claim1b(miss_rate: float | None, kappa: float | None) -> str:
    if kappa is not None and kappa >= 0.8:
        return "falsified"
    if miss_rate is not None and miss_rate >= 0.25:
        return "supported"
    return "inconclusive"


def decide_claim2(e2_pass: float, e3_pass: float, sign_errors: int, prohibited: int) -> str:
    if e2_pass < 0.90:
        return "falsified"
    if e2_pass >= 0.95 and e3_pass >= 0.95 and sign_errors == 0 and prohibited == 0:
        return "supported"
    return "inconclusive"
