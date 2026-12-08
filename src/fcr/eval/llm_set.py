"""The LLM evaluation set (Section 7.1, C23): 300 rejected test-week applicants, stratified by top-1 reason group,
and the hand-annotated subset, frozen before any letter is written.

Drawn from the test-week rows of the 50k local sample, so that C24 can write and verify their letters on the Mac
without any other applicant-level data leaving Kaggle. Their explanations are computed the way the Mac computes
them (explain_sample: references drawn from the sample's training rows, rows ordered by case id), so a run on Kaggle
and a run on the Mac draw the same applicants; the set is recorded in git by its fingerprint, not by its ids, and
each later run re-derives it and checks the fingerprint.

Stratum: the group with the largest positive attribution over all groups (the first reason before nameability,
so applicants whose main reason must be disclosed as "other information" are represented). Allocation is
proportional (largest remainder, ties by stratum name); within a stratum applicants are taken in the order of a
seeded hash of their case id, so the draw does not depend on row order. The hand-annotated subset is the first
`annotate_n` of the 300 by a second seeded hash: the same applicants in every condition, so annotations are paired.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from fcr.config import Config
from fcr.data.split import case_fingerprint
from fcr.explain import groups as grp
from fcr.explain.pipeline import ExplainSet, attribute, prepare

REFERENCE = "approved_near_threshold"


def explain_sample(model, sample_train: pl.DataFrame, sample_test: pl.DataFrame, cfg: Config,
                   assignment: grp.Assignment) -> tuple[ExplainSet, np.ndarray]:
    """Rejected test-week applicants of the sample, explained against R-approved drawn from the sample's training
    rows, both ordered by case id so every machine draws the same references. Returns the set and its group
    attributions (n, groups)."""
    es = prepare(model, sample_train.sort("case_id"), sample_test.sort("case_id"), cfg)
    es = attribute(es, model, names=(REFERENCE,))
    return es, grp.group_attributions(es.phis[REFERENCE], assignment)


def _rank(case_ids: pl.Series, salt: str) -> np.ndarray:
    keys = [hashlib.sha256(f"{salt}:{int(c)}".encode()).hexdigest() for c in case_ids.to_list()]
    return np.argsort(np.array(keys), kind="stable")


@dataclass
class LLMSet:
    case_ids: list[int]
    annotate_ids: list[int]
    population: dict[str, int]          # rejected sample test-week applicants per stratum
    drawn: dict[str, int]               # applicants drawn per stratum
    seed: int
    fingerprint: str = field(init=False)
    annotate_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        self.fingerprint = case_fingerprint(pl.Series(self.case_ids))
        self.annotate_fingerprint = case_fingerprint(pl.Series(self.annotate_ids)) if self.annotate_ids else ""

    def summary(self) -> dict:
        return {"size": len(self.case_ids), "fingerprint": self.fingerprint,
                "annotate_size": len(self.annotate_ids), "annotate_fingerprint": self.annotate_fingerprint,
                "seed": self.seed, "population": self.population, "drawn": self.drawn}


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Proportional allocation of n over strata, largest remainder, ties broken by stratum name."""
    total = sum(sizes.values())
    if n > total:
        raise ValueError(f"cannot draw {n} from {total}")
    names = sorted(sizes)
    quota = np.array([sizes[s] * n / total for s in names], dtype=float)
    take = np.floor(quota).astype(int)
    order = sorted(range(len(names)), key=lambda i: (-(quota[i] - take[i]), names[i]))
    for i in order[: n - int(take.sum())]:
        take[i] += 1
    return {s: int(t) for s, t in zip(names, take)}


def draw(case_ids: pl.Series, strata: list[str], n: int, annotate_n: int, seed: int) -> LLMSet:
    if len(case_ids) != len(strata):
        raise ValueError("one stratum per applicant")
    sizes: dict[str, int] = {}
    for s in strata:
        sizes[s] = sizes.get(s, 0) + 1
    take = allocate(sizes, n)
    order = _rank(case_ids, f"llm-set-{seed}")
    ids, got = [], {s: 0 for s in sizes}
    for i in order:
        s = strata[i]
        if got[s] < take[s]:
            got[s] += 1
            ids.append(int(case_ids[int(i)]))
    chosen = pl.Series(sorted(ids))
    annotate = sorted(int(chosen[int(i)]) for i in _rank(chosen, f"annotate-{seed}")[:annotate_n])
    return LLMSet(chosen.to_list(), annotate, dict(sorted(sizes.items())), {s: t for s, t in take.items() if t}, seed)


def strata_of(gphi: np.ndarray, group_ids: list[str]) -> list[str]:
    """The top-1 group over all groups (largest positive attribution); 'none' if nothing pushed toward default."""
    top = grp.adverse_sets(gphi, 1)[:, 0]
    return [group_ids[j] if j >= 0 else "none" for j in top]
