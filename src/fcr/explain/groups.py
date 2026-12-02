"""Reason groups and the true adverse set (C15, Sections 3.1 and 6.2).

A reason is a group of features, never a raw feature: C14 found a median of about 200
features pushing each rejected applicant toward default, with the top four carrying only
21% of the push, so feature-level reasons would describe a fifth of the decision.

    map               configs/reason_groups.yaml: groups with labels, direction, mutability and a
                      customer-nameable flag, plus ordered rules; every model feature matches exactly
                      one group (first rule wins), and the build fails on any leftover feature
    group attribution the sum of the members' attributions, so groups stay additive:
                      group attributions + base value = the raw log-odds
    true adverse set  the top k <= 4 groups with positive attribution, ranked by size (Section 3.1).
                      Two versions: over all groups (the ground truth), and over nameable groups only
                      (what a letter can say); the attribution in non-nameable groups is reported, not hidden
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fcr.config import repo_root

MAP_PATH = "configs/reason_groups.yaml"


class Group(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    customer_label: str
    analyst_label: str
    direction: Literal[-1, 1] | None
    mutability: Literal["mutable", "partly_mutable", "immutable"]
    customer_nameable: bool


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    group: str
    features: list[str] | None = None
    sources: str | None = None
    families: list[str] | None = None
    suffix: list[str] | None = None
    stats: list[str] | None = None

    @model_validator(mode="after")
    def _not_empty(self) -> Rule:
        if not any(v is not None for v in (self.features, self.sources, self.families, self.suffix, self.stats)):
            raise ValueError(f"a rule for {self.group!r} sets no condition and would match everything")
        return self

    def matches(self, feature: str, row: dict) -> bool:
        if self.features is not None and feature not in self.features:
            return False
        if self.sources is not None and not re.search(self.sources, row.get("source") or ""):
            return False
        if self.families is not None and row.get("family") not in self.families:
            return False
        if self.suffix is not None and (row.get("source_suffix") or "") not in self.suffix:
            return False
        if self.stats is not None and row.get("stat") not in self.stats:
            return False
        return True


class GroupMap(BaseModel):
    model_config = ConfigDict(extra="forbid")
    groups: list[Group]
    rules: list[Rule]

    @model_validator(mode="after")
    def _consistent(self) -> GroupMap:
        ids = [g.id for g in self.groups]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate group ids")
        unknown = {r.group for r in self.rules} - set(ids)
        if unknown:
            raise ValueError(f"rules name unknown groups: {sorted(unknown)}")
        return self

    @classmethod
    def load(cls, path: str | Path | None = None) -> GroupMap:
        path = Path(path) if path else repo_root() / MAP_PATH
        return cls.model_validate(yaml.safe_load(path.read_text()))

    def group(self, gid: str) -> Group:
        return next(g for g in self.groups if g.id == gid)


@dataclass
class Assignment:
    """Which group each model feature belongs to, as arrays aligned with the feature order."""
    map: GroupMap
    features: list[str]
    feature_group: list[str]          # group id per feature
    rule_index: list[int]             # which rule matched, per feature
    unmatched: list[str]

    @property
    def group_ids(self) -> list[str]:
        return [g.id for g in self.map.groups]

    def membership(self) -> np.ndarray:
        """(n_groups, n_features) 0/1 matrix in group order; phi @ M.T gives group attributions."""
        idx = {g: i for i, g in enumerate(self.group_ids)}
        M = np.zeros((len(idx), len(self.features)))
        for j, g in enumerate(self.feature_group):
            M[idx[g], j] = 1.0
        return M

    def members(self, gid: str) -> list[str]:
        return [f for f, g in zip(self.features, self.feature_group) if g == gid]

    def dead_rules(self) -> list[int]:
        used = set(self.rule_index)
        return [i for i in range(len(self.map.rules)) if i not in used]


def assign(gmap: GroupMap, features: list[str], registry: dict[str, dict],
           fallback: str | None = None) -> Assignment:
    """First matching rule per feature. `fallback` (synthetic fixtures only, whose invented columns no real
    rule names) receives what matches nothing; those features are still listed in `unmatched`."""
    groups, rules, unmatched = [], [], []
    for f in features:
        row = registry.get(f, {})
        hit = next((i for i, r in enumerate(gmap.rules) if r.matches(f, row)), None)
        if hit is None:
            unmatched.append(f)
            groups.append(fallback or "")
            rules.append(-1)
        else:
            groups.append(gmap.rules[hit].group)
            rules.append(hit)
    return Assignment(gmap, list(features), groups, rules, unmatched)


def masked_named_without_concept(assignment: Assignment, registry: dict[str, dict]) -> list[str]:
    """Masked (M) features that reach a nameable group by any rule other than an explicit masked-concept rule
    (suffix [M] and a `sources` pattern). Such a feature's concept was never reviewed, so it must stay unnamed."""
    bad = []
    for f, g, ri in zip(assignment.features, assignment.feature_group, assignment.rule_index):
        if (registry.get(f, {}).get("source_suffix") or "") != "M" or not g:
            continue
        if not assignment.map.group(g).customer_nameable:
            continue
        rule = assignment.map.rules[ri] if ri >= 0 else None
        if rule is None or rule.suffix != ["M"] or not rule.sources:
            bad.append(f)
    return bad


def group_attributions(phi: np.ndarray, assignment: Assignment) -> np.ndarray:
    """(n, n_groups): each group's attribution is the sum of its members'."""
    if "" in assignment.feature_group:
        raise ValueError(f"{len(assignment.unmatched)} features belong to no group: {assignment.unmatched[:5]}")
    return phi @ assignment.membership().T


def adverse_sets(gphi: np.ndarray, k: int, allowed: np.ndarray | None = None) -> np.ndarray:
    """(n, k) group indices of the true adverse set, largest positive attribution first, -1 padded.

    `allowed` (bool per group) restricts the candidates, e.g. to customer-nameable groups. Ties break
    by group order, so the set is deterministic.
    """
    vals = gphi.copy()
    if allowed is not None:
        vals[:, ~allowed] = -np.inf
    order = np.argsort(-vals, axis=1, kind="stable")[:, :k]
    picked = np.take_along_axis(vals, order, axis=1)
    return np.where(picked > 0, order, -1)


def summarise(gphi: np.ndarray, assignment: Assignment, k: int) -> tuple[list[dict], dict]:
    """Aggregates for results/ (no applicant rows): per group and overall, for one reference.

    Per group: members, share of all positive group attribution, how often it is the first reason and
    in the adverse set (over all groups and over nameable groups). Overall: how much of the push the
    adverse set covers, how often a non-nameable group would have been a reason, and how often the
    adverse set holds something the applicant can change (recourse candidates for C16).
    """
    gm = assignment.map
    nameable = np.array([g.customer_nameable for g in gm.groups])
    changeable = np.array([g.mutability != "immutable" for g in gm.groups])
    sets_all = adverse_sets(gphi, k)
    sets_named = adverse_sets(gphi, k, nameable)
    pos = np.clip(gphi, 0, None)
    total = pos.sum(axis=1)
    ok = total > 0
    n = gphi.shape[0]

    def share_in(sets: np.ndarray, gi: int) -> float:
        return float((sets == gi).any(axis=1).mean())

    rows = []
    for gi, g in enumerate(gm.groups):
        rows.append({
            "group": g.id, "customer_label": g.customer_label, "members": len(assignment.members(g.id)),
            "mutability": g.mutability, "customer_nameable": g.customer_nameable,
            "mean_attribution": float(gphi[:, gi].mean()),
            "share_of_positive": float(pos[ok, gi].sum() / total[ok].sum()) if ok.any() else 0.0,
            "first_reason_share": float((sets_all[:, 0] == gi).mean()),
            "in_adverse_set_share": share_in(sets_all, gi),
            "first_reason_share_nameable": float((sets_named[:, 0] == gi).mean()),
            "in_adverse_set_share_nameable": share_in(sets_named, gi),
        })

    def covered(sets: np.ndarray) -> float:
        got = np.where(sets >= 0, np.take_along_axis(pos, np.maximum(sets, 0), axis=1), 0).sum(axis=1)
        return float((got[ok] / total[ok]).mean()) if ok.any() else 0.0

    size = (sets_named >= 0).sum(axis=1)
    overall = {
        "rows": n,
        f"mean_top{k}_share_of_positive": covered(sets_all),
        f"mean_top{k}_share_of_positive_nameable": covered(sets_named),
        "non_nameable_share_of_positive": float((pos[:, ~nameable].sum(axis=1)[ok] / total[ok]).mean()) if ok.any() else 0.0,
        "adverse_set_has_non_nameable_share": float((np.isin(sets_all, np.flatnonzero(~nameable))).any(axis=1).mean()),
        "first_reason_non_nameable_share": float(np.isin(sets_all[:, 0], np.flatnonzero(~nameable)).mean()),
        "adverse_set_size_counts": {str(s): int((size == s).sum()) for s in range(k + 1)},
        "adverse_set_has_changeable_share": float(np.isin(sets_named, np.flatnonzero(changeable)).any(axis=1).mean()),
        "first_reason_changeable_share": float(np.isin(sets_named[:, 0], np.flatnonzero(changeable)).mean()),
    }
    return rows, overall


def compare_sets(gphi_a: np.ndarray, gphi_b: np.ndarray, k: int, allowed: np.ndarray | None = None) -> dict:
    """Same applicants, two references: first-reason agreement and mean Jaccard of the adverse sets."""
    a, b = adverse_sets(gphi_a, k, allowed), adverse_sets(gphi_b, k, allowed)
    jac = []
    for ra, rb in zip(a, b):
        sa, sb = set(ra[ra >= 0].tolist()), set(rb[rb >= 0].tolist())
        jac.append(len(sa & sb) / len(sa | sb) if sa | sb else 1.0)
    jac = np.array(jac)
    return {"rows": int(gphi_a.shape[0]), "first_reason_agreement": float((a[:, 0] == b[:, 0]).mean()),
            f"mean_top{k}_jaccard": float(jac.mean()), f"top{k}_identical_share": float((jac == 1.0).mean())}
