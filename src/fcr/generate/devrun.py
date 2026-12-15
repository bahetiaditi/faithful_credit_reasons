"""Shared setup for the letter-condition smoke runs (C20 onwards): the run, the production model, the explained
rejected applicants, the verifier context and the dev applicants, built exactly as smoke_c18/c19 build them."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from fcr.config import repo_root
from fcr.data.dataset import LEVELS
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.explain.pipeline import ExplainSet, attribute, prepare
from fcr.generate.letters import GenerationConfig
from fcr.models.guard import assert_no_test
from fcr.models.runs import Run
from fcr.models.suite import load_suite
from fcr.verify import verifier as V


@dataclass
class DevSetup:
    run: Run
    model: Any
    threshold: float
    es: ExplainSet
    ctx: V.Context
    gphi: np.ndarray
    rcfg: rec.RecourseConfig
    space: rec.Space
    feature_group: dict[str, str]
    synthetic: bool
    fitted_here: list[str]

    def case(self, i: int) -> V.Case:
        return V.Case.build(self.ctx, self.es.X[i], i, self.gphi[i])

    def score(self, M: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.booster.predict(M, raw_score=True), dtype=float)


def trim_levers(rcfg: rec.RecourseConfig, have: set[str]) -> list[rec.Lever]:
    kept = []
    for lv in rcfg.levers:
        if lv.kind == "set":
            keep = {c: v for c, v in lv.set.items() if c in have}
            if keep:
                kept.append(lv.model_copy(update={"set": keep}))
        elif lv.anchor in have:
            kept.append(lv.model_copy(update={"features": [c for c in lv.features if c in have]}))
    return kept


def registry_groups(gmap: grp.GroupMap) -> dict[str, str]:
    """feature -> reason group for every feature the committed registry keeps."""
    path = repo_root() / "results" / "c07" / "feature_registry.csv"
    if not path.is_file():
        return {}
    with path.open() as fh:
        rows = {r["feature"]: r for r in csv.DictReader(fh) if r["status"] == "kept"}
    a = grp.assign(gmap, list(rows), rows, fallback="application_details")
    return dict(zip(a.features, a.feature_group))


def build(run: Run, cfg: Any, train: pl.DataFrame | None = None, explained: pl.DataFrame | None = None) -> DevSetup:
    """By default the rejected validation applicants explained against R-approved from run.train (C19-C22). C24 passes
    the sample's training rows and test-week rows, ordered by case id, exactly as fcr.eval.llm_set.explain_sample
    explains them when it draws the frozen set."""
    for frame in (run.train, run.validation):
        assert_no_test(frame, cfg)
    train = run.train if train is None else train
    explained = run.validation if explained is None else explained
    features = run.table.features
    synthetic = run.label.startswith("SYNTHETIC")
    gmap = grp.GroupMap.load()
    rcfg = rec.RecourseConfig.load()
    categorical = {f for f in features if run.registry[f]["kind"] == "category"}
    levels = json.loads((run.directory / LEVELS).read_text())
    suite = load_suite(run, features, categorical, levels)
    model = suite.production
    thr = model.threshold.raw_threshold
    assignment = grp.assign(gmap, features, run.registry, fallback="application_details" if synthetic else None)
    if synthetic:
        rcfg = rcfg.model_copy(update={"levers": trim_levers(rcfg, set(features))})
    es = attribute(prepare(model, train, explained, cfg), model, names=("approved_near_threshold",))

    def score(M: np.ndarray) -> np.ndarray:
        return np.asarray(model.booster.predict(M, raw_score=True), dtype=float)

    approved = train.filter(pl.Series(es.raw_train < thr))
    sp = rec.build_space(rcfg, features, [r.model_dump() for r in cfg.features.ratios], es.X,
                         rec.lever_targets(rcfg, approved))
    numeric = np.array([f not in categorical for f in features])
    ctx = V.Context(gmap, assignment, numeric, score, thr, V.VerifierConfig.load(), sp, rcfg.grid_points)
    gphi = grp.group_attributions(es.phis["approved_near_threshold"], assignment)
    fg = registry_groups(gmap) | dict(zip(assignment.features, assignment.feature_group))
    return DevSetup(run, model, thr, es, ctx, gphi, rcfg, sp, fg, synthetic, list(suite.fitted_here))


def dev_pick(n_rows: int, gcfg: GenerationConfig) -> list[int]:
    """The C19 dev applicants: the same seeded draw, so conditions are compared on the same people."""
    rng = np.random.default_rng(gcfg.dev_seed)
    return sorted(rng.choice(n_rows, size=min(gcfg.dev_applicants, n_rows), replace=False).tolist())
