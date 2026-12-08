"""C22: the LLM-grader baseline: its input table, its parsed answer, re-asking, and agreement with the verifier."""

import json

import numpy as np
import pytest

from fcr.llm.structured import StructuredOutputError
from fcr.verify import grader as GR
from fcr.verify import verifier as V


@pytest.fixture(scope="module")
def gcfg():
    return GR.GraderConfig.load()


def _world():
    import test_verifier as T
    from fcr.explain import groups as grp
    from fcr.explain import recourse as rec
    gmap = grp.GroupMap.model_validate({
        "groups": [{"id": g, "customer_label": lab, "analyst_label": g, "direction": d, "mutability": m,
                    "customer_nameable": n} for g, lab, d, m, n, _ in T.GROUPS],
        "rules": [{"group": g, "features": f} for g, *_, f in T.GROUPS]})
    a = grp.assign(gmap, T.FEATS, {})
    cfg = rec.RecourseConfig(bounds={"low": 0.05, "high": 0.95}, grid_points=11, bisection_steps=7,
                             pair_grid_points=6, max_levers=2, levers=[T.LOAN, T.DEBT])
    sp = rec.build_space(cfg, T.FEATS, [], T.X, {"smaller_loan": 200.0, "pay_down_debt": 0.0})
    ctx = V.Context(gmap, a, np.ones(len(T.FEATS), dtype=bool), T.score, T.THRESHOLD, V.VerifierConfig.load(), sp)
    gphi = grp.group_attributions(T.X * T.COEF, a)[0]
    return ctx, V.Case.build(ctx, T.X[0], 0, gphi), T


def test_the_repo_config_matches_e0(gcfg):
    from fcr.generate.letters import GenerationConfig
    assert gcfg.features_shown == GenerationConfig.load().e0_features
    assert gcfg.min_graded_letters == 10


def test_the_table_marks_the_true_reasons_and_the_groups_that_may_not_be_named(gcfg):
    ctx, case, T = _world()
    feats = [GR.TableFeature(f, f"desc {f}", float(v), float(v * c), g)
             for f, v, c, g in zip(T.FEATS, T.X[0], T.COEF, ctx.assignment.feature_group)]
    table = GR.grader_table(ctx, case, feats, gcfg, 4, {"payment_delays": "your payments have been too late"})
    for n, g in enumerate(case.named, 1):
        label = ctx.gmap.group(g).customer_label
        assert f"{label} ({g})" in table and f"TRUE REASON {n}" in table.split(label, 1)[1].split("\n")[0]
    masked_line = next(line for line in table.splitlines() if "(masked_application)" in line)
    assert "may not be named" in masked_line and "TRUE REASON" not in masked_line
    assert 'supported direction: "your payments have been too late"' in table
    assert "[delays, group payment_delays]: 2; contribution +0.900" in table
    system, user = GR.grader_prompt(table, "Dear applicant ...")
    assert "<<<\nDear applicant ...\n>>>" in user and all(f"- {m}:" in user for m in V.MODES)


def test_a_grade_is_parsed_with_both_verdicts(gcfg):
    g = GR.parse_grade({"accuracy": 4, "completeness": 3, "verdict": "Pass",
                        "problems": [{"mode": "Sign error", "quote": "too low"}, {"mode": "tone", "quote": "x"}]}, gcfg)
    assert g.passed and not g.secondary_passed
    assert g.modes == ["sign_error"] and g.unknown_modes == ["tone"]
    assert GR.parse_grade({"accuracy": 4, "completeness": 4, "verdict": "fail"}, gcfg).secondary_passed


@pytest.mark.parametrize("bad", [[], {"accuracy": 6, "completeness": 4, "verdict": "pass"},
                                 {"accuracy": "high", "completeness": 4, "verdict": "pass"},
                                 {"accuracy": 4, "completeness": 4, "verdict": "maybe"},
                                 {"accuracy": 4, "completeness": 4, "verdict": "pass", "problems": ["x"]}])
def test_an_unusable_grade_is_rejected(gcfg, bad):
    with pytest.raises(ValueError):
        GR.parse_grade(bad, gcfg)


def _provider(tmp_path, replies):
    import test_grounded as TG
    return TG.provider_with(tmp_path, replies)


def test_an_unusable_grade_is_re_asked_once_then_not_graded(tmp_path, gcfg):
    good = {"accuracy": 2, "completeness": 5, "verdict": "fail",
            "problems": [{"mode": "fabrication", "quote": "your age"}]}
    p, fake = _provider(tmp_path, [{"accuracy": 9, "completeness": 1, "verdict": "pass"}, good])
    g = GR.grade(p, "TABLE", "LETTER", gcfg)
    assert g.retried and not g.passed and g.modes == ["fabrication"]
    assert "could not be used" in fake.prompts[1]
    p, _ = _provider(tmp_path, [{"accuracy": 9, "completeness": 1, "verdict": "pass"}] * 2)
    with pytest.raises(StructuredOutputError):
        GR.grade(p, "TABLE", "LETTER", gcfg)


def test_the_grader_runs_on_the_grader_model(tmp_path, gcfg):
    p, _ = _provider(tmp_path, [json.dumps({"accuracy": 5, "completeness": 5, "verdict": "pass"})])
    g = GR.grade(p, "TABLE", "LETTER", gcfg)
    assert g.passed and g.response.model == p.chains[GR.Role.GRADER][0].model


def test_kappa_and_agreement():
    assert GR.cohen_kappa([True, False, True, False], [True, False, True, False]) == pytest.approx(1.0)
    assert GR.cohen_kappa([True, True, False, False], [True, False, True, False]) == pytest.approx(0.0)
    assert GR.cohen_kappa([True, True], [True, True]) is None
    a = GR.agreement(grader_pass=[True, True, False, False, True], verifier_pass=[False, True, False, True, False])
    assert (a["missed"], a["false_alarms"], a["both_fail"], a["both_pass"]) == (2, 1, 1, 1)
    assert a["miss_rate"] == pytest.approx(2 / 3) and a["false_alarm_rate"] == pytest.approx(1 / 2)


def test_mode_detection_counts_letters_where_the_grader_named_the_verifiers_mode():
    d = GR.mode_detection([["omission", "sign_error"], ["omission"], []],
                          [["omission"], ["fabrication"], ["omission"]])
    assert d == {"omission": {"verifier": 2, "grader_named": 1}, "sign_error": {"verifier": 1, "grader_named": 0}}


def test_gemini_is_paid_tier_only(monkeypatch):
    from fcr.config import load_config
    from fcr.llm.provider import GeminiBackend, ProviderError
    assert load_config().llm.gemini_paid_tier_required
    monkeypatch.setenv("GEMINI_PAID_TIER", "")
    with pytest.raises(ProviderError, match="billing"):
        GeminiBackend(api_key="unused", require_paid=True)
