"""C19: condition inputs, the extractor's parsing and matching, and the gold letters' labels."""

import json

import pytest

from fcr.config import load_config
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.generate import letters as L
from fcr.generate import prompts as P
from fcr.llm.cache import PromptCache
from fcr.llm.provider import LLMProvider, Role
from fcr.llm.rate_limit import ModelLimits, QuotaLedger
from fcr.verify import verifier as V
from fcr.verify.claims import Claim


@pytest.fixture(scope="module")
def gmap():
    return grp.GroupMap.load()


@pytest.mark.parametrize("which", ["gold_path", "holdout_path"])
def test_gold_letters_are_valid_and_sufficient(gmap, which):
    gcfg = L.GenerationConfig.load()
    gold = L.load_gold(getattr(gcfg, which))
    assert sum(len(g["claims"]) for g in gold) >= 20 and gcfg.gold_min_recall >= 0.9
    groups = {g.id for g in gmap.groups} | {"unknown"}
    levers = {lv.id for lv in rec.RecourseConfig.load().levers} | {"unknown"}
    types = set()
    for item in gold:
        shown = {s.feature for s in item["shown"]} | {"unknown"}
        for c in item["claims"]:
            types.add(c.type)
            assert c.group is None or c.group in groups, (item["id"], c)
            assert c.lever is None or c.lever in levers, (item["id"], c)
            assert c.feature is None or c.feature in shown, (item["id"], c)
    assert types == {"factor", "rank", "direction", "recourse", "quantity", "other_factors"}


def test_held_out_letters_are_new():
    gcfg = L.GenerationConfig.load()
    dev = {g["text"] for g in L.load_gold(gcfg.gold_path)}
    assert not dev & {g["text"] for g in L.load_gold(gcfg.holdout_path)}


def test_a_feature_id_given_as_a_group_becomes_its_group():
    obj = {"claims": [{"type": "factor", "group": "education_1103M"}]}
    claims, _, _, notes = L.parse_claims(obj, [], {"education_1103M": "masked_application"})
    assert claims[0].group == "masked_application" and "education_1103M" in notes[0]


def test_gold_letters_contain_no_hidden_labels():
    """A gold letter must not quote the claim JSON: the extractor has to read prose."""
    gcfg = L.GenerationConfig.load()
    for item in L.load_gold(gcfg.gold_path) + L.load_gold(gcfg.holdout_path):
        assert "_" not in item["text"].replace("a55475b1", "")


def test_e0_input_lists_values_with_definitions():
    shown = [L.ShownFeature("credamount_770A", "Loan amount requested", 45000.0),
             L.ShownFeature("education_1103M", "Education level", "a55475b1"),
             L.ShownFeature("days30_165L", "Queries in 30 days", None)]
    text = L.e0_input(shown)
    assert text.startswith(P.E0_HEADER)
    assert "- Loan amount requested [credamount_770A]: 45,000" in text
    assert "a55475b1" in text and "not recorded" in text and text.endswith("Decision: declined.")


def test_describe_feature_adds_the_aggregate_and_days():
    row = {"source": "dateofbirth_337D", "stat": "max", "source_suffix": "D"}
    assert L.describe_feature("x", row, {"dateofbirth_337D": "Birth date."}) == \
        "Birth date (largest value across records) (days)"
    assert L.describe_feature("credamount_770A", {"source": "credamount_770A", "stat": None}, {}) == "credamount_770A"


def test_e1_input_lists_the_reasons_largest_first_with_shares(gmap):
    text = L.e1_input(gmap, ["payment_delays", "existing_debt"], {"payment_delays": 0.6, "existing_debt": 0.2,
                                                                  "income": -0.1, "masked_application": 0.2}, True)
    lines = text.splitlines()
    assert lines[-3] == P.E1_OTHER
    assert "1. How late your payments" in text and "60% of the push" in text and "20% of the push" in text


def test_same_instructions_for_every_condition():
    gcfg = L.GenerationConfig.load()
    s0, u0 = L.letter_prompt("E0 input", gcfg)
    s1, u1 = L.letter_prompt("E1 input", gcfg)
    assert s0 == s1 and u0.replace("E0 input", "") == u1.replace("E1 input", "")


def test_extraction_prompt_has_every_group_lever_and_feature(gmap):
    levers = rec.RecourseConfig.load().levers
    _, user = L.extraction_prompt("LETTER", gmap, levers, [L.ShownFeature("credamount_770A", "Loan amount")])
    for g in gmap.groups:
        assert f"- {g.id}: " in user
    for lv in levers:
        assert f"- {lv.id}: " in user
    assert "- credamount_770A: Loan amount" in user and "<<<\nLETTER\n>>>" in user
    assert "{value}" not in user


def test_parse_claims_keeps_valid_items_and_reports_the_rest():
    levers = rec.RecourseConfig.load().levers
    obj = {"claims": [
        {"type": "rank", "group": "payment_delays", "rank": 1, "evidence": "mainly late payments"},
        {"type": "recourse", "lever": "smaller_loan", "value": "8,000"},
        {"type": "direction", "group": "existing_debt"},                  # missing direction
        {"type": "quantity", "feature": "x", "value": "a lot"},
        {"type": "factor", "group": "income", "direction": "unknown", "colour": "blue"},
        {"type": "opinion", "group": "income"},
        "not a claim"]}
    claims, evidence, rejected, notes = L.parse_claims(obj, levers)
    assert [c.type for c in claims] == ["rank", "recourse", "factor"]
    assert claims[1].value == 8000 and claims[1].wording == "point"
    assert evidence[0] == "mainly late payments"
    assert len(rejected) == 4 and any("dropped keys" in n for n in notes)


def test_parse_claims_repairs_the_live_extractor_shapes():
    """The shapes gpt-oss-20b produced in the first live C19 run, before the prompt listed the types."""
    levers = rec.RecourseConfig.load().levers
    obj = {"claims": [
        {"type": "reason", "group": "payment_delays", "rank": "main"},
        {"type": "reason", "group": "affordability", "direction": "too_high", "rank": "second", "lever": "unknown",
         "wording": "point", "feature": "unknown"},
        {"type": "reason", "group": "existing_debt"},
        {"type": "other_factors", "group": "unknown", "direction": "unknown", "rank": "unknown"},
        {"type": "recourse", "lever": "pause_applications", "value": 30}]}
    claims, _, rejected, notes = L.parse_claims(obj, levers)
    got = [(c.type, c.group, c.rank, c.direction) for c in claims]
    assert got == [("rank", "payment_delays", 1, None), ("direction", "affordability", None, "too_high"),
                   ("rank", "affordability", 2, None), ("factor", "existing_debt", None, None),
                   ("other_factors", None, None, None), ("recourse", None, None, None)]
    assert claims[-1].lever == "pause_applications" and claims[-1].value is None
    assert not rejected and len(notes) >= 6


def test_match_claims_is_one_to_one_with_value_tolerance():
    gold = [Claim(type="factor", group="income"), Claim(type="factor", group="income"),
            Claim(type="recourse", lever="smaller_loan", value=8000), Claim(type="quantity", feature="f", value=3)]
    pred = [Claim(type="factor", group="income"), Claim(type="recourse", lever="smaller_loan", value=8040),
            Claim(type="quantity", feature="f", value=4), Claim(type="factor", group="debt")]
    m, missed, spurious = L.match_claims(pred, gold)
    assert m == 2
    assert [c.type for c in missed] == ["factor", "quantity"]
    assert [c.type for c in spurious] == ["quantity", "factor"]


def _dump(c: Claim) -> dict:
    d = c.model_dump(exclude_none=True)
    if c.type != "recourse":
        d.pop("wording", None)
    return d


class _Echo:
    """Returns the gold labels for gold letters: the extractor pipeline end to end, without an API."""
    name = "fake"

    def __init__(self, gold):
        self.gold = {g["text"].strip(): g["claims"] for g in gold}
        self.calls = []

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        self.calls.append((spec.model, json_mode))
        letter = user.split("<<<", 1)[1].rsplit(">>>", 1)[0].strip()
        claims = [_dump(c) for c in self.gold[letter]]
        return "```json\n" + json.dumps({"claims": claims}) + "\n```", 100, 50


def test_extract_end_to_end_on_the_pinned_extraction_model(tmp_path):
    cfg = load_config()
    gold = L.load_gold()
    fake = _Echo(gold)
    limits = {m.model: ModelLimits() for chain in cfg.llm.roles.values() for m in chain}
    provider = LLMProvider(cfg.llm, backends={"groq": fake, "gemini": fake, "deepinfra": fake},
                           ledger=QuotaLedger(tmp_path / "l.json", limits), cache=PromptCache(tmp_path, enabled=False))
    levers = rec.RecourseConfig.load().levers
    for item in gold:
        ex = L.extract(provider, item["text"], grp.GroupMap.load(), levers, item["shown"])
        assert L.match_claims(ex.letter.claims, item["claims"])[0] == len(item["claims"])
    assert {m for m, _ in fake.calls} == {cfg.llm.pin["extraction"]} and all(j for _, j in fake.calls)


def test_pinned_generation_and_grader_are_different_families():
    pin = load_config().llm.pin
    assert pin["generation"] and pin["extraction"] and pin["grader"]
    assert pin["generation"].split("/")[0] != pin["grader"].split("/")[0]


def test_unknown_sentinels(world_ctx):
    """The extractor's 'unknown' sentinels map onto the verifier's modes."""
    from fcr.verify.claims import Letter
    ctx, case = world_ctx
    base = [Claim(type="rank", group="requested_credit", rank=1), Claim(type="factor", group="existing_debt"),
            Claim(type="factor", group="payment_delays"), Claim(type="factor", group="recent_enquiries"),
            Claim(type="other_factors")]
    assert V.verify(Letter(text="x", claims=base + [Claim(type="factor", group="unknown")]), case, ctx).modes == ["fabrication"]
    assert V.verify(Letter(text="x", claims=base + [Claim(type="recourse", lever="unknown")]), case, ctx).modes == \
        ["infeasible_recourse"]
    assert V.verify(Letter(text="x 3", claims=base + [Claim(type="quantity", feature="unknown", value=3)]), case,
                    ctx).modes == ["invented_specificity"]


@pytest.fixture(scope="module")
def world_ctx():
    """The hand-built applicant and model of test_verifier.py."""
    import numpy as np
    import test_verifier as T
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
    return ctx, V.Case.build(ctx, T.X[0], 0, gphi)


def test_evidence_rules_fix_bound_wording_and_drop_inferred_directions():
    levers = rec.RecourseConfig.load().levers
    obj = {"claims": [
        {"type": "recourse", "lever": "smaller_loan", "value": 18000, "wording": "point",
         "evidence": "A request under 18,000 would likely be approved"},
        {"type": "recourse", "lever": "document_more_income", "value": 60000, "evidence": "income of at least 60,000"},
        {"type": "recourse", "lever": "smaller_loan", "value": 8000, "evidence": "Applying for 8,000 instead"},
        {"type": "direction", "group": "income", "direction": "too_low", "evidence": "The primary reason is your income"},
        {"type": "direction", "group": "income", "direction": "too_low", "evidence": "your income was too low"}]}
    claims, _, _, notes = L.parse_claims(obj, levers)
    assert [c.wording for c in claims if c.type == "recourse"] == ["range", "range", "point"]
    assert len([c for c in claims if c.type == "direction"]) == 1
    assert sum("dropped" in n for n in notes) == 1 and sum("-> range" in n for n in notes) == 2


class _Seq:
    """Replies in order, whatever the prompt."""
    name = "fake"

    def __init__(self, replies):
        self.replies, self.prompts, self.models = list(replies), [], []

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        self.prompts.append(user)
        self.models.append(spec.model)
        return self.replies.pop(0), 100, 20


def _provider(tmp_path, replies, fallback=True):
    cfg = load_config()
    if not fallback:
        cfg = cfg.model_copy(update={"llm": cfg.llm.model_copy(update={"pin_fallback": {}})})
    fake = _Seq(replies)
    limits = {m.model: ModelLimits() for chain in cfg.llm.roles.values() for m in chain}
    p = LLMProvider(cfg.llm, backends={"groq": fake, "gemini": fake, "deepinfra": fake},
                    ledger=QuotaLedger(tmp_path / "l.json", limits), cache=PromptCache(tmp_path, enabled=False))
    return p, fake


LONG = ("We cannot approve your application. The main reason is how late your payments have been on your past and "
        "current credit, and the amount of debt you currently owe also counted against you.")


def test_an_unusable_extraction_is_re_asked_once(tmp_path, gmap):
    good = json.dumps({"claims": [{"type": "rank", "group": "payment_delays", "rank": 1}]})
    for first in ("-1", '{"claims": []}', '{"claims": [-1, -1]}'):
        provider, fake = _provider(tmp_path, [first, good])
        ex = L.extract(provider, LONG, gmap, rec.RecourseConfig.load().levers, [])
        assert ex.retried and [c.group for c in ex.letter.claims] == ["payment_delays"]
        assert "Your previous reply was not usable" in fake.prompts[1]


def test_an_extraction_unusable_twice_is_not_extracted(tmp_path, gmap):
    from fcr.llm.structured import StructuredOutputError
    provider, _ = _provider(tmp_path, ["-1", "-1", "-1"], fallback=False)
    with pytest.raises(StructuredOutputError):
        L.extract(provider, LONG, gmap, rec.RecourseConfig.load().levers, [])


def test_a_letter_the_pinned_extractor_cannot_read_goes_to_the_fallback_and_is_marked(tmp_path, gmap):
    good = json.dumps({"claims": [{"type": "rank", "group": "payment_delays", "rank": 1}]})
    provider, fake = _provider(tmp_path, ["-1", "-1", "-1", good])
    pinned, backup = provider.chains[Role.EXTRACTION][0].model, provider.fallback_model(Role.EXTRACTION)
    ex = L.extract(provider, LONG, gmap, rec.RecourseConfig.load().levers, [])
    assert fake.models == [pinned] * 3 + [backup] and backup != pinned
    assert ex.fallback and ex.retried and [c.group for c in ex.letter.claims] == ["payment_delays"]
    assert any(n.startswith("re-asked: read by the fallback extractor") for n in ex.normalised)


def test_a_letter_neither_extractor_can_read_is_not_extracted(tmp_path, gmap):
    from fcr.llm.structured import StructuredOutputError
    provider, fake = _provider(tmp_path, ["-1"] * 6)
    with pytest.raises(StructuredOutputError):
        L.extract(provider, LONG, gmap, rec.RecourseConfig.load().levers, [])
    assert len(fake.models) == 6


def test_a_readable_letter_never_reaches_the_fallback(tmp_path, gmap):
    good = json.dumps({"claims": [{"type": "rank", "group": "payment_delays", "rank": 1}]})
    provider, fake = _provider(tmp_path, [good])
    ex = L.extract(provider, LONG, gmap, rec.RecourseConfig.load().levers, [])
    assert not ex.fallback and fake.models == [provider.chains[Role.EXTRACTION][0].model]


def test_a_short_letter_may_make_no_claims(tmp_path, gmap):
    provider, _ = _provider(tmp_path, ['{"claims": []}'])
    ex = L.extract(provider, "We cannot approve your application.", gmap, rec.RecourseConfig.load().levers, [])
    assert not ex.retried and ex.letter.claims == []


def test_a_third_try_runs_warm_when_two_replies_are_unusable(tmp_path, gmap):
    good = json.dumps({"claims": [{"type": "rank", "group": "payment_delays", "rank": 1}]})
    provider, fake = _provider(tmp_path, ["-1", "-1", good])
    ex = L.extract(provider, LONG, gmap, rec.RecourseConfig.load().levers, [])
    assert [c.group for c in ex.letter.claims] == ["payment_delays"]
    assert any("temperature" in n for n in ex.normalised)
