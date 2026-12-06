"""C20: the E2 verify-and-regenerate loop on the hand-built applicant of test_verifier.py."""

import json

import numpy as np
import pytest

from fcr.config import load_config
from fcr.explain import groups as grp
from fcr.explain import recourse as rec
from fcr.generate import grounded as G
from fcr.generate.letters import GenerationConfig
from fcr.llm.cache import PromptCache
from fcr.llm.provider import LLMProvider
from fcr.llm.rate_limit import ModelLimits, QuotaLedger
from fcr.llm.tracer import TraceReader, Tracer
from fcr.verify import verifier as V
from fcr.verify.claims import Letter

GOOD = {"letter": "We cannot approve your application. The main reason is the amount and terms of the credit you "
                  "applied for. The amount of debt you currently owe, how late your payments have been and your "
                  "recent credit applications also counted. Other information in your credit file also contributed.",
        "claims": [{"type": "rank", "group": "requested_credit", "rank": 1}, {"type": "factor", "group": "existing_debt"},
                   {"type": "factor", "group": "payment_delays"}, {"type": "factor", "group": "recent_enquiries"},
                   {"type": "other_factors"}]}
FABRICATED = {**GOOD, "claims": GOOD["claims"] + [{"type": "factor", "group": "credit_history"}]}


@pytest.fixture(scope="module")
def world():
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


class Scripted:
    name = "fake"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, spec, system, user, temperature, max_output_tokens, json_mode):
        self.prompts.append(user)
        reply = self.replies.pop(0)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return text, 100, 50


def provider_with(tmp_path, replies):
    cfg = load_config()
    fake = Scripted(replies)
    limits = {m.model: ModelLimits() for chain in cfg.llm.roles.values() for m in chain}
    p = LLMProvider(cfg.llm, backends={"groq": fake, "gemini": fake, "deepinfra": fake},
                    ledger=QuotaLedger(tmp_path / "l.json", limits), cache=PromptCache(tmp_path / "c", enabled=False))
    return p, fake


def test_reasons_and_directions_offered_to_the_writer(world):
    ctx, case = world
    phrases = GenerationConfig.load().direction_phrases
    lines = G.reason_lines(ctx, case, phrases)
    assert [r.group for r in lines] == case.named
    dirs = {r.group: r.direction for r in lines}
    assert dirs["existing_debt"] == "too_high" and dirs["requested_credit"] == "too_high"
    # no words configured for a group: no direction offered, even where the verifier would support one
    assert all(r.direction is None for r in G.reason_lines(ctx, case, {}))
    # words for the other direction only: not offered
    assert {r.group: r.direction for r in G.reason_lines(ctx, case, {"existing_debt": {"too_low": "x"}})}[
        "existing_debt"] is None
    text = G.e2_input(lines, True)
    assert "1. [requested_credit]" in text
    assert 'you may say, in these words: "the amount of debt you currently owe is too high"' in text
    assert "cannot be described to the applicant" in text and "Offer no change" in text


def test_a_valid_first_reply_passes_without_regeneration(world, tmp_path):
    ctx, case = world
    provider, fake = provider_with(tmp_path, [GOOD])
    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {})
    assert o.first_pass and not o.fallback and o.regenerations == 0 and o.verdict.passed


def test_a_failed_reply_is_sent_back_with_the_verifiers_findings(world, tmp_path):
    ctx, case = world
    provider, fake = provider_with(tmp_path, [{"claims": []}, FABRICATED, GOOD])
    tracer = Tracer(tmp_path / "t")
    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {}, tracer=tracer)
    tracer.close()
    assert [a.passed for a in o.attempts] == [False, False, True] and not o.fallback
    assert o.attempts[0].modes == ["unparseable"] and o.attempts[1].modes == ["fabrication"]
    assert "credit_history is not in the applicant's true adverse set" in fake.prompts[2]
    assert "Your previous reply was" in fake.prompts[2] and "Your previous reply" not in fake.prompts[0]
    chosen = [e["payload"]["chosen"] for e in TraceReader.load(tracer.path).decisions("regenerate")]
    assert chosen == ["retry", "retry"]


def test_an_injected_failure_triggers_a_regeneration(world, tmp_path):
    ctx, case = world
    provider, _ = provider_with(tmp_path, [GOOD, GOOD])

    def inject(n, letter):
        return Letter(text=letter.text + " Your age was also considered.", claims=letter.claims) if n == 0 else None

    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {}, inject=inject)
    assert o.attempts[0].injected and o.attempts[0].modes == ["prohibited_attribute"]
    assert o.attempts[1].passed and not o.fallback


def test_the_template_is_sent_when_every_attempt_fails(world, tmp_path):
    ctx, case = world
    provider, _ = provider_with(tmp_path, [FABRICATED] * 3)
    tracer = Tracer(tmp_path / "t")
    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {}, tracer=tracer)
    tracer.close()
    assert o.fallback and len(o.attempts) == 3 and o.verdict.passed
    assert o.letter.text.startswith("Thank you for your application.")
    chosen = [e["payload"]["chosen"] for e in TraceReader.load(tracer.path).decisions("regenerate")]
    assert chosen == ["retry", "retry", "template_fallback"]


def test_text_claims_the_writer_left_out_fail_the_attempt(world, tmp_path):
    """C20.1: advice in the text but not in the declared claims is caught by the extractor and fed back."""
    from fcr.verify.claims import Claim
    ctx, case = world
    provider, fake = provider_with(tmp_path, [GOOD, GOOD])
    calls = []

    def extract(text):
        calls.append(text)
        claims = [Claim(**c) for c in GOOD["claims"]]
        if len(calls) == 1:   # first letter: the extractor also reads advice the writer did not declare
            claims.append(Claim(type="recourse", lever="unknown"))
        return Letter(text=text, claims=claims)

    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {}, extract=extract)
    a0 = o.attempts[0]
    assert not a0.passed and a0.declared_modes == [] and a0.extracted_modes == ["infeasible_recourse"]
    assert a0.undeclared == ["type=recourse, lever=unknown"]
    assert "makes a claim your claim list leaves out" in fake.prompts[1]
    assert "is read as the claim [type=recourse, lever=unknown], which fails: infeasible_recourse" in fake.prompts[1]
    assert o.attempts[1].passed and not o.fallback


def test_factor_and_rank_on_the_same_group_cover_each_other():
    from fcr.verify.claims import Claim
    read = [Claim(type="factor", group="income"), Claim(type="rank", group="debt", rank=1)]
    declared = [Claim(type="rank", group="income", rank=1), Claim(type="factor", group="debt")]
    assert G._undeclared(read, declared) == []


def test_an_unreadable_letter_is_judged_on_its_declared_claims_and_flagged(world, tmp_path):
    from fcr.llm.structured import StructuredOutputError
    ctx, case = world
    provider, _ = provider_with(tmp_path, [GOOD])

    def extract(text):
        raise StructuredOutputError("degenerate reply", "9" * 9000)

    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {}, extract=extract)
    assert o.attempts[0].passed and o.attempts[0].extraction_failed and not o.fallback


def test_a_degenerate_number_is_a_parse_failure_not_a_crash():
    from fcr.llm.structured import StructuredOutputError, extract_json
    with pytest.raises(StructuredOutputError):
        extract_json('{"claims": [{"type": "quantity", "value": ' + "9" * 9000 + "}]}")


def test_feedback_quotes_the_sentence_the_extractor_read(world, tmp_path):
    """C20.3: the writer is told which of its sentences failed, not the extractor's claim numbers."""
    from fcr.generate.letters import Extraction
    from fcr.verify.claims import Claim
    ctx, case = world
    provider, fake = provider_with(tmp_path, [GOOD, GOOD])
    n = []

    def extract(text):
        n.append(1)
        claims = [Claim(**c) for c in GOOD["claims"]]
        ev = ["main reason"] * len(claims)
        if len(n) == 1:
            claims.append(Claim(type="direction", group="existing_debt", direction="too_low"))
            ev.append("your debt is far too low")
        return Extraction(Letter(text=text, claims=claims), ev)

    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {}, extract=extract)
    assert not o.attempts[0].passed and o.attempts[1].passed
    assert 'the sentence "your debt is far too low" is read as the claim' in fake.prompts[1]
    assert 'the letter text ("your debt is far too low") makes a claim your claim list leaves out' in fake.prompts[1]


def test_the_extractor_is_told_what_each_direction_means():
    from fcr.generate.letters import extraction_prompt
    _, user = extraction_prompt("LETTER", grp.GroupMap.load(), rec.RecourseConfig.load().levers, [])
    assert '- recent_delinquency: too_low means "your most recent late or missed payment was too recent"' in user
    assert "Naming a" in user and "state no direction" in user


def test_e3_candidates_are_re_scored_sentences_labelled_tied_or_not(world):
    ctx, case = world
    t_loan = (350 / 1200 - 1) / (200 / 1200 - 1)
    cands = G.recourse_candidates(ctx, case, {"smaller_loan": t_loan, "pay_down_debt": 1.0, "missing": float("nan")})
    assert [c.lever for c in cands] == ["smaller_loan", "pay_down_debt"]
    assert all(c.tied for c in cands)
    assert cands[0].sentence == "Applying for 350 instead would likely change the outcome."
    for c in cands:
        assert V.check_recourse(ctx, case, c.claim)[0] is None
    lines = G.candidate_lines(cands)
    assert lines[0] == '- [smaller_loan, value 350] "Applying for 350 instead would likely change the outcome." ' \
                       '(acts on one of the reasons above)'
    text = G.e2_input(G.reason_lines(ctx, case), True, lines)
    assert "Changes that the model confirms" in text and "Offer no change" not in text


def test_e3_a_changed_amount_is_caught_and_regenerated(world, tmp_path):
    """The writer must give the amount exactly: 600 instead of 350 does not re-score below the threshold."""
    ctx, case = world
    bad = {"letter": GOOD["letter"] + " Applying for 600 instead would likely change the outcome.",
           "claims": GOOD["claims"] + [{"type": "recourse", "lever": "smaller_loan", "value": 600}]}
    good = {"letter": GOOD["letter"] + " Applying for 350 instead would likely change the outcome.",
            "claims": GOOD["claims"] + [{"type": "recourse", "lever": "smaller_loan", "value": 350}]}
    provider, fake = provider_with(tmp_path, [bad, good])
    t_loan = (350 / 1200 - 1) / (200 / 1200 - 1)
    cands = G.recourse_candidates(ctx, case, {"smaller_loan": t_loan})
    o = G.write_grounded(provider, ctx, case, GenerationConfig.load(), {}, recourse_lines=G.candidate_lines(cands),
                         template_recourse=(cands[0].lever, cands[0].t))
    assert o.attempts[0].modes == ["invalid_recourse"] and o.attempts[1].passed and not o.fallback
    assert "is not below the threshold" in fake.prompts[1]
