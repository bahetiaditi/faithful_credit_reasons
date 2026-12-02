"""C15: the reason-group map covers the real model features exactly once, and adverse sets are right."""

import csv

import numpy as np
import pytest
from pydantic import ValidationError

from fcr.explain import groups as grp


@pytest.fixture(scope="module")
def real(repo_root):
    """The committed feature registry of the dataset the models were trained on (results/c07, a04a6f3)."""
    with (repo_root / "results/c07/feature_registry.csv").open() as fh:
        reg = {r["feature"]: r for r in csv.DictReader(fh)}
    kept = [f for f, r in reg.items() if r["status"] == "kept"]
    return grp.assign(grp.GroupMap.load(), kept, reg), reg


def test_every_model_feature_in_exactly_one_group_and_no_rule_unused(real):
    a, _ = real
    assert len(a.features) == 453
    assert a.unmatched == []
    assert a.dead_rules() == []
    assert a.membership().sum(axis=0).tolist() == [1.0] * len(a.features)


def test_group_count_and_no_empty_group(real):
    a, _ = real
    assert 15 <= len(a.group_ids) <= 30
    assert all(a.members(g) for g in a.group_ids)


def test_masked_features_are_named_only_by_reviewed_concept(real):
    """A masked value is never stated; a masked column reaches a nameable group only through an explicit concept
    rule (C15.2). Education and language stay unnamed."""
    a, reg = real
    assert grp.masked_named_without_concept(a, reg) == []
    assert set(a.members("masked_application")) == {"education_1103M", "education_1138M__mode",
                                                     "education_1138M__n_unique", "education_927M__applicant",
                                                     "language1_981M__applicant"}
    assert not a.map.group("masked_application").customer_nameable


def test_review_decisions_hold(real):
    a, reg = real
    gm = a.map
    assert a.members("income_type") == ["incometype_1044T__applicant"]
    assert gm.group("income_type").mutability == "immutable"            # the age proxy is never recourse (4.4)
    assert not gm.group("household_and_related_persons").customer_nameable
    assert "childnum_21L__max" in a.members("household_and_related_persons")
    assert "mobilephncnt_593L" in a.members("shared_contact_details")
    assert gm.group("shared_contact_details").mutability == "immutable"
    assert set(a.members("affordability")) == {"annuity_to_income__ratio", "credit_to_income__ratio",
                                                "debt_to_income__ratio"}
    assert "annuity_to_credit__ratio" in a.members("requested_credit")
    # C15.2 (independent review): record counts are extent, lender outputs are not the applicant's terms,
    # past debt is not current debt, historical arrears are not current arrears
    fg = dict(zip(a.features, a.feature_group))
    for f in a.features:
        if f.endswith("__count") and reg[f]["family"].startswith(("credit_bureau", "applprev")):
            assert fg[f] in ("credit_history", "previous_credit_with_lender"), f
    assert {"maxannuity_4075009A", "eir_270L"} <= set(a.members("offer_terms"))
    assert gm.group("offer_terms").mutability == "immutable"
    assert {"outstandingamount_354A__max", "totaloutstanddebtvalue_668A__max", "maxdebt4_972A"} <= set(a.members("credit_history"))
    assert set(a.members("current_arrears")) == {"debtoverdue_47A__max", "overdueamount_659A__max",
                                                  "totaldebtoverduevalue_178A__max"}
    assert gm.group("overdue_amounts").mutability == "immutable"
    assert "lastrejectreason_759M" in a.members("previous_rejections")
    assert "Late-payment rates" in gm.group("point_of_sale_risk").customer_label
    assert "dpdmax_757P__max" in a.members("payment_delays")
    assert "avgdpdtolclosure24_3658938P" in a.members("payment_delays")
    # C15 review corrections
    assert "equalitydataagreement_891L" in a.members("household_and_related_persons")
    assert "inittransactioncode_279L__mode" in a.members("previous_credit_with_lender")
    assert "inittransactioncode_186L" in a.members("requested_credit")
    assert "language1_981M__applicant" in a.members("masked_application")
    assert gm.group("repayment_track_record").direction is None
    for gid in ("existing_debt", "affordability", "requested_credit"):
        assert gm.group(gid).mutability == "mutable"


def test_no_protected_or_proxy_source_reaches_a_group(real, repo_root):
    from fcr.config import load_config
    cfg = load_config()
    blocked = set(cfg.protected.columns) | set(cfg.protected.proxy_columns)
    a, reg = real
    assert not [f for f in a.features if reg[f]["source"] in blocked]


def test_rule_semantics_first_match_wins():
    gm = grp.GroupMap.model_validate({
        "groups": [{"id": g, "customer_label": g, "analyst_label": g, "direction": None,
                    "mutability": "immutable", "customer_nameable": True} for g in ("a", "b")],
        "rules": [{"group": "a", "sources": "^x", "stats": ["max"]}, {"group": "b", "families": ["t"]}]})
    reg = {"x1__max": {"source": "x1", "stat": "max", "family": "t"},
           "x1__min": {"source": "x1", "stat": "min", "family": "t"},
           "y": {"source": "y", "stat": "value", "family": "u"}}
    a = grp.assign(gm, list(reg), reg)
    assert a.feature_group == ["a", "b", ""] and a.unmatched == ["y"]
    with pytest.raises(ValueError):
        grp.group_attributions(np.zeros((1, 3)), a)
    assert grp.assign(gm, list(reg), reg, fallback="b").feature_group[-1] == "b"


@pytest.mark.parametrize("bad", [
    {"rules": [{"group": "zzz", "sources": "x"}]},
    {"rules": [{"group": "a"}]},
])
def test_map_validation(bad):
    base = {"groups": [{"id": "a", "customer_label": "a", "analyst_label": "a", "direction": 1,
                        "mutability": "mutable", "customer_nameable": True}], "rules": []}
    with pytest.raises(ValidationError):
        grp.GroupMap.model_validate({**base, **bad})
    with pytest.raises(ValidationError):
        grp.GroupMap.model_validate({"groups": base["groups"] * 2, "rules": []})


def test_group_attributions_are_additive_and_adverse_sets_ranked(real):
    a, _ = real
    rng = np.random.default_rng(0)
    phi = rng.normal(scale=0.05, size=(50, len(a.features)))
    g = grp.group_attributions(phi, a)
    np.testing.assert_allclose(g.sum(axis=1), phi.sum(axis=1), atol=1e-12)
    sets = grp.adverse_sets(g, 4)
    for row, s in zip(g, sets):
        kept = s[s >= 0]
        assert list(row[kept]) == sorted(row[kept], reverse=True)
        assert (row[kept] > 0).all()
        if len(kept) < 4:
            assert (np.sort(row)[::-1][len(kept)] <= 0)


def test_adverse_set_padding_ties_and_allowed():
    g = np.array([[0.5, 0.5, -1.0, 0.2], [-0.1, -0.2, -0.3, -0.4], [0.0, 0.3, 0.0, 0.0]])
    assert grp.adverse_sets(g, 4).tolist() == [[0, 1, 3, -1], [-1, -1, -1, -1], [1, -1, -1, -1]]
    allowed = np.array([False, True, True, True])
    assert grp.adverse_sets(g, 2, allowed).tolist() == [[1, 3], [-1, -1], [1, -1]]


def test_summarise_and_compare(real):
    a, _ = real
    gm = a.map
    n = len(a.group_ids)
    gphi = np.zeros((2, n))
    idx = {g: i for i, g in enumerate(a.group_ids)}
    gphi[0, idx["payment_delays"]] = 1.0
    gphi[0, idx["masked_application"]] = 0.5
    gphi[1, idx["existing_debt"]] = 0.4
    rows, overall = grp.summarise(gphi, a, 4)
    by = {r["group"]: r for r in rows}
    assert by["payment_delays"]["first_reason_share"] == 0.5
    assert by["masked_application"]["in_adverse_set_share"] == 0.5
    assert by["masked_application"]["in_adverse_set_share_nameable"] == 0.0
    assert overall["adverse_set_has_non_nameable_share"] == 0.5
    assert overall["mean_top4_share_of_positive"] == pytest.approx(1.0)
    assert overall["mean_top4_share_of_positive_nameable"] == pytest.approx((1.0 / 1.5 + 1.0) / 2)
    assert overall["adverse_set_has_changeable_share"] == 0.5          # existing_debt yes, payment_delays no
    assert overall["adverse_set_size_counts"] == {"0": 0, "1": 2, "2": 0, "3": 0, "4": 0}
    same = grp.compare_sets(gphi, gphi, 4)
    assert same["first_reason_agreement"] == 1.0 and same["mean_top4_jaccard"] == 1.0
    assert gm.group("payment_delays").direction == 1
