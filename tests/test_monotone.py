"""C10: monotone directions (rules, data check, ICE verification) and the model store."""

import json

import numpy as np
import polars as pl
import pytest

from fcr.config import load_config
from fcr.models import gbm, monotone
from fcr.models.store import carry_forward, load_model, locate_model, model_candidates


def info(source, suffix, stat, kind="numeric"):
    return {"source": source, "source_suffix": suffix, "stat": stat, "kind": kind}


def test_repo_directions_file_loads_and_every_rule_matches_something(repo_root):
    d = monotone.load_directions(repo_root / "configs" / "monotone_directions.yaml")
    assert {r.direction for r in d.rules} == {1, -1}
    registry = json.loads((repo_root / "results" / "c04" / "schema_registry.json").read_text())
    columns = {c["name"] for fam in registry["families"].values() for c in fam["columns"]}
    for rule in d.rules:
        if rule.features:
            continue
        matched = [c for c in columns if any(rule.matches(c, info(c, c[-1], s)) for s in rule.stats)]
        assert matched, f"rule {rule.name!r} matches no real column"


def test_rules_respect_suffix_stats_exclusions_and_first_match(repo_root):
    d = monotone.load_directions(repo_root / "configs" / "monotone_directions.yaml")
    reg = {
        "dpdmax_139P__max": info("dpdmax_139P", "P", "max"),
        "dpdmax_139P__count": info("dpdmax_139P", "P", "count"),                    # row count: no direction
        "maxdpdinstlnum_3546846P": info("maxdpdinstlnum_3546846P", "P", "value"),  # an instalment number
        "dpdmaxdateym_896D__min": info("dpdmaxdateym_896D", "D", "min"),            # time since: -1
        "dpdmaxdateym_896D__max": info("dpdmaxdateym_896D", "D", "max"),            # oldest event: no rule
        "annuity_to_income__ratio": info("", None, "ratio"),
        "status_219L__mode": info("status_219L", "L", "mode", kind="category"),
        "pmtnum_8L__max": info("pmtnum_8L", "L", "max"),
        "name_1M": info("name_1M", "M", "value"),
    }
    a = monotone.assign(list(reg), reg, d)
    assert a["dpdmax_139P__max"] == (1, "days past due")
    assert a["dpdmaxdateym_896D__min"][0] == -1
    assert a["annuity_to_income__ratio"] == (1, "affordability ratios")
    for f in ("dpdmax_139P__count", "maxdpdinstlnum_3546846P", "dpdmaxdateym_896D__max",
              "status_219L__mode", "pmtnum_8L__max", "name_1M"):
        assert f not in a, f


def test_data_check_confirms_flags_weak_and_contradicted():
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.exponential(5, n)
    y = (rng.random(n) < 1 / (1 + np.exp(3.5 - 0.15 * x))).astype(int)
    df = pl.DataFrame({"target": y, "good": x, "backwards": x, "noise": rng.normal(size=n)})
    assigned = {"good": (1, "r"), "backwards": (-1, "r"), "noise": (1, "r")}
    records, bins = monotone.check_against_data(df, assigned)
    status = {r["feature"]: r["status"] for r in records}
    assert status["good"] == "confirmed"
    assert status["backwards"].startswith("contradicted")
    assert status["noise"].startswith(("too weak", "confirmed"))
    assert monotone.confirmed(records).get("good") == 1 and "backwards" not in monotone.confirmed(records)
    good = bins.filter(pl.col("feature") == "good").sort("decile")
    assert good["default_rate"][-1] > good["default_rate"][0]


def test_bins_keep_ties_together():
    df = pl.DataFrame({"target": [0, 1] * 500, "mostly_zero": [0.0] * 990 + list(range(1, 11))})
    _, bins = monotone.check_against_data(df, {"mostly_zero": (1, "r")})
    assert bins.filter(pl.col("to") == 0.0).height == 1


def test_constraint_vector_follows_feature_order():
    assert monotone.constraint_vector(["a", "b", "c"], {"c": -1, "a": 1}) == [1, 0, -1]


def test_ice_counts_only_wrong_way_moves():
    frame = pl.DataFrame({"x": np.linspace(0, 1, 50), "z": np.zeros(50)})

    def up(df):
        return df["x"].to_numpy() * 0.1

    def wiggly(df):
        x = df["x"].to_numpy()
        return 0.1 * x + 0.05 * np.sin(20 * x)

    assert monotone.ice_violations(up, frame, frame, {"x": 1}, 30, 10, 0)["violating_curves"][0] == 0
    out = monotone.ice_violations(wiggly, frame, frame, {"x": 1}, 30, 10, 0)
    assert out["violating_curves"][0] == 30 and out["material_curves"][0] == 30 and out["worst_step"][0] > 0
    assert monotone.ice_violations(up, frame, frame, {"x": -1}, 30, 10, 0)["violating_curves"][0] == 30


@pytest.fixture(scope="module")
def constrained_model(repo_root):
    rng = np.random.default_rng(1)
    n = 6000
    x = rng.exponential(5, n)
    w = rng.normal(size=n)
    # a deliberately non-monotone truth in x, which an unconstrained model would follow
    logit = -3 + 0.2 * x - 0.6 * np.sin(x)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    df = pl.DataFrame({"case_id": np.arange(n), "WEEK_NUM": rng.integers(0, 64, n), "target": y, "x_1P": x, "w_2L": w})
    gcfg = load_config(repo_root / "configs" / "config.yaml").model.gbm.model_copy(
        update={"max_rounds": 200, "early_stopping_rounds": 20, "n_jobs": 2})
    feats = ["x_1P", "w_2L"]
    dtr = gbm.dataset(df, feats, set(), {})
    dva = gbm.dataset(df.head(2000), feats, set(), {}, reference=dtr)
    params = {"num_leaves": 31, "min_data_in_leaf": 20}
    free = gbm.fit(dtr, dva, params, gcfg, seed=1)
    tied = gbm.fit(dtr, dva, params, gcfg, seed=1,
                   extra={"monotone_constraints": [1, 0], "monotone_constraints_method": "intermediate"})
    return df, feats, free, tied


def test_lightgbm_constraints_pass_the_ice_check_and_free_models_do_not(constrained_model):
    df, feats, free, tied = constrained_model
    predict = lambda b: (lambda d: gbm.predict(b, d, feats, set(), {}))
    tied_ice = monotone.ice_violations(predict(tied), df, df, {"x_1P": 1}, 300, 20, 0)
    free_ice = monotone.ice_violations(predict(free), df, df, {"x_1P": 1}, 300, 20, 0)
    assert tied_ice["violating_curves"][0] == 0
    assert free_ice["violating_curves"][0] > 0


def test_model_store_finds_loads_and_carries_forward(constrained_model, tmp_path, monkeypatch):
    _, feats, _, tied = constrained_model
    monkeypatch.delenv("FCR_MODELS_DIR", raising=False)
    mount = tmp_path / "input" / "notebooks" / "someone" / "fcr-models" / "models"
    gbm.save(tied, mount, "g1", {"model": "G1", "features": feats})
    gbm.save(tied, tmp_path / "input" / "other", "g1", {"model": "something else"})
    work = tmp_path / "work"
    assert model_candidates("g1", tmp_path / "input") == [mount / "g1.txt"]
    found = locate_model("g1", work, tmp_path / "input")
    assert found == mount / "g1.txt"
    booster, meta = load_model(found)
    assert meta["features"] == feats and booster.num_trees() == tied.num_trees()
    copied = carry_forward(found, work)
    assert copied == work / "models" / "g1.txt" and copied.with_suffix(".json").is_file()
    assert locate_model("g1", work, tmp_path / "nowhere") == copied
    monkeypatch.setenv("FCR_MODELS_DIR", str(mount))
    assert locate_model("g1", tmp_path / "elsewhere", tmp_path / "nowhere") == mount / "g1.txt"
