"""C23: the frozen LLM evaluation set: allocation, a draw that does not depend on row order, the annotated subset."""

import numpy as np
import polars as pl
import pytest

from fcr.eval import llm_set as LS


def test_allocation_is_proportional_and_exact():
    take = LS.allocate({"a": 50, "b": 30, "c": 20}, 10)
    assert take == {"a": 5, "b": 3, "c": 2}
    take = LS.allocate({"a": 1, "b": 1, "c": 1}, 2)          # equal remainders: ties broken by name
    assert take == {"a": 1, "b": 1, "c": 0}
    assert sum(LS.allocate({"x": 7, "y": 993}, 300).values()) == 300
    with pytest.raises(ValueError):
        LS.allocate({"a": 2}, 3)


def _population(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ids = pl.Series("case_id", rng.choice(10**7, size=n, replace=False))
    strata = rng.choice(["payment_delays", "income", "masked_application", "none"], size=n, p=[.5, .3, .15, .05])
    return ids, strata.tolist()


def test_the_draw_is_stratified_and_does_not_depend_on_row_order():
    ids, strata = _population()
    s = LS.draw(ids, strata, 300, 15, seed=7)
    assert len(s.case_ids) == 300 and len(set(s.case_ids)) == 300
    assert sum(s.drawn.values()) == 300 and s.drawn == {k: v for k, v in LS.allocate(s.population, 300).items() if v}
    got = dict(zip(ids.to_list(), strata))
    for k, v in s.drawn.items():
        assert sum(got[c] == k for c in s.case_ids) == v
    perm = np.random.default_rng(1).permutation(len(ids))
    again = LS.draw(ids[perm.tolist()], [strata[i] for i in perm], 300, 15, seed=7)
    assert again.fingerprint == s.fingerprint and again.annotate_ids == s.annotate_ids
    assert LS.draw(ids, strata, 300, 15, seed=8).fingerprint != s.fingerprint


def test_the_annotated_subset_is_inside_the_set():
    ids, strata = _population()
    s = LS.draw(ids, strata, 300, 15, seed=7)
    assert len(s.annotate_ids) == 15 and set(s.annotate_ids) <= set(s.case_ids)
    summ = s.summary()
    assert summ["size"] == 300 and summ["annotate_size"] == 15 and summ["fingerprint"] == s.fingerprint


def test_strata_are_the_top_group_over_all_groups():
    gphi = np.array([[0.1, 0.5, -0.2], [-0.1, -0.3, -0.2], [0.4, 0.4, 0.0]])
    assert LS.strata_of(gphi, ["a", "b", "c"]) == ["b", "none", "a"]
