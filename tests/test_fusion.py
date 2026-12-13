import pytest

from entsearch.retrieve.fusion import rrf


def test_rrf_scores_by_hand():
    fused = dict(rrf([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_item_in_both_lists_beats_single_list_top():
    assert [x for x, _ in rrf([["a", "b"], ["b", "c"]])][0] == "b"


def test_ties_keep_first_seen_order():
    assert [x for x, _ in rrf([["a"], ["z"]])] == ["a", "z"]


def test_empty_lists():
    assert rrf([[], []]) == []
