import math

import pytest

from entsearch.eval.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank

RANKED = ["a", "x", "b", "y", "z"]
GOLD = {"a", "b", "c"}


def test_recall_at_k():
    assert recall_at_k(RANKED, GOLD, 1) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, GOLD, 5) == pytest.approx(2 / 3)


def test_reciprocal_rank_uses_first_hit():
    assert reciprocal_rank(["x", "y", "b"], GOLD) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], GOLD) == 0.0


def test_ndcg_by_hand():
    # hits at ranks 1 and 3; ideal puts 3 hits at ranks 1-3
    dcg = 1 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, GOLD, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["a"], {"a"}, 10) == pytest.approx(1.0)


def test_nearest_rank_percentile():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile([7.0], 99) == 7.0


def test_cohen_kappa():
    from entsearch.eval.metrics import cohen_kappa

    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # observed 0.5, chance 0.5 -> no agreement beyond chance
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    # by hand: observed 0.8; pa = 0.6, pb = 0.4 -> expected 0.48; kappa = 0.32 / 0.52
    a = [True, True, True, False, False]
    b = [True, True, False, False, False]
    assert cohen_kappa(a, b) == pytest.approx(0.32 / 0.52)
