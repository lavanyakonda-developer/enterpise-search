import random

from entsearch.ingest.corpus import proportional_sample


def test_sample_size_is_exact_and_proportional():
    pool = {"a": [f"a{i}" for i in range(700)], "b": [f"b{i}" for i in range(300)]}
    picked = proportional_sample(pool, 101, random.Random(0))
    assert len(picked) == 101 == len(set(picked))
    n_a = sum(p.startswith("a") for p in picked)
    assert n_a in (70, 71)


def test_sample_is_reproducible_for_a_seed():
    pool = {"a": [f"a{i}" for i in range(50)], "b": [f"b{i}" for i in range(50)]}
    assert proportional_sample(pool, 10, random.Random(3)) == proportional_sample(
        pool, 10, random.Random(3)
    )


def test_asking_for_more_than_the_pool_returns_everything():
    pool = {"a": ["a1", "a2"], "b": ["b1"]}
    assert proportional_sample(pool, 10, random.Random(0)) == ["a1", "a2", "b1"]
