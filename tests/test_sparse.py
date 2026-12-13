import math

import pytest

from entsearch.index.sparse import doc_vector, query_vector, term_id, tokenize


def test_identifiers_stay_whole_and_also_split():
    tokens = tokenize("Escalated SUP-359481 with --pin-snapshot")
    assert "sup-359481" in tokens and "359481" in tokens
    assert "pin-snapshot" in tokens and "snapshot" in tokens


def test_words_are_stemmed_and_stopwords_dropped():
    assert tokenize("The errors were retried") == ["error", "retri"]


def test_versions_and_paths_survive():
    assert "v1.20.3" in tokenize("upgrade to v1.20.3")
    assert "drive.redwood" in tokenize("see drive.redwood")


def test_doc_vector_matches_bm25_tf_formula():
    k1, b, avgdl = 1.2, 0.75, 4.0
    idx, vals = doc_vector(["error", "error", "gpu"], avgdl=avgdl, k1=k1, b=b)
    weights = dict(zip(idx, vals, strict=True))
    norm = k1 * (1 - b + b * 3 / avgdl)
    assert weights[term_id("error")] == pytest.approx(2 * (k1 + 1) / (2 + norm))
    assert weights[term_id("gpu")] == pytest.approx(1 * (k1 + 1) / (1 + norm))
    assert idx == sorted(idx)


def test_query_vector_is_unit_weight_per_distinct_term():
    idx, vals = query_vector(["gpu", "gpu", "error"])
    assert len(idx) == 2 and all(math.isclose(v, 1.0) for v in vals)
