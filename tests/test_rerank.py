from entsearch.models import Chunk, Source
from entsearch.retrieve.rerank import ScoreCache, rerank_scores


def chunk(text: str) -> Chunk:
    return Chunk(
        chunk_id=text,
        doc_key="k",
        doc_id="d",
        source=Source.SLACK,
        text=text,
        position=0,
        chunk_strategy="t",
        token_count=1,
    )


def test_only_uncached_pairs_are_scored_and_order_is_kept(tmp_path):
    calls: list[list[tuple[str, str]]] = []

    def score(pairs):
        calls.append(pairs)
        return [float(len(p)) for _, p in pairs]

    cache = ScoreCache(tmp_path / "s.sqlite", "m")
    assert rerank_scores("q", [chunk("aa"), chunk("b")], cache, score) == [2.0, 1.0]
    assert rerank_scores("q", [chunk("b"), chunk("ccc")], cache, score) == [1.0, 3.0]
    assert calls == [[("q", "aa"), ("q", "b")], [("q", "ccc")]]


def test_scores_are_per_query(tmp_path):
    cache = ScoreCache(tmp_path / "s.sqlite", "m")
    assert cache.key("q1", "p") != cache.key("q2", "p")
