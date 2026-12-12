import numpy as np

from entsearch.index.embed import EmbeddingCache, embed_cached


def test_cache_only_encodes_unseen_texts_and_keeps_order(tmp_path):
    calls: list[list[str]] = []

    def encode(texts: list[str]) -> np.ndarray:
        calls.append(texts)
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)

    cache = EmbeddingCache(tmp_path / "c.sqlite", "m")
    first = embed_cached(["a", "bbb"], cache, encode)
    second = embed_cached(["bbb", "cc", "a"], cache, encode)

    assert calls == [["a", "bbb"], ["cc"]]
    assert first[:, 0].tolist() == [1.0, 3.0]
    assert second[:, 0].tolist() == [3.0, 2.0, 1.0]


def test_cache_key_depends_on_model(tmp_path):
    a = EmbeddingCache(tmp_path / "a.sqlite", "model-a")
    b = EmbeddingCache(tmp_path / "b.sqlite", "model-b")
    assert a.key("x") != b.key("x")


def test_cache_works_from_another_thread(tmp_path):
    import threading

    cache = EmbeddingCache(tmp_path / "c.sqlite", "m")
    cache.put_many({"k": np.ones(2, dtype=np.float32)})
    result: dict = {}
    worker = threading.Thread(target=lambda: result.update(cache.get_many(["k"])))
    worker.start()
    worker.join()
    assert result["k"].tolist() == [1.0, 1.0]
