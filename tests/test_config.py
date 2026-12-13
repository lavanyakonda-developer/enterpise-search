from entsearch.config import deep_merge, load_with_base


def test_deep_merge_overrides_nested_keys_only():
    base = {"retriever": {"mode": "dense", "k": 5}, "name": "a"}
    merged = deep_merge(base, {"retriever": {"mode": "bm25"}, "name": "b"})
    assert merged == {"retriever": {"mode": "bm25", "k": 5}, "name": "b"}
    assert base["retriever"]["mode"] == "dense"


def test_base_chain(tmp_path):
    (tmp_path / "a.yaml").write_text("name: a\nretriever: {mode: dense, k: 5}\n")
    (tmp_path / "b.yaml").write_text("base: a.yaml\nname: b\nretriever: {mode: bm25}\n")
    (tmp_path / "c.yaml").write_text("base: b.yaml\nname: c\nretriever: {k: 8}\n")
    assert load_with_base(tmp_path / "c.yaml") == {
        "name": "c",
        "retriever": {"mode": "bm25", "k": 8},
    }
