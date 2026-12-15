from types import SimpleNamespace

from fastapi.testclient import TestClient

from entsearch.api import main
from entsearch.models import Chunk, CitationCheck, CitedAnswer, Claim, RetrievedChunk


def chunk(pos: int) -> Chunk:
    return Chunk(
        chunk_id=f"slack/eng:dsid_x#{pos}",
        doc_key="slack/eng:dsid_x",
        doc_id="dsid_x",
        source="slack",
        text=f"text {pos}",
        position=pos,
        chunk_strategy="structured",
        token_count=3,
    )


class FakeQdrant:
    def retrieve(self, collection, ids):
        from entsearch.index.qdrant_store import point_id

        by_id = {point_id(chunk(i).chunk_id): chunk(i) for i in range(3)}
        return [SimpleNamespace(payload=by_id[i].model_dump()) for i in ids if i in by_id]


class FakePipeline:
    config = SimpleNamespace(collection="c")
    qdrant = FakeQdrant()

    def retrieve(self, question, k=None, mode=None, rerank=True):
        return [RetrievedChunk(chunk=chunk(1), score=0.9, rank=1, retriever=mode or "hybrid")]

    def generate_cited(self, question, retrieved, t0, t1):
        return CitedAnswer(
            question=question,
            abstained=False,
            claims=[Claim(text="a fact", citations=[1])],
            answer_text="a fact [1]",
            retrieved=retrieved,
            model="m",
            latency_ms={"retrieve": 1, "generate": 1, "total": 2},
            check=CitationCheck(),
        )


def client() -> TestClient:
    main.state["pipeline"] = FakePipeline()
    return TestClient(main.app)  # no `with`: skips the lifespan that loads real models


def test_stream_sends_passages_before_answer():
    r = client().post("/answer/stream", json={"question": "q", "mode": "bm25"})
    events = [line[7:] for line in r.text.splitlines() if line.startswith("event: ")]
    assert events == ["retrieved", "answer"]
    assert '"retriever":"bm25"' in r.text


def test_chunk_with_neighbours():
    body = client().get("/chunks/slack/eng:dsid_x%231?context=1").json()
    assert body["chunk"]["position"] == 1
    assert [c["position"] for c in body["before"]] == [0]
    assert [c["position"] for c in body["after"]] == [2]


def test_chunk_id_errors():
    c = client()
    assert c.get("/chunks/no-position").status_code == 400
    assert c.get("/chunks/slack/eng:dsid_y%230").status_code == 404
