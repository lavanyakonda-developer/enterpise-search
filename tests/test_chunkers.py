import re

import pytest

from entsearch.ingest.chunkers import fixed_size_chunks
from entsearch.models import Document, Source


def word_offsets(text: str) -> list[tuple[int, int]]:
    """Stand-in tokenizer: one token per whitespace-separated word."""
    return [m.span() for m in re.finditer(r"\S+", text)]


def make_doc(n_words: int) -> Document:
    text = " ".join(f"w{i}" for i in range(n_words))
    return Document(
        doc_id="dsid_x", source=Source.SLACK, folder="c", title="t", text=text, path="p"
    )


def test_windows_overlap_and_cover_the_text():
    chunks = fixed_size_chunks(make_doc(10), word_offsets, size=4, overlap=1)
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]
    assert [c.position for c in chunks] == [0, 1, 2]
    assert all(c.token_count == 4 for c in chunks)


def test_last_window_may_be_short():
    chunks = fixed_size_chunks(make_doc(5), word_offsets, size=4, overlap=1)
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w3 w4"]


def test_short_doc_is_one_chunk_and_empty_doc_is_none():
    assert len(fixed_size_chunks(make_doc(3), word_offsets, size=4, overlap=1)) == 1
    assert fixed_size_chunks(make_doc(0), word_offsets, size=4, overlap=1) == []


def test_chunk_text_is_an_exact_slice_of_the_source():
    doc = make_doc(1)
    doc.text = "Keep   CASE and\nspacing"
    (chunk,) = fixed_size_chunks(doc, word_offsets, size=10, overlap=0)
    assert chunk.text == doc.text


def test_chunk_ids_are_unique_and_carry_the_doc_key():
    chunks = fixed_size_chunks(make_doc(20), word_offsets, size=5, overlap=2)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.chunk_id.startswith("slack/c:dsid_x#") for c in chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (4, 4), (4, -1)])
def test_bad_parameters_raise(size, overlap):
    with pytest.raises(ValueError):
        fixed_size_chunks(make_doc(5), word_offsets, size=size, overlap=overlap)
