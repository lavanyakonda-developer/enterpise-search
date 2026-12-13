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


def test_structured_splits_at_speakers_and_packs_whole_units():
    from entsearch.ingest.chunkers import structured_chunks

    doc = make_doc(0)
    doc.text = "ann: a b c\nbob: d e\ncat: f g h i\n"
    chunks = structured_chunks(doc, word_offsets, size=6, overlap=0)
    # units: [ann a b c]=4, [bob d e]=3, [cat f g h i]=5 tokens; budget 6 keeps units whole
    assert [c.text for c in chunks] == ["ann: a b c", "bob: d e", "cat: f g h i"]


def test_structured_packs_small_units_together():
    from entsearch.ingest.chunkers import structured_chunks

    doc = make_doc(0)
    doc.text = "ann: a\nbob: b\ncat: c\n"
    (chunk,) = structured_chunks(doc, word_offsets, size=10, overlap=0)
    assert chunk.text == "ann: a\nbob: b\ncat: c"


def test_structured_long_unit_falls_back_to_windows():
    from entsearch.ingest.chunkers import structured_chunks

    doc = make_doc(0)
    doc.text = "w0 w1 w2 w3 w4 w5 w6"
    chunks = structured_chunks(doc, word_offsets, size=4, overlap=1)
    assert [c.text for c in chunks] == ["w0 w1 w2 w3", "w3 w4 w5 w6"]


def test_units_follow_source_boundaries():
    from entsearch.ingest.chunkers import units
    from entsearch.models import Source

    text = "Intro line\nFrom: a@x\nbody\nFrom: b@x\nmore\n"
    spans = units(text, Source.GMAIL)
    assert [text[s:e].split("\n")[0] for s, e in spans] == ["Intro line", "From: a@x", "From: b@x"]
    # a Slack-style speaker line is not a boundary for email
    assert len(units("x\nann: hi\n", Source.GMAIL)) == 1
    assert len(units("x\nann: hi\n", Source.SLACK)) == 2


def test_labelled_sections_headings_and_blank_lines_split():
    from entsearch.ingest.chunkers import units
    from entsearch.models import Source

    text = "Issue summary: x\n- a\nImpact: y\n\npara\n## Head\nz\n"
    firsts = [text[s:e].split("\n")[0] for s, e in units(text, Source.JIRA)]
    assert firsts == ["Issue summary: x", "Impact: y", "para", "## Head"]


def test_header_is_counted_against_the_budget():
    from entsearch.ingest.chunkers import fixed_size_chunks

    doc = make_doc(10)
    doc.title = "t"
    # header "slack | c | t" is 5 "tokens" here, so size 6 leaves 6 - 5 - 1 = 0 for text
    with pytest.raises(ValueError, match="no room"):
        fixed_size_chunks(doc, word_offsets, size=6, overlap=0, header=True)
    chunks = fixed_size_chunks(doc, word_offsets, size=10, overlap=0, header=True)
    assert all(c.token_count <= 4 for c in chunks)
    assert chunks[0].header == "slack | c | t"
    assert chunks[0].search_text.startswith("slack | c | t\n")


def test_code_fences_are_never_split():
    from entsearch.ingest.chunkers import units
    from entsearch.models import Source

    text = "ann: repro:\n```bash\n# step one\nrun x\n\nrun y\n```\nbob: thanks\n"
    firsts = [text[s:e].split("\n")[0] for s, e in units(text, Source.SLACK)]
    assert firsts == ["ann: repro:", "bob: thanks"]


def test_long_titles_are_truncated_in_the_header():
    from entsearch.ingest.chunkers import MAX_HEADER_TITLE_CHARS, header_for

    doc = make_doc(1)
    doc.title = "x" * 5000
    header = header_for(doc)
    assert header.endswith("…") and len(header) < MAX_HEADER_TITLE_CHARS + 20
