"""OpenTelemetry spans in OpenInference conventions, exported to a local Arize Phoenix.

Spans are no-ops until setup() installs a tracer provider, so evals and tests that never call it
pay nothing for them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from openinference.semconv.trace import DocumentAttributes as Doc
from openinference.semconv.trace import OpenInferenceSpanKindValues as Kind
from openinference.semconv.trace import SpanAttributes as Attr
from opentelemetry import trace
from opentelemetry.trace import Span

from entsearch.models import RetrievedChunk

tracer = trace.get_tracer("entsearch")

__all__ = ["Attr", "Kind", "set_documents", "setup", "span", "start_span"]


def setup(project: str, endpoint: str) -> None:
    """Send spans to Phoenix's OTLP HTTP collector, e.g. http://localhost:6006/v1/traces."""
    from phoenix.otel import register

    register(project_name=project, endpoint=endpoint, batch=True, verbose=False)


@contextmanager
def span(name: str, kind: Kind, **attributes: Any) -> Iterator[Span]:
    with tracer.start_as_current_span(name) as s:
        s.set_attribute(Attr.OPENINFERENCE_SPAN_KIND, kind.value)
        for key, value in attributes.items():
            if value is not None:
                s.set_attribute(key, value)
        yield s


def start_span(name: str, kind: Kind, **attributes: Any) -> Span:
    """A span the caller ends: for work split across generator yields, where the current
    context cannot be held open. Make it current per step with trace.use_span(s)."""
    s = tracer.start_span(name)
    s.set_attribute(Attr.OPENINFERENCE_SPAN_KIND, kind.value)
    for key, value in attributes.items():
        if value is not None:
            s.set_attribute(key, value)
    return s


def set_documents(s: Span, prefix: str, chunks: list[RetrievedChunk]) -> None:
    """Ranked chunks as OpenInference documents (id, score, text) under `prefix`."""
    for i, rc in enumerate(chunks):
        s.set_attribute(f"{prefix}.{i}.{Doc.DOCUMENT_ID}", rc.chunk.chunk_id)
        s.set_attribute(f"{prefix}.{i}.{Doc.DOCUMENT_SCORE}", float(rc.score))
        s.set_attribute(f"{prefix}.{i}.{Doc.DOCUMENT_CONTENT}", rc.chunk.text)
