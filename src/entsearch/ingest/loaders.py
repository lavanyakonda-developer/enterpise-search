"""Read benchmark documents from the release zip into Document objects.

Every file has the same layout: the title on line 1, a blank line, then the body.
Per-source parsers pull metadata out of the file name and the body headers.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

from entsearch.models import Document, Source

PATH_RE = re.compile(
    r"^(?P<source>[a-z_]+)/(?:(?P<folder>.+)/)?(?P<doc_id>dsid_[0-9a-f]{32})__(?P<slug>.+)\.txt$"
)
TICKET_RE = re.compile(r"^(?P<key>[A-Z]+-\d+)-")
PR_RE = re.compile(r"^pr-(?P<num>\d+)-")
DATE_SLUG_RE = re.compile(r"^(?P<y>\d{4})-?(?P<m>\d{2})-?(?P<d>\d{2})-")
HEADER_RE = re.compile(r"^(?P<key>[A-Z][A-Za-z ]{1,20}):\s*(?P<value>.+)$")

Meta = tuple[datetime | None, dict[str, str]]


def _headers(body: str, keys: set[str], max_lines: int = 15) -> dict[str, str]:
    found: dict[str, str] = {}
    for line in body.splitlines()[:max_lines]:
        m = HEADER_RE.match(line.strip())
        if m and m["key"] in keys and m["key"] not in found:
            found[m["key"]] = m["value"].strip()
    return found


def _slug_date(slug: str) -> datetime | None:
    m = DATE_SLUG_RE.match(slug)
    if not m:
        return None
    try:
        return datetime(int(m["y"]), int(m["m"]), int(m["d"]))
    except ValueError:
        return None


def _gmail(slug: str, body: str) -> Meta:
    h = _headers(body, {"From", "To", "Cc", "Date", "Subject"})
    created = None
    if "Date" in h:
        try:
            created = parsedate_to_datetime(h["Date"]).replace(tzinfo=None)
        except (TypeError, ValueError):
            created = None
    meta = {k.lower(): v for k, v in h.items() if k != "Date"}
    return created or _slug_date(slug), meta


def _fireflies(slug: str, body: str) -> Meta:
    h = _headers(body, {"Date", "Attendees"})
    meta = {"attendees": h["Attendees"]} if "Attendees" in h else {}
    return _slug_date(slug), meta


def _ticket(slug: str, body: str) -> Meta:
    m = TICKET_RE.match(slug)
    return None, ({"ticket_key": m["key"]} if m else {})


def _github(slug: str, body: str) -> Meta:
    m = PR_RE.match(slug)
    return None, ({"pr_number": m["num"]} if m else {})


def _none(slug: str, body: str) -> Meta:
    return None, {}


PARSERS: dict[Source, Callable[[str, str], Meta]] = {
    Source.GMAIL: _gmail,
    Source.FIREFLIES: _fireflies,
    Source.JIRA: _ticket,
    Source.LINEAR: _ticket,
    Source.GITHUB: _github,
    Source.SLACK: _none,
    Source.GOOGLE_DRIVE: _none,
    Source.HUBSPOT: _none,
    Source.CONFLUENCE: _none,
}


def parse_document(path: str, raw: str) -> Document | None:
    """Build a Document from a zip path and its text; None if the path is not a document."""
    m = PATH_RE.match(path)
    if not m:
        return None
    source = Source(m["source"])
    if source is Source.FIREFLIES:
        # Fireflies transcripts store line breaks as a literal backslash-n.
        raw = raw.replace("\\n", "\n")
    title, _, body = raw.partition("\n")
    body = body.strip("\n")
    created_at, meta = PARSERS[source](m["slug"], body)
    return Document(
        doc_id=m["doc_id"],
        source=source,
        folder=m["folder"] or "",
        title=title.strip(),
        text=body,
        path=path,
        created_at=created_at,
        metadata=meta,
    )


def iter_documents(zip_path: Path, paths: Iterable[str] | None = None) -> Iterator[Document]:
    """Yield documents from the release zip, optionally only the given zip paths."""
    with zipfile.ZipFile(zip_path) as zf:
        names = list(paths) if paths is not None else zf.namelist()
        for name in names:
            doc = parse_document(name, zf.read(name).decode("utf-8"))
            if doc is not None:
                yield doc
