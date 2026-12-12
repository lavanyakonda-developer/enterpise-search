from datetime import datetime

from entsearch.ingest.loaders import parse_document
from entsearch.models import Source

ID = "dsid_" + "a" * 32


def test_title_body_and_folder():
    doc = parse_document(f"confluence/space/sub/{ID}__page.txt", "My page\n\n## Intro\nHello")
    assert doc is not None
    assert (doc.source, doc.folder, doc.title, doc.text) == (
        Source.CONFLUENCE,
        "space/sub",
        "My page",
        "## Intro\nHello",
    )


def test_hubspot_has_no_folder():
    doc = parse_document(f"hubspot/{ID}__company-x.txt", "X\n\nbody")
    assert doc is not None and doc.folder == ""


def test_non_document_paths_are_skipped():
    assert parse_document("questions.jsonl", "{}") is None


def test_gmail_headers_and_date():
    raw = (
        "Subj\n\nFrom: A <a@x.com>\nTo: B <b@x.com>\n"
        "Date: Mon, 7 Jul 2025 09:12:00 -0700\nSubject: Subj\n\nHi"
    )
    doc = parse_document(f"gmail/a_b/{ID}__20250707-subj.txt", raw)
    assert doc is not None
    assert doc.created_at == datetime(2025, 7, 7, 9, 12)
    assert doc.metadata["from"] == "A <a@x.com>"


def test_fireflies_literal_newlines_are_unescaped():
    raw = "Meeting\n\nDate: 2026-12-08\\nAttendees: Ava, Ben\\nSummary: ok"
    doc = parse_document(f"fireflies/all-hands/{ID}__2026-12-08-meeting.txt", raw)
    assert doc is not None
    assert "\\n" not in doc.text
    assert doc.created_at == datetime(2026, 12, 8)
    assert doc.metadata["attendees"] == "Ava, Ben"


def test_ticket_and_pr_keys():
    jira = parse_document(f"jira/support/{ID}__SUP-359481-errors.txt", "T\n\nb")
    pr = parse_document(f"github/repo/{ID}__pr-91234-fix.txt", "T\n\nb")
    assert jira is not None and jira.metadata["ticket_key"] == "SUP-359481"
    assert pr is not None and pr.metadata["pr_number"] == "91234"


def test_same_doc_id_in_two_folders_gets_two_keys():
    a = parse_document(f"jira/internal-support/{ID}__INT-1-a.txt", "A\n\nx")
    b = parse_document(f"jira/misc-requests/{ID}__INT-1-b.txt", "B\n\ny")
    assert a is not None and b is not None and a.key != b.key
