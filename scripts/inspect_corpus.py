"""Profile the EnterpriseRAG-Bench corpus and question set.

Reads the corpus straight from the release zip. Prints per-source document counts and sizes,
question-type counts, and checks that every gold document ID exists in the corpus.
Writes the same numbers as JSON to data/explore/corpus_profile.json.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

DOC_NAME = re.compile(r"^(?P<source>[a-z_]+)/(?:(?P<folder>.+)/)?(?P<doc_id>dsid_[0-9a-f]{32})__")
CHARS_PER_TOKEN = 4  # rough English average; exact counts come from the tokenizer later


def percentile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def profile_corpus(zip_path: Path) -> tuple[dict, dict[str, str]]:
    sizes: dict[str, list[int]] = defaultdict(list)
    folders: dict[str, set[str]] = defaultdict(set)
    doc_source: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            match = DOC_NAME.match(info.filename)
            if not match:
                continue
            source = match["source"]
            doc_source[match["doc_id"]] = source
            sizes[source].append(info.file_size)
            folders[source].add(match["folder"] or "")

    by_source = {}
    for source, chars in sorted(sizes.items(), key=lambda kv: -len(kv[1])):
        by_source[source] = {
            "docs": len(chars),
            "folders": len(folders[source]),
            "median_chars": int(statistics.median(chars)),
            "p95_chars": percentile(chars, 0.95),
            "max_chars": max(chars),
            "est_tokens_total": sum(chars) // CHARS_PER_TOKEN,
        }
    return by_source, doc_source


def profile_questions(path: Path, doc_source: dict[str, str]) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    gold_ids = [d for r in rows for d in r["expected_doc_ids"]]
    missing = sorted({d for d in gold_ids if d not in doc_source})
    return {
        "questions": len(rows),
        "by_type": dict(Counter(r["question_type"] for r in rows).most_common()),
        "no_gold_docs": sum(1 for r in rows if not r["expected_doc_ids"]),
        "gold_docs_by_source": dict(
            Counter(doc_source.get(d, "MISSING") for d in gold_ids).most_common()
        ),
        "missing_gold_ids": missing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw/v1.0.0"))
    parser.add_argument("--out", type=Path, default=Path("data/explore/corpus_profile.json"))
    args = parser.parse_args()

    by_source, doc_source = profile_corpus(args.raw / "all_documents.zip")
    report = {
        "total_docs": len(doc_source),
        "sources": by_source,
        "questions": profile_questions(args.raw / "questions.jsonl", doc_source),
        "extra_questions": profile_questions(args.raw / "extra_questions.jsonl", doc_source),
    }

    print(
        f"{'source':<14}{'docs':>9}{'folders':>9}{'med chars':>11}{'p95 chars':>11}{'~tokens':>14}"
    )
    for source, s in by_source.items():
        print(
            f"{source:<14}{s['docs']:>9,}{s['folders']:>9,}{s['median_chars']:>11,}"
            f"{s['p95_chars']:>11,}{s['est_tokens_total']:>14,}"
        )
    total_tokens = sum(s["est_tokens_total"] for s in by_source.values())
    print(f"{'TOTAL':<14}{report['total_docs']:>9,}{'':>9}{'':>11}{'':>11}{total_tokens:>14,}")
    for key in ("questions", "extra_questions"):
        q = report[key]
        print(f"\n{key}: {q['questions']}  (no gold docs: {q['no_gold_docs']})")
        print("  by type:", q["by_type"])
        print("  gold docs by source:", q["gold_docs_by_source"])
        print("  gold ids missing from corpus:", len(q["missing_gold_ids"]))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
