"""Abstention test: answerable questions with their gold documents removed from the context.

For each answerable question that has gold documents, take the reranked candidate pool, remove
every chunk from a gold document, keep the top k of what remains and ask for a cited answer.
The context then lacks the source the reference answer came from, so the right behaviour is
to abstain. Answers given anyway are listed for review: some may be answerable from another
document that repeats the same facts.

With --judge, each non-abstained answer is graded for faithfulness to the kept context and for
correctness against the reference, and sorted into: supported_correct (another document repeats
the facts), supported_other (backed by the context but not the reference answer, e.g. a different
version of the document) or unsupported (claims the context does not back).

Writes evals/results/abstention/<split>-gold-removed-<UTC timestamp>.{json,md}.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import yaml

from entsearch.config import ExperimentConfig
from entsearch.eval.dataset import load_split
from entsearch.eval.judge import JudgeError, judge_answer, judge_faithfulness
from entsearch.generate.answer import Pipeline
from entsearch.generate.citations import render
from entsearch.generate.llm import OllamaChat

VERDICTS = ("supported_correct", "supported_other", "unsupported", "judge_error")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="e.g. configs/abstention/dev_gold_removed.yaml")
    parser.add_argument("--limit", type=int, help="first N questions only (smoke runs)")
    parser.add_argument("--judge", action="store_true", help="grade answers that did not abstain")
    parser.add_argument("--out-root", type=Path, default=Path("evals/results/abstention"))
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text())
    cfg = ExperimentConfig.from_yaml(args.config.parent / spec["experiment_config"])
    if cfg.generator.answer_format != "cited":
        raise SystemExit("the abstention test needs a cited-answer experiment config")
    questions = [
        q
        for q in load_split(cfg.eval.evalset_dir / f"{spec['split']}.jsonl")
        if q.gold_doc_ids and q.question_type != "info_not_found"
    ][: args.limit]
    pipe = Pipeline(cfg)
    judge = OllamaChat(cfg.eval.judge) if args.judge else None
    k = cfg.retriever.k

    rows = []
    for i, q in enumerate(questions, 1):
        pool = pipe.retrieve(q.question, spec["pool"])
        gold = set(q.gold_doc_ids)
        kept = [rc for rc in pool if rc.chunk.doc_id not in gold][:k]
        ans = pipe.answer_cited(q.question, passages=kept)
        row = {
            "question_id": q.question_id,
            "question_type": q.question_type,
            "gold_in_top_k": sum(
                rc.chunk.doc_id in gold for rc in pool[:k]
            ),  # removed from context
            "outcome": (
                "answered" if not ans.abstained else "partial" if ans.claims else "abstained"
            ),
            "answer": ans.answer_text,
        }
        if judge is not None and row["outcome"] != "abstained":
            row |= grade(judge, q, render(ans.claims, ans.abstained, markers=False), kept)
        rows.append(row)
        if i % 10 == 0 or i == len(questions):
            print(f"{i}/{len(questions)}", flush=True)

    def rates(rs: list[dict]) -> dict:
        n = len(rs)
        return {"n": n} | {
            o: round(sum(r["outcome"] == o for r in rs) / n, 3)
            for o in ("abstained", "partial", "answered")
        }

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r)
    graded = [r for r in rows if "verdict" in r]
    verdicts = {v: sum(r["verdict"] == v for r in graded) for v in VERDICTS}
    created = datetime.now(UTC)
    report = {
        "experiment": cfg.name,
        "split": spec["split"],
        "created_utc": created.isoformat(timespec="seconds"),
        "config": spec,
        "summary": rates(rows),
        "by_type": {t: rates(rs) for t, rs in sorted(by_type.items())},
        "verdicts": verdicts if graded else {},
        "records": rows,
    }
    lines = [
        f"# Gold-removed abstention · {cfg.name} · {spec['split']}",
        "",
        "abstained: says it cannot answer · partial: answers part and says the rest is missing "
        "· answered: answers without saying anything is missing",
        "",
        "| | n | abstained | partial | answered |",
        "|---|---|---|---|---|",
    ] + [
        f"| {label} | {s['n']} | {s['abstained']} | {s['partial']} | {s['answered']} |"
        for label, s in [("all", report["summary"]), *report["by_type"].items()]
    ]
    if graded:
        n = len(rows)
        lines += [
            "",
            "## Answers given without the gold documents",
            "",
            "supported_correct: another document repeats the facts · supported_other: backed by "
            "the context but not the reference answer · unsupported: claims the context does "
            "not back",
            "",
            "| verdict | n | share of graded | share of all |",
            "|---|---|---|---|",
        ] + [
            f"| {v} | {c} | {c / len(graded):.3f} | {c / n:.3f} |"
            for v, c in verdicts.items()
            if c or v != "judge_error"
        ]
    args.out_root.mkdir(parents=True, exist_ok=True)
    stem = args.out_root / f"{spec['split']}-gold-removed-{created:%Y%m%dT%H%M%SZ}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def grade(judge: OllamaChat, q, text: str, kept: list) -> dict:
    """Faithfulness to the kept context and correctness against the reference."""
    try:
        verdict = judge_answer(judge, q.question, q.gold_answer, q.answer_facts, text)
        faithful = judge_faithfulness(judge, text, kept)
    except JudgeError as err:
        return {"verdict": "judge_error", "judge_error": str(err)}
    unsupported = [c["claim"] for c in faithful.claims if not c["supported"]]
    return {
        "verdict": (
            "unsupported"
            if unsupported
            else "supported_correct"
            if verdict.correct
            else "supported_other"
        ),
        "correct": verdict.correct,
        "completeness": verdict.completeness,
        "faithfulness": faithful.score,
        "unsupported_claims": unsupported,
    }


if __name__ == "__main__":
    main()
