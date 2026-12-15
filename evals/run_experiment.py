"""Run an experiment config over an eval split and write a scorecard.

Outputs evals/results/<experiment>/<split>-<mode>-<UTC timestamp>.{json,md}. Retrieval-only
mode skips generation and judging and takes about a minute; LLM calls are cached on disk.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from entsearch.config import ExperimentConfig
from entsearch.eval.dataset import EvalQuestion, load_split
from entsearch.eval.judge import (
    JudgeError,
    judge_answer,
    judge_citations,
    judge_faithfulness,
)
from entsearch.eval.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from entsearch.eval.records import (
    EvalRecord,
    breakdown,
    citation_summary,
    generation_summary,
    retrieval_summary,
    system_summary,
)
from entsearch.generate.answer import Pipeline
from entsearch.generate.citations import render
from entsearch.generate.llm import OllamaChat


def evaluate(q: EvalQuestion, pipe: Pipeline, judge: OllamaChat | None, ks: list[int]):
    t0 = time.perf_counter()
    docs = pipe.retrieve_docs(q.question, max(ks))
    retrieve_ms = (time.perf_counter() - t0) * 1000
    ranked = [rc.chunk.doc_id for rc in docs]
    gold = set(q.gold_doc_ids)
    retrieval: dict[str, float] = {}
    if gold:
        retrieval = {f"recall@{k}": recall_at_k(ranked, gold, k) for k in ks}
        retrieval["mrr"] = reciprocal_rank(ranked, gold)
        retrieval["ndcg@10"] = ndcg_at_k(ranked, gold, 10)
    record = EvalRecord(
        question_id=q.question_id,
        question_type=q.question_type,
        source_types=q.source_types,
        gold_ids=q.gold_doc_ids,
        retrieved_doc_ids=ranked,
        retrieval=retrieval,
        retrieve_ms=round(retrieve_ms, 1),
    )
    if judge is None:
        return record

    cited = pipe.config.generator.answer_format == "cited"
    ans = pipe.answer_cited(q.question) if cited else pipe.answer(q.question)
    # Judges read the answer without [n] markers, so cited and plain runs are graded alike.
    text = render(ans.claims, ans.abstained, markers=False) if cited else ans.answer_text
    answered = {
        "answer": ans.answer_text,
        "context_chunk_ids": [rc.chunk.chunk_id for rc in ans.retrieved],
        "answer_ms": ans.latency_ms["total"],
        "answer_cached": ans.cached,
        "prompt_tokens": ans.prompt_tokens,
        "completion_tokens": ans.completion_tokens,
    }
    if cited:
        answered |= {
            "claims": [c.model_dump() for c in ans.claims],
            "cite_retried": ans.check.retried,
            "cite_first_problems": ans.check.first_problems,
            "dropped_claims": ans.check.dropped_claims,
        }
    try:
        verdict = judge_answer(judge, q.question, q.gold_answer, q.answer_facts, text)
        faithful = judge_faithfulness(judge, text, ans.retrieved)
        citations = judge_citations(judge, ans.claims, ans.retrieved) if cited else None
    except JudgeError as err:
        print(f"judge error on {q.question_id}: {err}", flush=True)
        return record.model_copy(update={**answered, "judge_error": str(err)})
    return record.model_copy(
        update={
            **answered,
            "abstained": verdict.abstained,
            "correct": verdict.correct,
            "completeness": verdict.completeness,
            "facts_supported": verdict.facts_supported,
            "facts_count_mismatch": verdict.facts_count_mismatch,
            "faithfulness": faithful.score,
            "unsupported_claims": [c["claim"] for c in faithful.claims if not c["supported"]],
            "judge_no_think": verdict.no_think_retry
            or faithful.no_think_retry
            or bool(citations and citations.no_think_retry),
        }
        | (
            {
                "claims_supported": citations.claims_supported,
                "citations_relevant": citations.citations_relevant,
                "citation_count_mismatch": citations.count_mismatch,
            }
            if citations
            else {}
        )
    )


def fmt(v) -> str:
    if v is None:
        return "–"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def table(rows: dict[str, dict], cols: list[str]) -> str:
    lines = ["| | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for label, row in rows.items():
        lines.append(f"| {label} | " + " | ".join(fmt(row.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def markdown(report: dict) -> str:
    ks = report["config"]["eval"]["retrieval_ks"]
    rcols = ["n"] + [f"recall@{k}" for k in ks] + ["mrr", "ndcg@10"]
    gcols = [
        "n_judged",
        "n_judge_errors",
        "n_judge_no_think",
        "correctness",
        "completeness",
        "benchmark_score",
        "faithfulness",
    ]
    parts = [
        f"# {report['experiment']} · {report['split']} · {report['mode']}",
        f"{report['created_utc']} · collection `{report['collection']}`",
        "## Retrieval (document level)",
        table({"all": report["retrieval"]}, rcols),
    ]
    if report["generation"]:
        acols = ["abstention_recall", "abstention_precision", "false_abstention_rate"]
        parts += [
            "## Generation",
            table({"all": report["generation"]}, gcols),
            table({"all": report["generation"]}, acols),
        ]
    if report.get("citations"):
        parts += ["## Citations", table({"all": report["citations"]}, list(report["citations"]))]
    parts += ["## System", table({"all": report["system"]}, list(report["system"]))]
    cols = rcols + (gcols[1:] if report["generation"] else [])
    parts += ["## By question type", table(report["by_type"], cols)]
    parts += ["## By source", table(report["by_source"], cols)]
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int, help="first N questions only (smoke runs)")
    parser.add_argument("--out-root", type=Path, default=Path("evals/results"))
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    questions = load_split(cfg.eval.evalset_dir / f"{args.split}.jsonl")[: args.limit]
    pipe = Pipeline(cfg)
    judge = None if args.retrieval_only else OllamaChat(cfg.eval.judge)
    mode = "retrieval" if args.retrieval_only else "full"

    records = []
    for i, q in enumerate(questions, 1):
        records.append(evaluate(q, pipe, judge, cfg.eval.retrieval_ks))
        if not args.retrieval_only or i % 5 == 0 or i == len(questions):
            print(f"{i}/{len(questions)} {q.question_id}", flush=True)

    created = datetime.now(UTC)
    report = {
        "experiment": cfg.name,
        "split": args.split,
        "mode": mode,
        "created_utc": created.isoformat(timespec="seconds"),
        "collection": cfg.collection,
        "config": json.loads(cfg.model_dump_json()),
        "retrieval": retrieval_summary(records),
        "generation": generation_summary(records),
        "citations": citation_summary(records),
        "system": system_summary(records),
        "by_type": breakdown(records, "type"),
        "by_source": breakdown(records, "source"),
        "records": [r.model_dump() for r in records],
    }
    out = args.out_root / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.split}-{mode}-{created:%Y%m%dT%H%M%SZ}"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2))
    (out / f"{stem}.md").write_text(markdown(report))
    print(markdown(report))
    print(f"wrote {out / stem}.{{json,md}}")


if __name__ == "__main__":
    main()
