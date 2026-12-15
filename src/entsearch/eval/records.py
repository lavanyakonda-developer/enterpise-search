"""Per-question eval records and the aggregate scorecard."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from pydantic import BaseModel

from entsearch.eval.metrics import percentile


class EvalRecord(BaseModel):
    question_id: str
    question_type: str
    source_types: list[str]
    gold_ids: list[str]
    retrieved_doc_ids: list[str]
    retrieval: dict[str, float] = {}  # recall@k, mrr, ndcg@10; empty when there are no gold docs
    retrieve_ms: float
    answer: str | None = None
    context_chunk_ids: list[str] = []
    answer_ms: float | None = None
    answer_cached: bool | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    abstained: bool | None = None
    correct: bool | None = None
    completeness: float | None = None
    facts_supported: list[bool] = []
    facts_count_mismatch: bool | None = None
    faithfulness: float | None = None
    unsupported_claims: list[str] = []
    judge_error: str | None = None  # judge failed; this record is excluded from judged metrics
    judge_no_think: bool = False  # at least one verdict came from the reasoning-off retry
    # Cited answers only (generator.answer_format = cited).
    claims: list[dict] = []  # {"text", "citations"}: the final, validated claims
    cite_retried: bool | None = None  # None: plain answer format
    cite_first_problems: list[str] = []
    dropped_claims: list[str] = []
    claims_supported: list[bool] = []  # judge: citations together fully support the claim
    citations_relevant: list[list[bool]] = []  # judge: each citation supports part of its claim
    citation_count_mismatch: bool | None = None

    @property
    def benchmark_score(self) -> float | None:
        if self.correct is None or self.completeness is None:
            return None
        return self.completeness if self.correct else 0.0


def _avg(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(mean(present), 4) if present else None


def retrieval_summary(records: list[EvalRecord]) -> dict[str, float | int | None]:
    scored = [r for r in records if r.retrieval]
    keys = sorted({k for r in scored for k in r.retrieval})
    out: dict[str, float | int | None] = {"n": len(scored)}
    out.update({k: _avg([r.retrieval[k] for r in scored]) for k in keys})
    return out


def breakdown(records: list[EvalRecord], by: str) -> dict[str, dict]:
    groups: dict[str, list[EvalRecord]] = defaultdict(list)
    for r in records:
        labels = r.source_types if by == "source" else [r.question_type]
        for label in labels:
            groups[label].append(r)
    return {
        label: {**retrieval_summary(rs), **generation_summary(rs)}
        for label, rs in sorted(groups.items())
    }


def generation_summary(records: list[EvalRecord]) -> dict[str, float | int | None]:
    judged = [r for r in records if r.correct is not None]
    errors = sum(r.judge_error is not None for r in records)
    if not judged:
        return {"n_judge_errors": errors} if errors else {}
    unanswerable = [r for r in judged if r.question_type == "info_not_found"]
    answerable = [r for r in judged if r.question_type != "info_not_found"]
    abstained = [r for r in judged if r.abstained]
    return {
        "n_judged": len(judged),
        "n_judge_errors": errors,
        "n_judge_no_think": sum(r.judge_no_think for r in judged),
        "correctness": _avg([float(r.correct) for r in judged]),
        "completeness": _avg([r.completeness for r in judged]),
        "benchmark_score": _avg([r.benchmark_score for r in judged]),
        "faithfulness": _avg([r.faithfulness for r in judged]),
        "abstention_recall": _avg([float(bool(r.abstained)) for r in unanswerable]),
        "abstention_precision": (
            round(sum(r.question_type == "info_not_found" for r in abstained) / len(abstained), 4)
            if abstained
            else None
        ),
        "false_abstention_rate": _avg([float(bool(r.abstained)) for r in answerable]),
    }


def citation_summary(records: list[EvalRecord]) -> dict[str, float | int | None]:
    """Citation metrics over all claims (micro-averaged); empty for plain-format runs."""
    cited = [r for r in records if r.cite_retried is not None]
    if not cited:
        return {}
    judged = [r for r in cited if r.correct is not None]
    supported = [s for r in judged for s in r.claims_supported]
    relevant = [x for r in judged for flags in r.citations_relevant for x in flags]
    return {
        "n_answers": len(cited),
        "claims_per_answer": _avg([float(len(r.claims)) for r in cited]),
        "uncited_claims": sum(1 for r in cited for c in r.claims if not c["citations"]),
        "citation_retry_rate": _avg([float(bool(r.cite_retried)) for r in cited]),
        "dropped_claims": sum(len(r.dropped_claims) for r in cited),
        "citation_recall": _avg([float(s) for s in supported]),
        "citation_precision": _avg([float(x) for x in relevant]),
        "n_citation_count_mismatch": sum(bool(r.citation_count_mismatch) for r in judged),
    }


def system_summary(records: list[EvalRecord]) -> dict[str, float | int | None]:
    retrieve = [r.retrieve_ms for r in records]
    fresh = [r.answer_ms for r in records if r.answer_ms is not None and not r.answer_cached]
    out: dict[str, float | int | None] = {
        "retrieve_ms_p50": round(percentile(retrieve, 50), 1),
        "retrieve_ms_p95": round(percentile(retrieve, 95), 1),
        "n_uncached_answers": len(fresh),
    }
    if fresh:
        out |= {f"answer_ms_p{q}": round(percentile(fresh, q), 1) for q in (50, 95, 99)}
    out["prompt_tokens_mean"] = _avg([r.prompt_tokens for r in records])
    out["completion_tokens_mean"] = _avg([r.completion_tokens for r in records])
    return out
