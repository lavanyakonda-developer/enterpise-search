"""LLM judges for answer quality.

answer_judge: correctness (broadly aligned with the gold answer), abstention, and which atomic
answer facts the answer contains. faithfulness_judge: is each claim supported by the retrieved
context. Both use JSON-schema constrained output.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from entsearch.generate.llm import OllamaChat
from entsearch.generate.prompts import format_context
from entsearch.models import Claim, RetrievedChunk

ANSWER_SYSTEM = (
    "You grade answers from a company search assistant against a reference answer. "
    "Judge meaning, not wording. Be strict about facts: numbers, names, dates and identifiers "
    "must match the reference."
)

ANSWER_TEMPLATE = """Question:
{question}

Reference answer:
{gold}

Reference facts:
{facts}

Candidate answer:
{answer}

Decide:
- abstained: true if the candidate says it does not have enough information to answer \
(fully or in part).
- correct: true if the candidate is broadly aligned with the reference answer and does not \
contradict it. If the reference says the question is not answerable from the documents, the \
candidate is correct only if it says so.
- facts_supported: one boolean per reference fact, in order: true if the candidate states \
that fact.

Return JSON."""

FAITHFUL_SYSTEM = (
    "You check whether an answer is supported by the context passages it was written from. "
    "Use only the passages, not outside knowledge."
)

FAITHFUL_TEMPLATE = """Context passages:

{context}

Answer:
{answer}

List each factual claim the answer makes, and whether the passages support it. Statements that \
the answer lacks information are not claims. Return JSON."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "abstained": {"type": "boolean"},
        "correct": {"type": "boolean"},
        "facts_supported": {"type": "array", "items": {"type": "boolean"}},
    },
    "required": ["abstained", "correct", "facts_supported"],
}

FAITHFUL_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
                "required": ["claim", "supported"],
            },
        }
    },
    "required": ["claims"],
}


class JudgeError(RuntimeError):
    """The judge produced no usable JSON, even after the retry."""


def _structured(llm: OllamaChat, messages: list[dict[str, str]], schema: dict) -> tuple[dict, bool]:
    """JSON from the judge, and whether it came from the no-reasoning retry.

    Reasoning can consume the whole token budget on answers with many facts to check, leaving
    no JSON. When the config allows, the same request is retried once with reasoning off.
    """
    attempts = [None]
    if llm.config.retry_without_thinking and llm.config.think:
        attempts.append(False)
    last = ""
    for think in attempts:
        text = llm.complete(messages, schema=schema, think=think).text
        try:
            return json.loads(text), think is False
        except json.JSONDecodeError:
            last = text
    raise JudgeError(f"no valid JSON from judge after {len(attempts)} attempt(s): {last[:200]!r}")


class AnswerVerdict(BaseModel):
    abstained: bool
    correct: bool
    facts_supported: list[bool]
    facts_count_mismatch: bool = False
    no_think_retry: bool = False  # graded by the reasoning-off retry

    @property
    def completeness(self) -> float:
        return sum(self.facts_supported) / len(self.facts_supported) if self.facts_supported else 0


class FaithfulnessVerdict(BaseModel):
    claims: list[dict]
    no_think_retry: bool = False

    @property
    def score(self) -> float | None:
        """Share of claims supported; None when the answer makes no claims."""
        if not self.claims:
            return None
        return sum(bool(c["supported"]) for c in self.claims) / len(self.claims)


def judge_answer(
    llm: OllamaChat, question: str, gold: str, facts: list[str], answer: str
) -> AnswerVerdict:
    prompt = ANSWER_TEMPLATE.format(
        question=question,
        gold=gold,
        facts="\n".join(f"{i}. {f}" for i, f in enumerate(facts, 1)),
        answer=answer,
    )
    messages = [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": prompt}]
    raw, retried = _structured(llm, messages, ANSWER_SCHEMA)
    supported = [bool(x) for x in raw["facts_supported"]]
    mismatch = len(supported) != len(facts)
    # A judge that returns the wrong number of fact verdicts is padded with False / truncated.
    supported = (supported + [False] * len(facts))[: len(facts)]
    return AnswerVerdict(
        abstained=raw["abstained"],
        correct=raw["correct"],
        facts_supported=supported,
        facts_count_mismatch=mismatch,
        no_think_retry=retried,
    )


def judge_faithfulness(
    llm: OllamaChat, answer: str, retrieved: list[RetrievedChunk]
) -> FaithfulnessVerdict:
    prompt = FAITHFUL_TEMPLATE.format(context=format_context(retrieved), answer=answer)
    messages = [
        {"role": "system", "content": FAITHFUL_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    raw, retried = _structured(llm, messages, FAITHFUL_SCHEMA)
    return FaithfulnessVerdict(claims=raw["claims"], no_think_retry=retried)


CITATION_SYSTEM = (
    "You check whether the passages an answer cites support its claims. "
    "Use only the passages, not outside knowledge."
)

CITATION_TEMPLATE = """Cited passages:

{passages}

Claims:
{claims}

Judge every pair below. Each pair is one claim and one passage it cites:
{pairs}

Return JSON with:
- pairs: one entry per pair above, with its claim and passage numbers, and relevant: true if \
that passage on its own states at least part of the claim.
- claims: one entry per claim, with its claim number, and supported: true if the passages it \
cites, taken together, fully support the claim."""

CITATION_SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "integer"},
                    "passage": {"type": "integer"},
                    "relevant": {"type": "boolean"},
                },
                "required": ["claim", "passage", "relevant"],
            },
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "integer"},
                    "supported": {"type": "boolean"},
                },
                "required": ["claim", "supported"],
            },
        },
    },
    "required": ["pairs", "claims"],
}


class CitationVerdict(BaseModel):
    claims_supported: list[bool]  # per claim: its citations together fully support it
    citations_relevant: list[list[bool]]  # per claim, per citation: supports part of the claim
    count_mismatch: bool = False
    no_think_retry: bool = False


def judge_citations(
    llm: OllamaChat, claims: list[Claim], passages: list[RetrievedChunk]
) -> CitationVerdict:
    """Citation recall (claim level) and precision (per cited passage) for one answer.

    Verdicts are matched to (claim, passage) by the numbers the judge returns, not by list
    position; a pair or claim the judge leaves out counts as unsupported and sets
    count_mismatch.
    """
    if not claims:
        return CitationVerdict(claims_supported=[], citations_relevant=[])
    cited = sorted({n for c in claims for n in c.citations})
    passage_text = "\n\n".join(
        f"[{n}] source={passages[n - 1].chunk.source}\n{passages[n - 1].chunk.text}" for n in cited
    )
    claim_text = "\n".join(f"{i}. {c.text}" for i, c in enumerate(claims, 1))
    pair_text = "\n".join(
        f"- claim {i}, passage {n}" for i, c in enumerate(claims, 1) for n in c.citations
    )
    prompt = CITATION_TEMPLATE.format(passages=passage_text, claims=claim_text, pairs=pair_text)
    messages = [
        {"role": "system", "content": CITATION_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    raw, retried = _structured(llm, messages, CITATION_SCHEMA)
    pair_verdicts = {
        (p.get("claim"), p.get("passage")): bool(p.get("relevant")) for p in raw.get("pairs", [])
    }
    claim_verdicts = {c.get("claim"): bool(c.get("supported")) for c in raw.get("claims", [])}
    expected_pairs = {(i, n) for i, c in enumerate(claims, 1) for n in c.citations}
    mismatch = set(pair_verdicts) != expected_pairs or set(claim_verdicts) != set(
        range(1, len(claims) + 1)
    )
    relevant = [
        [pair_verdicts.get((i, n), False) for n in c.citations] for i, c in enumerate(claims, 1)
    ]
    return CitationVerdict(
        claims_supported=[claim_verdicts.get(i, False) for i in range(1, len(claims) + 1)],
        citations_relevant=relevant,
        count_mismatch=mismatch,
        no_think_retry=retried,
    )
