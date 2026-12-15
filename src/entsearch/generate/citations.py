"""Cited answers: claims with passage citations, a validator, and one corrective retry.

The model returns JSON: an abstention flag and a list of claims, each citing passage numbers
as shown in the prompt (1..n). The validator removes citations to passages that do not exist,
and drops claims left with no valid citation, so every claim in the final answer is cited.
"""

from __future__ import annotations

import json
from typing import Protocol

from entsearch.generate.llm import LLMResult
from entsearch.models import CitationCheck, Claim, RetrievedChunk
from entsearch.tracing import Attr, Kind, span

CITED_SYSTEM = (
    "You answer questions about a company using only the numbered context passages provided.\n"
    "- Write the answer as a list of short factual claims. Each claim cites the numbers of the "
    "passages that state it.\n"
    "- Cite only passages that state the claim, usually one or two. Do not cite a passage just "
    "because it is on the same topic.\n"
    "- Use only facts stated in the passages. Do not add outside knowledge.\n"
    "- If passages disagree (for example an older and a newer value), state each version as its "
    "own claim with its own citation, and say which is newer when the passages show it.\n"
    "- If the passages do not contain the answer, set abstained to true and return no claims. "
    "If they answer only part of the question, answer that part and set abstained to true."
)

CITED_SCHEMA = {
    "type": "object",
    "properties": {
        "abstained": {"type": "boolean"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "citations"],
            },
        },
    },
    "required": ["abstained", "claims"],
}

# Optional rule against answering from a passage about a similar but different subject.
SCOPE_RULE = (
    "\n- Before answering, check that the passages are about the specific thing the question "
    "names (the same customer, product, project, person, conversation or document). A passage "
    "about a similar but different thing does not answer the question. If no passage is about "
    "it, set abstained to true and return no claims."
)

ABSTAIN_TEXT = "I don't have enough information in the available documents to answer this."
PARTIAL_TEXT = "The documents don't cover the rest of the question."


class Completer(Protocol):
    def complete(self, messages: list[dict[str, str]], schema: dict | None = None) -> LLMResult: ...


def format_numbered(chunks: list[RetrievedChunk]) -> str:
    """Context passages numbered 1..n in the order given (the numbers the model cites)."""
    blocks = []
    for i, rc in enumerate(chunks, 1):
        c = rc.chunk
        blocks.append(f"[{i}] source={c.source} title={c.metadata.get('title', '')!r}\n{c.text}")
    return "\n\n".join(blocks)


def cited_messages(
    question: str, chunks: list[RetrievedChunk], scope_rule: bool = False
) -> list[dict[str, str]]:
    system = CITED_SYSTEM + (SCOPE_RULE if scope_rule else "")
    user = f"Context passages:\n\n{format_numbered(chunks)}\n\nQuestion: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse(text: str) -> tuple[dict | None, str | None]:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return None, "the output was not valid JSON"
    if not isinstance(raw, dict) or not isinstance(raw.get("claims"), list):
        return None, "the output did not match the schema"
    return raw, None


def validate(raw: dict, n_passages: int) -> tuple[list[Claim], list[str], list[str]]:
    """Keep valid citations; drop claims without one.

    Returns (claims, problems, dropped claim texts). Problems are phrased for the model, since
    they are sent back on the retry.
    """
    claims, problems, dropped = [], [], []
    for i, item in enumerate(raw["claims"], 1):
        text = str(item.get("text", "")).strip()
        if not text:
            problems.append(f"claim {i} is empty")
            continue
        cited = item.get("citations") or []
        valid = list(dict.fromkeys(c for c in cited if isinstance(c, int) and 1 <= c <= n_passages))
        invalid = [c for c in cited if c not in valid]
        if invalid:
            problems.append(
                f"claim {i} cites {invalid}, but only passages 1-{n_passages} exist: {text!r}"
            )
        if not valid:
            problems.append(f"claim {i} has no valid citation: {text!r}")
            dropped.append(text)
            continue
        claims.append(Claim(text=text, citations=valid))
    return claims, problems, dropped


def render(claims: list[Claim], abstained: bool, markers: bool = True) -> str:
    """Answer text from claims, with [n] citation markers unless markers=False."""
    parts = [c.text + ("".join(f" [{n}]" for n in c.citations) if markers else "") for c in claims]
    if abstained:
        parts.append(PARTIAL_TEXT if claims else ABSTAIN_TEXT)
    return " ".join(parts)


def _checked(
    raw: dict | None, error: str | None, n_passages: int, name: str
) -> tuple[list[Claim], list[str], list[str]]:
    """validate() inside a guardrail span; unparsed output counts as one problem."""
    with span(name, Kind.GUARDRAIL) as s:
        claims, problems, dropped = validate(raw, n_passages) if raw else ([], [error], [])
        s.set_attribute("citations.claims", len(claims))
        s.set_attribute("citations.problems", [p for p in problems if p])
        s.set_attribute("citations.dropped", dropped)
        s.set_attribute(Attr.OUTPUT_VALUE, "ok" if not problems else "; ".join(map(str, problems)))
    return claims, problems, dropped


def generate_cited(
    llm: Completer,
    question: str,
    chunks: list[RetrievedChunk],
    retry: bool,
    scope_rule: bool = False,
) -> tuple[bool, list[Claim], CitationCheck, list[LLMResult]]:
    """Ask for cited claims; on validator problems, retry once with the problems listed.

    Claims still invalid after the retry are dropped. Output that never parses, or leaves no
    valid claim, counts as an abstention.
    """
    messages = cited_messages(question, chunks, scope_rule)
    result = llm.complete(messages, schema=CITED_SCHEMA)
    results = [result]
    raw, error = parse(result.text)
    claims, problems, dropped = _checked(raw, error, len(chunks), "validate_citations")
    check = CitationCheck(first_problems=problems)
    if problems and retry:
        feedback = (
            "Your answer had these problems:\n"
            + "\n".join(f"- {p}" for p in problems)
            + f"\nReturn the full answer again. Every claim must cite at least one passage "
            f"number from 1 to {len(chunks)}."
        )
        retry_messages = messages + [
            {"role": "assistant", "content": result.text},
            {"role": "user", "content": feedback},
        ]
        result = llm.complete(retry_messages, schema=CITED_SCHEMA)
        results.append(result)
        raw2, error2 = parse(result.text)
        if raw2 is not None:
            raw = raw2
            claims, problems, dropped = _checked(raw, None, len(chunks), "validate_retry")
        else:
            problems = [error2]  # keep the first attempt's valid claims
        check.retried = True
    check.final_problems = problems
    check.dropped_claims = dropped
    # No surviving claims means nothing is asserted: that is an abstention either way.
    abstained = (bool(raw.get("abstained")) if raw else True) or not claims
    return abstained, claims, check, results
