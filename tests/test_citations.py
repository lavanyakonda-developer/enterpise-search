import json

from entsearch.config import GeneratorConfig
from entsearch.eval.judge import judge_citations
from entsearch.eval.records import EvalRecord, citation_summary
from entsearch.generate.citations import (
    ABSTAIN_TEXT,
    PARTIAL_TEXT,
    generate_cited,
    render,
    validate,
)
from entsearch.generate.llm import LLMResult
from entsearch.models import Chunk, Claim, RetrievedChunk


def passages(n: int) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(
                chunk_id=f"c{i}",
                doc_key=f"slack/x:d{i}",
                doc_id=f"d{i}",
                source="slack",
                text=f"passage {i}",
                position=0,
                chunk_strategy="fixed",
                token_count=2,
            ),
            score=1.0,
            rank=i,
            retriever="test",
        )
        for i in range(1, n + 1)
    ]


class FakeLLM:
    def __init__(self, outputs: list[str]):
        self.outputs = outputs
        self.calls: list[list[dict]] = []

    def complete(self, messages, schema=None):
        self.calls.append(messages)
        return LLMResult(text=self.outputs.pop(0), prompt_tokens=10, completion_tokens=5)


def answer(*claims, abstained=False) -> str:
    return json.dumps(
        {"abstained": abstained, "claims": [{"text": t, "citations": c} for t, c in claims]}
    )


# validate


def test_validate_keeps_valid_citations_and_dedupes():
    claims, problems, dropped = validate(
        {"claims": [{"text": "A", "citations": [2, 2, 1]}]}, n_passages=3
    )
    assert claims == [Claim(text="A", citations=[2, 1])]
    assert problems == [] and dropped == []


def test_validate_strips_out_of_range_citation_but_keeps_claim():
    claims, problems, dropped = validate(
        {"claims": [{"text": "A", "citations": [1, 7]}]}, n_passages=5
    )
    assert claims == [Claim(text="A", citations=[1])]
    assert len(problems) == 1 and "[7]" in problems[0]
    assert dropped == []


def test_validate_drops_claim_without_valid_citation():
    claims, problems, dropped = validate(
        {"claims": [{"text": "A", "citations": []}, {"text": "B", "citations": [0]}]},
        n_passages=5,
    )
    assert claims == []
    assert dropped == ["A", "B"]
    assert len(problems) == 3  # A uncited; B out of range and then uncited


def test_validate_skips_empty_claims():
    claims, problems, _ = validate({"claims": [{"text": "  ", "citations": [1]}]}, 5)
    assert claims == [] and problems == ["claim 1 is empty"]


# render


def test_render_with_and_without_markers():
    claims = [Claim(text="A.", citations=[1, 3]), Claim(text="B.", citations=[2])]
    assert render(claims, abstained=False) == "A. [1] [3] B. [2]"
    assert render(claims, abstained=False, markers=False) == "A. B."


def test_render_abstention_and_partial():
    assert render([], abstained=True) == ABSTAIN_TEXT
    partial = render([Claim(text="A.", citations=[1])], abstained=True, markers=False)
    assert partial == f"A. {PARTIAL_TEXT}"


# generate_cited


def test_valid_first_answer_needs_no_retry():
    llm = FakeLLM([answer(("A", [1]))])
    abstained, claims, check, results = generate_cited(llm, "q", passages(3), retry=True)
    assert not abstained and claims == [Claim(text="A", citations=[1])]
    assert not check.retried and check.first_problems == [] and len(results) == 1


def test_retry_sends_problems_and_uses_corrected_answer():
    llm = FakeLLM([answer(("A", [9])), answer(("A", [2]))])
    _, claims, check, results = generate_cited(llm, "q", passages(3), retry=True)
    assert claims == [Claim(text="A", citations=[2])]
    assert check.retried and check.first_problems and check.final_problems == []
    assert len(results) == 2
    feedback = llm.calls[1][-1]["content"]
    assert "[9]" in feedback and "from 1 to 3" in feedback


def test_claims_still_invalid_after_retry_are_dropped():
    llm = FakeLLM([answer(("A", [])), answer(("A", []), ("B", [1]))])
    _, claims, check, _ = generate_cited(llm, "q", passages(3), retry=True)
    assert claims == [Claim(text="B", citations=[1])]
    assert check.dropped_claims == ["A"] and check.final_problems


def test_no_retry_when_disabled():
    llm = FakeLLM([answer(("A", []), ("B", [1]))])
    _, claims, check, _ = generate_cited(llm, "q", passages(3), retry=False)
    assert claims == [Claim(text="B", citations=[1])]
    assert not check.retried and check.final_problems == check.first_problems


def test_unparseable_output_is_an_abstention():
    llm = FakeLLM(["not json", "still not json"])
    abstained, claims, check, _ = generate_cited(llm, "q", passages(3), retry=True)
    assert abstained and claims == [] and check.retried


def test_all_claims_dropped_counts_as_abstention():
    llm = FakeLLM([answer(("A", []))])
    abstained, claims, _, _ = generate_cited(llm, "q", passages(3), retry=False)
    assert abstained and claims == []


# citation judge


class FakeJudge:
    def __init__(self, output: dict):
        self.config = GeneratorConfig(model="judge", think=False)
        self.output = output
        self.prompts: list[str] = []

    def complete(self, messages, schema=None, think=None):
        self.prompts.append(messages[-1]["content"])
        return LLMResult(text=json.dumps(self.output))


def test_judge_citations_matches_verdicts_by_id_not_position():
    claims = [Claim(text="A", citations=[1, 3]), Claim(text="B", citations=[3])]
    judge = FakeJudge(
        {
            "pairs": [  # out of order on purpose
                {"claim": 2, "passage": 3, "relevant": True},
                {"claim": 1, "passage": 3, "relevant": False},
                {"claim": 1, "passage": 1, "relevant": True},
            ],
            "claims": [{"claim": 2, "supported": True}, {"claim": 1, "supported": False}],
        }
    )
    verdict = judge_citations(judge, claims, passages(4))
    assert verdict.citations_relevant == [[True, False], [True]]
    assert verdict.claims_supported == [False, True]
    assert not verdict.count_mismatch
    prompt = judge.prompts[0]
    assert "passage 1" in prompt and "passage 3" in prompt and "passage 2" not in prompt
    assert "- claim 1, passage 3" in prompt and "- claim 2, passage 3" in prompt


def test_judge_citations_missing_verdicts_count_as_unsupported():
    claims = [Claim(text="A", citations=[1, 2])]
    judge = FakeJudge({"pairs": [{"claim": 1, "passage": 2, "relevant": True}], "claims": []})
    verdict = judge_citations(judge, claims, passages(2))
    assert verdict.citations_relevant == [[False, True]]
    assert verdict.claims_supported == [False]
    assert verdict.count_mismatch


def test_judge_citations_skips_answers_without_claims():
    judge = FakeJudge({})
    verdict = judge_citations(judge, [], passages(2))
    assert verdict.claims_supported == [] and judge.prompts == []


# summary


def record(**kw) -> EvalRecord:
    base = dict(
        question_id="q",
        question_type="basic",
        source_types=["slack"],
        gold_ids=["d1"],
        retrieved_doc_ids=["d1"],
        retrieve_ms=1.0,
        correct=True,
    )
    return EvalRecord(**base | kw)


def test_citation_summary_micro_averages_claims_and_citations():
    rs = [
        record(
            claims=[{"text": "A", "citations": [1]}, {"text": "B", "citations": [1, 2]}],
            cite_retried=False,
            claims_supported=[True, False],
            citations_relevant=[[True], [True, False]],
        ),
        record(
            claims=[{"text": "C", "citations": [1]}],
            cite_retried=True,
            dropped_claims=["D"],
            claims_supported=[True],
            citations_relevant=[[True]],
        ),
    ]
    s = citation_summary(rs)
    assert s["uncited_claims"] == 0 and s["dropped_claims"] == 1
    assert s["citation_recall"] == round(2 / 3, 4)
    assert s["citation_precision"] == 0.75
    assert s["citation_retry_rate"] == 0.5 and s["claims_per_answer"] == 1.5


def test_citation_summary_empty_for_plain_runs():
    assert citation_summary([record()]) == {}


def test_scope_rule_only_added_when_enabled():
    from entsearch.generate.citations import SCOPE_RULE, cited_messages

    assert SCOPE_RULE not in cited_messages("q", passages(2))[0]["content"]
    assert cited_messages("q", passages(2), scope_rule=True)[0]["content"].endswith(SCOPE_RULE)
