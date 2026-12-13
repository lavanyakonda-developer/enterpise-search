import pytest

from entsearch.config import GeneratorConfig
from entsearch.eval.judge import JudgeError, _structured
from entsearch.generate.llm import LLMResult


class FakeLLM:
    def __init__(self, outputs: list[str], retry: int | None = 12288):
        self.config = GeneratorConfig(model="m", max_tokens=10, retry_max_tokens=retry)
        self.outputs = outputs
        self.budgets: list[int | None] = []

    def complete(self, messages, schema=None, max_tokens=None):
        self.budgets.append(max_tokens)
        return LLMResult(text=self.outputs.pop(0))


def test_retries_once_with_the_larger_budget():
    llm = FakeLLM(["", '{"ok": true}'])
    assert _structured(llm, [], {}) == {"ok": True}
    assert llm.budgets == [None, 12288]


def test_raises_after_retry_fails():
    with pytest.raises(JudgeError):
        _structured(FakeLLM(["", ""]), [], {})


def test_no_retry_without_a_retry_budget():
    llm = FakeLLM([""], retry=None)
    with pytest.raises(JudgeError):
        _structured(llm, [], {})
    assert llm.budgets == [None]
