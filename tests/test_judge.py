import pytest

from entsearch.config import GeneratorConfig
from entsearch.eval.judge import JudgeError, _structured
from entsearch.generate.llm import LLMResult


class FakeLLM:
    def __init__(self, outputs: list[str], think: bool = True, retry: bool = True):
        self.config = GeneratorConfig(model="m", think=think, retry_without_thinking=retry)
        self.outputs = outputs
        self.think_args: list[bool | None] = []

    def complete(self, messages, schema=None, think=None):
        self.think_args.append(think)
        return LLMResult(text=self.outputs.pop(0))


def test_first_attempt_success_is_not_flagged():
    llm = FakeLLM(['{"ok": true}'])
    assert _structured(llm, [], {}) == ({"ok": True}, False)
    assert llm.think_args == [None]


def test_retries_once_with_reasoning_off_and_flags_it():
    llm = FakeLLM(["", '{"ok": true}'])
    assert _structured(llm, [], {}) == ({"ok": True}, True)
    assert llm.think_args == [None, False]


def test_raises_after_retry_fails():
    with pytest.raises(JudgeError):
        _structured(FakeLLM(["", ""]), [], {})


@pytest.mark.parametrize("think,retry", [(True, False), (False, True)])
def test_no_retry_when_disabled_or_reasoning_already_off(think, retry):
    llm = FakeLLM([""], think=think, retry=retry)
    with pytest.raises(JudgeError):
        _structured(llm, [], {})
    assert llm.think_args == [None]
