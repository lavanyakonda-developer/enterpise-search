import pytest

from entsearch.eval.grades import parse_facts


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1,3", {1, 3}),
        (" 2, 4 ", {2, 4}),
        ("none", set()),
        ("None", set()),
        ("", None),
        ("   ", None),
    ],
)
def test_parse_facts(value: str, expected: set[int] | None) -> None:
    assert parse_facts(value) == expected
