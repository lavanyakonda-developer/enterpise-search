"""Parsing for hand-graded calibration fields."""

from __future__ import annotations

NONE_TOKENS = {"none", "-"}


def parse_facts(value: str) -> set[int] | None:
    """Parse a supported-facts cell.

    Returns None for a blank cell (facts not graded), an empty set for "none",
    and the set of 1-based fact numbers for a list such as "1,3".
    """
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned in NONE_TOKENS:
        return set()
    return {int(x) for x in cleaned.replace(" ", "").split(",") if x}
