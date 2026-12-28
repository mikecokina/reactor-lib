from typing import Literal, TypedDict


PromptRole = Literal["positive", "negative"]
Link = tuple[str, int]


class DetailedPromptResult(TypedDict):
    """Prompt text with optional source node IDs and extraction warnings."""

    format: str
    positive: list[dict[str, str]]
    negative: list[dict[str, str]]
    warnings: list[str]


class PromptResult(TypedDict):
    """Extracted positive/negative prompt strings and any warnings."""

    format: str
    positive: list[str]
    negative: list[str]
    warnings: list[str]
