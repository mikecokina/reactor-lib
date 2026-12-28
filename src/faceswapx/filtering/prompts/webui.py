import re

from .result import DetailedPromptResult


_SETTINGS_LINE = re.compile(r"^Steps:\s*\d+(?:,|$)")


def extract_webui_prompts(parameters: str) -> DetailedPromptResult:
    """Split WebUI parameters into prompt text and generation settings."""
    lines = parameters.rstrip().splitlines()
    if lines and _SETTINGS_LINE.match(lines[-1].lstrip()):
        lines.pop()
        warnings = []
    else:
        warnings = ["No standard WebUI settings line was found; prompt boundaries may be uncertain."]
    text = "\n".join(lines)
    match = re.search(r"(?:^|\n)Negative prompt:\s*", text)
    if match:
        positive = text[:match.start()].strip()
        negative = text[match.end():].strip()
    else:
        positive = text.strip()
        negative = None
        warnings.append("No Negative prompt field was found; its value is unknown.")
    return {
        "format": "webui",
        "positive": [{"text": positive}],
        "negative": [] if negative is None else [{"text": negative}],
        "warnings": warnings,
    }
