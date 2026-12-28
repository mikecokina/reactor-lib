import json
from os import PathLike
from pathlib import Path
from typing import Any, Mapping

from PIL import Image
from PIL.PngImagePlugin import PngImageFile

from .comfyui import _ui_graph, extract_comfyui_prompts
from .result import DetailedPromptResult, PromptResult
from .webui import extract_webui_prompts


def _read_png_metadata(image_path: str | PathLike[str]) -> dict[str, str]:
    """Open a PNG from disk and read its text chunks, including trailing chunks."""
    with Image.open(Path(image_path)) as png:
        if not isinstance(png, PngImageFile):
            raise ValueError("Expected a PNG image.")
        png.load()  # PNG text chunks may appear after the image data.
        return dict(png.text)


def _decode_metadata(metadata: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Decode serialized ComfyUI graphs and report invalid JSON."""
    decoded_metadata = dict(metadata)
    warnings: list[str] = []
    for key in ("prompt", "workflow"):
        serialized_graph = decoded_metadata.get(key)
        if isinstance(serialized_graph, str):
            try:
                decoded_metadata[key] = json.loads(serialized_graph)
            except (ValueError, RecursionError):
                warnings.append(f"Could not decode ComfyUI {key} metadata as JSON.")
    return decoded_metadata, warnings


def extract_prompts(metadata: Mapping[str, Any]) -> DetailedPromptResult:
    """Dispatch decoded metadata to its format-specific prompt parser."""
    if isinstance(metadata.get("prompt"), dict) and metadata["prompt"]:
        return extract_comfyui_prompts(metadata["prompt"])
    workflow = metadata.get("workflow")
    if isinstance(workflow, dict) and isinstance(workflow.get("nodes"), list):
        return extract_comfyui_prompts(_ui_graph(workflow))
    if isinstance(metadata.get("parameters"), str):
        return extract_webui_prompts(metadata["parameters"])
    return {
        "format": "unknown",
        "positive": [],
        "negative": [],
        "warnings": ["No supported prompt metadata was found."],
    }


class PromptExtractor:
    """Read positive/negative prompt lists without evaluating workflow nodes."""

    def extract(self, image_path: str | PathLike[str]) -> PromptResult:
        """Open the PNG at image_path and return the prompts stored in its metadata.

        Raises OSError if the image cannot be opened or read, and ValueError
        if the image is not a PNG.
        """
        return self.from_metadata(_read_png_metadata(image_path))

    def extract_json(self, image_path: str | PathLike[str], *, indent: int | None = None) -> str:
        """Open the PNG at image_path and serialize its extracted prompts as JSON."""
        return json.dumps(self.extract(image_path), ensure_ascii=False, indent=indent)

    @staticmethod
    def from_metadata(metadata: Mapping[str, Any]) -> PromptResult:
        """Extract prompts from decoded metadata or raw PNG text chunks."""
        decoded_metadata, warnings = _decode_metadata(metadata)
        try:
            result = extract_prompts(decoded_metadata)
        except RecursionError:
            return {
                "format": "comfyui", "positive": [], "negative": [],
                "warnings": [*warnings, "ComfyUI workflow nesting exceeds the supported depth."],
            }
        return {
            "format": result["format"],
            "positive": list(dict.fromkeys(item["text"] for item in result["positive"])),
            "negative": list(dict.fromkeys(item["text"] for item in result["negative"])),
            "warnings": warnings + result["warnings"],
        }
