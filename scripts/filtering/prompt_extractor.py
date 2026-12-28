#!/usr/bin/env python3
"""Compatibility entry point for the packaged prompt extractor."""

from pathlib import Path

from faceswapx.filtering.prompt_extractor import PromptExtractor, PromptResult, extract_prompts

__all__ = ["PromptExtractor", "PromptResult", "extract_prompts"]


if __name__ == "__main__":
    test_image_path = Path(
        "/home/mike/Work/projects/reactor-lib/scripts/filtering/images/cyber/cyber8/ComfyUI_00000_.png"
    )
    print(PromptExtractor().extract_json(test_image_path, indent=2))
