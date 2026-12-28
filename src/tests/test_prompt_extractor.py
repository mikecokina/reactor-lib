import json

import pytest
from PIL import Image, PngImagePlugin

from faceswapx.filtering.prompts import PromptExtractor


def _comfy_prompt(positive="portrait", negative="blur"):
    return {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": positive}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": negative}},
        "3": {
            "class_type": "KSampler",
            "inputs": {"positive": ["1", 0], "negative": ["2", 0]},
        },
    }


def test_extracts_webui_positive_and_negative_prompts():
    result = PromptExtractor.from_metadata({
        "parameters": "portrait of a person\nNegative prompt: blur, artifacts\nSteps: 20, Sampler: Euler",
    })

    assert result == {
        "format": "webui",
        "positive": ["portrait of a person"],
        "negative": ["blur, artifacts"],
        "warnings": [],
    }


def test_reports_missing_webui_negative_prompt():
    result = PromptExtractor.from_metadata({"parameters": "portrait"})

    assert result["positive"] == ["portrait"]
    assert result["negative"] == []
    assert any("No Negative prompt" in warning for warning in result["warnings"])


def test_extracts_comfyui_prompts_from_serialized_metadata():
    result = PromptExtractor.from_metadata({"prompt": json.dumps(_comfy_prompt())})

    assert result["format"] == "comfyui"
    assert result["positive"] == ["portrait"]
    assert result["negative"] == ["blur"]
    assert result["warnings"] == []


def test_extracts_comfyui_prompts_from_ui_workflow():
    workflow = {
        "nodes": [
            {
                "id": 1,
                "type": "CLIPTextEncode",
                "widgets_values": ["ui portrait"],
                "inputs": [],
            },
            {
                "id": 2,
                "type": "CLIPTextEncode",
                "widgets_values": ["ui blur"],
                "inputs": [],
            },
            {
                "id": 3,
                "type": "KSampler",
                "inputs": [
                    {"name": "positive", "link": 10, "type": "CONDITIONING"},
                    {"name": "negative", "link": 11, "type": "CONDITIONING"},
                ],
            },
        ],
        "links": [
            [10, 1, 0, 3, 0, "CONDITIONING"],
            [11, 2, 0, 3, 1, "CONDITIONING"],
        ],
    }

    result = PromptExtractor.from_metadata({"workflow": json.dumps(workflow)})

    assert result["format"] == "comfyui"
    assert result["positive"] == ["ui portrait"]
    assert result["negative"] == ["ui blur"]
    assert result["warnings"] == []


def test_extracts_prompt_metadata_from_png(tmp_path):
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text("parameters", "png portrait\nNegative prompt: png blur\nSteps: 10")
    image_path = tmp_path / "with-prompts.png"
    Image.new("RGB", (1, 1)).save(image_path, pnginfo=png_info)

    result = PromptExtractor().extract(image_path)

    assert result["format"] == "webui"
    assert result["positive"] == ["png portrait"]
    assert result["negative"] == ["png blur"]


def test_unknown_metadata_returns_warning():
    result = PromptExtractor.from_metadata({})

    assert result["format"] == "unknown"
    assert result["positive"] == []
    assert result["negative"] == []
    assert result["warnings"] == ["No supported prompt metadata was found."]


def test_rejects_non_png_images(tmp_path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (1, 1)).save(image_path, format="JPEG")

    with pytest.raises(ValueError, match="Expected a PNG"):
        PromptExtractor().extract(image_path)


def test_extract_json_serializes_the_result(tmp_path):
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text("parameters", "portrait\nNegative prompt: blur\nSteps: 10")
    image_path = tmp_path / "with-prompts.png"
    Image.new("RGB", (1, 1)).save(image_path, pnginfo=png_info)

    result = json.loads(PromptExtractor().extract_json(image_path))

    assert result["positive"] == ["portrait"]
    assert result["negative"] == ["blur"]
