#!/usr/bin/env python3
"""Extract prompt text from WebUI and ComfyUI PNG metadata."""

import json
import re
from os import PathLike
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, TypedDict

from PIL import Image
from PIL.PngImagePlugin import PngImageFile


_SETTINGS_LINE = re.compile(r"^Steps:\s*\d+(?:,|$)")
_TEXT_ENCODERS = {
    "CLIPTextEncode": ("text",),
    "CLIPTextEncodeSDXL": ("text_g", "text_l"),
    "CLIPTextEncodeSDXLRefiner": ("text",),
    "CLIPTextEncodeFlux": ("clip_l", "t5xxl"),
    "CLIPTextEncodeSD3": ("clip_l", "clip_g", "t5xxl"),
    "CLIPTextEncodeHunyuanDiT": ("bert", "mt5xl"),
}
_STRING_NODES = {"PrimitiveString", "PrimitiveStringMultiline", "String", "PrimitiveNode"}
_STRING_TRANSFORMS = {
    "CaseConverter": ("string", "mode"),
    "StringConcatenate": ("string_a", "string_b", "delimiter"),
    "StringReplace": ("string", "find", "replace"),
    "StringTrim": ("string", "mode"),
    "StringSubstring": ("string",),
}
_CASE_OPERATIONS = {
    "UPPERCASE": str.upper,
    "lowercase": str.lower,
    "Capitalize": str.capitalize,
    "Title Case": str.title,
}
_MAX_DERIVED_TEXT = 65_536
_CONDITIONING_NODES = {
    "ConditioningCombine",
    "ConditioningAverage",
    "ConditioningConcat",
    "ConditioningSetArea",
    "ConditioningSetAreaPercentage",
    "ConditioningSetAreaStrength",
    "ConditioningSetMask",
    "ConditioningSetTimestepRange",
    "ConditioningMultiply",
    "ControlNetApply",
    "FluxGuidance",
    "FluxDisableGuidance",
    "FluxKontextMultiReferenceLatentMethod",
}
_PAIRED_CONDITIONING_NODES = {"ControlNetApplyAdvanced", "InpaintModelConditioning"}
_GUIDER_INPUTS = {
    "BasicGuider": (("conditioning",), ()),
    "DualCFGGuider": (("cond1", "cond2"), ("negative",)),
    "DualModelGuider": (("positive",), ("negative",)),
}
_PromptRole = Literal["positive", "negative"]
_Link = tuple[str, int]


_TEXT_WIDGETS = {
    "CLIPTextEncode": ("text",),
    "CLIPTextEncodeSDXL": (None, None, None, None, None, None, "text_g", "text_l"),
    "CLIPTextEncodeSDXLRefiner": (None, None, None, "text"),
    "CLIPTextEncodeFlux": ("clip_l", "t5xxl"),
    "CLIPTextEncodeSD3": ("clip_l", "clip_g", "t5xxl"),
    "CLIPTextEncodeHunyuanDiT": ("bert", "mt5xl"),
    **_STRING_TRANSFORMS,
    "StringSubstring": ("string", "start", "end"),
}


def _records(value: object) -> Iterator[dict[str, Any]]:
    """Yield the object entries in a workflow array."""
    if isinstance(value, list):
        yield from (entry for entry in value if isinstance(entry, dict))


def _links(workflow: Mapping[str, Any]) -> dict[str, tuple[str, int]]:
    """Index UI links by ID in either supported serialization format."""
    links: dict[str, tuple[str, int]] = {}
    entries = workflow.get("links")
    if isinstance(entries, list):
        for entry in entries:
            if isinstance(entry, list) and len(entry) >= 3:
                link_id, origin, slot = entry[:3]
            elif isinstance(entry, dict):
                link_id, origin, slot = (entry.get(key) for key in ("id", "origin_id", "origin_slot"))
            else:
                continue
            if isinstance(link_id, (int, str)) and isinstance(origin, (int, str)) and isinstance(slot, int):
                links[str(link_id)] = (str(origin), slot)
    return links


def _ui_graph(workflow: Mapping[str, Any]) -> dict[str, Any]:
    """Translate UI workflows, including instantiated subgraphs, to API nodes."""
    definitions = workflow.get("definitions")
    subgraphs = {
        entry["id"]: entry
        for entry in _records(definitions.get("subgraphs") if isinstance(definitions, dict) else None)
        if isinstance(entry.get("id"), str)
    }
    graph: dict[str, Any] = {}

    def expand(
        scope: Mapping[str, Any],
        prefix: str = "",
        bindings: Mapping[int, Any] | None = None,
        ancestors: tuple[str, ...] = (),
    ) -> dict[int, Any]:
        """Flatten one workflow instance and resolve its exported links."""
        nodes = {
            str(node["id"]): node for node in _records(scope.get("nodes"))
            if isinstance(node.get("id"), (int, str))
        }
        links = _links(scope)
        input_node = scope.get("inputNode")
        input_id = str(input_node.get("id")) if isinstance(input_node, dict) else None

        def source(link_id: object) -> Any:
            """Resolve a UI link to a namespaced reference or bound input."""
            if not isinstance(link_id, (int, str)):
                return [f"{prefix}invalid-link", 0]
            endpoint = links.get(str(link_id))
            if endpoint is None:
                return [f"{prefix}missing-link:{link_id}", 0]
            origin, origin_slot = endpoint
            if origin == input_id and bindings is not None:
                return bindings.get(origin_slot, [f"{prefix}unbound-input:{origin_slot}", 0])
            origin_type = nodes.get(origin, {}).get("type")
            if isinstance(origin_type, str) and origin_type in subgraphs:
                return [f"{prefix}{origin}/output:{origin_slot}", 0]
            return [f"{prefix}{origin}", origin_slot]

        for node_id, node in nodes.items():
            if node.get("mode") in (2, 4):
                continue
            node_type = node.get("type")
            if not isinstance(node_type, str):
                continue
            entries = list(_records(node.get("inputs")))
            named = node.get("widgets_values_named")
            widgets = node.get("widgets_values")
            if isinstance(widgets, dict):
                inputs = dict(widgets)
            else:
                inputs = {}
            if isinstance(named, dict):
                inputs.update(named)

            subgraph = subgraphs.get(node_type)
            ports = list(_records(subgraph.get("inputs"))) if subgraph else []
            if isinstance(widgets, list):
                if subgraph:
                    names = [port.get("name") for port in ports]
                    if len(names) != len(widgets):
                        names = []
                elif node_type in _STRING_NODES:
                    names = ("value",)
                else:
                    names = _TEXT_WIDGETS.get(node_type, ())
                for name, value in zip(names, widgets):
                    if not isinstance(name, str):
                        continue
                    if isinstance(value, str) or (
                        node_type == "StringSubstring" and name in ("start", "end") and isinstance(value, int)
                    ):
                        inputs.setdefault(name, value)
            for entry in entries:
                name = entry.get("name")
                if isinstance(name, str) and entry.get("link") is not None:
                    inputs[name] = source(entry["link"])

            qualified_id = f"{prefix}{node_id}"
            if subgraph:
                if node_type in ancestors:
                    continue
                subgraph_bindings = {
                    slot: inputs[port["name"]] for slot, port in enumerate(ports)
                    if isinstance(port.get("name"), str) and port["name"] in inputs
                }
                subgraph_outputs = expand(subgraph, f"{qualified_id}/", subgraph_bindings, (*ancestors, node_type))
                for slot, output in subgraph_outputs.items():
                    graph[f"{qualified_id}/output:{slot}"] = {
                        "class_type": "Reroute", "inputs": {"input": output}
                    }
                continue

            if node_type == "Reroute":
                for entry in entries:
                    if entry.get("link") is not None:
                        inputs["input"] = source(entry["link"])
                        break
            graph[qualified_id] = {
                "class_type": node_type,
                "inputs": inputs,
                "conditioning_inputs": [
                    entry["name"] for entry in entries
                    if entry.get("type") == "CONDITIONING" and isinstance(entry.get("name"), str)
                ],
            }

        outputs = {}
        for slot, output in enumerate(_records(scope.get("outputs"))):
            link_ids = output.get("linkIds")
            if isinstance(link_ids, list) and link_ids:
                outputs[slot] = source(link_ids[0])
        return outputs

    expand(workflow)
    return graph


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


class _DetailedPromptResult(TypedDict):
    """Prompt texts with optional source node IDs."""

    format: str
    positive: list[dict[str, str]]
    negative: list[dict[str, str]]
    warnings: list[str]


def _webui_prompts(parameters: str) -> _DetailedPromptResult:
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


def _transform_text(node_type: str, values: list[str], inputs: Mapping[str, Any]) -> str | None:
    """Resolve a supported string operation with bounded output."""
    if node_type == "CaseConverter":
        original, mode = values
        operation = _CASE_OPERATIONS.get(mode)
        if operation is not None:
            return operation(original)
    elif node_type == "StringConcatenate":
        left, right, delimiter = values
        if len(left) + len(right) + len(delimiter) <= _MAX_DERIVED_TEXT:
            return delimiter.join((left, right))
    elif node_type == "StringReplace":
        original, search, replacement = values
        result_length = len(original) + original.count(search) * (len(replacement) - len(search))
        if result_length <= _MAX_DERIVED_TEXT:
            return original.replace(search, replacement)
    elif node_type == "StringTrim":
        original, mode = values
        if mode == "Both":
            return original.strip()
        if mode == "Left":
            return original.lstrip()
        if mode == "Right":
            return original.rstrip()
    elif node_type == "StringSubstring":
        start, end = inputs.get("start"), inputs.get("end")
        if isinstance(start, int) and isinstance(end, int):
            return values[0][start:end]
    return None


def _comfy_prompts(graph: Mapping[str, Any]) -> _DetailedPromptResult:
    """Trace ComfyUI conditioning branches back to their prompt texts."""
    prompts: dict[_PromptRole, list[dict[str, str]]] = {"positive": [], "negative": []}
    warnings: list[str] = []
    warned: set[str] = set()
    seen: dict[_PromptRole, set[_Link]] = {"positive": set(), "negative": set()}
    text_cache: dict[tuple[_PromptRole, _Link], str | None] = {}

    def warn(message: str) -> None:
        """Record a warning on its first occurrence."""
        if message not in warned:
            warned.add(message)
            warnings.append(message)

    def upstream_link(value: object) -> _Link | None:
        """Return the upstream node ID and output slot for a ComfyUI link."""
        if isinstance(value, (list, tuple)) and len(value) == 2:
            origin, slot = value
            if isinstance(origin, (str, int)) and isinstance(slot, int):
                return str(origin), slot
        return None

    def read_text(value: object, role: _PromptRole, visited: set[_Link]) -> str | None:
        """Read a literal or resolve a statically identifiable string output."""
        if isinstance(value, str):
            return value
        link = upstream_link(value)
        if link is None:
            return None
        node_id, slot = link
        if link in visited:
            warn(f"Cycle detected at text node {node_id} while resolving {role}.")
            return None
        cache_key = (role, link)
        if cache_key in text_cache:
            return text_cache[cache_key]
        node = graph.get(node_id)
        if not isinstance(node, dict):
            warn(f"Missing text node {node_id} while resolving {role}.")
            return None
        inputs = node.get("inputs")
        node_type = node.get("class_type")
        if not isinstance(inputs, dict) or not isinstance(node_type, str) or slot != 0:
            warn(f"Unsupported text output {slot} on node {node_id} while resolving {role}.")
            return None
        next_path = visited | {link}
        text = None
        if node_type in _STRING_NODES:
            text = read_text(inputs.get("value"), role, next_path)
        elif node_type == "Reroute":
            text = read_text(inputs.get("input"), role, next_path)
        elif node_type in _STRING_TRANSFORMS:
            values = []
            for name in _STRING_TRANSFORMS[node_type]:
                default = "" if name == "delimiter" else None
                argument = read_text(inputs.get(name, default), role, next_path)
                if argument is None:
                    break
                values.append(argument)
            else:
                text = _transform_text(node_type, values, inputs)
        else:
            warn(f"Unsupported dynamic text node {node_id} ({node_type}) for {role}.")
        text_cache[cache_key] = text
        return text

    def resolve_text(value: object, role: _PromptRole, root: str) -> None:
        """Collect resolved text and attribute it to its conditioning node."""
        text = read_text(value, role, set())
        if text is None:
            warn(f"Cannot resolve {role} text at node {root}.")
        else:
            prompts[role].append({"text": text, "node_id": root})

    def visit(value: object, role: _PromptRole, visited: set[_Link]) -> None:
        """Visit an upstream conditioning output once per prompt role."""
        link = upstream_link(value)
        if link is None:
            if isinstance(value, str):
                prompts[role].append({"text": value})
            else:
                warn(f"Cannot resolve {role} conditioning input.")
            return
        node_id, output_slot = link
        if link in visited:
            warn(f"Cycle detected at node {node_id} while resolving {role}.")
            return
        if link in seen[role]:
            return
        seen[role].add(link)
        node = graph.get(node_id)
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            warn(f"Missing or invalid conditioning node {node_id} for {role}.")
            return
        node_type = node.get("class_type")
        inputs = node["inputs"]
        if not isinstance(node_type, str):
            warn(f"Missing or invalid class type on conditioning node {node_id} for {role}.")
            return
        if node_type == "ConditioningZeroOut":
            return
        next_path = visited | {link}
        if node_type == "Reroute":
            visit(inputs.get("input"), role, next_path)
            return
        if node_type in _PAIRED_CONDITIONING_NODES:
            if output_slot in (0, 1):
                paired_input = ("positive", "negative")[output_slot]
                visit(inputs.get(paired_input), role, next_path)
            else:
                warn(f"Output {output_slot} on node {node_id} ({node_type}) is not a conditioning output.")
            return
        if node_type in _TEXT_ENCODERS:
            for name in _TEXT_ENCODERS[node_type]:
                if name in inputs:
                    resolve_text(inputs[name], role, node_id)
                else:
                    warn(f"Missing {name} on text encoder node {node_id}.")
            return
        typed_inputs = node.get("conditioning_inputs")
        if not isinstance(typed_inputs, list):
            typed_inputs = ()
        conditioning = [
            value for key, value in inputs.items()
            if isinstance(key, str) and (key.startswith("conditioning") or key in typed_inputs)
            and upstream_link(value) is not None
        ]
        text_fields = {"text", "prompt", "text_g", "text_l", "clip_g", "clip_l", "t5xxl"}
        custom_text = [name for name in inputs if name in text_fields]
        if custom_text:
            warn(f"Reading named text inputs on unsupported node {node_id} ({node_type}); extraction may be incomplete.")
            for name in custom_text:
                resolve_text(inputs[name], role, node_id)
        if conditioning or node_type in _CONDITIONING_NODES:
            if node_type not in _CONDITIONING_NODES:
                warn(f"Following conditioning links on unsupported node {node_id} ({node_type}); extraction may be incomplete.")
            elif not conditioning:
                warn(f"No conditioning inputs found on node {node_id} ({node_type}).")
            for upstream in conditioning:
                visit(upstream, role, next_path)
            return
        elif not custom_text:
            warn(f"Unsupported conditioning node {node_id} ({node_type}) for {role}.")

    roots = 0
    for candidate in graph.values():
        if not isinstance(candidate, dict):
            continue
        candidate_inputs = candidate.get("inputs")
        if not isinstance(candidate_inputs, dict):
            continue
        candidate_type = candidate.get("class_type")
        if not isinstance(candidate_type, str) or candidate_type in _PAIRED_CONDITIONING_NODES:
            continue
        if candidate_type in _GUIDER_INPUTS:
            roots += 1
            positive_inputs, negative_inputs = _GUIDER_INPUTS[candidate_type]
            for input_name in positive_inputs:
                visit(candidate_inputs.get(input_name), "positive", set())
            for input_name in negative_inputs:
                negative_value = candidate_inputs.get(input_name)
                if negative_value is not None or candidate_type != "DualModelGuider":
                    visit(negative_value, "negative", set())
        elif "positive" in candidate_inputs and "negative" in candidate_inputs:
            roots += 1
            visit(candidate_inputs["positive"], "positive", set())
            visit(candidate_inputs["negative"], "negative", set())
    if not roots:
        warn("No supported node with prompt conditioning inputs was found.")

    return {
        "format": "comfyui",
        "positive": _unique_prompts(prompts["positive"]),
        "negative": _unique_prompts(prompts["negative"]),
        "warnings": warnings,
    }


def _unique_prompts(prompts: list[dict[str, str]]) -> list[dict[str, str]]:
    """Deduplicate prompt entries while keeping graph traversal order."""
    unique = {}
    for prompt in prompts:
        identity = (prompt["text"], prompt.get("node_id"))
        unique.setdefault(identity, prompt)
    return list(unique.values())


def extract_prompts(metadata: Mapping[str, Any]) -> _DetailedPromptResult:
    """Extract known prompt texts, reporting anything that could not be resolved."""
    if isinstance(metadata.get("prompt"), dict) and metadata["prompt"]:
        return _comfy_prompts(metadata["prompt"])
    workflow = metadata.get("workflow")
    if isinstance(workflow, dict) and isinstance(workflow.get("nodes"), list):
        return _comfy_prompts(_ui_graph(workflow))
    if isinstance(metadata.get("parameters"), str):
        return _webui_prompts(metadata["parameters"])
    return {
        "format": "unknown",
        "positive": [],
        "negative": [],
        "warnings": ["No supported prompt metadata was found."],
    }


class PromptResult(TypedDict):
    """Extracted prompt texts and any metadata or graph warnings."""

    format: str
    positive: list[str]
    negative: list[str]
    warnings: list[str]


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
