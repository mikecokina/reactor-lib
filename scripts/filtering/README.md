# PNG metadata extraction

## Prompt extraction

Use `PromptExtractor` from `scripts/filtering/prompt_extractor.py` in the
filtering pipeline. It opens the PNG and reads WebUI `parameters` or a ComfyUI
`prompt` or `workflow` graph.

```python
from scripts.filtering.prompt_extractor import PromptExtractor

result = PromptExtractor().extract("path/to/image.png")
```

For a quick manual test, set `TEST_IMAGE_PATH` at the bottom of
`prompt_extractor.py` and run the file.

```sh
python scripts/filtering/prompt_extractor.py
```

The result has `format`, `positive`, `negative`, and `warnings` fields.
`positive` and `negative` are lists of strings. An empty list means no text
was extracted for that role. The list `[""]` represents an explicitly empty
prompt. Use `extract_json()` when you need the serialized JSON string.

ComfyUI extraction traces positive and negative conditioning links back to
text encoders and connected text nodes such as `PrimitiveStringMultiline`.
It can resolve supported text operations from their saved inputs. Dynamic
nodes, unsupported graph layouts, and missing links can result in incomplete
output. Check `warnings` for reported extraction issues. Treat the extracted
text as a metadata signal when filtering images.
