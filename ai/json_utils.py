"""
Multi-strategy JSON extraction for AI responses.

Used by `complete_json` implementations across providers. Models often
wrap JSON in markdown fences, prepend prose, or emit a JSON-shaped value
that's not strictly valid. We try several strategies before giving up.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


def extract_json_object(content: str) -> dict[str, Any]:
    """
    Try multiple strategies to extract a JSON OBJECT from `content`.

    Strategies (in order):
      1. json.loads(content) — works for clean JSON.
      2. Fenced ```json ... ``` or ``` ... ``` block.
      3. First balanced {...} substring (brace-counting).

    If a list-shaped value is parsed, it is wrapped as {"items": [...]}.

    Raises:
        ValueError: if no strategy produced a parseable object.
    """
    if not content or not content.strip():
        raise ValueError("Empty response content")

    # Strategy 1: direct parse.
    try:
        parsed = json.loads(content)
        return _normalize(parsed)
    except json.JSONDecodeError:
        pass

    # Strategy 2: fenced code block.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    if fence_match:
        inner = fence_match.group(1).strip()
        try:
            parsed = json.loads(inner)
            return _normalize(parsed)
        except json.JSONDecodeError:
            pass

    # Strategy 3: first balanced { ... } substring.
    obj = _first_balanced_object(content)
    if obj is not None:
        try:
            parsed = json.loads(obj)
            return _normalize(parsed)
        except json.JSONDecodeError:
            pass

    # Strategy 4: first balanced [ ... ] substring -> wrap as items.
    arr = _first_balanced_array(content)
    if arr is not None:
        try:
            parsed = json.loads(arr)
            return _normalize(parsed)
        except json.JSONDecodeError:
            pass

    snippet = content[:300].replace("\n", " ")
    raise ValueError(f"Could not extract JSON from response: {snippet!r}")


def _normalize(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"items": value}
    raise ValueError(f"Top-level JSON value is {type(value).__name__}, not object/array")


def _first_balanced_object(text: str) -> str | None:
    """Return the first balanced {...} substring, ignoring braces inside strings."""
    return _first_balanced(text, "{", "}")


def _first_balanced_array(text: str) -> str | None:
    return _first_balanced(text, "[", "]")


def _first_balanced(text: str, opener: str, closer: str) -> str | None:
    start = text.find(opener)
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            continue
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
