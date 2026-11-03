from __future__ import annotations

import json
import re
from typing import Any


def _names_from_json(value: Any) -> list[str]:
    names: list[str] = []
    if isinstance(value, dict):
        for key in ("name", "tool", "tool_name", "function"):
            item = value.get(key)
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict) and isinstance(item.get("name"), str):
                names.append(item["name"])
        for key in ("tools", "tool_calls", "calls", "functions"):
            item = value.get(key)
            if isinstance(item, list):
                for child in item:
                    names.extend(_names_from_json(child))
    elif isinstance(value, list):
        for child in value:
            names.extend(_names_from_json(child))
    return names


def extract_tool_names(raw_output: str, candidates: list[str]) -> list[str]:
    """Extract only names that are present in the example's candidate catalog."""
    output = raw_output.strip()
    found: list[str] = []

    direct = output.strip("` \t\r\n\"'")
    if direct in candidates:
        found.append(direct)

    json_candidates = [output]
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", output, re.DOTALL | re.I)
    if fenced:
        json_candidates.append(fenced.group(1))
    for candidate_json in json_candidates:
        try:
            decoded = json.loads(candidate_json)
        except (json.JSONDecodeError, TypeError):
            continue
        for name in _names_from_json(decoded):
            if name in candidates:
                found.append(name)

    # Fall back to exact candidate occurrences. Sorting prevents a short name from
    # shadowing a longer dotted name.
    for name in sorted(candidates, key=len, reverse=True):
        pattern = rf"(?<![A-Za-z0-9_.-]){re.escape(name)}(?![A-Za-z0-9_.-])"
        if re.search(pattern, output):
            found.append(name)

    return list(dict.fromkeys(found))


def score_selection(predicted: list[str], expected: tuple[str, ...]) -> bool:
    return set(predicted) == set(expected)

