from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ToolSelectionExample:
    example_id: str
    query: str
    tools: tuple[dict[str, Any], ...]
    expected_tools: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "ToolSelectionExample":
        required = {"id", "query", "tools", "expected_tools"}
        missing = sorted(required - row.keys())
        if missing:
            raise ValueError(f"missing required keys {missing} in row {row!r}")

        tools = tuple(row["tools"])
        expected = tuple(row["expected_tools"])
        tool_names = [tool.get("name") for tool in tools]
        if not tools or any(not isinstance(name, str) or not name for name in tool_names):
            raise ValueError(f"{row['id']}: every tool must have a non-empty name")
        if len(set(tool_names)) != len(tool_names):
            raise ValueError(f"{row['id']}: tool names must be unique")
        if not expected or not set(expected).issubset(tool_names):
            raise ValueError(
                f"{row['id']}: expected_tools must be a non-empty subset of tool names"
            )

        return cls(
            example_id=str(row["id"]),
            query=str(row["query"]),
            tools=tools,
            expected_tools=expected,
            metadata=dict(row.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.example_id,
            "query": self.query,
            "tools": list(self.tools),
            "expected_tools": list(self.expected_tools),
            "metadata": self.metadata,
        }


def load_jsonl(path: str | Path) -> list[ToolSelectionExample]:
    path = Path(path)
    examples: list[ToolSelectionExample] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                example = ToolSelectionExample.from_dict(json.loads(line))
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if example.example_id in seen_ids:
                raise ValueError(f"{path}:{line_number}: duplicate id {example.example_id}")
            seen_ids.add(example.example_id)
            examples.append(example)
    if not examples:
        raise ValueError(f"dataset is empty: {path}")
    return examples


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

