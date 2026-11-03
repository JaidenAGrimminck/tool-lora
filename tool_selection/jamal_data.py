"""Loader for the official CS5470 tool-selection evaluation set.

Source: /global/cfs/cdirs/m4999/studentdata/tool-lora (Jamal, 2026-10-26).
Each file has 200 JSONL records with exactly: ``tools``, ``correct_tool``, ``query``.
Tools are OpenAI-style: ``{"type": "function", "function": {"name", ...}}``.

Every setup (1)-(4) should load evaluation data through this module so all setups
score the same records, in the same tool order, against the same frozen files.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EVAL_FILES = (
    "random_anonymous_4_tools.jsonl",
    "random_anonymous_8_tools.jsonl",
    "random_anonymous_16_tools.jsonl",
    "random_anonymous_24_tools.jsonl",
    "hard_named_4_tools.jsonl",
    "hard_named_8_tools.jsonl",
    "hard_named_16_tools.jsonl",
    "hard_named_24_tools.jsonl",
)
CHECKSUMS_PATH = Path(__file__).resolve().parent / "data" / "jamal_eval_SHA256SUMS"
REQUIRED_FIELDS = {"tools", "correct_tool", "query"}


@dataclass(frozen=True)
class EvalRecord:
    file: str
    index: int  # 0-based line position within the file; the stable record id
    query: str
    tools: tuple[dict[str, Any], ...]  # supplied order, never reordered
    correct_tool: str  # scoring reference only; never shown to the model

    @property
    def record_id(self) -> str:
        return f"{Path(self.file).stem}:{self.index}"

    @property
    def tool_names(self) -> list[str]:
        return [tool_name(tool) for tool in self.tools]


def tool_name(tool: dict[str, Any]) -> str:
    return tool["function"]["name"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums(path: Path = CHECKSUMS_PATH) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            checksums[name.strip()] = digest
    return checksums


def load_eval_file(data_dir: Path, name: str, verify: bool = True) -> list[EvalRecord]:
    path = Path(data_dir) / name
    if verify:
        expected = load_checksums().get(name)
        if expected is None:
            raise ValueError(f"{name} is not listed in {CHECKSUMS_PATH}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(
                f"{path} does not match the frozen evaluation data "
                f"(expected sha256 {expected}, got {actual})"
            )

    records: list[EvalRecord] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            if set(row) != REQUIRED_FIELDS:
                raise ValueError(f"{name}:{index}: unexpected fields {sorted(row)}")
            tools = tuple(row["tools"])
            names = [tool_name(tool) for tool in tools]
            if len(set(names)) != len(names):
                raise ValueError(f"{name}:{index}: duplicate tool names")
            if row["correct_tool"] not in names:
                raise ValueError(f"{name}:{index}: correct_tool not in catalog")
            records.append(
                EvalRecord(
                    file=name,
                    index=index,
                    query=row["query"],
                    tools=tools,
                    correct_tool=row["correct_tool"],
                )
            )
    return records
