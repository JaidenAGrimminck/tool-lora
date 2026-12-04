"""Prompt format for the adapter setups (2)-(4).

The hypernetwork internalizes the full catalog, as rendered in setup 1. The
default model-visible prompt contains the shared instruction and user query.
The historical names-only mode also lists tool names.
"""

from __future__ import annotations

from typing import Any

from tool_selection.setup1_prompt_catalog import INSTRUCTION, render_catalog

ADAPTER_PROMPT_VERSIONS = {
    "query_only": "adapter_query_only_v1",
    "names_only": "adapter_names_only_v1",
}
ADAPTER_PROMPT_VERSION = ADAPTER_PROMPT_VERSIONS["query_only"]

__all__ = [
    "ADAPTER_PROMPT_VERSION",
    "ADAPTER_PROMPT_VERSIONS",
    "render_adapter_context",
    "render_adapter_prompt",
]


def render_adapter_context(tools: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> str:
    """Document given to the hypernetwork: the full ordered catalog."""
    return render_catalog(tools)


def render_adapter_prompt(tool_names: list[str], query: str, mode: str = "query_only") -> str:
    """User turn for the adapted model, with the historical names prefix on request."""
    if mode not in ADAPTER_PROMPT_VERSIONS:
        raise ValueError(f"unknown adapter prompt mode: {mode}")
    prefix = f"Available tools: {', '.join(tool_names)}\n\n" if mode == "names_only" else ""
    return f"{prefix}{INSTRUCTION}\n\nUser request: {query}"
