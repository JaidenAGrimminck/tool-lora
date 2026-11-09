"""Prompt format for the adapter setups (2)-(4).

The hypernetwork internalizes the catalog (rendered exactly as in setup 1). The
model-visible prompt carries only the shared instruction text setup 1 uses, plus the user's query - no tool names, descriptions or schemas. This matches setup 2's official evaluator, the D2L paper's own evaluation protocol (query only, no context hints). Training data and the adapter evaluator must both use these functions so train and test match.
"""

from __future__ import annotations

from typing import Any

from tool_selection.setup1_prompt_catalog import INSTRUCTION, render_catalog

ADAPTER_PROMPT_VERSION = "adapter_query_only_v1"

__all__ = [
    "ADAPTER_PROMPT_VERSION",
    "render_adapter_context",
    "render_adapter_prompt",
]


def render_adapter_context(tools: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> str:
    """Document given to the hypernetwork: the full ordered catalog."""
    return render_catalog(tools)


def render_adapter_prompt(tool_names: list[str], query: str) -> str:
    """User turn for the adapted model: instruction + query only, no tool names or schemas."""
    del tool_names
    return (f"{INSTRUCTION}\n\nUser request: {query}")
