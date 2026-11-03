from __future__ import annotations

import json
from typing import Any


CATALOG_FORMAT_VERSION = "tool_catalog_json_v1"
QUERY_TEMPLATE_VERSION = "select_exact_name_v1"


def render_catalog(tools: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> str:
    """Render the document internalized by D2L; the query is deliberately absent."""
    payload = {"tools": list(tools)}
    return (
        "Tool catalog. Each entry defines one available tool. Tool names are exact and "
        "case-sensitive.\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def render_query(query: str) -> str:
    """Render the model-visible request without leaking the catalog into the prompt."""
    return (
        "Select the available tool that best handles the user request. "
        "Reply with only its exact tool name and no other text.\n\n"
        f"User request: {query}"
    )

