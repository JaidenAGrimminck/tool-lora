"""Explicit catalog text for partial-context tool selection.

D2L still internalizes the full original catalog through ``render_adapter_context``.
Only the Gemma user turn changes. The shared instruction and the user request are
the same strings setup 1 and the sequential adapter evaluator already use.
"""

from __future__ import annotations

from typing import Any

from tool_selection.adapter_prompts import render_adapter_prompt
from tool_selection.jamal_data import EvalRecord, tool_name
from tool_selection.setup1_prompt_catalog import INSTRUCTION, render_catalog, render_prompt

PROMPT_VERSION = "partial_context_v1"

CONTEXT_MODES = (
    "query_only",
    "names_only",
    "descriptions_only",
    "names_desc_16",
    "names_desc_32",
    "names_desc_full",
    "full_catalog",
)
MODEL_MODES = ("plain", "d2l")
TRUNCATED_MODES = {"names_desc_16": 16, "names_desc_32": 32}

# Same chat wrap as tool_selection.eval_adapter.AdapterRunner.predict.
CHAT_TEMPLATE_KWARGS = {
    "add_generation_prompt": True,
    "add_special_tokens": False,
}

MEMORY_NOTE = (
    "workflow_peak_gpu_memory_bytes and generation_peak_gpu_memory_bytes include "
    "weights already resident. When hypernetwork_resident is true, both include the "
    "hypernetwork and context encoder, so neither is isolated serving memory."
)

GROUP1_NOTE = (
    "Plain full_catalog does not reproduce the Group 1 89.0625% baseline. Setup 1 uses "
    "a single user turn, the Hub chat template, and eager attention, which is the path "
    "that applies Gemma 2 logit soft-capping. This evaluator uses the eval_adapter "
    "empty-system wrap, the repo Gemma jinja template, add_special_tokens=False, and "
    "flash attention unless --no-flash-attn is set, so plain and D2L prompts match."
)

FULL_CATALOG_PREAMBLE = (
    "You can use the following tools. Each line is one tool definition in JSON."
)


def resolve_budget(mode: str, override: int | None) -> int | None:
    """Budget for truncated description modes. ``override`` replaces 16 or 32."""
    if mode not in CONTEXT_MODES:
        raise ValueError(f"unknown context mode: {mode}")
    if mode not in TRUNCATED_MODES:
        if override is not None:
            raise ValueError(
                "--description-token-budget is only valid for "
                "names_desc_16 and names_desc_32"
            )
        return None
    if override is None:
        return TRUNCATED_MODES[mode]
    if override < 1:
        raise ValueError("description token budget must be a positive integer")
    return override


def shared_suffix(query: str) -> str:
    return f"{INSTRUCTION}\n\nUser request: {query}"


def chat_messages(user_content: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ""},
        {"role": "user", "content": user_content},
    ]


def apply_eval_chat_template(tokenizer: Any, user_content: str):
    """Chat-template call shared by plain Gemma and D2L."""
    return tokenizer.apply_chat_template(
        chat_messages(user_content),
        return_tensors="pt",
        **CHAT_TEMPLATE_KWARGS,
    )


def tool_description(tool: dict[str, Any]) -> str:
    description = tool["function"].get("description")
    return "" if description is None else str(description)


def truncate_description(description: str, tokenizer: Any, budget: int) -> str:
    """Keep a description that encodes to at most ``budget`` tokens.

    Decoded text can re-encode to more than ``budget`` tokens; whole tokens are
    dropped until it fits. No words are rewritten and no summary model is used.
    """
    if budget < 1:
        raise ValueError("description token budget must be a positive integer")
    token_ids = list(tokenizer.encode(description, add_special_tokens=False))
    if len(token_ids) <= budget:
        return description
    kept = token_ids[:budget]
    text = tokenizer.decode(kept, skip_special_tokens=True)
    while kept and len(tokenizer.encode(text, add_special_tokens=False)) > budget:
        kept = kept[:-1]
        text = tokenizer.decode(kept, skip_special_tokens=True)
    return text


def explicit_catalog_block(
    tools: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    mode: str,
    tokenizer: Any = None,
    budget: int | None = None,
) -> str:
    """Catalog text inserted above the shared instruction. Empty for query_only."""
    if mode not in CONTEXT_MODES:
        raise ValueError(f"unknown context mode: {mode}")
    if mode == "query_only":
        return ""
    if mode == "names_only":
        lines = "\n".join(f"- {tool_name(tool)}" for tool in tools)
        return f"Tool names:\n{lines}"
    if mode == "descriptions_only":
        # Numbering preserves catalog position. Names are not added as labels.
        # A name that already occurs inside a description is left in that text.
        lines = [
            f"{index}. {tool_description(tool)}"
            for index, tool in enumerate(tools, start=1)
        ]
        header = (
            "Tool descriptions in catalog order. "
            "Position follows the original catalog."
        )
        return header + "\n" + "\n".join(lines)
    if mode in {"names_desc_16", "names_desc_32", "names_desc_full"}:
        lines = []
        for tool in tools:
            description = tool_description(tool)
            if mode != "names_desc_full":
                if tokenizer is None or budget is None:
                    raise ValueError("truncated descriptions need a tokenizer and a budget")
                description = truncate_description(description, tokenizer, budget)
            lines.append(f"- {tool_name(tool)}: {description}")
        return "\n".join(lines)
    return f"{FULL_CATALOG_PREAMBLE}\n\n{render_catalog(tools)}"


def render_user_content(
    record: EvalRecord,
    mode: str,
    tokenizer: Any = None,
    budget: int | None = None,
) -> str:
    """User-turn text. ``budget`` is the resolved description budget, if any."""
    suffix = shared_suffix(record.query)
    if mode == "query_only":
        text = render_adapter_prompt(record.tool_names, record.query)
        if text != suffix:
            raise RuntimeError("query_only prompt drifted from the shared instruction")
        return text
    if mode == "full_catalog":
        text = render_prompt(record)
        if not text.endswith(suffix):
            raise RuntimeError("full_catalog prompt drifted from the shared instruction")
        return text
    block = explicit_catalog_block(record.tools, mode, tokenizer, budget)
    return f"{block}\n\n{suffix}"


def count_text_tokens(tokenizer: Any, text: str) -> int:
    if text == "":
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def prompt_reduction(
    prompt_tokens: int, full_catalog_prompt_tokens: int
) -> tuple[int, float | None]:
    saved = full_catalog_prompt_tokens - prompt_tokens
    if full_catalog_prompt_tokens == 0:
        return saved, None
    return saved, saved / full_catalog_prompt_tokens


def run_dir_name(
    model_mode: str,
    context_mode: str,
    budget: int | None,
    limit: int | None,
    timestamp: str,
) -> str:
    name = f"{timestamp}_{model_mode}_{context_mode}"
    if budget is not None:
        name += f"_budget{budget}"
    if limit is not None:
        name += f"_limit{limit}"
    return name
