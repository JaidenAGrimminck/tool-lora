"""Choice records for a decision model. No ground-truth label enters the request."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from tool_selection.jamal_data import EvalRecord, sha256_file, tool_name

MODEL_ID = "Cloudflare/clef-flash"
REVISION = "22b75507981345858dd152fbd9a6f8c0c4068b0a"
BASE_MODEL = "Qwen/Qwen3.5-9B"
LICENSE = "apache-2.0"
# sha256 of the unmodified joint_schema_model.py at REVISION
VENDOR_SHA256 = "0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3"
MAX_LENGTH = 16384
SEED = 5470
QUESTION_ID = "tool"
INSTRUCTION = "Which single tool handles this request?"
TOOL_DETAILS = ("full", "names_descriptions")
# shortcut: two-digit labels sort in catalog order only through 99 tools; widen the pad if a catalog grows past that.
LABEL_WIDTH = 2
MAX_OPTIONS = 10**LABEL_WIDTH
CONTAMINATION_NOTE = (
    "The Cloudflare model card reports 98.8% BFCL case-exact accuracy from "
    "Cloudflare's own Decision Index run. This evaluation set is built from BFCL "
    "questions. CLEF-Flash training data is undisclosed synthetic data. Overlap with "
    "these 200 questions was not measured. Records were not dropped or rewritten."
)
TIMING_KIND = "not_applicable"
TIMING_NOTE = (
    "ttft_seconds and tpot_seconds are not applicable. CLEF-Flash returns one logit "
    "per option from a single forward pass and does not generate tokens."
)
MEMORY_NOTE = (
    "peak_gpu_memory_bytes is the CUDA allocator high-water mark for that example "
    "after weights are loaded. It includes the BF16 backbone, the vision tower, "
    "the joint head, and that example's activations."
)

_VENDOR_PATH = (
    Path(__file__).resolve().parent / "vendor" / "clef_flash" / "joint_schema_model.py"
)


class ChoiceExample:
    def __init__(
        self,
        request: dict[str, Any],
        labels: tuple[str, ...],
        label_to_name: dict[str, str],
    ):
        self.request = request
        self.labels = labels
        self.label_to_name = label_to_name


def vendored_encoder_path() -> Path:
    return _VENDOR_PATH


def vendored_encoder_sha256() -> str:
    return sha256_file(_VENDOR_PATH)


def option_label(index: int) -> str:
    if index < 0 or index >= MAX_OPTIONS:
        raise ValueError(
            f"option index {index} does not fit a {LABEL_WIDTH}-digit label"
        )
    return f"option_{index:0{LABEL_WIDTH}d}"


def choice_description(tool: dict[str, Any], detail: str) -> dict[str, Any]:
    """Full mode keeps the original tool object. The other mode drops parameters."""
    if detail == "full":
        return tool
    if detail != "names_descriptions":
        raise ValueError(f"unknown tool detail: {detail}")
    function = {
        key: value for key, value in tool["function"].items() if key != "parameters"
    }
    described = {key: value for key, value in tool.items() if key != "function"}
    described["function"] = function
    return described


def build_choice_record(record: EvalRecord, detail: str) -> ChoiceExample:
    """One choice question. Labels sort back to catalog order inside CLEF's encoder."""
    if detail not in TOOL_DETAILS:
        raise ValueError(f"unknown tool detail: {detail}")
    if not record.tools or len(record.tools) > MAX_OPTIONS:
        raise ValueError(
            f"{record.record_id}: catalog size {len(record.tools)} is outside 1..{MAX_OPTIONS}"
        )
    criteria: dict[str, Any] = {}
    labels: list[str] = []
    label_to_name: dict[str, str] = {}
    for index, tool in enumerate(record.tools):
        label = option_label(index)
        criteria[label] = choice_description(tool, detail)
        labels.append(label)
        label_to_name[label] = tool_name(tool)
    request = {
        "state": record.query,
        "questions": {
            QUESTION_ID: {
                "type": "choice",
                "instructions": INSTRUCTION,
                "criteria": criteria,
            }
        },
    }
    return ChoiceExample(request, tuple(labels), label_to_name)


def select_label(scores: Sequence[float], labels: Sequence[str]) -> str:
    """First maximum wins, which is the earliest catalog option on a tie."""
    if len(scores) != len(labels) or not labels:
        raise ValueError("scores and labels must be the same non-empty length")
    best = 0
    for index, score in enumerate(scores):
        if score > scores[best]:
            best = index
    return labels[best]


def assert_catalog_retained(option_ids: Sequence[str], labels: Sequence[str]) -> None:
    if tuple(option_ids) != tuple(labels):
        raise RuntimeError(
            "encoded options do not match the catalog order "
            f"(got {tuple(option_ids)}, expected {tuple(labels)})"
        )


def assert_state_retained(
    tokenizer: Any,
    state: str,
    encoded_ids: Sequence[int],
    empty_state_ids: Sequence[int],
) -> None:
    """Refuse a state that encode_record would silently slice to max_length.

    The empty-state encoding is the same request with ``state=""``. CLEF tokenizes
    the state on its own and concatenates those ids, so the length gap is the
    number of state tokens that were kept.
    """
    if list(tokenizer("", add_special_tokens=False).input_ids):
        raise RuntimeError(
            "tokenizer assigns tokens to an empty string; refusing to trust the truncation check"
        )
    state_ids = list(tokenizer(state, add_special_tokens=False).input_ids)
    kept = len(encoded_ids) - len(empty_state_ids)
    if kept != len(state_ids):
        raise RuntimeError(
            "decision state was truncated or the token accounting disagreed "
            f"(state tokens {len(state_ids)}, encoded minus empty-state record {kept})"
        )
