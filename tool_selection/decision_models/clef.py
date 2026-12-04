"""Load pinned CLEF-Flash weights and score one catalog in a single forward pass."""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path
from typing import Any

from tool_selection.decision_models.records import (
    MAX_LENGTH,
    MODEL_ID,
    QUESTION_ID,
    REVISION,
    VENDOR_SHA256,
    assert_catalog_retained,
    assert_state_retained,
    build_choice_record,
    select_label,
    vendored_encoder_sha256,
)
from tool_selection.jamal_data import EvalRecord

_REQUIRED_FILES = ("config.json", "joint_head.safetensors", "joint_head_config.json")


class Decision:
    def __init__(
        self,
        label: str,
        predicted_tool: str | None,
        probabilities: tuple[dict[str, Any], ...],
        input_tokens: int,
        preprocess_seconds: float,
        decision_seconds: float,
        peak_gpu_memory_bytes: int,
    ):
        self.label = label
        self.predicted_tool = predicted_tool
        self.probabilities = probabilities
        self.input_tokens = input_tokens
        self.preprocess_seconds = preprocess_seconds
        self.decision_seconds = decision_seconds
        self.peak_gpu_memory_bytes = peak_gpu_memory_bytes


def linear_attention_kernel() -> str:
    """Transformers uses the fast DeltaNet path when both packages import."""
    try:
        import causal_conv1d  # noqa: F401
        import fla  # noqa: F401
    except ImportError:
        return "pytorch_fallback"
    return "fla"


def resolve_model_path(model_path: Path | None, revision: str) -> Path:
    if model_path is not None:
        path = Path(model_path)
    else:
        from huggingface_hub import snapshot_download

        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        path = Path(
            snapshot_download(MODEL_ID, revision=revision, local_files_only=offline)
        )
    missing = [name for name in _REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path} is missing {missing}")
    return path


def resolved_revision(path: Path, *, local: bool) -> str | None:
    if local:
        return None
    if path.parent.name != "snapshots" or not re.fullmatch(r"[0-9a-f]{40}", path.name):
        raise RuntimeError(f"could not verify the Hub snapshot revision from {path}")
    return path.name


def validate_scores(record_id: str, logits, probabilities) -> None:
    if not all(math.isfinite(value) for values in (logits, probabilities) for value in values):
        raise RuntimeError(f"{record_id}: CLEF returned non-finite logits or probabilities")


class ClefRunner:
    def __init__(
        self,
        model_path: Path | None,
        revision: str = REVISION,
        seed: int = 5470,
        max_length: int = MAX_LENGTH,
    ):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CLEF-Flash evaluation must run on a GPU node")
        major, minor = torch.cuda.get_device_capability()
        if major < 8:
            raise RuntimeError(
                f"BF16 CLEF-Flash needs compute capability >= 8.0, got {major}.{minor}"
            )
        actual = vendored_encoder_sha256()
        if actual != VENDOR_SHA256:
            raise RuntimeError(
                f"vendored joint_schema_model.py sha256 {actual} != {VENDOR_SHA256}"
            )
        self.torch = torch
        self.seed = seed
        self.max_length = max_length
        self.capability = f"{major}.{minor}"
        self.kernel = linear_attention_kernel()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        started = time.perf_counter()
        path = resolve_model_path(model_path, revision)
        self.revision = resolved_revision(path, local=model_path is not None)
        from tool_selection.decision_models.vendor.clef_flash.joint_schema_model import (
            load_release_model,
        )

        # systemone() is not used: it rounds probabilities to 4 decimals.
        self.model, self.processor = load_release_model(
            path,
            device="cuda",
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        self.load_seconds = time.perf_counter() - started
        self.model_path = str(path)
        dtypes = {param.dtype for param in self.model.parameters()}
        if dtypes != {torch.bfloat16}:
            raise RuntimeError(f"expected bfloat16 weights, got {sorted(map(str, dtypes))}")
        self.parameter_count = sum(param.numel() for param in self.model.parameters())
        self.dtype = "bfloat16"
        self.gpu_name = torch.cuda.get_device_name(0)
        self.gpu_total_memory_bytes = int(torch.cuda.get_device_properties(0).total_memory)

    def evaluate(self, record: EvalRecord, detail: str) -> Decision:
        torch = self.torch
        from tool_selection.decision_models.vendor.clef_flash.joint_schema_model import (
            collate_records,
            encode_record,
        )

        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.cuda.reset_peak_memory_stats()
        tokenizer = self.processor.tokenizer
        started = time.perf_counter()
        built = build_choice_record(record, detail)
        encoded = encode_record(tokenizer, built.request, max_length=self.max_length)
        empty_request = dict(built.request)
        empty_request["state"] = ""
        empty = encode_record(tokenizer, empty_request, max_length=self.max_length)
        assert_state_retained(tokenizer, record.query, encoded.input_ids, empty.input_ids)
        if len(encoded.questions) != 1 or encoded.questions[0].question_id != QUESTION_ID:
            raise RuntimeError("encoder did not return the single tool question")
        assert_catalog_retained(encoded.questions[0].option_ids, built.labels)
        device = next(self.model.parameters()).device
        batch = collate_records([encoded], tokenizer.pad_token_id, device)
        prepared = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(batch)[0][0]
        torch.cuda.synchronize()
        logit_values = [float(value) for value in logits.float().tolist()]
        probabilities = [float(value) for value in logits.float().softmax(-1).tolist()]
        if len(logit_values) != len(built.labels):
            raise RuntimeError(
                f"{record.record_id}: model returned {len(logit_values)} scores for {len(built.labels)} options"
            )
        validate_scores(record.record_id, logit_values, probabilities)
        label = select_label(logit_values, built.labels)
        finished = time.perf_counter()
        predicted = built.label_to_name.get(label)
        if predicted not in record.tool_names:
            predicted = None
        scored = tuple(
            {
                "label": option,
                "tool": built.label_to_name[option],
                "logit": logit_values[index],
                "probability": probabilities[index],
            }
            for index, option in enumerate(built.labels)
        )
        return Decision(
            label=label,
            predicted_tool=predicted,
            probabilities=scored,
            input_tokens=len(encoded.input_ids),
            preprocess_seconds=prepared - started,
            decision_seconds=finished - prepared,
            peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()),
        )
