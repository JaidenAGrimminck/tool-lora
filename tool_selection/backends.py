from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass
class Prediction:
    raw_output: str
    internalize_seconds: float
    generate_seconds: float
    peak_gpu_memory_bytes: int | None
    prompt_tokens: int | None
    output_tokens: int | None


class Backend(Protocol):
    def predict(self, catalog: str, query: str, tools: list[dict[str, Any]]) -> Prediction:
        ...


def allowed_candidate_tokens(
    candidate_ids: list[list[int]], generated: list[int], eos_token_id: int
) -> list[int]:
    allowed: set[int] = set()
    for ids in candidate_ids:
        if generated == ids[: len(generated)]:
            if len(generated) < len(ids):
                allowed.add(ids[len(generated)])
            else:
                allowed.add(eos_token_id)
    return sorted(allowed or {eos_token_id})


class FirstToolSmokeBackend:
    """Dependency-free plumbing test. Never use this backend for reported results."""

    def predict(self, catalog: str, query: str, tools: list[dict[str, Any]]) -> Prediction:
        del catalog, query
        return Prediction(
            raw_output=tools[0]["name"],
            internalize_seconds=0.0,
            generate_seconds=0.0,
            peak_gpu_memory_bytes=None,
            prompt_tokens=None,
            output_tokens=None,
        )


class D2LBackend:
    def __init__(self, config: dict[str, Any]):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "The d2l backend requires the upstream environment. Run ./install.sh first."
            ) from exc

        from ctx_to_lora.model_loading import get_tokenizer
        from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

        self.torch = torch
        checkpoint_path = Path(config["checkpoint_path"])
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"missing D2L checkpoint: {checkpoint_path}. Run the checkpoint download "
                "command from tool_selection/README.md."
            )

        state_dict = torch.load(checkpoint_path, weights_only=False)
        self.model = ModulatedPretrainedModel.from_state_dict(
            state_dict,
            train=False,
            use_sequence_packing=False,
            use_flash_attn=bool(config.get("use_flash_attn", True)),
        )
        self.model.eval()
        self.model.reset()
        self.tokenizer = get_tokenizer(self.model.base_model.name_or_path)
        self.max_new_tokens = int(config.get("max_new_tokens", 32))
        self.seed = int(config.get("seed", 5470))
        self.selection_mode = config.get("selection_mode", "free_form")
        if self.selection_mode not in {"free_form", "candidate_constrained"}:
            raise ValueError(f"unknown selection_mode: {self.selection_mode}")

    def _sync(self) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def predict(self, catalog: str, query: str, tools: list[dict[str, Any]]) -> Prediction:
        torch = self.torch
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.reset_peak_memory_stats()

        self.model.reset()
        self._sync()
        started = time.perf_counter()
        self.model.internalize(catalog)
        self._sync()
        internalize_seconds = time.perf_counter() - started

        chat = [{"role": "user", "content": query}]
        input_ids = self.tokenizer.apply_chat_template(
            chat,
            add_special_tokens=False,
            return_attention_mask=False,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self.model.device)

        self._sync()
        started = time.perf_counter()
        generation_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.selection_mode == "candidate_constrained":
            candidate_ids = [
                self.tokenizer.encode(tool["name"], add_special_tokens=False)
                for tool in tools
            ]
            if any(not ids for ids in candidate_ids):
                raise ValueError("every candidate tool name must tokenize to at least one id")
            prompt_length = int(input_ids.shape[-1])
            eos_token_id = self.tokenizer.eos_token_id

            def allowed_tokens(_batch_id: int, current_ids):
                generated = current_ids[prompt_length:].tolist()
                return allowed_candidate_tokens(candidate_ids, generated, eos_token_id)

            generation_kwargs["prefix_allowed_tokens_fn"] = allowed_tokens
            generation_kwargs["max_new_tokens"] = max(map(len, candidate_ids)) + 1

        outputs = self.model.generate(**generation_kwargs)
        self._sync()
        generate_seconds = time.perf_counter() - started

        generated_ids = outputs[0, input_ids.shape[-1] :]
        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        peak_memory = (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
        )
        self.model.reset()
        with contextlib.suppress(Exception):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return Prediction(
            raw_output=raw_output,
            internalize_seconds=internalize_seconds,
            generate_seconds=generate_seconds,
            peak_gpu_memory_bytes=peak_memory,
            prompt_tokens=int(input_ids.shape[-1]),
            output_tokens=int(generated_ids.shape[-1]),
        )


def create_backend(config: dict[str, Any]) -> Backend:
    name = config["backend"]
    if name == "d2l_gemma_demo":
        return D2LBackend(config)
    if name == "first_tool_smoke":
        return FirstToolSmokeBackend()
    raise ValueError(f"unknown backend: {name}")

