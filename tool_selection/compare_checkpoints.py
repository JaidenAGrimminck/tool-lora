"""Compare a trained D2L checkpoint with the checkpoint it started from.

Smoke-test check that continued training (a) changed the hypernetwork weights,
(b) kept the same architecture and base-model binding, and (c) saved no Gemma or
context-encoder weights (those must stay frozen and are never in the state dict).

    python -m tool_selection.compare_checkpoints \
        trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
        train_outputs/runs/<run>/checkpoint-5/pytorch_model.bin
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path

META_KEYS = ("base_model_name_or_path", "hypernet_config", "ctx_encoder_args")


LEGACY_HYPERNET_DEFAULTS = {
    "num_pre_head_layers": 4,
    "use_per_rank_bias": False,
    "use_bias": True,
}


def _config(value):
    if is_dataclass(value):
        return {field.name: _config(getattr(value, field.name)) for field in fields(value)
                if hasattr(value, field.name)}
    if isinstance(value, Enum):
        return _config(value.value)
    if isinstance(value, dict):
        return {key: _config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, range)):
        return tuple(map(_config, value))
    return value


def _metadata(state):
    base, hypernet, encoder = (state[key] for key in META_KEYS)
    hypernet = _config(hypernet)
    encoder = _config(encoder)
    if not isinstance(base, str) or not base.strip():
        raise ValueError("missing base model identifier")
    if not isinstance(hypernet, dict) or not hypernet or not isinstance(encoder, dict) or not encoder:
        raise ValueError("missing hypernetwork or context encoder configuration")
    for key, default in LEGACY_HYPERNET_DEFAULTS.items():
        if hypernet.get(key) is None:
            hypernet[key] = default
    return base, hypernet, encoder


def compare_states(before, after):
    import torch

    problems = []
    for key, old, new in zip(META_KEYS, _metadata(before), _metadata(after)):
        if old != new:
            problems.append(f"{key} changed")
    tensors = []
    for label, state in (("before", before), ("after", after)):
        found = {}
        for key, tensor in state.items():
            if key in META_KEYS:
                continue
            name = key.removeprefix("_orig_mod.")
            if name in found:
                problems.append(f"{label}: duplicate normalized tensor key {name}")
            found[name] = tensor
            if name.startswith(("base_model", "ctx_encoder")):
                problems.append(f"{label}: frozen-model weights present: {name}")
            if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all().item():
                problems.append(f"{label}: invalid or non-finite tensor {name}")
        tensors.append(found)
    tb, ta = tensors
    if tb.keys() != ta.keys():
        problems.append(f"parameter names differ: {sorted(tb.keys() ^ ta.keys())[:10]}")
    for key in tb.keys() & ta.keys():
        if isinstance(tb[key], torch.Tensor) and isinstance(ta[key], torch.Tensor) and tb[key].shape != ta[key].shape:
            problems.append(f"shape mismatch for {key}: {tuple(tb[key].shape)} != {tuple(ta[key].shape)}")

    changed, total_params, max_diff = 0, 0, 0.0
    if not problems:
        for key, new in ta.items():
            old = tb[key]
            total_params += new.numel()
            if not torch.equal(old, new):
                changed += 1
                dtype = torch.float64 if torch.float64 in (new.dtype, old.dtype) else torch.float32
                max_diff = max(max_diff, (new.to(dtype) - old.to(dtype)).abs().max().item())
        if not changed:
            problems.append("no hypernetwork tensor changed")
    return problems, len(ta), total_params, changed, max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()

    import torch

    before = torch.load(args.before, weights_only=False, map_location="cpu")
    after = torch.load(args.after, weights_only=False, map_location="cpu")
    try:
        problems, num_tensors, total_params, changed, max_diff = compare_states(before, after)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"FAILED: invalid checkpoint metadata: {exc}")
    if problems:
        sys.exit("FAILED: " + "; ".join(problems[:10]))

    print(f"base model:            {after['base_model_name_or_path']}")
    print(f"hypernetwork tensors:  {num_tensors}  ({total_params / 1e6:.1f}M parameters)")
    print(f"tensors changed:       {changed}/{num_tensors}")
    print(f"largest weight change: {max_diff:.3e}")
    print("OK: only hypernetwork weights changed, all finite, same architecture")


if __name__ == "__main__":
    main()
