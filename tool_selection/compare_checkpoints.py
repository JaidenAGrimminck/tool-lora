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
from pathlib import Path

META_KEYS = ("base_model_name_or_path", "hypernet_config", "ctx_encoder_args")


def _strip(key: str) -> str:
    return key.removeprefix("_orig_mod.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()

    import torch

    before = torch.load(args.before, weights_only=False, map_location="cpu")
    after = torch.load(args.after, weights_only=False, map_location="cpu")
    problems = []

    if before["base_model_name_or_path"] != after["base_model_name_or_path"]:
        problems.append("base model changed")
    tb = {_strip(k): v for k, v in before.items() if k not in META_KEYS}
    ta = {_strip(k): v for k, v in after.items() if k not in META_KEYS}
    if set(tb) != set(ta):
        problems.append(f"parameter names differ: {sorted(set(tb) ^ set(ta))[:10]}")
    frozen = [k for k in ta if k.startswith(("base_model", "ctx_encoder"))]
    if frozen:
        problems.append(f"frozen-model weights present in checkpoint: {frozen[:5]}")

    changed, total_params, max_diff = 0, 0, 0.0
    nonfinite = []
    for key in sorted(set(tb) & set(ta)):
        a, b = ta[key].float(), tb[key].float()
        total_params += a.numel()
        if not torch.isfinite(a).all():
            nonfinite.append(key)
        diff = (a - b).abs().max().item() if a.shape == b.shape else float("inf")
        if diff > 0:
            changed += 1
            max_diff = max(max_diff, diff)
    if nonfinite:
        problems.append(f"non-finite values in: {nonfinite[:5]}")
    if changed == 0:
        problems.append("no hypernetwork tensor changed")

    print(f"base model:            {after['base_model_name_or_path']}")
    print(f"hypernetwork tensors:  {len(ta)}  ({total_params / 1e6:.1f}M parameters)")
    print(f"tensors changed:       {changed}/{len(ta)}")
    print(f"largest weight change: {max_diff:.3e}")
    if problems:
        print("FAILED: " + "; ".join(problems))
        sys.exit(1)
    print("OK: only hypernetwork weights changed, all finite, same architecture")


if __name__ == "__main__":
    main()
