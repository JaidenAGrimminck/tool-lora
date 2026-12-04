# Vendored CLEF-Flash encoder

Source: https://huggingface.co/Cloudflare/clef-flash

Revision: `22b75507981345858dd152fbd9a6f8c0c4068b0a`

File: `joint_schema_model.py`

SHA-256: `0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3`

License: Apache-2.0. The model card releases CLEF-Flash under Apache-2.0, following the base model Qwen/Qwen3.5-9B (Copyright 2026 Alibaba Cloud). This file is the unmodified encoder from that revision. Weights are not vendored.

Reviewed before use:

- `question_options` sorts choice keys. Callers use `option_00` labels so that sorted order stays the catalog order. The original tool name, description, and parameter schema live in the option description.
- `encode_record` slices the state down to `max_length` without raising. The evaluator refuses a shortened state.
- A schema that does not fit `max_length` raises `ValueError`. The evaluator lets that abort the run.
- `systemone` rounds probabilities to 4 decimals and is not used for the decision.
- The file does not open a network connection, start a process, or execute dynamic code.
