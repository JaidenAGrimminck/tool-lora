import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tool_selection.adapter_prompts import render_adapter_context, render_adapter_prompt
from tool_selection.compare_partial_predictions import compare_runs, main as compare_main
from tool_selection.eval_partial_context import (
    RESULT_FIELDS,
    aggregate,
    build_manifest,
    build_model,
    build_result_row,
    clear_generated_adapter,
    constrained_generate_kwargs,
    internalize_catalog,
    load_plain_gemma,
    seed_example,
    select_records,
    write_results,
)
from tool_selection.jamal_data import load_eval_file
from tool_selection.partial_context_prompts import (
    CONTEXT_MODES,
    MEMORY_NOTE,
    apply_eval_chat_template,
    chat_messages,
    explicit_catalog_block,
    prompt_reduction,
    render_user_content,
    resolve_budget,
    run_dir_name,
    shared_suffix,
    truncate_description,
)
from tool_selection.setup1_prompt_catalog import render_prompt


class CharTokenizer:
    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("partial-context encoding must not add special tokens")
        return [ord(character) for character in text]

    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


def _tool(name, description="desc", marker="PARAM_SENTINEL"):
    function = {"name": name, "parameters": {"type": "object", "marker": marker}}
    if description is not None:
        function["description"] = description
    return {"type": "function", "function": function}


def _record(directory, filename, tools, correct, query="do the thing"):
    row = {"tools": list(tools), "correct_tool": correct, "query": query}
    (directory / filename).write_text(json.dumps(row) + "\n", encoding="utf-8")
    return load_eval_file(directory, filename, verify=False)[0]


class PartialContextPromptTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.record = _record(
            self.directory,
            "random_anonymous_4_tools.jsonl",
            [
                _tool("tool_b", "UNIQUE_DESC_BBB"),
                _tool("tool_a", "UNIQUE_DESC_AAA"),
            ],
            "tool_a",
        )
        self.tokenizer = CharTokenizer()

    def test_query_only_matches_adapter_prompt_and_chat_wrap(self):
        user = render_user_content(self.record, "query_only")
        self.assertEqual(user, render_adapter_prompt(self.record.tool_names, self.record.query))
        self.assertEqual(user, shared_suffix(self.record.query))
        self.assertEqual(explicit_catalog_block(self.record.tools, "query_only"), "")
        self.assertNotIn("tool_a", user)
        self.assertNotIn("tool_b", user)

        class RecordingTokenizer:
            def apply_chat_template(self, chat, add_generation_prompt, add_special_tokens, return_tensors):
                self.chat = chat
                self.kwargs = {
                    "add_generation_prompt": add_generation_prompt,
                    "add_special_tokens": add_special_tokens,
                    "return_tensors": return_tensors,
                }
                return chat

        tokenizer = RecordingTokenizer()
        apply_eval_chat_template(tokenizer, user)
        self.assertEqual(tokenizer.chat, chat_messages(user))
        self.assertEqual(
            tokenizer.chat,
            [{"role": "system", "content": ""}, {"role": "user", "content": user}],
        )
        self.assertTrue(tokenizer.kwargs["add_generation_prompt"])
        self.assertFalse(tokenizer.kwargs["add_special_tokens"])

    def test_full_catalog_matches_setup1_prompt(self):
        user = render_user_content(self.record, "full_catalog")
        self.assertEqual(user, render_prompt(self.record))
        block = explicit_catalog_block(self.record.tools, "full_catalog")
        self.assertEqual(block + "\n\n" + shared_suffix(self.record.query), user)
        self.assertIn("PARAM_SENTINEL", user)
        self.assertIn("UNIQUE_DESC_AAA", user)

    def test_shared_suffix_is_unchanged_across_modes(self):
        suffix = shared_suffix(self.record.query)
        for mode in CONTEXT_MODES:
            text = render_user_content(
                self.record, mode, self.tokenizer, resolve_budget(mode, None)
            )
            self.assertTrue(text.endswith(suffix), mode)
            self.assertNotIn("correct_tool", text)

    def test_names_only_has_names_without_descriptions_or_schemas(self):
        text = render_user_content(self.record, "names_only")
        self.assertLess(text.index("- tool_b"), text.index("- tool_a"))
        self.assertNotIn("UNIQUE_DESC_AAA", text)
        self.assertNotIn("UNIQUE_DESC_BBB", text)
        self.assertNotIn("PARAM_SENTINEL", text)
        self.assertNotIn("parameters", text)

    def test_descriptions_only_hides_labels_and_keeps_original_text(self):
        record = _record(
            self.directory,
            "hard_named_4_tools.jsonl",
            [
                _tool("hidden_tool", "plain text"),
                _tool("tool_alpha", "Use tool_alpha carefully"),
            ],
            "hidden_tool",
            query="pick one",
        )
        text = render_user_content(record, "descriptions_only")
        self.assertLess(text.index("plain text"), text.index("Use tool_alpha carefully"))
        self.assertNotIn("hidden_tool", text)
        self.assertIn("Use tool_alpha carefully", text)
        self.assertNotIn("tool_alpha:", text)
        self.assertNotIn("PARAM_SENTINEL", text)
        self.assertNotIn("parameters", text)
        self.assertIn("Position follows the original catalog.", text)

    def test_truncation_keeps_a_tokenizer_prefix_within_budget(self):
        short = truncate_description("abcd", self.tokenizer, 16)
        self.assertEqual(short, "abcd")
        original = "abcdefghijklmnopqrstuvwxyz"
        truncated = truncate_description(original, self.tokenizer, 4)
        self.assertEqual(truncated, "abcd")
        self.assertEqual(
            self.tokenizer.encode(truncated, add_special_tokens=False),
            self.tokenizer.encode(original, add_special_tokens=False)[:4],
        )
        self.assertLessEqual(len(self.tokenizer.encode(truncated, add_special_tokens=False)), 4)

        record = _record(
            self.directory,
            "random_anonymous_8_tools.jsonl",
            [_tool("VERY_LONG_TOOL_NAME", original), _tool("tool_b", None)],
            "tool_b",
        )
        text = render_user_content(record, "names_desc_16", self.tokenizer, 4)
        self.assertIn("VERY_LONG_TOOL_NAME", text)
        self.assertIn("- VERY_LONG_TOOL_NAME: abcd", text)
        self.assertNotIn("abcde", text)
        self.assertIn("- tool_b:", text)
        self.assertNotIn("PARAM_SENTINEL", text)
        self.assertEqual(resolve_budget("names_desc_16", None), 16)
        self.assertEqual(resolve_budget("names_desc_32", None), 32)
        self.assertEqual(resolve_budget("names_desc_16", 4), 4)
        with self.assertRaises(ValueError):
            resolve_budget("names_only", 4)
        with self.assertRaises(ValueError):
            resolve_budget("names_desc_16", 0)

    def test_generation_settings_match_the_sequential_evaluator(self):
        class Tokenizer:
            pad_token_id = 7

        kwargs = constrained_generate_kwargs(Tokenizer(), [[1, 2], [3]], [9, 11], "processor")
        self.assertFalse(kwargs["do_sample"])
        self.assertEqual(kwargs["max_new_tokens"], 3)
        self.assertEqual(kwargs["eos_token_id"], [9, 11])
        self.assertEqual(kwargs["pad_token_id"], 7)

        class TorchModule:
            def __init__(self):
                self.calls = []
                self.cuda = self

            def manual_seed(self, seed):
                self.calls.append(("manual_seed", seed))

            def manual_seed_all(self, seed):
                self.calls.append(("manual_seed_all", seed))

            def use_deterministic_algorithms(self, enabled):
                self.calls.append(("deterministic", enabled))

        torch_module = TorchModule()
        seed_example(torch_module, 5470)
        self.assertEqual(
            torch_module.calls, [("manual_seed", 5470), ("manual_seed_all", 5470)]
        )


class FakeAdapter:
    def __init__(self):
        self.calls = []
        self.generated_loras = None

    def reset(self):
        self.generated_loras = None

    def internalize(self, text):
        self.calls.append(text)
        self.generated_loras = {"adapter": True}


class PartialContextModelTest(unittest.TestCase):
    def setUp(self):
        directory = Path(tempfile.mkdtemp())
        self.record = _record(
            directory,
            "random_anonymous_16_tools.jsonl",
            [_tool("tool_b", "z" * 50), _tool("tool_a", "short")],
            "tool_a",
        )

    def test_d2l_internalizes_the_original_catalog_for_every_mode(self):
        model = FakeAdapter()
        expected = render_adapter_context(self.record.tools)
        tokenizer = CharTokenizer()
        for mode in CONTEXT_MODES:
            self.assertEqual(internalize_catalog(model, self.record, "d2l"), expected)
            self.assertIsNotNone(model.generated_loras)
            clear_generated_adapter(model, "d2l")
            self.assertIsNone(model.generated_loras)
            prompt = render_user_content(
                self.record, mode, tokenizer, resolve_budget(mode, None)
            )
            if mode == "full_catalog":
                self.assertIn("PARAM_SENTINEL", prompt)
            else:
                self.assertNotIn("PARAM_SENTINEL", prompt)
        self.assertEqual(model.calls, [expected] * len(CONTEXT_MODES))
        self.assertIn("z" * 50, expected)
        truncated = render_user_content(self.record, "names_desc_16", tokenizer, 16)
        self.assertNotIn("z" * 50, truncated)
        self.assertIn("z" * 50, model.calls[0])

    def test_plain_mode_does_not_internalize_or_build_the_hypernetwork(self):
        model = FakeAdapter()
        self.assertIsNone(internalize_catalog(model, self.record, "plain"))
        self.assertEqual(model.calls, [])
        clear_generated_adapter(model, "plain")
        self.assertEqual(model.calls, [])
        model.generated_loras = {"stale": True}
        with self.assertRaises(RuntimeError):
            internalize_catalog(model, self.record, "plain")

        def plain_loader(name, use_flash_attn):
            return {"name": name, "flash": use_flash_attn}

        def d2l_loader(state_dict, use_flash_attn):
            del state_dict, use_flash_attn
            raise AssertionError("from_state_dict")

        built, name = build_model(
            "plain",
            {"base_model_name_or_path": "google/gemma-2-2b-it"},
            True,
            plain_loader,
            d2l_loader,
        )
        self.assertEqual(name, "google/gemma-2-2b-it")
        self.assertEqual(built, {"name": "google/gemma-2-2b-it", "flash": True})

        seen = {}

        class Loaded:
            def eval(self):
                return self

        def loader(model_name, train, requires_grad, use_flash_attn, peft_config):
            seen.update(
                model_name=model_name,
                train=train,
                requires_grad=requires_grad,
                use_flash_attn=use_flash_attn,
                peft_config=peft_config,
            )
            return Loaded()

        load_plain_gemma("google/gemma-2-2b-it", False, loader=loader)
        self.assertIsNone(seen["peft_config"])
        self.assertFalse(seen["train"])
        self.assertFalse(seen["requires_grad"])
        self.assertFalse(seen["use_flash_attn"])


class PartialContextResultTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.record = _record(
            self.directory,
            "random_anonymous_4_tools.jsonl",
            [_tool(f"tool_{index}") for index in range(4)],
            "tool_0",
        )

    def _row(self, record, raw_output, **overrides):
        values = dict(
            model_mode="d2l",
            context_mode="names_only",
            description_token_budget=None,
            prompt_tokens=10,
            explicit_catalog_tokens=4,
            full_catalog_block_tokens=30,
            full_catalog_prompt_tokens=40,
            internalize_seconds=0.5,
            internalized=True,
            ttft_seconds=0.2,
            tpot_seconds=None,
            total_seconds=0.25,
            output_tokens=1,
            workflow_peak_gpu_memory_bytes=100,
            generation_peak_gpu_memory_bytes=40,
            hypernetwork_resident=True,
            kv_cache_bytes_theoretical=8,
        )
        values.update(overrides)
        return build_result_row(record, raw_output, **values)

    def test_invalid_prediction_stays_in_the_denominator(self):
        invalid = self._row(self.record, "not a tool")
        valid = self._row(self.record, "tool_0")
        self.assertIsNone(invalid["predicted_tool"])
        self.assertFalse(invalid["valid"])
        self.assertFalse(invalid["correct"])
        self.assertTrue(valid["correct"])
        self.assertEqual(set(invalid), set(RESULT_FIELDS))
        stats = aggregate([invalid, valid])
        self.assertEqual(stats["examples"], 2)
        self.assertEqual(stats["correct"], 1)
        self.assertEqual(stats["accuracy"], 0.5)
        self.assertEqual(stats["valid_selection_rate"], 0.5)

    def test_prompt_reduction_and_memory_fields(self):
        saved, fraction = prompt_reduction(10, 40)
        self.assertEqual((saved, fraction), (30, 0.75))
        row = self._row(self.record, "tool_0", hypernetwork_resident=False, model_mode="plain")
        self.assertEqual(row["prompt_tokens_saved"], 30)
        self.assertEqual(row["prompt_reduction_fraction"], 0.75)
        self.assertEqual(row["workflow_peak_gpu_memory_bytes"], 100)
        self.assertEqual(row["generation_peak_gpu_memory_bytes"], 40)
        self.assertFalse(row["hypernetwork_resident"])
        self.assertIn("neither is isolated serving memory", MEMORY_NOTE)
        self.assertEqual(run_dir_name("d2l", "names_desc_16", 16, 2, "20261203T000000Z"),
                         "20261203T000000Z_d2l_names_desc_16_budget16_limit2")
        self.assertEqual(
            run_dir_name("plain", "query_only", None, None, "20261203T000000Z"),
            "20261203T000000Z_plain_query_only",
        )

    def test_limit_writes_required_files_and_a_missing_row_refuses_summary(self):
        other = _record(
            self.directory,
            "hard_named_8_tools.jsonl",
            [_tool(f"named_{index}", f"desc {index}") for index in range(8)],
            "named_1",
            query="second question",
        )
        datasets = {
            "random_anonymous_4_tools.jsonl": [self.record, self.record],
            "hard_named_8_tools.jsonl": [other, other],
        }
        selected = select_records(datasets, 1)
        self.assertEqual([len(records) for records in selected.values()], [1, 1])
        rows = {
            "random_anonymous_4_tools.jsonl": [
                self._row(selected["random_anonymous_4_tools.jsonl"][0], "not a tool")
            ],
            "hard_named_8_tools.jsonl": [
                self._row(
                    selected["hard_named_8_tools.jsonl"][0],
                    "named_1",
                    model_mode="plain",
                    hypernetwork_resident=False,
                    internalized=False,
                    internalize_seconds=0.0,
                )
            ],
        }
        run_dir = Path(tempfile.mkdtemp())
        manifest = build_manifest(
            experiment_id="partial_context",
            checkpoint="/tmp/pytorch_model.bin",
            base_model="google/gemma-2-2b-it",
            model_mode="d2l",
            context_mode="names_only",
            description_token_budget=None,
            seed=5470,
            use_flash_attn=True,
            args={"limit": 1},
            command="python -m tool_selection.eval_partial_context",
            data_sha256={},
            python_version="test",
            torch_version="test",
            transformers_version="test",
            gpu="cpu",
            gpu_total_memory_bytes=None,
            example_prompt="prompt",
            example_internalized_catalog="catalog",
            started_at_utc="2026-12-03T00:00:00+00:00",
        )
        write_results(
            run_dir,
            rows,
            {name: len(records) for name, records in selected.items()},
            manifest,
            {"experiment_id": "partial_context", "seed": 5470},
        )
        anonymous = (run_dir / "predictions_random_anonymous_4_tools.jsonl").read_text().splitlines()
        named = (run_dir / "predictions_hard_named_8_tools.jsonl").read_text().splitlines()
        self.assertEqual(len(anonymous), 1)
        self.assertEqual(len(named), 1)
        self.assertFalse(json.loads(anonymous[0])["correct"])
        combined = (run_dir / "predictions_combined.csv").read_text().splitlines()
        self.assertEqual(len(combined), 3)
        self.assertTrue((run_dir / "by_condition" / "predictions_random_anonymous_4_tools.csv").is_file())
        self.assertTrue((run_dir / "by_condition" / "predictions_hard_named_8_tools.csv").is_file())
        summary = json.loads((run_dir / "summary.json").read_text())
        self.assertEqual(summary["overall"]["examples"], 2)
        self.assertEqual(summary["examples_expected"], 2)
        self.assertEqual(summary["overall"]["accuracy"], 0.5)
        self.assertIn("random_anonymous", summary["by_condition"])
        self.assertIn("hard_named", summary["by_condition"])
        self.assertEqual(set(summary["by_catalog_size"]), {"4", "8"})
        self.assertIn("neither is isolated serving memory", summary["memory_note"])
        written_manifest = json.loads((run_dir / "manifest.json").read_text())
        self.assertEqual(written_manifest["model_mode"], "d2l")
        self.assertEqual(written_manifest["context_mode"], "names_only")
        self.assertEqual(written_manifest["seed"], 5470)
        self.assertTrue(written_manifest["hypernetwork_loaded"])
        self.assertEqual(written_manifest["attn_implementation"], "flash_attention_2")

        refused = Path(tempfile.mkdtemp())
        with self.assertRaises(RuntimeError):
            write_results(
                refused,
                {"random_anonymous_4_tools.jsonl": rows["random_anonymous_4_tools.jsonl"]},
                {"random_anonymous_4_tools.jsonl": 2},
                manifest,
                {},
            )
        self.assertFalse((refused / "summary.json").exists())
        self.assertFalse((refused / "manifest.json").exists())


class ComparePredictionsTest(unittest.TestCase):
    def test_agreement_and_mismatch(self):
        reference = Path(tempfile.mkdtemp())
        candidate = Path(tempfile.mkdtemp())
        name = "random_anonymous_4_tools.jsonl"
        common = {
            "checkpoint_sha256": "b" * 64,
            "base_model": "gemma",
            "data_sha256": {name: "a" * 64},
            "expected_counts": {name: 1},
            "seed": 5470,
            "attn_implementation": "eager",
            "selection_mode": "candidate_constrained",
        }
        ref = dict(common, prompt_mode="query_only", execution_mode="sequential_independent",
                   evaluation_prompt_version="adapter_query_only_v1")
        cand = dict(common, model_mode="d2l", context_mode="query_only")
        for path, manifest in ((reference, ref), (candidate, cand)):
            (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (path / "summary.json").write_text(json.dumps({"per_file": {name: {"examples": 1}}}), encoding="utf-8")
        row = {"id": "random_anonymous_4_tools:0", "predicted_tool": "tool_a", "raw_output": "tool_a"}
        (reference / "predictions_random_anonymous_4_tools.jsonl").write_text(
            json.dumps(row) + "\n", encoding="utf-8"
        )
        (candidate / "predictions_random_anonymous_4_tools.jsonl").write_text(
            json.dumps(row) + "\n", encoding="utf-8"
        )
        self.assertEqual(compare_runs(reference, candidate), [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                compare_main(["--reference", str(reference), "--candidate", str(candidate)]),
                0,
            )
        changed = dict(row, predicted_tool="tool_b", raw_output="tool_b")
        (candidate / "predictions_random_anonymous_4_tools.jsonl").write_text(
            json.dumps(changed) + "\n", encoding="utf-8"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                compare_main(["--reference", str(reference), "--candidate", str(candidate)]),
                1,
            )
        candidate_rows = candidate / "predictions_random_anonymous_4_tools.jsonl"
        candidate_rows.write_text("", encoding="utf-8")
        self.assertIn("prediction count", compare_runs(reference, candidate)[0])
        candidate_rows.write_text(json.dumps({"id": row["id"]}) + "\n", encoding="utf-8")
        self.assertIn("invalid prediction row", compare_runs(reference, candidate)[0])
        (candidate / "manifest.json").write_text(json.dumps(dict(cand, seed=2)), encoding="utf-8")
        self.assertIn("manifests differ on seed", compare_runs(reference, candidate)[0])

    def test_slurm_array_order_matches_context_modes(self):
        script = (
            Path(__file__).resolve().parents[1] / "scripts" / "eval_partial_context.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(" ".join(CONTEXT_MODES), script)
        self.assertIn("MODEL_MODES=(plain d2l)", script)
        self.assertIn("#SBATCH --array=0-13%2", script)
        self.assertIn("#SBATCH --account=m4999_g", script)
