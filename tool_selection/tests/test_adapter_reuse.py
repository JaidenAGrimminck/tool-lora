import csv
import re
import statistics
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from tool_selection.adapter_prompts import render_adapter_context, render_adapter_prompt
from tool_selection.benchmark_adapter_reuse import (
    MEMORY_NOTE,
    STACK_NOTE,
    AdapterSession,
    accuracy_summary,
    amortized_seconds,
    break_even_requests,
    build_workload,
    catalog_fingerprint,
    file_for,
    limited,
    lora_delta,
    memory_phase,
    merged_weight_delta,
    name_key,
    parse_args,
    prefix_metrics,
    prefix_requests,
    scan_catalogs,
    select_fixed_catalog,
    serving_flags,
    still_on_cuda,
    summarize_config,
    workload_hash,
)
from tool_selection.benchmark_prefix_cache import running_inside_d2l_venv, timed_requests
from tool_selection.eval_adapter import AdapterRunner, CSV_FIELDS, export_to_csv
from tool_selection.jamal_data import EvalRecord
from tool_selection.setup1_prompt_catalog import INSTRUCTION


def _tool(name, description="desc", marker="same"):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "marker": marker},
        },
    }


def _record(
    index, description, query, tools=None, filename="random_anonymous_4_tools.jsonl"
):
    chosen = (
        tuple(tools)
        if tools is not None
        else (_tool("tool_a", description), _tool("tool_b", "other"))
    )
    return EvalRecord(filename, index, query, chosen, chosen[0]["function"]["name"])


class _FakeModel:
    def __init__(self):
        self.generated_loras = None
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1
        self.generated_loras = None

    def internalize(self, text):
        self.generated_loras = {"context": text}


class EvaluatorReuseTest(unittest.TestCase):
    def test_real_runner_reuses_only_exact_context_with_clean_hooks(self):
        class Model(_FakeModel):
            device = "cpu"

            def __init__(self):
                super().__init__()
                self.contexts = []
                self.hook = "base"

            def reset(self):
                super().reset()
                self.hook = "base"

            def patch_lora_forward(self):
                self.hook = "single"

            def internalize(self, text):
                assert torch.is_inference_mode_enabled()
                super().internalize(text)
                self.contexts.append(text)
                self.patch_lora_forward()

            def generate(self, **kwargs):
                assert self.hook == "single" and self.generated_loras
                self.hook = "wrapped"
                return torch.tensor([[0, int("rewritten" in self.generated_loras["context"])]])

        class Tokenizer:
            pad_token_id = 0

            def apply_chat_template(self, *_args, **_kwargs):
                return torch.tensor([[0]])

            def encode(self, *_args, **_kwargs):
                return [1]

            def decode(self, tokens, **_kwargs):
                return ("tool_a", "tool_b")[int(tokens[0])]

        noop = lambda *args: None
        runner = AdapterRunner.__new__(AdapterRunner)
        runner.model = Model()
        runner.torch = SimpleNamespace(
            cuda=SimpleNamespace(manual_seed_all=noop, empty_cache=noop, reset_peak_memory_stats=noop,
                                 synchronize=noop, max_memory_allocated=lambda: 0),
            manual_seed=noop, inference_mode=torch.inference_mode, ones_like=torch.ones_like,
        )
        runner.seed, runner.prompt_mode = 1, "query_only"
        runner.tokenizer, runner.eos_ids = Tokenizer(), [0]
        runner.TimedConstraint = lambda *_: SimpleNamespace(timestamps=[])
        runner.config = SimpleNamespace(num_hidden_layers=1, num_key_value_heads=1, head_dim=1)
        records = [_record(0, "first", "first"), _record(1, "rewritten", "second"),
                   _record(2, "first", "third")]
        rows = runner.predict_file(records, reuse=True)
        self.assertEqual([row["index"] for row in rows], [0, 1, 2])
        self.assertEqual([row["predicted_tool"] for row in rows], ["tool_a", "tool_b", "tool_a"])
        self.assertEqual([row["adapter_reused"] for row in rows], [False, False, True])
        self.assertEqual(rows[2]["internalize_seconds"], 0)
        self.assertEqual(len(runner.model.contexts), 2)
        self.assertIsNone(runner.model.generated_loras)
        independent = runner.predict_file(records, reuse=False)
        self.assertEqual([row["raw_output"] for row in rows], [row["raw_output"] for row in independent])
        self.assertEqual(len(runner.model.contexts), 5)

    def test_legacy_prompt_and_csv_contract(self):
        names = ["alpha", "beta"]
        query_only = f"{INSTRUCTION}\n\nUser request: hello"
        self.assertEqual(render_adapter_prompt(names, "hello"), query_only)
        self.assertEqual(render_adapter_prompt(names, "hello", "names_only"),
                         f"Available tools: alpha, beta\n\n{query_only}")
        documented = (Path(__file__).resolve().parents[1] / "CSV_SCHEMA.md").read_text()
        self.assertEqual(tuple(re.findall(r"(?m)^\| `(\w+)` \|", documented)), CSV_FIELDS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            query = 'Qué tiempo, "mañana"?\n¿Qué tal?'
            export_to_csv([{"query": query, "correct": False, "ttft_seconds": None}], path)
            with path.open(newline="", encoding="utf-8") as handle:
                [row] = csv.DictReader(handle)
            self.assertEqual((row["query"], row["correct"], row["ttft_seconds"]), (query, "False", ""))

    def test_prefix_control_warms_once_then_times_one_request_at_a_time(self):
        class Engine:
            def __init__(self):
                self.calls = 0
                self.reset_calls = 0
                self.since_reset = 0

            def generate(self, prompts, _params, *, use_tqdm):
                self.calls += 1
                assert not use_tqdm
                [prompt] = prompts
                self.since_reset += 1
                return [SimpleNamespace(
                    prompt_token_ids=prompt["prompt_token_ids"],
                    num_cached_tokens=1 if self.since_reset > 1 else 0,
                    outputs=[SimpleNamespace(token_ids=[9], text="tool_a")],
                )]

            def reset_prefix_cache(self):
                self.reset_calls += 1
                self.since_reset = 0
                return True

        engine = Engine()
        requests = [
            ({"catalog_fingerprint": "a", "catalog_size": 4, "request_index": i},
             {"prompt_token_ids": [1, i]}, object())
            for i in range(2)
        ]
        rows = timed_requests(engine, requests, cache_enabled=True)
        self.assertEqual((engine.calls, engine.reset_calls), (3, 1))
        self.assertEqual([row["cached_prompt_tokens"] for row in rows], [0, 1])


class FingerprintTest(unittest.TestCase):
    def test_order_and_schema_change_the_fingerprint_but_names_do_not(self):
        original = (_tool("tool_b", "second", "one"), _tool("tool_a", "first", "two"))
        reordered = (original[1], original[0])
        rewritten = (
            _tool("tool_b", "second", "changed"),
            _tool("tool_a", "first", "two"),
        )
        self.assertNotEqual(
            catalog_fingerprint(original), catalog_fingerprint(reordered)
        )
        self.assertNotEqual(
            catalog_fingerprint(original), catalog_fingerprint(rewritten)
        )
        self.assertEqual(name_key(original), name_key(rewritten))
        self.assertNotEqual(name_key(original), name_key(reordered))

    def test_scan_counts_name_collisions_separately_from_full_catalogs(self):
        filename = "random_anonymous_4_tools.jsonl"
        records = [
            _record(
                0, "a", "q0", (_tool("tool_a", marker="one"), _tool("tool_b")), filename
            ),
            _record(
                1, "b", "q1", (_tool("tool_a", marker="two"), _tool("tool_b")), filename
            ),
        ]
        report = scan_catalogs({filename: records})["files"][filename]
        self.assertEqual(report["unique_fingerprints"], 2)
        self.assertEqual(report["unique_name_keys"], 1)
        self.assertEqual(report["name_keys_with_multiple_fingerprints"], 1)
        self.assertTrue(scan_catalogs({filename: records})["name_key_is_not_identity"])


class SessionTest(unittest.TestCase):
    def test_reuse_resets_only_when_the_fingerprint_changes(self):
        model = _FakeModel()
        session = AdapterSession()
        self.assertEqual(
            session.prepare(model, "a", "ctx-a", reuse=True), "internalize"
        )
        self.assertEqual(session.reset_count, 0)
        self.assertEqual(session.prepare(model, "a", "ctx-a", reuse=True), "reuse")
        self.assertEqual(session.reset_count, 0)
        self.assertEqual(model.reset_calls, 0)
        self.assertEqual(
            session.prepare(model, "b", "ctx-b", reuse=True), "internalize"
        )
        self.assertEqual(session.reset_count, 1)
        self.assertEqual(model.generated_loras["context"], "ctx-b")

    def test_regenerate_resets_even_when_the_fingerprint_matches(self):
        model = _FakeModel()
        session = AdapterSession()
        session.prepare(model, "a", "ctx-a", reuse=False)
        session.prepare(model, "a", "ctx-a", reuse=False)
        self.assertEqual(session.reset_count, 1)
        self.assertEqual(session.internalize_count, 2)


class WorkloadTest(unittest.TestCase):
    def _datasets(self):
        filename = "random_anonymous_4_tools.jsonl"
        records = [
            _record(0, "x", "q0"),
            _record(1, "x" * 100, "q1"),
            _record(2, "x" * 50, "q2"),
            _record(3, "x" * 50, "q3"),
        ]
        return {filename: records}, filename

    def test_median_tie_uses_the_lowest_index(self):
        filename = "random_anonymous_4_tools.jsonl"
        records = [
            _record(0, "x", "q0", filename=filename),
            _record(1, "y" * 40, "q1", filename=filename),
        ]
        _catalog, index, _length = select_fixed_catalog(records)
        self.assertEqual(index, 0)

    def test_fixed_catalog_is_not_limited_to_the_query_pool(self):
        datasets, filename = self._datasets()
        _catalog, index, _length = select_fixed_catalog(datasets[filename])
        lengths = [
            len(render_adapter_context(record.tools)) for record in datasets[filename]
        ]
        median = statistics.median(lengths)
        expected = min(range(len(lengths)), key=lambda i: (abs(lengths[i] - median), i))
        self.assertEqual(index, expected)
        self.assertEqual(index, 2)
        rows = build_workload(
            datasets,
            condition="random_anonymous",
            sizes=[4],
            request_counts=[5],
            limit=2,
        )
        self.assertEqual([row["query_index"] for row in rows], [0, 1, 0, 1, 0])
        self.assertEqual({row["catalog_index"] for row in rows}, {2})
        self.assertTrue(all(row["accuracy_reportable"] is False for row in rows))
        self.assertTrue(
            all(row["workload_kind"] == "synthetic_fixed_catalog" for row in rows)
        )
        self.assertEqual(
            workload_hash(rows),
            workload_hash(
                build_workload(
                    datasets,
                    condition="random_anonymous",
                    sizes=[4],
                    request_counts=[5],
                    limit=2,
                )
            ),
        )
        self.assertEqual(prefix_requests(rows, 4, 2), rows[:2])
        self.assertIsNone(accuracy_summary(rows))

    def test_limit_slices_each_file_and_rejects_unknown_sizes(self):
        records = [_record(index, "x", f"q{index}") for index in range(4)]
        self.assertEqual(
            [record.index for record in limited(records, None)], [0, 1, 2, 3]
        )
        self.assertEqual([record.index for record in limited(records, 2)], [0, 1])
        with self.assertRaises(ValueError):
            limited(records, 0)
        with self.assertRaises(ValueError):
            file_for("random_anonymous", 3)


class MergeMathTest(unittest.TestCase):
    def test_delta_matches_the_eval_einsum_including_bias_rank(self):
        torch.manual_seed(5470)
        rank_a = torch.randn(3, 5)
        rank_b = torch.randn(3, 4)
        inputs = torch.randn(6, 5)
        scaling = 16.0
        dense = inputs @ merged_weight_delta(rank_a, rank_b, scaling).T
        self.assertTrue(
            torch.allclose(lora_delta(inputs, rank_a, rank_b, scaling), dense)
        )

        bias_a = torch.randn(3, 5)
        bias_b = torch.randn(3, 4)
        full_a = torch.cat([rank_a, bias_a], dim=0)
        full_b = torch.cat([rank_b, bias_b], dim=0)
        fused = inputs @ merged_weight_delta(full_a, full_b, scaling).T
        self.assertTrue(
            torch.allclose(lora_delta(inputs, full_a, full_b, scaling), fused)
        )

        padded_a = torch.cat([rank_a, torch.zeros(3, 5)], dim=0)
        padded_b = torch.cat([rank_b, torch.zeros(3, 4)], dim=0)
        self.assertTrue(
            torch.allclose(
                lora_delta(inputs, rank_a, rank_b, scaling),
                lora_delta(inputs, padded_a, padded_b, scaling),
            )
        )
        self.assertTrue(
            torch.allclose(
                merged_weight_delta(rank_a.unsqueeze(0), rank_b.unsqueeze(0), scaling),
                merged_weight_delta(rank_a, rank_b, scaling),
            )
        )
        with self.assertRaises(ValueError):
            merged_weight_delta(torch.randn(2, 3, 5), torch.randn(2, 3, 4), scaling)


class AggregateTest(unittest.TestCase):
    def test_break_even_is_absent_when_warm_d2l_is_slower(self):
        self.assertEqual(
            break_even_requests(10.0, 0.5, 0.4),
            (None, "warm_d2l_not_faster_than_full_prompt"),
        )
        self.assertEqual(break_even_requests(10.0, 0.2, 0.5), (34, None))
        self.assertEqual(break_even_requests(0.0, 0.2, 0.5), (1, None))
        self.assertEqual(amortized_seconds(10.0, 2.0, 4), 4.5)

    def test_prefix_metrics_drop_warmup_and_flags_are_not_batching(self):
        trial = {
            "one_time_seconds": 10.0,
            "adapter_generation_seconds": 10.0,
            "adapter_generation_peak_allocated_bytes": 5,
            "stored_adapter_bytes": 8,
            "combined_rank": 16,
            "release": "moved_to_cpu",
            "resident_serving_allocated_bytes": 3,
            "resident_modules": ["base_model", "retained_adapter"],
            "handoff_seconds": 2,
            "handoff_peak_allocated_bytes": 5,
            "rows": [
                {
                    "warmup": True,
                    "total_seconds": 100.0,
                    "loop_elapsed_seconds": None,
                    "ttft_seconds": 9.0,
                    "tpot_seconds": 9.0,
                },
                {
                    "warmup": False,
                    "config": "D",
                    "generate_peak_allocated_bytes": 4,
                    "total_seconds": 2.0,
                    "loop_elapsed_seconds": 2.0,
                    "ttft_seconds": 1.0,
                    "tpot_seconds": 0.1,
                },
                {
                    "warmup": False,
                    "config": "D",
                    "generate_peak_allocated_bytes": 50,
                    "total_seconds": 4.0,
                    "loop_elapsed_seconds": 6.0,
                    "ttft_seconds": 1.5,
                    "tpot_seconds": 0.2,
                },
            ],
        }
        first = prefix_metrics(trial, 1)
        self.assertEqual(first["warm_median_total"], 2.0)
        self.assertEqual(first["elapsed_seconds"], 2.0)
        self.assertEqual(first["serving_peak_allocated_bytes"], 4)
        both = prefix_metrics(trial, 2)
        self.assertEqual(both["warm_median_total"], 3.0)
        self.assertEqual(both["serving_peak_allocated_bytes"], 50)
        self.assertAlmostEqual(both["amortized_seconds"], 8.0)
        summary = summarize_config([trial], [1])
        self.assertIsNone(summary["1"]["break_even_requests"])
        self.assertEqual(
            summary["1"]["resident_modules"], ["base_model", "retained_adapter"]
        )
        trial_b = dict(trial, rows=[
            trial["rows"][0],
            dict(trial["rows"][1], config="B", internalize_seconds=2, internalize_peak_allocated_bytes=6),
            dict(trial["rows"][2], config="B", internalize_seconds=12, internalize_peak_allocated_bytes=60),
        ])
        self.assertEqual(prefix_metrics(trial_b, 1)["adapter_generation_peak_allocated_bytes"], 6)
        self.assertEqual(prefix_metrics(trial_b, 2)["adapter_generation_seconds"], 7)
        flags = [serving_flags(config) for config in ("A", "B", "C", "D")]
        self.assertEqual(len({item["execution_mode"] for item in flags}), 4)
        self.assertTrue(
            all(
                item["prefix_caching"] is False and item["batch_size"] == 1
                for item in flags
            )
        )
        self.assertTrue(all(item["accuracy_reportable"] is False for item in flags))

    def test_memory_phase_is_not_a_kv_cache_measurement(self):
        phase = memory_phase(
            "serving_handoff",
            {"allocated_bytes": 1, "reserved_bytes": 2, "peak_allocated_bytes": 3},
            ["base_model"],
        )
        self.assertFalse(phase["peak_is_kv_cache"])
        self.assertIn("not KV-cache", phase["note"])
        self.assertIn("not KV-cache", MEMORY_NOTE)
        self.assertIn("89.0625%", STACK_NOTE)
        self.assertFalse(still_on_cuda(torch.nn.Linear(2, 2)))

    def test_reportable_rows_can_still_be_counted(self):
        counted = accuracy_summary(
            [
                {"accuracy_reportable": True, "correct": True},
                {"accuracy_reportable": True, "correct": False},
            ]
        )
        self.assertEqual(counted["accuracy"], 0.5)


class ArgsTest(unittest.TestCase):
    def test_include_1000_is_opt_in(self):
        args = parse_args(
            [
                "--checkpoint",
                "checkpoint.bin",
                "--data-dir",
                "data",
                "--include-1000",
                "--requests",
                "10",
                "1",
            ]
        )
        self.assertEqual(args.requests, [1, 10, 1000])
        smoke = parse_args(["--checkpoint", "checkpoint.bin", "--data-dir", "data"])
        self.assertEqual(smoke.requests, [1, 10, 50, 100])
        self.assertEqual(smoke.seed, 5470)

    def test_prefix_cache_refuses_the_d2l_venv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            venv = root / ".venv"
            venv.mkdir()
            other = root / "other"
            other.mkdir()
            self.assertTrue(running_inside_d2l_venv(venv, root))
            self.assertFalse(running_inside_d2l_venv(other, root))


if __name__ == "__main__":
    unittest.main()
