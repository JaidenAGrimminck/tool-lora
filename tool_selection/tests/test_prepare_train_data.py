import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tool_selection.compare_checkpoints import compare_states
from tool_selection.jamal_data import EvalRecord
from tool_selection.prepare_train_data import (
    EvalOverlap,
    audit,
    Example,
    ToolPool,
    build_example,
    extract_nemotron,
    extract_toucan,
    prepare,
    publish_dataset,
)
from tool_selection.verify_overlap_independent import iter_rows, verify_overlap


def tool(name, description="does a thing"):
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": {}}}}


def nemotron_row(tools, messages, uid="n1"):
    return {"uuid": uid, "metadata": json.dumps({"tools": tools}), "messages": messages}


def call(name):
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": "{}"}}


class ExtractTest(unittest.TestCase):
    def test_nemotron_first_call_is_label(self):
        row = nemotron_row(
            [tool("get_vin"), tool("get_reg")],
            [{"role": "user", "content": "check my vin", "tool_calls": []},
             {"role": "assistant", "content": "", "tool_calls": [call("get_reg"), call("get_vin")]}],
        )
        example, reason = extract_nemotron(row)
        self.assertEqual(reason, "ok")
        self.assertEqual(example.label, "get_reg")
        self.assertEqual(example.query, "check my vin")

    def test_nemotron_rejects_call_after_followup(self):
        row = nemotron_row(
            [tool("get_rentals")],
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "what city?"},
             {"role": "user", "content": "boston"},
             {"role": "assistant", "content": "", "tool_calls": [call("get_rentals")]}],
        )
        self.assertEqual(extract_nemotron(row), (None, "call_after_followup"))

    def test_nemotron_rejects_conflicting_duplicate_names(self):
        row = nemotron_row(
            [tool("dup", "one"), tool("dup", "two")],
            [{"role": "user", "content": "q"},
             {"role": "assistant", "content": "", "tool_calls": [call("dup")]}],
        )
        self.assertEqual(extract_nemotron(row), (None, "bad_catalog"))

    def test_toucan_requires_first_call_in_targets(self):
        tools = [tool("weather-ping"), tool("weather-get_weather")]
        messages = [{"role": "user", "content": "weather in Paris?"},
                    {"role": "tool_call", "content": "{'name': 'weather-ping', 'arguments': '{}'}"}]
        row = {"uuid": "t1", "tools": json.dumps(tools), "messages": json.dumps(messages),
               "target_tools": "get_weather"}
        self.assertEqual(extract_toucan(row), (None, "first_call_not_target"))
        messages[1]["content"] = "{'name': 'weather-get_weather', 'arguments': '{}'}"
        row["messages"] = json.dumps(messages)
        example, reason = extract_toucan(row)
        self.assertEqual((reason, example.label), ("ok", "weather-get_weather"))


class OverlapTest(unittest.TestCase):
    def setUp(self):
        record = EvalRecord(
            file="hard_named_4_tools.jsonl", index=0, query="Find the area of a triangle",
            tools=(tool("triangle_properties.get",
                        "Retrieve the dimensions, such as area and perimeter, of a triangle."),),
            correct_tool="triangle_properties.get",
        )
        anon = EvalRecord(
            file="random_anonymous_4_tools.jsonl", index=0, query="x",
            tools=(tool("tool_a", "Book a flight between two airports on a given date."),),
            correct_tool="tool_a",
        )
        self.overlap = EvalOverlap([record, anon])

    def test_same_name_overlaps(self):
        self.assertTrue(self.overlap.tool_overlaps(tool("triangle_properties.get", "other")))

    def test_anonymous_names_are_not_blocked(self):
        self.assertFalse(self.overlap.tool_overlaps(tool("tool_a", "translate text")))

    def test_near_duplicate_description_overlaps(self):
        renamed = tool("tri_dims", "Retrieve the dimensions such as area and perimeter of a triangle!")
        self.assertTrue(self.overlap.tool_overlaps(renamed))

    def test_unrelated_tool_passes(self):
        self.assertFalse(self.overlap.tool_overlaps(tool("get_weather", "Weather forecast for a city.")))

    def test_match_reports_evidence(self):
        hit = self.overlap.match(tool("tri", "Retrieve the dimensions, such as area and perimeter, of a triangle."))
        self.assertEqual(hit["rule"], "same_description")

    def test_prepare_removes_and_audit_is_clean(self):
        rows = [nemotron_row(
            [tool("triangle_properties.get"), tool("weather_now", "Current weather."),
             tool("tri2", "Retrieve the dimensions such as area and perimeter of a triangle")],
            [{"role": "user", "content": "weather in Rome?"},
             {"role": "assistant", "content": "", "tool_calls": [call("weather_now")]}], uid="ok"),
            nemotron_row([tool("triangle_properties.get"), tool("x")],
                         [{"role": "user", "content": "q"},
                          {"role": "assistant", "content": "", "tool_calls": [call("triangle_properties.get")]}],
                         uid="leak")]
        rows += [nemotron_row([tool(f"pad{i}", f"pad tool {i}"), tool(f"padb{i}", f"other pad {i}")],
                              [{"role": "user", "content": f"p{i}"},
                               {"role": "assistant", "content": "", "tool_calls": [call(f"pad{i}")]}],
                              uid=f"p{i}") for i in range(30)]
        train, val, summary = prepare({"nemotron": rows}, self.overlap, seed=0, val_fraction=0.0)
        self.assertEqual(summary["filters"]["nemotron"]["eval_tool_overlap"], 1)
        self.assertEqual(summary["filters"]["nemotron"]["eval_distractors_removed"], 2)
        self.assertEqual(len(summary["removed_samples"]["eval_distractor_removed"]), 2)
        self.assertEqual(audit(train + val, self.overlap)["leaks"], 0)

    def test_audit_catches_a_leak(self):
        leaked = {"uid": "bad", "anonymous": True, "prompts": ["User request: hello"],
                  "context": json.dumps(tool("tool_a", "Retrieve the dimensions, such as area and perimeter, of a triangle."))}
        self.assertEqual(audit([leaked], self.overlap)["leaks"], 1)

    def test_cases_found_by_independent_checker(self):
        records = [EvalRecord(
            file="hard_named_4_tools.jsonl", index=i, query=q, tools=(tool(n, d),), correct_tool=n)
            for i, (n, d, q) in enumerate([
                ("triangle.area", "Compute the area of a triangle.", "What is the capital of Brazil?"),
                ("sentiment.tweet", "Analyze the sentiment of a tweet", "q2"),
                ("db.query", "Query the database based on certain conditions.", "q3"),
                ("math.sqrt", "Calculates the square root of a number.", "q4"),
                ("users.age", "Return the user’s age in years.", "q5"),
            ])]
        overlap = EvalOverlap(records)
        # dotted eval name vs underscore training name
        self.assertTrue(overlap.tool_overlaps(tool("Triangle_Area", "something else")))
        # plural / inflection rewording
        self.assertTrue(overlap.tool_overlaps(tool("x1", "Analyze the sentiment of tweets")))
        self.assertTrue(overlap.tool_overlaps(tool("x2", "Calculate the square root of a number")))
        self.assertTrue(overlap.tool_overlaps(tool("x3", "Simulates querying a database based on certain conditions.")))
        # curly vs straight apostrophe
        self.assertTrue(overlap.tool_overlaps(tool("x4", "Return the user's age in years.")))
        # eval query embedded in a longer training query
        self.assertTrue(overlap.query_overlaps("Hi there! What is the capital of Brazil? Thanks."))
        # genuinely different tools still pass
        self.assertFalse(overlap.tool_overlaps(tool("get_news", "Fetch the latest world news headlines.")))
        self.assertFalse(overlap.tool_overlaps(tool("weather_now", "Current weather for a city.")))

    def test_query_overlap(self):
        self.assertTrue(self.overlap.query_overlaps("find the AREA of a triangle."))


class BuildTest(unittest.TestCase):
    def _examples(self, n=40):
        return [Example("nemotron", str(i), f"query {i}",
                        [tool(f"api{i}_search", f"search records {i}"), tool(f"api{i}_list", f"list {i}")],
                        f"api{i}_search") for i in range(n)]

    def test_catalog_sizes_labels_and_prompt(self):
        examples = self._examples()
        pool = ToolPool(examples)
        rng = random.Random(0)
        for example in examples:
            row, reason = build_example(example, pool, rng)
            self.assertEqual(reason, "ok")
            names = [json.loads(line)["function"]["name"] for line in row["context"].splitlines()]
            self.assertIn(row["num_tools"], (4, 8, 16, 24))
            self.assertEqual(len(names), row["num_tools"])
            self.assertEqual(len(set(names)), len(names))
            self.assertIn(row["responses"][0], names)
            if row["anonymous"]:
                self.assertEqual(names[0], "tool_a")
            else:
                self.assertEqual(row["responses"][0], example.label)
            prompt = row["prompts"][0]
            self.assertNotIn("Available tools:", prompt)
            self.assertTrue(all(name not in prompt for name in names))
            self.assertTrue(prompt.endswith(f"User request: {example.query}"))

    def test_heldout_label_tools_never_in_train(self):
        rows = [nemotron_row([tool(f"f{i}", f"isolated-identity-{i}-end"), tool(f"g{i}"),
                              tool(f"F{(i + 1) % 100}", f"isolated-identity-{(i + 1) % 100}-end")],
                             [{"role": "user", "content": f"q{i}"},
                              {"role": "assistant", "content": "", "tool_calls": [call(f"f{i}")]}],
                             uid=str(i)) for i in range(100)]
        train, val, summary = prepare({"nemotron": rows}, None, seed=1, val_fraction=0.1)
        self.assertEqual(summary["held_out_label_tools"], 10)
        train_labels = {r["original_label"] for r in train}
        val_labels = {r["original_label"] for r in val}
        self.assertTrue(val_labels)
        self.assertFalse(train_labels & val_labels)
        self.assertGreater(summary["filters"]["nemotron"]["held_out_distractors_removed"], 0)
        self.assertTrue(all(f"isolated-identity-{name[1:]}-end" not in row["context"]
                            for name in val_labels for row in train))

    def test_build_is_stable_across_python_hash_seeds(self):
        code = """
import json
from tool_selection.tests.test_prepare_train_data import tool, nemotron_row, call, prepare
rows = [
    nemotron_row([tool(f"select{i}", " ".join(f"token{k}" for k in range(i, i + 30))),
                  tool(f"extra{i}", f"extra argument {i}")],
                 [{"role": "user", "content": f"request {i}"},
                  {"role": "assistant", "tool_calls": [call(f"select{i}")]}], str(i))
    for i in range(64)
]
print(json.dumps(prepare({"nemotron": rows}, None, 47, 0.1), sort_keys=True))
"""
        def build(hash_seed):
            return subprocess.check_output(
                [sys.executable, "-c", code],
                cwd=Path(__file__).resolve().parents[2],
                env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
            )
        self.assertEqual(build(1), build(2))

    def test_distractors_come_from_the_same_source(self):
        def nrow(i):
            return nemotron_row([tool(f"plain_{i}"), tool(f"other_{i}")],
                                [{"role": "user", "content": f"q{i}"},
                                 {"role": "assistant", "content": "", "tool_calls": [call(f"plain_{i}")]}],
                                uid=f"n{i}")

        def trow(i):
            tools = [tool(f"srv-pref_{i}"), tool(f"srv-alt_{i}")]
            msgs = [{"role": "user", "content": f"t{i}"},
                    {"role": "tool_call", "content": f"{{'name': 'srv-pref_{i}', 'arguments': '{{}}'}}"}]
            return {"uuid": f"t{i}", "tools": json.dumps(tools), "messages": json.dumps(msgs),
                    "target_tools": f"pref_{i}"}

        train, _, _ = prepare({"nemotron": [nrow(i) for i in range(60)],
                               "toucan": [trow(i) for i in range(60)]}, None, 0, 0.0)
        for row in train:
            names = [json.loads(line)["function"]["name"] for line in row["context"].splitlines()]
            if row["anonymous"]:
                continue
            prefixed = [n.startswith("srv-") for n in names]
            self.assertTrue(all(prefixed) if row["source"] == "toucan" else not any(prefixed))


class PublicationTest(unittest.TestCase):
    def test_publish_only_after_independent_audit(self):
        from tool_selection.jamal_data import EVAL_FILES

        train = {"context": json.dumps(tool("local_tool", "floral arrangements")),
                 "prompts": ["User request: need flowers"], "responses": ["local_tool"],
                 "uid": "train-one", "source": "nemotron", "anonymous": False,
                 "original_label": "local_tool"}
        val = {**train, "uid": "val-one"}
        eval_row = {"query": "predict weather", "correct_tool": "forecast",
                    "tools": [tool("forecast", "temperature outlook")]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_dir, destination = root / "eval", root / "tool_sel_v2"
            eval_dir.mkdir()
            for name in EVAL_FILES:
                (eval_dir / name).write_text(json.dumps(eval_row) + "\n")

            def verify_synthetic(data, stage):
                self.assertFalse(destination.exists())
                return verify_overlap(data, stage, verify=False)

            module = "tool_selection.verify_overlap_independent.verify_overlap"
            with patch(module, side_effect=verify_synthetic):
                with self.assertRaisesRegex(ValueError, "answer.*not found"):
                    publish_dataset(destination, eval_dir, [train], [dict(val, responses=["absent"])],
                                    {"removed_samples": {}}, EvalOverlap([]))
                self.assertFalse(destination.exists())
                publish_dataset(destination, eval_dir, [train], [val],
                                {"removed_samples": {}}, EvalOverlap([]))
                self.assertEqual([split for split, _ in iter_rows(destination)], ["train", "val"])
                with self.assertRaises(FileExistsError):
                    publish_dataset(destination, eval_dir, [train], [val],
                                    {"removed_samples": {}}, EvalOverlap([]))

    def test_verifier_rejects_missing_empty_and_incomplete_splits(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                list(iter_rows(root))
            train = root / "train.parquet"
            pq.write_table(pa.table({"context": pa.array([], type=pa.string())}), train)
            with self.assertRaisesRegex(ValueError, "empty split"):
                list(iter_rows(root))
            pq.write_table(pa.table({"context": ["{}"]}), train)
            with self.assertRaisesRegex(ValueError, "missing columns"):
                list(iter_rows(root))


class CheckpointTest(unittest.TestCase):
    def test_normalizes_legacy_config_and_rejects_invalid_architecture(self):
        import torch

        old = {"base_model_name_or_path": "gemma", "hypernet_config": {"latent_size": 4},
               "ctx_encoder_args": {"layer_idx": 3}, "_orig_mod.head": torch.zeros(2)}
        new = {"base_model_name_or_path": "gemma",
               "hypernet_config": {"latent_size": 4, "num_pre_head_layers": 4,
                                   "use_per_rank_bias": False, "use_bias": True},
               "ctx_encoder_args": {"layer_idx": 3}, "head": torch.ones(2)}
        self.assertEqual(compare_states(old, new)[0], [])
        self.assertIn("shape mismatch", compare_states(old, dict(new, head=torch.ones(3)))[0][0])
        self.assertIn("ctx_encoder_args changed",
                      compare_states(old, dict(new, ctx_encoder_args={"layer_idx": 4}))[0])
        invalid_before = {**old, "_orig_mod.head": torch.tensor([0.0, float("nan")])}
        self.assertIn("before: invalid or non-finite tensor head", compare_states(invalid_before, new)[0])
        self.assertIn("after: duplicate normalized tensor key head",
                      compare_states(old, {**new, "_orig_mod.head": torch.ones(2)})[0])


if __name__ == "__main__":
    unittest.main()
