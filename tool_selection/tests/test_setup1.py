import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tool_selection.jamal_data import load_eval_file
from tool_selection.setup1_prompt_catalog import (
    allowed_next_tokens,
    kv_cache_bytes,
    parse_free_form,
    render_prompt,
)


def _tool(name, description="d"):
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": {}},
    }


RECORD = {
    "tools": [_tool("tool_b", "second"), _tool("tool_a", "first")],
    "correct_tool": "tool_a",
    "query": "do the first thing",
}


class LoaderTest(unittest.TestCase):
    def _write(self, rows, name="random_anonymous_4_tools.jsonl"):
        directory = Path(tempfile.mkdtemp())
        (directory / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return directory, name

    def test_loads_and_preserves_tool_order(self):
        directory, name = self._write([RECORD])
        [record] = load_eval_file(directory, name, verify=False)
        self.assertEqual(record.tool_names, ["tool_b", "tool_a"])
        self.assertEqual(record.correct_tool, "tool_a")
        self.assertEqual(record.record_id, "random_anonymous_4_tools:0")

    def test_rejects_modified_file(self):
        directory, name = self._write([RECORD])
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_eval_file(directory, name, verify=True)

    def test_rejects_correct_tool_outside_catalog(self):
        directory, name = self._write([{**RECORD, "correct_tool": "tool_z"}])
        with self.assertRaisesRegex(ValueError, "not in catalog"):
            load_eval_file(directory, name, verify=False)


class PromptTest(unittest.TestCase):
    def test_prompt_contains_ordered_catalog_but_not_answer_field(self):
        directory = Path(tempfile.mkdtemp())
        (directory / "f.jsonl").write_text(json.dumps(RECORD) + "\n")
        prompt = render_prompt(load_eval_file(directory, "f.jsonl", verify=False)[0])
        self.assertLess(prompt.index('"tool_b"'), prompt.index('"tool_a"'))
        self.assertIn('"description": "second"', prompt)
        self.assertNotIn("correct_tool", prompt)
        self.assertTrue(prompt.endswith("User request: do the first thing"))


class ParseTest(unittest.TestCase):
    candidates = ["tool_a", "tool_b", "weather.get", "weather.get_hourly"]

    def test_exact(self):
        self.assertEqual(parse_free_form(" `tool_a`\n", self.candidates), "tool_a")

    def test_prefix_name_is_not_confused(self):
        self.assertEqual(
            parse_free_form("use weather.get_hourly", self.candidates),
            "weather.get_hourly",
        )

    def test_ambiguous_or_missing_is_invalid(self):
        self.assertIsNone(parse_free_form("tool_a or tool_b", self.candidates))
        self.assertIsNone(parse_free_form("tool_q", self.candidates))


class ConstraintTest(unittest.TestCase):
    def test_prefix_walk(self):
        ids = [[5, 6], [5, 7, 8]]
        self.assertEqual(allowed_next_tokens(ids, [], 99), [5])
        self.assertEqual(allowed_next_tokens(ids, [5], 99), [6, 7])
        self.assertEqual(allowed_next_tokens(ids, [5, 6], 99), [99])
        self.assertEqual(allowed_next_tokens(ids, [5, 7], 99), [8])


class KVTest(unittest.TestCase):
    def test_gemma2_2b_sliding_window(self):
        config = SimpleNamespace(
            num_hidden_layers=26, num_key_value_heads=4, head_dim=256, sliding_window=4096
        )
        per_layer_position = 2 * 4 * 256 * 2
        self.assertEqual(kv_cache_bytes(config, 1000), 26 * 1000 * per_layer_position)
        self.assertEqual(
            kv_cache_bytes(config, 5000),
            (13 * 4096 + 13 * 5000) * per_layer_position,
        )


if __name__ == "__main__":
    unittest.main()
