import json
import tempfile
import unittest
from pathlib import Path

from tool_selection.jamal_data import load_eval_file
from tool_selection.setup1_prompt_catalog import INSTRUCTION
from tool_selection.setup2_pretrained_d2l import (
    backend_tools,
    render_adapter_query,
    render_internalized_catalog,
    summarize,
)


def _tool(name, description):
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": {}},
    }


class Setup2Test(unittest.TestCase):
    def setUp(self):
        row = {
            "tools": [_tool("tool_b", "second"), _tool("tool_a", "first")],
            "correct_tool": "tool_a",
            "query": "do the first thing",
        }
        directory = Path(tempfile.mkdtemp())
        (directory / "f.jsonl").write_text(json.dumps(row) + "\n")
        [self.record] = load_eval_file(directory, "f.jsonl", verify=False)

    def test_catalog_is_internalized_in_supplied_order(self):
        catalog = render_internalized_catalog(self.record)
        self.assertLess(catalog.index('"tool_b"'), catalog.index('"tool_a"'))
        self.assertIn('"description": "second"', catalog)
        self.assertNotIn("correct_tool", catalog)

    def test_query_reuses_instruction_without_catalog_or_answer(self):
        query = render_adapter_query(self.record)
        self.assertTrue(query.startswith(INSTRUCTION))
        self.assertTrue(query.endswith("User request: do the first thing"))
        self.assertNotIn("tool_a", query)
        self.assertNotIn("tool_b", query)

    def test_backend_tools_flatten_only_the_openai_wrapper(self):
        tools = backend_tools(self.record)
        self.assertEqual([tool["name"] for tool in tools], ["tool_b", "tool_a"])
        self.assertEqual(tools[0]["description"], "second")

    def test_summary_reports_exact_accuracy(self):
        row = {
            "correct": True,
            "valid": True,
            "catalog_characters": 100,
            "prompt_tokens": 20,
            "internalize_seconds": 1.0,
            "generate_seconds": 0.2,
            "peak_gpu_memory_bytes": 123,
        }
        result = summarize([row, {**row, "correct": False}])
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["valid_selection_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
