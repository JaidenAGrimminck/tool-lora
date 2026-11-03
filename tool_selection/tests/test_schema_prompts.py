import json
import tempfile
import unittest
from pathlib import Path

from tool_selection.prompts import render_catalog, render_query
from tool_selection.schema import load_jsonl


class SchemaAndPromptTest(unittest.TestCase):
    def test_catalog_and_query_are_separated(self):
        tools = [{"name": "weather.lookup", "description": "Forecast"}]
        catalog = render_catalog(tools)
        query = render_query("Will it rain?")
        self.assertIn("weather.lookup", catalog)
        self.assertNotIn("weather.lookup", query)
        self.assertNotIn("Will it rain?", catalog)

    def test_load_jsonl(self):
        row = {
            "id": "x",
            "query": "q",
            "tools": [{"name": "a"}, {"name": "b"}],
            "expected_tools": ["b"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            loaded = load_jsonl(path)
        self.assertEqual(loaded[0].expected_tools, ("b",))


if __name__ == "__main__":
    unittest.main()

