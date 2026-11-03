import unittest
from pathlib import Path

from tool_selection.schema import load_jsonl


class PinnedDatasetTest(unittest.TestCase):
    def test_bfcl_multiple_contract(self):
        root = Path(__file__).resolve().parents[2]
        examples = load_jsonl(root / "tool_selection/data/bfcl_v3_multiple.jsonl")
        self.assertEqual(len(examples), 200)
        self.assertTrue(all(2 <= len(example.tools) <= 4 for example in examples))
        self.assertTrue(all(len(example.expected_tools) == 1 for example in examples))


if __name__ == "__main__":
    unittest.main()

