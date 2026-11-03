import unittest

from tool_selection.backends import allowed_candidate_tokens


class ConstrainedSelectionTest(unittest.TestCase):
    def test_shared_prefix_trie(self):
        candidates = [[10, 20, 30], [10, 20, 40], [11, 50]]
        self.assertEqual(allowed_candidate_tokens(candidates, [], 2), [10, 11])
        self.assertEqual(allowed_candidate_tokens(candidates, [10, 20], 2), [30, 40])
        self.assertEqual(allowed_candidate_tokens(candidates, [11, 50], 2), [2])

    def test_invalid_prefix_stops(self):
        self.assertEqual(allowed_candidate_tokens([[10]], [99], 2), [2])


if __name__ == "__main__":
    unittest.main()
