import unittest

from tool_selection.scoring import extract_tool_names, score_selection


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.candidates = ["weather.lookup", "calendar.create"]

    def test_exact_name(self):
        self.assertEqual(
            extract_tool_names("weather.lookup", self.candidates), ["weather.lookup"]
        )

    def test_json_tool_call(self):
        output = '{"function":{"name":"calendar.create","arguments":{}}}'
        self.assertEqual(
            extract_tool_names(output, self.candidates), ["calendar.create"]
        )

    def test_rejects_non_catalog_name(self):
        self.assertEqual(extract_tool_names("email.send", self.candidates), [])

    def test_exact_set_match(self):
        self.assertTrue(score_selection(["weather.lookup"], ("weather.lookup",)))
        self.assertFalse(
            score_selection(
                ["weather.lookup", "calendar.create"], ("weather.lookup",)
            )
        )


if __name__ == "__main__":
    unittest.main()

