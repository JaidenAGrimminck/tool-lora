import json
import random
import unittest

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
)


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
            self.assertIn(", ".join(names), prompt)
            self.assertNotIn("description", prompt)
            self.assertTrue(prompt.endswith(f"User request: {example.query}"))

    def test_heldout_label_tools_never_in_train(self):
        rows = [nemotron_row([tool(f"f{i}"), tool(f"g{i}")],
                             [{"role": "user", "content": f"q{i}"},
                              {"role": "assistant", "content": "", "tool_calls": [call(f"f{i}")]}],
                             uid=str(i)) for i in range(100)]
        train, val, summary = prepare({"nemotron": rows}, None, seed=1, val_fraction=0.1)
        self.assertEqual(summary["held_out_label_tools"], 10)
        train_labels = {r["original_label"] for r in train}
        val_labels = {r["original_label"] for r in val}
        self.assertTrue(val_labels)
        self.assertFalse(train_labels & val_labels)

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


if __name__ == "__main__":
    unittest.main()
