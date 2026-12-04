import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from tool_selection.decision_models.records import (
    CONTAMINATION_NOTE,
    INSTRUCTION,
    REVISION,
    VENDOR_SHA256,
    assert_catalog_retained,
    assert_state_retained,
    build_choice_record,
    select_label,
    vendored_encoder_sha256,
)
from tool_selection.decision_models.clef import resolved_revision, validate_scores
from tool_selection.decision_models.vendor.clef_flash.joint_schema_model import encode_record
from tool_selection.eval_decision_model import (
    OFFICIAL_EXAMPLE_COUNT,
    RESULT_FIELDS,
    aggregate,
    assert_official_count,
    build_manifest,
    build_result_row,
    build_summary,
    decisions_agree,
    resolve_files,
    run_dir_name,
    score_choice,
    validate_complete,
    write_results,
)
from tool_selection.jamal_data import EVAL_FILES, EvalRecord


class CharTokenizer:
    def __call__(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("decision encoding must not add special tokens")
        return type("Encoded", (), {"input_ids": [ord(character) for character in text]})()


def _tool(name, description="desc", marker="PARAM_SENTINEL"):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "marker": marker},
        },
    }


def _record(tools, correct="GROUND_TRUTH_SENTINEL", query="do the thing", filename="random_anonymous_4_tools.jsonl"):
    return EvalRecord(
        file=filename,
        index=0,
        query=query,
        tools=tuple(tools),
        correct_tool=correct,
    )


def _row(record, predicted, **overrides):
    row = build_result_row(
        record,
        tool_detail="full",
        predicted_tool=predicted,
        option_label="option_00",
        probabilities=[{"label": "option_00", "tool": predicted or "", "probability": 1.0}],
        input_tokens=10,
        preprocess_seconds=0.25,
        decision_seconds=0.75,
        peak_gpu_memory_bytes=5,
    )
    row.update(overrides)
    return row


class DecisionRecordTest(unittest.TestCase):
    def test_synthetic_mapping_keeps_catalog_order_and_hides_the_label(self):
        record = _record(
            [
                _tool("zeta", "UNIQUE_DESC_ZETA"),
                _tool("alpha", "UNIQUE_DESC_ALPHA"),
                _tool("mu", "UNIQUE_DESC_MU"),
            ],
            query="use the catalog",
        )
        built = build_choice_record(record, "full")
        criteria = built.request["questions"]["tool"]["criteria"]
        self.assertEqual(built.request["state"], "use the catalog")
        self.assertEqual(built.request["questions"]["tool"]["instructions"], INSTRUCTION)
        self.assertEqual(list(criteria), ["option_00", "option_01", "option_02"])
        self.assertEqual(
            [criteria[label]["function"]["name"] for label in criteria],
            ["zeta", "alpha", "mu"],
        )
        self.assertEqual(criteria["option_00"]["function"]["parameters"]["marker"], "PARAM_SENTINEL")
        blob = json.dumps(built.request)
        self.assertNotIn("GROUND_TRUTH_SENTINEL", blob)
        self.assertNotIn(record.correct_tool, INSTRUCTION)

        encoded = encode_record(CharTokenizer(), built.request, max_length=10**6)
        self.assertEqual(
            encoded.questions[0].option_ids, ("option_00", "option_01", "option_02")
        )
        assert_catalog_retained(encoded.questions[0].option_ids, built.labels)

    def test_twenty_four_candidates_keep_schemas_until_the_schema_mode_drops_them(self):
        tools = [_tool(f"tool_{index:02d}", marker=f"marker-{index}") for index in range(24)]
        record = _record(tools, correct="tool_00", filename="hard_named_24_tools.jsonl")
        full = build_choice_record(record, "full")
        labels = [f"option_{index:02d}" for index in range(24)]
        self.assertEqual(list(full.request["questions"]["tool"]["criteria"]), labels)
        for index, label in enumerate(labels):
            function = full.request["questions"]["tool"]["criteria"][label]["function"]
            self.assertEqual(function["parameters"]["marker"], f"marker-{index}")
        encoded = encode_record(CharTokenizer(), full.request, max_length=10**6)
        self.assertEqual(encoded.questions[0].option_ids, tuple(labels))

        hidden = build_choice_record(record, "names_descriptions")
        for label in labels:
            function = hidden.request["questions"]["tool"]["criteria"][label]["function"]
            self.assertNotIn("parameters", function)
            self.assertIn("description", function)
            self.assertTrue(function["name"].startswith("tool_"))
        self.assertNotIn("marker-0", json.dumps(hidden.request))

    def test_truncation_guard_rejects_a_shortened_state(self):
        tokenizer = CharTokenizer()
        record = _record([_tool("zeta"), _tool("alpha")], query="q" * 50)
        request = build_choice_record(record, "full").request
        full = encode_record(tokenizer, request, max_length=10**6)
        empty = dict(request)
        empty["state"] = ""
        empty_full = encode_record(tokenizer, empty, max_length=10**6)
        assert_state_retained(tokenizer, request["state"], full.input_ids, empty_full.input_ids)

        shortened = encode_record(tokenizer, request, max_length=len(full.input_ids) - 10)
        empty_short = encode_record(tokenizer, empty, max_length=len(full.input_ids) - 10)
        with self.assertRaises(RuntimeError):
            assert_state_retained(
                tokenizer, request["state"], shortened.input_ids, empty_short.input_ids
            )

    def test_equal_logits_select_the_earliest_catalog_index(self):
        labels = ["option_00", "option_01", "option_02"]
        self.assertEqual(select_label([0.2, 0.2, 0.2], labels), "option_00")
        self.assertEqual(select_label([0.1, 0.4, 0.4], labels), "option_01")

    def test_vendored_encoder_matches_the_pinned_revision(self):
        self.assertEqual(vendored_encoder_sha256(), VENDOR_SHA256)
        self.assertEqual(REVISION, "22b75507981345858dd152fbd9a6f8c0c4068b0a")


class DecisionScoreTest(unittest.TestCase):
    def test_invalid_and_wrong_names_stay_in_the_denominator(self):
        candidates = ["zeta", "alpha"]
        self.assertEqual(score_choice("zeta", "zeta", candidates), (True, True))
        self.assertEqual(score_choice("alpha", "zeta", candidates), (True, False))
        self.assertEqual(score_choice(None, "zeta", candidates), (False, False))
        self.assertEqual(score_choice("not-a-tool", "zeta", candidates), (False, False))

        record = _record([_tool("zeta"), _tool("alpha")], correct="zeta")
        wide_tools = [_tool(f"tool_{index:02d}") for index in range(24)]
        wide_tools[1] = _tool("alpha")
        wide = EvalRecord(
            file="hard_named_24_tools.jsonl",
            index=1,
            query="do the thing",
            tools=tuple(wide_tools),
            correct_tool="tool_00",
        )
        rows_by_file = {
            "random_anonymous_4_tools.jsonl": [
                _row(record, "zeta"),
                _row(record, None, peak_gpu_memory_bytes=9, input_tokens=30),
            ],
            "hard_named_24_tools.jsonl": [_row(wide, "alpha")],
        }
        summary = build_summary(rows_by_file, {"experiment_id": "clef"})
        self.assertEqual(summary["overall"]["examples"], 3)
        self.assertEqual(summary["overall"]["correct"], 1)
        self.assertEqual(summary["overall"]["accuracy"], 1 / 3)
        self.assertEqual(summary["overall"]["valid_selection_rate"], 2 / 3)
        self.assertEqual(summary["by_condition"]["random_anonymous"]["examples"], 2)
        self.assertEqual(summary["by_condition"]["hard_named"]["examples"], 1)
        self.assertEqual(summary["by_catalog_size"]["2"]["examples"], 2)
        self.assertEqual(summary["by_catalog_size"]["24"]["examples"], 1)
        self.assertIsNone(summary["overall"]["ttft_seconds"])
        self.assertEqual(summary["overall"]["timing_kind"], "not_applicable")
        self.assertEqual(summary["overall"]["decisions_per_second"], 3 / 3)
        self.assertEqual(summary["contamination_note"], CONTAMINATION_NOTE)

    def test_repeat_agreement_accepts_the_same_distribution(self):
        probabilities = [
            {"label": "option_00", "tool": "zeta", "probability": 0.5},
            {"label": "option_01", "tool": "alpha", "probability": 0.5},
        ]
        self.assertTrue(
            decisions_agree("option_00", "option_00", probabilities, probabilities)
        )
        shifted = [dict(probabilities[0], probability=0.9), dict(probabilities[1], probability=0.1)]
        self.assertFalse(decisions_agree("option_00", "option_00", probabilities, shifted))
        self.assertFalse(decisions_agree("option_00", "option_01", probabilities, probabilities))
        invalid = [dict(probabilities[0], probability=float("nan")), probabilities[1]]
        self.assertFalse(decisions_agree("option_00", "option_00", invalid, invalid))

    def test_invalid_scores_and_unverified_local_weights(self):
        with self.assertRaisesRegex(RuntimeError, "record-4"):
            validate_scores("record-4", [float("inf")], [1.0])
        with self.assertRaisesRegex(RuntimeError, "record-5"):
            validate_scores("record-5", [0.5], [float("nan")])
        snapshot = Path("/cache/snapshots") / REVISION
        self.assertEqual(resolved_revision(snapshot, local=False), REVISION)
        self.assertIsNone(resolved_revision(snapshot, local=True))

    def test_full_official_run_must_contain_1600_rows(self):
        files = list(EVAL_FILES)
        full = {name: [{}] * 200 for name in files}
        self.assertEqual(sum(len(rows) for rows in full.values()), OFFICIAL_EXAMPLE_COUNT)
        assert_official_count(full, files, None)
        validate_complete(full, {name: 200 for name in files})
        short = dict(full)
        short[files[-1]] = short[files[-1]][:-1]
        with self.assertRaises(RuntimeError):
            assert_official_count(short, files, None)
        assert_official_count({files[0]: [{}]}, [files[0]], None)
        with self.assertRaises(RuntimeError):
            validate_complete({files[0]: [{}]}, {files[0]: 2})

    def test_limit_writes_outputs_and_a_short_file_writes_nothing(self):
        record = _record([_tool("zeta")], correct="zeta")
        row = _row(record, "zeta")
        self.assertEqual(aggregate([row])["accuracy"], 1.0)
        started = datetime(2026, 12, 3, tzinfo=timezone.utc)
        self.assertEqual(run_dir_name(started, "full", 2), "20261203T000000Z_clef-flash_full_limit2")
        manifest = build_manifest(
            experiment_id="clef_flash_smoke",
            revision=None,
            requested_revision=REVISION,
            model_path="/weights",
            tool_detail="full",
            max_length=16384,
            seed=5470,
            parameter_count=3,
            dtype="bfloat16",
            attn_implementation="sdpa",
            linear_attention_kernel="pytorch_fallback",
            capability="8.0",
            load_seconds=1.5,
            args={"limit": 2},
            command="python -m tool_selection.eval_decision_model",
            data_sha256={"random_anonymous_4_tools.jsonl": "abc"},
            python_version="3.11",
            packages={"torch": "2.11.0", "transformers": "5.10.2"},
            gpu="A100",
            gpu_total_memory_bytes=80,
            example_request={"state": record.query, "questions": {}},
            started_at_utc=started.isoformat(),
        )
        self.assertEqual(manifest["contamination_note"], CONTAMINATION_NOTE)
        self.assertEqual(manifest["timing_kind"], "not_applicable")
        self.assertIsNone(manifest["revision"])
        self.assertEqual(manifest["requested_revision"], REVISION)
        self.assertEqual(manifest["model_source"], "local_unverified")
        self.assertEqual(manifest["vendored_joint_schema_sha256"], VENDOR_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "run"
            write_results(
                run_dir,
                {"random_anonymous_4_tools.jsonl": [row]},
                {"random_anonymous_4_tools.jsonl": 1},
                ["random_anonymous_4_tools.jsonl"],
                1,
                manifest,
                {"experiment_id": "clef_flash_smoke"},
            )
            written = json.loads(
                (run_dir / "predictions_random_anonymous_4_tools.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(written["predicted_tool"], "zeta")
            self.assertIsNone(written["ttft_seconds"])
            self.assertEqual(written["output_tokens"], 0)
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["overall"]["examples"], 1)
            self.assertIn("by_condition", summary)
            csv_text = (run_dir / "predictions_combined.csv").read_text(encoding="utf-8")
            self.assertEqual(csv_text.splitlines()[0].split(","), list(RESULT_FIELDS))
            self.assertTrue((run_dir / "manifest.json").is_file())
            refused = root / "refused"
            with self.assertRaises(RuntimeError):
                write_results(
                    refused,
                    {"random_anonymous_4_tools.jsonl": [row]},
                    {"random_anonymous_4_tools.jsonl": 2},
                    ["random_anonymous_4_tools.jsonl"],
                    2,
                    manifest,
                    {"experiment_id": "clef_flash_smoke"},
                )
            self.assertFalse((refused / "summary.json").exists())

    def test_file_selection_preserves_official_order(self):
        self.assertEqual(
            resolve_files(["hard_named_4_tools.jsonl", "random_anonymous_8_tools.jsonl"]),
            ["random_anonymous_8_tools.jsonl", "hard_named_4_tools.jsonl"],
        )
        with self.assertRaises(SystemExit):
            resolve_files(["not_official.jsonl"])

    def test_slurm_script_cannot_launch_the_full_run_by_itself(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "eval_decision_model.sh"
        text = script.read_text(encoding="utf-8")
        self.assertIn("FULL_EVAL", text)
        self.assertIn("EVAL_LIMIT", text)
        self.assertIn("venvs/clef", text)
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            self.assertNotIn("sbatch", stripped)
            self.assertNotIn(".venv", stripped)


if __name__ == "__main__":
    unittest.main()
