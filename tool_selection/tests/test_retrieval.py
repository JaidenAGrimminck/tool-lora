import inspect
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tool_selection.eval_retrieval import (
    aggregate,
    build_manifest,
    build_parser,
    evaluate_record,
    finalize_prediction,
    main,
    render_subset_prompt,
    retrieval_inputs,
    select_records,
    validate_args,
    write_results,
)
from tool_selection.jamal_data import load_eval_file
from tool_selection.retrievers import (
    BM25_K1,
    QUERY_PREFIX,
    BGEEmbedder,
    BM25Index,
    CatalogRetriever,
    catalog_sha256,
    mean_pool_embeddings,
    rank_indices,
    recall_at_ks,
    tokenize,
    tool_document,
    top_indices,
)
from tool_selection.setup1_prompt_catalog import allowed_next_tokens, render_prompt


def _tool(name, description="desc", parameters=None):
    if parameters is None:
        parameters = {}
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def _write_records(directory, filename, rows):
    lines = []
    for tools, correct, query in rows:
        lines.append(
            json.dumps(
                {"tools": list(tools), "correct_tool": correct, "query": query},
                ensure_ascii=False,
            )
        )
    (directory / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_eval_file(directory, filename, verify=False)


class _RecordingEmbedder:
    def __init__(self):
        self.calls = []
        self.model_id = "stub-encoder"
        self.revision = "test"

    def embed(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            vector = [0.0, 0.0]
            if "weather" in text:
                vector[0] = 1.0
            if "calendar" in text:
                vector[1] = 1.0
            vectors.append(vector)
        return [[value / (math.hypot(*vector) or 1) for value in vector] for vector in vectors]


class _FakeReranker:
    def __init__(self, raw):
        self.raw = raw
        self.prepared = None

    def generate(self, prepared):
        self.prepared = prepared
        return {
            "raw_output": self.raw,
            "gemma_seconds": 0.2,
            "ttft_seconds": 0.1,
            "tpot_seconds": None,
            "prompt_tokens": 15,
            "output_tokens": 1,
            "peak_gpu_memory_bytes": 123,
            "kv_cache_bytes_theoretical": 45,
            "internalize_seconds": 0.0,
        }


class RetrievalRankingTest(unittest.TestCase):
    def test_document_uses_name_description_and_schema_only(self):
        tool = _tool("forecast_tool", None, None)
        tool["function"]["description"] = None
        tool["function"]["parameters"] = None
        document = tool_document(tool)
        self.assertIn("name: forecast_tool", document)
        self.assertIn("description: \n", document)
        self.assertIn("parameters: {}", document)
        self.assertNotIn("SENTINEL_GOLD", document)
        self.assertEqual(list(inspect.signature(tool_document).parameters), ["tool"])
        self.assertEqual(
            list(inspect.signature(CatalogRetriever.score).parameters),
            ["self", "tools", "query"],
        )

    def test_hash_and_scores_follow_the_catalog_not_a_label(self):
        weather = _tool("forecast_tool", "weather report")
        with_schema = _tool("forecast_tool", "other", {"note": "weather"})
        without_schema = _tool("forecast_tool", "other", {})
        self.assertNotEqual(catalog_sha256([weather]), catalog_sha256([with_schema]))
        self.assertNotEqual(catalog_sha256([with_schema]), catalog_sha256([without_schema]))
        self.assertNotEqual(tool_document(with_schema), tool_document(without_schema))

        with tempfile.TemporaryDirectory() as tmp:
            plain = CatalogRetriever("bm25", Path(tmp) / "plain")
            richer = CatalogRetriever("bm25", Path(tmp) / "richer")
            plain_score = plain.score([without_schema], "weather").scores[0]
            rich_score = richer.score([with_schema], "weather").scores[0]
        self.assertGreater(rich_score, plain_score)

        described = _tool("forecast_tool", "weather report")
        renamed = _tool("forecast_tool", "calendar schedule")
        with tempfile.TemporaryDirectory() as tmp:
            left = CatalogRetriever("bm25", Path(tmp) / "left").score([described], "weather")
            right = CatalogRetriever("bm25", Path(tmp) / "right").score([renamed], "weather")
        self.assertGreater(left.scores[0], right.scores[0])
        self.assertNotEqual(left.catalog_sha256, right.catalog_sha256)

        tied = [_tool("aa", "weather report"), _tool("bb", "weather report")]
        self.assertNotIn("SENTINEL_GOLD", tool_document(tied[0]))
        with tempfile.TemporaryDirectory() as tmp:
            scores = CatalogRetriever("bm25", Path(tmp)).score(tied, "weather").scores
        self.assertAlmostEqual(scores[0], scores[1])
        self.assertEqual(rank_indices(scores), [0, 1])

    def test_bm25_score_ties_and_cutoff(self):
        self.assertEqual(tokenize("Weather.get_Hourly"), ["weather", "get", "hourly"])
        index = BM25Index.fit(["weather"])
        expected = math.log((1 - 1 + 0.5) / (1 + 0.5) + 1.0)
        self.assertAlmostEqual(index.score("weather")[0], expected)
        self.assertEqual(index.score("weather")[0], index.score("weather weather")[0] / 2)
        blank = BM25Index.fit(["weather", "calendar"]).score("")
        self.assertEqual(blank, [0.0, 0.0])
        self.assertEqual(rank_indices(blank), [0, 1])
        self.assertEqual(top_indices([0.5, 0.2, 1.0], 2), ([2, 0], [0, 2]))
        self.assertEqual(len(top_indices([1.0, 2.0, 3.0], 8)[0]), 3)
        self.assertEqual(BM25_K1, 1.5)

    def test_recall_grows_with_k_and_covers_a_short_catalog(self):
        flags = recall_at_ks(["b", "a", "c"], "c")
        self.assertEqual(
            [flags["recall_at_1"], flags["recall_at_2"], flags["recall_at_4"], flags["recall_at_8"]],
            [False, False, True, True],
        )
        ordered = [flags[f"recall_at_{k}"] for k in (1, 2, 4, 8)]
        self.assertEqual(ordered, sorted(ordered))

    def test_mean_pool_ignores_padding(self):
        import torch

        hidden = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [float("nan"), 100.0]], [[3.0, 4.0]] * 3])
        pooled = mean_pool_embeddings(hidden, torch.tensor([[1, 1, 0], [0, 0, 0]])).tolist()
        self.assertAlmostEqual(pooled[0][0], 2 ** -0.5)
        self.assertAlmostEqual(pooled[0][1], 2 ** -0.5)
        self.assertEqual(pooled[1], [0.0, 0.0])

    def test_long_embedding_keeps_the_tail_and_returns_one_vector_per_input(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordPiece
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import BertProcessing
        from transformers import PreTrainedTokenizerFast

        class Model:
            def __call__(self, input_ids, **_inputs):
                if input_ids.shape[1] > 6:
                    raise ValueError("model position limit exceeded")
                hidden = torch.stack((input_ids == 5, input_ids == 6), dim=-1)
                return SimpleNamespace(last_hidden_state=hidden)

        vocab = {token: i for i, token in enumerate("[PAD] [UNK] [CLS] [SEP] [MASK] head tail".split())}
        tokenizer = Tokenizer(WordPiece(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.post_processor = BertProcessing(("[SEP]", vocab["[SEP]"]), ("[CLS]", vocab["[CLS]"]))
        embedder = BGEEmbedder.__new__(BGEEmbedder)
        embedder.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]")
        embedder.torch, embedder.model, embedder.device = torch, Model(), "cpu"
        embedder.max_tokens = 6
        short, long = embedder.embed(["head", "head head head head tail tail"])
        self.assertEqual(short, [1.0, 0.0])
        self.assertGreater(long[0], 0)
        self.assertGreater(long[1], 0)
        self.assertAlmostEqual(math.hypot(*long), 1.0, places=6)

    def test_embedding_prefix_cache_and_disk_reload(self):
        tools = [
            _tool("forecast_tool", "weather report"),
            _tool("calendar_tool", "calendar schedule"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            embedder = _RecordingEmbedder()
            retriever = CatalogRetriever("embedding", cache, embedder)
            first = retriever.score(tools, "weather")
            second = retriever.score(tools, "weather")
            self.assertEqual((first.cache_status, second.cache_status), ("miss", "memory"))
            self.assertIsNotNone(first.index_seconds)
            self.assertIsNone(first.cache_read_seconds)
            self.assertIsNone(second.index_seconds)
            self.assertIsNone(second.cache_read_seconds)
            self.assertEqual(first.scores, second.scores)
            self.assertGreater(first.scores[0], first.scores[1])
            self.assertEqual(embedder.calls[0][0], tool_document(tools[0]))
            self.assertNotIn(QUERY_PREFIX.strip(), embedder.calls[0][0])
            self.assertEqual(embedder.calls[1], [QUERY_PREFIX + "weather"])
            self.assertEqual(embedder.calls[2], [QUERY_PREFIX + "weather"])
            reloaded = _RecordingEmbedder()
            warm = CatalogRetriever("embedding", cache, reloaded).score(tools, "weather")
            [cache_file] = cache.glob("*.json")
            cached = json.loads(cache_file.read_text())
            self.assertNotIn("index_seconds", cached)
            reloaded.max_tokens = 256
            changed_window = CatalogRetriever("embedding", cache, reloaded).score(tools, "weather")
            self.assertEqual(changed_window.cache_status, "miss")
            cached["max_tokens"] = 256
            cache_file.write_text(json.dumps(cached))
            with self.assertRaisesRegex(RuntimeError, "different window settings"):
                CatalogRetriever("embedding", cache, _RecordingEmbedder()).score(tools, "weather")
        self.assertEqual(warm.cache_status, "disk")
        self.assertEqual(warm.scores, first.scores)
        self.assertIsNone(warm.index_seconds)
        self.assertIsNotNone(warm.cache_read_seconds)
        self.assertEqual(reloaded.calls[0], [QUERY_PREFIX + "weather"])
        self.assertGreater(warm.cache_bytes, 0)


class RetrievalPromptTest(unittest.TestCase):
    def test_subset_prompt_matches_setup1_and_keeps_catalog_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            record = _write_records(
                directory,
                "random_anonymous_4_tools.jsonl",
                [([_tool("b_tool", "BETA"), _tool("a_tool", "ALPHA")], "a_tool", "do the thing")],
            )[0]
        self.assertEqual(render_subset_prompt(record.tools, record.query), render_prompt(record))
        prompt = render_subset_prompt([record.tools[0]], record.query)
        self.assertIn("BETA", prompt)
        self.assertNotIn("ALPHA", prompt)

        calendar = _tool("calendar_tool", "CALENDAR_SENTINEL")
        forecast = _tool("forecast_tool", "WEATHER_SENTINEL")
        missed = _tool("missed_tool", "MISSED_SENTINEL")
        record = type("Record", (), {})()
        record.tools = (calendar, forecast, missed)
        record.query = "go"
        prepared = retrieval_inputs(record, [2, 0], "gemma")
        self.assertIsNone(prepared["context"])
        self.assertEqual(prepared["messages"], [{"role": "user", "content": prepared["prompt"]}])
        self.assertEqual(
            prepared["candidate_names"], ["calendar_tool", "missed_tool"]
        )
        self.assertLess(
            prepared["prompt"].index("CALENDAR_SENTINEL"),
            prepared["prompt"].index("MISSED_SENTINEL"),
        )
        self.assertNotIn("WEATHER_SENTINEL", prepared["prompt"])
        d2l = retrieval_inputs(record, [2, 0], "d2l")
        self.assertIn("WEATHER_SENTINEL", d2l["context"])
        self.assertNotIn("WEATHER_SENTINEL", d2l["prompt"])
        self.assertEqual(d2l["messages"][0], {"role": "system", "content": ""})
        self.assertNotIn("correct_tool", d2l["prompt"])

    def test_gold_token_is_not_decodable_after_a_miss(self):
        retrieved = [[2, 97]]
        gold = [3, 98]
        allowed = allowed_next_tokens(retrieved, [], 9)
        self.assertEqual(allowed, [2])
        self.assertNotIn(gold[0], allowed)
        with self.assertRaises(RuntimeError):
            finalize_prediction("missed_tool", "missed_tool", ["calendar_tool"])
        self.assertFalse(finalize_prediction(None, "missed_tool", ["calendar_tool"]))


class RetrievalResultTest(unittest.TestCase):
    def _pair(self, directory, cache):
        tools = [
            _tool("forecast_tool", "weather report"),
            _tool("calendar_tool", "calendar schedule"),
        ]
        records = _write_records(
            directory,
            "random_anonymous_4_tools.jsonl",
            [
                (tools, "forecast_tool", "weather"),
                (tools, "calendar_tool", "weather"),
            ],
        )
        retriever = CatalogRetriever("bm25", cache)
        rows = [
            evaluate_record(record, retriever, "direct", 1, None, "cpu") for record in records
        ]
        return records, rows

    def test_misses_stay_in_accuracy_and_cold_warm_costs_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            records, rows = self._pair(Path(tmp), Path(tmp) / "cache")
        self.assertEqual([row["correct"] for row in rows], [True, False])
        self.assertEqual([row["retrieval_hit"] for row in rows], [True, False])
        self.assertTrue(all(row["recall_at_8"] for row in rows))
        self.assertFalse(rows[1]["recall_at_1"])
        self.assertTrue(rows[1]["recall_at_2"])
        self.assertIsNone(rows[0]["gemma_seconds"])
        self.assertIsNone(rows[0]["peak_gpu_memory_bytes"])
        self.assertEqual(rows[0]["retrieval_device"], "cpu")
        self.assertGreater(rows[0]["peak_rss_bytes"], 0)
        self.assertFalse(rows[0]["catalog_cache_hit"])
        self.assertTrue(rows[1]["catalog_cache_hit"])
        self.assertIsNotNone(rows[0]["index_seconds"])
        self.assertIsNone(rows[1]["index_seconds"])
        self.assertEqual(rows[0]["end_to_end_cold_seconds"], rows[0]["end_to_end_seconds"])
        self.assertEqual(rows[1]["end_to_end_warm_seconds"], rows[1]["end_to_end_seconds"])
        self.assertIsNone(rows[0]["end_to_end_warm_seconds"])
        self.assertIsNone(rows[1]["end_to_end_cold_seconds"])
        stats = aggregate(rows)
        self.assertEqual(stats["examples"], 2)
        self.assertAlmostEqual(stats["accuracy"], 0.5)
        self.assertAlmostEqual(stats["accuracy_given_retrieval"], 1.0)
        self.assertAlmostEqual(stats["decision_recall"], 0.5)
        self.assertEqual(stats["index_catalogs"], 1)
        self.assertAlmostEqual(stats["index_seconds_sum_unique"], rows[0]["index_seconds"])
        self.assertEqual(stats["end_to_end_by_cache_status"]["miss"]["examples"], 1)
        self.assertEqual(stats["end_to_end_by_cache_status"]["disk"]["examples"], 0)
        self.assertEqual(stats["end_to_end_by_cache_status"]["memory"]["examples"], 1)
        self.assertLessEqual(stats["recall_at_1"], stats["recall_at_2"])
        self.assertLessEqual(stats["recall_at_2"], stats["recall_at_4"])
        self.assertLessEqual(stats["recall_at_4"], stats["recall_at_8"])
        self.assertAlmostEqual(stats["recall_at_8"], 1.0)
        self.assertEqual(len(records), 2)

    def test_rerank_keeps_a_miss_and_original_order(self):
        tools = [
            _tool("calendar_tool", "CALENDAR_SENTINEL"),
            _tool("forecast_tool", "WEATHER_SENTINEL"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            missed = _write_records(
                directory,
                "random_anonymous_4_tools.jsonl",
                [(tools, "calendar_tool", "weather")],
            )[0]
            fake = _FakeReranker("calendar_tool")
            row = evaluate_record(
                missed,
                CatalogRetriever("bm25", directory / "cache"),
                "gemma",
                1,
                fake,
                "cpu",
            )
            self.assertFalse(row["correct"])
            self.assertFalse(row["valid"])
            self.assertIsNone(row["predicted_tool"])
            self.assertNotIn("calendar_tool", fake.prepared["candidate_names"])
            self.assertNotIn("CALENDAR_SENTINEL", fake.prepared["prompt"])
            self.assertIsNone(fake.prepared["context"])
            self.assertEqual(aggregate([row])["examples"], 1)
            self.assertAlmostEqual(aggregate([row])["accuracy"], 0.0)

            both = _write_records(
                directory,
                "hard_named_8_tools.jsonl",
                [(tools, "calendar_tool", "weather")],
            )[0]
            ordered = _FakeReranker("calendar_tool")
            ranked = evaluate_record(
                both,
                CatalogRetriever("bm25", directory / "cache2"),
                "gemma",
                8,
                ordered,
                "cpu",
            )
        self.assertEqual(ranked["retrieved_k"], 2)
        self.assertEqual(ranked["retrieved_names_rank_order"], ["forecast_tool", "calendar_tool"])
        self.assertEqual(ranked["retrieved_names"], ["calendar_tool", "forecast_tool"])
        self.assertLess(
            ordered.prepared["prompt"].index("CALENDAR_SENTINEL"),
            ordered.prepared["prompt"].index("WEATHER_SENTINEL"),
        )
        self.assertTrue(ranked["correct"])
        self.assertFalse(ranked["recall_at_1"])
        self.assertTrue(ranked["recall_at_8"])
        stats = aggregate([ranked])
        self.assertLessEqual(stats["accuracy"], stats["decision_recall"])
        self.assertAlmostEqual(stats["direct_top1_accuracy"], stats["recall_at_1"])

    def test_metric_invariants_reject_bad_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, rows = self._pair(Path(tmp), Path(tmp) / "cache")
        missed = dict(rows[1])
        missed["correct"] = True
        with self.assertRaises(RuntimeError):
            aggregate([missed])
        decreased = dict(rows[0])
        decreased["recall_at_8"] = False
        with self.assertRaises(RuntimeError):
            aggregate([decreased])

    def test_limit_writes_n_per_file_and_a_short_file_blocks_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            tools = [
                _tool("forecast_tool", "weather report"),
                _tool("calendar_tool", "calendar schedule"),
            ]
            first = _write_records(
                directory,
                "random_anonymous_4_tools.jsonl",
                [(tools, "forecast_tool", f"weather {index}") for index in range(3)],
            )
            second = _write_records(
                directory,
                "hard_named_8_tools.jsonl",
                [(tools, "forecast_tool", f"weather {index}") for index in range(3)],
            )
            selected = select_records(
                {
                    "random_anonymous_4_tools.jsonl": first,
                    "hard_named_8_tools.jsonl": second,
                },
                2,
            )
            self.assertEqual([len(records) for records in selected.values()], [2, 2])
            retriever = CatalogRetriever("bm25", directory / "cache")
            rows_by_file = {
                name: [
                    evaluate_record(record, retriever, "direct", 1, None, "cpu")
                    for record in records
                ]
                for name, records in selected.items()
            }
            expected = {
                name: [record.record_id for record in records]
                for name, records in selected.items()
            }
            run_dir = directory / "run"
            summary = write_results(
                run_dir,
                rows_by_file,
                expected,
                {"seed": 5470, "gpu": None},
                {"experiment_id": "retrieval_test"},
            )
            for name in selected:
                lines = (run_dir / f"predictions_{Path(name).stem}.jsonl").read_text().splitlines()
                self.assertEqual(len(lines), 2)
                self.assertTrue((run_dir / "by_condition" / f"predictions_{Path(name).stem}.csv").is_file())
            combined = (run_dir / "predictions_combined.csv").read_text().splitlines()
            self.assertEqual(len(combined), 5)
            self.assertIn("retrieval_hit", combined[0])
            self.assertEqual(summary["overall"]["examples"], 4)
            self.assertEqual(set(summary["by_condition"]), {"random_anonymous", "hard_named"})
            self.assertIn("2", summary["by_catalog_size"])
            self.assertTrue((run_dir / "summary.json").is_file())
            self.assertTrue((run_dir / "manifest.json").is_file())

            refused = directory / "refused"
            short_expected = dict(expected)
            short_expected["random_anonymous_4_tools.jsonl"] = expected[
                "random_anonymous_4_tools.jsonl"
            ] + ["random_anonymous_4_tools:99"]
            with self.assertRaises(RuntimeError):
                write_results(refused, rows_by_file, short_expected, {"seed": 5470}, {})
            self.assertFalse((refused / "summary.json").exists())

    def test_parser_and_cpu_manifest(self):
        parser = build_parser()
        destinations = " ".join(action.dest for action in parser._actions)
        self.assertNotIn("stub", destinations)
        self.assertNotIn("fake", destinations)
        args = parser.parse_args(["--data-dir", "data", "--experiment-id", "exp"])
        self.assertEqual((args.retriever, args.selector, args.k, args.seed, args.device), ("bm25", "direct", 1, 5470, "cpu"))
        with self.assertRaises(SystemExit):
            validate_args(parser.parse_args([
                "--data-dir", "data", "--experiment-id", "exp", "--selector", "direct", "--k", "4"
            ]))
        with self.assertRaises(SystemExit):
            validate_args(parser.parse_args([
                "--data-dir", "data", "--experiment-id", "exp", "--selector", "d2l"
            ]))
        with self.assertRaises(SystemExit):
            validate_args(parser.parse_args([
                "--data-dir", "data",
                "--experiment-id", "exp",
                "--selector", "gemma",
                "--checkpoint", "checkpoint.bin",
            ]))
        with self.assertRaises(SystemExit):
            validate_args(parser.parse_args([
                "--data-dir", "data", "--experiment-id", "exp", "--device", "cuda"
            ]))
        manifest = build_manifest(
            experiment_id="retrieval_test",
            retriever="bm25",
            selector="direct",
            k=1,
            seed=5470,
            retrieval_device="cpu",
            embedding_model=None,
            embedding_revision=None,
            base_model=None,
            checkpoint=None,
            attn_implementation=None,
            selection_mode="top1",
            args={},
            command="python -m tool_selection.eval_retrieval",
            data_sha256={},
            gpu=None,
            gpu_total_memory_bytes=None,
            example_prompt=None,
            example_internalized_catalog=None,
            example_tool_document="name: aa",
            started_at_utc="2026-01-01T00:00:00+00:00",
        )
        self.assertIsNone(manifest["gpu"])
        self.assertEqual(manifest["seed"], 5470)
        self.assertEqual(manifest["bm25_k1"], 1.5)
        self.assertEqual(manifest["retrieval_device"], "cpu")
        self.assertIn("cpu_model", manifest)
        self.assertEqual(manifest["schema_version"], 2)

    def test_bm25_direct_keeps_torch_out_of_a_fresh_process(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, "-c", """
import sys
from tool_selection.eval_retrieval import evaluate_record
from tool_selection.jamal_data import EvalRecord
from tool_selection.retrievers import CatalogRetriever
tools = ({"function": {"name": "hello", "description": "say hello"}},)
record = EvalRecord("hard_named_4_tools.jsonl", 0, "hello", tools, "hello")
assert evaluate_record(record, CatalogRetriever("bm25", sys.argv[1]), "direct", 1, None, "cpu")["correct"]
assert "torch" not in sys.modules
""", tmp],
                cwd=Path(__file__).resolve().parents[2],
                check=True,
            )

    def test_missing_file_stops_before_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            data.mkdir()
            out = Path(tmp) / "out"
            with self.assertRaises(FileNotFoundError):
                main([
                    "--retriever", "bm25",
                    "--selector", "direct",
                    "--k", "1",
                    "--data-dir", str(data),
                    "--files", "random_anonymous_4_tools.jsonl",
                    "--experiment-id", "missing",
                    "--output-root", str(out),
                    "--cache-dir", str(Path(tmp) / "cache"),
                ])
            self.assertEqual(list(out.rglob("summary.json")), [])
