import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tool_selection import benchmark_vllm


class BenchmarkOutputTest(unittest.TestCase):
    def test_refuses_existing_results_before_loading_vllm(self):
        for name in ("vllm_serving.csv", "vllm_meta.json"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                existing = folder / name
                existing.write_text("original result")
                argv = ["benchmark_vllm", "--data-dir", temp, "--out", str(folder / "vllm_serving.csv")]
                stderr = io.StringIO()
                with patch.object(sys, "argv", argv), contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as error:
                        benchmark_vllm.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn(f"refusing to overwrite existing benchmark output: {existing}", stderr.getvalue())
                self.assertEqual(list(folder.iterdir()), [existing])
                self.assertEqual(existing.read_text(), "original result")

    def test_does_not_reuse_adapter_for_different_rank(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            config = folder / "adapter_config.json"
            config.write_text('{"r": 8}')
            with self.assertRaises(FileExistsError):
                benchmark_vllm.build_latency_lora("test-model", 16, folder)
            self.assertEqual(config.read_text(), '{"r": 8}')


class CombinedJobTest(unittest.TestCase):
    def test_failed_serving_stage_prevents_retention(self):
        script = Path(__file__).resolve().parents[1] / "scripts/eval_inference_all.sh"
        with tempfile.TemporaryDirectory() as temp:
            activate = Path(temp) / "tool-lora/.venv/bin/activate"
            activate.parent.mkdir(parents=True)
            activate.write_text('python() { printf "called: %s\\n" "$*"; return 17; }\n')
            result = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "PSCRATCH": temp},
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 17)
        self.assertIn("called: -u -m tool_selection.eval_serving", result.stdout)
        self.assertNotIn("tool_selection.eval_retention", result.stdout)
        self.assertNotIn("JOB DONE", result.stdout)
