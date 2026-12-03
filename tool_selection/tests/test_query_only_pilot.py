import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import tool_selection.query_only_pilot as pilot

from tool_selection.query_only_pilot import (
    INSTRUCTION, MANIFEST, MAX_STEPS, ROOT, VERSION,
    budget_stop, config_text, convert_parquet, select_checkpoint, strip_names, retry_budget,
)
from ctx_to_lora.data.preprocessing_limits import workers, batch_size, writer_batch_size


def example():
    context = '\n'.join(json.dumps({'type': 'function', 'function': {'name': n, 'description': d}})
                        for n, d in [('tool_a', 'weather'), ('tool_b', 'calculator')])
    return {'context': context,
            'prompts': ['Available tools: tool_a, tool_b\n\n' + INSTRUCTION + '\n\nUser request: forecast?'],
            'responses': ['tool_a'], 'source': 'nemotron', 'anonymous': True, 'num_tools': 2}


class PromptTest(unittest.TestCase):
    def test_removes_only_exact_prefix(self):
        row = example()
        self.assertEqual(strip_names(row['prompts'][0], row['context'], row['responses'][0]),
                         INSTRUCTION + '\n\nUser request: forecast?')

    def test_rejects_unexpected_prompt_and_label(self):
        row = example()
        with self.assertRaises(ValueError):
            strip_names('question', row['context'], 'tool_a')
        with self.assertRaises(ValueError):
            strip_names(row['prompts'][0], row['context'], 'absent')

    def test_rejects_catalog_order_difference(self):
        row = example()
        with self.assertRaises(ValueError):
            strip_names(row['prompts'][0].replace('tool_a, tool_b', 'tool_b, tool_a'), row['context'], 'tool_a')


class PreparationTest(unittest.TestCase):
    def test_parquet_preserves_every_other_column_and_source(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / 'source.parquet', Path(directory) / 'new.parquet'
            row = example()
            original = pa.Table.from_pylist([row, dict(row, source='toucan')])
            pq.write_table(original, source)
            before = source.read_bytes()
            self.assertEqual(convert_parquet(source, destination), 2)
            result = pq.read_table(destination)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(result.schema, original.schema)
            for name in original.column_names:
                if name != 'prompts':
                    self.assertTrue(result.column(name).equals(original.column(name)), name)
            self.assertTrue(all(p[0].startswith(INSTRUCTION) for p in result.column('prompts').to_pylist()))

    def test_config_changes_only_data_and_budget_fields(self):
        import yaml
        original_text = (ROOT / 'configs/tool_sel/d2l_tool_sel_ce.yaml').read_text()
        before, after = yaml.safe_load(original_text), yaml.safe_load(config_text(original_text))
        self.assertEqual(after['train_ds_names'], [VERSION + '/train.parquet'])
        self.assertEqual(after['max_steps'], MAX_STEPS)
        self.assertEqual(after['save_steps'], 500)
        for key, value in before.items():
            if key not in {'train_ds_names', 'max_steps', 'save_steps'}:
                self.assertEqual(after[key], value, key)

    def test_preparation_is_separate_idempotent_and_detects_changes(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        template = (ROOT / 'configs/tool_sel/d2l_tool_sel_ce.yaml').read_text()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            for split in ('train', 'val'):
                pq.write_table(pa.Table.from_pylist([example()]), source / (split + '.parquet'))
            config = root / 'configs/tool_sel/d2l_tool_sel_ce.yaml'
            config.parent.mkdir(parents=True)
            config.write_text(template)
            manifest = root / 'tmp/query_only_pilot/manifest.json'
            with patch.object(pilot, 'ROOT', root), patch.object(pilot, 'MANIFEST', manifest), patch.object(pilot.subprocess, 'check_output', return_value='test-commit\n'):
                pilot.prepare(source)
                self.assertEqual(json.loads(manifest.read_text())['splits']['train']['rows'], 1)
                self.assertTrue(pq.read_table(source / 'train.parquet').column('prompts').to_pylist()[0][0].startswith('Available tools:'))
                pilot.prepare(source)
                (root / 'data/raw_datasets' / VERSION / 'train.parquet').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    pilot.prepare(source)


class BudgetTest(unittest.TestCase):
    def test_retry_checks_request_and_preserves_original_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'tmp/query_only_pilot/manifest.json'
            lock = manifest.parent / 'gpu_job.lock'
            lock.mkdir(parents=True)
            (lock / 'job_id').write_text('62527960\n')
            status = root / 'pilot_outputs/job-62527960/status.json'
            status.parent.mkdir(parents=True)
            status.write_text(json.dumps({'phase': 'failed_training'}))
            accounting = '62527960|OUT_OF_MEMORY|426|cpu=32,gres/gpu=1,mem=57472M|\n'
            with patch.object(pilot, 'ROOT', root), patch.object(pilot, 'MANIFEST', manifest), \
                 patch.object(pilot.subprocess, 'check_output', side_effect=[accounting, '999999\n']) as output, \
                 patch.object(pilot.subprocess, 'run') as policy_check:
                pilot.retry('62527960')
                policy_check.assert_called_once()
                self.assertEqual(policy_check.call_args.args[0][:2], ['sbatch', '--test-only'])
                submission = output.call_args.args[0]
                self.assertIn('--time=08:52:54', submission)
                self.assertIn('--export=ALL,PILOT_PRIOR_GPU_SECONDS=426', submission)
                self.assertEqual((manifest.parent / 'last_job_id').read_text(), '999999\n')
                self.assertTrue((manifest.parent / 'gpu_job_62527960.lock').is_dir())
                self.assertEqual(json.loads(status.read_text())['phase'], 'failed_training')
                with self.assertRaises(ValueError):
                    pilot.retry('62527960')

    def test_monitor_accounting_includes_the_previous_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            env = {'SLURM_JOB_ID': '999', 'PILOT_JOB_STARTED_AT': '900', 'PILOT_PRIOR_GPU_SECONDS': '426'}
            with patch.object(pilot, 'ROOT', Path(directory)), patch.dict(pilot.os.environ, env), patch.object(pilot.time, 'time', return_value=1000):
                result = pilot.update_state(phase='training')
                self.assertAlmostEqual(result['gpu_hours_this_job'], 100 / 3600)
                self.assertAlmostEqual(result['gpu_hours_elapsed'], 526 / 3600)

    def test_retry_deducts_failed_allocation_from_nine_hours(self):
        accounting = '62527960|OUT_OF_MEMORY|426|cpu=32,gres/gpu:a100=1,gres/gpu=1,mem=57472M,node=1|\n'
        self.assertEqual(retry_budget(accounting, '62527960'), (426, '08:52:54'))

    def test_retry_rejects_running_or_multiple_gpu_jobs(self):
        for accounting in ['62527960|RUNNING|426|gres/gpu=1|',
                           '62527960|OUT_OF_MEMORY|426|gres/gpu=2|']:
            with self.assertRaises(ValueError):
                retry_budget(accounting, '62527960')

    def test_retry_consumption_moves_training_deadline_earlier(self):
        self.assertFalse(budget_stop(3451, 26574, 6.5))
        self.assertTrue(budget_stop(3451, 26574 + 426, 6.5))

    def test_stops_at_checkpoint_before_next_window_exceeds_training_budget(self):
        self.assertFalse(budget_stop(500, 3600, 6.5))
        self.assertTrue(budget_stop(3500, 25000, 6.5))
        self.assertFalse(budget_stop(3450, 25000, 6.5))

    def test_hard_training_deadline_reserves_evaluation_time(self):
        self.assertTrue(budget_stop(3451, 27000, 6.5))

    def test_selects_complete_matching_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, trained = root / 'original', root / 'trained'
            for step in (500, 1000):
                for base in (original, trained):
                    folder = base / ('checkpoint-' + str(step))
                    folder.mkdir(parents=True)
                    (folder / 'pytorch_model.bin').write_bytes(b'model')
                    (folder / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
            # An incomplete larger checkpoint cannot displace a complete one.
            (trained / 'checkpoint-1500').mkdir()
            self.assertEqual(select_checkpoint(trained, original)[0], 1000)


class PreprocessingMemoryTest(unittest.TestCase):
    def test_defaults_preserve_upstream_settings(self):
        with patch.dict(pilot.os.environ, {}, clear=True):
            self.assertEqual(workers(16), 16)
            self.assertEqual(workers(30), 30)
            self.assertEqual(batch_size(100000), 100000)
            self.assertEqual(writer_batch_size(), 1000)

    def test_pilot_caps_worker_and_batch_memory(self):
        env = {'D2L_PREPROCESS_WORKERS': '1', 'D2L_PREPROCESS_BATCH_SIZE': '256',
               'D2L_PREPROCESS_WRITER_BATCH_SIZE': '128'}
        with patch.dict(pilot.os.environ, env):
            self.assertEqual(workers(16), 1)
            self.assertEqual(workers(30), 1)
            self.assertEqual(batch_size(12500), 256)
            self.assertEqual(batch_size(125000), 256)
            self.assertEqual(batch_size(64), 64)
            self.assertEqual(writer_batch_size(), 128)


if __name__ == '__main__':
    unittest.main()
