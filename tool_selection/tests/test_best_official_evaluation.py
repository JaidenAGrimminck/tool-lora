import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tool_selection import best_official_evaluation as work


class BestOfficialChecks(unittest.TestCase):
    def test_full_frozen_files_no_limit_and_fixed_protocol(self):
        arguments = work.evaluation_arguments({'data_directory': '/frozen'}, '/selected7000.bin', '/outputs')
        self.assertNotIn('--limit', arguments)
        self.assertIn('--no-flash-attn', arguments)
        start = arguments.index('--files') + 1
        self.assertEqual(tuple(arguments[start:start + 8]), work.EVAL_FILES)
        self.assertEqual(arguments[arguments.index('--seed') + 1], '5470')
        self.assertEqual(arguments[arguments.index('--checkpoint') + 1], '/selected7000.bin')

    def test_original_plus_evaluation_stays_below_nine_gpu_hours(self):
        for tres in ('cpu=32,gres/gpu=1,mem=57472M', 'cpu=32,gres/gpu:a100=1'):
            used, cap = work.remaining_allocation('62710694|FAILED|26261|0:7|' + tres + '\n')
            self.assertEqual((used, cap), (26261, 5400))
            self.assertLessEqual(used + cap, 32400)
        with self.assertRaises(ValueError):
            work.remaining_allocation('62710694|FAILED|32000|0:7|gres/gpu=1\n')
        with self.assertRaises(ValueError):
            work.remaining_allocation('62710694|RUNNING|26261|0:0|gres/gpu=1\n')

    def test_duplicate_submission_guard_precedes_model_or_test_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'submission.json').write_text('{}')
            with patch.object(work, 'PLAN', path), patch.object(work, 'sha256') as digest:
                with self.assertRaisesRegex(ValueError, 'already attempted'):
                    work.prepare()
                digest.assert_not_called()

    def test_changed_checkpoint_or_frozen_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            weights = base / 'weights.bin'
            weights.write_bytes(b'fixed')
            data = base / 'official.jsonl'
            data.write_bytes(b'unchanged frozen inputs')
            plan = {'checkpoint': str(weights), 'checkpoint_sha256': work.sha256(weights),
                    'data_directory': str(base), 'data_sha256': {data.name: work.sha256(data)}}
            work.verify_inputs(plan)
            weights.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
                work.verify_inputs(plan)
            weights.write_bytes(b'fixed')
            data.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'input changed'):
                work.verify_inputs(plan)

    def test_cpu_preflight_freezes_selected_model_and_complete_official_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'new-worktree'
            root.mkdir()
            recovery = base / 'verified-recovery'
            weights = recovery / 'checkpoints/selected/checkpoint-3500/pytorch_model.bin'
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b'fixed validation-selected hypernetwork')
            work.write(recovery / 'recovery_manifest.json', {'job_id': '62710694', 'training_complete': True,
                       'selected_total_tool_updates': 7000,
                       'files': {str(weights.relative_to(recovery)): {'sha256': work.sha256(weights)}}})
            data = base / 'tool-lora-data/eval'
            data.mkdir(parents=True)
            checksums = {}
            record = {'query': 'Synthetic fixture only', 'correct_tool': 'fixture_tool',
                      'tools': [{'type': 'function', 'function': {'name': 'fixture_tool'}}]}
            for name in work.EVAL_FILES:
                path = data / name
                path.write_text((json.dumps(record) + '\n') * 200)
                checksums[name] = work.sha256(path)
            accounting = '62710694|FAILED|26261|0:7|cpu=32,gres/gpu=1\n'
            with patch.multiple(work, ROOT=root, PLAN=root / 'tmp/best_official_evaluation', RECOVERY=recovery), \
                 patch.object(work, 'load_checksums', return_value=checksums), \
                 patch('tool_selection.jamal_data.load_checksums', return_value=checksums), \
                 patch.object(work.subprocess, 'check_output', side_effect=[accounting, 'fixed']), \
                 patch.dict(os.environ, {'PSCRATCH': str(base)}):
                plan = work.prepare()
            self.assertTrue(plan['official_evaluation_authorized'])
            self.assertFalse(plan['training'])
            self.assertEqual(plan['records'], 1600)
            self.assertEqual(plan['models'], 1)
            self.assertEqual(plan['selected_total_tool_updates'], 7000)
            self.assertEqual(plan['checkpoint_sha256'], work.sha256(weights))
            self.assertEqual(plan['combined_maximum_gpu_seconds'], 31661)
            self.assertEqual(len(plan['data_sha256']), 8)

    def fixture(self, root):
        run = root / 'evaluations/filtered7000/fixture'
        run.mkdir(parents=True)
        hashes = {name: 'frozen-checksum' for name in work.EVAL_FILES}
        manifest = {'prompt_version': 'adapter_query_only_v1', 'data_sha256': hashes,
                    'args': {'limit': None, 'files': list(work.EVAL_FILES), 'seed': 5470, 'no_flash_attn': True}}
        work.write(run / 'manifest.json', manifest)
        references = {}
        summary = {'per_file': {}}
        for file_index, name in enumerate(work.EVAL_FILES):
            correct = 100 + file_index
            rows = []
            refs = []
            for index in range(200):
                identity = Path(name).stem + ':' + str(index)
                query = 'Synthetic fixture ' + str(index)
                refs.append(SimpleNamespace(record_id=identity, query=query, correct_tool='right'))
                rows.append({'id': identity, 'file': name, 'index': index, 'query': query,
                             'correct_tool': 'right', 'predicted_tool': 'right' if index < correct else 'wrong',
                             'correct': index < correct})
            references[name] = refs
            (run / ('predictions_' + name)).write_text(''.join(json.dumps(row) + '\n' for row in rows))
            summary['per_file'][name] = {'examples': 200, 'correct': correct, 'accuracy': correct / 200}
        work.write(run / 'summary.json', summary)
        plan = {'scope': 'Synthetic fixture full measurement', 'prompt_version': 'adapter_query_only_v1',
                'data_sha256': hashes, 'data_directory': 'fixture', 'checkpoint_sha256': 'verified-checkpoint',
                'original_gpu_seconds': 26261, 'combined_maximum_gpu_seconds': 31661}
        return plan, references, run

    def test_full_report_recomputes_all1600_predictions_and_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, refs, run = self.fixture(root)
            with patch.object(work, 'load_eval_file', side_effect=lambda data, name: refs[name]), \
                 patch.dict(os.environ, {'BEST_EVAL_STARTED_AT': str(time.time())}):
                report = work.final_report(root, plan)
            self.assertEqual(report['records'], 1600)
            self.assertEqual([row['examples'] for row in report['categories']], [800, 800, 1600])
            self.assertEqual([row['correct'] for row in report['categories']], [406, 422, 828])
            self.assertEqual(report['categories'][-1]['accuracy_percent'], 51.75)
            self.assertTrue(report['official_evaluation'])
            self.assertFalse(report['training'])
            self.assertEqual(sum(work.progress(root).values()), 1600)

    def test_partial_predictions_cannot_be_reported_as_full_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, refs, run = self.fixture(root)
            (run / ('predictions_' + work.EVAL_FILES[0])).write_text('')
            with patch.object(work, 'load_eval_file', side_effect=lambda data, name: refs[name]), \
                 patch.dict(os.environ, {'BEST_EVAL_STARTED_AT': str(time.time())}):
                with self.assertRaisesRegex(ValueError, 'Incomplete'):
                    work.final_report(root, plan)

    def test_wrong_accuracy_flag_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan, refs, run = self.fixture(root)
            path = run / ('predictions_' + work.EVAL_FILES[0])
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]['correct'] = False
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with patch.object(work, 'load_eval_file', side_effect=lambda data, name: refs[name]), \
                 patch.dict(os.environ, {'BEST_EVAL_STARTED_AT': str(time.time())}):
                with self.assertRaisesRegex(ValueError, 'accuracy flag'):
                    work.final_report(root, plan)

    def test_native_worker_failure_preserves_diagnostics_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'worktree'
            plan_dir = root / 'tmp/best_official_evaluation'
            plan_dir.mkdir(parents=True)
            weights = base / 'shared/pytorch_model.bin'
            weights.parent.mkdir()
            weights.write_bytes(b'verified fixed weights')
            work.write(plan_dir / 'plan.json', {'checkpoint': str(weights),
                       'checkpoint_sha256': work.sha256(weights), 'maximum_gpu_seconds': 5400})
            saved = []
            def preserve(output):
                saved.append(work.read(output / 'status.json'))
                shared = base / 'recovered'
                shared.mkdir()
                work.write(shared / 'backup_manifest.json', {'files': {'status.json': {}}})
                return shared
            with patch.multiple(work, ROOT=root, PLAN=plan_dir), patch.object(work, 'verify_source'), \
                 patch.object(work, 'verify_inputs'), patch.object(work, 'preserve', side_effect=preserve), \
                 patch.object(work.subprocess, 'Popen', return_value=SimpleNamespace(wait=lambda **kwargs: -7)), \
                 patch.dict(os.environ, {'SLURM_JOB_ID': 'test', 'BEST_EVAL_STARTED_AT': str(time.time())}):
                with self.assertRaisesRegex(RuntimeError, 'exited -7'):
                    work.run()
            self.assertEqual(saved[0]['phase'], 'failed')
            self.assertTrue((base / 'recovered/status.json').is_file())
            self.assertEqual(weights.read_bytes(), b'verified fixed weights')

    def test_submission_applies_actual_remaining_budget_to_slurm(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            plan = {'maximum_gpu_seconds': 5400, 'combined_maximum_gpu_seconds': 31661, 'git_commit': 'fixed'}
            with patch.object(work, 'PLAN', path), patch.object(work, 'prepare', return_value=plan), \
                 patch.object(work, 'verify_source'), patch.object(work.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='', stderr='')), \
                 patch.object(work.subprocess, 'check_output', return_value='12345\n') as submit:
                work.submit()
            self.assertIn('--time=90', submit.call_args.args[0])
            self.assertIn('--gpus=1', submit.call_args.args[0])
            self.assertIn('--no-requeue', submit.call_args.args[0])
            self.assertEqual(work.read(path / 'submission.json')['maximum_gpu_seconds'], 5400)


if __name__ == '__main__':
    unittest.main()
