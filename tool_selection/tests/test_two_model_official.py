import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tool_selection import two_model_official as work


class TwoModelOfficialChecks(unittest.TestCase):
    def test_two_fixed_models_and_new_three_hour_budget(self):
        self.assertEqual(list(work.MODELS), ['continued7000', 'direct3000'])
        self.assertEqual(work.MODELS['continued7000']['total_tool_training_steps'], 7000)
        self.assertEqual(work.MODELS['direct3000']['total_tool_training_steps'], 3000)
        self.assertIn('not claimed', work.MODELS['direct3000']['selection_basis'])
        self.assertEqual(work.MAX_SECONDS, 10800)
        script = (work.ROOT / 'tool_selection/scripts/perlmutter_two_model_official.slurm').read_text()
        self.assertIn('#SBATCH --time=03:00:00', script)
        self.assertIn('#SBATCH --gpus-per-task=1', script)
        self.assertIn('#SBATCH --no-requeue', script)

    def test_same_full_protocol_without_limit_for_both_models(self):
        plan = {'data_directory': '/frozen-official'}
        for tag in work.MODELS:
            arguments = work.evaluation_arguments(tag, plan, '/fixed.bin', '/results')
            self.assertNotIn('--limit', arguments)
            self.assertIn('--no-flash-attn', arguments)
            start = arguments.index('--files') + 1
            self.assertEqual(tuple(arguments[start:start + 8]), work.EVAL_FILES)
            self.assertEqual(arguments[arguments.index('--seed') + 1], '5470')

    def test_duplicate_guard_precedes_runtime_model_or_data_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory)
            (plan / 'submission.json').write_text('{}')
            with patch.object(work, 'PLAN', plan), patch.object(work, 'read') as read:
                with self.assertRaisesRegex(ValueError, 'already attempted'):
                    work.prepare()
                read.assert_not_called()

    def test_cpu_preflight_accepts_fresh_allocation_without_old_sacct_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'new'
            root.mkdir()
            work.write(root / 'tmp/eval_runtime/health.json', {'healthy': True,
                       'selected_python': sys.executable, 'package_probe': {'returncode': 0}})
            models = {}
            for tag, steps, field, relative in [('continued7000', 7000, 'selected_total_tool_updates', 'checkpoints/selected/checkpoint-3500/pytorch_model.bin'),
                                               ('direct3000', 3000, 'training_steps', 'checkpoints/checkpoint-3000/pytorch_model.bin')]:
                backup = base / tag
                weights = backup / relative
                weights.parent.mkdir(parents=True)
                weights.write_bytes(tag.encode())
                work.write(backup / 'recovery_manifest.json', {'training_complete': True, field: steps,
                           'files': {relative: {'sha256': work.sha256(weights)}}})
                models[tag] = {'backup': str(backup), 'relative_weights': relative,
                               'total_tool_training_steps': steps, 'selection_basis': 'frozen fixture'}
            data = base / 'tool-lora-data/eval'
            data.mkdir(parents=True)
            row = {'query': 'Synthetic fixture', 'correct_tool': 'right',
                   'tools': [{'type': 'function', 'function': {'name': 'right'}}]}
            checksums = {}
            for name in work.EVAL_FILES:
                path = data / name
                path.write_text((json.dumps(row) + '\n') * 200)
                checksums[name] = work.sha256(path)
            with patch.multiple(work, ROOT=root, PLAN=root / 'tmp/two_model_official', MODELS=models), \
                 patch.object(work, 'load_checksums', return_value=checksums), \
                 patch('tool_selection.jamal_data.load_checksums', return_value=checksums), \
                 patch.object(work.subprocess, 'check_output', return_value='fixed') as command, \
                 patch.dict(os.environ, {'PSCRATCH': str(base)}):
                plan = work.prepare()
            self.assertEqual(plan['maximum_gpu_seconds'], 10800)
            self.assertEqual(plan['records_per_model'], 1600)
            self.assertFalse(plan['training'])
            self.assertTrue(all(call.args[0][0] == 'git' for call in command.call_args_list))

    def fixture(self, root, plan):
        references = {}
        for tag, correct in [('continued7000', 100), ('direct3000', 110)]:
            run = root / 'evaluations' / tag / 'fixture'
            run.mkdir(parents=True)
            manifest = {'prompt_version': 'adapter_query_only_v1', 'base_model': 'same-toy-model',
                        'git_commit': 'frozen-fixture', 'data_sha256': plan['data_sha256'],
                        'args': {'seed': 5470, 'files': list(work.EVAL_FILES), 'limit': None, 'no_flash_attn': True}}
            work.write(run / 'manifest.json', manifest)
            summary = {'per_file': {}}
            for name in work.EVAL_FILES:
                rows, refs = [], []
                for index in range(200):
                    identity = Path(name).stem + ':' + str(index)
                    query = 'Synthetic fixture ' + str(index)
                    refs.append(SimpleNamespace(record_id=identity, query=query, correct_tool='right'))
                    rows.append({'id': identity, 'file': name, 'index': index, 'query': query, 'correct_tool': 'right',
                                 'predicted_tool': 'right' if index < correct else 'wrong', 'correct': index < correct})
                references[name] = refs
                (run / ('predictions_' + name)).write_text(''.join(json.dumps(row) + '\n' for row in rows))
                summary['per_file'][name] = {'examples': 200, 'correct': correct, 'accuracy': correct / 200}
            work.write(run / 'summary.json', summary)
        return references

    def plan(self):
        return {'scope': 'frozen official measurement fixture', 'prompt_version': 'adapter_query_only_v1',
                'data_sha256': {name: 'fixed-sha' for name in work.EVAL_FILES}, 'data_directory': '/fixture',
                'models': {name: dict(record, sha256='model-sha') for name, record in work.MODELS.items()}}

    def test_full_accuracy_and_pairing_match_both_complete1600_case_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.plan()
            refs = self.fixture(root, plan)
            with patch.object(work, 'load_eval_file', side_effect=lambda data, name: refs[name]):
                first = work.score_model(root, 'continued7000', plan)
                second = work.score_model(root, 'direct3000', plan)
            self.assertEqual(first['categories'][-1]['correct'], 800)
            self.assertEqual(second['categories'][-1]['correct'], 880)
            self.assertEqual(first['categories'][-1]['accuracy_percent'], 50)
            self.assertEqual(second['categories'][-1]['accuracy_percent'], 55)
            comparison = work.compare(root)
            self.assertEqual(comparison['first_correct'], 800)
            self.assertEqual(comparison['second_correct'], 880)
            self.assertEqual(comparison['change_percentage_points'], 5)
            self.assertEqual(work.progress(root, 'continued7000'), 1600)

    def test_partial_model_output_is_not_reported_as_full_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = self.plan()
            refs = self.fixture(root, plan)
            file = root / 'evaluations/direct3000/fixture' / ('predictions_' + work.EVAL_FILES[0])
            file.write_text('')
            with patch.object(work, 'load_eval_file', side_effect=lambda data, name: refs[name]):
                with self.assertRaises(ValueError):
                    work.score_model(root, 'direct3000', plan)

    def test_native_failure_of_first_model_does_not_skip_second_or_lose_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'worktree'
            plan_dir = root / 'tmp/two_model_official'
            plan_dir.mkdir(parents=True)
            plan = self.plan()
            for tag in work.MODELS:
                path = base / (tag + '.bin')
                path.write_bytes(tag.encode())
                plan['models'][tag].update(checkpoint=str(path), sha256=work.sha256(path))
            work.write(plan_dir / 'plan.json', plan)
            calls = []
            def start(command, **kwargs):
                tag = command[-1]
                calls.append(tag)
                return SimpleNamespace(wait=lambda **kw: -7 if tag == 'continued7000' else 0)
            def preserve(output):
                shared = base / 'shared'
                shared.mkdir()
                work.write(shared / 'backup_manifest.json', {'files': {'status.json': {}}})
                return shared
            with patch.multiple(work, ROOT=root, PLAN=plan_dir), patch.object(work, 'verify_source'), \
                 patch.object(work, 'verify_inputs'), patch.object(work.subprocess, 'Popen', side_effect=start), \
                 patch.object(work, 'score_model', return_value={'complete': True, 'records': 1600}), \
                 patch.object(work, 'preserve', side_effect=preserve), \
                 patch.dict(os.environ, {'SLURM_JOB_ID': 'test', 'TWO_OFFICIAL_STARTED_AT': str(time.time())}):
                with self.assertRaisesRegex(RuntimeError, 'One or more'):
                    work.run()
            self.assertEqual(calls, ['continued7000', 'direct3000'])
            report = work.read(root / 'official_outputs/job-test/report.json')
            self.assertFalse(report['complete'])
            self.assertIn('continued7000', report['errors'])
            self.assertTrue(report['models']['direct3000']['complete'])
            self.assertTrue((base / 'shared/status.json').is_file())


if __name__ == '__main__':
    unittest.main()
