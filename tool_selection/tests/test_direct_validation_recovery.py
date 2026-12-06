import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tool_selection import direct_validation_recovery as work


class DirectValidationRecoveryTests(unittest.TestCase):
    def fixtures(self):
        snapshot = [{'source': 'fixture', 'uid': str(index), 'responses': ['right']} for index in range(512)]
        predictions = [dict(row, correct=index < 112, correct_tool='right',
                           predicted_tool='right' if index < 112 else 'wrong') for index, row in enumerate(snapshot)]
        baseline = {'examples': 512, 'predictions': predictions, 'correct': 112, 'accuracy': 112 / 512}
        return snapshot, baseline

    def test_accounting_keeps_original_plus_validation_under_nine_hours(self):
        self.assertEqual(work.allocation('62725451|FAILED|20972|0:7|cpu=32,gres/gpu=1\n'), (20972, 9000))
        self.assertLessEqual(20972 + 9000, 32400)
        with self.assertRaises(ValueError):
            work.allocation('62725451|FAILED|32000|0:7|gres/gpu=1\n')
        with self.assertRaises(ValueError):
            work.allocation('62725451|FAILED|20972|0:7|gres/gpu=2\n')

    def test_pretrained_baseline_and_snapshot_must_match(self):
        snapshot, baseline = self.fixtures()
        work.validate_baseline(snapshot, baseline)
        with self.assertRaises(ValueError):
            work.validate_baseline(snapshot[::-1], baseline)
        with self.assertRaises(ValueError):
            work.validate_baseline(snapshot, dict(baseline, correct=113))

    def test_duplicate_guard_prevents_second_submission_before_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'submission.json').write_text('{}')
            with patch.object(work, 'PLAN', path), patch.object(work, 'read') as read:
                with self.assertRaisesRegex(ValueError, 'already attempted'):
                    work.prepare()
                read.assert_not_called()

    def test_cpu_plan_verifies_six_models_frozen_validation_and_remaining_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'new'
            root.mkdir()
            recovery = base / 'verified-recovery'
            results = recovery / 'results'
            (results / 'selection').mkdir(parents=True)
            snapshot, baseline = self.fixtures()
            source = base / 'tool-lora-filtered-from-pretrained/tmp/filtered_pretrained/selection.json'
            work.write(source, snapshot)
            work.write(results / 'plan.json', {'snapshots': {str(source): {'sha256': work.digest(source)}}})
            work.write(results / 'selection/pretrained.json', baseline)
            files = {'results/selection/pretrained.json': {'sha256': work.digest(results / 'selection/pretrained.json')}}
            for step in work.CANDIDATES:
                folder = recovery / 'checkpoints' / ('checkpoint-' + str(step))
                folder.mkdir(parents=True)
                weights = folder / 'pytorch_model.bin'
                weights.write_bytes(('model' + str(step)).encode())
                files[str(weights.relative_to(recovery))] = {'sha256': work.digest(weights)}
                work.write(folder / 'trainer_state.json', {'global_step': step})
            work.write(recovery / 'recovery_manifest.json', {'job_id': '62725451', 'training_complete': True,
                       'training_steps': 3000, 'files': files})
            accounting = '62725451|FAILED|20972|0:7|gres/gpu=1\n'
            with patch.multiple(work, ROOT=root, PLAN=root / 'tmp/direct_validation_recovery', RECOVERY=recovery), \
                 patch.object(work.subprocess, 'check_output', side_effect=[accounting, 'fixed']):
                plan = work.prepare()
            self.assertFalse(plan['training'])
            self.assertFalse(plan['official_inputs_accessed'])
            self.assertEqual(plan['combined_maximum_gpu_seconds'], 29972)
            self.assertEqual(set(plan['models']), {'500', '1000', '1500', '2000', '2500', '3000'})
            self.assertEqual(plan['snapshot_sha256'], work.digest(source))

    def test_partial_candidate_results_do_not_claim_a_selected_best_model(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            snapshot, baseline = self.fixtures()
            work.write(path / 'pretrained.json', baseline)
            plan = {'scope': 'fixed validation only', 'models': {'500': {'checkpoint': '/selected500.bin'}},
                    'original_gpu_seconds': 20972, 'combined_maximum_gpu_seconds': 29972}
            with patch.object(work, 'PLAN', path), patch.dict(os.environ, {'DIRECT_VALIDATION_STARTED_AT': str(time.time())}):
                partial = work.summarize(path, plan, {0: .21875, 500: .4}, False)
                complete = work.summarize(path, plan, {0: .21875, 500: .4}, True)
            self.assertIsNone(partial['selected_step'])
            self.assertEqual(complete['selected_step'], 500)
            self.assertFalse(complete['official_inputs_accessed'])

    def workflow(self, fatal):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'worktree'
            plan_dir = root / 'tmp/direct_validation_recovery'
            plan_dir.mkdir(parents=True)
            snapshot, baseline = self.fixtures()
            work.write(plan_dir / 'selection.json', snapshot)
            work.write(plan_dir / 'pretrained.json', baseline)
            weights = base / 'fixed-model.bin'
            weights.write_bytes(b'verified checkpoint')
            plan = {'scope': 'fixed development only', 'snapshot_sha256': work.digest(plan_dir / 'selection.json'),
                    'baseline_sha256': work.digest(plan_dir / 'pretrained.json'), 'maximum_gpu_seconds': 9000,
                    'original_gpu_seconds': 20972, 'combined_maximum_gpu_seconds': 29972,
                    'models': {str(step): {'checkpoint': str(weights), 'sha256': work.digest(weights)} for step in work.CANDIDATES}}
            work.write(plan_dir / 'plan.json', plan)
            output = root / 'validation_outputs/job-test'
            counts = {3000: 200, 500: 240, 1000: 230, 1500: 220, 2000: 210, 2500: 200}
            def start(command, **kwargs):
                step = int(command[-1])
                if not fatal:
                    rows = [dict(row, correct=index < counts[step], correct_tool='right',
                                 predicted_tool='right' if index < counts[step] else 'wrong') for index, row in enumerate(snapshot)]
                    prediction_file = output / 'predictions' / ('step' + str(step) + '.jsonl')
                    prediction_file.parent.mkdir(parents=True, exist_ok=True)
                    prediction_file.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                    work.write(output / 'scores' / ('step' + str(step) + '.json'), {'examples': 512, 'correct': counts[step],
                               'accuracy': counts[step] / 512, 'checkpoint_sha256': work.digest(weights),
                               'snapshot_sha256': plan['snapshot_sha256']})
                return SimpleNamespace(wait=lambda **kwargs: -7 if fatal else 0)
            def preserve(path):
                destination = base / 'shared'
                destination.mkdir()
                work.write(destination / 'backup_manifest.json', {'files': {'status.json': {}}})
                return destination
            with patch.multiple(work, ROOT=root, PLAN=plan_dir), patch.object(work, 'verify_source'), \
                 patch.object(work.subprocess, 'Popen', side_effect=start), patch.object(work, 'preserve', side_effect=preserve), \
                 patch.dict(os.environ, {'SLURM_JOB_ID': 'test', 'DIRECT_VALIDATION_STARTED_AT': str(time.time())}):
                if fatal:
                    with self.assertRaisesRegex(RuntimeError, 'exited-7'):
                        work.run()
                else:
                    work.run()
            return work.read(output / 'report.json'), work.read(output / 'status.json')

    def test_native_failure_saves_partial_report_without_false_selection(self):
        report, status = self.workflow(True)
        self.assertFalse(report['validation_complete_for_all_candidates'])
        self.assertIsNone(report['selected_step'])
        self.assertEqual(status['phase'], 'failed')
        self.assertIn('worker exited-7', status['reason'])

    def test_complete_selection_uses_best_score_not_latest_checkpoint(self):
        report, status = self.workflow(False)
        self.assertTrue(report['validation_complete_for_all_candidates'])
        self.assertEqual(report['selected_step'], 500)
        self.assertEqual(report['best_measured_accuracy_percent'], 240 / 512 * 100)
        self.assertEqual(status['phase'], 'complete')
        self.assertFalse(report['training'])


if __name__ == '__main__':
    unittest.main()
