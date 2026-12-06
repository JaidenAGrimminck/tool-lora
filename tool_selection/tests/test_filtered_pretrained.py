from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tool_selection import filtered_pretrained as work


class DirectFilteredChecks(unittest.TestCase):
    def test_configuration_loads_only_release_and_starts_fresh(self):
        original = {'from_pretrained_checkpoint': '/old/weights.bin', 'resume_from_checkpoint': '/old/state',
                    'seed': 5470, 'train_ds_names': ['filtered/train.parquet'], 'gradient_accumulation_steps': 8}
        plan = {'original_config': deepcopy(original), 'starting_checkpoint': '/released/pytorch_model.bin',
                'target_steps': 3000, 'learning_rate': 4e-5, 'warmup_steps': 20}
        configuration = work.training_configuration(plan)
        self.assertEqual(configuration['from_pretrained_checkpoint'], '/released/pytorch_model.bin')
        self.assertIsNone(configuration['resume_from_checkpoint'])
        self.assertEqual(configuration['learning_rate'], 4e-5)
        self.assertEqual(configuration['warmup_steps'], 20)
        self.assertEqual(configuration['train_ds_names'], original['train_ds_names'])
        self.assertEqual(plan['original_config'], original)

    def test_runtime_rejects_inherited_optimizer_or_step(self):
        args = SimpleNamespace(resume_from_checkpoint=None, world_size=1,
                               per_device_train_batch_size=1, gradient_accumulation_steps=8)
        work.assert_fresh_start(args, SimpleNamespace(global_step=0), SimpleNamespace(state={}))
        with self.assertRaisesRegex(ValueError, 'restored'):
            work.assert_fresh_start(args, SimpleNamespace(global_step=1), SimpleNamespace(state={}))
        with self.assertRaisesRegex(ValueError, 'restored'):
            work.assert_fresh_start(args, SimpleNamespace(global_step=0), SimpleNamespace(state={1: 'moments'}))
        args.resume_from_checkpoint = '/old/model'
        with self.assertRaisesRegex(ValueError, 'restored'):
            work.assert_fresh_start(args, SimpleNamespace(global_step=0), SimpleNamespace(state={}))

    def test_duplicate_guard_before_heavy_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'submission.json').write_text('{}')
            with patch.object(work, 'PLAN', path), patch.object(work.subprocess, 'run') as scheduler:
                with self.assertRaisesRegex(ValueError, 'already attempted'):
                    work.prepare(5)
                scheduler.assert_not_called()

    def test_budget_is_explicit_bounded_and_applied_to_scheduler(self):
        for invalid in (None, 0, -1, 2, 10, True, 5.5):
            with self.assertRaises(ValueError):
                work.validate_budget(invalid)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch.object(work, 'PLAN', path), patch.object(work, 'prepare', return_value={'git_commit': 'fixed'}), \
                 patch.object(work, 'verify_source'), patch.object(work.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='', stderr='')) as preflight, \
                 patch.object(work.subprocess, 'check_output', return_value='12345;cluster\n') as submit:
                work.submit(9)
            self.assertIn('--time=09:00:00', preflight.call_args.args[0])
            self.assertIn('--time=09:00:00', submit.call_args.args[0])
            self.assertIn('--gpus=1', submit.call_args.args[0])
            self.assertIn('--no-requeue', submit.call_args.args[0])
            self.assertEqual(work.core.read(path / 'submission.json')['maximum_gpu_hours'], 9)
            self.assertEqual(work.core.read(path / 'submission.json')['job_id'], '12345')

    def test_cpu_preparation_reuses_exact_filtered_data_and_release(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'new'
            root.mkdir()
            release = base / 'tool-lora' / work.RELEASED_RELATIVE
            release.parent.mkdir(parents=True)
            release.write_bytes(b'released hypernetwork')
            (root / 'trained_d2l').symlink_to(base / 'tool-lora/trained_d2l', target_is_directory=True)
            previous = base / 'previous'
            old = previous / 'tmp/validation_continuation'
            old.mkdir(parents=True)
            data = base / 'old/data/raw_datasets/filtered/train.parquet'
            data.parent.mkdir(parents=True)
            data.write_bytes(b'preserved filtered training data')
            plan = {'source_files': {str(data): {'bytes': data.stat().st_size, 'sha256': work.core.sha256(data)}},
                    'versions': {'transformers': '4.51.3'}, 'caches': {}, 'snapshots': {},
                    'original_config': {'from_pretrained_checkpoint': '/old/3500.bin'}}
            for label in ('packed', 'tokenized'):
                plan['caches'][label] = {'directory': str(base / label), 'fingerprint': label + '-loaded', 'saved_fingerprint': label + '-disk'}
            for name, count in (('selection', 512), ('confirmation', 842)):
                path = old / (name + '.json')
                path.write_text(json.dumps([{'source': 'fixture', 'uid': index} for index in range(count)]))
                plan['snapshots'][str(path)] = {'sha256': work.core.sha256(path)}
            work.core.write(old / 'plan.json', plan)
            def inspect(path, loader, length):
                return deepcopy(plan['caches']['packed' if length == work.core.EXPECTED_PACKED_LENGTH else 'tokenized'])
            with patch.multiple(work, ROOT=root, PREVIOUS=previous, PLAN=root / 'tmp/filtered_pretrained'), \
                 patch.dict('sys.modules', {'datasets': SimpleNamespace(load_from_disk=None)}), \
                 patch.object(work, 'version', return_value='4.51.3'), patch.object(work.core, 'git_commit', return_value='fixed'), \
                 patch.object(work.core, 'inspect_cache', side_effect=inspect):
                result = work.prepare(5)
            self.assertIsNone(result['resume_from_checkpoint'])
            self.assertEqual(result['starting_checkpoint'], str(release))
            self.assertEqual(result['starting_sha256'], work.core.sha256(release))
            self.assertEqual(result['maximum_gpu_seconds'], 5 * 3600)
            self.assertEqual(result['inherited_tool_training_steps'], 0)
            self.assertFalse(result['official_inputs_accessed'])
            self.assertEqual(data.read_bytes(), b'preserved filtered training data')
            self.assertEqual(work.core.sha256(root / 'tmp/filtered_pretrained/selection.json'), plan['snapshots'][str(old / 'selection.json')]['sha256'])

    def test_backup_does_not_invent_release_optimizer_and_keeps_trained_state(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root = base / 'job-1'
            root.mkdir()
            release = base / 'release/pytorch_model.bin'
            release.parent.mkdir()
            release.write_bytes(b'release')
            trained = base / 'training/checkpoint-1000'
            trained.mkdir(parents=True)
            for name in work.core.CHECKPOINT_FILES:
                (trained / name).write_bytes(name.encode())
            real_path = Path
            def mapped(value):
                if str(value) == '/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained':
                    return base / 'shared'
                return real_path(value)
            with patch.object(work, 'Path', side_effect=mapped):
                shared = work.preserve(root, release, trained / 'pytorch_model.bin', {'selected_tool_training_steps': 0})
            manifest = work.core.read(shared / 'backup_manifest.json')
            self.assertTrue(manifest['selected_is_released_baseline'])
            self.assertEqual(len(manifest['files']), 7)
            self.assertFalse((shared / 'checkpoints/selected/pretrained/optimizer.pt').exists())
            self.assertEqual((shared / 'checkpoints/latest/checkpoint-1000/optimizer.pt').read_bytes(), b'optimizer.pt')
            for name, record in manifest['files'].items():
                self.assertEqual(work.core.sha256(shared / name), record['sha256'])

    def test_full_workflow_selects_on_development_only_and_trains_once(self):
        for improves in (False, True):
            with self.subTest(improves=improves), tempfile.TemporaryDirectory() as directory:
                base = Path(directory).resolve()
                root = base / 'worktree'
                plan_dir = root / 'tmp/filtered_pretrained'
                plan_dir.mkdir(parents=True)
                release = base / 'released/pytorch_model.bin'
                release.parent.mkdir()
                release.write_bytes(b'released')
                plan = {'source_files': {}, 'snapshots': {}, 'starting_checkpoint': str(release),
                        'maximum_gpu_seconds': 5 * 3600, 'learning_rate': 4e-5, 'warmup_steps': 20,
                        'comparison_caveat': 'different training history'}
                work.core.write(plan_dir / 'plan.json', plan)
                saves = root / 'train_outputs/runs/direct_filtered'
                calls = []
                def child(arguments, deadline):
                    self.assertGreater(deadline, time.time())
                    calls.append(arguments)
                    output_root = root / 'direct_outputs/job-test'
                    if arguments[0] == 'train':
                        for step in (500, 1000):
                            folder = saves / ('checkpoint-' + str(step))
                            folder.mkdir(parents=True)
                            (folder / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
                            (folder / 'pytorch_model.bin').write_bytes(b'weights')
                        work.core.write(output_root / 'training_status.json', {'step': 1000, 'output_dir': str(saves)})
                    else:
                        output = Path(arguments[arguments.index('--output') + 1])
                        weights = arguments[arguments.index('--checkpoint') + 1]
                        score = .40 if weights == str(release) else (.46 if improves else .30)
                        if 'reporting_validation' in str(output):
                            score = .99 if weights == str(release) else .01
                        work.core.write(output, {'accuracy': score})
                backups = []
                def preserve(output, selected, latest, report):
                    backups.append((selected, latest))
                    shared = base / 'shared'
                    (shared / 'results').mkdir(parents=True)
                    work.core.write(shared / 'backup_manifest.json', {'files': {'results/report.json': {}, 'results/status.json': {}}})
                    return shared
                with patch.multiple(work, ROOT=root, PLAN=plan_dir), patch.object(work, 'verify_source'), \
                     patch.object(work, 'child', side_effect=child), patch.object(work, 'preserve', side_effect=preserve), \
                     patch.dict(os.environ, {'SLURM_JOB_ID': 'test', 'DIRECT_STARTED_AT': str(time.time())}):
                    work.run()
                report = work.core.read(root / 'direct_outputs/job-test/report.json')
                self.assertEqual(report['selected_tool_training_steps'], 500 if improves else 0)
                self.assertEqual(report['inherited_tool_training_steps'], 0)
                self.assertFalse(report['official_inputs_accessed'])
                self.assertEqual(sum(call[0] == 'train' for call in calls), 1)
                self.assertEqual(backups[0][1], saves / 'checkpoint-1000/pytorch_model.bin')


if __name__ == '__main__':
    unittest.main()
