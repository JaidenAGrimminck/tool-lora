import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import tarfile
import tool_selection.preserve_pilot as preservation

from tool_selection.jamal_data import EVAL_FILES
from tool_selection.preserve_pilot import comparison, copy_verified


def fixture(root, name, correct_count):
    run = root / name
    run.mkdir()
    summary = {'per_file': {}}
    manifest = {'prompt_version': 'adapter_query_only_v1', 'base_model': 'gemma',
                'git_commit': 'a' * 40, 'data_sha256': {f: 'b' * 64 for f in EVAL_FILES},
                'args': {'seed': 5470, 'files': list(EVAL_FILES), 'limit': None, 'no_flash_attn': True}}
    for file in EVAL_FILES:
        rows = [{'id': file + ':' + str(i), 'file': file, 'query': 'question ' + str(i),
                 'correct_tool': 'tool_a', 'predicted_tool': 'tool_a' if i < correct_count else 'tool_b',
                 'correct': i < correct_count} for i in range(200)]
        (run / ('predictions_' + file)).write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
        summary['per_file'][file] = {'examples': 200, 'correct': correct_count, 'accuracy': correct_count / 200}
    (run / 'summary.json').write_text(json.dumps(summary))
    (run / 'manifest.json').write_text(json.dumps(manifest))
    return run / 'summary.json'


class ComparisonTest(unittest.TestCase):
    def test_complete_preservation_keeps_weights_out_of_download_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job = root / 'pilot_outputs/job-123'
            evaluations = job / 'evaluations'
            evaluations.mkdir(parents=True)
            before = fixture(evaluations, 'jimmy', 100)
            after = fixture(evaluations, 'query_only_pilot', 110)
            run = root / 'train_outputs/runs/run'
            checkpoint = run / 'checkpoint-3500'
            original = root / 'shared/checkpoint-3500'
            for directory in (checkpoint, original):
                directory.mkdir(parents=True)
                (directory / 'trainer_state.json').write_text('{"global_step":3500}')
                (directory / 'pytorch_model.bin').write_bytes(b'weights')
            (checkpoint / 'optimizer.pt').write_bytes(b'optimizer')
            for name in ('args.yaml', 'cli_args.yaml', 'debug.log'):
                (run / name).write_text('metadata')
            state = {'phase': 'complete', 'comparison_step': 3500, 'gpu_hours_elapsed': 7.89,
                     'output_dir': str(run), 'pilot_checkpoint': str(checkpoint / 'pytorch_model.bin'),
                     'original_checkpoint': str(original / 'pytorch_model.bin'), 'runtime_git_commit': 'a' * 40,
                     'results': {'jimmy': {'correct': 800, 'summary_file': str(before)},
                                 'query_only_pilot': {'correct': 880, 'summary_file': str(after)}}}
            (job / 'status.json').write_text(json.dumps(state))
            (job / 'config.yaml').write_text('config')
            (root / 'qonly-pilot-123.out').write_text('log')
            prep = root / 'tmp/query_only_pilot'
            prep.mkdir(parents=True)
            (prep / 'manifest.json').write_text('{}')
            (prep / 'config.yaml').write_text('config')
            dataset = root / 'data/raw_datasets/tool_sel_query_only_pilot_v1'
            dataset.mkdir(parents=True)
            (dataset / 'summary.json').write_text('{}')

            def archive(args, **kwargs):
                destination = next(arg.split('=', 1)[1] for arg in args if arg.startswith('--output='))
                Path(destination).write_bytes(b'source snapshot')

            with patch.object(preservation, 'ROOT', root), \
                 patch.object(preservation, 'accounting', return_value={'stdout': 'accounting'}), \
                 patch.object(preservation.subprocess, 'run', side_effect=archive), \
                 patch.object(preservation.subprocess, 'check_output', return_value='b' * 40):
                preservation.preserve('123', root / 'preserved', True)
                saved = root / 'preserved/job-123'
                self.assertEqual((saved / 'checkpoint-3500/pytorch_model.bin').read_bytes(), b'weights')
                self.assertEqual((saved / 'checkpoint-3500/optimizer.pt').read_bytes(), b'optimizer')
                self.assertTrue((saved / 'preservation_manifest.json').is_file())
                with tarfile.open(saved / 'results.tar.gz') as tar:
                    names = tar.getnames()
                self.assertTrue(any(name.endswith('comparison_report.json') for name in names))
                self.assertFalse(any(name.endswith(('pytorch_model.bin', 'optimizer.pt')) for name in names))
                self.assertEqual((checkpoint / 'pytorch_model.bin').read_bytes(), b'weights')

    def test_pairs_predictions_and_clusters_repeated_queries(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before = fixture(root, 'before', 100)
            after = fixture(root, 'after', 110)
            report = comparison(before, after)
            self.assertEqual(report['examples'], 1600)
            self.assertEqual(report['unique_query_clusters'], 200)
            self.assertEqual(report['newly_correct'], 80)
            self.assertEqual(report['newly_wrong'], 0)
            self.assertEqual(report['change_percentage_points'], 5)
            self.assertEqual(len(report['per_file']), 8)

    def test_rejects_summary_that_disagrees_with_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before, after = fixture(root, 'before', 100), fixture(root, 'after', 110)
            summary = json.loads(after.read_text())
            summary['per_file'][EVAL_FILES[0]]['correct'] = 111
            after.write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                comparison(before, after)

    def test_rejects_mismatched_protocols(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            before, after = fixture(root, 'before', 100), fixture(root, 'after', 110)
            path = after.parent / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['prompt_version'] = 'adapter_names_only_v1'
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                comparison(before, after)

    def test_copy_preserves_source_and_verifies_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, target = root / 'original', root / 'preserved/copy'
            source.write_bytes(b'checkpoint')
            records = []
            copy_verified(source, target, records)
            copy_verified(source, target, records)
            self.assertEqual(source.read_bytes(), b'checkpoint')
            self.assertEqual(target.read_bytes(), b'checkpoint')
            self.assertEqual(records[0]['sha256'], records[1]['sha256'])


if __name__ == '__main__':
    unittest.main()
