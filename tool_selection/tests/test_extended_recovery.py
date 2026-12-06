from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from tool_selection.scripts import recover_extended_outputs as work


class ExtendedRecoveryTests(unittest.TestCase):
    def fixture(self, base):
        root = base / 'run'
        results = root / 'extended_outputs' / ('job-' + work.JOB)
        results.mkdir(parents=True)
        checkpoints = {}
        for step in (3500, 4500):
            path = root / 'train_outputs/runs/filtered' / ('checkpoint-' + str(step))
            path.mkdir(parents=True)
            for name in work.NAMES:
                (path / name).write_bytes((name + str(step)).encode())
            (path / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
            checkpoints[step] = path / 'pytorch_model.bin'
        report = {'official_inputs_accessed': False, 'new_updates_completed': 3000,
                  'selected_checkpoint': str(checkpoints[3500]), 'latest_checkpoint': str(checkpoints[4500]),
                  'selected_filtered_step': 3500, 'selected_total_tool_updates': 7000,
                  'selection_validation_scores': {'3500': .46875}}
        (results / 'report.json').write_text(json.dumps(report))
        (results / 'status.json').write_text(json.dumps({'phase': 'reporting_validation_selected'}))
        (results / 'training_status.json').write_text(json.dumps({'phase': 'trained', 'step': 4500}))
        folder = results / 'reporting_validation'
        folder.mkdir()
        (folder / 'start5000.json').write_text(json.dumps({'examples': 842, 'correct': 384,
                   'accuracy': 384 / 842, 'predictions': [{} for _ in range(842)]}))
        return root, results, report

    def test_preserves_full_states_and_reports_missing_validation_honestly(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, results, report = self.fixture(base)
            original_status = (results / 'status.json').read_bytes()
            with redirect_stderr(io.StringIO()):
                destination, manifest = work.recover(root, base / 'shared', {'exit_code': '0:7'})
            self.assertEqual(manifest['selected_total_tool_updates'], 7000)
            self.assertEqual(manifest['selected_development_accuracy'], .46875)
            self.assertTrue(manifest['reporting_validation']['start5000']['complete'])
            self.assertFalse(manifest['reporting_validation']['selected']['complete'])
            self.assertEqual((results / 'status.json').read_bytes(), original_status)
            for label, step in (('selected', 3500), ('latest', 4500)):
                for name in work.NAMES:
                    saved = destination / 'checkpoints' / label / ('checkpoint-' + str(step)) / name
                    self.assertTrue(saved.is_file())
                    self.assertEqual(work.sha256(saved), manifest['files'][str(saved.relative_to(destination))]['sha256'])
            self.assertTrue((destination / 'recovery_manifest.json').is_file())
            self.assertFalse(manifest['official_inputs_accessed'])

    def test_missing_resume_file_stops_before_creating_backup(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, results, report = self.fixture(base)
            (Path(report['selected_checkpoint']).parent / 'optimizer.pt').unlink()
            with self.assertRaisesRegex(ValueError, 'Full checkpoint missing'):
                work.recover(root, base / 'shared')
            self.assertFalse((base / 'shared').exists())

    def test_different_checkpoint_step_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, results, report = self.fixture(base)
            state = Path(report['selected_checkpoint']).parent / 'trainer_state.json'
            state.write_text(json.dumps({'global_step': 3000}))
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                work.recover(root, base / 'shared')

    def test_incomplete_reporting_output_is_not_claimed_as_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, results, report = self.fixture(base)
            (results / 'reporting_validation/selected.json').write_text(json.dumps({'examples': 842, 'predictions': []}))
            with redirect_stderr(io.StringIO()):
                destination, manifest = work.recover(root, base / 'shared')
            self.assertFalse(manifest['reporting_validation']['selected']['complete'])
            self.assertNotIn('accuracy', manifest['reporting_validation']['selected'])


if __name__ == '__main__':
    unittest.main()
