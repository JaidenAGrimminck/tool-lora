from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

from tool_selection.scripts import recover_filtered_outputs as work


class FilteredRecoveryTests(unittest.TestCase):
    def fixture(self, base):
        root = base / 'run'
        results = root / 'direct_outputs' / ('job-' + work.JOB)
        results.mkdir(parents=True)
        run = root / 'train_outputs/runs/direct_filtered_fixture'
        for step in (250, 500, 3000):
            folder = run / ('checkpoint-' + str(step))
            folder.mkdir(parents=True)
            for name in work.FULL_FILES:
                (folder / name).write_bytes((name + str(step)).encode())
            (folder / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
        (results / 'training_status.json').write_text(json.dumps({'phase': 'trained', 'step': 3000, 'output_dir': str(run)}))
        (results / 'status.json').write_text(json.dumps({'phase': 'checkpoint_validation', 'validation_step': 3000}))
        selection = results / 'selection'
        selection.mkdir()
        predictions = [{'correct': index < 112} for index in range(512)]
        (selection / 'pretrained.json').write_text(json.dumps({'examples': 512, 'correct': 112, 'accuracy': .21875, 'predictions': predictions}))
        return root, results, run

    def test_preserves_all_weights_latest_full_state_and_original_failed_status(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, results, run = self.fixture(base)
            before = (results / 'status.json').read_bytes()
            with redirect_stderr(io.StringIO()):
                destination, manifest = work.recover(root, base / 'shared')
            self.assertEqual(manifest['checkpoint_steps'], [250, 500, 3000])
            self.assertEqual(manifest['validation_scores_found']['pretrained']['accuracy'], .21875)
            self.assertIsNone(manifest['best_trained_checkpoint'])
            self.assertFalse(manifest['gpu_requested'])
            self.assertEqual((results / 'status.json').read_bytes(), before)
            for step in (250, 500, 3000):
                self.assertTrue((destination / 'checkpoints' / ('checkpoint-' + str(step)) / 'pytorch_model.bin').is_file())
            for name in work.FULL_FILES:
                self.assertTrue((destination / 'checkpoints/checkpoint-3000' / name).is_file())
            self.assertFalse((destination / 'checkpoints/checkpoint-250/optimizer.pt').exists())
            for name, record in manifest['files'].items():
                self.assertEqual(work.digest(destination / name), record['sha256'])

    def test_missing_latest_optimizer_stops_before_copying(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, results, run = self.fixture(base)
            (run / 'checkpoint-3000/optimizer.pt').unlink()
            with self.assertRaisesRegex(ValueError, 'resume state missing'):
                work.recover(root, base / 'shared')
            self.assertFalse((base / 'shared').exists())

    def test_does_not_claim_incomplete_training_finished(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            root, results, run = self.fixture(base)
            (results / 'training_status.json').write_text(json.dumps({'phase': 'training', 'step': 2999, 'output_dir': str(run)}))
            with self.assertRaisesRegex(ValueError, 'Expected completed'):
                work.recover(root, base / 'shared')


if __name__ == '__main__':
    unittest.main()
