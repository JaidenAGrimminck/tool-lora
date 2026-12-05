"""CPU-only end-to-end checks for Trainer continuation; no model downloads.

Set REQUIRE_RESUME_TESTS=1 in the Perlmutter CPU preflight so unavailable
dependencies fail instead of silently skipping the resume checks.
"""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

DEPENDENCY_ERROR = None
try:
    import torch
    import accelerate  # noqa: F401: Trainer requires this at runtime.
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
except ImportError as error:
    DEPENDENCY_ERROR = error

if DEPENDENCY_ERROR is not None and os.environ.get('REQUIRE_RESUME_TESTS') == '1':
    raise RuntimeError('Required CPU resume tests cannot run: ' + str(DEPENDENCY_ERROR)) from DEPENDENCY_ERROR


def _state_copy(optimizer):
    return {
        parameter: {
            key: value.detach().cpu().clone() if torch.is_tensor(value) else value
            for key, value in state.items()
        }
        for parameter, state in optimizer.state_dict()['state'].items()
    }


@unittest.skipIf(DEPENDENCY_ERROR is not None, 'CPU Trainer dependencies unavailable: ' + str(DEPENDENCY_ERROR))
class TrainerContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def make_trainer(self, name, maximum, callback=None, dataset_length=32, accumulation=2):
        class Dataset(torch.utils.data.Dataset):
            def __len__(self):
                return dataset_length

            def __getitem__(self, index):
                return {'input_ids': [index], 'labels': index % 3}

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(max(32,dataset_length), 4)
                self.dropout = torch.nn.Dropout(0.2)
                self.projection = torch.nn.Linear(4, 3)
                self.visited = []

            def forward(self, input_ids, labels=None):
                if self.training:
                    self.visited.extend(input_ids.detach().cpu().flatten().tolist())
                hidden = self.dropout(self.embedding(input_ids).mean(dim=1))
                logits = self.projection(hidden)
                return {'loss': torch.nn.functional.cross_entropy(logits, labels), 'logits': logits}

        set_seed(5470)
        model = Model()
        arguments = TrainingArguments(
            output_dir=str(self.directory / name),
            max_steps=maximum,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=accumulation,
            dataloader_num_workers=0,
            dataloader_pin_memory=False,
            seed=5470,
            data_seed=5470,
            ignore_data_skip=False,
            use_cpu=True,
            learning_rate=4e-5,
            lr_scheduler_type='constant',
            warmup_steps=0,
            optim='adamw_torch',
            save_strategy='steps',
            save_steps=3,
            save_total_limit=4,
            save_safetensors=False,
            logging_strategy='no',
            report_to=[],
            disable_tqdm=True,
        )
        from tool_selection.resume_epoch_boundary import corrected_trainer_class
        trainer = corrected_trainer_class(Trainer)(
            model=model, args=arguments, train_dataset=Dataset(),
            callbacks=[] if callback is None else [callback],
        )
        return trainer

    def assert_optimizer_state_equal(self, first, second):
        self.assertEqual(set(first), set(second))
        self.assertTrue(first, 'Expected restored AdamW moment state')
        for parameter, state in first.items():
            self.assertEqual(set(state), set(second[parameter]))
            for key, value in state.items():
                other = second[parameter][key]
                if torch.is_tensor(value):
                    torch.testing.assert_close(value, other, rtol=0, atol=1e-7)
                else:
                    self.assertEqual(value, other)

    def partial_checkpoint(self):
        trainer = self.make_trainer('partial', 3)
        trainer.train()
        path = Path(trainer.args.output_dir) / 'checkpoint-3'
        for name in ('pytorch_model.bin', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json'):
            self.assertTrue((path / name).is_file(), name)
        return trainer, path

    def test_resume_matches_uninterrupted_weights_moments_and_next_examples(self):
        reference = self.make_trainer('reference', 6)
        reference.train()
        partial, checkpoint = self.partial_checkpoint()
        self.assertEqual(partial.model.visited, reference.model.visited[:6])
        resumed = self.make_trainer('resumed', 6)
        resumed.train(resume_from_checkpoint=str(checkpoint))
        self.assertEqual(resumed.state.global_step, 6)
        self.assertEqual(len(resumed.model.visited), 6)
        self.assertEqual(resumed.model.visited, reference.model.visited[6:])
        self.assertNotEqual(resumed.model.visited, partial.model.visited)
        for name, expected in reference.model.state_dict().items():
            torch.testing.assert_close(expected, resumed.model.state_dict()[name], rtol=0, atol=1e-7)
        self.assert_optimizer_state_equal(_state_copy(reference.optimizer), _state_copy(resumed.optimizer))

    def test_lower_rate_applied_after_restore_keeps_moments_and_persists(self):
        from tool_selection.validation_continuation import set_learning_rate

        partial, checkpoint = self.partial_checkpoint()
        saved_moments = _state_copy(partial.optimizer)

        class LowerRate(TrainerCallback):
            def __init__(self):
                self.restored_moments = None
                self.restored_step = None
                self.rates = []

            def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
                self.restored_step = state.global_step
                self.restored_moments = _state_copy(optimizer)
                set_learning_rate(optimizer, lr_scheduler, 1e-5)

            def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
                self.rates.append([group['lr'] for group in optimizer.param_groups])

            def on_step_end(self, args, state, control, optimizer=None, **kwargs):
                self.rates.append([group['lr'] for group in optimizer.param_groups])

        callback = LowerRate()
        resumed = self.make_trainer('lower-rate', 6, callback)
        resumed.train(resume_from_checkpoint=str(checkpoint))
        self.assertEqual(callback.restored_step, 3)
        self.assert_optimizer_state_equal(saved_moments, callback.restored_moments)
        self.assertEqual(len(callback.rates), 6)
        for groups in callback.rates:
            for rate in groups:
                self.assertAlmostEqual(rate, 1e-5, places=12)
        self.assertEqual(resumed.lr_scheduler.base_lrs, [1e-5] * len(resumed.optimizer.param_groups))
        for group in resumed.optimizer.param_groups:
            self.assertAlmostEqual(group['initial_lr'], 1e-5, places=12)

    def test_missing_resume_checkpoint_rejected_before_training_forward(self):
        trainer = self.make_trainer('missing-checkpoint', 6)
        with self.assertRaises((ValueError, FileNotFoundError)):
            trainer.train(resume_from_checkpoint=str(self.directory / 'absent'))
        self.assertEqual(trainer.model.visited, [])

    def test_uninterrupted_resume_crosses_epoch_with_partial_accumulation(self):
        # Resume before the first epoch boundary, then continue across it once,
        # matching the production extended run's single uninterrupted resume.
        reference=self.make_trainer('epoch-reference',20,dataset_length=33)
        reference.train()
        partial=self.make_trainer('epoch-partial',3,dataset_length=33)
        partial.train()
        checkpoint=Path(partial.args.output_dir)/'checkpoint-3'
        resumed=self.make_trainer('epoch-resumed',20,dataset_length=33)
        resumed.train(resume_from_checkpoint=str(checkpoint))
        self.assertEqual(partial.model.visited,reference.model.visited[:6])
        self.assertEqual(resumed.model.visited,reference.model.visited[6:])
        for name,expected in reference.model.state_dict().items():
            torch.testing.assert_close(expected,resumed.model.state_dict()[name],rtol=0,atol=1e-7)
        self.assert_optimizer_state_equal(_state_copy(reference.optimizer),_state_copy(resumed.optimizer))

    def test_resume_after_partial_epoch_tail_matches_uninterrupted(self):
        # An odd-length epoch has ceil(33/2)=17 updates, not floor(33/2).
        # Check a later resume as well, so future saved checkpoints remain usable.
        reference=self.make_trainer('later-reference',40,dataset_length=33)
        reference.train()
        partial=self.make_trainer('later-partial',18,dataset_length=33)
        partial.train()
        self.assertEqual(len(partial.model.visited),35)
        resumed=self.make_trainer('later-resumed',40,dataset_length=33)
        resumed.train(resume_from_checkpoint=str(Path(partial.args.output_dir)/'checkpoint-18'))
        self.assertEqual(resumed.model.visited,reference.model.visited[35:])
        self.assertEqual(resumed.state.epoch,reference.state.epoch)
        for name,expected in reference.model.state_dict().items():
            torch.testing.assert_close(expected,resumed.model.state_dict()[name],rtol=0,atol=1e-7)
        self.assert_optimizer_state_equal(_state_copy(reference.optimizer),_state_copy(resumed.optimizer))

    def test_eight_microbatch_resume_preserves_epoch_tail(self):
        reference=self.make_trainer('eight-reference',8,dataset_length=25,accumulation=8)
        reference.train()
        partial=self.make_trainer('eight-partial',3,dataset_length=25,accumulation=8)
        partial.train()
        resumed=self.make_trainer('eight-resumed',8,dataset_length=25,accumulation=8)
        resumed.train(resume_from_checkpoint=str(Path(partial.args.output_dir)/'checkpoint-3'))
        self.assertEqual(partial.model.visited,reference.model.visited[:24])
        self.assertEqual(resumed.model.visited,reference.model.visited[24:])
        self.assertEqual(resumed.state.epoch,reference.state.epoch)
        for name,expected in reference.model.state_dict().items():
            torch.testing.assert_close(expected,resumed.model.state_dict()[name],rtol=0,atol=1e-7)
        self.assert_optimizer_state_equal(_state_copy(reference.optimizer),_state_copy(resumed.optimizer))


if __name__ == '__main__':
    unittest.main()
