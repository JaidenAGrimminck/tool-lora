"""Narrow, source-checked correction for Transformers 4.51.3 single-GPU resume.

Upstream source: https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/trainer.py

After skip_first_batches, upstream resets its microbatch counter to zero but
still tests against the *unskipped* epoch length. A partial accumulation group
at that boundary can therefore miss its optimizer step. Upstream also uses floor
division to locate an epoch from global_step although a partial group is an
optimizer step in an uninterrupted epoch. Correct both, without changing data,
loss scaling, random state, optimizer restoration, or accumulation settings.

Only the new continuation opts into this correction. Earlier experiments and the
installed Transformers package are not modified. Fail closed on source drift.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import textwrap
from functools import lru_cache


UPSTREAM_LOOP_SHA256 = 'ccaa7206c85ceb4bce351fc8276798d051bb1c4dff5286c34d31ecc7cad8b25f'


@lru_cache(maxsize=1)
def corrected_loop():
    import transformers
    from transformers import Trainer

    if transformers.__version__ != '4.51.3':
        raise RuntimeError('Epoch-boundary correction requires Transformers 4.51.3')
    source = textwrap.dedent(inspect.getsource(Trainer._inner_training_loop))
    if hashlib.sha256(source.encode()).hexdigest() != UPSTREAM_LOOP_SHA256:
        raise RuntimeError('Trainer loop source differs from the reviewed upstream 4.51.3 loop')
    replacements = {
        '        step = -1\n': '        step = steps_skipped - 1\n',
        'total_updates = steps_in_epoch // args.gradient_accumulation_steps + 1\n'
        '        if args.gradient_accumulation_steps == 1:\n'
        '            total_updates -= 1\n':
            'total_updates = math.ceil((steps_in_epoch - steps_skipped) / args.gradient_accumulation_steps)\n',
        'epoch + (step + 1 + steps_skipped) / steps_in_epoch':
            'epoch + (step + 1) / steps_in_epoch',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise RuntimeError('Unexpected Trainer loop structure at epoch-boundary correction')
        source = source.replace(old, new)
    namespace = dict(Trainer._inner_training_loop.__globals__)
    exec(compile(source, __file__ + ':reviewed_trainer_loop', 'exec'), namespace)
    return namespace['_inner_training_loop']


def corrected_trainer_class(base):
    """Preserve base model-specific behavior, correcting only the training loop."""
    loop = corrected_loop()

    class EpochBoundaryTrainer(base):
        _inner_training_loop = loop

        def set_initial_training_values(self, args, dataloader, total_train_batch_size):
            if args.world_size != 1 or args.per_device_train_batch_size != 1 or args.max_steps <= 0:
                raise ValueError('Reviewed epoch-boundary resume supports one GPU, batch one, and explicit max_steps')
            values = list(super().set_initial_training_values(args, dataloader, total_train_batch_size))
            length = values[5]
            if length is None or length < 1:
                raise ValueError('Epoch-boundary resume requires a nonempty fixed-length dataloader')
            updates = math.ceil(length / args.gradient_accumulation_steps)
            values[1] = updates
            values[0] = math.ceil(values[6] / updates)
            return tuple(values)

    return EpochBoundaryTrainer
