"""Independent adaptation of released D2L on filtered data; validation only."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
import time

from tool_selection import validation_continuation as core
from tool_selection.extended_continuation import complete_checkpoints, select_checkpoint

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = ROOT.parent / 'tool-lora-validation-continuation'
PLAN = ROOT / 'tmp/filtered_pretrained'
RELEASED_RELATIVE = Path('trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin')
TARGET_STEPS = 3000
SAFETY_SECONDS = 10 * 60


def job_root(job=None):
    return ROOT / 'direct_outputs' / ('job-' + str(job or os.environ['SLURM_JOB_ID']))


def validate_budget(hours):
    if not isinstance(hours, int) or isinstance(hours, bool) or not 3 <= hours <= 9:
        raise ValueError('Choose an explicit whole-job cap of 3 through 9 GPU-hours')
    return hours * 3600


def status(**values):
    path = job_root() / 'status.json'
    current = core.read(path) if path.exists() else {}
    current.update(values)
    current.setdefault('started_at_unix', float(os.environ['DIRECT_STARTED_AT']))
    current['updated_at_unix'] = time.time()
    current['gpu_hours_maximum'] = core.read(PLAN / 'plan.json')['maximum_gpu_seconds'] / 3600
    core.write(path, current)


def verify_source(plan):
    core.verify_code(plan)
    validate_budget(plan['maximum_gpu_seconds'] // 3600)
    if plan['maximum_gpu_seconds'] % 3600 or plan['mode'] != 'released_d2l_filtered_only':
        raise ValueError('Unplanned scope or GPU budget')
    if plan['resume_from_checkpoint'] is not None or plan['inherited_tool_training_steps'] != 0:
        raise ValueError('This run must start with released D2L and a fresh optimizer')


def prepare(hours):
    seconds = validate_budget(hours)
    if (PLAN / 'submission.json').exists():
        raise ValueError('Submission already attempted; inspect the receipt and scheduler before retrying')
    if (PLAN / 'plan.json').exists():
        plan = core.read(PLAN / 'plan.json')
        verify_source(plan)
        if seconds != plan['maximum_gpu_seconds']:
            raise ValueError('Existing preparation has a different cap; preserve it before changing the plan')
        core.check_files(plan['source_files'], content=True)
        core.check_files(plan['snapshots'], content=True)
        return plan
    import datasets
    previous = core.read(PREVIOUS / 'tmp/validation_continuation/plan.json')
    versions = {name: version(name) for name in previous['versions']}
    if versions != previous['versions']:
        raise ValueError('Use the same pinned environment as the previous verified experiment')
    checkpoint = (ROOT / RELEASED_RELATIVE).resolve(strict=True)
    trusted = (ROOT.parent / 'tool-lora' / RELEASED_RELATIVE).resolve(strict=True)
    if checkpoint != trusted or checkpoint.stat().st_size <= 0:
        raise ValueError('Use the existing canonical gemma_demo release, not a tool-domain checkpoint')
    print('CPU preflight: hashing existing released D2L weights and preserved filtered data; no model/GPU loading.', flush=True)
    sources = {str(checkpoint): {'bytes': checkpoint.stat().st_size,
               'mtime_ns': checkpoint.stat().st_mtime_ns, 'sha256': core.sha256(checkpoint)}}
    for name, record in previous['source_files'].items():
        if '/data/processed_datasets/' in name or '/data/raw_datasets/' in name:
            sources[name] = record
    core.check_files(sources, content=True)
    caches = {}
    for label, record in previous['caches'].items():
        expected = core.EXPECTED_PACKED_LENGTH if label == 'packed' else 60284
        loaded = core.inspect_cache(record['directory'], datasets.load_from_disk, expected)
        if any(loaded[key] != record[key] for key in ('fingerprint', 'saved_fingerprint')):
            raise ValueError('Original filtered cache order/identity changed: ' + label)
        caches[label] = loaded
    PLAN.mkdir(parents=True, exist_ok=True)
    snapshots = {}
    for name, count in (('selection', 512), ('confirmation', 842)):
        old = PREVIOUS / 'tmp/validation_continuation' / (name + '.json')
        checksum = previous['snapshots'][str(old)]['sha256']
        if core.sha256(old) != checksum or len(core.read(old)) != count:
            raise ValueError('Existing training-derived validation snapshot changed: ' + name)
        new = PLAN / (name + '.json')
        if new.exists() and core.sha256(new) != checksum:
            raise ValueError('Conflicting new validation snapshot')
        if not new.exists():
            shutil.copy2(old, new)
        snapshots[str(new)] = {'bytes': new.stat().st_size, 'sha256': checksum}
    plan = {'mode': 'released_d2l_filtered_only', 'gpus': 1, 'maximum_gpu_seconds': seconds,
            'git_commit': core.git_commit(), 'versions': versions, 'source_files': sources,
            'snapshots': snapshots, 'caches': caches, 'original_config': previous['original_config'],
            'starting_checkpoint': str(checkpoint), 'starting_sha256': sources[str(checkpoint)]['sha256'],
            'resume_from_checkpoint': None, 'inherited_tool_training_steps': 0,
            'target_steps': TARGET_STEPS, 'learning_rate': 4e-5, 'warmup_steps': 20,
            'train_examples': 60284, 'validation_examples': 1354, 'selection_examples': 512,
            'reporting_examples': 842, 'official_inputs_accessed': False,
            'other_job_untouched': '62710694',
            'comparison_caveat': 'Direct domain adaptation starts at zero tool-domain steps, not random initialization. Its standard 4e-5/20-warmup recipe differs from the later-stage 1e-5 continuation; differences are not attributable to initialization alone.'}
    core.write(PLAN / 'plan.json', plan)
    print('Prepared independent filtered-only adaptation from released D2L; fresh optimizer; no official evaluation.', flush=True)
    return plan


def submit(hours):
    plan = prepare(hours)
    verify_source(plan)
    flags = ['--nodes=1', '--ntasks=1', '--gpus=1', '--gpus-per-task=1', '--cpus-per-task=32',
             '--time={:02d}:00:00'.format(hours), '--no-requeue',
             str(ROOT / 'tool_selection/scripts/perlmutter_filtered_pretrained.slurm')]
    result = subprocess.run(['sbatch', '--test-only'] + flags, cwd=ROOT, capture_output=True, text=True)
    core.write(PLAN / 'scheduler_preflight.json', {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
    if result.returncode:
        raise RuntimeError(result.stderr)
    with (PLAN / 'submission.json').open('x') as stream:
        json.dump({'phase': 'submitting', 'maximum_gpu_hours': hours}, stream)
    response = subprocess.check_output(['sbatch', '--parsable'] + flags, cwd=ROOT, text=True).strip()
    job = response.split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected scheduler response; inspect receipt before retrying')
    core.write(PLAN / 'submission.json', {'phase': 'submitted', 'job_id': job,
               'maximum_gpu_hours': hours, 'git_commit': plan['git_commit']})
    print('Filtered-from-pretrained job ID: ' + job, flush=True)
    print('One A100 80 GB; {} additional GPU-hours maximum total; current job 62710694 unchanged.'.format(hours), flush=True)


def training_configuration(plan):
    configuration = dict(plan['original_config'])
    configuration.update(from_pretrained_checkpoint=plan['starting_checkpoint'], resume_from_checkpoint=None,
        max_steps=plan['target_steps'], learning_rate=plan['learning_rate'], warmup_steps=plan['warmup_steps'],
        warmup_ratio=0.0, lr_scheduler_type='constant_with_warmup', save_steps=250, save_total_limit=16,
        dataloader_num_workers=0, dataloader_prefetch_factor=None, report_to=['tensorboard'],
        logging_dir='direct_filtered', notes='Released D2L directly adapted on unchanged filtered question-only training data; fresh optimizer, no prior tool-domain updates.')
    return configuration


def assert_fresh_start(args, state, optimizer):
    if args.resume_from_checkpoint is not None or state.global_step != 0 or optimizer.state:
        raise ValueError('Fresh adaptation unexpectedly restored training state')
    if args.world_size != 1 or args.per_device_train_batch_size != 1 or args.gradient_accumulation_steps != 8:
        raise ValueError('Unplanned batch/device settings')


def train(deadline):
    import datasets
    import torch
    import yaml
    from transformers import TrainerCallback
    import ctx_to_lora.data.processing as processing
    import ctx_to_lora.trainer as trainers
    from tool_selection.resume_epoch_boundary import corrected_trainer_class
    plan = core.read(PLAN / 'plan.json')
    if core.sha256(plan['starting_checkpoint']) != plan['starting_sha256']:
        raise ValueError('Released starting weights changed')
    loaded = {}
    for label, count in (('tokenized', 60284), ('packed', core.EXPECTED_PACKED_LENGTH)):
        dataset = datasets.load_from_disk(plan['caches'][label]['directory'])
        if len(dataset) != count or dataset._fingerprint != plan['caches'][label]['fingerprint']:
            raise ValueError('Preserved cache differs: ' + label)
        loaded[label] = dataset
    processing.get_tokenized_dataset = lambda *a, **k: loaded['tokenized']
    processing.pack = lambda *a, **k: loaded['packed']
    path = job_root() / 'training_config.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(training_configuration(plan), sort_keys=False))
    state_path = job_root() / 'training_status.json'
    exposure = {'packed_microbatches': 0, 'context_chunks': 0, 'context_tokens': 0, 'input_tokens': 0}

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, optimizer=None, **kwargs):
            assert_fresh_start(args, state, optimizer)
            output = Path(args.output_dir).resolve()
            if not output.is_relative_to(ROOT / 'train_outputs/runs'):
                raise ValueError('Unsafe output directory')
            self.started = time.time()
            core.write(state_path, {'phase': 'training', 'step': 0, 'output_dir': str(output),
                       'optimizer_state_entries_at_start': len(optimizer.state), 'inherited_tool_training_steps': 0,
                       'starting_checkpoint': plan['starting_checkpoint']})
            status(phase='training', step=0, target_steps=plan['target_steps'])

        def on_step_end(self, args, state, control, **kwargs):
            rate = (time.time() - self.started) / max(state.global_step, 1)
            stop = time.time() >= deadline or (state.global_step % 250 == 0 and time.time() + 250 * rate + 30 >= deadline)
            if state.global_step % 25 == 0 or stop:
                record = core.read(state_path)
                record.update(step=state.global_step, epoch=state.epoch, seconds_per_step=rate, exposure=dict(exposure))
                core.write(state_path, record)
                status(phase='training', step=state.global_step, target_steps=plan['target_steps'],
                       seconds_per_step=rate, eta_seconds=max(0, plan['target_steps'] - state.global_step) * rate)
            if stop:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_train_end(self, args, state, control, **kwargs):
            record = core.read(state_path)
            record.update(phase='trained', step=state.global_step, epoch=state.epoch, exposure=dict(exposure),
                          peak_gpu_memory_bytes=int(torch.cuda.max_memory_allocated()))
            core.write(state_path, record)

    class DirectTrainer(corrected_trainer_class(trainers.CrossEntropyTrainer)):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.add_callback(Progress())

        def training_step(self, model, inputs, *a, **k):
            exposure['packed_microbatches'] += 1
            exposure['context_chunks'] += inputs['n_ctx_chunks'].numel()
            exposure['context_tokens'] += inputs['ctx_ids'].numel()
            exposure['input_tokens'] += inputs['input_ids'].numel()
            return super().training_step(model, inputs, *a, **k)

    trainers.CrossEntropyTrainer = DirectTrainer
    sys.argv = [str(ROOT / 'train.py'), str(path)]
    runpy.run_path(str(ROOT / 'train.py'), run_name='__main__')


def child(arguments, deadline):
    verify_source(core.read(PLAN / 'plan.json'))
    if deadline - time.time() < 30:
        raise RuntimeError('Insufficient remaining phase budget')
    process = subprocess.Popen([sys.executable, '-m', 'tool_selection.filtered_pretrained'] + arguments,
                               cwd=ROOT, start_new_session=True)
    try:
        code = process.wait(timeout=max(1, deadline - time.time()))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise RuntimeError('Phase deadline reached; saved checkpoints remain in the separate worktree')
    if code:
        raise RuntimeError('Phase failed with exit code ' + str(code))


def preserve(root, selected, latest, report):
    destination = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained') / root.name
    temporary = destination.with_name(destination.name + '.partial')
    if temporary.exists() or destination.exists():
        raise ValueError('Backup already exists; refusing overwrite')
    temporary.mkdir(parents=True)
    files = {}
    def copy(source, name):
        target = temporary / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        checksum = core.sha256(source)
        if core.sha256(target) != checksum:
            raise ValueError('Backup checksum mismatch: ' + name)
        files[name] = {'source': str(source), 'bytes': target.stat().st_size, 'sha256': checksum}
    for label, weights in (('selected', selected), ('latest', latest)):
        if label == 'selected' and report['selected_tool_training_steps'] == 0:
            copy(weights, 'checkpoints/selected/pretrained/pytorch_model.bin')
            continue  # Released weights have no new optimizer state; do not fabricate one.
        for name in core.CHECKPOINT_FILES:
            source = weights.parent / name
            if not source.is_file():
                raise ValueError('Full trained checkpoint missing: ' + str(source))
            copy(source, 'checkpoints/' + label + '/' + weights.parent.name + '/' + name)
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in ('.json', '.jsonl', '.yaml', '.txt'):
            copy(path, 'results/' + str(path.relative_to(root)))
    for name in ('args.yaml', 'cli_args.yaml', 'debug.log'):
        path = latest.parent.parent / name
        if path.is_file():
            copy(path, 'training/' + name)
    log = ROOT / ('filtered-pretrained-' + root.name.removeprefix('job-') + '.out')
    if log.is_file():
        copy(log, 'logs/slurm.out')
    core.write(temporary / 'backup_manifest.json', {'selected_tool_training_steps': report['selected_tool_training_steps'],
               'selected_is_released_baseline': report['selected_tool_training_steps'] == 0, 'files': files})
    temporary.rename(destination)
    return destination


def run():
    plan = core.read(PLAN / 'plan.json')
    verify_source(plan)
    core.check_files(plan['source_files'])
    core.check_files(plan['snapshots'], content=True)
    root = job_root()
    root.mkdir(parents=True, exist_ok=True)
    core.write(root / 'plan.json', plan)
    started = float(os.environ['DIRECT_STARTED_AT'])
    end = started + plan['maximum_gpu_seconds'] - SAFETY_SECONDS
    status(phase='baseline_validation', step=0)
    baseline = root / 'selection/pretrained.json'
    child(['evaluate', '--checkpoint', plan['starting_checkpoint'], '--snapshot', str(PLAN / 'selection.json'), '--output', str(baseline)],
          min(time.time() + 35 * 60, end - 90 * 60))
    scores = {0: core.read(baseline)['accuracy']}
    reserve = max(90 * 60, min(150 * 60, plan['maximum_gpu_seconds'] * .35))
    training_deadline = min(time.time() + 6 * 3600, end - reserve)
    if training_deadline - time.time() < 25 * 60:
        raise RuntimeError('Insufficient training time after initialization')
    child(['train', '--deadline', str(training_deadline - 45)], training_deadline)
    training = core.read(root / 'training_status.json')
    available = complete_checkpoints(training['output_dir'])
    if not available:
        raise RuntimeError('No completed new checkpoint')
    latest_step = max(available)
    latest = available[latest_step]
    steps = [latest_step] + sorted(step for step in available if step % 500 == 0 and step != latest_step)
    for step in steps:
        if len(scores) > 1 and end - time.time() < 85 * 60:
            break
        status(phase='checkpoint_validation', validation_step=step, validation_scores=scores)
        output = root / 'selection' / ('step' + str(step) + '.json')
        child(['evaluate', '--checkpoint', str(available[step]), '--snapshot', str(PLAN / 'selection.json'), '--output', str(output)],
              min(time.time() + 35 * 60, end - 70 * 60))
        scores[step] = core.read(output)['accuracy']
    selected_step = select_checkpoint(scores)
    selected = Path(plan['starting_checkpoint']) if selected_step == 0 else available[selected_step]
    report = {'scope': 'training-derived validation only', 'official_inputs_accessed': False,
              'inherited_tool_training_steps': 0, 'steps_completed': training['step'],
              'selected_tool_training_steps': selected_step, 'selected_checkpoint': str(selected),
              'latest_checkpoint': str(latest), 'selection_scores': scores, 'reporting_validation': {},
              'learning_rate': plan['learning_rate'], 'warmup_steps': plan['warmup_steps'],
              'comparison_caveat': plan['comparison_caveat'],
              'validation_caveat': 'The 842 reporting rows were evaluated previously and are not a fresh untouched holdout.'}
    if end - time.time() >= 70 * 60:
        for name, weights in (('pretrained', plan['starting_checkpoint']), ('selected', str(selected))):
            output = root / 'reporting_validation' / (name + '.json')
            status(phase='reporting_validation_' + name)
            if name == 'selected' and selected_step == 0:
                shutil.copy2(root / 'reporting_validation/pretrained.json', output)
            else:
                try:
                    child(['evaluate', '--checkpoint', weights, '--snapshot', str(PLAN / 'confirmation.json'), '--output', str(output)],
                          min(end, time.time() + 32 * 60))
                except RuntimeError as error:
                    report['reporting_validation_status'] = 'partial_or_failed_optional_phase'
                    report['reporting_validation_reason'] = str(error)
                    break
            report['reporting_validation'][name] = core.read(output)['accuracy']
        else:
            report['reporting_validation_status'] = 'complete'
    else:
        report['reporting_validation_status'] = 'skipped_to_preserve_budget'
    core.write(root / 'report.json', report)
    status(phase='backing_up')
    shared = preserve(root, selected, latest, report)
    report.update(shared_backup=str(shared), gpu_hours_elapsed=(time.time() - started) / 3600)
    core.write(root / 'report.json', report)
    status(phase='complete', finished_at_unix=time.time(), results=report)
    for name in ('report.json', 'status.json'):
        shutil.copy2(root / name, shared / 'results' / name)
    manifest = core.read(shared / 'backup_manifest.json')
    for name in ('results/report.json', 'results/status.json'):
        manifest['files'][name]['sha256'] = core.sha256(shared / name)
        manifest['files'][name]['bytes'] = (shared / name).stat().st_size
    core.write(shared / 'backup_manifest.json', manifest)
    print('FILTERED_PRETRAINED_COMPLETE ' + json.dumps(report), flush=True)


def monitor(job):
    path = job_root(job) / 'status.json'
    if not path.exists():
        print('No status yet; check squeue -j ' + job)
        return
    current = core.read(path)
    elapsed = (current.get('finished_at_unix', time.time()) - current['started_at_unix']) / 3600
    print('Job {} | {} | {:.2f}/{} GPU-hours'.format(job, current['phase'], elapsed, current['gpu_hours_maximum']))
    for name in ('step', 'target_steps', 'eta_seconds', 'validation_progress', 'validation_scores', 'results', 'reason'):
        if name in current:
            print(name + ': ' + json.dumps(current[name]))
    print('Last update {:.0f} seconds ago.'.format(time.time() - current['updated_at_unix']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    submission = commands.add_parser('submit')
    submission.add_argument('--gpu-hours', type=int, required=True)
    commands.add_parser('run')
    trainer = commands.add_parser('train')
    trainer.add_argument('--deadline', type=float, required=True)
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--checkpoint', required=True)
    evaluation.add_argument('--snapshot', type=Path, required=True)
    evaluation.add_argument('--output', type=Path, required=True)
    mon = commands.add_parser('monitor')
    mon.add_argument('job')
    args = parser.parse_args()
    if args.command in ('train', 'evaluate'):
        try:
            core.PLAN, core.job_root, core.status = PLAN, job_root, status
            if args.command == 'train':
                train(args.deadline)
            else:
                core.evaluate(args.checkpoint, args.snapshot, args.output)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
    try:
        if args.command == 'submit':
            submit(args.gpu_hours)
        elif args.command == 'monitor':
            monitor(args.job)
        else:
            run()
    except BaseException as error:
        if args.command == 'run':
            status(phase='failed', reason=str(error), finished_at_unix=time.time())
        raise


if __name__ == '__main__':
    main()
