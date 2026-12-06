"""CPU-only checkpoint preservation for failed direct-filtered job 62725451."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

JOB = '62725451'
FULL_FILES = ('pytorch_model.bin', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth',
              'trainer_state.json', 'training_args.bin')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def contained(path, parent):
    return os.path.commonpath([str(path.resolve()), str(parent.resolve())]) == str(parent.resolve())


def recover(root, shared_parent, diagnostics=None):
    root = Path(root).resolve()
    results = root / 'direct_outputs' / ('job-' + JOB)
    training = read(results / 'training_status.json')
    status = read(results / 'status.json')
    if training.get('phase') != 'trained' or int(training['step']) != 3000:
        raise ValueError('Expected completed3000-step training; inspect training_status.json before recovery')
    run = Path(training['output_dir']).resolve()
    if not contained(run, root / 'train_outputs/runs'):
        raise ValueError('Training output is outside this direct-filtered worktree')
    checkpoints = {}
    skipped = []
    for folder in sorted(run.glob('checkpoint-*')):
        try:
            saved = read(folder / 'trainer_state.json')
            step = int(saved['global_step'])
            if folder.name != 'checkpoint-' + str(step) or not 0 < step <= 3000:
                raise ValueError('Directory/step mismatch')
            weights = folder / 'pytorch_model.bin'
            if not weights.is_file() or not weights.stat().st_size:
                raise ValueError('Weights missing/empty')
            checkpoints[step] = folder
        except (ValueError, KeyError, OSError) as error:
            skipped.append({'checkpoint': str(folder), 'reason': str(error)})
    if 3000 not in checkpoints:
        raise ValueError('Latest completed checkpoint-3000 missing; stopped before any backup')
    for name in FULL_FILES:
        path = checkpoints[3000] / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError('Latest full resume state missing: ' + name)
    sources = []
    for step, folder in sorted(checkpoints.items()):
        # Preserve every trained checkpoint's model/state for later validation;
        # preserve complete optimizer/scheduler/RNG state for the latest model.
        names = FULL_FILES if step == 3000 else ('pytorch_model.bin', 'trainer_state.json')
        for name in names:
            sources.append((folder / name, 'checkpoints/' + folder.name + '/' + name))
    for source in sorted(results.rglob('*')):
        if source.is_file() and source.suffix in ('.json', '.jsonl', '.yaml', '.txt'):
            sources.append((source, 'results/' + str(source.relative_to(results))))
    for name in ('args.yaml', 'cli_args.yaml', 'debug.log'):
        if (run / name).is_file():
            sources.append((run / name, 'training/' + name))
    log = root / ('filtered-pretrained-' + JOB + '.out')
    if log.is_file():
        sources.append((log, 'logs/slurm.out'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = Path(shared_parent) / ('job-' + JOB) / ('recovery-' + stamp)
    staging = destination.with_name(destination.name + '.partial')
    staging.mkdir(parents=True, exist_ok=False)
    files = {}
    total = sum(path.stat().st_size for path, name in sources)
    print('Backing up {} checkpoint models and latest full resume state ({:.2f} GiB); CPU/files only.'.format(
          len(checkpoints), total / 2 ** 30), file=sys.stderr, flush=True)
    last_checkpoint = None
    for source, name in sources:
        if name.startswith('checkpoints/') and name.split('/')[1] != last_checkpoint:
            last_checkpoint = name.split('/')[1]
            print('Copying and verifying ' + last_checkpoint + '...', file=sys.stderr, flush=True)
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        before = (source.stat().st_size, source.stat().st_mtime_ns)
        checksum = hashlib.sha256()
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            for block in iter(lambda: incoming.read(8 * 1024 * 1024), b''):
                checksum.update(block)
                outgoing.write(block)
        after = (source.stat().st_size, source.stat().st_mtime_ns)
        if before != after or digest(target) != checksum.hexdigest():
            raise ValueError('Source changed or backup hash mismatch: ' + name)
        files[name] = {'source': str(source), 'bytes': target.stat().st_size, 'sha256': checksum.hexdigest()}
    scores = {}
    incomplete_validation = []
    for path in sorted((results / 'selection').glob('*.json')):
        try:
            result = read(path)
            predictions = result['predictions']
            correct = sum(bool(row['correct']) for row in predictions)
            if result['examples'] != 512 or len(predictions) != 512 or correct != result['correct'] or abs(result['accuracy'] - correct / 512) > 1e-12:
                raise ValueError('Incomplete/inconsistent validation result')
            scores[path.stem] = {'examples': 512, 'correct': correct, 'accuracy': correct / 512}
        except (ValueError, KeyError, TypeError) as error:
            incomplete_validation.append({'path': str(path), 'reason': str(error)})
    manifest = {'job_id': JOB, 'training_complete': True, 'training_steps': 3000,
                'starting_point': 'Released pretrained D2L; zero inherited tool-domain updates',
                'checkpoint_steps': sorted(checkpoints), 'skipped_incomplete_checkpoints': skipped,
                'full_resume_checkpoint': 'checkpoints/checkpoint-3000/',
                'validation_scores_found': scores, 'incomplete_validation_outputs': incomplete_validation,
                'best_trained_checkpoint': None,
                'selection_note': 'Preservation only; no new checkpoint selection or accuracy measurement. Pretrained score is not trained-model accuracy.',
                'original_phase': status['phase'], 'shared_backup': str(destination),
                'diagnostics': diagnostics or {}, 'official_inputs_accessed': False,
                'gpu_requested': False, 'original_files_changed': False, 'files': files}
    (staging / 'recovery_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    staging.rename(destination)
    print('Second-run backup verified: ' + str(destination), file=sys.stderr, flush=True)
    return destination, manifest


def main():
    root = Path(os.environ['PSCRATCH']) / 'tool-lora-filtered-from-pretrained'
    shared = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained')
    try:
        result = subprocess.run(['sacct', '-j', JOB, '-S', '2026-12-05', '--parsable2',
                  '--format=JobID,State,Elapsed,ExitCode,Reason,NodeList,MaxRSS,ReqMem,Timelimit'],
                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=30)
        diagnostics = {'sacct_stdout': result.stdout, 'sacct_stderr': result.stderr, 'returncode': result.returncode}
    except (OSError, subprocess.TimeoutExpired) as error:
        diagnostics = {'scheduler_query_error': str(error)}
    destination, manifest = recover(root, shared, diagnostics)
    display = dict(manifest)
    display.pop('files')
    print(json.dumps(display, indent=2))
    print('No GPU requested; no retraining or evaluation submitted. Paste this output to Codex.')


if __name__ == '__main__':
    main()
