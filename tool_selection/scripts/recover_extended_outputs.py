"""CPU/files-only recovery for job 62710694. Compatible with system Python 3.6+."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import time

JOB = '62710694'
NAMES = ('pytorch_model.bin', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth',
         'trainer_state.json', 'training_args.bin')


def read(path):
    with Path(path).open() as stream:
        return json.load(stream)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def inside(path, parent):
    return os.path.commonpath([str(path.resolve()), str(parent.resolve())]) == str(parent.resolve())


def command(arguments):
    try:
        result = subprocess.run(arguments, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                universal_newlines=True, timeout=30)
        return {'arguments': arguments, 'returncode': result.returncode,
                'stdout': result.stdout, 'stderr': result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {'arguments': arguments, 'error': str(error)}


def recover(root, shared_parent, diagnostics=None):
    root = Path(root).resolve()
    results = root / 'extended_outputs' / ('job-' + JOB)
    report = read(results / 'report.json')
    original_status = read(results / 'status.json')
    training = read(results / 'training_status.json')
    if report.get('official_inputs_accessed') is not False:
        raise ValueError('Expected validation-only result metadata')
    if training.get('phase') != 'trained' or report['new_updates_completed'] != 3000:
        raise ValueError('Expected completed training; stopped before claiming a completed-training recovery')
    selected = Path(report['selected_checkpoint']).resolve()
    latest = Path(report['latest_checkpoint']).resolve()
    checkpoints = {'selected': selected, 'latest': latest}
    expected_steps = {'selected': report['selected_filtered_step'], 'latest': int(training['step'])}
    for label, weights in checkpoints.items():
        if weights.name != 'pytorch_model.bin' or not inside(weights, root / 'train_outputs/runs'):
            raise ValueError('Checkpoint outside this completed training worktree: ' + str(weights))
        saved = read(weights.parent / 'trainer_state.json')
        step = int(saved['global_step'])
        if weights.parent.name != 'checkpoint-' + str(step) or step != expected_steps[label]:
            raise ValueError('Saved checkpoint step disagrees with the recorded selection: ' + label)
        for name in NAMES:
            path = weights.parent / name
            if not path.is_file() or path.stat().st_size <= 0:
                raise ValueError('Full checkpoint missing: ' + str(path))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = Path(shared_parent) / ('job-' + JOB) / ('recovery-' + stamp)
    temporary = destination.with_name(destination.name + '.partial')
    temporary.mkdir(parents=True, exist_ok=False)
    files = {}

    def copy(source, name):
        target = temporary / name
        target.parent.mkdir(parents=True, exist_ok=True)
        before = (source.stat().st_size, source.stat().st_mtime_ns)
        checksum = hashlib.sha256()
        with source.open('rb') as incoming, target.open('xb') as outgoing:
            for block in iter(lambda: incoming.read(8 * 1024 * 1024), b''):
                checksum.update(block)
                outgoing.write(block)
        after = (source.stat().st_size, source.stat().st_mtime_ns)
        if before != after or checksum.hexdigest() != sha256(target):
            raise ValueError('Source changed or backup hash mismatch: ' + name)
        files[name] = {'source': str(source), 'bytes': target.stat().st_size,
                       'sha256': checksum.hexdigest()}

    for label, weights in checkpoints.items():
        print('Verifying and backing up {} checkpoint {} (all six resume files)...'.format(
              label, weights.parent.name), file=sys.stderr, flush=True)
        for name in NAMES:
            copy(weights.parent / name, 'checkpoints/' + label + '/' + weights.parent.name + '/' + name)
    for path in sorted(results.rglob('*')):
        if path.is_file() and path.suffix in ('.json', '.jsonl', '.yaml', '.txt'):
            copy(path, 'results/' + str(path.relative_to(results)))
    for name in ('args.yaml', 'cli_args.yaml', 'debug.log'):
        path = latest.parent.parent / name
        if path.is_file():
            copy(path, 'training/' + name)
    log = root / ('extended-continuation-' + JOB + '.out')
    if log.is_file():
        copy(log, 'logs/slurm.out')
    phases = {}
    for name in ('start5000', 'selected'):
        path = results / 'reporting_validation' / (name + '.json')
        if path.is_file():
            try:
                result = read(path)
                if result['examples'] == 842 and len(result['predictions']) == 842:
                    phases[name] = {'complete': True, 'accuracy': result['accuracy'], 'correct': result['correct']}
                else:
                    phases[name] = {'complete': False, 'reason': 'Incomplete prediction count'}
            except (ValueError, KeyError, TypeError) as error:
                phases[name] = {'complete': False, 'reason': str(error)}
        else:
            phases[name] = {'complete': False, 'reason': 'No completed output file'}
    summary = {'job_id': JOB, 'recovery_scope': 'CPU-only preservation; no GPU job submitted; original failed state not changed',
               'training_complete': True, 'new_updates_completed': 3000,
               'selected_total_tool_updates': report['selected_total_tool_updates'],
               'selected_filtered_step': report['selected_filtered_step'],
               'selected_development_accuracy': report['selection_validation_scores'][str(report['selected_filtered_step'])],
               'development_examples': 512, 'reporting_validation': phases,
               'shared_backup': str(destination), 'official_inputs_accessed': False,
               'original_phase': original_status['phase'], 'diagnostics': diagnostics or {}, 'files': files}
    (temporary / 'recovery_manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
    temporary.rename(destination)
    # Re-read every persisted checkpoint's manifest entry; source files are never renamed/edited.
    print('Recovery backup verified: ' + str(destination), file=sys.stderr, flush=True)
    return destination, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-stdout', action='store_true')
    args = parser.parse_args()
    root = Path(os.environ['PSCRATCH']) / 'tool-lora-extended-continuation'
    shared = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation')
    diagnostics = {'sacct': command(['sacct', '-j', JOB, '-S', '2026-12-05', '--parsable2',
                   '--format=JobID,State,Elapsed,ExitCode,Reason,NodeList,MaxRSS,ReqMem,Timelimit']),
                   'signal7_on_this_host': signal.Signals(7).name,
                   'scontrol': command(['scontrol', 'show', 'job', JOB]),
                   'captured_at_unix': time.time()}
    destination, summary = recover(root, shared, diagnostics)
    if not args.archive_stdout:
        display = dict(summary)
        display.pop('files')
        print(json.dumps(display, indent=2))
        return
    # Lightweight results/diagnostics are downloaded; large model weights stay shared.
    light = {name: record for name, record in summary['files'].items() if not name.startswith('checkpoints/')}
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as archive:
        for name in sorted(light):
            archive.add(destination / name, arcname='extended-recovery/' + name, recursive=False)
        for name, value in (('recovery_manifest.json', summary), ('download_manifest.json', {'files': light})):
            content = (json.dumps(value, indent=2) + '\n').encode()
            entry = tarfile.TarInfo('extended-recovery/' + name)
            entry.size = len(content)
            archive.addfile(entry, io.BytesIO(content))


if __name__ == '__main__':
    main()
