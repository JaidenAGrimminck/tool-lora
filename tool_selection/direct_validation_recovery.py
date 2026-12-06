"""Finish only the original direct-filtered checkpoint validation, without training."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from tool_selection.scripts.recover_filtered_outputs import digest, read

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'tmp/direct_validation_recovery'
ORIGINAL_JOB = '62725451'
RECOVERY = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained/job-62725451/recovery-20261206T092913735549Z')
CANDIDATES = (3000, 500, 1000, 1500, 2000, 2500)
TOTAL_CAP = 9 * 3600
RETRY_CAP = 150 * 60


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def job_root(job=None):
    return ROOT / 'validation_outputs' / ('job-' + str(job or os.environ['SLURM_JOB_ID']))


def status(**updates):
    path = job_root() / 'status.json'
    value = read(path) if path.exists() else {}
    value.update(updates)
    value.setdefault('started_at_unix', float(os.environ['DIRECT_VALIDATION_STARTED_AT']))
    value['updated_at_unix'] = time.time()
    write(path, value)


def allocation(accounting):
    records = [[part.strip() for part in row.split('|')] for row in accounting.splitlines() if row.strip()]
    row = next(row for row in records if row[0] == ORIGINAL_JOB)
    if row[1] != 'FAILED' or row[3] != '0:7':
        raise ValueError('Original job state differs from the recorded stopped run')
    tres = dict(part.strip().split('=', 1) for part in row[4].split(',') if '=' in part)
    gpus = int(tres['gres/gpu']) if 'gres/gpu' in tres else sum(
        int(value) for key, value in tres.items() if key.startswith('gres/gpu:'))
    elapsed = int(row[2])
    if gpus != 1 or elapsed < 0:
        raise ValueError('Expected a one-GPU original job')
    remaining = min(RETRY_CAP, ((TOTAL_CAP - elapsed) // 60) * 60)
    if remaining < 45 * 60:
        raise ValueError('Insufficient remaining original budget; no GPU submission')
    return elapsed, remaining


def identity(row):
    return str(row['source']), str(row['uid'])


def validate_baseline(snapshot, baseline):
    if len(snapshot) != 512 or baseline['examples'] != 512 or len(baseline['predictions']) != 512:
        raise ValueError('Expected the original complete512-example development partition')
    if len(set(identity(row) for row in snapshot)) != 512:
        raise ValueError('Duplicate development source IDs')
    if [identity(row) for row in snapshot] != [identity(row) for row in baseline['predictions']]:
        raise ValueError('Pretrained baseline and frozen development rows/order differ')
    correct = sum(bool(row['correct']) for row in baseline['predictions'])
    if baseline['correct'] != correct or abs(baseline['accuracy'] - correct / 512) > 1e-12:
        raise ValueError('Pretrained baseline aggregate differs from its predictions')


def verify_source(plan):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True).strip()
    if commit != plan['git_commit'] or dirty:
        raise ValueError('Validation-recovery source changed since CPU preflight')
    if plan['original_gpu_seconds'] + plan['maximum_gpu_seconds'] > TOTAL_CAP:
        raise ValueError('This would exceed the second experiment nine-hour total budget')
    if plan['training'] or plan['official_inputs_accessed'] or plan['candidate_steps'] != list(CANDIDATES):
        raise ValueError('Unplanned training, official access, or candidate set')


def prepare():
    if (PLAN / 'submission.json').exists():
        raise ValueError('Submission already attempted; inspect its receipt and scheduler before retrying')
    manifest = read(RECOVERY / 'recovery_manifest.json')
    if manifest['job_id'] != ORIGINAL_JOB or not manifest['training_complete'] or manifest['training_steps'] != 3000:
        raise ValueError('Recovery does not describe the completed direct-filtered training')
    previous = read(RECOVERY / 'results/plan.json')
    source = ROOT.parent / 'tool-lora-filtered-from-pretrained/tmp/filtered_pretrained/selection.json'
    expected = previous['snapshots'][str(source)]['sha256']
    if digest(source) != expected:
        raise ValueError('Frozen development snapshot changed')
    baseline_path = RECOVERY / 'results/selection/pretrained.json'
    if digest(baseline_path) != manifest['files'][str(baseline_path.relative_to(RECOVERY))]['sha256']:
        raise ValueError('Recovered pretrained validation results changed')
    validate_baseline(read(source), read(baseline_path))
    print('CPU preflight: verifying six saved checkpoints and existing512-example validation; no GPU/model loading.', flush=True)
    models = {}
    for step in CANDIDATES:
        weights = RECOVERY / 'checkpoints' / ('checkpoint-' + str(step)) / 'pytorch_model.bin'
        checksum = manifest['files'][str(weights.relative_to(RECOVERY))]['sha256']
        if digest(weights) != checksum:
            raise ValueError('Recovered model hash changed: ' + str(step))
        state = read(weights.parent / 'trainer_state.json')
        if state['global_step'] != step:
            raise ValueError('Checkpoint counter mismatch')
        models[str(step)] = {'checkpoint': str(weights), 'sha256': checksum}
    accounting = subprocess.check_output(['sacct', '-X', '-j', ORIGINAL_JOB, '-S', '2026-12-05', '--noheader',
                  '--parsable2', '--format=JobID,State,ElapsedRaw,ExitCode,AllocTRES%200'], text=True)
    elapsed, maximum = allocation(accounting)
    PLAN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, PLAN / 'selection.json')
    shutil.copy2(baseline_path, PLAN / 'pretrained.json')
    plan = {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'original_job': ORIGINAL_JOB, 'original_gpu_seconds': elapsed, 'accounting': accounting,
            'maximum_gpu_seconds': maximum, 'combined_maximum_gpu_seconds': elapsed + maximum,
            'gpus': 1, 'training': False, 'official_inputs_accessed': False,
            'models': models, 'candidate_steps': list(CANDIDATES), 'examples_per_candidate': 512,
            'snapshot_sha256': digest(PLAN / 'selection.json'), 'baseline_sha256': digest(PLAN / 'pretrained.json'),
            'seed': 5470, 'no_flash_attn': True, 'prompt_version': 'adapter_query_only_v1',
            'decoder': 'candidate_constrained_greedy',
            'scope': 'Complete the original validation selection among prespecified500-step checkpoints; no training or official evaluation.'}
    write(PLAN / 'plan.json', plan)
    return plan


def submit():
    plan = prepare()
    verify_source(plan)
    flags = ['--nodes=1', '--ntasks=1', '--gpus=1', '--gpus-per-task=1', '--cpus-per-task=32',
             '--time=' + str(plan['maximum_gpu_seconds'] // 60), '--no-requeue',
             str(ROOT / 'tool_selection/scripts/perlmutter_direct_validation_recovery.slurm')]
    result = subprocess.run(['sbatch', '--test-only'] + flags, cwd=ROOT, capture_output=True, text=True)
    write(PLAN / 'scheduler_preflight.json', {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
    if result.returncode:
        raise RuntimeError(result.stderr)
    with (PLAN / 'submission.json').open('x') as stream:
        json.dump({'phase': 'submitting', 'maximum_gpu_seconds': plan['maximum_gpu_seconds']}, stream)
    response = subprocess.check_output(['sbatch', '--parsable'] + flags, cwd=ROOT, text=True).strip()
    job = response.split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected scheduler response; inspect receipt before retrying')
    write(PLAN / 'submission.json', {'phase': 'submitted', 'job_id': job, 'git_commit': plan['git_commit'],
          'maximum_gpu_seconds': plan['maximum_gpu_seconds']})
    print('Second-model validation job ID: ' + job, flush=True)
    print('Six fixed checkpoints on512 development rows each; no training or official test.', flush=True)
    print('At most{}GPU minutes; original plus validation maximum{:.3f}/9GPU-hours.'.format(
          plan['maximum_gpu_seconds'] // 60, plan['combined_maximum_gpu_seconds'] / 3600), flush=True)


def read_predictions(path, snapshot):
    if not path.exists():
        return []
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) > len(snapshot) or [identity(row) for row in rows] != [identity(row) for row in snapshot[:len(rows)]]:
        raise ValueError('Prediction prefix differs from the frozen development order')
    return rows


def worker(step):
    from tool_selection.eval_adapter import AdapterRunner
    from tool_selection.validation_continuation import record_from_row
    plan = read(PLAN / 'plan.json')
    record = plan['models'][str(step)]
    local = Path(os.environ['DIRECT_VALIDATION_LOCAL_WEIGHTS'])
    if digest(local) != record['sha256']:
        raise ValueError('Node-local checkpoint differs from the verified backup')
    snapshot = read(PLAN / 'selection.json')
    root = job_root()
    path = root / 'predictions' / ('step' + str(step) + '.jsonl')
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = read_predictions(path, snapshot)
    runner = AdapterRunner(local, plan['seed'], False)
    with path.open('a') as stream:
        for index in range(len(predictions), len(snapshot)):
            row = snapshot[index]
            prediction = runner.predict(record_from_row(row, index))
            prediction.update(source=row['source'], uid=row['uid'], num_tools=row['num_tools'], anonymous=row['anonymous'])
            stream.write(json.dumps(prediction) + '\n')
            stream.flush()
            predictions.append(prediction)
            if len(predictions) % 16 == 0 or len(predictions) == 512:
                os.fsync(stream.fileno())
                status(phase='checkpoint_validation', current_step=step, completed=len(predictions), total=512)
    correct = sum(bool(row['correct']) for row in predictions)
    write(root / 'scores' / ('step' + str(step) + '.json'), {'step': step, 'examples': 512,
          'correct': correct, 'accuracy': correct / 512, 'checkpoint_sha256': record['sha256'],
          'snapshot_sha256': plan['snapshot_sha256']})


def summarize(root, plan, scores, all_complete):
    best = min(scores, key=lambda step: (-scores[step], step))
    trained = [step for step in scores if step > 0]
    best_trained = min(trained, key=lambda step: (-scores[step], step)) if trained else None
    baseline = read(PLAN / 'pretrained.json')
    return {'scope': plan['scope'], 'training': False, 'official_inputs_accessed': False,
            'validation_examples': 512, 'validation_complete_for_all_candidates': all_complete,
            'validation_scores': scores, 'best_measured_step': best,
            'best_measured_accuracy_percent': 100 * scores[best],
            'best_trained_step': best_trained,
            'best_trained_accuracy_percent': 100 * scores[best_trained] if best_trained is not None else None,
            'pretrained_accuracy_percent': baseline['accuracy'] * 100,
            'change_from_pretrained_percentage_points': 100 * (scores[best] - baseline['accuracy']),
            'selected_step': best if all_complete else None,
            'selected_model': ('pretrained' if best == 0 else plan['models'][str(best)]['checkpoint']) if all_complete else None,
            'original_gpu_seconds': plan['original_gpu_seconds'],
            'validation_gpu_seconds_elapsed': time.time() - float(os.environ['DIRECT_VALIDATION_STARTED_AT']),
            'combined_maximum_gpu_seconds': plan['combined_maximum_gpu_seconds'],
            'caveat': 'Existing512 development rows used for selection, not official accuracy or a fresh untouched holdout. Pretrained remains eligible and wins ties.'}


def preserve(root):
    destination = RECOVERY.parent / ('validation-recovery-' + root.name.removeprefix('job-'))
    temporary = destination.with_name(destination.name + '.partial')
    if temporary.exists() or destination.exists():
        raise ValueError('Validation-recovery backup exists; refusing overwrite')
    temporary.mkdir(parents=True)
    files = {}
    for source in sorted(root.rglob('*')):
        if source.is_file() and source.suffix in ('.json', '.jsonl', '.txt'):
            name = str(source.relative_to(root))
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            checksum = digest(source)
            if digest(target) != checksum:
                raise ValueError('Validation-results backup verification failed')
            files[name] = {'sha256': checksum, 'bytes': target.stat().st_size}
    write(temporary / 'backup_manifest.json', {'files': files, 'checkpoint_backup': str(RECOVERY),
          'training': False, 'official_inputs_accessed': False})
    temporary.rename(destination)
    return destination


def run():
    plan = read(PLAN / 'plan.json')
    verify_source(plan)
    if digest(PLAN / 'selection.json') != plan['snapshot_sha256'] or digest(PLAN / 'pretrained.json') != plan['baseline_sha256']:
        raise ValueError('Frozen validation inputs changed')
    snapshot = read(PLAN / 'selection.json')
    baseline = read(PLAN / 'pretrained.json')
    validate_baseline(snapshot, baseline)
    root = job_root()
    root.mkdir(parents=True, exist_ok=True)
    write(root / 'plan.json', plan)
    scores = {0: baseline['accuracy']}
    end = float(os.environ['DIRECT_VALIDATION_STARTED_AT']) + plan['maximum_gpu_seconds'] - 12 * 60
    status(phase='starting', validation_scores=scores)
    error = None
    try:
        for step in CANDIDATES:
            if end - time.time() < 15 * 60:
                raise RuntimeError('Stopped additional candidates to preserve the fixed budget and result backup')
            record = plan['models'][str(step)]
            with tempfile.TemporaryDirectory(prefix='tool-lora-direct-validation-') as temporary:
                local = Path(temporary) / 'pytorch_model.bin'
                shutil.copyfile(record['checkpoint'], local)
                if digest(local) != record['sha256']:
                    raise ValueError('Checkpoint copy/hash failed: ' + str(step))
                environment = dict(os.environ, DIRECT_VALIDATION_LOCAL_WEIGHTS=str(local))
                status(phase='loading_checkpoint', current_step=step, completed=0, total=512, validation_scores=scores)
                log_path = root / ('worker-step' + str(step) + '.txt')
                with log_path.open('w') as log:
                    process = subprocess.Popen([sys.executable, '-u', '-X', 'faulthandler', '-m',
                              'tool_selection.direct_validation_recovery', 'worker', '--step', str(step)],
                              cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = process.wait(timeout=max(1, min(35 * 60, end - time.time())))
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        raise RuntimeError('Checkpoint validation reached its budget; partial predictions preserved')
                if code:
                    raise RuntimeError('Checkpoint{} worker exited{}; native diagnostics saved in{}.'.format(step, code, log_path.name))
            result = read(root / 'scores' / ('step' + str(step) + '.json'))
            predictions = read_predictions(root / 'predictions' / ('step' + str(step) + '.jsonl'), snapshot)
            correct = sum(bool(row['correct']) for row in predictions)
            if len(predictions) != 512 or result['examples'] != 512 or result['correct'] != correct or abs(result['accuracy'] - correct / 512) > 1e-12:
                raise ValueError('Checkpoint score disagrees with its complete512 predictions')
            if result['checkpoint_sha256'] != record['sha256'] or result['snapshot_sha256'] != plan['snapshot_sha256']:
                raise ValueError('Checkpoint score provenance differs from the frozen plan')
            for reference, prediction in zip(snapshot, predictions):
                label = reference['responses'][0]
                if prediction['correct_tool'] != label or prediction['correct'] != (prediction['predicted_tool'] == label):
                    raise ValueError('Checkpoint prediction labels/accuracy flags differ from the frozen references')
            scores[step] = result['accuracy']
            status(validation_scores=scores)
    except BaseException as exception:
        error = exception
        status(phase='failed', reason=str(exception))
    report = summarize(root, plan, scores, all_complete=error is None and len(scores) == 7)
    write(root / 'report.json', report)
    shared = preserve(root)
    status(phase='failed' if error else 'complete', results=report, shared_results=str(shared), finished_at_unix=time.time())
    shutil.copy2(root / 'status.json', shared / 'status.json')
    manifest = read(shared / 'backup_manifest.json')
    manifest['files']['status.json'] = {'sha256': digest(shared / 'status.json'), 'bytes': (shared / 'status.json').stat().st_size}
    write(shared / 'backup_manifest.json', manifest)
    if error:
        raise error
    print('DIRECT_VALIDATION_RECOVERY_COMPLETE shared_results=' + str(shared), flush=True)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('submit', 'run', 'worker'))
    parser.add_argument('--step', type=int, choices=CANDIDATES)
    args = parser.parse_args()
    if args.command == 'submit':
        submit()
    elif args.command == 'run':
        run()
    else:
        if args.step is None:
            parser.error('worker requires --step')
        try:
            worker(args.step)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)


if __name__ == '__main__':
    main()
