"""One user-authorized full official evaluation of the fixed best 7000-step model."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from tool_selection.jamal_data import EVAL_FILES, load_checksums, load_eval_file

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'tmp/best_official_evaluation'
ORIGINAL_JOB = '62710694'
ORIGINAL_CAP = 9 * 3600
MAX_SECONDS = 90 * 60
RECOVERY = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation/job-62710694/recovery-20261206T054533168387Z')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def job_root(job=None):
    return ROOT / 'official_outputs' / ('job-' + str(job or os.environ['SLURM_JOB_ID']))


def status(**updates):
    path = job_root() / 'status.json'
    value = read(path) if path.exists() else {}
    value.update(updates)
    value.setdefault('started_at_unix', float(os.environ['BEST_EVAL_STARTED_AT']))
    value['updated_at_unix'] = time.time()
    write(path, value)


def remaining_allocation(accounting):
    records = [[part.strip() for part in line.split('|')] for line in accounting.splitlines() if line.strip()]
    row = next(row for row in records if row[0] == ORIGINAL_JOB)
    if row[1] != 'FAILED' or row[3] != '0:7':
        raise ValueError('Original stopped-job accounting differs from the recorded failure')
    tres = dict(part.strip().split('=', 1) for part in row[4].split(',') if '=' in part)
    gpus = int(tres['gres/gpu']) if 'gres/gpu' in tres else sum(
        int(value) for key, value in tres.items() if key.startswith('gres/gpu:'))
    elapsed = int(row[2])
    if gpus != 1 or elapsed < 0:
        raise ValueError('Expected an accounted one-GPU original job')
    seconds = min(MAX_SECONDS, ((ORIGINAL_CAP - elapsed) // 60) * 60)
    if seconds < 30 * 60:
        raise ValueError('Insufficient remaining nine-hour budget; no evaluation submitted')
    return elapsed, seconds


def verify_source(plan):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True).strip()
    if commit != plan['git_commit'] or dirty:
        raise ValueError('Official evaluation source changed since CPU preflight')
    if plan['original_gpu_seconds'] + plan['maximum_gpu_seconds'] > ORIGINAL_CAP:
        raise ValueError('This evaluation would exceed the first experiment nine-hour total budget')
    if plan['training'] or plan['selected_total_tool_updates'] != 7000 or plan['records'] != 1600:
        raise ValueError('The fixed single-model full-evaluation scope changed')


def verify_inputs(plan):
    if sha256(plan['checkpoint']) != plan['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    for name, expected in plan['data_sha256'].items():
        if sha256(Path(plan['data_directory']) / name) != expected:
            raise ValueError('Frozen official input changed: ' + name)


def evaluation_arguments(plan, checkpoint, output):
    return ['--checkpoint', str(checkpoint), '--experiment-id', 'filtered7000', '--tag', 'filtered7000',
            '--data-dir', plan['data_directory'], '--files', *EVAL_FILES,
            '--seed', '5470', '--no-flash-attn', '--output-root', str(output)]


def prepare():
    if (PLAN / 'submission.json').exists():
        raise ValueError('Submission already attempted; inspect its receipt and scheduler before retrying')
    if (ROOT.parent / 'tool-lora-reporting-retry/tmp/reporting_retry/submission.json').exists():
        raise ValueError('A separate reporting retry was attempted; account for it before allocating more GPU time')
    recovery = read(RECOVERY / 'recovery_manifest.json')
    if recovery['job_id'] != ORIGINAL_JOB or not recovery['training_complete'] or recovery['selected_total_tool_updates'] != 7000:
        raise ValueError('Recovery does not describe the frozen validation-selected 7000-step model')
    checkpoint = RECOVERY / 'checkpoints/selected/checkpoint-3500/pytorch_model.bin'
    expected = recovery['files'][str(checkpoint.relative_to(RECOVERY))]['sha256']
    print('CPU preflight: verifying the fixed7000-step checkpoint and all8 official files; no model/GPU loading.', flush=True)
    if sha256(checkpoint) != expected:
        raise ValueError('Verified recovery checkpoint hash changed')
    data = Path(os.environ['PSCRATCH']) / 'tool-lora-data/eval'
    checksums = load_checksums()
    for name in EVAL_FILES:
        if len(load_eval_file(data, name)) != 200:
            raise ValueError('Expected exactly200 official cases: ' + name)
    from tool_selection.adapter_prompts import ADAPTER_PROMPT_VERSION
    if ADAPTER_PROMPT_VERSION != 'adapter_query_only_v1':
        raise ValueError('Expected the frozen question-only evaluation prompt')
    accounting = subprocess.check_output(['sacct', '-X', '-j', ORIGINAL_JOB, '-S', '2026-12-05', '--noheader',
                '--parsable2', '--format=JobID,State,ElapsedRaw,ExitCode,AllocTRES%200'], text=True)
    elapsed, seconds = remaining_allocation(accounting)
    plan = {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'original_job': ORIGINAL_JOB, 'original_gpu_seconds': elapsed, 'original_sacct': accounting,
            'maximum_gpu_seconds': seconds, 'combined_maximum_gpu_seconds': elapsed + seconds,
            'gpus': 1, 'checkpoint': str(checkpoint), 'checkpoint_sha256': expected,
            'selected_total_tool_updates': 7000, 'selection_source': str(RECOVERY / 'recovery_manifest.json'),
            'selection_basis': '512 training-derived development rows, completed before this official measurement',
            'data_directory': str(data), 'data_sha256': {name: checksums[name] for name in EVAL_FILES},
            'records': 1600, 'models': 1, 'training': False, 'official_evaluation_authorized': True,
            'prompt_version': ADAPTER_PROMPT_VERSION, 'seed': 5470, 'no_flash_attn': True,
            'decoder': 'candidate_constrained_greedy',
            'scope': 'User requested full official accuracy of the fixed best checkpoint. No training, error mining, or checkpoint selection using official results.'}
    write(PLAN / 'plan.json', plan)
    return plan


def submit():
    plan = prepare()
    verify_source(plan)
    minutes = plan['maximum_gpu_seconds'] // 60
    flags = ['--nodes=1', '--ntasks=1', '--gpus=1', '--gpus-per-task=1', '--cpus-per-task=32',
             '--time=' + str(minutes), '--no-requeue', str(ROOT / 'tool_selection/scripts/perlmutter_best_official_evaluation.slurm')]
    result = subprocess.run(['sbatch', '--test-only'] + flags, cwd=ROOT, capture_output=True, text=True)
    write(PLAN / 'scheduler_preflight.json', {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
    if result.returncode:
        raise RuntimeError(result.stderr)
    with (PLAN / 'submission.json').open('x') as stream:
        json.dump({'phase': 'submitting', 'maximum_gpu_seconds': plan['maximum_gpu_seconds']}, stream)
    reply = subprocess.check_output(['sbatch', '--parsable'] + flags, cwd=ROOT, text=True).strip()
    job = reply.split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected scheduler response; inspect the receipt before retrying')
    write(PLAN / 'submission.json', {'phase': 'submitted', 'job_id': job,
          'maximum_gpu_seconds': plan['maximum_gpu_seconds'], 'git_commit': plan['git_commit']})
    print('Best-checkpoint official evaluation job ID: ' + job, flush=True)
    print('One fixed7000-step model, all1600 official examples, no training.', flush=True)
    print('One A10080GB; at most {} minutes; original plus evaluation maximum {:.3f}/9GPU-hours.'.format(
          minutes, plan['combined_maximum_gpu_seconds'] / 3600), flush=True)


def evaluation_directory(root):
    summaries = list((root / 'evaluations/filtered7000').glob('*/summary.json'))
    if len(summaries) != 1:
        raise ValueError('Expected exactly one completed official evaluation summary')
    return summaries[0].parent


def progress(root):
    counts = {}
    for path in (root / 'evaluations/filtered7000').glob('*/predictions_*.jsonl'):
        with path.open() as stream:
            counts[path.name] = sum(1 for line in stream if line.strip())
    return counts


def final_report(root, plan):
    directory = evaluation_directory(root)
    summary = read(directory / 'summary.json')
    manifest = read(directory / 'manifest.json')
    if manifest['prompt_version'] != plan['prompt_version'] or manifest['data_sha256'] != plan['data_sha256']:
        raise ValueError('Official evaluation manifest differs from the frozen protocol')
    if manifest['args']['limit'] is not None or manifest['args']['files'] != list(EVAL_FILES):
        raise ValueError('Official evaluation was limited or used different files')
    if manifest['args']['seed'] != 5470 or manifest['args']['no_flash_attn'] is not True:
        raise ValueError('Official decoding settings changed')
    rows = []
    for name in EVAL_FILES:
        records = load_eval_file(Path(plan['data_directory']), name)
        path = directory / ('predictions_' + name)
        with path.open() as stream:
            predictions = [json.loads(line) for line in stream if line.strip()]
        if len(predictions) != 200:
            raise ValueError('Incomplete official predictions: ' + name)
        for reference, prediction in zip(records, predictions):
            if prediction['id'] != reference.record_id or prediction['file'] != name or prediction['query'] != reference.query or prediction['correct_tool'] != reference.correct_tool:
                raise ValueError('Predictions/reference order differs: ' + name)
            if prediction['correct'] != (prediction['predicted_tool'] == reference.correct_tool):
                raise ValueError('Incorrect accuracy flag: ' + name)
        correct = sum(bool(row['correct']) for row in predictions)
        expected = summary['per_file'][name]
        if expected['examples'] != 200 or expected['correct'] != correct or abs(expected['accuracy'] - correct / 200) > 1e-12:
            raise ValueError('Summary disagrees with official predictions: ' + name)
        rows.append({'file': name, 'examples': 200, 'correct': correct, 'accuracy_percent': correct / 2})
    groups = []
    for label, prefix in (('anonymous', 'random_anonymous_'), ('hard_named', 'hard_named_'), ('overall', '')):
        selected = [row for row in rows if row['file'].startswith(prefix)]
        examples = sum(row['examples'] for row in selected)
        correct = sum(row['correct'] for row in selected)
        groups.append({'category': label, 'examples': examples, 'correct': correct, 'accuracy_percent': 100 * correct / examples})
    return {'scope': plan['scope'], 'selected_total_tool_updates': 7000, 'training': False,
            'official_evaluation': True, 'checkpoint_sha256': plan['checkpoint_sha256'], 'records': 1600,
            'per_file': rows, 'categories': groups, 'original_gpu_seconds': plan['original_gpu_seconds'],
            'combined_maximum_gpu_seconds': plan['combined_maximum_gpu_seconds'],
            'evaluation_seconds_elapsed': time.time() - float(os.environ['BEST_EVAL_STARTED_AT']),
            'caveat': 'One official measurement of a checkpoint fixed beforehand using validation. The same base questions recur across the eight catalog variants; 1600 cases are not 1600 independent queries.'}


def preserve(root):
    destination = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-best-official-evaluation') / root.name
    temporary = destination.with_name(destination.name + '.partial')
    if temporary.exists() or destination.exists():
        raise ValueError('Shared official-results destination exists; refusing overwrite')
    temporary.mkdir(parents=True)
    files = {}
    for source in sorted(root.rglob('*')):
        if source.is_file() and source.suffix in ('.json', '.jsonl', '.txt'):
            name = str(source.relative_to(root))
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            checksum = sha256(source)
            if sha256(target) != checksum:
                raise ValueError('Official results backup hash mismatch: ' + name)
            files[name] = {'sha256': checksum, 'bytes': target.stat().st_size}
    write(temporary / 'backup_manifest.json', {'files': files, 'checkpoint_backup': str(RECOVERY), 'training': False})
    temporary.rename(destination)
    return destination


def run():
    plan = read(PLAN / 'plan.json')
    verify_source(plan)
    verify_inputs(plan)
    root = job_root()
    root.mkdir(parents=True, exist_ok=True)
    write(root / 'plan.json', plan)
    status(phase='staging_checkpoint', completed=0, total=1600)
    deadline = float(os.environ['BEST_EVAL_STARTED_AT']) + plan['maximum_gpu_seconds'] - 10 * 60
    error = None
    try:
        with tempfile.TemporaryDirectory(prefix='tool-lora-official-') as temporary:
            local = Path(temporary) / 'pytorch_model.bin'
            shutil.copyfile(plan['checkpoint'], local)
            if sha256(local) != plan['checkpoint_sha256']:
                raise ValueError('Node-local copy differs from the verified checkpoint')
            environment = dict(os.environ, BEST_EVAL_LOCAL_WEIGHTS=str(local))
            status(phase='official_evaluation')
            with (root / 'worker.txt').open('w') as log:
                child = subprocess.Popen([sys.executable, '-u', '-X', 'faulthandler', '-m',
                        'tool_selection.best_official_evaluation', 'worker'], cwd=ROOT, env=environment,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                while True:
                    try:
                        code = child.wait(timeout=max(.1, min(10, deadline - time.time())))
                        break
                    except subprocess.TimeoutExpired:
                        counts = progress(root)
                        status(phase='official_evaluation', completed=sum(counts.values()), total=1600, prediction_counts=counts)
                        if time.time() >= deadline:
                            os.killpg(child.pid, signal.SIGTERM)
                            try:
                                child.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                                child.wait()
                            raise RuntimeError('Official evaluation deadline reached; partial predictions preserved')
            if code:
                raise RuntimeError('Official worker exited {}; negative codes are signals. See worker.txt.'.format(code))
            report = final_report(root, plan)
            write(root / 'report.json', report)
            status(phase='evaluation_complete', completed=1600, total=1600, categories=report['categories'])
    except BaseException as exception:
        error = exception
        status(phase='failed', reason=str(exception))
    shared = preserve(root)
    status(phase='failed' if error else 'complete', shared_results=str(shared), finished_at_unix=time.time())
    shutil.copy2(root / 'status.json', shared / 'status.json')
    manifest = read(shared / 'backup_manifest.json')
    manifest['files']['status.json'] = {'sha256': sha256(shared / 'status.json'), 'bytes': (shared / 'status.json').stat().st_size}
    write(shared / 'backup_manifest.json', manifest)
    if error:
        raise error
    print('BEST_OFFICIAL_EVALUATION_COMPLETE shared_results=' + str(shared), flush=True)
    print(json.dumps(read(root / 'report.json'), indent=2), flush=True)


def worker():
    plan = read(PLAN / 'plan.json')
    local = Path(os.environ['BEST_EVAL_LOCAL_WEIGHTS'])
    if sha256(local) != plan['checkpoint_sha256']:
        raise ValueError('Staged checkpoint hash changed')
    from tool_selection import eval_adapter
    sys.argv = ['eval_adapter'] + evaluation_arguments(plan, local, job_root() / 'evaluations')
    eval_adapter.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('submit', 'run', 'worker'))
    args = parser.parse_args()
    if args.command == 'submit':
        submit()
    elif args.command == 'run':
        run()
    else:
        try:
            worker()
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
