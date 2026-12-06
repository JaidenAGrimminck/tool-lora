"""Fresh three-GPU-hour official evaluation of two fixed saved models; no training."""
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

from tool_selection.jamal_data import EVAL_FILES, load_checksums, load_eval_file
from tool_selection.best_official_evaluation import read, write, sha256

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'tmp/two_model_official'
MAX_SECONDS = 3 * 3600
MODELS = {
    'continued7000': {
        'backup': '/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation/job-62710694/recovery-20261206T054533168387Z',
        'relative_weights': 'checkpoints/selected/checkpoint-3500/pytorch_model.bin',
        'total_tool_training_steps': 7000,
        'selection_basis': 'Chosen before official testing using512 development rows;46.875%.'},
    'direct3000': {
        'backup': '/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained/job-62725451/recovery-20261206T092913735549Z',
        'relative_weights': 'checkpoints/checkpoint-3000/pytorch_model.bin',
        'total_tool_training_steps': 3000,
        'selection_basis': 'Fixed latest completed direct-filtered checkpoint; not claimed to be validation-best.'}}


def job_root(job=None):
    return ROOT / 'official_outputs' / ('job-' + str(job or os.environ['SLURM_JOB_ID']))


def status(**updates):
    path = job_root() / 'status.json'
    value = read(path) if path.exists() else {}
    value.update(updates)
    value.setdefault('started_at_unix', float(os.environ['TWO_OFFICIAL_STARTED_AT']))
    value['updated_at_unix'] = time.time()
    value['fresh_gpu_hours_maximum'] = 3
    write(path, value)


def verify_source(plan):
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=ROOT, text=True).strip()
    if commit != plan['git_commit'] or dirty:
        raise ValueError('Source changed since frozen official-evaluation preparation')
    if plan['maximum_gpu_seconds'] != MAX_SECONDS or plan['training'] or set(plan['models']) != set(MODELS):
        raise ValueError('Changed fresh-allocation scope/budget')


def verify_inputs(plan):
    for tag, model in plan['models'].items():
        if sha256(model['checkpoint']) != model['sha256']:
            raise ValueError('Checkpoint changed: ' + tag)
    for name, checksum in plan['data_sha256'].items():
        if sha256(Path(plan['data_directory']) / name) != checksum:
            raise ValueError('Frozen official input changed: ' + name)


def evaluation_arguments(tag, plan, local_weights, output):
    return ['--checkpoint', str(local_weights), '--experiment-id', tag, '--tag', tag,
            '--data-dir', plan['data_directory'], '--files', *EVAL_FILES,
            '--seed', '5470', '--no-flash-attn', '--output-root', str(output)]


def prepare():
    if (PLAN / 'submission.json').exists():
        raise ValueError('A submission was already attempted; inspect receipt and scheduler before retrying')
    health = read(ROOT / 'tmp/eval_runtime/health.json')
    if not health.get('healthy') or 'selected_python' not in health or health['package_probe']['returncode'] != 0:
        raise ValueError('Runtime health probe did not finish successfully')
    if Path(health['selected_python']).resolve() != Path(sys.executable).resolve():
        raise ValueError('Submission is not running with the CPU-verified interpreter')
    print('CPU preflight: verifying both saved models and the eight full official files...', flush=True)
    models = {}
    for tag, selected in MODELS.items():
        backup = Path(selected['backup'])
        manifest = read(backup / 'recovery_manifest.json')
        step_field = 'selected_total_tool_updates' if tag == 'continued7000' else 'training_steps'
        if not manifest['training_complete'] or manifest[step_field] != selected['total_tool_training_steps']:
            raise ValueError('Recovery provenance/step differs from the fixed model: ' + tag)
        weights = backup / selected['relative_weights']
        expected = manifest['files'][selected['relative_weights']]['sha256']
        if sha256(weights) != expected:
            raise ValueError('Recovered model changed: ' + tag)
        models[tag] = dict(selected, checkpoint=str(weights), sha256=expected)
    data = Path(os.environ['PSCRATCH']) / 'tool-lora-data/eval'
    checksums = load_checksums()
    for name in EVAL_FILES:
        if len(load_eval_file(data, name)) != 200:
            raise ValueError('Expected200 official records in ' + name)
    from tool_selection.adapter_prompts import ADAPTER_PROMPT_VERSION
    if ADAPTER_PROMPT_VERSION != 'adapter_query_only_v1':
        raise ValueError('Evaluation must use the original question-only prompt')
    plan = {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'models': models, 'records_per_model': 1600, 'gpus': 1, 'maximum_gpu_seconds': MAX_SECONDS,
            'allocation': 'New user-authorized allocation; independent of the stopped jobs budgets',
            'training': False, 'data_directory': str(data), 'data_sha256': {name: checksums[name] for name in EVAL_FILES},
            'prompt_version': ADAPTER_PROMPT_VERSION, 'seed': 5470, 'no_flash_attn': True,
            'decoder': 'candidate_constrained_greedy', 'runtime_health': health,
            'scope': 'Explicitly authorized full official test of two fixed checkpoints,1600 records each; no training or test-driven model selection.'}
    write(PLAN / 'plan.json', plan)
    return plan


def submit():
    plan = prepare()
    verify_source(plan)
    flags = ['--nodes=1', '--ntasks=1', '--gpus=1', '--gpus-per-task=1', '--cpus-per-task=32',
             '--time=03:00:00', '--no-requeue', str(ROOT / 'tool_selection/scripts/perlmutter_two_model_official.slurm')]
    result = subprocess.run(['sbatch', '--test-only'] + flags, cwd=ROOT, capture_output=True, text=True)
    write(PLAN / 'scheduler_preflight.json', {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
    if result.returncode:
        raise RuntimeError(result.stderr)
    with (PLAN / 'submission.json').open('x') as stream:
        json.dump({'phase': 'submitting', 'fresh_gpu_hours_maximum': 3}, stream)
    response = subprocess.check_output(['sbatch', '--parsable'] + flags, cwd=ROOT, text=True).strip()
    job = response.split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected scheduler response; inspect the receipt before retrying')
    write(PLAN / 'submission.json', {'phase': 'submitted', 'job_id': job, 'fresh_gpu_hours_maximum': 3,
          'git_commit': plan['git_commit']})
    print('Two-model official evaluation job ID: ' + job, flush=True)
    print('Fresh allocation: one A10080GB, THREE GPU-hours TOTAL for both official evaluations; no training.', flush=True)


def progress(root, tag):
    count = 0
    for path in (root / 'evaluations' / tag).glob('*/predictions_*.jsonl'):
        with path.open() as stream:
            count += sum(1 for line in stream if line.strip())
    return count


def summary_path(root, tag):
    matches = list((root / 'evaluations' / tag).glob('*/summary.json'))
    if len(matches) != 1:
        raise ValueError('Expected one complete official summary for ' + tag)
    return matches[0]


def score_model(root, tag, plan):
    from tool_selection.preserve_pilot import read_run
    path = summary_path(root, tag)
    summary, manifest, predictions = read_run(path)
    if manifest['prompt_version'] != plan['prompt_version'] or manifest['data_sha256'] != plan['data_sha256']:
        raise ValueError('Model manifest differs from frozen official inputs/protocol')
    expected_args = {'seed': 5470, 'files': list(EVAL_FILES), 'limit': None, 'no_flash_attn': True}
    if any(manifest['args'][key] != value for key, value in expected_args.items()):
        raise ValueError('Model decoding settings differ from the original full protocol')
    rows = []
    for name in EVAL_FILES:
        for reference in load_eval_file(Path(plan['data_directory']), name):
            prediction = predictions[reference.record_id]
            if prediction['query'] != reference.query or prediction['correct_tool'] != reference.correct_tool:
                raise ValueError('Official query/reference mismatch')
        item = summary['per_file'][name]
        rows.append({'file': name, 'examples': 200, 'correct': item['correct'], 'accuracy_percent': 100 * item['accuracy']})
    categories = []
    for label, prefix in (('anonymous', 'random_anonymous_'), ('hard_named', 'hard_named_'), ('overall', '')):
        group = [row for row in rows if row['file'].startswith(prefix)]
        total = sum(row['examples'] for row in group)
        correct = sum(row['correct'] for row in group)
        categories.append({'category': label, 'examples': total, 'correct': correct, 'accuracy_percent': 100 * correct / total})
    return {'model': tag, 'complete': True, 'records': 1600, 'total_tool_training_steps': plan['models'][tag]['total_tool_training_steps'],
            'selection_basis': plan['models'][tag]['selection_basis'], 'checkpoint_sha256': plan['models'][tag]['sha256'],
            'per_file': rows, 'categories': categories, 'summary': str(path)}


def compare(root):
    from tool_selection.preserve_pilot import comparison
    original = comparison(summary_path(root, 'continued7000'), summary_path(root, 'direct3000'))
    def renamed(value):
        if isinstance(value, dict):
            return {key.replace('jimmy', 'first').replace('pilot', 'second'): renamed(item) for key, item in value.items()}
        if isinstance(value, list):
            return [renamed(item) for item in value]
        return value
    report = renamed(original)
    report['caveat'] = ('Two fixed checkpoints with different training steps/histories; same official evaluator. '
                        'Exploratory paired intervals group repeated base queries; no repeated training-seed confirmation.')
    return report


def preserve(root):
    destination = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-two-model-official') / root.name
    temporary = destination.with_name(destination.name + '.partial')
    if temporary.exists() or destination.exists():
        raise ValueError('Shared evaluation destination exists; refusing overwrite')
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
                raise ValueError('Shared evaluation-results backup hash mismatch')
            files[name] = {'sha256': checksum, 'bytes': target.stat().st_size}
    write(temporary / 'backup_manifest.json', {'files': files, 'training': False})
    temporary.rename(destination)
    return destination


def run():
    plan = read(PLAN / 'plan.json')
    verify_source(plan)
    verify_inputs(plan)
    root = job_root()
    root.mkdir(parents=True, exist_ok=True)
    write(root / 'plan.json', plan)
    started = float(os.environ['TWO_OFFICIAL_STARTED_AT'])
    deadline = started + MAX_SECONDS - 10 * 60
    status(phase='starting', model_progress={tag: 0 for tag in MODELS})
    results, errors = {}, {}
    for tag in MODELS:
        try:
            if deadline - time.time() < 10 * 60:
                raise RuntimeError('Insufficient remaining time; partial results retained')
            status(phase='staging_checkpoint', current_model=tag)
            with tempfile.TemporaryDirectory(prefix='two-model-official-') as temporary:
                local = Path(temporary) / 'pytorch_model.bin'
                shutil.copyfile(plan['models'][tag]['checkpoint'], local)
                if sha256(local) != plan['models'][tag]['sha256']:
                    raise ValueError('Staged checkpoint hash mismatch')
                environment = dict(os.environ, TWO_OFFICIAL_LOCAL_WEIGHTS=str(local))
                status(phase='official_evaluation', current_model=tag)
                with (root / ('worker-' + tag + '.txt')).open('w') as log:
                    child = subprocess.Popen([sys.executable, '-u', '-X', 'faulthandler', '-m',
                            'tool_selection.two_model_official', 'evaluate', '--model', tag], cwd=ROOT,
                            env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    model_deadline = min(deadline, time.time() + 80 * 60)
                    while True:
                        try:
                            code = child.wait(timeout=max(.1, min(10, model_deadline - time.time())))
                            break
                        except subprocess.TimeoutExpired:
                            status(model_progress={name: progress(root, name) for name in MODELS})
                            if time.time() >= model_deadline:
                                os.killpg(child.pid, signal.SIGTERM)
                                try:
                                    child.wait(timeout=15)
                                except subprocess.TimeoutExpired:
                                    os.killpg(child.pid, signal.SIGKILL)
                                    child.wait()
                                raise RuntimeError('Model evaluation reached its reserved deadline')
                if code:
                    raise RuntimeError('Evaluation worker exited{}; negative codes are signals. See worker-{}.txt'.format(code, tag))
            results[tag] = score_model(root, tag, plan)
            write(root / ('accuracy-' + tag + '.json'), results[tag])
            status(model_progress={name: progress(root, name) for name in MODELS}, completed_models=list(results))
        except BaseException as error:
            errors[tag] = str(error)
            status(model_errors=errors)
            # Preserve this model's partial output and still attempt the other fixed model.
    report = {'scope': plan['scope'], 'training': False, 'fresh_gpu_hours_maximum': 3,
              'models': results, 'errors': errors, 'complete': len(results) == 2,
              'gpu_hours_elapsed': (time.time() - started) / 3600,
              'caveat': 'First model7000 updates, second3000 updates with different training histories; this does not isolate dataset or learning-rate effects. Checkpoints were fixed before official results.'}
    if len(results) == 2:
        report['comparison'] = compare(root)
    write(root / 'report.json', report)
    status(phase='backing_up', model_progress={name: progress(root, name) for name in MODELS})
    shared = preserve(root)
    status(phase='failed' if errors else 'complete', finished_at_unix=time.time(), shared_results=str(shared), results=report)
    shutil.copy2(root / 'status.json', shared / 'status.json')
    manifest = read(shared / 'backup_manifest.json')
    manifest['files']['status.json'] = {'sha256': sha256(shared / 'status.json'), 'bytes': (shared / 'status.json').stat().st_size}
    write(shared / 'backup_manifest.json', manifest)
    print(json.dumps(report, indent=2), flush=True)
    print('Shared official results: ' + str(shared), flush=True)
    if errors:
        raise RuntimeError('One or more evaluations failed; completed-model results and diagnostics preserved')
    print('TWO_MODEL_OFFICIAL_COMPLETE', flush=True)


def evaluate(tag):
    plan = read(PLAN / 'plan.json')
    verify_source(plan)
    local = Path(os.environ['TWO_OFFICIAL_LOCAL_WEIGHTS'])
    if sha256(local) != plan['models'][tag]['sha256']:
        raise ValueError('Evaluation checkpoint differs from CPU-verified model')
    from tool_selection import eval_adapter
    sys.argv = ['eval_adapter'] + evaluation_arguments(tag, plan, local, job_root() / 'evaluations')
    eval_adapter.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('submit')
    commands.add_parser('run')
    child = commands.add_parser('evaluate')
    child.add_argument('--model', choices=list(MODELS), required=True)
    args = parser.parse_args()
    if args.command == 'submit':
        submit()
    elif args.command == 'run':
        run()
    else:
        try:
            evaluate(args.model)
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
