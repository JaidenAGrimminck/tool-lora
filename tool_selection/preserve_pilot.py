"""Validate, summarize and preserve a completed pilot without allocating a GPU.

The checkpoint (including optimizer state) is copied separately to project storage.
The small results.tar.gz contains predictions, provenance and reports, not weights.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import tarfile

from tool_selection.jamal_data import EVAL_FILES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STORAGE = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-query-only-pilot')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def read_run(summary_file):
    summary = json.loads(summary_file.read_text())
    manifest = json.loads((summary_file.parent / 'manifest.json').read_text())
    predictions = {}
    for name in EVAL_FILES:
        path = summary_file.parent / ('predictions_' + name)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != 200 or len({row['id'] for row in rows}) != 200:
            raise ValueError('Expected 200 unique predictions: ' + name)
        for row in rows:
            if row['file'] != name or row['id'] in predictions:
                raise ValueError('Prediction file/ID mismatch')
            if row['correct'] != (row['predicted_tool'] == row['correct_tool']):
                raise ValueError('Stored correctness disagrees with prediction: ' + row['id'])
            predictions[row['id']] = row
        stats = summary['per_file'][name]
        count = sum(row['correct'] for row in rows)
        if stats['examples'] != 200 or stats['correct'] != count:
            raise ValueError('Summary disagrees with raw predictions: ' + name)
        if abs(stats['accuracy'] - count / 200) > 1e-9:
            raise ValueError('Summary accuracy disagrees with counts: ' + name)
    return summary, manifest, predictions


def comparison(jimmy_summary, pilot_summary):
    before, before_manifest, baseline = read_run(jimmy_summary)
    after, after_manifest, pilot = read_run(pilot_summary)
    for key in ('prompt_version', 'base_model', 'data_sha256', 'git_commit'):
        if before_manifest[key] != after_manifest[key]:
            raise ValueError('Evaluation manifests differ in ' + key)
    if before_manifest['prompt_version'] != 'adapter_query_only_v1':
        raise ValueError('This report requires question-only evaluation')
    for key in ('seed', 'files', 'limit', 'no_flash_attn'):
        if before_manifest['args'][key] != after_manifest['args'][key]:
            raise ValueError('Evaluation settings differ in ' + key)
    if set(baseline) != set(pilot):
        raise ValueError('Different evaluation record IDs')
    rows, clusters = [], defaultdict(list)
    improved = regressed = 0
    for name in EVAL_FILES:
        selected = [record for record in baseline.values() if record['file'] == name]
        b = sum(record['correct'] for record in selected)
        p = sum(pilot[record['id']]['correct'] for record in selected)
        up = down = 0
        for record in selected:
            other = pilot[record['id']]
            if record['query'] != other['query'] or record['correct_tool'] != other['correct_tool']:
                raise ValueError('Query or reference label differs: ' + record['id'])
            change = int(other['correct']) - int(record['correct'])
            up += change == 1
            down += change == -1
            clusters[record['query']].append(change)
        improved += up
        regressed += down
        rows.append({'file': name, 'examples': 200, 'jimmy_correct': b, 'pilot_correct': p,
                     'jimmy_accuracy_percent': b / 2, 'pilot_accuracy_percent': p / 2,
                     'change_percentage_points': (p - b) / 2,
                     'newly_correct': up, 'newly_wrong': down})
    b = sum(row['jimmy_correct'] for row in rows)
    p = sum(row['pilot_correct'] for row in rows)
    # The same queries recur across catalog variants: resample whole query clusters.
    rng = random.Random(5470)
    groups = [(sum(values), len(values)) for values in clusters.values()]
    bootstrap = []
    for _ in range(2000):
        sample = rng.choices(groups, k=len(groups))
        bootstrap.append(100 * sum(item[0] for item in sample) / sum(item[1] for item in sample))
    bootstrap.sort()
    return {'per_file': rows, 'examples': 1600, 'unique_query_clusters': len(groups),
            'jimmy_correct': b, 'pilot_correct': p,
            'jimmy_accuracy_percent': b / 16, 'pilot_accuracy_percent': p / 16,
            'change_percentage_points': (p - b) / 16,
            'newly_correct': improved, 'newly_wrong': regressed,
            'exploratory_cluster_bootstrap_95_percent_interval_pp': [bootstrap[49], bootstrap[1949]],
            'bootstrap_seed': 5470, 'bootstrap_replicates': 2000,
            'evaluation_prompt_version': before_manifest['prompt_version'],
            'evaluation_git_commit': before_manifest['git_commit'],
            'caveat': 'Single pilot; prompts and preprocessing/packing changed. Equal optimizer steps do not imply equal example exposure. Bootstrap interval is exploratory.'}


def text_report(report):
    lines = ['Question-only pilot: job ' + report['job_id'],
             'Matched optimizer step: ' + str(report['comparison_step']),
             '{:<37} {:>8} {:>8} {:>9}'.format('File', 'Jimmy %', 'Pilot %', 'Change pp')]
    for row in report['per_file']:
        lines.append('{:<37} {:>8.2f} {:>8.2f} {:>+9.2f}'.format(
            row['file'], row['jimmy_accuracy_percent'], row['pilot_accuracy_percent'], row['change_percentage_points']))
    lines += ['Overall: Jimmy {}/1600 ({:.3f}%), pilot {}/1600 ({:.3f}%), change {:+.3f} pp'.format(
        report['jimmy_correct'], report['jimmy_accuracy_percent'], report['pilot_correct'],
        report['pilot_accuracy_percent'], report['change_percentage_points']),
        'Newly correct: {}; newly wrong: {}'.format(report['newly_correct'], report['newly_wrong']),
        'Exploratory 95% query-cluster bootstrap interval: [{:+.2f}, {:+.2f}] pp ({} query clusters)'.format(
            *report['exploratory_cluster_bootstrap_95_percent_interval_pp'], report['unique_query_clusters']),
        report['caveat']]
    return '\n'.join(lines) + '\n'


def accounting():
    result = subprocess.run(['sacct', '-X', '-n', '-P', '-j', '62527960,62534225', '-S', '2026-12-01',
                             '--format=JobIDRaw,User,State%30,ElapsedRaw,AllocTRES%200,Start,End,ExitCode'],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    return {'returncode': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}


def copy_verified(source, target, records):
    if not source.is_file() or source.is_symlink():
        raise ValueError('Expected a regular source file: ' + str(source))
    source_digest = digest(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or digest(target) != source_digest:
        pending = target.with_name(target.name + '.partial')
        shutil.copy2(source, pending)
        if digest(pending) != source_digest:
            raise ValueError('Copy failed checksum verification: ' + str(source))
        pending.replace(target)
    records.append({'source': str(source), 'preserved': str(target),
                    'bytes': source.stat().st_size, 'sha256': source_digest})


def preserve(job, storage, preserve_checkpoint):
    job_root = ROOT / 'pilot_outputs' / ('job-' + job)
    state = json.loads((job_root / 'status.json').read_text())
    if state.get('phase') != 'complete':
        raise ValueError('Pilot comparison has not completed')
    report = comparison(Path(state['results']['jimmy']['summary_file']),
                        Path(state['results']['query_only_pilot']['summary_file']))
    for name, key in (('jimmy', 'jimmy_correct'), ('query_only_pilot', 'pilot_correct')):
        if state['results'][name]['correct'] != report[key]:
            raise ValueError('Pilot status disagrees with predictions')
    report.update(job_id=job, comparison_step=state['comparison_step'],
                  created_at_utc=datetime.now(timezone.utc).isoformat(),
                  monitor_gpu_hours_including_failed_attempt=state['gpu_hours_elapsed'],
                  original_checkpoint_epoch=state.get('original_checkpoint_epoch'),
                  pilot_checkpoint_epoch=state.get('pilot_checkpoint_epoch'))
    destination = storage / ('job-' + job)
    ready = destination / 'preservation_manifest.json'
    if ready.exists():
        print((destination / 'results/comparison_report.txt').read_text())
        print('Already preserved: ' + str(destination))
        return
    results = destination / 'results'
    results.mkdir(parents=True, exist_ok=True)
    (results / 'comparison_report.json').write_text(json.dumps(report, indent=2) + '\n')
    (results / 'comparison_report.txt').write_text(text_report(report))
    records = []
    for path in sorted((job_root / 'evaluations').rglob('*')):
        if path.is_file():
            copy_verified(path, results / 'evaluations' / path.relative_to(job_root / 'evaluations'), records)
    for name in ('status.json', 'config.yaml'):
        copy_verified(job_root / name, results / name, records)
    copy_verified(ROOT / ('qonly-pilot-' + job + '.out'), results / ('qonly-pilot-' + job + '.out'), records)
    for path in sorted((ROOT / 'tmp/query_only_pilot').glob('*.json')):
        copy_verified(path, results / 'preparation' / path.name, records)
    copy_verified(ROOT / 'tmp/query_only_pilot/config.yaml', results / 'preparation/original_pilot_config.yaml', records)
    data_summary = ROOT / 'data/raw_datasets/tool_sel_query_only_pilot_v1/summary.json'
    copy_verified(data_summary, results / 'preparation/data_summary.json', records)
    run = Path(state['output_dir'])
    if not run.resolve().is_relative_to((ROOT / 'train_outputs').resolve()):
        raise ValueError('Training output is outside this isolated checkout')
    for name in ('args.yaml', 'cli_args.yaml', 'debug.log'):
        copy_verified(run / name, results / 'training_metadata' / name, records)
    pilot_checkpoint = Path(state['pilot_checkpoint'])
    if not pilot_checkpoint.parent.resolve().is_relative_to(run.resolve()):
        raise ValueError('Pilot checkpoint is outside this training run')
    copy_verified(pilot_checkpoint.parent / 'trainer_state.json', results / 'training_metadata/pilot_trainer_state.json', records)
    original = Path(state['original_checkpoint'])
    copy_verified(original.parent / 'trainer_state.json', results / 'training_metadata/jimmy_trainer_state.json', records)
    for name in ('args.yaml', 'cli_args.yaml'):
        if (original.parent.parent / name).is_file():
            copy_verified(original.parent.parent / name, results / 'training_metadata' / ('jimmy_' + name), records)
    for source in (ROOT / 'qonly-pilot-62527960.out', ROOT / 'pilot_outputs/job-62527960/status.json'):
        if source.is_file():
            copy_verified(source, results / 'failed_attempt' / source.name, records)
    if preserve_checkpoint:
        print('Preserving the selected checkpoint separately from the small results archive...', flush=True)
        for path in sorted(pilot_checkpoint.parent.iterdir()):
            if path.is_file():
                copy_verified(path, destination / pilot_checkpoint.parent.name / path.name, records)
    try:
        account = accounting()
    except (OSError, subprocess.TimeoutExpired) as exc:
        account = {'error': str(exc)}
    (results / 'slurm_accounting.json').write_text(json.dumps(account, indent=2) + '\n')
    commit = state['runtime_git_commit']
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('Invalid recorded source commit')
    subprocess.run(['git', 'archive', '--format=tar.gz', '--output=' + str(results / 'training_source.tar.gz'), commit], cwd=ROOT, check=True)
    (results / 'source_versions.json').write_text(json.dumps({'training': commit,
        'evaluation': report['evaluation_git_commit'],
        'reporter': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}, indent=2) + '\n')
    (results / 'preserved_files.json').write_text(json.dumps(records, indent=2) + '\n')
    archive = destination / 'results.tar.gz'
    pending_archive = destination / 'results.tar.gz.partial'
    with tarfile.open(pending_archive, 'w:gz') as tar:
        tar.add(results, arcname='results')
    pending_archive.replace(archive)
    ready.write_text(json.dumps({'job_id': job, 'archive': str(archive), 'archive_sha256': digest(archive),
        'checkpoint_preserved': preserve_checkpoint,
        'reference_checkpoint': {'path': str(original), 'sha256': digest(original), 'bytes': original.stat().st_size},
        'files': records}, indent=2) + '\n')
    print(text_report(report))
    print('Preserved directory: ' + str(destination))
    print('Small downloadable archive: ' + str(archive))
    print('No GPU job was submitted.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', default='62534225')
    parser.add_argument('--storage', type=Path, default=DEFAULT_STORAGE)
    parser.add_argument('--preserve-checkpoint', action='store_true')
    args = parser.parse_args()
    if not args.job.isdigit():
        parser.error('Expected a numeric job ID')
    preserve(args.job, args.storage, args.preserve_checkpoint)


if __name__ == '__main__':
    main()
