"""Prepare a separate, source-verified single-call accuracy experiment on CPU.

Read original tool_sel_v1 and cached raw conversations; never modify either.
The candidate excludes multi-call source conversations, explicit sequential
workflow prompts, and answer options with indistinguishable non-name definitions.
Exactly one recorded call is a proxy, not proof of a single unambiguous intent.
An equal-size random control matches source/size/anonymity/distractor strata.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tarfile

from tool_selection.query_only_pilot import sha256, strip_names, write_json

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'tool_sel_single_call_accuracy_v1'
CONTROL_VERSION = 'tool_sel_single_call_random_control_v1'
DIAGNOSTIC_VERSION = 'tool_sel_single_call_diagnostic_v1'
PARENT_HASHES = {
    'train': '414bd4ed10cfe167cd09c747b6e5f7ef3cce7dbbaacc797efa66ae99ff3a3dd2',
    'val': 'ca5b1db2cd9ee23e045450ec547eea848adca5a106c5386783618c8b06b5c1d0',
}
START_CHECKPOINT = Path('/global/cfs/cdirs/m4999/farhan-data/farhan-query-only-pilot/job-62534225/checkpoint-3500/pytorch_model.bin')
PROMPT_MARKER = '\n\nUser request: '
# Deliberately excludes "and"/"also" and physical sequences such as "then
# accelerates": these can describe one operation. Still only a screening rule.
ACTION = r'(?:check|get|fetch|retrieve|find|search|create|send|book|calculate|identify|use|generate|list|analy[sz]e|compile|verify|recommend)\b'
WORKFLOW = re.compile(r'\b(?:first|start by|begin by)\s*,?\s*' + ACTION + r'.*?\b(?:then|next|finally|after that)\s*,?\s*' + ACTION, re.I | re.S)


def query_hash(query):
    return hashlib.sha256(query.strip().encode()).hexdigest()


def decode(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return ast.literal_eval(value)


@dataclass(frozen=True)
class SourceRecord:
    query_sha256: str
    first_label: str
    call_count: int
    users_before_first_call: int
    explicit_workflow: bool


def inspect_source(row, source):
    """Count calls across the ENTIRE stored conversation, including repeats."""
    messages = decode(row.get('messages'))
    if not isinstance(messages, list) or not messages or messages[0].get('role') != 'user':
        raise ValueError('Expected a leading user message')
    query = messages[0].get('content')
    if not isinstance(query, str) or not query.strip():
        raise ValueError('Missing source question')
    names, users, before = [], 0, None
    for message in messages:
        role = message.get('role')
        if role == 'user':
            users += 1
        calls = decode(message.get('tool_calls')) if message.get('tool_calls') else []
        if not isinstance(calls, list):
            raise ValueError('Unexpected tool_calls representation')
        for call in calls:
            name = call.get('function', {}).get('name') if isinstance(call, dict) else None
            if not isinstance(name, str) or not name:
                raise ValueError('Unparseable function call')
            if before is None:
                before = users
            names.append(name)
        if source == 'toucan' and role == 'tool_call':
            call = decode(message.get('content'))
            if not isinstance(call, dict) or not isinstance(call.get('name'), str):
                raise ValueError('Unparseable Toucan call')
            if calls:
                raise ValueError('Ambiguous duplicate call representations')
            if before is None:
                before = users
            names.append(call['name'])
    if not names:
        raise ValueError('No recorded function calls')
    return SourceRecord(query_hash(query), names[0], len(names), before or 0,
                        bool(WORKFLOW.search(query)))


def stratum(row):
    return '{}|{}|{}|{}'.format(row['source'], int(row['num_tools']),
                               int(bool(row['anonymous'])), int(bool(row['hard_distractors'])))


def filter_reason(row, record):
    if record.call_count != 1:
        return 'multiple_source_calls'
    if record.users_before_first_call != 1:
        return 'source_call_after_followup'
    if record.explicit_workflow:
        return 'explicit_sequential_workflow'
    functions = [json.loads(line)['function'] for line in row['context'].splitlines() if line.strip()]
    answer = row['responses'][0]
    selected = [fn for fn in functions if fn['name'] == answer]
    if len(selected) != 1:
        raise ValueError('Answer missing or ambiguous in parent catalog')
    signature = lambda fn: json.dumps({k: v for k, v in fn.items() if k != 'name'}, sort_keys=True)
    if any(fn['name'] != answer and signature(fn) == signature(selected[0]) for fn in functions):
        return 'indistinguishable_answer_option'
    return 'kept'


def question_only(row):
    if len(row['prompts']) != 1 or len(row['responses']) != 1:
        raise ValueError('Expected exactly one prepared question/answer pair')
    return dict(row, prompts=[strip_names(row['prompts'][0], row['context'], row['responses'][0])])


def parent_rows(path, columns=None):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=columns):
        yield from batch.to_pylist()


def load_sources(source, override):
    if not override and (os.environ.get('HF_DATASETS_OFFLINE') != '1' or os.environ.get('HF_HUB_OFFLINE') != '1'):
        raise ValueError('Set HF_DATASETS_OFFLINE=1 and HF_HUB_OFFLINE=1; preparation requires cached sources, not network downloads')
    from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
    if override:
        path = Path(override)
        if path.is_dir():
            ds = load_from_disk(str(path))
            if isinstance(ds, DatasetDict):
                ds = ds['tool_calling' if source == 'nemotron' else 'train']
        elif path.suffix == '.parquet':
            ds = Dataset.from_parquet(str(path))
        else:
            ds = load_dataset('json', data_files=str(path), split='train')
    else:
        # The original build may have used either HF_HOME or the default user
        # cache. Both attempts remain offline and are checked against parent IDs.
        caches = [None]
        legacy = Path.home() / '.cache/huggingface/datasets'
        if legacy.is_dir():
            caches.append(str(legacy))
        errors = []
        for cache in caches:
            try:
                if source == 'nemotron':
                    ds = load_dataset('nvidia/Nemotron-Post-Training-Dataset-v1', split='tool_calling', cache_dir=cache)
                else:
                    ds = load_dataset('Agent-Ark/Toucan-1.5M', 'SFT', split='train', cache_dir=cache)
                break
            except Exception as error:
                errors.append(str(error))
        else:
            raise RuntimeError('Could not read cached raw {} source; no GPU submitted. Local source overrides are supported. Loader errors: {}'.format(source, errors))
    return ds


def matched_indices(groups, kept_counts, seed):
    rng = random.Random(seed)
    selected = set()
    for key, count in sorted(kept_counts.items()):
        if count > len(groups[key]):
            raise ValueError('Control stratum is too small')
        selected.update(rng.sample(groups[key], count))
    return selected


def write_rows(path, rows, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq
    count, chunk = 0, []
    with pq.ParquetWriter(path, schema, compression='zstd') as writer:
        for row in rows:
            chunk.append(row)
            if len(chunk) == 128:
                writer.write_table(pa.Table.from_pylist(chunk, schema=schema))
                count += len(chunk)
                chunk = []
        if chunk:
            writer.write_table(pa.Table.from_pylist(chunk, schema=schema))
            count += len(chunk)
    return count


def verify_prepared(manifest, root=None):
    root = ROOT if root is None else root
    for name, dataset in manifest['datasets'].items():
        for split, item in dataset.items():
            path = root / 'data/raw_datasets' / name / (split + '.parquet')
            if sha256(path) != item['sha256']:
                raise ValueError('Prepared dataset changed: ' + str(path))


def publish(staging, report, root):
    """Idempotently finish a previously verified, possibly interrupted build."""
    locations = {}
    for version, files in report['datasets'].items():
        target = root / 'data/raw_datasets' / version
        staged = staging / version
        if target.exists() and staged.exists():
            raise ValueError('Both published and staged dataset exist: ' + version)
        location = target if target.exists() else staged
        for split, item in files.items():
            if sha256(location / (split + '.parquet')) != item['sha256']:
                raise ValueError('Publication checksum mismatch: ' + version)
        locations[version] = (location, target)
    # All files verified before the first rename. A saved plan supports recovery.
    for location, target in locations.values():
        if location != target:
            location.rename(target)


def prepare(args):
    import pyarrow.parquet as pq
    parent = args.parent
    output = ROOT / 'tmp/single_call_accuracy'
    manifest_path = output / 'manifest.json'
    if manifest_path.is_file():
        verify_prepared(json.loads(manifest_path.read_text()))
        print('Existing preparation verified. No GPU submitted.', file=sys.stderr)
        return output
    for split, expected in PARENT_HASHES.items():
        if sha256(parent / (split + '.parquet')) != expected:
            raise ValueError('Parent v1 checksum mismatch: ' + split)
    publication = output / 'publication_plan.json'
    if publication.is_file():
        plan = json.loads(publication.read_text())
        publish(Path(plan['staging_directory']), plan['report'], ROOT)
        write_json(manifest_path, plan['report'])
        print('Recovered verified interrupted publication. No GPU submitted.', file=sys.stderr)
        return output
    targets, parent_groups = {}, defaultdict(list)
    for split in ('train', 'val'):
        for index, row in enumerate(parent_rows(parent / (split + '.parquet'), ['source', 'uid', 'original_label', 'prompts', 'num_tools', 'anonymous', 'hard_distractors'])):
            key = (row['source'], str(row['uid']))
            query = row['prompts'][0].split(PROMPT_MARKER, 1)
            if len(query) != 2:
                raise ValueError('Unexpected parent prompt')
            target = (query_hash(query[1]), row['original_label'])
            if key in targets and targets[key] != target:
                raise ValueError('Conflicting parent source ID: ' + str(key))
            targets[key] = target
            if split == 'train':
                parent_groups[stratum(row)].append(index)
    records, source_metadata = {}, {}
    for source in ('nemotron', 'toucan'):
        print('Reading cached raw ' + source + ' conversations serially; no GPU.', file=sys.stderr, flush=True)
        ds = load_sources(source, getattr(args, source + '_source'))
        scanned = 0
        view = ds.select_columns(['uuid', 'messages']) if hasattr(ds, 'select_columns') else ds
        for row in view:
            scanned += 1
            if scanned % 25000 == 0:
                print('{}: scanned {} source conversations'.format(source, scanned), file=sys.stderr, flush=True)
            key = (source, str(row.get('uuid')))
            if key not in targets:
                continue
            record = inspect_source(row, source)
            if (record.query_sha256, record.first_label) != targets[key]:
                raise ValueError('Cached source question/answer differs from parent: ' + str(key))
            if key in records and records[key] != record:
                raise ValueError('Conflicting raw source ID: ' + str(key))
            records[key] = record
        source_metadata[source] = {'rows_scanned': scanned, 'fingerprint': getattr(ds, '_fingerprint', None),
                                   'cache_files': getattr(ds, 'cache_files', []),
                                   'override': getattr(args, source + '_source')}
    missing = set(targets) - set(records)
    if missing:
        raise ValueError('Source verification incomplete: {} parent IDs absent; examples={}'.format(len(missing), sorted(missing)[:5]))
    print('All {} parent IDs verified against source questions and first labels.'.format(len(targets)), file=sys.stderr, flush=True)
    raw = ROOT / 'data/raw_datasets'
    staging = raw / ('.single_call_build_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    for version in (VERSION, CONTROL_VERSION, DIAGNOSTIC_VERSION):
        if (raw / version).exists():
            raise ValueError('Refusing to overwrite ' + str(raw / version))
        (staging / version).mkdir(parents=True, exist_ok=False)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    stats, call_histograms, strata, samples, seen = {}, {}, {}, defaultdict(list), Counter()
    rejected = defaultdict(list)
    for split in ('train', 'val'):
        counts, calls, kept_strata = Counter(), Counter(), Counter()
        def candidate_rows():
            for row in parent_rows(parent / (split + '.parquet')):
                record = records[(row['source'], str(row['uid']))]
                calls[str(record.call_count)] += 1
                reason = filter_reason(row, record)
                counts[reason] += 1
                if reason != 'kept':
                    if len(rejected[split + '/' + reason]) < 8:
                        rejected[split + '/' + reason].append({'source': row['source'], 'uid': row['uid'],
                            'query': row['prompts'][0].split(PROMPT_MARKER, 1)[-1], 'original_label': row['original_label'],
                            'source_call_count': record.call_count})
                    continue
                changed = question_only(row)
                key = stratum(row)
                kept_strata[key] += 1
                if split == 'train':
                    seen[key] += 1
                    group = samples[key]
                    if len(group) < 4:
                        group.append(changed)
                    else:
                        index = rng.randrange(seen[key])
                        if index < 4:
                            group[index] = changed
                yield changed
        schema = pq.ParquetFile(parent / (split + '.parquet')).schema_arrow
        n = write_rows(staging / VERSION / (split + '.parquet'), candidate_rows(), schema)
        assert n == counts['kept']
        stats[split], call_histograms[split], strata[split] = dict(counts), dict(calls), dict(kept_strata)
    control_indices = matched_indices(parent_groups, strata['train'], args.seed)
    schema = pq.ParquetFile(parent / 'train.parquet').schema_arrow
    control_count = write_rows(staging / CONTROL_VERSION / 'train.parquet',
        (question_only(row) for i, row in enumerate(parent_rows(parent / 'train.parquet')) if i in control_indices), schema)
    assert control_count == stats['train'].get('kept', 0)
    # Both arms use the SAME filtered original held-out split for monitoring.
    shutil.copy2(staging / VERSION / 'val.parquet', staging / CONTROL_VERSION / 'val.parquet')
    standard = [r for key in sorted(samples) if int(key.split('|')[1]) in (4, 8, 16, 24) for r in samples[key]]
    if len(standard) > 64:
        standard = rng.sample(standard, 64)
    diagnostic_count = write_rows(staging / DIAGNOSTIC_VERSION / 'train.parquet', iter(standard), schema)
    for split, expected in PARENT_HASHES.items():
        if sha256(parent / (split + '.parquet')) != expected:
            raise ValueError('Original data changed while preparing: ' + split)
    dataset_info = {}
    for version in (VERSION, CONTROL_VERSION, DIAGNOSTIC_VERSION):
        dataset_info[version] = {}
        for path in sorted((staging / version).glob('*.parquet')):
            dataset_info[version][path.stem] = {'rows': pq.ParquetFile(path).metadata.num_rows, 'sha256': sha256(path)}
    missing_strata = {}
    for split in ('train', 'val'):
        observed = Counter()
        for key, count in strata[split].items():
            _, size, anonymous, _ = key.split('|')
            observed[(int(size), int(anonymous))] += count
        missing_strata[split] = ['{}-tools-{}'.format(size, 'anonymous' if anonymous else 'named')
                                for size in (4, 8, 16, 24) for anonymous in (0, 1)
                                if observed[(size, anonymous)] == 0]
    report = {'version': VERSION, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'parent_directory': str(parent), 'parent_sha256': PARENT_HASHES,
        'unique_parent_ids_verified': len(targets), 'sources': source_metadata,
        'filters': stats, 'source_call_count_histogram': call_histograms, 'retained_strata': strata,
        'datasets': dataset_info, 'seed': args.seed, 'prompt_version': 'adapter_query_only_v1',
        'starting_checkpoint': str(START_CHECKPOINT), 'starting_additional_training_step': 3500,
        'new_experiment_gpu_hours_maximum': 6,
        'diagnostic_examples': diagnostic_count,
        'missing_standard_size_name_strata': missing_strata,
        'ready_for_sample_review': (stats['train'].get('kept', 0) >= 64 and stats['val'].get('kept', 0) >= 32
                                   and diagnostic_count >= 32 and not any(missing_strata.values())),
        'gpu_submitted': False, 'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'limitations': ['Exactly one recorded source call does not prove a single-intent request.',
            'Explicit workflow screening is conservative and can reject valid first-step questions.',
            'Original held-out split is name-disjoint, not guaranteed schema-disjoint.',
            'The candidate and random control are independently initialized from the same existing 3500-step question-only model; their subsets may overlap.']}
    for version in (VERSION, CONTROL_VERSION, DIAGNOSTIC_VERSION):
        write_json(staging / version / 'preparation.json', report)
    write_json(output / 'source_call_index.json', {'{}:{}'.format(*key): asdict(value) for key, value in records.items()})
    write_json(output / 'rejected_samples.json', dict(rejected))
    with (output / 'retained_samples.jsonl').open('w') as stream:
        for key in sorted(samples):
            for row in samples[key]:
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    with (output / 'diagnostic_samples.jsonl').open('w') as stream:
        for row in standard:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    write_json(publication, {'staging_directory': str(staging), 'report': report})
    publish(staging, report, ROOT)
    write_json(output / 'manifest.json', report)
    print('Single-call candidate: {} train / {} val; matched control: {} train; diagnostic: {}.'.format(
        stats['train'].get('kept', 0), stats['val'].get('kept', 0), control_count, diagnostic_count), file=sys.stderr, flush=True)
    print('Original dataset unchanged. Sample review ready. No GPU submitted.', file=sys.stderr, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, default=Path('/global/cfs/cdirs/m4999/farhan-data/tool_sel_v1'))
    parser.add_argument('--nemotron-source', help='Optional local raw JSONL/parquet or saved Dataset directory')
    parser.add_argument('--toucan-source', help='Optional local raw JSONL/parquet or saved Dataset directory')
    parser.add_argument('--seed', type=int, default=5470)
    parser.add_argument('--archive-stdout', action='store_true')
    args = parser.parse_args()
    # Keep all dependency/progress output out of the binary archive stream.
    if args.archive_stdout:
        with contextlib.redirect_stdout(sys.stderr):
            output = prepare(args)
    else:
        output = prepare(args)
    if args.archive_stdout:
        # Lightweight review archive: no full parquet, model weights, or 200k-ID index.
        with tarfile.open(fileobj=sys.stdout.buffer, mode='w|gz') as archive:
            for name in ('manifest.json', 'retained_samples.jsonl', 'diagnostic_samples.jsonl', 'rejected_samples.json'):
                archive.add(output / name, arcname='single-call-review/' + name)


if __name__ == '__main__':
    main()
