"""Refine the verified single-call proxy without rereading raw source datasets."""
from collections import Counter, defaultdict
import json
import hashlib
from pathlib import Path
import random
import re
import shutil
import unicodedata
import uuid

from tool_selection import single_call_data as data
from tool_selection.query_only_pilot import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'tool_sel_single_call_accuracy_v2'
CONTROL = 'tool_sel_single_call_random_control_v2'
DIAGNOSTIC = 'tool_sel_single_call_diagnostic_v2'
CHECKPOINT_SHA256 = '1717b6f33db5ec7d69374b34ce93a5cec666e9fc7960c19e82ae09552d27229a'
REVIEW = ROOT / 'tool_selection/configs/single_call_diagnostic_review.json'
ACTION = r'(?:check|get|fetch|retrieve|find|search|create|send|book|calculate|identify|use|generate|list|analy[sz]e|compile|verify|recommend|see|look)\b'
ORDERED = re.compile(r'\b(?:first|start by|begin by)\b.{0,80}\b' + ACTION + r'.*?\b(?:then|next|finally|after that)\b.{0,120}\b' + ACTION, re.I | re.S)


def reason(row):
    label = row['original_label'].casefold()
    # Specific generic internal reasoning/logging operations; ordinary external
    # APIs such as listReasoningModels are not excluded by a substring match.
    if re.search(r'(?:^|[-_.])think$', label) or label in ('sequentialthinking', 'sequential_thinking', 'sequential-thinking'):
        return 'generic_thinking_positive'
    query = row['prompts'][0].split('\n\nUser request: ', 1)[-1]
    query = unicodedata.normalize('NFKC', query).replace('’', "'").replace('‘', "'")
    query = re.sub(r'[*`]', '', query)
    if ORDERED.search(query):
        return 'explicit_ordered_workflow_v2'
    return 'kept'


def prepare():
    import pyarrow.parquet as pq
    old_path = ROOT / 'tmp/single_call_accuracy/manifest.json'
    old = json.loads(old_path.read_text())
    if not old['ready_for_sample_review']:
        raise ValueError('Original source-verified preparation did not pass coverage checks')
    data.verify_prepared(old, ROOT)
    output = ROOT / 'tmp/single_call_accuracy_v2'
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['parent_preparation_sha256'] != sha256(old_path):
            raise ValueError('Parent preparation changed')
        data.verify_prepared(manifest, ROOT)
        return output
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'publication_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        data.publish(Path(plan['staging_directory']), plan['report'], ROOT)
        write_json(manifest_path, plan['report'])
        return output
    raw = ROOT / 'data/raw_datasets'
    staging = raw / ('.single_call_v2_build_' + uuid.uuid4().hex[:12])
    for version in (VERSION, CONTROL, DIAGNOSTIC):
        if (raw / version).exists():
            raise ValueError('Refusing to overwrite ' + version)
        (staging / version).mkdir(parents=True, exist_ok=False)
    review = json.loads(REVIEW.read_text())
    if sha256(ROOT / 'tmp/single_call_accuracy/diagnostic_samples.jsonl') != review['source_diagnostic_samples_sha256']:
        raise ValueError('Reviewed source sample changed')
    selected = {(r['source'], r['uid']): r for r in review['examples']}
    diagnostic_rows, filters, strata = [], {}, {}
    for split in ('train', 'val'):
        source = raw / data.VERSION / (split + '.parquet')
        counts, kept_groups = Counter(), Counter()
        def filtered():
            for row in data.parent_rows(source):
                outcome = reason(row)
                counts[outcome] += 1
                if outcome != 'kept':
                    continue
                kept_groups[data.stratum(row)] += 1
                key = (row['source'], row['uid'])
                if split == 'train' and key in selected:
                    expected = selected[key]
                    if (hashlib.sha256(row['context'].encode()).hexdigest() != expected['context_sha256'] or
                        hashlib.sha256(row['prompts'][0].encode()).hexdigest() != expected['prompt_sha256'] or
                        row['responses'][0] != expected['response']):
                        raise ValueError('Reviewed diagnostic example changed: ' + str(key))
                    diagnostic_rows.append(row)
                yield row
        schema = pq.ParquetFile(source).schema_arrow
        data.write_rows(staging / VERSION / (split + '.parquet'), filtered(), schema)
        filters[split], strata[split] = dict(counts), dict(kept_groups)
    if len(diagnostic_rows) != 32 or len(selected) != 32:
        raise ValueError('Not all 32 reviewed diagnostic examples survived refinement')
    control_path = raw / data.CONTROL_VERSION / 'train.parquet'
    groups = defaultdict(list)
    for i, row in enumerate(data.parent_rows(control_path, ['source','num_tools','anonymous','hard_distractors'])):
        groups[data.stratum(row)].append(i)
    indices = data.matched_indices(groups, strata['train'], 5470)
    schema = pq.ParquetFile(control_path).schema_arrow
    n_control = data.write_rows(staging / CONTROL / 'train.parquet',
        (row for i, row in enumerate(data.parent_rows(control_path)) if i in indices), schema)
    assert n_control == filters['train']['kept']
    shutil.copy2(staging / VERSION / 'val.parquet', staging / CONTROL / 'val.parquet')
    data.write_rows(staging / DIAGNOSTIC / 'train.parquet', iter(diagnostic_rows), schema)
    info = {}
    for version in (VERSION, CONTROL, DIAGNOSTIC):
        info[version] = {p.stem: {'rows': pq.ParquetFile(p).metadata.num_rows, 'sha256': sha256(p)}
                         for p in (staging / version).glob('*.parquet')}
    missing = {}
    for split in ('train','val'):
        counts = Counter()
        for group, n in strata[split].items():
            _, size, anonymous, _ = group.split('|')
            counts[(int(size),int(anonymous))] += n
        missing[split] = [str((size,anonymous)) for size in (4,8,16,24) for anonymous in (0,1)
                          if counts[(size,anonymous)] < (16 if split == 'val' else 4)]
    if any(missing.values()) or filters['train']['kept'] < 64:
        raise ValueError('Refined dataset lacks required coverage: ' + str(missing))
    report = {'version': VERSION, 'parent_preparation_sha256': sha256(old_path),
        'parent_preparation_commit': old['git_commit'], 'datasets': info,
        'additional_filters': filters, 'retained_strata': strata,
        'starting_checkpoint': old['starting_checkpoint'], 'starting_checkpoint_sha256': CHECKPOINT_SHA256,
        'inherited_training_steps': 3500, 'new_experiment_gpu_hours_maximum': 8,
        'review_sha256': sha256(REVIEW), 'diagnostic_count': 32,
        'ready': True, 'gpu_submitted': False,
        'limitations': old['limitations'] + ['Further excludes named generic thinking positives and conservatively screened explicit ordered workflows; not a guarantee of single-intent labels.']}
    for version in info:
        write_json(staging / version / 'preparation.json', report)
    with (output / 'reviewed_diagnostic.jsonl').open('w') as stream:
        for row in diagnostic_rows:
            stream.write(json.dumps(row,ensure_ascii=False) + '\n')
    write_json(plan_path, {'staging_directory': str(staging), 'report': report})
    data.publish(staging, report, ROOT)
    write_json(manifest_path, report)
    print('Refined candidate: {} train / {} val; control: {}; reviewed diagnostic: 32.'.format(
        filters['train']['kept'], filters['val']['kept'], n_control), flush=True)
    return output


if __name__ == '__main__':
    prepare()
