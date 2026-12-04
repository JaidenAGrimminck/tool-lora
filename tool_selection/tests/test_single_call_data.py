import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import tool_selection.single_call_data as data

from tool_selection.single_call_data import (
    WORKFLOW, SourceRecord, filter_reason, inspect_source, matched_indices,
    question_only, query_hash, stratum,
)


def prepared(query='What is the weather?', answer='tool_b', twin=False):
    functions = [
        {'name': 'tool_a', 'description': 'Calculate a square root', 'parameters': {'type': 'object'}},
        {'name': 'tool_b', 'description': '获取当前天气', 'parameters': {'type': 'object'}},
    ]
    if twin:
        functions[0] = dict(functions[1], name='tool_a')
    return {'context': '\n'.join(json.dumps({'type': 'function', 'function': f}, ensure_ascii=False) for f in functions),
            'prompts': ['Available tools: tool_a, tool_b\n\nSelect the single tool that best handles the user request. Reply with only its exact tool name and no other text.\n\nUser request: ' + query],
            'responses': [answer], 'source': 'nemotron', 'uid': 'fixture',
            'num_tools': 2, 'anonymous': True, 'hard_distractors': False,
            'original_label': 'weather'}


def nemotron(messages=None):
    return {'uuid': 'fixture', 'messages': json.dumps(messages or [
        {'role': 'user', 'content': 'What is the weather?'},
        {'role': 'assistant', 'tool_calls': [{'function': {'name': 'weather', 'arguments': '{}'}}]},
        {'role': 'tool', 'content': 'sunny'}, {'role': 'assistant', 'content': 'It is sunny.'},
    ])}


class SingleCallTest(unittest.TestCase):
    def test_one_call_with_result_is_one(self):
        record = inspect_source(nemotron(), 'nemotron')
        self.assertEqual(record.call_count, 1)
        self.assertEqual(record.first_label, 'weather')
        self.assertEqual(record.users_before_first_call, 1)
        self.assertEqual(record.query_sha256, query_hash('What is the weather?'))

    def test_later_call_is_counted(self):
        row = nemotron()
        messages = json.loads(row['messages'])
        messages.append({'role': 'assistant', 'tool_calls': [{'function': {'name': 'weather'}}]})
        row['messages'] = messages
        self.assertEqual(inspect_source(row, 'nemotron').call_count, 2)

    def test_parallel_calls_count_as_two(self):
        row = nemotron()
        messages = json.loads(row['messages'])
        messages[1]['tool_calls'].append({'function': {'name': 'forecast'}})
        row['messages'] = messages
        self.assertEqual(inspect_source(row, 'nemotron').call_count, 2)

    def test_followup_is_recorded(self):
        messages = [{'role': 'user', 'content': 'weather?'},
                    {'role': 'assistant', 'content': 'Where?'},
                    {'role': 'user', 'content': 'London'},
                    {'role': 'assistant', 'tool_calls': [{'function': {'name': 'weather'}}]}]
        self.assertEqual(inspect_source(nemotron(messages), 'nemotron').users_before_first_call, 2)

    def test_toucan_literal_and_later_calls(self):
        row = {'messages': [{'role': 'user', 'content': 'weather?'},
                            {'role': 'tool_call', 'content': "{'name': 'weather', 'arguments': {'live': True}}"},
                            {'role': 'tool_response', 'content': 'sunny'}]}
        self.assertEqual(inspect_source(row, 'toucan').call_count, 1)
        row['messages'].append({'role': 'tool_call', 'content': '{"name":"forecast"}'})
        self.assertEqual(inspect_source(row, 'toucan').call_count, 2)

    def test_unknown_or_empty_calls_fail_closed(self):
        for messages in [[{'role': 'user', 'content': 'weather?'}],
                         [{'role': 'user', 'content': 'weather?'}, {'role': 'assistant', 'tool_calls': [{'bad': True}]}]]:
            with self.assertRaises(ValueError):
                inspect_source(nemotron(messages), 'nemotron')

    def test_ambiguous_duplicate_toucan_representation_rejected(self):
        row = {'messages': [{'role': 'user', 'content': 'weather?'},
               {'role': 'tool_call', 'content': '{"name":"weather"}', 'tool_calls': [{'function': {'name': 'weather'}}]}]}
        with self.assertRaises(ValueError):
            inspect_source(row, 'toucan')

    def test_multiple_source_calls_are_excluded(self):
        self.assertEqual(filter_reason(prepared(), SourceRecord('', 'weather', 2, 1, False)), 'multiple_source_calls')

    def test_exact_twins_are_excluded(self):
        self.assertEqual(filter_reason(prepared(twin=True), SourceRecord('', 'weather', 1, 1, False)), 'indistinguishable_answer_option')

    def test_chinese_description_is_preserved_and_retained(self):
        row = prepared()
        self.assertEqual(filter_reason(row, SourceRecord('', 'weather', 1, 1, False)), 'kept')
        self.assertIn('获取当前天气', question_only(row)['context'])

    def test_multiple_details_do_not_trigger_workflow_rule(self):
        for query in ['Get wind speed and temperature.',
                      'Calculate displacement when a car moves and then accelerates.',
                      'Find a route and also its distance.']:
            self.assertIsNone(WORKFLOW.search(query))

    def test_clear_sequential_operations_trigger_review_rule(self):
        self.assertIsNotNone(WORKFLOW.search('First check the VIN, then retrieve registration records.'))

    def test_only_prompt_prefix_changes(self):
        row = prepared()
        changed = question_only(row)
        self.assertFalse(changed['prompts'][0].startswith('Available tools:'))
        for key in row:
            if key != 'prompts':
                self.assertEqual(changed[key], row[key])
        self.assertTrue(row['prompts'][0].startswith('Available tools:'))

    def test_control_strata_match_counts_reproducibly(self):
        groups = {'a': list(range(10)), 'b': list(range(10, 30))}
        selected = matched_indices(groups, {'a': 3, 'b': 5}, 5470)
        self.assertEqual(selected, matched_indices(groups, {'a': 3, 'b': 5}, 5470))
        self.assertEqual(sum(i < 10 for i in selected), 3)
        self.assertEqual(sum(i >= 10 for i in selected), 5)
        self.assertEqual(stratum(prepared()), 'nemotron|2|1|0')

    def test_uncached_network_source_loading_is_not_allowed(self):
        with patch.dict(data.os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'cached sources'):
                data.load_sources('nemotron', None)

    def test_interrupted_publication_recovers_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / 'data/raw_datasets/.build'
            report = {'datasets': {}}
            for version in ('candidate', 'control'):
                path = staging / version / 'train.parquet'
                path.parent.mkdir(parents=True)
                path.write_bytes(version.encode())
                report['datasets'][version] = {'train': {'sha256': data.sha256(path)}}
            (staging / 'candidate').rename(root / 'data/raw_datasets/candidate')
            data.publish(staging, report, root)
            data.publish(staging, report, root)
            self.assertEqual((root / 'data/raw_datasets/candidate/train.parquet').read_bytes(), b'candidate')
            self.assertEqual((root / 'data/raw_datasets/control/train.parquet').read_bytes(), b'control')

    def test_bad_publication_hash_prevents_all_renames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / 'data/raw_datasets/.build'
            path = staging / 'candidate/train.parquet'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                data.publish(staging, {'datasets': {'candidate': {'train': {'sha256': 'incorrect'}}}}, root)
            self.assertTrue(path.is_file())
            self.assertFalse((root / 'data/raw_datasets/candidate').exists())


class PreparationIntegrationTest(unittest.TestCase):
    def test_parquet_filter_control_and_original_preservation(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('pyarrow is required for the parquet integration check')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / 'original'
            parent.mkdir()
            sources = {'nemotron': [], 'toucan': []}
            parents = {'train': [], 'val': []}
            for source in sources:
                for index, kind in enumerate(['keep', 'multiple', 'workflow', 'twin', 'validation']):
                    query = 'First check the VIN, then retrieve registration.' if kind == 'workflow' else 'Weather request ' + str(index)
                    row = dict(prepared(query=query, twin=kind == 'twin'), source=source, uid=source + str(index), num_tools=4)
                    tools = row['context'].splitlines()
                    tools.extend(json.dumps({'type': 'function', 'function': {'name': name, 'description': desc}})
                                 for name, desc in [('tool_c', 'calendar'), ('tool_d', 'dictionary')])
                    row['context'] = '\n'.join(tools)
                    row['prompts'][0] = row['prompts'][0].replace('tool_a, tool_b\n', 'tool_a, tool_b, tool_c, tool_d\n')
                    parents['val' if kind == 'validation' else 'train'].append(row)
                    message = {'role': 'assistant', 'tool_calls': [{'function': {'name': 'weather'}}]} if source == 'nemotron' else {'role': 'tool_call', 'content': '{"name":"weather"}'}
                    messages = [{'role': 'user', 'content': query}, message]
                    if kind == 'multiple':
                        messages += [{'role': 'tool', 'content': 'sunny'}, message]
                    sources[source].append({'uuid': row['uid'], 'messages': messages})
            for split, rows in parents.items():
                pq.write_table(pa.Table.from_pylist(rows), parent / (split + '.parquet'))
            before = {split: (parent / (split + '.parquet')).read_bytes() for split in parents}
            hashes = {split: data.sha256(parent / (split + '.parquet')) for split in parents}
            args = SimpleNamespace(parent=parent, nemotron_source=None, toucan_source=None, seed=5470)
            with patch.object(data, 'ROOT', root), patch.object(data, 'PARENT_HASHES', hashes), \
                 patch.object(data, 'load_sources', side_effect=lambda source, _: sources[source]), \
                 patch.object(data.subprocess, 'check_output', return_value='fixture-git\n'):
                output = data.prepare(args)
                manifest = json.loads((output / 'manifest.json').read_text())
                self.assertEqual(manifest['filters']['train'], {'kept': 2, 'multiple_source_calls': 2, 'explicit_sequential_workflow': 2, 'indistinguishable_answer_option': 2})
                candidate = root / 'data/raw_datasets' / data.VERSION
                control = root / 'data/raw_datasets' / data.CONTROL_VERSION
                self.assertEqual(pq.read_table(candidate / 'train.parquet').num_rows, 2)
                self.assertEqual(pq.read_table(control / 'train.parquet').num_rows, 2)
                self.assertEqual(data.sha256(candidate / 'val.parquet'), data.sha256(control / 'val.parquet'))
                self.assertTrue(all(not r['prompts'][0].startswith('Available tools:') for r in pq.read_table(candidate / 'train.parquet').to_pylist()))
                data.verify_prepared(manifest, root)
                data.prepare(args)  # Idempotent verification, not rebuilding.
                for split in parents:
                    self.assertEqual((parent / (split + '.parquet')).read_bytes(), before[split])
                (candidate / 'train.parquet').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    data.prepare(args)


if __name__ == '__main__':
    unittest.main()
