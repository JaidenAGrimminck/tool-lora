import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import tool_selection.query_only_pilot as pilot

from tool_selection.query_only_pilot import (
    INSTRUCTION, MANIFEST, MAX_STEPS, ROOT, VERSION,
    budget_stop, config_text, convert_parquet, select_checkpoint, strip_names,
)


def example():
    context = '\n'.join(json.dumps({'type': 'function', 'function': {'name': n, 'description': d}})
                        for n, d in [('tool_a', 'weather'), ('tool_b', 'calculator')])
    return {'context': context,
            'prompts': ['Available tools: tool_a, tool_b\n\n' + INSTRUCTION + '\n\nUser request: forecast?'],
            'responses': ['tool_a'], 'source': 'nemotron', 'anonymous': True, 'num_tools': 2}


class PromptTest(unittest.TestCase):
    def test_removes_only_exact_prefix(self):
        row = example()
        self.assertEqual(strip_names(row['prompts'][0], row['context'], row['responses'][0]),
                         INSTRUCTION + '\n\nUser request: forecast?')

    def test_rejects_unexpected_prompt_and_label(self):
        row = example()
        with self.assertRaises(ValueError):
            strip_names('question', row['context'], 'tool_a')
        with self.assertRaises(ValueError):
            strip_names(row['prompts'][0], row['context'], 'absent')

    def test_rejects_catalog_order_difference(self):
        row = example()
        with self.assertRaises(ValueError):
            strip_names(row['prompts'][0].replace('tool_a, tool_b', 'tool_b, tool_a'), row['context'], 'tool_a')


class PreparationTest(unittest.TestCase):
    def test_parquet_preserves_every_other_column_and_source(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / 'source.parquet', Path(directory) / 'new.parquet'
            row = example()
            original = pa.Table.from_pylist([row, dict(row, source='toucan')])
            pq.write_table(original, source)
            before = source.read_bytes()
            self.assertEqual(convert_parquet(source, destination), 2)
            result = pq.read_table(destination)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(result.schema, original.schema)
            for name in original.column_names:
                if name != 'prompts':
                    self.assertTrue(result.column(name).equals(original.column(name)), name)
            self.assertTrue(all(p[0].startswith(INSTRUCTION) for p in result.column('prompts').to_pylist()))

    def test_config_changes_only_data_and_budget_fields(self):
        import yaml
        original_text = (ROOT / 'configs/tool_sel/d2l_tool_sel_ce.yaml').read_text()
        before, after = yaml.safe_load(original_text), yaml.safe_load(config_text(original_text))
        self.assertEqual(after['train_ds_names'], [VERSION + '/train.parquet'])
        self.assertEqual(after['max_steps'], MAX_STEPS)
        self.assertEqual(after['save_steps'], 500)
        for key, value in before.items():
            if key not in {'train_ds_names', 'max_steps', 'save_steps'}:
                self.assertEqual(after[key], value, key)

    def test_preparation_is_separate_idempotent_and_detects_changes(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        template = (ROOT / 'configs/tool_sel/d2l_tool_sel_ce.yaml').read_text()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            for split in ('train', 'val'):
                pq.write_table(pa.Table.from_pylist([example()]), source / (split + '.parquet'))
            config = root / 'configs/tool_sel/d2l_tool_sel_ce.yaml'
            config.parent.mkdir(parents=True)
            config.write_text(template)
            manifest = root / 'tmp/query_only_pilot/manifest.json'
            with patch.object(pilot, 'ROOT', root), patch.object(pilot, 'MANIFEST', manifest), patch.object(pilot.subprocess, 'check_output', return_value='test-commit\n'):
                pilot.prepare(source)
                self.assertEqual(json.loads(manifest.read_text())['splits']['train']['rows'], 1)
                self.assertTrue(pq.read_table(source / 'train.parquet').column('prompts').to_pylist()[0][0].startswith('Available tools:'))
                pilot.prepare(source)
                (root / 'data/raw_datasets' / VERSION / 'train.parquet').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    pilot.prepare(source)


class BudgetTest(unittest.TestCase):
    def test_stops_at_checkpoint_before_next_window_exceeds_training_budget(self):
        self.assertFalse(budget_stop(500, 3600, 6.5))
        self.assertTrue(budget_stop(3500, 25000, 6.5))
        self.assertFalse(budget_stop(3450, 25000, 6.5))

    def test_hard_training_deadline_reserves_evaluation_time(self):
        self.assertTrue(budget_stop(3451, 27000, 6.5))

    def test_selects_complete_matching_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, trained = root / 'original', root / 'trained'
            for step in (500, 1000):
                for base in (original, trained):
                    folder = base / ('checkpoint-' + str(step))
                    folder.mkdir(parents=True)
                    (folder / 'pytorch_model.bin').write_bytes(b'model')
                    (folder / 'trainer_state.json').write_text(json.dumps({'global_step': step}))
            # An incomplete larger checkpoint cannot displace a complete one.
            (trained / 'checkpoint-1500').mkdir()
            self.assertEqual(select_checkpoint(trained, original)[0], 1000)


if __name__ == '__main__':
    unittest.main()
