"""Validation-only plan, preservation, selection and scoring checks."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

from tool_selection import validation_continuation as work


def validation_rows():
    rows, original = [], []
    for size in (4, 8, 16, 24):
        for anonymous in (False, True):
            group = [{'source':'toy', 'uid':str((size,anonymous,i)), 'num_tools':size,
                      'anonymous':anonymous, 'context':'unchanged '+str(i),
                      'prompts':['Instruction\n\nUser request: question '+str(i)],
                      'responses':['tool']} for i in range(70)]
            rows.extend(group)
            original.extend(group[:16])
    return rows, original


class PlanChecks(unittest.TestCase):
    def test_split_preserves_original128_and_excludes_them_from_confirmation(self):
        rows, original = validation_rows()
        pristine = deepcopy(rows)
        selection, confirmation = work.validation_split(rows,original)
        self.assertEqual(len(selection),512)
        self.assertEqual(len(confirmation),48)
        selected={work.row_key(row) for row in selection}
        self.assertTrue({work.row_key(row) for row in original} <= selected)
        self.assertFalse(selected & {work.row_key(row) for row in confirmation})
        self.assertEqual(rows,pristine)

    def test_split_deterministic_with_same_rows(self):
        rows, original = validation_rows()
        self.assertEqual(work.validation_split(rows,original),work.validation_split(rows,original))

    def test_missing_original_example_rejected(self):
        rows, original = validation_rows()
        with self.assertRaisesRegex(ValueError,'differs'):
            work.validation_split(rows[1:],original)

    def test_duplicate_validation_ids_rejected(self):
        rows, original = validation_rows()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            work.validation_split(rows+[rows[0]],original)

    def test_changed_original_label_rejected(self):
        rows, original = validation_rows()
        original=deepcopy(original)
        original[0]['responses']=['different']
        with self.assertRaisesRegex(ValueError,'differs'):
            work.validation_split(rows,original)

    def test_full_checkpoint_required_and_hashed(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint-1000'
            path.mkdir()
            for name in work.CHECKPOINT_FILES:
                (path/name).write_bytes(b'trusted test state')
            (path/'trainer_state.json').write_text(json.dumps({'global_step':1000,'epoch':0.3}))
            record=work.checkpoint_record(path)
            self.assertEqual(set(record['files']),set(work.CHECKPOINT_FILES))
            self.assertEqual(record['step'],1000)
            (path/'optimizer.pt').unlink()
            with self.assertRaisesRegex(ValueError,'missing'):
                work.checkpoint_record(path)

    def test_checkpoint_step_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'checkpoint-1000'
            path.mkdir()
            (path/'trainer_state.json').write_text(json.dumps({'global_step':500,'epoch':0.3}))
            with self.assertRaisesRegex(ValueError,'disagree'):
                work.checkpoint_record(path)

    def test_file_tampering_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state'
            path.write_bytes(b'abc')
            records={str(path):{'bytes':3,'sha256':work.sha256(path)}}
            work.check_files(records,content=True)
            path.write_bytes(b'xyz')
            with self.assertRaisesRegex(ValueError,'hash changed'):
                work.check_files(records,content=True)

    def test_loaded_format_fingerprint_can_differ_without_changing_disk_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/'state.json').write_text(json.dumps({'_fingerprint':'saved-on-disk'}))
            class Loaded:
                _fingerprint='after-format-restoration'
                def __len__(self):return 60284
            record=work.inspect_cache(path,lambda _:Loaded(),60284)
            self.assertEqual(record['saved_fingerprint'],'saved-on-disk')
            self.assertEqual(record['fingerprint'],'after-format-restoration')
            self.assertEqual(record['rows'],60284)
            with self.assertRaisesRegex(ValueError,'expected 24081, loaded 60284'):
                work.inspect_cache(path,lambda _:Loaded(),24081)

    def test_real_saved_dataset_roundtrip_format_fingerprint(self):
        try:
            import datasets
        except ImportError:
            self.skipTest('HF Datasets unavailable locally; exercised in remote CPU preflight')
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cache'
            dataset=datasets.Dataset.from_dict({'input_ids':[[1,2],[3]],'labels':[[1,2],[3]]})
            dataset.set_format(type='numpy')
            dataset.save_to_disk(str(path))
            saved=work.read(path/'state.json')
            record=work.inspect_cache(path,datasets.load_from_disk,2)
            self.assertEqual(record['saved_fingerprint'],saved['_fingerprint'])
            self.assertEqual(record['fingerprint'],datasets.load_from_disk(str(path))._fingerprint)
            self.assertEqual(record['rows'],2)
            self.assertEqual(datasets.load_from_disk(str(path))['input_ids'][0].tolist(),[1,2])

    def test_lr_override_reaches_wrapped_scheduler_and_retains_moments(self):
        optimizer=SimpleNamespace(param_groups=[{'lr':4e-5}],state={'moment':'preserved'})
        inner=SimpleNamespace(base_lrs=[4e-5],_last_lr=[4e-5])
        outer=SimpleNamespace(scheduler=inner)
        work.set_learning_rate(optimizer,outer,1e-5)
        self.assertEqual(optimizer.state,{'moment':'preserved'})
        self.assertEqual(optimizer.param_groups,[{'lr':1e-5,'initial_lr':1e-5}])
        self.assertEqual(inner.base_lrs,[1e-5])
        self.assertEqual(outer._last_lr,[1e-5])

    def test_invalid_lr_rejected(self):
        for value in (0,-1,float('nan'),float('inf')):
            with self.assertRaises(ValueError):
                work.set_learning_rate(SimpleNamespace(param_groups=[]),SimpleNamespace(),value)

    def test_model_selection_preserves_earlier_checkpoint_on_ties(self):
        self.assertEqual(work.best_score({'parent':0.4,'1000':0.4,'1500':0.4,'continued':0.4}),'parent')
        self.assertEqual(work.best_score({'parent':0.3,'1000':0.4,'1500':0.4,'continued':0.4}),'1000')
        self.assertEqual(work.best_score({'parent':0.3,'1000':0.4,'1500':0.4,'continued':0.5}),'continued')

    def test_training_validation_record_does_not_add_tools_to_query(self):
        row={'context':json.dumps({'function':{'name':'weather'}}),
             'prompts':['Instruction\n\nUser request: What is the temperature?'],'responses':['weather']}
        record=work.record_from_row(row,0)
        self.assertEqual(record.query,'What is the temperature?')
        self.assertEqual(record.tool_names,['weather'])

    def test_one_gpu_eight_hour_job_without_memory_overrequest_or_requeue(self):
        text=(work.ROOT/'tool_selection/scripts/perlmutter_validation_continuation.slurm').read_text()
        self.assertIn('#SBATCH --gpus-per-task=1',text)
        self.assertIn('#SBATCH --time=08:00:00',text)
        self.assertIn('#SBATCH --no-requeue',text)
        self.assertNotIn('--mem=',text)
        self.assertEqual(work.MAX_SECONDS,28800)

    def test_cpu_preparation_pins_full_states_cache_and_fixed_validation(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            import yaml
        except ImportError:
            self.skipTest('Arrow/YAML unavailable for preparation fixture')
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory).resolve()
            old=base/'tool-lora-single-call-accuracy'
            new=base/'tool-lora-validation-continuation'
            new.mkdir()
            old_results=old/'accuracy_outputs/job-62595777/single_call'
            old_results.mkdir(parents=True)
            run=old/'train_outputs/runs/saved'
            run.mkdir(parents=True)
            (old_results/'training_status.json').write_text(json.dumps({'output_dir':str(run)}))
            parent=base/'parent.bin';parent.write_bytes(b'unchanged parent')
            (old_results/'config.yaml').write_text(yaml.safe_dump({'from_pretrained_checkpoint':str(parent)}))
            settings={'gradient_accumulation_steps':8,'per_device_train_batch_size':1,'seed':5470,
                      'ignore_data_skip':False,'learning_rate':4e-5,'dataloader_num_workers':0,'neftune_noise_alpha':5.0}
            (run/'args.yaml').write_text(yaml.safe_dump(settings))
            token_hash='b'*64
            (run/'debug.log').write_text('Dataset hash: '+token_hash+'\nPacking ds '+work.EXPECTED_PACKED_HASH+' with limits\n')
            for label in (token_hash,'packed_'+work.EXPECTED_PACKED_HASH):
                cache=old/'data/processed_datasets'/label;cache.mkdir(parents=True)
                (cache/'state.json').write_text(json.dumps({'_fingerprint':label,'_data_files':[{'filename':'data.arrow'}]}))
                (cache/'dataset_info.json').write_text('{}')
                (cache/'data.arrow').write_bytes(b'unchanged exact cached order')
            for step in (1000,1500):
                checkpoint=run/('checkpoint-'+str(step));checkpoint.mkdir()
                for name in work.CHECKPOINT_FILES:
                    (checkpoint/name).write_bytes(b'full original resume state')
                (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step':step,'epoch':step*8/work.EXPECTED_PACKED_LENGTH}))
            rows, original=[],[]
            for size in (4,8,16,24):
                for anon in (False,True):
                    group=[{'source':'fixture','uid':str((size,anon,i)),'num_tools':size,'anonymous':anon,
                            'context':'unchanged catalog','prompts':['Instruction\n\nUser request: fixture'],
                            'responses':['fixture_tool']} for i in range(169)]
                    rows.extend(group);original.extend(group[:16])
            rows.extend([dict(rows[0],uid='extra'+str(i),num_tools=20) for i in range(2)])
            raw=old/'data/raw_datasets/tool_sel_single_call_accuracy_v2';raw.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(rows),raw/'val.parquet')
            pq.write_table(pa.Table.from_pylist(rows[:4]),raw/'train.parquet')
            previous=old/'tmp/single_call_accuracy_v2';previous.mkdir(parents=True)
            (previous/'validation_rows.json').write_text(json.dumps(original))
            versions={'torch':'2.7.1','transformers':'4.51.3','accelerate':'1.6.0','datasets':'3.5.0'}
            fake_datasets=SimpleNamespace()
            class CachedDataset:
                def __init__(self,directory):
                    name=Path(directory).name
                    self._fingerprint='restored-format:'+name
                    self.length=24081 if name.startswith('packed_') else 60284
                def __len__(self):return self.length
            fake_datasets.load_from_disk=CachedDataset
            with patch.multiple(work,ROOT=new,OLD=old,PLAN=new/'tmp/validation_continuation',
                                TRAIN_SHA=work.sha256(raw/'train.parquet'),VAL_SHA=work.sha256(raw/'val.parquet'),
                                PARENT_SHA=work.sha256(parent)), \
                 patch('importlib.metadata.version',side_effect=versions.__getitem__), \
                 patch.dict('sys.modules',{'datasets':fake_datasets}),patch.object(work,'git_commit',return_value='fixed'):
                plan=work.prepare()
                self.assertEqual(plan['validation_selection'],512)
                self.assertEqual(plan['validation_confirmation'],842)
                self.assertFalse(plan['official_inputs_accessed'])
                self.assertTrue(plan['original128_all_in_selection'])
                self.assertEqual(plan['maximum_gpu_seconds'],28800)
                self.assertNotEqual(plan['caches']['tokenized']['saved_fingerprint'],plan['caches']['tokenized']['fingerprint'])
                work.check_files(plan['source_files'],content=True)
                work.check_files(plan['snapshots'],content=True)
                self.assertEqual(work.prepare(),plan)
                old_budget=dict(plan,maximum_gpu_seconds=14400)
                work.write(work.PLAN/'plan.json',old_budget)
                with self.assertRaisesRegex(ValueError,'budget/source'):
                    work.prepare()
                work.write(work.PLAN/'plan.json',plan)
                (raw/'train.parquet').write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    work.prepare()


class CompleteNameScoring(unittest.TestCase):
    def test_shifted_completion_probability_excludes_prompt_and_includes_termination(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable for scoring arithmetic')
        ids=torch.tensor([[0,1,2,1]])
        logits=torch.tensor([[[9.,0.,0.],[0.,0.,2.],[0.,3.,0.],[8.,0.,0.]]])
        expected=torch.log_softmax(logits[0,1].float(),-1)[2]+torch.log_softmax(logits[0,2].float(),-1)[1]
        self.assertAlmostEqual(work.sequence_log_probability(logits,ids,2),expected.item(),places=6)


if __name__=='__main__':
    unittest.main()
