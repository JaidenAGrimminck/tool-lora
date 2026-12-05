from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import os
import time
import unittest
from unittest.mock import patch

from tool_selection import extended_continuation as work


class ExtendedContinuationChecks(unittest.TestCase):
    def test_nine_hour_one_gpu_no_other_training_arm(self):
        text=(work.ROOT/'tool_selection/scripts/perlmutter_extended_continuation.slurm').read_text()
        self.assertEqual(work.MAX_SECONDS,32400)
        self.assertEqual(work.TARGET_NEW_UPDATES,3000)
        self.assertIn('#SBATCH --time=09:00:00',text)
        self.assertIn('#SBATCH --gpus-per-task=1',text)
        self.assertIn('#SBATCH --no-requeue',text)
        self.assertEqual(work.START_TOTAL_UPDATES+work.TARGET_NEW_UPDATES,8000)

    def test_selection_retains_start_on_tie(self):
        self.assertEqual(work.select_checkpoint({1500:.45,2000:.45,4500:.44}),1500)
        self.assertEqual(work.select_checkpoint({1500:.45,2000:.46,2500:.46}),2000)

    def test_complete_checkpoints_ignore_partial_or_inconsistent_saves(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for label,step,weights in [(2000,2000,True),(2250,2000,True),(2500,2500,False)]:
                path=root/('checkpoint-'+str(label));path.mkdir()
                (path/'trainer_state.json').write_text(json.dumps({'global_step':step}))
                if weights:(path/'pytorch_model.bin').write_bytes(b'complete')
            self.assertEqual(set(work.complete_checkpoints(root)),{2000})

    def test_latest_candidate_first_then_prespecified_five_hundred_grid(self):
        self.assertEqual(work.candidate_steps({1750:'x',2000:'x',2250:'x',2500:'x',4500:'x'}),[4500,2000,2500])
        self.assertEqual(work.candidate_steps({1750:'x'}),[1750])
        self.assertEqual(work.candidate_steps({}),[])

    def test_duplicate_guard_runs_before_heavy_inputs_or_sbatch(self):
        with tempfile.TemporaryDirectory() as directory:
            plan=Path(directory);(plan/'submission.json').write_text('{}')
            with patch.object(work,'PLAN',plan),patch.object(work.subprocess,'run') as submit:
                with self.assertRaisesRegex(ValueError,'Submission already attempted'):work.prepare()
                submit.assert_not_called()

    def test_cpu_preparation_preserves_sources_and_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory).resolve();root=base/'new';previous=base/'previous'
            root.mkdir();(previous/'tmp/validation_continuation').mkdir(parents=True)
            graphs=root/'reports/training_review_20261205';graphs.mkdir(parents=True)
            for name in ('training-and-validation.png','official-evaluation-reporting-only.png'):
                (graphs/name).write_bytes(b'reviewed pre-training plot fixture')
            checkpoint=base/'shared/filtered/checkpoint-1500';checkpoint.mkdir(parents=True)
            for name in work.core.CHECKPOINT_FILES:(checkpoint/name).write_bytes(b'original resume state')
            (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step':1500,'epoch':1500*8/work.core.EXPECTED_PACKED_LENGTH}))
            data=base/'old/data/raw_datasets/filtered/train.parquet';data.parent.mkdir(parents=True);data.write_bytes(b'unchanged train')
            record={'sha256':work.core.sha256(data),'bytes':data.stat().st_size,'mtime_ns':data.stat().st_mtime_ns}
            oldplan={'source_files':{str(data):record},'versions':{'transformers':'4.51.3'},
                     'caches':{'tokenized':{'directory':str(base/'tokens'),'fingerprint':'loaded-tokens','saved_fingerprint':'disk-tokens'},
                               'packed':{'directory':str(base/'packed'),'fingerprint':'loaded-packed','saved_fingerprint':'disk-packed'}},
                     'snapshots':{},'original_config':{'learning_rate':4e-5,'seed':5470}}
            for name in ('selection','confirmation'):
                path=previous/'tmp/validation_continuation'/(name+'.json');path.write_text(json.dumps([{'source':name,'uid':'1'}]))
                oldplan['snapshots'][str(path)]={'sha256':work.core.sha256(path)}
            (previous/'tmp/validation_continuation/plan.json').write_text(json.dumps(oldplan))
            fake=SimpleNamespace(load_from_disk=lambda _:None)
            def inspect(path,loader,length):
                label='packed' if length==work.core.EXPECTED_PACKED_LENGTH else 'tokenized'
                return deepcopy(oldplan['caches'][label])
            with patch.multiple(work,ROOT=root,PREVIOUS=previous,PLAN=root/'tmp/extended_continuation',START_CHECKPOINT=checkpoint,
                                START_SHA=work.core.sha256(checkpoint/'pytorch_model.bin')), \
                 patch.dict('sys.modules',{'datasets':fake}),patch('importlib.metadata.version',return_value='4.51.3'), \
                 patch.object(work.core,'inspect_cache',side_effect=inspect),patch.object(work.core,'git_commit',return_value='fixed'):
                plan=work.prepare()
                self.assertEqual(plan['mode'],'continuation_only')
                self.assertEqual(plan['maximum_gpu_seconds'],32400)
                self.assertEqual(plan['target_total_tool_updates'],8000)
                self.assertEqual(plan['save_total_limit'],16)
                self.assertTrue(plan['resume_epoch_boundary_fix'])
                self.assertFalse(plan['official_inputs_accessed'])
                self.assertEqual(len(plan['candidates']),1)
                self.assertEqual(len(plan['pre_training_graphs']),2)
                self.assertEqual(data.read_bytes(),b'unchanged train')
                self.assertEqual(work.core.sha256(work.PLAN/'selection.json'),oldplan['snapshots'][str(previous/'tmp/validation_continuation/selection.json')]['sha256'])

    def test_backup_preserves_selected_and_latest_full_states(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory).resolve();root=base/'job-1';root.mkdir()
            checkpoints=[]
            for step in (2000,4500):
                path=base/'training'/('checkpoint-'+str(step));path.mkdir(parents=True)
                for name in work.core.CHECKPOINT_FILES:(path/name).write_bytes((name+str(step)).encode())
                checkpoints.append(path/'pytorch_model.bin')
            # Patch only the destination class used inside preserve; source Paths remain real.
            real_path=Path
            def mapped_path(value):
                if str(value)=='/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation':return base/'shared'
                return real_path(value)
            with patch.object(work,'Path',side_effect=mapped_path):
                result=work.preserve(root,checkpoints[0],checkpoints[1],{'selected_total_tool_updates':5500})
            manifest=work.core.read(result/'backup_manifest.json')
            self.assertEqual(len(manifest['files']),12)
            self.assertEqual((result/'checkpoints/selected/checkpoint-2000/optimizer.pt').read_bytes(),b'optimizer.pt2000')
            self.assertEqual(checkpoints[0].read_bytes(),b'pytorch_model.bin2000')

    def test_run_selects_by_development_and_preserves_latest_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory).resolve();root=base/'worktree';plan_dir=root/'tmp/extended_continuation';plan_dir.mkdir(parents=True)
            start=base/'initial/checkpoint-1500/pytorch_model.bin';start.parent.mkdir(parents=True);start.write_bytes(b'start')
            plan={'git_commit':'fixed','maximum_gpu_seconds':32400,'mode':'continuation_only',
                  'source_files':{},'snapshots':{},'starting_checkpoint':str(start)}
            work.core.write(plan_dir/'plan.json',plan)
            checkpoints=root/'train_outputs/runs/filtered'
            calls=[]
            def child(arguments,deadline):
                self.assertGreater(deadline,time.time())
                calls.append(arguments)
                output_root=root/'extended_outputs/job-test'
                if arguments[0]=='train':
                    for step in (2000,2500,4500):
                        path=checkpoints/('checkpoint-'+str(step));path.mkdir(parents=True)
                        (path/'trainer_state.json').write_text(json.dumps({'global_step':step}))
                        (path/'pytorch_model.bin').write_bytes(b'weights')
                    work.core.write(output_root/'training_status.json',{'step':4500,'output_dir':str(checkpoints)})
                else:
                    output=Path(arguments[arguments.index('--output')+1])
                    weights=arguments[arguments.index('--checkpoint')+1]
                    if 'reporting_validation' in str(output):score=.47
                    else:
                        score=.40 if weights==str(start) else {2000:.46,2500:.45,4500:.44}[int(Path(weights).parent.name.split('-')[-1])]
                    work.core.write(output,{'accuracy':score})
            preserved=[]
            def preserve(output,selected,latest,report):
                preserved.append((selected,latest))
                shared=base/'shared';(shared/'results').mkdir(parents=True)
                work.core.write(shared/'backup_manifest.json',{'files':{'results/report.json':{},'results/status.json':{}}})
                return shared
            with patch.multiple(work,ROOT=root,PLAN=plan_dir),patch.object(work,'verify_source'), \
                 patch.object(work,'child',side_effect=child),patch.object(work,'preserve',side_effect=preserve), \
                 patch.dict(os.environ,{'SLURM_JOB_ID':'test','EXTENDED_STARTED_AT':str(time.time())}):
                work.run()
            result=work.core.read(root/'extended_outputs/job-test/report.json')
            self.assertEqual(result['selected_total_tool_updates'],5500)
            self.assertEqual(result['latest_total_tool_updates'],8000)
            self.assertEqual(result['reporting_validation_status'],'complete')
            self.assertEqual(preserved[0][0],checkpoints/'checkpoint-2000/pytorch_model.bin')
            self.assertEqual(preserved[0][1],checkpoints/'checkpoint-4500/pytorch_model.bin')
            self.assertEqual(sum(command[0]=='train' for command in calls),1)
            self.assertFalse(result['official_inputs_accessed'])


if __name__=='__main__':unittest.main()
