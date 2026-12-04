import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tool_selection import single_call_data as data
from tool_selection import single_call_refine as refine
from tool_selection import single_call_train as pilot


class PolicyTests(unittest.TestCase):
    def test_workflow_with_polite_words_and_markdown(self):
        row={'original_label':'get_ico','prompts':["Instruction\n\nUser request: **First**, I’d like to see all ICOs. Then, once I have that info, I want to look up the best project. Finally, could you check NFTs?"]}
        self.assertEqual(refine.reason(row),'explicit_ordered_workflow_v2')

    def test_multiple_details_and_nonlatin_queries_remain(self):
        for text in ['Get wind speed and temperature.', 'Calculate displacement when it moves and then accelerates.', '获取角色技能和培养材料。']:
            self.assertEqual(refine.reason({'original_label':'weather','prompts':['Instruction\n\nUser request: '+text]}),'kept')

    def test_generic_think_not_any_reasoning_name(self):
        for name in ['think-tool-server-think','think-mcp-server-think','sequentialthinking']:
            self.assertEqual(refine.reason({'original_label':name,'prompts':['x']}),'generic_thinking_positive')
        self.assertEqual(refine.reason({'original_label':'mindbridge-listReasoningModels','prompts':['List models.']}),'kept')

    def test_two_training_phases_leave_evaluation_reserve(self):
        first=pilot.phase_seconds_left(100,100,2)
        second=pilot.phase_seconds_left(100,100+first,1)
        self.assertEqual(first,second)
        self.assertEqual(first+second+pilot.EVAL_RESERVE+pilot.SAFETY_SECONDS,8*3600)
        self.assertEqual(pilot.phase_seconds_left(100,100+8*3600,1),0)

    def test_stops_before_next_checkpoint_misses_deadline(self):
        self.assertTrue(pilot.should_stop(250,1000,2000,6,250))
        self.assertFalse(pilot.should_stop(249,1000,2000,6,250))
        self.assertTrue(pilot.should_stop(249,2001,2000,6,250))

    def test_only_common_complete_steps_are_compared(self):
        self.assertEqual(pilot.evaluation_steps({250:1,500:1,750:1,1000:1},{250:1,500:1,750:1}),[500,750])
        with self.assertRaises(ValueError):pilot.evaluation_steps({500:1},{250:1})

    def test_validation_ties_keep_parent_or_earlier_step(self):
        self.assertEqual(pilot.select_model({'single_call':{500:.5,1000:.49}},.5),('parent3500',0))
        self.assertEqual(pilot.select_model({'single_call':{500:.6,1000:.6}},.5),('single_call',500))
        self.assertEqual(pilot.select_model({'single_call':{500:.4}},.5),('parent3500',0))

    def test_accuracy_selection_can_choose_control_and_keep_parent(self):
        scores={'single_call':{500:.6,1000:.65},'random_control':{500:.7,1000:.66}}
        self.assertEqual(pilot.select_model(scores,.5),('random_control',500))
        self.assertEqual(pilot.select_model(scores,.7),('parent3500',0))
        self.assertEqual(pilot.select_model(scores,.7,include_parent=False),('random_control',500))

    def test_rotated_control_scores_the_new_catalog_mapping(self):
        rows=[{'correct':True,'correct_for_remapped_catalog':False},
              {'correct':True,'correct_for_remapped_catalog':False},
              {'correct':False,'correct_for_remapped_catalog':True}]
        result=pilot.summarize_sample('rotated_anonymous',rows)
        self.assertEqual(result['correct'],1)
        self.assertEqual(result['accuracy'],1/3)
        self.assertEqual(result['original_reference_adherence'],2/3)

    def test_duplicate_submission_is_rejected_before_any_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            plan=Path(directory)
            (plan/'submission.json').write_text('{}')
            with patch.object(pilot,'PLAN_DIR',plan),patch.object(refine,'prepare') as prepare:
                with self.assertRaises(ValueError):pilot.submit()
                prepare.assert_not_called()

    def test_checkpoints_require_matching_trainer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for step,state in [(250,250),(500,499)]:
                folder=root/('checkpoint-'+str(step));folder.mkdir()
                (folder/'pytorch_model.bin').write_bytes(b'model')
                (folder/'trainer_state.json').write_text(json.dumps({'global_step':state}))
            self.assertEqual(set(pilot.complete_checkpoints(root)),{250})

    def test_scheduler_reserves_exactly_one_80gb_gpu_eight_hours(self):
        script=(pilot.ROOT/'tool_selection/scripts/perlmutter_single_call_accuracy.slurm').read_text()
        for line in ['#SBATCH --gpus-per-task=1','#SBATCH --ntasks=1','#SBATCH --time=08:00:00','#SBATCH --constraint=gpu&hbm80g','#SBATCH --no-requeue']:
            self.assertIn(line,script)
        self.assertNotIn('#SBATCH --mem',script)
        for flag in ['--nodes=1','--ntasks=1','--gpus=1','--gpus-per-task=1','--time=08:00:00']:
            self.assertIn(flag,pilot.SUBMIT_FLAGS)


class RefinementIntegrationTest(unittest.TestCase):
    def test_actual_parquet_refinement_and_balanced_snapshots(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('pyarrow needed for integration check')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);raw=root/'data/raw_datasets';old_plan=root/'tmp/single_call_accuracy'
            old_plan.mkdir(parents=True)
            train=[];val=[];reviewed=[]
            for n in [4,8,16,24]:
                for anonymous in [False,True]:
                    for i in range(8):
                        row={'source':'nemotron','uid':str((n,anonymous,i)),'num_tools':n,'anonymous':anonymous,
                             'hard_distractors':False,'original_label':'weather','context':'catalog '+str((n,anonymous,i)),
                             'prompts':['Instruction\n\nUser request: Weather '+str((n,anonymous,i))], 'responses':['tool_a']}
                        train.append(row)
                        if i<4:reviewed.append(row)
                    for i in range(16):val.append(dict(row,uid='val'+str((n,anonymous,i))))
            train.extend([dict(train[0],uid='badthink',original_label='think-tool-server-think'),
                          dict(train[0],uid='workflow',prompts=['First, I would like to see the price. Then, could you fetch the reviews?'])])
            old={'ready_for_sample_review':True,'git_commit':'fixture','starting_checkpoint':'fixture-model',
                 'limitations':[],'datasets':{}}
            before={}
            for version in [data.VERSION,data.CONTROL_VERSION,data.DIAGNOSTIC_VERSION]:
                folder=raw/version;folder.mkdir(parents=True)
                old['datasets'][version]={}
                splits={'train':reviewed} if version==data.DIAGNOSTIC_VERSION else {'train':train,'val':val}
                for split,rows in splits.items():
                    path=folder/(split+'.parquet');pq.write_table(pa.Table.from_pylist(rows),path)
                    old['datasets'][version][split]={'sha256':data.sha256(path),'rows':len(rows)}
                    before[path]=path.read_bytes()
            data.write_json(old_plan/'manifest.json',old)
            diagnostic=old_plan/'diagnostic_samples.jsonl'
            diagnostic.write_text(''.join(json.dumps(r)+'\n' for r in reviewed))
            review_path=root/'review.json'
            data.write_json(review_path,{'source_diagnostic_samples_sha256':data.sha256(diagnostic),'examples':[
                {'source':r['source'],'uid':r['uid'],'response':r['responses'][0],
                 'context_sha256':hashlib.sha256(r['context'].encode()).hexdigest(),
                 'prompt_sha256':hashlib.sha256(r['prompts'][0].encode()).hexdigest()} for r in reviewed]})
            with patch.object(refine,'ROOT',root),patch.object(refine,'REVIEW',review_path),patch.object(pilot,'ROOT',root),patch.object(pilot,'PLAN_DIR',root/'tmp/single_call_accuracy_v2'):
                out=refine.prepare();report=pilot.read(out/'manifest.json')
                self.assertEqual(report['additional_filters']['train'],{'kept':64,'generic_thinking_positive':1,'explicit_ordered_workflow_v2':1})
                self.assertEqual(report['datasets'][refine.CONTROL]['train']['rows'],64)
                self.assertEqual(report['datasets'][refine.DIAGNOSTIC]['train']['rows'],32)
                hashes=pilot.snapshots(report)
                self.assertEqual(len(pilot.read(out/'validation_rows.json')),128)
                self.assertEqual(len(pilot.read(out/'diagnostic_rows.json')),32)
                for name,digest in hashes.items():self.assertEqual(data.sha256(out/name),digest)
                refine.prepare()
                for path,original in before.items():self.assertEqual(path.read_bytes(),original)


if __name__=='__main__':unittest.main()
