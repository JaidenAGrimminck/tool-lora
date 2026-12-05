import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tool_selection import final_evaluation as final


class FinalMeasurementTests(unittest.TestCase):
 def test_two_fixed_distinct_models(self):
  self.assertEqual(set(final.MODELS),{'filtered4500','filtered5000'})
  self.assertEqual(final.MODELS['filtered4500']['total_training_steps'],4500)
  self.assertEqual(final.MODELS['filtered5000']['total_training_steps'],5000)
  self.assertNotEqual(final.MODELS['filtered4500']['sha256'],final.MODELS['filtered5000']['sha256'])

 def test_full_measurement_arguments_match_for_both_models(self):
  plan={'models':final.MODELS,'data_directory':'unchanged_frozen_inputs'}
  arguments=[final.evaluation_arguments(name,plan,Path('separate_results')) for name in final.MODELS]
  for args in arguments:
   self.assertNotIn('--limit',args)
   self.assertIn('--no-flash-attn',args)
   start=args.index('--files')+1
   self.assertEqual(tuple(args[start:start+8]),final.EVAL_FILES)
   self.assertEqual(args[args.index('--seed')+1],'5470')
  left=arguments[0];right=arguments[1]
  for flag in ('--data-dir','--seed','--output-root'):
   self.assertEqual(left[left.index(flag)+1],right[right.index(flag)+1])

 def test_weighted_category_counts_and_percentage_points(self):
  rows=[{'file':name,'examples':200,'old_correct':20,'new_correct':25} for name in final.EVAL_FILES]
  groups=final.category_summary({'per_file':rows})
  self.assertEqual([row['examples'] for row in groups],[800,800,1600])
  self.assertEqual(groups[-1]['old_correct'],160)
  self.assertEqual(groups[-1]['new_correct'],200)
  self.assertEqual(groups[-1]['change_percentage_points'],2.5)

 def test_changed_weights_rejected_before_gpu(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'weights';path.write_bytes(b'original')
   plan={'models':{'fixed':{'checkpoint':str(path),'sha256':final.sha256(path)}},'data_sha256':{}}
   final.verify_inputs(plan)
   path.write_bytes(b'different')
   with self.assertRaisesRegex(ValueError,'Checkpoint changed'):
    final.verify_inputs(plan)

 def test_changed_frozen_input_rejected_before_gpu(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)/'input.jsonl';path.write_text('synthetic frozen fixture\n')
   plan={'models':{},'data_directory':directory,'data_sha256':{path.name:final.sha256(path)}}
   final.verify_inputs(plan)
   path.write_text('changed\n')
   with self.assertRaisesRegex(ValueError,'Frozen official input changed'):
    final.verify_inputs(plan)

 def test_duplicate_submission_rejected_without_scheduler_call(self):
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory)
   (path/'submission.json').write_text('{}')
   with patch.object(final,'PLAN',path),patch.object(final.subprocess,'run') as submit:
    with self.assertRaisesRegex(ValueError,'Submission already attempted'):
     final.prepare()
    submit.assert_not_called()

 def test_single_gpu_three_hour_limit(self):
  text=(final.ROOT/'tool_selection/scripts/perlmutter_final_evaluation.slurm').read_text()
  self.assertIn('#SBATCH --time=03:00:00',text)
  self.assertIn('#SBATCH --gpus-per-task=1',text)
  self.assertIn('#SBATCH --no-requeue',text)
  self.assertEqual(final.MAX_SECONDS,10800)

 def test_comparison_recomputes_complete_paired_predictions(self):
  with tempfile.TemporaryDirectory() as directory:
   base=Path(directory)
   for label,correct_count in [('old',100),('new',110)]:
    run=base/label;run.mkdir()
    manifest={'prompt_version':'adapter_query_only_v1','base_model':'toy_model',
              'data_sha256':{'fixture':'same'},'git_commit':'fixed',
              'args':{'seed':5470,'files':list(final.EVAL_FILES),'limit':None,'no_flash_attn':True}}
    (run/'manifest.json').write_text(json.dumps(manifest))
    summary={'per_file':{}}
    for name in final.EVAL_FILES:
     rows=[{'id':Path(name).stem+':'+str(i),'file':name,'index':i,'query':'synthetic fixture '+str(i),
            'correct_tool':'right','predicted_tool':'right' if i<correct_count else 'wrong',
            'correct':i<correct_count} for i in range(200)]
     (run/('predictions_'+name)).write_text(''.join(json.dumps(row)+'\n' for row in rows))
     summary['per_file'][name]={'examples':200,'correct':correct_count,'accuracy':correct_count/200}
    (run/'summary.json').write_text(json.dumps(summary))
   report=final.final_report(base/'old/summary.json',base/'new/summary.json',{'scope':'fixture only','models':final.MODELS})
   self.assertEqual(report['old_correct'],800)
   self.assertEqual(report['new_correct'],880)
   self.assertEqual(report['change_percentage_points'],5)
   self.assertEqual(report['categories'][-1]['new_accuracy_percent'],55)
   self.assertEqual(report['newly_correct'],80)
   self.assertEqual(report['newly_wrong'],0)


if __name__=='__main__':unittest.main()
