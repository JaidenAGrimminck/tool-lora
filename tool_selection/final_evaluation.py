"""Final, read-only official measurement of two fixed validation-selected models."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
PLAN=ROOT/'tmp/final_evaluation'
MAX_SECONDS=3*3600
from tool_selection.query_only_pilot import sha256,write_json
from tool_selection.jamal_data import EVAL_FILES,load_checksums,load_eval_file

MODELS={
 'filtered4500':{
  'checkpoint':'/global/cfs/cdirs/m4999/farhan-data/farhan-single-call-accuracy/job-62595777/backup-20261204T193646Z/train_outputs/runs/filtered/checkpoint-1000/pytorch_model.bin',
  'sha256':'05d71ebc2fc48530b3e0e9321a4faf14f3ccf29467af81929be61c51bf6bffc9',
  'total_training_steps':4500},
 'filtered5000':{
  'checkpoint':'/global/cfs/cdirs/m4999/farhan-data/farhan-validation-continuation/job-62627653/backup-20261205T064900Z/checkpoints/filtered/checkpoint-1500/pytorch_model.bin',
  'sha256':'6bda33e64bb27eed4a40b2db5582403d261ec9d4fed77d6a7a73a9a5de31a49e',
  'total_training_steps':5000}}


def read(path):return json.loads(Path(path).read_text())


def job_root(job=None):
 return ROOT/'final_outputs'/('job-'+str(job or os.environ['SLURM_JOB_ID']))


def status(**values):
 path=job_root()/'status.json'
 state=read(path) if path.exists() else {}
 state.update(values)
 state.setdefault('started_at_unix',float(os.environ['FINAL_EVAL_STARTED_AT']))
 state['updated_at_unix']=time.time()
 state['gpu_hours_maximum']=3
 write_json(path,state)
 return state


def git_commit():
 return subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()


def verify_source(plan):
 if git_commit()!=plan['git_commit'] or subprocess.check_output(
   ['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True).strip():
  raise ValueError('Source differs from the planned final measurement')


def evaluation_arguments(name,plan,output):
 return ['--checkpoint',plan['models'][name]['checkpoint'],'--experiment-id',name,
         '--tag',name,'--data-dir',plan['data_directory'],'--files',*EVAL_FILES,
         '--seed','5470','--no-flash-attn','--output-root',str(output)]


def prepare():
 if (PLAN/'submission.json').exists():
  raise ValueError('Submission already attempted; inspect its receipt and scheduler before retrying')
 if (PLAN/'plan.json').exists():
  plan=read(PLAN/'plan.json');verify_source(plan)
  if plan['maximum_gpu_seconds']!=MAX_SECONDS:
   raise ValueError('Existing preparation has a different budget')
  verify_inputs(plan)
  return plan
 data=Path(os.environ['PSCRATCH'])/'tool-lora-data/eval'
 models={}
 for name,record in MODELS.items():
  print('CPU preflight: verifying '+name+' checkpoint; no GPU requested.',flush=True)
  path=Path(record['checkpoint']).resolve()
  if not path.is_file() or sha256(path)!=record['sha256']:
   raise ValueError('Selected checkpoint missing or changed: '+str(path))
  models[name]=dict(record,checkpoint=str(path))
 checksums=load_checksums()
 for name in EVAL_FILES:
  # Verify the frozen inputs and complete record counts; no error mining or edits.
  if len(load_eval_file(data,name))!=200:
   raise ValueError('Expected200 official records per file: '+name)
 plan={'git_commit':git_commit(),'models':models,'data_directory':str(data),
       'data_sha256':{name:checksums[name] for name in EVAL_FILES},
       'maximum_gpu_seconds':MAX_SECONDS,'gpus':1,'records_per_model':1600,
       'prompt_version':'adapter_query_only_v1','seed':5470,
       'decoder':'candidate_constrained_greedy','no_flash_attn':True,
       'scope':'User-authorized final official measurement only; no training, filtering, or model selection from test errors.'}
 write_json(PLAN/'plan.json',plan)
 print('Both checkpoints and8 frozen files verified.1600 records per model; no training.',flush=True)
 return plan


def verify_inputs(plan):
 for name,record in plan['models'].items():
  if sha256(Path(record['checkpoint']))!=record['sha256']:
   raise ValueError('Checkpoint changed: '+name)
 for name,expected in plan['data_sha256'].items():
  if sha256(Path(plan['data_directory'])/name)!=expected:
   raise ValueError('Frozen official input changed: '+name)


def submit():
 plan=prepare();verify_source(plan)
 script=ROOT/'tool_selection/scripts/perlmutter_final_evaluation.slurm'
 flags=['--nodes=1','--ntasks=1','--gpus=1','--gpus-per-task=1','--cpus-per-task=32',
        '--time=03:00:00','--no-requeue',str(script)]
 preflight=subprocess.run(['sbatch','--test-only']+flags,cwd=ROOT,text=True,capture_output=True)
 write_json(PLAN/'scheduler_preflight.json',{'returncode':preflight.returncode,'stdout':preflight.stdout,'stderr':preflight.stderr})
 if preflight.returncode:raise RuntimeError(preflight.stderr)
 with (PLAN/'submission.json').open('x') as handle:
  json.dump({'phase':'submitting','maximum_gpu_hours':3},handle)
 response=subprocess.check_output(['sbatch','--parsable']+flags,cwd=ROOT,text=True).strip()
 job=response.split(';')[0]
 if not job.isdigit():raise RuntimeError('Unexpected Slurm response; inspect scheduler before retry')
 write_json(PLAN/'submission.json',{'phase':'submitted','job_id':job,'maximum_gpu_hours':3,'git_commit':plan['git_commit']})
 print('Final evaluation job ID: '+job,flush=True)
 print('Two complete1600-example official evaluations; one A10080GB; three GPU-hour total cap.',flush=True)


def category_summary(report):
 categories=[]
 for label,prefix in [('anonymous','random_anonymous_'),('hard_named','hard_named_'),('overall','')]:
  rows=[row for row in report['per_file'] if row['file'].startswith(prefix)]
  count=sum(row['examples'] for row in rows)
  old=sum(row['old_correct'] for row in rows);new=sum(row['new_correct'] for row in rows)
  categories.append({'category':label,'examples':count,'old_correct':old,'new_correct':new,
                     'old_accuracy_percent':100*old/count,'new_accuracy_percent':100*new/count,
                     'change_percentage_points':100*(new-old)/count})
 return categories


def final_report(before,after,plan):
 from tool_selection.preserve_pilot import comparison
 original=comparison(before,after)
 def rename(value):
  if isinstance(value,dict):
   return {key.replace('jimmy','old').replace('pilot','new'):rename(item) for key,item in value.items()}
  if isinstance(value,list):return [rename(item) for item in value]
  return value
 report=rename(original)
 report.update(scope=plan['scope'],models=plan['models'],categories=category_summary(report),
               caveat='One final official measurement of checkpoints fixed beforehand using validation. Models have different total training steps; this does not isolate the learning-rate effect. No test-driven training changes. Query-cluster interval is exploratory; no repeated training-seed confirmation.')
 return report


def run():
 plan=read(PLAN/'plan.json');verify_source(plan);verify_inputs(plan)
 root=job_root();root.mkdir(parents=True,exist_ok=True)
 write_json(root/'plan.json',plan)
 started=float(os.environ['FINAL_EVAL_STARTED_AT']);deadline=started+MAX_SECONDS-10*60
 status(phase='starting',records_per_model=1600)
 for name in plan['models']:
  verify_source(plan)
  status(phase='evaluating_'+name,current_model=name)
  command=[sys.executable,'-m','tool_selection.final_evaluation','evaluate','--model',name]
  child=subprocess.Popen(command,cwd=ROOT,start_new_session=True)
  try:
   code=child.wait(timeout=max(1,min(80*60,deadline-time.time())))
  except subprocess.TimeoutExpired:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=15)
   except subprocess.TimeoutExpired:
    os.killpg(child.pid,signal.SIGKILL);child.wait()
   raise RuntimeError('Final evaluation reached its reserved deadline; partial predictions preserved')
  if code:raise RuntimeError('Evaluation failed for '+name+' with exit code '+str(code))
 summaries={}
 for name in plan['models']:
  matches=list((root/'evaluations'/name).glob('*/summary.json'))
  if len(matches)!=1:raise ValueError('Expected exactly one complete evaluation for '+name)
  summaries[name]=matches[0]
 report=final_report(summaries['filtered4500'],summaries['filtered5000'],plan)
 report.update(job_id=os.environ['SLURM_JOB_ID'],gpu_hours_elapsed=(time.time()-started)/3600)
 write_json(root/'comparison.json',report)
 lines=['Final official evaluation: models fixed before measurement.','File |4500-step accuracy|5000-step accuracy|Change(pp)']
 for row in report['per_file']:
  lines.append('{} |{:.2f}%|{:.2f}%|{:+.2f}'.format(row['file'],row['old_accuracy_percent'],row['new_accuracy_percent'],row['change_percentage_points']))
 for row in report['categories']:
  lines.append('{}: {:.2f}% -> {:.2f}% ({:+.2f}pp)'.format(row['category'],row['old_accuracy_percent'],row['new_accuracy_percent'],row['change_percentage_points']))
 (root/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
 status(phase='complete',finished_at_unix=time.time(),categories=report['categories'],report=str(root/'comparison.json'))
 # All outputs are small compared with checkpoint files; retain them in shared storage.
 destination=Path('/global/cfs/cdirs/m4999/farhan-data/farhan-final-evaluation')/root.name
 if destination.exists():raise ValueError('Shared final-results destination already exists; refusing overwrite')
 pending=destination.with_name(destination.name+'.partial')
 pending.parent.mkdir(parents=True,exist_ok=True)
 shutil.copytree(root,pending)
 for path in root.rglob('*'):
  if path.is_file() and sha256(path)!=sha256(pending/path.relative_to(root)):
   raise ValueError('Shared results backup verification failed')
 pending.rename(destination)
 print('\n'.join(lines),flush=True)
 print('FINAL_EVALUATION_COMPLETE shared_results='+str(destination),flush=True)


def monitor(job):
 root=job_root(job);path=root/'status.json'
 if not path.exists():print('No status yet; check squeue -j '+job);return
 state=read(path)
 used=(state.get('finished_at_unix',time.time())-state['started_at_unix'])/3600
 print('Job {} | {} | {:.2f}/3 GPU-hours'.format(job,state['phase'],used))
 for name in MODELS:
  count=0
  for file in (root/'evaluations'/name).glob('*/predictions_*.jsonl'):
   with file.open() as handle:count+=sum(1 for line in handle if line.strip())
  print(name+': '+str(count)+'/1600 predictions written')
 if 'categories' in state:print(json.dumps(state['categories'],indent=2))
 if 'reason' in state:print(state['reason'])


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 commands=parser.add_subparsers(dest='command',required=True)
 commands.add_parser('submit');commands.add_parser('run')
 evaluation=commands.add_parser('evaluate');evaluation.add_argument('--model',choices=list(MODELS),required=True)
 mon=commands.add_parser('monitor');mon.add_argument('job')
 args=parser.parse_args()
 if args.command=='evaluate':
  try:
   plan=read(PLAN/'plan.json');verify_source(plan)
   sys.argv=['eval_adapter']+evaluation_arguments(args.model,plan,job_root()/'evaluations')
   runpy.run_module('tool_selection.eval_adapter',run_name='__main__')
   sys.stdout.flush();sys.stderr.flush();os._exit(0)
  except BaseException:
   import traceback
   traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
 try:
  if args.command=='submit':submit()
  elif args.command=='monitor':monitor(args.job)
  else:run()
 except BaseException as exc:
  if args.command=='run':status(phase='failed',reason=str(exc),finished_at_unix=time.time())
  raise


if __name__=='__main__':main()
