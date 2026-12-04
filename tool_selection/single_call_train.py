"""Bounded accuracy pilot: reviewed fitting check, two training arms, evaluation."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import runpy
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from tool_selection import single_call_data as data
from tool_selection import single_call_refine as refined
from tool_selection.query_only_pilot import sha256, write_json

BUDGET_SECONDS = 8 * 3600
EVAL_RESERVE = 90 * 60
SAFETY_SECONDS = 15 * 60
TARGET_STEPS = 1500
SUBMIT_FLAGS = ['--nodes=1','--ntasks=1','--gpus=1','--gpus-per-task=1',
                '--cpus-per-task=32','--time=08:00:00','--no-requeue']
ARMS = {'single_call': refined.VERSION, 'random_control': refined.CONTROL}
PLAN_DIR = ROOT / 'tmp/single_call_accuracy_v2'


def read(path):
    return json.loads(path.read_text())


def job_root(job=None):
    return ROOT / 'accuracy_outputs' / ('job-' + str(job or os.environ['SLURM_JOB_ID']))


def status(**values):
    path = job_root() / 'status.json'
    result = read(path) if path.exists() else {}
    result.update(values)
    result.setdefault('started_at_unix',float(os.environ['ACCURACY_STARTED_AT']))
    result.setdefault('job_id',os.environ['SLURM_JOB_ID'])
    result['updated_at_unix'] = time.time()
    result['gpu_hours_elapsed'] = (time.time() - float(os.environ['ACCURACY_STARTED_AT'])) / 3600
    result['gpu_hours_maximum'] = 8
    write_json(path, result)
    return result


def should_stop(step, now, deadline, seconds_per_step, save_every):
    return now >= deadline or (step > 0 and step % save_every == 0
                              and now + save_every * seconds_per_step + 30 >= deadline)


def phase_seconds_left(started, now, arms_left):
    remaining = BUDGET_SECONDS - (now - started) - EVAL_RESERVE - SAFETY_SECONDS
    return max(0, remaining / arms_left)


def complete_checkpoints(directory):
    result = {}
    for folder in directory.glob('checkpoint-*'):
        try:
            step = int(folder.name.split('-')[-1])
            state = read(folder / 'trainer_state.json')
        except (ValueError, FileNotFoundError, json.JSONDecodeError):
            continue
        weights = folder / 'pytorch_model.bin'
        if step == state.get('global_step') and weights.is_file() and weights.stat().st_size > 0:
            result[step] = weights
    return result


def evaluation_steps(first, second):
    common = sorted(set(first) & set(second))
    if not common:
        raise ValueError('No complete matching checkpoints; refusing unmatched comparison')
    return sorted({step for step in common if step % 500 == 0} | {common[-1]})[-3:]


def select_model(scores, parent_accuracy, include_parent=True):
    choices=[(score,step,arm) for arm,values in scores.items() for step,score in values.items()]
    if include_parent:
        choices.append((parent_accuracy,0,'parent3500'))
    if not choices:
        raise ValueError('No validation scores')
    score,step,arm=min(choices,key=lambda item:(-item[0],item[1],item[2]))
    return arm,step


def verify_code(plan):
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    dirty=subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True).strip()
    script=ROOT/'tool_selection/scripts/perlmutter_single_call_accuracy.slurm'
    if commit!=plan['git_commit'] or dirty or sha256(script)!=plan['script_sha256']:
        raise ValueError('Experiment source changed after planning; refusing a different queued run')


def snapshots(manifest):
    rows = list(data.parent_rows(ROOT / 'data/raw_datasets' / refined.DIAGNOSTIC / 'train.parquet'))
    write_json(PLAN_DIR / 'diagnostic_rows.json', rows)
    groups = defaultdict(list)
    for row in data.parent_rows(ROOT / 'data/raw_datasets' / refined.VERSION / 'val.parquet'):
        if row['num_tools'] in (4,8,16,24):
            groups[(row['num_tools'], bool(row['anonymous']))].append(row)
    if len(groups) != 8 or min(map(len, groups.values())) < 16:
        raise ValueError('Need 16 validation rows in each size/name group')
    rng = random.Random(5470)
    validation = [row for key in sorted(groups) for row in rng.sample(groups[key], 16)]
    write_json(PLAN_DIR / 'validation_rows.json', validation)
    return {'diagnostic_rows.json': sha256(PLAN_DIR / 'diagnostic_rows.json'),
            'validation_rows.json': sha256(PLAN_DIR / 'validation_rows.json')}


def submit():
    record_path = PLAN_DIR / 'submission.json'
    if record_path.exists():
        raise ValueError('Submission already attempted. Inspect submission.json and sacct; no automatic duplicate/retry.')
    refined.prepare()  # CPU only; reuses the verified source-count preparation.
    manifest = read(PLAN_DIR / 'manifest.json')
    data.verify_prepared(manifest, ROOT)
    if not manifest['ready'] or manifest['new_experiment_gpu_hours_maximum'] != 8:
        raise ValueError('Preparation is not ready for the authorized eight-hour job')
    if sha256(refined.REVIEW)!=manifest['review_sha256']:
        raise ValueError('Diagnostic review changed after preparation')
    from tool_selection.jamal_data import EVAL_FILES,load_checksums
    evaluation=Path(os.environ['PSCRATCH'])/'tool-lora-data/eval'
    checksums=load_checksums()
    for name in EVAL_FILES:
        if sha256(evaluation/name)!=checksums[name]:
            raise ValueError('Frozen official evaluation file mismatch: '+name)
    checkpoint = Path(manifest['starting_checkpoint'])
    if sha256(checkpoint) != refined.CHECKPOINT_SHA256:
        raise ValueError('Starting model differs from the preserved 3500-step pilot')
    script = ROOT / 'tool_selection/scripts/perlmutter_single_call_accuracy.slurm'
    snapshot_hashes = snapshots(manifest)
    plan = {'budget_seconds_maximum': BUDGET_SECONDS, 'gpus': 1,
            'starting_checkpoint': str(checkpoint), 'starting_checkpoint_sha256': sha256(checkpoint),
            'preparation_sha256': sha256(PLAN_DIR / 'manifest.json'),
            'snapshot_sha256': snapshot_hashes, 'target_additional_steps_per_arm': TARGET_STEPS,
            'inherited_training_steps': 3500, 'script_sha256': sha256(script),
            'git_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    verify_code(plan)
    dry = subprocess.run(['sbatch','--test-only']+SUBMIT_FLAGS+[str(script)],cwd=ROOT,text=True,capture_output=True)
    write_json(PLAN_DIR / 'scheduler_preflight.json', {'returncode':dry.returncode,'stdout':dry.stdout,'stderr':dry.stderr})
    if dry.returncode:
        raise RuntimeError('Slurm preflight failed before GPU allocation: ' + dry.stderr)
    write_json(PLAN_DIR / 'job_plan.json', plan)
    with record_path.open('x') as stream:
        json.dump({'phase':'submitting','plan':plan,'created_at_unix':time.time()},stream,indent=2)
    try:
        result = subprocess.check_output(['sbatch','--parsable']+SUBMIT_FLAGS+[str(script)],cwd=ROOT,text=True).strip()
        job = result.split(';',1)[0]
        if not job.isdigit():
            raise ValueError('Unexpected sbatch response: ' + result)
        write_json(record_path, {'phase':'submitted','job_id':job,'plan':plan,'submitted_at_unix':time.time()})
    except Exception:
        # Preserve the lock: sbatch may have succeeded before a connection failed.
        raise
    print('Accuracy job ID: ' + job, flush=True)
    print('One A100 80 GB; eight-hour TOTAL ceiling; no automatic retry.',flush=True)
    print('Monitor: .venv/bin/python -m tool_selection.single_call_train monitor ' + job,flush=True)


def train(arm, deadline):
    import yaml
    from transformers import TrainerCallback
    import ctx_to_lora.trainer as trainers
    diagnostic = arm == 'diagnostic'
    maximum, interval = (100,100) if diagnostic else (TARGET_STEPS,250)
    version = refined.DIAGNOSTIC if diagnostic else ARMS[arm]
    config = yaml.safe_load((ROOT / 'configs/tool_sel/d2l_tool_sel_ce.yaml').read_text())
    config.update(from_pretrained_checkpoint=read(PLAN_DIR/'job_plan.json')['starting_checkpoint'],
                  train_ds_names=[version+'/train.parquet'], max_steps=maximum,
                  save_steps=interval, save_total_limit=8, dataloader_num_workers=0,
                  dataloader_prefetch_factor=None, logging_dir='single_call_'+arm,
                  notes='Additional adaptation from query-only step3500; eight GPU-hour total experiment cap.')
    config_path = job_root() / arm / 'config.yaml'
    config_path.parent.mkdir(parents=True,exist_ok=True)
    config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    arm_state = config_path.parent / 'training_status.json'
    exposure={'contexts':0,'input_tokens':0,'context_tokens':0}
    class Progress(TrainerCallback):
        def on_train_begin(self,args,state,control,**kwargs):
            self.started = time.time()
            write_json(arm_state,{'phase':'training','output_dir':str((ROOT/args.output_dir).resolve()),'step':state.global_step})
            status(phase='training_'+arm,arm=arm,step=state.global_step,target_steps=maximum)
        def on_step_end(self,args,state,control,**kwargs):
            rate=(time.time()-self.started)/max(1,state.global_step)
            stop=should_stop(state.global_step,time.time(),deadline,rate,interval)
            if state.global_step%50==0 or stop:
                record=read(arm_state)
                record.update(step=state.global_step,seconds_per_step=rate,epoch=state.epoch,exposure=dict(exposure))
                write_json(arm_state,record)
                status(phase='training_'+arm,arm=arm,step=state.global_step,target_steps=maximum,
                       seconds_per_step=rate,eta_seconds=max(0,maximum-state.global_step)*rate)
                print('ACCURACY_PROGRESS arm={} step={}/{} sec_per_step={:.2f} ETA={:.2f}h GPU_hours={:.2f}/8'.format(
                    arm,state.global_step,maximum,rate,max(0,maximum-state.global_step)*rate/3600,
                    (time.time()-float(os.environ['ACCURACY_STARTED_AT']))/3600),flush=True)
            if stop:
                control.should_training_stop=True
                control.should_save=True
            return control
        def on_train_end(self,args,state,control,**kwargs):
            record=read(arm_state)
            record.update(phase='trained',step=state.global_step,epoch=state.epoch,exposure=dict(exposure))
            write_json(arm_state,record)
    original=trainers.CrossEntropyTrainer
    class AccuracyTrainer(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.add_callback(Progress())
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            if num_items_in_batch is not None:
                exposure['contexts']+=inputs['n_ctx_chunks'].numel()
                exposure['input_tokens']+=inputs['input_ids'].numel()
                exposure['context_tokens']+=inputs['ctx_ids'].numel()
            return super().compute_loss(model,inputs,return_outputs,num_items_in_batch)
    trainers.CrossEntropyTrainer=AccuracyTrainer
    sys.argv=[str(ROOT/'train.py'),str(config_path)]
    runpy.run_path(str(ROOT/'train.py'),run_name='__main__')
    record=read(arm_state)
    import torch
    record['peak_gpu_memory_bytes']=int(torch.cuda.max_memory_allocated())
    log=Path(record['output_dir'])/'debug.log'
    if log.is_file():
        markers=('Total samples before packing','Packed dataset length','Avg. # of samples','Skipping item','Skipped ')
        record['packing_log']=[line for line in log.read_text(errors='replace').splitlines() if any(m in line for m in markers)]
    write_json(arm_state,record)


def summarize_sample(mode,predictions):
    key='correct_for_remapped_catalog' if mode=='rotated_anonymous' else 'correct'
    correct=sum(r[key] for r in predictions)
    result={'n':len(predictions),'correct':correct,
            'accuracy':correct/len(predictions) if predictions else None,'predictions':predictions}
    if mode=='rotated_anonymous':
        result['original_reference_adherence']=sum(r['correct'] for r in predictions)/len(predictions) if predictions else None
        result['reference_note']='Primary accuracy follows the rotated catalog definitions; original-reference adherence measures keeping the old alias.'
    return result


def sample_eval(checkpoint, rows_path, output, controls=False):
    from tool_selection.eval_adapter import AdapterRunner
    from tool_selection.jamal_data import EvalRecord
    rows=read(rows_path)
    runner=AdapterRunner(Path(checkpoint),5470,False)
    results={}
    modes=['correct_adapter','no_adapter','rotated_anonymous'] if controls else ['correct_adapter']
    original=runner.model.internalize
    for mode in modes:
        predictions=[]
        for i,row in enumerate(rows):
            if mode=='rotated_anonymous' and not row['anonymous']:
                continue
            tools=[json.loads(line) for line in row['context'].splitlines() if line.strip()]
            record=EvalRecord(file='sample.jsonl',index=i,query=row['prompts'][0].split('\n\nUser request: ',1)[-1],
                              tools=tuple(tools),correct_tool=row['responses'][0])
            if mode=='no_adapter':
                runner.model.internalize=lambda text: None
            elif mode=='rotated_anonymous':
                shifted=[]
                for j,tool in enumerate(tools):
                    shifted.append(dict(tool,function=dict(tools[(j+1)%len(tools)]['function'],name=tool['function']['name'])))
                context='\n'.join(json.dumps(tool,ensure_ascii=False) for tool in shifted)
                runner.model.internalize=lambda text, context=context: original(context)
            else:
                runner.model.internalize=original
            prediction=runner.predict(record)
            prediction['source_uid']=row['uid']
            prediction['anonymous']=bool(row['anonymous'])
            prediction['candidate_token_ids']={name:runner.tokenizer.encode(name,add_special_tokens=False)
                                               for name in record.tool_names}
            if mode=='rotated_anonymous':
                names=[t['function']['name'] for t in tools]
                remapped=names[(names.index(record.correct_tool)-1)%len(names)]
                prediction['remapped_reference']=remapped
                prediction['correct_for_remapped_catalog']=prediction['predicted_tool']==remapped
            predictions.append(prediction)
            if len(predictions)%16==0:
                status(evaluation_heartbeat={'mode':mode,'completed':len(predictions),'snapshot':str(rows_path)})
        results[mode]=summarize_sample(mode,predictions)
    runner.model.internalize=original
    write_json(output,{'checkpoint':str(checkpoint),'snapshot_sha256':sha256(rows_path),
                       'selection_mode':'candidate_constrained','prompt_version':'adapter_query_only_v1',
                       'no_flash_attn':True,'results':results})


def run_child(arguments, deadline):
    verify_code(read(PLAN_DIR/'job_plan.json'))
    if deadline-time.time()<30:
        raise RuntimeError('Insufficient reserved time for phase; refusing an over-budget start')
    process=subprocess.Popen([sys.executable]+arguments,cwd=ROOT,start_new_session=True)
    try:
        code=process.wait(timeout=max(1,deadline-time.time()))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()
        raise RuntimeError('Phase reached its reserved time limit')
    if code:
        raise RuntimeError('Phase failed with exit code {}'.format(code))


def run():
    plan=read(PLAN_DIR/'job_plan.json')
    verify_code(plan)
    if plan['budget_seconds_maximum']!=BUDGET_SECONDS or plan['gpus']!=1:
        raise ValueError('Allocation plan differs from authorized one-GPU/eight-hour budget')
    if sha256(PLAN_DIR/'manifest.json')!=plan['preparation_sha256']:
        raise ValueError('Prepared data manifest changed')
    for name,digest in plan['snapshot_sha256'].items():
        if sha256(PLAN_DIR/name)!=digest:
            raise ValueError('Reviewed evaluation snapshot changed')
    data.verify_prepared(read(PLAN_DIR/'manifest.json'),ROOT)
    if sha256(Path(plan['starting_checkpoint']))!=plan['starting_checkpoint_sha256']:
        raise ValueError('Warm-start model changed')
    root=job_root()
    root.mkdir(parents=True,exist_ok=True)
    write_json(root/'job_plan.json',plan)
    write_json(root/'preparation.json',read(PLAN_DIR/'manifest.json'))
    started=float(os.environ['ACCURACY_STARTED_AT'])
    end=started+BUDGET_SECONDS-SAFETY_SECONDS
    checkpoint=Path(plan['starting_checkpoint'])
    status(phase='diagnostic_before_training',job_id=os.environ['SLURM_JOB_ID'],started_at_unix=started,
           inherited_training_steps=3500,starting_checkpoint=str(checkpoint))
    run_child(['-m','tool_selection.single_call_train','sample-eval','--checkpoint',str(checkpoint),
               '--rows',str(PLAN_DIR/'diagnostic_rows.json'),'--output',str(root/'diagnostic_before.json'),'--controls'],
              min(end,time.time()+15*60))
    deadline=min(end,time.time()+40*60)
    run_child(['-m','tool_selection.single_call_train','train','--arm','diagnostic','--deadline',str(deadline-30)],deadline)
    checkpoints=complete_checkpoints(Path(read(root/'diagnostic/training_status.json')['output_dir']))
    if not checkpoints:
        raise ValueError('No complete diagnostic checkpoint')
    run_child(['-m','tool_selection.single_call_train','sample-eval','--checkpoint',str(checkpoints[max(checkpoints)]),
               '--rows',str(PLAN_DIR/'diagnostic_rows.json'),'--output',str(root/'diagnostic_after.json')],min(end,time.time()+10*60))
    fit=read(root/'diagnostic_after.json')['results']['correct_adapter']['accuracy']
    status(diagnostic_fit_accuracy=fit)
    if fit<0.75:
        status(phase='stopped_diagnostic',finished_at_unix=time.time(),reason='Tiny fitting check below 75%; inspect predictions before scaling. This alone does not prove a software bug.')
        print('Stopped after the small diagnostic; fitting accuracy {:.1f}%.'.format(100*fit),flush=True)
        return
    status(phase='evaluating_parent_validation')
    run_child(['-m','tool_selection.single_call_train','sample-eval','--checkpoint',str(checkpoint),
               '--rows',str(PLAN_DIR/'validation_rows.json'),'--output',str(root/'parent_validation.json')],min(end,time.time()+15*60))
    paths={}
    for i,arm in enumerate(ARMS):
        allowance=phase_seconds_left(started,time.time(),len(ARMS)-i)
        if allowance<20*60:
            raise RuntimeError('Insufficient training budget remaining; no new arm started')
        deadline=time.time()+allowance
        status(phase='initializing_'+arm,arm=arm)
        run_child(['-m','tool_selection.single_call_train','train','--arm',arm,'--deadline',str(deadline-45)],deadline)
        paths[arm]=complete_checkpoints(Path(read(root/arm/'training_status.json')['output_dir']))
    steps=evaluation_steps(paths['single_call'],paths['random_control'])
    status(validation_steps_requested=steps)
    scores={arm:{} for arm in ARMS}
    for step in steps:
        if all(scores.values()) and end-time.time()<70*60:
            status(validation_truncated_for_official_reserve=True)
            break
        for arm in ARMS:
            status(phase='validation_'+arm,validation_step=step)
            output=root/'validation'/arm/('step'+str(step)+'.json')
            run_child(['-m','tool_selection.single_call_train','sample-eval','--checkpoint',str(paths[arm][step]),
                       '--rows',str(PLAN_DIR/'validation_rows.json'),'--output',str(output)],
                      min(end-60*60,time.time()+10*60))
            scores[arm][step]=read(output)['results']['correct_adapter']['accuracy']
    parent_accuracy=read(root/'parent_validation.json')['results']['correct_adapter']['accuracy']
    selected_arm,selected=select_model(scores,parent_accuracy)
    # Keep a matched-step final comparison. If the parent wins validation, also
    # score the best NEW arm/step for diagnostic value, clearly label selection.
    evaluated=selected or select_model(scores,parent_accuracy,include_parent=False)[1]
    status(validation_scores=scores,parent_validation_accuracy=parent_accuracy,
           selected_additional_step=selected,matched_evaluation_additional_step=evaluated,
           selected_model=selected_arm,selected_checkpoint=str(checkpoint if selected==0 else paths[selected_arm][selected]))
    for arm in ARMS:
        status(phase='official_evaluation_'+arm)
        run_child(['-m','tool_selection.eval_adapter','--checkpoint',str(paths[arm][evaluated]),
                   '--experiment-id',arm,'--tag','additional'+str(evaluated),
                   '--data-dir',str(Path(os.environ['PSCRATCH'])/'tool-lora-data/eval'),
                   '--output-root',str(root/'official'),'--no-flash-attn'],end)
    from tool_selection.preserve_pilot import comparison
    def summary(arm):
        files=list((root/'official'/arm).glob('*/summary.json'))
        if len(files)!=1:
            raise ValueError('Expected exactly one complete official run per arm')
        return files[0]
    report=comparison(summary('random_control'),summary('single_call'))
    def rename(obj):
        if isinstance(obj,dict):
            return {k.replace('jimmy','random_control').replace('pilot','single_call'):rename(v) for k,v in obj.items()}
        if isinstance(obj,list):
            return [rename(v) for v in obj]
        return obj
    report=rename(report)
    report.update(job_id=os.environ['SLURM_JOB_ID'],inherited_training_steps=3500,
                  matched_additional_step=evaluated,selected_additional_step=selected,
                  selected_model=selected_arm,
                  selected_checkpoint=str(checkpoint if selected==0 else paths[selected_arm][selected]),
                  parent_validation_accuracy=parent_accuracy,validation_scores=scores,
                  caveat='One additional-adaptation experiment from an existing 3500-step model. Source-single-call proxy plus quality screens; not proof of pure single-intent labels. Equal steps and matched dataset size do not ensure equal token exposure. Existing validation is name-disjoint, not definition-disjoint. Cluster interval is exploratory.')
    write_json(root/'comparison.json',report)
    for arm in ARMS:
        shutil_target=root/(arm+'_evaluated_checkpoint.json')
        write_json(shutil_target,{'checkpoint':str(paths[arm][evaluated]),'additional_steps':evaluated,
                                  'inherited_training_steps':3500})
    status(phase='complete',finished_at_unix=time.time(),results={
        'random_control_accuracy':report['random_control_accuracy_percent']/100,
        'single_call_accuracy':report['single_call_accuracy_percent']/100},
        report=str(root/'comparison.json'))
    print('ACCURACY_COMPLETE control={:.3f}% single_call={:.3f}%; total GPU-hours={:.2f}/8'.format(
        report['random_control_accuracy_percent'],report['single_call_accuracy_percent'],
        status()['gpu_hours_elapsed']),flush=True)


def monitor(job):
    path=job_root(job)/'status.json'
    if not path.exists():
        print('No status yet; check squeue -j '+job+' for queue state.')
        return
    state=read(path)
    end=state.get('finished_at_unix',time.time())
    used=(end-state['started_at_unix'])/3600
    print('Job {} | {} | {:.2f}/8 GPU-hours'.format(job,state['phase'],used))
    if 'step' in state:
        print('Last training update: {} / {} additional steps; inherited model: 3500 steps.'.format(state['step'],state.get('target_steps')))
    if state['phase'].startswith('training_') and 'eta_seconds' in state:
        print('Estimated time to current arm target: {:.2f} hours; budget may stop earlier.'.format(state['eta_seconds']/3600))
    if 'diagnostic_fit_accuracy' in state:
        print('Tiny fitting check: {:.1f}%'.format(100*state['diagnostic_fit_accuracy']))
    if 'results' in state:
        print(json.dumps(state['results'],indent=2))
    if 'selected_model' in state:
        print('Validation-selected model: {} at {} additional steps.'.format(state['selected_model'],state['selected_additional_step']))
    print('Last update {:.0f} seconds ago.'.format(time.time()-state['updated_at_unix']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('submit');commands.add_parser('run')
    train_parser=commands.add_parser('train')
    train_parser.add_argument('--arm',choices=['diagnostic']+list(ARMS),required=True)
    train_parser.add_argument('--deadline',type=float,required=True)
    evaluation=commands.add_parser('sample-eval')
    evaluation.add_argument('--checkpoint',required=True)
    evaluation.add_argument('--rows',type=Path,required=True)
    evaluation.add_argument('--output',type=Path,required=True)
    evaluation.add_argument('--controls',action='store_true')
    mon=commands.add_parser('monitor');mon.add_argument('job')
    args=parser.parse_args()
    if args.command=='submit':submit()
    elif args.command=='run':run()
    elif args.command=='train':train(args.arm,args.deadline)
    elif args.command=='sample-eval':sample_eval(args.checkpoint,args.rows,args.output,args.controls)
    else:monitor(args.job)


if __name__=='__main__':
    child=len(sys.argv)>1 and sys.argv[1] in ('train','sample-eval')
    code=0
    try:
        main()
    except Exception:
        traceback.print_exc()
        code=1
        if 'SLURM_JOB_ID' in os.environ and 'ACCURACY_STARTED_AT' in os.environ:
            status(phase='failed',failed_command=sys.argv[1],finished_at_unix=time.time())
    if child:
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
    sys.exit(code)
