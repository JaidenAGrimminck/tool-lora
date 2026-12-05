"""One nine-GPU-hour continuation of a fixed model, using validation only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from tool_selection import validation_continuation as core

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT.parent/'tool-lora-validation-continuation'
PLAN=ROOT/'tmp/extended_continuation'
MAX_SECONDS=9*3600
TARGET_NEW_UPDATES=3000
SAFETY_SECONDS=10*60
START_CHECKPOINT=Path('/global/cfs/cdirs/m4999/farhan-data/farhan-validation-continuation/job-62627653/backup-20261205T064900Z/checkpoints/filtered/checkpoint-1500')
START_SHA='6bda33e64bb27eed4a40b2db5582403d261ec9d4fed77d6a7a73a9a5de31a49e'
INHERITED_TOOL_UPDATES=3500
START_FILTERED_STEP=1500
START_TOTAL_UPDATES=5000


def job_root(job=None):
    return ROOT/'extended_outputs'/('job-'+str(job or os.environ['SLURM_JOB_ID']))


def status(**values):
    path=job_root()/'status.json'
    result=core.read(path) if path.exists() else {}
    result.update(values)
    result.setdefault('started_at_unix',float(os.environ['EXTENDED_STARTED_AT']))
    result['updated_at_unix']=time.time()
    result['gpu_hours_maximum']=9
    core.write(path,result)
    return result


def configure_core():
    core.PLAN=PLAN
    core.job_root=job_root
    core.status=status
    core.ADDITIONAL_STEPS=TARGET_NEW_UPDATES


def verify_source(plan):
    core.verify_code(plan)
    if plan['maximum_gpu_seconds']!=MAX_SECONDS or plan['mode']!='continuation_only' or not plan.get('resume_epoch_boundary_fix'):
        raise ValueError('Experiment scope/budget differs from the authorized continuation')


def prepare():
    if (PLAN/'submission.json').exists():
        raise ValueError('Submission already attempted; inspect receipt and sacct before any retry')
    if (PLAN/'plan.json').exists():
        plan=core.read(PLAN/'plan.json');verify_source(plan)
        core.check_files(plan['source_files'],content=True)
        core.check_files(plan['snapshots'],content=True)
        return plan
    import datasets
    from importlib.metadata import version
    previous=core.read(PREVIOUS/'tmp/validation_continuation/plan.json')
    versions={name:version(name) for name in previous['versions']}
    if versions!=previous['versions']:
        raise ValueError('Environment versions differ from the verified continuation environment')
    print('CPU preflight: verifying the saved5000-step full resume checkpoint; no GPU requested.',flush=True)
    checkpoint=core.checkpoint_record(START_CHECKPOINT)
    if checkpoint['step']!=START_FILTERED_STEP or checkpoint['files']['pytorch_model.bin']['sha256']!=START_SHA:
        raise ValueError('Starting checkpoint is not the verified5000-step model')
    if abs(checkpoint['epoch']-START_FILTERED_STEP*8/core.EXPECTED_PACKED_LENGTH)>1/core.EXPECTED_PACKED_LENGTH:
        raise ValueError('Starting epoch/data progression differs from the prior run')
    source={str(Path(checkpoint['directory'])/name):record for name,record in checkpoint['files'].items()}
    # Reuse exact data/order. Old optimizer states and unrelated model weights are not dependencies.
    for path,record in previous['source_files'].items():
        if '/data/processed_datasets/' in path or '/data/raw_datasets/' in path:
            source[path]=record
    print('CPU preflight: verifying unchanged training data and exact Arrow caches.',flush=True)
    core.check_files(source,content=True)
    caches={}
    for label,record in previous['caches'].items():
        expected=core.EXPECTED_PACKED_LENGTH if label=='packed' else 60284
        loaded=core.inspect_cache(record['directory'],datasets.load_from_disk,expected)
        if loaded['fingerprint']!=record['fingerprint'] or loaded['saved_fingerprint']!=record['saved_fingerprint']:
            raise ValueError('Preserved cache metadata/order differs: '+label)
        caches[label]=loaded
    PLAN.mkdir(parents=True,exist_ok=True)
    snapshots={}
    for name in ('selection','confirmation'):
        old=PREVIOUS/'tmp/validation_continuation'/(name+'.json')
        expected=previous['snapshots'][str(old)]['sha256']
        if core.sha256(old)!=expected:
            raise ValueError('Previous validation snapshot changed: '+name)
        new=PLAN/(name+'.json')
        if new.exists() and core.sha256(new)!=expected:
            raise ValueError('Existing new validation snapshot differs')
        if not new.exists():shutil.copy2(old,new)
        snapshots[str(new)]={'sha256':core.sha256(new),'bytes':new.stat().st_size,'mtime_ns':new.stat().st_mtime_ns}
    graphs={}
    for name in ('training-and-validation.png','official-evaluation-reporting-only.png'):
        path=ROOT/'reports/training_review_20261205'/name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError('Pre-training graph is missing: '+name)
        graphs[name]={'sha256':core.sha256(path),'bytes':path.stat().st_size}
    plan={'mode':'continuation_only','maximum_gpu_seconds':MAX_SECONDS,'gpus':1,
          'git_commit':core.git_commit(),'versions':versions,'source_files':source,'snapshots':snapshots,
          'candidates':{'start':checkpoint},'caches':caches,'original_config':previous['original_config'],
          'starting_checkpoint':str(START_CHECKPOINT/'pytorch_model.bin'),'starting_total_tool_updates':START_TOTAL_UPDATES,
          'target_new_updates':TARGET_NEW_UPDATES,'target_total_tool_updates':START_TOTAL_UPDATES+TARGET_NEW_UPDATES,
          'learning_rate':1e-5,'save_total_limit':16,'save_every_updates':250,
          'resume_epoch_boundary_fix':True,
          'validation_every_saved_updates':500,'development_examples':512,'reporting_validation_examples':842,
          'notes':'Nine-hour continuation only; exact full-state resume from5000; same1e-5 LR/data/packing; validation selection only.',
          'official_inputs_accessed':False,'graphs_created_before_submission':True,'pre_training_graphs':graphs,
          'validation_scope':'The842 reporting rows were previously measured; they are reused validation, not a new untouched confirmation/test set.'}
    core.write(PLAN/'plan.json',plan)
    print('Prepared continuation only: up to3000 new updates, same1e-5 LR. Official evaluation is not accessed.',flush=True)
    return plan


def submit():
    plan=prepare();verify_source(plan)
    script=ROOT/'tool_selection/scripts/perlmutter_extended_continuation.slurm'
    flags=['--nodes=1','--ntasks=1','--gpus=1','--gpus-per-task=1','--cpus-per-task=32',
           '--time=09:00:00','--no-requeue',str(script)]
    check=subprocess.run(['sbatch','--test-only']+flags,cwd=ROOT,text=True,capture_output=True)
    core.write(PLAN/'scheduler_preflight.json',{'returncode':check.returncode,'stdout':check.stdout,'stderr':check.stderr})
    if check.returncode:raise RuntimeError(check.stderr)
    with (PLAN/'submission.json').open('x') as stream:
        json.dump({'phase':'submitting','maximum_gpu_hours':9},stream)
    reply=subprocess.check_output(['sbatch','--parsable']+flags,cwd=ROOT,text=True).strip()
    job=reply.split(';')[0]
    if not job.isdigit():raise RuntimeError('Unexpected scheduler response; inspect receipt before retry')
    core.write(PLAN/'submission.json',{'phase':'submitted','job_id':job,'maximum_gpu_hours':9,'git_commit':plan['git_commit']})
    print('Extended continuation job ID: '+job,flush=True)
    print('One A10080GB; NINE GPU-hours total cap; continuation only; no official evaluation.',flush=True)


def child(arguments,deadline):
    verify_source(core.read(PLAN/'plan.json'))
    if deadline-time.time()<30:raise RuntimeError('Insufficient reserved time to start phase')
    process=subprocess.Popen([sys.executable,'-m','tool_selection.extended_continuation']+arguments,
                             cwd=ROOT,start_new_session=True)
    try:code=process.wait(timeout=max(1,deadline-time.time()))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGTERM)
        try:process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait()
        raise RuntimeError('Phase reached its reserved time limit; saved artifacts remain available')
    if code:raise RuntimeError('Phase failed with exit code '+str(code))


def complete_checkpoints(directory):
    result={}
    for path in Path(directory).glob('checkpoint-*'):
        try:
            state=core.read(path/'trainer_state.json');step=int(state['global_step'])
            if path.name=='checkpoint-'+str(step) and (path/'pytorch_model.bin').stat().st_size:
                result[step]=path/'pytorch_model.bin'
        except (FileNotFoundError,ValueError,KeyError):continue
    return result


def candidate_steps(available):
    valid=sorted(step for step in available if step>START_FILTERED_STEP)
    if not valid:return []
    grid=[step for step in valid if (step-START_FILTERED_STEP)%500==0]
    # Check latest first so the completed continuation is measured if time is tight.
    return [valid[-1]]+[step for step in grid if step!=valid[-1]]


def select_checkpoint(scores):
    # Keys are actual filtered-stage steps; ties retain the earlier checkpoint.
    return min(scores,key=lambda step:(-scores[step],int(step)))


def preserve(root,selected,latest,report):
    destination=Path('/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation')/root.name
    staging=destination.with_name(destination.name+'.partial')
    if destination.exists() or staging.exists():raise ValueError('Backup destination already exists; refusing overwrite')
    staging.mkdir(parents=True)
    files={}
    def copy(source,name):
        target=staging/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        checksum=core.sha256(source)
        if core.sha256(target)!=checksum:raise ValueError('Backup checksum mismatch: '+name)
        files[name]={'source':str(source),'sha256':checksum,'bytes':target.stat().st_size}
    for label,weights in {'selected':selected,'latest':latest}.items():
        for name in core.CHECKPOINT_FILES:
            path=weights.parent/name
            if not path.is_file():raise ValueError('Full resume state missing at backup: '+str(path))
            copy(path,'checkpoints/'+label+'/'+weights.parent.name+'/'+name)
    for source in sorted(root.rglob('*')):
        if source.is_file() and source.suffix in ('.json','.jsonl','.yaml','.txt'):
            copy(source,'results/'+str(source.relative_to(root)))
    run=latest.parent.parent
    for name in ('args.yaml','cli_args.yaml','debug.log'):
        if (run/name).is_file():copy(run/name,'training/'+name)
    log=ROOT/('extended-continuation-'+root.name.removeprefix('job-')+'.out')
    if log.is_file():copy(log,'logs/slurm.out')
    core.write(staging/'backup_manifest.json',{'selected_total_tool_updates':report['selected_total_tool_updates'],
          'selected_source':str(selected),'latest_source':str(latest),'official_inputs_accessed':False,'files':files})
    staging.rename(destination)
    return destination


def run():
    plan=core.read(PLAN/'plan.json');verify_source(plan)
    core.check_files(plan['source_files']);core.check_files(plan['snapshots'],content=True)
    root=job_root();root.mkdir(parents=True,exist_ok=True)
    core.write(root/'plan.json',plan)
    started=float(os.environ['EXTENDED_STARTED_AT']);end=started+MAX_SECONDS-SAFETY_SECONDS
    status(phase='baseline_validation',starting_total_updates=5000,target_total_updates=8000)
    baseline=root/'selection/start1500.json'
    child(['evaluate','--checkpoint',plan['starting_checkpoint'],'--snapshot',str(PLAN/'selection.json'),'--output',str(baseline)],
          min(end-7*3600,time.time()+40*60))
    scores={START_FILTERED_STEP:core.read(baseline)['accuracy']}
    status(phase='continued_training',validation_scores=scores)
    # One uninterrupted resume avoids restarting at intermediate epoch boundaries.
    training_deadline=min(time.time()+6*3600,end-150*60)
    if training_deadline-time.time()<30*60:raise RuntimeError('Insufficient training reserve; no model update started')
    child(['train','--deadline',str(training_deadline-45)],training_deadline)
    training=core.read(root/'training_status.json')
    paths=complete_checkpoints(training['output_dir'])
    steps=candidate_steps(paths)
    if not steps:raise RuntimeError('No new complete continuation checkpoint')
    latest=paths[max(paths)]
    for step in steps:
        if len(scores)>1 and end-time.time()<85*60:
            status(validation_truncated_for_reporting_reserve=True);break
        status(phase='checkpoint_validation',validation_step=step,validation_total_tool_updates=INHERITED_TOOL_UPDATES+step)
        output=root/'selection'/('step'+str(step)+'.json')
        child(['evaluate','--checkpoint',str(paths[step]),'--snapshot',str(PLAN/'selection.json'),'--output',str(output)],
              min(end-70*60,time.time()+35*60))
        scores[step]=core.read(output)['accuracy']
        status(validation_scores=scores)
    selected_step=select_checkpoint(scores)
    selected=Path(plan['starting_checkpoint']) if selected_step==START_FILTERED_STEP else paths[selected_step]
    report={'scope':'training-derived validation only','official_inputs_accessed':False,
            'starting_total_tool_updates':5000,'new_updates_completed':training['step']-START_FILTERED_STEP,
            'latest_total_tool_updates':INHERITED_TOOL_UPDATES+training['step'],
            'selection_examples':512,'selection_validation_scores':scores,'selected_filtered_step':selected_step,
            'selected_total_tool_updates':INHERITED_TOOL_UPDATES+selected_step,'selected_checkpoint':str(selected),
            'latest_checkpoint':str(latest),'learning_rate':1e-5,'reporting_validation':{},
            'caveat':'The512 development rows determine checkpoint selection. The842 reporting rows have been measured previously and are not a fresh untouched holdout. No official evaluation is run.'}
    core.write(root/'report.json',report)
    if end-time.time()>=70*60:
        references={'start5000':plan['starting_checkpoint'],'selected':str(selected)}
        for name,weights in references.items():
            status(phase='reporting_validation_'+name)
            output=root/'reporting_validation'/(name+'.json')
            if name=='selected' and selected==Path(plan['starting_checkpoint']):
                output.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/'reporting_validation/start5000.json',output)
            else:
                try:
                    child(['evaluate','--checkpoint',weights,'--snapshot',str(PLAN/'confirmation.json'),'--output',str(output)],
                          min(end,time.time()+32*60))
                except RuntimeError as exc:
                    report['reporting_validation_status']='partial_or_failed_optional_phase'
                    report['reporting_validation_reason']=str(exc);break
            report['reporting_validation'][name]=core.read(output)['accuracy']
            core.write(root/'report.json',report)
        else:report['reporting_validation_status']='complete'
    else:report['reporting_validation_status']='skipped_to_preserve_budget'
    core.write(root/'report.json',report)
    status(phase='backing_up',selected_total_tool_updates=report['selected_total_tool_updates'])
    shared=preserve(root,selected,latest,report)
    report.update(shared_backup=str(shared),gpu_hours_elapsed=(time.time()-started)/3600)
    core.write(root/'report.json',report)
    status(phase='complete',finished_at_unix=time.time(),results=report)
    shutil.copy2(root/'report.json',shared/'results/report.json')
    shutil.copy2(root/'status.json',shared/'results/status.json')
    # Refresh hashes for the final complete status/report copied after backup creation.
    manifest=core.read(shared/'backup_manifest.json')
    for name in ('results/report.json','results/status.json'):
        manifest['files'][name]['sha256']=core.sha256(shared/name)
        manifest['files'][name]['bytes']=(shared/name).stat().st_size
    core.write(shared/'backup_manifest.json',manifest)
    print('EXTENDED_CONTINUATION_COMPLETE '+json.dumps(report),flush=True)


def monitor(job):
    path=job_root(job)/'status.json'
    if not path.exists():print('No status yet; check squeue -j '+job);return
    current=core.read(path)
    used=(current.get('finished_at_unix',time.time())-current['started_at_unix'])/3600
    print('Job {} | {} | {:.2f}/9 GPU-hours'.format(job,current['phase'],used))
    for name in ('new_updates','target_new_updates','eta_seconds','validation_progress','validation_total_tool_updates',
                 'validation_scores','selected_total_tool_updates','results','reason'):
        if name in current:print(name+': '+json.dumps(current[name]))
    print('Last update {:.0f} seconds ago.'.format(time.time()-current['updated_at_unix']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('submit');commands.add_parser('run')
    trainer=commands.add_parser('train');trainer.add_argument('--deadline',type=float,required=True)
    evaluation=commands.add_parser('evaluate')
    evaluation.add_argument('--checkpoint',required=True);evaluation.add_argument('--snapshot',type=Path,required=True)
    evaluation.add_argument('--output',type=Path,required=True)
    mon=commands.add_parser('monitor');mon.add_argument('job')
    args=parser.parse_args()
    if args.command in ('train','evaluate'):
        try:
            configure_core()
            if args.command=='train':core.train(str(START_CHECKPOINT),args.deadline)
            else:core.evaluate(args.checkpoint,args.snapshot,args.output)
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
