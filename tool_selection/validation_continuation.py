"""Eight-hour, validation-only continuation; never opens official test inputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import runpy
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
OLD = ROOT.parent / 'tool-lora-single-call-accuracy'
PLAN = ROOT / 'tmp/validation_continuation'
MAX_SECONDS = 8 * 3600
SAFETY_SECONDS = 10 * 60
ADDITIONAL_STEPS = 500
LOWER_LR = 1e-5
SEED = 5470
EXPECTED_PACKED_LENGTH = 24081
EXPECTED_PACKED_HASH = 'a6d75cc3f0ec6db3eb9c71d677ddd89028e942d645ddd93ba54e13ba248596aa'
TRAIN_SHA = '13f38404b24dcfc48c1a98272819bfe33986fbbfac7e297f1d94aadf87256a1a'
VAL_SHA = '82fa58ba95000c56d34e6e0a3f89ffe7d465d8581a38754ee73649af73b1daa7'
PARENT_SHA = '1717b6f33db5ec7d69374b34ce93a5cec666e9fc7960c19e82ae09552d27229a'
CHECKPOINT_FILES = ('pytorch_model.bin', 'optimizer.pt', 'scheduler.pt',
                    'rng_state.pth', 'trainer_state.json', 'training_args.bin')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def job_root(job=None):
    return ROOT / 'continuation_outputs' / ('job-' + str(job or os.environ['SLURM_JOB_ID']))


def status(**values):
    path = job_root() / 'status.json'
    current = read(path) if path.exists() else {}
    current.update(values)
    current.setdefault('started_at_unix', float(os.environ['CONTINUATION_STARTED_AT']))
    current['updated_at_unix'] = time.time()
    current['gpu_hours_maximum'] = 8
    current['gpu_hours_elapsed'] = (time.time() - current['started_at_unix']) / 3600
    write(path, current)
    return current


def row_key(row):
    return str(row['source']), str(row['uid'])


def validation_split(rows, original_development, per_group=64):
    """Expand original128 development rows; confirmation excludes every one."""
    indexed = {row_key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate source IDs in validation')
    groups, fixed = defaultdict(list), defaultdict(list)
    for row in rows:
        groups[(int(row['num_tools']), bool(row['anonymous']))].append(row)
    for row in original_development:
        key = row_key(row)
        if key not in indexed or indexed[key] != row:
            raise ValueError('Original development row differs from preserved validation')
        fixed[(int(row['num_tools']), bool(row['anonymous']))].append(indexed[key])
    required = {(size, anon) for size in (4, 8, 16, 24) for anon in (False, True)}
    if set(fixed) != required or any(len(group) != 16 for group in fixed.values()):
        raise ValueError('Expected the original balanced128 development rows')
    rng = random.Random(SEED)
    selection = []
    for group in sorted(required):
        chosen = list(fixed[group])
        used = {row_key(row) for row in chosen}
        pool = sorted((row for row in groups[group] if row_key(row) not in used), key=row_key)
        needed = per_group - len(chosen)
        if needed < 0 or len(pool) < needed:
            raise ValueError('Insufficient validation coverage')
        selection.extend(chosen + rng.sample(pool, needed))
    used = {row_key(row) for row in selection}
    confirmation = [row for row in rows if row_key(row) not in used]
    if used & {row_key(row) for row in confirmation}:
        raise ValueError('Validation partitions overlap')
    return selection, confirmation


def checkpoint_record(directory):
    directory = Path(directory).resolve()
    state = read(directory / 'trainer_state.json')
    step = int(state['global_step'])
    if directory.name != 'checkpoint-' + str(step):
        raise ValueError('Checkpoint directory and global_step disagree')
    files = {}
    for name in CHECKPOINT_FILES:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError('Full resume checkpoint missing: ' + str(path))
        files[name] = {'sha256': sha256(path), 'bytes': path.stat().st_size,
                       'mtime_ns': path.stat().st_mtime_ns}
    return {'directory': str(directory), 'step': step, 'epoch': state['epoch'], 'files': files}


def check_files(records, content=False):
    for path, expected in records.items():
        actual = Path(path)
        if not actual.is_file() or actual.stat().st_size != expected['bytes']:
            raise ValueError('Planned file changed or missing: ' + path)
        if 'mtime_ns' in expected and actual.stat().st_mtime_ns != expected['mtime_ns']:
            raise ValueError('Planned file modification time changed: ' + path)
        if content and sha256(actual) != expected['sha256']:
            raise ValueError('Planned file hash changed: ' + path)


def inspect_cache(directory, loader, expected_length):
    """Keep disk identity separate from HF's post-load formatting fingerprint.

    load_from_disk restores with_format(), which may update _fingerprint without
    changing Arrow data/order. Exact source files are SHA-pinned independently;
    runtime resume must match the fingerprint observed by this same loader.
    """
    directory = Path(directory).resolve()
    saved = read(directory / 'state.json')
    loaded = loader(str(directory))
    actual_length = len(loaded)
    if actual_length != expected_length:
        raise ValueError('Preserved cache row-count mismatch at {}: expected {}, loaded {}; saved fingerprint={}, loaded fingerprint={}'.format(
            directory, expected_length, actual_length, saved.get('_fingerprint'),getattr(loaded,'_fingerprint',None)))
    saved_fingerprint = saved.get('_fingerprint')
    loaded_fingerprint = getattr(loaded,'_fingerprint',None)
    if not isinstance(saved_fingerprint,str) or not saved_fingerprint or not isinstance(loaded_fingerprint,str) or not loaded_fingerprint:
        raise ValueError('Missing preserved cache fingerprint metadata: ' + str(directory))
    return {'directory':str(directory),'saved_fingerprint':saved_fingerprint,
            'fingerprint':loaded_fingerprint,'rows':actual_length}


def set_learning_rate(optimizer, scheduler, rate):
    if rate <= 0 or not math.isfinite(rate):
        raise ValueError('Learning rate must be finite and positive')
    for group in optimizer.param_groups:
        group['lr'] = rate
        group['initial_lr'] = rate
    visited = set()
    while scheduler is not None and id(scheduler) not in visited:
        visited.add(id(scheduler))
        scheduler.base_lrs = [rate] * len(optimizer.param_groups)
        scheduler._last_lr = [rate] * len(optimizer.param_groups)
        scheduler = getattr(scheduler, 'scheduler', None)
    if any(group['lr'] != rate for group in optimizer.param_groups):
        raise ValueError('Effective learning rate override failed')


def best_score(scores):
    # Parent wins ties, then the earlier old checkpoint; no test scores enter selection.
    return min(scores, key=lambda name: (-scores[name],
                    0 if name=='parent' else 1 if name.isdigit() else 2,
                    int(name) if name.isdigit() else 0))


def prepare():
    if (PLAN / 'submission.json').exists():
        raise ValueError('Submission already attempted; inspect its receipt before any retry')
    if (PLAN / 'plan.json').exists():
        plan = read(PLAN / 'plan.json')
        if plan['maximum_gpu_seconds'] != MAX_SECONDS or plan['git_commit'] != git_commit():
            raise ValueError('Existing preparation has a different budget/source version; no job submitted. Preserve it and prepare a fresh plan before retrying.')
        check_files(plan['source_files'], content=True)
        check_files(plan['snapshots'], content=True)
        return plan
    import pyarrow.parquet as pq
    import datasets
    import yaml
    old_results = OLD / 'accuracy_outputs/job-62595777'
    run = Path(read(old_results / 'single_call/training_status.json')['output_dir']).resolve()
    if not run.is_relative_to((OLD / 'train_outputs/runs').resolve()):
        raise ValueError('Unexpected prior single-call output directory')
    old_config = yaml.safe_load((old_results / 'single_call/config.yaml').read_text())
    original_args = yaml.load((run / 'args.yaml').read_text(), Loader=yaml.BaseLoader)
    for key, expected in {'gradient_accumulation_steps':'8', 'per_device_train_batch_size':'1',
                          'seed':'5470', 'ignore_data_skip':'false', 'learning_rate':'4.0e-05',
                          'dataloader_num_workers':'0', 'neftune_noise_alpha':'5.0'}.items():
        if str(original_args.get(key)) != expected:
            raise ValueError('Unexpected original training setting: ' + key)
    versions = {name: __import__('importlib.metadata', fromlist=['version']).version(name)
                for name in ('torch', 'transformers', 'accelerate', 'datasets')}
    if versions['transformers'] != '4.51.3' or versions['accelerate'] != '1.6.0':
        raise ValueError('Resume implementation requires original transformers4.51.3/accelerate1.6.0')
    source = {}
    def pin(path):
        path = Path(path).resolve()
        source[str(path)] = {'bytes': path.stat().st_size, 'sha256': sha256(path),
                             'mtime_ns': path.stat().st_mtime_ns}
        return path
    raw = OLD / 'data/raw_datasets/tool_sel_single_call_accuracy_v2'
    print('CPU preflight: verifying the preserved training/validation data; no GPU requested.',flush=True)
    for name, expected in (('train.parquet', TRAIN_SHA), ('val.parquet', VAL_SHA)):
        path = pin(raw / name)
        if source[str(path)]['sha256'] != expected:
            raise ValueError('Preserved single-call data changed')
    parent = pin(old_config['from_pretrained_checkpoint'])
    if source[str(parent)]['sha256'] != PARENT_SHA:
        raise ValueError('Starting3500 model differs from preserved model')
    print('CPU preflight: verifying full1000/1500 resume checkpoints and optimizer state files.',flush=True)
    candidates = {str(step): checkpoint_record(run / ('checkpoint-' + str(step))) for step in (1000, 1500)}
    for entry in candidates.values():
        if abs(entry['epoch']-entry['step']*8/EXPECTED_PACKED_LENGTH)>1/EXPECTED_PACKED_LENGTH:
            raise ValueError('Saved epoch disagrees with expected packed-data progression')
        for name, record in entry['files'].items():
            source[str(Path(entry['directory']) / name)] = record
    log = (run / 'debug.log').read_text()
    token_hash = re.findall(r'Dataset hash: ([a-f0-9]{64})', log)[0]
    packed_hash = re.findall(r'Packing ds ([a-f0-9]{64}) with', log)[0]
    if packed_hash != EXPECTED_PACKED_HASH:
        raise ValueError('Prior packed dataset hash differs from reviewed run')
    caches = {}
    print('CPU preflight: hashing and loading the exact original Arrow caches; no retokenization.',flush=True)
    for label, name in (('tokenized', token_hash), ('packed', 'packed_' + packed_hash)):
        directory = (OLD / 'data/processed_datasets' / name).resolve()
        state = read(directory / 'state.json')
        paths = [directory / 'state.json', directory / 'dataset_info.json']
        paths += [directory / entry['filename'] for entry in state['_data_files']]
        for path in paths:
            pin(path)
        expected_length = EXPECTED_PACKED_LENGTH if label=='packed' else 60284
        caches[label] = inspect_cache(directory,datasets.load_from_disk,expected_length)
        print('Verified {} cache: {} rows; disk fingerprint={}, loaded fingerprint={}.'.format(
            label,caches[label]['rows'],caches[label]['saved_fingerprint'],caches[label]['fingerprint']),flush=True)
    rows = pq.read_table(raw / 'val.parquet').to_pylist()
    original = read(OLD / 'tmp/single_call_accuracy_v2/validation_rows.json')
    selection, confirmation = validation_split(rows, original)
    if len(rows) != 1354 or len(selection) != 512 or len(confirmation) != 842:
        raise ValueError('Unexpected preserved validation counts')
    PLAN.mkdir(parents=True, exist_ok=True)
    snapshots = {}
    for name, records in (('selection', selection), ('confirmation', confirmation)):
        path = PLAN / (name + '.json')
        write(path, records)
        snapshots[str(path)] = {'bytes': path.stat().st_size, 'sha256': sha256(path)}
    plan = {'maximum_gpu_seconds': MAX_SECONDS, 'gpus': 1, 'scope': 'training-derived validation only',
            'official_inputs_accessed': False, 'validation_selection': 512, 'validation_confirmation': 842,
            'original128_all_in_selection': True, 'source_files': source, 'snapshots': snapshots,
            'candidates': candidates, 'parent': str(parent), 'caches': caches,
            'original_config': old_config, 'versions': versions, 'additional_updates': ADDITIONAL_STEPS,
            'new_learning_rate': LOWER_LR, 'git_commit': git_commit(),
            'decoding_pilot': {'examples':64, 'criterion':'sum full-name and end-of-turn token log probabilities',
                               'length_normalization':False, 'changes_official_evaluator':False}}
    write(PLAN / 'plan.json', plan)
    print('Prepared512 selection and842 confirmation validation examples; original128 remain in selection.')
    print('Full resume states and exact old tokenized/packed caches verified on CPU. No GPU submitted yet.')
    return plan


def git_commit():
    return subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()


def verify_code(plan):
    if git_commit() != plan['git_commit']:
        raise ValueError('Source commit changed since preparation')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'], cwd=ROOT, text=True).strip():
        raise ValueError('Tracked source changed; refusing a mixed run')


def submit():
    plan = prepare()
    verify_code(plan)
    script = ROOT / 'tool_selection/scripts/perlmutter_validation_continuation.slurm'
    flags = ['--nodes=1','--ntasks=1','--gpus=1','--gpus-per-task=1','--cpus-per-task=32',
             '--time=08:00:00','--no-requeue',str(script)]
    trial = subprocess.run(['sbatch','--test-only'] + flags, cwd=ROOT, text=True, capture_output=True)
    write(PLAN / 'scheduler_preflight.json', {'returncode':trial.returncode,'stdout':trial.stdout,'stderr':trial.stderr})
    if trial.returncode:
        raise RuntimeError('Slurm preflight failed: ' + trial.stderr)
    with (PLAN / 'submission.json').open('x') as handle:
        json.dump({'phase':'submitting','maximum_gpu_hours':8,'git_commit':plan['git_commit']},handle)
    response = subprocess.check_output(['sbatch','--parsable'] + flags, cwd=ROOT, text=True).strip()
    job = response.split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Unexpected submission response; inspect receipt and scheduler before retry')
    write(PLAN / 'submission.json', {'phase':'submitted','job_id':job,'maximum_gpu_hours':8,
                                    'git_commit':plan['git_commit'],'submitted_at_unix':time.time()})
    print('Validation-continuation job ID: ' + job, flush=True)
    print('One A10080GB; EIGHT GPU-hours total cap. Official test inputs are not accessed.',flush=True)


@dataclass(frozen=True)
class ValidationRecord:
    file: str
    index: int
    query: str
    tools: tuple
    correct_tool: str

    @property
    def record_id(self):
        return 'validation:' + str(self.index)

    @property
    def tool_names(self):
        return [tool['function']['name'] for tool in self.tools]


def record_from_row(row, index):
    return ValidationRecord('validation.jsonl', index,
                            row['prompts'][0].split('\n\nUser request: ',1)[-1],
                            tuple(json.loads(line) for line in row['context'].splitlines() if line.strip()),
                            row['responses'][0])


def sequence_log_probability(logits, token_ids, prompt_length):
    """Score only completion tokens, including the end-of-turn token."""
    import torch
    predictions = logits[:, prompt_length - 1:-1, :].float()
    targets = token_ids[:, prompt_length:]
    return torch.log_softmax(predictions, dim=-1).gather(-1, targets.unsqueeze(-1)).sum().item()


def score_candidates(runner, record):
    import torch
    from tool_selection.adapter_prompts import render_adapter_context, render_adapter_prompt
    torch.manual_seed(SEED)
    runner.model.reset()
    runner.model.internalize(render_adapter_context(record.tools))
    prompt = runner.tokenizer.apply_chat_template(
        [{'role':'system','content':''},{'role':'user','content':render_adapter_prompt([],record.query)}],
        add_generation_prompt=True,add_special_tokens=False,return_tensors='pt').to(runner.model.device)
    # One-token generation installs the same combined adapter hooks used by greedy decoding.
    runner.model.generate(input_ids=prompt,attention_mask=torch.ones_like(prompt),
                          max_new_tokens=1,do_sample=False,pad_token_id=runner.tokenizer.pad_token_id)
    scores = {}
    try:
        with torch.inference_mode():
            for name in record.tool_names:
                completion = runner.tokenizer.encode(name,add_special_tokens=False) + [runner.stop_id]
                ids = torch.cat((prompt,torch.tensor([completion],device=prompt.device)),dim=1)
                logits = runner.model.base_model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
                scores[name] = sequence_log_probability(logits,ids,prompt.shape[1])
                del logits, ids
        predicted = max(record.tool_names,key=lambda name:scores[name])
        return {'predicted_tool':predicted,'correct_tool':record.correct_tool,
                'correct':predicted==record.correct_tool,'scores':scores}
    finally:
        runner.model.reset()


def evaluate(checkpoint, snapshot, output, decoder=False):
    from tool_selection.eval_adapter import AdapterRunner
    rows = read(snapshot)
    runner = AdapterRunner(Path(checkpoint),SEED,False)
    predictions = []
    for index,row in enumerate(rows):
        record = record_from_row(row,index)
        prediction = score_candidates(runner,record) if decoder else runner.predict(record)
        prediction.update(source=row['source'],uid=row['uid'],num_tools=row['num_tools'],anonymous=row['anonymous'])
        predictions.append(prediction)
        if (index+1)%16==0:
            status(validation_progress={'completed':index+1,'total':len(rows),'output':str(output)})
    result = {'examples':len(rows),'correct':sum(row['correct'] for row in predictions),
              'accuracy':sum(row['correct'] for row in predictions)/len(rows),
              'checkpoint':str(checkpoint),'snapshot_sha256':sha256(snapshot),
              'decoder':'full_name_log_probability' if decoder else 'candidate_constrained_greedy',
              'predictions':predictions,'scope':'training-derived validation only'}
    write(output,result)


def train(resume, deadline):
    import datasets
    import torch
    import yaml
    from transformers import TrainerCallback
    import ctx_to_lora.data.processing as processing
    import ctx_to_lora.trainer as trainers
    plan = read(PLAN / 'plan.json')
    resume = Path(resume).resolve()
    record = next((entry for entry in plan['candidates'].values() if Path(entry['directory'])==resume),None)
    if record is None:
        raise ValueError('Unplanned resume checkpoint')
    if sha256(resume/'pytorch_model.bin') != record['files']['pytorch_model.bin']['sha256']:
        raise ValueError('Resume weights changed')
    start_step = record['step']
    packed = datasets.load_from_disk(plan['caches']['packed']['directory'])
    tokenized = datasets.load_from_disk(plan['caches']['tokenized']['directory'])
    if len(packed)!=EXPECTED_PACKED_LENGTH or packed._fingerprint!=plan['caches']['packed']['fingerprint']:
        raise ValueError('Packed data/order differs from original training')
    if tokenized._fingerprint!=plan['caches']['tokenized']['fingerprint']:
        raise ValueError('Tokenized data/order differs from original training')
    processing.get_tokenized_dataset = lambda *args,**kwargs: tokenized
    processing.pack = lambda *args,**kwargs: packed
    configuration = dict(plan['original_config'])
    configuration.update(from_pretrained_checkpoint=str(resume/'pytorch_model.bin'),
        resume_from_checkpoint=str(resume),max_steps=start_step+ADDITIONAL_STEPS,
        learning_rate=LOWER_LR,ignore_data_skip=False,save_steps=250,save_total_limit=plan.get('save_total_limit',4),
        dataloader_num_workers=0,dataloader_prefetch_factor=None,report_to=['tensorboard'],
        notes=plan.get('notes','Validation-only500-update true resume; optimizer/scheduler LR overridden after restoration.'))
    path = job_root()/'continuation_config.yaml'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(yaml.safe_dump(configuration,sort_keys=False))
    state_path = job_root()/'training_status.json'
    original = trainers.CrossEntropyTrainer
    if plan.get('resume_epoch_boundary_fix'):
        from tool_selection.resume_epoch_boundary import corrected_trainer_class
        original = corrected_trainer_class(original)

    class Progress(TrainerCallback):
        def on_train_begin(self,args,state,control,optimizer=None,lr_scheduler=None,**kwargs):
            if state.global_step!=start_step or args.ignore_data_skip:
                raise ValueError('Trainer did not restore step/data progression')
            if args.world_size!=1 or args.gradient_accumulation_steps!=8 or args.per_device_train_batch_size!=1:
                raise ValueError('Resumed batch/world-size settings differ from original run')
            actual_output = Path(args.output_dir).resolve()
            if not actual_output.is_relative_to(ROOT/'train_outputs/runs') or actual_output.is_relative_to(OLD):
                raise ValueError('Unsafe continuation output directory')
            set_learning_rate(optimizer,lr_scheduler,LOWER_LR)
            self.started = time.time()
            write(state_path,{'phase':'training','start_step':start_step,'step':state.global_step,
                'output_dir':str(actual_output),'effective_learning_rates':[g['lr'] for g in optimizer.param_groups],
                'optimizer_state_entries':len(optimizer.state),'resume_checkpoint':str(resume),
                'packed_fingerprint':packed._fingerprint,'packed_length':len(packed),
                'expected_skipped_microbatches':start_step*8,'ignore_data_skip':False})
            if not optimizer.state:
                raise ValueError('Optimizer state was not restored')

        def on_step_end(self,args,state,control,optimizer=None,**kwargs):
            if any(abs(g['lr']-LOWER_LR)>1e-12 for g in optimizer.param_groups):
                raise ValueError('Restored scheduler overrode requested lower learning rate')
            completed = state.global_step-start_step
            rate = (time.time()-self.started)/max(1,completed)
            stop = time.time()>=deadline or (completed%250==0 and time.time()+250*rate+30>=deadline)
            if completed%25==0 or stop:
                current=read(state_path)
                current.update(step=state.global_step,new_updates=completed,seconds_per_update=rate,epoch=state.epoch)
                write(state_path,current)
                status(phase='lower_lr_training',step=state.global_step,start_step=start_step,
                       new_updates=completed,target_new_updates=ADDITIONAL_STEPS,eta_seconds=max(0,ADDITIONAL_STEPS-completed)*rate)
            if stop:
                control.should_training_stop=True
                control.should_save=True
            return control

        def on_train_end(self,args,state,control,**kwargs):
            current=read(state_path)
            current.update(phase='trained',step=state.global_step,new_updates=state.global_step-start_step)
            write(state_path,current)

    class ResumeTrainer(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.add_callback(Progress())
            self.logged_first_batch=False

        def _load_from_checkpoint(self,checkpoint,model=None):
            # train.py already loaded this exact trusted, SHA-verified D2L model.
            # Avoid a redundant architecture/configuration reload after construction.
            if Path(checkpoint).resolve()!=resume:
                raise ValueError('Trainer requested different model weights')

        def training_step(self,model,inputs,*args,**kwargs):
            if not self.logged_first_batch:
                hashes={}
                for name in ('input_ids','labels','ctx_ids'):
                    tensor=inputs[name].detach().cpu().contiguous()
                    hashes[name]=hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
                current=read(state_path)
                current['first_resumed_batch_sha256']=hashes
                write(state_path,current)
                self.logged_first_batch=True
            return super().training_step(model,inputs,*args,**kwargs)

    trainers.CrossEntropyTrainer=ResumeTrainer
    sys.argv=[str(ROOT/'train.py'),str(path)]
    runpy.run_path(str(ROOT/'train.py'),run_name='__main__')


def child(arguments,deadline):
    verify_code(read(PLAN/'plan.json'))
    if deadline-time.time()<30:
        raise RuntimeError('Insufficient phase budget')
    process=subprocess.Popen([sys.executable,'-m','tool_selection.validation_continuation']+arguments,
                             cwd=ROOT,start_new_session=True)
    try:
        code=process.wait(timeout=max(1,deadline-time.time()))
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait()
        raise RuntimeError('Phase reached its reserved deadline; partial outputs preserved')
    if code:
        raise RuntimeError('Child failed with exit code '+str(code))


def run():
    plan=read(PLAN/'plan.json')
    verify_code(plan)
    check_files(plan['source_files'])
    check_files(plan['snapshots'],content=True)
    started=float(os.environ['CONTINUATION_STARTED_AT'])
    end=started+MAX_SECONDS-SAFETY_SECONDS
    out=job_root()
    out.mkdir(parents=True,exist_ok=True)
    write(out/'plan.json',plan)
    status(phase='validation_existing_checkpoints',scope='training-derived validation only')
    checkpoints={'parent':plan['parent']}
    checkpoints.update({key:str(Path(entry['directory'])/'pytorch_model.bin') for key,entry in plan['candidates'].items()})
    scores={}
    for name,checkpoint in checkpoints.items():
        status(phase='validation_existing_'+name)
        output=out/'selection'/ (name+'.json')
        child(['evaluate','--checkpoint',checkpoint,'--snapshot',str(PLAN/'selection.json'),'--output',str(output)],
              min(end-180*60,time.time()+60*60))
        scores[name]=read(output)['accuracy']
        status(existing_validation_scores=scores)
    resumable=best_score({name:score for name,score in scores.items() if name!='parent'})
    resume=plan['candidates'][resumable]
    status(phase='lower_lr_training',resumed_from_additional_step=resume['step'])
    if end-time.time()<180*60:
        status(phase='stopped_before_training',reason='Insufficient reserved time; validation outputs preserved',finished_at_unix=time.time())
        return
    deadline=min(end-120*60,time.time()+120*60)
    child(['train','--resume',resume['directory'],'--deadline',str(deadline-30)],deadline)
    training=read(out/'training_status.json')
    step=training['step']
    fresh=Path(training['output_dir'])/('checkpoint-'+str(step))/'pytorch_model.bin'
    if not fresh.is_file() or step<=resume['step']:
        raise RuntimeError('No completed new continuation checkpoint')
    status(phase='validation_new_checkpoint')
    output=out/'selection/continued.json'
    child(['evaluate','--checkpoint',str(fresh),'--snapshot',str(PLAN/'selection.json'),'--output',str(output)],
          min(end,time.time()+60*60))
    scores['continued']=read(output)['accuracy']
    winner=best_score(scores)
    selected=fresh if winner=='continued' else Path(checkpoints[winner])
    report={'scope':'training-derived validation only','official_inputs_accessed':False,
        'selection_examples':512,'confirmation_examples':842,'selection_scores':scores,
        'selected_model':winner,'selected_checkpoint':str(selected),
        'resumed_from_additional_step':resume['step'],'new_updates_completed':step-resume['step'],
        'learning_rate':LOWER_LR,'matched_old_constant_lr_control_available':resume['step']==1000 and step==1500,
        'confirmation':{},'decoder_pilot':{'phase':'not_run_budget'},
        'caveat':'One validation-driven continuation, not an official test result. Confirmation is within the existing validation split; definitions may overlap training.'}
    write(out/'report.json',report)
    status(phase='selection_complete',selection_scores=scores,selected_model=winner,selected_checkpoint=str(selected))
    # Predeclared confirmation compares new continuation with its old reference.
    # Prefer same-horizon old1500 when the lower-rate branch resumes old1000.
    # Both complete or results remain explicitly partial; never tune on confirmation errors.
    if end-time.time()>=100*60:
        reference=checkpoints['1500'] if report['matched_old_constant_lr_control_available'] else checkpoints[resumable]
        report['confirmation_reference_checkpoint']=reference
        report['confirmation_candidate_checkpoint']=str(fresh)
        for name,checkpoint in {'reference':reference,'new_continuation':str(fresh)}.items():
            status(phase='confirmation_'+name)
            output=out/'confirmation'/(name+'.json')
            try:
                child(['evaluate','--checkpoint',checkpoint,'--snapshot',str(PLAN/'confirmation.json'),'--output',str(output)],
                      min(end,time.time()+45*60))
            except RuntimeError as exc:
                report['confirmation_status']='partial_or_failed_optional_phase'
                report['confirmation_reason']=str(exc)
                write(out/'report.json',report)
                break
            report['confirmation'][name]=read(output)['accuracy']
            write(out/'report.json',report)
        else:
            report['confirmation_status']='complete'
    else:
        report['confirmation_status']='not_run_budget'
    if end-time.time()>=32*60:
        status(phase='decoder_validation_pilot')
        rows=read(PLAN/'selection.json')
        pilot=[rows[group*64+i] for group in range(8) for i in range(8)]
        snapshot=out/'decoder_pilot_rows.json'
        write(snapshot,pilot)
        output=out/'decoder_full_name.json'
        try:
            child(['evaluate','--checkpoint',str(selected),'--snapshot',str(snapshot),'--output',str(output),'--decoder'],
                  min(end,time.time()+30*60))
        except RuntimeError as exc:
            report['decoder_pilot']={'phase':'failed_optional_phase','reason':str(exc)}
        else:
            existing=read(out/'selection'/('continued.json' if winner=='continued' else winner+'.json'))
            keys={row_key(row) for row in pilot}
            greedy=[row for row in existing['predictions'] if (str(row['source']),str(row['uid'])) in keys]
            if len(greedy)!=64:
                raise ValueError('Decoder pilot greedy comparison does not match64 validation IDs')
            report['decoder_pilot']={'phase':'complete','examples':64,'greedy_accuracy':sum(row['correct'] for row in greedy)/64,
                                     'full_name_accuracy':read(output)['accuracy'],'selection_metric_unchanged':True}
    report['gpu_hours_elapsed']=(time.time()-started)/3600
    write(out/'report.json',report)
    status(phase='complete',finished_at_unix=time.time(),results=report)
    print('VALIDATION_CONTINUATION_COMPLETE '+json.dumps({k:v for k,v in report.items() if k not in ('caveat',)}),flush=True)


def monitor(job):
    path=job_root(job)/'status.json'
    if not path.exists():
        print('No status yet; check squeue -j '+job)
        return
    state=read(path)
    used=(state.get('finished_at_unix',time.time())-state['started_at_unix'])/3600
    print('Job {} | {} | {:.2f}/8 GPU-hours'.format(job,state['phase'],used))
    for key in ('validation_progress','new_updates','target_new_updates','eta_seconds','existing_validation_scores',
                'selection_scores','selected_model','results','reason'):
        if key in state:
            print(key+': '+json.dumps(state[key]))
    print('Last update {:.0f} seconds ago.'.format(time.time()-state['updated_at_unix']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('submit')
    commands.add_parser('run')
    commands.add_parser('prepare')
    training=commands.add_parser('train')
    training.add_argument('--resume',required=True)
    training.add_argument('--deadline',type=float,required=True)
    evaluation=commands.add_parser('evaluate')
    evaluation.add_argument('--checkpoint',required=True)
    evaluation.add_argument('--snapshot',type=Path,required=True)
    evaluation.add_argument('--output',type=Path,required=True)
    evaluation.add_argument('--decoder',action='store_true')
    mon=commands.add_parser('monitor');mon.add_argument('job')
    args=parser.parse_args()
    if args.command in ('train','evaluate'):
        try:
            if args.command=='train':train(args.resume,args.deadline)
            else:evaluate(args.checkpoint,args.snapshot,args.output,args.decoder)
            sys.stdout.flush();sys.stderr.flush();os._exit(0)
        except BaseException:
            import traceback
            traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    try:
        if args.command=='submit':submit()
        elif args.command=='prepare':prepare()
        elif args.command=='monitor':monitor(args.job)
        else:run()
    except BaseException as exc:
        if args.command=='run':
            status(phase='failed',reason=str(exc),finished_at_unix=time.time())
        raise


if __name__=='__main__':
    main()
