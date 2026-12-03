"""Separate question-only pilot: prepare data, train within a budget, compare, monitor.

Run prepare on the login node, using .venv/bin/python. Only the Slurm job trains.
The original parquet files, shared checkpoints and main checkout are read-only inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tool_selection.setup1_prompt_catalog import INSTRUCTION

VERSION = "tool_sel_query_only_pilot_v1"
MAX_STEPS = 4000
SAVE_STEPS = 500
JOB_SECONDS = 9 * 3600
EVAL_RESERVE_SECONDS = 75 * 60
SAFETY_SECONDS = 15 * 60
SHARED_CHECKPOINTS = Path("/global/cfs/cdirs/m4999/farhan-data/checkpoints")
MANIFEST = ROOT / "tmp/query_only_pilot/manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def strip_names(prompt: str, context: str, response: str) -> str:
    tools = [json.loads(line) for line in context.splitlines() if line.strip()]
    names = [tool["function"]["name"] for tool in tools]
    if response not in names:
        raise ValueError("Training answer is absent from the catalog")
    prefix = "Available tools: " + ", ".join(names) + "\n\n"
    if not prompt.startswith(prefix):
        raise ValueError("Source prompt does not match the recorded names-only format")
    result = prompt[len(prefix):]
    if not result.startswith(INSTRUCTION + "\n\nUser request: "):
        raise ValueError("Source instruction/question format is unexpected")
    return result


def convert_parquet(source: Path, destination: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source)
    schema = parquet.schema_arrow
    index = schema.get_field_index("prompts")
    if index < 0:
        raise ValueError("Missing prompts column")
    rows = 0
    with pq.ParquetWriter(destination, schema, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=1024):
            table = pa.Table.from_batches([batch])
            prompts, contexts, responses = (
                table.column(name).to_pylist() for name in ("prompts", "context", "responses")
            )
            changed = []
            for prompt_list, context, answer_list in zip(prompts, contexts, responses):
                if not prompt_list or len(prompt_list) != len(answer_list):
                    raise ValueError("Unpaired training prompts and answers")
                changed.append([strip_names(p, context, a) for p, a in zip(prompt_list, answer_list)])
            # Set one column only: catalogs, labels, row order and split membership stay exact.
            updated = table.set_column(index, schema.field(index), pa.array(changed, type=schema.field(index).type))
            writer.write_table(updated)
            rows += len(table)
    if rows != parquet.metadata.num_rows or pq.ParquetFile(destination).metadata.num_rows != rows:
        raise ValueError("Row count changed during conversion")
    return rows


def config_text(source: str) -> str:
    replacements = {
        r"(?m)^  - tool_sel_v1/train\.parquet$": "  - " + VERSION + "/train.parquet",
        r"(?m)^max_steps:.*$": "max_steps: 4000",
        r"(?m)^save_steps:.*$": "save_steps: 500",
    }
    for pattern, value in replacements.items():
        source, count = re.subn(pattern, value, source)
        if count != 1:
            raise ValueError("Training template changed; expected exactly one match for " + pattern)
    return source + "\nlogging_dir: qonly_pilot_v1\nnotes: Separate question-only input pilot; nine GPU-hour job ceiling.\n"


def prepare(source: Path) -> None:
    destination = ROOT / "data/raw_datasets" / VERSION
    if MANIFEST.exists():
        manifest = json.loads(MANIFEST.read_text())
        for split in ("train", "val"):
            if sha256(destination / (split + ".parquet")) != manifest["splits"][split]["output_sha256"]:
                raise ValueError("Prepared data changed; refusing to reuse this version")
        print("Prepared dataset already verified: " + str(destination))
        return
    if destination.exists():
        raise ValueError("Destination exists without a completed manifest; refusing to overwrite: " + str(destination))
    for split in ("train", "val"):
        if not (source / (split + ".parquet")).is_file():
            raise FileNotFoundError(source / (split + ".parquet"))
    destination.mkdir(parents=True)
    manifest = {"dataset_version": VERSION, "prompt_version": "adapter_query_only_v1",
                "source_directory": str(source.resolve()), "splits": {},
                "change": "Remove only the Available tools names-list prefix from prompts",
                "max_steps": MAX_STEPS, "budget_gpu_hours_maximum": 9,
                "training_deadline_hours": 7.5, "evaluation_reserve_hours": 1.25}
    for split in ("train", "val"):
        original = source / (split + ".parquet")
        output = destination / (split + ".parquet")
        original_hash = sha256(original)
        count = convert_parquet(original, output)
        if sha256(original) != original_hash:
            raise ValueError("Source changed during conversion")
        manifest["splits"][split] = {"rows": count, "source_sha256": original_hash,
                                      "output_sha256": sha256(output)}
        print("Prepared {}: {} rows".format(split, count), flush=True)
    config = ROOT / "tmp/query_only_pilot/config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(config_text((ROOT / "configs/tool_sel/d2l_tool_sel_ce.yaml").read_text()))
    manifest["config"] = str(config)
    manifest["config_sha256"] = sha256(config)
    manifest["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    write_json(destination / "summary.json", manifest)
    write_json(MANIFEST, manifest)
    print("Data preparation complete. No GPU job has been submitted.")


def state_path() -> Path:
    return ROOT / "pilot_outputs" / ("job-" + os.environ["SLURM_JOB_ID"]) / "status.json"


def update_state(**values) -> dict:
    path = state_path()
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(values)
    data["updated_at_unix"] = time.time()
    elapsed = max(0, time.time() - float(os.environ["PILOT_JOB_STARTED_AT"]))
    prior = int(os.environ.get("PILOT_PRIOR_GPU_SECONDS", "0"))
    data["gpu_hours_this_job"] = elapsed / 3600
    data["gpu_hours_elapsed"] = (prior + elapsed) / 3600
    write_json(path, data)
    return data


def budget_stop(step: int, elapsed_job: float, seconds_per_step: float) -> bool:
    training_limit = JOB_SECONDS - EVAL_RESERVE_SECONDS - SAFETY_SECONDS
    if elapsed_job >= training_limit:
        return True
    return step > 0 and step % SAVE_STEPS == 0 and elapsed_job + SAVE_STEPS * seconds_per_step >= training_limit


def train() -> None:
    manifest = json.loads(MANIFEST.read_text())
    config = Path(manifest["config"])
    if sha256(config) != manifest["config_sha256"]:
        raise ValueError("Pilot config changed after preparation")
    for split in ("train", "val"):
        data = ROOT / "data/raw_datasets" / VERSION / (split + ".parquet")
        if sha256(data) != manifest["splits"][split]["output_sha256"]:
            raise ValueError("Prepared data changed after verification: " + split)
    from transformers import TrainerCallback
    import ctx_to_lora.trainer as trainers

    started_job = float(os.environ["PILOT_JOB_STARTED_AT"])
    prior_seconds = int(os.environ.get("PILOT_PRIOR_GPU_SECONDS", "0"))
    if prior_seconds < 0 or prior_seconds >= JOB_SECONDS - EVAL_RESERVE_SECONDS - SAFETY_SECONDS:
        raise ValueError("Insufficient remaining pilot budget")
    # These settings affect host-memory use, not the optimization recipe.
    import yaml
    runtime_config = yaml.safe_load(config.read_text())
    runtime_config.update(dataloader_num_workers=0, dataloader_prefetch_factor=None)
    config = state_path().parent / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(yaml.safe_dump(runtime_config, sort_keys=False))
    update_state(phase="initializing_training", dataset_version=VERSION, requested_steps=MAX_STEPS,
                 budget_gpu_hours_maximum=9, job_id=os.environ["SLURM_JOB_ID"],
                 job_started_at_unix=started_job,
                 prior_gpu_seconds=prior_seconds, runtime_config=str(config),
                 runtime_config_sha256=sha256(config),
                 preprocessing_workers=os.environ.get("D2L_PREPROCESS_WORKERS"),
                 preprocessing_batch_size=os.environ.get("D2L_PREPROCESS_BATCH_SIZE"),
                 runtime_git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                 comparison_note="Same optimizer steps; shorter inputs can change packed example exposure")

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started_training = time.time()
            self.initial_step = state.global_step
            update_state(phase="training", output_dir=str((ROOT / args.output_dir).resolve()), step=state.global_step)

        def on_step_end(self, args, state, control, **kwargs):
            elapsed = time.time() - self.started_training
            rate = elapsed / max(1, state.global_step - self.initial_step)
            stop = budget_stop(state.global_step, prior_seconds + time.time() - started_job, rate)
            if state.global_step % 50 == 0 or stop:
                eta = max(0, MAX_STEPS - state.global_step) * rate
                update_state(phase="training", step=state.global_step, seconds_per_step=rate,
                             training_eta_seconds=eta, stopping_for_budget=stop)
                print("PILOT_PROGRESS step={}/{} GPU_hours={:.2f}/9 sec_per_step={:.2f} ETA_to_4000={:.2f}h".format(
                    state.global_step, MAX_STEPS, (prior_seconds + time.time() - started_job) / 3600, rate, eta / 3600), flush=True)
            if stop:
                # Select an existing matching 500-step checkpoint after training stops.
                control.should_training_stop = True
                if state.global_step % SAVE_STEPS == 0:
                    control.should_save = True
            return control

        def on_train_end(self, args, state, control, **kwargs):
            update_state(phase="training_finished", actual_steps=state.global_step,
                         epoch=state.epoch, output_dir=str((ROOT / args.output_dir).resolve()))

    original = trainers.CrossEntropyTrainer

    class PilotTrainer(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(Progress())

    trainers.CrossEntropyTrainer = PilotTrainer
    sys.argv = [str(ROOT / "train.py"), str(config)]
    runpy.run_path(str(ROOT / "train.py"), run_name="__main__")
    state = json.loads(state_path().read_text())
    debug_log = Path(state["output_dir"]) / "debug.log"
    packing = []
    if debug_log.is_file():
        markers = ("Packed dataset length", "Total samples before packing", "Avg. # of samples", "Dataset hash:", "Loaded tokenized dataset", "Packing ds")
        packing = [line for line in debug_log.read_text(errors="replace").splitlines()
                   if any(marker in line for marker in markers)]
    update_state(phase="training_process_finished", packing_log=packing)


def select_checkpoint(run_directory: Path, originals: Path = SHARED_CHECKPOINTS) -> tuple[int, Path, Path]:
    matches = []
    for directory in run_directory.glob("checkpoint-*"):
        try:
            step = int(directory.name.split("-")[-1])
        except ValueError:
            continue
        baseline = originals / directory.name / "pytorch_model.bin"
        baseline_state = originals / directory.name / "trainer_state.json"
        trained = directory / "pytorch_model.bin"
        state_file = directory / "trainer_state.json"
        if step <= MAX_STEPS and step % SAVE_STEPS == 0 and baseline.is_file() and baseline_state.is_file() and trained.is_file() and state_file.is_file():
            if (json.loads(state_file.read_text()).get("global_step") == step
                and json.loads(baseline_state.read_text()).get("global_step") == step
                and trained.stat().st_size > 0 and baseline.stat().st_size > 0):
                matches.append((step, baseline, trained))
    if not matches:
        raise ValueError("No complete pilot checkpoint with a matching Jimmy checkpoint; no evaluation submitted")
    return max(matches, key=lambda item: item[0])


def compare() -> None:
    state = json.loads(state_path().read_text())
    step, original, trained = select_checkpoint(Path(state["output_dir"]))
    output = state_path().parent / "evaluations"
    original_training_state = json.loads((original.parent / "trainer_state.json").read_text())
    pilot_training_state = json.loads((trained.parent / "trainer_state.json").read_text())
    update_state(comparison_step=step, original_checkpoint=str(original), pilot_checkpoint=str(trained),
                 original_checkpoint_epoch=original_training_state.get("epoch"),
                 pilot_checkpoint_epoch=pilot_training_state.get("epoch"))
    for name, checkpoint in (("jimmy", original), ("query_only_pilot", trained)):
        update_state(phase="evaluating_" + name)
        print("PILOT_EVALUATION {} step={}".format(name, step), flush=True)
        subprocess.run([sys.executable, "-m", "tool_selection.eval_adapter", "--checkpoint", str(checkpoint),
                        "--experiment-id", name, "--tag", "step" + str(step),
                        "--data-dir", os.environ["PSCRATCH"] + "/tool-lora-data/eval",
                        "--output-root", str(output), "--no-flash-attn"], cwd=ROOT, check=True)
    results = {}
    for name in ("jimmy", "query_only_pilot"):
        [summary_file] = list((output / name).glob("*/summary.json"))
        summary = json.loads(summary_file.read_text())
        files = list(summary["per_file"].values())
        if len(files) != 8 or any(item["examples"] != 200 for item in files):
            raise ValueError("Comparison did not cover all eight official files")
        correct = sum(item["correct"] for item in files)
        results[name] = {"correct": correct, "examples": 1600, "accuracy": correct / 1600,
                         "summary_file": str(summary_file)}
        print("PILOT_RESULT {} step={} correct={}/1600 accuracy={:.2f}%".format(name, step, correct, correct / 16), flush=True)
    update_state(phase="complete", results=results)
    print("PILOT_COMPLETE total_GPU_hours={:.3f}".format(update_state()["gpu_hours_elapsed"]), flush=True)


def monitor(job: str) -> None:
    path = ROOT / "pilot_outputs" / ("job-" + job) / "status.json"
    if not path.exists():
        print("No status yet; check squeue and the pilot log for initialization or queue state.")
        return
    state = json.loads(path.read_text())
    print("Job: {} | Phase: {}".format(job, state.get("phase", "unknown")))
    print("GPU-hours used at last update: {:.2f} / 9 maximum".format(state.get("gpu_hours_elapsed", 0)))
    print("Last update: {:.0f} seconds ago".format(time.time() - state.get("updated_at_unix", time.time())))
    if "step" in state:
        print("Training step: {} / {}".format(state["step"], MAX_STEPS))
    if state.get("phase") == "training" and "training_eta_seconds" in state:
        print("Estimated training time to 4000 steps: {:.2f} hours (may stop earlier for budget)".format(state["training_eta_seconds"] / 3600))
    if "comparison_step" in state:
        print("Matched comparison checkpoint: step {}".format(state["comparison_step"]))
    for name, result in state.get("results", {}).items():
        print("{}: {:.2f}% ({}/{})".format(name, result["accuracy"] * 100, result["correct"], result["examples"]))
    if state.get("phase") != "complete":
        print("Check squeue/sacct for current scheduler state; estimates begin after the first 50 steps.")


def retry_budget(accounting: str, previous_job: str) -> tuple[int, str]:
    rows = [line.split('|') for line in accounting.splitlines() if line.strip()]
    matches = [row for row in rows if row[0].strip() == previous_job]
    if len(matches) != 1:
        raise ValueError("Could not identify the previous allocation in sacct")
    _, state, elapsed, allocation = matches[0][:4]
    if state.strip() not in {"OUT_OF_MEMORY", "FAILED", "CANCELLED", "TIMEOUT"}:
        raise ValueError("Previous job is not a failed, ended allocation: " + state)
    gpu = re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)', allocation.strip())
    if not gpu or int(gpu.group(1)) != 1:
        raise ValueError("Cannot verify that the previous job used exactly one GPU")
    consumed = int(elapsed.strip())
    # Slurm rounds second-valued limits upward; round down to avoid exceeding the budget.
    remaining = (JOB_SECONDS - consumed) // 60 * 60
    if consumed < 0 or remaining <= EVAL_RESERVE_SECONDS + SAFETY_SECONDS:
        raise ValueError("Insufficient remaining budget for this retry")
    return consumed, "{:02d}:{:02d}:{:02d}".format(remaining // 3600, remaining % 3600 // 60, remaining % 60)


def retry(previous_job: str) -> None:
    if not previous_job.isdigit():
        raise ValueError("Expected a numeric Slurm job ID")
    request = MANIFEST.parent / ("retry_from_" + previous_job + ".json")
    if request.exists():
        raise ValueError("A retry was already requested for this job; check its saved record before spending more GPU time")
    accounting = subprocess.check_output([
        'sacct', '-X', '-n', '-P', '-j', previous_job, '-S', '2026-12-01',
        '--format=JobIDRaw,State%30,ElapsedRaw,AllocTRES%200'], text=True)
    consumed, walltime = retry_budget(accounting, previous_job)
    old_state = json.loads((ROOT / 'pilot_outputs' / ('job-' + previous_job) / 'status.json').read_text())
    if old_state.get('prior_gpu_seconds', 0):
        raise ValueError("This helper authorizes the first retry only; later attempts need cumulative accounting")
    if old_state.get('actual_steps', 0) or old_state.get('step', 0):
        raise ValueError("Previous job reached training steps; inspect its checkpoints before restarting")
    lock = MANIFEST.parent / 'gpu_job.lock'
    if (lock / 'job_id').read_text().strip() != previous_job:
        raise ValueError("The submission lock does not belong to the failed job")
    script = ROOT / 'tool_selection/scripts/perlmutter_query_only_pilot.slurm'
    submit = ['sbatch', '--parsable', '--time=' + walltime,
              '--export=ALL,PILOT_PRIOR_GPU_SECONDS=' + str(consumed), str(script)]
    # Check scheduler/account/memory policy without allocating a GPU first.
    subprocess.run(['sbatch', '--test-only'] + submit[2:], cwd=ROOT, check=True)
    with request.open('x') as handle:
        json.dump({'previous_job': previous_job, 'consumed_gpu_seconds': consumed,
                   'remaining_walltime': walltime, 'accounting': accounting}, handle, indent=2)
    lock.rename(MANIFEST.parent / ('gpu_job_' + previous_job + '.lock'))
    job = subprocess.check_output(submit, cwd=ROOT, text=True).strip().split(';', 1)[0]
    if not job.isdigit():
        raise ValueError("Unexpected sbatch result; inspect the retry record")
    (MANIFEST.parent / 'last_job_id').write_text(job + '\n')
    record = json.loads(request.read_text())
    record['submitted_job'] = job
    write_json(request, record)
    print('Retry job ID: ' + job)
    print('Previous GPU time: {} seconds. New maximum: {}. Total ceiling: 9 GPU-hours.'.format(consumed, walltime))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--source", type=Path, default=Path("/global/cfs/cdirs/m4999/farhan-data/tool_sel_v1"))
    commands.add_parser("train")
    commands.add_parser("compare")
    again = commands.add_parser("retry")
    again.add_argument("previous_job")
    status = commands.add_parser("monitor")
    status.add_argument("job_id")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source)
    elif args.command == "train":
        train()
    elif args.command == "compare":
        compare()
    elif args.command == "retry":
        retry(args.previous_job)
    else:
        monitor(args.job_id)


if __name__ == "__main__":
    is_training = len(sys.argv) > 1 and sys.argv[1] == "train"
    code = 0
    try:
        main()
    except Exception:
        if not is_training:
            raise
        traceback.print_exc()
        code = 1
        if "SLURM_JOB_ID" in os.environ:
            update_state(phase="failed_training")
    if is_training:
        # Avoid the upstream DeepSpeed interpreter-shutdown hang.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
