"""Shared I/O and validation for frozen Tool-LoRA evaluation artifacts."""

import csv
import hashlib
import json
import math
import tarfile
from pathlib import Path, PurePosixPath
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SIZES = (4, 8, 16, 24)
FAMILIES = ("random_anonymous", "hard_named")
FILES = tuple(f"{family}_{size}_tools.jsonl" for family in FAMILIES for size in SIZES)
EXPECTED_HASHES = dict(
    (name, digest) for digest, name in (
        line.split() for line in (ROOT / "inputs/jamal_eval_SHA256SUMS").read_text().splitlines()
        if line.strip()
    )
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, fields=None):
    columns = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def unpack(archive, destination):
    """Extract regular data files only, into a fresh content-addressed directory."""
    signature = digest(archive)
    target = destination / f"{archive.name.removesuffix('.tar.gz')}-{signature[:12]}"
    stamp = target / ".archive-sha256"
    if stamp.is_file():
        require(stamp.read_text().strip() == signature, f"{target}: wrong archive digest")
        return target
    target.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        seen = set()
        for member in members:
            name = PurePosixPath(member.name)
            require(not name.is_absolute() and ".." not in name.parts and
                    (member.isfile() or member.isdir()) and name not in seen,
                    f"{archive}: unsafe or repeated member {member.name}")
            seen.add(name)
        tar.extractall(target, members=members, filter="data")
    stamp.write_text(signature + "\n")
    return target


def flat(files):
    return [r for name in FILES for r in files[name]]


def identities(rows):
    return [(r["id"], r["file"], r["index"], r["query"], r["correct_tool"], r["num_tools"])
            for r in rows]


def check_score(stats, rows, source):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    require(stats["examples"] == n and stats["correct"] == correct and
            math.isclose(stats["accuracy"], correct / n, abs_tol=1e-12),
            f"{source}: summary does not agree with the raw predictions")


def read_run(path, reference=None):
    manifest, summary = (read_json(path / file) for file in ("manifest.json", "summary.json"))
    require(manifest["data_sha256"] == EXPECTED_HASHES and manifest["args"].get("limit") is None,
            f"{path}: wrong frozen data hashes or truncated run")
    require(set(summary["per_file"]) == set(FILES), f"{path}: incorrect evaluation file set")
    files = {}
    for name in FILES:
        file = path / f"predictions_{Path(name).stem}.jsonl"
        rows = [json.loads(line) for line in file.read_text().splitlines()]
        require(len(rows) == 200, f"{file}: expected 200 records")
        ntools = int(name.rsplit("_", 2)[1])
        for i, r in enumerate(rows):
            require((r["id"], r["file"], r["index"], r["num_tools"]) ==
                    (f"{Path(name).stem}:{i}", name, i, ntools) and
                    isinstance(r["query"], str) and r["query"].strip() and r["correct_tool"],
                    f"{file}: invalid record identity at row {i}")
            require(r["correct"] is (r["predicted_tool"] == r["correct_tool"]),
                    f"{file}: incorrect raw score at row {i}")
        check_score(summary["per_file"][name], rows, file)
        files[name] = rows
    rows = flat(files)
    if "overall" in summary:
        check_score(summary["overall"], rows, path)
    if reference is not None:
        require(identities(rows) == reference, f"{path}: records, query text or labels differ")
    return manifest, summary, files


def attention(manifest):
    if "attn_implementation" in manifest:
        return manifest["attn_implementation"]
    args = manifest.get("args", {})
    if "attn_implementation" in args:
        return args["attn_implementation"]
    flag = args.get("no_flash_attn")
    if isinstance(flag, bool):
        return "eager" if flag else "flash_attention_2"
    return None


def med(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return median(values) if values else None


MASTER_FIELDS = [
    "run", "trajectory", "method", "split", "total_updates", "estimated_training_gpu_hours",
    "examples", "correct", "accuracy_percent", "context_mode", "description_tokens_per_tool",
    "median_prompt_tokens", "median_explicit_catalog_tokens", "latency_metric", "median_latency_ms",
    "median_internalization_ms", "median_internalization_plus_generation_ms",
    "peak_gpu_gib", "peak_gpu_metric", "peak_cpu_rss_gib", "cache_mib", "hardware", "attention",
    "prompt_version", "selection", "seed",
    "job_id", "array_task_id", "checkpoint_sha256", "git_commit", "source", "notes",
]


def method_row(run, trajectory, method, manifest, rows, source, *, steps=None, hours=None, notes=None):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    first = rows[0]
    latency_key = next((k for k in ("end_to_end_seconds", "total_seconds") if k in first), None)
    latency = med(rows, latency_key)
    if "explicit_catalog_tokens" in first:
        latency_name = "generation total_seconds; excludes internalization"
    elif "retriever" in manifest:
        latency_name = "CPU retrieval end-to-end, includes cache access"
    elif "decision_seconds" in first:
        latency_name = "CLEF preprocess + decision"
    else:
        latency_name = "generation total_seconds; excludes internalization"
    memory_field = next((k for k in ("workflow_peak_gpu_memory_bytes", "peak_gpu_memory_bytes") if k in first), None)
    peaks = [r[memory_field] for r in rows if r.get(memory_field) is not None]
    rss = [r["peak_rss_bytes"] for r in rows if r.get("peak_rss_bytes") is not None]
    cache = {r["catalog_sha256"]: r["catalog_cache_bytes"] for r in rows
             if r.get("catalog_cache_bytes") is not None}
    internalize = med(rows, "internalize_seconds")
    subtotal = [r["total_seconds"] + r["internalize_seconds"] for r in rows
                if r.get("total_seconds") is not None and r.get("internalize_seconds") is not None]
    return dict(run=run, trajectory=trajectory, method=method, split="official_frozen_1600",
                total_updates=steps, estimated_training_gpu_hours=hours, examples=n, correct=correct,
                accuracy_percent=100 * correct / n, context_mode=manifest.get("context_mode"),
                description_tokens_per_tool=manifest.get("description_token_budget"),
                median_prompt_tokens=med(rows, "input_tokens" if "input_tokens" in first else "prompt_tokens"),
                median_explicit_catalog_tokens=med(rows, "explicit_catalog_tokens"),
                latency_metric=latency_name if latency is not None else None,
                median_latency_ms=1000 * latency if latency is not None else None,
                median_internalization_ms=1000 * internalize if internalize is not None else None,
                median_internalization_plus_generation_ms=1000 * median(subtotal) if subtotal else None,
                peak_gpu_gib=max(peaks) / 2**30 if peaks else None, peak_gpu_metric=memory_field if peaks else None,
                peak_cpu_rss_gib=max(rss) / 2**30 if rss else None,
                cache_mib=sum(cache.values()) / 2**20 if cache else None,
                hardware=manifest.get("gpu") or manifest.get("cpu_model"), attention=attention(manifest),
                prompt_version=manifest.get("prompt_version"), selection=manifest.get("selection_mode") or manifest.get("selection"),
                seed=manifest.get("seed", manifest.get("args", {}).get("seed")),
                job_id=manifest.get("slurm_job_id"), array_task_id=manifest.get("slurm_array_task_id"),
                checkpoint_sha256=manifest.get("checkpoint_sha256"), git_commit=manifest.get("git_commit"),
                source=source, notes=notes)
