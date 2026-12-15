"""Collect completed A/B/C evaluation artifacts without models or caches (stdlib only)."""

import argparse
import io
import json
import os
import re
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

PREDICTIONS = tuple(f"predictions_{family}_{size}_tools.jsonl"
                    for family in ("random_anonymous", "hard_named") for size in (4, 8, 16, 24))


def kind(m):
    if m.get("model_mode") in ("plain", "d2l") and m.get("context_mode"):
        return "partial_context"
    if (m.get("retriever"), m.get("selector"), m.get("k")) == ("embedding", "direct", 1):
        if "warm" in m.get("experiment_id", "").lower():
            return "bge_warm"
    return None


def main():
    scratch_env = os.environ.get("PSCRATCH")
    if not scratch_env:
        raise SystemExit("Set PSCRATCH by running this script on a Perlmutter login node.")
    scratch = Path(scratch_env)
    poster = scratch / "tool-lora-poster-20261206"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path, default=[poster / "results",
                        scratch / "tool-lora/tool_selection/results"])
    parser.add_argument("--job", action="append", default=[], help="Also collect this Slurm job's status")
    args = parser.parse_args()
    known_jobs = set(args.job)
    receipts = set(poster.glob("*.job"))
    for receipt in receipts:
        value = receipt.read_text().strip().split(";", 1)[0]
        if re.fullmatch(r"[0-9]+", value):
            known_jobs.add(value)
    selected, incomplete = {}, {}
    for root in args.roots:
        for manifest in sorted(root.rglob("manifest.json")):
            m = json.loads(manifest.read_text())
            category = kind(m)
            if category is None or m.get("args", {}).get("limit") is not None:
                continue
            path = manifest.parent.resolve()
            if m.get("slurm_job_id"):
                known_jobs.add(str(m["slurm_job_id"]))
            files = [path / "manifest.json", path / "summary.json", *(path / p for p in PREDICTIONS)]
            if not all(p.is_file() and not p.is_symlink() for p in files):
                incomplete[str(path)] = "missing summary, manifest or prediction file"
                continue
            counts = []
            for p in files[2:]:
                with p.open("rb") as handle:
                    counts.append(sum(bool(line.strip()) for line in handle))
            if counts != [200] * len(PREDICTIONS):
                incomplete[str(path)] = f"unexpected rows per file: {counts}"
                continue
            selected[path] = category, files

    if not all(re.fullmatch(r"[0-9]+", job) for job in known_jobs):
        raise ValueError("Only numeric Slurm job IDs can be archived")
    accounting = ""
    if known_jobs:
        result = subprocess.run(["sacct", "-X", "-P", "-j", ",".join(sorted(known_jobs)),
                                 "--format=JobID,JobName,State,ExitCode,Elapsed,AllocCPUS,NodeList,SubmitLine%2000"],
                                capture_output=True, text=True, check=False)
        accounting = result.stdout if result.returncode == 0 else result.stderr

    logs = {p for job in known_jobs for p in (poster / "logs").glob(f"*-{job}*.out")
            if re.search(rf"-{job}(?:_|\.)", p.name)}
    for root in [scratch / "tool-lora", *args.roots]:
        for job in known_jobs:
            logs.update(root.glob(f"slurm-*-{job}_*.out"))
    inventory = dict(included=[dict(kind=category, source=str(p), archive_path=f"runs/{i:03d}/{p.name}")
                               for i, (p, (category, _)) in enumerate(selected.items(), 1)],
                     incomplete=incomplete, scanned=[str(p) for p in args.roots], jobs=sorted(known_jobs))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive_path = scratch / f"tool-lora-overnight-{timestamp}.tar.gz"
    with tarfile.open(archive_path, "x:gz") as archive:
        for entry, (_, files) in zip(inventory["included"], selected.values()):
            for extra in ("metrics.csv", "results.csv", "timing.json"):
                p = files[0].parent / extra
                if p.is_file() and not p.is_symlink():
                    files.append(p)
            for p in files:
                archive.add(p, arcname=f'{entry["archive_path"]}/{p.name}', recursive=False)
        for i, p in enumerate(sorted(receipts | logs | {poster / "checkpoints.tsv", poster / "checkpoint-inventory.txt"})):
            if p.is_file() and not p.is_symlink():
                archive.add(p, arcname=f"metadata/{i:03d}/{p.name}", recursive=False)
        for name, value in (("inventory.json", json.dumps(inventory, indent=2) + "\n"),
                            ("sacct.txt", accounting)):
            data = value.encode()
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    print(f"Archived {len(selected)} complete runs; {len(incomplete)} incomplete candidates are listed in inventory.json.")
    print(f"Archive: {archive_path}")
    print(f"Copy from your laptop: scp {os.environ['USER']}@perlmutter.nersc.gov:{archive_path} .")


if __name__ == "__main__":
    main()
