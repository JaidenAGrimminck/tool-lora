"""Validate downloaded A/B/C results, link controls and update the poster tables."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from analyze_sweep import resample_panel
from archive_overnight import kind
from common import (FAMILIES, MASTER_FIELDS, ROOT, REPO, flat, method_row, read_csv, read_json, read_run,
                    require, unpack, write_csv, write_json)
from integrate import ARCHIVES, INPUTS, RESULTS, bge_profile, cold_bge, sweep_reference
from plot_incoming import make_figures, overview

PROTOCOL = ("base_model", "prompt_version", "attn_implementation", "selection_mode", "seed",
            "chat_template", "git_commit", "torch", "transformers")
BGE_PROTOCOL = ("retriever", "selector", "k", "embedding_model", "embedding_revision", "embedding_pooling",
                "embedding_overflow_policy", "embedding_window_tokens", "embedding_query_prefix",
                "document_version", "retrieval_device", "seed", "cpu_model", "cpu_count", "data_sha256", "git_commit")
MATCH_FIELDS = ("d2l_run", "plain_run", "context_mode", "trajectory", "total_updates", "examples", "clusters",
                "median_prompt_tokens", "median_explicit_catalog_tokens", "d2l_accuracy_percent",
                "plain_accuracy_percent", "adapter_benefit_pp", "ci95_low_pp", "ci95_high_pp")
PLAIN_FIELDS = ("protocol", "compressed_run", "full_catalog_run", "examples", "clusters", "compressed_accuracy_percent",
                "full_catalog_accuracy_percent", "difference_pp", "ci95_low_pp", "ci95_high_pp",
                "compressed_median_prompt_tokens", "full_catalog_median_prompt_tokens", "median_tokens_reduction_percent",
                "matched_gpu", "compressed_generation_median_ms", "full_catalog_generation_median_ms",
                "generation_median_reduction_percent", "compressed_peak_gpu_gib", "full_catalog_peak_gpu_gib",
                "peak_gpu_reduction_percent")
CONDITION_FIELDS = ("comparison", "context_mode", "trajectory", "total_updates", "condition", "candidate_run",
                    "control_run", "examples", "clusters", "candidate_correct", "control_correct",
                    "candidate_accuracy_percent", "control_accuracy_percent", "difference_pp",
                    "ci95_low_pp", "ci95_high_pp")


def partial_signature(m, data):
    return (json.dumps([m[k] for k in (*PROTOCOL, "context_mode", "description_token_budget", "example_prompt")],
                       sort_keys=True),
            tuple((r["prompt_tokens"], r["explicit_catalog_tokens"]) for r in data))


def partial_protocol_id(m):
    from hashlib import sha256
    return sha256(json.dumps([m[k] for k in PROTOCOL], sort_keys=True).encode()).hexdigest()[:10]


def read_partial(m, data):
    d2l = m["model_mode"] == "d2l"
    require(all(m[k] is d2l for k in ("hypernetwork_resident", "hypernetwork_loaded", "adapter_generated")),
            "manifest disagrees with model mode")
    require(bool(m["example_internalized_catalog"]) == d2l,
            "D2L must report full-catalog internalization and plain must not internalize")
    require(m["base_model"] == "google/gemma-2-2b-it" and m["selection_mode"] == "candidate_constrained",
            "unexpected partial-context model or decoder")
    for r in data:
        require((r["model_mode"], r["context_mode"], r["description_token_budget"]) ==
                (m["model_mode"], m["context_mode"], m["description_token_budget"]) and
                r["internalized"] is d2l and r["hypernetwork_resident"] is d2l and
                0 <= r["explicit_catalog_tokens"] <= r["prompt_tokens"] and
                (d2l or r["internalize_seconds"] == 0), "partial-context records disagree with manifest")
    return partial_signature(m, data)


def lineage(m, known, original_costs, evidence):
    if m["model_mode"] == "plain":
        return "Partial-context plain controls", None, None
    checkpoint, sha = m.get("checkpoint") or "", m.get("checkpoint_sha256")
    mapped = known.get(sha)
    if mapped:
        return mapped
    if checkpoint.endswith("/trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin") or checkpoint == (
            "trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin"):
        return "Jimmy original checkpoint lineage", 0, 0
    match = re.fullmatch(r"/global/cfs/cdirs/m4999/farhan-data/checkpoints/checkpoint-(\d+)/pytorch_model.bin", checkpoint)
    if match and int(match[1]) in original_costs:
        step = int(match[1])
        evidence.append("checkpoint update attribution is by original CFS path; no historical weight hash")
        return "Jimmy original checkpoint lineage", step, original_costs[step]
    return "Unmapped D2L checkpoint", None, None


def paired_gain(control, adapted, bootstrap, mask=None):
    weight, cluster, count = bootstrap
    wins = np.column_stack(([r["correct"] for r in control], [r["correct"] for r in adapted]))
    if mask is not None:
        wins, cluster = wins[mask], cluster[mask]
    draws = resample_panel(weight, cluster, wins, count)
    low, high = np.quantile(draws[:, 1] - draws[:, 0], [.025, .975])
    return (100 * (int(wins[:, 1].sum()) - int(wins[:, 0].sum())) / len(wins), float(low), float(high))


def by_condition(control, candidate, bootstrap, masks, comparison):
    c, a = control["row"], candidate["row"]
    for family, mask in masks.items():
        n = int(mask.sum())
        require(n == 800, f"{family}: expected 800 aligned records")
        gain, lo, hi = paired_gain(control["data"], candidate["data"], bootstrap, mask)
        control_correct = sum(r["correct"] for r, keep in zip(control["data"], mask) if keep)
        candidate_correct = sum(r["correct"] for r, keep in zip(candidate["data"], mask) if keep)
        yield dict(comparison=comparison, context_mode=a["context_mode"], trajectory=a["trajectory"],
                   total_updates=a["total_updates"], condition=family, candidate_run=a["run"], control_run=c["run"],
                   examples=n, clusters=len(np.unique(bootstrap[1][mask])), candidate_correct=candidate_correct,
                   control_correct=control_correct, candidate_accuracy_percent=100*candidate_correct/n,
                   control_accuracy_percent=100*control_correct/n, difference_pp=gain, ci95_low_pp=lo, ci95_high_pp=hi)


def load_bge_pair(cold_path, warm_manifest, warm_rows, reference, allocations):
    cm, cs, by_file = read_run(cold_path, reference)
    cold_rows = flat(by_file)
    same = [k for k in BGE_PROTOCOL if cm.get(k) != warm_manifest.get(k)]
    require(not same, f"BGE protocols differ: {', '.join(same)}")
    require(cm["args"]["cache_dir"] == warm_manifest["args"]["cache_dir"], "BGE cache directories differ")
    comparison_fields = ("catalog_sha256", "predicted_tool", "retrieved_names_rank_order", "recall_at_8")
    require(all(all(a[k] == b[k] for k in comparison_fields) for a, b in zip(cold_rows, warm_rows)),
            "BGE predictions, rankings or catalog digests changed between cache states")
    a, b = (allocations.get(str(m.get("slurm_job_id"))) for m in (cm, warm_manifest))
    require(a is None or b is None or a == b, f"BGE Slurm CPU allocations differ: {a} versus {b}")
    note = f"Both jobs allocated {a} Slurm CPUs." if a and b else "At least one Slurm CPU allocation is unverified."
    return bge_profile(cm, cs, cold_rows, "cold"), note


def slurm_cpus(path):
    if not path.is_file():
        return {}
    import csv
    return {row["JobID"]: int(row["AllocCPUS"]) for row in
            csv.DictReader(path.read_text().splitlines(), delimiter="|")
            if row.get("AllocCPUS", "").isdigit() and row["State"] == "COMPLETED"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="*", type=Path, help="Overnight tar.gz file(s); omit to render the core overview.")
    parser.add_argument("--checkpoint-map", type=Path,
                        help="CSV columns: checkpoint_sha256,trajectory,total_updates,estimated_training_gpu_hours")
    args = parser.parse_args()
    master = read_csv(RESULTS / "master_comparison.csv")
    if not args.archive:
        overview(master)
        print("Rendered the verified core overview; no overnight files were provided.")
        return
    audit = {"archives": {}, "unmatched_d2l": [], "validation_errors": [], "bge_pairs": []}
    provenance = read_json(RESULTS / "integration_audit.json")
    known = {r["sha256"]: ("Farhan filtered continuation" if tag == "filtered5000" else "Farhan filtered",
                           r["total_training_steps"], None)
             for tag, r in provenance.get("farhan_final_official", {}).get("models", {}).items()}
    if args.checkpoint_map:
        for r in read_csv(args.checkpoint_map):
            require(re.fullmatch(r"[a-f0-9]{64}", r["checkpoint_sha256"]) and r["trajectory"],
                    "checkpoint map requires a SHA256 and training trajectory")
            hours = float(r["estimated_training_gpu_hours"]) if r.get("estimated_training_gpu_hours") else None
            known[r["checkpoint_sha256"]] = (r["trajectory"], int(r["total_updates"]), hours)
    costs = {int(r["step"]): float(r["estimated_training_gpu_hours"])
             for r in read_csv(RESULTS / "checkpoint_efficiency.csv")}

    reference = sweep_reference()
    seen, partial, warm, allocations = set(), [], [], {}
    for archive in args.archive:
        root = unpack(archive, INPUTS)
        audit["archives"][str(archive)] = {"sha256": (root / ".archive-sha256").read_text().strip()}
        inventory = root / "inventory.json"
        if inventory.is_file():
            audit["archives"][str(archive)]["inventory"] = read_json(inventory)
        allocations.update(slurm_cpus(root / "sacct.txt"))
        for path in sorted(root.rglob("manifest.json")):
            m = read_json(path)
            category = kind(m)
            if not category:
                continue
            identifier = (m.get("slurm_job_id"), m.get("slurm_array_task_id"), m["started_at_utc"], category)
            if identifier in seen:
                continue
            source = str(path.parent.relative_to(REPO))
            try:
                m, s, d = read_run(path.parent, reference)
                data = flat(d)
                if category == "partial_context":
                    signature = read_partial(m, data)
                    notes = ["D2L internalizes the full catalog." if m["model_mode"] == "d2l" else
                             "Plain Gemma uses only the explicit input."]
                    trajectory, step, cost = lineage(m, known, costs, notes)
                    label = f'{m["experiment_id"]}/{path.parent.name} [{m.get("slurm_job_id") or "no-job"}]'
                    row = method_row(label, trajectory, "D2L" if m["model_mode"] == "d2l" else "Plain Gemma",
                                     m, data, source, steps=step, hours=cost, notes=" ".join(notes))
                    partial.append(dict(row=row, manifest=m, data=data, signature=signature,
                                        protocol=partial_protocol_id(m)))
                else:
                    profile = bge_profile(m, s, data, "warm")
                    row = method_row(f'bge_warm [{m.get("slurm_job_id") or path.parent.name}]', "BGE release",
                                     "BGE-small · warm", m, data, source, notes="All 1,600 rows read disk cache; no index builds.")
                    warm.append((row, m, data, profile))
                seen.add(identifier)
            except (KeyError, ValueError, OSError) as e:
                audit["validation_errors"].append(dict(source=source, message=str(e)))

    matches, plain_comparisons, conditions = [], [], []
    if partial:
        queries = dict.fromkeys(row[3] for row in reference)
        lookup = {query: i for i, query in enumerate(queries)}
        boot = (np.random.default_rng(5470).multinomial(196, np.full(196, 1/196), size=10_000),
                np.array([lookup[row[3]] for row in reference]), len(queries))
        require(len(queries) == 196, "overnight data differ in query cluster count")
        masks = {name: np.array([r[1].startswith(name) for r in reference]) for name in FAMILIES}
        for protocol in sorted({r["protocol"] for r in partial}):
            plain = [r for r in partial if r["manifest"]["model_mode"] == "plain" and r["protocol"] == protocol]
            compact = [r for r in plain if r["row"]["context_mode"] == "names_desc_32" and
                       r["row"]["description_tokens_per_tool"] == 32]
            full = [r for r in plain if r["row"]["context_mode"] == "full_catalog"]
            if len(compact) != 1 or len(full) != 1:
                continue
            c, f = compact[0]["row"], full[0]["row"]
            pp, lo, hi = paired_gain(full[0]["data"], compact[0]["data"], boot)
            c_tokens, f_tokens = c["median_prompt_tokens"], f["median_prompt_tokens"]
            effect = dict(
                protocol=protocol, compressed_run=c["run"], full_catalog_run=f["run"],
                examples=len(reference), clusters=len(queries), compressed_accuracy_percent=c["accuracy_percent"],
                full_catalog_accuracy_percent=f["accuracy_percent"], difference_pp=pp, ci95_low_pp=lo, ci95_high_pp=hi,
                compressed_median_prompt_tokens=c_tokens, full_catalog_median_prompt_tokens=f_tokens,
                median_tokens_reduction_percent=100*(1-c_tokens/f_tokens))
            hc, hf = compact[0]["manifest"], full[0]["manifest"]
            if c["hardware"] and all(hc.get(k) == hf.get(k) for k in ("gpu", "gpu_total_memory_bytes")) and (
                c["peak_gpu_metric"] == f["peak_gpu_metric"] == "workflow_peak_gpu_memory_bytes"
            ):
                effect.update(matched_gpu=c["hardware"], compressed_generation_median_ms=c["median_latency_ms"],
                              full_catalog_generation_median_ms=f["median_latency_ms"],
                              generation_median_reduction_percent=100*(1-c["median_latency_ms"]/f["median_latency_ms"]),
                              compressed_peak_gpu_gib=c["peak_gpu_gib"], full_catalog_peak_gpu_gib=f["peak_gpu_gib"],
                              peak_gpu_reduction_percent=100*(1-c["peak_gpu_gib"]/f["peak_gpu_gib"]))
            plain_comparisons.append(effect)
            conditions.extend(by_condition(full[0], compact[0], boot, masks, "compressed_minus_full_plain"))
        for run in (r for r in partial if r["manifest"]["model_mode"] == "d2l"):
            adapted = run["row"]
            choices = [r for r in partial if r["manifest"]["model_mode"] == "plain" and r["signature"] == run["signature"]]
            if not choices or any(
                [v["predicted_tool"] for v in r["data"]] != [v["predicted_tool"] for v in choices[0]["data"]]
                for r in choices[1:]
            ):
                audit["unmatched_d2l"].append(dict(run=adapted["run"], reason="no matched control" if not choices else
                                                  "matching plain runs disagree; no control selected"))
                continue
            control = next((r for r in choices if r["manifest"]["experiment_id"] == run["manifest"]["experiment_id"]),
                           choices[0])
            pp, lo, hi = paired_gain(control["data"], run["data"], boot)
            conditions.extend(by_condition(control, run, boot, masks, "d2l_minus_plain"))
            matches.append(dict(d2l_run=adapted["run"], plain_run=control["row"]["run"], context_mode=adapted["context_mode"],
                                trajectory=adapted["trajectory"], total_updates=adapted["total_updates"], examples=1600,
                                clusters=196, median_prompt_tokens=adapted["median_prompt_tokens"],
                                median_explicit_catalog_tokens=adapted["median_explicit_catalog_tokens"],
                                d2l_accuracy_percent=adapted["accuracy_percent"], plain_accuracy_percent=control["row"]["accuracy_percent"],
                                adapter_benefit_pp=pp, ci95_low_pp=lo, ci95_high_pp=hi))

    cold_archive = REPO / ARCHIVES[2]
    for row, m, data, profile in warm:
        pair = dict(run=row["run"], warm=profile)
        if cold_archive.is_file():
            try:
                pair["cold"], pair["allocation_note"] = load_bge_pair(
                    cold_bge(unpack(cold_archive, INPUTS)), m, data, reference, allocations)
            except (KeyError, ValueError) as e:
                pair["unpaired_reason"] = str(e)
        else:
            pair["unpaired_reason"] = "cold BGE archive unavailable"
        if "unpaired_reason" in pair:
            row["notes"] += f' Standalone measurement; {pair["unpaired_reason"]}.'
        audit["bge_pairs"].append(pair)
    for run in partial:
        master.append(run["row"])
    master.extend(row for row, *_ in warm)
    write_csv(RESULTS / "master_with_overnight.csv", master, MASTER_FIELDS)
    write_csv(RESULTS / "partial_context_matches.csv", matches, MATCH_FIELDS)
    write_csv(RESULTS / "plain_context_comparisons.csv", plain_comparisons, PLAIN_FIELDS)
    write_csv(RESULTS / "partial_context_by_condition.csv", conditions, CONDITION_FIELDS)
    profiles = [dict(pair=pair["run"], **pair[state]) for pair in audit["bge_pairs"]
                if "cold" in pair for state in ("cold", "warm")]
    write_csv(RESULTS / "bge_cache_latency.csv", profiles,
              ("pair", "state", "examples", "index_catalogs", "recall_at_8", "p50_ms", "p95_ms",
               "embedding_revision", "overflow_policy", "cache_bytes", "cpu", "job_id"))
    write_json(RESULTS / "overnight_audit.json", audit)
    make_figures(master, partial, matches, audit["bge_pairs"])
    print(f"Ingested {len(partial)} full partial-context runs, {len(matches)} matched controls, "
          f"and {len(warm)} full warm BGE runs; {len(audit['validation_errors'])} rejected.")


if __name__ == "__main__":
    main()
