"""Validate the archived sweep and estimate paired, query-cluster intervals."""

import argparse
from collections import Counter
from datetime import datetime
import math
from pathlib import Path
import re

import numpy as np

from common import (FILES, FAMILIES, SIZES, MASTER_FIELDS, REPO, ROOT, attention, digest,
                    flat, identities, method_row, read_csv, read_json, read_run, require, unpack, write_csv, write_json)


STEPS = tuple(range(0, 5001, 500))
BASELINE, FINAL = STEPS[0], STEPS[-1]
BOOTSTRAP_SEED, REPLICATES = 5470, 10_000
TRAINING_ARCHIVE = "setup4-training-provenance-20261206T014618Z.tar.gz"


def near(actual, expected, label):
    require(math.isclose(float(actual), expected, rel_tol=0, abs_tol=1e-9),
            f"{label}: got {actual}, expected {expected}")


def unique_index(rows, key, expected, source):
    indexed = {key(r): r for r in rows}
    require(len(indexed) == len(rows) and set(indexed) == set(expected),
            f"{source}: incomplete or repeated keys")
    return indexed


def load_sweep(root):
    run_root = root / "tool_selection/results/setup_4_checkpoint_sweep"
    numbered = []
    for path in sorted(run_root.iterdir()):
        match = re.fullmatch(r"\d{8}T\d{6}Z_step(\d+)", path.name)
        require(path.is_dir() and match is not None, f"unexpected sweep member: {path}")
        numbered.append((int(match[1]), path))
    paths = unique_index(numbered, lambda t: t[0], STEPS, "checkpoint manifest directory")
    run_data = {}
    reference = None
    settings = None
    provenance = []
    for step in STEPS:
        path = paths[step][1]
        manifest, _, files = read_run(path, reference)
        rows = flat(files)
        if reference is None:
            reference = identities(rows)
        args = manifest["args"]
        require(manifest["experiment_id"] == "setup_4_checkpoint_sweep" and
                manifest["checkpoint_tag"] == f"step{step}" and
                args["tag"] == f"step{step}" and args["checkpoint"] == manifest["checkpoint"],
                f"{path}: checkpoint labels disagree")
        if step:
            require(Path(manifest["checkpoint"]).parent.name == f"checkpoint-{step}",
                    f"{path}: checkpoint path does not agree with its step")
        else:
            require(manifest["checkpoint"].endswith("gemma_demo/checkpoint-80000/pytorch_model.bin"),
                    "step zero is not the released Gemma demo D2L checkpoint")
        p = {k: manifest[k] for k in ("base_model", "prompt_version", "selection_mode",
                                      "git_commit", "git_dirty", "gpu", "torch", "transformers",
                                      "python", "platform", "data_sha256")}
        p.update(attention=attention(manifest), eval_seed=args["seed"], no_flash_attn=args["no_flash_attn"],
                 files=args["files"], limit=args["limit"])
        require(p["eval_seed"] == 5470 and set(p["files"]) == set(FILES) and len(p["files"]) == 8,
                f"{path}: unexpected seed or file list")
        if settings is None:
            settings = p
        require(p == settings, f"{path}: protocol or environment changed within the sweep")
        provenance.append(dict(step=step, job_id=manifest["slurm_job_id"], checkpoint=manifest["checkpoint"],
                               checkpoint_sha256=manifest.get("checkpoint_sha256"),
                               manifest=str((path / "manifest.json").relative_to(root)), command=manifest["command"],
                               started_at_utc=manifest.get("started_at_utc")))
        run_data[step] = (path, manifest, files)
    return run_data, reference, settings, provenance


def runtime_and_accuracy(root, run_data):
    combined = unique_index(read_csv(root / "setup4_combined_results.csv"), lambda r: int(r["steps"]),
                            STEPS, "combined CSV")
    details = unique_index(read_csv(root / "setup4_detailed_results.csv"),
                           lambda r: (int(r["steps"]), r["file"]),
                           [(s, f) for s in STEPS for f in FILES], "detailed CSV")
    training = unique_index(read_csv(root / "setup4_training_metrics.csv"), lambda r: int(r["steps"]),
                            STEPS, "training CSV")
    full_hours = float(training[FINAL]["estimated_gpu_hours"])
    require(full_hours > 0, "invalid full training time")
    out, per_condition, master = [], [], []
    for step, (path, manifest, files) in run_data.items():
        labeled = [(name, len(rows), sum(r["correct"] for r in rows)) for name, rows in files.items()]
        counts = {k: sum(score for name, _, score in labeled if name.startswith(k)) for k in FAMILIES}
        n = sum(n for _, n, _ in labeled)
        correct = sum(counts.values())
        hours = float(training[step]["estimated_gpu_hours"])
        seconds = float(training[step]["estimated_elapsed_seconds"])
        loss = training[step]["training_loss"]
        c, label = combined[step], f"checkpoint {step}"
        for key, value in dict(examples=n, correct=correct, overall_accuracy_percent=100*correct/n,
                               anonymous_accuracy_percent=100*counts["random_anonymous"]/800,
                               named_accuracy_percent=100*counts["hard_named"]/800,
                               training_gpu_hours=hours, training_time_saved_percent=100*(1-hours/full_hours),
                               budget_percent=100*step/FINAL).items():
            near(c[key], value, f"{label} combined CSV {key}")
        near(training[step]["budget_fraction"], step/FINAL, f"{label} step fraction")
        near(seconds / 3600, hours, f"{label} runtime seconds to hours")
        if step:
            near(c["training_loss"], float(loss), f"{label} training loss")
            require(out[-1]["estimated_training_gpu_hours"] < hours, f"{label}: runtime is not cumulative")
        else:
            require(not c["training_loss"] and not loss and seconds == 0 and hours == 0, "step 0 has training cost or loss")
        for name, count, score in labeled:
            r = details[(step, name)]
            for key, value in dict(examples=count, correct=score, accuracy_percent=100*score/count).items():
                near(r[key], value, f"{label} detailed CSV {name} {key}")
            family, size, _ = name.rsplit("_", 2)
            per_condition.append(dict(step=step, family=family, catalog_size=int(size), file=name,
                                      examples=count, correct=score, accuracy_percent=100*score/count))
        out.append(dict(step=step, examples=n, correct=correct, accuracy_percent=100*correct/n,
                        random_anonymous_accuracy_percent=100*counts["random_anonymous"]/800,
                        hard_named_accuracy_percent=100*counts["hard_named"]/800,
                        estimated_elapsed_training_seconds=seconds, estimated_training_gpu_hours=hours,
                        full_training_time_percent=100*hours/full_hours, training_time_saved_gpu_hours=full_hours-hours,
                        training_time_saved_percent=100*(1-hours/full_hours),
                        fraction_of_updates=step/FINAL, logged_training_loss=float(loss) if loss else None))
        master.append(method_row(f"setup4 step {step}", "Jimmy original · Setup 4", "D2L query only",
                                 manifest, flat(files), str(path.relative_to(REPO)), steps=step, hours=hours,
                                 notes="Original FlashAttention sweep; training time is an estimate from supplied metrics."))
    baseline, final = (out[i]["accuracy_percent"] for i in (0, -1))
    require(final > baseline, "retained improvement undefined")
    for row in out:
        value, cost = row["accuracy_percent"], row["estimated_training_gpu_hours"]
        dominators = [r["step"] for r in out if r["estimated_training_gpu_hours"] <= cost
                      and r["accuracy_percent"] >= value and (r["estimated_training_gpu_hours"] < cost
                                                              or r["accuracy_percent"] > value)]
        row.update(delta_from_final_pp=value-final, absolute_gap_from_final_pp=abs(value-final),
                   improvement_over_pretrained_pp=value-baseline,
                   final_improvement_retained_percent=100*(value-baseline)/(final-baseline),
                   pareto_frontier=not dominators,
                   dominated_by_steps=";".join(str(s) for s in dominators))
    return out, per_condition, master


def scopes(rows):
    yield "overall", np.ones(len(rows), dtype=bool)
    for family in FAMILIES:
        yield family, np.array([r["file"].startswith(family) for r in rows])
    for size in SIZES:
        yield f"catalog_{size}", np.array([r["num_tools"] == size for r in rows])
    for family in FAMILIES:
        for size in SIZES:
            yield f"{family}_{size}", np.array([r["file"].startswith(family) and r["num_tools"] == size for r in rows])


def resample_panel(weight, clusters, wins, n_clusters):
    counts = np.bincount(clusters, minlength=n_clusters)
    success = np.zeros((n_clusters, wins.shape[1]), dtype=np.int64)
    np.add.at(success, clusters, wins)
    denominator = weight @ counts
    require((denominator > 0).all(), "empty panel in one or more bootstrap samples")
    return 100 * (weight @ success) / denominator[:, None]


def paired_analysis(run_data):
    before = flat(run_data[BASELINE][2])
    cluster_keys = dict.fromkeys(r["query"] for r in before)
    lookup = {q: i for i, q in enumerate(cluster_keys)}
    clusters = np.array([lookup[r["query"]] for r in before])
    n_clusters = len(cluster_keys)
    require(n_clusters == 196, f"expected 196 exact-query clusters; found {n_clusters}")
    wins = np.array([[r["correct"] for r in flat(run_data[s][2])] for s in STEPS], dtype=np.bool_).T
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    weight = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=REPLICATES)
    require((weight.sum(axis=1) == n_clusters).all(), "bad replicate cluster count")
    comparisons = [(i, 0) for i in range(1, len(STEPS))] + [(i, len(STEPS)-1) for i in range(len(STEPS)-1)]
    estimate_rows, draws, switches = [], [], []
    row_4000 = STEPS.index(4000)
    range_hist = Counter(int(x) for x in np.bincount(clusters))
    for label, mask in scopes(before):
        sub = wins[mask]
        observed = 100 * sub.mean(axis=0)
        boot = resample_panel(weight, clusters[mask], sub, n_clusters)
        for i, ref in comparisons:
            effect = 100 * (int(sub[:, i].sum())-int(sub[:, ref].sum())) / len(sub)
            delta = boot[:, i]-boot[:, ref]
            lo, hi = np.quantile(delta, (0.025, 0.975))
            estimate_rows.append(dict(scope=label, checkpoint_step=STEPS[i], reference_step=STEPS[ref],
                examples=int(len(sub)), clusters_in_scope=int(len(np.unique(clusters[mask]))),
                checkpoint_accuracy_percent=float(observed[i]), reference_accuracy_percent=float(observed[ref]),
                difference_pp=effect, ci95_low_pp=float(lo), ci95_high_pp=float(hi)))
            draws.append(delta)
        old, new = sub[:, row_4000], sub[:, -1]
        cell = dict(scope=label, examples=len(sub), newly_correct=int(np.sum(~old & new)),
                    newly_incorrect=int(np.sum(old & ~new)), correct_in_both=int(np.sum(old & new)),
                    incorrect_in_both=int(np.sum(~old & ~new)))
        require(sum(cell[k] for k in ("newly_correct", "newly_incorrect", "correct_in_both",
                                      "incorrect_in_both")) == len(sub), "paired transitions do not add up")
        require(cell["newly_correct"] - cell["newly_incorrect"] == new.sum() - old.sum(),
                "paired transitions do not match net change")
        switches.append(cell)
    effects = np.array([r["difference_pp"] for r in estimate_rows])
    boot = np.array(draws).T
    sd = boot.std(axis=0, ddof=1)
    nonconstant = sd > 1e-12
    critical = float(np.quantile(np.max(np.abs((boot[:, nonconstant] - effects[nonconstant]) /
                                              sd[nonconstant]), axis=1), 0.95))
    for record, se in zip(estimate_rows, sd):
        record.update(sampling_se_pp=float(se),
                      simultaneous_ci95_low_pp=float(record["difference_pp"] - critical * se),
                      simultaneous_ci95_high_pp=float(record["difference_pp"] + critical * se))
    meta = dict(cluster_key="exact, untrimmed query text in archived records", clusters=n_clusters,
                records_per_cluster_histogram=dict(sorted(range_hist.items())),
                resampling="Multinomial counts from 196 clusters drawn with replacement; all records in each selected cluster retained together. Percentages are record-weighted within scope.",
                seed=BOOTSTRAP_SEED, generator="NumPy default_rng / PCG64",
                replicates=REPLICATES, pointwise_interval="2.5th and 97.5th percentiles",
                family_contrasts=len(estimate_rows), simultaneous_interval="Observed difference ± 95th percentile of maximum absolute centered standardized deviation across all nonconstant exported comparisons × bootstrap SD",
                simultaneous_critical_value=critical, direction="checkpoint minus reference (pp); transitions use 5,000 minus 4,000")
    return estimate_rows, switches, meta


def loss_association(rows):
    def rank(x):
        return [sum(v < a for v in x)+(sum(v == a for v in x)+1)/2 for a in x]
    recorded = [r for r in rows if r["logged_training_loss"] is not None]
    loss = [r["logged_training_loss"] for r in recorded]
    acc = [r["accuracy_percent"] for r in recorded]
    return dict(checkpoints=len(recorded), pearson_r=float(np.corrcoef(loss, acc)[0, 1]),
                spearman_rho=float(np.corrcoef(rank(loss), rank(acc))[0, 1]),
                interpretation="Descriptive association across checkpoints on one trained trajectory. No independent training seeds or causal interpretation.")


def audit_training_archive(archive, rows):
    source = unpack(archive, ROOT / "inputs")
    folder = source / "global/cfs/cdirs/m4999/farhan-data/checkpoints"
    final_history = read_json(folder / "checkpoint-5000/trainer_state.json")["log_history"]
    checked = []
    for r in rows[1:]:
        step = r["step"]
        path = folder / f"checkpoint-{step}/trainer_state.json"
        data = read_json(path)
        history = data["log_history"]
        latest = next(x for x in reversed(history) if x["step"] == step and "loss" in x)
        require(data["global_step"] == step and history == final_history[:len(history)] and
                math.isclose(latest["loss"], r["logged_training_loss"], abs_tol=5e-5),
                f"{path}: Trainer state, loss or prefix disagrees with the sweep")
        checked.append(dict(step=step, trainer_loss=latest["loss"], logged_learning_rate=latest["learning_rate"],
                            logged_runtime_seconds=latest.get("train_runtime"), state_sha256=digest(path)))
    lines = (folder / "debug.log").read_text().splitlines()
    start = next(x for x in lines if "INFO: Logging to:" in x)
    finish = next(x for x in lines if "INFO: Training run finished and saved to" in x)
    stamp = lambda x: datetime.fromisoformat(x[:19])
    elapsed = (stamp(finish) - stamp(start)).total_seconds()
    job = re.search(r"nid\d+_(\d+)_", start)
    return dict(archive=archive.name, sha256=digest(archive), training_job_id=job[1] if job else None,
                debug_start_timestamp=start[:19], debug_finish_timestamp=finish[:19],
                debug_envelope_seconds=elapsed, supplied_final_training_seconds=rows[-1]["estimated_elapsed_training_seconds"],
                timing_note="Debug interval includes setup and saving; Trainer entries do not log step elapsed time. Archive file modification times are from copying the backup, not training.",
                trainer_checkpoints=checked)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=REPO / "setup4_full_predictions.tar.gz")
    cli.add_argument("--training-provenance", type=Path)
    args = cli.parse_args()
    source = unpack(args.archive, ROOT / "inputs")
    runs, reference, protocol, manifests = load_sweep(source)
    rows, per_condition, master = runtime_and_accuracy(source, runs)
    effects, switches, boot = paired_analysis(runs)
    training_archive = args.training_provenance or REPO / TRAINING_ARCHIVE
    training_audit = (audit_training_archive(training_archive, rows)
                      if args.training_provenance or training_archive.is_file() else None)
    limits = []
    for tolerance in (1, 2, 5):
        earliest = next(r for r in rows if r["absolute_gap_from_final_pp"] <= tolerance)
        limits.append(dict(tolerance_pp=tolerance, earliest_step=earliest["step"],
                           gap_pp=earliest["absolute_gap_from_final_pp"],
                           estimated_training_gpu_hours=earliest["estimated_training_gpu_hours"],
                           training_time_saved_gpu_hours=earliest["training_time_saved_gpu_hours"],
                           training_time_saved_percent=earliest["training_time_saved_percent"]))
    result = ROOT / "results"
    result.mkdir(exist_ok=True)
    write_csv(result / "checkpoint_efficiency.csv", rows)
    write_csv(result / "checkpoint_conditions.csv", per_condition)
    write_csv(result / "paired_bootstrap.csv", effects)
    write_csv(result / "paired_4000_to_5000_transitions.csv", switches)
    write_csv(result / "earliest_within_final.csv", limits)
    write_csv(result / "setup4_methods.csv", master, MASTER_FIELDS)
    write_json(result / "sweep_statistics.json", dict(archive=args.archive.name, sha256=digest(args.archive),
        checkpoints=len(runs), examples_per_checkpoint=len(reference), prediction_rows=len(runs)*len(reference),
        files_per_checkpoint=len(FILES), examples_per_file=200,
        validation=["Recomputed raw exact-match scores against saved ground truth.",
                    "Verified identical ordered IDs, query text, catalog sizes and labels at all checkpoints.",
                    "Confirmed manifest data SHA256 values against the repository freeze list.",
                    "Cross-checked all detailed and combined accuracy rows, plus loss, seconds/hours and time percentages."],
        runtime_note="Supplied cumulative training runtime estimates. Trainer checkpoint states lack step timings; job allocation and evaluation times are not used.",
        training_provenance=training_audit,
        protocol=protocol, run_manifests=manifests, bootstrap=boot, pointwise_and_simultaneous_effects=effects,
        transitions_4000_to_5000=switches, earliest_within_final=limits,
        loss_association=loss_association(rows), efficiency=rows))
    print(f"Validated {len(runs)} checkpoints, {len(reference)*len(runs):,} predictions and {boot['clusters']} query clusters.")


if __name__ == "__main__":
    main()
