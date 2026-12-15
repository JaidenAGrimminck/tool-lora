"""Verify and merge available official methods and Farhan's separate validation panels."""

import math
import re
from statistics import median, quantiles

from common import (EXPECTED_HASHES, FILES, MASTER_FIELDS, REPO, ROOT, attention, check_score, flat,
                    identities, method_row, read_csv, read_json, read_run, require, unpack, write_csv, write_json)

INPUTS = ROOT / "inputs"
RESULTS = ROOT / "results"
ARCHIVES = ("reduced-20261205T211625Z.tar.gz", "tool-lora-completed-20261205T182722Z.tar.gz",
            "tool-lora-retrieval-62701122.tar.gz")
FARHAN_PRIOR_RAW = "farhan-prior-official-20261206T014705Z.tar.gz"


def only(paths):
    found = list(paths)
    require(len(found) == 1, f"expected one source; found {found}")
    return found[0]


def sweep_reference():
    signature = read_json(RESULTS / "sweep_statistics.json")["sha256"]
    manifests = INPUTS.glob(f"*-{signature[:12]}/**/*_step0/manifest.json")
    return identities(flat(read_run(only(manifests).parent)[2]))


def cold_bge(root):
    return only(root.rglob("*_embedding_direct_k1/manifest.json")).parent


def bge_profile(manifest, summary, rows, state):
    overall = summary["overall"]
    disk = state == "warm"
    require((manifest["retriever"], manifest["selector"], manifest["k"], manifest["retrieval_device"])
            == ("embedding", "direct", 1, "cpu") and
            manifest["embedding_model"] == "BAAI/bge-small-en-v1.5",
            "expected CPU BGE-small direct top-1")
    require(all(r["catalog_cache_status"] == ("disk" if disk else "miss") and
                (r["index_seconds"] is None) == disk for r in rows), f"not an all-{state} BGE run")
    require(overall["index_catalogs"] == (0 if disk else len({r["catalog_sha256"] for r in rows})),
            f"{state} BGE index count disagrees with raw rows")
    for k in (1, 2, 4, 8):
        key = f"recall_at_{k}"
        require(overall[key] == sum(r[key] for r in rows) / len(rows), f"{state} BGE: invalid {key}")
    latency = [r["end_to_end_seconds"] for r in rows]
    p50, p95 = median(latency), quantiles(latency, n=100, method="inclusive")[94]
    for label, actual in (("p50", p50), ("p95", p95)):
        require(math.isclose(actual, overall["end_to_end_seconds"][label]), f"{state} BGE: invalid {label}")
    return dict(state=state, examples=len(rows), index_catalogs=overall["index_catalogs"],
                recall_at_8=overall["recall_at_8"], p50_ms=1000 * overall["end_to_end_seconds"]["p50"],
                p95_ms=1000 * overall["end_to_end_seconds"]["p95"],
                embedding_revision=manifest["embedding_revision"],
                overflow_policy=manifest["embedding_overflow_policy"],
                cache_bytes=overall["cache_bytes"], cpu=manifest.get("cpu_model"),
                job_id=manifest.get("slurm_job_id"))


def main():
    rows = read_csv(RESULTS / "setup4_methods.csv")
    reference = sweep_reference()
    available = {n: unpack(REPO / n, INPUTS) for n in ARCHIVES if (REPO / n).is_file()}
    report = {"missing_source_archives": [n for n in ARCHIVES if n not in available]}
    supplementary = []

    def add(path, name, lineage, method, *, steps=None, notes=None, extras=None):
        m, s, files = read_run(path, reference)
        data = flat(files)
        supplements = {k: s[k] for k in ("selection_mode", "cpu_model") if k in s}
        rows.append(method_row(name, lineage, method, {**m, **supplements, **(extras or {})}, data,
                               str(path.relative_to(REPO)), steps=steps, notes=notes))
        for condition, records in files.items():
            n, k = len(records), sum(r["correct"] for r in records)
            supplementary.append(dict(run=name, file=condition, examples=n, correct=k,
                                      accuracy_percent=100 * k / n))
        return m, s, data

    gemma = REPO / "tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained"
    if gemma.is_dir():
        add(gemma, "gemma_full_setup1", "Gemma baseline", "Gemma 2 2B · full context",
            notes="Legacy one-user-turn Hub template; not a matched partial-context control.",
            extras={"context_mode": "full_catalog"})
    else:
        report["missing_gemma_source"] = str(gemma.relative_to(REPO))
    if ARCHIVES[1] in available:
        root = available[ARCHIVES[1]]
        add(only(root.rglob("*_clef-flash_full/manifest.json")).parent, "clef_flash", "CLEF release", "CLEF-Flash",
            notes="Single forward-pass decision; input sequence and latency follow CLEF's own protocol.",
            extras={"context_mode": "full_catalog"})
        add(only(root.rglob("independent/*_checkpoint-80000/manifest.json")).parent, "released_d2l_eager",
            "Released D2L eager recheck", "D2L · pretrained · eager", steps=0,
            notes="Separate eager protocol; not the 30.75% FlashAttention sweep baseline.")
    if ARCHIVES[2] in available:
        m, s, data = add(cold_bge(available[ARCHIVES[2]]), "bge_cold", "BGE release", "BGE-small · cold",
                         notes="CPU direct top-1; 1,600 index builds. Cache overflow uses complete token windows.")
        report["bge_cold"] = bge_profile(m, s, data, "cold")

    if ARCHIVES[0] in available:
        root = only(available[ARCHIVES[0]].glob("*/prior_official.csv")).parent
        prior = {}
        prior_source = REPO / FARHAN_PRIOR_RAW
        raw_root = unpack(prior_source, INPUTS) if prior_source.is_file() else None
        prior_predictions = {}
        for entry in read_csv(root / "prior_official.csv"):
            path = root / "sources" / entry["source"].lstrip("/")
            m, s = (read_json(path / k) for k in ("manifest.json", "summary.json"))
            per_file = s["per_file"]
            n, k = (sum(r[key] for r in per_file.values()) for key in ("examples", "correct"))
            require(m["data_sha256"] == EXPECTED_HASHES and set(per_file) == set(FILES) and
                    all(r["examples"] == 200 for r in per_file.values()) and
                    (n, k, k / n, m["slurm_job_id"]) ==
                    (int(entry["examples"]), int(entry["correct"]), float(entry["accuracy"]), entry["slurm_job_id"]),
                    f"{path}: reported number does not match archived summary")
            arm = entry["arm"]
            prior[arm] = k
            next_path = raw_root / entry["source"].lstrip("/") if raw_root else None
            if next_path and (next_path / "manifest.json").is_file():
                raw_m, raw_s, prior_predictions[arm] = add(
                    next_path, f"farhan_prior_{arm}", "Farhan query-only pilot / matched arms",
                    "D2L · " + arm.replace("_", " "), steps=int(entry["total_updates"]),
                    notes="Raw official predictions from the earlier eager protocol; kept separate from the final pair.")
                require(raw_m == m and raw_s["per_file"] == per_file, f"{next_path}: source artifacts differ")
                continue
            rows.append(dict(run=f"farhan_prior_{arm}", trajectory="Farhan query-only pilot / matched arms",
                             method="D2L · " + arm.replace("_", " "), split="official_frozen_1600",
                             total_updates=int(entry["total_updates"]), examples=n, correct=k, accuracy_percent=100*k/n,
                             job_id=m["slurm_job_id"], attention=attention(m), prompt_version=m["prompt_version"],
                             selection=m["selection_mode"], seed=m["args"]["seed"], git_commit=m["git_commit"],
                             source=str(path.relative_to(REPO)), notes="Manifest + per-file summary verified; prior raw predictions absent."))
        official = only(root.rglob("job-62677076/comparison.json"))
        comparison = read_json(official)
        data_by_step = {}
        for step in (4500, 5000):
            name = f"filtered{step}"
            path = only(official.parent.rglob(f"{name}/*/manifest.json")).parent
            _, _, data_by_step[step] = add(path, f"farhan_final_{name}", "Farhan filtered / continuation",
                                           "D2L · filtered" if step == 4500 else "D2L · filtered + lower LR",
                                           steps=step, notes="Separate eager official series; same frozen records as Setup 4.",
                                           extras={"checkpoint_sha256": comparison["models"][name]["sha256"]})
        changes = [(a["correct"], b["correct"]) for a, b in zip(data_by_step[4500], data_by_step[5000])]
        require((sum(a for a, _ in changes), sum(b for _, b in changes),
                 changes.count((False, True)), changes.count((True, False))) ==
                tuple(comparison[k] for k in ("old_correct", "new_correct", "newly_correct", "newly_wrong")),
                "Farhan final official comparison disagrees with raw predictions")
        prior_comp = read_json(only(root.rglob("job-62595777/comparison.json")))
        require((prior["single_call"], prior["random_control"]) ==
                (prior_comp["single_call_correct"], prior_comp["random_control_correct"]), "prior official mismatches")
        if {"single_call", "random_control"} <= prior_predictions.keys():
            changes = [(a["correct"], b["correct"]) for a, b in zip(prior_predictions["random_control"],
                                                                  prior_predictions["single_call"])]
            require((changes.count((False, True)), changes.count((True, False))) ==
                    (prior_comp["newly_correct"], prior_comp["newly_wrong"]), "prior official switch counts disagree")
        report["farhan_prior_raw_verified"] = sorted(prior_predictions)
        report["farhan_final_official"] = comparison
        report["farhan_prior_official"] = prior_comp
        panels = read_csv(root / "validation.csv")
        per_panel = {}
        validation_dir = root / "sources"
        for entry in panels:
            report_file = validation_dir / entry["source"].lstrip("/")
            v = read_json(report_file)
            if "results" in v:
                scored = v["results"]["correct_adapter"]
                v = {**v, **scored, "examples": scored["n"], "decoder": v["selection_mode"]}
            pred = v["predictions"]
            require(all(r["correct"] is (r["predicted_tool"] == r["correct_tool"]) for r in pred),
                    f"{report_file}: raw validation correctness mismatch")
            check_score(v, pred, report_file)
            name = entry["panel"]
            keys = [(r.get("uid", r.get("source_uid")), r.get("source"), r["query"], r["correct_tool"]) for r in pred]
            prior_keys = per_panel.setdefault(name, keys)
            require(keys == prior_keys and
                    (v["snapshot_sha256"], v["correct"], v["examples"], v["accuracy"]) ==
                    (entry["snapshot_sha256"], int(entry["correct"]), int(entry["examples"]), float(entry["accuracy"])),
                    f"{report_file}: validation snapshot, rows or CSV totals differ")
            rows.append(dict(run=f'farhan_{name}_{entry["arm"]}_{entry["total_updates"]}',
                             trajectory="Farhan filtered / control / continuation", method=f'D2L · {entry["arm"]}',
                             split=name, total_updates=int(entry["total_updates"]), examples=len(pred),
                             correct=v["correct"], accuracy_percent=100*v["accuracy"],
                             selection=v.get("decoder"), source=str(report_file.relative_to(REPO)),
                             notes="Same ordered validation snapshot within panel; accuracy not on the official split."))
        write_csv(RESULTS / "farhan_validation.csv", panels)
        config = read_json(root / "protocol.json")
        require(config["matched_arm_configs"] and not config["different_logged_lr_at_steps"] and
                config["validation_snapshot_sha256"] == panels[0]["snapshot_sha256"],
                "Farhan config audit does not support matched arms")
        report["farhan_training_protocol"] = config
        timing = read_csv(root / "training_time_evidence.csv")
        log_path = only(root.rglob("singlecall-accuracy-62595777.out"))
        logged = {(arm, int(step)): float(rate)*int(step) for arm, step, rate in re.findall(
            r"ACCURACY_PROGRESS arm=(single_call|random_control) step=(\d+)/\d+ sec_per_step=([\d.]+)",
            log_path.read_text(errors="replace"))}
        for r in timing:
            step = int(r["arm_step"])
            estimate = logged.get((r["arm"], step))
            if r["source"].endswith("training_status.json"):
                training = read_json(validation_dir / r["source"].lstrip("/"))
                require(training["step"] == step, "training callback step mismatch")
                estimate = step * training["seconds_per_step"]
            require(estimate is not None and math.isclose(estimate, float(r["training_loop_seconds"])),
                    f"Farhan training time disagrees with archived log for {r['arm']} at {step}")
        for name in ("training_time_evidence.csv", "training_history.csv", "checkpoint_inventory.csv"):
            (RESULTS / f"farhan_{name}").write_bytes((root / name).read_bytes())

    write_csv(RESULTS / "master_comparison.csv", rows, MASTER_FIELDS)
    write_csv(RESULTS / "supplementary_conditions.csv", supplementary,
              ("run", "file", "examples", "correct", "accuracy_percent"))
    write_json(RESULTS / "integration_audit.json", report)
    print(f"Wrote master table with {len(rows)} observed scores.")


if __name__ == "__main__":
    main()
