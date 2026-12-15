"""Offline self-check using the verified sweep and a temporary archive fixture."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ingest_overnight as overnight
import plot_incoming as plots
from analyze_sweep import resample_panel
from common import ROOT, read_csv, read_json, unpack, write_json
from integrate import ARCHIVES, INPUTS, RESULTS, cold_bge


def main():
    stats = read_json(RESULTS / "sweep_statistics.json")
    assert stats["checkpoints"] == 11 and stats["prediction_rows"] == 17_600
    assert stats["bootstrap"]["records_per_cluster_histogram"] == {"8": 192, "16": 4}
    by_step = {r["step"]: r for r in stats["efficiency"]}
    assert [s for s, r in by_step.items() if not r["pareto_frontier"]] == [500, 2500, 3000, 4500]
    r = stats["transitions_4000_to_5000"][0]
    assert [r[k] for k in ("newly_correct", "newly_incorrect", "correct_in_both", "incorrect_in_both")] == [157, 141, 478, 824]
    pairs = read_csv(RESULTS / "paired_bootstrap.csv")
    assert len(pairs) == 300
    test = np.array([[1, 0], [1, 0], [0, 1]])
    draws = resample_panel(np.array([[1, 1], [2, 0], [0, 2]]), np.array([0, 0, 1]), test, 2)
    assert np.allclose(draws, [[200/3, 100/3], [100, 0], [0, 100]])  # Unequal cluster sizes must be row-weighted.
    per_scope = next(r for r in pairs if (r["scope"], r["checkpoint_step"], r["reference_step"]) ==
                     ("overall", "4000", "5000"))
    assert per_scope["difference_pp"] == "-1.0" and math.isclose(float(per_scope["ci95_low_pp"]), -3.805970149, abs_tol=.01)
    outputs = sorted((ROOT / "figures").glob("0*_*.png"))
    assert len(outputs) == 6 and all(p.with_suffix(".svg").is_file() for p in outputs)

    bootstrap_sweep = next(INPUTS.glob(f'*-{stats["sha256"][:12]}/**/*_step0/manifest.json')).parent
    manifest = read_json(bootstrap_sweep / "manifest.json")
    manifest.update(experiment_id="workflow_fixture", prompt_version="workflow_fixture", context_mode="names_only",
                    description_token_budget=None, seed=5470, chat_template={"source": "fixture"},
                    attn_implementation="eager", slurm_job_id=None)
    for k in ("args", "example_prompt"):
        assert k in manifest
    with tempfile.TemporaryDirectory(prefix="tool-lora-workflow-") as name:
        temp = Path(name)
        input_dir, result_dir = temp / "inputs", temp / "results"
        result_dir.mkdir()
        for file in ("master_comparison.csv", "integration_audit.json", "checkpoint_efficiency.csv"):
            (result_dir / file).write_bytes((RESULTS / file).read_bytes())
        root = temp / "raw"
        for model in ("plain", "d2l"):
            folder = root / model
            folder.mkdir(parents=True)
            adapted = model == "d2l"
            write_json(folder / "manifest.json", {**manifest, "model_mode": model, "started_at_utc": model,
                       "hypernetwork_loaded": adapted, "hypernetwork_resident": adapted, "adapter_generated": adapted,
                       "example_internalized_catalog": "test only" if adapted else None})
            (folder / "summary.json").write_bytes((bootstrap_sweep / "summary.json").read_bytes())
            for p in bootstrap_sweep.glob("predictions_*.jsonl"):
                records = [json.loads(line) for line in p.read_text().splitlines()]
                for row in records:
                    row.update(model_mode=model, context_mode="names_only", explicit_catalog_tokens=12,
                               internalized=adapted, hypernetwork_resident=adapted, description_token_budget=None)
                    if not adapted:
                        row["internalize_seconds"] = 0
                (folder / p.name).write_text("".join(json.dumps(r) + "\n" for r in records))
        cold_source = ROOT.parent / ARCHIVES[2]
        has_bge = cold_source.is_file()
        if has_bge:
            (temp / ARCHIVES[2]).symlink_to(cold_source)
            cold = cold_bge(unpack(cold_source, INPUTS))
            folder = root / "warm"
            folder.mkdir()
            m = read_json(cold / "manifest.json")
            write_json(folder / "manifest.json", {**m, "experiment_id": "warm_fixture", "slurm_job_id": None})
            s = read_json(cold / "summary.json")
            s["overall"]["index_catalogs"] = 0
            write_json(folder / "summary.json", s)
            for p in cold.glob("predictions_*.jsonl"):
                records = [json.loads(line) for line in p.read_text().splitlines()]
                for row in records:
                    row.update(catalog_cache_status="disk", catalog_cache_hit=True, index_seconds=None)
                (folder / p.name).write_text("".join(json.dumps(r) + "\n" for r in records))
        env = {**os.environ, "PSCRATCH": name, "USER": "fixture"}
        subprocess.run([sys.executable, str(ROOT / "scripts/archive_overnight.py"), str(root)],
                       env=env, check=True, capture_output=True)
        bundle = next(temp.glob("tool-lora-overnight-*.tar.gz"))
        contents = unpack(bundle, input_dir)
        assert len(read_json(contents / "inventory.json")["included"]) == 2 + has_bge
        with patch.multiple(overnight, REPO=temp, INPUTS=input_dir, RESULTS=result_dir), patch.multiple(
            plots, FIGURES=temp / "comparison", INCOMING=temp / "figures"
        ), patch.object(sys, "argv", ["ingest_overnight.py", str(bundle)]):
            overnight.main()
        matched = read_csv(result_dir / "partial_context_matches.csv")
        assert len(matched) == 1 and all(float(matched[0][k]) == 0 for k in
                                         ("adapter_benefit_pp", "ci95_low_pp", "ci95_high_pp"))
        strata = read_csv(result_dir / "partial_context_by_condition.csv")
        assert {r["condition"] for r in strata} == {"random_anonymous", "hard_named"}
        assert all(r["examples"] == "800" and r["clusters"] == "196" and
                   r["candidate_correct"] == r["control_correct"] and float(r["difference_pp"]) == 0 for r in strata)
        audit = read_json(result_dir / "overnight_audit.json")
        assert not audit["validation_errors"]
        assert (temp / "figures/matched_adapter_benefit.svg").is_file()
        if has_bge:
            assert "cold" in audit["bge_pairs"][0] and (temp / "figures/bge_cold_warm_latency.svg").is_file()
    print("Sweep and temporary archive → matched-control and cache comparison workflow checks passed.")


if __name__ == "__main__":
    main()
