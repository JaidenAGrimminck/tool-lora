"""Build the five-method table and five print figures from the validated archive results."""

from pathlib import Path
from shutil import copy2

from common import REPO, ROOT, flat, read_csv, read_json, read_run, require, unpack, write_csv, write_json
from integrate import ARCHIVES, INPUTS, RESULTS, only, sweep_reference
from plot_style import GRAY, INK, RUST, TEAL, axes, plt, save

FIGURES = ROOT / "final_figures"
BUDGETS = {"query_only": "Query only", "names_only": "Names only", "names_desc_32": "Names + 32"}


def accuracy(value):
    return f"{float(value):.4f}".rstrip("0").rstrip(".") + "%"


def make_systems(master, compressed, adapted):
    by_run = {r["run"]: r for r in master}
    require(compressed["matched_gpu"] and compressed["compressed_run"] == adapted[-1]["plain_run"],
            "comparison must use the validated, GPU-matched plain runs")
    clef = by_run["clef_flash"]
    warm = by_run["bge_warm [62716519]"]
    plain_compact = by_run[compressed["compressed_run"]]
    plain_full = by_run[compressed["full_catalog_run"]]
    d2l = by_run[adapted[-1]["d2l_run"]]
    scopes = (
        (clef, "CLEF-Flash", "Preprocess + decision", "median_latency_ms"),
        (warm, "BGE-small (warm)", "Warm CPU retrieval, end to end", "median_latency_ms"),
        (plain_compact, "Gemma (names + 32)", "Generation only", "median_latency_ms"),
        (plain_full, "Gemma (full catalog)", "Generation only", "median_latency_ms"),
        (d2l, "Improved D2L (names + 32)", "Internalization + generation", "median_internalization_plus_generation_ms"),
    )
    table, model_evidence = [], {}
    for row, name, scope, latency_field in scopes:
        m = read_json(REPO / row["source"] / "manifest.json")
        require(int(row["examples"]) == 1600 and row[latency_field], f"{name}: missing validated result")
        table.append(dict(method=name, examples=int(row["examples"]), correct=int(row["correct"]),
                          accuracy_percent=float(row["accuracy_percent"]),
                          median_input_tokens=float(row["median_prompt_tokens"]) if row["median_prompt_tokens"] else None,
                          median_measured_latency_ms=float(row[latency_field]), latency_scope=scope,
                          peak_gpu_allocated_gib=float(row["peak_gpu_gib"]) if row["peak_gpu_gib"] else None,
                          peak_cpu_rss_gib=float(row["peak_cpu_rss_gib"]) if row["peak_cpu_rss_gib"] else None,
                          job_id=row["job_id"], array_task_id=row["array_task_id"], run=row["run"]))
        model_evidence[name] = dict(
            model_id=m.get("model_id") or m.get("embedding_model") or m.get("base_model"),
            base_model=m.get("base_model"), model_revision=m.get("revision") or m.get("embedding_revision"),
            adapter_checkpoint_sha256=row["checkpoint_sha256"] if m.get("model_mode") == "d2l" else None,
            manifest_checkpoint_sha256=row["checkpoint_sha256"] or None, checkpoint=m.get("checkpoint"),
            job_id=row["job_id"], array_task_id=row["array_task_id"], hardware=row["hardware"],
            attention=row["attention"] or None, selection=row["selection"], prompt_version=row["prompt_version"],
            gpu_measurement_field=row["peak_gpu_metric"] or None,
            manifest=str(Path(row["source"]) / "manifest.json"),
            git_commit=m["git_commit"], git_dirty=m["git_dirty"])
    require(all(row["peak_gpu_allocated_gib"] is not None and row["peak_cpu_rss_gib"] is None
                for row in table if row["method"] != "BGE-small (warm)") and
            table[1]["peak_gpu_allocated_gib"] is None and table[1]["peak_cpu_rss_gib"] is not None,
            "expected distinct CPU RSS and GPU allocation")
    require(model_evidence["Gemma (names + 32)"]["adapter_checkpoint_sha256"] is None and
            model_evidence["Improved D2L (names + 32)"]["adapter_checkpoint_sha256"],
            "wrong adapter provenance")
    write_csv(RESULTS / "poster_systems.csv", table)

    def value(x, decimals):
        return "—" if x is None else f"{x:,.{decimals}f}"

    lines = [
        "# Methods on the frozen tool selection benchmark",
        "",
        "| Method | Accuracy | Median input tokens | Median latency (ms; timed stages) | Peak GPU allocated (GiB) | Peak CPU RSS (GiB) |",
        "|---|---:|---:|---|---:|---:|",
    ]
    for row in table:
        tokens = row["median_input_tokens"]
        lines.append(
            f'| {row["method"]} | {accuracy(row["accuracy_percent"])} | '
            f'{value(tokens, 0 if tokens is None or tokens.is_integer() else 1)} | '
            f'{value(row["median_measured_latency_ms"], 1)}; {row["latency_scope"]} | '
            f'{value(row["peak_gpu_allocated_gib"], 2)} | {value(row["peak_cpu_rss_gib"], 2)} |'
        )
    lines.extend((
        "",
        "Exact-match accuracy on the same 1,600 records. The full-catalog Gemma row is the matched eager control; "
        "CLEF uses its own tokenizer. Improved D2L is Farhan’s lower-LR 5,000-update checkpoint with the full "
        "catalog internalized and names + 32 in the explicit prompt.",
        "",
        "Gemma generation includes prefill and decoding. D2L latency is the median of the per-record sums of "
        f'internalization and generation (generation alone: {float(d2l["median_latency_ms"]):.1f} ms); '
        "it excludes untimed wrapper overhead. CLEF reports preprocessing plus a decision pass. BGE reports "
        "warm CPU retrieval including cache access; its disk cache is separate from process RSS. "
        "GPU values are allocator peaks, not reserved memory. A dash means not reported or not applicable.",
    ))
    (ROOT / "poster_systems.md").write_text("\n".join(lines) + "\n")
    return model_evidence


def check_optional_runs(master):
    archive = unpack(REPO / ARCHIVES[1], INPUTS)
    reference = sweep_reference()
    loaded = {}
    for name in ("independent", "reuse"):
        load = only(archive.rglob(f"{name}/*_checkpoint-80000/manifest.json")).parent
        m, s, files = read_run(load, reference)
        rows = flat(files)
        hits = sum(r["adapter_reused"] for r in rows)
        require(m["args"]["reuse_adapter"] is (name == "reuse") and s["adapter_hits"] == hits and
                s["adapter_builds"] == len(rows)-hits, f"adapter reuse accounting mismatch in {name}")
        loaded[name] = m, s, rows
    a, b = loaded["independent"], loaded["reuse"]
    require(all(a[0].get(k) == b[0].get(k) for k in ("base_model", "data_sha256", "checkpoint_sha256", "prompt_version")) and
            all(a[0]["args"][k] == b[0]["args"][k] for k in ("seed", "no_flash_attn")),
            "adapter-reuse and independent manifests differ")
    bm25 = []
    for p in sorted(archive.rglob("*_bm25_direct_k1_limit2/summary.json")):
        s = read_json(p)
        bm25.append(dict(examples=s["overall"]["examples"], experiment=s["experiment_id"]))
    return dict(
        adapter_reuse=dict(status="completed", independent_job=a[0]["slurm_job_id"], reuse_job=b[0]["slurm_job_id"],
                           checkpoint_sha256=b[0]["checkpoint_sha256"], examples=len(reference),
                           independently_correct=sum(r["correct"] for r in a[2]), reuse_correct=sum(r["correct"] for r in b[2]),
                           identical_predictions=sum(x["predicted_tool"] == y["predicted_tool"] for x, y in zip(a[2], b[2])),
                           hits=b[1]["adapter_hits"], builds=b[1]["adapter_builds"],
                           note="Released D2L, query only. No reuse hits: no warm-adapter timing effect established."),
        bm25=dict(status="smoke only in supplied archives", smoke_runs=bm25),
        context_16=dict(status="no validated complete run in supplied results",
                        complete_runs=[r["run"] for r in master if r["context_mode"] == "names_desc_16"]))


def format_conditions(rows):
    grouped = {}
    for r in rows:
        if r["comparison"] == "compressed_minus_full_plain":
            key = "Plain: full catalog → names + 32"
        else:
            title = {"Farhan filtered continuation": "Farhan lower LR", "Farhan filtered": "Farhan filtered",
                     "Jimmy original checkpoint lineage": "Jimmy original"}[r["trajectory"]]
            key = f'{title} {int(r["total_updates"]):,} · {BUDGETS[r["context_mode"]]}'
        delta = f'{float(r["difference_pp"]):+0.3f}'.rstrip("0").rstrip(".")
        grouped.setdefault(key, {})[r["condition"]] = (
            f'{accuracy(r["control_accuracy_percent"])} → {accuracy(r["candidate_accuracy_percent"])}; '
            f'{delta} pp [{float(r["ci95_low_pp"]):+.2f}, {float(r["ci95_high_pp"]):+.2f}]'
        )
    lines = ["# Paired comparisons by catalog condition", "",
             "The accuracy columns show control → candidate, then their difference and pointwise 95% paired interval. "
             "For adapter rows, plain Gemma is the control and D2L is the candidate at the same explicit budget.", "",
             "| Matched contrast | Random anonymous | Hard named |", "|---|---|---|"]
    lines.extend(f'| {label} | {pair["random_anonymous"]} | {pair["hard_named"]} |' for label, pair in grouped.items())
    lines.extend(("", "Each condition contains 800 records from 196 exact-query clusters. The 10,000 bootstrap "
                  "draws (seed 5470) preserve the paired predictions and all catalogs for each drawn query. "
                  "The intervals describe query sampling and are not adjusted for multiple comparisons."))
    (ROOT / "poster_conditions.md").write_text("\n".join(lines) + "\n")


def final_figures(adapted, strata, full_gemma):
    FIGURES.mkdir(exist_ok=True)
    copies = (
        ("figures/02_accuracy_vs_gpu_hours", "01_accuracy_vs_training_cost"),
        ("figures/03_accuracy_difference_vs_final", "02_checkpoint_uncertainty"),
        ("figures/overnight/bge_cold_warm_latency", "05_bge_cache_latency"),
    )
    for source, target in copies:
        for suffix in (".png", ".svg"):
            copy2(ROOT / (source + suffix), FIGURES / (target + suffix))

    index = {(r["candidate_run"], r["condition"]): r for r in strata if r["comparison"] == "d2l_minus_plain"}
    styles = (("Overall", None, INK, "o"), ("Random anonymous", "random_anonymous", TEAL, "D"),
              ("Hard named", "hard_named", RUST, "^"))
    fig, ax = plt.subplots(figsize=(8.4, 4.3), layout="constrained")
    for y, r in enumerate(adapted):
        for (label, key, color, marker), offset in zip(styles, (-.22, 0, .22)):
            point = r if key is None else index[(r["d2l_run"], key)]
            delta = float(point["adapter_benefit_pp" if key is None else "difference_pp"])
            lo, hi = float(point["ci95_low_pp"]), float(point["ci95_high_pp"])
            ax.hlines(y+offset, lo, hi, color=color, lw=1.6)
            ax.scatter([lo, hi], [y+offset, y+offset], marker="|", color=color, s=44)
            ax.scatter(delta, y+offset, marker=marker, color=color, s=40, label=label if y == 0 else None)
    ax.axvline(0, lw=1, ls="--", color=GRAY)
    ax.set(yticks=list(range(len(adapted))),
           yticklabels=[f'{BUDGETS[r["context_mode"]]}\n{int(float(r["median_prompt_tokens"]))} prompt tokens' for r in adapted],
           ylim=(len(adapted)-.47, -.48), xlabel="D2L minus matched plain Gemma (percentage points)",
           title="Adapter effect differs by catalog condition")
    ax.grid(axis="x", lw=.7)
    ax.legend(loc="upper left", ncol=1)
    save(fig, FIGURES, "03_adapter_effect_by_condition")

    fig, ax = plt.subplots(figsize=(8, 4.1), layout="constrained")
    tokens = [float(r["median_prompt_tokens"]) for r in adapted]
    full_tokens = float(full_gemma["full_catalog_median_prompt_tokens"])
    ax.plot(tokens + [full_tokens], [float(r["plain_accuracy_percent"]) for r in adapted] +
            [float(full_gemma["full_catalog_accuracy_percent"])], color=TEAL, marker="o", lw=1.8, label="Plain Gemma")
    ax.plot(tokens, [float(r["d2l_accuracy_percent"]) for r in adapted], color=RUST, marker="^", ls="--", lw=1.8,
            label="Improved D2L")
    for x, acc in ((tokens[-1], full_gemma["compressed_accuracy_percent"]),
                   (full_tokens, full_gemma["full_catalog_accuracy_percent"])):
        decimals = 3 if x == full_tokens else 2
        ax.annotate(f"{float(acc):.{decimals}f}%", (x, float(acc)),
                    xytext=(0, 8), textcoords="offset points", ha="center", color=TEAL, fontsize=10)
    ax.set_xscale("log")
    ax.set_xticks(tokens + [full_tokens], [f'{BUDGETS[r["context_mode"]]}\n{t:,.0f}' for r, t in zip(adapted, tokens)] +
                  [f"Full catalog\n{full_tokens:,.0f}"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    axes(ax, "Median model-visible prompt length (tokens, log scale)", "Exact-match accuracy", percent=True)
    ax.set(xlim=(42, 2350), ylim=(25, 100))
    ax.legend(loc="center right")
    save(fig, FIGURES, "04_accuracy_vs_prompt_budget")


def main():
    master = read_csv(RESULTS / "master_with_overnight.csv")
    compressed = only(read_csv(RESULTS / "plain_context_comparisons.csv"))
    matches = read_csv(RESULTS / "partial_context_matches.csv")
    adapted = [only(r for r in matches if r["trajectory"] == "Farhan filtered continuation" and
                    r["total_updates"] == "5000" and r["context_mode"] == mode) for mode in BUDGETS]
    provenance = make_systems(master, compressed, adapted)
    write_json(RESULTS / "poster_provenance.json", dict(models=provenance, optional=check_optional_runs(master)))
    strata = read_csv(RESULTS / "partial_context_by_condition.csv")
    format_conditions(strata)
    final_figures(adapted, strata, compressed)
    print("Prepared five poster figures, the five-method systems table and a provenance sheet.")


if __name__ == "__main__":
    main()
