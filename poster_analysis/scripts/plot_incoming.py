"""Draw updates using measured runs only. Separate timing scopes and resource types."""

from itertools import cycle

import matplotlib.lines as mlines

from common import ROOT
from plot_style import GRAY, INK, RUST, TEAL, VIOLET, axes, plt, save, update_ticks

COLORS = (TEAL, RUST, VIOLET, INK)
FIGURES = ROOT / "figures" / "comparison"
INCOMING = ROOT / "figures" / "overnight"
CONTEXT = {"names_only": "Names", "names_desc_32": "Names + 32", "names_desc_16": "Names + 16",
           "query_only": "Query", "full_catalog": "Full catalog", "names_desc_full": "Names + descriptions"}
def available(r, *keys):
    return all(r.get(key) not in ("", None) for key in keys)


def numeric(row, k):
    return float(row[k])


def series_label(r):
    step = f' · {int(r["total_updates"]):,}' if available(r, "total_updates") else ""
    return r["trajectory"].replace(" checkpoint lineage", "").replace("Farhan filtered continuation", "Farhan lower LR") + step


def overview(master):
    core = {"setup4 step 5000": "Jimmy D2L · 5,000 · FA2",
            "farhan_final_filtered5000": "Farhan D2L · lower LR · eager",
            "gemma_full_setup1": "Gemma · full context · eager",
            "clef_flash": "CLEF-Flash", "bge_cold": "BGE-small · cold"}
    rows = [(core.get(r["run"], r["method"]), r) for r in master
            if r["run"] in core or r["run"].startswith("bge_warm [")]
    additional = [r for r in master if r.get("context_mode") in ("names_only", "names_desc_32") and
                  r["method"] in ("Plain Gemma", "D2L")]
    for r in additional:
        label = f'{r["method"]} · {CONTEXT[r["context_mode"]]} · {r["attention"]}'
        if r["method"] == "D2L":
            label = f'{series_label(r)} · {CONTEXT[r["context_mode"]]}'
        rows.append((label, r))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, max(3.5, 1.25 + .36*len(rows))), layout="constrained")
    y = list(range(len(rows)))
    palette = {"D2L": TEAL, "Plain Gemma": VIOLET, "BGE": RUST}
    ax.barh(y, [numeric(r, "accuracy_percent") for _, r in rows],
            color=[next((c for k, c in palette.items() if r["method"].startswith(k)), INK) for _, r in rows])
    for i, (_, r) in enumerate(rows):
        value = numeric(r, "accuracy_percent")
        ax.text(value + 1, i, f"{value:.2f}%", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=[name for name, _ in rows], xlim=(0, 105),
           xlabel="Official exact-match accuracy (%)", title="Same records, distinct evaluation protocols")
    ax.invert_yaxis()
    save(fig, FIGURES, "method_accuracy")

    # Two timing scopes can share a table, but never the same ranking axis.
    buckets = {}
    for label, r in rows:
        if available(r, "median_latency_ms", "latency_metric", "hardware"):
            key = (r["latency_metric"], r["hardware"])
            buckets.setdefault(key, []).append((label, r))
    if buckets:
        fig, panels = plt.subplots(len(buckets), 1, figsize=(9, 1.7*len(buckets) + .25*len(rows)),
                                   layout="constrained", squeeze=False)
        scope = {"generation total_seconds; excludes internalization": "Generation only",
                 "CLEF preprocess + decision": "CLEF preprocessing + decision",
                 "CPU retrieval end-to-end, includes cache access": "CPU retrieval incl. cache access"}
        for ax, ((metric, hardware), run_group) in zip(panels[:, 0], buckets.items()):
            labels, rr = zip(*run_group)
            times = [numeric(r, "median_latency_ms") for r in rr]
            ax.scatter(times, range(len(rr)), color=TEAL, s=32)
            ax.set(yticks=list(range(len(rr))), yticklabels=labels, xlabel="Median latency (ms)",
                   title=f"{scope.get(metric, metric)} · {hardware}", xlim=(0, max(times)*1.15))
            ax.invert_yaxis()
            ax.grid(axis="x", color="#DCE4E7", lw=.7)
        save(fig, FIGURES, "method_latency_by_scope")

    resources = [("peak_gpu_gib", "Peak GPU allocation (GiB)"), ("peak_cpu_rss_gib", "Peak CPU RSS (GiB)"),
                 ("cache_mib", "Catalog disk cache (MiB)")]
    groups = [(axis, [(name, r) for name, r in rows if available(r, axis[0])]) for axis in resources]
    groups = [(axis, points) for axis, points in groups if points]
    if groups:
        fig, panels = plt.subplots(len(groups), 1, figsize=(9, 1.36*len(groups)+.34*sum(len(p) for _, p in groups)),
                                   layout="constrained", squeeze=False)
        for ax, ((field, label), points) in zip(panels[:, 0], groups):
            labels, rr = zip(*points)
            vals = [numeric(r, field) for r in rr]
            ax.scatter(vals, range(len(rr)), color=VIOLET, s=33)
            ax.set(yticks=list(range(len(rr))), yticklabels=labels, xlabel=label, xlim=(0, max(vals)*1.16))
            ax.invert_yaxis()
            ax.grid(axis="x", color="#DCE4E7", lw=.7)
        save(fig, FIGURES, "method_resources_by_metric")


def make_figures(master, partial, matches, bge_pairs):
    overview(master)
    markers = {"names_only": "o", "names_desc_32": "s", "names_desc_16": "^", "query_only": "D",
               "full_catalog": "p", "names_desc_full": "v", "descriptions_only": "h"}
    if partial:
        protocols = sorted({r["protocol"] for r in partial})
        fig, panels = plt.subplots(len(protocols), 1, figsize=(8.5, 4.4*len(protocols)),
                                   layout="constrained", squeeze=False)
        for ax, protocol in zip(panels[:, 0], protocols):
            subset = [r for r in partial if r["protocol"] == protocol]
            grouped = {}
            for p in subset:
                row = p["row"]
                label = "Plain Gemma" if row["method"] == "Plain Gemma" else series_label(row)
                if label == "Unmapped D2L checkpoint":
                    label += " " + (row["checkpoint_sha256"] or row["run"])[-10:]
                grouped.setdefault(label, []).append(row)
            modes = sorted({r["context_mode"] for group in grouped.values() for r in group})
            handles = []
            for (label, rr), color in zip(grouped.items(), cycle(COLORS)):
                for r in rr:
                    m = markers.get(r["context_mode"], "x")
                    ax.scatter(r["median_prompt_tokens"], r["accuracy_percent"], marker=m, s=49, color=color)
                handles.append(mlines.Line2D([], [], color=color, marker=".", lw=0, label=label))
            handles += [mlines.Line2D([], [], color=GRAY, marker=markers.get(mode, "x"), lw=0,
                                      label=CONTEXT.get(mode, mode)) for mode in modes]
            axes(ax, "Median model-visible prompt tokens", "Exact-match accuracy", percent=True)
            label = f'Gemma 2 2B IT · {subset[0]["manifest"]["attn_implementation"]}'
            ax.set_title(f"{label} · {protocol}" if len(protocols) > 1 else label, loc="left")
            ax.legend(handles=handles, ncol=2, loc="best")
        save(fig, INCOMING, "prompt_tokens")

    if matches:
        fig, ax = plt.subplots(figsize=(8.6, max(3.2, 1.45 + .44*len(matches))), layout="constrained")
        labels = []
        for i, r in enumerate(matches):
            pp = r["adapter_benefit_pp"]
            ends = [r["ci95_low_pp"], r["ci95_high_pp"]]
            ax.hlines(i, *ends, color=TEAL, lw=1.6)
            ax.scatter(ends, [i, i], marker="|", color=TEAL)
            ax.scatter(pp, i, color=TEAL, s=38)
            labels.append(f'{series_label(r)} · {CONTEXT.get(r["context_mode"], r["context_mode"])} '
                          f'({r["median_prompt_tokens"]:,.0f} tokens)')
        axes(ax, "D2L minus matched plain Gemma (pp)")
        ax.axvline(0, color=INK, ls="--", lw=.9)
        ax.set(yticks=list(range(len(matches))), yticklabels=labels)
        ax.invert_yaxis()
        save(fig, INCOMING, "matched_adapter_benefit")

    groups = {}
    for run in partial:
        r = run["row"]
        if available(r, "total_updates") and r["method"] == "D2L":
            key = (run["protocol"], r["trajectory"], r["context_mode"])
            groups.setdefault(key, []).append(r)
    if groups:
        has_hours = any(len({r["estimated_training_gpu_hours"] for r in rr if available(r, "estimated_training_gpu_hours")}) > 1
                        for rr in groups.values())
        colors = dict(zip(dict.fromkeys(name for _, name, _ in groups), cycle(COLORS)))
        fig, panels = plt.subplots(1, 2 if has_hours else 1, figsize=(11 if has_hours else 8, 4.8),
                                   layout="constrained", squeeze=False)
        for j, ax in enumerate(panels[0]):
            key, label = ("total_updates", "Additional optimizer updates") if j == 0 else (
                "estimated_training_gpu_hours", "Estimated cumulative training GPU-hours")
            for (protocol, name, mode), rr in groups.items():
                data = sorted((r for r in rr if available(r, key)), key=lambda r: r[key])
                if data:
                    ax.scatter([r[key] for r in data], [r["accuracy_percent"] for r in data], s=45,
                               marker=markers.get(mode, "x"), color=colors[name],
                               label=f'{name} · {CONTEXT.get(mode, mode)} · {protocol}')
            axes(ax, label, "Exact-match accuracy", percent=True)
            if j == 0:
                update_ticks(ax, sorted({r[key] for rr in groups.values() for r in rr}))
            ax.legend(loc="best", fontsize=8)
        save(fig, INCOMING, "partial_context_training_budget")

    pairs = [p for p in bge_pairs if "cold" in p]
    if pairs:
        fig, panels = plt.subplots(1, len(pairs), figsize=(6.3*len(pairs), 3.8), layout="constrained", squeeze=False)
        for ax, pair in zip(panels[0], pairs):
            for metric, color, marker, legend in (("p50_ms", TEAL, "o", "Median"),
                                                    ("p95_ms", RUST, "^", "95th percentile")):
                values = [pair[k][metric] for k in ("cold", "warm")]
                dx = -.035 if metric == "p50_ms" else .035
                x = [dx, 1 + dx]
                style = "-" if metric == "p50_ms" else "--"
                ax.plot(x, values, color=color, marker=marker, ls=style, lw=1.6, ms=6, label=legend)
                for i, value in enumerate(values):
                    caption = f"{value:,.0f} ms" if value >= 100 else f"{value:.1f} ms"
                    ax.annotate(caption, (x[i], value), xytext=(-8 if i == 0 else 8, 2),
                                textcoords="offset points", ha="right" if i == 0 else "left",
                                va="center", color=color, fontsize=10)
            axes(ax, ylabel="CPU end-to-end latency (ms, log scale)")
            ax.set(yscale="log", xlim=(-.35, 1.35), xticks=[0, 1],
                   xticklabels=[f'Cold · {pair["cold"]["job_id"]}', f'Warm · {pair["warm"]["job_id"]}'],
                   title="BGE-small · identical rankings")
            ax.legend(loc="upper right")
        save(fig, INCOMING, "bge_cold_warm_latency")
