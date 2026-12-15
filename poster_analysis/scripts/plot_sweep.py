"""Render the six poster figures from the validated statistics."""

import numpy as np

from common import ROOT, SIZES, read_csv, read_json
from plot_style import GRAY, INK, RUST, TEAL, VIOLET, axes, plt, save, update_ticks


def main():
    results = ROOT / "results"
    output = ROOT / "figures"
    stats = read_json(results / "sweep_statistics.json")
    efficiency = stats["efficiency"]
    conditions = read_csv(results / "checkpoint_conditions.csv")
    steps = [r["step"] for r in efficiency]
    e = {r["step"]: r for r in efficiency}
    q, f = e[4000], e[5000]
    families = [("Random anonymous", "random_anonymous_accuracy_percent", TEAL, "s", "--"),
                ("Hard named", "hard_named_accuracy_percent", RUST, "^", "-."),
                ("Overall", "accuracy_percent", INK, "o", "-")]

    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    for label, key, color, marker, line in families:
        ax.plot(steps, [r[key] for r in efficiency], label=label, color=color, marker=marker,
                linestyle=line, lw=2.1, ms=4.5)
        ax.scatter([4000, 5000], [q[key], f[key]], marker=marker, s=60, edgecolor=color,
                   facecolors="white", linewidth=1.8, zorder=4)
    for step in (4000, 5000):
        ax.axvline(step, color="#CBD7DB", lw=1, zorder=0)
    axes(ax, "Additional optimizer updates", "Exact-match accuracy", percent=True)
    update_ticks(ax, steps)
    ax.set(ylim=(8, 56), xlim=(-160, 5230))
    ax.legend(loc="lower right", ncol=3)
    save(fig, output, "01_accuracy_vs_updates")

    fig, ax = plt.subplots(figsize=(7.8, 4.2), layout="constrained")
    frontier = [r for r in efficiency if r["pareto_frontier"]]
    dominated = [r for r in efficiency if not r["pareto_frontier"]]
    hours = "estimated_training_gpu_hours"
    acc = "accuracy_percent"
    ax.plot([r[hours] for r in frontier], [r[acc] for r in frontier],
            label="Observed Pareto frontier", lw=2, color=TEAL, marker="o")
    ax.scatter([r[hours] for r in dominated], [r[acc] for r in dominated],
               color=GRAY, marker="x", s=55, label="Dominated checkpoint")
    for step, dx, dy in ((4000, -105, 11), (5000, 5, 9)):
        row = e[step]
        ax.scatter(row[hours], row[acc], color=RUST, s=57, zorder=4)
        ax.annotate(f"{step:,} updates", (row[hours], row[acc]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=10, fontweight="bold")
    y = 30
    ax.annotate("", (q[hours], y), (f[hours], y),
                arrowprops={"arrowstyle": "<->", "color": RUST, "lw": 1.4})
    ax.text((q[hours] + f[hours]) / 2, y - .35,
            f'{q["training_time_saved_gpu_hours"]:.2f} h saved ({q["training_time_saved_percent"]:.1f}%)',
            color=RUST, ha="center", va="top", fontsize=9)
    axes(ax, "Estimated cumulative training GPU-hours", "Overall exact-match accuracy", percent=True)
    ax.set(xlim=(-.35, 10.4), ylim=(27.8, 41.4))
    ax.legend(loc="upper left")
    save(fig, output, "02_accuracy_vs_gpu_hours")

    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    effects = [r for r in stats["pointwise_and_simultaneous_effects"]
               if r["scope"] == "overall" and r["reference_step"] == 5000]
    for r in effects:
        diff = r["difference_pp"]
        color = RUST if r["checkpoint_step"] == 4000 else TEAL
        ax.errorbar(r["checkpoint_step"], diff,
                    yerr=[[diff - r["ci95_low_pp"]], [r["ci95_high_pp"] - diff]],
                    fmt="o", color=color, capsize=3.5, lw=1.7, ms=6)
    ax.axhline(0, color=INK, lw=1, ls="--", label="5,000-step reference")
    axes(ax, "Additional optimizer updates", "Accuracy difference (percentage points)")
    ax.text(.02, .93, "95% paired query-cluster intervals",
            transform=ax.transAxes, fontsize=10, va="top")
    ax.legend(loc="lower right")
    update_ticks(ax, steps[:-1])
    ax.set(xlim=(-220, 4720), ylim=(-15.5, 4.2))
    save(fig, output, "03_accuracy_difference_vs_final")

    fig, ax = plt.subplots(figsize=(7.7, 4.2), layout="constrained")
    logged = efficiency[1:]
    x = [r["logged_training_loss"] for r in logged]
    y = [r[acc] for r in logged]
    sc = ax.scatter(x, y, c=steps[1:], cmap="viridis", s=70, edgecolors=INK, linewidths=.35)
    colorbar = fig.colorbar(sc, ax=ax, shrink=.78, pad=.03)
    colorbar.set_label("Updates")
    for step, dx, dy in ((3000, 9, 0), (5000, 9, 0)):
        row = e[step]
        ax.annotate(f"{step:,}", (row["logged_training_loss"], row[acc]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=10, va="center")
    association = stats["loss_association"]
    ax.text(.98, .96, f'Pearson r = {association["pearson_r"]:.2f}\n'
            f'Spearman ρ = {association["spearman_rho"]:.2f}',
            transform=ax.transAxes, ha="right", va="top", fontsize=10)
    axes(ax, "Logged training loss at checkpoint", "Overall exact-match accuracy", percent=True)
    ax.set(xlim=(.397, .58), ylim=(27.5, 42))
    save(fig, output, "04_loss_vs_accuracy")

    fig, panels = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True, layout="constrained")
    values = {(int(r["step"]), r["family"], int(r["catalog_size"])): float(r["accuracy_percent"])
              for r in conditions}
    series = [(0, "Pretrained", GRAY, "o", ":"), (2000, "2,000", VIOLET, "^", "--"),
              (4000, "4,000", TEAL, "s", "-."), (5000, "5,000", RUST, "D", "-")]
    for j, (ax, family) in enumerate(zip(panels, ("random_anonymous", "hard_named"))):
        for step, label, color, marker, line in series:
            ax.plot(SIZES, [values[step, family, size] for size in SIZES],
                    label=label, color=color, marker=marker, ls=line, lw=1.8, ms=5)
        axes(ax, "Tools per catalog", "Exact-match accuracy" if j == 0 else None, percent=True)
        ax.set_title(family.replace("_", " ").capitalize(), loc="left", fontweight="bold")
        ax.set(xticks=SIZES, ylim=(4, 78))
    handles, labels = panels[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, title="Additional updates", loc="outside lower center",
               title_fontsize=9)
    save(fig, output, "05_accuracy_by_catalog_size")

    fig, ax = plt.subplots(figsize=(8.6, 4.0), layout="constrained")
    positions = np.arange(len(steps))
    fractions = [r["full_training_time_percent"] for r in efficiency]
    retained = [r["final_improvement_retained_percent"] for r in efficiency]
    ax.bar(positions - .19, fractions, .36, color="#A5B4BA", label="Full training time used")
    ax.bar(positions + .19, retained, .36, color=[RUST if s == 4000 else TEAL for s in steps],
           label="Final accuracy gain retained")
    i = steps.index(4000)
    ax.annotate(f"{fractions[i]:.1f}% / {retained[i]:.1f}%", (i, max(fractions[i], retained[i])),
                xytext=(-5, 8), textcoords="offset points", ha="right", color=RUST,
                fontsize=9, fontweight="bold")
    axes(ax, "Additional optimizer updates", "Share of 5,000-step reference", percent=True)
    ax.axhline(0, lw=.8, color=INK)
    ax.set(xticks=positions, xticklabels=[f"{s:,}" for s in steps], ylim=(-21, 115))
    ax.legend(loc="upper left")
    save(fig, output, "06_training_budget_efficiency")


if __name__ == "__main__":
    main()
