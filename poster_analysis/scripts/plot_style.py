"""Print styling shared by the sweep and incoming experiment figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

INK = "#193747"
TEAL = "#007781"
RUST = "#B44B29"
VIOLET = "#66558B"
GRAY = "#717D86"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
    "axes.labelsize": 11, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#ACB8BE",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": "#DCE4E7", "legend.frameon": False, "legend.fontsize": 9,
    "svg.fonttype": "path", "savefig.facecolor": "white",
})


def axes(ax, xlabel=None, ylabel=None, *, percent=False):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", linewidth=.7)
    ax.tick_params(length=3, color="#ACB8BE")
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))


def update_ticks(ax, ticks):
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:,.0f}"))


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=330)
    plt.close(fig)
