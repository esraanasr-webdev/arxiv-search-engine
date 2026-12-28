"""Stage 9A, step 3: draw the two required figures from the saved results.

Matplotlib is installed in the project environment, so run:

    .venv/bin/python experiments/plot_figures.py
"""

import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "results" / "efficiency_results.csv"
FIGURES = ROOT / "figures"
STANDARD, SKIP = "#2F6DB5", "#C2761A"
INK, MUTED, GRID = "#1F2933", "#5B6673", "#E3E8EE"
GROUPS = ["long + long", "medium + medium", "short + short", "uneven", "fixed"]

plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": "#B8C2CC", "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "savefig.dpi": 200})


def load_results():
    with RESULTS_FILE.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(figure, name):
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Saved figures/{name}")


def plot_times(results):
    """Figure 1: the mean of the query medians, for all queries and each group."""
    groups = [("all queries", results)]
    groups += [(g, [r for r in results if r["group"] == g]) for g in GROUPS]
    figure, axes = plt.subplots(figsize=(9, 4.8))
    width = 0.36
    for offset, column, color, label in ((-0.2, "standard_us", STANDARD, "Standard"),
                                         (0.2, "skip_us", SKIP, "Skip pointers")):
        places = [n + offset for n in range(len(groups))]
        values = [mean(float(r[column]) for r in rows) for _, rows in groups]
        axes.bar(places, values, width, color=color, label=label)
        for place, value in zip(places, values):
            axes.annotate(f"{value:.1f}", (place, value), xytext=(0, 3),
                          textcoords="offset points", ha="center", fontsize=10)
    axes.set_xticks(range(len(groups)),
                    [f"{name.replace(' + ', ' +' + chr(10))}\n({len(rows)})" for name, rows in groups], color=INK)
    axes.tick_params(axis="x", length=0)
    axes.set_ylabel("Average query time (microseconds)")
    axes.set_xlabel("Query group (number of queries)")
    axes.grid(axis="y", color=GRID)
    axes.set_title("Average query processing time: standard intersection vs skip pointers",
                   loc="left", fontweight="bold", fontsize=12.5, pad=12)
    axes.legend(frameon=False, loc="upper right")
    save(figure, "query_time.png")


def plot_comparisons(results):
    """Figure 2: comparisons of both methods against the combined list length."""
    figure, axes = plt.subplots(figsize=(9, 5.4))
    for r in results:
        axes.plot([int(r["total_length"])] * 2,
                  [int(r["standard_comparisons"]), int(r["skip_total"])],
                  color="#B8C2CC", linewidth=1, zorder=1)
    for column, color in (("standard_comparisons", STANDARD), ("skip_total", SKIP)):
        for uneven, marker in ((False, "o"), (True, "^")):
            rows = [r for r in results if is_uneven(r) == uneven]
            axes.scatter([int(r["total_length"]) for r in rows],
                         [int(r[column]) for r in rows], s=52, marker=marker, color=color,
                         edgecolor="white", linewidth=0.8, zorder=2)
    axes.set_xscale("log")
    axes.set_yscale("log")
    for axis, ticks in ((axes.xaxis, (10, 30, 100, 300, 1000)),
                        (axes.yaxis, (10, 30, 100, 300, 1000))):
        axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        axis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%d"))
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes.grid(color=GRID)
    axes.set_xlabel("Combined length of both postings lists, L₁ + L₂ (log scale)")
    axes.set_ylabel("Document-ID comparisons (log scale)")
    axes.set_title("Number of comparisons vs postings-list length (50 queries)",
                   loc="left", fontweight="bold", fontsize=12.5, pad=12)

    def key(color, marker, label):
        return Line2D([], [], linestyle="", marker=marker, color=color, markersize=8,
                      label=label)

    axes.legend(handles=[
        key(STANDARD, "o", "Standard"),
        key(SKIP, "o", "Skip pointers, including failed checks"),
        key(MUTED, "^", "Triangle: one list at least 10 times longer"),
        Line2D([], [], color="#B8C2CC", label="Line: the same query")],
        frameon=False, loc="upper left")
    save(figure, "comparisons_vs_length.png")


def is_uneven(row):
    short, long = sorted((int(row["length_1"]), int(row["length_2"])))
    return long >= 10 * short


if __name__ == "__main__":
    data = load_results()
    plot_times(data)
    plot_comparisons(data)
