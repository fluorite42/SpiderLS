"""Generate paper-style figures from SpiderLS experiment results.

This script reads SpiderLS metric JSON files under ``results/`` and writes the
final paper-style figures under ``figures/``.  The plotting style follows the
original notebook used for the paper.  Baseline frameworks are kept in the
plots/legends but their data are intentionally left blank (NaN) so that only
SpiderLS values are drawn by this artifact.

Usage examples
--------------
python src/plot_figures.py example
python src/plot_figures.py overall
python src/plot_figures.py scalability
python src/plot_figures.py tport
python src/plot_figures.py all
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator


ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

plt.rcParams["font.family"] = "serif"


OVERALL_BENCHMARKS = [
    ("BV", "bv_16"),
    ("DJ", "dj_16"),
    ("GHZ", "ghz_16"),
    ("Grover", "grover_6"),
    ("QAOA", "qaoa_16"),
    ("QFT", "qft_16"),
    ("QPE", "qpe_16"),
    ("VQE", "vqe_16"),
    ("W-state", "wstate_16"),
]

SCALABILITY_GROUPS = {
    "Bernstein-Vazirani": [20, 40, 60, 80, 100],
    "Deutsch-Jozsa": [20, 40, 60, 80, 100],
    "Random Clifford": [4, 6, 8, 10, 12, 16, 20, 40, 60],
}

TPORT_ALGORITHMIC = [
    ("Grover", "grover_6"),
    ("QAOA", "qaoa_16"),
    ("QFT", "qft_16"),
    ("QPE", "qpe_16"),
    ("VQE", "vqe_16"),
    ("W-state", "wstate_16"),
]

TPORT_RANDOM = [
    ("0.2", "random_clifford_t_2"),
    ("0.4", "random_clifford_t_4"),
    ("0.6", "random_clifford_t_6"),
    ("0.8", "random_clifford_t_8"),
]


def _read_metrics(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _spider_metrics(experiment_dir: Path, benchmark: str) -> dict:
    return _read_metrics(experiment_dir / benchmark / "metrics.json")


def _blank_series(length: int) -> list[float]:
    return [math.nan] * length


def generate_example() -> Path:
    """Copy the example spacetime diagram into figures/example.pdf."""
    source = RESULTS_DIR / "example" / "visualization" / "spacetime.pdf"
    if not source.is_file():
        raise FileNotFoundError(
            "Example spacetime diagram not found. "
            "Run the example compilation first so that "
            f"{source} exists."
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    destination = FIGURES_DIR / "example.pdf"
    shutil.copyfile(source, destination)
    return destination


def generate_overall() -> Path:
    experiment_dir = RESULTS_DIR / "overall"
    labels = [label for label, _ in OVERALL_BENCHMARKS]
    spider = [_spider_metrics(experiment_dir, bench) for _, bench in OVERALL_BENCHMARKS]

    spider_volume = [item["spacetime_volume"] for item in spider]
    spider_time = [item["time_steps"] for item in spider]
    spider_comp = [item["compilation_time_s"] for item in spider]

    blank = _blank_series(len(labels))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Match the paper's two-panel overall figure.
    fig, axes = plt.subplots(2, 1, dpi=250, figsize=(7, 5.2), sharex=False)
    plt.subplots_adjust(hspace=0.7)

    # Top panel: spacetime volume bars + time-step lines
    plt.rcParams["font.size"] = 13
    ax = axes[0]
    index = np.arange(len(labels))
    width = 0.8 / 4
    volume_colors = ["#A7E6FF", "#3ABEF9", "#3572EF", "#050C9C"]

    ax.bar(index - 3 * 0.8 / 8, blank, label="Liblsqecc", width=width,
           color=volume_colors[0], edgecolor="black", linewidth=0.5)
    ax.bar(index - 0.8 / 8, blank, label="DASCOT", width=width,
           color=volume_colors[1], edgecolor="black", linewidth=0.5)
    ax.bar(index + 0.8 / 8, blank, label="TopoLS", width=width,
           color=volume_colors[2], edgecolor="black", linewidth=0.5)
    ax.bar(index + 3 * 0.8 / 8, spider_volume, label="SpiderLS", width=width,
           color=volume_colors[3], edgecolor="black", linewidth=0.5)

    ax.set_xticks(index, labels, rotation=90)
    ax.set_ylim(40, 300000)
    ax.set_ylabel("Space-Time Volume")
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_yticks([100, 1000, 10000, 100000])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.5, 1.14),
        frameon=False,
        ncol=4,
        fontsize=12,
        framealpha=0.99,
        columnspacing=1.0,
        handletextpad=0.5,
        handlelength=1.5,
    )

    ax2 = ax.twinx()
    ax2.plot(index - 3 * 0.8 / 8, blank, color="orange", marker="o",
             markersize=4, linewidth=1, label="_nolegend_")
    ax2.plot(index - 0.8 / 8, blank, color="orange", marker="o",
             markersize=4, linewidth=1, label="_nolegend_")
    ax2.plot(index + 0.8 / 8, blank, color="orange", marker="o",
             markersize=4, linewidth=1, label="_nolegend_")
    ax2.plot(index + 3 * 0.8 / 8, spider_time, color="orange", marker="o",
             markersize=4, linewidth=1, label="Time Steps")
    ax2.set_ylim(1, 5000)
    ax2.set_yscale("log")
    ax2.set_ylabel("Time Steps")
    ax2.legend(
        loc="center",
        bbox_to_anchor=(0.15, 0.9),
        frameon=False,
        fontsize=12,
        framealpha=0.99,
        handletextpad=0.5,
        handlelength=1.5,
    )

    # Bottom panel: compilation time
    ax = axes[1]
    comp_colors = ["#BDFCC9", "#70DED0", "#25AFC1", "#005A73"]
    ax.bar(index - 3 * 0.8 / 8, blank, label="Liblsqecc", width=width,
           color=comp_colors[0], edgecolor="black", linewidth=0.5)
    ax.bar(index - 0.8 / 8, blank, label="DASCOT", width=width,
           color=comp_colors[1], edgecolor="black", linewidth=0.5)
    ax.bar(index + 0.8 / 8, blank, label="TopoLS", width=width,
           color=comp_colors[2], edgecolor="black", linewidth=0.5)
    ax.bar(index + 3 * 0.8 / 8, spider_comp, label="SpiderLS", width=width,
           color=comp_colors[3], edgecolor="black", linewidth=0.5)

    ax.set_xticks(index, labels, rotation=90)
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.5, 1.14),
        frameon=False,
        ncol=4,
        fontsize=12,
        framealpha=0.99,
        columnspacing=1.0,
        handletextpad=0.5,
        handlelength=1.5,
    )
    ax.set_ylabel("Compilation Time (s)")
    ax.set_ylim(0.001, 5000)
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10, 100, 1000])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))

    destination = FIGURES_DIR / "overall.pdf"
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def generate_scalability() -> Path:
    experiment_dir = RESULTS_DIR / "scalability"

    bv_widths = [20, 40, 60, 80, 100]
    dj_widths = [20, 40, 60, 80, 100]
    rc_widths = [4, 6, 8, 10, 12, 16, 20, 40, 60]

    bv = [_spider_metrics(experiment_dir, f"bv_{n}") for n in bv_widths]
    dj = [_spider_metrics(experiment_dir, f"dj_{n}") for n in dj_widths]
    rc = [_spider_metrics(experiment_dir, f"random_clifford_{n}") for n in rc_widths]

    def metric(rows, name):
        return [row[name] for row in rows]

    blank5 = _blank_series(5)
    blank9 = _blank_series(9)
    colors = ["#C8A2C8", "#A16BB5", "#800080", "#050C9C"]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 13
    fig, ax = plt.subplots(3, 3, dpi=250, figsize=(7, 7.5), sharey=False, sharex=False)
    plt.subplots_adjust(wspace=0.4, hspace=0.1)

    # Row 1: spacetime volume
    for row_data, xs, col, ylim, title in [
        (bv, bv_widths, 0, (50, 70000), "Bernstein-Vazirani"),
        (dj, dj_widths, 1, (50, 200000), "Deutsch-Jozsa"),
        (rc, rc_widths, 2, (50, 800000), "Random Clifford"),
    ]:
        blank = blank5 if len(xs) == 5 else blank9
        y = metric(row_data, "spacetime_volume")
        ax[0][col].plot(xs, blank, color=colors[0], marker="o", markersize=4, linewidth=1, label="Liblsqecc")
        ax[0][col].plot(xs, blank, color=colors[1], marker="o", markersize=4, linewidth=1, label="DASCOT")
        ax[0][col].plot(xs, blank, color=colors[2], marker="o", markersize=4, linewidth=1, label="TopoLS")
        ax[0][col].plot(xs, y, color=colors[3], marker="s", markersize=4, linewidth=1, label="SpiderLS")
        ax[0][col].set_ylim(*ylim)
        ax[0][col].set_yscale("log")
        ax[0][col].tick_params(axis="x", which="both", labelbottom=False)
        ax[0][col].set_title(title, loc="center", pad=10, fontsize=13)

    ax[0][0].set_ylabel("Space-Time Volume")
    ax[0][0].set_xticks(np.linspace(20, 100, 5))
    ax[0][1].set_xticks(np.linspace(20, 100, 5))
    ax[0][2].set_xticks([4, 20, 40, 60])

    # Row 2: time steps
    for row_data, xs, col, ylim in [
        (bv, bv_widths, 0, (1, 150)),
        (dj, dj_widths, 1, (1, 300)),
        (rc, rc_widths, 2, (3, 3000)),
    ]:
        blank = blank5 if len(xs) == 5 else blank9
        y = metric(row_data, "time_steps")
        ax[1][col].plot(xs, blank, color=colors[0], marker="o", markersize=4, linewidth=1, label="Liblsqecc")
        ax[1][col].plot(xs, blank, color=colors[1], marker="o", markersize=4, linewidth=1, label="DASCOT")
        ax[1][col].plot(xs, blank, color=colors[2], marker="o", markersize=4, linewidth=1, label="TopoLS")
        ax[1][col].plot(xs, y, color=colors[3], marker="s", markersize=4, linewidth=1, label="SpiderLS")
        ax[1][col].set_ylim(*ylim)
        ax[1][col].set_yscale("log")
        ax[1][col].tick_params(axis="x", which="both", labelbottom=False)

    ax[1][0].set_ylabel("Time Steps")
    ax[1][0].set_xticks(np.linspace(20, 100, 5))
    ax[1][1].set_xticks(np.linspace(20, 100, 5))
    ax[1][2].set_xticks([4, 20, 40, 60])

    # Row 3: compilation time
    for row_data, xs, col, ylim in [
        (bv, bv_widths, 0, (0.002, 600)),
        (dj, dj_widths, 1, (0.003, 2000)),
        (rc, rc_widths, 2, (0.003, 6000)),
    ]:
        blank = blank5 if len(xs) == 5 else blank9
        y = metric(row_data, "compilation_time_s")
        ax[2][col].plot(xs, blank, color=colors[0], marker="o", markersize=4, linewidth=1, label="Liblsqecc")
        ax[2][col].plot(xs, blank, color=colors[1], marker="o", markersize=4, linewidth=1, label="DASCOT")
        ax[2][col].plot(xs, blank, color=colors[2], marker="o", markersize=4, linewidth=1, label="TopoLS")
        ax[2][col].plot(xs, y, color=colors[3], marker="s", markersize=4, linewidth=1, label="SpiderLS")
        ax[2][col].set_ylim(*ylim)
        ax[2][col].set_yscale("log")
        ax[2][col].yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
        ax[2][col].yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=100))

    ax[2][0].set_ylabel("Compilation Time (s)")
    ax[2][1].set_xlabel("Circuit Width")
    ax[2][0].set_xticks(np.linspace(20, 100, 5))
    ax[2][1].set_xticks(np.linspace(20, 100, 5))
    ax[2][2].set_xticks([4, 20, 40, 60])

    ax[0][2].legend(
        loc="center",
        bbox_to_anchor=(-0.9, 1.25),
        frameon=False,
        ncol=4,
        fontsize=12,
        framealpha=0.99,
        columnspacing=1.0,
        handletextpad=0.5,
        handlelength=1.5,
    )

    destination = FIGURES_DIR / "scalability.pdf"
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def generate_tport() -> Path:
    experiment_dir = RESULTS_DIR / "tport"

    alg_spider = [_spider_metrics(experiment_dir, bench) for _, bench in TPORT_ALGORITHMIC]
    rnd_spider = [_spider_metrics(experiment_dir, bench) for _, bench in TPORT_RANDOM]

    alg_labels = [label for label, _ in TPORT_ALGORITHMIC]
    rnd_labels = [label for label, _ in TPORT_RANDOM]
    alg_values = [item["t_port_density"] for item in alg_spider]
    rnd_values = [item["t_port_density"] for item in rnd_spider]

    alg_blank = _blank_series(len(alg_labels))
    rnd_blank = _blank_series(len(rnd_labels))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 14

    fig, ax = plt.subplots(
        1, 2, dpi=250, figsize=(7, 2.5), sharey=True, sharex=False,
        gridspec_kw={"width_ratios": [6, 4]},
    )
    plt.subplots_adjust(wspace=0.05, hspace=0.1)

    colors = ["#E6E6FA", "#C8A2C8", "#A16BB5", "#800080"]

    index = np.arange(len(alg_labels))
    ax[0].bar(index - 0.2, alg_blank, label="TopoLS", width=0.8 / 2,
              color=colors[2], edgecolor="black", linewidth=0.5)
    ax[0].bar(index + 0.2, alg_values, label="SpiderLS", width=0.8 / 2,
              color=colors[3], edgecolor="black", linewidth=0.5)

    index2 = np.arange(len(rnd_labels))
    ax[1].bar(index2 - 0.2, rnd_blank, label="TopoLS", width=0.8 / 2,
              color=colors[2], edgecolor="black", linewidth=0.5)
    ax[1].bar(index2 + 0.2, rnd_values, label="SpiderLS", width=0.8 / 2,
              color=colors[3], edgecolor="black", linewidth=0.5)

    ax[0].set_xticks(index, alg_labels, rotation=90)
    ax[1].set_xticks(index2, rnd_labels)
    ax[0].legend(
        loc="center",
        bbox_to_anchor=(0.25, 0.8),
        frameon=False,
        ncol=1,
        fontsize=12,
        framealpha=0.99,
        columnspacing=1.0,
        handletextpad=0.5,
        handlelength=1.5,
    )
    ax[0].set_ylabel("T-Port Density")
    ax[0].set_ylim(0, 0.12)
    ax[0].set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12])
    ax[1].set_xlabel("T Gate Ratio\nRandom Clifford + T")

    destination = FIGURES_DIR / "tport.pdf"
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SpiderLS paper-style figures")
    parser.add_argument(
        "target",
        choices=["example", "overall", "scalability", "tport", "all"],
        help="Figure group to generate",
    )
    args = parser.parse_args(argv)

    if args.target == "example":
        path = generate_example()
        print(path)
        return 0
    if args.target == "overall":
        path = generate_overall()
        print(path)
        return 0
    if args.target == "scalability":
        path = generate_scalability()
        print(path)
        return 0
    if args.target == "tport":
        path = generate_tport()
        print(path)
        return 0

    for fn in (generate_example, generate_overall, generate_scalability, generate_tport):
        path = fn()
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
