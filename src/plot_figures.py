"""Generate paper-style figures from SpiderLS experiment results.

This script reads SpiderLS and baseline metrics under ``results/`` and
writes the paper-style figures under ``figures/``.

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
import shutil
from collections.abc import Sequence
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
COMPARISON_BASELINES = ("Liblsqecc", "DASCOT", "TopoLS")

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


def _baseline_metrics(
    baseline: str, benchmarks: list[str], *, skip: str | None = None
) -> list[dict | None]:
    directory = RESULTS_DIR / "baselines" / baseline
    rows = []
    for name in benchmarks:
        if name == skip:
            rows.append(None)
            continue
        path = directory / name / "metrics.json"
        metrics = _read_metrics(path)
        if "provenance" in metrics:
            raise ValueError(f"Rerun the comparison to replace the old baseline metrics in {path}.")
        rows.append(metrics)
    return rows


def _series(rows: Sequence[dict | None], metric: str) -> list[float]:
    return [np.nan if row is None else row[metric] for row in rows]


def _fit_log_limits(axis, limits: tuple[float, float], *series: list[float]) -> None:
    values = [value for values in series for value in values if value > 0]
    low, high = limits
    axis.set_ylim(
        min(values) * 0.8 if values and min(values) < low else low,
        max(values) * 1.2 if values and max(values) > high else high,
    )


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


def generate_overall(*, spiderls_only: bool = False) -> Path:
    experiment_dir = RESULTS_DIR / "overall"
    labels = [label for label, _ in OVERALL_BENCHMARKS]
    spider = [_spider_metrics(experiment_dir, bench) for _, bench in OVERALL_BENCHMARKS]

    names = [name for _, name in OVERALL_BENCHMARKS]
    baselines = () if spiderls_only else COMPARISON_BASELINES
    compilers = (*baselines, "SpiderLS")
    rows = [*(_baseline_metrics(name, names) for name in baselines), spider]
    volumes = [_series(compiler_rows, "spacetime_volume") for compiler_rows in rows]
    steps = [_series(compiler_rows, "time_steps") for compiler_rows in rows]
    compile_times = [_series(compiler_rows, "compilation_time_s") for compiler_rows in rows]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Match the paper's two-panel overall figure.
    fig, axes = plt.subplots(2, 1, dpi=250, figsize=(7, 5.2), sharex=False)
    plt.subplots_adjust(hspace=0.7)

    # Top panel: spacetime volume bars + time-step lines
    plt.rcParams["font.size"] = 13
    ax = axes[0]
    index = np.arange(len(labels))
    width = 0.8 / len(compilers)
    offsets = (np.arange(len(compilers)) - (len(compilers) - 1) / 2) * width
    volume_colors = ["#A7E6FF", "#3ABEF9", "#3572EF", "#050C9C"][-len(compilers):]
    for name, offset, values, color in zip(compilers, offsets, volumes, volume_colors):
        ax.bar(index + offset, values, label=name, width=width,
               color=color, edgecolor="black", linewidth=0.5)

    ax.set_xticks(index, labels, rotation=90)
    _fit_log_limits(ax, (40, 300000), *volumes)
    ax.set_ylabel("Space-Time Volume")
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_yticks([100, 1000, 10000, 100000])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.5, 1.14),
        frameon=False,
        ncol=len(compilers),
        fontsize=12,
        framealpha=0.99,
        columnspacing=1.0,
        handletextpad=0.5,
        handlelength=1.5,
    )

    ax2 = ax.twinx()
    if spiderls_only:
        time_step_lines = [(index, steps[0])]
    else:
        time_step_lines = zip(index[:, None] + offsets, zip(*steps))
    for group, (positions, values) in enumerate(time_step_lines):
        ax2.plot(positions, values, color="orange", marker="o", markersize=4,
                 linewidth=1, label="Time Steps" if group == 0 else "_nolegend_")
    _fit_log_limits(ax2, (1, 5000), *steps)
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
    comp_colors = ["#BDFCC9", "#70DED0", "#25AFC1", "#005A73"][-len(compilers):]
    for name, offset, values, color in zip(compilers, offsets, compile_times, comp_colors):
        ax.bar(index + offset, values, label=name, width=width,
               color=color, edgecolor="black", linewidth=0.5)

    ax.set_xticks(index, labels, rotation=90)
    ax.legend(
        loc="center",
        bbox_to_anchor=(0.5, 1.14),
        frameon=False,
        ncol=len(compilers),
        fontsize=12,
        framealpha=0.99,
        columnspacing=1.0,
        handletextpad=0.5,
        handlelength=1.5,
    )
    ax.set_ylabel("Compilation Time (s)")
    _fit_log_limits(ax, (0.001, 5000), *compile_times)
    ax.set_yscale("log")
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_yticks([0.001, 0.01, 0.1, 1, 10, 100, 1000])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))

    destination = FIGURES_DIR / "overall.pdf"
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)
    return destination


def generate_scalability(*, spiderls_only: bool = False) -> Path:
    experiment_dir = RESULTS_DIR / "scalability"

    bv_widths = SCALABILITY_GROUPS["Bernstein-Vazirani"]
    dj_widths = SCALABILITY_GROUPS["Deutsch-Jozsa"]
    rc_widths = SCALABILITY_GROUPS["Random Clifford"]

    benchmark_names = [
        [f"{prefix}_{n}" for n in widths]
        for prefix, widths in zip(("bv", "dj", "random_clifford"), (bv_widths, dj_widths, rc_widths))
    ]
    baselines = () if spiderls_only else COMPARISON_BASELINES
    baseline_rows = [
        [
            _baseline_metrics(
                name, names, skip="random_clifford_60" if name == "TopoLS" else None,
            )
            for name in baselines
        ]
        for names in benchmark_names
    ]
    bv, dj, rc = [
        [_spider_metrics(experiment_dir, name) for name in names]
        for names in benchmark_names
    ]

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
        subplot = ax[0][col]
        values = [_series(rows, "spacetime_volume") for rows in baseline_rows[col]]
        for label, color, y in zip(baselines, colors, values):
            subplot.plot(xs, y, color=color, marker="o", markersize=4, linewidth=1, label=label)
        spider_values = _series(row_data, "spacetime_volume")
        subplot.plot(xs, spider_values, color=colors[3], marker="s", markersize=4, linewidth=1, label="SpiderLS")
        _fit_log_limits(subplot, ylim, spider_values, *values)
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
        subplot = ax[1][col]
        values = [_series(rows, "time_steps") for rows in baseline_rows[col]]
        for label, color, y in zip(baselines, colors, values):
            subplot.plot(xs, y, color=color, marker="o", markersize=4, linewidth=1, label=label)
        spider_values = _series(row_data, "time_steps")
        subplot.plot(xs, spider_values, color=colors[3], marker="s", markersize=4, linewidth=1, label="SpiderLS")
        _fit_log_limits(subplot, ylim, spider_values, *values)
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
        subplot = ax[2][col]
        values = [_series(rows, "compilation_time_s") for rows in baseline_rows[col]]
        for label, color, y in zip(baselines, colors, values):
            subplot.plot(xs, y, color=color, marker="o", markersize=4, linewidth=1, label=label)
        spider_values = _series(row_data, "compilation_time_s")
        subplot.plot(xs, spider_values, color=colors[3], marker="s", markersize=4, linewidth=1, label="SpiderLS")
        _fit_log_limits(subplot, ylim, spider_values, *values)
        ax[2][col].set_yscale("log")
        ax[2][col].yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
        ax[2][col].yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,), numticks=100))

    ax[2][0].set_ylabel("Compilation Time (s)")
    ax[2][1].set_xlabel("Circuit Width")
    ax[2][0].set_xticks(np.linspace(20, 100, 5))
    ax[2][1].set_xticks(np.linspace(20, 100, 5))
    ax[2][2].set_xticks([4, 20, 40, 60])

    if not spiderls_only and 40 in rc_widths and 60 in rc_widths:
        # Figure 14 clips the TopoLS segment at these widths in the three
        # Random Clifford panels. Draw only the visible portion.
        topols_index = COMPARISON_BASELINES.index("TopoLS")
        topols_rows = baseline_rows[2][topols_index]
        index_40 = rc_widths.index(40)
        for subplot, metric, edge_width in zip(
            ax[:, 2], ("spacetime_volume", "time_steps", "compilation_time_s"), (57.8, 54.8, 41.0),
        ):
            subplot.plot(
                [40, edge_width], [_series(topols_rows, metric)[index_40], subplot.get_ylim()[1]],
                color=colors[topols_index], linewidth=1, scalex=False, scaley=False,
            )

    ax[0][2].legend(
        loc="center",
        bbox_to_anchor=(-0.9, 1.25),
        frameon=False,
        ncol=len(baselines) + 1,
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


def generate_tport(*, spiderls_only: bool = False) -> Path:
    experiment_dir = RESULTS_DIR / "tport"

    alg_spider = [_spider_metrics(experiment_dir, bench) for _, bench in TPORT_ALGORITHMIC]
    rnd_spider = [_spider_metrics(experiment_dir, bench) for _, bench in TPORT_RANDOM]

    alg_labels = [label for label, _ in TPORT_ALGORITHMIC]
    rnd_labels = [label for label, _ in TPORT_RANDOM]
    alg_values = [item["t_port_density"] for item in alg_spider]
    rnd_values = [item["t_port_density"] for item in rnd_spider]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 14

    fig, ax = plt.subplots(
        1, 2, dpi=250, figsize=(7, 2.5), sharey=True, sharex=False,
        gridspec_kw={"width_ratios": [6, 4]},
    )
    plt.subplots_adjust(wspace=0.05, hspace=0.1)

    colors = ["#E6E6FA", "#C8A2C8", "#A16BB5", "#800080"]

    width = 0.8 if spiderls_only else 0.8 / 2
    offset = 0.0 if spiderls_only else width / 2
    densities = []
    for subplot, benchmarks, labels, values, rotation in (
        (ax[0], TPORT_ALGORITHMIC, alg_labels, alg_values, 90),
        (ax[1], TPORT_RANDOM, rnd_labels, rnd_values, 0),
    ):
        index = np.arange(len(labels))
        if not spiderls_only:
            topols = _baseline_metrics("TopoLS", [name for _, name in benchmarks])
            baseline = _series(topols, "t_port_density")
            subplot.bar(index - offset, baseline, label="TopoLS", width=width,
                        color=colors[2], edgecolor="black", linewidth=0.5)
            densities.extend(baseline)
        subplot.bar(index + offset, values, label="SpiderLS", width=width,
                    color=colors[3], edgecolor="black", linewidth=0.5)
        subplot.set_xticks(index, labels, rotation=rotation)
        densities.extend(values)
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
    ax[0].set_ylim(0, max(0.12, 1.1 * max(densities)))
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
    parser.add_argument("--spiderls-only", action="store_true", help="Plot only SpiderLS results")
    args = parser.parse_args(argv)

    if args.target == "example":
        path = generate_example()
        print(path)
        return 0
    if args.target == "overall":
        path = generate_overall(spiderls_only=args.spiderls_only)
        print(path)
        return 0
    if args.target == "scalability":
        path = generate_scalability(spiderls_only=args.spiderls_only)
        print(path)
        return 0
    if args.target == "tport":
        path = generate_tport(spiderls_only=args.spiderls_only)
        print(path)
        return 0

    print(generate_example())
    for fn in (generate_overall, generate_scalability, generate_tport):
        path = fn(spiderls_only=args.spiderls_only)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
