"""Command-line entry point and reusable API for the SpiderLS compiler.

MODIFIED ARTIFACT VERSION:
Spacetime-diagram rendering and .bgraph generation are opt-in. Normal benchmark
runs generate structured compilation results without invoking visualization.

The paper-facing metrics are taken from :class:`pyzx_routing.RoutingResult`:
space is the tight routing bounding-box area, time is the number of physical
routing layers, and spacetime volume is ``space * time``. Compilation timing
ends after routing validation; JSON serialization and diagram rendering are
reported separately so that Matplotlib startup is not mixed into the compiler
runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any
import argparse
import csv
import json
import platform
import sys
import time

import pyzx as zx
from pyzx.circuit import Circuit

from pyzx_execution_order import extract_execution_order
from pyzx_target_code import generate_target_code
from pyzx_parallelization import (
    ParallelizationError,
    parallelize_target_program,
    validate_parallel_schedule,
)
from pyzx_routing import (
    RoutingResult,
    format_routing_result,
    route_parallel_schedule,
    save_routing_json,
    validate_routing_result,
)
from pyzx_conversion import create_routing_pipe_diagram


__version__ = "0.1.0"

Z_BOUNDARY_CAPACITY = 2
X_BOUNDARY_CAPACITY = 2
ROUTING_SPACING = 2
ROUTING_MARGIN = 1

ROOT_DIR = Path(__file__).resolve().parent.parent
SUMMARY_CSV = ROOT_DIR / "results" / "summary.csv"


@dataclass(frozen=True)
class CompilationResult:
    """In-memory result of one QASM-to-routing compilation."""

    input_qasm: Path
    schedule: Any
    routing_result: RoutingResult
    metrics: dict[str, Any]


def build_schedule(
    target_program: Any,
    *,
    z_boundary_capacity: int = Z_BOUNDARY_CAPACITY,
    x_boundary_capacity: int = X_BOUNDARY_CAPACITY,
) -> Any:
    """Find the smallest ancilla bound that preserves minimum logical depth."""

    unbounded_schedule = parallelize_target_program(
        target_program,
        max_ancillas=None,
        z_boundary_capacity=z_boundary_capacity,
        x_boundary_capacity=x_boundary_capacity,
    )
    validate_parallel_schedule(unbounded_schedule)

    minimum_depth = unbounded_schedule.makespan
    search_upper_bound = max(1, unbounded_schedule.ancilla_count)

    for max_ancillas in range(1, search_upper_bound + 1):
        try:
            schedule = parallelize_target_program(
                target_program,
                max_ancillas=max_ancillas,
                z_boundary_capacity=z_boundary_capacity,
                x_boundary_capacity=x_boundary_capacity,
            )
            validate_parallel_schedule(schedule)
        except ParallelizationError:
            continue

        if schedule.makespan == minimum_depth:
            return schedule

    raise RuntimeError(
        "Could not find a bounded-ancilla schedule "
        "that achieves the minimum depth."
    )


def _column_label(index: int) -> str:
    """Return spreadsheet-style labels A, B, ..., Z, AA, AB, ... ."""

    label = ""
    value = int(index)
    while True:
        value, remainder = divmod(value, 26)
        label = chr(ord("A") + remainder) + label
        if value == 0:
            return label
        value -= 1


def _physical_layer_assignments(
    schedule: Any,
    routing_result: RoutingResult,
) -> list[dict[str, Any]]:
    """Map physical routing layers to paper-style logical-layer columns."""

    source_by_measurement: dict[int, tuple[int, int | None]] = {}
    for slot in schedule.slots:
        for column, measurement in slot.columns:
            source_by_measurement[measurement.measurement_id] = (
                slot.time,
                column,
            )
        for measurement in slot.external:
            source_by_measurement[measurement.measurement_id] = (
                slot.time,
                None,
            )

    rows: list[dict[str, Any]] = []
    for layer in routing_result.layers:
        labelled_sources: list[tuple[int, int, str]] = []
        for connection in layer.connections:
            source = source_by_measurement.get(connection.measurement_id)
            if source is None:
                continue
            logical_time, column = source
            if column is None:
                labelled_sources.append((logical_time, sys.maxsize, f"{logical_time}T"))
            else:
                labelled_sources.append(
                    (logical_time, column, f"{logical_time}{_column_label(column)}")
                )
        labels = [item[2] for item in sorted(labelled_sources)]
        rows.append(
            {
                "physical_layer": layer.time,
                "logical_layers_and_columns": labels,
            }
        )
    return rows


def _count_t_ports(routing_result: RoutingResult) -> int:
    """Count external magic-state terminals after ZX reduction and lowering."""

    return sum(
        1
        for layer in routing_result.layers
        for connection in layer.connections
        for terminal in connection.terminals
        if terminal.kind == "magic" and terminal.external
    )


def _metrics(
    *,
    input_qasm: Path,
    circuit: Any,
    target_program: Any,
    schedule: Any,
    routing_result: RoutingResult,
    compilation_time_s: float,
    z_boundary_capacity: int,
    x_boundary_capacity: int,
    spacing: int,
    routing_margin: int,
) -> dict[str, Any]:
    t_ports = _count_t_ports(routing_result)
    lateral_area = (
        2
        * (routing_result.width + routing_result.height)
        * routing_result.depth
    )
    target_t_count = sum(
        instruction.kind == "T"
        for instruction in target_program.instructions
    )
    circuit_gates = tuple(getattr(circuit, "gates", ()))

    return {
        "schema_version": 1,
        "spiderls_version": __version__,
        "benchmark": input_qasm.stem,
        # Store a portable identifier rather than leaking the caller's local
        # absolute path into the published artifact results.
        "input_qasm": input_qasm.name,
        "input_sha256": sha256(input_qasm.read_bytes()).hexdigest(),
        "input_qubits": int(getattr(circuit, "qubits", 0)),
        "input_gates": len(circuit_gates),
        "logical_time_steps": int(schedule.makespan),
        "selected_internal_ancillas": int(schedule.ancilla_count),
        "peak_data_patches": int(schedule.source_peak_data_patches),
        "grid_width": routing_result.width,
        "grid_length": routing_result.height,
        "space": routing_result.hardware_area,
        "time_steps": routing_result.depth,
        "spacetime_volume": routing_result.bounding_spacetime_volume,
        "occupied_volume": routing_result.occupied_volume,
        "route_cells": routing_result.total_route_cells,
        "route_bends": routing_result.total_bends,
        "spatial_union_cells": routing_result.spatial_union_cells,
        "target_t_count": int(target_t_count),
        "t_ports": t_ports,
        "t_port_lateral_area": lateral_area,
        "t_port_density": 0.0 if lateral_area == 0 else t_ports / lateral_area,
        "compilation_time_s": compilation_time_s,
        "parameters": {
            "z_boundary_capacity": z_boundary_capacity,
            "x_boundary_capacity": x_boundary_capacity,
            "spacing": spacing,
            "routing_margin": routing_margin,
            "max_ancillas": "minimum_preserving_logical_depth",
        },
        "physical_layer_assignments": _physical_layer_assignments(
            schedule,
            routing_result,
        ),
        "environment": {
            "python": platform.python_version(),
            "pyzx": getattr(zx, "__version__", "unknown"),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
    }


def compile_qasm(
    input_qasm: str | Path,
    *,
    z_boundary_capacity: int = Z_BOUNDARY_CAPACITY,
    x_boundary_capacity: int = X_BOUNDARY_CAPACITY,
    spacing: int = ROUTING_SPACING,
    routing_margin: int = ROUTING_MARGIN,
) -> CompilationResult:
    """Compile one OpenQASM file and return routing plus paper metrics."""

    input_path = Path(input_qasm).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input QASM does not exist: {input_path}")

    start = time.perf_counter()

    circuit = Circuit.from_qasm_file(str(input_path))
    graph = circuit.to_graph()
    zx.full_reduce(graph)

    plan = extract_execution_order(graph)
    target_program = generate_target_code(plan)
    schedule = build_schedule(
        target_program,
        z_boundary_capacity=z_boundary_capacity,
        x_boundary_capacity=x_boundary_capacity,
    )
    routing_result = route_parallel_schedule(
        schedule,
        spacing=spacing,
        routing_margin=routing_margin,
    )
    validate_routing_result(routing_result, schedule)

    compilation_time_s = time.perf_counter() - start
    metrics = _metrics(
        input_qasm=input_path,
        circuit=circuit,
        target_program=target_program,
        schedule=schedule,
        routing_result=routing_result,
        compilation_time_s=compilation_time_s,
        z_boundary_capacity=z_boundary_capacity,
        x_boundary_capacity=x_boundary_capacity,
        spacing=spacing,
        routing_margin=routing_margin,
    )
    return CompilationResult(
        input_qasm=input_path,
        schedule=schedule,
        routing_result=routing_result,
        metrics=metrics,
    )


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _append_summary_csv(
    metrics: dict[str, Any],
    path: str | Path = SUMMARY_CSV,
) -> None:
    """Append one completed compilation to the repository-wide summary CSV.

    Rows are intentionally append-only: rerunning the same benchmark adds a new
    row rather than replacing the previous result.
    """

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "benchmark",
        "spacetime_volume",
        "time_steps",
        "compilation_time",
        "t_port_density",
    ]

    row = {
        "benchmark": metrics["benchmark"],
        "spacetime_volume": metrics["spacetime_volume"],
        "time_steps": metrics["time_steps"],
        "compilation_time": metrics["compilation_time_s"],
        "t_port_density": metrics["t_port_density"],
    }

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_outputs(
    result: CompilationResult,
    output_dir: str | Path,
    *,
    save_visualization: bool = False,
    save_bgraph: bool = False,
    save_routing: bool = True,
) -> dict[str, Any]:
    """Write structured results and optional derived visualization outputs."""

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    if save_routing:
        save_routing_json(
            result.routing_result,
            destination / "routing.json",
        )

    visualization_time_s = 0.0
    if save_visualization or save_bgraph:
        render_start = time.perf_counter()
        create_routing_pipe_diagram(
            result.routing_result,
            require_tqec=False,
            show_labels=False,
            show_axes=False,
            save_image_path=(
                destination / "visualization" / "spacetime.pdf"
                if save_visualization
                else None
            ),
            save_bgraph_path=(
                destination / "bgraph" / "spacetime.bgraph"
                if save_bgraph
                else None
            ),
            plot=False,
        )
        visualization_time_s = time.perf_counter() - render_start

    metrics = dict(result.metrics)
    metrics["visualization_time_s"] = visualization_time_s
    _write_json(destination / "metrics.json", metrics)
    return metrics


def run(
    input_qasm: str | Path,
    output_dir: str | Path,
    *,
    save_visualization: bool = False,
    save_bgraph: bool = False,
    save_routing: bool = True,
    quiet: bool = False,
) -> CompilationResult:
    """Compile one input, write outputs, and optionally print a short report."""

    result = compile_qasm(input_qasm)

    # Store each benchmark in its own directory.
    benchmark_dir = Path(output_dir) / result.input_qasm.stem

    metrics = write_outputs(
        result,
        benchmark_dir,
        save_visualization=save_visualization,
        save_bgraph=save_bgraph,
        save_routing=save_routing,
    )

    # Keep a compact append-only history of every successful benchmark run.
    _append_summary_csv(metrics)

    if not quiet:
        print(f"Compilation time: {metrics['compilation_time_s']:.6f} s")
        if save_visualization or save_bgraph:
            print(
                "Visualization time: "
                f"{metrics['visualization_time_s']:.6f} s"
            )
        print(format_routing_result(result.routing_result))
        print(f"Metrics: {benchmark_dir / 'metrics.json'}")
        print(f"Summary: {SUMMARY_CSV}")

    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SpiderLS lattice-surgery compiler",
    )
    parser.add_argument("input", type=Path, help="Input OpenQASM file")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Output directory (default: results)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Render the spacetime PDF (disabled by default)",
    )
    parser.add_argument(
        "--bgraph",
        action="store_true",
        help="Write the derived pickle-based .bgraph file (disabled by default)",
    )
    parser.add_argument(
        "--no-routing-json",
        action="store_true",
        help="Do not write the lossless routing JSON",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the human-readable routing report",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        run(
            args.input,
            args.output_dir,
            save_visualization=args.visualize,
            save_bgraph=args.bgraph,
            save_routing=not args.no_routing_json,
            quiet=args.quiet,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"SpiderLS error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())