"""Run vendored compilers for an existing SpiderLS comparison group."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
BUILD = ROOT / ".build"
COMPARISON_BASELINES = ("Liblsqecc", "DASCOT", "TopoLS")


def _validate_metrics(metrics: dict) -> None:
    for key, value in metrics.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}: {value}")


def _compile(name: str, circuits: list[Path], results: Path) -> None:
    if name == "Liblsqecc":
        from baselines.Liblsqecc.runner import build_slicer, compile_metrics

        extra = (build_slicer(BUILD / f"liblsqecc-{sys.platform}"),)
    elif name == "DASCOT":
        from baselines.DASCOT.runner import compile_metrics

        extra = ()
    else:
        from baselines.TopoLS.runner import compile_metrics

        extra = ()

    failures = []
    for circuit in circuits:
        if name == "TopoLS" and circuit.stem == "random_clifford_60":
            print(f"{name}: {circuit.stem} (skipped)", flush=True)
            continue
        print(f"{name}: {circuit.stem}", flush=True)
        output = results / "baselines" / name / circuit.stem / "metrics.json"
        try:
            if not circuit.is_file():
                raise FileNotFoundError(f"benchmark QASM not found: {circuit}")
            metrics = compile_metrics(circuit, *extra)
            _validate_metrics(metrics)
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output.parent) as temporary:
                staging = Path(temporary) / output.name
                staging.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                staging.replace(output)
        except Exception as exc:
            print(f"{name}: {circuit.stem}: {exc}", file=sys.stderr, flush=True)
            failures.append(circuit.stem)
    if failures:
        raise RuntimeError(f"{name} failed for {', '.join(failures)}")


def main() -> int:
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("overall", "scalability", "tport"))
    parser.add_argument("circuits", type=Path, nargs="+", help="benchmark filenames or group QASM paths")
    args = parser.parse_args()
    names = ("TopoLS",) if args.group == "tport" else COMPARISON_BASELINES
    failures = []
    for name in names:
        benchmark_dir = ROOT / "baselines" / name / "benchmark"
        circuits = [benchmark_dir / path.name for path in args.circuits]
        try:
            _compile(name, circuits, RESULTS)
        except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"{name}: {exc}", file=sys.stderr, flush=True)
            failures.append(name)
    if failures:
        print(f"Incomplete {args.group} baseline results: {', '.join(failures)}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
