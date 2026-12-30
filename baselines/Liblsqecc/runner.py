"""Run the attached Liblsqecc benchmark's sparse profile via its CLI."""

import os
import subprocess
import sys
from pathlib import Path
from shutil import which


def _cmake_executable() -> str:
    configured = os.environ.get("CMAKE")
    if executable := which(configured or "cmake"):
        return executable
    if configured:
        raise FileNotFoundError(f"CMAKE does not point to an executable: {configured}")

    if sys.platform == "win32":
        program_files = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles")
        if program_files:
            vswhere = Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            if vswhere.is_file():
                result = subprocess.run(
                    [
                        str(vswhere), "-products", "*", "-sort", "-utf8", "-find",
                        r"Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
                    ],
                    capture_output=True, encoding="utf-8",
                )
                if result.returncode == 0:
                    for line in result.stdout.splitlines():
                        if (candidate := line.strip()) and Path(candidate).is_file():
                            return candidate

    raise FileNotFoundError("CMake is required to build Liblsqecc. Install it or set CMAKE to its executable path.")


def build_slicer(build_dir: Path) -> Path:
    source = Path(__file__).resolve().parent
    cmake = _cmake_executable()
    subprocess.run([cmake, "-S", str(source), "-B", str(build_dir)], check=True)
    subprocess.run(
        [cmake, "--build", str(build_dir), "--config", "Release", "--parallel", "4"],
        check=True,
    )
    slicer = build_dir / "bin" / ("lsqecc_slicer.exe" if sys.platform == "win32" else "lsqecc_slicer")
    if not slicer.is_file():
        raise FileNotFoundError(f"Liblsqecc build did not produce {slicer}")
    return slicer


def compile_metrics(qasm: Path, slicer: Path) -> dict:
    run = subprocess.run([str(slicer), str(qasm)], capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr.strip() or run.stdout.strip() or f"Liblsqecc exited with {run.returncode}")

    steps, volume, seconds = run.stdout.split()
    return {
        "spacetime_volume": int(volume),
        "time_steps": int(steps),
        "compilation_time_s": float(seconds),
    }
