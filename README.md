# SpiderLS Artifact

This repository contains the artifact for **SpiderLS: Leveraging Full ZX Reduction for Lattice Surgery Compilation**.

It reproduces the routing example and compares SpiderLS with [Liblsqecc, DASCOT, and TopoLS](baselines/README.md).

## Installation

Reference environment:

- Python 3.12.5
- PyZX 0.10.2
- Matplotlib 3.11.0

Comparison runs require CMake 3.16+ and a C++20 compiler. The launcher also finds Visual Studio's bundled CMake on Windows. Use `CMAKE` to override the executable.

Create a virtual environment and install the dependencies:

### Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run `run.sh` from Git Bash or WSL.

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Artifact

Run all experiments:

```bash
bash run.sh all
```

Run one experiment group:

```bash
bash run.sh example
bash run.sh overall
bash run.sh scalability
bash run.sh tport
```

Run a single benchmark:

```bash
bash run.sh benchmark benchmark/bv_16.qasm
```

To also generate its spacetime diagram:

```bash
bash run.sh benchmark benchmark/bv_16.qasm --visualize
```

## Outputs

Detailed compilation results are stored under `results/`.

```text
results/
├── example/
├── overall/
├── scalability/
├── tport/
├── benchmark/
└── summary.csv
```

Each SpiderLS benchmark directory contains:

```text
metrics.json
routing.json
```

Optional visualization outputs are:

```text
visualization/spacetime.pdf
bgraph/spacetime.bgraph
```

Every successful compilation also appends one row to:

```text
results/summary.csv
```

Final paper-style figures are written to:

```text
figures/
├── example.pdf
├── overall.pdf
├── scalability.pdf
└── tport.pdf
```

`overall` and `scalability` compare all four compilers. `tport` compares SpiderLS and TopoLS. Baseline metrics go to `results/baselines/<compiler>/<benchmark>/metrics.json`.

## Command-Line Options

The main options are:

| Option | Description |
| --- | --- |
| `--spiderls-only` | Run and plot SpiderLS alone (`bash run.sh all --spiderls-only`). |
| `--output-dir <path>` | Set the output root directory. Default: `results`. |
| `--visualize` | Render `visualization/spacetime.pdf`. Disabled by default. |
| `--bgraph` | Generate `bgraph/spacetime.bgraph`. Disabled by default. |
| `--no-routing-json` | Do not write `routing.json`. |
| `--quiet` | Suppress the human-readable routing report. |

## License

See `LICENSE`.
