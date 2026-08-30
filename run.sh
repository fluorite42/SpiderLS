#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# Prefer the repository-local virtual environment when available.
if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_BIN="$PYTHON"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
    # Windows / Git Bash
    PYTHON_BIN=".venv/Scripts/python.exe"
elif [[ -x ".venv/bin/python" ]]; then
    # Linux / macOS / WSL
    PYTHON_BIN=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
else
    echo "Python interpreter not found." >&2
    echo "Create the virtual environment and install requirements first." >&2
    exit 1
fi

run_one() {
    local qasm="$1"
    local output_root="$2"
    shift 2

    echo
    echo "============================================================"
    echo "Running: $qasm"
    echo "Output : $output_root"
    if [[ $# -gt 0 ]]; then
        echo "Options: $*"
    fi
    echo "============================================================"

    "$PYTHON_BIN" src/spiderls.py "$qasm" --output-dir "$output_root" "$@"
}

plot_group() {
    local target="$1"

    echo
    echo "============================================================"
    echo "Generating figure: $target"
    echo "============================================================"

    "$PYTHON_BIN" src/plot_figures.py "$target"
}

run_example() {
    # The example experiment is specifically intended to reproduce the
    # spacetime diagram, so visualization is enabled automatically here.
    run_one "benchmark/example.qasm" "results" --visualize
    plot_group "example"
}

run_overall() {
    local benchmarks=(
        "benchmark/bv_16.qasm"
        "benchmark/dj_16.qasm"
        "benchmark/ghz_16.qasm"
        "benchmark/grover_6.qasm"
        "benchmark/qaoa_16.qasm"
        "benchmark/qft_16.qasm"
        "benchmark/qpe_16.qasm"
        "benchmark/vqe_16.qasm"
        "benchmark/wstate_16.qasm"
    )

    for qasm in "${benchmarks[@]}"; do
        run_one "$qasm" "results/overall"
    done

    plot_group "overall"
}

run_scalability() {
    local benchmarks=(
        # Bernstein-Vazirani
        "benchmark/bv_20.qasm"
        "benchmark/bv_40.qasm"
        "benchmark/bv_60.qasm"
        "benchmark/bv_80.qasm"
        "benchmark/bv_100.qasm"

        # Deutsch-Jozsa
        "benchmark/dj_20.qasm"
        "benchmark/dj_40.qasm"
        "benchmark/dj_60.qasm"
        "benchmark/dj_80.qasm"
        "benchmark/dj_100.qasm"

        # Random Clifford
        "benchmark/random_clifford_4.qasm"
        "benchmark/random_clifford_6.qasm"
        "benchmark/random_clifford_8.qasm"
        "benchmark/random_clifford_10.qasm"
        "benchmark/random_clifford_12.qasm"
        "benchmark/random_clifford_16.qasm"
        "benchmark/random_clifford_20.qasm"
        "benchmark/random_clifford_40.qasm"
        "benchmark/random_clifford_60.qasm"
    )

    for qasm in "${benchmarks[@]}"; do
        run_one "$qasm" "results/scalability"
    done

    plot_group "scalability"
}

run_tport() {
    local benchmarks=(
        # Algorithmic circuits
        "benchmark/grover_6.qasm"
        "benchmark/qaoa_16.qasm"
        "benchmark/qft_16.qasm"
        "benchmark/qpe_16.qasm"
        "benchmark/vqe_16.qasm"
        "benchmark/wstate_16.qasm"

        # Random Clifford+T
        "benchmark/random_clifford_t_2.qasm"
        "benchmark/random_clifford_t_4.qasm"
        "benchmark/random_clifford_t_6.qasm"
        "benchmark/random_clifford_t_8.qasm"
    )

    for qasm in "${benchmarks[@]}"; do
        run_one "$qasm" "results/tport"
    done

    plot_group "tport"
}

run_all() {
    run_example
    run_overall
    run_scalability
    run_tport
}

usage() {
    cat <<'EOF'
Usage:
  bash run.sh all
  bash run.sh example
  bash run.sh overall
  bash run.sh scalability
  bash run.sh tport
  bash run.sh benchmark benchmark/<file>.qasm
  bash run.sh benchmark benchmark/<file>.qasm --visualize
EOF
}

command="${1:-}"

case "$command" in
    all)
        run_all
        ;;
    example)
        run_example
        ;;
    overall)
        run_overall
        ;;
    scalability)
        run_scalability
        ;;
    tport)
        run_tport
        ;;
    benchmark)
        if [[ $# -lt 2 || $# -gt 3 ]]; then
            usage
            exit 1
        fi

        if [[ ! -f "$2" ]]; then
            echo "Benchmark not found: $2" >&2
            exit 1
        fi

        if [[ $# -eq 3 ]]; then
            if [[ "$3" != "--visualize" ]]; then
                echo "Unknown benchmark option: $3" >&2
                usage
                exit 1
            fi
            run_one "$2" "results/benchmark" --visualize
        else
            run_one "$2" "results/benchmark"
        fi
        ;;
    *)
        usage
        exit 1
        ;;
esac