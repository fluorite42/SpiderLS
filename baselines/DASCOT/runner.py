"""Run WISQ's DASCOT solver with the attached comparison metric model."""

from pathlib import Path
from time import perf_counter

from qiskit import QuantumCircuit

from .wisq.architecture import square_sparse_layout
from .wisq.dascot import extract_qubits_from_gates, run_dascot
from .wisq.pipe_metrics import GATE_DURATIONS, ROUTED_GATES, pipe_metrics


TIMEOUT_SECONDS = 60
SEED = 0


def compile_metrics(qasm: Path) -> dict:
    start = perf_counter()
    circuit = QuantumCircuit.from_qasm_file(str(qasm))
    instructions = [
        (item.operation.name, tuple(circuit.find_bit(q).index for q in item.qubits))
        for item in circuit.data
    ]
    unsupported = {op for op, _ in instructions if op not in GATE_DURATIONS}
    if unsupported:
        raise ValueError(f"unsupported DASCOT operations: {', '.join(sorted(unsupported))}")
    routed_indices = [i for i, (op, _) in enumerate(instructions) if op in ROUTED_GATES]
    gates = [instructions[i][1] for i in routed_indices]
    steps = []
    if gates:
        arch = square_sparse_layout(len(extract_qubits_from_gates(gates)), magic_states="all_sides")
        _, steps, interrupted = run_dascot(circuit, gates, arch, TIMEOUT_SECONDS, seed=SEED)
        if interrupted:
            raise TimeoutError(f"DASCOT did not finish routing within {TIMEOUT_SECONDS}s")
    elapsed = perf_counter() - start
    depth, volume = pipe_metrics(
        instructions, circuit.num_qubits, routed_indices,
        [[gate_id for gate_id, _, _ in step] for step in steps],
    )
    return {
        "spacetime_volume": volume,
        "time_steps": depth,
        "compilation_time_s": elapsed,
    }
