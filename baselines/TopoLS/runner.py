"""Run the attached TopoLS embedding with its benchmark settings."""

from pathlib import Path
from time import perf_counter

import pyzx as zx

from .topols.layer_mcts import calculate_space_time, operation
from .topols.layer_partition import (
    circuit_slicing,
    delete_singular_nodes,
    find_block,
    hadamard_box,
    idling_nodes_insertion,
    layer_labeling,
    layer_to_block_map,
    zx_optimization,
)


def _embedding_circuit(circuit: zx.Circuit) -> zx.Circuit:
    """Express Pauli gates in TopoLS's supported basis, up to global phase."""
    pauli_decompositions = {
        "NOT": ("HAD", "S", "S", "HAD"),
        "Y": ("S", "S", "HAD", "S", "S", "HAD"),
        "Z": ("S", "S"),
    }
    embedding = zx.Circuit(circuit.qubits)
    for gate in circuit.gates:
        if gate.name in pauli_decompositions:
            for replacement in pauli_decompositions[gate.name]:
                embedding.add_gate(replacement, gate.target)
        elif gate.name in {"HAD", "CNOT", "S", "T"} and not getattr(gate, "adjoint", False):
            embedding.add_gate(gate)
        else:
            raise ValueError(f"unsupported TopoLS gate: {gate}")
    return embedding


def compile_metrics(qasm: Path) -> dict:
    circuit = _embedding_circuit(zx.Circuit.load(str(qasm)))
    graph = circuit.to_graph()
    hadamard_box(graph)
    delete_singular_nodes(graph)
    idx_to_row = dict(enumerate(sorted({graph.row(v) for v in graph.vertices()})))

    name = qasm.stem
    block_size = max(20, circuit.qubits) if name.startswith("dj_") else 20
    block_info = find_block(circuit, max_block_size=block_size, special_benchmark=name == "qft_16")
    blocks = circuit_slicing(graph, block_info, idx_to_row)
    zx_optimization(graph, blocks)
    labels = layer_labeling(graph, list(range(circuit.qubits)), blocks)
    rows = set(labels.values())
    layer_to_block = layer_to_block_map(labels, blocks)
    labels = idling_nodes_insertion(graph, labels)

    start = perf_counter()
    state, positions, _, paths, node_types = operation(
        circuit, graph, labels, layer_to_block, block_info, idx_to_row, rows,
        circuit.qubits, z_floor=1, seed_init_tuple=(0, 2), time_bound=2,
        iter_num=1000, move_num=6, length=4, dir_opt=1, spread_num=0,
    )
    elapsed = perf_counter() - start
    width, length, depth, volume = calculate_space_time(
        positions, paths, state.x_min_floor, state.x_max_floor,
        state.y_min_floor, state.y_max_floor,
    )
    metrics = {
        "spacetime_volume": int(volume),
        "time_steps": int(depth),
        "compilation_time_s": elapsed,
    }
    if any(gate.name == "T" for gate in circuit.gates):
        t_ports = sum(node_type == 5 for node_type in node_types.values())
        area = 2 * (width + length) * depth
        metrics["t_port_density"] = t_ports / area if area else 0.0
    return metrics
