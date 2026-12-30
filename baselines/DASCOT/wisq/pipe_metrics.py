"""WISQ's factory-free canonical pipe estimate, adapted to the in-memory route."""

from math import isqrt


GATE_DURATIONS = {
    "h": 1,
    "s": 1,
    "sdg": 1,
    "t": 1,
    "tdg": 1,
    "cx": 2,
    "x": 0,
    "y": 0,
    "z": 0,
    "id": 0,
    "barrier": 0,
}
ROUTED_GATES = {"cx", "t", "tdg"}


def pipe_metrics(instructions, qubit_count, routed_indices, ids_by_step):
    """Return depth and volume from per-qubit dependencies and DASCOT's steps."""
    if sorted(gate for step in ids_by_step for gate in step) != list(range(len(routed_indices))):
        raise ValueError("DASCOT routing did not cover each routed instruction exactly once")

    instruction_count = len(instructions)
    barrier_count = 2 * len(ids_by_step)
    node_count = instruction_count + barrier_count
    successors = [set() for _ in range(node_count)]
    indegrees = [0] * node_count
    durations = [GATE_DURATIONS[op] for op, _ in instructions] + [0] * barrier_count

    def add_edge(source, target):
        if target not in successors[source]:
            successors[source].add(target)
            indegrees[target] += 1

    previous_by_qubit = {}
    for index, (_, qubits) in enumerate(instructions):
        for qubit in qubits:
            if qubit in previous_by_qubit:
                add_edge(previous_by_qubit[qubit], index)
            previous_by_qubit[qubit] = index

    for step_index, gate_ids in enumerate(ids_by_step):
        step_start = instruction_count + 2 * step_index
        step_end = step_start + 1
        if step_index:
            add_edge(step_start - 1, step_start)
        add_edge(step_start, step_end)
        for gate_id in gate_ids:
            instruction = routed_indices[gate_id]
            add_edge(step_start, instruction)
            add_edge(instruction, step_end)

    ready = [index for index, indegree in enumerate(indegrees) if indegree == 0]
    finishes = [0] * node_count
    visited = 0
    while ready:
        node = ready.pop()
        finishes[node] += durations[node]
        visited += 1
        for successor in successors[node]:
            finishes[successor] = max(finishes[successor], finishes[node])
            indegrees[successor] -= 1
            if not indegrees[successor]:
                ready.append(successor)
    if visited != node_count:
        raise ValueError("QASM dependencies conflict with DASCOT's routing steps")

    depth = max(finishes, default=0)
    columns = 1 + isqrt(qubit_count - 1)
    rows = (qubit_count + columns - 1) // columns
    volume = (2 * columns + 1) * (2 * rows + 1) * depth
    return depth, volume
