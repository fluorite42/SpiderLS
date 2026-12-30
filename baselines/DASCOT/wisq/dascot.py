# Modified for SpiderLS: retain only DASCOT mapping and routing.
import random
import time
import numpy as np
from .phased_graph import build_phased_map
from .sarouting import sim_anneal_route

def extract_qubits_from_gates(gate_list):
    qubits = set()
    for gate in gate_list:
        for qubit in gate:
            qubits.add(qubit)
    return qubits

def run_dascot(circ, gates, arch, timeout, seed=None):
    if seed is not None:
        if seed < 0 or seed > 2**32 - 1:
            raise ValueError("DASCOT seed must be between 0 and 2**32 - 1")
        random.seed(seed)
        np.random.seed(seed)
    start = time.time()
    sim_anneal_params = [100, 0.1, 0.1]
    depth = circ.depth(filter_function=lambda x: x[0].name in ["cx", "t", "tdg"])
    scaled_sim_anneal_params = [
        sim_anneal_params[0],
        sim_anneal_params[1] / depth,
        10 * sim_anneal_params[2] / depth,
    ]
    phased_map, _ = build_phased_map(
        extract_qubits_from_gates(gates),
        circ,
        arch,
        include_t=True,
        timeout=timeout // 2,
        *scaled_sim_anneal_params,
    )
    map_end = time.time()
    elapsed = map_end - start
    remaining_timeout = int(max(1, timeout - elapsed))
    steps, _, interrupted = sim_anneal_route(
        gates,
        arch,
        phased_map,
        reward_name="criticality",
        order_fraction=1,
        take_first_ms=False,
        timeout=remaining_timeout,
        *[10, 0.1, 0.1],
    )
    return phased_map, steps, interrupted
