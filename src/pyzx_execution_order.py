"""Greedy execution-order extraction for graph-like PyZX diagrams.

Model
-----
* Internal Z-spiders are patch locations.
* Every internal Hadamard edge starts as UNDECIDED.
* An UNDECIDED edge whose endpoints are both ACTIVE is emitted as CZ.
* If an ACTIVE non-output vertex has exactly one remaining incident edge and
  the other endpoint is INACTIVE, the patch moves along that edge (H_MOVE).
* If no CZ, release, or H_MOVE is possible, a new patch is spawned at the
  INACTIVE vertex with the largest number of remaining edges to ACTIVE nodes.

Spider phases are ignored by the scheduler but preserved exactly as metadata.
For compact reporting, only S-family and T-family phases are exposed through
``phase_gates`` and printed when phase reporting is enabled. Zero phases are
omitted. Inverse phases S† (3/2) and T† (7/4) are intentionally displayed as
S and T, respectively, because the downstream pipe diagram does not distinguish
the dagger direction.
Boundary edges are not included in internal execution order; their Hadamard
flags are reported as metadata.
Direct input-boundary to output-boundary wires are ignored by the patch
scheduler and retained only as software metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Callable, Iterable, Mapping, Sequence

from pyzx.graph.base import BaseGraph
from pyzx.utils import EdgeType, VertexType

__version__ = "0.3.5-direct-io-st-phase-collapsed-dagger"

Vertex = int
Edge = tuple[Vertex, Vertex]


class VertexState(str, Enum):
    INACTIVE = "INACTIVE"
    ACTIVE = "ACTIVE"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class ScheduleEvent:
    """One item in the extracted execution order."""

    kind: str
    vertices: tuple[Vertex, ...] = ()
    edges: tuple[Edge, ...] = ()
    reason: str = ""
    active_after: tuple[Vertex, ...] = ()


@dataclass(frozen=True)
class ExecutionPlan:
    """Result of :func:`extract_execution_order`."""

    events: tuple[ScheduleEvent, ...]
    peak_patches: int
    input_spiders: tuple[Vertex, ...]
    output_spiders: tuple[Vertex, ...]
    input_boundary_h: tuple[tuple[Vertex, Vertex], ...]
    output_boundary_h: tuple[tuple[Vertex, Vertex], ...]
    # Direct boundary-to-boundary wires do not need data patches. They are
    # retained only as software metadata: (input boundary, output boundary,
    # edge type).
    ignored_direct_io: tuple[tuple[Vertex, Vertex, EdgeType], ...]
    # Exact PyZX phase object for every internal Z-spider. The scheduler never
    # consumes or modifies these values; they are carried for later stages.
    spider_phases: tuple[tuple[Vertex, Any], ...]
    # Compact gate labels for S-family and T-family phases only. Zero phases
    # are omitted, and S†/T† are collapsed to S/T for pipe-diagram display.
    # Exact phases remain available in ``spider_phases`` for later stages.
    phase_gates: tuple[tuple[Vertex, str], ...]
    final_active: tuple[Vertex, ...]



def _phase_gate_label(phase: Any) -> str | None:
    """Return a compact S/T-family label for an exact PyZX phase.

    PyZX stores phases as multiples of pi. Thus 1/2 and 3/2 are the
    S/S† family, while 1/4 and 7/4 are the T/T† family. The phase is reduced
    modulo 2. For pipe-diagram display, both directions are collapsed to
    ``S`` or ``T``. Zero and all other phases are omitted from this compact
    view, while their exact values remain preserved in ``spider_phases``.
    """

    try:
        reduced = Fraction(phase) % 2
    except (TypeError, ValueError, ZeroDivisionError):
        return None

    labels = {
        Fraction(1, 2): "S",
        Fraction(3, 2): "S",
        Fraction(1, 4): "T",
        Fraction(3, 4): "T",
        Fraction(5, 4): "T",
        Fraction(7, 4): "T",
    }
    return labels.get(reduced)


def _norm_edge(u: Vertex, v: Vertex) -> Edge:
    if u == v:
        raise ValueError(f"Self-loop ({u}, {v}) is not supported")
    return (u, v) if u < v else (v, u)


def _vertex_key(graph: BaseGraph[Any, Any], v: Vertex) -> tuple[float, float, int]:
    """Deterministic geometric tie-breaker for GraphS vertex IDs."""

    try:
        return (float(graph.row(v)), float(graph.qubit(v)), int(v))
    except (TypeError, ValueError):
        return (0.0, 0.0, int(v))


def _edge_key(
    graph: BaseGraph[Any, Any], edge: Edge
) -> tuple[tuple[float, float, int], tuple[float, float, int]]:
    u, v = edge
    ku, kv = _vertex_key(graph, u), _vertex_key(graph, v)
    return (ku, kv) if ku <= kv else (kv, ku)


def _extract_problem(
    graph: BaseGraph[Any, Any],
) -> tuple[
    set[Vertex],
    set[Edge],
    tuple[Vertex, ...],
    tuple[Vertex, ...],
    tuple[tuple[Vertex, Vertex], ...],
    tuple[tuple[Vertex, Vertex], ...],
    tuple[tuple[Vertex, Vertex, EdgeType], ...],
]:
    """Validate and extract the internal Z/H graph and boundary metadata.

    A boundary-to-boundary edge connecting an input directly to an output is
    treated as a software-only passthrough. It is excluded from the active
    patch set and from the execution order.
    """

    z_vertices: set[Vertex] = set()
    for raw_v in graph.vertices():
        v = int(raw_v)
        vertex_type = graph.type(raw_v)
        if vertex_type == VertexType.Z:
            z_vertices.add(v)
        elif vertex_type != VertexType.BOUNDARY:
            raise ValueError(
                f"Vertex {v} has type {vertex_type}; expected only Z-spiders and boundaries. "
                "Run zx.to_graph_like(graph) before scheduling."
            )

    input_boundaries = tuple(int(v) for v in graph.inputs())
    output_boundaries = tuple(int(v) for v in graph.outputs())
    input_boundary_set = set(input_boundaries)
    output_boundary_set = set(output_boundaries)

    input_spiders_list: list[Vertex] = []
    output_spiders_list: list[Vertex] = []
    input_boundary_h: list[tuple[Vertex, Vertex]] = []
    output_boundary_h: list[tuple[Vertex, Vertex]] = []
    ignored_direct_io: list[tuple[Vertex, Vertex, EdgeType]] = []
    ignored_outputs: set[Vertex] = set()

    # Parse inputs first so direct input-to-output wires can be paired and
    # removed from the patch scheduling problem.
    for b in input_boundaries:
        neighbors = list(graph.neighbors(b))
        if len(neighbors) != 1:
            raise ValueError(
                f"Input boundary {b} must have exactly one neighbor; "
                f"found {len(neighbors)}"
            )
        n = int(neighbors[0])
        n_type = graph.type(n)

        if n_type == VertexType.BOUNDARY:
            if n not in output_boundary_set:
                raise ValueError(
                    f"Input boundary {b} is directly connected to boundary {n}, "
                    "but that boundary is not an output"
                )
            reverse_neighbors = list(graph.neighbors(n))
            if len(reverse_neighbors) != 1 or int(reverse_neighbors[0]) != b:
                raise ValueError(
                    f"Direct input-output pair ({b}, {n}) is not an isolated wire"
                )
            edge_type = graph.edge_type(graph.edge(b, n))
            ignored_direct_io.append((b, n, edge_type))
            ignored_outputs.add(n)
            continue

        if n_type != VertexType.Z:
            raise ValueError(
                f"Input boundary {b} is connected to vertex {n}, "
                "which is not a Z-spider"
            )

        input_spiders_list.append(n)
        if graph.edge_type(graph.edge(b, n)) == EdgeType.HADAMARD:
            input_boundary_h.append((b, n))

    # Parse outputs not already consumed by direct input-output wires.
    for b in output_boundaries:
        if b in ignored_outputs:
            continue

        neighbors = list(graph.neighbors(b))
        if len(neighbors) != 1:
            raise ValueError(
                f"Output boundary {b} must have exactly one neighbor; "
                f"found {len(neighbors)}"
            )
        n = int(neighbors[0])
        n_type = graph.type(n)

        if n_type == VertexType.BOUNDARY:
            if n in input_boundary_set:
                raise RuntimeError(
                    f"Direct input-output wire ({n}, {b}) was not registered"
                )
            raise ValueError(
                f"Output boundary {b} is directly connected to non-input "
                f"boundary {n}"
            )

        if n_type != VertexType.Z:
            raise ValueError(
                f"Output boundary {b} is connected to vertex {n}, "
                "which is not a Z-spider"
            )

        output_spiders_list.append(n)
        if graph.edge_type(graph.edge(b, n)) == EdgeType.HADAMARD:
            output_boundary_h.append((n, b))

    input_spiders = tuple(input_spiders_list)
    output_spiders = tuple(output_spiders_list)

    if len(set(input_spiders)) != len(input_spiders):
        raise ValueError("Two non-passthrough input boundaries share one Z-spider")
    if len(set(output_spiders)) != len(output_spiders):
        raise ValueError("Two non-passthrough output boundaries share one Z-spider")

    internal_edges: set[Edge] = set()
    for raw_e in graph.edges():
        raw_u, raw_v = graph.edge_st(raw_e)
        u, v = int(raw_u), int(raw_v)

        if u in z_vertices and v in z_vertices:
            if graph.edge_type(raw_e) != EdgeType.HADAMARD:
                raise ValueError(
                    f"Internal edge ({u}, {v}) is not a Hadamard edge. "
                    "Convert the diagram to graph-like form first."
                )
            internal_edges.add(_norm_edge(u, v))

    missing_inputs = set(input_spiders) - z_vertices
    missing_outputs = set(output_spiders) - z_vertices
    if missing_inputs or missing_outputs:
        raise ValueError(
            f"Boundary extraction failed: missing inputs={missing_inputs}, "
            f"missing outputs={missing_outputs}"
        )

    return (
        z_vertices,
        internal_edges,
        input_spiders,
        output_spiders,
        tuple(input_boundary_h),
        tuple(output_boundary_h),
        tuple(ignored_direct_io),
    )


def _incident_remaining(remaining: set[Edge], v: Vertex) -> list[Edge]:
    return [e for e in remaining if v in e]


def _other(edge: Edge, v: Vertex) -> Vertex:
    u, w = edge
    if u == v:
        return w
    if w == v:
        return u
    raise ValueError(f"Vertex {v} is not incident to edge {edge}")


def _greedy_maximal_matching(
    graph: BaseGraph[Any, Any], edges: Iterable[Edge]
) -> list[Edge]:
    """Deterministic maximal matching used as one CZ layer."""

    chosen: list[Edge] = []
    used: set[Vertex] = set()
    for edge in sorted(edges, key=lambda e: _edge_key(graph, e)):
        u, v = edge
        if u not in used and v not in used:
            chosen.append(edge)
            used.add(u)
            used.add(v)
    return chosen


def _greedy_disjoint_moves(
    graph: BaseGraph[Any, Any], moves: Iterable[Edge]
) -> list[Edge]:
    """Choose source/target-disjoint H moves for one layer."""

    chosen: list[Edge] = []
    used: set[Vertex] = set()
    for move in sorted(moves, key=lambda e: _edge_key(graph, e)):
        u, v = move  # Here orientation is significant: u -> v.
        if u not in used and v not in used:
            chosen.append(move)
            used.add(u)
            used.add(v)
    return chosen


def extract_execution_order(
    graph: BaseGraph[Any, Any],
) -> ExecutionPlan:
    """Extract a greedy execution order while preserving spider phases.

    The function does not mutate ``graph``.

    Assumptions
    -----------
    * The graph is graph-like: internal vertices are Z-spiders and internal
      edges are Hadamard edges.
    * The entire graph is known in advance.
    * Spider phases do not affect this scheduling pass, but are preserved in
      ``ExecutionPlan.spider_phases``.
    * This routine schedules data-patch locations only. Ancilla routing and
      the physical implementation of CZ are outside its scope.
    """

    (
        vertices,
        remaining,
        input_spiders,
        output_spiders,
        input_boundary_h,
        output_boundary_h,
        ignored_direct_io,
    ) = _extract_problem(graph)

    outputs = set(output_spiders)

    # Preserve every exact PyZX phase for later stages. Compact reporting
    # separately keeps only exact S/T labels and omits zero-phase spiders.
    spider_phases = tuple(
        (v, graph.phase(v))
        for v in sorted(vertices, key=lambda x: _vertex_key(graph, x))
    )
    phase_gates = tuple(
        (v, label)
        for v, phase in spider_phases
        if (label := _phase_gate_label(phase)) is not None
    )
    state = {v: VertexState.INACTIVE for v in vertices}
    active: set[Vertex] = set()
    events: list[ScheduleEvent] = []

    # Inputs are active from the start. A spider can be both input and output.
    for v in input_spiders:
        state[v] = VertexState.ACTIVE
        active.add(v)

    if input_spiders:
        events.append(
            ScheduleEvent(
                kind="PREPARE_INPUTS",
                vertices=tuple(input_spiders),
                reason="Input patches",
                active_after=tuple(
                    sorted(active, key=lambda x: _vertex_key(graph, x))
                ),
            )
        )
    peak_patches = len(active)

    while remaining:
        progress = False

        # 1. Emit all currently executable ACTIVE--ACTIVE edges as CZ layers.
        while True:
            ready = [
                e for e in remaining if e[0] in active and e[1] in active
            ]
            if not ready:
                break

            layer = _greedy_maximal_matching(graph, ready)
            if not layer:
                raise RuntimeError("Internal error: nonempty ready set produced no CZ")

            for e in layer:
                remaining.remove(e)

            events.append(
                ScheduleEvent(
                    kind="CZ_LAYER",
                    edges=tuple(layer),
                    reason="Both endpoints are ACTIVE",
                    active_after=tuple(
                        sorted(active, key=lambda x: _vertex_key(graph, x))
                    ),
                )
            )
            progress = True

        # 2. Release completed non-output patches.
        releasable = [
            u
            for u in active
            if u not in outputs and not _incident_remaining(remaining, u)
        ]
        if releasable:
            releasable.sort(key=lambda x: _vertex_key(graph, x))
            for u in releasable:
                active.remove(u)
                state[u] = VertexState.CLOSED

            events.append(
                ScheduleEvent(
                    kind="RELEASE",
                    vertices=tuple(releasable),
                    reason="Residual degree is zero",
                    active_after=tuple(
                        sorted(active, key=lambda x: _vertex_key(graph, x))
                    ),
                )
            )
            progress = True

        # 3. Use the sole remaining edge of an ACTIVE non-output as H_MOVE.
        move_candidates: list[Edge] = []
        for u in active:
            if u in outputs:
                continue
            incident = _incident_remaining(remaining, u)
            if len(incident) != 1:
                continue
            v = _other(incident[0], u)
            if state[v] == VertexState.INACTIVE:
                move_candidates.append((u, v))

        moves = _greedy_disjoint_moves(graph, move_candidates)
        if moves:
            for u, v in moves:
                edge = _norm_edge(u, v)
                if edge not in remaining:
                    raise RuntimeError(f"H_MOVE edge {edge} is no longer available")
                remaining.remove(edge)
                active.remove(u)
                active.add(v)
                state[u] = VertexState.CLOSED
                state[v] = VertexState.ACTIVE

            events.append(
                ScheduleEvent(
                    kind="H_MOVE_LAYER",
                    edges=tuple(moves),  # oriented as source -> target
                    reason="Source has exactly one remaining incident edge",
                    active_after=tuple(
                        sorted(active, key=lambda x: _vertex_key(graph, x))
                    ),
                )
            )
            peak_patches = max(peak_patches, len(active))
            # New ACTIVE--ACTIVE edges may have appeared.
            continue

        # 4. If no deterministic action was possible in this pass, spawn one patch.
        if not progress:
            inactive = [v for v in vertices if state[v] == VertexState.INACTIVE]

            adjacent_candidates: list[Vertex] = []
            candidate_score: dict[Vertex, int] = {}
            for v in inactive:
                score = sum(
                    1
                    for e in _incident_remaining(remaining, v)
                    if _other(e, v) in active
                )
                if score > 0:
                    adjacent_candidates.append(v)
                    candidate_score[v] = score

            if adjacent_candidates:
                best_score = max(candidate_score.values())
                tied = [
                    v for v in adjacent_candidates if candidate_score[v] == best_score
                ]
                spawn = min(tied, key=lambda x: _vertex_key(graph, x))
                reason = (
                    f"Blocked; selected an INACTIVE vertex with {best_score} "
                    "remaining edge(s) to ACTIVE vertices"
                )
            else:
                # Start a disconnected, still-unprocessed component.
                endpoints = {
                    v
                    for e in remaining
                    for v in e
                    if state[v] == VertexState.INACTIVE
                }
                if not endpoints:
                    raise RuntimeError(
                        "Remaining edges exist, but no INACTIVE endpoint can be spawned"
                    )
                spawn = min(endpoints, key=lambda x: _vertex_key(graph, x))
                reason = "Blocked; started a disconnected remaining component"

            state[spawn] = VertexState.ACTIVE
            active.add(spawn)
            peak_patches = max(peak_patches, len(active))
            events.append(
                ScheduleEvent(
                    kind="SPAWN_PLUS",
                    vertices=(spawn,),
                    reason=reason,
                    active_after=tuple(
                        sorted(active, key=lambda x: _vertex_key(graph, x))
                    ),
                )
            )

    # Ensure every output spider exists as a final patch, including isolated outputs.
    missing_outputs = [v for v in output_spiders if state[v] == VertexState.INACTIVE]
    for v in missing_outputs:
        state[v] = VertexState.ACTIVE
        active.add(v)
        peak_patches = max(peak_patches, len(active))
        events.append(
            ScheduleEvent(
                kind="SPAWN_OUTPUT",
                vertices=(v,),
                reason="Output spider was never activated by an internal edge",
                active_after=tuple(
                    sorted(active, key=lambda x: _vertex_key(graph, x))
                ),
            )
        )

    # Release any completed non-output patches that remain after the last edge.
    final_releasable = sorted(
        [u for u in active if u not in outputs],
        key=lambda x: _vertex_key(graph, x),
    )
    if final_releasable:
        for u in final_releasable:
            active.remove(u)
            state[u] = VertexState.CLOSED
        events.append(
            ScheduleEvent(
                kind="RELEASE",
                vertices=tuple(final_releasable),
                reason="Final cleanup",
                active_after=tuple(
                    sorted(active, key=lambda x: _vertex_key(graph, x))
                ),
            )
        )

    if not outputs.issubset(active):
        raise RuntimeError(
            f"Scheduling ended without all outputs active: missing {outputs - active}"
        )

    return ExecutionPlan(
        events=tuple(events),
        peak_patches=peak_patches,
        input_spiders=input_spiders,
        output_spiders=output_spiders,
        input_boundary_h=input_boundary_h,
        output_boundary_h=output_boundary_h,
        ignored_direct_io=ignored_direct_io,
        spider_phases=spider_phases,
        phase_gates=phase_gates,
        final_active=tuple(sorted(active, key=lambda x: _vertex_key(graph, x))),
    )


def format_execution_plan(
    plan: ExecutionPlan,
    labels: Mapping[Vertex, str] | None = None,
    show_ignored_direct_io: bool = False,
    show_phases: bool = False,
) -> str:
    """Return a compact, slide-friendly text representation."""

    labels = labels or {}

    def name(v: Vertex) -> str:
        return labels.get(v, str(v))

    lines: list[str] = []
    order = 1
    for event in plan.events:
        if event.kind == "PREPARE_INPUTS":
            nodes = ", ".join(name(v) for v in event.vertices)
            lines.append(f"INIT   {{{nodes}}}")
        elif event.kind == "CZ_LAYER":
            for u, v in event.edges:
                lines.append(f"{order:>3}    CZ({name(u)}, {name(v)})")
                order += 1
        elif event.kind == "H_MOVE_LAYER":
            for u, v in event.edges:
                lines.append(f"{order:>3}    MOVE({name(u)} -> {name(v)})  [H]")
                order += 1
        elif event.kind in {"SPAWN_PLUS", "SPAWN_OUTPUT"}:
            lines.append(f"       PREPARE_PLUS({name(event.vertices[0])})")
        elif event.kind == "RELEASE":
            nodes = ", ".join(name(v) for v in event.vertices)
            lines.append(f"       RELEASE({nodes})")

    lines.append(f"PEAK DATA PATCHES: {plan.peak_patches}")
    lines.append(
        "FINAL ACTIVE OUTPUTS: {"
        + ", ".join(name(v) for v in plan.final_active)
        + "}"
    )
    if plan.input_boundary_h:
        lines.append(
            "INPUT BOUNDARY H: "
            + ", ".join(f"{name(z)}" for _, z in plan.input_boundary_h)
        )
    if plan.output_boundary_h:
        lines.append(
            "OUTPUT BOUNDARY H: "
            + ", ".join(f"{name(z)}" for z, _ in plan.output_boundary_h)
        )
    if show_phases and plan.phase_gates:
        lines.append(
            "PHASE GATES: "
            + ", ".join(f"{name(v)}={gate}" for v, gate in plan.phase_gates)
        )
    if show_ignored_direct_io and plan.ignored_direct_io:
        def direct_io_text(item: tuple[Vertex, Vertex, EdgeType]) -> str:
            inp, out, edge_type = item
            suffix = " [H]" if edge_type == EdgeType.HADAMARD else ""
            return f"{name(inp)}->{name(out)}{suffix}"

        lines.append(
            "IGNORED DIRECT I/O: "
            + ", ".join(direct_io_text(item) for item in plan.ignored_direct_io)
        )
    return "\n".join(lines)