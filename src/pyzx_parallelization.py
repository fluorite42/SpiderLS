"""Parallelize target code into one-time-unit Pauli measurements.

This module consumes the ``TargetProgram`` produced by ``pyzx_target_code.py``
and lowers/parallelizes it before geometric routing.

Model
-----
* ``CZ* {leaves} center`` and ordinary ``CZ`` become a two-measurement gadget::

      M_{Z...ZX}(leaves, ancilla) -> M_ZZ(ancilla, center)

* ``S q`` becomes ``M_ZZ(q, ancilla) -> M_Y(ancilla)``.
* ``T q`` uses externally supplied magic state and contributes only
  ``M_ZZ(q, magic)`` to this schedule.
* ``H q`` is a zero-time, patch-local barrier. It swaps the physical X/Z
  boundary interpretation for later measurements on that data patch.
* A gadget may cross an H barrier when the patch receiving H no longer
  participates in the gadget's remaining measurements. Only the micro-
  measurement dependencies and the per-patch H dependencies are enforced.
* Every square patch exposes two physical X boundaries and two physical Z
  boundaries by default. Up to that many measurements may touch a patch in one
  time unit.
* Each internal ancilla column (qA, qB, ...) represents one persistent ancilla
  patch. A two-stage gadget keeps the same column until its final stage ends.

The scheduler is deterministic and greedy. It is intended to produce a valid,
compact schedule, not a globally optimal one. The input is duck-typed, so this
module does not import PyZX.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import inf
from typing import Any, Iterable, Mapping, Sequence

Patch = int
NodeId = int
GadgetId = int

__version__ = "0.1.0"


class ParallelizationError(RuntimeError):
    """Raised when target code is inconsistent or cannot be scheduled."""


@dataclass(frozen=True)
class BoundaryUse:
    """One physical data-patch boundary consumed during one time unit."""

    patch: Patch
    boundary: str  # "X" or "Z"
    logical_pauli: str


@dataclass(frozen=True)
class ScheduledMeasurement:
    """One one-time-unit measurement placed in the parallel schedule."""

    measurement_id: int
    time: int
    gadget_id: GadgetId
    target_instruction: int
    stage: int
    stages: int
    paulis: tuple[str, ...]
    operands: tuple[str, ...]
    ancilla_column: int | None
    boundary_uses: tuple[BoundaryUse, ...]
    exact_phase: Any | None = None
    note: str = ""
    # Original micro-operation DAG metadata.  Defaults keep manually
    # constructed/legacy schedules source-compatible.
    dag_node_id: NodeId | None = None
    dependency_node_ids: tuple[NodeId, ...] = ()

    @property
    def label(self) -> str:
        return f"M_{''.join(self.paulis)} " + " ".join(self.operands)


@dataclass(frozen=True)
class ZeroTimeEvent:
    """A zero-time event occurring after a time slot (0 means before slot 1)."""

    after_time: int
    kind: str
    patch: Patch
    target_instruction: int
    vertices: tuple[int, ...] = ()
    note: str = ""
    # Original micro-operation DAG metadata.  Unlike ``after_time``, this
    # preserves causal identity/order when routing source layers are mixed.
    dag_node_id: NodeId | None = None
    dependency_node_ids: tuple[NodeId, ...] = ()


@dataclass(frozen=True)
class TimeSlot:
    """Measurements executed during one time unit."""

    time: int
    # Internal ancilla column -> measurement. Each column appears at most once.
    columns: tuple[tuple[int, ScheduledMeasurement], ...]
    # Measurements routed to external resources, currently T-state injections.
    external: tuple[ScheduledMeasurement, ...] = ()

    @property
    def measurements(self) -> tuple[ScheduledMeasurement, ...]:
        return tuple(m for _, m in self.columns) + self.external


@dataclass(frozen=True)
class ParallelSchedule:
    """Result of :func:`parallelize_target_program`."""

    slots: tuple[TimeSlot, ...]
    zero_time_events: tuple[ZeroTimeEvent, ...]
    ancilla_count: int
    z_boundary_capacity: int
    x_boundary_capacity: int
    max_ancillas: int | None
    source_peak_data_patches: int

    @property
    def makespan(self) -> int:
        return len(self.slots)

    @property
    def h_barriers(self) -> tuple[ZeroTimeEvent, ...]:
        return tuple(e for e in self.zero_time_events if e.kind.startswith("H"))


@dataclass(frozen=True)
class _Term:
    pauli: str
    resource: str  # "data", "ancilla", or "magic"
    value: int | None = None


@dataclass(frozen=True)
class _MeasurementTemplate:
    gadget_id: GadgetId
    target_instruction: int
    stage: int
    stages: int
    terms: tuple[_Term, ...]
    boundary_uses: tuple[BoundaryUse, ...]
    exact_phase: Any | None = None
    note: str = ""

    @property
    def needs_internal_ancilla(self) -> bool:
        return any(t.resource == "ancilla" for t in self.terms)


@dataclass(frozen=True)
class _ZeroTemplate:
    kind: str
    patch: Patch
    target_instruction: int
    vertices: tuple[int, ...] = ()
    note: str = ""


@dataclass
class _Node:
    node_id: NodeId
    kind: str  # "MEASURE" or "ZERO"
    deps: set[NodeId] = field(default_factory=set)
    succ: set[NodeId] = field(default_factory=set)
    measurement: _MeasurementTemplate | None = None
    zero: _ZeroTemplate | None = None


@dataclass
class _PatchBuildState:
    active: bool = False
    orientation: int = 0  # 0: logical Z->physical Z; 1: logical Z->physical X
    epoch_gate: NodeId | None = None
    epoch_measurements: set[NodeId] = field(default_factory=set)
    last_lifecycle: NodeId | None = None


def _physical_boundary(logical_pauli: str, h_parity: int) -> str:
    if logical_pauli == "Z":
        return "X" if h_parity & 1 else "Z"
    if logical_pauli == "X":
        return "Z" if h_parity & 1 else "X"
    raise ParallelizationError(
        f"Data Pauli {logical_pauli!r} has no X/Z boundary mapping"
    )


def _ancilla_name(column: int) -> str:
    """Return qA, qB, ..., qZ, qAA, qAB, ..."""

    if column < 0:
        raise ValueError("Ancilla column must be non-negative")
    n = column + 1
    letters: list[str] = []
    while n:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "q" + "".join(reversed(letters))


def _data_name(patch: Patch) -> str:
    return f"q{patch}"


def _magic_name(index: int) -> str:
    return f"qM{index}"


def _next_h_positions(instructions: Sequence[Any]) -> list[dict[Patch, int]]:
    """For each instruction index, record the next H position for each patch."""

    snapshots: list[dict[Patch, int]] = [dict() for _ in instructions]
    next_h: dict[Patch, int] = {}
    for i in range(len(instructions) - 1, -1, -1):
        snapshots[i] = dict(next_h)
        ins = instructions[i]
        if getattr(ins, "kind", "") == "H":
            patches = tuple(getattr(ins, "patches", ()))
            if len(patches) != 1:
                raise ParallelizationError("H instruction must reference one patch")
            next_h[int(patches[0])] = i
    return snapshots


class _DAGBuilder:
    def __init__(
        self,
        program: Any,
        *,
        cz_orientation: str,
        include_boundary_h: bool,
    ) -> None:
        self.program = program
        self.instructions = tuple(getattr(program, "instructions", ()))
        self.cz_orientation = cz_orientation
        self.include_boundary_h = include_boundary_h
        self.nodes: dict[NodeId, _Node] = {}
        self.patch_state: dict[Patch, _PatchBuildState] = {}
        self.next_node_id = 0
        self.next_gadget_id = 0
        self.next_magic_id = 0
        self.next_h = _next_h_positions(self.instructions)

    def _state(self, patch: Patch) -> _PatchBuildState:
        return self.patch_state.setdefault(patch, _PatchBuildState())

    def _add_measurement(
        self,
        template: _MeasurementTemplate,
        deps: Iterable[NodeId] = (),
    ) -> NodeId:
        node_id = self.next_node_id
        self.next_node_id += 1
        self.nodes[node_id] = _Node(
            node_id=node_id,
            kind="MEASURE",
            deps=set(deps),
            measurement=template,
        )
        return node_id

    def _add_zero(
        self,
        template: _ZeroTemplate,
        deps: Iterable[NodeId] = (),
    ) -> NodeId:
        node_id = self.next_node_id
        self.next_node_id += 1
        self.nodes[node_id] = _Node(
            node_id=node_id,
            kind="ZERO",
            deps=set(deps),
            zero=template,
        )
        return node_id

    def _ensure_active(self, patch: Patch, target_index: int) -> _PatchBuildState:
        state = self._state(patch)
        if not state.active:
            raise ParallelizationError(
                f"Target instruction {target_index + 1} uses inactive patch q{patch}"
            )
        return state

    def _epoch_deps(self, patches: Iterable[Patch], target_index: int) -> set[NodeId]:
        deps: set[NodeId] = set()
        for patch in patches:
            state = self._ensure_active(patch, target_index)
            if state.epoch_gate is not None:
                deps.add(state.epoch_gate)
        return deps

    def _register_data_touch(self, node_id: NodeId, patches: Iterable[Patch]) -> None:
        for patch in patches:
            self._state(patch).epoch_measurements.add(node_id)

    def _boundary_uses(
        self,
        data_terms: Iterable[tuple[Patch, str]],
        target_index: int,
    ) -> tuple[BoundaryUse, ...]:
        uses: list[BoundaryUse] = []
        seen: set[Patch] = set()
        for patch, pauli in data_terms:
            if patch in seen:
                raise ParallelizationError(
                    f"Instruction {target_index + 1} contains patch q{patch} twice"
                )
            seen.add(patch)
            state = self._ensure_active(patch, target_index)
            uses.append(
                BoundaryUse(
                    patch=patch,
                    boundary=_physical_boundary(pauli, state.orientation),
                    logical_pauli=pauli,
                )
            )
        return tuple(uses)

    def _prepare_patch(
        self,
        patch: Patch,
        target_index: int,
        *,
        kind: str,
        vertices: tuple[int, ...],
    ) -> None:
        state = self._state(patch)
        if state.active:
            raise ParallelizationError(f"Cannot prepare already-active patch q{patch}")
        deps = {state.last_lifecycle} if state.last_lifecycle is not None else set()
        node = self._add_zero(
            _ZeroTemplate(
                kind=kind,
                patch=patch,
                target_instruction=target_index,
                vertices=vertices,
            ),
            deps,
        )
        state.active = True
        state.orientation = 0
        state.epoch_gate = node
        state.epoch_measurements.clear()
        state.last_lifecycle = node

    def _h_patch(
        self,
        patch: Patch,
        target_index: int,
        *,
        kind: str = "H",
        vertices: tuple[int, ...] = (),
        note: str = "",
    ) -> None:
        state = self._ensure_active(patch, target_index)
        deps = set(state.epoch_measurements)
        if state.epoch_gate is not None:
            deps.add(state.epoch_gate)
        node = self._add_zero(
            _ZeroTemplate(
                kind=kind,
                patch=patch,
                target_instruction=target_index,
                vertices=vertices,
                note=note,
            ),
            deps,
        )
        state.orientation ^= 1
        state.epoch_gate = node
        state.epoch_measurements.clear()

    def _release_patch(
        self,
        patch: Patch,
        target_index: int,
        vertices: tuple[int, ...],
    ) -> None:
        state = self._ensure_active(patch, target_index)
        deps = set(state.epoch_measurements)
        if state.epoch_gate is not None:
            deps.add(state.epoch_gate)
        node = self._add_zero(
            _ZeroTemplate(
                kind="RELEASE",
                patch=patch,
                target_instruction=target_index,
                vertices=vertices,
            ),
            deps,
        )
        state.active = False
        state.orientation = 0
        state.epoch_gate = None
        state.epoch_measurements.clear()
        state.last_lifecycle = node

    def _choose_cz_leaf_center(
        self, p0: Patch, p1: Patch, target_index: int
    ) -> tuple[Patch, Patch]:
        if self.cz_orientation == "first_as_leaf":
            return p0, p1
        if self.cz_orientation == "second_as_leaf":
            return p1, p0
        if self.cz_orientation != "next_h":
            raise ValueError(
                "cz_orientation must be 'next_h', 'first_as_leaf', or "
                "'second_as_leaf'"
            )

        positions = self.next_h[target_index]
        h0 = positions.get(p0, inf)
        h1 = positions.get(p1, inf)
        if h0 < h1:
            return p0, p1
        if h1 < h0:
            return p1, p0
        return (p0, p1) if p0 <= p1 else (p1, p0)

    def _add_cz_gadget(
        self,
        leaves: tuple[Patch, ...],
        center: Patch,
        target_index: int,
        *,
        vertices: tuple[int, ...],
        note: str,
    ) -> None:
        if not leaves:
            raise ParallelizationError("CZ gadget requires at least one leaf")
        all_data = leaves + (center,)
        if len(set(all_data)) != len(all_data):
            raise ParallelizationError(
                f"CZ gadget at instruction {target_index + 1} repeats a data patch"
            )

        gadget = self.next_gadget_id
        self.next_gadget_id += 1

        leaf_terms = tuple(_Term("Z", "data", p) for p in leaves)
        stage1_uses = self._boundary_uses(
            ((p, "Z") for p in leaves), target_index
        )
        stage1 = self._add_measurement(
            _MeasurementTemplate(
                gadget_id=gadget,
                target_instruction=target_index,
                stage=1,
                stages=2,
                terms=leaf_terms + (_Term("X", "ancilla"),),
                boundary_uses=stage1_uses,
                note=note,
            ),
            self._epoch_deps(leaves, target_index),
        )
        self._register_data_touch(stage1, leaves)

        stage2_uses = self._boundary_uses(((center, "Z"),), target_index)
        stage2_deps = self._epoch_deps((center,), target_index)
        stage2_deps.add(stage1)
        stage2 = self._add_measurement(
            _MeasurementTemplate(
                gadget_id=gadget,
                target_instruction=target_index,
                stage=2,
                stages=2,
                terms=(_Term("Z", "ancilla"), _Term("Z", "data", center)),
                boundary_uses=stage2_uses,
                note=note,
            ),
            stage2_deps,
        )
        self._register_data_touch(stage2, (center,))

    def _add_s_gadget(self, patch: Patch, target_index: int, ins: Any) -> None:
        gadget = self.next_gadget_id
        self.next_gadget_id += 1
        stage1_uses = self._boundary_uses(((patch, "Z"),), target_index)
        stage1 = self._add_measurement(
            _MeasurementTemplate(
                gadget_id=gadget,
                target_instruction=target_index,
                stage=1,
                stages=2,
                terms=(_Term("Z", "data", patch), _Term("Z", "ancilla")),
                boundary_uses=stage1_uses,
                exact_phase=getattr(ins, "exact_phase", None),
                note="S-family phase",
            ),
            self._epoch_deps((patch,), target_index),
        )
        self._register_data_touch(stage1, (patch,))

        self._add_measurement(
            _MeasurementTemplate(
                gadget_id=gadget,
                target_instruction=target_index,
                stage=2,
                stages=2,
                terms=(_Term("Y", "ancilla"),),
                boundary_uses=(),
                exact_phase=getattr(ins, "exact_phase", None),
                note="S-family ancilla Y measurement",
            ),
            (stage1,),
        )

    def _add_t_measurement(self, patch: Patch, target_index: int, ins: Any) -> None:
        gadget = self.next_gadget_id
        self.next_gadget_id += 1
        magic = self.next_magic_id
        self.next_magic_id += 1
        uses = self._boundary_uses(((patch, "Z"),), target_index)
        node = self._add_measurement(
            _MeasurementTemplate(
                gadget_id=gadget,
                target_instruction=target_index,
                stage=1,
                stages=1,
                terms=(_Term("Z", "data", patch), _Term("Z", "magic", magic)),
                boundary_uses=uses,
                exact_phase=getattr(ins, "exact_phase", None),
                note="External magic-state injection",
            ),
            self._epoch_deps((patch,), target_index),
        )
        self._register_data_touch(node, (patch,))

    def build(self) -> dict[NodeId, _Node]:
        saw_input_prepare = False
        input_h_spiders = {
            int(spider)
            for _, spider in tuple(getattr(self.program, "input_boundary_h", ()))
        }

        for index, ins in enumerate(self.instructions):
            kind = str(getattr(ins, "kind", ""))
            patches = tuple(int(p) for p in getattr(ins, "patches", ()))
            vertices = tuple(int(v) for v in getattr(ins, "vertices", ()))

            if kind == "PREPARE_INPUTS":
                saw_input_prepare = True
                for pos, patch in enumerate(patches):
                    vertex_tuple = (vertices[pos],) if pos < len(vertices) else ()
                    self._prepare_patch(
                        patch,
                        index,
                        kind="PREPARE_INPUT",
                        vertices=vertex_tuple,
                    )
                    if (
                        self.include_boundary_h
                        and vertex_tuple
                        and vertex_tuple[0] in input_h_spiders
                    ):
                        self._h_patch(
                            patch,
                            index,
                            kind="H_INPUT",
                            vertices=vertex_tuple,
                            note="Input-boundary Hadamard",
                        )

            elif kind == "PREPARE_PLUS":
                if len(patches) != 1:
                    raise ParallelizationError("PREPARE_PLUS must use one patch")
                self._prepare_patch(
                    patches[0],
                    index,
                    kind="PREPARE_PLUS",
                    vertices=vertices,
                )

            elif kind == "RELEASE":
                if len(patches) != 1:
                    raise ParallelizationError("RELEASE must use one patch")
                self._release_patch(patches[0], index, vertices)

            elif kind == "H":
                if len(patches) != 1:
                    raise ParallelizationError("H must use one patch")
                self._h_patch(
                    patches[0],
                    index,
                    kind="H",
                    vertices=vertices,
                    note=getattr(ins, "note", ""),
                )

            elif kind == "CZ_STAR":
                if len(patches) < 3:
                    raise ParallelizationError(
                        "CZ_STAR must have at least two leaves and one center"
                    )
                self._add_cz_gadget(
                    patches[:-1],
                    patches[-1],
                    index,
                    vertices=vertices,
                    note="CZ*",
                )

            elif kind == "CZ":
                if len(patches) != 2:
                    raise ParallelizationError("CZ must use two patches")
                leaf, center = self._choose_cz_leaf_center(
                    patches[0], patches[1], index
                )
                self._add_cz_gadget(
                    (leaf,),
                    center,
                    index,
                    vertices=vertices,
                    note="CZ",
                )

            elif kind == "S":
                if len(patches) != 1:
                    raise ParallelizationError("S must use one patch")
                self._add_s_gadget(patches[0], index, ins)

            elif kind == "T":
                if len(patches) != 1:
                    raise ParallelizationError("T must use one patch")
                self._add_t_measurement(patches[0], index, ins)

            else:
                raise ParallelizationError(
                    f"Unsupported target instruction kind {kind!r} at position {index + 1}"
                )

        # Compatibility fallback for target programs that omit PREPARE_INPUTS.
        if not saw_input_prepare and getattr(self.program, "initial_patch_map", ()):
            raise ParallelizationError(
                "TargetProgram has initial_patch_map but no PREPARE_INPUTS instruction"
            )

        if self.include_boundary_h:
            final_by_vertex = {
                int(vertex): int(patch)
                for vertex, patch in tuple(getattr(self.program, "final_patch_map", ()))
            }
            for spider, boundary in tuple(
                getattr(self.program, "output_boundary_h", ())
            ):
                spider = int(spider)
                if spider not in final_by_vertex:
                    continue
                patch = final_by_vertex[spider]
                self._h_patch(
                    patch,
                    len(self.instructions),
                    kind="H_OUTPUT",
                    vertices=(spider, int(boundary)),
                    note="Output-boundary Hadamard",
                )

        # Populate successor lists and verify references.
        for node in self.nodes.values():
            for dep in node.deps:
                if dep not in self.nodes:
                    raise ParallelizationError(
                        f"Node {node.node_id} depends on unknown node {dep}"
                    )
                self.nodes[dep].succ.add(node.node_id)

        return self.nodes


def _critical_lengths(nodes: Mapping[NodeId, _Node]) -> dict[NodeId, int]:
    """Longest remaining measurement count from each DAG node."""

    indegree = {n: len(node.deps) for n, node in nodes.items()}
    ready = sorted(n for n, d in indegree.items() if d == 0)
    topo: list[NodeId] = []
    while ready:
        n = ready.pop(0)
        topo.append(n)
        for s in sorted(nodes[n].succ):
            indegree[s] -= 1
            if indegree[s] == 0:
                ready.append(s)
                ready.sort()
    if len(topo) != len(nodes):
        raise ParallelizationError("Micro-operation dependency graph contains a cycle")

    length: dict[NodeId, int] = {}
    for n in reversed(topo):
        own = 1 if nodes[n].kind == "MEASURE" else 0
        length[n] = own + max((length[s] for s in nodes[n].succ), default=0)
    return length


def _render_measurement(
    node_id: NodeId,
    template: _MeasurementTemplate,
    *,
    time: int,
    column: int | None,
    dependency_node_ids: Iterable[NodeId] = (),
) -> ScheduledMeasurement:
    paulis: list[str] = []
    operands: list[str] = []
    for term in template.terms:
        paulis.append(term.pauli)
        if term.resource == "data":
            if term.value is None:
                raise ParallelizationError("Data term lacks patch ID")
            operands.append(_data_name(int(term.value)))
        elif term.resource == "ancilla":
            if column is None:
                raise ParallelizationError("Internal-ancilla term lacks column")
            operands.append(_ancilla_name(column))
        elif term.resource == "magic":
            if term.value is None:
                raise ParallelizationError("Magic term lacks external ID")
            operands.append(_magic_name(int(term.value)))
        else:
            raise ParallelizationError(f"Unknown term resource {term.resource!r}")

    return ScheduledMeasurement(
        measurement_id=node_id,
        time=time,
        gadget_id=template.gadget_id,
        target_instruction=template.target_instruction,
        stage=template.stage,
        stages=template.stages,
        paulis=tuple(paulis),
        operands=tuple(operands),
        ancilla_column=column,
        boundary_uses=template.boundary_uses,
        exact_phase=template.exact_phase,
        note=template.note,
        dag_node_id=node_id,
        dependency_node_ids=tuple(sorted(dependency_node_ids)),
    )


def parallelize_target_program(
    program: Any,
    *,
    z_boundary_capacity: int = 2,
    x_boundary_capacity: int = 2,
    max_ancillas: int | None = None,
    cz_orientation: str = "next_h",
    include_boundary_h: bool = False,
) -> ParallelSchedule:
    """Lower and greedily parallelize a target program.

    Parameters
    ----------
    program:
        ``TargetProgram`` returned by ``generate_target_code``.
    z_boundary_capacity, x_boundary_capacity:
        Maximum number of simultaneous physical boundary contacts of each type
        on one data patch. The square-patch model uses 2 and 2.
    max_ancillas:
        Optional limit on internal ancilla columns. ``None`` dynamically creates
        as many columns as the greedy schedule needs.
    cz_orientation:
        Direction heuristic for ordinary symmetric CZ instructions.
        ``"next_h"`` makes the endpoint with the nearer upcoming H the leaf,
        allowing that patch to cross the barrier after stage 1. Other choices
        are ``"first_as_leaf"`` and ``"second_as_leaf"``.
    include_boundary_h:
        Also materialize input/output boundary-H metadata as zero-time barriers.
        Internal H instructions are always included.
    """

    if z_boundary_capacity < 1 or x_boundary_capacity < 1:
        raise ValueError("Boundary capacities must be positive")
    if max_ancillas is not None and max_ancillas < 1:
        raise ValueError("max_ancillas must be positive or None")

    nodes = _DAGBuilder(
        program,
        cz_orientation=cz_orientation,
        include_boundary_h=include_boundary_h,
    ).build()
    critical = _critical_lengths(nodes)

    done: set[NodeId] = set()
    time = 0
    slots: list[TimeSlot] = []
    zero_events: list[ZeroTimeEvent] = []

    # A column remains owned by a gadget between its stages.
    gadget_column: dict[GadgetId, int] = {}
    column_owner: dict[int, GadgetId] = {}
    next_column = 0

    def drain_zero_nodes() -> None:
        while True:
            ready_zero = [
                n
                for n, node in nodes.items()
                if n not in done
                and node.kind == "ZERO"
                and node.deps.issubset(done)
            ]
            if not ready_zero:
                return
            ready_zero.sort(
                key=lambda n: (
                    nodes[n].zero.target_instruction if nodes[n].zero else -1,
                    n,
                )
            )
            for n in ready_zero:
                z = nodes[n].zero
                if z is None:
                    raise ParallelizationError("ZERO node lacks template")
                done.add(n)
                zero_events.append(
                    ZeroTimeEvent(
                        after_time=time,
                        kind=z.kind,
                        patch=z.patch,
                        target_instruction=z.target_instruction,
                        vertices=z.vertices,
                        note=z.note,
                        dag_node_id=n,
                        dependency_node_ids=tuple(sorted(nodes[n].deps)),
                    )
                )

    while len(done) < len(nodes):
        drain_zero_nodes()
        if len(done) == len(nodes):
            break

        ready_measurements = [
            n
            for n, node in nodes.items()
            if n not in done
            and node.kind == "MEASURE"
            and node.deps.issubset(done)
        ]
        if not ready_measurements:
            unresolved = sorted(set(nodes) - done)
            raise ParallelizationError(
                "No ready measurement or zero-time event; unresolved nodes: "
                + ", ".join(map(str, unresolved[:20]))
            )

        def candidate_key(n: NodeId) -> tuple[int, int, int, int]:
            m = nodes[n].measurement
            if m is None:
                return (9, 0, 0, n)
            # Finish occupied ancillas first, then external one-stage operations,
            # then start new internal gadgets. Critical path breaks ties.
            if m.needs_internal_ancilla and m.stage == m.stages:
                group = 0
            elif not m.needs_internal_ancilla:
                group = 1
            else:
                group = 2
            return (group, -critical[n], m.target_instruction, n)

        ready_measurements.sort(key=candidate_key)

        usage: dict[Patch, dict[str, int]] = {}
        selected: list[tuple[NodeId, int | None]] = []
        used_columns: set[int] = set()

        for n in ready_measurements:
            m = nodes[n].measurement
            if m is None:
                raise ParallelizationError("MEASURE node lacks template")

            # Check data-patch boundary capacity first.
            fits = True
            for use in m.boundary_uses:
                current = usage.setdefault(use.patch, {"X": 0, "Z": 0})
                limit = (
                    x_boundary_capacity
                    if use.boundary == "X"
                    else z_boundary_capacity
                )
                if current[use.boundary] + 1 > limit:
                    fits = False
                    break
            if not fits:
                continue

            column: int | None = None
            create_new = False
            if m.needs_internal_ancilla:
                if m.gadget_id in gadget_column:
                    column = gadget_column[m.gadget_id]
                    if column in used_columns:
                        continue
                else:
                    free_existing = [
                        c
                        for c in range(next_column)
                        if c not in column_owner and c not in used_columns
                    ]
                    if free_existing:
                        column = min(free_existing)
                    elif max_ancillas is None or next_column < max_ancillas:
                        column = next_column
                        create_new = True
                    else:
                        continue

            # Commit selection and resource use.
            if create_new:
                next_column += 1
            if column is not None:
                used_columns.add(column)
                if m.gadget_id not in gadget_column:
                    gadget_column[m.gadget_id] = column
                    column_owner[column] = m.gadget_id

            for use in m.boundary_uses:
                usage[use.patch][use.boundary] += 1
            selected.append((n, column))

        if not selected:
            raise ParallelizationError(
                "Ready measurements exist, but none fit the configured boundary/"
                "ancilla resources"
            )

        time += 1
        column_entries: list[tuple[int, ScheduledMeasurement]] = []
        external_entries: list[ScheduledMeasurement] = []
        finish_gadgets: set[GadgetId] = set()

        for n, column in selected:
            m = nodes[n].measurement
            if m is None:
                raise ParallelizationError("Selected node lacks measurement")
            scheduled = _render_measurement(
                n,
                m,
                time=time,
                column=column,
                dependency_node_ids=nodes[n].deps,
            )
            if column is None:
                external_entries.append(scheduled)
            else:
                column_entries.append((column, scheduled))
            done.add(n)
            if m.needs_internal_ancilla and m.stage == m.stages:
                finish_gadgets.add(m.gadget_id)

        # Columns become reusable only after the current time unit finishes.
        for gadget in finish_gadgets:
            column = gadget_column.pop(gadget)
            owner = column_owner.pop(column, None)
            if owner != gadget:
                raise ParallelizationError("Ancilla column ownership is inconsistent")

        slots.append(
            TimeSlot(
                time=time,
                columns=tuple(sorted(column_entries, key=lambda item: item[0])),
                external=tuple(
                    sorted(
                        external_entries,
                        key=lambda m: (m.target_instruction, m.measurement_id),
                    )
                ),
            )
        )

    # Drain final H/output/release markers that become ready after the last slot.
    drain_zero_nodes()
    if len(done) != len(nodes):
        raise ParallelizationError("Scheduler terminated with unfinished DAG nodes")

    zero_events.sort(
        key=lambda e: (e.after_time, e.target_instruction, e.patch, e.kind)
    )
    return ParallelSchedule(
        slots=tuple(slots),
        zero_time_events=tuple(zero_events),
        ancilla_count=next_column,
        z_boundary_capacity=z_boundary_capacity,
        x_boundary_capacity=x_boundary_capacity,
        max_ancillas=max_ancillas,
        source_peak_data_patches=int(getattr(program, "peak_patches", 0)),
    )


def format_parallel_schedule(
    schedule: ParallelSchedule,
    *,
    show_lifecycle: bool = False,
    show_boundary_usage: bool = False,
    show_empty_columns: bool = True,
) -> str:
    """Return a compact row/column representation of the schedule."""

    lines: list[str] = []
    events_by_time: dict[int, list[ZeroTimeEvent]] = {}
    for event in schedule.zero_time_events:
        events_by_time.setdefault(event.after_time, []).append(event)

    def event_text(events: Iterable[ZeroTimeEvent]) -> str | None:
        texts: list[str] = []
        for e in events:
            if e.kind.startswith("H"):
                texts.append(f"{e.kind} {_data_name(e.patch)}")
            elif show_lifecycle:
                texts.append(f"{e.kind} {_data_name(e.patch)}")
        return " | ".join(texts) if texts else None

    initial = event_text(events_by_time.get(0, ()))
    if initial:
        lines.append(f"      --- {initial} ---")

    width = max(1, schedule.ancilla_count)
    for slot in schedule.slots:
        by_column = {c: m for c, m in slot.columns}
        cells: list[str] = []
        columns = range(width) if show_empty_columns else sorted(by_column)
        for c in columns:
            if c in by_column:
                m = by_column[c]
                text = m.label
                if show_boundary_usage and m.boundary_uses:
                    uses = ",".join(
                        f"q{u.patch}:{u.boundary}" for u in m.boundary_uses
                    )
                    text += f" [{uses}]"
                cells.append(f"{_ancilla_name(c)}: {text}")
            elif show_empty_columns:
                cells.append(f"{_ancilla_name(c)}: ·")

        for m in slot.external:
            text = m.label
            if show_boundary_usage and m.boundary_uses:
                uses = ",".join(
                    f"q{u.patch}:{u.boundary}" for u in m.boundary_uses
                )
                text += f" [{uses}]"
            cells.append(f"EXT: {text}")

        lines.append(f"t={slot.time:<3} " + " | ".join(cells))
        barrier = event_text(events_by_time.get(slot.time, ()))
        if barrier:
            lines.append(f"      --- {barrier} ---")

    lines.append(
        f"DEPTH={schedule.makespan}, INTERNAL_ANCILLAS={schedule.ancilla_count}, "
        f"DATA_PATCHES={schedule.source_peak_data_patches}"
    )
    return "\n".join(lines)


def _validate_dag_metadata(schedule: ParallelSchedule) -> None:
    """Validate optional, schedule-wide micro-operation DAG metadata."""

    measurements = [
        measurement
        for slot in schedule.slots
        for measurement in slot.measurements
    ]
    items: list[ScheduledMeasurement | ZeroTimeEvent] = [
        *measurements,
        *schedule.zero_time_events,
    ]
    identified = [item for item in items if item.dag_node_id is not None]

    if not identified:
        if any(item.dependency_node_ids for item in items):
            raise ParallelizationError(
                "Legacy schedules without DAG node IDs cannot declare "
                "dependency_node_ids"
            )
        return

    if len(identified) != len(items):
        raise ParallelizationError(
            "DAG metadata is incomplete: every measurement and zero-time "
            "event must have a dag_node_id"
        )

    node_ids = [item.dag_node_id for item in items]
    if len(node_ids) != len(set(node_ids)):
        raise ParallelizationError("DAG node IDs must be globally unique")

    for measurement in measurements:
        if measurement.measurement_id != measurement.dag_node_id:
            raise ParallelizationError(
                f"Measurement {measurement.measurement_id}: dag_node_id "
                f"{measurement.dag_node_id} does not match measurement_id"
            )

    known_ids = set(node_ids)
    dependencies: dict[NodeId, set[NodeId]] = {}
    successors: dict[NodeId, set[NodeId]] = {
        node_id: set() for node_id in known_ids
    }
    for item in items:
        node_id = item.dag_node_id
        if node_id is None:
            raise ParallelizationError(
                "DAG metadata completeness is inconsistent"
            )
        raw_dependencies = item.dependency_node_ids
        deps = set(raw_dependencies)
        if len(raw_dependencies) != len(deps):
            raise ParallelizationError(
                f"DAG node {node_id} repeats a dependency node ID"
            )
        if node_id in deps:
            raise ParallelizationError(
                f"DAG node {node_id} cannot depend on itself"
            )
        unknown = deps - known_ids
        if unknown:
            raise ParallelizationError(
                f"DAG node {node_id} depends on unknown node IDs: "
                + ", ".join(map(str, sorted(unknown)))
            )
        dependencies[node_id] = deps
        for dependency in deps:
            successors[dependency].add(node_id)

    indegree = {
        node_id: len(node_dependencies)
        for node_id, node_dependencies in dependencies.items()
    }
    ready = [
        node_id for node_id, degree in indegree.items() if degree == 0
    ]
    visited = 0
    while ready:
        node_id = ready.pop()
        visited += 1
        for successor in successors[node_id]:
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)

    if visited != len(items):
        cyclic = sorted(
            node_id for node_id, degree in indegree.items() if degree > 0
        )
        raise ParallelizationError(
            "Micro-operation DAG metadata contains a cycle involving node "
            "IDs: "
            + ", ".join(map(str, cyclic))
        )


def validate_parallel_schedule(schedule: ParallelSchedule) -> None:
    """Validate DAG metadata, columns, and data-boundary capacities."""

    _validate_dag_metadata(schedule)

    for slot in schedule.slots:
        columns = [c for c, _ in slot.columns]
        if len(columns) != len(set(columns)):
            raise ParallelizationError(f"Time {slot.time}: duplicate ancilla column")

        usage: dict[Patch, dict[str, int]] = {}
        for measurement in slot.measurements:
            for use in measurement.boundary_uses:
                counts = usage.setdefault(use.patch, {"X": 0, "Z": 0})
                counts[use.boundary] += 1

        for patch, counts in usage.items():
            if counts["Z"] > schedule.z_boundary_capacity:
                raise ParallelizationError(
                    f"Time {slot.time}: q{patch} uses {counts['Z']} Z boundaries"
                )
            if counts["X"] > schedule.x_boundary_capacity:
                raise ParallelizationError(
                    f"Time {slot.time}: q{patch} uses {counts['X']} X boundaries"
                )
