"""Place and route the Pauli schedule produced by ``pyzx_parallelization``.

Data patches are fixed in a near-square snake layout for the entire result.
Each ``gadget_id`` creates a distinct, lifetime-local ancilla patch whose
position and 0/90-degree orientation remain fixed until its final stage.

Patch orientation zero exposes Z on N/S and X on E/W; orientation 90 swaps
those faces.  Every measurement is connected with exact shortest-path A*
segments.  Measurements with three or more terminals use a greedy rectilinear
Steiner heuristic that repeatedly attaches the terminal nearest to the tree.
Nets in one physical layer are vertex-disjoint outside shared terminal patch
cubes.  At each physical-layer boundary, every dependency-ready measurement
whose logical source time has arrived is considered.  New ancillas try a
bounded batch of ranked positions, carrying the cursor into the next physical
layer when needed.  Positions are grouped by their best summed Manhattan
distance.  If every position tied at one distance fails to route in both
orientations, the measurement is deferred immediately.  A farther distance is
tried only after a current route succeeds but fails the lightweight future-face
guard; future routes are never attempted.

For schedules without magic-state operands, routing is identical to the original
``pyzx_routing_new`` policy.  When a magic-state operand is present, internal
ancillas first use precomputed parking sites that preserve a connected free-cell
routing backbone.  If that complete attempt fails, routing restarts from a clean
state with the original placement policy.  Magic-state operands remain external
resources whose nets terminate on the finite routing canvas perimeter, where
``pyzx_conversion`` adds the external T-state cap.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import heapq
import json
from math import ceil, sqrt
from pathlib import Path
import re
from typing import Any

Cell = tuple[int, int]
Edge = tuple[Cell, Cell]
PatchKey = tuple[str, int]

__version__ = "0.5.0"

_SIDE_VECTOR: dict[str, Cell] = {
    "N": (0, 1),
    "E": (1, 0),
    "S": (0, -1),
    "W": (-1, 0),
}
_OPPOSITE_SIDE: dict[str, str] = {
    "N": "S",
    "E": "W",
    "S": "N",
    "W": "E",
}
_BOUNDARY_SIDES: dict[str, tuple[str, str]] = {
    "Z": ("N", "S"),
    "X": ("E", "W"),
}
_DATA_RE = re.compile(r"q(?P<index>\d+)")
_MAGIC_RE = re.compile(r"qM(?P<index>\d+)")
_ANCILLA_RE = re.compile(r"q[A-Z]+")
_MISSING = object()


class RoutingError(RuntimeError):
    """Raised when no valid placement/route is found."""


class ScheduleAdapterError(ValueError):
    """Raised when a parallel schedule has an unsupported shape."""


@dataclass(frozen=True)
class BoundingBox:
    x_min: int
    x_max: int
    y_min: int
    y_max: int

    @property
    def width(self) -> int:
        return self.x_max - self.x_min + 1

    @property
    def height(self) -> int:
        return self.y_max - self.y_min + 1

    @property
    def area(self) -> int:
        return self.width * self.height

    def expanded(self, margin: int) -> "BoundingBox":
        if margin < 0:
            raise ValueError("margin must be non-negative")
        return BoundingBox(
            self.x_min - margin,
            self.x_max + margin,
            self.y_min - margin,
            self.y_max + margin,
        )

    def contains(self, cell: Cell) -> bool:
        return (
            self.x_min <= cell[0] <= self.x_max
            and self.y_min <= cell[1] <= self.y_max
        )


@dataclass(frozen=True)
class PatchPlacement:
    name: str
    kind: str
    position: Cell
    orientation: int
    patch_id: int | None = None
    gadget_id: int | None = None
    ancilla_column: int | None = None
    birth_time: int | None = None
    death_time: int | None = None


@dataclass(frozen=True)
class TerminalConnection:
    operand: str
    pauli: str
    kind: str
    patch_position: Cell | None
    side: str | None
    contact_cell: Cell | None
    external: bool = False
    # Requested logical/canonical X/Z axis before patch orientation.
    boundary: str | None = None


@dataclass(frozen=True)
class RoutedConnection:
    measurement_id: int
    label: str
    gadget_id: int
    stage: int
    stages: int
    ancilla_column: int | None
    terminals: tuple[TerminalConnection, ...]
    pipe_cells: tuple[Cell, ...]
    pipe_edges: tuple[Edge, ...]
    is_magic: bool = False
    note: str = ""

    @property
    def length(self) -> int:
        return len(self.pipe_edges)

    @property
    def bends(self) -> int:
        adjacency: dict[Cell, list[Cell]] = defaultdict(list)
        for left, right in self.pipe_edges:
            adjacency[left].append(right)
            adjacency[right].append(left)
        count = 0
        for cell, neighbors in adjacency.items():
            if len(neighbors) != 2:
                continue
            vectors = {
                (neighbor[0] - cell[0], neighbor[1] - cell[1])
                for neighbor in neighbors
            }
            if not (
                {(1, 0), (-1, 0)}.issubset(vectors)
                or {(0, 1), (0, -1)}.issubset(vectors)
            ):
                count += 1
        return count


@dataclass(frozen=True)
class LayerRouting:
    time: int
    patches: tuple[PatchPlacement, ...]
    connections: tuple[RoutedConnection, ...]
    h_after: tuple[str, ...] = ()
    lifecycle_after: tuple[str, ...] = ()
    occupied_cells: tuple[Cell, ...] = ()
    layer_bbox: BoundingBox | None = None
    event_node_ids_after: tuple[int, ...] = ()

    @property
    def layer(self) -> int:
        """Compatibility name used by earlier notebook cells."""

        return self.time

    @property
    def measurements(self) -> tuple[RoutedConnection, ...]:
        return self.connections


RoutedLayer = LayerRouting
RoutedTerminal = TerminalConnection


@dataclass(frozen=True)
class RoutingResult:
    layers: tuple[LayerRouting, ...]
    final_bbox: BoundingBox
    depth: int
    data_positions: dict[int, Cell]
    data_initial_orientations: dict[int, int]
    parameters: dict[str, Any]
    total_route_cells: int
    total_bends: int
    occupied_volume: int
    spatial_union_cells: int

    @property
    def width(self) -> int:
        return self.final_bbox.width

    @property
    def height(self) -> int:
        return self.final_bbox.height

    @property
    def hardware_area(self) -> int:
        return self.final_bbox.area

    @property
    def bounding_spacetime_volume(self) -> int:
        return self.hardware_area * self.depth

    @property
    def bounds(self) -> BoundingBox:
        """Compatibility alias for the tight final bounding box."""

        return self.final_bbox

    @property
    def measurement_count(self) -> int:
        return sum(len(layer.connections) for layer in self.layers)

    @property
    def source_parallel_depth(self) -> int:
        return int(self.parameters.get("source_parallel_depth", self.depth))

    @property
    def data_patches(self) -> tuple[PatchPlacement, ...]:
        """Return one representative placement for each fixed data patch."""

        first = self.layers[0]
        return tuple(patch for patch in first.patches if patch.kind == "data")

    @property
    def ancilla_patches(self) -> tuple[PatchPlacement, ...]:
        """Return one representative placement per distinct gadget lifetime."""

        result: dict[int, PatchPlacement] = {}
        for layer in self.layers:
            for patch in layer.patches:
                if patch.kind == "ancilla" and patch.gadget_id is not None:
                    result.setdefault(patch.gadget_id, patch)
        return tuple(result[gadget] for gadget in sorted(result))


@dataclass(frozen=True)
class _Term:
    operand: str
    pauli: str
    kind: str
    key: PatchKey | None
    # Requested logical/canonical X/Z axis before patch orientation.
    boundary: str | None


@dataclass(frozen=True)
class _Operation:
    node_id: int
    dependency_node_ids: tuple[int, ...]
    has_dependency_metadata: bool
    measurement_id: int
    time: int
    gadget_id: int
    stage: int
    stages: int
    ancilla_column: int | None
    terms: tuple[_Term, ...]
    label: str
    note: str


@dataclass(frozen=True)
class _Track:
    key: PatchKey
    label: str
    kind: str
    active_times: frozenset[int]
    birth_time: int
    death_time: int


@dataclass(frozen=True)
class _Layer:
    time: int
    operations: tuple[_Operation, ...]


@dataclass(frozen=True)
class _Event:
    node_id: int
    dependency_node_ids: tuple[int, ...]
    has_dependency_metadata: bool
    after_time: int
    kind: str
    patch: int
    target_instruction: int

    @property
    def text(self) -> str:
        return f"{self.kind} q{self.patch}"


@dataclass(frozen=True)
class _NormalizedSchedule:
    layers: tuple[_Layer, ...]
    tracks: tuple[_Track, ...]
    events: tuple[_Event, ...]


def _field(value: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(value, Mapping):
        if name in value:
            return value[name]
    elif hasattr(value, name):
        return getattr(value, name)
    if default is not _MISSING:
        return default
    raise ScheduleAdapterError(
        f"{type(value).__name__} is missing field {name!r}"
    )


def _items(value: Any, description: str) -> tuple[Any, ...]:
    if (
        value is None
        or isinstance(value, (str, bytes, Mapping))
        or not isinstance(value, Iterable)
    ):
        raise ScheduleAdapterError(f"{description} must be an iterable")
    return tuple(value)


def _integer(value: Any, description: str) -> int:
    if isinstance(value, bool):
        raise ScheduleAdapterError(f"{description} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ScheduleAdapterError(
            f"{description} must be an integer, got {value!r}"
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise ScheduleAdapterError(
            f"{description} must be an integer, got {value!r}"
        )
    return result


def _dependency_node_ids(value: Any, description: str) -> tuple[int, ...]:
    dependencies = tuple(
        _integer(item, f"{description} dependency")
        for item in _items(
            _field(value, "dependency_node_ids", ()),
            f"{description} dependency_node_ids",
        )
    )
    if len(dependencies) != len(set(dependencies)):
        raise ScheduleAdapterError(
            f"{description} repeats a dependency node ID"
        )
    return tuple(sorted(dependencies))


def _coord(value: Any, description: str) -> Cell:
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
        or len(value) != 2
    ):
        raise ValueError(f"{description} must be a two-item coordinate")
    return (
        _integer(value[0], f"{description} x"),
        _integer(value[1], f"{description} y"),
    )


def _canonical_edge(left: Cell, right: Cell) -> Edge:
    return (left, right) if left <= right else (right, left)


def _add(left: Cell, right: Cell) -> Cell:
    return (left[0] + right[0], left[1] + right[1])


def _manhattan(left: Cell, right: Cell) -> int:
    return abs(left[0] - right[0]) + abs(left[1] - right[1])


def _bbox(cells: Iterable[Cell]) -> BoundingBox:
    materialized = tuple(cells)
    if not materialized:
        return BoundingBox(0, 0, 0, 0)
    xs = [cell[0] for cell in materialized]
    ys = [cell[1] for cell in materialized]
    return BoundingBox(min(xs), max(xs), min(ys), max(ys))


def _patch_key(measurement: Any, operand: str) -> PatchKey | None:
    if match := _DATA_RE.fullmatch(operand):
        return ("data", int(match.group("index")))
    if _MAGIC_RE.fullmatch(operand):
        return None
    if _ANCILLA_RE.fullmatch(operand):
        return (
            "ancilla",
            _integer(_field(measurement, "gadget_id"), "gadget_id"),
        )
    raise ScheduleAdapterError(f"Unsupported operand {operand!r}")


def _term_kind(operand: str) -> str:
    if _DATA_RE.fullmatch(operand):
        return "data"
    if _MAGIC_RE.fullmatch(operand):
        return "magic"
    if _ANCILLA_RE.fullmatch(operand):
        return "ancilla"
    raise ScheduleAdapterError(f"Unsupported operand {operand!r}")


def _event_sort_key(event: Any) -> tuple[int, int, int]:
    kind = str(_field(event, "kind"))
    priority = (
        0
        if kind.startswith("PREPARE")
        else 1
        if kind.startswith("H")
        else 2
    )
    return (
        _integer(_field(event, "after_time"), "after_time"),
        _integer(_field(event, "target_instruction", -1), "instruction"),
        priority,
    )


def _normalize_schedule(schedule: Any) -> _NormalizedSchedule:
    raw_slots = tuple(
        sorted(
            _items(_field(schedule, "slots"), "schedule slots"),
            key=lambda slot: _integer(_field(slot, "time"), "slot time"),
        )
    )
    if not raw_slots:
        events = tuple(
            sorted(
                _items(
                    _field(schedule, "zero_time_events", ()),
                    "zero_time_events",
                ),
                key=_event_sort_key,
            )
        )
        data_ids = {
            _integer(_field(event, "patch"), "event patch")
            for event in events
        }
        peak = _integer(
            _field(schedule, "source_peak_data_patches", 0),
            "source_peak_data_patches",
        )
        if peak > 0 and data_ids.issubset(set(range(peak))):
            data_ids.update(range(peak))
        if not data_ids:
            raise ScheduleAdapterError(
                "Schedule has no time slots or data patches"
            )
        tracks = tuple(
            _Track(
                key=("data", patch),
                label=f"q{patch}",
                kind="data",
                active_times=frozenset({1}),
                birth_time=1,
                death_time=1,
            )
            for patch in sorted(data_ids)
        )
        layers, normalized_events = (
            _finalize_dependency_metadata(
                (
                    _Layer(
                        time=1,
                        operations=(),
                    ),
                ),
                events,
            )
        )
        return _NormalizedSchedule(
            layers=layers,
            tracks=tracks,
            events=normalized_events,
        )
    times = tuple(_integer(_field(slot, "time"), "slot time") for slot in raw_slots)
    if times != tuple(range(1, len(times) + 1)):
        raise ScheduleAdapterError(
            f"Slot times must be exactly 1..depth, got {times}"
        )

    events = tuple(
        sorted(
            _items(
                _field(schedule, "zero_time_events", ()),
                "zero_time_events",
            ),
            key=_event_sort_key,
        )
    )
    events_by_after: dict[int, list[Any]] = defaultdict(list)
    for event in events:
        events_by_after[
            _integer(_field(event, "after_time"), "after_time")
        ].append(event)

    has_prepare_events = any(
        str(_field(event, "kind")).startswith("PREPARE")
        for event in events
    )
    if has_prepare_events:
        event_active: set[int] = set()
        for event in events:
            kind = str(_field(event, "kind"))
            patch = _integer(_field(event, "patch"), "event patch")
            if kind.startswith("PREPARE"):
                if patch in event_active:
                    raise ScheduleAdapterError(
                        f"Patch q{patch} is prepared while already active"
                    )
                event_active.add(patch)
            elif kind.startswith("H"):
                if patch not in event_active:
                    raise ScheduleAdapterError(
                        f"Hadamard targets inactive patch q{patch}"
                    )
            elif kind == "RELEASE":
                if patch not in event_active:
                    raise ScheduleAdapterError(
                        f"Release targets inactive patch q{patch}"
                    )
                event_active.remove(patch)
            else:
                raise ScheduleAdapterError(
                    f"Unsupported zero-time event {kind!r}"
                )

    active_data: set[int] = set()
    operations_by_time: dict[int, tuple[_Operation, ...]] = {}
    active_data_by_time: dict[int, set[int]] = {}
    ancilla_observations: dict[
        PatchKey, list[tuple[int, str, int | None]]
    ] = defaultdict(list)
    inferred_data: set[int] = set()
    has_lifecycle_events = any(
        str(_field(event, "kind")).startswith("PREPARE")
        or str(_field(event, "kind")) == "RELEASE"
        for event in events
    )
    for slot in raw_slots:
        time = _integer(_field(slot, "time"), "slot time")
        for event in events_by_after.get(time - 1, ()):
            kind = str(_field(event, "kind"))
            patch = _integer(_field(event, "patch"), "event patch")
            if kind.startswith("PREPARE"):
                active_data.add(patch)
            elif kind == "RELEASE":
                active_data.discard(patch)

        normalized_operations: list[_Operation] = []
        measurements = tuple(
            sorted(
                _items(
                    _field(slot, "measurements"),
                    f"time {time} measurements",
                ),
                key=lambda measurement: _integer(
                    _field(measurement, "measurement_id"),
                    "measurement_id",
                ),
            )
        )
        for measurement in measurements:
            measurement_id = _integer(
                _field(measurement, "measurement_id"), "measurement_id"
            )
            operands = tuple(
                str(item)
                for item in _items(
                    _field(measurement, "operands"),
                    f"measurement {measurement_id} operands",
                )
            )
            paulis = tuple(
                str(item).upper()
                for item in _items(
                    _field(measurement, "paulis"),
                    f"measurement {measurement_id} paulis",
                )
            )
            if len(operands) != len(paulis) or not operands:
                raise ScheduleAdapterError(
                    f"Measurement {measurement_id} has invalid terms"
                )

            expected_data_boundaries: dict[int, str] = {}
            for operand, pauli in zip(operands, paulis):
                match = _DATA_RE.fullmatch(operand)
                if not match:
                    continue
                patch_id = int(match.group("index"))
                if pauli not in _BOUNDARY_SIDES:
                    raise ScheduleAdapterError(
                        f"Measurement {measurement_id}: data Pauli "
                        f"{pauli!r} is not X/Z"
                    )
                if patch_id in expected_data_boundaries:
                    raise ScheduleAdapterError(
                        f"Measurement {measurement_id} repeats q{patch_id}"
                    )
                expected_data_boundaries[patch_id] = pauli

            physical_boundary_by_patch: dict[int, str] = {}
            for use in _items(
                _field(measurement, "boundary_uses", ()),
                "boundary_uses",
            ):
                patch_id = _integer(_field(use, "patch"), "BoundaryUse.patch")
                boundary = str(_field(use, "boundary")).upper()
                if boundary not in _BOUNDARY_SIDES:
                    raise ScheduleAdapterError(
                        f"Unsupported boundary {boundary!r}"
                    )
                if patch_id not in expected_data_boundaries:
                    raise ScheduleAdapterError(
                        f"Measurement {measurement_id}: BoundaryUse "
                        f"references non-operand q{patch_id}"
                    )
                if patch_id in physical_boundary_by_patch:
                    raise ScheduleAdapterError(
                        f"Measurement {measurement_id}: duplicate "
                        f"BoundaryUse for q{patch_id}"
                    )
                logical_pauli = str(
                    _field(use, "logical_pauli", "")
                ).upper()
                if (
                    logical_pauli
                    and logical_pauli
                    != expected_data_boundaries[patch_id]
                ):
                    raise ScheduleAdapterError(
                        f"Measurement {measurement_id}: BoundaryUse logical "
                        f"Pauli {logical_pauli} disagrees with "
                        f"{expected_data_boundaries[patch_id]} on q{patch_id}"
                    )
                physical_boundary_by_patch[patch_id] = boundary

            terms: list[_Term] = []
            for operand, pauli in zip(operands, paulis):
                kind = _term_kind(operand)
                key = _patch_key(measurement, operand)
                if kind == "data":
                    patch_id = key[1] if key is not None else -1
                    inferred_data.add(patch_id)
                    if patch_id not in physical_boundary_by_patch:
                        raise ScheduleAdapterError(
                            f"Measurement {measurement_id}: {operand} lacks "
                            "BoundaryUse"
                        )
                    # BoundaryUse.boundary is physical capacity metadata and
                    # already includes the scheduler's H parity.  Routing
                    # tracks that H again as patch orientation, so geometry
                    # must start from the logical measurement Pauli to apply
                    # the rotation exactly once.
                    boundary = pauli
                elif kind == "ancilla":
                    local_y = (
                        len(operands) == 1
                        and pauli == "Y"
                        and operand == operands[0]
                    )
                    if pauli not in _BOUNDARY_SIDES and not local_y:
                        raise ScheduleAdapterError(
                            f"Unsupported ancilla Pauli {pauli!r}"
                        )
                    boundary = pauli if pauli in _BOUNDARY_SIDES else None
                    column_raw = _field(
                        measurement, "ancilla_column", None
                    )
                    column = (
                        None
                        if column_raw is None
                        else _integer(column_raw, "ancilla_column")
                    )
                    if column is None or column < 0:
                        raise ScheduleAdapterError(
                            f"Measurement {measurement_id}: internal ancilla "
                            "requires a non-negative ancilla_column"
                        )
                    if key is None:
                        raise ScheduleAdapterError("Ancilla term lacks key")
                    ancilla_observations[key].append(
                        (time, operand, column)
                    )
                else:
                    if pauli not in _BOUNDARY_SIDES:
                        raise ScheduleAdapterError(
                            f"Measurement {measurement_id}: magic Pauli "
                            f"{pauli!r} is not X/Z"
                        )
                    boundary = pauli if pauli in _BOUNDARY_SIDES else None
                terms.append(
                    _Term(
                        operand=operand,
                        pauli=pauli,
                        kind=kind,
                        key=key,
                        boundary=boundary,
                    )
                )

            normalized_operations.append(
                _Operation(
                    node_id=(
                        measurement_id
                        if _field(
                            measurement, "dag_node_id", None
                        ) is None
                        else _integer(
                            _field(measurement, "dag_node_id"),
                            "measurement DAG node ID",
                        )
                    ),
                    dependency_node_ids=_dependency_node_ids(
                        measurement,
                        f"measurement {measurement_id}",
                    ),
                    has_dependency_metadata=(
                        _field(measurement, "dag_node_id", None)
                        is not None
                    ),
                    measurement_id=measurement_id,
                    time=time,
                    gadget_id=_integer(
                        _field(measurement, "gadget_id"), "gadget_id"
                    ),
                    stage=_integer(_field(measurement, "stage", 1), "stage"),
                    stages=_integer(
                        _field(measurement, "stages", 1), "stages"
                    ),
                    ancilla_column=(
                        None
                        if _field(measurement, "ancilla_column", None) is None
                        else _integer(
                            _field(measurement, "ancilla_column"),
                            "ancilla_column",
                        )
                    ),
                    terms=tuple(terms),
                    label="M_" + "".join(paulis) + " " + " ".join(operands),
                    note=str(_field(measurement, "note", "")),
                )
            )
        operations_by_time[time] = tuple(normalized_operations)
        active_data_by_time[time] = set(active_data)

    # Compatibility for schedules without lifecycle events.
    if not has_lifecycle_events and inferred_data:
        for time in times:
            active_data_by_time[time] = set(inferred_data)

    data_active_times: dict[int, set[int]] = defaultdict(set)
    for time in times:
        for patch in active_data_by_time[time]:
            data_active_times[patch].add(time)

    tracks: list[_Track] = []
    for patch in sorted(data_active_times):
        active_times = frozenset(data_active_times[patch])
        tracks.append(
            _Track(
                key=("data", patch),
                label=f"q{patch}",
                kind="data",
                active_times=active_times,
                birth_time=min(active_times),
                death_time=max(active_times),
            )
        )

    for key, observations in sorted(ancilla_observations.items()):
        observed_times = [item[0] for item in observations]
        labels = {item[1] for item in observations}
        columns = {item[2] for item in observations}
        if len(labels) != 1 or len(columns) != 1:
            raise ScheduleAdapterError(
                f"Ancilla gadget {key[1]} changes label or column"
            )
        birth, death = min(observed_times), max(observed_times)
        tracks.append(
            _Track(
                key=key,
                label=next(iter(labels)),
                kind="ancilla",
                active_times=frozenset(range(birth, death + 1)),
                birth_time=birth,
                death_time=death,
            )
        )

    track_by_key = {track.key: track for track in tracks}
    layers: list[_Layer] = []
    for time in times:
        active_keys = {
            track.key for track in tracks if time in track.active_times
        }
        for operation in operations_by_time[time]:
            inactive = {
                term.key
                for term in operation.terms
                if term.key is not None and term.key not in active_keys
            }
            if inactive:
                raise ScheduleAdapterError(
                    f"Time {time} measurement {operation.measurement_id} "
                    f"uses inactive patches {sorted(inactive)}"
                )
        layers.append(
            _Layer(
                time=time,
                operations=operations_by_time[time],
            )
        )

    missing = {
        term.key
        for layer in layers
        for operation in layer.operations
        for term in operation.terms
        if term.key is not None and term.key not in track_by_key
    }
    if missing:
        raise ScheduleAdapterError(f"Missing patch tracks: {sorted(missing)}")

    finalized_layers, normalized_events = (
        _finalize_dependency_metadata(tuple(layers), events)
    )
    return _NormalizedSchedule(
        layers=finalized_layers,
        tracks=tuple(tracks),
        events=normalized_events,
    )


def _finalize_dependency_metadata(
    layers: tuple[_Layer, ...],
    raw_events: Sequence[Any],
) -> tuple[tuple[_Layer, ...], tuple[_Event, ...]]:
    """Validate an exported DAG or synthesize conservative layer barriers."""

    operations = [
        operation
        for layer in layers
        for operation in layer.operations
    ]
    next_synthetic_id = min(
        (operation.node_id for operation in operations),
        default=0,
    ) - 1
    events: list[_Event] = []
    for raw_event in raw_events:
        raw_node_id = _field(raw_event, "dag_node_id", None)
        has_metadata = raw_node_id is not None
        node_id = (
            _integer(raw_node_id, "event DAG node ID")
            if has_metadata
            else next_synthetic_id
        )
        if not has_metadata:
            next_synthetic_id -= 1
        kind = str(_field(raw_event, "kind"))
        events.append(
            _Event(
                node_id=node_id,
                dependency_node_ids=_dependency_node_ids(
                    raw_event,
                    f"event {kind} q{_field(raw_event, 'patch')}",
                ),
                has_dependency_metadata=has_metadata,
                after_time=_integer(
                    _field(raw_event, "after_time"),
                    "event after_time",
                ),
                kind=kind,
                patch=_integer(
                    _field(raw_event, "patch"),
                    "event patch",
                ),
                target_instruction=_integer(
                    _field(raw_event, "target_instruction", -1),
                    "event target_instruction",
                ),
            )
        )

    metadata_flags = [
        operation.has_dependency_metadata for operation in operations
    ] + [event.has_dependency_metadata for event in events]
    if any(metadata_flags) and not all(metadata_flags):
        raise ScheduleAdapterError(
            "DAG metadata must be present on every measurement and "
            "zero-time event, or omitted from all of them"
        )
    has_metadata = bool(metadata_flags) and all(metadata_flags)

    node_ids = [
        operation.node_id for operation in operations
    ] + [event.node_id for event in events]
    if len(node_ids) != len(set(node_ids)):
        raise ScheduleAdapterError("DAG node IDs must be globally unique")
    depth = len(layers)
    if any(
        event.after_time < 0 or event.after_time > depth
        for event in events
    ):
        raise ScheduleAdapterError(
            f"Zero-time events must use after_time 0..{depth}"
        )

    if has_metadata:
        known = set(node_ids)
        for node in (*operations, *events):
            if node.node_id in node.dependency_node_ids:
                raise ScheduleAdapterError(
                    f"DAG node {node.node_id} depends on itself"
                )
            missing = set(node.dependency_node_ids) - known
            if missing:
                raise ScheduleAdapterError(
                    f"DAG node {node.node_id} references missing "
                    f"dependencies {sorted(missing)}"
                )
        finalized_layers = _with_column_reuse_dependencies(layers)
        finalized_events = tuple(
            sorted(
                events,
                key=lambda event: (
                    event.after_time,
                    event.target_instruction,
                    event.node_id,
                ),
            )
        )
        _validate_dependency_dag(finalized_layers, finalized_events)
        return finalized_layers, finalized_events

    if any(
        operation.dependency_node_ids for operation in operations
    ) or any(event.dependency_node_ids for event in events):
        raise ScheduleAdapterError(
            "dependency_node_ids require dag_node_id metadata"
        )

    events_by_after: dict[int, list[_Event]] = defaultdict(list)
    for event in events:
        events_by_after[event.after_time].append(event)
    normalized_events: dict[int, _Event] = {}
    frontier: set[int] = set()

    def place_events(after_time: int, dependencies: set[int]) -> set[int]:
        boundary_events = events_by_after.get(after_time, ())
        if not boundary_events:
            return set(dependencies)
        for event in boundary_events:
            normalized_events[event.node_id] = replace(
                event,
                dependency_node_ids=tuple(sorted(dependencies)),
            )
        return {event.node_id for event in boundary_events}

    frontier = place_events(0, frontier)
    normalized_layers: list[_Layer] = []
    for layer in layers:
        normalized_operations = tuple(
            replace(
                operation,
                dependency_node_ids=tuple(sorted(frontier)),
            )
            for operation in layer.operations
        )
        normalized_layers.append(
            replace(layer, operations=normalized_operations)
        )
        layer_frontier = (
            {operation.node_id for operation in normalized_operations}
            if normalized_operations
            else set(frontier)
        )
        frontier = place_events(layer.time, layer_frontier)

    finalized_layers = _with_column_reuse_dependencies(
        tuple(normalized_layers)
    )
    finalized_events = tuple(
        normalized_events[event.node_id]
        for event in sorted(
            events,
            key=lambda event: (
                event.after_time,
                event.target_instruction,
                event.node_id,
            ),
        )
    )
    _validate_dependency_dag(finalized_layers, finalized_events)
    return finalized_layers, finalized_events


def _with_column_reuse_dependencies(
    layers: tuple[_Layer, ...],
) -> tuple[_Layer, ...]:
    """Keep reused scheduler columns mutually exclusive after rerouting."""

    operations = [
        operation
        for layer in layers
        for operation in layer.operations
        if operation.ancilla_column is not None
        and any(term.kind == "ancilla" for term in operation.terms)
    ]
    by_gadget: dict[int, list[_Operation]] = defaultdict(list)
    for operation in operations:
        by_gadget[operation.gadget_id].append(operation)

    gadgets_by_column: dict[int, list[int]] = defaultdict(list)
    first_by_gadget: dict[int, _Operation] = {}
    final_by_gadget: dict[int, _Operation] = {}
    for gadget, gadget_operations in by_gadget.items():
        ordered = sorted(
            gadget_operations,
            key=lambda operation: (
                operation.stage,
                operation.time,
                operation.measurement_id,
            ),
        )
        first_by_gadget[gadget] = ordered[0]
        final_by_gadget[gadget] = ordered[-1]
        column = ordered[0].ancilla_column
        if column is None or any(
            operation.ancilla_column != column
            for operation in ordered
        ):
            raise ScheduleAdapterError(
                f"Ancilla gadget {gadget} changes scheduler column"
            )
        gadgets_by_column[column].append(gadget)

    extra_dependency_by_node: dict[int, int] = {}
    for gadgets in gadgets_by_column.values():
        ordered_gadgets = sorted(
            gadgets,
            key=lambda gadget: (
                first_by_gadget[gadget].time,
                first_by_gadget[gadget].measurement_id,
            ),
        )
        for previous, current in zip(
            ordered_gadgets, ordered_gadgets[1:]
        ):
            extra_dependency_by_node[
                first_by_gadget[current].node_id
            ] = final_by_gadget[previous].node_id

    if not extra_dependency_by_node:
        return layers
    return tuple(
        replace(
            layer,
            operations=tuple(
                replace(
                    operation,
                    dependency_node_ids=tuple(
                        sorted(
                            set(operation.dependency_node_ids)
                            | {
                                extra_dependency_by_node[
                                    operation.node_id
                                ]
                            }
                        )
                    ),
                )
                if operation.node_id in extra_dependency_by_node
                else operation
                for operation in layer.operations
            ),
        )
        for layer in layers
    )


def _validate_dependency_dag(
    layers: Sequence[_Layer],
    events: Sequence[_Event],
) -> None:
    """Reject dependency cycles, including implicit column-ownership edges."""

    all_nodes = [
        operation
        for layer in layers
        for operation in layer.operations
    ] + list(events)
    nodes = {node.node_id: node for node in all_nodes}
    known = set(nodes)
    for node in nodes.values():
        missing = set(node.dependency_node_ids) - known
        if missing:
            raise ScheduleAdapterError(
                f"DAG node {node.node_id} references missing dependencies "
                f"{sorted(missing)}"
            )

    unresolved = set(nodes)
    completed: set[int] = set()
    while unresolved:
        ready = {
            node_id
            for node_id in unresolved
            if completed.issuperset(nodes[node_id].dependency_node_ids)
        }
        if not ready:
            raise ScheduleAdapterError(
                "DAG dependency cycle among nodes "
                f"{sorted(unresolved)}"
            )
        completed.update(ready)
        unresolved.difference_update(ready)


def _swap_boundary(boundary: str) -> str:
    if boundary == "X":
        return "Z"
    if boundary == "Z":
        return "X"
    raise RoutingError(f"Unsupported boundary {boundary!r}")


def _data_identifier(value: Any, description: str) -> int:
    if isinstance(value, str):
        match = _DATA_RE.fullmatch(value)
        if match:
            return int(match.group("index"))
    return _integer(value, description)


def _components(
    nodes: set[Cell], edges: set[Edge]
) -> list[set[Cell]]:
    adjacency: dict[Cell, set[Cell]] = defaultdict(set)
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    remaining = set(nodes)
    result: list[set[Cell]] = []
    while remaining:
        root = min(remaining)
        component: set[Cell] = set()
        stack = [root]
        while stack:
            cell = stack.pop()
            if cell in component:
                continue
            component.add(cell)
            stack.extend(adjacency[cell] - component)
        remaining -= component
        result.append(component)
    return result
@dataclass
class _LiveAncilla:
    """One physical ancilla instance, keyed by gadget rather than column."""

    gadget_id: int
    name: str
    position: Cell
    orientation: int
    column: int | None
    born_layer: int
    death_layer: int | None = None


@dataclass(frozen=True)
class _LayerDraft:
    """Geometry recorded before final ancilla lifetimes are known."""

    time: int
    data_orientations: tuple[tuple[int, int], ...]
    ancilla_ids: tuple[int, ...]
    connections: tuple[RoutedConnection, ...]
    h_after: tuple[str, ...]
    lifecycle_after: tuple[str, ...]
    event_node_ids_after: tuple[int, ...]
    occupied_cells: tuple[Cell, ...]


@dataclass(frozen=True)
class _FreeSpaceProfile:
    """Connectivity facts for a persistent set of free lattice cells."""

    component_by_cell: dict[Cell, int]
    component_sizes: dict[int, int]
    perimeter_capacity: dict[int, int]
    articulation_points: frozenset[Cell]


def snake_data_positions(
    data_patches: int | Iterable[int],
    spacing: int = 3,
) -> dict[int, Cell]:
    """Return the requested near-square snake-order data placement.

    ``data_patches`` may be a patch count (IDs become ``0..count-1``) or an
    iterable of explicit patch IDs.  For seven patches and spacing three this
    returns ``(0,0), (0,3), (0,6), (3,6), (3,3), (3,0), (6,0)``.
    """

    if isinstance(spacing, bool) or int(spacing) < 2:
        raise ValueError("spacing must be an integer of at least 2")
    spacing = int(spacing)
    if isinstance(data_patches, bool):
        raise ValueError("data_patches must be a count or an iterable of IDs")
    if isinstance(data_patches, int):
        if data_patches < 0:
            raise ValueError("data_patches must be non-negative")
        patch_ids = tuple(range(data_patches))
    else:
        patch_ids = tuple(
            sorted(
                {
                    _integer(value, "data patch ID")
                    for value in data_patches
                }
            )
        )
        if any(patch < 0 for patch in patch_ids):
            raise ValueError("data patch IDs must be non-negative")
    if not patch_ids:
        return {}

    side = ceil(sqrt(len(patch_ids)))
    result: dict[int, Cell] = {}
    for index, patch in enumerate(patch_ids):
        row, offset = divmod(index, side)
        column = offset if row % 2 == 0 else side - 1 - offset
        result[patch] = (row * spacing, column * spacing)
    return result


def auto_place_data_patches(
    data_patches: int | Iterable[int],
    spacing: int = 3,
) -> dict[int, Cell]:
    """Compatibility alias for :func:`snake_data_positions`."""

    return snake_data_positions(data_patches, spacing)


def _contains(box: BoundingBox, cell: Cell) -> bool:
    return (
        box.x_min <= cell[0] <= box.x_max
        and box.y_min <= cell[1] <= box.y_max
    )


def _expanded_box(box: BoundingBox, margin: int) -> BoundingBox:
    return BoundingBox(
        box.x_min - margin,
        box.x_max + margin,
        box.y_min - margin,
        box.y_max + margin,
    )


def _box_perimeter(box: BoundingBox) -> set[Cell]:
    result = {
        (x, box.y_min)
        for x in range(box.x_min, box.x_max + 1)
    }
    result.update(
        (x, box.y_max)
        for x in range(box.x_min, box.x_max + 1)
    )
    result.update(
        (box.x_min, y)
        for y in range(box.y_min, box.y_max + 1)
    )
    result.update(
        (box.x_max, y)
        for y in range(box.y_min, box.y_max + 1)
    )
    return result


def _exit_side(cell: Cell, box: BoundingBox) -> str | None:
    # A stable order also gives corner exits one unambiguous outward side.
    for side, matches in (
        ("N", cell[1] == box.y_max),
        ("E", cell[0] == box.x_max),
        ("S", cell[1] == box.y_min),
        ("W", cell[0] == box.x_min),
    ):
        if matches:
            return side
    return None


def _sides_for_boundary(boundary: str, orientation: int) -> tuple[str, str]:
    """Map a canonical X/Z axis to sides of an oriented square patch."""

    if boundary not in _BOUNDARY_SIDES:
        raise RoutingError(f"Unsupported boundary {boundary!r}")
    if orientation not in (0, 90):
        raise RoutingError(f"Unsupported patch orientation {orientation!r}")
    effective = boundary if orientation == 0 else _swap_boundary(boundary)
    return _BOUNDARY_SIDES[effective]


def _side_axis(side: str) -> str:
    if side in ("E", "W"):
        return "x"
    if side in ("N", "S"):
        return "y"
    raise RoutingError(f"Unsupported side {side!r}")


def _free_space_profile(
    bounds: BoundingBox,
    blocked_cells: set[Cell],
) -> _FreeSpaceProfile:
    """Label free components and articulation cells in ``O(canvas area)``."""

    free_cells = {
        (x, y)
        for x in range(bounds.x_min, bounds.x_max + 1)
        for y in range(bounds.y_min, bounds.y_max + 1)
        if (x, y) not in blocked_cells
    }
    component_by_cell: dict[Cell, int] = {}
    component_sizes: dict[int, int] = {}
    perimeter_capacity: dict[int, int] = {}
    articulation_points: set[Cell] = set()
    discovery: dict[Cell, int] = {}
    low: dict[Cell, int] = {}
    parent: dict[Cell, Cell | None] = {}
    child_count: dict[Cell, int] = defaultdict(int)
    clock = 0
    component = 0

    def neighbors(cell: Cell) -> tuple[Cell, ...]:
        return tuple(
            neighbor
            for direction in _SIDE_VECTOR.values()
            if (neighbor := _add(cell, direction)) in free_cells
        )

    for root in sorted(free_cells):
        if root in discovery:
            continue
        size = 1
        perimeter = int(_exit_side(root, bounds) is not None)
        parent[root] = None
        discovery[root] = clock
        low[root] = clock
        clock += 1
        component_by_cell[root] = component
        stack: list[tuple[Cell, int, tuple[Cell, ...]]] = [
            (root, 0, neighbors(root))
        ]
        while stack:
            cell, index, adjacent = stack[-1]
            if index < len(adjacent):
                neighbor = adjacent[index]
                stack[-1] = (cell, index + 1, adjacent)
                if neighbor not in discovery:
                    parent[neighbor] = cell
                    child_count[cell] += 1
                    discovery[neighbor] = clock
                    low[neighbor] = clock
                    clock += 1
                    component_by_cell[neighbor] = component
                    size += 1
                    perimeter += int(
                        _exit_side(neighbor, bounds) is not None
                    )
                    stack.append((neighbor, 0, neighbors(neighbor)))
                    continue
                if parent[cell] != neighbor:
                    low[cell] = min(low[cell], discovery[neighbor])
                continue

            stack.pop()
            ancestor = parent[cell]
            if ancestor is None:
                if child_count[cell] > 1:
                    articulation_points.add(cell)
                continue
            low[ancestor] = min(low[ancestor], low[cell])
            if (
                parent[ancestor] is not None
                and low[cell] >= discovery[ancestor]
            ):
                articulation_points.add(ancestor)

        component_sizes[component] = size
        perimeter_capacity[component] = perimeter
        component += 1

    return _FreeSpaceProfile(
        component_by_cell=component_by_cell,
        component_sizes=component_sizes,
        perimeter_capacity=perimeter_capacity,
        articulation_points=frozenset(articulation_points),
    )


def _connected_ancilla_sites(
    bounds: BoundingBox,
    fixed_patches: set[Cell],
    count: int,
    *,
    minimum_perimeter_capacity: int = 0,
) -> tuple[Cell, ...] | None:
    """Reserve patch sites while retaining a connected routing backbone.

    Every fixed patch and reserved site keeps a free contact on each axis.
    Removing a non-articulation cell preserves the single free component, so
    only one Tarjan pass is needed for each site that is selected.
    """

    if count < 0:
        raise ValueError("ancilla site count must be non-negative")
    if minimum_perimeter_capacity < 0:
        raise ValueError("minimum perimeter capacity must be non-negative")
    blocked = set(fixed_patches)
    sites: list[Cell] = []

    def axis_access(cell: Cell, unavailable: set[Cell]) -> bool:
        horizontal = any(
            bounds.contains(neighbor) and neighbor not in unavailable
            for neighbor in (
                (cell[0] - 1, cell[1]),
                (cell[0] + 1, cell[1]),
            )
        )
        vertical = any(
            bounds.contains(neighbor) and neighbor not in unavailable
            for neighbor in (
                (cell[0], cell[1] - 1),
                (cell[0], cell[1] + 1),
            )
        )
        return horizontal and vertical

    if count == 0:
        profile = _free_space_profile(bounds, blocked)
        if len(profile.component_sizes) != 1:
            return None
        if not all(axis_access(patch, blocked) for patch in fixed_patches):
            return None
        component = next(iter(profile.component_sizes))
        if (
            profile.perimeter_capacity[component]
            < minimum_perimeter_capacity
        ):
            return None
        return ()

    while len(sites) < count:
        profile = _free_space_profile(bounds, blocked)
        if len(profile.component_sizes) != 1:
            return None
        candidates: list[tuple[tuple[Any, ...], Cell]] = []
        for cell in profile.component_by_cell:
            if cell in profile.articulation_points:
                continue
            next_blocked = blocked | {cell}
            if not axis_access(cell, next_blocked):
                continue
            if not all(
                axis_access(patch, next_blocked)
                for patch in fixed_patches
            ):
                continue
            if not all(
                axis_access(site, next_blocked) for site in sites
            ):
                continue
            perimeter_loss = int(_exit_side(cell, bounds) is not None)
            component = profile.component_by_cell[cell]
            if (
                profile.perimeter_capacity[component] - perimeter_loss
                < minimum_perimeter_capacity
            ):
                continue
            degree = sum(
                bounds.contains(neighbor)
                and neighbor not in next_blocked
                for neighbor in (
                    (cell[0] - 1, cell[1]),
                    (cell[0] + 1, cell[1]),
                    (cell[0], cell[1] - 1),
                    (cell[0], cell[1] + 1),
                )
            )
            nearest_fixed = min(
                (_manhattan(cell, patch) for patch in fixed_patches),
                default=0,
            )
            score = (
                (nearest_fixed, degree, -perimeter_loss, cell)
                if not sites
                else (degree, -perimeter_loss, nearest_fixed, cell)
            )
            candidates.append((score, cell))
        if not candidates:
            return None
        _, selected = min(candidates)
        sites.append(selected)
        blocked.add(selected)

    final_profile = _free_space_profile(bounds, blocked)
    if len(final_profile.component_sizes) != 1:
        return None
    if not all(
        axis_access(patch, blocked)
        for patch in fixed_patches | set(sites)
    ):
        return None
    component = next(iter(final_profile.component_sizes))
    if (
        final_profile.perimeter_capacity[component]
        < minimum_perimeter_capacity
    ):
        return None
    return tuple(sites)


def _normalize_requested_data_ids(
    schedule: Any,
    normalized: _NormalizedSchedule,
    requested: int | Iterable[int] | None,
) -> tuple[int, ...]:
    inferred = {
        track.key[1]
        for track in normalized.tracks
        if track.kind == "data"
    }
    for event in _items(
        _field(schedule, "zero_time_events", ()),
        "zero_time_events",
    ):
        inferred.add(_integer(_field(event, "patch"), "event patch"))

    peak = _integer(
        _field(schedule, "source_peak_data_patches", 0),
        "source_peak_data_patches",
    )
    if peak > 0 and inferred.issubset(set(range(peak))):
        inferred.update(range(peak))

    if requested is None:
        result = inferred
    elif isinstance(requested, bool):
        raise ValueError("data_patches must be a count or iterable of IDs")
    elif isinstance(requested, int):
        if requested < 0:
            raise ValueError("data_patches must be non-negative")
        result = set(range(requested))
    else:
        result = {
            _integer(value, "data patch ID")
            for value in requested
        }
    if any(patch < 0 for patch in result):
        raise ValueError("data patch IDs must be non-negative")
    missing = inferred - result
    if missing:
        raise ValueError(
            "data_patches omits schedule patches "
            + ", ".join(f"q{patch}" for patch in sorted(missing))
        )
    return tuple(sorted(result))


def _dynamic_data_positions(
    patch_ids: Sequence[int],
    *,
    spacing: int,
    supplied: Mapping[Any, Any] | None,
) -> dict[int, Cell]:
    result = snake_data_positions(patch_ids, spacing)
    if supplied is not None:
        if not isinstance(supplied, Mapping):
            raise ValueError("data_positions must be a mapping")
        for raw_patch, raw_position in supplied.items():
            patch = _data_identifier(raw_patch, "data position patch ID")
            if patch not in result:
                raise ValueError(f"Unknown data patch q{patch}")
            result[patch] = _coord(
                raw_position, f"data position for q{patch}"
            )
    inverse: dict[Cell, int] = {}
    for patch, position in result.items():
        previous = inverse.setdefault(position, patch)
        if previous != patch:
            raise ValueError(
                f"Data patches q{previous} and q{patch} overlap at {position}"
            )
    return result


def _dynamic_data_orientations(
    patch_ids: Sequence[int],
    supplied: Mapping[Any, Any] | None,
) -> dict[int, int]:
    result = {patch: 0 for patch in patch_ids}
    if supplied is None:
        return result
    if not isinstance(supplied, Mapping):
        raise ValueError("data_orientations must be a mapping")
    for raw_patch, raw_orientation in supplied.items():
        patch = _data_identifier(raw_patch, "data orientation patch ID")
        if patch not in result:
            raise ValueError(f"Unknown data patch q{patch}")
        orientation = _integer(
            raw_orientation, f"data orientation for q{patch}"
        )
        if orientation not in (0, 90):
            raise ValueError(
                f"Data orientation for q{patch} must be 0 or 90"
            )
        result[patch] = orientation
    return result


def _events_by_source_time(schedule: Any) -> dict[int, tuple[Any, ...]]:
    grouped: dict[int, list[Any]] = defaultdict(list)
    events = sorted(
        _items(
            _field(schedule, "zero_time_events", ()),
            "zero_time_events",
        ),
        key=_event_sort_key,
    )
    for event in events:
        grouped[
            _integer(_field(event, "after_time"), "after_time")
        ].append(event)
    return {
        after_time: tuple(values)
        for after_time, values in grouped.items()
    }


def _orientation_snapshots(
    schedule: Any,
    patch_ids: Sequence[int],
    initial: Mapping[int, int],
    source_times: Sequence[int],
) -> dict[int, dict[int, int]]:
    events = _events_by_source_time(schedule)
    state = dict(initial)

    def apply(after_time: int) -> None:
        for event in events.get(after_time, ()):
            kind = str(_field(event, "kind"))
            patch = _integer(_field(event, "patch"), "event patch")
            if patch not in state:
                continue
            if kind.startswith("PREPARE"):
                state[patch] = initial[patch]
            elif kind.startswith("H"):
                state[patch] = 90 - state[patch]

    apply(0)
    snapshots: dict[int, dict[int, int]] = {}
    for time in source_times:
        snapshots[time] = dict(state)
        apply(time)
    return snapshots


def _ancilla_names(normalized: _NormalizedSchedule) -> dict[int, str]:
    names: dict[int, str] = {}
    for layer in normalized.layers:
        for operation in layer.operations:
            for term in operation.terms:
                if term.kind != "ancilla":
                    continue
                previous = names.setdefault(
                    operation.gadget_id, term.operand
                )
                if previous != term.operand:
                    raise ScheduleAdapterError(
                        f"Gadget {operation.gadget_id} changes ancilla label "
                        f"from {previous} to {term.operand}"
                    )
    return names


def _gadget_demands(
    normalized: _NormalizedSchedule,
    source_orientations: Mapping[int, Mapping[int, int]],
) -> dict[
    int,
    tuple[
        tuple[
            str,
            tuple[tuple[int, str, int], ...],
        ],
        ...,
    ],
]:
    """Collect all data contacts relevant to each ancilla lifetime."""

    collected: dict[
        int,
        list[
            tuple[
                str,
                tuple[tuple[int, str, int], ...],
            ]
        ],
    ] = defaultdict(list)
    for layer in normalized.layers:
        orientations = source_orientations[layer.time]
        for operation in layer.operations:
            ancilla_terms = [
                term
                for term in operation.terms
                if term.kind == "ancilla" and term.boundary is not None
            ]
            data_terms = [
                term
                for term in operation.terms
                if term.kind == "data"
                and term.key is not None
                and term.boundary is not None
            ]
            for ancilla in ancilla_terms:
                collected[operation.gadget_id].append(
                    (
                        str(ancilla.boundary),
                        tuple(
                            (
                                int(term.key[1]),
                                str(term.boundary),
                                orientations[int(term.key[1])],
                            )
                            for term in data_terms
                        ),
                    )
                )
    return {
        gadget: tuple(demands)
        for gadget, demands in collected.items()
    }


def _placement_distance(
    candidate: Cell,
    orientation: int,
    demands: Sequence[
        tuple[str, tuple[tuple[int, str, int], ...]]
    ],
    data_positions: Mapping[int, Cell],
    canvas: BoundingBox,
) -> int | None:
    def pair_distance(
        ancilla_side: str,
        data_position: Cell,
        data_side: str,
    ) -> int:
        """Return the empty-grid route length between two selected faces."""

        ancilla_contact = _add(
            candidate, _SIDE_VECTOR[ancilla_side]
        )
        data_contact = _add(
            data_position, _SIDE_VECTOR[data_side]
        )
        if (
            ancilla_contact == data_position
            and data_contact == candidate
        ):
            # Touching reciprocal faces share one direct patch-to-patch edge.
            return 1
        return 2 + _manhattan(ancilla_contact, data_contact)

    total = 0
    for ancilla_boundary, data_terms in demands:
        ancilla_sides = [
            side
            for side in _sides_for_boundary(
                ancilla_boundary, orientation
            )
            if _contains(
                canvas, _add(candidate, _SIDE_VECTOR[side])
            )
        ]
        if not ancilla_sides:
            return None
        if not data_terms:
            continue
        best_for_operation: int | None = None
        for ancilla_side in ancilla_sides:
            subtotal = 0
            valid = True
            for patch, boundary, data_orientation in data_terms:
                data_sides = [
                    side
                    for side in _sides_for_boundary(
                        boundary, data_orientation
                    )
                    if _contains(
                        canvas,
                        _add(
                            data_positions[patch],
                            _SIDE_VECTOR[side],
                        ),
                    )
                ]
                if not data_sides:
                    valid = False
                    break
                subtotal += min(
                    pair_distance(
                        ancilla_side,
                        data_positions[patch],
                        data_side,
                    )
                    for data_side in data_sides
                )
            if valid and (
                best_for_operation is None
                or subtotal < best_for_operation
            ):
                best_for_operation = subtotal
        if best_for_operation is None:
            return None
        total += best_for_operation
    return total


def _ancilla_placement_candidates(
    gadget_id: int,
    *,
    demands: Mapping[
        int,
        Sequence[
            tuple[str, tuple[tuple[int, str, int], ...]]
        ],
    ],
    data_positions: Mapping[int, Cell],
    occupied_patches: set[Cell],
    canvas: BoundingBox,
) -> tuple[tuple[tuple[Any, ...], Cell, int], ...]:
    """Return legal placements ordered by distance sum and compactness."""

    gadget_demands = demands.get(gadget_id, ())
    data_box = _bbox(data_positions.values())
    candidates: list[tuple[tuple[Any, ...], Cell, int]] = []
    for x in range(canvas.x_min, canvas.x_max + 1):
        for y in range(canvas.y_min, canvas.y_max + 1):
            position = (x, y)
            if position in occupied_patches:
                continue
            for orientation in (0, 90):
                distance = _placement_distance(
                    position,
                    orientation,
                    gadget_demands,
                    data_positions,
                    canvas,
                )
                if distance is None:
                    continue
                expanded = _bbox((*data_positions.values(), position))
                center_distance = (
                    abs(
                        2 * position[0]
                        - (data_box.x_min + data_box.x_max)
                    )
                    + abs(
                        2 * position[1]
                        - (data_box.y_min + data_box.y_max)
                    )
                )
                score = (
                    distance,
                    expanded.area,
                    center_distance,
                    position,
                    orientation,
                )
                candidates.append((score, position, orientation))
    if not candidates:
        raise RoutingError(
            f"No legal placement exists for ancilla gadget {gadget_id}"
        )
    return tuple(sorted(candidates, key=lambda item: item[0]))


def _choose_ancilla_placement(
    gadget_id: int,
    *,
    demands: Mapping[
        int,
        Sequence[
            tuple[str, tuple[tuple[int, str, int], ...]]
        ],
    ],
    data_positions: Mapping[int, Cell],
    occupied_patches: set[Cell],
    canvas: BoundingBox,
) -> tuple[Cell, int]:
    """Choose the minimum distance-sum cell and orientation."""

    candidates = _ancilla_placement_candidates(
        gadget_id,
        demands=demands,
        data_positions=data_positions,
        occupied_patches=occupied_patches,
        canvas=canvas,
    )
    _, position, orientation = candidates[0]
    return position, orientation


def _astar_path(
    sources: Iterable[Cell],
    targets: Iterable[Cell],
    *,
    bounds: BoundingBox,
    blocked_cells: set[Cell],
    blocked_edges: set[Edge],
) -> tuple[Cell, ...] | None:
    """Return an exact shortest unit-Manhattan path between two cell sets."""

    source_set = {
        cell for cell in sources if _contains(bounds, cell)
    }
    target_set = {
        cell for cell in targets if _contains(bounds, cell)
    }
    if not source_set or not target_set:
        return None
    overlap = source_set & target_set
    if overlap:
        return (min(overlap),)
    effective_blocked = blocked_cells - source_set - target_set

    queue: list[tuple[int, int, Cell]] = []
    parents: dict[Cell, Cell | None] = {}
    distance: dict[Cell, int] = {}
    serial = 0
    for source in sorted(source_set):
        distance[source] = 0
        parents[source] = None
        heuristic = min(
            _manhattan(source, target) for target in target_set
        )
        heapq.heappush(queue, (heuristic, serial, source))
        serial += 1

    goal: Cell | None = None
    directions = (
        _SIDE_VECTOR["N"],
        _SIDE_VECTOR["E"],
        _SIDE_VECTOR["S"],
        _SIDE_VECTOR["W"],
    )
    while queue:
        estimate, _, cell = heapq.heappop(queue)
        cost = distance[cell]
        minimum_estimate = cost + min(
            _manhattan(cell, target) for target in target_set
        )
        if estimate != minimum_estimate:
            continue
        if cell in target_set:
            goal = cell
            break
        for direction in directions:
            neighbor = _add(cell, direction)
            if not _contains(bounds, neighbor):
                continue
            if neighbor in effective_blocked:
                continue
            edge = _canonical_edge(cell, neighbor)
            if edge in blocked_edges:
                continue
            next_cost = cost + 1
            if next_cost >= distance.get(neighbor, 1 << 60):
                continue
            distance[neighbor] = next_cost
            parents[neighbor] = cell
            heuristic = min(
                _manhattan(neighbor, target)
                for target in target_set
            )
            heapq.heappush(
                queue,
                (next_cost + heuristic, serial, neighbor),
            )
            serial += 1
    if goal is None:
        return None

    path: list[Cell] = []
    cursor: Cell | None = goal
    while cursor is not None:
        path.append(cursor)
        cursor = parents[cursor]
    path.reverse()
    return tuple(path)


def _connect_terminal_components(
    nodes: set[Cell],
    edges: set[Edge],
    *,
    root_cell: Cell | None,
    patch_cells: set[Cell],
    bounds: BoundingBox,
    blocked_cells: set[Cell],
    blocked_edges: set[Edge],
) -> tuple[set[Cell], set[Edge]] | None:
    """Grow a rectilinear Steiner tree toward its nearest terminal."""

    components = _components(nodes, edges) if nodes else []
    while len(components) > 1:
        tree_index = 0
        if root_cell is not None:
            tree_index = next(
                (
                    index
                    for index, component in enumerate(components)
                    if root_cell in component
                ),
                0,
            )
        tree = components[tree_index]
        tree_frontier = tree - patch_cells
        if not tree_frontier:
            return None
        remaining_frontier: set[Cell] = set()
        for component_index, component in enumerate(components):
            if component_index == tree_index:
                continue
            component_frontier = component - patch_cells
            if not component_frontier:
                continue
            remaining_frontier.update(component_frontier)
        path = _astar_path(
            tree_frontier,
            remaining_frontier,
            bounds=bounds,
            blocked_cells=blocked_cells,
            blocked_edges=blocked_edges,
        )
        if path is None:
            return None
        edges.update(
            _canonical_edge(left, right)
            for left, right in zip(path, path[1:])
        )
        nodes.update(path)
        components = _components(nodes, edges)
    return nodes, edges


def _assignment_preference(
    term_index: int,
    side: str,
    operation: _Operation,
    positions: Mapping[PatchKey, Cell],
) -> tuple[int, str]:
    term = operation.terms[term_index]
    if term.key is None:
        return (0, side)
    contact = _add(positions[term.key], _SIDE_VECTOR[side])
    others = [
        positions[other.key]
        for index, other in enumerate(operation.terms)
        if index != term_index
        and other.key is not None
        and other.key in positions
    ]
    cost = (
        sum(_manhattan(contact, position) for position in others)
        if others
        else 0
    )
    return cost, side


def _route_operation_dynamic(
    operation: _Operation,
    *,
    positions: Mapping[PatchKey, Cell],
    orientations: Mapping[PatchKey, int],
    bounds: BoundingBox,
    patch_cells: set[Cell],
    used_route_cells: set[Cell],
    used_edges: set[Edge],
    used_ports: set[tuple[PatchKey, str]],
    used_patch_axes: Mapping[PatchKey, str],
    max_port_combinations: int,
) -> tuple[
    RoutedConnection,
    set[tuple[PatchKey, str]],
    dict[PatchKey, str],
] | None:
    """Route one measurement transactionally against prior nets in the layer."""

    terminal_keys_by_position: dict[Cell, set[PatchKey]] = defaultdict(set)
    for term in operation.terms:
        if (
            term.kind != "magic"
            and term.boundary is not None
            and term.key is not None
            and term.key in positions
        ):
            terminal_keys_by_position[positions[term.key]].add(term.key)

    option_lists: list[tuple[str | None, ...]] = []
    for term_index, term in enumerate(operation.terms):
        if term.kind == "magic" or term.boundary is None:
            option_lists.append((None,))
            continue
        if term.key is None or term.key not in positions:
            return None
        options: list[str] = []
        for side in _sides_for_boundary(
            term.boundary, orientations[term.key]
        ):
            if (term.key, side) in used_ports:
                continue
            axis = _side_axis(side)
            if (
                term.key in used_patch_axes
                and used_patch_axes[term.key] != axis
            ):
                # pipe.py cannot encode x- and y-axis spatial contacts on one
                # patch cube in the same time slice.
                continue
            patch_position = positions[term.key]
            contact = _add(patch_position, _SIDE_VECTOR[side])
            if not _contains(bounds, contact):
                continue
            if (
                contact in patch_cells
                and contact not in terminal_keys_by_position
            ):
                continue
            if (
                contact in used_route_cells
                and contact not in patch_cells
            ):
                continue
            edge = _canonical_edge(patch_position, contact)
            if edge in used_edges:
                continue
            options.append(side)
        options.sort(
            key=lambda side: _assignment_preference(
                term_index, side, operation, positions
            )
        )
        if not options:
            return None
        option_lists.append(tuple(options))

    preference_costs: list[tuple[int, ...]] = []
    for term_index, options in enumerate(option_lists):
        preference_costs.append(tuple(
            0
            if side is None
            else _assignment_preference(
                term_index, side, operation, positions
            )[0]
            for side in options
        ))

    start_state = tuple(0 for _ in option_lists)
    state_queue: list[
        tuple[int, int, tuple[str, ...], tuple[int, ...]]
    ] = []
    seen_states = {start_state}

    def push_state(state: tuple[int, ...]) -> None:
        assignment = tuple(
            option_lists[index][choice]
            for index, choice in enumerate(state)
        )
        heapq.heappush(
            state_queue,
            (
                sum(
                    preference_costs[index][choice]
                    for index, choice in enumerate(state)
                ),
                sum(state),
                tuple(side or "" for side in assignment),
                state,
            ),
        )

    push_state(start_state)

    def compatible_assignments() -> Iterable[tuple[str | None, ...]]:
        """Yield compatible states within one strict best-first budget."""

        explored_states = 0
        while (
            state_queue
            and explored_states < max_port_combinations
        ):
            _, _, _, state = heapq.heappop(state_queue)
            explored_states += 1
            assignment = tuple(
                option_lists[index][choice]
                for index, choice in enumerate(state)
            )

            # Expand before validating the complete state.  A conflict in one
            # state can disappear when one of its choices changes, so pruning
            # all successors here would make the bounded search incomplete.
            for index, choice in enumerate(state):
                next_choice = choice + 1
                if next_choice >= len(option_lists[index]):
                    continue
                next_state = (
                    state[:index]
                    + (next_choice,)
                    + state[index + 1 :]
                )
                if next_state in seen_states:
                    continue
                seen_states.add(next_state)
                push_state(next_state)

            local_ports = [
                (term.key, side)
                for term, side in zip(operation.terms, assignment)
                if term.key is not None and side is not None
            ]
            if len(local_ports) != len(set(local_ports)):
                continue
            local_port_set = set(local_ports)
            local_axes: dict[PatchKey, str] = {}
            valid = True
            for key, side in local_ports:
                axis = _side_axis(side)
                previous = local_axes.setdefault(key, axis)
                if previous != axis:
                    valid = False
                    break
                contact = _add(positions[key], _SIDE_VECTOR[side])
                if contact not in patch_cells:
                    continue
                reciprocal = _OPPOSITE_SIDE[side]
                if not any(
                    (other_key, reciprocal) in local_port_set
                    for other_key in terminal_keys_by_position.get(
                        contact, ()
                    )
                ):
                    # A patch center can double as a contact only for a direct
                    # edge selected reciprocally by both terminal patches.
                    valid = False
                    break
            if valid:
                yield assignment

    for assignment in compatible_assignments():
        terminals: list[TerminalConnection | None] = []
        nodes: set[Cell] = set()
        edges: set[Edge] = set()
        local_ports: set[tuple[PatchKey, str]] = set()
        local_axes: dict[PatchKey, str] = {}
        magic_indices: list[int] = []
        valid = True

        for index, (term, side) in enumerate(
            zip(operation.terms, assignment)
        ):
            if term.kind == "magic":
                magic_indices.append(index)
                terminals.append(None)
                continue
            if term.key is None:
                valid = False
                break
            patch_position = positions[term.key]
            if side is None:
                terminals.append(
                    TerminalConnection(
                        operand=term.operand,
                        pauli=term.pauli,
                        kind=term.kind,
                        patch_position=patch_position,
                        side=None,
                        contact_cell=None,
                        external=False,
                        boundary=None,
                    )
                )
                continue
            contact = _add(patch_position, _SIDE_VECTOR[side])
            edge = _canonical_edge(patch_position, contact)
            if edge in used_edges:
                valid = False
                break
            local_ports.add((term.key, side))
            local_axes[term.key] = _side_axis(side)
            nodes.update((patch_position, contact))
            edges.add(edge)
            terminals.append(
                TerminalConnection(
                    operand=term.operand,
                    pauli=term.pauli,
                    kind=term.kind,
                    patch_position=patch_position,
                    side=side,
                    contact_cell=contact,
                    external=False,
                    boundary=term.boundary,
                )
            )
        if not valid:
            continue

        root_cell = next(
            (
                positions[term.key]
                for term in operation.terms
                if term.kind == "ancilla"
                and term.key is not None
                and term.key in positions
            ),
            next(
                (
                    positions[term.key]
                    for term in operation.terms
                    if term.key is not None
                    and term.key in positions
                ),
                None,
            ),
        )
        connected = _connect_terminal_components(
            nodes,
            edges,
            root_cell=root_cell,
            patch_cells=patch_cells,
            bounds=bounds,
            blocked_cells=patch_cells | used_route_cells,
            blocked_edges=used_edges,
        )
        if connected is None:
            continue
        nodes, edges = connected

        unavailable_exits: set[Cell] = set()
        for magic_index in magic_indices:
            targets = (
                _box_perimeter(bounds)
                - patch_cells
                - used_route_cells
                - unavailable_exits
            )
            own_perimeter = (nodes - patch_cells) & targets
            if own_perimeter:
                exit_cell = min(own_perimeter)
            else:
                sources = nodes - patch_cells
                if not sources:
                    valid = False
                    break
                path = _astar_path(
                    sources,
                    targets,
                    bounds=bounds,
                    blocked_cells=patch_cells | used_route_cells,
                    blocked_edges=used_edges,
                )
                if path is None:
                    valid = False
                    break
                nodes.update(path)
                edges.update(
                    _canonical_edge(left, right)
                    for left, right in zip(path, path[1:])
                )
                exit_cell = path[-1]
            side = _exit_side(exit_cell, bounds)
            if side is None:
                valid = False
                break
            unavailable_exits.add(exit_cell)
            term = operation.terms[magic_index]
            terminals[magic_index] = TerminalConnection(
                operand=term.operand,
                pauli=term.pauli,
                kind="magic",
                patch_position=None,
                side=side,
                contact_cell=exit_cell,
                external=True,
                boundary=term.boundary,
            )
        if not valid or any(terminal is None for terminal in terminals):
            continue

        connection = RoutedConnection(
            measurement_id=operation.measurement_id,
            label=operation.label,
            gadget_id=operation.gadget_id,
            stage=operation.stage,
            stages=operation.stages,
            ancilla_column=operation.ancilla_column,
            terminals=tuple(
                terminal
                for terminal in terminals
                if terminal is not None
            ),
            pipe_cells=tuple(sorted(nodes)),
            pipe_edges=tuple(sorted(edges)),
            is_magic=bool(magic_indices),
            note=operation.note,
        )
        # Compatible states are yielded in deterministic preference order.
        # Routing the first feasible state immediately avoids evaluating every
        # remaining high-arity combination merely to improve path length.
        return connection, local_ports, local_axes
    return None


def _operation_route_priority(
    operation: _Operation,
    *,
    final_measurement: Mapping[int, int],
    data_positions: Mapping[int, Cell],
) -> tuple[int, int, int, int]:
    final = (
        0
        if final_measurement.get(operation.gadget_id)
        == operation.measurement_id
        else 1
    )
    terminal_count = sum(
        term.boundary is not None
        for term in operation.terms
        if term.kind != "magic"
    )
    data = [
        data_positions[term.key[1]]
        for term in operation.terms
        if term.kind == "data" and term.key is not None
    ]
    span = 0
    if data:
        box = _bbox(data)
        span = box.width + box.height
    return final, -terminal_count, -span, operation.measurement_id


def _validated_routing_options(
    *,
    spacing: int,
    data_spacing: int | None,
    routing_margin: int,
    placement_margin: int | None,
    max_physical_layers: int,
    max_layers: int | None,
    max_port_combinations: int,
    max_ancilla_candidates_per_layer: int,
) -> tuple[int, int, int, int, int, int]:
    """Validate aliases and return canonical integer routing options."""

    if data_spacing is not None:
        data_spacing = _integer(data_spacing, "data_spacing")
        if spacing != 3 and spacing != data_spacing:
            raise ValueError("spacing and data_spacing disagree")
        spacing = data_spacing
    spacing = _integer(spacing, "spacing")
    if spacing < 2:
        raise ValueError("spacing must be at least 2")
    routing_margin = _integer(routing_margin, "routing_margin")
    if routing_margin < 1:
        raise ValueError("routing_margin must be positive")
    if placement_margin is None:
        placement_margin = routing_margin
    placement_margin = _integer(
        placement_margin, "placement_margin"
    )
    if placement_margin < 1:
        raise ValueError("placement_margin must be positive")
    if max_layers is not None:
        max_layers = _integer(max_layers, "max_layers")
        if (
            max_physical_layers != 1000
            and max_physical_layers != max_layers
        ):
            raise ValueError(
                "max_layers and max_physical_layers disagree"
            )
        max_physical_layers = max_layers
    max_physical_layers = _integer(
        max_physical_layers, "max_physical_layers"
    )
    if max_physical_layers < 1:
        raise ValueError("max_physical_layers must be positive")
    max_port_combinations = _integer(
        max_port_combinations, "max_port_combinations"
    )
    if max_port_combinations < 1:
        raise ValueError("max_port_combinations must be positive")
    max_ancilla_candidates_per_layer = _integer(
        max_ancilla_candidates_per_layer,
        "max_ancilla_candidates_per_layer",
    )
    if max_ancilla_candidates_per_layer < 1:
        raise ValueError(
            "max_ancilla_candidates_per_layer must be positive"
        )

    return (
        spacing,
        routing_margin,
        placement_margin,
        max_physical_layers,
        max_port_combinations,
        max_ancilla_candidates_per_layer,
    )


def route_parallel_schedule(
    parallel_schedule: Any,
    *,
    spacing: int = 3,
    data_spacing: int | None = None,
    routing_margin: int = 3,
    placement_margin: int | None = None,
    data_patches: int | Iterable[int] | None = None,
    data_positions: Mapping[Any, Any] | None = None,
    data_orientations: Mapping[Any, Any] | None = None,
    max_physical_layers: int = 1000,
    max_layers: int | None = None,
    max_port_combinations: int = 32,
    max_ancilla_candidates_per_layer: int = 16,
) -> RoutingResult:
    """Route a parallel schedule with fixed data and lifetime-local ancillas.

    Data patches use the automatic near-square snake placement unless explicit
    positions are supplied.  Every internal ``gadget_id`` creates a distinct
    ancilla patch.  Each physical layer takes a frozen snapshot of all
    dependency-ready measurements whose logical source time has arrived.
    Failed nets are deferred, while independent measurements from later
    logical layers may be routed in the same physical layer.

    ``routing_margin`` defines the finite routing canvas around the initial
    data footprint.  Successful routes and ancilla patches expand the reported
    footprint only as far as the cells they actually use.  Magic-state nets
    terminate on the perimeter of that canvas and are supplied from outside.
    max_port_combinations is a strict bound on all face-assignment states
    popped by the best-first search for one routing attempt, including states
    rejected by compatibility checks.  Compatible states are routed
    immediately in preference order and the first success is accepted.  Raise
    the bound for a wider search; every A* path that is considered remains an
    exact shortest path.
    ``max_ancilla_candidates_per_layer`` soft-bounds the number of ranked
    ancilla position groups tried for one measurement in one physical layer.
    The two orientations at one position count as one group, and all positions
    tied at a started Manhattan-distance sum are finished even if that crosses
    the bound.  Positions occupied by a live patch or by a pipe already routed
    in the current layer are skipped without counting as routing failures.  If
    every otherwise-available position in one distance bucket fails both
    current routes, the measurement is deferred without trying a farther
    distance.  A farther bucket is considered when the current bucket contained
    an occupied position, or when a current route existed but its required
    future faces were blocked.  Future measurements are not routed and no
    connected-component search is run.

    Schedules containing both magic-state and internal-ancilla operands first
    use connectivity-preserving ancilla parking sites.  If that complete
    attempt raises :class:`RoutingError`, all attempt-local state is discarded
    and routing restarts with the original ``pyzx_routing_new`` placement
    policy.  Argument-validation and schedule-normalization errors are not
    retried.
    """

    (
        spacing,
        routing_margin,
        placement_margin,
        max_physical_layers,
        max_port_combinations,
        max_ancilla_candidates_per_layer,
    ) = _validated_routing_options(
        spacing=spacing,
        data_spacing=data_spacing,
        routing_margin=routing_margin,
        placement_margin=placement_margin,
        max_physical_layers=max_physical_layers,
        max_layers=max_layers,
        max_port_combinations=max_port_combinations,
        max_ancilla_candidates_per_layer=(
            max_ancilla_candidates_per_layer
        ),
    )
    normalized = _normalize_schedule(parallel_schedule)
    if data_patches is not None and not isinstance(data_patches, int):
        data_patches = tuple(data_patches)
    normalized_operations = tuple(
        operation
        for layer in normalized.layers
        for operation in layer.operations
    )
    use_magic_backbone = any(
        term.kind == "magic"
        for operation in normalized_operations
        for term in operation.terms
    ) and any(
        term.kind == "ancilla"
        for operation in normalized_operations
        for term in operation.terms
    )

    def run_attempt(reserve_magic_backbone: bool) -> RoutingResult:
        return _route_parallel_schedule_once(
            parallel_schedule,
            normalized=normalized,
            reserve_magic_backbone=reserve_magic_backbone,
            spacing=spacing,
            routing_margin=routing_margin,
            placement_margin=placement_margin,
            data_patches=data_patches,
            data_positions=data_positions,
            data_orientations=data_orientations,
            max_physical_layers=max_physical_layers,
            max_port_combinations=max_port_combinations,
            max_ancilla_candidates_per_layer=(
                max_ancilla_candidates_per_layer
            ),
        )

    if not use_magic_backbone:
        return run_attempt(False)

    try:
        return run_attempt(True)
    except RoutingError as primary_error:
        try:
            return run_attempt(False)
        except RoutingError as fallback_error:
            raise fallback_error from primary_error


def _route_parallel_schedule_once(
    parallel_schedule: Any,
    *,
    normalized: _NormalizedSchedule,
    reserve_magic_backbone: bool,
    spacing: int,
    routing_margin: int,
    placement_margin: int,
    data_patches: int | Iterable[int] | None = None,
    data_positions: Mapping[Any, Any] | None = None,
    data_orientations: Mapping[Any, Any] | None = None,
    max_physical_layers: int,
    max_port_combinations: int,
    max_ancilla_candidates_per_layer: int,
) -> RoutingResult:
    """Run one clean routing attempt using the selected placement policy."""

    source_times = tuple(layer.time for layer in normalized.layers)
    patch_ids = _normalize_requested_data_ids(
        parallel_schedule, normalized, data_patches
    )
    if not patch_ids:
        raise RoutingError("The schedule contains no data patches")
    fixed_data = _dynamic_data_positions(
        patch_ids,
        spacing=spacing,
        supplied=data_positions,
    )
    initial_orientations = _dynamic_data_orientations(
        patch_ids, data_orientations
    )
    source_orientations = _orientation_snapshots(
        parallel_schedule,
        patch_ids,
        initial_orientations,
        source_times,
    )

    initial_bbox = _bbox(fixed_data.values())
    canvas_margin = max(routing_margin, placement_margin)
    canvas = _expanded_box(initial_bbox, canvas_margin)
    ancilla_names = _ancilla_names(normalized)
    demands = _gadget_demands(normalized, source_orientations)

    operations = [
        operation
        for layer in normalized.layers
        for operation in layer.operations
    ]
    internal_operations = [
        operation
        for operation in operations
        if any(term.kind == "ancilla" for term in operation.terms)
    ]
    internal_by_gadget: dict[int, list[_Operation]] = defaultdict(list)
    for operation in internal_operations:
        internal_by_gadget[operation.gadget_id].append(operation)
    final_measurement = {
        gadget: max(
            gadget_operations,
            key=lambda operation: (
                operation.time,
                operation.stage,
                operation.measurement_id,
            ),
        ).measurement_id
        for gadget, gadget_operations in internal_by_gadget.items()
    }

    # The first magic-state attempt reserves ancilla parking sites whose
    # removal leaves a connected routing backbone and enough perimeter access.
    # Disabling that reservation reproduces the original router policy.
    has_magic = any(
        term.kind == "magic"
        for operation in operations
        for term in operation.terms
    )
    reserved_site_set: frozenset[Cell] | None = None
    if reserve_magic_backbone and has_magic and internal_operations:
        slot_owners = {
            operation.ancilla_column
            for operation in internal_operations
        }
        maximum_magic_terms = max(
            (
                sum(term.kind == "magic" for term in operation.terms)
                for operation in operations
            ),
            default=0,
        )
        requested_canvas_margin = canvas_margin
        backbone_margin_limit = (
            requested_canvas_margin + len(slot_owners) + 2
        )
        reserved_sites: tuple[Cell, ...] | None = None
        for effective_margin in range(
            requested_canvas_margin,
            backbone_margin_limit + 1,
        ):
            candidate_canvas = _expanded_box(initial_bbox, effective_margin)
            reserved_sites = _connected_ancilla_sites(
                candidate_canvas,
                set(fixed_data.values()),
                len(slot_owners),
                minimum_perimeter_capacity=maximum_magic_terms,
            )
            if reserved_sites is not None:
                canvas = candidate_canvas
                canvas_margin = effective_margin
                break
        if reserved_sites is None:
            raise RoutingError(
                "Cannot reserve connectivity-preserving ancilla parking "
                "sites for a schedule containing magic-state operands. "
                "Increase routing_margin/placement_margin or repair the "
                "explicit data layout."
            )
        reserved_site_set = frozenset(reserved_sites)

    operations_by_time = {
        layer.time: layer.operations for layer in normalized.layers
    }
    internal_by_time = {
        layer.time: tuple(
            operation
            for operation in layer.operations
            if any(term.kind == "ancilla" for term in operation.terms)
        )
        for layer in normalized.layers
    }

    live_ancillas: dict[int, _LiveAncilla] = {}
    all_ancillas: dict[int, _LiveAncilla] = {}
    completed_measurements: set[int] = set()
    completed_node_ids: set[int] = set()
    unfinished_operations = {
        operation.node_id: operation for operation in operations
    }
    pending_events = {
        event.node_id: event for event in normalized.events
    }
    orientation_state = dict(initial_orientations)
    drafts: list[_LayerDraft] = []
    physical_time = 0

    CandidateSpec = tuple[tuple[Any, ...], Cell, int]
    CandidateGroup = tuple[CandidateSpec, ...]
    CandidateEnvironment = tuple[
        tuple[tuple[int, Cell, int], ...],
        frozenset[int],
        tuple[tuple[int, int], ...],
    ]
    candidate_group_cache: dict[int, tuple[CandidateGroup, ...]] = {}
    candidate_cursor: dict[int, int] = {}
    candidate_environment: dict[int, CandidateEnvironment] = {}

    def ranked_candidate_groups(
        gadget_id: int,
    ) -> tuple[CandidateGroup, ...]:
        """Return a stable position ranking independent of transient routes."""

        cached = candidate_group_cache.get(gadget_id)
        if cached is not None:
            return cached
        candidates = _ancilla_placement_candidates(
            gadget_id,
            demands=demands,
            data_positions=fixed_data,
            # Live patches and current-layer pipes are filtered while trying a
            # batch.  Excluding only fixed data keeps cursor indices stable.
            occupied_patches=set(fixed_data.values()),
            canvas=canvas,
        )
        if reserved_site_set is not None:
            candidates = tuple(
                candidate
                for candidate in candidates
                if candidate[1] in reserved_site_set
            )
            if not candidates:
                raise RoutingError(
                    "Connected routing backbone has no legal reserved site "
                    f"for ancilla gadget {gadget_id}"
                )
        grouped: dict[Cell, list[CandidateSpec]] = {}
        for score, position, orientation in candidates:
            grouped.setdefault(position, []).append(
                (score, position, orientation)
            )
        cached = tuple(tuple(group) for group in grouped.values())
        candidate_group_cache[gadget_id] = cached
        return cached

    def candidate_environment_signature(
        orientations: Mapping[int, int],
    ) -> CandidateEnvironment:
        """Describe every persistent fact used to reject a candidate."""

        return (
            tuple(
                sorted(
                    (
                        gadget,
                        ancilla.position,
                        ancilla.orientation,
                    )
                    for gadget, ancilla in live_ancillas.items()
                )
            ),
            frozenset(completed_measurements),
            tuple(sorted(orientations.items())),
        )

    def drain_ready_events(max_after_time: int) -> tuple[_Event, ...]:
        """Apply every dependency-ready zero-time event at this boundary."""

        applied: list[_Event] = []
        while True:
            ready_events = sorted(
                (
                    event
                    for event in pending_events.values()
                    if event.after_time <= max_after_time
                    and completed_node_ids.issuperset(
                        event.dependency_node_ids
                    )
                ),
                key=lambda event: (
                    event.after_time,
                    event.target_instruction,
                    event.node_id,
                ),
            )
            if not ready_events:
                break
            for event in ready_events:
                if event.kind.startswith("PREPARE"):
                    orientation_state[event.patch] = (
                        initial_orientations[event.patch]
                    )
                elif event.kind.startswith("H"):
                    orientation_state[event.patch] = (
                        90 - orientation_state[event.patch]
                    )
                elif event.kind != "RELEASE":
                    raise ScheduleAdapterError(
                        f"Unsupported zero-time event {event.kind!r}"
                    )
                completed_node_ids.add(event.node_id)
                pending_events.pop(event.node_id)
                applied.append(event)
        return tuple(applied)

    # Input preparation and input-H events occur before physical layer one.
    drain_ready_events(0)

    def future_required_faces_are_available(
        candidate_ancillas: Mapping[int, _LiveAncilla],
        *,
        assumed_completed: Iterable[int] = (),
    ) -> bool:
        """Check future terminal faces without searching for future paths."""

        simulated_done = set(completed_measurements)
        simulated_done.update(assumed_completed)
        simulated_live = {
            gadget: ancilla
            for gadget, ancilla in candidate_ancillas.items()
            if final_measurement.get(gadget) not in simulated_done
        }

        for time in source_times:
            positions: dict[PatchKey, Cell] = {
                ("data", patch): position
                for patch, position in fixed_data.items()
            }
            positions.update(
                {
                    ("ancilla", gadget): ancilla.position
                    for gadget, ancilla in simulated_live.items()
                }
            )
            orientations: dict[PatchKey, int] = {
                ("data", patch): orientation
                for patch, orientation
                in source_orientations[time].items()
            }
            orientations.update(
                {
                    ("ancilla", gadget): ancilla.orientation
                    for gadget, ancilla in simulated_live.items()
                }
            )
            key_by_position = {
                position: key for key, position in positions.items()
            }
            for operation in operations_by_time.get(time, ()):
                if operation.measurement_id in simulated_done:
                    continue
                for term in operation.terms:
                    if (
                        term.kind == "magic"
                        or term.key is None
                        or term.boundary is None
                        or term.key not in positions
                    ):
                        continue
                    open_face = False
                    for side in _sides_for_boundary(
                        term.boundary,
                        orientations[term.key],
                    ):
                        contact = _add(
                            positions[term.key],
                            _SIDE_VECTOR[side],
                        )
                        if not _contains(canvas, contact):
                            continue
                        occupant = key_by_position.get(contact)
                        if occupant is None:
                            open_face = True
                            break
                        reciprocal = _OPPOSITE_SIDE[side]
                        if any(
                            other.key == occupant
                            and other.boundary is not None
                            and reciprocal
                            in _sides_for_boundary(
                                other.boundary,
                                orientations[occupant],
                            )
                            for other in operation.terms
                        ):
                            open_face = True
                            break
                    if not open_face:
                        return False

            # Face availability is the only lookahead.  Once every positioned
            # terminal at this source time passes it, assume those live-gadget
            # stages eventually complete and release any final-stage patches.
            for operation in internal_by_time.get(time, ()):
                if (
                    operation.measurement_id in simulated_done
                    or operation.gadget_id not in simulated_live
                ):
                    continue
                simulated_done.add(operation.measurement_id)
                if (
                    final_measurement.get(operation.gadget_id)
                    == operation.measurement_id
                ):
                    simulated_live.pop(operation.gadget_id, None)
        return True

    source_depth = len(normalized.layers)
    latest_event_boundary = max(
        (event.after_time for event in normalized.events),
        default=0,
    )
    minimum_depth = max(source_depth, latest_event_boundary, 1)

    while (
        unfinished_operations
        or pending_events
        or physical_time < minimum_depth
    ):
        physical_time += 1
        if physical_time > max_physical_layers:
            unresolved = ", ".join(
                f"m{operation.measurement_id}"
                for operation in sorted(
                    unfinished_operations.values(),
                    key=lambda operation: operation.measurement_id,
                )
            )
            suffix = (
                f" with unresolved measurements: {unresolved}"
                if unresolved
                else ""
            )
            raise RoutingError(
                "Routing exceeded max_physical_layers" + suffix
            )

        # Freeze readiness before routing anything.  A measurement completed
        # in this layer can unlock an event at the boundary, but never another
        # measurement in the same simultaneous physical layer.
        completed_before_layer = frozenset(completed_node_ids)
        ready_operations = [
            operation
            for operation in unfinished_operations.values()
            if operation.time <= physical_time
            and completed_before_layer.issuperset(
                operation.dependency_node_ids
            )
        ]
        ordered = sorted(
            ready_operations,
            key=lambda operation: (
                operation.time,
                *_operation_route_priority(
                    operation,
                    final_measurement=final_measurement,
                    data_positions=fixed_data,
                ),
            ),
        )
        current_orientations = dict(orientation_state)
        for operation in ordered:
            expected = source_orientations[operation.time]
            for term in operation.terms:
                if term.kind != "data" or term.key is None:
                    continue
                patch = term.key[1]
                if current_orientations[patch] != expected[patch]:
                    raise RoutingError(
                        f"Dependency metadata makes m"
                        f"{operation.measurement_id} ready with q{patch} at "
                        f"{current_orientations[patch]} degrees; its logical "
                        f"layer requires {expected[patch]} degrees"
                    )

        used_route_cells: set[Cell] = set()
        used_edges: set[Edge] = set()
        used_ports: set[tuple[PatchKey, str]] = set()
        used_patch_axes: dict[PatchKey, str] = {}
        connections: list[RoutedConnection] = []
        successful_operations: list[_Operation] = []
        release_after_layer: set[int] = set()
        candidate_search_pending = False

        for operation in ordered:
            has_internal = any(
                term.kind == "ancilla"
                for term in operation.terms
            )
            new_ancilla = (
                has_internal
                and operation.gadget_id not in live_ancillas
            )
            if (
                new_ancilla
                and operation.ancilla_column is not None
                and any(
                    ancilla.column == operation.ancilla_column
                    for ancilla in live_ancillas.values()
                )
            ):
                # Normalized schedules add an explicit dependency between
                # consecutive owners of a scheduler column.  Keep this guard
                # as a defensive invariant for hand-built schedules.
                continue

            placement_groups: list[
                list[
                    tuple[
                        tuple[Any, ...],
                        _LiveAncilla | None,
                    ]
                ]
            ] = [[((), None)]]
            canonical_groups: tuple[CandidateGroup, ...] = ()
            if new_ancilla:
                canonical_groups = ranked_candidate_groups(
                    operation.gadget_id
                )
                environment = candidate_environment_signature(
                    current_orientations
                )
                if (
                    candidate_environment.get(operation.node_id)
                    != environment
                ):
                    # Revisit the ranking whenever a persistent blocker,
                    # completion, or data orientation has changed.
                    candidate_environment[operation.node_id] = environment
                    candidate_cursor[operation.node_id] = 0

            RoutedOption = tuple[
                tuple[Any, ...],
                _LiveAncilla | None,
                RoutedConnection,
                set[tuple[PatchKey, str]],
                dict[PatchKey, str],
                set[Cell],
            ]

            def try_placements(
                options: Sequence[
                    tuple[
                        tuple[Any, ...],
                        _LiveAncilla | None,
                    ]
                ],
            ) -> list[RoutedOption]:
                routed_options: list[RoutedOption] = []
                for placement_score, proposed in options:
                    if (
                        proposed is not None
                        and proposed.position in used_route_cells
                    ):
                        continue
                    candidate_ancillas = dict(live_ancillas)
                    if proposed is not None:
                        candidate_ancillas[
                            operation.gadget_id
                        ] = proposed
                    positions: dict[PatchKey, Cell] = {
                        ("data", patch): position
                        for patch, position in fixed_data.items()
                    }
                    positions.update(
                        {
                            ("ancilla", gadget): ancilla.position
                            for gadget, ancilla
                            in candidate_ancillas.items()
                        }
                    )
                    orientations: dict[PatchKey, int] = {
                        ("data", patch): orientation
                        for patch, orientation
                        in current_orientations.items()
                    }
                    orientations.update(
                        {
                            ("ancilla", gadget): ancilla.orientation
                            for gadget, ancilla
                            in candidate_ancillas.items()
                        }
                    )
                    candidate_patch_cells = set(positions.values())
                    routed = _route_operation_dynamic(
                        operation,
                        positions=positions,
                        orientations=orientations,
                        bounds=canvas,
                        patch_cells=candidate_patch_cells,
                        used_route_cells=used_route_cells,
                        used_edges=used_edges,
                        used_ports=used_ports,
                        used_patch_axes=used_patch_axes,
                        max_port_combinations=max_port_combinations,
                    )
                    if routed is None:
                        continue
                    connection, new_ports, new_axes = routed
                    routed_options.append((
                        (
                            connection.length,
                            connection.bends,
                            placement_score[1:],
                            (
                                proposed.position
                                if proposed is not None
                                else ()
                            ),
                            (
                                proposed.orientation
                                if proposed is not None
                                else -1
                            ),
                        ),
                        proposed,
                        connection,
                        new_ports,
                        new_axes,
                        candidate_patch_cells,
                    ))
                return routed_options

            routed_options: list[RoutedOption] = []
            if not new_ancilla:
                routed_options = try_placements(placement_groups[0])
            else:
                needs_face_guard = (
                    final_measurement.get(operation.gadget_id)
                    != operation.measurement_id
                )

                def face_guarded(
                    options: Sequence[RoutedOption],
                ) -> list[RoutedOption]:
                    if not needs_face_guard:
                        return list(options)
                    accepted: list[RoutedOption] = []
                    for option in options:
                        proposed = option[1]
                        if proposed is None:
                            continue
                        future_ancillas = dict(live_ancillas)
                        future_ancillas[operation.gadget_id] = proposed
                        if future_required_faces_are_available(
                            future_ancillas,
                            assumed_completed=(
                                operation.measurement_id,
                            ),
                        ):
                            accepted.append(option)
                    return accepted

                live_positions = {
                    ancilla.position
                    for ancilla in live_ancillas.values()
                }
                group_index = min(
                    candidate_cursor.get(operation.node_id, 0),
                    len(canonical_groups),
                )
                attempted_groups = 0
                deferred_after_distance_failure = False
                first_pipe_blocked_index: int | None = None
                while group_index < len(canonical_groups):
                    if (
                        attempted_groups
                        >= max_ancilla_candidates_per_layer
                    ):
                        break

                    bucket_start = group_index
                    # score[0] is the summed Manhattan distance.  A position
                    # group contains both orientations and is ranked by the
                    # smaller of their two distance scores.
                    bucket_distance = canonical_groups[
                        bucket_start
                    ][0][0][0]
                    bucket_end = bucket_start
                    while (
                        bucket_end < len(canonical_groups)
                        and canonical_groups[bucket_end][0][0][0]
                        == bucket_distance
                    ):
                        bucket_end += 1

                    bucket_had_occupancy_skip = False
                    bucket_had_current_route = False
                    while group_index < bucket_end:
                        canonical_group = canonical_groups[group_index]
                        position = canonical_group[0][1]
                        occupied_by_live_patch = position in live_positions
                        occupied_by_pipe = position in used_route_cells
                        if occupied_by_live_patch or occupied_by_pipe:
                            # Dynamic occupancy is not a routing failure.  Skip
                            # this position without consuming the candidate
                            # budget, and keep searching this or a farther
                            # Manhattan-distance bucket.  The environment
                            # signature resets the cursor when a live patch is
                            # placed or released; current-layer pipes disappear
                            # at the next physical-layer boundary.
                            bucket_had_occupancy_skip = True
                            if (
                                occupied_by_pipe
                                and first_pipe_blocked_index is None
                            ):
                                first_pipe_blocked_index = group_index
                            group_index += 1
                            continue

                        placement_group = [
                            (
                                score,
                                _LiveAncilla(
                                    gadget_id=operation.gadget_id,
                                    name=ancilla_names.get(
                                        operation.gadget_id,
                                        f"ancilla_g{operation.gadget_id}",
                                    ),
                                    position=candidate_position,
                                    orientation=orientation,
                                    column=operation.ancilla_column,
                                    born_layer=physical_time,
                                ),
                            )
                            for score, candidate_position, orientation
                            in canonical_group
                        ]
                        attempted_groups += 1

                        current_options = try_placements(placement_group)
                        if not current_options:
                            group_index += 1
                            continue

                        bucket_had_current_route = True
                        routed_options = face_guarded(current_options)
                        if routed_options:
                            candidate_cursor.pop(operation.node_id, None)
                            candidate_environment.pop(
                                operation.node_id, None
                            )
                            break
                        group_index += 1

                    if routed_options:
                        break
                    if (
                        not bucket_had_current_route
                        and not bucket_had_occupancy_skip
                    ):
                        # Every position tied at this Manhattan distance failed
                        # in both orientations.  Occupied positions do not count
                        # toward that conclusion.  Retry this distance bucket
                        # only after the next physical-layer boundary.
                        resume_index = bucket_start
                        if first_pipe_blocked_index is not None:
                            resume_index = min(
                                resume_index,
                                first_pipe_blocked_index,
                            )
                        candidate_cursor[operation.node_id] = resume_index
                        deferred_after_distance_failure = True
                        break
                    # Occupancy prevented a complete route-failure verdict, or
                    # at least one current route existed but every routed
                    # orientation failed the face guard.  Continue with the
                    # next, farther distance bucket.

                if (
                    not routed_options
                    and not deferred_after_distance_failure
                ):
                    # The candidate limit is a soft bound: once a Manhattan
                    # distance bucket starts, every tied position is finished.
                    # A later bucket resumes at its first position next layer.
                    resume_index = group_index
                    if first_pipe_blocked_index is not None:
                        # Current-layer pipes vanish at the layer boundary, but
                        # are not part of the persistent environment signature.
                        # Revisit the first pipe-blocked candidate next layer.
                        resume_index = min(
                            resume_index,
                            first_pipe_blocked_index,
                        )
                    candidate_cursor[operation.node_id] = resume_index
                    if resume_index < len(canonical_groups):
                        candidate_search_pending = True
            if not routed_options:
                continue

            (
                _,
                proposed,
                connection,
                new_ports,
                new_axes,
                patch_cells,
            ) = min(routed_options, key=lambda item: item[0])
            if proposed is not None:
                live_ancillas[operation.gadget_id] = proposed
                all_ancillas[operation.gadget_id] = proposed
            connections.append(connection)
            successful_operations.append(operation)
            completed_measurements.add(connection.measurement_id)
            used_ports.update(new_ports)
            used_patch_axes.update(new_axes)
            connection_nonpatch = (
                set(connection.pipe_cells) - patch_cells
            )
            used_route_cells.update(connection_nonpatch)
            used_edges.update(connection.pipe_edges)
            if (
                has_internal
                and final_measurement.get(operation.gadget_id)
                == operation.measurement_id
            ):
                release_after_layer.add(operation.gadget_id)

        present_ancillas = set(live_ancillas)
        patch_cells = set(fixed_data.values()) | {
            ancilla.position
            for ancilla in live_ancillas.values()
        }
        occupied = patch_cells | used_route_cells
        for gadget in release_after_layer:
            live_ancillas[gadget].death_layer = physical_time

        # Commit all successful measurements simultaneously, then apply the
        # dependency-ready zero-time events at this layer boundary.
        for operation in successful_operations:
            completed_node_ids.add(operation.node_id)
            unfinished_operations.pop(operation.node_id)
        applied_events = drain_ready_events(physical_time)
        h_after = tuple(
            event.text
            for event in applied_events
            if event.kind.startswith("H")
        )
        lifecycle_after = tuple(
            event.text
            for event in applied_events
            if event.kind.startswith("PREPARE")
            or event.kind == "RELEASE"
        )

        drafts.append(
            _LayerDraft(
                time=physical_time,
                data_orientations=tuple(
                    sorted(current_orientations.items())
                ),
                ancilla_ids=tuple(sorted(present_ancillas)),
                connections=tuple(
                    sorted(
                        connections,
                        key=lambda connection: connection.measurement_id,
                    )
                ),
                h_after=h_after,
                lifecycle_after=lifecycle_after,
                event_node_ids_after=tuple(
                    event.node_id for event in applied_events
                ),
                occupied_cells=tuple(sorted(occupied)),
            )
        )
        for gadget in release_after_layer:
            del live_ancillas[gadget]

        if not successful_operations and not applied_events:
            has_future_boundary = (
                candidate_search_pending
                or physical_time < minimum_depth
                or any(
                    operation.time > physical_time
                    for operation in unfinished_operations.values()
                )
                or any(
                    event.after_time > physical_time
                    for event in pending_events.values()
                )
            )
            if (
                (unfinished_operations or pending_events)
                and not has_future_boundary
            ):
                if ordered:
                    unresolved = ", ".join(
                        f"m{operation.measurement_id}"
                        for operation in ordered
                    )
                    raise RoutingError(
                        "No ready measurement can be routed and no future "
                        "logical boundary can change the geometry: "
                        f"{unresolved}. Increase routing_margin."
                    )
                unresolved_nodes = sorted(
                    [
                        operation.node_id
                        for operation in unfinished_operations.values()
                    ]
                    + list(pending_events)
                )
                raise RoutingError(
                    "Dependency deadlock among DAG nodes "
                    f"{unresolved_nodes}"
                )

    # Any malformed schedule that never reaches an ancilla's final operation is
    # rejected instead of silently extending that patch beyond the result.
    if live_ancillas:
        raise RoutingError(
            "Unreleased ancilla gadgets remain: "
            + ", ".join(map(str, sorted(live_ancillas)))
        )

    depth = len(drafts)
    layers: list[LayerRouting] = []
    for draft in drafts:
        patches: list[PatchPlacement] = [
            PatchPlacement(
                name=f"q{patch}",
                kind="data",
                position=fixed_data[patch],
                orientation=dict(draft.data_orientations)[patch],
                patch_id=patch,
                gadget_id=None,
                ancilla_column=None,
                birth_time=1,
                death_time=depth,
            )
            for patch in patch_ids
        ]
        for gadget in draft.ancilla_ids:
            ancilla = all_ancillas[gadget]
            patches.append(
                PatchPlacement(
                    name=ancilla.name,
                    kind="ancilla",
                    position=ancilla.position,
                    orientation=ancilla.orientation,
                    patch_id=None,
                    gadget_id=gadget,
                    ancilla_column=ancilla.column,
                    birth_time=ancilla.born_layer,
                    death_time=ancilla.death_layer,
                )
            )
        occupied = draft.occupied_cells
        layers.append(
            LayerRouting(
                time=draft.time,
                patches=tuple(patches),
                connections=draft.connections,
                h_after=draft.h_after,
                lifecycle_after=draft.lifecycle_after,
                occupied_cells=occupied,
                layer_bbox=_bbox(occupied),
                event_node_ids_after=draft.event_node_ids_after,
            )
        )

    spatial_union = {
        cell
        for layer in layers
        for cell in layer.occupied_cells
    }
    final_bbox = _bbox(spatial_union)
    total_route_cells = 0
    total_bends = 0
    occupied_volume = 0
    for layer in layers:
        layer_patch_cells = {
            patch.position for patch in layer.patches
        }
        total_route_cells += len(
            set(layer.occupied_cells) - layer_patch_cells
        )
        total_bends += sum(
            connection.bends for connection in layer.connections
        )
        occupied_volume += len(layer.occupied_cells)

    result = RoutingResult(
        layers=tuple(layers),
        final_bbox=final_bbox,
        depth=depth,
        data_positions=dict(fixed_data),
        # This is the caller-supplied orientation before any after_time=0 H
        # event.  Passing it to pyzx_conversion preserves an input H as a
        # 0->90 worldline transition into the first routed layer.
        data_initial_orientations=dict(initial_orientations),
        parameters={
            "spacing": spacing,
            "data_spacing": spacing,
            "routing_margin": routing_margin,
            "placement_margin": placement_margin,
            "max_physical_layers": max_physical_layers,
            "max_port_combinations": max_port_combinations,
            "max_ancilla_candidates_per_layer": (
                max_ancilla_candidates_per_layer
            ),
            "source_parallel_depth": len(
                _items(
                    _field(parallel_schedule, "slots"),
                    "schedule slots",
                )
            ),
            "initial_patch_width": initial_bbox.width,
            "initial_patch_height": initial_bbox.height,
            "canvas": {
                "x_min": canvas.x_min,
                "x_max": canvas.x_max,
                "y_min": canvas.y_min,
                "y_max": canvas.y_max,
            },
            "boundary_convention": {
                "orientation_0": "N/S=Z,E/W=X",
                "orientation_90": "N/S=X,E/W=Z",
            },
            "magic_supply": "outside_canvas_perimeter",
        },
        total_route_cells=total_route_cells,
        total_bends=total_bends,
        occupied_volume=occupied_volume,
        spatial_union_cells=len(spatial_union),
    )
    validate_routing_result(result, parallel_schedule)
    return result


def _patch_identity(patch: PatchPlacement) -> PatchKey:
    if patch.kind == "data" and patch.patch_id is not None:
        return ("data", patch.patch_id)
    if patch.kind == "ancilla" and patch.gadget_id is not None:
        return ("ancilla", patch.gadget_id)
    raise RoutingError(
        f"Patch {patch.name!r} has incomplete identity metadata"
    )


def _inside_box(cell: Cell, box: BoundingBox) -> bool:
    return (
        box.x_min <= cell[0] <= box.x_max
        and box.y_min <= cell[1] <= box.y_max
    )


def _graph_reachable(
    edges: Iterable[Edge], root: Cell
) -> set[Cell]:
    adjacency: dict[Cell, set[Cell]] = defaultdict(set)
    for left, right in edges:
        adjacency[left].add(right)
        adjacency[right].add(left)
    reached: set[Cell] = set()
    stack = [root]
    while stack:
        cell = stack.pop()
        if cell in reached:
            continue
        reached.add(cell)
        stack.extend(adjacency[cell] - reached)
    return reached


def _layer_h_targets(layer: LayerRouting) -> set[int]:
    targets: set[int] = set()
    for event in layer.h_after:
        matches = re.findall(r"\bq(\d+)\b", str(event))
        if len(matches) != 1:
            raise RoutingError(
                f"Layer {layer.time} has malformed H event {event!r}"
            )
        patch_id = int(matches[0])
        if patch_id in targets:
            targets.remove(patch_id)
        else:
            targets.add(patch_id)
    return targets


def _layer_lifecycle_targets(layer: LayerRouting) -> set[int]:
    targets: set[int] = set()
    for event in layer.lifecycle_after:
        matches = re.findall(r"\bq(\d+)\b", str(event))
        if len(matches) == 1:
            targets.add(int(matches[0]))
    return targets


def validate_routing_result(
    result: RoutingResult,
    parallel_schedule: Any | None = None,
) -> None:
    """Raise :class:`RoutingError` if a routing invariant is violated."""

    if not isinstance(result, RoutingResult):
        raise TypeError("result must be a RoutingResult")
    if not result.layers:
        raise RoutingError("Routing result has no layers")
    if result.depth != len(result.layers):
        raise RoutingError(
            f"Depth {result.depth} disagrees with {len(result.layers)} layers"
        )
    times = tuple(layer.time for layer in result.layers)
    if times != tuple(range(1, len(times) + 1)):
        raise RoutingError(f"Layer times must be 1..depth, got {times}")
    routed_event_ids = [
        node_id
        for layer in result.layers
        for node_id in layer.event_node_ids_after
    ]
    if len(routed_event_ids) != len(set(routed_event_ids)):
        raise RoutingError(
            "A zero-time event appears after multiple physical layers"
        )
    if result.final_bbox.width <= 0 or result.final_bbox.height <= 0:
        raise RoutingError("Final bounding box is empty")

    positions_by_key: dict[PatchKey, Cell] = {}
    orientations_by_key: dict[PatchKey, int] = {}
    appearances: dict[PatchKey, list[int]] = defaultdict(list)
    patches_by_layer: dict[int, dict[PatchKey, PatchPlacement]] = {}
    spatial_union: set[Cell] = set()
    occupied_volume = 0
    route_cell_total = 0
    bend_total = 0

    for layer in result.layers:
        patch_by_position: dict[Cell, PatchPlacement] = {}
        patch_by_key: dict[PatchKey, PatchPlacement] = {}
        for patch in layer.patches:
            key = _patch_identity(patch)
            if key in patch_by_key:
                raise RoutingError(
                    f"Layer {layer.time} repeats patch {key}"
                )
            if patch.position in patch_by_position:
                raise RoutingError(
                    f"Layer {layer.time} overlaps patches at "
                    f"{patch.position}"
                )
            if not _inside_box(patch.position, result.final_bbox):
                raise RoutingError(
                    f"Layer {layer.time} patch {key} lies outside final bbox"
                )
            if patch.orientation not in (0, 90):
                raise RoutingError(
                    f"Layer {layer.time} patch {key} has orientation "
                    f"{patch.orientation}; expected 0 or 90"
                )
            if key in positions_by_key and positions_by_key[key] != patch.position:
                raise RoutingError(
                    f"Patch {key} moves from {positions_by_key[key]} to "
                    f"{patch.position}"
                )
            positions_by_key.setdefault(key, patch.position)
            if key[0] == "ancilla":
                if (
                    key in orientations_by_key
                    and orientations_by_key[key] != patch.orientation
                ):
                    raise RoutingError(
                        f"Ancilla {key} changes orientation"
                    )
                orientations_by_key.setdefault(key, patch.orientation)
            appearances[key].append(layer.time)
            patch_by_position[patch.position] = patch
            patch_by_key[key] = patch
        patches_by_layer[layer.time] = patch_by_key

        patch_cells = set(patch_by_position)
        used_ports: dict[tuple[Cell, str], int] = {}
        used_patch_axes: dict[Cell, str] = {}
        route_owner: dict[Cell, int] = {}
        edge_owner: dict[Edge, int] = {}
        expected_occupied = set(patch_cells)

        for connection in layer.connections:
            edges = tuple(
                _canonical_edge(left, right)
                for left, right in connection.pipe_edges
            )
            if len(set(edges)) != len(edges):
                raise RoutingError(
                    f"Layer {layer.time} measurement "
                    f"{connection.measurement_id} repeats a pipe edge"
                )
            edge_nodes = {
                endpoint for edge in edges for endpoint in edge
            }
            declared_cells = set(connection.pipe_cells)
            if not edge_nodes.issubset(declared_cells):
                raise RoutingError(
                    f"Layer {layer.time} measurement "
                    f"{connection.measurement_id} pipe_cells omits edge nodes"
                )
            for cell in declared_cells:
                if not _inside_box(cell, result.final_bbox):
                    raise RoutingError(
                        f"Layer {layer.time} route cell {cell} lies outside "
                        "the final bbox"
                    )
            terminal_patch_cells: set[Cell] = set()
            terminal_edges: set[Edge] = set()
            spatial_terminals: list[TerminalConnection] = []
            required_nodes: list[Cell] = []
            for terminal in connection.terminals:
                if terminal.kind == "magic":
                    if (
                        terminal.patch_position is not None
                        or terminal.contact_cell is None
                        or terminal.side not in _SIDE_VECTOR
                    ):
                        raise RoutingError(
                            f"Layer {layer.time} measurement "
                            f"{connection.measurement_id} has malformed magic "
                            "terminal"
                        )
                    outside = _add(
                        terminal.contact_cell,
                        _SIDE_VECTOR[terminal.side],
                    )
                    if _inside_box(outside, result.final_bbox):
                        raise RoutingError(
                            f"Magic terminal {terminal.operand} does not exit "
                            "the final perimeter"
                        )
                    required_nodes.append(terminal.contact_cell)
                    continue

                if terminal.patch_position is None:
                    raise RoutingError(
                        f"Terminal {terminal.operand} lacks patch_position"
                    )
                if terminal.patch_position not in patch_cells:
                    raise RoutingError(
                        f"Terminal {terminal.operand} references absent patch "
                        f"{terminal.patch_position}"
                    )
                terminal_patch_cells.add(terminal.patch_position)
                if terminal.side is None:
                    if terminal.contact_cell is not None:
                        raise RoutingError(
                            f"Local terminal {terminal.operand} has a contact"
                        )
                    continue
                if terminal.side not in _SIDE_VECTOR:
                    raise RoutingError(
                        f"Terminal {terminal.operand} has invalid side "
                        f"{terminal.side!r}"
                    )
                expected_contact = _add(
                    terminal.patch_position,
                    _SIDE_VECTOR[terminal.side],
                )
                if terminal.contact_cell != expected_contact:
                    raise RoutingError(
                        f"Terminal {terminal.operand} contact "
                        f"{terminal.contact_cell} does not match side "
                        f"{terminal.side}"
                    )
                if (
                    terminal.boundary is not None
                    and terminal.side
                    not in _sides_for_boundary(
                        terminal.boundary,
                        patch_by_position[
                            terminal.patch_position
                        ].orientation,
                    )
                ):
                    raise RoutingError(
                        f"Terminal {terminal.operand} uses side "
                        f"{terminal.side} incompatible with "
                        f"{terminal.boundary} boundary"
                    )
                port = (terminal.patch_position, terminal.side)
                previous = used_ports.setdefault(
                    port, connection.measurement_id
                )
                if previous != connection.measurement_id:
                    raise RoutingError(
                        f"Layer {layer.time} reuses patch port {port}"
                    )
                terminal_edge = _canonical_edge(
                    terminal.patch_position,
                    terminal.contact_cell,
                )
                terminal_edges.add(terminal_edge)
                spatial_terminals.append(terminal)
                if terminal_edge not in edges:
                    raise RoutingError(
                        f"Measurement {connection.measurement_id} omits "
                        f"terminal edge {terminal_edge}"
                    )
                axis = _side_axis(terminal.side)
                previous_axis = used_patch_axes.setdefault(
                    terminal.patch_position, axis
                )
                if previous_axis != axis:
                    raise RoutingError(
                        f"Layer {layer.time} patch "
                        f"{terminal.patch_position} uses both spatial axes"
                    )
                required_nodes.append(terminal.patch_position)

            for terminal in spatial_terminals:
                if terminal.contact_cell not in patch_cells:
                    continue
                if not any(
                    other.patch_position == terminal.contact_cell
                    and other.contact_cell == terminal.patch_position
                    for other in spatial_terminals
                ):
                    raise RoutingError(
                        f"Measurement {connection.measurement_id} enters "
                        f"patch {terminal.contact_cell} without a reciprocal "
                        "terminal face"
                    )

            for left, right in edges:
                if _manhattan(left, right) != 1:
                    raise RoutingError(
                        f"Layer {layer.time} has non-unit edge "
                        f"{left} -> {right}"
                    )
                if not (
                    _inside_box(left, result.final_bbox)
                    and _inside_box(right, result.final_bbox)
                ):
                    raise RoutingError(
                        f"Layer {layer.time} pipe edge lies outside final bbox"
                    )
                previous_edge = edge_owner.setdefault(
                    (left, right), connection.measurement_id
                )
                if previous_edge != connection.measurement_id:
                    raise RoutingError(
                        f"Layer {layer.time} measurements share edge "
                        f"{left} -> {right}"
                    )
                for endpoint in (left, right):
                    if (
                        endpoint in patch_cells
                        and endpoint not in terminal_patch_cells
                    ):
                        raise RoutingError(
                            f"Measurement {connection.measurement_id} crosses "
                            f"non-terminal patch at {endpoint}"
                        )
                    if (
                        endpoint in patch_cells
                        and (left, right) not in terminal_edges
                    ):
                        raise RoutingError(
                            f"Measurement {connection.measurement_id} uses "
                            f"an undeclared face of patch {endpoint}"
                        )

            if len(required_nodes) > 1:
                if not edges:
                    raise RoutingError(
                        f"Measurement {connection.measurement_id} is "
                        "disconnected"
                    )
                reached = _graph_reachable(edges, required_nodes[0])
                if any(node not in reached for node in required_nodes[1:]):
                    raise RoutingError(
                        f"Measurement {connection.measurement_id} does not "
                        "connect all terminals"
                    )

            nonpatch_cells = declared_cells - patch_cells
            for cell in nonpatch_cells:
                previous_owner = route_owner.setdefault(
                    cell, connection.measurement_id
                )
                if previous_owner != connection.measurement_id:
                    raise RoutingError(
                        f"Layer {layer.time} measurements overlap at {cell}"
                    )
            expected_occupied |= nonpatch_cells
            bend_total += connection.bends

        if set(layer.occupied_cells) != expected_occupied:
            raise RoutingError(
                f"Layer {layer.time} occupied_cells is inconsistent"
            )
        if layer.layer_bbox != _bbox(layer.occupied_cells):
            raise RoutingError(
                f"Layer {layer.time} layer_bbox is inconsistent"
            )
        route_cell_total += len(expected_occupied - patch_cells)
        occupied_volume += len(expected_occupied)
        spatial_union |= expected_occupied

    for key, active_times in appearances.items():
        if key[0] == "ancilla":
            expected = list(range(min(active_times), max(active_times) + 1))
            if active_times != expected:
                raise RoutingError(
                    f"Ancilla {key} has non-contiguous lifetime "
                    f"{active_times}"
                )

    for previous, current in zip(result.layers, result.layers[1:]):
        previous_patches = patches_by_layer[previous.time]
        current_patches = patches_by_layer[current.time]
        h_targets = _layer_h_targets(previous)
        lifecycle_targets = _layer_lifecycle_targets(previous)
        for key in previous_patches.keys() & current_patches.keys():
            if key[0] != "data" or key[1] in lifecycle_targets:
                continue
            expected = previous_patches[key].orientation
            if key[1] in h_targets:
                expected = (expected + 90) % 180
            if current_patches[key].orientation != expected:
                raise RoutingError(
                    f"Data patch q{key[1]} orientation changes from "
                    f"{previous_patches[key].orientation} to "
                    f"{current_patches[key].orientation} without matching H"
                )

    actual_bbox = _bbox(spatial_union)
    if actual_bbox != result.final_bbox:
        raise RoutingError(
            f"Final bbox {result.final_bbox} is not tight; expected "
            f"{actual_bbox}"
        )
    if route_cell_total != result.total_route_cells:
        raise RoutingError(
            "total_route_cells does not match the layer geometry"
        )
    if bend_total != result.total_bends:
        raise RoutingError("total_bends does not match the connections")
    if occupied_volume != result.occupied_volume:
        raise RoutingError("occupied_volume does not match the layers")
    if len(spatial_union) != result.spatial_union_cells:
        raise RoutingError("spatial_union_cells does not match the layers")

    for patch_id, position in result.data_positions.items():
        if positions_by_key.get(("data", patch_id)) != position:
            raise RoutingError(
                f"data_positions entry q{patch_id} is inconsistent"
            )
    for patch_id, orientation in result.data_initial_orientations.items():
        if orientation not in (0, 90):
            raise RoutingError(
                f"Initial orientation for q{patch_id} must be 0 or 90"
            )
        if ("data", patch_id) not in positions_by_key:
            raise RoutingError(
                f"Initial orientation references absent q{patch_id}"
            )

    if parallel_schedule is not None:
        normalized = _normalize_schedule(parallel_schedule)
        expected_operations = [
            operation
            for layer in normalized.layers
            for operation in layer.operations
        ]
        expected_ids = [
            operation.measurement_id
            for operation in expected_operations
        ]
        actual_ids = [
            connection.measurement_id
            for layer in result.layers
            for connection in layer.connections
        ]
        if len(actual_ids) != len(set(actual_ids)):
            raise RoutingError(
                "A scheduled measurement appears in multiple physical layers"
            )
        if set(actual_ids) != set(expected_ids):
            missing = sorted(set(expected_ids) - set(actual_ids))
            extra = sorted(set(actual_ids) - set(expected_ids))
            raise RoutingError(
                f"Routed measurements disagree with schedule; "
                f"missing={missing}, extra={extra}"
            )
        source_depth = len(normalized.layers)
        if result.depth < source_depth:
            raise RoutingError(
                f"Physical depth {result.depth} is less than source depth "
                f"{source_depth}"
            )

        measurement_time = {
            connection.measurement_id: layer.time
            for layer in result.layers
            for connection in layer.connections
        }
        event_by_node = {
            event.node_id: event for event in normalized.events
        }
        routed_event_time = {
            node_id: layer.time
            for layer in result.layers
            for node_id in layer.event_node_ids_after
        }
        unexpected_events = set(routed_event_time) - set(event_by_node)
        if unexpected_events:
            raise RoutingError(
                "Routing records unknown zero-time DAG nodes "
                f"{sorted(unexpected_events)}"
            )

        node_completion_time: dict[int, int] = {
            operation.node_id: measurement_time[
                operation.measurement_id
            ]
            for operation in expected_operations
        }
        for event in normalized.events:
            if event.node_id in routed_event_time:
                completion_time = routed_event_time[event.node_id]
            elif event.after_time == 0:
                completion_time = 0
            else:
                raise RoutingError(
                    f"Zero-time DAG node {event.node_id} was not applied"
                )
            if completion_time < event.after_time:
                raise RoutingError(
                    f"Zero-time DAG node {event.node_id} completed at "
                    f"physical time {completion_time} before its logical "
                    f"boundary {event.after_time}"
                )
            node_completion_time[event.node_id] = completion_time

        for operation in expected_operations:
            completion_time = measurement_time[
                operation.measurement_id
            ]
            if completion_time < operation.time:
                raise RoutingError(
                    f"Measurement m{operation.measurement_id} was routed at "
                    f"physical time {completion_time} before logical time "
                    f"{operation.time}"
                )
            for dependency in operation.dependency_node_ids:
                if node_completion_time[dependency] >= completion_time:
                    raise RoutingError(
                        f"Measurement m{operation.measurement_id} does not "
                        f"start after dependency DAG node {dependency}"
                    )

        for event in normalized.events:
            completion_time = node_completion_time[event.node_id]
            for dependency in event.dependency_node_ids:
                if node_completion_time[dependency] > completion_time:
                    raise RoutingError(
                        f"Zero-time DAG node {event.node_id} precedes "
                        f"dependency DAG node {dependency}"
                    )

        for layer in result.layers:
            applied = tuple(
                event_by_node[node_id]
                for node_id in layer.event_node_ids_after
            )
            expected_h = tuple(
                event.text
                for event in applied
                if event.kind.startswith("H")
            )
            expected_lifecycle = tuple(
                event.text
                for event in applied
                if event.kind.startswith("PREPARE")
                or event.kind == "RELEASE"
            )
            if layer.h_after != expected_h:
                raise RoutingError(
                    f"Layer {layer.time} H events disagree with their DAG "
                    "node metadata"
                )
            if layer.lifecycle_after != expected_lifecycle:
                raise RoutingError(
                    f"Layer {layer.time} lifecycle events disagree with "
                    "their DAG node metadata"
                )

        expected_first = _orientation_snapshots(
            parallel_schedule,
            tuple(sorted(result.data_positions)),
            result.data_initial_orientations,
            (1,),
        )[1]
        first_patches = patches_by_layer[1]
        for patch_id, orientation in expected_first.items():
            actual = first_patches[("data", patch_id)].orientation
            if actual != orientation:
                raise RoutingError(
                    f"First-layer orientation for q{patch_id} is {actual}; "
                    f"expected {orientation} after initial H events"
                )


def _bbox_to_dict(box: BoundingBox | None) -> dict[str, int] | None:
    if box is None:
        return None
    return {
        "x_min": box.x_min,
        "x_max": box.x_max,
        "y_min": box.y_min,
        "y_max": box.y_max,
        "width": box.width,
        "height": box.height,
        "area": box.area,
    }


def routing_result_to_dict(result: RoutingResult) -> dict[str, Any]:
    """Convert a routing result to the JSON schema used by conversion code."""

    validate_routing_result(result)
    layers: list[dict[str, Any]] = []
    for layer in result.layers:
        patches = [
            {
                "name": patch.name,
                "kind": patch.kind,
                "position": list(patch.position),
                "orientation": patch.orientation,
                "patch_id": patch.patch_id,
                "gadget_id": patch.gadget_id,
                "ancilla_column": patch.ancilla_column,
                "birth_time": patch.birth_time,
                "death_time": patch.death_time,
            }
            for patch in layer.patches
        ]
        connections: list[dict[str, Any]] = []
        for connection in layer.connections:
            connections.append(
                {
                    "measurement_id": connection.measurement_id,
                    "label": connection.label,
                    "gadget_id": connection.gadget_id,
                    "stage": connection.stage,
                    "stages": connection.stages,
                    "ancilla_column": connection.ancilla_column,
                    "terminals": [
                        {
                            "operand": terminal.operand,
                            "pauli": terminal.pauli,
                            "kind": terminal.kind,
                            "patch_position": (
                                None
                                if terminal.patch_position is None
                                else list(terminal.patch_position)
                            ),
                            "side": terminal.side,
                            "contact_cell": (
                                None
                                if terminal.contact_cell is None
                                else list(terminal.contact_cell)
                            ),
                            "external": terminal.external,
                            "boundary": terminal.boundary,
                        }
                        for terminal in connection.terminals
                    ],
                    "pipe_cells": [
                        list(cell) for cell in connection.pipe_cells
                    ],
                    "pipe_edges": [
                        [list(left), list(right)]
                        for left, right in connection.pipe_edges
                    ],
                    "length": connection.length,
                    "bends": connection.bends,
                    "is_magic": connection.is_magic,
                    "note": connection.note,
                }
            )
        layers.append(
            {
                "time": layer.time,
                "patches": patches,
                "connections": connections,
                "h_after": list(layer.h_after),
                "lifecycle_after": list(layer.lifecycle_after),
                "event_node_ids_after": list(
                    layer.event_node_ids_after
                ),
                "occupied_cells": [
                    list(cell) for cell in layer.occupied_cells
                ],
                "layer_bbox": _bbox_to_dict(layer.layer_bbox),
            }
        )
    return {
        "version": __version__,
        "layers": layers,
        "final_bbox": _bbox_to_dict(result.final_bbox),
        "depth": result.depth,
        "width": result.width,
        "height": result.height,
        "hardware_area": result.hardware_area,
        "bounding_spacetime_volume": result.bounding_spacetime_volume,
        "volume": result.bounding_spacetime_volume,
        "occupied_volume": result.occupied_volume,
        "spatial_union_cells": result.spatial_union_cells,
        "total_route_cells": result.total_route_cells,
        "total_bends": result.total_bends,
        "data_positions": {
            str(patch): list(position)
            for patch, position in sorted(result.data_positions.items())
        },
        "data_initial_orientations": {
            str(patch): orientation
            for patch, orientation in sorted(
                result.data_initial_orientations.items()
            )
        },
        "parameters": result.parameters,
    }


def save_routing_json(
    result: RoutingResult,
    path: str | Path,
    *,
    indent: int = 2,
) -> Path:
    """Validate and save a routing result as UTF-8 JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            routing_result_to_dict(result),
            indent=indent,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination


def format_routing_result(
    result: RoutingResult,
    *,
    show_pipe_cells: bool = False,
    show_edges: bool = False,
) -> str:
    """Return a compact human-readable routing report."""

    validate_routing_result(result)
    lines = [
        (
            f"grid={result.width}x{result.height}, depth={result.depth}, "
            f"bounding volume={result.bounding_spacetime_volume}, "
            f"occupied volume={result.occupied_volume}"
        ),
        (
            f"route cells={result.total_route_cells}, "
            f"bends={result.total_bends}, "
            f"spatial union={result.spatial_union_cells}"
        ),
        "data: "
        + ", ".join(
            f"q{patch}@{position}/{result.data_initial_orientations[patch]}deg"
            for patch, position in sorted(result.data_positions.items())
        ),
    ]
    for layer in result.layers:
        lines.append(
            f"t={layer.time}: patches={len(layer.patches)}, "
            f"nets={len(layer.connections)}, "
            f"occupied={len(layer.occupied_cells)}, "
            f"bbox={layer.layer_bbox.width}x{layer.layer_bbox.height}"
        )
        for connection in layer.connections:
            detail = (
                f"  m{connection.measurement_id} {connection.label}: "
                f"length={connection.length}, bends={connection.bends}"
            )
            lines.append(detail)
            if show_pipe_cells:
                lines.append(f"    cells={list(connection.pipe_cells)}")
            if show_edges:
                lines.append(f"    edges={list(connection.pipe_edges)}")
        if layer.h_after:
            lines.append(f"  after: {', '.join(layer.h_after)}")
        if layer.lifecycle_after:
            lines.append(
                f"  lifecycle: {', '.join(layer.lifecycle_after)}"
            )
    return "\n".join(lines)


def plot_routing_layer(
    result: RoutingResult,
    layer: int = 1,
    *,
    ax: Any | None = None,
    show_labels: bool = True,
) -> Any:
    """Plot one routed 2-D layer and return its Matplotlib axes.

    Matplotlib is imported lazily so routing and JSON export do not require a
    graphical backend.  Patch labels follow their 0/90-degree orientation;
    measurement labels remain horizontal.
    """

    validate_routing_result(result)
    try:
        selected = next(
            item for item in result.layers if item.time == int(layer)
        )
    except StopIteration as exc:
        raise ValueError(
            f"Unknown routing layer {layer}; expected 1..{result.depth}"
        ) from exc

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        _, ax = plt.subplots()
    colors = plt.get_cmap("tab10")
    for index, connection in enumerate(selected.connections):
        color = colors(index % 10)
        for left, right in connection.pipe_edges:
            ax.plot(
                (left[0], right[0]),
                (left[1], right[1]),
                color=color,
                linewidth=2,
                zorder=1,
            )
        if show_labels and connection.pipe_cells:
            label_cell = min(connection.pipe_cells)
            ax.text(
                label_cell[0],
                label_cell[1],
                f"m{connection.measurement_id}",
                color=color,
                fontsize=8,
                zorder=4,
            )

    for patch in selected.patches:
        facecolor = "#7aa6ff" if patch.kind == "data" else "#f2b36d"
        ax.add_patch(
            Rectangle(
                (patch.position[0] - 0.38, patch.position[1] - 0.38),
                0.76,
                0.76,
                facecolor=facecolor,
                edgecolor="black",
                linewidth=1.2,
                zorder=3,
            )
        )
        if show_labels:
            label = (
                f"q{patch.patch_id}"
                if patch.kind == "data"
                else f"g{patch.gadget_id}"
            )
            ax.text(
                patch.position[0],
                patch.position[1],
                label,
                ha="center",
                va="center",
                rotation=patch.orientation,
                fontsize=8,
                zorder=4,
            )

    box = selected.layer_bbox
    if box is not None:
        ax.set_xlim(box.x_min - 1, box.x_max + 1)
        ax.set_ylim(box.y_min - 1, box.y_max + 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(range(result.final_bbox.x_min, result.final_bbox.x_max + 1))
    ax.set_yticks(range(result.final_bbox.y_min, result.final_bbox.y_max + 1))
    ax.grid(True, linewidth=0.35, alpha=0.45)
    ax.set_title(f"Routing layer {selected.time}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return ax


def describe_parallel_schedule(schedule: Any, max_depth: int = 3) -> str:
    """Summarize the normalized tracks and first schedule layers."""

    normalized = _normalize_schedule(schedule)
    lines = [
        f"depth={len(normalized.layers)}, tracks={len(normalized.tracks)}"
    ]
    for track in normalized.tracks:
        lines.append(
            f"{track.label}: {track.kind}, "
            f"life={track.birth_time}..{track.death_time}"
        )
    for layer in normalized.layers[:max_depth]:
        labels = ", ".join(
            operation.label for operation in layer.operations
        )
        lines.append(f"t={layer.time}: {labels or '(idle)'}")
    return "\n".join(lines)


__all__ = [
    "BoundingBox",
    "LayerRouting",
    "PatchPlacement",
    "RoutedConnection",
    "RoutedLayer",
    "RoutedTerminal",
    "RoutingError",
    "RoutingResult",
    "ScheduleAdapterError",
    "TerminalConnection",
    "auto_place_data_patches",
    "describe_parallel_schedule",
    "format_routing_result",
    "plot_routing_layer",
    "route_parallel_schedule",
    "routing_result_to_dict",
    "save_routing_json",
    "snake_data_positions",
    "validate_routing_result",
]
