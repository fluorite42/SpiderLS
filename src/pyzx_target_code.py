"""Target-code generation from a PyZX execution-order plan.

This module consumes the ``ExecutionPlan`` produced by
``pyzx_execution_order_direct_io_st_phase_v0_3_5.py`` (or another compatible
version) and emits a target-level instruction stream before lattice-surgery
parallelization/routing.

Generation rules
----------------
* Consecutive ``CZ_LAYER`` events before the next patch-state transition belong
  to one frontier step.
* Pairwise CZ edges in that step are greedily decomposed into CZ-star blocks.
  ``CZ* {q0 q1} q2`` means ``CZ(q0,q2) CZ(q1,q2)``.
* A one-leaf star is printed as an ordinary ``CZ``.
* Each stored S/T label is emitted exactly once while its spider is active,
  after that frontier's CZ/CZ* blocks and before an H move or release.
* ``H_MOVE_LAYER`` becomes one H instruction per moved data patch; the patch ID
  is retained while its represented spider changes.
* Spawn/release events are preserved as lifecycle instructions for later floor
  planning. They may be hidden by the formatter.
* Exact PyZX phases, direct-I/O metadata, and boundary-H metadata are carried
  through unchanged. Phase validation is intentionally not repeated here.

The code uses duck typing for the input plan, so importing PyZX is not required
in this module itself.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from typing import Any, Iterable, Mapping, Sequence

Vertex = int
Patch = int
Edge = tuple[Vertex, Vertex]

__version__ = "0.1.0"


@dataclass(frozen=True)
class TargetInstruction:
    """One target-level instruction.

    ``vertices`` records the ZX-spider identities associated with the operation,
    while ``patches`` records the physical/logical data-patch IDs used by the
    target program.
    """

    kind: str
    patches: tuple[Patch, ...] = ()
    vertices: tuple[Vertex, ...] = ()
    # For CZ_STAR, the first N-1 entries are leaves and the last entry is center.
    exact_phase: Any | None = None
    note: str = ""


@dataclass(frozen=True)
class TargetProgram:
    """Target-code result before parallelization and routing."""

    instructions: tuple[TargetInstruction, ...]
    initial_patch_map: tuple[tuple[Vertex, Patch], ...]
    final_patch_map: tuple[tuple[Vertex, Patch], ...]
    peak_patches: int
    exact_spider_phases: tuple[tuple[Vertex, Any], ...]
    display_phase_gates: tuple[tuple[Vertex, str], ...]
    input_boundary_h: tuple[tuple[Vertex, Vertex], ...]
    output_boundary_h: tuple[tuple[Vertex, Vertex], ...]
    ignored_direct_io: tuple[Any, ...]


class TargetCodeError(RuntimeError):
    """Raised when the execution plan is internally inconsistent."""


def _norm_edge(u: Vertex, v: Vertex) -> Edge:
    if u == v:
        raise TargetCodeError(f"Self-loop ({u}, {v}) is unsupported")
    return (u, v) if u < v else (v, u)


class _PatchAllocator:
    def __init__(self) -> None:
        self.vertex_to_patch: dict[Vertex, Patch] = {}
        self.patch_to_vertex: dict[Patch, Vertex] = {}
        self._free: list[Patch] = []
        self._next: Patch = 0
        self.peak_active = 0

    def allocate(self, vertex: Vertex) -> Patch:
        if vertex in self.vertex_to_patch:
            raise TargetCodeError(f"Vertex {vertex} already has a patch")
        patch = heapq.heappop(self._free) if self._free else self._allocate_new()
        self.vertex_to_patch[vertex] = patch
        self.patch_to_vertex[patch] = vertex
        self.peak_active = max(self.peak_active, len(self.patch_to_vertex))
        return patch

    def _allocate_new(self) -> Patch:
        patch = self._next
        self._next += 1
        return patch

    def release(self, vertex: Vertex) -> Patch:
        try:
            patch = self.vertex_to_patch.pop(vertex)
        except KeyError as exc:
            raise TargetCodeError(f"Cannot release inactive vertex {vertex}") from exc
        del self.patch_to_vertex[patch]
        heapq.heappush(self._free, patch)
        return patch

    def move(self, source: Vertex, target: Vertex) -> Patch:
        if target in self.vertex_to_patch:
            raise TargetCodeError(
                f"H move target vertex {target} already has patch "
                f"q{self.vertex_to_patch[target]}"
            )
        try:
            patch = self.vertex_to_patch.pop(source)
        except KeyError as exc:
            raise TargetCodeError(f"H move source vertex {source} is inactive") from exc
        self.vertex_to_patch[target] = patch
        self.patch_to_vertex[patch] = target
        return patch

    def patch_of(self, vertex: Vertex) -> Patch:
        try:
            return self.vertex_to_patch[vertex]
        except KeyError as exc:
            raise TargetCodeError(f"Vertex {vertex} has no active patch") from exc

    def active_vertices_by_patch(self) -> list[Vertex]:
        return [self.patch_to_vertex[p] for p in sorted(self.patch_to_vertex)]


@dataclass(frozen=True)
class _StarBlock:
    center: Vertex
    leaves: tuple[Vertex, ...]


def _greedy_star_decomposition(
    edges: Iterable[Edge],
    patch_of: Mapping[Vertex, Patch],
) -> list[_StarBlock]:
    """Cover every edge exactly once by deterministic star blocks.

    At each iteration, choose a maximum-degree center in the residual edge set.
    Ties are resolved by current patch ID, then vertex ID. All residual edges
    incident to that center become one star. Since all represented pairwise CZs
    commute, this decomposition only groups them; it does not change the unitary.
    """

    remaining = {_norm_edge(u, v) for u, v in edges}
    blocks: list[_StarBlock] = []

    while remaining:
        degree: dict[Vertex, int] = {}
        neighbors: dict[Vertex, set[Vertex]] = {}
        for u, v in remaining:
            degree[u] = degree.get(u, 0) + 1
            degree[v] = degree.get(v, 0) + 1
            neighbors.setdefault(u, set()).add(v)
            neighbors.setdefault(v, set()).add(u)

        max_degree = max(degree.values())
        centers = [v for v, d in degree.items() if d == max_degree]
        center = min(centers, key=lambda v: (patch_of[v], v))
        leaves = tuple(sorted(neighbors[center], key=lambda v: (patch_of[v], v)))
        blocks.append(_StarBlock(center=center, leaves=leaves))

        for leaf in leaves:
            remaining.remove(_norm_edge(center, leaf))

    return blocks


def generate_target_code(plan: Any) -> TargetProgram:
    """Generate target code from a compatible execution-order ``plan``.

    Required plan attributes are:
    ``events``, ``spider_phases``, ``phase_gates``, ``peak_patches``,
    ``input_boundary_h``, ``output_boundary_h``, and ``ignored_direct_io``.
    Each event must expose ``kind``, ``vertices``, and ``edges``.
    """

    instructions: list[TargetInstruction] = []
    allocator = _PatchAllocator()

    exact_phase = dict(getattr(plan, "spider_phases", ()))
    display_phase = dict(getattr(plan, "phase_gates", ()))
    emitted_phase: set[Vertex] = set()
    pending_cz_edges: list[Edge] = []
    initial_patch_map: list[tuple[Vertex, Patch]] = []

    def emit_pending_interactions() -> None:
        nonlocal pending_cz_edges
        if not pending_cz_edges:
            return

        patch_map = allocator.vertex_to_patch
        for u, v in pending_cz_edges:
            if u not in patch_map or v not in patch_map:
                raise TargetCodeError(
                    f"Pending CZ edge ({u}, {v}) has an inactive endpoint"
                )

        blocks = _greedy_star_decomposition(pending_cz_edges, patch_map)
        for block in blocks:
            center_patch = allocator.patch_of(block.center)
            leaf_patches = tuple(allocator.patch_of(v) for v in block.leaves)

            if len(block.leaves) == 1:
                leaf = block.leaves[0]
                p0, p1 = sorted((leaf_patches[0], center_patch))
                # Keep vertex order aligned with sorted patch order.
                vertex_by_patch = {
                    leaf_patches[0]: leaf,
                    center_patch: block.center,
                }
                instructions.append(
                    TargetInstruction(
                        kind="CZ",
                        patches=(p0, p1),
                        vertices=(vertex_by_patch[p0], vertex_by_patch[p1]),
                    )
                )
            else:
                instructions.append(
                    TargetInstruction(
                        kind="CZ_STAR",
                        patches=leaf_patches + (center_patch,),
                        vertices=block.leaves + (block.center,),
                        note="Leaves first, common center last",
                    )
                )

        pending_cz_edges = []

    def emit_unemitted_active_phases() -> None:
        # Patch order makes the output deterministic and slide-friendly.
        for vertex in allocator.active_vertices_by_patch():
            gate = display_phase.get(vertex)
            if gate is None or vertex in emitted_phase:
                continue
            instructions.append(
                TargetInstruction(
                    kind=gate,
                    patches=(allocator.patch_of(vertex),),
                    vertices=(vertex,),
                    exact_phase=exact_phase.get(vertex),
                )
            )
            emitted_phase.add(vertex)

    def close_frontier_before_transition() -> None:
        # Target-code convention: interactions, then local S/T, then H/release.
        emit_pending_interactions()
        emit_unemitted_active_phases()

    for event in getattr(plan, "events", ()):
        kind = event.kind
        vertices: Sequence[Vertex] = tuple(getattr(event, "vertices", ()))
        edges: Sequence[Edge] = tuple(getattr(event, "edges", ()))

        if kind == "PREPARE_INPUTS":
            if pending_cz_edges:
                raise TargetCodeError("PREPARE_INPUTS appeared after pending CZ edges")
            patches: list[Patch] = []
            for vertex in vertices:
                patch = allocator.allocate(vertex)
                patches.append(patch)
                initial_patch_map.append((vertex, patch))
            instructions.append(
                TargetInstruction(
                    kind="PREPARE_INPUTS",
                    patches=tuple(patches),
                    vertices=tuple(vertices),
                )
            )

        elif kind == "CZ_LAYER":
            # Matching layers are deliberately merged until the next patch-state
            # transition, reconstructing the original frontier step.
            pending_cz_edges.extend(_norm_edge(u, v) for u, v in edges)

        elif kind in {"SPAWN_PLUS", "SPAWN_OUTPUT"}:
            # A spawn starts/extends the next frontier. Interactions should have
            # already been exhausted by the scheduler, but flush defensively.
            emit_pending_interactions()
            for vertex in vertices:
                patch = allocator.allocate(vertex)
                instructions.append(
                    TargetInstruction(
                        kind="PREPARE_PLUS",
                        patches=(patch,),
                        vertices=(vertex,),
                        note="Spawned output" if kind == "SPAWN_OUTPUT" else "",
                    )
                )

        elif kind == "H_MOVE_LAYER":
            close_frontier_before_transition()
            # Patch IDs are read before any mapping is mutated so simultaneous
            # moves remain well-defined.
            move_records: list[tuple[Patch, Vertex, Vertex]] = []
            targets = {v for _, v in edges}
            if len(targets) != len(edges):
                raise TargetCodeError("H_MOVE_LAYER contains duplicate targets")
            for source, target in edges:
                move_records.append((allocator.patch_of(source), source, target))

            for patch, source, target in sorted(move_records):
                actual_patch = allocator.move(source, target)
                if actual_patch != patch:
                    raise TargetCodeError("Patch identity changed during H move")
                instructions.append(
                    TargetInstruction(
                        kind="H",
                        patches=(patch,),
                        vertices=(source, target),
                        note=f"MOVE {source}->{target}",
                    )
                )

        elif kind == "RELEASE":
            close_frontier_before_transition()
            release_records = [
                (allocator.patch_of(vertex), vertex) for vertex in vertices
            ]
            for patch, vertex in sorted(release_records):
                allocator.release(vertex)
                instructions.append(
                    TargetInstruction(
                        kind="RELEASE",
                        patches=(patch,),
                        vertices=(vertex,),
                    )
                )

        else:
            raise TargetCodeError(f"Unsupported execution-plan event kind: {kind}")

    # Final frontier: emit its remaining CZ/CZ* blocks and output phases.
    close_frontier_before_transition()

    final_patch_map = tuple(
        sorted(allocator.vertex_to_patch.items(), key=lambda item: item[1])
    )

    # The allocator reconstructs the actual lifecycle. It should not exceed the
    # scheduler's reported peak; equality is expected for compatible plans.
    reported_peak = int(getattr(plan, "peak_patches", allocator.peak_active))
    if allocator.peak_active > reported_peak:
        raise TargetCodeError(
            f"Target lowering used {allocator.peak_active} patches, exceeding "
            f"execution plan peak {reported_peak}"
        )

    return TargetProgram(
        instructions=tuple(instructions),
        initial_patch_map=tuple(initial_patch_map),
        final_patch_map=final_patch_map,
        peak_patches=reported_peak,
        exact_spider_phases=tuple(getattr(plan, "spider_phases", ())),
        display_phase_gates=tuple(getattr(plan, "phase_gates", ())),
        input_boundary_h=tuple(getattr(plan, "input_boundary_h", ())),
        output_boundary_h=tuple(getattr(plan, "output_boundary_h", ())),
        ignored_direct_io=tuple(getattr(plan, "ignored_direct_io", ())),
    )


def format_target_code(
    program: TargetProgram,
    *,
    show_input_prepare: bool = False,
    show_lifecycle: bool = True,
    show_vertex_trace: bool = False,
    t_gate: bool = False,
) -> str:
    """Return a slide-friendly target-code listing.

    ``CZ* {q0 q1} q2`` uses the user's convention: leaves in braces first,
    common center last.
    """

    lines: list[str] = []
    order = 1

    def q(patch: Patch) -> str:
        return f"q{patch}"

    for ins in program.instructions:
        if ins.kind == "PREPARE_INPUTS":
            if show_input_prepare:
                body = " ".join(q(p) for p in ins.patches)
                lines.append(f"    INIT {{{body}}}")
            continue

        if ins.kind in {"PREPARE_PLUS", "RELEASE"} and not show_lifecycle:
            continue

        if ins.kind == "CZ":
            text = f"CZ {q(ins.patches[0])} {q(ins.patches[1])}"
        elif ins.kind == "CZ_STAR":
            *leaves, center = ins.patches
            text = f"CZ* {{{' '.join(q(p) for p in leaves)}}} {q(center)}"
        elif ins.kind in {"S", "T", "H"}:
            text = f"{ins.kind} {q(ins.patches[0])}"
        elif ins.kind == "PREPARE_PLUS":
            text = f"PREPARE+ {q(ins.patches[0])}"
        elif ins.kind == "RELEASE":
            text = f"RELEASE {q(ins.patches[0])}"
        else:
            text = f"{ins.kind} " + " ".join(q(p) for p in ins.patches)

        if show_vertex_trace and ins.vertices:
            if ins.kind == "H" and len(ins.vertices) == 2:
                text += f"    # v{ins.vertices[0]} -> v{ins.vertices[1]}"
            else:
                text += "    # " + ", ".join(f"v{v}" for v in ins.vertices)

        lines.append(f"{order:>3}  {text}")
        order += 1

    if t_gate:
            t_count = sum(ins.kind == "T" for ins in program.instructions)
            lines.append(f"T-count: {t_count}")

    return "\n".join(lines)
    