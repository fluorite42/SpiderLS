"""Convert ``pyzx_routing`` geometry into input for ``pipe.py``.

The routing module produces a stack of two-dimensional routing layers, while
``pipe.py`` draws a graph on a three-dimensional integer lattice.  This module
lifts layer ``time`` onto the z axis, adds patch worldlines, and delegates the
actual drawing/TQEC-label propagation to ``pipe.py``.

The two modules use X/Z for different concepts.  ``pyzx_routing`` labels the
Pauli measurement, while ``pipe.py`` labels the physical boundary, so this
converter deliberately maps measurement X -> boundary Z and measurement
Z -> boundary X.

Notebook use::

    from pyzx_conversion import create_routing_pipe_diagram

    pipe_result = create_routing_pipe_diagram(
        routing_result,
        save_image_path="result/visualization/routing.png",
        save_bgraph_path="result/bgraph/routing.bgraph",
        show_labels=False,
    )

The lossless file interface uses the JSON written by
``pyzx_routing.save_routing_json``::

    python pyzx_conversion.py routing.json --image routing.png

Do not pass ``format_routing_result`` output to this module: that text summary
does not contain all routed cells and edges.

The generated PNG uses ``pipe.py``'s S/T colors.  Its optional ``.bgraph`` is
also the format written by ``pipe.py``, but the current ``pipe_sim.py`` assumes
that every special ``other`` value is an input/output dictionary and therefore
cannot yet simulate graphs containing the string-valued S/T nodes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

Coord2D = tuple[int, int]
Coord3D = tuple[int, int, int]
PatchKey = tuple[str, int]

__version__ = "0.1.0"


class ConversionError(ValueError):
    """Raised when routing geometry cannot be represented by ``pipe.py``."""


_MISSING = object()
_LIFECYCLE_RE = re.compile(r"^(?P<kind>\S+)\s+q(?P<patch>\d+)$")
_SIDE_VECTOR: dict[str, Coord2D] = {
    "N": (0, 1),
    "E": (1, 0),
    "S": (0, -1),
    "W": (-1, 0),
}
_MEASUREMENT_TO_BOUNDARY = {"X": "Z", "Z": "X"}


def _field(value: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(value, Mapping):
        if name in value:
            return value[name]
    elif hasattr(value, name):
        return getattr(value, name)
    if default is not _MISSING:
        return default
    raise ConversionError(f"Routing value is missing required field {name!r}")


def _integer(value: Any, description: str) -> int:
    if isinstance(value, bool):
        raise ConversionError(f"{description} must be an integer, got {value!r}")
    try:
        converted = int(value)
    except (TypeError, ValueError) as exc:
        raise ConversionError(
            f"{description} must be an integer, got {value!r}"
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise ConversionError(f"{description} must be an integer, got {value!r}")
    return converted


def _coord2(value: Any, description: str) -> Coord2D:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConversionError(f"{description} must be a two-item coordinate")
    if len(value) != 2:
        raise ConversionError(
            f"{description} must have two coordinates, got {value!r}"
        )
    return (
        _integer(value[0], f"{description} x"),
        _integer(value[1], f"{description} y"),
    )


def _items(value: Any, description: str) -> tuple[Any, ...]:
    """Normalize a routing collection and reject malformed JSON cleanly."""

    if (
        value is None
        or isinstance(value, (str, bytes, Mapping))
        or not isinstance(value, Iterable)
    ):
        raise ConversionError(f"{description} must be an array")
    return tuple(value)


def _patch_key(patch: Any) -> PatchKey:
    kind = str(_field(patch, "kind")).lower()
    if kind == "data":
        patch_id = _field(patch, "patch_id", None)
        if patch_id is None:
            raise ConversionError("A data patch is missing patch_id")
        return (kind, _integer(patch_id, "data patch_id"))
    if kind == "ancilla":
        gadget_id = _field(patch, "gadget_id", None)
        if gadget_id is None:
            raise ConversionError("An ancilla patch is missing gadget_id")
        return (kind, _integer(gadget_id, "ancilla gadget_id"))
    raise ConversionError(f"Unknown routing patch kind {kind!r}")


def _node_token(value: int) -> str:
    return f"m{-value}" if value < 0 else str(value)


def _route_node_name(time: int, position: Coord2D) -> str:
    return (
        f"route_t{time}_x{_node_token(position[0])}_"
        f"y{_node_token(position[1])}"
    )


def _patch_node_name(key: PatchKey, time: int) -> str:
    kind, identifier = key
    prefix = "q" if kind == "data" else "ancilla_g"
    return f"{prefix}{identifier}_t{time}"


def _canonical_edge(a: Coord3D, b: Coord3D) -> tuple[Coord3D, Coord3D]:
    return (a, b) if a <= b else (b, a)


def _edge_axis(a: Coord3D, b: Coord3D) -> int:
    delta = tuple(b[i] - a[i] for i in range(3))
    changed = [axis for axis, amount in enumerate(delta) if amount]
    if len(changed) != 1 or abs(delta[changed[0]]) != 1:
        raise ConversionError(
            f"Pipe edges must be unit axis-aligned steps, got {a} -> {b}"
        )
    return changed[0]


def _valid_tqec_for_axes(tqec: str, axes: set[int]) -> bool:
    for axis in axes:
        transverse = [candidate for candidate in range(3) if candidate != axis]
        if tqec[transverse[0]] == tqec[transverse[1]]:
            return False
    return True


def _patch_tqec(
    orientation: int,
    axes: set[int],
    *,
    node_name: str,
    position: Coord3D,
) -> str:
    """Translate router measurement axes into opposite pipe boundary labels."""

    if orientation == 0:
        measurement_x, measurement_y = "X", "Z"
    elif orientation == 90:
        measurement_x, measurement_y = "Z", "X"
    else:
        raise ConversionError(
            f"Patch {node_name!r} has unsupported orientation {orientation!r}; "
            "expected 0 or 90"
        )

    # pyzx_routing labels the Pauli being measured, whereas pipe.py labels the
    # physical boundary.  An X measurement uses a Z boundary and vice versa.
    x_face = _MEASUREMENT_TO_BOUNDARY[measurement_x]
    y_face = _MEASUREMENT_TO_BOUNDARY[measurement_y]

    candidates = [
        x_face + y_face + z_face
        for z_face in ("X", "Z")
        if _valid_tqec_for_axes(x_face + y_face + z_face, axes)
    ]
    if not candidates:
        axis_names = ", ".join("xyz"[axis] for axis in sorted(axes))
        raise ConversionError(
            f"Patch {node_name!r} at {position} has incident axes "
            f"{{{axis_names}}}, for which no TQEC cube preserves its "
            f"{orientation}-degree X/Z boundary orientation. Split that "
            "junction into separate time steps before drawing."
        )

    # With only a time edge (or an isolated patch), this yields the stable
    # canonical forms ZXX for 0 degrees and XZZ for 90 degrees.  A spatial edge
    # makes the valid candidate unique.
    preferred_z = y_face
    return min(candidates, key=lambda item: (item[2] != preferred_z, item))


def _orientation_after_layer(layer: Any, patch_id: int, orientation: int) -> int:
    """Apply the H-event parity recorded after one routing layer."""

    result = orientation
    target = f"q{patch_id}"
    for raw_event in _items(_field(layer, "h_after", ()), "layer h_after"):
        parts = str(raw_event).strip().split()
        if len(parts) == 2 and parts[0].startswith("H") and parts[1] == target:
            result = 90 - result
    return result


def _has_data_prepare_break(layer: Any, patch_id: int) -> bool:
    """Return whether ``patch_id`` is prepared after this routing layer."""

    for raw_event in _items(
        _field(layer, "lifecycle_after", ()), "layer lifecycle_after"
    ):
        match = _LIFECYCLE_RE.fullmatch(str(raw_event).strip())
        if match is None:
            continue
        if (
            int(match.group("patch")) == patch_id
            and match.group("kind").startswith("PREPARE")
        ):
            return True
    return False


def load_routing_json(path: str | Path) -> dict[str, Any]:
    """Load the lossless JSON emitted by ``save_routing_json``."""

    json_path = Path(path)
    with json_path.open("r", encoding="utf-8") as handle:
        result = json.load(handle)
    if not isinstance(result, dict):
        raise ConversionError(
            f"Routing JSON root must be an object, got {type(result).__name__}"
        )
    return result


def routing_to_pipe_inputs(
    routing_result: Any,
    *,
    include_worldlines: bool = True,
    include_io_ports: bool = True,
    include_magic_caps: bool = True,
    input_orientations: Mapping[int, int] | None = None,
    time_origin: int = 1,
) -> dict[str, Any]:
    """Return ``nodes`` and ``edges`` accepted by ``create_manual_pipe_diagram``.

    Parameters
    ----------
    routing_result:
        A ``pyzx_routing.RoutingResult`` instance or the mapping loaded from a
        JSON file written by ``save_routing_json``.
    include_worldlines:
        Connect the same patch in consecutive routing layers.  Data patch IDs
        and ancilla gadget IDs are used as stable identities.  PREPARE events
        still start a new data worldline, but RELEASE events do not interrupt
        it, so an early-released patch remains connected to the final layer.
    include_io_ports:
        Add gray input/output caps one z step outside the routing layers.
        ``RoutingResult`` omits structured events before layer 1, so input caps
        are necessarily inferred: data patches already alive in the first layer
        are treated as inputs.  Disable this for schedules that prepare non-input
        data patches at time zero.  H events after the final layer are retained
        on inferred output caps.
    include_magic_caps:
        Add a purple T-state cap one cell outside each routed perimeter exit,
        matching the terminal convention used by TopoLS pipe diagrams.  These
        caps extend the routing bounding box.  If false, the perimeter contact
        cube itself is colored purple and no extra edge is added.
    input_orientations:
        Initial data-patch orientations supplied to ``route_parallel_schedule``.
        Missing IDs default to 0, just as in the router.  Supplying the same
        mapping allows an ``H_INPUT`` already reflected in layer 1 to appear as
        an H transition from the inferred input cap.
    time_origin:
        z coordinate assigned to the first routing layer.  The default leaves
        z=0 available for inferred input caps.
    """

    layers = _items(_field(routing_result, "layers"), "RoutingResult layers")
    if not layers:
        raise ConversionError("RoutingResult has no layers")

    ordered_layers = sorted(
        layers,
        key=lambda layer: _integer(_field(layer, "time"), "layer time"),
    )
    times = [
        _integer(_field(layer, "time"), "layer time")
        for layer in ordered_layers
    ]
    expected_times = list(range(times[0], times[0] + len(times)))
    if times != expected_times:
        raise ConversionError(
            f"Routing layer times must be contiguous, got {times!r}"
        )

    origin = _integer(time_origin, "time_origin")
    z_by_time = {time: origin + time - times[0] for time in times}
    layer_by_time = dict(zip(times, ordered_layers))
    if input_orientations is not None and not isinstance(
        input_orientations, Mapping
    ):
        raise ConversionError("input_orientations must be a mapping")
    initial_orientations = {
        _integer(patch_id, "input orientation patch ID"): _integer(
            orientation, "input patch orientation"
        )
        for patch_id, orientation in (input_orientations or {}).items()
    }

    nodes: dict[str, dict[str, Any]] = {}
    name_by_position: dict[Coord3D, str] = {}
    edges_by_position: set[tuple[Coord3D, Coord3D]] = set()
    orientation_by_node: dict[str, int] = {}
    patches_by_time: dict[int, dict[PatchKey, tuple[str, Coord3D, Any]]] = {}

    def unique_name(base: str) -> str:
        if base not in nodes:
            return base
        suffix = 2
        while f"{base}_{suffix}" in nodes:
            suffix += 1
        return f"{base}_{suffix}"

    def add_node(
        position: Coord3D,
        suggested_name: str,
        *,
        other: Any = _MISSING,
    ) -> str:
        existing = name_by_position.get(position)
        if existing is not None:
            if other is not _MISSING:
                previous = nodes[existing].get("other")
                if previous is not None and previous != other:
                    raise ConversionError(
                        f"Node {existing!r} at {position} has conflicting "
                        f"special types {previous!r} and {other!r}"
                    )
                nodes[existing]["other"] = other
            return existing

        name = unique_name(suggested_name)
        spec: dict[str, Any] = {"position": position}
        if other is not _MISSING:
            spec["other"] = other
        nodes[name] = spec
        name_by_position[position] = name
        return name

    def add_edge(a: Coord3D, b: Coord3D) -> None:
        _edge_axis(a, b)
        edges_by_position.add(_canonical_edge(a, b))

    # Add patch nodes first, so routed terminal edges reuse their descriptive
    # names instead of replacing them with generic route-cell names.
    for layer in ordered_layers:
        time = _integer(_field(layer, "time"), "layer time")
        z = z_by_time[time]
        layer_patches: dict[PatchKey, tuple[str, Coord3D, Any]] = {}
        for patch in _items(
            _field(layer, "patches"), f"layer {time} patches"
        ):
            key = _patch_key(patch)
            position_2d = _coord2(
                _field(patch, "position"),
                f"layer {time} patch {key} position",
            )
            position = (position_2d[0], position_2d[1], z)
            if position in name_by_position:
                raise ConversionError(
                    f"Layer {time} contains overlapping patches at {position_2d}"
                )
            name = add_node(position, _patch_node_name(key, time))
            orientation_by_node[name] = _integer(
                _field(patch, "orientation"),
                f"layer {time} patch {key} orientation",
            )
            if key in layer_patches:
                raise ConversionError(f"Layer {time} repeats patch identity {key}")
            layer_patches[key] = (name, position, patch)
        patches_by_time[time] = layer_patches

    # Lift every routed 2D unit edge into its layer's z plane.  pipe_edges
    # already includes the terminal patch-to-contact edges.
    for layer in ordered_layers:
        time = _integer(_field(layer, "time"), "layer time")
        z = z_by_time[time]
        for connection in _items(
            _field(layer, "connections"), f"layer {time} connections"
        ):
            measurement_id = _integer(
                _field(connection, "measurement_id"),
                f"layer {time} measurement_id",
            )
            for raw_edge in _items(
                _field(connection, "pipe_edges", ()),
                f"layer {time} measurement {measurement_id} pipe_edges",
            ):
                if (
                    isinstance(raw_edge, (str, bytes))
                    or not isinstance(raw_edge, Sequence)
                    or len(raw_edge) != 2
                ):
                    raise ConversionError(
                        f"Layer {time}, measurement {measurement_id} has invalid "
                        f"pipe edge {raw_edge!r}"
                    )
                start_2d = _coord2(raw_edge[0], "pipe edge start")
                end_2d = _coord2(raw_edge[1], "pipe edge end")
                start = (start_2d[0], start_2d[1], z)
                end = (end_2d[0], end_2d[1], z)
                add_node(start, _route_node_name(time, start_2d))
                add_node(end, _route_node_name(time, end_2d))
                add_edge(start, end)

            # A local ancilla Y measurement terminates an S-family gadget.  It
            # has no routing edges, so color its patch cube explicitly.
            for terminal_index, terminal in enumerate(
                _items(
                    _field(connection, "terminals", ()),
                    f"layer {time} measurement {measurement_id} terminals",
                )
            ):
                terminal_kind = str(_field(terminal, "kind", "")).lower()
                pauli = str(_field(terminal, "pauli", "")).upper()
                contact = _field(terminal, "contact_cell", None)

                if terminal_kind == "ancilla" and pauli == "Y":
                    patch_position = _field(terminal, "patch_position", None)
                    if patch_position is None:
                        raise ConversionError(
                            f"Layer {time}, measurement {measurement_id}: local "
                            "Y terminal is missing patch_position"
                        )
                    patch_2d = _coord2(patch_position, "Y terminal patch position")
                    patch_3d = (patch_2d[0], patch_2d[1], z)
                    patch_node = name_by_position.get(patch_3d)
                    if patch_node is None:
                        raise ConversionError(
                            f"Layer {time}, measurement {measurement_id}: local "
                            f"Y patch {patch_2d} is absent"
                        )
                    add_node(patch_3d, patch_node, other="S")

                if terminal_kind != "magic":
                    continue
                if contact is None:
                    raise ConversionError(
                        f"Layer {time}, measurement {measurement_id}: magic "
                        "terminal is missing contact_cell"
                    )
                contact_2d = _coord2(contact, "magic terminal contact")
                side = str(_field(terminal, "side", "")).upper()
                if side not in _SIDE_VECTOR:
                    raise ConversionError(
                        f"Layer {time}, measurement {measurement_id}: invalid "
                        f"magic exit side {side!r}"
                    )
                direction = _SIDE_VECTOR[side]
                outside_2d = (
                    contact_2d[0] + direction[0],
                    contact_2d[1] + direction[1],
                )
                contact_3d = (contact_2d[0], contact_2d[1], z)
                outside_3d = (outside_2d[0], outside_2d[1], z)
                add_node(contact_3d, _route_node_name(time, contact_2d))
                if include_magic_caps:
                    add_node(
                        outside_3d,
                        f"magic_m{measurement_id}_{terminal_index}_t{time}",
                        other="T",
                    )
                    add_edge(contact_3d, outside_3d)
                else:
                    add_node(
                        contact_3d,
                        _route_node_name(time, contact_2d),
                        other="T",
                    )

    if include_worldlines:
        for previous_time, current_time in zip(times, times[1:]):
            previous = patches_by_time[previous_time]
            current = patches_by_time[current_time]
            for key in sorted(previous.keys() & current.keys()):
                if key[0] == "data" and _has_data_prepare_break(
                    layer_by_time[previous_time], key[1]
                ):
                    continue
                _, previous_position, _ = previous[key]
                _, current_position, _ = current[key]
                if previous_position[:2] != current_position[:2]:
                    raise ConversionError(
                        f"Patch {key} moves from {previous_position[:2]} to "
                        f"{current_position[:2]}; pyzx_routing worldlines must "
                        "remain spatially fixed"
                    )
                add_edge(previous_position, current_position)

    if include_io_ports:
        first_time = times[0]
        first_z = z_by_time[first_time]
        for key, (_, patch_position, _patch) in sorted(
            patches_by_time[first_time].items()
        ):
            if key[0] != "data":
                continue
            port_position = (patch_position[0], patch_position[1], first_z - 1)
            port_name = add_node(
                port_position,
                f"input_q{key[1]}",
                other={"type": "input", "qubit": key[1]},
            )
            orientation_by_node[port_name] = initial_orientations.get(key[1], 0)
            add_edge(port_position, patch_position)

        last_time = times[-1]
        last_z = z_by_time[last_time]
        for key, (_, patch_position, patch) in sorted(
            patches_by_time[last_time].items()
        ):
            if key[0] != "data" or _has_data_prepare_break(
                ordered_layers[-1], key[1]
            ):
                continue
            port_position = (patch_position[0], patch_position[1], last_z + 1)
            port_name = add_node(
                port_position,
                f"output_q{key[1]}",
                other={"type": "output", "qubit": key[1]},
            )
            patch_orientation = _integer(
                _field(patch, "orientation"), "output patch orientation"
            )
            orientation_by_node[port_name] = _orientation_after_layer(
                ordered_layers[-1], key[1], patch_orientation
            )
            add_edge(patch_position, port_position)

    axes_by_node: dict[str, set[int]] = {name: set() for name in nodes}
    for start, end in edges_by_position:
        start_name = name_by_position[start]
        end_name = name_by_position[end]
        axis = _edge_axis(start, end)
        axes_by_node[start_name].add(axis)
        axes_by_node[end_name].add(axis)

    for name, orientation in orientation_by_node.items():
        position = tuple(nodes[name]["position"])
        nodes[name]["tqec"] = _patch_tqec(
            orientation,
            axes_by_node[name],
            node_name=name,
            position=position,
        )

    edges = [
        (name_by_position[start], name_by_position[end])
        for start, end in sorted(edges_by_position)
    ]
    return {"nodes": nodes, "edges": edges}


def _load_local_pipe_module() -> ModuleType:
    """Load the sibling ``pipe.py`` even if another package is named pipe."""

    module_name = "_topols_local_pipe"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing

    pipe_path = Path(__file__).with_name("pipe.py")
    if not pipe_path.exists():
        raise ImportError(f"Could not find sibling pipe.py at {pipe_path}")
    spec = importlib.util.spec_from_file_location(module_name, pipe_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load pipe.py from {pipe_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def create_routing_pipe_diagram(
    routing_result: Any,
    *,
    include_worldlines: bool = True,
    include_io_ports: bool = True,
    include_magic_caps: bool = True,
    input_orientations: Mapping[int, int] | None = None,
    time_origin: int = 1,
    **pipe_kwargs: Any,
) -> dict[str, Any]:
    """Convert a routing result and call ``pipe.create_manual_pipe_diagram``.

    ``pipe_kwargs`` are forwarded unchanged.  In particular, use
    ``save_image_path`` and ``save_bgraph_path`` to write the diagram outputs.
    Route-cell labels are inferred by ``pipe.py``.  Patch labels preserve their
    routing orientations while translating measurement X/Z to the opposite
    pipe boundary Z/X.  ``pipe.py`` cannot represent a single cube incident on
    all three axes; an unusual routed patch using both x and y boundaries in one
    layer therefore raises ``ConversionError`` instead of silently changing its
    boundary colors.
    """

    pipe_inputs = routing_to_pipe_inputs(
        routing_result,
        include_worldlines=include_worldlines,
        include_io_ports=include_io_ports,
        include_magic_caps=include_magic_caps,
        input_orientations=input_orientations,
        time_origin=time_origin,
    )
    pipe_module = _load_local_pipe_module()
    pipe_kwargs.setdefault("require_tqec", False)
    result = pipe_module.create_manual_pipe_diagram(
        nodes=pipe_inputs["nodes"],
        edges=pipe_inputs["edges"],
        **pipe_kwargs,
    )
    result["conversion_inputs"] = pipe_inputs
    return result


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert pyzx_routing.save_routing_json output into a pipe diagram"
        )
    )
    parser.add_argument("routing_json", type=Path, help="routing JSON input")
    parser.add_argument("--image", type=Path, help="PNG output path")
    parser.add_argument(
        "--bgraph",
        type=Path,
        help="pipe.py .bgraph output path (S/T simulation is not yet supported)",
    )
    parser.add_argument(
        "--show-labels", action="store_true", help="draw node labels"
    )
    parser.add_argument(
        "--no-worldlines",
        action="store_true",
        help="do not connect persistent patches between layers",
    )
    parser.add_argument(
        "--no-io-ports",
        action="store_true",
        help="do not infer input/output cap cubes",
    )
    parser.add_argument(
        "--no-magic-caps",
        action="store_true",
        help="color perimeter exits as T instead of adding outside cap cubes",
    )
    parser.add_argument(
        "--time-origin",
        type=int,
        default=1,
        help="z coordinate of the first routing layer (default: 1)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_argument_parser()
    args = parser.parse_args(argv)
    image_path = args.image
    if image_path is None and args.bgraph is None:
        image_path = args.routing_json.with_name(
            args.routing_json.stem + "_pipe.png"
        )

    try:
        routing_result = load_routing_json(args.routing_json)
        diagram = create_routing_pipe_diagram(
            routing_result,
            include_worldlines=not args.no_worldlines,
            include_io_ports=not args.no_io_ports,
            include_magic_caps=not args.no_magic_caps,
            time_origin=args.time_origin,
            show_labels=args.show_labels,
            save_image_path=image_path,
            save_bgraph_path=args.bgraph,
            plot=False,
        )
    except (ConversionError, OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))

    if image_path is not None:
        print(f"IMAGE={image_path}")
    if args.bgraph is not None:
        print(f"BGRAPH={args.bgraph}")
    print("METRICS=" + json.dumps(diagram["metrics"], ensure_ascii=False))
    return 0


__all__ = [
    "ConversionError",
    "create_routing_pipe_diagram",
    "load_routing_json",
    "routing_to_pipe_inputs",
]


if __name__ == "__main__":
    raise SystemExit(main())
