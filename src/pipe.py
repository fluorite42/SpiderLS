"""Manual custom pipe diagram helpers for pyzx.ipynb."""

import pickle
from pathlib import Path
import sys

# Manual pipe diagram helper.
# This module is independent of CNOT/QASM/PyZX circuit extraction.  You list
# every block coordinate, give each block its x/y/z face label, then list which
# blocks are connected by unit grid edges. H blocks are inserted when neighboring
# pipe colors disagree.

_repo_src = Path.cwd() / "src"
if not _repo_src.exists():
    _repo_src = Path.cwd().parent / "src"
if _repo_src.exists() and str(_repo_src) not in sys.path:
    sys.path.insert(0, str(_repo_src))

def _running_in_notebook():
    """Return True when this module is running inside a live Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    shell = get_ipython()
    return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"


from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

try:
    from IPython.display import display
except ImportError:
    display = None


def save_bigraph(filename, bgraph_metadata, edge_metadata):
    """Save bgraph metadata in the same pickle format used by TopoLS."""
    data = {
        "bgraph_metadata": bgraph_metadata,
        "edge_metadata": edge_metadata,
    }
    with open(filename, "wb") as f:
        pickle.dump(data, f)


X_COLOR = "#C94C66"   # X boundary
Z_COLOR = "#4F81A6"   # Z boundary

AXIS_COLOR = {
    "X": X_COLOR,
    "Z": Z_COLOR,
}


def tqec_axis_colors(tqec):
    """Map a TQEC label such as 'ZXX' to per-axis colors."""
    return {
        "x": AXIS_COLOR[tqec[0]],
        "y": AXIS_COLOR[tqec[1]],
        "z": AXIS_COLOR[tqec[2]],
    }


def needs_color_transition(tqec1, tqec2, edge_axis):
    """Return True when two pipe endpoints disagree on transverse colors."""
    c1 = tqec_axis_colors(tqec1)
    c2 = tqec_axis_colors(tqec2)
    return any(c1[axis] != c2[axis] for axis in {"x", "y", "z"} - {edge_axis})


def midpoint(a, b):
    """Return the midpoint between two 3D points."""
    return tuple((a[i] + b[i]) / 2 for i in range(3))


def draw_prism(ax, center, dims, face_colors, edgecolor="black", lw=0.2):
    """Draw a rectangular prism on a 3D axes."""
    x, y, z = center
    dx, dy, dz = dims
    x0, x1 = x - dx, x + dx
    y0, y1 = y - dy, y + dy
    z0, z1 = z - dz, z + dz

    faces = [
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
        [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y0, z1), (x1, y0, z1), (x1, y0, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
    ]
    for face, color in zip(faces, face_colors):
        ax.add_collection3d(
            Poly3DCollection([face], facecolors=color, edgecolors=edgecolor, linewidths=lw)
        )


def draw_node(ax, pos, size, colors):
    """Draw a cube node."""
    half = size / 2
    draw_prism(ax, pos, (half, half, half), colors)


def edge_axis(p1, p2):
    """Return the x/y/z axis name for a unit edge."""
    dx, dy, dz = (p2[i] - p1[i] for i in range(3))
    if abs(dx) == 1:
        return "x"
    if abs(dy) == 1:
        return "y"
    if abs(dz) == 1:
        return "z"
    raise ValueError("Invalid edge; expected a unit axis-aligned segment.")


def edge_endpoints(p1, p2, cube_half):
    """Return the visible pipe endpoints after trimming cube halves."""
    dx, dy, dz = (p2[i] - p1[i] for i in range(3))
    if abs(dx) == 1:
        return (
            (p1[0] + cube_half * dx, p1[1], p1[2]),
            (p2[0] - cube_half * dx, p2[1], p2[2]),
        )
    if abs(dy) == 1:
        return (
            (p1[0], p1[1] + cube_half * dy, p1[2]),
            (p2[0], p2[1] - cube_half * dy, p2[2]),
        )
    if abs(dz) == 1:
        return (
            (p1[0], p1[1], p1[2] + cube_half * dz),
            (p2[0], p2[1], p2[2] - cube_half * dz),
        )
    raise ValueError("Invalid edge; expected a unit axis-aligned segment.")


def draw_edge(ax, center, axis, length, thickness, colors):
    """Draw a pipe segment."""
    half_len = length / 2
    half_thick = thickness / 2
    if axis == "x":
        dims = (half_len, half_thick, half_thick)
    elif axis == "y":
        dims = (half_thick, half_len, half_thick)
    else:
        dims = (half_thick, half_thick, half_len)
    draw_prism(ax, center, dims, colors)


def draw_transition_band(ax, center, axis, edge_thickness, band_len, color="yellow", epsilon=0.02):
    """Draw a yellow collar band for an automatically inserted H block."""
    t = (edge_thickness + epsilon) / 2
    l = band_len / 2
    if axis == "x":
        dims = (l, t, t)
    elif axis == "y":
        dims = (t, l, t)
    else:
        dims = (t, t, l)
    draw_prism(ax, center, dims, [color] * 6, edgecolor=color, lw=0.0)


def draw_connected_edge(ax, p1, p2, node1, node2, cube_size):
    """Draw a pipe edge, splitting it when a color transition is required."""
    cube_half = cube_size / 2
    edge_thickness = cube_size
    start, end = edge_endpoints(p1, p2, cube_half)
    axis = edge_axis(p1, p2)
    mid = midpoint(start, end)
    edge_length = 1 - 2 * cube_half

    tqec1 = node1.get("tqec")
    tqec2 = node2.get("tqec")
    if tqec1 is not None and tqec2 is not None:
        c1 = tqec_axis_colors(tqec1)
        c2 = tqec_axis_colors(tqec2)
        if needs_color_transition(tqec1, tqec2, axis):
            draw_edge(ax, midpoint(start, mid), axis, edge_length / 2, edge_thickness, [c1[a] for a in ["x", "x", "y", "y", "z", "z"]])
            draw_edge(ax, midpoint(mid, end), axis, edge_length / 2, edge_thickness, [c2[a] for a in ["x", "x", "y", "y", "z", "z"]])
            draw_transition_band(ax, mid, axis, edge_thickness, edge_thickness * 0.25, epsilon=edge_thickness * 0.05)
        else:
            draw_edge(ax, mid, axis, edge_length, edge_thickness, [c1[a] for a in ["x", "x", "y", "y", "z", "z"]])
    elif tqec1 is not None or tqec2 is not None:
        tqec = tqec1 if tqec1 is not None else tqec2
        colors = tqec_axis_colors(tqec)
        draw_edge(ax, mid, axis, edge_length, edge_thickness, [colors[a] for a in ["x", "x", "y", "y", "z", "z"]])


def get_node_face_colors(node):
    """Return six cube face colors for a node."""
    other = node.get("other")
    tqec = node.get("tqec")
    if isinstance(other, dict) and other.get("type") in {"input", "output"}:
        return ["gray"] * 6
    if other == "S":
        return ["green"] * 6
    if other == "T":
        return ["purple"] * 6
    if tqec is not None:
        colors = tqec_axis_colors(tqec)
        return [colors["x"], colors["x"], colors["y"], colors["y"], colors["z"], colors["z"]]
    return ["black"] * 6


def set_axes_equal(ax):
    """Set a 3D axes to equal scale on all dimensions."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()
    x_mid = sum(x_limits) / 2
    y_mid = sum(y_limits) / 2
    z_mid = sum(z_limits) / 2
    max_range = max(
        abs(x_limits[1] - x_limits[0]),
        abs(y_limits[1] - y_limits[0]),
        abs(z_limits[1] - z_limits[0]),
    ) / 2
    ax.set_xlim3d([x_mid - max_range, x_mid + max_range])
    ax.set_ylim3d([y_mid - max_range, y_mid + max_range])
    ax.set_zlim3d([z_mid - max_range, z_mid + max_range])
    ax.set_box_aspect([1, 1, 1])

AXIS_NAMES = ("x", "y", "z")
AXIS_INDEX = {"x": 0, "i": 0, "0": 0, "y": 1, "j": 1, "1": 1, "z": 2, "k": 2, "2": 2}
TQEC_CANDIDATES = tuple(a + b + c for a in "XZ" for b in "XZ" for c in "XZ")


def _as_pos(value):
    """Normalize a coordinate-like object to an integer (x, y, z) tuple."""
    if value is None or len(value) != 3:
        raise ValueError(f"Position must have exactly 3 coordinates: {value}")
    return tuple(int(x) for x in value)


def _first(mapping, *keys):
    """Return the first explicitly provided value from a dict-like object."""
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            return mapping[key]
    return None


def _normalize_kind(value):
    """Normalize a ZX kind to 'X' or 'Z'."""
    if value is None:
        return None
    kind = str(value).upper()
    if kind in {"X", "X_NODE", "XNODE"}:
        return "X"
    if kind in {"Z", "Z_NODE", "ZNODE"}:
        return "Z"
    raise ValueError(f"Node kind must be 'X' or 'Z', got {value!r}")


def _normalize_other(value):
    """Normalize terminal metadata used by the TopoLS drawing helpers."""
    if isinstance(value, dict):
        value = dict(value)
        if isinstance(value.get("type"), str):
            value["type"] = value["type"].lower()
        return value
    if isinstance(value, str):
        other = value.upper()
        if other in {"S", "T"}:
            return other
        if other in {"H", "HADAMARD"}:
            raise ValueError("Manual H nodes are not supported; H blocks are inserted automatically.")
    return value


def _normalize_face_label(value):
    """Normalize one face label to X or Z."""
    label = str(value).strip().upper()
    if label in {"X", "RED"}:
        return "X"
    if label in {"Z", "BLUE"}:
        return "Z"
    raise ValueError(f"Face labels must be X/Z or red/blue, got {value!r}")


def _normalize_tqec(value):
    """Normalize a manual TQEC face string such as XZX."""
    if value is None:
        return None
    tqec = "".join(_normalize_face_label(part) for part in value) if not isinstance(value, str) else value.strip().upper()
    if len(tqec) != 3 or any(part not in {"X", "Z"} for part in tqec):
        raise ValueError(f"TQEC must be a three-letter X/Z label such as 'XZX', got {value!r}")
    return tqec


def _tqec_from_faces_spec(spec):
    """Read manual x/y/z face labels from tqec=... or faces={x:..., y:..., z:...}."""
    tqec = _normalize_tqec(_first(spec, "tqec", "tqec_type", "label"))
    if tqec is not None:
        return tqec

    faces = _first(spec, "faces", "axis_faces")
    if faces is None:
        return None
    if isinstance(faces, str):
        return _normalize_tqec(faces)
    if isinstance(faces, dict):
        return "".join(_normalize_face_label(faces[axis]) for axis in AXIS_NAMES)
    return _normalize_tqec(faces)


def _normalize_axis(value):
    """Normalize x/y/z, i/j/k, 0/1/2, or signed axis names to axis index 0/1/2."""
    if value is None:
        return None
    if isinstance(value, int) and value in {0, 1, 2}:
        return value
    key = str(value).strip().lower()
    if key[:1] in {"+", "-"}:
        key = key[1:]
    if key in AXIS_INDEX:
        return AXIS_INDEX[key]
    raise ValueError(f"Axis must be one of x/y/z, i/j/k, or 0/1/2, got {value!r}")


def _face_axis_from_spec(spec):
    """Read the distinguished face direction from a node spec."""
    return _normalize_axis(_first(spec, "face_axis", "face", "direction", "orientation", "axis", "blue_face", "red_face"))


def _expand_axis_aligned_path(points):
    """Expand corner points into unit grid steps."""
    points = [_as_pos(p) for p in points]
    if len(points) < 2:
        raise ValueError("Each path must contain at least two points.")

    expanded = [points[0]]
    for start, end in zip(points, points[1:]):
        delta = [end[i] - start[i] for i in range(3)]
        axes = [i for i, d in enumerate(delta) if d != 0]
        if len(axes) != 1:
            raise ValueError(f"Path segment must be axis-aligned: {start} -> {end}")
        axis = axes[0]
        step = 1 if delta[axis] > 0 else -1
        current = list(start)
        while tuple(current) != end:
            current[axis] += step
            expanded.append(tuple(current))
    return expanded


def _edge_key(a, b):
    """Build a direction-independent edge key."""
    return tuple(sorted((a, b), key=str))


def _unit_edge_axis(p1, p2):
    """Return the axis index of an adjacent unit edge."""
    delta = [p2[i] - p1[i] for i in range(3)]
    axes = [i for i, d in enumerate(delta) if d != 0]
    if len(axes) != 1 or abs(delta[axes[0]]) != 1:
        raise ValueError(f"Edge must connect adjacent axis-aligned cubes: {p1} -> {p2}")
    return axes[0]


def _tqec_valid_for_axis(tqec, axis):
    """A pipe needs different colors on the two faces transverse to its axis."""
    transverse = [i for i in range(3) if i != axis]
    return tqec[transverse[0]] != tqec[transverse[1]]


def _tqec_valid_for_axes(tqec, axes):
    return all(_tqec_valid_for_axis(tqec, axis) for axis in axes)


def _tqec_from_kind(kind, axes, face_axis=None):
    """Derive the TQEC string from ZX kind, incident axes, and optional face axis."""
    kind = _normalize_kind(kind)
    if kind is None:
        raise ValueError("ZX kind is required to derive a TQEC label.")

    if face_axis is not None:
        face_axis = _normalize_axis(face_axis)
        if kind == "Z":
            tqec = "".join("Z" if i == face_axis else "X" for i in range(3))
            face_desc = "blue/Z"
        else:
            tqec = "".join("X" if i == face_axis else "Z" for i in range(3))
            face_desc = "red/X"
        if axes and not _tqec_valid_for_axes(tqec, axes):
            axis_names = ", ".join(AXIS_NAMES[i] for i in sorted(axes))
            raise ValueError(
                f"{kind} node with {face_desc} face={AXIS_NAMES[face_axis]!r} gives tqec={tqec}, "
                f"which is invalid for incident pipe axes {{{axis_names}}}."
            )
        return tqec

    target_x_count = 1 if kind == "X" else 2
    candidates = [
        tqec for tqec in TQEC_CANDIDATES
        if tqec.count("X") == target_x_count and _tqec_valid_for_axes(tqec, axes)
    ]
    if not candidates:
        axis_names = ", ".join(AXIS_NAMES[i] for i in sorted(axes))
        raise ValueError(f"Cannot derive a valid TQEC label for {kind} node on axes {{{axis_names}}}.")
    return min(candidates)


def _normalize_manual_nodes(nodes):
    """Normalize user node metadata for create_pipe_diagram."""
    metadata = {}
    pos_to_name = {}
    if nodes is None:
        return metadata, pos_to_name

    items = nodes.items() if isinstance(nodes, dict) else enumerate(nodes)
    for fallback_name, spec in items:
        if isinstance(spec, dict):
            name = spec.get("name", fallback_name)
            if "position" not in spec:
                raise ValueError(f"Node {name!r} needs a position.")
            position = _as_pos(spec["position"])
            kind = _normalize_kind(spec.get("kind", spec.get("zx", spec.get("node_type"))))
            other = _normalize_other(spec.get("other"))
            face_axis = _face_axis_from_spec(spec)
            tqec = _tqec_from_faces_spec(spec)
        else:
            name = fallback_name
            position = _as_pos(spec)
            kind = other = face_axis = tqec = None

        if face_axis is not None and kind is None:
            raise ValueError(f"Node {name!r} uses a face axis, so it also needs kind='X' or kind='Z'.")
        if position in pos_to_name:
            raise ValueError(f"Two named nodes share the same position: {position}")

        metadata[name] = {"position": position, "tqec": tqec, "kind": kind, "other": other, "face_axis": face_axis}
        pos_to_name[position] = name
    return metadata, pos_to_name


def _add_or_get_node(metadata, pos_to_name, position, prefix, index, other=None):
    """Reuse an existing node at position or create an unnamed path node."""
    if position in pos_to_name:
        return pos_to_name[position]
    base = f"{prefix}_{index}"
    name = base
    suffix = 1
    while name in metadata:
        name = f"{base}_{suffix}"
        suffix += 1
    metadata[name] = {"position": position, "tqec": None, "kind": None, "other": other, "face_axis": None}
    pos_to_name[position] = name
    return name


def _build_adjacency_and_axes(bgraph_metadata, edge_metadata):
    adjacency = {name: set() for name in bgraph_metadata}
    axes_by_node = {name: set() for name in bgraph_metadata}
    for (n1, n2), (p1, p2) in edge_metadata.items():
        axis = _unit_edge_axis(tuple(p1), tuple(p2))
        adjacency[n1].add(n2)
        adjacency[n2].add(n1)
        axes_by_node[n1].add(axis)
        axes_by_node[n2].add(axis)
    return adjacency, axes_by_node


def _connected_components(adjacency):
    seen = set()
    components = []
    for start in adjacency:
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        components.append(component)
    return components


def _nearest_valid_tqec(preferred, axes):
    valid = [tqec for tqec in TQEC_CANDIDATES if _tqec_valid_for_axes(tqec, axes)]
    if not valid:
        axis_names = ", ".join(AXIS_NAMES[i] for i in sorted(axes))
        raise ValueError(f"No valid TQEC label exists for axes {{{axis_names}}}.")
    return min(valid, key=lambda tqec: (sum(a != b for a, b in zip(tqec, preferred)), tqec))


def _assign_tqec_from_zx_kinds(bgraph_metadata, edge_metadata, default_kind="Z", require_branch_kind=True):
    """Assign TQEC labels from ZX metadata and propagate them through plain path nodes."""
    default_kind = _normalize_kind(default_kind)
    adjacency, axes_by_node = _build_adjacency_and_axes(bgraph_metadata, edge_metadata)

    for name, neighbors in adjacency.items():
        if (
            require_branch_kind
            and len(neighbors) >= 3
            and bgraph_metadata[name].get("kind") is None
            and bgraph_metadata[name].get("tqec") is None
        ):
            raise ValueError(
                f"Node {name!r} at {bgraph_metadata[name]['position']} has {len(neighbors)} incident paths. "
                "Provide tqec='XZX' or kind='X'/'Z' for this junction."
            )

    assigned = {}
    for name, node in bgraph_metadata.items():
        if node.get("tqec") is not None:
            if not _tqec_valid_for_axes(node["tqec"], axes_by_node[name]):
                axis_names = ", ".join(AXIS_NAMES[i] for i in sorted(axes_by_node[name]))
                raise ValueError(
                    f"Node {name!r} has tqec={node['tqec']!r}, which is invalid for incident axes {{{axis_names}}}."
                )
            assigned[name] = node["tqec"]
        elif node.get("kind") in {"X", "Z"}:
            assigned[name] = _tqec_from_kind(node["kind"], axes_by_node[name], node.get("face_axis"))

    for component in _connected_components(adjacency):
        queue = [name for name in component if name in assigned]
        if not queue:
            start = component[0]
            assigned[start] = _tqec_from_kind(default_kind, axes_by_node[start])
            queue = [start]

        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            for neighbor in sorted(adjacency[node], key=str):
                if neighbor in assigned:
                    continue
                preferred = assigned[node]
                if preferred is not None and _tqec_valid_for_axes(preferred, axes_by_node[neighbor]):
                    assigned[neighbor] = preferred
                else:
                    assigned[neighbor] = _nearest_valid_tqec(preferred or "ZXZ", axes_by_node[neighbor])
                queue.append(neighbor)

    for name, tqec in assigned.items():
        bgraph_metadata[name]["tqec"] = tqec
    return assigned, adjacency, axes_by_node


def _find_h_blocks(bgraph_metadata, edge_metadata):
    """Return one H block for every edge whose endpoint colors disagree."""
    h_blocks = []
    used_centers = set()
    for (n1, n2), (p1, p2) in edge_metadata.items():
        axis = AXIS_NAMES[_unit_edge_axis(tuple(p1), tuple(p2))]
        tqec1 = bgraph_metadata[n1].get("tqec")
        tqec2 = bgraph_metadata[n2].get("tqec")
        if tqec1 is None or tqec2 is None:
            raise ValueError(f"Missing TQEC label on edge {n1!r}-{n2!r}.")
        if not needs_color_transition(tqec1, tqec2, axis):
            continue
        center = tuple((p1[i] + p2[i]) / 2 for i in range(3))
        if center in used_centers:
            raise ValueError(f"Cannot place two H blocks at the same midpoint {center}.")
        used_centers.add(center)
        h_blocks.append({"edge": (n1, n2), "position": center, "axis": axis, "from_tqec": tqec1, "to_tqec": tqec2})
    return h_blocks


def _draw_pipe_bgraph(
    bgraph_metadata,
    edge_metadata,
    *,
    cube_size=0.4,
    figsize=(8, 8),
    show_labels=True,
    h_blocks=None,
    draw_h_blocks=True,
    save_image=None,
    plot=True,
    show_axes=True,
):
    """Draw bgraph metadata as a 3D pipe diagram."""
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")

    for name, node in bgraph_metadata.items():
        draw_node(ax, node["position"], cube_size, get_node_face_colors(node))
        if show_labels:
            x, y, z = node["position"]
            ax.text(x, y, z + cube_size * 0.9, str(name), fontsize=8)

    for n1, n2 in edge_metadata:
        draw_connected_edge(
            ax,
            bgraph_metadata[n1]["position"],
            bgraph_metadata[n2]["position"],
            bgraph_metadata[n1],
            bgraph_metadata[n2],
            cube_size,
        )

    if draw_h_blocks and h_blocks:
        for h_block in h_blocks:
            draw_node(ax, h_block["position"], cube_size * 0.45, ["yellow"] * 6)
            if show_labels:
                x, y, z = h_block["position"]
                ax.text(x, y, z + cube_size * 0.55, "H", fontsize=8, color="black")

    set_axes_equal(ax)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")

    if not show_axes:
        ax.set_axis_off()

    if save_image is not None:
        save_image = Path(save_image)
        save_image.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_image, dpi=300, bbox_inches="tight", pad_inches=0.02)

    if plot and _running_in_notebook() and display is not None:
        display(fig)
    return fig, ax


def calculate_pipe_metrics(bgraph_metadata, edge_metadata=None):
    """Calculate TopoLS-style bounding-box metrics for a pipe diagram."""
    points = [tuple(node["position"]) for node in bgraph_metadata.values()]
    if edge_metadata is not None:
        for p1, p2 in edge_metadata.values():
            points.extend([tuple(p1), tuple(p2)])
    if not points:
        return {"x_length": 0, "y_length": 0, "z_length": 0, "space": 0, "time": 0, "volume": 0, "box_volume": 0, "occupied_cubes": 0, "bounds": None}

    xs, ys, zs = zip(*points)
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    z_min, z_max = min(zs), max(zs)
    x_length = x_max - x_min + 1
    y_length = y_max - y_min + 1
    z_length = z_max - z_min
    z_layers = z_length + 1
    space = x_length * y_length
    return {
        "x_length": x_length,
        "y_length": y_length,
        "z_length": z_length,
        "z_layers": z_layers,
        "space": space,
        "time": z_length,
        "volume": space * z_length,
        "box_volume": space * z_layers,
        "occupied_cubes": len(set(points)),
        "bounds": {"x": (x_min, x_max), "y": (y_min, y_max), "z": (z_min, z_max)},
    }


def create_pipe_diagram(
    paths,
    *,
    nodes=None,
    default_kind="Z",
    default_other=None,
    cube_size=0.4,
    figsize=(8, 8),
    show_labels=True,
    save_bgraph_path=None,
    save_image_path=None,
    require_branch_kind=True,
    draw_h_blocks=True,
    plot=True,
    show_axes=True,
):
    """Create a pipe diagram from explicit axis-aligned paths and node metadata."""
    bgraph_metadata, pos_to_name = _normalize_manual_nodes(nodes)
    edge_metadata = {}

    for path_index, path_spec in enumerate(paths):
        if isinstance(path_spec, dict):
            raw_points = path_spec.get("points", path_spec.get("path"))
            if raw_points is None:
                raise ValueError('Path dict must contain "points" or "path".')
            path_name = path_spec.get("name", f"path{path_index}")
            other = path_spec.get("other", default_other)
        else:
            raw_points = path_spec
            path_name = f"path{path_index}"
            other = default_other

        path_nodes = [
            _add_or_get_node(bgraph_metadata, pos_to_name, position, path_name, i, other=other)
            for i, position in enumerate(_expand_axis_aligned_path(raw_points))
        ]
        for n1, n2 in zip(path_nodes, path_nodes[1:]):
            if n1 != n2:
                edge_metadata.setdefault(_edge_key(n1, n2), (bgraph_metadata[n1]["position"], bgraph_metadata[n2]["position"]))

    tqec_assignments, adjacency, axes_by_node = _assign_tqec_from_zx_kinds(
        bgraph_metadata,
        edge_metadata,
        default_kind=default_kind,
        require_branch_kind=require_branch_kind,
    )
    h_blocks = _find_h_blocks(bgraph_metadata, edge_metadata)
    metrics = calculate_pipe_metrics(bgraph_metadata, edge_metadata)

    if save_bgraph_path is not None:
        save_bgraph_path = Path(save_bgraph_path)
        save_bgraph_path.parent.mkdir(parents=True, exist_ok=True)
        save_bigraph(str(save_bgraph_path), bgraph_metadata, edge_metadata)

    fig = ax = None
    if plot or save_image_path is not None:
        fig, ax = _draw_pipe_bgraph(
            bgraph_metadata,
            edge_metadata,
            cube_size=cube_size,
            figsize=figsize,
            show_labels=show_labels,
            h_blocks=h_blocks,
            draw_h_blocks=draw_h_blocks,
            save_image=save_image_path,
            plot=plot,
            show_axes=show_axes,
        )

    return {
        "bgraph_metadata": bgraph_metadata,
        "edge_metadata": edge_metadata,
        "tqec_assignments": tqec_assignments,
        "h_blocks": h_blocks,
        "metrics": metrics,
        "fig": fig,
        "ax": ax,
    }


def _manual_node_positions(nodes):
    """Return node positions after normalizing node specs once."""
    metadata, _ = _normalize_manual_nodes(nodes)
    return {name: node["position"] for name, node in metadata.items()}


def _normalize_manual_edge(edge, index):
    """Normalize an edge spec to (name, start, end)."""
    if isinstance(edge, dict):
        start = _first(edge, "from", "source", "start", "a")
        end = _first(edge, "to", "target", "end", "b")
        name = edge.get("name", f"edge{index}_{start}_{end}")
    else:
        values = list(edge)
        if len(values) != 2:
            raise ValueError("Each edge must be (start, end) or {'from': start, 'to': end}.")
        start, end = values
        name = f"edge{index}_{start}_{end}"
    if start is None or end is None:
        raise ValueError(f"Edge {index} needs both endpoints.")
    if start == end:
        raise ValueError(f"Edge {name!r} connects a node to itself.")
    return name, start, end


def create_manual_pipe_diagram(
    nodes,
    edges,
    *,
    require_unit_edges=True,
    require_tqec=True,
    show_labels=True,
    show_axes=True,
    **pipe_kwargs,
):
    """
    Create a pipe diagram from explicitly listed blocks and connections.

    Example:
        nodes={
            "j0": {"position": (0, 0, 0), "tqec": "XZX"},
            "j1": {"position": (1, 0, 0), "faces": {"x": "Z", "y": "X", "z": "Z"}},
        }
        edges=[("j0", "j1")]

    By default every named block must provide tqec=... or faces=..., and each
    edge must connect adjacent unit grid blocks. This keeps the input fully
    explicit: no hidden intermediate blocks are generated.

    Set show_labels=False to hide text labels such as j3, out2, and H.
    """
    node_positions = _manual_node_positions(nodes)
    node_metadata, _ = _normalize_manual_nodes(nodes)

    if require_tqec:
        missing = [name for name, node in node_metadata.items() if node.get("tqec") is None]
        if missing:
            raise ValueError(f"Manual pipe nodes need tqec='XZX' or faces={{...}}: {missing}")

    paths = []
    for index, edge in enumerate(edges):
        name, start, end = _normalize_manual_edge(edge, index)
        if start not in node_positions or end not in node_positions:
            raise ValueError(f"Edge {name!r} refers to unknown node(s): {start!r}, {end!r}")
        p1 = node_positions[start]
        p2 = node_positions[end]
        expanded = _expand_axis_aligned_path([p1, p2])
        if require_unit_edges and len(expanded) != 2:
            raise ValueError(
                f"Edge {name!r} spans {len(expanded) - 1} grid steps. "
                "List every intermediate block as a node, or pass require_unit_edges=False."
            )
        paths.append({"name": name, "points": [p1, p2]})

    pipe_kwargs.setdefault("require_branch_kind", False)
    pipe_kwargs.setdefault("show_labels", show_labels)
    pipe_kwargs.setdefault("show_axes", show_axes)
    result = create_pipe_diagram(paths=paths, nodes=nodes, **pipe_kwargs)
    result["generated_paths"] = paths
    result["node_specs"] = node_metadata
    return result


__all__ = [
    "calculate_pipe_metrics",
    "create_manual_pipe_diagram",
    "create_pipe_diagram",
]
