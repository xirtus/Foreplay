"""Cook the matched tissue fixture into an owned, skinned GLB and attachable profile."""

import argparse
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import struct

from persona_tissue_reference import read_fixture, signed_volume, write_json


class SceneBuffers:
    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def add(self, rows, component_type, shape, bounds=False):
        self.data.extend(b"\0" * (-len(self.data) % 4))
        offset = len(self.data)
        letter = {5121: "B", 5123: "H", 5126: "f"}[component_type]
        for row in rows:
            self.data.extend(struct.pack("<" + letter * len(row), *row))
        self.views.append({
            "buffer": 0, "byteOffset": offset, "byteLength": len(self.data) - offset,
        })
        accessor = {
            "bufferView": len(self.views) - 1, "componentType": component_type,
            "count": len(rows), "type": shape,
        }
        if bounds:
            accessor["min"] = [min(column) for column in zip(*rows)]
            accessor["max"] = [max(column) for column in zip(*rows)]
        self.accessors.append(accessor)
        return len(self.accessors) - 1

    def primitive(self, points, indices):
        return {
            "attributes": {
                "POSITION": self.add(points, 5126, "VEC3", bounds=True),
                "JOINTS_0": self.add([(0, 0, 0, 0)] * len(points), 5121, "VEC4"),
                "WEIGHTS_0": self.add([(1, 0, 0, 0)] * len(points), 5126, "VEC4"),
            },
            "indices": self.add([(i,) for i in indices], 5123, "SCALAR"),
        }


def cage_surface(tetrahedra):
    corners = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
    faces = [tuple(tet[i] for i in face) for tet in tetrahedra for face in corners]
    counts = Counter(tuple(sorted(face)) for face in faces)
    return [i for face in faces if counts[tuple(sorted(face))] == 1 for i in face]


def grid_cage(canonical, cells, graded_contact=False, depth_cells=None):
    ranges = [(min(axis), max(axis)) for axis in zip(*canonical)]
    subdivisions = (depth_cells or cells, cells, cells)
    width = cells + 1

    def point_id(index):
        x, y, z = index
        return (x * width + y) * width + z

    positions = [
        [lo + (hi - lo) * i / n for i in range(n + 1)]
        for (lo, hi), n in zip(ranges, subdivisions)
    ]
    if graded_contact:
        # Keep the centre plane and make the outermost depth layer thicker.
        lo, hi = ranges[0]
        depth = subdivisions[0]
        for i in range(depth // 2 + 1, depth + 1):
            positions[0][i] = lo + (hi - lo) * (0.5 + 0.5 * (2 * i / depth - 1)**2)
    points = [list(point) for point in product(*positions)]
    tetrahedra = []
    for origin in product(*(range(n) for n in subdivisions)):
        for axes in permutations(range(3)):
            corner = list(origin)
            tet = [point_id(corner)]
            for axis in axes:
                corner[axis] += 1
                tet.append(point_id(corner))
            if signed_volume(points, tet) < 0:
                tet[2], tet[3] = tet[3], tet[2]
            tetrahedra.append(tet)
    pins = list(range(width**2))
    probes = [
        point_id([round((axis - lo) * n / (hi - lo)) for axis, (lo, hi), n in zip(point, ranges, subdivisions)])
        for point in canonical
    ]
    return points, tetrahedra, pins, probes


def cook(fixture, digest, cells=None, substeps=1, iterations=4, graded_contact=False, depth_cells=None):
    rate = fixture["sample_hz"]
    points = fixture["rest_points_m"]
    tetrahedra = fixture["tetrahedra"]
    pins = fixture["pinned_ids"]
    probes = None
    if cells is not None:
        points, tetrahedra, pins, probes = grid_cage(points, cells, graded_contact, depth_cells)
    driver = fixture["driver"]
    plane_x = driver[0]["indenter_x_m"]
    half_y = max(abs(point[1]) for point in points)
    half_z = max(abs(point[2]) for point in points)
    # The drawn panel covers the expanding rim. Contact uses its tangent plane.
    shell = [[plane_x, y, z] for y in (-1.5 * half_y, 1.5 * half_y) for z in (-1.5 * half_z, 1.5 * half_z)]
    buffers = SceneBuffers()
    body = buffers.primitive(points, cage_surface(tetrahedra))
    garment = buffers.primitive(shell, [0, 2, 3, 0, 3, 1])
    body["material"] = 0
    garment["material"] = 1
    timeline = buffers.add([(row["tick"] / rate,) for row in driver], 5126, "SCALAR", bounds=True)
    animation = []
    for track in (
        [(0.0, row["anchor_y_m"], 0.0) for row in driver],
        [(row["indenter_x_m"] - plane_x, 0.0, 0.0) for row in driver],
    ):
        animation.append({
            "input": timeline, "output": buffers.add(track, 5126, "VEC3"), "interpolation": "LINEAR",
        })

    gltf = {
        "asset": {"version": "2.0", "generator": "Foreplay matched tissue fixture"},
        "extras": {"tissue_fixture_sha256": digest},
        "scenes": [{"nodes": [0, 1, 2]}], "scene": 0,
        "nodes": [
            {"name": "Fixture tissue surface", "mesh": 0, "skin": 0},
            {"name": "Tissue anchor", "children": [3]},
            {"name": "Kinematic garment panel", "mesh": 1, "skin": 1},
            {"name": "Garment joint"},
        ],
        "skins": [{"joints": [1]}, {"joints": [3]}],
        "meshes": [{"primitives": [body]}, {"primitives": [garment]}],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorFactor": [0.71, 0.49, 0.39, 1], "metallicFactor": 0}},
            {"doubleSided": True,
             "pbrMetallicRoughness": {"baseColorFactor": [0.26, 0.4, 0.48, 1], "metallicFactor": 0}},
        ],
        "animations": [{
            "name": "Matched tissue fixture",
            "samplers": animation,
            "channels": [
                {"sampler": 0, "target": {"node": 1, "path": "translation"}},
                {"sampler": 1, "target": {"node": 3, "path": "translation"}},
            ],
        }],
        "buffers": [{"byteLength": len(buffers.data)}],
        "bufferViews": buffers.views,
        "accessors": buffers.accessors,
    }
    if probes is not None:
        gltf["extras"]["tissue_grid"] = {"cells_per_axis": cells, "canonical_probe_ids": probes}
        if graded_contact:
            gltf["extras"]["tissue_grid"]["depth_grading"] = "thick_outer_contact_layer"
        if depth_cells is not None:
            gltf["extras"]["tissue_grid"]["depth_cells"] = depth_cells
    vertices = sorted(set(range(len(points))) - set(pins))
    containing = {}
    for index, tet in enumerate(tetrahedra):
        for vertex in tet:
            containing.setdefault(vertex, index)
    bindings = []
    for vertex in vertices:
        tet = containing[vertex]
        bindings.append({
            "vertex": vertex,
            "cage": {
                "tetrahedron": tet,
                "weights": [float(corner == vertex) for corner in tetrahedra[tet]],
            },
        })
    profile = {"version": 2, "regions": [{
        "id": "glute_left", "anchor_node": 1, "anchor_offset_m": [0, 0, 0],
        "frequency_hz": [6, 6, 6], "damping_ratio": [0.24, 0.24, 0.24], "max_offset_m": 0.045,
        "targets": [{"node": 0, "primitive": 0, "weights": [
            {"vertex": index, "weight": 1.0} for index in vertices
        ]}],
        "close_up": {
            "rest_points_m": points, "tetrahedra": tetrahedra, "pinned_points": pins,
            "config": {
                "density_kg_m3": 1000.0, "edge_compliance": 0.002, "volume_compliance": 1e-15,
                "damping_per_second": 11.0, "max_displacement_m": 0.07,
                "substeps": substeps, "iterations": iterations,
            },
            "surfaces": [{"node": 0, "primitive": 0, "bindings": bindings}],
            "contacts": [{
                "joint_node": 3, "particles": [i for i in vertices if points[i][0] >= 0.06],
                "collider": {"garment_plane": {
                    "point_m": [plane_x, 0, 0], "outward": [1, 0, 0],
                    "clearance_m": 0,
                }},
            }],
        },
    }]}
    return gltf, buffers.data, profile


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    parser.add_argument("--cells-per-axis", choices=(2, 4, 6, 8, 10), type=int,
                        help="regular grid density with the same boundary and driver")
    parser.add_argument("--substeps", choices=range(1, 9), type=int, default=1)
    parser.add_argument("--iterations", choices=range(1, 25), type=int, default=4)
    parser.add_argument("--contact-volume-compliance", type=float,
                        help="override the local volume compliance floor during contact")
    parser.add_argument("--elastic-material", nargs=2, type=float, metavar=("SHEAR_PA", "BULK_PA"),
                        help="use the implicit elastic branch with the given shear and bulk moduli")
    parser.add_argument("--damping-per-second", type=float,
                        help="override damping for a matched material comparison")
    parser.add_argument("--grade-contact-depth", action="store_true",
                        help="thicken the last grid layer so the plate compresses one layer")
    parser.add_argument("--depth-cells", choices=(2, 4, 6, 8), type=int,
                        help="override the X subdivision count while keeping the lateral resolution")
    args = parser.parse_args()
    if (args.grade_contact_depth or args.depth_cells is not None) and args.cells_per_axis is None:
        parser.error("depth options require --cells-per-axis")
    if args.cells_per_axis is not None:
        depth = args.depth_cells or args.cells_per_axis
        if 6 * depth * args.cells_per_axis**2 > 4096:
            parser.error("grid exceeds the runtime limit of 4096 tetrahedra")
    if args.contact_volume_compliance is not None and not 0 <= args.contact_volume_compliance <= 1e-3:
        parser.error("--contact-volume-compliance must be between 0 and 1e-3")
    if args.elastic_material is not None:
        shear, bulk = args.elastic_material
        if not (1 <= shear <= 1e7 and 1 <= bulk <= 1e8):
            parser.error("--elastic-material requires shear in [1, 1e7] and bulk in [1, 1e8] Pa")
    if args.damping_per_second is not None and not 0 <= args.damping_per_second <= 100:
        parser.error("--damping-per-second must be between 0 and 100")
    fixture, digest = read_fixture(args.fixture)
    gltf, data, profile = cook(
        fixture, digest, args.cells_per_axis, args.substeps, args.iterations,
        args.grade_contact_depth, args.depth_cells,
    )
    config = profile["regions"][0]["close_up"]["config"]
    if args.contact_volume_compliance is not None:
        config["contact_local_volume_compliance"] = args.contact_volume_compliance
    if args.elastic_material is not None:
        shear, bulk = args.elastic_material
        config["elastic_material"] = {"shear_pa": shear, "bulk_pa": bulk}
    if args.damping_per_second is not None:
        config["damping_per_second"] = args.damping_per_second
    args.output.mkdir()
    payload = json.dumps(gltf, allow_nan=False, separators=(",", ":")).encode()
    payload += b" " * (-len(payload) % 4)
    data += b"\0" * (-len(data) % 4)
    with (args.output / "matched-source.glb").open("xb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(payload) + len(data), len(payload), b"JSON"))
        stream.write(payload)
        stream.write(struct.pack("<I4s", len(data), b"BIN\0"))
        stream.write(data)
    write_json(args.output / "close-up.json", profile)


if __name__ == "__main__":
    main()
