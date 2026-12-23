#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cook review-only tissue patches on the local fitted Tina DCC export."""

import argparse
from copy import deepcopy
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_garment_compression import MORPH, write_glb, write_take
from cook_persona_mhr_reciprocal_garment import disk_topology, fitted_gap_m, skin_palette
from cook_persona_mhr_studio_shorts import append_accessor, array, glb_read


REGIONS = (
    ("breast_left", "spine_04", 1188, 0.065, 1.235, 1.0, 0.023, 0.038),
    ("breast_right", "spine_04", 1188, -0.065, 1.235, 1.0, 0.023, 0.038),
    ("glute_left", "pelvis", 1189, 0.084, 0.875, -1.0, 0.026, 0.045),
    ("glute_right", "pelvis", 1189, -0.084, 0.875, -1.0, 0.026, 0.045),
)


def world_transforms(document):
    nodes = document["nodes"]
    parents = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}

    @lru_cache(maxsize=None)
    def world(index):
        node = nodes[index]
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        matrix = Matrix.LocRotScale(Vector(node.get("translation", (0, 0, 0))),
                                    Quaternion((w, x, y, z)), Vector(node.get("scale", (1, 1, 1))))
        if "matrix" in node:
            values = node["matrix"]
            matrix = Matrix([values[row::4] for row in range(4)])
        return world(parents[index]) @ matrix if index in parents else matrix

    return [world(index) for index in range(len(nodes))]


def geometry(document, binary, node_id, world):
    node = document["nodes"][node_id]
    primitive, = document["meshes"][node["mesh"]]["primitives"]
    attrs = primitive["attributes"]
    positions = array(document, binary, attrs["POSITION"])
    groups = [[*zip(array(document, binary, attrs[key]),
                    array(document, binary, attrs[key.replace("JOINTS", "WEIGHTS")]))]
              for key in sorted(attrs) if key.startswith("JOINTS_")]
    palette = skin_palette(document, binary, document["skins"][node["skin"]], world)
    posed, linear = [], []
    for position, influences in zip(positions, zip(*groups)):
        weighted = [(palette[index], weight) for joints, weights in influences
                    for index, weight in zip(joints, weights) if weight > 0]
        total = sum(weight for _, weight in weighted)
        matrix = sum((joint * (weight / total) for joint, weight in weighted), Matrix(((0, 0, 0, 0),) * 4))
        posed.append(matrix @ Vector(position))
        linear.append(matrix.to_3x3())
    indices = [item[0] for item in array(document, binary, primitive["indices"])]
    return positions, posed, linear, [tuple(indices[i:i + 3]) for i in range(0, len(indices), 3)]


def on_disk(points, faces, x, y, outward, radius):
    result = []
    for triangle in faces:
        a, b, c = (points[i] for i in triangle)
        center = (a + b + c) / 3
        edge_normal = (b - a).cross(c - a)
        if math.hypot(center.x - x, center.y - y) < radius and center.z * outward > 0.035 \
                and edge_normal.length > 1e-9 and edge_normal.normalized().z * outward > 0.18:
            result.append((0, triangle))
    return disk_topology(points, result)


def duplicate_outer(document, binary, node_id, world, base):
    node = deepcopy(document["nodes"][node_id])
    mesh = deepcopy(document["meshes"][node["mesh"]])
    primitive, = mesh["primitives"]
    raw, points, transforms, _ = base
    displaced = []
    for position, point, transform in zip(raw, points, transforms):
        outward = Vector((point.x * 0.8, 0, point.z + 0.016)).normalized()
        displaced.append(tuple(Vector(position) + transform.inverted() @ (0.0045 * outward)))
    primitive["attributes"]["POSITION"] = append_accessor(document, binary, displaced, 5126, "VEC3", bounds=True)
    material = deepcopy(document["materials"][primitive["material"]])
    material["name"] = "Review overlayer"
    material["pbrMetallicRoughness"]["baseColorFactor"] = [0.53, 0.82, 0.95, 1.0]
    primitive["material"] = len(document["materials"])
    document["materials"].append(material)
    node["name"] = "Tina review overlayer"
    node["mesh"] = len(document["meshes"])
    document["meshes"].append(mesh)
    new_node = len(document["nodes"])
    document["nodes"].append(node)
    for scene in document["scenes"]:
        if node_id in scene["nodes"]:
            scene["nodes"].append(new_node)
    for candidate in document["nodes"]:
        if node_id in candidate.get("children", []):
            candidate["children"].append(new_node)
    return new_node


def cloth_patch(geometry_data, node_id, x, y, outward, radius):
    _, posed, _, source_triangles = geometry_data
    points, triangles, pins, refs = on_disk(posed, source_triangles, x, y, outward, radius)
    particles = [{"node": node_id, "primitive": part, "vertex": vertex} for (part, vertex), *_ in refs]
    aliases = [{"particle": i, "node": node_id, "primitive": part, "vertex": vertex}
               for i, (_, *duplicates) in enumerate(refs) for part, vertex in duplicates]
    return points, triangles, pins, particles, aliases


def region_for(spec, body, anchor, frame, clothes):
    name, _, cloth_node, x, y, outward, radius, cloth_radius = spec
    points, triangles, boundary, refs = on_disk(body[1], body[3], x, y, outward, radius)
    cloth_points, cloth_faces, pins, particles, aliases = cloth_patch(clothes[cloth_node], cloth_node, x, y, outward, cloth_radius)
    center = sum(points, Vector((0, 0, 0))) / len(points)
    core = center + Vector((0, 0, -0.020 * outward))
    tetrahedra, map_binding = [], {}
    for a, b, c in triangles:
        volume = (points[b] - points[a]).cross(points[c] - points[a]).dot(core - points[a])
        if abs(volume) < 1e-10:
            raise ValueError(f"Degenerate tet in {name}")
        tet = [a, b, c, len(points)] if volume > 0 else [a, c, b, len(points)]
        for i, index in enumerate(tet[:3]):
            map_binding.setdefault(index, {"tetrahedron": len(tetrahedra), "weights": [float(k == i) for k in range(4)]})
        tetrahedra.append(tet)
    mobile = set(range(len(points))) - set(boundary)
    probes, gaps = [], []
    for index in sorted(mobile):
        point = points[index]
        try:
            gap = fitted_gap_m(point, cloth_points, cloth_faces)
        except ValueError:
            continue
        binding = map_binding[index]
        probes.append({"particles": tetrahedra[binding["tetrahedron"]], "weights": binding["weights"]})
        gaps.append(gap)
    for tet in tetrahedra:
        if not any(index in mobile for index in tet[:3]):
            continue
        sample = sum((points[index] for index in tet[:3]), Vector((0, 0, 0))) / 3
        try:
            gap = fitted_gap_m(sample, cloth_points, cloth_faces)
        except ValueError:
            continue
        probes.append({"particles": tet, "weights": [1.0 / 3.0] * 3 + [0.0]})
        gaps.append(gap)
    if not mobile or not gaps:
        raise ValueError(f"Missing mobile cooked patch or contact samples on {name}")
    step = max(1, math.ceil(len(probes) / 128))
    inverse_rotation = frame.to_quaternion().inverted()
    local = lambda point: list(inverse_rotation @ (point - frame.translation))
    bindings, weights = [], []
    for i, entries in enumerate(refs):
        for _, vertex in entries:
            bindings.append({"vertex": vertex, "cage": map_binding[i]})
            # Exact unit bindings let contact probes sample the native animated skin.
            # Cage pins at the patch boundary keep the close-up residual continuous.
            weights.append({"vertex": vertex, "weight": 1.0})
    config = {"surface_density_kg_m2": 0.40, "clearance_m": max(0.0004, min(0.004, min(gaps) - 0.0003)),
              "capture_distance_m": max(0.018, max(gaps) + 0.007), "stretch_compliance_m_per_n": 0.0015,
              "follow_rate_per_second": 34.0, "max_displacement_m": 0.035}
    return {
        "id": name, "anchor_node": anchor, "anchor_offset_m": local(center),
        "frequency_hz": [5.4, 4.6, 5.0], "damping_ratio": [0.46, 0.42, 0.48], "max_offset_m": 0.016,
        "targets": [{"node": 1, "primitive": 0, "weights": weights}],
        "close_up": {"rest_points_m": [local(point) for point in [*points, core]], "tetrahedra": tetrahedra,
                     "pinned_points": [*boundary, len(points)], "surfaces": [{"node": 1, "primitive": 0, "bindings": bindings}],
                     "garment": {"particles": particles, "triangles": cloth_faces, "pinned": pins, "probes": probes[::step],
                                 "transfer": aliases, "config": config}},
    }, {"region": name, "minimum_source_gap_m": min(gaps), "maximum_source_gap_m": max(gaps),
         "skin_points": len(points), "mobile_skin_points": len(mobile), "garment_particles": len(particles), "tets": len(tetrahedra)}


def add_shell(garment, outer, outer_geometry, spec):
    _, _, _, x, y, outward, _, cloth_radius = spec
    _, triangles, pinned, particles, aliases = cloth_patch(outer_geometry, outer, x, y, outward, cloth_radius)
    first = len(garment["particles"])
    garment["particles"].extend(particles)
    garment["triangles"].extend([[i + first for i in triangle] for triangle in triangles])
    garment["pinned"].extend(i + first for i in pinned)
    garment["transfer"].extend(alias | {"particle": first + alias["particle"]} for alias in aliases)
    garment["layer_starts"] = [first]
    garment["layer_contact"] = {"clearance_m": 0.002, "capture_distance_m": 0.022,
                                "edge_capture_m": 0.0005, "compliance_m_per_n": 2e-7}


def add_load_morph(document, binary, spec, node_id, geometry_data, garment, depth):
    _, _, _, x, y, outward, _, _ = spec
    mesh = document["meshes"][document["nodes"][node_id]["mesh"]]
    primitive, = mesh["primitives"]
    raw, points, transforms, _ = geometry_data
    offsets = [(0.0, 0.0, 0.0)] * len(raw)
    pins = set(garment["pinned"])
    selectors = {ref["vertex"] for i, ref in enumerate(garment["particles"]) if i not in pins and ref["node"] == node_id}
    selectors |= {ref["vertex"] for ref in garment["transfer"] if ref["node"] == node_id and ref["particle"] not in pins}
    for i in selectors:
        point = points[i]
        scale = math.exp(-((point.x - x) ** 2 + (point.y - y) ** 2) / 0.022**2)
        offsets[i] = tuple(transforms[i].inverted() @ Vector((0.0, 0.0, -outward * depth * scale)))
    mesh.setdefault("extras", {})["targetNames"] = [MORPH]
    mesh["weights"] = [0.0]
    primitive["targets"] = [{"POSITION": append_accessor(document, binary, offsets, 5126, "VEC3", bounds=True)}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layered", action="store_true")
    parser.add_argument("--depth-mm", type=float, default=8.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    document, prefix = glb_read(args.source)
    assert document["nodes"][1]["name"] == "body_lod0_mesh" and "ARCJ" in document["nodes"][1189]["name"]
    binary = bytearray(prefix)
    world = world_transforms(document)
    clothes = {index: geometry(document, binary, index, world) for index in (1188, 1189)}
    body = geometry(document, binary, 1, world)
    anchors = {node["name"]: i for i, node in enumerate(document["nodes"]) if i in document["skins"][1]["joints"]}
    regions, receipts = zip(*(region_for(spec, body, anchors[spec[1]], world[anchors[spec[1]]], clothes) for spec in REGIONS))
    loaded = regions[2]["close_up"]["garment"]
    load_node, load_geometry = 1189, clothes[1189]
    if args.layered:
        load_node = duplicate_outer(document, binary, load_node, world, load_geometry)
        load_geometry = geometry(document, binary, load_node, world_transforms(document))
        for i in (2, 3):
            add_shell(regions[i]["close_up"]["garment"], load_node, load_geometry, REGIONS[i])
    add_load_morph(document, binary, REGIONS[2], load_node, load_geometry, loaded, args.depth_mm / 1000.0)
    args.output.mkdir(parents=True, exist_ok=False)
    write_glb(document, binary, args.output / "Source.glb")
    (args.output / "Profile.json").write_text(json.dumps({"version": 4 if args.layered else 3, "regions": regions}, indent=2) + "\n")
    write_take(args.output / "Loading take.json")
    print(json.dumps({"source_prefix_bytes": len(prefix), "selected_regions": receipts, "outer_node": load_node if args.layered else None}, indent=2))


if __name__ == "__main__":
    main()
