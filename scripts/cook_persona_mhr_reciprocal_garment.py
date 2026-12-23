"""Author a reciprocal contact patch on the original clothed Persona MHR starter.

Run with Blender's Python host. This reads the GLB and writes a profile, leaving
attachment and source fingerprinting to persona-sculpt.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_motion_studies import Rig
from cook_persona_mhr_studio_shorts import WIDTHS, array, glb_read


REGION_CENTER = (0.095, 0.945)
BODY_RADIUS_M = 0.037
GARMENT_RADIUS_M = 0.080


def skin_palette(document, binary, skin, world):
    WIDTHS.setdefault("MAT4", 16)
    inverse_binds = array(document, binary, skin["inverseBindMatrices"])
    return [
        world[node] @ Matrix([matrix[row::4] for row in range(4)])
        for node, matrix in zip(skin["joints"], inverse_binds)
    ]


def source_geometry(document, binary, node, world):
    source = document["nodes"][node]
    primitives = document["meshes"][source["mesh"]]["primitives"]
    first = primitives[0]["attributes"]
    keys = ("POSITION", "JOINTS_0", "WEIGHTS_0")
    if any(any(primitive["attributes"][key] != first[key] for key in keys) for primitive in primitives):
        raise ValueError("This fixture needs one shared position and skin stream across its materials.")
    if any(source.get("weights", [])) or any(document["meshes"][source["mesh"]].get("weights", [])):
        raise ValueError("Cook the neutral MHR source with no default morph weights.")
    positions, joints, weights = (array(document, binary, first[key]) for key in keys)
    palette = skin_palette(document, binary, document["skins"][source["skin"]], world)
    posed = []
    for position, indices, influences in zip(positions, joints, weights):
        point = Vector(position)
        total = sum(influences)
        if total <= 0:
            raise ValueError("Unexpected unskinned MHR vertex.")
        posed.append(sum(((palette[index] @ point) * (weight / total)
                           for index, weight in zip(indices, influences) if weight), Vector((0, 0, 0))))
    faces = []
    for primitive_id, primitive in enumerate(primitives):
        corners = [row[0] for row in array(document, binary, primitive["indices"])]
        faces.extend((primitive_id, tuple(corners[i:i + 3])) for i in range(0, len(corners), 3))
    return posed, faces


def disk_faces(positions, faces, radius):
    center_x, center_y = REGION_CENTER
    selected = []
    for part, triangle in faces:
        a, b, c = (positions[index] for index in triangle)
        center = (a + b + c) / 3.0
        if (center.z < -0.060
                and math.hypot(center.x - center_x, center.y - center_y) < radius
                and (b - a).cross(c - a).normalized().z < -0.10):
            selected.append((part, triangle))
    if not selected:
        raise ValueError("The fitted MHR rear patch could not be located.")
    return selected


def disk_topology(positions, faces):
    def vertex_key(index):
        return tuple(round(value, 6) for value in positions[index])

    aliases = defaultdict(list)
    for part, triangle in faces:
        for index in triangle:
            entry = (part, index)
            values = aliases[vertex_key(index)]
            if entry not in values:
                values.append(entry)
    keys = sorted(aliases)
    key_index = {key: index for index, key in enumerate(keys)}
    triangles = [tuple(key_index[vertex_key(index)] for index in face) for _, face in faces]
    edges = Counter(tuple(sorted((a, b))) for face in triangles
                    for a, b in zip(face, (*face[1:], face[0])))
    if any(count > 2 for count in edges.values()):
        raise ValueError("Selected MHR disk has a non-manifold edge.")
    boundary = sorted({vertex for edge, count in edges.items() if count == 1 for vertex in edge})
    if len(boundary) == len(keys):
        raise ValueError("Selected MHR disk has no mobile interior vertices.")
    source_entries = [sorted(aliases[key]) for key in keys]
    points = [positions[entries[0][1]].copy() for entries in source_entries]
    return points, triangles, boundary, source_entries


def barycentric_xy(point, triangle):
    a, b, c = triangle
    ab = b - a
    ac = c - a
    delta = point - a
    divisor = ab.x * ac.y - ab.y * ac.x
    if abs(divisor) < 1e-10:
        return None
    u = (delta.x * ac.y - delta.y * ac.x) / divisor
    v = (ab.x * delta.y - ab.y * delta.x) / divisor
    weights = (1.0 - u - v, u, v)
    return weights if min(weights) >= -1e-6 else None


def fitted_gap_m(point, cloth_points, cloth_triangles):
    gaps = []
    for indices in cloth_triangles:
        triangle = [cloth_points[index] for index in indices]
        weights = barycentric_xy(point, triangle)
        if weights is None:
            continue
        garment = sum((vertex * weight for vertex, weight in zip(triangle, weights)), Vector((0, 0, 0)))
        a, b, c = triangle
        normal = (b - a).cross(c - a).normalized()
        gap = (garment - point).dot(normal)
        if abs(gap) < 0.040:
            gaps.append(gap)
    if not gaps:
        raise ValueError("An interior glute probe has no matching cloth triangle.")
    return min(gaps)


def garment_data(document, binary, node, world):
    positions, faces = source_geometry(document, binary, node, world)
    points, triangles, boundary, refs = disk_topology(positions, disk_faces(positions, faces, GARMENT_RADIUS_M))
    all_materials = defaultdict(set)
    for primitive, face in faces:
        for vertex in face:
            all_materials[vertex].add(primitive)
    particles = []
    transfer = []
    for index, entries in enumerate(refs):
        primitive, vertex = entries[0]
        particles.append({"node": node, "primitive": primitive, "vertex": vertex})
        copies = {(part, v) for _, v in entries for part in all_materials[v]}
        for other_primitive, alias_vertex in sorted(copies - {entries[0]}):
            transfer.append({"particle": index, "node": node, "primitive": other_primitive, "vertex": alias_vertex})
    return points, triangles, boundary, particles, transfer


def cook(source, output, sample_pinned_skin=False, garment_name="Original studio training shorts",
         follow_rate=None, stretch_compliance=None):
    document, binary = glb_read(source)
    rig = Rig(document)
    body_node = rig.named["MHR full-body LOD 1"]
    garment_node = rig.named[garment_name]
    anchor = rig.named["root"]
    frame = rig.rest_world[anchor]
    inverse_rotation = frame.to_quaternion().inverted()
    body_positions, body_faces = source_geometry(document, binary, body_node, rig.rest_world)
    points, triangles, boundary, source_entries = disk_topology(
        body_positions, disk_faces(body_positions, body_faces, BODY_RADIUS_M)
    )
    cloth_points, cloth_triangles, cloth_pins, cloth_particles, transfer = garment_data(
        document, binary, garment_node, rig.rest_world
    )

    core = sum(points, Vector((0, 0, 0))) / len(points) + Vector((0, 0, 0.038))
    all_points = points + [core]
    core_id = len(points)
    tetrahedra = []
    first_binding = {}
    for triangle in triangles:
        a, b, c = triangle
        volume6 = (points[b] - points[a]).cross(points[c] - points[a]).dot(core - points[a])
        if abs(volume6) < 6e-10:
            raise ValueError("Selected body disk contains a degenerate tissue tetrahedron.")
        tetrahedron = [a, b, c, core_id] if volume6 > 0 else [a, c, b, core_id]
        for corner, particle in enumerate(tetrahedron[:3]):
            weights = [float(i == corner) for i in range(4)]
            first_binding.setdefault(particle, {"tetrahedron": len(tetrahedra), "weights": weights})
        tetrahedra.append(tetrahedron)

    mobile = sorted(set(range(len(points))) - set(boundary))
    sample_vertices = range(len(points)) if sample_pinned_skin else mobile
    probes_and_points = [(tetrahedra[first_binding[index]["tetrahedron"]], first_binding[index]["weights"], points[index])
                         for index in sample_vertices]
    for tetrahedron in tetrahedra:
        if not any(index in mobile for index in tetrahedron[:3]):
            continue
        sample = sum((points[index] for index in tetrahedron[:3]), Vector((0, 0, 0))) / 3.0
        probes_and_points.append((tetrahedron, [1.0 / 3.0] * 3 + [0.0], sample))
    probes = [{"particles": indices, "weights": weights} for indices, weights, _ in probes_and_points]
    gaps = [fitted_gap_m(point, cloth_points, cloth_triangles) for _, _, point in probes_and_points]
    minimum_gap = min(gaps)
    if minimum_gap <= 0.001:
        raise ValueError("The source MHR garment needs a clear starting fit.")
    clearance = min(0.008, minimum_gap - 0.00035)
    capture_distance = max(0.025, max(gaps) + 0.005)
    garment_config = {"clearance_m": clearance, "capture_distance_m": capture_distance,
                      "surface_density_kg_m2": 0.65}
    if follow_rate is not None:
        garment_config["follow_rate_per_second"] = follow_rate
    if stretch_compliance is not None:
        garment_config["stretch_compliance_m_per_n"] = stretch_compliance

    weights = []
    bindings = []
    for index, entries in enumerate(source_entries):
        for primitive, vertex in entries:
            if primitive != 0:
                raise ValueError("Expected one MHR body surface primitive.")
            weights.append({"vertex": vertex, "weight": 1.0})
            bindings.append({"vertex": vertex, "cage": first_binding[index]})

    center = sum((points[index] for index in mobile), Vector((0, 0, 0))) / len(mobile)
    local = lambda point: list(inverse_rotation @ (point - frame.translation))
    region = {
        "id": "glute_left",
        "anchor_node": anchor,
        "anchor_offset_m": local(center),
        "frequency_hz": [5.0, 4.2, 4.6],
        "damping_ratio": [0.48, 0.41, 0.46],
        "max_offset_m": 0.020,
        "targets": [{"node": body_node, "primitive": 0, "weights": weights}],
        "close_up": {
            "rest_points_m": [local(point) for point in all_points],
            "tetrahedra": tetrahedra,
            "pinned_points": boundary + [core_id],
            "surfaces": [{"node": body_node, "primitive": 0, "bindings": bindings}],
            "garment": {
                "particles": cloth_particles,
                "triangles": cloth_triangles,
                "pinned": cloth_pins,
                "probes": probes,
                "transfer": transfer,
                "config": garment_config,
            },
        },
    }
    with output.open("x") as stream:
        json.dump({"version": 3, "regions": [region]}, stream, indent=2)
        stream.write("\n")
    print(json.dumps({
        "cage_points": len(all_points), "tetrahedra": len(tetrahedra), "mobile_body_points": len(mobile),
        "cloth_particles": len(cloth_particles), "cloth_triangles": len(cloth_triangles),
        "cloth_pins": len(cloth_pins), "cloth_aliases": len(transfer), "probes": len(probes),
        "minimum_rest_probe_gap_m": minimum_gap, "maximum_rest_probe_gap_m": max(gaps),
        "contact_clearance_m": clearance, "capture_distance_m": capture_distance,
        "garment_configuration": garment_config,
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample-pinned-skin", action="store_true")
    parser.add_argument("--garment-node", default="Original studio training shorts")
    parser.add_argument("--follow-rate", type=float)
    parser.add_argument("--stretch-compliance", type=float)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.follow_rate is not None and not 0 <= args.follow_rate <= 80:
        parser.error("--follow-rate must be between 0 and 80 per second")
    if args.stretch_compliance is not None and not 0 <= args.stretch_compliance <= 1:
        parser.error("--stretch-compliance must be between 0 and 1 m/N")
    cook(args.source, args.output, args.sample_pinned_skin, args.garment_node,
         args.follow_rate, args.stretch_compliance)
