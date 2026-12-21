"""Fit the owned MHR wrap to the exact squat sweep and verify a held-out reach."""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_garment_compression import write_glb
from cook_persona_mhr_motion_studies import REACH, SQUAT, Rig
from cook_persona_mhr_reciprocal_garment import skin_palette
from cook_persona_mhr_studio_shorts import append_accessor, array, glb_read
from cook_persona_mhr_training_wrap import NAME, RINGS, SECTORS, geometry
from verify_persona_mhr_motion_studies import choose_clip, set_frame
from verify_persona_mhr_reciprocal_fit import animation_tracks, pose_at, whole_garment_results
from verify_persona_mhr_studio_shorts import evaluated


POSES = 121
MARGIN_M = 0.004
MAX_RADIUS_CHANGE_M = 0.022
RAY_M = 0.42
WIDTH = SECTORS + 1
WAIST_BLEND = (0.900, 1.001)


def spine_fraction(y):
    low, high = WAIST_BLEND
    fraction = min(1.0, max(0.0, (y - low) / (high - low)))
    return fraction**2 * (3.0 - 2.0 * fraction)


def row_frames(palette, joints):
    pelvis, spine = (palette[index] for index in joints)
    frames = []
    for y, *_ in RINGS:
        fraction = spine_fraction(y)
        frames.append(pelvis * (1.0 - fraction) + spine * fraction)
    return frames


def make_rays(points):
    rays = []
    for index, point in enumerate(points):
        y, _, _, depth_center = RINGS[index // WIDTH]
        center = Vector((0.0, y, depth_center))
        radial = point - center
        rays.append((center, radial.normalized(), radial.length))
    return rays


def squat_envelope(source, document, binary, rig, skin, joints, neutral, rays):
    tracks = animation_tracks(document, binary, SQUAT)
    duration = max(track[2][-1] for track in tracks)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    body = scene.objects["MHR full-body LOD 1"]
    armature, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    first, last = choose_clip(armature, SQUAT)
    faces = [polygon.vertices[:] for polygon in body.data.polygons]
    neutral_inverse = [frame.inverted() for frame in neutral]
    to_blender = Matrix.Rotation(math.pi / 2.0, 4, "X")
    required = [0.0] * len(rays)
    for sample in range(POSES):
        fraction = sample / (POSES - 1)
        set_frame(scene, first + (last - first) * fraction)
        body_tree = BVHTree.FromPolygons(evaluated(body), faces)
        world = pose_at(rig, tracks, duration * fraction)
        palette = skin_palette(document, binary, skin, world)
        posed = row_frames(palette, joints)
        transforms = [to_blender @ frame @ rest for frame, rest in zip(posed, neutral_inverse)]
        for index, (center, direction, radius) in enumerate(rays):
            transform = transforms[index // WIDTH]
            ray = transform.to_3x3() @ direction
            scale = ray.length
            unit = ray / scale
            start = transform @ center + unit * RAY_M
            hit, _, _, distance = body_tree.ray_cast(start, -unit, RAY_M)
            if hit is not None:
                required[index] = max(required[index], (RAY_M - distance + MARGIN_M) / scale - radius)
    return required


def smooth_envelope(required):
    values = required[:]
    for row in range(len(RINGS)):
        for sector in range(WIDTH):
            left = row * WIDTH + sector
            right = row * WIDTH + ((SECTORS - sector) % SECTORS)
            values[left] = values[right] = max(values[left], values[right])
    for _ in range(4):
        following = values[:]
        for row in range(len(RINGS)):
            for sector in range(SECTORS):
                angle_neighbors = (row * WIDTH + ((sector - 1) % SECTORS),
                                   row * WIDTH + ((sector + 1) % SECTORS))
                ring_neighbors = (max(0, row - 1) * WIDTH + sector,
                                  min(len(RINGS) - 1, row + 1) * WIDTH + sector)
                index = row * WIDTH + sector
                following[index] = max(values[index], sum(values[n] for n in angle_neighbors + ring_neighbors) / 4.0)
            following[row * WIDTH + SECTORS] = following[row * WIDTH]
        values = following
    if max(values) > MAX_RADIUS_CHANGE_M:
        raise ValueError("The body envelope exceeds this wrap's 22 mm fit allowance.")
    return values


def fitted_streams(points, rays, extra, source_positions, neutral):
    corrected = [point + ray[1] * delta for point, ray, delta in zip(points, rays, extra)]
    inverse = [frame.inverted() for frame in neutral]
    normal_frames = [frame.to_3x3().transposed() for frame in neutral]
    positions = [tuple(inverse[i // WIDTH] @ point) if extra[i] > 0.0 else source_positions[i]
                 for i, point in enumerate(corrected)]

    def position(row, sector):
        return corrected[row * WIDTH + (sector % SECTORS)]

    normals = []
    for row, normal_frame in enumerate(normal_frames):
        for sector in range(WIDTH):
            tangent = position(row, sector + 1) - position(row, sector - 1)
            axial = position(min(row + 1, len(RINGS) - 1), sector) - position(max(row - 1, 0), sector)
            normals.append(tuple((normal_frame @ tangent.cross(axial).normalized()).normalized()))
    return positions, normals


def cook(source, output, verify):
    document, original = glb_read(source)
    rig = Rig(document)
    node = document["nodes"][rig.named[NAME]]
    mesh = document["meshes"][node["mesh"]]
    primitives = mesh["primitives"]
    if mesh["extras"].get("persona_pattern") != "original circular training wrap v1" or any(
        primitive.get("targets") for primitive in primitives
    ):
        raise ValueError("Use the original wrap bake before attaching a contact or compression profile.")
    skin = document["skins"][node["skin"]]
    pelvis, spine = (skin["joints"].index(rig.named[name]) for name in ("root", "c_spine0"))
    palette = skin_palette(document, original, skin, rig.rest_world)
    neutral = row_frames(palette, (pelvis, spine))
    original_positions = array(document, original, primitives[0]["attributes"]["POSITION"])
    points, _, _, _ = geometry()
    if len(original_positions) != len(points) or max(
        (palette[pelvis] @ Vector(position) - reference).length
        for position, reference in zip(original_positions, points)
    ) > 1e-5:
        raise ValueError("This source does not have the authored wrap ring order and neutral fit.")

    rays = make_rays(points)
    extra = smooth_envelope(squat_envelope(source, document, original, rig, skin, (pelvis, spine), neutral, rays))
    positions, normals = fitted_streams(points, rays, extra, original_positions, neutral)
    binary = bytearray(original)
    weights = [(1.0 - weight, weight, 0.0, 0.0) for y, *_ in RINGS
               for weight in [spine_fraction(y)] for _ in range(WIDTH)]
    fitted = {
        "JOINTS_0": append_accessor(document, binary, [(pelvis, spine, 0, 0)] * len(points), 5121, "VEC4"),
        "WEIGHTS_0": append_accessor(document, binary, weights, 5126, "VEC4"),
        "POSITION": append_accessor(document, binary, positions, 5126, "VEC3", bounds=True),
        "NORMAL": append_accessor(document, binary, normals, 5126, "VEC3"),
    }
    for primitive in primitives:
        primitive["attributes"].update(fitted)
    mesh["extras"]["persona_squat_fit"] = {"clip": SQUAT, "poses": POSES, "clearance_m": MARGIN_M}
    write_glb(document, binary, output)
    _, payload = glb_read(output)
    if not payload.startswith(original):
        raise ValueError("Squat fit did not preserve the source BIN prefix.")

    report = {"fitting_clip": SQUAT, "held_out_clip": REACH, "fitting_poses": POSES,
              "max_radius_change_m": max(extra), "corrected_vertices": sum(delta > 1e-5 for delta in extra),
              "waistband_driver": "c_spine0", "pelvis_to_spine_blend_y_m": WAIST_BLEND}
    if verify:
        results = whole_garment_results(output, NAME, (SQUAT, REACH))
        report["whole_garment"] = results
        if any(result["minimum_signed_body_gap_m"] <= 0.0 for result in results):
            print(json.dumps(report, indent=2))
            raise ValueError("The squat fit intersects the body on a sampled vertex.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cook(args.source, args.output, args.verify)
