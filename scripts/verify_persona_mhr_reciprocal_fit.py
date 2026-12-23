"""Measure the authored contact patch against the actual skinned MHR meshes.

This receipt covers the source animation without physics. The Foreplay capture
must measure the posed render meshes again after reciprocal contact runs.
"""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys

from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_motion_studies import Rig, quaternion
from cook_persona_mhr_reciprocal_garment import fitted_gap_m, skin_palette
from cook_persona_mhr_studio_shorts import array, glb_read


def source_vertices(document, binary, references):
    streams = {}
    selected = []
    for ref in references:
        node = document["nodes"][ref["node"]]
        primitive = document["meshes"][node["mesh"]]["primitives"][ref["primitive"]]
        entries = tuple(primitive["attributes"][key] for key in ("POSITION", "JOINTS_0", "WEIGHTS_0"))
        if entries not in streams:
            streams[entries] = [array(document, binary, index) for index in entries]
        point, joints, weights = (stream[ref["vertex"]] for stream in streams[entries])
        total = sum(weights)
        selected.append((node["skin"], Vector(point), [(joint, weight / total)
                         for joint, weight in zip(joints, weights) if weight]))
    return selected


def posed_points(sources, palettes):
    return [sum(((palettes[skin][joint] @ point) * weight for joint, weight in weights),
                Vector((0, 0, 0))) for skin, point, weights in sources]


def animation_tracks(document, binary, name):
    animation = next(clip for clip in document["animations"] if clip["name"] == name)
    tracks = []
    for channel in animation["channels"]:
        sampler = animation["samplers"][channel["sampler"]]
        if sampler.get("interpolation", "LINEAR") != "LINEAR":
            raise ValueError("Expected the cooked MHR linear motion study.")
        times = [row[0] for row in array(document, binary, sampler["input"])]
        values = array(document, binary, sampler["output"])
        tracks.append((channel["target"]["node"], channel["target"]["path"], times, values))
    return tracks


def pose_at(rig, tracks, time):
    rig.reset()
    for node, channel, times, values in tracks:
        after = min(max(1, bisect_right(times, time)), len(times) - 1)
        before = after - 1
        fraction = max(0.0, min(1.0, (time - times[before]) / (times[after] - times[before])))
        if channel == "translation":
            rig.positions[node] = Vector(values[before]).lerp(Vector(values[after]), fraction)
        elif channel == "rotation":
            rig.rotations[node] = quaternion(values[before]).slerp(quaternion(values[after]), fraction)
        else:
            raise ValueError(f"Unsupported fixture channel {channel!r}.")
    return [rig.world(index) for index in range(len(rig.nodes))]


def result_for_clip(document, binary, rig, region, name):
    cage = region["close_up"]
    garment = cage["garment"]
    body_refs = [dict(node=target["node"], primitive=target["primitive"], vertex=entry["vertex"])
                 for target in region["targets"] for entry in target["weights"]]
    garment_refs = garment["particles"]
    alias_refs = garment["transfer"]
    body_vertices = source_vertices(document, binary, body_refs)
    garment_vertices = source_vertices(document, binary, garment_refs)
    alias_vertices = source_vertices(document, binary, alias_refs)
    tracks = animation_tracks(document, binary, name)
    frame_count = round(max(track[2][-1] for track in tracks) * 48) + 1
    surface_gaps = []
    probe_gaps = []
    maximum_alias_error_m = 0.0
    for frame in range(frame_count):
        world = pose_at(rig, tracks, frame / 48.0)
        palettes = [skin_palette(document, binary, skin, world) for skin in document["skins"]]
        body = posed_points(body_vertices, palettes)
        cloth = posed_points(garment_vertices, palettes)
        alias = posed_points(alias_vertices, palettes)
        for other, ref in zip(alias, alias_refs):
            maximum_alias_error_m = max(maximum_alias_error_m, (other - cloth[ref["particle"]]).length)
        for vertex in body:
            surface_gaps.append(fitted_gap_m(vertex, cloth, garment["triangles"]))
        frame_matrix = world[region["anchor_node"]]
        rotation = frame_matrix.to_quaternion()
        points = [frame_matrix.translation + rotation @ Vector(point) for point in cage["rest_points_m"]]
        for probe in garment["probes"]:
            position = sum((points[index] * weight for index, weight in zip(probe["particles"], probe["weights"])),
                           Vector((0, 0, 0)))
            probe_gaps.append(fitted_gap_m(position, cloth, garment["triangles"]))
    surface_gaps.sort()
    probe_gaps.sort()
    margin = garment["config"]["clearance_m"]
    return {
        "clip": name,
        "poses": frame_count,
        "visible_body_samples": len(surface_gaps),
        "minimum_visible_clearance_m": surface_gaps[0],
        "p01_visible_clearance_m": surface_gaps[len(surface_gaps) // 100],
        "p99_visible_penetration_m": max(0.0, -surface_gaps[len(surface_gaps) // 100]),
        "visible_penetrating_samples": sum(gap < 0.0 for gap in surface_gaps),
        "rigid_cage_samples": len(probe_gaps),
        "minimum_undeformed_cage_clearance_m": probe_gaps[0],
        "undeformed_cage_samples_inside_authored_margin": sum(gap < margin for gap in probe_gaps),
        "maximum_skin_material_alias_error_m": maximum_alias_error_m,
    }


def whole_garment_results(source, garment_name, clips):
    import bpy

    from verify_persona_mhr_motion_studies import choose_clip, set_frame
    from verify_persona_mhr_studio_shorts import fit

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    body = scene.objects["MHR full-body LOD 1"]
    garment = scene.objects[garment_name]
    armature, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    if not any(modifier.type == "ARMATURE" and modifier.object == armature for modifier in garment.modifiers):
        raise ValueError("The authored garment is missing its MHR skin driver.")
    results = []
    for clip in clips:
        first, last = choose_clip(armature, clip)
        metrics = []
        for sample in range(121):
            set_frame(scene, first + (last - first) * sample / 120.0)
            _, measurement = fit(body, garment)
            metrics.append(measurement)
        results.append({
            "clip": clip,
            "poses": len(metrics),
            "source_garment_vertices": len(garment.data.vertices),
            "minimum_signed_body_gap_m": min(value["clearance_min_metres"] for value in metrics),
            "samples_over_half_mm_inside": sum(value["vertices_below_body_surface"] for value in metrics),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--clip", action="append", help="Measure a named source clip. May be repeated.")
    parser.add_argument("--whole-garment", action="store_true", help="Also test every garment vertex against Blender's posed body BVH.")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    document, binary = glb_read(args.source)
    rig = Rig(document)
    region = json.loads(args.profile.read_text())["regions"][0]
    clips = args.clip or ("Planted squat", "Right reach")
    results = [result_for_clip(document, binary, rig, region, clip) for clip in clips]
    whole = []
    if args.whole_garment:
        garment_node = region["close_up"]["garment"]["particles"][0]["node"]
        whole = whole_garment_results(args.source, document["nodes"][garment_node]["name"], clips)
    print(json.dumps({"contact_patch": results, "whole_garment": whole} if whole else results, indent=2))
    if any(report["visible_penetrating_samples"] or report["maximum_skin_material_alias_error_m"] > 1e-6
           for report in results):
        raise ValueError("The measured skinned MHR patch has rest fit or material alias errors.")
    if any(report["samples_over_half_mm_inside"] for report in whole):
        raise ValueError("The held-out clip has garment vertices below the body surface.")


if __name__ == "__main__":
    main()
