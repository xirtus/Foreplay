#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Compare head, body, top and shorts draws from two native Player captures.

Run with Blender's Python for mathutils and NumPy. The little-endian capture
stores a vertex and index count per draw, six floats per vertex (world position
and normal), then uint32 triangle indices. The four draws are in that order.
"""

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


PARITY_RAYS = tuple(
    Vector(direction).normalized()
    for direction in ((-0.066, 0.081, 1), (1, 0.013, 0.085), (-0.81, -0.095, -0.57))
)
MAX_NECK_GAP_M = 0.000018


def read_draws(path):
    data = path.read_bytes()
    offset = 0
    draws = []
    for _ in range(4):
        vertex_count, index_count = struct.unpack_from("<II", data, offset)
        offset += 8
        vertices = np.frombuffer(data, "<f4", vertex_count * 6, offset).reshape(-1, 6)
        offset += vertex_count * 24
        triangles = np.frombuffer(data, "<u4", index_count, offset).reshape(-1, 3)
        offset += index_count * 4
        if not len(triangles) or triangles.max() >= vertex_count or not np.isfinite(vertices).all():
            raise ValueError(f"Invalid mesh in {path}")
        draws.append((vertices, triangles))
    if offset != len(data):
        raise ValueError(f"Unexpected trailing bytes in {path}")
    return draws


def boundary_indices(triangles):
    edges = np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    unique, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if count.max() > 2:
        raise ValueError("Cannot classify interior on a nonmanifold skin surface")
    return np.unique(unique[count == 1])


def welded_skin(draw):
    vertices, triangles = draw
    points = vertices[:, :3].astype(np.float64)
    # UV and material splits carry the same geometric positions.
    _, first, indices = np.unique(points.round(5), axis=0, return_index=True, return_inverse=True)
    welded_triangles = indices[triangles]
    if np.any(np.diff(np.sort(welded_triangles, axis=1), axis=1) == 0):
        raise ValueError("Degenerate triangle after welding skin splits")
    return points[first], welded_triangles


def triangle_tree(points, triangles):
    return BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)


def joined_skin(head, body):
    head_points, head_triangles = welded_skin(head)
    body_points, body_triangles = welded_skin(body)
    head_neck = boundary_indices(head_triangles)
    body_neck = boundary_indices(body_triangles)
    if not len(body_neck) or len(body_neck) != len(head_neck):
        raise ValueError("Head and body must provide matching open neck boundaries")
    squared_gaps = np.sum(
        (body_points[body_neck, None, :] - head_points[head_neck, :]) ** 2, axis=2
    )
    nearest = squared_gaps.argmin(axis=1)
    max_gap = float(np.sqrt(squared_gaps[np.arange(len(body_neck)), nearest].max()))
    if max_gap > MAX_NECK_GAP_M or len(np.unique(nearest)) != len(body_neck):
        raise ValueError(f"Unmatched or separated neck vertices, largest match {max_gap*1000:.6f} mm")
    translate = np.arange(len(body_points)) + len(head_points)
    translate[body_neck] = head_neck[nearest]
    triangles = np.concatenate((head_triangles, translate[body_triangles]))
    if len(boundary_indices(triangles)):
        raise ValueError("Joined collision surface must be closed")
    classifier = triangle_tree(np.concatenate((head_points, body_points)), triangles)
    return classifier, {"joined_neck_vertices": len(body_neck), "largest_pair_gap_mm": max_gap * 1000}


def inside_by_ray(classifier, point, direction):
    crossings = 0
    while True:
        hit, _, _, _ = classifier.ray_cast(point, direction, 2.0)
        if hit is None:
            return crossings % 2
        crossings += 1
        if crossings > 40:
            raise ValueError("Unexpected number of ray crossings on the closed skin surface")
        # Move beyond duplicate hits at the current triangle.
        point = hit + direction * 0.000007


def clearance(classifier, surface, points, triangles):
    a, b, c = (points[triangles[:, i]] for i in range(3))
    probes = np.concatenate((points, (a + b + c) / 3, (a + b) / 2, (b + c) / 2, (c + a) / 2))
    inside_count = deep_inside_count = disagreements = 0
    worst = float("inf")
    for coords in probes:
        point = Vector(coords)
        votes = sum(inside_by_ray(classifier, point, direction) for direction in PARITY_RAYS)
        _, _, _, distance = surface.find_nearest(point)
        signed_mm = distance * (-1000 if votes >= 2 else 1000)
        worst = min(signed_mm, worst)
        inside_count += signed_mm < -0.5
        deep_inside_count += signed_mm < -3.0
        disagreements += votes in (1, 2)
    return {
        "signed_samples": len(probes),
        "worst_clearance_mm": worst,
        "sample_count_inside_by_0_5_mm": inside_count,
        "sample_count_inside_by_3_mm": deep_inside_count,
        "direction_disagreements": disagreements,
    }


def surface_crosses(points, triangles):
    face_points = points[triangles].astype(np.float64)
    return np.cross(face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0])


def compare_frame(before, after, measure_signed):
    for unchanged in (0, 1, 3):
        if not all(np.array_equal(a, b) for a, b in zip(before[unchanged], after[unchanged], strict=True)):
            raise ValueError("Head, body or shorts draw changed")
    if not np.array_equal(before[2][1], after[2][1]):
        raise ValueError("Top topology changed")
    triangles = before[2][1]
    original_crosses = surface_crosses(before[2][0][:, :3], triangles)
    fitted_crosses = surface_crosses(after[2][0][:, :3], triangles)
    original_areas = np.linalg.norm(original_crosses, axis=1)
    fitted_areas = np.linalg.norm(fitted_crosses, axis=1)
    if not np.all(original_areas > 0) or not np.all(fitted_areas > 0):
        raise ValueError("Original or fitted top has a collapsed triangle")
    dots = np.einsum("ij,ij->i", original_crosses, fitted_crosses) / (original_areas * fitted_areas)
    area_ratios = fitted_areas / original_areas
    entry = {"top_shape": {"triangles": len(triangles), "flipped": int((dots <= 0).sum()),
                           "minimum_normal_dot": float(dots.min()),
                           "minimum_area_ratio": float(area_ratios.min()),
                           "maximum_area_ratio": float(area_ratios.max())}}
    head_points = before[0][0][:, :3]
    body_points = before[1][0][:, :3]
    head_tree = triangle_tree(head_points, before[0][1])
    body_tree = triangle_tree(body_points, before[1][1])
    if measure_signed:
        classifier, entry["classifier"] = joined_skin(*before[:2])
        # Distances and intersections always use the original unstitched
        # triangles. The welded mesh only supplies the interior test.
        source_points = np.concatenate((head_points, body_points))
        source_triangles = np.concatenate((before[0][1], before[1][1] + len(head_points)))
        surface = triangle_tree(source_points, source_triangles)
    for name, draws in (("baseline", before), ("candidate", after)):
        points = draws[2][0][:, :3]
        garment_tree = triangle_tree(points, triangles)
        head_hits = head_tree.overlap(garment_tree)
        body_hits = body_tree.overlap(garment_tree)
        entry[name] = {"head_overlap_pairs": len(head_hits), "body_overlap_pairs": len(body_hits)}
        if measure_signed:
            entry[name].update(clearance(classifier, surface, points, triangles))
    return entry


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("before", type=Path)
    args.add_argument("after", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("--frame", action="append", type=int, metavar="MS")
    args.add_argument("--overlaps-only", action="store_true")
    args.add_argument("--require-clear", action="store_true")
    options = args.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if options.frame:
        names = [f"Player-{frame:04}.meshdata" for frame in sorted(set(options.frame))]
    else:
        names = sorted(path.name for path in options.before.glob("Player-*.meshdata"))
        if names != sorted(path.name for path in options.after.glob("Player-*.meshdata")):
            raise ValueError("The before and after captures must contain the same frames")
    if not names:
        raise ValueError("No Player frames selected")
    receipt = {}
    rejected = []
    for name in names:
        frame = int(name.split("-")[1].split(".")[0])
        entry = compare_frame(read_draws(options.before / name), read_draws(options.after / name),
                              not options.overlaps_only)
        receipt[str(frame)] = entry
        candidate = entry["candidate"]
        if candidate["head_overlap_pairs"] or candidate["body_overlap_pairs"] or entry["top_shape"]["flipped"]:
            rejected.append(frame)
        elif candidate.get("worst_clearance_mm", 0.0) < -0.5:
            rejected.append(frame)
        print(frame, json.dumps(entry), flush=True)
    with options.output.open("x") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")
    if options.require_clear and rejected:
        raise ValueError(f"Top contact, winding or clearance failed at frames {rejected} ms")


if __name__ == "__main__":
    main()
