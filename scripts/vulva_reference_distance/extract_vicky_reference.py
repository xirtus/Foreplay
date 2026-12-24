#!/usr/bin/env python3
"""Read-only extraction of the Vicky reference vulva surface (measurement only).

Run with Blender (needs its bundled numpy):

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
      --disable-autoexec --python extract_vicky_reference.py -- \
      --blend /Users/.../persona/metahuman/vicki.blend \
      --out target/vulva-reference/vicky-reference.npz \
      --stats-out docs/people/figures/vulva/vr15-reference-regions.json

The .blend is opened read-only; nothing is saved back. Both outputs are
DERIVED data: the .npz cache (vertices/triangles in the calibrated plate
frame) stays in the git-ignored `target/` directory and MUST NOT be
committed; the committed JSON holds only per-region counts and extents.

The normalisation is exactly the one the review-14 reference renderer used
(`genny-anatomy-proof/vulva-review-14/render_reference_vulva_views.py`):
world-space evaluated rest mesh, x/y centred on the body bounding box, z
shifted so the feet are at 0.  The frame conversion to the Rust rest frame
is applied by `measure.py` using the constants recorded in
docs/people/vulva-registration-pass-1.md:

    s      = our_h / H_reference                       (0.93835 at h=1.6634)
    x_our  = x_mm  * s / 1000
    y_our  = up_mm * s / 1000
    z_our  = 0.0230 + fwd_mm * s / 1000   (fwd = -Blender y, body-bbox centred)

The vertex-group selection gives the reference region labels:
Clitoris -> clitoris (hood/glans), Labia_Minora_Left/Right, Labia_Majora_Left/
Right, all Anus_* groups -> anus, Genitals -> genitals (cream skin patch, split
geometrically by measure.py into introitus/perineum/surround).
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np

GROUPS = [
    "Clitoris",
    "Labia_Minora_Left",
    "Labia_Minora_Right",
    "Labia_Majora_Left",
    "Labia_Majora_Right",
    "Anus", "Anus_Left", "Anus_Right", "Anus_Top", "Anus_Bottom",
    "Anus_Outer_Left", "Anus_Outer_Right",
    "Genitals",
]

LABEL_OF_GROUP = {
    "Clitoris": "clitoris",
    "Labia_Minora_Left": "minora_left",
    "Labia_Minora_Right": "minora_right",
    "Labia_Majora_Left": "majora_left",
    "Labia_Majora_Right": "majora_right",
    "Anus": "anus", "Anus_Left": "anus", "Anus_Right": "anus",
    "Anus_Top": "anus", "Anus_Bottom": "anus",
    "Anus_Outer_Left": "anus", "Anus_Outer_Right": "anus",
    "Genitals": "genitals",
}


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", default="/Users/xmacbookm5/Projects/persona/metahuman/vicki.blend")
    p.add_argument("--object", default="Base female")
    p.add_argument("--out", required=True)
    p.add_argument("--stats-out", required=True)
    return p.parse_args(argv)


def main():
    args = parse_args()
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    ob = bpy.data.objects[args.object]
    # Same rest/no-extra-modifier rule as the review-14 reference renderer:
    # every modifier off (so the base 17 801-vertex cage), armatures in REST.
    for m in ob.modifiers:
        m.show_viewport = False
        m.show_render = False
    for a in bpy.data.objects:
        if a.type == "ARMATURE":
            a.data.pose_position = "REST"
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    eo = ob.evaluated_get(dg)
    me = eo.to_mesh()
    mw = ob.matrix_world.copy()
    co = np.array([tuple(mw @ v.co) for v in me.vertices], dtype=np.float64)
    faces = [tuple(p.vertices) for p in me.polygons]
    eo.to_mesh_clear()
    if len(co) != len(ob.data.vertices):
        raise SystemExit(f"evaluated verts {len(co)} != base {len(ob.data.vertices)}")

    # Plate normalisation exactly as render_reference_vulva_views.py does it.
    lo, hi = co.min(axis=0), co.max(axis=0)
    co[:, 0] -= 0.5 * (lo[0] + hi[0])
    co[:, 1] -= 0.5 * (lo[1] + hi[1])
    co[:, 2] -= lo[2]
    H_ref = float(co[:, 2].max())
    depth_half_mm = 0.5 * (hi[1] - lo[1]) * 1000.0

    gidx = {g.name: g.index for g in ob.vertex_groups}
    missing = [g for g in GROUPS if g not in gidx]
    if missing:
        raise SystemExit(f"missing vertex groups: {missing}")
    gcol = {name: GROUPS.index(name) for name in GROUPS}
    w = np.zeros((len(co), len(GROUPS)), dtype=np.float64)
    for v in ob.data.vertices:
        for ge in v.groups:
            for name, c in gcol.items():
                if ge.group == gidx[name]:
                    w[v.index, c] = ge.weight
    wtot = w.sum(axis=1)
    sel = wtot > 0.01
    # Label = largest weight among the region groups.
    arg = w.argmax(axis=1)
    labels = np.array([GROUPS[i] for i in arg], dtype=object)
    # Only meaningful on selected verts.
    used = sorted(set(labels[sel].tolist()))
    lut = np.array(used, dtype=object)

    tri_list = []
    for f in faces:
        if not all(sel[i] for i in f):
            continue
        # The base cage is mostly triangles; fan-triangulate any quad/ngon.
        for k in range(1, len(f) - 1):
            tri_list.append((f[0], f[k], f[k + 1]))
    tris = np.array(tri_list, dtype=np.int32).reshape(-1, 3)
    # Keep all; measurement code ignores zero-area triangles.
    vids = np.unique(tris)
    remap = -np.ones(len(co), dtype=np.int32)
    remap[vids] = np.arange(len(vids), dtype=np.int32)
    tris = remap[tris]
    verts_plate = co[vids]
    # Plate frame -> documented caliper coordinates in millimetres:
    #   x right, y_up height above feet, z_fwd = -Blender y (body-depth centre 0)
    x_mm = verts_plate[:, 0] * 1000.0
    up_mm = verts_plate[:, 2] * 1000.0
    fwd_mm = -verts_plate[:, 1] * 1000.0
    label_ids = np.array([used.index(l) for l in labels[vids].tolist()], dtype=np.int16)
    # Membership bitmask (weight > 0.01 in group i -> bit i). Lets the measure
    # script apply a documented priority (core anus > clitoris > minora > ...).
    member_mask = np.zeros(len(co), dtype=np.int32)
    for i in range(len(GROUPS)):
        member_mask |= (w[:, i] > 0.01).astype(np.int32) << i
    member_mask = member_mask[vids]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        x_mm=x_mm.astype(np.float32), up_mm=up_mm.astype(np.float32),
        fwd_mm=fwd_mm.astype(np.float32), tris=tris, label_ids=label_ids,
        label_names=np.array(used, dtype="U32"), H_ref=np.float64(H_ref),
        member_mask=member_mask,
        depth_half_mm=np.float64(depth_half_mm),
    )

    stats = {
        "subject": "Vicky (Base female, rest, base cage)",
        "plate_normalisation": "world rest mesh; x/y centred on body bbox; feet z=0; fwd=-Blender y",
        "H_ref_m": H_ref,
        "depth_bbox_half_mm": depth_half_mm,
        "selected_vertices": int(len(vids)),
        "triangles": int(len(tris)),
        "groups": {},
        "note": "DERIVED stats only. Full reference surface stays in git-ignored target/.",
    }
    for li, name in enumerate(used):
        m = label_ids == li
        idx = vids[m]
        stats["groups"][name] = {
            "verts": int(m.sum()),
            "tris_fully_inside": int(np.all(label_ids[tris] == li, axis=1).sum()) if len(tris) else 0,
            "x_mm": [float(x_mm[m].min()), float(x_mm[m].max())],
            "up_mm": [float(up_mm[m].min()), float(up_mm[m].max())],
            "fwd_mm": [float(fwd_mm[m].min()), float(fwd_mm[m].max())],
            "mean_up_mm": float(up_mm[m].mean()),
            "mean_fwd_mm": float(fwd_mm[m].mean()),
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.stats_out)), exist_ok=True)
    with open(args.stats_out, "w") as f:
        json.dump(stats, f, indent=1)
    print("VICKY_REFERENCE", json.dumps({k: stats[k] for k in (
        "H_ref_m", "depth_bbox_half_mm", "selected_vertices", "triangles")}))
    print("WROTE", args.out)
    print("WROTE", args.stats_out)


if __name__ == "__main__":
    main()
