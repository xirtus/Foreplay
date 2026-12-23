#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Measure clothed *reference characters* as unclothed body meshes (numbers only).

This script is the reference-form metrology for Genny.  It reads the user's
local reference assets, selects their body meshes, evaluates the stored body
shape keys (the character's body morphs), disables every modifier including the
armature (so the mesh is measured in rest pose), and writes only derived
numbers.  No vertex, triangle, texture, rig, or other asset data is written.

Example (headless Blender 5.2.0 LTS, scripts disabled):

  Blender --background --factory-startup --disable-autoexec \
      --python scripts/people/measure_reference_forms.py -- \
      --root "$HOME/Projects/persona/metahuman" \
      --out docs/people/reference-form-measurements.json

  # one character, for iteration
  Blender ... --python scripts/people/measure_reference_forms.py -- \
      --only vicki --out /tmp/vicki.json --debug

  # validate an existing JSON without Blender analysis
  Blender ... --python scripts/people/measure_reference_forms.py -- \
      --validate docs/people/reference-form-measurements.json

Only the Python standard library, numpy (bundled with Blender) and bpy are
used.  Assets are opened read-only and are never saved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time

try:
    import bpy
    import numpy as np
    from mathutils import Vector  # noqa: F401  (imported for side effect only)
except ImportError as exc:  # pragma: no cover - only runs inside Blender
    raise SystemExit(
        "This script must run inside Blender's Python (bpy + numpy are required): "
        + str(exc)
    )


SCHEMA = "genny.reference-form-measurements/1.0"
SCRIPT_VERSION = "1.0"
N_BANDS = 128
GRID_DX = 0.0015  # fraction of stature, lateral
GRID_DU = 0.0020  # fraction of stature, vertical
GRID_X_LIMIT = 0.24
MOUND_THRESHOLD = 0.0020  # prominence in stature fractions (~3.4 mm at 1.7 m)
ARM_WEIGHT_LIMIT = 0.5


REFERENCES = [
    {
        "id": "vicki",
        "sex": "female",
        "kind": "blend",
        "path": "vicki.blend",
        "body_objects": ["Base female"],
        "height_objects": [],
        "source_note": (
            "Local user-supplied character file. Rig object name: Female Rig; "
            "base body object: Base female. Character body morphs are stored in "
            "shape keys (e.g. 'vicki new shape', 'Base_Body_Shape'). Visible "
            "clothing/hair objects (tanktop, shortsjeans, brabikini, shoes, "
            "scalp, etc.) were not measured."
        ),
    },
    {
        "id": "mandy",
        "sex": "female",
        "kind": "blend",
        "path": "mandy V1.2.blend",
        "body_objects": ["Base female"],
        "height_objects": [],
        "source_note": (
            "Local user-supplied character file. Rig object name: Female Rig; "
            "base body object: Base female. Body morphs include 'Mandy Head', "
            "'Bodyshape_Edit', 'Proportion - Voluptuous (BAB)'. Visible "
            "clothing/hair objects (military fatigues, brabikini, tanktop, "
            "shorts, shoes, hair, etc.) were not measured."
        ),
    },
    {
        "id": "nicole",
        "sex": "female",
        "kind": "blend",
        "path": "Nicole1.0.blend",
        "body_objects": ["MT_Smart_Body"],
        "height_objects": [],
        "source_note": (
            "Local user-supplied character file. Rig object name: Genesis 9. "
            "Measured the visible, material-split body MT_Smart_Body (45,594 "
            "vertices), not the hidden unsplit Genesis 9 Mesh proxy. Body shape "
            "keys include body_bs_BreastsNatural, DK_Bodacious, body_bs_GluteSize, "
            "body_bs_HipVDefine and others. Clothes, hair curves and helper "
            "objects were not measured."
        ),
    },
    {
        "id": "tina",
        "sex": "female",
        "kind": "gltf",
        "path": "MC Tina - Persona Authored Import/MC Tina - Authored Body and Face.glb",
        "body_objects": ["body_lod0_mesh"],
        "height_objects": ["Head"],
        "source_note": (
            "Local user-supplied MetaHuman GLB export; armature object name: "
            "MetaHuman Body Rig. body_lod0_mesh has no shape keys; Head is a "
            "separate mesh (used only for stature and the full outline, not for "
            "torso landmarks). Other Tina GLB studies were inspected by their "
            "mesh counts and bounds and are duplicate exports of the same body; "
            "they are not independent samples."
        ),
    },
    {
        "id": "james",
        "sex": "male",
        "kind": "blend",
        "path": "James_Sunderland.blend",
        "body_objects": ["James Mesh"],
        "height_objects": [],
        "source_note": (
            "Local user-supplied character file. Rig object name: James Rig. "
            "Measured James Mesh only (33,774 vertices, body/head mesh with "
            "facial shape keys, no nonzero body shape key). Jacket Mesh, Pants "
            "Mesh, Shoes Mesh, hair meshes, eyes/teeth and other overlays were "
            "not measured."
        ),
    },
    {
        "id": "jason",
        "sex": "male",
        "kind": "blend",
        "path": "Jason_concept/Jason-concept.blend",
        "body_objects": ["Jason Duval"],
        "height_objects": [],
        "source_note": (
            "Local user-supplied character file. Rig object name: Jason rig. "
            "Measured the body object Jason Duval only (18,484 vertices). Hair, "
            "long beard, torso hair, pubic hair, hat, shoes and other overlays "
            "were not measured; body masks were disabled with the other "
            "modifiers."
        ),
    },
]


SUMMARY_SPEC = {
    "height_mm": ("mm", "Stature: crown (max up of body + measured head mesh) minus lowest body vertex."),
    "shoulder_height_mm": ("mm", "Height above ground of the widest non-arm torso slice in the shoulder search band (0.76-0.86 H)."),
    "shoulder_width_mm": ("mm", "Maximum full left-right breadth of the non-arm torso silhouette in the shoulder search band."),
    "chest_circumference_mm": ("mm", "Convex-hull perimeter of the horizontal non-arm body slice at the most anterior torso row in 0.68-0.80 H (tape-tight girth proxy)."),
    "chest_level_height_mm": ("mm", "Height of the row used for chest_circumference_mm."),
    "bust_circumference_mm": ("mm", "Convex-hull perimeter at the mean breast apex height; null when no breast mound is detected."),
    "underbust_circumference_mm": ("mm", "Convex-hull perimeter at the mean inframammary-fold proxy height; null when no breast mound is detected."),
    "underbust_height_mm": ("mm", "Height of the mean inframammary-fold proxy; null when no breast mound is detected."),
    "waist_height_mm": ("mm", "Height of the minimum convex-hull perimeter of the non-arm torso slice in 0.55-0.68 H."),
    "waist_circumference_mm": ("mm", "Minimum horizontal convex-hull perimeter in the waist search band."),
    "waist_width_mm": ("mm", "Full left-right breadth of the waist slice."),
    "waist_depth_mm": ("mm", "Full anterior-posterior depth of the waist slice."),
    "hip_height_mm": ("mm", "Height of the maximum horizontal convex-hull perimeter above the crotch in the hip search band (crotch+0.01 H to 0.60 H)."),
    "hip_circumference_mm": ("mm", "Maximum horizontal convex-hull perimeter in the hip search band."),
    "hip_width_mm": ("mm", "Full left-right breadth of the hip slice at hip_height_mm."),
    "hip_depth_mm": ("mm", "Full anterior-posterior depth of the hip slice at hip_height_mm."),
    "crotch_height_mm": ("mm", "Highest midline gap between the legs where horizontal slices become continuous; a geometric crotch landmark."),
    "upper_thigh_circumference_mm": ("mm", "Maximum mean per-side convex-hull perimeter of a single leg slice in [crotch-0.085 H, crotch-0.015 H]."),
    "upper_thigh_height_mm": ("mm", "Height at which upper_thigh_circumference_mm is largest."),
    "knee_height_mm": ("mm", "Height of the minimum mean per-side single-leg convex-hull perimeter in 0.22-0.34 H (knee-band proxy)."),
    "calf_circumference_mm": ("mm", "Maximum mean per-side convex-hull perimeter of a single leg slice in 0.12-0.30 H."),
    "calf_height_mm": ("mm", "Height at which calf_circumference_mm is largest."),
    "ankle_circumference_mm": ("mm", "Minimum mean per-side single-leg convex-hull perimeter in 0.03-0.12 H."),
    "ankle_height_mm": ("mm", "Height at which ankle_circumference_mm is smallest."),
    "breast_apex_height_mm": ("mm", "Mean height of the left and right breast-mound apexes (maximum vertical bulge prominence; not a nipple label)."),
    "breast_base_width_mm": ("mm", "Mean per-side maximum lateral width of the thresholded breast mound (P > 0.002 H)."),
    "breast_base_height_mm": ("mm", "Mean per-side vertical extent of the thresholded breast mound at the apex column."),
    "breast_projection_mm": ("mm", "Mean per-side apex vertical bulge prominence: apex anterior surface minus the higher of its two adjacent vertical valley surfaces (key col) at the apex column. Geometric bulge amplitude, NOT anterior distance from a fitted chest wall."),
    "breast_volume_proxy_cm3": ("cm3", "Sum of both sides' integral of vertical bulge prominence above 0.002 H over the chest map (bulge volume proxy, not water displacement or anatomical volume)."),
    "breast_area_proxy_cm2": ("cm2", "Sum of both sides' projected area where prominence exceeds 0.002 H."),
    "inter_apex_spacing_mm": ("mm", "Horizontal distance between the left and right breast apexes."),
    "cleavage_gap_min_mm": ("mm", "Minimum horizontal gap between the left and right thresholded breast-mound inner edges over their overlapping height range; 0 if they overlap."),
    "cleavage_depth_at_apex_mm": ("mm", "Anterior recession of the midline surface at the mean apex height relative to the mean of the two apex surface depths (positive = sternum lies behind the apex tangent plane)."),
    "breast_upper_slope_deg": ("deg", "Mean per-side angle from vertical of the sagittal secant from the upper mound boundary to the apex at the apex column."),
    "breast_lower_slope_deg": ("deg", "Mean per-side angle from downward vertical of the sagittal secant from the apex to the lower mound boundary at the apex column."),
    "inframammary_fold_height_mm": ("mm", "Mean per-side height of the lower thresholded breast-mound boundary at the apex column (geometric fold proxy, not a skin-crease label)."),
    "inframammary_fold_below_apex_mm": ("mm", "Mean per-side vertical distance from the apex down to that lower mound boundary."),
    "breast_projection_asymmetry_mm": ("mm", "Left minus right apex prominence."),
    "breast_apex_height_asymmetry_mm": ("mm", "Left minus right apex height."),
    "breast_volume_asymmetry_pct": ("pct", "100 * (left - right) volume proxy / mean of the two sides."),
    "breast_base_width_asymmetry_mm": ("mm", "Left minus right breast base width."),
    "breast_area_asymmetry_pct": ("pct", "100 * (left - right) projected area / mean of the two sides."),
    "buttock_width_mm": ("mm", "Maximum full left-right breadth of the non-arm body silhouette over the height rows of the detected gluteal mounds."),
    "buttock_apex_height_mm": ("mm", "Mean height of the left and right gluteal-mound apexes."),
    "buttock_vertical_extent_mm": ("mm", "Mean per-side vertical extent of the thresholded gluteal mound at the apex column."),
    "buttock_projection_mm": ("mm", "Mean per-side gluteal apex vertical bulge prominence: apex posterior surface minus the higher of its two adjacent vertical valley surfaces (key col) on the back profile."),
    "buttock_projection_lumbar_mm": ("mm", "Mean per-side posterior apex distance behind the mean posterior midline surface of the lumbar reference band (waist + 0.015 H to +0.055 H)."),
    "gluteal_fold_height_mm": ("mm", "Mean per-side height of the lower thresholded gluteal-mound boundary at the apex column (geometric gluteal-fold proxy)."),
    "gluteal_fold_below_apex_mm": ("mm", "Mean per-side vertical distance from the gluteal apex down to that lower mound boundary."),
    "gluteal_cleft_depth_mm": ("mm", "At the mean apex height: mean posterior depth of the two cheek apexes minus the posterior midline depth (positive = cleft floor is recessed anteriorly)."),
    "buttock_volume_proxy_cm3": ("cm3", "Sum of both sides' integral of vertical posterior bulge prominence above 0.002 H over the buttock map."),
    "buttock_area_proxy_cm2": ("cm2", "Sum of both sides' posterior projected area where prominence exceeds 0.002 H."),
    "buttock_projection_asymmetry_mm": ("mm", "Left minus right gluteal apex vertical bulge prominence."),
    "buttock_apex_height_asymmetry_mm": ("mm", "Left minus right gluteal apex height."),
    "buttock_volume_asymmetry_pct": ("pct", "100 * (left - right) buttock volume proxy / mean of the two sides."),
    "gluteal_cleft_top_height_mm": ("mm", "Highest height at which the posterior midline is at least 2 mm recessed behind the local cheek apex depths (cleft-top proxy; null if absent)."),
    "waist_to_hip_circumference_ratio": ("ratio", "waist_circumference_mm / hip_circumference_mm."),
    "waist_to_hip_width_ratio": ("ratio", "waist_width_mm / hip_width_mm."),
    "shoulder_to_hip_width_ratio": ("ratio", "shoulder_width_mm / hip_width_mm."),
    "crotch_height_fraction": ("ratio", "crotch_height_mm / height_mm (leg-length proxy)."),
    "shoulder_height_fraction": ("ratio", "shoulder_height_mm / height_mm."),
    "waist_height_fraction": ("ratio", "waist_height_mm / height_mm."),
    "hip_height_fraction": ("ratio", "hip_height_mm / height_mm."),
    "breast_apex_height_fraction": ("ratio", "breast_apex_height_mm / height_mm; null when no breast mound."),
    "buttock_apex_height_fraction": ("ratio", "buttock_apex_height_mm / height_mm."),
}


def now() -> float:
    return time.time()


def num(x, digits=1):
    """finite float or None, rounded."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, digits)


def arr(values, digits=4):
    out = []
    for x in values:
        if x is None or not math.isfinite(float(x)):
            out.append(None)
        else:
            out.append(round(float(x), digits))
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Blender extraction
# ---------------------------------------------------------------------------


def is_arm_group(name: str) -> bool:
    raw = name.lower()
    n = re.sub(r"[^a-z0-9]", "", raw)
    if "mask" in n:
        return False
    # shoulder girdle stays with the torso
    if "clavicle" in n or "clav" in n or n.startswith("collar") or "shoulder" in n:
        return False
    # face groups that happen to contain words like "middle"/"lip corner"
    if any(t in n for t in ("lip", "nasolabial", "brow", "cheek", "eyelid", "mouth")):
        return False
    # The DAZ Genesis rig calls the upper-arm bone ShldrBend / ShldrTwist
    # (the shoulder girdle is Collar).  Blender's glTF/DNA rigs use
    # upper_arm/forearm/hand etc.  Remove separators before substring tests.
    if any(t in n for t in ("upperarm", "lowerarm", "forearm", "hand", "wrist",
                            "shldr", "thumb", "palm", "carpal", "metacarpal",
                            "thenar", "webbed", "finger")):
        return True
    if re.match(r"^(findex|fmiddle|fring|fpinky)\d", n):
        return True
    if re.match(r"^(index|mid|middle|ring|pinky)\d", n):
        return True
    return False


def is_genital_group(name: str) -> bool:
    """Groups for sexualized groin geometry that Genny does not model.

    These references are SmutBase-derived; some have weighted genital geometry
    that would otherwise dominate hip depth and girth at the crotch band.  The
    measurement treats those triangles like underwear: excluded from slices,
    silhouettes and maps, and the exclusion is recorded.
    """
    n = re.sub(r"[^a-z0-9]", "", name.lower())
    if "mask" in n:
        return False
    if any(t in n for t in ("nasolabial", "lip", "brow", "cheek", "eyelid", "mouth")):
        return False
    return any(t in n for t in (
        "shaft", "testicl", "testis", "scrot", "penis", "glans", "foreskin",
        "prepuce", "rectum", "anus", "clitor", "labia", "minora", "majora",
        "vagina", "vulva", "genital", "pubic", "rigidity", "iron",
    ))


def is_left_group(name: str) -> bool:
    n = name.lower()
    return bool(re.search(r"(?:^|[._])(l|left)(?:[._]|$)", n) or n.endswith("_l") or ".l" in n
                or "_left" in n)


def is_right_group(name: str) -> bool:
    n = name.lower()
    return bool(re.search(r"(?:^|[._])(r|right)(?:[._]|$)", n) or n.endswith("_r") or ".r" in n
                or "_right" in n)


def pose_state():
    """Count non-rest pose bones and armature objects in the current file."""
    arms = []
    for ob in bpy.data.objects:
        if ob.type != "ARMATURE":
            continue
        nonrest = 0
        for b in ob.pose.bones:
            m = b.matrix_basis
            if (abs(m[0][0] - 1) > 1e-5 or abs(m[1][1] - 1) > 1e-5 or abs(m[2][2] - 1) > 1e-5
                    or abs(m[0][1]) > 1e-5 or abs(m[0][2]) > 1e-5 or abs(m[0][3]) > 1e-5
                    or abs(m[1][0]) > 1e-5 or abs(m[1][2]) > 1e-5 or abs(m[1][3]) > 1e-5
                    or abs(m[2][0]) > 1e-5 or abs(m[2][1]) > 1e-5 or abs(m[2][3]) > 1e-5):
                nonrest += 1
        arms.append({"name": ob.name, "bones": len(ob.pose.bones),
                     "nonrest_pose_bones": nonrest,
                     "pose_position": ob.data.pose_position})
    return arms


def shape_key_state(ob):
    """Nonzero shape-key values (excluding Basis), name/value pairs."""
    me = ob.data
    if not me.shape_keys:
        return [], 0
    kb = me.shape_keys.key_blocks
    nonzero = []
    for k in kb[1:]:
        if abs(k.value) > 1e-6:
            nonzero.append({"name": k.name, "value": round(float(k.value), 6)})
    nonzero.sort(key=lambda r: (-abs(r["value"]), r["name"]))
    return nonzero, len(kb) - 1


def evaluated_shapekey_coords(ob):
    """World-space coordinates with all modifiers disabled, shape keys applied."""
    saved = [(m, m.show_viewport) for m in ob.modifiers]
    for m, _ in saved:
        m.show_viewport = False
    try:
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        eo = ob.evaluated_get(deps)
        me = eo.to_mesh()
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        mw = np.array(ob.matrix_world, dtype=np.float64)
        world = co @ mw[:3, :3].T + mw[:3, 3]
        eo.to_mesh_clear()
    finally:
        for m, state in saved:
            m.show_viewport = state
        bpy.context.view_layer.update()
    if n != len(ob.data.vertices):
        raise RuntimeError(
            f"{ob.name}: evaluated vertex count {n} != original {len(ob.data.vertices)}; "
            "a topology-changing modifier was not disabled"
        )
    return world


def mesh_triangles(ob):
    me = ob.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri = np.empty(nt * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tri)
    return tri.reshape(nt, 3).astype(np.int64)


def vertex_arm_weights(ob, coords_world):
    """(weights, details).  Uses deform vertex groups whose names look arm/hand."""
    me = ob.data
    names = [g.name for g in ob.vertex_groups]
    arm_ids = {i for i, n in enumerate(names) if is_arm_group(n)}
    genital_ids = {i for i, n in enumerate(names) if is_genital_group(n)}
    w = np.zeros(len(me.vertices), dtype=np.float64)
    if arm_ids or genital_ids:
        for v in me.vertices:
            s = 0.0
            for g in v.groups:
                if g.group in arm_ids or g.group in genital_ids:
                    s += g.weight
            w[v.index] = min(1.0, s)
    # character-left sign from arm group centroids
    left_ids = [i for i in arm_ids if is_left_group(names[i])]
    right_ids = [i for i in arm_ids if is_right_group(names[i])]
    if arm_ids:
        xs = coords_world[:, 0]
        lx = []
        rx = []
        for v in me.vertices:
            has_l = any(g.group in left_ids and g.weight > 0.5 for g in v.groups)
            has_r = any(g.group in right_ids and g.weight > 0.5 for g in v.groups)
            if has_l:
                lx.append(xs[v.index])
            if has_r:
                rx.append(xs[v.index])
        left_sign = 1.0
        if lx and rx:
            left_sign = 1.0 if float(np.mean(lx)) >= float(np.mean(rx)) else -1.0
    else:
        left_sign = 1.0
    details = {
        "method": ("vertex_groups_arm_and_genital" if arm_ids and genital_ids else
                   "vertex_groups_arm" if arm_ids else "none"),
        "arm_group_count": len(arm_ids),
        "arm_group_examples": sorted(names[i] for i in list(arm_ids)[:14]),
        "genital_group_count": len(genital_ids),
        "genital_group_examples": sorted(names[i] for i in list(genital_ids)[:14]),
        "left_sign_world_x": left_sign,
    }
    return w, details


def load_reference(spec, root, debug=False):
    started = now()
    path = os.path.join(root, spec["path"])
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    if spec["kind"] == "blend":
        bpy.ops.wm.open_mainfile(filepath=path)
    elif spec["kind"] == "gltf":
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=path)
    else:
        raise ValueError(spec["kind"])

    all_objects = {o.name: o for o in bpy.data.objects}
    missing = [n for n in spec["body_objects"] + spec["height_objects"] if n not in all_objects]
    if missing:
        raise RuntimeError(f"{spec['id']}: missing objects {missing}; have {sorted(all_objects)[:40]}")

    arms_state = pose_state()
    body_parts = []
    all_parts = []
    excluded_visible = sorted(
        o.name for o in bpy.data.objects
        if o.type == "MESH" and not o.hide_render
        and o.name not in set(spec["body_objects"] + spec["height_objects"])
    )
    for group, dest in ((spec["body_objects"], body_parts), (spec["height_objects"], all_parts)):
        for name in group:
            ob = all_objects[name]
            coords = evaluated_shapekey_coords(ob)
            tri = mesh_triangles(ob)
            w, wdetails = vertex_arm_weights(ob, coords)
            nz, total_sk = shape_key_state(ob)
            dest.append({
                "name": name,
                "verts": len(coords),
                "tris": len(tri),
                "V": coords,
                "F": tri,
                "w": w,
                "shape_keys_nonzero": nz,
                "shape_key_count_without_basis": total_sk,
                "arm_weights": wdetails,
                "mesh_modifiers_disabled": [m.type for m in ob.modifiers],
            })
    # Body geometry in world coordinates
    Vb = np.vstack([p["V"] for p in body_parts])
    off = 0
    Fb_list = []
    wb_list = []
    for p in body_parts:
        Fb_list.append(p["F"] + off)
        wb_list.append(p["w"])
        off += p["verts"]
    Fb = np.vstack(Fb_list)
    wb = np.concatenate(wb_list)
    # All silhouette geometry (body + separate head used only for stature/outline)
    Vall = np.vstack([p["V"] for p in body_parts + all_parts])
    Fall_list = []
    wall_list = []
    off = 0
    for p in body_parts + all_parts:
        Fall_list.append(p["F"] + off)
        wall_list.append(p["w"] if p in body_parts else np.zeros(p["verts"]))
        off += p["verts"]
    Fall = np.vstack(Fall_list)
    wall = np.concatenate(wall_list)
    shape_keys = []
    for p in body_parts:
        shape_keys.append({"object": p["name"], "nonzero_count": len(p["shape_keys_nonzero"]),
                           "total_without_basis": p["shape_key_count_without_basis"],
                           "nonzero": p["shape_keys_nonzero"][:60]})
    arm_details = body_parts[0]["arm_weights"] if body_parts else {}
    stats_base = {
        "file": spec["path"],
        "file_bytes": os.path.getsize(path),
        "file_sha256": sha256_file(path),
        "body_objects": [p["name"] for p in body_parts],
        "height_objects": [p["name"] for p in all_parts],
        "body_vertices": int(sum(p["verts"] for p in body_parts)),
        "body_triangles": int(len(Fb)),
        "visible_meshes_not_measured_count": len(excluded_visible),
        "visible_meshes_not_measured_examples": excluded_visible[:12],
        "armatures_original": arms_state,
        "arm_weight_extraction": arm_details,
        "shape_keys": shape_keys,
        "evaluation": (
            "Shape-key values kept as stored in the file (the character's body morphs); "
            "all object modifiers (Armature, Subdivision, Mask, Displace, Surface Deform, "
            "geometry nodes, particles) disabled before evaluation, so the mesh is in "
            "its rest pose and at base subdivision. Hair/clothes/helper meshes excluded."
        ),
    }

    # ----- canonicalise axes ------------------------------------------------
    zmin_body = float(Vb[:, 2].min())
    zmax_all = float(Vall[:, 2].max())
    H = zmax_all - zmin_body
    # front sign from the feet: toes point forward
    feet = Vb[(Vb[:, 2] - zmin_body) < 0.045 * H]
    ankles = Vb[((Vb[:, 2] - zmin_body) > 0.055 * H) & ((Vb[:, 2] - zmin_body) < 0.115 * H)]
    if len(feet) and len(ankles):
        front_sign = 1.0 if float(feet[:, 1].mean()) > float(ankles[:, 1].mean()) else -1.0
    else:
        front_sign = 1.0
    left_sign = float(arm_details.get("left_sign_world_x", 1.0))
    # lateral centring from non-arm torso vertices
    torso = Vb[(wb < ARM_WEIGHT_LIMIT) & ((Vb[:, 2] - zmin_body) > 0.43 * H) & ((Vb[:, 2] - zmin_body) < 0.78 * H)]
    if len(torso):
        x_center = 0.5 * (float(torso[:, 0].min()) + float(torso[:, 0].max()))
    else:
        x_center = 0.5 * (float(Vb[:, 0].min()) + float(Vb[:, 0].max()))

    def canon(V):
        X = left_sign * (V[:, 0] - x_center) / H
        Y = front_sign * V[:, 1] / H
        U = (V[:, 2] - zmin_body) / H
        return np.column_stack([X, Y, U])

    Vn = canon(Vb)
    Vall_n = canon(Vall)
    if debug:
        print(f"[load] {spec['id']}: H={H:.4f} front_sign={front_sign:+.0f} "
              f"left_sign={left_sign:+.0f} x_center={x_center:.4f} body={len(Vb)} tris={len(Fb)}")
        print(f"[arm] {spec['id']}: groups={arm_details.get('arm_group_count')} "
              f"verts_weight_gt_0.5={int((wb > ARM_WEIGHT_LIMIT).sum())} "
              f"({(wb > ARM_WEIGHT_LIMIT).mean():.1%}) mean_weight={wb.mean():.3f}")
    stats_base.update({
        "height_normalisation": {
            "height_m": round(H, 5),
            "origin": "ground = lowest body vertex; height = crown (body + height_objects) - ground",
            "anterior_positive": "feet point to +Y_canonical" if front_sign < 0 else "feet point to +Y directly",
            "world_front_sign": front_sign,
            "world_left_sign": left_sign,
        },
    })
    return {
        "V": Vn, "F": Fb, "w": wb,
        "Vall": Vall_n, "Fall": Fall, "wall": wall,
        "H": H, "source": stats_base,
    }


# ---------------------------------------------------------------------------
# Geometry primitives in canonical, height-normalised coordinates
# ---------------------------------------------------------------------------


def slice_points(V, F, tri_w, u, weight_limit=ARM_WEIGHT_LIMIT):
    """Exact triangle-plane intersection points (x, y) at canonical height u."""
    keep = tri_w < weight_limit
    T = F[keep]
    tz = V[T, 2]
    ok = (tz.min(axis=1) <= u) & (tz.max(axis=1) >= u)
    T = T[ok]
    tz = tz[ok]
    if len(T) == 0:
        return np.empty((0, 2), dtype=np.float64)
    pts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        za = tz[:, a]
        zb = tz[:, b]
        cross = ((za <= u) & (zb > u)) | ((zb <= u) & (za > u))
        if not np.any(cross):
            continue
        ta = T[cross, a]
        tb = T[cross, b]
        denom = zb[cross] - za[cross]
        t = (u - za[cross]) / denom
        pts.append(V[ta, :2] + t[:, None] * (V[tb, :2] - V[ta, :2]))
    if not pts:
        return np.empty((0, 2), dtype=np.float64)
    return np.vstack(pts)


def convex_hull(points):
    """Monotone chain, returns hull points (without repeating first)."""
    if len(points) == 0:
        return np.empty((0, 2))
    # use a coarse quantisation only to remove duplicates
    p = sorted(set((round(float(x), 6), round(float(y), 6)) for x, y in points))
    if len(p) <= 2:
        return np.array(p, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)
    upper = []
    for pt in reversed(p):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def hull_perimeter(points):
    h = convex_hull(points)
    if len(h) < 3:
        return None
    d = h - np.roll(h, -1, axis=0)
    return float(np.sqrt((d * d).sum(axis=1)).sum())


def hull_perimeter_mean_sides(points):
    left = points[points[:, 0] > 0.004]
    right = points[points[:, 0] < -0.004]
    vals = []
    for p in (left, right):
        if len(p) >= 3:
            v = hull_perimeter(p)
            if v is not None:
                vals.append(v)
    if not vals:
        return None
    return float(np.mean(vals))


def find_minmax(rows, key, mode):
    """rows = [(u, value)], returns (u, value) or None."""
    rows = [(u, v) for u, v in rows if v is not None and math.isfinite(v)]
    if not rows:
        return None
    return (min(rows, key=lambda r: r[1]) if mode == "min" else max(rows, key=lambda r: r[1]))


def build_surface_map(V, F, tw, u0, u1, anterior):
    """A grid of anterior (max Y) or posterior (-min Y) surface at (x, u)."""
    us = np.arange(u0 + GRID_DU / 2, u1, GRID_DU)
    xs = np.arange(-GRID_X_LIMIT + GRID_DX / 2, GRID_X_LIMIT, GRID_DX)
    nz, nx = len(us), len(xs)
    surf = np.full((nz, nx), np.nan, dtype=np.float64)
    row_left = np.zeros(nz)
    row_right = np.zeros(nz)
    for i, u in enumerate(us):
        pts = slice_points(V, F, tw, float(u))
        if len(pts) == 0:
            continue
        x = pts[:, 0]
        y = pts[:, 1]
        row_left[i] = float(x.max())
        row_right[i] = float(-x.min())
        # A horizontal body slice has an anterior and a posterior surface at the
        # same x.  Binning every point would let a back-surface-only bin be
        # mistaken for the front surface.  Keep only the front (or back) half of
        # the slice's depth range before taking per-bin envelopes.
        depth_mid = 0.5 * (float(y.max()) + float(y.min()))
        if anterior:
            keep_surface = y > depth_mid
        else:
            keep_surface = y < depth_mid
        x = x[keep_surface]
        y = y[keep_surface]
        if len(x) == 0:
            continue
        idx = np.floor((x + GRID_X_LIMIT) / GRID_DX).astype(np.int64)
        ok = (idx >= 0) & (idx < nx)
        idx = idx[ok]
        yy = y[ok]
        if anterior:
            row = np.full(nx, -np.inf)
            np.maximum.at(row, idx, yy)
            row[np.isneginf(row)] = np.nan
        else:
            row = np.full(nx, np.inf)
            np.minimum.at(row, idx, yy)
            row[np.isposinf(row)] = np.nan
            row = -row
        valid = np.flatnonzero(np.isfinite(row))
        if len(valid) >= 2:
            lo, hi = int(valid[0]), int(valid[-1])
            xv = xs[valid]
            yv = row[valid]
            row[lo:hi + 1] = np.interp(xs[lo:hi + 1], xv, yv)
        surf[i] = row
    return xs, us, surf, row_left, row_right


def largest_component(mask):
    """Largest 4-connected true component of a boolean 2-D array."""
    nz, nx = mask.shape
    flat = mask.ravel()
    seen = np.zeros_like(flat, dtype=bool)
    best = []
    for start in np.flatnonzero(flat):
        if seen[start]:
            continue
        stack = [int(start)]
        seen[start] = True
        comp = []
        while stack:
            i = stack.pop()
            comp.append(i)
            r, c = divmod(i, nx)
            if r > 0:
                j = i - nx
                if flat[j] and not seen[j]:
                    seen[j] = True
                    stack.append(j)
            if r < nz - 1:
                j = i + nx
                if flat[j] and not seen[j]:
                    seen[j] = True
                    stack.append(j)
            if c > 0:
                j = i - 1
                if flat[j] and not seen[j]:
                    seen[j] = True
                    stack.append(j)
            if c < nx - 1:
                j = i + 1
                if flat[j] and not seen[j]:
                    seen[j] = True
                    stack.append(j)
        if len(comp) > len(best):
            best = comp
    out = np.zeros(mask.size, dtype=bool)
    if best:
        out[best] = True
    return out.reshape(mask.shape)


def vertical_prominence_map(surf, us, threshold, peak_band, prom_band):
    """Per-column breast/glute bulge map from vertical topographic prominence.

    For each lateral column, find the highest local maximum of the anterior
    (breast) or posterior (buttock) surface in ``peak_band``.  Its key col is
    the higher of the two valley surfaces on either side.  Walk away from the
    apex while the surface is descending and stays above key_col + threshold;
    the touched cells store (surface - key_col).  This rejects the natural
    convexity of a ribcage/back that a horizontal chord baseline mistakes for
    a mound, and it localises each column's mound between its fold/valley and
    its upper valley.
    """
    nz, nx = surf.shape
    out = np.full_like(surf, np.nan)
    for c in range(nx):
        col = surf[:, c]
        ok = np.isfinite(col)
        if ok.sum() < 7:
            continue
        idx = np.flatnonzero(ok & (us >= prom_band[0]) & (us <= prom_band[1]))
        if len(idx) < 5:
            continue
        cuts = np.flatnonzero(np.diff(idx) > 1) + 1
        runs = np.split(idx, cuts)
        best = None
        for run in runs:
            if len(run) < 7:
                continue
            y = col[run]
            u = us[run]
            # Smooth along height to ignore 1-2 mm chest-wall wiggles when
            # locating the peaks and valleys that bound a mound.
            sm = y.copy()
            half = 4
            for k2 in range(half, len(run) - half):
                sm[k2] = float(np.mean(y[k2 - half:k2 + half + 1]))
            minima = [j for j in range(1, len(run) - 1)
                      if sm[j] <= sm[j - 1] and sm[j] <= sm[j + 1]]
            for k in range(1, len(run) - 1):
                if not (peak_band[0] <= u[k] <= peak_band[1]):
                    continue
                if not (sm[k] >= sm[k - 1] and sm[k] >= sm[k + 1]):
                    continue
                lefts = [j for j in minima if j < k]
                rights = [j for j in minima if j > k]
                jl = lefts[-1] if lefts else None
                jr = rights[0] if rights else None
                left_valley = float(sm[jl]) if jl is not None else float(np.min(sm[:k + 1]))
                right_valley = float(sm[jr]) if jr is not None else float(np.min(sm[k:]))
                key_col = max(left_valley, right_valley)
                amp = float(sm[k] - key_col)
                if amp >= threshold and (best is None or amp > best[0]):
                    best = (amp, run, k, key_col, y, jl, jr)
        if best is None:
            continue
        amp, run, k, key_col, y, jl, jr = best
        level = key_col + threshold
        lo = k
        while lo > (jl if jl is not None else 0) and y[lo - 1] >= level:
            lo -= 1
        hi = k
        end = jr if jr is not None else len(run) - 1
        while hi < end and y[hi + 1] >= level:
            hi += 1
        for j in range(lo, hi + 1):
            out[run[j], c] = y[j] - key_col
    return out


def sample_row(xs, row, x):
    """Linear interpolation of a surface row, NaN outside the valid span."""
    valid = np.isfinite(row)
    if not np.any(valid):
        return None
    xv = xs[valid]
    yv = row[valid]
    if x < xv[0] or x > xv[-1]:
        return None
    return float(np.interp(x, xv, yv))


def row_widths(row_left, row_right):
    return np.asarray(row_left) + np.asarray(row_right)


def mound_side_metrics(P, xs, us, surf, side_sign, H, volume_sign=1.0, slopes=True):
    """Analyse one side's thresholded mound from a prominence map.

    side_sign=+1 is character-left (positive X), -1 is right.
    Returns a dict (possibly available=False) and a binary component mask.
    """
    Xg = xs[None, :]
    smask = (P > MOUND_THRESHOLD) & np.isfinite(P) & ((Xg * side_sign) > 0)
    comp = largest_component(smask)
    cell_count = int(comp.sum())
    # ~ 7 cm^2 minimum at 1.7 m stature: avoid noise from a male pectoral contour
    min_cells = max(20, int(0.00025 / (GRID_DX * GRID_DU)))
    if cell_count < min_cells:
        return {"available": False, "reason": "no mound above prominence threshold",
                "component_cells": cell_count}, comp
    idx = np.argwhere(comp)
    prows, pcols = idx[:, 0], idx[:, 1]
    vals = P[comp]
    k = int(np.argmax(vals))
    ar, ac = int(prows[k]), int(pcols[k])
    apex_proj = float(vals[k])
    area_cm2 = cell_count * GRID_DX * GRID_DU * H * H * 1e4
    vol_cm3 = float(vals.sum()) * GRID_DX * GRID_DU * H ** 3 * 1e6
    width_mm = (float(pcols.max()) - float(pcols.min()) + 1.0) * GRID_DX * H * 1000.0
    # contiguous vertical run of the component in the apex column
    col_rows = np.flatnonzero(comp[:, ac])
    splits = np.split(col_rows, np.flatnonzero(np.diff(col_rows) > 1) + 1)
    run = next((s for s in splits if len(s) and ar in s), col_rows)
    low_row, high_row = int(run.min()), int(run.max())
    height_mm = (float(high_row) - float(low_row) + 1.0) * GRID_DU * H * 1000.0
    out = {
        "available": True,
        "apex_lateral_offset_mm": num(abs(float(xs[ac])) * H * 1000.0),
        "apex_height_mm": num(float(us[ar]) * H * 1000.0),
        "apex_prominence_mm": num(apex_proj * H * 1000.0),
        "base_width_mm": num(width_mm),
        "base_height_mm": num(height_mm),
        "volume_proxy_cm3": num(vol_cm3),
        "area_proxy_cm2": num(area_cm2),
        "fold_height_mm": num(float(us[low_row]) * H * 1000.0 * volume_sign),
        "fold_below_apex_mm": num((float(us[ar]) - float(us[low_row])) * H * 1000.0 * volume_sign),
        "top_height_mm": num(float(us[high_row]) * H * 1000.0),
    }
    if slopes:
        y_apex = sample_row(xs, surf[ar], float(xs[ac]))
        y_top = sample_row(xs, surf[high_row], float(xs[ac]))
        y_bot = sample_row(xs, surf[low_row], float(xs[ac]))
        if y_apex is not None and y_top is not None and abs(float(us[ar]) - float(us[high_row])) > 1e-9:
            out["upper_slope_deg"] = num(math.degrees(math.atan2(y_apex - y_top,
                                                                  float(us[high_row] - us[ar]))))
        else:
            out["upper_slope_deg"] = None
        if y_apex is not None and y_bot is not None and abs(float(us[ar]) - float(us[low_row])) > 1e-9:
            out["lower_slope_deg"] = num(math.degrees(math.atan2(y_apex - y_bot,
                                                                  float(us[ar] - us[low_row]))))
        else:
            out["lower_slope_deg"] = None
    out["_apex_row"] = ar
    out["_apex_col"] = ac
    out["_bounds"] = (int(prows.min()), int(prows.max()), int(pcols.min()), int(pcols.max()))
    return out, comp


def bilateral_from_sides(left, right, xs, us, surf, comps, H, is_breast=True):
    """Common bilateral summaries for breast/buttock side dicts."""
    both = left.get("available") and right.get("available")
    out = {"available": bool(both)}
    if not both:
        out["reason"] = "mound not detected on both sides"
        return out
    keys_mean = ["apex_height_mm", "base_width_mm", "base_height_mm", "apex_prominence_mm",
                 "fold_height_mm", "fold_below_apex_mm", "volume_proxy_cm3", "area_proxy_cm2"]
    if is_breast:
        keys_mean += ["upper_slope_deg", "lower_slope_deg"]
    for k in keys_mean:
        lv, rv = left.get(k), right.get(k)
        out[k.replace("apex_prominence_mm", "projection_mm")] = (
            num((lv + rv) / 2.0) if lv is not None and rv is not None else None)
    out["inter_apex_spacing_mm"] = num((left["apex_lateral_offset_mm"] + right["apex_lateral_offset_mm"]))

    def asym(a, b, digits=1):
        if a is None or b is None:
            return None
        return num(a - b, digits)

    out["projection_asymmetry_mm"] = asym(left.get("apex_prominence_mm"), right.get("apex_prominence_mm"))
    out["apex_height_asymmetry_mm"] = asym(left.get("apex_height_mm"), right.get("apex_height_mm"))
    out["base_width_asymmetry_mm"] = asym(left.get("base_width_mm"), right.get("base_width_mm"))
    for base, key in (("volume_proxy_cm3", "volume_asymmetry_pct"),
                      ("area_proxy_cm2", "area_asymmetry_pct")):
        a = left.get(base); b = right.get(base)
        if a is not None and b is not None and abs(a + b) > 1e-9:
            out[key] = num(100.0 * (a - b) / (0.5 * (a + b)))
        else:
            out[key] = None

    # cleavage metrics, only for breast maps
    if is_breast:
        lc, rc = comps
        li, ri = left["_bounds"], right["_bounds"]
        row_lo = max(li[0], ri[0]); row_hi = min(li[1], ri[1])
        best_gap = None
        if row_hi >= row_lo:
            for r in range(row_lo, row_hi + 1):
                lcols = np.flatnonzero(lc[r])
                rcols = np.flatnonzero(rc[r])
                if len(lcols) and len(rcols):
                    gap = (int(lcols.min()) - int(rcols.max())) * GRID_DX * H * 1000.0
                    if best_gap is None or gap < best_gap:
                        best_gap = gap
        else:
            best_gap = None
        out["cleavage_gap_min_mm"] = num(max(0.0, best_gap) if best_gap is not None else None)
        ar_mid = int(round((left["_apex_row"] + right["_apex_row"]) / 2.0))
        ar_mid = min(max(ar_mid, 0), len(us) - 1)
        mid_row = surf[ar_mid]
        ym = sample_row(xs, mid_row, 0.0)
        yl = sample_row(xs, mid_row, float(xs[left["_apex_col"]]))
        yr = sample_row(xs, mid_row, float(xs[right["_apex_col"]]))
        if all(v is not None for v in (ym, yl, yr)):
            out["cleavage_depth_at_apex_mm"] = num((0.5 * (yl + yr) - ym) * H * 1000.0)
        else:
            out["cleavage_depth_at_apex_mm"] = None
    return out


# ---------------------------------------------------------------------------
# Main measurement
# ---------------------------------------------------------------------------


def measure_reference(spec, root, debug=False):
    data = load_reference(spec, root, debug=debug)
    V, F, w = data["V"], data["F"], data["w"]
    Vall, Fall, wall = data["Vall"], data["Fall"], data["wall"]
    H = data["H"]
    # Use the most-excluded vertex of a triangle.  A mean can let a
    # heavily-weighted genital/arm tip vertex slip through on a triangle whose
    # other vertices are torso skin (this happened at the Nicole glans tip).
    tw = w[F].max(axis=1)
    twall = wall[Fall].max(axis=1)
    # cache slices
    cache = {}

    def sl(u, all_geometry=False):
        key = (round(float(u), 6), bool(all_geometry))
        if key not in cache:
            if all_geometry:
                cache[key] = slice_points(Vall, Fall, twall, float(u))
            else:
                cache[key] = slice_points(V, F, tw, float(u))
        return cache[key]

    # ---- key landmarks ------------------------------------------------
    # crotch: highest gap closing between the legs
    gap_rows = []
    for u in np.arange(0.33, 0.57, 0.002):
        pts = sl(u)
        if len(pts) == 0:
            gap_rows.append((float(u), None))
        else:
            gap_rows.append((float(u), float(np.min(np.abs(pts[:, 0])))))
    crotch_u = None
    # scan from bottom up: require a clear gap (>0.004 H) not far below the closing
    for i in range(4, len(gap_rows) - 2):
        u, g = gap_rows[i]
        if g is None:
            continue
        if g < 0.0015 and all((gap_rows[j][1] or 0.0) < 0.004 for j in range(i + 1, i + 3)) \
                and max((gap_rows[j][1] or 0.0) for j in range(max(0, i - 12), i)) > 0.004:
            crotch_u = float(u)
            break
    if crotch_u is None:
        crotch_u = 0.47  # fallback, flagged
        crotch_method = "fallback 0.47 H (leg gap not found)"
    else:
        crotch_method = "highest midline-gap closure in 0.33-0.57 H"

    # shoulder width/height: widest non-arm torso slice in band
    widest = None
    for u in np.arange(0.76, 0.861, 0.002):
        pts = sl(float(u))
        if len(pts) < 3:
            continue
        width = float(pts[:, 0].max() - pts[:, 0].min())
        if widest is None or width > widest[1]:
            widest = (float(u), width, pts)
    if widest is None:
        widest = (0.82, None, np.empty((0, 2)))
    shoulder_u, shoulder_width_u, _ = widest

    # waist: minimum hull perimeter in band
    waist_rows = []
    for u in np.arange(0.55, 0.681, 0.002):
        pts = sl(float(u))
        if len(pts) >= 12:
            waist_rows.append((float(u), hull_perimeter(pts)))
    waist_pick = find_minmax(waist_rows, 0, "min")
    if waist_pick is None:
        waist_u, waist_circ_u = 0.62, None
    else:
        waist_u, waist_circ_u = waist_pick
    waist_pts = sl(waist_u)
    waist_width_u = float(waist_pts[:, 0].max() - waist_pts[:, 0].min()) if len(waist_pts) else None
    waist_depth_u = float(waist_pts[:, 1].max() - waist_pts[:, 1].min()) if len(waist_pts) else None
    # hip: maximum hull perimeter above crotch
    hip_lo = max(0.47, crotch_u + 0.012)
    hip_rows = []
    for u in np.arange(hip_lo, 0.601, 0.002):
        pts = sl(float(u))
        if len(pts) >= 12:
            # require continuity of the torso around the midline
            if len(pts) and np.min(np.abs(pts[:, 0])) < 0.008:
                hip_rows.append((float(u), hull_perimeter(pts)))
    hip_pick = find_minmax(hip_rows, 0, "max")
    if hip_pick is None:
        hip_u, hip_circ_u = 0.52, None
    else:
        hip_u, hip_circ_u = hip_pick
    hip_pts = sl(hip_u)
    hip_width_u = float(hip_pts[:, 0].max() - hip_pts[:, 0].min()) if len(hip_pts) else None
    hip_depth_u = float(hip_pts[:, 1].max() - hip_pts[:, 1].min()) if len(hip_pts) else None

    # single-leg bands
    thigh_rows = []
    for u in np.arange(max(0.30, crotch_u - 0.085), max(0.31, crotch_u - 0.014), 0.003):
        pts = sl(float(u))
        v = hull_perimeter_mean_sides(pts) if len(pts) else None
        if v is not None:
            thigh_rows.append((float(u), v))
    thigh_pick = find_minmax(thigh_rows, 0, "max")
    calf_rows = []
    for u in np.arange(0.12, 0.301, 0.003):
        pts = sl(float(u))
        v = hull_perimeter_mean_sides(pts) if len(pts) else None
        if v is not None:
            calf_rows.append((float(u), v))
    calf_pick = find_minmax(calf_rows, 0, "max")
    knee_rows = []
    for u in np.arange(0.22, 0.341, 0.003):
        pts = sl(float(u))
        v = hull_perimeter_mean_sides(pts) if len(pts) else None
        if v is not None:
            knee_rows.append((float(u), v))
    knee_pick = find_minmax(knee_rows, 0, "min")
    ankle_rows = []
    for u in np.arange(0.03, 0.121, 0.003):
        pts = sl(float(u))
        v = hull_perimeter_mean_sides(pts) if len(pts) else None
        if v is not None:
            ankle_rows.append((float(u), v))
    ankle_pick = find_minmax(ankle_rows, 0, "min")

    # chest circumference: most anterior row in 0.68-0.80 H
    chest_rows = []
    for u in np.arange(0.68, 0.801, 0.002):
        pts = sl(float(u))
        if len(pts):
            chest_rows.append((float(u), float(pts[:, 1].max())))
    chest_pick = find_minmax(chest_rows, 0, "max")
    chest_u = chest_pick[0] if chest_pick else 0.74
    chest_pts = sl(chest_u)
    chest_circ_u = hull_perimeter(chest_pts) if len(chest_pts) >= 12 else None

    # ---- chest map / breast --------------------------------------------
    xs, us, surf, row_left, row_right = build_surface_map(V, F, tw, 0.56, 0.85, anterior=True)
    if debug:
        for xq in (0.0, 0.03, 0.05, 0.06, 0.07, 0.08, 0.09):
            c = int(np.argmin(np.abs(xs - xq)))
            vals = []
            for uq in np.arange(0.60, 0.851, 0.01):
                i = int(np.argmin(np.abs(us - uq)))
                vals.append(round(float(surf[i, c]), 4) if math.isfinite(surf[i, c]) else None)
            print(f"[profile] x={xs[c]:.4f} u.60..85: {vals}")
    P = vertical_prominence_map(surf, us, MOUND_THRESHOLD, (0.655, 0.815), (0.60, 0.845))

    lside, lcomp = mound_side_metrics(P, xs, us, surf, +1, H)
    rside, rcomp = mound_side_metrics(P, xs, us, surf, -1, H)
    if debug:
        for ucheck in (0.66, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82):
            i = int(round((ucheck - (us[0] - GRID_DU / 2)) / GRID_DU))
            if 0 <= i < len(us):
                prov = P[i]
                j = int(np.nanargmax(prov)) if np.any(np.isfinite(prov)) else -1
                print(f"[chest] u={us[i]:.3f} halfL={row_left[i]:.3f} halfR={row_right[i]:.3f} "
                      f"ymid={sample_row(xs, surf[i], 0.0)} ymax={float(np.nanmax(surf[i])):.3f} "
                      f"pmax={float(np.nanmax(prov)) if j >= 0 else None} at x={xs[j] if j >= 0 else None} "
                      f"pts={len(sl(float(us[i])))}")
        for nm, sd in (("L", lside), ("R", rside)):
            if sd.get("available"):
                b = sd["_bounds"]
                print(f"[chest] {nm} comp rows {b[0]}..{b[1]} u {us[b[0]]:.3f}..{us[b[1]]:.3f} "
                      f"cols {b[2]}..{b[3]} x {xs[b[2]]:.3f}..{xs[b[3]]:.3f} "
                      f"apex u={sd['apex_height_mm'] / 1000 / H:.3f} proj={sd['apex_prominence_mm']} "
                      f"top={sd['top_height_mm']} fold={sd['fold_height_mm']}")
    breast = bilateral_from_sides(lside, rside, xs, us, surf, (lcomp, rcomp), H, is_breast=True)
    breast["sides"] = {"left": lside, "right": rside}
    breast["threshold_prominence_mm"] = num(MOUND_THRESHOLD * H * 1000.0)
    breast["map"] = {"u0": 0.56, "u1": 0.85, "dx_frac_H": GRID_DX, "du_frac_H": GRID_DU}

    # bust / underbust circumferences from the breast map
    bust_circ_u = None; underbust_circ_u = None; underbust_u = None
    if lside.get("available") and rside.get("available"):
        apex_mean_u = 0.5 * (float(us[lside["_apex_row"]]) + float(us[rside["_apex_row"]]))
        pts = sl(apex_mean_u)
        bust_circ_u = hull_perimeter(pts) if len(pts) >= 12 else None
        # fold height = apex height - fold_below_apex, recover u from mm
        fold_u_l = (lside["apex_height_mm"] - lside["fold_below_apex_mm"]) / 1000.0 / H
        fold_u_r = (rside["apex_height_mm"] - rside["fold_below_apex_mm"]) / 1000.0 / H
        underbust_u = 0.5 * (fold_u_l + fold_u_r)
        pts = sl(underbust_u)
        underbust_circ_u = hull_perimeter(pts) if len(pts) >= 12 else None

    # ---- buttock map ----------------------------------------------------
    xs2, us2, surf2, rl2, rr2 = build_surface_map(V, F, tw, 0.36, 0.64, anterior=False)
    Q = vertical_prominence_map(surf2, us2, MOUND_THRESHOLD, (0.42, 0.60), (0.40, 0.64))
    lbutt, lbutt_comp = mound_side_metrics(Q, xs2, us2, surf2, +1, H, slopes=False)
    rbutt, rbutt_comp = mound_side_metrics(Q, xs2, us2, surf2, -1, H, slopes=False)
    if debug:
        for nm, sd in (("L", lbutt), ("R", rbutt)):
            if sd.get("available"):
                b = sd["_bounds"]
                print(f"[butt] {nm} comp rows {b[0]}..{b[1]} u {us2[b[0]]:.3f}..{us2[b[1]]:.3f} "
                      f"cols {b[2]}..{b[3]} x {xs2[b[2]]:.3f}..{xs2[b[3]]:.3f} "
                      f"apex u={sd['apex_height_mm'] / 1000 / H:.3f} proj={sd['apex_prominence_mm']} "
                      f"top={sd['top_height_mm']} fold={sd['fold_height_mm']}")
            else:
                print(f"[butt] {nm} not detected: {sd}")
        for ucheck in (0.44, 0.48, 0.50, 0.52, 0.56, 0.60):
            i = int(round((ucheck - (us2[0] - GRID_DU / 2)) / GRID_DU))
            if 0 <= i < len(us2):
                prov = Q[i]
                j = int(np.nanargmax(prov)) if np.any(np.isfinite(prov)) else -1
                print(f"[butt] u={us2[i]:.3f} halfL={rl2[i]:.3f} halfR={rr2[i]:.3f} "
                      f"pmax={float(np.nanmax(prov)) if j >= 0 else None} at x={xs2[j] if j >= 0 else None}")
    butt = bilateral_from_sides(lbutt, rbutt, xs2, us2, surf2, (lbutt_comp, rbutt_comp), H, is_breast=False)
    butt["sides"] = {"left": lbutt, "right": rbutt}
    butt["threshold_prominence_mm"] = num(MOUND_THRESHOLD * H * 1000.0)
    butt["map"] = {"u0": 0.36, "u1": 0.64, "dx_frac_H": GRID_DX, "du_frac_H": GRID_DU}

    # gluteal cleft depth at mean apex height and cleft-top proxy
    cleft_depth = None; cleft_top = None
    if lbutt.get("available") and rbutt.get("available"):
        ar_mid = int(round((lbutt["_apex_row"] + rbutt["_apex_row"]) / 2.0))
        ar_mid = min(max(ar_mid, 0), len(us2) - 1)
        row = surf2[ar_mid]
        mid = sample_row(xs2, row, 0.0)
        yl = sample_row(xs2, row, float(xs2[lbutt["_apex_col"]]))
        yr = sample_row(xs2, row, float(xs2[rbutt["_apex_col"]]))
        if all(v is not None for v in (mid, yl, yr)):
            cleft_depth = num((0.5 * (yl + yr) - mid) * H * 1000.0)
        top = None
        for i in range(len(us2) - 1, -1, -1):
            row = surf2[i]
            mid = sample_row(xs2, row, 0.0)
            if mid is None:
                continue
            vals = []
            for s in (1, -1):
                half = rl2[i] if s > 0 else rr2[i]
                # most posterior point on that side at this row
                cols = np.where((xs2 * s) > 0.01)[0]
                if len(cols):
                    vals.append(float(np.nanmax(row[cols])))
            if vals and 0.5 * sum(vals) - mid > 0.002:
                top = float(us2[i])
                break
        if top is not None:
            cleft_top = num(top * H * 1000.0)
    butt["cleft_depth_mm"] = cleft_depth
    butt["cleft_top_height_mm"] = cleft_top

    # buttock width from full silhouette rows over the detected mound extent
    butt_width_u = None
    if lbutt.get("available") and rbutt.get("available"):
        all_rows = list(range(lbutt["_bounds"][0], lbutt["_bounds"][1] + 1)) + \
                   list(range(rbutt["_bounds"][0], rbutt["_bounds"][1] + 1))
        r0, r1 = min(all_rows), max(all_rows)
        widths = row_widths(rl2[r0:r1 + 1], rr2[r0:r1 + 1])
        butt_width_u = float(np.max(widths)) if len(widths) else None
    # lumbar reference: posterior midline surface, waist + 0.015..0.055 H
    lu0 = min(0.74, waist_u + 0.015)
    lu1 = min(0.78, waist_u + 0.055)
    lumbar_vals = []
    for u in np.arange(lu0, lu1 + 1e-9, 0.003):
        pts = sl(float(u))
        if len(pts):
            sel = pts[np.abs(pts[:, 0]) < 0.012]
            if len(sel):
                lumbar_vals.append(float(-sel[:, 1].min()))
    lumbar_ref = float(np.median(lumbar_vals)) if lumbar_vals else None
    lumbar_proj = {"left": None, "right": None}
    if lumbar_ref is not None:
        for side_name, sd in (("left", lbutt), ("right", rbutt)):
            if sd.get("available"):
                ar, ac = sd["_apex_row"], sd["_apex_col"]
                val = surf2[ar, ac]
                if math.isfinite(val):
                    lumbar_proj[side_name] = num((float(val) - lumbar_ref) * H * 1000.0)
    if lumbar_proj["left"] is not None and lumbar_proj["right"] is not None:
        butt["projection_lumbar_mm"] = num(0.5 * (lumbar_proj["left"] + lumbar_proj["right"]))
    else:
        butt["projection_lumbar_mm"] = None
    butt["lumbar_reference"] = {
        "band_u": [num(lu0, 4), num(lu1, 4)],
        "posterior_midline_coord_u": num(lumbar_ref, 5) if lumbar_ref is not None else None,
        "side_projection_mm": lumbar_proj,
    }

    # ---- summary --------------------------------------------------------
    s = {}
    s["height_mm"] = H * 1000.0
    s["shoulder_height_mm"] = shoulder_u * H * 1000.0
    s["shoulder_width_mm"] = shoulder_width_u * H * 1000.0 if shoulder_width_u is not None else None
    s["chest_circumference_mm"] = chest_circ_u * H * 1000.0 if chest_circ_u else None
    s["chest_level_height_mm"] = chest_u * H * 1000.0
    s["bust_circumference_mm"] = bust_circ_u * H * 1000.0 if bust_circ_u else None
    s["underbust_circumference_mm"] = underbust_circ_u * H * 1000.0 if underbust_circ_u else None
    s["underbust_height_mm"] = underbust_u * H * 1000.0 if underbust_u is not None else None
    s["waist_height_mm"] = waist_u * H * 1000.0
    s["waist_circumference_mm"] = waist_circ_u * H * 1000.0 if waist_circ_u else None
    s["waist_width_mm"] = waist_width_u * H * 1000.0 if waist_width_u is not None else None
    s["waist_depth_mm"] = waist_depth_u * H * 1000.0 if waist_depth_u is not None else None
    s["hip_height_mm"] = hip_u * H * 1000.0
    s["hip_circumference_mm"] = hip_circ_u * H * 1000.0 if hip_circ_u else None
    s["hip_width_mm"] = hip_width_u * H * 1000.0 if hip_width_u is not None else None
    s["hip_depth_mm"] = hip_depth_u * H * 1000.0 if hip_depth_u is not None else None
    s["crotch_height_mm"] = crotch_u * H * 1000.0
    s["upper_thigh_circumference_mm"] = thigh_pick[1] * H * 1000.0 if thigh_pick else None
    s["upper_thigh_height_mm"] = thigh_pick[0] * H * 1000.0 if thigh_pick else None
    s["knee_height_mm"] = knee_pick[0] * H * 1000.0 if knee_pick else None
    s["calf_circumference_mm"] = calf_pick[1] * H * 1000.0 if calf_pick else None
    s["calf_height_mm"] = calf_pick[0] * H * 1000.0 if calf_pick else None
    s["ankle_circumference_mm"] = ankle_pick[1] * H * 1000.0 if ankle_pick else None
    s["ankle_height_mm"] = ankle_pick[0] * H * 1000.0 if ankle_pick else None

    # breast summaries (map keys -> summary names)
    b = breast
    s["breast_apex_height_mm"] = b.get("apex_height_mm")
    s["breast_base_width_mm"] = b.get("base_width_mm")
    s["breast_base_height_mm"] = b.get("base_height_mm")
    s["breast_projection_mm"] = b.get("projection_mm")
    s["breast_volume_proxy_cm3"] = b.get("volume_proxy_cm3")
    s["breast_area_proxy_cm2"] = b.get("area_proxy_cm2")
    s["inter_apex_spacing_mm"] = b.get("inter_apex_spacing_mm")
    s["cleavage_gap_min_mm"] = b.get("cleavage_gap_min_mm")
    s["cleavage_depth_at_apex_mm"] = b.get("cleavage_depth_at_apex_mm")
    s["breast_upper_slope_deg"] = b.get("upper_slope_deg")
    s["breast_lower_slope_deg"] = b.get("lower_slope_deg")
    s["inframammary_fold_height_mm"] = b.get("fold_height_mm")
    s["inframammary_fold_below_apex_mm"] = b.get("fold_below_apex_mm")
    s["breast_projection_asymmetry_mm"] = b.get("projection_asymmetry_mm")
    s["breast_apex_height_asymmetry_mm"] = b.get("apex_height_asymmetry_mm")
    s["breast_volume_asymmetry_pct"] = b.get("volume_asymmetry_pct")
    s["breast_base_width_asymmetry_mm"] = b.get("base_width_asymmetry_mm")
    s["breast_area_asymmetry_pct"] = b.get("area_asymmetry_pct")

    bt = butt
    s["buttock_width_mm"] = butt_width_u * H * 1000.0 if butt_width_u is not None else None
    s["buttock_apex_height_mm"] = bt.get("apex_height_mm")
    s["buttock_vertical_extent_mm"] = bt.get("base_height_mm")
    s["buttock_projection_mm"] = bt.get("projection_mm")
    s["buttock_projection_lumbar_mm"] = bt.get("projection_lumbar_mm")
    s["gluteal_fold_height_mm"] = bt.get("fold_height_mm")
    s["gluteal_fold_below_apex_mm"] = bt.get("fold_below_apex_mm")
    s["gluteal_cleft_depth_mm"] = cleft_depth
    s["buttock_volume_proxy_cm3"] = bt.get("volume_proxy_cm3")
    s["buttock_area_proxy_cm2"] = bt.get("area_proxy_cm2")
    s["buttock_projection_asymmetry_mm"] = bt.get("projection_asymmetry_mm")
    s["buttock_apex_height_asymmetry_mm"] = bt.get("apex_height_asymmetry_mm")
    s["buttock_volume_asymmetry_pct"] = bt.get("volume_asymmetry_pct")
    s["gluteal_cleft_top_height_mm"] = cleft_top

    def ratio(a, b):
        if a is None or b is None or abs(b) < 1e-9:
            return None
        return a / b

    s["waist_to_hip_circumference_ratio"] = ratio(s.get("waist_circumference_mm"), s.get("hip_circumference_mm"))
    s["waist_to_hip_width_ratio"] = ratio(s.get("waist_width_mm"), s.get("hip_width_mm"))
    s["shoulder_to_hip_width_ratio"] = ratio(s.get("shoulder_width_mm"), s.get("hip_width_mm"))
    s["crotch_height_fraction"] = crotch_u
    s["shoulder_height_fraction"] = shoulder_u
    s["waist_height_fraction"] = waist_u
    s["hip_height_fraction"] = hip_u
    s["breast_apex_height_fraction"] = (s["breast_apex_height_mm"] / (H * 1000.0)
                                        if s.get("breast_apex_height_mm") is not None else None)
    s["buttock_apex_height_fraction"] = (s["buttock_apex_height_mm"] / (H * 1000.0)
                                         if s.get("buttock_apex_height_mm") is not None else None)

    # round summary with units
    summary = {}
    for k, (unit, _def) in SUMMARY_SPEC.items():
        v = s.get(k)
        if v is None:
            summary[k] = None
        elif unit in ("ratio",):
            summary[k] = num(v, 4)
        else:
            summary[k] = num(v, 1)

    # ---- outlines -------------------------------------------------------
    # coronal mid-plane through the waist slice mid-depth
    yref = None
    if len(waist_pts):
        yref = 0.5 * (float(waist_pts[:, 1].max()) + float(waist_pts[:, 1].min()))
    else:
        yref = 0.0
    u_band = (np.arange(N_BANDS) + 0.5) / N_BANDS
    left_half, right_half, front_ext, back_ext = [], [], [], []
    for u in u_band:
        pts = sl(float(u), all_geometry=True)
        if len(pts) == 0:
            left_half.append(None); right_half.append(None)
            front_ext.append(None); back_ext.append(None)
            continue
        left_half.append(num(float(pts[:, 0].max()), 4))
        right_half.append(num(float(-pts[:, 0].min()), 4))
        front_ext.append(num(float(pts[:, 1].max() - yref), 4))
        back_ext.append(num(float(yref - pts[:, 1].min()), 4))
    outlines = {
        "description": (
            "Height bands u=(i+0.5)/128, i=0..127. All lengths are fractions of stature "
            "(divide by height_m to get metres). half widths: max |x_left-right| in the "
            "front/back-view silhouette of the body+head with arm-weighted triangles "
            "excluded. back view is the mirror of front view: back left = front right. "
            "front_extent/back_extent are the side-view surface extremes measured from "
            "a coronal reference plane half-way through the waist slice (positive = "
            "outside that plane)."
        ),
        "u": [num(u, 5) for u in u_band],
        "front_view_half_width_left": left_half,
        "front_view_half_width_right": right_half,
        "back_view_half_width_left": right_half,
        "back_view_half_width_right": left_half,
        "side_view_front_extent": front_ext,
        "side_view_back_extent": back_ext,
    }
    outlines["waist_coronal_midplane_y_H"] = num(yref, 5)

    # ---- flags and confidence -------------------------------------------
    flags = []
    if arms_state := data["source"]["armatures_original"]:
        nr = sum(a["nonrest_pose_bones"] for a in arms_state)
        if nr:
            flags.append(f"original armature had {nr} non-rest pose bones; armature modifier disabled so geometry is rest pose (shape keys kept)")
    arm_method = data["source"]["arm_weight_extraction"].get("method")
    if not str(arm_method).startswith("vertex_groups"):
        flags.append("arm/hand vertex groups not found: torso silhouettes may include arms")
    if crotch_method.startswith("fallback"):
        flags.append(crotch_method)
    if not (lside.get("available") and rside.get("available")):
        flags.append("breast mound not detected on both sides at the 0.002 H prominence threshold; breast fields are null (male chests may simply have no mound)")
    else:
        maxproj = max(lside.get("apex_prominence_mm") or 0, rside.get("apex_prominence_mm") or 0)
        if maxproj < 18.0:
            flags.append("breast mound prominence below 18 mm: low confidence as a breast shape, may be pectoral/chest contour")
    if not (lbutt.get("available") and rbutt.get("available")):
        flags.append("gluteal mound not detected on both sides; buttock fields are null")
    shape_key_total = sum(sk["nonzero_count"] for sk in data["source"]["shape_keys"])
    if shape_key_total:
        flags.append(f"{shape_key_total} nonzero shape keys evaluated (character body morphs; includes any stored non-body keys)")
    if spec["kind"] == "gltf":
        flags.append("body and head are separate GLB meshes; head used only for stature/outline; body has no shape keys")
    gen_count = data["source"]["arm_weight_extraction"].get("genital_group_count", 0)
    if gen_count:
        flags.append(f"{gen_count} genital-group names excluded (weighted groin geometry treated like underwear)")
    whr = s.get("waist_to_hip_circumference_ratio")
    if whr is not None and whr < 0.55:
        flags.append(
            f"waist/hip circumference ratio {whr:.2f} is below 0.55 (stylized/extreme reference body); "
            "waist and hip girth proxies are low confidence"
        )

    breast_conf = "medium"
    if not (lside.get("available") and rside.get("available")):
        breast_conf = "low"
    elif max(lside.get("apex_prominence_mm") or 0, rside.get("apex_prominence_mm") or 0) < 18.0:
        breast_conf = "low"
    if spec["sex"] == "male":
        breast_conf = "low"
        flags.append(
            "male reference: anterolateral chest mounds are pectoral/chest contour, not breast shapes; "
            "breast fields are low confidence and should not drive breast fitting"
        )
    confidence = {
        "outline_silhouette": "high" if str(arm_method).startswith("vertex_groups") else "medium",
        "circumference_landmarks": "low" if (whr is not None and (whr < 0.55 or whr > 1.05)) else "medium",
        "breast": breast_conf,
        "buttocks": "medium" if (lbutt.get("available") and rbutt.get("available")) else "low",
        "notes": (
            "All numbers are derived from the unclothed body mesh at rest shape. "
            "Landmarks are geometric proxies computed by this script, not clinically "
            "palpated or labelled anatomy. Breast/buttock volumes are vertical-bulge "
            "integrals, not anatomical volumes. Nipple and inframammary-fold labels "
            "are not present in the meshes; apex/fold fields are geometric covariates."
        ),
        "flags": flags,
    }

    # remove internal fields from sides before JSON
    for sides in (breast["sides"], butt["sides"]):
        for d in sides.values():
            for k in list(d.keys()):
                if k.startswith("_"):
                    del d[k]
    # re-add useful bound info under names
    # (already in summary; no need)

    measurements = {
        "landmarks": {
            "height_mm": summary["height_mm"],
            "crotch_height_mm": summary["crotch_height_mm"],
            "shoulder": {"height_mm": summary["shoulder_height_mm"], "width_mm": summary["shoulder_width_mm"]},
            "chest": {"height_mm": summary["chest_level_height_mm"], "circumference_mm": summary["chest_circumference_mm"],
                      "bust_circumference_mm": summary["bust_circumference_mm"],
                      "underbust_height_mm": summary["underbust_height_mm"],
                      "underbust_circumference_mm": summary["underbust_circumference_mm"]},
            "waist": {"height_mm": summary["waist_height_mm"], "circumference_mm": summary["waist_circumference_mm"],
                      "width_mm": summary["waist_width_mm"], "depth_mm": summary["waist_depth_mm"]},
            "hip": {"height_mm": summary["hip_height_mm"], "circumference_mm": summary["hip_circumference_mm"],
                    "width_mm": summary["hip_width_mm"], "depth_mm": summary["hip_depth_mm"]},
            "thigh": {"circumference_mm": summary["upper_thigh_circumference_mm"],
                      "height_mm": summary["upper_thigh_height_mm"]},
            "knee_height_mm": summary["knee_height_mm"],
            "calf": {"circumference_mm": summary["calf_circumference_mm"], "height_mm": summary["calf_height_mm"]},
            "ankle": {"circumference_mm": summary["ankle_circumference_mm"], "height_mm": summary["ankle_height_mm"]},
            "crotch_method": crotch_method,
            "waist_search_band_u": [0.55, 0.68],
            "hip_search_band_u": [num(hip_lo, 4), 0.60],
        },
        "breast": breast,
        "buttocks": butt,
        "outlines": outlines,
        "summary": summary,
    }
    return {
        "id": spec["id"],
        "sex": spec["sex"],
        "source": data["source"],
        "confidence": confidence,
        "measurements": measurements,
    }


# ---------------------------------------------------------------------------
# Aggregation & validation
# ---------------------------------------------------------------------------


def aggregate(refs):
    out = {}
    for sex in ("female", "male"):
        rs = [r for r in refs if r["sex"] == sex]
        metrics = {}
        for k, (unit, _d) in SUMMARY_SPEC.items():
            vals = [r["measurements"]["summary"].get(k) for r in rs]
            vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
            if vals:
                digits = 4 if unit == "ratio" else 2
                metrics[k] = {
                    "unit": unit,
                    "n": len(vals),
                    "min": round(min(vals), digits),
                    "max": round(max(vals), digits),
                    "mean": round(float(np.mean(vals)), digits),
                    "median": round(float(np.median(vals)), digits),
                }
            else:
                metrics[k] = {"unit": unit, "n": 0, "min": None, "max": None, "mean": None, "median": None}
        # mean outline arrays (naive average over refs with values)
        names = ["front_view_half_width_left", "front_view_half_width_right",
                 "back_view_half_width_left", "back_view_half_width_right",
                 "side_view_front_extent", "side_view_back_extent"]
        outline_mean = {"n": len(rs)}
        for nm in names:
            arrs = []
            for r in rs:
                a = r["measurements"]["outlines"].get(nm) or []
                if len(a) == N_BANDS:
                    arrs.append([np.nan if v is None else float(v) for v in a])
            if arrs:
                M = np.array(arrs, dtype=np.float64)
                with np.errstate(invalid="ignore"):
                    means = np.nanmean(M, axis=0) if np.any(np.isfinite(M)) else np.full(N_BANDS, np.nan)
                    counts = np.sum(np.isfinite(M), axis=0)
                outline_mean[nm] = [None if not math.isfinite(float(v)) or int(c) == 0
                                    else round(float(v), 4) for v, c in zip(means, counts)]
            else:
                outline_mean[nm] = [None] * N_BANDS
        out[sex] = {"n": len(rs), "ids": [r["id"] for r in rs], "metrics": metrics,
                    "outline_mean": outline_mean}
    return out


def validate_output(doc):
    """Validate shape, units, finiteness, array lengths and plausibility."""
    errors = []
    if doc.get("schema") != SCHEMA:
        errors.append(f"schema != {SCHEMA}")
    refs = doc.get("references") or []
    ids = set()
    for r in refs:
        rid = r.get("id", "?")
        if rid in ids:
            errors.append(f"duplicate id {rid}")
        ids.add(rid)
        if r.get("sex") not in ("female", "male"):
            errors.append(f"{rid}: bad sex")
        m = r.get("measurements", {})
        s = m.get("summary", {})
        for k, (unit, _d) in SUMMARY_SPEC.items():
            if k not in s:
                errors.append(f"{rid}: missing summary {k}")
                continue
            v = s[k]
            if v is not None and not (isinstance(v, (int, float)) and math.isfinite(float(v))):
                errors.append(f"{rid}: nonfinite summary {k}")
        h = s.get("height_mm")
        if not (1300.0 <= float(h) <= 2100.0):
            errors.append(f"{rid}: implausible height {h}")
        o = m.get("outlines", {})
        for nm in ("u", "front_view_half_width_left", "front_view_half_width_right",
                   "side_view_front_extent", "side_view_back_extent"):
            if len(o.get(nm, [])) != N_BANDS:
                errors.append(f"{rid}: outline {nm} length {len(o.get(nm, []))}")
        if s.get("waist_circumference_mm") and s.get("hip_circumference_mm"):
            if not (0.40 < s["waist_circumference_mm"] / s["hip_circumference_mm"] < 1.15):
                errors.append(f"{rid}: implausible waist/hip circumference ratio")
    if not refs:
        errors.append("no references")
    agg = doc.get("aggregate", {})
    for sex in ("female", "male"):
        if sex not in agg:
            errors.append(f"aggregate missing {sex}")
            continue
        g = agg[sex]
        if g.get("n") != sum(1 for r in refs if r.get("sex") == sex):
            errors.append(f"{sex}: aggregate n mismatch")
        for k, rec in g.get("metrics", {}).items():
            if rec.get("n", 0) > 0:
                if not (rec["min"] <= rec["mean"] <= rec["max"] and rec["min"] <= rec["median"] <= rec["max"]):
                    errors.append(f"{sex}: aggregate order bad for {k}")
        for nm in ("front_view_half_width_left", "side_view_front_extent"):
            if len(g.get("outline_mean", {}).get(nm, [])) != N_BANDS:
                errors.append(f"{sex}: outline mean length")
    return errors


def definitions_block():
    return {
        "summary_metrics": {
            k: {"unit": u, "definition": d} for k, (u, d) in SUMMARY_SPEC.items()
        },
        "coordinates": {
            "lateral_X": "+X is the character's left (checked from arm vertex-group centroids), origin at the torso mid-line. Outlines use half-widths, i.e. |X|.",
            "anterior_Y": "+Y is anterior (direction the toes point), origin at the imported object origin (not used for lengths except as a side-view reference).",
            "up_U": "height above ground divided by stature; U=0 at the lowest body vertex and U=1 at the crown. All outline arrays and *_fraction values use U.",
            "unit_notes": "Lengths are in millimetres; volumes are cubic centimetres; areas square centimetres; angles degrees; pct percent; ratio dimensionless. Outline arrays are fractions of stature.",
        },
        "derived_geometry": {
            "vertical_bulge_prominence": "For each lateral column, the anterior (breast) or posterior (buttock) surface profile along height is smoothed (9 bins, 0.018 H). The highest local maximum in the peak band (breasts 0.655-0.815 H, buttocks 0.42-0.60 H) is chosen; its key col is the higher of the two adjacent valleys on the smoothed profile (profile clipped to 0.60-0.845 H for breasts and 0.40-0.64 H for buttocks). A mound cell exists while the raw surface stays above key_col + 0.002 H and between those valleys. Prominence is raw surface - key_col. This is a vertical bulge amplitude, NOT an anterior distance from a fitted chest wall; a horizontal chord baseline was rejected because ribcage convexity produced generic mounds. Integrate prominence x dx x du for area/volume proxies.",
            "breast_apex": "Maximum vertical bulge prominence on each side in the 0.56-0.85 H chest map; left and right analysed separately by the largest connected thresholded component. No nipple vertex or texture landmark exists in the body mesh, so this is a geometric apex.",
            "inframammary_fold_proxy": "Lower boundary of that thresholded component along the apex column; a geometric covariate for fold height, not an inspected skin crease.",
            "breast_slopes": "Sagittal secant angle from the apex to the upper/lower thresholded boundary at the apex column. Upper angle is from vertical; lower angle is from downward vertical; larger angle = more anterior projection per unit vertical drop.",
            "cleavage": "cleavage_gap_min_mm is the minimum horizontal gap between thresholded left/right mound edges. cleavage_depth_at_apex_mm compares the x=0 anterior surface at mean apex height with the mean of the two apex surface depths (recession of the midline behind the apex tangent plane).",
            "buttock_apex_proxy": "Maximum posterior vertical bulge prominence per side in the 0.36-0.64 H back map; largest connected thresholded component.",
            "gluteal_fold_proxy": "Lower boundary of the thresholded buttock component along the gluteal apex column.",
            "gluteal_cleft_depth": "Mean posterior coordinate of the two gluteal apexes minus the posterior midline coordinate at mean apex height.",
            "circumference_proxy": "Perimeter of the 2D convex hull of exact horizontal triangle-slice intersections, after triangles whose most-excluded vertex has arm/hand or genital vertex-group weight >= 0.5 are removed (a tape-tight girth proxy, matching the BodyTape/BodyFit convex-hull idea). Single-leg thigh/calf/ankle values average the left and right leg perimeters. Groin/genital geometry is excluded like underwear; see the per-reference flags.",
            "crotch": "Highest height in 0.33-0.57 H at which the midline gap between two legs closes and the slice continues through x=0.",
            "lumbar_reference": "Median posterior midline coordinate over the band waist + 0.015 H to +0.055 H; buttock_projection_lumbar_mm is the mean of left/right apex posterior extent minus this coordinate.",
        },
        "confidence": {
            "high": "Directly reproducible from the selected body mesh and exclusion-weighted silhouette; remaining uncertainty is landmark interpretation.",
            "medium": "Geometry-derived proxy with a defined approximation (vertical bulge prominence, geometric apex/fold, data-driven search band); useful for fitting but not a clinical measurement.",
            "low": "Proxy detected but near the threshold or not meaningfully present (e.g. a male chest has no breast mound); do not fit as breast shape without review.",
        },
    }


def run_measurement(args):
    root = os.path.abspath(os.path.expanduser(args.root))
    only = set(x.strip() for x in args.only.split(",")) if args.only else None
    refs = []
    for spec in REFERENCES:
        if only and spec["id"] not in only:
            continue
        t0 = now()
        print(f"[measure] {spec['id']} ({spec['kind']}) ...", flush=True)
        r = measure_reference(spec, root, debug=args.debug)
        refs.append(r)
        print(f"[measure] {spec['id']} done in {now() - t0:.1f}s", flush=True)
    if only and only != set(x["id"] for x in REFERENCES):
        print("WARNING: partial measurement (--only); aggregate only covers the selected references.")
    doc = {
        "schema": SCHEMA,
        "script": {
            "path": "scripts/people/measure_reference_forms.py",
            "version": SCRIPT_VERSION,
            "blender_version": bpy.app.version_string,
            "monte_carlo": False,
        },
        "title": "Genny reference-form measurements: unclothed reference characters in rest body shape",
        "provenance": {
            "source_policy": (
                "Measurements only. The reference files are local user-supplied character "
                "assets (DAZ/Genesis- and MetaHuman-derived, SmutBase-derived and other "
                "mix-origin files); redistribution rights are not established. No mesh, "
                "vertices, weights, textures, rigs, binary data or identifying files are "
                "included in this document or the repository. Numeric measurements and the "
                "measurement script are original analysis for interoperability."
            ),
            "license_caveat": (
                "Do not treat these references as licensed training/template assets. First-party "
                "Genny geometry remains the runtime asset; this file records numeric targets only."
            ),
            "inputs": "Local-only roots are not stored; file SHA-256 and relative names are recorded per reference.",
        },
        "protocol": {
            "objects": "One or more body meshes per reference, selected explicitly in REFERENCES; hair, clothes, teeth, eyes, accessories and helper Gizmo/morph meshes excluded. Tina's separate Head mesh is included only for stature and full outline.",
            "pose": "All object modifiers disabled in memory before evaluation. This excludes Armature, Subdivision, Mask, Displace, Surface Deform, particles and geometry nodes. The original armature pose state is recorded; measurement uses rest pose.",
            "shape": "Stored shape-key values are kept as evaluated (character body morphs), so the body is the character's body, not the generic base. Nonzero shape-key names/values are recorded. No shape keys are added.",
            "axes": "World Z is up after Blender/glTF import; front is determined from the toes pointing direction (feet vs ankle mean Y); left is determined from left/right arm vertex-group centroid X after checking. Canonical all lengths are divided by stature H. Height is crown minus lowest body vertex; a separate head mesh (Tina) contributes to crown/top outline only.",
            "sampling": f"{N_BANDS} height bands for outlines; breast/buttock maps dx={GRID_DX} H, du={GRID_DU} H over x in ±{GRID_X_LIMIT} H. Slice points are exact triangle-plane intersections; areas/volumes are sums over map cells.",
            "exclusion": "A triangle is excluded from silhouettes/maps when its most-excluded vertex has total arm/hand or genital vertex-group weight >= 0.5. Clavicle/shoulder groups are not excluded. Group names/counts (arm and genital examples) are recorded per reference. Genital-weighted geometry is treated like underwear because these SmutBase-derived assets can otherwise dominate hip girth at the crotch band.",
            "determinism": "No random numbers, time, machine paths or session state are written. Search bands and thresholds are constants above.",
            "reproduce": "Run the command in the module docstring; all numeric values in this JSON are regenerated from the local references.",
        },
        "definitions": definitions_block(),
        "references": refs,
        "aggregate": aggregate(refs),
    }
    # clean internal debug-ish keys not in spec? keep; validate
    if not args.no_validate:
        errs = validate_output(doc)
        if errs:
            raise SystemExit("Validation failed:\n" + "\n".join(errs))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"[done] wrote {args.out} ({os.path.getsize(args.out)} bytes), {len(refs)} references")
    return doc


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Genny reference-form metrology (run inside Blender)")
    ap.add_argument("--root", default="~/Projects/persona/metahuman",
                    help="directory containing the local reference assets")
    ap.add_argument("--out", default="docs/people/reference-form-measurements.json")
    ap.add_argument("--only", default="", help="comma separated reference ids")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--validate", default="", help="validate this JSON and exit")
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)

    if args.validate:
        with open(args.validate, encoding="utf-8") as f:
            doc = json.load(f)
        errs = validate_output(doc)
        if errs:
            print("INVALID:\n" + "\n".join(errs))
            raise SystemExit(1)
        print(f"VALID: {len(doc['references'])} references, schema {doc['schema']}")
        return
    run_measurement(args)


if __name__ == "__main__":
    main()
