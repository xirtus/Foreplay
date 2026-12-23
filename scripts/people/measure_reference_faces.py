#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Measure facial geometry on the local reference characters.

Reads the neutral (basis) head skin of six local character models and writes
a small JSON file of landmarks and derived measurements. It never writes the
models' vertices, faces or textures: only measurements and their names.

    /Applications/Blender.app/Contents/MacOS/Blender \
        --background --factory-startup --disable-autoexec \
        --python scripts/people/measure_reference_faces.py -- \
        --refs-root "$HOME/Projects/persona/metahuman" \
        --out docs/people/reference-face-measurements.json

Blender 5.2 LTS is needed for the .blend references (it is also the Python
with NumPy here). The Tina GLB is read directly with the standard library and
NumPy, no importer. The .blend files are read, never saved.

The references are licence-unclear local character assets. They are read only
for measurements; no mesh, weight, texture or raw data goes in the repo.

How the neutral head is taken from each source
-----------------------------------------------
* MetaHuman (Mandy, Vicki): all `facs_*` and `*EyeLook*` shape keys are set to
  0 (expressions and gaze) while their identity shape keys (`Mandy Head`,
  `eyesocket`, `vicki new shape`, ...) and eye identity keys stay as saved.
  Armatures are put in REST, every modifier is bypassed (no subdivision,
  no displacement textures), and the resulting reference cage is read.
* Genesis 9 (Nicole, James), Jason: same rule; these carry no nonzero facial
  expression shape keys. The eye meshes keep their identity keys too
  (`Base_Body_Shape`, `Eye_Indent`, `Genesis8_1Female.Shape.Transferred`, ...).
  Zeroing the eye identity keys puts the eyeballs behind the lids: don't.
* Tina: the first primitive (skin) and the two eyeball primitives of the
  `Head` mesh in the canonical "MC Tina - Persona Authored Import" GLB at
  morph weight 0. Every `MC Tina - ...` export in the reference folder has
  the same skin POSITION bytes (sha256 35cec3596f8f...).

Hair, brows, lashes, teeth, clothes and accessories are never read. Jason has
no separate eyeball mesh; its eye measurements are reported as null.

Coordinates: metres, +X = character left, +Y = up, +Z = forward. Blender
(x, y, z) becomes (x, z, -y). All landmark positions in the output are in
millimetres relative to the nasion (up, forward), so the numbers do not
depend on where a source happens to sit in its scene.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys
import textwrap

import numpy as np

DEFAULT_ROOT = os.path.expanduser(
    os.environ.get("GENNY_REFERENCE_FACES", "~/Projects/persona/metahuman")
)
TINA_GLB = "MC Tina - Persona Authored Import/MC Tina - Authored Body and Face.glb"

# source file, skin object, eyeball objects.  file is relative to --refs-root.
BLENDS = [
    ("Mandy", "mandy V1.2.blend", "Base female", ["Base_Eyes.L", "Base_Eyes.R"]),
    ("Vicki", "vicki.blend", "Base female", ["Base_Eyes"]),
    ("Nicole", "Nicole1.0.blend", "MT_Smart_Body", ["Genesis 9 Eyes Mesh"]),
    ("James", "James_Sunderland.blend", "James Mesh", ["Eyes Mesh"]),
    ("Jason", "Jason_concept/Jason-concept.blend", "Jason Duval", []),
    ("Tina", None, None, None),
]

LANDMARK_NAMES = [
    "nasion", "glabella", "pronasale", "subnasale", "labrale_superius",
    "stomion", "labrale_inferius", "sublabiale", "pogonion", "menton",
]

# Landmark definitions (midsagittal profile found by front ray casting):
#  * pronasale: most anterior point of the nose.
#  * subnasale, stomion, sublabiale: the first local minima below it, with
#    the local maxima between them being labrale superius, labrale inferius
#    and pogonion.  A local extremum must stand 1.2 mm away from its
#    neighbours (±) and differ 0.05 mm from the previous extremum.
#  * nasion: first local minimum above the nose tip; glabella: next local
#    maximum above it.
#  * menton: below the pogonion, the point of steepest rise in the smoothed
#    profile (the chin's lower turn).
# The profile is sampled every 0.25 mm on the x=0 plane, the frontmost
# triangle intersection over the whole head, and smoothed with a 5-tap mean.

DIRECTIONS = ("left", "right")


def canonical_from_blender(v):
    return np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)


def front_z(tri, xs, ys):
    """Frontmost z of triangles hit by vertical rays at (xs, ys); -inf if none."""
    out = np.full(len(xs), -np.inf)
    if len(tri) == 0:
        return out
    a = tri[:, 0]
    e1 = tri[:, 1] - a
    e2 = tri[:, 2] - a
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    ok = np.abs(det) > 1e-16
    a, e1, e2, det = a[ok], e1[ok], e2[ok], det[ok]
    for s in range(0, len(xs), 256):
        px = xs[s:s + 256, None] - a[None, :, 0]
        py = ys[s:s + 256, None] - a[None, :, 1]
        u = (px * e2[None, :, 1] - py * e2[None, :, 0]) / det[None, :]
        v = (e1[None, :, 0] * py - e1[None, :, 1] * px) / det[None, :]
        m = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        z = a[None, :, 2] + u * e1[None, :, 2] + v * e2[None, :, 2]
        z = np.where(m, z, -np.inf)
        out[s:s + 256] = z.max(axis=1)
    return out


def smooth_same(z, n=5):
    k = np.ones(n) / n
    pad = n // 2
    zz = np.concatenate([np.repeat(z[:1], pad), z, np.repeat(z[-1:], pad)])
    return np.convolve(zz, k, "valid")[:len(z)]


def local_extrema(z, win):
    n = len(z)
    mx, mn = [], []
    for i in range(win, n - win):
        w = z[i - win:i + win + 1]
        if z[i] >= w.max() - 1e-9:
            mx.append(i)
        if z[i] <= w.min() + 1e-9:
            mn.append(i)
    return mx, mn


def find_landmarks(v, t):
    """Return {name: (up_m, front_m)} or None if the profile is not face-like."""
    tri = v[t]
    mn = tri.min(axis=1)
    mx = tri.max(axis=1)
    ytop = float(v[:, 1].max())
    ymin = ytop - 0.30
    dy = 0.00025
    ys = np.arange(ymin, ytop - 0.003, dy)
    sel = (mx[:, 0] > -0.0002) & (mn[:, 0] < 0.0002) & (mx[:, 1] > ys[0]) & (mn[:, 1] < ys[-1])
    raw = front_z(tri[sel], np.zeros(len(ys)), ys)
    z = smooth_same(raw, 5)
    if not np.isfinite(z).all():
        return None
    tip = int(np.argmax(z))
    out = {"pronasale": tip}
    win = int(round(0.0012 / dy))
    mxs, mns = local_extrema(z, win)
    mns, mxs = sorted(set(mns)), sorted(set(mxs))
    seq = []
    last = tip
    for i in sorted(set(mns + mxs), reverse=True):
        if i >= last or (last - i) * dy < 0.0008:
            continue
        if (len(seq) % 2 == 0) != (i in mns):
            continue
        if abs(z[i] - z[last]) < 0.00005:
            continue
        seq.append(i)
        last = i
        if len(seq) == 6:
            break
    names = ["subnasale", "labrale_superius", "stomion", "labrale_inferius",
             "sublabiale", "pogonion"]
    if len(seq) != 6:
        return None
    out.update(zip(names, seq))
    upm = [i for i in mns if i > tip]
    upx = [i for i in mxs if i > tip]
    if not upm:
        return None
    out["nasion"] = upm[0]
    gl = [i for i in upx if i > upm[0] and (i - upm[0]) * dy > 0.0012]
    if not gl:
        return None
    out["glabella"] = gl[0]
    p = out["pogonion"]
    seg = np.arange(max(1, p - int(0.06 / dy)), p + 1)
    dz = np.gradient(z) / dy
    out["menton"] = int(seg[np.argmax(dz[seg])])
    return {name: (float(ys[i]), float(z[i])) for name, i in out.items()}


def angle_deg(a, b, c):
    u = np.array(a) - np.array(b)
    v = np.array(c) - np.array(b)
    return float(np.degrees(np.arccos(np.clip(u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12), -1, 1))))


def cross_section(v, t, y0, half=0.032, step=0.001):
    tri = v[t]
    mn = tri.min(axis=1)
    mx = tri.max(axis=1)
    xs = np.arange(-half, half + 1e-9, step)
    yy = np.arange(y0 - 0.0005, y0 + 0.0005, 0.0005)
    xx = np.tile(xs, len(yy))
    yv = np.repeat(yy, len(xs))
    sel = (mx[:, 0] > xs[0]) & (mn[:, 0] < xs[-1]) & (mx[:, 1] > yy[0]) & (mn[:, 1] < yy[-1])
    z = front_z(tri[sel], xx, yv).reshape(len(yy), len(xs)).max(0)
    return xs, z


def half_prominence_width(xs, z, base_abs):
    """Width at half the height of the centre above the cheeks at ±base_abs."""
    base = (np.interp(-base_abs, xs, z) + np.interp(base_abs, xs, z)) / 2
    zc = np.interp(0.0, xs, z)
    half = (zc + base) / 2
    i0 = len(xs) // 2
    il = i0
    while il > 0 and z[il] > half:
        il -= 1
    ir = i0
    while ir < len(xs) - 1 and z[ir] > half:
        ir += 1
    return float(xs[ir] - xs[il]) * 1000.0


def sphere_fit(ee):
    a = np.c_[2 * ee[:, 0], 2 * ee[:, 1], 2 * ee[:, 2], np.ones(len(ee))]
    b = (ee * ee).sum(1)
    sol = np.linalg.lstsq(a, b, rcond=None)[0]
    c = sol[:3]
    return c, float(np.sqrt(sol[3] + c @ c))


def eye_metrics(v, t, eyes):
    """Palpebral fissure, eye position and globe size, per side.

    Fissure: an eye vertex's least-squares sphere is the front surface; a
    0.25 mm front-view grid counts a cell exposed where the eyeball sphere is
    in front of the skin surface (or the skin misses).  The exposed cells'
    extents give fissure width and height, and their left/right edge means
    give the inner and outer canthal heights (tilt).  This treats the
    eyeball as a sphere, so protruding corneas are slightly underestimated.
    """
    out = {}
    if eyes is None or len(eyes) == 0:
        return None
    cs = {k: (eyes[sign * eyes[:, 0] > 0].min(0) + eyes[sign * eyes[:, 0] > 0].max(0)) / 2
          for k, sign in (("left", 1), ("right", -1))}
    tri = v[t]
    mn = tri.min(axis=1)
    mx = tri.max(axis=1)
    for name, sign in (("left", 1), ("right", -1)):
        c = cs[name]
        ee = eyes[sign * eyes[:, 0] > 0]
        cc, r = sphere_fit(ee)
        step = 0.00025
        xs = np.arange(c[0] - 0.026, c[0] + 0.026 + 1e-9, step)
        ys = np.arange(c[1] - 0.020, c[1] + 0.020 + 1e-9, step)
        x, y = np.meshgrid(xs, ys)
        x, y = x.ravel(), y.ravel()
        sel = (mx[:, 0] > xs[0]) & (mn[:, 0] < xs[-1]) & (mx[:, 1] > ys[0]) & (mn[:, 1] < ys[-1])
        sz = front_z(tri[sel], x, y)
        d2 = r * r - ((x - cc[0]) ** 2 + (y - cc[1]) ** 2)
        ez = np.where(d2 > 0, cc[2] + np.sqrt(np.maximum(d2, 0)), -np.inf)
        exposed = (ez > -np.inf) & ((sz < ez - 0.00005) | ~np.isfinite(sz))
        ex, ey = x[exposed], y[exposed]
        if len(ex) == 0:
            out[name] = None
            continue
        xmin, xmax = float(ex.min()), float(ex.max())
        inner_x = xmin if sign > 0 else xmax
        inner_mask = ex < xmin + 0.001 if sign > 0 else ex > xmax - 0.001
        outer_mask = ex > xmax - 0.001 if sign > 0 else ex < xmin + 0.001
        inner_y = float(ey[inner_mask].mean())
        outer_y = float(ey[outer_mask].mean())
        out[name] = {
            "globe_center_x_mm": round(float(c[0]) * 1000, 2),
            "globe_center_up_mm": round(float(c[1]) * 1000, 2),
            "globe_center_forward_mm": round(float(cc[2]) * 1000, 2),
            "globe_radius_mm": round(r * 1000, 2),
            "globe_mesh_half_width_mm": round(float((ee[:, 0].max() - ee[:, 0].min()) / 2) * 1000, 2),
            "corneal_apex_forward_mm": round(float(ee[:, 2].max()) * 1000, 2),
            "fissure_width_mm": round((xmax - xmin) * 1000, 2),
            "fissure_height_mm": round(float(ey.max() - ey.min()) * 1000, 2),
            "fissure_area_mm2": round(float(exposed.sum()) * step * step * 1e6, 1),
            "canthal_tilt_deg": round(float(np.degrees(np.arctan2(outer_y - inner_y, abs(xmax - xmin)))), 2),
            "inner_canthus_x_mm": round(inner_x * 1000, 2),
            "inner_canthus_up_mm": round(inner_y * 1000, 2),
            "outer_canthus_up_mm": round(outer_y * 1000, 2),
        }
    return out


def measure(v, t, eyes):
    lm = find_landmarks(v, t)
    if lm is None:
        raise SystemExit("could not find the facial profile")
    p = {k: np.array([0.0, y, z]) for k, (y, z) in lm.items()}
    n, g, prn, sn = p["nasion"], p["glabella"], p["pronasale"], p["subnasale"]
    ls, li, sl, pog, me = p["labrale_superius"], p["labrale_inferius"], p["sublabiale"], p["pogonion"], p["menton"]
    m = {
        "facial_height_mm": float((n[1] - me[1]) * 1000),
        "upper_face_height_mm": float((n[1] - sn[1]) * 1000),
        "lower_face_height_mm": float((sn[1] - me[1]) * 1000),
        "middle_third_mm": float((g[1] - sn[1]) * 1000),
        "upper_face_to_lower_ratio": float((n[1] - sn[1]) / (sn[1] - me[1])),
        "nasal_length_mm": float(np.linalg.norm(n - sn) * 1000),
        "nose_tip_projection_mm": float((prn[2] - sn[2]) * 1000),
        "brow_ridge_mm": float((g[2] - n[2]) * 1000),
        "chin_projection_mm": float((pog[2] - n[2]) * 1000),
        "lower_face_projection_mm": float((pog[2] - sn[2]) * 1000),
        "nasofrontal_angle_deg": angle_deg(g, n, prn),
        "nasolabial_angle_deg": angle_deg(prn, sn, ls),
        "facial_convexity_deg": angle_deg(g, sn, pog),
        "mentolabial_angle_deg": angle_deg(li, sl, pog),
    }
    def eline(pt):
        a, b = prn[[1, 2]], pog[[1, 2]]
        q = pt[[1, 2]]
        return float(((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]))
                     / np.linalg.norm(b - a) * 1000)
    m["upper_lip_to_eline_mm"] = eline(ls)
    m["lower_lip_to_eline_mm"] = eline(li)
    front = n[2] - 0.040
    sel = (v[:, 1] > sn[1]) & (v[:, 1] < g[1]) & (v[:, 2] > front)
    m["face_width_bizygomatic_mm"] = float((v[sel, 0].max() - v[sel, 0].min()) * 1000)
    sel = (v[:, 1] > me[1]) & (v[:, 1] < p["stomion"][1]) & (v[:, 2] > front)
    m["jaw_width_bigonial_mm"] = float((v[sel, 0].max() - v[sel, 0].min()) * 1000)
    xs, z = cross_section(v, t, sn[1] + 0.001)
    m["alar_base_width_mm"] = half_prominence_width(xs, z, 0.030)

    def wing_width(xs, z):
        base = (np.interp(-0.030, xs, z) + np.interp(0.030, xs, z)) / 2
        thr = base + 0.005
        i0 = len(xs) // 2
        il, ir = i0, i0
        while il > 0 and z[il] > thr:
            il -= 1
        while ir < len(xs) - 1 and z[ir] > thr:
            ir += 1
        return (xs[ir] - xs[il]) * 1000.0

    m["nose_width_mm"] = max(wing_width(*cross_section(v, t, sn[1] + d))
                              for d in (0.001, 0.003, 0.005, 0.007, 0.009))
    xs, z = cross_section(v, t, (n[1] + prn[1]) / 2)
    m["nasal_bridge_width_mm"] = half_prominence_width(xs, z, 0.020)
    m["nasal_bridge_projection_mm"] = float((np.interp(0.0, xs, z) - n[2]) * 1000)
    em = eye_metrics(v, t, eyes)
    if em and em.get("left") and em.get("right"):
        l, r = em["left"], em["right"]
        m["ipd_mm"] = abs(l["globe_center_x_mm"] - r["globe_center_x_mm"])
        m["intercanthal_mm"] = abs(l["inner_canthus_x_mm"] - r["inner_canthus_x_mm"])
        for k, out_name in (("fissure_width_mm", "eye_fissure_width_mm"),
                            ("fissure_height_mm", "eye_fissure_height_mm"),
                            ("fissure_area_mm2", "eye_fissure_area_mm2"),
                            ("canthal_tilt_deg", "canthal_tilt_deg"),
                            ("globe_radius_mm", "globe_radius_mm"),
                            ("globe_mesh_half_width_mm", "globe_half_width_mm")):
            m[out_name] = float(np.mean([l[k], r[k]]))
        m["corneal_apex_to_nasion_mm"] = float(np.mean([l["corneal_apex_forward_mm"], r["corneal_apex_forward_mm"]])
                                                - n[2] * 1000)
        m["globe_center_forward_to_nasion_mm"] = float(np.mean([l["globe_center_forward_mm"], r["globe_center_forward_mm"]])
                                                       - cc_nasion(n))
        m["brow_over_cornea_mm"] = m["brow_ridge_mm"] - m["corneal_apex_to_nasion_mm"]
    return {
        "landmarks_rel_nasion_mm": {k: [round(float((y - n[1]) * 1000), 1), round(float((z - n[2]) * 1000), 1)]
                                    for k, (y, z) in lm.items()},
        "metrics": {k: (round(vv, 2) if isinstance(vv, float) else vv) for k, vv in m.items()},
        "eyes": em,
    }


def cc_nasion(n):
    return float(n[2] * 1000)


# --------------------------------------------------------------------------
# Source loading
# --------------------------------------------------------------------------

def read_glb(path):
    raw = open(path, "rb").read()
    magic, _, total = struct.unpack("<4sII", raw[:12])
    assert magic == b"glTF"
    chunks = []
    off = 12
    while off < total:
        ln, typ = struct.unpack("<I4s", raw[off:off + 8])
        chunks.append(raw[off + 8:off + 8 + ln])
        off += 8 + ln
    j = json.loads(chunks[0])
    binary = chunks[1]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", n * np.dtype(dt).itemsize)
        return np.stack([np.frombuffer(binary, dtype=np.dtype(dt), count=n, offset=start + i * stride)
                         for i in range(a["count"])])

    mesh = j["meshes"][0]
    head = []
    for prim in mesh["primitives"]:
        head.append((acc(prim["attributes"]["POSITION"]).astype(np.float64),
                     acc(prim["indices"]).reshape(-1, 3).astype(np.int64)))
    skin, tris = head[0]
    eyes = np.concatenate([head[2][0], head[3][0]])
    return skin, tris, eyes


def load_tina(root):
    path = os.path.join(root, TINA_GLB)
    if not os.path.exists(path):
        hits = []
        for d, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith(".glb") and "MC Tina" in d and "Character.glb" not in f:
                    hits.append(os.path.join(d, f))
        if not hits:
            raise SystemExit("Tina GLB not found under " + root)
        path = sorted(hits)[0]
    return path, read_glb(path)


def load_reference_blend(path, objname, eye_names):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=path)
    for arm in bpy.data.armatures:
        arm.pose_position = "REST"

    def expr(name):
        n = name.lower()
        return n.startswith("facs_") or "eyelook" in n or "eyedilation" in n

    def evaluated(o):
        # neutral: zero expression shape keys, bypass modifiers (subdivision,
        # displacement, masks, armature); keep identity keys and their values.
        sk = o.data.shape_keys
        if sk:
            for kb in sk.key_blocks:
                if kb is not sk.reference_key and expr(kb.name):
                    kb.value = 0.0
        for mod in o.modifiers:
            mod.show_viewport = False
            mod.show_render = False
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        vv = co.reshape(-1, 3).astype(np.float64)
        mw = np.array(ev.matrix_world)
        vv = vv @ mw[:3, :3].T + mw[:3, 3]
        me.calc_loop_triangles()
        tr = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tr)
        tr = tr.reshape(-1, 3).astype(np.int64)
        ev.to_mesh_clear()
        return vv, tr

    v, tr = evaluated(bpy.data.objects[objname])
    evs = []
    for name in eye_names:
        ev, _ = evaluated(bpy.data.objects[name])
        evs.append(ev)
    skin, tris = canonical_from_blender(v), tr
    eyes = canonical_from_blender(np.concatenate(evs)) if evs else None
    return skin, tris, eyes


def aggregates(refs):
    out = {}
    for group, names in (("female", ["Mandy", "Vicki", "Nicole", "Tina"]),
                         ("male", ["James", "Jason"]),
                         ("all", [k for k in refs])):
        ms = {}
        keys = sorted(set().union(*(refs[n]["metrics"].keys() for n in names)))
        for k in keys:
            vals = [refs[n]["metrics"][k] for n in names if isinstance(refs[n]["metrics"].get(k), (int, float))]
            if vals:
                ms[k] = {"min": round(min(vals), 2), "max": round(max(vals), 2),
                         "mean": round(sum(vals) / len(vals), 2), "n": len(vals)}
        out[group] = ms
    return out


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs-root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default="reference-face-measurements.json")
    ns = ap.parse_args(args)

    refs = {}
    for name, rel, obj, eye_names in BLENDS:
        if name == "Tina":
            path, (skin, tris, eyes) = load_tina(ns.refs_root)
            source = os.path.relpath(path, ns.refs_root)
            rule = "Head prim 0 (skin), prims 2+3 (eyeballs), morph weights 0, direct GLB read"
        else:
            path = os.path.join(ns.refs_root, rel)
            if not os.path.exists(path):
                print("skip (missing):", path)
                continue
            skin, tris, eyes = load_reference_blend(path, obj, eye_names)
            source = rel
            rule = "shape-key basis: facs/EyeLook zeroed, identity keys kept, modifiers bypassed, armature REST"
        print(name, "skin verts", len(skin), "tris", len(tris), "eyes", 0 if eyes is None else len(eyes))
        ref = measure(skin, tris, eyes)
        ref["source"] = source
        ref["neutral_rule"] = rule
        refs[name] = ref

    doc = {
        "schema": "genny.reference-face-measurements.v1",
        "caveat": "Local, licence-unclear reference characters. Only aggregate measurements are "
                  "recorded here: no mesh, weight, texture or raw geometry is stored, in this "
                  "file or in the repository. Do not redistribute the references.",
        "method": {
            "coordinates": "+X character left, +Y up, +Z forward; landmarks relative to nasion in mm (up, forward).",
            "profile": "x=0 frontmost ray hit every 0.25 mm, 5-tap mean smoothing; landmarks by alternating "
                       "local extrema, menton at the steepest chin turn below pogonion.",
            "eyes": "eyeball vertex least-squares sphere vs skin front depth on a 0.25 mm grid; exposed cells = "
                    "palpebral fissure; IPD = distance between the two eyeball bounding-box centres.",
            "widths": "face/jaw widths = max horizontal extent in the stated vertical band anterior to "
                      "nasion.z - 40 mm (ears excluded). Alar and bridge widths = half-prominence width of "
                      "the horizontal section (baseline at x = +-30 mm, resp. +-20 mm). nose_width = widest "
                      "horizontal section whose surface is more than 5 mm in front of the +-30 mm cheek "
                      "baseline, over subnasale + 1..9 mm (the alar-wing span).",
            "not_measured": "trichion / upper third (hairline absent), bony orbital rim dimensions, nostril "
                            "aperture shape and soft-tissue thickness (no skin/CT layer).",
            "software": "Blender 5.2.0 LTS headless, --factory-startup --disable-autoexec",
        },
        "references": refs,
        "aggregate": aggregates(refs),
    }
    os.makedirs(os.path.dirname(os.path.abspath(ns.out)), exist_ok=True)
    with open(ns.out, "w") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print("wrote", ns.out)


if __name__ == "__main__":
    main()
