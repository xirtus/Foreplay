#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Fit the six scan-bearing reference faces with the full 170-number GNM
identity space and a dense numeric warp (fit-space part).

Run under Blender 5.2 LTS Python (it needs bpy only to read the .blend
references; numpy is used for the fitting):

    /Applications/Blender.app/Contents/MacOS/Blender --background \
      --factory-startup --disable-autoexec \
      --python scripts/people/fit_reference_faces.py -- \
      --refs-root "$HOME/Projects/persona/metahuman" \
      --out /tmp/face-fit.json

The final `.fpbody` values in docs/people/presets are produced by this script
plus the build-aware last pass: rebuild `BodyPreset::person(1)` with
`cargo run --release -p foreplay-people --example face_reference_fit`, read
the built rest skin, compare it with the reference surface and add a residual
to `face_warp` (Vicky and Nicole twice). That final pass is what the gate in
docs/people/reference-face-fits.md measures.

References are the user-authorised friend-made characters. Only numbers are
written here (coefficients and offsets). No mesh vertices are saved by this
script; the targets stay in memory or in a caller-provided cache npz.
"""
import argparse
import json
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

NAMES = ["vicky", "mandy", "nicole", "jason", "james", "halloween"]
LM = ["nasion", "glabella", "pronasale", "subnasale", "labrale_superius",
      "stomion", "labrale_inferius", "sublabiale", "pogonion", "menton"]
SEX = {"vicky": 0.0, "mandy": 0.0, "nicole": 0.0, "jason": 1.0,
       "james": 1.0, "halloween": 0.0}


# --------------------------------------------------------------- data reads
def read_basis(path):
    """FPPL0001: base vertices (metres) and triangle indices."""
    b = open(path, "rb").read()
    assert b[:8] == b"FPPL0001", b[:8]
    nv, nt, nuv, nj, kb, _ = struct.unpack_from("<6I", b, 8)
    base = np.frombuffer(b, "<f4", nv * 3, 32).reshape(-1, 3).astype(float)
    at = 32 + nv * 12 + kb * 4 + kb * nv * 6 + nj * 12 + kb * nj * 12 + nj * 28
    tris = np.frombuffer(b, "<u2", nt * 3, at).reshape(-1, 3).astype(int)
    return base, tris, nv, kb


def read_body_shapes(path):
    b = open(path, "rb").read()
    nv, nt, nuv, nj, kb, _ = struct.unpack_from("<6I", b, 8)
    o = 32 + nv * 12
    scale = np.frombuffer(b, "<f4", kb, o).copy(); o += kb * 4
    q = np.frombuffer(b, "<i2", kb * nv * 3, o).reshape(kb, nv, 3).astype(np.float32)
    return q * scale[:, None, None]


def read_face(path):
    b = open(path, "rb").read()
    assert b[:8] == b"FPGF0002"
    n, nid, ng, ne = struct.unpack_from("<IIII", b, 8)
    assert (nid, ng, ne) == (170, 8, 21), (nid, ng, ne)
    o = 24
    index = np.frombuffer(b, "<u4", n, o).astype(int); o += n * 4
    origin = np.frombuffer(b, "<f4", 170, o).copy(); o += 170 * 4
    averages = np.frombuffer(b, "<f4", ng * 170, o).reshape(ng, 170).copy(); o += ng * 170 * 4
    spread = np.frombuffer(b, "<f4", 170, o).copy(); o += 170 * 4
    _weight = np.frombuffer(b, "<f4", 170, o); o += 170 * 4
    o += 4  # average bmi
    scale = np.frombuffer(b, "<f4", 170, o).copy(); o += 170 * 4
    q = np.frombuffer(b, "<i2", 170 * n * 3, o).reshape(170, n, 3).astype(np.float32)
    return dict(index=index, origin=origin, averages=averages, spread=spread,
                shapes=q * scale[:, None, None])


# ------------------------------------------------------------- target loaders
def read_glb(path, want):
    """Read named GLB meshes (Halloween). Returns {mesh name: (verts, tris)}."""
    raw = open(path, "rb").read()
    magic, _, total = struct.unpack("<4sII", raw[:12]); assert magic == b"glTF"
    off, chunks = 12, []
    while off < total:
        ln, _typ = struct.unpack("<I4s", raw[off:off + 8])
        chunks.append(raw[off + 8:off + 8 + ln]); off += 8 + ln
    j, binary = json.loads(chunks[0]), chunks[1]

    def acc(i):
        a = j["accessors"][i]; bv = j["bufferViews"][a["bufferView"]]
        dt = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", ncomp * np.dtype(dt).itemsize)
        return np.stack([np.frombuffer(binary, dtype=np.dtype(dt), count=ncomp,
                                       offset=start + i * stride) for i in range(a["count"])])
    out = {}
    for m in j["meshes"]:
        if m["name"] in want:
            pr = m["primitives"][0]
            out[m["name"]] = (acc(pr["attributes"]["POSITION"]).astype(np.float64),
                              acc(pr["indices"]).reshape(-1, 3).astype(np.int64))
    return out


def load_targets(root):
    import measure_reference_faces as mrf
    out = {}
    blends = {n.lower(): (rel, obj, eyes) for n, rel, obj, eyes in mrf.BLENDS
              if n.lower() != "tina"}
    for name in NAMES:
        if name == "halloween":
            h = read_glb(os.path.join(root, "Halloween", "Halloween.glb"),
                         {"Head 0", "Head 3", "Head 4"})
            v, t = h["Head 0"]
            eyes = np.concatenate([h["Head 3"][0], h["Head 4"][0]])
        else:
            rel, obj, eye_names = blends[name]
            v, t, eyes = mrf.load_reference_blend(os.path.join(root, rel), obj, eye_names)
        out[name] = (v, t, eyes)
    return out


# --------------------------------------------------------------- fitting bits
def align(cp, rp):
    """2D similarity (scale + translation) from candidate landmark pairs."""
    pc, qc = cp.mean(0), rp.mean(0)
    s = float(((cp - pc) * (rp - qc)).sum() / ((cp - pc) ** 2).sum())
    return s, qc - s * pc


def apply_align(P, s, t):
    Q = P * s
    Q[:, 1] += t[0]
    Q[:, 2] += t[1]
    return Q


def closest(p, a, b, c):
    """Barycentric weights of the closest point of triangle abc to p."""
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    dot = lambda x, y: (x * y).sum(-1)
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    w = np.stack([va, vb, vc], -1) / (va + vb + vc + 1e-30)[..., None]
    o = np.zeros_like(d1)
    def put(m, *x): w[m] = np.stack(x, -1)[m]
    t = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30); put((va <= 0) & (d4 >= d3) & (d5 >= d6), o, 1 - t, t)
    t = d2 / (d2 - d6 + 1e-30); put((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t, o, t)
    t = d1 / (d1 - d3 + 1e-30); put((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t, t, o)
    put((d6 >= 0) & (d5 <= d6), o, o, o + 1); put((d3 >= 0) & (d4 <= d3), o, o + 1, o)
    put((d1 <= 0) & (d2 <= 0), o + 1, o, o)
    return w


def incident(rt, nv, cap=12):
    inc = np.full((nv, cap), -1, np.int32); cnt = np.zeros(nv, np.int32)
    for ti, (a, b, c) in enumerate(rt):
        for v in (a, b, c):
            if cnt[v] < cap: inc[v, cnt[v]] = ti; cnt[v] += 1
    return inc


def project(Q, v, tris, inc, k=4):
    """Closest point on the target surface: k nearest vertices' incident triangles."""
    N = len(Q); T2 = (v * v).sum(1); nn = np.empty((N, k), np.int32)
    for a in range(0, N, 256):
        q = Q[a:a + 256]
        D = (q * q).sum(1)[:, None] + T2[None, :] - 2 * q @ v.T
        nn[a:a + 256] = np.argpartition(D, k - 1, axis=1)[:, :k]
    tc = inc[nn].reshape(N, k * 12); valid = tc >= 0
    tri = v[tris[np.maximum(tc, 0)]]
    w = closest(Q[:, None, :], tri[:, :, 0], tri[:, :, 1], tri[:, :, 2])
    qq = np.einsum("nkf,nkfd->nkd", w, tri)
    dd = np.linalg.norm(qq - Q[:, None, :], axis=2); dd[~valid] = 1e9
    bi = dd.argmin(1)
    return qq[np.arange(N), bi], dd[np.arange(N), bi]


def gnm_fit(name, rv, rt, rp, base, tris, F):
    """Dense ICP for the 170 GNM identity numbers; returns d = c - origin, s, t."""
    import measure_reference_faces as mrf
    c0 = F["averages"][:4].mean(0) if SEX[name] < 0.5 else F["averages"][4:].mean(0)
    d = c0 - F["origin"]
    idx = F["index"]; S = F["shapes"]
    v = base.copy(); v[idx] += np.einsum("k,kic->ic", d, S)
    cl = mrf.find_landmarks(v, tris)
    if cl is None: raise SystemExit("initial GNM face has no face profile: " + name)
    cp = np.array([cl[k] for k in LM]); s, t = align(cp, rp)
    T = rv[rv[:, 1] > rp[LM.index("menton"), 0] - 0.035]; T2 = (T * T).sum(1)
    cm = (v[idx, 1] > cl["menton"][0] - 0.035) & (v[idx, 2] > cl["nasion"][1] - 0.135)
    iu = idx[cm]; Sc = S[:, cm, :]; G = np.einsum("kic,jic->kj", Sc, Sc)
    for _ in range(40):
        P = base[iu] + np.einsum("k,kic->ic", d, Sc); Q = apply_align(P, s, t)
        nn = np.empty(len(Q), int); nd = np.empty(len(Q))
        for a in range(0, len(Q), 512):
            q = Q[a:a + 512]; D = (q * q).sum(1)[:, None] + T2[None, :] - 2 * q @ T.T
            nn[a:a + 512] = D.argmin(1); nd[a:a + 512] = np.sqrt(np.maximum(D.min(1), 0))
        good = (nd < np.quantile(nd, 0.92)) & (nd < 0.05)
        b = s * np.einsum("kic,ic->k", Sc[:, good, :], (T[nn] - Q)[good])
        dd = np.linalg.solve(s * s * G + 1e-5 * np.eye(170), b)
        # accept only if the trimmed dense objective improves (85 % nearest)
        def objective(dd2):
            vv = base.copy(); vv[idx] += np.einsum("k,kic->ic", dd2, S)
            lm = mrf.find_landmarks(vv, tris)
            if lm is None: return None, s, t
            c2 = np.array([lm[k] for k in LM]); s2, t2 = align(c2, rp)
            Q2 = apply_align(base[iu] + np.einsum("k,kic->ic", dd2, Sc), s2, t2)
            de = np.sqrt(np.maximum((Q2 * Q2).sum(1)[:, None] + T2[None, :] - 2 * Q2 @ T.T, 0)).min(1)
            return float(np.sqrt((np.sort(de)[:int(.85 * len(de))] ** 2).mean())), s2, t2
        cur, s, t = objective(d)
        ok = False
        for alpha in (1.0, .5, .25, .125, .0625, .03125):
            o, s2, t2 = objective(d + alpha * dd)
            if o is not None and o < cur: d = d + alpha * dd; s, t = s2, t2; ok = True; break
        if not ok or np.linalg.norm(alpha * dd) < 0.01: break
    return d, s, t


def dense_warp(name, d, s, t, rv, rt, rp, base, tris, F):
    """Residual projection warp (metres, identity index): replaces c by c+warp."""
    import measure_reference_faces as mrf
    idx = F["index"]; S = F["shapes"]
    v = base.copy(); v[idx] += np.einsum("k,kic->ic", d, S)
    cl = mrf.find_landmarks(v, tris); cp = np.array([cl[k] for k in LM]); s, t = align(cp, rp)
    rtc = rt[(rv[rt][:, :, 1] > rp[LM.index("menton"), 0] - 0.035).all(1)]
    inc = incident(rtc, len(rv))
    Q = apply_align(v[idx], s, t)
    bc, bd = project(Q, rv, rtc, inc)
    W = (bc - Q) / s; W[bd > 0.05] = 0
    for _ in range(3):
        vv = base.copy(); vv[idx] += np.einsum("k,kic->ic", d, S) + W
        lm = mrf.find_landmarks(vv, tris)
        if lm is None: break
        c2 = np.array([lm[k] for k in LM]); s2, t2 = align(c2, rp)
        Q2 = apply_align(vv[idx], s2, t2)
        bc2, bd2 = project(Q2, rv, rtc, inc)
        W2 = W.copy(); m = bd2 < 0.03; W2[m] += (bc2 - Q2)[m] / s2
        vv2 = base.copy(); vv2[idx] += np.einsum("k,kic->ic", d, S) + W2
        if mrf.find_landmarks(vv2, tris) is None: break
        W = W2
    return W


def read_preset(path):
    txt = open(path).read()
    scan = np.array([float(x) for x in re.search(r"^scan = (.*)$", txt, re.M).group(1).split(",")])
    return scan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--refs-root", default=os.path.expanduser("~/Projects/persona/metahuman"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/people/reference-face-fits.fit.json"))
    ap.add_argument("--only", default="")
    ns = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    base, tris, nv, kb = read_basis(os.path.join(ROOT, "crates/foreplay-people/data/mhr_people.fpb"))
    BS = read_body_shapes(os.path.join(ROOT, "crates/foreplay-people/data/mhr_people.fpb"))
    F = read_face(os.path.join(ROOT, "crates/foreplay-people/data/gnm_face.fpgf"))
    import measure_reference_faces as mrf
    tg = load_targets(ns.refs_root)
    out = {}
    for name in ([x for x in ns.only.split(",") if x] or NAMES):
        rv, rt, _eyes = tg[name]
        rp = np.array([mrf.find_landmarks(rv, rt)[k] for k in LM])
        scan = read_preset(os.path.join(ROOT, "docs/people/presets/" +
                                        ("vicky" if name == "vicky" else name) + ".fpbody"))
        # The fit is on top of the preset's body scan (it moves the face!).  Add
        # it to the candidate every time; here it is folded into the baseline.
        d, s, t = gnm_fit(name, rv, rt, rp, base, tris, F)
        W = dense_warp(name, d, s, t, rv, rt, rp, base, tris, F)
        out[name] = {"d": d.tolist(), "warp": W.tolist(), "s": s, "t": t.tolist()}
        print(name, "fit done", flush=True)
    os.makedirs(os.path.dirname(ns.out), exist_ok=True)
    json.dump({"schema": "genny.reference-face-fits.fit-space/v1", "references": out},
              open(ns.out, "w"), indent=1)
    print("wrote", ns.out)


if __name__ == "__main__":
    main()
