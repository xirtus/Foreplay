#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Read-only MHR v1.2.2 identity parity + City Crowds reach probe.

This is the executed form of the first step in
docs/persona/research/anatomy-research.md. It does four things:

1. Maps the 18,439 MHR LOD1 vertices to the 19,455 UV-split vertices of the
   cooked MHR Full Body Starter GLB (1003 duplicate-position clusters, 1016
   extra copies; the correspondence is checked bijective).
2. Confirms the starter's 20 "Body - MHR body NN" morph targets are the
   official LOD1 shape_vectors[0..19] after the 100x npz->GLB unit factor.
3. Least-squares fits the 20 body identity coefficients plus the 68 MHR
   skeleton parameters (bounded by the release parameter limits) to the six
   City Crowds reference measurement vectors, using a documented plane-cut
   measurement operator on the MHR rest mesh/skeleton.
4. Writes a small, derived-numbers-only JSON receipt and prints the
   pass/fail against the >= 5/6 and <= 2 cm gates.

No asset bytes are written into the repository. The official MHR archives
are read from the paths supplied on the command line (defaults read from the
environment / temporary downloads) and their SHA-256 digests are checked
against the v1.2.2 release before use. The LOD1 npz is extracted into a
temporary directory (about 700 MB) and removed on exit.

Dependencies: numpy, scipy (authoring-side only). Tested with Python 3.13,
numpy 2.x and scipy 1.18.

Typical run:

    FOREPLAY_PERSONA_MHR_STARTER="$HOME/Projects/persona/Persona-Native-Starter/MHR Full Body Starter.glb" \
    python3 scripts/probe_persona_mhr_identity_v122.py \
        --mhr-common-zip /tmp/mhr-common.zip \
        --mhr-lod1-zip /tmp/mhr-lod1.zip

The two zips are the release assets mhr-assets-v1-common.zip and
mhr-assets-v1-lod1.zip from
https://github.com/facebookresearch/MHR/releases/tag/v1.2.2 (Apache-2.0).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/facebookresearch/MHR/releases/tag/v1.2.2"
DEFAULT_STARTER = Path.home() / "Projects" / "persona" / "Persona-Native-Starter" / "MHR Full Body Starter.glb"
DEFAULT_LADDER = ROOT / "docs" / "persona" / "city-crowd-body-shape-ladder.json"
DEFAULT_OUT = ROOT / "docs" / "persona" / "research" / "mhr-identity-parity-probe.json"

# Verified against the release API / release asset digests on 2026-12-20.
EXPECTED_ZIPS = {
    "mhr-assets-v1-common.zip": {
        "sha256": "e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724",
        "bytes": 241332,
    },
    "mhr-assets-v1-lod1.zip": {
        "sha256": "2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e",
        "bytes": 24270756,
    },
}

# City Crowds comparison preset order (docs/persona/city-crowd-body-shape-ladder-comparison.json).
TIER_ORDER = [
    ("male_under", "Male/UnderWeight"),
    ("male_normal", "Male/NormalWeight"),
    ("male_over", "Male/OverWeight"),
    ("female_under", "Female/UnderWeight"),
    ("female_normal", "Female/NormalWeight"),
    ("female_over", "Female/OverWeight"),
]

MEASURE_ORDER = [
    "stature",
    "chest_girth",
    "waist_girth",
    "hip_girth",
    "shoulder_joint_span",
    "upper_arm_length",
    "lower_arm_length",
]

# The identity coefficients are documented as ~zero-mean unit variance; the
# README quotes a typical range of -3..3. Skeleton limits come from rig.npz.
IDENTITY_BOUNDS = (-3.0, 3.0)
FIT_THRESHOLD_CM = 2.0
FIT_REQUIRED_TIERS = 5
PRIOR_WEIGHT = 0.05
MAX_NFEV = 60
DIFF_STEP = 1e-5
IDENTITY_EQUAL_THRESHOLD_M = 1e-6
MAP_POSITION_THRESHOLD_M = 1e-5

ARM_TOKENS = ("uparm", "lowarm", "wrist", "thumb", "index", "middle", "ring", "pinky", "hand")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Minimal GLB reader (JSON chunk + binary chunk; sparse morph accessors)
# --------------------------------------------------------------------------


class Glb:
    _CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    _NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def __init__(self, path: Path):
        raw = path.read_bytes()
        magic, version, length = struct.unpack_from("<4sII", raw, 0)
        if magic != b"glTF":
            raise ValueError(f"{path} is not a GLB")
        off = 12
        js = None
        binary = None
        while off < length:
            clen, ctype = struct.unpack_from("<II", raw, off)
            off += 8
            chunk = raw[off : off + clen]
            off += clen
            if ctype == 0x4E4F534A:  # JSON
                js = json.loads(chunk)
            elif ctype == 0x004E4942:  # BIN
                binary = chunk
        if js is None or binary is None:
            raise ValueError(f"{path}: missing GLB JSON/BIN chunk")
        self.js = js
        self.binary = binary
        self.accessors = js["accessors"]
        self.views = js["bufferViews"]

    def _view(self, view_index: int, count: int, ncomp: int, dtype):
        bv = self.views[view_index]
        start = bv.get("byteOffset", 0)
        stride = bv.get("byteStride") or ncomp * np.dtype(dtype).itemsize
        itemsize = ncomp * np.dtype(dtype).itemsize
        if stride == itemsize:
            arr = np.frombuffer(self.binary, dtype=dtype, count=count * ncomp, offset=start)
            return (arr.reshape(count, ncomp) if ncomp > 1 else arr).copy()
        out = np.empty((count, ncomp), dtype=dtype)
        for i in range(count):
            out[i] = np.frombuffer(self.binary, dtype=dtype, count=ncomp, offset=start + i * stride)
        return out

    def read_accessor(self, index: int) -> np.ndarray:
        a = self.accessors[index]
        dtype = np.dtype(self._CT[a["componentType"]])
        ncomp = self._NC[a["type"]]
        count = a["count"]
        if "bufferView" in a:
            base = self._view(a["bufferView"], count, ncomp, dtype)
        else:
            base = np.zeros((count, ncomp), dtype=dtype)
        if "sparse" in a:
            sp = a["sparse"]
            n = sp["count"]
            ib = sp["indices"]
            ibv = self.views[ib["bufferView"]]
            ioff = ibv.get("byteOffset", 0) + ib.get("byteOffset", 0)
            idx = np.frombuffer(
                self.binary,
                dtype=np.dtype(self._CT[ib["componentType"]]),
                count=n,
                offset=ioff,
            )
            vb = sp["values"]
            vbv = self.views[vb["bufferView"]]
            voff = vbv.get("byteOffset", 0) + vb.get("byteOffset", 0)
            vals = np.frombuffer(self.binary, dtype=dtype, count=n * ncomp, offset=voff).reshape(n, ncomp)
            base[idx] = vals
        return base


# --------------------------------------------------------------------------
# numpy port of the MHR v1.2.2 rest-pose evaluator
# (parameter transform -> FK -> linear blend skinning; see mhr/_torch_rig.py)
# --------------------------------------------------------------------------


def _qmul(a, b):
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        axis=-1,
    )


def _rotate(q, v):
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    axis, w = q[..., :3], q[..., 3:4]
    c = np.cross(axis, v)
    return v + 2.0 * (w * c + np.cross(axis, c))


def _euler_xyz_to_quat(e):
    roll, pitch, yaw = e[..., 0], e[..., 1], e[..., 2]
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    return np.stack(
        (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ),
        axis=-1,
    )


def _state_mul(a, b):
    at, aq, as_ = a[..., :3], a[..., 3:7], a[..., 7:8]
    bt, bq, bs = b[..., :3], b[..., 3:7], b[..., 7:8]
    return np.concatenate((at + as_ * _rotate(aq, bt), _qmul(aq, bq), as_ * bs), axis=-1)


def _transform_points(state, pts):
    return state[..., :3] + _rotate(state[..., 3:7], state[..., 7:8] * pts)


class MhrEval:
    """Rest-pose MHR evaluator in float64; units of the npz assets (cm)."""

    def __init__(self, rig_path: Path, lod_path: Path):
        r = np.load(rig_path, allow_pickle=False)
        l = np.load(lod_path, allow_pickle=False)
        self.rig = {k: r[k] for k in r.files}
        self.lod = {k: l[k] for k in l.files}
        self.joint_names = [str(x) for x in self.rig["joint_names"]]
        self.param_names = [str(x) for x in self.rig["parameter_names"]]
        self.offsets = self.rig["joint_offsets"].astype(np.float64)
        self.prerot = self.rig["joint_prerotations"].astype(np.float64)
        self.fk_indices = self.rig["fk_indices"]
        self.fk_sizes = self.rig["fk_sizes"]
        self.param_transform = self.rig["parameter_transform"].astype(np.float64)
        self.ibp = self.rig["inverse_bind_pose"].astype(np.float64)
        self.skin_idx = self.lod["skin_indices"].astype(np.int64)
        self.skin_w = self.lod["skin_weights"].astype(np.float64)
        self.base = self.lod["base_shape"].astype(np.float64)
        self.shape_vectors = self.lod["shape_vectors"].astype(np.float64)
        self.faces = self.lod["faces"]

    def skeleton_state(self, skeleton68=None, pose136=None):
        x = np.zeros(self.param_transform.shape[1], dtype=np.float64)
        if pose136 is not None:
            x[0:136] = pose136
        if skeleton68 is not None:
            x[136:204] = skeleton68
        jp = (self.param_transform @ x).reshape(127, 7)
        local = np.concatenate(
            (
                jp[:, :3] + self.offsets,
                _qmul(self.prerot, _euler_xyz_to_quat(jp[:, 3:6])),
                np.exp(np.log(2.0) * jp[:, 6:7]),
            ),
            axis=-1,
        )
        res = local.copy()
        pos = 0
        for s in self.fk_sizes:
            idx = self.fk_indices[:, pos : pos + int(s)]
            pos += int(s)
            child, parent = idx[0], idx[1]
            res[child] = _state_mul(res[parent], res[child])
        return res

    def rest_vertices(self, identity20=None):
        v = self.base.copy()
        if identity20 is not None:
            v = v + np.einsum("nvd,n->vd", self.shape_vectors[:20], np.asarray(identity20))
        return v

    def skin(self, skel_state, rest):
        # LBS: joint_state = global_state * inverse_bind_pose, then blend.
        js = _state_mul(skel_state, self.ibp)
        out = np.zeros_like(rest)
        for k in range(self.skin_w.shape[1]):
            w = self.skin_w[:, k]
            m = w > 1e-5
            if not m.any():
                continue
            idx = self.skin_idx[m, k]
            out[m] += w[m, None] * _transform_points(js[idx], rest[m])
        return out

    def vertices(self, identity20=None, skeleton68=None):
        rest = self.rest_vertices(identity20)
        st = self.skeleton_state(skeleton68)
        return self.skin(st, rest), st


# --------------------------------------------------------------------------
# Measurement operator (documented in the probe report section 3)
# --------------------------------------------------------------------------


def convex_hull_perimeter(points_xz: np.ndarray) -> float:
    pts = np.unique(points_xz, axis=0)
    if len(pts) < 3:
        return 0.0
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    d = np.diff(np.vstack([hull, hull[0]]), axis=0)
    return float(np.sqrt((d * d).sum(1)).sum())


def slice_hull_perimeter(verts_m: np.ndarray, faces: np.ndarray, y_m: float, keep_face: np.ndarray):
    """x-z convex hull perimeter of the mesh cross-section at height y_m.

    Intersects mesh edges crossing the plane and returns (perimeter, samples).
    """
    tri = verts_m[faces]
    m = keep_face
    ys = tri[m, :, 1]
    xs = tri[m, :, 0]
    zs = tri[m, :, 2]
    parts = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        ya, yb = ys[:, a], ys[:, b]
        cross = ((ya - y_m) * (yb - y_m)) < 0
        if not cross.any():
            continue
        t = (y_m - ya[cross]) / (yb[cross] - ya[cross])
        x = xs[cross, a] + t * (xs[cross, b] - xs[cross, a])
        z = zs[cross, a] + t * (zs[cross, b] - zs[cross, a])
        parts.append(np.stack([x, z], axis=1))
    if not parts:
        return 0.0, 0
    pts = np.vstack(parts)
    return convex_hull_perimeter(pts), int(len(pts))


def arm_vertex_mask(joint_names, skin_idx, skin_w) -> np.ndarray:
    names = np.asarray(joint_names)
    dom = skin_idx[np.arange(skin_idx.shape[0]), skin_w.argmax(1)]
    return np.array([any(tok in names[i] for tok in ARM_TOKENS) for i in dom], dtype=bool)


class TierMeasurer:
    """Measurements for one City Crowds tier.

    Slices use the tier's published absolute plane heights (m). The pose is
    the MHR rest pose; arm-dominant triangles are removed from the slice hull.
    """

    def __init__(self, m: MhrEval, tier: dict):
        self.m = m
        self.tier = tier
        self.face_keep = ~arm_vertex_mask(m.joint_names, m.skin_idx, m.skin_w)[m.faces].any(1)
        n = m.joint_names
        self.i_up_l, self.i_up_r = n.index("l_uparm"), n.index("r_uparm")
        self.i_low_l, self.i_low_r = n.index("l_lowarm"), n.index("r_lowarm")
        self.i_wr_l, self.i_wr_r = n.index("l_wrist"), n.index("r_wrist")
        self.target = np.array(
            [
                tier["estimated_stature_cm"],
                tier["slices"]["chest"]["perimeter_m"] * 100.0,
                tier["slices"]["waist"]["perimeter_m"] * 100.0,
                tier["slices"]["hip"]["perimeter_m"] * 100.0,
                tier["landmarks_m"]["shoulder_joint_span"] * 100.0,
                tier["landmarks_m"]["upperarm_len"] * 100.0,
                tier["landmarks_m"]["lowerarm_len"] * 100.0,
            ],
            dtype=np.float64,
        )

    def measure(self, identity20, skeleton68) -> np.ndarray:
        v, st = self.m.vertices(identity20, skeleton68)
        v = v * 0.01  # cm -> m
        st = st * 0.01
        out = [float(v[:, 1].max() - v[:, 1].min()) * 100.0]
        for nm in ("chest", "waist", "hip"):
            per, _ = slice_hull_perimeter(v, self.m.faces, self.tier["slices"][nm]["y_m"], self.face_keep)
            out.append(per * 100.0)
        J = st[:, :3]
        out.append(float(np.linalg.norm(J[self.i_up_l] - J[self.i_up_r]) * 100.0))
        out.append(
            float(
                0.5
                * (
                    np.linalg.norm(J[self.i_up_l] - J[self.i_low_l])
                    + np.linalg.norm(J[self.i_up_r] - J[self.i_low_r])
                )
                * 100.0
            )
        )
        out.append(
            float(
                0.5
                * (
                    np.linalg.norm(J[self.i_low_l] - J[self.i_wr_l])
                    + np.linalg.norm(J[self.i_low_r] - J[self.i_wr_r])
                )
                * 100.0
            )
        )
        return np.array(out, dtype=np.float64)


def parameter_limits(m: MhrEval):
    d = {}
    for i, a, b in zip(m.rig["limit_parameter_index"], m.rig["limit_min"], m.rig["limit_max"]):
        d[int(i)] = (float(a), float(b))
    return d


def make_bounds(m: MhrEval):
    """88-vector bounds: identity20 [-3,3], skeleton68 = release limits."""
    lim = parameter_limits(m)
    lb = np.zeros(88)
    ub = np.zeros(88)
    lb[:20], ub[:20] = IDENTITY_BOUNDS
    for j in range(68):
        a, b = lim.get(136 + j, (0.0, 0.0))
        lb[20 + j], ub[20 + j] = a, b
    return lb, ub


def solve_tier(m: MhrEval, tier: dict, max_nfev: int = MAX_NFEV, prior: float = PRIOR_WEIGHT,
               bounds_override: dict | None = None, x0_full: np.ndarray | None = None):
    """Bounded least squares of the 7-vector residual; weak prior x.

    bounds_override maps skeleton parameter name -> (min,max) (for the one
    counterfactual experiment). Returns a result dict.
    """
    from scipy.optimize import least_squares

    tm = TierMeasurer(m, tier)
    target = tm.target
    lb, ub = make_bounds(m)
    if bounds_override:
        for name, (lo, hi) in bounds_override.items():
            j = m.param_names.index(name) - 136
            lb[20 + j], ub[20 + j] = lo, hi
    free = ub > lb
    free_i = np.where(free)[0]

    def full(xf):
        x = np.zeros(88)
        x[free_i] = xf
        return x

    x0 = np.zeros(free_i.size)
    if x0_full is not None:
        x0 = np.asarray(x0_full, dtype=np.float64)[free_i].copy()
        x0 = np.minimum(np.maximum(x0, lb[free_i]), ub[free_i])

    def fun(xf):
        x = full(xf)
        z = tm.measure(x[:20], x[20:]) - target
        return np.concatenate([z, prior * xf])

    t0 = time.time()
    res = least_squares(
        fun,
        x0,
        bounds=(lb[free_i], ub[free_i]),
        x_scale="jac",
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        diff_step=DIFF_STEP,
    )
    elapsed = time.time() - t0
    x = full(res.x)
    z = tm.measure(x[:20], x[20:]) - target
    at_limit = []
    for j in range(68):
        val = float(x[20 + j])
        if abs(val - float(lb[20 + j])) <= 1e-7 and lb[20 + j] < ub[20 + j]:
            at_limit.append({"name": m.param_names[136 + j], "bound": "min", "value": round(val, 4)})
        elif abs(val - float(ub[20 + j])) <= 1e-7 and lb[20 + j] < ub[20 + j]:
            at_limit.append({"name": m.param_names[136 + j], "bound": "max", "value": round(val, 4)})
    return {
        "tm": tm,
        "x": x,
        "residual": z,
        "nfev": int(res.nfev),
        "elapsed": elapsed,
        "at_limit": at_limit,
        "status": int(res.status),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--starter", type=Path,
                    default=Path(os.environ.get("FOREPLAY_PERSONA_MHR_STARTER", str(DEFAULT_STARTER))))
    ap.add_argument("--mhr-common-zip", type=Path,
                    default=Path(os.environ.get("FOREPLAY_MHR_COMMON_ZIP", "/tmp/mhr-common.zip")))
    ap.add_argument("--mhr-lod1-zip", type=Path,
                    default=Path(os.environ.get("FOREPLAY_MHR_LOD1_ZIP", "/tmp/mhr-lod1.zip")))
    ap.add_argument("--ladder", type=Path, default=DEFAULT_LADDER)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-nfev", type=int, default=MAX_NFEV)
    ap.add_argument("--skip-relaxed", action="store_true", help="skip the female-under shoulder-limit counterfactual")
    args = ap.parse_args(argv)

    t_start = time.time()
    for p in (args.starter, args.mhr_common_zip, args.mhr_lod1_zip, args.ladder):
        if not p.is_file():
            print(f"missing required input: {p}", file=sys.stderr)
            return 2

    for label, path in (("common", args.mhr_common_zip), ("lod1", args.mhr_lod1_zip)):
        name = ("mhr-assets-v1-common.zip" if label == "common" else "mhr-assets-v1-lod1.zip")
        want = EXPECTED_ZIPS[name]
        got_sha = sha256_file(path)
        got_bytes = path.stat().st_size
        if got_sha != want["sha256"] or got_bytes != want["bytes"]:
            print(f"digest mismatch for {path}: got {got_sha} / {got_bytes}; want {want}", file=sys.stderr)
            return 2
        print(f"{label}: sha256 {got_sha} ({got_bytes} bytes) OK")

    starter_sha = sha256_file(args.starter)
    ladder_sha = sha256_file(args.ladder)
    ladder = json.loads(args.ladder.read_text())
    if ladder.get("schema") != "city-crowd-body-shape-ladder/1":
        print(f"unexpected ladder schema: {ladder.get('schema')}", file=sys.stderr)
        return 2

    g = Glb(args.starter)
    prim = g.js["meshes"][0]["primitives"][0]
    names = g.js["meshes"][0]["extras"]["targetNames"]
    if names[:20] != [f"Body - MHR body {i + 1:02d}" for i in range(20)]:
        print("unexpected starter morph names", file=sys.stderr)
        return 2
    pos = g.read_accessor(prim["attributes"]["POSITION"]).astype(np.float64)
    targets = [g.read_accessor(prim["targets"][i]["POSITION"]).astype(np.float64) for i in range(20)]

    with tempfile.TemporaryDirectory(prefix="foreplay-mhr-identity-probe-") as td:
        td = Path(td)
        with zipfile.ZipFile(args.mhr_common_zip) as z:
            z.extract("rig.npz", td)
        with zipfile.ZipFile(args.mhr_lod1_zip) as z:
            print("extracting lod1.npz (~692 MB) to temporary directory ...")
            z.extract("lod1.npz", td)
        rig_path = td / "rig.npz"
        lod_path = td / "lod1.npz"
        rig_sha = sha256_file(rig_path)
        lod_sha = sha256_file(lod_path)
        m = MhrEval(rig_path, lod_path)

        # ---- vertex map -------------------------------------------------
        base = m.base * 0.01
        if base.shape != (18439, 3) or pos.shape != (19455, 3):
            print(f"unexpected vertex counts: base {base.shape}, glb {pos.shape}", file=sys.stderr)
            return 2
        key_scale = 1e5
        k_glb = np.round(pos * key_scale).astype(np.int64)
        k_base = np.round(base * key_scale).astype(np.int64)
        ukey, inv, counts = np.unique(k_glb, axis=0, return_inverse=True, return_counts=True)
        first = np.zeros(len(ukey), dtype=np.int64)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        base_lookup = {tuple(x): i for i, x in enumerate(k_base)}
        match = np.array([base_lookup.get(tuple(x), -1) for x in ukey], dtype=np.int64)
        unmatched = np.where(match < 0)[0]
        for ii in unmatched:
            d2 = ((base - pos[first[ii]]) ** 2).sum(1)
            match[ii] = int(d2.argmin())
        if len(set(match.tolist())) != len(ukey) or len(ukey) != 18439:
            print("vertex map is not a bijection to the 18,439 LOD1 vertices", file=sys.stderr)
            return 2
        src_of_glb = match[inv]
        map_err = float(np.abs(base[match][inv] - pos).max())

        # ---- identity parity --------------------------------------------
        per_err = []
        per_rel = []
        for i in range(20):
            a = targets[i]
            b = m.shape_vectors[i][src_of_glb] * 0.01
            e = float(np.abs(a - b).max())
            per_err.append(e)
            per_rel.append(e / max(float(np.abs(a).max()), 1e-30))
        id_max = max(per_err)
        id_pass = id_max <= IDENTITY_EQUAL_THRESHOLD_M

        # ---- neutral evaluator check ------------------------------------
        v0, _ = m.vertices()
        neutral_cm = float(np.abs(v0 - m.base).max())
        neutral_m = neutral_cm * 0.01

        # ---- fits --------------------------------------------------------
        tiers_out = []
        for key, label in TIER_ORDER:
            tier = ladder["tiers"][label]
            r = solve_tier(m, tier, max_nfev=args.max_nfev)
            z = r["residual"]
            measured_fit = r["tm"].target + z
            measured_neutral = r["tm"].measure(np.zeros(20), np.zeros(68))
            rec = {
                "key": key,
                "label": label,
                "target_cm": [float(x) for x in r["tm"].target],
                "measured_neutral_cm": [float(x) for x in measured_neutral],
                "measured_fit_cm": [float(x) for x in measured_fit],
                "residual_cm": [round(float(x), 4) for x in z],
                "max_abs_residual_cm": round(float(np.abs(z).max()), 4),
                "pass": bool(np.abs(z).max() <= FIT_THRESHOLD_CM),
                "identity20": [round(float(x), 6) for x in r["x"][:20]],
                "skeleton": {
                    m.param_names[136 + j]: round(float(r["x"][20 + j]), 6)
                    for j in range(68)
                    if abs(r["x"][20 + j]) > 1e-5
                },
                "skeleton_at_limit": r["at_limit"],
                "nfev": r["nfev"],
                "elapsed_s": round(r["elapsed"], 1),
            }
            tiers_out.append(rec)
            print(f"{key:14s} max {rec['max_abs_residual_cm']:.3f} cm  residual {rec['residual_cm']}  pass={rec['pass']}")

        pass_count = sum(1 for t in tiers_out if t["pass"])
        failing = [t["label"] for t in tiers_out if not t["pass"]]

        # ---- failure analysis: what is binding / what is missing ---------
        failure = None
        if failing:
            tend = max((t for t in tiers_out if not t["pass"]), key=lambda t: t["max_abs_residual_cm"])
            tier = ladder["tiers"][tend["label"]]
            z = np.array(tend["residual_cm"])
            worst_i = int(np.argmax(np.abs(z)))
            worst_name = MEASURE_ORDER[worst_i]
            # zero-parameter sensitivity of the worst measure across all 88 variables
            tm0 = TierMeasurer(m, tier)
            z0 = tm0.measure(np.zeros(20), np.zeros(68))
            sens = []
            eps = 1e-4
            for i in range(20):
                x = np.zeros(20); x[i] = eps
                d = (tm0.measure(x, np.zeros(68)) - z0)[worst_i] / eps
                if abs(d) > 1e-4:
                    sens.append({"name": f"identity[{i}]", "d_cm_per_unit": round(float(d), 4)})
            for j in range(68):
                s = np.zeros(68); s[j] = eps
                d = (tm0.measure(np.zeros(20), s) - z0)[worst_i] / eps
                if abs(d) > 1e-4:
                    sens.append({"name": m.param_names[136 + j], "d_cm_per_unit": round(float(d), 4)})
            sens.sort(key=lambda x: -abs(x["d_cm_per_unit"]))
            at_limit_names = {x["name"]: x for x in tend["skeleton_at_limit"]}
            binding = next((x for x in sens if x["name"] in at_limit_names), sens[0] if sens else None)
            failure = {
                "tier": tend["label"],
                "residual_measure": worst_name,
                "residual_cm": round(float(z[worst_i]), 4),
                "binding_param": binding["name"] if binding else None,
                "binding_value": round(float(tend["skeleton"].get(binding["name"], 0.0)), 4) if binding else None,
                "binding_bound": at_limit_names.get(binding["name"], {}).get("bound") if binding else None,
                "residual_measure_sensitivity_at_zero": sens,
            }
            if not args.skip_relaxed and worst_name == "shoulder_joint_span":
                x0 = np.zeros(88)
                x0[:20] = tend["identity20"]
                for j in range(68):
                    nm = m.param_names[136 + j]
                    if nm in tend["skeleton"]:
                        x0[20 + j] = tend["skeleton"][nm]
                rr = solve_tier(
                    m,
                    tier,
                    max_nfev=30,
                    bounds_override={"scale_shoulder_width": (-0.6, 0.6)},
                    x0_full=x0,
                )
                zr = rr["residual"]
                failure["relaxed_shoulder_width_fit"] = {
                    "bounds": [-0.6, 0.6],
                    "scale_shoulder_width": round(float(rr["x"][20 + m.param_names.index("scale_shoulder_width") - 136]), 4),
                    "residual_cm": [round(float(x), 4) for x in zr],
                    "max_abs_residual_cm": round(float(np.abs(zr).max()), 4),
                }

        out = {
            "schema": "foreplay.persona.mhr-identity-parity-probe/1",
            "captured": "2026-12-20",
            "release": RELEASE,
            "read_only": True,
            "assets_committed": False,
            "note": "Derived numbers only. The MHR archives and the starter GLB stay local; no asset bytes are in this file.",
            "inputs": {
                "starter_glb": {
                    "file": args.starter.name,
                    "bytes": args.starter.stat().st_size,
                    "sha256": starter_sha,
                    "vertices": int(pos.shape[0]),
                    "triangles": int(g.accessors[prim["indices"]]["count"] // 3),
                    "morph_targets": int(len(names)),
                },
                "mhr_common_zip": {
                    "file": args.mhr_common_zip.name,
                    "bytes": args.mhr_common_zip.stat().st_size,
                    "sha256": sha256_file(args.mhr_common_zip),
                    "rig_npz_sha256": rig_sha,
                    "rig_npz_bytes": rig_path.stat().st_size,
                },
                "mhr_lod1_zip": {
                    "file": args.mhr_lod1_zip.name,
                    "bytes": args.mhr_lod1_zip.stat().st_size,
                    "sha256": sha256_file(args.mhr_lod1_zip),
                    "lod1_npz_sha256": lod_sha,
                    "lod1_npz_bytes": lod_path.stat().st_size,
                },
                "city_crowds_ladder": {
                    "path": "docs/persona/city-crowd-body-shape-ladder.json",
                    "sha256": ladder_sha,
                },
            },
            "evaluator": {
                "implementation": "numpy port of the MHR v1.2.2 rest path: parameter_transform -> FK -> LBS (mhr/_torch_rig.TorchCharacter)",
                "neutral_skin_max_abs_error_cm": neutral_cm,
                "neutral_skin_max_abs_error_m": neutral_m,
                "identity_bounds": list(IDENTITY_BOUNDS),
                "skeleton_bounds": "MHR release limit_min/limit_max for the 68 skeleton parameters (index 136..203)",
                "note": "Zero pose. The official PyTorch package was not run in this probe; the neutral skin check above is the evaluator gate.",
            },
            "vertex_map": {
                "source_vertices": 18439,
                "glb_vertices": 19455,
                "bijective": True,
                "extra_split_copies": int(pos.shape[0] - 18439),
                "duplicate_position_clusters": int((counts > 1).sum()),
                "max_cluster_size": int(counts.max()),
                "max_position_error_m": map_err,
                "unmatched_rounded_keys_resolved_by_nearest": int(len(unmatched)),
                "method": "round(1e-5 m) key hash with nearest-centre fallback for unmatched keys; bijection asserted",
                "pass": bool(map_err <= MAP_POSITION_THRESHOLD_M),
            },
            "identity_parity": {
                "controls_compared": 20,
                "unit_scale_npz_to_glb": 0.01,
                "max_abs_error_m": id_max,
                "per_control_max_abs_error_m": per_err,
                "per_control_relative_error": per_rel,
                "threshold_m": IDENTITY_EQUAL_THRESHOLD_M,
                "pass": bool(id_pass),
                "conclusion": "The starter's Body - MHR body 01..20 morphs are the official LOD1 shape_vectors[0..19] (100x unit factor).",
            },
            "fit": {
                "order": MEASURE_ORDER,
                "threshold_cm": FIT_THRESHOLD_CM,
                "required_pass_tiers": FIT_REQUIRED_TIERS,
                "identity_axes": 20,
                "skeleton_params": 68,
                "free_variables": int((make_bounds(m)[1] > make_bounds(m)[0]).sum()),
                "zero_range_skeleton_params": [m.param_names[136 + j] for j in range(68)
                                               if make_bounds(m)[1][20 + j] == make_bounds(m)[0][20 + j]],
                "solver": {
                    "library": "scipy.optimize.least_squares",
                    "method": "trf (default), x_scale=jac",
                    "max_nfev": args.max_nfev,
                    "prior_weight": PRIOR_WEIGHT,
                    "diff_step": DIFF_STEP,
                    "objective": "sum((measured_cm - target_cm)^2) + (prior_weight * x)^2 with bounds; residuals reported without the prior term",
                },
                "measurement_operator": {
                    "stature": "mesh y extent (max - min) of the skinned rest mesh",
                    "girths": "x-z convex hull perimeter of mesh cross-section at each tier's published absolute slice y (m); triangles with any arm-dominant vertex removed",
                    "shoulder_joint_span": "|l_uparm - r_uparm| joint origins",
                    "arm_lengths": "bilateral mean of l/r joint-origin distances uparm->lowarm and lowarm->wrist",
                    "pose": "zero pose (rest)",
                    "arm_dominant": "max skin-weight joint name contains: " + ", ".join(ARM_TOKENS),
                    "slice_y_source": "tier.slices.{chest,waist,hip}.y_m; target perimeters from the same ladder JSON",
                },
                "tiers": tiers_out,
                "pass_count": pass_count,
                "total": 6,
                "pass": bool(pass_count >= FIT_REQUIRED_TIERS),
                "failing_tiers": failing,
                "failure_analysis": failure,
            },
            "elapsed_s": round(time.time() - t_start, 1),
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2) + "\n")

    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print(f"vertex map: {out['vertex_map']['source_vertices']} -> {out['vertex_map']['glb_vertices']} max error "
          f"{out['vertex_map']['max_position_error_m']:.3e} m, bijective={out['vertex_map']['bijective']}")
    print(f"identity parity: 20/20 max error {id_max:.3e} m -> pass={id_pass}")
    print(f"fit: {pass_count}/6 tiers <= {FIT_THRESHOLD_CM} cm -> pass={out['fit']['pass']} failing={failing}")
    print(f"done in {out['elapsed_s']} s")
    return 0 if (id_pass and out["fit"]["pass"]) else 1


if __name__ == "__main__":
    sys.exit(main())
