#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Cook data/body_build.fpbb: how adult bodies differ in muscle and in weight.

Usage: cargo run --release -p foreplay-people --example dump_bodies -- bodies.txt
       python3 -I cook_body_build.py bodies.txt MPFB2_DATA out.fpbb

MPFB2_DATA holds MakeHuman's CC0 `3dobjs/base.obj` and `targets/macrodetails`
(the `anny` 0.6.2 wheel on PyPI carries them under anny/data/mpfb2). Only the
young-adult macro targets are read. Needs numpy and scipy.

Per sex: MakeHuman's average adult is wrapped onto our average scan body
(non-rigid ICP), then the differences to its eight other muscle/weight bodies
are turned into our pose, read off at our vertices, smoothed, made even left
and right, and faded out over head, hands and feet.
"""
import gzip, struct, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

LEVELS = ("min", "average", "max")
SHAPES = [(m, w) for m in LEVELS for w in LEVELS if (m, w) != ("average", "average")]
FINGERS = ["pinky", "ring", "middle", "index", "thumb"]


def normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def edges(f):
    return np.unique(np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=1), axis=0)


def load_makehuman(data):
    v, f, group = [], [], None
    for line in open(data + "/3dobjs/base.obj"):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f ") and group == "body":
            i = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            f += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    v, f = np.array(v), np.array(f)
    used = np.unique(f)
    new = -np.ones(len(v), int)
    new[used] = np.arange(len(used))
    return v, used, new[f]


def adults(data, sex, base, used):
    """The nine young adults of one sex, metres."""

    def target(name):
        d = np.zeros_like(base)
        for line in gzip.open(f"{data}/targets/macrodetails/{name}.target.gz", "rt"):
            a = line.split()
            if len(a) == 4 and a[0][0] != "#":
                d[int(a[0])] = [float(x) for x in a[1:]]
        return d

    origin = sum(target(f"{o}-{sex}-young") for o in ("caucasian", "asian", "african")) / 3
    body = lambda m, w: (base + origin + target(f"universal-{sex}-young-{m}muscle-{w}weight"))[used] * 0.1
    return {(m, w): body(m, w) for m in LEVELS for w in LEVELS}


def wrap(src, sf, dst, df, joints, names, share):
    """`src` in our pose and on our surface."""
    s = src - [0, src[:, 1].min(), 0]
    s = s * (dst[:, 1].max() / s[:, 1].max())
    s[:, 2] += dst[:, 2].mean() - s[:, 2].mean()
    # Swing the arms about the shoulders so both reach the same way.
    sh = joints[names.index("l_uparm")]
    angle = lambda v: np.arctan2(*(v[v[:, 0].argmax()] - sh)[[1, 0]])
    a, turn = angle(s), angle(dst) - angle(s)
    for side in (1, -1):
        d = np.c_[s[:, 0] * side - sh[0], s[:, 1] - sh[1]]
        q = np.clip((d @ [np.cos(a), np.sin(a)] + 0.02) / 0.10, 0, 1)
        q = q * q * (3 - 2 * q) * (s[:, 0] * side > 0.09) * (s[:, 1] > 0.62)
        c, n = np.cos(turn * q), np.sin(turn * q)
        x, y = sh[0] + c * d[:, 0] - n * d[:, 1], sh[1] + n * d[:, 0] + c * d[:, 1]
        s[:, 0], s[:, 1] = np.where(q > 0, side * x, s[:, 0]), np.where(q > 0, y, s[:, 1])
    loose = share(["foot", "ball", "talocrural", "subtalar", "transversetarsal"]) > 0.5
    free = (share(FINGERS) > 0.3) | (share(["c_head", "c_jaw", "eye", "teeth", "tongue"]) > 0.5)
    dn = normals(dst, df)
    points = np.r_[dst, dst[df].mean(1)]
    point_n = np.r_[dn, dn[df].mean(1)]
    loose, free = np.r_[loose, loose[df].any(1)], np.r_[free, free[df].any(1)]
    tree, n, e = cKDTree(points), len(s), edges(sf)
    m = len(e)
    inc = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], e.T.ravel())), shape=(m, n))
    stiff = sp.kron(inc.T @ inc, sp.eye(4)).tocsc()
    d_ = sp.csr_matrix((np.c_[s, np.ones(n)].ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))), shape=(n, 4 * n))
    x = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))
    for alpha in [40, 15, 6, 2.5, 1.0, 0.5]:
        for _ in range(2):
            v = d_ @ x
            d, i = tree.query(v)
            w = np.ones(n)
            w[np.einsum("ij,ij->i", normals(v, sf), point_n[i]) < 0.3] = 0
            w[d > 0.08] = 0
            w[loose[i]] *= 0.12
            w[free[i]] = 0
            lhs = (alpha * alpha * stiff + d_.T @ sp.diags(w * w) @ d_ + 1e-9 * sp.eye(4 * n)).tocsc()
            x = splu(lhs).solve(d_.T @ ((w * w)[:, None] * points[i]) + 1e-9 * x)
        print(f"  stiffness {alpha}: mean {tree.query(d_ @ x)[0].mean() * 1000:.1f} mm", flush=True)
    return d_ @ x


def carry(src, wrapped, sf, dst, df, others):
    """Offsets at our vertices for each body in `others` against `src`."""
    # The turn of each neighbourhood from MakeHuman's pose to ours.
    near = cKDTree(src).query(src, k=60)[1]
    a = src[near] - src[near].mean(1, keepdims=True)
    b = wrapped[near] - wrapped[near].mean(1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("nki,nkj->nij", a, b))
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    turn = u @ vt
    _, i = cKDTree(wrapped).query(dst, k=24)
    dist = np.linalg.norm(wrapped[i] - dst[:, None], axis=2)
    same = np.clip(np.einsum("nki,ni->nk", normals(wrapped, sf)[i], normals(dst, df)), 0, 1) ** 2 + 1e-4
    w = np.exp(-((dist / np.maximum(0.012, dist[:, :1] * 1.2)) ** 2)) * same
    w /= w.sum(1, keepdims=True)
    e, n = edges(df), len(dst)
    mean = sp.csr_matrix((np.ones(2 * len(e)), (e.T.ravel(), e[:, ::-1].T.ravel())), shape=(n, n))
    mean = sp.diags(1 / np.asarray(mean.sum(1)).ravel()) @ mean
    stand = lambda s: s - [0, s[:, 1].min(), 0]
    base = stand(src)
    scale = dst[:, 1].max() / base[:, 1].max()
    for s in others:
        s = stand(s)
        s = s * (base[:, 1].max() / s[:, 1].max())
        d = np.einsum("ni,nij->nj", (s - base) * scale, turn)
        q = (d[i] * w[:, :, None]).sum(1)
        for _ in range(4):
            q = 0.5 * q + 0.5 * (mean @ q)
        yield q


def main():
    bodies, data, out = sys.argv[1:4]
    rows = {}
    for line in open(bodies):
        a = line.split()
        rows.setdefault(a[0], []).append(a[1:])
    names = [a[0] for a in rows["j"]]
    faces, skin = np.array(rows["t"], int), np.array(rows["w"], float)
    si, sw = skin[:, :8].astype(int), skin[:, 8:]
    mean = np.array(rows["b"], float)

    def share(keys):
        j = np.array([any(k in n for k in keys) for n in names])
        return (sw * j[si]).sum(1)

    mirror = cKDTree(mean).query(mean * [-1, 1, 1])[1]
    y = mean[:, 1]
    keep = (1 - np.clip((y - 1.47) / 0.06, 0, 1)) * (1 - np.clip((0.10 - y) / 0.06, 0, 1))
    keep *= 1 - np.clip(share(FINGERS + ["wrist"]) * 1.3, 0, 1)
    raw, used, sf = load_makehuman(data)
    blob = b"FPBB" + struct.pack("<3I", 1, 2, len(SHAPES))
    for key, sex in (("f", "female"), ("m", "male")):
        print(sex)
        dst, joints = np.array(rows[key], float), np.array(rows[key + "j"], float)
        low = dst[:, 1].min()
        dst[:, 1] -= low
        joints[:, 1] -= low
        people = adults(data, sex, raw, used)
        src = people["average", "average"]
        wrapped = wrap(src, sf, dst, faces, joints, names, share)
        for q in carry(src, wrapped, sf, dst, faces, [people[k] for k in SHAPES]):
            q = q * (1.727 / dst[:, 1].max())
            q = 0.5 * (q + q[mirror] * [-1, 1, 1]) * keep[:, None]
            unit = np.abs(q).max() / 32767
            blob += struct.pack("<f", unit) + np.round(q / unit).astype("<i2").tobytes()
    open(out, "wb").write(blob)
    print(f"wrote {out}: {len(blob)} bytes")


if __name__ == "__main__":
    main()
