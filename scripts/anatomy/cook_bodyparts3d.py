#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Cook the BodyParts3D anatomy scan into one compact .fpan file.

    python3 -I scripts/anatomy/cook_bodyparts3d.py PARTS_DIR OUT.fpan [--detail 1.0]

PARTS_DIR holds `parts_list_e.txt` and `stl/<id>.stl` (BodyParts3D release 3).
Needs numpy, scipy and fast-simplification.

Source: "BodyParts3D, (c) The Database Center for Life Science licensed under
CC Attribution 4.0 International". The output is an adaptation of it and keeps
that licence. What changes here: fewer triangles, metres with +Y up and +Z
front, a tissue kind per part, muscle fibre coordinates and tendon ends.
Reproductive organs, body hair and the scan's own skin surface are left out
(the skin is kept only as the fitting guide, flagged `Guide`).

Fibre coordinates: every muscle gets a flow `u` from origin (0) to insertion
(1), the harmonic function between its two attachment areas, and two "grain"
fields that are constant along that flow and follow the position across it.
A shader that draws lines of constant grain draws fibres that fan and converge
like the real ones.
"""
import multiprocessing as mp
import os
import re
import struct
import sys

import numpy as np

KINDS = ["Guide", "Bone", "Cartilage", "Tooth", "Muscle", "Fascia", "Artery", "Vein",
         "Nerve", "Lung", "Heart", "Liver", "Gut", "Gland", "Kidney", "Airway", "Eye", "Brain"]
SKIP = re.compile(r"penis|testis|epididymis|deferent|seminal|prostate|urethra|hair|eyebrow|"
                  r"palpebral part|^ear$|labial part|papillary|valve|ventricle$|aqueduct|"
                  r"foramen|central canal|interpeduncular|bulbo|ischiocav")

BONE = re.compile(r"vertebra$|^atlas$|^axis$|sacrum|coccy[xg]?$|coccygeal|\brib$|bone|sternum|manubrium|"
                  r"xiphoid|phalanx|clavicle|scapula$|humerus|radius$|ulna$|femur$|tibia$|fibula$|patella|"
                  r"calcaneus|talus|capitate|hamate|lunate|pisiform|scaphoid|trapezium|trapezoid|triquetral|"
                  r"maxilla|mandible|ethmoid|vomer|concha|sesamoid|hyoid")


def kind_of(n):
    if n == "skin":
        return "Guide"
    if re.search(r"tooth", n):
        return "Tooth"
    if re.search(r"disk|cartilage", n):
        return "Cartilage"
    if BONE.search(n) and not re.search(r"muscle|artery|vein", n):
        return "Bone"
    if re.search(r"gingiva", n):
        return "Gland"
    if re.search(r"ligament|membrane|aponeurosis|iliotibial|retinaculum|linea alba|calcaneal tendon|"
                 r"intermediate tendon|tendinous arch", n):
        return "Fascia"
    if re.search(r"vein|vena|coronary sinus", n):
        return "Vein"
    if re.search(r"artery|aorta|arterial|interventricular (septal )?branch", n):
        return "Artery"
    if re.search(r"optic (nerve|chiasm|tract)|medulla", n) and "part" not in n:
        return "Nerve"
    if re.search(r"lung", n):
        return "Lung"
    if re.search(r"wall of heart", n):
        return "Heart"
    if re.search(r"liver", n):
        return "Liver"
    if re.search(r"colon|ileum|jejunum|duodenum|stomach|rectum|esophagus|appendix|taenia", n):
        return "Gut"
    if re.search(r"kidney", n):
        return "Kidney"
    if re.search(r"trachea|bronchus", n):
        return "Airway"
    if re.search(r"adrenal|pancrea|spleen|gallbladder|bladder|ureter|thymus", n):
        return "Gland"
    if n == "eyeball":
        return "Eye"
    if re.search(r"gyrus|gyri|lobe|lobule|insula|cerebell|pons|midbrain|hippocamp|amygdala|thalam|"
                 r"commissure|callosum|fornix|putamen|caudate|pallidus|capsule|white matter|choroid|"
                 r"collicul|geniculate|mammillary|pineal|pituitary|septum pell|stria|tuber |lamina term|"
                 r"habenula|peduncle", n):
        return "Brain"
    return "Muscle"


def read_stl(path):
    a = np.fromfile(path, dtype=np.uint8)
    n = int(a[80:84].view("<u4")[0])
    d = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    v = np.frombuffer(a[84:84 + 50 * n].tobytes(), dtype=d)["v"].reshape(-1, 3)
    key = np.round(v * 1000).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    # x left, y back, z up in mm -> x left, y up, z front in metres.
    p = v[first][:, [0, 2, 1]] * np.array([1, 1, -1]) * 0.001
    return p.astype(np.float64), f.astype(np.int64)


def area(p, f):
    return 0.5 * np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1)


def outer_face(p, f):
    """The scan's skin is a sheet with two faces; keep what can be seen from outside."""
    c = p[f].mean(1)
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    seen = np.zeros(len(f), bool)
    for i in range(90):
        y = 1 - 2 * (i + 0.5) / 90
        r, a = np.sqrt(1 - y * y), i * 2.399963
        d = np.array([r * np.cos(a), y, r * np.sin(a)])
        u = np.cross(d, [0, 1, 0] if abs(y) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        k = np.stack([c @ u, c @ w], 1)
        k = ((k - k.min(0)) / 0.004).astype(int) + 1
        z = c @ d
        front = np.full(k.max(0) + 2, -9.0)
        np.maximum.at(front, (k[:, 0], k[:, 1]), z)
        seen |= (n @ d > 0.35) & (z > front[k[:, 0], k[:, 1]] - 0.0025)
    # Fill pinholes: a face counts when most of its corners' faces do.
    share = np.bincount(f.ravel(), np.repeat(seen, 3), minlength=len(p)) / np.maximum(np.bincount(f.ravel(), minlength=len(p)), 1)
    return f[share[f].mean(1) > 0.5]


def clean(p, f, outer=False):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k, lab = connected_components(coo_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]],
                                  np.r_[f[:, 1], f[:, 2]])), shape=(len(p),) * 2), directed=False)
    a = np.bincount(lab[f[:, 0]], area(p, f), minlength=k)
    if outer:
        f = outer_face(p, f)
        used, inv = np.unique(f, return_inverse=True)
        return p[used], inv.reshape(-1, 3)
    f = f[a[lab[f[:, 0]]] > 0.004 * a.max()]
    used, inv = np.unique(f, return_inverse=True)
    return p[used], inv.reshape(-1, 3)


# Muscles that fan out: where they insert (bone names), everything else is origin.
FANS = [
    (r"pectoralis major|latissimus|deltoid|supraspinatus|infraspinatus|subscapularis|teres|coracobrach", ["humerus"]),
    (r"trapezius|rhomboid|levator scapulae|serratus anterior|pectoralis minor", ["scapula", "clavicle"]),
    (r"gluteus|piriformis|obturator|gemellus|quadratus femoris|adductor (magnus|brevis|longus|minimus)|pectineus", ["femur"]),
    (r"temporalis|masseter|pterygoid", ["mandible"]),
    (r"iliacus|psoas", ["femur"]),
]


def fibres(name, p, f, bones):
    """(u, grain_a, grain_b, tendon) per vertex."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    n = len(p)
    c = p.mean(0)
    ev, ax = np.linalg.eigh(np.cov((p - c).T))
    s = (p - c) @ ax[:, 2]
    lo, hi = np.quantile(s, 0.03), np.quantile(s, 0.97)
    start, end = s <= lo, s >= hi
    if ax[1, 2] > 0:  # origin is usually the upper end
        start, end = end, start
    if re.search(r"external oblique|internal oblique|transversus abd|platysma|intercostal|diaphragm|frontalis|occipitalis", name):
        # Sheets: the flow runs down and in (external) or up and in (internal).
        side = np.sign(p[:, 0].mean()) or 1.0
        d = {"external oblique": (-0.7, -0.7), "internal oblique": (-0.8, 0.5), "transversus abd": (-1, 0)}
        dx, dy = next((v for k, v in d.items() if k in name), (0.0, -1.0))
        s = p[:, 0] * side * dx + p[:, 1] * dy
        start, end = s <= np.quantile(s, 0.03), s >= np.quantile(s, 0.97)
    for pat, targets in FANS:
        if re.search(pat, name):
            side = "left" if "left" in name else "right"
            t = [bones[b] for b in bones if side in b and any(b.endswith(x) for x in targets)]
            if not t:
                break
            from scipy.spatial import cKDTree
            d = np.min([cKDTree(q).query(p)[0] for q in t], axis=0)
            end = d <= max(0.004, np.quantile(d, 0.03))
            far = np.linalg.norm(p - p[end].mean(0), axis=1)
            # The origin line is the rim far from the insertion in every direction.
            ang = (p - p[end].mean(0)) / far[:, None]
            seeds = ang[np.linspace(0, n - 1, 48).astype(int)]
            start = np.zeros(n, bool)
            for g in seeds:
                near = np.where(ang @ g > 0.985)[0]
                if len(near):
                    start[near[far[near] >= 0.93 * far[near].max()]] = True
            start &= far > 0.35 * far.max()
            start &= ~end
            break
    # Cotangent-free graph gradient on triangles.
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    nn = np.cross(e1, e2)
    A2 = np.linalg.norm(nn, axis=1)
    ok = A2 > 1e-13
    f, e1, e2, nn, A2 = f[ok], e1[ok], e2[ok], nn[ok], A2[ok]
    nn /= A2[:, None]
    m = len(f)
    g = np.stack([np.cross(nn, p[f[:, 2]] - p[f[:, 1]]), np.cross(nn, p[f[:, 0]] - p[f[:, 2]]),
                  np.cross(nn, p[f[:, 1]] - p[f[:, 0]])], 1) / A2[:, None, None]  # tri, corner, xyz
    rows = np.repeat(np.arange(m), 3)
    G = [coo_matrix((g[:, :, k].ravel(), (rows, f.ravel())), shape=(m, n)).tocsr() for k in range(3)]
    W = diags(A2 * 0.5)
    lap = sum(Gk.T @ W @ Gk for Gk in G)
    scale = lap.diagonal().mean()
    fix = (start | end).astype(float) * 1e4 * scale + 1e-7 * scale
    u = splu((lap + diags(fix)).tocsc()).solve(fix * np.where(end, 1.0, np.where(start, 0.0, 0.5)))
    u = np.clip(u, 0, 1)
    grad = np.stack([Gk @ u for Gk in G], 1)
    L = np.linalg.norm(grad, axis=1)
    fd = grad / np.maximum(L, 1e-9)[:, None]
    # Grain: constant along the flow, following position across it.
    F = sum(diags(fd[:, k]) @ G[k] for k in range(3))
    cross = np.cross(nn, fd)
    C = sum(diags(cross[:, k]) @ G[k] for k in range(3))
    M = (F.T @ W @ F) * 40.0 + C.T @ W @ C + diags(np.full(n, 1e-6 * scale))
    lu = splu(M.tocsc())
    grains = []
    for k in (1, 0):
        a = ax[:, k]
        rhs = C.T @ (W @ (cross @ a)) + 1e-6 * scale * ((p - c) @ a)
        grains.append(lu.solve(rhs))
    # Tendon: how narrow the muscle is at this point of the flow, near its ends.
    bins = 48
    uc = u[f].mean(1)
    b = np.minimum((uc * bins).astype(int), bins - 1)
    width = np.bincount(b, A2 * 0.5 * L, minlength=bins) * bins
    width = np.convolve(np.pad(width, 2, mode="edge"), np.ones(5) / 5, "valid")
    w = np.interp(u, (np.arange(bins) + 0.5) / bins, width) / max(np.quantile(width, 0.9), 1e-9)
    tendon = np.clip((0.42 - w) / 0.22, 0, 1) * np.clip((np.abs(u - 0.5) - 0.12) / 0.16, 0, 1)
    if "rectus abdominis" in name:  # tendinous intersections
        y = (p[:, 1] - p[:, 1].min()) / np.ptp(p[:, 1])
        for at in (0.50, 0.66, 0.83):
            wob = 0.006 * np.sin(p[:, 0] * 160.0 + at * 30)
            tendon = np.maximum(tendon, np.exp(-(((y - at) * np.ptp(p[:, 1]) + wob) / 0.0045) ** 2))
    return u, grains[0], grains[1], tendon


def cook(job):
    ident, name, kind, path, detail, bones = job
    import fast_simplification
    p, f = read_stl(path)
    p, f = clean(p, f, kind == "Guide")
    a = area(p, f).sum()
    # Edge length in metres: small parts get finer triangles.
    edge = np.clip(0.055 * np.sqrt(a), 0.0009, 0.0034) / np.sqrt(detail)
    edge *= {"Tooth": 0.6, "Guide": 2.0, "Bone": 0.8, "Brain": 0.8}.get(kind, 1.0)
    want = int(max(120, a / (0.433 * edge * edge)))
    if want < len(f):
        q, g = fast_simplification.simplify(p.astype(np.float32), f.astype(np.int32),
                                            target_count=want, agg=4)
        g = g.astype(np.int64)
        g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]
        used, inv = np.unique(g, return_inverse=True)
        p, f = q[used].astype(np.float64), inv.reshape(-1, 3)
    if len(p) > 65535:
        print("too many vertices, split:", name, len(p), file=sys.stderr)
    # Point outward.
    vol = np.einsum("ij,ij->i", p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum()
    if vol < 0 and kind != "Guide":
        f = f[:, ::-1]
    fib = None
    if kind in ("Muscle", "Fascia") or name.endswith("calcaneal tendon"):
        try:
            fib = fibres(name, p, f, bones)
        except Exception as e:  # noqa: BLE001 - report and carry on with plain muscle
            print("no fibres:", name, e, file=sys.stderr)
    return ident, name, kind, p, f, fib


def find_joints(v):
    """Joint centres read off the bones: where two bones meet, or for the ball
    joints of hip and shoulder the centre of the sphere their contact lies on."""
    from scipy.spatial import cKDTree

    def touch(a, b, ball=False):
        b = np.concatenate([v[x] for x in b])
        p = v[a]
        d = cKDTree(b).query(p)[0]
        near = p[d < d.min() + 0.004]
        if not ball:
            q = b[cKDTree(p).query(b)[0] < d.min() + 0.004]
            return 0.5 * (near.mean(0) + q.mean(0))
        x = np.linalg.lstsq(np.c_[2 * near, np.ones(len(near))], (near ** 2).sum(1), rcond=None)[0]
        return x[:3]

    def far(a, at):
        p = v[a]
        return p[np.argmax(np.linalg.norm(p - at, axis=1))]

    j = {}
    fingers = ["thumb", "index finger", "middle finger", "ring finger", "little finger"]
    toes = ["big toe", "second toe", "third toe", "fourth toe", "little toe"]
    nth = ["first", "second", "third", "fourth", "fifth"]
    for s, side in (("l", "left"), ("r", "right")):
        j[s + "_shoulder"] = touch(f"{side} humerus", [f"{side} scapula"], True)
        j[s + "_elbow"] = touch(f"{side} humerus", [f"{side} ulna", f"{side} radius"])
        j[s + "_wrist"] = touch(f"{side} radius", [f"{side} scaphoid", f"{side} lunate"])
        j[s + "_hip"] = touch(f"{side} femur", [f"{side} hip bone"], True)
        j[s + "_knee"] = touch(f"{side} femur", [f"{side} tibia"])
        j[s + "_ankle"] = touch(f"{side} tibia", [f"{side} talus"])
        j[s + "_clavicle"] = touch(f"{side} clavicle", ["manubrium"])
        h = v[f"{side} humerus"]
        low = h[h[:, 1] < h[:, 1].min() + 0.03]
        j[s + "_epicondyle_out"], j[s + "_epicondyle_in"] = (
            (low[low[:, 0].argmax()], low[low[:, 0].argmin()]) if s == "l" else
            (low[low[:, 0].argmin()], low[low[:, 0].argmax()]))
        c = v[f"{side} calcaneus"]
        j[s + "_heel"] = c[c[:, 2].argmin()]
        for i in range(5):
            f, t = fingers[i], toes[i]
            a = touch(f"{side} {nth[i]} metacarpal bone", [f"proximal phalanx of {side} {f}"])
            j[f"{s}_finger{i}_1"] = a
            if i:
                j[f"{s}_finger{i}_2"] = touch(f"proximal phalanx of {side} {f}", [f"middle phalanx of {side} {f}"])
                j[f"{s}_finger{i}_3"] = b3 = touch(f"middle phalanx of {side} {f}", [f"distal phalanx of {side} {f}"])
            else:
                j[f"{s}_finger0_0"] = touch(f"{side} first metacarpal bone", [f"{side} trapezium"])
                j[f"{s}_finger0_2"] = b3 = touch(f"proximal phalanx of {side} {f}", [f"distal phalanx of {side} {f}"])
            j[f"{s}_finger{i}_tip"] = far(f"distal phalanx of {side} {f}", b3)
            a = touch(f"{side} {nth[i]} metatarsal bone", [f"proximal phalanx of {side} {t}"])
            j[f"{s}_toe{i}_1"] = a
            j[f"{s}_toe{i}_tip"] = far(f"distal phalanx of {side} {t}", a)
        e = v["eyeball"]
        j[s + "_eye"] = (lambda q: (q.min(0) + q.max(0)) / 2)(e[e[:, 0] > 0] if s == "l" else e[e[:, 0] < 0])
    return j


def main():
    src, out = sys.argv[1], sys.argv[2]
    detail = float(sys.argv[sys.argv.index("--detail") + 1]) if "--detail" in sys.argv else 1.0
    names = {}
    for line in open(os.path.join(src, "parts_list_e.txt"), encoding="utf-8"):
        k = line.rstrip("\n").split("\t")
        if len(k) == 2:
            names[k[0]] = k[1].strip().removesuffix(", nsn")
    jobs = []
    for fn in sorted(os.listdir(os.path.join(src, "stl"))):
        ident = fn[:-4]
        n = names.get(ident, "")
        if not n or (SKIP.search(n) and n != "skin"):
            continue
        jobs.append([ident, n, kind_of(n), os.path.join(src, "stl", fn), detail, None])
    bones = {}
    for j in jobs:
        if re.search(r"(humerus|scapula|clavicle|femur)$|^mandible$", j[1]) and j[2] == "Bone":
            v = read_stl(j[3])[0]
            bones[j[1]] = v[:: max(1, len(v) // 6000)]
    m = bones.pop("mandible")
    bones["left mandible"] = m[m[:, 0] > 0]
    bones["right mandible"] = m[m[:, 0] < 0]
    for j in jobs:
        j[5] = bones if j[2] == "Muscle" else {}
    jobs.sort(key=lambda j: -os.path.getsize(j[3]))
    with mp.Pool(4) as pool:
        parts = pool.map(cook, jobs, chunksize=1)
    joints = find_joints({r[1]: r[3] for r in parts})
    order = {k: i for i, k in enumerate(KINDS)}
    parts.sort(key=lambda r: (order[r[2]], r[1]))
    b = bytearray(b"FPAN" + struct.pack("<III", 1, len(parts), len(joints)))
    for name, at in joints.items():
        b += struct.pack("<B", len(name)) + name.encode() + struct.pack("<3f", *at)
    total = 0
    for ident, name, kind, p, f, fib in parts:
        nb = name.encode()
        lo, hi = p.min(0), p.max(0)
        wide = len(p) > 65535
        b += struct.pack("<BBBB", order[kind], fib is not None, wide, len(nb)) + nb
        b += struct.pack("<II6f", len(p), len(f), *lo, *hi)
        b += np.round((p - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype("<u2").tobytes()
        if fib is not None:
            u, ga, gb, t = fib
            b += np.round(np.clip(u, 0, 1) * 255).astype("u1").tobytes()
            b += np.round(np.clip(t, 0, 1) * 255).astype("u1").tobytes()
            # Grain in 0.01 mm steps, +-32 cm.
            for g in (ga, gb):
                b += np.clip(np.round(g * 1e5), -32767, 32767).astype("<i2").tobytes()
        b += f.astype("<u4" if wide else "<u2").tobytes()
        total += len(f)
    open(out, "wb").write(b)
    from collections import Counter
    print(len(parts), "parts", total, "triangles", len(b) // 1024, "KiB", dict(Counter(r[2] for r in parts)))
    for k in KINDS:
        if k not in ("Bone", "Muscle", "Brain", "Tooth", "Cartilage"):
            print(k, [r[1] for r in parts if r[2] == k])


if __name__ == "__main__":
    main()
