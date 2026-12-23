#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Cook data/body_form.fpbf: a sculpted woman and man on our own mesh.

Usage: blender -b human_base_meshes_bundle.blend --python export_blender_base_meshes.py -- SCULPTS
       cargo run --release -p foreplay-people --example dump_bodies -- bodies.txt
       cargo run --release -p foreplay-people --example dump_form -- stand.txt 0 WOMAN MAN
       python3 cook_body_form.py bodies.txt stand.txt SCULPTS out.fpbf

SCULPTS holds the realistic female and male bodies of Blender Studio's Human
Base Meshes (CC0, by Dan Ulrich). The scan bodies are blurry averages of
people in sportswear; the sculpts have real breasts, chest muscles,
collarbones and backs. Per sex our average scan body is laid onto the sculpt
(non-rigid ICP) in the sculpt's pose, its vertices are spread evenly, and the
difference is stored in the scan's rest pose, with the joints moved along.
WOMAN and MAN are `ARMS,LEGS,KNEES,ELBOWS,BACK` in degrees, right when the arm
angles, elbows, wrists and ankles printed here agree with the sculpt's;
then dump again as stand2.txt, with the first result built in and 1 for 0, and
cook once more with `stand.txt stand2.txt`: that fits the skin to the joints. Head, hands and feet
keep our own shape. For the woman the breasts are stored a second time by
themselves, measured from the chest wall under them. Needs numpy and scipy.
"""
import struct, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from cook_body_build import FINGERS, edges, normals

HEIGHT = 1.727
STIFFNESS = [40, 15, 6, 2.5, 1, 0.5, 0.3]
# How strongly the stored offsets are kept even over the skin.
SMOOTH = 0.7


def ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def neighbour_mean(f, n):
    e = edges(f)
    m = sp.csr_matrix((np.ones(2 * len(e)), (e.T.ravel(), e[:, ::-1].T.ravel())), shape=(n, n))
    return sp.diags(1 / np.asarray(m.sum(1)).ravel()) @ m


class Stand:
    """How our skin goes from the rest pose (arms half raised) to standing
    with the arms as the sculpt has them: one linear map per vertex, from the
    dump_form example."""

    def __init__(self, rows):
        self.x = rows[:, :3]
        self.m = rows[:, 3:12].reshape(-1, 3, 3)
        self.at = rows[:, 12:]

    def back(self, p, near):
        """The rest skin that stands as `p`. Armpit vertices are nearly
        flattened on the way, so there the move away from our own rest skin
        is taken from the neighbours (`near`, their mean) instead."""
        n = len(p)
        i = np.arange(3 * n).reshape(n, 3)
        # Row vectors: stand = d @ m + at.
        rows = np.broadcast_to(i[:, None, :], (n, 3, 3)).ravel()
        cols = np.broadcast_to(i[:, :, None], (n, 3, 3)).ravel()
        m = sp.csr_matrix((self.m.ravel(), (rows, cols)), shape=(3 * n, 3 * n))
        lap = sp.kron(sp.eye(n) - near, sp.eye(3)).tocsr()
        lhs = (m.T @ m + SMOOTH**2 * lap.T @ lap).tocsc()
        return self.x + splu(lhs).solve(m.T @ (p - self.at).ravel()).reshape(n, 3)


def lay_on(y, f, sculpt, sculpt_n, free, front):
    """Our mesh `y` on the sculpt's surface."""
    tree, n, e = cKDTree(sculpt), len(y), edges(f)
    m = len(e)
    inc = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], e.T.ravel())), shape=(m, n))
    stiff = sp.kron(inc.T @ inc, sp.eye(4)).tocsc()
    d_ = sp.csr_matrix((np.c_[y, np.ones(n)].ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))), shape=(n, 4 * n))
    x = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))

    def pull(p):
        d, i = tree.query(p)
        w = (np.einsum("ij,ij->i", normals(p, f), sculpt_n[i]) > 0.4) & (d < 0.08) & ~free
        off = sculpt[i] - p
        # Mostly along the normal, so that vertices may slide.
        return w * 1.0, 0.7 * sculpt_n[i] * np.einsum("ij,ij->i", off, sculpt_n[i])[:, None] + 0.3 * off

    for alpha in STIFFNESS:
        for _ in range(3):
            p = d_ @ x
            w, off = pull(p)
            lhs = (alpha * alpha * stiff + d_.T @ sp.diags(w) @ d_ + 1e-9 * sp.eye(4 * n)).tocsc()
            x = splu(lhs).solve(d_.T @ (w[:, None] * (p + off)) + 1e-9 * x)
    p = d_ @ x
    # Breasts stretch the mesh: let it slide until it is even again.
    mean = neighbour_mean(f, n)
    for k in range(60):
        nrm = normals(p, f)
        step = mean @ p - p
        step -= nrm * np.einsum("ij,ij->i", step, nrm)[:, None]
        p = p + 0.5 * step * front[:, None]
        w, off = pull(p)
        p = p + 0.9 * (w * front)[:, None] * off
    print(f"  mean gap {tree.query(p)[0][~free].mean() * 1000:.2f} mm")
    return p


def fill(p, f, hole):
    """`p` with the `hole` bridged by the least bent sheet from its rim."""
    lap = (sp.eye(len(p)) - neighbour_mean(f, len(p))).tocsr()
    bend = (lap.T @ lap).tocsr()
    a, b = np.where(hole)[0], np.where(~hole)[0]
    out = p.copy()
    out[a] = splu(bend[a][:, a].tocsc()).solve(-(bend[a][:, b] @ p[b]))
    return out


def breasts(p, f, mean):
    """Each vertex's way from the chest wall under the breasts to `p`."""
    q = (np.abs(np.abs(mean[:, 0]) - 0.088) / 0.090) ** 2.5 + (np.abs(mean[:, 1] - 1.245) / 0.115) ** 2.5
    return p - fill(p, f, (q < 1) & (mean[:, 2] > 0))


def main():
    bodies, *stands, sculpts, out = sys.argv[1:]
    first, last = {}, {}
    rows = {}
    keys = ("f", "fj", "m", "mj")
    for path, to, wanted in ((bodies, rows, "jtwb"), (stands[0], first, keys), (stands[-1], last, keys)):
        for line in open(path):
            a = line.split()
            if a[0] in wanted:
                to.setdefault(a[0], []).append(a[1:])
    names = [a[0] for a in rows["j"]]
    f, skin = np.array(rows["t"], int), np.array(rows["w"], float)
    si, sw = skin[:, :8].astype(int), skin[:, 8:]
    mean = np.array(rows["b"], float)
    n = len(mean)

    def share(keys):
        j = np.array([any(k in x for k in keys) for x in names])
        return (sw * j[si]).sum(1)

    head = share(["c_head", "c_jaw", "eye", "teeth", "tongue"])
    foot = share(["foot", "ball", "talocrural", "subtalar", "transversetarsal"])
    arm = share(["uparm", "lowarm", "wrist"] + FINGERS)
    free = (share(FINGERS) > 0.3) | (head > 0.6) | (foot > 0.5)
    left = [share([f"l_{k}"]) for k in ("uparm", "lowarm", "wrist")]
    rings = [left[0] * share(["l_clavicle", "c_spine3"]), left[0] * left[1], left[1] * left[2]]

    def elbow(p):
        a, b, c = [(w[:, None] * p).sum(0) / w.sum() for w in rings]
        turn = (b - a) @ (c - b) / np.linalg.norm(b - a) / np.linalg.norm(c - b)
        return np.degrees(np.arccos(turn))

    mirror = cKDTree(mean).query(mean * [-1, 1, 1])[1]
    front = ease(1.02, 1.08, mean[:, 1]) * (1 - ease(1.40, 1.46, mean[:, 1])) * ease(-0.02, 0.03, mean[:, 2]) * (1 - ease(0.1, 0.4, arm))
    blob = b"FPBF" + struct.pack("<3I", 1, n, len(names))
    for key, sex in (("f", "female"), ("m", "male")):
        print(sex)
        ours = Stand(np.array(last[key], float))
        x, y = np.array(first[key], float)[:, :3], np.array(first[key], float)[:, 12:]
        joints = np.array(first[key + "j"], float)
        shoulder = np.array(first[key + "j"], float)[names.index("l_uparm")]
        z = np.load(f"{sculpts}/GEO-body_{sex}_realistic.npz")
        s, st = z["v"][:, [0, 2, 1]].astype(float) * [1, 1, -1], z["t"]
        s[:, 1] -= s[:, 1].min()
        s[:, 0] -= 0.5 * (s[:, 0].min() + s[:, 0].max())
        s *= np.ptp(y[:, 1]) / s[:, 1].max()
        s[:, 1] += y[:, 1].min()
        waist = lambda p: np.ptp(z_ := p[(np.abs(p[:, 0]) < 0.06) & (np.abs(p[:, 1] - 0.675 * HEIGHT) < 0.13)][:, 2]) / 2 + z_.min()
        s[:, 2] += waist(y) - waist(s)
        down = lambda p: np.degrees(np.arctan2(*(shoulder - p[p[:, 0] > p[:, 0].max() - 0.10].mean(0))[[1, 0]] * [1, -1]))
        apart = lambda p: np.ptp(p[np.abs(p[:, 1] - p[:, 1].min() - 0.08) < 0.015][:, 0]) / 2
        print(f"  ankles reach {apart(y):.3f} m to the side, the sculpt's {apart(s):.3f}")
        shin = lambda p: [np.percentile(p[np.abs(p[:, 1] - p[:, 1].min() - h) < 0.015][:, 2], [2, 98]).mean() for h in (0.45, 0.14)]
        print(f"  ankles lie {np.diff(shin(y))[0]:.3f} m ahead of the knees, the sculpt's {np.diff(shin(s))[0]:.3f}")
        print(f"  arms {down(y):.1f} degrees below level, the sculpt's {down(s):.1f}")
        p = lay_on(y, f, s, normals(s, st), free, front)
        print(f"  elbows bent {elbow(y):.1f} degrees, laid on the sculpt {elbow(p):.1f}")
        for name, w in zip(("shoulder", "elbow", "wrist"), rings):
            print(f"  {name} moved", np.round((w[:, None] * (p - y)).sum(0) / w.sum(), 3))
        np.savez(out + f'.{key}.lay.npz', y=y, p=p)
        # The skeleton fitted to the last body stands a little taller or lower.
        low, size = p[:, 1].min(), np.ptp(y[:, 1] if len(stands) == 1 else p[:, 1])
        q = (p - [0, low, 0]) * np.ptp(ours.at[:, 1]) / size + [0, ours.at[:, 1].min(), 0]
        p = ours.back(q, neighbour_mean(f, n))
        print(f"  off after going back {np.linalg.norm(np.einsum('ij,ijk->ik', p - ours.x, ours.m) + ours.at - q, axis=1).mean() * 1000:.2f} mm")
        p = 0.5 * (p + p[mirror] * [-1, 1, 1])
        d = p - x
        np.savez(out + f".{key}.raw.npz", d=d, m=ours.m)
        # The head moves as one piece; hands and feet ride along.
        whole = d[head > 0.95].mean(0) * [0, 1, 1]
        d += (whole - d) * ease(0.2, 0.8, head)[:, None]
        # Between the legs the body stays our own, plain and smooth.
        plain = (np.abs(mean[:, 0]) < 0.08) & (mean[:, 1] > 0.72) & (mean[:, 1] < 0.93) & (mean[:, 2] > -0.06)
        d = fill(d, f, plain)
        d[:, 1] -= (x + d)[:, 1].min()
        # A joint follows the skin it bends. Then the skin is fitted around it.
        move = np.array(last[key + "j"], float) - joints
        for j in range(len(names) if len(stands) == 1 else 0):
            w = (sw * (si == j)).sum(1)
            w = w * (1 - w) if (w * (1 - w)).sum() > 0.5 else w
            if w.sum() > 1e-6:
                move[j] = (w[:, None] * d).sum(0) / w.sum()
        # The spine keeps its depth under the skin of the back.
        rear = np.where((np.abs(x[:, 0]) < 0.012) & (normals(x, f)[:, 2] < -0.5) & (head < 0.1))[0]
        for j, name in enumerate(names if len(stands) == 1 else []):
            if name.startswith(("c_spine", "root")):
                w = np.exp(-(((x[rear, 1] - joints[j, 1]) / 0.03) ** 2))
                move[j, 2] = (w * d[rear, 2]).sum() / w.sum()
        # Hands ride on their wrist in one piece, fingers and all.
        for side in "lr":
            hand = share([f"{side}_{k}" for k in FINGERS] + [f"{side}_wrist"])
            to = move[names.index(f"{side}_wrist")]
            d += (to - d) * ease(0.3, 0.9, hand)[:, None]
            for j, name in enumerate(names):
                if any(name.startswith(f"{side}_{k}") for k in FINGERS):
                    move[j] = to
        k = HEIGHT / (x + d)[:, 1].max()
        print(f"  height off by {k - 1:.4f}")
        d, move = (x + d) * k - x, (joints + move) * k - joints
        own = breasts(x + d, f, mean) if key == "f" else np.zeros_like(d)
        for q in (d, move, own):
            unit = max(np.abs(q).max() / 32767, 1e-9)
            blob += struct.pack("<f", unit) + np.round(q / unit).astype("<i2").tobytes()
        np.savez(out + f".{key}.npz", p=x + d, f=f, own=own, joints=joints + move, x=x)
    open(out, "wb").write(blob)
    print(f"wrote {out}: {len(blob)} bytes")


if __name__ == "__main__":
    main()
