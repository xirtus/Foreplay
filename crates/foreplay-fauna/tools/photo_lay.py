#!/usr/bin/env python3
"""Lays our own animal over a photograph, from where the photograph was taken.

  photo_lay.py camera lay.json          SHOT for the `portrait` example, and how far
                                        each point misses, in pixels of the photograph
  photo_lay.py blend lay.json OURS OUT  photograph, ours, both half and half, and the
                                        photograph with the outline of ours on it

lay.json: `photo`, `points` (names, each the place in space that `PROBE=X,Y;X,Y`
prints for the pixels of one of our pictures) and `marks` (the same names,
where they are on the photograph, in pixels). `crop` [left, top, right, bottom]
is what is drawn, four wide for three high. `far` is a guess of how far off the camera was, in the
animal's own units; `hold` is how much it counts (5). Marks named with a ! are
measured but do not steer the camera. Needs numpy and Pillow.
"""
import json
import sys

import numpy as np
from PIL import Image, ImageFilter


def turn(r):
    a = np.linalg.norm(r)
    if a < 1e-9:
        return np.eye(3)
    x, y, z = r / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def least(t, f, rounds):
    lam, r = 1e-2, f(t)
    for _ in range(rounds):
        j = np.stack([(f(t + h) - r) / 1e-5 for h in np.eye(len(t)) * 1e-5], 1)
        a, g = j.T @ j, j.T @ r
        for _ in range(8):
            d = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-9), -g)
            r2 = f(t + d)
            if r2 @ r2 < r @ r:
                t, r, lam = t + d, r2, lam * 0.3
                break
            lam *= 4
        else:
            break
    return t, r @ r


def solve(lay):
    names = [n for n in lay["marks"] if n.strip("!") in lay["points"]]
    x = np.array([lay["points"][n.strip("!")] for n in names], float)
    at = np.array([lay["marks"][n] for n in names], float)
    use = np.array([0.0 if n.endswith("!") else 1.0 for n in names])[:, None]
    l, t, r, b = lay["crop"]
    mid, high = np.array([(l + r) / 2, (t + b) / 2]), b - t
    c = x.mean(0)
    size = np.linalg.norm(x - c, axis=1).max()
    far0 = lay.get("far", 6 * size)

    # Turn, log of the distance, log of the view, and a shift.
    def seen(p, base):
        rot = turn(p[:3]) @ base
        far = np.exp(p[3])
        q = (x - c) @ rot.T + [p[5] * size, p[6] * size, 0]
        s = high / np.exp(p[4])
        z = far - q[:, 2]
        return mid + np.stack([q[:, 0], -q[:, 1]], 1) / z[:, None] * s, rot, far

    best = None
    for yaw in range(0, 360, 30):
        for pitch in (-60, -30, 0, 30, 60):
            a, b2 = np.radians([yaw, pitch])
            base = turn(np.array([b2, 0, 0])) @ turn(np.array([0, a, 0]))

            def f(p):
                p = np.clip(p, -12, 12)
                off = (seen(p, base)[0] - at) * use / high * 100
                return np.append(off.ravel(), (p[3] - np.log(far0)) * lay.get("hold", 5))

            p, e = least(np.array([0, 0, 0, np.log(far0), np.log(2 * size / far0), 0, 0], float), f, 60)
            if best is None or e < best[0]:
                best = (e, p, base)
    _, p, base = best
    uv, rot, far = seen(p, base)
    eye = c + rot.T @ np.array([-p[5] * size, -p[6] * size, far])
    like = [*eye, *(-rot[2]), *rot[1], np.exp(p[4])]
    return ",".join(f"{v:.6f}" for v in like), names, uv - at, far


np.seterr(all="ignore")


def main():
    what, path = sys.argv[1:3]
    lay = json.load(open(path))
    l, t, r, b = lay["crop"]
    if what == "camera":
        like, names, off, far = solve(lay)
        print("SHOT=" + like)
        print(f"{far:.2f} off", file=sys.stderr)
        for n, (u, v) in zip(names, off):
            print(f"  {n}: ours {abs(u):.0f} px {'right' if u > 0 else 'left'}, {abs(v):.0f} {'low' if v > 0 else 'high'}", file=sys.stderr)
        return
    ours = Image.open(sys.argv[3]).convert("RGB")
    real = Image.open(lay["photo"]).convert("RGB").crop((l, t, r, b)).resize(ours.size, Image.LANCZOS)
    line = ours.convert("L").filter(ImageFilter.GaussianBlur(1.2)).filter(ImageFilter.FIND_EDGES)
    line = line.point(lambda v: 255 if v > 14 else 0)
    drawn = real.copy()
    drawn.paste((255, 60, 0), mask=line)
    w, h = ours.size
    sheet = Image.new("RGB", (2 * w, 2 * h))
    for i, im in enumerate([real, ours, Image.blend(real, ours, 0.5), drawn]):
        sheet.paste(im, (i % 2 * w, i // 2 * h))
    sheet.save(sys.argv[4])


if __name__ == "__main__":
    main()
