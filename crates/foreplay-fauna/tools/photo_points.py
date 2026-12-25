#!/usr/bin/env python3
"""One 3D shape from marks on many photographs, and how far our animal is off.

  photo_points.py grid PICTURE OUT.png      a grid over a picture, to read marks from
  photo_points.py solve marks/wolf.json     the shape in skull millimetres
  photo_points.py miss marks/wolf.json      the same marks on our own pictures
  photo_points.py camera marks/wolf.json I 584 880 0.7698,0.7914,0.0698,0.00112,31,8
                                            CAMERA for the example's view NAME-like, which
                                            draws ours from where photograph I was taken: its
                                            size, then nose, lean, big and tip of the Skull

A marks file holds `guess` (each point as [out, up, ahead] in mm, from the
model or a skull), `photos` (for each photograph the points seen on it, in
pixels) and `ours` (the same for our own renders). A point off the middle has
an l or r after its name: r is the side at the right of the picture. The two
halves of the animal are taken as equal. `loose` lists points that move from
one animal to the next, such as ears. `bony` are the points that hold the
result in the frame of the guess. Needs numpy, and Pillow for `grid`.
"""
import json
import sys

import numpy as np


def grid(src, out, size=880):
    from PIL import Image, ImageDraw

    im = Image.open(src).convert("RGB")
    k = size / max(im.size)
    im = im.resize((round(im.width * k), round(im.height * k)), Image.BICUBIC)
    d = ImageDraw.Draw(im, "RGBA")
    for v in range(0, size, 50):
        ink = (255, 0, 255, 130 if v % 100 == 0 else 55)
        d.line((v, 0, v, size), fill=ink)
        d.line((0, v, size, v), fill=ink)
        if v % 100 == 0:
            d.text((v + 2, 1), str(v), fill=(255, 255, 0))
            d.text((1, v + 1), str(v), fill=(255, 255, 0))
    im.save(out)


def turn(yaw, pitch, roll):
    c, s = np.cos, np.sin
    y = np.array([[c(yaw), 0, s(yaw)], [0, 1, 0], [-s(yaw), 0, c(yaw)]])
    p = np.array([[1, 0, 0], [0, c(pitch), -s(pitch)], [0, s(pitch), c(pitch)]])
    r = np.array([[c(roll), -s(roll), 0], [s(roll), c(roll), 0], [0, 0, 1]])
    return r @ p @ y


def project(x, cam):
    """A camera is yaw, pitch, roll, log of pixels per mm, and a shift."""
    q = x @ turn(*cam[:3]).T
    s = np.exp(cam[3])
    return np.stack([cam[4] + s * q[:, 0], cam[5] - s * q[:, 1]], 1)


def least(t, f, rounds):
    """Levenberg and Marquardt's least squares."""
    lam, r = 1e-2, f(t)
    for _ in range(rounds):
        j = np.empty((len(r), len(t)))
        for k in range(len(t)):
            h = 1e-4 * max(1, abs(t[k]))
            d = t.copy()
            d[k] += h
            j[:, k] = (f(d) - r) / h
        a, g, done = j.T @ j, j.T @ r, True
        for _ in range(8):
            d = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-9), -g)
            r2 = f(t + d)
            if r2 @ r2 < r @ r:
                done = (r @ r - r2 @ r2) < 1e-5 * (r @ r)
                t, r, lam = t + d, r2, lam * 0.3
                break
            lam *= 4
        if done:
            break
    return t


class Marks:
    def __init__(self, path):
        d = json.load(open(path))
        self.names = list(d["guess"])
        self.x0 = np.array([d["guess"][k] for k in self.names], float)
        self.loose, self.bony = set(d.get("loose", [])), d["bony"]
        self.middle = np.array([v[0] == 0 for v in d["guess"].values()])
        self.photos, self.ours = d["photos"], d.get("ours", {})

    def seen(self, marks):
        """Which point each mark is, its side, where it lies and its weight."""
        j, side, at, w = [], [], [], []
        for k, uv in marks.items():
            name = k if k in self.names else k[:-1]
            j.append(self.names.index(name))
            side.append(0 if name == k else 1 if k[-1] == "r" else -1)
            at.append(uv)
            w.append(0.45 if name in self.loose else 1.0)
        return np.array(j), np.array(side, float), np.array(at, float), np.array(w)[:, None]

    def camera(self, x, marks):
        j, side, at, w = self.seen(marks)
        p = x[j].copy()
        p[:, 0] *= side
        best = None
        for yaw in (-75, -45, -20, 0, 20, 45, 75):
            for pitch in (-10, 10, 30):
                c = np.array([*np.radians([yaw, pitch]), 0, np.log(2.2), 0, 0])
                c[4:] = at.mean(0) - project(p, c).mean(0)

                def f(c):
                    return ((project(p, c) - at) * w).ravel() / 10

                c = least(c, f, 25)
                e = f(c) @ f(c)
                if best is None or e < best[0]:
                    best = (e, c)
        return best[1]

    def solve(self):
        seen = [self.seen(m) for m in self.photos.values()]
        n = len(self.names)
        sig = np.array([25.0 if k in self.loose else 8.0 for k in self.names])[:, None]

        def res(t, prior=True):
            x, cams = t[: 3 * n].reshape(-1, 3), t[3 * n :].reshape(-1, 6)
            out = []
            for (j, side, at, w), c in zip(seen, cams):
                p = x[j].copy()
                p[:, 0] *= side
                # In pixels: divided by the scale, the shape would shrink to nothing.
                out.append(((project(p, c) - at) * w).ravel() / 8)
            if prior:
                q = (x - self.x0) / sig * 0.7
                q[self.middle, 0] = x[self.middle, 0] * 10
                out.append(q.ravel())
            return np.concatenate(out)

        t = [self.x0.ravel()] + [self.camera(self.x0, m) for m in self.photos.values()]
        t = least(np.concatenate(t), res, 40)
        off = np.abs(res(t, False)).mean() * 8
        x = t[: 3 * n].reshape(-1, 3)
        # Laid over the guess by its bony points: size, then turn in the middle plane.
        i = [self.names.index(k) for k in self.bony]
        a, b = x[i, 2] + 1j * x[i, 1], self.x0[i, 2] + 1j * self.x0[i, 1]
        far = lambda v: np.abs(v - v.mean()).sum()
        k = far(b) / far(a)
        z = ((b - b.mean()) * np.conj(a - a.mean())).sum()
        z *= k / abs(z)
        q = (x[:, 2] + 1j * x[:, 1] - a.mean()) * z + b.mean()
        return np.stack([x[:, 0] * k, q.imag, q.real], 1), off


def main():
    what, path = sys.argv[1:3]
    if what == "grid":
        return grid(path, sys.argv[3])
    m = Marks(path)
    x, off = m.solve()
    print(f"{len(m.photos)} photographs, mean miss {off:.1f} pixels")
    if what == "camera":
        c = m.camera(x, m.photos[sys.argv[3]])
        w, h = map(float, sys.argv[4:6])
        ny, nz, lean, big, ty, tz = map(float, sys.argv[6].split(","))
        r, s = turn(*c[:3]), np.exp(c[3])
        # The middle of the picture, as far off as the eyes are.
        eye = "IC" if "IC" in m.names else "EY"
        q = np.array([(w / 2 - c[4]) / s, (c[5] - h / 2) / s, (r @ x[m.names.index(eye)])[2]])
        co, si = np.cos(lean), np.sin(lean)
        rest = lambda v: [v[0], co * v[1] - si * v[2], co * v[2] + si * v[1]]
        at = np.array(rest(r.T @ q - [0, ty, tz])) * big + [0, ny, nz]
        print(",".join(f"{v:.5f}" for v in [*rest(r[2]), *rest(r[1]), *at, h / s * big]))
        return
    if what == "solve":
        for k, was, now in zip(m.names, m.x0, x):
            print(f"{k}: out {now[0]:.0f} up {now[1]:.0f} ahead {now[2]:.0f}   from the guess {(now - was).round(0)}")
        return
    for view, marks in m.ours.items():
        c = m.camera(x, marks)
        j, side, at, _ = m.seen(marks)
        p = x[j].copy()
        p[:, 0] *= side
        r = (at - project(p, c)) / np.exp(c[3])
        print(f"{view}: yaw {np.degrees(c[0]):.0f} pitch {np.degrees(c[1]):.0f}, mean miss {np.hypot(*r.T).mean():.1f} mm")
        for k, (u, v) in zip(marks, r):
            print(f"   {k}: {u:.0f} mm too far right, {v:.0f} too low")


if __name__ == "__main__":
    main()
