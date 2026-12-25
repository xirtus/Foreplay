#!/usr/bin/env python3
"""Lay any animal of the portraits over a photograph, from the photograph's camera.

  DUMP=wolf.f32 portrait x.png wolf-head 400 1     every triangle, once
  overlay.py views wolf.f32 OUT.png YAW,PITCH...    ours, with a grid to read places from
  overlay.py lay wolf.f32 marks.json OUT.png        photograph | ours | half and half
  overlay.py from wolf.f32 marks.json NAME          FROM= for `portrait`, and the size to ask for

marks.json: {"middle": [x, y, z], "high": 300,
             "places": {"tip": [x, y, z], "eyel": ...},
             "photos": {"NAME": {"file": "a.jpg", "box": [x0, y0, x1, y1],
                                 "marks": {"tip": [u, v], ...}, "far": 25}}}
`places` are in the animal's own units, read with `views` (which prints them for
every `PICK=u,v u,v`). `box` is the part of the photograph that counts, in
shares of it; `marks` are pixels in that part when it is 900 high. `far` is how
many times the height of the picture the camera stood away. `turn`: [yaw, pitch]
and `sure`, degrees, where the marks alone do not fix it, as in a side view: few
marks near one plane fit two cameras. Photographs are
looked at only, they never go into the repository. Needs numpy, scipy, numba
and Pillow.
"""
import json
import os
import sys

import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro


def load(path):
    a = np.fromfile(path, np.float32).reshape(-1, 13)
    return a[:, :9].reshape(-1, 3, 3), a[:, 9:12], a[:, 12]


@nb.njit(cache=True)
def fill(q, col, w, h):
    """The nearest triangle at every pixel, lit from the camera."""
    z = np.full((h, w), -1e9, np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for i in range(len(q)):
        x0, y0, z0 = q[i, 0]
        x1, y1, z1 = q[i, 1]
        x2, y2, z2 = q[i, 2]
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if d == 0:
            continue
        xa, xb = min(x0, x1, x2), max(x0, x1, x2)
        ya, yb = min(y0, y1, y2), max(y0, y1, y2)
        if xb < 0 or yb < 0 or xa >= w or ya >= h:
            continue
        a, b = max(0, int(np.ceil(xa - 0.5))), min(w - 1, int(np.floor(xb - 0.5)))
        c, e = max(0, int(np.ceil(ya - 0.5))), min(h - 1, int(np.floor(yb - 0.5)))
        if a > b or c > e:
            # Smaller than a pixel: it counts where its middle lies.
            u, v = int((x0 + x1 + x2) / 3), int((y0 + y1 + y2) / 3)
            m = (z0 + z1 + z2) / 3
            if 0 <= u < w and 0 <= v < h and m > z[v, u]:
                z[v, u] = m
                img[v, u] = col[i]
            continue
        for v in range(c, e + 1):
            for u in range(a, b + 1):
                px, py = u + 0.5, v + 0.5
                s = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / d
                t = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / d
                if s < 0 or t < 0 or s + t > 1:
                    continue
                m = z0 + s * (z1 - z0) + t * (z2 - z0)
                if m > z[v, u]:
                    z[v, u] = m
                    img[v, u] = col[i]
    return img, z


class Cam:
    """R has right, up and back as rows; `to` is the middle of the picture."""

    def __init__(self, r, to, high, far):
        self.r, self.to, self.high, self.far = r, np.asarray(to, float), high, far * high

    def see(self, p, w, h):
        q = (p - self.to.astype(p.dtype)) @ self.r.T.astype(p.dtype)
        k = h / self.high * self.far / (self.far - q[..., 2])
        out = q.copy()
        out[..., 0] = w / 2 + q[..., 0] * k
        out[..., 1] = h / 2 - q[..., 1] * k
        return out

    def back(self, u, v, z, w, h):
        k = self.high / h * (self.far - z) / self.far
        q = np.array([(u - w / 2) * k, (h / 2 - v) * k, z])
        return q @ self.r + self.to


def draw(tris, cam, w, h):
    p, col, _ = tris
    q = cam.see(p.reshape(-1, 3), w, h).reshape(-1, 3, 3)
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    size = np.linalg.norm(n, axis=1) + 1e-12
    # Its pixels are not its units; near enough to see the shape.
    lit = 0.35 + 0.65 * np.abs(n[:, 2]) / size
    img, z = fill(q.astype(np.float32), (col * lit[:, None]).astype(np.float32), w, h)
    on = z > -1e8
    img = np.clip(img * float(os.environ.get("LIGHT", 1.2)), 0, 1) ** (1 / 2.2)
    img[~on] = 0.55
    return (img * 255).astype(np.uint8), z, on


def look(yaw, pitch):
    """From ahead at yaw 0, from its left at 90."""
    y, p = np.radians([yaw, pitch])
    b = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    r = np.cross([0, 1, 0], b)
    r /= np.linalg.norm(r)
    return np.array([r, np.cross(b, r), b])


def grid(im, step=50):
    d = ImageDraw.Draw(im, "RGBA")
    for v in range(0, max(im.size), step):
        ink = (255, 0, 255, 120 if v % 100 == 0 else 45)
        d.line((v, 0, v, im.height), fill=ink)
        d.line((0, v, im.width, v), fill=ink)
        if v % 100 == 0:
            d.text((v + 2, 1), str(v), fill=(255, 255, 0))
            d.text((1, v + 1), str(v), fill=(255, 255, 0))
    return im


def photo(one, high=900):
    im = ImageOps.exif_transpose(Image.open(one["file"])).convert("RGB")
    a, b, c, d = one.get("box", [0, 0, 1, 1])
    im = im.crop([round(v) for v in (a * im.width, b * im.height, c * im.width, d * im.height)])
    if one.get("flip"):
        im = ImageOps.mirror(im)
    return im.resize((round(im.width * high / im.height), high), Image.LANCZOS)


def solve(m, one, w, h=900):
    """The camera of a photograph from places seen on it."""
    names = [k for k in one["marks"] if k in m["places"]]
    p = np.array([m["places"][k] for k in names], float)
    uv = np.array([one["marks"][k] for k in names], float)
    weigh = np.array([one.get("weigh", {}).get(k, 1.0) for k in names])[:, None]
    far, turn = one.get("far", 25), one.get("turn")

    def cam(t):
        return Cam(Ro.from_rotvec(t[:3]).as_matrix(), t[3:6] * m["high"] + m["middle"], np.exp(t[6]) * m["high"], far)

    def off(t):
        pr = t[3:6] @ Ro.from_rotvec(t[:3]).as_matrix()[2]
        out = np.append(((cam(t).see(p, w, h)[:, :2] - uv) * weigh).ravel() / 10, pr)
        if turn is not None:
            b = Ro.from_rotvec(t[:3]).as_matrix()[2]
            a = np.arctan2(b[0], b[2]) - np.radians(turn[0])
            a = np.degrees(np.arctan2(np.sin(a), np.cos(a)))
            pitch = np.degrees(np.arcsin(np.clip(b[1], -1, 1))) - (turn[1] if len(turn) > 1 else 0)
            out = np.append(out, np.array([a, pitch]) / one.get("sure", 3))
        return out

    best = None
    for yaw in range(-180, 180, 30):
        for pitch in (-20, 20):
            t = np.concatenate([Ro.from_matrix(look(yaw, pitch)).as_rotvec(), [0, 0, 0, 0.3]])
            f = least_squares(off, t, max_nfev=60)
            if best is None or f.cost < best.cost:
                best = f
    c = cam(best.x)
    miss = c.see(p, w, h)[:, :2] - uv
    b = c.r[2]
    print(f"yaw {np.degrees(np.arctan2(b[0], b[2])):.0f} pitch {np.degrees(np.arcsin(b[1])):.0f},",
          "misses:", ", ".join(f"{n} {x:.0f} {y:.0f}" for n, (x, y) in zip(names, miss)))
    return c


def main():
    what, path = sys.argv[1:3]
    if what == "views":
        tris = load(path)
        mid = [float(v) for v in os.environ["MIDDLE"].split(",")]
        high = float(os.environ["HIGH"])
        all_ = []
        for i, s in enumerate(sys.argv[4:]):
            cam = Cam(look(*map(float, s.split(","))), mid, high, 25)
            img, z, _ = draw(tris, cam, 900, 900)
            all_.append(grid(Image.fromarray(img)))
            for q in os.environ.get("PICK", "").split(";")[i].split() if "PICK" in os.environ else []:
                u, v = map(int, q.split(","))
                print(s, q, cam.back(u + 0.5, v + 0.5, z[v, u], 900, 900).round(2).tolist())
        b = Image.new("RGB", (900 * len(all_), 900))
        for i, a in enumerate(all_):
            b.paste(a, (900 * i, 0))
        return b.save(sys.argv[3])
    m = json.load(open(sys.argv[3]))
    if what == "from":
        one = m["photos"][sys.argv[4]]
        im = photo(one)
        c = solve(m, one, *im.size)
        n = [*c.r[0], *c.r[1], *c.to, c.high, c.far]
        print(",".join(f"{v:.5f}" for v in n), *im.size)
        return
    tris = load(path)
    rows = []
    for name, one in m["photos"].items():
        if len(sys.argv) > 5 and name not in sys.argv[5:]:
            continue
        im = photo(one)
        print(name, end=": ")
        img, _, on = draw(tris, solve(m, one, *im.size), *im.size)
        ours = Image.fromarray(img)
        half = Image.blend(im, ours, 0.5)
        edge = on ^ (np.roll(on, 2, 0) & np.roll(on, -2, 0) & np.roll(on, 2, 1) & np.roll(on, -2, 1) & on)
        line = np.asarray(im).copy()
        line[edge] = (255, 40, 200)
        rows.append([Image.fromarray(line), ours, half])
    b = Image.new("RGB", (max(3 * r[0].width for r in rows), 900 * len(rows)))
    for y, r in enumerate(rows):
        for x, a in enumerate(r):
            b.paste(a, (x * r[0].width, 900 * y))
    b.save(sys.argv[4])


if __name__ == "__main__":
    main()
