#!/usr/bin/env python3
"""Cuts two heads at the same places and prints their half widths side by side.

  cargo run --release -p foreplay-fauna --example net -- /tmp/ours.bin wolf
  slices.py /tmp/ours.bin OTHER.glb PLACES.json OUT.png

The other head is any model we may measure: for study only, it never goes into
the repository, and neither do its corners. PLACES.json says where its `nose`
and one `iris` are ([x, y, z] in its own space, y up, z ahead) and the `middle`
(x), and for ours the skull: `big`, `tip`, `lean` and `nose_at` as in its
`Skull`, with the real `nose` and `iris` in skull mm as [out, up, ahead]. Red is
theirs, blue is ours with its fur laid on. Needs numpy and Pillow.
"""
import json
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw


def glb(path):
    d = open(path, "rb").read()
    n = struct.unpack("<I", d[12:16])[0]
    j, bin_ = json.loads(d[20 : 20 + n]), d[28 + n :]

    def read(i, kind, wide):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        at = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(bin_, kind, a["count"] * wide, at).reshape(-1, wide)

    p = j["meshes"][0]["primitives"][0]
    k = j["accessors"][p["indices"]]["componentType"]
    tri = read(p["indices"], {5123: "u2", 5125: "u4"}[k], 1).reshape(-1, 3).astype(int)
    return read(p["attributes"]["POSITION"], "f4", 3).astype(float), tri


def net(path):
    d = open(path, "rb").read()
    n = struct.unpack("<I", d[:4])[0]
    v = np.frombuffer(d, "f4", n * 14, 4).reshape(n, 14)
    # The coat stands off the skin by about this share of its length.
    fur = (v[:, 3:6] * 0.35 + v[:, 6:9] * 0.5) * v[:, 9:10]
    return v[:, :3] + fur, np.frombuffer(d, "u4", -1, 4 + n * 56).reshape(-1, 3)


def cut(p, tri, ahead):
    t = p[tri]
    z = t[:, :, 2] - ahead
    hit = (z.min(1) < 0) & (z.max(1) > 0)
    out = []
    for t, z in zip(t[hit], z[hit]):
        e = [(a, b) for a, b in ((0, 1), (1, 2), (2, 0)) if z[a] * z[b] < 0]
        if len(e) == 2:
            out.append([t[a] + z[a] / (z[a] - z[b]) * (t[b] - t[a]) for a, b in e])
    return np.array(out)[:, :, :2] if out else np.zeros((0, 2, 2))


def wide(s, up):
    a, b = s[:, 0, 1] - up, s[:, 1, 1] - up
    h = a * b < 0
    if not h.any():
        return np.nan
    x = s[h, 0, 0] + a[h] / (a[h] - b[h]) * (s[h, 1, 0] - s[h, 0, 0])
    return (x.max() - x.min()) / 2


def main():
    ours, theirs, places, out = sys.argv[1:5]
    c = json.load(open(places))
    (_, nu, na), (_, iu, ia) = c["nose"], c["iris"]
    p, tri = glb(theirs)
    (_, ny, nz), (_, iy, iz) = c["their_nose"], c["their_iris"]
    big = np.hypot(iu - nu, na - ia) / np.hypot(iy - ny, nz - iz)
    a = np.arctan2(iy - ny, nz - iz) - np.arctan2(iu - nu, na - ia)
    y, z = p[:, 1] - ny, p[:, 2] - nz
    s, k = np.sin(a), np.cos(a)
    them = np.stack([(p[:, 0] - c["middle"]) * big, (k * y + s * z) * big + nu, (k * z - s * y) * big + na], 1)
    q, mine = net(ours)
    y, z = q[:, 1] - c["nose_at"][0], q[:, 2] - c["nose_at"][1]
    s, k = np.sin(c["lean"]), np.cos(c["lean"])
    us = np.stack([q[:, 0], k * y + s * z, k * z - s * y], 1) / c["big"] + [0, c["tip"][1], c["tip"][0]]
    at = np.linspace(na - 20, ia - 82, 11).round()
    ups = np.arange(180, -90, -10)
    pic = Image.new("RGB", (1500, 1120), "white")
    d = ImageDraw.Draw(pic)
    rows = []
    for i, ahead in enumerate(at):
        x0, y0 = i % 4 * 375 + 187, i // 4 * 373 + 230
        d.text((x0 - 20, y0 - 215), f"ahead {ahead:.0f}", fill="black")
        d.line((x0 - 180, y0, x0 + 180, y0), fill=(210, 210, 210))
        pair = cut(them, tri, ahead), cut(us, mine, ahead)
        for seg, ink in zip(pair, ("red", "blue")):
            for m in seg[np.abs(seg).max((1, 2)) < 230]:
                d.line([(x0 + x * 1.1, y0 - y * 1.1) for x, y in m], fill=ink, width=2)
        rows.append([[wide(seg, u) for u in ups] for seg in pair])
    pic.save(out)
    print("  up" + "".join(f"{a:9.0f}" for a in at) + "   ahead; theirs/ours")
    for i, u in enumerate(ups):
        print(f"{u:4d}" + "".join(f"  {r[0][i]:3.0f}/{r[1][i]:3.0f}".replace("nan", "  .") for r in rows))


if __name__ == "__main__":
    main()
