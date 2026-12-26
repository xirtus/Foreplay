#!/usr/bin/env python3
"""Lays a fish, lobster or crab of ours over a photograph, from the photograph's own camera.

  lay_over.py grid PHOTO OUT [mirror] [X Y W H]   a grid over (a piece of) it, to read marks from
  lay_over.py show marks/fish/NAME.json PHOTO PROGRAM OUT [X Y W H] [WIDTH RAYS]
                                                  photo, both half and half, ours

PROGRAM is the built example `portrait`. A marks file says of which kind and
photograph it is, whether the photograph is mirrored first (the fish must look
left), and where the places that `portrait - NAME-marks 0 0` lists lie on it.
The misses are in hundredths of the length from the snout to the root of the
tail. A mark that a fish can move (a fin tip) goes under `loose`: it is
measured but does not turn the camera. A crab or lobster
needs `"start"`: about how it is turned to the lens, in degrees (way, tip,
lean): [0, 0, 0] looks at the lens, [0, 90, 0] shows its back. `"hide": "limbs"` leaves out
claws and legs that hold otherwise. `"day": true` lights ours as on land, for
a photograph of one out of the water. `"set": {"HIGH": 0.6}` puts it in the pose
of the photograph by the dials that its example has, and `"SUN": "-0.4,0.1,1"`
turns the light, seen from the lens. Photographs stay out of the repository.
Needs numpy and Pillow.

A fish also knows `BACK` (the colour of the water behind it), `TINT` (the colour
of the lamp) and `FAR` (how its far breast fin is held: turned forward, swung out).
`LAMPS` lights it by a diver's flash instead of from above: for each lamp the way
to it, half its width in degrees and its power, with semicolons between.
"""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from photo_points import least, turn


def load(path, mirror):
    im = Image.open(path).convert("RGB")
    return im.transpose(Image.FLIP_LEFT_RIGHT) if mirror else im


def grid(path, out, *rest):
    mirror = "mirror" in rest
    part = [float(v) for v in rest if v != "mirror"]
    im = load(path, mirror)
    x, y, w, h = part or (0, 0, *im.size)
    k = 1300 / max(w, 1.3 * h)
    im = im.crop((x, y, x + w, y + h)).resize((round(w * k), round(h * k)), Image.BICUBIC)
    step = next(s for s in (5, 10, 20, 50, 100) if s * k >= 32)
    d = ImageDraw.Draw(im, "RGBA")
    for axis, start, long in ((0, x, w), (1, y, h)):
        v = -(-start // step) * step
        while v < start + long:
            at = (v - start) * k
            line = (at, 0, at, im.height) if axis == 0 else (0, at, im.width, at)
            bold = v % (2 * step) == 0
            d.line(line, fill=(255, 0, 255, 150 if bold else 60))
            if bold:
                d.text((at + 2, 1) if axis == 0 else (1, at + 1), f"{v:.0f}", fill=(255, 255, 0))
            v += step
    im.save(out, quality=88)


def bent(p, swing):
    """As the example bends it: the tail swings, the head a little."""
    t = np.maximum(p[:, 0] - 0.28, 0)
    ahead = np.maximum(0.28 - p[:, 0], 0)
    z = swing * (1.5 * t * t * np.cos(2.6 * t) + 0.06 * ahead)
    return p + np.stack([0 * z, 0 * z, z], 1) - np.array([0.45, 0, 0])


def solve(ours, theirs, held, said_turn=0.12):
    size = np.ptp(theirs[:, 0]) / np.ptp(ours[:, 0])
    mid = theirs.mean(0)

    def seen(c):
        q = bent(ours, c[6]) @ turn(*c[:3]).T * np.exp(c[3])
        return np.stack([c[4] + q[:, 0], c[5] - q[:, 1]], 1)

    def miss(c):
        off = (seen(c) - theirs)[held] / np.exp(c[3])
        # It takes more than a small miss to turn or bend it.
        return np.concatenate([off.ravel(), said_turn * c[:2], [0.10 * c[6]]])

    best = min(
        (least(np.array([y, 0.0, 0.0, np.log(size), *mid, s]), miss, 200) for y in (-0.4, 0.0, 0.4) for s in (-0.2, 0.2)),
        key=lambda c: (miss(c) ** 2).sum(),
    )
    return best, (seen(best) - theirs) / np.exp(best[3])


def solve_near(ours, theirs, held, part, said_turn, start):
    """A lens near the animal, that looks at the middle of `part`."""
    x, y, w, h = part
    axis = np.array([x + w / 2, y + h / 2])
    unit = np.ptp(ours, axis=0).max()
    ours = (ours - ours[held].mean(0)) / unit

    # How large it is and how near the lens stay within reason.
    def scale(c):
        return np.exp(size + np.tanh(c[3]))

    def lens_of(c):
        return np.exp(1.9 + 1.2 * np.tanh(c[6]))

    def seen(c):
        q = ours @ turn(*c[:3]).T
        lens = lens_of(c)
        near = lens / (lens - q[:, 2])
        at = np.stack([c[4] + q[:, 0], c[5] - q[:, 1]], 1) * near[:, None]
        return axis + scale(c) * at

    def miss(c):
        off = (seen(c) - theirs)[held] / scale(c)
        return np.concatenate([off.ravel(), said_turn * (c[:3] - best0), 0.01 * c[[3, 6]]])

    size = np.log(np.ptp(theirs[held], axis=0).max() / np.ptp(ours[held], axis=0).max())
    best0 = np.radians(start)
    c = least(np.array([*best0, 0.0, 0.0, 0.0, 0.0]), miss, 300)
    off = (seen(c) - theirs) / scale(c)
    return np.array([*c[:3], np.log(scale(c)), c[4], c[5], np.log(lens_of(c))]), off, unit


def show(marks, photo, program, out, *rest):
    rest = [float(v) for v in rest]
    width, rays = (int(v) for v in (rest[4:6] or (620, 10)))
    said = json.load(open(marks))
    dials = {**{k: str(v) for k, v in said.get("set", {}).items()}, **os.environ}
    lines = subprocess.run([program, "-", said["kind"] + "-marks", "0", "0"], env=dials, capture_output=True, text=True).stdout
    places = {}
    for line in lines.splitlines():
        word = line.split()
        if word[:1] == ["mark"]:
            places[word[1]] = [float(v) for v in word[2:]]
    loose = said.get("loose", {})
    both = {**said["marks"], **loose}
    names = list(both)
    ours = np.array([places[n] for n in names])
    theirs = np.array([both[n] for n in names], float)
    held = np.array([n not in loose for n in names])
    im = load(photo, said.get("mirror"))
    part = rest[:4] if len(rest) >= 4 and rest[2] > 0 else (0, 0, *im.size)
    x, y, w, h = part
    if "near" in places:
        cam, off, unit = solve_near(ours, theirs, held, part, said.get("stiff", 0.02), said["start"])
    else:
        cam, off = solve(ours, theirs, held, said.get("stiff", 0.12))
    big = np.exp(cam[3])
    print(f"turned {np.degrees(cam[0]):.0f} tipped {np.degrees(cam[1]):.0f} leaning {np.degrees(cam[2]):.0f} bent or near {cam[6]:.2f}, {big:.0f} px long")
    for n, o, tight in zip(names, off, held):
        print(f"{'' if tight else '~'}{n} {100 * o[0]:+.1f} {-100 * o[1]:+.1f}", end="; ")
    print(f"\nmean miss {100 * np.linalg.norm(off[held], axis=1).mean():.2f}")
    like = [*turn(*cam[:3]).ravel(), big, cam[4], cam[5], cam[6], *part]
    if "near" in places:
        # The turn, pixels for a unit, where the middle is, how near the lens,
        # the piece, the middle and the unit in millimetres.
        like = [*turn(*cam[:3]).ravel(), big, cam[4], cam[5], np.exp(cam[6]), *part, *ours[held].mean(0), unit]
    env = {**dials, "LIKE": ",".join(f"{v:.6f}" for v in like)}
    if said.get("day"):
        env["DAY"] = "1"
    env["HIDE"] = said.get("hide", "")
    subprocess.run([program, out + ".png", said["kind"] + "-like", str(width), str(rays)], env=env, check=True, capture_output=True)
    ours = Image.open(out + ".png").convert("RGB")
    real = im.crop((x, y, x + w, y + h)).resize(ours.size, Image.BICUBIC)
    wide = ours.width / ours.height > 1.7
    board = Image.new("RGB", (ours.width, 3 * ours.height) if wide else (3 * ours.width, ours.height))
    for i, p in enumerate((real, Image.blend(real, ours, 0.5), ours)):
        board.paste(p, (0, i * ours.height) if wide else (i * ours.width, 0))
    board.save(out, quality=90)


if __name__ == "__main__":
    {"grid": grid, "show": show}[sys.argv[1]](*sys.argv[2:])
