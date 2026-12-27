#!/usr/bin/env python3
"""A cat's face beside the photograph it is matched to, from the same camera.

  cat_face.py photo CAT DIR                      fetches the photograph into DIR
  cat_face.py like CAT DIR PORTRAIT OUT.jpg      photograph, ours, both half and half
  cat_face.py marks CAT DIR OUT.jpg              where the marks of src/mask.rs lie on
                                                 the photograph and on our last `like`
  cat_face.py grid CAT DIR X0 Y0 X1 Y1 OUT.png   a piece, large, with a grid to read from
  cat_face.py trace CAT DIR PORTRAIT LINES.txt   lines read off that grid as Rust strokes
  cat_face.py camera CAT SEEN.json               the camera of another photograph

CAT is a name of marks/cats.json, which says whose the photograph is. DIR has to
lie outside the repository: no photograph goes in. PORTRAIT is the program of
`--example portrait`. All places are pixels of the cut photograph, 1000 by 1000.

`like` draws a quick picture. More: `RAYS=40 SIZE=900 FULL=1`. `ZOOM=X,Y,HEIGHT`
draws a piece of it, `AS=whitetiger` another animal with the same face.

A line of LINES.txt is how broad the mark is, then its places from one end to the
other: `17 362,254 395,232 430,214`. Everything after a # is left out.

SEEN.json names marks and where they are: `{"innerl": [400, 490], "tip": ...}`,
with l or r after the name for the left or right side of the picture. Needs
numpy and Pillow.
"""
import json
import os
import re
import subprocess
import sys
import urllib.request

import numpy as np
from PIL import Image, ImageDraw

import photo_points as points

HERE = os.path.dirname(os.path.abspath(__file__))
SIZE = 1000
# The marks of src/mask.rs in their order.
NAMES = (
    "tip top foot wing inner outer iris lip corner brow pad mid head chin "
    "cheek crown jaw chside back temple"
).split()


def about(cat):
    with open(os.path.join(HERE, "marks", "cats.json"), encoding="utf-8") as f:
        return json.load(f)[cat]


def marks(cat):
    """Its marks as out, up and ahead in its own millimetres."""
    with open(os.path.join(HERE, "..", "src", "mask.rs"), encoding="utf-8") as f:
        text = re.search(cat.upper() + r"_MARKS: Marks = (\[.*?\]);", f.read(), re.S).group(1)
    m = np.array(json.loads(re.sub(r",\s*\]", "]", text)))
    return m[:, [0, 2, 1]]


def picture(cat, where):
    return Image.open(os.path.join(where, cat + ".png")).convert("RGB")


def photo(cat, where):
    if os.path.realpath(where).startswith(os.path.realpath(os.path.join(HERE, "../../..")) + os.sep):
        sys.exit("photographs stay outside the repository")
    os.makedirs(where, exist_ok=True)
    a = about(cat)
    raw = os.path.join(where, cat + "-whole")
    with urllib.request.urlopen(a["photo"], timeout=60) as r, open(raw, "wb") as f:
        f.write(r.read())
    x, y, wide = a["crop"]
    im = Image.open(raw).convert("RGB")
    im = im.transform((SIZE, SIZE), Image.AFFINE, (wide / SIZE, 0, x, 0, wide / SIZE, y), Image.BICUBIC)
    im.save(os.path.join(where, cat + ".png"))
    print(f"{a['author']}, {a['licence']}, {a['page']}")


def window():
    return [float(v) for v in os.environ.get("ZOOM", f"{SIZE / 2},{SIZE / 2},{SIZE}").split(",")]


def draw(cat, program, out, wide, rays, **more):
    face = ",".join(f"{v:.5f}" for v in [*about(cat)["camera"], *window()])
    env = dict(os.environ, FACE=face, **more)
    if "FULL" not in env:
        env["DRAFT"] = "1"
    who = os.environ.get("AS", cat) + "-like"
    said = subprocess.run([program, out, who, str(wide), str(rays)], env=env, capture_output=True, text=True)
    if said.returncode:
        sys.exit(said.stderr)
    return said.stdout


def like(cat, where, program, out):
    high = int(os.environ.get("SIZE", 600))
    ours = os.path.join(where, cat + "-ours.png")
    # The soft light under clouds, which most of the photographs have.
    soft = {} if cat in ("lion", "tiger", "leopard") or "SUN" in os.environ else {"CLOUDY": "1"}
    said = draw(cat, program, ours, round(high * 4 / 3), os.environ.get("RAYS", "10"), **soft)
    lean = float(re.search(r"turn the picture by (\S+)", said).group(1))
    im = Image.open(ours).convert("RGB").rotate(lean, Image.BICUBIC)
    side = (im.width - im.height) // 2
    im = im.crop((side, 0, side + im.height, im.height)).resize((high, high), Image.BICUBIC)
    im.save(ours)
    x, y, tall = window()
    ph = picture(cat, where).crop([round(v) for v in (x - tall / 2, y - tall / 2, x + tall / 2, y + tall / 2)])
    ph = ph.resize((high, high), Image.BICUBIC)
    sheet = Image.new("RGB", (3 * high, high))
    for i, part in enumerate((ph, im, Image.blend(ph, im, 0.5))):
        sheet.paste(part, (i * high, 0))
    sheet.save(out, quality=92)


def show(cat, where, out):
    sheet = [picture(cat, where)]
    ours = os.path.join(where, cat + "-ours.png")
    if os.path.exists(ours):
        sheet.append(Image.open(ours).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))
    m = marks(cat)
    whole = Image.new("RGB", (SIZE * len(sheet), SIZE))
    for i, im in enumerate(sheet):
        d = ImageDraw.Draw(im)
        for side in (1, -1):
            for name, (x, y) in zip(NAMES, points.project(m * [side, 1, 1], about(cat)["camera"])):
                d.line((x - 5, y, x + 5, y), fill="cyan", width=2)
                d.line((x, y - 5, x, y + 5), fill="cyan", width=2)
                if side == 1:
                    d.text((x + 6, y - 5), name, fill="yellow", stroke_width=1, stroke_fill="black")
        whole.paste(im, (i * SIZE, 0))
    whole.save(out, quality=92)


def grid(cat, where, x0, y0, x1, y1, out):
    box = [int(v) for v in (x0, y0, x1, y1)]
    k = 1000 / max(box[2] - box[0], box[3] - box[1])
    im = picture(cat, where).crop(box)
    im = im.resize((round(im.width * k), round(im.height * k)), Image.BICUBIC)
    d = ImageDraw.Draw(im, "RGBA")
    for v in range(0, SIZE + 1, 25):
        strong = 150 if v % 50 == 0 else 50
        x, y = (v - box[0]) * k, (v - box[1]) * k
        d.line((x, 0, x, im.height), fill=(0, 255, 255, strong))
        d.line((0, y, im.width, y), fill=(255, 0, 255, strong))
        if v % 50 == 0:
            d.text((x + 2, 1), str(v), fill="yellow", stroke_width=1, stroke_fill="black")
            d.text((1, y + 1), str(v), fill="yellow", stroke_width=1, stroke_fill="black")
    im.save(out)


def trace(cat, where, program, lines):
    with open(lines, encoding="utf-8") as f:
        rows = [r.split("#")[0].split() for r in f]
    rows = [r for r in rows if r]
    asked = ";".join(p for r in rows for p in r[1:])
    said = draw(cat, program, os.path.join(where, "trace.png"), 40, 1, TRACE=asked)
    found = iter(re.findall(r"^traced (\S+)", said, re.M))
    # Broader than on the photograph: hairs from beside a stroke cover its edges,
    # and the strokes that are there now looked right with this.
    half = 1.07 / np.exp(about(cat)["camera"][3]) / 2
    for wide, *places in rows:
        line = [next(found) for _ in places]
        if "nothing" in line:
            print("// off the head:", wide, *places, file=sys.stderr)
        line = [p.replace(",", ", ") for p in line if p != "nothing"]
        if len(line) > 1:
            print(f"    ({float(wide) * half:.1f}, &[{', '.join(f'[{p}]' for p in line)}]),")


def camera(cat, path):
    with open(path, encoding="utf-8") as f:
        seen = json.load(f)
    m, at, which = marks(cat), [], []
    for name, place in seen.items():
        side = 0 if name in NAMES else 1 if name[-1] == "r" else -1
        x = m[NAMES.index(name if side == 0 else name[:-1])] * [side, 1, 1]
        which.append(x)
        at.append(place)
    x, at = np.array(which), np.array(at, float)
    miss = lambda c: ((points.project(x, c) - at) / 8).ravel()
    best = None
    for yaw in (-75, -45, -20, 0, 20, 45, 75):
        for pitch in (-10, 10, 30):
            c = np.array([*np.radians([yaw, pitch]), 0, 0, 0, 0])
            c[3] = np.log(np.ptp(at, 0).max() / np.ptp(points.project(x, c), 0).max())
            c[4:] = at.mean(0) - points.project(x, c).mean(0)
            c = points.least(c, miss, 30)
            if best is None or miss(c) @ miss(c) < miss(best) @ miss(best):
                best = c
    print(json.dumps([round(float(v), 5) for v in best]))
    for name, off in zip(seen, (at - points.project(x, best)) / np.exp(best[3])):
        print(f"{name}: {off[0]:.0f} mm too far left, {off[1]:.0f} too high")


if __name__ == "__main__":
    known = dict(photo=photo, like=like, marks=show, grid=grid, trace=trace, camera=camera)
    if len(sys.argv) < 3 or sys.argv[1] not in known:
        sys.exit(__doc__)
    known[sys.argv[1]](*sys.argv[2:])
