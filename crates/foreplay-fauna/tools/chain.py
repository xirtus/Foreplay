#!/usr/bin/env python3
"""An animal's body as one chain of balls, read off a photograph from the side.

  chain.py grid PHOTO X0 Y0 X1 Y1 STEP OUT    a piece of the photograph, large, with a grid
  chain.py write BODY.py SHEET.rs [DEGREES]   the rows and joints into the animal's file;
                                              DEGREES hold the neck and head lower
  chain.py lay GRID.png OURS.png LOG OUT BODY.py   ours beside and over the photograph

BODY.py says where things are in the grid picture: see marks/body/lynx.py. OURS
and LOG are the picture and the words of
`fauna_stills OURS.png ANIMAL drawn 1 flat | tee LOG`.
"""
import math
import re
import sys


def grid(photo, x0, y0, x1, y1, step, out):
    from PIL import Image, ImageDraw

    x0, y0, x1, y1, step = map(int, (x0, y0, x1, y1, step))
    im = Image.open(photo).convert("RGB").crop((x0, y0, x1, y1))
    k = 1500 / max(im.size)
    im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
    d = ImageDraw.Draw(im, "RGBA")
    for x in range((x0 // step + 1) * step, x1, step):
        at = (x - x0) * k
        d.line([(at, 0), (at, im.height)], fill=(255, 0, 0, 90))
        d.text((at + 2, 2), str(x), fill="yellow")
    for y in range((y0 // step + 1) * step, y1, step):
        at = (y - y0) * k
        d.line([(0, at), (im.width, at)], fill=(255, 0, 0, 90))
        d.text((2, at + 2), str(y), fill="yellow")
    im.save(out)


class Body:
    """What a BODY.py writes with: `row`, `note` and `m`."""

    def __init__(self, path, lower=0.0):
        self.rows, self.lower = [], math.radians(lower)
        self.says = {"m": self.m, "row": self.row, "note": self.note, "at": self.set}
        with open(path) as f:
            exec(compile(f.read(), path, "exec"), self.says)

    def set(self, metre, middle, ground, neck, up, long):
        """Metres a pixel; the x that is z = 0; the y of the ground; where the
        neck begins, which way it goes and how long it is, for DEGREES."""
        self.k, self.x, self.y = metre, middle, ground
        self.neck, self.up, self.long = neck, up, long

    def m(self, x, y, neck=False, out=0.0):
        if neck and self.lower:
            dx, dy = x - self.neck[0], y - self.neck[1]
            t = (dx * self.up[0] + dy * self.up[1]) / self.long
            a = self.lower * min(1.0, max(0.0, t))
            c, s = math.cos(a), math.sin(a)
            x, y = self.neck[0] + dx * c + dy * s, self.neck[1] - dx * s + dy * c
        return [out, (self.y - y) * self.k, (self.x - x) * self.k]

    def row(self, on, a, b, ra, rb, wide, soft, neck=False, out=(0.0, 0.0)):
        a, b = self.m(*a, neck, out[0]), self.m(*b, neck, out[1])
        self.rows.append(
            f"    ({on}, {place(a)}, {place(b)}, {ra * self.k:.3f}, {rb * self.k:.3f}, {wide:.2f}, {soft:.3f}),"
        )

    def note(self, text):
        self.rows.append("    // " + text)


def place(v):
    return "[" + ", ".join(f"{c:.3f}" if c else "0.0" for c in v) + "]"


def write(body, sheet, lower=0.0):
    b = Body(body, float(lower))
    s = open(sheet).read()
    head = "const FLESH: &[Row] = &[\n"
    i = s.index(head) + len(head)
    s = s[:i] + "\n".join(b.rows) + "\n" + s[s.index("];\n", i) :]
    for name in ("spine", "fore", "hind"):
        i = s.index(f"                {name}: [")
        j = s.index("                ],\n", i)
        old = s[i:j].split("\n")[1:-1]
        # A joint that the file works out for itself stays as it is.
        new = [
            f"                    {place(r)}," if o.strip().startswith("[") else o
            for r, o in zip(b.says[name.upper()], old)
        ]
        s = s[:i] + f"                {name}: [\n" + "\n".join(new) + "\n" + s[j:]
    tail = ", ".join(place(p) for p in b.says["TAIL"])
    s = re.sub(r"rump: \[.*?\],", f"rump: {place(b.says['RUMP'])},", s, count=1)
    s = re.sub(r"tail: \[\[.*?\]\],", f"tail: [{tail}],", s, count=1)
    open(sheet, "w").write(s)


def lay(photo, ours, log, out, body):
    from PIL import Image

    b = Body(body)
    photo, ours = Image.open(photo).convert("RGB"), Image.open(ours).convert("RGB")
    found = re.search(r"flat: ([\d.]+) .*at ([-\d.]+) ([-\d.]+)", open(log).read())
    metre, y, z = map(float, found.groups())
    s = 1 / b.k / metre
    corner = (b.x - s * ours.width / 2 - z / b.k, b.y - y / b.k - s * ours.height / 2)
    sheet = Image.new("RGB", photo.size, (200, 210, 220))
    big = ours.resize((int(ours.width * s), int(ours.height * s)), Image.LANCZOS)
    sheet.paste(big, (int(corner[0]), int(corner[1])))
    both = Image.new("RGB", (photo.width * 2, photo.height))
    both.paste(sheet, (0, 0))
    both.paste(Image.blend(photo, sheet, 0.5), (photo.width, 0))
    both.save(out)


if __name__ == "__main__":
    does = {"grid": grid, "write": write, "lay": lay}
    if len(sys.argv) < 3 or sys.argv[1] not in does:
        sys.exit(__doc__)
    does[sys.argv[1]](*sys.argv[2:])
