#!/usr/bin/env python3
"""Lays a fish photographed from the side straight, with a grid over it.

    fish_grid.py PHOTO SNOUT_X SNOUT_Y TAIL_X TAIL_Y OUT.png

The two points are the tip of the snout and the middle of the root of the
tail, in pixels of the photograph. The snout comes to lie on the left at 0,0
and the root of the tail at 1,0, the units of a `bony::Plan`: outline, fins,
eye and gill cover can be read off. The grid has a line every 0.05.
"""
import math
import sys

from PIL import Image, ImageDraw, ImageOps

UNIT = 1400


def main():
    ax, ay, bx, by = map(float, sys.argv[2:6])
    photo = ImageOps.exif_transpose(Image.open(sys.argv[1]).convert("RGB"))
    long = math.hypot(bx - ax, by - ay)
    k = long / UNIT
    ux, uy = (bx - ax) / long, (by - ay) / long
    # Up in the picture, whichever way the fish looks.
    nx, ny = (uy, -ux) if bx > ax else (-uy, ux)
    size = int(UNIT * 1.42), int(UNIT * 0.75)
    x0, y0 = 0.08 * UNIT, 0.36 * UNIT
    a, b, d, e = ux * k, -nx * k, uy * k, -ny * k
    way = (a, b, ax - x0 * a - y0 * b, d, e, ay - x0 * d - y0 * e)
    out = photo.transform(size, Image.Transform.AFFINE, way, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(out)
    for i in range(-1, 27):
        x, tenth = x0 + i * 0.05 * UNIT, i % 2 == 0
        draw.line((x, 0, x, size[1]), fill=(255, 0, 0) if tenth else (120, 60, 0))
        draw.text((x + 2, 2), f"{i * 0.05:.2f}" if tenth else "", fill="white")
    for i in range(-7, 8):
        y = y0 - i * 0.05 * UNIT
        draw.line((0, y, size[0], y), fill=(255, 0, 0) if i % 2 == 0 else (120, 60, 0))
        draw.text((2, y), f"{i * 0.05:.2f}", fill="white")
    out.save(sys.argv[6])


main()
