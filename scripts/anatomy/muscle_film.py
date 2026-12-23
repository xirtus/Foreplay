#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Letters the frames of the `muscle_film` example and encodes them.

    python3 muscle_film.py FRAMES_DIR OUT.mp4 [--fps 30]
    python3 muscle_film.py FRAMES_DIR OUT.jpg --still 75 --title "Curl, 12 kg in each hand"

Needs Pillow and ffmpeg.
"""
import argparse
import glob
import subprocess
from multiprocessing import Pool

from PIL import Image, ImageDraw

from film import font

CREDIT = "Anatomy: BodyParts3D, © The Database Center for Life Science, CC BY 4.0. Body: Persona, on Meta MHR (Apache 2.0)."
TITLES = {"curl": "Curl, 12 kg in each hand", "squat": "Squat, 24 kg in each hand"}


def letter(job):
    path, title = job
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = h / 1080
    rows = open(path[:-4] + ".txt").read().splitlines()
    marks = []
    for row in rows[1:]:
        text, x, y, seen, effort, _ = row.split("|")
        marks.append((text, float(x), float(y), seen == "1", float(effort)))
    marks.sort(key=lambda m: m[2])
    d = ImageDraw.Draw(img, "RGBA")
    big, name, small = font("InterDisplay-Bold", int(46 * s)), font("Inter-SemiBold", int(30 * s)), font("Inter-Medium", int(17 * s))
    d.text((44 * s, 40 * s), title or TITLES[rows[0].split()[1]], font=big, fill=(240, 250, 255), anchor="lt")
    # A meter for each muscle, down the right edge.
    left, wide, step = w - 400 * s, 356 * s, 92 * s
    top = h * 0.5 - step * len(marks) / 2 + 30 * s
    for i, (text, x, y, seen, e) in enumerate(marks):
        ty = top + i * step
        hot = (255, int(70 + 130 * e), int(60 - 30 * e))
        if seen:
            d.line([(x, y), (left - 34 * s, ty), (left - 10 * s, ty)], fill=(200, 235, 250, 150), width=max(1, int(2 * s)))
            r = 5 * s
            d.ellipse([x - r, y - r, x + r, y + r], fill=(240, 250, 255))
        d.text((left, ty), text, font=name, fill=(240, 250, 255), anchor="lm", stroke_width=int(3 * s), stroke_fill=(3, 8, 14, 160))
        d.text((left + wide, ty), f"{100 * e:.0f} %", font=name, fill=hot, anchor="rm", stroke_width=int(3 * s), stroke_fill=(3, 8, 14, 160))
        bar = [left, ty + 24 * s, left + wide, ty + 33 * s]
        d.rounded_rectangle(bar, 4 * s, fill=(255, 255, 255, 45))
        d.rounded_rectangle([bar[0], bar[1], bar[0] + max(8 * s, wide * e), bar[3]], 4 * s, fill=hot)
    d.text((44 * s, h - 16 * s), CREDIT, font=small, fill=(150, 185, 200), anchor="ls")
    return img.tobytes(), img.size


def main():
    p = argparse.ArgumentParser()
    p.add_argument("frames")
    p.add_argument("out")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--still", type=int)
    p.add_argument("--title")
    a = p.parse_args()
    if a.still is not None:
        rgb, size = letter((f"{a.frames}/f{a.still:05}.ppm", a.title))
        Image.frombytes("RGB", size, rgb).save(a.out, quality=94)
        return
    files = sorted(glob.glob(f"{a.frames}/f*.ppm"))
    w, h = Image.open(files[0]).size
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-",
         "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for rgb, _ in pool.imap(letter, [(f, a.title) for f in files], chunksize=4):
            enc.stdin.write(rgb)
    enc.stdin.close()
    raise SystemExit(enc.wait())


if __name__ == "__main__":
    main()
