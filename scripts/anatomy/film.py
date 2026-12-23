#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Letters the frames of the `anatomy_film` example and encodes them.

    python3 film.py FRAMES_DIR OUT.mp4 [--fps 30]
    python3 film.py FRAMES_DIR OUT.png --still 390 [--title "Fat"]

Needs Pillow and ffmpeg.
"""
import argparse
import glob
import subprocess
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONTS = "/usr/share/fonts/opentype/inter/"
CREDIT = [
    "Anatomy: BodyParts3D, © The Database Center for Life Science",
    "licensed under CC Attribution 4.0 International",
    "Body and face: Persona, on Meta MHR (Apache 2.0). Rendered with Foreplay.",
]
LAYERS = [(0.0, "Dressed"), (0.62, "Skin and hair"), (1.0, "Skin"), (2.0, "Fat and surface veins"), (3.0, "Outer muscles"), (4.0, "Deep muscles"), (5.0, "Organs, vessels, nerves"), (6.0, "Skeleton")]


def font(name, size):
    for path in (f"{FONTS}{name}.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def read(path):
    rows = Path(path).read_text().splitlines()
    depth = float(rows[0].split()[1])
    marks = {}
    for row in rows[1:]:
        text, x, y, k = row.split("|")
        marks[text] = (float(x), float(y), float(k))
    return depth, marks


def layer_name(depth):
    return min(LAYERS, key=lambda l: abs(l[0] - depth))


def place(marks, w, h, s, keep):
    """Two columns of labels, in the order of their anchors, never touching."""
    gap = 52 * s
    sides = {}
    out = []
    for left in (True, False):
        col = [(t, *m) for t, m in marks.items() if keep[t] == left]
        col.sort(key=lambda m: m[2])
        lo, hi = 150 * s, h - 110 * s
        ys = [min(max(m[2], lo), hi) for m in col]
        for _ in range(80):
            for i in range(len(ys) - 1):
                d = gap - (ys[i + 1] - ys[i])
                if d > 0:
                    ys[i] -= d / 2
                    ys[i + 1] += d / 2
            ys = [min(max(y, lo), hi) for y in ys]
        out += [(m, y, left) for m, y in zip(col, ys)]
    return out


def letter(job):
    path, marks, keep, depth, title, shade = job
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = h / 1080
    over = Image.new("RGBA", (w * 2, h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    name, small, big = font("Inter-SemiBold", int(48 * s)), font("Inter-Medium", int(34 * s)), font("InterDisplay-Bold", int(84 * s))
    column = min(w * 0.5 - 40 * s, 0.585 * h)
    for (text, x, y, k), ty, left in place(marks, w, h, s, keep):
        a = int(255 * max(0.0, min(1.0, k)))
        if a < 4:
            continue
        ex = w / 2 - column if left else w / 2 + column
        elbow = ex + (26 * s if left else -26 * s)
        cyan = (90, 225, 245, int(a * 0.85))
        d.line([(x * 2, y * 2), (elbow * 2, ty * 2), (ex * 2, ty * 2)], fill=cyan, width=max(2, int(3 * s)))
        r = 7 * s
        d.ellipse([x * 2 - r, y * 2 - r, x * 2 + r, y * 2 + r], fill=(235, 252, 255, a), outline=cyan)
        tx = (ex - 12 * s if left else ex + 12 * s) * 2
        d.text((tx, ty * 2), text, font=name, fill=(240, 250, 255, a), anchor="rm" if left else "lm", stroke_width=int(3 * s), stroke_fill=(3, 8, 14, a // 2))
    key, layer = layer_name(depth)
    near = max(0.0, 1.0 - abs(depth - key) / 0.3)
    a = int(255 * near)
    if title is not None:
        layer, a = title, 255
    d.text((80 * s, 84 * s), layer, font=big, fill=(240, 250, 255, a), anchor="lt")
    # Where we are between cloth and bone.
    top, low, x = 460 * s, 1720 * s, 80 * s
    if title is None:
        d.line([(x, top), (x, low)], fill=(90, 225, 245, 110), width=int(4 * s))
        for v in range(7):
            y = top + (low - top) * v / 6
            d.line([(x - 9 * s, y), (x + 9 * s, y)], fill=(90, 225, 245, 170), width=int(4 * s))
        y = top + (low - top) * depth / 6
        d.ellipse([x - 15 * s, y - 15 * s, x + 15 * s, y + 15 * s], fill=(255, 60, 150, 255))
        d.text((x + 34 * s, top), "cloth", font=small, fill=(180, 215, 225, 200), anchor="lm")
        d.text((x + 34 * s, low), "bone", font=small, fill=(180, 215, 225, 200), anchor="lm")
    img.paste(over.resize((w, h), Image.LANCZOS), (0, 0), over.resize((w, h), Image.LANCZOS))
    if title is not None:
        ImageDraw.Draw(img).text((w - 24 * s, h - 20 * s), "Anatomy: BodyParts3D, © The Database Center for Life Science, CC BY 4.0", font=font("Inter-Medium", int(15 * s)), fill=(150, 185, 200), anchor="rs")
    if shade < 1.0:
        img = img.point(lambda v: int(v * shade))
    return img.tobytes(), img.size


def credits(size, k):
    w, h = size
    s = h / 1080
    img = Image.new("RGB", size, (4, 7, 13))
    d = ImageDraw.Draw(img)
    d.text((w / 2, h * 0.40), "From cloth to bone and back", font=font("InterDisplay-Bold", int(58 * s)), fill=(240, 250, 255), anchor="mm")
    for i, line in enumerate(CREDIT):
        d.text((w / 2, h * 0.52 + i * 40 * s), line, font=font("Inter-Medium", int(25 * s)), fill=(160, 205, 220), anchor="mm")
    return img.point(lambda v: int(v * k)).tobytes()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("frames")
    p.add_argument("out")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--still", type=int)
    p.add_argument("--title")
    a = p.parse_args()
    if a.still is not None:
        path = f"{a.frames}/f{a.still:05}"
        depth, marks = read(path + ".txt")
        w = Image.open(path + ".ppm").width
        keep = {t: m[0] < w / 2 for t, m in marks.items()}
        rgb, size = letter((path + ".ppm", marks, keep, depth, a.title or layer_name(depth)[1], 1.0))
        Image.frombytes("RGB", size, rgb).save(a.out, quality=95)
        return
    files = sorted(f for f in glob.glob(f"{a.frames}/f*.ppm") if int(Path(f).stem[1:]) < 90000)
    data = [read(f[:-4] + ".txt") for f in files]
    size = Image.open(files[0]).size
    # Labels fade over a third of a second instead of blinking with what
    # passes in front of them, and keep the side they first came up on.
    names = {t for _, m in data for t in m}
    level, last, side = dict.fromkeys(names, 0.0), {}, {}
    jobs = []
    for i, (f, (depth, marks)) in enumerate(zip(files, data)):
        now = {}
        for t in names:
            ahead = data[min(i + 8, len(data) - 1)][1]
            want = marks[t][2] if t in marks and (t in ahead or i + 8 >= len(data)) else 0.0
            level[t] += max(-0.1, min(0.1, want - level[t]))
            if t in marks:
                x, y, k = marks[t]
                if t in last and level[t] > 0.05:
                    # The spot may hop along a turning muscle: glide after it.
                    x, y = last[t][0] + 0.3 * (x - last[t][0]), last[t][1] + 0.3 * (y - last[t][1])
                last[t] = (x, y, k)
            if level[t] > 0.01 and t in last:
                if t not in side:
                    side[t] = last[t][0] < size[0] / 2
                now[t] = (last[t][0], last[t][1], level[t])
            else:
                side.pop(t, None)
        shade = min(1.0, (i + 1) / 20, (len(files) - i) / 20)
        jobs.append((f, now, {t: side[t] for t in now}, depth, None, shade))
    enc = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(a.fps), "-i", "-",
         "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE)
    with Pool(4) as pool:
        for rgb, _ in pool.imap(letter, jobs, chunksize=4):
            enc.stdin.write(rgb)
    n = 4 * a.fps
    for i in range(n):
        enc.stdin.write(credits(size, min(1.0, i / 15, (n - i) / 15)))
    enc.stdin.close()
    raise SystemExit(enc.wait())


if __name__ == "__main__":
    main()
