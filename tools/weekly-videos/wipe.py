#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""wipe.py before.png after.png secs out.mp4: a bright line crosses the picture and leaves the new version behind it."""
import subprocess, sys
import numpy as np
from PIL import Image
W, H, FPS = 1920, 1080, 24


def fit(p):
    im = Image.open(p).convert("RGB")
    s = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x, y = (im.width - W) // 2, (im.height - H) // 2
    return np.asarray(im.crop((x, y, x + W, y + H)))


a, b, n = fit(sys.argv[1]), fit(sys.argv[2]), round(float(sys.argv[3]) * FPS)
p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709",
                      "-c:v", "libx264", "-crf", "11", "-pix_fmt", "yuv444p", "-colorspace", "bt709", sys.argv[4]], stdin=subprocess.PIPE)
for i in range(n):
    t = np.clip((i / n - 0.24) / 0.46, 0, 1)
    x = round((t * t * (3 - 2 * t)) * (W + 8)) - 4
    f = a.copy()
    if x > 0:
        f[:, :x] = b[:, :x]
    f[:, max(x - 2, 0):max(x + 2, 0)] = 255
    p.stdin.write(f.tobytes())
p.stdin.close()
sys.exit(p.wait())
