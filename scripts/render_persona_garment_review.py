#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Render the measured native garment patch and skin samples to a PNG and an MP4."""

import argparse
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT = 1280, 720
PANELS = ((38, 130, 628, 586), (652, 130, 1242, 586))
MODES = ("spring", "auto")


def unit(vector):
    return vector / np.linalg.norm(vector)


def camera(frames):
    rest = frames[0]["patches"][0]
    points = np.asarray(rest["garment_world_m"])
    a, b, c = points[rest["triangles"]].transpose(1, 0, 2)
    outward = unit(np.cross(b - a, c - a).sum(axis=0))
    up = np.array([0.0, 1.0, 0.0])
    if abs(up @ outward) > 0.95:
        up = np.array([0.0, 0.0, 1.0])
    right = unit(np.cross(up, outward))
    view = unit(outward + right * 0.37 - up * 0.07)
    right = unit(np.cross(up, view))
    basis = np.stack([right, unit(np.cross(view, right)), view])
    posed = np.concatenate([
        np.asarray(patch["garment_world_m"])
        for frame in frames for patch in frame["patches"]
    ]) @ basis.T
    lower, upper = posed[:, :2].min(axis=0), posed[:, :2].max(axis=0)
    scale = min(480.0 / (upper[0] - lower[0]), 345.0 / (upper[1] - lower[1]))
    return basis, (lower + upper) * 0.5, scale


def pose_samples(frame):
    return (sample["gap_m"] for patch in frame["patches"] for sample in patch["skin_samples"]
            if sample["gap_m"] is not None)


def overlap_mm(frame):
    smallest = min(pose_samples(frame), default=0.0)
    return max(0.0, -smallest) * 1000.0


def draw_patch(draw, patch, view, panel):
    basis, center, scale = view
    left, top, right, bottom = panel
    screen_center = np.array([(left + right) * 0.5, (top + bottom) * 0.5 + 8])

    def project(points):
        points = np.asarray(points) @ basis.T
        screen = (points[:, :2] - center) * [scale, -scale] + screen_center
        return [tuple(coords) for coords in screen], points[:, 2]

    xy, z = project(patch["garment_world_m"])
    order = sorted(patch["triangles"], key=lambda tri: sum(z[i] for i in tri))
    vertices = np.asarray(patch["garment_world_m"])
    for triang in order:
        a, b, c = vertices[triang]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        light = abs(normal @ basis[2] / length) if length > 1e-10 else 0.0
        fill = tuple(int(base + amount * light) for base, amount in [(25, 20), (56, 35), (74, 39)])
        face = [xy[i] for i in triang]
        draw.polygon(face, fill=fill)
        draw.line([*face, face[0]], fill="#63879b", width=1)

    samples = [sample for sample in patch["skin_samples"] if sample["gap_m"] is not None]
    if not samples:
        return
    xy, _ = project([sample["world_m"] for sample in samples])
    for (x, y), sample in zip(xy, samples):
        penetrating = sample["gap_m"] < -0.0001
        radius = 5 if penetrating else 2
        color = "#ff825e" if penetrating else "#a0e3c9"
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)


def make_frame(title, spring, coupled, view, font):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#101820")
    draw = ImageDraw.Draw(image)
    draw.text((38, 32), title, font=font["title"], fill="#edf3f6")
    draw.text((39, 84), "Foreplay native mesh replay  /  Same animation and camera", font=font["body"], fill="#a8becb")
    for panel, frame, label in zip(PANELS, [spring, coupled], ["Spring", "Reciprocal garment"]):
        left, top, right, bottom = panel
        draw.rounded_rectangle(panel, radius=14, fill="#14232f", outline="#324e61", width=1)
        draw.text((left + 20, top + 15), label, font=font["heading"], fill="#edf3f6")
        for patch in frame["patches"]:
            draw_patch(draw, patch, view, panel)
        metric_color = "#ffad96" if overlap_mm(frame) > 0.1 else "#a0e3c9"
        draw.text((left + 20, bottom - 40), f"Sampled max overlap {overlap_mm(frame):.2f} mm",
                  font=font["body"], fill=metric_color)
        if frame["active_contact"]:
            draw.text((right - 143, bottom - 40), "Contact active", font=font["small"], fill="#a0e3c9")
    y = 624
    for x, color, name in [(38, "#63879b", "Garment triangles"),
                           (293, "#a0e3c9", "Skin sample"), (505, "#ff825e", "Overlap > 0.1 mm")]:
        draw.ellipse((x, y + 5, x + 11, y + 16), fill=color)
        draw.text((x + 21, y), name, font=font["small"], fill="#a8becb")
    draw.text((1058, y), f"{spring['tick'] / 120:.2f} s · tick {spring['tick']}", font=font["small"], fill="#edf3f6")
    draw.text((38, 671), "Diagnostic surface view of the authored contact patch. Skin samples are shown through the garment.",
              font=font["small"], fill="#a8becb")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path, help="output path prefix, without extension")
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    source = json.loads(args.receipt.read_text())
    capture = source["review_capture"]
    spring, coupled = (capture["modes"][mode] for mode in MODES)
    if not spring or [f["tick"] for f in spring] != [f["tick"] for f in coupled]:
        parser.error("the source must hold paired spring and reciprocal capture frames")
    view = camera(spring + coupled)
    font = {name: ImageFont.load_default(size) for name, size in [
        ("title", 42), ("heading", 25), ("body", 21), ("small", 18),
    ]}
    still, separation = 0, -math.inf
    for index, frame in enumerate(spring):
        skin = list(pose_samples(frame))
        if skin and -min(skin) > separation:
            still, separation = index, -min(skin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="persona-review-") as scratch_dir:
        scratch = Path(scratch_dir)
        for index, (first, second) in enumerate(zip(spring, coupled)):
            frame = make_frame(args.title, first, second, view, font)
            frame.save(scratch / f"{index:04}.png")
        (args.output.with_suffix(".png")).write_bytes((scratch / f"{still:04}.png").read_bytes())
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-framerate",
            f"{source['sample_hz']}/{capture['tick_stride']}", "-i", str(scratch / "%04d.png"),
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(args.output.with_suffix(".mp4")),
        ], check=True)


if __name__ == "__main__":
    main()
