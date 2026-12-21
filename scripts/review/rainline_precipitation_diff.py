#!/usr/bin/env python3
"""Isolate native precipitation contribution with the same-camera controls.

The capture writes exact same-camera, same-time zero-intensity controls.  This
script subtracts them from the live shots and reports changed-pixel and blob
counts.  PNG decoding uses macOS `sips` only so it needs no Python image
package.

Usage:
    python3 scripts/review/rainline_precipitation_diff.py \
        docs/design/foreplay-road-tool-evidence/rain-snow-precipitation \
        --out docs/design/foreplay-road-tool-evidence/rain-snow-precipitation/diff-analysis.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import subprocess
import tempfile


PAIRS = [
    ("winter-snow.png", "winter-snow-control.png", "winter-snow"),
    ("winter-snow-close.png", "winter-snow-close-control.png", "winter-snow-close"),
    ("winter-snow-flakes.png", "winter-snow-flakes-control.png", "winter-snow-flakes"),
    ("winter-sleet.png", "winter-snow-close-control.png", "winter-sleet"),
    ("summer-rain.png", "summer-rain-control.png", "summer-rain"),
]
THRESHOLD = 20  # sum of absolute RGB channel deltas, 0..765
NEIGHBOURHOOD = 2


def read_bmp(path: pathlib.Path) -> tuple[bytes, int, int, int]:
    data = path.read_bytes()
    if data[:2] != b"BM":
        raise ValueError(f"{path} is not a BMP")
    offset = struct.unpack_from("<I", data, 10)[0]
    width, signed_height = struct.unpack_from("<ii", data, 18)
    bits = struct.unpack_from("<H", data, 28)[0]
    if bits != 32:
        raise ValueError(f"{path}: expected 32-bit BMP from sips, got {bits}")
    height = abs(signed_height)
    return data, offset, width, height


def to_bmp(png: pathlib.Path, dest: pathlib.Path) -> pathlib.Path:
    result = subprocess.run(
        ["sips", "-s", "format", "bmp", str(png), "--out", str(dest)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode or not dest.exists():
        raise RuntimeError(result.stderr.decode("utf-8", "replace") or "sips failed")
    return dest


def components(points: set[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    found: list[list[tuple[int, int]]] = []
    remaining = set(points)
    while remaining:
        seed = remaining.pop()
        stack = [seed]
        part = [seed]
        while stack:
            x, y = stack.pop()
            for dx in range(-NEIGHBOURHOOD, NEIGHBOURHOOD + 1):
                for dy in range(-NEIGHBOURHOOD, NEIGHBOURHOOD + 1):
                    nxt = (x + dx, y + dy)
                    if nxt in remaining:
                        remaining.remove(nxt)
                        stack.append(nxt)
                        part.append(nxt)
        found.append(part)
    found.sort(key=len, reverse=True)
    return found


def compare(live: pathlib.Path, control: pathlib.Path, tmp: pathlib.Path, name: str) -> dict:
    a = to_bmp(live, tmp / f"{name}-live.bmp")
    b = to_bmp(control, tmp / f"{name}-control.bmp")
    ad, ao, aw, ah = read_bmp(a)
    bd, bo, bw, bh = read_bmp(b)
    if (aw, ah) != (bw, bh):
        raise ValueError(f"resolution mismatch for {name}: {(aw, ah)} vs {(bw, bh)}")
    changed: set[tuple[int, int]] = set()
    maximum = 0
    total = 0
    for i in range(aw * ah):
        delta = sum(
            abs(ad[ao + i * 4 + channel] - bd[bo + i * 4 + channel])
            for channel in range(3)
        )
        total += delta
        maximum = max(maximum, delta)
        if delta > THRESHOLD:
            changed.add((i % aw, i // aw))
    blobs = components(changed)
    boxes = []
    for blob in blobs[:5]:
        xs = [x for x, _ in blob]
        ys = [y for _, y in blob]
        boxes.append(
            {
                "pixels": len(blob),
                "bbox_px": [min(xs), min(ys), max(xs), max(ys)],
            }
        )
    return {
        "live": live.name,
        "control": control.name,
        "resolution_px": [aw, ah],
        "threshold_rgb_sum_abs": THRESHOLD,
        "connected_neighbourhood_px": NEIGHBOURHOOD,
        "changed_pixels": len(changed),
        "components": len(blobs),
        "largest_component_px": len(blobs[0]) if blobs else 0,
        "largest_components": boxes,
        "max_channel_sum_delta": maximum,
        "mean_channel_sum_delta": round(total / (aw * ah), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rainline-precip-diff-") as work:
        tmp = pathlib.Path(work)
        report = {
            "method": "same-camera/same-time zero-intensity control subtraction; 8-bit RGB absolute sum; blobs join within 2 px in both axes",
            "pairs": [
                compare(args.directory / live, args.directory / control, tmp, name)
                for live, control, name in PAIRS
            ],
        }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.write_text(encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
