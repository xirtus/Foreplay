#!/usr/bin/env python3
"""Validate the 1280x1280 UE MetaHuman capture and write a small manifest.

This is an offline PNG reader using only the Python standard library (Pillow is
not installed in this environment).  It verifies the UE 5.9 reference capture's
dimensions/format, hashes it, and records simple pixel statistics.

Usage:
  python3 scripts/ue_persona_mc_tina_ue_reference.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "port_mounts" / "persona-mc-tina-visual-board"


def read_png_rgba8(path: Path):
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    width = height = bit_depth = color_type = None
    idat = bytearray()
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        payload = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            idat.extend(payload)
        elif kind == b"IEND":
            break
    if width is None or bit_depth != 8 or color_type not in (2, 6):
        raise ValueError("expected an 8-bit RGB/RGBA PNG")
    channels = 4 if color_type == 6 else 3
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    if len(raw) != height * (stride + 1):
        raise ValueError("unexpected decompressed PNG size")

    rows = []
    prev = bytearray(stride)
    offset = 0
    for _ in range(height):
        filter_type = raw[offset]
        offset += 1
        row = bytearray(raw[offset:offset + stride])
        offset += stride
        if filter_type == 1:
            for i in range(channels, stride):
                row[i] = (row[i] + row[i - channels]) & 255
        elif filter_type == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif filter_type == 3:
            for i in range(stride):
                left = row[i - channels] if i >= channels else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 255
        elif filter_type == 4:
            for i in range(stride):
                a = row[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                predictor = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[i] = (row[i] + predictor) & 255
        elif filter_type != 0:
            raise ValueError("unsupported PNG filter")
        rows.append(row)
        prev = row
    return width, height, channels, rows, len(data)


def image_stats(path: Path):
    width, height, channels, rows, byte_size = read_png_rgba8(path)
    nonblack = 0
    min_x, min_y, max_x, max_y = width, height, -1, -1
    luma_sum = 0.0
    rgb_min = 255
    rgb_max = 0
    for y, row in enumerate(rows):
        for x in range(width):
            i = x * channels
            r, g, b = row[i], row[i + 1], row[i + 2]
            v = max(r, g, b)
            if v > 8:
                nonblack += 1
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)
            luma_sum += 0.2126 * r + 0.7152 * g + 0.0722 * b
            rgb_min = min(rgb_min, v)
            rgb_max = max(rgb_max, v)
    bbox = None if nonblack == 0 else [min_x, min_y, max_x, max_y]
    return {
        "path": str(path.relative_to(ROOT)),
        "width": width,
        "height": height,
        "png_color_type": "RGBA" if channels == 4 else "RGB",
        "bytes": byte_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "nonblack_pixels_gt8": nonblack,
        "subject_bbox_xyxy": bbox,
        "mean_luma_0_255": luma_sum / (width * height),
        "max_channel": rgb_max,
        "min_channel": rgb_min,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path,
                    default=BOARD / "mc-tina-ue-reference.png")
    ap.add_argument("--manifest", type=Path,
                    default=BOARD / "mc-tina-ue-reference-manifest.json")
    ap.add_argument("--method", default=("MetaHumanCharacterEditorSubsystem preview build; "
                                         "MetaHumanDefaultEditorPipelineActor in editor world; "
                                         "ASceneCapture2D FinalColorLDR 1280x1280"))
    args = ap.parse_args()
    args.image = args.image.resolve()
    args.manifest = args.manifest.resolve()
    stats = image_stats(args.image)
    stats["schema"] = "foreplay.persona.ue-reference-capture.v1"
    stats["ue_version"] = "5.9.0-61469031+++UE5+Release-5.9"
    stats["character"] = "/Game/Tina/MC_Tina.MC_Tina"
    stats["method"] = args.method
    args.manifest.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
