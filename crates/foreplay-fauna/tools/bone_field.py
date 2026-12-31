#!/usr/bin/env python3
"""Compile measured bone sections into Fauna's normalized distance field.

Requires NumPy and SciPy. Supply an authorized local triangular or convex-faced
OBJ and a JSON frame with A (distal joint center), B (proximal joint center),
and C (cranial direction), in the native scan coordinates. This leaves the
source scan and markers in place and writes only quantized field samples.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
)


def read_obj(path):
    positions = []
    triangles = []
    with path.open("rb") as lines:
        for line in lines:
            fields = line.split()
            if fields and fields[0] == b"v":
                positions.append([float(s) for s in fields[1:4]])
            elif fields and fields[0] == b"f":
                vertices = [int(s.split(b"/", 1)[0]) for s in fields[1:]]
                indices = [i - 1 if i > 0 else len(positions) + i for i in vertices]
                triangles.extend(
                    (indices[0], indices[j], indices[j + 1])
                    for j in range(1, len(indices) - 1)
                )
    if not positions or not triangles:
        raise ValueError("OBJ must contain vertices and faces")
    return np.asarray(positions), np.asarray(triangles, dtype=np.int32)


def normalize(vertices, frame):
    distal, proximal, cranial = (np.asarray(frame[key], dtype=float) for key in "ABC")
    axis = proximal - distal
    span = np.linalg.norm(axis)
    if span == 0:
        raise ValueError("joint centers must be distinct")
    axis /= span
    cranial -= axis * cranial.dot(axis)
    length = np.linalg.norm(cranial)
    if length == 0:
        raise ValueError("cranial direction must differ from the joint axis")
    cranial /= length
    lateral = np.cross(axis, cranial)
    return ((vertices - distal) / span) @ np.stack([axis, cranial, lateral], axis=1)


def section_segments(vertices, faces, distances):
    triangles = vertices[faces]
    near = triangles[:, :, 0].min(axis=1)
    far = triangles[:, :, 0].max(axis=1)
    for value in distances:
        section = triangles[(near < value) & (value < far)]
        other = section[:, [1, 2, 0]]
        crosses = (section[:, :, 0] < value) != (other[:, :, 0] < value)
        valid = crosses.sum(axis=1) == 2
        a = section[valid][crosses[valid]]
        b = other[valid][crosses[valid]]
        fraction = (value - a[:, 0]) / (b[:, 0] - a[:, 0])
        points = a[:, 1:] + fraction[:, None] * (b[:, 1:] - a[:, 1:])
        yield points.reshape(-1, 2, 2)


def measure(vertices, faces, samples, preserve_cavities):
    low = np.floor(vertices.min(axis=0) * samples).astype(int) - 4
    high = np.ceil(vertices.max(axis=0) * samples).astype(int) + 4
    size = high - low + 1
    x, y, z = (
        (np.arange(n) + lo + nudge) / samples
        for n, lo, nudge in zip(size, low, (0.0017, 0.0023, 0.0029))
    )
    solid = np.zeros(size, dtype=bool)
    opened = []
    for i, lines in enumerate(section_segments(vertices, faces, x)):
        a, b = lines[:, 0], lines[:, 1]
        near, far = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
        for k, value in enumerate(z):
            take = (near <= value) & (value < far)
            first, last = a[take], b[take]
            if not len(first):
                continue
            cross = np.sort(
                first[:, 0]
                + (last[:, 0] - first[:, 0])
                * (value - first[:, 1])
                / (last[:, 1] - first[:, 1])
            )
            if len(cross) % 2:
                opened.append((i, k))
            solid[i, :, k] = (
                (np.searchsorted(cross, y, side="right") % 2 == 1)
                & (y >= cross[0])
                & (y < cross[-1])
            )
    repaired = solid.copy()
    for i, k in opened:
        nearby = solid[max(0, i - 1) : i + 2, :, max(0, k - 1) : k + 2]
        repaired[i, :, k] = 2 * np.count_nonzero(nearby, axis=(0, 2)) >= (
            nearby.shape[0] * nearby.shape[2]
        )
    # Seal sub-voxel scan seams and omit detached fragments. Keep the grooves
    # or openings that connect to the exterior across several samples.
    joined = binary_closing(repaired)
    if not preserve_cavities:
        joined = binary_fill_holes(joined)
    regions, _ = label(joined)
    counts = np.bincount(regions.ravel())
    counts[0] = 0
    solid = counts[regions] >= max(12, int(counts.max()) // 1200)
    signed = distance_transform_edt(~solid) - distance_transform_edt(solid)
    signed = gaussian_filter(signed - 0.5 * np.sign(signed), 0.54, mode="nearest")
    quantized = (np.rint(signed * 24).clip(-72, 72) + 128).astype(np.uint8)
    return low, size, len(opened), quantized.ravel(order="F")


def pack(values):
    values = values.tobytes()
    out = bytearray()
    literals = bytearray()

    def flush():
        if literals:
            out.append(len(literals) - 1)
            out.extend(literals)
            literals.clear()

    i = 0
    while i < len(values):
        end = i + 1
        while end < len(values) and end - i < 128 and values[end] == values[i]:
            end += 1
        if end - i >= 3:
            flush()
            out.extend((128 + end - i - 1, values[i]))
            i = end
        else:
            literals.append(values[i])
            if len(literals) == 128:
                flush()
            i += 1
    flush()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path)
    parser.add_argument("landmarks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--entry", help="optional key in a file of named frames")
    parser.add_argument("--samples-per-span", type=int, default=160)
    parser.add_argument(
        "--preserve-cavities", action="store_true", help="preserve enclosed spaces such as the cranial cavity"
    )
    args = parser.parse_args()
    if args.samples_per_span < 2:
        parser.error("--samples-per-span must be at least 2")
    frame = json.loads(args.landmarks.read_text())
    if args.entry:
        frame = frame[args.entry]
    vertices, faces = read_obj(args.scan)
    low, size, open_rows, values = measure(
        normalize(vertices, frame), faces, args.samples_per_span, args.preserve_cavities
    )
    encoded = pack(values)
    args.output.write_bytes(encoded)
    print(
        json.dumps(
            dict(
                size=size.tolist(),
                origin=low.tolist(),
                per_span=args.samples_per_span,
                open_rows=open_rows,
                bytes=len(encoded),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
