#!/usr/bin/env python3
"""Cook a local GLB body-preset study from registered, Y-up body surfaces."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np


def load_positions(path, height):
    coordinates = np.fromfile(path, dtype="<f4").astype(np.float64)
    if coordinates.size == 0 or coordinates.size % 3 or not np.isfinite(coordinates).all():
        raise ValueError(f"Invalid float32 vertex positions in {path}")
    positions = coordinates.reshape((-1, 3))
    positions[:, 1] -= positions[:, 1].min()
    extent = positions[:, 1].max()
    if extent <= 0:
        raise ValueError(f"Degenerate height in {path}")
    return positions * (height / extent)


def cook(args):
    base_path, topology_path = args.base
    base = load_positions(base_path, args.height).astype("<f4")
    triangles = np.fromfile(topology_path, dtype="<u4")
    if triangles.size == 0 or triangles.size % 3 or triangles.max() >= len(base):
        raise ValueError(f"Invalid uint32 triangle indices in {topology_path}")
    shoulder, head = args.neck
    if not 0 < shoulder < head < args.height < float("inf"):
        raise ValueError("Expected 0 < neck start < head lock < height, in metres")
    fade = np.clip((head - base[:, 1]) / (head - shoulder), 0.0, 1.0)
    body_mask = (fade ** 2 * (3 - 2 * fade))[:, None]

    names, deltas = [], []
    for name, surface, topology in args.preset:
        if not name.strip() or name in names:
            raise ValueError(f"Preset names must be non-empty and distinct: {name!r}")
        endpoint = load_positions(surface, args.height)
        if endpoint.shape != base.shape or not np.array_equal(
            np.fromfile(topology, dtype="<u4"), triangles
        ):
            raise ValueError(f"{name}: preset must match base vertex order and triangles")
        names.append(name)
        deltas.append(((endpoint - base) * body_mask).astype("<f4"))

    views, accessors = [], []
    binary = bytearray()

    def add_accessor(values, component, shape, target):
        data = values.tobytes()
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(data), target=target))
        binary.extend(data)
        accessor = dict(
            bufferView=len(views) - 1, componentType=component, type=shape, count=len(values)
        )
        if shape == "VEC3":
            accessor.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        accessors.append(accessor)
        return len(accessors) - 1

    body = dict(
        attributes=dict(POSITION=add_accessor(base, 5126, "VEC3", 34962)),
        indices=add_accessor(triangles, 5125, "SCALAR", 34963),
        material=0,
        targets=[dict(POSITION=add_accessor(delta, 5126, "VEC3", 34962)) for delta in deltas],
    )
    document = dict(
        asset=dict(version="2.0", generator="Persona body preset cooker"),
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(name="Body", mesh=0)],
        meshes=[dict(
            primitives=[body], weights=[0.0] * len(names),
            extras=dict(targetNames=[f"Body preset - {name}" for name in names]),
        )],
        materials=[dict(
            name="Neutral clay", doubleSided=True,
            pbrMetallicRoughness=dict(
                baseColorFactor=[0.41, 0.34, 0.29, 1.0], metallicFactor=0.0, roughnessFactor=0.82,
            ),
        )],
        bufferViews=views,
        accessors=accessors,
        buffers=[dict(byteLength=len(binary))],
    )
    encoded = json.dumps(document, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    length = 28 + len(encoded) + len(binary)
    with args.output.open("xb") as file:
        file.write(struct.pack("<4sIII4s", b"glTF", 2, length, len(encoded), b"JSON"))
        file.write(encoded)
        file.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        file.write(binary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", nargs=2, required=True, metavar=("POSITIONS", "TRIANGLES"))
    parser.add_argument(
        "--preset", action="append", nargs=3, required=True,
        metavar=("NAME", "POSITIONS", "TRIANGLES"),
        help="Repeat for each preset. Positions are float32 XYZ and triangles are uint32 triplets.",
    )
    parser.add_argument("--height", required=True, type=float, help="Shared height in metres")
    parser.add_argument(
        "--neck", nargs=2, type=float, required=True, metavar=("FADE_START", "HEAD_LOCK"),
        help="Neck transition limits in metres after height normalization",
    )
    parser.add_argument("output", type=Path, help="Path to a new .glb")
    args = parser.parse_args()
    try:
        cook(args)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
