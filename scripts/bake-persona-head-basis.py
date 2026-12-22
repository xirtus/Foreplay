#!/usr/bin/env python3
"""Append sampled jaw and nose width controls to an exactly matched GLB rest mesh."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def glb_document(data):
    magic, version, total, length, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, total, kind) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("expected a complete GLB 2.0 document")
    offset = 20 + length
    size, kind = struct.unpack_from("<I4s", data, offset)
    if kind != b"BIN\x00" or offset + 8 + size != len(data):
        raise ValueError("expected one embedded GLB buffer")
    return json.loads(data[20:offset]), data[offset + 8:]


def positions(document, binary, accessor):
    field = document["accessors"][accessor]
    view = document["bufferViews"][field["bufferView"]]
    if (field["componentType"], field["type"], view["buffer"]) != (5126, "VEC3", 0):
        raise ValueError("the position accessor must be an embedded float VEC3")
    if "sparse" in field or field.get("normalized"):
        raise ValueError("the source position accessor must be dense")
    offset = view.get("byteOffset", 0) + field.get("byteOffset", 0)
    return np.ndarray(
        (field["count"], 3), dtype="<f4", buffer=binary,
        offset=offset, strides=(view.get("byteStride", 12), 4),
    )


def sample(directory, name, expected_shape):
    if Path(name).name != name:
        raise ValueError("sample names must be file stems")
    array = np.fromfile(directory / f"{name}.f32", dtype="<f4").reshape(-1, 3)
    if array.shape != expected_shape or not np.isfinite(array).all():
        raise ValueError(f"{name} differs from the neutral sampling layout")
    return array


def error(reference, predicted):
    millimeters = np.linalg.norm(predicted - reference, axis=1) * 1000
    return float(millimeters.max(initial=0))


def bake(source, samples, mesh_index, limit_mm):
    original, binary = glb_document(source)
    document = copy.deepcopy(original)
    metadata = json.loads((samples / "native-sampling.json").read_text())
    mesh = document["meshes"][mesh_index]
    if len(mesh["primitives"]) != 1 or mesh.get("weights"):
        raise ValueError("select a single-primitive neutral mesh without existing morphs")
    primitive = mesh["primitives"][0]
    if primitive.get("targets") or any(
        node.get("mesh") == mesh_index and "weights" in node for node in document["nodes"]
    ):
        raise ValueError("select a mesh without existing morph defaults")
    neutral = positions(document, binary, primitive["attributes"]["POSITION"])
    reference = sample(samples, "neutral", neutral.shape)
    if not np.array_equal(neutral, reference):
        raise ValueError("source positions do not exactly match the sampled neutral")

    out = bytearray(binary)
    targets = {}
    reports = {}
    endpoint_rows = metadata["endpointSamples"]
    held_out_rows = metadata["heldOut"]
    if len(endpoint_rows) != 4 or not held_out_rows:
        raise ValueError("the basis needs four signed endpoints and held-out samples")
    for name, jaw, nose in endpoint_rows:
        active = [(axis, value) for axis, value in (("jaw", jaw), ("nose", nose)) if value]
        if len(active) != 1:
            raise ValueError("each endpoint must isolate one signed axis")
        axis, value = active[0]
        key = (axis, value > 0)
        if key in targets or name in reports:
            raise ValueError("the signed endpoints must have unique axes and names")
        pose = sample(samples, name, neutral.shape)
        delta = (pose - neutral).astype("<f4")
        view = len(document["bufferViews"])
        accessor = len(document["accessors"])
        document["bufferViews"].append({
            "buffer": 0, "byteOffset": len(out), "byteLength": delta.nbytes, "target": 34962,
        })
        document["accessors"].append({
            "bufferView": view, "componentType": 5126, "type": "VEC3", "count": len(delta),
            "min": delta.min(axis=0).tolist(), "max": delta.max(axis=0).tolist(),
        })
        primitive.setdefault("targets", []).append({"POSITION": accessor})
        out.extend(delta.tobytes())
        targets[key] = (name, abs(value), accessor)
        reports[name] = {
            "slider_endpoint": value,
            "max_delta_mm": error(neutral, pose),
            "max_endpoint_error_mm": error(pose, neutral + positions(document, out, accessor)),
        }
        if reports[name]["max_endpoint_error_mm"] > limit_mm:
            raise ValueError(f"{name} failed its endpoint check")

    held_out = {}
    for name, jaw, nose in held_out_rows:
        pose = sample(samples, name, neutral.shape)
        predicted = neutral.copy()
        weights = {}
        for axis, value in (("jaw", jaw), ("nose", nose)):
            if value:
                control, extent, target = targets[(axis, value > 0)]
                weight = abs(value) / extent
                if not 0 < weight < 1:
                    raise ValueError(f"{name} is outside the held-out interpolation domain")
                weights[control] = weight
                predicted += positions(document, out, target) * weight
        maximum = error(pose, predicted)
        if maximum > limit_mm:
            raise ValueError(f"{name} exceeds the measured tolerance: {maximum:.6f} mm")
        held_out[name] = {"weights": weights, "max_error_mm": maximum}

    mesh["weights"] = [0.0] * len(reports)
    mesh.setdefault("extras", {})["targetNames"] = list(reports)
    document["buffers"][0]["byteLength"] = len(out)
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    output = (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(out), len(header), b"JSON")
        + header + struct.pack("<I4s", len(out), b"BIN\x00") + out
    )
    return output, {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "mesh": mesh_index,
        "source_vertex_count": len(neutral),
        "endpoints": reports,
        "held_out": held_out,
        "maximum_allowed_error_mm": limit_mm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesh", type=int, default=0)
    parser.add_argument("--max-error-mm", type=float, required=True)
    args = parser.parse_args()
    if args.mesh < 0 or not np.isfinite(args.max_error_mm) or args.max_error_mm <= 0:
        parser.error("use a nonnegative mesh index and a finite positive tolerance")
    output, receipt = bake(args.source.read_bytes(), args.samples, args.mesh, args.max_error_mm)
    with args.output.open("xb") as destination:
        destination.write(output)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
