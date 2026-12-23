"""Fit original studio shorts to the Persona MHR v1.2.2 full-body starter."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct


# Metres in the verified full-body starter's mesh coordinate system.
BANDS = (
    (0.665, 0.678, "shorts hem", (0.085, 0.15, 0.19, 1.0)),
    (0.678, 1.007, "shorts fabric", (0.036, 0.071, 0.093, 1.0)),
    (1.007, 1.035, "shorts waistband", (0.066, 0.115, 0.14, 1.0)),
)
CLEARANCE = 0.007
FORMATS = {5121: "B", 5123: "H", 5125: "I", 5126: "f"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def glb_read(path):
    source = path.read_bytes()
    if len(source) < 28:
        raise ValueError("Expected a self-contained GLB.")
    magic, version, length, json_size, kind = struct.unpack_from("<4sIII4s", source)
    if (magic, version, length, kind) != (b"glTF", 2, len(source), b"JSON"):
        raise ValueError("Expected a self-contained GLB 2.0 file.")
    end = 20 + json_size
    size, kind = struct.unpack_from("<I4s", source, end)
    if kind != b"BIN\0" or end + 8 + size != len(source):
        raise ValueError("Expected a single BIN chunk.")
    return json.loads(source[20:end]), source[end + 8:]


def array(document, binary, accessor_index):
    accessor = document["accessors"][accessor_index]
    width = WIDTHS[accessor["type"]]

    def unpack(view_index, offset, data_type, count, size):
        view = document["bufferViews"][view_index]
        unpacker = struct.Struct("<" + FORMATS[data_type] * size)
        first = view.get("byteOffset", 0) + offset
        stride = view.get("byteStride", unpacker.size)
        return [unpacker.unpack_from(binary, first + stride * i) for i in range(count)]

    count = accessor["count"]
    data_type = accessor["componentType"]
    if "bufferView" in accessor:
        result = unpack(accessor["bufferView"], accessor.get("byteOffset", 0), data_type, count, width)
    else:
        result = [(0,) * width] * count
    if "sparse" in accessor:
        sparse = accessor["sparse"]
        indices = sparse["indices"]
        values = sparse["values"]
        locations = unpack(indices["bufferView"], indices.get("byteOffset", 0),
                           indices["componentType"], sparse["count"], 1)
        replacements = unpack(values["bufferView"], values.get("byteOffset", 0),
                              data_type, sparse["count"], width)
        for (index,), value in zip(locations, replacements):
            result[index] = value
    return result


def mix(weights, rows):
    return tuple(sum(factor * value for factor, value in zip(weights, item)) for item in zip(*rows))


def clip_polygon(polygon, heights, level, keep_above):
    output = []
    for start, end in zip(polygon[-1:] + polygon[:-1], polygon):
        a = sum(x * y for x, y in zip(start, heights))
        b = sum(x * y for x, y in zip(end, heights))
        inside_a = a >= level if keep_above else a <= level
        inside_b = b >= level if keep_above else b <= level
        if inside_a != inside_b:
            t = (level - a) / (b - a)
            output.append(tuple(x + (y - x) * t for x, y in zip(start, end)))
        if inside_b:
            output.append(end)
    return output


def trim(positions, indices):
    vertices, faces, cache = [], [[] for _ in BANDS], {}
    triangle = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for corners in itertools.batched(indices, 3, strict=True):
        points = [positions[index] for index in corners]
        # Reject hands that share the waistband height in the neutral A pose.
        if any(abs(x) > 0.28 for x, _, _ in points):
            continue
        heights = [point[1] for point in points]
        for band, (lower, upper, _, _) in enumerate(BANDS):
            if max(heights) <= lower or min(heights) >= upper:
                continue
            polygon = clip_polygon(triangle, heights, lower, True)
            polygon = clip_polygon(polygon, heights, upper, False)
            face = []
            for factors in polygon:
                point = mix(factors, points)
                anchor = tuple(sorted((index, round(weight, 9))
                                      for index, weight in zip(corners, factors)
                                      if weight > 1e-9))
                if anchor not in cache:
                    cache[anchor] = len(vertices)
                    vertices.append((corners, factors, point))
                index = cache[anchor]
                if not face or face[-1] != index:
                    face.append(index)
            for i in range(1, len(face) - 1):
                tri = (face[0], face[i], face[i + 1])
                if len(set(tri)) == 3:
                    faces[band].extend(tri)
    return vertices, faces


def append_accessor(document, binary, rows, data_type, kind, bounds=False):
    width = WIDTHS[kind]
    packer = struct.Struct("<" + FORMATS[data_type] * width)
    binary.extend(bytes((-len(binary)) % 4))
    offset = len(binary)
    for row in rows:
        binary.extend(packer.pack(*row))
    view = len(document["bufferViews"])
    document["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(binary) - offset})
    index = len(document["accessors"])
    accessor = {"bufferView": view, "componentType": data_type, "count": len(rows), "type": kind}
    if bounds:
        extents = list(zip(*rows))
        accessor.update(min=[min(values) for values in extents], max=[max(values) for values in extents])
    document["accessors"].append(accessor)
    return index


def cook(source, output):
    document, original = glb_read(source)
    body_index, = [i for i, node in enumerate(document["nodes"])
                   if node.get("name") == "MHR full-body LOD 1" and "skin" in node]
    body_node = document["nodes"][body_index]
    body_mesh = document["meshes"][body_node["mesh"]]
    primitive, = body_mesh["primitives"]
    body_parent, = [node for node in document["nodes"] if body_index in node.get("children", [])]
    if any(prop in body_node for prop in ("rotation", "matrix", "scale", "translation")):
        raise ValueError("Expected the original MHR mesh coordinate frame.")
    attr = {name: array(document, original, index) for name, index in primitive["attributes"].items()}
    positions, normals, uvs = (attr[name] for name in ("POSITION", "NORMAL", "TEXCOORD_0"))
    indices = [i for (i,) in array(document, original, primitive["indices"])]
    if (len(positions), len(indices), len(primitive["targets"])) != (19455, 110622, 117):
        raise ValueError("Expected the verified Persona LOD 1 starter.")
    fitted, faces = trim(positions, indices)
    garment_positions, garment_normals, garment_uvs, joints, weights = [], [], [], [], []
    for corners, factors, pos in fitted:
        normal = mix(factors, [normals[i] for i in corners])
        normal = tuple(value / math.sqrt(sum(n*n for n in normal)) for value in normal)
        garment_positions.append(tuple(x + n * CLEARANCE for x, n in zip(pos, normal)))
        garment_normals.append(normal)
        garment_uvs.append(mix(factors, [uvs[index] for index in corners]))
        skin = {}
        for vertex, factor in zip(corners, factors):
            for joint, weight in zip(attr["JOINTS_0"][vertex], attr["WEIGHTS_0"][vertex]):
                skin[joint] = skin.get(joint, 0.0) + factor * weight
        strongest = sorted(skin.items(), key=lambda item: (-item[1], item[0]))[:4]
        total = sum(weight for _, weight in strongest)
        if total <= 0:
            raise ValueError("A garment anchor has no skin weights.")
        strongest.extend([(0, 0)] * (4 - len(strongest)))
        joints.append(tuple(joint for joint, _ in strongest))
        weights.append(tuple(weight / total for _, weight in strongest))

    binary = bytearray(original)
    attributes = {
        "POSITION": append_accessor(document, binary, garment_positions, 5126, "VEC3", bounds=True),
        "NORMAL": append_accessor(document, binary, garment_normals, 5126, "VEC3"),
        "TEXCOORD_0": append_accessor(document, binary, garment_uvs, 5126, "VEC2"),
        "JOINTS_0": append_accessor(document, binary, joints, 5121, "VEC4"),
        "WEIGHTS_0": append_accessor(document, binary, weights, 5126, "VEC4"),
    }
    targets, zero = [], None
    for target in primitive["targets"]:
        if "POSITION" not in target:
            raise ValueError("Expected authored MHR position targets.")
        deltas = array(document, original, target["POSITION"])
        anchored = [mix(factors, [deltas[i] for i in corners]) for corners, factors, _ in fitted]
        empty = not any(any(delta) for delta in anchored)
        if not empty or zero is None:
            accessor = append_accessor(document, binary, anchored, 5126, "VEC3", bounds=True)
            if empty:
                zero = accessor
        else:
            accessor = zero
        targets.append({"POSITION": accessor})
    parts = []
    for band, (_, _, name, color) in enumerate(BANDS):
        material = len(document["materials"])
        document["materials"].append({
            "name": name, "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": color, "metallicFactor": 0, "roughnessFactor": 0.87},
        })
        index_width = 5123 if len(fitted) < 65536 else 5125
        index_accessor = append_accessor(document, binary, [(index,) for index in faces[band]], index_width, "SCALAR")
        parts.append({"attributes": attributes, "indices": index_accessor, "material": material, "targets": targets})
    garment_mesh = len(document["meshes"])
    document["meshes"].append({
        "name": "Original studio training shorts", "primitives": parts, "weights": body_mesh["weights"],
        "extras": {"targetNames": body_mesh["extras"]["targetNames"]},
    })
    body_parent["children"].append(len(document["nodes"]))
    document["nodes"].append({
        "name": "Original studio training shorts", "mesh": garment_mesh, "skin": body_node["skin"],
    })
    document["buffers"][0]["byteLength"] = len(binary)
    encoded = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 4)
    binary.extend(bytes((-len(binary)) % 4))
    with output.open("xb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(encoded) + len(binary), len(encoded), b"JSON"))
        stream.write(encoded)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)

    print(json.dumps({
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "original_bin_prefix_bytes": len(original), "vertices": len(fitted),
        "faces": sum(len(part) for part in faces) // 3, "linked_mhr_shape_targets": len(targets),
        "clearance_metres": CLEARANCE, "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cook(args.source, args.output)
