#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Append a small synthetic shoulder/torso clip to a Persona Tina GLB.

The clip is authored here from the skeleton's rest local rotations only:
17 keys over 1 s, clavicle_l local-Z swing 24 degrees (sin-shaped), spine_03
8 degrees. No external or captured reference motion is read. It adds one
glTF animation and one set of accessors; all existing bytes stay in place.
"""
import argparse, json, math, struct
from pathlib import Path

CLIP_NAME = "Persona synthetic shoulder torso check"



def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def axis_angle_z(angle):
    return (0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0))


def parse(path):
    data = path.read_bytes()
    magic, version, size, jlen, kind = struct.unpack_from("<4sIII4s", data, 0)
    assert (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON")
    at = 20 + jlen
    blen, bkind = struct.unpack_from("<I4s", data, at)
    assert bkind == b"BIN\x00" and at + 8 + blen == size
    return json.loads(data[20:at]), bytearray(data[at + 8:])


def build(doc, binary, joints):
    assert not any(a.get("name") == CLIP_NAME for a in doc.get("animations", []))
    nodes = {n.get("name"): i for i, n in enumerate(doc["nodes"])}
    keys = 17
    times = [i / (keys - 1) for i in range(keys)]
    view_start = len(binary)

    def add_view(payload):
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(payload)
        doc["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(payload)})
        return len(doc["bufferViews"]) - 1

    times_view = add_view(struct.pack("<%df" % keys, *times))
    doc["accessors"].append({"bufferView": times_view, "componentType": 5126, "count": keys,
                             "type": "SCALAR", "min": [0.0], "max": [1.0]})
    times_accessor = len(doc["accessors"]) - 1
    samplers = []
    channels = []
    for joint, degrees in joints:
        node = nodes[joint]
        rest = tuple(doc["nodes"][node]["rotation"])
        out = []
        for t in times:
            theta = math.radians(degrees) * math.sin(math.pi * t)
            q = qmul(rest, axis_angle_z(theta))
            norm = math.sqrt(sum(c * c for c in q))
            out.append(tuple(c / norm for c in q))
        payload = b"".join(struct.pack("<4f", *q) for q in out)
        view = add_view(payload)
        doc["accessors"].append({"bufferView": view, "componentType": 5126, "count": keys,
                                 "type": "VEC4"})
        accessor = len(doc["accessors"]) - 1
        samplers.append({"input": times_accessor, "output": accessor, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": "rotation"}})
    doc.setdefault("animations", []).append({"name": CLIP_NAME, "samplers": samplers, "channels": channels})
    doc["buffers"][0]["byteLength"] = len(binary)
    content = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    content += b" " * (-len(content) % 4)
    size = 28 + len(content) + len(binary)
    return (struct.pack("<4sIII4s", b"glTF", 2, size, len(content), b"JSON") + content
            + struct.pack("<I4s", len(binary), b"BIN\x00") + bytes(binary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--clavicle", type=float, default=16.0, help="peak clavicle_l local-Z degrees")
    parser.add_argument("--spine", type=float, default=0.0, help="peak spine_03 local-Z degrees")
    args = parser.parse_args()
    joints = [("clavicle_l", args.clavicle)]
    if args.spine != 0.0:
        joints.append(("spine_03", args.spine))
    for path in args.paths:
        doc, binary = parse(path)
        old = len(binary)
        out = build(doc, binary, joints)
        path.write_bytes(out)
        print(f"{path}: appended {CLIP_NAME!r} {joints}; bin {old}->{len(binary)}; bytes {len(out)}")


if __name__ == "__main__":
    main()
