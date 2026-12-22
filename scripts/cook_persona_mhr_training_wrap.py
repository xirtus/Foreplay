"""Cook an independent loose training wrap on the bare Persona MHR starter."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_garment_compression import write_glb
from cook_persona_mhr_motion_studies import FRAME_COUNT, FPS, REACH, SQUAT, Rig, add_clip, reach, squat
from cook_persona_mhr_reciprocal_garment import skin_palette
from cook_persona_mhr_studio_shorts import append_accessor, glb_read


NAME = "Original loose training wrap"
SECTORS = 56
# Height, lateral radius, fore-aft radius, and anterior offset in metres.
# The flared hem and shaped waistband come from this independent pattern.
RINGS = (
    (0.833, 0.245, 0.201, 0.016),
    (0.842, 0.242, 0.199, 0.016),
    (0.860, 0.236, 0.196, 0.016),
    (0.880, 0.230, 0.194, 0.016),
    (0.900, 0.225, 0.192, 0.016),
    (0.920, 0.221, 0.191, 0.016),
    (0.940, 0.217, 0.190, 0.016),
    (0.960, 0.213, 0.188, 0.015),
    (0.980, 0.207, 0.184, 0.015),
    (1.000, 0.201, 0.179, 0.014),
    (1.013, 0.195, 0.174, 0.013),
    (1.024, 0.189, 0.168, 0.012),
    (1.036, 0.185, 0.163, 0.011),
    (1.047, 0.188, 0.165, 0.016),
)
MATERIALS = (
    ("Wrap hem", [0.08, 0.17, 0.15, 1.0]),
    ("Wrap shell", [0.10, 0.21, 0.19, 1.0]),
    ("Wrap waistband", [0.04, 0.09, 0.08, 1.0]),
)


def point(ring, angle):
    y, lateral, depth, center = ring
    return Vector((lateral * math.sin(angle), y, depth * math.cos(angle) + center))


def geometry():
    positions, normals, uvs = [], [], []
    for row, ring in enumerate(RINGS):
        for col in range(SECTORS + 1):
            angle = (col % SECTORS) * (math.tau / SECTORS)
            positions.append(point(ring, angle))
            angular = Vector((ring[1] * math.cos(angle), 0.0, -ring[2] * math.sin(angle)))
            axial = point(RINGS[min(row + 1, len(RINGS) - 1)], angle) - point(RINGS[max(row - 1, 0)], angle)
            normals.append(angular.cross(axial).normalized())
            uvs.append((col / SECTORS, row / (len(RINGS) - 1)))
    bands = [[], [], []]
    for row in range(len(RINGS) - 1):
        band = 0 if row < 1 else (2 if row >= 10 else 1)
        for col in range(SECTORS):
            a = row * (SECTORS + 1) + col
            b = a + SECTORS + 1
            bands[band].extend((a, a + 1, b + 1, a, b + 1, b))
    return positions, normals, uvs, bands


def cook(source, output):
    document, original = glb_read(source)
    rig = Rig(document)
    body = rig.named["MHR full-body LOD 1"]
    if sum("mesh" in node for node in document["nodes"]) != 1:
        raise ValueError("Use the bare MHR starter. No existing garment is an input.")
    if not any(clip["name"] == "Forearm flex" for clip in document.get("animations", [])):
        raise ValueError("Use the original MHR starter containing Forearm flex.")
    skin_id = document["nodes"][body]["skin"]
    skin = document["skins"][skin_id]
    pelvis = skin["joints"].index(rig.named["root"])
    palette = skin_palette(document, original, skin, rig.rest_world)
    inverse = palette[pelvis].inverted()
    normal_transform = palette[pelvis].to_3x3().transposed()
    positions, normals, uvs, bands = geometry()
    binary = bytearray(original)
    attributes = {
        "POSITION": append_accessor(document, binary, [inverse @ p for p in positions], 5126, "VEC3", bounds=True),
        "NORMAL": append_accessor(document, binary, [(normal_transform @ n).normalized() for n in normals], 5126, "VEC3"),
        "TEXCOORD_0": append_accessor(document, binary, uvs, 5126, "VEC2"),
        "JOINTS_0": append_accessor(document, binary, [(pelvis, 0, 0, 0)] * len(positions), 5121, "VEC4"),
        "WEIGHTS_0": append_accessor(document, binary, [(1.0, 0.0, 0.0, 0.0)] * len(positions), 5126, "VEC4"),
    }
    primitives = []
    for (name, color), faces in zip(MATERIALS, bands):
        material = len(document["materials"])
        document["materials"].append({"name": name, "doubleSided": True,
                                      "pbrMetallicRoughness": {"baseColorFactor": color,
                                                               "metallicFactor": 0.0, "roughnessFactor": 0.94}})
        indices = append_accessor(document, binary, [(index,) for index in faces], 5123, "SCALAR")
        primitives.append({"indices": indices, "attributes": attributes, "material": material})
    mesh = len(document["meshes"])
    document["meshes"].append({"name": NAME, "primitives": primitives,
                               "extras": {"persona_pattern": "original circular training wrap v1"}})
    parent = rig.parent[body]
    document["nodes"][parent]["children"].append(len(document["nodes"]))
    document["nodes"].append({"name": NAME, "mesh": mesh, "skin": skin_id})
    times = append_accessor(document, binary, [(frame / FPS,) for frame in range(FRAME_COUNT)],
                            5126, "SCALAR", bounds=True)
    for clip, motion in ((SQUAT, squat), (REACH, reach)):
        add_clip(document, binary, times, rig, clip, motion)
    write_glb(document, binary, output)
    reopened, payload = glb_read(output)
    if not payload.startswith(original) or reopened["meshes"][mesh]["name"] != NAME:
        raise ValueError("The new garment did not preserve the original MHR payload.")
    print(json.dumps({"body_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "unchanged_body_binary_bytes": len(original), "garment": NAME,
                      "garment_vertices": len(positions), "garment_triangles": sum(map(len, bands)) // 3,
                      "piece_materials": [name for name, _ in MATERIALS],
                      "skin_driver": "pelvis root", "clips": [SQUAT, REACH]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cook(args.source, args.output)
