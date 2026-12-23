#!/usr/bin/env python3
"""Report source capabilities for local Persona GLBs from their glTF metadata."""

import argparse
import json
from pathlib import Path
import struct


def inspect(path):
    with path.open("rb") as source:
        magic, version, length, json_size, chunk_type = struct.unpack("<4sIII4s", source.read(20))
        if (magic, version, chunk_type) != (b"glTF", 2, b"JSON"):
            raise ValueError("expected a GLB 2.0 JSON chunk")
        if length != path.stat().st_size or not 0 < json_size <= min(16 * 1024 * 1024, length - 20):
            raise ValueError("invalid GLB size")
        asset = json.loads(source.read(json_size))
    meshes = asset.get("meshes", [])
    nodes = asset.get("nodes", [])
    skins = asset.get("skins", [])
    rigged_meshes = {
        node["mesh"] for node in nodes
        if "mesh" in node and "skin" in node and skins[node["skin"]].get("joints")
    }
    morphs = {
        name for mesh in meshes
        for name in (mesh.get("extras") or {}).get("targetNames", [])
        if isinstance(name, str)
    }
    normal_names = {name.lower().replace("_", " ").strip() for name in morphs}
    gaze = sorted(name for name in normal_names if "gaze" in name)
    blink = sorted(name for name in normal_names if "blink" in name)
    materials = asset.get("materials", [])
    live_eyes = [
        mesh.get("name", "unnamed mesh") for mesh in meshes
        if "eye" in mesh.get("name", "").lower()
        and any(primitive.get("targets") for primitive in mesh.get("primitives", []))
    ]
    return {
        "file": str(path),
        "meshes": len(meshes),
        "rigged_meshes": sorted(rigged_meshes),
        "joint_counts": [len(skin.get("joints", [])) for skin in skins],
        "clips": len(asset.get("animations", [])),
        "morphs": len(morphs),
        "gaze": gaze,
        "blink": blink,
        "eye_morph_meshes": live_eyes,
        "maps": {
            "base_color": sum("baseColorTexture" in material.get("pbrMetallicRoughness", {}) for material in materials),
            "normal": sum("normalTexture" in material for material in materials),
            "metallic_roughness": sum(
                "metallicRoughnessTexture" in material.get("pbrMetallicRoughness", {}) for material in materials
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--require-rig", action="store_true")
    parser.add_argument("--require-gaze", action="store_true")
    parser.add_argument("--require-blink", action="store_true")
    args = parser.parse_args()
    reports = []
    passed = True
    for path in args.files:
        try:
            report = inspect(path)
            required = {
                "skinned mesh": not args.require_rig or report["rigged_meshes"],
                "authored gaze": not args.require_gaze or report["gaze"],
                "authored blink": not args.require_blink or report["blink"],
            }
            report["missing_required_metadata"] = [key for key, available in required.items() if not available]
            passed &= not report["missing_required_metadata"]
        except (OSError, ValueError, TypeError, IndexError, struct.error) as error:
            report = {"file": str(path), "error": str(error)}
            passed = False
        reports.append(report)
    print(json.dumps(reports, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
