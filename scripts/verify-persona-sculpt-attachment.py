#!/usr/bin/env python3
"""Verify a frozen-topology Persona garment edit through Polymour's OBJ tools."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess


def read_glb(path):
    data = path.read_bytes()
    magic, version, size, json_size, kind = struct.unpack_from("<4sIII4s", data)
    assert (magic, version, size, kind) == (b"glTF", 2, len(data), b"JSON")
    start = 20 + json_size
    bin_size, kind = struct.unpack_from("<I4s", data, start)
    assert kind == b"BIN\x00" and start + 8 + bin_size == len(data)
    return json.loads(data[20:start]), data[start + 8:]


def positions(document, binary, index):
    accessor = document["accessors"][index]
    assert accessor["componentType"] == 5126 and accessor["type"] == "VEC3"
    view = document["bufferViews"][accessor["bufferView"]]
    stride = view.get("byteStride", 12)
    first = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return [struct.unpack_from("<3f", binary, first + i * stride)
            for i in range(accessor["count"])]


def call(process, token, tool, **arguments):
    request = {"jsonrpc": "2.0", "id": token, "method": "tools/call",
               "params": {"name": tool, "arguments": arguments}}
    process.stdin.write(json.dumps(request) + "\n")
    process.stdin.flush()
    response = json.loads(process.stdout.readline())
    assert response["id"] == token and "error" not in response, response
    result = response["result"]
    assert not result.get("isError"), result
    return json.loads(result["content"][0]["text"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sculpt", type=Path)
    parser.add_argument("polymour", type=Path, help="headless Polymour OBJ reader and MCP stdio")
    parser.add_argument("source", type=Path)
    parser.add_argument("mesh", type=int)
    parser.add_argument("primitive", type=int)
    parser.add_argument("output", type=Path, help="new directory for verification artifacts")
    args = parser.parse_args()
    output = args.output.absolute()
    output.mkdir()

    def cli(*command):
        return subprocess.check_output([args.sculpt, *command], text=True).strip()

    before_digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    original, original_bin = read_glb(args.source)
    revision = "12"
    checkout = output / "checkout"
    cli("checkout", args.source, str(args.mesh), str(args.primitive), revision, checkout)
    with subprocess.Popen(
        [args.polymour, checkout / "component.obj"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as session:
        call(session, 1, "export_scene", format="obj", path=str(output / "unaltered.obj"))
        edit = call(session, 2, "wrangle_mesh", name="PersonaSculpt", expr="@P.z += 0.001;")
        call(session, 3, "export_scene", format="obj", path=str(output / "edited.obj"))
        session.stdin.close()
        assert session.wait(timeout=15) == 0

    cli("propose", args.source, checkout, output / "unaltered.obj", output / "no-op.json")
    cli("apply", args.source, revision, output / "no-op.json", output / "no-op.glb")
    assert hashlib.sha256((output / "no-op.glb").read_bytes()).hexdigest() == before_digest

    proposal = output / "proposal.json"
    cli("propose", args.source, checkout, output / "edited.obj", proposal)
    edits = json.loads(proposal.read_text())["offsets"]
    assert len(edits) == edit["vertices_modified"] > 0
    offsets = {change["vertex"]: change["offset"] for change in edits}
    assert all(x == z == 0 and abs(y - 0.001) < 1e-6 for x, y, z in offsets.values())

    edited_file = output / "edited.glb"
    cli("apply", args.source, revision, proposal, edited_file)
    updated, updated_bin = read_glb(edited_file)
    assert updated_bin.startswith(original_bin)
    old_position = original["meshes"][args.mesh]["primitives"][args.primitive]["attributes"]["POSITION"]
    new_position = len(original["accessors"])
    assert len(updated["accessors"]) == new_position + 1
    assert len(updated["bufferViews"]) == len(original["bufferViews"]) + 1
    before = positions(original, original_bin, old_position)
    after = positions(updated, updated_bin, new_position)
    assert len(after) == len(before)
    for i, (old, actual) in enumerate(zip(before, after)):
        delta = offsets.get(i, (0, 0, 0))
        expected = struct.pack("<3f", *(p + d for p, d in zip(old, delta)))
        assert struct.pack("<3f", *actual) == expected, i

    # Apart from the new positions and their references, the full JSON is
    # identical. This covers indices, UVs, weights, rigs, and sibling meshes.
    expected = copy.deepcopy(original)
    expected["accessors"].append(updated["accessors"][-1])
    expected["bufferViews"].append(updated["bufferViews"][-1])
    expected["buffers"][0]["byteLength"] = len(updated_bin)
    shared = 0
    for primitive in expected["meshes"][args.mesh]["primitives"]:
        if primitive["attributes"]["POSITION"] == old_position:
            primitive["attributes"]["POSITION"] = new_position
            shared += 1
    assert updated == expected

    stale_path = output / "stale.glb"
    stale = subprocess.run([
        args.sculpt, "apply", args.source, str(int(revision) + 1), proposal, stale_path,
    ], capture_output=True, text=True)
    assert stale.returncode != 0 and "revision changed" in stale.stderr and not stale_path.exists()
    assert hashlib.sha256(args.source.read_bytes()).hexdigest() == before_digest
    guide_bindings = original.get("extras", {}).get("foreplayProceduralGroom", {}).get("bindings", [])
    receipt = {"source": args.source.name, "sha256": before_digest,
               "mesh": args.mesh, "primitive": args.primitive,
               "changed_vertices": len(offsets), "related_material_sections": shared,
               "original_skins": len(original.get("skins", [])),
               "original_guide_bindings": len(guide_bindings),
               "other_meshes_exact": len(original["meshes"]) - 1,
               "no_op_byte_identical": True, "stale_rejected": True}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
