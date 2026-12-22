#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind LI_Guide's one skinned container and the actual PlayAnimation pin.

Mirrors USkeletalMeshComponent::PlayAnimation (SkeletalMeshComponent.cpp).
Only the private, local Hyper vault receives geometry and material data.
"""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct

from ue_actor_mount import actor, Bundle, guard_outputs, payload, require, values, write
from ue_hyper_items import data
from ue_motion_mount import destinations


def texture(bundle, i):
    raw, _, _, tags, tail = bundle.package(i)
    src = values(values({"properties": tags})["Source"])
    require(src.get("NumSlices", 1) == 1, "texture slices")
    fmt = src.get("Format", "TSF_BGRA8")
    method = src.get("CompressionFormat", "TSCF_None")
    if i in (7771,7773):
        require(fmt=="TSF_R16F" and method=="TSCF_None" and src.get("NumMips")==1, "scalar map")
        linear=bundle.unpack(payload(raw,tail))
        samples=src["SizeX"]*src["SizeY"]
        require(0 < samples <= 4096**2 and len(linear)==2*samples, "scalar extent")
        mean=math.fsum(v for (v,) in struct.iter_unpack("<e",linear))/samples
        require(0. <= mean <= 1., "scalar map range")
        return mean
    result = bundle.unpack(payload(raw, tail), ("tex" if i == 7770 else "tex-linear",
                                               str(src["SizeX"]), str(src["SizeY"]), fmt, method))
    magic, w, h = struct.unpack_from("<8sII", result)
    require(magic == b"FPUETEX1" and 0 < w <= 512 and 0 < h <= 512 and len(result) == 16+4*w*h,
            "texture dimensions")
    return result


def cook(bundle, folder, receipt):
    out = folder.parent / "motion"
    paths = {bundle.by_id[i][0]: i for i in (1708, 1789, 1790)}
    rows = {}
    digest = hashlib.sha256()
    with gzip.open(folder/"properties.jsonl.gz") as f:
        for line in f:
            digest.update(line)
            if any(path.encode() in line[:512] for path in paths):
                row = json.loads(line)
                if row["path"] in paths:
                    rows[paths[row["path"]]] = row
    require(digest.hexdigest() == json.loads(receipt.read_bytes())["uncompressed_sha256"], "source properties")
    require(len(rows) == 3, "guide dependencies")
    placed = {o["id"]: o for o in rows[1708]["objects"]}
    require(placed[91]["class"] == "BP_Lootchest_RPG_Locked_C"
            and data(placed[91])["SKM_TreasureChest"] == 423, "guide placement")
    for child, parent in ((423, 562), (562, 409), (409, 411)):
        record = data(placed[child])
        require(record["AttachParent"] == parent and placed[child]["outer"] == 91
                and not any(a in record for a in ("RelativeScale3D", "RelativeLocation", "RelativeRotation")),
                "guide transform")
    blueprint = rows[1789]
    nodes = {o["id"]: o for o in blueprint["objects"]}
    template = data(nodes[158])
    require(template["RelativeScale3D"] == [1.25]*3 and not template.get("RelativeLocation")
            and not template.get("RelativeRotation"), "scale")
    call = nodes[46]
    pins = {p["name"]: p for p in call["pins"]}
    require(data(call)["FunctionReference"]["MemberName"] == "PlayAnimation" and
            pins["bLooping"]["default"] == "false" and not pins["NewAnimToPlay"]["links"], "playback")
    imports = blueprint["imports"]
    for ref, i in [(template["SkinnedAsset"], 7767), (pins["NewAnimToPlay"]["default_object"], 7765)]:
        require(-len(imports) <= ref < 0, "animation import")
        _, kind, outer, name = imports[-1-ref]
        package = imports[-1-outer][3]
        require(kind == bundle.by_id[i][3] and package.endswith("/"+name) and
                bundle.by_name[package.casefold()] == i, "import path")
    raw, skeleton, info = actor(bundle, 7767)
    require(skeleton == 7769 and info["materials"] == [7766] and info["joints"] == 9, "guide mesh")
    clip, = [r for r in json.loads((out/"catalog.json").read_bytes())["clips"] if r["file_id"] == 7765]
    require(clip["path"] == bundle.by_id[7765][0] and clip["skeleton_id"] == skeleton
            and clip["additive"] == "AAT_None" and clip["joints"] == 16, "guide clip")
    images = {}
    for i, suffix in zip(range(7770, 7774), ["diff", "metal", "nor", "rough"]):
        require(bundle.by_id[i][0].endswith("_"+suffix+".uasset") and
                bundle.db.execute("SELECT 1 FROM edges WHERE src=7766 AND dst=?", (i,)).fetchone(), "material")
        images[i] = texture(bundle, i)
    # HyperSurface accepts one roughness and metallic factor per section.
    mat = {7766: dict(texture=7770, normal=7772, metallic=images[7771], roughness=images[7773])}
    meta = dict(mesh=7767, clip=clip, scale=template["RelativeScale3D"], property_sha256=digest.hexdigest())
    return {"treasure.fpa": raw, "treasure/7770.fpt": images[7770], "treasure/7772.fpt": images[7772],
            "treasure/materials.json": json.dumps(mat).encode(), "treasure.json": json.dumps(meta).encode()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--codec", required=True)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    folder, receipt = destinations("hyper-gamedev-suite")
    out = folder.parent/"motion"
    guard_outputs(args.root, out, out/"treasure")
    require(not (out/"treasure").is_symlink(), "unsafe output")
    with closing(sqlite3.connect((folder.parent/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        outputs = cook(Bundle("hyper-gamedev-suite", args.root, args.codec, db), folder, receipt)
    if not args.verify:
        (out/"treasure").mkdir(mode=0o700, exist_ok=True)
    for name, raw in outputs.items():
        if args.verify:
            require((out/name).read_bytes() == raw, "guide mount mismatch")
        else:
            write(out/name, raw)
    print("LI_Guide · 9 mesh joints, 16 animation joints, diffuse, normal, metal and roughness verified")
