#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cook two camera-only Core overrides into the local mounted scene."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
from contextlib import closing

from ue_city_properties import Decoder, read_package, require
from ue_hyper_exhibit import objects, verified_packages
from ue_hyper_world import read_checked
from ue_motion_mount import write
from ue_motion_tracks import CHANNELS, channel

LEVEL = "LI_Sequences"
SHOWCASE = "Map_GDS-C_Showcase"
KIND = "MovieSceneDoubleChannel"


def track(root, row, pkg):
    # Frame numbers and tangents are in the MovieScene time domain. The
    # channel's separate authoring-rate metadata does not retime its keys.
    raw = read_checked(root, row)
    header = read_package(root / row["path"], len(raw))[1]
    require(header and header["ue5"] == pkg["version"], "sequence version")
    decoder = Decoder(header)
    decoder.header(raw[:header["total_header_size"]])
    nodes = list(objects(pkg).values())

    def one(kind):
        node, = [(o, d) for o, d in nodes if o["class"] == kind]
        return node

    camera = one("CineCameraComponent")[1]
    movie, info = one("MovieScene")
    section, _ = one("MovieScene3DTransformSection")
    cut, _ = one("MovieSceneCameraCutSection")
    require(info["TickResolution"] == {"Numerator": 24000} and info["DisplayRate"] == {"Numerator": 30},
            "unsupported sequence clock")
    for obj in (movie, section, cut):
        span, = [p for p in obj["properties"] if p["name"] in ("PlaybackRange", "SectionRange")]
        require(span["size"] == 10 and struct.unpack_from("<BiBi", raw, obj["property_offset"]+span["offset"])
                == (1, 0, 0, 120000), "unsupported playback span")
    require(camera["CurrentHorizontalFOV"] == 90., "unexpected camera lens")
    fields = {}
    for p in section["properties"]:
        if p["name"] not in ("Translation", "Rotation", "Scale"):
            continue
        start = section["property_offset"]+p["offset"]
        chunk = raw[start:start+p["size"]]
        require(p["params"][0][0] == KIND, "transform type")
        stats, rate = channel(chunk, KIND, decoder.versions)
        size = stats["keys"]
        require(rate == (60000, 1) and size == (1 if p["name"] == "Scale" else 7), "channel layout")
        fmt = CHANNELS[KIND]
        result = []
        for j in range(size):
            frame, = struct.unpack_from("<i", chunk, 10+4*j)
            val, arrive, leave, _, _, weight, mode, _ = fmt.unpack_from(chunk, 18+4*size+fmt.size*j)
            require(not weight and mode == (1 if size == 1 else 2), "unsupported interpolation")
            require(frame == min(20000*j, 119200) and (size > 1 or val == 1.), "key timing or scale")
            result.append([val, arrive, leave])
        key = p["name"], p.get("index", 0)
        require(key not in fields, "duplicate channel")
        fields[key] = result
    require(len(fields) == 9, "transform coverage")
    axes = [fields[k, n] for k in ("Translation", "Rotation") for n in range(3)]
    return dict(package=row["id"], fov=camera["CurrentHorizontalFOV"], axes=axes)


def cook(root):
    pad = "BP_InteractionPad_StartSequence"
    manager = "AC_PC_SequenceManager"
    names = ["LS_GDS-C_ShowcasePlayback", "LS_GDS-C_ShowcaseSkippable"]
    mount, sha, packages = verified_packages([LEVEL, pad, manager, *names])
    for name, targets in [(pad, {"BeginOverlap Local", "GetCurrentLevelName", "Map_Find",
                                 "Client_Create Sequence"}),
                          (manager, {"CreateLevelSequencePlayer", "GoToEndAndStop", "Try Skip_Event"})]:
        found = {v for o, d in objects(packages[name]).values()
                 for v in (d.get("CustomFunctionName"), d.get("EventReference", {}).get("MemberName"),
                           d.get("FunctionReference", {}).get("MemberName"))}
        require(targets <= found, "sequence contract")
    entries = []
    db = (mount/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as con:
        con.row_factory = sqlite3.Row
        for actor, data in objects(packages[LEVEL]).values():
            if actor["class"] != pad+"_C":
                continue
            binding = dict(data["SequenceOverridesByMap"])[SHOWCASE]
            name = binding["LevelSequencetotrigger"][1]
            require(name in names, "unresolved sequence override")
            pkg = packages[name]
            row, = con.execute("select * from files where path=?", (pkg["path"],))
            entries.append(dict(export=actor["id"], skippable=binding.get("Skippable", False),
                                **track(root, row, pkg)))
    require(sorted((v["export"], v["package"], v["skippable"]) for v in entries)
            == [(31, 9459, True), (32, 9458, False)], "sequence coverage")
    return mount, dict(version=1, property_sha256=sha, entries=entries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    root, payload = cook(args.project.resolve(strict=True))
    result = root / "scene-sequences.json"
    blob = (json.dumps(payload, sort_keys=True, allow_nan=False)+"\n").encode()
    if args.write:
        write(result, blob)
    require(result.read_bytes() == blob, "stale camera tracks")
    print("Verified 2 Core cameras, 84 timed transform keys and 6 fixed scales",
          hashlib.sha256(blob).hexdigest())
