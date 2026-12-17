#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind private movement clips with the actual AC_TraversalTracer ledge defaults."""
from contextlib import closing
import gzip
import hashlib
import json
import sqlite3

from ue_city_properties import destinations, require
from ue_hyper_items import data
from ue_motion_mount import write


def cook():
    folder, receipt = destinations("hyper-gamedev-suite")
    root = folder.parent
    db = (root / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as con:
        path, = con.execute("SELECT path FROM files WHERE id=5295").fetchone()
    require(path.endswith("/AC_TraversalTracer.uasset"), "tracer class")
    with closing(sqlite3.connect(db, uri=True)) as con:
        yard, = con.execute("SELECT path FROM files WHERE id=5434").fetchone()
    layout = None
    cfg = None
    h = hashlib.sha256()
    with gzip.open(folder / "properties.jsonl.gz") as lines:
        for line in lines:
            h.update(line)
            if yard.encode() in line[:1024]:
                row = json.loads(line)
                if row["path"] == yard:
                    objects = {o["id"]: data(o) for o in row["objects"]}
                    line_actor = objects[94]
                    poles = []
                    for side in ("A", "B"):
                        pole = line_actor["Pole"+side]
                        require(objects[pole]["AttachParent"] == line_actor["RootComponent"]
                                and objects[line_actor["OverlapBox"+side]]["AttachParent"] == pole
                                and objects[line_actor["CableAttach"+side]]["AttachParent"] == pole,
                                "unresolved endpoint")
                        poles.append(objects[pole].get("RelativeLocation",[0.,0.,0.]))
                    require(objects[line_actor["CableAtoB"]]["AttachEndTo"]["OtherActor"]==94,
                            "different cable owner")
                    layout = poles
            if path.encode() in line[:1024]:
                row = json.loads(line)
                if row["path"] == path:
                    cfg, = [data(o) for o in row["objects"] if o["name"] == "Default__AC_TraversalTracer_C"]
    require(h.hexdigest() == json.loads(receipt.read_bytes())["uncompressed_sha256"], "property stream")
    out = root / "motion"
    index = {row["file_id"]: row for row in json.loads((out / "catalog.json").read_bytes())["clips"]}
    roles = {"mantle": 4899, "climb": 4835}
    clips = {name: index[file_id] for name, file_id in roles.items()}
    for name, c in clips.items():
        require(c["skeleton_id"] == 5245 and c["additive"] == "AAT_None" and c["root_motion"]
                and name in c["path"].lower() and c["duration"] > 1., "traversal clip")
    defaults = json.loads((root / "gameplay/input.json").read_bytes())["defaults"]
    cmc, = [d for d in defaults if d["owner"] == "SandboxCharacter_CMC"]
    swim, = [d["values"] for d in defaults if d["owner"] == "BP_MM_HyperSwimming"]
    def speeds(key):
        return [cmc["values"][f"{key}Speeds.{k}"] * .01 for k in "XYZ"]
    require(layout is not None, "missing locomotion exhibit")
    result = dict(clips=clips, poles=layout, crouch_height=cmc["components"]["CharMoveComp"]["CrouchedHalfHeight"] * .02,
                  crouch=speeds("Crouch"), walk=speeds("Walk"), swim=[swim[k] * .01 for k in ("SwimSpeed","SprintSwimSpeed")],
                  width=cfg["Min Ledge Width"] * .01,
                  depth=cfg["Min Front Ledge Depth"] * .01,
                  lateral=cfg["Max Ledge Sideways Depth"] * .01)
    write(out / "traversal.json", json.dumps(result, sort_keys=True).encode())
    print(result)


if __name__ == "__main__":
    cook()
