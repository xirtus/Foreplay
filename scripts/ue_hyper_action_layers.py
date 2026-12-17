#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Resolve local Hyper montage segments against the verified motion catalog."""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
import sqlite3

from ue_city_properties import destinations, require
from ue_hyper_items import data
from ue_motion_mount import write

ROLES = {1988: "pickup", 1989: "mirror", 2015: "work", 2016: "use", 2018: "hungry",
         2017: "sick", 2014: "drunk", 2013: "fire"}


def segment(row, catalog):
    montage, = [data(o) for o in row["objects"] if o["class"] == "AnimMontage"]
    track, = montage["SlotAnimTracks"]
    part, = track["AnimTrack"]["AnimSegments"]
    imports = row["imports"]

    def ref(i):
        require(-len(imports) <= i < 0, "montage import index")
        return imports[-1-i]
    _, kind, outer, name = ref(part["AnimReference"])
    package = ref(outer)[3]
    require(kind == "AnimSequence" and package.startswith("/Game/") and package.endswith("/"+name),
            "unresolved action sequence")
    clip = catalog["Content/" + package[6:] + ".uasset"]
    require(clip["skeleton_id"] == 2859 and clip["additive"] == "AAT_None", "action skeleton")
    require(part["AnimStartTime"] == part["StartPos"] == 0 and part["LoopingCount"] == 1
            and abs(part["AnimEndTime"] - clip["duration"]) < .001, "action timeline")
    require(all(montage[k]["BlendOption"].endswith("::Linear") for k in ("BlendIn", "BlendOut")),
            "unsupported blend curve")
    return dict(**clip, rate=part["AnimPlayRate"] * montage.get("RateScale", 1),
                slot=track["SlotName"], loop=montage.get("bLoop", False))


def gait_pairs(index):
    """Resolve complete direction pairs only. MF shares MM crouch and forward walk."""
    profiles = {}
    by_name = {}
    for clip in index.values():
        by_name.setdefault(clip["path"].rsplit("/", 1)[-1], []).append(clip)
    for body in ("MM", "MF"):
        pairs = []
        for gait in ("Walk", "Jog", "Crouch_Walk"):
            for direction in ("Fwd", "Bwd", "Left", "Right"):
                variant = "MM" if gait == "Crouch_Walk" or (gait, direction) == ("Walk", "Fwd") else body
                for phase in ("Start", "Stop"):
                    key = f"{variant}_Unarmed_{gait}_{direction}_{phase}.uasset"
                    clip, = by_name[key]
                    require(clip["root_motion"] and clip["skeleton_id"] == 2859
                            and clip["additive"] == "AAT_None", "gait skeleton or root motion")
                    pairs.append(clip)
        require(len(set(r["file_id"] for r in pairs)) == 24, "gait roles")
        profiles[body] = pairs
    return profiles


def cook(verify=False):
    folder, receipt = destinations("hyper-gamedev-suite")
    root = folder.parent
    out = root / "motion"
    index = {r["path"]: r for r in json.loads((out / "catalog.json").read_bytes())["clips"]}
    db = (root / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as con:
        targets = {path: i for i, path in con.execute("SELECT id,path FROM files WHERE class='AnimMontage'")
                   if i in ROLES}
        pickup, = con.execute("SELECT path FROM files WHERE id=1850").fetchone()
        require(pickup.endswith("/BP_Pickup_Base.uasset"), "pickup base class")
        for actor, role in [(1733, 2016), (1931, 2015), (1932, 2015)] + [
            (actor, role) for actor in (1741, 1755, 1759, 1762) for role in (1988, 1989)
        ]:
            require(con.execute("SELECT 1 FROM edges WHERE src=? AND dst=? AND kind='import'",
                                (actor, role)).fetchone(), "missing interaction montage reference")
    # Validate the actual status row, including Hyper's PlayAnimaton spelling.
    raw = gzip.decompress((folder / "tables.json.gz").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == json.loads((root / "items.json").read_bytes())["tables_sha256"],
            "state table checksum")
    table, = [t for t in json.loads(raw) if t["schema"] == "F_State_Effects" and t["rows"]]
    effects = {}
    for key, tag in [("OnFire", "On Fire"), ("Drunk", "Drunk"), ("Poisoned", "Poisoned"),
                     ("Sick", "Sick"), ("Hungry", "Hungry")]:
        row = data(table["rows"][key])
        path = row["PlayAnimaton"][0]
        require(path.startswith("/Game/") and row["PlayAnimation"] and row["EffectState"]["tag"] == "State Effect." + tag,
                "unknown effect")
        effects[tag] = ROLES[targets["Content/" + path[6:] + ".uasset"]]
    require(effects == {"On Fire":"fire", "Drunk":"drunk", "Poisoned":"sick",
                        "Sick":"sick", "Hungry":"hungry"}, "effect mapping")
    prefixes = [p.encode() for p in targets] + [pickup.encode()]
    checked_pickup = False
    digest = hashlib.sha256()
    clips = {}
    with gzip.open(folder / "properties.jsonl.gz") as stream:
        for line in stream:
            digest.update(line)
            if any(p in line[:512] for p in prefixes):
                row = json.loads(line)
                if row["path"] == pickup:
                    defaults, = [data(o) for o in row["objects"] if o["name"] == "Default__BP_Pickup_Base_C"]
                    imports = row["imports"]
                    for prop, expected in [("Interact Montage Left", 1989), ("Interact_Montage Right", 1988)]:
                        ref = defaults[prop]
                        require(-len(imports) <= ref < 0, "pickup montage import")
                        _, kind, outer, _ = imports[-1-ref]
                        require(kind == "AnimMontage" and -len(imports) <= outer < 0, "pickup montage type")
                        package = imports[-1-outer][3]
                        require(package.startswith("/Game/") and
                                targets["Content/" + package[6:] + ".uasset"] == expected, "pickup side")
                    checked_pickup = True
                if row["path"] in targets:
                    ident = targets[row["path"]]
                    clips[ROLES[ident]] = dict(montage=ident, **segment(row, index))
    require(digest.hexdigest() == json.loads(receipt.read_bytes())["uncompressed_sha256"], "properties")
    require(set(clips) == set(ROLES.values()), "incomplete montage coverage")
    require(checked_pickup, "pickup montage assignments")
    blob = json.dumps(dict(clips=clips, effects=effects, gaits=gait_pairs(index)), sort_keys=True).encode()
    mounted = out / "action-layers.json"
    if verify:
        require(mounted.read_bytes() == blob, "stale action layer mount")
    else:
        write(mounted, blob)
    print({k: (v["file_id"], v["rate"], v["slot"], v["loop"]) for k, v in clips.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check existing bindings without writing")
    cook(parser.parse_args().verify)
