#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Resolve LI_Footsteps surface contracts and optionally cook private WAVs."""
from contextlib import closing
import argparse
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import wave

from ue_hyper_exhibit import objects, verified_packages
from ue_surface_audio import Bundle, PROJECT, payload, pcm, publish, require, values

SURFACES = ("Default", "Grass", "Rock", "Wood", "Sand", "Snow", "Water")
EVENTS = ("Run", "Land", "Jump")


def surfaces():
    names = ["AC_CH_Footsteps_Abstract", "AC_CH_Footsteps",
             "BP_ShallowWater_Trigger", "BP_WetFootsteps_Trigger"]
    mats = ["Cloth", "Grass", "Rock", "Sand", "Snow", "Wood"]
    mount, sha, packages = verified_packages(names + ["MI_Footstep_Demo_"+v for v in mats])
    base, component, shallow, wet = (objects(packages[name]) for name in names)
    require(abs(base[1][1]["Splash Sound volume multiplier"]-.15) < .000001, "splash gain")
    for trigger, flag in ((shallow, "Character_Is_Walking_In_Shallow_Water"),
                          (wet, "footstep water splash sound enabled")):
        require(trigger[3][1]["RelativeScale3D"] == [10]*3, "box scale")
        enabled = {p["default"] for o, d in trigger.values() if o["class"] == "K2Node_VariableSet"
                   for p in o["pins"] if p["name"] == flag}
        require(enabled == {"true", "false"}, "overlap events")
    refs = packages[names[1]]["imports"]
    cues = {}
    for surface in SURFACES:
        for event in EVENTS:
            key = event+" Footstep Sound "+surface
            v = component[1][1][key]
            require(v < 0 and refs[-1-v][1] == "SoundCue", "sound class")
            cues[surface, event] = refs[-1-v][-1]
        walk, = [value for k, value in component[1][1].items() if " ".join(k.lower().split())
                 == "walk footstep sounds "+surface.lower()]
        require(walk == component[1][1]["Run Footstep Sound "+surface], "walking cue")
    mats_by_id = {}
    for index, name in enumerate(mats, 1691):
        instance = packages["MI_Footstep_Demo_"+name]
        pm, = [d["PhysMaterial"] for o, d in objects(instance).values() if o["class"] == "MaterialInstanceConstant"]
        require(instance["imports"][-1-pm][-1] == "PM_"+name, "floor material")
        mats_by_id[index] = name
    # No Cloth SoundCue assigned in the mounted component.
    require(not any("Cloth" in k for k in component[1][1]), "cloth assignment changed")
    world = json.loads((mount/"scene/world.json").read_bytes())
    bounds = json.loads((mount/"scene/mesh-bounds.json").read_bytes())
    level, = [m for m in world["maps"] if m["id"] == 1689 and m["name"] == "LI_Footsteps"]
    pads = {}
    for a in level["actors"]:
        for p in a["parts"]:
            if p["mesh"] != 1690 and a["class"] != "BP_TranslucentWater_Footstep_C":
                continue
            require(a["chain"] == p["chain"] and not p["hidden"] and not a["hidden"], "surface frame")
            surface = "Water" if p["mesh"] == 6412 else mats_by_id[p["materials"][0]]
            lo, hi = bounds[str(p["mesh"])]
            require(all(abs(x+y) < .001 for x, y in zip(lo, hi)), "non-centered floor")
            pads[a["id"]] = [surface, hi]
    require(len(pads) == 21 and all(sum(k[0] == n for k in pads.values()) == 3 for n in (*mats, "Water")),
            "walkway coverage")
    return mount, dict(version=1, property_sha256=sha, pads=pads), cues


def wav(bundle, index):
    data, _, _, tags, tail = bundle.package(index)
    src = values({"properties": tags})
    _, rate, ch, samples = pcm(bundle.unpack(payload(data, tail)))
    frames = len(samples)//(2*ch)
    require(rate == src["SampleRate"] and ch == src["NumChannels"]
            and abs(frames-rate*src["Duration"]) <= 1 and frames < 8*rate, "audio format")
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setparams((ch, 2, rate, 0, "NONE", ""))
        handle.writeframes(samples)
    return out.getvalue()


def verify(db, folder, info, cues, bundle):
    audio = {}
    seen = set()
    for (surface, event), name in cues.items():
        cue, = db.execute("SELECT id FROM files WHERE path LIKE ? AND class='SoundCue'",
                          ("%/"+name+".uasset",)).fetchone()
        waves = list(db.execute("SELECT DISTINCT f.id FROM edges e JOIN files f ON e.dst=f.id "
                                "WHERE e.src=? AND e.kind='import' AND f.class='SoundWave' ORDER BY f.id", (cue,)))
        require(len(waves) == (4 if surface == "Sand" and event == "Run" else 1), "wave count")
        bank = []
        for i, in waves:
            require(i not in seen, "duplicate wave")
            seen.add(i)
            path = folder/(str(i)+".wav")
            if bundle:
                blob = wav(bundle, i)
                if not path.exists():
                    publish(path, blob)
                require(path.read_bytes() == blob, "stale wave")
            require(not path.is_symlink() and path.is_file() and path.stat().st_size < 2 << 20, "invalid clip")
            bank.append([i, hashlib.sha256(path.read_bytes()).hexdigest()])
        audio.setdefault(surface, []).append(bank)
    require(len(seen) == 24, "wave coverage")
    info["banks"] = audio
    result = folder/"index.json"
    blob = (json.dumps(info, sort_keys=True)+"\n").encode()
    if bundle and not result.exists():
        publish(result, blob)
    require(not result.is_symlink() and result.read_bytes() == blob, "stale step contracts")
    print("Verified 21 surface panels, 2 triggers, 21 cues, 24 WAVs", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--codec", type=Path)
    args = cli.parse_args()
    mount, info, cues = surfaces()
    folder = mount/"scene/audio/steps"
    require(not folder.is_symlink() and folder.resolve().is_relative_to(mount.resolve()), "unsafe step folder")
    if args.root:
        folder.mkdir(mode=0o700, exist_ok=True)
    dbpath = mount/"reference/index.sqlite"
    with closing(sqlite3.connect(dbpath.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        bundle = Bundle(PROJECT, args.root, args.codec, db) if args.root else None
        verify(db, folder, info, cues, bundle)
