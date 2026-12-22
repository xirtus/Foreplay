#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Private map bindings for LI_Outliner. Mirrors BP_Outliner_HandleOverlap,
BP_Example_Trigger, BP_Symbol, PP_MI_Outliner and FRichCurveKey::Serialize."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from ue_hyper_interactions_world import Timeline, ue, data
from ue_hyper_interactions import read, digest
from ue_motion_mount import write, require
from ue_actor_mount import Bundle, values, payload


class Curve(Timeline):
    def value(self, c, kind, args, depth):
        if kind == "StructProperty" and args and args[0][0] == "RichCurveKey":
            mode, _, weight, t, value, arrive, _, leave, _ = c.unpack("3B6f")
            require(mode in (0, 2) and weight == 0, "unsupported key")
            return mode, t, value, arrive, leave
        return super().value(c, kind, args, depth)


def decode(root, db, i):
    rel, sha = db.execute("select path,sha256 from files where id=?", (i,)).fetchone()
    path = root / rel
    require(path.resolve() == path.absolute() and digest(read(path)) == sha.hex(), "source")
    _, pkg = ue.read_package(path, path.stat().st_size)
    with path.open("rb") as f:
        h = f.read(pkg["summary"]["header_bytes"])
        dec = Curve(pkg)
        dec.header(h)
        return {n: ue.decode_export(f,h,dec,n) for n in range(1,pkg["summary"]["export_count"]+1)}


def mount(root, db):
    scene = decode(root,db,5634)
    symbols = decode(root,db,769)
    trigger = decode(root,db,5627)
    pp = decode(root,db,5637)
    material, = (data(o) for o in pp.values() if o["class"] == "MaterialInstanceConstant")
    params = {row["ParameterInfo"]["Name"]: row["ParameterValue"]
              for kind in ["ScalarParameterValues", "VectorParameterValues"] for row in material[kind]}
    names = ["Primary", "Secondary", "Third"]
    colors = [params[n+" Outline Color"][:3] for n in names]
    require([params[n+" Outline Custom Stencil order"] for n in names] == [1,3,5], "order")
    defs, = (data(o) for o in symbols.values() if o["name"].startswith("Default__"))
    tracks = {}
    for o in symbols.values():
        if o["class"] == "TimelineTemplate":
            t = data(o)
            track, = t["FloatTracks"]
            keys = data(symbols[track["CurveFloat"]])["FloatCurve"]["Keys"]
            require(t["bLoop"] and t.get("TimelineLength",5.) == keys[-1][1], "timeline")
            tracks[t["VariableName"]] = keys
    # PaperSprite 5628 owns the same source icon on both actors and the
    # second component attached to the first. Local XZ, one pixel per cm.
    sprite = decode(root,db,5628)
    source, = (data(o) for o in sprite.values() if o["class"]=="PaperSprite")
    require(source["PixelsPerUnrealUnit"] == 1 and tuple(source["SourceDimension"]) == (256,256)
            and source["SourceTexture"][0].endswith("/T_Hyper_Logo_Icon_Color_Cropped_256"), "sprite")
    default, = (data(o) for o in decode(root,db,5624).values() if o["class"]=="PaperSpriteComponent")
    sprites = []
    for k in (43,44):
        parent = data(scene[k])
        for j in [parent["RootComponent"]] + parent.get("InstanceComponents", []):
            d = default | data(scene[j])
            require(d["bRenderCustomDepth"] and (j==parent["RootComponent"] or
                    d.get("AttachParent")==parent["RootComponent"] and
                    not any(key in d for key in ("RelativeRotation","RelativeScale3D"))), "sprite attachment")
            loc = [0,0,0] if j==parent["RootComponent"] else d["RelativeLocation"]
            sprites.append(dict(actor=k,offset=loc,color=colors[[1,3,5].index(d["CustomDepthStencilValue"])]))
    animated, controls = [], []
    functions = {data(o)["FunctionReference"]["MemberName"] for o in trigger.values()
                 if o["class"] == "K2Node_CallFunction"}
    require({"IsPlayerControlled","GetAttachParentActor","Trigger Button Down","Trigger Button Up"} <= functions, "handle")
    for i, o in scene.items():
        if o["class"] == "BP_Symbol_C":
            d = defs | data(o)
            if not d.get("Symbol_Mesh"):
                continue
            animated.append(dict(actor=i, height=d["Up and Down Range"] if d["Use up and down movement"] else 0,
                                 rise=d["UpAndDown_PlayRate"], turn=d["Rotate Play Rate"] if d["Use Rotation"] else 0))
        if o["class"] == "BP_Button_InputInteract_Stand_C":
            stand = data(o)
            child, = stand["InstanceComponents"]
            handle = data(scene[child])["ChildActor"]
            require(scene[handle]["class"] == "BP_Outliner_HandleOverlap_C"
                    and data(scene[handle])["ParentComponent"] == child and
                    data(scene[child])["AttachParent"] == stand["Button"], "attachment")
            target, = stand["Targets to activate"]
            if scene[target]["class"] == "BP_Example_Trigger_C":
                which = int(data(scene[target]).get("Outline Type", "NewEnumerator0")[-1])
                color = colors[which]
            else:
                require(scene[target]["class"] == "BP_Example_Scene_Depth_C", "depth")
                color = None
            controls.append(dict(handle=handle,target=target,color=color))
    require(len(controls)==4 and len(animated)==10, "coverage")
    return dict(controls=controls,sprites=sprites,animated=animated,width=params["Outline Width"],
                rise=tracks["Move Symbol Up and Down"],turn=tracks["Rotate Symbol"])


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    args.add_argument("root", type=Path)
    args.add_argument("--codec", required=True)
    cfg=args.parse_args()
    out=ue.destinations("hyper-gamedev-suite")[0].parent
    with closing(sqlite3.connect((out/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        d=mount(cfg.root,db)
        bundle=Bundle("hyper-gamedev-suite",cfg.root,cfg.codec,db)
        raw,_,_,tags,tail=bundle.package(5631)
        src=values(values({"properties":tags})["Source"])
        require(src["SizeX"]==src["SizeY"]==256 and src["NumSlices"]==1, "sprite size")
        tex=bundle.unpack(payload(raw,tail),("tex","256","256",src.get("Format","TSF_BGRA8"),src.get("CompressionFormat","TSCF_None")))
        require(len(tex)==262160 and tex[:8]==b"FPUETEX1" and min(tex[19::4])==0 and max(tex[19::4])==255, "sprite alpha")
        write(out/"motion/outliner.fpt",tex)
    write(out/"motion/outliner.json",json.dumps(d,allow_nan=False,separators=(",",":")).encode())
    print(len(d["controls"]), "controls,", len(d["animated"]), "symbol rows,", len(d["rise"])+len(d["turn"]), "keys")
