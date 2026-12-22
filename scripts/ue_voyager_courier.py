#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Movement-only profile. Optional original source verifies the six-key gait curve."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import struct

from ue_gameplay_rules import defaults, function, linked, literal, load_selected, nodes, one, receipt, require, values
from ue_voyager_ladder import CONTROL, DOC, VAULT, read_var

ACTOR = "CBP_SandboxCharacter"
CURVE = "Curve_StrafeSpeedMap"


def load():
    return load_selected(DOC, VAULT, {ACTOR, CURVE, CONTROL})[1]


def read_curve(package, source):
    path = package["path"]
    require(Path(path).name == CURVE+".uasset", "unexpected curve name")
    local = (source/path).resolve()
    require(local.is_relative_to(source.resolve()), "outside source")
    db = sqlite3.connect((VAULT/"reference/index.sqlite").resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        length, digest = one(db.execute("select size,sha256 from files where path=?", (path,)))
    finally:
        db.close()
    require(length == local.stat().st_size <= 65536, "curve package length")
    raw = local.read_bytes()
    require(hashlib.sha256(raw).digest() == digest, "curve package hash")
    obj = one(o for o in package["objects"] if o["class"] == "CurveFloat")
    keys = one(p for p in values(obj)["FloatCurve"]["properties"] if p["name"]=="Keys")
    offset = obj["property_offset"] + keys["offset"]
    n, = struct.unpack_from("<I", raw, offset)
    require(n == 6 and keys["size"] == n*27+4, "rich curve layout")
    out = []
    for i in range(n):
        mode, tangent, weight, x, y, *slopes = struct.unpack_from("<BBB6f", raw, offset+4+i*27)
        require(not any((mode,tangent,weight,*slopes)), "nonlinear gait")
        out.append([x,y])
    return out


def build(packages, curve):
    actor = packages[ACTOR]
    cfg = defaults(actor,ACTOR)
    component = values(one(o for o in actor["objects"] if o["class"]=="CharacterMovementComponent"))
    ref = cfg["StrafeSpeedMapCurve"]
    require(ref < 0 and actor["imports"][-ref-1][3] == CURVE, "mismatched curve")
    for name in ["CalculateMaxSpeed", "CalculateMaxCrouchSpeed"]:
        graph = nodes(actor,name)
        lookup = one(o for o in graph.values() if function(o) == "GetFloatValue")
        require(read_var(linked(graph,lookup,"self")) == "StrafeSpeedMapCurve" and
                function(linked(graph,lookup,"InTime")) == "Abs", "curve feed")
        ranges = [o for o in graph.values() if function(o) == "MapRangeClamped"]
        require(sorted((float(literal(o,"InRangeA")),float(literal(o,"InRangeB"))) for o in ranges)
                == [(0.,1.),(1.,2.)], "gait intervals")
        for step in ranges:
            require(read_var(linked(graph,step,"Value"))=="StrafeSpeedMap", "range input")
            for key in ["OutRangeA","OutRangeB"]:
                operand = linked(graph,step,key)
                require(operand["class"]=="K2Node_Select" if name=="CalculateMaxSpeed"
                        else read_var(operand)=="CrouchSpeeds", "gait selector")
    graph = nodes(actor,"CanSprint")
    gate = one(o for o in graph.values() if function(o)=="Less_DoubleDouble")
    require(function(linked(graph,gate,"A"))=="Abs", "direction test")
    cfg_keys = {"W": ("IA_MoveForward",1), "S": ("IA_MoveForward",-1),
                "D": ("IA_MoveRight",1), "A": ("IA_MoveRight",-1),
                "SpaceBar": ("IA_JumpAndCover",1), "LeftControl": ("IA_Crouch",1),
                "LeftShift": ("IA_Sprint",1), "E": ("IA_Interact",1)}
    context = packages[CONTROL]
    mapping = values(one(o for o in context["objects"] if o["class"]=="InputMappingContext"))
    valid = set()
    for raw in mapping["Mappings"]:
        row = values(raw)
        key = values(row["Key"])["KeyName"]
        if key not in cfg_keys:
            continue
        action = context["imports"][-row["Action"]-1][3]
        if action != cfg_keys[key][0]:
            continue
        mods = [one(o for o in context["objects"] if o["id"]==x)["class"] for x in row["Modifiers"]]
        require(mods == (["InputModifierNegate"] if cfg_keys[key][1]<0 else [])
                and not row["Triggers"] and key not in valid, "axis polarity")
        valid.add(key)
    require(valid==cfg_keys.keys(), "keyboard coverage")
    require(len(curve)==6 and curve[0]==[0,0] and curve[-1]==[180,2] and
            all(a[0]<b[0] and a[1]<=b[1] for a,b in zip(curve,curve[1:])), "curve order")
    profile = dict(version=1,curve=curve,cone=float(literal(gate,"B")),
                   speeds=[[s*0.01 for s in cfg[k+"Speeds"]] for k in ("Walk","Run","Sprint","Crouch")],
                   accel=component["MaxAcceleration"]*0.01,brake=component["BrakingDecelerationWalking"]*0.01,
                   jump=component["JumpZVelocity"]*0.01,air=component["AirControl"],
                   crouch=component["CrouchedHalfHeight"]*0.02)
    require(0 < profile["cone"] <= 90, "sprint cone")
    payload = json.dumps(profile,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return {"courier.json":payload}, dict(packages=3,bindings=len(valid),keys=len(curve),gaits=4)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="mounted project root for independent curve decode")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    if args.write and not args.source:
        parser.error("provide --source to regenerate from the mounted curve")
    packages=load()
    directory=VAULT/"gameplay"
    if args.source:
        curve=read_curve(packages[CURVE],args.source)
    else:
        curve=json.loads((directory/"courier.json").read_bytes())["curve"]
    receipt(directory,DOC/"courier.json","foreplay.courier/1",*build(packages,curve),args.write)
