#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify the supplied mover's roll entry, orientation, timing and clip identity."""
import argparse
import json
from ue_gameplay_rules import (defaults,enum_names,function,linked,literal,load_selected,
                               nodes,one,pin,receipt,require,values)
from ue_hyper_slide import DOC, HERO, MOVER, VAULT

CAMERA="E_Camera_Mode"
SHARED="AC_CH_Extended_Movement_Shared"
MONTAGE="AM_Mover_DodgeRoll"


def load():
    return load_selected(DOC, VAULT, {CAMERA,SHARED,HERO,MOVER,MONTAGE})[1]


def build(packages):
    mover=packages[MOVER]
    count=0

    def check(g, edges):
        nonlocal count
        for dest, port, source in edges:
            require(linked(g,g[dest],port)["id"]==source,"roll wiring")
            count+=1

    def calls(g, expected):
        for i,name in expected.items():
            require(function(g[i])==name,"roll call")

    def variable(node):
        return values(values(node)["VariableReference"])["MemberName"]

    override=values(one(o for o in packages[HERO]["objects"] if o["class"]==MOVER+"_C"))
    require(not override.get("Disable Dodge") and not defaults(mover,MOVER).get("Disable Dodge")
            and not defaults(packages[SHARED],SHARED).get("Disable Dodge"),"roll disabled")
    g=nodes(packages[SHARED],"Is Dodge Enabled")
    check(g,[(605,"ReturnValue",440),(440,"A",376),(440,"B",524),(376,"A",1133),(524,"A",1134)])
    calls(g,{440:"BooleanAND",376:"Not_PreBool"})
    require(g[524]["class"]=="K2Node_EnumInequality" and
            enum_names(packages[CAMERA])[literal(g[524],"B")]=="First Person" and
            variable(g[1133])=="Disable Dodge" and variable(g[1134])=="Active Camera Mode",
            "camera exclusion")

    g=nodes(mover,"Dodging")
    action=values(g[572])["InputAction"]
    require(action<0 and mover["imports"][-action-1][3]=="IA_Dodge","action")
    controls=json.loads((VAULT/"gameplay/input.json").read_bytes())
    key=one(row for ctx in controls["contexts"] if ctx["name"]=="IM_Movement"
            for row in ctx["mappings"] if row["action"]=="IA_Dodge" and row["key"]=="X")
    require(any(b["action_id"]==key["action_id"] and b["owner"]==MOVER and b["phase"]=="Started"
                and b["entry_id"]==572 for b in controls["bindings"]),"binding")
    check(g,[(572,"Started",791),(722,"execute",791),(722,"Condition",544),
             (544,"A",303),(544,"B",308),(544,"C",1109),(544,"D",304),(303,"A",299),
             (308,"A",307),(304,"A",302),(722,"else",600),(600,"then_1",1285),(554,"execute",1285)])
    calls(g,{544:"BooleanOR",303:"Not_PreBool",308:"Not_PreBool",304:"Not_PreBool",
             299:"Is Dodge Enabled",307:"Is Movement Enabled",302:"IsOnGround"})
    require(variable(g[1109])=="Is_Dodging" and literal(g[1285],"Is_Dodging")=="true","busy guard")
    init=values(g[554])["BoundGraph"]
    g=nodes(mover,"Initialize Dodge")
    require(g[311]["outer"]==init,"roll composite")
    check(g,[(1284,"Dodge Direction",555),(310,"execute",1284),(312,"execute",310),(311,"execute",312)])
    calls(g,{310:"Set Orientation Intent Override",312:"Delay",311:"Initialize Multicast Latent Montage"})
    require(literal(g[310],"Enabled")=="true","direction lock")
    delay=float(literal(g[312],"Duration"))
    ref=pin(g[311],"Montage To Play")["default_object"]
    require(ref<0 and mover["imports"][-ref-1][3]==MONTAGE and
            float(literal(g[311],"Play Rate"))==1 and float(literal(g[311],"Starting Position"))==0,
            "montage selection")
    direction=values(g[555])["BoundGraph"]
    g=nodes(mover,"Calculate Dodge Direction")
    check(g,[(1040,"ReturnValue",988),(988,"Index",960),(988,"Option 0",321),(988,"Option 1",320),
             (960,"A",317),(320,"A",319),(317,"A",319),(319,"A",315),(319,"B",313),
             (313,"Yaw",318),(318,"InRot",316),(314,"InVec",1108)])
    calls(g,{960:"Greater_DoubleDouble",317:"VSize",319:"GreaterGreater_VectorRotator",
             316:"GetControlRotation",320:"Normal",321:"GetActorForwardVector"})
    require(g[988]["outer"]==direction and variable(g[1108])=="Move Input","input vector")
    threshold=float(literal(g[960],"B"))
    montage=packages[MONTAGE]
    props=values(one(o for o in montage["objects"] if o["class"]=="AnimMontage"))
    track=values(values(one(props["SlotAnimTracks"]))["AnimTrack"])
    seg=values(one(track["AnimSegments"]))
    clip=one(c for c in json.loads((VAULT/"motion/catalog.json").read_bytes())["clips"] if c["file_id"]==4015)
    ref=seg["AnimReference"]
    require(ref<0 and montage["imports"][-ref-1][3]=="A_Mover_DodgeRoll"
            and clip["path"].endswith("/A_Mover_DodgeRoll.uasset") and clip["skeleton_id"]==5245
            and clip["root_motion"] and clip["index"]=="4015.fpclip","root clip")
    require(seg["AnimStartTime"]==0 and seg["StartPos"]==0 and seg["AnimPlayRate"]==1
            and seg["LoopingCount"]==1 and seg["AnimEndTime"]==props["SequenceLength"]
            and abs(clip["duration"]-props["SequenceLength"])<1e-5,"single full clip")
    require(0<delay<0.4 and 0<threshold<1,"timing or direction")
    out=dict(version=1,delay=delay,threshold=threshold,clip=clip)
    return {"roll.json":json.dumps(out,sort_keys=True,allow_nan=False).encode()},dict(
        packages=len(packages),links=count,clips=1,bindings=1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    receipt(VAULT/"motion",DOC/"roll.json","foreplay.roll/1",*build(load()),parser.parse_args().write)
