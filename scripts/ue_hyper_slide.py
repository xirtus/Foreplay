#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extract private Hyper slide settings and bind a small set of clip indices."""
import argparse
import json

from ue_gameplay_rules import (ROOT, defaults, function, linked, literal, load_selected,
                               nodes, one, receipt, require, values)

DOC = ROOT / "docs/ports/hyper-gamedev-suite"
VAULT = ROOT / "port_mounts/port-archives/hyper-gamedev-suite"
MODE = "BP_MovementMode_Slide"
ENTRY = "BP_MovementTransition_ToSlide"
EXIT = "BP_MovementTransition_FromSlide"
MOVER = "AC_CH_Extended_Mover"
HERO = "CH_GDS-C"
ROLES = dict(enter=4722, fast=4723, loop=4725, rest=4726, stand=4727,
             crouch=4728, run=4729, sprint=4730)
STAMINA = '(TagName="Attribute.Non-Persistent.Character.Stamina")'


def load():
    return load_selected(DOC, VAULT, {HERO, ENTRY, EXIT, MOVER, MODE})[1]


def build(packages):
    # The mover must actually register the modes and their transitions.
    objects = {o["id"]: o for o in packages[HERO]["objects"]}
    mover = one(o for o in objects.values() if o["class"] == "CharacterMoverComponent")
    modes = {k.lower(): objects[v] for k, v in values(mover)["MovementModes"]}
    require(modes["sliding"]["class"] == MODE + "_C", "unbound movement mode")
    for key, expected in (("walking", ENTRY), ("sliding", EXIT)):
        require(expected+"_C" in [objects[v]["class"] for v in values(modes[key])["Transitions"]],
                "transition missing")
    for name in (HERO, MOVER):
        one(o for o in packages[name]["objects"] if o["name"]=="Default__"+name+"_C")
    cfg = defaults(packages[MODE], MODE)
    extended = defaults(packages[MOVER], MOVER)
    comp = values(one(o for o in objects.values() if o["class"]==MOVER+"_C"))
    cost = comp.get("Slide Stamina Cost", extended["Slide Stamina Cost"])
    count = 0

    def check(g, links):
        nonlocal count
        for target, name, source in links:
            require(linked(g, g[target], name)["id"] == source, "movement wire")
            count += 1

    def calls(g, expected):
        for key, name in expected.items():
            require(function(g[key]) == name, "movement function")

    def variables(g, expected):
        for key, name in expected.items():
            require(values(values(g[key])["VariableReference"])["MemberName"] == name,
                    "movement variable")

    speeds = []
    for name, mode, speed, condition, branch, result, target in (
        (ENTRY, "Sliding", 40, 19, 27, 24, 39), (EXIT, "Walking", 21, 15, 19, 18, 20)
    ):
        g = nodes(packages[name], "Evaluate")
        check(g, [(branch, "Condition", condition), (result,"execute",branch),
                  (result, "ReturnValue", target)])
        require(literal(g[target],"NextMode") == mode, "movement destination")
        if name == ENTRY:
            calls(g, {19:"BooleanAND", 40:"Greater_DoubleDouble", 13:"VSizeXY",
                      14:"HasGameplayTag", 15:"Has Enough Stamina"})
            check(g, [(19,"A",40),(19,"B",14),(19,"C",15),(40,"A",13),(13,"A",12)])
            require(literal(g[14],"TagToFind")=='(TagName="Mover.Stance.IsCrouching")',
                    "stance tag")
        else:
            calls(g,{15:"BooleanOR",13:"Not_PreBool",14:"IsCrouching",
                     21:"LessEqual_DoubleDouble",12:"VSizeXY"})
            check(g, [(15,"A",13),(15,"B",21),(13,"A",14),(21,"A",12),(12,"A",11)])
        speeds.append(float(literal(g[speed],"B")) * .01)

    g = nodes(packages[ENTRY],"Has Enough Stamina")
    calls(g,{42:"GreaterEqual_DoubleDouble",18:"Get Non-Persistent Attribute"})
    check(g,[(30,"Condition",42),(42,"A",18),(42,"B",35),(35,"InputPin",34),
             (34,"InputPin",43),(25,"execute",30)])
    variables(g,{43:"Slide Stamina Cost"})
    require(literal(g[18],"Attribute")==STAMINA and literal(g[25],"ReturnValue")=="false",
            "stamina admission")
    g = nodes(packages[MOVER],"OnMovementModeChanged")
    calls(g,{453:"Server_Change Non-Persistent Attribute",974:"Multiply_DoubleDouble"})
    check(g,[(453,"Amount",974),(974,"A",1214),(453,"execute",767),(767,"execute",916)])
    variables(g,{1214:"Slide Stamina Cost"})
    require(literal(g[453],"Non Persistent Attribute")==STAMINA and
            float(literal(g[974],"B"))==-1, "slide debit")
    g = nodes(packages[MODE],"EventGraph")
    check(g, [(82,"execute",33),(14,"execute",82),(14,"Duration",53),(83,"execute",14)])
    calls(g,{14:"Delay"})
    variables(g,{53:"InitialBoostTime",82:"InitialBoost",83:"InitialBoost"})
    require(values(values(g[33])["EventReference"])["MemberName"]=="K2_OnActivated"
            and [literal(g[x],"InitialBoost") for x in (82,83)]==["true","false"],"boost interval")

    g = nodes(packages[MODE], "GenerateWalkMove")
    calls(g, {31:"MapRangeClamped",25:"MapRangeClamped",49:"Greater_DoubleDouble",
              22:"DegAcos",26:"Dot_VectorVector",43:"Subtract_DoubleDouble",
              19:"BreakHitResult",28:"Normal"})
    require(float(literal(g[43],"B"))==90, "slope angle")
    check(g,[(89,"MaxSpeedOverride",52),(52,"Option 1",55),(52,"Index",59),
             (52,"Option 0",51),(51,"Option 0",31),(51,"Option 1",60),(51,"Index",49),
             (49,"A",75),(49,"B",48),(85,"Acceleration",50),(50,"Index",54),
             (50,"Option 0",81),(50,"Option 1",80),(87,"Deceleration",25),
             (88,"SlopeAngle",43),(43,"A",22),(22,"A",26),(26,"A",19),(26,"B",28),
             (28,"A",64)])
    for n, item in [(46,63),(47,65),(48,57)]:
        check(g,[(n,"A",item)])
        require(function(g[n])=="Multiply_DoubleDouble" and float(literal(g[n],"B"))==-1,
                "slope polarity")
    for n, sources in [(31,(62,47,46,66,61)),(25,(76,68,69,67,70))]:
        check(g, [(n,pin,ref) for pin,ref in zip(
            ("Value","InRangeA","InRangeB","OutRangeA","OutRangeB"),sources)])
    variables(g,{54:"InitialBoost",55:"InitialBoostSpeed",57:"ShallowSlopeAngle",
                 59:"InitialBoost",60:"FlatGroundSpeed",61:"SteepSlopeSpeed",62:"SlopeAngle",
                 63:"SteepSlopeAngle",64:"DesiredVelocity",65:"ShallowSlopeAngle",
                 66:"ShallowSlopeSpeed",67:"FlatGroundDeceleration",68:"ShallowSlopeAngle",
                 69:"SteepSlopeAngle",70:"SteepSlopeDeceleration",75:"SlopeAngle",76:"SlopeAngle",
                 80:"InitialBoostAcceleration",81:"AfterBoostAcceleration"})
    require(0 < speeds[1] < speeds[0] and 0 < cost <= 100 and
            0 < cfg["ShallowSlopeAngle"] < cfg["SteepSlopeAngle"] < 90,"movement thresholds")
    index = {c["file_id"]:c for c in json.loads((VAULT/"motion/catalog.json").read_bytes())["clips"]}
    clips = {key:index[ref] for key,ref in ROLES.items()}
    require(all(c["skeleton_id"]==5245 and c["root_motion"] and c["additive"]=="AAT_None"
                and c["index"]==str(c["file_id"])+".fpclip"
                and "/Slide/M_Relaxed_Slide_KneesOut_" in c["path"] for c in clips.values()),
            "unexpected animation rig")
    def si(*keys):
        return [cfg[k]*.01 for k in keys]
    out = dict(version=1,clips=clips,gate=speeds,cost=cost,
               boost=cfg["InitialBoostTime"],turn=cfg["TurningStrength"],
               angle=[cfg["ShallowSlopeAngle"],cfg["SteepSlopeAngle"]],
               speed=si("InitialBoostSpeed","FlatGroundSpeed","ShallowSlopeSpeed","SteepSlopeSpeed"),
               accel=si("InitialBoostAcceleration","AfterBoostAcceleration"),
               brake=si("FlatGroundDeceleration","SteepSlopeDeceleration"))
    return {"sliding.json":json.dumps(out,sort_keys=True,allow_nan=False).encode()}, dict(
        packages=len(packages),links=count,clips=len(clips),transitions=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    receipt(VAULT/"motion",DOC/"sliding.json","foreplay.sliding/1",
            *build(load()),parser.parse_args().write)
