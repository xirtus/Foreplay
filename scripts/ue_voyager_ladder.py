#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Inspect only the measured ladder, climbing controls and timing metadata."""
import argparse
import json
import math
import struct

from ue_gameplay_rules import (ROOT, defaults, function, linked, literal, load_selected,
                               nodes, one, pin, receipt, require, values)

DOC = ROOT / "docs/ports/voyager-fps"
VAULT = ROOT / "port_mounts/port-archives/voyager-fps"
ACTION = "BP_ActionLadderClimb"
LADDER = "BP_Ladder"
CONTROL = "IMC_Default"
CLIPS = {"ClimbLoopMontage":"AM_Ladder_ClimbLoop", "EnterTopMontage":"AM_Ladder_EnterFromTop",
         "ExitTopMontage":"AM_Ladder_ExitAtTop"}
SOURCES = {ACTION,LADDER,CONTROL,*CLIPS.values()}


def load():
    return load_selected(DOC, VAULT, SOURCES)[1]


def read_var(node):
    return values(values(node).get("VariableReference", {})).get("MemberName")


def connection(package, graph_name, field, operation, rate=None):
    graph = nodes(package,graph_name)
    for node in graph.values():
        if read_var(node) != field or node["class"] != "K2Node_VariableGet":
            continue
        output = pin(node,field)
        for index, guid in output["links"]:
            target = graph[index]
            source = one(p for p in target["pins"] if p["id"]==guid)
            if (function(target) == operation and linked(graph,target,source["name"]) is node
                    and (not rate or read_var(linked(graph, target, "PlayRate")) == rate)):
                return target
    raise ValueError("missing ladder edge: "+field)


def controls(package):
    context = one(o for o in package["objects"] if o["class"]=="InputMappingContext")
    bindings = {}
    lookup = {"IA_MoveForward":"axis","IA_Interact":"enter"}
    for mapping in values(context)["Mappings"]:
        row = values(mapping)
        name = package["imports"][-row["Action"]-1][3]
        if name not in lookup:
            continue
        require(row["Action"]<0 and not row["Triggers"],"mapping")
        modifiers = [one(o for o in package["objects"] if o["id"]==idx)["class"]
                     for idx in row["Modifiers"]]
        require(modifiers in ([],["InputModifierNegate"]), "unexpected axis modifier")
        key = values(row["Key"])["KeyName"]
        bindings[key] = [lookup[name],-1 if modifiers else 1]
    require(bindings.get("W")==["axis",1] and bindings.get("S")==["axis",-1] and
            bindings.get("E")==["enter",1], "keyboard polarity")
    return bindings


def convert(g):
    package = g[ACTION]
    action = defaults(package,ACTION)
    ladder = defaults(g[LADDER],LADDER)
    checks = [
        ("UpdateLadderIdle","SlideHoldTime","GreaterEqual_DoubleDouble"),
        ("UpdateLadderIdle","SlideMinHeight","Greater_DoubleDouble"),
        ("UpdateLadderIdle","ClimbStepHeight","Add_DoubleDouble"),
        ("UpdateLadderIdle","ClimbStepHeight","Subtract_DoubleDouble"),
        ("UpdateLadderSlide","SlideAccel","FInterpTo_Constant"),
        ("UpdateLadderSlide","SlideMaxSpeed","FInterpTo_Constant"),
        ("ClampLadderCamera","CameraPitchMin","FClamp"),
        ("ClampLadderCamera","CameraPitchMax","FClamp"),
        ("ClampLadderCamera","CameraYawLimit","Multiply_DoubleDouble"),
        ("GetRailGrip","RailHalfWidth","Multiply_DoubleDouble"),
        ("GetRailHandZ","RailHandBase","Add_DoubleDouble"),
        ("GetRailHandZ","RailHandMotion","Multiply_DoubleDouble"),
        ("GetExitStartZ","ExitTopRise","Subtract_DoubleDouble"),
    ]
    for edge in checks:
        connection(package,*edge)
    require(math.isclose(action["ClimbStepHeight"],2*ladder["RungSpacing"],abs_tol=.0001),
            "rung spacing differs from half-cycle")
    durations = []
    for slot,name in CLIPS.items():
        idx = action[slot]
        require(idx<0 and package["imports"][-idx-1][3]==name, "montage link")
        graph = "UpdateLadderEntry" if slot=="EnterTopMontage" else "UpdateLadderIdle"
        target = connection(package,graph,slot,"PlayLadderMontage",
                            "ClimbPlayRate" if slot == "ClimbLoopMontage" else None)
        bp = nodes(package,graph)
        if slot == "EnterTopMontage":
            rate = float(literal(target,"PlayRate"))
        else:
            source = read_var(linked(bp,target,"PlayRate"))
            require(source == ("ClimbPlayRate" if slot=="ClimbLoopMontage" else "ExitPlayRate"),
                    "montage rate link")
            rate = action[source]
        obj = one(o for o in g[name]["objects"] if o["class"]=="AnimMontage")
        durations.append(round(60*values(obj)["SequenceLength"]/rate))
    params = [ladder["RungSpacing"]*.01, ladder["HangOffset"]*.01]
    params.extend(action[k]*.01 for k in (
        "ExitTopRise","EnterTopForwardOffset","AlignSpeed","SlideMinHeight",
        "SlideMaxSpeed","SlideAccel","SlideBackOffset","RailHalfWidth","RailGripForward",
        "RailGripOutset","RailHandMaxAboveRoot","RailFootHeightLeft","RailFootHeightRight",
        "RailFootBack","RailFootOutset","RailHandBase"))
    params.extend(action[k] for k in ("CameraYawLimit","CameraPitchMin","CameraPitchMax"))
    durations.extend(round(60*action[k]) for k in (
        "TopApproachTime","StepOffTime","EntryBlendTime","SlideHoldTime","SlideDuration"))
    bindings = controls(g[CONTROL])
    files = {"ladder.bin": struct.pack("<8s21f8H", b"FPLDR001", *params, *durations),
             "ladder-controls.json":json.dumps(bindings,sort_keys=True).encode()}
    counts = dict(packages=len(g),verified_edges=len(checks)+len(CLIPS),clips=len(CLIPS),
                  bindings=len(bindings),parameters=len(params),durations=len(durations))
    return files, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    receipt(VAULT/"gameplay", DOC/"ladder.json", "foreplay.ladder/1", *convert(load()), args.write)
