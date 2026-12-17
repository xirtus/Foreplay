#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify the enhanced jump/catch branch and retain its in-air trace shape."""
import argparse
import gzip
import hashlib
import json

from ue_gameplay_rules import enum_names, function, linked, nodes, one, receipt, require, values
from ue_hyper_slide import DOC, VAULT, MOVER, HERO

BASE = "Content/Hyper/Locomotion/GASP/"
FILES = {MOVER: BASE+"Hyper/Systems/Movement/AC_CH_Extended_Mover.uasset",
         "enum": BASE+"Blueprints/Data/E_MovementMode.uasset",
         "logic": BASE+"Hyper/Systems/TraversalSystem/AC_TraversalLogic.uasset",
         "yard": "Content/Hyper/Locomotion/Maps/LI_Locomotion.umap"}


def load():
    paths = {path.encode():key for key,path in FILES.items()}
    data = {}
    digest = hashlib.sha256()
    with gzip.open(VAULT/"properties/properties.jsonl.gz") as rows:
        for line in rows:
            digest.update(line)
            if any(p in line[:480] for p in paths) or ("/"+HERO+".uasset").encode() in line[:480]:
                row = json.loads(line)
                key = HERO if row["path"].endswith("/"+HERO+".uasset") else paths[row["path"].encode()]
                require(key not in data, "duplicate climbing class")
                data[key] = row
    require(digest.hexdigest()==json.loads((DOC/"property-index.json").read_bytes())["uncompressed_sha256"],
            "movement archive")
    return data


def build(packages):
    classes = [o["class"] for o in packages[HERO]["objects"]]
    require(all(c in classes for c in ("AC_CH_Extended_Mover_C","AC_TraversalLogic_C","AC_TraversalTracer_C")),
            "player components")
    sign = one(o for o in packages["yard"]["objects"] if o["id"]==944)
    label = values(sign)["Text"][-1].lower()
    require("hold jump" in label and "while falling" in label, "yard hint")
    data = packages[MOVER]
    g = nodes(data, "Jump / Traverse")
    action = values(g[578])["InputAction"]
    require(action<0 and data["imports"][-action-1][3]=="IA_Jump", "jump action")
    links = 0

    def check(graph, wires):
        nonlocal links
        for dest, name, source in wires:
            require(linked(graph,graph[dest],name)["id"]==source, "catch wiring")
            links += 1

    check(g, [(578,"Started",731),(578,"Triggered",734),(731,"Condition",546),
              (734,"Condition",546),(546,"A",349),(546,"B",345),(349,"A",1120),
              (731,"then",350),(734,"then",351),(350,"Inputs",347),(351,"Inputs",347)])
    require([function(g[i]) for i in (546,349,345,350,351,347)] ==
            ["BooleanAND","Not_PreBool","Can Jump","TryTraversalAction","TryTraversalAction",
             "GetTraversalCheckInputs"],"ability calls")
    enum = enum_names(packages["enum"])
    g = nodes(data,"GetTraversalCheckInputs")
    state = one(k for k,v in enum.items() if v=="InAir")
    check(g,[(1028,"Selection",436),(1028,state,852),(707,"execute",852),
             (998,"Index",973),(998,"Option 0",440),(998,"Option 1",435),(435,"A",248),
             (973,"A",248)])
    require([function(g[i]) for i in (436,440,435,973)]==
            ["Get_CurrentMovementMode","GetActorForwardVector","Normal","NotEqual_VectorVector"],
            "direction calls")
    fields = {p["name"].split("_")[1]:p for p in g[707]["pins"] if p["name"].startswith("ReturnValue_")}
    check(g,[(707,fields["TraceForwardDirection"]["name"],998)])

    def value(name):
        pin = fields["Trace"+name]
        require(not pin["links"], "dynamic trace")
        return pin["default"]

    x,y,z = map(float,value("EndOffset").split(","))
    require(x==y==0 and all(float(v)==0 for v in value("OriginOffset").split(",")), "trace offsets")
    params = dict(version=1, reach=float(value("ForwardDistance"))*.01,
                  radius=float(value("Radius"))*.01, half=float(value("HalfHeight"))*.01,
                  lift=z*.01)
    require(0<params["radius"]<params["half"]<=1.25 and 0<params["reach"]<=1.25 and
            0<params["lift"]<=1, "trace dimensions")
    logic = nodes(packages["logic"],"TryTraversalAction")
    check(logic,[(153,"InitialHitResult",291),(291,"InputPin",290),(290,"InputPin",289),
                 (289,"InputPin",160),(160,"Radius",294),(160,"HalfHeight",296)])
    require(function(logic[160])=="CapsuleTraceSingle" and
            function(logic[153])=="TryAndCalculateLedges", "initial ledge hit")
    payload = json.dumps(params,sort_keys=True,allow_nan=False).encode()
    return {"catch.json":payload}, dict(packages=len(packages),links=links,action_phases=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    receipt(VAULT/"motion",DOC/"catch.json","foreplay.catch/1",
            *build(load()), parser.parse_args().write)
