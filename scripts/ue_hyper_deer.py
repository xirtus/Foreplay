#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cook the sole mounted LI_Ragdoll example and its constrained sphere tree.
Mirrors USkeletalBodySetup::AggGeom, FConstraintInstance::Pos2 (PhysicsEngine).
The independent root capsule belongs to the controller, outside the tree.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import struct

from ue_actor_mount import actor, Bundle, guard_outputs, require, values, write
from ue_hyper_social import data, inputs


def check_toggle(objects):
    """Check the actual Interact → event → conditional execution edges."""
    graph = {o["id"]: o for o in objects}

    def target(index, name):
        pin, = [p for p in graph[index]["pins"] if p["name"] == name]
        (node, peer), = pin["links"]
        reverse, = [p for p in graph[node]["pins"] if p["id"] == peer]
        require([index, pin["id"]] in reverse["links"], "asymmetric ragdoll link")
        return node

    def call(index):
        return data(graph[index])["FunctionReference"]["MemberName"]

    require(data(graph[19])["EventReference"]["MemberName"] == "Interact"
            and call(target(19, "then")) == data(graph[18])["CustomFunctionName"] == "Toggle Ragdoll",
            "missing ragdoll interaction")
    branch = target(18, "then")
    require(graph[branch]["class"] == "K2Node_IfThenElse"
            and data(graph[target(branch, "Condition")])["VariableReference"]["MemberName"] == "Is Ragdolling"
            and call(target(branch, "then")) == "Server_Try Stand Up From Ragdoll"
            and call(target(branch, "else")) == "Server To Ragdoll", "unexpected toggle")


def cook(bundle, packages):
    check_toggle(packages[5706])
    placed = {o["id"]: o for o in packages[5722]}
    require(placed[28]["class"] == "BP_ExampleRagdoll_C" and data(placed[28])["Mesh"] == 114
            and placed[114]["outer"] == 28, "placement")
    component, = [data(o) for o in packages[5706] if o["id"] == 31 and o["class"] == "SkeletalMeshComponent"]
    _, desc, _, _, _ = bundle.package(5706)
    require(bundle.ref(desc, component["SkeletalMesh"]) == 6058, "ragdoll mesh")
    _, desc, _, tags, _ = bundle.package(6058)
    require(bundle.ref(desc, values(dict(properties=tags))["PhysicsAsset"]) == 6070, "physics asset")
    raw, skel, stats = actor(bundle, 6058)
    require(skel == 6068 and stats["joints"] == 45 and stats["materials"] == [6053,6055], "articulation")
    bodies, links = {}, {}
    for obj in packages[6070]:
        d = data(obj)
        if obj["class"] == "SkeletalBodySetup":
            bone = d["BoneName"]
            if bone != "root":
                sphere, = d["AggGeom"]["SphereElems"]
                bodies[bone] = (sphere["Center"], sphere["Radius"])
        elif obj["class"] == "PhysicsConstraintTemplate":
            c = d["DefaultInstance"]
            cone = c["ProfileInstance"]["ConeLimit"]
            twist = c["ProfileInstance"]["TwistLimit"]
            require(cone["Swing1Motion"] == cone["Swing2Motion"] == twist["TwistMotion"] == "ACM_Limited",
                    "constraint mode")
            links[c["ConstraintBone1"]] = (c["ConstraintBone2"], c.get("Pos2", [0]*3),
                min(cone["Swing1LimitDegrees"], cone["Swing2LimitDegrees"], twist["TwistLimitDegrees"]))
    require(len(bodies) == 41 and bodies.keys() - {"body"} == links.keys(), "body tree")
    names, joints, at = [], [], 24
    for _ in range(stats["joints"]):
        parent, *t, n = struct.unpack_from("<i10fH", raw, at)
        name = raw[at+46:at+46+n].decode()
        at += 46+n
        if name in links:
            other, pos, limit = links[name]
            require(names[parent] == other and max(abs(x-y) for x,y in zip(pos,t[4:7])) < .01,
                    "physics anchor differs from bind: " + name)
        else:
            limit = 0
        center, radius = bodies.get(name, ([0]*3, 0))
        joints.append([center,radius,limit])
        names.append(name)
    require(set(bodies) <= set(names) and names[1] == "body", "bone map")
    return raw, dict(joints=joints, position=component["RelativeLocation"], rotation=component["RelativeRotation"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--codec", required=True)
    args = cli.parse_args()
    root, digest, packages = inputs(deer=True)
    out = root / "motion"
    guard_outputs(args.root, out, root / "social.json")
    with closing(sqlite3.connect((root/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        raw, info = cook(Bundle("hyper-gamedev-suite", args.root, args.codec, db), packages)
    write(out / "doe.fpa", raw)
    write(out / "doe.json", json.dumps(dict(property_sha256=digest, **info), allow_nan=False).encode())
    print("LI_Ragdoll · 45 joints, 41 spheres, 40 validated anchors")
