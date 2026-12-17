#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mount the local LI_Ping survey station. Keep only numeric spline keys,
control constants and the five display labels in the ignored local mount.
Mirrors AC_PC_PingSystem, IM_Ping, BP_FollowSpline and the distance query
of BP_Moving_Target_Ping's parent. No textures or source packages exported.
"""
import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from ue_city_properties import destinations, require
from ue_hyper_items import data
from ue_motion_mount import write


def load():
    folder, receipt = destinations("hyper-gamedev-suite")
    db = (folder.parent / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as con:
        paths = dict(con.execute("SELECT path,id FROM files WHERE id IN "
                                 "(784,1014,1015,5377,5644,5647,5650)"))
    rows = {}
    digest = hashlib.sha256()
    with gzip.open(folder / "properties.jsonl.gz") as fp:
        for line in fp:
            digest.update(line)
            path = line[:500].split(b'"')[3].decode() if line.startswith(b'{"path":"') else ''
            if path in paths:
                rows[paths[path]] = {o["id"]: o for o in json.loads(line)["objects"]}
    require(digest.hexdigest() == json.loads(receipt.read_text())["uncompressed_sha256"], "source")
    with gzip.open(folder / "tables.json.gz") as fp:
        table, = (x["rows"] for x in json.load(fp) if paths.get(x["path"]) == 784)
    return rows, table, folder.parent / "motion/ping.json"


def pin(o, k):
    p, = (p for p in o["pins"] if p["name"] == k)
    return p


def constant(o, k):
    p = pin(o, k)
    require(not p["links"], "changed_input")
    return float(p["default"])


def member(o):
    d = data(o)
    return d.get("FunctionReference", d.get("VariableReference", {})).get("MemberName")


def compile_survey(rows, table):
    scene = rows[5650]
    o, = (o for o in scene.values() if o["class"] == "BP_Moving_Target_Ping_C")
    marker = data(o)
    root = scene[marker["Target Spline"]]
    require(root["class"] == "BP_FollowSpline_C" and marker["Update Rotation"] is False, "path")
    curve = data(scene[data(root)["Spline"]])
    template, = (data(v) for v in rows[1014].values() if v["class"] == "SplineComponent")
    require(not curve.get("bClosedLoop", template.get("bClosedLoop", False)) and
            not any(k in curve or k in template for k in
                    ("RelativeRotation", "RelativeLocation", "RelativeScale3D")), "curve_space")
    keys = []
    for i, k in enumerate(curve["SplineCurves"]["Position"]["Points"]):
        require(k["InterpMode"] == "CIM_CurveAuto" and k["InVal"] == i and
                k["ArriveTangent"] == k["LeaveTangent"], "curve_key")
        keys.append([k["OutVal"], k["LeaveTangent"]])
    graph = rows[1015]
    def source(o, k):
        edge, = pin(o, k)["links"]
        return graph[edge[0]]
    loc, = (o for o in graph.values() if member(o) == "GetLocationAtDistanceAlongSpline")
    choice = source(loc, "Distance")
    length = source(choice, "Option 0")
    scale = source(length, "B")
    sine = source(scale, "Value")
    time = source(sine, "A")
    require(member(source(choice, "Index")) == "IsClosedLoop" and
            member(length) == "Multiply_DoubleDouble" and member(source(length, "A")) == "GetSplineLength"
            and member(scale) == "MapRangeClamped" and
            [constant(scale, k) for k in ("InRangeA", "InRangeB", "OutRangeA", "OutRangeB")] == [-1,1,0,1]
            and member(sine) == "Sin" and member(time) == "Multiply_DoubleDouble"
            and member(source(time, "A")) == "GetGameTimeInSeconds"
            and member(source(time, "B")) == "Speed Along Spline", "distance_expression")
    controls = rows[5377]
    context, = (data(o) for o in controls.values() if o["class"] == "InputMappingContext")
    bindings = context["DefaultKeyMappings"]["Mappings"]
    require(len(bindings) == 2 and all(b["Key"]["KeyName"] == "Z" for b in bindings), "key")
    triggers = {controls[b["Triggers"][0]]["class"]: data(controls[b["Triggers"][0]]) for b in bindings}
    require("InputTriggerTap" in triggers and triggers["InputTriggerHold"]["bIsOneShot"], "hold")
    ttl, = (data(o)["Ping Visibility Time"] for o in rows[5644].values() if o["name"].startswith("Default__"))
    traces = [(constant(o, "Front offset start position"), constant(o, "Trace Length"))
              for o in rows[5644].values() if member(o) == "Trace From Active Camera"]
    require(len(traces) == 2 and traces[0] == traces[1], "trace")
    radius, = (data(o)["SphereRadius"] for o in graph.values() if o["class"] == "SphereComponent")
    require(list(table) == ["Hostile", "Heard_Something", "Watch_This_Area", "Loot_Here", "Move_Here"], "segments")
    return dict(marker=o["id"], spline=root["id"], keys=keys, rate=marker["Speed Along Spline"],
                radius=radius*0.01, ttl=round(120*ttl), start=traces[0][0]*0.01, reach=traces[0][1]*0.01,
                hold=round(120*triggers["InputTriggerHold"]["HoldTimeThreshold"]),
                labels=[data(r)["RadialSegmentDetails"]["SegmentName"][-1] for r in table.values()])


if __name__ == "__main__":
    rows, table, path = load()
    d = compile_survey(rows, table)
    write(path, json.dumps(d, separators=(",", ":"), allow_nan=False).encode())
    print("marker", d["marker"], "spline", d["spline"], "keys", len(d["keys"]),
          "categories", len(d["labels"]), "hold ticks", d["hold"], "lifetime", d["ttl"])
