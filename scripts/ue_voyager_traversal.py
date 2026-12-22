#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check Voyager character movement only, using the private verified index."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from audit_port_sources import PORTS, OUTPUT
from ue_city_properties import decode, nested
from ue_port_archive import require
from ue_rewrite_inventory import ARCHIVES, checked_file

DEST = PORTS / "voyager-fps" / "traversal"
DB = ARCHIVES / "voyager-fps/reference/index.sqlite"
INDEX = DEST.parent / "port-archive.json"
# Known movement roles from the committed legacy catalog. Restrict inspection to
# this finite set. No project-wide Blueprint scrape or user-generated labels.
ROLES = {
    "action": "AC_TraceTraversal",
    "geometry": "AC_TraceTraversal_Calculations",
    "inputs": "S_TraversalCheckInputs",
    "result": "S_TraversalCheckResult",
    "chooser_input": "S_TraversalChooserInputs",
    "chooser_output": "S_TraversalChooserOutputs",
    "action_type": "E_TraversalActionType",
    "chooser": "CHT_TraversalAnims",
    "pose_database": "PSD_Traversal",
    "pose_schema": "PSS_Traversal",
    "ladder": "BP_Ladder",
    "ladder_action": "BP_ActionLadderClimb",
    "ladder_pose": "ABP_LadderClimb",
    "passage": "BP_SqueezePath",
    "passage_action": "BP_ActionSqueeze",
    "passage_pose": "ABP_Squeeze",
    "wall": "BP_CoverPlane",
    "wall_action": "BP_ActionCover",
}
OPERATIONS = {
    "ray": ("LineTrace",),
    "capsule": ("CapsuleTrace",),
    "sphere": ("SphereTrace",),
    "volume": ("BoxTrace",),
    "support": ("BreakHitResult", "IsWalkable", "FindFloor"),
    "ledge": ("ComputeLedgeData", "TraceCorners", "TraceWidth", "TraceAlongHitPlane"),
    "warp": ("WarpTarget", "MotionWarping"),
    "motion": ("MovementMode", "MoveComponent", "SetActorLocation"),
    "pose": ("PlayMontage", "Montage_Play", "PoseSearch", "MotionMatch", "Chooser"),
    "path": ("Spline",),
}


def selected():
    old = json.loads((DEST.parent / "deep_uasset_scrape.json").read_text())
    result = {}
    for role, token in ROLES.items():
        hits = [a["path"] for a in old["assets"] if Path(a["path"]).stem == token]
        require(len(hits) == 1, f"Ambiguous legacy traversal role {role}")
        result[role] = hits[0]
    return result


def measures(row):
    objects = row.get("objects", [])
    counts = Counter(nodes=0, pin_tables=0, calls=0, calls_with_member=0)
    members = Counter()
    pins = {}
    for obj in objects:
        cls = obj["class"]
        if cls.startswith("K2Node_"):
            counts["nodes"] += 1
            counts["pin_tables"] += int("pins" in obj)
        counts["pin_errors"] += int("pin_error" in obj)
        counts["functions"] += int(cls == "Function")
        counts["tagged"] += int(obj["status"] == "tagged")
        if cls == "UserDefinedStructEditorData":
            counts["fields"] += sum(p["name"] == "VarName" for p in nested(obj))
        if cls in ("K2Node_BreakStruct", "K2Node_IfThenElse", "K2Node_SetFieldsInStruct"):
            counts[cls] += 1
        if cls == "K2Node_CallFunction":
            counts["calls"] += 1
            methods = {p["value"] for p in nested(obj)
                       if p["name"] == "MemberName" and isinstance(p.get("value"), str)}
            counts["calls_with_member"] += int(bool(methods))
            for key, fragments in OPERATIONS.items():
                if any(s in name for name in methods for s in fragments):
                    members[key] += 1
        for p in obj.get("pins", ()):
            if p["direction"] == 1:
                pins[obj["id"],p["id"]] = p.get("category")
    links = row.get("pin_links", ())
    require(all((src, pin) in pins for src, pin, *_ in links), "orphan output pin")
    counts["execution_links"] = sum(pins[src,pin] == "exec" for src,pin,*_ in links)
    counts["reciprocal_links"] = len(links)
    counts["objects"] = len(objects)
    return dict(metrics=counts, operation_markers=members)


def extract(root, receipt):
    with DB.open("rb") as stream:
        require(hashlib.file_digest(stream,"sha256").hexdigest()==receipt["database"]["sha256"],
                "Voyager index differs from receipt")
    product = next(row for row in json.loads((OUTPUT/"inventory.json").read_text())["products"]
                   if row["name"]=="Voyager")
    baseline = [(c["expected"], c["expected_bytes"]) for c in product["copies"]]
    require((receipt["tree"]["files"],receipt["tree"]["bytes"]) in baseline,
            "Different Voyager build. Recheck the project and role matrix.")
    rows = {}
    with sqlite3.connect(DB.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        ids = {}
        for role, rel in selected().items():
            record = db.execute("SELECT id,sha256,status,exports FROM files WHERE path=?", (rel,)).fetchone()
            require(record is not None and record[2]=="tables_verified",f"Missing {role} tables")
            i, digest, _, exports = record
            ids[i] = role
            file = checked_file(root,rel,digest)
            row = decode(file,Path(rel))
            require(len(row.get("objects",[])) == exports and exports>0,f"Unreadable {role} properties")
            rows[role] = measures(row)
        for i,role in ids.items():
            links = [v for v, in db.execute("SELECT dst FROM edges WHERE src=? AND kind='import'",(i,))]
            rows[role]["local_imports"] = len(links)
            rows[role]["movement_imports"] = sorted(ids[v] for v in links if v in ids)
    db.close()
    return dict(schema="foreplay.voyager_traversal/1", tree_sha256=receipt["tree"]["sha256"], roles=rows)


def validate(data,receipt):
    require(data["schema"]=="foreplay.voyager_traversal/1","unsupported movement receipt")
    require(data["tree_sha256"]==receipt["tree"]["sha256"],"Wrong source tree")
    require(receipt["package_status"]=={"tables_verified":receipt["mounted_packages"]},"incomplete archive")
    require(set(data["roles"])==set(ROLES),"Missing movement role")
    for role,row in data["roles"].items():
        stats=row["metrics"]
        require(stats["objects"]>0 and stats["pin_tables"]<=stats["nodes"] and
                stats["calls_with_member"]<=stats["calls"]<=stats["nodes"],"invalid counts")
        require(set(row["movement_imports"])<=set(ROLES) and
                len(row["movement_imports"])<=row["local_imports"],"invalid local imports")
        require(set(row["operation_markers"])<=set(OPERATIONS),"unrecognized operation")
        if role in ("action","geometry"):
            require(stats["reciprocal_links"]>0 and stats["pin_tables"]>0,"missing graph evidence")
        require(stats["execution_links"]<=stats["reciprocal_links"],"impossible execution graph")
    action=data["roles"]["action"]
    geometry=data["roles"]["geometry"]
    require({"geometry","inputs","result","chooser","action_type"}<=set(action["movement_imports"]),
            "missing controller dependencies")
    require("result" in geometry["movement_imports"],"missing result dependency")
    require(action["operation_markers"].get("capsule",0)>0 and
            geometry["operation_markers"].get("ledge",0)>0,"missing movement checks")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,help="assembled project matching the local index")
    ap.add_argument("--write",action="store_true",help="create a new aggregate receipt")
    args=ap.parse_args()
    index=json.loads(INDEX.read_text())
    output=DEST/"evidence.json"
    if args.write and not args.root:
        ap.error("--write requires --root")
    if args.root and (".fab-staging" in args.root.parts or (args.root/".fab-staging").exists()):
        ap.error("assemble the project before inspection")
    data=extract(args.root,index) if args.root else json.loads(output.read_text())
    validate(data,index)
    if args.write:
        DEST.mkdir(exist_ok=True)
        with output.open("x") as stream:
            json.dump(data,stream,indent=2,sort_keys=True)
            stream.write("\n")
    else:
        require(data==json.loads(output.read_text()),"stale movement receipt")
    print(f"Verified {len(ROLES)} movement roles")
