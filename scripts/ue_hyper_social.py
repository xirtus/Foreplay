#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Cook only mounted memory and affiliation controls. Mirrors the overlap
handlers of BP_InteractionPad_Base and the Own Affiliations branch of
BFL_Actor_Identifier::Are Actors Affiliated. Keep no graphs or dialogue here.
"""
import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from ue_city_properties import destinations, require
from ue_hyper_items import data
from ue_motion_mount import write


def inputs(deer=False):
    folder, receipt = destinations("hyper-gamedev-suite")
    root = folder.parent
    db = (root / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as con:
        ids = dict(con.execute("SELECT path,id FROM files WHERE id IN (212,213,5545,5546,5547,"
                               "5549,7176,8926,8927,8928,8929,8931" + (",5706,5722,6070)" if deer else ")")))
    paths = [path.encode() for path in ids]
    packages = {}
    h = hashlib.sha256()
    with gzip.open(folder / "properties.jsonl.gz") as lines:
        for line in lines:
            h.update(line)
            if any(path in line[:1024] for path in paths):
                row = json.loads(line)
                if row["path"] in ids:
                    packages[ids[row["path"]]] = row["objects"]
    digest = h.hexdigest()
    require(digest == json.loads(receipt.read_bytes())["uncompressed_sha256"]
            == json.loads((root / "fixtures.json").read_bytes())["property_sha256"], "stale social")
    return root, digest, packages


def compile_bindings(packages):
    def records(i):
        for obj in packages[i]:
            yield obj, data(obj)

    def call(i, name):
        found = [o for o, d in records(i)
                 if d.get("FunctionReference", {}).get("MemberName") == name]
        require(len(found) == 1, "ambiguous call " + name)
        return {p["name"]: p.get("default") for p in found[0]["pins"]}

    launch = call(5547, "Launch Actor")
    x, y, z = map(float, launch["LaunchVelocity"].split(","))
    require(launch["Mix Mode"] == "AdditiveVelocity" and x == y == 0 and 0 < z <= 1500,
            "unsupported launch")
    sphere, = [d for o, d in records(7176) if o["name"] == "Interact_Area_Sphere_GEN_VARIABLE"]
    require(sphere["RelativeLocation"][:2] == [0., 0.], "offset")
    for i in (5545, 5546, 8926, 8928, 8929):
        require(any(o["class"] == "K2Node_ComponentBoundEvent"
                    and "Interact_Area_Sphere" in d.get("CustomFunctionName", "")
                    and "BeginOverlap" in d.get("EventReference", {}).get("MemberName", "")
                    for o, d in records(i)), "missing overlap")
    for i, fn in ((5545, "Add Memory"), (5545, "Remove Memory"), (5546, "Has Memory"),
                  (8926, "Are Actors Affiliated"), (8927, "Are Actors Affiliated")):
        call(i, fn)
    require(call(8928, "Add Or Remove Own Affiliation")["Add"] == "true"
            and call(8929, "Add Or Remove Own Affiliation")["Add"] == "false", "own add/remove")
    defaults, = [d for o, d in records(5545) if o["name"].startswith("Default__")]
    require(defaults["Add Memory"] is True, "memory default")
    mem = {"BP_InteractionPad_Memory_C": "Remember",
           "BP_InteractionPad_Memory_Checker_C": "Recall",
           "BP_InteractionPad_Memory_Checker_Action_C": "Launch"}
    team = {"BP_InteractionPad_AddAffiliation_C": "Join",
            "BP_InteractionPad_RemoveAffiliation_C": "Leave",
            "BP_InteractionPad_TeamAffilition_C": "Query",
            "BP_AI_Static_Affiliation_C": "Resident"}
    entries = {}
    for i, roles in [(5549, mem), (8931, team)]:
        objects = {o["id"]: (o, d) for o, d in records(i)}
        for export, (o, d) in objects.items():
            if o["class"] not in roles:
                continue
            kind = roles[o["class"]]
            if kind != "Resident":
                component, cfg = objects[d["Interact_Area_Sphere"]]
                require(component["outer"] == export and component["class"] == "SphereComponent"
                        and cfg["AttachParent"] == d["RootComponent"]
                        and not set(cfg).intersection(("SphereRadius", "RelativeScale3D", "RelativeLocation")),
                        "unhandled sphere override")
            if i == 5549:
                tag = d["Memory to Change" if kind == "Remember" else "Memory to Check"]["tag"]
                require(tag == "Memories.HasSeen.Player", "memory vocabulary")
                group = "Seen"
                if kind == "Remember" and not d.get("Add Memory", defaults["Add Memory"]):
                    kind = "Forget"
            elif kind in ("Join", "Leave"):
                field = "Gameplay Tag To Add" if kind == "Join" else "Gameplay Tag To Remove"
                group = d[field]["tag"].removeprefix("Team Affiliation.")
            else:
                component, = [b for a, b in objects.values()
                              if a["outer"] == export and a["class"] == "AC_Actor_Identifier_C"]
                own = component.get("Own Affiliations", {}).get("tags", [])
                require(len(own) == 1 or (kind == "Resident" and not own), "team membership")
                group = own[0].removeprefix("Team Affiliation.") if own else "Neutral"
            require(group in ("Seen", "Neutral", "Order", "Chaos"), "tag")
            entries[f"{i}/{export}"] = [kind, group]
    require(len(entries) == 13, "unexpected social bindings")
    return dict(entries=entries, radius=sphere["SphereRadius"], height=sphere["RelativeLocation"][2],
                launch=z*0.01)


if __name__ == "__main__":
    root, digest, packages = inputs()
    binding = compile_bindings(packages)
    result = dict(schema="foreplay.hyper.social/1", property_sha256=digest, **binding)
    write(root / "social.json", json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
    print(binding)
