#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify local companion, routine and leader evidence. Writes only a public receipt."""
import argparse
from collections import Counter
from contextlib import closing
import json
import re
import sqlite3

from ue_gameplay_rules import load_selected, one, receipt, require, sha
from ue_hyper_items import DOC, STORE, data

ACTOR = "AC_CH_Companion_Abstract"
MANAGER = "AC_PC_Companion_Manager_Abstract"
STORAGE = "AC_PC_Companion_Storage_Abstract"
ROUTINES = "PDA_RoutineTasks"
SMART = "SO_Definition_GenericSingleSpot_Interaction"


def audit(db):
    wanted = {ACTOR, MANAGER, STORAGE, ROUTINES, SMART}
    tables, packages = load_selected(DOC, STORE, wanted)
    for name in wanted:
        require(not db.execute("SELECT 1 FROM files WHERE parent LIKE ?", ("%" + name + "%",)).fetchone(),
                "new derived class, inspect " + name)

    def default(name):
        return data(one(o for o in packages[name]["objects"] if o["name"] == "Default__" + name + "_C"))

    for name, event in ((ACTOR, "Try Recall To Owner"), (MANAGER, "Start Interact With Companion"),
                        (STORAGE, "Set Companion At Slot Index")):
        require(any(o["name"] == event for o in packages[name]["objects"]), "missing " + event)
    companion = default(ACTOR)
    require(not companion["Companion Data"] and not companion["Available Actions"]["tags"]
            and companion["Companion Row"]["RowName"] == "None"
            and companion["Current Movement Action"]["tag"] == "None", "inspect new companion defaults")
    storage = default(STORAGE)
    require((storage["Storage Size"], storage["Grid Width"]) == (24, 6), "changed abstract storage")
    require(not default(ROUTINES), "inspect supplied routine defaults")
    for schema in ("F_Companion", "F_NPC_RoutineManagement"):
        require(not one(t["rows"] for t in tables if t["schema"] == schema), "inspect " + schema)
    smart = data(one(o for o in packages[SMART]["objects"] if o["name"] == SMART))
    require(len(smart["Slots"]) == 1 and len(smart["DefaultBehaviorDefinitions"]) == 1,
            "changed single-spot schema")
    require(dict(db.execute("SELECT class,count(*) FROM files WHERE class IN "
                            "('StateTree','BehaviorTree','BlackboardData','SmartObjectDefinition') "
                            "GROUP BY class")) == {"SmartObjectDefinition": 1}, "inspect new behavior assets")
    scene = (STORE / "scene/world.json").read_bytes()
    bank = (STORE / "motion/residents.json").read_bytes()
    world = json.loads(scene)
    require(world["property_sha256"] == json.loads((DOC / "property-index.json").read_bytes())["uncompressed_sha256"],
            "scene out of date")
    actors = [a for m in world["maps"] for a in m["actors"]]
    pattern = re.compile("companion|routine|smartobject", re.I)
    require(not any(pattern.search(k) for a in actors for k in [a["class"], a["name"], *a["fields"]]),
            "inspect new placement or component")
    leaders = {(a["owner"], a["id"]) for a in actors if a["owner"] == 5534
               and a["class"] == "CH_AI_Light_Base_C" and not a["hidden"]}
    require(leaders == {(5534, i) for i in range(230, 242)}, "leader placements changed")
    residents = json.loads(bank)
    moving = {(a["package"], a["export"]): a["ai"] for a in residents if a["ai"]}
    require(len(moving) == sum(bool(a["ai"]) for a in residents), "duplicate steering")
    require(leaders == {k for k, v in moving.items() if v["response"] == "wander"}, "leader mismatch")
    tuning = ("radius", "wait", "follow", "walk", "run", "agent", "home")
    require({tuple(moving[k][f] for f in tuning) for k in leaders} == {(1.2, 2., 15., 2., 5., .42, .25)},
            "leader policy changed")
    return dict(properties=world["property_sha256"], world=sha(scene), residents=sha(bank),
                maps=len(world["maps"]), actor_records=len(actors), matching_placement_keys=0,
                companion_rows=0, routine_rows=0, direct_subclasses=0, behavior_graph_assets=0,
                single_spot_definitions=1, abstract_storage_slots=storage["Storage Size"],
                abstract_grid_width=storage["Grid Width"], leaders=len(leaders),
                steering=dict(Counter(v["response"] for v in moving.values())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = (STORE / "reference/index.sqlite").resolve().as_uri()
    with closing(sqlite3.connect(path + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        result = audit(db)
    receipt(STORE, DOC / "leaders.json", "foreplay.leader_evidence/1", {}, result, args.write)
