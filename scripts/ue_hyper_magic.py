#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Validate the supplied class/ability boundaries. Bind opt-in Wayfarer tags privately."""
import argparse
from contextlib import closing
import json
import re
import sqlite3

from ue_gameplay_rules import load_selected, nodes, one, receipt, require, sha
from ue_hyper_items import DOC, STORE, data

MANAGER = "AC_PC_AbilityManager_Abstract"
INSTANCE = "BP_GameInstance_Base"
INTERFACE = "BPI_ClassSelection_GameInstance"
ABILITY = "BP_Ability_Abstract"


def assemble(db):
    tables, packages = load_selected(DOC, STORE, {MANAGER, INSTANCE, INTERFACE, ABILITY,
                                               "F_Class_Definition","F_Class_LevelData","F_Ability_Set"})
    def default(name):
        return data(one(obj for obj in packages[name]["objects"]
                        if obj["name"] == "Default__"+name+"_C"))
    definition = default(INSTANCE)["Class Definition"]
    manager = default(MANAGER)
    require(not definition and manager["Learn All Active Abilities By Default"] is True,
            "class or learn default changed")
    require(all(not manager["Known "+kind+" Abilities"]["tags"] for kind in ("Active","Passive")),
            "known ability roster present")
    active = [s.get("Abilities",[]) for s in manager["Ability Sets"]]
    passive = manager["Passive Ability Configuration"]
    require([len(s) for s in active] == [4,0,0] and len(passive)==3
            and all(t["tag"]=="None" for group in active+[passive] for t in group),
            "ability grants or slots changed")
    for func in ("Find Ability Index In Set", "Get Cooldown Struct", "Is Ability On Cooldown?"):
        graph = nodes(packages[MANAGER],func)
        require(sorted(n["class"] for n in graph.values()) ==
                ["K2Node_FunctionEntry","K2Node_FunctionResult"], "new ability logic")
    for func in ("Get Selected Class","Set Selected Class","Get Class Attributes","Set Class Attributes"):
        implementation = (nodes(packages[INSTANCE],func) if func.startswith("Get") else
                          [n for n in packages[INSTANCE]["objects"] if n["class"] == "K2Node_Event"
                           and data(n).get("EventReference",{}).get("MemberName") == func])
        require(nodes(packages[INTERFACE],func) and implementation, "class interface missing")
    require(not any("Ability" in t["schema"] or t["schema"].startswith("F_Class_") for t in tables)
            and not one(t["rows"] for t in tables if t["path"].endswith("/DT_Ability_State_Effects.uasset")),
            "inspect populated ability or class definitions")
    world=json.loads((STORE/"scene/world.json").read_bytes())
    pattern = re.compile(r"ClassSelect|Ability|Abilities|Talent|Spell|Magic", re.I)
    require(not any(pattern.search(a["class"]) for m in world["maps"] for a in m["actors"]),
            "inspect possible placed ability")
    require(not any(pattern.search(path) for path, in db.execute("select path from files where class='InputAction'")),
            "inspect class/ability input actions")
    references=[]
    for name in (MANAGER, ABILITY):
        asset = one(i for i, in db.execute("select id from files where path=?", (packages[name]["path"],)))
        references.append(one(n for n, in db.execute(
            "select count(distinct src) from edges where dst=? and kind='import'",(asset,))))
        require(not db.execute("select 1 from files where parent like ?",("%"+name+"%",)).fetchone(),
                "inspect new direct child")
    raw=(STORE/"tag-mapper.json").read_bytes()
    require(sha(raw) == json.loads((DOC/"tag-mapper.json").read_bytes())["files"]["tag-mapper.json"]["sha256"],
            "rerun tag verifier")
    vocab=json.loads(raw)
    require(vocab["source"] == world["property_sha256"], "stale source")
    # These pairings belong solely to the original example. No class grants
    # or balance numbers are inferred from a name in the tag vocabulary.
    bound = dict(classes=["Healer","Ranger","Mage"],
                 passive=["Enduring Vitality","Resilient Strength","Reactive Shield"],
                 active=["Blazing Speed","Arcane Shield","Healing Wind","Healing Light"])
    counts = dict(maps=len(world["maps"]), ability_importers=references[1], manager_importers=references[0],
                  explicit_active_slots=[len(s) for s in active], passive_slots=len(passive),
                  known_abilities=0, class_rows=0, class_accessors=4, unimplemented_queries=3)
    for kind, prefix in (("classes","Class."),("passive","Ability.Passive."),("active","Ability.Active.")):
        counts[kind+"_vocabulary"]=sum(s.startswith(prefix) for s in vocab["tags"])
        bound[kind]=[prefix+s for s in bound[kind]]
        require(set(bound[kind]) <= set(vocab["tags"]), "missing optional example tags")
    return dict(schema="foreplay.wayfarer_links/1", source=vocab["source"], **bound), counts


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    path=(STORE/"reference/index.sqlite").resolve().as_uri()
    with closing(sqlite3.connect(path+"?mode=ro&immutable=1",uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        body, counts=assemble(db)
    receipt(STORE, DOC/"wayfarer.json","foreplay.wayfarer_links/1",
            {"wayfarer.json":json.dumps(body,sort_keys=True,separators=(",",":")).encode()},counts,args.write)
