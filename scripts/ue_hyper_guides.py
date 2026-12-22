#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind the supplied LI_Guide overlap exhibit and its closed example chest.

Source of truth is the private property and table archive. The receipt
contains aggregate coverage and negative lookups. Do not synthesize items
or alias equipment or loot rows when a source link is unresolved.
"""
import argparse
import gzip
import json
import math
from ue_gameplay_rules import (enum_names,function,linked,literal,nodes,one,pin,receipt,require,sha)
from ue_hyper_exhibit import verified_packages
from ue_hyper_items import data, DOC, STORE


def assemble():
    names={"LI_Guide","BP_Example_GuideButton","BP_TriggerOverlap_Guide",
        "BP_InteractionPad_Base","DT_Guides","F_Guide","E_Guide_Types","E_Guide_Trigger_Types",
        "AC_PC_Guide","AC_Lock","BP_Lootchest_RPG_Locked","BP_Lootchest_RPG",
        "DA_Lock_Data_Medieval_Chest"}
    root,source,packages=verified_packages(names)
    raw=gzip.decompress((root/"properties/tables.json.gz").read_bytes())
    require(sha(raw)==json.loads((DOC/"property-index.json").read_bytes())["tables_sha256"],"Guide tables")
    tables=json.loads(raw)
    table=lambda schema:one(t["rows"] for t in tables if t["schema"]==schema)
    def default(stem):
        return data(one(n for n in packages[stem]["objects"] if n["name"]=="Default__"+stem+"_C"))
    def ref(m,id_):
        require(-len(m["imports"])<=id_<0,"Invalid guide import")
        return m["imports"][-id_-1][3]
    world=packages["LI_Guide"]
    actors={n["id"]:n for n in world["objects"]}
    frame=lambda i:data(actors[i])
    clock=default("AC_PC_Guide")
    guide=packages["AC_PC_Guide"]
    render=nodes(guide,"Add Non-intrusive pop-up Guide ")
    calc=one(o for o in render.values() if function(o)=="Calculate Text read Time")
    wpm=int(literal(calc,"Words Per Minute"))
    minimum=clock["minimum display time for non intrisuve popups"]
    require(wpm==120 and minimum==3,"Guide reading rate")
    types=enum_names(packages["E_Guide_Types"])
    triggers=enum_names(packages["E_Guide_Trigger_Types"])
    defaults={v["FriendlyName"].strip():v["CurrentDefaultValue"] for v in data(one(n for n in packages["F_Guide"]["objects"] if n["class"]=="UserDefinedStructEditorData"))["VariablesDescriptions"]}
    require("=5.000000" in defaults["Non-intrusive popup settings"],"Guide default duration")
    graph=nodes(packages["BP_Example_GuideButton"],"EventGraph")
    row_get=one(o for o in graph.values() if o["class"]=="K2Node_GetDataTableRow")
    require(function(linked(graph,row_get,"then")).strip()=="Client_Try Trigger Guide","Guide button wiring")
    pad=data(one(n for n in packages["BP_InteractionPad_Base"]["objects"] if n["name"]=="Interact_Area_Sphere_GEN_VARIABLE"))
    guides={k:data(v) for k,v in table("F_Guide").items()}
    story=json.loads((root/"narrative.json").read_bytes())
    entries=[]
    for i in range(71,80):
        row=frame(i)["GuideToTrigger"]
        require(actors[i]["class"]=="BP_Example_GuideButton_C" and ref(world,row["DataTable"])=="DT_Guides","Wrong guide control")
        source_row=guides[row["RowName"]]
        bound=one(story["bindings"][f"1708/{i}"])
        page=story["pages"][bound["start"]]
        require(bound["role"]=="guide" and source_row["Body"][-1].strip()==page["lines"][0].strip(),"Guide page changed")
        kind=types[source_row.get("GuideType",defaults["Guide Type"]).split("::")[-1]].strip()
        repeat=triggers[source_row.get("TriggerType",defaults["Trigger Type"]).split("::")[-1]]
        require(kind in ("With confirmation box","Non-intrusive pop-up"),"Guide presentation")
        seconds=float(source_row.get("PeriodicRetriggerableDelayinseconds",defaults["Periodic Retriggerable Delay in seconds"]))
        delay={"Only Once":-1,"Every Time":0,"Periodically":int(120*seconds)}[repeat]
        automatic=source_row.get("Non-intrusivepopupsettings",{}).get("AutodetermineNon-intrusivepop-uptimer",True)
        duration=max(minimum,len(page["lines"][0].split())*60/wpm) if automatic else 5.
        entries.append(dict(page=bound["start"],confirm=kind.startswith("With"),interval=delay,ticks=math.ceil(120*duration)))
    require(frame(97)["Guide Tag"]==guides[frame(71)["GuideToTrigger"]["RowName"]]["ID"],"Shared welcome trigger")
    move=[ref(packages["DT_Guides"],a["InputAction"]) for a in guides["How_To_Move"]["InputActions"]]
    require(move==["IA_MoveForward","IA_MoveLeft","IA_MoveBackward","IA_MoveRight"],"Movement hint")
    require(actors[97]["class"]=="BP_TriggerOverlap_Guide_C" and actors[70]["outer"]==97 and
            actors[91]["class"]=="BP_Lootchest_RPG_Locked_C" and frame(91)["Can_Interact_Sphere"]==438
            and actors[438]["outer"]==91,"Guide geometry")
    # Mirrors the authored fail branch in AC_Lock::Try Unlock. Incoming
    # successful calls alone can invoke the parent chest's reward code.
    blocked=packages["BP_Lootchest_RPG_Locked"]
    lock=data(one(n for n in blocked["objects"] if n["class"]=="AC_Lock_C"))
    require(lock["Is Locked"] and ref(blocked,lock["Lock Data Asset"])=="DA_Lock_Data_Medieval_Chest","Chest mode")
    step=nodes(blocked,"EventGraph")
    attempt=one(o for o in step.values() if function(o)=="Try Unlock")
    condition=linked(step,attempt,"then")
    require(condition==linked(step,attempt,"Success") and not pin(condition,"else")["links"]
            and function(linked(step,condition,"then"))=="Interact","Unexpected chest handling")
    check=nodes(packages["AC_Lock"],"Has Bypass Tool")
    require(any(function(n)=="Get First Item From Gameplay Tag" for n in check.values()),"Missing item check")
    tag=data(one(packages["DA_Lock_Data_Medieval_Chest"]["objects"]))["Bypass"]["tag"]
    chest=default("BP_Lootchest_RPG")
    lookup=chest["Loot Table"]["RowName"]
    require(chest["Add items based on lootlist"] and lookup not in table("F_Loot"),"Revisit the chest reward")
    require(not any(tag.casefold() in json.dumps(item).casefold() for item in table("F_Item").values()),"Revisit the missing required item")
    fail=one(n for n in nodes(packages["AC_Lock"],"Create Fail Message").values() if function(n)=="Client_Create Information Prompt At Location")
    denial=dict(title=pin(fail,"Main Title")["default_text"][-1],
                body=pin(fail,"Secondary Title")["default_text"][-1],
                seconds=float(literal(fail,"Prompt Time")))
    require(denial["seconds"]==3 and all(denial.values()),"Chest message")
    return dict(property_sha256=source,entries=entries,pad_height=pad["RelativeLocation"][2],
                pad_radius=pad["SphereRadius"],extent=frame(70)["BoxExtent"],chest_radius=frame(438)["SphereRadius"],
                denial=denial),dict(buttons=len(entries),confirmations=sum(e["confirm"] for e in entries),
                periodic=sum(e["interval"]>0 for e in entries),overlap_boxes=1,required_item_matches=0,
                loot_row_matches=0,item_rows=len(table("F_Item")),loot_rows=len(table("F_Loot")))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    intent=parser.add_mutually_exclusive_group(required=True)
    intent.add_argument("--write",action="store_true")
    intent.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    profile,stats=assemble()
    receipt(STORE,DOC/"guide-controls.json","foreplay.guide_controls/1",
            {"guide-controls.json":json.dumps(profile,sort_keys=True,separators=(",",":")).encode()},stats,args.write)
    print(stats)
