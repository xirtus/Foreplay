#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read private class/level graphs and emit only numeric roles and bindings."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from ue_gameplay_rules import (ROOT, defaults, enum_names, function, linked, literal, load_selected,
                               nodes, one, pin, receipt, require)
from ue_hyper_items import data

DOC = ROOT/"docs/ports/moores-rpg"
ROOT_DIR = ROOT/"port_mounts/port-archives/moores-rpg"
CONTROLLER = "BP_InGamePlayerController"
HARVEST = "BP_Harvestable_Master"
APPLE = "BP_Harvestable_Apple"
TREE = "BP_HarvestableAppleTree"
GAME = "BP_MRPGT_GameInstance"
REQUIRED = {CONTROLLER, APPLE, HARVEST, TREE, GAME, "PerkTierStruct", "PerkEffectEnum",
            "DialogueStepStruct", "QuestObjectiveStruct", "ObjectiveTypeEnum", "DialogueTypeEnum", "QuestStatusEnum", "RewardTypeEnum"}


def load():
    tables, packages = load_selected(DOC, ROOT_DIR, REQUIRED)
    maps = {}
    with gzip.open(ROOT_DIR/"properties/properties.jsonl.gz") as f:
        for line in f:
            if b"/SmallWorld" in line[:256]:
                obj = json.loads(line)
                if obj["path"].endswith(("/SmallWorld.umap", "/SmallWorld_MH.umap")):
                    maps[Path(obj["path"]).stem] = obj
    require(len(maps) == 2, "missing SmallWorld variants")
    return {Path(x["path"]).stem:x["rows"] for x in tables}, packages, maps


def field(graph, node, socket, expected):
    origin = linked(graph,node,socket)
    guid = one(pin(node,socket)["links"])[1]
    source = one(x for x in origin["pins"] if x["id"] == guid)
    require(origin["class"] == "K2Node_BreakStruct" and source["name"].split("_")[0] == expected,
            "changed source field")


def check_graphs(p):
    graph = nodes(p[HARVEST], "EventGraph")
    def call(label):
        return one(v for v in graph.values() if function(v) == label)
    add = call("Add Item to Inventory")
    gate = linked(graph,add,"then")
    timer = linked(graph,gate,"then")
    require(timer == call("K2_SetTimerDelegate") and linked(graph,gate,"Condition") == add
            and not pin(gate,"else")["links"] and literal(timer,"bLooping") == "false", "success timer")
    duration = linked(graph,timer,"Time")
    require(data(duration)["VariableReference"]["MemberName"] == "RegrowthTimeSecs", "timer basis")
    regrow = linked(graph,timer,"Delegate")
    restored = linked(graph,linked(graph,regrow,"then"),"then")
    require(data(regrow)["CustomFunctionName"] == "Regrow" and literal(restored,"IsHarvested")=="false",
            "regrowth reset")
    branch = linked(graph,timer,"then")
    tick = call("QuestItemTaken")
    for port in ("then","else"):
        require(linked(graph,linked(graph,branch,port),"then") == tick, "collection event")
    set_count = linked(graph,add,"QuantityToAdd (stackables only)")
    select = linked(graph,set_count,"QuantityHarvested")
    require(literal(select,"Option 0")=="1" and
            linked(graph,select,"Option 1")==call("QuantityIngredientsHarvested"),"base quantity")
    modifier = literal(linked(graph,select,"Index"),"PerkEffect")
    require(enum_names(p["PerkEffectEnum"])[modifier]=="QuantityIngredientHarvestedModifier","tier kind")
    graph = nodes(p[GAME],"QuantityIngredientsHarvested")
    comp = call("LessEqual_DoubleDouble")
    random = linked(graph,comp,"A")
    require(function(random)=="RandomFloatInRange" and float(literal(random,"Min"))==0
            and float(literal(random,"Max"))==1,"tier chance range")
    field(graph,comp,"B","Chance")
    field(graph,call("FTrunc"),"A","MagnitudeMultiplier")
    gate = linked(graph,comp,"ReturnValue")
    require(linked(graph,linked(graph,gate,"then"),"QuantityHarvested")==call("FTrunc"),"tier output")
    graph = nodes(p[CONTROLLER],"QuestItemTaken")
    test = call("EqualEqual_IntInt")
    field(graph,test,"B","ItemsToTake")
    field(graph,linked(graph,test,"A"),"Value","ItemsTaken")
    require(linked(graph,linked(graph,test,"ReturnValue"),"then")==call("SetQuestObjectiveToCompleted"),
            "collection gate")
    graph = nodes(p[CONTROLLER],"Waypoint Entered")
    field(graph,call("SetQuestObjectiveToCompleted"),"QuestObjectiveID","ID")
    graph = nodes(p[CONTROLLER],"FinishQuest")
    switch = one(o for o in graph.values() if o["class"]=="K2Node_SwitchEnum")
    field(graph,switch,"Selection","RewardType")
    kinds = enum_names(p["RewardTypeEnum"])
    for key,label in kinds.items():
        if label in ("Gold","XP"):
            target = linked(graph,switch,key)
            if label=="XP":
                require(target==call("AddXPToPlayer"),"XP endpoint")
                field(graph,target,"AmountIn","Amount")
            else:
                require(target==call("AddGoldToInventory"),"currency endpoint")
                field(graph,linked(graph,target,"NumberToAdd"),"InputPin","Amount")
    require(kinds[pin(switch,"Selection")["default"]]=="Gold","default reward")
    return modifier


def num(s):
    return int(re.fullmatch("[a-zA-Z]+([0-9]+)(?:_mh)?",s)[1])


def default_field(p, cls, field):
    editor = data(one(o for o in p[cls]["objects"] if o["class"] == "UserDefinedStructEditorData"))
    return one(v for v in editor["VariablesDescriptions"] if v["FriendlyName"] == field)["DefaultValue"]


def route(t,p,suffix,quest):
    default_goal = default_field(p,"QuestObjectiveStruct","ObjectiveType")
    default_time = default_field(p,"DialogueStepStruct","StepDuration")
    def duration(step):
        seconds = float(step.get("StepDuration",default_time))
        require(seconds.is_integer() and 0 <= seconds <= 300,"duration")
        return int(seconds)
    def rows(name):
        return [data(x) for x in t["World"+name+"DataTable"+suffix].values()]
    q = one(r for r in rows("Quests") if r["ID"]==quest)
    require(q["PrerequisiteQuestID"]=="UNSET" and
            enum_names(p["QuestStatusEnum"])[q["Status"].split("::")[-1]]=="NotStarted","quest state")
    giver = q["StartNPCID"]
    goals = [d for d in rows("QuestObjectives") if d["QuestID"]==quest]
    kinds = enum_names(p["ObjectiveTypeEnum"])
    for i,d in enumerate(goals):
        require(d.get("PrerequisiteQuestObjectiveID")== (goals[i-1]["ID"] if i else None), "broken sequence")
    shape = [kinds[d.get("ObjectiveType",default_goal).split("::")[-1]] for d in goals]
    escort = shape==["EnterLocation","TalkToNPC","DeliverNPCToLocation","TalkToNPC"]
    require((escort or shape==["EnterLocation","TakeItem","TalkToNPC"]) and goals[-1]["NPCID"]==giver,
            "unsupported route")
    if escort:
        subject=goals[1]["NPCID"]
        require(subject==goals[2]["NPCID"],"companion mismatch")
        task=dict(escort=dict(actor=num(subject),place=num(goals[2]["WaypointID"])))
    else:
        require(goals[1]["ItemID"]=="item4001","food item")
        task=dict(collect=dict(required=goals[1]["ItemsToTake"]))
    dialogues = [
        x for x in rows("Dialogues") if x.get("RelatedQuestID")==quest]
    def prompt(actor,kind,action):
        dialogue = one(d for d in dialogues if d["NPCID"]==actor and
            enum_names(p["DialogueTypeEnum"])[d["DialogueType"].split("::")[-1]]==kind)
        steps = [d for d in rows("DialogueSteps") if d["DialogueID"]==dialogue["DialogueID"]]
        step = one(d for d in steps if not d.get("PrerequisiteResponseID"))
        choices=[]
        for r in rows("DialogueResponses"):
            if r["NPCDialogueStepID"] != step["DialogueStepID"]:
                continue
            rid = r["DialogueResponseID"]
            advance = [d for d in steps if d.get("PrerequisiteResponseID")==rid]
            target = one(advance) if advance else r
            require(target.get("CausesDialogueToEnd?") and not r.get("CharismaCheckRequired?"),"reply gate")
            choice=dict(id=num(rid),act="leave")
            if target.get("StartsQuest?"):
                require(target["QuestID"]==quest,"start identity")
                choice["act"]="accept"
                if advance:
                    require(target.get("bSpawnsAWaypoint"),"waypoint")
                    choice.update(marker=num(target["WaypointIDToSpawn"]),followup=num(target["DialogueStepID"]),
                                  delay=duration(target))
            elif target.get("CausesNPCToBecomeAFollower?"):
                require(escort and target["NPCID"]==subject and target["CausesNPCToBeginFollowing?"],"recruit")
                choice["act"]="invite"
            elif target.get("FinishesQuest?"):
                require(target["QuestID"]==quest and (not escort or (
                    target["CausesNPCToStopBeingAFollower?"] and target["NPCID"]==subject)),"release")
                choice["act"]="finish"
            choices.append(choice)
        require(sum(c["act"]==action for c in choices)==1,"missing action")
        return dict(step=num(step["DialogueStepID"]),seconds=duration(step),choices=choices)
    payment={"xp":0,"gold":0}
    for raw in t["WorldQuestRewardsDataTable"].values():
        d=data(raw)
        if d["QuestID"]==quest:
            label=enum_names(p["RewardTypeEnum"])[d.get("RewardType","NewEnumerator3").split("::")[-1]]
            if label!="Item":
                payment[label.lower()]+=d["Amount"]
    return dict(id=num(quest),giver=num(giver),visit=num(goals[0]["WaypointID"]),task=task,
                offer=prompt(giver,"QuestAvailable","accept"),turn_in=prompt(giver,"QuestCompleted","finish"),
                invite=prompt(subject,"QuestInProgress","invite") if escort else None,**payment)


def prepare(t,p,maps):
    modifier=check_graphs(p)
    require(defaults(p[APPLE],APPLE)["ItemID"]=="item4001","apple default")
    require(defaults(p[HARVEST],HARVEST)["RegrowthTimeSecs"]==3600,"regrowth clock")
    default=data(one(o for o in p["PerkTierStruct"]["objects"] if o["class"]=="UserDefinedStructEditorData"))
    chance=float(one(v for v in default["VariablesDescriptions"] if v["FriendlyName"]=="Chance")["DefaultValue"])
    tiers=[]
    for row in t["WorldPerkTiersDataTable"].values():
        d=data(row)
        if d.get("EffectType","").split("::")[-1]==modifier:
            require(d.get("Chance",chance)==1 and d["Tier"]==len(tiers)+1,"harvest tier")
            tiers.append(dict(minimum=d["MinSkillLevel"],quantity=int(d["MagnitudeMultiplier"])))
    outputs={}
    for suffix in ("","_MH"):
        name="SmallWorld"+suffix
        level=maps[name]
        actors={o["id"]:o for o in level["objects"]}
        bindings=[]
        trees=Counter()
        for i,o in actors.items():
            kind=o["class"]
            if kind==APPLE+"_C":
                parent=data(actors[data(o)["RootComponent"]])["AttachParent"]
                tree=actors[parent]["outer"]
                require(actors[tree]["class"]==TREE+"_C","fruit parent")
                bindings.append(dict(id=i,fruit=tree))
                trees[tree]+=1
            if kind=="BP_NPC_SpawnPoint_C":
                ref=data(o)["ClassToSpawn"]
                who=level["imports"][-1-ref][-1]
                if re.fullmatch(r"BP_NPC_Talker00[234]"+suffix+"_C",who):
                    bindings.append(dict(id=i,speaker=num(who.split("_")[2])))
            if kind=="BP_Waypoint_C" and data(o)["WaypointID"] in {"waypoint003","waypoint004","waypoint005"}:
                bindings.append(dict(id=i,place=num(data(o)["WaypointID"])))
            if kind=="BP_ItemPickup_Master_C" and data(o).get("ItemID")=="item4001":
                bindings.append(dict(id=i,loose=True))
        require(sorted(trees.values())==[15]*5 and len(bindings)==83
                and sorted(s["speaker"] for s in bindings if "speaker" in s)==[2,3,4]
                and sorted(s["place"] for s in bindings if "place" in s)==[3,4,5]
                and sum(s.get("loose",False) for s in bindings)==2,"site coverage")
        item=data(t["WorldItemsDataTable"+suffix]["item4001"])
        require(item["IsQuestItem"] and item["Stackable"] and item["Quantity"]==1 and item["Type"][-1]=="Food","food binding")
        profile=dict(version=1, regrow=int(defaults(p[HARVEST],HARVEST)["RegrowthTimeSecs"]),
                     weight=item["UnitWeight"],tiers=tiers,sites=[dict(id=s["id"],binding={k:v for k,v in s.items() if k!="id"}) for s in bindings],
                     routes=[route(t,p,suffix,q) for q in ("quest002","quest003")])
        outputs[name]=profile
    require(outputs["SmallWorld"]["routes"]==outputs["SmallWorld_MH"]["routes"],"variant mismatch")
    return outputs


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    profiles=prepare(*load())
    files={"story"+("-mh" if n.endswith("_MH") else "")+".json":
           json.dumps(r,sort_keys=True,separators=(",",":")).encode() for n,r in profiles.items()}
    receipt(ROOT_DIR/"gameplay",DOC/"story.json","foreplay.moore_story/1",files,
        dict(variants=len(files),trees_per_map=5,fruit_per_map=75,loose_per_map=2,speakers=3,
             objectives=7,quests=2,tiers=len(profiles["SmallWorld"]["tiers"])),args.write)
