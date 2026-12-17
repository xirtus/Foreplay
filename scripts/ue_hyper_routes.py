"""Bind placed quest actors via local component outers and authored option events."""
import argparse
from contextlib import closing
import sqlite3
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from ue_hyper_items import STORE, DOC, atomic, check, data, digest, key, open_read
from ue_hyper_interactions import load, read

OUT = STORE/"routes.json"
RECEIPT = DOC/"routes.json"


def build():
    w, p, world, _ = load()
    targets = defaultdict(list)
    for quest,q in p["quests"].items():
        for i,stage in enumerate(q["stages"]):
            for o in stage["objectives"]:
                targets[o["target"]].append((quest,i,o["kind"]))
    raw = gzip.decompress(read(STORE/"properties/tables.json.gz"))
    check(digest(raw)==w["tables_sha256"], "wrong tables")
    table, = [r for r in json.loads(raw) if r["schema"]=="F_Dialogue"]
    options = defaultdict(list)
    for row in table["rows"].values():
        dialogue = data(row)
        for sentence in dialogue["Sentences"]:
            for choice in sentence.get("Options",{}).get("Options",[]):
                req = choice.get("Condition",{}).get("QuestsRequirement",{})
                active = {key(t) for t in req.get("RequiredActiveQuests",{}).get("tags",[])}
                stages = req.get("RequiredStagesInRequiredActiveQuests",[])
                for event in choice.get("TriggerEventsOnSelect",[]):
                    event = event.get("EventData",{})
                    tag = event.get("EventToTrigger",{}).get("tag")
                    if tag not in ("Event Triggers.Quests.Update Objective","Event Triggers.Quests.Start Quest"):
                        continue
                    target = key(event["Target"]["tag"])
                    option = options[dialogue["DialogueIdentifier"]["tag"]]
                    if tag.endswith("Start Quest") and target in p["quests"]:
                        option.append(dict(quest=target,stage=0,kind="start",tag=target))
                    else:
                        for q,i,kind in targets.get(target,[]):
                            if q in active and i in stages and kind=="action":
                                option.append(dict(quest=q,stage=i,kind=kind,tag=target))

    actors = {(a["owner"],a["id"]):a for m in world["maps"] for a in m["actors"]}
    aliases = {mid for mid,_ in actors}
    path = STORE/"reference/index.sqlite"
    check(digest(read(path))==json.loads(read(DOC/"port-archive.json"))["database"]["sha256"], "wrong db")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        ids = {file:i for file,i in db.execute("select path,id from files") if i in aliases}

    routes = defaultdict(list)
    def add(identity,action):
        if action not in routes[identity]:
            routes[identity].append(action)
    traversal = {}
    hasher = hashlib.sha256()
    with open_read(STORE/"properties/properties.jsonl.gz") as f, gzip.GzipFile(fileobj=f) as stream:
        for raw in stream:
            hasher.update(raw)
            if b"/AC_PC_QuestManager.uasset" in raw:
                manager = json.loads(raw)
                if manager["path"].endswith("/AC_PC_QuestManager.uasset"):
                    for obj in manager["objects"]:
                        if obj["class"]!="K2Node_CallFunction" or data(obj).get("FunctionReference",{}).get("MemberName")!="Server Update Objective":
                            continue
                        pins = {pin["name"]:pin.get("default","") for pin in obj.get("pins",[])}
                        if pins.get("Objective")=="NewEnumerator9" and pins.get("Amount")=="1":
                            for role in ("Traverse","Swim","Mounted"):
                                tag = "GameDevelopmentSuite.Adventure."+role
                                if pins.get("Target")=='(TagName="'+tag+'")':
                                    traversal[role] = key(tag)
            if not any(t in raw for t in (b'AC_GameplayTags_C',b'AC_CH_DialogueManager_NPC_C',b'AC_Actor_Identifier_C',b'Inventory Item')):
                continue
            r = json.loads(raw)
            mid = ids.get(r["path"])
            if not mid:
                continue
            for obj in r["objects"]:
                owner = obj["outer"]
                if obj["class"] not in ("AC_GameplayTags_C","AC_Actor_Identifier_C","AC_CH_DialogueManager_NPC_C"):
                    continue
                if (mid,owner) not in actors:
                    continue
                identity = f"{mid}/{owner}"
                d = data(obj)
                for tag in d.get("Gameplay Tags",{}).get("tags",[]) + [d.get("Actor ID",{}).get("tag","")]:
                    for q,i,kind in targets.get(key(tag),[]):
                        if kind in ("interact","deliver","action"):
                            add(identity,dict(quest=q,stage=i,kind=kind,tag=key(tag)))
                for link in d.get("Dialogues To Start",[]):
                    tag = link.get("DialogueToStart",{}).get("tag")
                    for action in options.get(tag,[]):
                        add(identity,action)
    check(hasher.hexdigest()==w["property_sha256"],"wrong stream")
    for (mid,actor),obj in actors.items():
        for t in obj["fields"].get("Inventory Item",{}).get("GameplayTags",{}).get("tags",[]):
            for q,i,kind in targets.get(key(t),[]):
                if kind=="collect":
                    add(f"{mid}/{actor}",dict(quest=q,stage=i,kind=kind,tag=key(t)))
    check(set(traversal)=={"Traverse","Swim","Mounted"},"traversal callbacks missing")
    return dict(schema="foreplay.hyper_routes/1",property_sha256=w["property_sha256"],routes=routes,traversal=traversal)


def report(raw):
    w,p,world,_ = load()
    actors = {f'{a["owner"]}/{a["id"]}' for m in world["maps"] for a in m["actors"]}
    r = json.loads(raw)
    check(r["schema"]=="foreplay.hyper_routes/1" and r["property_sha256"]==w["property_sha256"],"wrong inputs")
    check(r["routes"].keys()<=actors, "unbound actor")
    counts = Counter()
    for actions in r["routes"].values():
        for a in actions:
            stage = p["quests"][a["quest"]]["stages"][a["stage"]]
            check(a["kind"]=="start" or any((o["kind"],o["target"])==(a["kind"],a["tag"])
                  for o in stage["objectives"]), "unresolved route")
            counts[a["kind"]] += 1
    return dict(schema=r["schema"],property_sha256=r["property_sha256"],private_sha256=digest(raw),
                actors=len(r["routes"]),bindings=counts,traversal=len(r["traversal"]))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if not args.verify:
        check(not OUT.exists() and not RECEIPT.exists(),"refusing replacement")
        payload = json.dumps(build(),sort_keys=True,separators=(",",":")).encode()
        aggregate = report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(aggregate,sort_keys=True,indent=2)+"\n").encode(),0o644)
    aggregate = report(read(OUT))
    check(aggregate==json.loads(read(RECEIPT)),"report mismatch")
    print(aggregate)
