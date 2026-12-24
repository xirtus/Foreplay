"""Private Hyper mechanical overlay. Run after ue_hyper_items.py, or pass --verify."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from ue_hyper_items import STORE, DOC, PRIVATE, atomic, check, data, digest, key, open_read

OUT = STORE / "play.json"
RECEIPT = DOC / "play.json"
TASK = {"NewEnumerator0":"deliver","NewEnumerator2":"interact","NewEnumerator4":"collect",
        "NewEnumerator5":"craft","NewEnumerator9":"action","NewEnumerator15":"discover","EquipItem":"equip"}
ACTIONS = {"CraftOne":1, "Craft5":5, "Craft10":10, "CraftAll":"all", "CraftCustom":"custom"}


def levels(entries):
    return {key(i["RequiredSkilltoUse"]["tag"]):i["RequiredLeveltoUse"] for i in entries}


def quests(rows):
    result = {}
    for row in rows.values():
        info = row["QuestInfo"]
        req = info.get("QuestPrerequisites", {})
        needed = {}
        for cond in req.get("ExtraPrerequisites", []):
            check(cond["EventToTrigger"]["tag"] == "Event Triggers.Gameplay.Has Level Requirement", "unknown condition")
            value = cond["Value"]
            needed[key(value["GameplayTag"]["tag"])] = value["Value"]
        stages = []
        for stage in row["QuestStages"]:
            objectives = []
            for o in stage["StageObjectives"]:
                role = o.get("ObjectiveType", "NewEnumerator0").split("::")[-1]
                objectives.append(dict(kind=TASK[role], target=key(o["Target"]["tag"]),
                    source=key(o["Source"]["tag"]) if "Source" in o else None,
                    optional=o.get("IsOptional", False), amount=o.get("Amount", 0),
                    marker=o.get("ShowQuestMarker", False)))
            rewards = []
            for event in stage.get("EndOfStageEvents", []):
                v = event["Value"]
                action = event["EventToTrigger"]["tag"]
                if action == "Event Triggers.Gameplay.Add XP":
                    rewards.append(dict(kind="xp", id=key(v["GameplayTag"]["tag"]), amount=v["Float"]))
                elif action == "Event Triggers.Gameplay.Add Item":
                    rewards.append(dict(kind="item", id=key(v["Item"]["RowName"]), amount=v.get("Amount", 1)))
                else:
                    raise ValueError("unsupported stage event")
            stages.append(dict(objectives=objectives, rewards=rewards,
                               ordered_markers=stage.get("RevealMarkersInObjectiveOrder", False)))
        tag = key(info["QuestTag"]["tag"])
        check(tag not in result, "duplicate quest")
        result[tag] = dict(required=[key(v) for v in req.get("CompletedQuests", {}).get("tags", [])],
            levels=needed, recommended=levels(info.get("RecommendedLevels", [])),
            abandon=info.get("CanQuestBeAbandoned", False), stages=stages)
    return result


def blueprints(source_hash):
    h = hashlib.sha256()
    stations, actions, calls = {}, {}, Counter()
    with open_read(STORE/"properties/properties.jsonl.gz") as f, gzip.GzipFile(fileobj=f) as stream:
        for raw in stream:
            h.update(raw)
            if not any(t in raw for t in (b'AC_Crafting', b'BP_Inventory_Action_Craft', b'CraftingStations.')):
                continue
            row = json.loads(raw)
            stem = Path(row["path"]).stem
            if row["primary"] != "Blueprint":
                continue
            for o in row["objects"]:
                if o["class"] == "AC_Crafting_C":
                    loc = data(o).get("Crafting Location Type", {})
                    if isinstance(loc, dict) and loc.get("tag"):
                        stations.setdefault(key(loc["tag"]), []).append(key(row["path"]))
                if o["class"] != "K2Node_CallFunction":
                    continue
                fn = data(o).get("FunctionReference", {}).get("MemberName", "")
                if stem.startswith("BP_Inventory_Action_Craft") and fn == "Event: Craft Item By Action Type":
                    actions[key(row["path"])] = ACTIONS[stem.removeprefix("BP_Inventory_Action_")]
                if stem == "AC_Crafting" and fn:
                    outer = row["objects"][o["outer"]-1]
                    if outer["name"] in ("Get all recipes of crafting station", "Learn Recipe",
                                         "Recipe Unlockable", "Craft Item by Action Type", "Crafting Timer"):
                        calls[key(outer["name"]) + ":" + key(fn)] += 1
    check(h.hexdigest() == source_hash, "property stream changed")
    check(len(actions) == len(ACTIONS) and calls and stations, "incomplete action scan")
    return stations, actions, calls


def build(catalog, item_hash):
    with open_read(STORE/"properties/tables.json.gz") as f:
        raw = gzip.decompress(f.read())
    check(digest(raw) == catalog["tables_sha256"], "wrong tables")
    def rows(schema):
        table, = [r for r in tables if r["schema"] == schema]
        return {k:data(v) for k,v in table["rows"].items()}
    tables = json.loads(raw)
    items = {}
    for name, row in rows("F_Item").items():
        g, d = row["GenericAttributes"], row["DurabilityAttributes"]
        level = row["Level_Attributes"]
        learning = row.get("RecipeAttributes", {})
        teaching = None
        if learning.get("Thisitemisarecipetolearn"):
            teaching = key(learning["WhichItemtolearn"]["Item"]["RowName"])
        actions = [a["tag"] for a in g.get("ItemActions", [])]
        items[key(name)] = dict(categories=[key(c) for c in g.get("Categories", [])],
            equip="ItemAction.Equip" in actions, consume="ItemAction.Consume" in actions,
            sell=row.get("Sellable_Attributes", {}).get("IsSellable", True),
            learn=teaching if "ItemAction.Learn" in actions else None,
            levels=levels(level.get("Requiredskillsandlevelstouse", [])) if level.get("Hasarequiredskillleveltouse") else {},
            repair_at=[key(t) for t in d.get("Repairlocations", {}).get("tags", [])])
    stations, actions, calls = blueprints(catalog["property_sha256"])
    return dict(schema="foreplay.hyper_play/1", item_sha256=item_hash, items=items,
                quests=quests(rows("F_Quest")), benches=stations, actions=actions, calls=calls)


def report(raw, catalog, item_hash):
    p = json.loads(raw)
    check(p["item_sha256"] == item_hash and p["schema"] == "foreplay.hyper_play/1", "wrong overlay")
    check(p["items"].keys() == catalog["items"].keys(), "item join")
    learn = [v["learn"] for v in p["items"].values() if v["learn"]]
    check(all(k in catalog["items"] for k in learn), "unknown lesson")
    targets = {r["output"]["id"] for r in catalog["recipes"].values() if r["inputs"] and r["output"]["quantity"]}
    stations = Counter(k for r in catalog["recipes"].values() for k in r["stations"])
    q = list(p["quests"].values())
    stages = [s for x in q for s in x["stages"]]
    tasks = [o for s in stages for o in s["objectives"]]
    rewards = [r for s in stages for r in s["rewards"]]
    return dict(schema=p["schema"], item_sha256=item_hash, private_sha256=digest(raw),
        items=len(p["items"]), lessons=len(learn), lessons_with_output=sum(k in targets for k in learn),
        equipment_actions=sum(i["equip"] for i in p["items"].values()),
        consume_actions=sum(i["consume"] for i in p["items"].values()),
        station_types=len(stations), bench_types_observed=len(stations.keys() & p["benches"].keys()),
        station_links=sum(stations.values()), bench_links_observed=sum(stations[k] for k in p["benches"]),
        quantity_actions=len(p["actions"]), craft_call_sites=sum(p["calls"].values()),
        quests=len(q), stages=len(stages), prerequisites=sum(len(x["required"]) for x in q),
        required_skills=sum(len(x["levels"]) for x in q), objectives=Counter(o["kind"] for o in tasks),
        optional=sum(o["optional"] for o in tasks), implicit_counts=sum(not o["amount"] for o in tasks),
        events=Counter(r["kind"] for r in rewards))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with open_read(PRIVATE) as f, open_read(DOC/"items.json") as r:
        raw = f.read()
        ident = digest(raw)
        check(ident == json.load(r)["private_sha256"], "item hash mismatch")
        catalog = json.loads(raw)
    if not args.verify:
        check(not OUT.exists() and not RECEIPT.exists(), "existing overlay")
        payload = json.dumps(build(catalog, ident), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        receipt = report(payload, catalog, ident)
        atomic(OUT, payload, 0o600)
        atomic(RECEIPT, (json.dumps(receipt, sort_keys=True, indent=2)+"\n").encode(), 0o644)
    with open_read(OUT) as f, open_read(RECEIPT) as r:
        result = report(f.read(), catalog, ident)
        check(json.load(r) == result, "receipt mismatch")
        print(result)


if __name__ == "__main__":
    main()
