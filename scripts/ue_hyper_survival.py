"""Offline numeric survival, item effects, icon IDs and storage policies."""
import argparse
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
from ue_hyper_interactions import load, read
from ue_hyper_items import STORE, DOC, atomic, check, data, digest, key, open_read

OUT = STORE / "survival.json"
RECEIPT = DOC / "survival.json"
METERS = ("Health", "Stamina", "Mana", "Energy", "Oxygen", "Food", "Hydration", "Shield")
# Quality links are Foreplay policy. Child actors have class/tier but no explicit row assignment.
TIERS = {"Generic":"Generic_Loot", "Medium_Quality":"MediumLoot", "High_Quality":"HighQualityLoot"}


def leaf(tag):
    return tag.rsplit(".", 1)[-1]


def build():
    w, play, _, _ = load()
    raw = gzip.decompress(read(STORE/"properties/tables.json.gz"))
    check(digest(raw) == w["tables_sha256"], "wrong tables")
    tables = json.loads(raw)
    def rows(name):
        tab, = [r for r in tables if r["schema"] == name and r["rows"]]
        return {n:data(row) for n,row in tab["rows"].items()}

    hashed = hashlib.sha256()
    capacities = {}
    defaults = {}
    removed = []
    with open_read(STORE/"properties/properties.jsonl.gz") as f, gzip.GzipFile(fileobj=f) as stream:
        for raw in stream:
            hashed.update(raw)
            if b"BP_InteractionPad_Attributes_Activate_Effect_C" in raw and b"Remove?" in raw:
                pkg = json.loads(raw)
                for obj in pkg["objects"]:
                    if obj["class"]=="BP_InteractionPad_Attributes_Activate_Effect_C" and data(obj).get("Remove?") is True:
                        removed.append((pkg["path"], obj["id"]))
            if not any(s in raw for s in (b"Inventory_Container_Settings.uasset", b"Storage_Chest_",
                       b"AC_CH_Attribute_Manager_Base.uasset", b"AC_CH_Attribute_Manager.uasset",
                       b"BP_InteractionPad_Attributes_Consume.uasset")):
                continue
            r = json.loads(raw)
            stem = Path(r["path"]).stem
            for obj in r["objects"]:
                if stem == "F_Inventory_Container_Settings" and obj["class"]=="UserDefinedStructEditorData":
                    from ue_city_properties import schema_defaults
                    for name,(_,v) in schema_defaults(obj).items():
                        if name.startswith("InventorySize_"):
                            defaults["capacity"] = v
                if stem.startswith("BP_Interact_Location_Child_Storage_Chest_") and obj["class"]=="AC_Inventory_C":
                    capacities[stem+"_C"] = data(obj)["Inventories To Create"][0].get("InventorySize")
                if obj["class"] != stem+"_C":
                    continue
                if stem in ("AC_CH_Attribute_Manager_Base", "AC_CH_Attribute_Manager"):
                    defaults[stem] = data(obj)
                if stem == "BP_InteractionPad_Attributes_Consume":
                    defaults["pad"] = data(obj)["which attribute"]
    check(hashed.hexdigest() == w["property_sha256"], "wrong property stream")
    capacity = defaults["capacity"]
    capacities = {k:v or capacity for k,v in capacities.items()}
    base = defaults["AC_CH_Attribute_Manager_Base"]
    manager = defaults["AC_CH_Attribute_Manager"]
    attr = {leaf(r["GameplayTag"]["tag"]):r.get("Attribute",{}).get("Base",0) for r in base["Persistent Attributes"]}
    start = {leaf(r["GameplayTag"]["tag"]):r.get("Value",0) for r in base["Non-Persistent Attributes"]}
    thresholds = {leaf(k["tag"]):v for k,v in base["Attribute Low Range Threshold"]}
    def conditions(field):
        return {leaf(k["tag"]):v["tag"] for k,v in manager[field]}
    low, zero = conditions("Attribute Low Range State Effect"), conditions("Attribute Zero State Effect")
    meters = {}
    for k in METERS:
        maximum = attr["Maximum "+k]
        meters[k] = dict(maximum=maximum, initial=start.get(k,maximum), low=low.get(k), zero=zero.get(k),
                         threshold=thresholds.get(k,0), drain=attr.get(k+" Consumption Rate",0),
                         regen=attr.get(k+" Regeneration Rate",0))
    effects = {}
    for row in rows("F_State_Effects").values():
        attrs = row.get("AssignedAttributes",{}).get("PersistentAttributes",{}).get("Attributes",[])
        added = {leaf(v["GameplayTag"]["tag"]):v.get("Attribute",{}).get("Added",0) for v in attrs}
        pulses = []
        for field,sign in (("Damage",-1),("Heal",1)):
            if row.get("ApplyInterval"+field+"?"):
                pulses.append([row["Interval"+field+"Interval"],sign*row["Interval"+field]])
        rates = {k:[added.get(k+" Consumption Rate",0),added.get(k+" Regeneration Rate",0)] for k in meters}
        effects[row["EffectState"]["tag"]] = dict(
            duration=row.get("Duration",0) if row.get("Istemporary?") else 0,
            pulses=pulses, cancels=row.get("Onactivatedremovetheseeffects",{}).get("tags",[]),
            successor=row.get("Onremovedactivatetheseeffects",{}).get("tags",[]),
            speed=added.get("Movement Speed Multiplier",1),
            rates={k:v for k,v in rates.items() if any(v)})
    db = STORE/"reference/index.sqlite"
    check(digest(read(db))==json.loads(read(DOC/"port-archive.json"))["database"]["sha256"], "wrong db")
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)) as con:
        files = dict(con.execute("select path,id from files"))
        remove_nodes = [f"{files[path]}/{obj}" for path,obj in removed]
        textures = {path.lower():i for i,path in con.execute("select id,package from files where class='Texture2D'")}
    icons, use = {}, {}
    for name, item in rows("F_Item").items():
        icon = item["GenericAttributes"].get("Icon",[""])[0].lower()
        if icon in textures:
            icons[key(name)] = textures[icon]
        if not play["items"][key(name)]["consume"]:
            continue
        a = item.get("AssignedAttributes",{})
        change = {leaf(v["GameplayTag"]["tag"]):v.get("Value",0) for v in
                  a.get("Non-PersistentAttributes",{}).get("Values",[])}
        use[key(name)] = dict(change=change, start=a.get("StateEffectsToAdd",{}).get("tags",[]),
                              end=a.get("StateEffectsToRemove",{}).get("tags",[]))
    loot = {}
    tuning = w["defaults"]["F_SlotInfo_Trading_and_Loot_Details"]
    def rule(overrides):
        cfg = {**tuning,**overrides}
        return [cfg["MinimalAmounttorestock"],min(cfg["MaximumAmounttorestock"],cfg["MaximumStock"]),
                cfg["Chanceofspawinginvendorinventory"]]
    for tier,name in TIERS.items():
        row = rows("F_Loot")[name]
        ban = {key(c) for c in row.get("Dontincludethesecategories",[])}
        entries = {}
        for group in row.get("Categoriestoautomaticlyincludeinthelootlist",[]):
            cat = key(group["Categorytoinclude"])
            for item,p in play["items"].items():
                if cat in p["categories"] and not ban.intersection(p["categories"]):
                    entries.setdefault(item, rule(group.get("TradingDetailsettingsforcategory",{})))
        for direct in row.get("SpecificItemstoaddtolootlist",[]):
            entries[key(direct["ItemRow"]["RowName"])] = rule(direct.get("LootTableInfo",{}))
        loot["BP_Interact_Location_Child_Loot_Chest_"+tier+"_C"] = entries
    return dict(schema="foreplay.hyper_survival/1", property_sha256=w["property_sha256"], icons=icons,
                remove=sorted(remove_nodes), capacity=capacity, weight=attr["Maximum Inventory Weight"], chests=capacities, loot=loot,
                meters=meters, effects=effects, items=use, pad_default=defaults["pad"])


def report(raw):
    x = json.loads(raw)
    w, _, _, _ = load()
    check(x["schema"]=="foreplay.hyper_survival/1" and w["property_sha256"]==x["property_sha256"], "identity")
    check(set(x["meters"])==set(METERS) and x["icons"] and len(x["chests"])==3, "missing gameplay")
    check(all(k in w["items"] and 0<lo<=hi and 0<=prob<=1 for rows in x["loot"].values()
              for k,(lo,hi,prob) in rows.items()), "bad loot")
    return dict(schema=x["schema"], private_sha256=digest(raw), property_sha256=x["property_sha256"],
                icons=len(x["icons"]), meters=len(x["meters"]), effects=len(x["effects"]),
                consumables=len(x["items"]), changes=sum(len(i["change"]) for i in x["items"].values()),
                remove_pads=len(x["remove"]), storage_classes=len(x["chests"]), loot_classes=len(x["loot"]),
                loot_candidates=sum(map(len,x["loot"].values())),
                pulses=sum(len(v["pulses"]) for v in x["effects"].values()))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if not args.verify:
        check(not OUT.exists() and not RECEIPT.exists(), "refusing replacement")
        payload = json.dumps(build(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        aggregate = report(payload)
        atomic(OUT,payload,0o600)
        atomic(RECEIPT,(json.dumps(aggregate,sort_keys=True,indent=2)+"\n").encode(),0o644)
    aggregate = report(read(OUT))
    check(aggregate==json.loads(read(RECEIPT)), "report mismatch")
    print(aggregate)
