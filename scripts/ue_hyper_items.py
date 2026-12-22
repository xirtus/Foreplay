"""Derive private Hyper gameplay facts from the verified property stream.
Run without installation access: python3 -B scripts/ue_hyper_items.py [--verify]
No item display strings, paths, code, art, executable graphs or equipment
mechanics are emitted. Source row keys and gameplay tags are joined locally.
"""
from collections import Counter,defaultdict
from pathlib import Path
import gzip, hashlib, json, math, re
import argparse
from ue_city_code_index import ROOT, open_read, check, atomic
from ue_city_properties import values, schema_defaults

KEY="hyper-gamedev-suite"
STORE=ROOT/"port_mounts"/"port-archives"/KEY
DOC=ROOT/"docs"/"ports"/KEY
PRIVATE=STORE/"items.json"
PUBLIC=DOC/"items.json"
SCHEMA="foreplay.hyper_items/1"
SUFFIX=re.compile(r"_\d+_[a-fA-F0-9]{32}$")
STRUCTS={"F_Item","F_Crafting_Recipe","F_Inventory_Slot_Item","F_GameplayTag_Int_Value",
         "F_RowHandleToInt","F_SlotInfo_Trading_and_Loot_Details"}
DOMAINS=("inventory","crafting","equipment_manager","vendor","buildingsystem","loadoutmanager","farmingsystem")
# Restrict CDO evidence to item-related, scalar tuning. Never export UI or resource values.
FIELD=re.compile(r"inventory|stack|weight|craft|recipe|quantity|itemcount|slot|loot|price|vendor|durability|restock|storage|backpack|capacity|rarity|trade|container",re.I)
DENY=re.compile(r"secret|key|token|auth|password|credential|user|weapon|ammo|damage|attack|reload|fire|shoot",re.I)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def data(obj):
    if isinstance(obj,list):
        return [data(v) for v in obj]
    if isinstance(obj,dict) and "properties" in obj:
        return {SUFFIX.sub("",k):data(v) for k,v in values(obj).items()}
    return obj


def number(raw):
    if raw in ("True","False"):
        return raw=="True"
    return float(raw) if "." in raw else int(raw)


def key(s):
    """Opaque, case-insensitive identity for cross-reference without exposing a row label."""
    return digest(s.casefold().encode())[:24]


def collect():
    with open_read(DOC/"property-index.json") as f:
        meta=json.load(f)
    with open_read(STORE/"properties/tables.json.gz") as f:
        raw=gzip.decompress(f.read())
    check(digest(raw)==meta["tables_sha256"],"Table index changed")
    tables=json.loads(raw)
    check(len(tables)==meta["table_counts"]["tables"],"Table coverage")
    structures,cdos,domains={},{},Counter()
    hasher=hashlib.sha256()
    with open_read(STORE/"properties/properties.jsonl.gz") as f,gzip.GzipFile(fileobj=f) as stream:
        for raw in stream:
            hasher.update(raw)
            row=json.loads(raw)
            path=Path(row["path"])
            if path.stem in STRUCTS and row["primary"]=="UserDefinedStruct":
                obj,=[obj for obj in row["objects"] if "VariablesDescriptions" in values(obj)]
                check(path.stem not in structures,"Duplicate schema")
                structures[path.stem]=obj
            domain=next((d for d in DOMAINS if d in {p.casefold() for p in path.parts}),None)
            if domain:
                domains[domain]+=1
            for obj in row["objects"]:
                if not obj["name"].startswith("Default__"):
                    continue
                nums={}
                for field,value in values(obj).items():
                    k=SUFFIX.sub("",field)
                    if FIELD.search(k) and not DENY.search(k) and type(value) in (int,float,bool):
                        # FPackageIndex references also decode as integers.
                        scalar=any(t["name"]==field and t["type"] in
                              ("BoolProperty","IntProperty","DoubleProperty","FloatProperty","Int64Property")
                              for t in obj.get("properties",[]))
                        if scalar and math.isfinite(value):
                            nums[key(k)]=value
                if domain or nums:
                    cdos[key(row["path"]+"#"+str(obj["id"]))]={
                        "group":domain or "related","scalars":nums,
                        "field_count":len(obj.get("properties",[])),"tagged":obj["status"]=="tagged"}
    check(hasher.hexdigest()==meta["uncompressed_sha256"],"Property stream mismatch")
    check(set(structures)==STRUCTS,"Missing default schemas")
    defaults={name:{SUFFIX.sub("",k):v for k,(_,v) in schema_defaults(obj).items()
                    if type(v) in (bool,int,float)} for name,obj in structures.items()}
    owner={}
    for field in values(structures["F_Item"])["VariablesDescriptions"]:
        item=values(field)
        name=SUFFIX.sub("",item["VarName"])
        if name in ("GenericAttributes","StackableAttributes","DurabilityAttributes","Sellable_Attributes"):
            for k,v in re.findall(r"([A-Za-z]+)_\d+_[A-Fa-f0-9]{32}=(True|False|[0-9.]+)",item.get("DefaultValue","")):
                if k in ("Weight","Stackable","Maxstacksize","HasDurability","Isrepairable","MaxDurability","IsSellable"):
                    owner[k]=number(v)
    defaults["F_Item"]=owner
    return build(tables,defaults,cdos,domains,meta)


def build(tables,defaults,cdos,domains,meta):
    def rows(schema):
        table,=[t for t in tables if t["schema"]==schema]
        return {k:data(v) for k,v in table["rows"].items()}
    items=rows("F_Item")
    eq=rows("F_Equipment")
    base=defaults["F_Item"]
    slot=defaults["F_Inventory_Slot_Item"]["Amount"]
    recipe=defaults["F_Crafting_Recipe"]
    quantity=defaults["F_GameplayTag_Int_Value"]["Value"]
    build_amount=defaults["F_RowHandleToInt"]["Amount"]
    stock=defaults["F_SlotInfo_Trading_and_Loot_Details"]
    ids={n.casefold():key(n) for n in items}
    check(len(set(ids.values()))==len(items),"Ambiguous item keys")
    by_tag=defaultdict(set)
    stats=Counter()
    catalog={}
    def line(ref,amount):
        dest=ids.get(ref.casefold())
        stats["unresolved_row_handles"]+=dest is None
        return {"id":dest,"quantity":amount}
    def cost(r):
        return line(r.get("Item",{}).get("RowName",""),r.get("Amount",slot))
    for name,row in items.items():
        item_id=key(name)
        g=row["GenericAttributes"]
        tags=g["GameplayTag"]["tags"]
        for t in tags:
            by_tag[t.casefold()].add(item_id)
        stack=row.get("StackableAttributes",{})
        enabled=stack.get("Stackable",base["Stackable"])
        cap=stack.get("Maxstacksize",base["Maxstacksize"]) if enabled else 1
        d=row.get("DurabilityAttributes",{})
        trade=row.get("Sellable_Attributes",{})
        stats["inherited_weight"]+="Weight" not in g
        stats["inherited_stackable"]+="Stackable" not in stack
        stats["inherited_stack_limit"]+=enabled and "Maxstacksize" not in stack
        catalog[item_id]={"weight":g.get("Weight",base["Weight"]),"stack":cap,
            "tags":[key(t) for t in tags],"equipment":False,
            "actions":[key(a["tag"]) for a in g.get("ItemActions",[]) if a.get("tag")],
            "container_slots":row.get("ContainerAttributes",{}).get("InventorySize"),
            "consumable":"ConsumeAttributes" in row,
            "consume_outputs":[cost(x) for x in row.get("ConsumeAttributes",{}).get("ItemsToSpawn",[])],
            "durable":d.get("HasDurability",base["HasDurability"]),
            "decay":d.get("Decayamountperuse"),"repairable":d.get("Isrepairable",base["Isrepairable"]),
            "repair":[cost(x) for x in d.get("Itemsrequiredtorepair",[])],
            "trade":{side:cost(trade[field]) for side,field in (("buy","BaseBuyPrice"),("sell","BaseSellPrice")) if field in trade}}
    for name,row in eq.items():
        linked=row.get("Generic",{}).get("LinkedInventoryItem",{}).get("RowName","")
        check(key(name)==key(linked) and key(name) in catalog,"Unconfirmed equipment join")
        catalog[key(name)]["equipment"]=True
    recipes={}
    def resolve(tagged,owner=None):
        tag=tagged["GameplayTag"]["tag"]
        matches=by_tag.get(tag.casefold(),set())
        if len(matches)==1:
            item_id=next(iter(matches))
        elif owner is not None and owner in matches:
            stats["output_disambiguated_by_row"]+=1
            item_id=owner
        else:
            item_id=None
        return {"tag":key(tag),"id":item_id,"quantity":tagged.get("Value",quantity)}
    for name,row in rows("F_Crafting_Recipe").items():
        ident=key(name)
        inputs=[resolve(x) for x in row.get("RequiredItems",{}).get("Values",[])]
        output,=row["Output"]["Values"]
        reward=resolve(output,ident)
        xp=[{"tag":key(x["GameplayTag"]["tag"]),"value":x["Value"]} for x in row.get("XPtogivewhencrafted",{}).get("Values",[])]
        stats["inherited_seconds"]+="RequiredCraftingTime" not in row
        stats["inherited_output_quantity"]+="Value" not in output
        recipes[ident]={"tag":key(row["RecipeTag"]["tag"]),"inputs":inputs,"output":reward,"xp":xp,
            "stations":[key(s) for s in row.get("CraftingLocations",{}).get("tags",[])],
            "known":row.get("CraftingRecipeisknownbydefault",recipe["CraftingRecipeisknownbydefault"]),
            "seconds":row.get("RequiredCraftingTime",recipe["RequiredCraftingTime"]),
            "queue":row.get("MaxCraftingqueuestack",recipe["MaxCraftingqueuestack"])}
    check(len(recipes)==len(rows("F_Crafting_Recipe")),"Recipe keys collide")
    def list_rows(schema,prop):
        out={}
        for name,row in rows(schema).items():
            entries=[]
            for item in row.get(prop,[]):
                tuning=item.get("LootTableInfo",{})
                entries.append({"item":line(item.get("ItemRow",{}).get("RowName",""),1)["id"],
                    **{k:tuning.get(k,stock[k]) for k in ("MinimalAmounttorestock","MaximumAmounttorestock","MaximumStock","Chanceofspawinginvendorinventory")}})
            out[key(name)]=entries
        return out
    building={key(k):[line(x.get("RowHandle",{}).get("RowName",""),x.get("Amount",build_amount))
        for x in row.get("RequiredResourcestoBuild",[])] for k,row in rows("F_Buildable_Info").items()}
    return {"schema":SCHEMA,"tables_sha256":meta["tables_sha256"],"property_sha256":meta["uncompressed_sha256"],
            "items":catalog,"recipes":recipes,"equipment_rows":len(eq),"cdos":cdos,"domain_packages":domains,
            "building":building,"defaults":defaults,"stats":stats,
            "loot":list_rows("F_Loot","SpecificItemstoaddtolootlist"),
            "vendor":list_rows("F_Vendor_TradingDetails","DefaultForSaleListperitem")}


def report(raw):
    data=json.loads(raw)
    with open_read(DOC/"property-index.json") as f:
        source=json.load(f)
    check(data["schema"]==SCHEMA and data["tables_sha256"]==source["tables_sha256"]
          and data["property_sha256"]==source["uncompressed_sha256"],"Wrong source identity")
    items,recipes=data["items"],data["recipes"]
    metrics=Counter(items=len(items),recipes=len(recipes),cdos=len(data["cdos"]),
                    numeric_cdo_overrides=sum(len(c["scalars"]) for c in data["cdos"].values()),
                    untagged_cdos=sum(not c["tagged"] for c in data["cdos"].values()))
    for v in items.values():
        check(1<=v["stack"]<=100000 and v["weight"]>=0,"Invalid inventory bounds")
        metrics["equipment_links"]+=v["equipment"]
        metrics["stackable"]+=v["stack"]>1
        metrics["repair_lines"]+=len(v["repair"])
        metrics["trade_prices"]+=len(v["trade"])
        metrics["consumption_outputs"]+=len(v["consume_outputs"])
    check(metrics["equipment_links"]==data["equipment_rows"],"Incomplete equipment coverage")
    for r in recipes.values():
        check(r["seconds"]>0 and r["queue"]>0,"Invalid timings")
        metrics["ingredient_lines"]+=len(r["inputs"])
        metrics["station_refs"]+=len(r["stations"])
        metrics["xp_awards"]+=len(r["xp"])
        metrics["known_at_start"]+=r["known"]
        check(all(i["id"] in items and i["quantity"]>0 for i in r["inputs"]),"Invalid required item")
        if r["output"]["id"] not in items:
            metrics["missing_output_item"]+=1
        elif not r["inputs"] or r["output"]["quantity"]<=0:
            metrics["empty_or_zero_yield"]+=1
        else:
            metrics["positive_resolved_recipes"]+=1
    for k in ("building","vendor","loot"):
        metrics[k+"_rows"]=len(data[k])
        metrics[k+"_explicit_lines"]=sum(len(v) for v in data[k].values())
    return {"schema":SCHEMA,"private_sha256":digest(raw),"tables_sha256":data["tables_sha256"],
            "property_sha256":data["property_sha256"],"counts":metrics,"defaults_and_resolution":data["stats"],
            "domain_packages":data["domain_packages"],
            "scope":"Static row joins and numeric settings. Parent struct defaults precede nested defaults. CDO scope includes inventory-related scalar matches elsewhere. No item display data, models, graph execution, raw source or equipment behavior."}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    if not args.verify:
        check(not PRIVATE.exists() and not PUBLIC.exists(),"Refusing overwrite")
        raw=json.dumps(collect(),sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        receipt=report(raw)
        atomic(PRIVATE,raw,0o600)
        atomic(PUBLIC,(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode(),0o644)
    with open_read(PRIVATE) as f,open_read(PUBLIC) as p:
        receipt=report(f.read())
        check(receipt==json.load(p),"Receipt mismatch")
    print(json.dumps(receipt["counts"],sort_keys=True))


if __name__=="__main__":
    main()
