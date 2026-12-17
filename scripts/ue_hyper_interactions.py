"""Connect placed Hyper level actors to the local gameplay overlay, offline."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
from ue_hyper_items import STORE, DOC, atomic, check, data, digest, key, open_read
from ue_city_properties import values

OUT = STORE / "interactions.json"
RECEIPT = DOC / "interactions.json"


def read(path):
    with open_read(path) as f:
        return f.read()


def load():
    result = {}
    for name in ("items", "play"):
        raw = read(STORE / (name+".json"))
        check(digest(raw) == json.loads(read(DOC / (name+".json")))["private_sha256"], "wrong gameplay identity")
        result[name] = json.loads(raw)
    raw = read(STORE / "scene/world.json")
    world = json.loads(raw)
    check(digest(raw) == json.loads(read(DOC/"world-index.json"))["world_sha256"], "wrong world hash")
    check(world["property_sha256"] == result["items"]["property_sha256"], "wrong world version")
    return result["items"], result["play"], world, actor_digest(world)


def actor_digest(world):
    """Only placement identities used by these joins. World receipt covers all geometry."""
    rows = []
    for m in world["maps"]:
        for a in m["actors"]:
            fields = a["fields"]
            rows.append((m["id"], a["owner"], a["id"], a["class"], a["pickup"],
                         fields.get("Area Tag"), fields.get("Quest Tag")))
    return digest(json.dumps(sorted(rows), sort_keys=True, separators=(",", ":")).encode())


def build(w, p, world, world_hash):
    raw = gzip.decompress(read(STORE / "properties/tables.json.gz"))
    check(digest(raw) == w["tables_sha256"], "wrong tables")
    tables = json.loads(raw)
    def rows(schema):
        table, = [r for r in tables if r["schema"] == schema]
        return {k:data(v) for k,v in table["rows"].items()}

    vendors, benches = {}, {}
    category_default = None
    h = hashlib.sha256()
    with open_read(STORE/"properties/properties.jsonl.gz") as f, gzip.GzipFile(fileobj=f) as stream:
        for raw in stream:
            h.update(raw)
            if b"F_Vendor_Sell_Categories_Details.uasset" in raw and b"VariablesDescriptions" in raw:
                for obj in json.loads(raw)["objects"]:
                    for var in values(obj).get("VariablesDescriptions", []):
                        if "Categorytoinclude" in values(var)["VarName"]:
                            category_default = "E_Item_Categories::" + values(var)["DefaultValue"]
            if b'AC_CH_Vendor_C' not in raw and b'AC_Crafting_C' not in raw:
                continue
            row = json.loads(raw)
            if row["primary"] != "Blueprint":
                continue
            cls = Path(row["path"]).stem+"_C"
            for obj in row["objects"]:
                if obj["class"] == "AC_Crafting_C":
                    tag = data(obj).get("Crafting Location Type", {}).get("tag")
                    if tag and key(row["path"]) in p["benches"].get(key(tag), []):
                        benches[cls] = key(tag)
                if obj["class"] == "AC_CH_Vendor_C":
                    name = data(obj).get("Trade List", {}).get("RowName")
                    if name:
                        check(key(name) in w["vendor"], "unknown trade list")
                        vendors[cls] = key(name)
    check(h.hexdigest() == w["property_sha256"], "wrong property stream")
    stock = {}
    for name, row in rows("F_Vendor_TradingDetails").items():
        ban = {key(c) for c in row.get("DontSellfromthesecatagories", [])}
        includes = {}
        for group in row.get("SellEverythinginthefollowingcategories", []):
            cat = key(group.get("Categorytoinclude", category_default))
            tuning = group.get("TradingDetailsettingsforcategory", {})
            amount = tuning.get("MinimalAmounttorestock", w["defaults"]["F_SlotInfo_Trading_and_Loot_Details"]["MinimalAmounttorestock"])
            for item, policy in p["items"].items():
                if policy["sell"] and cat in policy["categories"] and not ban.intersection(policy["categories"]):
                    includes.setdefault(item, amount)
        for entry in w["vendor"][key(name)]:
            includes[entry["item"]] = entry["MinimalAmounttorestock"]
        stock[key(name)] = includes

    types = {}
    for level in world["maps"]:
        for a in level["actors"]:
            fields = a["fields"]
            if "Area Tag" in fields or "Quest Tag" in fields:
                code = "Area Tag" if "Area Tag" in fields else "Quest Tag"
                tag = fields[code]["tag"]
                types[tag] = key(tag)
    targets = {o["target"] for q in p["quests"].values() for s in q["stages"] for o in s["objectives"]}
    # Retain only aliases for actual quest targets matching explicit or parent item tags.
    tags, labels = {}, {}
    for name, item in rows("F_Item").items():
        labels[key(name)] = name
        found = set()
        for tag in item["GenericAttributes"]["GameplayTag"]["tags"]:
            parts = tag.split(".")
            found.update(key(".".join(parts[:i+1])) for i in range(len(parts)))
        tags[key(name)] = sorted(found & targets)
    return dict(schema="foreplay.hyper_interactions/1", actor_sha256=world_hash,
                benches=benches, vendors=vendors, stock=stock, triggers=types, tags=tags,
                labels=labels, portable=key("InventoryTypes.Player"))


def report(raw, w, p, world, world_hash):
    result = json.loads(raw)
    check(result["schema"] == "foreplay.hyper_interactions/1" and result["actor_sha256"] == world_hash,
          "world mismatch")
    check(result["labels"].keys() == result["tags"].keys() == w["items"].keys(), "item coverage")
    stock = result["stock"]
    check(stock.keys() == w["vendor"].keys() and all(k in w["items"] and 0 < v <= 10000
          for items in stock.values() for k,v in items.items()), "stock mismatch")
    objectives = {o["target"] for q in p["quests"].values() for s in q["stages"] for o in s["objectives"]}
    counts = Counter()
    for level in world["maps"]:
        for actor in level["actors"]:
            if actor["pickup"]:
                counts["pickup" if actor["pickup"]["id"] in w["items"] else "missing_item"] += 1
            counts["vendor"] += actor["class"] in result["vendors"]
            counts["bench"] += actor["class"] in result["benches"]
            for keyfield, bucket, known in (("Area Tag","discover",objectives),("Quest Tag","quest",p["quests"])):
                if keyfield in actor["fields"]:
                    tag = result["triggers"][actor["fields"][keyfield]["tag"]]
                    counts[bucket if tag in known else "unknown_tag"] += 1
    return dict(schema=result["schema"], actor_sha256=world_hash, private_sha256=digest(raw),
                actors=counts, category_and_direct_stock=sum(map(len,stock.values())),
                bench_classes=len(result["benches"]), vendor_classes=len(result["vendors"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--rebind", action="store_true",
                      help="advance only the world identity after rebuilding identical gameplay joins")
    args = parser.parse_args()
    inputs = load()
    if not args.verify:
        if not args.rebind:
            check(not OUT.exists() and not RECEIPT.exists(), "existing overlay")
        payload = json.dumps(build(*inputs), sort_keys=True, separators=(",", ":")).encode()
        receipt = report(payload, *inputs)
        public = (json.dumps(receipt, sort_keys=True, indent=2)+"\n").encode()
        if args.rebind:
            original = read(OUT)
            old = json.loads(original)
            previous = read(RECEIPT)
            check(digest(original) == json.loads(previous)["private_sha256"], "previous mount changed")
            stamp = old.get("actor_sha256") or old.pop("world_sha256")
            check(stamp != inputs[-1] and len(stamp) == 64 and stamp.isalnum(), "invalid old identity")
            old["actor_sha256"] = inputs[-1]
            check(json.loads(payload) == old, "bindings changed, review new mount before replacing")
            for path, before, after, mode in ((OUT,original,payload,0o600),(RECEIPT,previous,public,0o644)):
                atomic(STORE / ("interactions-" + stamp + "-" + path.parent.name + ".bak." + str(mode)),
                       before, 0o600)
                pending = path.with_suffix(".pending")
                atomic(pending, after, mode)
                os.replace(pending, path)
        else:
            atomic(OUT, payload, 0o600)
            atomic(RECEIPT, public, 0o644)
    result = report(read(OUT), *inputs)
    check(result == json.loads(read(RECEIPT)), "receipt mismatch")
    print(result)


if __name__ == "__main__":
    main()
