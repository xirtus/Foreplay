#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify AC_CH_Vendor's single-item price graph from the local property index.
Only numeric terms and the source revision are added to the private mount.
"""
import argparse
import gzip
import hashlib
import json
import sqlite3
from contextlib import closing

from ue_city_properties import destinations, require
from ue_hyper_items import data
from ue_hyper_ping import constant, member, pin
from ue_motion_mount import write


def load():
    folder, receipt = destinations("hyper-gamedev-suite")
    metadata = json.loads(receipt.read_text())
    db = (folder.parent / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(db, uri=True)) as con:
        paths = dict(con.execute("SELECT path,id FROM files WHERE id IN (1950,9439) "
                                 "OR id BETWEEN 9413 AND 9427"))
    rows = {}
    digest = hashlib.sha256()
    with gzip.open(folder / "properties.jsonl.gz") as stream:
        for line in stream:
            digest.update(line)
            path = line[:500].split(b'"')[3].decode() if line.startswith(b'{"path":"') else ''
            if path in paths:
                rows[paths[path]] = {o["id"]: o for o in json.loads(line)["objects"]}
    require(digest.hexdigest() == metadata["uncompressed_sha256"] and len(rows) == 17, "source")
    with gzip.open(folder / "tables.json.gz") as stream:
        tables = stream.read()
    require(hashlib.sha256(tables).hexdigest() == metadata["tables_sha256"], "items")
    rarities = [data(r)["GenericAttributes"]["Rarity"]["tag"]
                for t in json.loads(tables) if t["schema"] == "F_Item" for r in t["rows"].values()]
    require(rarities == ["None"] * 243, "new rarity assignments")
    return rows, digest.hexdigest(), folder.parent / "market.json"


def extract(rows, digest):
    graph = rows[9413]
    defaults = data(graph[1])
    require(graph[1]["name"] == "Default__AC_CH_Vendor_C", "class default")
    for package, objects in rows.items():
        if package != 9413:
            component, = (o for o in objects.values() if o["class"] == "AC_CH_Vendor_C")
            require(not {"Player Buy Multiplier", "Player Sell Multiplier"} & data(component).keys(),
                    "per-actor override")

    def source(index, name, target, output="ReturnValue"):
        (actual, linked), = pin(graph[index], name)["links"]
        require(actual == target and any(p["id"] == linked and p["name"].startswith(output)
                                         for p in graph[target]["pins"]), "price connection")

    function = "Calculate Sell Cost Of Single Item"
    for index, name in {274: function, 137: "Round", 136: "Conv_IntToDouble",
                        478: "Multiply_DoubleDouble", 480: "Multiply_DoubleDouble",
                        479: "EqualEqual_GameplayTag", 548: "Inventory Type",
                        481: "Divide_DoubleDouble", 216: "FMax",
                        544: "Player Sell Multiplier", 547: "Player Buy Multiplier"}.items():
        require(member(graph[index]) == name, name)
    callers = [o for o in graph.values()
               if o["class"] == "K2Node_CallFunction" and member(o) == function]
    require(len(callers) == 4 and all(pin(o, "Rounded Cost")["links"]
                                     and not pin(o, "Cost")["links"] for o in callers), "rounding")
    source(274, "Rounded Cost", 137)
    source(137, "A", 478)
    source(478, "A", 136)
    source(136, "InInt", 118, "Amount_")
    source(118, next(p["name"] for p in graph[118]["pins"]
                     if p["name"].startswith("F_Inventory_Slot_Item")), 504)
    source(478, "B", 480)
    source(480, "A", 505)
    source(480, "B", 506)
    source(504, "Option 0", 117, "BaseSellPrice_")
    source(504, "Option 1", 117, "BaseBuyPrice_")
    source(505, "Option 0", 544, "Player Sell Multiplier")
    source(505, "Option 1", 547, "Player Buy Multiplier")
    for select in (504, 505):
        source(select, "Index", 306, "OutputPin")
    source(306, "InputPin", 479)
    source(479, "A", 548, "Inventory Type")
    require(pin(graph[479], "B")["default"] == '(TagName="InventoryTypes.Vendor")'
            and not pin(graph[479], "B")["links"], "inventory type")
    source(506, "Index", 307, "OutputPin")
    source(307, "InputPin", 120, "HasDurability_")
    require(constant(graph[506], "Option 0") == 1, "intact")
    source(506, "Option 1", 216)
    source(216, "A", 481)
    source(481, "A", 122, "CurrentDurability_")
    source(481, "B", 120, "MaxDurability_")
    return dict(version=1, property_sha256=digest, buy=defaults["Player Buy Multiplier"],
                sell=defaults["Player Sell Multiplier"], floor=constant(graph[216], "B"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="check the installed private rules")
    args = parser.parse_args()
    rows, digest, output = load()
    terms = extract(rows, digest)
    require((terms["buy"], terms["sell"], terms["floor"]) == (1.5, .75, .05), "rates")
    payload = json.dumps(terms, separators=(",", ":"), allow_nan=False).encode()
    if args.verify:
        require(output.read_bytes() == payload, "installed merchant policy differs")
    else:
        write(output, payload)
    print("4 rounded-cost calls, 16 inheriting components, 243 unspecified rarities", terms)
