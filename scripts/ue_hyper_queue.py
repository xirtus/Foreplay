#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify mounted queue settings and management calls, offline and read-only."""
import gzip
import hashlib
import json
from collections import defaultdict

from ue_city_properties import require
from ue_hyper_items import PUBLIC, data, key, open_read
from ue_hyper_exhibit import verified_packages, objects


def verify_outputs(root, sha):
    """Check the original tag-to-row joins against the private runtime input."""
    with open_read(PUBLIC) as stream:
        receipt = json.load(stream)
    with open_read(root / "items.json") as stream:
        blob = stream.read()
    require(hashlib.sha256(blob).hexdigest() == receipt["private_sha256"], "stale inventory")
    catalog = json.loads(blob)
    with open_read(root / "properties/tables.json.gz") as stream:
        raw = gzip.decompress(stream.read())
    require(hashlib.sha256(raw).hexdigest() == catalog["tables_sha256"]
            and sha == catalog["property_sha256"], "mismatched item and property archives")
    tables = json.loads(raw)
    with open_read(root / "interactions.json") as stream:
        bindings = json.load(stream)
    supported = set(bindings["benches"].values()) | {bindings["portable"]}

    def rows(schema):
        table, = (t for t in tables if t["schema"] == schema)
        return {k: data(v) for k, v in table["rows"].items()}

    by_tag = defaultdict(set)
    items = rows("F_Item")
    for name, record in items.items():
        for tag in record["GenericAttributes"]["GameplayTag"]["tags"]:
            by_tag[tag.casefold()].add(key(name))
    recipes = rows("F_Crafting_Recipe")
    require({key(name) for name in recipes} == set(catalog["recipes"]), "recipe coverage")
    gaps, alternates = [], set()
    for name, recipe in recipes.items():
        row = catalog["recipes"][key(name)]
        output, = recipe["Output"]["Values"]
        tag = output["GameplayTag"]["tag"]
        candidates = by_tag[tag.casefold()]
        expected = None
        if candidates:
            if len(candidates) == 1:
                expected, = candidates
            else:
                require(key(name) in candidates, "ambiguous output")
                expected = key(name)
        else:
            gaps.append(name)
        require(row["output"]["tag"] == key(tag) and row["output"]["id"] == expected,
                "unverified output binding")
        stations = {key(v) for v in recipe.get("CraftingLocations", {}).get("tags", [])}
        require(stations == set(row["stations"]) and (not stations or stations & supported),
                "no compatible crafting location")
        if stations - supported:
            alternates.add(name)
    require(gaps == ["Sprinkler"] and not catalog["recipes"][key("Sprinkler")]["known"]
            and key("Sprinkler") not in catalog["items"], "review unresolved recipe")
    require(alternates == {"Cooked_Meat", "Wooden_Plank"}, "review station alternatives")
    return len(recipes), len(gaps), len(alternates)


def verify():
    owner, base, impl, slot, panel = (
        "CH_GDS-C", "AC_Crafting_Abstract", "AC_Crafting",
        "WBP_Crafting_QueueSlot", "WBP_Crafting_Queue_Panel")
    root, sha, files = verified_packages([owner, base, impl, slot, panel])

    def capacity(name, template):
        config, = [d["Crafting Queue Settings"] for o, d in objects(files[name]).values()
                   if o["name"] == template]
        return config["InventorySize"]

    require(capacity(owner, "AC_Crafting_GEN_VARIABLE") == 4
            and capacity(base, "Default__AC_Crafting_Abstract_C") == 6, "inventory sizes")
    graphs = {o["name"].strip(): i for i, (o, d) in objects(files[impl]).items()
              if o["class"] == "EdGraph"}
    require({"Queue Tick", "Process Crafting Queue Slot 0 And Initialize Timer",
             "Add Item To Crafting Queue", "Match Saved Timed Queue",
             "Remove Item Or Slot From Queue On Slot Index", "Remove All Items From Queue"}
            <= set(graphs), "queue operations")

    def calls(name, graph=None):
        return [d["FunctionReference"].get("MemberName") for o, d in objects(files[name]).values()
                if o["class"] == "K2Node_CallFunction" and d.get("FunctionReference")
                and (graph is None or o["outer"] == graphs[graph])]

    require("Start Crafting queue Timer" in calls(impl, "Process Crafting Queue Slot 0 And Initialize Timer")
            and "Remove Item Or Slot From Queue On Slot Index" in calls(impl, "Remove All Items From Queue")
            and "Get Required Items As Inventory Slots" in calls(impl, "Remove Item Or Slot From Queue On Slot Index")
            and calls(slot).count("Event: Remove Item From Queue") == 2
            and "Event: Remove All Items From Queue" in calls(panel), "queue calls")


    # Follow the actual delivery branch. On success the stack amount falls
    # by one. Either remove the empty head or update it, then restart work.
    nodes = objects(files[impl])

    def pin(index, name):
        found, = (v for v in nodes[index][0]["pins"] if v["name"].split("_")[0] == name)
        return found

    def targets(index, name):
        return {i for i, _ in pin(index, name)["links"]}

    require(nodes[452][0]["outer"] == graphs["Queue Tick"]
            and nodes[nodes[452][1]["BoundGraph"]][0]["name"] == "Try Add Crafted Items To Inventory"
            and nodes[956][1]["FunctionReference"]["MemberName"] == "Subtract_IntInt"
            and pin(956, "B")["default"] == "1" and not targets(956, "B")
            and targets(216, "Amount") == {956} and targets(956, "ReturnValue") == {745, 953}
            and targets(745, "OutputPin") == {746} and targets(746, "OutputPin") == {993}
            and targets(993, "Amount") == {746}
            and targets(607, "then") == {611} and targets(611, "Condition") == {953}
            and targets(611, "then") == {325} and targets(611, "else") == {993}
            and targets(993, "then") == {751} and targets(751, "OutputPin") == {750}
            and targets(325, "then") == {750} and targets(750, "OutputPin") == {271}
            and targets(271, "then") == {322} and targets(322, "then") == {319}
            and nodes[319][1]["FunctionReference"]["MemberName"] == "Event: Check And Start Crafting Queue",
            "queue delivery, decrement and restart")
    return verify_outputs(root, sha)


if __name__ == "__main__":
    count, gaps, alternatives = verify()
    print(f"Verified queue capacities, timer, cancellation, single-batch decrement and restart. "
          f"{count} recipes, {gaps} missing item, {alternatives} with fallback stations.")
