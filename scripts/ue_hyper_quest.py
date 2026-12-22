#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check the specific editor connections behind Foreplay's local objective counters.

Extraction requires an assembled project. --verify reads only the private
declarative tag list, archived properties and public structural receipts.
Neither mode executes the graph or loads engine code.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from ue_city_inventory import project_files
from ue_city_properties import destinations, graph, guard_outputs, require, sidecar, values

VAULT, INDEX = destinations("hyper-gamedev-suite")
RECEIPT = INDEX.with_name("quest-evidence.json")
CONFIG = "quest-tags.json.gz"
ASSET = "Content/Hyper/QuestManager/Blueprints/AC_PC_QuestManager.uasset"


def capture(root):
    guard_outputs(root, VAULT, RECEIPT)
    require((root / ASSET).is_file(), "project_root")
    tags, removed, aliases = set(), set(), set()
    for path in project_files(root):
        if path.suffix.lower() != ".ini" or "Config" not in path.relative_to(root).parts:
            continue
        data = path.read_bytes()
        codec = "utf-16" if data.startswith(b"\xff\xfe") else "utf-8-sig"
        for line in data.decode(codec, errors="replace").splitlines():
            tag = re.match(r'^\s*([+\-]?)GameplayTagList=\(Tag="([^"]+)"', line)
            if tag:
                (removed if tag[1] == "-" else tags).add(tag[2])
            alias = re.match(r'^\s*\+?GameplayTagRedirects=\(OldTagName="([^"]+)",NewTagName="([^"]+)"', line)
            if alias:
                aliases.add((alias[1], alias[2]))
    require(tags and aliases, "tag_directives")
    return {"tags": sorted(tags - removed), "redirects": sorted(aliases)}


def tags_report(data):
    def key(tag):
        require(all(p and p == p.strip() for p in tag.split(".")), "malformed_tag")
        return tag.translate(str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz"))

    registered = set()
    for name in data["tags"]:
        parts = key(name).split(".")
        registered.update(".".join(parts[:i+1]) for i in range(len(parts)))
    redirects = {}
    for old, new in data["redirects"]:
        source, target = key(old), key(new)
        require(source not in registered and redirects.setdefault(source, target) == target, "redirect_conflict")
    misses = []
    for name in redirects:
        seen = set()
        target = name
        while target in redirects:
            require(target not in seen, "redirect_cycle")
            seen.add(target)
            target = redirects[target]
        if target not in registered:
            misses.append(hashlib.sha256(target.encode()).hexdigest())
    return {"config_names": len(data["tags"]), "with_implicit_parents": len(registered),
            "redirects": len(redirects), "resolved": len(redirects)-len(misses),
            "missing_destinations": len(misses), "missing_destination_sha256": sorted(misses)}


def member(node):
    fields = values(node)
    for key in ("FunctionReference", "EventReference", "DelegateReference", "VariableReference"):
        symbol = values(fields.get(key, {})).get("MemberName")
        if symbol:
            return symbol
    return fields.get("CustomFunctionName", node["class"])


def evidence(row):
    nodes = {o["id"]: o for o in row["objects"]}
    pins = {(i, p["id"]): p for i, o in nodes.items() for p in o.get("pins", ())}
    links = graph(row["objects"])["pin_links"]
    require(links == row["pin_links"], "reciprocity")
    require(sum(len(p["links"]) for p in pins.values()) == 2*len(links), "unpaired_pin")
    witnesses = set()

    def endpoint(node, guid):
        pin = pins[node, guid]
        field = re.sub(r"_\d+_[0-9A-Fa-f]{32}$", "", pin["name"])
        return member(nodes[node]), field

    def edge(scope, sender, output, receiver, slot):
        pairs = []
        for a, x, b, y in links:
            outer = nodes[a]["outer"]
            if outer != nodes[b]["outer"] or nodes[outer]["name"] != scope:
                continue
            if endpoint(a, x) == (sender, output) and endpoint(b, y) == (receiver, slot):
                pairs.append((a, x, b, y))
        require(len(pairs) == 1, "missing_or_ambiguous_quest_edge")
        a, x, b, y = pairs[0]
        witnesses.add(tuple(pairs[0]))
        return a, b

    def default(node, slot, value):
        target, = [p for p in nodes[node]["pins"] if p["name"] == slot]
        require(not target["links"] and target["default"] == value, "changed_default")

    actor, item = "Update Objective From Actor", "Update Objective From Item"
    update = "Server Update Objectives Multi Target"
    gate = "K2Node_IfThenElse"
    _, found = edge(actor, "Try Get Gameplay Tag Component From Actor", "Found", gate, "Condition")
    branch, up = edge(actor, gate, "then", update, "execute")
    require(found == branch and up == edge(actor, "Get Gameplay Tag Container", "Container", update, "Targets")[1], "actor_path")
    default(up, "Amount", "1")
    combine = "Combine Gameplay Tag Containers"
    a = edge(item, "K2Node_BreakStruct", "GameplayTag", combine, "Container 1")[1]
    b = edge(item, "K2Node_BreakStruct", "GameplayTags", combine, "Container 2")[1]
    c, up = edge(item, combine, "Output", update, "Targets")
    slot = edge(item, "K2Node_MacroInstance", "Row Found", update, "execute")[1]
    knot = edge(item, "K2Node_BreakStruct", "Amount", "K2Node_Knot", "InputPin")[1]
    require(a == b == c and slot == up and edge(item, "K2Node_Knot", "OutputPin", update, "Amount") == (knot, up), "item_path")

    match = "Check Target (and Source)"
    tag = edge(match, "Target", "Target", "HasTag", "TagContainer")[1]
    default(tag, "bExactMatch", "false")
    exact = edge(match, "Source", "Source", "EqualEqual_GameplayTag", "B")[1]
    lhs, both = edge(match, "HasTag", "ReturnValue", "BooleanAND", "A")
    rhs, joined = edge(match, "EqualEqual_GameplayTag", "ReturnValue", "BooleanAND", "B")
    require(tag == lhs and exact == rhs and both == joined, "source_target")
    branches = [edge(match, "K2Node_EnumEquality", "ReturnValue", "BooleanOR", k) for k in ("A", "B")]
    require(branches[0][0] != branches[1][0] and branches[0][1] == branches[1][1], "two_kinds")
    choice = edge(match, "BooleanOR", "ReturnValue", gate, "Condition")[1]
    strict = edge(match, "BooleanAND", "ReturnValue", gate, "Condition")[1]
    loose = edge(match, "HasTag", "ReturnValue", gate, "Condition")[1]
    require(edge(match, gate, "then", gate, "execute") == (choice, strict)
            and edge(match, gate, "else", gate, "execute") == (choice, loose), "conditional_source")

    progress = "Update Objective Progress"
    add = edge(progress, "K2Node_GetArrayItem", "Output", "Add_IntInt", "A")[1]
    require(add == edge(progress, "Amount", "Amount", "Add_IntInt", "B")[1]
            == edge(progress, "Add_IntInt", "ReturnValue", "K2Node_VariableSetRef", "Value")[0], "progress_sum")
    for action in ("AbilityLearned", "AbilityUsed", "TraversalStarted"):
        edge("Objective Listeners", "OnObjective"+action, "then", "Server Update Objective", "execute")
    return {"typed_pins": len(pins), "reciprocal_edges": len(links), "witness_edges": len(witnesses),
            "actor_component_found_branch": True, "actor_units": 1,
            "item_row_found_branch": True, "item_tag_inputs": 2, "item_forwards_stack_amount": True,
            "hierarchical_target": True, "exact_source_objective_kinds": 2,
            "integer_progress_addition": True, "ability_and_traversal_callbacks": 3}


def check(root=None):
    if root:
        sidecar(VAULT, CONFIG, capture(root))
    tags = gzip.decompress((VAULT / CONFIG).read_bytes())
    digest = hashlib.sha256()
    selected = []
    with gzip.open(VAULT / "properties.jsonl.gz") as stream:
        for line in stream:
            digest.update(line)
            if ASSET.encode() in line:
                obj = json.loads(line)
                if obj["path"] == ASSET:
                    selected.append(obj)
    require(digest.hexdigest() == json.loads(INDEX.read_text())["uncompressed_sha256"], "property_digest")
    require(len(selected) == 1, "quest_record")
    report = {"schema": "foreplay.quest-evidence/1", "property_sha256": digest.hexdigest(),
              "tag_data_sha256": hashlib.sha256(tags).hexdigest(), "config": tags_report(json.loads(tags)),
              "quest_graph": evidence(selected[0]),
              "limits": ["Static paired editor pins and default literals only.",
                         "Tag names are the union of local config lists less explicit removals. "
                         "Missing redirects may be provided by runtime modules.",
                         "Goal caps, event routing and stage gating are local Foreplay policy. "
                         "Network replication and full Blueprint execution are outside this study."]}
    if root:
        with tempfile.NamedTemporaryFile(mode="w", dir=RECEIPT.parent, delete=False) as out:
            json.dump(report, out, sort_keys=True, indent=2)
            out.write("\n")
        os.replace(out.name, RECEIPT)
    else:
        require(json.loads(RECEIPT.read_text()) == report, "quest_report")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", nargs="?", type=Path)
    cli.add_argument("--verify", action="store_true")
    args = cli.parse_args()
    if args.verify == bool(args.root):
        cli.error("pass the project root or --verify")
    print(check(args.root)["quest_graph"])
