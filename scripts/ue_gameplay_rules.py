#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Small shared reader for technical profiles derived from private UE properties."""
import gzip
import hashlib
import json
from pathlib import Path

from ue_city_properties import values
from ue_city_properties import require

ROOT = Path(__file__).resolve().parents[1]
def sha(data):
    return hashlib.sha256(data).hexdigest()


def one(items):
    result, = items
    return result


def load_selected(doc, vault, wanted):
    receipt = json.loads((doc / "property-index.json").read_bytes())
    root = vault / "properties"
    tables = gzip.decompress((root / "tables.json.gz").read_bytes())
    require(sha(tables) == receipt["tables_sha256"], "table digest")
    patterns = tuple(("/" + name + ".uasset").encode() for name in wanted)
    packages = {}
    digest = hashlib.sha256()
    with gzip.open(root / "properties.jsonl.gz") as source:
        for line in source:
            digest.update(line)
            if not any(pattern in line[:256] for pattern in patterns):
                continue
            data = json.loads(line)
            name = Path(data["path"]).stem
            require(name not in packages and name in wanted, "duplicate or invalid package")
            packages[name] = data
    require(packages.keys() == wanted and digest.hexdigest() == receipt["uncompressed_sha256"],
            "property digest or selection")
    return json.loads(tables), packages


def function(node):
    return values(values(node).get("FunctionReference", {})).get("MemberName")


def nodes(package, name):
    graph = one(o for o in package["objects"] if o["class"] == "EdGraph" and o["name"] == name)
    return {o["id"]: o for o in package["objects"] if o["outer"] == graph["id"]}


def pin(node, name):
    return one(p for p in node["pins"] if p["name"] == name)


def linked(graph, node, name):
    source = pin(node, name)
    id_, guid = one(source["links"])
    target = graph[id_]
    pair = one(p for p in target["pins"] if p["id"] == guid)
    require([node["id"], source["id"]] in pair["links"] and
            pair["direction"] != source["direction"], "broken pin")
    return target


def check_field(graph, consumer, socket, label):
    source = linked(graph, consumer, socket)
    guid = one(pin(consumer, socket)["links"])[1]
    require(source["class"] == "K2Node_BreakStruct" and
            one(p for p in source["pins"] if p["id"] == guid)["name"].split("_")[0] == label,
            "unexpected source field")


def literal(node, name):
    p = pin(node, name)
    require(not p["links"], "dynamic input")
    return p["default"]


def enum_names(package):
    enum = one(o for o in package["objects"] if o["class"] == "UserDefinedEnum")
    return {name: label[-1] for name, label in values(enum)["DisplayNameMap"]}


def defaults(package, name):
    return values(one(o for o in package["objects"] if o["name"] == "Default__" + name + "_C"))


def receipt(game, path, schema, files, counts, write):
    from ue_surface_mesh import publish
    report = dict(schema=schema, counts=counts,
                  files={k:dict(bytes=len(v), sha256=sha(v)) for k,v in files.items()})
    if write:
        game.mkdir(exist_ok=True)
        require(not game.is_symlink(), "unexpected destination")
        for key, value in files.items():
            publish(game/key, value)
        publish(path, (json.dumps(report, sort_keys=True, indent=2)+"\n").encode())
    require(json.loads(path.read_bytes()) == report and
            all((game/k).read_bytes() == v for k,v in files.items()), "fixture mismatch")
    print(counts)
