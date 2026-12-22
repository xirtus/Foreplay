#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify GDS-C inventory inspection wiring and index existing private mesh mounts."""
import argparse
from contextlib import closing
import json
import re
import sqlite3
import struct

from ue_gameplay_rules import (defaults, function, linked, literal, load_selected, nodes,
                               one, receipt, require, sha, values)
from ue_hyper_items import DOC, STORE, data, key
from ue_surface_nodes import EXCLUDED

ACTION = "BP_Inventory_Action_Inspect_Item"
CHECK = "BP_InventoryAction_Requirement_Inspect"
CONFIG = "DA_InspectActions"
CONTROLLER = "AC_PC_Inspection_Abstract"
MOUNT = "AC_PC_Mounting_Abstract"
LISTENER = "AC_PS_Mounting_Listener_Abstract"
GETTERS = "BML_MountSystem"
CREATION = "E_Inspection_CreationType"
KIND = "E_Inspectable_Type"
CATEGORIES = 'E_Item_Categories'
FOOTPRINT = 'F_Attributes_Jigsaw'
PACKAGES = {CATEGORIES, FOOTPRINT, ACTION, CHECK, CONFIG, CONTROLLER, MOUNT, LISTENER, GETTERS, CREATION, KIND}
RIDE = re.compile(r"(?:^|_)(?:mount|mountable|mounting|mountsystem|rideable|ridable|vehicle|horse|"
                  r"seat|saddle|car|truck|bicycle|motorbike|drivable|kart|wagon|watercraft|skiff|"
                  r"airship|boat|pony|horseback)(?:_|$)", re.I)


def field(node, name):
    return one(p["name"] for p in node["pins"] if p["name"].split("_")[0] == name)


def enumeration(package, symbol):
    enum = one(o for o in package["objects"] if o["class"]=="UserDefinedEnum")
    return dict(values(enum)["DisplayNameMap"])[symbol][-1]


def action(packages):
    config = packages[CONFIG]
    tag, spec = one(data(one(o for o in config["objects"] if o["class"] == config["primary"]))["Actions"])
    def resolve(index):
        require(-len(config["imports"]) <= index < 0, "inspection import")
        return config["imports"][-index-1][3]
    require(tag["tag"] == "ItemAction.Inspect" and resolve(spec["Action"]) == ACTION+"_C"
            and resolve(one(spec["Requirements"])) == CHECK+"_C", "inventory action")
    require(defaults(packages[CONTROLLER], CONTROLLER)
            ["Should add inspect option on every inventory item automatically"] is True, "automatic option")
    graph = nodes(packages[ACTION], "Execute Action")
    call = one(o for o in graph.values() if function(o) == "Create_Inspectable")
    require(enumeration(packages[CREATION], literal(call, "Creation Type")) == "Fullscreen in UI",
            "inspection presentation")
    info = linked(graph, call, "Inspection Info")
    general = linked(graph, info, field(info, "GeneralSettings"))
    mesh = linked(graph, info, field(info, "MeshSettings"))
    require(enumeration(packages[KIND], literal(general, field(general, "InspectableType"))) ==
            "Item Inspection", "inspection kind")
    for node, dst, source in [(mesh,"StaticMesh","Mesh"),(general,"InspectableName","ItemName"),
                              (general,"InspectableDescription","Description"),
                              (general,"InspectableIcon","Icon")]:
        previous = linked(graph, node, field(node,dst))
        for _ in range(8):
            if previous["class"] != "K2Node_Knot":
                break
            node = previous
            previous = linked(graph,node,"InputPin")
        require(previous["class"]=="K2Node_BreakStruct" and
                linked(graph,previous,field(previous,source)) is node, "inspection field link")


def scope(packages, db):
    for package, name in [(MOUNT,"Can Pawn Be Mounted"),(LISTENER,"Is Mounted")]:
        graph = nodes(packages[package],name)
        result = one(o for o in graph.values() if o["class"]=="K2Node_FunctionResult")
        require(literal(result,"ReturnValue")=="false", "reassess mount support")
    roots = list(db.execute("SELECT id,path FROM files WHERE path LIKE '%/MountSystem/%'"))
    require({path.split("/")[-1] for _,path in roots} ==
            {p+".uasset" for p in [GETTERS,MOUNT,LISTENER]}, "mount packages changed")
    importers = {path.split("/")[-1] for _,path in db.execute(
        "SELECT DISTINCT src,path FROM edges JOIN files ON files.id=edges.src WHERE dst IN (?,?,?)",
        tuple(index for index,_ in roots))}
    require(importers == {GETTERS+".uasset", "AC_PC_QuestManager.uasset"}, "mount importers changed")
    world = json.loads((STORE/"scene/world.json").read_bytes())
    actors = [actor for m in world["maps"] for actor in m["actors"]]
    require(not any(db.execute(
        "SELECT 1 FROM files WHERE class='InputAction' AND path LIKE '%mount%' LIMIT 1")),
        "mount input changed")
    names = [MOUNT+"_C", LISTENER+"_C"]
    require(all(k in world["classes"] for k in names) and
            not any(n in str(v) for k,v in world["classes"].items() if k not in names for n in names)
            and not any(any(n in str(a) for n in names) for a in actors),
            "potential mounted subclass or placement")
    hits = [a for a in actors if RIDE.search(a["class"]) or RIDE.search(a["name"])]
    require([(a["class"],a["name"]) for a in hits] == [("StaticMeshActor","SM_horse_statue_01")],
            "check additional potential mount placements")
    return dict(maps=len(world["maps"]),actors=len(actors),classes=len(world["classes"]),
                mount_packages=len(roots),mount_importers=len(importers),mount_name_matches=len(hits),
                mount_class_mentions_in_actors=0,mount_input_names=0)


def convert():
    tables, packages = load_selected(DOC, STORE, PACKAGES)
    action(packages)
    root = STORE/"scene/meshes"
    db = STORE/"reference/index.sqlite"
    require(sha(db.read_bytes()) == json.loads((DOC/"port-archive.json").read_bytes())
            ["database"]["sha256"], "reference digest")
    with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as con:
        con.execute("PRAGMA trusted_schema=OFF")
        counts = scope(packages,con)
        brushes = {p.casefold():i for p,i in con.execute(
            "SELECT package,id FROM files WHERE class='Texture2D'") if p}
        meshes = {p.casefold():i for p,i in con.execute(
            "SELECT package,id FROM files WHERE class='StaticMesh'") if p}
    rows = one(t["rows"] for t in tables if t["path"].endswith("/DT_Items.uasset"))
    require(not any(RIDE.search(t["path"].split("/")[-1].split(".")[0]) for t in tables),
            "check additional tables for mounts")
    playable = json.loads((STORE/"play.json").read_bytes())["items"]
    # Mirrors the InspectableDescription and InspectableIcon fields linked
    # by the action above. Resolve the original FText entries only in the
    # private mount. Existing inventory textures are shared with the viewer.
    enumeration = one(o for o in packages[CATEGORIES]["objects"] if o["class"]=="UserDefinedEnum")
    labels = {k:v[-1] for k,v in values(enumeration)["DisplayNameMap"]}
    editor = one(o for o in packages[FOOTPRINT]["objects"] if o["class"]=="UserDefinedStructEditorData")
    defaults = {v["FriendlyName"]:v["CurrentDefaultValue"] for v in data(editor)["VariablesDescriptions"]}
    require(defaults["Width"]==defaults["Height"]=="1","Jigsaw default dimensions")
    icons = json.loads((STORE/"survival.json").read_bytes())["icons"]
    widgets = json.loads((STORE/"scene/widgets/layout.json").read_bytes())["images"]
    workshop = json.loads((STORE/"items.json").read_bytes())["items"]
    index, geo, cards = {}, {}, {}
    missing = excluded = 0
    for name,row in rows.items():
        item = data(row)["GenericAttributes"]
        if not item.get("Mesh"):
            missing += 1
            continue
        if EXCLUDED.search(" ".join([name, str(item["Mesh"]), str(item.get("GameplayTag")),
                                     str(item.get("Categories"))])):
            excluded += 1
            continue
        mesh = meshes[item["Mesh"][0].casefold()]
        item_key = key(name)
        require(item_key in playable and item_key not in index, "inventory identity")
        index[item_key] = mesh
        name_text = item['ItemName']
        description = item['Description']
        require(len(name_text)==3 and len(description)==3, "FText item card")
        groups = [labels[k.split("::")[-1]] for k in item.get("Categories",[])]
        label, body = name_text[-1].strip(), description[-1].strip()
        brush = brushes[item["Icon"][0].casefold()]
        spec = workshop[item_key]
        cells = [item["JigsawDetails"].get(k,1) for k in ("Width","Height")]
        require(brush==icons[item_key] and str(brush) in widgets and item["Weight"]==spec["weight"], "inconsistent item card")
        require(all(type(x) is int and 1<=x<=16 for x in cells), "Jigsaw footprint")
        if not EXCLUDED.search(" ".join([label,body,*groups])):
            require(0<len(label)<=80 and 0<len(body)<=512, "item description")
            cards[item_key] = dict(mesh=mesh, label=label, body=body, icon=brush, cells=cells,
                                   categories=[g for g in groups if g and g!="None"], weight=spec["weight"],
                                   stack=spec["stack"])
        if mesh not in geo:
            path = root/f"{mesh}.fpm"
            require(not path.is_symlink() and path.stat().st_size <= 8<<20, "mesh extent")
            raw = path.read_bytes()
            magic,n,indices,sections = struct.unpack_from("<8sIII",raw)
            require(magic == b"FPUE5MSH" and len(raw)==20+12*sections+32*n+4*indices,
                    "mesh header")
            geo[mesh] = indices//3
    counts.update(items=len(rows), no_mesh=missing, excluded=excluded, inspectable=len(index),
                  meshes=len(geo), triangles=sum(geo.values()), max_triangles=max(geo.values()))
    counts.update(cards=len(cards),icons=len({v["icon"] for v in cards.values()}))
    return {file:json.dumps(value,sort_keys=True,separators=(",",":")).encode()
            for file,value in (("inspection.json",index),("inspection-cards.json",cards))},counts


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true",help="recompute and check the receipt (default)")
    args=parser.parse_args()
    receipt(STORE/"scene",DOC/"inspection.json","foreplay.hyper_inspection/1",*convert(),args.write)
