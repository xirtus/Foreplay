#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Measure the mounted island PCG graph, its generated batches and actor clearance.
Private output is a small numeric rendering contract. No graph bodies or art.
"""
import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from ue_gameplay_rules import one, receipt, require
from ue_hyper_exhibit import verified_packages
from ue_hyper_items import DOC, STORE, data

GRAPH = "PCG_GDS_IslandGroundcover"


def footprint(actor, objects):
    volume = objects[actor["id"]]
    shape = objects[data(volume)["CollisionComponent"]]
    require(volume["class"] == "TriggerBox" and data(volume)["ActorGuid"] == actor["guid"]
            and shape["class"] == "BoxComponent" and shape["outer"] == actor["id"]
            and data(volume)["bIsEditorOnlyActor"], "footprint identity")
    # Unroll the same top-level UE centimetre transform chain as hyper.rs.
    x = y = yaw = 0.
    sx = sy = 1.
    for node in actor["chain"]:
        (dx, dy, _), (p, heading, r), (a, b, _) = node["trs"]
        require(not node["absolute"] and abs(p)+abs(r)<1e-6 and a>0 and b>0
                and (sx == sy or heading == 0), "non-planar footprint")
        x += math.cos(yaw)*dx*sx - math.sin(yaw)*dy*sy
        y += math.sin(yaw)*dx*sx + math.cos(yaw)*dy*sy
        yaw += math.radians(heading)
        sx *= a
        sy *= b
    u, v, _ = data(shape)["BoxExtent"]
    return [round(n, 6) for n in (y/100, -x/100, yaw, u*sx/100, v*sy/100)]


def assemble(db):
    world = json.loads((STORE/"scene/world.json").read_bytes())
    actors = one(m for m in world["maps"] if m["id"]==9446)["actors"]
    volume = one(a for a in actors if a["class"]=="PCGVolume")
    boxes = [a for a in actors if "GDS_C_ExhibitFootprint" in a["tags"]]
    names = {a["owner"]:Path(one(db.execute("select path from files where id=?",
             (a["owner"],)))[0]).stem for a in [volume, *boxes]}
    _, digest, packets = verified_packages([GRAPH, *names.values()])
    require(digest==world["property_sha256"] and len(boxes)==55, "island map version")
    def exports(actor):
        return {o["id"]:o for o in packets[names[actor["owner"]]]["objects"]}
    packet = packets[names[volume["owner"]]]
    batch = exports(volume)
    component = data(batch[volume["fields"]["PCGComponent"]])
    graph = data(batch[component["GraphInstance"]])
    require(packet["imports"][-graph["Graph"]-1][3]==GRAPH and component["bGenerated"]
            and component["Seed"]==831 and component["GenerationTrigger"].endswith("GenerateOnDemand")
            and len(component["ManagedResourceContainer"]["GeneratedResources"])==len(volume["parts"])==14,
            "generation state")
    authored = packets[GRAPH]
    require(one(db.execute("select path from files where id=9466 and class='PCGGraph'"))[0]
            == authored["path"], "graph identity")
    obj = {o["id"]:data(o) for o in authored["objects"]}
    edges = {(a,obj[p]["Properties"].get("Label"),b) for a,p,q,b,_ in authored["pcg_edges"]}
    require(len(edges)==33 and {(64,"Output A",83),(83,"Out",71),(71,"InsideFilter",92),
            (87,"Out",66),(66,"Out",92),(92,"Out",84),(84,"Out",61),(61,"OutsideFilter",67),
            (61,"InsideFilter",76),(65,"Output B",90),(90,"Out",60),(91,"Out",89)}<=edges,
            "groundcover branch wiring")
    def node(i):
        return obj[obj[i]["SettingsInterface"]]
    require(node(87)["ActorSelector"]["ActorSelectionTag"]=="GDS_*_ExhibitFootprint"
            and node(92)["DensityFunction"].endswith("Binary")
            and node(66)["BoundsMin"]==[-600,-600,-10000] and node(66)["BoundsMax"]==[600,600,10000],
            "exclusion branch")
    def altitude(i):
        require(node(i)["TargetAttribute"]=={"PropertyName":"Position","ExtraNames":["Z"]},
                "elevation filter")
        return node(i)["AttributeTypes"]["DoubleValue"]/100
    low, split = altitude(71), altitude(61)
    def palette(i):
        entries = obj[node(i)["MeshSelectorParameters"]]["MeshEntries"]
        weights = {}
        for e in entries:
            path = e["Descriptor"]["StaticMesh"][0].split(".")[0].lower()
            mesh = one(db.execute("select id from files where package=? and class='StaticMesh'",(path,)))[0]
            require(mesh not in weights and e["Weight"]>0,"weighted mesh")
            weights[mesh] = e["Weight"]
        require(sum(weights.values())==100,"selector weight sum")
        return weights
    coastal, inland = palette(67), palette(76)
    require(len(palette(89))==5 and volume["chain"]==[dict(absolute=0,trs=[
        [800,25600,4000],[0,0,0],[1,1,1]])],"volume origin")
    histogram = [Counter(),Counter()]
    plots = [footprint(a, exports(a)) for a in sorted(boxes, key=lambda a:a["owner"])]
    margin = node(66)["BoundsMax"][0]/100

    def excluded(x,z):
        for cx,cz,yaw,u,v in plots:
            along = (x-cx)*math.sin(yaw) - (z-cz)*math.cos(yaw)
            across = (x-cx)*math.cos(yaw) + (z-cz)*math.sin(yaw)
            if abs(along)<=u+margin and abs(across)<=v+margin:
                return True
        return False

    for part in volume["parts"]:
        require(part["chain"][:1]==volume["chain"] and part["chain"][1:]==[
            dict(absolute=0,trs=[[0,0,0],[0,0,0],[1,1,1]])],"batch basis")
        for matrix in part["instances"]:
            require(not excluded((25600+matrix[13])/100, -(800+matrix[12])/100),
                    "generated instance inside a buffered footprint")
            h = (matrix[14]+4000)/100
            idx = int(h>=split)
            require(h>=low and part["mesh"] in [coastal,inland][idx],"band classification")
            histogram[idx][part["mesh"]] += 1
    counts = [sum(h.values()) for h in histogram]
    require(counts==[291,1360],"baked planting count")
    for weight, obs in zip((coastal,inland), histogram):
        # Diagnostic against an accidentally swapped selector. The saved
        # placements are deterministic and are not independent random trials.
        require(set(weight)==set(obs), "selector coverage")
        for mesh, count in obs.items():
            n, p = sum(obs.values()), weight[mesh]/100
            require(abs(count-n*p) <= 4*math.sqrt(n*p*(1-p)), "mesh proportion outlier")
    soft = {7196,7201,7202,7203,7208,7209}
    recipe = dict(version=1, seed=component["Seed"], minimum=low, inland=split,
                  margin=margin, scale_min=node(84)["ScaleMin"][0],
                  bands=[[[k,w] for k,w in table.items() if k in soft] for table in (coastal,inland)],
                  boxes=plots)
    counts = dict(map=9446, graph=9466, edges=len(edges), seed=recipe["seed"], boxes=len(boxes),
                  coastal=counts[0], inland=counts[1], batches=14, selectors=[6,8,5],
                  ground_samples_per_km2=round(node(83)["PointsPerSquaredMeter"]*1e6),
                  alternate_rock_samples_per_km2=round(node(90)["PointsPerSquaredMeter"]*1e6),
                  source_thresholds_cm=[round(100*v) for v in (low,split,altitude(60))])
    return (json.dumps(recipe,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode(),counts


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    with closing(sqlite3.connect((STORE/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        payload, stats = assemble(db)
    receipt(STORE,DOC/"groundcover.json","foreplay.hyper_groundcover/1",{"groundcover.json":payload},
            stats,args.write)
