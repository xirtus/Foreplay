#!/usr/bin/env python3
"""Aggregate technical evidence from local UE metadata and digest-matched C++.
No vendor names, paths, implementation text or object properties in output.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from audit_port_sources import OUTPUT, TARGETS, installation
from ue_city_deep import NON_CODE
from ue_city_semantics import reflected_header
from ue_port_archive import decode, require
from ue_city_properties import decode as read_properties, values

ARCHIVES = OUTPUT.parents[2] / "port_mounts/port-archives"
KEYS = {
    "electric-dreams-env":"Electric Dreams Env", "fluid-flux":"Fluid Flux",
    "ocean-animals":"OceanAnimalsMegaPack", "ocean-monster":"OceanMonsterFish",
    "athena":"Athena AI", "director":"World Director PRO", "stamina":"Advanced Stamina",
    "npc-eyes":"NPC Eyes", "crowdsim":"CrowdSim", "flock":"Advanced Flock", "maut":"MAUT",
}
# Only engine type names and coarse families may leave the private metadata index.
CLASSES = set("""PCGGraph PCGGraphInstance Blueprint WidgetBlueprint AnimBlueprint Material
MaterialFunction MaterialInstanceConstant NiagaraSystem NiagaraScript AnimSequence BlendSpace
BlendSpace1D StaticMesh StaticMeshActor SkeletalMesh Skeleton PhysicsAsset World Unknown""".split())
EXPORTS = set("""PCGNode PCGEdge PCGPin PCGManagedISMComponent PCGSubgraphSettings
PCGTransformPointsSettings PCGMetadataMathsSettings PCGAttributeFilteringSettings
PCGCreateAttributeSetSettings PCGDensityFilterSettings PCGBlueprintSettings
PCGAttributeNoiseSettings PCGStaticMeshSpawnerSettings PCGSurfaceSamplerSettings
MaterialExpressionMaterialFunctionCall MaterialExpressionTextureSample
MaterialExpressionMultiply MaterialExpressionScalarParameter TextureRenderTarget2D
NiagaraDataInterfaceRenderTarget2D SplineComponent SplineMeshComponent
AnimGraphNode_ModifyBone AnimGraphNode_BlendSpacePlayer AnimGraphNode_LayeredBoneBlend
K2Node_CallFunction K2Node_Event K2Node_IfThenElse K2Node_Timeline""".split())
FAMILIES = ("MaterialExpression", "K2Node_", "AnimGraphNode_", "PCG")
MARKERS = {
    "worker_tasks": r"\b(?:ParallelFor|AsyncTask|Async|UE::Tasks::Launch|FAsyncTask)\b",
    "spatial_queries": r"\b(?:LineTrace|Sweep|Overlap)(?:Single|Multi|Any|Blocking|Test)\w*",
    "delegates": r"\b(?:Broadcast|AddDynamic|AddUObject|BindUObject|BindDynamic)\s*\(",
    "timers": r"\b(?:SetTimer|ClearTimer|SetTimerForNextTick)\s*\(",
    "authority": r"\b(?:HasAuthority|IsNetMode|GetLocalRole|GetLifetimeReplicatedProps|DOREPLIFETIME)\b",
    "navigation": r"\b(?:UNavigationSystemV1|FNavLocation|MoveToLocation|MoveToActor|FPathFindingQuery)\b",
    "instances": r"\b(?:UInstancedStaticMeshComponent|UHierarchicalInstancedStaticMeshComponent|AddInstances?|BatchUpdateInstancesTransforms)\b",
    "interpolation": r"\b(?:Lerp|Slerp|VInterpTo|FInterpTo|RInterpTo|SmoothStep)\b",
    "spline":r"\b(?:USplineComponent|GetLocationAtDistanceAlongSpline|GetSplineLength)\b",
}


def counts(db, sql, allowed):
    return {k:n for k,n in db.execute(sql) if k in allowed}


def reach(seeds, edges):
    """Transitive closure over resolved package imports only. Cycles are legal."""
    seen = set(seeds)
    todo = list(seen)
    while todo:
        for other in edges.get(todo.pop(), ()):
            if other not in seen:
                seen.add(other)
                todo.append(other)
    return seen


def dependencies(db):
    labels = dict(db.execute("SELECT id,class FROM files"))
    edges = defaultdict(list)
    for src,dst in db.execute("SELECT src,dst FROM edges WHERE kind='import'"):
        edges[src].append(dst)
    result = {}
    for group in ("PCGGraph","Blueprint","AnimBlueprint","Material","MaterialFunction","NiagaraSystem"):
        seeds = {i for i,label in labels.items() if label == group}
        if not seeds:
            continue
        incoming = Counter(t for i in seeds for t in edges[i])
        closure = reach(seeds,edges)-seeds
        result[group] = dict(
            direct_imports=sum(incoming.values()),
            shared_targets=sum(n>1 for n in incoming.values()),
            max_reuse=max(incoming.values(),default=0),
            direct_classes=Counter(labels[t] for t in incoming if labels[t] in CLASSES),
            downstream=len(closure),
            downstream_classes=Counter(labels[t] for t in closure if labels[t] in CLASSES))
    return result


def pcg_topology(package):
    """Export outer references show ownership, not serialized wire endpoints."""
    exports, imports = package["exports"], package["imports"]
    def label(idx):
        require(-len(imports)<=idx<=len(exports), "bad class reference")
        if idx<0:
            return imports[-1-idx][3]
        return exports[idx-1][3] if idx else ""
    classes=[label(cls) for cls,_,_,_ in exports]
    topology=Counter()
    for kind,(_,_,outer,_) in zip(classes,exports):
        require(-len(imports)<=outer<=len(exports), "bad owner")
        parent=classes[outer-1] if outer>0 else ""
        if kind in ("PCGEdge","PCGPin","PCGNode"):
            topology[kind]+=1
            if parent in ("PCGGraph","PCGNode","PCGPin"):
                topology[f"{parent}/{kind}"]+=1
        if kind.startswith("PCG") and kind.endswith("Settings") and parent=="PCGNode":
            topology["PCGNode/settings"]+=1
    return topology


def routes(objects, wires):
    """Count verified transitions and motifs; never infer links from co-occurrence."""
    by_id = {obj["id"]:obj for obj in objects}
    owners = {}
    out = Counter()
    for obj in objects:
        if obj["class"] != "PCGNode":
            continue
        setting = values(obj).get("SettingsInterface")
        target = by_id.get(setting) if type(setting) is int else None
        if target and target["outer"] == obj["id"] and target["class"] in EXPORTS:
            owners[obj["id"]] = target["class"]
    links = defaultdict(set)
    verified = set()
    for src, _, _, dst, edge in wires:
        require(edge not in verified and by_id[edge]["class"] == "PCGEdge", "duplicate wire")
        verified.add(edge)
        if src in owners and dst in owners:
            links[src].add(dst)
            out[owners[src]+" -> "+owners[dst]] += 1
    out["reciprocal_edges"] = len(verified)
    # Distinct node paths. Multiple parallel wires do not multiply a chain.
    for src in links:
        if owners[src] != "PCGAttributeNoiseSettings":
            continue
        density = {n for n in links[src] if owners[n] == "PCGDensityFilterSettings"}
        for a in density:
            for b in links.get(a,()):
                if owners[b] == "PCGTransformPointsSettings":
                    out["noise_density_transform"] += 1
                    for c in links.get(b,()):
                        if owners[c] == "PCGStaticMeshSpawnerSettings":
                            out["noise_density_transform_spawn"] += 1
    return out


def checked_file(root, path, digest):
    rel = Path(path)
    require(not rel.is_absolute() and ".." not in rel.parts, "unsafe local path")
    file = root / rel
    require(all(not p.is_symlink() for p in (file,*file.parents)), "linked input")
    with file.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").digest()==digest, "source changed since indexing")
    return file


def graph_metrics(db, root):
    out = Counter()
    selected = ("PCGGraph","Blueprint","AnimBlueprint","WidgetBlueprint")
    for path, digest, kind in db.execute(
            "SELECT path,sha256,class FROM files WHERE class IN (?,?,?,?)", selected):
        file = checked_file(root,path,digest)
        row = read_properties(file,Path(path))
        out["selected"] += 1
        if "objects" not in row:
            out["unsupported"] += 1
            continue
        objects = row["objects"]
        out["packages_read"] += 1
        out["reciprocal_blueprint_links"] += len(row.get("pin_links",()))
        out["k2_exports"] += sum(o["class"].startswith("K2Node_") for o in objects)
        out["k2_pin_tables"] += sum(o["class"].startswith("K2Node_") and "pins" in o for o in objects)
        out["pin_errors"] += sum("pin_error" in o for o in objects)
        if kind == "PCGGraph":
            out.update(routes(objects,row["pcg_edges"]))
    return out


def code_metrics(text, header):
    code=NON_CODE.sub(" ", text)
    result=Counter({name:1 for name,pattern in MARKERS.items() if re.search(pattern,code)})
    if header:
        reflected,_=reflected_header(text)
        result.update(reflected["annotations"])
        result.update(reflected["specifiers"])
    return result


def source_metrics(db, root):
    stats=Counter()
    for path, digest in db.execute("SELECT path,sha256 FROM files WHERE kind='code'"):
        file = checked_file(root,path,digest)
        raw = file.read_bytes()
        text=raw.decode("utf-16" if raw.startswith((b"\xff\xfe",b"\xfe\xff")) else "utf-8-sig")
        stats["files"]+=1
        stats["lines"]+=len(text.splitlines())
        stats.update(code_metrics(text,file.suffix.lower() in (".h",".hpp")))
    return stats


def extract(db, root):
    classes=counts(db,"SELECT class,count(*) FROM files GROUP BY class", CLASSES)
    exports=Counter()
    for name,n in db.execute("SELECT name,sum(uses) FROM types WHERE kind='export' GROUP BY name"):
        if name in EXPORTS:
            exports[name]+=n
        for family in FAMILIES:
            if name.startswith(family):
                exports[family+"*"]+=n
    topology=Counter()
    for metadata,digest in db.execute("SELECT metadata,digest FROM files JOIN objects USING(id) WHERE class='PCGGraph'"):
        row=pcg_topology(decode(metadata,digest))
        topology.update(row)
        topology["graphs"]+=1
        topology["max_nodes"]=max(topology["max_nodes"],row["PCGNode"])
    require(topology["graphs"]==classes.get("PCGGraph",0),"missing graph metadata")
    return dict(classes=classes,exports=exports,pcg=topology,dependencies=dependencies(db),
                code=source_metrics(db,root), graph=graph_metrics(db,root))


def run():
    paths={name:key for _,name,key,_,_ in TARGETS}
    results={}
    for key,name in KEYS.items():
        receipt=json.loads((OUTPUT/"indices"/f"{key}.json").read_text())
        path=ARCHIVES/key/"reference/index.sqlite"
        with path.open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==receipt["database"]["sha256"],
                    "receipt mismatch")
        root=installation(Path.home(),paths.get(name,"@"+name))
        with sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            results[key]=extract(db,root)
        db.close()
        results[key]["database_sha256"]=receipt["database"]["sha256"]
    validate(results)
    return results


def validate(results):
    require(set(results)==set(KEYS),"missing products")
    source=json.loads((OUTPUT/"inventory.json").read_text())
    for key,row in results.items():
        receipt=json.loads((OUTPUT/"indices"/f"{key}.json").read_text())
        product=next(r for r in source["products"] if r["name"]==KEYS[key])
        require(product["files"]==receipt["tree"]["files"] and product["bytes"]==receipt["tree"]["bytes"],"tree coverage mismatch")
        require(product["packages"]==receipt["package_status"].get("tables_verified",0),"incomplete package tables")
        require(receipt["database"]["sha256"]==row["database_sha256"],"stale receipt")
        require(row["code"].get("files",0)==receipt["file_groups"].get("code",0),"missing code")
        require(sum(row["classes"].values())<=product["packages"],"impossible classes")
        require(row["graph"].get("reciprocal_edges",0)==row["pcg"].get("PCGEdge",0),"unresolved PCG wires")
        require(row["pcg"].get("graphs",0)==row["classes"].get("PCGGraph",0),"graph mismatch")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true",help="check aggregate links offline")
    ap.add_argument("--write",action="store_true",help="refresh aggregate receipt")
    args=ap.parse_args()
    output=OUTPUT/"techniques.json"
    if args.check:
        validate(json.loads(output.read_text()))
    else:
        data=run()
        if args.write:
            output.write_text(json.dumps(data,indent=2,sort_keys=True)+"\n")
        else:
            require(data==json.loads(output.read_text()),"aggregate mismatch")
    print(f"Verified {len(KEYS)} technique summaries")
