#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Aggregate Electric Dreams ecology settings from the existing local property vault.

Read-only by default. --source checks live placement and hashes just graph packages.
Only non-identifying, non-positional statistics enter the public receipt.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics

from ue_city_properties import graph, values
from ue_port_archive import require
from ue_rewrite_inventory import checked_file, routes

KEY="electric-dreams-env"
PROJECT=Path(__file__).resolve().parents[1]
VAULT=PROJECT/"port_mounts/port-archives"/KEY
DOC=PROJECT/"docs/ports"
RECEIPT=DOC/KEY/"biome.json"


def metrics():
    return defaultdict(list)


def samples(rows):
    result={}
    for name,seq in rows.items():
        require(all(type(x) in (float,int) and math.isfinite(x) for x in seq),"invalid measurement")
        result[name]=dict(n=len(seq),minimum=round(min(seq),6),
                          median=round(statistics.median(seq),6),maximum=round(max(seq),6))
    return result


def inventory(db,source):
    groups=defaultdict(Counter)
    paths={}
    for name,kind,size,digest in db.execute("SELECT path,class,size,sha256 FROM files"):
        if source:
            rel=Path(name)
            require(not rel.is_absolute() and ".." not in rel.parts,"unsafe path")
            file=source/rel
            require(file.is_file() and not file.is_symlink() and file.stat().st_size==size,"placement mismatch")
            if kind=="PCGGraph":
                checked_file(source,name,digest)
        category=kind if kind in ("PCGGraph","PCGLandscapeCache","Texture2D","StaticMesh") else "other"
        if name=="DerivedDataCache/Compressed.ddp":category="derived_cache"
        groups[category].update(files=1,bytes=size)
        if kind:
            require(name not in paths,"duplicate path")
            paths[name]=kind
    return groups,paths


def audit(db,source):
    groups,paths=inventory(db,source)
    total=len(paths)
    settings=Counter()
    coverage=Counter()
    terrain=Counter()
    foliage=Counter()
    pruning=Counter()
    shapes=Counter()
    params=metrics()
    pcg=Counter()
    digest=hashlib.sha256()
    with gzip.open(VAULT/"properties/properties.jsonl.gz","rb") as stream:
        for line in stream:
            digest.update(line)
            row=json.loads(line)
            require(row["status"]=="tables_verified" and paths.pop(row["path"])==row["primary"],"property coverage")
            objects=row["objects"]
            if row["primary"]=="PCGGraph":
                edges=graph(objects)["pcg_edges"]
                require(edges==row["pcg_edges"] and len(edges)==sum(o["class"]=="PCGEdge" for o in objects),"graph mismatch")
                pcg.update(routes(objects,edges))
                pcg["graphs"]+=1
                for o in objects:
                    kind=o["class"]
                    if not kind.startswith("PCG"):continue
                    require(o["status"]=="tagged","untagged PCG export")
                    coverage["tagged_objects"]+=1
                    if o["other_bytes"]!=4:coverage["exports_with_nonstandard_tail"]+=1
                    for prop in o["properties"]:
                        if "value" in prop:coverage["decoded_top_level"]+=1
                        else:
                            require((kind,prop["name"])==("PCGCreatePointsSettings","PointsToCreate"),"unknown opaque field")
                            coverage["opaque_point_arrays"]+=1
                            coverage["opaque_bytes"]+=prop["size"]
                    if not kind.endswith(("Settings","Weighted")):continue
                    settings[kind]+=1
                    p=values(o)
                    if kind=="PCGSelfPruningSettings":
                        mode=values(p.get("Parameters",{})).get("PruningType","implicit")
                        require(mode=="implicit" or mode.startswith("EPCGSelfPruningType::"),"pruning mode")
                        pruning[mode.split("::")[-1]]+=1
                    if kind=="PCGMeshSelectorWeighted":
                        slots=[values(v) for v in p.get("MeshEntries",[])]
                        params["weighted_slots"].append(len(slots))
                        for slot in slots:
                            require("Descriptor" in slot and "Weight" in slot,"weight entry")
                            params["entry_weight"].append(slot["Weight"])
                    for setting,names in {
                        "PCGSurfaceSamplerSettings":["PointsPerSquaredMeter","Looseness","PointSteepness"],
                        "PCGDensityFilterSettings":["LowerBound","UpperBound"],
                        "PCGTransformPointsSettings":["ScaleMin","ScaleMax"]}.items():
                        if setting!=kind:continue
                        for key in names:
                            if key not in p:continue
                            v=p[key]
                            if key.startswith("Scale"):
                                require(len(v)==3,"scale vector")
                                params[key+"MeanAbsoluteAxis"].append(sum(map(abs,v))/3)
                            else:params[key].append(v)
            for o in objects:
                kind=o["class"]
                if kind=="LandscapeComponent":
                    p=values(o)
                    side=p["ComponentSizeQuads"]
                    require(side==p["NumSubsections"]*p["SubsectionSizeQuads"],"landscape size")
                    shapes[str(side)]+=1
                    terrain["components"]+=1
                    if p.get("HeightmapTexture"):terrain["heightmap_references"]+=1
                    if p.get("CollisionComponentRef"):terrain["collision_references"]+=1
                    if any(x>0 for x in p.get("MipToMipMaxDeltas",[])):terrain["positive_mip_delta"]+=1
                if kind in ("Landscape","LandscapeStreamingProxy","LandscapeHeightfieldCollisionComponent",
                            "PCGManagedISMComponent","PCGComponent"):
                    terrain[kind]+=1
                if kind=="FoliageType_InstancedStaticMesh":
                    p=values(o)
                    foliage["types"]+=1
                    for k in ["Density","GroundSlopeAngle","ScaleX","Radius","ZOffset","CullDistance",
                              "RandomPitchAngle","DensityFalloff","ScaleCurve","WorldPositionOffsetDisableDistance"]:
                        if k in p:foliage[k]+=1
                    for v in ("Min","Max"):
                        bounds=values(p.get("ScaleX",{}))
                        if v in bounds:params["foliageScaleX"+v].append(bounds[v])
    require(not paths,"missing package")
    properties=json.loads((DOC/"rewrite-source-audit/properties"/f"{KEY}.json").read_bytes())
    require(digest.hexdigest()==properties["uncompressed_sha256"],"property digest")
    require(pcg["graphs"]==groups["PCGGraph"]["files"],"lost graphs")
    return dict(schema="foreplay.electric-biome/1",groups=groups,packages=total,
                graph_property_coverage=coverage,methods={key:settings[key] for key in (
                    "PCGSurfaceSamplerSettings","PCGAttributeNoiseSettings","PCGDensityFilterSettings",
                    "PCGDifferenceSettings","PCGSelfPruningSettings","PCGTransformPointsSettings",
                    "PCGStaticMeshSpawnerSettings","PCGMeshSelectorWeighted")},
                motifs={key:pcg[key] for key in ("graphs","reciprocal_edges","noise_density_transform",
                    "noise_density_transform_spawn")},terrain=terrain,component_quads=shapes,
                foliage_overrides=foliage,pruning=pruning,explicit_parameters=samples(params))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,help="optional live project for a path + size check and graph hashes")
    cli.add_argument("--write",action="store_true",help="refresh only the public aggregate receipt")
    args=cli.parse_args()
    index=VAULT/"reference/index.sqlite"
    ref=json.loads((DOC/"rewrite-source-audit/indices"/f"{KEY}.json").read_bytes())
    with index.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==ref["database"]["sha256"],"index digest")
    with closing(sqlite3.connect(index.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        report=audit(db,args.source)
    if args.write:RECEIPT.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    require(report==json.loads(RECEIPT.read_bytes()),"biome receipt mismatch")
    print(report["packages"],"verified packages",dict(report["motifs"]))
    if args.source:print("placement sizes and graph hashes match")


if __name__=="__main__":
    main()
