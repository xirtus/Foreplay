#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Aggregate original implementation references from verified technical rows only."""
from collections import Counter, defaultdict
import argparse
import gzip
import hashlib
import json

from ue_port_archive import require
from ue_surface_index import FAMILY, locations

# Paths are structural, including disabled static-switch branches. External
# material function body internals are deliberately not flattened onto ports.
ROOTS=set("""BaseColor Normal Roughness Metallic EmissiveColor Opacity OpacityMask
MaterialAttributes WorldPositionOffset PixelDepthOffset AmbientOcclusion Refraction""".split())
SIGNALS=set("""depth blend uv noise flow texture normal transform function switch opaque""".split())
TUNING=set("""ScreenSize MinLOD MaxLODLevel LODDistanceFactor LOD0ScreenSize
LOD0DistributionSetting LODDistributionSetting LightMapResolution TextureSizeX TextureSizeY
NumMips KeepPercentTriangles FallbackPercentTriangles DistanceFieldResolutionScale
Friction Restitution Density LinearDamping AngularDamping Stiffness Damping
Intensity AttenuationRadius VolumetricScatteringIntensity IndirectLightingIntensity
VignetteIntensity FogDensity BloomIntensity MotionBlurAmount WorldPositionOffsetDisableDistance
StartCullDistance EndCullDistance CullDistanceMin CullDistanceMax GrassDensity PlacementJitter
MaxParticleCount AllocationEstimate WarmupTime WarmupTickCount FixedTickDeltaTime""".split())
VFX={
    "NiagaraNodeParameterMapGet":"read","NiagaraNodeParameterMapSet":"write",
    "NiagaraNodeFunctionCall":"call","NiagaraNodeOp":"math","NiagaraNodeInput":"input",
    "NiagaraNodeOutput":"output","NiagaraNodeStaticSwitch":"switch",
    "NiagaraNodeConvert":"convert","NiagaraNodeCustomHlsl":"opaque",
    "NiagaraNodeIf":"branch","NiagaraNodeReroute":"reroute",
}


def ancestors(graph,root):
    reached=set()
    stack=[root]
    while stack:
        node=stack.pop()
        if node not in reached:
            reached.add(node)
            stack.extend(graph.get(node,()))
    return reached


def composition(row,kinds,out):
    graph=defaultdict(set)
    roots=[]
    for src,_,dst,port,*_ in row["inputs"]:
        if not src: continue
        graph[dst].add(src)
        if kinds[dst] in ("Material","MaterialEditorOnlyData") and port in ROOTS:
            roots.append((src,port))
        elif kinds[dst]=="MaterialExpressionFunctionOutput":
            roots.append((src,"function_output"))
    for a,b in row["reroutes"]:
        graph[b].add(a)
    for start,port in roots:
        path=ancestors(graph,start)
        ops={FAMILY.get(kinds[i]) for i in path}
        out["output_sockets"][port]+=1
        out["max_upstream_nodes"][port]=max(out["max_upstream_nodes"][port],len(path))
        for op in ops & SIGNALS:
            out["upstream_families"][port+"."+op]+=1
        # Look for an actual connected flow/UV/depth ancestor of a sample.
        # A sibling lighting branch containing Time does not qualify.
        sample_sources=set()
        for i in path:
            if FAMILY.get(kinds[i])=="texture":
                sample_sources.update(FAMILY.get(kinds[j]) for j in ancestors(graph,i))
        for op in sample_sources & {"uv","flow","depth","noise"}:
            out["sample_ancestors"][port+"."+op]+=1
    for a,_,b,_ in row["wires"]:
        out["niagara_routes"][VFX.get(kinds[a],"other")+"->"+VFX.get(kinds[b],"other")]+=1


def channel(k):
    if k.endswith("LightComponent"):return "light"
    if k.startswith(("Landscape","Foliage")):return "vegetation_or_ground"
    if k in {"BodySetup","SkeletalBodySetup","PhysicalMaterial","PhysicsConstraintTemplate"}:return "physics"
    if k in {"StaticMesh","SkeletalMesh","Texture2D","TextureCube","Texture2DArray","GeometryCollection"}:return "assets"
    if k.startswith("Niagara"):return "vfx"
    if k in {"PostProcessVolume","PostProcessComponent","ExponentialHeightFogComponent"}:return "atmosphere"
    return None


def measure(row,out,tuning,called,parents):
    if "nodes" not in row:return
    kinds={i:k for i,k,_ in row["nodes"]}
    if row["inputs"] or row["wires"]:composition(row,kinds,out)
    for i,k,attrs in row["nodes"]:
        group=channel(k)
        if not group:continue
        out["eligible_by_system"][group]+=1
        shapes=[]
        for field,v in attrs:
            if field in TUNING and type(v) in (int,float):
                # Keep intensity by light class. Unit overrides may still differ.
                key=(k if group=="light" else group)+"."+field
                tuning[key][v]+=1
            if field.endswith("ElemsCount") and v>0:
                shapes.append(field[:-10])
            if type(v)==bool:
                out["explicit_flags"][group+"."+field+"."+str(v).lower()]+=1
        if k in {"BodySetup","SkeletalBodySetup"}:
            recipe="+".join(sorted(set(shapes))) or "no_explicit_shapes"
            out["body_combinations"][recipe]+=1
    for owner,field,target in row["refs"]:
        if field=="MaterialFunction" and kinds[owner]=="MaterialExpressionMaterialFunctionCall":
            called[row["id"]].add(target)
        if field=="Parent" and kinds[owner].startswith("Material"):
            parents[row["id"]].add(target)


def distribution(c):
    total=sum(c.values())
    result={"n":total}
    position=0
    for val,n in sorted(c.items()):
        position+=n
        for p in (10,50,90):
            if 100*position>=p*total:
                result.setdefault("p"+str(p),val)
    return result


def report(key):
    _,_,_,receipt,target=locations(key)
    source=json.loads(receipt.read_text())
    digest=hashlib.sha256()
    out=defaultdict(Counter)
    tuning=defaultdict(Counter)
    called,parents=defaultdict(set),defaultdict(set)
    with gzip.open(target,"rb") as stream:
        for line in stream:
            digest.update(line)
            measure(json.loads(line),out,tuning,called,parents)
    require(digest.hexdigest()==source["rows_sha256"],"surface row digest mismatch")
    require(sum(out["niagara_routes"].values())==source["summary"]["counts"].get("reciprocal_wires",0),
            "missing wires")
    for label,links in [("functions",called),("parents",parents)]:
        if links:
            out["local_"+label]={
                "sources":len(links),"distinct_targets":len(set.union(*links.values())),
                "unique_edges":sum(map(len,links.values())),
                "max_reachable_packages":max(len(ancestors(links,i))-1 for i in links),
            }
    return {"schema":"foreplay.ue_surface_recipes/1","project":key,"rows_sha256":digest.hexdigest(),
            "summary":dict(out),"explicit_samples":{k:distribution(c) for k,c in tuning.items()}}


def run(key,write):
    path=locations(key)[3].with_name("surface-recipes.json")
    data=report(key)
    if write:path.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    require(json.loads(path.read_text())==data,"recipe mismatch")
    print(key,sum(data["summary"]["output_sockets"].values()),"connected output sockets,",
          len(data["explicit_samples"]),"numeric distributions")


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("projects",nargs="+")
    arg.add_argument("--write",action="store_true")
    opts=arg.parse_args()
    for key in opts.projects:
        run(key,opts.write)
