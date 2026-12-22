#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Build a local, source-free UE surface recipe index. Offline checks use --verify."""
from collections import Counter,defaultdict
from contextlib import closing
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile

from ue_city_properties import REPO, destinations
from ue_port_archive import decode, require
from ue_surface_nodes import (ART, COUNTS, ENUMS, ENUM_VALUE, EXCLUDED, PORTS, REFS, SCALARS,
    EXTRA_ART,INTERVALS,OVERRIDES,SurfaceDecoder,route_refs,expression, import_links, inputs, object_class,
    relevant, settings, technique, vfx_links)

VERSION="foreplay.ue_surface/1"
COLLECTIONS={"fluid-flux","electric-dreams-env"}
SMALL=2<<20
PATTERNS={
    "parameter": "ScalarParameter VectorParameter StaticBoolParameter TextureObjectParameter",
    "constant": "Constant Constant2Vector Constant3Vector Constant4Vector StaticBool",
    "reroute": "Reroute NamedRerouteUsage NamedRerouteDeclaration",
    "attribute": "MakeMaterialAttributes BreakMaterialAttributes SetMaterialAttributes GetMaterialAttributes",
    "external": "FunctionInput ParticleColor CameraVectorWS CameraPositionWS VertexColor PixelNormalWS VertexNormalWS",
    "geometry": "DotProduct CrossProduct Distance Length",
    "conditional": "If Min Max",
    "opaque": "Custom",
    "uv": "TextureCoordinate Panner Rotator CustomRotator WorldPosition",
    "texture": "TextureSample TextureSampleParameter2D TextureSampleParameterCube TextureSampleParameter2DArray RuntimeVirtualTextureSample RuntimeVirtualTextureSampleParameter",
    "blend": "LinearInterpolate BlendMaterialAttributes LandscapeLayerBlend",
    "normal": "DeriveNormalZ Normalize DDX DDY",
    "noise": "Noise VectorNoise",
    "depth": "SceneDepth PixelDepth DepthFade DistanceToNearestSurface SceneTexture",
    "function": "MaterialFunctionCall",
    "transform": "Transform TransformPosition",
    "flow": "Time Sine Cosine",
    "adjust": "Power Saturate Clamp OneMinus",
    "vector": "AppendVector ComponentMask",
    "switch": "StaticSwitchParameter StaticSwitch FeatureLevelSwitch QualitySwitch",
    "product": "Multiply",
    "sum": "Add Subtract",
    "div": "Divide",
    "terminal": "FunctionOutput",
}
FAMILY={"MaterialExpression"+k:r for r,values in PATTERNS.items() for k in values.split()}


def locations(key):
    private,props=destinations(key,key in COLLECTIONS)
    public=REPO/"docs/ports"/key
    archive=props.parents[1]/"indices"/(key+".json") if key in COLLECTIONS else public/"port-archive.json"
    return private,props,archive,public/"surface-index.json",private.parent/"surface.jsonl.gz"


def select(db):
    classes={s for s, in db.execute("SELECT DISTINCT name FROM types WHERE kind='export'") if relevant(s)}
    ids={i for kind in classes for i, in db.execute("SELECT src FROM types WHERE kind='export' AND name=?",(kind,))}
    selected={}
    packages={}
    for i,path,size,digest,package in db.execute("SELECT id,path,size,sha256,package FROM files WHERE package IS NOT NULL"):
        if i in ids and not EXCLUDED.search(path):
            selected[path]=(i,size,digest)
            packages[package]=i
    return selected,packages,len(ids)


def inspect(root,db,entry,row,packages):
    i,size,digest=entry
    rel=Path(row["path"])
    require(not rel.is_absolute() and ".." not in rel.parts and ".fab-staging" not in rel.parts,"invalid path")
    path=root/rel
    require(not path.is_symlink() and path.resolve().is_relative_to(root),"outside root")
    require(path.stat().st_size==size,"source size changed")
    pkg=decode(*db.execute("SELECT metadata,digest FROM objects WHERE id=?",(i,)).fetchone())
    pkg["file_size"]=size
    require(pkg["ue5"]==row["version"] and len(pkg["exports"])==len(row["objects"]),"wrong package")
    result={"id":i,"nodes":[],"inputs":[],"refs":[]}
    counts=Counter()
    source=hashlib.sha256()
    def read(file,offset,n):
        require(0<=offset<=size-n,"range")
        file.seek(offset)
        data=file.read(n)
        require(len(data)==n,"short read")
        source.update(struct.pack("<QQ",offset,n))
        source.update(data)
        counts["range_bytes"]+=n
        return data

    vfx=[]
    with path.open("rb") as f:
        if size<=SMALL:
            require(hashlib.file_digest(f,"sha256").digest()==digest,"source hash mismatch")
            counts["full_hashes"]+=1
        header=read(f,0,pkg["summary"]["header_bytes"])
        d=SurfaceDecoder(pkg)
        d.header(header)
        for o in row["objects"]:
            k=o["class"]
            if not relevant(k) or EXCLUDED.search(o["name"]) or EXCLUDED.search(k):
                continue
            identity=o["id"]
            require(k==object_class(pkg,pkg["exports"][identity-1][0]),"owner class")
            tags,pins=technique(f,header,d,o,counts,read)
            result["nodes"].append([identity,k,settings(tags,k)])
            result["inputs"].extend(inputs(tags,identity,counts))
            result["refs"].extend(import_links(pkg,tags,packages,identity))
            if k.startswith("NiagaraNode"):
                vfx.append({"id":identity,"class":k,"pins":pins})
    ids={n[0] for n in result["nodes"]}
    # Some excluded nodes may be referenced by an otherwise generic graph.
    result["inputs"]=[s for s in result["inputs"] if not s[0] or s[0] in ids]
    result["reroutes"]=route_refs(row,ids,counts)
    result["pins"]=[[o["id"],[p["direction"] for p in o["pins"]]] for o in vfx]
    result["wires"]=vfx_links(vfx,counts)
    result["counts"]=counts
    result["ranges_sha256"]=source.hexdigest()
    return result


def rows(root,db,expected,vault):
    selected,packages,scope=select(db)
    legacy={}
    if expected["legacy_recovery"]["packages"]:
        with gzip.open(vault/"legacy.json.gz","rb") as f:
            blob=f.read()
        require(hashlib.sha256(blob).hexdigest()==expected["legacy_sha256"],"legacy sidecar checksum")
        legacy={r["path"]:r for r in json.loads(blob)}
    yield {"selection":scope,"eligible":len(selected)}
    digest=hashlib.sha256()
    with gzip.open(vault/"properties.jsonl.gz","rb") as stream:
        for line in stream:
            digest.update(line)
            end=line.find(b',"group":')
            require(line.startswith(b'{"path":') and end>0,"vault record")
            rel=json.loads(line[8:end])
            entry=selected.pop(rel,None)
            if not entry:
                continue
            row=legacy[rel] if rel in legacy else json.loads(line)
            if "objects" not in row:
                yield {"id":entry[0],"omitted":"no property table"}
                continue
            yield inspect(root,db,entry,row,packages)
    require(not selected,"incomplete property selection")
    require(digest.hexdigest()==expected["uncompressed_sha256"],"property index mismatch")


def totals(row,buckets):
    counts=buckets["counts"]
    if "selection" in row:
        counts.update(row)
        return
    counts["packages"]+=1
    if "omitted" in row:
        counts["no_property_table"]+=1
        return
    require(re.fullmatch("[a-f0-9]{64}",row["ranges_sha256"]),"invalid source range hash")
    counts.update(row["counts"])
    kinds={i:k for i,k,_ in row["nodes"]}
    require(len(kinds)==len(row["nodes"]),"duplicate node")
    for i,k,attrs in row["nodes"]:
        require(relevant(k) and i>0,"bad class")
        counts["objects"]+=1
        if k in ART:
            counts["art_candidates"]+=1
            if attrs: counts["art_with_settings"]+=1
        if k.startswith("NiagaraNode"): counts["vfx_nodes"]+=1
        if expression(k):
            counts["expressions"]+=1
            buckets["operations"][FAMILY.get(k,"other")]+=1
        if attrs: counts["configured_objects"]+=1
        for key,v in attrs:
            base,sep,override=key.partition(".")
            scalar=(base in SCALARS or base in EXTRA_ART or base in {"TextureSizeX","TextureSizeY"}
                    or base in {t+s for t in INTERVALS for s in ("Min","Max")})
            require((scalar and (not sep or override in OVERRIDES) and type(v) in (int,float,bool)) or
                    (key.endswith("Count") and key[:-5] in COUNTS and type(v)==int and v>=0) or
                    (key in ENUMS and isinstance(v,str) and ENUM_VALUE.fullmatch(v)),"unexpected setting")
            buckets["properties"][key]+=1
            counts["settings"]+=1
            if key.endswith("ElemsCount"):buckets["collision_shapes"][key]+=v
            if key in {"LODGroup","CompressionSettings","CollisionTraceFlag","SimTarget",
                        "MaterialDomain","BlendMode","ShadingModel","SamplerType","Mobility"}:
                buckets[key][str(v)]+=1
    ports=dict(row["pins"])
    for owner,dirs in ports.items():
        require(kinds[owner].startswith("NiagaraNode") and all(d in [0,1] for d in dirs),"bad pin")
        counts["pins"]+=len(dirs)
    for a,p,b,q in row["wires"]:
        require(p>=0 and q>=0 and ports[a][p]==1 and ports[b][q]==0,"bad VFX direction")
        counts["reciprocal_wires"]+=1
    require(row["counts"].get("pin_refs",0)==2*len(row["wires"])+row["counts"].get("unpaired_pin_refs",0),"wire coverage")
    for owner,kind,target in row["refs"]:
        require(owner in kinds and kind in REFS and target>0,"bad import")
        buckets["local_references"][kind]+=1
    inbound=defaultdict(set)
    outbound=defaultdict(set)
    for src,out,dst,port,index,bits,const in row["inputs"]:
        require((src==0 or expression(kinds[src])) and dst in kinds and 0<=bits<32 and
                (0<=out<=65535 or (src==0 and out==-1)) and index>=0 and (port=="aux" or port in PORTS) and type(const)==bool,"bad socket")
        counts["sockets"]+=1
        if const: counts["use_constant_flags"]+=1
        if not src:continue
        counts["material_links"]+=1
        if bits&1:counts["masked_links"]+=1
        a=FAMILY.get(kinds[src],"other")
        b=FAMILY.get(kinds[dst],"other") if expression(kinds[dst]) else "surface"
        inbound[dst].add(a)
        outbound[src].add(b)
        buckets["transitions"][a+"->"+b]+=1
        if b=="surface":buckets["surface_ports"][port]+=1
    for decl,usage in row["reroutes"]:
        require(kinds[decl]=="MaterialExpressionNamedRerouteDeclaration" and
                kinds[usage]=="MaterialExpressionNamedRerouteUsage","invalid named route")
        counts["named_reroutes"]+=1
    for middle in inbound.keys() & outbound.keys():
        kind=FAMILY.get(kinds[middle],"other")
        for left in inbound[middle]:
            for right in outbound[middle]:
                buckets["motifs"]["->".join((left,kind,right))]+=1


def summarize(source,base):
    buckets=defaultdict(Counter)
    digest=hashlib.sha256()
    seen=set()
    for line in source:
        digest.update(line)
        row=json.loads(line)
        if "id" in row:
            require(row["id"] not in seen,"duplicate package")
            seen.add(row["id"])
        totals(row,buckets)
    counts=buckets["counts"]
    require(0<counts["packages"]==counts["eligible"]<=counts["selection"],"coverage mismatch")
    require(counts["material_links"]==sum(buckets["transitions"].values()),"link mismatch")
    return dict(base,summary=dict(buckets),rows_sha256=digest.hexdigest())


def run(key,root=None):
    vault,props,archive,receipt,target=locations(key)
    database=vault.parent/"reference/index.sqlite"
    data=json.loads(archive.read_text())
    expected=json.loads(props.read_text())
    base={"schema":VERSION,"project":key,"database_sha256":data["database"]["sha256"],"property_sha256":expected["uncompressed_sha256"]}
    if root is None:
        with gzip.open(target,"rb") as stream:
            report=summarize(stream,base)
        require(report==json.loads(receipt.read_text()),"offline replay mismatch")
    else:
        require(root.is_dir() and ".fab-staging" not in root.parts,"assembled root required")
        with database.open("rb") as f:
            require(hashlib.file_digest(f,"sha256").hexdigest()==base["database_sha256"],"index mismatch")
        with closing(sqlite3.connect(database.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
                scratch=Path(out.name)
                try:
                    with gzip.GzipFile(fileobj=out,filename="",mode="wb",compresslevel=3,mtime=0) as stream:
                        for row in rows(root.resolve(),db,expected,vault):
                            stream.write((json.dumps(row,allow_nan=False,separators=(",",":"))+"\n").encode())
                    out.close()
                    with gzip.open(scratch,"rb") as stream:
                        report=summarize(stream,base)
                    os.replace(scratch,target)
                finally:
                    scratch.unlink(missing_ok=True)
        receipt.parent.mkdir(parents=True,exist_ok=True)
        receipt.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(key,report["summary"]["counts"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--root",type=Path)
    group.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    run(args.project,args.root)
