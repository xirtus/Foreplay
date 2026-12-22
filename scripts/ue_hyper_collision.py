#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Convert authored query bodies to private supporting planes for the Rust player.

Mirrors FKAggregateGeom (AggregateGeom.h), FKConvexElem (ConvexElem.h),
FKBoxElem (BoxElem.h), FKSphereElem and FKSphylElem. The output stores
collision math without render geometry or executable engine data.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from contextlib import closing

from ue_hyper_world import ARCHIVE, REPORT, atomic, attrs, check, data, digest, simple
from ue_surface_nodes import EXCLUDED

def dot(a,b):
    return sum(x*y for x,y in zip(a,b,strict=True))

def subtract(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]

def cross(u,v):
    x,y,z=u
    a,b,c=v
    return [y*c-z*b,z*a-x*c,x*b-y*a]

def vector(v,n=3):
    check(isinstance(v,list) and len(v)==n and all(math.isfinite(x) and abs(x)<1.e7 for x in v),"Invalid body vector")
    return v

def orient(v,t):
    q=vector(t["Rotation"],4)
    check(abs(dot(q,q)-1)<0.0001,"Invalid body rotation")
    offset=vector(t["Translation"])
    v=[a*b for a,b in zip(v,vector(t["Scale3D"]),strict=True)]
    s=cross(q[:3],v)
    return vector([a+b+2*(q[3]*c+d) for a,b,c,d in zip(offset,v,s,cross(q[:3],s),strict=True)])

def convex(elem,stats):
    vs=[orient(vector(v),elem["Transform"]) for v in elem["VertexData"]]
    ix=elem["IndexData"]
    check(4<=len(vs)<=4096 and 12<=len(ix)<=32768 and len(ix)%3==0,"Bad body topology")
    check(all(type(i) is int and 0<=i<len(vs) for i in ix),"Bad body index")
    lo,hi=[[fn(c) for c in zip(*vs,strict=True)] for fn in (min,max)]
    centroid=[sum(c)/len(vs) for c in zip(*vs,strict=True)]
    planes={}
    for i in range(0,len(ix),3):
        a,b,c=(vs[k] for k in ix[i:i+3])
        n=cross(subtract(b,a),subtract(c,a))
        length=math.sqrt(dot(n,n))
        if length<1.e-10:
            stats["degenerate"]+=1
            continue
        sign=-1 if dot(n,subtract(centroid,a))>0 else 1
        n=[x*sign/length for x in n]
        # Author tools may leave redundant triangles and small coplanarity
        # errors. A support value is conservative for every supplied vertex.
        key=tuple(round(x,6) for x in n)
        if key not in planes:planes[key]=n+[max(dot(n,v) for v in vs)]
    check(4<=len(planes)<=4096 and all(a<b for a,b in zip(lo,hi,strict=True)),"Invalid body extent")
    stats["planes"]+=len(planes)
    return {"Hull":{"lower":lo,"upper":hi,"planes":list(planes.values())}}

def volume(kind,elem,stats):
    check(elem["CollisionEnabled"].endswith(("QueryOnly","QueryAndPhysics")),"Unexpected body mode")
    if kind=="ConvexElems":return convex(elem,stats)
    center=vector(elem["Center"])
    rotation=vector(elem.get("Rotation",[0,0,0]))
    if kind=="BoxElems":
        half=vector([elem[k]/2 for k in "XYZ"])
        check(min(half)>0,"Invalid box size")
        return {"Box":dict(center=center,rotation=rotation,half=half)}
    check(kind in ("SphylElems","SphereElems"),"Unsupported shape")
    radius=elem["Radius"]
    half=elem.get("Length",0)/2
    check(0<radius<1.e6 and 0<=half<1.e6,"Invalid radius")
    return {"Capsule":dict(center=center,rotation=rotation,radius=radius,half=half)}

def compile_bodies(root,props):
    stats=Counter()
    bodies={}
    triangles=[]
    meshes=json.loads((root/"scene/meshes/mesh-index.json").read_bytes())
    with closing(sqlite3.connect((root/"reference/index.sqlite").resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        ids={path:k for path,k in db.execute("SELECT path,id FROM files WHERE class='StaticMesh'") if str(k) in meshes and not EXCLUDED.search(path)}
    sha=hashlib.sha256()
    with gzip.open(root/"properties/properties.jsonl.gz","rb") as f:
        for line in f:
            sha.update(line)
            if b'"primary":"StaticMesh"' not in line[:500]:continue
            row=json.loads(line)
            if row["path"] not in ids:continue
            k=ids.pop(row["path"])
            setups=[n for n in row["objects"] if n["class"]=="BodySetup"]
            check(len(setups)==1,"Invalid collision body count")
            setup=attrs(setups[0])
            if setup.get("CollisionTraceFlag")=="CTF_UseComplexAsSimple":
                triangles.append(k)
            shapes=simple(setup.get("AggGeom",{}))
            body=[]
            for kind,entries in shapes.items():
                for e in entries:
                    body.append(volume(kind,e,stats))
                    stats[kind]+=1
            if body:bodies[str(k)]=body
            else:stats["no_aggregate"]+=1
    check(sha.hexdigest()==props and not ids,"Property or mesh inventory changed")
    stats["assets"]=len(bodies)
    stats["complex_as_simple"]=len(triangles)
    return data(bodies),dict(stats),data(sorted(triangles))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ARCHIVE)
    p.add_argument("--report",type=Path,default=REPORT.with_name("collision.json"))
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    props=json.loads(args.report.with_name("property-index.json").read_bytes())["uncompressed_sha256"]
    raw,stats,triangles=compile_bodies(args.archive,props)
    receipt={"schema":"foreplay.hyper_bodies/1","properties_sha256":props,"local_sha256":digest(raw),"bytes":len(raw),"counts":stats}
    receipt["complex_as_simple_sha256"]=digest(triangles)
    complex_path=args.archive/"scene/contact-meshes.json"
    path=args.archive/"scene/collision.json"
    if args.write:
        atomic(path,raw)
        atomic(complex_path,triangles)
        atomic(args.report,(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode())
    else:
        check(triangles==complex_path.read_bytes() and raw==path.read_bytes() and receipt==json.loads(args.report.read_bytes()),"Changed collision geometry")
    print(json.dumps(receipt,sort_keys=True))

if __name__=="__main__":main()
