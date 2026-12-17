#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bake project-local spline components. Input and output stay in the private scene."""
import argparse
from collections import Counter
import hashlib
import json
import math
import struct

from ue_surface_mesh import PROJECT,VERTEX,locations,publish,require,validate_mesh

# Mirrors USplineMeshComponent defaults (Components/SplineMeshComponent.cpp)
# and the cross section semantics of ComputeRatioAlongSpline and
# CalcSliceTransformAtSplineOffset (Engine/Private/SplineMeshSceneProxyDesc.cpp).
# Evaluate in component space; parent transforms are applied exactly once in Rust.


def mix(a,b,t):
    return a+(b-a)*t


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def unit(v):
    length=math.hypot(*v)
    require(length>1e-9 and math.isfinite(length),"degenerate_frame")
    return tuple(x/length for x in v)


def frame(s,t):
    require(0<=t<=1,"outside_spline_segment")
    a=s["StartPos"]
    b=s["EndPos"]
    p=s["StartTangent"]
    q=s["EndTangent"]
    def curve(u,v,w,x):
        # Cubic endpoint and first derivative constraints in power basis.
        c=3*(v-u)-2*w-x
        d=w+x-2*(v-u)
        return u+t*(w+t*(c+t*d)),w+t*(2*c+3*d*t)
    center,tangent=zip(*(curve(*axis) for axis in zip(a,b,p,q,strict=True)))
    forward=unit(tangent)
    side=unit(cross(s.get("SplineUpDir",(0,0,1)),forward))
    up=unit(cross(forward,side))
    alpha=t*t*(3-2*t) if s.get("bSmoothInterpRollScale") else t
    def pair(name,default):
        return [mix(u,v,alpha) for u,v in zip(s.get("Start"+name,default),s.get("End"+name,default),strict=True)]
    x,y=pair("Offset",(0.,0.))
    origin=[center[i]+side[i]*x+up[i]*y for i in range(3)]
    roll=mix(s.get("StartRoll",0.),s.get("EndRoll",0.),alpha)
    sn,cs=math.sin(roll),math.cos(roll)
    sx,sy=pair("Scale",(1.,1.))
    require(abs(sx)>1e-8 and abs(sy)>1e-8,"degenerate_scale")
    right=[cs*side[i]-sn*up[i] for i in range(3)]
    high=[sn*side[i]+cs*up[i] for i in range(3)]
    return origin,forward,right,high,sx,sy


def deform(data,s,bounds):
    _,count,_,sections=struct.unpack_from("<8sIII",data)
    start=20+12*sections
    axis=str(s.get("ForwardAxis","X")).split("::")[-1]
    require(axis in ("X","Y","Z"),"axis")
    i="XYZ".index(axis)
    j,k=(i+1)%3,(i+2)%3
    low,high=s.get("SplineBoundaryMin",0.),s.get("SplineBoundaryMax",0.)
    if low==high:low,high=bounds[0][i],bounds[1][i]
    require(abs(high-low)>1e-8,"zero_spline_extent")
    baked=bytearray(data)
    slices={}
    for offset in range(start,start+32*count,32):
        v=VERTEX.unpack_from(data,offset)
        distance=v[i]
        if distance not in slices:
            slices[distance]=frame(s,(distance-low)/(high-low))
        origin,axis,right,up,sx,sy=slices[distance]
        out=[origin[a]+v[j]*sx*right[a]+v[k]*sy*up[a] for a in range(3)]
        normal=[v[3+i]*axis[a]+v[3+j]*right[a]/sx+v[3+k]*up[a]/sy for a in range(3)]
        VERTEX.pack_into(baked,offset,*out,*normal,*v[6:])
    points=memoryview(baked)[start:start+count*32].cast("f")
    return baked,[[fn(points[a::8]) for a in range(3)] for fn in (min,max)]


def run(write):
    scene=locations(PROJECT)[0].parent/"scene"
    folder=scene/"meshes"
    root=json.loads((scene/"world.json").read_bytes())
    bounds=json.loads((scene/"mesh-bounds.json").read_bytes())
    bounds={int(i):v for i,v in bounds.items() if int(i)<2000000}
    records=json.loads((folder/"mesh-index.json").read_bytes())
    counts=Counter()
    seen=set()
    cache={}
    digest=hashlib.sha256()
    for level in root["maps"]:
        for actor in level["actors"]:
            for part in actor["parts"]:
                if "spline" not in part:continue
                src=str(part["mesh"])
                index=part["spline_id"]
                require(type(index)==int and 0<index<=1000000 and index not in seen,"spline_id")
                seen.add(index)
                if src not in cache:
                    raw=(folder/(src+".fpm")).read_bytes()
                    require(hashlib.sha256(raw).hexdigest()==records[src]["sha256"],"source_digest")
                    cache[src]=raw
                target=2000000+index
                data,bounds[target]=deform(cache[src],part["spline"],bounds[int(src)])
                validate_mesh(data,records[src])
                path=folder/f"{target}.fpm"
                if write:publish(path,data)
                require(path.read_bytes()==data,"spline_mesh_mismatch")
                digest.update(struct.pack("<I",target))
                digest.update(hashlib.sha256(data).digest())
                counts.update(components=1,vertices=records[src]["vertices"],
                              triangles=records[src]["triangles"],bytes=len(data))
    counts.update(sources=len(cache),bounds=len(bounds))
    require(counts["components"]>0,"no_splines")
    bbox=json.dumps(bounds,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    if write:publish(scene/"mesh-bounds.json",bbox)
    require((scene/"mesh-bounds.json").read_bytes()==bbox,"spline_bounds_mismatch")
    digest.update(hashlib.sha256(bbox).digest())
    report={"schema":"foreplay.mounted_hyper_spline/1","sha256":digest.hexdigest(),"counts":dict(counts)}
    receipt=locations(PROJECT)[2].with_name("surface-spline.json")
    if write:receipt.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    require(json.loads(receipt.read_bytes())==report,"spline_receipt")
    print(dict(counts))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    run(cli.parse_args().write)
