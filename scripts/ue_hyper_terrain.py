#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extract placed height samples from a locally supplied Hyper landscape.

Mirrors FHeightmapAccessor (LandscapeEdit.h), LandscapeDataAccess::GetLocalHeight
(LandscapeDataAccess.h) and subsection addressing (LandscapeDataAccess.cpp).
Do not flatten edit layers over the actual combined landscape. Use the active
HeightmapTexture, read editor mip zero and require agreement across tile seams.
"""
import argparse
import array
import collections
import gzip
import hashlib
import json
import math
import sqlite3
import struct
import sys
from pathlib import Path

from ue_hyper_world import ARCHIVE, REPORT, atomic, check, attrs, digest
from ue_surface_mesh import Bundle, Reader, export_range, payload, properties, values

HEAD = struct.Struct("<8s6dII")
MAGIC=b"FPUE5LND"
MAX_CELLS=32000000

def texel(component_index, subsection_quads, component_quads):
    check(0<=component_index<=component_quads and component_quads>0 and subsection_quads>0 and component_quads%subsection_quads==0,"Bad tile index")
    return component_index+min(component_index//subsection_quads,component_quads//subsection_quads-1)

def bgra_delta(image,w,h):
    """Mirrors FImageCoreDelta::DoTransform (ImageCoreDelta.cpp) for BGRA8 mip zero."""
    check(0<w<=1024 and h>0 and w*h<=MAX_CELLS and len(image)==w*h*4,"Expected single-stripe delta image")
    cuts=max(1,w*h//32768)
    while cuts>512:cuts//=2
    interval=(h+cuts-1)//cuts
    # Sum byte lanes modulo 256. Split even and odd lanes so a carry can
    # never leak into the sample in the neighboring texel.
    mask=int.from_bytes(b"\xff\x00"*(2*w),"little")
    out=bytearray()
    prev=0
    for j in range(h):
        start=j*w*4
        line=int.from_bytes(image[start:start+w*4],"little")
        if j%interval:
            lo=((prev&mask)+(line&mask))&mask
            hi=(((prev>>8)&mask)+((line>>8)&mask))&mask
            line=lo|(hi<<8)
        out.extend(line.to_bytes(w*4,"little"))
        prev=line
    return out

def decode(bundle,owner,row):
    raw,decoder,h,_,_=bundle.package(owner)
    nodes=row["objects"]
    actor, = (n for n in nodes if n["class"] in ("Landscape", "LandscapeStreamingProxy"))
    props=attrs(actor)
    transform=attrs(nodes[props["RootComponent"]-1])
    position=transform.get("RelativeLocation",[0.]*3)
    scale=transform.get("RelativeScale3D",[1.]*3)
    check(not any(transform.get("RelativeRotation",[0.]*3)) and min(scale)>0,"Non-axis-aligned landscape")
    q=props["ComponentSizeQuads"]
    sub=props["SubsectionSizeQuads"]
    tiles=[attrs(nodes[i-1]) for i in props["LandscapeComponents"]]
    check(0<q<=2048 and 0<len(tiles)<=65535,"Invalid grid")
    lx=min(t.get("SectionBaseX",0) for t in tiles)
    ly=min(t.get("SectionBaseY",0) for t in tiles)
    width=max(t.get("SectionBaseX",0) for t in tiles)+q+1-lx
    height=max(t.get("SectionBaseY",0) for t in tiles)+q+1-ly
    check(4<=width*height<=MAX_CELLS,"Landscape too large")
    field=array.array("H",[0])*(width*height)
    valid=bytearray(width*height)
    textures={}
    stats=collections.Counter()
    offsets=[texel(x,sub,q) for x in range(q+1)]
    for tile in tiles:
        check(tile["SubsectionSizeQuads"]==sub and tile["ComponentSizeQuads"]==q,"Inconsistent component")
        tex=tile["HeightmapTexture"]
        check(0<tex<=len(nodes) and nodes[tex-1]["class"]=="Texture2D","Wrong heightmap")
        if tex not in textures:
            start,a,b,size=export_range(h,decoder,tex)
            image=values({"properties":properties(decoder,Reader(raw,start+a,start+b))})
            w,v=image["ImportedSize"]
            check(min(w,v)>0 and w*v<=MAX_CELLS,"Bad texture size")
            layer=bundle.unpack(payload(raw,raw[start+b:start+size]))
            check(len(layer)>=4*w*v,"Short height image")
            info=values(image["Source"])
            check(info["Format"]=="TSF_BGRA8","Heightmap needs BGRA8")
            mip=layer[:4*w*v]
            if info.get("CompressionFormat")=="TSCF_UEDELTA":
                mip=bgra_delta(mip,w,v)
                stats["delta_images"]+=1
            elif info.get("CompressionFormat","TSCF_None")!="TSCF_None":raise ValueError("Unknown landscape encoding")
            textures[tex]=(w,v,mip)
        w,v,layer=textures[tex]
        u0,v0=tile["HeightmapScaleBias"][2:4]
        ox,oy=round(w*u0),round(v*v0)
        check(0<=ox<w-offsets[-1] and 0<=oy<v-offsets[-1],"Height tile exceeds mip zero")
        x0,y0=tile.get("SectionBaseX",0)-lx,tile.get("SectionBaseY",0)-ly
        low,high=65535,0
        for j,ty in enumerate(offsets):
            base=(ty+oy)*w+ox
            index=(j+y0)*width+x0
            for i,tx in enumerate(offsets):
                slot=index+i
                b=(base+tx)*4
                # UE TSF_BGRA8: R is the most significant byte, G the least.
                value=layer[b+2]*256+layer[b+1]
                if valid[slot]:
                    check(field[slot]==value,"Mismatched neighboring component heights")
                    stats["seam_checks"]+=1
                field[slot]=value
                valid[slot]=1
                if value<low:low=value
                if value>high:high=value
        box=tile["CachedLocalBox"]
        check(box["min"][2]-0.01<=(low-32768)/128. and (high-32768)/128.<=box["max"][2]+0.01,"Height outside cooked bounds")
        stats["range_checks"]+=1
    check(all(valid),"Landscape has holes")
    if sys.byteorder!="little":field.byteswap()
    # Streaming proxy roots already carry SectionBase. Adding it again
    # would shift each chunk away from its actual world position.
    sx,sy=props.get("SectionBase",[0,0])
    body=HEAD.pack(MAGIC,position[0]+(lx-sx)*scale[0],position[1]+(ly-sy)*scale[1],position[2],*scale,width,height)+field.tobytes()
    stats.update(component_count=len(tiles),textures=len(textures),width=width,height=height,samples=len(field))
    return body,dict(stats)

def verify(raw):
    check(len(raw)>=HEAD.size,"Short terrain header")
    magic,*basis,w,h=HEAD.unpack_from(raw)
    check(magic==MAGIC and all(math.isfinite(x) for x in basis) and min(basis[-3:])>0,"Invalid terrain header")
    check(2<=min(w,h) and w*h<=MAX_CELLS and HEAD.size+2*w*h==len(raw),"Invalid terrain dimensions")
    return w,h

def assemble(origin,scale,pieces):
    """Lay out checked local landscape components by grid origin, including shared borders."""
    check(len(origin)==len(scale)==3 and all(math.isfinite(v) for v in (*origin,*scale)) and min(scale)>0 and pieces, "Invalid proxy layout")
    regions=[]
    width=height=0
    for raw in pieces:
        w,h=verify(raw)
        _,x,y,z,sx,sy,sz,_,_=HEAD.unpack_from(raw)
        check([sx,sy,sz]==list(scale) and z==origin[2], "Inconsistent proxy Z or spacing")
        u=(x-origin[0])/sx
        v=(y-origin[1])/sy
        check(math.isfinite(u) and math.isfinite(v), "Invalid proxy offset")
        i,j=round(u),round(v)
        check(i>=0 and j>=0 and abs(i-u)<1.e-6 and abs(j-v)<1.e-6, "Off-grid landscape proxy")
        width=max(width,w+i)
        height=max(height,h+j)
        # Shared corner or edge vertices are expected. Shared quads are
        # always corrupt, even for two identical 2x2 tiles with no inner vertex.
        for l,t,n,m,_ in regions:
            check(i+w-1<=l or l+n-1<=i or j+h-1<=t or t+m-1<=j,
                  "Overlapping landscape interiors")
        regions.append((i,j,w,h,memoryview(raw)[HEAD.size:]))
    check(width*height<=MAX_CELLS,"Too many world partition samples")
    # Two separated strips can cover every vertex yet leave an unowned
    # quad between them. Do not create a navigable bridge across that hole.
    check(sum((w-1)*(h-1) for _,_,w,h,_ in regions)==(width-1)*(height-1),
          "Unpopulated landscape cell")
    image=bytearray(2*width*height)
    valid=bytearray(width*height)
    touched=0
    for i,j,w,h,src in regions:
        for y in range(h):
            base=i+width*(j+y)
            block=src[y*w*2:(y+1)*w*2]
            seen=valid[base:base+w]
            if 1 in seen:
                for k,exists in enumerate(seen):
                    if exists:
                        check(y in (0,h-1) or k in (0,w-1),"Overlapping landscape interiors")
                        offset=2*(base+k)
                        check(image[offset:offset+2]==block[k*2:k*2+2],"Mismatched landscape proxy border")
                        touched+=1
            image[2*base:2*(base+w)]=block
            valid[base:base+w]=b"\1"*w
    check(all(valid),"Unpopulated landscape cell")
    return HEAD.pack(MAGIC,*origin,*scale,width,height)+image, touched

def partition(bundle,owner,actors,property_hash):
    owners=sorted({a["owner"] for a in actors if a["class"]=="LandscapeStreamingProxy"})
    check(len(owners)==64 and owner not in owners,"Unexpected number of landscape proxies")
    by_path={bundle.by_id[k][0]:k for k in [owner,*owners]}
    check(len(by_path)==1+len(owners),"Repeated height package")
    paths=tuple(p.encode() for p in by_path)
    rows={}
    sha=hashlib.sha256()
    with gzip.open(ARCHIVE/"properties/properties.jsonl.gz","rb") as stream:
        for line in stream:
            sha.update(line)
            if b"Landscape" in line[:512] or any(p in line[:300] for p in paths):
                row=json.loads(line)
                if row["path"] in by_path:
                    k=by_path[row["path"]]
                    check(k not in rows, "Duplicate landscape")
                    rows[k]=row
    check(sha.hexdigest()==property_hash and len(rows)==len(by_path), "Stale landscape properties")
    objects=rows[owner]["objects"]
    parent,=(n for n in objects if n["class"]=="Landscape")
    base=attrs(parent)
    anchor=attrs(objects[base["RootComponent"]-1])
    check(not any(anchor.get("RelativeRotation",[0.]*3)) and not base.get("LandscapeComponents"),"Expected streaming proxies only")
    origin=anchor["RelativeLocation"]
    scale=anchor["RelativeScale3D"]
    pieces=[]
    totals=collections.Counter()
    signatures=hashlib.sha256()
    for k in owners:
        row=rows[k]
        actor,=(n for n in row["objects"] if n["class"]=="LandscapeStreamingProxy")
        props=attrs(actor)
        check(all(props[key]==base[key] for key in ("LandscapeGuid","ComponentSizeQuads","SubsectionSizeQuads","GridSize")),"Incompatible landscape proxy")
        check(props["LandscapeActorRef"][-1].split(".")[-1]==parent["name"],"Foreign landscape reference")
        raw,counts=decode(bundle,k,row)
        x,y=props.get("SectionBase",[0,0])
        check(HEAD.unpack_from(raw)[1:3]==(origin[0]+x*scale[0],origin[1]+y*scale[1]), "Misplaced landscape proxy")
        check(verify(raw)==(base["GridSize"]+1,)*2,"Wrong streaming patch size")
        pieces.append(raw)
        signatures.update(struct.pack("<I",k)+bundle.by_id[k][2])
        totals.update({key:n for key,n in counts.items() if key not in ("height","width","samples")})
    raw,edges=assemble(origin,scale,pieces)
    w,h=verify(raw)
    totals.update(proxies=len(pieces),proxy_seams=edges,width=w,height=h,samples=w*h)
    return raw,{**dict(totals),"proxies_sha256":signatures.hexdigest()}

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--root",type=Path)
    cli.add_argument("--codec",type=Path)
    cli.add_argument("--verify",action="store_true")
    cli.add_argument("--partition",action="store_true",help="Cook the transfer destination on Map_Save_WorldPartition")
    cli.add_argument("--map",type=int,help="Cook a single-landscape map ID (e.g. 8875 for LI_Save)")
    cli.add_argument("--report",type=Path,help="Optional custom JSON receipt path")
    args=cli.parse_args()
    check(not (args.partition and args.map is not None),"Pass either --partition or --map")
    report=REPORT.with_name("landscape.json")
    file=ARCHIVE/"scene/terrain.fpl"
    src=json.loads((ARCHIVE/"scene/world.json").read_bytes())
    level=src["startup"]["ServerDefaultMap"]
    if args.partition:
        level=8873
        report=REPORT.with_name("landscape-8873.json")
        file=ARCHIVE/"scene/terrain-8873.fpl"
    elif args.map is not None:
        level=args.map
        report=ARCHIVE/f"scene/terrain-{level}.json"
        file=ARCHIVE/f"scene/terrain-{level}.fpl"
    if args.report is not None:
        report=args.report
    entries=[a["owner"] for m in src["maps"] if m["id"]==level for a in m["actors"] if a["class"]=="Landscape"]
    check(len(entries)==1,"Ambiguous terrain")
    owner=entries[0]
    if not args.verify:
        check(args.root and args.codec,"Supply --root and --codec")
        db=sqlite3.connect("file:"+str(ARCHIVE/"reference/index.sqlite")+"?mode=ro",uri=True)
        bundle=Bundle("hyper-gamedev-suite",args.root,args.codec,db)
        path=bundle.by_id[owner][0]
        expected=bundle.by_id[owner][2].hex()
        if args.partition:
            actors=next(m["actors"]for m in src["maps"] if m["id"]==level)
            raw,summary=partition(bundle,owner,actors,src["property_sha256"])
        else:
            row=None
            sha=hashlib.sha256()
            with gzip.open(ARCHIVE/"properties/properties.jsonl.gz","rb") as stream:
                for line in stream:
                    sha.update(line)
                    if path.encode() in line[:500]:
                        candidate=json.loads(line)
                        if candidate["path"]==path:row=candidate
            check(sha.hexdigest()==src["property_sha256"] and row,"Stale properties")
            raw,summary=decode(bundle,owner,row)
        verify(raw)
        meta={"schema":"foreplay.heightfield/1","sha256":digest(raw),"owner":owner,"source_sha256":expected,
              "map":level, "summary":summary,"bytes":len(raw)}
        atomic(file,raw)
        atomic(report,(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode())
    body=file.read_bytes()
    meta=json.loads(report.read_bytes())
    w,h=verify(body)
    check(meta["map"]==level and meta["owner"]==owner and meta["sha256"]==digest(body) and len(body)==meta["bytes"] and (w,h)==(meta["summary"]["width"],meta["summary"]["height"]),"Mismatched terrain")
    print(json.dumps(meta,sort_keys=True))

if __name__=="__main__":main()
