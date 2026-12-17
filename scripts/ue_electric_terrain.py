#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Private editor elevation measurements, no pixel buffers or mesh bodies.

Mirrors LandscapeDataAccess.h and FPCGPoint::Serialize (PCGPoint.cpp).
Source-free verification reconstructs every tile, checks terrain continuity,
and joins addresses to property metadata. Original textures stay in the project.
"""
import argparse
import array
from collections import Counter,defaultdict
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
import sys
import zlib

from ue_electric_biome import DOC,KEY,VAULT
from ue_surface_mesh import Bundle, Reader, export_range, payload, properties, publish, require, values
from ue_hyper_terrain import bgra_delta

MAGIC=b"FPELEV01"
RECEIPT=DOC/KEY/"elevation.json"
TARGET=VAULT/"measurements"/"elevation.bin"
QUADS=127
SIDE=QUADS+1
N=SIDE*SIDE


def compact_point(raw):
    # A count followed by one default attribute mask and an FTransform.
    # Reject any optional fields rather than guessing their layout.
    require(len(raw)==85,"point length")
    count,mask,*v=struct.unpack("<iB10d",raw)
    require(count==1 and mask==0 and all(map(math.isfinite,v)),"unsupported point")
    require(abs(sum(t*t for t in v[:4])-1)<1e-6,"point quaternion")
    return {"points":1,"optional_fields":0,"unit_scale":all(t==1. for t in v[7:])}


def source_block(bundle,owner):
    data,d,h,_,_=bundle.package(owner)
    def read(index,component):
        start,a,b,size=export_range(h,d,index)
        tags=properties(d,Reader(data,start+a,start+b))
        cstart,c0,c1,_=export_range(h,d,component)
        props=values({"properties":properties(d,Reader(data,cstart+c0,cstart+c1))})
        require(props["HeightmapTexture"]==index,"tile owner")
        box=props["CachedLocalBox"]
        image=values({"properties":tags})
        src=values(image["Source"])
        require(tuple(image["ImportedSize"])==(SIDE,SIDE) and src["Format"]=="TSF_BGRA8","height format")
        layer=bundle.unpack(payload(data,data[start+b:start+size]))
        require(len(layer)>=N*4 and src["CompressionFormat"]=="TSCF_UEDELTA","mip extent")
        pixels=bgra_delta(layer[:4*N],SIDE,SIDE)
        # Little-endian unsigned elevation is the G,R pair of each BGRA texel.
        field=bytearray(2*N)
        field[::2]=pixels[1::4]
        field[1::2]=pixels[2::4]
        return bytes(field),box["min"][2],box["max"][2]
    return read


def encoded(raw):
    require(len(raw)==N*2,"tile extent")
    return zlib.compress(raw,6)


def decoded(block):
    dec=zlib.decompressobj()
    data=dec.decompress(block,N*2+1)
    require(len(data)==N*2 and dec.eof and not dec.unused_data,"elevation frame")
    return data


def measure(tiles,terrain,props,data,stats,lo,hi):
    q=props["ComponentSizeQuads"]
    require(q==QUADS==props["SubsectionSizeQuads"] and props["NumSubsections"]==1,"tile grid")
    require(not any(props["HeightmapScaleBias"][2:]),"not standalone")
    cells=array.array("H")
    cells.frombytes(data)
    if sys.byteorder!="little":cells.byteswap()
    low,high=min(cells),max(cells)
    require(lo-0.01<=(low-32768)/128<=(high-32768)/128<=hi+0.01,"local bounds")
    grid=(props.get("SectionBaseX",0),props.get("SectionBaseY",0))
    require(grid not in tiles[terrain],"duplicate tile")
    tiles[terrain][grid]=(cells[:SIDE],cells[-SIDE:],cells[::SIDE],cells[SIDE-1::SIDE])
    stats["tiles"]+=1
    stats["samples"]+=len(cells)
    stats["nonflat_tiles"]+=int(high>low)
    stats["layers"]+=len(props["LayersData"])
    require(not props.get("WeightmapTextures") and not props.get("WeightmapLayerAllocations"),"active weights")
    for _,layer in props["LayersData"]:
        w=values(values(layer)["WeightmapData"])
        require(not w["Textures"] and not w["LayerAllocations"],"layer weights")
        stats["empty_weight_layers"]+=1


def seams(tiles,stats):
    for grid in tiles.values():
        xs={x for x,_ in grid}
        ys={y for _,y in grid}
        require(len(grid)==len(xs)*len(ys),"terrain holes")
        for (x,y),(top,_,left,_) in grid.items():
            if x!=min(xs):
                require(grid[x-QUADS,y][3]==left,"horizontal seam")
                stats["seam_pairs"]+=SIDE
            if y!=min(ys):
                require(grid[x,y-QUADS][1]==top,"vertical seam")
                stats["seam_pairs"]+=SIDE
        stats["unique_samples"]+=(len(xs)*QUADS+1)*(len(ys)*QUADS+1)
    stats["landscapes"]=len(tiles)


def scan(db,bundle):
    ids={path:i for i,path in db.execute("SELECT id,path FROM files")}
    if bundle:
        output=bytearray(MAGIC)
        point=None
    else:
        require(TARGET.stat().st_size<100_000_000,"cache size")
        output=TARGET.read_bytes()
        require(output.startswith(MAGIC),"cache magic")
        cursor=len(MAGIC)
        point=compact_point(struct.pack("<iB10d",1,0,*struct.unpack_from("<10d",output,cursor)))
        cursor+=80
    stats=Counter()
    tiles=defaultdict(dict)
    digest=hashlib.sha256()
    with gzip.open(VAULT/"properties/properties.jsonl.gz","rb") as f:
        for line in f:
            digest.update(line)
            if b'"class":"LandscapeComponent"' not in line and b'"name":"PointsToCreate"' not in line:continue
            row=json.loads(line)
            owner=ids[row["path"]]
            objs={o["id"]:o for o in row["objects"]}
            for o in objs.values():
                if o["class"]!="PCGCreatePointsSettings":continue
                if any(p["name"]=="PointsToCreate" and "opaque" in p for p in o["properties"]):
                    stats["point_arrays"]+=1
                    if bundle:
                        data,d,h,_,_=bundle.package(owner)
                        start,a,b,_=export_range(h,d,o["id"])
                        p=next(t for t in properties(d,Reader(data,start+a,start+b)) if t["name"]=="PointsToCreate")
                        raw=data[p["offset"]:p["offset"]+p["size"]]
                        point=compact_point(raw)
                        output[len(MAGIC):len(MAGIC)]=struct.pack("<10d",*struct.unpack("<iB10d",raw)[2:])
            proxies=[o for o in objs.values() if o["class"]=="LandscapeStreamingProxy"]
            if not proxies:continue
            require(len(proxies)==1,"proxy")
            prop=values(proxies[0])
            terrain=prop["LandscapeGuid"]
            read=source_block(bundle,owner) if bundle else None
            for ref in prop["LandscapeComponents"]:
                props=values(objs[ref])
                tid=props["HeightmapTexture"]
                require(objs[tid]["class"]=="Texture2D","height reference")
                if read:
                    field,lo,hi=read(tid,ref)
                    block=encoded(field)
                    output.extend(struct.pack("<IIIdd",owner,ref,len(block),lo,hi))
                    output.extend(block)
                else:
                    i,j,n,lo,hi=struct.unpack_from("<IIIdd",output,cursor)
                    cursor+=28
                    require((i,j)==(owner,ref) and 0<n<=N*3,"tile reference")
                    field=decoded(output[cursor:cursor+n])
                    cursor+=n
                measure(tiles,terrain,props,field,stats,lo,hi)
            stats["proxies"]+=1
    ref=json.loads((DOC/"rewrite-source-audit/properties"/f"{KEY}.json").read_bytes())
    require(digest.hexdigest()==ref["uncompressed_sha256"] and stats["point_arrays"]==1,"property source")
    seams(tiles,stats)
    require(stats["tiles"]==2064 and point,"incomplete")
    if bundle:
        require(len(output)<100_000_000,"cache exceeds budget")
        publish(TARGET,output)
    else:require(cursor==len(output),"trailing data")
    return {"schema":"foreplay.electric-elevation/1","counts":stats,"bytes":len(output),
            "point":point,"sha256":hashlib.sha256(output).hexdigest()}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    cli.add_argument("--codec",type=Path)
    args=cli.parse_args()
    index=VAULT/"reference/index.sqlite"
    ref=json.loads((DOC/"rewrite-source-audit/indices"/f"{KEY}.json").read_bytes())
    with index.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==ref["database"]["sha256"],"index digest")
    require(TARGET.resolve().is_relative_to(VAULT.resolve()) and not TARGET.is_symlink(),"cache path")
    with closing(sqlite3.connect(index.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        if args.root:
            require(args.codec and args.codec.is_file(),"codec")
            TARGET.parent.mkdir(exist_ok=True,mode=0o700)
            report=scan(db,Bundle(KEY,args.root,args.codec,db))
            require(report==scan(db,None),"elevation round trip")
            RECEIPT.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
        report=scan(db,None)
        require(report==json.loads(RECEIPT.read_bytes()),"elevation receipt")
        print(report["bytes"],dict(report["counts"]))


if __name__=="__main__":
    main()
