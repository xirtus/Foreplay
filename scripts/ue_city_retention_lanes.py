#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read editor traffic topology directly, without instantiating a map.

Mirrors FZoneGraphStorage, FZoneLaneData and FZoneLaneLinkData in ZoneGraphTypes.h.
Retain local centerlines, frames, widths, tag masks, progressions and links.
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import struct
import zlib
from ue_city_retention import artifact,database,digest,inflate,report,require,source,write
from ue_surface_mesh import Reader,SurfaceDecoder,decode,export_range,object_class,values

ZONE=struct.Struct("<5I")
LANE=struct.Struct("<f6IHH")
EDGE=struct.Struct("<IBB")
POINT=struct.Struct("<3d6ff")
HEAD=struct.Struct("<8s5I")
MAGIC=b"FPCITYLN"
TYPES=["Incoming","Outgoing","Adjacent"]
LIMIT=45_000_000


def headers(dec,c):
    while tag:=dec.tag(c):
        yield tag,c.sub(tag["size"])


def array(dec,fields,name,kind):
    prop,c=fields[name]
    n=c.i()
    require(prop["type"]=="ArrayProperty" and 0<n<=1000000,"array count")
    if kind!="float":
        tag=dec.tag(c)
        require(tag["name"]==name and tag["params"][0][0]==kind and tag["size"]==c.remaining(),"array type")
    else:require(prop["params"][0][0]=="FloatProperty","float array")
    return n,c


def structures(dec,fields,name,kind):
    n,c=array(dec,fields,name,kind)
    for _ in range(n):
        dec.budget=128
        yield values({"properties":dec.properties(c)})
    require(not c.remaining(),"structure extent")


def extract(db,root,i):
    data=source(db,root,i)
    pkg=decode(*db.execute("SELECT metadata,digest FROM objects WHERE id=?",(i,)).fetchone())
    pkg["file_size"]=len(data)
    dec=SurfaceDecoder(pkg)
    h=data[:pkg["summary"]["header_bytes"]]
    dec.header(h)
    require(dec.version in (1004,1010),"unsupported ZoneGraph version")
    indexes=[j for j,e in enumerate(pkg["exports"],1) if object_class(pkg,e[0])=="ZoneGraphData"]
    require(len(indexes)==1,"storage owner")
    start,a,b,_=export_range(h,dec,indexes[0])
    outer=dict((t["name"],c) for t,c in headers(dec,Reader(data,start+a,start+b)))
    fields={t["name"]:(t,c) for t,c in headers(dec,outer["ZoneStorage"])}
    zones=bytearray()
    for z in structures(dec,fields,"Zones","ZoneData"):
        zones.extend(ZONE.pack(z["LanesBegin"],z["LanesEnd"],z["BoundaryPointsBegin"],z["BoundaryPointsEnd"],values(z["Tags"])["Mask"]))
    lanes=bytearray()
    for v in structures(dec,fields,"Lanes","ZoneLaneData"):
        lanes.extend(LANE.pack(v["Width"],values(v["Tags"])["Mask"],v["PointsBegin"],v["PointsEnd"],
                               v["LinksBegin"],v["LinksEnd"],v["ZoneIndex"],v["StartEntryId"],v["EndEntryId"]))
    links=bytearray()
    for link in structures(dec,fields,"LaneLinks","ZoneLaneLinkData"):
        kind=link["Type"].split("::")[-1]
        links.extend(EDGE.pack(link["DestLaneIndex"],TYPES.index(kind),link["Flags"]))
    streams=[]
    for name in ("LanePoints","LaneUpVectors","LaneTangentVectors","LanePointProgressions"):
        floats=name=="LanePointProgressions"
        n,c=array(dec,fields,name,"float" if floats else "Vector")
        require(c.remaining()==n*(4 if floats else 24),"vector extent")
        streams.append(c)
    points=bytearray()
    for _ in range(n):
        points.extend(POINT.pack(*streams[0].unpack("3d"),*streams[1].unpack("3d"),*streams[2].unpack("3d"),streams[3].unpack("f")[0]))
    require(not any(c.remaining() for c in streams),"point alignment")
    nb,c=array(dec,fields,"BoundaryPoints","Vector")
    require(c.remaining()==24*nb,"boundary extent")
    return zlib.compress(HEAD.pack(MAGIC,len(zones)//ZONE.size,len(lanes)//LANE.size,
        len(links)//EDGE.size,n,nb)+zones+lanes+links+points+memoryview(data)[c.pos:c.stop],2)


def verify(block):
    raw=inflate(block,LIMIT)
    magic,nz,nl,ne,np,nb=HEAD.unpack_from(raw)
    require(magic==MAGIC and min(nz,nl,ne,np,nb)>0,"graph shape")
    r=Reader(raw,HEAD.size)
    def table(fmt,count):
        buf=r.sub(fmt.size*count)
        return memoryview(raw)[buf.pos:buf.stop]
    zones=table(ZONE,nz)
    lanes=table(LANE,nl)
    edges=table(EDGE,ne)
    points=table(POINT,np)
    boundary=table(struct.Struct("<3d"),nb)
    require(not r.remaining() and all(math.isfinite(x) for x, in struct.iter_unpack("<d",boundary)),"boundary table")
    stats=Counter(graphs=1,zones=nz,lanes=nl,links=ne,lane_points=np,boundary_points=nb)
    prev_l=prev_b=0
    for zone,(start,end,b0,b1,_) in enumerate(ZONE.iter_unpack(zones)):
        require(start==prev_l and start<=end<=nl and prev_b==b0 and b0<=b1<=nb,"zone ranges")
        for lane in range(start,end):
            require(LANE.unpack_from(lanes,lane*LANE.size)[6]==zone,"zone owner")
        prev_l,prev_b=end,b1
    require((prev_l,prev_b)==(nl,nb),"zone coverage")
    incoming=set()
    outgoing=set()
    prev_p=prev_e=0
    for lane,(width,tags,p,q,a,b,zone,_,_) in enumerate(LANE.iter_unpack(lanes)):
        require(0<width<1e6 and prev_p==p and p+2<=q<=np and prev_e==a and a<=b<=ne and zone<nz,"lane ranges")
        prev_p,prev_e=q,b
        # Config/DefaultPlugins.ini traffic lane filters and MassCrowd.CrowdTag
        if tags&2 and not tags&8:stats["traffic"]+=1
        if tags&8:stats["crowd"]+=1
        if tags&82==82 and not tags&680:stats["intersections"]+=1
        if tags&520==520:stats["crosswalks"]+=1
        progress=0.
        for j in range(p,q):
            point=POINT.unpack_from(points,j*POINT.size)
            require(all(map(math.isfinite,point)) and point[-1]>=progress,"nonmonotone lane")
            progress=point[-1]
        for j in range(a,b):
            dst,kind,_=EDGE.unpack_from(edges,j*EDGE.size)
            require(dst<nl and kind<3,"link destination")
            stats[TYPES[kind]]+=1
            if kind==0:incoming.add((dst,lane))
            if kind==1:outgoing.add((lane,dst))
    require((prev_p,prev_e)==(np,ne),"lane coverage")
    stats["bilateral_lane_pairs"]=len(outgoing&incoming)
    stats["unmatched_lane_pairs"]=len(outgoing^incoming)
    return stats


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    counts=Counter()
    files={}
    with database() as db:
        for i, in db.execute("SELECT id FROM files WHERE class='ZoneGraphData' ORDER BY size"):
            name=f"lanes-{i}.bin"
            if args.root:
                data=extract(db,args.root,i)
                verify(data)
                write(name,data,LIMIT)
            path=artifact(name)
            require(path.stat().st_size<LIMIT,"lane cache size")
            data=path.read_bytes()
            stats=verify(data)
            counts.update(stats)
            counts["bytes"]+=len(data)
            files[str(i)]={"sha256":digest(data),"counts":dict(stats)}
    require(len(files)==2 and counts["bytes"]<LIMIT,"lane coverage")
    report("lanes",dict(schema="foreplay.city-lanes/1",counts=dict(counts),files=files),args.root)


if __name__=="__main__":
    main()
