#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Project native RuleProcessor attribute tables to private, typed columns.

Mirrors UPointCloudImpl::Serialize and UPointCloudView's metadata join roles.
Point transforms and numeric attributes stay private. Categorical strings,
including all asset paths, become opaque equality tokens. No SQL is copied.
"""
import argparse
from array import array
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import zlib

from ue_city_retention import artifact,database,digest,inflate,report,require,source,write
from ue_city_retention_codec import immutable,unpack

HEADER=struct.Struct("<8sII")
MAGIC=b"FPRULE01"
POINT=struct.Struct("<10d")
BUDGET=150_000_000
KEY=re.compile(r"[a-zA-Z_][a-zA-Z0-9._]*")
NUMBER=re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")


def token(s):
    require(isinstance(s,str) and len(s)<16384,"invalid metadata")
    if NUMBER.fullmatch(s) and math.isfinite(float(s)):
        return s
    return "#"+hashlib.sha256(s.encode()).hexdigest()[:32]


def dictionary(db,name,key):
    items=[]
    for i,text in db.execute(f"SELECT rowid,{key} FROM {name} ORDER BY rowid"):
        require(i==len(items)+1,"non-contiguous dictionary")
        items.append(text if name=="AttributeKeys" else token(text))
    return items


def project(db):
    require(db.execute("PRAGMA quick_check(1)").fetchone()==("ok",),"database quick check")
    core=("Vertex","AttributeKeys","AttributeValues","VertexToAttribute")
    tables={r[1] for r in db.execute("PRAGMA table_list") if r[2]=="table"}
    require(set(core)<=tables,"required base tables")
    keys=dictionary(db,"AttributeKeys","Name")
    vals=dictionary(db,"AttributeValues","Value")
    require(len(set(vals))==len(vals) and all(KEY.fullmatch(k) for k in keys),"invalid dictionary")
    n=db.execute("SELECT count(*) FROM Vertex").fetchone()[0]
    k=len(keys)
    require(1<=n<=1000000 and 1<=k<=64 and n*k<10000000 and len(vals)<=1000000,"table size")
    meta=json.dumps([keys,vals],separators=(",",":")).encode()
    out=bytearray(HEADER.pack(MAGIC,n,len(meta))+meta)
    query="SELECT rowid,x,y,z,nx,ny,nz,nw,sx,sy,sz,ObjectId,u,v FROM Vertex ORDER BY rowid"
    for seq,row in enumerate(db.execute(query),1):
        require(row[0]==seq and row[-3:]==(1,0.,0.),"unsupported vertex schema")
        out.extend(POINT.pack(*row[1:11]))
    # Native attribute IDs start at 1. A zero left in a column is a hole.
    table=array("I",[0])*(n*k)
    for pos,key,value in db.execute("SELECT vertex_id,key_id,value_id FROM VertexToAttribute"):
        slot=(key-1)*n+pos-1
        require(1<=pos<=n and 1<=key<=k and 1<=value<=len(vals) and table[slot]==0,"invalid join")
        table[slot]=value
    require(0 not in table,"missing attribute")
    if sys.byteorder!="little":table.byteswap()
    out.extend(memoryview(table).cast("B"))
    return zlib.compress(out,2)


def read(blob):
    require(sys.byteorder=="little","requires little-endian host")
    raw=inflate(blob,BUDGET)
    magic,n,size=HEADER.unpack_from(raw)
    require(magic==MAGIC and 0<n<=1_000_000 and size<32_000_000,"cloud header")
    start=HEADER.size+size
    keys,vals=json.loads(raw[HEADER.size:start])
    require(len(keys)==len(set(keys)) and all(KEY.fullmatch(k) for k in keys),"key syntax")
    require(all(re.fullmatch(r"#[0-9a-f]{32}",v) or NUMBER.fullmatch(v) for v in vals),"value syntax")
    finish=start+n*POINT.size
    require(len(raw)==finish+4*n*len(keys),"cloud dimensions")
    coords=memoryview(raw)[start:finish]
    columns={}
    for i,name in enumerate(keys):
        p=finish+i*4*n
        column=memoryview(raw)[p:p+4*n].cast("I")
        require(1<=min(column)<=max(column)<=len(vals),"attribute range")
        columns[name]=column
    return n,coords,columns,vals


def verify(blob):
    n,coords,columns,vals=read(blob)
    counts=Counter(points=n,attributes=n*len(columns),dictionaries=len(vals),columns=len(columns))
    mirrored=hidden=0
    for m in POINT.iter_unpack(coords):
        require(all(map(math.isfinite,m)) and abs(sum(v*v for v in m[3:7])-1)<0.002,"rotation")
        sx,sy,sz=m[7:]
        mirrored+=int(sx*sy*sz<0)
        hidden+=int(sx==sy==sz==0)
    counts.update(mirrored=mirrored,zero_scale=hidden)
    if "Building_ID" in columns:
        counts["building_rows"]=n
        counts["distinct_building_ids_per_cloud"]=len(set(columns["Building_ID"]))
    if "lane_width" in columns:
        counts["street_traffic_rows"]=n
        counts["traffic_density_values_per_cloud"]=len(set(columns["traffic_density"]))
    if "IsFreeway" in columns:counts["freeway_traffic_rows"]=n
    return counts


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    files={}
    counts=Counter()
    with database() as db:
        for i, in db.execute("SELECT id FROM files WHERE class='PointCloudImpl' ORDER BY size"):
            name=f"cloud-{i}.bin"
            if args.root:
                data=source(db,args.root,i)
                sql=unpack(data)
                fingerprint=hashlib.sha1(sql).digest()==data[-24:-4]
                del data
                with closing(immutable(sql)) as cloud:
                    del sql
                    blob=project(cloud)
                require(counts["bytes"]+len(blob)<BUDGET,"cloud aggregate budget")
                write(name,blob,BUDGET)
                print("converted",i,len(blob),"stored SHA1 match",fingerprint,flush=True)
            path=artifact(name)
            require(path.stat().st_size+counts["bytes"]<BUDGET,"cloud size")
            block=path.read_bytes()
            stats=verify(block)
            counts.update(stats)
            counts.update(bytes=len(block),clouds=1)
            files[str(i)]={"sha256":digest(block),"counts":dict(stats)}
    require(len(files)==32,"missing cloud")
    report("clouds",dict(schema="foreplay.city-clouds/1",counts=dict(counts),files=files),args.root)


if __name__=="__main__":
    main()
