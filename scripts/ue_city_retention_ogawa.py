#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Read the 29 Houdini interchange point tables as technical measurements.

Join by source row order and swapped vertical axis to UE-native point records.
Never extract archive members to disk. Replace categorical values with tokens.
"""
import argparse
from array import array
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
import sys
from zipfile import ZipFile
import zlib

from ue_city_procedural import ARCHIVE,Ogawa,POD
from ue_city_retention import DOC,VAULT,artifact,digest,inflate,report,require,write
from ue_city_retention_clouds import POINT,read,token

LIMIT=85_000_000
HEAD=struct.Struct("<8sII")
MAGIC=b"FPOGWA01"


def sample(o,row):
    ref,flags,_=row
    child=o.group(ref)
    require(len(child)==2 and flags&3 in (2,3),"single sample required")
    body=o.record(child[0])
    require(len(body)>=16,"missing sample digest")
    return body[16:],o.record(child[1]),(flags>>4)&15


def project(raw):
    o=Ogawa(raw)
    info=o.schema()
    n=info["points"]
    top=o.root[2]
    for _ in range(2):top=o.group(top)[1]
    fields=o.properties(o.properties(o.group(top)[0])[".geom"][0])
    table=o.properties(fields[".arbGeomParams"][0])
    table.update(P=fields["P"],pointIds=fields[".pointIds"])
    directory={}
    out=bytearray()
    for key,row in table.items():
        if row[1]&3==0:
            parts=o.properties(row[0])
            values,dim,pod=sample(o,parts[".vals"])
            indices,_,idx=sample(o,parts[".indices"])
            require(pod==12 and idx==5 and len(indices)==4*n,"unsupported indirect column")
            index=indices.cast("I")
        else:
            values,dim,pod=sample(o,row)
            index=None
        if pod==12:
            count=int.from_bytes(dim,"little")
            require(values[-1]==0 and 0<count<=n,"string extent")
            labels=bytes(values[:-1]).decode().split("\0")
            require(len(labels)==count,"string count")
            if index is None:require(count==n,"direct label count")
            codes={}
            refs=[codes.setdefault(token(s),len(codes)) for s in labels]
            numbers=array("I",(refs[i] for i in index)) if index is not None else array("I",refs)
            directory[key]=["s",1,list(codes)]
            out.extend(memoryview(numbers).cast("B"))
        else:
            unit={10:"f",6:"i",7:"Q"}[pod]
            extent=3 if key=="P" else 1 if key=="pointIds" else info["attributes"][key]["components"]
            require(not dim and len(values)==n*POD[pod][1]*extent,"numeric extent")
            numbers=values.cast(unit)
            directory[key]=[unit,extent,[]]
            # Store numeric axes separately so the cache is a new columnar
            # measurement, independent of the interchange hierarchy.
            for axis in range(extent):out.extend(numbers[axis::extent].tobytes())
    header=json.dumps(directory,separators=(",",":")).encode()
    return zlib.compress(HEAD.pack(MAGIC,n,len(header))+header+out,2)


def verify(blob,info,clouds):
    buf=inflate(blob,LIMIT)
    magic,n,length=HEAD.unpack_from(buf)
    require(magic==MAGIC and n==info["points"],"table count")
    pos=HEAD.size+length
    directory=json.loads(buf[HEAD.size:pos])
    require(set(directory)==set(info["attributes"])|{"P","pointIds"},"column set")
    axes=[]
    stats=Counter(caches=1,points=n,attributes=len(directory)-2)
    for k,(ty,extent,labels) in directory.items():
        kind="I" if ty=="s" else ty
        require(kind in ("f","Q","i","I") and 1<=extent<=4,"storage type")
        for _ in range(extent):
            end=pos+n*struct.calcsize("<"+kind)
            require(end<=len(buf),"array extent")
            cells=memoryview(buf)[pos:end].cast(kind)
            if k=="P":axes.append(cells)
            if k=="pointIds":require(len(set(cells))==n,"duplicate point IDs")
            if ty=="s":
                require(max(cells)<len(labels),"invalid string reference")
                stats["categorical_cells"]+=n
            if ty=="f":require(all(map(math.isfinite,cells)),"nonfinite value")
            pos=end
    require(pos==len(buf) and len(axes)==3,"table alignment")
    candidates=[i for i,entry in clouds.items() if entry["counts"]["points"]==n]
    if candidates:
        require(len(candidates)==1,"ambiguous source table")
        paired=artifact("cloud-"+candidates[0]+".bin").read_bytes()
        require(digest(paired)==clouds[candidates[0]]["sha256"],"cloud receipt")
        _,coords,_,_=read(paired)
        same=sum((x,z,y)==row[:3] for x,y,z,row in zip(*axes,POINT.iter_unpack(coords)))
        stats.update(candidate_tables=1,exact_position_rows=same,other_position_rows=n-same)
    return stats


def convert(root,rows):
    path=VAULT/"code/reference.sqlite3"
    with path.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==json.loads((DOC/"code-index.json").read_bytes())["database_sha256"],"code index")
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        names={p:(size,h) for p,size,h in db.execute("SELECT path,bytes,sha256 FROM members WHERE kind='point_cache'")}
    require(set(names)==set(rows),"member coverage")
    zipfile=root/ARCHIVE
    require(zipfile.resolve().is_relative_to(root.resolve()) and not zipfile.is_symlink(),"zip path")
    with ZipFile(zipfile) as z:
        for seq,name in enumerate(sorted(rows)):
            size,h=names[name]
            require(z.getinfo(name).file_size==size<LIMIT,"sample size")
            data=z.read(name)
            require(digest(data)==h,"sample digest")
            write(f"ogawa-{seq}.bin",project(data),LIMIT)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    require(sys.byteorder=="little","byte order")
    tables=(VAULT/"code/procedural.json").read_bytes()
    require(digest(tables)==json.loads((DOC/"procedural-index.json").read_bytes())["private_sha256"],"schema index")
    rows=json.loads(tables)["clouds"]
    clouds=json.loads((DOC/"retention-clouds.json").read_bytes())["files"]
    if args.root:convert(args.root,rows)
    stats=Counter()
    files={}
    for seq,name in enumerate(sorted(rows)):
        p=artifact(f"ogawa-{seq}.bin")
        require(p.stat().st_size+stats["bytes"]<LIMIT,"cache budget")
        blob=p.read_bytes()
        counts=verify(blob,rows[name],clouds)
        stats.update(counts)
        stats["bytes"]+=len(blob)
        if "/sample/" in name:stats["sample_rows"]+=counts["points"]
        files[str(seq)]={"sha256":digest(blob),"counts":dict(counts)}
    require(len(files)==29,"point cache coverage")
    report("ogawa",{"schema":"foreplay.city-ogawa/1","counts":dict(stats),"files":files},args.root)


if __name__=="__main__":
    main()
