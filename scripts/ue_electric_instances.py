#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Private, compact editor placement measurements. No meshes or artwork.

Mirrors UInstancedStaticMeshComponent::Serialize in InstancedStaticMesh.cpp.
Only retain local affine columns, joined to the existing property vault via
owner package ID and export ID. No claim that all assemblies run together.
"""
import argparse
from collections import Counter
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
import zlib

from ue_electric_biome import DOC,KEY,VAULT
from ue_surface_mesh import EXCLUDED,publish,require
from ue_hyper_world import native_tail

TARGET=VAULT/"measurements"/"instances.bin"
RECEIPT=DOC/KEY/"instances.json"
MAGIC=b"FPEINST1"
HEADER=struct.Struct("<IIII")
MATRIX=struct.Struct("<16d")
# 3 translation floats, 3x3 orientation/scale halfs. 30 bytes instead of 128.
LOCAL=struct.Struct("<3f9e")
CLASSES={"InstancedStaticMeshComponent","HierarchicalInstancedStaticMeshComponent",
         "FoliageInstancedStaticMeshComponent"}


def stream(tail):
    # Validate both bulk-array headers. Zeros inside an affine matrix can
    # otherwise look like a second, empty stream with a plausible stride.
    head=bytes(tail[:259])
    needle=struct.pack("<i",MATRIX.size)
    candidates=[]
    p=head.find(needle)
    while 0<=p<=len(tail)-8:
        n=struct.unpack_from("<i",tail,p+4)[0]
        end=p+8+n*MATRIX.size
        if 0<=n<=100000 and end+8<=len(tail):
            width,count=struct.unpack_from("<ii",tail,end)
            if width==4 and 0<=count and end+8+4*count<=len(tail):
                candidates.append((n,tail[p+8:end]))
        p=head.find(needle,p+1)
    require(len(candidates)==1,"ambiguous native instance arrays")
    return candidates[0]


def pack(tail):
    n,rows=stream(tail)
    block=bytearray(n*LOCAL.size)
    for i,m in enumerate(MATRIX.iter_unpack(rows)):
        require(m[3::4]==(0.,0.,0.,1.) and all(map(math.isfinite,m)),"invalid editor transform")
        LOCAL.pack_into(block,i*LOCAL.size,*m[12:15],*m[:3],*m[4:7],*m[8:11])
    return n,zlib.compress(block,1)


def check(block,n):
    require(n<=100000,"oversize placement table")
    dec=zlib.decompressobj()
    rows=dec.decompress(block,n*LOCAL.size+1)
    require(len(rows)==n*LOCAL.size and dec.eof and not dec.unused_data,"invalid placement stream")
    for m in LOCAL.iter_unpack(rows):
        require(all(map(math.isfinite,m)),"invalid compact transform")


def scan(db,root=None):
    records={path:(i,size,sha) for i,path,size,sha in db.execute("SELECT id,path,size,sha256 FROM files")}
    digest=hashlib.sha256()
    stats=Counter()
    if root:output=bytearray(MAGIC)
    else:
        require(TARGET.stat().st_size<170_000_000,"cache size")
        output=TARGET.read_bytes()
        require(output.startswith(MAGIC),"stream magic")
        pos=len(MAGIC)
    with gzip.open(VAULT/"properties/properties.jsonl.gz","rb") as f:
        for line in f:
            digest.update(line)
            if b'InstancedStaticMeshComponent"' not in line:continue
            row=json.loads(line)
            nodes=[o for o in row["objects"] if o["class"] in CLASSES]
            if not nodes:continue
            name=row["path"]
            if EXCLUDED.search(name):
                stats["filtered_components"]+=len(nodes)
                continue
            owner,size,sha=records[name]
            stats["packages"]+=1
            if root:
                file=root/name
                require(file.resolve().is_relative_to(root) and not file.is_symlink()
                        and file.stat().st_size==size,"placement source")
                raw=file.read_bytes()
                require(hashlib.sha256(raw).digest()==sha,"placement digest")
            for node in nodes:
                if root:
                    n,block=pack(native_tail(raw,node))
                    output.extend(HEADER.pack(owner,node["id"],n,len(block)))
                    output.extend(block)
                    require(len(output)<170_000_000,"cache budget")
                else:
                    i,j,n,length=HEADER.unpack_from(output,pos)
                    pos+=HEADER.size
                    require((i,j)==(owner,node["id"]) and pos+length<=len(output),"placement index")
                    check(output[pos:pos+length],n)
                    pos+=length
                stats.update(components=1,instances=n,empty=int(n==0))
    ref=json.loads((DOC/"rewrite-source-audit/properties"/f"{KEY}.json").read_bytes())
    require(digest.hexdigest()==ref["uncompressed_sha256"],"stale properties")
    if root:publish(TARGET,output)
    else:require(pos==len(output),"placement trailing bytes")
    return {"schema":"foreplay.electric-instances/1","counts":stats,"bytes":len(output),
            "sha256":hashlib.sha256(output).hexdigest()}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    index=VAULT/"reference/index.sqlite"
    ref=json.loads((DOC/"rewrite-source-audit/indices"/f"{KEY}.json").read_bytes())
    with index.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==ref["database"]["sha256"],"index digest")
    require(TARGET.resolve().is_relative_to(VAULT.resolve()) and not TARGET.is_symlink(),"cache path")
    with closing(sqlite3.connect(index.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        if args.root:
            TARGET.parent.mkdir(exist_ok=True,mode=0o700)
            report=scan(db,args.root.resolve())
            print("measurements",report["bytes"],dict(report["counts"]),flush=True)
            require(report==scan(db),"placement round trip")
            RECEIPT.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
        report=scan(db)
        require(report==json.loads(RECEIPT.read_bytes()),"placement receipt")
        print("verified",report["bytes"],dict(report["counts"]))


if __name__=="__main__":
    main()
