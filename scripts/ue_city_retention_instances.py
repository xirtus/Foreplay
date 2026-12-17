#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compact world-partition placement measurements. No mesh or texture content.

Mirrors UInstancedStaticMeshComponent::Serialize (InstancedStaticMesh.cpp).
Editor ISM streams are linked to owner file and component export. Component
transforms, mesh bindings and actor descriptors stay in the property archive.
No inference from bounds, HLOD substitution or automatic world-space flattening.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import zlib

from ue_city_retention import artifact,database,digest,inflate,report,require,write,DOC,VAULT
from ue_city_properties import values
from ue_hyper_world import native_tail
from ue_surface_mesh import EXCLUDED

MAGIC=b"FPISM003"
HEAD=struct.Struct("<IIII")
ENTRY=struct.Struct("<16d")
AFFINE=struct.Struct("<12f")
CAP=680_000_000
TYPES=("InstancedStaticMeshComponent","HierarchicalInstancedStaticMeshComponent","FoliageInstancedStaticMeshComponent")


def native(tail):
    # Require a single compatible pair of BulkSerialize headers. Reject
    # coincidental matches inside zero-filled matrices or custom data.
    head=bytes(tail[:259])
    needle=struct.pack("<i",ENTRY.size)
    p=head.find(needle)
    streams=[]
    while 0<=p<=len(tail)-8:
        n=struct.unpack_from("<i",tail,p+4)[0]
        end=p+8+n*ENTRY.size
        if 0<=n<=1000000 and end+8<=len(tail):
            width,count=struct.unpack_from("<ii",tail,end)
            if width==4 and 0<=count and end+8+4*count<=len(tail):
                streams.append((n,tail[p+8:end],tail[end+8:end+8+4*count]))
        p=head.find(needle,p+1)
    require(len(streams)==1,"ambiguous instance stream")
    return streams[0]


def project(tail):
    n,rows,custom=native(tail)
    result=bytearray(n*AFFINE.size)
    for j,m in enumerate(ENTRY.iter_unpack(rows)):
        require(m[3::4]==(0.,0.,0.,1.) and all(map(math.isfinite,m)),"not affine")
        AFFINE.pack_into(result,j*AFFINE.size,*m[0:3],*m[4:7],*m[8:11],*m[12:15])
    # Attribute streams have independent scalar stride. Preserve technical
    # values, do not infer material semantics from an untyped channel.
    require(not len(custom) or n>0 and len(custom)%(4*n)==0,"custom stride")
    return n,result,custom


def collect(db,root):
    lookup={name:(i,n,sha) for i,name,n,sha in db.execute("SELECT id,path,size,sha256 FROM files")}
    stream=zlib.compressobj(2)
    packed=bytearray()
    stats=Counter()
    faults=Counter()
    records=bytearray()
    sha=hashlib.sha256()
    with gzip.open(VAULT/"properties/properties.jsonl.gz","rb") as f:
        for line in f:
            sha.update(line)
            if b'"group":"external_actors"' not in line[:512] or b'InstancedStaticMeshComponent"' not in line:continue
            row=json.loads(line)
            nodes=[o for o in row["objects"] if o["class"] in TYPES]
            if not nodes:continue
            name=row["path"]
            if EXCLUDED.search(name):
                stats["filtered_components"]+=len(nodes)
                continue
            owner,size,file_sha=lookup[name]
            raw=None
            for o in nodes:
                stats["components"]+=1
                if o.get("other_bytes",0)==0:
                    stats["no_tail"]+=1
                    continue
                if raw is None:
                    p=root/name
                    require(p.resolve().is_relative_to(root) and not p.is_symlink() and
                            p.stat().st_size==size and size<420_000_000,"placement path")
                    raw=p.read_bytes()
                    require(hashlib.sha256(raw).digest()==file_sha,"placement digest")
                    stats["source_files"]+=1
                    if stats["source_files"]%20000==0:print("read",stats["source_files"],len(packed),flush=True)
                tail=native_tail(raw,o)
                if len(tail)<=40 and not any(tail):
                    stats["no_override"]+=1
                    continue
                # UHierarchicalInstancedStaticMeshComponent::Serialize follows
                # the unmodified parent component with an acceleration tree.
                if o["class"]=="HierarchicalInstancedStaticMeshComponent" and len(tail)>=28 and not any(tail[:20]):
                    width,count=struct.unpack_from("<ii",tail,20)
                    if width==64 and count>=0 and 28+width*count==len(tail):
                        stats["cluster_only"]+=1
                        stats["cluster_nodes"]+=count
                        continue
                try:n,affine,custom=project(tail)
                except (ValueError,OverflowError) as e:
                    stats["unresolved"]+=1
                    faults[row["version"],len(tail),str(e)]+=1
                    continue
                records.extend(HEAD.pack(owner,o["id"],n,len(custom)//4))
                records.extend(affine)
                records.extend(custom)
                stats.update(streams=1,instances=n,custom_floats=len(custom)//4,empty=int(n==0))
                if "StaticMesh" in values(o):stats["explicit_mesh"]+=1
                if len(records)>=2**20:
                    packed.extend(stream.compress(records))
                    records.clear()
                    require(len(packed)<CAP,"placement budget")
    ref=json.loads((DOC/"property-index.json").read_bytes())
    require(sha.hexdigest()==ref["uncompressed_sha256"],"property vault digest")
    if faults:print("unresolved groups",faults.most_common(12),flush=True)
    print("source counts",dict(stats),flush=True)
    packed.extend(stream.compress(records))
    packed.extend(stream.flush())
    summary=json.dumps(stats,sort_keys=True,separators=(",",":")).encode()
    return MAGIC+struct.pack("<I",len(summary))+summary+packed


def verify(db,blob):
    require(blob.startswith(MAGIC),"cache format")
    n=struct.unpack_from("<I",blob,8)[0]
    require(0<n<4096,"summary length")
    stats=json.loads(blob[12:12+n])
    eligible={i:exports for i,exports in db.execute("SELECT id,exports FROM files WHERE path LIKE '%__ExternalActors__%'")}
    cache=inflate(memoryview(blob)[12+n:],1_500_000_000)
    pos=0
    streams=instances=empty=attributes=0
    seen=set()
    while pos<len(cache):
        owner,ref,count,custom=HEAD.unpack_from(cache,pos)
        pos+=HEAD.size
        require(0<ref<=eligible.get(owner,0) and (owner,ref) not in seen,"component identity")
        seen.add((owner,ref))
        end=pos+count*AFFINE.size
        require(count<=1_000_000 and end<=len(cache),"invalid transform count")
        require(all(map(math.isfinite,memoryview(cache)[pos:end].cast("f"))),"invalid transform")
        streams+=1
        instances+=count
        empty+=int(count==0)
        attributes+=custom
        require(not custom or count>0 and custom%count==0,"attribute count")
        pos=end+custom*4
        require(pos<=len(cache),"attribute extent")
    require(attributes==stats["custom_floats"] and (streams,instances,empty)==(stats["streams"],stats["instances"],stats["empty"]),"component totals")
    require(sum(stats.get(k,0) for k in ("no_tail","no_override","cluster_only","streams","unresolved"))==stats["components"],"missing components")
    return {"schema":"foreplay.city-placements/3","counts":stats,"sha256":digest(blob),"bytes":len(blob)}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path)
    args=cli.parse_args()
    with database() as db:
        name="partition.bin"
        if args.root:
            block=collect(db,args.root.resolve())
            write(name,block,CAP)
            del block
        path=artifact(name)
        require(path.stat().st_size<CAP,"placement size")
        report("placements",verify(db,path.read_bytes()),args.root)


if __name__=="__main__":
    main()
