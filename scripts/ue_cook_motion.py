#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bake private native animation data from a supplied project.

Default mode covers live Hyper bindings. --library builds an additional
compressed, source-independent study bank of all eligible indexed channels.
--activate regenerates live bindings from that bank without Fab or the worker.
Neither mode distributes clips or duplicates the editor objects. A live bank
is never updated by a library build. Use --verify with no source directory
to check every packet, manifest, original file identity and index offline.
--verify with a source directory compares each live packet to an in-memory
recook from the verified original. Neither verification mode writes files.

Mirrors the animation editor channel boundaries in ue_motion_mount.py.
The Rust worker uses the same parser and sampler as foreplay-player.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import zlib
from ue_hyper_world import BASE, atomic, check, data, digest, read_checked
from ue_surface_nodes import EXCLUDED

HYPER="hyper-gamedev-suite"
PROJECTS=[HYPER,"moores-rpg","lyra-starter-game","voyager-fps","city-sample-5.9"]
LIMIT=64<<20

def bindings(node):
    if isinstance(node,dict):
        if "path" in node and "index" in node:
            yield node
        for value in node.values(): yield from bindings(value)
    elif isinstance(node,list):
        for value in node: yield from bindings(value)

def select(bank,library):
    catalog=json.loads((bank/"catalog.json").read_bytes())
    check(catalog["schema"]=="foreplay.motion-mount/1","unknown catalog revision")
    allrows={}
    for kind,field,suffix in [(1,"clips","fpclip"),(2,"curves","fpcurves")]:
        for row in catalog[field]:
            index=row["index"]
            check(index==f"{int(row['file_id'])}.{suffix}" and index not in allrows,"bad or duplicate index")
            if not EXCLUDED.search(row["path"]): allrows[index]=(kind,row)
    if library:
        return sorted(allrows.values(),key=lambda pair:(pair[1]["file_id"], pair[0]))
    wanted=set()
    for file in sorted(bank.glob("*.json")):
        if not re.fullmatch(r"(?:\d+|actor|outfit\d+|traversal|sliding|roll|action-layers|residents|wardrobe|doe|treasure)\.json",file.name): continue
        for row in bindings(json.loads(file.read_bytes())):
            name=row["index"]
            check(name in allrows and allrows[name][1]["path"]==row["path"],"binding absent from catalog "+name)
            wanted.add(name)
    check(wanted,"no motion bindings")
    return [allrows[k] for k in sorted(wanted)]

def crc(b): return zlib.crc32(b)&0xffffffff

def validate(kind,index,packet):
    check(16<len(packet)<=LIMIT,"native motion length")
    magic,key,payload=struct.unpack_from("<8sII",packet)
    check(magic==(b"FPPOSE01" if kind==1 else b"FPCTRL01") and key==crc(index) and payload==crc(packet[16:]),"stale or damaged native channel")

def run(worker,kind,index,raw):
    check(0<len(index)<=4<<20 and 0<len(raw)<=128<<20,"channel input limit")
    worker.stdin.write(struct.pack("<BII",kind,len(index),len(raw)))
    worker.stdin.write(index)
    worker.stdin.write(raw)
    worker.stdin.flush()
    result=worker.stdout.read(4)
    check(len(result)==4,"motion worker exited")
    n=struct.unpack("<I",result)[0]
    check(16<n<=LIMIT,"invalid packet size")
    packet=worker.stdout.read(n)
    check(len(packet)==n,"short worker reply")
    return packet

def unpack(body):
    obj=zlib.decompressobj()
    packet=obj.decompress(body,LIMIT+1)
    check(len(packet)<=LIMIT and obj.eof and not obj.unused_data and not obj.unconsumed_tail,"invalid compressed bank")
    return packet

def verified_library(bank,public,identity):
    folder=bank/"library"
    check(not folder.is_symlink(),"nonlocal study bank")
    receipt=json.loads((public/"motion-library.json").read_bytes())
    body=(folder/"manifest.json").read_bytes()
    check(digest(body)==receipt["manifest_sha256"],"changed study bank")
    state=json.loads(body)
    check(state["mode"]=="library" and state["schema"]=="foreplay.native_motion/1" and state["identity"]==identity,"wrong study bank")
    return state["records"]

def activate(bank,records,name,index,source):
    path=bank/"library"/(name+".fp.z")
    check(name in records,"missing stored clip "+name)
    src,idx,payload,stored,size=records[name]
    check(src==source and digest(index)==idx,"changed clip binding")
    check(path.is_file() and not path.is_symlink() and path.stat().st_size==size<=LIMIT+65536,"bad stored length")
    body=path.read_bytes()
    check(digest(body)==stored,"changed compressed channel")
    packet=unpack(body)
    check(digest(packet)==payload,"changed decoded channel")
    return packet

def process(db,bank,dest,jobs,library,root,worker,stored=None,*,compare=False):
    records={}
    raw_total=stored_total=packet_total=posed=curves=0
    previous_id=None
    for kind,row in jobs:
        name=row["index"]
        try:
            info=db.execute("select id,path,sha256,size from files where id=?", (row["file_id"],)).fetchone()
            check(info and info["path"]==row["path"] and info["size"]<=128<<20,"catalog mismatch")
            src=bank/name
            check(src.is_file() and not src.is_symlink() and src.stat().st_size<=4<<20,"invalid index file")
            index=src.read_bytes()
            out=dest/(name+(".fp.z" if library else ".fp"))
            check(not out.is_symlink(),"native motion symlink")
            if previous_id!=info["id"]:
                raw_total+=info["size"]
                if worker: raw=read_checked(root,info)
                previous_id=info["id"]
            if stored is not None:
                packet=body=activate(bank,stored,name,index,info["sha256"].hex())
            elif worker:
                packet=run(worker,kind,index,raw)
                body=zlib.compress(packet,2) if library else packet
            else:
                check(out.is_file() and out.stat().st_size<=LIMIT+65536,"missing native motion")
                body=out.read_bytes()
                packet=unpack(body) if library else body
            validate(kind,index,packet)
            if compare:
                check(out.is_file() and out.stat().st_size==len(body) and out.read_bytes()==body,
                      "source/native comparison failed")
            elif worker or stored is not None:
                atomic(out,body)
            records[name]=[info["sha256"].hex(),digest(index),digest(packet),digest(body),len(body)]
            packet_total+=len(packet)
            stored_total+=len(body)
            posed+=kind==1
            curves+=kind==2
            if worker and len(records)%250==0:
                print("verified",len(records),"/",len(jobs),stored_total,"bytes",flush=True)
        except Exception as exc:
            raise ValueError("motion "+name+" failed") from exc
    return dict(poses=posed,curves=curves,source_bytes=raw_total,packet_bytes=packet_total,stored_bytes=stored_total), records

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path,nargs="?")
    ap.add_argument("--project",choices=PROJECTS,default=HYPER)
    ap.add_argument("--worker",type=Path,default=Path(os.environ.get("CARGO_TARGET_DIR",BASE/"target"))/"release/examples/cook_motion")
    ap.add_argument("--library",action="store_true")
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true")
    mode.add_argument("--activate",action="store_true")
    args=ap.parse_args()
    check(args.library or args.project==HYPER,"other projects require --library")
    check(not args.activate or (not args.library and args.root is None),"--activate only takes an existing library")
    base=BASE/"port_mounts/port-archives"/args.project
    public=BASE/"docs/ports"/("city-sample" if args.project=="city-sample-5.9" else args.project)
    db_file=base/"reference/index.sqlite"
    meta=json.loads((public/"port-archive.json").read_bytes())
    with db_file.open("rb") as f: identity=hashlib.file_digest(f,"sha256").hexdigest()
    check(identity==meta["database"]["sha256"],"archive identity changed")
    db=sqlite3.connect(db_file.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    db.row_factory=sqlite3.Row
    db.execute("pragma trusted_schema=off")
    bank=base/"motion"
    dest=bank/("library" if args.library else "native")
    check(not dest.is_symlink() and not bank.is_symlink(),"nonlocal motion mount")
    manifest=dest/"manifest.json"
    receipt=public/f"motion-{dest.name}.json"
    jobs=select(bank,args.library)
    try:
        compare=args.verify and args.root is not None
        check(not (args.library and compare),"source/native comparison is for live bindings")
        if args.write or compare:
            check(args.root and args.root.is_dir() and args.worker.is_file(),"need local project root and compiled cook_motion")
            with subprocess.Popen([args.worker.resolve()],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
                try:
                    summary,records=process(db,bank,dest,jobs,args.library,args.root.resolve(),worker,compare=compare)
                    worker.stdin.write(b"\0")
                    worker.stdin.close()
                    check(worker.wait(timeout=20)==0,"worker failed")
                finally:
                    if worker.poll() is None: worker.kill()
        else:
            stored=verified_library(bank,public,identity) if args.activate else None
            summary,records=process(db,bank,dest,jobs,args.library,None,None,stored)
    finally:
        db.close()
    result=dict(schema="foreplay.native_motion/1",mode=dest.name,identity=identity,**summary)
    body=data(dict(**result,records=records))
    result["manifest_sha256"]=digest(body)
    if args.write or args.activate:
        atomic(manifest,body)
        atomic(receipt,json.dumps(result,sort_keys=True,indent=2).encode()+b"\n")
    check(manifest.read_bytes()==body and json.loads(receipt.read_bytes())==result,"native bank or receipt changed")
    print(args.project,dest.name,summary,flush=True)

if __name__=="__main__": main()
