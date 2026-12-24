#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Shared City technical cache support. Source paths are resolved through the local signed-off index."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import zlib
from ue_surface_mesh import EXCLUDED,publish,require

PROJECT=Path(__file__).resolve().parents[1]
DOC=PROJECT/"docs/ports/city-sample"
VAULT=PROJECT/"port_mounts/port-archives/city-sample-5.9"
CACHE=VAULT/"measurements"


def database():
    path=VAULT/"reference/index.sqlite"
    meta=json.loads((DOC/"port-archive.json").read_bytes())["database"]
    with path.open("rb") as f:
        require(hashlib.file_digest(f,"sha256").hexdigest()==meta["sha256"],"reference digest")
    return closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro&immutable=1",uri=True))


def source(db,root,index):
    path,size,sha=db.execute("SELECT path,size,sha256 FROM files WHERE id=?",(index,)).fetchone()
    file=root/path
    require(file.resolve().is_relative_to(root.resolve()) and not file.is_symlink() and
            not EXCLUDED.search(path) and size==file.stat().st_size and size<250_000_000,"source path")
    data=file.read_bytes()
    require(hashlib.sha256(data).digest()==sha,"source digest")
    return data


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inflate(block,budget):
    require(0<budget<=1_500_000_000,"budget")
    z=zlib.decompressobj()
    raw=z.decompress(block,budget+1)
    require(z.eof and not z.unused_data and len(raw)<=budget,"compressed extent")
    return raw


def artifact(name):
    path=CACHE/name
    require(path.resolve().is_relative_to(VAULT.resolve()) and not path.is_symlink(),"cache path")
    return path


def write(name,blob,limit):
    path=artifact(name)
    require(len(blob)<limit,"cache budget")
    path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    publish(path,blob)


def report(section,summary,refresh):
    file=DOC/f"retention-{section}.json"
    if refresh:
        file.write_text(json.dumps(summary,allow_nan=False,indent=2,sort_keys=True)+"\n")
    require(summary==json.loads(file.read_bytes()),"retention receipt")
    print(section,summary["counts"])
