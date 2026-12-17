"""Publish the private introduction backgrounds using the same converter as the chart."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from ue_hyper_items import STORE, DOC, atomic, check, digest
from ue_hyper_interactions import read
from ue_hyper_map import image
from ue_surface_mesh import Bundle, PROJECT

FOLDER = STORE/"scene/narrative"
REPORT = DOC/"narrative-images.json"


def convert(root, codec):
    index = STORE/"reference/index.sqlite"
    check(digest(read(index)) == json.loads(read(DOC/"port-archive.json"))["database"]["sha256"], "index")
    with closing(sqlite3.connect(index.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        bundle = Bundle(PROJECT, root, codec, db)
        return {i: image(bundle, i, large=True) for i in (9438, 9437)}


def receipt(images):
    check(all(len(v)>16 for v in images.values()), "empty image")
    return dict(schema="foreplay.hyper_narrative_images/1", count=len(images),
                bytes=sum(map(len, images.values())), sha256=digest(b"".join(images.values())))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--codec", type=Path)
    args = cli.parse_args()
    check(FOLDER.resolve() == FOLDER.absolute(), "directory")
    if args.root:
        check(args.codec and args.codec.is_file() and not REPORT.exists() and not FOLDER.exists(), "fresh conversion")
        images = convert(args.root, args.codec)
        result = receipt(images)
        FOLDER.mkdir(mode=0o700)
        for i, raw in images.items():
            atomic(FOLDER/f"{i}.fpt", raw, 0o600)
        atomic(REPORT, (json.dumps(result, sort_keys=True, indent=2)+"\n").encode(), 0o644)
    result = receipt({i:read(FOLDER/f"{i}.fpt") for i in (9438, 9437)})
    check(result == json.loads(read(REPORT)), "image receipt")
    print(result)
