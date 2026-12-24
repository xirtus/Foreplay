# SPDX-License-Identifier: GPL-3.0-only
"""Shared mount-only reader for typed Hyper exhibit contracts."""
import gzip
import hashlib
import json
from pathlib import Path

from ue_city_properties import destinations, require
from ue_hyper_items import data


def verified_packages(names):
    folder, receipt = destinations("hyper-gamedev-suite")
    root = folder.parent
    files = {v+(".umap" if v.startswith(("LI_", "Map_")) else ".uasset") for v in names}
    prefix = [v.encode() for v in files]
    packages = {}
    digest = hashlib.sha256()
    with gzip.open(folder / "properties.jsonl.gz") as lines:
        for line in lines:
            digest.update(line)
            if any(k in line[:1024] for k in prefix):
                row = json.loads(line)
                path = Path(row["path"])
                if path.name in files:
                    require(path.stem not in packages, "ambiguous exhibit record")
                    packages[path.stem] = row
    sha = digest.hexdigest()
    require(sha == json.loads(receipt.read_bytes())["uncompressed_sha256"]
            == json.loads((root / "fixtures.json").read_bytes())["property_sha256"], "stale exhibit data")
    require(set(packages) == set(names), "missing exhibit class")
    return root, sha, packages


def objects(package):
    return {o["id"]: (o, data(o)) for o in package["objects"]}
