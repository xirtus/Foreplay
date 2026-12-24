#!/usr/bin/env python3
"""Bind non-executing Mach-O inspection to a verified port archive.

The private directory includes the REA observation list and an independent
all-slice review. The receipt shares counts, not raw symbol names. A project
without Mac libraries reports zero, never a substitute for another build.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

from ue_city_deep import inspect_library
from ue_port_archive import require
from verify_ue_city_native import slices


def references(root, folder, meta):
    data = folder / "reference/index.sqlite"
    with data.open("rb") as fp:
        require(hashlib.file_digest(fp, "sha256").hexdigest() == meta["database"]["sha256"],
                "metadata checksum mismatch")
    db = sqlite3.connect(data.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
    try:
        expected = {name: sha.hex() for name, sha in db.execute(
            "SELECT path,sha256 FROM files WHERE kind='mach_o'")}
    finally:
        db.close()
    require(len(expected) == meta["file_groups"].get("mach_o", 0), "Mach-O totals")
    raw = (folder / "native-observations.json").read_bytes()
    rows = json.loads(raw)
    require(len(rows) == len(expected) == len({row["evidence"] for row in rows}), "evidence count")
    require({row["file"] for row in rows} == expected.keys(), "path set")
    check = folder / "native-slices.json"
    if root:
        require(not check.exists() and not folder.resolve().is_relative_to(root.resolve()), "unsafe output")
        review = {}
        for name, digest in expected.items():
            path = root / name
            require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(), "outside project")
            sc = slices(path.read_bytes())
            metrics = inspect_library(path)
            require("error" not in metrics and metrics["sha256"] == digest, "native file differs")
            review[name] = {"slices": sc, "tools": metrics}
        with os.fdopen(os.open(check, os.O_WRONLY | os.O_EXCL | os.O_CREAT, 0o600), "w") as f:
            json.dump(review, f, sort_keys=True)
    data = check.read_bytes()
    review = json.loads(data)
    require(review.keys() == expected.keys(), "missing per-slice evidence")
    totals = validate(rows, expected, review)
    return {"schema": "foreplay.ue_macos_contract/1", "tree_sha256": meta["tree"]["sha256"],
            "files": len(rows), "unique_sha256": len(set(expected.values())),
            "observations_sha256": hashlib.sha256(raw).hexdigest(),
            "slices_sha256": hashlib.sha256(data).hexdigest(), **totals}


def validate(rows, expected, review):
    architectures = Counter()
    tools = Counter()
    modules = set()
    for obs in rows:
        name = obs["file"]
        require(re.fullmatch("ev_[0-9a-f]{64}", obs["evidence"]) and obs["provider"] == "native-macos",
                "missing native evidence")
        item = review[name]
        require(item["tools"]["sha256"] == obs["sha256"] == expected[name], "digest mismatch")
        arches = set(obs["architectures"])
        require(obs["architectures_complete"] and obs["selected_architecture"] in arches
                and arches == item["slices"].keys() == item["tools"]["slices"].keys(), "slice mismatch")
        for arch in sorted(arches):
            s = item["slices"][arch]
            m = item["tools"]["slices"][arch]
            require(m["linked_images_including_self"] == 1 + s["dependencies_excluding_id"],
                    "dependency mismatch")
            architectures[arch] += 1
            if arch == obs["selected_architecture"]:
                require(all(obs[k] == v for k, v in s.items()), "selected architecture mismatch")
            for key in ("global_defined", "global_undefined", "linked_images_including_self"):
                tools[key] += m[key]
        modules.update(obs["related_modules"])
    return {"architectures": dict(architectures), "slices": sum(architectures.values()),
            "symbol_and_link_observations_across_slices": dict(tools),
            "editor_module_names_on_selected_slices": len(modules)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--root", type=Path)
    group.add_argument("--verify", action="store_true")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--metadata", type=Path, required=True)
    a = p.parse_args()
    if a.root:
        require(not a.receipt.exists() and not a.receipt.resolve().is_relative_to(a.root.resolve()),
                "receipt must be outside source and new")
    receipt = references(a.root, a.folder, json.loads(a.metadata.read_text()))
    if a.verify:
        require(receipt == json.loads(a.receipt.read_text()), "receipt mismatch")
    else:
        with a.receipt.open("x") as f:
            json.dump(receipt, f, indent=2, sort_keys=True)
            f.write("\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
