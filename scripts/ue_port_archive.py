#!/usr/bin/env python3
"""Offline UE port research index. Stores technical metadata only, never asset bytes.

A database is local research material. Only its count/digest receipt belongs in
source control. --verify works after the source project has been removed.
Python 3.14+ is required for the standard library's compression.zstd.
"""
from __future__ import annotations

import argparse
from collections import Counter
from compression import zstd
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile

from ue_city_coverage import fingerprint, manifest, package_index, read_leaf, tree
from ue_city_inventory import placed_files
from ue_city_deep import classify, package_group, read_package

SCHEMA = """
CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, kind TEXT NOT NULL,
 size INTEGER NOT NULL, sha256 BLOB NOT NULL CHECK(length(sha256)=32),
 package TEXT, class TEXT, parent TEXT, version INTEGER, names INTEGER, imports INTEGER,
 exports INTEGER, status TEXT NOT NULL);
CREATE TABLE objects(id INTEGER PRIMARY KEY REFERENCES files(id), metadata BLOB NOT NULL,
 digest BLOB NOT NULL CHECK(length(digest)=32));
CREATE TABLE edges(src INTEGER NOT NULL REFERENCES files(id),dst INTEGER NOT NULL REFERENCES files(id),
 kind TEXT NOT NULL,PRIMARY KEY(src,kind,dst)) WITHOUT ROWID;
CREATE TABLE types(src INTEGER NOT NULL REFERENCES files(id), kind TEXT NOT NULL, name TEXT NOT NULL,
 uses INTEGER NOT NULL, PRIMARY KEY(src,kind,name)) WITHOUT ROWID;
"""
INDEXES = """
CREATE INDEX uses_type ON types(kind,name,src);
CREATE INDEX object_class ON files(class);
CREATE INDEX package_path ON files(package);
CREATE INDEX reverse_deps ON edges(dst,kind,src);
"""
VERSION = "foreplay.ue_port_metadata/1"
LIMIT = 256 << 20
PACKAGE_KINDS = {"maps", "assets", "external_objects", "external_actors"}


def require(test, why):
    if not test:
        raise ValueError(why)


def payload(package):
    # Preserve parsed tables as named references. No original property buffers,
    # meshes, bytecode, textures, headers, sound, executable code or thumbnails.
    return {key: package[key] for key in ("names", "imports", "exports", "summary",
                                         "legacy_ver", "ue4", "ue5", "primary_class", "parent_class")}


def encode(obj, compressor):
    raw = json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode()
    require(len(raw) <= LIMIT, "Metadata record too large")
    return compressor.compress(raw) + compressor.flush(), hashlib.sha256(raw).digest()


def decode(blob, digest):
    stream = zstd.ZstdDecompressor()
    raw = stream.decompress(blob, max_length=LIMIT + 1)
    require(len(raw) <= LIMIT and stream.eof and not stream.unused_data,
            "Oversize, incomplete or concatenated metadata frame")
    require(hashlib.sha256(raw).digest() == digest, "Metadata checksum mismatch")
    return json.loads(raw)


def collect(root):
    """Walk a complete standalone root. Fail closed on unexpected exclusions."""
    result = []
    def fail(error):
        raise error
    for directory, dirs, files in os.walk(root, onerror=fail):
        base = Path(directory)
        for name in dirs:
            require(not (base / name).is_symlink(), "Symlinked directory under input root")
            require(name != ".fab-staging", "Unassembled download")
        for name in files:
            path = base / name
            info = path.lstat()
            require(stat.S_ISREG(info.st_mode), "Not a regular input file")
            if name == ".DS_Store":
                continue
            result.append((path.relative_to(root).as_posix().encode(), path, fingerprint(info)))
    require(result, "Empty input")
    return sorted(result)


def mounts(root, entries):
    descriptors = [path for _, path, _ in entries if path.parent == root and path.suffix.lower() == ".uplugin"]
    if descriptors:
        # A plugin provided as the standalone scan root still mounts by
        # descriptor name. Its install directory may have a generated suffix.
        require(len(descriptors) == 1, "Ambiguous standalone plugin")
        paths = {}
        for i, (_, path, _) in enumerate(entries):
            if classify(path) == "package" and path.is_relative_to(root / "Content"):
                suffix = path.relative_to(root / "Content").with_suffix("").as_posix()
                key = f"/{descriptors[0].stem}/{suffix}".casefold()
                paths[key] = None if key in paths else i
    elif root.parent.name == "Content" or root.name == "Content":
        # A selected project Content subtree. Do not claim sibling packages absent.
        content = root if root.name == "Content" else root.parent
        paths = {}
        for i, (_, path, _) in enumerate(entries):
            if classify(path) == "package":
                k = ("/game/" + path.relative_to(content).with_suffix("").as_posix()).casefold()
                paths[k] = None if k in paths else i
    else:
        paths, _ = package_index(root, entries)
    return {idx: path for path, idx in paths.items() if idx is not None}


def relations(i, p, lookup, stats):
    """Separate import-table references from path-shaped name candidates."""
    refs = set()
    labels = Counter()
    imports = p["imports"]
    exports = p["exports"]
    for _, cls, _, name in imports:
        if cls == "Package":
            if name.casefold().startswith("/script/"):
                labels["script", name[8:]] += 1
            else:
                refs.add(name.casefold())
        elif cls in {"Class", "ScriptStruct", "Enum", "Function"}:
            labels["import_" + cls, name] += 1
    for cls, _, _, _ in exports:
        require(-len(imports) <= cls <= len(exports), "Invalid class reference")
        name = imports[-cls-1][3] if cls < 0 else exports[cls-1][3] if cls else "<none>"
        labels["export", name] += 1
    edges = []
    for name in sorted(refs):
        target = lookup.get(name)
        if target is None:
            stats["engine_mount" if name.startswith("/engine/") else "unresolved"] += 1
        elif target == i:
            stats["self"] += 1
        else:
            stats["local"] += 1
            edges.append((i, target, "import"))
    candidates = {name.split(".", 1)[0].casefold() for name in p["names"] if name.startswith("/")}
    for name in sorted(candidates - refs):
        target = lookup.get(name)
        if target is not None and target != i:
            edges.append((i, target, "name_candidate"))
    return sorted(edges, key=lambda e: (e[2], e[1])), sorted(
        (i, kind, name, n) for (kind, name), n in labels.items())


def build(db, root, entries, file_mounts):
    db.executescript(SCHEMA)
    lookup = {v: k for k, v in file_mounts.items()}
    compressor = zstd.ZstdCompressor(level=3)
    stats = Counter()
    for i, (name, path, info) in enumerate(entries):
        kind = classify(path)
        status, p = "digest_only", None
        sha = read_leaf(path, info)
        if kind == "package":
            kind = package_group(path.relative_to(root))
            status, p = read_package(path, info[2])
        row = [i, name.decode(), kind, info[2], sha, file_mounts.get(i)]
        if p:
            row.extend([p["primary_class"], p["parent_class"], p["ue5"], len(p["names"]),
                        len(p["imports"]), len(p["exports"])])
        else:
            row.extend([None] * 6)
        db.execute("INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", row + [status])
        if p:
            db.execute("INSERT INTO objects VALUES(?,?,?)", (i, *encode(payload(p), compressor)))
            edges, labels = relations(i, p, lookup, stats)
            db.executemany("INSERT INTO edges VALUES(?,?,?)", edges)
            db.executemany("INSERT INTO types VALUES(?,?,?,?)", labels)
        if (i+1) % 10000 == 0:
            db.commit()
            print(f"Indexed {i+1}/{len(entries)}", file=sys.stderr, flush=True)
    db.commit()
    db.executescript(INDEXES)
    require(all(fingerprint(path.lstat()) == meta for _, path, meta in entries),
            "Inputs changed during index construction")


def verify_db(db):
    require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite integrity failure")
    require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "Dangling metadata reference")
    lookup = {name: i for i, name in db.execute("SELECT id,package FROM files WHERE package IS NOT NULL")}
    require(len(lookup) == db.execute("SELECT COUNT(package) FROM files").fetchone()[0],
            "Ambiguous package key")
    rows, stats, status, sums, groups = [], Counter(), Counter(), Counter(), Counter()
    digest = hashlib.sha256(b"foreplay.metadata.tables/1\0")
    for row in db.execute("SELECT * FROM files ORDER BY id"):
        i, path, kind, size, sha, mount, cls, parent, version, n, ni, ne, state = row
        b = path.encode()
        require(i == len(rows) and (not rows or rows[-1][0] < b), "Unsorted records")
        require(size >= 0 and len(sha) == 32 and not Path(path).is_absolute()
                and ".." not in Path(path).parts, "Invalid file record")
        rows.append((b, size, sha))
        groups[kind] += 1
        entry = db.execute("SELECT metadata,digest FROM objects WHERE id=?", (i,)).fetchone()
        if kind in PACKAGE_KINDS:
            status[state] += 1
        else:
            require(state == "digest_only", "Unexpected metadata for nonpackage")
        require((entry is not None) == (state == "tables_verified"), "Missing or extra table set")
        if entry is None:
            require(cls is None and not db.execute("SELECT 1 FROM edges WHERE src=?", (i,)).fetchone()
                    and not db.execute("SELECT 1 FROM types WHERE src=?", (i,)).fetchone(),
                    "Unexpected derived rows")
            continue
        p = decode(*entry)
        digest.update(i.to_bytes(8, "big"))
        digest.update(entry[1])
        require((p["primary_class"], p["parent_class"], p["ue5"]) == (cls, parent, version),
                "Class or version mismatch")
        for key, expected in zip(("name", "import", "export"), (n, ni, ne)):
            require(len(p[key+"s"]) == expected == p["summary"][key+"_count"], "Table arity mismatch")
            sums[key+"s"] += expected
        edges, labels = relations(i, p, lookup, stats)
        require(db.execute("SELECT * FROM edges WHERE src=? ORDER BY kind,dst", (i,)).fetchall()
                == edges, "Edge set mismatch")
        require(db.execute("SELECT * FROM types WHERE src=? ORDER BY kind,name", (i,)).fetchall()
                == labels, "Symbol use mismatch")
        if (i+1) % 25000 == 0:
            print(f"Replayed {i+1} metadata records", file=sys.stderr, flush=True)
    require(rows, "Empty index")
    return {"schema": VERSION, "tree": tree(rows, range(len(rows))), "file_groups": dict(groups),
            "package_status": dict(status), "package_imports": dict(stats), "counts": dict(sums),
            "name_candidates": db.execute("SELECT COUNT(*) FROM edges WHERE kind='name_candidate'").fetchone()[0],
            "type_rows": db.execute("SELECT COUNT(*) FROM types").fetchone()[0],
            "tables_sha256": digest.hexdigest(), "mounted_packages": len(lookup),
            "raw_asset_bytes_retained": 0}


def replay(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        report = verify_db(db)
    db.close()
    with path.open("rb") as data:
        report["database"] = {"bytes": path.stat().st_size,
                              "sha256": hashlib.file_digest(data, "sha256").hexdigest()}
    return report


def matches(report, expected):
    if expected:
        require(report["tree"] == expected["tree"], "Source tree differs from verified coverage")
        require(report["package_imports"] == expected["dependencies"]["package_imports"],
                "Local dependency counts differ from verified coverage")


def make(root, folder, receipt, expected=None, placements=None):
    for p in (root, folder, receipt):
        require(not p.is_symlink(), "Symlinked inputs or outputs are unsupported")
    root = root.resolve(strict=True)
    folder = folder.resolve()
    receipt = receipt.resolve()
    require(not folder.is_relative_to(root) and not receipt.is_relative_to(root),
            "Input must stay read-only")
    require(not folder.exists() and not receipt.exists(), "Outputs must be new")
    if placements:
        if expected:
            count, size = expected['tree']['files'], expected['tree']['bytes']
        else:
            sizes = placed_files(root, placements)
            count, size = len(sizes), sum(sizes.values())
        entries = manifest(root, placements, count, size)
    else:
        entries = collect(root)
    folder.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".metadata-") as tmp:
        path = Path(tmp) / "index.sqlite"
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA cache_size=-98304")
            db.execute("PRAGMA synchronous=NORMAL")
            build(db, root, entries, mounts(root, entries))
        db.close()
        path.chmod(0o600)
        report = replay(path)
        matches(report, expected)
        folder.mkdir(mode=0o700)
        path.rename(folder / "index.sqlite")
        with receipt.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2, sort_keys=True)
            out.write("\n")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--root", type=Path)
    mode.add_argument("--verify", action="store_true")
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--coverage", type=Path)
    ap.add_argument("--placements", type=Path)
    args = ap.parse_args()
    expected = json.loads(args.coverage.read_text()) if args.coverage else None
    if args.verify:
        report = replay(args.folder / "index.sqlite")
        matches(report, expected)
        require(report == json.loads(args.receipt.read_text()), "Receipt mismatch")
    else:
        report = make(args.root, args.folder, args.receipt, expected, args.placements)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
