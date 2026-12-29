#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Audit local motion names and Rehearsal splits without loading keyframes."""
import argparse
import csv
import json
import os
import struct
from collections import Counter
from pathlib import Path

MOVES = "walk run turn pivot strafe backpedal start stop brake stumble recover jump land climb swim crawl wade ski snow punch kick".split()
STATES = ("train", "holdout", "pair_split", "study", "duplicate", "excluded", "skipped")


def labels(name):
    # Substrings match CamelCase and compound names. Keep overlaps visible.
    return [move for move in MOVES if move in name.casefold()]


def glb_names(path):
    with path.open("rb") as f:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON") or length > min(size - 20, 64 << 20):
            raise ValueError("invalid GLB header or oversized JSON")
        doc = json.loads(f.read(length))
        return [c.get("name", "") for c in doc.get("animations", [])]


def inventory(root):
    entries, names, filenames = Counter(), Counter(), Counter()
    seen = set()
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in {".git", "target", "node_modules"}]
        for filename in files:
            if not filename.lower().endswith((".bvh", ".fbx", ".glb")):
                continue
            path = Path(directory, filename)
            if path.is_symlink():
                continue
            ext = path.suffix.lower()
            if ext in {".fbx", ".bvh"}:
                entries["file"] += 1
                filenames.update(labels(path.stem))
            if ext != ".glb":
                continue
            try:
                for name in glb_names(path):
                    entries["glb"] += 1
                    if name:
                        seen.add(name.casefold())
                        names.update(labels(name))
            except (OSError, struct.error, ValueError, TypeError, AttributeError):
                entries["unreadable"] += 1
    return entries, names, filenames, Counter(tag for name in seen for tag in labels(name))


def fnv64(blob):
    value = 0xcbf29ce484222325
    for byte in blob:
        value = ((value ^ byte) * 0x100000001b3) & 0xffffffffffffffff
    return f"{value:016x}"


def load(directory):
    meta = json.loads((directory / "manifest.json").read_text())
    ledger = directory / "splits.json"
    if not ledger.exists():
        with (directory / "moves.tsv").open(newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        return meta, [(r.get("move", r.get("name")), "study" if r["right"] == "Study" else "unknown")
                      for r in rows], False
    doc = json.loads(ledger.read_text())
    pack = (directory / Path(meta["pack_file"]).name).read_bytes()
    if doc["version"] != 1 or doc["pack_fnv1a64"] != fnv64(pack):
        raise ValueError(f"{directory}: stale or unsupported split record")
    rows = doc["clips"]
    counts = Counter(r["split"] for r in rows)
    for r in rows:
        if r["split"] not in STATES or (r["right"] == "Study" and r["split"] != "study"):
            raise ValueError(f"{directory}: inconsistent split or rights")
    for split in ("train", "holdout"):
        if counts[split] + counts["pair_split"] != meta[f"{split}_clip_count"]:
            raise ValueError(f"{directory}: {split} count disagrees with manifest")
    return meta, [(r["move"], r["split"]) for r in rows], True


def report(root, directories):
    entries, names, filenames, unique = inventory(root)
    print("# Local Instinct motion inventory\n")
    print(f"Read {entries['glb']:,} GLB animation entries and {entries['file']:,} FBX/BVH filenames. "
          f"Skipped {entries['unreadable']} unreadable or oversized GLBs. "
          "Names are case-insensitive substring matches and may overlap. Copies and nonhuman motion "
          "can occur. A distinct label need not be a distinct movement or a licensed training source.\n")
    print("|Move|GLB entries|Distinct GLB labels|FBX/BVH filenames|")
    print("|---|---:|---:|---:|")
    for move in MOVES:
        print(f"|{move}|{names[move]}|{unique[move]}|{filenames[move]}|")
    for directory in directories:
        meta, rows, exact = load(directory)
        print(f"\n## {directory.name}\n")
        print(f"Manifest records {meta['train_clip_count']} training clips and "
              f"{meta['holdout_clip_count']} holdout clips. "
              "Rows are per pack and must not be added across packs.\n")
        if exact:
            print("Pair splits share the source family across training and evaluation. "
                  "A zero in either of the first two columns flags missing independent evidence.\n")
        else:
            print("Legacy pack with no per-clip provenance. Unknown includes duplicates and "
                  "unselected rows. No train or holdout membership can be inferred.\n")
        states = STATES if exact else ("unknown", "study")
        counts = Counter((move, state) for name, state in rows for move in labels(name))
        print("|Move|" + "|".join(states) + "|")
        print("|---|" + "---:|" * len(states))
        for move in MOVES:
            print(f"|{move}|" + "|".join(str(counts[move, state]) for state in states) + "|")
        if not exact:
            leads = [m for m in MOVES if names[m] and not counts[m, "unknown"]]
            print("\nLocal GLB matches without a corresponding non-study name in this pack "
                  f"include {', '.join(leads) or 'none'}. Inspect these moves and source rights first.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("packs", nargs="*", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("root must be an existing directory")
    report(args.root, args.packs)
