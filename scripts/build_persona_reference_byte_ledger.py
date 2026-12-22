#!/usr/bin/env python3
"""Build the Super Persona reference-byte hash deny ledger from local evidence.

This script walks the reference-data locations classified as "No ship" in
docs/persona/super-persona-release-clearance.md, hashes every regular file,
and writes a deterministic SHA-256 deny ledger for the export-package helper.

The ledger catches *byte-identical* known reference files.  It neither proves
that a package is free of UE/reference-derived content nor gives a legal
conclusion.  The reference trees are local-only and are not redistributed.

The output contains only SHA-256, byte size and a coarse source class.  It
does not contain absolute host paths or reference file bytes.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = "foreplay.super-persona.reference-byte-ledger/1"
OUTPUT = "crates/super-persona/data/reference-byte-ledger.json"
ALLOWLIST = "docs/persona/super-persona-release-allowlist.json"
REPO_ROOT = Path(__file__).resolve().parent.parent

# name -> (class, [repo-relative globs])
REPO_SOURCE_GLOBS = {
    "mc_tina": (
        "mc_tina_reference",
        [
            "port_mounts/persona-mc-tina*",
        ],
    ),
    "halloween": (
        "halloween_reference",
        [
            "port_mounts/persona-halloween*",
        ],
    ),
    "humanoit_anatomy": (
        "humanoit_anatomy",
        ["port_mounts/persona-humanoit*"],
    ),
    "reference_thumbnails": (
        "reference_thumbnails",
        ["port_mounts/persona-reference-thumbnails"],
    ),
    "fernbank_persona": (
        "fernbank_persona_reference",
        ["port_mounts/fernbank/persona"],
    ),
}
REPO_SOURCE_FILES = {
    "port_mounts/oracle-runs/ElizaCassan_study.glb": "eliza_reference",
    "port_mounts/oracle-runs/Eliza_Head_SRMF.png": "eliza_reference",
    "port_mounts/oracle-runs/Eliza_Body_SRMF.png": "eliza_reference",
}

# External local-only study folders (not part of the repository).
EXTERNAL_PERSONA_CLASSES = {
    "metahuman": "persona_metahuman",
    "humanoit": "persona_humanoit",
    "Persona-Tripo-Cast": "persona_tripo_cast",
    "tribo": "persona_tribo",
    "Andreas Native Head Study": "andreas_native_head_study",
    "Andreas Native Body Study": "andreas_native_body_study",
    "Andreas Native Dimensional Body Study": "andreas_native_dimensional_body_study",
    "Andreas Dimensional Authoring": "andreas_dimensional_authoring",
    "Persona-Blink-Study": "persona_blink_study",
    "Persona-Recipe-Study": "persona_recipe_study",
    "Persona Rigged Cast Scene": "persona_rigged_cast_scene",
    "mhr-muscular-study": "mhr_muscular_study",
    "Fuller Identity Comparison": "fuller_identity_comparison",
    "Petite 01 Native Comparison": "petite_01_native_comparison",
    "Petite 01 - Persona Outfit Color Study": "petite_01_outfit_color_study",
    "anatomy": "persona_anatomy",
    "Cast Skin Audit": "cast_skin_audit",
}
FAB_CLASS = "fab_raw_reference"


def regular_files_in(path: Path):
    """Yield regular files under path, refusing to follow symlinks."""
    if path.is_file() and not path.is_symlink():
        yield path
        return
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
        for name in files:
            file_path = Path(root) / name
            if file_path.is_file() and not file_path.is_symlink():
                yield file_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_records(repo_root: Path, persona_root: Path, fab_root: Path):
    path_sha = {}
    classes = defaultdict(set)
    sha_sizes = {}
    groups = Counter()
    group_bytes = Counter()

    def add(path: Path, source_class: str, group: str):
        if not path.exists() or path.is_symlink() or not path.is_file():
            return
        size = path.stat().st_size
        if size == 0:
            return
        key = str(path.resolve())
        if key in path_sha:
            classes[path_sha[key]].add(source_class)
            return
        sha = sha256_file(path)
        path_sha[key] = sha
        classes[sha].add(source_class)
        sha_sizes[sha] = size
        groups[group] += 1
        group_bytes[group] += size

    for group, (source_class, patterns) in REPO_SOURCE_GLOBS.items():
        paths = set()
        for pattern in patterns:
            for match in glob.glob(str(repo_root / pattern)):
                matched = Path(match)
                if matched.is_dir():
                    paths.update(regular_files_in(matched))
                elif matched.is_file() and not matched.is_symlink():
                    paths.add(matched)
        for path in sorted(paths):
            add(path, source_class, group)

    for relative, source_class in REPO_SOURCE_FILES.items():
        add(repo_root / relative, source_class, "oracle_eliza")

    for name, source_class in EXTERNAL_PERSONA_CLASSES.items():
        for path in sorted(regular_files_in(persona_root / name)):
            add(path, source_class, "persona/" + name)

    for path in sorted(regular_files_in(fab_root)):
        add(path, FAB_CLASS, "fab_raw")

    entries = [
        {"sha256": sha, "bytes": sha_sizes[sha], "source_classes": sorted(classes[sha])}
        for sha in sorted(classes)
    ]
    return entries, groups, group_bytes, len(path_sha)


def allowed_hashes(repo_root: Path):
    allowlist = json.loads((repo_root / ALLOWLIST).read_text())
    hashes = set()
    for item in allowlist.get("entries", []):
        hashes.add(item.get("sha256"))
    for item in allowlist.get("bundle_assets", []):
        hashes.add(item.get("sha256"))
    hashes.discard(None)
    return hashes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--persona-root", type=Path, default=Path.home() / "Projects/persona")
    parser.add_argument("--fab-root", type=Path, default=Path.home() / "Projects/rustgames/fab")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    output = args.output or (repo / OUTPUT)
    entries, groups, group_bytes, source_paths = build_records(repo, args.persona_root, args.fab_root)
    allowed = allowed_hashes(repo)
    collision = sorted(set(e["sha256"] for e in entries) & allowed)
    if collision:
        print("ERROR: reference ledger overlaps allowlisted asset hashes: " + ", ".join(collision), file=sys.stderr)
        return 1
    data = {
        "schema": SCHEMA,
        "note": "Exact-file SHA-256 deny ledger built from local reference evidence. It detects only byte-identical known files; not a legal clearance or proof that a package has no UE/reference-derived content.",
        "entries": entries,
    }
    encoded = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    if args.check:
        if not output.exists() or output.read_bytes() != encoded:
            print("STALE reference-byte ledger: run scripts/build_persona_reference_byte_ledger.py --write", file=sys.stderr)
            return 1
        print(f"reference-byte ledger up to date ({len(entries)} digests)")
        return 0
    if args.write:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(encoded)
        print(f"wrote {output.relative_to(repo) if output.is_relative_to(repo) else output}: {len(entries)} digests, {sum(e['bytes'] for e in entries)} bytes")
    print("source groups (files, bytes):")
    for group in sorted(groups):
        print(f"  {group}: {groups[group]} files, {group_bytes[group]} bytes")
    print(f"source paths hashed: {source_paths}")
    print(f"unique digests: {len(entries)}")
    print(f"ledger bytes: {len(encoded)}; sha256: {hashlib.sha256(encoded).hexdigest()}")
    print(f"allowlist collisions: {len(collision)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
