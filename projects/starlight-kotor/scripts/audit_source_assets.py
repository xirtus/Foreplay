#!/usr/bin/env python3
"""Offline asset auditor for The Vibe (Project Starlight / TekkaJem).

Scans a source asset directory without copying binaries or hardcoding user paths.
Emits a deterministic JSON summary of file sizes, SHA-256 hashes, and flagged defects.

Usage:
    python3 scripts/audit_source_assets.py --source "/path/to/tekkajem game/public/assets" \
        --out data/asset_audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Source public/assets directory")
    parser.add_argument("--out", required=True, help="Output JSON report path")
    args = parser.parse_args()

    root = Path(args.source).resolve()
    if not root.is_dir():
        raise SystemExit(f"missing source dir: {root}")

    glbs = sorted(root.rglob("*.glb"))
    entries = []
    total_bytes = 0
    flagged = []

    for p in glbs:
        rel = str(p.relative_to(root))
        size = p.stat().st_size
        total_bytes += size
        flags = []
        if size > 25 * 1024 * 1024:
            flags.append("OVER_25MB_NEEDS_COOK")
        if rel.lower().endswith("characters/stormer.glb"):
            flags.append("KNOWN_INNERTHIGH_SKIN_DEFECT")
        if rel.lower().endswith("synergy.glb"):
            flags.append("LOW_POLY_10K_TRIS")
        if rel.lower().endswith("dobrai.glb"):
            flags.append("UNRIGGED_STATIC_MESH")
        if flags:
            flagged.append({"path": rel, "flags": flags})
        entries.append({
            "path": rel,
            "bytes": size,
            "sha256": sha256_file(p),
            "flags": flags,
        })

    report = {
        "schema": "starlight.asset-audit/v1",
        "glb_count": len(entries),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "flagged_count": len(flagged),
        "flagged": flagged,
        "assets": entries,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(entries)} GLBs ({report['total_mb']} MB), {len(flagged)} flagged -> {out}")


if __name__ == "__main__":
    main()
