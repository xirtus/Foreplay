#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""MIT catalog parser, blocklist guard, and SHA-256 verifier for Ajian-Motion."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
import urllib.error
import urllib.request
from typing import Any

AJIAN_INDEX_URL = (
    "https://raw.githubusercontent.com/Ajian-Motion/ajian-motion/main/Motions/index.csv"
)

BLOCKED_TOKENS = (
    "ac02",
    "ajian-character",
    "start.html",
)


def is_blocked_path(path: str) -> bool:
    """Return True if a catalog ID or relative asset path violates license or path safety."""
    if not isinstance(path, str):
        return True
    cleaned = path.strip()
    if not cleaned or "\x00" in cleaned:
        return True
    if "://" in cleaned:
        return True

    norm = cleaned.replace("\\", "/")
    lower = norm.lower()

    for token in BLOCKED_TOKENS:
        if token in lower:
            return True

    if norm.startswith("/") or cleaned.startswith("\\"):
        return True
    if len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha():
        return True
    if PurePosixPath(norm).is_absolute() or PureWindowsPath(cleaned).is_absolute():
        return True

    parts = norm.split("/")
    if ".." in parts or ".." in norm:
        return True

    return False


def _is_truthy_featured(raw: str) -> bool:
    val = raw.strip().lower()
    return bool(val) and val not in {"0", "false", "no", "none"}


def parse_index_csv(text: str) -> list[dict[str, Any]]:
    """Parse Ajian-Motion Motions/index.csv text (UTF-8-SIG safe) with hard blocklist checks."""
    if not isinstance(text, str):
        raise ValueError("index text must be a string")

    stripped = text.lstrip("\ufeff")
    if not stripped.strip():
        return []

    reader = csv.DictReader(io.StringIO(stripped))
    if not reader.fieldnames:
        raise ValueError("missing CSV header")

    entries: list[dict[str, Any]] = []
    for row_num, row in enumerate(reader, start=2):
        clip_id = (row.get("ID") or "").strip()
        json_path = (row.get("json") or "").strip()
        bvh_path = (row.get("bvh") or "").strip()
        same_body_as = (row.get("sameBodyAs") or "").strip()

        for label, value in (
            ("ID", clip_id),
            ("json", json_path),
            ("bvh", bvh_path),
        ):
            if value and is_blocked_path(value):
                raise ValueError(f"row {row_num}: blocked {label} value {value!r}")

        if same_body_as and is_blocked_path(same_body_as):
            raise ValueError(
                f"row {row_num}: blocked sameBodyAs value {same_body_as!r}"
            )

        if not clip_id or is_blocked_path(clip_id):
            raise ValueError(f"row {row_num}: invalid or blocked ID {clip_id!r}")

        frames_raw = (row.get("frames") or "0").strip()
        seconds_raw = (row.get("seconds") or "0").strip()
        featured_raw = (row.get("featured") or "").strip()

        entries.append(
            {
                "id": clip_id,
                "en": (row.get("EN") or "").strip(),
                "zh": (row.get("简体中文") or "").strip(),
                "ja": (row.get("日本語") or "").strip(),
                "featured": featured_raw,
                "is_featured": _is_truthy_featured(featured_raw),
                "frames": int(frames_raw) if frames_raw else 0,
                "seconds": float(seconds_raw) if seconds_raw else 0.0,
                "same_body_as": same_body_as,
                "json": json_path,
                "bvh": bvh_path,
                "sha256_json": (row.get("SHA256 JSON") or "").strip().lower(),
                "sha256_bvh": (row.get("SHA256 BVH") or "").strip().lower(),
            }
        )
    return entries


def filter_entries(
    entries: list[dict[str, Any]],
    category: str | None = None,
    featured_only: bool = False,
) -> list[dict[str, Any]]:
    """Filter parsed entries by ID prefix category and/or featured flag."""
    out: list[dict[str, Any]] = []
    for entry in entries:
        if featured_only and not entry.get("is_featured", False):
            continue
        if category is not None and not str(entry.get("id", "")).startswith(category):
            continue
        out.append(entry)
    return out


def verify_sha256_bytes(data: bytes, expected_hex: str) -> bool:
    """Verify raw bytes against an expected 64-char hex SHA-256 digest."""
    if not isinstance(data, (bytes, bytearray)) or not isinstance(expected_hex, str):
        return False
    expected = expected_hex.strip().lower()
    if len(expected) != 64:
        return False
    try:
        int(expected, 16)
    except ValueError:
        return False
    return hashlib.sha256(data).hexdigest().lower() == expected


def _load_index_text(args: argparse.Namespace) -> str:
    if args.index_file:
        path = Path(args.index_file)
        lower = str(path).lower()
        if any(tok in lower for tok in BLOCKED_TOKENS) or ".." in path.parts:
            raise ValueError(f"blocked index file path: {path}")
        return path.read_text(encoding="utf-8-sig")

    if args.fetch_index:
        req = urllib.request.Request(
            AJIAN_INDEX_URL,
            headers={"User-Agent": "foreplay-motion-ajian-catalog/1.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode("utf-8-sig")

    raise ValueError("specify --index-file PATH or --fetch-index")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse, filter, and SHA-256 verify Ajian-Motion MIT catalog entries."
    )
    parser.add_argument("--index-file", help="Path to local Motions/index.csv")
    parser.add_argument(
        "--fetch-index",
        action="store_true",
        help="Fetch Motions/index.csv from GitHub (opt-in network operation)",
    )
    parser.add_argument("--list", action="store_true", help="List filtered motion IDs")
    parser.add_argument("--category", help="Filter entries whose ID starts with PREFIX")
    parser.add_argument(
        "--featured-only", action="store_true", help="Keep only featured motions"
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Emit JSON manifest of filtered MIT entries",
    )
    parser.add_argument("--verify-file", help="Local motion file to SHA-256 verify")
    parser.add_argument("--expected-sha256", help="Expected 64-hex SHA-256 digest")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verify_file:
        if not args.expected_sha256:
            parser.error("--verify-file requires --expected-sha256")
        target = Path(args.verify_file)
        lower = str(target).lower()
        if any(tok in lower for tok in BLOCKED_TOKENS) or ".." in target.parts:
            print(f"BLOCKED: {target}", file=sys.stderr)
            return 2
        try:
            data = target.read_bytes()
        except OSError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        ok = verify_sha256_bytes(data, args.expected_sha256)
        if not ok:
            print(f"SHA256 MISMATCH: {target}", file=sys.stderr)
            return 1
        print(f"OK {target}")
        return 0

    try:
        text = _load_index_text(args)
        entries = parse_index_csv(text)
    except (ValueError, OSError, urllib.error.URLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    filtered = filter_entries(
        entries,
        category=args.category,
        featured_only=args.featured_only,
    )

    if args.manifest_only:
        print(json.dumps({"count": len(filtered), "entries": filtered}, indent=2, ensure_ascii=False))
        return 0

    if args.list or not args.manifest_only:
        for item in filtered:
            print(
                f"{item['id']}\t{item['frames']}f\t{item['seconds']}s\t"
                f"featured={item['featured'] or '-'}\t{item['en']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
