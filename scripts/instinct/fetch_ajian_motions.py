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
from typing import Any, Callable

AJIAN_INDEX_URL = (
    "https://raw.githubusercontent.com/Ajian-Motion/ajian-motion/main/Motions/index.csv"
)
AJIAN_MOTIONS_BASE_URL = (
    "https://raw.githubusercontent.com/Ajian-Motion/ajian-motion/main/Motions/"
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


def _has_blocked_local_path(path: Path) -> bool:
    raw = str(path)
    lower = raw.lower()
    if "\x00" in raw or ".." in path.parts:
        return True
    return any(tok in lower for tok in BLOCKED_TOKENS)


def _ensure_no_symlink_escape(root: Path, rel: PurePosixPath) -> Path:
    if root.is_symlink():
        raise ValueError(f"refusing symlinked output directory: {root}")
    cur = root
    for part in rel.parts:
        if not part or part in {".", ".."} or any(tok in part.lower() for tok in BLOCKED_TOKENS):
            raise ValueError(f"blocked relative path segment {part!r} in {rel}")
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"refusing symlink escape at {cur}")
    resolved_root = root.resolve(strict=True)
    resolved_parent = cur.parent.resolve(strict=False)
    if not resolved_parent.is_relative_to(resolved_root):
        raise ValueError(f"path escapes output root: {cur}")
    return cur


class Sha256MismatchError(ValueError):
    """Raised when downloaded asset bytes fail SHA-256 verification."""


def download_bvh_entries(
    entries: list[dict[str, Any]],
    out_dir: str | Path,
    opener: Callable[..., Any] | None = None,
    base_url: str = AJIAN_MOTIONS_BASE_URL,
) -> list[dict[str, Any]]:
    """Download and SHA-256 verify BVH clips into out_dir with symlink/AC02/traversal guards."""
    out_root = Path(out_dir)
    if _has_blocked_local_path(out_root):
        raise ValueError(f"blocked output directory path: {out_root}")
    if out_root.is_symlink():
        raise ValueError(f"refusing symlinked output directory: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    fetch = opener or urllib.request.urlopen
    downloaded: list[dict[str, Any]] = []

    for entry in entries:
        clip_id = str(entry.get("id") or "").strip()
        rel_bvh = str(entry.get("bvh") or "").strip()
        expected_sha = str(entry.get("sha256_bvh") or "").strip().lower()

        if not clip_id or is_blocked_path(clip_id):
            raise ValueError(f"blocked or invalid clip ID: {clip_id!r}")
        if not rel_bvh or is_blocked_path(rel_bvh):
            raise ValueError(f"blocked or missing bvh path for {clip_id!r}: {rel_bvh!r}")
        if len(expected_sha) != 64:
            raise ValueError(f"missing or invalid sha256_bvh for {clip_id!r}")

        rel_posix = PurePosixPath(rel_bvh.replace("\\", "/"))
        dest = _ensure_no_symlink_escape(out_root, rel_posix)

        url = base_url.rstrip("/") + "/" + rel_posix.as_posix().lstrip("/")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "foreplay-motion-ajian-catalog/1.0"},
        )
        resp = fetch(req, timeout=20)
        if hasattr(resp, "__enter__"):
            with resp as stream:
                data = stream.read()
        else:
            data = resp.read()

        if not verify_sha256_bytes(data, expected_sha):
            raise Sha256MismatchError(
                f"SHA-256 mismatch for {clip_id} ({rel_bvh}): expected {expected_sha}"
            )

        _ensure_no_symlink_escape(out_root, rel_posix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink():
            raise ValueError(f"refusing symlink escape at {dest}")
        dest.write_bytes(data)

        record = dict(entry)
        record["local_bvh_path"] = str(dest)
        downloaded.append(record)

    return downloaded


def build_audit_manifest(
    entries: list[dict[str, Any]],
    bvh_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable manifest for batch Instinct clip auditing."""
    manifest_entries: list[dict[str, Any]] = []
    root = Path(bvh_dir) if bvh_dir is not None else None
    if root is not None and _has_blocked_local_path(root):
        raise ValueError(f"blocked bvh_dir path: {root}")

    for entry in entries:
        clip_id = str(entry.get("id") or "").strip()
        rel_bvh = str(entry.get("bvh") or "").strip()
        sha_bvh = str(entry.get("sha256_bvh") or "").strip().lower()
        if not clip_id or is_blocked_path(clip_id):
            raise ValueError(f"blocked or invalid clip ID: {clip_id!r}")
        if not rel_bvh or is_blocked_path(rel_bvh):
            raise ValueError(f"blocked or missing bvh path for {clip_id!r}: {rel_bvh!r}")

        if entry.get("local_bvh_path"):
            bvh_path = str(entry["local_bvh_path"])
        elif root is not None:
            bvh_path = str(root / PurePosixPath(rel_bvh.replace("\\", "/")))
        else:
            bvh_path = rel_bvh

        manifest_entries.append(
            {
                "id": clip_id,
                "bvh_path": bvh_path,
                "sha256_bvh": sha_bvh,
                "frames": int(entry.get("frames", 0)),
                "seconds": float(entry.get("seconds", 0.0)),
                "featured": bool(entry.get("is_featured", False)),
            }
        )

    return {
        "schema": "foreplay.instinct.audit_manifest.v1",
        "count": len(manifest_entries),
        "entries": manifest_entries,
    }


def write_audit_manifest(
    entries: list[dict[str, Any]],
    out_json: str | Path,
    bvh_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write batch Instinct audit manifest JSON to out_json after path-safety checks."""
    out_path = Path(out_json)
    if _has_blocked_local_path(out_path):
        raise ValueError(f"blocked manifest output path: {out_path}")
    if out_path.is_symlink():
        raise ValueError(f"refusing symlinked manifest path: {out_path}")
    manifest = build_audit_manifest(entries, bvh_dir=bvh_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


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
    parser.add_argument(
        "--download-bvh",
        metavar="OUT_DIR",
        help="Download and SHA-256 verify filtered BVH files into OUT_DIR",
    )
    parser.add_argument(
        "--emit-audit-manifest",
        metavar="OUT_JSON",
        help="Write batch Instinct clip-audit JSON manifest to OUT_JSON",
    )
    parser.add_argument("--verify-file", help="Local motion file to SHA-256 verify")
    parser.add_argument("--expected-sha256", help="Expected 64-hex SHA-256 digest")
    return parser


def main(
    argv: list[str] | None = None,
    opener: Callable[..., Any] | None = None,
) -> int:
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

    if args.download_bvh:
        try:
            filtered = download_bvh_entries(
                filtered,
                args.download_bvh,
                opener=opener,
            )
        except Sha256MismatchError as exc:
            print(f"SHA256 MISMATCH: {exc}", file=sys.stderr)
            return 1
        except (ValueError, OSError, urllib.error.URLError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.emit_audit_manifest:
        try:
            write_audit_manifest(
                filtered,
                args.emit_audit_manifest,
                bvh_dir=args.download_bvh,
            )
        except (ValueError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.manifest_only:
        print(json.dumps({"count": len(filtered), "entries": filtered}, indent=2, ensure_ascii=False))
        return 0

    if args.list or (not args.download_bvh and not args.emit_audit_manifest):
        for item in filtered:
            print(
                f"{item['id']}\t{item['frames']}f\t{item['seconds']}s\t"
                f"featured={item['featured'] or '-'}\t{item['en']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
