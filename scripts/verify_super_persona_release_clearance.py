#!/usr/bin/env python3
"""Verify the Super Persona release asset allowlist.

This is an engineering gate, not a legal-clearance opinion.

Default mode checks the repository without reading ignored material:
  - validates the allowlist itself, its license ids and every recorded digest;
  - checks the top-level LICENSE/NOTICE and license texts it records;
  - checks workspace crate license fields against the allowlist's two SPDX ids;
  - lists tracked and untracked-but-not-ignored files with Git (no files are
    fetched, written, or removed), then requires every asset-like file in the
    Persona asset roots to have an allowlist entry.  Reference-like file names
    and any tracked path under port_mounts/ are rejected.

--bundle PATH checks a built/extracted bundle (for example an .app or a clean
release directory).  Every asset-like file in the bundle must match an allowed
SHA-256; reference-like names are rejected, and an MHR starter requires its
Apache-2.0 license text to be present in the same bundle.  Bundle checks are
read-only and do not follow symlinks.

Exit status: 0 clean (warnings allowed), 1 errors found, 2 setup/usage error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA = "foreplay.super-persona.release-asset-allowlist/1"
SHA256_RE = re.compile(r"^[a-f0-9]{64}$")
ALLOWED_REDISTRIBUTION = {"approved", "approved_with_notice", "conditional"}
DEFAULT_ALLOWLIST = "docs/persona/super-persona-release-allowlist.json"
SKIP_DIRS = {".git", "target", "node_modules", "__pycache__", ".ruff_cache"}
LICENSE_NAME_HINTS = ("license", "licence", "notice", "copying")


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": not self.errors,
            "errors": self.errors,
            "warnings": self.warnings,
            "summary": self.summary,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def posix_relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def is_safe_relative(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    if value.startswith("/") or value.endswith("/"):
        return False
    parts = value.split("/")
    return all(part and part not in {".", ".."} for part in parts)


def asset_extensions(manifest: dict[str, Any]) -> set[str]:
    return {extension.lower() for extension in manifest["scan"]["asset_extensions"]}


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        return [f"allowlist schema must be {SCHEMA!r}"]
    licenses = manifest.get("licenses")
    if not isinstance(licenses, dict) or not licenses:
        return ["allowlist has no licenses map"]
    for license_id, record in licenses.items():
        if not isinstance(record, dict) or not record.get("name"):
            errors.append(f"license {license_id!r} has no name")
            continue
        text_path = record.get("text_path")
        if text_path is not None:
            if not is_safe_relative(text_path):
                errors.append(f"license {license_id!r} has unsafe text_path {text_path!r}")
            expected = record.get("sha256")
            if expected is not None and not SHA256_RE.match(str(expected)):
                errors.append(f"license {license_id!r} has invalid text sha256")
    scan = manifest.get("scan")
    if not isinstance(scan, dict):
        return errors + ["allowlist has no scan block"]
    for key in ("asset_extensions", "asset_roots", "forbidden_path_tokens",
                "forbidden_path_components", "allowed_workspace_licenses"):
        if not isinstance(scan.get(key), list):
            errors.append(f"scan.{key} must be a list")
    required = manifest.get("required_files")
    entries = manifest.get("entries")
    bundle = manifest.get("bundle_assets")
    if not isinstance(required, list) or not isinstance(entries, list) or not isinstance(bundle, list):
        return errors + ["required_files, entries and bundle_assets must be lists"]
    ids: set[str] = set()
    paths: set[str] = set()
    for section, rows in (("entries", entries), ("bundle_assets", bundle)):
        for index, row in enumerate(rows):
            label = f"{section}[{index}]"
            if not isinstance(row, dict):
                errors.append(f"{label} is not an object")
                continue
            for key in ("sha256", "license_id", "redistribution"):
                if not row.get(key):
                    errors.append(f"{label} missing {key}")
            if not SHA256_RE.match(str(row.get("sha256", ""))):
                errors.append(f"{label} has invalid sha256")
            if row.get("license_id") not in licenses:
                errors.append(f"{label} uses unknown license id {row.get('license_id')!r}")
            if row.get("redistribution") not in ALLOWED_REDISTRIBUTION:
                errors.append(f"{label} has invalid redistribution {row.get('redistribution')!r}")
            required_license = row.get("required_license_sha256")
            if required_license is not None and not SHA256_RE.match(str(required_license)):
                errors.append(f"{label} has invalid required_license_sha256")
            if section == "entries":
                row_id = row.get("id")
                if not isinstance(row_id, str) or not row_id:
                    errors.append(f"{label} missing id")
                elif row_id in ids:
                    errors.append(f"{label} duplicates id {row_id!r}")
                else:
                    ids.add(row_id)
            if section == "entries":
                path = row.get("path")
                if not is_safe_relative(path):
                    errors.append(f"{label} has unsafe path {path!r}")
                elif path in paths:
                    errors.append(f"{label} duplicates path {path!r}")
                else:
                    paths.add(path)
                if "bytes" in row and (not isinstance(row["bytes"], int) or row["bytes"] < 0):
                    errors.append(f"{label} has invalid bytes")
    for index, row in enumerate(required):
        if not isinstance(row, dict) or not is_safe_relative(row.get("path")) or not SHA256_RE.match(str(row.get("sha256", ""))):
            errors.append(f"required_files[{index}] needs a safe path and sha256")
    return errors


def check_required_files(root: Path, manifest: dict[str, Any], report: Report) -> set[str]:
    hashes: set[str] = set()
    checked = 0
    for row in manifest["required_files"]:
        path = root / row["path"]
        if not path.is_file():
            report.error(f"required licence/notice file missing: {row['path']}")
            continue
        digest = sha256_file(path)
        if digest != row["sha256"]:
            report.error(f"required file digest differs from allowlist: {row['path']} (got {digest})")
            continue
        hashes.add(digest)
        checked += 1
    report.summary["required_files_checked"] = checked
    return hashes


def check_entries(root: Path, manifest: dict[str, Any], report: Report) -> set[str]:
    hashes: set[str] = set()
    checked = 0
    for row in manifest["entries"]:
        path = root / row["path"]
        if not path.is_file():
            report.error(f"allowlisted asset missing from repository: {row['path']}")
            continue
        digest = sha256_file(path)
        if digest != row["sha256"]:
            report.error(f"allowlisted asset digest mismatch: {row['path']} (got {digest})")
            continue
        size = path.stat().st_size
        if "bytes" in row and size != row["bytes"]:
            report.error(f"allowlisted asset size mismatch: {row['path']} (got {size})")
            continue
        hashes.add(digest)
        checked += 1
        if row["redistribution"] == "conditional":
            conditions = "; ".join(row.get("conditions", [])) or "owner/legal record still required"
            report.warning(f"conditional asset {row['id']} ({row['path']}): {conditions}")
    report.summary["allowlist_entries_checked"] = checked
    return hashes


def workspace_license_check(root: Path, manifest: dict[str, Any], report: Report) -> int:
    manifest_path = root / "Cargo.toml"
    if not manifest_path.is_file():
        return 0
    try:
        cargo = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        report.error(f"cannot read workspace Cargo.toml: {error}")
        return 0
    members = cargo.get("workspace", {}).get("members", [])
    allowed = set(manifest["scan"].get("allowed_workspace_licenses", []))
    count = 0
    for member in members:
        member_path = root / member / "Cargo.toml"
        if not member_path.is_file():
            report.error(f"workspace member without Cargo.toml: {member}")
            continue
        try:
            package = tomllib.loads(member_path.read_text(encoding="utf-8")).get("package", {})
        except (OSError, tomllib.TOMLDecodeError) as error:
            report.error(f"cannot read {member}/Cargo.toml: {error}")
            continue
        count += 1
        license_id = package.get("license")
        if license_id not in allowed:
            report.error(f"unknown/unexpected workspace crate license: {member} has {license_id!r}, expected one of {sorted(allowed)}")
    report.summary["workspace_crates_license_fields_checked"] = count
    return count


def _git_candidates(root: Path, report: Report) -> list[str] | None:
    import subprocess
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        report.warning(f"git file listing unavailable ({error}); falling back to filesystem walk")
        return None
    return sorted({p.decode("utf-8", "replace") for p in result.stdout.split(b"\0") if p})


def _walk_candidates(root: Path, report: Report) -> list[str]:
    found: list[str] = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        for name in files:
            path = Path(directory) / name
            if path.is_symlink():
                continue
            if "port_mounts" in path.relative_to(root).parts:
                continue
            found.append(posix_relative(path, root))
    return sorted(found)


def _candidate_file(root: Path, relative: str) -> Path | None:
    path = root / relative
    if path.is_symlink() or not path.is_file():
        return None
    return path


def scan_repository(root: Path, manifest: dict[str, Any], report: Report) -> None:
    allowed_assets = {row["path"]: row for row in manifest["entries"]}
    extensions = asset_extensions(manifest)
    roots = tuple(manifest["scan"]["asset_roots"])
    forbidden_tokens = [token.lower() for token in manifest["scan"]["forbidden_path_tokens"]]
    forbidden_components = set(manifest["scan"]["forbidden_path_components"])
    candidates = _git_candidates(root, report)
    if candidates is None:
        candidates = _walk_candidates(root, report)
    scanned_assets = 0
    developer_hits: list[str] = []
    marker = manifest["scan"].get("developer_path_marker", "")
    for relative in candidates:
        path = _candidate_file(root, relative)
        if path is None:
            continue
        parts = relative.split("/")
        if any(part in forbidden_components for part in parts):
            report.error(f"reference/local path present in tracked or non-ignored tree: {relative}")
            continue
        is_asset = Path(relative).suffix.lower() in extensions
        if is_asset and any(token in relative.lower() for token in forbidden_tokens):
            report.error(f"reference-like asset filename in tree: {relative}")
            continue
        in_scope = relative.startswith(roots)
        if in_scope and is_asset:
            scanned_assets += 1
            if relative not in allowed_assets:
                report.error(f"asset-like file has no allowlist entry: {relative}")
        if in_scope and marker and path.suffix.lower() in {".rs", ".toml", ".py", ".json", ".md"}:
            try:
                if marker.encode() in path.read_bytes():
                    developer_hits.append(relative)
            except OSError:
                pass
    report.summary["asset_like_files_in_scope_scanned"] = scanned_assets
    report.summary["candidate_files_listed"] = len(candidates)
    if developer_hits:
        report.warning(
            "developer home path marker in "
            f"{len(developer_hits)} file(s) under persona scope (remove before release): "
            + ", ".join(developer_hits[:8])
        )


def _bundle_files(bundle: Path) -> Iterable[Path]:
    for directory, dirs, files in os.walk(bundle, followlinks=False):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        for name in files:
            yield Path(directory) / name


def scan_bundle(bundle: Path, manifest: dict[str, Any], report: Report) -> None:
    extensions = asset_extensions(manifest)
    forbidden_tokens = [token.lower() for token in manifest["scan"]["forbidden_path_tokens"]]
    forbidden_components = set(manifest["scan"]["forbidden_path_components"])
    developer_marker = manifest["scan"].get("developer_path_marker", "")
    allowed: dict[str, dict[str, Any]] = {}
    for row in manifest["entries"]:
        allowed[row["sha256"]] = {"kind": "repo-entry", **row}
    for row in manifest["bundle_assets"]:
        allowed[row["sha256"]] = {"kind": "bundle-asset", **row}
    required_licenses: dict[str, str] = {}
    license_hashes: set[str] = set()
    assets = 0
    total_files = 0
    for path in _bundle_files(bundle):
        total_files += 1
        relative = posix_relative(path, bundle)
        parts = relative.split("/")
        if any(part in forbidden_components for part in parts):
            report.error(f"{bundle}: forbidden path component: {relative}")
            continue
        if path.is_symlink():
            report.error(f"{bundle}: symlinks are not accepted in a release bundle: {relative}")
            continue
        suffix = path.suffix.lower()
        is_asset = suffix in extensions
        name_lower = path.name.lower()
        looks_like_license = (suffix in {".txt", ".md", ".rst"} or any(h in name_lower for h in LICENSE_NAME_HINTS)) and path.stat().st_size < 2 * 1024 * 1024
        text_like = suffix in {".plist", ".fscn", ".foreplay", ".json", ".md", ".txt", ".rs", ".toml", ".py"}
        if is_asset and any(token in relative.lower() for token in forbidden_tokens):
            report.error(f"{bundle}: reference-like asset filename: {relative}")
            continue
        if not is_asset and not looks_like_license and not text_like:
            continue
        try:
            digest = sha256_file(path)
        except OSError as error:
            report.error(f"{bundle}: cannot read {relative}: {error}")
            continue
        if text_like and path.stat().st_size < 5 * 1024 * 1024:
            try:
                content = path.read_bytes()
            except OSError:
                content = b""
            if developer_marker and developer_marker.encode() in content:
                report.error(f"{bundle}: developer home path in bundled text file: {relative}")
            if path.name == "Info.plist":
                try:
                    import plistlib
                    parsed = plistlib.loads(content)
                except Exception:
                    parsed = {}
                environment = parsed.get("LSEnvironment", {}) if isinstance(parsed, dict) else {}
                if isinstance(environment, dict):
                    for key, value in environment.items():
                        if not isinstance(value, str):
                            continue
                        lowered = value.lower()
                        if value.startswith("/") or "persona-tripo-cast" in lowered or "humanoit" in lowered:
                            report.error(
                                f"{bundle}: Info.plist LSEnvironment {key} points outside the bundle "
                                f"({value!r}); rebuild without local reference paths"
                            )
        if looks_like_license:
            license_hashes.add(digest)
        if is_asset:
            assets += 1
            row = allowed.get(digest)
            if row is None:
                report.error(f"{bundle}: asset is not allowlisted: {relative} (sha256 {digest})")
                continue
            required = row.get("required_license_sha256")
            if required:
                required_licenses.setdefault(required, f"{row.get('id') or row.get('name_hint') or relative}")
            if row.get("redistribution") == "conditional":
                conditions = "; ".join(row.get("conditions", [])) or "owner/legal record still required"
                report.warning(f"{bundle}: conditional bundle asset {row.get('id') or row.get('name_hint')}: {conditions}")
    for required, identity in required_licenses.items():
        if required not in license_hashes:
            report.error(
                f"{bundle}: asset {identity} requires its license text (sha256 {required}) in the same bundle"
            )
    report.summary.setdefault("bundles", []).append(
        {"path": str(bundle), "files": total_files, "asset_like_files": assets}
    )


def load_manifest(path: Path, report: Report) -> dict[str, Any] | None:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        report.error(f"cannot load allowlist {path}: {error}")
        return None
    for message in validate_manifest(manifest):
        report.error(f"allowlist: {message}")
    return manifest if not report.errors else manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="repository root (default: parent of this script)")
    parser.add_argument("--allowlist", type=Path, default=None,
                        help="allowlist JSON (default: ROOT/docs/persona/super-persona-release-allowlist.json)")
    parser.add_argument("--bundle", type=Path, action="append", default=[], metavar="PATH",
                        help="also scan a built/extracted release bundle; may be repeated")
    parser.add_argument("--bundle-only", action="store_true",
                        help="validate the allowlist and scan only the --bundle path(s), without the repository scan")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root.resolve()
    allowlist_path = args.allowlist.resolve() if args.allowlist else root / DEFAULT_ALLOWLIST
    if not root.is_dir():
        print(f"error: root is not a directory: {root}", file=sys.stderr)
        return 2
    report = Report()
    manifest = load_manifest(allowlist_path, report)
    if manifest is not None and not report.errors:
        if args.bundle_only and not args.bundle:
            report.error("--bundle-only requires at least one --bundle PATH")
        if not args.bundle_only:
            required_hashes = check_required_files(root, manifest, report)
            check_entries(root, manifest, report)
            workspace_license_check(root, manifest, report)
            scan_repository(root, manifest, report)
            # The entries' required license digests should be represented by the checked files.
            for row in manifest["entries"]:
                required = row.get("required_license_sha256")
                if required and required not in required_hashes:
                    report.error(f"allowlisted asset {row['id']} requires license text sha256 {required}, which is not in required_files")
        for bundle in args.bundle:
            bundle_path = bundle.resolve()
            if not bundle_path.is_dir():
                report.error(f"bundle path is not a directory: {bundle_path}")
                continue
            scan_bundle(bundle_path, manifest, report)
    result = report.as_dict()
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(("PASS" if result["ok"] else "FAIL") + f": Super Persona release asset gate ({root})")
        print(f"  allowlist: {allowlist_path}")
        for key, value in report.summary.items():
            if key != "bundles":
                print(f"  {key}: {value}")
        for bundle in report.summary.get("bundles", []):
            print(f"  bundle {bundle['path']}: {bundle['asset_like_files']} asset-like of {bundle['files']} files")
        for warning in report.warnings:
            print(f"  WARNING: {warning}")
        for error in report.errors:
            print(f"  ERROR: {error}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
