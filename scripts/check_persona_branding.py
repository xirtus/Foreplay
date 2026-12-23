#!/usr/bin/env python3
"""Lexical branding gate for product-facing Persona / Super Persona copy.

The gate scans only curated product copy: the persona overview docs, the
Super Persona specification, package descriptions, and Rust doc comments in
the persona crates and the persona Studio. It intentionally does NOT scan
research studies, legal provenance records, probe scripts, literal serialized
class names, file/type names, or command names: those are required evidence
or compatibility identifiers (see docs/persona/branding-and-trademark-scrub.md).

Inside the scanned prose, inline code spans, fenced code blocks and URLs are
ignored because they carry observed identifiers, commands and citation URLs.
A line may be exempted from the gate for factual provenance by adding the
marker `branding-allow` in an HTML comment, for example:

    | `MetaHuman` reference bytes | ... | <!-- branding-allow: source rights -->

Usage:
    python3 scripts/check_persona_branding.py
    python3 scripts/check_persona_branding.py --list

Exit status is 0 when clean and 1 when a product-facing prose line contains
`Unreal` or `MetaHuman` (case-insensitive).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PRODUCT_DOCS = (
    "docs/persona/README.md",
    "docs/persona/super-persona.md",
    "docs/persona/metahuman-native-preview.md",
)

PACKAGE_METADATA = (
    "crates/foreplay-persona/Cargo.toml",
    "crates/super-persona/Cargo.toml",
)

DOC_COMMENT_SOURCES = (
    "crates/foreplay-persona/src",
    "crates/super-persona/src",
    "crates/foreplay-persona/examples",
    "crates/super-persona/examples",
    "crates/foreplay-editor/src/persona_studio.rs",
    "crates/foreplay-editor/src/persona_studio/source_intake.rs",
)

BANNED = re.compile(r"\b(unreal|metahuman)\b", re.IGNORECASE)
INLINE_CODE = re.compile(r"`[^`]*`")
MARKDOWN_LINK_TARGET = re.compile(r"\]\([^)]*\)")
URL = re.compile(r"https?://\S+")
HTML_COMMENT = re.compile(r"<!--.*?-->")


def prose_for_scan(line: str) -> str:
    """Drop inline code, URLs and HTML comments before checking a line."""
    cleaned = HTML_COMMENT.sub("", line)
    cleaned = MARKDOWN_LINK_TARGET.sub("]", cleaned)
    cleaned = URL.sub("", cleaned)
    cleaned = INLINE_CODE.sub("", cleaned)
    return cleaned


def markdown_findings(path: Path) -> list[tuple[int, str, str]]:
    findings: list[tuple[int, str, str]] = []
    fenced = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or "branding-allow" in line:
            continue
        if BANNED.search(prose_for_scan(line)):
            findings.append((number, line.strip(), "product doc prose"))
    return findings


def metadata_findings(path: Path) -> list[tuple[int, str, str]]:
    findings: list[tuple[int, str, str]] = []
    in_package = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if stripped.startswith("["):
            in_package = stripped == "[package]"
            continue
        if in_package and stripped.startswith("description"):
            if "branding-allow" not in line and BANNED.search(prose_for_scan(line)):
                findings.append((number, stripped, "package description"))
    return findings


def doc_comment_findings(path: Path) -> list[tuple[int, str, str]]:
    findings: list[tuple[int, str, str]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.lstrip()
        if not (stripped.startswith("//!") or stripped.startswith("///")):
            continue
        if "branding-allow" in line:
            continue
        text = stripped.split(" ", 1)[1] if " " in stripped else ""
        if BANNED.search(prose_for_scan(text)):
            findings.append((number, stripped, "Rust doc comment"))
    return findings


def collect() -> list[tuple[str, int, str, str]]:
    results: list[tuple[str, int, str, str]] = []
    for relative in PRODUCT_DOCS:
        for number, line, kind in markdown_findings(ROOT / relative):
            results.append((relative, number, line, kind))
    for relative in PACKAGE_METADATA:
        for number, line, kind in metadata_findings(ROOT / relative):
            results.append((relative, number, line, kind))
    for relative in DOC_COMMENT_SOURCES:
        target = ROOT / relative
        files = [target] if target.is_file() else sorted(target.rglob("*.rs"))
        for path in files:
            for number, line, kind in doc_comment_findings(path):
                results.append((path.relative_to(ROOT).as_posix(), number, line, kind))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--list",
        action="store_true",
        help="print every scanned path before reporting findings",
    )
    args = parser.parse_args()

    if args.list:
        for relative in PRODUCT_DOCS + PACKAGE_METADATA:
            print(f"scan: {relative}")
        for relative in DOC_COMMENT_SOURCES:
            target = ROOT / relative
            files = [target] if target.is_file() else sorted(target.rglob("*.rs"))
            for path in files:
                print(f"scan: {path.relative_to(ROOT).as_posix()} (doc comments)")

    findings = collect()
    for relative, number, line, kind in findings:
        print(f"{relative}:{number}: {kind}: {line}")
    if findings:
        print(
            f"\nFAIL: {len(findings)} product-facing line(s) still use a third-party product name. "
            "Use neutral wording (commercial software reference / reference-character format / "
            "commercial DCC package), or add the documented branding-allow provenance marker.",
            file=sys.stderr,
        )
        return 1
    print(
        "PASS: product-facing Persona / Super Persona copy is free of "
        "Unreal/MetaHuman branding (identifier and citation exemptions documented)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
