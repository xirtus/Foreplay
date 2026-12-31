#!/usr/bin/env python3
"""3-way C-ABI drift checker for `foreplay-eris::society::cartridge`.

Verifies exact parity across:
  1. `crates/foreplay-eris/src/society/cartridge.rs` (plus sibling `culture_field.rs` when present)
  2. `crates/foreplay-eris/include/foreplay_eris_society.h`
  3. `crates/foreplay-eris/docs/C_ABI.md`

Checks:
  - Exported C symbol set parity (`#[unsafe(no_mangle)] extern "C" fn` == `.h` == `C_ABI.md`).
  - `ERIS_*` status codes and `MAX_*` / lane constants value parity across all 3 sources.
  - `ErisForecastResult` struct byte size, field order, field names, mapped C types, and `offsetof`
    parity across Rust `const` asserts, C `_Static_assert`/`static_assert`, and `C_ABI.md`.

Pure stdlib Python 3; exits 0 when clean, 1 with exact diff on any drift.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

RUST_TO_C_TYPE: dict[str, str] = {
    "u64": "uint64_t",
    "i64": "int64_t",
    "u32": "uint32_t",
    "i32": "int32_t",
    "u16": "uint16_t",
    "i16": "int16_t",
    "u8": "uint8_t",
    "i8": "int8_t",
    "f32": "float",
    "f64": "double",
    "usize": "size_t",
}

RUST_CONST_TO_HEADER: dict[str, str] = {
    "MAX_CARTRIDGE_EDGES": "ERIS_MAX_CARTRIDGE_EDGES",
    "MAX_FORECAST_QUARTERS": "ERIS_MAX_FORECAST_QUARTERS",
    "DUAL_PROFILE_LANES": "ERIS_DUAL_PROFILE_LANES",
    "CULTURE_AXES": "ERIS_CULTURE_AXES",
    "DUAL_CULTURE_LANES": "ERIS_DUAL_CULTURE_LANES",
}


def _strip_c_comments(text: str) -> str:
    """Strip /* ... */ and // ... comments while preserving line count."""
    pattern = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
    return pattern.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _strip_rust_comments(text: str) -> str:
    """Strip // ... comments (leaving string literals untouched for simple ABI files)."""
    lines: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("//"):
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


def _normalize_int_literal(raw: str) -> int:
    s = raw.strip()
    while s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
    s = s.replace("_", "")
    s = re.sub(r"(?:[uUlL]+)$", "", s)
    return int(s, 0)


def parse_rust_cartridge(text: str, culture_field_text: str | None = None) -> dict[str, Any]:
    cleaned = _strip_rust_comments(text)

    # Exported C symbols: #[unsafe(no_mangle)] ... pub [unsafe] extern "C" fn <name>(
    sym_pat = re.compile(
        r"#\[\s*(?:unsafe\(\s*no_mangle\s*\)|no_mangle)\s*\]"
        r"(?:\s*#\[[^\]]*\])*"
        r"\s*pub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+([a-zA-Z0-9_]+)\s*\(",
        re.MULTILINE,
    )
    symbols = sym_pat.findall(cleaned)

    # Constants
    constants: dict[str, int] = {}
    const_pat = re.compile(r"^\s*pub\s+const\s+([A-Z0-9_]+)\s*:\s*[a-zA-Z0-9_]+\s*=\s*([^;]+);", re.MULTILINE)
    for name, raw_val in const_pat.findall(cleaned):
        if name.startswith("ERIS_"):
            constants[name] = _normalize_int_literal(raw_val)
        elif name in RUST_CONST_TO_HEADER:
            constants[RUST_CONST_TO_HEADER[name]] = _normalize_int_literal(raw_val)

    if culture_field_text is not None:
        cf_clean = _strip_rust_comments(culture_field_text)
        for name, raw_val in const_pat.findall(cf_clean):
            if name in RUST_CONST_TO_HEADER and RUST_CONST_TO_HEADER[name] not in constants:
                constants[RUST_CONST_TO_HEADER[name]] = _normalize_int_literal(raw_val)

    # ErisForecastResult struct fields
    struct_pat = re.compile(
        r"pub\s+struct\s+ErisForecastResult\s*\{([\s\S]*?)\}",
        re.MULTILINE,
    )
    m_struct = struct_pat.search(cleaned)
    fields: list[tuple[str, str]] = []
    if m_struct:
        field_pat = re.compile(r"pub\s+([a-zA-Z0-9_]+)\s*:\s*([a-zA-Z0-9_]+)\s*,")
        for fname, ftype in field_pat.findall(m_struct.group(1)):
            fields.append((fname, RUST_TO_C_TYPE.get(ftype, ftype)))

    # Size & offset assertions
    size_bytes: int | None = None
    m_size = re.search(
        r"size_of::<ErisForecastResult>\(\)\s*==\s*([0-9_]+)",
        cleaned,
    )
    if m_size:
        size_bytes = _normalize_int_literal(m_size.group(1))

    offsets: dict[str, int] = {}
    offset_pat = re.compile(
        r"offset_of!\(\s*ErisForecastResult\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*==\s*([0-9_]+)"
    )
    for fname, raw_off in offset_pat.findall(cleaned):
        offsets[fname] = _normalize_int_literal(raw_off)

    return {
        "symbols": sorted(set(symbols)),
        "symbol_duplicates": sorted({s for s in symbols if symbols.count(s) > 1}),
        "constants": constants,
        "forecast_size": size_bytes,
        "forecast_fields": fields,
        "forecast_offsets": offsets,
    }


def parse_c_header(text: str) -> dict[str, Any]:
    cleaned = _strip_c_comments(text)

    # Constants (#define ERIS_... value)
    constants: dict[str, int] = {}
    define_pat = re.compile(r"^\s*#define\s+(ERIS_[A-Z0-9_]+)\s+(\(?-?[0-9xXa-fA-FuUlL]+\)?)", re.MULTILINE)
    for name, raw_val in define_pat.findall(cleaned):
        if name.startswith("ERIS_INTERNAL_"):
            continue
        constants[name] = _normalize_int_literal(raw_val)

    # typedef struct ErisForecastResult { ... } ErisForecastResult;
    struct_pat = re.compile(
        r"typedef\s+struct\s+ErisForecastResult\s*\{([\s\S]*?)\}\s*ErisForecastResult\s*;",
        re.MULTILINE,
    )
    m_struct = struct_pat.search(cleaned)
    fields: list[tuple[str, str]] = []
    if m_struct:
        field_pat = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*;")
        for ftype, fname in field_pat.findall(m_struct.group(1)):
            fields.append((fname, ftype))

    # static_assert / _Static_assert / ERIS_INTERNAL_STATIC_ASSERT
    assert_prefix = r"(?:ERIS_INTERNAL_STATIC_ASSERT|_Static_assert|static_assert)\s*\("
    size_bytes: int | None = None
    m_size = re.search(
        assert_prefix + r"\s*sizeof\(\s*ErisForecastResult\s*\)\s*==\s*([0-9xXa-fA-FuUlL]+)",
        cleaned,
    )
    if m_size:
        size_bytes = _normalize_int_literal(m_size.group(1))

    offsets: dict[str, int] = {}
    offset_pat = re.compile(
        assert_prefix
        + r"\s*offsetof\(\s*ErisForecastResult\s*,\s*([a-zA-Z0-9_]+)\s*\)\s*==\s*([0-9xXa-fA-FuUlL]+)"
    )
    for fname, raw_off in offset_pat.findall(cleaned):
        offsets[fname] = _normalize_int_literal(raw_off)

    # Function declarations (eris_*)
    body = re.sub(r"^\s*#.*$", "", cleaned, flags=re.MULTILINE)
    body = re.sub(r"\bextern\s+\"C\"\s*\{", "", body)
    symbols: list[str] = []
    proto_pat = re.compile(
        r"^[A-Za-z_][A-Za-z0-9_\s\*]*?\b(eris_[a-zA-Z0-9_]+)\s*\([\s\S]*\)$"
    )
    for stmt in body.split(";"):
        s = stmt.strip()
        if not s or s.startswith("typedef") or s.startswith(("ERIS_INTERNAL_STATIC_ASSERT", "_Static_assert", "static_assert")):
            continue
        m = proto_pat.match(s)
        if m:
            symbols.append(m.group(1))

    return {
        "symbols": sorted(set(symbols)),
        "symbol_duplicates": sorted({s for s in symbols if symbols.count(s) > 1}),
        "constants": constants,
        "forecast_size": size_bytes,
        "forecast_fields": fields,
        "forecast_offsets": offsets,
    }


def _extract_md_section(text: str, heading_pattern: str, stop_pattern: str) -> str:
    m_start = re.search(heading_pattern, text, re.MULTILINE)
    if not m_start:
        return ""
    rest = text[m_start.end() :]
    m_stop = re.search(stop_pattern, rest, re.MULTILINE)
    return rest[: m_stop.start()] if m_stop else rest


def parse_c_abi_md(text: str) -> dict[str, Any]:
    # Symbols from ## API Surface bullets before ### Constants & Status Codes
    api_sec = _extract_md_section(text, r"^##\s+API Surface\s*$", r"^###\s+")
    symbols: list[str] = []
    for line in api_sec.splitlines():
        if line.lstrip().startswith("- "):
            symbols.extend(re.findall(r"`(eris_[a-zA-Z0-9_]+)`", line))

    # Constants from ### Constants & Status Codes markdown table
    const_sec = _extract_md_section(text, r"^###\s+Constants\s*&\s*Status Codes\s*$", r"^#{2,3}\s+")
    constants: dict[str, int] = {}
    const_row_pat = re.compile(r"^\|\s*`(ERIS_[A-Z0-9_]+)`\s*\|\s*`([^`]+)`\s*\|", re.MULTILINE)
    for name, raw_val in const_row_pat.findall(const_sec):
        constants[name] = _normalize_int_literal(raw_val)

    # ErisForecastResult layout table
    m_hdr = re.search(r"^###\s+`ErisForecastResult`\s+Layout\s*\(`(\d+)`\s+bytes[^\n]*$", text, re.MULTILINE)
    size_bytes = int(m_hdr.group(1), 10) if m_hdr else None
    layout_sec = _extract_md_section(text, r"^###\s+`ErisForecastResult`\s+Layout[^\n]*$", r"^#{2,3}\s+")
    row_pat = re.compile(
        r"^\|\s*`(\d+)`\s*\|\s*`([a-zA-Z0-9_]+)`\s*\|\s*`([a-zA-Z0-9_]+)`\s*\|",
        re.MULTILINE,
    )
    fields: list[tuple[str, str]] = []
    offsets: dict[str, int] = {}
    for raw_off, fname, ftype in row_pat.findall(layout_sec):
        off = int(raw_off, 10)
        fields.append((fname, ftype))
        offsets[fname] = off

    return {
        "symbols": sorted(set(symbols)),
        "symbol_duplicates": sorted({s for s in symbols if symbols.count(s) > 1}),
        "constants": constants,
        "forecast_size": size_bytes,
        "forecast_fields": fields,
        "forecast_offsets": offsets,
    }


def _diff_sets(label_a: str, set_a: set[str], label_b: str, set_b: set[str], kind: str) -> list[str]:
    errs: list[str] = []
    only_a = sorted(set_a - set_b)
    only_b = sorted(set_b - set_a)
    if only_a:
        errs.append(f"{kind} only in {label_a} (missing from {label_b}): {only_a}")
    if only_b:
        errs.append(f"{kind} only in {label_b} (missing from {label_a}): {only_b}")
    return errs


def check_drift(
    cartridge_rs: str,
    header_h: str,
    c_abi_md: str,
    *,
    culture_field_rs: str | None = None,
) -> dict[str, Any]:
    """Compare all 3 ABI sources and return a structured drift report."""
    rust = parse_rust_cartridge(cartridge_rs, culture_field_text=culture_field_rs)
    hdr = parse_c_header(header_h)
    doc = parse_c_abi_md(c_abi_md)
    errors: list[str] = []

    for label, parsed in (("cartridge.rs", rust), ("foreplay_eris_society.h", hdr), ("C_ABI.md", doc)):
        if parsed["symbol_duplicates"]:
            errors.append(f"duplicate exported symbols in {label}: {parsed['symbol_duplicates']}")
        if not parsed["symbols"]:
            errors.append(f"no exported symbols parsed from {label}")

    # 1. Exported symbol parity (3-way)
    rs_syms, h_syms, md_syms = set(rust["symbols"]), set(hdr["symbols"]), set(doc["symbols"])
    errors.extend(_diff_sets("cartridge.rs", rs_syms, "foreplay_eris_society.h", h_syms, "symbols"))
    errors.extend(_diff_sets("cartridge.rs", rs_syms, "C_ABI.md", md_syms, "symbols"))
    errors.extend(_diff_sets("foreplay_eris_society.h", h_syms, "C_ABI.md", md_syms, "symbols"))

    # 2. Constants & status codes parity
    h_consts, md_consts, rs_consts = hdr["constants"], doc["constants"], rust["constants"]
    errors.extend(_diff_sets("foreplay_eris_society.h", set(h_consts), "C_ABI.md", set(md_consts), "constants"))
    for name in sorted(set(h_consts) & set(md_consts)):
        if h_consts[name] != md_consts[name]:
            errors.append(f"constant value drift {name}: .h={h_consts[name]} vs C_ABI.md={md_consts[name]}")

    # Check Rust constants against .h (when culture_field.rs is omitted, allow CULTURE_AXES/DUAL_CULTURE_LANES only in .h/.md)
    optional_without_cf = set() if culture_field_rs is not None else {"ERIS_CULTURE_AXES", "ERIS_DUAL_CULTURE_LANES"}
    rs_expected = set(h_consts) - optional_without_cf
    only_rs = sorted(set(rs_consts) - set(h_consts))
    missing_rs = sorted(rs_expected - set(rs_consts))
    if only_rs:
        errors.append(f"constants only in Rust (missing from .h): {only_rs}")
    if missing_rs:
        errors.append(f"constants only in .h (missing from Rust): {missing_rs}")
    for name in sorted(set(rs_consts) & set(h_consts)):
        if rs_consts[name] != h_consts[name]:
            errors.append(f"constant value drift {name}: Rust={rs_consts[name]} vs .h={h_consts[name]}")

    # 3. ErisForecastResult size, field order, types, and offsetof parity
    for label, parsed in (("cartridge.rs", rust), ("foreplay_eris_society.h", hdr), ("C_ABI.md", doc)):
        if parsed["forecast_size"] is None:
            errors.append(f"missing ErisForecastResult size assertion/header in {label}")
    if rust["forecast_size"] != hdr["forecast_size"] or rust["forecast_size"] != doc["forecast_size"]:
        errors.append(
            f"ErisForecastResult size drift: Rust={rust['forecast_size']} .h={hdr['forecast_size']} C_ABI.md={doc['forecast_size']}"
        )

    if rust["forecast_fields"] != hdr["forecast_fields"]:
        errors.append(
            f"ErisForecastResult fields drift (Rust vs .h): {rust['forecast_fields']} != {hdr['forecast_fields']}"
        )
    if rust["forecast_fields"] != doc["forecast_fields"]:
        errors.append(
            f"ErisForecastResult fields drift (Rust vs C_ABI.md): {rust['forecast_fields']} != {doc['forecast_fields']}"
        )

    all_offset_keys = sorted(set(rust["forecast_offsets"]) | set(hdr["forecast_offsets"]) | set(doc["forecast_offsets"]))
    for fname in all_offset_keys:
        vals = (
            rust["forecast_offsets"].get(fname),
            hdr["forecast_offsets"].get(fname),
            doc["forecast_offsets"].get(fname),
        )
        if len(set(vals)) != 1 or vals[0] is None:
            errors.append(
                f"ErisForecastResult offsetof({fname}) drift: Rust={vals[0]} .h={vals[1]} C_ABI.md={vals[2]}"
            )

    # Deduplicate while preserving order
    unique_errors = list(dict.fromkeys(errors))
    return {
        "ok": len(unique_errors) == 0,
        "counts": {
            "symbols_rust": len(rust["symbols"]),
            "symbols_header": len(hdr["symbols"]),
            "symbols_md": len(doc["symbols"]),
            "constants_rust": len(rs_consts),
            "constants_header": len(h_consts),
            "constants_md": len(md_consts),
            "forecast_size_rust": rust["forecast_size"],
            "forecast_size_header": hdr["forecast_size"],
            "forecast_size_md": doc["forecast_size"],
            "forecast_fields": len(rust["forecast_fields"]),
        },
        "errors": unique_errors,
    }


def check_repo_root(repo_root: Path) -> dict[str, Any]:
    base = repo_root / "crates" / "foreplay-eris"
    cartridge_path = base / "src" / "society" / "cartridge.rs"
    culture_path = base / "src" / "society" / "culture_field.rs"
    header_path = base / "include" / "foreplay_eris_society.h"
    md_path = base / "docs" / "C_ABI.md"

    missing = [str(p) for p in (cartridge_path, header_path, md_path) if not p.is_file()]
    if missing:
        return {"ok": False, "counts": {}, "errors": [f"missing ABI source file: {m}" for m in missing]}

    return check_drift(
        cartridge_path.read_text(encoding="utf-8"),
        header_path.read_text(encoding="utf-8"),
        md_path.read_text(encoding="utf-8"),
        culture_field_rs=culture_path.read_text(encoding="utf-8") if culture_path.is_file() else None,
    )


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Verify 3-way C-ABI parity across cartridge.rs, .h, and C_ABI.md.")
    ap.add_argument("--repo-root", default=str(default_root), help="Repository root containing crates/foreplay-eris")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    report = check_repo_root(Path(args.repo_root))
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["ok"]:
        c = report["counts"]
        print(
            f"OK: C-ABI 3-way parity verified "
            f"(symbols {c['symbols_rust']}/{c['symbols_header']}/{c['symbols_md']}, "
            f"constants {c['constants_rust']}/{c['constants_header']}/{c['constants_md']}, "
            f"ErisForecastResult {c['forecast_size_rust']}B / {c['forecast_fields']} fields)"
        )
    else:
        print("FAIL: C-ABI 3-way drift detected:", file=sys.stderr)
        for err in report["errors"]:
            print(f"  - {err}", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
