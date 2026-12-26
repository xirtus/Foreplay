#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Flywheel Museum-Ware & Toggle Honesty Gate for `foreplay-render::rays_house`.

Scans `crates/foreplay-render/src/rays_house/` for:
1. Module wiring status across `pipeline.rs`, `backend.rs`, and external crates
   (`foreplay-render/src/` outside `rays_house/`, `foreplay-player`, `foreplay-editor`).
2. Suspicious counter-only toggles in `pipeline.rs` and `backend.rs`, e.g.
   `if self.<flag> { self.<counter> = self.<counter>.saturating_add(1); }`
   or `if self.<flag> { self.<counter> += 1; }` with no other statements.
3. `create_bind_group(` call-site counts per file across all `rays_house/**/*.rs`.
4. Hygiene hazards in `rays_house/**/*.rs`: `#[allow(dead_code)]`, `todo!(`,
   `unimplemented!(`, `unsafe `, and discarded `let _ = ...ensure_bind_group(`.
5. Informational Player/Editor live-exposure audit for `pub fn set_*_enabled` and
   `pub fn set_bvh_builder` toggles defined in `rays_house/{pipeline,backend}.rs`.
6. Informational `1080p` (`1920x1080`) / `4K` (`3840x2160`) per-binding `128 MiB`
   wall audit for `size_of::<...>()` full-res buffer formulas in `pipeline.rs`.

Usage:
    python3 scripts/check_rayshouse_wiring.py
    python3 scripts/check_rayshouse_wiring.py --json
    python3 scripts/check_rayshouse_wiring.py --strict
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

PIXELS_1080P = 1920 * 1080
PIXELS_4K = 3840 * 2160
BINDING_LIMIT_BYTES = 128 * 1024 * 1024
APPROACH_THRESHOLD_RATIO = 0.70

_PRIMITIVE_SIZES: dict[str, int] = {
    "u8": 1,
    "i8": 1,
    "bool": 1,
    "u16": 2,
    "i16": 2,
    "f16": 2,
    "u32": 4,
    "i32": 4,
    "f32": 4,
    "u64": 8,
    "i64": 8,
    "f64": 8,
    "u128": 16,
    "i128": 16,
}


def repo_root_from_script() -> Path:
    return Path(__file__).resolve().parent.parent


def strip_rust_comments_and_strings(source: str, *, preserve_strings: bool = False) -> str:
    """Strip Rust `//`, `///`, `/* ... */` comments (and optionally strings),
    preserving newlines so line numbers remain exact."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue

        if not preserve_strings:
            # Raw string literal: r#"..."# or br#"..."#
            if ch == "r" or (ch == "b" and nxt == "r"):
                j = i + 2 if ch == "b" else i + 1
                hashes = 0
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and source[j] == '"':
                    closing = '"' + ("#" * hashes)
                    end = source.find(closing, j + 1)
                    if end == -1:
                        end = n
                    else:
                        end += len(closing)
                    for c in source[i:end]:
                        out.append("\n" if c == "\n" else " ")
                    i = end
                    continue

            # Regular string literal "..."
            if ch == '"':
                out.append(" ")
                i += 1
                while i < n:
                    c = source[i]
                    if c == "\\":
                        if i + 1 < n:
                            out.append("\n" if source[i + 1] == "\n" else "  ")
                            i += 2
                        else:
                            i += 1
                        continue
                    if c == '"':
                        out.append(" ")
                        i += 1
                        break
                    out.append("\n" if c == "\n" else " ")
                    i += 1
                continue

            # Character literal (avoid stripping lifetimes like `'a`).
            if ch == "'" and i + 2 < n:
                if nxt == "\\":
                    end = source.find("'", i + 2)
                    if end != -1 and end - i <= 10:
                        out.append(" " * (end + 1 - i))
                        i = end + 1
                        continue
                elif source[i + 2] == "'":
                    out.append("   ")
                    i += 3
                    continue

        out.append(ch)
        i += 1

    return "".join(out)


def find_module_references(clean_text: str, module_name: str, *, same_parent: bool) -> bool:
    """Return True if `module_name` is imported or referenced as a module path."""
    mod = re.escape(module_name)
    patterns = [
        rf"\brays_house\s*::\s*{mod}\b",
        rf"\brays_house\s*::\s*\{{[^}}]*\b{mod}\b",
    ]
    if same_parent:
        patterns.extend(
            [
                rf"\bsuper\s*::\s*{mod}\b",
                rf"\bsuper\s*::\s*\{{[^}}]*\b{mod}\b",
            ]
        )
    return any(re.search(pat, clean_text, re.DOTALL) for pat in patterns)


def find_counter_only_toggles(file_path: Path, rel_path: str) -> list[dict[str, Any]]:
    """Detect `if self.<flag> { <counter increment stmt(s)> }` blocks with no
    other statements inside (supports `saturating_add(1)`, `wrapping_add(1)`,
    `= x + 1`, `+= 1`, and multi-counter blocks)."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    clean = strip_rust_comments_and_strings(raw)

    # Match `if self.<flag> { ... }` (excluding `if let`, `else if` is fine to catch).
    if_re = re.compile(r"\bif\s+self\.([A-Za-z_][A-Za-z0-9_]*)\s*\{")
    counter_stmt_re = re.compile(
        r"""^
        (?P<lhs>(?:self\.)?[A-Za-z_][A-Za-z0-9_]*)
        (?:
            \s*=\s*(?P<rhs_method>(?:self\.)?[A-Za-z_][A-Za-z0-9_]*)\.(?:saturating_add|wrapping_add)\s*\(\s*1\s*\)
            |
            \s*=\s*(?P<rhs_add>(?:self\.)?[A-Za-z_][A-Za-z0-9_]*)\s*\+\s*1
            |
            \s*\+=\s*1
        )
        \s*;?\s*$""",
        re.VERBOSE,
    )

    findings: list[dict[str, Any]] = []
    for match in if_re.finditer(clean):
        flag = match.group(1)
        open_brace = match.end() - 1
        # Match balanced brace.
        depth = 0
        close_brace = -1
        for idx in range(open_brace, len(clean)):
            c = clean[idx]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    close_brace = idx
                    break
        if close_brace == -1:
            continue

        body = clean[open_brace + 1 : close_brace].strip()
        if not body:
            continue
        # Only flag if every statement in the block is a counter increment.
        stmt_parts = [part.strip() for part in body.split(";") if part.strip()]
        if not stmt_parts:
            continue
        counters: list[str] = []
        all_counters = True
        for part in stmt_parts:
            stmt_match = counter_stmt_re.match(part)
            if not stmt_match:
                all_counters = False
                break
            lhs = stmt_match.group("lhs")
            rhs_method = stmt_match.group("rhs_method")
            rhs_add = stmt_match.group("rhs_add")
            if rhs_method is not None and rhs_method != lhs:
                all_counters = False
                break
            if rhs_add is not None and rhs_add != lhs:
                all_counters = False
                break
            counters.append(lhs.removeprefix("self."))
        if not all_counters:
            continue

        # Also skip if immediately followed by `else`.
        trailing = clean[close_brace + 1 :].lstrip()
        if re.match(r"^else\b", trailing):
            continue

        line_no = clean.count("\n", 0, match.start()) + 1
        raw_lines = raw.splitlines()
        end_line_no = clean.count("\n", 0, close_brace) + 1
        snippet = " ".join(
            ln.strip() for ln in raw_lines[line_no - 1 : min(end_line_no, line_no + 6)]
        )
        findings.append(
            {
                "file": rel_path,
                "line": line_no,
                "flag": flag,
                "counter": counters[0],
                "counters": counters,
                "statement_count": len(counters),
                "snippet": snippet,
            }
        )

    return findings


def scan_hazards(clean: str) -> dict[str, list[int]]:
    """Scan stripped Rust source for `#[allow(dead_code)]`, `todo!(`,
    `unimplemented!(`, `unsafe `, and discarded `let _ = ...ensure_bind_group(`."""
    patterns = {
        "allow_dead_code": re.compile(r"#\s*\[\s*allow\s*\([^]]*\bdead_code\b[^]]*\)\s*\]"),
        "todo": re.compile(r"\btodo!\s*\("),
        "unimplemented": re.compile(r"\bunimplemented!\s*\("),
        "unsafe": re.compile(r"\bunsafe\b"),
        "discarded_ensure_bind_group": re.compile(
            r"\blet\s+_\s*=[^;]*?\bensure_bind_group\s*\("
        ),
    }

    result: dict[str, list[int]] = {}
    for key, pat in patterns.items():
        lines = [clean.count("\n", 0, m.start()) + 1 for m in pat.finditer(clean)]
        result[key] = lines
    return result


def collect_rs_files(directory: Path, *, exclude_dir: Path | None = None) -> list[Path]:
    if not directory.exists():
        return []
    files: list[Path] = []
    for path in sorted(directory.rglob("*.rs")):
        if exclude_dir is not None:
            try:
                path.relative_to(exclude_dir)
                continue
            except ValueError:
                pass
        files.append(path)
    return files


def _eval_int_expr(expr: str) -> int | None:
    """Safely evaluate a constant integer expression (literals, +, -, *)."""
    try:
        node = ast.parse(expr.strip().replace("_", ""), mode="eval").body
    except SyntaxError:
        return None

    def _walk(n: ast.AST) -> int | None:
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return int(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            val = _walk(n.operand)
            if val is None:
                return None
            return val if isinstance(n.op, ast.UAdd) else -val
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult)):
            left = _walk(n.left)
            right = _walk(n.right)
            if left is None or right is None:
                return None
            if isinstance(n.op, ast.Add):
                return left + right
            if isinstance(n.op, ast.Sub):
                return left - right
            return left * right
        return None

    return _walk(node)


def resolve_size_of_map(render_src_dir: Path, rays_house_dir: Path) -> dict[str, int]:
    """Collect struct byte sizes from `assert!(...size_of::<T>() == <expr>)`
    across `rays_house/**/*.rs` and top-level `crates/foreplay-render/src/*.rs`."""
    size_map: dict[str, int] = {}
    assert_re = re.compile(
        r"size_of\s*::\s*<\s*([A-Za-z_][A-Za-z0-9_]*)\s*>\s*\(\s*\)\s*==\s*([^;)\n]+)"
    )
    candidates = list(collect_rs_files(rays_house_dir))
    if render_src_dir.is_dir():
        candidates.extend(sorted(render_src_dir.glob("*.rs")))

    for path in candidates:
        raw = path.read_text(encoding="utf-8", errors="replace")
        if "size_of" not in raw:
            continue
        clean = strip_rust_comments_and_strings(raw)
        for m in assert_re.finditer(clean):
            type_name = m.group(1)
            val = _eval_int_expr(m.group(2))
            if val is not None and val > 0:
                size_map.setdefault(type_name, val)
    return size_map


def resolve_type_bytes(type_expr: str, size_map: dict[str, int]) -> int | None:
    """Resolve primitive, fixed-size array `[T; N]`, or struct byte size."""
    t = " ".join(type_expr.split())
    if t in _PRIMITIVE_SIZES:
        return _PRIMITIVE_SIZES[t]
    if t in size_map:
        return size_map[t]
    arr_match = re.match(r"^\[\s*([^;]+?)\s*;\s*([0-9_]+)\s*\]$", t)
    if arr_match:
        elem = resolve_type_bytes(arr_match.group(1), size_map)
        count = _eval_int_expr(arr_match.group(2))
        if elem is not None and count is not None:
            return elem * count
    # Fallback: final path segment if qualified (e.g. `super::Foo`).
    if "::" in t:
        tail = t.rsplit("::", 1)[-1].strip()
        if tail in size_map:
            return size_map[tail]
    return None


def _binding_status(byte_count: int) -> str:
    if byte_count > BINDING_LIMIT_BYTES:
        return "OVER"
    if byte_count >= BINDING_LIMIT_BYTES * APPROACH_THRESHOLD_RATIO:
        return "NEAR"
    return "OK"


def audit_toggle_exposure(
    root: Path, pipeline_path: Path, backend_path: Path
) -> dict[str, Any]:
    """Audit whether every `pub fn set_*_enabled` / `pub fn set_bvh_builder`
    defined in `rays_house/{pipeline,backend}.rs` has callers in
    `crates/foreplay-player/` or `crates/foreplay-editor/`."""
    toggle_def_re = re.compile(
        r"\bpub\s+fn\s+(set_[A-Za-z0-9_]*_enabled|set_bvh_builder)\s*\("
    )
    toggles: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for target in (pipeline_path, backend_path):
        if not target.exists():
            continue
        rel = str(target.relative_to(root))
        clean = strip_rust_comments_and_strings(
            target.read_text(encoding="utf-8", errors="replace")
        )
        for m in toggle_def_re.finditer(clean):
            name = m.group(1)
            line_no = clean.count("\n", 0, m.start()) + 1
            key = f"{rel}:{name}"
            if key in seen_names:
                continue
            seen_names.add(key)
            toggles.append(
                {
                    "name": name,
                    "defined_in": rel,
                    "line": line_no,
                    "player_callers": [],
                    "editor_callers": [],
                }
            )

    if toggles:
        caller_patterns = {
            t["name"]: re.compile(rf"(?:\.|::)\s*{re.escape(t['name'])}\s*\(")
            for t in toggles
        }
        toggle_names = list(caller_patterns.keys())
        scan_targets = [
            ("player_callers", root / "crates" / "foreplay-player"),
            ("editor_callers", root / "crates" / "foreplay-editor"),
        ]
        for field, directory in scan_targets:
            for rs_path in collect_rs_files(directory):
                raw = rs_path.read_text(encoding="utf-8", errors="replace")
                if not any(name in raw for name in toggle_names):
                    continue
                clean = strip_rust_comments_and_strings(raw)
                rs_rel = str(rs_path.relative_to(root))
                for t in toggles:
                    pat = caller_patterns[t["name"]]
                    lines = [clean.count("\n", 0, m.start()) + 1 for m in pat.finditer(clean)]
                    if lines:
                        t[field].append({"file": rs_rel, "lines": lines})

    exposed_count = 0
    unexposed_toggles: list[str] = []
    for t in toggles:
        in_player = bool(t["player_callers"])
        in_editor = bool(t["editor_callers"])
        exposed = in_player or in_editor
        t["exposed_in_player"] = in_player
        t["exposed_in_editor"] = in_editor
        t["exposed_in_player_or_editor"] = exposed
        if exposed:
            exposed_count += 1
        else:
            unexposed_toggles.append(t["name"])

    return {
        "total_toggles": len(toggles),
        "exposed_in_player_or_editor": exposed_count,
        "unexposed_count": len(unexposed_toggles),
        "unexposed_toggles": unexposed_toggles,
        "toggles": toggles,
    }


def _extract_fn_body(clean: str, fn_name: str) -> str | None:
    """Extract the balanced-brace body of `fn <fn_name>(...) { ... }` from stripped Rust."""
    fn_re = re.compile(rf"\b(?:pub(?:\([^)]*\))?\s+)?fn\s+{re.escape(fn_name)}\s*\(")
    m = fn_re.search(clean)
    if not m:
        return None
    # Skip parameter list parentheses.
    paren_start = m.end() - 1
    p_depth = 0
    idx = paren_start
    n = len(clean)
    while idx < n:
        c = clean[idx]
        if c == "(":
            p_depth += 1
        elif c == ")":
            p_depth -= 1
            if p_depth == 0:
                idx += 1
                break
        idx += 1
    # Find opening brace of the body (abort on ';' declaration).
    open_brace = -1
    while idx < n:
        c = clean[idx]
        if c == ";":
            return None
        if c == "{":
            open_brace = idx
            break
        idx += 1
    if open_brace == -1:
        return None
    depth = 0
    for j in range(open_brace, n):
        c = clean[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return clean[open_brace + 1 : j]
    return None


def _extract_wgsl_const_body(raw: str, const_name: str) -> str | None:
    """Extract the raw string body of `const <const_name>: &str = r#\"...\"#;`."""
    pat = re.compile(
        rf"\bconst\s+{re.escape(const_name)}\s*:\s*&str\s*=\s*r(#*)\""
    )
    m = pat.search(raw)
    if not m:
        return None
    hashes = m.group(1)
    closing = '"' + hashes
    end = raw.find(closing, m.end())
    if end == -1:
        return None
    return raw[m.end() : end]


def audit_soma_honesty(pipeline_path: Path) -> dict[str, Any]:
    """Verify Soma-Honesty invariants in `pipeline.rs`:
    1. Count `queue.submit(` calls inside `execute_pre_tonemap` (and `execute_turbo_pt_pass`).
    2. Assert `execute_soma_hologram_pass` uploads `self.soma_multi_res_grid.words` and does
       NOT silently revert to uploading `self.soma_lobe.words`.
    3. Verify `wg_has_geo` sky-only workgroup early-out precedes the `4096u` SRAM load in
       `WGSL_SOMA_FUSED_PACK_EVAL_APPLY`.
    """
    if not pipeline_path.exists():
        return {
            "pre_tonemap_queue_submits": 0,
            "turbo_pt_queue_submits": 0,
            "uploads_multi_res_grid": False,
            "uploads_bare_soma_lobe": False,
            "wgsl_sky_early_out_before_sram_load": False,
            "passed": False,
            "failures": ["missing pipeline.rs"],
        }

    raw = pipeline_path.read_text(encoding="utf-8", errors="replace")
    clean = strip_rust_comments_and_strings(raw)

    pre_tonemap_body = _extract_fn_body(clean, "execute_pre_tonemap")
    turbo_pt_body = _extract_fn_body(clean, "execute_turbo_pt_pass")
    soma_body = _extract_fn_body(clean, "execute_soma_hologram_pass")
    wgsl_body = _extract_wgsl_const_body(raw, "WGSL_SOMA_FUSED_PACK_EVAL_APPLY")

    submit_re = re.compile(r"\bqueue\.submit\s*\(")
    pre_tonemap_submits = len(submit_re.findall(pre_tonemap_body)) if pre_tonemap_body else -1
    turbo_pt_submits = len(submit_re.findall(turbo_pt_body)) if turbo_pt_body else -1

    uploads_multi_res = bool(
        soma_body and re.search(r"\bself\.soma_multi_res_grid\.words\b", soma_body)
    )
    uploads_bare_lobe = bool(
        soma_body and re.search(r"\bself\.soma_lobe\.words\b", soma_body)
    )

    sky_early_out_ok = False
    if wgsl_body:
        has_geo_decl = re.search(r"\bvar\s*<\s*workgroup\s*>\s*wg_has_geo\s*:", wgsl_body)
        or_match = re.search(r"\batomicOr\s*\(\s*&\s*wg_has_geo\s*,", wgsl_body)
        load_match = re.search(r"\batomicLoad\s*\(\s*&\s*wg_has_geo\s*\)", wgsl_body)
        sram_load_match = re.search(r"<\s*4096u\b", wgsl_body)
        if has_geo_decl and or_match and load_match and sram_load_match:
            sky_early_out_ok = (
                or_match.start() < load_match.start() < sram_load_match.start()
            )

    failures: list[str] = []
    if pre_tonemap_body is None:
        failures.append("execute_pre_tonemap not found")
    if not uploads_multi_res:
        failures.append(
            "execute_soma_hologram_pass does not upload self.soma_multi_res_grid.words"
        )
    if uploads_bare_lobe:
        failures.append(
            "execute_soma_hologram_pass silently uploads bare self.soma_lobe.words"
        )
    if not sky_early_out_ok:
        failures.append(
            "WGSL_SOMA_FUSED_PACK_EVAL_APPLY missing wg_has_geo sky early-out before 4096u SRAM load"
        )

    return {
        "pre_tonemap_queue_submits": pre_tonemap_submits,
        "turbo_pt_queue_submits": turbo_pt_submits,
        "uploads_multi_res_grid": uploads_multi_res,
        "uploads_bare_soma_lobe": uploads_bare_lobe,
        "wgsl_sky_early_out_before_sram_load": sky_early_out_ok,
        "passed": not failures,
        "failures": failures,
    }


def audit_resolution_binding_wall(
    root: Path, pipeline_path: Path, render_src_dir: Path, rays_house_dir: Path
) -> dict[str, Any]:
    """Scan `pipeline.rs` for `size_of::<...>()` formulas and estimate per-binding
    VRAM at `1920x1080` and `3840x2160` against the `128 MiB` storage binding wall."""
    size_map = resolve_size_of_map(render_src_dir, rays_house_dir)
    if not pipeline_path.exists():
        return {
            "binding_limit_bytes": BINDING_LIMIT_BYTES,
            "binding_limit_mib": round(BINDING_LIMIT_BYTES / (1024 * 1024), 1),
            "approach_threshold_pct": round(APPROACH_THRESHOLD_RATIO * 100.0, 1),
            "pixels_1080p": PIXELS_1080P,
            "pixels_4k": PIXELS_4K,
            "full_res_formula_count": 0,
            "other_formula_count": 0,
            "approaching_or_over_1080p": [],
            "over_128mib_1080p": [],
            "approaching_or_over_4k": [],
            "over_128mib_4k": [],
            "full_res_formulas": [],
            "other_formulas": [],
        }

    raw = pipeline_path.read_text(encoding="utf-8", errors="replace")
    raw_lines = raw.splitlines()
    clean = strip_rust_comments_and_strings(raw)
    clean_lines = clean.splitlines()
    pipeline_rel = str(pipeline_path.relative_to(root))

    size_of_re = re.compile(r"(?:(?:std|core)::mem::)?size_of\s*::\s*<\s*([^>]+?)\s*>\s*\(\s*\)")
    fn_def_re = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")
    full_res_var_re = re.compile(
        r"\b(?:trace_pixels|pixels|w\s*\)\s*\*\s*u64::from\(\s*h|tw\s*\)\s*\*\s*u64::from\(\s*th|"
        r"u64::from\(\s*w\s*\)\s*\*\s*u64::from\(\s*h\s*\)|"
        r"u64::from\(\s*tw\s*\)\s*\*\s*u64::from\(\s*th\s*\)|"
        r"tw\s*(?:as\s+[a-z0-9]+)?\s*\)?\s*\*\s*\(?\s*th|w\s*(?:as\s+[a-z0-9]+)?\s*\)?\s*\*\s*\(?\s*h)\b"
    )
    cap_re = re.compile(r"\.min\s*\(\s*([0-9_]+)\s*\)")
    lhs_re = re.compile(r"\blet\s+(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
    mul_ident_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\*\s*(?:(?:std|core)::mem::)?size_of\b")
    mul_ident_rhs_re = re.compile(r"size_of\s*::\s*<[^>]+>\s*\(\s*\)\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)")

    full_res_formulas: list[dict[str, Any]] = []
    other_formulas: list[dict[str, Any]] = []

    for m in size_of_re.finditer(clean):
        type_expr = " ".join(m.group(1).split())
        line_no = clean.count("\n", 0, m.start()) + 1

        # Gather enclosing function name and local context (~80 lines back).
        fn_name = "<unknown>"
        fn_start = max(0, line_no - 120)
        for idx in range(line_no - 1, -1, -1):
            fn_m = fn_def_re.search(clean_lines[idx])
            if fn_m:
                fn_name = fn_m.group(1)
                fn_start = idx
                break

        # Statement slice (previous line if line starts with `(` or continues assignment, up to current line).
        stmt_start = max(fn_start, line_no - 2)
        stmt = " ".join(clean_lines[stmt_start:line_no]).strip()
        line_clean = clean_lines[line_no - 1].strip()
        line_raw = raw_lines[line_no - 1].strip()
        if "=" in line_clean:
            stmt = line_clean
        else:
            # Find nearest preceding `let ... =` line up to 4 lines back.
            for back in range(line_no - 2, max(fn_start - 1, line_no - 6), -1):
                if "let " in clean_lines[back] or ";" in clean_lines[back]:
                    stmt = " ".join(clean_lines[back:line_no]).strip()
                    break

        lhs_m = lhs_re.search(stmt)
        buffer_var = lhs_m.group(1) if lhs_m else None

        # Determine scaling factor from multiplier identifier or direct `w * h` expression.
        scale = "scalar"
        scale_factor = None
        cap_value: int | None = None
        if full_res_var_re.search(line_clean):
            scale = "full_res"
            scale_factor = "pixel_count"
        else:
            ident_m = mul_ident_re.search(line_clean) or mul_ident_rhs_re.search(line_clean)
            if ident_m:
                ident = ident_m.group(1)
                scale_factor = ident
                if ident in ("trace_pixels", "pixels", "full_pixels"):
                    scale = "full_res"
                else:
                    # Inspect definition of `ident` inside the enclosing function.
                    def_re = re.compile(rf"\blet\s+(?:mut\s+)?{re.escape(ident)}\b[^;]*=([^;]+);")
                    fn_body_prefix = "\n".join(clean_lines[fn_start : line_no - 1])
                    defs = list(def_re.finditer(fn_body_prefix))
                    if defs:
                        rhs = " ".join(defs[-1].group(1).split())
                        cap_m = cap_re.search(rhs)
                        if cap_m:
                            cap_value = _eval_int_expr(cap_m.group(1))
                            scale = "capped"
                        elif full_res_var_re.search(rhs):
                            scale = "full_res"
                        else:
                            scale = "non_pixel"
                    else:
                        scale = "non_pixel"

        elem_bytes = resolve_type_bytes(type_expr, size_map)
        context = "readback" if fn_name.startswith("readback_") else "storage"

        entry: dict[str, Any] = {
            "file": pipeline_rel,
            "line": line_no,
            "function": fn_name,
            "context": context,
            "buffer_var": buffer_var,
            "type": type_expr,
            "elem_bytes": elem_bytes,
            "scale": scale,
            "scale_factor": scale_factor,
            "expression": line_raw,
        }
        if cap_value is not None:
            entry["cap_elements"] = cap_value
            if elem_bytes is not None:
                entry["capped_bytes"] = cap_value * elem_bytes

        if scale == "full_res":
            if elem_bytes is not None:
                b_1080 = PIXELS_1080P * elem_bytes
                b_4k = PIXELS_4K * elem_bytes
                entry.update(
                    {
                        "bytes_1080p": b_1080,
                        "mib_1080p": round(b_1080 / (1024 * 1024), 2),
                        "pct_128mib_1080p": round(b_1080 / BINDING_LIMIT_BYTES * 100.0, 1),
                        "status_1080p": _binding_status(b_1080),
                        "bytes_4k": b_4k,
                        "mib_4k": round(b_4k / (1024 * 1024), 2),
                        "pct_128mib_4k": round(b_4k / BINDING_LIMIT_BYTES * 100.0, 1),
                        "status_4k": _binding_status(b_4k),
                    }
                )
            else:
                entry.update(
                    {
                        "bytes_1080p": None,
                        "mib_1080p": None,
                        "pct_128mib_1080p": None,
                        "status_1080p": "UNKNOWN",
                        "bytes_4k": None,
                        "mib_4k": None,
                        "pct_128mib_4k": None,
                        "status_4k": "UNKNOWN",
                    }
                )
            full_res_formulas.append(entry)
        else:
            other_formulas.append(entry)

    # Sort full-res entries largest-first, then line number.
    full_res_formulas.sort(
        key=lambda e: (-(e["elem_bytes"] if e["elem_bytes"] is not None else -1), e["line"])
    )

    def _unique_types(items: list[dict[str, Any]], status_key: str, statuses: tuple[str, ...]) -> list[str]:
        seen: list[str] = []
        for item in items:
            if item[status_key] in statuses and item["type"] not in seen:
                seen.append(item["type"])
        return seen

    return {
        "binding_limit_bytes": BINDING_LIMIT_BYTES,
        "binding_limit_mib": round(BINDING_LIMIT_BYTES / (1024 * 1024), 1),
        "approach_threshold_pct": round(APPROACH_THRESHOLD_RATIO * 100.0, 1),
        "pixels_1080p": PIXELS_1080P,
        "pixels_4k": PIXELS_4K,
        "full_res_formula_count": len(full_res_formulas),
        "other_formula_count": len(other_formulas),
        "approaching_or_over_1080p": _unique_types(full_res_formulas, "status_1080p", ("NEAR", "OVER")),
        "over_128mib_1080p": _unique_types(full_res_formulas, "status_1080p", ("OVER",)),
        "approaching_or_over_4k": _unique_types(full_res_formulas, "status_4k", ("NEAR", "OVER")),
        "over_128mib_4k": _unique_types(full_res_formulas, "status_4k", ("OVER",)),
        "full_res_formulas": full_res_formulas,
        "other_formulas": other_formulas,
    }


def scan_repo(root: Path) -> dict[str, Any]:
    rays_house_dir = root / "crates" / "foreplay-render" / "src" / "rays_house"
    if not rays_house_dir.is_dir():
        raise FileNotFoundError(f"Missing rays_house directory: {rays_house_dir}")

    pipeline_path = rays_house_dir / "pipeline.rs"
    backend_path = rays_house_dir / "backend.rs"

    pipeline_clean = (
        strip_rust_comments_and_strings(pipeline_path.read_text(encoding="utf-8", errors="replace"))
        if pipeline_path.exists()
        else ""
    )
    backend_clean = (
        strip_rust_comments_and_strings(backend_path.read_text(encoding="utf-8", errors="replace"))
        if backend_path.exists()
        else ""
    )

    external_roots = [
        ("foreplay-render", root / "crates" / "foreplay-render" / "src", rays_house_dir),
        ("foreplay-player", root / "crates" / "foreplay-player", None),
        ("foreplay-editor", root / "crates" / "foreplay-editor", None),
    ]
    external_texts: dict[str, str] = {}
    for label, ext_dir, excl in external_roots:
        chunks = []
        for p in collect_rs_files(ext_dir, exclude_dir=excl):
            raw = p.read_text(encoding="utf-8", errors="replace")
            if "rays_house" not in raw:
                continue
            chunks.append(strip_rust_comments_and_strings(raw))
        external_texts[label] = "\n".join(chunks)

    modules: list[dict[str, Any]] = []
    hazards_by_file: dict[str, dict[str, list[int]]] = {}
    hazard_totals = {
        "allow_dead_code": 0,
        "todo": 0,
        "unimplemented": 0,
        "unsafe": 0,
        "discarded_ensure_bind_group": 0,
    }
    create_bind_group_re = re.compile(r"\bcreate_bind_group\s*\(")
    create_bind_group_counts_by_file: dict[str, int] = {}

    rs_files = sorted(p for p in rays_house_dir.glob("*.rs") if p.name != "mod.rs")
    for mod_path in rs_files:
        mod_name = mod_path.stem
        rel = str(mod_path.relative_to(root))
        raw = mod_path.read_text(encoding="utf-8", errors="replace")
        loc = len(raw.splitlines())

        in_pipeline = mod_name != "pipeline" and find_module_references(
            pipeline_clean, mod_name, same_parent=True
        )
        in_backend = mod_name != "backend" and find_module_references(
            backend_clean, mod_name, same_parent=True
        )
        ext_refs = [
            label
            for label, text in external_texts.items()
            if find_module_references(text, mod_name, same_parent=False)
        ]

        is_referenced = in_pipeline or in_backend or bool(ext_refs)
        modules.append(
            {
                "module": mod_name,
                "path": rel,
                "loc": loc,
                "referenced_by_pipeline": in_pipeline,
                "referenced_by_backend": in_backend,
                "referenced_by_external": ext_refs,
                "is_referenced": is_referenced,
            }
        )

    # Scan all rays_house/**/*.rs (including mod.rs and subdirectories) for
    # hazards and create_bind_group( call-site counts.
    for rs_path in collect_rs_files(rays_house_dir):
        rs_rel = str(rs_path.relative_to(root))
        rs_raw = rs_path.read_text(encoding="utf-8", errors="replace")
        rs_clean = strip_rust_comments_and_strings(rs_raw)

        file_hazards = scan_hazards(rs_clean)
        hazards_by_file[rs_rel] = file_hazards
        for key, lines in file_hazards.items():
            hazard_totals[key] += len(lines)

        cbg_count = len(create_bind_group_re.findall(rs_clean))
        if cbg_count:
            create_bind_group_counts_by_file[rs_rel] = cbg_count

    counter_toggles: list[dict[str, Any]] = []
    for target in (pipeline_path, backend_path):
        if target.exists():
            counter_toggles.extend(
                find_counter_only_toggles(target, str(target.relative_to(root)))
            )

    pipeline_rel = str(pipeline_path.relative_to(root))
    create_bind_group_count = create_bind_group_counts_by_file.get(pipeline_rel, 0)
    create_bind_group_total = sum(create_bind_group_counts_by_file.values())

    unreferenced_modules = [m for m in modules if not m["is_referenced"]]
    unreferenced_loc = sum(m["loc"] for m in unreferenced_modules)
    total_loc = sum(m["loc"] for m in modules)

    toggle_exposure = audit_toggle_exposure(root, pipeline_path, backend_path)
    soma_honesty = audit_soma_honesty(pipeline_path)
    binding_wall = audit_resolution_binding_wall(
        root, pipeline_path, root / "crates" / "foreplay-render" / "src", rays_house_dir
    )

    return {
        "rays_house_dir": str(rays_house_dir.relative_to(root)),
        "module_count": len(modules),
        "total_loc": total_loc,
        "unreferenced_count": len(unreferenced_modules),
        "unreferenced_loc": unreferenced_loc,
        "modules": modules,
        "counter_only_toggles": counter_toggles,
        "pipeline_create_bind_group_count": create_bind_group_count,
        "create_bind_group_total": create_bind_group_total,
        "create_bind_group_counts_by_file": create_bind_group_counts_by_file,
        "hazard_totals": hazard_totals,
        "hazards_by_file": {
            path: counts
            for path, counts in hazards_by_file.items()
            if any(counts.values())
        },
        "toggle_exposure": toggle_exposure,
        "soma_honesty": soma_honesty,
        "binding_wall_audit": binding_wall,
        "strict_failed": bool(
            unreferenced_modules
            or counter_toggles
            or hazard_totals["discarded_ensure_bind_group"]
            or not soma_honesty["passed"]
        ),
    }


def print_human_report(report: dict[str, Any]) -> None:
    print(f"=== rays_house Honesty Gate ({report['rays_house_dir']}) ===")
    print(
        f"Modules: {report['module_count']} ({report['total_loc']} LOC) | "
        f"Unreferenced islands: {report['unreferenced_count']} ({report['unreferenced_loc']} LOC)"
    )
    print(
        f"create_bind_group( call sites (rays_house/**/*.rs): "
        f"{report['create_bind_group_total']} total "
        f"(pipeline.rs={report['pipeline_create_bind_group_count']})"
    )
    for path, count in report["create_bind_group_counts_by_file"].items():
        print(f"  - {path}: {count}")
    print("")
    print(f"{'Module':<22} {'LOC':>6}  {'pipe':<4} {'back':<4} {'external':<28} {'status'}")
    print("-" * 80)
    for m in report["modules"]:
        ext = ",".join(m["referenced_by_external"]) if m["referenced_by_external"] else "-"
        status = "WIRED" if m["is_referenced"] else "ISLAND"
        print(
            f"{m['module']:<22} {m['loc']:>6}  "
            f"{'yes' if m['referenced_by_pipeline'] else '-':<4} "
            f"{'yes' if m['referenced_by_backend'] else '-':<4} "
            f"{ext:<28} {status}"
        )

    print("")
    toggles = report["counter_only_toggles"]
    print(f"Suspicious counter-only toggles: {len(toggles)}")
    for t in toggles:
        counters = ",".join(t.get("counters", [t["counter"]]))
        print(f"  - {t['file']}:{t['line']} flag={t['flag']} counters=[{counters}]")
        print(f"      {t['snippet']}")

    print("")
    ht = report["hazard_totals"]
    print(
        "Hazards (rays_house/**/*.rs): "
        f"allow(dead_code)={ht['allow_dead_code']} "
        f"todo!={ht['todo']} "
        f"unimplemented!={ht['unimplemented']} "
        f"unsafe={ht['unsafe']} "
        f"discarded_ensure_bind_group={ht['discarded_ensure_bind_group']}"
    )
    for path, counts in report["hazards_by_file"].items():
        parts = [f"{k}={v}" for k, v in counts.items() if v]
        print(f"  - {path}: {', '.join(parts)}")

    print("")
    te = report["toggle_exposure"]
    print(
        f"Player/Editor toggle exposure (informational): "
        f"exposed_in_player_or_editor={te['exposed_in_player_or_editor']}/{te['total_toggles']} "
        f"(unexposed={te['unexposed_count']})"
    )
    for t in te["toggles"]:
        p_cnt = sum(len(c["lines"]) for c in t["player_callers"])
        e_cnt = sum(len(c["lines"]) for c in t["editor_callers"])
        state = "EXPOSED" if t["exposed_in_player_or_editor"] else "UNEXPOSED"
        print(
            f"  - {t['name']} ({t['defined_in']}:{t['line']}): "
            f"{state} [player={p_cnt}, editor={e_cnt}]"
        )
    if te["unexposed_toggles"]:
        print(f"  Unexposed toggles: {', '.join(te['unexposed_toggles'])}")

    print("")
    sh = report["soma_honesty"]
    print(
        f"Soma-Honesty check: {'PASS' if sh['passed'] else 'FAIL'} | "
        f"execute_pre_tonemap queue.submit()={sh['pre_tonemap_queue_submits']} "
        f"(execute_turbo_pt_pass={sh['turbo_pt_queue_submits']}) | "
        f"multi_res_grid_upload={sh['uploads_multi_res_grid']} "
        f"bare_soma_lobe_upload={sh['uploads_bare_soma_lobe']} | "
        f"sky_early_out_before_4096u={sh['wgsl_sky_early_out_before_sram_load']}"
    )
    for reason in sh["failures"]:
        print(f"  - FAIL: {reason}")

    print("")
    bw = report["binding_wall_audit"]
    print(
        f"1080p/4K per-binding wall audit (informational, limit={bw['binding_limit_mib']:.0f} MiB, "
        f"near>={bw['approach_threshold_pct']:.0f}%):"
    )
    print(
        f"  Full-res size_of::<...>() formulas: {bw['full_res_formula_count']} "
        f"(other/capped/scalar: {bw['other_formula_count']})"
    )
    print(
        f"  {'Type':<28} {'B/px':>5} {'1080p':>10} {'%':>6} {'st':<5} "
        f"{'4K':>10} {'%':>6} {'st':<7} {'ctx@line'}"
    )
    print("  " + "-" * 96)
    for f in bw["full_res_formulas"]:
        bpx = f"{f['elem_bytes']}" if f["elem_bytes"] is not None else "?"
        m1080 = f"{f['mib_1080p']:.1f} MiB" if f["mib_1080p"] is not None else "?"
        p1080 = f"{f['pct_128mib_1080p']:.1f}%" if f["pct_128mib_1080p"] is not None else "?"
        m4k = f"{f['mib_4k']:.1f} MiB" if f["mib_4k"] is not None else "?"
        p4k = f"{f['pct_128mib_4k']:.1f}%" if f["pct_128mib_4k"] is not None else "?"
        print(
            f"  {f['type']:<28} {bpx:>5} {m1080:>10} {p1080:>6} {f['status_1080p']:<5} "
            f"{m4k:>10} {p4k:>6} {f['status_4k']:<7} {f['context']}@L{f['line']}"
        )
    print(
        f"  1080p NEAR/OVER: {', '.join(bw['approaching_or_over_1080p']) or '-'} | "
        f"1080p OVER: {', '.join(bw['over_128mib_1080p']) or '-'}"
    )
    print(
        f"  4K NEAR/OVER: {', '.join(bw['approaching_or_over_4k']) or '-'} | "
        f"4K OVER: {', '.join(bw['over_128mib_4k']) or '-'}"
    )

    print("")
    verdict = "FAIL (--strict)" if report["strict_failed"] else "PASS"
    print(f"Gate verdict: {verdict}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Flywheel honesty gate for foreplay-render::rays_house."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=repo_root_from_script(),
        help="Path to fp-engine repository root.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON receipt.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any unreferenced island, counter-only toggle, or discarded ensure_bind_group exists.",
    )
    args = parser.parse_args(argv)

    report = scan_repo(args.root.resolve())
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_human_report(report)

    if args.strict and report["strict_failed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
