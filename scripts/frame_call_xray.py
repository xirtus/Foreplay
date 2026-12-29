#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Whole-workspace Frame-Call X-Ray CLI for Foreplay (`fp-engine`).

Pure Python 3 stdlib scanner (zero external dependencies) across all crates
under `crates/` plus `Cargo.toml`, skipping `#[cfg(test)]` items, `tests/`
directories, `tests.rs`, and files declared via `#[cfg(test)] mod ...;`
unless `--include-tests` is passed.

Detects:
  1. `queue_submit` — `queue.submit(` / `q.submit(` across the entire repo
  2. `begin_compute_pass` / `begin_render_pass` — annotated with
     `wgpu-core 30.0.2` Metal `2x` `MTLCommandBuffer` split estimate
  3. `queue_write_buffer` / `queue_write_texture` / `pool_write` — annotated
     with `StagingBuffer::new` per-call allocation warning
  4. `create_bind_group` / `create_buffer_init` / `create_buffer` /
     `create_texture` — highlighting sites in hot render/update/execute/step fns
  5. `device_poll` / `pollster_block_on` / `push_error_scope`
  6. `bevy_ecs`: `ecs_remove_insert_resource`, `ecs_world_query`,
     `cargo_bevy_reflect_global`
  7. `rapier`: `cargo_rapier_enhanced_determinism`,
     `rapier_swap_to_port_faithful_in_step`, `rapier_mass_properties_in_step`
  8. `egui` / editor: `egui_input_clone`, `egui_nodes_clone`,
     `egui_apply_theme`, `egui_image_delta_full`, `egui_set_color_img`
  9. `rays_house` honesty (read-only): `rayshouse_soma_lobe_dead_bake`,
     `rayshouse_ht_cached_bg_usage`, `rayshouse_dispatch_1x1x1`
"""

from __future__ import annotations

import argparse
import bisect
import html
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"

HOT_FN_RE = re.compile(
    r"(?:render|update|execute|step|tick|draw|frame|encode|present|dispatch|submit|flush|prepare|bake|rebuild|sync|paint|layout|ui\b|show\b|panels\b|view\b|pass\b)",
    re.IGNORECASE,
)

STEP_FN_RE = re.compile(r"(?:^|_)step(?:_|$)", re.IGNORECASE)

_IDENT_CHAR_RE = re.compile(r"[A-Za-z0-9_]")
_NL_RE = re.compile(r"\n")
_BRACE_RE = re.compile(r"[{}]")
_SIMPLE_LEX_RE = re.compile(r"//|/\*|\"|'")
_BLOCK_COMMENT_TOKEN_RE = re.compile(r"/\*|\*/")
_STR_ESCAPE_OR_END_RE = re.compile(r'\\.|"', re.DOTALL)
_CFG_TEST_MOD_FAST_RE = re.compile(r"#\s*\[\s*cfg\s*\([^]]*\btest\b[^]]*\]\s*(?:#\s*\[[^]]*\]\s*)*mod\s+[A-Za-z_][A-Za-z0-9_]*\s*;")
_NON_NL_RE = re.compile(r"[^\n]")
# Fast raw-source prefilter (superset of every detector's literal anchor; zero false negatives).
_RAW_PREFILTER_RE = re.compile(
    r"submit\s*\("
    r"|begin_compute_pass|begin_render_pass"
    r"|write_buffer|write_texture|pool\.write_"
    r"|create_bind_group|create_buffer|create_texture"
    r"|\.poll\s*\(|pollster::block_on|push_error_scope"
    r"|world\.query::<|remove_resource"
    r"|swap_to_port_faithful|mass_properties"
    r"|(?:ui|ctx)\.input\s*\(|ctx\s*\(\s*\)\.input\s*\(|\.nodes\.clone\s*\(|apply_theme|ImageDelta::full|color_img"
    r"|dispatch_workgroups|soma_lobe|pack_from_samples|ht_cached_bg"
)

# Matches regex-based code detectors. Tuple layout:
# (key, group, severity, annotation, regex, mode)
# mode: "all" | "hot_tracked" | "step_only" | "non_fn_def" | "rays_house_only"
_CODE_DETECTORS: list[tuple[str, str, str, str, re.Pattern[str], str]] = [
    (
        "queue_submit",
        "gpu_submission",
        "high",
        "Whole-workspace wgpu queue.submit() (includes *queue.submit and q.submit aliases; each call flushes a Metal submission batch).",
        re.compile(r"\b(?:[A-Za-z0-9_]*queue|q)\.submit\s*\("),
        "hot_tracked",
    ),
    (
        "begin_compute_pass",
        "gpu_pass_splits",
        "high",
        "wgpu-core 30.0.2 Metal 2x MTLCommandBuffer split estimate: each compute pass emits an extra '(wgpu internal) Pre Pass' MTLCommandBuffer even when Metal barriers are empty.",
        re.compile(r"\.begin_compute_pass\s*\("),
        "hot_tracked",
    ),
    (
        "begin_render_pass",
        "gpu_pass_splits",
        "high",
        "wgpu-core 30.0.2 Metal 2x MTLCommandBuffer split estimate: each render pass emits an extra '(wgpu internal) Pre Pass' MTLCommandBuffer.",
        re.compile(r"\.begin_render_pass\s*\("),
        "hot_tracked",
    ),
    (
        "queue_write_buffer",
        "gpu_staging_writes",
        "high",
        "StagingBuffer::new per-call alloc warning: wgpu-core 30.0.2 allocates a fresh staging buffer (newBufferWithLength_options) + takes device locks on every queue.write_buffer call.",
        re.compile(r"\b(?:[A-Za-z0-9_]*queue|q)\.write_buffer\s*\("),
        "hot_tracked",
    ),
    (
        "queue_write_texture",
        "gpu_staging_writes",
        "high",
        "StagingBuffer::new per-call alloc warning: wgpu-core 30.0.2 allocates a fresh staging buffer on every queue.write_texture call.",
        re.compile(r"\b(?:[A-Za-z0-9_]*queue|q)\.write_texture\s*\("),
        "hot_tracked",
    ),
    (
        "pool_write",
        "gpu_staging_writes",
        "medium",
        "StagingBuffer::new per-call alloc warning: pool.write_* helpers typically delegate to queue.write_buffer unless coalesced into a ring/slab upload.",
        re.compile(r"\b[A-Za-z0-9_]*pool\.write_[A-Za-z0-9_]*\s*\("),
        "hot_tracked",
    ),
    (
        "create_bind_group",
        "gpu_resource_create",
        "high",
        "GPU BindGroup creation; highlight sites inside render/update/execute/step functions (should be cached/persistent).",
        re.compile(r"\.create_bind_group\s*\("),
        "hot_tracked",
    ),
    (
        "create_buffer_init",
        "gpu_resource_create",
        "high",
        "GPU buffer creation + upload; highlight sites inside render/update/execute/step functions (allocates device memory per call).",
        re.compile(r"\.create_buffer_init\s*\("),
        "hot_tracked",
    ),
    (
        "create_buffer",
        "gpu_resource_create",
        "high",
        "GPU buffer creation; highlight sites inside render/update/execute/step functions (use GpuBufferPool / persistent buffers).",
        re.compile(r"\.create_buffer\s*\("),
        "hot_tracked",
    ),
    (
        "create_texture",
        "gpu_resource_create",
        "high",
        "GPU texture creation; highlight sites inside render/update/execute/step functions (use CachedTexture2D / persistent targets).",
        re.compile(r"\.create_texture\s*\("),
        "hot_tracked",
    ),
    (
        "device_poll",
        "gpu_sync_errors",
        "high",
        "Synchronous device.poll() stall risk (includes *device.poll and d.poll aliases).",
        re.compile(r"\b(?:[A-Za-z0-9_]*device|d)\.poll\s*\("),
        "hot_tracked",
    ),
    (
        "pollster_block_on",
        "gpu_sync_errors",
        "high",
        "Blocking pollster::block_on() on caller thread (risk of stalls on render/frame paths).",
        re.compile(r"\bpollster::block_on\s*\("),
        "hot_tracked",
    ),
    (
        "push_error_scope",
        "gpu_sync_errors",
        "medium",
        "GPU push_error_scope() adds validation/lock overhead if active outside debug/test paths.",
        re.compile(r"\.push_error_scope\s*\("),
        "hot_tracked",
    ),
    (
        "ecs_world_query",
        "bevy_ecs",
        "high",
        "Uncached world.query::<...>() creates/validates query state; flag sites inside loops or hot/system functions (cache QueryState instead).",
        re.compile(r"\b[A-Za-z0-9_]*world\.query::<"),
        "hot_tracked",
    ),
    (
        "rapier_swap_to_port_faithful_in_step",
        "rapier",
        "high",
        "Full Rapier->PortFaithful state mirror executed inside a step() function (prefer lazy/dirty sync).",
        re.compile(r"\bswap_to_port_faithful\s*\("),
        "step_only",
    ),
    (
        "rapier_mass_properties_in_step",
        "rapier",
        "medium",
        "Collider shape.mass_properties() recomputed inside a step() function (cache per collider mutation).",
        re.compile(r"\.mass_properties\s*\("),
        "step_only",
    ),
    (
        "egui_input_clone",
        "egui_editor",
        "high",
        "Full egui InputState clone via ui.input(|i| i.clone()) or ctx.input(|i| i.clone()) copies events/keys every frame (extract only needed fields).",
        re.compile(
            r"(?:\b(?:ui|ctx)|\.ctx\s*\(\s*\))\.input\s*\(\s*\|\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*\1\.clone\s*\(\s*\)\s*\)"
        ),
        "all",
    ),
    (
        "egui_nodes_clone",
        "egui_editor",
        "high",
        "Deep scene/asset .nodes.clone() allocation (excludes Range<usize> slice indexing such as [l.nodes.clone()]).",
        re.compile(r"(?<!\[)\b[A-Za-z_][A-Za-z0-9_]*\.nodes\.clone\s*\("),
        "hot_tracked",
    ),
    (
        "egui_apply_theme",
        "egui_editor",
        "medium",
        "apply_theme() call site (should run only on theme change, not unconditionally every frame).",
        re.compile(r"\bapply_theme\s*\("),
        "non_fn_def",
    ),
    (
        "egui_image_delta_full",
        "egui_editor",
        "high",
        "Full texture upload via ImageDelta::full (prefer partial dirty-rect uploads or persistent GPU textures).",
        re.compile(r"\bImageDelta::full\b"),
        "hot_tracked",
    ),
    (
        "egui_set_color_img",
        "egui_editor",
        "high",
        "Full ColorImage upload via .set(color_img, ...) (prefer zero-copy wgpu texture registration or partial updates).",
        re.compile(r"\.set\s*\(\s*color_img\b"),
        "hot_tracked",
    ),
    (
        "rayshouse_dispatch_1x1x1",
        "rays_house_honesty",
        "medium",
        "Single-workgroup dispatch_workgroups(1, 1, 1) in rays_house/ (GPU serial bottleneck or metadata stub check).",
        re.compile(r"\.dispatch_workgroups\s*\(\s*1\s*,\s*1\s*,\s*1\s*\)"),
        "rays_house_only",
    ),
]

SPECIAL_CATEGORIES: list[tuple[str, str, str, str]] = [
    (
        "ecs_remove_insert_resource",
        "bevy_ecs",
        "high",
        "bevy_ecs remove_resource::<T>() paired near insert_resource() causes Archetype/Resource churn instead of resource_scope() or in-place mutation.",
    ),
    (
        "cargo_bevy_reflect_global",
        "bevy_ecs",
        "medium",
        "Global bevy_reflect feature/dependency enabled in root Cargo.toml (increases compile time & binary/type-registry footprint across crates).",
    ),
    (
        "cargo_rapier_enhanced_determinism",
        "rapier",
        "high",
        "Global Rapier 'enhanced-determinism' feature in root Cargo.toml forces libm/scalar math and hard-blocks simd8 across all builds.",
    ),
    (
        "rayshouse_soma_lobe_dead_bake",
        "rays_house_honesty",
        "high",
        "pack_from_samples() writes self.soma_lobe while soma_lobe.words has zero non-test reads/uploads anywhere in crates/ (dead CPU bake).",
    ),
    (
        "rayshouse_ht_cached_bg_usage",
        "rays_house_honesty",
        "medium",
        "Audit of ht_cached_bg references in rays_house/ separating field decl/init/write/getter from real consumer reads.",
    ),
]

ALL_CATEGORY_KEYS: list[str] = [c[0] for c in _CODE_DETECTORS] + [c[0] for c in SPECIAL_CATEGORIES]
CATEGORY_META: dict[str, tuple[str, str]] = {
    **{k: (grp, sev) for k, grp, sev, _, _, _ in _CODE_DETECTORS},
    **{k: (grp, sev) for k, grp, sev, _ in SPECIAL_CATEGORIES},
}
CATEGORY_ANNOTATIONS: dict[str, str] = {
    **{k: ann for k, _, _, ann, _, _ in _CODE_DETECTORS},
    **{k: ann for k, _, _, ann in SPECIAL_CATEGORIES},
}

_REMOVE_RESOURCE_RE = re.compile(r"\.remove_resource\s*(?:::\s*(<))?")
_INSERT_RESOURCE_RE = re.compile(r"\.insert_resource\s*(?:::\s*(<))?")
_LOCAL_BIND_RE = re.compile(
    r"\blet\s+(?:Some\s*\(\s*)?(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\)\s*)?(?::\s*([^=]{1,80}?))?\s*=\s*[^;=]{0,60}$"
)
_TYPE_IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:<|$)")


def _base_type_ident(type_expr: str | None) -> str | None:
    if not type_expr:
        return None
    s = type_expr.strip()
    if s.startswith("Option<") and s.endswith(">"):
        s = s[7:-1].strip()
    head = s.split("<", 1)[0].strip()
    parts = [p.strip() for p in head.split("::") if p.strip()]
    if not parts:
        return None
    ident = parts[-1]
    return ident if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ident) else None


def _parse_resource_call_arg(clean: str, match: re.Match[str]) -> tuple[str | None, str | None]:
    """Given a match for `.{remove,insert}_resource` with optional `::<`,
    return `(turbofish_type, arg_expr)` or `(None, None)` if not a call."""
    idx = match.end()
    turbo_type: str | None = None
    if match.group(1) == "<":
        angle_open = idx - 1
        angle_close = _match_balanced(clean, angle_open, "<", ">")
        if angle_close == -1:
            return None, None
        turbo_type = clean[angle_open + 1 : angle_close].strip()
        idx = angle_close + 1
    while idx < len(clean) and clean[idx].isspace():
        idx += 1
    if idx >= len(clean) or clean[idx] != "(":
        return None, None
    paren_close = _match_balanced(clean, idx, "(", ")")
    if paren_close == -1:
        return None, None
    arg_expr = clean[idx + 1 : paren_close].strip()
    return turbo_type, arg_expr
_PACK_FROM_SAMPLES_RE = re.compile(r"\bpack_from_samples\s*\(")
_SOMA_LOBE_ASSIGN_RE = re.compile(r"\bself\.soma_lobe\s*=")
_SOMA_LOBE_WORDS_RE = re.compile(r"\bsoma_lobe\.words\b")
_HT_CACHED_BG_RE = re.compile(r"\bht_cached_bg\b")
_FN_DEF_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_CFG_ATTR_RE = re.compile(r"#(!?)\s*\[\s*cfg\s*\(")
_TEST_FN_ATTR_RE = re.compile(r"#\s*\[\s*(?:[A-Za-z_][A-Za-z0-9_]*::)?test\s*\]")
_MOD_DECL_RE = re.compile(r"\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
_PATH_ATTR_RE = re.compile(r'path\s*=\s*"([^"]+)"')
_SWAP_TOTAL_RE = re.compile(r"\bswap_to_port_faithful\s*\(")


def _blank_preserving_newlines(segment: str) -> str:
    return _NON_NL_RE.sub(" ", segment)


def _raw_string_prefix_start(source: str, quote_idx: int) -> tuple[int, str] | None:
    """If `source[quote_idx]` (`"`) opens a Rust raw string (`r"..."`, `r#"..."#`,
    `br#"..."#`, `cr#"..."#`), return `(prefix_start_idx, hashes)`, else None."""
    j = quote_idx
    while j > 0 and source[j - 1] == "#":
        j -= 1
    hashes = "#" * (quote_idx - j)
    if j >= 2 and source[j - 1] == "r" and source[j - 2] in ("b", "c"):
        p_start = j - 2
    elif j >= 1 and source[j - 1] == "r":
        p_start = j - 1
    else:
        return None
    if p_start > 0 and _IDENT_CHAR_RE.match(source[p_start - 1]):
        return None
    return p_start, hashes


def _byte_or_c_prefix_start(source: str, idx: int) -> int:
    """If `source[idx]` (`"` or `'`) is preceded by standalone `b` or `c` (`"` only),
    return the prefix start index, else `idx`."""
    ch = source[idx]
    if idx >= 1 and ((ch == '"' and source[idx - 1] in ("b", "c")) or (ch == "'" and source[idx - 1] == "b")):
        p_start = idx - 1
        if p_start == 0 or not _IDENT_CHAR_RE.match(source[p_start - 1]):
            return p_start
    return idx


def strip_rust_lexical(source: str) -> str:
    """Strip Rust comments, strings, raw strings, byte strings, C strings, and char
    literals while preserving exact line numbers and character offsets (C-speed regex)."""
    n = len(source)
    parts: list[str] = []
    pos = 0

    while pos < n:
        m = _SIMPLE_LEX_RE.search(source, pos)
        if not m:
            parts.append(source[pos:])
            break

        tok = m.group(0)
        start = m.start()

        if tok == "//":
            if start > pos:
                parts.append(source[pos:start])
            end = source.find("\n", m.end())
            if end == -1:
                parts.append(" " * (n - start))
                pos = n
            else:
                parts.append(" " * (end - start))
                parts.append("\n")
                pos = end + 1
            continue

        if tok == "/*":
            if start > pos:
                parts.append(source[pos:start])
            depth = 1
            scan = m.end()
            while depth > 0:
                bm = _BLOCK_COMMENT_TOKEN_RE.search(source, scan)
                if not bm:
                    parts.append(_blank_preserving_newlines(source[start:]))
                    return "".join(parts)
                if bm.group(0) == "/*":
                    depth += 1
                else:
                    depth -= 1
                scan = bm.end()
            parts.append(_blank_preserving_newlines(source[start:scan]))
            pos = scan
            continue

        if tok == '"':
            raw_info = _raw_string_prefix_start(source, start)
            if raw_info is not None:
                p_start, hashes = raw_info
                p_start = max(p_start, pos)
                if p_start > pos:
                    parts.append(source[pos:p_start])
                closing = '"' + hashes
                end_idx = source.find(closing, m.end())
                end = n if end_idx == -1 else end_idx + len(closing)
                parts.append(_blank_preserving_newlines(source[p_start:end]))
                pos = end
                continue
            p_start = max(_byte_or_c_prefix_start(source, start), pos)
            if p_start > pos:
                parts.append(source[pos:p_start])
            scan = m.end()
            while True:
                sm = _STR_ESCAPE_OR_END_RE.search(source, scan)
                if not sm:
                    parts.append(_blank_preserving_newlines(source[p_start:]))
                    return "".join(parts)
                if sm.group(0) == '"':
                    end = sm.end()
                    parts.append(_blank_preserving_newlines(source[p_start:end]))
                    pos = end
                    break
                scan = sm.end()
            continue

        # Char literal (`'...'`) or byte char literal (`b'...'`), preserving lifetimes.
        end = _scan_char_literal_end(source, start)
        if end != -1:
            p_start = max(_byte_or_c_prefix_start(source, start), pos)
            if p_start > pos:
                parts.append(source[pos:p_start])
            parts.append(" " * (end - p_start))
            pos = end
        else:
            if start > pos:
                parts.append(source[pos:start])
            parts.append(tok)
            pos = m.end()

    return "".join(parts)


def _scan_char_literal_end(source: str, quote_idx: int) -> int:
    """Return index immediately after closing `'` if `source[quote_idx]` starts
    a Rust char literal, else -1 (preserving lifetimes)."""
    n = len(source)
    if quote_idx + 2 >= n:
        return -1
    first = source[quote_idx + 1]
    if first == "\\":
        j = quote_idx + 2
        while j < n and j - quote_idx <= 12:
            if source[j] == "\n":
                return -1
            if source[j] == "'":
                return j + 1
            j += 1
        return -1
    if first != "'" and first != "\n" and source[quote_idx + 2] == "'":
        return quote_idx + 3
    return -1


def _match_balanced(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        c = text[idx]
        if c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _split_top_level_args(expr: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, c in enumerate(expr):
        if c == "(":
            depth += 1
        elif c == ")":
            depth = max(0, depth - 1)
        elif c == "," and depth == 0:
            parts.append(expr[start:idx].strip())
            start = idx + 1
    tail = expr[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def cfg_expr_is_test_only(expr: str) -> bool:
    """Return True if a `#[cfg(...)]` expression unconditionally requires `test`."""
    cleaned = expr.strip()
    if cleaned == "test":
        return True
    if cleaned.startswith("all(") and cleaned.endswith(")"):
        inner = cleaned[4:-1]
        return any(cfg_expr_is_test_only(arg) for arg in _split_top_level_args(inner))
    return False


def _mask_slice(chars: list[str], start: int, end: int) -> None:
    for idx in range(start, min(end, len(chars))):
        if chars[idx] != "\n":
            chars[idx] = " "


def _skip_ws_and_attrs(text: str, idx: int) -> int:
    n = len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx < n and text[idx] == "#":
            bracket = text.find("[", idx + 1)
            if bracket != -1 and text[idx + 1 : bracket].strip() in ("", "!"):
                close = _match_balanced(text, bracket, "[", "]")
                if close != -1:
                    idx = close + 1
                    continue
        break
    return idx


def _find_enclosing_block_end(text: str, pos: int) -> int:
    depth = 0
    for idx in range(pos, len(text)):
        c = text[idx]
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return idx
            depth -= 1
    return len(text)


def _find_item_end(text: str, start: int) -> int:
    """Find the exclusive end index of a Rust item starting at `start`."""
    n = len(text)
    paren_depth = 0
    bracket_depth = 0
    angle_depth = 0
    idx = start
    while idx < n:
        c = text[idx]
        if c == "(":
            paren_depth += 1
        elif c == ")":
            paren_depth = max(0, paren_depth - 1)
        elif c == "[":
            bracket_depth += 1
        elif c == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif c == "<" and paren_depth == 0 and bracket_depth == 0:
            angle_depth += 1
        elif c == ">" and paren_depth == 0 and bracket_depth == 0 and angle_depth > 0:
            # Avoid matching `->` return type arrow as closing angle bracket.
            if idx == 0 or text[idx - 1] != "-":
                angle_depth -= 1
        elif c == "{" and paren_depth == 0 and bracket_depth == 0 and angle_depth == 0:
            close = _match_balanced(text, idx, "{", "}")
            return (close + 1) if close != -1 else n
        elif c == ";" and paren_depth == 0 and bracket_depth == 0 and angle_depth == 0:
            return idx + 1
        idx += 1
    return n


def mask_cfg_test_items(clean: str) -> tuple[str, int]:
    """Mask out `#[cfg(test)]` items, `#![cfg(test)]` blocks, and bare `#[test]`
    functions while keeping exact offsets and line numbers."""
    has_cfg = "cfg(" in clean and "test" in clean
    has_test_attr = "test" in clean and "[" in clean
    if not has_cfg and not has_test_attr:
        return clean, 0
    chars: list[str] | None = None
    masked_count = 0
    n = len(clean)

    if has_cfg:
        idx = 0
        while idx < n:
            m = _CFG_ATTR_RE.search(clean, idx)
            if not m:
                break
            if chars is not None and chars[m.start()] == " " and clean[m.start()] == "#":
                idx = m.end()
                continue

            is_inner = m.group(1) == "!"
            open_paren = m.end() - 1
            close_paren = _match_balanced(clean, open_paren, "(", ")")
            if close_paren == -1:
                idx = m.end()
                continue
            expr = clean[open_paren + 1 : close_paren]
            bracket_close = clean.find("]", close_paren + 1)
            if bracket_close == -1:
                idx = close_paren + 1
                continue

            if not cfg_expr_is_test_only(expr):
                idx = bracket_close + 1
                continue

            if chars is None:
                chars = list(clean)

            if is_inner:
                end = _find_enclosing_block_end(clean, bracket_close + 1)
                _mask_slice(chars, m.start(), end)
                masked_count += 1
                idx = end
            else:
                item_start = _skip_ws_and_attrs(clean, bracket_close + 1)
                item_end = _find_item_end(clean, item_start)
                _mask_slice(chars, m.start(), item_end)
                masked_count += 1
                idx = item_end

    # Also mask bare `#[test]` / `#[tokio::test]` functions outside `#[cfg(test)]`.
    cur = "".join(chars) if chars is not None else clean
    if has_test_attr:
        idx = 0
        while idx < n:
            m = _TEST_FN_ATTR_RE.search(cur, idx)
            if not m:
                break
            if chars is None:
                chars = list(cur)
            item_start = _skip_ws_and_attrs(cur, m.end())
            item_end = _find_item_end(cur, item_start)
            _mask_slice(chars, m.start(), item_end)
            masked_count += 1
            idx = item_end

    if chars is None:
        return clean, 0
    return "".join(chars), masked_count


@dataclass
class CodeContext:
    line_starts: list[int]
    fn_spans: list[tuple[int, int, str]]
    loop_spans: list[tuple[int, int]]
    _fn_starts: list[int] = field(init=False)
    _loop_starts: list[int] = field(init=False)

    def __post_init__(self) -> None:
        self.fn_spans.sort(key=lambda t: (t[0], -(t[1] - t[0])))
        self.loop_spans.sort(key=lambda t: (t[0], -(t[1] - t[0])))
        self._fn_starts = [t[0] for t in self.fn_spans]
        self._loop_starts = [t[0] for t in self.loop_spans]

    def line_of(self, offset: int) -> int:
        return bisect.bisect_right(self.line_starts, offset)

    def fn_at(self, offset: int) -> str | None:
        hi = bisect.bisect_right(self._fn_starts, offset)
        best: tuple[int, int, str] | None = None
        for idx in range(hi - 1, -1, -1):
            start, end, name = self.fn_spans[idx]
            if start <= offset < end:
                if best is None or (end - start) < (best[1] - best[0]):
                    best = (start, end, name)
            elif best is not None and offset - start > (best[1] - best[0]) + 4096:
                break
        return best[2] if best is not None else None

    def fn_span_at(self, offset: int) -> tuple[int, int, str] | None:
        hi = bisect.bisect_right(self._fn_starts, offset)
        best: tuple[int, int, str] | None = None
        for idx in range(hi - 1, -1, -1):
            start, end, name = self.fn_spans[idx]
            if start <= offset < end:
                if best is None or (end - start) < (best[1] - best[0]):
                    best = (start, end, name)
            elif best is not None and offset - start > (best[1] - best[0]) + 4096:
                break
        return best

    def in_loop_at(self, offset: int) -> bool:
        hi = bisect.bisect_right(self._loop_starts, offset)
        for idx in range(hi - 1, -1, -1):
            start, end = self.loop_spans[idx]
            if start <= offset < end:
                return True
        return False


def build_code_context(clean: str) -> CodeContext:
    """Index line starts, enclosing `fn` brace spans, and loop brace spans."""
    line_starts = [0] + [m.end() for m in _NL_RE.finditer(clean)]

    fn_spans: list[tuple[int, int, str]] = []
    loop_spans: list[tuple[int, int]] = []

    n = len(clean)
    # Build brace matching table via C-speed regex iteration.
    brace_match: dict[int, int] = {}
    brace_stack: list[int] = []
    for bm in _BRACE_RE.finditer(clean):
        idx = bm.start()
        if bm.group(0) == "{":
            brace_stack.append(idx)
        elif brace_stack:
            brace_match[brace_stack.pop()] = idx

    # 1. Function body spans
    for m in _FN_DEF_RE.finditer(clean):
        name = m.group(1)
        idx = m.end()
        while idx < n and clean[idx].isspace():
            idx += 1
        # Optional generics `<...>`
        if idx < n and clean[idx] == "<":
            g_end = _match_balanced(clean, idx, "<", ">")
            if g_end == -1:
                continue
            idx = g_end + 1
            while idx < n and clean[idx].isspace():
                idx += 1
        # Require parameter list `(...)`
        if idx >= n or clean[idx] != "(":
            continue
        p_end = _match_balanced(clean, idx, "(", ")")
        if p_end == -1:
            continue
        idx = p_end + 1
        # Scan return type / where clause until `{` or `;` (tracking `()`, `[]`, `<>`).
        p_d = 0
        b_d = 0
        a_d = 0
        body_open = -1
        while idx < n:
            c = clean[idx]
            if c == "(":
                p_d += 1
            elif c == ")":
                p_d = max(0, p_d - 1)
            elif c == "[":
                b_d += 1
            elif c == "]":
                b_d = max(0, b_d - 1)
            elif c == "<" and p_d == 0 and b_d == 0:
                a_d += 1
            elif c == ">" and p_d == 0 and b_d == 0 and a_d > 0:
                if idx == 0 or clean[idx - 1] != "-":
                    a_d -= 1
            elif c == "{" and p_d == 0 and b_d == 0 and a_d == 0:
                body_open = idx
                break
            elif c in (";", ",") and p_d == 0 and b_d == 0 and a_d == 0:
                break
            idx += 1
        if body_open != -1 and body_open in brace_match:
            fn_spans.append((body_open, brace_match[body_open] + 1, name))

    # 2. Loop body spans (`for`, `while`, `loop`), ignoring `impl ... for ... {`
    kw_re = re.compile(r"\b(impl|for|while|loop)\b")
    in_impl_header = False
    last_check = 0
    for m in kw_re.finditer(clean):
        kw = m.group(1)
        seg = clean[last_check : m.start()]
        if "{" in seg or ";" in seg:
            in_impl_header = False
        last_check = m.end()

        if kw == "impl":
            # Skip `-> impl Trait` / `: impl Trait` type positions
            before = clean[max(0, m.start() - 12) : m.start()].rstrip()
            if not before.endswith(("->", ":", ",", "(", "<")):
                in_impl_header = True
            continue

        if kw == "for" and in_impl_header:
            continue

        # Ignore field/method access like `.loop` or `foo::for`
        if m.start() > 0 and clean[m.start() - 1] in (".", ":"):
            continue

        if kw == "loop":
            j = m.end()
            while j < n and clean[j].isspace():
                j += 1
            if j < n and clean[j] == "{" and j in brace_match:
                loop_spans.append((j, brace_match[j] + 1))
        else:
            j = m.end()
            p_d = 0
            b_d = 0
            while j < n:
                c = clean[j]
                if c == "(":
                    p_d += 1
                elif c == ")":
                    p_d = max(0, p_d - 1)
                elif c == "[":
                    b_d += 1
                elif c == "]":
                    b_d = max(0, b_d - 1)
                elif c == "{" and p_d == 0 and b_d == 0:
                    if j in brace_match:
                        loop_spans.append((j, brace_match[j] + 1))
                    break
                elif c == ";" and p_d == 0 and b_d == 0:
                    break
                j += 1

    return CodeContext(line_starts=line_starts, fn_spans=fn_spans, loop_spans=loop_spans)


def _is_in_tests_dir_or_name(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    if "tests" in parts[:-1]:
        return True
    return parts[-1] == "tests.rs"


def collect_cfg_test_module_paths(root: Path, rs_files: list[Path]) -> set[str]:
    """Identify standalone `.rs` files mounted exclusively via `#[cfg(test)] mod ...;`."""
    test_rel_paths: set[str] = set()
    for path in rs_files:
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not _CFG_TEST_MOD_FAST_RE.search(raw):
            continue
        clean = strip_rust_lexical(raw)
        # Keep raw string contents ONLY for `#[path = "..."]` lookup via raw slice.
        parent = path.parent
        stem_dir = parent / path.stem if path.stem not in ("mod", "lib", "main") else parent

        idx = 0
        while True:
            m = _CFG_ATTR_RE.search(clean, idx)
            if not m:
                break
            is_inner = m.group(1) == "!"
            open_p = m.end() - 1
            close_p = _match_balanced(clean, open_p, "(", ")")
            if close_p == -1:
                idx = m.end()
                continue
            expr = clean[open_p + 1 : close_p]
            b_close = clean.find("]", close_p + 1)
            if b_close == -1:
                idx = close_p + 1
                continue
            if is_inner or not cfg_expr_is_test_only(expr):
                idx = b_close + 1
                continue

            item_start = _skip_ws_and_attrs(clean, b_close + 1)
            attrs_raw = raw[b_close + 1 : item_start]
            mod_m = _MOD_DECL_RE.match(clean, item_start)
            if mod_m:
                mod_name = mod_m.group(1)
                path_m = _PATH_ATTR_RE.search(attrs_raw)
                candidates: list[Path] = []
                if path_m:
                    candidates.append(parent / path_m.group(1))
                    candidates.append(stem_dir / path_m.group(1))
                else:
                    candidates.extend(
                        [
                            stem_dir / f"{mod_name}.rs",
                            stem_dir / mod_name / "mod.rs",
                            parent / f"{mod_name}.rs",
                            parent / mod_name / "mod.rs",
                        ]
                    )
                for cand in candidates:
                    if cand.is_file():
                        try:
                            rel = cand.resolve().relative_to(root.resolve()).as_posix()
                            test_rel_paths.add(rel)
                        except ValueError:
                            pass
            idx = item_start + 1
    return test_rel_paths


def _crate_of(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if len(parts) >= 2 and parts[0] == "crates":
        return parts[1]
    return "<workspace>"


def _snippet_at(raw_lines: list[str], line_no: int) -> str:
    if 1 <= line_no <= len(raw_lines):
        s = raw_lines[line_no - 1].strip()
        return s[:160] + ("..." if len(s) > 160 else "")
    return ""


def _strip_toml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, c in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and c == "\\":
            escaped = True
            continue
        if c == '"' and not in_single:
            in_double = not in_double
        elif c == "'" and not in_double:
            in_single = not in_single
        elif c == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def scan_cargo_toml(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[str]]]:
    """Inspect root Cargo.toml for global `bevy_reflect` and `enhanced-determinism`
    features, plus informational notes from `crates/*/Cargo.toml`."""
    reflect_findings: list[dict[str, Any]] = []
    det_findings: list[dict[str, Any]] = []
    crate_refs: dict[str, list[str]] = {"bevy_reflect": [], "enhanced-determinism": []}

    root_toml = root / "Cargo.toml"
    if root_toml.is_file():
        section = ""
        lines = root_toml.read_text(encoding="utf-8", errors="replace").splitlines()
        for line_no, raw_line in enumerate(lines, start=1):
            code = _strip_toml_comment(raw_line).strip()
            if not code:
                continue
            if code.startswith("[") and code.endswith("]"):
                section = code[1:-1].strip()
                continue
            if section in ("workspace.dependencies", "dependencies"):
                if "bevy_reflect" in code:
                    reflect_findings.append(
                        {
                            "file": "Cargo.toml",
                            "crate": "<workspace>",
                            "line": line_no,
                            "fn": f"[{section}]",
                            "in_hot_fn": False,
                            "in_loop": False,
                            "snippet": raw_line.strip()[:160],
                        }
                    )
                if "enhanced-determinism" in code:
                    det_findings.append(
                        {
                            "file": "Cargo.toml",
                            "crate": "<workspace>",
                            "line": line_no,
                            "fn": f"[{section}]",
                            "in_hot_fn": False,
                            "in_loop": False,
                            "snippet": raw_line.strip()[:160],
                        }
                    )

    crates_dir = root / "crates"
    if crates_dir.is_dir():
        for toml_path in sorted(crates_dir.glob("*/Cargo.toml")):
            rel = toml_path.relative_to(root).as_posix()
            for line_no, raw_line in enumerate(
                toml_path.read_text(encoding="utf-8", errors="replace").splitlines(),
                start=1,
            ):
                code = _strip_toml_comment(raw_line)
                if "bevy_reflect" in code:
                    crate_refs["bevy_reflect"].append(f"{rel}:{line_no}")
                if "enhanced-determinism" in code:
                    crate_refs["enhanced-determinism"].append(f"{rel}:{line_no}")

    return reflect_findings, det_findings, crate_refs


def _is_rays_house(rel_path: str) -> bool:
    return "rays_house/" in rel_path


def _classify_ht_cached_bg(raw_line: str, fn_name: str | None) -> str:
    s = raw_line.strip()
    if re.match(r"^(?:pub(?:\([^)]*\))?\s+)?ht_cached_bg\s*:\s*Option<", s):
        return "decl"
    if re.match(r"^ht_cached_bg\s*:\s*None\b", s):
        return "init"
    if re.search(r"\bself\.ht_cached_bg\s*=", s):
        return "write"
    if re.search(r"\bself\.ht_cached_bg\.is_none\s*\(", s) or re.search(
        r"\bself\.ht_cached_bg\.is_some\s*\(", s
    ):
        return "guard"
    if fn_name and ("bind_group" in fn_name or fn_name.startswith("get_")):
        return "getter"
    return "consumer_read"


def _make_empty_categories() -> dict[str, dict[str, Any]]:
    cats: dict[str, dict[str, Any]] = {}
    for key in ALL_CATEGORY_KEYS:
        grp, sev = CATEGORY_META[key]
        cats[key] = {
            "group": grp,
            "severity": sev,
            "annotation": CATEGORY_ANNOTATIONS[key],
            "count": 0,
            "hot_fn_count": 0,
            "in_loop_count": 0,
            "by_crate": {},
            "meta": {},
            "findings": [],
        }
    return cats


def scan_workspace(root: Path, *, include_tests: bool = False) -> dict[str, Any]:
    root = root.resolve()
    crates_dir = root / "crates"
    all_rs: list[Path] = sorted(crates_dir.rglob("*.rs")) if crates_dir.is_dir() else []

    cfg_test_mod_files: set[str] = set() if include_tests else collect_cfg_test_module_paths(root, all_rs)
    categories = _make_empty_categories()

    files_scanned = 0
    files_skipped_tests = 0
    cfg_test_blocks_masked = 0

    # Cross-file tracking for special checks
    soma_lobe_words_reads: list[str] = []
    pack_from_samples_sites: list[dict[str, Any]] = []
    soma_lobe_bake_candidates: list[dict[str, Any]] = []
    swap_total_non_test = 0
    unpaired_remove_count = 0
    ht_getter_names: set[str] = set()
    ht_kind_counts: Counter[str] = Counter()
    getter_call_candidates: list[tuple[str, str, int, str]] = []  # (rel, crate, line, fn_or_text)
    file_clean_cache_for_getters: list[tuple[str, str, str, list[str], CodeContext]] = []

    scanned_non_test_paths: list[tuple[Path, str]] = []

    for rs_path in all_rs:
        rel = rs_path.relative_to(root).as_posix()
        if not include_tests and (_is_in_tests_dir_or_name(rel) or rel in cfg_test_mod_files):
            files_skipped_tests += 1
            continue

        try:
            raw = rs_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        files_scanned += 1
        scanned_non_test_paths.append((rs_path, rel))

        # Fast C-speed raw prefilter: skip lexical stripping & masking on files
        # that contain zero detector anchors (guaranteed zero false negatives).
        if not _RAW_PREFILTER_RE.search(raw):
            continue

        raw_lines = raw.splitlines()
        clean = strip_rust_lexical(raw)
        if not include_tests:
            clean, masked = mask_cfg_test_items(clean)
            cfg_test_blocks_masked += masked

        ctx: CodeContext | None = None

        def get_ctx() -> CodeContext:
            nonlocal ctx
            if ctx is None:
                ctx = build_code_context(clean)
            return ctx

        crate = _crate_of(rel)
        in_rh = _is_rays_house(rel)

        # Standard regex detectors
        for key, _grp, _sev, _ann, pattern, mode in _CODE_DETECTORS:
            if mode == "rays_house_only" and not in_rh:
                continue
            matches = list(pattern.finditer(clean))
            if not matches:
                continue
            c = get_ctx()
            for m in matches:
                offset = m.start()
                line_no = c.line_of(offset)
                fn_name = c.fn_at(offset)
                in_loop = c.in_loop_at(offset)
                in_hot = bool(fn_name and HOT_FN_RE.search(fn_name))

                if mode == "step_only":
                    if key == "rapier_swap_to_port_faithful_in_step":
                        swap_total_non_test += 1
                    if not (fn_name and STEP_FN_RE.search(fn_name)):
                        continue
                elif mode == "non_fn_def":
                    prefix = clean[max(0, offset - 20) : offset]
                    if re.search(r"\bfn\s+$", prefix):
                        continue

                finding = {
                    "file": rel,
                    "crate": crate,
                    "line": line_no,
                    "fn": fn_name,
                    "in_hot_fn": in_hot,
                    "in_loop": in_loop,
                    "snippet": _snippet_at(raw_lines, line_no),
                }
                categories[key]["findings"].append(finding)
                if in_hot:
                    categories[key]["hot_fn_count"] += 1
                if in_loop:
                    categories[key]["in_loop_count"] += 1

        # Special: remove_resource (optional turbofish/whitespace) paired with matching
        # resource type OR local var binding (including simple `if let Some(alias) = var`)
        # on a subsequent insert_resource(...) in the same fn or within 40 lines.
        rem_matches = list(_REMOVE_RESOURCE_RE.finditer(clean))
        if rem_matches:
            c = get_ctx()
            insert_entries: list[tuple[int, int, str | None, str | None, str]] = []
            for im in _INSERT_RESOURCE_RE.finditer(clean):
                ins_turbo, ins_arg = _parse_resource_call_arg(clean, im)
                if ins_arg is None:
                    continue
                insert_entries.append(
                    (
                        im.start(),
                        c.line_of(im.start()),
                        c.fn_at(im.start()),
                        _base_type_ident(ins_turbo),
                        ins_arg,
                    )
                )
            for m in rem_matches:
                rem_turbo, rem_arg = _parse_resource_call_arg(clean, m)
                if rem_arg is None:
                    continue
                offset = m.start()
                line_no = c.line_of(offset)
                fn_name = c.fn_at(offset)
                fn_span = c.fn_span_at(offset)

                # Extract local variable binding & optional type annotation before `=`.
                prefix = clean[max(0, offset - 180) : offset]
                bind_m = _LOCAL_BIND_RE.search(prefix)
                bound_var = bind_m.group(1) if bind_m else None
                annot_type = bind_m.group(2).strip() if (bind_m and bind_m.group(2)) else None
                res_type = rem_turbo or annot_type or "<inferred>"
                base_type = _base_type_ident(rem_turbo) or _base_type_ident(annot_type)

                paired_line: int | None = None
                match_reason: str | None = None
                for ins_off, ins_line, _ins_fn, ins_base_type, ins_arg in insert_entries:
                    if ins_off <= offset:
                        continue
                    same_fn = fn_span is not None and fn_span[0] <= ins_off < fn_span[1]
                    near_lines = (ins_line - line_no) <= 40
                    if not (same_fn or near_lines):
                        continue

                    if base_type and (
                        ins_base_type == base_type
                        or bool(re.search(rf"\b{re.escape(base_type)}\b", ins_arg))
                    ):
                        paired_line = ins_line
                        match_reason = f"type:{base_type}"
                        break

                    if bound_var:
                        if re.search(rf"\b{re.escape(bound_var)}\b", ins_arg):
                            paired_line = ins_line
                            match_reason = f"var:{bound_var}"
                            break
                        between = clean[offset:ins_off]
                        alias_re = re.compile(
                            rf"\blet\s+(?:Some\s*\(\s*)?(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\)\s*)?=\s*[^;=]{{0,40}}\b{re.escape(bound_var)}\b"
                        )
                        for am in alias_re.finditer(between):
                            alias = am.group(1)
                            if re.search(rf"\b{re.escape(alias)}\b", ins_arg):
                                paired_line = ins_line
                                match_reason = f"alias:{bound_var}->{alias}"
                                break
                        if paired_line is not None:
                            break

                if paired_line is not None:
                    in_hot = bool(fn_name and HOT_FN_RE.search(fn_name))
                    in_loop = c.in_loop_at(offset)
                    categories["ecs_remove_insert_resource"]["findings"].append(
                        {
                            "file": rel,
                            "crate": crate,
                            "line": line_no,
                            "fn": fn_name,
                            "in_hot_fn": in_hot,
                            "in_loop": in_loop,
                            "resource_type": res_type,
                            "paired_insert_line": paired_line,
                            "pair_match": match_reason,
                            "snippet": _snippet_at(raw_lines, line_no),
                        }
                    )
                    if in_hot:
                        categories["ecs_remove_insert_resource"]["hot_fn_count"] += 1
                    if in_loop:
                        categories["ecs_remove_insert_resource"]["in_loop_count"] += 1
                else:
                    unpaired_remove_count += 1

        # Special: rays_house soma_lobe dead bake & words reads across all crates
        soma_word_matches = list(_SOMA_LOBE_WORDS_RE.finditer(clean))
        if soma_word_matches:
            c = get_ctx()
            for m in soma_word_matches:
                soma_lobe_words_reads.append(f"{rel}:{c.line_of(m.start())}")

        if in_rh:
            pack_matches = list(_PACK_FROM_SAMPLES_RE.finditer(clean))
            if pack_matches:
                c = get_ctx()
                soma_assigns = [m.start() for m in _SOMA_LOBE_ASSIGN_RE.finditer(clean)]
                for m in pack_matches:
                    offset = m.start()
                    line_no = c.line_of(offset)
                    fn_name = c.fn_at(offset)
                    fn_span = c.fn_span_at(offset)
                    if re.search(r"\bfn\s+$", clean[max(0, offset - 20) : offset]):
                        continue
                    site = {
                        "file": rel,
                        "crate": crate,
                        "line": line_no,
                        "fn": fn_name,
                        "in_hot_fn": bool(fn_name and HOT_FN_RE.search(fn_name)),
                        "in_loop": c.in_loop_at(offset),
                        "snippet": _snippet_at(raw_lines, line_no),
                    }
                    pack_from_samples_sites.append(site)
                    paired_assign = False
                    for a_off in soma_assigns:
                        if a_off >= offset and (
                            (fn_span is not None and fn_span[0] <= a_off < fn_span[1])
                            or (c.line_of(a_off) - line_no <= 25)
                        ):
                            paired_assign = True
                            break
                    if paired_assign:
                        soma_lobe_bake_candidates.append(site)

            # Special: ht_cached_bg usage audit
            ht_matches = list(_HT_CACHED_BG_RE.finditer(clean))
            if ht_matches:
                c = get_ctx()
                for m in ht_matches:
                    offset = m.start()
                    line_no = c.line_of(offset)
                    fn_name = c.fn_at(offset)
                    raw_line = raw_lines[line_no - 1] if 1 <= line_no <= len(raw_lines) else ""
                    kind = _classify_ht_cached_bg(raw_line, fn_name)
                    ht_kind_counts[kind] += 1
                    if kind == "getter" and fn_name:
                        ht_getter_names.add(fn_name)
                    categories["rayshouse_ht_cached_bg_usage"]["findings"].append(
                        {
                            "file": rel,
                            "crate": crate,
                            "line": line_no,
                            "fn": fn_name,
                            "in_hot_fn": bool(fn_name and HOT_FN_RE.search(fn_name)),
                            "in_loop": c.in_loop_at(offset),
                            "usage_kind": kind,
                            "snippet": _snippet_at(raw_lines, line_no),
                        }
                    )

        # Retain lightweight reference for getter call check (only files mentioning bind_group)
        if "bind_group" in clean:
            file_clean_cache_for_getters.append((rel, crate, clean, raw_lines, get_ctx))

    # Check if any ht_cached_bg getter has external/real callers across workspace
    ht_getter_callers: list[str] = []
    if ht_getter_names:
        getter_re = re.compile(
            r"\b(" + "|".join(re.escape(g) for g in sorted(ht_getter_names)) + r")\s*\("
        )
        seen_getter_files: set[str] = set()
        for rel, _crate, clean, _raw_lines, get_ctx_fn in file_clean_cache_for_getters:
            seen_getter_files.add(rel)
            matches = list(getter_re.finditer(clean))
            if not matches:
                continue
            c = get_ctx_fn()
            for m in matches:
                if re.search(r"\bfn\s+$", clean[max(0, m.start() - 20) : m.start()]):
                    continue
                ht_getter_callers.append(f"{rel}:{c.line_of(m.start())}")
        # Also check non-test files skipped by _RAW_PREFILTER_RE in case they call the getter directly.
        for rs_path, rel in scanned_non_test_paths:
            if rel in seen_getter_files:
                continue
            try:
                raw = rs_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if not any(g in raw for g in ht_getter_names):
                continue
            clean = strip_rust_lexical(raw)
            if not include_tests:
                clean, _ = mask_cfg_test_items(clean)
            matches = list(getter_re.finditer(clean))
            if not matches:
                continue
            c = build_code_context(clean)
            for m in matches:
                if re.search(r"\bfn\s+$", clean[max(0, m.start() - 20) : m.start()]):
                    continue
                ht_getter_callers.append(f"{rel}:{c.line_of(m.start())}")

    # Finalize soma_lobe dead bake: emit findings only if soma_lobe.words has 0 non-test reads
    soma_dead_bake = bool(soma_lobe_bake_candidates) and len(soma_lobe_words_reads) == 0
    if soma_dead_bake:
        categories["rayshouse_soma_lobe_dead_bake"]["findings"].extend(soma_lobe_bake_candidates)
        categories["rayshouse_soma_lobe_dead_bake"]["hot_fn_count"] = sum(
            1 for f in soma_lobe_bake_candidates if f["in_hot_fn"]
        )

    categories["rayshouse_soma_lobe_dead_bake"]["meta"] = {
        "soma_lobe_words_reads": len(soma_lobe_words_reads),
        "soma_lobe_words_sites": soma_lobe_words_reads,
        "pack_from_samples_sites": len(pack_from_samples_sites),
        "bake_candidates_assigning_soma_lobe": len(soma_lobe_bake_candidates),
        "is_dead_bake": soma_dead_bake,
    }

    ht_real_reads = ht_kind_counts["consumer_read"] + len(ht_getter_callers)
    categories["rayshouse_ht_cached_bg_usage"]["meta"] = {
        "usage_breakdown": dict(ht_kind_counts),
        "getter_names": sorted(ht_getter_names),
        "getter_callers": ht_getter_callers,
        "real_consumer_reads": ht_real_reads,
        "is_getter_only_or_unused": ht_real_reads == 0 and sum(ht_kind_counts.values()) > 0,
    }

    categories["ecs_remove_insert_resource"]["meta"] = {
        "unpaired_remove_resource_count": unpaired_remove_count,
    }

    categories["rapier_swap_to_port_faithful_in_step"]["meta"] = {
        "total_non_test_calls": swap_total_non_test,
    }

    # Cargo.toml global features
    reflect_findings, det_findings, crate_cargo_refs = scan_cargo_toml(root)
    categories["cargo_bevy_reflect_global"]["findings"] = reflect_findings
    categories["cargo_bevy_reflect_global"]["meta"] = {
        "crate_cargo_refs": crate_cargo_refs["bevy_reflect"],
    }
    categories["cargo_rapier_enhanced_determinism"]["findings"] = det_findings
    categories["cargo_rapier_enhanced_determinism"]["meta"] = {
        "crate_cargo_refs": crate_cargo_refs["enhanced-determinism"],
    }

    # Finalize counts and per-crate maps
    for key, cat in categories.items():
        findings = cat["findings"]
        findings.sort(key=lambda f: (not f.get("in_hot_fn", False), not f.get("in_loop", False), f["file"], f["line"]))
        cat["count"] = len(findings)
        crate_counter = Counter(f["crate"] for f in findings)
        cat["by_crate"] = dict(sorted(crate_counter.items(), key=lambda kv: (-kv[1], kv[0])))

    compute_passes = categories["begin_compute_pass"]["count"]
    render_passes = categories["begin_render_pass"]["count"]
    total_passes = compute_passes + render_passes
    metal_cb_by_crate: Counter[str] = Counter()
    for key in ("begin_compute_pass", "begin_render_pass"):
        for c, n in categories[key]["by_crate"].items():
            metal_cb_by_crate[c] += 2 * n

    derived_estimates = {
        "metal_mtl_command_buffer_split_estimate": {
            "total_pass_sites": total_passes,
            "begin_compute_pass": compute_passes,
            "begin_render_pass": render_passes,
            "estimated_mtl_command_buffers_2x": 2 * total_passes,
            "by_crate_2x": dict(sorted(metal_cb_by_crate.items(), key=lambda kv: (-kv[1], kv[0]))),
            "note": "wgpu-core 30.0.2 Metal emits 2 MTLCommandBuffers per compute/render pass ('(wgpu internal) Pre Pass').",
        },
        "staging_buffer_alloc_sites": {
            "queue_write_buffer": categories["queue_write_buffer"]["count"],
            "queue_write_texture": categories["queue_write_texture"]["count"],
            "pool_write": categories["pool_write"]["count"],
            "total": (
                categories["queue_write_buffer"]["count"]
                + categories["queue_write_texture"]["count"]
                + categories["pool_write"]["count"]
            ),
            "note": "Each unpooled write triggers StagingBuffer::new (newBufferWithLength_options) in wgpu-core 30.0.2.",
        },
        "gpu_resource_create": {
            "total": sum(
                categories[k]["count"]
                for k in ("create_bind_group", "create_buffer_init", "create_buffer", "create_texture")
            ),
            "hot_fn_total": sum(
                categories[k]["hot_fn_count"]
                for k in ("create_bind_group", "create_buffer_init", "create_buffer", "create_texture")
            ),
        },
        "rayshouse_honesty": {
            "soma_lobe_words_reads": len(soma_lobe_words_reads),
            "pack_from_samples_sites": len(pack_from_samples_sites),
            "soma_lobe_dead_bake": soma_dead_bake,
            "ht_cached_bg_total_refs": categories["rayshouse_ht_cached_bg_usage"]["count"],
            "ht_cached_bg_real_reads": ht_real_reads,
            "ht_cached_bg_getter_only_or_unused": categories["rayshouse_ht_cached_bg_usage"]["meta"][
                "is_getter_only_or_unused"
            ],
            "dispatch_1x1x1_count": categories["rayshouse_dispatch_1x1x1"]["count"],
        },
    }

    summary_counts = {k: categories[k]["count"] for k in ALL_CATEGORY_KEYS}
    return {
        "schema_version": SCHEMA_VERSION,
        "root": str(root),
        "include_tests": include_tests,
        "scan_stats": {
            "files_scanned": files_scanned,
            "files_skipped_tests": files_skipped_tests,
            "cfg_test_blocks_masked": cfg_test_blocks_masked,
            "total_findings": sum(summary_counts.values()),
        },
        "summary_counts": summary_counts,
        "derived_estimates": derived_estimates,
        "categories": categories,
    }


def filter_report_categories(report: dict[str, Any], strict_keys: list[str]) -> dict[str, Any]:
    unknown = [k for k in strict_keys if k not in ALL_CATEGORY_KEYS]
    if unknown:
        raise ValueError(
            f"Unknown category key(s) in --strict-categories: {', '.join(unknown)}. "
            f"Valid keys: {', '.join(ALL_CATEGORY_KEYS)}"
        )
    filtered_cats = {k: report["categories"][k] for k in strict_keys}
    filtered_counts = {k: filtered_cats[k]["count"] for k in strict_keys}
    out = dict(report)
    out["strict_categories"] = strict_keys
    out["categories"] = filtered_cats
    out["summary_counts"] = filtered_counts
    out["scan_stats"] = dict(report["scan_stats"])
    out["scan_stats"]["total_findings"] = sum(filtered_counts.values())
    return out


def compute_baseline_delta(
    report: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, Any]:
    base_cats = baseline.get("categories", {})
    base_summary = baseline.get("summary_counts", {})
    per_category: dict[str, dict[str, Any]] = {}
    regressions: list[str] = []
    improvements: list[str] = []
    unchanged: list[str] = []

    for key, cat in report["categories"].items():
        cur_count = int(cat["count"])
        base_count = int(
            base_summary.get(key, base_cats.get(key, {}).get("count", 0))
        )
        delta = cur_count - base_count
        cur_hot = int(cat.get("hot_fn_count", 0))
        base_hot = int(base_cats.get(key, {}).get("hot_fn_count", 0))
        entry = {
            "baseline": base_count,
            "current": cur_count,
            "delta": delta,
            "baseline_hot_fn": base_hot,
            "current_hot_fn": cur_hot,
            "delta_hot_fn": cur_hot - base_hot,
        }
        per_category[key] = entry
        if delta > 0:
            regressions.append(key)
        elif delta < 0:
            improvements.append(key)
        else:
            unchanged.append(key)

    return {
        "baseline_total": sum(v["baseline"] for v in per_category.values()),
        "current_total": sum(v["current"] for v in per_category.values()),
        "total_delta": sum(v["delta"] for v in per_category.values()),
        "regressions": regressions,
        "improvements": improvements,
        "unchanged": unchanged,
        "per_category": per_category,
    }


def render_markdown(report: dict[str, Any], *, max_samples_per_category: int = 12) -> str:
    stats = report["scan_stats"]
    derived = report["derived_estimates"]
    lines: list[str] = [
        "# Frame-Call X-Ray Report",
        "",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Files scanned:** `{stats['files_scanned']}` (skipped test files: `{stats['files_skipped_tests']}`, masked `#[cfg(test)]` blocks: `{stats['cfg_test_blocks_masked']}`, `include_tests={report['include_tests']}`)",
        f"- **Total findings:** `{stats['total_findings']}`",
        "",
        "## Headline Estimates",
        "",
        f"- **Metal `2x` `MTLCommandBuffer` split estimate (`wgpu-core 30.0.2`):** `{derived['metal_mtl_command_buffer_split_estimate']['total_pass_sites']}` pass sites (`{derived['metal_mtl_command_buffer_split_estimate']['begin_compute_pass']}` compute + `{derived['metal_mtl_command_buffer_split_estimate']['begin_render_pass']}` render) -> **`{derived['metal_mtl_command_buffer_split_estimate']['estimated_mtl_command_buffers_2x']}` est. `MTLCommandBuffer`s**",
        f"- **`StagingBuffer::new` write sites:** `{derived['staging_buffer_alloc_sites']['total']}` (`{derived['staging_buffer_alloc_sites']['queue_write_buffer']}` `write_buffer` + `{derived['staging_buffer_alloc_sites']['queue_write_texture']}` `write_texture` + `{derived['staging_buffer_alloc_sites']['pool_write']}` `pool.write_*`)",
        f"- **GPU resource creation:** `{derived['gpu_resource_create']['total']}` total (`{derived['gpu_resource_create']['hot_fn_total']}` in hot render/update/execute/step functions)",
        f"- **`rays_house` honesty:** `soma_lobe.words` reads=`{derived['rayshouse_honesty']['soma_lobe_words_reads']}`, dead bake=`{derived['rayshouse_honesty']['soma_lobe_dead_bake']}`, `ht_cached_bg` refs=`{derived['rayshouse_honesty']['ht_cached_bg_total_refs']}` (real reads=`{derived['rayshouse_honesty']['ht_cached_bg_real_reads']}`), `dispatch_workgroups(1,1,1)`=`{derived['rayshouse_honesty']['dispatch_1x1x1_count']}`",
        "",
    ]

    delta_info = report.get("baseline_delta")
    if delta_info:
        lines.extend(
            [
                "## Baseline Delta",
                "",
                f"- **Total:** `{delta_info['baseline_total']}` -> `{delta_info['current_total']}` (`{delta_info['total_delta']:+d}`)",
                f"- **Regressions:** `{len(delta_info['regressions'])}` ({', '.join(f'`{k}`' for k in delta_info['regressions']) or 'none'})",
                f"- **Improvements:** `{len(delta_info['improvements'])}` ({', '.join(f'`{k}`' for k in delta_info['improvements']) or 'none'})",
                "",
            ]
        )

    lines.extend(
        [
            "## Category Summary",
            "",
            "| Category | Group | Severity | Count | Hot Fn | Loop |" + (" Delta |" if delta_info else "") + " Top Crates |",
            "|---|---|---|---:|---:|---:|" + ("---:|" if delta_info else "") + "---|",
        ]
    )
    for key, cat in report["categories"].items():
        top_crates = ", ".join(f"`{c}` ({n})" for c, n in list(cat["by_crate"].items())[:3]) or "-"
        delta_col = f" {delta_info['per_category'][key]['delta']:+d} |" if delta_info else ""
        lines.append(
            f"| `{key}` | {cat['group']} | {cat['severity']} | {cat['count']} | {cat['hot_fn_count']} | {cat['in_loop_count']} |{delta_col} {top_crates} |"
        )

    lines.extend(["", "## Sample Sites by Category", ""])
    for key, cat in report["categories"].items():
        if cat["count"] == 0 and not cat.get("meta"):
            continue
        lines.append(f"### `{key}` ({cat['count']})")
        lines.append("")
        lines.append(f"> {cat['annotation']}")
        if cat.get("meta"):
            compact_meta = {k: v for k, v in cat["meta"].items() if not isinstance(v, list) or len(v) <= 10}
            if compact_meta:
                lines.append(f"> Meta: `{json.dumps(compact_meta, sort_keys=True)}`")
        lines.append("")
        if cat["findings"]:
            for f in cat["findings"][:max_samples_per_category]:
                tags: list[str] = []
                if f.get("in_hot_fn"):
                    tags.append("HOT")
                if f.get("in_loop"):
                    tags.append("LOOP")
                if f.get("usage_kind"):
                    tags.append(f["usage_kind"])
                if f.get("paired_insert_line"):
                    tags.append(f"insert@L{f['paired_insert_line']}")
                tag_str = f" [{' '.join(tags)}]" if tags else ""
                fn_str = f" `{f['fn']}`" if f.get("fn") else ""
                lines.append(f"- `{f['file']}:{f['line']}`{fn_str}{tag_str} — `{f['snippet']}`")
            remaining = cat["count"] - min(cat["count"], max_samples_per_category)
            if remaining > 0:
                lines.append(f"- _...and {remaining} more site(s) in JSON output._")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_svg(report: dict[str, Any], *, max_rows: int = 18) -> str:
    """Render a self-contained dark-mode Studio Obsidian SVG chart.

    - With `baseline_delta`: renders grouped Baseline (Cyan `#5ce1e6`) vs Current
      (Kintsugi Gold `#e5b85b` / emerald `#4fd1a5` improved / coral `#ef6b73` regressed)
      horizontal bars with exact delta pills.
    - Without `baseline_delta`: renders top categories as stacked Total (Cyan `#5ce1e6`)
      with Hot-Fn overlay (Kintsugi Gold `#e5b85b`).
    """
    bg = "#0a0b0f"
    panel = "#11141d"
    border = "#1f2536"
    grid = "#191f2e"
    fg = "#e8ecf4"
    muted = "#8d96ab"
    gold = "#e5b85b"
    cyan = "#5ce1e6"
    emerald = "#4fd1a5"
    coral = "#ef6b73"

    delta_info = report.get("baseline_delta")
    cats = report["categories"]
    stats = report["scan_stats"]
    derived = report["derived_estimates"]

    if delta_info:
        per = delta_info["per_category"]
        rows_raw = sorted(
            cats.keys(),
            key=lambda k: (
                abs(per[k]["delta"]) == 0,
                -abs(per[k]["delta"]),
                -per[k]["current"],
                k,
            ),
        )
        rows_raw = [k for k in rows_raw if per[k]["baseline"] > 0 or per[k]["current"] > 0][:max_rows]
        max_val = max(
            [max(per[k]["baseline"], per[k]["current"]) for k in rows_raw] + [1]
        )
        title_text = "Frame-Call X-Ray — Baseline Delta"
        subtitle = (
            f"{stats['files_scanned']} non-test files · "
            f"{delta_info['baseline_total']:,} → {delta_info['current_total']:,} "
            f"({delta_info['total_delta']:+d}) · "
            f"{len(delta_info['improvements'])} improved, {len(delta_info['regressions'])} regressed"
        )
    else:
        rows_raw = sorted(
            cats.keys(),
            key=lambda k: (-cats[k]["count"], -cats[k]["hot_fn_count"], k),
        )
        rows_raw = [k for k in rows_raw if cats[k]["count"] > 0][:max_rows]
        max_val = max([cats[k]["count"] for k in rows_raw] + [1])
        title_text = "Frame-Call X-Ray — Workspace Overview"
        subtitle = (
            f"{stats['files_scanned']} non-test files scanned · "
            f"{stats['files_skipped_tests']} test files skipped · "
            f"{stats['cfg_test_blocks_masked']} #[cfg(test)]/#[test] blocks masked"
        )

    width = 1040
    pad_x = 34
    label_x = pad_x + 12
    bar_x = 345
    bar_w = 525
    row_h = 34 if delta_info else 30
    header_h = 178
    chart_top = header_h + 44
    chart_h = max(len(rows_raw), 1) * row_h
    footer_h = 46
    height = chart_top + chart_h + footer_h

    # Nice ceiling for grid ticks
    tick_count = 5
    nice_max = max(max_val, 1)
    if nice_max <= 10:
        step = max(1, (nice_max + tick_count - 1) // tick_count)
    else:
        mag = 10 ** (len(str(nice_max)) - 2)
        step = max(1, ((nice_max + tick_count - 1) // tick_count + mag - 1) // mag * mag)
    axis_max = step * tick_count

    def sx(val: float) -> float:
        return (val / axis_max) * bar_w

    esc = html.escape
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" '
        f'aria-labelledby="xray-title xray-desc">',
        f"<title id=\"xray-title\">{esc(title_text)}</title>",
        f"<desc id=\"xray-desc\">{esc(subtitle)}</desc>",
        "<defs>",
        f'<linearGradient id="bg-grad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#0d1018"/><stop offset="100%" stop-color="{bg}"/>'
        f"</linearGradient>",
        f'<linearGradient id="gold-grad" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="#c99738"/><stop offset="100%" stop-color="{gold}"/>'
        f"</linearGradient>",
        f'<linearGradient id="cyan-grad" x1="0" y1="0" x2="1" y2="0">'
        f'<stop offset="0%" stop-color="#2ca8b3"/><stop offset="100%" stop-color="{cyan}"/>'
        f"</linearGradient>",
        "<style>",
        ".sans { font-family: -apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', sans-serif; }",
        ".mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }",
        "</style>",
        "</defs>",
        f'<rect width="{width}" height="{height}" rx="12" fill="url(#bg-grad)"/>',
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" fill="none" stroke="{border}"/>',
        # Top accent rule (Kintsugi seam)
        f'<rect x="{pad_x}" y="0" width="168" height="3" rx="1.5" fill="url(#gold-grad)"/>',
        # Title block
        f'<text x="{pad_x}" y="42" class="sans" font-size="22" font-weight="700" fill="{fg}" letter-spacing="-0.3">{esc(title_text)}</text>',
        f'<text x="{pad_x}" y="64" class="mono" font-size="11.5" fill="{muted}">{esc(subtitle)}</text>',
        f'<text x="{width - pad_x}" y="42" text-anchor="end" class="mono" font-size="11" fill="{gold}">SCHEMA v{esc(str(report["schema_version"]))}</text>',
        f'<text x="{width - pad_x}" y="64" text-anchor="end" class="mono" font-size="10.5" fill="{muted}">fp-engine · frame_call_xray.py</text>',
    ]

    # Headline KPI cards (4 cards)
    kpis: list[tuple[str, str, str, str]] = [
        (
            "TOTAL FINDINGS" if not delta_info else "TOTAL DELTA",
            f"{stats['total_findings']:,}" if not delta_info else f"{delta_info['total_delta']:+d}",
            f"{len(rows_raw)} top categories shown" if not delta_info else f"{delta_info['baseline_total']:,} → {delta_info['current_total']:,}",
            cyan if not delta_info else (emerald if delta_info["total_delta"] < 0 else (coral if delta_info["total_delta"] > 0 else gold)),
        ),
        (
            "EST. METAL 2× CBs",
            f"{derived['metal_mtl_command_buffer_split_estimate']['estimated_mtl_command_buffers_2x']:,}",
            f"{derived['metal_mtl_command_buffer_split_estimate']['begin_compute_pass']} compute + {derived['metal_mtl_command_buffer_split_estimate']['begin_render_pass']} render",
            gold,
        ),
        (
            "STAGING WRITE SITES",
            f"{derived['staging_buffer_alloc_sites']['total']:,}",
            f"{derived['staging_buffer_alloc_sites']['queue_write_buffer']} buf · {derived['staging_buffer_alloc_sites']['queue_write_texture']} tex · {derived['staging_buffer_alloc_sites']['pool_write']} pool",
            cyan,
        ),
        (
            "HOT GPU CREATES",
            f"{derived['gpu_resource_create']['hot_fn_total']:,}",
            f"of {derived['gpu_resource_create']['total']:,} create_* calls",
            gold,
        ),
    ]
    gap = 14
    card_w = (width - 2 * pad_x - 3 * gap) / 4
    card_y = 84
    card_h = 74
    for i, (label, value, sub, accent) in enumerate(kpis):
        cx = pad_x + i * (card_w + gap)
        parts.append(
            f'<rect x="{cx:.1f}" y="{card_y}" width="{card_w:.1f}" height="{card_h}" rx="8" fill="{panel}" stroke="{border}"/>'
        )
        parts.append(
            f'<rect x="{cx + 12:.1f}" y="{card_y + 12}" width="22" height="2.5" rx="1.2" fill="{accent}"/>'
        )
        parts.append(
            f'<text x="{cx + 12:.1f}" y="{card_y + 30}" class="mono" font-size="9.5" fill="{muted}" letter-spacing="0.8">{esc(label)}</text>'
        )
        parts.append(
            f'<text x="{cx + 12:.1f}" y="{card_y + 52}" class="sans" font-size="21" font-weight="700" fill="{fg}">{esc(value)}</text>'
        )
        parts.append(
            f'<text x="{cx + 12:.1f}" y="{card_y + 66}" class="mono" font-size="9.5" fill="{muted}">{esc(sub)}</text>'
        )

    # Chart card container & legend
    parts.append(
        f'<rect x="{pad_x}" y="{header_h}" width="{width - 2 * pad_x}" height="{44 + chart_h + 18}" rx="9" fill="{panel}" stroke="{border}"/>'
    )
    legend_y = header_h + 24
    if delta_info:
        parts.extend(
            [
                f'<text x="{label_x}" y="{legend_y}" class="mono" font-size="10.5" font-weight="600" fill="{muted}" letter-spacing="0.7">CATEGORY DELTA (BASELINE → CURRENT)</text>',
                f'<rect x="{bar_x}" y="{legend_y - 9}" width="12" height="8" rx="2" fill="{cyan}" opacity="0.75"/>',
                f'<text x="{bar_x + 17}" y="{legend_y - 1}" class="mono" font-size="10" fill="{muted}">Baseline</text>',
                f'<rect x="{bar_x + 90}" y="{legend_y - 9}" width="12" height="8" rx="2" fill="{gold}"/>',
                f'<text x="{bar_x + 107}" y="{legend_y - 1}" class="mono" font-size="10" fill="{muted}">Unchanged</text>',
                f'<rect x="{bar_x + 188}" y="{legend_y - 9}" width="12" height="8" rx="2" fill="{emerald}"/>',
                f'<text x="{bar_x + 205}" y="{legend_y - 1}" class="mono" font-size="10" fill="{muted}">Improved</text>',
                f'<rect x="{bar_x + 278}" y="{legend_y - 9}" width="12" height="8" rx="2" fill="{coral}"/>',
                f'<text x="{bar_x + 295}" y="{legend_y - 1}" class="mono" font-size="10" fill="{muted}">Regressed</text>',
            ]
        )
    else:
        parts.extend(
            [
                f'<text x="{label_x}" y="{legend_y}" class="mono" font-size="10.5" font-weight="600" fill="{muted}" letter-spacing="0.7">TOP {len(rows_raw)} CATEGORIES (TOTAL &amp; HOT-FN SHARE)</text>',
                f'<rect x="{bar_x}" y="{legend_y - 9}" width="12" height="8" rx="2" fill="url(#cyan-grad)"/>',
                f'<text x="{bar_x + 17}" y="{legend_y - 1}" class="mono" font-size="10" fill="{muted}">Other non-test sites</text>',
                f'<rect x="{bar_x + 165}" y="{legend_y - 9}" width="12" height="8" rx="2" fill="url(#gold-grad)"/>',
                f'<text x="{bar_x + 182}" y="{legend_y - 1}" class="mono" font-size="10" fill="{muted}">Hot render/update/step fn</text>',
            ]
        )

    # Vertical gridlines & axis labels
    for t in range(tick_count + 1):
        val = t * step
        gx = bar_x + sx(val)
        parts.append(
            f'<line x1="{gx:.1f}" y1="{chart_top}" x2="{gx:.1f}" y2="{chart_top + chart_h}" stroke="{grid}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{chart_top + chart_h + 14}" text-anchor="middle" class="mono" font-size="9.5" fill="{muted}">{val:,}</text>'
        )

    # Bars
    for idx, key in enumerate(rows_raw):
        y = chart_top + idx * row_h
        if idx % 2 == 0:
            parts.append(
                f'<rect x="{pad_x + 2}" y="{y + 1}" width="{width - 2 * pad_x - 4}" height="{row_h - 2}" fill="#ffffff" fill-opacity="0.018"/>'
            )
        label_str = key if len(key) <= 36 else key[:33] + "..."
        parts.append(
            f'<text x="{bar_x - 14}" y="{y + row_h * 0.62:.1f}" text-anchor="end" class="mono" font-size="11" fill="{fg}">{esc(label_str)}</text>'
        )
        if delta_info:
            entry = per[key]
            base_v = entry["baseline"]
            cur_v = entry["current"]
            d_v = entry["delta"]
            cur_fill = emerald if d_v < 0 else (coral if d_v > 0 else gold)
            bw_base = max(sx(base_v), 2.0 if base_v > 0 else 0.0)
            bw_cur = max(sx(cur_v), 2.0 if cur_v > 0 else 0.0)
            if bw_base > 0:
                parts.append(
                    f'<rect x="{bar_x}" y="{y + 7}" width="{bw_base:.1f}" height="8" rx="2.5" fill="{cyan}" opacity="0.72"/>'
                )
            if bw_cur > 0:
                parts.append(
                    f'<rect x="{bar_x}" y="{y + 18}" width="{bw_cur:.1f}" height="9" rx="2.5" fill="{cur_fill}"/>'
                )
            pill_color = emerald if d_v < 0 else (coral if d_v > 0 else muted)
            parts.append(
                f'<text x="{bar_x + bar_w + 14}" y="{y + 22}" class="mono" font-size="10.5" fill="{fg}">{base_v:,} → {cur_v:,}</text>'
            )
            parts.append(
                f'<text x="{width - pad_x - 12}" y="{y + 22}" text-anchor="end" class="mono" font-size="10.5" font-weight="700" fill="{pill_color}">{d_v:+d}</text>'
            )
        else:
            cat = cats[key]
            total_v = cat["count"]
            hot_v = min(cat["hot_fn_count"], total_v)
            bw_total = max(sx(total_v), 2.0)
            bw_hot = sx(hot_v)
            bh = 15
            by = y + (row_h - bh) / 2
            parts.append(
                f'<rect x="{bar_x}" y="{by:.1f}" width="{bw_total:.1f}" height="{bh}" rx="3.5" fill="url(#cyan-grad)"/>'
            )
            if bw_hot > 0.5:
                parts.append(
                    f'<rect x="{bar_x}" y="{by:.1f}" width="{max(bw_hot, 2.5):.1f}" height="{bh}" rx="3.5" fill="url(#gold-grad)"/>'
                )
            count_label = f"{total_v:,}" + (f" ({hot_v:,} hot)" if hot_v else "")
            parts.append(
                f'<text x="{bar_x + bar_w + 14}" y="{y + row_h * 0.62:.1f}" class="mono" font-size="10.5" fill="{fg}">{esc(count_label)}</text>'
            )

    if not rows_raw:
        parts.append(
            f'<text x="{bar_x + bar_w / 2:.1f}" y="{chart_top + 22}" text-anchor="middle" class="mono" font-size="11.5" fill="{muted}">No non-zero findings.</text>'
        )

    rh = derived["rayshouse_honesty"]
    honesty_line = (
        f"rays_house honesty: soma_lobe.words reads={rh['soma_lobe_words_reads']} (dead_bake={rh['soma_lobe_dead_bake']}) · "
        f"ht_cached_bg={rh['ht_cached_bg_total_refs']} refs / {rh['ht_cached_bg_real_reads']} real reads · "
        f"dispatch(1,1,1)={rh['dispatch_1x1x1_count']}"
    )
    parts.append(
        f'<text x="{pad_x}" y="{height - 12}" class="mono" font-size="9.5" fill="{muted}">{esc(honesty_line)}</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def _write_output(path_str: str, content: str) -> None:
    if path_str == "-":
        sys.stdout.write(content)
        return
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Whole-workspace Frame-Call X-Ray static auditor for Foreplay (fp-engine)."
    )
    parser.add_argument("--root", default=".", help="Workspace root directory (default: .)")
    parser.add_argument("--json", dest="json_path", help="Write JSON report to path (or '-' for stdout).")
    parser.add_argument(
        "--markdown", dest="markdown_path", help="Write Markdown report to path (or '-' for stdout)."
    )
    parser.add_argument(
        "--diff-svg",
        dest="diff_svg_path",
        help="Write Studio Obsidian SVG chart (delta vs --baseline, or overview if no baseline) to path (or '-' for stdout).",
    )
    parser.add_argument(
        "--baseline", dest="baseline_path", help="Path to saved baseline JSON for per-category delta."
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero (1) if any tracked category count increased vs --baseline.",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Include #[cfg(test)] items, tests/, tests.rs, and cfg(test) module files.",
    )
    parser.add_argument(
        "--strict-categories",
        help="Optional comma-separated list of category keys to keep & check.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.fail_on_regression and not args.baseline_path:
        sys.stderr.write("error: --fail-on-regression requires --baseline <json>\n")
        return 2

    root = Path(args.root).resolve()
    if not root.is_dir():
        sys.stderr.write(f"error: root directory not found: {root}\n")
        return 2

    report = scan_workspace(root, include_tests=args.include_tests)

    if args.strict_categories:
        keys = [k.strip() for k in args.strict_categories.split(",") if k.strip()]
        try:
            report = filter_report_categories(report, keys)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2

    exit_code = 0
    if args.baseline_path:
        base_file = Path(args.baseline_path)
        if not base_file.is_file():
            sys.stderr.write(f"error: baseline JSON not found: {base_file}\n")
            return 2
        baseline = json.loads(base_file.read_text(encoding="utf-8"))
        delta = compute_baseline_delta(report, baseline)
        report["baseline_delta"] = delta
        if args.fail_on_regression and delta["regressions"]:
            sys.stderr.write(
                "REGRESSION detected vs baseline in: "
                + ", ".join(
                    f"{k} ({delta['per_category'][k]['baseline']} -> {delta['per_category'][k]['current']})"
                    for k in delta["regressions"]
                )
                + "\n"
            )
            exit_code = 1

    if args.json_path:
        _write_output(args.json_path, json.dumps(report, indent=2) + "\n")
    if args.markdown_path:
        _write_output(args.markdown_path, render_markdown(report))
    if args.diff_svg_path:
        _write_output(args.diff_svg_path, render_svg(report))
    if not args.json_path and not args.markdown_path and not args.diff_svg_path:
        sys.stdout.write(render_markdown(report))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
