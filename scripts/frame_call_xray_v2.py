#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Guard-aware Whole-Workspace Frame-Call X-Ray v2 CLI for Foreplay (`fp-engine`).

Pure Python 3 stdlib scanner (zero external dependencies) across all crates
under `crates/` plus `Cargo.toml`, skipping `#[cfg(test)]` items, `tests/`
directories, `tests.rs`, and files declared via `#[cfg(test)] mod ...;`
unless `--include-tests` is passed.

Speed & Architecture Improvements over v1:
  - Single-pass `os.walk` file read (eliminates double disk read of all .rs files)
  - Literal-first fast prefilter (avoids backtracking regexes on untouched files)
  - C-speed `re.sub` lexical stripping fast path (handles `/* */` & raw strings accurately)
  - Slice-based `#[cfg(test)]` masking (no full-file `list(str)` char arrays)
  - Single-pass combined named-group detector regex (1 scan instead of 22)

Guard-Aware False-Positive Elimination (v2):
  1. `egui_nodes_clone` (`range_index_suppressed` / `range_iter_suppressed`):
     Suppresses `[expr.nodes.clone()]` slice indexing and `for x in expr.nodes.clone()`
     range iteration over `Range<usize>` fields, while still catching deep `Vec` clones
     like `app.nodes.clone()` / `self.nodes.clone()`.
  2. `egui_apply_theme` (`guarded_suppressed`):
     Parses workspace `fn apply_theme(...)` definition(s); when the callee contains an
     early-return dirty check (`AppliedThemeState` / `if is_current { return; }` /
     `ptr::eq` / `== preset`), classifies call sites as `guarded_suppressed`.
  3. `rapier_mass_properties_in_step` (`cached_suppressed`):
     Inspects the enclosing expression/block window (up to 6 lines above); when
     `.mass_properties(` sits inside `.unwrap_or_else(` / `.entry(...).or_insert_with(` /
     `.get(...).copied().unwrap_or_else(`, classifies as `cached_suppressed`.
"""

from __future__ import annotations

import argparse
import bisect
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "2.0.0"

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
_FAST_LEX_SUB_RE = re.compile(
    r"//[^\n]*"
    r'|(?<![A-Za-z0-9_])[bc]"(?:\\.|[^"\\])*"'
    r'|"(?:\\.|[^"\\])*"'
    r"|(?<![A-Za-z0-9_])b'(?:\\.|[^'\\\n]){1,12}'"
    r"|'(?:\\[^'\n]{1,11}|[^'\\\n])'",
    re.DOTALL,
)
_RAW_STR_HINT_RE = re.compile(r'(?<![A-Za-z0-9_])[bc]?r#*"')
_CFG_TEST_MOD_FAST_RE = re.compile(
    r"#\s*\[\s*cfg\s*\([^]]*\btest\b[^]]*\]\s*(?:#\s*\[[^]]*\]\s*)*mod\s+[A-Za-z_][A-Za-z0-9_]*\s*;"
)

# Literal-only fast prefilter (strict superset of every detector + special check; zero false negatives).
_RAW_PREFILTER_RE = re.compile(
    r"submit\s*\("
    r"|begin_compute_pass|begin_render_pass"
    r"|write_buffer|write_texture|pool\.write_"
    r"|create_bind_group|create_buffer|create_texture"
    r"|\.poll\s*\(|pollster::block_on|push_error_scope"
    r"|world\.query::<|remove_resource"
    r"|swap_to_port_faithful|mass_properties"
    r"|\.input\s*\(|\.nodes\.clone\s*\(|apply_theme|ImageDelta::full|color_img"
    r"|dispatch_workgroups|soma_lobe|pack_from_samples|ht_cached_bg"
)

# Code detectors: (key, group, severity, annotation, anchor_substr, compiled_regex, mode)
# Python C-speed `anchor_substr in clean` guards every regex call so files only pay
# regex cost for anchors they actually contain.
# mode: "all" | "hot_tracked" | "step_only" | "non_fn_def" | "rays_house_only"
_CODE_DETECTORS: list[tuple[str, str, str, str, str, re.Pattern[str], str]] = [
    (
        "queue_submit",
        "gpu_submission",
        "high",
        "Whole-workspace wgpu queue.submit() (includes *queue.submit and q.submit aliases; each call flushes a Metal submission batch).",
        ".submit",
        re.compile(r"\b(?:[A-Za-z0-9_]*queue|q)\.submit\s*\("),
        "hot_tracked",
    ),
    (
        "begin_compute_pass",
        "gpu_pass_splits",
        "high",
        "wgpu-core 30.0.2 Metal 2x MTLCommandBuffer split estimate: each compute pass emits an extra '(wgpu internal) Pre Pass' MTLCommandBuffer even when Metal barriers are empty.",
        ".begin_compute_pass",
        re.compile(r"\.begin_compute_pass\s*\("),
        "hot_tracked",
    ),
    (
        "begin_render_pass",
        "gpu_pass_splits",
        "high",
        "wgpu-core 30.0.2 Metal 2x MTLCommandBuffer split estimate: each render pass emits an extra '(wgpu internal) Pre Pass' MTLCommandBuffer.",
        ".begin_render_pass",
        re.compile(r"\.begin_render_pass\s*\("),
        "hot_tracked",
    ),
    (
        "queue_write_buffer",
        "gpu_staging_writes",
        "high",
        "StagingBuffer::new per-call alloc warning: wgpu-core 30.0.2 allocates a fresh staging buffer (newBufferWithLength_options) + takes device locks on every queue.write_buffer call.",
        ".write_buffer",
        re.compile(r"\b(?:[A-Za-z0-9_]*queue|q)\.write_buffer\s*\("),
        "hot_tracked",
    ),
    (
        "queue_write_texture",
        "gpu_staging_writes",
        "high",
        "StagingBuffer::new per-call alloc warning: wgpu-core 30.0.2 allocates a fresh staging buffer on every queue.write_texture call.",
        ".write_texture",
        re.compile(r"\b(?:[A-Za-z0-9_]*queue|q)\.write_texture\s*\("),
        "hot_tracked",
    ),
    (
        "pool_write",
        "gpu_staging_writes",
        "medium",
        "StagingBuffer::new per-call alloc warning: pool.write_* helpers typically delegate to queue.write_buffer unless coalesced into a ring/slab upload.",
        "pool.write_",
        re.compile(r"\b[A-Za-z0-9_]*pool\.write_[A-Za-z0-9_]*\s*\("),
        "hot_tracked",
    ),
    (
        "create_bind_group",
        "gpu_resource_create",
        "high",
        "GPU BindGroup creation; highlight sites inside render/update/execute/step functions (should be cached/persistent).",
        ".create_bind_group",
        re.compile(r"\.create_bind_group\s*\("),
        "hot_tracked",
    ),
    (
        "create_buffer_init",
        "gpu_resource_create",
        "high",
        "GPU buffer creation + upload; highlight sites inside render/update/execute/step functions (allocates device memory per call).",
        ".create_buffer_init",
        re.compile(r"\.create_buffer_init\s*\("),
        "hot_tracked",
    ),
    (
        "create_buffer",
        "gpu_resource_create",
        "high",
        "GPU buffer creation; highlight sites inside render/update/execute/step functions (use GpuBufferPool / persistent buffers).",
        ".create_buffer",
        re.compile(r"\.create_buffer\s*\("),
        "hot_tracked",
    ),
    (
        "create_texture",
        "gpu_resource_create",
        "high",
        "GPU texture creation; highlight sites inside render/update/execute/step functions (use CachedTexture2D / persistent targets).",
        ".create_texture",
        re.compile(r"\.create_texture\s*\("),
        "hot_tracked",
    ),
    (
        "device_poll",
        "gpu_sync_errors",
        "high",
        "Synchronous device.poll() stall risk (includes *device.poll and d.poll aliases).",
        ".poll",
        re.compile(r"\b(?:[A-Za-z0-9_]*device|d)\.poll\s*\("),
        "hot_tracked",
    ),
    (
        "pollster_block_on",
        "gpu_sync_errors",
        "high",
        "Blocking pollster::block_on() on caller thread (risk of stalls on render/frame paths).",
        "pollster::block_on",
        re.compile(r"\bpollster::block_on\s*\("),
        "hot_tracked",
    ),
    (
        "push_error_scope",
        "gpu_sync_errors",
        "medium",
        "GPU push_error_scope() adds validation/lock overhead if active outside debug/test paths.",
        ".push_error_scope",
        re.compile(r"\.push_error_scope\s*\("),
        "hot_tracked",
    ),
    (
        "ecs_world_query",
        "bevy_ecs",
        "high",
        "Uncached world.query::<...>() creates/validates query state; flag sites inside loops or hot/system functions (cache QueryState instead).",
        "world.query::<",
        re.compile(r"\b[A-Za-z0-9_]*world\.query::<"),
        "hot_tracked",
    ),
    (
        "rapier_swap_to_port_faithful_in_step",
        "rapier",
        "high",
        "Full Rapier->PortFaithful state mirror executed inside a step() function (prefer lazy/dirty sync).",
        "swap_to_port_faithful",
        re.compile(r"\bswap_to_port_faithful\s*\("),
        "step_only",
    ),
    (
        "rapier_mass_properties_in_step",
        "rapier",
        "medium",
        "Collider shape.mass_properties() recomputed inside a step() function (cache per collider mutation; lazy-cached closures are suppressed as cached_suppressed).",
        ".mass_properties",
        re.compile(r"\.mass_properties\s*\("),
        "step_only",
    ),
    (
        "egui_input_clone",
        "egui_editor",
        "high",
        "Full egui InputState clone via ui.input(|i| i.clone()) or ctx.input(|i| i.clone()) copies events/keys every frame (extract only needed fields).",
        ".input",
        re.compile(
            r"(?:\b(?:ui|ctx)|\.ctx\s*\(\s*\))\.input\s*\(\s*\|\s*([A-Za-z_][A-Za-z0-9_]*)\s*\|\s*\1\.clone\s*\(\s*\)\s*\)"
        ),
        "all",
    ),
    (
        "egui_nodes_clone",
        "egui_editor",
        "high",
        "Deep scene/asset .nodes.clone() allocation (Range<usize> slice index/iteration clones are suppressed; Vec/node clones remain flagged).",
        ".nodes.clone",
        re.compile(r"\.nodes\.clone\s*\("),
        "hot_tracked",
    ),
    (
        "egui_apply_theme",
        "egui_editor",
        "medium",
        "apply_theme() call site (suppressed as guarded_suppressed when workspace fn apply_theme has an early-return dirty check).",
        "apply_theme",
        re.compile(r"\bapply_theme\s*\("),
        "non_fn_def",
    ),
    (
        "egui_image_delta_full",
        "egui_editor",
        "high",
        "Full texture upload via ImageDelta::full (prefer partial dirty-rect uploads or persistent GPU textures).",
        "ImageDelta::full",
        re.compile(r"\bImageDelta::full\b"),
        "hot_tracked",
    ),
    (
        "egui_set_color_img",
        "egui_editor",
        "high",
        "Full ColorImage upload via .set(color_img, ...) (prefer zero-copy wgpu texture registration or partial updates).",
        "color_img",
        re.compile(r"\.set\s*\(\s*color_img\b"),
        "hot_tracked",
    ),
    (
        "rayshouse_dispatch_1x1x1",
        "rays_house_honesty",
        "medium",
        "Single-workgroup dispatch_workgroups(1, 1, 1) in rays_house/ (GPU serial bottleneck or metadata stub check).",
        ".dispatch_workgroups",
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
    **{k: (grp, sev) for k, grp, sev, _, _, _, _ in _CODE_DETECTORS},
    **{k: (grp, sev) for k, grp, sev, _ in SPECIAL_CATEGORIES},
}
CATEGORY_ANNOTATIONS: dict[str, str] = {
    **{k: ann for k, _, _, ann, _, _, _ in _CODE_DETECTORS},
    **{k: ann for k, _, _, ann in SPECIAL_CATEGORIES},
}

_REMOVE_RESOURCE_RE = re.compile(r"\.remove_resource\s*(?:::\s*(<))?")
_INSERT_RESOURCE_RE = re.compile(r"\.insert_resource\s*(?:::\s*(<))?")
_LOCAL_BIND_RE = re.compile(
    r"\blet\s+(?:Some\s*\(\s*)?(?:mut\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\)\s*)?(?::\s*([^=]{1,80}?))?\s*=\s*[^;=]{0,60}$"
)
_PACK_FROM_SAMPLES_RE = re.compile(r"\bpack_from_samples\s*\(")
_SOMA_LOBE_ASSIGN_RE = re.compile(r"\bself\.soma_lobe\s*=")
_SOMA_LOBE_WORDS_RE = re.compile(r"\bsoma_lobe\.words\b")
_HT_CACHED_BG_RE = re.compile(r"\bht_cached_bg\b")
_FN_DEF_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\b")
_LOOP_KW_RE = re.compile(r"\b(impl|for|while|loop)\b")
_CFG_ATTR_RE = re.compile(r"#(!?)\s*\[\s*cfg\s*\(")
_TEST_FN_ATTR_RE = re.compile(r"#\s*\[\s*(?:[A-Za-z_][A-Za-z0-9_]*::)?test\s*\]")
_MOD_DECL_RE = re.compile(r"\bmod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
_PATH_ATTR_RE = re.compile(r'path\s*=\s*"([^"]+)"')
_FN_DEF_PREFIX_RE = re.compile(r"\bfn\s+$")

# Guard-aware v2 regexes
_NODES_RANGE_DECL_RE = re.compile(
    r"\bnodes\s*:\s*(?:(?:std|core)::ops::)?Range\s*<\s*[A-Za-z_][A-Za-z0-9_:]*\s*>"
)
_NODES_SLICE_OPEN_RE = re.compile(
    r"\[\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*\.\s*)*[A-Za-z_][A-Za-z0-9_]*$"
)
_NODES_ARRAY_RHS_RE = re.compile(r"(?:^|[=,:])\s*$|\breturn\s*$")
_NODES_INDEX_RECV_RE = re.compile(r"[A-Za-z0-9_)\]]\s*$")
_NODES_FOR_IN_RE = re.compile(
    r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+(?:[A-Za-z_][A-Za-z0-9_]*\s*\.\s*)*[A-Za-z_][A-Za-z0-9_]*$"
)
_APPLY_THEME_DEF_RE = re.compile(r"\bfn\s+apply_theme\s*(?:<[^>]*>)?\s*\(")
_APPLY_THEME_GUARD_SIGNALS: list[tuple[str, re.Pattern[str]]] = [
    ("AppliedThemeState", re.compile(r"\bAppliedThemeState\b")),
    ("early_return_is_current", re.compile(r"\bif\s+is_current\s*\{\s*return\s*;?\s*\}")),
    ("ptr_eq", re.compile(r"\bptr::eq\s*\(")),
    ("eq_preset", re.compile(r"==\s*preset\b|\bpreset\s*==")),
]
_EARLY_RETURN_RE = re.compile(r"\bif\s+(?P<cond>[^{;]{1,200}?)\s*\{\s*return\s*;?\s*\}")
_APPLY_THEME_COND_DIRTY_RE = re.compile(
    r"\bAppliedThemeState\b|\bptr::eq\s*\(|==\s*preset\b|\bpreset\s*=="
)
_LAZY_CACHE_CALL_RE = re.compile(
    r"\.(?P<kind>get\s*\([^)]*\)\s*(?:\.(?:copied|cloned)\s*\(\s*\)\s*)?\.unwrap_or_else|entry\s*\([^)]*\)\s*\.or_insert_with)\s*\("
)


def _blank_preserving_newlines(segment: str) -> str:
    if "\n" not in segment:
        return " " * len(segment)
    return "\n".join(" " * len(part) for part in segment.split("\n"))


def _fast_lex_repl(match: re.Match[str]) -> str:
    s = match.group(0)
    if "\n" not in s:
        return " " * len(s)
    return "\n".join(" " * len(part) for part in s.split("\n"))


def _raw_string_prefix_start(source: str, quote_idx: int) -> tuple[int, str] | None:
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
    ch = source[idx]
    if idx >= 1 and ((ch == '"' and source[idx - 1] in ("b", "c")) or (ch == "'" and source[idx - 1] == "b")):
        p_start = idx - 1
        if p_start == 0 or not _IDENT_CHAR_RE.match(source[p_start - 1]):
            return p_start
    return idx


def _scan_char_literal_end(source: str, quote_idx: int) -> int:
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


def strip_rust_lexical(source: str) -> str:
    """Strip Rust comments, strings, raw strings, byte/C strings, and char literals
    while preserving exact line numbers and character offsets."""
    # C-speed fast path when no block comments or raw string prefixes exist.
    if "/*" not in source and not _RAW_STR_HINT_RE.search(source):
        return _FAST_LEX_SUB_RE.sub(_fast_lex_repl, source)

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
                depth += 1 if bm.group(0) == "/*" else -1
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
    cleaned = expr.strip()
    if cleaned == "test":
        return True
    if cleaned.startswith("all(") and cleaned.endswith(")"):
        inner = cleaned[4:-1]
        return any(cfg_expr_is_test_only(arg) for arg in _split_top_level_args(inner))
    return False


def _apply_mask_ranges(text: str, ranges: list[tuple[int, int]]) -> str:
    if not ranges:
        return text
    ranges.sort()
    merged: list[list[int]] = []
    for s, e in ranges:
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    parts: list[str] = []
    pos = 0
    for s, e in merged:
        if s > pos:
            parts.append(text[pos:s])
        parts.append(_blank_preserving_newlines(text[s:e]))
        pos = e
    if pos < len(text):
        parts.append(text[pos:])
    return "".join(parts)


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
    functions using slice merging (zero full-file char-list allocation)."""
    has_cfg = "cfg(" in clean and "test" in clean
    has_test_attr = "test" in clean and "[" in clean
    if not has_cfg and not has_test_attr:
        return clean, 0

    ranges: list[tuple[int, int]] = []
    n = len(clean)
    masked_count = 0

    if has_cfg:
        idx = 0
        while idx < n:
            m = _CFG_ATTR_RE.search(clean, idx)
            if not m:
                break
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
            if is_inner:
                end = _find_enclosing_block_end(clean, bracket_close + 1)
                ranges.append((m.start(), end))
                masked_count += 1
                idx = end
            else:
                item_start = _skip_ws_and_attrs(clean, bracket_close + 1)
                item_end = _find_item_end(clean, item_start)
                ranges.append((m.start(), item_end))
                masked_count += 1
                idx = item_end

    cur = _apply_mask_ranges(clean, ranges) if ranges else clean
    if has_test_attr:
        test_ranges: list[tuple[int, int]] = []
        idx = 0
        while idx < n:
            m = _TEST_FN_ATTR_RE.search(cur, idx)
            if not m:
                break
            item_start = _skip_ws_and_attrs(cur, m.end())
            item_end = _find_item_end(cur, item_start)
            test_ranges.append((m.start(), item_end))
            masked_count += 1
            idx = item_end
        if test_ranges:
            cur = _apply_mask_ranges(cur, test_ranges)

    return cur, masked_count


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

    def line_start_offset(self, line_no: int) -> int:
        idx = max(0, min(line_no - 1, len(self.line_starts) - 1))
        return self.line_starts[idx]

    def fn_at(self, offset: int) -> str | None:
        span = self.fn_span_at(offset)
        return span[2] if span is not None else None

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

    def loop_span_at(self, offset: int) -> tuple[int, int] | None:
        hi = bisect.bisect_right(self._loop_starts, offset)
        best: tuple[int, int] | None = None
        for idx in range(hi - 1, -1, -1):
            start, end = self.loop_spans[idx]
            if start <= offset < end:
                if best is None or (end - start) < (best[1] - best[0]):
                    best = (start, end)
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

    brace_match: dict[int, int] = {}
    brace_stack: list[int] = []
    for bm in _BRACE_RE.finditer(clean):
        idx = bm.start()
        if bm.group(0) == "{":
            brace_stack.append(idx)
        elif brace_stack:
            brace_match[brace_stack.pop()] = idx

    for m in _FN_DEF_RE.finditer(clean):
        name = m.group(1)
        idx = m.end()
        while idx < n and clean[idx].isspace():
            idx += 1
        if idx < n and clean[idx] == "<":
            g_end = _match_balanced(clean, idx, "<", ">")
            if g_end == -1:
                continue
            idx = g_end + 1
            while idx < n and clean[idx].isspace():
                idx += 1
        if idx >= n or clean[idx] != "(":
            continue
        p_end = _match_balanced(clean, idx, "(", ")")
        if p_end == -1:
            continue
        idx = p_end + 1
        p_d = b_d = a_d = 0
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

    in_impl_header = False
    last_check = 0
    for m in _LOOP_KW_RE.finditer(clean):
        kw = m.group(1)
        seg = clean[last_check : m.start()]
        if "{" in seg or ";" in seg:
            in_impl_header = False
        last_check = m.end()

        if kw == "impl":
            before = clean[max(0, m.start() - 12) : m.start()].rstrip()
            if not before.endswith(("->", ":", ",", "(", "<")):
                in_impl_header = True
            continue
        if kw == "for" and in_impl_header:
            continue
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
            p_d = b_d = 0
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
    parts = rel_path.split("/")
    if "tests" in parts[:-1]:
        return True
    return parts[-1] == "tests.rs"


def _extract_cfg_test_mod_paths(root_str: str, abs_path: str, raw: str, out: set[str]) -> None:
    if "cfg" not in raw or "test" not in raw or "mod " not in raw:
        return
    if not _CFG_TEST_MOD_FAST_RE.search(raw):
        return
    clean = strip_rust_lexical(raw)
    parent = os.path.dirname(abs_path)
    base = os.path.basename(abs_path)
    stem = os.path.splitext(base)[0]
    stem_dir = os.path.join(parent, stem) if stem not in ("mod", "lib", "main") else parent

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
            candidates: list[str] = []
            if path_m:
                p_val = path_m.group(1)
                candidates.append(os.path.join(parent, p_val))
                candidates.append(os.path.join(stem_dir, p_val))
            else:
                candidates.extend(
                    [
                        os.path.join(stem_dir, f"{mod_name}.rs"),
                        os.path.join(stem_dir, mod_name, "mod.rs"),
                        os.path.join(parent, f"{mod_name}.rs"),
                        os.path.join(parent, mod_name, "mod.rs"),
                    ]
                )
            for cand in candidates:
                if os.path.isfile(cand):
                    norm = os.path.normpath(cand)
                    if norm.startswith(root_str + os.sep):
                        rel = norm[len(root_str) + 1 :].replace(os.sep, "/")
                        out.add(rel)
        idx = item_start + 1


def _crate_of(rel_path: str) -> str:
    parts = rel_path.split("/")
    if len(parts) >= 2 and parts[0] == "crates":
        return parts[1]
    return "<workspace>"


def _snippet_at(raw_lines: list[str], line_no: int) -> str:
    if 1 <= line_no <= len(raw_lines):
        s = raw_lines[line_no - 1].strip()
        return s[:160] + ("..." if len(s) > 160 else "")
    return ""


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
    return turbo_type, clean[idx + 1 : paren_close].strip()


# ---------------------------------------------------------------------------
# Guard-aware v2 classifiers
# ---------------------------------------------------------------------------

def _classify_nodes_clone_guard(
    clean: str,
    match_start: int,
    match_end: int,
    ctx: CodeContext,
    has_range_nodes_decl: bool,
) -> tuple[str | None, str | None]:
    """Class 1 guard: suppress `Range<...>` slice indexing `[expr.nodes.clone()]`
    and same-file range iteration `for x in expr.nodes.clone()`, while still
    catching deep `Vec` clones (`app.nodes.clone()`, `self.nodes.clone()`)."""
    # Find closing `)` of `.nodes.clone(...)`
    open_p = clean.find("(", match_start)
    close_p = _match_balanced(clean, open_p, "(", ")") if open_p != -1 else -1
    if close_p == -1:
        close_p = match_end

    # Look at prefix before `.nodes.clone(` on the current statement window
    prefix = clean[max(0, match_start - 120) : match_start]
    suffix = clean[close_p + 1 : min(len(clean), close_p + 24)]

    # 1A. Bracket slice index: `[expr.nodes.clone()]`
    m_open = _NODES_SLICE_OPEN_RE.search(prefix)
    if m_open and re.match(r"^\s*\]", suffix):
        bracket_pos = max(0, match_start - 120) + m_open.start()
        before_bracket = clean[max(0, bracket_pos - 24) : bracket_pos]
        # True slice indexing: `buf[l.nodes.clone()]`, `self.nodes[l.nodes.clone()]`
        if _NODES_INDEX_RECV_RE.search(before_bracket):
            return "range_index_suppressed", "slice_index_range"
        # Standalone `[l.nodes.clone()]` only with same-file `Range<...>` decl
        # or when not clearly an array literal RHS (`= [`, `return [`)
        if not _NODES_ARRAY_RHS_RE.search(before_bracket) or has_range_nodes_decl:
            return "range_index_suppressed", "bracket_range_index"

    # 1B. Range iteration: `for i in line.nodes.clone() { ... }`
    # Require same-file `nodes: Range<...>` decl and non-container receiver name
    # (never suppress `Vec<usize>` loops across unrelated files/crates).
    m_for = _NODES_FOR_IN_RE.search(prefix)
    if m_for:
        recv_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", prefix)
        recv_name = recv_m.group(1) if recv_m else ""
        if has_range_nodes_decl and recv_name not in ("self", "app", "state", "asset"):
            return "range_iter_suppressed", f"for_in_range_decl({recv_name})"

    return None, None


def _cond_checks_dirty_state(cond: str) -> bool:
    """True when an `if <cond> { return; }` condition itself references a dirty-state check."""
    if _APPLY_THEME_COND_DIRTY_RE.search(cond):
        return True
    if re.search(r"\bis_current\b", cond) and not re.search(r"!\s*is_current\b", cond):
        return True
    return False


def _inspect_apply_theme_defs(rel: str, clean: str, ctx: CodeContext) -> list[dict[str, Any]]:
    """Class 2 helper: extract all non-test `fn apply_theme(...)` bodies in a file
    and check whether each contains an early-return whose condition itself checks
    dirty state (`is_current` / `AppliedThemeState` / `ptr::eq` / `== preset`)."""
    defs: list[dict[str, Any]] = []
    n = len(clean)
    for m in _APPLY_THEME_DEF_RE.finditer(clean):
        open_p = m.end() - 1
        close_p = _match_balanced(clean, open_p, "(", ")")
        if close_p == -1:
            continue
        idx = close_p + 1
        body_open = -1
        p_d = b_d = a_d = 0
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
            elif c == ";" and p_d == 0 and b_d == 0 and a_d == 0:
                break
            idx += 1
        if body_open == -1:
            continue
        body_close = _match_balanced(clean, body_open, "{", "}")
        if body_close == -1:
            continue
        body = clean[body_open : body_close + 1]
        signals = [name for name, pat in _APPLY_THEME_GUARD_SIGNALS if pat.search(body)]
        early_returns = list(_EARLY_RETURN_RE.finditer(body))
        has_early_return = bool(early_returns)
        # Guarded ONLY when the early-return condition itself references dirty state.
        is_guarded = any(_cond_checks_dirty_state(er.group("cond")) for er in early_returns)
        defs.append(
            {
                "file": rel,
                "line": ctx.line_of(m.start()),
                "is_guarded": is_guarded,
                "has_early_return": has_early_return,
                "signals": signals,
            }
        )
    return defs


def _classify_mass_properties_cache(
    clean: str,
    match_start: int,
    ctx: CodeContext,
    line_no: int,
) -> tuple[str | None, str | None]:
    """Class 3 guard: inspect up to 6 lines above the match; suppress as
    `cached_suppressed` if `.mass_properties(` sits INSIDE the balanced argument
    list of `.get(...).[copied|cloned().]unwrap_or_else(` or `.entry(...).or_insert_with(`."""
    win_start_line = max(1, line_no - 6)
    win_start = ctx.line_start_offset(win_start_line)
    window = clean[win_start:match_start]

    for m in _LAZY_CACHE_CALL_RE.finditer(window):
        open_p_global = win_start + m.end() - 1
        if open_p_global >= match_start:
            continue
        close_p_global = _match_balanced(clean, open_p_global, "(", ")")
        # Suppressed only when balanced parens close and match_start is strictly INSIDE them.
        if close_p_global != -1 and open_p_global < match_start < close_p_global:
            kind = re.sub(r"\s+", "", m.group("kind"))
            if "get(" in kind and "unwrap_or_else" in kind:
                label = "get_unwrap_or_else"
            else:
                label = "entry_or_insert_with"
            return "cached_suppressed", label
    return None, None


# ---------------------------------------------------------------------------
# Cargo.toml & rays_house helpers
# ---------------------------------------------------------------------------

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
            "suppressed_count": 0,
            "hot_fn_count": 0,
            "in_loop_count": 0,
            "by_crate": {},
            "meta": {},
            "findings": [],
            "suppressed_findings": [],
        }
    return cats


# ---------------------------------------------------------------------------
# Workspace scanner (single-pass read + combined regex + guard-aware v2)
# ---------------------------------------------------------------------------

def scan_workspace(root: Path, *, include_tests: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    root = root.resolve()
    root_str = str(root)
    crates_dir = os.path.join(root_str, "crates")

    cfg_test_mod_files: set[str] = set()
    candidates: list[tuple[str, str]] = []  # (rel, raw) for files passing fast prefilter
    all_non_test_paths: list[tuple[str, str]] = []  # (rel, abs_path)

    files_seen_total = 0
    files_skipped_tests = 0
    files_prefilter_matched = 0

    if os.path.isdir(crates_dir):
        rs_entries: list[tuple[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(crates_dir):
            dirnames.sort()
            for fname in sorted(filenames):
                if not fname.endswith(".rs"):
                    continue
                abs_p = os.path.join(dirpath, fname)
                rel = abs_p[len(root_str) + 1 :].replace(os.sep, "/")
                rs_entries.append((rel, abs_p))

        for rel, abs_p in rs_entries:
            files_seen_total += 1
            is_test_path = (not include_tests) and _is_in_tests_dir_or_name(rel)
            try:
                with open(abs_p, "r", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
            except OSError:
                continue

            if not include_tests:
                _extract_cfg_test_mod_paths(root_str, abs_p, raw, cfg_test_mod_files)

            if is_test_path:
                files_skipped_tests += 1
                continue

            all_non_test_paths.append((rel, abs_p))
            if _RAW_PREFILTER_RE.search(raw):
                files_prefilter_matched += 1
                candidates.append((rel, raw))

    # Exclude files declared via `#[cfg(test)] mod ...;`
    files_scanned = 0
    if not include_tests and cfg_test_mod_files:
        filtered_non_test: list[tuple[str, str]] = []
        for rel, abs_p in all_non_test_paths:
            if rel in cfg_test_mod_files:
                files_skipped_tests += 1
            else:
                filtered_non_test.append((rel, abs_p))
        all_non_test_paths = filtered_non_test
        candidates = [(rel, raw) for rel, raw in candidates if rel not in cfg_test_mod_files]
        files_prefilter_matched = len(candidates)

    files_scanned = len(all_non_test_paths)

    categories = _make_empty_categories()
    cfg_test_blocks_masked = 0

    # Cross-file tracking
    soma_lobe_words_reads: list[str] = []
    pack_from_samples_sites: list[dict[str, Any]] = []
    soma_lobe_bake_candidates: list[dict[str, Any]] = []
    swap_total_non_test = 0
    unpaired_remove_count = 0
    ht_getter_names: set[str] = set()
    ht_kind_counts: Counter[str] = Counter()
    file_clean_cache_for_getters: list[tuple[str, str, str, list[str], Any]] = []
    seen_candidate_rels: set[str] = set()

    # Deferred guard-aware v2 records
    apply_theme_defs: list[dict[str, Any]] = []
    apply_theme_call_sites: list[dict[str, Any]] = []
    nodes_clone_candidates: list[tuple[dict[str, Any], str, int, int, CodeContext, bool]] = []

    for rel, raw in candidates:
        seen_candidate_rels.add(rel)
        clean = strip_rust_lexical(raw)
        if not include_tests:
            clean, masked = mask_cfg_test_items(clean)
            cfg_test_blocks_masked += masked

        raw_lines = raw.splitlines()
        crate = _crate_of(rel)
        in_rh = _is_rays_house(rel)
        has_range_nodes_decl_in_file = bool(_NODES_RANGE_DECL_RE.search(clean))

        ctx: CodeContext | None = None

        def get_ctx(c_text: str = clean) -> CodeContext:
            nonlocal ctx
            if ctx is None:
                ctx = build_code_context(c_text)
            return ctx

        # Inspect `fn apply_theme(...)` definitions before finalizing call sites
        if "apply_theme" in clean:
            apply_theme_defs.extend(_inspect_apply_theme_defs(rel, clean, get_ctx()))

        # Anchor-gated detector scans (C-speed `in` check before each compiled regex).
        for key, _grp, _sev, _ann, anchor, pattern, mode in _CODE_DETECTORS:
            if mode == "rays_house_only" and not in_rh:
                continue
            if anchor not in clean:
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
                    if _FN_DEF_PREFIX_RE.search(clean[max(0, offset - 20) : offset]):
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

                # Class 2: defer `egui_apply_theme` until all workspace defs are collected
                if key == "egui_apply_theme":
                    apply_theme_call_sites.append(finding)
                    continue

                # Class 1: defer `egui_nodes_clone` with same-file `Range<...>` evidence only
                if key == "egui_nodes_clone":
                    nodes_clone_candidates.append(
                        (finding, clean, offset, m.end(), c, has_range_nodes_decl_in_file)
                    )
                    continue

                # Class 3: immediate enclosing-window lazy-cache check for `rapier_mass_properties_in_step`
                if key == "rapier_mass_properties_in_step":
                    reason, detail = _classify_mass_properties_cache(clean, offset, c, line_no)
                    if reason is not None:
                        finding["suppression_reason"] = reason
                        finding["cache_pattern"] = detail
                        categories[key]["suppressed_findings"].append(finding)
                        continue

                categories[key]["findings"].append(finding)
                if in_hot:
                    categories[key]["hot_fn_count"] += 1
                if in_loop:
                    categories[key]["in_loop_count"] += 1

        # Special: ecs_remove_insert_resource
        if "remove_resource" in clean:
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

        # Special: rays_house soma_lobe dead bake
        if "soma_lobe" in clean:
            soma_word_matches = list(_SOMA_LOBE_WORDS_RE.finditer(clean))
            if soma_word_matches:
                c = get_ctx()
                for m in soma_word_matches:
                    soma_lobe_words_reads.append(f"{rel}:{c.line_of(m.start())}")

        if in_rh:
            if "pack_from_samples" in clean:
                pack_matches = list(_PACK_FROM_SAMPLES_RE.finditer(clean))
                if pack_matches:
                    c = get_ctx()
                    soma_assigns = [m.start() for m in _SOMA_LOBE_ASSIGN_RE.finditer(clean)]
                    for m in pack_matches:
                        offset = m.start()
                        line_no = c.line_of(offset)
                        fn_name = c.fn_at(offset)
                        fn_span = c.fn_span_at(offset)
                        if _FN_DEF_PREFIX_RE.search(clean[max(0, offset - 20) : offset]):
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
                        paired_assign = any(
                            a_off >= offset
                            and (
                                (fn_span is not None and fn_span[0] <= a_off < fn_span[1])
                                or (c.line_of(a_off) - line_no <= 25)
                            )
                            for a_off in soma_assigns
                        )
                        if paired_assign:
                            soma_lobe_bake_candidates.append(site)

            if "ht_cached_bg" in clean:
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

        if "bind_group" in clean:
            file_clean_cache_for_getters.append((rel, crate, clean, raw_lines, get_ctx))

    # Finalize Class 1 (`egui_nodes_clone`) — strictly same-file `Range<...>` evidence
    for finding, c_text, offset, end_off, c, file_has_range in nodes_clone_candidates:
        reason, detail = _classify_nodes_clone_guard(
            c_text, offset, end_off, c, file_has_range
        )
        if reason is not None:
            finding["suppression_reason"] = reason
            finding["guard_detail"] = detail
            categories["egui_nodes_clone"]["suppressed_findings"].append(finding)
        else:
            categories["egui_nodes_clone"]["findings"].append(finding)
            if finding["in_hot_fn"]:
                categories["egui_nodes_clone"]["hot_fn_count"] += 1
            if finding["in_loop"]:
                categories["egui_nodes_clone"]["in_loop_count"] += 1

    # Finalize Class 2 (`egui_apply_theme`)
    all_defs_guarded = bool(apply_theme_defs) and all(d["is_guarded"] for d in apply_theme_defs)
    guard_summary = [
        f"{d['file']}:{d['line']}" for d in apply_theme_defs if d["is_guarded"]
    ]
    guard_signals_union = sorted(
        {sig for d in apply_theme_defs if d["is_guarded"] for sig in d["signals"]}
    )
    for finding in apply_theme_call_sites:
        if all_defs_guarded:
            finding["suppression_reason"] = "guarded_suppressed"
            finding["guard_callee"] = guard_summary[0] if len(guard_summary) == 1 else ", ".join(guard_summary)
            finding["guard_signals"] = guard_signals_union
            categories["egui_apply_theme"]["suppressed_findings"].append(finding)
        else:
            categories["egui_apply_theme"]["findings"].append(finding)
            if finding["in_hot_fn"]:
                categories["egui_apply_theme"]["hot_fn_count"] += 1
            if finding["in_loop"]:
                categories["egui_apply_theme"]["in_loop_count"] += 1

    categories["egui_apply_theme"]["meta"] = {
        "apply_theme_defs": apply_theme_defs,
        "all_defs_guarded": all_defs_guarded,
    }

    # ht_cached_bg getter callers check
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
                if _FN_DEF_PREFIX_RE.search(clean[max(0, m.start() - 20) : m.start()]):
                    continue
                ht_getter_callers.append(f"{rel}:{c.line_of(m.start())}")
        for rel, abs_p in all_non_test_paths:
            if rel in seen_getter_files:
                continue
            try:
                with open(abs_p, "r", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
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
                if _FN_DEF_PREFIX_RE.search(clean[max(0, m.start() - 20) : m.start()]):
                    continue
                ht_getter_callers.append(f"{rel}:{c.line_of(m.start())}")

    # Finalize soma_lobe dead bake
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

    # Finalize counts, suppressed_count, and per-crate maps
    suppression_by_reason: Counter[str] = Counter()
    for key, cat in categories.items():
        findings = cat["findings"]
        findings.sort(
            key=lambda f: (not f.get("in_hot_fn", False), not f.get("in_loop", False), f["file"], f["line"])
        )
        suppressed = cat["suppressed_findings"]
        suppressed.sort(key=lambda f: (f["file"], f["line"]))
        for sf in suppressed:
            suppression_by_reason[sf.get("suppression_reason", "suppressed")] += 1
        cat["count"] = len(findings)
        cat["suppressed_count"] = len(suppressed)
        crate_counter = Counter(f["crate"] for f in findings)
        cat["by_crate"] = dict(sorted(crate_counter.items(), key=lambda kv: (-kv[1], kv[0])))

    compute_passes = categories["begin_compute_pass"]["count"]
    render_passes = categories["begin_render_pass"]["count"]
    total_passes = compute_passes + render_passes
    metal_cb_by_crate: Counter[str] = Counter()
    for key in ("begin_compute_pass", "begin_render_pass"):
        for c, n in categories[key]["by_crate"].items():
            metal_cb_by_crate[c] += 2 * n

    summary_counts = {k: categories[k]["count"] for k in ALL_CATEGORY_KEYS}
    suppressed_counts = {k: categories[k]["suppressed_count"] for k in ALL_CATEGORY_KEYS}
    total_suppressed = sum(suppressed_counts.values())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    derived_estimates = {
        "guard_suppressions": {
            "total_suppressed": total_suppressed,
            "by_reason": dict(sorted(suppression_by_reason.items())),
            "by_category": {k: v for k, v in suppressed_counts.items() if v > 0},
        },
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

    return {
        "schema_version": SCHEMA_VERSION,
        "root": str(root),
        "include_tests": include_tests,
        "scan_stats": {
            "files_scanned": files_scanned,
            "files_skipped_tests": files_skipped_tests,
            "files_prefilter_matched": files_prefilter_matched,
            "cfg_test_blocks_masked": cfg_test_blocks_masked,
            "total_findings": sum(summary_counts.values()),
            "total_suppressed": total_suppressed,
            "elapsed_ms": round(elapsed_ms, 2),
        },
        "summary_counts": summary_counts,
        "suppressed_counts": suppressed_counts,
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
    filtered_suppressed = {k: filtered_cats[k]["suppressed_count"] for k in strict_keys}
    out = dict(report)
    out["strict_categories"] = strict_keys
    out["categories"] = filtered_cats
    out["summary_counts"] = filtered_counts
    out["suppressed_counts"] = filtered_suppressed
    out["scan_stats"] = dict(report["scan_stats"])
    out["scan_stats"]["total_findings"] = sum(filtered_counts.values())
    out["scan_stats"]["total_suppressed"] = sum(filtered_suppressed.values())
    return out


def compute_baseline_delta(report: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    base_cats = baseline.get("categories", {})
    base_summary = baseline.get("summary_counts", {})
    per_category: dict[str, dict[str, Any]] = {}
    regressions: list[str] = []
    improvements: list[str] = []
    unchanged: list[str] = []

    for key, cat in report["categories"].items():
        cur_count = int(cat["count"])
        base_count = int(base_summary.get(key, base_cats.get(key, {}).get("count", 0)))
        delta = cur_count - base_count
        cur_hot = int(cat.get("hot_fn_count", 0))
        base_hot = int(base_cats.get(key, {}).get("hot_fn_count", 0))
        per_category[key] = {
            "baseline": base_count,
            "current": cur_count,
            "delta": delta,
            "baseline_hot_fn": base_hot,
            "current_hot_fn": cur_hot,
            "delta_hot_fn": cur_hot - base_hot,
        }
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


def compare_with_v1(
    root: Path, v2_report: dict[str, Any], *, include_tests: bool = False
) -> dict[str, Any]:
    v1_path = Path(__file__).resolve().with_name("frame_call_xray.py")
    if not v1_path.is_file():
        return {"error": f"v1 scanner not found at {v1_path}"}

    spec = importlib.util.spec_from_file_location("frame_call_xray_v1", v1_path)
    if spec is None or spec.loader is None:
        return {"error": f"failed to load v1 scanner from {v1_path}"}
    mod = importlib.util.module_from_spec(spec)
    sys.modules["frame_call_xray_v1"] = mod
    spec.loader.exec_module(mod)

    t0 = time.perf_counter()
    v1_report = mod.scan_workspace(root, include_tests=include_tests)
    v1_ms = (time.perf_counter() - t0) * 1000.0
    v2_ms = float(v2_report["scan_stats"]["elapsed_ms"])

    eliminated_by_category: dict[str, dict[str, Any]] = {}
    parity_mismatches: dict[str, dict[str, int]] = {}
    total_fp_eliminated = 0

    for key, cat in v2_report["categories"].items():
        v1_count = int(v1_report["summary_counts"].get(key, 0))
        v2_count = int(cat["count"])
        v2_sup = int(cat["suppressed_count"])
        diff = v1_count - v2_count
        if diff > 0:
            eliminated_by_category[key] = {
                "v1_count": v1_count,
                "v2_live": v2_count,
                "v2_suppressed": v2_sup,
                "false_positives_eliminated": diff,
                "suppressed_reasons": dict(
                    Counter(sf.get("suppression_reason", "suppressed") for sf in cat["suppressed_findings"])
                ),
                "eliminated_sites": [
                    f"{sf['file']}:{sf['line']} ({sf.get('suppression_reason', 'suppressed')})"
                    for sf in cat["suppressed_findings"]
                ],
            }
            total_fp_eliminated += diff
        elif diff < 0 or (diff == 0 and v2_sup > 0):
            parity_mismatches[key] = {
                "v1_count": v1_count,
                "v2_live": v2_count,
                "v2_suppressed": v2_sup,
            }

    v1_total = sum(int(v1_report["summary_counts"].get(k, 0)) for k in v2_report["categories"])
    v2_total = int(v2_report["scan_stats"]["total_findings"])
    return {
        "v1_elapsed_ms": round(v1_ms, 2),
        "v2_elapsed_ms": round(v2_ms, 2),
        "speedup": round(v1_ms / max(v2_ms, 1e-6), 2),
        "v1_files_scanned": v1_report["scan_stats"]["files_scanned"],
        "v2_files_scanned": v2_report["scan_stats"]["files_scanned"],
        "v1_total_findings": v1_total,
        "v2_total_findings": v2_total,
        "v2_total_suppressed": int(v2_report["scan_stats"]["total_suppressed"]),
        "false_positives_eliminated": total_fp_eliminated,
        "eliminated_by_category": eliminated_by_category,
        "parity_notes": parity_mismatches,
    }


def render_markdown(report: dict[str, Any], *, max_samples_per_category: int = 12) -> str:
    stats = report["scan_stats"]
    gs = report["derived_estimates"]["guard_suppressions"]
    lines: list[str] = [
        "# Frame-Call X-Ray v2 Report (Guard-Aware)",
        "",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Files scanned:** `{stats['files_scanned']}` (skipped test files: `{stats['files_skipped_tests']}`, prefilter matched: `{stats['files_prefilter_matched']}`, masked `#[cfg(test)]` blocks: `{stats['cfg_test_blocks_masked']}`, `include_tests={report['include_tests']}`)",
        f"- **Elapsed:** `{stats['elapsed_ms']:.1f} ms`",
        f"- **Live violations:** `{stats['total_findings']}` | **Guard-suppressed:** `{stats['total_suppressed']}` (`{json.dumps(gs['by_reason'], sort_keys=True)}`)",
        "",
    ]

    cmp_info = report.get("v1_comparison")
    if cmp_info:
        lines.extend(["## v1 vs v2 Comparison", ""])
        if "error" in cmp_info:
            lines.append(f"- Error: `{cmp_info['error']}`")
        else:
            lines.extend(
                [
                    f"- **Runtime:** v1 `{cmp_info['v1_elapsed_ms']:.1f} ms` -> v2 `{cmp_info['v2_elapsed_ms']:.1f} ms` (**`{cmp_info['speedup']:.2f}x` faster**)",
                    f"- **Total findings:** v1 `{cmp_info['v1_total_findings']}` -> v2 `{cmp_info['v2_total_findings']}` (**`{cmp_info['false_positives_eliminated']}` false positive(s) eliminated**, `{cmp_info['v2_total_suppressed']}` suppressed)",
                    "",
                    "| Category | v1 | v2 Live | v2 Suppressed | FP Eliminated | Reasons |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
            for key, info in cmp_info["eliminated_by_category"].items():
                reasons_str = ", ".join(f"`{r}` ({n})" for r, n in sorted(info["suppressed_reasons"].items()))
                lines.append(
                    f"| `{key}` | {info['v1_count']} | {info['v2_live']} | {info['v2_suppressed']} | **{info['false_positives_eliminated']}** | {reasons_str} |"
                )
            for key, info in cmp_info["eliminated_by_category"].items():
                for site in info["eliminated_sites"]:
                    lines.append(f"  - Eliminated `{key}`: `{site}`")
            if cmp_info["parity_notes"]:
                lines.append(f"- **Parity notes:** `{json.dumps(cmp_info['parity_notes'], sort_keys=True)}`")
        lines.append("")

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
            "| Category | Group | Severity | Live | Suppressed | Hot Fn | Loop |" + (" Delta |" if delta_info else "") + " Top Crates |",
            "|---|---|---|---:|---:|---:|---:|" + ("---:|" if delta_info else "") + "---|",
        ]
    )
    for key, cat in report["categories"].items():
        top_crates = ", ".join(f"`{c}` ({n})" for c, n in list(cat["by_crate"].items())[:3]) or "-"
        delta_col = f" {delta_info['per_category'][key]['delta']:+d} |" if delta_info else ""
        lines.append(
            f"| `{key}` | {cat['group']} | {cat['severity']} | {cat['count']} | {cat['suppressed_count']} | {cat['hot_fn_count']} | {cat['in_loop_count']} |{delta_col} {top_crates} |"
        )

    lines.extend(["", "## Sample Sites by Category", ""])
    for key, cat in report["categories"].items():
        if cat["count"] == 0 and cat["suppressed_count"] == 0:
            continue
        lines.append(f"### `{key}` (live={cat['count']}, suppressed={cat['suppressed_count']})")
        lines.append("")
        lines.append(f"> {cat['annotation']}")
        for f in cat["findings"][:max_samples_per_category]:
            tags: list[str] = []
            if f.get("in_hot_fn"):
                tags.append("HOT")
            if f.get("in_loop"):
                tags.append("LOOP")
            tag_str = f" [{' '.join(tags)}]" if tags else ""
            fn_str = f" `{f['fn']}`" if f.get("fn") else ""
            lines.append(f"- `{f['file']}:{f['line']}`{fn_str}{tag_str} — `{f['snippet']}`")
        for sf in cat["suppressed_findings"][:max_samples_per_category]:
            reason = sf.get("suppression_reason", "suppressed")
            lines.append(f"- _[{reason}]_ `{sf['file']}:{sf['line']}` — `{sf['snippet']}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _write_output(path_str: str, content: str) -> None:
    if path_str == "-":
        sys.stdout.write(content)
        return
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guard-aware Frame-Call X-Ray v2 static auditor for Foreplay (fp-engine)."
    )
    parser.add_argument("--root", default=".", help="Workspace root directory (default: .)")
    parser.add_argument("--json", dest="json_path", help="Write JSON report to path (or '-' for stdout).")
    parser.add_argument(
        "--markdown", dest="markdown_path", help="Write Markdown report to path (or '-' for stdout)."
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
        help="Comma-separated category keys to keep & enforce (exits 1 if any live unsuppressed hit exists; 0 if only suppressed).",
    )
    parser.add_argument(
        "--compare-v1",
        action="store_true",
        help="Also run v1 (scripts/frame_call_xray.py) on the same root and report runtime & exact false positives eliminated.",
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
    exit_code = 0

    if args.strict_categories:
        keys = [k.strip() for k in args.strict_categories.split(",") if k.strip()]
        try:
            report = filter_report_categories(report, keys)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        violating = {k: report["categories"][k]["count"] for k in keys if report["categories"][k]["count"] > 0}
        if violating:
            sys.stderr.write(
                "STRICT violations detected: "
                + ", ".join(f"{k}={v}" for k, v in violating.items())
                + "\n"
            )
            exit_code = 1

    if args.compare_v1:
        report["v1_comparison"] = compare_with_v1(
            root, report, include_tests=args.include_tests
        )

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
    if not args.json_path and not args.markdown_path:
        sys.stdout.write(render_markdown(report))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
