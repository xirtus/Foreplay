#!/usr/bin/env python3
"""Pre-PR preflight validator for the Foreplay + RaysGauss workspace.

Stdlib-only Python 3.10+ CLI (< 1 s) providing:
1. Zero-AI-Attribution Check (branch, commits since base, added diff lines, optional PR body).
2. MPL-2.0 vs GPL-3.0-only License Firewall across crates/*/Cargo.toml.
3. Production Rust Diff Hygiene (forbidden macros, raw Glb/Gltf::from_slice regressions,
   uncommented unsafe blocks/fns, optional --strict-unwrap).
4. Host / Fleet Resource Guard (free disk GiB threshold, leftover /tmp/wt-* & /tmp/target-*,
   canonical #957 lockf wrapper generator).
5. Cross-Repo Wire Parity Validator (FPCSPL48, FPXR6801, FPINST04..08/5H..8H,
   FPINST09/9H, FPINST10/AH, FPFACE01).
"""

from __future__ import annotations

import argparse
from array import array
from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Iterable

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback path
    tomllib = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Canonical License Firewall Sets
# ---------------------------------------------------------------------------

# Legacy core runtime subset kept for compatibility; the license firewall
# enforces fail-closed coverage across ALL workspace crates not in ALLOWED_GPL_CRATES.
CORE_MPL_RUNTIME_CRATES: frozenset[str] = frozenset(
    {
        "foreplay-ir",
        "foreplay-core",
        "foreplay-polyamour",
        "foreplay-platform",
        "foreplay-render",
        "foreplay-physics",
        "foreplay-audio",
        "foreplay-net",
        "foreplay-script",
        "foreplay-gdscript",
        "foreplay-terrain",
        "foreplay-motion",
        "foreplay-ai",
        "foreplay-sim",
        "foreplay-rpg",
        "foreplay-abilities",
        "foreplay-anatomy",
        "foreplay-assets",
        "foreplay-flora",
        "foreplay-persona",
        "foreplay-snow",
        "foreplay-raysgauss",
    }
)

# Explicit allowlist of workspace crates permitted to declare GPL-3.0-only.
# Every other workspace crate in crates/*/Cargo.toml is fail-closed protected
# as an MPL-2.0 / non-GPL runtime crate.
CANONICAL_GPL_CRATES: frozenset[str] = frozenset(
    {
        "foreplay-atlas",
        "foreplay-editor",
        "foreplay-export",
        "foreplay-face-studio",
        "foreplay-harness",
        "foreplay-kit",
        "foreplay-physiology",
        "foreplay-porthost",
        "foreplay-rays-gate",
        "foreplay-showcase",
        "foreplay-threejs",
        "foreplay-verifier",
    }
)

ALLOWED_GPL_CRATES: frozenset[str] = CANONICAL_GPL_CRATES

# Explicit audited allowlist of off-by-default optional MPL -> GPL bridge edges.
# Every other optional or required MPL -> GPL edge fails closed as an error.
ALLOWED_OPTIONAL_GPL_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("foreplay-player", "foreplay-showcase"),
    }
)

# ---------------------------------------------------------------------------
# Wire Format Constants (100% parity with Rust readers in origin/master)
# ---------------------------------------------------------------------------

LANE = 8
SCRATCH_CAP = 1024
STYLE_CACHE_CAP = 1024
STYLE_RANK = 4
STYLE_DIM = 12

FPINST04_VERSION = 1
FPINST04_POSE_OUT = 132
FPINST04_AUX_OUT = 4
FPINST04_FUSED_OUT = FPINST04_POSE_OUT + FPINST04_AUX_OUT  # 136
FPINST04_TILE_ALIGN = 16
FPINST04_MAX_LAYERS = 16
MAX_SOURCES_BYTES = 1_048_576
MAX_METADATA_BYTES = 1_048_576

FLAG_HAS_ADAPTERS = 1 << 0
FLAG_PHASE_CONTACT_AUX = 1 << 1
FLAG_HAS_ROW_I8_STATS = 1 << 2
FLAG_F16_PAYLOAD = 1 << 2
FLAG_IS_GRU = 1 << 4
FLAG_IS_DUAL = 1 << 5

FPINST04_KNOWN_FLAGS = FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_HAS_ROW_I8_STATS
FPINST09_KNOWN_FLAGS = (
    FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD | FLAG_IS_GRU
)
FPINST10_KNOWN_FLAGS = (
    FLAG_HAS_ADAPTERS | FLAG_PHASE_CONTACT_AUX | FLAG_F16_PAYLOAD | FLAG_IS_DUAL
)

MAX_GRU_IN_DIM = 1024
MAX_GRU_HIDDEN = 2048
MAX_GRU_LAYERS = 8

MAX_DUAL_IN_DIM = 1024
MAX_DUAL_GRU_HIDDEN = 2048
MAX_DUAL_GRU_LAYERS = 8
MAX_DUAL_MLP_SIZES = 16
MAX_DUAL_MLP_HIDDEN = 4096

# FPINST04..08 and FPINST5H..8H share `parse_fpinst_with_schema` in
# `origin/master:crates/foreplay-motion/src/flow_engine/flat_mlp.rs:1684`,
# which enforces `SCRATCH_CAP = 1024` (line 31, raised in #1443) for every layer dimension.
# `MAX_DUAL_MLP_HIDDEN = 4096` applies only to FPINST10/FPINSTAH.
FPINST_05_08_MAX_WIDTH = SCRATCH_CAP

FPINST_MLP_SPECS: dict[bytes, tuple[int, bool, bool, int]] = {
    # magic: (expected_in_dim, is_f16, enforces_style_cache_cap, max_layer_dim)
    b"FPINST04": (18, False, True, SCRATCH_CAP),
    b"FPINST05": (76, False, False, FPINST_05_08_MAX_WIDTH),
    b"FPINST5H": (76, True, False, FPINST_05_08_MAX_WIDTH),
    b"FPINST06": (80, False, False, FPINST_05_08_MAX_WIDTH),
    b"FPINST6H": (80, True, False, FPINST_05_08_MAX_WIDTH),
    b"FPINST07": (92, False, False, FPINST_05_08_MAX_WIDTH),
    b"FPINST7H": (92, True, False, FPINST_05_08_MAX_WIDTH),
    b"FPINST08": (96, False, False, FPINST_05_08_MAX_WIDTH),
    b"FPINST8H": (96, True, False, FPINST_05_08_MAX_WIDTH),
}

FPCSPL48_MAGIC = b"FPCSPL48"
FPCSPL48_VERSION = 1
FPCSPL48_HEADER_LEN = 16
FPCSPL48_RECORD_LEN = 48

FPXR6801_MAGIC = b"FPXR6801"
FPXR6801_HEADER_LEN = 24
FPXR6801_CHANNELS = 68
FPXR6801_FRAME_BYTES = FPXR6801_CHANNELS * 4
FPXR6801_KNOWN_FLAGS = 1

FPFACE01_MAGIC = b"FPFACE01"
FPFACE01_CONTEXT_DIM = 16
FPFACE01_HIDDEN_DIM = 48
FPFACE01_CHANNELS = 65

# ---------------------------------------------------------------------------
# Helpers & Data Structures
# ---------------------------------------------------------------------------


@dataclass
class Finding:
    check: str
    severity: str  # "error" or "warning"
    code: str
    message: str
    location: str = ""

    def to_dict(self) -> dict[str, str]:
        out = {
            "check": self.check,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }
        if self.location:
            out["location"] = self.location
        return out


@dataclass
class CheckResult:
    name: str
    passed: bool
    findings: list[Finding] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "error_count": sum(1 for f in self.findings if f.severity == "error"),
            "warning_count": sum(1 for f in self.findings if f.severity == "warning"),
            "findings": [f.to_dict() for f in self.findings],
            "details": self.details,
        }


def _pad_lane(n: int) -> int:
    return (n + (LANE - 1)) & ~(LANE - 1)


def _run_git(repo: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def detect_repo_root(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    res = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return Path(res.stdout.strip()).resolve()
    return Path.cwd().resolve()


# ---------------------------------------------------------------------------
# Minimal Stdlib Fallback TOML Parser (Python 3.10 compatibility)
# ---------------------------------------------------------------------------


def _strip_toml_comment(line: str) -> str:
    in_double = False
    in_single = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#":
                return line[:idx]
    return line


def _split_toml_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth_brace = 0
    depth_bracket = 0
    in_double = False
    in_single = False
    escaped = False
    for ch in text:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double:
            buf.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            buf.append(ch)
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
        elif ch == "'":
            in_single = True
            buf.append(ch)
        elif ch == "{":
            depth_brace += 1
            buf.append(ch)
        elif ch == "}":
            depth_brace -= 1
            buf.append(ch)
        elif ch == "[":
            depth_bracket += 1
            buf.append(ch)
        elif ch == "]":
            depth_bracket -= 1
            buf.append(ch)
        elif ch == sep and depth_brace == 0 and depth_bracket == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def _parse_toml_key_path(raw: str) -> list[str]:
    keys: list[str] = []
    for part in _split_toml_top_level(raw.strip(), "."):
        part = part.strip()
        if not part:
            continue
        if (part.startswith('"') and part.endswith('"')) or (
            part.startswith("'") and part.endswith("'")
        ):
            keys.append(part[1:-1])
        else:
            keys.append(part)
    return keys


def _parse_toml_value(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if val == "true":
        return True
    if val == "false":
        return False
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val[1:-1]
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        out = []
        for elem in _split_toml_top_level(inner, ","):
            elem = elem.strip()
            if elem:
                out.append(_parse_toml_value(elem))
        return out
    if val.startswith("{") and val.endswith("}"):
        inner = val[1:-1].strip()
        table: dict[str, Any] = {}
        if not inner:
            return table
        for item in _split_toml_top_level(inner, ","):
            item = item.strip()
            if not item or "=" not in item:
                continue
            k_raw, v_raw = _split_toml_top_level(item, "=")[0], "=".join(
                _split_toml_top_level(item, "=")[1:]
            )
            _set_nested(table, _parse_toml_key_path(k_raw), _parse_toml_value(v_raw))
        return table
    try:
        return int(val.replace("_", ""))
    except ValueError:
        pass
    try:
        return float(val.replace("_", ""))
    except ValueError:
        return val


def _set_nested(root: dict[str, Any], keys: list[str], value: Any) -> None:
    cur = root
    for key in keys[:-1]:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    if keys:
        cur[keys[-1]] = value


def _ensure_table(root: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    cur = root
    for key in keys:
        nxt = cur.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[key] = nxt
        cur = nxt
    return cur


def _balanced_brackets(text: str) -> bool:
    depth_b = 0
    depth_c = 0
    in_double = False
    in_single = False
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b -= 1
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c -= 1
    return depth_b <= 0 and depth_c <= 0


def parse_toml_fallback(text: str) -> dict[str, Any]:
    """Pure-Python TOML subset parser covering Cargo.toml manifests."""
    root: dict[str, Any] = {}
    current: dict[str, Any] = root
    lines = text.splitlines()
    idx = 0
    n = len(lines)
    while idx < n:
        stripped = _strip_toml_comment(lines[idx]).strip()
        idx += 1
        if not stripped:
            continue
        if stripped.startswith("[[") and stripped.endswith("]]"):
            path = _parse_toml_key_path(stripped[2:-2])
            if not path:
                continue
            parent = _ensure_table(root, path[:-1])
            arr = parent.setdefault(path[-1], [])
            if isinstance(arr, list):
                entry: dict[str, Any] = {}
                arr.append(entry)
                current = entry
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            path = _parse_toml_key_path(stripped[1:-1])
            current = _ensure_table(root, path)
            continue
        if "=" in stripped:
            eq_parts = _split_toml_top_level(stripped, "=")
            if len(eq_parts) < 2:
                continue
            k_raw = eq_parts[0]
            v_raw = "=".join(eq_parts[1:]).strip()
            while not _balanced_brackets(v_raw) and idx < n:
                nxt = _strip_toml_comment(lines[idx]).strip()
                idx += 1
                if nxt:
                    v_raw = f"{v_raw} {nxt}"
            _set_nested(current, _parse_toml_key_path(k_raw), _parse_toml_value(v_raw))
    return root


def load_toml_file(path: Path, *, use_fallback: bool = False) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if tomllib is not None and not use_fallback:
        return tomllib.loads(raw)
    return parse_toml_fallback(raw)


# ---------------------------------------------------------------------------
# 1. Zero-AI-Attribution Check
# ---------------------------------------------------------------------------


def _join(*parts: str) -> str:
    return "".join(parts)


def _build_attribution_rules() -> list[tuple[str, re.Pattern[str], bool]]:
    """Construct attribution regex rules dynamically so this file stays attribution-free.

    Tuple format: (rule_code, compiled_regex, branch_only)
    """
    nb_l = r"(?<![A-Za-z0-9])"
    nb_r = r"(?![A-Za-z0-9])"

    co_auth = _join("co", "-", "authored", "-", "by")
    gen_with = _join("gen", "erated") + r"\s+" + _join("with")
    gen_by_ai = (
        r"(?:"
        + _join("gen", "erated")
        + r"|"
        + _join("auth", "ored")
        + r"|"
        + _join("writ", "ten")
        + r")\s+by\s+(?:an?\s+)?(?:"
        + _join("ai")
        + r"|"
        + _join("llm")
        + r"|"
        + _join("as", "sistant")
        + r"|"
        + _join("code", "x")
        + r"|"
        + _join("cur", "sor")
        + r")"
    )
    ai_tag = r"(?:ai|llm)-(?:generated|assisted|authored)"

    # Unambiguous assistant/model brand markers (strict non-alphanumeric word bounds
    # so normal technical identifiers like MockOpenAirSdf never false-positive).
    brands = [
        _join("anth", "ropic"),
        _join("clau", "de"),
        _join("clau", "de", "code"),
        _join("chat", "gpt"),
        _join("open", "ai"),
        _join("copi", "lot"),
        _join("deep", "seek"),
        _join("gem", "ini"),
        _join("anti", "gravity"),
        _join("wind", "surf"),
    ]
    brand_pat = nb_l + r"(?:" + "|".join(brands) + r")" + nb_r

    # Model family identifiers with version/vendor qualifiers to avoid false positives on
    # technical words like audio "opus", "ByteCursor", or RPG "Codex of Caves".
    model_families = [
        r"gpt-[345](?:\.[0-9]+)?(?:[a-z0-9_-]*)",
        _join("clau", "de") + r"[\s_-]+(?:" + _join("op", "us") + r"|" + _join("son", "net") + r"|" + _join("hai", "ku") + r")",
        r"(?:" + _join("op", "us") + r"|" + _join("son", "net") + r"|" + _join("hai", "ku") + r")[-_][345](?:\.[0-9]+)?",
        _join("code", "x") + r"[\s_-]+(?:cli|agent|bot)",
        _join("cur", "sor") + r"[\s_-]+(?:ai|agent|composer)",
    ]
    model_pat = nb_l + r"(?:" + "|".join(model_families) + r")" + nb_r

    branch_codex = nb_l + _join("code", "x") + nb_r

    return [
        ("co_authored_by", re.compile(nb_l + co_auth + nb_r, re.IGNORECASE), False),
        ("generated_with", re.compile(nb_l + gen_with + nb_r, re.IGNORECASE), False),
        ("generated_by_ai", re.compile(nb_l + gen_by_ai + nb_r, re.IGNORECASE), False),
        ("ai_generated_tag", re.compile(nb_l + ai_tag + nb_r, re.IGNORECASE), False),
        ("assistant_brand", re.compile(brand_pat, re.IGNORECASE), False),
        ("model_attribution", re.compile(model_pat, re.IGNORECASE), False),
        ("branch_assistant_brand", re.compile(branch_codex, re.IGNORECASE), True),
    ]


ATTRIBUTION_RULES = _build_attribution_rules()


def scan_text_for_attribution(
    text: str,
    location: str,
    *,
    is_branch: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    seen: set[tuple[str, int, str]] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        for code, pattern, branch_only in ATTRIBUTION_RULES:
            if branch_only and not is_branch:
                continue
            m = pattern.search(line)
            if m:
                key = (code, line_no, m.group(0).lower())
                if key in seen:
                    continue
                seen.add(key)
                loc = location if is_branch else f"{location}:{line_no}"
                findings.append(
                    Finding(
                        check="zero_ai_attribution",
                        severity="error",
                        code=code,
                        message=f"banned attribution marker matched ({m.group(0)!r})",
                        location=loc,
                    )
                )
    return findings


def parse_unified_diff_added_lines(diff_text: str) -> list[tuple[str, int, str]]:
    """Return list of (rel_path, new_line_no, line_text) for added lines in unified diff."""
    added: list[tuple[str, int, str]] = []
    cur_file = ""
    new_line = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff_text.splitlines():
        if raw.startswith("+++ "):
            target = raw[4:].strip()
            if target == "/dev/null":
                cur_file = ""
            elif target.startswith("b/"):
                cur_file = target[2:]
            else:
                cur_file = target
            continue
        if raw.startswith("--- ") or raw.startswith("diff --git "):
            continue
        hm = hunk_re.match(raw)
        if hm:
            new_line = int(hm.group(1))
            continue
        if not cur_file:
            continue
        if raw.startswith("+"):
            added.append((cur_file, new_line, raw[1:]))
            new_line += 1
        elif raw.startswith(" "):
            new_line += 1
    return added


def check_zero_ai_attribution(
    repo: Path,
    base: str,
    *,
    pr_body_path: Path | None = None,
    branch_override: str | None = None,
    commits_override: list[tuple[str, str]] | None = None,
    diff_override: str | None = None,
) -> CheckResult:
    findings: list[Finding] = []
    details: dict[str, Any] = {"base": base}

    # 1. Branch name
    if branch_override is not None:
        branch = branch_override
    else:
        res = _run_git(repo, ["rev-parse", "--abbrev-ref", "HEAD"])
        branch = res.stdout.strip() if res.returncode == 0 else ""
    details["branch"] = branch
    if branch and branch != "HEAD":
        findings.extend(scan_text_for_attribution(branch, f"branch:{branch}", is_branch=True))

    # 2. Commits since base
    commit_count = 0
    if commits_override is not None:
        for sha, msg in commits_override:
            commit_count += 1
            findings.extend(scan_text_for_attribution(msg, f"commit:{sha[:12]}"))
    else:
        res = _run_git(repo, ["log", f"{base}..HEAD", "--format=%H%x1f%s%n%b%x1e"])
        if res.returncode == 0:
            for rec in res.stdout.split("\x1e"):
                rec = rec.strip()
                if not rec or "\x1f" not in rec:
                    continue
                sha, msg = rec.split("\x1f", 1)
                commit_count += 1
                findings.extend(scan_text_for_attribution(msg, f"commit:{sha[:12]}"))
        else:
            findings.append(
                Finding(
                    check="zero_ai_attribution",
                    severity="error",
                    code="git_log_failed",
                    message=f"failed to read git log {base}..HEAD: {res.stderr.strip()}",
                )
            )
    details["commits_scanned"] = commit_count

    # 3. Added diff lines against base
    if diff_override is not None:
        diff_text = diff_override
    else:
        res = _run_git(repo, ["diff", "--unified=0", "--no-color", base, "--"])
        if res.returncode == 0:
            diff_text = res.stdout
        else:
            diff_text = ""
            findings.append(
                Finding(
                    check="zero_ai_attribution",
                    severity="error",
                    code="git_diff_failed",
                    message=f"failed to compute git diff {base}: {res.stderr.strip()}",
                )
            )
    added_lines = parse_unified_diff_added_lines(diff_text)
    details["diff_added_lines_scanned"] = len(added_lines)
    for rel_path, line_no, text in added_lines:
        for finding in scan_text_for_attribution(text, rel_path):
            # Rewrite line number to real file line number.
            finding.location = f"{rel_path}:{line_no}"
            findings.append(finding)

    # 4. Optional PR body file
    if pr_body_path is not None:
        details["pr_body"] = str(pr_body_path)
        if not pr_body_path.is_file():
            findings.append(
                Finding(
                    check="zero_ai_attribution",
                    severity="error",
                    code="pr_body_missing",
                    message=f"PR body file not found: {pr_body_path}",
                    location=str(pr_body_path),
                )
            )
        else:
            body_text = pr_body_path.read_text(encoding="utf-8", errors="replace")
            findings.extend(scan_text_for_attribution(body_text, str(pr_body_path)))

    passed = not any(f.severity == "error" for f in findings)
    return CheckResult(name="zero_ai_attribution", passed=passed, findings=findings, details=details)


# ---------------------------------------------------------------------------
# 2. MPL-2.0 vs GPL-3.0-only License Firewall
# ---------------------------------------------------------------------------


def _default_enabled_deps(features: dict[str, Any]) -> set[str]:
    """Resolve optional dependency names enabled directly or transitively by [features].default."""
    enabled_deps: set[str] = set()
    visited_feats: set[str] = set()
    queue: deque[str] = deque()

    default_list = features.get("default")
    if isinstance(default_list, list):
        for item in default_list:
            if isinstance(item, str):
                queue.append(item)

    while queue:
        token = queue.popleft()
        if token in visited_feats:
            continue
        visited_feats.add(token)
        if token.startswith("dep:"):
            enabled_deps.add(token[4:])
            continue
        if "/" in token:
            dep_part = token.split("/", 1)[0]
            if dep_part.endswith("?"):
                # Weak dependency feature does not enable the optional dep by itself.
                continue
            enabled_deps.add(dep_part)
            continue
        if token in features:
            sub = features[token]
            if isinstance(sub, list):
                for item in sub:
                    if isinstance(item, str):
                        queue.append(item)
        else:
            # Bare feature name can enable an identically named optional dependency.
            enabled_deps.add(token)
    return enabled_deps


def _extract_crate_deps(
    manifest: dict[str, Any],
    workspace_deps: dict[str, Any] | None = None,
) -> list[tuple[str, str, str, bool]]:
    """Return list of (section, dep_key, target_pkg_name, optional)."""
    results: list[tuple[str, str, str, bool]] = []
    ws_deps = workspace_deps or {}

    def collect_table(section_name: str, table: Any) -> None:
        if not isinstance(table, dict):
            return
        for dep_key, spec in table.items():
            if isinstance(spec, dict):
                ws_spec = ws_deps.get(dep_key) if spec.get("workspace") else None
                if isinstance(ws_spec, dict):
                    pkg = str(spec.get("package") or ws_spec.get("package") or dep_key)
                else:
                    pkg = str(spec.get("package", dep_key))
                opt = bool(spec.get("optional", False))
            else:
                pkg = str(dep_key)
                opt = False
            results.append((section_name, str(dep_key), pkg, opt))

    for sec in ("dependencies", "build-dependencies", "dev-dependencies"):
        collect_table(sec, manifest.get(sec))

    targets = manifest.get("target")
    if isinstance(targets, dict):
        for cfg_name, cfg_table in targets.items():
            if not isinstance(cfg_table, dict):
                continue
            for sec in ("dependencies", "build-dependencies", "dev-dependencies"):
                collect_table(f"target.{cfg_name}.{sec}", cfg_table.get(sec))

    return results


def check_license_firewall(
    repo: Path,
    *,
    strict_optional_gpl: bool = False,
    use_toml_fallback: bool = False,
) -> CheckResult:
    findings: list[Finding] = []
    crates_dir = repo / "crates"
    if not crates_dir.is_dir():
        findings.append(
            Finding(
                check="license_firewall",
                severity="error",
                code="crates_dir_missing",
                message=f"crates directory not found: {crates_dir}",
                location=str(crates_dir),
            )
        )
        return CheckResult(name="license_firewall", passed=False, findings=findings)

    workspace_license = ""
    workspace_deps: dict[str, Any] = {}
    root_toml = repo / "Cargo.toml"
    if root_toml.is_file():
        try:
            root_data = load_toml_file(root_toml, use_fallback=use_toml_fallback)
            ws = root_data.get("workspace")
            if isinstance(ws, dict):
                ws_pkg = ws.get("package")
                if isinstance(ws_pkg, dict) and isinstance(ws_pkg.get("license"), str):
                    workspace_license = ws_pkg["license"]
                ws_d = ws.get("dependencies")
                if isinstance(ws_d, dict):
                    workspace_deps = ws_d
        except Exception as exc:
            findings.append(
                Finding(
                    check="license_firewall",
                    severity="error",
                    code="toml_parse_error",
                    message=f"failed to parse workspace root {root_toml}: {exc}",
                    location=str(root_toml),
                )
            )

    manifests: dict[str, tuple[Path, dict[str, Any], str]] = {}
    for cargo_path in sorted(crates_dir.glob("*/Cargo.toml")):
        try:
            data = load_toml_file(cargo_path, use_fallback=use_toml_fallback)
        except Exception as exc:
            findings.append(
                Finding(
                    check="license_firewall",
                    severity="error",
                    code="toml_parse_error",
                    message=f"failed to parse {cargo_path}: {exc}",
                    location=str(cargo_path),
                )
            )
            continue
        pkg = data.get("package")
        if not isinstance(pkg, dict) or not isinstance(pkg.get("name"), str):
            continue
        name = pkg["name"]
        lic_val = pkg.get("license", "")
        if isinstance(lic_val, dict) and lic_val.get("workspace"):
            lic = workspace_license
        else:
            lic = str(lic_val)
        manifests[name] = (cargo_path, data, lic)

    discovered_gpl = {n for n, (_, _, lic) in manifests.items() if "GPL" in lic.upper()}
    discovered_mpl = {
        n
        for n, (_, _, lic) in manifests.items()
        if "MPL-2.0" in lic.upper() and "GPL" not in lic.upper()
    }
    # Fail-closed classification: any crate in ALLOWED_GPL_CRATES or declaring GPL
    # is a GPL target; ALL workspace crates declaring MPL-2.0 or not explicitly
    # allowlisted in ALLOWED_GPL_CRATES are protected by the MPL -> GPL firewall.
    gpl_crates = set(ALLOWED_GPL_CRATES) | discovered_gpl
    non_allowlisted_crates = {
        n
        for n, (_, _, lic) in manifests.items()
        if n not in ALLOWED_GPL_CRATES and "GPL" not in lic.upper()
    }
    mpl_crates = (
        (set(CORE_MPL_RUNTIME_CRATES) - set(ALLOWED_GPL_CRATES))
        | discovered_mpl
        | non_allowlisted_crates
    )

    # Fail-closed license drift check across ALL workspace crates: any crate not
    # explicitly listed in ALLOWED_GPL_CRATES must never declare a GPL license.
    for crate_name, (path, _, lic) in sorted(manifests.items()):
        if "GPL" in lic.upper() and crate_name not in ALLOWED_GPL_CRATES:
            findings.append(
                Finding(
                    check="license_firewall",
                    severity="error",
                    code="runtime_license_drift",
                    message=(
                        f"non-allowlisted workspace crate '{crate_name}' declares GPL license "
                        f"({lic!r})"
                    ),
                    location=str(path),
                )
            )

    # Build active dependency adjacency list for transitive checking & check direct edges.
    active_graph: dict[str, list[tuple[str, str]]] = {}
    for crate_name, (path, data, _lic) in sorted(manifests.items()):
        features = data.get("features")
        default_enabled = _default_enabled_deps(features) if isinstance(features, dict) else set()
        deps = _extract_crate_deps(data, workspace_deps)
        active_edges: list[tuple[str, str]] = []

        is_mpl = crate_name in mpl_crates

        for section, dep_key, target_pkg, is_optional in deps:
            is_dev = section.endswith("dev-dependencies")
            enabled_by_default = (not is_optional) or (dep_key in default_enabled)
            if not is_dev and enabled_by_default:
                active_edges.append((target_pkg, section))

            if not is_mpl or target_pkg not in gpl_crates:
                continue

            is_allowed_opt_in = (
                is_optional
                and not enabled_by_default
                and not is_dev
                and not section.endswith("build-dependencies")
                and not strict_optional_gpl
                and (crate_name, target_pkg) in ALLOWED_OPTIONAL_GPL_EDGES
            )
            if not is_allowed_opt_in:
                findings.append(
                    Finding(
                        check="license_firewall",
                        severity="error",
                        code="mpl_depends_on_gpl",
                        message=(
                            f"MPL-2.0 crate '{crate_name}' depends on GPL-3.0-only crate "
                            f"'{target_pkg}' in [{section}] (optional={is_optional})"
                        ),
                        location=str(path),
                    )
                )
            else:
                findings.append(
                    Finding(
                        check="license_firewall",
                        severity="warning",
                        code="optional_gpl_opt_in",
                        message=(
                            f"allowlisted MPL-2.0 crate '{crate_name}' has off-by-default optional "
                            f"dependency on GPL-3.0-only crate '{target_pkg}' in [{section}]"
                        ),
                        location=str(path),
                    )
                )

        active_graph[crate_name] = active_edges

    # Transitive check: ensure no MPL crate transitively pulls a GPL crate through another MPL crate.
    for crate_name in sorted(mpl_crates):
        if crate_name not in manifests:
            continue
        path = manifests[crate_name][0]
        visited = {crate_name}
        queue: deque[list[str]] = deque([[crate_name]])
        while queue:
            chain = queue.popleft()
            node = chain[-1]
            for nxt, _sec in active_graph.get(node, ()):
                if nxt in visited:
                    continue
                new_chain = [*chain, nxt]
                if nxt in gpl_crates:
                    if len(new_chain) > 2:
                        findings.append(
                            Finding(
                                check="license_firewall",
                                severity="error",
                                code="mpl_transitive_gpl",
                                message=(
                                    f"MPL-2.0 crate '{crate_name}' transitively depends on "
                                    f"GPL-3.0-only crate '{nxt}' via {' -> '.join(new_chain)}"
                                ),
                                location=str(path),
                            )
                        )
                    continue
                visited.add(nxt)
                queue.append(new_chain)

    passed = not any(f.severity == "error" for f in findings)
    return CheckResult(
        name="license_firewall",
        passed=passed,
        findings=findings,
        details={
            "manifests_scanned": len(manifests),
            "mpl_crates_count": len([c for c in mpl_crates if c in manifests]),
            "gpl_crates_count": len([c for c in gpl_crates if c in manifests]),
            "parser": "fallback" if (use_toml_fallback or tomllib is None) else "tomllib",
        },
    )


# ---------------------------------------------------------------------------
# 3. Production Rust Diff Hygiene
# ---------------------------------------------------------------------------

_FORBIDDEN_MACRO_RE = re.compile(r"\b(todo|unimplemented|dbg)!\s*\(")
_RAW_GLTF_RE = re.compile(
    r"\b(?:(?:Glb|Gltf)::from_slice(?:_without_validation)?|Gltf::open)\s*\("
)
_UNSAFE_BLOCK_RE = re.compile(r"\bunsafe\s*\{")
_UNSAFE_FN_RE = re.compile(
    r"\bunsafe\s+(?:(?:async|const)\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?fn\b"
)
_SAFETY_COMMENT_RE = re.compile(r"//\s*SAFETY\s*:", re.IGNORECASE)
_STRICT_UNWRAP_RE = re.compile(r"\.(unwrap\s*\(\s*\)|expect\s*\()")
_CFG_TEST_ATTR_RE = re.compile(r"#\[\s*cfg\s*\([^)]*\btest\b[^)]*\)\s*\]")
_TEST_ATTR_RE = re.compile(r"#\[\s*(?:[A-Za-z0-9_]+::)*test(?:\s*\([^)]*\))?\s*\]")
_FN_DEF_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\b")


def _is_test_rust_path(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    if "tests" in parts or "benches" in parts:
        return True
    name = Path(rel_path).name
    return name == "tests.rs" or name.endswith("_test.rs") or name.endswith("_tests.rs")


def _strip_rust_comments_and_strings(
    line: str,
    block_comment_depth: int = 0,
) -> tuple[str, int]:
    """Strip Rust comments and string/char literal bodies while preserving code tokens.

    Tracks nested `/* ... */` block-comment depth across lines matching Rust's lexer.
    """
    depth = int(block_comment_depth)
    out: list[str] = []
    i = 0
    n = len(line)
    in_str = False
    escaped = False
    while i < n:
        if depth > 0:
            if line[i : i + 2] == "/*":
                depth += 1
                i += 2
            elif line[i : i + 2] == "*/":
                depth -= 1
                i += 2
            else:
                i += 1
            continue
        if in_str:
            if escaped:
                escaped = False
            elif line[i] == "\\":
                escaped = True
            elif line[i] == '"':
                in_str = False
                out.append('"')
            i += 1
            continue
        if line[i : i + 2] == "//":
            break
        if line[i : i + 2] == "/*":
            depth += 1
            i += 2
            continue
        if line[i] == "'":
            if i + 2 < n and line[i + 1] != "\\" and line[i + 2] == "'":
                out.append("''")
                i += 3
                continue
            if i + 3 < n and line[i + 1] == "\\" and line[i + 3] == "'":
                out.append("''")
                i += 4
                continue
        if line[i] == '"':
            in_str = True
            out.append('"')
            i += 1
            continue
        # Handle raw string literals r#"..."# on single lines.
        if line[i] == "r" and (i == 0 or not (line[i - 1].isalnum() or line[i - 1] == "_")):
            j = i + 1
            hashes = 0
            while j < n and line[j] == "#":
                hashes += 1
                j += 1
            if j < n and line[j] == '"':
                end_tok = '"' + ("#" * hashes)
                end_pos = line.find(end_tok, j + 1)
                out.append('""')
                if end_pos == -1:
                    break
                i = end_pos + len(end_tok)
                continue
        out.append(line[i])
        i += 1
    return "".join(out), depth


def _analyze_rust_source(
    source: str,
) -> tuple[set[int], dict[int, str], list[str], list[str]]:
    """Return (test_line_numbers, line_to_enclosing_fn_name, raw_lines, sanitized_lines)."""
    raw_lines = source.splitlines()
    sanitized_lines: list[str] = []
    test_lines: set[int] = set()
    enclosing_fn: dict[int, str] = {}

    block_comment_depth = 0
    brace_depth = 0
    pending_test_attr = False
    test_block_depth: int | None = None

    fn_stack: list[tuple[str, int]] = []
    pending_fn_name: str | None = None

    for idx, raw in enumerate(raw_lines, start=1):
        code, block_comment_depth = _strip_rust_comments_and_strings(raw, block_comment_depth)
        sanitized_lines.append(code)
        stripped = code.strip()

        if _CFG_TEST_ATTR_RE.search(code) or _TEST_ATTR_RE.search(code):
            pending_test_attr = True

        fm = _FN_DEF_RE.search(code)
        if fm:
            pending_fn_name = fm.group(1)

        if test_block_depth is not None:
            test_lines.add(idx)
        elif pending_test_attr:
            test_lines.add(idx)

        if fn_stack:
            enclosing_fn[idx] = fn_stack[-1][0]
        elif pending_fn_name:
            enclosing_fn[idx] = pending_fn_name

        # Walk braces on stripped code.
        for ch in code:
            if ch == "{":
                brace_depth += 1
                if pending_test_attr and test_block_depth is None:
                    test_block_depth = brace_depth
                    pending_test_attr = False
                if pending_fn_name is not None:
                    fn_stack.append((pending_fn_name, brace_depth))
                    enclosing_fn[idx] = pending_fn_name
                    pending_fn_name = None
            elif ch == "}":
                if test_block_depth is not None and brace_depth == test_block_depth:
                    test_block_depth = None
                if fn_stack and brace_depth == fn_stack[-1][1]:
                    fn_stack.pop()
                brace_depth = max(0, brace_depth - 1)
            elif ch == ";":
                if pending_test_attr and test_block_depth is None and not stripped.startswith("#["):
                    # Single-statement item like `#[cfg(test)] mod tests;`
                    pending_test_attr = False
                if pending_fn_name is not None:
                    # Trait/extern method declaration without body.
                    pending_fn_name = None

    return test_lines, enclosing_fn, raw_lines, sanitized_lines


def _has_adjacent_safety_comment(raw_lines: list[str], line_no: int) -> bool:
    """Check same line, contiguous comment/attribute lines above, or first line inside block."""
    idx = line_no - 1
    if 0 <= idx < len(raw_lines):
        if _SAFETY_COMMENT_RE.search(raw_lines[idx]):
            return True
    # Scan upward through contiguous comments/attributes (up to 12 lines).
    cur = idx - 1
    steps = 0
    while cur >= 0 and steps < 12:
        s = raw_lines[cur].strip()
        if not s:
            break
        if _SAFETY_COMMENT_RE.search(s):
            return True
        if s.startswith("//") or s.startswith("#[") or s.startswith("/*") or s.startswith("*"):
            cur -= 1
            steps += 1
            continue
        break
    # Also allow `// SAFETY:` on the immediately following line inside `unsafe {`.
    if idx + 1 < len(raw_lines):
        nxt = raw_lines[idx + 1].strip()
        if nxt.startswith("//") and _SAFETY_COMMENT_RE.search(nxt):
            return True
    return False


def check_rust_diff_hygiene(
    repo: Path,
    base: str,
    *,
    strict_unwrap: bool = False,
    diff_override: str | None = None,
    file_contents_override: dict[str, str] | None = None,
) -> CheckResult:
    findings: list[Finding] = []
    if diff_override is not None:
        diff_text = diff_override
    else:
        res = _run_git(repo, ["diff", "--unified=0", "--no-color", base, "--", "*.rs"])
        if res.returncode != 0:
            findings.append(
                Finding(
                    check="rust_diff_hygiene",
                    severity="error",
                    code="git_diff_failed",
                    message=f"failed to compute rust git diff {base}: {res.stderr.strip()}",
                )
            )
            return CheckResult(name="rust_diff_hygiene", passed=False, findings=findings)
        diff_text = res.stdout

    added_lines = parse_unified_diff_added_lines(diff_text)
    by_file: dict[str, list[tuple[int, str]]] = {}
    for rel_path, line_no, text in added_lines:
        if not rel_path.endswith(".rs"):
            continue
        if _is_test_rust_path(rel_path):
            continue
        by_file.setdefault(rel_path, []).append((line_no, text))

    prod_lines_checked = 0
    for rel_path, entries in sorted(by_file.items()):
        source: str | None = None
        if file_contents_override is not None and rel_path in file_contents_override:
            source = file_contents_override[rel_path]
        else:
            disk_path = repo / rel_path
            if disk_path.is_file():
                source = disk_path.read_text(encoding="utf-8", errors="replace")

        if source is not None:
            test_lines, enclosing_fn, raw_lines, sanitized_lines = _analyze_rust_source(source)
        else:
            test_lines, enclosing_fn, raw_lines, sanitized_lines = set(), {}, [], []

        for line_no, text in entries:
            if line_no in test_lines:
                continue
            prod_lines_checked += 1
            if 1 <= line_no <= len(sanitized_lines):
                code = sanitized_lines[line_no - 1]
            else:
                code, _ = _strip_rust_comments_and_strings(text, 0)
            loc = f"{rel_path}:{line_no}"

            mm = _FORBIDDEN_MACRO_RE.search(code)
            if mm:
                findings.append(
                    Finding(
                        check="rust_diff_hygiene",
                        severity="error",
                        code="forbidden_macro",
                        message=f"forbidden production macro `{mm.group(1)}!(` added",
                        location=loc,
                    )
                )

            gm = _RAW_GLTF_RE.search(code)
            if gm:
                fn_name = enclosing_fn.get(line_no, "")
                if "checked" not in fn_name.lower():
                    findings.append(
                        Finding(
                            check="rust_diff_hygiene",
                            severity="error",
                            code="raw_gltf_from_slice",
                            message=(
                                f"raw `{gm.group(0).rstrip('(')}` regression outside checked "
                                "wrapper; use `parse_glb_from_slice_checked` / "
                                "`parse_gltf_from_slice_checked` (#1424)"
                            ),
                            location=loc,
                        )
                    )

            if _UNSAFE_BLOCK_RE.search(code) or _UNSAFE_FN_RE.search(code):
                has_safety = (
                    _has_adjacent_safety_comment(raw_lines, line_no)
                    if raw_lines
                    else bool(_SAFETY_COMMENT_RE.search(text))
                )
                if not has_safety:
                    findings.append(
                        Finding(
                            check="rust_diff_hygiene",
                            severity="error",
                            code="unsafe_missing_safety_comment",
                            message="added `unsafe` block/fn without adjacent `// SAFETY:` comment",
                            location=loc,
                        )
                    )

            if strict_unwrap:
                um = _STRICT_UNWRAP_RE.search(code)
                if um:
                    findings.append(
                        Finding(
                            check="rust_diff_hygiene",
                            severity="error",
                            code="strict_unwrap",
                            message=f"added `.{um.group(1)}` in non-test production code",
                            location=loc,
                        )
                    )

    passed = not any(f.severity == "error" for f in findings)
    return CheckResult(
        name="rust_diff_hygiene",
        passed=passed,
        findings=findings,
        details={
            "files_scanned": len(by_file),
            "production_lines_scanned": prod_lines_checked,
            "strict_unwrap": strict_unwrap,
        },
    )


# ---------------------------------------------------------------------------
# 4. Mac / Fleet Resource Guard & Canonical #957 lockf Wrapper
# ---------------------------------------------------------------------------

_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def format_lockf_command(slug: str) -> str:
    if not _SLUG_RE.match(slug):
        raise ValueError(
            f"invalid lockf slug {slug!r}; expected 1-64 chars matching [A-Za-z0-9][A-Za-z0-9._-]*"
        )
    return (
        "lockf -k -t 7200 /tmp/foreplay_cargo.lock env "
        f"CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=/tmp/target-{slug}"
    )


def check_host_resources(
    *,
    tmp_dir: Path = Path("/tmp"),
    min_free_gib: float = 45.0,
    fail_on_leftovers: bool = False,
    current_repo: Path | None = None,
    free_bytes_override: int | None = None,
) -> CheckResult:
    """Check free disk space and leftover /tmp worktree/target dirs.

    Note: `scripts/merge_gate.py:_handle_disk_check` implements a standalone
    `disk-check` CLI command with its own JSON schema; keep the default
    threshold and GiB semantics aligned when updating either check.
    """
    findings: list[Finding] = []
    usage_target = tmp_dir if tmp_dir.exists() else Path("/")
    usage = shutil.disk_usage(usage_target)
    free_bytes = usage.free if free_bytes_override is None else free_bytes_override
    free_gib = free_bytes / (1024**3)
    total_gib = usage.total / (1024**3)

    if free_gib < min_free_gib:
        findings.append(
            Finding(
                check="host_resources",
                severity="error",
                code="low_free_disk",
                message=(
                    f"free disk space {free_gib:.2f} GiB is below threshold "
                    f"{min_free_gib:.2f} GiB on {usage_target}"
                ),
                location=str(usage_target),
            )
        )

    leftover_worktrees: list[str] = []
    leftover_targets: list[str] = []
    current_resolved = current_repo.resolve() if current_repo is not None else None
    if tmp_dir.is_dir():
        try:
            entries = sorted(tmp_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            entries = []
        for entry in entries:
            name = entry.name
            if name.startswith("wt-"):
                if current_resolved is not None and entry.resolve() == current_resolved:
                    continue
                leftover_worktrees.append(str(entry))
            elif name.startswith("target-"):
                leftover_targets.append(str(entry))

    leftover_severity = "error" if fail_on_leftovers else "warning"
    if leftover_worktrees:
        findings.append(
            Finding(
                check="host_resources",
                severity=leftover_severity,
                code="leftover_worktrees",
                message=(
                    f"detected {len(leftover_worktrees)} leftover /tmp/wt-* directories: "
                    + ", ".join(Path(p).name for p in leftover_worktrees[:8])
                    + (" ..." if len(leftover_worktrees) > 8 else "")
                ),
                location=str(tmp_dir),
            )
        )
    if leftover_targets:
        findings.append(
            Finding(
                check="host_resources",
                severity=leftover_severity,
                code="leftover_targets",
                message=(
                    f"detected {len(leftover_targets)} leftover /tmp/target-* directories: "
                    + ", ".join(Path(p).name for p in leftover_targets[:8])
                    + (" ..." if len(leftover_targets) > 8 else "")
                ),
                location=str(tmp_dir),
            )
        )

    passed = not any(f.severity == "error" for f in findings)
    return CheckResult(
        name="host_resources",
        passed=passed,
        findings=findings,
        details={
            "tmp_dir": str(tmp_dir),
            "free_gib": round(free_gib, 2),
            "total_gib": round(total_gib, 2),
            "min_free_gib": min_free_gib,
            "leftover_worktrees": leftover_worktrees,
            "leftover_targets": leftover_targets,
        },
    )


# ---------------------------------------------------------------------------
# 5. Cross-Repo Wire Parity Validator
# ---------------------------------------------------------------------------


class _ByteCursor:
    def __init__(self, data: memoryview) -> None:
        self.data = data
        self.pos = 0

    @property
    def remaining(self) -> int:
        return len(self.data) - self.pos

    def take(self, n: int, label: str = "bytes") -> memoryview:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError(
                f"truncated while reading {label}: need {n} B, have {self.remaining} B"
            )
        chunk = self.data[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def take_u8(self, label: str = "u8") -> int:
        return self.take(1, label)[0]

    def take_u32(self, label: str = "u32") -> int:
        return struct.unpack("<I", self.take(4, label))[0]

    def take_f32(self, label: str = "f32") -> float:
        val = struct.unpack("<f", self.take(4, label))[0]
        if not math.isfinite(val):
            raise ValueError(f"non-finite f32 in {label}: {val}")
        return val

    def take_f32_array(self, count: int, label: str) -> array:
        raw = self.take(count * 4, label)
        arr = array("f")
        arr.frombytes(raw)
        if sys.byteorder != "little":  # pragma: no cover - big-endian hosts only
            arr.byteswap()
        if count > 0 and not math.isfinite(sum(arr)):
            for i, v in enumerate(arr):
                if not math.isfinite(v):
                    raise ValueError(f"non-finite f32 in {label}[{i}]: {v}")
        return arr

    def take_payload_floats(self, count: int, is_f16: bool, label: str) -> None:
        if not is_f16:
            self.take_f32_array(count, label)
            return
        raw = self.take(count * 2, label)
        if count == 0:
            return
        vals = struct.unpack(f"<{count}e", raw)
        if not math.isfinite(sum(vals)):
            for i, v in enumerate(vals):
                if not math.isfinite(v):
                    raise ValueError(f"non-finite f16 in {label}[{i}]: {v}")


def _validate_metadata_phase_contact_aux(meta_str: str) -> None:
    try:
        parsed = json.loads(meta_str)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid metadata_json: {exc}") from exc
    if not isinstance(parsed, dict) or parsed.get("phase_contact_aux") is not True:
        raise ValueError("metadata_json missing top-level `phase_contact_aux: true`")


def _validate_fpcspl48(view: memoryview) -> dict[str, Any]:
    if len(view) < FPCSPL48_HEADER_LEN:
        raise ValueError(f"truncated FPCSPL48 header: {len(view)} < {FPCSPL48_HEADER_LEN}")
    magic, version, count = struct.unpack("<8sII", view[:FPCSPL48_HEADER_LEN])
    if magic != FPCSPL48_MAGIC:
        raise ValueError(f"bad FPCSPL48 magic: {magic!r}")
    if version != FPCSPL48_VERSION:
        raise ValueError(f"unsupported FPCSPL48 version {version} (expected {FPCSPL48_VERSION})")
    if count == 0:
        raise ValueError("FPCSPL48 record count must be > 0")
    expected_len = FPCSPL48_HEADER_LEN + count * FPCSPL48_RECORD_LEN
    if len(view) != expected_len:
        raise ValueError(
            f"FPCSPL48 exact size mismatch: expected {expected_len} B for {count} splats, got {len(view)} B"
        )
    # Validate finiteness of pos_xyz (3x f32), scale_opacity_fp16 (4x f16),
    # albedo_rg11b10_wet (u32), and emissive_rg11b10 (u32) on every 48-byte splat.
    splat_struct = struct.Struct("<fffIHHHHIIIIII")
    for idx, rec in enumerate(splat_struct.iter_unpack(view[FPCSPL48_HEADER_LEN:])):
        px, py, pz, _rot, s0, s1, s2, s3, albedo, _norm, _pbr, _cluster, emissive, _flags = rec
        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            raise ValueError(f"non-finite pos_xyz in FPCSPL48 splat {idx}")
        if (
            (s0 & 0x7C00) == 0x7C00
            or (s1 & 0x7C00) == 0x7C00
            or (s2 & 0x7C00) == 0x7C00
            or (s3 & 0x7C00) == 0x7C00
        ):
            raise ValueError(f"non-finite f16 scale/opacity in FPCSPL48 splat {idx}")
        for label, w in (("albedo_rg11b10_wet", albedo), ("emissive_rg11b10", emissive)):
            if (w & 0x7C0) == 0x7C0 or ((w >> 11) & 0x7C0) == 0x7C0 or ((w >> 22) & 0x3E0) == 0x3E0:
                raise ValueError(f"non-finite {label} in FPCSPL48 splat {idx}")
    return {"format": "FPCSPL48", "version": version, "splat_count": count, "bytes": len(view)}


def _validate_fpxr6801(view: memoryview) -> dict[str, Any]:
    if len(view) < FPXR6801_HEADER_LEN:
        raise ValueError(f"truncated FPXR6801 header: {len(view)} < {FPXR6801_HEADER_LEN}")
    magic, frame_count, channel_count, fps, flags = struct.unpack(
        "<8sIIfI", view[:FPXR6801_HEADER_LEN]
    )
    if magic != FPXR6801_MAGIC:
        raise ValueError(f"bad FPXR6801 magic: {magic!r}")
    if channel_count != FPXR6801_CHANNELS:
        raise ValueError(
            f"invalid FPXR6801 channel_count {channel_count} (expected {FPXR6801_CHANNELS})"
        )
    if frame_count == 0:
        raise ValueError("FPXR6801 frame_count must be > 0")
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"invalid FPXR6801 fps: {fps}")
    if (flags & ~FPXR6801_KNOWN_FLAGS) != 0:
        raise ValueError(f"unknown FPXR6801 header flags: 0x{flags:08x}")
    expected_len = FPXR6801_HEADER_LEN + frame_count * FPXR6801_FRAME_BYTES
    if len(view) != expected_len:
        raise ValueError(
            f"FPXR6801 exact size mismatch: expected {expected_len} B, got {len(view)} B"
        )
    cur = _ByteCursor(view[FPXR6801_HEADER_LEN:])
    weights = cur.take_f32_array(frame_count * FPXR6801_CHANNELS, "fpxr6801.weights")
    if min(weights) < 0.0 or max(weights) > 1.0:
        for i, w in enumerate(weights):
            if w < 0.0 or w > 1.0:
                raise ValueError(
                    f"FPXR6801 weight out of [0, 1] at frame {i // FPXR6801_CHANNELS} "
                    f"channel {i % FPXR6801_CHANNELS}: {w}"
                )
    return {
        "format": "FPXR6801",
        "frame_count": frame_count,
        "channel_count": channel_count,
        "fps": fps,
        "flags": flags,
        "bytes": len(view),
    }


def _validate_fpinst_mlp(magic: bytes, view: memoryview) -> dict[str, Any]:
    expected_in, is_f16, enforce_cache_cap, max_dim = FPINST_MLP_SPECS[magic]
    fmt_name = magic.decode("ascii")
    cur = _ByteCursor(view[8:])

    version = cur.take_u32("version")
    if version != FPINST04_VERSION:
        raise ValueError(f"unsupported {fmt_name} version {version} (expected {FPINST04_VERSION})")

    flags = cur.take_u32("flags")
    if (flags & ~FPINST04_KNOWN_FLAGS) != 0:
        raise ValueError(f"unsupported {fmt_name} flags 0x{flags:x}")
    if (flags & FLAG_PHASE_CONTACT_AUX) == 0:
        raise ValueError(f"{fmt_name} missing FLAG_PHASE_CONTACT_AUX (bit 1)")
    if is_f16 and (flags & FLAG_F16_PAYLOAD) == 0:
        raise ValueError(f"{fmt_name} missing FLAG_F16_PAYLOAD (bit 2)")

    has_adapters = bool(flags & FLAG_HAS_ADAPTERS)
    has_row_i8_stats = (not is_f16) and bool(flags & FLAG_HAS_ROW_I8_STATS)

    n_layers = cur.take_u32("n_layers")
    if not (2 <= n_layers <= FPINST04_MAX_LAYERS):
        raise ValueError(f"invalid {fmt_name} n_layers {n_layers}")
    sizes = [cur.take_u32(f"sizes[{i}]") for i in range(n_layers)]
    for d in sizes:
        if d == 0 or d > max_dim or _pad_lane(d) > max_dim:
            raise ValueError(f"invalid {fmt_name} layer dimension {d}")
    if sizes[0] != expected_in:
        raise ValueError(f"invalid {fmt_name} input_dim {sizes[0]} (expected {expected_in})")
    if sizes[-1] != FPINST04_FUSED_OUT:
        raise ValueError(
            f"invalid {fmt_name} output_dim {sizes[-1]} (expected {FPINST04_FUSED_OUT})"
        )
    if enforce_cache_cap:
        hidden_cache = sum(_pad_lane(h) for h in sizes[1:-1])
        if hidden_cache > STYLE_CACHE_CAP:
            raise ValueError(
                f"{fmt_name} hidden cache width {hidden_cache} exceeds STYLE_CACHE_CAP ({STYLE_CACHE_CAP})"
            )

    pose_out = cur.take_u32("pose_out")
    aux_out = cur.take_u32("aux_out")
    tile_pad_out = cur.take_u32("tile_pad_out")
    if pose_out != FPINST04_POSE_OUT or aux_out != FPINST04_AUX_OUT:
        raise ValueError(
            f"invalid {fmt_name} head contract: pose_out={pose_out}, aux_out={aux_out}"
        )
    if tile_pad_out < FPINST04_FUSED_OUT or (tile_pad_out % FPINST04_TILE_ALIGN) != 0:
        raise ValueError(f"invalid {fmt_name} tile_pad_out {tile_pad_out}")

    sources_len = cur.take_u32("sources_len")
    if sources_len > MAX_SOURCES_BYTES:
        raise ValueError(f"invalid {fmt_name} sources_len {sources_len}")
    try:
        bytes(cur.take(sources_len, "sources")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in {fmt_name} sources") from exc

    meta_len = cur.take_u32("meta_len")
    if meta_len > MAX_METADATA_BYTES:
        raise ValueError(f"invalid {fmt_name} meta_len {meta_len}")
    try:
        meta_str = bytes(cur.take(meta_len, "metadata_json")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in {fmt_name} metadata_json") from exc
    _validate_metadata_phase_contact_aux(meta_str)

    # mean/scale remain f32 even in FPINST*H payloads.
    cur.take_f32_array(sizes[0], f"{fmt_name}.mean")
    cur.take_f32_array(sizes[0], f"{fmt_name}.scale")

    weight_bias_elems = sum(lo * li + lo for li, lo in zip(sizes, sizes[1:]))
    cur.take_payload_floats(weight_bias_elems, is_f16, f"{fmt_name}.weights_biases")

    if has_adapters:
        rank = cur.take_u32("adapter_rank")
        style_dim = cur.take_u32("style_dim")
        if rank != STYLE_RANK or style_dim != STYLE_DIM:
            raise ValueError(
                f"invalid {fmt_name} adapter header: rank={rank}, style_dim={style_dim}"
            )
        ad_elems = sum(STYLE_RANK * STYLE_DIM + 2 * STYLE_RANK * h for h in sizes[1:-1])
        cur.take_payload_floats(ad_elems, is_f16, f"{fmt_name}.adapters")

    if has_row_i8_stats:
        num_stat_layers = cur.take_u32("num_stat_layers")
        if num_stat_layers != len(sizes) - 1:
            raise ValueError(
                f"invalid {fmt_name} row_i8_stats layer count {num_stat_layers} (expected {len(sizes) - 1})"
            )
        for layer_idx, expected_lo in enumerate(sizes[1:]):
            lo = cur.take_u32(f"row_i8_stats[{layer_idx}].lo")
            if lo != expected_lo:
                raise ValueError(
                    f"invalid {fmt_name} row_i8_stats[{layer_idx}] lo={lo} (expected {expected_lo})"
                )
            scales = cur.take_f32_array(lo, f"{fmt_name}.row_i8_scales[{layer_idx}]")
            clips = cur.take_f32_array(lo, f"{fmt_name}.row_i8_clips[{layer_idx}]")
            if min(scales) <= 0.0 or min(clips) <= 0.0:
                raise ValueError(f"non-positive value in {fmt_name} row_i8_stats[{layer_idx}]")

    if cur.remaining != 0:
        raise ValueError(f"unexpected {cur.remaining} trailing bytes in {fmt_name}")

    return {
        "format": fmt_name,
        "version": version,
        "flags": flags,
        "sizes": sizes,
        "is_f16": is_f16,
        "has_adapters": has_adapters,
        "has_row_i8_stats": has_row_i8_stats,
        "tile_pad_out": tile_pad_out,
        "bytes": len(view),
    }


def _validate_fpinst09(magic: bytes, view: memoryview) -> dict[str, Any]:
    is_f16 = magic == b"FPINST9H"
    fmt_name = magic.decode("ascii")
    cur = _ByteCursor(view[8:])

    version = cur.take_u32("version")
    if version != 1:
        raise ValueError(f"unsupported {fmt_name} version {version} (expected 1)")

    flags = cur.take_u32("flags")
    if (flags & ~FPINST09_KNOWN_FLAGS) != 0:
        raise ValueError(f"unsupported {fmt_name} flags 0x{flags:x}")
    if (flags & FLAG_PHASE_CONTACT_AUX) == 0:
        raise ValueError(f"{fmt_name} missing FLAG_PHASE_CONTACT_AUX")
    if (flags & FLAG_HAS_ADAPTERS) == 0 or (flags & FLAG_IS_GRU) == 0:
        raise ValueError(f"{fmt_name} missing required GRU/adapter flags (flags={flags})")
    if bool(flags & FLAG_F16_PAYLOAD) != is_f16:
        raise ValueError(f"{fmt_name} FLAG_F16_PAYLOAD mismatch (flags={flags}, is_f16={is_f16})")

    in_dim = cur.take_u32("in_dim")
    hidden = cur.take_u32("hidden")
    n_gru = cur.take_u32("n_gru")
    pose_out = cur.take_u32("pose_out")
    aux_out = cur.take_u32("aux_out")
    tile_pad_out = cur.take_u32("tile_pad_out")
    adapter_rank = cur.take_u32("adapter_rank")

    if not (1 <= in_dim <= MAX_GRU_IN_DIM):
        raise ValueError(f"invalid {fmt_name} in_dim {in_dim}")
    if not (1 <= hidden <= MAX_GRU_HIDDEN):
        raise ValueError(f"invalid {fmt_name} hidden {hidden}")
    if not (1 <= n_gru <= MAX_GRU_LAYERS):
        raise ValueError(f"invalid {fmt_name} n_gru {n_gru}")
    if pose_out != FPINST04_POSE_OUT or aux_out != FPINST04_AUX_OUT:
        raise ValueError(
            f"invalid {fmt_name} head contract: pose_out={pose_out}, aux_out={aux_out}"
        )
    if tile_pad_out < FPINST04_FUSED_OUT or (tile_pad_out % FPINST04_TILE_ALIGN) != 0:
        raise ValueError(f"invalid {fmt_name} tile_pad_out {tile_pad_out}")
    if adapter_rank != STYLE_RANK:
        raise ValueError(f"invalid {fmt_name} adapter_rank {adapter_rank} (expected {STYLE_RANK})")

    sources_len = cur.take_u32("sources_len")
    if sources_len > MAX_SOURCES_BYTES:
        raise ValueError(f"invalid {fmt_name} sources_len {sources_len}")
    try:
        bytes(cur.take(sources_len, "sources")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in {fmt_name} sources") from exc

    meta_len = cur.take_u32("meta_len")
    if meta_len > MAX_METADATA_BYTES:
        raise ValueError(f"invalid {fmt_name} meta_len {meta_len}")
    try:
        meta_str = bytes(cur.take(meta_len, "metadata_json")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in {fmt_name} metadata_json") from exc
    _validate_metadata_phase_contact_aux(meta_str)

    cur.take_f32_array(in_dim, f"{fmt_name}.mean")
    cur.take_f32_array(in_dim, f"{fmt_name}.scale")

    h3 = hidden * 3
    fc_in_elems = hidden * in_dim + hidden
    fc_mid_elems = hidden * hidden + hidden
    fc_out_elems = FPINST04_FUSED_OUT * hidden + FPINST04_FUSED_OUT
    per_gru_elems = 2 * h3 * hidden + 2 * h3
    per_ad_elems = adapter_rank * STYLE_DIM + 2 * adapter_rank * hidden
    total_payload_elems = (
        fc_in_elems + fc_mid_elems + fc_out_elems + n_gru * per_gru_elems + 2 * per_ad_elems
    )
    elem_bytes = 2 if is_f16 else 4
    required_bytes = total_payload_elems * elem_bytes
    if cur.remaining < required_bytes:
        raise ValueError(
            f"truncated {fmt_name} payload: need {required_bytes} B, have {cur.remaining} B"
        )
    if cur.remaining > required_bytes:
        raise ValueError(
            f"unexpected {cur.remaining - required_bytes} trailing bytes in {fmt_name}"
        )

    cur.take_payload_floats(total_payload_elems, is_f16, f"{fmt_name}.payload")
    return {
        "format": fmt_name,
        "version": version,
        "flags": flags,
        "in_dim": in_dim,
        "hidden": hidden,
        "n_gru": n_gru,
        "is_f16": is_f16,
        "tile_pad_out": tile_pad_out,
        "bytes": len(view),
    }


def _validate_fpinst10(magic: bytes, view: memoryview) -> dict[str, Any]:
    is_f16 = magic == b"FPINSTAH"
    fmt_name = magic.decode("ascii")
    cur = _ByteCursor(view[8:])

    version = cur.take_u32("version")
    if version != 1:
        raise ValueError(f"unsupported {fmt_name} version {version} (expected 1)")

    flags = cur.take_u32("flags")
    if (flags & ~FPINST10_KNOWN_FLAGS) != 0:
        raise ValueError(f"unsupported {fmt_name} flags 0x{flags:x}")
    if (flags & FLAG_PHASE_CONTACT_AUX) == 0:
        raise ValueError(f"{fmt_name} missing FLAG_PHASE_CONTACT_AUX")
    if (flags & FLAG_HAS_ADAPTERS) == 0 or (flags & FLAG_IS_DUAL) == 0:
        raise ValueError(f"{fmt_name} missing required DUAL/adapter flags (flags={flags})")
    if bool(flags & FLAG_F16_PAYLOAD) != is_f16:
        raise ValueError(f"{fmt_name} FLAG_F16_PAYLOAD mismatch (flags={flags}, is_f16={is_f16})")

    in_dim = cur.take_u32("in_dim")
    gru_h = cur.take_u32("gru_h")
    n_gru = cur.take_u32("n_gru")
    mlp_nl = cur.take_u32("mlp_nl")
    pose_out = cur.take_u32("pose_out")
    aux_out = cur.take_u32("aux_out")
    tile_pad_out = cur.take_u32("tile_pad_out")
    adapter_rank = cur.take_u32("adapter_rank")
    style_dim = cur.take_u32("style_dim")
    reserved = cur.take_u32("reserved")

    if not (1 <= in_dim <= MAX_DUAL_IN_DIM):
        raise ValueError(f"invalid {fmt_name} in_dim {in_dim}")
    if not (1 <= gru_h <= MAX_DUAL_GRU_HIDDEN):
        raise ValueError(f"invalid {fmt_name} gru_h {gru_h}")
    if not (1 <= n_gru <= MAX_DUAL_GRU_LAYERS):
        raise ValueError(f"invalid {fmt_name} n_gru {n_gru}")
    if not (2 <= mlp_nl <= MAX_DUAL_MLP_SIZES):
        raise ValueError(f"invalid {fmt_name} mlp_nl {mlp_nl}")
    if pose_out != FPINST04_POSE_OUT or aux_out != FPINST04_AUX_OUT:
        raise ValueError(
            f"invalid {fmt_name} head contract: pose_out={pose_out}, aux_out={aux_out}"
        )
    if tile_pad_out < FPINST04_FUSED_OUT or (tile_pad_out % FPINST04_TILE_ALIGN) != 0:
        raise ValueError(f"invalid {fmt_name} tile_pad_out {tile_pad_out}")
    if adapter_rank != STYLE_RANK or style_dim != STYLE_DIM:
        raise ValueError(
            f"invalid {fmt_name} adapter header: rank={adapter_rank}, style_dim={style_dim}"
        )
    if reserved != 0:
        raise ValueError(f"non-zero reserved field in {fmt_name}: {reserved}")

    mlp_sizes = [cur.take_u32(f"mlp_sizes[{i}]") for i in range(mlp_nl)]
    if mlp_sizes[0] != in_dim:
        raise ValueError(f"invalid {fmt_name} mlp_sizes[0]={mlp_sizes[0]} (expected {in_dim})")
    if mlp_sizes[-1] != pose_out:
        raise ValueError(f"invalid {fmt_name} mlp_sizes[-1]={mlp_sizes[-1]} (expected {pose_out})")
    for h in mlp_sizes[1:-1]:
        if not (1 <= h <= MAX_DUAL_MLP_HIDDEN):
            raise ValueError(f"invalid {fmt_name} mlp hidden dim {h}")

    sources_len = cur.take_u32("sources_len")
    if sources_len > MAX_SOURCES_BYTES:
        raise ValueError(f"invalid {fmt_name} sources_len {sources_len}")
    try:
        bytes(cur.take(sources_len, "sources")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in {fmt_name} sources") from exc

    meta_len = cur.take_u32("meta_len")
    if meta_len > MAX_METADATA_BYTES:
        raise ValueError(f"invalid {fmt_name} meta_len {meta_len}")
    try:
        meta_str = bytes(cur.take(meta_len, "metadata_json")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 in {fmt_name} metadata_json") from exc
    _validate_metadata_phase_contact_aux(meta_str)

    cur.take_f32_array(in_dim, f"{fmt_name}.mean")
    cur.take_f32_array(in_dim, f"{fmt_name}.scale")

    def lin_elems(li: int, lo: int) -> int:
        return lo * li + lo

    def ad_elems(h: int) -> int:
        return adapter_rank * style_dim + 2 * adapter_rank * h

    gh3 = gru_h * 3
    per_gru_elems = 2 * gh3 * gru_h + 2 * gh3
    total_payload_elems = (
        lin_elems(in_dim, gru_h)
        + lin_elems(gru_h, gru_h)
        + lin_elems(gru_h, aux_out)
        + lin_elems(gru_h, pose_out)
        + n_gru * per_gru_elems
        + 2 * ad_elems(gru_h)
        + sum(lin_elems(li, lo) for li, lo in zip(mlp_sizes, mlp_sizes[1:]))
        + sum(ad_elems(h) for h in mlp_sizes[1:-1])
        + pose_out
    )
    elem_bytes = 2 if is_f16 else 4
    required_bytes = total_payload_elems * elem_bytes
    if cur.remaining < required_bytes:
        raise ValueError(
            f"truncated {fmt_name} payload: need {required_bytes} B, have {cur.remaining} B"
        )
    if cur.remaining > required_bytes:
        raise ValueError(
            f"unexpected {cur.remaining - required_bytes} trailing bytes in {fmt_name}"
        )

    cur.take_payload_floats(total_payload_elems, is_f16, f"{fmt_name}.payload")
    return {
        "format": fmt_name,
        "version": version,
        "flags": flags,
        "in_dim": in_dim,
        "gru_h": gru_h,
        "n_gru": n_gru,
        "mlp_sizes": mlp_sizes,
        "is_f16": is_f16,
        "tile_pad_out": tile_pad_out,
        "bytes": len(view),
    }


def _validate_fpface01(view: memoryview) -> dict[str, Any]:
    cur = _ByteCursor(view[8:])
    version = cur.take_u8("version")
    if version not in (1, 2):
        raise ValueError(f"unsupported FPFACE01 version {version} (expected 1 or 2)")
    src_len = cur.take_u32("src_len")
    if src_len > MAX_SOURCES_BYTES:
        raise ValueError(f"invalid FPFACE01 src_len {src_len}")
    try:
        bytes(cur.take(src_len, "sources")).decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid UTF-8 in FPFACE01 sources") from exc

    tau_s = cur.take_f32("tau_s")
    if tau_s <= 0.0 or tau_s > 60.0:
        raise ValueError(f"invalid FPFACE01 tau_s {tau_s} (must be in (0, 60])")

    cur.take_f32_array(FPFACE01_CONTEXT_DIM, "FPFACE01.in_mean")
    in_std = cur.take_f32_array(FPFACE01_CONTEXT_DIM, "FPFACE01.in_std")
    if min(in_std) <= 0.0:
        raise ValueError("FPFACE01 in_std contains non-positive value")

    cur.take_f32_array(FPFACE01_HIDDEN_DIM * FPFACE01_CONTEXT_DIM, "FPFACE01.w1")
    cur.take_f32_array(FPFACE01_HIDDEN_DIM, "FPFACE01.b1")
    cur.take_f32_array(FPFACE01_CHANNELS * FPFACE01_HIDDEN_DIM, "FPFACE01.w2")
    cur.take_f32_array(FPFACE01_CHANNELS, "FPFACE01.b2")

    if version == 2:
        ch_tau = cur.take_f32_array(FPFACE01_CHANNELS, "FPFACE01.channel_tau_s")
        if min(ch_tau) <= 0.0 or max(ch_tau) > 60.0:
            raise ValueError("FPFACE01 channel_tau_s contains out-of-range value (must be in (0, 60])")

    if cur.remaining != 0:
        raise ValueError(f"unexpected {cur.remaining} trailing bytes in FPFACE01")

    return {
        "format": "FPFACE01",
        "version": version,
        "src_len": src_len,
        "tau_s": tau_s,
        "bytes": len(view),
    }


def validate_wire_bytes(data: bytes | bytearray | memoryview) -> dict[str, Any]:
    view = memoryview(data)
    if len(view) < 8:
        raise ValueError(f"binary payload too short for 8-byte magic: {len(view)} B")
    magic = bytes(view[:8])
    if magic == FPCSPL48_MAGIC:
        return _validate_fpcspl48(view)
    if magic == FPXR6801_MAGIC:
        return _validate_fpxr6801(view)
    if magic in FPINST_MLP_SPECS:
        return _validate_fpinst_mlp(magic, view)
    if magic in (b"FPINST09", b"FPINST9H"):
        return _validate_fpinst09(magic, view)
    if magic in (b"FPINST10", b"FPINSTAH"):
        return _validate_fpinst10(magic, view)
    if magic == FPFACE01_MAGIC:
        return _validate_fpface01(view)
    raise ValueError(f"unrecognized binary wire magic: {magic!r}")


def check_wire_files(paths: Iterable[Path]) -> CheckResult:
    findings: list[Finding] = []
    validated: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            findings.append(
                Finding(
                    check="wire_parity",
                    severity="error",
                    code="wire_file_missing",
                    message=f"wire file not found: {path}",
                    location=str(path),
                )
            )
            continue
        try:
            raw = path.read_bytes()
            meta = validate_wire_bytes(raw)
            meta["path"] = str(path)
            validated.append(meta)
        except Exception as exc:
            findings.append(
                Finding(
                    check="wire_parity",
                    severity="error",
                    code="wire_validation_failed",
                    message=str(exc),
                    location=str(path),
                )
            )

    passed = not any(f.severity == "error" for f in findings)
    return CheckResult(
        name="wire_parity",
        passed=passed,
        findings=findings,
        details={"validated": validated},
    )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pr_preflight.py",
        description="Fast zero-dependency pre-PR audit tool for the Foreplay + RaysGauss ecosystem.",
    )
    p.add_argument("--repo", default=None, help="Git repository root (default: auto-detect).")
    p.add_argument("--base", default="origin/master", help="Git base ref (default: origin/master).")
    p.add_argument(
        "--all",
        action="store_true",
        help="Run zero-ai, license-firewall, check-diff, and check-host.",
    )
    p.add_argument(
        "--zero-ai",
        action="store_true",
        help="Run zero-AI-attribution check on branch, commits, diff, and optional --pr-body.",
    )
    p.add_argument(
        "--branch",
        default=None,
        help="Explicit branch name for --zero-ai (useful on detached-HEAD CI checkouts).",
    )
    p.add_argument("--pr-body", default=None, help="Optional PR body file to scan (implies --zero-ai).")
    p.add_argument(
        "--license-firewall",
        action="store_true",
        help="Verify MPL-2.0 runtime crates do not depend on GPL-3.0-only crates.",
    )
    p.add_argument(
        "--strict-optional-gpl",
        action="store_true",
        help="Treat allowlisted off-by-default optional GPL dependencies as errors.",
    )
    p.add_argument(
        "--check-diff",
        action="store_true",
        help="Scan added non-test Rust lines for forbidden macros, raw Glb/Gltf::from_slice, and uncommented unsafe.",
    )
    p.add_argument(
        "--strict-unwrap",
        action="store_true",
        help="Flag added .unwrap()/.expect( in non-test production Rust lines (implies --check-diff).",
    )
    p.add_argument(
        "--check-host",
        action="store_true",
        help="Check free disk space (>= 45 GiB) and report leftover /tmp/wt-* and /tmp/target-* directories.",
    )
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=45.0,
        help="Minimum free GiB threshold for --check-host (default: 45.0).",
    )
    p.add_argument(
        "--fail-on-leftovers",
        action="store_true",
        help="Fail --check-host if leftover /tmp/wt-* or /tmp/target-* directories exist.",
    )
    p.add_argument(
        "--tmp-dir",
        default="/tmp",
        help="Temporary directory to inspect for --check-host (default: /tmp).",
    )
    p.add_argument(
        "--print-lockf",
        metavar="SLUG",
        default=None,
        help="Output canonical #957 lockf Cargo wrapper for SLUG.",
    )
    p.add_argument(
        "--wire-check",
        nargs="+",
        metavar="PATH",
        default=None,
        help="Validate cross-repo binary headers/sizes/finiteness for one or more wire files.",
    )
    p.add_argument("--json", action="store_true", help="Emit structured JSON output to stdout.")
    return p


def _format_human_report(
    results: list[CheckResult],
    *,
    elapsed_ms: float,
    lockf_cmd: str | None = None,
) -> str:
    lines: list[str] = []
    if lockf_cmd is not None:
        lines.append(f"lockf: {lockf_cmd}")
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        err_n = sum(1 for f in res.findings if f.severity == "error")
        warn_n = sum(1 for f in res.findings if f.severity == "warning")
        lines.append(f"[{status}] {res.name} (errors={err_n}, warnings={warn_n})")
        for f in res.findings:
            loc = f" @ {f.location}" if f.location else ""
            lines.append(f"  - {f.severity.upper()} [{f.code}]{loc}: {f.message}")
    overall = "PASS" if all(r.passed for r in results) else "FAIL"
    lines.append(f"OVERALL: {overall} ({elapsed_ms:.1f} ms)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    run_zero_ai = args.zero_ai or args.all or (args.pr_body is not None)
    run_license = args.license_firewall or args.all
    run_diff = args.check_diff or args.strict_unwrap or args.all
    run_host = args.check_host or args.all
    run_wire = bool(args.wire_check)
    has_lockf = args.print_lockf is not None

    if not any((run_zero_ai, run_license, run_diff, run_host, run_wire, has_lockf)):
        run_zero_ai = run_license = run_diff = run_host = True

    lockf_cmd: str | None = None
    if has_lockf:
        try:
            lockf_cmd = format_lockf_command(args.print_lockf)
        except ValueError as exc:
            if args.json:
                print(json.dumps({"passed": False, "error": str(exc)}, indent=2))
            else:
                print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        # If --print-lockf was the sole request, emit cleanly for shell substitution.
        if not any((run_zero_ai, run_license, run_diff, run_host, run_wire)):
            if args.json:
                print(json.dumps({"passed": True, "lockf_command": lockf_cmd}, indent=2))
            else:
                print(lockf_cmd)
            return 0

    repo = detect_repo_root(args.repo)
    results: list[CheckResult] = []

    if run_zero_ai:
        results.append(
            check_zero_ai_attribution(
                repo,
                args.base,
                pr_body_path=Path(args.pr_body) if args.pr_body else None,
                branch_override=args.branch if args.branch else None,
            )
        )

    if run_license:
        results.append(
            check_license_firewall(
                repo,
                strict_optional_gpl=args.strict_optional_gpl,
            )
        )

    if run_diff:
        results.append(
            check_rust_diff_hygiene(
                repo,
                args.base,
                strict_unwrap=args.strict_unwrap,
            )
        )

    if run_host:
        results.append(
            check_host_resources(
                tmp_dir=Path(args.tmp_dir),
                min_free_gib=args.min_free_gib,
                fail_on_leftovers=args.fail_on_leftovers,
                current_repo=repo,
            )
        )

    if run_wire:
        results.append(check_wire_files(Path(p) for p in args.wire_check))

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    overall_pass = all(r.passed for r in results)

    if args.json:
        payload: dict[str, Any] = {
            "passed": overall_pass,
            "elapsed_ms": round(elapsed_ms, 2),
            "repo": str(repo),
            "checks": [r.to_dict() for r in results],
        }
        if lockf_cmd is not None:
            payload["lockf_command"] = lockf_cmd
        print(json.dumps(payload, indent=2))
    else:
        print(_format_human_report(results, elapsed_ms=elapsed_ms, lockf_cmd=lockf_cmd))

    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
