#!/usr/bin/env python3
"""Comprehensive unit tests for scripts/pr_preflight.py."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
import contextlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import pr_preflight as pf  # noqa: E402


def _j(*parts: str) -> str:
    """Assemble test probe strings dynamically so this test file stays attribution-free."""
    return "".join(parts)


# ---------------------------------------------------------------------------
# Synthetic Wire Fixture Builders (exact binary parity with Rust readers)
# ---------------------------------------------------------------------------


def build_fpcspl48(
    count: int = 2,
    *,
    version: int = 1,
    pos_override: tuple[float, float, float] | None = None,
    fp16_override: int | None = None,
    albedo_override: int | None = None,
    emissive_override: int | None = None,
) -> bytes:
    out = bytearray(struct.pack("<8sII", b"FPCSPL48", version, count))
    for i in range(count):
        px, py, pz = pos_override if (i == 0 and pos_override is not None) else (1.0, 2.0, 3.0)
        s0 = fp16_override if (i == 0 and fp16_override is not None) else 0x3C00  # 1.0 in f16
        albedo = albedo_override if (i == 0 and albedo_override is not None) else 0x00000000
        emissive = emissive_override if (i == 0 and emissive_override is not None) else 0x00000000
        out.extend(
            struct.pack(
                "<fffIHHHHIIIIII",
                px,
                py,
                pz,
                0,  # rot_spz_u32
                s0,
                0x3C00,
                0x3C00,
                0x3C00,  # scale_opacity_fp16
                albedo,
                0,  # normal_oct_snorm16x2
                0,  # pbr_u8x4
                0,  # cluster_binding_idx
                emissive,
                0,  # flags_lod
            )
        )
    return bytes(out)


def build_fpxr6801(
    frames: int = 2,
    *,
    channels: int = 68,
    fps: float = 30.0,
    flags: int = 1,
    weight_value: float = 0.25,
) -> bytes:
    out = bytearray(struct.pack("<8sIIfI", b"FPXR6801", frames, channels, fps, flags))
    out.extend(struct.pack(f"<{frames * channels}f", *([weight_value] * (frames * channels))))
    return bytes(out)


def _pack_floats(count: int, value: float, is_f16: bool) -> bytes:
    fmt = f"<{count}e" if is_f16 else f"<{count}f"
    return struct.pack(fmt, *([value] * count))


def build_fpinst_mlp(
    magic: bytes = b"FPINST04",
    *,
    in_dim: int | None = None,
    hidden: list[int] | None = None,
    version: int = 1,
    flags: int | None = None,
    pose_out: int = 132,
    aux_out: int = 4,
    tile_pad_out: int = 144,
    meta_json: str = '{"phase_contact_aux": true}',
    sources: str = "unit-test",
    payload_val: float = 0.1,
    mean_val: float = 0.0,
    row_i8_val: float = 0.5,
) -> bytes:
    expected_in, is_f16, _, _ = pf.FPINST_MLP_SPECS[magic]
    in_d = expected_in if in_dim is None else in_dim
    hid = [16] if hidden is None else hidden
    sizes = [in_d, *hid, 136]
    if flags is None:
        flags = pf.FLAG_HAS_ADAPTERS | pf.FLAG_PHASE_CONTACT_AUX
        if is_f16:
            flags |= pf.FLAG_F16_PAYLOAD
    has_adapters = bool(flags & pf.FLAG_HAS_ADAPTERS)
    has_row_i8 = (not is_f16) and bool(flags & pf.FLAG_HAS_ROW_I8_STATS)

    src_b = sources.encode("utf-8")
    meta_b = meta_json.encode("utf-8")
    out = bytearray(magic)
    out.extend(struct.pack("<III", version, flags, len(sizes)))
    out.extend(struct.pack(f"<{len(sizes)}I", *sizes))
    out.extend(struct.pack("<III", pose_out, aux_out, tile_pad_out))
    out.extend(struct.pack("<I", len(src_b)))
    out.extend(src_b)
    out.extend(struct.pack("<I", len(meta_b)))
    out.extend(meta_b)

    # mean + scale (always f32)
    out.extend(struct.pack(f"<{in_d}f", *([mean_val] * in_d)))
    out.extend(struct.pack(f"<{in_d}f", *([1.0] * in_d)))

    # layers
    wb_elems = sum(lo * li + lo for li, lo in zip(sizes, sizes[1:]))
    out.extend(_pack_floats(wb_elems, payload_val, is_f16))

    if has_adapters:
        out.extend(struct.pack("<II", pf.STYLE_RANK, pf.STYLE_DIM))
        ad_elems = sum(pf.STYLE_RANK * pf.STYLE_DIM + 2 * pf.STYLE_RANK * h for h in sizes[1:-1])
        out.extend(_pack_floats(ad_elems, payload_val, is_f16))

    if has_row_i8:
        out.extend(struct.pack("<I", len(sizes) - 1))
        for lo in sizes[1:]:
            out.extend(struct.pack("<I", lo))
            out.extend(struct.pack(f"<{lo}f", *([row_i8_val] * lo)))
            out.extend(struct.pack(f"<{lo}f", *([row_i8_val] * lo)))

    return bytes(out)


def build_fpinst09(
    magic: bytes = b"FPINST09",
    *,
    in_dim: int = 96,
    hidden: int = 16,
    n_gru: int = 2,
    version: int = 1,
    flags: int | None = None,
    tile_pad_out: int = 144,
    meta_json: str = '{"phase_contact_aux": true}',
    payload_val: float = 0.05,
) -> bytes:
    is_f16 = magic == b"FPINST9H"
    if flags is None:
        flags = pf.FLAG_HAS_ADAPTERS | pf.FLAG_PHASE_CONTACT_AUX | pf.FLAG_IS_GRU
        if is_f16:
            flags |= pf.FLAG_F16_PAYLOAD
    src_b = b"gru-unit-test"
    meta_b = meta_json.encode("utf-8")
    out = bytearray(magic)
    out.extend(
        struct.pack(
            "<9I",
            version,
            flags,
            in_dim,
            hidden,
            n_gru,
            132,
            4,
            tile_pad_out,
            pf.STYLE_RANK,
        )
    )
    out.extend(struct.pack("<I", len(src_b)))
    out.extend(src_b)
    out.extend(struct.pack("<I", len(meta_b)))
    out.extend(meta_b)
    out.extend(struct.pack(f"<{in_dim}f", *([0.0] * in_dim)))
    out.extend(struct.pack(f"<{in_dim}f", *([1.0] * in_dim)))

    h3 = hidden * 3
    total_elems = (
        (hidden * in_dim + hidden)
        + (hidden * hidden + hidden)
        + (136 * hidden + 136)
        + n_gru * (2 * h3 * hidden + 2 * h3)
        + 2 * (pf.STYLE_RANK * pf.STYLE_DIM + 2 * pf.STYLE_RANK * hidden)
    )
    out.extend(_pack_floats(total_elems, payload_val, is_f16))
    return bytes(out)


def build_fpinst10(
    magic: bytes = b"FPINST10",
    *,
    in_dim: int = 96,
    gru_h: int = 16,
    n_gru: int = 2,
    mlp_hidden: list[int] | None = None,
    version: int = 1,
    flags: int | None = None,
    reserved: int = 0,
    tile_pad_out: int = 144,
    meta_json: str = '{"phase_contact_aux": true}',
    payload_val: float = 0.05,
) -> bytes:
    is_f16 = magic == b"FPINSTAH"
    if flags is None:
        flags = pf.FLAG_HAS_ADAPTERS | pf.FLAG_PHASE_CONTACT_AUX | pf.FLAG_IS_DUAL
        if is_f16:
            flags |= pf.FLAG_F16_PAYLOAD
    hid = [32, 32] if mlp_hidden is None else mlp_hidden
    mlp_sizes = [in_dim, *hid, 132]
    src_b = b"dual-unit-test"
    meta_b = meta_json.encode("utf-8")

    out = bytearray(magic)
    out.extend(
        struct.pack(
            "<12I",
            version,
            flags,
            in_dim,
            gru_h,
            n_gru,
            len(mlp_sizes),
            132,
            4,
            tile_pad_out,
            pf.STYLE_RANK,
            pf.STYLE_DIM,
            reserved,
        )
    )
    out.extend(struct.pack(f"<{len(mlp_sizes)}I", *mlp_sizes))
    out.extend(struct.pack("<I", len(src_b)))
    out.extend(src_b)
    out.extend(struct.pack("<I", len(meta_b)))
    out.extend(meta_b)
    out.extend(struct.pack(f"<{in_dim}f", *([0.0] * in_dim)))
    out.extend(struct.pack(f"<{in_dim}f", *([1.0] * in_dim)))

    gh3 = gru_h * 3
    total_elems = (
        (gru_h * in_dim + gru_h)
        + (gru_h * gru_h + gru_h)
        + (4 * gru_h + 4)
        + (132 * gru_h + 132)
        + n_gru * (2 * gh3 * gru_h + 2 * gh3)
        + 2 * (pf.STYLE_RANK * pf.STYLE_DIM + 2 * pf.STYLE_RANK * gru_h)
        + sum(lo * li + lo for li, lo in zip(mlp_sizes, mlp_sizes[1:]))
        + sum(pf.STYLE_RANK * pf.STYLE_DIM + 2 * pf.STYLE_RANK * h for h in mlp_sizes[1:-1])
        + 132
    )
    out.extend(_pack_floats(total_elems, payload_val, is_f16))
    return bytes(out)


def build_fpface01(
    *,
    version: int = 2,
    sources: str = "face-unit-test",
    tau_s: float = 0.065,
    in_std_val: float = 1.0,
    weight_val: float = 0.01,
    ch_tau_val: float = 0.065,
) -> bytes:
    src_b = sources.encode("utf-8")
    out = bytearray(b"FPFACE01")
    out.append(version)
    out.extend(struct.pack("<I", len(src_b)))
    out.extend(src_b)
    out.extend(struct.pack("<f", tau_s))
    out.extend(struct.pack("<16f", *([0.0] * 16)))
    out.extend(struct.pack("<16f", *([in_std_val] * 16)))
    out.extend(struct.pack(f"<{48 * 16}f", *([weight_val] * (48 * 16))))
    out.extend(struct.pack("<48f", *([weight_val] * 48)))
    out.extend(struct.pack(f"<{65 * 48}f", *([weight_val] * (65 * 48))))
    out.extend(struct.pack("<65f", *([weight_val] * 65)))
    if version == 2:
        out.extend(struct.pack("<65f", *([ch_tau_val] * 65)))
    return bytes(out)


# ---------------------------------------------------------------------------
# Test Suites
# ---------------------------------------------------------------------------


class TestZeroAiAttribution(unittest.TestCase):
    def test_clean_technical_identifiers_do_not_false_positive(self) -> None:
        clean_diff = (
            "diff --git a/crates/foreplay-core/src/demo.rs b/crates/foreplay-core/src/demo.rs\n"
            "+++ b/crates/foreplay-core/src/demo.rs\n"
            "@@ -1,0 +1,5 @@\n"
            "+struct MockOpenAirSdf { distance_m: f32 }\n"
            "+struct ByteCursor<'a>(&'a [u8]);\n"
            "+const AUDIO_CODEC: &str = \"audio/opus\";\n"
            "+const LORE_BOOK: &str = \"Codex of Caves\";\n"
            "+let author = \"8495145+xirtus@users.noreply.github.com\";\n"
        )
        res = pf.check_zero_ai_attribution(
            REPO_ROOT,
            "origin/master",
            branch_override="feat/scripts-pr-preflight-factory",
            commits_override=[("abc123456789", "feat(scripts): add fast pre-PR validator")],
            diff_override=clean_diff,
        )
        self.assertTrue(res.passed, msg=res.findings)
        self.assertEqual(res.findings, [])

    def test_catches_branch_commit_diff_and_pr_body_markers(self) -> None:
        bad_branch = _j("clau", "de", "/fix-thing")
        bad_commit = _j("Fix bug\n\nCo-", "Authored-", "By: Bot <bot@", "anth", "ropic.com>")
        bad_diff = (
            "diff --git a/README.md b/README.md\n"
            "+++ b/README.md\n"
            "@@ -1,0 +1,2 @@\n"
            "+" + _j("Gen", "erated ", "with ", "Open", "AI") + "\n"
            "+" + _j("Reviewed by ", "Deep", "Seek") + "\n"
        )
        with tempfile.TemporaryDirectory() as td:
            pr_body = Path(td) / "pr.md"
            pr_body.write_text(_j("Summary\n\n", "Gen", "erated ", "with ", "Gem", "ini"), encoding="utf-8")
            res = pf.check_zero_ai_attribution(
                REPO_ROOT,
                "origin/master",
                pr_body_path=pr_body,
                branch_override=bad_branch,
                commits_override=[("deadbeef1234", bad_commit)],
                diff_override=bad_diff,
            )
        self.assertFalse(res.passed)
        codes = {f.code for f in res.findings}
        self.assertIn("assistant_brand", codes)
        self.assertIn("co_authored_by", codes)
        self.assertIn("generated_with", codes)

    def test_catches_codex_in_branch_name(self) -> None:
        bad_branch = _j("code", "x", "/wave-11")
        res = pf.check_zero_ai_attribution(
            REPO_ROOT,
            "origin/master",
            branch_override=bad_branch,
            commits_override=[],
            diff_override="",
        )
        self.assertFalse(res.passed)
        self.assertTrue(any(f.code == "branch_assistant_brand" for f in res.findings))

    def test_self_files_are_attribution_free(self) -> None:
        for rel in ("pr_preflight.py", "test_pr_preflight.py"):
            content = (SCRIPT_DIR / rel).read_text(encoding="utf-8")
            findings = pf.scan_text_for_attribution(content, f"scripts/{rel}")
            self.assertEqual(findings, [], msg=f"Self-scan found markers in {rel}: {findings}")


class TestLicenseFirewall(unittest.TestCase):
    def test_live_repo_passes_both_tomllib_and_fallback(self) -> None:
        res_std = pf.check_license_firewall(REPO_ROOT, use_toml_fallback=False)
        res_fb = pf.check_license_firewall(REPO_ROOT, use_toml_fallback=True)
        self.assertTrue(res_std.passed, msg=res_std.findings)
        self.assertTrue(res_fb.passed, msg=res_fb.findings)
        self.assertGreater(res_std.details["manifests_scanned"], 50)
        self.assertEqual(res_std.details["manifests_scanned"], res_fb.details["manifests_scanned"])
        self.assertEqual(res_std.details["mpl_crates_count"], res_fb.details["mpl_crates_count"])
        self.assertEqual(res_std.details["gpl_crates_count"], res_fb.details["gpl_crates_count"])

    def test_synthetic_direct_and_transitive_violations_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "crates" / "foreplay-core").mkdir(parents=True)
            (root / "crates" / "foreplay-render").mkdir(parents=True)
            (root / "crates" / "foreplay-editor").mkdir(parents=True)

            (root / "crates" / "foreplay-editor" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-editor"\nlicense = "GPL-3.0-only"\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-core" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-core"\nlicense = "MPL-2.0"\n\n'
                '[dependencies]\nforeplay-editor = { path = "../foreplay-editor" }\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-render" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-render"\nlicense = "MPL-2.0"\n\n'
                '[dependencies]\nforeplay-core = { path = "../foreplay-core" }\n',
                encoding="utf-8",
            )

            for use_fb in (False, True):
                res = pf.check_license_firewall(root, use_toml_fallback=use_fb)
                self.assertFalse(res.passed)
                codes = {f.code for f in res.findings}
                self.assertIn("mpl_depends_on_gpl", codes)
                self.assertIn("mpl_transitive_gpl", codes)

    def test_synthetic_renamed_and_target_dep_violation_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "crates" / "foreplay-motion").mkdir(parents=True)
            (root / "crates" / "foreplay-face-studio").mkdir(parents=True)
            (root / "crates" / "foreplay-face-studio" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-face-studio"\nlicense = "GPL-3.0-only"\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-motion" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-motion"\nlicense = "MPL-2.0"\n\n'
                '[target.\'cfg(target_os = "macos")\'.dependencies]\n'
                'fs_alias = { package = "foreplay-face-studio", path = "../foreplay-face-studio" }\n',
                encoding="utf-8",
            )
            for use_fb in (False, True):
                res = pf.check_license_firewall(root, use_toml_fallback=use_fb)
                self.assertFalse(res.passed)
                self.assertTrue(any(f.code == "mpl_depends_on_gpl" for f in res.findings))

    def test_synthetic_workspace_dependency_alias_violation_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "crates" / "foreplay-core").mkdir(parents=True)
            (root / "crates" / "foreplay-render").mkdir(parents=True)
            (root / "crates" / "foreplay-editor").mkdir(parents=True)
            (root / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["crates/*"]\n\n'
                '[workspace.dependencies]\n'
                'editor_alias = { package = "foreplay-editor", path = "crates/foreplay-editor" }\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-editor" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-editor"\nlicense = "GPL-3.0-only"\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-core" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-core"\nlicense = "MPL-2.0"\n\n'
                '[dependencies]\n'
                'editor_alias.workspace = true\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-render" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-render"\nlicense = "MPL-2.0"\n\n'
                '[dependencies]\n'
                'foreplay-core = { path = "../foreplay-core" }\n',
                encoding="utf-8",
            )
            for use_fb in (False, True):
                res = pf.check_license_firewall(root, use_toml_fallback=use_fb)
                self.assertFalse(res.passed)
                codes = {f.code for f in res.findings}
                self.assertIn("mpl_depends_on_gpl", codes)
                self.assertIn("mpl_transitive_gpl", codes)
                self.assertTrue(
                    any("foreplay-editor" in f.message for f in res.findings if f.code == "mpl_depends_on_gpl")
                )

    def test_synthetic_workspace_alias_in_target_and_optional_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "crates" / "foreplay-player").mkdir(parents=True)
            (root / "crates" / "foreplay-showcase").mkdir(parents=True)
            (root / "Cargo.toml").write_text(
                '[workspace]\nmembers = ["crates/*"]\n\n'
                '[workspace.dependencies]\n'
                'show_alias = { package = "foreplay-showcase", path = "crates/foreplay-showcase" }\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-showcase" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-showcase"\nlicense = "GPL-3.0-only"\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-player" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-player"\nlicense = "MPL-2.0"\n\n'
                '[features]\ndefault = ["dep:show_alias"]\n\n'
                '[target.\'cfg(target_os = "macos")\'.dependencies]\n'
                'show_alias = { workspace = true, optional = true }\n',
                encoding="utf-8",
            )
            for use_fb in (False, True):
                res = pf.check_license_firewall(root, use_toml_fallback=use_fb)
                self.assertFalse(res.passed)
                self.assertTrue(any(f.code == "mpl_depends_on_gpl" for f in res.findings))

    def test_non_core_optional_gpl_warns_unless_strict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "crates" / "foreplay-player").mkdir(parents=True)
            (root / "crates" / "foreplay-showcase").mkdir(parents=True)
            (root / "crates" / "foreplay-showcase" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-showcase"\nlicense = "GPL-3.0-only"\n',
                encoding="utf-8",
            )
            (root / "crates" / "foreplay-player" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-player"\nlicense = "MPL-2.0"\n\n'
                '[features]\nopt-gpl = ["dep:foreplay-showcase"]\n\n'
                '[dependencies]\nforeplay-showcase = { path = "../foreplay-showcase", optional = true }\n',
                encoding="utf-8",
            )
            res_default = pf.check_license_firewall(root, strict_optional_gpl=False)
            self.assertTrue(res_default.passed)
            self.assertTrue(any(f.code == "optional_gpl_opt_in" for f in res_default.findings))

            res_strict = pf.check_license_firewall(root, strict_optional_gpl=True)
            self.assertFalse(res_strict.passed)

    def test_newly_added_mpl_crate_depending_on_gpl_fails_closed(self) -> None:
        """Any new MPL or non-allowlisted crate depending on GPL fails closed (even optional)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "crates" / "foreplay-editor").mkdir(parents=True)
            (root / "crates" / "foreplay-showcase").mkdir(parents=True)
            (root / "crates" / "foreplay-kit").mkdir(parents=True)
            (root / "crates" / "foreplay-new-direct").mkdir(parents=True)
            (root / "crates" / "foreplay-new-opt").mkdir(parents=True)
            (root / "crates" / "foreplay-new-unlisted").mkdir(parents=True)
            (root / "crates" / "foreplay-player").mkdir(parents=True)

            for gpl_name in ("foreplay-editor", "foreplay-showcase", "foreplay-kit"):
                (root / "crates" / gpl_name / "Cargo.toml").write_text(
                    f'[package]\nname = "{gpl_name}"\nlicense = "GPL-3.0-only"\n',
                    encoding="utf-8",
                )

            # 1. Newly added MPL crate with direct GPL dependency.
            (root / "crates" / "foreplay-new-direct" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-new-direct"\nlicense = "MPL-2.0"\n\n'
                '[dependencies]\nforeplay-editor = { path = "../foreplay-editor" }\n',
                encoding="utf-8",
            )
            # 2. Newly added MPL crate with off-by-default optional GPL dependency (not allowlisted).
            (root / "crates" / "foreplay-new-opt" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-new-opt"\nlicense = "MPL-2.0"\n\n'
                '[features]\nopt = ["dep:foreplay-showcase"]\n\n'
                '[dependencies]\nforeplay-showcase = { path = "../foreplay-showcase", optional = true }\n',
                encoding="utf-8",
            )
            # 3. Newly added non-GPL-allowlisted crate without MPL string depending on GPL.
            (root / "crates" / "foreplay-new-unlisted" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-new-unlisted"\nlicense = "Apache-2.0"\n\n'
                '[dependencies]\nforeplay-kit = { path = "../foreplay-kit" }\n',
                encoding="utf-8",
            )
            # 4. Even foreplay-player cannot add a non-allowlisted optional GPL edge.
            (root / "crates" / "foreplay-player" / "Cargo.toml").write_text(
                '[package]\nname = "foreplay-player"\nlicense = "MPL-2.0"\n\n'
                '[features]\nopt-ed = ["dep:foreplay-editor"]\n\n'
                '[dependencies]\nforeplay-editor = { path = "../foreplay-editor", optional = true }\n',
                encoding="utf-8",
            )

            for use_fb in (False, True):
                res = pf.check_license_firewall(root, strict_optional_gpl=False, use_toml_fallback=use_fb)
                self.assertFalse(res.passed)
                err_msgs = [
                    f.message for f in res.findings if f.severity == "error" and f.code == "mpl_depends_on_gpl"
                ]
                for expected_crate in (
                    "foreplay-new-direct",
                    "foreplay-new-opt",
                    "foreplay-new-unlisted",
                    "foreplay-player",
                ):
                    self.assertTrue(
                        any(f"'{expected_crate}'" in msg for msg in err_msgs),
                        msg=f"expected mpl_depends_on_gpl error for {expected_crate}, got {err_msgs}",
                    )

    def test_non_allowlisted_crate_license_drift_to_gpl_fails_closed(self) -> None:
        """Previously-uncovered MPL crates (player, gdext, gameplay, super-persona, new) cannot drift to GPL."""
        for crate_name in (
            "foreplay-player",
            "foreplay-gdext",
            "foreplay-gameplay",
            "super-persona",
            "foreplay-new-runtime",
        ):
            with self.subTest(crate=crate_name), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "crates" / crate_name).mkdir(parents=True)
                (root / "crates" / crate_name / "Cargo.toml").write_text(
                    f'[package]\nname = "{crate_name}"\nlicense = "GPL-3.0-only"\n',
                    encoding="utf-8",
                )
                for use_fb in (False, True):
                    res = pf.check_license_firewall(root, use_toml_fallback=use_fb)
                    self.assertFalse(res.passed)
                    self.assertTrue(
                        any(
                            f.severity == "error" and f.code == "runtime_license_drift"
                            for f in res.findings
                        ),
                        msg=f"expected runtime_license_drift for {crate_name}, got {res.findings}",
                    )


class TestRustDiffHygiene(unittest.TestCase):
    def test_flags_forbidden_macros_raw_gltf_and_uncommented_unsafe(self) -> None:
        rel = "crates/foreplay-core/src/sample.rs"
        src = "\n".join(
            [
                "pub fn bad_fn(bytes: &[u8]) {",
                "    todo!(\"finish me\");",
                "    unimplemented!();",
                "    dbg!(bytes.len());",
                "    let _ = gltf::binary::Glb::from_slice(bytes);",
                "    let _ = gltf::Gltf::from_slice(bytes);",
                "    let _ = gltf::Gltf::open(\"scene.glb\");",
                "    unsafe { std::hint::unreachable_unchecked(); }",
                "    let _ = bytes.first().unwrap();",
                "    let quote_char = '\"'; todo!(\"after char literal\");",
                "}",
                "pub unsafe fn missing_safety_fn() {}",
                "pub unsafe extern \"C\" fn missing_extern_safety() {}",
            ]
        )
        diff = (
            f"diff --git a/{rel} b/{rel}\n"
            f"+++ b/{rel}\n"
            "@@ -0,0 +1,13 @@\n"
            + "\n".join("+" + line for line in src.splitlines())
            + "\n"
        )
        res = pf.check_rust_diff_hygiene(
            REPO_ROOT,
            "origin/master",
            strict_unwrap=False,
            diff_override=diff,
            file_contents_override={rel: src},
        )
        self.assertFalse(res.passed)
        codes = [f.code for f in res.findings]
        self.assertEqual(codes.count("forbidden_macro"), 4)
        self.assertEqual(codes.count("raw_gltf_from_slice"), 3)
        self.assertEqual(codes.count("unsafe_missing_safety_comment"), 3)
        self.assertNotIn("strict_unwrap", codes)

        res_strict = pf.check_rust_diff_hygiene(
            REPO_ROOT,
            "origin/master",
            strict_unwrap=True,
            diff_override=diff,
            file_contents_override={rel: src},
        )
        self.assertTrue(any(f.code == "strict_unwrap" for f in res_strict.findings))

    def test_allows_checked_wrapper_safety_comment_and_cfg_test(self) -> None:
        rel = "crates/foreplay-assets/src/glb.rs"
        src = "\n".join(
            [
                "pub fn parse_glb_from_slice_checked(bytes: &[u8]) -> Result<(), ()> {",
                "    let _ = gltf::binary::Glb::from_slice(bytes);",
                "    Ok(())",
                "}",
                "// SAFETY: pointer is aligned and valid for the duration of the call.",
                "pub unsafe fn good_unsafe_fn() {",
                "    // SAFETY: invariant checked by caller.",
                "    unsafe {",
                "        let _x = 1;",
                "    }",
                "}",
                "#[cfg(test)]",
                "mod tests {",
                "    #[test]",
                "    fn allowed_in_tests() {",
                "        todo!(\"ok inside cfg(test)\");",
                "        let _ = gltf::binary::Glb::from_slice(&[]).unwrap();",
                "        unsafe { let _y = 2; }",
                "    }",
                "}",
            ]
        )
        diff = (
            f"diff --git a/{rel} b/{rel}\n"
            f"+++ b/{rel}\n"
            "@@ -0,0 +1,20 @@\n"
            + "\n".join("+" + line for line in src.splitlines())
            + "\n"
        )
        res = pf.check_rust_diff_hygiene(
            REPO_ROOT,
            "origin/master",
            strict_unwrap=True,
            diff_override=diff,
            file_contents_override={rel: src},
        )
        self.assertTrue(res.passed, msg=res.findings)

    def test_preserves_multiline_and_nested_block_comment_context(self) -> None:
        rel = "crates/foreplay-core/src/commented.rs"
        src = "\n".join(
            [
                "/*",
                "todo!();",
                "/* nested comment",
                "unimplemented!();",
                "*/",
                "let _ = gltf::Gltf::open(\"doc_example.glb\");",
                "unsafe { let _ = 1; }",
                "*/",
                "pub fn live() {",
                "    dbg!(1);",
                "}",
            ]
        )
        diff = (
            f"diff --git a/{rel} b/{rel}\n"
            f"+++ b/{rel}\n"
            "@@ -0,0 +1,11 @@\n"
            + "\n".join("+" + line for line in src.splitlines())
            + "\n"
        )
        res = pf.check_rust_diff_hygiene(
            REPO_ROOT,
            "origin/master",
            strict_unwrap=True,
            diff_override=diff,
            file_contents_override={rel: src},
        )
        self.assertFalse(res.passed)
        self.assertEqual(len(res.findings), 1, msg=res.findings)
        self.assertEqual(res.findings[0].code, "forbidden_macro")
        self.assertEqual(res.findings[0].location, f"{rel}:10")


class TestHostResourceGuard(unittest.TestCase):
    def test_disk_threshold_and_leftovers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "wt-old-a").mkdir()
            (tmp / "target-old-b").mkdir()
            (tmp / "other-dir").mkdir()

            res_ok = pf.check_host_resources(
                tmp_dir=tmp,
                min_free_gib=45.0,
                free_bytes_override=int(60 * (1024**3)),
            )
            self.assertTrue(res_ok.passed)
            self.assertEqual(len(res_ok.details["leftover_worktrees"]), 1)
            self.assertEqual(len(res_ok.details["leftover_targets"]), 1)
            self.assertEqual(sum(1 for f in res_ok.findings if f.severity == "warning"), 2)

            res_low = pf.check_host_resources(
                tmp_dir=tmp,
                min_free_gib=45.0,
                free_bytes_override=int(20 * (1024**3)),
            )
            self.assertFalse(res_low.passed)
            self.assertTrue(any(f.code == "low_free_disk" for f in res_low.findings))

            res_strict_left = pf.check_host_resources(
                tmp_dir=tmp,
                min_free_gib=45.0,
                fail_on_leftovers=True,
                free_bytes_override=int(80 * (1024**3)),
            )
            self.assertFalse(res_strict_left.passed)

    def test_lockf_command_formatting(self) -> None:
        cmd = pf.format_lockf_command("w11-net")
        self.assertEqual(
            cmd,
            "lockf -k -t 7200 /tmp/foreplay_cargo.lock env "
            "CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=/tmp/target-w11-net",
        )
        with self.assertRaises(ValueError):
            pf.format_lockf_command("bad; rm -rf /")
        with self.assertRaises(ValueError):
            pf.format_lockf_command("")


class TestWireParityValidator(unittest.TestCase):
    def test_all_valid_formats_pass(self) -> None:
        fixtures = [
            ("FPCSPL48", build_fpcspl48(3)),
            ("FPXR6801", build_fpxr6801(4, fps=60.0, flags=1)),
            ("FPINST04", build_fpinst_mlp(b"FPINST04")),
            (
                "FPINST04_i8",
                build_fpinst_mlp(
                    b"FPINST04",
                    flags=pf.FLAG_HAS_ADAPTERS | pf.FLAG_PHASE_CONTACT_AUX | pf.FLAG_HAS_ROW_I8_STATS,
                ),
            ),
            ("FPINST08", build_fpinst_mlp(b"FPINST08")),
            ("FPINST08_w1024", build_fpinst_mlp(b"FPINST08", hidden=[1024, 1024])),
            ("FPINST8H", build_fpinst_mlp(b"FPINST8H")),
            ("FPINST09", build_fpinst09(b"FPINST09")),
            ("FPINST9H", build_fpinst09(b"FPINST9H")),
            ("FPINST10", build_fpinst10(b"FPINST10")),
            ("FPINSTAH", build_fpinst10(b"FPINSTAH")),
            ("FPFACE01_v2", build_fpface01(version=2)),
            ("FPFACE01_v1", build_fpface01(version=1)),
        ]
        for label, blob in fixtures:
            with self.subTest(label=label):
                meta = pf.validate_wire_bytes(blob)
                self.assertEqual(meta["bytes"], len(blob))

    def test_corruptions_are_rejected(self) -> None:
        bad_cases = [
            ("short", b"FP"),
            ("bad_magic", b"NOPE1234" + b"\x00" * 32),
            ("fpcspl48_bad_ver", build_fpcspl48(1, version=2)),
            ("fpcspl48_zero_count", build_fpcspl48(0)),
            ("fpcspl48_nan_pos", build_fpcspl48(1, pos_override=(float("nan"), 0.0, 0.0))),
            ("fpcspl48_inf_f16", build_fpcspl48(1, fp16_override=0x7C00)),
            ("fpcspl48_nan_albedo", build_fpcspl48(1, albedo_override=0x7C0)),
            ("fpcspl48_nan_emissive", build_fpcspl48(1, emissive_override=0x3E0 << 22)),
            ("fpcspl48_trailing", build_fpcspl48(1) + b"\x00"),
            ("fpxr6801_bad_channels", build_fpxr6801(1, channels=67)),
            ("fpxr6801_zero_frames", build_fpxr6801(0)),
            ("fpxr6801_nan_fps", build_fpxr6801(1, fps=float("nan"))),
            ("fpxr6801_bad_flags", build_fpxr6801(1, flags=0x80)),
            ("fpxr6801_weight_oob", build_fpxr6801(1, weight_value=1.5)),
            ("fpxr6801_truncated", build_fpxr6801(2)[:-4]),
            ("fpinst04_bad_ver", build_fpinst_mlp(b"FPINST04", version=2)),
            ("fpinst04_missing_aux_flag", build_fpinst_mlp(b"FPINST04", flags=pf.FLAG_HAS_ADAPTERS)),
            ("fpinst04_bad_meta", build_fpinst_mlp(b"FPINST04", meta_json='{"phase_contact_aux": false}')),
            ("fpinst04_nan_mean", build_fpinst_mlp(b"FPINST04", mean_val=float("nan"))),
            ("fpinst04_trailing", build_fpinst_mlp(b"FPINST04") + b"\x00"),
            ("fpinst04_cache_cap", build_fpinst_mlp(b"FPINST04", hidden=[512, 512, 8])),
            ("fpinst04_neg_i8", build_fpinst_mlp(
                b"FPINST04",
                flags=pf.FLAG_HAS_ADAPTERS | pf.FLAG_PHASE_CONTACT_AUX | pf.FLAG_HAS_ROW_I8_STATS,
                row_i8_val=0.0,
            )),
            ("fpinst8h_missing_f16_flag", build_fpinst_mlp(b"FPINST8H", flags=3)),
            ("fpinst8h_nan_f16", build_fpinst_mlp(b"FPINST8H", payload_val=float("nan"))),
            ("fpinst05_over_scratch_cap", build_fpinst_mlp(b"FPINST05", hidden=[1025])),
            ("fpinst5h_over_scratch_cap", build_fpinst_mlp(b"FPINST5H", hidden=[1032])),
            ("fpinst06_over_scratch_cap", build_fpinst_mlp(b"FPINST06", hidden=[1025])),
            ("fpinst07_over_scratch_cap", build_fpinst_mlp(b"FPINST07", hidden=[1025])),
            ("fpinst08_over_scratch_cap", build_fpinst_mlp(b"FPINST08", hidden=[1025, 1025])),
            ("fpinst8h_over_scratch_cap", build_fpinst_mlp(b"FPINST8H", hidden=[1032])),
            ("fpinst09_bad_flags", build_fpinst09(b"FPINST09", flags=3)),
            ("fpinst9h_inf_f16", build_fpinst09(b"FPINST9H", payload_val=float("inf"))),
            ("fpinst09_truncated", build_fpinst09(b"FPINST09")[:-4]),
            ("fpinst10_nonzero_reserved", build_fpinst10(b"FPINST10", reserved=1)),
            ("fpinstah_trailing", build_fpinst10(b"FPINSTAH") + b"\x00\x00"),
            ("fpinst10_nan_payload", build_fpinst10(b"FPINST10", payload_val=float("nan"))),
            ("fpface01_bad_ver", build_fpface01(version=3)),
            ("fpface01_bad_tau", build_fpface01(tau_s=0.0)),
            ("fpface01_bad_std", build_fpface01(in_std_val=-1.0)),
            ("fpface01_nan_weight", build_fpface01(weight_val=float("nan"))),
            ("fpface01_bad_ch_tau", build_fpface01(ch_tau_val=99.0)),
            ("fpface01_truncated", build_fpface01()[:-4]),
        ]
        for label, blob in bad_cases:
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    pf.validate_wire_bytes(blob)

    def test_live_wire_files_if_present(self) -> None:
        artifact_root = Path.home() / "Projects" / "_artifacts" / "foreplay"
        known_candidates = [
            artifact_root / "raysgauss" / "w10_wire_samples" / "causal_splats48.fpcspl48",
            artifact_root / "raysgauss" / "w10_wire_samples" / "fpxr6801.bin",
            artifact_root / "raysgauss" / "w10_wire_samples" / "fpface01.bin",
            artifact_root / "instinct-ct14" / "instinct_phase_contact_student_w16.fpinst04",
            artifact_root / "instinct-ct34" / "instinct_ct34.fpinst08",
            artifact_root / "instinct-ct34" / "instinct_ct34.fpinst08_f16",
            artifact_root / "instinct-ct40" / "instinct_ct40_w1024_best.fpinst08",
            artifact_root / "instinct-ct40" / "instinct_ct40_w1024_best.fpinst08_f16",
            artifact_root / "instinct-ct42" / "instinct_ct42_fpinst09_best.fpinst09",
            artifact_root / "instinct-ct42" / "instinct_ct42_fpinst09_best.fpinst09_f16",
            artifact_root / "instinct-ct44" / "instinct_ct44_fpinst10_best.fpinst10",
            artifact_root / "instinct-ct44" / "instinct_ct44_fpinst10_best.fpinst10_f16",
        ]
        present = [p for p in known_candidates if p.is_file()]
        if not present:
            self.skipTest("no local wire binary artifacts mounted (CI-portable skip)")
        res = pf.check_wire_files(present)
        self.assertTrue(res.passed, msg=res.findings)
        self.assertEqual(len(res.details["validated"]), len(present))


class TestCliInterface(unittest.TestCase):
    def test_json_output_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fp_path = Path(td) / "sample.fpinst10"
            fp_path.write_bytes(build_fpinst10(b"FPINST10"))
            bad_path = Path(td) / "bad.fpcspl48"
            bad_path.write_bytes(build_fpcspl48(1)[:-1])

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = pf.main(["--wire-check", str(fp_path), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertTrue(data["passed"])
            self.assertEqual(data["checks"][0]["details"]["validated"][0]["format"], "FPINST10")

            buf_fail = io.StringIO()
            with contextlib.redirect_stdout(buf_fail):
                rc_fail = pf.main(["--wire-check", str(bad_path), "--json"])
            self.assertEqual(rc_fail, 1)
            data_fail = json.loads(buf_fail.getvalue())
            self.assertFalse(data_fail["passed"])

    def test_print_lockf_cli(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pf.main(["--print-lockf", "w11-factory"])
        self.assertEqual(rc, 0)
        self.assertEqual(
            buf.getvalue().strip(),
            "lockf -k -t 7200 /tmp/foreplay_cargo.lock env "
            "CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 CARGO_TARGET_DIR=/tmp/target-w11-factory",
        )

    def test_branch_override_cli_catches_banned_branch_on_detached_head(self) -> None:
        bad_branch = _j("code", "x", "/detached-ci-branch")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = pf.main(
                [
                    "--repo",
                    str(REPO_ROOT),
                    "--zero-ai",
                    "--base",
                    "HEAD",
                    "--branch",
                    bad_branch,
                    "--json",
                ]
            )
        self.assertEqual(rc, 1)
        data = json.loads(buf.getvalue())
        self.assertFalse(data["passed"])
        codes = {f["code"] for f in data["checks"][0]["findings"]}
        self.assertIn("branch_assistant_brand", codes)

    def test_live_repo_preflight_passes_under_one_second(self) -> None:
        verify_origin = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", "--quiet", "origin/master"],
            capture_output=True,
            text=True,
            check=False,
        )
        base_ref = "origin/master" if verify_origin.returncode == 0 else "HEAD"
        buf = io.StringIO()
        t0 = time.monotonic()
        with contextlib.redirect_stdout(buf):
            rc = pf.main(
                [
                    "--repo",
                    str(REPO_ROOT),
                    "--zero-ai",
                    "--license-firewall",
                    "--check-diff",
                    "--base",
                    base_ref,
                    "--json",
                ]
            )
        wall_s = time.monotonic() - t0
        data = json.loads(buf.getvalue())
        self.assertEqual(rc, 0, msg=data)
        self.assertTrue(data["passed"], msg=data)
        self.assertLess(wall_s, 1.0, msg=f"pr_preflight exceeded 1.0s budget: {wall_s:.3f}s")
        self.assertLess(data["elapsed_ms"], 1000.0, msg=data)
        by_name = {c["name"]: c for c in data["checks"]}
        self.assertEqual(set(by_name), {"zero_ai_attribution", "license_firewall", "rust_diff_hygiene"})
        self.assertGreaterEqual(by_name["license_firewall"]["details"]["mpl_crates_count"], 69)
        self.assertGreaterEqual(by_name["license_firewall"]["details"]["gpl_crates_count"], 12)


class TestPrCiWorkflowContract(unittest.TestCase):
    @staticmethod
    def _load_workflow_yaml(wf_path: Path) -> dict[str, object] | None:
        raw = wf_path.read_text(encoding="utf-8")
        try:
            import yaml  # type: ignore[import-not-found]

            return yaml.safe_load(raw)
        except ModuleNotFoundError:
            ruby = shutil.which("ruby")
            if not ruby:
                return None
            proc = subprocess.run(
                [
                    ruby,
                    "-ryaml",
                    "-rjson",
                    "-e",
                    "puts JSON.generate(YAML.load_file(ARGV[0]))",
                    str(wf_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise AssertionError(f"Ruby YAML parse failed: {proc.stderr}")
            return json.loads(proc.stdout)

    @staticmethod
    def _extract_py_blocks(raw: str) -> list[str]:
        blocks: list[str] = []
        for body, indent in re.findall(r"<<'PY'\n(.*?)\n([ ]*)PY\b", raw, flags=re.DOTALL):
            dedented = [ln[len(indent) :] if ln.startswith(indent) else ln for ln in body.splitlines()]
            blocks.append("\n".join(dedented))
        return blocks

    @classmethod
    def _exec_ast_defs(cls, source: str, wanted_names: set[str], extra_globals: dict[str, object]) -> dict[str, object]:
        tree = ast.parse(source)
        selected_nodes: list[ast.stmt] = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted_names:
                selected_nodes.append(node)
            elif isinstance(node, ast.Assign):
                targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
                if targets & wanted_names:
                    selected_nodes.append(node)
        mod = ast.Module(body=selected_nodes, type_ignores=[])
        ast.fix_missing_locations(mod)
        ns: dict[str, object] = dict(extra_globals)
        exec(compile(mod, "pr-ci.yml:extracted", "exec"), ns)
        return ns

    def test_pr_ci_workflow_yaml_and_shell_syntax(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "pr-ci.yml"
        self.assertTrue(wf_path.is_file(), msg=f"missing workflow: {wf_path}")
        raw = wf_path.read_text(encoding="utf-8")

        # 1. Pure-stdlib structural hygiene checks (always executed).
        for idx, line in enumerate(raw.splitlines(), start=1):
            self.assertFalse(
                line.startswith("\t"),
                msg=f"pr-ci.yml:{idx} uses tab indentation (invalid YAML)",
            )

        # Verify every embedded `python3 ... <<'PY'` heredoc compiles cleanly.
        py_blocks = self._extract_py_blocks(raw)
        self.assertGreaterEqual(len(py_blocks), 2, msg="expected embedded Python blocks in pr-ci.yml")
        for block_idx, code in enumerate(py_blocks):
            compile(code, f"pr-ci.yml:py_block_{block_idx}", "exec")

        # 2. Full YAML parsing + bash -n check on every shell run: step.
        doc = self._load_workflow_yaml(wf_path)
        if doc is not None:
            self.assertIsInstance(doc, dict)
            jobs = doc.get("jobs")
            self.assertIsInstance(jobs, dict)
            assert isinstance(jobs, dict)
            for job_name in ("plan", "scripts-tests", "check", "summary"):
                self.assertIn(job_name, jobs, msg=f"missing job '{job_name}' in pr-ci.yml")
            summary_needs = jobs["summary"].get("needs", [])
            self.assertIn("plan", summary_needs)
            self.assertIn("scripts-tests", summary_needs)
            self.assertIn("check", summary_needs)

            bash = shutil.which("bash")
            if bash:
                checked_steps = 0
                for job_id, job in jobs.items():
                    for step in job.get("steps", []):
                        run_script = step.get("run")
                        if not isinstance(run_script, str):
                            continue
                        sanitized = re.sub(r"\$\{\{.*?\}\}", "gh_expr", run_script)
                        proc = subprocess.run(
                            [bash, "-n"],
                            input=sanitized,
                            capture_output=True,
                            text=True,
                            check=False,
                        )
                        self.assertEqual(
                            proc.returncode,
                            0,
                            msg=f"bash -n failed for job={job_id} step={step.get('name')!r}: {proc.stderr}",
                        )
                        checked_steps += 1
                self.assertGreaterEqual(checked_steps, 6)

        # 3. Verify pr_preflight.py gate is wired.
        self.assertIn(
            "python3 scripts/pr_preflight.py --zero-ai --license-firewall --check-diff --base \"$PR_BASE\"",
            raw,
        )

    def test_pr_ci_dev_dependencies_propagation_and_cycle_safety(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "pr-ci.yml"
        py_blocks = self._extract_py_blocks(wf_path.read_text(encoding="utf-8"))
        plan_src = next(
            (b for b in py_blocks if "def collect_crate_deps(" in b and "def plan_affected_crates(" in b),
            None,
        )
        self.assertIsNotNone(plan_src, msg="missing collect_crate_deps / plan_affected_crates in pr-ci.yml")
        assert plan_src is not None

        ns = self._exec_ast_defs(
            plan_src,
            {"collect_dep_names", "collect_crate_deps", "plan_affected_crates"},
            {"defaultdict": defaultdict, "deque": deque},
        )
        collect_crate_deps = ns["collect_crate_deps"]
        plan_affected_crates = ns["plan_affected_crates"]

        # Synthetic graph covering:
        # - normal dep chain: core <- mid <- app
        # - direct dev-dep: verifier dev-depends on core (renamed package)
        # - target-scoped dev-dep + workspace alias: target_consumer dev-depends on mid
        # - cycle via dev-dep: core dev-depends on app (must not drag unrelated consumers or loop)
        # - self-dev-dep: core lists itself in dev-dependencies (must be discarded)
        pkg_to_dir = {
            "core": "crates/core",
            "mid": "crates/mid",
            "app": "crates/app",
            "verifier": "crates/verifier",
            "target-consumer": "crates/target-consumer",
            "downstream-of-verifier": "crates/downstream-of-verifier",
        }
        ws_aliases = {"mid_ws": "mid"}
        manifests = {
            "core": {
                "dev-dependencies": {
                    "app": {"path": "../app"},
                    "core": {"path": ".", "features": ["test-helpers"]},
                },
            },
            "mid": {"dependencies": {"core": {"path": "../core"}}},
            "app": {"dependencies": {"mid": {"path": "../mid"}}},
            "verifier": {
                "dev-dependencies": {"core_renamed": {"package": "core", "path": "../core"}},
            },
            "target-consumer": {
                "target": {
                    'cfg(target_os = "linux")': {
                        "dev-dependencies": {"mid_ws": {"workspace": True}},
                    }
                }
            },
            "downstream-of-verifier": {
                "dependencies": {"verifier": {"path": "../verifier"}},
            },
        }
        pkg_deps: dict[str, set[str]] = {}
        pkg_dev_deps: dict[str, set[str]] = {}
        for pkg, data in manifests.items():
            norm, dev = collect_crate_deps(data, pkg, pkg_to_dir, ws_aliases)
            pkg_deps[pkg] = norm
            pkg_dev_deps[pkg] = dev

        self.assertNotIn("core", pkg_dev_deps["core"])
        self.assertEqual(pkg_dev_deps["verifier"], {"core"})
        self.assertEqual(pkg_dev_deps["target-consumer"], {"mid"})

        # Editing core must select normal reverse deps (core, mid, app) + 1-hop dev-dep consumers
        # (verifier, target-consumer), while NOT propagating transitively through verifier's dev-dep
        # into downstream-of-verifier.
        selected, lib_aff, dev_only = plan_affected_crates({"core"}, pkg_deps, pkg_dev_deps)
        self.assertEqual(lib_aff, {"core", "mid", "app"})
        self.assertEqual(dev_only, ["target-consumer", "verifier"])
        self.assertEqual(selected, ["app", "core", "mid", "target-consumer", "verifier"])

        # Editing app triggers core's dev-dep (1-hop), without cycling back into mid or verifier.
        selected_app, lib_app, dev_app = plan_affected_crates({"app"}, pkg_deps, pkg_dev_deps)
        self.assertEqual(lib_app, {"app"})
        self.assertEqual(dev_app, ["core"])
        self.assertEqual(selected_app, ["app", "core"])

        # Live workspace sanity check (read-only TOML parse, zero Cargo):
        with (REPO_ROOT / "Cargo.toml").open("rb") as f:
            ws = tomllib.load(f)
        live_pkg_to_dir: dict[str, str] = {}
        live_manifests: dict[str, dict[str, object]] = {}
        for rel in ws["workspace"]["members"]:
            with (REPO_ROOT / rel / "Cargo.toml").open("rb") as f:
                data = tomllib.load(f)
            name = data["package"]["name"]
            live_pkg_to_dir[name] = rel
            live_manifests[name] = data
        live_aliases = {
            k: v["package"]
            for k, v in (ws.get("workspace", {}).get("dependencies") or {}).items()
            if isinstance(v, dict) and isinstance(v.get("package"), str)
        }
        live_norm: dict[str, set[str]] = {}
        live_dev: dict[str, set[str]] = {}
        for name, data in live_manifests.items():
            n_set, d_set = collect_crate_deps(data, name, live_pkg_to_dir, live_aliases)
            live_norm[name] = n_set
            live_dev[name] = d_set

        # Known dev-dependency edges in the live workspace must propagate cleanly without cycle blowup.
        if "foreplay-powder" in live_pkg_to_dir and "foreplay-showcase" in live_pkg_to_dir:
            sel_pow, _, dev_pow = plan_affected_crates({"foreplay-powder"}, live_norm, live_dev)
            self.assertIn("foreplay-showcase", sel_pow)
            self.assertIn("foreplay-showcase", dev_pow)
            self.assertNotIn("foreplay-editor", sel_pow)
        if "foreplay-porthost" in live_pkg_to_dir and "foreplay-export" in live_pkg_to_dir:
            sel_ph, _, _ = plan_affected_crates({"foreplay-porthost"}, live_norm, live_dev)
            self.assertIn("foreplay-export", sel_ph)

    def test_pr_ci_hermetic_scripts_tests_discovery_and_classification(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "pr-ci.yml"
        py_blocks = self._extract_py_blocks(wf_path.read_text(encoding="utf-8"))
        scripts_src = next(
            (b for b in py_blocks if "NON_HERMETIC_TESTS" in b and "def discover_hermetic_tests(" in b),
            None,
        )
        self.assertIsNotNone(scripts_src, msg="missing NON_HERMETIC_TESTS / discover_hermetic_tests in pr-ci.yml")
        assert scripts_src is not None

        ns = self._exec_ast_defs(
            scripts_src,
            {"NON_HERMETIC_TESTS", "discover_hermetic_tests"},
            {},
        )
        non_hermetic = ns["NON_HERMETIC_TESTS"]
        discover_hermetic_tests = ns["discover_hermetic_tests"]
        self.assertIsInstance(non_hermetic, dict)
        assert isinstance(non_hermetic, dict)

        for rel, reason in non_hermetic.items():
            self.assertIsInstance(reason, str)
            self.assertTrue(reason.strip(), msg=f"empty exclusion reason for {rel}")

        suites, stale, discovered = discover_hermetic_tests(REPO_ROOT)
        self.assertEqual(stale, [], msg=f"stale NON_HERMETIC_TESTS entries in pr-ci.yml: {stale}")
        self.assertEqual(
            set(suites) | set(non_hermetic),
            set(discovered),
            msg="every scripts/**/test_*.py and tests/**/test_*.py must be either covered or classified",
        )
        self.assertEqual(set(suites) & set(non_hermetic), set())

        # Baseline critical suites and broad hermetic coverage must stay wired.
        for required in (
            "scripts/test_pr_preflight.py",
            "scripts/test_merge_gate.py",
            "scripts/tests/test_handover.py",
            "tests/test_colab_cargo.py",
        ):
            self.assertIn(required, suites, msg=f"{required} must be covered by scripts-tests")
        self.assertGreaterEqual(len(suites), 40, msg=f"expected >=40 hermetic suites, got {len(suites)}")

        # Guard against accidentally wiring a non-stdlib ML/image dependency suite into hermetic CI.
        forbidden_top_level = {"numpy", "PIL", "cv2", "torch", "mlx", "scipy", "matplotlib", "pytest"}
        for rel in suites:
            tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
            top_imports: set[str] = set()
            for node in tree.body:
                if isinstance(node, ast.Import):
                    top_imports.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    top_imports.add(node.module.split(".")[0])
            leaked = sorted(top_imports & forbidden_top_level)
            self.assertEqual(
                leaked,
                [],
                msg=f"hermetic suite {rel} imports non-stdlib package(s) {leaked}; classify in NON_HERMETIC_TESTS",
            )


if __name__ == "__main__":
    unittest.main()
