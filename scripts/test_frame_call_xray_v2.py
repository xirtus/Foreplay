#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for guard-aware Frame-Call X-Ray v2 (`frame_call_xray_v2.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import frame_call_xray_v2 as v2  # noqa: E402

CLI_PATH = SCRIPT_DIR / "frame_call_xray_v2.py"


def _write_crate_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


class TestFrameCallXrayV2(unittest.TestCase):
    def _run_cli(self, root: Path, *extra: str) -> tuple[int, str, str]:
        proc = subprocess.run(
            [sys.executable, str(CLI_PATH), "--root", str(root), *extra],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def test_true_positives_still_fire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "Cargo.toml": "[workspace]\nmembers = [\"crates/demo\"]\n",
                    "crates/demo/src/theme.rs": """
pub fn apply_theme(ctx: &egui::Context, preset: u32) {
    ctx.set_visuals(preset);
}
""",
                    "crates/demo/src/lib.rs": """
pub fn render(ui: &egui::Ui, app: &App) {
    let _ = app.nodes.clone();
    let _s = self.nodes.clone();
    let _inp = ui.input(|i| i.clone());
    crate::theme::apply_theme(ui.ctx(), 1);
}

pub fn step(&mut self, co: &Collider) {
    let _prev = self.cache.get(&1).copied().unwrap_or_else(|| 1.0);
    let _v = co.shape().mass_properties(1.0).mass();
}
""",
                },
            )
            report = v2.scan_workspace(root)
            self.assertEqual(report["summary_counts"]["egui_nodes_clone"], 2)
            self.assertEqual(report["summary_counts"]["egui_apply_theme"], 1)
            self.assertEqual(report["summary_counts"]["rapier_mass_properties_in_step"], 1)
            self.assertEqual(report["summary_counts"]["egui_input_clone"], 1)
            self.assertEqual(report["scan_stats"]["total_suppressed"], 0)

    def test_class1_nodes_clone_range_suppressed_and_vec_caught(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/creases.rs": """
struct Line {
    pub nodes: std::ops::Range<usize>,
}
struct Creases {
    pub nodes: Vec<f32>,
}
fn pack(creases: &Creases, l: &Line, line: &Line, out: &Creases) {
    let _a = &creases.nodes[l.nodes.clone()];
    let _b = [l.nodes.clone()];
    for i in line.nodes.clone() {
        let _x = out.nodes[i];
    }
    let _real = app.nodes.clone();
    let _real2 = self.nodes.clone();
    let _arr = [app.nodes.clone(), b.nodes.clone()];
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["egui_nodes_clone"]
            self.assertEqual(cat["count"], 4, f"unexpected live findings: {cat['findings']}")
            self.assertEqual(cat["suppressed_count"], 3, f"unexpected suppressed: {cat['suppressed_findings']}")
            reasons = [sf["suppression_reason"] for sf in cat["suppressed_findings"]]
            self.assertEqual(reasons.count("range_index_suppressed"), 2)
            self.assertEqual(reasons.count("range_iter_suppressed"), 1)

    def test_class2_apply_theme_dirty_guarded_suppressed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/theme.rs": """
pub fn apply_theme(ctx: &egui::Context, preset: ThemePreset) {
    let current_style = ctx.style();
    let is_current = ctx.data(|d| {
        d.get_temp::<AppliedThemeState>(id).is_some_and(|state| {
            state.preset == preset && std::ptr::eq(state.style.as_ptr(), Arc::as_ptr(&current_style))
        })
    });
    if is_current {
        return;
    }
    rebuild(ctx, preset);
}
""",
                    "crates/demo/src/ui.rs": """
pub fn render_ui(ui: &egui::Ui, preset: ThemePreset) {
    crate::theme::apply_theme(ui.ctx(), preset);
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["egui_apply_theme"]
            self.assertEqual(cat["count"], 0)
            self.assertEqual(cat["suppressed_count"], 1)
            sf = cat["suppressed_findings"][0]
            self.assertEqual(sf["suppression_reason"], "guarded_suppressed")
            self.assertIn("AppliedThemeState", sf["guard_signals"])
            self.assertIn("early_return_is_current", sf["guard_signals"])
            self.assertIn("ptr_eq", sf["guard_signals"])
            self.assertIn("eq_preset", sf["guard_signals"])

    def test_class2_mixed_guarded_and_unguarded_defs_stay_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/guarded.rs": """
pub fn apply_theme(ctx: &Ctx, preset: u32) {
    if is_current { return; }
    set_it(ctx, preset);
}
""",
                    "crates/demo/src/unguarded.rs": """
pub fn apply_theme(ctx: &Ctx, preset: u32) {
    set_it(ctx, preset);
}
""",
                    "crates/demo/src/app.rs": """
pub fn frame(ctx: &Ctx) {
    apply_theme(ctx, 1);
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["egui_apply_theme"]
            self.assertEqual(cat["count"], 1)
            self.assertEqual(cat["suppressed_count"], 0)

    def test_class3_mass_properties_lazy_cached_suppressed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/phys.rs": """
pub fn step(&mut self, co: &Collider, id: usize) {
    let _v1 = self.vols.get(&id).copied().unwrap_or_else(|| {
        let raw = co.shape().mass_properties(1.0).mass();
        self.vols.insert(id, raw);
        raw
    });
    let _v2 = self.vols.entry(id).or_insert_with(|| {
        co.shape().mass_properties(1.0).mass()
    });
    let _v3 = co.shape().mass_properties(1.0).mass();
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["rapier_mass_properties_in_step"]
            self.assertEqual(cat["count"], 1, f"expected 1 live hit, got: {cat['findings']}")
            self.assertEqual(cat["suppressed_count"], 2, f"expected 2 suppressed, got: {cat['suppressed_findings']}")
            reasons = {sf["suppression_reason"] for sf in cat["suppressed_findings"]}
            self.assertEqual(reasons, {"cached_suppressed"})

    def test_strict_categories_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sup_root = Path(tmp) / "suppressed_only"
            _write_crate_files(
                sup_root,
                {
                    "crates/demo/src/theme.rs": """
pub fn apply_theme(ctx: &Ctx, preset: u32) {
    let is_current = state.preset == preset;
    if is_current {
        return;
    }
    rebuild(ctx, preset);
}
""",
                    "crates/demo/src/lib.rs": """
pub fn render(ctx: &Ctx, l: &Line, co: &Collider, id: usize) {
    crate::theme::apply_theme(ctx, 1);
    let _s = &creases.nodes[l.nodes.clone()];
}
pub fn step(&mut self, co: &Collider, id: usize) {
    let _v = self.vols.get(&id).copied().unwrap_or_else(|| {
        co.shape().mass_properties(1.0).mass()
    });
}
""",
                },
            )
            rc, out, err = self._run_cli(
                sup_root,
                "--strict-categories",
                "egui_nodes_clone,egui_apply_theme,rapier_mass_properties_in_step,egui_input_clone",
                "--json",
                "-",
            )
            self.assertEqual(rc, 0, f"expected exit 0 on suppressed-only, stderr={err}")
            data = json.loads(out)
            self.assertEqual(data["scan_stats"]["total_findings"], 0)
            self.assertEqual(data["scan_stats"]["total_suppressed"], 3)

            # Now introduce one real violation -> exit 1
            live_root = Path(tmp) / "with_violation"
            _write_crate_files(
                live_root,
                {
                    "crates/demo/src/lib.rs": """
pub fn render(ui: &Ui, app: &App) {
    let _ = app.nodes.clone();
}
""",
                },
            )
            rc2, _out2, err2 = self._run_cli(
                live_root,
                "--strict-categories",
                "egui_nodes_clone,egui_apply_theme,rapier_mass_properties_in_step",
                "--json",
                "-",
            )
            self.assertEqual(rc2, 1)
            self.assertIn("egui_nodes_clone=1", err2)

    def test_lexical_masking_and_cfg_test_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/lib.rs": """
// app.nodes.clone()
/* /* nested */ app.nodes.clone() */
pub fn ok() {
    let _s = r#"app.nodes.clone()"#;
    let _c = 'a';
}
#[cfg(test)]
mod tests {
    fn t(ui: &Ui, app: &App) {
        let _ = ui.input(|i| i.clone());
        let _ = app.nodes.clone();
    }
}
""",
                },
            )
            report = v2.scan_workspace(root)
            self.assertEqual(report["summary_counts"]["egui_nodes_clone"], 0)
            self.assertEqual(report["summary_counts"]["egui_input_clone"], 0)

    def test_repro1_cross_crate_range_does_not_leak_and_vec_for_in_stays_live(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/a/src/creases.rs": """
struct Line {
    pub nodes: std::ops::Range<usize>,
}
fn grow(line: &Line, out: &mut [f32]) {
    for i in line.nodes.clone() {
        let _x = out[i];
    }
}
""",
                    "crates/b/src/real_vec.rs": """
struct Mesh {
    pub nodes: Vec<usize>,
}
fn render(mesh: &Mesh, out: &[f32]) {
    let _one = [mesh.nodes.clone()];
    for i in mesh.nodes.clone() {
        let _x = out[i];
    }
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["egui_nodes_clone"]
            live_files = [f["file"] for f in cat["findings"]]
            sup_files = [f["file"] for f in cat["suppressed_findings"]]
            self.assertEqual(
                live_files.count("crates/b/src/real_vec.rs"),
                2,
                f"expected both Vec clones in crate b to stay live: {cat['findings']}",
            )
            self.assertEqual(
                sup_files,
                ["crates/a/src/creases.rs"],
                f"expected only same-file Range clone suppressed: {cat['suppressed_findings']}",
            )

    def test_repro2_unrelated_early_return_and_preset_eq_does_not_suppress_apply_theme(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/theme.rs": """
pub fn apply_theme(ctx: &egui::Context, preset: ThemePreset) {
    if ctx.is_shutting_down() {
        return;
    }
    let _same = state.preset == preset;
    rebuild(ctx, preset);
}
""",
                    "crates/demo/src/ui.rs": """
pub fn render(ui: &egui::Ui, preset: ThemePreset) {
    crate::theme::apply_theme(ui.ctx(), preset);
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["egui_apply_theme"]
            self.assertEqual(cat["count"], 1, f"expected live finding: {cat['findings']}")
            self.assertEqual(cat["suppressed_count"], 0, f"unexpected suppression: {cat['suppressed_findings']}")

    def test_repro2_negated_is_current_early_return_does_not_suppress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/theme.rs": """
pub fn apply_theme(ctx: &egui::Context, preset: ThemePreset) {
    if !is_current {
        return;
    }
    rebuild(ctx, preset);
}
""",
                    "crates/demo/src/ui.rs": """
pub fn render(ui: &egui::Ui, preset: ThemePreset) {
    crate::theme::apply_theme(ui.ctx(), preset);
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["egui_apply_theme"]
            self.assertEqual(cat["count"], 1)
            self.assertEqual(cat["suppressed_count"], 0)

    def test_repro3_bare_unwrap_or_else_and_unclosed_paren_do_not_suppress_mass_properties(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_crate_files(
                root,
                {
                    "crates/demo/src/phys.rs": """
pub fn step(&mut self, co: &Collider, override_mass: Option<f32>) {
    let _m1 = override_mass.unwrap_or_else(|| co.shape().mass_properties(1.0).mass());
    let _m2 = self.vols.get(&1).copied().unwrap_or_else(|| {
        co.shape().mass_properties(1.0).mass()
    });
}
""",
                },
            )
            report = v2.scan_workspace(root)
            cat = report["categories"]["rapier_mass_properties_in_step"]
            self.assertEqual(cat["count"], 1, f"expected bare unwrap_or_else live: {cat['findings']}")
            self.assertEqual(cat["suppressed_count"], 1, f"expected get..unwrap_or_else suppressed: {cat['suppressed_findings']}")
            self.assertEqual(cat["suppressed_findings"][0]["cache_pattern"], "get_unwrap_or_else")

            # Direct helper check: unclosed paren (close_p_global == -1) must NOT suppress
            broken = "let v = self.vols.get(&1).copied().unwrap_or_else(|| {\n    co.shape().mass_properties(1.0).mass();\n"
            ctx = v2.build_code_context(broken)
            mp_off = broken.index(".mass_properties(")
            reason, detail = v2._classify_mass_properties_cache(broken, mp_off, ctx, 2)
            self.assertIsNone(reason, f"unclosed paren must not suppress, got {(reason, detail)}")


if __name__ == "__main__":
    unittest.main()
