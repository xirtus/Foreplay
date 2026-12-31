#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for scripts/frame_call_xray.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import frame_call_xray as xray  # noqa: E402

CLI = SCRIPTS_DIR / "frame_call_xray.py"


def _write(base: Path, rel: str, text: str) -> Path:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


class TestLexicalAndTestMasking(unittest.TestCase):
    def test_comments_strings_raw_strings_and_lifetimes_preserved(self) -> None:
        src = r'''
// queue.submit(commented);
/// queue.write_buffer(doc_commented);
/* queue.submit(block); /* nested queue.submit(inner); */ end */
pub fn draw<'a>(queue: &'a Queue, s: &'static str) -> char {
    let a = "queue.submit(str)";
    let b = r#"device.poll(raw); create_bind_group(raw)"#;
    let c = br#"world.query::<()>();"#;
    let d = 'q';
    let e = '\n';
    let bar = "still_ignored_queue.submit()";
    let _ = (s, a, b, c, d, e, bar);
    queue.submit(cmd);
}
'''
        clean = xray.strip_rust_lexical(src)
        self.assertEqual(clean.count("\n"), src.count("\n"))
        self.assertEqual(clean.count("queue.submit("), 1)
        self.assertEqual(clean.count("queue.write_buffer("), 0)
        self.assertEqual(clean.count("device.poll("), 0)
        self.assertEqual(clean.count("create_bind_group("), 0)
        self.assertEqual(clean.count("world.query::<"), 0)
        # Lifetimes must remain intact so parser context isn't corrupted.
        self.assertIn("'a", clean)
        self.assertIn("'static", clean)

    def test_cfg_test_masking_keeps_non_test_and_not_test(self) -> None:
        src = """
pub fn render_frame(queue: &Queue) {
    queue.submit(cmd);
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    fn t(queue: &Queue) {
        queue.submit(fake);
    }
}

#[cfg(all(feature = "gpu", test))]
fn extra_test(queue: &Queue) {
    queue.submit(fake2);
}

#[cfg(not(test))]
fn prod_only(queue: &Queue) {
    queue.submit(real);
}

#[test]
#[ignore = "mounted"]
fn bare_test(queue: &Queue) {
    queue.submit(bare_fake);
}
"""
        clean = xray.strip_rust_lexical(src)
        masked, n_masked = xray.mask_cfg_test_items(clean)
        self.assertEqual(n_masked, 3)
        self.assertEqual(masked.count("\n"), src.count("\n"))
        self.assertEqual(masked.count("queue.submit("), 2)

    def test_result_generic_return_type_fn_span(self) -> None:
        src = """
pub fn execute_soma_hologram_pass(&mut self, queue: &Queue) -> Result<(), MyError> {
    queue.submit([]);
    Ok(())
}
"""
        clean = xray.strip_rust_lexical(src)
        ctx = xray.build_code_context(clean)
        pos = clean.index("queue.submit(")
        self.assertEqual(ctx.fn_at(pos), "execute_soma_hologram_pass")

    def test_impl_for_is_not_treated_as_loop(self) -> None:
        src = """
impl MyTrait for MyType {
    fn system_update(world: &mut World) {
        world.query::<&Pos>();
    }
}
fn hot_loop(world: &mut World) {
    for _ in 0..4 {
        world.query::<&Pos>();
    }
}
"""
        clean = xray.strip_rust_lexical(src)
        ctx = xray.build_code_context(clean)
        pos1 = clean.index("world.query::<")
        pos2 = clean.index("world.query::<", pos1 + 1)
        self.assertFalse(ctx.in_loop_at(pos1))
        self.assertEqual(ctx.fn_at(pos1), "system_update")
        self.assertTrue(ctx.in_loop_at(pos2))
        self.assertEqual(ctx.fn_at(pos2), "hot_loop")


class TestWorkspaceDetectorsAndCLI(unittest.TestCase):
    def _build_synthetic_workspace(self, tmp: Path) -> None:
        _write(
            tmp,
            "Cargo.toml",
            """
[workspace.dependencies]
# bevy_reflect = "commented"
bevy_ecs = { version = "0.20.1", features = ["std", "bevy_reflect"] }
rapier3d = { version = "0.36.1", features = ["enhanced-determinism"] }
""",
        )
        _write(
            tmp,
            "crates/fake-render/src/lib.rs",
            """
pub mod rays_house;
#[cfg(test)]
mod unit_only;

pub fn execute_frame(queue: &Queue, device: &Device, encoder: &mut Encoder, pool: &mut Pool) {
    // comment create_texture(ignored)
    let _msg = "queue.submit(ignored)";
    let mut cpass = encoder.begin_compute_pass(&Default::default());
    cpass.dispatch_workgroups(1, 1, 1);
    let _rpass = encoder.begin_render_pass(&Default::default());
    queue.write_buffer(&buf, 0, &bytes);
    queue.write_texture(dst, &bytes, layout, size);
    pool.write_slice(device, queue, "x", &bytes);
    let _bg = device.create_bind_group(&desc);
    let _b1 = device.create_buffer_init(&desc);
    let _b2 = device.create_buffer(&desc);
    let _tex = device.create_texture(&desc);
    let _s = device.push_error_scope(Filter::Validation);
    let _ = device.poll(PollType::Wait);
    let _ = pollster::block_on(fut);
    queue.submit([encoder.finish()]);
}

#[cfg(test)]
mod tests {
    fn hidden() {
        queue.submit([]);
        let _bg = device.create_bind_group(&desc);
    }
}
""",
        )
        _write(
            tmp,
            "crates/fake-render/src/unit_only.rs",
            """
pub fn helper_in_cfg_test_mod() {
    queue.submit([]);
}
""",
        )
        _write(
            tmp,
            "crates/fake-render/tests/integration.rs",
            """
#[test]
fn it_runs() {
    queue.submit([]);
}
""",
        )
        _write(
            tmp,
            "crates/fake-render/src/rays_house/pipeline.rs",
            """
pub struct Pipe {
    ht_cached_bg: Option<BindGroup>,
    soma_lobe: Lobe,
}
impl Pipe {
    pub fn new() -> Self {
        Self {
            ht_cached_bg: None,
            soma_lobe: Lobe::zeroed(),
        }
    }
    pub fn handle_table_bind_group(&self) -> Option<&BindGroup> {
        self.ht_cached_bg.as_ref()
    }
    pub fn execute(&mut self, pass: &mut Pass) {
        if self.ht_cached_bg.is_none() {
            self.ht_cached_bg = Some(bg);
        }
        let (lobe, _rmse) = Lobe::pack_from_samples(&samples, 1.0, 4);
        self.soma_lobe = lobe;
        pass.dispatch_workgroups(1, 1, 1);
    }
}
""",
        )
        _write(
            tmp,
            "crates/fake-sim/src/lib.rs",
            """
pub fn tick_ecs(world: &mut World) {
    if let Some(q) = world.remove_resource::<EventQ>() {
        world.insert_resource(q);
    }
    for _ in 0..2 {
        let _ = world.query::<&Comp>();
    }
}
""",
        )
        _write(
            tmp,
            "crates/fake-phys/src/lib.rs",
            """
impl Backend {
    pub fn step(&mut self, dt: f32) {
        let _v = co.shape().mass_properties(1.0).mass();
        Hotswap::swap_to_port_faithful(&self.space, &mut self.world);
    }
    pub fn extract_state(&self) {
        Hotswap::swap_to_port_faithful(&self.space, &mut self.world);
    }
}
""",
        )
        _write(
            tmp,
            "crates/fake-editor/src/lib.rs",
            """
pub fn apply_theme(ctx: &Context) {}
pub fn show_ui(ui: &Ui, app: &App) {
    apply_theme(ui.ctx());
    let _inp = ui.input(|i| i.clone());
    let _nodes = app.nodes.clone();
    let _slice = &creases.nodes[l.nodes.clone()];
    let _delta = ImageDelta::full(img, opts);
    tex.set(color_img, opts);
}
""",
        )

    def test_all_categories_and_test_skipping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._build_synthetic_workspace(tmp)

            report = xray.scan_workspace(tmp, include_tests=False)
            c = report["summary_counts"]
            self.assertEqual(report["schema_version"], xray.SCHEMA_VERSION)
            self.assertEqual(c["queue_submit"], 1)
            self.assertEqual(c["begin_compute_pass"], 1)
            self.assertEqual(c["begin_render_pass"], 1)
            self.assertEqual(
                report["derived_estimates"]["metal_mtl_command_buffer_split_estimate"][
                    "estimated_mtl_command_buffers_2x"
                ],
                4,
            )
            self.assertEqual(c["queue_write_buffer"], 1)
            self.assertEqual(c["queue_write_texture"], 1)
            self.assertEqual(c["pool_write"], 1)
            self.assertEqual(c["create_bind_group"], 1)
            self.assertEqual(c["create_buffer_init"], 1)
            self.assertEqual(c["create_buffer"], 1)
            self.assertEqual(c["create_texture"], 1)
            self.assertEqual(c["device_poll"], 1)
            self.assertEqual(c["pollster_block_on"], 1)
            self.assertEqual(c["push_error_scope"], 1)
            self.assertEqual(c["ecs_remove_insert_resource"], 1)
            self.assertEqual(c["ecs_world_query"], 1)
            self.assertEqual(report["categories"]["ecs_world_query"]["in_loop_count"], 1)
            self.assertEqual(c["cargo_bevy_reflect_global"], 1)
            self.assertEqual(c["cargo_rapier_enhanced_determinism"], 1)
            # Only the call inside step(), NOT extract_state()
            self.assertEqual(c["rapier_swap_to_port_faithful_in_step"], 1)
            self.assertEqual(
                report["categories"]["rapier_swap_to_port_faithful_in_step"]["meta"][
                    "total_non_test_calls"
                ],
                2,
            )
            self.assertEqual(c["rapier_mass_properties_in_step"], 1)
            self.assertEqual(c["egui_input_clone"], 1)
            self.assertEqual(c["egui_nodes_clone"], 1)
            # Call site counted, fn definition excluded
            self.assertEqual(c["egui_apply_theme"], 1)
            self.assertEqual(c["egui_image_delta_full"], 1)
            self.assertEqual(c["egui_set_color_img"], 1)
            # rays_house honesty checks
            self.assertEqual(c["rayshouse_soma_lobe_dead_bake"], 1)
            self.assertTrue(report["derived_estimates"]["rayshouse_honesty"]["soma_lobe_dead_bake"])
            self.assertEqual(c["rayshouse_ht_cached_bg_usage"], 5)
            self.assertEqual(
                report["derived_estimates"]["rayshouse_honesty"]["ht_cached_bg_real_reads"], 0
            )
            self.assertEqual(c["rayshouse_dispatch_1x1x1"], 1)
            self.assertEqual(report["scan_stats"]["files_skipped_tests"], 2)

            # With --include-tests, hidden #[cfg(test)], unit_only.rs, and tests/integration.rs appear.
            with_tests = xray.scan_workspace(tmp, include_tests=True)
            self.assertEqual(with_tests["summary_counts"]["queue_submit"], 4)
            self.assertEqual(with_tests["summary_counts"]["create_bind_group"], 2)

    def test_cli_baseline_delta_fail_on_regression_and_strict_categories(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._build_synthetic_workspace(tmp)
            base_json = tmp / "baseline.json"
            cur_json = tmp / "current.json"
            cur_md = tmp / "current.md"

            res = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--root",
                    str(tmp),
                    "--json",
                    str(base_json),
                    "--markdown",
                    str(cur_md),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(base_json.is_file())
            self.assertTrue(cur_md.is_file())
            md_text = cur_md.read_text(encoding="utf-8")
            self.assertIn("MTLCommandBuffer", md_text)
            self.assertIn("StagingBuffer::new", md_text)

            # Same tree vs baseline with --fail-on-regression passes (exit 0).
            ok = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--root",
                    str(tmp),
                    "--baseline",
                    str(base_json),
                    "--fail-on-regression",
                    "--json",
                    str(cur_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            ok_data = json.loads(cur_json.read_text(encoding="utf-8"))
            self.assertEqual(ok_data["baseline_delta"]["total_delta"], 0)
            self.assertEqual(ok_data["baseline_delta"]["regressions"], [])

            # Add one more queue.submit() -> regression exits 1!
            lib_rs = tmp / "crates/fake-render/src/lib.rs"
            lib_rs.write_text(
                lib_rs.read_text(encoding="utf-8")
                + "\npub fn extra(queue: &Queue) { queue.submit([]); }\n",
                encoding="utf-8",
            )
            reg = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--root",
                    str(tmp),
                    "--baseline",
                    str(base_json),
                    "--fail-on-regression",
                    "--json",
                    str(cur_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(reg.returncode, 1)
            self.assertIn("queue_submit", reg.stderr)
            reg_data = json.loads(cur_json.read_text(encoding="utf-8"))
            self.assertEqual(reg_data["baseline_delta"]["per_category"]["queue_submit"]["delta"], 1)

            # Strict filter excluding queue_submit passes cleanly!
            strict_ok = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--root",
                    str(tmp),
                    "--baseline",
                    str(base_json),
                    "--fail-on-regression",
                    "--strict-categories",
                    "begin_compute_pass,egui_input_clone",
                    "--json",
                    str(cur_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(strict_ok.returncode, 0, strict_ok.stderr)
            strict_data = json.loads(cur_json.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(strict_data["categories"].keys()),
                ["begin_compute_pass", "egui_input_clone"],
            )

            # Unknown category exits 2.
            bad = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--root",
                    str(tmp),
                    "--strict-categories",
                    "nonexistent_key",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, 2)

    def test_diff_svg_overview_and_delta_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._build_synthetic_workspace(tmp)
            base_json = tmp / "base.json"
            overview_svg = tmp / "overview.svg"
            delta_svg = tmp / "delta.svg"

            res = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--root",
                    str(tmp),
                    "--json",
                    str(base_json),
                    "--diff-svg",
                    str(overview_svg),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            ov_text = overview_svg.read_text(encoding="utf-8")
            ov_root = ET.fromstring(ov_text)
            self.assertTrue(ov_root.tag.endswith("svg"))
            self.assertIn("#0a0b0f", ov_text)
            self.assertIn("#e5b85b", ov_text)
            self.assertIn("#5ce1e6", ov_text)
            self.assertIn("Workspace Overview", ov_text)
            self.assertIn("begin_compute_pass", ov_text)
            self.assertIn("rayshouse_ht_cached_bg_usage", ov_text)

            # Mutate workspace: +1 queue_submit (regression), -1 egui_input_clone (improvement).
            lib_rs = tmp / "crates/fake-render/src/lib.rs"
            lib_rs.write_text(
                lib_rs.read_text(encoding="utf-8")
                + "\npub fn extra(queue: &Queue) { queue.submit([]); }\n",
                encoding="utf-8",
            )
            ed_rs = tmp / "crates/fake-editor/src/lib.rs"
            ed_rs.write_text(
                ed_rs.read_text(encoding="utf-8").replace(
                    "let _inp = ui.input(|i| i.clone());",
                    "let _inp = ui.input(|i| i.pointer.hover_pos());",
                ),
                encoding="utf-8",
            )
            dres = subprocess.run(
                [
                    sys.executable,
                    str(CLI),
                    "--root",
                    str(tmp),
                    "--baseline",
                    str(base_json),
                    "--diff-svg",
                    str(delta_svg),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(dres.returncode, 0, dres.stderr)
            d_text = delta_svg.read_text(encoding="utf-8")
            d_root = ET.fromstring(d_text)
            self.assertTrue(d_root.tag.endswith("svg"))
            self.assertIn("Baseline Delta", d_text)
            self.assertIn("+1", d_text)
            self.assertIn("-1", d_text)
            self.assertIn("1 improved, 1 regressed", d_text)

    def test_g14_ctx_input_clone_and_tight_remove_insert_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _write(
                tmp,
                "crates/fake-editor/src/lib.rs",
                """
pub fn show_panel(ui: &Ui, ctx: &Context) {
    let _a = ui.input(|i| i.clone());
    let _b = ctx.input(|input| input.clone());
    let _c = ui.ctx().input(|c| c.clone());
    let _d = other.input(|x| x.clone());
    let _e = ctx.input(|i| i.modifiers);
}
""",
            )
            _write(
                tmp,
                "crates/fake-sim/src/lib.rs",
                """
pub fn tick_mixed(world: &mut World) {
    // 1. Nested turbofish + whitespace, matched by local var binding
    if let Some(mut queue) = world.remove_resource :: <SimEventQueue<PhysTalkCommand>>() {
        world.insert_resource(queue);
    }
    // 2. Non-turbofish remove with type annotation, matched by alias unwrap
    let wf_opt: Option<WorldField> = world.remove_resource ();
    if let Some(wf) = wf_opt {
        world.insert_resource(wf);
    }
    // 3. Matched by resource type expression
    let _old = world.remove_resource::<AlphaRes>();
    world.insert_resource(AlphaRes::default());
    // 4. Unrelated remove + insert MUST NOT pair
    let _dead = world.remove_resource::<GammaRes>();
    world.insert_resource(DeltaRes::default());
}
""",
            )
            report = xray.scan_workspace(tmp, include_tests=False)
            self.assertEqual(report["summary_counts"]["egui_input_clone"], 3)
            rem_cat = report["categories"]["ecs_remove_insert_resource"]
            self.assertEqual(rem_cat["count"], 3)
            self.assertEqual(rem_cat["meta"]["unpaired_remove_resource_count"], 1)
            types = [f["resource_type"] for f in rem_cat["findings"]]
            self.assertIn("SimEventQueue<PhysTalkCommand>", types)
            self.assertIn("Option<WorldField>", types)
            self.assertIn("AlphaRes", types)
            self.assertNotIn("GammaRes", types)


if __name__ == "__main__":
    unittest.main()
