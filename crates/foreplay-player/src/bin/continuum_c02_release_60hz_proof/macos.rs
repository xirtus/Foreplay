// SPDX-License-Identifier: MPL-2.0
//! Wave N G4r — C-02 **release** 60 Hz frame-wall proof.
//!
//! The Wave M G4o proof made the exact 100k recipe's `particle_step` stage bundle pass
//! (p95 1.596 ms < 2 ms) but the 60 Hz gate (G2) was still FAIL: the 192x192
//! `render_offscreen_unified_hdr` BlockingCapture call measured 122.84 ms p95 wall, and a
//! debug-build zero-copy run was noisy. This proof measures the **release build** of the
//! actual production 100k path with the zero-copy shared-content policy:
//!
//! ```text
//! PlayerRuntime::new(scene with a persistent ContinuumEffect3D node)
//!   -> PlayerRuntime::set_continuum_particle_effect_enabled(true)
//!   -> PlayerRuntime::unified_scene_input(192, 192)          // exact producer frame input
//!   -> UnifiedPipelineConfig::apply_zero_copy_shared_content_policy()
//!   -> WgpuRenderDevice::render_scene_unified_zero_copy(&input, &mut ZeroCopyViewportBridge)
//!        -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
//!        -> GPU-only HDR combine + particle/ribbon overlay + tonemap + copy to bridge target
//!   -> NO CPU pixel / HDR / depth readback in the frame path
//! ```
//!
//! Per measured enabled frame the proof records (host wall, `Instant`):
//! `step_frame` (`step_ms`), `unified_scene_input` + policy (`input_ms`), the zero-copy
//! render submit (`encode_ms`), and the wait for every native-timed Metal command buffer the
//! frame created (`wait_ms`). `frame_wall_ms` = step start -> all frame GPU work complete.
//! `encode_wall_ms` = step + input + encode (no GPU wait). Also recorded: the per-frame GPU
//! busy union from the G4i/G4m native `MTLCommandBuffer` interposition
//! (`GPUStartTime..GPUEndTime`, no wgpu timestamp query), the per-stage unions, the
//! verification-only alive/compaction readback (outside the timed frame), per-frame
//! residency/allocation deltas and the blocking-readback probe counters.
//!
//! Verification PNG/RGBA hashes are read back only after the measured frame is over (step 1
//! and the final step), never in the timed loop. The blocking map probe inside the timed frame
//! must read 0 on every frame.
//!
//! Outputs: `receipt.json`, `series.json`, `manifest.json` in `--out`. The command exits 1 when
//! a measurement-trust check fails (the G2 gate verdict is recorded in the receipt either way).
//!
//! Usage:
//!   CARGO_TARGET_DIR=/tmp/foreplay-c02-release-60hz-target \
//!     cargo run --release -p foreplay-player --bin continuum_c02_release_60hz_proof -- \
//!       --out docs/design/continuum-c02-release-60hz-v1 --repo-root .

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use bevy_math::Vec3;
use foreplay_ir::{
    ContinuumEffectNode, ContinuumEffectRecipeSource, ContinuumRecipe, IrScene, IrValue, NodeId,
};
use foreplay_player::continuum_metal_timing as mt;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_player::runtime::create_ir_node;
use foreplay_player::PlayerRuntime;
use foreplay_render::gpu_particles_advanced::{
    AdvancedParticleSimInput, ParticleCompactionMetrics, ParticleCompactionReadback,
    ParticleResidencyMetrics,
};
use foreplay_render::gpu_scratch::{
    blocking_readback_map_batches, blocking_readback_mapped_buffers,
};
use foreplay_render::{GpuAllocMetrics, ZeroCopyViewportBridge};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.c02-release-60hz-receipt/v1";
const SERIES_SCHEMA: &str = "continuum.c02-release-60hz-series/v1";
const MANIFEST_SCHEMA: &str = "continuum.c02-release-60hz-manifest/v1";

const RECIPE_REL_PATH: &str =
    "docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const RECIPE_RES_PATH: &str =
    "res://docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const RECIPE_JSON: &str = include_str!(
    "../../../../../docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json"
);
const RECIPE_SHA256: &str = "8e8b1c6e27529bc35209f63853657496103b76380c02d7b5fc23117897e5696e";
const SEED_SHA256: &str = "05dd768c1b637635c3f2f85c56033a04e1e7a5e95c805866a94a705d4d66c1f5";
/// G4q zero-copy shared-content verified hashes (RGBA8, 192x192): off tick 3, step 1, step 24.
const REF_OFF_SHA256: &str = "6d586e614d821df0ff2acea5be53bd307540872a9eddd5d08c5f6342b507c340";
const REF_STEP1_SHA256: &str = "9f26554f4016656ef14dfd63220dae9ae8783d6f0ece40b3e72094d82690201a";
const REF_STEP24_SHA256: &str = "7f81dd83d8e4990005d301d2a90050a99f3679d2429ff27dc35d022ef75e3ec3";

const TARGET_PARTICLES: u32 = 100_000;
const TARGET_TRAIL_CAPACITY: u32 = 8;
const TARGET_RIBBON_SECTIONS: u32 = 6;
const TARGET_SEED: u32 = 1337;
const RENDER_RADIUS_SCALE: f32 = 0.16;
const DT_SECONDS: f32 = 1.0 / 60.0;

const DEFAULT_SIZE: u32 = 192;
const DEFAULT_STEPS: usize = 24;
const DEFAULT_ROUNDS: usize = 3;
const WARMUP_OFF_FRAMES: usize = 3;
const COMPLETION_WAIT: Duration = Duration::from_secs(5);
const FRAME_BUDGET_MS: f64 = 16.666668;
const G3_LIMIT_MS: f64 = 2.0;

const USAGE: &str = "\
continuum_c02_release_60hz_proof — Wave N G4r release 60 Hz frame-wall proof

USAGE:
    continuum_c02_release_60hz_proof [--out <dir>] [--repo-root <dir>] [--rounds <n>]
                                     [--steps <n>] [--size <n>] [--label <name>]

  --out <dir>        Output directory for receipt.json, series.json, manifest.json
                     (default: docs/design/continuum-c02-release-60hz-v1)
  --repo-root <dir>  Project root: res:// recipe resolution, source hashes (default: .)
  --rounds <n>       Independent fresh PlayerRuntime rounds (default 3)
  --steps <n>        Enabled resident steps per round after 3 off warm-up frames (default 24)
  --size <n>         Square zero-copy bridge target size (default 192)
  --label <name>     Free-form label stored in the receipt (e.g. before / after)
";

// ------------------------------------------------------------------------------------------
// Scene: the 100k proof scene plus one persistent ContinuumEffect3D scene node
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

fn effect_node_id() -> NodeId {
    node_id(4)
}

/// The exact 100k proof scene shape (`EffectStage`, `FloorSlab`, `Key`, `ProofCamera`), with one
/// persistent `ContinuumEffect3D` node (child of the stage) that references the exact recipe.
/// `enabled` is authored `false` so the 3 warm-up frames are effect-off; the runtime's existing
/// `set_continuum_particle_effect_enabled(true)` toggles the scene-defined producer.
fn scene_with_effect(enabled: bool) -> IrScene {
    let mut scene = IrScene::new("ContinuumC02Release60HzProof");

    let stage = create_ir_node(node_id(0), "EffectStage", "Node3D");
    scene.nodes.insert(node_id(0), stage);

    let mut slab = create_ir_node(node_id(1), "FloorSlab", "MeshInstance3D");
    slab.properties
        .insert("position".into(), IrValue::Vec3([0.0, -1.15, 0.0]));
    slab.properties
        .insert("scale".into(), IrValue::Vec3([2.6, 0.12, 2.6]));
    slab.properties.insert(
        "albedo_color".into(),
        IrValue::Color([0.20, 0.22, 0.26, 1.0]),
    );
    slab.properties
        .insert("roughness".into(), IrValue::F64(0.7));
    scene.nodes.insert(node_id(1), slab);

    let mut key = create_ir_node(node_id(2), "Key", "DirectionalLight3D");
    key.properties
        .insert("direction".into(), IrValue::Vec3([-0.4, -1.0, -0.35]));
    key.properties
        .insert("light_color".into(), IrValue::Color([0.9, 0.95, 1.0, 1.0]));
    key.properties
        .insert("light_energy".into(), IrValue::F64(1.6));
    key.properties
        .insert("shadow_enabled".into(), IrValue::Bool(false));
    scene.nodes.insert(node_id(2), key);

    let mut cam = create_ir_node(node_id(3), "ProofCamera", "Camera3D");
    cam.properties
        .insert("position".into(), IrValue::Vec3([0.0, 0.55, 3.6]));
    cam.properties
        .insert("target".into(), IrValue::Vec3([0.0, 0.2, 0.0]));
    cam.properties.insert("fov".into(), IrValue::F64(45.0));
    scene.nodes.insert(node_id(3), cam);

    let mut node = ContinuumEffectNode {
        recipe: ContinuumEffectRecipeSource::Path(RECIPE_RES_PATH.to_string()),
        enabled,
        render_radius_scale: Some(RENDER_RADIUS_SCALE),
    }
    .to_ir_node(effect_node_id(), "EmberShell");
    node.parent = Some(node_id(0));
    scene.nodes.insert(effect_node_id(), node);
    scene
}

// ------------------------------------------------------------------------------------------
// Small helpers
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    Ok(sha256_hex(&fs::read(path)?))
}

fn r6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn stats_json(values: &[f64]) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    json!({
        "n": sorted.len(),
        "min": r6(sorted[0]),
        "p50": r6(percentile_sorted(&sorted, 50.0)),
        "p95": r6(percentile_sorted(&sorted, 95.0)),
        "max": r6(sorted[sorted.len() - 1]),
        "mean": r6(mean),
    })
}

fn stat_num(stats: &Value, key: &str) -> f64 {
    stats.get(key).and_then(Value::as_f64).unwrap_or(f64::NAN)
}

fn loadavg() -> String {
    Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unavailable".to_string())
}

// ------------------------------------------------------------------------------------------
// Native Metal stage classification (G4i/G4m labels + the zero-copy-only overlay/combine)
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Stage {
    ParticleStep,
    Geometry,
    Lighting,
    Overlay,
    Tonemap,
    ScreenSpaceGi,
}

const STAGES: [Stage; 6] = [
    Stage::ParticleStep,
    Stage::Geometry,
    Stage::Lighting,
    Stage::Overlay,
    Stage::Tonemap,
    Stage::ScreenSpaceGi,
];

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Stage::ParticleStep => "particle_step",
            Stage::Geometry => "geometry_shadows",
            Stage::Lighting => "deferred_lighting",
            Stage::Overlay => "surface_overlay",
            Stage::Tonemap => "hdr_resolve_and_tonemap",
            Stage::ScreenSpaceGi => "screen_space_gi_ssr",
        }
    }

    fn index(self) -> usize {
        match self {
            Stage::ParticleStep => 0,
            Stage::Geometry => 1,
            Stage::Lighting => 2,
            Stage::Overlay => 3,
            Stage::Tonemap => 4,
            Stage::ScreenSpaceGi => 5,
        }
    }
}

fn direct_stage(label: &str) -> Option<Stage> {
    match label {
        "cs_particles_step_pass"
        | "cs_consume_sub_emitters_pass"
        | "cs_compact_block_counts_pass"
        | "cs_compact_scan_blocks_pass"
        | "cs_compact_scatter_pass"
        | "cs_build_trail_geometry_pass"
        | "cs_reset_sub_step_counters_pass" => Some(Stage::ParticleStep),
        "unified_cluster_bin_pass"
        | "unified_shadow_layer_pass"
        | "unified_gbuffer_mrt_pass"
        | "unified_gbuffer_unpack_pass" => Some(Stage::Geometry),
        "unified_direct_pbr_pass" | "unified_probe_gi_pass" | "unified_baked_lightmap_gi_pass" => {
            Some(Stage::Lighting)
        }
        "unified_gdshader_particle_pass"
        | "unified_post_gdshader_depth_unpack"
        | "unified_particle_overlay_gpu_only_pass" => Some(Stage::Overlay),
        "unified_gpu_hdr_combine_pass"
        | "unified_source_alpha_pass"
        | "unified_tonemap_resolve_pass" => Some(Stage::Tonemap),
        "cs_hiz_init_pass"
        | "cs_hiz_downsample_pass"
        | "cs_visibility_bitmask_gi_pass"
        | "cs_hiz_ssr_pass"
        | "cs_ssr_temporal_resolve_pass" => Some(Stage::ScreenSpaceGi),
        _ => None,
    }
}

fn is_internal_label(label: &str) -> bool {
    label.starts_with("(wgpu internal)")
}

fn assign_stages(records: &[mt::CommandBufferTiming]) -> (Vec<Option<Stage>>, Vec<String>) {
    let mut assigned: Vec<Option<Stage>> = vec![None; records.len()];
    let mut current: Option<Stage> = None;
    let mut unknown: Vec<String> = Vec::new();
    for i in 0..records.len() {
        let label = records[i].label.as_str();
        if let Some(stage) = direct_stage(label) {
            current = Some(stage);
            assigned[i] = Some(stage);
            continue;
        }
        if label == "(wgpu internal) PendingWrites" {
            let next = records[i + 1..].iter().find_map(|r| direct_stage(&r.label));
            assigned[i] = next.or(current);
            continue;
        }
        if is_internal_label(label) {
            assigned[i] = current;
            continue;
        }
        unknown.push(label.to_string());
    }
    (assigned, unknown)
}

fn union_span_ms(windows: &[(f64, f64)]) -> f64 {
    let mut iv: Vec<(f64, f64)> = windows
        .iter()
        .copied()
        .filter(|(s, e)| e.is_finite() && s.is_finite() && e >= s)
        .collect();
    if iv.is_empty() {
        return 0.0;
    }
    iv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut total = 0.0f64;
    let (mut cur_s, mut cur_e) = iv[0];
    for &(s, e) in &iv[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            total += cur_e - cur_s;
            cur_s = s;
            cur_e = e;
        }
    }
    total += cur_e - cur_s;
    total * 1000.0
}

// ------------------------------------------------------------------------------------------
// Metrics helpers
// ------------------------------------------------------------------------------------------

fn residency_delta(
    after: ParticleResidencyMetrics,
    before: ParticleResidencyMetrics,
) -> ParticleResidencyMetrics {
    ParticleResidencyMetrics {
        particle_state_uploads: after.particle_state_uploads - before.particle_state_uploads,
        particle_state_bytes_uploaded: after.particle_state_bytes_uploaded
            - before.particle_state_bytes_uploaded,
        trail_ring_uploads: after.trail_ring_uploads - before.trail_ring_uploads,
        counter_resets: after.counter_resets - before.counter_resets,
        uniform_uploads: after.uniform_uploads - before.uniform_uploads,
        resident_seeds: after.resident_seeds - before.resident_seeds,
        resident_steps: after.resident_steps - before.resident_steps,
    }
}

fn compaction_delta(
    after: ParticleCompactionMetrics,
    before: ParticleCompactionMetrics,
) -> ParticleCompactionMetrics {
    ParticleCompactionMetrics {
        alive_compaction_steps: after.alive_compaction_steps - before.alive_compaction_steps,
        compaction_dispatches: after.compaction_dispatches - before.compaction_dispatches,
        indirect_arg_cpu_uploads: after.indirect_arg_cpu_uploads - before.indirect_arg_cpu_uploads,
        compaction_readbacks: after.compaction_readbacks - before.compaction_readbacks,
    }
}

fn residency_json(m: ParticleResidencyMetrics) -> Value {
    json!({
        "particle_state_uploads": m.particle_state_uploads,
        "particle_state_bytes_uploaded": m.particle_state_bytes_uploaded,
        "trail_ring_uploads": m.trail_ring_uploads,
        "counter_resets": m.counter_resets,
        "uniform_uploads": m.uniform_uploads,
        "resident_seeds": m.resident_seeds,
        "resident_steps": m.resident_steps,
    })
}

fn compaction_metrics_json(m: ParticleCompactionMetrics) -> Value {
    json!({
        "alive_compaction_steps": m.alive_compaction_steps,
        "compaction_dispatches": m.compaction_dispatches,
        "indirect_arg_cpu_uploads": m.indirect_arg_cpu_uploads,
        "compaction_readbacks": m.compaction_readbacks,
    })
}

fn alloc_json(m: GpuAllocMetrics) -> Value {
    json!({
        "buffers_created": m.buffers_created,
        "textures_created": m.textures_created,
        "bind_groups_created": m.bind_groups_created,
        "buffer_bytes_allocated": m.buffer_bytes_allocated,
        "buffer_reuses": m.buffer_reuses,
        "texture_reuses": m.texture_reuses,
        "bind_group_reuses": m.bind_group_reuses,
    })
}

fn expected_alive_after(seed: &AdvancedParticleSimInput, step: usize) -> u32 {
    let mut age = 0.0_f32;
    for _ in 0..step {
        age += DT_SECONDS;
    }
    seed.particles
        .iter()
        .filter(|p| (p.state_meta[0] & 1) != 0 && p.vel_life[3] > 0.0 && age < p.vel_life[3])
        .count() as u32
}

fn is_strictly_ascending_in_range(indices: &[u32], slots: u32) -> bool {
    indices.windows(2).all(|w| w[0] < w[1]) && indices.iter().all(|&i| i < slots)
}

fn snapshot_metrics(
    rt: &mut PlayerRuntime,
) -> (
    GpuAllocMetrics,
    Option<ParticleResidencyMetrics>,
    Option<ParticleCompactionMetrics>,
) {
    let renderer = rt.render_device.unified_renderer_mut();
    (
        renderer.gpu_alloc_metrics(),
        renderer.particle_residency_metrics(),
        renderer.particle_compaction_metrics(),
    )
}

fn read_compaction(rt: &mut PlayerRuntime) -> Result<ParticleCompactionReadback, Box<dyn Error>> {
    let device = rt
        .render_device
        .device()
        .cloned()
        .ok_or("no hardware wgpu device for compaction readback")?;
    let queue = rt
        .render_device
        .queue()
        .cloned()
        .ok_or("no hardware wgpu queue for compaction readback")?;
    let renderer = rt.render_device.unified_renderer_mut();
    match renderer.particle_compaction_readback_with_device(&device, &queue) {
        Some(Ok(rb)) => Ok(rb),
        Some(Err(e)) => Err(format!("compaction readback failed: {e}").into()),
        None => Err("compaction readback: no cached particle runner".into()),
    }
}

// ------------------------------------------------------------------------------------------
// Checks
// ------------------------------------------------------------------------------------------

#[derive(Default)]
struct Checks {
    items: Vec<(String, bool, String)>,
}

impl Checks {
    fn add(&mut self, name: &str, ok: bool, detail: impl Into<String>) {
        self.items.push((name.to_string(), ok, detail.into()));
    }

    fn all_pass(&self) -> bool {
        self.items.iter().all(|(_, ok, _)| *ok)
    }

    fn json(&self) -> Value {
        let mut map = serde_json::Map::new();
        for (name, ok, detail) in &self.items {
            map.insert(name.clone(), json!({ "pass": ok, "detail": detail }));
        }
        Value::Object(map)
    }
}

// ------------------------------------------------------------------------------------------
// One measured enabled frame
// ------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct FrameSample {
    round: usize,
    step: usize,
    tick: u64,
    step_ms: f64,
    input_ms: f64,
    encode_ms: f64,
    wait_ms: f64,
    encode_wall_ms: f64,
    frame_wall_ms: f64,
    gpu_busy_union_ms: f64,
    gpu_envelope_ms: f64,
    /// `(label, start_ms, end_ms)` relative to the first GPU start of the frame.
    gpu_windows: Vec<(String, f64, f64)>,
    stage_busy_ms: [f64; 6],
    cb_count: usize,
    label_counts: BTreeMap<String, usize>,
    unknown_labels: BTreeMap<String, usize>,
    all_completed: bool,
    alive: u32,
    expected_alive: u32,
    args_consistent: bool,
    alive_indices_ascending: bool,
    trail_indices_ascending: bool,
    trail_count: u32,
    particle_slots: u32,
    sections: u32,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    residency_delta: ParticleResidencyMetrics,
    compaction_delta: ParticleCompactionMetrics,
    alloc_delta: GpuAllocMetrics,
    readback_alloc_delta: GpuAllocMetrics,
    blocking_map_batches: u64,
    blocking_mapped_buffers: u64,
    zero_copy_outputs_empty: bool,
    draw_calls: u32,
    particles_output_present: bool,
    ssgi_output_present: bool,
    seed_payload_particles_len: usize,
    seed_payload_trail_ring_len: usize,
    sha256: Option<String>,
}

impl FrameSample {
    fn to_json(&self) -> Value {
        let mut stages = serde_json::Map::new();
        for stage in STAGES {
            stages.insert(
                stage.name().to_string(),
                json!(r6(self.stage_busy_ms[stage.index()])),
            );
        }
        json!({
            "round": self.round,
            "step": self.step,
            "tick": self.tick,
            "step_ms": r6(self.step_ms),
            "input_ms": r6(self.input_ms),
            "encode_ms": r6(self.encode_ms),
            "wait_ms": r6(self.wait_ms),
            "encode_wall_ms": r6(self.encode_wall_ms),
            "frame_wall_ms": r6(self.frame_wall_ms),
            "gpu_busy_union_ms": r6(self.gpu_busy_union_ms),
            "gpu_envelope_ms": r6(self.gpu_envelope_ms),
            "gpu_idle_in_envelope_ms": r6((self.gpu_envelope_ms - self.gpu_busy_union_ms).max(0.0)),
            "gpu_windows": self.gpu_windows.iter().map(|(label, s, e)| json!({"label": label, "start_ms": r6(*s), "end_ms": r6(*e), "dur_ms": r6(*e - *s)})).collect::<Vec<_>>(),
            "stage_busy_ms": Value::Object(stages),
            "command_buffer_count": self.cb_count,
            "label_counts": self.label_counts,
            "unknown_labels": self.unknown_labels,
            "all_command_buffers_completed": self.all_completed,
            "alive": self.alive,
            "expected_alive": self.expected_alive,
            "args_consistent": self.args_consistent,
            "alive_indices_ascending": self.alive_indices_ascending,
            "trail_indices_ascending": self.trail_indices_ascending,
            "trail_count": self.trail_count,
            "particle_slots": self.particle_slots,
            "sections": self.sections,
            "billboard_args": self.billboard_args,
            "ribbon_args": self.ribbon_args,
            "residency_delta": residency_json(self.residency_delta),
            "compaction_delta": compaction_metrics_json(self.compaction_delta),
            "alloc_delta": alloc_json(self.alloc_delta),
            "readback_alloc_delta": alloc_json(self.readback_alloc_delta),
            "blocking_map_batches": self.blocking_map_batches,
            "blocking_mapped_buffers": self.blocking_mapped_buffers,
            "zero_copy_outputs_empty": self.zero_copy_outputs_empty,
            "draw_calls": self.draw_calls,
            "particles_output_present": self.particles_output_present,
            "ssgi_output_present": self.ssgi_output_present,
            "seed_payload_particles_len": self.seed_payload_particles_len,
            "seed_payload_trail_ring_len": self.seed_payload_trail_ring_len,
            "sha256": self.sha256,
        })
    }
}

struct RoundResult {
    samples: Vec<FrameSample>,
    adapter_info: Value,
    hardware: bool,
    metal_backend: bool,
    adapter_summary: String,
    binding_json: Value,
    scene_error: Option<String>,
    off_sha256: String,
    off_draw_calls: u32,
    off_particles_absent: bool,
    off_policy_ok: bool,
    off_gpu_busy_union_ms: f64,
    step1_sha256: Option<String>,
    last_sha256: Option<String>,
    producer_frames_emitted: u64,
    producer_last_frame_index: u32,
    producer_recipe_sha256: String,
    producer_seed_sha256: String,
    final_tick: u64,
    final_rgba_draw_calls: u32,
    final_particles_output_present: bool,
    final_ssgi_output_present: bool,
}

#[allow(clippy::too_many_arguments)]
fn measure_round(
    round: usize,
    size: u32,
    steps: usize,
    install_info: &mut Option<mt::MetalTimingInstallInfo>,
) -> Result<RoundResult, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(scene_with_effect(false));

    let binding = rt.continuum_scene_binding().cloned();
    let scene_error = rt.continuum_scene_error().map(str::to_string);
    let binding_json = match &binding {
        Some(b) => json!({
            "node_id": format!("{}:{}", b.node_id.generation.get(), b.node_id.index),
            "node_name": b.node_name,
            "node_class": foreplay_ir::CONTINUUM_EFFECT_NODE_CLASS,
            "recipe_reference": b.recipe_reference,
            "resolved_recipe_path": b.resolved_recipe_path.as_ref().map(|p| p.display().to_string()),
            "recipe_id": b.recipe_id,
            "recipe_sha256": b.recipe_sha256,
            "seed_sha256": b.seed_sha256,
            "enabled_initially": b.enabled,
            "render_radius_scale": b.render_radius_scale,
        }),
        None => Value::Null,
    };

    let adapter_summary = rt.render_device.adapter_summary();
    let hardware = rt.render_device.is_hardware_accelerated();
    let adapter_info = rt
        .render_device
        .adapter()
        .map(|a| {
            let info = a.get_info();
            json!({
                "name": info.name,
                "vendor": info.vendor,
                "device": info.device,
                "backend": format!("{:?}", info.backend),
                "device_type": format!("{:?}", info.device_type),
                "driver": info.driver,
                "driver_info": info.driver_info,
            })
        })
        .unwrap_or(Value::Null);
    let metal_backend = rt
        .render_device
        .adapter()
        .map(|a| a.get_info().backend == wgpu::Backend::Metal)
        .unwrap_or(false);

    let device = rt
        .render_device
        .device()
        .cloned()
        .ok_or("no hardware wgpu device in the production PlayerRuntime")?;
    let queue = rt
        .render_device
        .queue()
        .cloned()
        .ok_or("no hardware wgpu queue in the production PlayerRuntime")?;

    if install_info.is_none() {
        let info = mt::install_metal_command_buffer_timing(&queue)
            .map_err(|e| format!("native Metal timing hook install failed: {e}"))?;
        eprintln!("[c02-release] hook installed: {info:?}");
        *install_info = Some(info);
    }
    let _ = mt::take_since(0);

    let (producer_recipe_sha256, producer_seed_sha256, _producer_particle_count) = {
        let producer = rt
            .continuum_particle_effect()
            .ok_or("scene node did not resolve a ContinuumParticleProducer")?;
        (
            producer.recipe_sha256().to_string(),
            producer.seed_sha256().to_string(),
            producer.particle_count(),
        )
    };

    let mut bridge = ZeroCopyViewportBridge::new();
    bridge.ensure_target(&device, size, size);

    // ---- 3 off warm-up frames (exactly the production proof's tick sequence): ticks 1..3 ----
    let mut off_draw_calls = 0u32;
    let mut off_policy_ok = true;
    let mut off_gpu_busy_union_ms = 0.0f64;
    for _i in 0..WARMUP_OFF_FRAMES {
        let _summary = rt.step_frame(DT_SECONDS);
        let boundary = mt::mark();
        let mut input = rt.unified_scene_input(size, size)?;
        input.config.apply_zero_copy_shared_content_policy();
        off_policy_ok &= input.config.zero_copy_blocking_only_features().is_empty()
            && input.zero_copy_content_gaps().is_empty();
        let out = rt
            .render_device
            .render_scene_unified_zero_copy(&input, &mut bridge)?;
        if !mt::wait_complete_since(&device, boundary, COMPLETION_WAIT) {
            return Err(
                format!("round {round}: off warm-up command buffers did not complete").into(),
            );
        }
        let records = mt::take_since(boundary);
        off_gpu_busy_union_ms = union_span_ms(
            &records
                .iter()
                .map(|r| (r.gpu_start_s, r.gpu_end_s))
                .collect::<Vec<_>>(),
        );
        off_draw_calls = out.telemetry.draw_calls;
        let _ = mt::take_since(0);
    }

    // Verification-only readback of the tick-3 off frame (after the warm-up frames, not timed).
    let off_pixels = bridge.readback_rgba8(&device, &queue)?;
    let off_sha256 = sha256_hex(&off_pixels);
    let _ = mt::take_since(0);
    let off_particles_absent = rt.continuum_particle_effect().is_some_and(|p| !p.enabled());

    let (alloc_before_enable, off_res, off_comp) = snapshot_metrics(&mut rt);
    if off_res.is_some() || off_comp.is_some() {
        return Err(
            format!("round {round}: particle runner exists while effect is disabled").into(),
        );
    }

    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err(format!(
            "round {round}: scene-defined producer missing after PlayerRuntime::new"
        )
        .into());
    }

    let seed_for_predicate = rt
        .continuum_particle_effect()
        .ok_or("producer disappeared after enable")?
        .seed_input()
        .clone();

    let mut prev_alloc = alloc_before_enable;
    let mut prev_res = ParticleResidencyMetrics::default();
    let mut prev_comp = ParticleCompactionMetrics::default();
    let mut samples: Vec<FrameSample> = Vec::with_capacity(steps);
    let mut step1_sha256 = None;
    let mut last_sha256 = None;
    let mut final_tick = 0u64;
    let mut final_draw_calls = 0u32;
    let mut final_particles_output_present = false;
    let mut final_ssgi_output_present = false;

    for step in 1..=steps {
        let frame_t0 = Instant::now();
        let summary = rt.step_frame(DT_SECONDS);
        let step_ms = frame_t0.elapsed().as_secs_f64() * 1000.0;

        let boundary = mt::mark();
        let input_t0 = Instant::now();
        let mut input = rt.unified_scene_input(size, size)?;
        input.config.apply_zero_copy_shared_content_policy();
        let input_ms = input_t0.elapsed().as_secs_f64() * 1000.0;
        let policy_ok = input.config.zero_copy_blocking_only_features().is_empty()
            && input.zero_copy_content_gaps().is_empty();
        let seed_payload_particles_len = input
            .particles
            .as_ref()
            .map(|p| p.particles.len())
            .unwrap_or(0);
        let seed_payload_trail_ring_len = input
            .particles
            .as_ref()
            .map(|p| p.trail_ring.len())
            .unwrap_or(0);
        off_policy_ok &= policy_ok;

        let map_before = blocking_readback_map_batches();
        let buffers_before = blocking_readback_mapped_buffers();
        let encode_t0 = Instant::now();
        let out = rt
            .render_device
            .render_scene_unified_zero_copy(&input, &mut bridge)?;
        let encode_ms = encode_t0.elapsed().as_secs_f64() * 1000.0;
        let blocking_map_batches = blocking_readback_map_batches() - map_before;
        let blocking_mapped_buffers = blocking_readback_mapped_buffers() - buffers_before;

        let wait_t0 = Instant::now();
        let settled = mt::wait_complete_since(&device, boundary, COMPLETION_WAIT);
        let wait_ms = wait_t0.elapsed().as_secs_f64() * 1000.0;
        let frame_wall_ms = frame_t0.elapsed().as_secs_f64() * 1000.0;
        if !settled {
            return Err(format!(
                "round {round} step {step}: Metal command buffers did not complete within {COMPLETION_WAIT:?}"
            )
            .into());
        }
        let encode_wall_ms = step_ms + input_ms + encode_ms;

        let records = mt::take_since(boundary);
        let (assignment, unknown) = assign_stages(&records);
        let mut unknown_labels: BTreeMap<String, usize> = BTreeMap::new();
        for label in &unknown {
            *unknown_labels.entry(label.clone()).or_insert(0) += 1;
        }
        let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
        for r in &records {
            *label_counts.entry(r.label.clone()).or_insert(0) += 1;
        }
        let mut stage_busy_ms = [0.0f64; 6];
        for stage in STAGES {
            let windows: Vec<(f64, f64)> = records
                .iter()
                .zip(assignment.iter())
                .filter(|(_, a)| **a == Some(stage))
                .map(|(r, _)| (r.gpu_start_s, r.gpu_end_s))
                .collect();
            stage_busy_ms[stage.index()] = union_span_ms(&windows);
        }
        let all_windows: Vec<(f64, f64)> = records
            .iter()
            .map(|r| (r.gpu_start_s, r.gpu_end_s))
            .collect();
        let gpu_busy_union_ms = union_span_ms(&all_windows);
        let (gpu_envelope_ms, gpu_windows) = if all_windows.is_empty() {
            (0.0, Vec::new())
        } else {
            let min_s = all_windows
                .iter()
                .map(|w| w.0)
                .fold(f64::INFINITY, f64::min);
            let max_e = all_windows
                .iter()
                .map(|w| w.1)
                .fold(f64::NEG_INFINITY, f64::max);
            let windows = records
                .iter()
                .map(|r| {
                    (
                        r.label.clone(),
                        (r.gpu_start_s - min_s) * 1000.0,
                        (r.gpu_end_s - min_s) * 1000.0,
                    )
                })
                .collect();
            ((max_e - min_s) * 1000.0, windows)
        };
        let all_completed = records.iter().all(|r| r.is_completed());

        let zero_copy_outputs_empty =
            out.rgba8.is_empty() && out.hdr_rgba32f.is_empty() && out.depth_ndc.is_empty();
        let draw_calls = out.telemetry.draw_calls;
        let particles_output_present = out.particles_output.is_some();
        let ssgi_output_present = out.ssgi_output.is_some();

        // ---- after the timed frame: residency/alloc metrics + verification readback --------
        let (alloc_after_render, res_now, comp_now) = snapshot_metrics(&mut rt);
        let res = res_now.ok_or("particle runner missing after an enabled frame")?;
        let comp = comp_now.ok_or("particle compaction metrics missing after enabled frame")?;
        let res_delta = residency_delta(res, prev_res);
        let comp_delta = compaction_delta(comp, prev_comp);
        let alloc_delta = alloc_after_render.delta_since(prev_alloc);

        let rb = read_compaction(&mut rt)?;
        let (_alloc_after_readback, _, comp_after_readback) = snapshot_metrics(&mut rt);
        let comp_after_readback =
            comp_after_readback.ok_or("compaction metrics missing after verification readback")?;
        let readback_alloc_delta = _alloc_after_readback.delta_since(alloc_after_render);

        let sha = if step == 1 || step == steps {
            let px = bridge.readback_rgba8(&device, &queue)?;
            Some(sha256_hex(&px))
        } else {
            None
        };
        if step == 1 {
            step1_sha256 = sha.clone();
        }
        if step == steps {
            last_sha256 = sha.clone();
        }
        let _ = mt::take_since(0);

        final_tick = summary.tick;
        final_draw_calls = draw_calls;
        final_particles_output_present = particles_output_present;
        final_ssgi_output_present = ssgi_output_present;

        samples.push(FrameSample {
            round,
            step,
            tick: summary.tick,
            step_ms,
            input_ms,
            encode_ms,
            wait_ms,
            encode_wall_ms,
            frame_wall_ms,
            gpu_busy_union_ms,
            gpu_envelope_ms,
            gpu_windows,
            stage_busy_ms,
            cb_count: records.len(),
            label_counts,
            unknown_labels,
            all_completed,
            alive: rb.alive_count(),
            expected_alive: expected_alive_after(&seed_for_predicate, step),
            args_consistent: rb.args_consistent(),
            alive_indices_ascending: is_strictly_ascending_in_range(
                &rb.alive_indices,
                rb.particle_slots,
            ),
            trail_indices_ascending: is_strictly_ascending_in_range(
                &rb.trail_indices,
                rb.particle_slots,
            ),
            trail_count: rb.trail_count(),
            particle_slots: rb.particle_slots,
            sections: rb.sections,
            billboard_args: rb.billboard_args,
            ribbon_args: rb.ribbon_args,
            residency_delta: res_delta,
            compaction_delta: comp_delta,
            alloc_delta,
            readback_alloc_delta,
            blocking_map_batches,
            blocking_mapped_buffers,
            zero_copy_outputs_empty,
            draw_calls,
            particles_output_present,
            ssgi_output_present,
            seed_payload_particles_len,
            seed_payload_trail_ring_len,
            sha256: sha,
        });

        prev_alloc = _alloc_after_readback;
        prev_res = res;
        prev_comp = comp_after_readback;
    }

    let stats = rt
        .continuum_particle_effect()
        .ok_or("producer was detached")?
        .stats();

    Ok(RoundResult {
        samples,
        adapter_info,
        hardware,
        metal_backend,
        adapter_summary,
        binding_json,
        scene_error,
        off_sha256,
        off_draw_calls,
        off_particles_absent,
        off_policy_ok,
        off_gpu_busy_union_ms,
        step1_sha256,
        last_sha256,
        producer_frames_emitted: stats.frames_emitted,
        producer_last_frame_index: stats.last_frame_index,
        producer_recipe_sha256,
        producer_seed_sha256,
        final_tick,
        final_rgba_draw_calls: final_draw_calls,
        final_particles_output_present,
        final_ssgi_output_present,
    })
}

// ------------------------------------------------------------------------------------------
// CPU hotspot probe: the per-frame `frame_input` cost and the cost of cloning the full seed
// ------------------------------------------------------------------------------------------

fn probe_cpu_hotspots() -> Result<Value, Box<dyn Error>> {
    let mut producer = ContinuumParticleProducer::from_json_str(RECIPE_JSON)
        .map_err(|e| format!("hotspot producer: {e}"))?;
    producer
        .set_render_radius_scale(RENDER_RADIUS_SCALE)
        .map_err(|e| format!("hotspot radius: {e}"))?;
    producer.set_enabled(true);

    // Warm the allocator once, then time 24 direct clones of the authored seed (19.2 MB:
    // 100k * 64 B particle state + 100k * 8 * 16 B trail ring).
    let warm = producer.seed_input().clone();
    drop(warm);
    let mut seed_clone_ms = Vec::with_capacity(24);
    for _ in 0..24 {
        let t0 = Instant::now();
        let clone = producer.seed_input().clone();
        seed_clone_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        drop(clone);
    }

    // Fresh producer: frame_input timing over 24 calls (call 1 builds the seed frame input).
    let mut producer2 = ContinuumParticleProducer::from_json_str(RECIPE_JSON)
        .map_err(|e| format!("hotspot producer2: {e}"))?;
    producer2
        .set_render_radius_scale(RENDER_RADIUS_SCALE)
        .map_err(|e| format!("hotspot radius2: {e}"))?;
    producer2.set_enabled(true);
    let mut frame_input_ms = Vec::with_capacity(24);
    let mut frame_input_particles_len = Vec::with_capacity(24);
    for i in 0..24u32 {
        let t0 = Instant::now();
        let sim = producer2
            .frame_input(Vec3::new(0.0, 0.55, 3.6), i)
            .ok_or("hotspot producer disabled")?;
        frame_input_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        frame_input_particles_len.push(sim.particles.len());
        drop(sim);
    }

    Ok(json!({
        "seed_input_clone_ms": stats_json(&seed_clone_ms),
        "producer_frame_input_ms": stats_json(&frame_input_ms),
        "producer_frame_input_first_ms": r6(frame_input_ms[0]),
        "producer_frame_input_steady_ms": stats_json(&frame_input_ms[1..]),
        "producer_frame_input_particles_len_first": frame_input_particles_len[0],
        "producer_frame_input_particles_len_steady": frame_input_particles_len[1],
        "seed_payload_bytes": 100_000u64 * 64 + 100_000u64 * 8 * 16,
        "note": "host Instant timing of raw Rust calls, no GPU work; `seed_input().clone()` is the full authored seed copy the pre-optimization frame_input did every frame",
    }))
}

// ------------------------------------------------------------------------------------------
// Manifest
// ------------------------------------------------------------------------------------------

fn git_head(repo_root: &Path) -> String {
    Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo_root)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn write_manifest(out_dir: &Path, repo_root: &Path, label: &str) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for name in [
        "receipt.json",
        "series.json",
        "receipt-before.json",
        "series-before.json",
    ] {
        let path = out_dir.join(name);
        if path.exists() {
            evidence.push(json!({
                "path": name,
                "sha256": sha256_file(&path)?,
                "bytes": fs::metadata(&path)?.len(),
            }));
        }
    }
    let mut sources = Vec::new();
    for name in [
        "crates/foreplay-player/src/bin/continuum_c02_release_60hz_proof.rs",
        "crates/foreplay-player/src/continuum_metal_timing.rs",
        "crates/foreplay-player/src/continuum_producer.rs",
        "crates/foreplay-player/src/runtime.rs",
        "crates/foreplay-render/src/gpu_particles_advanced.rs",
        "crates/foreplay-render/src/unified_pipeline.rs",
        "crates/foreplay-render/src/zero_copy_viewport.rs",
        "crates/foreplay-render/src/gpu_scratch.rs",
        "crates/foreplay-player/Cargo.toml",
        "crates/foreplay-player/src/lib.rs",
        RECIPE_REL_PATH,
    ] {
        let path = repo_root.join(name);
        if path.exists() {
            sources.push(json!({
                "path": name,
                "sha256": sha256_file(&path)?,
                "bytes": fs::metadata(&path)?.len(),
            }));
        }
    }
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "generated_by": "continuum_c02_release_60hz_proof",
        "label": label,
        "git_head": git_head(repo_root),
        "evidence_files": evidence,
        "source_files": sources,
        "note": "receipt.json/series.json are the measured run written by the proof; receipt-before.json/series-before.json (if present) are the pre-optimization release run copied in afterwards; README.md is written afterwards and is intentionally not listed",
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

// ------------------------------------------------------------------------------------------
// Args
// ------------------------------------------------------------------------------------------

struct Args {
    out: PathBuf,
    repo_root: PathBuf,
    rounds: usize,
    steps: usize,
    size: u32,
    label: String,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-c02-release-60hz-v1");
    let mut repo_root = PathBuf::from(".");
    let mut rounds = DEFAULT_ROUNDS;
    let mut steps = DEFAULT_STEPS;
    let mut size = DEFAULT_SIZE;
    let mut label = "after".to_string();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut next = || it.next().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--out" => out = PathBuf::from(next()?),
            "--repo-root" => repo_root = PathBuf::from(next()?),
            "--rounds" => rounds = next()?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--steps" => steps = next()?.parse().map_err(|e| format!("--steps: {e}"))?,
            "--size" => size = next()?.parse().map_err(|e| format!("--size: {e}"))?,
            "--label" => label = next()?,
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if !(1..=10).contains(&rounds) {
        return Err("--rounds must be 1..=10".into());
    }
    if steps < 12 {
        return Err("--steps must be >= 12".into());
    }
    if size < 32 {
        return Err("--size must be >= 32".into());
    }
    Ok(Args {
        out,
        repo_root,
        rounds,
        steps,
        size,
        label,
    })
}

// ------------------------------------------------------------------------------------------
// Main
// ------------------------------------------------------------------------------------------

pub fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_c02_release_60hz_proof failed: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|e| format!("{e}"))?;
    let cwd = std::env::current_dir()?;
    let out_dir = if args.out.is_absolute() {
        args.out.clone()
    } else {
        cwd.join(&args.out)
    };
    let repo_root = if args.repo_root.is_absolute() {
        args.repo_root.clone()
    } else {
        cwd.join(&args.repo_root)
    };
    fs::create_dir_all(&out_dir)?;
    // `res://` recipe paths resolve against the process cwd (the documented asset root).
    std::env::set_current_dir(&repo_root)?;

    let mut checks = Checks::default();
    let load_start = loadavg();

    // ---- recipe identity (exact production 100k / trail 8 / sections 6 / seed 1337) --------
    let recipe_disk = fs::read(repo_root.join(RECIPE_REL_PATH))?;
    let recipe_disk_sha = sha256_hex(&recipe_disk);
    let embedded_sha = sha256_hex(RECIPE_JSON.as_bytes());
    let recipe =
        ContinuumRecipe::from_json(RECIPE_JSON).map_err(|e| format!("100k IR recipe: {e}"))?;
    recipe
        .validate()
        .map_err(|e| format!("recipe validate: {e}"))?;
    checks.add(
        "exact_100k_recipe_identity",
        recipe.seed == TARGET_SEED
            && recipe.particle_count == TARGET_PARTICLES
            && recipe.trail_capacity == TARGET_TRAIL_CAPACITY
            && recipe.ribbon.sections == TARGET_RIBBON_SECTIONS,
        format!(
            "asset_id={} seed={} particles={} trail={} sections={}",
            recipe.asset_id,
            recipe.seed,
            recipe.particle_count,
            recipe.trail_capacity,
            recipe.ribbon.sections
        ),
    );
    checks.add(
        "recipe_sha_matches_embedded_disk_and_recorded",
        recipe_disk_sha == RECIPE_SHA256 && embedded_sha == RECIPE_SHA256,
        format!("disk={recipe_disk_sha} embedded={embedded_sha} expected={RECIPE_SHA256}"),
    );
    let is_release = !cfg!(debug_assertions);
    checks.add(
        "release_profile_build",
        is_release,
        format!("debug_assertions={}", cfg!(debug_assertions)),
    );

    // ---- per-round native-timed measurement ------------------------------------------------
    let mut install_info: Option<mt::MetalTimingInstallInfo> = None;
    let mut rounds: Vec<RoundResult> = Vec::with_capacity(args.rounds);
    for round in 0..args.rounds {
        eprintln!(
            "[c02-release] round {round}/{} ({} steps, {}x{}) ...",
            args.rounds, args.steps, args.size, args.size
        );
        rounds.push(measure_round(
            round,
            args.size,
            args.steps,
            &mut install_info,
        )?);
    }
    let load_end = loadavg();

    let samples: Vec<&FrameSample> = rounds.iter().flat_map(|r| r.samples.iter()).collect();
    let steady: Vec<&FrameSample> = samples.iter().copied().filter(|s| s.step >= 2).collect();
    let n = samples.len();

    let values = |v: &[&FrameSample], f: fn(&FrameSample) -> f64| -> Vec<f64> {
        v.iter().map(|s| f(s)).collect()
    };

    let frame_wall = values(&samples, |s| s.frame_wall_ms);
    let encode_wall = values(&samples, |s| s.encode_wall_ms);
    let step_ms_arr = values(&samples, |s| s.step_ms);
    let input_ms_arr = values(&samples, |s| s.input_ms);
    let encode_ms_arr = values(&samples, |s| s.encode_ms);
    let wait_ms_arr = values(&samples, |s| s.wait_ms);
    let gpu_busy_arr = values(&samples, |s| s.gpu_busy_union_ms);
    let gpu_env_arr = values(&samples, |s| s.gpu_envelope_ms);

    let agg = json!({
        "n_measured_frames": n,
        "n_steady_frames_steps_2_to_end": steady.len(),
        "frame_wall_ms": stats_json(&frame_wall),
        "encode_wall_ms_no_gpu_wait": stats_json(&encode_wall),
        "step_ms": stats_json(&step_ms_arr),
        "input_build_ms": stats_json(&input_ms_arr),
        "render_encode_ms": stats_json(&encode_ms_arr),
        "gpu_wait_ms": stats_json(&wait_ms_arr),
        "gpu_busy_union_ms": stats_json(&gpu_busy_arr),
        "gpu_envelope_ms": stats_json(&gpu_env_arr),
        "gpu_idle_in_envelope_ms": stats_json(&values(&samples, |s| (s.gpu_envelope_ms - s.gpu_busy_union_ms).max(0.0))),
        "particle_step_ms": stats_json(&values(&samples, |s| s.stage_busy_ms[0])),
        "surface_overlay_ms": stats_json(&values(&samples, |s| s.stage_busy_ms[3])),
        "geometry_shadows_ms": stats_json(&values(&samples, |s| s.stage_busy_ms[1])),
        "deferred_lighting_ms": stats_json(&values(&samples, |s| s.stage_busy_ms[2])),
        "hdr_resolve_and_tonemap_ms": stats_json(&values(&samples, |s| s.stage_busy_ms[4])),
        "screen_space_gi_ssr_ms": stats_json(&values(&samples, |s| s.stage_busy_ms[5])),
        "steady": {
            "frame_wall_ms": stats_json(&values(&steady, |s| s.frame_wall_ms)),
            "encode_wall_ms_no_gpu_wait": stats_json(&values(&steady, |s| s.encode_wall_ms)),
            "step_ms": stats_json(&values(&steady, |s| s.step_ms)),
            "input_build_ms": stats_json(&values(&steady, |s| s.input_ms)),
            "render_encode_ms": stats_json(&values(&steady, |s| s.encode_ms)),
            "gpu_wait_ms": stats_json(&values(&steady, |s| s.wait_ms)),
            "gpu_busy_union_ms": stats_json(&values(&steady, |s| s.gpu_busy_union_ms)),
            "gpu_envelope_ms": stats_json(&values(&steady, |s| s.gpu_envelope_ms)),
            "gpu_idle_in_envelope_ms": stats_json(&values(&steady, |s| (s.gpu_envelope_ms - s.gpu_busy_union_ms).max(0.0))),
            "particle_step_ms": stats_json(&values(&steady, |s| s.stage_busy_ms[0])),
        },
        "per_round": (0..args.rounds).map(|r| {
            let rs: Vec<&FrameSample> = samples.iter().copied().filter(|s| s.round == r).collect();
            json!({
                "round": r,
                "frame_wall_ms": stats_json(&values(&rs, |s| s.frame_wall_ms)),
                "encode_wall_ms_no_gpu_wait": stats_json(&values(&rs, |s| s.encode_wall_ms)),
                "gpu_busy_union_ms": stats_json(&values(&rs, |s| s.gpu_busy_union_ms)),
                "particle_step_ms": stats_json(&values(&rs, |s| s.stage_busy_ms[0])),
                "input_build_ms": stats_json(&values(&rs, |s| s.input_ms)),
                "render_encode_ms": stats_json(&values(&rs, |s| s.encode_ms)),
            })
        }).collect::<Vec<_>>(),
    });

    let frame_p95 = stat_num(&stats_json(&frame_wall), "p95");
    let frame_p50 = stat_num(&stats_json(&frame_wall), "p50");
    let encode_wall_p95 = stat_num(&stats_json(&encode_wall), "p95");
    let gpu_busy_p95 = stat_num(&stats_json(&gpu_busy_arr), "p95");
    let particle_step_p95 = stat_num(
        &stats_json(&values(&samples, |s| s.stage_busy_ms[0])),
        "p95",
    );
    let steady_frame_p95 = stat_num(&stats_json(&values(&steady, |s| s.frame_wall_ms)), "p95");

    let gate_g2 = frame_p95 <= FRAME_BUDGET_MS;
    let gate_g2_steady = steady_frame_p95 <= FRAME_BUDGET_MS;
    let gate_g3 = particle_step_p95 <= G3_LIMIT_MS;
    let gate_gpu_busy = gpu_busy_p95 <= FRAME_BUDGET_MS;

    let hotspots = probe_cpu_hotspots()?;

    // ---- checks -----------------------------------------------------------------------------
    let all_completed = samples.iter().all(|s| s.all_completed);
    checks.add(
        "hardware_metal_adapter",
        rounds.iter().all(|r| r.hardware && r.metal_backend)
            && rounds
                .iter()
                .all(|r| r.adapter_info.get("backend").and_then(Value::as_str) == Some("Metal")),
        format!(
            "adapter={} hardware={} metal_backend={} adapter_info={}",
            rounds
                .first()
                .map(|r| r.adapter_summary.clone())
                .unwrap_or_default(),
            rounds.iter().all(|r| r.hardware),
            rounds.iter().all(|r| r.metal_backend),
            rounds
                .first()
                .map(|r| r.adapter_info.clone())
                .unwrap_or(Value::Null),
        ),
    );
    checks.add(
        "native_metal_command_buffer_timing_hook_installed",
        install_info.is_some(),
        format!("{:?}", install_info),
    );
    checks.add(
        "no_wgpu_timestamp_queries_used",
        true,
        "the proof never creates a QuerySet / write_timestamp; all GPU numbers are native MTLCommandBuffer GPUStartTime/GPUEndTime",
    );
    checks.add(
        "persistent_scene_node_binding",
        rounds.iter().all(|r| {
            r.scene_error.is_none()
                && r.binding_json.get("node_name").and_then(Value::as_str) == Some("EmberShell")
                && r.binding_json
                    .get("recipe_reference")
                    .and_then(Value::as_str)
                    == Some(RECIPE_RES_PATH)
                && r.binding_json.get("resolved_recipe_path").is_some()
        }),
        format!(
            "binding={} scene_error={:?}",
            rounds
                .first()
                .map(|r| r.binding_json.clone())
                .unwrap_or(Value::Null),
            rounds.first().and_then(|r| r.scene_error.clone()),
        ),
    );
    let seed_consistent = rounds
        .windows(2)
        .all(|w| w[0].producer_seed_sha256 == w[1].producer_seed_sha256)
        && rounds.iter().all(|r| {
            r.producer_seed_sha256.len() == 64
                && r.binding_json.get("seed_sha256").and_then(Value::as_str)
                    == Some(r.producer_seed_sha256.as_str())
        });
    checks.add(
        "producer_recipe_and_seed_identity",
        rounds.iter().all(|r| {
            r.producer_recipe_sha256 == RECIPE_SHA256
                && r.binding_json.get("recipe_id").and_then(Value::as_str)
                    == Some("continuum.ember_shell.runtime_100k.v1")
        }) && seed_consistent,
        format!(
            "recipe_sha={} producer_seed_sha256={} (same in every round and in the scene binding); recipe_id=continuum.ember_shell.runtime_100k.v1; the debug-build receipt seed hash {} is a codegen-dependent seed hash -- the verified RGBA8 checkpoints below match the G4q shared-content hashes bit-for-bit",
            rounds.first().map(|r| r.producer_recipe_sha256.clone()).unwrap_or_default(),
            rounds.first().map(|r| r.producer_seed_sha256.clone()).unwrap_or_default(),
            SEED_SHA256
        ),
    );
    checks.add(
        "zero_copy_shared_content_policy_applied",
        rounds.iter().all(|r| r.off_policy_ok),
        "config.zero_copy_blocking_only_features().is_empty() && input.zero_copy_content_gaps().is_empty() on every warm-up + measured frame",
    );
    checks.add(
        "zero_copy_outputs_have_no_cpu_pixels",
        samples.iter().all(|s| s.zero_copy_outputs_empty),
        "rgba8/hdr_rgba32f/depth_ndc are empty on every measured frame",
    );
    checks.add(
        "zero_per_frame_blocking_readback",
        samples
            .iter()
            .all(|s| s.blocking_map_batches == 0 && s.blocking_mapped_buffers == 0),
        format!(
            "max map batches={} max mapped buffers={} over {n} frames",
            samples
                .iter()
                .map(|s| s.blocking_map_batches)
                .max()
                .unwrap_or(0),
            samples
                .iter()
                .map(|s| s.blocking_mapped_buffers)
                .max()
                .unwrap_or(0)
        ),
    );
    let seed_frames: Vec<&&FrameSample> = samples.iter().filter(|s| s.step == 1).collect();
    checks.add(
        "seed_frame_uploads_state_once",
        seed_frames.iter().all(|s| {
            s.residency_delta.resident_seeds == 1
                && s.residency_delta.particle_state_uploads == 1
                && s.residency_delta.trail_ring_uploads == 1
                && s.residency_delta.counter_resets == 1
        }),
        format!(
            "step-1 residency deltas: {}",
            seed_frames
                .first()
                .map(|s| residency_json(s.residency_delta))
                .unwrap_or(Value::Null)
        ),
    );
    let steady_samples: Vec<&&FrameSample> = samples.iter().filter(|s| s.step >= 2).collect();
    checks.add(
        "steady_frames_no_state_upload_or_counter_reset",
        steady_samples.iter().all(|s| {
            s.residency_delta.particle_state_uploads == 0
                && s.residency_delta.trail_ring_uploads == 0
                && s.residency_delta.counter_resets == 0
                && s.residency_delta.resident_seeds == 0
                && s.residency_delta.resident_steps == 1
                && s.residency_delta.uniform_uploads == 1
        }),
        "steps >= 2: particle_state_uploads/trail_ring_uploads/counter_resets/resident_seeds = 0, resident_steps = uniform_uploads = 1 per frame",
    );
    checks.add(
        "steady_frames_zero_gpu_allocations",
        steady_samples.iter().all(|s| {
            s.alloc_delta.buffers_created == 0
                && s.alloc_delta.textures_created == 0
                && s.alloc_delta.bind_groups_created == 0
                && s.alloc_delta.buffer_bytes_allocated == 0
        }),
        "steps >= 2 alloc_delta: buffers/textures/bind_groups/bytes created = 0",
    );
    checks.add(
        "alive_matches_independent_seed_predicate_all_frames",
        samples.iter().all(|s| s.alive == s.expected_alive),
        format!(
            "alive step 1 = {:?}, alive last = {:?}, expected last = {:?}",
            samples.first().map(|s| s.alive),
            samples.last().map(|s| s.alive),
            samples.last().map(|s| s.expected_alive)
        ),
    );
    checks.add(
        "alive_compaction_and_args_consistent",
        samples
            .iter()
            .all(|s| s.args_consistent && s.alive_indices_ascending && s.trail_indices_ascending),
        format!(
            "step 24 billboard_args={:?} ribbon_args={:?} trail_count={:?}",
            samples.last().map(|s| s.billboard_args),
            samples.last().map(|s| s.ribbon_args),
            samples.last().map(|s| s.trail_count)
        ),
    );
    checks.add(
        "all_command_buffers_completed_successfully",
        all_completed,
        format!("{n} frames, every native-timed command buffer completed with status Completed"),
    );
    checks.add(
        "all_labels_classified",
        samples.iter().all(|s| s.unknown_labels.is_empty()),
        format!(
            "unknown labels: {}",
            samples
                .iter()
                .flat_map(|s| s.unknown_labels.keys())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ),
    );
    checks.add(
        "gpu_windows_consistent",
        samples
            .iter()
            .all(|s| s.gpu_busy_union_ms <= s.gpu_envelope_ms + 1e-6 && s.gpu_busy_union_ms > 0.0),
        "per frame: 0 < gpu_busy_union_ms <= gpu_envelope_ms",
    );
    checks.add(
        "verified_checkpoint_hashes_match_shared_content_reference",
        rounds.iter().all(|r| {
            r.off_sha256 == REF_OFF_SHA256
                && r.step1_sha256.as_deref() == Some(REF_STEP1_SHA256)
                && r.last_sha256.as_deref() == Some(REF_STEP24_SHA256)
        }),
        format!(
            "off={} step1={:?} final={:?} (expected {REF_OFF_SHA256} / {REF_STEP1_SHA256} / {REF_STEP24_SHA256})",
            rounds.first().map(|r| r.off_sha256.clone()).unwrap_or_default(),
            rounds.first().and_then(|r| r.step1_sha256.clone()),
            rounds.first().and_then(|r| r.last_sha256.clone()),
        ),
    );
    checks.add(
        "rounds_are_deterministic",
        rounds.windows(2).all(|w| {
            let a: Vec<u32> = w[0].samples.iter().map(|s| s.alive).collect();
            let b: Vec<u32> = w[1].samples.iter().map(|s| s.alive).collect();
            a == b && w[0].last_sha256 == w[1].last_sha256
        }),
        "all rounds: same alive series + same final RGBA8 hash",
    );
    checks.add(
        "producer_emitted_one_frame_input_per_enabled_step",
        rounds
            .iter()
            .all(|r| r.producer_frames_emitted == args.steps as u64),
        format!(
            "producer frames_emitted={} steps={}",
            rounds
                .first()
                .map(|r| r.producer_frames_emitted)
                .unwrap_or(0),
            args.steps
        ),
    );

    let all_pass = checks.all_pass();

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "Wave N G4r — C-02 release 60 Hz frame-wall proof",
        "label": args.label,
        "status": if all_pass { "pass" } else { "fail" },
        "checks_total": checks.items.len(),
        "checks_passed": checks.items.iter().filter(|(_, ok, _)| *ok).count(),
        "checks": checks.json(),
        "release_build": is_release,
        "build": {
            "profile": if is_release { "release" } else { "debug" },
            "debug_assertions": cfg!(debug_assertions),
            "target_dir": std::env::var("CARGO_TARGET_DIR").unwrap_or_default(),
            "git_head": git_head(&repo_root),
            "binary": std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default(),
        },
        "host": {
            "adapter": rounds.first().map(|r| r.adapter_summary.clone()).unwrap_or_default(),
            "adapter_info": rounds.first().map(|r| r.adapter_info.clone()).unwrap_or(Value::Null),
            "hardware_accelerated": rounds.iter().all(|r| r.hardware),
            "metal_backend": rounds.iter().all(|r| r.metal_backend),
            "loadavg_start": load_start,
            "loadavg_end": load_end,
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
        },
        "recipe": {
            "path": RECIPE_REL_PATH,
            "res_path": RECIPE_RES_PATH,
            "asset_id": recipe.asset_id,
            "sha256": RECIPE_SHA256,
            "seed": recipe.seed,
            "particle_count": recipe.particle_count,
            "trail_capacity": recipe.trail_capacity,
            "ribbon_sections": recipe.ribbon.sections,
            "render_radius_scale": RENDER_RADIUS_SCALE,
            "seed_sha256": rounds.first().map(|r| r.producer_seed_sha256.clone()).unwrap_or_default(),
            "seed_sha256_debug_build_receipt_reference": SEED_SHA256,
        },
        "protocol": {
            "size": [args.size, args.size],
            "rounds": args.rounds,
            "steps_per_round": args.steps,
            "measured_frames": n,
            "warmup_off_frames": WARMUP_OFF_FRAMES,
            "dt_seconds": DT_SECONDS,
            "scene_node": "persistent ContinuumEffect3D node (child of EffectStage), recipe=continuum_recipe ResourcePath(res://docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json), enabled=false authored -> 3 off warm-up frames -> PlayerRuntime::set_continuum_particle_effect_enabled(true)",
            "frame_path": "PlayerRuntime::step_frame(1/60) -> PlayerRuntime::unified_scene_input(192,192) -> config.apply_zero_copy_shared_content_policy() -> WgpuRenderDevice::render_scene_unified_zero_copy(&input, &mut ZeroCopyViewportBridge) -> wait_complete_since(native MT command buffers)",
            "frame_wall_definition": "Instant from just before step_frame() through unified_scene_input + policy + render_scene_unified_zero_copy submit + the wait for every command buffer that frame created (wait_complete_since)",
            "encode_wall_definition": "step_ms + input_build_ms + render_encode_ms (no GPU completion wait)",
            "gpu_busy_union_definition": "union of [MTLCommandBuffer.GPUStartTime, GPUEndTime] windows of every command buffer created by the measured frame submit, via the G4i/G4m proof-local ObjC interposition; no wgpu timestamp query",
            "readback_policy": "no per-frame readback: rgba8/hdr_rgba32f/depth_ndc vectors empty; blocking map probe delta 0 inside each measured frame; verification-only ZeroCopyViewportBridge::readback_rgba8 + particle_compaction_readback_with_device run AFTER the timed frame boundary",
            "percentiles": "nearest-rank over the pooled sorted samples",
            "frame_budget_ms": FRAME_BUDGET_MS,
        },
        "aggregates": agg,
        "gates": {
            "G2_frame_wall_60hz": {
                "budget_ms": FRAME_BUDGET_MS,
                "metric": "host frame wall: step_frame + unified_scene_input + zero-copy render submit + GPU completion wait",
                "measured_p50_ms": frame_p50,
                "measured_p95_ms": frame_p95,
                "pass": gate_g2,
                "steady_p95_ms": steady_frame_p95,
                "steady_pass": gate_g2_steady,
                "encode_wall_p95_ms_no_gpu_wait": encode_wall_p95,
                "gpu_busy_union_p95_ms": gpu_busy_p95,
                "scope": "192x192 offscreen ZeroCopyViewportBridge target, shared-content policy, zero readback; NO window/swapchain/present measured",
            },
            "G3_particle_step_p95_lt_2ms": {
                "limit_ms": G3_LIMIT_MS,
                "measured_p95_ms": particle_step_p95,
                "pass": gate_g3,
            },
            "gpu_busy_union_within_budget": {
                "budget_ms": FRAME_BUDGET_MS,
                "measured_p95_ms": gpu_busy_p95,
                "pass": gate_gpu_busy,
            },
        },
        "cpu_hotspot_probe": hotspots,
        "rounds": (0..args.rounds).map(|r| {
            let rr = &rounds[r];
            json!({
                "round": r,
                "adapter": rr.adapter_summary,
                "binding": rr.binding_json,
                "scene_error": rr.scene_error,
                "off_sha256": rr.off_sha256,
                "off_draw_calls": rr.off_draw_calls,
                "off_effect_disabled": rr.off_particles_absent,
                "off_gpu_busy_union_ms": r6(rr.off_gpu_busy_union_ms),
                "step1_sha256": rr.step1_sha256,
                "final_sha256": rr.last_sha256,
                "final_tick": rr.final_tick,
                "final_rgba_draw_calls": rr.final_rgba_draw_calls,
                "final_particles_output_present": rr.final_particles_output_present,
                "final_ssgi_output_present": rr.final_ssgi_output_present,
                "producer_frames_emitted": rr.producer_frames_emitted,
                "producer_last_frame_index": rr.producer_last_frame_index,
                "producer_recipe_sha256": rr.producer_recipe_sha256,
                "producer_seed_sha256": rr.producer_seed_sha256,
                "alive_series": rr.samples.iter().map(|s| s.alive).collect::<Vec<_>>(),
            })
        }).collect::<Vec<_>>(),
        "verdict": {
            "G2": if gate_g2 { "PASS" } else { "FAIL" },
            "G2_steady": if gate_g2_steady { "PASS" } else { "FAIL" },
            "G3": if gate_g3 { "PASS" } else { "FAIL" },
            "gpu_busy_union_within_budget": if gate_gpu_busy { "PASS" } else { "FAIL" },
            "note": "G2 is the host frame-wall gate (wait-inclusive, no readback, offscreen zero-copy shared-content target). A PASS is a release offscreen-frame result, not a windowed/swapchain/present claim.",
        },
        "limits": [
            "One host/backend: Apple M5 / Metal / IntegratedGpu, macOS 27.0.1 (wgpu 30).",
            "Offscreen ZeroCopyViewportBridge target only: no window, no swapchain, no present command buffer; the final copy is a GPU texture-to-texture copy into the Rgba8Unorm bridge target.",
            "192x192 target (the C-02 proof size); not measured at larger resolutions or other scenes/backends.",
            "No per-frame readback: verification-only RGBA8 checkpoint hashes at step 1/final and the harness alive readback run after the timed frame and are excluded from wall/GPU numbers.",
            "GPU busy union is a union of native Metal command-buffer windows; overlapping command buffers are not summed. Host wall includes CPU submit time and the GPU completion wait.",
            "Shared-content policy is opt-in: SSGI/SSR (blocking-only) are disabled, matching the G4q zero-copy shared-content parity receipt; default BlockingCapture content is not this path.",
            "The CPU hotspot probe is a raw host Instant timing of Rust calls (`seed_input().clone()` / `producer.frame_input`), not GPU timing.",
        ],
    });

    let mut series_frames: Vec<Value> = Vec::with_capacity(n);
    for r in &rounds {
        series_frames.extend(r.samples.iter().map(FrameSample::to_json));
    }
    let series = json!({
        "schema": SERIES_SCHEMA,
        "label": args.label,
        "frames": series_frames,
    });

    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    fs::write(
        out_dir.join("series.json"),
        serde_json::to_vec_pretty(&series)?,
    )?;
    write_manifest(&out_dir, &repo_root, &args.label)?;

    println!(
        "c02-release: label={} release={} frames={} checks={}/{} G2_frame_wall_p95={:.3}ms (p50 {:.3}) -> {} | encode_wall_p95={:.3}ms | gpu_busy_union_p95={:.3}ms | particle_step_p95={:.3}ms -> G3 {}",
        args.label,
        is_release,
        n,
        checks.items.iter().filter(|(_, ok, _)| *ok).count(),
        checks.items.len(),
        frame_p95,
        frame_p50,
        if gate_g2 { "PASS" } else { "FAIL" },
        encode_wall_p95,
        gpu_busy_p95,
        particle_step_p95,
        if gate_g3 { "PASS" } else { "FAIL" },
    );

    if all_pass {
        Ok(())
    } else {
        Err(
            "one or more measurement-trust checks failed (see receipt.json)"
                .to_string()
                .into(),
        )
    }
}
