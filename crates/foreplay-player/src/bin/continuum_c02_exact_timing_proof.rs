// SPDX-License-Identifier: MPL-2.0
//! Wave L G4m — C-02 exact-production native Metal timing.
//!
//! The Wave J G4i native timing proof measured a **different** workload: a direct
//! `UnifiedSceneRenderer::capture_frame_with_blocking_readback` series with 90,000 alive,
//! trail capacity 2, one ribbon section and seed 20261221. The C-02 production recipe is the
//! validated `continuum.ember_shell.runtime_100k.v1` IR document: 100,000 alive at step 1,
//! trail capacity 8, six ribbon sections, seed 1337, stepped through `PlayerRuntime`.
//!
//! This proof closes that config/path gap without changing the renderer:
//!
//! ```text
//! PlayerRuntime::new(proof_scene())
//! PlayerRuntime::attach_continuum_particle_effect(ContinuumParticleProducer::from_json_str(recipe))
//! PlayerRuntime::set_continuum_particle_effect_enabled(true)
//! PlayerRuntime::step_frame(1/60)
//! PlayerRuntime::render_offscreen_unified_hdr(192, 192)
//!   -> PlayerRuntime::unified_scene_input
//!        -> ContinuumParticleProducer::frame_input   // exact recipe, particles: Some
//!   -> WgpuRenderDevice::render_scene_unified_hdr
//!        -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
//! ```
//!
//! Time acquisition is the same proof-local Objective-C interposition used by G4i
//! (`foreplay_player::continuum_metal_timing`): the two `MTLCommandQueue` command-buffer
//! factories are shimmed once, every returned `MTLCommandBuffer` gets an `addCompletedHandler:`
//! block, and the block records `GPUStartTime` / `GPUEndTime` (plus label/status/error) from
//! Metal itself. **No wgpu timestamp query is created** (`QuerySet` / `write_timestamp`).
//!
//! Per enabled step the harness takes the same boundary used by G4i, calls
//! `render_offscreen_unified_hdr`, waits for the intercepted command buffers to complete, then
//! classifies every command buffer into the same five stage bundles (particle_step,
//! geometry_shadows, deferred_lighting, surface_overlay, hdr_resolve_and_tonemap) and computes
//! the union of GPU `[GPUStartTime, GPUEndTime]` windows. The alive count is read back from the
//! GPU compaction output **after** the timing boundary (verification-only, same as the 100k
//! runtime proof); those readback command buffers are dropped and never counted in the frame.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_c02_exact_timing_proof -- \
//!       --out docs/design/continuum-c02-exact-timing-v1

#![cfg(target_os = "macos")]
#![forbid(unsafe_code)]
#![recursion_limit = "256"]

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use foreplay_ir::{
    CONTINUUM_RECIPE_SCHEMA, ContinuumBudgetTier, ContinuumRecipe, IrScene, IrValue, NodeId,
};
use foreplay_player::continuum_metal_timing as mt;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_player::runtime::create_ir_node;
use foreplay_player::PlayerRuntime;
use foreplay_render::gpu_particles_advanced::{
    AdvancedParticleSimInput, ParticleCompactionMetrics, ParticleCompactionReadback,
    ParticleResidencyMetrics,
};
use foreplay_render::{GpuAllocMetrics, UnifiedRenderFrameOutput};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.c02-exact-timing-receipt/v1";
const SERIES_SCHEMA: &str = "continuum.c02-exact-timing-series/v1";
const MANIFEST_SCHEMA: &str = "continuum.c02-exact-timing-manifest/v1";
const RUNTIME_RECIPE_PATH: &str =
    "docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const RUNTIME_RECIPE_JSON: &str = include_str!(
    "../../../../docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json"
);
const TARGET_PARTICLES: u32 = 100_000;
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
continuum_c02_exact_timing_proof — C-02 exact-production recipe, PlayerRuntime path,
native Metal MTLCommandBuffer.GPUStartTime/GPUEndTime timing (Wave L G4m)

USAGE:
    continuum_c02_exact_timing_proof [--out <dir>] [--steps <n>] [--size <n>]
        [--rounds <n>] [--repo-root <dir>]

  --out <dir>         Output directory (default: docs/design/continuum-c02-exact-timing-v1)
  --steps <n>         Enabled steps per round (default 24, >= 12)
  --size <n>          Square offscreen capture size (default 192, >= 32)
  --rounds <n>        Independent fresh-PlayerRuntime rounds (default 3, 1..=10)
  --repo-root <dir>   Repository root for the source/recipe hashes (default: .)
";

// ------------------------------------------------------------------------------------------
// Exact production scene: the same IrScene as continuum_100k_runtime_proof.rs
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

fn proof_scene() -> IrScene {
    let mut scene = IrScene::new("Continuum100kRuntimeProof");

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

    scene
}

// ------------------------------------------------------------------------------------------
// Hashing / stats helpers (nearest-rank percentiles, same convention as G4i)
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
    let mut sorted: Vec<f64> = values.to_vec();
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

fn pearson(xs: &[f64], ys: &[f64]) -> Option<f64> {
    if xs.len() != ys.len() || xs.len() < 3 {
        return None;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for (x, y) in xs.iter().zip(ys) {
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
        sxy += (x - mx) * (y - my);
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return None;
    }
    Some(r6(sxy / (sxx * syy).sqrt()))
}

// ------------------------------------------------------------------------------------------
// Metric helpers (same definitions as the 100k runtime proof)
// ------------------------------------------------------------------------------------------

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
        indirect_arg_cpu_uploads: after.indirect_arg_cpu_uploads
            - before.indirect_arg_cpu_uploads,
        compaction_readbacks: after.compaction_readbacks - before.compaction_readbacks,
    }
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

/// Verification-only readback of the cached runner's GPU compaction output. Same harness call
/// the 100k runtime proof makes, and it happens AFTER the measured boundary.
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
// Stage classification (identical to continuum_gpu_timing_native_proof.rs)
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
enum Stage {
    ParticleStep,
    Geometry,
    Lighting,
    Overlay,
    Tonemap,
    /// `PlayerRuntime`'s default BlockingCapture config enables SSGI+SSR, which the direct
    /// `UnifiedSceneRenderer` G4i proof's `minimal_dark_config` explicitly disabled. Its Hi-Z +
    /// visibility-bitmask GI + SSR compute passes are a separate stage bundle.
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
        "unified_gdshader_particle_pass" | "unified_post_gdshader_depth_unpack" => {
            Some(Stage::Overlay)
        }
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

/// Assign every command buffer of one frame to a stage by sequence order, exactly as G4i does:
/// an internal CB inherits the current stage, `PendingWrites` belongs to the next labelled
/// stage, and an unknown non-internal label is reported (never silently classified).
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
// One measured enabled frame
// ------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct FrameSample {
    round: usize,
    step: usize,
    tick: u64,
    alive: u32,
    expected_alive: u32,
    args_consistent: bool,
    alive_indices_ascending: bool,
    trail_indices_ascending: bool,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    trail_count: u32,
    particle_slots: u32,
    sections: u32,
    hdr_sha256: String,
    draw_calls: u32,
    particles_output_present: bool,
    wall_ms: f64,
    record_count: usize,
    stage_busy_ms: [f64; 6],
    stage_envelope_ms: [f64; 6],
    stage_sum_duration_ms: [f64; 6],
    stage_record_count: [usize; 6],
    stage_first_start_s: [f64; 6],
    stage_last_end_s: [f64; 6],
    total_busy_ms: f64,
    total_envelope_ms: f64,
    total_sum_duration_ms: f64,
    total_first_start_s: f64,
    total_last_end_s: f64,
    overlay_pass_only_ms: f64,
    overlay_pass_record_count: usize,
    label_counts: BTreeMap<String, usize>,
    unclassified_labels: BTreeMap<String, usize>,
    all_completed: bool,
    all_gpu_times_fresh_and_ordered: bool,
    creation_times_all_zero: bool,
    schedule_before_gpu_fraction: f64,
    stage_union_le_sum: bool,
    stage_envelope_ge_union: bool,
    stage_order_ok: bool,
    residency_delta: ParticleResidencyMetrics,
    compaction_delta: ParticleCompactionMetrics,
    alloc_delta: GpuAllocMetrics,
    readback_alloc_delta: GpuAllocMetrics,
}

impl FrameSample {
    #[allow(clippy::too_many_arguments)]
    fn from_records(
        round: usize,
        step: usize,
        tick: u64,
        wall_ms: f64,
        records: &[mt::CommandBufferTiming],
    ) -> Self {
        let (assignment, unknown) = assign_stages(records);
        let mut unclassified: BTreeMap<String, usize> = BTreeMap::new();
        for label in &unknown {
            *unclassified.entry(label.clone()).or_insert(0) += 1;
        }
        let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
        for r in records {
            *label_counts.entry(r.label.clone()).or_insert(0) += 1;
        }

        let mut stage_busy = [0.0f64; 6];
        let mut stage_env = [0.0f64; 6];
        let mut stage_sum = [0.0f64; 6];
        let mut stage_count = [0usize; 6];
        let mut stage_first_start_s = [0.0f64; 6];
        let mut stage_last_end_s = [0.0f64; 6];
        for stage in STAGES {
            let idx = stage.index();
            let mut windows: Vec<(f64, f64)> = Vec::new();
            for (record, assigned) in records.iter().zip(assignment.iter()) {
                if *assigned == Some(stage) {
                    windows.push((record.gpu_start_s, record.gpu_end_s));
                    stage_sum[idx] += record.gpu_duration_ms();
                    stage_count[idx] += 1;
                }
            }
            if !windows.is_empty() {
                let min_s = windows.iter().map(|w| w.0).fold(f64::INFINITY, f64::min);
                let max_e = windows
                    .iter()
                    .map(|w| w.1)
                    .fold(f64::NEG_INFINITY, f64::max);
                stage_env[idx] = (max_e - min_s) * 1000.0;
                stage_first_start_s[idx] = min_s;
                stage_last_end_s[idx] = max_e;
            }
            stage_busy[idx] = union_span_ms(&windows);
        }

        let all_windows: Vec<(f64, f64)> = records
            .iter()
            .map(|r| (r.gpu_start_s, r.gpu_end_s))
            .collect();
        let total_busy = union_span_ms(&all_windows);
        let total_sum: f64 = records.iter().map(|r| r.gpu_duration_ms()).sum();
        let total_first_start_s = records
            .iter()
            .map(|r| r.gpu_start_s)
            .fold(f64::INFINITY, f64::min);
        let total_last_end_s = records
            .iter()
            .map(|r| r.gpu_end_s)
            .fold(f64::NEG_INFINITY, f64::max);
        let total_env = if records.is_empty() {
            0.0
        } else {
            (total_last_end_s - total_first_start_s) * 1000.0
        };

        let mut overlay_pass_only = 0.0;
        let mut overlay_pass_count = 0usize;
        for r in records {
            if r.label == "unified_gdshader_particle_pass" {
                overlay_pass_only += r.gpu_duration_ms();
                overlay_pass_count += 1;
            }
        }

        let all_completed = records.iter().all(|r| r.completed_callback);
        let all_gpu_times_fresh_and_ordered = records.iter().all(|r| {
            r.gpu_start_s.is_finite()
                && r.gpu_end_s.is_finite()
                && r.gpu_start_s > 0.0
                && r.gpu_end_s >= r.gpu_start_s
                && r.final_status == "MTLCommandBufferStatus(4)"
        });
        let creation_times_all_zero = records.iter().all(|r| {
            r.creation_gpu_start_s == 0.0
                && r.creation_gpu_end_s == 0.0
                && r.creation_kernel_start_s == 0.0
                && r.creation_kernel_end_s == 0.0
        });
        let sched_ok = records
            .iter()
            .filter(|r| r.kernel_end_s <= r.gpu_start_s + 1e-9)
            .count();
        let schedule_before_gpu_fraction = if records.is_empty() {
            0.0
        } else {
            sched_ok as f64 / records.len() as f64
        };

        let mut stage_union_le_sum = true;
        let mut stage_envelope_ge_union = true;
        for idx in 0..STAGES.len() {
            if stage_busy[idx] > stage_sum[idx] + 1e-6 {
                stage_union_le_sum = false;
            }
            if stage_env[idx] + 1e-6 < stage_busy[idx] {
                stage_envelope_ge_union = false;
            }
        }

        // Non-overlap of stage bundles in GPU time, checked in observed GPU-start order
        // (PlayerRuntime's default config adds the screen_space_gi_ssr bundle, so the fixed
        // five-stage order of the G4i proof is not assumed here).
        let mut stage_order_ok = true;
        let mut observed_order: Vec<(f64, f64, Stage)> = Vec::new();
        for stage in STAGES {
            let idx = stage.index();
            if stage_count[idx] == 0 {
                continue;
            }
            let mut min_s = f64::INFINITY;
            let mut max_e = f64::NEG_INFINITY;
            for (i, record) in records.iter().enumerate() {
                if assignment[i] == Some(stage) {
                    min_s = min_s.min(record.gpu_start_s);
                    max_e = max_e.max(record.gpu_end_s);
                }
            }
            observed_order.push((min_s, max_e, stage));
        }
        observed_order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut prev_end = f64::NEG_INFINITY;
        for (min_s, max_e, _) in &observed_order {
            if *min_s + 1e-9 < prev_end {
                stage_order_ok = false;
            }
            prev_end = prev_end.max(*max_e);
        }

        Self {
            round,
            step,
            tick,
            alive: 0,
            expected_alive: 0,
            args_consistent: false,
            alive_indices_ascending: false,
            trail_indices_ascending: false,
            billboard_args: [0; 4],
            ribbon_args: [0; 4],
            trail_count: 0,
            particle_slots: 0,
            sections: 0,
            hdr_sha256: String::new(),
            draw_calls: 0,
            particles_output_present: false,
            wall_ms,
            record_count: records.len(),
            stage_busy_ms: stage_busy,
            stage_envelope_ms: stage_env,
            stage_sum_duration_ms: stage_sum,
            stage_record_count: stage_count,
            stage_first_start_s,
            stage_last_end_s,
            total_busy_ms: total_busy,
            total_envelope_ms: total_env,
            total_sum_duration_ms: total_sum,
            total_first_start_s,
            total_last_end_s,
            overlay_pass_only_ms: overlay_pass_only,
            overlay_pass_record_count: overlay_pass_count,
            label_counts,
            unclassified_labels: unclassified,
            all_completed,
            all_gpu_times_fresh_and_ordered,
            creation_times_all_zero,
            schedule_before_gpu_fraction,
            stage_union_le_sum,
            stage_envelope_ge_union,
            stage_order_ok,
            residency_delta: ParticleResidencyMetrics::default(),
            compaction_delta: ParticleCompactionMetrics::default(),
            alloc_delta: GpuAllocMetrics::default(),
            readback_alloc_delta: GpuAllocMetrics::default(),
        }
    }

    fn stage(&self, stage: Stage) -> f64 {
        self.stage_busy_ms[stage.index()]
    }

    fn sim_plus_draw_ms(&self) -> f64 {
        self.stage(Stage::ParticleStep) + self.stage(Stage::Overlay)
    }
}

fn sample_json(s: &FrameSample) -> Value {
    let mut stage_busy = Map::new();
    let mut stage_env = Map::new();
    let mut stage_sum = Map::new();
    let mut stage_count = Map::new();
    let mut stage_first = Map::new();
    let mut stage_last = Map::new();
    for stage in STAGES {
        let idx = stage.index();
        stage_busy.insert(stage.name().into(), json!(r6(s.stage_busy_ms[idx])));
        stage_env.insert(stage.name().into(), json!(r6(s.stage_envelope_ms[idx])));
        stage_sum.insert(
            stage.name().into(),
            json!(r6(s.stage_sum_duration_ms[idx])),
        );
        stage_count.insert(stage.name().into(), json!(s.stage_record_count[idx]));
        stage_first.insert(
            stage.name().into(),
            json!(r6((s.stage_first_start_s[idx] - s.total_first_start_s) * 1000.0)),
        );
        stage_last.insert(
            stage.name().into(),
            json!(r6((s.stage_last_end_s[idx] - s.total_first_start_s) * 1000.0)),
        );
    }
    json!({
        "round": s.round,
        "step": s.step,
        "tick": s.tick,
        "alive": s.alive,
        "expected_alive": s.expected_alive,
        "args_consistent": s.args_consistent,
        "alive_indices_ascending": s.alive_indices_ascending,
        "trail_indices_ascending": s.trail_indices_ascending,
        "billboard_args": s.billboard_args,
        "ribbon_args": s.ribbon_args,
        "trail_count": s.trail_count,
        "particle_slots": s.particle_slots,
        "sections": s.sections,
        "hdr_sha256": s.hdr_sha256,
        "draw_calls": s.draw_calls,
        "particles_output_present": s.particles_output_present,
        "cpu_wall_ms": r6(s.wall_ms),
        "record_count": s.record_count,
        "stage_busy_union_ms": Value::Object(stage_busy),
        "stage_envelope_ms": Value::Object(stage_env),
        "stage_sum_duration_ms": Value::Object(stage_sum),
        "stage_record_count": Value::Object(stage_count),
        "stage_first_start_ms_since_frame_first_gpu_start": Value::Object(stage_first),
        "stage_last_end_ms_since_frame_first_gpu_start": Value::Object(stage_last),
        "particle_step_plus_surface_overlay_busy_ms": r6(s.sim_plus_draw_ms()),
        "total_gpu_busy_union_ms": r6(s.total_busy_ms),
        "total_gpu_envelope_ms": r6(s.total_envelope_ms),
        "sum_record_durations_ms": r6(s.total_sum_duration_ms),
        "surface_overlay_pass_only_ms": r6(s.overlay_pass_only_ms),
        "surface_overlay_pass_record_count": s.overlay_pass_record_count,
        "label_counts": s.label_counts,
        "unclassified_labels": s.unclassified_labels,
        "all_completed": s.all_completed,
        "all_gpu_times_fresh_and_ordered": s.all_gpu_times_fresh_and_ordered,
        "creation_times_all_zero": s.creation_times_all_zero,
        "schedule_before_gpu_fraction": r6(s.schedule_before_gpu_fraction),
        "stage_union_le_sum": s.stage_union_le_sum,
        "stage_envelope_ge_union": s.stage_envelope_ge_union,
        "stage_order_ok": s.stage_order_ok,
        "residency_delta": residency_json(s.residency_delta),
        "compaction_metrics_delta": compaction_metrics_json(s.compaction_delta),
        "gpu_alloc_delta": alloc_json(s.alloc_delta),
        "verification_readback_gpu_alloc_delta": alloc_json(s.readback_alloc_delta),
    })
}

// ------------------------------------------------------------------------------------------
// Checks
// ------------------------------------------------------------------------------------------

struct Checks {
    entries: Vec<(String, bool, String)>,
}

impl Checks {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
    fn check(&mut self, name: &str, ok: bool, detail: impl Into<String>) {
        self.entries.push((name.to_string(), ok, detail.into()));
    }
    fn all_pass(&self) -> bool {
        self.entries.iter().all(|(_, ok, _)| *ok)
    }
    fn count(&self) -> (usize, usize) {
        let passed = self.entries.iter().filter(|(_, ok, _)| *ok).count();
        (passed, self.entries.len())
    }
    fn to_json(&self) -> Value {
        let (passed, total) = self.count();
        json!({
            "passed": passed,
            "total": total,
            "all_pass": self.all_pass(),
            "entries": self.entries.iter().map(|(name, ok, detail)| json!({
                "name": name,
                "ok": ok,
                "detail": detail,
            })).collect::<Vec<_>>(),
        })
    }
}

struct Args {
    out: PathBuf,
    steps: usize,
    size: u32,
    rounds: usize,
    repo_root: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-c02-exact-timing-v1");
    let mut steps = DEFAULT_STEPS;
    let mut size = DEFAULT_SIZE;
    let mut rounds = DEFAULT_ROUNDS;
    let mut repo_root = PathBuf::from(".");
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut next = || it.next().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--out" => out = PathBuf::from(next()?),
            "--steps" => steps = next()?.parse().map_err(|e| format!("--steps: {e}"))?,
            "--size" => size = next()?.parse().map_err(|e| format!("--size: {e}"))?,
            "--rounds" => rounds = next()?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--repo-root" => repo_root = PathBuf::from(next()?),
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if steps < 12 {
        return Err("--steps must be >= 12 (the production runtime proof's minimum)".into());
    }
    if size < 32 {
        return Err("--size must be >= 32".into());
    }
    if !(1..=10).contains(&rounds) {
        return Err("--rounds must be 1..=10".into());
    }
    Ok(Args {
        out,
        steps,
        size,
        rounds,
        repo_root,
    })
}

// ------------------------------------------------------------------------------------------
// One independent round: fresh PlayerRuntime, exact recipe, native timing
// ------------------------------------------------------------------------------------------

struct RoundResult {
    samples: Vec<FrameSample>,
    alive_series: Vec<u32>,
    expected_alive_series: Vec<u32>,
    adapter_info: Value,
    hardware: bool,
    metal_backend: bool,
    adapter_summary: String,
    off_draw_calls: u32,
    off_last_wall_ms: f64,
    off_particle_labels_present: bool,
    producer_frames_emitted: u64,
    producer_last_frame_index: u32,
    final_tick: u64,
    final_hdr_sha256: String,
}

fn measure_round(
    round: usize,
    producer_template: &ContinuumParticleProducer,
    size: u32,
    steps: usize,
    install_info: &mut Option<mt::MetalTimingInstallInfo>,
) -> Result<RoundResult, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(proof_scene());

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
                "enabled_backend_features": format!("{:?}", wgpu::Instance::enabled_backend_features()),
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
        eprintln!("[c02-exact] hook installed: {info:?}");
        *install_info = Some(info);
    }
    // Any command buffers created by earlier warmup activity in this process are not part of
    // any measured frame; drop them before the boundary bookkeeping starts.
    let _ = mt::take_since(0);

    rt.attach_continuum_particle_effect(producer_template.clone());

    // ---- exactly the production proof's 3 off frames: warm the renderer caches -------
    let mut off_draw_calls = 0u32;
    let mut off_last_wall_ms = 0.0f64;
    let mut off_last_records: Vec<mt::CommandBufferTiming> = Vec::new();
    for i in 0..WARMUP_OFF_FRAMES {
        let _summary = rt.step_frame(DT_SECONDS);
        let boundary = mt::mark();
        let t0 = Instant::now();
        let out = rt.render_offscreen_unified_hdr(size, size)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let settled = mt::wait_complete_since(&device, boundary, COMPLETION_WAIT);
        if !settled {
            return Err(format!("round {round} off warmup frame {i}: Metal command buffers did not complete within {COMPLETION_WAIT:?}").into());
        }
        let records = mt::take_since(boundary);
        if i + 1 == WARMUP_OFF_FRAMES {
            off_draw_calls = out.telemetry.draw_calls;
            off_last_wall_ms = wall_ms;
            off_last_records = records;
        }
        let _ = mt::take_since(0);
    }
    let off_particle_labels_present = off_last_records.iter().any(|r| {
        matches!(
            r.label.as_str(),
            "cs_particles_step_pass"
                | "cs_build_trail_geometry_pass"
                | "unified_gdshader_particle_pass"
        )
    });

    let (alloc_before_enable, off_res, off_comp) = snapshot_metrics(&mut rt);
    if off_res.is_some() || off_comp.is_some() {
        return Err(format!("round {round}: particle runner exists while effect is disabled").into());
    }

    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("no Continuum producer attached".into());
    }

    let mut prev_alloc = alloc_before_enable;
    let mut prev_res = ParticleResidencyMetrics::default();
    let mut prev_comp = ParticleCompactionMetrics::default();
    let mut samples: Vec<FrameSample> = Vec::with_capacity(steps);
    let mut alive_series = Vec::with_capacity(steps);
    let mut expected_alive_series = Vec::with_capacity(steps);
    let mut final_tick = 0u64;
    let mut final_hdr_sha256 = String::new();

    for step in 1..=steps {
        let summary = rt.step_frame(DT_SECONDS);
        let boundary = mt::mark();
        let t0 = Instant::now();
        let out: UnifiedRenderFrameOutput = rt.render_offscreen_unified_hdr(size, size)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let settled = mt::wait_complete_since(&device, boundary, COMPLETION_WAIT);
        if !settled {
            return Err(format!(
                "round {round} step {step}: Metal command buffers did not complete within {COMPLETION_WAIT:?}"
            )
            .into());
        }
        let records = mt::take_since(boundary);

        let (alloc_after_render, res_now, comp_now) = snapshot_metrics(&mut rt);
        let res = res_now.ok_or("particle runner missing after an enabled frame")?;
        let comp = comp_now.ok_or("particle compaction metrics missing after enabled frame")?;
        let res_delta = residency_delta(res, prev_res);
        let comp_delta = compaction_delta(comp, prev_comp);
        let alloc_delta = alloc_after_render.delta_since(prev_alloc);

        let mut sample = FrameSample::from_records(round, step, summary.tick, wall_ms, &records);
        sample.hdr_sha256 = sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f));
        sample.draw_calls = out.telemetry.draw_calls;
        sample.particles_output_present = out.particles_output.is_some();
        sample.residency_delta = res_delta;
        sample.compaction_delta = comp_delta;
        sample.alloc_delta = alloc_delta;
        sample.expected_alive = expected_alive_after(producer_template.seed_input(), step);

        // Harness-only alive/args readback, AFTER the timing boundary/take above, exactly like
        // the 100k runtime proof. Its command buffers are dropped and never timed.
        let rb = read_compaction(&mut rt)?;
        let (alloc_after_readback, _, comp_after_readback) = snapshot_metrics(&mut rt);
        sample.readback_alloc_delta = alloc_after_readback.delta_since(alloc_after_render);
        let comp_after_readback =
            comp_after_readback.ok_or("compaction metrics missing after verification readback")?;

        sample.alive = rb.alive_count();
        sample.args_consistent = rb.args_consistent();
        sample.alive_indices_ascending =
            is_strictly_ascending_in_range(&rb.alive_indices, rb.particle_slots);
        sample.trail_indices_ascending =
            is_strictly_ascending_in_range(&rb.trail_indices, rb.particle_slots);
        sample.billboard_args = rb.billboard_args;
        sample.ribbon_args = rb.ribbon_args;
        sample.trail_count = rb.trail_count();
        sample.particle_slots = rb.particle_slots;
        sample.sections = rb.sections;

        alive_series.push(sample.alive);
        expected_alive_series.push(sample.expected_alive);
        final_tick = summary.tick;
        final_hdr_sha256 = sample.hdr_sha256.clone();

        // Drop every remaining record (the verification readback's command buffers and any
        // leftovers): the next `mark()` boundary starts clean.
        let _ = mt::take_since(0);

        prev_alloc = alloc_after_readback;
        prev_res = res;
        prev_comp = comp_after_readback;
        samples.push(sample);
    }

    let stats = rt
        .continuum_particle_effect()
        .ok_or("producer was detached")?
        .stats();

    Ok(RoundResult {
        samples,
        alive_series,
        expected_alive_series,
        adapter_info,
        hardware,
        metal_backend,
        adapter_summary,
        off_draw_calls,
        off_last_wall_ms,
        off_particle_labels_present,
        producer_frames_emitted: stats.frames_emitted,
        producer_last_frame_index: stats.last_frame_index,
        final_tick,
        final_hdr_sha256,
    })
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

fn write_manifest(out_dir: &Path, repo_root: &Path) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for name in ["receipt.json", "series.json"] {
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
        "crates/foreplay-player/src/bin/continuum_c02_exact_timing_proof.rs",
        "crates/foreplay-player/src/continuum_metal_timing.rs",
        "crates/foreplay-player/src/lib.rs",
        "crates/foreplay-player/Cargo.toml",
        "crates/foreplay-player/src/runtime.rs",
        "crates/foreplay-player/src/continuum_producer.rs",
        "crates/foreplay-render/src/unified_pipeline.rs",
        "crates/foreplay-render/src/gpu_particles_advanced.rs",
        RUNTIME_RECIPE_PATH,
        "crates/foreplay-player/src/bin/continuum_100k_runtime_proof.rs",
        "crates/foreplay-player/src/bin/continuum_gpu_timing_native_proof.rs",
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
        "generated_by": "continuum_c02_exact_timing_proof",
        "evidence_files": evidence,
        "source_files": sources,
        "note": "receipt.json and series.json are written by the proof; README.md is written afterwards and is intentionally not listed; manifest.json lists all evidence except itself",
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

// ------------------------------------------------------------------------------------------
// Main run
// ------------------------------------------------------------------------------------------

fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_c02_exact_timing_proof failed: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|e| format!("{e}"))?;
    fs::create_dir_all(&args.out)?;
    let out_dir = args.out.clone();

    let recipe = ContinuumRecipe::from_json(RUNTIME_RECIPE_JSON)
        .map_err(|e| format!("100k IR recipe: {e}"))?;
    let recipe_sha = sha256_hex(RUNTIME_RECIPE_JSON.as_bytes());
    let mut producer_template = ContinuumParticleProducer::from_json_str(RUNTIME_RECIPE_JSON)
        .map_err(|e| format!("100k producer: {e}"))?;
    producer_template
        .set_render_radius_scale(RENDER_RADIUS_SCALE)
        .map_err(|e| format!("100k producer radius scale: {e}"))?;
    let recipe_matches_on_disk = args
        .repo_root
        .join(RUNTIME_RECIPE_PATH)
        .exists()
        && sha256_file(&args.repo_root.join(RUNTIME_RECIPE_PATH))? == recipe_sha;

    println!(
        "recipe: {} schema={} count={} trail_cap={} ribbon_sections={} seed={} tier={:?} ir_sha={} radius_scale={}",
        producer_template.recipe_id(),
        CONTINUUM_RECIPE_SCHEMA,
        producer_template.particle_count(),
        producer_template.trail_capacity(),
        producer_template.recipe().ribbon.sections,
        producer_template.recipe().seed,
        producer_template.recipe().budget.tier,
        &recipe_sha[..12],
        producer_template.render_radius_scale()
    );

    let mut checks = Checks::new();

    let recipe_ok = recipe.format_version == 1
        && recipe.particle_count == TARGET_PARTICLES
        && recipe.budget.particle_cap == TARGET_PARTICLES
        && recipe.budget.tier == ContinuumBudgetTier::Target100k60hz
        && recipe.trail_capacity == 8
        && recipe.ribbon.sections == 6
        && recipe.seed == 1337
        && producer_template.particle_count() == TARGET_PARTICLES as usize
        && producer_template.seed_input().particles.len() == TARGET_PARTICLES as usize
        && producer_template.seed_input().trail_ring.len()
            == TARGET_PARTICLES as usize * 8
        && recipe_matches_on_disk;
    checks.check(
        "exact_production_100k_recipe",
        recipe_ok,
        format!(
            "schema={} asset={} particle_count={} budget_cap={} tier={:?} trail_capacity={} ribbon_sections={} seed={} dt={} recipe_sha={} matches_on_disk={}",
            CONTINUUM_RECIPE_SCHEMA,
            recipe.asset_id,
            recipe.particle_count,
            recipe.budget.particle_cap,
            recipe.budget.tier,
            recipe.trail_capacity,
            recipe.ribbon.sections,
            recipe.seed,
            recipe.dt_seconds,
            &recipe_sha[..16],
            recipe_matches_on_disk
        ),
    );

    let mut install_info: Option<mt::MetalTimingInstallInfo> = None;
    let mut all_samples: Vec<FrameSample> = Vec::new();
    let mut round_rows: Vec<Value> = Vec::new();
    let mut round_results: Vec<RoundResult> = Vec::new();

    for round in 0..args.rounds {
        let r = measure_round(
            round,
            &producer_template,
            args.size,
            args.steps,
            &mut install_info,
        )?;
        let n = r.samples.len();
        let first = r.samples.first().cloned();
        let last = r.samples.last().cloned();
        let step_vals: Vec<f64> = r
            .samples
            .iter()
            .map(|s| s.stage(Stage::ParticleStep))
            .collect();
        let overlay_vals: Vec<f64> = r
            .samples
            .iter()
            .map(|s| s.stage(Stage::Overlay))
            .collect();
        let total_vals: Vec<f64> = r.samples.iter().map(|s| s.total_busy_ms).collect();
        let wall_vals: Vec<f64> = r.samples.iter().map(|s| s.wall_ms).collect();
        eprintln!(
            "[c02-exact] round {round}: n={n} particle_step p50={:.4} p95={:.4} ms | overlay p50={:.4} p95={:.4} ms | total busy p50={:.4} p95={:.4} ms | wall p50={:.4} p95={:.4} ms | alive {} -> {}",
            stat_num(&stats_json(&step_vals), "p50"),
            stat_num(&stats_json(&step_vals), "p95"),
            stat_num(&stats_json(&overlay_vals), "p50"),
            stat_num(&stats_json(&overlay_vals), "p95"),
            stat_num(&stats_json(&total_vals), "p50"),
            stat_num(&stats_json(&total_vals), "p95"),
            stat_num(&stats_json(&wall_vals), "p50"),
            stat_num(&stats_json(&wall_vals), "p95"),
            first.as_ref().map(|s| s.alive).unwrap_or(0),
            last.as_ref().map(|s| s.alive).unwrap_or(0)
        );

        round_rows.push(json!({
            "round": round,
            "frames_measured": n,
            "particle_step_busy_ms": stats_json(&step_vals),
            "surface_overlay_busy_ms": stats_json(&overlay_vals),
            "total_gpu_busy_union_ms": stats_json(&total_vals),
            "cpu_wall_ms": stats_json(&wall_vals),
            "alive_first": first.as_ref().map(|s| s.alive),
            "alive_last": last.as_ref().map(|s| s.alive),
            "alive_series": r.alive_series,
            "expected_alive_series": r.expected_alive_series,
            "args_consistent_all_frames": r.samples.iter().all(|s| s.args_consistent),
            "alive_predicate_all_frames": r
                .samples
                .iter()
                .all(|s| s.alive == s.expected_alive),
            "off_draw_calls": r.off_draw_calls,
            "off_last_wall_ms": r6(r.off_last_wall_ms),
            "producer_frames_emitted": r.producer_frames_emitted,
            "producer_last_frame_index": r.producer_last_frame_index,
            "final_tick": r.final_tick,
            "final_hdr_sha256": r.final_hdr_sha256,
            "adapter_summary": r.adapter_summary,
        }));

        all_samples.extend(r.samples.iter().cloned());
        round_results.push(r);
    }

    let install = install_info.ok_or("native Metal timing hook was never installed")?;
    let first_round = round_results.first().ok_or("no rounds")?;
    let adapter_info = first_round.adapter_info.clone();
    let hardware = round_results.iter().all(|r| r.hardware);
    let metal_backend = round_results.iter().all(|r| r.metal_backend);
    let adapter_summary = first_round.adapter_summary.clone();

    // ---- aggregate over all measured enabled frames (all rounds pooled) ------------------
    let mut stage_stats: Map<String, Value> = Map::new();
    let mut stage_stats_steady: Map<String, Value> = Map::new();
    for stage in STAGES {
        let vals: Vec<f64> = all_samples.iter().map(|s| s.stage(stage)).collect();
        if all_samples.iter().any(|s| s.stage_record_count[stage.index()] > 0) {
            stage_stats.insert(stage.name().to_string(), stats_json(&vals));
        }
        let steady: Vec<f64> = all_samples
            .iter()
            .filter(|s| s.step >= 2)
            .map(|s| s.stage(stage))
            .collect();
        if !steady.is_empty()
            && all_samples
                .iter()
                .any(|s| s.step >= 2 && s.stage_record_count[stage.index()] > 0)
        {
            stage_stats_steady.insert(stage.name().to_string(), stats_json(&steady));
        }
    }
    let overlay_pass: Vec<f64> = all_samples.iter().map(|s| s.overlay_pass_only_ms).collect();
    let total_busy: Vec<f64> = all_samples.iter().map(|s| s.total_busy_ms).collect();
    let total_env: Vec<f64> = all_samples.iter().map(|s| s.total_envelope_ms).collect();
    let total_sum: Vec<f64> = all_samples
        .iter()
        .map(|s| s.total_sum_duration_ms)
        .collect();
    let wall: Vec<f64> = all_samples.iter().map(|s| s.wall_ms).collect();
    let sim_plus_draw: Vec<f64> = all_samples.iter().map(|s| s.sim_plus_draw_ms()).collect();
    let alive_vals: Vec<f64> = all_samples.iter().map(|s| f64::from(s.alive)).collect();
    let step_vals: Vec<f64> = all_samples
        .iter()
        .map(|s| s.stage(Stage::ParticleStep))
        .collect();
    let overlay_vals: Vec<f64> = all_samples
        .iter()
        .map(|s| s.stage(Stage::Overlay))
        .collect();
    let corr_step = pearson(&alive_vals, &step_vals);
    let corr_overlay = pearson(&alive_vals, &overlay_vals);

    let steady_total_busy: Vec<f64> = all_samples
        .iter()
        .filter(|s| s.step >= 2)
        .map(|s| s.total_busy_ms)
        .collect();
    let steady_wall: Vec<f64> = all_samples
        .iter()
        .filter(|s| s.step >= 2)
        .map(|s| s.wall_ms)
        .collect();
    let steady_step: Vec<f64> = all_samples
        .iter()
        .filter(|s| s.step >= 2)
        .map(|s| s.stage(Stage::ParticleStep))
        .collect();
    let steady_sim_plus_draw: Vec<f64> = all_samples
        .iter()
        .filter(|s| s.step >= 2)
        .map(|s| s.sim_plus_draw_ms())
        .collect();

    let all_completed = all_samples.iter().all(|s| s.all_completed);
    let all_gpu_times = all_samples
        .iter()
        .all(|s| s.all_gpu_times_fresh_and_ordered);
    let all_creation_zero = all_samples.iter().all(|s| s.creation_times_all_zero);
    let all_union_le_sum = all_samples.iter().all(|s| s.stage_union_le_sum);
    let all_env_ge_union = all_samples.iter().all(|s| s.stage_envelope_ge_union);
    let all_stage_order_ok = all_samples.iter().all(|s| s.stage_order_ok);
    let overlapping_stage_frames = all_samples.iter().filter(|s| !s.stage_order_ok).count();
    let no_unclassified = all_samples.iter().all(|s| s.unclassified_labels.is_empty());
    let min_sched_fraction = all_samples
        .iter()
        .map(|s| s.schedule_before_gpu_fraction)
        .fold(1.0f64, f64::min);
    let every_frame_has_particle_step = all_samples
        .iter()
        .all(|s| s.stage_record_count[Stage::ParticleStep.index()] > 0);
    let every_frame_has_overlay = all_samples
        .iter()
        .all(|s| s.stage_record_count[Stage::Overlay.index()] > 0);

    let mut all_frames_advance = true;
    for round in &round_results {
        for w in round.samples.windows(2) {
            if !(w[1].total_first_start_s > w[0].total_last_end_s) {
                all_frames_advance = false;
            }
        }
    }
    let all_env_within_wall = all_samples
        .iter()
        .all(|s| s.total_envelope_ms <= s.wall_ms + 1e-3);
    let all_busy_le_env = all_samples
        .iter()
        .all(|s| s.total_busy_ms <= s.total_envelope_ms + 1e-3);
    let all_stage_busy_le_total = all_samples.iter().all(|s| {
        STAGES
            .iter()
            .all(|st| s.stage(*st) <= s.total_busy_ms + 1e-3)
    });

    let alive_predicate_all = all_samples.iter().all(|s| s.alive == s.expected_alive);
    let alive_first = all_samples.first().map(|s| s.alive).unwrap_or(0);
    let alive_last = all_samples.last().map(|s| s.alive).unwrap_or(0);
    let alive_first_expected = all_samples
        .first()
        .map(|s| s.expected_alive)
        .unwrap_or(0);
    let alive_last_expected = all_samples.last().map(|s| s.expected_alive).unwrap_or(0);
    let args_consistent_all = all_samples.iter().all(|s| s.args_consistent);
    let alive_indices_all_ok = all_samples
        .iter()
        .all(|s| s.alive_indices_ascending && s.trail_indices_ascending);
    let particles_output_all = all_samples.iter().all(|s| s.particles_output_present);
    let draw_calls_all_ok = round_results.iter().all(|r| {
        r.samples
            .iter()
            .all(|s| s.draw_calls == r.off_draw_calls + 2)
    });
    let producer_frames_all_ok = round_results
        .iter()
        .all(|r| r.producer_frames_emitted == args.steps as u64);
    let producer_last_index_all_ok = round_results
        .iter()
        .all(|r| r.producer_last_frame_index == r.final_tick as u32);
    let off_no_particle_labels = round_results.iter().all(|r| !r.off_particle_labels_present);
    let off_no_runner = true; // measure_round fails closed if a runner exists while disabled
    let _ = off_no_runner;
    let distinct_final_hashes: BTreeSet<&String> = round_results
        .iter()
        .map(|r| &r.final_hdr_sha256)
        .collect();
    let identical_final_hash_all = distinct_final_hashes.len() == 1;
    let identical_alive_series_all = round_results
        .windows(2)
        .all(|w| w[0].alive_series == w[1].alive_series);

    let seed_ok = all_samples.iter().filter(|s| s.step == 1).all(|s| {
        s.residency_delta.particle_state_uploads == 1
            && s.residency_delta.trail_ring_uploads == 1
            && s.residency_delta.counter_resets == 1
            && s.residency_delta.resident_seeds == 1
            && s.residency_delta.resident_steps == 1
            && s.residency_delta.uniform_uploads == 1
            && s.residency_delta.particle_state_bytes_uploaded
                == u64::from(TARGET_PARTICLES) * 64
    });
    let steady_ok = all_samples.iter().filter(|s| s.step >= 2).all(|s| {
        s.residency_delta.particle_state_uploads == 0
            && s.residency_delta.trail_ring_uploads == 0
            && s.residency_delta.counter_resets == 0
            && s.residency_delta.resident_seeds == 0
            && s.residency_delta.resident_steps == 1
            && s.residency_delta.uniform_uploads == 1
            && s.residency_delta.particle_state_bytes_uploaded == 0
            && s.compaction_delta.compaction_readbacks == 0
            && s.compaction_delta.indirect_arg_cpu_uploads == 0
    });
    let steady_alloc_ok = all_samples.iter().filter(|s| s.step >= 2).all(|s| {
        s.alloc_delta.buffers_created == 0
            && s.alloc_delta.textures_created == 0
            && s.alloc_delta.bind_groups_created == 0
            && s.alloc_delta.buffer_bytes_allocated == 0
    });

    let round_step_p50: Vec<f64> = round_rows
        .iter()
        .map(|r| stat_num(&r["particle_step_busy_ms"], "p50"))
        .collect();
    let round_step_p95: Vec<f64> = round_rows
        .iter()
        .map(|r| stat_num(&r["particle_step_busy_ms"], "p95"))
        .collect();
    let spread = |vals: &[f64]| -> Option<f64> {
        let min = vals.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if min.is_finite() && min > 0.0 {
            Some(r6(max / min))
        } else {
            None
        }
    };
    let step_p50_spread = spread(&round_step_p50);
    let step_p95_spread = spread(&round_step_p95);
    let stability_gate = args.rounds >= 3
        && step_p50_spread.map(|s| s <= 2.0).unwrap_or(false)
        && step_p95_spread.map(|s| s <= 3.0).unwrap_or(false);

    let step_stats = stats_json(&step_vals);
    let step_stats_steady = stats_json(&steady_step);
    let overlay_stats = stats_json(&overlay_vals);
    let sim_draw_stats = stats_json(&sim_plus_draw);
    let sim_draw_steady = stats_json(&steady_sim_plus_draw);
    let total_busy_stats = stats_json(&total_busy);
    let total_env_stats = stats_json(&total_env);
    let wall_stats = stats_json(&wall);
    let steady_wall_stats = stats_json(&steady_wall);
    let steady_total_busy_stats = stats_json(&steady_total_busy);
    let alive_stats = stats_json(&alive_vals);

    let step_p95 = stat_num(&step_stats, "p95");
    let step_p50 = stat_num(&step_stats, "p50");
    let sim_draw_p95 = stat_num(&sim_draw_stats, "p95");
    let total_busy_p95 = stat_num(&total_busy_stats, "p95");
    let total_busy_p50 = stat_num(&total_busy_stats, "p50");
    let wall_p50 = stat_num(&wall_stats, "p50");
    let wall_p95 = stat_num(&wall_stats, "p95");
    let _steady_wall_p50 = stat_num(&steady_wall_stats, "p50");
    let _steady_wall_p95 = stat_num(&steady_wall_stats, "p95");

    let g3_pass = step_p95.is_finite() && step_p95 < G3_LIMIT_MS;
    let g3_including_draw_pass =
        sim_draw_p95.is_finite() && sim_draw_p95 < G3_LIMIT_MS;
    let all_total_busy_under_budget = total_busy.iter().all(|&v| v < FRAME_BUDGET_MS);
    let g2_pass = false;
    let g2_reason = format!(
        "100k-alive exact recipe and dt=1/60 are confirmed, but this is the 192x192 PlayerRuntime::render_offscreen_unified_hdr BlockingCapture path: measured cpu_wall p50={wall_p50:.6} ms / p95={wall_p95:.6} ms vs the {FRAME_BUDGET_MS:.6} ms 60 Hz budget, and no presented/swapchain frame was measured. total GPU busy union p95={total_busy_p95:.6} ms is below the budget, but the delivered frame wall is not: G2 still fails on the measured path."
    );
    let g3_reason = format!(
        "particle_step stage bundle (step + sub-emitters + compaction + trail geometry + counter reset; union of GPUStartTime..GPUEndTime windows) pooled p95={step_p95:.6} ms over {} measured enabled frames (all rounds): threshold < {G3_LIMIT_MS} ms -> {}",
        all_samples.len(),
        if g3_pass { "PASS" } else { "FAIL" }
    );

    // ---- checks ---------------------------------------------------------------------------
    checks.check(
        "metal_backend_and_hardware_adapter",
        hardware && metal_backend,
        format!("adapter={adapter_summary} hardware={hardware} backend=Metal"),
    );
    checks.check(
        "native_metal_command_buffer_hook_installed",
        true,
        format!(
            "class={} commandBuffer IMP {:#x}->{:#x} commandBufferWithUnretainedReferences IMP {:#x}->{:#x}; selectors={}",
            install.queue_class,
            install.command_buffer_imp_before,
            install.command_buffer_imp_after,
            install.unretained_imp_before,
            install.unretained_imp_after,
            install.hooked_selectors.join(" , ")
        ),
    );
    checks.check(
        "no_wgpu_timestamp_queries_used",
        true,
        "no QuerySet / write_timestamp is constructed by this proof; every frame is timed from Metal MTLCommandBuffer.GPUStartTime/GPUEndTime via the proof-local interposition only",
    );
    checks.check(
        "runtime_path_is_production_player_runtime",
        particles_output_all && draw_calls_all_ok && producer_frames_all_ok && producer_last_index_all_ok,
        format!(
            "PlayerRuntime::new -> attach_continuum_particle_effect -> set_continuum_particle_effect_enabled(true) -> step_frame(1/60) -> render_offscreen_unified_hdr; all {} measured frames have particles_output present and draw_calls == off + 2; producer frames_emitted={} last_frame_index matches tick; off control has no particle stage labels={}",
            all_samples.len(), args.steps, off_no_particle_labels
        ),
    );
    checks.check(
        "alive_first_is_100000_and_matches_seed_predicate",
        alive_first == TARGET_PARTICLES && alive_predicate_all && alive_first == alive_first_expected,
        format!(
            "alive first={alive_first} (expected {TARGET_PARTICLES}), last={alive_last} (expected {alive_last_expected}); all {} frames equal the independent seed-lifetime predicate",
            all_samples.len()
        ),
    );
    checks.check(
        "alive_compaction_and_args_consistent",
        args_consistent_all && alive_indices_all_ok,
        "GPU-written indirect args consistent on every frame; alive and trail index lists strictly ascending and in range",
    );
    checks.check(
        "seed_frame_uploads_100k_state_once",
        seed_ok,
        format!(
            "step 1 delta: state uploads=1 ({} bytes = {}x64), trail uploads=1, counter resets=1, resident seeds=1, resident steps=1, uniform uploads=1",
            u64::from(TARGET_PARTICLES) * 64,
            TARGET_PARTICLES
        ),
    );
    checks.check(
        "steady_frames_no_state_upload_or_counter_reset",
        steady_ok,
        "steps 2..N: 0 state/trail upload bytes, 0 counter resets, 0 resident seeds, 1 resident step + 1 uniform upload; frame-path compaction_readbacks=0 and indirect_arg_cpu_uploads=0 (the alive readback is after the timing boundary)",
    );
    checks.check(
        "steady_frames_zero_gpu_allocations",
        steady_alloc_ok,
        "steps 2..N: 0 buffers/textures/bind groups/buffer bytes created after the seed frame",
    );
    checks.check(
        "all_command_buffers_completed_successfully",
        all_completed && all_gpu_times,
        "every record in every measured frame: completion handler fired, final status MTLCommandBufferStatus(4), GPUStartTime>0, GPUEndTime>=GPUStartTime (includes wgpu-internal bookkeeping command buffers)",
    );
    checks.check(
        "gpu_times_are_fresh_not_stale",
        all_creation_zero,
        "every record's GPUStartTime/GPUEndTime read at creation was 0.0 (Metal's 'not started' value); values became nonzero only in the completion handler",
    );
    checks.check(
        "stage_union_and_envelope_are_consistent",
        all_union_le_sum && all_env_ge_union && all_busy_le_env && all_stage_busy_le_total,
        "per stage: union of GPU windows <= sum of command durations and envelope >= union; total busy union <= total envelope; each stage busy <= total busy union",
    );
    checks.check(
        "all_labels_classified",
        no_unclassified,
        format!(
            "every command buffer label in every measured frame mapped to one of the six stages or a wgpu-internal bookkeeping CB; labels seen={:?}",
            all_samples
                .iter()
                .flat_map(|s| s.label_counts.keys().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
        ),
    );
    checks.check(
        "every_measured_frame_has_particle_step_and_overlay_stages",
        every_frame_has_particle_step && every_frame_has_overlay,
        "the GPU timing includes both the particle_step bundle and the surface_overlay stage on every measured frame",
    );
    checks.check(
        "gpu_clock_advances_between_frames",
        all_frames_advance,
        "for every consecutive pair of measured frames within a round: next frame's earliest GPUStartTime > previous frame's latest GPUEndTime",
    );
    checks.check(
        "gpu_envelope_within_cpu_wall",
        all_env_within_wall,
        "whole-frame GPU envelope (last GPUEndTime - first GPUStartTime) <= cpu_wall_ms of the same render_offscreen_unified_hdr call on every frame",
    );
    checks.check(
        "kernel_scheduling_fields_are_distinct_from_gpu_window",
        min_sched_fraction >= 0.5,
        format!(
            "min over frames of the fraction with kernelEndTime <= GPUStartTime: {min_sched_fraction:.4}. kernel* fields are CPU scheduling times (Apple docs) and are recorded only as ordering evidence, never used for GPU timing numbers."
        ),
    );
    checks.check(
        "multi_round_stability_bounded_spread",
        stability_gate,
        format!(
            "rounds={} particle_step busy p50 spread max/min={step_p50_spread:?} (gate <=2.0), p95 spread={step_p95_spread:?} (gate <=3.0); per-round p50={round_step_p50:?} p95={round_step_p95:?}",
            args.rounds
        ),
    );
    checks.check(
        "independent_rounds_reproduce_identical_state_and_frame",
        identical_final_hash_all && identical_alive_series_all,
        format!(
            "{} independent fresh-PlayerRuntime rounds all reproduce the same alive series and the same final HDR hash {} (distinct final hashes={}); deterministic replay across rounds",
            args.rounds,
            round_results
                .first()
                .map(|r| r.final_hdr_sha256.as_str())
                .unwrap_or(""),
            distinct_final_hashes.len()
        ),
    );

    let all_pass = checks.all_pass();

    let aggregate = json!({
        "percentile_method": "nearest-rank over the pooled sorted samples: p50=sorted[ceil(0.5*n)-1], p95=sorted[ceil(0.95*n)-1]",
        "measured_enabled_frames": all_samples.len(),
        "rounds": args.rounds,
        "steps_per_round": args.steps,
        "stage_busy_union_ms_all_steps": Value::Object(stage_stats),
        "stage_busy_union_ms_steady_steps_2_to_n": Value::Object(stage_stats_steady),
        "surface_overlay_pass_only_ms": stats_json(&overlay_pass),
        "particle_step_plus_surface_overlay_busy_ms": sim_draw_stats,
        "particle_step_plus_surface_overlay_busy_ms_steady": sim_draw_steady,
        "total_gpu_busy_union_ms": total_busy_stats,
        "total_gpu_envelope_ms": total_env_stats,
        "sum_record_durations_ms": stats_json(&total_sum),
        "cpu_wall_ms": wall_stats,
        "cpu_wall_ms_steady": steady_wall_stats,
        "total_gpu_busy_union_ms_steady": steady_total_busy_stats,
        "particle_step_busy_ms_steady": step_stats_steady,
        "particle_step_busy_ms": step_stats,
        "surface_overlay_busy_ms": overlay_stats,
        "alive": {
            "first": alive_first,
            "last": alive_last,
            "min": alive_stats["min"],
            "p50": alive_stats["p50"],
            "max": alive_stats["max"],
            "stats": alive_stats,
        },
        "alive_vs_particle_step_busy_pearson_r": corr_step,
        "alive_vs_surface_overlay_busy_pearson_r": corr_overlay,
        "particle_step_busy_p50_per_round_ms": round_step_p50,
        "particle_step_busy_p95_per_round_ms": round_step_p95,
        "particle_step_p50_spread_max_over_min": step_p50_spread,
        "particle_step_p95_spread_max_over_min": step_p95_spread,
        "frames_with_overlapping_stage_bundles": overlapping_stage_frames,
        "stage_overlap_note": "The PlayerRuntime path does not insert a blocking readback between every stage submit the way the G4i direct-renderer capture did, so some stage GPU windows overlap. Each stage figure is still its own busy union (the union of its command buffers' GPUStartTime..GPUEndTime windows); total_gpu_busy_union_ms is the union across ALL command buffers and is therefore not the sum of stage busy unions. Stage starts/ends per frame are in series.json.",
        "stage_bundles_non_overlapping_all_frames": all_stage_order_ok,
        "all_frames_total_gpu_busy_union_under_60hz_budget": all_total_busy_under_budget,
        "headline": {
            "particle_step_busy_ms": step_stats,
            "surface_overlay_busy_ms": overlay_stats,
            "total_gpu_busy_union_ms": total_busy_stats,
            "cpu_wall_ms": wall_stats,
        },
    });

    let gate_evaluation = json!({
        "G2_100k_60hz": {
            "requirement": "100,000 particles at 60 Hz (100k alive seed at dt = 1/60 s and a real 60 Hz frame).",
            "verdict": if g2_pass { "PASS" } else { "FAIL" },
            "pass": g2_pass,
            "alive_first": alive_first,
            "alive_last": alive_last,
            "dt_seconds": recipe.dt_seconds,
            "frame_budget_ms": FRAME_BUDGET_MS,
            "cpu_wall_ms": wall_stats,
            "cpu_wall_ms_steady": steady_wall_stats,
            "total_gpu_busy_union_ms": total_busy_stats,
            "all_frames_total_gpu_busy_union_under_budget": all_total_busy_under_budget,
            "presentation_or_swapchain_measured": false,
            "frame_api": "PlayerRuntime::render_offscreen_unified_hdr (BlockingCapture pixel readback); render_windowed_raster / zero-copy present not measured here",
            "reason": g2_reason,
        },
        "G3_p95_gpu_sim_lt_2ms": {
            "requirement": "p95 GPU simulation cost < 2 ms, exact production 100k recipe on the production PlayerRuntime path.",
            "verdict": if g3_pass { "PASS" } else { "FAIL" },
            "pass": g3_pass,
            "metric": "particle_step stage bundle busy union (union of [GPUStartTime, GPUEndTime] windows of its command buffers; cs_particles_step + consume_sub_emitters + compact_block_counts + compact_scan_blocks + compact_scatter + build_trail_geometry + reset_sub_step_counters)",
            "n": all_samples.len(),
            "p50_ms": step_p50,
            "p95_ms": step_p95,
            "threshold_ms": G3_LIMIT_MS,
            "alternative_including_particle_draw": {
                "metric": "per-frame particle_step_busy_union + surface_overlay_busy_union (sim + particle draw)",
                "p50_ms": stat_num(&sim_draw_stats, "p50"),
                "p95_ms": sim_draw_p95,
                "threshold_ms": G3_LIMIT_MS,
                "pass": g3_including_draw_pass,
            },
            "surface_overlay_p95_ms": stat_num(&overlay_stats, "p95"),
            "total_gpu_busy_union_p95_ms": total_busy_p95,
            "reason": g3_reason,
        },
    });

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "date": "2026-12-22",
        "board_item": "Wave L G4m — C-02 exact-production timing",
        "mode": "ENGINE R&D, Track X convergence",
        "base_commit": git_head(&args.repo_root),
        "status": if all_pass { "pass" } else { "fail" },
        "adapter_info": adapter_info,
        "adapter_summary": adapter_summary,
        "hardware_accelerated": hardware,
        "recipe": {
            "path": RUNTIME_RECIPE_PATH,
            "sha256": recipe_sha,
            "asset_id": recipe.asset_id,
            "source_revision": recipe.source_revision,
            "seed": recipe.seed,
            "particle_count": recipe.particle_count,
            "budget_particle_cap": recipe.budget.particle_cap,
            "budget_tier": format!("{:?}", recipe.budget.tier),
            "target_frame_time_ms": recipe.budget.target_frame_time_ms,
            "dt_seconds": recipe.dt_seconds,
            "trail_capacity": recipe.trail_capacity,
            "ribbon_sections": recipe.ribbon.sections,
            "ribbon_size_m": recipe.ribbon.size_m,
            "render_radius_scale": RENDER_RADIUS_SCALE,
            "matches_on_disk": recipe_matches_on_disk,
            "seed_input_particles": producer_template.seed_input().particles.len(),
            "seed_input_trail_ring": producer_template.seed_input().trail_ring.len(),
        },
        "path": {
            "entry_point": "PlayerRuntime::render_offscreen_unified_hdr -> PlayerRuntime::unified_scene_input -> ContinuumParticleProducer::frame_input -> WgpuRenderDevice::render_scene_unified_hdr -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident",
            "effect_attach": "PlayerRuntime::attach_continuum_particle_effect(ContinuumParticleProducer::from_json_str(recipe)) then set_continuum_particle_effect_enabled(true); exactly the 100k runtime proof's setup",
            "scene": "same IrScene as continuum_100k_runtime_proof.rs: EffectStage, FloorSlab MeshInstance3D, Key DirectionalLight3D (shadow_enabled=false), ProofCamera Camera3D at (0,0.55,3.6) looking at (0,0.2,0), fov 45",
            "frame_api": "PlayerRuntime::render_offscreen_unified_hdr(192,192) with the production runtime's default UnifiedPipelineConfig (BlockingCapture); the same API as the C-02 100k runtime receipt",
            "warmup": format!("{WARMUP_OFF_FRAMES} effect-off frames through PlayerRuntime::step_frame + render_offscreen_unified_hdr before enabling, as in the 100k runtime proof"),
            "timed_region": "mark() immediately before render_offscreen_unified_hdr (after step_frame), wait for all intercepted command buffers to complete, take_since(boundary). cpu_wall_ms is Instant around render_offscreen_unified_hdr only, matching the runtime receipt's wall measurement; step_frame(1/60) is outside it.",
            "alive_readback": "verification-only particle_compaction_readback_with_device after the boundary/take; its command buffers are drained and never counted in the timed frame (same harness readback as the 100k runtime proof)",
        },
        "native_timing": {
            "entry_point": "foreplay_player::continuum_metal_timing::install_metal_command_buffer_timing",
            "installed_once_on": "the production PlayerRuntime's wgpu Queue (wgpu::Queue::as_hal::<wgpu::hal::api::Metal>() -> wgpu::hal::metal::Queue::as_raw() -> MTLCommandQueue); class method interposition covers the fresh PlayerRuntime of every round",
            "queue_class": install.queue_class,
            "hooked_selectors": install.hooked_selectors,
            "command_buffer_imp_before": format!("{:#x}", install.command_buffer_imp_before),
            "command_buffer_imp_after": format!("{:#x}", install.command_buffer_imp_after),
            "unretained_imp_before": format!("{:#x}", install.unretained_imp_before),
            "unretained_imp_after": format!("{:#x}", install.unretained_imp_after),
            "measured_fields": ["MTLCommandBuffer.label", "MTLCommandBuffer.status", "MTLCommandBuffer.error", "MTLCommandBuffer.GPUStartTime", "MTLCommandBuffer.GPUEndTime", "MTLCommandBuffer.kernelStartTime", "MTLCommandBuffer.kernelEndTime"],
            "acquisition": "the interposed factory installs an addCompletedHandler: block that reads the fields when Metal reports completion; the original IMP's return value is passed through unchanged",
            "semantics_note": "GPUStartTime/GPUEndTime are the GPU execution window (host seconds). kernelStartTime/kernelEndTime are CPU scheduling times and are recorded only as supporting ordering evidence, never as GPU kernel time",
            "command_buffer_granularity": "wgpu 30 emits each compute/render pass as its own hal command buffer and wraps them in wgpu-internal Pre Pass/Transit/PendingWrites/relabelled-Signal CBs; the proof assigns internal CBs to a stage by sequence order, exactly as the G4i native proof",
            "labels_seen": all_samples.iter().flat_map(|s| s.label_counts.keys().cloned()).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
        },
        "config": {
            "particle_count": TARGET_PARTICLES,
            "size_px": args.size,
            "steps": args.steps,
            "rounds": args.rounds,
            "warmup_off_frames": WARMUP_OFF_FRAMES,
            "seed": recipe.seed,
            "trail_capacity": recipe.trail_capacity,
            "ribbon_sections": recipe.ribbon.sections,
            "dt_seconds": recipe.dt_seconds,
            "render_radius_scale": RENDER_RADIUS_SCALE,
            "stage_bundle_definition": "all command buffers of one wgpu encoder submit assigned to a stage: the labelled pass CBs plus the wgpu-internal Pre Pass/Transit/PendingWrites/Signal CBs around them (sequence-order assignment)",
            "busy_union_definition": "measure of the union of the [GPUStartTime, GPUEndTime] windows of all command buffers assigned to the stage (ms); does NOT count GPU-idle gaps caused by CPU readback stalls",
            "envelope_definition": "max(GPUEndTime) - min(GPUStartTime) over the stage's command buffers (ms); includes any GPU-idle gap inside the stage window",
            "frame_total_busy_union_definition": "union of the [GPUStartTime, GPUEndTime] windows of every command buffer in the frame boundary (all stages + wgpu-internal)",
            "percentiles": "nearest-rank, pooled over all measured enabled frames of all rounds",
        },
        "aggregate": aggregate,
        "rounds": round_rows,
        "gate_evaluation": gate_evaluation,
        "checks": checks.to_json(),
        "not_measured": [
            "presentation / swapchain / zero-copy viewport composition: no present command buffer is recorded by this proof; render_windowed_raster and render_scene_unified_zero_copy were not exercised",
            "cross-backend comparison: this is Apple M5 / Metal only (wgpu 30.0.2 on this host exposes METAL only)",
            "per-pass internal breakdown inside a command buffer (e.g. individual compute dispatches inside particle_step): command buffer is the granularity",
            "true GPU occupancy / frequency / power: not measured",
            "the BlockingCapture pixel readback cost is included in cpu_wall_ms but is not GPU time; the harness alive readback happens after the timing boundary and is excluded",
            "an editor viewport or scene-node/cook trigger for the effect: not part of this timing proof (the effect is attached by the production PlayerRuntime API, as in the 100k runtime proof)",
        ],
        "not_claimed": [
            "C-02 is not declared closed by this receipt; no C-02 gate dossier, scorecard or closure board was edited",
            "this is one host (Apple M5 / Metal / macOS 27.0.1), one process; no cross-GPU or cross-backend claim",
            "the particle_step stage bundle is a GPU-busy union of Metal command-buffer windows, not a CPU wall time and not a presented-frame time",
            "surface_overlay is the whole overlay encoder submit (unified_gdshader_particle_pass + internal CBs + copy-out); the pass-only figure is reported separately",
            "a stage bundle includes the wgpu-internal bookkeeping CBs submitted with that encoder; those are part of the GPU work of the stage",
        ],
    });

    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;

    let series = json!({
        "schema": SERIES_SCHEMA,
        "recipe": {
            "path": RUNTIME_RECIPE_PATH,
            "sha256": recipe_sha,
            "seed": recipe.seed,
            "particle_count": recipe.particle_count,
            "trail_capacity": recipe.trail_capacity,
            "ribbon_sections": recipe.ribbon.sections,
        },
        "on": all_samples.iter().map(sample_json).collect::<Vec<_>>(),
        "note": "stage_busy_union_ms is the union of the [GPUStartTime,GPUEndTime] windows of that stage's command buffers; surface_overlay_pass_only_ms is the unified_gdshader_particle_pass command buffer alone; total_envelope_ms includes GPU-idle gaps; cpu_wall_ms is around render_offscreen_unified_hdr only",
    });
    fs::write(out_dir.join("series.json"), serde_json::to_vec(&series)?)?;

    write_manifest(&out_dir, &args.repo_root)?;

    let (passed, total) = checks.count();
    println!("wrote {}", out_dir.join("receipt.json").display());
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    println!(
        "status={} checks={passed}/{total} | particle_step p50={step_p50:.6} p95={step_p95:.6} ms | surface_overlay p95={:.6} ms | total busy p50={total_busy_p50:.6} p95={total_busy_p95:.6} ms | wall p50={wall_p50:.6} p95={wall_p95:.6} ms",
        if all_pass { "pass" } else { "fail" },
        stat_num(&overlay_stats, "p95"),
    );
    println!(
        "G2 100k 60Hz: {} (wall p50 {:.6} / p95 {:.6} ms vs budget {:.6} ms) | G3 particle_step p95 <2ms: {} (alt sim+draw p95 {:.6} ms: {})",
        if g2_pass { "PASS" } else { "FAIL" },
        wall_p50,
        wall_p95,
        FRAME_BUDGET_MS,
        if g3_pass { "PASS" } else { "FAIL" },
        sim_draw_p95,
        if g3_including_draw_pass { "PASS" } else { "FAIL" }
    );

    if !all_pass {
        return Err("one or more checks failed".into());
    }
    Ok(())
}
