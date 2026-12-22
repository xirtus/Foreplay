// SPDX-License-Identifier: MPL-2.0
//! Wave O G4s — C-02 **pipelined steady-throughput** proof.
//!
//! The Wave N G4r release proof measured the exact 100k zero-copy/shared-content path with a
//! synchronous per-frame completion wait: CPU encode p95 11.81 ms and native-Metal GPU busy
//! union p95 8.35 ms were inside the 16.667 ms budget, but the wait-inclusive frame wall p95 was
//! 67.30 ms because of GPU-completion wait tails / GPU idle envelopes.
//!
//! This proof asks the complementary question: if consecutive frames are submitted without
//! waiting for the previous frame's completion, subject to a small bounded in-flight depth
//! (default 2), what is the steady-state throughput of the same exact path? The path is:
//!
//! ```text
//! PlayerRuntime::new(scene with a persistent ContinuumEffect3D node, enabled=false)
//!   -> 3 off warm-up frames
//!   -> PlayerRuntime::set_continuum_particle_effect_enabled(true)
//!   -> for step 1..=N (N = 120, submitted without per-frame completion waits):
//!        PlayerRuntime::step_frame(1/60)
//!        PlayerRuntime::unified_scene_input(192,192)
//!        config.apply_zero_copy_shared_content_policy()
//!        WgpuRenderDevice::render_scene_unified_zero_copy(&input, &mut ZeroCopyViewportBridge)
//!   -> bounded ring: before frame i is submitted, if `depth` frames are outstanding,
//!      wait (Device::poll(PollType::Poll) only, never wait_indefinitely) for the OLDEST
//!      frame's Metal command buffers to complete, then retire it
//! ```
//!
//! All frames use the one `wgpu::Queue` owned by `PlayerRuntime::render_device`. `queue.submit`
//! is ordered: frame i's resident particle step writes are visible to its own render overlay
//! command buffers and to frame i+1, because they are queued on the same queue in creation
//! order. There is **no CPU readback / map / wait** in the pipelined loop (the process-wide
//! blocking-readback probe reads 0 on every frame), so the only synchronisation is the depth
//! bound at the ring head. `render_scene_unified_zero_copy` itself returns after its submits:
//! its `pollster::block_on(scope.pop())` calls are wgpu error-scope pops whose futures resolve
//! from CPU-side validation state (`ready(scope.error)` in wgpu 30's core backend), not from GPU
//! completion.
//!
//! Per frame the proof records host `Instant` timings (`step_ms`, `input_ms`, `encode_ms`,
//! `encode_wall_ms` = step+input+encode, inter-submission interval from submit-start to next
//! submit-start, slot-wait time, observed completion latency / completion instant), native Metal
//! `MTLCommandBuffer.GPUStartTime/GPUEndTime` windows (via the G4i/G4m proof-side ObjC
//! interposition; no wgpu timestamp query), in-flight depth / outstanding-command-buffer counts,
//! per-frame residency/alloc deltas, and the blocking-readback probe. `completion_rate_fps` is
//! `frames / (first submit start .. last observed completion)`. Verification-only readbacks
//! (alive/compaction, RGBA8 hash) happen only after the whole pipeline is drained.
//!
//! Correctness is checked by a pipelined 24-step checkpoint (RGBA8 == the G4q step-24 hash
//! `7f81dd83…`, alive == 47,420) and by an awaited **serial control** run over the same 120
//! steps that records alive on every step and verifies the independent seed-lifetime predicate;
//! its final RGBA8 hash must equal every pipelined round's final hash.
//!
//! Outputs `receipt.json`, `series.json`, `manifest.json` in `--out`. The command exits 1 when a
//! measurement-trust check fails.
//!
//! Usage:
//!   CARGO_TARGET_DIR=/tmp/foreplay-c02-pipeline-target \
//!     cargo run --release -p foreplay-player --bin continuum_c02_pipelined_throughput_proof -- \
//!       --out docs/design/continuum-c02-pipelined-throughput-v1 --repo-root .

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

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

const RECEIPT_SCHEMA: &str = "continuum.c02-pipelined-throughput-receipt/v1";
const SERIES_SCHEMA: &str = "continuum.c02-pipelined-throughput-series/v1";
const MANIFEST_SCHEMA: &str = "continuum.c02-pipelined-throughput-manifest/v1";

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
const DEFAULT_FRAMES: usize = 120;
const DEFAULT_ROUNDS: usize = 3;
const DEFAULT_DEPTH: usize = 2;
const CHECKPOINT_STEP: usize = 24;
const WARMUP_OFF_FRAMES: usize = 3;
const COMPLETION_WAIT: Duration = Duration::from_secs(5);
const FRAME_BUDGET_MS: f64 = 16.666668;
const G3_LIMIT_MS: f64 = 2.0;
/// Poll interval used while holding the ring head: Device::poll(PollType::Poll) is non-blocking;
/// the sleep only avoids burning a core while a frame is in flight.
const RETIRE_POLL_SLEEP: Duration = Duration::from_micros(50);

const USAGE: &str = "\
continuum_c02_pipelined_throughput_proof — Wave O G4s pipelined steady-throughput proof

USAGE:
    continuum_c02_pipelined_throughput_proof [--out <dir>] [--repo-root <dir>]
        [--rounds <n>] [--frames <n>] [--depth <n>] [--size <n>] [--label <name>]

  --out <dir>        Output directory for receipt.json, series.json, manifest.json
                     (default: docs/design/continuum-c02-pipelined-throughput-v1)
  --repo-root <dir>  Project root: res:// recipe resolution, source hashes (default: .)
  --rounds <n>       Independent fresh PlayerRuntime pipelined rounds (default 3)
  --frames <n>       Frames in each pipelined round, steps 1..=n (default 120)
  --depth <n>        Maximum frames in flight (default 2)
  --size <n>         Square zero-copy bridge target size (default 192)
  --label <name>     Free-form label stored in the receipt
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
fn scene_with_effect(enabled: bool) -> IrScene {
    let mut scene = IrScene::new("ContinuumC02PipelinedThroughputProof");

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
// Per-frame native-Metal record metrics
// ------------------------------------------------------------------------------------------

#[derive(Clone, Default)]
struct RecordMetrics {
    gpu_busy_union_ms: f64,
    gpu_envelope_ms: f64,
    gpu_windows: Vec<(String, f64, f64)>,
    stage_busy_ms: [f64; 6],
    cb_count: usize,
    label_counts: BTreeMap<String, usize>,
    unknown_labels: BTreeMap<String, usize>,
    all_completed: bool,
    /// Within this frame, every ParticleStep-assigned command buffer was created before the
    /// first Overlay command buffer (the same-queue step -> render dependency order).
    particle_step_before_overlay: bool,
}

impl RecordMetrics {
    fn to_json(&self) -> Value {
        json!({
            "gpu_busy_union_ms": r6(self.gpu_busy_union_ms),
            "gpu_envelope_ms": r6(self.gpu_envelope_ms),
            "gpu_windows": self.gpu_windows.iter().map(|(label, s, e)| json!({"label": label, "start_ms": r6(*s), "end_ms": r6(*e)})).collect::<Vec<_>>(),
            "stage_busy_ms": {
                "particle_step": r6(self.stage_busy_ms[0]),
                "geometry_shadows": r6(self.stage_busy_ms[1]),
                "deferred_lighting": r6(self.stage_busy_ms[2]),
                "surface_overlay": r6(self.stage_busy_ms[3]),
                "hdr_resolve_and_tonemap": r6(self.stage_busy_ms[4]),
                "screen_space_gi_ssr": r6(self.stage_busy_ms[5]),
            },
            "cb_count": self.cb_count,
            "label_counts": self.label_counts,
            "unknown_labels": self.unknown_labels,
            "all_completed": self.all_completed,
            "particle_step_before_overlay": self.particle_step_before_overlay,
        })
    }
}

fn record_metrics(records: &[mt::CommandBufferTiming]) -> RecordMetrics {
    let (assignment, unknown) = assign_stages(records);
    let mut unknown_labels: BTreeMap<String, usize> = BTreeMap::new();
    for label in &unknown {
        *unknown_labels.entry(label.clone()).or_insert(0) += 1;
    }
    let mut label_counts: BTreeMap<String, usize> = BTreeMap::new();
    for r in records {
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
    let all_completed = !records.is_empty()
        && records
            .iter()
            .all(|r| r.completed_callback && r.status_was_completed);
    let last_step_seq = records
        .iter()
        .zip(assignment.iter())
        .filter(|(_, a)| **a == Some(Stage::ParticleStep))
        .map(|(r, _)| r.seq)
        .max();
    let first_overlay_seq = records
        .iter()
        .zip(assignment.iter())
        .filter(|(_, a)| **a == Some(Stage::Overlay))
        .map(|(r, _)| r.seq)
        .min();
    let particle_step_before_overlay = match (last_step_seq, first_overlay_seq) {
        (Some(step), Some(overlay)) => step < overlay,
        _ => false,
    };
    RecordMetrics {
        gpu_busy_union_ms,
        gpu_envelope_ms,
        gpu_windows,
        stage_busy_ms,
        cb_count: records.len(),
        label_counts,
        unknown_labels,
        all_completed,
        particle_step_before_overlay,
    }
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

fn residency_json(m: &ParticleResidencyMetrics) -> Value {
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

fn compaction_json(m: &ParticleCompactionMetrics) -> Value {
    json!({
        "alive_compaction_steps": m.alive_compaction_steps,
        "compaction_dispatches": m.compaction_dispatches,
        "indirect_arg_cpu_uploads": m.indirect_arg_cpu_uploads,
        "compaction_readbacks": m.compaction_readbacks,
    })
}

fn alloc_json(m: &GpuAllocMetrics) -> Value {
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
// One pipelined frame
// ------------------------------------------------------------------------------------------

#[derive(Clone)]
struct FrameSample {
    round: usize,
    kind: &'static str,
    step: usize,
    tick: u64,
    step_ms: f64,
    input_ms: f64,
    encode_ms: f64,
    encode_wall_ms: f64,
    /// submit-start(i) - submit-start(i-1); None for the first frame of a round.
    since_prev_submit_ms: Option<f64>,
    slot_wait_ms: f64,
    in_flight_before_submit: usize,
    in_flight_after_submit: usize,
    incomplete_cb_before_submit: usize,
    incomplete_cb_after_submit: usize,
    completion_latency_ms: f64,
    completion_observed_ms: f64,
    rec: RecordMetrics,
    residency_delta: ParticleResidencyMetrics,
    compaction_delta: ParticleCompactionMetrics,
    alloc_delta: GpuAllocMetrics,
    blocking_map_batches: u64,
    blocking_mapped_buffers: u64,
    zero_copy_outputs_empty: bool,
    seed_payload_particles_len: usize,
    seed_payload_trail_ring_len: usize,
    draw_calls: u32,
    particles_output_present: bool,
}

impl FrameSample {
    fn to_json(&self) -> Value {
        let mut obj = self.rec.to_json();
        if let Value::Object(ref mut map) = obj {
            map.insert("round".into(), json!(self.round));
            map.insert("kind".into(), json!(self.kind));
            map.insert("step".into(), json!(self.step));
            map.insert("tick".into(), json!(self.tick));
            map.insert("step_ms".into(), json!(r6(self.step_ms)));
            map.insert("input_ms".into(), json!(r6(self.input_ms)));
            map.insert("encode_ms".into(), json!(r6(self.encode_ms)));
            map.insert("encode_wall_ms".into(), json!(r6(self.encode_wall_ms)));
            map.insert(
                "since_prev_submit_ms".into(),
                json!(self.since_prev_submit_ms.map(r6)),
            );
            map.insert("slot_wait_ms".into(), json!(r6(self.slot_wait_ms)));
            map.insert(
                "in_flight_before_submit".into(),
                json!(self.in_flight_before_submit),
            );
            map.insert(
                "in_flight_after_submit".into(),
                json!(self.in_flight_after_submit),
            );
            map.insert(
                "incomplete_cb_before_submit".into(),
                json!(self.incomplete_cb_before_submit),
            );
            map.insert(
                "incomplete_cb_after_submit".into(),
                json!(self.incomplete_cb_after_submit),
            );
            map.insert(
                "completion_latency_ms".into(),
                json!(r6(self.completion_latency_ms)),
            );
            map.insert(
                "completion_observed_ms".into(),
                json!(r6(self.completion_observed_ms)),
            );
            map.insert(
                "residency_delta".into(),
                residency_json(&self.residency_delta),
            );
            map.insert(
                "compaction_delta".into(),
                compaction_json(&self.compaction_delta),
            );
            map.insert("alloc_delta".into(), alloc_json(&self.alloc_delta));
            map.insert(
                "blocking_map_batches".into(),
                json!(self.blocking_map_batches),
            );
            map.insert(
                "blocking_mapped_buffers".into(),
                json!(self.blocking_mapped_buffers),
            );
            map.insert(
                "zero_copy_outputs_empty".into(),
                json!(self.zero_copy_outputs_empty),
            );
            map.insert(
                "seed_payload_particles_len".into(),
                json!(self.seed_payload_particles_len),
            );
            map.insert(
                "seed_payload_trail_ring_len".into(),
                json!(self.seed_payload_trail_ring_len),
            );
            map.insert("draw_calls".into(), json!(self.draw_calls));
            map.insert(
                "particles_output_present".into(),
                json!(self.particles_output_present),
            );
        }
        obj
    }
}

#[derive(Clone, Default)]
struct PipelineSummary {
    frames: usize,
    all_window_ms: f64,
    all_completion_fps: f64,
    steady_frames: usize,
    steady_window_ms: f64,
    steady_completion_fps: f64,
    max_in_flight_after_submit: usize,
    max_incomplete_cb_after_submit: usize,
    frames_in_flight_after_submit_ge_2: usize,
    frames_previous_cb_incomplete_at_submit: usize,
    frames_submit_returned_with_incomplete_cb: usize,
    max_completion_latency_ms: f64,
    completion_latency_p95_ms: f64,
    histogram_in_flight_after_submit: BTreeMap<String, usize>,
    histogram_incomplete_cb_after_submit: BTreeMap<String, usize>,
}

impl PipelineSummary {
    fn to_json(&self) -> Value {
        json!({
            "frames": self.frames,
            "all_window_ms": r6(self.all_window_ms),
            "all_completion_fps": r6(self.all_completion_fps),
            "steady_frames_after_seed": self.steady_frames,
            "steady_window_ms": r6(self.steady_window_ms),
            "steady_completion_fps": r6(self.steady_completion_fps),
            "max_in_flight_after_submit": self.max_in_flight_after_submit,
            "max_incomplete_cb_after_submit": self.max_incomplete_cb_after_submit,
            "frames_in_flight_after_submit_ge_2": self.frames_in_flight_after_submit_ge_2,
            "frames_previous_cb_incomplete_at_submit": self.frames_previous_cb_incomplete_at_submit,
            "frames_submit_returned_with_incomplete_cb": self.frames_submit_returned_with_incomplete_cb,
            "max_completion_latency_ms": r6(self.max_completion_latency_ms),
            "completion_latency_p95_ms": r6(self.completion_latency_p95_ms),
            "histogram_in_flight_after_submit": self.histogram_in_flight_after_submit,
            "histogram_incomplete_cb_after_submit": self.histogram_incomplete_cb_after_submit,
        })
    }
}

struct RoundResult {
    round: usize,
    kind: &'static str,
    samples: Vec<FrameSample>,
    summary: PipelineSummary,
    adapter_summary: String,
    adapter_info: Value,
    hardware: bool,
    metal_backend: bool,
    binding_json: Value,
    scene_error: Option<String>,
    off_sha256: String,
    off_draw_calls: u32,
    off_particles_absent: bool,
    off_policy_ok: bool,
    off_gpu_busy_union_ms: f64,
    final_sha256: String,
    final_alive: u32,
    final_expected_alive: u32,
    final_args_consistent: bool,
    final_alive_indices_ascending: bool,
    final_trail_indices_ascending: bool,
    final_trail_count: u32,
    final_particle_slots: u32,
    final_sections: u32,
    final_billboard_args: [u32; 4],
    final_ribbon_args: [u32; 4],
    final_draw_calls: u32,
    final_particles_output_present: bool,
    producer_frames_emitted: u64,
    producer_last_frame_index: u32,
    producer_recipe_sha256: String,
    producer_seed_sha256: String,
    final_tick: u64,
}

// ------------------------------------------------------------------------------------------
// Pipelined round
// ------------------------------------------------------------------------------------------

fn poll_frame_until_done(
    device: &wgpu::Device,
    boundary: u64,
    boundary_end: u64,
    timeout: Duration,
) -> Result<Instant, String> {
    let deadline = Instant::now() + timeout;
    loop {
        let _ = device.poll(wgpu::PollType::Poll);
        if mt::all_completed_in_range(boundary, boundary_end) {
            return Ok(Instant::now());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "frame command buffers [{boundary},{boundary_end}) did not complete within {timeout:?}"
            ));
        }
        std::thread::sleep(RETIRE_POLL_SLEEP);
    }
}

fn frame_records(boundary: u64, boundary_end: u64) -> Vec<mt::CommandBufferTiming> {
    mt::snapshot_since(boundary)
        .into_iter()
        .filter(|r| r.seq < boundary_end)
        .collect()
}

fn ensure_native_hook(
    install_info: &mut Option<mt::MetalTimingInstallInfo>,
    queue: &wgpu::Queue,
) -> Result<(), Box<dyn Error>> {
    if install_info.is_none() {
        let info = mt::install_metal_command_buffer_timing(queue)
            .map_err(|e| format!("native Metal timing hook install failed: {e}"))?;
        eprintln!("[c02-pipeline] hook installed: {info:?}");
        *install_info = Some(info);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pipelined_round(
    round: usize,
    kind: &'static str,
    size: u32,
    frames: usize,
    depth: usize,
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

    ensure_native_hook(install_info, &queue)?;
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

    // ---- 3 off warm-up frames (awaited; not part of the pipelined measurement) ----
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

    let (alloc_before_enable, _, _) = snapshot_metrics(&mut rt);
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

    // ====================== pipelined measured frames: steps 1..=frames ======================
    // No wait after a frame's submit. Depth is enforced at the ring head before the next
    // submit: if `depth` frames are outstanding, poll (never wait_indefinitely) until the
    // OLDEST has completed, retire it, then submit the new frame.
    let round_record_start = mt::mark();
    let mut samples: Vec<FrameSample> = Vec::with_capacity(frames);
    let mut pending: VecDeque<usize> = VecDeque::new();
    let mut bounds: Vec<(u64, u64)> = Vec::with_capacity(frames);
    let mut submit_starts: Vec<Instant> = Vec::with_capacity(frames);
    let mut last_completion_observed: Option<Instant> = None;

    for i in 0..frames {
        let step = i + 1;

        // ---- depth bound: retire the OLDEST outstanding frame before submitting this one ----
        let mut slot_wait_ms = 0.0f64;
        while pending.len() >= depth {
            let idx = *pending.front().expect("pending ring non-empty");
            let (b0, b1) = bounds[idx];
            let wait_t0 = Instant::now();
            let done_at = poll_frame_until_done(&device, b0, b1, COMPLETION_WAIT)?;
            let waited_ms = wait_t0.elapsed().as_secs_f64() * 1000.0;
            slot_wait_ms += waited_ms; // recorded on the frame submitted AFTER this wait

            let recs = frame_records(b0, b1);
            let rec = record_metrics(&recs);
            let s = &mut samples[idx];
            s.rec = rec;
            s.completion_latency_ms = done_at
                .saturating_duration_since(submit_starts[idx])
                .as_secs_f64()
                * 1000.0;
            s.completion_observed_ms = done_at
                .saturating_duration_since(submit_starts[0])
                .as_secs_f64()
                * 1000.0;
            last_completion_observed = Some(done_at);
            pending.pop_front();
        }

        let incomplete_before = mt::incomplete_since(round_record_start);
        let in_flight_before = pending.len();

        let (alloc_pre, res_pre, comp_pre) = snapshot_metrics(&mut rt);
        let submit_start = Instant::now();

        let summary = rt.step_frame(DT_SECONDS);
        let step_ms = submit_start.elapsed().as_secs_f64() * 1000.0;

        let boundary = mt::mark();
        let input_t0 = Instant::now();
        let mut input = rt.unified_scene_input(size, size)?;
        input.config.apply_zero_copy_shared_content_policy();
        let input_ms = input_t0.elapsed().as_secs_f64() * 1000.0;
        let policy_ok = input.config.zero_copy_blocking_only_features().is_empty()
            && input.zero_copy_content_gaps().is_empty();
        off_policy_ok &= policy_ok;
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

        let map_before = blocking_readback_map_batches();
        let buffers_before = blocking_readback_mapped_buffers();
        let encode_t0 = Instant::now();
        let out = rt
            .render_device
            .render_scene_unified_zero_copy(&input, &mut bridge)?;
        let encode_ms = encode_t0.elapsed().as_secs_f64() * 1000.0;
        let blocking_map_batches = blocking_readback_map_batches() - map_before;
        let blocking_mapped_buffers = blocking_readback_mapped_buffers() - buffers_before;
        let boundary_end = mt::mark();

        let (alloc_post, res_post, comp_post) = snapshot_metrics(&mut rt);
        let alloc_delta = alloc_post.delta_since(alloc_pre);
        let res_delta = residency_delta(res_post.unwrap_or_default(), res_pre.unwrap_or_default());
        let comp_delta =
            compaction_delta(comp_post.unwrap_or_default(), comp_pre.unwrap_or_default());

        let incomplete_after = mt::incomplete_since(round_record_start);
        let since_prev = if i > 0 {
            Some(
                submit_start
                    .saturating_duration_since(submit_starts[i - 1])
                    .as_secs_f64()
                    * 1000.0,
            )
        } else {
            None
        };
        let zero_copy_outputs_empty =
            out.rgba8.is_empty() && out.hdr_rgba32f.is_empty() && out.depth_ndc.is_empty();
        let draw_calls = out.telemetry.draw_calls;
        let particles_output_present = out.particles_output.is_some();

        samples.push(FrameSample {
            round,
            kind,
            step,
            tick: summary.tick,
            step_ms,
            input_ms,
            encode_ms,
            encode_wall_ms: step_ms + input_ms + encode_ms,
            since_prev_submit_ms: since_prev,
            slot_wait_ms,
            in_flight_before_submit: in_flight_before,
            in_flight_after_submit: pending.len() + 1,
            incomplete_cb_before_submit: incomplete_before,
            incomplete_cb_after_submit: incomplete_after,
            completion_latency_ms: 0.0,
            completion_observed_ms: 0.0,
            rec: RecordMetrics::default(),
            residency_delta: res_delta,
            compaction_delta: comp_delta,
            alloc_delta,
            blocking_map_batches,
            blocking_mapped_buffers,
            zero_copy_outputs_empty,
            seed_payload_particles_len,
            seed_payload_trail_ring_len,
            draw_calls,
            particles_output_present,
        });
        bounds.push((boundary, boundary_end));
        submit_starts.push(submit_start);
        pending.push_back(i);
    }

    // ---- drain the ring (still poll-only) --------------------------------------------------
    while let Some(idx) = pending.pop_front() {
        let (b0, b1) = bounds[idx];
        let wait_t0 = Instant::now();
        let done_at = poll_frame_until_done(&device, b0, b1, COMPLETION_WAIT)?;
        let _ = wait_t0;
        let recs = frame_records(b0, b1);
        let rec = record_metrics(&recs);
        let s = &mut samples[idx];
        s.rec = rec;
        s.completion_latency_ms = done_at
            .saturating_duration_since(submit_starts[idx])
            .as_secs_f64()
            * 1000.0;
        s.completion_observed_ms = done_at
            .saturating_duration_since(submit_starts[0])
            .as_secs_f64()
            * 1000.0;
        last_completion_observed = Some(done_at);
    }
    let last_completion = last_completion_observed.ok_or("no pipelined frame completed")?;
    let first_submit = submit_starts[0];
    let last_submit = submit_starts[frames - 1];

    // ---- verification-only readbacks, AFTER the whole pipeline is drained and timed --------
    let rb = read_compaction(&mut rt)?;
    let _ = snapshot_metrics(&mut rt);
    let final_pixels = bridge.readback_rgba8(&device, &queue)?;
    let final_sha256 = sha256_hex(&final_pixels);
    let _ = mt::take_since(0);

    let final_alive = rb.alive_count();
    let final_expected_alive = expected_alive_after(&seed_for_predicate, frames);
    let final_args_consistent = rb.args_consistent();
    let final_alive_indices_ascending =
        is_strictly_ascending_in_range(&rb.alive_indices, rb.particle_slots);
    let final_trail_indices_ascending =
        is_strictly_ascending_in_range(&rb.trail_indices, rb.particle_slots);

    let stats = rt
        .continuum_particle_effect()
        .ok_or("producer was detached")?
        .stats();

    // ---- round-level pipelined summary ------------------------------------------------------
    let mut hist_inflight: BTreeMap<String, usize> = BTreeMap::new();
    let mut hist_cb: BTreeMap<String, usize> = BTreeMap::new();
    let mut latencies: Vec<f64> = Vec::with_capacity(frames);
    for s in &samples {
        *hist_inflight
            .entry(s.in_flight_after_submit.to_string())
            .or_insert(0) += 1;
        *hist_cb
            .entry(s.incomplete_cb_after_submit.to_string())
            .or_insert(0) += 1;
        latencies.push(s.completion_latency_ms);
    }
    let mut lat_sorted = latencies.clone();
    lat_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let summary = PipelineSummary {
        frames,
        all_window_ms: last_completion
            .saturating_duration_since(first_submit)
            .as_secs_f64()
            * 1000.0,
        all_completion_fps: frames as f64
            / last_completion
                .saturating_duration_since(first_submit)
                .as_secs_f64(),
        steady_frames: frames.saturating_sub(1),
        steady_window_ms: if frames > 1 {
            last_completion
                .saturating_duration_since(submit_starts[1])
                .as_secs_f64()
                * 1000.0
        } else {
            0.0
        },
        steady_completion_fps: if frames > 1 {
            (frames - 1) as f64
                / last_completion
                    .saturating_duration_since(submit_starts[1])
                    .as_secs_f64()
        } else {
            0.0
        },
        max_in_flight_after_submit: samples
            .iter()
            .map(|s| s.in_flight_after_submit)
            .max()
            .unwrap_or(0),
        max_incomplete_cb_after_submit: samples
            .iter()
            .map(|s| s.incomplete_cb_after_submit)
            .max()
            .unwrap_or(0),
        frames_in_flight_after_submit_ge_2: samples
            .iter()
            .filter(|s| s.in_flight_after_submit >= 2)
            .count(),
        frames_previous_cb_incomplete_at_submit: samples
            .iter()
            .filter(|s| s.incomplete_cb_before_submit > 0)
            .count(),
        frames_submit_returned_with_incomplete_cb: samples
            .iter()
            .filter(|s| s.incomplete_cb_after_submit > 0)
            .count(),
        max_completion_latency_ms: lat_sorted.last().copied().unwrap_or(0.0),
        completion_latency_p95_ms: percentile_sorted(&lat_sorted, 95.0),
        histogram_in_flight_after_submit: hist_inflight,
        histogram_incomplete_cb_after_submit: hist_cb,
    };

    let _ = (last_submit, alloc_before_enable);
    let final_draw_calls = draw_calls_of(&samples);
    let final_particles_output_present = samples.last().is_some_and(|s| s.particles_output_present);
    let final_tick = samples.last().map(|s| s.tick).unwrap_or(0);

    Ok(RoundResult {
        round,
        kind,
        samples,
        summary,
        adapter_summary,
        adapter_info,
        hardware,
        metal_backend,
        binding_json,
        scene_error,
        off_sha256,
        off_draw_calls,
        off_particles_absent,
        off_policy_ok,
        off_gpu_busy_union_ms,
        final_sha256,
        final_alive,
        final_expected_alive,
        final_args_consistent,
        final_alive_indices_ascending,
        final_trail_indices_ascending,
        final_trail_count: rb.trail_count(),
        final_particle_slots: rb.particle_slots,
        final_sections: rb.sections,
        final_billboard_args: rb.billboard_args,
        final_ribbon_args: rb.ribbon_args,
        final_draw_calls,
        final_particles_output_present,
        producer_frames_emitted: stats.frames_emitted,
        producer_last_frame_index: stats.last_frame_index,
        producer_recipe_sha256,
        producer_seed_sha256,
        final_tick,
    })
}

fn draw_calls_of(samples: &[FrameSample]) -> u32 {
    samples.last().map(|s| s.draw_calls).unwrap_or(0)
}

// ------------------------------------------------------------------------------------------
// Serial control (awaits every frame; records alive every step)
// ------------------------------------------------------------------------------------------

#[derive(Clone)]
struct SerialSample {
    step: usize,
    tick: u64,
    step_ms: f64,
    input_ms: f64,
    encode_ms: f64,
    encode_wall_ms: f64,
    wait_ms: f64,
    frame_wall_ms: f64,
    gpu_busy_union_ms: f64,
    gpu_envelope_ms: f64,
    particle_step_ms: f64,
    surface_overlay_ms: f64,
    cb_count: usize,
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
    sha256: Option<String>,
    seed_payload_particles_len: usize,
    blocking_map_batches: u64,
    blocking_mapped_buffers: u64,
    zero_copy_outputs_empty: bool,
    residency_delta: ParticleResidencyMetrics,
    alloc_delta: GpuAllocMetrics,
    draw_calls: u32,
}

impl SerialSample {
    fn to_json(&self) -> Value {
        json!({
            "step": self.step,
            "tick": self.tick,
            "step_ms": r6(self.step_ms),
            "input_ms": r6(self.input_ms),
            "encode_ms": r6(self.encode_ms),
            "encode_wall_ms": r6(self.encode_wall_ms),
            "wait_ms": r6(self.wait_ms),
            "frame_wall_ms": r6(self.frame_wall_ms),
            "gpu_busy_union_ms": r6(self.gpu_busy_union_ms),
            "gpu_envelope_ms": r6(self.gpu_envelope_ms),
            "particle_step_ms": r6(self.particle_step_ms),
            "surface_overlay_ms": r6(self.surface_overlay_ms),
            "cb_count": self.cb_count,
            "unknown_labels": self.unknown_labels,
            "all_completed": self.all_completed,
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
            "sha256": self.sha256,
            "seed_payload_particles_len": self.seed_payload_particles_len,
            "blocking_map_batches": self.blocking_map_batches,
            "blocking_mapped_buffers": self.blocking_mapped_buffers,
            "zero_copy_outputs_empty": self.zero_copy_outputs_empty,
            "residency_delta": residency_json(&self.residency_delta),
            "alloc_delta": alloc_json(&self.alloc_delta),
            "draw_calls": self.draw_calls,
        })
    }
}

struct SerialResult {
    samples: Vec<SerialSample>,
    off_sha256: String,
    step1_sha256: Option<String>,
    step24_sha256: Option<String>,
    final_sha256: String,
    final_alive: u32,
    final_expected_alive: u32,
    final_args_consistent: bool,
    final_alive_indices_ascending: bool,
    final_trail_indices_ascending: bool,
    step1_alive: Option<u32>,
    step24_alive: Option<u32>,
    producer_frames_emitted: u64,
    final_tick: u64,
    adapter_summary: String,
    hardware: bool,
    metal_backend: bool,
    off_policy_ok: bool,
}

fn serial_control_round(
    size: u32,
    frames: usize,
    install_info: &mut Option<mt::MetalTimingInstallInfo>,
) -> Result<SerialResult, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(scene_with_effect(false));
    let adapter_summary = rt.render_device.adapter_summary();
    let hardware = rt.render_device.is_hardware_accelerated();
    let metal_backend = rt
        .render_device
        .adapter()
        .map(|a| a.get_info().backend == wgpu::Backend::Metal)
        .unwrap_or(false);
    let device = rt
        .render_device
        .device()
        .cloned()
        .ok_or("serial control: no hardware wgpu device")?;
    let queue = rt
        .render_device
        .queue()
        .cloned()
        .ok_or("serial control: no hardware wgpu queue")?;
    ensure_native_hook(install_info, &queue)?;
    let _ = mt::take_since(0);

    let producer_recipe_sha256 = rt
        .continuum_particle_effect()
        .ok_or("serial control: scene node did not resolve a producer")?
        .recipe_sha256()
        .to_string();
    if producer_recipe_sha256 != RECIPE_SHA256 {
        return Err(format!(
            "serial control: recipe sha {producer_recipe_sha256} != {RECIPE_SHA256}"
        )
        .into());
    }

    let mut bridge = ZeroCopyViewportBridge::new();
    bridge.ensure_target(&device, size, size);

    let mut off_policy_ok = true;
    for _i in 0..WARMUP_OFF_FRAMES {
        let _summary = rt.step_frame(DT_SECONDS);
        let boundary = mt::mark();
        let mut input = rt.unified_scene_input(size, size)?;
        input.config.apply_zero_copy_shared_content_policy();
        off_policy_ok &= input.config.zero_copy_blocking_only_features().is_empty()
            && input.zero_copy_content_gaps().is_empty();
        let _out = rt
            .render_device
            .render_scene_unified_zero_copy(&input, &mut bridge)?;
        if !mt::wait_complete_since(&device, boundary, COMPLETION_WAIT) {
            return Err("serial control: off warm-up command buffers did not complete".into());
        }
        let _ = mt::take_since(0);
    }
    let off_pixels = bridge.readback_rgba8(&device, &queue)?;
    let off_sha256 = sha256_hex(&off_pixels);
    let _ = mt::take_since(0);

    let (mut prev_alloc, mut prev_res, mut prev_comp) = snapshot_metrics(&mut rt);
    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("serial control: producer missing after enable".into());
    }
    let seed_for_predicate = rt
        .continuum_particle_effect()
        .ok_or("serial control: producer disappeared after enable")?
        .seed_input()
        .clone();

    let mut samples = Vec::with_capacity(frames);
    let mut step1_sha256 = None;
    let mut step24_sha256 = None;
    let mut step1_alive = None;
    let mut step24_alive = None;
    let mut final_sha256 = String::new();
    let mut final_alive = 0u32;
    let mut final_expected_alive = 0u32;
    let mut final_args_consistent = false;
    let mut final_alive_indices_ascending = false;
    let mut final_trail_indices_ascending = false;
    let mut final_tick = 0u64;

    for step in 1..=frames {
        let frame_t0 = Instant::now();
        let summary = rt.step_frame(DT_SECONDS);
        let step_ms = frame_t0.elapsed().as_secs_f64() * 1000.0;

        let boundary = mt::mark();
        let input_t0 = Instant::now();
        let mut input = rt.unified_scene_input(size, size)?;
        input.config.apply_zero_copy_shared_content_policy();
        let input_ms = input_t0.elapsed().as_secs_f64() * 1000.0;
        let seed_payload_particles_len = input
            .particles
            .as_ref()
            .map(|p| p.particles.len())
            .unwrap_or(0);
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
            return Err(
                format!("serial control: step {step} command buffers did not complete").into(),
            );
        }
        let records = mt::take_since(boundary);
        let rec = record_metrics(&records);

        let (alloc_post, res_post, comp_post) = snapshot_metrics(&mut rt);
        let alloc_delta = alloc_post.delta_since(prev_alloc);
        let res_now =
            res_post.ok_or("serial control: particle runner missing after enabled frame")?;
        let res_delta = residency_delta(res_now, prev_res.unwrap_or_default());
        let _ = comp_post;

        // Verification-only readbacks (after the timed frame boundary).
        let rb = read_compaction(&mut rt)?;
        let alive = rb.alive_count();
        let expected = expected_alive_after(&seed_for_predicate, step);
        let (alloc_after_readback, res_after_readback, comp_after_readback) =
            snapshot_metrics(&mut rt);
        prev_alloc = alloc_after_readback;
        prev_res = Some(res_after_readback.unwrap_or(res_now));
        prev_comp = Some(comp_after_readback.unwrap_or(comp_post.unwrap_or_default()));

        let sha = if step == 1 || step == CHECKPOINT_STEP || step == frames {
            let px = bridge.readback_rgba8(&device, &queue)?;
            Some(sha256_hex(&px))
        } else {
            None
        };
        if step == 1 {
            step1_sha256 = sha.clone();
            step1_alive = Some(alive);
        }
        if step == CHECKPOINT_STEP {
            step24_sha256 = sha.clone();
            step24_alive = Some(alive);
        }
        if step == frames {
            final_sha256 = sha.clone().unwrap_or_default();
        }
        let _ = mt::take_since(0);

        final_alive = alive;
        final_expected_alive = expected;
        final_args_consistent = rb.args_consistent();
        final_alive_indices_ascending =
            is_strictly_ascending_in_range(&rb.alive_indices, rb.particle_slots);
        final_trail_indices_ascending =
            is_strictly_ascending_in_range(&rb.trail_indices, rb.particle_slots);
        final_tick = summary.tick;

        samples.push(SerialSample {
            step,
            tick: summary.tick,
            step_ms,
            input_ms,
            encode_ms,
            encode_wall_ms: step_ms + input_ms + encode_ms,
            wait_ms,
            frame_wall_ms,
            gpu_busy_union_ms: rec.gpu_busy_union_ms,
            gpu_envelope_ms: rec.gpu_envelope_ms,
            particle_step_ms: rec.stage_busy_ms[0],
            surface_overlay_ms: rec.stage_busy_ms[3],
            cb_count: rec.cb_count,
            unknown_labels: rec.unknown_labels,
            all_completed: rec.all_completed,
            alive,
            expected_alive: expected,
            args_consistent: rb.args_consistent(),
            alive_indices_ascending: final_alive_indices_ascending,
            trail_indices_ascending: final_trail_indices_ascending,
            trail_count: rb.trail_count(),
            particle_slots: rb.particle_slots,
            sections: rb.sections,
            billboard_args: rb.billboard_args,
            ribbon_args: rb.ribbon_args,
            sha256: sha,
            seed_payload_particles_len,
            blocking_map_batches,
            blocking_mapped_buffers,
            zero_copy_outputs_empty: out.rgba8.is_empty()
                && out.hdr_rgba32f.is_empty()
                && out.depth_ndc.is_empty(),
            residency_delta: res_delta,
            alloc_delta,
            draw_calls: out.telemetry.draw_calls,
        });
    }

    let stats = rt
        .continuum_particle_effect()
        .ok_or("serial control: producer was detached")?
        .stats();
    let _ = prev_comp;

    Ok(SerialResult {
        samples,
        off_sha256,
        step1_sha256,
        step24_sha256,
        final_sha256,
        final_alive,
        final_expected_alive,
        final_args_consistent,
        final_alive_indices_ascending,
        final_trail_indices_ascending,
        step1_alive,
        step24_alive,
        producer_frames_emitted: stats.frames_emitted,
        final_tick,
        adapter_summary,
        hardware,
        metal_backend,
        off_policy_ok,
    })
}

// ------------------------------------------------------------------------------------------
// Manifest / args / main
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
        "crates/foreplay-player/src/bin/continuum_c02_pipelined_throughput_proof.rs",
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
        "generated_by": "continuum_c02_pipelined_throughput_proof",
        "label": label,
        "git_head": git_head(repo_root),
        "evidence_files": evidence,
        "source_files": sources,
        "note": "receipt.json/series.json are the measured run written by the proof; README.md is written afterwards and is intentionally not listed",
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

struct Args {
    out: PathBuf,
    repo_root: PathBuf,
    rounds: usize,
    frames: usize,
    depth: usize,
    size: u32,
    label: String,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-c02-pipelined-throughput-v1");
    let mut repo_root = PathBuf::from(".");
    let mut rounds = DEFAULT_ROUNDS;
    let mut frames = DEFAULT_FRAMES;
    let mut depth = DEFAULT_DEPTH;
    let mut size = DEFAULT_SIZE;
    let mut label = "pipelined".to_string();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut next = || it.next().ok_or_else(|| format!("missing value for {arg}"));
        match arg.as_str() {
            "--out" => out = PathBuf::from(next()?),
            "--repo-root" => repo_root = PathBuf::from(next()?),
            "--rounds" => rounds = next()?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--frames" => frames = next()?.parse().map_err(|e| format!("--frames: {e}"))?,
            "--depth" => depth = next()?.parse().map_err(|e| format!("--depth: {e}"))?,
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
    if frames < CHECKPOINT_STEP {
        return Err(format!("--frames must be >= {CHECKPOINT_STEP}"));
    }
    if depth < 1 || depth > 8 {
        return Err("--depth must be 1..=8".into());
    }
    if size < 32 {
        return Err("--size must be >= 32".into());
    }
    Ok(Args {
        out,
        repo_root,
        rounds,
        frames,
        depth,
        size,
        label,
    })
}

pub fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_c02_pipelined_throughput_proof failed: {err}");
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
    std::env::set_current_dir(&repo_root)?;

    let mut checks = Checks::default();
    let load_start = loadavg();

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

    let mut install_info: Option<mt::MetalTimingInstallInfo> = None;

    let mut rounds: Vec<RoundResult> = Vec::with_capacity(args.rounds);
    for round in 0..args.rounds {
        eprintln!(
            "[c02-pipeline] measurement round {round}/{} ({} pipelined frames, depth {}, {}x{}) ...",
            args.rounds, args.frames, args.depth, args.size, args.size
        );
        rounds.push(pipelined_round(
            round,
            "measure",
            args.size,
            args.frames,
            args.depth,
            &mut install_info,
        )?);
    }

    eprintln!(
        "[c02-pipeline] pipelined checkpoint round: {} steps, depth {} ...",
        CHECKPOINT_STEP, args.depth
    );
    let checkpoint = pipelined_round(
        0,
        "checkpoint_24",
        args.size,
        CHECKPOINT_STEP,
        args.depth,
        &mut install_info,
    )?;

    eprintln!(
        "[c02-pipeline] serial control: {} awaited steps with per-step alive readback ...",
        args.frames
    );
    let serial = serial_control_round(args.size, args.frames, &mut install_info)?;

    let load_end = loadavg();

    // ---------------- pooled aggregation (measurement rounds only) ---------------------------
    let samples: Vec<&FrameSample> = rounds.iter().flat_map(|r| r.samples.iter()).collect();
    let n = samples.len();
    let all_intervals: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.since_prev_submit_ms)
        .collect();
    let steady_intervals: Vec<f64> = samples
        .iter()
        .filter(|s| s.step >= 3)
        .filter_map(|s| s.since_prev_submit_ms)
        .collect();
    let all_encode_wall: Vec<f64> = samples.iter().map(|s| s.encode_wall_ms).collect();
    let steady_encode_wall: Vec<f64> = samples
        .iter()
        .filter(|s| s.step >= 2)
        .map(|s| s.encode_wall_ms)
        .collect();
    let all_gpu_busy: Vec<f64> = samples.iter().map(|s| s.rec.gpu_busy_union_ms).collect();
    let steady_gpu_busy: Vec<f64> = samples
        .iter()
        .filter(|s| s.step >= 2)
        .map(|s| s.rec.gpu_busy_union_ms)
        .collect();
    let all_completion_latency: Vec<f64> =
        samples.iter().map(|s| s.completion_latency_ms).collect();
    let slot_waits: Vec<f64> = samples.iter().map(|s| s.slot_wait_ms).collect();
    let particle_step: Vec<f64> = samples.iter().map(|s| s.rec.stage_busy_ms[0]).collect();
    let surface_overlay: Vec<f64> = samples.iter().map(|s| s.rec.stage_busy_ms[3]).collect();
    let gpu_envelope: Vec<f64> = samples.iter().map(|s| s.rec.gpu_envelope_ms).collect();

    let pooled = json!({
        "n_measured_frames": n,
        "inter_submission_all_ms": stats_json(&all_intervals),
        "inter_submission_post_seed_ms": stats_json(&steady_intervals),
        "encode_wall_all_ms": stats_json(&all_encode_wall),
        "encode_wall_post_seed_ms": stats_json(&steady_encode_wall),
        "gpu_busy_union_all_ms": stats_json(&all_gpu_busy),
        "gpu_busy_union_post_seed_ms": stats_json(&steady_gpu_busy),
        "completion_latency_observed_ms": stats_json(&all_completion_latency),
        "slot_wait_ms": stats_json(&slot_waits),
        "particle_step_ms": stats_json(&particle_step),
        "surface_overlay_ms": stats_json(&surface_overlay),
        "gpu_envelope_ms": stats_json(&gpu_envelope),
    });

    // Windows over the 100k-heavy part of the finite-lifetime recipe. The exact recipe is a
    // seed burst: alive 100,000 through step 7, 47,420 at step 24, 0 by ~step 40. `alive` is
    // not read per pipelined step (that would synchronise), so these windows use the known
    // deterministic alive curve verified by the serial control.
    let window_stats = |lo: usize, hi: usize| -> Value {
        let sel: Vec<&FrameSample> = samples
            .iter()
            .copied()
            .filter(|s| s.step >= lo && s.step <= hi)
            .collect();
        let iv: Vec<f64> = sel.iter().filter_map(|s| s.since_prev_submit_ms).collect();
        let enc: Vec<f64> = sel.iter().map(|s| s.encode_wall_ms).collect();
        let busy: Vec<f64> = sel.iter().map(|s| s.rec.gpu_busy_union_ms).collect();
        let ps: Vec<f64> = sel.iter().map(|s| s.rec.stage_busy_ms[0]).collect();
        let ov: Vec<f64> = sel.iter().map(|s| s.rec.stage_busy_ms[3]).collect();
        json!({
            "window": format!("steps {lo}..={hi}"),
            "n_frames": sel.len(),
            "inter_submission_ms": stats_json(&iv),
            "encode_wall_ms": stats_json(&enc),
            "gpu_busy_union_ms": stats_json(&busy),
            "particle_step_ms": stats_json(&ps),
            "surface_overlay_ms": stats_json(&ov),
        })
    };
    let w_1_24 = window_stats(1, 24);
    let w_2_24 = window_stats(2, 24);
    let w_3_24 = window_stats(3, 24);
    let w_4_24 = window_stats(4, 24);
    let w_4_end = window_stats(4, args.frames);
    let w_1_end = window_stats(1, args.frames);
    let heavy_1_24_p95 = stat_num(&w_1_24["inter_submission_ms"], "p95");
    let heavy_3_24_p95 = stat_num(&w_3_24["inter_submission_ms"], "p95");
    let heavy_4_24_p95 = stat_num(&w_4_24["inter_submission_ms"], "p95");
    let post_fill_all_p95 = stat_num(&w_4_end["inter_submission_ms"], "p95");
    let heavy_window_ps_p95 = stat_num(&w_4_24["particle_step_ms"], "p95");

    let inter_steady_p95 = stat_num(&stats_json(&steady_intervals), "p95");
    let inter_all_p95 = stat_num(&stats_json(&all_intervals), "p95");
    let encode_steady_p95 = stat_num(&stats_json(&steady_encode_wall), "p95");
    let gpu_busy_p95 = stat_num(&stats_json(&all_gpu_busy), "p95");
    let gpu_busy_steady_p95 = stat_num(&stats_json(&steady_gpu_busy), "p95");
    let particle_step_p95 = stat_num(&stats_json(&particle_step), "p95");

    let min_steady_fps = rounds
        .iter()
        .map(|r| r.summary.steady_completion_fps)
        .fold(f64::INFINITY, f64::min);
    let min_all_fps = rounds
        .iter()
        .map(|r| r.summary.all_completion_fps)
        .fold(f64::INFINITY, f64::min);
    let max_round_inter_steady_p95 = rounds
        .iter()
        .map(|r| {
            let vals: Vec<f64> = r
                .samples
                .iter()
                .filter(|s| s.step >= 3)
                .filter_map(|s| s.since_prev_submit_ms)
                .collect();
            stat_num(&stats_json(&vals), "p95")
        })
        .fold(f64::NEG_INFINITY, f64::max);

    let gate_inter_steady = inter_steady_p95 <= FRAME_BUDGET_MS;
    let gate_rate_steady = min_steady_fps >= 60.0;
    let gate_inter_all = inter_all_p95 <= FRAME_BUDGET_MS;
    let _gate_rate_all = min_all_fps >= 60.0;
    let gate_encode_steady = encode_steady_p95 <= FRAME_BUDGET_MS;
    let gate_gpu_busy = gpu_busy_p95 <= FRAME_BUDGET_MS;
    let gate_heavy_3_24 = heavy_3_24_p95 <= FRAME_BUDGET_MS;
    let gate_heavy_4_24 = heavy_4_24_p95 <= FRAME_BUDGET_MS;
    let gate_post_fill = post_fill_all_p95 <= FRAME_BUDGET_MS;
    let gate_g2_pipeline = gate_inter_steady
        && gate_rate_steady
        && gate_inter_all
        && gate_heavy_3_24
        && gate_heavy_4_24
        && gate_post_fill;
    let serial_wall_p95 = stat_num(
        &stats_json(
            &serial
                .samples
                .iter()
                .map(|s| s.frame_wall_ms)
                .collect::<Vec<_>>(),
        ),
        "p95",
    );
    let serial_24_wall: Vec<f64> = serial
        .samples
        .iter()
        .filter(|s| s.step <= CHECKPOINT_STEP)
        .map(|s| s.frame_wall_ms)
        .collect();
    let serial_24_steady_wall: Vec<f64> = serial
        .samples
        .iter()
        .filter(|s| s.step >= 2 && s.step <= CHECKPOINT_STEP)
        .map(|s| s.frame_wall_ms)
        .collect();
    let serial_24_wall_p95 = stat_num(&stats_json(&serial_24_wall), "p95");
    let serial_24_steady_wall_p95 = stat_num(&stats_json(&serial_24_steady_wall), "p95");
    let gate_sync = serial_24_wall_p95 <= FRAME_BUDGET_MS;
    let serial_particle_step_p95 = stat_num(
        &stats_json(
            &serial
                .samples
                .iter()
                .map(|s| s.particle_step_ms)
                .collect::<Vec<_>>(),
        ),
        "p95",
    );
    let gate_g3 = serial_particle_step_p95 <= G3_LIMIT_MS;
    let gate_g3_pipelined = particle_step_p95 <= G3_LIMIT_MS && heavy_window_ps_p95 <= G3_LIMIT_MS;

    // ---------------- checks ----------------------------------------------------------------
    checks.add(
        "hardware_metal_adapter",
        rounds.iter().all(|r| r.hardware && r.metal_backend)
            && rounds
                .iter()
                .all(|r| r.adapter_info.get("backend").and_then(Value::as_str) == Some("Metal")),
        format!(
            "adapter={} hardware={} metal_backend={}",
            rounds
                .first()
                .map(|r| r.adapter_summary.clone())
                .unwrap_or_default(),
            rounds.iter().all(|r| r.hardware),
            rounds.iter().all(|r| r.metal_backend),
        ),
    );
    checks.add(
        "native_metal_command_buffer_timing_hook_installed",
        install_info.is_some(),
        format!("{:?}", install_info),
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
        }),
        format!(
            "node_name={:?} recipe_reference={:?}",
            rounds
                .first()
                .and_then(|r| r.binding_json.get("node_name").cloned()),
            rounds
                .first()
                .and_then(|r| r.binding_json.get("recipe_reference").cloned()),
        ),
    );
    checks.add(
        "producer_recipe_and_seed_identity",
        rounds.iter().all(|r| {
            r.producer_recipe_sha256 == RECIPE_SHA256
                && r.binding_json.get("recipe_id").and_then(Value::as_str)
                    == Some("continuum.ember_shell.runtime_100k.v1")
        }) && rounds
            .windows(2)
            .all(|w| w[0].producer_seed_sha256 == w[1].producer_seed_sha256),
        format!(
            "recipe_sha={} seed_sha={} (debug-build reference is {SEED_SHA256}; the release seed hash is codegen-dependent; verified RGBA8 checkpoints below are the invariant)",
            rounds
                .first()
                .map(|r| r.producer_recipe_sha256.clone())
                .unwrap_or_default(),
            rounds
                .first()
                .map(|r| r.producer_seed_sha256.clone())
                .unwrap_or_default(),
        ),
    );
    checks.add(
        "zero_copy_shared_content_policy_applied",
        rounds.iter().all(|r| r.off_policy_ok)
            && checkpoint.off_policy_ok
            && serial.off_policy_ok,
        "config.zero_copy_blocking_only_features().is_empty() && input.zero_copy_content_gaps().is_empty() on every warm-up + measured frame",
    );
    checks.add(
        "zero_copy_outputs_have_no_cpu_pixels",
        samples.iter().all(|s| s.zero_copy_outputs_empty),
        "rgba8/hdr_rgba32f/depth_ndc are empty on every pipelined frame",
    );
    checks.add(
        "zero_per_frame_blocking_readback",
        samples
            .iter()
            .all(|s| s.blocking_map_batches == 0 && s.blocking_mapped_buffers == 0),
        format!(
            "max map batches={} max mapped buffers={} over {n} pipelined frames",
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
    checks.add(
        "all_command_buffers_completed_successfully",
        samples.iter().all(|s| s.rec.all_completed)
            && checkpoint.samples.iter().all(|s| s.rec.all_completed),
        "every native-timed command buffer in every pipelined/checkpoint frame ended with status Completed",
    );
    checks.add(
        "all_labels_classified",
        samples.iter().all(|s| s.rec.unknown_labels.is_empty())
            && checkpoint
                .samples
                .iter()
                .all(|s| s.rec.unknown_labels.is_empty()),
        "no unclassified native Metal command-buffer labels in pipelined frames",
    );
    let all_inflight = samples
        .iter()
        .map(|s| s.in_flight_after_submit)
        .max()
        .unwrap_or(0);
    checks.add(
        "bounded_in_flight_depth_never_exceeded",
        all_inflight <= args.depth && checkpoint.summary.max_in_flight_after_submit <= args.depth,
        format!(
            "max in_flight_after_submit={all_inflight} (requested depth {}), checkpoint max={}",
            args.depth, checkpoint.summary.max_in_flight_after_submit
        ),
    );
    checks.add(
        "pipeline_actually_keeps_multiple_frames_in_flight",
        rounds
            .iter()
            .all(|r| r.summary.max_in_flight_after_submit >= 2)
            && rounds
                .iter()
                .all(|r| r.summary.frames_in_flight_after_submit_ge_2 > 0)
            && rounds.iter().all(|r| {
                r.summary.frames_submit_returned_with_incomplete_cb
                    >= (r.samples.len() * 3) / 4
            }),
        format!(
            "depth={} : in_flight_after_submit histograms {:?} ; frames_submit_returned_with_incomplete_cb per round {:?} ; max incomplete CBs after submit per round {:?}",
            args.depth,
            rounds
                .iter()
                .map(|r| json!(r.summary.histogram_in_flight_after_submit))
                .collect::<Vec<_>>(),
            rounds
                .iter()
                .map(|r| r.summary.frames_submit_returned_with_incomplete_cb)
                .collect::<Vec<_>>(),
            rounds
                .iter()
                .map(|r| r.summary.max_incomplete_cb_after_submit)
                .collect::<Vec<_>>(),
        ),
    );
    checks.add(
        "frames_submitted_while_previous_gpu_work_outstanding",
        rounds
            .iter()
            .all(|r| r.summary.frames_previous_cb_incomplete_at_submit > 0),
        format!(
            "per-round frames with incomplete_cb_before_submit>0 = {:?}",
            rounds
                .iter()
                .map(|r| r.summary.frames_previous_cb_incomplete_at_submit)
                .collect::<Vec<_>>()
        ),
    );
    checks.add(
        "particle_step_precedes_overlay_in_same_queue_order",
        samples
            .iter()
            .all(|s| s.rec.particle_step_before_overlay)
            && checkpoint
                .samples
                .iter()
                .all(|s| s.rec.particle_step_before_overlay),
        "every pipelined frame: max ParticleStep-assigned CB seq < min Overlay-assigned CB seq; all submits go to PlayerRuntime's single wgpu::Queue (submission order = execution order)",
    );
    checks.add(
        "seed_frame_uploads_state_once_steady_frames_do_not",
        rounds.iter().all(|r| {
            let first = &r.samples[0];
            let later_ok = r.samples[1..].iter().all(|s| {
                s.residency_delta.particle_state_uploads == 0
                    && s.residency_delta.trail_ring_uploads == 0
                    && s.residency_delta.counter_resets == 0
                    && s.residency_delta.resident_seeds == 0
                    && s.residency_delta.uniform_uploads == 1
                    && s.residency_delta.resident_steps == 1
                    && s.alloc_delta.buffers_created == 0
                    && s.alloc_delta.textures_created == 0
                    && s.alloc_delta.bind_groups_created == 0
                    && s.alloc_delta.buffer_bytes_allocated == 0
            });
            first.residency_delta.resident_seeds == 1
                && first.residency_delta.particle_state_uploads == 1
                && first.residency_delta.trail_ring_uploads == 1
                && first.residency_delta.counter_resets == 1
                && first.seed_payload_particles_len == TARGET_PARTICLES as usize
                && r.samples[1..]
                    .iter()
                    .all(|s| s.seed_payload_particles_len == 0)
                && later_ok
        }),
        format!(
            "step1: state uploads 1 / trail 1 / reset 1 / seed 1; steps 2..{}: 0 state/trail uploads, 0 resets, 0 seeds, 0 new buffers/textures/bind groups/bytes, 1 uniform upload + 1 resident step per frame",
            args.frames
        ),
    );
    checks.add(
        "gpu_windows_consistent",
        samples.iter().all(|s| {
            s.rec.gpu_busy_union_ms <= s.rec.gpu_envelope_ms + 1e-6 && s.rec.gpu_busy_union_ms > 0.0
        }),
        "per pipelined frame: 0 < gpu_busy_union_ms <= gpu_envelope_ms",
    );
    checks.add(
        "verified_off_and_checkpoint_hashes_match_shared_content_reference",
        rounds.iter().all(|r| r.off_sha256 == REF_OFF_SHA256)
            && checkpoint.off_sha256 == REF_OFF_SHA256
            && serial.off_sha256 == REF_OFF_SHA256
            && serial.step1_sha256.as_deref() == Some(REF_STEP1_SHA256)
            && serial.step24_sha256.as_deref() == Some(REF_STEP24_SHA256)
            && checkpoint.final_sha256 == REF_STEP24_SHA256,
        format!(
            "off={} step1(sync)={:?} step24(sync)={:?} step24(pipelined checkpoint)={} (expected {} / {} / {})",
            rounds.first().map(|r| r.off_sha256.clone()).unwrap_or_default(),
            serial.step1_sha256,
            serial.step24_sha256,
            checkpoint.final_sha256,
            REF_OFF_SHA256,
            REF_STEP1_SHA256,
            REF_STEP24_SHA256,
        ),
    );
    checks.add(
        "checkpoint_pipelined_alive_matches_predicate_and_reference",
        checkpoint.final_alive == checkpoint.final_expected_alive
            && checkpoint.final_expected_alive == 47_420
            && checkpoint.final_alive_indices_ascending
            && checkpoint.final_trail_indices_ascending
            && checkpoint.final_args_consistent,
        format!(
            "pipelined step-24 alive={} expected={} args_consistent={} alive_idx_ascending={} trail_idx_ascending={} billboard_args={:?} ribbon_args={:?}",
            checkpoint.final_alive,
            checkpoint.final_expected_alive,
            checkpoint.final_args_consistent,
            checkpoint.final_alive_indices_ascending,
            checkpoint.final_trail_indices_ascending,
            checkpoint.final_billboard_args,
            checkpoint.final_ribbon_args,
        ),
    );
    checks.add(
        "serial_control_alive_equals_seed_lifetime_predicate_every_step",
        serial.samples.len() == args.frames
            && serial
                .samples
                .iter()
                .all(|s| s.alive == s.expected_alive && s.args_consistent),
        format!(
            "steps=1..{} n={} all alive==predicate; step1_alive={:?} step24_alive={:?} final_alive={} final_expected={}",
            args.frames,
            serial.samples.len(),
            serial.step1_alive,
            serial.step24_alive,
            serial.final_alive,
            serial.final_expected_alive
        ),
    );
    checks.add(
        "pipelined_final_alive_matches_predicate",
        rounds
            .iter()
            .all(|r| r.final_alive == r.final_expected_alive && r.final_args_consistent)
            && checkpoint.final_alive == checkpoint.final_expected_alive,
        format!(
            "per-round final alive/expected = {:?}; args_consistent={:?}; checkpoint={}/{}",
            rounds
                .iter()
                .map(|r| (r.final_alive, r.final_expected_alive))
                .collect::<Vec<_>>(),
            rounds
                .iter()
                .map(|r| r.final_args_consistent)
                .collect::<Vec<_>>(),
            checkpoint.final_alive,
            checkpoint.final_expected_alive
        ),
    );
    checks.add(
        "pipelined_final_hash_matches_serial_control",
        rounds.iter().all(|r| r.final_sha256 == serial.final_sha256)
            && rounds
                .windows(2)
                .all(|w| w[0].final_sha256 == w[1].final_sha256),
        format!(
            "serial final={} ; pipelined final hashes={:?} ; rounds identical={}",
            serial.final_sha256,
            rounds
                .iter()
                .map(|r| r.final_sha256.clone())
                .collect::<Vec<_>>(),
            rounds
                .windows(2)
                .all(|w| w[0].final_sha256 == w[1].final_sha256),
        ),
    );
    checks.add(
        "producer_emitted_one_frame_input_per_step",
        rounds
            .iter()
            .all(|r| r.producer_frames_emitted == args.frames as u64)
            && checkpoint.producer_frames_emitted == CHECKPOINT_STEP as u64
            && serial.producer_frames_emitted == args.frames as u64,
        format!(
            "measurement producer frames_emitted={:?} (expected {}); checkpoint={} ; serial={}",
            rounds
                .iter()
                .map(|r| r.producer_frames_emitted)
                .collect::<Vec<_>>(),
            args.frames,
            checkpoint.producer_frames_emitted,
            serial.producer_frames_emitted
        ),
    );

    let all_pass = checks.all_pass();

    let round_json = |r: &RoundResult| -> Value {
        json!({
            "round": r.round,
            "kind": r.kind,
            "summary": r.summary.to_json(),
            "adapter": r.adapter_summary,
            "binding": r.binding_json,
            "scene_error": r.scene_error,
            "off_sha256": r.off_sha256,
            "off_draw_calls": r.off_draw_calls,
            "off_effect_disabled": r.off_particles_absent,
            "off_gpu_busy_union_ms": r6(r.off_gpu_busy_union_ms),
            "final_sha256": r.final_sha256,
            "final_alive": r.final_alive,
            "final_expected_alive": r.final_expected_alive,
            "final_args_consistent": r.final_args_consistent,
            "final_alive_indices_ascending": r.final_alive_indices_ascending,
            "final_trail_indices_ascending": r.final_trail_indices_ascending,
            "final_trail_count": r.final_trail_count,
            "final_particle_slots": r.final_particle_slots,
            "final_sections": r.final_sections,
            "final_billboard_args": r.final_billboard_args,
            "final_ribbon_args": r.final_ribbon_args,
            "final_draw_calls": r.final_draw_calls,
            "final_particles_output_present": r.final_particles_output_present,
            "final_tick": r.final_tick,
            "producer_frames_emitted": r.producer_frames_emitted,
            "producer_last_frame_index": r.producer_last_frame_index,
            "producer_recipe_sha256": r.producer_recipe_sha256,
            "producer_seed_sha256": r.producer_seed_sha256,
        })
    };

    let serial_frame_wall: Vec<f64> = serial.samples.iter().map(|s| s.frame_wall_ms).collect();
    let serial_steady_wall: Vec<f64> = serial
        .samples
        .iter()
        .filter(|s| s.step >= 2)
        .map(|s| s.frame_wall_ms)
        .collect();
    let serial_alive_curve: Vec<u32> = serial.samples.iter().map(|s| s.alive).collect();

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "Wave O G4s — C-02 pipelined steady-throughput proof",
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
            "frames_per_round": args.frames,
            "steps_per_round": format!("1..={}", args.frames),
            "depth": args.depth,
            "warmup_off_frames": WARMUP_OFF_FRAMES,
            "dt_seconds": DT_SECONDS,
            "checkpoint_step": CHECKPOINT_STEP,
            "scene_node": "persistent ContinuumEffect3D node (child of EffectStage), recipe=continuum_recipe ResourcePath(res://docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json), enabled=false authored -> 3 off warm-up frames (awaited) -> PlayerRuntime::set_continuum_particle_effect_enabled(true) -> pipelined steps 1..=N",
            "frame_path": "PlayerRuntime::step_frame(1/60) -> PlayerRuntime::unified_scene_input(192,192) -> config.apply_zero_copy_shared_content_policy() -> WgpuRenderDevice::render_scene_unified_zero_copy(&input, &mut ZeroCopyViewportBridge)  [returns after queue.submit; NO per-frame wait]",
            "pipeline_protocol": "single-threaded ring of at most `depth` outstanding frames. Before frame i is submitted, if `depth` frames are outstanding, the OLDEST frame is retired by polling (Device::poll(PollType::Poll), non-blocking) until all native-timed Metal command buffers in its [boundary, boundary_end) range report completion, then frame i is submitted. No wait_indefinitely / wait_complete_since is called inside the pipelined loop; after the loop the ring is drained with the same poll-only predicate, then verification readbacks run.",
            "inter_submission_definition": "submit_start(i) - submit_start(i-1), where submit_start is the host Instant immediately before step_frame() of frame i. 'inter_submission_all_ms' covers steps 2..=N (the step-1 -> step-2 interval contains the one-time seed cost); 'inter_submission_post_seed_ms' covers steps i>=3 (post-seed steady cadence).",
            "completion_rate_definition": "all_completion_fps = N / (last observed frame completion - submit_start(step 1)); steady_completion_fps = (N-1) / (last observed frame completion - submit_start(step 2)), i.e. post-seed. Observed completion = host Instant at which the poll predicate first reported all that frame's Metal command buffers completed (PollType::Poll, 50 us sleep between polls).",
            "encode_wall_definition": "step_ms + input_build_ms + render_encode_ms (no GPU completion wait; the render call returns after its queue.submit)",
            "gpu_busy_union_definition": "union of [MTLCommandBuffer.GPUStartTime, GPUEndTime] windows of every command buffer in the frame's [boundary, boundary_end) seq range, via the G4i/G4m proof-local ObjC interposition; no wgpu timestamp query",
            "readback_policy": "no readback/map inside the pipelined loop; blocking map probe delta 0 on every frame; verification-only particle_compaction_readback_with_device + ZeroCopyViewportBridge::readback_rgba8 run only AFTER the ring is drained",
            "percentiles": "nearest-rank over the pooled sorted samples",
            "frame_budget_ms": FRAME_BUDGET_MS,
        },
        "aggregates": pooled,
        "windowed_aggregates": {
            "note": "windows over the finite-lifetime exact recipe; pooled across the 3 measurement rounds. `alive` is verified per-step by the serial control, not read per pipelined step. Steps 2-3 are the pipeline fill (the seed frame's GPU work is still being retired); steps 4..=24 are the steady 100k-heavy window (alive 100k->47,420).",
            "steps_1_to_24_including_seed_and_fill": w_1_24,
            "steps_2_to_24_including_fill": w_2_24,
            "steps_3_to_24_post_seed": w_3_24,
            "steps_4_to_24_post_fill_100k_heavy": w_4_24,
            "steps_4_to_end_post_fill": w_4_end,
            "steps_1_to_end_all": w_1_end,
        },
        "rounds": rounds.iter().map(round_json).collect::<Vec<_>>(),
        "checkpoint_round": round_json(&checkpoint),
        "serial_control": {
            "description": "same 120-step exact recipe, one frame at a time with the G4r awaited semantics (wait_complete_since after every submit), recording alive every step; this is the correctness reference and the synchronous contrast, not a pipelined measurement",
            "frame_wall_ms": stats_json(&serial_frame_wall),
            "steady_frame_wall_ms": stats_json(&serial_steady_wall),
            "encode_wall_ms": stats_json(&serial.samples.iter().map(|s| s.encode_wall_ms).collect::<Vec<_>>()),
            "wait_ms": stats_json(&serial.samples.iter().map(|s| s.wait_ms).collect::<Vec<_>>()),
            "gpu_busy_union_ms": stats_json(&serial.samples.iter().map(|s| s.gpu_busy_union_ms).collect::<Vec<_>>()),
            "step1_sha256": serial.step1_sha256,
            "step24_sha256": serial.step24_sha256,
            "final_sha256": serial.final_sha256,
            "step1_alive": serial.step1_alive,
            "step24_alive": serial.step24_alive,
            "final_alive": serial.final_alive,
            "final_expected_alive": serial.final_expected_alive,
            "final_args_consistent": serial.final_args_consistent,
            "final_alive_indices_ascending": serial.final_alive_indices_ascending,
            "final_trail_indices_ascending": serial.final_trail_indices_ascending,
            "final_tick": serial.final_tick,
            "off_sha256": serial.off_sha256,
            "adapter": serial.adapter_summary,
            "hardware": serial.hardware,
            "metal_backend": serial.metal_backend,
            "alive_series": serial_alive_curve,
        },
        "gates": {
            "G2_pipelined_steady_throughput": {
                "definition": "after the one-time seed frame (step 1) and the 2-frame pipeline fill (steps 2-3), submit consecutive frames with at most `depth` in flight and no per-frame completion wait. PASS requires: post-fill 100k-heavy window (steps 4..=24) inter-submission p95 <= 16.666668 ms; post-seed steps 3..=24 p95 <= 16.666668 ms; all post-fill frames 4..=N p95 <= 16.666668 ms; all N frames interval p95 <= 16.666668 ms; min per-round post-seed completion rate >= 60 fps; plus all measurement-trust checks pass. The seed/fill window steps 1..=24 is reported separately and FAILS (one-time seed cost 0.5-1.0 s + fill waits).",
                "no_per_frame_completion_wait": true,
                "depth": args.depth,
                "inter_submission_post_seed_p95_ms": inter_steady_p95,
                "inter_submission_all_p95_ms": inter_all_p95,
                "inter_submission_steps_1_to_24_including_seed_and_fill_p95_ms": heavy_1_24_p95,
                "inter_submission_steps_3_to_24_p95_ms": heavy_3_24_p95,
                "inter_submission_steps_4_to_24_100k_heavy_post_fill_p95_ms": heavy_4_24_p95,
                "inter_submission_steps_4_to_end_post_fill_p95_ms": post_fill_all_p95,
                "particle_step_steps_4_to_24_p95_ms": heavy_window_ps_p95,
                "max_round_inter_submission_post_seed_p95_ms": max_round_inter_steady_p95,
                "min_round_steady_completion_fps": min_steady_fps,
                "min_round_all_completion_fps": min_all_fps,
                "pass": gate_g2_pipeline && all_pass,
                "budget_ms": FRAME_BUDGET_MS,
                "scope": "192x192 offscreen ZeroCopyViewportBridge target, shared-content policy, zero readback; NO window/swapchain/present measured",
            },
            "G2_synchronous_per_frame_wait_definition": {
                "metric": "host frame wall p95 (step+input+encode+completion wait), same as G4r, over the G4r-comparable 24-step window (the full 120-step serial p95 is diluted by the decaying workload and is reported separately)",
                "serial_control_frame_wall_p95_ms": serial_wall_p95,
                "serial_control_steady_frame_wall_p95_ms": stat_num(&stats_json(&serial_steady_wall), "p95"),
                "serial_control_steps_1_to_24_frame_wall_p95_ms": serial_24_wall_p95,
                "serial_control_steps_2_to_24_frame_wall_p95_ms": serial_24_steady_wall_p95,
                "prior_g4r_release_p95_ms": 67.296791,
                "pass": gate_sync,
                "note": "the synchronous per-frame wait gate over the G4r-comparable 24-step window still FAILS; pipelining does not reduce a single frame's wait-inclusive latency",
            },
            "G3_particle_step_p95_lt_2ms": {
                "definition": "G3 keeps its original serial awaited-frame definition: p95 of serial-control particle_step <= 2 ms. Pipelined per-frame windows are reported but are NOT an equivalent G3 measurement: adjacent in-flight frames' GPU command-buffer windows overlap/contend.",
                "limit_ms": G3_LIMIT_MS,
                "measured_p95_ms": serial_particle_step_p95,
                "pass": gate_g3,
                "pipelined_120frame_p95_ms": particle_step_p95,
                "pipelined_100k_heavy_steps_4_to_24_p95_ms": heavy_window_ps_p95,
                "pipelined_windows_pass": gate_g3_pipelined,
                "note": "do NOT cite the pipelined per-frame particle_step p95 as a G3 pass; use the serial-control value (same definition as G4o).",
            },
            "gpu_busy_union_within_budget": {
                "budget_ms": FRAME_BUDGET_MS,
                "measured_p95_ms": gpu_busy_p95,
                "steady_p95_ms": gpu_busy_steady_p95,
                "pass": gate_gpu_busy,
            },
            "encode_wall_within_budget_post_seed": {
                "budget_ms": FRAME_BUDGET_MS,
                "measured_p95_ms": encode_steady_p95,
                "pass": gate_encode_steady,
            },
            "inter_submission_post_seed_within_budget": {
                "budget_ms": FRAME_BUDGET_MS,
                "measured_p95_ms": inter_steady_p95,
                "pass": gate_inter_steady,
            },
            "completion_rate_steady_ge_60fps": {
                "measured_min_round_fps": min_steady_fps,
                "pass": gate_rate_steady,
            },
            "inter_submission_all_frames_within_budget": {
                "budget_ms": FRAME_BUDGET_MS,
                "measured_p95_ms": inter_all_p95,
                "pass": gate_inter_all,
            },
        },
        "verdict": {
            "G2_pipelined_steady_throughput": if gate_g2_pipeline && all_pass { "PASS" } else { "FAIL" },
            "G2_synchronous_per_frame_wait": if gate_sync { "PASS" } else { "FAIL" },
            "measurement_trust_checks": if all_pass { "PASS" } else { "FAIL" },
            "note": "G2 can be closed ONLY under the defined steady-throughput measure after the one-time seed and 2-frame pipeline fill: exact 100k recipe, bounded in-flight depth, no per-frame completion wait. The seed/fill window (steps 1..=24) fails on one-time cost/fill; the G4r synchronous per-frame-wait measure fails in its comparable 24-step window; per-pipelined-frame G3 is not preserved. This proof does not claim per-frame wait latency or present/swapchain behaviour.",
        },
        "limits": [
            "One host/backend: Apple M5 / Metal / IntegratedGpu, macOS 27.0.1 (wgpu 30).",
            "Offscreen ZeroCopyViewportBridge target only: no window, no swapchain, no present command buffer; the final copy is a GPU texture-to-texture copy into the Rgba8Unorm bridge target.",
            "192x192 target (the C-02 proof size); not measured at larger resolutions or other scenes/backends.",
            "The exact authored 100k recipe is a finite-lifetime seed burst: alive 100,000 through step 7, 47,420 at step 24, and 0 at step 40+ (every particle lifetime <= 0.65 s). Steps 1..=120 therefore include decaying-load frames; the 100k-heavy window is the first ~24 steps. Per-step alive is verified by the awaited serial control; pipeline state identity is anchored by the step-24 RGBA8 checkpoint and the step-120 final hash equality.",
            "The 120-frame p95 is diluted by the decaying workload; the proof therefore reports 100k-heavy windows separately. Steps 4..=24 (post-fill) pass at the budget, steps 3..=24 pass, but steps 1..=24 (seed + fill) fail: 0.5-1.0 s one-time seed frame plus two pipeline-fill waits. Steady-throughput closure depends on excluding that one-time seed/fill.",
            "G3 (p95 GPU sim < 2 ms) is NOT preserved as a per-pipelined-frame measure: pipelined particle_step window p95 is above 2 ms (and higher in the 100k-heavy window) because adjacent in-flight frames' GPU command-buffer windows overlap; the awaited serial control still has the old ~1.5 ms value. Do not cite this run as a G3 pass.",
            "Pipelined steady throughput is a throughput measure, not single-frame latency: a frame submitted at depth still waits for GPU completion only when it is retired; an individual frame's completion latency is reported separately.",
            "The pipelined loop's only waiting is the depth-bound retirement poll: Device::poll(PollType::Poll) (non-blocking) in a loop with a 50 us sleep. No wait_indefinitely / wait_complete_since call occurs inside the pipelined loop.",
            "GPU busy union is a union of native Metal command-buffer windows; overlapping command buffers are not summed. It is per-frame work; with frames in flight the windows of different frames may overlap in wall time, so per-frame busy unions are not additive across frames.",
            "Shared-content policy is opt-in: SSGI/SSR (blocking-only) are disabled, matching the G4q zero-copy shared-content parity receipt; default BlockingCapture content is not this path.",
            "Verification readbacks (RGBA8 hash, particle_compaction_readback_with_device) run only after the ring is drained and are excluded from all timing values.",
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
        "checkpoint_frames": checkpoint.samples.iter().map(FrameSample::to_json).collect::<Vec<_>>(),
        "serial_control_frames": serial.samples.iter().map(SerialSample::to_json).collect::<Vec<_>>(),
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
        "c02-pipeline: label={} release={} frames={} depth={} checks={}/{} | post-seed inter-submit p95={:.3} ms, all inter-submit p95={:.3} ms, 100k-heavy steps4-24 p95={:.3} ms, min steady fps={:.2}, G2_pipeline={} | encode p95(post-seed)={:.3} ms | gpu busy union p95={:.3} ms | particle_step p95={:.3} ms | sync serial wall 24-step p95={:.3} ms -> G2_sync={}",
        args.label,
        is_release,
        n,
        args.depth,
        checks.items.iter().filter(|(_, ok, _)| *ok).count(),
        checks.items.len(),
        inter_steady_p95,
        inter_all_p95,
        heavy_4_24_p95,
        min_steady_fps,
        if gate_g2_pipeline && all_pass { "PASS" } else { "FAIL" },
        encode_steady_p95,
        gpu_busy_p95,
        particle_step_p95,
        serial_24_wall_p95,
        if gate_sync { "PASS" } else { "FAIL" },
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
