// SPDX-License-Identifier: MPL-2.0
//! Continuum 100k production runtime proof — Wave I G4i.
//!
//! Runs the **actual production path** at 100,000 particles:
//!
//! ```text
//! PlayerRuntime::attach_continuum_particle_effect(ContinuumParticleProducer)   // once, disabled
//! PlayerRuntime::set_continuum_particle_effect_enabled(true)
//! PlayerRuntime::step_frame(dt)
//! PlayerRuntime::render_offscreen_unified_hdr(w, h)
//!   -> PlayerRuntime::unified_scene_input(w, h)
//!        -> ContinuumParticleProducer::frame_input(camera_pos, tick)   // particles: Some
//!   -> WgpuRenderDevice::render_scene_unified_hdr
//!        -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
//! ```
//!
//! The producer source is the validated data-only `foreplay.ir::ContinuumRecipe` v1 document
//! `continuum.ember_shell.runtime_100k.v1.json` (an ember-derived 100k recipe; no schema fork).
//! The renderer-only billboard radius multiplier is the same knob the Wave E indirect-scale
//! proof used (`0.16`), applied through the additive producer setter so the IR document stays
//! authoritative for particle state.
//!
//! Per enabled step the binary records `ParticleResidencyMetrics` /
//! `ParticleCompactionMetrics` / `GpuAllocMetrics` deltas, renderer draw calls, HDR + RGBA8
//! hashes, and a verification-only compaction readback (GPU-written indirect args + compacted
//! alive/trail index lists) so the alive count is the exact GPU count the vertex shader uses.
//! The readback is harness-only and happens after the per-step metrics snapshot.
//!
//! Not claimed: valid full-frame GPU timing (NONE is recorded here), GPU compute timing for the
//! runtime path (NOT_MEASURED; only the standalone Wave E indirect-scale proof has GPU particle
//! compute timestamps, with a different trail layout), or C-02 as a whole.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_100k_runtime_proof -- \
//!       --out docs/design/continuum-100k-runtime-v1 --steps 24

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use foreplay_ir::{
    CONTINUUM_RECIPE_SCHEMA, ContinuumBudgetTier, ContinuumRecipe, IrScene, IrValue, NodeId,
};
use foreplay_player::PlayerRuntime;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_player::runtime::create_ir_node;
use foreplay_render::gpu_particles_advanced::{
    AdvancedParticleSimInput, ParticleCompactionMetrics, ParticleCompactionReadback,
    ParticleResidencyMetrics,
};
use foreplay_render::{GpuAllocMetrics, UnifiedRenderFrameOutput};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.100k-runtime-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.100k-runtime-manifest/v1";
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
const USAGE: &str = "\
continuum_100k_runtime_proof — PlayerRuntime -> ContinuumParticleProducer -> unified_scene_input at 100k

USAGE:
    continuum_100k_runtime_proof [--out <dir>] [--steps <n>] [--size <n>] [--capture-step <n>] [--repo-root <dir>]

  --out <dir>          Output directory for receipt.json, manifest.json and PNG captures
                       (default: docs/design/continuum-100k-runtime-v1)
  --steps <n>          Enabled resident steps after the 3 off warm-up frames (default 24, min 12)
  --size <n>           Square capture size in pixels (default 192)
  --capture-step <n>   Enabled step whose frame is the aligned on capture / pixel diff
                       (default: the last step)
  --repo-root <dir>    Repository root for source hashes in manifest.json (default: .)
";

// ------------------------------------------------------------------------------------------
// Proof scene (same scene shape as the 160-particle production-producer proof)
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
// Hashing / comparison / JSON helpers
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn hdr_digest(out: &UnifiedRenderFrameOutput) -> String {
    sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f))
}

fn rgba8_digest(out: &UnifiedRenderFrameOutput) -> String {
    sha256_hex(&out.rgba8)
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

#[derive(Default)]
struct PixelDiff {
    changed_pixels: u64,
    total_pixels: u64,
    mean_abs_channel_delta: f64,
    max_abs_channel_delta: f32,
    on_peak_channel: f32,
    off_peak_channel: f32,
}

fn diff_hdr(off: &[f32], on: &[f32]) -> PixelDiff {
    let mut d = PixelDiff::default();
    let pixels = off.len() / 4;
    d.total_pixels = pixels as u64;
    let mut sum = 0.0_f64;
    for i in 0..pixels {
        let mut pixel_changed = false;
        for c in 0..4 {
            let a = off[i * 4 + c];
            let b = on[i * 4 + c];
            let delta = (b - a).abs();
            sum += delta as f64;
            d.max_abs_channel_delta = d.max_abs_channel_delta.max(delta);
            if delta > 1e-5 {
                pixel_changed = true;
            }
            d.on_peak_channel = d.on_peak_channel.max(b);
            d.off_peak_channel = d.off_peak_channel.max(a);
        }
        if pixel_changed {
            d.changed_pixels += 1;
        }
    }
    d.mean_abs_channel_delta = sum / (pixels.max(1) * 4) as f64;
    d
}

fn save_png(path: &PathBuf, width: u32, height: u32, rgba8: &[u8]) -> Result<(), String> {
    let img = image::RgbaImage::from_raw(width, height, rgba8.to_vec())
        .ok_or_else(|| "rgba8 buffer does not match width*height*4".to_string())?;
    img.save(path)
        .map_err(|e| format!("save {}: {e}", path.display()))
}

fn save_diff_png(
    path: &PathBuf,
    width: u32,
    height: u32,
    off: &[f32],
    on: &[f32],
) -> Result<(), String> {
    let mut bytes = vec![0u8; (width * height * 4) as usize];
    for i in 0..(width * height) as usize {
        let mut peak = 0.0_f32;
        for c in 0..3 {
            peak = peak.max((on[i * 4 + c] - off[i * 4 + c]).abs());
        }
        let v = peak.sqrt().min(1.0);
        let b = (v * 255.0).round() as u8;
        bytes[i * 4] = b;
        bytes[i * 4 + 1] = b;
        bytes[i * 4 + 2] = b;
        bytes[i * 4 + 3] = 255;
    }
    let img = image::RgbaImage::from_raw(width, height, bytes)
        .ok_or_else(|| "diff buffer mismatch".to_string())?;
    img.save(path)
        .map_err(|e| format!("save {}: {e}", path.display()))
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((sorted.len() - 1) as f64 * p).ceil() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

fn timing_summary(wall_ms: &[f64]) -> Value {
    let mut sorted = wall_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = if sorted.is_empty() {
        f64::NAN
    } else {
        sorted.iter().sum::<f64>() / sorted.len() as f64
    };
    json!({
        "count": sorted.len(),
        "min_ms": sorted.first().copied().unwrap_or(f64::NAN),
        "p50_ms": percentile(&sorted, 0.50),
        "p95_ms": percentile(&sorted, 0.95),
        "max_ms": sorted.last().copied().unwrap_or(f64::NAN),
        "mean_ms": mean,
    })
}

fn diff_json_paths(a: &Value, b: &Value, prefix: &str, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(ma), Value::Object(mb)) => {
            let keys: BTreeSet<&str> = ma
                .keys()
                .chain(mb.keys())
                .map(String::as_str)
                .collect();
            for key in keys {
                let path = if prefix.is_empty() {
                    key.to_string()
                } else {
                    format!("{prefix}.{key}")
                };
                match (ma.get(key), mb.get(key)) {
                    (Some(x), Some(y)) => diff_json_paths(x, y, &path, out),
                    _ => out.push(path),
                }
            }
        }
        _ => {
            if a != b {
                out.push(prefix.to_string());
            }
        }
    }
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

    fn passed(&self) -> usize {
        self.entries.iter().filter(|(_, ok, _)| *ok).count()
    }

    fn to_json(&self) -> Value {
        json!(
            self.entries
                .iter()
                .map(|(name, ok, detail)| json!({"name": name, "pass": ok, "detail": detail}))
                .collect::<Vec<_>>()
        )
    }
}

// ------------------------------------------------------------------------------------------
// One production runtime toggle sequence
// ------------------------------------------------------------------------------------------

#[derive(Clone)]
struct StepRow {
    step: usize,
    frame_index: u64,
    hdr_sha256: String,
    rgba8_sha256: String,
    draw_calls: u32,
    triangles: u32,
    particles_output_present: bool,
    particle_step_encode_cpu_ms: Option<f64>,
    wall_ms: f64,
    res_delta: ParticleResidencyMetrics,
    comp_delta: ParticleCompactionMetrics,
    readback_comp_delta: ParticleCompactionMetrics,
    alloc_delta: GpuAllocMetrics,
    readback_alloc_delta: GpuAllocMetrics,
    pipeline_counts: [usize; 3],
    alive_count: u32,
    trail_count: u32,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    particle_slots: u32,
    sections: u32,
    args_consistent: bool,
    alive_indices_strictly_ascending_in_range: bool,
    trail_indices_strictly_ascending_in_range: bool,
    expected_alive_from_seed_lifetimes: u32,
}

impl StepRow {
    fn to_json(&self) -> Value {
        json!({
            "step": self.step,
            "frame_index": self.frame_index,
            "hdr_sha256": self.hdr_sha256,
            "rgba8_sha256": self.rgba8_sha256,
            "draw_calls": self.draw_calls,
            "triangles_cpu_telemetry": self.triangles,
            "particles_output_present": self.particles_output_present,
            "particle_step_encode_cpu_ms": self.particle_step_encode_cpu_ms,
            "wall_ms_render_including_pixel_readback": self.wall_ms,
            "residency_delta": residency_json(self.res_delta),
            "compaction_metrics_delta": compaction_metrics_json(self.comp_delta),
            "verification_readback_compaction_delta": compaction_metrics_json(self.readback_comp_delta),
            "gpu_alloc_delta": alloc_json(self.alloc_delta),
            "verification_readback_gpu_alloc_delta": alloc_json(self.readback_alloc_delta),
            "pipeline_counts": {
                "render_pipeline_count": self.pipeline_counts[0],
                "compute_pipeline_count": self.pipeline_counts[1],
                "shader_module_count": self.pipeline_counts[2],
            },
            "compaction_readback": {
                "alive_count": self.alive_count,
                "trail_count": self.trail_count,
                "billboard_args": self.billboard_args,
                "ribbon_args": self.ribbon_args,
                "particle_slots": self.particle_slots,
                "sections": self.sections,
                "args_consistent": self.args_consistent,
                "alive_indices_strictly_ascending_in_range": self.alive_indices_strictly_ascending_in_range,
                "trail_indices_strictly_ascending_in_range": self.trail_indices_strictly_ascending_in_range,
            },
            "expected_alive_from_seed_lifetimes": self.expected_alive_from_seed_lifetimes,
        })
    }
}

struct ToggleRun {
    adapter: String,
    hardware: bool,
    adapter_info: Option<Value>,
    off_out: UnifiedRenderFrameOutput,
    off_tick: u64,
    seed_out: UnifiedRenderFrameOutput,
    seed_tick: u64,
    on_out: UnifiedRenderFrameOutput,
    on_tick: u64,
    on_step: usize,
    final_out: UnifiedRenderFrameOutput,
    final_tick: u64,
    off_again_out: UnifiedRenderFrameOutput,
    off_again_tick: u64,
    rows: Vec<StepRow>,
    off_residency_before_enable: Option<ParticleResidencyMetrics>,
    off_compaction_before_enable: Option<ParticleCompactionMetrics>,
    alloc_before_enable: GpuAllocMetrics,
    seed_alloc_delta: GpuAllocMetrics,
    seed_res_delta: ParticleResidencyMetrics,
    seed_comp_delta: ParticleCompactionMetrics,
    seed_readback_alloc_delta: GpuAllocMetrics,
    final_residency: ParticleResidencyMetrics,
    final_compaction: ParticleCompactionMetrics,
    final_alloc_after_render: GpuAllocMetrics,
    final_alloc_after_readbacks: GpuAllocMetrics,
    after_disable_residency: ParticleResidencyMetrics,
    after_disable_alloc: GpuAllocMetrics,
    final_producer_stats: PlayerProducerStats,
    wall_ms: Vec<f64>,
    total_frames: usize,
}

/// Copy of the two producer counter fields the receipt records (keeps this binary independent of
/// the exact `ContinuumProducerStats` import path).
#[derive(Clone, Copy, Default)]
struct PlayerProducerStats {
    frames_emitted: u64,
    last_frame_index: u32,
}

/// Step + render one frame through the real production runtime offscreen unified view.
fn tick_and_render(
    rt: &mut PlayerRuntime,
    size: u32,
) -> Result<(UnifiedRenderFrameOutput, f64, u64), Box<dyn Error>> {
    let summary = rt.step_frame(DT_SECONDS);
    let t0 = Instant::now();
    let out = rt.render_offscreen_unified_hdr(size, size)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((out, wall_ms, summary.tick))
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

/// Verification-only readback of the cached runner's GPU compaction output. Clones the wgpu
/// handles first so the renderer (a field of `WgpuRenderDevice`) can be borrowed mutably.
fn read_compaction(
    rt: &mut PlayerRuntime,
) -> Result<ParticleCompactionReadback, Box<dyn Error>> {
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

fn pipeline_counts(out: &UnifiedRenderFrameOutput) -> [usize; 3] {
    [
        out.pipeline_cache_stats.render_pipeline_count,
        out.pipeline_cache_stats.compute_pipeline_count,
        out.pipeline_cache_stats.shader_module_count,
    ]
}

/// Number of seed particles the GPU alive predicate should report after `step` steps.
///
/// Mirrors the shader: each step adds `dt` to `pos_age.w` in f32; a particle is alive while
/// `vel_life.w > 0 && pos_age.w < vel_life.w` (no attractors/colliders/sub-emitters here). This
/// is a cheap independent predicate derived from the authored seed, not a state oracle.
fn expected_alive_after(seed: &AdvancedParticleSimInput, step: usize) -> u32 {
    let mut age = 0.0_f32;
    for _ in 0..step {
        age += DT_SECONDS;
    }
    seed.particles
        .iter()
        .filter(|p| {
            (p.state_meta[0] & 1) != 0 && p.vel_life[3] > 0.0 && age < p.vel_life[3]
        })
        .count() as u32
}

fn is_strictly_ascending_in_range(indices: &[u32], slots: u32) -> bool {
    indices.windows(2).all(|w| w[0] < w[1]) && indices.iter().all(|&i| i < slots)
}

fn run_toggle_sequence(
    producer_template: &ContinuumParticleProducer,
    size: u32,
    steps: usize,
    capture_step: usize,
) -> Result<ToggleRun, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(proof_scene());
    let adapter = rt.render_device.adapter_summary();
    let hardware = rt.render_device.is_hardware_accelerated();
    let adapter_info = rt.render_device.adapter().map(|a| {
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
    });
    rt.attach_continuum_particle_effect(producer_template.clone());
    let mut wall_ms = Vec::new();

    // ---- effect off: warm the renderer caches, capture the off baseline ----
    let mut off_out = None;
    let mut off_tick = 0u64;
    for i in 0..3usize {
        let (out, ms, tick) = tick_and_render(&mut rt, size)?;
        wall_ms.push(ms);
        if i == 2 {
            off_out = Some(out);
            off_tick = tick;
        }
    }
    let off_out = off_out.ok_or("no off capture")?;
    let (alloc_before_enable, off_residency_before_enable, off_compaction_before_enable) =
        snapshot_metrics(&mut rt);

    // ---- enable: unified_scene_input now sets particles: Some(...) every frame ----
    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("no Continuum producer attached".into());
    }

    let mut prev_alloc = alloc_before_enable;
    let mut prev_res = ParticleResidencyMetrics::default();
    let mut prev_comp = ParticleCompactionMetrics::default();
    let mut rows = Vec::with_capacity(steps);
    let mut seed_out = None;
    let mut seed_tick = 0u64;
    let mut on_out = None;
    let mut on_tick = 0u64;
    let mut final_out = None;
    let mut final_tick = 0u64;
    let mut seed_alloc_delta = GpuAllocMetrics::default();
    let mut seed_res_delta = ParticleResidencyMetrics::default();
    let mut seed_comp_delta = ParticleCompactionMetrics::default();
    let mut seed_readback_alloc_delta = GpuAllocMetrics::default();
    let mut final_residency = ParticleResidencyMetrics::default();
    let mut final_compaction = ParticleCompactionMetrics::default();
    let mut final_alloc_after_render = GpuAllocMetrics::default();
    let mut final_alloc_after_readbacks = GpuAllocMetrics::default();

    for step in 1..=steps {
        let (out, wall, tick) = tick_and_render(&mut rt, size)?;
        wall_ms.push(wall);
        let (alloc_after_render, res_now, comp_now) = snapshot_metrics(&mut rt);
        let res = res_now.ok_or("particle runner missing after an enabled frame")?;
        let comp = comp_now.ok_or("particle compaction metrics missing after enabled frame")?;
        let res_delta = residency_delta(res, prev_res);
        let comp_delta = compaction_delta(comp, prev_comp);
        let alloc_delta = alloc_after_render.delta_since(prev_alloc);

        // Harness-only alive / indirect-args readback (after the per-step metrics snapshot).
        let rb = read_compaction(&mut rt)?;
        let (alloc_after_readback, _, comp_after_readback) = snapshot_metrics(&mut rt);
        let readback_alloc_delta = alloc_after_readback.delta_since(alloc_after_render);
        let readback_comp_delta = compaction_delta(
            comp_after_readback.ok_or("compaction metrics missing after readback")?,
            comp,
        );

        let expected = expected_alive_after(producer_template.seed_input(), step);
        rows.push(StepRow {
            step,
            frame_index: tick,
            hdr_sha256: hdr_digest(&out),
            rgba8_sha256: rgba8_digest(&out),
            draw_calls: out.telemetry.draw_calls,
            triangles: out.telemetry.triangles,
            particles_output_present: out.particles_output.is_some(),
            particle_step_encode_cpu_ms: out.particles_output.as_ref().map(|p| p.dispatch_ms),
            wall_ms: wall,
            res_delta,
            comp_delta,
            readback_comp_delta,
            alloc_delta,
            readback_alloc_delta,
            pipeline_counts: pipeline_counts(&out),
            alive_count: rb.alive_count(),
            trail_count: rb.trail_count(),
            billboard_args: rb.billboard_args,
            ribbon_args: rb.ribbon_args,
            particle_slots: rb.particle_slots,
            sections: rb.sections,
            args_consistent: rb.args_consistent(),
            alive_indices_strictly_ascending_in_range: is_strictly_ascending_in_range(
                &rb.alive_indices,
                rb.particle_slots,
            ),
            trail_indices_strictly_ascending_in_range: is_strictly_ascending_in_range(
                &rb.trail_indices,
                rb.particle_slots,
            ),
            expected_alive_from_seed_lifetimes: expected,
        });

        if step == 1 {
            seed_alloc_delta = alloc_delta;
            seed_res_delta = res_delta;
            seed_comp_delta = comp_delta;
            seed_readback_alloc_delta = readback_alloc_delta;
            seed_tick = tick;
            seed_out = Some(out.clone());
        }
        if step == capture_step {
            on_tick = tick;
            on_out = Some(out.clone());
        }
        if step == steps {
            final_tick = tick;
            final_out = Some(out);
            final_residency = res;
            // Cumulative end-of-run counter: includes this step's verification readback.
            final_compaction = comp_after_readback.unwrap_or(comp);
            final_alloc_after_render = alloc_after_render;
            final_alloc_after_readbacks = alloc_after_readback;
        }
        prev_alloc = alloc_after_readback;
        prev_res = res;
        prev_comp = comp_after_readback.unwrap_or(comp);
    }

    // ---- disable: builder goes back to particles: None; resident state must not step ----
    if !rt.set_continuum_particle_effect_enabled(false) {
        return Err("producer disappeared".into());
    }
    let mut off_again_out = None;
    let mut off_again_tick = 0u64;
    for i in 0..2usize {
        let (out, ms, tick) = tick_and_render(&mut rt, size)?;
        wall_ms.push(ms);
        if i == 1 {
            off_again_out = Some(out);
            off_again_tick = tick;
        }
    }
    let (after_disable_alloc, after_disable_residency_now, _) = snapshot_metrics(&mut rt);
    let after_disable_residency =
        after_disable_residency_now.ok_or("particle runner vanished after disabling")?;
    let stats = rt
        .continuum_particle_effect()
        .ok_or("producer was detached")?
        .stats();

    Ok(ToggleRun {
        adapter,
        hardware,
        adapter_info,
        off_out,
        off_tick,
        seed_out: seed_out.ok_or("no seed frame")?,
        seed_tick,
        on_out: on_out.ok_or("no on capture")?,
        on_tick,
        on_step: capture_step,
        final_out: final_out.ok_or("no final enabled frame")?,
        final_tick,
        off_again_out: off_again_out.ok_or("no off-again capture")?,
        off_again_tick,
        rows,
        off_residency_before_enable,
        off_compaction_before_enable,
        alloc_before_enable,
        seed_alloc_delta,
        seed_res_delta,
        seed_comp_delta,
        seed_readback_alloc_delta,
        final_residency,
        final_compaction,
        final_alloc_after_render,
        final_alloc_after_readbacks,
        after_disable_residency,
        after_disable_alloc,
        final_producer_stats: PlayerProducerStats {
            frames_emitted: stats.frames_emitted,
            last_frame_index: stats.last_frame_index,
        },
        wall_ms,
        total_frames: 3 + steps + 2,
    })
}

/// Fresh runtime with the producer attached but disabled the whole time: the aligned off control
/// for the same tick / frame-index / temporal-history sequence.
fn run_off_control(
    producer_template: &ContinuumParticleProducer,
    size: u32,
    total_frames: usize,
    capture_frames: &[usize],
) -> Result<Vec<UnifiedRenderFrameOutput>, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(proof_scene());
    rt.attach_continuum_particle_effect(producer_template.clone());
    let mut captures = Vec::new();
    for i in 1..=total_frames {
        let (out, _ms, _tick) = tick_and_render(&mut rt, size)?;
        if capture_frames.contains(&i) {
            captures.push(out);
        }
    }
    Ok(captures)
}

// ------------------------------------------------------------------------------------------
// Manifest
// ------------------------------------------------------------------------------------------

fn hash_file(path: &PathBuf) -> Result<(u64, String), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok((bytes.len() as u64, sha256_hex(&bytes)))
}

fn git_head(repo_root: &PathBuf) -> String {
    Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .and_then(|o| {
            if o.status.success() {
                String::from_utf8(o.stdout)
                    .ok()
                    .map(|s| s.trim().to_string())
            } else {
                None
            }
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

#[allow(clippy::too_many_arguments)]
fn write_manifest(
    out_dir: &PathBuf,
    repo_root: &PathBuf,
    producer_seed: &ContinuumParticleProducer,
    recipe_sha: &str,
    recipe_matches_on_disk: bool,
    checks: &Checks,
    steps: usize,
    size: u32,
    capture_step: usize,
) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for entry in fs::read_dir(out_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name == "manifest.json" {
            continue;
        }
        let path = entry.path();
        let (bytes, sha) = hash_file(&path)?;
        evidence.push(json!({"path": name, "bytes": bytes, "sha256": sha}));
    }
    evidence.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));

    let source_rel = [
        "crates/foreplay-player/src/continuum_producer.rs",
        "crates/foreplay-player/src/runtime.rs",
        "crates/foreplay-player/src/lib.rs",
        "crates/foreplay-player/src/bin/continuum_100k_runtime_proof.rs",
        "crates/foreplay-render/src/unified_pipeline.rs",
        "crates/foreplay-render/src/gpu_particles_advanced.rs",
        "crates/foreplay-ir/src/continuum_recipe.rs",
        "crates/foreplay-ir/src/lib.rs",
    ];
    let mut source = Vec::new();
    for rel in source_rel {
        let path = repo_root.join(rel);
        if path.is_file() {
            let (bytes, sha) = hash_file(&path)?;
            source.push(json!({"path": rel, "bytes": bytes, "sha256": sha}));
        } else {
            source.push(json!({"path": rel, "missing": true}));
        }
    }

    let recipe_path = repo_root.join(RUNTIME_RECIPE_PATH);
    let recipe_on_disk = if recipe_path.is_file() {
        let (bytes, sha) = hash_file(&recipe_path)?;
        json!({"path": RUNTIME_RECIPE_PATH, "bytes": bytes, "sha256": sha})
    } else {
        json!({"path": RUNTIME_RECIPE_PATH, "missing": true})
    };

    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "slice": "Wave I G4i — PlayerRuntime -> ContinuumParticleProducer -> unified_scene_input at 100k (IR recipe, 24 steps)",
        "board": "docs/design/continuum-tessera-closure-board.md (Wave I G4i)",
        "base_commit": git_head(repo_root),
        "generated_by": "cargo run -p foreplay-player --bin continuum_100k_runtime_proof -- --out docs/design/continuum-100k-runtime-v1 --steps <n>",
        "parameters": {
            "steps": steps,
            "size": size,
            "capture_step": capture_step,
            "target_particles": TARGET_PARTICLES,
            "render_radius_scale": RENDER_RADIUS_SCALE,
        },
        "recipe_schema": CONTINUUM_RECIPE_SCHEMA,
        "recipe_format_version": producer_seed.recipe().format_version,
        "recipe_asset_id": producer_seed.recipe().asset_id.clone(),
        "recipe_source_revision": producer_seed.recipe().source_revision.clone(),
        "recipe_sha256": recipe_sha,
        "recipe_matches_on_disk": recipe_matches_on_disk,
        "recipe_document": recipe_on_disk.clone(),
        "evidence_files": evidence,
        "source_files": source,
        "linked_inputs": [recipe_on_disk],
        "checks": {"total": checks.entries.len(), "passed": checks.passed()},
        "verify": "for each entry in evidence_files/source_files/linked_inputs, sha256(file) == sha256 field",
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

// ------------------------------------------------------------------------------------------
// main
// ------------------------------------------------------------------------------------------

fn main() {
    match run() {
        Ok(()) => {}
        Err(err) => {
            eprintln!("continuum_100k_runtime_proof: FAIL: {err}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut out_dir = PathBuf::from("docs/design/continuum-100k-runtime-v1");
    let mut steps: usize = DEFAULT_STEPS;
    let mut size: u32 = DEFAULT_SIZE;
    let mut capture_step: Option<usize> = None;
    let mut repo_root = PathBuf::from(".");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().ok_or("--out needs a value")?),
            "--steps" => steps = args.next().ok_or("--steps needs a value")?.parse()?,
            "--size" => size = args.next().ok_or("--size needs a value")?.parse()?,
            "--capture-step" => {
                capture_step = Some(args.next().ok_or("--capture-step needs a value")?.parse()?)
            }
            "--repo-root" => {
                repo_root = PathBuf::from(args.next().ok_or("--repo-root needs a value")?)
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other:?}\n{USAGE}").into()),
        }
    }
    if steps < 12 {
        return Err("--steps must be at least 12 (multi-step gate)".into());
    }
    if size < 32 {
        return Err("--size must be at least 32".into());
    }
    let capture_step = capture_step.unwrap_or(steps);
    if capture_step == 0 || capture_step > steps {
        return Err(format!(
            "--capture-step must be in 1..={steps}, got {capture_step}"
        )
        .into());
    }
    fs::create_dir_all(&out_dir)?;

    // ---- the data-only 100k IR recipe and the production producer built from it ----
    let recipe = ContinuumRecipe::from_json(RUNTIME_RECIPE_JSON)
        .map_err(|e| format!("100k IR recipe: {e}"))?;
    let recipe_sha = sha256_hex(RUNTIME_RECIPE_JSON.as_bytes());
    let mut producer_seed = ContinuumParticleProducer::from_json_str(RUNTIME_RECIPE_JSON)
        .map_err(|e| format!("100k producer: {e}"))?;
    producer_seed
        .set_render_radius_scale(RENDER_RADIUS_SCALE)
        .map_err(|e| format!("100k producer radius scale: {e}"))?;
    println!(
        "recipe: {} schema={} count={} trail_cap={} ribbon_sections={} tier={:?} ir_sha={} radius_scale={}",
        producer_seed.recipe_id(),
        CONTINUUM_RECIPE_SCHEMA,
        producer_seed.particle_count(),
        producer_seed.trail_capacity(),
        producer_seed.recipe().ribbon.sections,
        producer_seed.recipe().budget.tier,
        &recipe_sha[..12],
        producer_seed.render_radius_scale()
    );

    let recipe_on_disk = repo_root.join(RUNTIME_RECIPE_PATH);
    let recipe_matches_on_disk = fs::read(&recipe_on_disk)
        .ok()
        .map(|b| sha256_hex(&b) == recipe_sha)
        .unwrap_or(false);

    // Differences from the 160-particle ember recipe (data-only, listed by JSON path).
    let ember_value = serde_json::to_value(ContinuumRecipe::ember())?;
    let recipe_value = serde_json::to_value(&recipe)?;
    let mut recipe_differences = Vec::new();
    diff_json_paths(&ember_value, &recipe_value, "", &mut recipe_differences);
    recipe_differences.sort();

    // ---- Run A: production toggle sequence (off -> on seed -> on steps -> off) ----
    let run_a = run_toggle_sequence(&producer_seed, size, steps, capture_step)?;
    let total_frames = run_a.total_frames;
    let control_frames = [
        run_a.off_tick as usize,
        run_a.on_tick as usize,
        total_frames,
    ];
    let control = run_off_control(&producer_seed, size, total_frames, &control_frames)?;
    let control_off = &control[0];
    let control_aligned = &control[1];
    let control_final_off = &control[2];

    // ---- Run C: deterministic replay of the same toggle sequence on a fresh runtime ----
    let run_c = run_toggle_sequence(&producer_seed, size, steps, capture_step)?;

    let adapter = run_a.adapter.clone();
    let hardware = run_a.hardware;
    let adapter_info = run_a.adapter_info.clone();

    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        format!("{adapter}; hardware_accelerated={hardware}"),
    );

    // ---- recipe / capacity gate ----
    let recipe_ok = recipe.format_version == 1
        && recipe.particle_count == TARGET_PARTICLES
        && recipe.budget.particle_cap == TARGET_PARTICLES
        && recipe.budget.tier == ContinuumBudgetTier::Target100k60hz
        && recipe.trail_capacity == 8
        && recipe.ribbon.sections == 6
        && producer_seed.particle_count() == TARGET_PARTICLES as usize
        && producer_seed.seed_input().particles.len() == TARGET_PARTICLES as usize
        && producer_seed.seed_input().trail_ring.len() == TARGET_PARTICLES as usize * 8
        && recipe_matches_on_disk;
    checks.check(
        "recipe_is_validated_100k_ir_recipe",
        recipe_ok,
        format!(
            "schema={} format={} asset={} particle_count={} budget_cap={} tier={:?} trail_capacity={} ribbon_sections={} recipe_sha={} matches_on_disk={}",
            CONTINUUM_RECIPE_SCHEMA,
            recipe.format_version,
            recipe.asset_id,
            recipe.particle_count,
            recipe.budget.particle_cap,
            recipe.budget.tier,
            recipe.trail_capacity,
            recipe.ribbon.sections,
            &recipe_sha[..16],
            recipe_matches_on_disk
        ),
    );

    // ---- off frame: no particle runner exists while disabled ----
    checks.check(
        "off_frame_has_no_particle_runner",
        run_a.off_residency_before_enable.is_none()
            && run_a.off_compaction_before_enable.is_none()
            && run_a.off_out.particles_output.is_none(),
        format!(
            "before enabling: particle_residency_metrics={:?}, compaction_metrics={:?}, particles_output_present={}",
            run_a.off_residency_before_enable,
            run_a.off_compaction_before_enable,
            run_a.off_out.particles_output.is_some()
        ),
    );

    // ---- seed frame: runtime builder's particles Some reached step_resident once at 100k ----
    let seed_ok = run_a.seed_res_delta.particle_state_uploads == 1
        && run_a.seed_res_delta.trail_ring_uploads == 1
        && run_a.seed_res_delta.counter_resets == 1
        && run_a.seed_res_delta.resident_seeds == 1
        && run_a.seed_res_delta.resident_steps == 1
        && run_a.seed_res_delta.uniform_uploads == 1
        && run_a.seed_res_delta.particle_state_bytes_uploaded
            == u64::from(TARGET_PARTICLES) * 64;
    checks.check(
        "seed_frame_uploads_100k_state_once",
        seed_ok,
        format!(
            "seed frame tick {}: state_uploads={} bytes={} (expect {}×64={}) trail_uploads={} resets={} seeds={} steps={} uniform={} readback_staging_alloc_bytes={}",
            run_a.seed_tick,
            run_a.seed_res_delta.particle_state_uploads,
            run_a.seed_res_delta.particle_state_bytes_uploaded,
            TARGET_PARTICLES,
            u64::from(TARGET_PARTICLES) * 64,
            run_a.seed_res_delta.trail_ring_uploads,
            run_a.seed_res_delta.counter_resets,
            run_a.seed_res_delta.resident_seeds,
            run_a.seed_res_delta.resident_steps,
            run_a.seed_res_delta.uniform_uploads,
            run_a.seed_readback_alloc_delta.buffer_bytes_allocated
        ),
    );
    checks.check(
        "runtime_builder_sets_particles_some",
        run_a.seed_out.particles_output.is_some()
            && run_a.on_out.particles_output.is_some()
            && run_a.final_producer_stats.frames_emitted == steps as u64
            && run_a.final_producer_stats.last_frame_index == run_a.final_tick as u32,
        format!(
            "seed particles_output_present={} draw_calls {} -> {}; producer frames_emitted={} last_frame_index={} (final tick {}); path=PlayerRuntime::unified_scene_input -> particles: Some",
            run_a.seed_out.particles_output.is_some(),
            run_a.off_out.telemetry.draw_calls,
            run_a.seed_out.telemetry.draw_calls,
            run_a.final_producer_stats.frames_emitted,
            run_a.final_producer_stats.last_frame_index,
            run_a.final_tick
        ),
    );
    let draw_calls_ok = run_a.seed_out.telemetry.draw_calls
        == run_a.off_out.telemetry.draw_calls + 2
        && run_a.on_out.telemetry.draw_calls == run_a.off_out.telemetry.draw_calls + 2;
    checks.check(
        "two_indirect_particle_draw_calls",
        draw_calls_ok,
        format!(
            "draw_calls off={} seed={} on(step {})={}; triangles cpu telemetry off={} seed={} on={} (GPU-indirect particle triangles are not in the CPU telemetry)",
            run_a.off_out.telemetry.draw_calls,
            run_a.seed_out.telemetry.draw_calls,
            run_a.on_step,
            run_a.on_out.telemetry.draw_calls,
            run_a.off_out.telemetry.triangles,
            run_a.seed_out.telemetry.triangles,
            run_a.on_out.telemetry.triangles
        ),
    );

    // ---- steady frames: only the uniform block is uploaded; no state/trail/reset/seed ----
    let steady = &run_a.rows[1..];
    let steady_ok = steady.iter().all(|r| {
        r.res_delta.particle_state_uploads == 0
            && r.res_delta.trail_ring_uploads == 0
            && r.res_delta.counter_resets == 0
            && r.res_delta.resident_seeds == 0
            && r.res_delta.resident_steps == 1
            && r.res_delta.uniform_uploads == 1
            && r.res_delta.particle_state_bytes_uploaded == 0
    });
    checks.check(
        "steady_frames_no_state_upload_or_counter_reset",
        steady_ok,
        format!(
            "{} post-seed frames (steps 2..={steps}): particle_state_uploads=0, trail_ring_uploads=0, counter_resets=0, resident_seeds=0, uniform_uploads=1 each",
            steady.len()
        ),
    );
    let steady_alloc_ok = steady.iter().all(|r| {
        r.alloc_delta.buffers_created == 0
            && r.alloc_delta.textures_created == 0
            && r.alloc_delta.bind_groups_created == 0
            && r.alloc_delta.buffer_bytes_allocated == 0
            && r.readback_alloc_delta.buffers_created == 0
            && r.readback_alloc_delta.buffer_bytes_allocated == 0
    });
    checks.check(
        "steady_frames_zero_gpu_alloc",
        steady_alloc_ok,
        format!(
            "{} post-seed frames: buffers_created=0, textures_created=0, bind_groups_created=0, buffer_bytes_allocated=0 incl. verification readback (readback staging buffers were created on the seed step)",
            steady.len()
        ),
    );
    let steady_pipelines_ok = steady
        .first()
        .map(|first| steady.iter().all(|r| r.pipeline_counts == first.pipeline_counts))
        .unwrap_or(false);
    checks.check(
        "steady_frames_pipeline_counts_constant",
        steady_pipelines_ok,
        format!(
            "pipeline cache counts at seed {:?}; post-seed counts unchanged across {} frames",
            pipeline_counts(&run_a.seed_out),
            steady.len()
        ),
    );

    // ---- GPU compaction alive count ----
    let alive_series: Vec<u32> = run_a.rows.iter().map(|r| r.alive_count).collect();
    let alive_matches = run_a
        .rows
        .iter()
        .all(|r| r.alive_count == r.expected_alive_from_seed_lifetimes);
    checks.check(
        "gpu_compaction_alive_matches_seed_lifetime_predicate",
        alive_matches,
        format!(
            "every step's GPU compaction alive count equals the independent seed-lifetime predicate (e.g. step1 {} == {}, step{capture_step} {} == {}, step{steps} {} == {}); series {:?}",
            run_a.rows[0].alive_count,
            run_a.rows[0].expected_alive_from_seed_lifetimes,
            run_a.rows[capture_step - 1].alive_count,
            run_a.rows[capture_step - 1].expected_alive_from_seed_lifetimes,
            run_a.rows[steps - 1].alive_count,
            run_a.rows[steps - 1].expected_alive_from_seed_lifetimes,
            alive_series
        ),
    );
    let alive_evolves = run_a.rows[0].alive_count == TARGET_PARTICLES
        && run_a.rows.windows(2).all(|w| w[1].alive_count <= w[0].alive_count)
        && run_a.rows[steps - 1].alive_count < run_a.rows[0].alive_count;
    checks.check(
        "alive_starts_at_100k_and_gpu_compaction_decays_it",
        alive_evolves,
        format!(
            "step1 alive={} -> step{steps} alive={} (monotonic non-increasing); particle_slots={} at every step",
            run_a.rows[0].alive_count, run_a.rows[steps - 1].alive_count, run_a.rows[0].particle_slots
        ),
    );
    let args_ok = run_a.rows.iter().all(|r| {
        r.args_consistent
            && r.alive_indices_strictly_ascending_in_range
            && r.trail_indices_strictly_ascending_in_range
            && r.billboard_args == [r.alive_count * 6, 1, 0, 0]
            && r.ribbon_args == [r.trail_count * r.sections * 6, 1, 0, 0]
            && r.trail_count == r.alive_count
            && r.particle_slots == TARGET_PARTICLES
    });
    checks.check(
        "compaction_args_consistent_stable_and_trail_parity",
        args_ok,
        format!(
            "every step: args_consistent, alive/trail index lists strictly ascending in 0..{TARGET_PARTICLES}, billboard_args=[alive*6,1,0,0], ribbon_args=[trail*sections*6,1,0,0], trail_count==alive_count (all ember particles emit trails). step1 args {:?} / {:?} -> step{steps} args {:?} / {:?}",
            run_a.rows[0].billboard_args,
            run_a.rows[0].ribbon_args,
            run_a.rows[steps - 1].billboard_args,
            run_a.rows[steps - 1].ribbon_args
        ),
    );
    let comp_ok = run_a.rows.iter().all(|r| {
        r.comp_delta.alive_compaction_steps == 1
            && r.comp_delta.compaction_dispatches == 3
            && r.comp_delta.indirect_arg_cpu_uploads == 0
            && r.comp_delta.compaction_readbacks == 0
            && r.readback_comp_delta.alive_compaction_steps == 0
            && r.readback_comp_delta.compaction_dispatches == 0
            && r.readback_comp_delta.indirect_arg_cpu_uploads == 0
            && r.readback_comp_delta.compaction_readbacks == 1
    }) && run_a.final_compaction.alive_compaction_steps == steps as u64
        && run_a.final_compaction.compaction_dispatches == 3 * steps as u64
        && run_a.final_compaction.indirect_arg_cpu_uploads == 0
        && run_a.final_compaction.compaction_readbacks == steps as u64;
    checks.check(
        "compaction_three_dispatches_per_step_zero_arg_uploads",
        comp_ok,
        format!(
            "per step frame-path delta: alive_compaction_steps=1, compaction_dispatches=3, indirect_arg_cpu_uploads=0; separate harness verification-readback delta: readbacks=1; cumulative over {steps} steps: steps={} dispatches={} arg_uploads={} readbacks={}",
            run_a.final_compaction.alive_compaction_steps,
            run_a.final_compaction.compaction_dispatches,
            run_a.final_compaction.indirect_arg_cpu_uploads,
            run_a.final_compaction.compaction_readbacks
        ),
    );

    // ---- statefulness: on-frame digests move over the sequence ----
    let distinct = run_a
        .rows
        .iter()
        .map(|d| d.hdr_sha256.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    checks.check(
        "on_frames_progress_statefully",
        distinct >= 2
            && run_a.rows[0].hdr_sha256 != run_a.rows[steps - 1].hdr_sha256
            && run_a.rows[capture_step - 1].alive_count > 0,
        format!(
            "{steps} enabled frames produced {distinct} distinct HDR hashes (step1 {} -> step{steps} {}); capture step {capture_step} has {} alive",
            &run_a.rows[0].hdr_sha256[..16],
            &run_a.rows[steps - 1].hdr_sha256[..16],
            run_a.rows[capture_step - 1].alive_count
        ),
    );

    // ---- off control / determinism ----
    let off_control_matches = hdr_digest(control_off) == hdr_digest(&run_a.off_out)
        && rgba8_digest(control_off) == rgba8_digest(&run_a.off_out);
    checks.check(
        "off_control_matches_runtime_off",
        off_control_matches,
        format!(
            "twin disabled runtime at tick {} reproduces runtime off frame sha {}",
            run_a.off_tick,
            &hdr_digest(control_off)[..16]
        ),
    );

    // ---- aligned off/on pixel diff (same tick / frame index / temporal sequence length) ----
    let diff = diff_hdr(&control_aligned.hdr_rgba32f, &run_a.on_out.hdr_rgba32f);
    let on_hdr_sha = hdr_digest(&run_a.on_out);
    let off_hdr_sha = hdr_digest(control_aligned);
    checks.check(
        "effect_on_visible_pixel_delta",
        diff.changed_pixels > 0
            && on_hdr_sha != off_hdr_sha
            && diff.on_peak_channel > diff.off_peak_channel,
        format!(
            "aligned tick {} (capture step {}, alive {}): changed_pixels={} / {} mean|delta|={:.6} max|delta|={:.3} on_peak={:.3} off_peak={:.3}",
            run_a.on_tick,
            run_a.on_step,
            run_a.rows[capture_step - 1].alive_count,
            diff.changed_pixels,
            diff.total_pixels,
            diff.mean_abs_channel_delta,
            diff.max_abs_channel_delta,
            diff.on_peak_channel,
            diff.off_peak_channel
        ),
    );

    // ---- deterministic replay (fresh runtime + fresh producer, same sequence) ----
    let replay_per_step = run_c
        .rows
        .iter()
        .map(|r| &r.hdr_sha256)
        .eq(run_a.rows.iter().map(|r| &r.hdr_sha256));
    let replay_alive = run_c.rows.iter().map(|r| r.alive_count).eq(alive_series.iter().copied());
    let replay_ok = hdr_digest(&run_c.on_out) == on_hdr_sha
        && rgba8_digest(&run_c.on_out) == rgba8_digest(&run_a.on_out)
        && hdr_digest(&run_c.off_out) == hdr_digest(&run_a.off_out)
        && replay_per_step
        && replay_alive;
    checks.check(
        "deterministic_replay",
        replay_ok,
        format!(
            "fresh PlayerRuntime + fresh producer replay: off hdr match={}, per-step hdr match={}, alive series match={}, final on HDR/RGBA8 match={}",
            hdr_digest(&run_c.off_out) == hdr_digest(&run_a.off_out),
            replay_per_step,
            replay_alive,
            hdr_digest(&run_c.on_out) == on_hdr_sha
                && rgba8_digest(&run_c.on_out) == rgba8_digest(&run_a.on_out)
        ),
    );

    // ---- disabling must stop stepping ----
    let disable_ok = run_a.after_disable_residency == run_a.final_residency
        && run_a.final_producer_stats.frames_emitted == steps as u64
        && run_a.off_again_out.particles_output.is_none();
    checks.check(
        "disabled_frames_do_not_step_or_emit_particles",
        disable_ok,
        format!(
            "after disabling, 2 off frames: residency unchanged (resident_steps={} == {}), producer frames_emitted={} (== steps), particles_output_present={}",
            run_a.after_disable_residency.resident_steps,
            run_a.final_residency.resident_steps,
            run_a.final_producer_stats.frames_emitted,
            run_a.off_again_out.particles_output.is_some()
        ),
    );

    let off_again_matches_same_tick_control =
        hdr_digest(&run_a.off_again_out) == hdr_digest(control_final_off);
    checks.check(
        "effect_off_again_matches_same_tick_control",
        off_again_matches_same_tick_control,
        format!(
            "tick {} after disabling equals the never-enabled twin at the same tick (hdr {} == {})",
            run_a.off_again_tick,
            &hdr_digest(&run_a.off_again_out)[..16],
            &hdr_digest(control_final_off)[..16]
        ),
    );

    // ---- save captures ----
    let off_png = out_dir.join("capture-off.png");
    let seed_png = out_dir.join("capture-on-step01.png");
    let on_png = out_dir.join("capture-on.png");
    let off_control_png = out_dir.join("capture-off-control.png");
    let diff_png = out_dir.join("capture-on-minus-off.png");
    let final_png = out_dir.join("capture-on-final.png");
    save_png(&off_png, size, size, &run_a.off_out.rgba8)?;
    save_png(&seed_png, size, size, &run_a.seed_out.rgba8)?;
    save_png(&on_png, size, size, &run_a.on_out.rgba8)?;
    save_png(&off_control_png, size, size, &control_aligned.rgba8)?;
    save_diff_png(
        &diff_png,
        size,
        size,
        &control_aligned.hdr_rgba32f,
        &run_a.on_out.hdr_rgba32f,
    )?;
    save_png(&final_png, size, size, &run_a.final_out.rgba8)?;

    // ---- receipt ----
    let all_pass = checks.all_pass();
    let step_rows_json: Vec<Value> = run_a.rows.iter().map(StepRow::to_json).collect();
    let alive_checkpoints_json: Vec<Value> = run_a
        .rows
        .iter()
        .map(|r| {
            json!({
                "step": r.step,
                "frame_index": r.frame_index,
                "alive_count": r.alive_count,
                "trail_count": r.trail_count,
                "billboard_args": r.billboard_args,
                "ribbon_args": r.ribbon_args,
                "particle_slots": r.particle_slots,
                "sections": r.sections,
                "args_consistent": r.args_consistent,
                "expected_alive_from_seed_lifetimes": r.expected_alive_from_seed_lifetimes,
            })
        })
        .collect();

    let wall_stats = timing_summary(&run_a.wall_ms);
    let steady_wall: Vec<f64> = run_a.rows[1..].iter().map(|r| r.wall_ms).collect();
    let steady_wall_stats = timing_summary(&steady_wall);
    let seed_wall = run_a.rows[0].wall_ms;

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "Wave I G4i — 100k production runtime proof: PlayerRuntime -> ContinuumParticleProducer -> unified_scene_input -> cached UnifiedSceneRenderer -> AdvancedParticlesGpuRunner::step_resident",
        "status": if all_pass { "pass" } else { "fail" },
        "adapter": adapter,
        "adapter_info": adapter_info,
        "hardware_accelerated": hardware,
        "view": {
            "width": size,
            "height": size,
            "runtime_entrypoint": "PlayerRuntime::render_offscreen_unified_hdr",
            "frame_input_builder": "PlayerRuntime::unified_scene_input",
            "producer_owner": "PlayerRuntime.continuum_particles: Option<ContinuumParticleProducer>",
            "producer_module": "foreplay_player::continuum_producer",
            "scene": "IrScene: EffectStage(Node3D), FloorSlab(MeshInstance3D), Key(DirectionalLight3D), ProofCamera(Camera3D)",
            "camera": {"eye": [0.0, 0.55, 3.6], "target": [0.0, 0.2, 0.0], "fov_y_deg": 45.0},
            "clock": "PlayerRuntime::step_frame(1/60) before every render; config.frame_index = tick_count; config.time_seconds = tick_count / 60",
        },
        "recipe": {
            "id": producer_seed.recipe_id(),
            "asset_id": producer_seed.recipe().asset_id.clone(),
            "schema": CONTINUUM_RECIPE_SCHEMA,
            "format_version": producer_seed.recipe().format_version,
            "source_revision": producer_seed.recipe().source_revision.clone(),
            "owner": producer_seed.recipe().owner.clone(),
            "fallback": producer_seed.recipe().fallback,
            "capabilities": &producer_seed.recipe().capabilities,
            "seed": producer_seed.recipe().seed,
            "particle_count": producer_seed.particle_count(),
            "dt_seconds": producer_seed.recipe().dt_seconds,
            "trail_capacity": producer_seed.trail_capacity(),
            "ribbon_sections": producer_seed.recipe().ribbon.sections,
            "budget_tier": producer_seed.recipe().budget.tier,
            "budget_particle_cap": producer_seed.recipe().budget.particle_cap,
            "budget_target_frame_time_ms": producer_seed.recipe().budget.target_frame_time_ms,
            "sha256": recipe_sha,
            "source": "embedded: docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json",
            "ir_recipe_matches_on_disk": recipe_matches_on_disk,
            "derived_from": "ContinuumRecipe::ember() (160-particle spike)",
            "data_only_differences_from_ember_json_paths": recipe_differences,
            "note": "validated foreplay_ir::ContinuumRecipe v1 document (no schema fork); authored budget tier target_100k_60hz / cap 100000; shorter lifetime makes the 24-step window cross deaths; count/trail/ribbon/colour/forces otherwise ember",
        },
        "producer": {
            "type": "foreplay_player::continuum_producer::ContinuumParticleProducer",
            "attached_once_before_off_warmup": true,
            "default_disabled": true,
            "enabled_via": "PlayerRuntime::set_continuum_particle_effect_enabled(true)",
            "frame_emission_via": "PlayerRuntime::unified_scene_input -> ContinuumParticleProducer::frame_input(camera_pos, tick) -> UnifiedRenderFrameInput.particles = Some",
            "seed_sha256": producer_seed.seed_sha256(),
            "frames_emitted": run_a.final_producer_stats.frames_emitted,
            "last_frame_index": run_a.final_producer_stats.last_frame_index,
            "enabled_steps": steps,
            "render_radius_scale": producer_seed.render_radius_scale(),
            "render_radius_scale_note": "additive producer setter; renderer-only billboard multiplier (same 0.16 knob the standalone indirect-scale proof used). Not simulation state, does not change seed_sha256.",
            "seed_state_bytes": u64::from(TARGET_PARTICLES) * 64,
            "seed_trail_ring_bytes": u64::from(TARGET_PARTICLES) * 8 * 16,
        },
        "off": {
            "frame_index": run_a.off_tick,
            "hdr_sha256": hdr_digest(&run_a.off_out),
            "rgba8_sha256": rgba8_digest(&run_a.off_out),
            "draw_calls": run_a.off_out.telemetry.draw_calls,
            "triangles": run_a.off_out.telemetry.triangles,
            "particles_output_present": run_a.off_out.particles_output.is_some(),
            "particle_residency_metrics": Value::Null,
        },
        "seed": {
            "frame_index": run_a.seed_tick,
            "residency_delta": residency_json(run_a.seed_res_delta),
            "compaction_metrics_delta": compaction_metrics_json(run_a.seed_comp_delta),
            "gpu_alloc_delta": alloc_json(run_a.seed_alloc_delta),
            "verification_readback_gpu_alloc_delta": alloc_json(run_a.seed_readback_alloc_delta),
            "draw_calls": run_a.seed_out.telemetry.draw_calls,
            "triangles": run_a.seed_out.telemetry.triangles,
            "particles_output_present": run_a.seed_out.particles_output.is_some(),
            "alive_after_seed_step": run_a.rows[0].alive_count,
        },
        "on": {
            "frame_index": run_a.on_tick,
            "resident_step": run_a.on_step,
            "alive_count": run_a.rows[capture_step - 1].alive_count,
            "hdr_sha256": on_hdr_sha,
            "rgba8_sha256": rgba8_digest(&run_a.on_out),
            "draw_calls": run_a.on_out.telemetry.draw_calls,
            "triangles": run_a.on_out.telemetry.triangles,
            "particles_output_present": run_a.on_out.particles_output.is_some(),
        },
        "final": {
            "frame_index": run_a.final_tick,
            "resident_step": steps,
            "alive_count": run_a.rows[steps - 1].alive_count,
            "hdr_sha256": hdr_digest(&run_a.final_out),
            "rgba8_sha256": rgba8_digest(&run_a.final_out),
            "draw_calls": run_a.final_out.telemetry.draw_calls,
        },
        "alive_checkpoints": alive_checkpoints_json,
        "step_rows": step_rows_json,
        "final_residency": residency_json(run_a.final_residency),
        "final_compaction_metrics": compaction_metrics_json(run_a.final_compaction),
        "gpu_alloc_before_enable": alloc_json(run_a.alloc_before_enable),
        "enabled_window_gpu_alloc_delta": alloc_json(
            run_a.final_alloc_after_readbacks.delta_since(run_a.alloc_before_enable)
        ),
        "final_gpu_alloc_after_render": alloc_json(run_a.final_alloc_after_render),
        "final_gpu_alloc_after_verification_readbacks": alloc_json(run_a.final_alloc_after_readbacks),
        "after_disable_gpu_alloc": alloc_json(run_a.after_disable_alloc),
        "off_control": {
            "frame_index": run_a.on_tick,
            "hdr_sha256": off_hdr_sha,
            "rgba8_sha256": rgba8_digest(control_aligned),
            "draw_calls": control_aligned.telemetry.draw_calls,
            "triangles": control_aligned.telemetry.triangles,
            "matches_runtime_off": off_control_matches,
        },
        "pixel_diff": {
            "capture_step": run_a.on_step,
            "alive_at_capture": run_a.rows[capture_step - 1].alive_count,
            "changed_pixels": diff.changed_pixels,
            "total_pixels": diff.total_pixels,
            "mean_abs_channel_delta": diff.mean_abs_channel_delta,
            "max_abs_channel_delta": diff.max_abs_channel_delta,
            "on_peak_channel": diff.on_peak_channel,
            "off_peak_channel": diff.off_peak_channel,
            "attribution": "aligned same-tick off control runtime vs runtime with the Continuum producer enabled",
        },
        "deterministic_replay": {
            "on_hdr_matches": hdr_digest(&run_c.on_out) == on_hdr_sha,
            "on_rgba8_matches": rgba8_digest(&run_c.on_out) == rgba8_digest(&run_a.on_out),
            "off_hdr_matches": hdr_digest(&run_c.off_out) == hdr_digest(&run_a.off_out),
            "per_step_hdr_matches": replay_per_step,
            "alive_series_matches": replay_alive,
        },
        "off_again": {
            "frame_index": run_a.off_again_tick,
            "hdr_sha256": hdr_digest(&run_a.off_again_out),
            "rgba8_sha256": rgba8_digest(&run_a.off_again_out),
            "particles_output_present": run_a.off_again_out.particles_output.is_some(),
            "matches_same_tick_off_control": off_again_matches_same_tick_control,
        },
        "timing": {
            "wall_ms_per_render_frame_including_pixel_readback": run_a.wall_ms,
            "wall_summary_ms": wall_stats,
            "seed_frame_wall_ms": seed_wall,
            "steady_frames_wall_summary_ms": steady_wall_stats,
            "note": "CPU wall clock around PlayerRuntime::render_offscreen_unified_hdr (includes the frame's normal pixel readback and the per-frame producer frame_input seed clone). NOT a GPU sim / full-frame / 60 Hz claim.",
            "gpu_full_frame_timing": "NOT_MEASURED — no valid full-frame GPU timing is claimed (Wave E G4c encoder GPU timing NOT_MEASURED; Wave G/H timestamp-retry receipts found the Metal query values unreliable and are not used here)",
            "gpu_particle_compute_timing_for_this_path": "NOT_MEASURED — this runtime frame path calls the untimed step_resident; no timestamp query is recorded",
            "reference_only_indirect_scale_proof_gpu_compute": {
                "source": "docs/design/continuum-indirect-scale-v1/receipt.json (Wave E G4c, standalone runner, NOT this runtime path)",
                "config": "100000 particles, alive 90000 at step 1, trail_capacity 2, ribbon_sections 1, render_radius_scale 0.16, seed 20261221; 120 samples",
                "p50_gpu_particle_compute_ms": 0.665417,
                "p95_gpu_particle_compute_ms": 0.732458,
                "note": "GPU QueryType::Timestamp for the four particle compute stages only; not a full-frame or presentation claim; the strict 2 ms p95 target was not robust across three runs (0.80 / 2.26 / 0.73 ms) and this path's trail layout (8 / 6 sections) differs",
            },
            "dispatch_cpu_ms_note": "step part of step_rows is AdvancedParticleSimOutput::dispatch_ms — a CPU encode elapsed, not GPU time",
        },
        "captures": {
            "off_png": off_png.display().to_string(),
            "off_control_png": off_control_png.display().to_string(),
            "on_step01_png": seed_png.display().to_string(),
            "on_png": on_png.display().to_string(),
            "on_minus_off_png": diff_png.display().to_string(),
            "on_final_png": final_png.display().to_string(),
        },
        "checks": checks.to_json(),
        "not_claimed": [
            "valid full-frame GPU timing / presentation timing: NOT_MEASURED (no valid query in this path; the indirect-scale compute timings are a different standalone runner config)",
            "full C-02 closure / 60 Hz gate: this is a proof-level 100k runtime path with a harness CPU wall clock incl. readback, not a production frame budget",
            "editor/catalog/cook/registry/scene-node binding for the 100k recipe: none; attached/enabled through the public PlayerRuntime API",
            "forces: AdvancedParticleSimInput carries gravity+drag only; curl/bounce/fluid/SDF fields convert but the resident renderer path does not consume them",
            "spawn/burst channel and persistent sub-emitters: not exercised here; the recipe seeds once and steps in place",
            "windowed zero-copy path / editor viewport: shares unified_scene_input but is not captured here",
            "Tessera / nanite / ContinuumWorld / Tier 0-2: untouched",
            "the verification-only compaction readback is harness-only staging used after the per-step metrics snapshot; it is not part of the frame path",
        ],
    });
    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;

    write_manifest(
        &out_dir,
        &repo_root,
        &producer_seed,
        &recipe_sha,
        recipe_matches_on_disk,
        &checks,
        steps,
        size,
        capture_step,
    )?;

    println!("wrote {}", out_dir.join("receipt.json").display());
    println!("wrote {}", out_dir.join("manifest.json").display());
    println!(
        "alive series: step1 {} -> step{capture_step} {} -> final step{steps} {}",
        run_a.rows[0].alive_count,
        run_a.rows[capture_step - 1].alive_count,
        run_a.rows[steps - 1].alive_count
    );
    println!(
        "off->on aligned diff: changed_pixels={}/{} mean|delta|={:.5} max|delta|={:.3}",
        diff.changed_pixels,
        diff.total_pixels,
        diff.mean_abs_channel_delta,
        diff.max_abs_channel_delta
    );
    println!(
        "steady frames: {} with zero particle state upload; {} with zero gpu alloc",
        steady.len(),
        steady.len()
    );
    println!(
        "wall ms per render (incl readback): seed {:.2} steady p50 {:.2} p95 {:.2} max {:.2}",
        seed_wall,
        steady_wall_stats["p50_ms"].as_f64().unwrap_or(f64::NAN),
        steady_wall_stats["p95_ms"].as_f64().unwrap_or(f64::NAN),
        steady_wall_stats["max_ms"].as_f64().unwrap_or(f64::NAN),
    );
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    if !all_pass {
        return Err("one or more checks failed".into());
    }
    println!("PASS: continuum 100k production runtime path (PlayerRuntime::unified_scene_input -> step_resident)");
    Ok(())
}
