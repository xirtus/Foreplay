// SPDX-License-Identifier: MPL-2.0
//! Continuum cascade unified-renderer pixel proof — Wave K G4l.
//!
//! Wave H G4h proved the GPU-resident sub-emitter cascade (`gen0 -> gen1 -> gen2`) at the
//! particle-runner level only (no unified pixels). This proof puts the same cascade through the
//! **production unified path**:
//!
//! ```text
//! PlayerRuntime::attach_continuum_particle_effect(ContinuumParticleProducer)
//! PlayerRuntime::set_continuum_particle_effect_enabled(true)
//! PlayerRuntime::step_frame(1/60)
//! PlayerRuntime::render_offscreen_unified_hdr(256, 256)
//!   -> PlayerRuntime::unified_scene_input -> ContinuumParticleProducer::frame_input
//!        (seed carries SubEmitterConfig { max_generation: 2 } + reserved child ring)
//!   -> WgpuRenderDevice::render_scene_unified_hdr
//!        -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
//!             (debug_readback opt-in: step_resident_with_readback for generation tags/counters)
//! ```
//!
//! The tiny data-only recipe (`continuum.cascade_pixels.v1.json`, 6 generation-0 embers,
//! lifetime 0.04..0.24 s, no trails) plus a `spawn_count = 2`, 48-slot child ring seeds a
//! three-generation cascade. With the deterministic seed the death steps are 5, 7, 7, 9, 9, 14
//! (6 gen0) -> gen1 births at those steps -> gen2 births 5 steps later. Staged captures:
//!
//! * step 1   : 6 gen0 (parents), no children yet
//! * step 10  : 1 gen0 + 8 gen1 + 4 gen2 alive together (three-generation coexistence)
//! * step 23  : 0 gen0 + 0 gen1 + 4 gen2 alive (gen2-only frame)
//! * step 24  : all dead (gen2 deaths emit nothing: generation cap)
//!
//! The decisive pixel comparisons are against a **same-scene, same-tick `max_generation = 1`
//! control**:
//!
//! * step 10: the control has the exact same 1 gen0 + 8 gen1 (no gen2) => the HDR/RGBA pixel
//!   diff between cascade-on and control is caused by exactly the 4 gen2 particles.
//! * step 23: the control has 0 alive particles (gen1 died, no gen2 allowed) => cascade-on vs
//!   aligned never-enabled off-control pixel diff is the gen2-only frame.
//!
//! The proof records HDR (linear RGBA32F) and RGBA8 SHA-256 digests, pixel diffs, per-step
//! generation tag counts read back from the unified runner's particle storage, sub-emitter
//! counters, GPU compaction alive lists/indirect args, residency/spawn metrics and a
//! deterministic replay on a fresh runtime + fresh producer.
//!
//! `max_generation = 1` control and aligned off control prove the gen2 pixels come from the
//! cascade (not from regular spawns: `ParticleSpawnMetrics` are all zero and the producer's
//! frame input has empty `resident_spawns` / `resident_bursts`).
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_cascade_unified_pixels_proof -- \
//!       --out docs/design/continuum-cascade-unified-pixels-v1

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use foreplay_ir::{ContinuumRecipe, IrScene, IrValue, NodeId};
use foreplay_player::PlayerRuntime;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_player::runtime::create_ir_node;
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, ParticleCompactionMetrics,
    ParticleCompactionReadback, ParticleResidencyMetrics, ParticleSpawnMetrics, SubEmitterConfig,
    SubEmitterTrigger, step_advanced_particles_cpu,
};
use foreplay_render::{GpuAllocMetrics, UnifiedRenderFrameOutput};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.cascade-unified-pixels-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.cascade-unified-pixels-manifest/v1";
const RECIPE_PATH: &str =
    "docs/design/continuum-cascade-unified-pixels-v1/continuum.cascade_pixels.v1.json";
const RECIPE_JSON: &str = include_str!(
    "../../../../docs/design/continuum-cascade-unified-pixels-v1/continuum.cascade_pixels.v1.json"
);
const DEFAULT_SIZE: u32 = 256;
const DEFAULT_STEPS: usize = 24;
const DT_SECONDS: f32 = 1.0 / 60.0;

const PARENT_COUNT: u32 = 6;
const CHILD_POOL_OFFSET: u32 = 6;
const CHILD_POOL_LEN: u32 = 48;
const SPAWN_COUNT: u32 = 2;
const CASCADE_MAX_GENERATION: u32 = 2;
const CONTROL_MAX_GENERATION: u32 = 1;
/// Child lifetime in simulation steps (`4.5 * dt` => a child dies 5 steps after birth, the
/// step after its age reaches the lifetime).
const CHILD_LIFETIME_STEPS: f32 = 4.5;
const CHILD_RADIUS: f32 = 0.055;
const CHILD_COLOR: [f32; 3] = [0.18, 0.85, 0.35];
const INHERIT_VELOCITY: f32 = 0.35;
const SPEED_SPREAD: f32 = 2.0;
/// Total resident slot capacity: parents `[0..6)` + 48-slot shared child ring.
const RESIDENT_CAPACITY: u32 = CHILD_POOL_OFFSET + CHILD_POOL_LEN;

const USAGE: &str = "\
continuum_cascade_unified_pixels_proof — unified-renderer gen2 cascade pixel proof (Wave K G4l)

USAGE:
    continuum_cascade_unified_pixels_proof [--out <dir>] [--steps <n>] [--size <n>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json, manifest.json and PNG captures
                     (default: docs/design/continuum-cascade-unified-pixels-v1)
  --steps <n>        Enabled resident steps after the 3 off warm-up frames (default 24, min 24)
  --size <n>         Square capture size in pixels (default 256)
  --repo-root <dir>  Repository root for manifest source hashes (default: .)
";

// ------------------------------------------------------------------------------------------
// Proof scene (same scene shape as the 100k/160-particle runtime proofs)
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

fn proof_scene() -> IrScene {
    let mut scene = IrScene::new("ContinuumCascadeUnifiedPixelsProof");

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
// Hashing / comparison helpers
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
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

fn spawn_metrics_json(m: ParticleSpawnMetrics) -> Value {
    json!({
        "spawn_requests": m.spawn_requests,
        "spawn_slots_appended": m.spawn_slots_appended,
        "append_state_uploads": m.append_state_uploads,
        "append_state_bytes_uploaded": m.append_state_bytes_uploaded,
        "append_trail_uploads": m.append_trail_uploads,
        "append_trail_bytes_uploaded": m.append_trail_bytes_uploaded,
        "burst_descriptor_uploads": m.burst_descriptor_uploads,
        "burst_descriptor_bytes_uploaded": m.burst_descriptor_bytes_uploaded,
        "burst_dispatches": m.burst_dispatches,
        "spawn_rejections": m.spawn_rejections,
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

#[derive(Clone, Copy, Default)]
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

fn diff_json(d: &PixelDiff) -> Value {
    json!({
        "changed_pixels": d.changed_pixels,
        "total_pixels": d.total_pixels,
        "changed_fraction": d.changed_pixels as f64 / d.total_pixels.max(1) as f64,
        "mean_abs_channel_delta": d.mean_abs_channel_delta,
        "max_abs_channel_delta": d.max_abs_channel_delta,
        "on_peak_channel": d.on_peak_channel,
        "off_peak_channel": d.off_peak_channel,
    })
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
            let keys: std::collections::BTreeSet<&str> =
                ma.keys().chain(mb.keys()).map(String::as_str).collect();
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
        json!(self
            .entries
            .iter()
            .map(|(name, ok, detail)| json!({"name": name, "pass": ok, "detail": detail}))
            .collect::<Vec<_>>())
    }
}

// ------------------------------------------------------------------------------------------
// Cascade configuration + generation tags
// ------------------------------------------------------------------------------------------

fn cascade_config(recipe: &ContinuumRecipe, max_generation: u32) -> SubEmitterConfig {
    SubEmitterConfig {
        trigger: SubEmitterTrigger::OnDeath,
        spawn_count: SPAWN_COUNT,
        inherit_velocity: INHERIT_VELOCITY,
        speed_spread: SPEED_SPREAD,
        child_lifetime: CHILD_LIFETIME_STEPS * recipe.dt_seconds,
        child_radius: CHILD_RADIUS,
        child_color: CHILD_COLOR,
        child_pool_offset: CHILD_POOL_OFFSET,
        child_pool_len: CHILD_POOL_LEN,
        max_generation,
    }
}

/// Alive-by-generation counts read from the particle state (the GPU `state_meta[0]` tag high
/// 24 bits, exposed by `AdvancedGpuParticle::generation()`). Returns `[gen0, gen1, gen2]` plus
/// any alive particle whose generation is outside that range.
fn generation_counts(particles: &[AdvancedGpuParticle]) -> ([u32; 3], u32) {
    let mut counts = [0u32; 3];
    let mut other = 0u32;
    for p in particles {
        if !p.is_alive() {
            continue;
        }
        let g = p.generation();
        if (g as usize) < counts.len() {
            counts[g as usize] += 1;
        } else {
            other += 1;
        }
    }
    (counts, other)
}

fn is_strictly_ascending_in_range(indices: &[u32], slots: u32) -> bool {
    indices.windows(2).all(|w| w[0] < w[1]) && indices.iter().all(|&i| i < slots)
}

// ------------------------------------------------------------------------------------------
// One unified runtime sequence (off warm-up -> enabled steps -> disabled)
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
    generation_alive: [u32; 3],
    other_generation_alive: u32,
    alive_state: u32,
    alive_compaction: u32,
    generation_alive_from_compaction: [u32; 3],
    alive_indices_consistent: bool,
    alive_indices_strictly_ascending_in_range: bool,
    particle_slots: u32,
    sections: u32,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    args_consistent: bool,
    queued_spawn_events: u32,
    spawned_children: u32,
    parent_collisions: u32,
    parent_deaths: u32,
    overflow_children: u32,
    next_child_cursor: u32,
    res_delta: ParticleResidencyMetrics,
    comp_delta: ParticleCompactionMetrics,
    alloc_delta: GpuAllocMetrics,
    dispatch_cpu_ms: f64,
    wall_ms: f64,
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
            "generation_alive": self.generation_alive,
            "other_generation_alive": self.other_generation_alive,
            "alive_state": self.alive_state,
            "alive_compaction": self.alive_compaction,
            "generation_alive_from_compaction": self.generation_alive_from_compaction,
            "alive_indices_consistent": self.alive_indices_consistent,
            "alive_indices_strictly_ascending_in_range": self.alive_indices_strictly_ascending_in_range,
            "compaction_readback": {
                "particle_slots": self.particle_slots,
                "sections": self.sections,
                "billboard_args": self.billboard_args,
                "ribbon_args": self.ribbon_args,
                "args_consistent": self.args_consistent,
            },
            "sub_emitter_counters": {
                "queued_spawn_events": self.queued_spawn_events,
                "spawned_children": self.spawned_children,
                "parent_collisions": self.parent_collisions,
                "parent_deaths": self.parent_deaths,
                "overflow_children": self.overflow_children,
                "next_child_cursor": self.next_child_cursor,
            },
            "residency_delta": residency_json(self.res_delta),
            "compaction_metrics_delta": compaction_metrics_json(self.comp_delta),
            "gpu_alloc_delta": alloc_json(self.alloc_delta),
            "particle_step_encode_cpu_ms": self.dispatch_cpu_ms,
            "wall_ms_render_including_pixel_readback": self.wall_ms,
        })
    }
}

struct Sequence {
    adapter: String,
    hardware: bool,
    adapter_info: Option<Value>,
    off_out: UnifiedRenderFrameOutput,
    off_tick: u64,
    off_again_out: UnifiedRenderFrameOutput,
    off_again_tick: u64,
    rows: Vec<StepRow>,
    outputs: Vec<UnifiedRenderFrameOutput>,
    total_frames: usize,
    final_residency: ParticleResidencyMetrics,
    final_compaction: ParticleCompactionMetrics,
    final_spawn: ParticleSpawnMetrics,
    final_alloc: GpuAllocMetrics,
    after_disable_residency: ParticleResidencyMetrics,
    frames_emitted: u64,
    last_frame_index: u32,
    wall_ms: Vec<f64>,
}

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

type MetricsSnapshot = (
    GpuAllocMetrics,
    Option<ParticleResidencyMetrics>,
    Option<ParticleCompactionMetrics>,
    Option<ParticleSpawnMetrics>,
);

fn snapshot_metrics(rt: &mut PlayerRuntime) -> MetricsSnapshot {
    let renderer = rt.render_device.unified_renderer_mut();
    (
        renderer.gpu_alloc_metrics(),
        renderer.particle_residency_metrics(),
        renderer.particle_compaction_metrics(),
        renderer.particle_spawn_metrics(),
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

fn run_sequence(
    producer_template: &ContinuumParticleProducer,
    size: u32,
    steps: usize,
) -> Result<Sequence, Box<dyn Error>> {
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

    // ---- effect off: 3 warm-up frames, capture the off baseline at the last one ----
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
    let (alloc_before_enable, _, _, _) = snapshot_metrics(&mut rt);

    // ---- enable: unified_scene_input now sets particles: Some(...) every frame ----
    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("no Continuum producer attached".into());
    }

    let mut prev_alloc = alloc_before_enable;
    let mut prev_res = ParticleResidencyMetrics::default();
    let mut prev_comp = ParticleCompactionMetrics::default();
    let mut rows = Vec::with_capacity(steps);
    let mut outputs = Vec::with_capacity(steps);
    let mut final_res = ParticleResidencyMetrics::default();
    let mut final_comp = ParticleCompactionMetrics::default();
    let mut final_spawn = ParticleSpawnMetrics::default();
    let mut final_alloc = GpuAllocMetrics::default();

    for step in 1..=steps {
        let (out, wall, tick) = tick_and_render(&mut rt, size)?;
        wall_ms.push(wall);
        let (alloc_after_render, res_now, comp_now, spawn_now) = snapshot_metrics(&mut rt);
        let res = res_now.ok_or("particle runner missing after an enabled frame")?;
        let comp = comp_now.ok_or("particle compaction metrics missing after enabled frame")?;
        let res_delta = residency_delta(res, prev_res);
        let comp_delta = compaction_delta(comp, prev_comp);
        let alloc_delta = alloc_after_render.delta_since(prev_alloc);

        let pout = out
            .particles_output
            .as_ref()
            .ok_or("debug_readback should make particles_output present on an enabled frame")?;
        let (generation_alive, other_generation_alive) = generation_counts(&pout.particles);
        let alive_state = generation_alive.iter().sum::<u32>() + other_generation_alive;

        // Harness-only GPU alive list + indirect-args readback (after the metrics snapshot).
        let rb = read_compaction(&mut rt)?;
        let (alloc_after_readback, _, comp_after_readback, spawn_after_readback) =
            snapshot_metrics(&mut rt);

        let mut generation_from_compaction = [0u32; 3];
        let mut alive_indices_consistent = true;
        for &idx in &rb.alive_indices {
            match pout.particles.get(idx as usize) {
                Some(p) if p.is_alive() => {
                    let g = p.generation();
                    if (g as usize) < generation_from_compaction.len() {
                        generation_from_compaction[g as usize] += 1;
                    } else {
                        alive_indices_consistent = false;
                    }
                }
                _ => alive_indices_consistent = false,
            }
        }
        alive_indices_consistent &= generation_from_compaction == generation_alive
            && rb.alive_count() == alive_state
            && other_generation_alive == 0;

        rows.push(StepRow {
            step,
            frame_index: tick,
            hdr_sha256: hdr_digest(&out),
            rgba8_sha256: rgba8_digest(&out),
            draw_calls: out.telemetry.draw_calls,
            triangles: out.telemetry.triangles,
            particles_output_present: out.particles_output.is_some(),
            generation_alive,
            other_generation_alive,
            alive_state,
            alive_compaction: rb.alive_count(),
            generation_alive_from_compaction: generation_from_compaction,
            alive_indices_consistent,
            alive_indices_strictly_ascending_in_range: is_strictly_ascending_in_range(
                &rb.alive_indices,
                rb.particle_slots,
            ),
            particle_slots: rb.particle_slots,
            sections: rb.sections,
            billboard_args: rb.billboard_args,
            ribbon_args: rb.ribbon_args,
            args_consistent: rb.args_consistent(),
            queued_spawn_events: pout.queued_spawn_events,
            spawned_children: pout.spawned_children,
            parent_collisions: pout.parent_collisions,
            parent_deaths: pout.parent_deaths,
            overflow_children: pout.overflow_children,
            next_child_cursor: pout.next_child_cursor,
            res_delta,
            comp_delta,
            alloc_delta,
            dispatch_cpu_ms: pout.dispatch_ms,
            wall_ms: wall,
        });
        outputs.push(out);

        if step == steps {
            final_res = res;
            final_comp = comp_after_readback.unwrap_or(comp);
            final_spawn = spawn_after_readback.or(spawn_now).unwrap_or_default();
            final_alloc = alloc_after_readback;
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
    let (_, after_disable_residency_now, _, _) = snapshot_metrics(&mut rt);
    let after_disable_residency =
        after_disable_residency_now.ok_or("particle runner vanished after disabling")?;
    let stats = rt
        .continuum_particle_effect()
        .ok_or("producer was detached")?
        .stats();

    Ok(Sequence {
        adapter,
        hardware,
        adapter_info,
        off_out,
        off_tick,
        off_again_out: off_again_out.ok_or("no off-again capture")?,
        off_again_tick,
        rows,
        outputs,
        total_frames: 3 + steps + 2,
        final_residency: final_res,
        final_compaction: final_comp,
        final_spawn,
        final_alloc,
        after_disable_residency,
        frames_emitted: stats.frames_emitted,
        last_frame_index: stats.last_frame_index,
        wall_ms,
    })
}

/// Never-enabled twin: the producer is attached but disabled for the whole sequence, giving an
/// aligned same-tick off baseline (same scene, same frame indices, same temporal history).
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
// CPU oracle per-step generation counts
// ------------------------------------------------------------------------------------------

struct OracleRow {
    generation_alive: [u32; 3],
    queued_spawn_events: u32,
    spawned_children: u32,
    overflow_children: u32,
    next_child_cursor: u32,
}

/// Run the stateless CPU oracle on the same cascade config for the same number of steps.
///
/// The CPU oracle sizes its slot array from `input.particles.len()`, so the reserved child ring
/// must be materialised as dead tail slots first. `child_cursor` is carried forward like the
/// GPU's persistent counter.
fn oracle_rows(
    producer: &ContinuumParticleProducer,
    steps: usize,
) -> Result<Vec<OracleRow>, Box<dyn Error>> {
    let mut input: AdvancedParticleSimInput = producer.seed_input().clone();
    let capacity = RESIDENT_CAPACITY as usize;
    if input.particles.len() > capacity {
        return Err("seed has more particles than the resident capacity".into());
    }
    input
        .particles
        .resize(capacity, AdvancedGpuParticle::dead());
    input.child_cursor = 0;
    let mut rows = Vec::with_capacity(steps);
    for _ in 0..steps {
        let out = step_advanced_particles_cpu(&input);
        let (generation_alive, other) = generation_counts(&out.particles);
        if other != 0 {
            return Err("CPU oracle produced an out-of-range generation".into());
        }
        rows.push(OracleRow {
            generation_alive,
            queued_spawn_events: out.queued_spawn_events,
            spawned_children: out.spawned_children,
            overflow_children: out.overflow_children,
            next_child_cursor: out.next_child_cursor,
        });
        input.particles = out.particles;
        input.trail_ring = out.trail_ring;
        input.child_cursor = out.next_child_cursor;
    }
    Ok(rows)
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
                String::from_utf8(o.stdout).ok().map(|s| s.trim().to_string())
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
    recipe_sha: &str,
    checks: &Checks,
    steps: usize,
    size: u32,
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
        "crates/foreplay-player/src/bin/continuum_cascade_unified_pixels_proof.rs",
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

    let recipe_path = repo_root.join(RECIPE_PATH);
    let recipe_on_disk = if recipe_path.is_file() {
        let (bytes, sha) = hash_file(&recipe_path)?;
        json!({"path": RECIPE_PATH, "bytes": bytes, "sha256": sha})
    } else {
        json!({"path": RECIPE_PATH, "missing": true})
    };

    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "slice": "Wave K G4l — unified-renderer pixel capture of cascade-generated gen2 particles",
        "board": "docs/design/continuum-tessera-closure-board.md (Wave K G4l)",
        "base_commit": git_head(repo_root),
        "generated_by": "cargo run -p foreplay-player --bin continuum_cascade_unified_pixels_proof -- --out docs/design/continuum-cascade-unified-pixels-v1",
        "parameters": {"steps": steps, "size": size},
        "recipe_sha256": recipe_sha,
        "checks_total": checks.entries.len(),
        "checks_passed": checks.passed(),
        "evidence_files": evidence,
        "source_files": source,
        "recipe_file": recipe_on_disk,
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

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let mut out_dir = PathBuf::from("docs/design/continuum-cascade-unified-pixels-v1");
    let mut repo_root = PathBuf::from(".");
    let mut size = DEFAULT_SIZE;
    let mut steps = DEFAULT_STEPS;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().ok_or("--out needs a value")?),
            "--steps" => steps = args.next().ok_or("--steps needs a value")?.parse()?,
            "--size" => size = args.next().ok_or("--size needs a value")?.parse()?,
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
    if steps < 24 {
        return Err("--steps must be at least 24 (three-generation cascade window)".into());
    }
    if size < 32 {
        return Err("--size must be at least 32".into());
    }
    fs::create_dir_all(&out_dir)?;

    // ---- the data-only cascade recipe and the production producer built from it ----
    let recipe =
        ContinuumRecipe::from_json(RECIPE_JSON).map_err(|e| format!("cascade IR recipe: {e}"))?;
    let recipe_sha = sha256_hex(RECIPE_JSON.as_bytes());
    let recipe_matches_on_disk = fs::read(repo_root.join(RECIPE_PATH))
        .map(|b| sha256_hex(&b) == recipe_sha)
        .unwrap_or(false);

    let mut cascade_seed = ContinuumParticleProducer::from_json_str(RECIPE_JSON)
        .map_err(|e| format!("cascade producer: {e}"))?;
    let seed_sha_before_sub_emitter = cascade_seed.seed_sha256().to_string();
    let recipe_sha_before_sub_emitter = cascade_seed.recipe_sha256().to_string();
    let cascade_cfg = cascade_config(&recipe, CASCADE_MAX_GENERATION);
    cascade_seed
        .set_sub_emitter(Some(cascade_cfg))
        .map_err(|e| format!("cascade sub-emitter config: {e}"))?;
    cascade_seed.set_debug_readback_enabled(true);

    let mut control_seed = cascade_seed.clone();
    control_seed
        .set_sub_emitter(Some(cascade_config(&recipe, CONTROL_MAX_GENERATION)))
        .map_err(|e| format!("max_generation=1 control sub-emitter config: {e}"))?;

    println!(
        "recipe: {} schema={} count={} lifetime={:?} trail_cap={} emit_trail={} ir_sha={}",
        cascade_seed.recipe_id(),
        foreplay_ir::CONTINUUM_RECIPE_SCHEMA,
        cascade_seed.particle_count(),
        cascade_seed.recipe().emitter.lifetime_s,
        cascade_seed.trail_capacity(),
        cascade_seed.recipe().emitter.emit_trail,
        &recipe_sha[..12]
    );
    println!(
        "cascade: pool_offset={} pool_len={} spawn_count={} max_generation={} capacity={} child_lifetime={:.6}",
        CHILD_POOL_OFFSET,
        CHILD_POOL_LEN,
        SPAWN_COUNT,
        CASCADE_MAX_GENERATION,
        RESIDENT_CAPACITY,
        cascade_cfg.child_lifetime
    );

    // ---- GPU runs: cascade on, max_generation=1 control, cascade replay ----
    let run_cascade = run_sequence(&cascade_seed, size, steps)?;
    let run_control = run_sequence(&control_seed, size, steps)?;
    let total_frames = run_cascade.total_frames;
    let capture_ticks: Vec<usize> = std::iter::once(3usize)
        .chain(run_cascade.rows.iter().map(|r| r.frame_index as usize))
        .chain(std::iter::once(total_frames))
        .collect();
    let off_control = run_off_control(&cascade_seed, size, total_frames, &capture_ticks)?;
    let run_replay = run_sequence(&cascade_seed, size, steps)?;

    let adapter = run_cascade.adapter.clone();
    let hardware = run_cascade.hardware;
    let adapter_info = run_cascade.adapter_info.clone();

    // ---- locate the three-generation stages from the measured generation tags ----
    let rows = &run_cascade.rows;
    let parents_step = rows
        .iter()
        .find(|r| r.generation_alive[0] > 0 && r.generation_alive[1] == 0 && r.generation_alive[2] == 0)
        .map(|r| r.step)
        .ok_or("no parents-only stage found")?;
    let coexist_step = rows
        .iter()
        .find(|r| r.generation_alive.iter().all(|&n| n > 0))
        .map(|r| r.step)
        .ok_or("no gen0+gen1+gen2 coexistence stage found")?;
    let gen2_only_step = rows
        .iter()
        .rev()
        .find(|r| {
            r.generation_alive[0] == 0
                && r.generation_alive[1] == 0
                && r.generation_alive[2] > 0
        })
        .map(|r| r.step)
        .ok_or("no gen2-only stage found")?;
    let exhausted_step = rows
        .iter()
        .find(|r| {
            r.step > gen2_only_step
                && r.generation_alive.iter().all(|&n| n == 0)
                && r.other_generation_alive == 0
        })
        .map(|r| r.step)
        .ok_or("no exhausted stage after gen2-only found")?;

    let c_parents = &run_cascade.rows[parents_step - 1];
    let c_coexist = &run_cascade.rows[coexist_step - 1];
    let c_gen2 = &run_cascade.rows[gen2_only_step - 1];
    let c_exhausted = &run_cascade.rows[exhausted_step - 1];
    let k_coexist = &run_control.rows[coexist_step - 1];
    let k_gen2 = &run_control.rows[gen2_only_step - 1];
    let k_parents = &run_control.rows[parents_step - 1];

    let out_cascade_parents = &run_cascade.outputs[parents_step - 1];
    let out_cascade_coexist = &run_cascade.outputs[coexist_step - 1];
    let out_cascade_gen2 = &run_cascade.outputs[gen2_only_step - 1];
    let out_cascade_exhausted = &run_cascade.outputs[exhausted_step - 1];
    let out_control_parents = &run_control.outputs[parents_step - 1];
    let out_control_coexist = &run_control.outputs[coexist_step - 1];
    let out_control_gen2 = &run_control.outputs[gen2_only_step - 1];

    let tick_to_index: std::collections::BTreeMap<usize, usize> = capture_ticks
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i))
        .collect();
    let off_at = |tick: u64| -> &UnifiedRenderFrameOutput {
        &off_control[*tick_to_index.get(&(tick as usize)).expect("captured off tick")]
    };
    let off_coexist = off_at(c_coexist.frame_index);
    let off_gen2 = off_at(c_gen2.frame_index);
    let off_final = off_at(total_frames as u64);
    let off_initial = off_at(run_cascade.off_tick);

    let diff_coexist_vs_control =
        diff_hdr(&out_control_coexist.hdr_rgba32f, &out_cascade_coexist.hdr_rgba32f);
    let diff_gen2_vs_off = diff_hdr(&off_gen2.hdr_rgba32f, &out_cascade_gen2.hdr_rgba32f);
    let diff_control_gen2_vs_off =
        diff_hdr(&off_gen2.hdr_rgba32f, &out_control_gen2.hdr_rgba32f);
    let diff_parents_vs_control = diff_hdr(
        &out_control_parents.hdr_rgba32f,
        &out_cascade_parents.hdr_rgba32f,
    );
    let diff_coexist_vs_off = diff_hdr(&off_coexist.hdr_rgba32f, &out_cascade_coexist.hdr_rgba32f);

    // ---- CPU oracle: per-step generation counts / child counters ----
    let oracle = oracle_rows(&cascade_seed, steps)?;
    let oracle_match = oracle.iter().enumerate().all(|(i, o)| {
        let r = &run_cascade.rows[i];
        o.generation_alive == r.generation_alive
            && o.queued_spawn_events == r.queued_spawn_events
            && o.spawned_children == r.spawned_children
            && o.overflow_children == r.overflow_children
            && o.next_child_cursor == r.next_child_cursor
    });

    // ---- derived summaries ----
    let sum_queued: u64 = rows.iter().map(|r| r.queued_spawn_events as u64).sum();
    let sum_children: u64 = rows.iter().map(|r| r.spawned_children as u64).sum();
    let sum_overflow: u64 = rows.iter().map(|r| r.overflow_children as u64).sum();
    let sum_parent_deaths: u64 = rows.iter().map(|r| r.parent_deaths as u64).sum();
    let cursor_final = rows.last().map(|r| r.next_child_cursor).unwrap_or(0);
    let seed_row = &run_cascade.rows[0];
    let post_seed_rows = &run_cascade.rows[1..];
    let post_seed_no_uploads = post_seed_rows.iter().all(|r| {
        r.res_delta.particle_state_uploads == 0
            && r.res_delta.particle_state_bytes_uploaded == 0
            && r.res_delta.trail_ring_uploads == 0
            && r.res_delta.counter_resets == 0
            && r.res_delta.resident_seeds == 0
            && r.res_delta.uniform_uploads == 1
            && r.res_delta.resident_steps == 1
    });
    let all_alive_indices_consistent = rows
        .iter()
        .all(|r| r.alive_indices_consistent && r.alive_indices_strictly_ascending_in_range);
    let all_args_consistent = rows.iter().all(|r| r.args_consistent);
    let gen2_series_matches_control = rows
        .iter()
        .zip(run_control.rows.iter())
        .all(|(c, k)| c.generation_alive[0] == k.generation_alive[0] && c.generation_alive[1] == k.generation_alive[1] && k.generation_alive[2] == 0);
    let replay_per_step = run_replay
        .rows
        .iter()
        .zip(rows.iter())
        .all(|(a, b)| a.hdr_sha256 == b.hdr_sha256 && a.rgba8_sha256 == b.rgba8_sha256);
    let replay_generations = run_replay
        .rows
        .iter()
        .zip(rows.iter())
        .all(|(a, b)| a.generation_alive == b.generation_alive && a.next_child_cursor == b.next_child_cursor);
    let replay_off = hdr_digest(&run_replay.off_out) == hdr_digest(&run_cascade.off_out);
    let replay_ok = replay_per_step && replay_generations && replay_off;
    let replay_counters = run_replay.rows.iter().zip(rows.iter()).all(|(a, b)| {
        a.queued_spawn_events == b.queued_spawn_events
            && a.spawned_children == b.spawned_children
            && a.next_child_cursor == b.next_child_cursor
    });
    let off_control_initial =
        hdr_digest(off_initial) == hdr_digest(&run_cascade.off_out)
            && rgba8_digest(off_initial) == rgba8_digest(&run_cascade.off_out);
    let off_again_ok = hdr_digest(&run_cascade.off_again_out) == hdr_digest(off_final)
        && run_cascade.after_disable_residency == run_cascade.final_residency
        && run_cascade.frames_emitted == steps as u64
        && run_cascade.off_again_out.particles_output.is_none();
    let spawn_is_zero = run_cascade.final_spawn.spawn_requests == 0
        && run_cascade.final_spawn.spawn_slots_appended == 0
        && run_cascade.final_spawn.burst_dispatches == 0
        && run_cascade.final_spawn.burst_descriptor_uploads == 0
        && run_cascade.final_spawn.spawn_rejections == 0
        && run_control.final_spawn.spawn_requests == 0;
    let cascade_config_carried = cascade_seed.sub_emitter() == Some(cascade_cfg)
        && cascade_seed.resident_capacity() == RESIDENT_CAPACITY
        && cascade_seed.seed_input().resident_spawns.is_empty()
        && cascade_seed.seed_input().resident_bursts.is_empty()
        && cascade_seed.seed_input().resident_capacity == RESIDENT_CAPACITY
        && cascade_seed.seed_input().sub_emitter == Some(cascade_cfg)
        && cascade_seed.seed_sha256() == seed_sha_before_sub_emitter
        && cascade_seed.recipe_sha256() == recipe_sha_before_sub_emitter;
    let recipe_ok = recipe.format_version == 1
        && recipe.asset_id == "continuum.cascade_pixels.v1"
        && recipe.particle_count == PARENT_COUNT
        && recipe.budget.particle_cap == RESIDENT_CAPACITY
        && recipe.trail_capacity == 2
        && !recipe.emitter.emit_trail
        && recipe_matches_on_disk;

    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        format!("{adapter}; hardware_accelerated={hardware}"),
    );
    checks.check(
        "recipe_is_the_validated_cascade_recipe",
        recipe_ok,
        format!(
            "asset={} count={} budget_cap={} trail_capacity={} emit_trail={} ir_sha={} matches_on_disk={}",
            recipe.asset_id,
            recipe.particle_count,
            recipe.budget.particle_cap,
            recipe.trail_capacity,
            recipe.emitter.emit_trail,
            &recipe_sha[..16],
            recipe_matches_on_disk
        ),
    );
    checks.check(
        "producer_seed_identity_and_cascade_config",
        cascade_config_carried,
        format!(
            "seed_sha256 unchanged by set_sub_emitter={} recipe_sha unchanged={} sub_emitter max_generation={} spawn_count={} pool=[{}..{}) resident_capacity={} resident_spawns/bursts empty",
            cascade_seed.seed_sha256() == seed_sha_before_sub_emitter,
            cascade_seed.recipe_sha256() == recipe_sha_before_sub_emitter,
            cascade_cfg.max_generation,
            cascade_cfg.spawn_count,
            cascade_cfg.child_pool_offset,
            cascade_cfg.child_pool_offset + cascade_cfg.child_pool_len,
            cascade_seed.resident_capacity()
        ),
    );
    checks.check(
        "seed_frame_uploads_cascade_layout_once",
        seed_row.res_delta.particle_state_uploads == 1
            && seed_row.res_delta.resident_seeds == 1
            && seed_row.res_delta.counter_resets == 1
            && seed_row.res_delta.trail_ring_uploads == 1
            && seed_row.res_delta.particle_state_bytes_uploaded == u64::from(RESIDENT_CAPACITY) * 64,
        format!(
            "step 1 delta: state_uploads={} state_bytes={} (capacity {} x 64) trail_uploads={} counter_resets={} resident_seeds={}",
            seed_row.res_delta.particle_state_uploads,
            seed_row.res_delta.particle_state_bytes_uploaded,
            RESIDENT_CAPACITY,
            seed_row.res_delta.trail_ring_uploads,
            seed_row.res_delta.counter_resets,
            seed_row.res_delta.resident_seeds
        ),
    );
    checks.check(
        "resident_steps_after_seed_upload_no_state",
        post_seed_no_uploads,
        format!(
            "steps 2..{steps}: state_uploads=0 trail_uploads=0 counter_resets=0 resident_seeds=0; uniform_uploads=1 resident_steps=1 per step"
        ),
    );
    checks.check(
        "spawn_channel_unused_children_are_sub_emitter_only",
        spawn_is_zero
            && sum_children == 36
            && cursor_final == 36
            && sum_overflow == 0
            && sum_queued == 18
            // Cascade mode's `parent_deaths` counts every death inside the widened emitter
            // window (gen0 + gen1 + gen2): 6 + 12 + 24 = 42. The 18 queued events are the
            // gen0 + gen1 deaths that pass the generation gate.
            && sum_parent_deaths == u64::from(PARENT_COUNT) + sum_children,
        format!(
            "spawn_requests={} spawn_slots_appended={} burst_dispatches={}; sum(queued_events)={} sum(spawned_children)={} final_cursor={} overflow={} sum(parent_deaths)={}; producer frame input resident_spawns={} resident_bursts={}",
            run_cascade.final_spawn.spawn_requests,
            run_cascade.final_spawn.spawn_slots_appended,
            run_cascade.final_spawn.burst_dispatches,
            sum_queued,
            sum_children,
            cursor_final,
            sum_overflow,
            sum_parent_deaths,
            cascade_seed.seed_input().resident_spawns.len(),
            cascade_seed.seed_input().resident_bursts.len()
        ),
    );
    checks.check(
        "cascade_generation_series_matches_cpu_oracle",
        oracle_match,
        format!(
            "all {steps} steps: GPU generation_alive / queued_events / spawned_children / overflow / child_cursor equal step_advanced_particles_cpu on the same capacity-54 input"
        ),
    );
    checks.check(
        "three_generations_alive_together_at_stage",
        c_coexist.generation_alive.iter().all(|&n| n > 0) && c_coexist.other_generation_alive == 0,
        format!(
            "step {coexist_step}: gen0={} gen1={} gen2={} alive (total {})",
            c_coexist.generation_alive[0],
            c_coexist.generation_alive[1],
            c_coexist.generation_alive[2],
            c_coexist.alive_state
        ),
    );
    checks.check(
        "gen2_only_stage_has_only_gen2_tags",
        c_gen2.generation_alive == [0, 0, 4]
            && c_gen2.other_generation_alive == 0
            && c_gen2.alive_state == 4
            && c_gen2.alive_compaction == 4,
        format!(
            "step {gen2_only_step}: generation_alive={:?} alive_state={} alive_compaction={}",
            c_gen2.generation_alive, c_gen2.alive_state, c_gen2.alive_compaction
        ),
    );
    checks.check(
        "gpu_generation_tags_match_alive_compaction_indices",
        all_alive_indices_consistent && all_args_consistent,
        format!(
            "all {steps} steps: state generation counts == generation counts over GPU-compacted alive_indices; alive_indices strictly ascending in range; billboard_args=[alive*6,1,0,0] consistent"
        ),
    );
    checks.check(
        "max_generation_1_control_shares_gen0_gen1_counts",
        gen2_series_matches_control
            && k_parents.generation_alive == c_parents.generation_alive
            && k_coexist.generation_alive == [1, 8, 0]
            && k_gen2.generation_alive == [0, 0, 0]
            && diff_parents_vs_control.changed_pixels == 0,
        format!(
            "control max_generation=1 every step: gen0/gen1 equal cascade, gen2=0; step {parents_step} both {:?} and HDR equal (changed pixels {}); step {coexist_step} control {:?} vs cascade {:?}; step {gen2_only_step} control {:?}",
            k_parents.generation_alive,
            diff_parents_vs_control.changed_pixels,
            k_coexist.generation_alive,
            c_coexist.generation_alive,
            k_gen2.generation_alive
        ),
    );
    checks.check(
        "gen2_pixel_contribution_at_matched_gen0_gen1_counts",
        diff_coexist_vs_control.changed_pixels > 0
            && c_coexist.hdr_sha256 != k_coexist.hdr_sha256
            && diff_coexist_vs_control.max_abs_channel_delta > 0.0
            && c_coexist.generation_alive[0] == k_coexist.generation_alive[0]
            && c_coexist.generation_alive[1] == k_coexist.generation_alive[1]
            && c_coexist.generation_alive[2] == 4
            && k_coexist.generation_alive[2] == 0,
        format!(
            "step {coexist_step} cascade {:?} vs max_generation=1 control {:?} (same gen0/gen1, +4 gen2): changed_pixels={}/{} mean|delta|={:.6} max|delta|={:.3} on_peak={:.3} off_peak={:.3}; hdr {} vs {}",
            c_coexist.generation_alive,
            k_coexist.generation_alive,
            diff_coexist_vs_control.changed_pixels,
            diff_coexist_vs_control.total_pixels,
            diff_coexist_vs_control.mean_abs_channel_delta,
            diff_coexist_vs_control.max_abs_channel_delta,
            diff_coexist_vs_control.on_peak_channel,
            diff_coexist_vs_control.off_peak_channel,
            &c_coexist.hdr_sha256[..16],
            &k_coexist.hdr_sha256[..16]
        ),
    );
    checks.check(
        "gen2_only_frame_visible_pixel_delta_vs_aligned_off",
        diff_gen2_vs_off.changed_pixels > 0
            && c_gen2.hdr_sha256 != hdr_digest(off_gen2)
            && diff_gen2_vs_off.on_peak_channel > diff_gen2_vs_off.off_peak_channel
            && c_gen2.alive_state == 4,
        format!(
            "step {gen2_only_step} aligned tick {}: cascade gen2-only (4 alive) vs never-enabled off control: changed_pixels={}/{} mean|delta|={:.6} max|delta|={:.3} on_peak={:.3} off_peak={:.3}",
            c_gen2.frame_index,
            diff_gen2_vs_off.changed_pixels,
            diff_gen2_vs_off.total_pixels,
            diff_gen2_vs_off.mean_abs_channel_delta,
            diff_gen2_vs_off.max_abs_channel_delta,
            diff_gen2_vs_off.on_peak_channel,
            diff_gen2_vs_off.off_peak_channel
        ),
    );
    checks.check(
        "max_generation_1_control_at_gen2_only_tick_is_empty_and_matches_off",
        k_gen2.alive_state == 0
            && diff_control_gen2_vs_off.changed_pixels == 0
            && hdr_digest(out_control_gen2) == hdr_digest(off_gen2),
        format!(
            "step {gen2_only_step} max_generation=1 control alive={} and HDR equals aligned off control (changed pixels {})",
            k_gen2.alive_state, diff_control_gen2_vs_off.changed_pixels
        ),
    );
    checks.check(
        "exhausted_stage_zero_alive_and_gen2_deaths_do_not_emit",
        c_exhausted.alive_state == 0
            && c_exhausted.queued_spawn_events == 0
            && c_exhausted.spawned_children == 0
            && rows
                .iter()
                .filter(|r| r.step >= exhausted_step)
                .all(|r| r.alive_state == 0),
        format!(
            "step {exhausted_step}: generation_alive={:?} queued_events={} spawned_children={}; zero alive through step {steps} (gen2 deaths gated by max_generation)",
            c_exhausted.generation_alive, c_exhausted.queued_spawn_events, c_exhausted.spawned_children
        ),
    );
    checks.check(
        "off_control_matches_runtime_off",
        off_control_initial,
        format!(
            "never-enabled twin at tick {} reproduces runtime off frame hdr {}",
            run_cascade.off_tick,
            &hdr_digest(&run_cascade.off_out)[..16]
        ),
    );
    checks.check(
        "deterministic_replay",
        replay_ok && replay_counters,
        format!(
            "fresh PlayerRuntime + fresh producer: per-step HDR/RGBA8 match={} generation counts match={} counters match={} off match={}",
            replay_per_step, replay_generations, replay_counters, replay_off
        ),
    );
    checks.check(
        "effect_off_again_matches_same_tick_control",
        off_again_ok,
        format!(
            "after disabling: 2 off frames, residency unchanged (resident_steps={}), producer frames_emitted={}, off-again tick {} equals never-enabled twin at tick {total_frames}, particles_output_present={}",
            run_cascade.final_residency.resident_steps,
            run_cascade.frames_emitted,
            run_cascade.off_again_tick,
            run_cascade.off_again_out.particles_output.is_some()
        ),
    );
    checks.check(
        "off_on_draw_call_increase_and_all_stages_clean",
        out_cascade_coexist.telemetry.draw_calls > off_coexist.telemetry.draw_calls
            && out_cascade_gen2.telemetry.draw_calls > off_gen2.telemetry.draw_calls
            && c_exhausted.hdr_sha256 != c_gen2.hdr_sha256,
        format!(
            "draw_calls off {} -> coexist {} -> gen2-only {} (off at gen2 tick {}); exhausted hdr {} != gen2 hdr {}",
            off_coexist.telemetry.draw_calls,
            out_cascade_coexist.telemetry.draw_calls,
            out_cascade_gen2.telemetry.draw_calls,
            off_gen2.telemetry.draw_calls,
            &c_exhausted.hdr_sha256[..16],
            &c_gen2.hdr_sha256[..16]
        ),
    );

    // ---- save captures ----
    let off_png = out_dir.join("capture-off.png");
    let parents_png = out_dir.join(format!("capture-step{parents_step:02}-parents.png"));
    let coexist_png = out_dir.join(format!("capture-step{coexist_step:02}-coexist.png"));
    let coexist_control_png =
        out_dir.join(format!("capture-step{coexist_step:02}-control-maxgen1.png"));
    let coexist_diff_png = out_dir.join(format!("capture-step{coexist_step:02}-gen2-diff.png"));
    let gen2_only_png = out_dir.join(format!("capture-step{gen2_only_step:02}-gen2-only.png"));
    let gen2_off_png =
        out_dir.join(format!("capture-step{gen2_only_step:02}-off-control.png"));
    let gen2_control_png =
        out_dir.join(format!("capture-step{gen2_only_step:02}-control-maxgen1.png"));
    let gen2_diff_png = out_dir.join(format!("capture-step{gen2_only_step:02}-gen2-minus-off.png"));
    let exhausted_png = out_dir.join(format!("capture-step{exhausted_step:02}-exhausted.png"));

    save_png(&off_png, size, size, &run_cascade.off_out.rgba8)?;
    save_png(&parents_png, size, size, &out_cascade_parents.rgba8)?;
    save_png(&coexist_png, size, size, &out_cascade_coexist.rgba8)?;
    save_png(&coexist_control_png, size, size, &out_control_coexist.rgba8)?;
    save_diff_png(
        &coexist_diff_png,
        size,
        size,
        &out_control_coexist.hdr_rgba32f,
        &out_cascade_coexist.hdr_rgba32f,
    )?;
    save_png(&gen2_only_png, size, size, &out_cascade_gen2.rgba8)?;
    save_png(&gen2_off_png, size, size, &off_gen2.rgba8)?;
    save_png(&gen2_control_png, size, size, &out_control_gen2.rgba8)?;
    save_diff_png(
        &gen2_diff_png,
        size,
        size,
        &off_gen2.hdr_rgba32f,
        &out_cascade_gen2.hdr_rgba32f,
    )?;
    save_png(&exhausted_png, size, size, &out_cascade_exhausted.rgba8)?;

    // ---- data-only recipe differences vs the 160-particle ember recipe ----
    let ember_value = serde_json::to_value(ContinuumRecipe::ember())?;
    let recipe_value = serde_json::to_value(&recipe)?;
    let mut recipe_differences = Vec::new();
    diff_json_paths(&ember_value, &recipe_value, "", &mut recipe_differences);
    recipe_differences.sort();

    let cascade_rows_json: Vec<Value> = rows.iter().map(StepRow::to_json).collect();
    let control_rows_json: Vec<Value> = run_control.rows.iter().map(StepRow::to_json).collect();
    let oracle_json: Vec<Value> = oracle
        .iter()
        .enumerate()
        .map(|(i, o)| {
            json!({
                "step": i + 1,
                "generation_alive": o.generation_alive,
                "queued_spawn_events": o.queued_spawn_events,
                "spawned_children": o.spawned_children,
                "overflow_children": o.overflow_children,
                "next_child_cursor": o.next_child_cursor,
            })
        })
        .collect();

    let stage_json = |c: &StepRow, k: &StepRow| {
        json!({
            "step": c.step,
            "frame_index": c.frame_index,
            "cascade_generation_alive": c.generation_alive,
            "control_max_generation_1_generation_alive": k.generation_alive,
            "cascade_hdr_sha256": c.hdr_sha256,
            "cascade_rgba8_sha256": c.rgba8_sha256,
            "control_hdr_sha256": k.hdr_sha256,
            "control_rgba8_sha256": k.rgba8_sha256,
            "cascade_draw_calls": c.draw_calls,
            "control_draw_calls": k.draw_calls,
        })
    };

    let all_pass = checks.all_pass();
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "Wave K G4l — unified-renderer pixel proof of cascade-generated gen2 particles (PlayerRuntime -> ContinuumParticleProducer -> unified_scene_input -> UnifiedSceneRenderer)",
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
            "clock": "PlayerRuntime::step_frame(1/60) before every render; config.frame_index = tick_count; config.time_seconds = tick_count / 60"
        },
        "recipe": {
            "id": cascade_seed.recipe_id(),
            "schema": foreplay_ir::CONTINUUM_RECIPE_SCHEMA,
            "format_version": recipe.format_version,
            "source_revision": recipe.source_revision,
            "seed": recipe.seed,
            "particle_count": recipe.particle_count,
            "dt_seconds": recipe.dt_seconds,
            "trail_capacity": recipe.trail_capacity,
            "ribbon_sections": recipe.ribbon.sections,
            "emit_trail": recipe.emitter.emit_trail,
            "lifetime_s": recipe.emitter.lifetime_s,
            "radius_m": recipe.emitter.radius_m,
            "color_linear": recipe.emitter.color_linear,
            "budget_particle_cap": recipe.budget.particle_cap,
            "budget_tier": recipe.budget.tier,
            "sha256": recipe_sha,
            "path": RECIPE_PATH,
            "ir_recipe_matches_on_disk": recipe_matches_on_disk,
            "derived_from": "ContinuumRecipe::ember() (160-particle spike)",
            "data_only_differences_from_ember_json_paths": recipe_differences,
            "note": "validated foreplay_ir::ContinuumRecipe v1 document; no schema fork; no sub-emitter fields exist in the IR schema (cascade wiring is the additive producer setter)"
        },
        "producer": {
            "type": "foreplay_player::continuum_producer::ContinuumParticleProducer",
            "attached_once_before_off_warmup": true,
            "default_disabled": true,
            "enabled_via": "PlayerRuntime::set_continuum_particle_effect_enabled(true)",
            "frame_emission_via": "PlayerRuntime::unified_scene_input -> ContinuumParticleProducer::frame_input(camera_pos, tick) -> UnifiedRenderFrameInput.particles = Some",
            "seed_sha256": cascade_seed.seed_sha256(),
            "seed_sha256_unchanged_by_set_sub_emitter": cascade_seed.seed_sha256() == seed_sha_before_sub_emitter,
            "recipe_sha256_unchanged_by_set_sub_emitter": cascade_seed.recipe_sha256() == recipe_sha_before_sub_emitter,
            "resident_capacity": cascade_seed.resident_capacity(),
            "debug_readback_enabled": cascade_seed.debug_readback_enabled(),
            "render_radius_scale": cascade_seed.render_radius_scale(),
            "frames_emitted": run_cascade.frames_emitted,
            "last_frame_index": run_cascade.last_frame_index,
            "enabled_steps": steps,
            "seed_state_bytes": u64::from(RESIDENT_CAPACITY) * 64,
            "note": "the IR recipe is still the particle-state source; set_sub_emitter is an additive runtime opt-in that reserves child-ring capacity and never changes seed_sha256; debug_readback is an opt-in harness path (the default frame path still calls step_resident zero-readback)"
        },
        "cascade": {
            "source": "Wave H G4h resident sub-emitter cascade (gpu_particles_advanced.rs), now through the unified renderer",
            "trigger": "OnDeath",
            "spawn_count": SPAWN_COUNT,
            "inherit_velocity": INHERIT_VELOCITY,
            "speed_spread": SPEED_SPREAD,
            "child_lifetime": cascade_cfg.child_lifetime,
            "child_lifetime_steps": CHILD_LIFETIME_STEPS,
            "child_radius": CHILD_RADIUS,
            "child_color": CHILD_COLOR,
            "child_pool_offset": CHILD_POOL_OFFSET,
            "child_pool_len": CHILD_POOL_LEN,
            "max_generation": CASCADE_MAX_GENERATION,
            "control_max_generation": CONTROL_MAX_GENERATION,
            "resident_capacity": RESIDENT_CAPACITY,
            "child_ring_wrap": false,
            "expected_total_children": 36,
            "expected_total_queued_events": 18,
            "note": "gen0 -> gen1 -> gen2 only via the resident sub-emitter; no host spawn/burst, no extra particle records"
        },
        "stages": {
            "parents_only": stage_json(c_parents, k_parents),
            "three_generation_coexistence": stage_json(c_coexist, k_coexist),
            "gen2_only": stage_json(c_gen2, k_gen2),
            "exhausted": {
                "step": c_exhausted.step,
                "frame_index": c_exhausted.frame_index,
                "cascade_generation_alive": c_exhausted.generation_alive,
                "cascade_hdr_sha256": c_exhausted.hdr_sha256,
                "cascade_rgba8_sha256": c_exhausted.rgba8_sha256,
            }
        },
        "pixel_diffs": {
            "coexist_cascade_minus_max_generation_1_control": {
                "step": coexist_step,
                "attribution": "same tick, same scene, cascade has the same gen0+gen1 counts as the max_generation=1 control plus exactly 4 gen2 particles",
                "diff": diff_json(&diff_coexist_vs_control),
            },
            "gen2_only_cascade_minus_aligned_off_control": {
                "step": gen2_only_step,
                "attribution": "aligned same-tick never-enabled runtime; the cascade frame has only 4 gen2 particles alive (gen0=gen1=0)",
                "diff": diff_json(&diff_gen2_vs_off),
            },
            "gen2_only_max_generation_1_control_minus_aligned_off_control": {
                "step": gen2_only_step,
                "diff": diff_json(&diff_control_gen2_vs_off),
            },
            "parents_only_cascade_minus_max_generation_1_control": {
                "step": parents_step,
                "diff": diff_json(&diff_parents_vs_control),
            },
            "coexist_cascade_minus_aligned_off_control": {
                "step": coexist_step,
                "diff": diff_json(&diff_coexist_vs_off),
            }
        },
        "off": {
            "frame_index": run_cascade.off_tick,
            "hdr_sha256": hdr_digest(&run_cascade.off_out),
            "rgba8_sha256": rgba8_digest(&run_cascade.off_out),
            "draw_calls": run_cascade.off_out.telemetry.draw_calls,
            "particles_output_present": run_cascade.off_out.particles_output.is_some(),
            "matches_never_enabled_twin": off_control_initial,
        },
        "off_control_aligned": {
            "frame_index": c_gen2.frame_index,
            "hdr_sha256": hdr_digest(off_gen2),
            "rgba8_sha256": rgba8_digest(off_gen2),
            "draw_calls": off_gen2.telemetry.draw_calls,
        },
        "cascade_final_residency": residency_json(run_cascade.final_residency),
        "cascade_final_compaction_metrics": compaction_metrics_json(run_cascade.final_compaction),
        "cascade_final_spawn_metrics": spawn_metrics_json(run_cascade.final_spawn),
        "cascade_final_gpu_alloc": alloc_json(run_cascade.final_alloc),
        "after_disable_residency": residency_json(run_cascade.after_disable_residency),
        "off_again": {
            "frame_index": run_cascade.off_again_tick,
            "hdr_sha256": hdr_digest(&run_cascade.off_again_out),
            "rgba8_sha256": rgba8_digest(&run_cascade.off_again_out),
            "particles_output_present": run_cascade.off_again_out.particles_output.is_some(),
        },
        "deterministic_replay": {
            "fresh_runtime_fresh_producer": true,
            "per_step_hdr_and_rgba8_match": replay_per_step,
            "per_step_generation_counts_and_cursor_match": replay_generations,
            "per_step_sub_emitter_counters_match": replay_counters,
            "off_hdr_matches": replay_off,
            "off_again_hdr_matches": hdr_digest(&run_replay.off_again_out) == hdr_digest(&run_cascade.off_again_out),
        },
        "alive_checkpoint_series": rows.iter().map(|r| json!({
            "step": r.step,
            "generation_alive": r.generation_alive,
            "next_child_cursor": r.next_child_cursor,
            "queued_spawn_events": r.queued_spawn_events,
            "spawned_children": r.spawned_children,
            "overflow_children": r.overflow_children,
        })).collect::<Vec<_>>(),
        "cascade_step_rows": cascade_rows_json,
        "control_max_generation_1_step_rows": control_rows_json,
        "cpu_oracle_step_rows": oracle_json,
        "timing": {
            "wall_ms_per_render_frame_including_pixel_readback": run_cascade.wall_ms,
            "wall_summary_ms": timing_summary(&run_cascade.wall_ms),
            "note": "CPU wall clock around PlayerRuntime::render_offscreen_unified_hdr (includes the normal pixel readback, the opt-in debug readback and the per-frame producer seed clone). NOT a GPU timing claim."
        },
        "captures": {
            "off_png": off_png.display().to_string(),
            "parents_png": parents_png.display().to_string(),
            "coexist_png": coexist_png.display().to_string(),
            "coexist_control_maxgen1_png": coexist_control_png.display().to_string(),
            "coexist_gen2_diff_png": coexist_diff_png.display().to_string(),
            "gen2_only_png": gen2_only_png.display().to_string(),
            "gen2_only_off_control_png": gen2_off_png.display().to_string(),
            "gen2_only_control_maxgen1_png": gen2_control_png.display().to_string(),
            "gen2_only_minus_off_png": gen2_diff_png.display().to_string(),
            "exhausted_png": exhausted_png.display().to_string(),
        },
        "checks": checks.to_json(),
        "not_claimed": [
            "GPU timing: no GPU timestamp or full-frame timing is recorded or claimed (harness CPU wall clock only)",
            "no C-02 closure / 60 Hz gate: this is a small 6-parent pixel-capture proof, not the 100k timing gate",
            "Apple M5 Metal only (hardware adapter); no cross-backend validation",
            "forces consumed by this resident producer path are gravity + drag only (AdvancedParticleSimInput); curl/bounce/fluid/SDF fields convert but are not consumed",
            "no editor/catalog/cook/scene-node binding: attached/enabled through the public PlayerRuntime API",
            "no trails: recipe emit_trail=false (trail_capacity 2, ribbon_sections 1); particle billboards are the only visual channel",
            "debug readback (step_resident_with_readback) is an opt-in harness path; frame-path default stays zero-readback step_resident",
            "sub-emitter configuration is an additive producer runtime setter (the IR recipe schema has no sub-emitter fields); IR recipe data, particle seed hash and recipe hash are unchanged",
            "Tessera / nanite / ContinuumWorld / Tier 0-2: untouched"
        ],
    });
    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;

    write_manifest(&out_dir, &repo_root, &recipe_sha, &checks, steps, size)?;

    println!("wrote {}", out_dir.join("receipt.json").display());
    println!("wrote {}", out_dir.join("manifest.json").display());
    println!(
        "stages: parents step {parents_step} {:?}; coexist step {coexist_step} {:?} (control {:?}); gen2-only step {gen2_only_step} {:?} (control {:?}); exhausted step {exhausted_step} {:?}",
        c_parents.generation_alive,
        c_coexist.generation_alive,
        k_coexist.generation_alive,
        c_gen2.generation_alive,
        k_gen2.generation_alive,
        c_exhausted.generation_alive
    );
    println!(
        "coexist cascade(-) vs max_generation=1 control: changed_pixels={}/{} mean|delta|={:.6} max|delta|={:.3}",
        diff_coexist_vs_control.changed_pixels,
        diff_coexist_vs_control.total_pixels,
        diff_coexist_vs_control.mean_abs_channel_delta,
        diff_coexist_vs_control.max_abs_channel_delta
    );
    println!(
        "gen2-only cascade vs aligned off control: changed_pixels={}/{} mean|delta|={:.6} max|delta|={:.3}",
        diff_gen2_vs_off.changed_pixels,
        diff_gen2_vs_off.total_pixels,
        diff_gen2_vs_off.mean_abs_channel_delta,
        diff_gen2_vs_off.max_abs_channel_delta
    );
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    if !all_pass {
        return Err("one or more checks failed".into());
    }
    println!("PASS: continuum cascade unified-renderer gen2 pixel proof ({} checks)", checks.entries.len());
    Ok(())
}
