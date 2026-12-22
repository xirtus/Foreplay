// SPDX-License-Identifier: MPL-2.0
//! Continuum C-02 readback-free 100k runtime proof — Wave L G4n.
//!
//! Runs the production `PlayerRuntime` Continuum path at 100,000 particles while rendering the
//! unified frame into a same-device GPU texture ([`ZeroCopyViewportBridge`], `Rgba8Unorm`) with
//! `UnifiedReadbackMode::ZeroCopyGpuOnly`:
//!
//! ```text
//! PlayerRuntime::render_offscreen_unified_zero_copy(w, h, &mut target)
//!   -> PlayerRuntime::unified_scene_input(w, h)
//!        -> ContinuumParticleProducer::frame_input(camera_pos, tick)   // particles: Some
//!   -> WgpuRenderDevice::render_scene_unified_zero_copy
//!        -> cached UnifiedSceneRenderer::render_frame_zero_copy
//!             -> cached AdvancedParticlesGpuRunner::step_resident
//!             -> GPU HDR combine + GPU-only additive particle overlay -> tonemap
//!             -> GPU copy to the bridge texture (no CPU readback)
//! ```
//!
//! Every timed frame is checked against the process-wide blocking-readback probe
//! (`map_and_wait_read_buffers` call + mapped-buffer counters): the delta must be 0 and the
//! returned output must carry empty `rgba8` / `hdr_rgba32f` / `depth_ndc` vectors. Verification
//! readbacks (bridge `readback_rgba8`, compaction readback) happen only AFTER the timed frame
//! window, at two checkpoint steps (step 1 and the capture step) and after warm-up / off-again.
//!
//! Not claimed: GPU timing (NOT_MEASURED — only CPU wall is recorded), 60 Hz, `BlockingCapture`
//! parity (the zero-copy mode skips the optional blocking-only post effects), full C-02 closure.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_c02_readback_free_proof -- \
//!       --out docs/design/continuum-c02-readback-free-v1 --steps 24 --size 192

#![forbid(unsafe_code)]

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
use foreplay_render::gpu_scratch::{
    blocking_readback_map_batches, blocking_readback_mapped_buffers,
};
use foreplay_render::gpu_particles_advanced::{
    AdvancedParticleSimInput, ParticleCompactionMetrics, ParticleCompactionReadback,
    ParticleResidencyMetrics,
};
use foreplay_render::{GpuAllocMetrics, UnifiedRenderFrameOutput, ZeroCopyViewportBridge};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.c02-readback-free-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.c02-readback-free-manifest/v1";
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
continuum_c02_readback_free_proof — 100k PlayerRuntime zero-readback unified frame path

USAGE:
    continuum_c02_readback_free_proof [--out <dir>] [--steps <n>] [--size <n>] [--capture-step <n>] [--repo-root <dir>]

  --out <dir>          Output directory for receipt.json, manifest.json and PNG captures
                       (default: docs/design/continuum-c02-readback-free-v1)
  --steps <n>          Enabled resident steps after the 3 off warm-up frames (default 24, min 12)
  --size <n>           Square capture size in pixels (default 192)
  --capture-step <n>   Enabled step whose verified frame is the aligned on capture / pixel diff
                       (default: the last step)
  --repo-root <dir>    Repository root for source hashes in manifest.json (default: .)
";

// ------------------------------------------------------------------------------------------
// Proof scene (same scene shape as the continuum_100k_runtime_proof binary)
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

fn proof_scene() -> IrScene {
    let mut scene = IrScene::new("ContinuumC02ReadbackFreeProof");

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
// Hashing / comparison / JSON / PNG helpers
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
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
    max_abs_channel_delta: u8,
    on_peak_channel: u8,
    off_peak_channel: u8,
}

fn diff_rgba8(off: &[u8], on: &[u8]) -> PixelDiff {
    let mut d = PixelDiff::default();
    let pixels = off.len().min(on.len()) / 4;
    d.total_pixels = pixels as u64;
    let mut sum = 0.0_f64;
    for i in 0..pixels {
        let mut pixel_changed = false;
        for c in 0..4 {
            let a = off[i * 4 + c];
            let b = on[i * 4 + c];
            let delta = a.abs_diff(b);
            sum += delta as f64;
            d.max_abs_channel_delta = d.max_abs_channel_delta.max(delta);
            if delta > 0 {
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

fn save_diff_png_rgba8(
    path: &PathBuf,
    width: u32,
    height: u32,
    off: &[u8],
    on: &[u8],
) -> Result<(), String> {
    let mut bytes = vec![0u8; (width * height * 4) as usize];
    for i in 0..(width * height) as usize {
        let mut peak = 0u8;
        for c in 0..3 {
            peak = peak.max(off[i * 4 + c].abs_diff(on[i * 4 + c]));
        }
        let b = ((peak as f64 / 255.0).sqrt() * 255.0).round() as u8;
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

fn u64_summary(values: &[u64]) -> Value {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mean = if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<u64>() as f64 / values.len() as f64
    };
    json!({
        "count": values.len(),
        "min": sorted.first().copied().unwrap_or(0),
        "max": sorted.last().copied().unwrap_or(0),
        "mean": mean,
        "sum": values.iter().sum::<u64>(),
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
// Frame data
// ------------------------------------------------------------------------------------------

#[derive(Clone)]
struct FrameRow {
    step: usize,
    frame_index: u64,
    zero_copy_frame_wall_ms: f64,
    blocking_map_batches_during_frame: u64,
    blocking_mapped_buffers_during_frame: u64,
    output_rgba8_len: usize,
    output_hdr_len: usize,
    output_depth_len: usize,
    draw_calls: u32,
    triangles: u32,
    particles_output_present: bool,
    particle_step_encode_cpu_ms: Option<f64>,
    res_delta: ParticleResidencyMetrics,
    comp_delta: ParticleCompactionMetrics,
    alloc_delta: GpuAllocMetrics,
    pipeline_counts: [usize; 3],
    verified_rgba8_sha256: Option<String>,
    expected_alive_from_seed_lifetimes: u32,
}

impl FrameRow {
    fn to_json(&self) -> Value {
        json!({
            "step": self.step,
            "frame_index": self.frame_index,
            "zero_copy_frame_wall_ms": self.zero_copy_frame_wall_ms,
            "blocking_map_batches_during_frame": self.blocking_map_batches_during_frame,
            "blocking_mapped_buffers_during_frame": self.blocking_mapped_buffers_during_frame,
            "zero_copy_output_cpu_vec_lens": {
                "rgba8": self.output_rgba8_len,
                "hdr_rgba32f": self.output_hdr_len,
                "depth_ndc": self.output_depth_len,
            },
            "draw_calls": self.draw_calls,
            "triangles_cpu_telemetry": self.triangles,
            "particles_output_present": self.particles_output_present,
            "particle_step_encode_cpu_ms": self.particle_step_encode_cpu_ms,
            "residency_delta": residency_json(self.res_delta),
            "compaction_metrics_delta": compaction_metrics_json(self.comp_delta),
            "gpu_alloc_delta": alloc_json(self.alloc_delta),
            "pipeline_counts": {
                "render_pipeline_count": self.pipeline_counts[0],
                "compute_pipeline_count": self.pipeline_counts[1],
                "shader_module_count": self.pipeline_counts[2],
            },
            "verified_rgba8_sha256": self.verified_rgba8_sha256,
            "expected_alive_from_seed_lifetimes": self.expected_alive_from_seed_lifetimes,
        })
    }
}

#[derive(Clone)]
struct Checkpoint {
    step: usize,
    frame_index: u64,
    pixels: Vec<u8>,
    sha256: String,
    readback: ParticleCompactionReadback,
    verification_map_batches: u64,
    verification_mapped_buffers: u64,
    verification_compaction_delta: ParticleCompactionMetrics,
    verification_gpu_alloc_delta: GpuAllocMetrics,
}

struct SequenceRun {
    adapter: String,
    hardware: bool,
    adapter_info: Option<Value>,
    total_frames: usize,
    off_pixels: Vec<u8>,
    off_sha256: String,
    off_tick: u64,
    off_draw_calls: u32,
    off_particles_output_present: bool,
    off_again_pixels: Vec<u8>,
    off_again_sha256: String,
    off_again_tick: u64,
    rows: Vec<FrameRow>,
    checkpoints: Vec<Checkpoint>,
    wall_ms: Vec<f64>,
    timed_frame_map_batches: u64,
    timed_frame_mapped_buffers: u64,
    verification_map_batches: u64,
    verification_mapped_buffers: u64,
    verification_bridge_readbacks: u64,
    verification_compaction_readbacks: u64,
    probe_batches_at_start: u64,
    probe_batches_at_end: u64,
    alloc_before_enable: GpuAllocMetrics,
    off_residency_before_enable: Option<ParticleResidencyMetrics>,
    off_compaction_before_enable: Option<ParticleCompactionMetrics>,
    seed_res_delta: ParticleResidencyMetrics,
    seed_comp_delta: ParticleCompactionMetrics,
    seed_alloc_delta: GpuAllocMetrics,
    seed_verification_alloc_delta: GpuAllocMetrics,
    final_residency: ParticleResidencyMetrics,
    final_compaction: ParticleCompactionMetrics,
    final_alloc_after_all_verification: GpuAllocMetrics,
    after_disable_residency: ParticleResidencyMetrics,
    after_disable_alloc: GpuAllocMetrics,
    final_producer_stats: PlayerProducerStats,
}

#[derive(Clone, Copy, Default)]
struct PlayerProducerStats {
    frames_emitted: u64,
    last_frame_index: u32,
}

struct OffControl {
    aligned_pixels: Vec<u8>,
    aligned_sha256: String,
    aligned_draw_calls: u32,
    aligned_particles_output_present: bool,
    final_pixels: Vec<u8>,
    final_sha256: String,
    timed_frame_map_batches: u64,
    timed_frame_mapped_buffers: u64,
}

struct BlockingStepRow {
    step: usize,
    frame_index: u64,
    wall_ms: f64,
    map_batches: u64,
    mapped_buffers: u64,
    draw_calls: u32,
    output_rgba8_len: usize,
    hdr_sha256: String,
    rgba8_sha256: String,
}

struct BlockingReference {
    rows: Vec<BlockingStepRow>,
    capture_sha256: String,
}

// ------------------------------------------------------------------------------------------
// Production-path helpers
// ------------------------------------------------------------------------------------------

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

fn pipeline_counts(out: &UnifiedRenderFrameOutput) -> [usize; 3] {
    [
        out.pipeline_cache_stats.render_pipeline_count,
        out.pipeline_cache_stats.compute_pipeline_count,
        out.pipeline_cache_stats.shader_module_count,
    ]
}

/// Step the runtime clock and render one readback-free unified frame into the GPU target.
/// Returns `(output, render_wall_ms, tick, blocking_map_batches_delta, mapped_buffers_delta)`.
fn zero_copy_tick_and_render(
    rt: &mut PlayerRuntime,
    bridge: &mut ZeroCopyViewportBridge,
    size: u32,
) -> Result<(UnifiedRenderFrameOutput, f64, u64, u64, u64), Box<dyn Error>> {
    let summary = rt.step_frame(DT_SECONDS);
    let batches_before = blocking_readback_map_batches();
    let buffers_before = blocking_readback_mapped_buffers();
    let t0 = Instant::now();
    let out = rt.render_offscreen_unified_zero_copy(size, size, bridge)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let batches_after = blocking_readback_map_batches();
    let buffers_after = blocking_readback_mapped_buffers();
    Ok((
        out,
        wall_ms,
        summary.tick,
        batches_after - batches_before,
        buffers_after - buffers_before,
    ))
}

/// Verification-only target readback after the timed window. Returns
/// `(rgba8, sha256, probe_batches_delta, probe_buffers_delta)`.
fn verify_bridge(
    rt: &PlayerRuntime,
    bridge: &ZeroCopyViewportBridge,
) -> Result<(Vec<u8>, String, u64, u64), Box<dyn Error>> {
    let device = rt
        .render_device
        .device()
        .cloned()
        .ok_or("no hardware wgpu device for zero-copy verification readback")?;
    let queue = rt
        .render_device
        .queue()
        .cloned()
        .ok_or("no hardware wgpu queue for zero-copy verification readback")?;
    let batches_before = blocking_readback_map_batches();
    let buffers_before = blocking_readback_mapped_buffers();
    let pixels = bridge.readback_rgba8(&device, &queue)?;
    let batches_after = blocking_readback_map_batches();
    let buffers_after = blocking_readback_mapped_buffers();
    let sha = sha256_hex(&pixels);
    Ok((
        pixels,
        sha,
        batches_after - batches_before,
        buffers_after - buffers_before,
    ))
}

/// Verification-only readback of the cached runner's GPU compaction output. Clones the wgpu
/// handles first so the renderer (a field of `WgpuRenderDevice`) can be borrowed mutably.
fn read_compaction(
    rt: &mut PlayerRuntime,
) -> Result<
    (
        ParticleCompactionReadback,
        u64,
        u64,
    ),
    Box<dyn Error>,
> {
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
    let batches_before = blocking_readback_map_batches();
    let buffers_before = blocking_readback_mapped_buffers();
    let renderer = rt.render_device.unified_renderer_mut();
    let result = match renderer.particle_compaction_readback_with_device(&device, &queue) {
        Some(Ok(rb)) => rb,
        Some(Err(e)) => return Err(format!("compaction readback failed: {e}").into()),
        None => return Err("compaction readback: no cached particle runner".into()),
    };
    let batches_after = blocking_readback_map_batches();
    let buffers_after = blocking_readback_mapped_buffers();
    Ok((
        result,
        batches_after - batches_before,
        buffers_after - buffers_before,
    ))
}

/// Number of seed particles the GPU alive predicate should report after `step` steps.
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

// ------------------------------------------------------------------------------------------
// Readback-free sequence
// ------------------------------------------------------------------------------------------

fn run_sequence(
    producer_template: &ContinuumParticleProducer,
    size: u32,
    steps: usize,
    capture_step: usize,
) -> Result<SequenceRun, Box<dyn Error>> {
    let probe_batches_at_start = blocking_readback_map_batches();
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
    let mut bridge = ZeroCopyViewportBridge::new();
    let mut wall_ms: Vec<f64> = Vec::new();
    let mut timed_frame_map_batches = 0u64;
    let mut timed_frame_mapped_buffers = 0u64;
    let mut verification_map_batches = 0u64;
    let mut verification_mapped_buffers = 0u64;
    let mut verification_bridge_readbacks = 0u64;
    let mut verification_compaction_readbacks = 0u64;

    // ---- effect off: warm the renderer caches, then verify the off frame ----
    let mut off_pixels = Vec::new();
    let mut off_sha256 = String::new();
    let mut off_tick = 0u64;
    let mut off_draw_calls = 0u32;
    let mut off_particles_output_present = false;
    for i in 0..3usize {
        let (out, wall, tick, mb, mmb) = zero_copy_tick_and_render(&mut rt, &mut bridge, size)?;
        wall_ms.push(wall);
        timed_frame_map_batches += mb;
        timed_frame_mapped_buffers += mmb;
        if i == 2 {
            off_tick = tick;
            off_draw_calls = out.telemetry.draw_calls;
            off_particles_output_present = out.particles_output.is_some();
            let (pixels, sha, vb, vbuf) = verify_bridge(&rt, &bridge)?;
            verification_map_batches += vb;
            verification_mapped_buffers += vbuf;
            verification_bridge_readbacks += 1;
            off_pixels = pixels;
            off_sha256 = sha;
        }
    }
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
    let mut checkpoints: Vec<Checkpoint> = Vec::new();
    let mut seed_res_delta = ParticleResidencyMetrics::default();
    let mut seed_comp_delta = ParticleCompactionMetrics::default();
    let mut seed_alloc_delta = GpuAllocMetrics::default();
    let mut seed_verification_alloc_delta = GpuAllocMetrics::default();
    let mut final_residency = ParticleResidencyMetrics::default();
    let mut final_compaction = ParticleCompactionMetrics::default();

    for step in 1..=steps {
        let (out, wall, tick, mb, mmb) = zero_copy_tick_and_render(&mut rt, &mut bridge, size)?;
        wall_ms.push(wall);
        timed_frame_map_batches += mb;
        timed_frame_mapped_buffers += mmb;

        let (alloc_after_render, res_now, comp_now) = snapshot_metrics(&mut rt);
        let res = res_now.ok_or("particle runner missing after an enabled frame")?;
        let comp = comp_now.ok_or("particle compaction metrics missing after enabled frame")?;
        let res_delta = residency_delta(res, prev_res);
        let comp_delta = compaction_delta(comp, prev_comp);
        let alloc_delta = alloc_after_render.delta_since(prev_alloc);

        let mut verified_rgba8_sha256 = None;
        let mut next_alloc = alloc_after_render;
        let mut next_res = res;
        let mut next_comp = comp;

        if step == 1 || step == capture_step {
            // Occasional verification, strictly after the timed render window.
            let (pixels, sha, vb, vbuf) = verify_bridge(&rt, &bridge)?;
            verification_map_batches += vb;
            verification_mapped_buffers += vbuf;
            verification_bridge_readbacks += 1;
            let (rb, cb, cbuf) = read_compaction(&mut rt)?;
            verification_map_batches += cb;
            verification_mapped_buffers += cbuf;
            verification_compaction_readbacks += 1;

            let (alloc_after_ver, res_after_ver, comp_after_ver) = snapshot_metrics(&mut rt);
            let comp_after_ver = comp_after_ver.ok_or("compaction metrics missing after readback")?;
            let res_after_ver = res_after_ver.ok_or("residency metrics missing after readback")?;
            let verification_gpu_alloc_delta = alloc_after_ver.delta_since(alloc_after_render);
            let verification_compaction_delta = compaction_delta(comp_after_ver, comp);

            checkpoints.push(Checkpoint {
                step,
                frame_index: tick,
                pixels: pixels.clone(),
                sha256: sha.clone(),
                readback: rb,
                verification_map_batches: vb + cb,
                verification_mapped_buffers: vbuf + cbuf,
                verification_compaction_delta,
                verification_gpu_alloc_delta,
            });
            verified_rgba8_sha256 = Some(sha);
            next_alloc = alloc_after_ver;
            next_res = res_after_ver;
            next_comp = comp_after_ver;
        }

        if step == 1 {
            seed_res_delta = res_delta;
            seed_comp_delta = comp_delta;
            seed_alloc_delta = alloc_delta;
            seed_verification_alloc_delta = next_alloc.delta_since(alloc_after_render);
        }

        rows.push(FrameRow {
            step,
            frame_index: tick,
            zero_copy_frame_wall_ms: wall,
            blocking_map_batches_during_frame: mb,
            blocking_mapped_buffers_during_frame: mmb,
            output_rgba8_len: out.rgba8.len(),
            output_hdr_len: out.hdr_rgba32f.len(),
            output_depth_len: out.depth_ndc.len(),
            draw_calls: out.telemetry.draw_calls,
            triangles: out.telemetry.triangles,
            particles_output_present: out.particles_output.is_some(),
            particle_step_encode_cpu_ms: out.particles_output.as_ref().map(|p| p.dispatch_ms),
            res_delta,
            comp_delta,
            alloc_delta,
            pipeline_counts: pipeline_counts(&out),
            verified_rgba8_sha256,
            expected_alive_from_seed_lifetimes: expected_alive_after(
                producer_template.seed_input(),
                step,
            ),
        });

        prev_alloc = next_alloc;
        prev_res = next_res;
        prev_comp = next_comp;
        final_residency = next_res;
        final_compaction = next_comp;
    }

    // ---- disable: builder goes back to particles: None; resident state must not step ----
    if !rt.set_continuum_particle_effect_enabled(false) {
        return Err("producer disappeared".into());
    }
    let mut off_again_pixels = Vec::new();
    let mut off_again_sha256 = String::new();
    let mut off_again_tick = 0u64;
    for i in 0..2usize {
        let (_out, wall, tick, mb, mmb) = zero_copy_tick_and_render(&mut rt, &mut bridge, size)?;
        wall_ms.push(wall);
        timed_frame_map_batches += mb;
        timed_frame_mapped_buffers += mmb;
        if i == 1 {
            off_again_tick = tick;
            let (pixels, sha, vb, vbuf) = verify_bridge(&rt, &bridge)?;
            verification_map_batches += vb;
            verification_mapped_buffers += vbuf;
            verification_bridge_readbacks += 1;
            off_again_pixels = pixels;
            off_again_sha256 = sha;
        }
    }
    let (after_disable_alloc, after_disable_residency_now, _) = snapshot_metrics(&mut rt);
    let after_disable_residency =
        after_disable_residency_now.ok_or("particle runner vanished after disabling")?;
    let stats = rt
        .continuum_particle_effect()
        .ok_or("producer was detached")?
        .stats();
    let probe_batches_at_end = blocking_readback_map_batches();

    Ok(SequenceRun {
        adapter,
        hardware,
        adapter_info,
        total_frames: 3 + steps + 2,
        off_pixels,
        off_sha256,
        off_tick,
        off_draw_calls,
        off_particles_output_present,
        off_again_pixels,
        off_again_sha256,
        off_again_tick,
        rows,
        checkpoints,
        wall_ms,
        timed_frame_map_batches,
        timed_frame_mapped_buffers,
        verification_map_batches,
        verification_mapped_buffers,
        verification_bridge_readbacks,
        verification_compaction_readbacks,
        probe_batches_at_start,
        probe_batches_at_end,
        alloc_before_enable,
        off_residency_before_enable,
        off_compaction_before_enable,
        seed_res_delta,
        seed_comp_delta,
        seed_alloc_delta,
        seed_verification_alloc_delta,
        final_residency,
        final_compaction,
        final_alloc_after_all_verification: prev_alloc,
        after_disable_residency,
        after_disable_alloc,
        final_producer_stats: PlayerProducerStats {
            frames_emitted: stats.frames_emitted,
            last_frame_index: stats.last_frame_index,
        },
    })
}

// ------------------------------------------------------------------------------------------
// Aligned never-enabled off control
// ------------------------------------------------------------------------------------------

fn run_off_control(
    producer_template: &ContinuumParticleProducer,
    size: u32,
    total_frames: usize,
    aligned_frame: usize,
) -> Result<OffControl, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(proof_scene());
    rt.attach_continuum_particle_effect(producer_template.clone());
    let mut bridge = ZeroCopyViewportBridge::new();
    let mut timed_frame_map_batches = 0u64;
    let mut timed_frame_mapped_buffers = 0u64;
    let mut aligned_pixels = Vec::new();
    let mut aligned_sha256 = String::new();
    let mut aligned_draw_calls = 0u32;
    let mut aligned_particles_output_present = false;
    let mut final_pixels = Vec::new();
    let mut final_sha256 = String::new();

    for frame in 1..=total_frames {
        let (out, _wall, _tick, mb, mmb) = zero_copy_tick_and_render(&mut rt, &mut bridge, size)?;
        timed_frame_map_batches += mb;
        timed_frame_mapped_buffers += mmb;
        if frame == aligned_frame {
            aligned_draw_calls = out.telemetry.draw_calls;
            aligned_particles_output_present = out.particles_output.is_some();
            let (pixels, sha, _vb, _vbuf) = verify_bridge(&rt, &bridge)?;
            aligned_pixels = pixels;
            aligned_sha256 = sha;
        }
        if frame == total_frames {
            let (pixels, sha, _vb, _vbuf) = verify_bridge(&rt, &bridge)?;
            final_pixels = pixels;
            final_sha256 = sha;
        }
    }

    Ok(OffControl {
        aligned_pixels,
        aligned_sha256,
        aligned_draw_calls,
        aligned_particles_output_present,
        final_pixels,
        final_sha256,
        timed_frame_map_batches,
        timed_frame_mapped_buffers,
    })
}

// ------------------------------------------------------------------------------------------
// BlockingCapture reference for the map/wall comparison
// ------------------------------------------------------------------------------------------

fn blocking_tick_and_render(
    rt: &mut PlayerRuntime,
    size: u32,
) -> Result<(UnifiedRenderFrameOutput, f64, u64, u64, u64), Box<dyn Error>> {
    let summary = rt.step_frame(DT_SECONDS);
    let batches_before = blocking_readback_map_batches();
    let buffers_before = blocking_readback_mapped_buffers();
    let t0 = Instant::now();
    let out = rt.render_offscreen_unified_hdr(size, size)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let batches_after = blocking_readback_map_batches();
    let buffers_after = blocking_readback_mapped_buffers();
    Ok((
        out,
        wall_ms,
        summary.tick,
        batches_after - batches_before,
        buffers_after - buffers_before,
    ))
}

fn run_blocking_reference(
    producer_template: &ContinuumParticleProducer,
    size: u32,
    steps: usize,
    capture_step: usize,
) -> Result<BlockingReference, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(proof_scene());
    rt.attach_continuum_particle_effect(producer_template.clone());
    for _ in 0..3usize {
        let _ = blocking_tick_and_render(&mut rt, size)?;
    }
    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("no Continuum producer attached".into());
    }
    let mut rows = Vec::with_capacity(steps);
    let mut capture_sha256 = String::new();
    for step in 1..=steps {
        let (out, wall, tick, mb, mmb) = blocking_tick_and_render(&mut rt, size)?;
        rows.push(BlockingStepRow {
            step,
            frame_index: tick,
            wall_ms: wall,
            map_batches: mb,
            mapped_buffers: mmb,
            draw_calls: out.telemetry.draw_calls,
            output_rgba8_len: out.rgba8.len(),
            hdr_sha256: sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f)),
            rgba8_sha256: sha256_hex(&out.rgba8),
        });
        if step == capture_step {
            capture_sha256 = sha256_hex(&out.rgba8);
        }
    }
    Ok(BlockingReference {
        rows,
        capture_sha256,
    })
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
        "crates/foreplay-player/src/bin/continuum_c02_readback_free_proof.rs",
        "crates/foreplay-render/src/unified_pipeline.rs",
        "crates/foreplay-render/src/gpu_scratch.rs",
        "crates/foreplay-render/src/zero_copy_viewport.rs",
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
        "slice": format!("Wave L G4n — 100k PlayerRuntime readback-free unified frame path (ZeroCopyGpuOnly GPU target, {steps} steps)"),
        "board": "docs/design/continuum-tessera-closure-board.md (Wave L G4n)",
        "base_commit": git_head(repo_root),
        "generated_by": "cargo run -p foreplay-player --bin continuum_c02_readback_free_proof -- --out docs/design/continuum-c02-readback-free-v1 --steps <n>",
        "parameters": {
            "steps": steps,
            "size": size,
            "capture_step": capture_step,
            "target_particles": TARGET_PARTICLES,
            "render_radius_scale": RENDER_RADIUS_SCALE,
            "readback_mode": "ZeroCopyGpuOnly",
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
            eprintln!("continuum_c02_readback_free_proof: FAIL: {err}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut out_dir = PathBuf::from("docs/design/continuum-c02-readback-free-v1");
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
    if capture_step < 2 || capture_step > steps {
        return Err(format!(
            "--capture-step must be in 2..={steps}, got {capture_step}"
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

    // ---- Run A: readback-free production toggle sequence ----
    let run_a = run_sequence(&producer_seed, size, steps, capture_step)?;
    let total_frames = run_a.total_frames;
    let on_tick = run_a.rows[capture_step - 1].frame_index;

    // Aligned never-enabled twin (same tick / frame-index sequence).
    let off_control = run_off_control(&producer_seed, size, total_frames, on_tick as usize)?;

    // ---- Run C: deterministic replay of the readback-free sequence on a fresh runtime ----
    let run_c = run_sequence(&producer_seed, size, steps, capture_step)?;

    // ---- BlockingCapture reference: maps per frame and CPU wall (different content!) ----
    let blocking = run_blocking_reference(&producer_seed, size, steps, capture_step)?;

    let adapter = run_a.adapter.clone();
    let hardware = run_a.hardware;
    let adapter_info = run_a.adapter_info.clone();

    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        format!("{adapter}; hardware_accelerated={hardware}"),
    );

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
            && !run_a.off_particles_output_present,
        format!(
            "before enabling: particle_residency_metrics={:?}, compaction_metrics={:?}, particles_output_present={}",
            run_a.off_residency_before_enable,
            run_a.off_compaction_before_enable,
            run_a.off_particles_output_present
        ),
    );

    // ---- THE GATE: zero blocking maps/readbacks in every timed frame ----
    let timed_frames = run_a.rows.len() as u64 + 3 + 2;
    let zero_maps = run_a.timed_frame_map_batches == 0
        && run_a.timed_frame_mapped_buffers == 0
        && run_a
            .rows
            .iter()
            .all(|r| r.blocking_map_batches_during_frame == 0 && r.blocking_mapped_buffers_during_frame == 0)
        && off_control.timed_frame_map_batches == 0
        && off_control.timed_frame_mapped_buffers == 0;
    checks.check(
        "readback_free_timed_frames_zero_blocking_map_calls",
        zero_maps,
        format!(
            "{steps} enabled + 3 off warm-up + 2 off-again = {timed_frames} timed zero-copy frames: blocking map batches delta=0, mapped-buffer delta=0 for every frame; off-control twin ({} frames) also 0; process probe counts only explicit verification readbacks",
            total_frames
        ),
    );
    let probe_delta = run_a.probe_batches_at_end - run_a.probe_batches_at_start;
    let accounted = run_a.verification_bridge_readbacks * 1 + run_a.verification_compaction_readbacks;
    checks.check(
        "blocking_map_probe_accounts_only_for_verification_readbacks",
        probe_delta == accounted && probe_delta > 0,
        format!(
            "probe batches during run A = {probe_delta}; explicit verification readbacks = {} bridge + {} compaction = {accounted}; timed-frame contribution = {} (must be 0)",
            run_a.verification_bridge_readbacks,
            run_a.verification_compaction_readbacks,
            run_a.timed_frame_map_batches
        ),
    );
    let no_cpu_pixels = run_a.rows.iter().all(|r| {
        r.output_rgba8_len == 0 && r.output_hdr_len == 0 && r.output_depth_len == 0
    });
    checks.check(
        "zero_copy_frames_emit_no_cpu_pixel_vectors",
        no_cpu_pixels,
        format!(
            "every enabled frame output has rgba8.len()=0, hdr_rgba32f.len()=0, depth_ndc.len()=0; the frame stays in the GPU bridge target (size {size}x{size})"
        ),
    );

    // ---- seed frame ----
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
            "seed frame tick {}: state_uploads={} bytes={} (expect {}x64={}) trail_uploads={} resets={} seeds={} steps={} uniform={}; verification staging alloc on step 1 = {} buffers / {} bytes",
            run_a.rows[0].frame_index,
            run_a.seed_res_delta.particle_state_uploads,
            run_a.seed_res_delta.particle_state_bytes_uploaded,
            TARGET_PARTICLES,
            u64::from(TARGET_PARTICLES) * 64,
            run_a.seed_res_delta.trail_ring_uploads,
            run_a.seed_res_delta.counter_resets,
            run_a.seed_res_delta.resident_seeds,
            run_a.seed_res_delta.resident_steps,
            run_a.seed_res_delta.uniform_uploads,
            run_a.seed_verification_alloc_delta.buffers_created,
            run_a.seed_verification_alloc_delta.buffer_bytes_allocated
        ),
    );
    checks.check(
        "runtime_builder_sets_particles_some",
        run_a.rows[0].particles_output_present
            && run_a.rows[capture_step - 1].particles_output_present
            && run_a.final_producer_stats.frames_emitted == steps as u64
            && run_a.final_producer_stats.last_frame_index == run_a.rows[steps - 1].frame_index as u32,
        format!(
            "seed particles_output_present={} draw_calls {} -> {}; producer frames_emitted={} last_frame_index={} (final tick {}); path=PlayerRuntime::unified_scene_input -> particles: Some",
            run_a.rows[0].particles_output_present,
            run_a.off_draw_calls,
            run_a.rows[0].draw_calls,
            run_a.final_producer_stats.frames_emitted,
            run_a.final_producer_stats.last_frame_index,
            run_a.rows[steps - 1].frame_index
        ),
    );
    let draw_calls_ok = run_a.rows[0].draw_calls == run_a.off_draw_calls + 2
        && run_a.rows[capture_step - 1].draw_calls == run_a.off_draw_calls + 2;
    checks.check(
        "two_indirect_particle_draw_calls",
        draw_calls_ok,
        format!(
            "draw_calls off={} seed={} on(step {})={}; the zero-readback GPU-only overlay still issues the two indirect particle draws",
            run_a.off_draw_calls,
            run_a.rows[0].draw_calls,
            capture_step,
            run_a.rows[capture_step - 1].draw_calls
        ),
    );

    // ---- steady frames ----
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
    });
    checks.check(
        "steady_frames_zero_gpu_alloc",
        steady_alloc_ok,
        format!(
            "{} post-seed frames: buffers_created=0, textures_created=0, bind_groups_created=0, buffer_bytes_allocated=0 (GPU-only overlay uses the cached u_final_hdr / particle pipeline)",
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
            run_a.rows[0].pipeline_counts,
            steady.len()
        ),
    );

    // ---- GPU compaction checkpoint checks ----
    let checkpoints = &run_a.checkpoints;
    let expected_at_checkpoints = |step: usize| expected_alive_after(producer_seed.seed_input(), step);
    let checkpoint_alive_ok = checkpoints.iter().all(|c| {
        c.readback.alive_count() == expected_at_checkpoints(c.step)
    });
    checks.check(
        "gpu_compaction_checkpoint_alive_matches_seed_lifetime_predicate",
        checkpoint_alive_ok && checkpoints.len() == 2,
        format!(
            "verification checkpoints {:?}: GPU compaction alive matches the independent seed-lifetime predicate",
            checkpoints
                .iter()
                .map(|c| json!({"step": c.step, "alive": c.readback.alive_count(), "expected": expected_at_checkpoints(c.step)}))
                .collect::<Vec<_>>()
        ),
    );
    let checkpoint_args_ok = checkpoints.iter().all(|c| {
        let rb = &c.readback;
        rb.args_consistent()
            && rb.particle_slots == TARGET_PARTICLES
            && rb.trail_count() == rb.alive_count()
            && rb.billboard_args == [rb.alive_count() * 6, 1, 0, 0]
            && rb.ribbon_args == [rb.trail_count() * rb.sections * 6, 1, 0, 0]
            && is_strictly_ascending_in_range(&rb.alive_indices, rb.particle_slots)
            && is_strictly_ascending_in_range(&rb.trail_indices, rb.particle_slots)
    });
    let evolves = checkpoints
        .first()
        .zip(checkpoints.last())
        .map(|(a, b)| a.step == 1 && a.readback.alive_count() == TARGET_PARTICLES
            && b.step == capture_step
            && b.readback.alive_count() < a.readback.alive_count())
        .unwrap_or(false);
    checks.check(
        "compaction_checkpoint_args_consistent_and_alive_evolves",
        checkpoint_args_ok && evolves,
        format!(
            "checkpoint alive {} -> {}; args_consistent, alive/trail index lists strictly ascending in 0..{TARGET_PARTICLES}, billboard_args=[alive*6,1,0,0], ribbon_args=[trail*sections*6,1,0,0]",
            checkpoints.first().map(|c| c.readback.alive_count()).unwrap_or(0),
            checkpoints.last().map(|c| c.readback.alive_count()).unwrap_or(0)
        ),
    );

    let comp_ok = run_a.rows.iter().all(|r| {
        r.comp_delta.alive_compaction_steps == 1
            && r.comp_delta.compaction_dispatches == 3
            && r.comp_delta.indirect_arg_cpu_uploads == 0
            && r.comp_delta.compaction_readbacks == 0
    }) && run_a.final_compaction.alive_compaction_steps == steps as u64
        && run_a.final_compaction.compaction_dispatches == 3 * steps as u64
        && run_a.final_compaction.indirect_arg_cpu_uploads == 0
        && run_a.final_compaction.compaction_readbacks == run_a.verification_compaction_readbacks;
    checks.check(
        "compaction_three_dispatches_per_step_zero_arg_uploads_no_frame_readbacks",
        comp_ok,
        format!(
            "per step frame-path delta: alive_compaction_steps=1, compaction_dispatches=3, indirect_arg_cpu_uploads=0, compaction_readbacks=0; cumulative: steps={} dispatches={} arg_uploads={} readbacks={} (only the {} explicit verification readbacks)",
            run_a.final_compaction.alive_compaction_steps,
            run_a.final_compaction.compaction_dispatches,
            run_a.final_compaction.indirect_arg_cpu_uploads,
            run_a.final_compaction.compaction_readbacks,
            run_a.verification_compaction_readbacks
        ),
    );

    // ---- verified checkpoints: distinct state + visible delta on the aligned off control ----
    let seed_checkpoint = checkpoints.iter().find(|c| c.step == 1);
    let on_checkpoint = checkpoints.iter().find(|c| c.step == capture_step);
    let distinct_verified = match (seed_checkpoint, on_checkpoint) {
        (Some(a), Some(b)) => a.sha256 != b.sha256,
        _ => false,
    };
    checks.check(
        "verified_checkpoint_hashes_progress_statefully",
        distinct_verified,
        format!(
            "verified rgba8 sha256 step 1 {} -> step {capture_step} {} (2 readback checkpoints only; intermediate frame hashes were not read back)",
            seed_checkpoint.map(|c| &c.sha256[..16]).unwrap_or("?"),
            on_checkpoint.map(|c| &c.sha256[..16]).unwrap_or("?")
        ),
    );

    let on_checkpoint = on_checkpoint.ok_or("no capture-step verification checkpoint")?;
    let diff = diff_rgba8(&off_control.aligned_pixels, &on_checkpoint.pixels);
    checks.check(
        "verified_on_frame_visible_pixel_delta",
        diff.changed_pixels > 0
            && on_checkpoint.sha256 != off_control.aligned_sha256
            && diff.total_pixels == (size as u64) * (size as u64),
        format!(
            "aligned tick {} (capture step {}, alive {}): changed_pixels={} / {} mean|delta|={:.6} max|delta|={} on_peak={} off_peak={}; off control is a never-enabled twin run through the same zero-copy frame sequence",
            on_tick,
            on_checkpoint.step,
            on_checkpoint.readback.alive_count(),
            diff.changed_pixels,
            diff.total_pixels,
            diff.mean_abs_channel_delta,
            diff.max_abs_channel_delta,
            diff.on_peak_channel,
            diff.off_peak_channel
        ),
    );

    // ---- deterministic replay ----
    let verified_hashes_match = run_c
        .checkpoints
        .iter()
        .map(|c| (&c.step, &c.sha256))
        .eq(run_a.checkpoints.iter().map(|c| (&c.step, &c.sha256)));
    let replay_ok = run_c.off_sha256 == run_a.off_sha256
        && run_c.off_again_sha256 == run_a.off_again_sha256
        && verified_hashes_match
        && run_c.rows.iter().map(|r| r.frame_index).eq(run_a.rows.iter().map(|r| r.frame_index))
        && run_c.checkpoints.iter().map(|c| c.readback.alive_count()).eq(
            run_a.checkpoints.iter().map(|c| c.readback.alive_count()),
        );
    checks.check(
        "deterministic_replay_verified_hashes",
        replay_ok,
        format!(
            "fresh PlayerRuntime + fresh producer: off sha match={}, off-again sha match={}, both verified checkpoint sha256 match={} ({} checkpoints), checkpoint alive match={}",
            run_c.off_sha256 == run_a.off_sha256,
            run_c.off_again_sha256 == run_a.off_again_sha256,
            verified_hashes_match,
            run_c.checkpoints.len(),
            run_c.checkpoints.iter().map(|c| c.readback.alive_count()).eq(
                run_a.checkpoints.iter().map(|c| c.readback.alive_count())
            )
        ),
    );

    // ---- disabling must stop stepping ----
    let disable_ok = run_a.after_disable_residency == run_a.final_residency
        && run_a.final_producer_stats.frames_emitted == steps as u64
        && run_a.off_again_tick == run_a.rows[steps - 1].frame_index + 2;
    checks.check(
        "disabled_frames_do_not_step_or_emit_particles",
        disable_ok,
        format!(
            "after disabling, 2 off frames: residency unchanged (resident_steps={} == {}), producer frames_emitted={} (== steps), off-again tick {}",
            run_a.after_disable_residency.resident_steps,
            run_a.final_residency.resident_steps,
            run_a.final_producer_stats.frames_emitted,
            run_a.off_again_tick
        ),
    );
    let off_matches = run_a.off_again_pixels == off_control.final_pixels
        && run_a.off_again_sha256 == off_control.final_sha256;
    checks.check(
        "effect_off_again_matches_same_tick_control",
        off_matches,
        format!(
            "tick {} after disabling equals the never-enabled twin at the same tick (rgba8 sha {} == {})",
            run_a.off_again_tick,
            &run_a.off_again_sha256[..16],
            &off_control.final_sha256[..16]
        ),
    );

    // ---- saves / receipt ----
    let off_png = out_dir.join("capture-off.png");
    let off_control_png = out_dir.join("capture-off-control.png");
    let seed_checkpoint = checkpoints.iter().find(|c| c.step == 1);
    let on_png = out_dir.join("capture-on.png");
    let diff_png = out_dir.join("capture-on-minus-off.png");
    save_png(&off_png, size, size, &run_a.off_pixels)?;
    save_png(&off_control_png, size, size, &off_control.aligned_pixels)?;
    save_png(&on_png, size, size, &on_checkpoint.pixels)?;
    if let Some(seed) = seed_checkpoint {
        save_png(&out_dir.join("capture-on-step01.png"), size, size, &seed.pixels)?;
    }
    save_diff_png_rgba8(
        &diff_png,
        size,
        size,
        &off_control.aligned_pixels,
        &on_checkpoint.pixels,
    )?;

    let all_pass = checks.all_pass();
    let step_rows_json: Vec<Value> = run_a.rows.iter().map(FrameRow::to_json).collect();
    let checkpoints_json: Vec<Value> = run_a
        .checkpoints
        .iter()
        .map(|c| {
            json!({
                "step": c.step,
                "frame_index": c.frame_index,
                "rgba8_sha256": c.sha256,
                "alive_count": c.readback.alive_count(),
                "trail_count": c.readback.trail_count(),
                "billboard_args": c.readback.billboard_args,
                "ribbon_args": c.readback.ribbon_args,
                "particle_slots": c.readback.particle_slots,
                "sections": c.readback.sections,
                "args_consistent": c.readback.args_consistent(),
                "alive_indices_strictly_ascending_in_range": is_strictly_ascending_in_range(&c.readback.alive_indices, c.readback.particle_slots),
                "trail_indices_strictly_ascending_in_range": is_strictly_ascending_in_range(&c.readback.trail_indices, c.readback.particle_slots),
                "expected_alive_from_seed_lifetimes": expected_alive_after(producer_seed.seed_input(), c.step),
                "verification_map_batches": c.verification_map_batches,
                "verification_mapped_buffers": c.verification_mapped_buffers,
                "verification_compaction_delta": compaction_metrics_json(c.verification_compaction_delta),
                "verification_gpu_alloc_delta": alloc_json(c.verification_gpu_alloc_delta),
            })
        })
        .collect();

    let wall_stats = timing_summary(&run_a.wall_ms);
    let steady_wall: Vec<f64> = run_a.rows[1..]
        .iter()
        .map(|r| r.zero_copy_frame_wall_ms)
        .collect();
    let steady_wall_stats = timing_summary(&steady_wall);
    let seed_wall = run_a.rows[0].zero_copy_frame_wall_ms;

    let blocking_steady_wall: Vec<f64> = blocking.rows[1..].iter().map(|r| r.wall_ms).collect();
    let blocking_steady_stats = timing_summary(&blocking_steady_wall);
    let blocking_maps: Vec<u64> = blocking.rows.iter().map(|r| r.map_batches).collect();
    let blocking_maps_steady: Vec<u64> = blocking.rows[1..].iter().map(|r| r.map_batches).collect();
    let blocking_buffers: Vec<u64> = blocking.rows.iter().map(|r| r.mapped_buffers).collect();
    let zero_copy_maps: Vec<u64> = run_a
        .rows
        .iter()
        .map(|r| r.blocking_map_batches_during_frame)
        .collect();

    let final_checkpoint = run_a.checkpoints.iter().find(|c| c.step == steps);
    let blocking_map_summary = u64_summary(&blocking_maps);

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": format!("Wave L G4n — 100k PlayerRuntime readback-free unified frame path: render_scene_unified_zero_copy -> ZeroCopyViewportBridge GPU target, {steps} timed steps, occasional verification readbacks outside the frame window"),
        "status": if all_pass { "pass" } else { "fail" },
        "adapter": adapter,
        "adapter_info": adapter_info,
        "hardware_accelerated": hardware,
        "view": {
            "width": size,
            "height": size,
            "runtime_entrypoint": "PlayerRuntime::render_offscreen_unified_zero_copy",
            "frame_input_builder": "PlayerRuntime::unified_scene_input",
            "target": "ZeroCopyViewportBridge: Rgba8Unorm GPU texture (same device), tonemap resolve copied GPU->GPU",
            "readback_mode": "UnifiedReadbackMode::ZeroCopyGpuOnly",
            "producer_owner": "PlayerRuntime.continuum_particles: Option<ContinuumParticleProducer>",
            "scene": "IrScene: EffectStage(Node3D), FloorSlab(MeshInstance3D), Key(DirectionalLight3D), ProofCamera(Camera3D)",
            "camera": {"eye": [0.0, 0.55, 3.6], "target": [0.0, 0.2, 0.0], "fov_y_deg": 45.0},
            "clock": "PlayerRuntime::step_frame(1/60) before every render; config.frame_index = tick_count; config.time_seconds = tick_count / 60",
        },
        "recipe": {
            "id": producer_seed.recipe_id(),
            "asset_id": producer_seed.recipe().asset_id.clone(),
            "schema": CONTINUUM_RECIPE_SCHEMA,
            "format_version": producer_seed.recipe().format_version,
            "seed": producer_seed.recipe().seed,
            "particle_count": producer_seed.particle_count(),
            "dt_seconds": producer_seed.recipe().dt_seconds,
            "trail_capacity": producer_seed.trail_capacity(),
            "ribbon_sections": producer_seed.recipe().ribbon.sections,
            "budget_tier": producer_seed.recipe().budget.tier,
            "budget_particle_cap": producer_seed.recipe().budget.particle_cap,
            "sha256": recipe_sha,
            "source": "embedded: docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json",
            "ir_recipe_matches_on_disk": recipe_matches_on_disk,
            "note": "same validated 100k runtime recipe as the Wave I G4i receipt; only the render/readback entrypoint differs in this proof",
        },
        "producer": {
            "type": "foreplay_player::continuum_producer::ContinuumParticleProducer",
            "attached_once_before_off_warmup": true,
            "default_disabled": true,
            "enabled_via": "PlayerRuntime::set_continuum_particle_effect_enabled(true)",
            "seed_sha256": producer_seed.seed_sha256(),
            "frames_emitted": run_a.final_producer_stats.frames_emitted,
            "last_frame_index": run_a.final_producer_stats.last_frame_index,
            "enabled_steps": steps,
            "render_radius_scale": producer_seed.render_radius_scale(),
            "seed_state_bytes": u64::from(TARGET_PARTICLES) * 64,
            "seed_trail_ring_bytes": u64::from(TARGET_PARTICLES) * 8 * 16,
        },
        "readback_free": {
            "probe": {
                "functions": [
                    "foreplay_render::gpu_scratch::blocking_readback_map_batches()",
                    "foreplay_render::gpu_scratch::blocking_readback_mapped_buffers()",
                ],
                "meaning": "process-wide count of non-empty map_and_wait_read_buffers() calls (and buffers mapped) since process start",
                "probe_batches_at_run_a_start": run_a.probe_batches_at_start,
                "probe_batches_at_run_a_end": run_a.probe_batches_at_end,
                "probe_batches_delta_run_a": probe_delta,
            },
            "timed_frames": timed_frames,
            "timed_frame_map_batches_total": run_a.timed_frame_map_batches,
            "timed_frame_mapped_buffers_total": run_a.timed_frame_mapped_buffers,
            "per_step_timed_frame_map_batches": zero_copy_maps,
            "timed_zero_copy_frames_from_aligned_off_control": off_control.timed_frame_map_batches,
            "verification": {
                "bridge_readbacks": run_a.verification_bridge_readbacks,
                "compaction_readbacks": run_a.verification_compaction_readbacks,
                "verification_map_batches_total": run_a.verification_map_batches,
                "verification_mapped_buffers_total": run_a.verification_mapped_buffers,
                "checkpoint_steps": run_a.checkpoints.iter().map(|c| c.step).collect::<Vec<_>>(),
                "outside_timed_window": true,
                "note": "bridge readback_rgba8 (1 map batch / 1 buffer) after warm-up, after step 1, after the capture step, after off-again; compaction readback (1 batch / 4 buffers) after step 1 and the capture step",
            },
            "output_cpu_vectors_empty_every_frame": no_cpu_pixels,
            "zero_copy_gpu_only_overlay": "after the GPU HDR combine, the existing cached particle/ribbon indirect pipelines additive-blend directly onto u_final_hdr (Rgba16Float RENDER_ATTACHMENT) after a readback-free GPU-only particle overlay stage; no staging buffer, no CPU composition",
        },
        "seed": {
            "frame_index": run_a.rows[0].frame_index,
            "residency_delta": residency_json(run_a.seed_res_delta),
            "compaction_metrics_delta": compaction_metrics_json(run_a.seed_comp_delta),
            "gpu_alloc_delta": alloc_json(run_a.seed_alloc_delta),
            "verification_gpu_alloc_delta": alloc_json(run_a.seed_verification_alloc_delta),
            "draw_calls": run_a.rows[0].draw_calls,
            "particles_output_present": run_a.rows[0].particles_output_present,
            "alive_after_seed_step": run_a.checkpoints[0].readback.alive_count(),
        },
        "off": {
            "frame_index": run_a.off_tick,
            "rgba8_sha256": run_a.off_sha256,
            "draw_calls": run_a.off_draw_calls,
            "particles_output_present": run_a.off_particles_output_present,
            "particle_residency_metrics": Value::Null,
        },
        "on": {
            "step": on_checkpoint.step,
            "frame_index": on_checkpoint.frame_index,
            "alive_count": on_checkpoint.readback.alive_count(),
            "rgba8_sha256": on_checkpoint.sha256,
            "draw_calls": run_a.rows[capture_step - 1].draw_calls,
            "particles_output_present": run_a.rows[capture_step - 1].particles_output_present,
        },
        "final": {
            "step": steps,
            "frame_index": run_a.rows[steps - 1].frame_index,
            "verified": final_checkpoint.is_some(),
            "alive_count": final_checkpoint.map(|c| c.readback.alive_count()).unwrap_or(0),
            "rgba8_sha256": final_checkpoint.map(|c| c.sha256.clone()),
            "draw_calls": run_a.rows[steps - 1].draw_calls,
        },
        "verified_checkpoints": checkpoints_json,
        "step_rows": step_rows_json,
        "final_residency": residency_json(run_a.final_residency),
        "final_compaction_metrics": compaction_metrics_json(run_a.final_compaction),
        "gpu_alloc_before_enable": alloc_json(run_a.alloc_before_enable),
        "enabled_window_gpu_alloc_delta": alloc_json(
            run_a.final_alloc_after_all_verification.delta_since(run_a.alloc_before_enable)
        ),
        "after_disable_gpu_alloc": alloc_json(run_a.after_disable_alloc),
        "off_control": {
            "frame_index": on_tick,
            "rgba8_sha256": off_control.aligned_sha256,
            "draw_calls": off_control.aligned_draw_calls,
            "particles_output_present": off_control.aligned_particles_output_present,
            "never_enabled_twin": true,
            "timed_frame_map_batches": off_control.timed_frame_map_batches,
        },
        "pixel_diff": {
            "source": "LDR Rgba8Unorm with verified 8-bit channels; aligned same-tick off control (never-enabled twin) vs capture-step on",
            "capture_step": capture_step,
            "alive_at_capture": on_checkpoint.readback.alive_count(),
            "changed_pixels": diff.changed_pixels,
            "total_pixels": diff.total_pixels,
            "mean_abs_channel_delta": diff.mean_abs_channel_delta,
            "max_abs_channel_delta": diff.max_abs_channel_delta,
            "on_peak_channel": diff.on_peak_channel,
            "off_peak_channel": diff.off_peak_channel,
            "threshold": "any channel differs (delta > 0)",
            "attribution": "aligned same-tick never-enabled twin runtime vs runtime with the Continuum producer enabled, both through the zero-readback entrypoint",
        },
        "deterministic_replay": {
            "verified_checkpoint_sha256_matches": verified_hashes_match,
            "off_sha256_matches": run_c.off_sha256 == run_a.off_sha256,
            "off_again_sha256_matches": run_c.off_again_sha256 == run_a.off_again_sha256,
            "checkpoint_alive_matches": run_c.checkpoints.iter().map(|c| c.readback.alive_count()).eq(
                run_a.checkpoints.iter().map(|c| c.readback.alive_count())
            ),
            "hash_scope": "only the two verified checkpoint frames per run (step 1 and capture step) plus off / off-again were read back and hashed",
        },
        "off_again": {
            "frame_index": run_a.off_again_tick,
            "rgba8_sha256": run_a.off_again_sha256,
            "matches_same_tick_off_control": off_matches,
        },
        "timing": {
            "zero_copy_wall_ms_per_timed_frame": run_a.wall_ms,
            "zero_copy_wall_summary_ms": wall_stats,
            "zero_copy_seed_frame_wall_ms": seed_wall,
            "zero_copy_steady_frames_wall_summary_ms": steady_wall_stats,
            "blocking_capture_steady_frames_wall_summary_ms": blocking_steady_stats,
            "blocking_capture_per_step_map_batches": blocking_maps,
            "blocking_capture_per_step_mapped_buffers": blocking_buffers,
            "blocking_capture_steady_map_batches_summary": u64_summary(&blocking_maps_steady),
            "zero_copy_per_step_map_batches": zero_copy_maps,
            "note": "CPU wall around the single render call (step_frame excluded). zero_copy wall includes the producer frame_input clone (19.2 MB) and per-step trail scratch copy; it excludes verification readbacks and step_frame. BlockingCapture wall includes its blocking pixel readback and its CPU composition / extra blocking-only stages (SSGI, SSR, SSS, fog, TAA, decals). These are NOT equal-workload numbers and NOT GPU timing; no 60 Hz claim.",
            "gpu_full_frame_timing": "NOT_MEASURED — no GPU timestamp / presentation number is claimed in this proof",
            "gpu_particle_compute_timing_for_this_path": "NOT_MEASURED — step_resident is untimed here",
        },
        "comparison_to_blocking_capture": {
            "same_recipe_and_steps": true,
            "same_runtime_entry_family_and_scene": true,
            "valid_wall_comparison": "only as host CPU wall around the entrypoint (see timing.note); not a GPU or equal-content comparison",
            "valid_map_comparison": "YES: per-frame blocking map batches zero-copy=0 vs BlockingCapture>0 (same probe/same runtime)",
            "blocking_capture_capture_step_rgba8_sha256": blocking.capture_sha256,
            "zero_copy_capture_step_rgba8_sha256": on_checkpoint.sha256,
            "capture_step_pixels_identical": blocking.capture_sha256 == on_checkpoint.sha256,
            "pixel_parity_note": "zero-copy skips the optional blocking-only post effects (SSGI/SSR/SSS/fog/TAA/decals/gdshader), so identical pixels are not expected unless those stages are no-ops for this scene",
            "blocking_capture_frame_draw_calls": blocking.rows[capture_step - 1].draw_calls,
            "zero_copy_frame_draw_calls": run_a.rows[capture_step - 1].draw_calls,
        },
        "captures": {
            "off_png": off_png.display().to_string(),
            "off_control_png": off_control_png.display().to_string(),
            "on_step01_png": out_dir.join("capture-on-step01.png").display().to_string(),
            "on_png": on_png.display().to_string(),
            "on_minus_off_png": diff_png.display().to_string(),
        },
        "checks": checks.to_json(),
        "not_claimed": [
            "GPU timing or 60 Hz presentation: NOT_MEASURED",
            "BlockingCapture pixel parity: the zero-copy mode skips blocking-only optional post effects; the measured map count is the valid comparison",
            "per-step (all 24) pixel hashes: only verification checkpoints (step 1 and capture step) were read back; intermediate hashes were not read",
            "windowed present/swapchain: the bridge target is an offscreen same-device GPU texture, not a window surface; no present command buffer",
            "editor/catalog/cook/registry/scene-node binding for the 100k recipe: none; attached/enabled through the public PlayerRuntime API",
            "forces: AdvancedParticleSimInput carries gravity+drag only; spawn/burst channel and persistent sub-emitters are not exercised",
            "Tessera / nanite / ContinuumWorld / Tier 0-2: untouched",
            "full C-02 closure: this closes only the readback-free frame-path evidence (G4n); other C-02 gates stay as recorded in the Wave K dossier",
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
        "zero-copy frames: {} timed; blocking map batches in timed frames={} mapped buffers={}",
        timed_frames, run_a.timed_frame_map_batches, run_a.timed_frame_mapped_buffers
    );
    println!(
        "verification: {} bridge + {} compaction readbacks; probe delta={} accounted={}",
        run_a.verification_bridge_readbacks,
        run_a.verification_compaction_readbacks,
        probe_delta,
        accounted
    );
    println!(
        "verified checkpoints: {:?}; aligned off->on changed_pixels={}/{} mean|delta|={:.4} max={}",
        run_a
            .checkpoints
            .iter()
            .map(|c| json!({"step": c.step, "alive": c.readback.alive_count(), "sha16": &c.sha256[..16]}))
            .collect::<Vec<_>>(),
        diff.changed_pixels,
        diff.total_pixels,
        diff.mean_abs_channel_delta,
        diff.max_abs_channel_delta
    );
    println!(
        "zero-copy steady wall p50={:.2} p95={:.2} ms; blocking-capture steady wall p50={:.2} p95={:.2} ms (CPU wall; not equal content; not GPU timing)",
        steady_wall_stats["p50_ms"].as_f64().unwrap_or(f64::NAN),
        steady_wall_stats["p95_ms"].as_f64().unwrap_or(f64::NAN),
        blocking_steady_stats["p50_ms"].as_f64().unwrap_or(f64::NAN),
        blocking_steady_stats["p95_ms"].as_f64().unwrap_or(f64::NAN),
    );
    println!(
        "blocking-capture map batches/frame: min {} max {} mean {:.2}",
        blocking_map_summary["min"].as_u64().unwrap_or(0),
        blocking_map_summary["max"].as_u64().unwrap_or(0),
        blocking_map_summary["mean"].as_f64().unwrap_or(f64::NAN)
    );
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    if !all_pass {
        return Err("one or more checks failed".into());
    }
    println!("PASS: continuum C-02 readback-free 100k frame path");
    Ok(())
}
