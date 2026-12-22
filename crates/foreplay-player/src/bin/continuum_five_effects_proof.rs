// SPDX-License-Identifier: MPL-2.0
//! Continuum five canonical effects proof (Wave I G4j).
//!
//! Renders **all five** canonical [`foreplay_ir::ContinuumRecipe`] effects
//! (`ContinuumRecipe::canonical_effects()`: rain, splash, ember, waterfall, pollen) through
//! the **same production path** proved for ember in Wave E G1c:
//!
//! ```text
//! ContinuumRecipe::canonical_effects()[i].to_json()
//!   -> ContinuumParticleProducer::from_json_str            // load-time validation
//!   -> PlayerRuntime::attach_continuum_particle_effect     // persistent owner (once)
//!   -> PlayerRuntime::set_continuum_particle_effect_enabled(true)
//!   -> PlayerRuntime::step_frame(1/60)
//!   -> PlayerRuntime::render_offscreen_unified_hdr(w, h)
//!        -> PlayerRuntime::unified_scene_input
//!             -> ContinuumParticleProducer::frame_input -> particles: Some(seed)
//!        -> UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner::step_resident
//! ```
//!
//! The proof loops over the canonical array; no effect is named in a behavioural branch. The
//! only per-effect inputs are the authored recipe data and a generic camera framing rule:
//!
//! * **framed view (primary):** `eye = emitter.center_m + (0, 0, shell_radius_m * 2.8)`,
//!   `target = emitter.center_m`, vertical FOV 45°. Same rule for every recipe.
//! * **shared-camera (data-only matrix):** one camera frames the union of all five authored
//!   emitter spheres and is reused unchanged for all five; in that view the only difference
//!   between the five on frames is the recipe document (and the off frame is bit-identical).
//!
//! Per effect the proof captures off / seed / on, an aligned same-tick never-enabled off
//! control, the per-step HDR hashes, the resident once-upload/no-reupload metrics and a strict
//! deterministic replay. It then edits recipe data generically (colour gain, seed shift; no
//! per-effect code) and proves those edits change pixels. The five on captures are distinct.
//!
//! Not claimed: 100k particles, 60 Hz, GPU timing, editor/catalog/cook binding, or that the
//! resident runner consumes every authored force field (see README limits).
//!
//! Usage:
//!   CARGO_TARGET_DIR=/tmp/foreplay-continuum-five-effects-target \
//!     cargo run -p foreplay-player --bin continuum_five_effects_proof -- \
//!       --out docs/design/continuum-five-effects-v1 --steps 12 --size 192

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use foreplay_ir::{CONTINUUM_RECIPE_SCHEMA, ContinuumRecipe, IrScene, IrValue, NodeId};
use foreplay_player::PlayerRuntime;
use foreplay_player::continuum_producer::{ContinuumParticleProducer, ContinuumProducerStats};
use foreplay_player::runtime::create_ir_node;
use foreplay_render::gpu_particles_advanced::ParticleResidencyMetrics;
use foreplay_render::{GpuAllocMetrics, UnifiedRenderFrameOutput};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.five-effects-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.five-effects-manifest/v1";
const DT_SECONDS: f32 = 1.0 / 60.0;
const DEFAULT_SIZE: u32 = 192;
const DEFAULT_STEPS: usize = 12;
const MIN_STEPS: usize = 8;
const FOV_Y_DEG: f32 = 45.0;
/// Framed view: `eye = emitter centre + (0, 0, shell_radius_m * FRAME_DISTANCE_FACTOR)`.
/// Shared view: the same factor is applied to the radius of the union sphere of all emitters.
const FRAME_DISTANCE_FACTOR: f32 = 2.8;

/// Output labels only (directory / file names); no behavioural branch reads these strings.
/// The recipe `asset_id` is the authority and is checked against the canonical constructor order.
const EFFECT_LABELS: [&str; 5] = ["rain", "splash", "ember", "waterfall", "pollen"];
const EFFECT_ASSET_IDS: [&str; 5] = [
    "continuum.effect.rain.v1",
    "continuum.effect.splash.v1",
    "continuum.ember_shell.resident.v1",
    "continuum.effect.waterfall.v1",
    "continuum.effect.pollen.v1",
];

const USAGE: &str = "\
continuum_five_effects_proof — five canonical ContinuumRecipe effects via the production runtime path

USAGE:
    continuum_five_effects_proof [--out <dir>] [--steps <n>] [--size <n>] [--repo-root <dir>]
                                 [--skip-edits] [--skip-union] [--skip-replay]

  --out <dir>        Output directory for receipt.json, manifest.json, recipes and PNG captures
                     (default: docs/design/continuum-five-effects-v1)
  --steps <n>        Stateful resident steps after enabling, per effect (default 12, min 8)
  --size <n>         Square capture size in pixels (default 192)
  --repo-root <dir>  Repository root for source hashes in manifest.json (default: .)
  --skip-edits       Skip the data-edit (colour gain / seed shift) render runs
  --skip-union       Skip the shared-camera data-only matrix render runs
  --skip-replay      Skip the strict deterministic replay runs
  --refresh-manifest Rewrite manifest.json (hashes/check counts) from receipt.json + current files
";

// ------------------------------------------------------------------------------------------
// Camera + proof scene
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct CameraSpec {
    eye: [f32; 3],
    target: [f32; 3],
    fov_y_deg: f32,
}

impl CameraSpec {
    fn to_json(self) -> Value {
        json!({
            "eye": self.eye,
            "target": self.target,
            "fov_y_deg": self.fov_y_deg,
        })
    }
}

/// Generic, recipe-data-only framing: look at the authored emitter centre from
/// `shell_radius_m * FRAME_DISTANCE_FACTOR` along +Z. No effect name is consulted.
fn framed_camera(recipe: &ContinuumRecipe) -> CameraSpec {
    let c = recipe.emitter.center_m;
    let r = recipe.emitter.shell_radius_m;
    CameraSpec {
        eye: [c[0], c[1], c[2] + r * FRAME_DISTANCE_FACTOR],
        target: c,
        fov_y_deg: FOV_Y_DEG,
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: [f32; 3]) -> f32 {
    dot(a, a).sqrt()
}

/// True when the whole authored emitter shell sphere (centre + radius) is inside the camera's
/// vertical/horizontal half-angle (square viewport => both half-angles are FOV_Y / 2).
fn camera_contains_sphere(camera: CameraSpec, center: [f32; 3], radius: f32) -> bool {
    let to_center = sub(center, camera.eye);
    let distance = length(to_center);
    if distance <= radius {
        return true; // camera is inside the shell
    }
    let forward = sub(camera.target, camera.eye);
    let cos_sep = (dot(forward, to_center) / (length(forward) * distance)).clamp(-1.0, 1.0);
    let separation = cos_sep.acos();
    let angular_radius = (radius / distance).clamp(0.0, 1.0).asin();
    let half_fov = (camera.fov_y_deg.to_radians() * 0.5).min(1.5);
    separation + angular_radius <= half_fov - 1e-3
}

/// A single camera that frames the union of every canonical emitter sphere. Reused unchanged
/// for all five shared-camera rows, so those rows differ only by recipe document.
fn union_camera(recipes: &[ContinuumRecipe]) -> CameraSpec {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for recipe in recipes {
        for axis in 0..3 {
            let c = recipe.emitter.center_m[axis];
            let r = recipe.emitter.shell_radius_m;
            min[axis] = min[axis].min(c - r);
            max[axis] = max[axis].max(c + r);
        }
    }
    let center = [
        (min[0] + max[0]) * 0.5,
        (min[1] + max[1]) * 0.5,
        (min[2] + max[2]) * 0.5,
    ];
    // Smallest sphere about the AABB centre that contains every authored shell sphere.
    let radius = recipes
        .iter()
        .map(|recipe| length(sub(recipe.emitter.center_m, center)) + recipe.emitter.shell_radius_m)
        .fold(0.0_f32, f32::max);
    CameraSpec {
        eye: [
            center[0],
            center[1],
            center[2] + radius * FRAME_DISTANCE_FACTOR,
        ],
        target: center,
        fov_y_deg: FOV_Y_DEG,
    }
}

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

/// The same plain playable scene as the Wave E producer proof, with a caller-supplied camera.
/// Nothing here is particle-specific or effect-specific: the unified runtime builder turns these
/// nodes into the same `UnifiedRenderFrameInput` it builds for any player scene, and the recipe
/// producer is attached to the runtime separately.
fn proof_scene(camera: CameraSpec) -> IrScene {
    let mut scene = IrScene::new("ContinuumFiveEffectsProof");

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
        .insert("position".into(), IrValue::Vec3(camera.eye));
    cam.properties
        .insert("target".into(), IrValue::Vec3(camera.target));
    cam.properties
        .insert("fov".into(), IrValue::F64(camera.fov_y_deg as f64));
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

#[derive(Default, Clone, Copy)]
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

fn pixel_diff_json(d: &PixelDiff) -> Value {
    json!({
        "changed_pixels": d.changed_pixels,
        "total_pixels": d.total_pixels,
        "mean_abs_channel_delta": d.mean_abs_channel_delta,
        "max_abs_channel_delta": d.max_abs_channel_delta,
        "on_peak_channel": d.on_peak_channel,
        "off_peak_channel": d.off_peak_channel,
    })
}

fn save_png(path: &Path, width: u32, height: u32, rgba8: &[u8]) -> Result<(), String> {
    let img = image::RgbaImage::from_raw(width, height, rgba8.to_vec())
        .ok_or_else(|| "rgba8 buffer does not match width*height*4".to_string())?;
    img.save(path)
        .map_err(|e| format!("save {}: {e}", path.display()))
}

fn save_diff_png(
    path: &Path,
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
        // sqrt-tonemap so dim deltas are visible, clamp at 1.
        let v = (peak.sqrt()).min(1.0);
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

    fn check(&mut self, name: impl Into<String>, ok: bool, detail: impl Into<String>) {
        self.entries.push((name.into(), ok, detail.into()));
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
// One production runtime toggle sequence (same code for every effect)
// ------------------------------------------------------------------------------------------

#[derive(Clone)]
struct StepDigest {
    step: usize,
    frame_index: u64,
    hdr_sha256: String,
    rgba8_sha256: String,
    draw_calls: u32,
    triangles: u32,
}

struct SteadyRow {
    step: usize,
    frame_index: u64,
    alloc_delta: GpuAllocMetrics,
    res_delta: ParticleResidencyMetrics,
    pipeline_counts: [usize; 3],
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
    off_again_out: UnifiedRenderFrameOutput,
    off_again_tick: u64,
    step_digests: Vec<StepDigest>,
    off_residency_before_enable: Option<ParticleResidencyMetrics>,
    seed_alloc_delta: GpuAllocMetrics,
    seed_res_delta: ParticleResidencyMetrics,
    steady_rows: Vec<SteadyRow>,
    final_residency: ParticleResidencyMetrics,
    final_alloc: GpuAllocMetrics,
    after_disable_residency: ParticleResidencyMetrics,
    after_disable_alloc: GpuAllocMetrics,
    final_producer_stats: ContinuumProducerStats,
    wall_ms: Vec<f64>,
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

fn snapshot_metrics(rt: &mut PlayerRuntime) -> (GpuAllocMetrics, Option<ParticleResidencyMetrics>) {
    let renderer = rt.render_device.unified_renderer_mut();
    (
        renderer.gpu_alloc_metrics(),
        renderer.particle_residency_metrics(),
    )
}

fn pipeline_counts(out: &UnifiedRenderFrameOutput) -> [usize; 3] {
    [
        out.pipeline_cache_stats.render_pipeline_count,
        out.pipeline_cache_stats.compute_pipeline_count,
        out.pipeline_cache_stats.shader_module_count,
    ]
}

/// 3 off warm-up frames -> capture off -> enable -> `steps` stateful frames -> disable -> 2 off
/// frames. Every frame goes through `PlayerRuntime::render_offscreen_unified_hdr`, the same
/// production path a player uses. Identical for all five recipes.
fn run_toggle_sequence(
    producer_seed: &ContinuumParticleProducer,
    scene: &IrScene,
    size: u32,
    steps: usize,
) -> Result<ToggleRun, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(scene.clone());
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
    rt.attach_continuum_particle_effect(producer_seed.clone());
    let mut wall_ms = Vec::new();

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
    let off_out: UnifiedRenderFrameOutput = off_out.ok_or("no off capture")?;
    let (alloc_before_enable, off_residency_before_enable) = snapshot_metrics(&mut rt);

    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("no Continuum producer attached".into());
    }

    let mut prev_alloc = alloc_before_enable;
    let mut prev_res = ParticleResidencyMetrics::default();
    let mut step_digests = Vec::with_capacity(steps);
    let mut steady_rows = Vec::with_capacity(steps.saturating_sub(1));
    let mut seed_out = None;
    let mut seed_tick = 0u64;
    let mut on_out = None;
    let mut on_tick = 0u64;
    let mut seed_alloc_delta = GpuAllocMetrics::default();
    let mut seed_res_delta = ParticleResidencyMetrics::default();
    let mut final_residency = ParticleResidencyMetrics::default();
    let mut final_alloc = GpuAllocMetrics::default();

    for step in 1..=steps {
        let (out, ms, tick) = tick_and_render(&mut rt, size)?;
        wall_ms.push(ms);
        let (alloc, res_now) = snapshot_metrics(&mut rt);
        let res = res_now.ok_or("particle runner missing after an enabled frame")?;
        let alloc_delta = alloc.delta_since(prev_alloc);
        let res_delta = residency_delta(res, prev_res);

        step_digests.push(StepDigest {
            step,
            frame_index: tick,
            hdr_sha256: hdr_digest(&out),
            rgba8_sha256: rgba8_digest(&out),
            draw_calls: out.telemetry.draw_calls,
            triangles: out.telemetry.triangles,
        });

        if step == 1 {
            seed_alloc_delta = alloc_delta;
            seed_res_delta = res_delta;
            seed_tick = tick;
            seed_out = Some(out.clone());
        } else {
            steady_rows.push(SteadyRow {
                step,
                frame_index: tick,
                alloc_delta,
                res_delta,
                pipeline_counts: pipeline_counts(&out),
            });
        }
        if step == steps {
            on_tick = tick;
            on_out = Some(out);
        }
        prev_alloc = alloc;
        prev_res = res;
        final_residency = res;
        final_alloc = alloc;
    }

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

    let (after_disable_alloc, after_disable_residency_now) = snapshot_metrics(&mut rt);
    let after_disable_residency =
        after_disable_residency_now.ok_or("particle runner vanished after disabling")?;
    let final_producer_stats = rt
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
        off_again_out: off_again_out.ok_or("no off-again capture")?,
        off_again_tick,
        step_digests,
        off_residency_before_enable,
        seed_alloc_delta,
        seed_res_delta,
        steady_rows,
        final_residency,
        final_alloc,
        after_disable_residency,
        after_disable_alloc,
        final_producer_stats,
        wall_ms,
    })
}

/// Same frame sequence on a fresh runtime with the producer attached but disabled the whole
/// time: the aligned same-tick off control for the pixel diff.
fn run_off_control(
    producer_seed: &ContinuumParticleProducer,
    scene: &IrScene,
    size: u32,
    total_frames: usize,
    capture_frames: &[usize],
) -> Result<Vec<UnifiedRenderFrameOutput>, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(scene.clone());
    rt.attach_continuum_particle_effect(producer_seed.clone());
    let mut captures = Vec::new();
    for i in 1..=total_frames {
        let (out, _ms, _tick) = tick_and_render(&mut rt, size)?;
        if capture_frames.contains(&i) {
            captures.push(out);
        }
    }
    Ok(captures)
}

fn step_digests_json(run: &ToggleRun) -> Value {
    Value::Array(
        run.step_digests
            .iter()
            .map(|d| {
                json!({
                    "step": d.step,
                    "frame_index": d.frame_index,
                    "hdr_sha256": d.hdr_sha256,
                    "rgba8_sha256": d.rgba8_sha256,
                    "draw_calls": d.draw_calls,
                    "triangles": d.triangles,
                })
            })
            .collect(),
    )
}

fn steady_rows_json(run: &ToggleRun) -> Value {
    Value::Array(
        run.steady_rows
            .iter()
            .map(|r| {
                json!({
                    "resident_step": r.step,
                    "frame_index": r.frame_index,
                    "gpu_alloc_delta": alloc_json(r.alloc_delta),
                    "residency_delta": residency_json(r.res_delta),
                    "pipeline_counts": {
                        "render_pipeline_count": r.pipeline_counts[0],
                        "compute_pipeline_count": r.pipeline_counts[1],
                        "shader_module_count": r.pipeline_counts[2],
                    },
                })
            })
            .collect(),
    )
}

// ------------------------------------------------------------------------------------------
// Data edits (generic recipe mutation; no per-effect code)
// ------------------------------------------------------------------------------------------

const DATA_EDIT_NAMES: [&str; 2] = ["color_gain_x2_5", "seed_plus_one"];
const DATA_EDIT_CHANGES: [&str; 2] = [
    "emitter.color_linear[0..3] *= 2.5",
    "seed = seed.wrapping_add(1)",
];

fn apply_data_edit(recipe: &ContinuumRecipe, edit: &str) -> Result<ContinuumRecipe, String> {
    let mut edited = recipe.clone();
    match edit {
        "color_gain_x2_5" => {
            for channel in &mut edited.emitter.color_linear {
                *channel *= 2.5;
            }
        }
        "seed_plus_one" => {
            edited.seed = edited.seed.wrapping_add(1);
        }
        other => return Err(format!("unknown data edit {other:?}")),
    }
    edited
        .validate()
        .map_err(|e| format!("edited recipe invalid: {e}"))?;
    Ok(edited)
}

struct EditRun {
    name: &'static str,
    change: &'static str,
    recipe_sha256: String,
    seed_sha256: String,
    on_hdr_sha256: String,
    on_rgba8_sha256: String,
    on_peak_channel: f32,
    diff_vs_canonical_on: PixelDiff,
    diff_vs_off_control: PixelDiff,
    recipe_document: String,
}

struct EffectRecord {
    index: usize,
    label: &'static str,
    recipe: ContinuumRecipe,
    recipe_sha256: String,
    seed_sha256: String,
    camera: CameraSpec,
    run: ToggleRun,
    replay: Option<ToggleRun>,
    control_off: UnifiedRenderFrameOutput,
    control_aligned: UnifiedRenderFrameOutput,
    control_final: UnifiedRenderFrameOutput,
    diff: PixelDiff,
    edits: Vec<EditRun>,
}

struct UnionRow {
    index: usize,
    label: &'static str,
    asset_id: String,
    recipe_sha256: String,
    seed_sha256: String,
    run: ToggleRun,
    diff: PixelDiff,
}

fn hash_file(path: &Path) -> Result<(u64, String), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok((bytes.len() as u64, sha256_hex(&bytes)))
}

fn git_head(repo_root: &Path) -> String {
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

fn collect_evidence(root: &Path, dir: &Path, acc: &mut Vec<Value>) -> Result<(), Box<dyn Error>> {
    let mut entries = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            collect_evidence(root, &path, acc)?;
        } else if path.is_file() {
            let name = path
                .strip_prefix(root)?
                .to_string_lossy()
                .replace('\\', "/");
            if name == "manifest.json" {
                continue;
            }
            let (bytes, sha) = hash_file(&path)?;
            acc.push(json!({"path": name, "bytes": bytes, "sha256": sha}));
        }
    }
    Ok(())
}

fn write_manifest(
    out_dir: &Path,
    repo_root: &Path,
    canonical: &[ContinuumRecipe],
    recipe_docs: &[String],
    checks_total: usize,
    checks_passed: usize,
    steps: usize,
    size: u32,
) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    collect_evidence(out_dir, out_dir, &mut evidence)?;
    evidence.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));

    let source_rel = [
        "crates/foreplay-player/src/bin/continuum_five_effects_proof.rs",
        "crates/foreplay-player/src/continuum_producer.rs",
        "crates/foreplay-player/src/runtime.rs",
        "crates/foreplay-player/src/lib.rs",
        "crates/foreplay-ir/src/continuum_recipe.rs",
        "crates/foreplay-ir/src/lib.rs",
        "crates/foreplay-render/src/gpu_particles_advanced.rs",
        "crates/foreplay-render/src/unified_pipeline.rs",
        "docs/design/continuum-tessera-ir-recipes-v1/README.md",
        "docs/design/continuum-ir-recipe-consumer-v1/README.md",
        "docs/design/continuum-tessera-closure-board.md",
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

    let mut recipes = Vec::new();
    for (index, recipe) in canonical.iter().enumerate() {
        recipes.push(json!({
            "canonical_index": index,
            "label": EFFECT_LABELS[index],
            "asset_id": recipe.asset_id,
            "path": recipe_docs[index],
            "sha256": sha256_hex(&fs::read(out_dir.join(&recipe_docs[index]))?),
            "particle_count": recipe.particle_count,
            "trail_capacity": recipe.trail_capacity,
        }));
    }

    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "slice": "Wave I G4j — five canonical ContinuumRecipe effects through the production PlayerRuntime -> ContinuumParticleProducer -> unified renderer path",
        "board": "docs/design/continuum-tessera-closure-board.md (Wave I G4j)",
        "base_commit": git_head(repo_root),
        "generated_by": format!(
            "CARGO_TARGET_DIR=/tmp/foreplay-continuum-five-effects-target cargo run -p foreplay-player --bin continuum_five_effects_proof -- --out docs/design/continuum-five-effects-v1 --steps {steps} --size {size}"
        ),
        "parameters": {
            "steps": steps,
            "size": size,
            "fov_y_deg": FOV_Y_DEG,
            "frame_distance_factor": FRAME_DISTANCE_FACTOR,
            "framed_camera_rule": "eye = recipe.emitter.center_m + (0, 0, recipe.emitter.shell_radius_m * 2.8); target = recipe.emitter.center_m; fov_y_deg = 45",
            "shared_camera_rule": "one camera framing the union sphere of the five authored emitter shells, reused unchanged for all five",
            "effect_specific_code_branches": 0,
        },
        "recipe_schema": CONTINUUM_RECIPE_SCHEMA,
        "canonical_recipes": recipes,
        "evidence_files": evidence,
        "source_files": source,
        "checks": {"total": checks_total, "passed": checks_passed},
        "verify": "for each entry in evidence_files/source_files/canonical_recipes, sha256(file) == sha256 field",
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
            eprintln!("continuum_five_effects_proof: FAIL: {err}");
            std::process::exit(1);
        }
    }
}

/// Rebuild `manifest.json` from the receipt's parameters/check counts and the files currently
/// in the output directory. Used after the README is written so the manifest hash list covers
/// the final documentation too; it does not re-render or touch `receipt.json`.
fn refresh_manifest_only(out_dir: &Path, repo_root: &Path) -> Result<(), Box<dyn Error>> {
    let receipt: Value = serde_json::from_slice(&fs::read(out_dir.join("receipt.json"))?)?;
    let steps = receipt["parameters"]["steps"]
        .as_u64()
        .ok_or("receipt.parameters.steps missing")? as usize;
    let size = receipt["parameters"]["size"]
        .as_u64()
        .ok_or("receipt.parameters.size missing")? as u32;
    let checks_total = receipt["checks_total"]
        .as_u64()
        .ok_or("receipt.checks_total missing")? as usize;
    let checks_passed = receipt["checks_passed"]
        .as_u64()
        .ok_or("receipt.checks_passed missing")? as usize;
    let recipe_docs: Vec<String> = receipt["recipes"]
        .as_array()
        .ok_or("receipt.recipes missing")?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or("receipt.recipes entry is not a string")
        })
        .collect::<Result<_, _>>()?;
    let canonical = ContinuumRecipe::canonical_effects();
    let adapter = receipt["adapter"].as_str().unwrap_or("");
    println!("refreshing manifest for {adapter}: {checks_passed}/{checks_total} checks");
    write_manifest(
        out_dir,
        repo_root,
        &canonical,
        &recipe_docs,
        checks_total,
        checks_passed,
        steps,
        size,
    )
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut out_dir = PathBuf::from("docs/design/continuum-five-effects-v1");
    let mut steps: usize = DEFAULT_STEPS;
    let mut size: u32 = DEFAULT_SIZE;
    let mut repo_root = PathBuf::from(".");
    let mut skip_edits = false;
    let mut skip_union = false;
    let mut skip_replay = false;
    let mut refresh_manifest = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().ok_or("--out needs a value")?),
            "--steps" => steps = args.next().ok_or("--steps needs a value")?.parse()?,
            "--size" => size = args.next().ok_or("--size needs a value")?.parse()?,
            "--repo-root" => {
                repo_root = PathBuf::from(args.next().ok_or("--repo-root needs a value")?)
            }
            "--skip-edits" => skip_edits = true,
            "--skip-union" => skip_union = true,
            "--skip-replay" => skip_replay = true,
            "--refresh-manifest" => refresh_manifest = true,
            "--help" | "-h" => {
                println!("{USAGE}");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other:?}\n{USAGE}").into()),
        }
    }
    if refresh_manifest {
        return refresh_manifest_only(&out_dir, &repo_root);
    }
    if steps < MIN_STEPS {
        return Err(format!("--steps must be at least {MIN_STEPS}").into());
    }
    if size < 32 {
        return Err("--size must be at least 32".into());
    }
    fs::create_dir_all(out_dir.join("recipes"))?;

    // ---- canonical data: the five recipes are the only per-effect input ----
    let canonical = ContinuumRecipe::canonical_effects();
    if canonical.len() != 5 {
        return Err("ContinuumRecipe::canonical_effects() must return five recipes".into());
    }
    for (index, recipe) in canonical.iter().enumerate() {
        if recipe.asset_id != EFFECT_ASSET_IDS[index] {
            return Err(format!(
                "canonical_effects()[{index}] asset_id {:?} does not match expected {:?}",
                recipe.asset_id, EFFECT_ASSET_IDS[index]
            )
            .into());
        }
    }

    let mut recipe_docs = Vec::with_capacity(canonical.len());
    let mut producers: Vec<ContinuumParticleProducer> = Vec::with_capacity(canonical.len());
    let mut recipe_shas = Vec::with_capacity(canonical.len());

    for (index, recipe) in canonical.iter().enumerate() {
        let label = EFFECT_LABELS[index];
        let json = recipe.to_json()?;
        let sha = sha256_hex(json.as_bytes());
        let parsed = ContinuumRecipe::from_json(&json)?;
        if &parsed != recipe {
            return Err(
                format!("{label}: canonical JSON does not roundtrip to the same recipe").into(),
            );
        }
        let producer = ContinuumParticleProducer::from_json_str(&json)
            .map_err(|e| format!("{label}: producer rejected canonical JSON: {e}"))?;
        if producer.recipe() != recipe {
            return Err(format!("{label}: producer recipe differs from canonical recipe").into());
        }
        let doc = format!("recipes/{label}.json");
        fs::write(out_dir.join(&doc), &json)?;
        println!(
            "recipe[{index}] {label}: {} particles={} trail={} sections={} sha={}",
            recipe.asset_id,
            recipe.particle_count,
            recipe.trail_capacity,
            recipe.ribbon.sections,
            &sha[..16]
        );
        recipe_docs.push(doc);
        recipe_shas.push(sha);
        producers.push(producer);
    }

    let mut checks = Checks::new();
    let mut records: Vec<EffectRecord> = Vec::new();
    let mut adapter = String::new();
    let mut hardware = false;
    let mut adapter_info: Option<Value> = None;

    // ---- primary pass: per-effect recipe-framed view (generic framing rule) ----
    for (index, recipe) in canonical.iter().enumerate() {
        let label = EFFECT_LABELS[index];
        let camera = framed_camera(recipe);
        let scene = proof_scene(camera);
        let producer = &producers[index];
        println!(
            "framed[{index}] {label}: eye={:?} target={:?}",
            camera.eye, camera.target
        );

        let run = run_toggle_sequence(producer, &scene, size, steps)?;
        if index == 0 {
            adapter = run.adapter.clone();
            hardware = run.hardware;
            adapter_info = run.adapter_info.clone();
        }
        let total_frames = run.wall_ms.len();
        let captures = [run.off_tick as usize, run.on_tick as usize, total_frames];
        let control = run_off_control(producer, &scene, size, total_frames, &captures)?;
        let control_off = control[0].clone();
        let control_aligned = control[1].clone();
        let control_final = control[2].clone();
        let diff = diff_hdr(&control_aligned.hdr_rgba32f, &run.on_out.hdr_rgba32f);

        let replay = if skip_replay {
            None
        } else {
            Some(run_toggle_sequence(producer, &scene, size, steps)?)
        };

        // captures
        let dir = out_dir.join(label);
        fs::create_dir_all(&dir)?;
        save_png(&dir.join("capture-off.png"), size, size, &run.off_out.rgba8)?;
        save_png(
            &dir.join("capture-off-control.png"),
            size,
            size,
            &control_aligned.rgba8,
        )?;
        save_png(
            &dir.join("capture-on-step01.png"),
            size,
            size,
            &run.seed_out.rgba8,
        )?;
        save_png(&dir.join("capture-on.png"), size, size, &run.on_out.rgba8)?;
        save_diff_png(
            &dir.join("capture-on-minus-off.png"),
            size,
            size,
            &control_aligned.hdr_rgba32f,
            &run.on_out.hdr_rgba32f,
        )?;

        // ---- generic data edits: change recipe data, rerun the same toggle sequence ----
        let mut edits = Vec::new();
        if !skip_edits {
            for (edit_index, edit_name) in DATA_EDIT_NAMES.iter().enumerate() {
                let edited =
                    apply_data_edit(recipe, edit_name).map_err(|e| format!("{label}: {e}"))?;
                let edited_json = edited.to_json()?;
                let edited_sha = sha256_hex(edited_json.as_bytes());
                let edited_doc = format!("recipes/{label}.{edit_name}.json");
                fs::write(out_dir.join(&edited_doc), &edited_json)?;
                let edited_producer = ContinuumParticleProducer::from_json_str(&edited_json)
                    .map_err(|e| format!("{label}/{edit_name}: {e}"))?;
                let edit_run = run_toggle_sequence(&edited_producer, &scene, size, steps)?;
                let diff_vs_canonical =
                    diff_hdr(&run.on_out.hdr_rgba32f, &edit_run.on_out.hdr_rgba32f);
                let diff_vs_off =
                    diff_hdr(&control_aligned.hdr_rgba32f, &edit_run.on_out.hdr_rgba32f);
                let edit_on_png = dir.join(format!("capture-edit-{edit_name}-on.png"));
                let edit_diff_png =
                    dir.join(format!("capture-edit-{edit_name}-minus-canonical.png"));
                save_png(&edit_on_png, size, size, &edit_run.on_out.rgba8)?;
                save_diff_png(
                    &edit_diff_png,
                    size,
                    size,
                    &run.on_out.hdr_rgba32f,
                    &edit_run.on_out.hdr_rgba32f,
                )?;
                println!(
                    "  edit {edit_name}: {} px changed vs canonical on, mean|d|={:.6}, seed={}",
                    diff_vs_canonical.changed_pixels,
                    diff_vs_canonical.mean_abs_channel_delta,
                    &edited_producer.seed_sha256()[..12]
                );
                edits.push(EditRun {
                    name: DATA_EDIT_NAMES[edit_index],
                    change: DATA_EDIT_CHANGES[edit_index],
                    recipe_sha256: edited_sha,
                    seed_sha256: edited_producer.seed_sha256().to_string(),
                    on_hdr_sha256: hdr_digest(&edit_run.on_out),
                    on_rgba8_sha256: rgba8_digest(&edit_run.on_out),
                    on_peak_channel: diff_vs_canonical.on_peak_channel,
                    diff_vs_canonical_on: diff_vs_canonical,
                    diff_vs_off_control: diff_vs_off,
                    recipe_document: edited_doc,
                });
            }
        }

        println!(
            "framed[{index}] {label}: on={} changed={}/{} mean|d|={:.6} max|d|={:.3} on_peak={:.3}",
            &hdr_digest(&run.on_out)[..16],
            diff.changed_pixels,
            diff.total_pixels,
            diff.mean_abs_channel_delta,
            diff.max_abs_channel_delta,
            diff.on_peak_channel
        );

        records.push(EffectRecord {
            index,
            label,
            recipe: recipe.clone(),
            recipe_sha256: recipe_shas[index].clone(),
            seed_sha256: producer.seed_sha256().to_string(),
            camera,
            run,
            replay,
            control_off,
            control_aligned,
            control_final,
            diff,
            edits,
        });
    }

    // ---- per-effect checks ----
    for rec in &records {
        let label = rec.label;
        let run = &rec.run;
        let on_hdr = hdr_digest(&run.on_out);

        let roundtrip_ok = ContinuumRecipe::from_json(&rec.recipe.to_json()?)
            .map(|parsed| parsed == rec.recipe)
            .unwrap_or(false);
        checks.check(
            format!("{label}.canonical_json_roundtrip_producer"),
            roundtrip_ok,
            "ContinuumRecipe::to_json -> from_json equals the canonical struct; producer accepted the JSON document",
        );
        checks.check(
            format!("{label}.framed_off_on_pixel_delta"),
            rec.diff.changed_pixels > 0
                && on_hdr != hdr_digest(&rec.control_aligned)
                && rec.diff.on_peak_channel > rec.diff.off_peak_channel,
            format!(
                "aligned tick {}: changed_pixels={}/{} mean|delta|={:.6} max|delta|={:.3} on_peak={:.3} off_peak={:.3}",
                run.on_tick,
                rec.diff.changed_pixels,
                rec.diff.total_pixels,
                rec.diff.mean_abs_channel_delta,
                rec.diff.max_abs_channel_delta,
                rec.diff.on_peak_channel,
                rec.diff.off_peak_channel
            ),
        );
        checks.check(
            format!("{label}.framed_seed_upload_once"),
            run.seed_res_delta.particle_state_uploads == 1
                && run.seed_res_delta.trail_ring_uploads == 1
                && run.seed_res_delta.counter_resets == 1
                && run.seed_res_delta.resident_seeds == 1
                && run.seed_res_delta.resident_steps == 1
                && run.seed_res_delta.uniform_uploads == 1,
            format!(
                "seed frame tick {}: uploads={} trail={} resets={} seeds={} steps={} uniform={} bytes={}",
                run.seed_tick,
                run.seed_res_delta.particle_state_uploads,
                run.seed_res_delta.trail_ring_uploads,
                run.seed_res_delta.counter_resets,
                run.seed_res_delta.resident_seeds,
                run.seed_res_delta.resident_steps,
                run.seed_res_delta.uniform_uploads,
                run.seed_res_delta.particle_state_bytes_uploaded
            ),
        );
        let steady_state_ok = run.steady_rows.iter().all(|r| {
            r.res_delta.particle_state_uploads == 0
                && r.res_delta.trail_ring_uploads == 0
                && r.res_delta.counter_resets == 0
                && r.res_delta.resident_seeds == 0
                && r.res_delta.resident_steps == 1
                && r.res_delta.uniform_uploads == 1
                && r.res_delta.particle_state_bytes_uploaded == 0
        });
        checks.check(
            format!("{label}.framed_steady_no_state_upload"),
            steady_state_ok,
            format!(
                "{} post-seed frames: particle_state_uploads=0, trail_ring_uploads=0, counter_resets=0, resident_seeds=0, uniform_uploads=1 each",
                run.steady_rows.len()
            ),
        );
        let steady_alloc_ok = run.steady_rows.iter().all(|r| {
            r.alloc_delta.buffers_created == 0
                && r.alloc_delta.textures_created == 0
                && r.alloc_delta.bind_groups_created == 0
                && r.alloc_delta.buffer_bytes_allocated == 0
        });
        checks.check(
            format!("{label}.framed_steady_zero_gpu_alloc"),
            steady_alloc_ok,
            format!(
                "{} post-seed frames: buffers_created=0, textures_created=0, bind_groups_created=0, buffer_bytes_allocated=0",
                run.steady_rows.len()
            ),
        );
        let distinct_steps = run
            .step_digests
            .iter()
            .map(|d| d.hdr_sha256.as_str())
            .collect::<BTreeSet<_>>()
            .len();
        checks.check(
            format!("{label}.framed_stateful_progress"),
            distinct_steps >= 2
                && run.step_digests[0].hdr_sha256
                    != run.step_digests[steps - 1].hdr_sha256,
            format!(
                "{steps} enabled frames produced {distinct_steps} distinct HDR hashes (step1 {} -> step{steps} {})",
                &run.step_digests[0].hdr_sha256[..16],
                &run.step_digests[steps - 1].hdr_sha256[..16]
            ),
        );
        if let Some(replay) = &rec.replay {
            let replay_ok = hdr_digest(&replay.on_out) == on_hdr
                && rgba8_digest(&replay.on_out) == rgba8_digest(&run.on_out)
                && hdr_digest(&replay.off_out) == hdr_digest(&run.off_out)
                && replay
                    .step_digests
                    .iter()
                    .map(|d| &d.hdr_sha256)
                    .eq(run.step_digests.iter().map(|d| &d.hdr_sha256));
            checks.check(
                format!("{label}.framed_deterministic_replay"),
                replay_ok,
                "fresh PlayerRuntime + producer replay: same off hash, per-step HDR hashes, final on HDR/RGBA8",
            );
        }
        let off_control_matches = hdr_digest(&rec.control_off) == hdr_digest(&run.off_out)
            && rgba8_digest(&rec.control_off) == rgba8_digest(&run.off_out);
        checks.check(
            format!("{label}.framed_off_control_matches_runtime_off"),
            off_control_matches,
            format!(
                "twin disabled runtime at tick {} reproduces runtime off frame sha {}",
                run.off_tick,
                &hdr_digest(&rec.control_off)[..16]
            ),
        );
        let off_again_ok = run.after_disable_residency == run.final_residency
            && run.final_producer_stats.frames_emitted == steps as u64
            && run.off_again_out.particles_output.is_none();
        checks.check(
            format!("{label}.framed_disabled_frames_do_not_step"),
            off_again_ok,
            format!(
                "after disabling, 2 off frames: residency frozen at resident_steps={}, producer frames_emitted={} (== steps), particles_output_present={}",
                run.after_disable_residency.resident_steps,
                run.final_producer_stats.frames_emitted,
                run.off_again_out.particles_output.is_some()
            ),
        );
        let off_again_matches = hdr_digest(&run.off_again_out) == hdr_digest(&rec.control_final);
        checks.check(
            format!("{label}.framed_off_again_matches_same_tick_control"),
            off_again_matches,
            format!(
                "tick {} after disabling equals the never-enabled twin at the same tick",
                run.off_again_tick
            ),
        );
        for edit in &rec.edits {
            let color = edit.name == "color_gain_x2_5";
            checks.check(
                format!("{label}.data_edit_{}_changes_pixels", edit.name),
                edit.on_hdr_sha256 != on_hdr
                    && edit.diff_vs_canonical_on.changed_pixels > 0
                    && edit.diff_vs_off_control.changed_pixels > 0
                    && (!color || edit.on_peak_channel > rec.diff.on_peak_channel),
                format!(
                    "{} ({}) -> on_hdr {} differs from canonical on; changed_pixels vs canonical on={}/{} mean|d|={:.6} max|d|={:.3}",
                    edit.name,
                    edit.change,
                    &edit.on_hdr_sha256[..16],
                    edit.diff_vs_canonical_on.changed_pixels,
                    edit.diff_vs_canonical_on.total_pixels,
                    edit.diff_vs_canonical_on.mean_abs_channel_delta,
                    edit.diff_vs_canonical_on.max_abs_channel_delta
                ),
            );
        }
    }

    // ---- global checks ----
    checks.check(
        "five_canonical_asset_ids",
        canonical
            .iter()
            .map(|r| r.asset_id.clone())
            .collect::<BTreeSet<_>>()
            .len()
            == 5
            && canonical
                .iter()
                .enumerate()
                .all(|(i, r)| r.asset_id == EFFECT_ASSET_IDS[i]),
        format!(
            "{} canonical recipes: {:?}",
            canonical.len(),
            EFFECT_ASSET_IDS
        ),
    );
    checks.check(
        "five_distinct_recipe_sha256",
        recipe_shas.iter().collect::<BTreeSet<_>>().len() == 5,
        "five distinct canonical recipe JSON digests",
    );
    let seed_shas: Vec<&String> = records.iter().map(|r| &r.seed_sha256).collect();
    checks.check(
        "five_distinct_seed_sha256",
        seed_shas.iter().collect::<BTreeSet<_>>().len() == 5,
        "five distinct deterministic particle-seed digests",
    );
    let framed_on_hdrs: Vec<String> = records.iter().map(|r| hdr_digest(&r.run.on_out)).collect();
    let framed_on_rgba8: Vec<String> = records
        .iter()
        .map(|r| rgba8_digest(&r.run.on_out))
        .collect();
    checks.check(
        "five_distinct_framed_on_hdr_hashes",
        framed_on_hdrs.iter().collect::<BTreeSet<_>>().len() == 5,
        "per-effect framed on HDR hashes are all distinct",
    );
    checks.check(
        "five_distinct_framed_on_rgba8_hashes",
        framed_on_rgba8.iter().collect::<BTreeSet<_>>().len() == 5,
        "per-effect framed on RGBA8 hashes are all distinct",
    );
    checks.check(
        "five_distinct_framed_off_hdr_hashes",
        records
            .iter()
            .map(|r| hdr_digest(&r.control_aligned))
            .collect::<BTreeSet<_>>()
            .len()
            == 5,
        "the generic per-effect camera framing sees a different (empty) scene per effect, so the aligned off controls differ too",
    );

    // ---- shared-camera data-only matrix: identical scene + camera, only recipe data differs ----
    let union_camera_spec = union_camera(&canonical);
    let union_scene = proof_scene(union_camera_spec);
    let mut union_rows: Vec<UnionRow> = Vec::new();
    let mut union_off_control_hdr = String::new();
    let mut union_aligned_off_control_hdr = String::new();
    if !skip_union {
        let mut min_union_ok = true;
        let mut union_detail = Vec::new();
        for (index, recipe) in canonical.iter().enumerate() {
            let inside = camera_contains_sphere(
                union_camera_spec,
                recipe.emitter.center_m,
                recipe.emitter.shell_radius_m,
            );
            min_union_ok &= inside;
            union_detail.push(format!(
                "{}={}",
                EFFECT_LABELS[index],
                if inside { "inside" } else { "OUTSIDE" }
            ));
        }
        checks.check(
            "union_camera_contains_all_emitter_shells",
            min_union_ok,
            format!(
                "union camera eye={:?} target={:?} fov={} ; {}",
                union_camera_spec.eye,
                union_camera_spec.target,
                union_camera_spec.fov_y_deg,
                union_detail.join(", ")
            ),
        );

        let union_total = 3 + steps + 2;
        let union_control = run_off_control(
            &producers[0],
            &union_scene,
            size,
            union_total,
            &[3, 3 + steps, union_total],
        )?;
        // union_control[0] is the off frame after the 3 warm-up ticks (the same tick as each
        // row's `run.off_out`); union_control[1] is the aligned off control at the on tick.
        let union_off_early = &union_control[0];
        let union_off = &union_control[1];
        union_off_control_hdr = hdr_digest(union_off_early);
        union_aligned_off_control_hdr = hdr_digest(union_off);
        fs::create_dir_all(out_dir.join("shared-camera"))?;
        save_png(
            &out_dir.join("shared-camera").join("capture-off.png"),
            size,
            size,
            &union_off_early.rgba8,
        )?;
        save_png(
            &out_dir
                .join("shared-camera")
                .join("capture-off-control.png"),
            size,
            size,
            &union_off.rgba8,
        )?;

        for (index, recipe) in canonical.iter().enumerate() {
            let label = EFFECT_LABELS[index];
            let run = run_toggle_sequence(&producers[index], &union_scene, size, steps)?;
            let diff = diff_hdr(&union_off.hdr_rgba32f, &run.on_out.hdr_rgba32f);
            let shared_dir = out_dir.join("shared-camera");
            save_png(
                &shared_dir.join(format!("{label}-on.png")),
                size,
                size,
                &run.on_out.rgba8,
            )?;
            save_diff_png(
                &shared_dir.join(format!("{label}-on-minus-off.png")),
                size,
                size,
                &union_off.hdr_rgba32f,
                &run.on_out.hdr_rgba32f,
            )?;
            println!(
                "union[{index}] {label}: on={} changed={}/{} mean|d|={:.6}",
                &hdr_digest(&run.on_out)[..16],
                diff.changed_pixels,
                diff.total_pixels,
                diff.mean_abs_channel_delta
            );
            union_rows.push(UnionRow {
                index,
                label,
                asset_id: recipe.asset_id.clone(),
                recipe_sha256: recipe_shas[index].clone(),
                seed_sha256: producers[index].seed_sha256().to_string(),
                run,
                diff,
            });
        }

        let all_visible = union_rows.iter().all(|r| r.diff.changed_pixels > 0);
        checks.check(
            "union_camera_all_five_pixel_deltas",
            all_visible,
            format!(
                "changed_pixels per effect: {}",
                union_rows
                    .iter()
                    .map(|r| format!("{}={}", r.label, r.diff.changed_pixels))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
        let union_hdrs: Vec<String> = union_rows
            .iter()
            .map(|r| hdr_digest(&r.run.on_out))
            .collect();
        checks.check(
            "union_camera_five_distinct_on_hashes",
            union_hdrs.iter().collect::<BTreeSet<_>>().len() == 5,
            "shared camera + shared scene: the five on HDR hashes are all distinct (data-only difference)",
        );
        let union_offs_same = union_rows
            .iter()
            .all(|r| hdr_digest(&r.run.off_out) == union_off_control_hdr);
        checks.check(
            "union_camera_off_hash_matches_shared_control",
            union_offs_same,
            format!(
                "all five off frames equal the shared off control {}",
                &union_off_control_hdr[..16]
            ),
        );
    }
    // ---- receipt ----
    let all_pass = checks.all_pass();
    let effects_json: Vec<Value> = records
        .iter()
        .map(|rec| {
            let run = &rec.run;
            let replay_json = rec.replay.as_ref().map(|replay| {
                json!({
                    "on_hdr_matches": hdr_digest(&replay.on_out) == hdr_digest(&run.on_out),
                    "on_rgba8_matches": rgba8_digest(&replay.on_out) == rgba8_digest(&run.on_out),
                    "off_hdr_matches": hdr_digest(&replay.off_out) == hdr_digest(&run.off_out),
                    "per_step_hdr_matches": replay.step_digests.iter().map(|d| &d.hdr_sha256).eq(run.step_digests.iter().map(|d| &d.hdr_sha256)),
                })
            });
            json!({
                "canonical_index": rec.index,
                "label": rec.label,
                "asset_id": rec.recipe.asset_id,
                "recipe": &rec.recipe,
                "recipe_sha256": rec.recipe_sha256,
                "recipe_document": recipe_docs[rec.index],
                "seed_sha256": rec.seed_sha256,
                "particle_count": rec.recipe.particle_count,
                "trail_capacity": rec.recipe.trail_capacity,
                "ribbon_sections": rec.recipe.ribbon.sections,
                "camera": rec.camera.to_json(),
                "off": {
                    "frame_index": run.off_tick,
                    "hdr_sha256": hdr_digest(&run.off_out),
                    "rgba8_sha256": rgba8_digest(&run.off_out),
                    "draw_calls": run.off_out.telemetry.draw_calls,
                    "triangles": run.off_out.telemetry.triangles,
                    "particles_output_present": run.off_out.particles_output.is_some(),
                    "particle_residency_metrics": Value::Null,
                },
                "seed": {
                    "frame_index": run.seed_tick,
                    "residency_delta": residency_json(run.seed_res_delta),
                    "gpu_alloc_delta": alloc_json(run.seed_alloc_delta),
                    "draw_calls": run.seed_out.telemetry.draw_calls,
                    "triangles": run.seed_out.telemetry.triangles,
                    "particles_output_present": run.seed_out.particles_output.is_some(),
                },
                "on": {
                    "frame_index": run.on_tick,
                    "resident_step": steps,
                    "hdr_sha256": hdr_digest(&run.on_out),
                    "rgba8_sha256": rgba8_digest(&run.on_out),
                    "draw_calls": run.on_out.telemetry.draw_calls,
                    "triangles": run.on_out.telemetry.triangles,
                    "particles_output_present": run.on_out.particles_output.is_some(),
                },
                "on_step_digests": step_digests_json(run),
                "off_control": {
                    "frame_index": run.on_tick,
                    "hdr_sha256": hdr_digest(&rec.control_aligned),
                    "rgba8_sha256": rgba8_digest(&rec.control_aligned),
                    "draw_calls": rec.control_aligned.telemetry.draw_calls,
                    "triangles": rec.control_aligned.telemetry.triangles,
                    "matches_runtime_off": hdr_digest(&rec.control_off) == hdr_digest(&run.off_out)
                        && rgba8_digest(&rec.control_off) == rgba8_digest(&run.off_out),
                },
                "pixel_diff": {
                    "changed_pixels": rec.diff.changed_pixels,
                    "total_pixels": rec.diff.total_pixels,
                    "mean_abs_channel_delta": rec.diff.mean_abs_channel_delta,
                    "max_abs_channel_delta": rec.diff.max_abs_channel_delta,
                    "on_peak_channel": rec.diff.on_peak_channel,
                    "off_peak_channel": rec.diff.off_peak_channel,
                    "attribution": "aligned same-tick off control runtime vs runtime with the Continuum producer enabled",
                },
                "runtime_residency": {
                    "seed_residency_delta": residency_json(run.seed_res_delta),
                    "seed_gpu_alloc_delta": alloc_json(run.seed_alloc_delta),
                    "steady_frames": steady_rows_json(run),
                    "final_residency": residency_json(run.final_residency),
                    "final_gpu_alloc": alloc_json(run.final_alloc),
                    "after_disable_gpu_alloc": alloc_json(run.after_disable_alloc),
                    "after_disable_residency": residency_json(run.after_disable_residency),
                    "off_residency_before_enable": run.off_residency_before_enable.map(residency_json),
                },
                "producer": {
                    "frames_emitted": run.final_producer_stats.frames_emitted,
                    "last_frame_index": run.final_producer_stats.last_frame_index,
                },
                "off_again": {
                    "frame_index": run.off_again_tick,
                    "hdr_sha256": hdr_digest(&run.off_again_out),
                    "rgba8_sha256": rgba8_digest(&run.off_again_out),
                    "particles_output_present": run.off_again_out.particles_output.is_some(),
                    "matches_same_tick_off_control": hdr_digest(&run.off_again_out) == hdr_digest(&rec.control_final),
                    "same_tick_off_control_hdr_sha256": hdr_digest(&rec.control_final),
                },
                "deterministic_replay": replay_json,
                "data_edits": rec.edits.iter().map(|edit| json!({
                    "name": edit.name,
                    "change": edit.change,
                    "recipe_document": edit.recipe_document,
                    "recipe_sha256": edit.recipe_sha256,
                    "seed_sha256": edit.seed_sha256,
                    "on_hdr_sha256": edit.on_hdr_sha256,
                    "on_rgba8_sha256": edit.on_rgba8_sha256,
                    "on_peak_channel": edit.on_peak_channel,
                    "changed_pixels_vs_canonical_on": edit.diff_vs_canonical_on.changed_pixels,
                    "total_pixels": edit.diff_vs_canonical_on.total_pixels,
                    "mean_abs_channel_delta_vs_canonical_on": edit.diff_vs_canonical_on.mean_abs_channel_delta,
                    "max_abs_channel_delta_vs_canonical_on": edit.diff_vs_canonical_on.max_abs_channel_delta,
                    "changed_pixels_vs_off_control": edit.diff_vs_off_control.changed_pixels,
                    "diff_report": {
                        "canonical_on_to_edit_on": pixel_diff_json(&edit.diff_vs_canonical_on),
                        "off_control_to_edit_on": pixel_diff_json(&edit.diff_vs_off_control),
                    },
                })).collect::<Vec<_>>(),
                "timing": {
                    "wall_ms_per_render_frame_including_pixel_readback": run.wall_ms,
                    "sum_ms": run.wall_ms.iter().sum::<f64>(),
                    "min_ms": run.wall_ms.iter().cloned().fold(f64::INFINITY, f64::min),
                    "max_ms": run.wall_ms.iter().cloned().fold(0.0_f64, f64::max),
                },
                "captures": {
                    "off_png": format!("{}/capture-off.png", rec.label),
                    "off_control_png": format!("{}/capture-off-control.png", rec.label),
                    "on_step01_png": format!("{}/capture-on-step01.png", rec.label),
                    "on_png": format!("{}/capture-on.png", rec.label),
                    "on_minus_off_png": format!("{}/capture-on-minus-off.png", rec.label),
                },
            })
        })
        .collect();

    let union_json = if skip_union {
        Value::Null
    } else {
        json!({
            "camera": union_camera_spec.to_json(),
            "note": "identical scene, camera, tick sequence and runtime path for all five; only the recipe document differs",
            "off_control_hdr_sha256": union_off_control_hdr,
            "aligned_off_control_hdr_sha256": union_aligned_off_control_hdr,
            "rows": union_rows.iter().map(|row| json!({
                "canonical_index": row.index,
                "label": row.label,
                "asset_id": row.asset_id,
                "recipe_sha256": row.recipe_sha256,
                "seed_sha256": row.seed_sha256,
                "on_hdr_sha256": hdr_digest(&row.run.on_out),
                "on_rgba8_sha256": rgba8_digest(&row.run.on_out),
                "off_hdr_sha256": hdr_digest(&row.run.off_out),
                "off_matches_shared_control": hdr_digest(&row.run.off_out) == union_off_control_hdr,
                "changed_pixels": row.diff.changed_pixels,
                "total_pixels": row.diff.total_pixels,
                "mean_abs_channel_delta": row.diff.mean_abs_channel_delta,
                "max_abs_channel_delta": row.diff.max_abs_channel_delta,
                "on_peak_channel": row.diff.on_peak_channel,
                "off_peak_channel": row.diff.off_peak_channel,
                "captures": {
                    "on_png": format!("shared-camera/{}-on.png", row.label),
                    "on_minus_off_png": format!("shared-camera/{}-on-minus-off.png", row.label),
                },
            })).collect::<Vec<_>>(),
            "checks": {
                "all_visible": union_rows.iter().all(|r| r.diff.changed_pixels > 0),
                "all_off_frames_equal_shared_control": union_rows.iter().all(|r| hdr_digest(&r.run.off_out) == union_off_control_hdr),
                "five_distinct_on_hashes": union_rows.iter().map(|r| hdr_digest(&r.run.on_out)).collect::<BTreeSet<_>>().len() == 5,
            },
        })
    };

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "Wave I G4j — five canonical ContinuumRecipe effects (rain, splash, ember, waterfall, pollen) all rendered through the production PlayerRuntime -> ContinuumParticleProducer -> unified renderer path",
        "status": if all_pass { "pass" } else { "fail" },
        "adapter": adapter,
        "adapter_info": adapter_info,
        "hardware_accelerated": hardware,
        "parameters": {
            "steps": steps,
            "size": size,
            "dt_seconds": DT_SECONDS,
            "fov_y_deg": FOV_Y_DEG,
            "frame_distance_factor": FRAME_DISTANCE_FACTOR,
            "framed_camera_rule": "eye = recipe.emitter.center_m + (0, 0, recipe.emitter.shell_radius_m * 2.8); target = recipe.emitter.center_m",
            "effect_specific_code_branches": 0,
            "effect_labels_are_output_names_only": true,
        },
        "view": {
            "width": size,
            "height": size,
            "runtime_entrypoint": "PlayerRuntime::render_offscreen_unified_hdr",
            "frame_input_builder": "PlayerRuntime::unified_scene_input",
            "producer_owner": "PlayerRuntime.continuum_particles: Option<ContinuumParticleProducer>",
            "producer_module": "foreplay_player::continuum_producer",
            "frame_emission_via": "PlayerRuntime::unified_scene_input -> ContinuumParticleProducer::frame_input(camera_pos, tick) -> UnifiedRenderFrameInput.particles = Some",
            "scene": "IrScene: EffectStage(Node3D), FloorSlab(MeshInstance3D), Key(DirectionalLight3D), ProofCamera(Camera3D)",
            "clock": "PlayerRuntime::step_frame(1/60) before every render; config.frame_index = tick_count; config.time_seconds = tick_count / 60",
        },
        "recipe_schema": CONTINUUM_RECIPE_SCHEMA,
        "recipes": recipe_docs,
        "effects": effects_json,
        "shared_camera_matrix": union_json,
        "checks": checks.to_json(),
        "checks_total": checks.entries.len(),
        "checks_passed": checks.passed(),
        "not_claimed": [
            "100k particles / 60 Hz / GPU timing: NOT_MEASURED; this is a correctness/receipt proof for the authored particle counts, not a performance gate",
            "the 13-field ContinuumEmitterConfig conversion is exposed, but AdvancedParticleSimInput carries only gravity and drag; curl, bounce, floor, water and SDF fields are not consumed by the resident particle step",
            "the unified billboard shader clamps particle radius to [0.18, 1.5] (after an optional scale): authored rain/splash/waterfall/pollen radius_m values (all <= 0.055) render at the 0.18 floor, so the authored radii are not pixel-exact",
            "the primary captures use a proof-local generic camera derived from the recipe's own emitter centre/shell radius; this is not a scene-authored/editor camera and the five framed off frames are therefore different (different camera); the shared-camera matrix is the data-only (same scene, same camera) comparison",
            "shared-camera captures are wide (union of every emitter shell) and therefore small on screen; they exist to isolate recipe data, not to judge authored visual quality",
            "one 12-step sequence at 1/60 s from the authored seed; no respawn/continuous emission, no full lifetime sweep, no per-effect timing claim",
            "spawn/burst channel, sub-emitters, editor/catalog/cook binding and scene-authored triggers are not used by this proof; the producer is attached through the public PlayerRuntime API",
            "IR budget caps/tiers (particle_cap, max_state_bytes, target_frame_time_ms) are validated declarations only; not enforced or measured here",
            "Tessera / nanite / ContinuumWorld / Tier 0-2 untouched",
        ],
    });
    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;

    // Manifest last: it hashes README/recipe/receipt/captures that exist in the output directory.
    write_manifest(
        &out_dir,
        &repo_root,
        &canonical,
        &recipe_docs,
        checks.entries.len(),
        checks.passed(),
        steps,
        size,
    )?;

    println!("wrote {}", out_dir.join("receipt.json").display());
    println!("wrote {}", out_dir.join("manifest.json").display());
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    if !all_pass {
        return Err(format!(
            "{} of {} checks failed",
            checks.entries.len() - checks.passed(),
            checks.entries.len()
        )
        .into());
    }
    println!(
        "PASS: continuum five canonical effects ({} checks; five framed on hashes distinct)",
        checks.entries.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_five_recipes_serialize_validate_and_have_distinct_identities() {
        let recipes = ContinuumRecipe::canonical_effects();
        assert_eq!(recipes.len(), 5);
        assert_eq!(
            recipes
                .iter()
                .map(|r| r.asset_id.clone())
                .collect::<Vec<_>>(),
            EFFECT_ASSET_IDS
        );
        for (index, recipe) in recipes.iter().enumerate() {
            let json = recipe.to_json().unwrap();
            assert_eq!(ContinuumRecipe::from_json(&json).unwrap(), *recipe);
            let producer = ContinuumParticleProducer::from_json_str(&json).unwrap();
            assert_eq!(producer.recipe(), recipe);
            assert_eq!(producer.particle_count(), recipe.particle_count as usize);
            assert_eq!(producer.trail_capacity(), recipe.trail_capacity);
            assert_eq!(
                producer.seed_sha256(),
                ContinuumParticleProducer::from_recipe(recipe.clone())
                    .unwrap()
                    .seed_sha256()
            );
            assert!(producer.seed_sha256().len() == 64, "test {index}");
        }
        let recipe_hashes: BTreeSet<String> = recipes
            .iter()
            .map(|r| sha256_hex(r.to_json().unwrap().as_bytes()))
            .collect();
        assert_eq!(recipe_hashes.len(), 5);
        let seed_hashes: BTreeSet<String> = recipes
            .iter()
            .map(|r| {
                ContinuumParticleProducer::from_json_str(&r.to_json().unwrap())
                    .unwrap()
                    .seed_sha256()
                    .to_string()
            })
            .collect();
        assert_eq!(seed_hashes.len(), 5);
        assert_eq!(
            recipes.iter().map(|r| r.particle_count).collect::<Vec<_>>(),
            vec![4_096, 512, 160, 2_048, 1_024]
        );
        assert_eq!(
            recipes.iter().map(|r| r.trail_capacity).collect::<Vec<_>>(),
            vec![6, 6, 8, 12, 4]
        );
    }

    #[test]
    fn generic_framed_and_union_cameras_contain_every_authored_emitter_shell() {
        let recipes = ContinuumRecipe::canonical_effects();
        for recipe in &recipes {
            let camera = framed_camera(recipe);
            assert_eq!(camera.target, recipe.emitter.center_m);
            assert!(camera_contains_sphere(
                camera,
                recipe.emitter.center_m,
                recipe.emitter.shell_radius_m
            ));
            assert!(
                (camera.eye[2]
                    - recipe.emitter.center_m[2]
                    - recipe.emitter.shell_radius_m * FRAME_DISTANCE_FACTOR)
                    .abs()
                    < 1e-4
            );
        }
        let union = union_camera(&recipes);
        for recipe in &recipes {
            assert!(
                camera_contains_sphere(
                    union,
                    recipe.emitter.center_m,
                    recipe.emitter.shell_radius_m
                ),
                "{} is outside the shared camera",
                recipe.asset_id
            );
        }
    }

    #[test]
    fn generic_data_edits_validate_and_change_recipe_digest_or_particle_seed() {
        for recipe in &ContinuumRecipe::canonical_effects() {
            let base_json = recipe.to_json().unwrap();
            let base_sha = sha256_hex(base_json.as_bytes());
            let base_seed = ContinuumParticleProducer::from_json_str(&base_json)
                .unwrap()
                .seed_sha256()
                .to_string();
            for edit in DATA_EDIT_NAMES {
                let edited = apply_data_edit(recipe, edit).unwrap();
                assert_eq!(edited.asset_id, recipe.asset_id);
                let edited_json = edited.to_json().unwrap();
                assert_ne!(
                    sha256_hex(edited_json.as_bytes()),
                    base_sha,
                    "{} {edit}",
                    recipe.asset_id
                );
                let producer = ContinuumParticleProducer::from_json_str(&edited_json).unwrap();
                if edit == "seed_plus_one" {
                    assert_ne!(producer.seed_sha256(), base_seed);
                }
            }
        }
        assert!(apply_data_edit(&ContinuumRecipe::ember(), "not-an-edit").is_err());
    }

    #[test]
    fn color_gain_edit_only_scales_authored_linear_color_and_is_in_range() {
        for recipe in &ContinuumRecipe::canonical_effects() {
            let edited = apply_data_edit(recipe, "color_gain_x2_5").unwrap();
            for channel in 0..3 {
                assert!(
                    (edited.emitter.color_linear[channel]
                        - recipe.emitter.color_linear[channel] * 2.5)
                        .abs()
                        < 1e-6
                );
                assert!(edited.emitter.color_linear[channel] <= 1000.0);
            }
            assert_eq!(edited.dynamics, recipe.dynamics);
            assert_eq!(edited.particle_count, recipe.particle_count);
        }
    }
}
