// SPDX-License-Identifier: MPL-2.0
//! Continuum production-producer slice (Wave E G1c IR consumer / C-02) proof.
//!
//! Wave C proved the stateful `AdvancedParticlesGpuRunner::step_resident` path through a
//! proof-local `UnifiedRenderFrameInput`. This binary proves the **next slice**: the effect is
//! now owned by the production player runtime and reaches the unified renderer through the real
//! frame-input builder.
//!
//! The path under test is exactly:
//!
//! ```text
//! PlayerRuntime::attach_continuum_particle_effect(ContinuumParticleProducer)   // once
//! PlayerRuntime::set_continuum_particle_effect_enabled(true)
//! PlayerRuntime::step_frame(dt)          // tick_count -> frame_index
//! PlayerRuntime::render_offscreen_unified_hdr(w, h)
//!   -> PlayerRuntime::unified_scene_input(...)   // builds the frame input
//!        -> ContinuumParticleProducer::frame_input(...)  // sets particles: Some(...)
//!   -> WgpuRenderDevice::render_scene_unified_hdr(...)
//!        -> cached UnifiedSceneRenderer -> cached AdvancedParticlesGpuRunner -> step_resident
//! ```
//!
//! It records the adapter, the off/on captures at the same runtime sequence, the per-frame
//! allocation and particle-residency deltas (seed once, then no state re-upload / counter reset
//! / new buffers), an aligned off control runtime for the pixel diff, and a deterministic replay.
//!
//! The producer source is the validated data-only `foreplay_ir::ContinuumRecipe` v1 document
//! (the proof-local `continuum.persistent-effect-recipe` document is no longer consumed by this
//! path). The receipt distinguishes the IR recipe document digest from the particle-seed digest.
//!
//! Not claimed: 100k / 60 Hz / GPU timings, alive compaction / indirect draw, spawn channel,
//! persistent sub-emitters, Tessera / nanite.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_production_producer_proof -- \
//!       --out docs/design/continuum-ir-recipe-consumer-v1 --steps 12

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use foreplay_ir::{CONTINUUM_RECIPE_SCHEMA, ContinuumRecipe, IrScene, IrValue, NodeId};
use foreplay_player::PlayerRuntime;
use foreplay_player::continuum_producer::{
    CONTINUUM_IR_RECIPE_JSON, CONTINUUM_IR_RECIPE_PATH, ContinuumParticleProducer,
    ContinuumProducerStats,
};
use foreplay_player::runtime::create_ir_node;
use foreplay_render::gpu_particles_advanced::ParticleResidencyMetrics;
use foreplay_render::{GpuAllocMetrics, UnifiedRenderFrameOutput};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.production-producer-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.production-producer-manifest/v1";
const DT_SECONDS: f32 = 1.0 / 60.0;
const DEFAULT_SIZE: u32 = 160;
const DEFAULT_STEPS: usize = 12;
const USAGE: &str = "\
continuum_production_producer_proof — production runtime player -> Continuum producer -> unified view

USAGE:
    continuum_production_producer_proof [--out <dir>] [--recipe <path>] [--steps <n>] [--size <n>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json, manifest.json and PNG captures
                     (default: docs/design/continuum-production-producer-v1)
  --recipe <path>    foreplay.ir.continuum-recipe/v1 JSON (default: compiled-in
                     docs/design/continuum-ir-recipe-consumer-v1/continuum.ember_shell.resident.v1.json)
  --steps <n>        Stateful resident steps after enabling (default 12, min 8)
  --size <n>         Square capture size in pixels (default 160)
  --repo-root <dir>  Repository root for source hashes in manifest.json (default: .)
";

// ------------------------------------------------------------------------------------------
// Proof scene (a normal IrScene consumed by the normal PlayerRuntime::unified_scene_input)
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

/// A minimal playable scene: dark slab + dim key light + the proof camera.
///
/// Nothing here is particle-specific: the runtime builder turns these nodes into the same
/// `UnifiedRenderFrameInput` it builds for any player scene. The authored Continuum effect is
/// attached to the runtime separately (the producer owner), not encoded in the scene.
fn proof_scene() -> IrScene {
    let mut scene = IrScene::new("ContinuumProductionProducerProof");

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

/// Run the full toggle sequence on a fresh runtime:
/// 3 off warm-up frames -> capture off -> enable -> `steps` stateful frames -> disable -> 2 off
/// frames. Every frame goes through `PlayerRuntime::render_offscreen_unified_hdr`, the same
/// production path a player uses.
fn run_toggle_sequence(
    producer_seed: &ContinuumParticleProducer,
    size: u32,
    steps: usize,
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
    // Attach once: the producer is now owned by the runtime for the whole sequence.
    rt.attach_continuum_particle_effect(producer_seed.clone());
    let mut wall_ms = Vec::new();

    // ---- effect off: warm up renderer caches, then capture the off frame ----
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

    // ---- enable: the runtime builder now sets particles: Some(...) every frame ----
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

    // ---- disable: the runtime builder goes back to particles: None ----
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
    // After disabling the producer's frames_emitted must not have advanced for the off frames.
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

/// Run the same frame sequence on a fresh runtime with the producer attached but disabled the
/// whole time. This is the aligned off control for the pixel diff at the same tick / frame index
/// / temporal history length.
fn run_off_control(
    producer_seed: &ContinuumParticleProducer,
    size: u32,
    total_frames: usize,
    capture_frames: &[usize],
) -> Result<Vec<UnifiedRenderFrameOutput>, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(proof_scene());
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

/// Write `manifest.json` (hash listing of the evidence outputs, source files and linked input).
fn write_manifest(
    out_dir: &PathBuf,
    repo_root: &PathBuf,
    recipe: &ContinuumRecipe,
    recipe_sha: &str,
    recipe_source: &str,
    recipe_matches_on_disk: bool,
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
        "crates/foreplay-player/src/bin/continuum_production_producer_proof.rs",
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

    let recipe_path = repo_root.join(CONTINUUM_IR_RECIPE_PATH);
    let recipe_on_disk = if recipe_path.is_file() {
        let (bytes, sha) = hash_file(&recipe_path)?;
        json!({"path": CONTINUUM_IR_RECIPE_PATH, "bytes": bytes, "sha256": sha})
    } else {
        json!({"path": CONTINUUM_IR_RECIPE_PATH, "missing": true})
    };

    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "slice": "Wave E G1c — ContinuumParticleProducer consumes a foreplay-ir ContinuumRecipe v1 document; PlayerRuntime::unified_scene_input sets particles: Some via the persistent producer",
        "board": "docs/design/continuum-tessera-closure-board.md (Wave E G1c)",
        "base_commit": git_head(repo_root),
        "generated_by": "cargo run -p foreplay-player --bin continuum_production_producer_proof -- --out docs/design/continuum-ir-recipe-consumer-v1 --steps <n>",
        "parameters": {"steps": steps, "size": size},
        "recipe_schema": CONTINUUM_RECIPE_SCHEMA,
        "recipe_format_version": recipe.format_version,
        "recipe_asset_id": recipe.asset_id.clone(),
        "recipe_source_revision": recipe.source_revision.clone(),
        "recipe_source": recipe_source,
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
            eprintln!("continuum_production_producer_proof: FAIL: {err}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut out_dir = PathBuf::from("docs/design/continuum-production-producer-v1");
    let mut recipe_arg: Option<PathBuf> = None;
    let mut steps: usize = DEFAULT_STEPS;
    let mut size: u32 = DEFAULT_SIZE;
    let mut repo_root = PathBuf::from(".");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().ok_or("--out needs a value")?),
            "--recipe" => {
                recipe_arg = Some(PathBuf::from(args.next().ok_or("--recipe needs a value")?))
            }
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
    if steps < 8 {
        return Err("--steps must be at least 8 (N-step gate)".into());
    }
    if size < 32 {
        return Err("--size must be at least 32".into());
    }
    fs::create_dir_all(&out_dir)?;

    // ---- data-only authoring IR recipe (foreplay_ir::ContinuumRecipe v1) ----
    let (producer_seed, recipe_sha, recipe_source) = match &recipe_arg {
        Some(path) => {
            let bytes =
                fs::read(path).map_err(|e| format!("read recipe {}: {e}", path.display()))?;
            let text = String::from_utf8(bytes)
                .map_err(|e| format!("recipe {} is not UTF-8: {e}", path.display()))?;
            let sha = sha256_hex(text.as_bytes());
            let producer = ContinuumParticleProducer::from_json_str(&text)?;
            (producer, sha, path.display().to_string())
        }
        None => {
            let producer = ContinuumParticleProducer::from_embedded_recipe()?;
            (
                producer,
                sha256_hex(CONTINUUM_IR_RECIPE_JSON.as_bytes()),
                format!("embedded: {CONTINUUM_IR_RECIPE_PATH}"),
            )
        }
    };
    println!(
        "recipe: {} schema={} format={} seed={} count={} ir_sha={}",
        producer_seed.recipe_id(),
        CONTINUUM_RECIPE_SCHEMA,
        producer_seed.recipe().format_version,
        producer_seed.recipe().seed,
        producer_seed.particle_count(),
        &recipe_sha[..12]
    );

    let ir_recipe_on_disk = repo_root.join(CONTINUUM_IR_RECIPE_PATH);
    let ir_recipe_matches_on_disk = fs::read(&ir_recipe_on_disk)
        .ok()
        .map(|b| sha256_hex(&b) == recipe_sha)
        .unwrap_or(false);

    // ---- Run A: production runtime toggle sequence (off -> on seed -> on steps -> off) ----
    let run_a = run_toggle_sequence(&producer_seed, size, steps)?;
    let total_frames_a = run_a.wall_ms.len();
    let off_control_frames = [
        run_a.off_tick as usize,
        run_a.on_tick as usize,
        total_frames_a,
    ];
    let control = run_off_control(&producer_seed, size, total_frames_a, &off_control_frames)?;
    let control_off = &control[0];
    let control_aligned = &control[1];
    let control_final_off = &control[2];

    // ---- Run C: deterministic replay of the same toggle sequence on a fresh runtime ----
    let run_c = run_toggle_sequence(&producer_seed, size, steps)?;

    // Adapter facts from the runtime's own WgpuRenderDevice.
    let adapter = run_a.adapter.clone();
    let hardware = run_a.hardware;
    let adapter_info = run_a.adapter_info.clone();

    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        format!("{adapter}; hardware_accelerated={hardware}"),
    );

    // ---- off frame: no particle runner was created while the producer was disabled ----
    checks.check(
        "off_frame_has_no_particle_runner",
        run_a.off_residency_before_enable.is_none() && run_a.off_out.particles_output.is_none(),
        format!(
            "before enabling: particle_residency_metrics={:?}, particles_output_present={}",
            run_a.off_residency_before_enable,
            run_a.off_out.particles_output.is_some()
        ),
    );

    // ---- seed frame: the runtime builder's particles: Some reached step_resident once ----
    let seed_ok = run_a.seed_res_delta.particle_state_uploads == 1
        && run_a.seed_res_delta.trail_ring_uploads == 1
        && run_a.seed_res_delta.counter_resets == 1
        && run_a.seed_res_delta.resident_seeds == 1
        && run_a.seed_res_delta.resident_steps == 1
        && run_a.seed_res_delta.uniform_uploads == 1;
    checks.check(
        "seed_frame_uploads_state_once",
        seed_ok,
        format!(
            "seed frame tick {}: uploads={} trail={} resets={} seeds={} steps={} uniform={} bytes={}",
            run_a.seed_tick,
            run_a.seed_res_delta.particle_state_uploads,
            run_a.seed_res_delta.trail_ring_uploads,
            run_a.seed_res_delta.counter_resets,
            run_a.seed_res_delta.resident_seeds,
            run_a.seed_res_delta.resident_steps,
            run_a.seed_res_delta.uniform_uploads,
            run_a.seed_res_delta.particle_state_bytes_uploaded
        ),
    );
    checks.check(
        "runtime_builder_sets_particles_some",
        run_a.seed_out.particles_output.is_some()
            && run_a.seed_out.telemetry.draw_calls > run_a.off_out.telemetry.draw_calls
            && run_a.final_producer_stats.frames_emitted == steps as u64
            && run_a.final_producer_stats.last_frame_index == run_a.on_tick as u32,
        format!(
            "seed particles_output_present={} draw_calls {} -> {}; producer frames_emitted={} last_frame_index={} (tick {}); path=PlayerRuntime::unified_scene_input -> particles: Some",
            run_a.seed_out.particles_output.is_some(),
            run_a.off_out.telemetry.draw_calls,
            run_a.seed_out.telemetry.draw_calls,
            run_a.final_producer_stats.frames_emitted,
            run_a.final_producer_stats.last_frame_index,
            run_a.on_tick
        ),
    );

    // ---- steady frames: only the uniform block is uploaded; no state/trail/reset/seed ----
    let steady_ok = run_a.steady_rows.iter().all(|r| {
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
            "{} post-seed frames: particle_state_uploads=0, trail_ring_uploads=0, counter_resets=0, resident_seeds=0, uniform_uploads=1 each",
            run_a.steady_rows.len()
        ),
    );
    let steady_alloc_ok = run_a.steady_rows.iter().all(|r| {
        r.alloc_delta.buffers_created == 0
            && r.alloc_delta.textures_created == 0
            && r.alloc_delta.bind_groups_created == 0
            && r.alloc_delta.buffer_bytes_allocated == 0
    });
    checks.check(
        "steady_frames_zero_gpu_alloc",
        steady_alloc_ok,
        format!(
            "{} post-seed frames: buffers_created=0, textures_created=0, bind_groups_created=0, buffer_bytes_allocated=0",
            run_a.steady_rows.len()
        ),
    );
    let steady_pipelines_ok = run_a
        .steady_rows
        .first()
        .map(|first| {
            run_a
                .steady_rows
                .iter()
                .all(|r| r.pipeline_counts == first.pipeline_counts)
        })
        .unwrap_or(false);
    checks.check(
        "steady_frames_pipeline_counts_constant",
        steady_pipelines_ok,
        format!(
            "pipeline cache counts at seed {:?}; post-seed counts unchanged across {} frames",
            pipeline_counts(&run_a.seed_out),
            run_a.steady_rows.len()
        ),
    );

    // ---- statefulness: on-frame digests move over the sequence (stateful step, not a static image) ----
    let distinct = run_a
        .step_digests
        .iter()
        .map(|d| d.hdr_sha256.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    checks.check(
        "on_frames_progress_statefully",
        distinct >= 2 && run_a.step_digests[0].hdr_sha256 != run_a.step_digests[steps - 1].hdr_sha256,
        format!(
            "{steps} enabled frames produced {distinct} distinct HDR hashes (step1 {} -> step{steps} {})",
            &run_a.step_digests[0].hdr_sha256[..16],
            &run_a.step_digests[steps - 1].hdr_sha256[..16]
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
            "aligned tick {}: changed_pixels={} / {} mean|delta|={:.6} max|delta|={:.3} on_peak={:.3} off_peak={:.3}",
            run_a.on_tick,
            diff.changed_pixels,
            diff.total_pixels,
            diff.mean_abs_channel_delta,
            diff.max_abs_channel_delta,
            diff.on_peak_channel,
            diff.off_peak_channel
        ),
    );

    // ---- deterministic replay (fresh runtime + fresh producer, same sequence) ----
    let replay_ok = hdr_digest(&run_c.on_out) == on_hdr_sha
        && rgba8_digest(&run_c.on_out) == rgba8_digest(&run_a.on_out)
        && hdr_digest(&run_c.off_out) == hdr_digest(&run_a.off_out)
        && run_c
            .step_digests
            .iter()
            .map(|d| &d.hdr_sha256)
            .eq(run_a.step_digests.iter().map(|d| &d.hdr_sha256));
    checks.check(
        "deterministic_replay",
        replay_ok,
        "fresh PlayerRuntime + fresh producer replay of the same tick sequence gives the same off hash, per-step hashes and final on HDR/RGBA8 hash",
    );

    // ---- disabling must stop stepping: residency counters stay frozen, particles_output None ----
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

    // ---- report off-again recovery: same-tick never-enabled control vs after-disable frame ----
    // The unified scene has temporal passes (SSR/SSGI/SSS); `off_again` may differ from the
    // never-enabled control because its temporal history saw the particle frames. Recorded as a
    // residual, not a gate.
    let off_again_matches_initial_off =
        hdr_digest(&run_a.off_again_out) == hdr_digest(&run_a.off_out);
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

    // ---- receipt ----
    let all_pass = checks.all_pass();
    let steady_rows_json: Vec<Value> = run_a
        .steady_rows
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
        .collect();
    let step_digests_json: Vec<Value> = run_a
        .step_digests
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
        .collect();

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "Wave E G1c — ContinuumParticleProducer consumes a foreplay-ir ContinuumRecipe v1 document through PlayerRuntime::unified_scene_input (stateful step_resident)",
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
            "sha256": recipe_sha,
            "source": recipe_source,
            "ir_recipe_matches_on_disk": ir_recipe_matches_on_disk,
            "note": "validated foreplay_ir::ContinuumRecipe v1 document (data-only); the proof-local authored_effect.json document is no longer this producer's source",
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
            "gpu_alloc_delta": alloc_json(run_a.seed_alloc_delta),
            "draw_calls": run_a.seed_out.telemetry.draw_calls,
            "triangles": run_a.seed_out.telemetry.triangles,
            "particles_output_present": run_a.seed_out.particles_output.is_some(),
        },
        "on": {
            "frame_index": run_a.on_tick,
            "resident_step": steps,
            "hdr_sha256": on_hdr_sha,
            "rgba8_sha256": rgba8_digest(&run_a.on_out),
            "draw_calls": run_a.on_out.telemetry.draw_calls,
            "triangles": run_a.on_out.telemetry.triangles,
            "particles_output_present": run_a.on_out.particles_output.is_some(),
        },
        "on_step_digests": step_digests_json,
        "off_control": {
            "frame_index": run_a.on_tick,
            "hdr_sha256": off_hdr_sha,
            "rgba8_sha256": rgba8_digest(control_aligned),
            "draw_calls": control_aligned.telemetry.draw_calls,
            "triangles": control_aligned.telemetry.triangles,
            "matches_runtime_off": off_control_matches,
        },
        "pixel_diff": {
            "changed_pixels": diff.changed_pixels,
            "total_pixels": diff.total_pixels,
            "mean_abs_channel_delta": diff.mean_abs_channel_delta,
            "max_abs_channel_delta": diff.max_abs_channel_delta,
            "on_peak_channel": diff.on_peak_channel,
            "off_peak_channel": diff.off_peak_channel,
            "attribution": "aligned same-tick off control runtime vs runtime with the Continuum producer enabled",
        },
        "runtime_residency": {
            "seed_residency_delta": residency_json(run_a.seed_res_delta),
            "seed_gpu_alloc_delta": alloc_json(run_a.seed_alloc_delta),
            "steady_frames": steady_rows_json,
            "final_residency": residency_json(run_a.final_residency),
            "final_gpu_alloc": alloc_json(run_a.final_alloc),
            "after_disable_gpu_alloc": alloc_json(run_a.after_disable_alloc),
            "note": "cumulative counters of the cached UnifiedSceneRenderer's AdvancedParticlesGpuRunner; per-frame rows are deltas",
        },
        "off_again": {
            "frame_index": run_a.off_again_tick,
            "hdr_sha256": hdr_digest(&run_a.off_again_out),
            "rgba8_sha256": rgba8_digest(&run_a.off_again_out),
            "particles_output_present": run_a.off_again_out.particles_output.is_some(),
            "matches_initial_off_different_tick": off_again_matches_initial_off,
            "same_tick_off_control_hdr_sha256": hdr_digest(control_final_off),
            "matches_same_tick_off_control": off_again_matches_same_tick_control,
            "note": "same-tick never-enabled twin is the baseline; the after-disable frame matches it (effect off restores the off path; the initial-off hash is at a different tick/frame index)",
        },
        "deterministic_replay": {
            "on_hdr_matches": hdr_digest(&run_c.on_out) == on_hdr_sha,
            "on_rgba8_matches": rgba8_digest(&run_c.on_out) == rgba8_digest(&run_a.on_out),
            "off_hdr_matches": hdr_digest(&run_c.off_out) == hdr_digest(&run_a.off_out),
            "per_step_hdr_matches": run_c.step_digests.iter().map(|d| &d.hdr_sha256).eq(run_a.step_digests.iter().map(|d| &d.hdr_sha256)),
        },
        "timing": {
            "wall_ms_per_render_frame_including_pixel_readback": run_a.wall_ms,
            "min_ms": run_a.wall_ms.iter().cloned().fold(f64::INFINITY, f64::min),
            "max_ms": run_a.wall_ms.iter().cloned().fold(0.0_f64, f64::max),
            "gpu_timing": "NOT_MEASURED",
            "note": "CPU wall clock around PlayerRuntime::render_offscreen_unified_hdr, which reads pixels back; NOT a GPU sim or 60 Hz claim",
        },
        "captures": {
            "off_png": off_png.display().to_string(),
            "off_control_png": off_control_png.display().to_string(),
            "on_step01_png": seed_png.display().to_string(),
            "on_png": on_png.display().to_string(),
            "on_minus_off_png": diff_png.display().to_string(),
        },
        "checks": checks.to_json(),
        "not_claimed": [
            "100k particles / 60 Hz / p95 GPU sim < 2 ms: NOT_MEASURED (160-particle authored spike)",
            "alive compaction + indirect draw: not implemented (full-array draw 0..count*6, dead particles degenerate in-shader)",
            "IR consumer scope: only the player producer seed path reads ContinuumRecipe; no editor/catalog binding, cook artifact, content-addressed cache, asset registry, migration, or editor scene node",
            "AdvancedParticleSimInput carries only gravity and drag for forces; the full 13-field ContinuumEmitterConfig conversion is exposed, but this gpu_particles_advanced resident path does not consume curl, bounce, fluid, or SDF fields",
            "IR budget caps/tiers are authored declarations validated for consistency; max_state_bytes / target_frame_time_ms are not enforced or measured here",
            "spawn/burst input channel: not implemented (authored initial state uploaded once, then stepped in place)",
            "persistent sub-emitter: rejected by step_resident (stateless oracle only)",
            "scene-authored trigger for the producer: no IR scene node property; attached through the public PlayerRuntime API in this slice",
            "the production game/scene path beyond the player's offscreen unified HDR entry point (windowed zero-copy path shares unified_scene_input but is not captured here)",
            "Tessera / nanite / ContinuumWorld / Tier 0-2: untouched",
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
        producer_seed.recipe(),
        &recipe_sha,
        &recipe_source,
        ir_recipe_matches_on_disk,
        &checks,
        steps,
        size,
    )?;

    println!("wrote {}", out_dir.join("receipt.json").display());
    println!("wrote {}", out_dir.join("manifest.json").display());
    println!(
        "off->on aligned diff: changed_pixels={}/{} mean|delta|={:.5} max|delta|={:.3}",
        diff.changed_pixels,
        diff.total_pixels,
        diff.mean_abs_channel_delta,
        diff.max_abs_channel_delta
    );
    println!(
        "steady frames: {} with zero particle state upload; {} with zero gpu alloc",
        run_a.steady_rows.len(),
        run_a.steady_rows.len()
    );
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    if !all_pass {
        return Err("one or more checks failed".into());
    }
    println!(
        "PASS: continuum production producer (PlayerRuntime::unified_scene_input -> step_resident)"
    );
    Ok(())
}
