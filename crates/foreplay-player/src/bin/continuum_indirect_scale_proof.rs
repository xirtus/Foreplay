// SPDX-License-Identifier: MPL-2.0
//! Continuum indirect / scale slice (Wave E G4c) proof.
//!
//! This binary proves the next slice after Wave C/D's stateful `step_resident` path:
//!
//! 1. `AdvancedParticlesGpuRunner` now **compacts alive particles on the GPU** after every
//!    step (`cs_reset_draw_args` + `cs_compact_alive`) and writes two non-indexed
//!    `draw_indirect` argument blocks: `[alive_count * 6, 1, 0, 0]` for billboards and
//!    `[trail_count * sections * 6, 1, 0, 0]` for ribbon triangles. The unified renderer binds
//!    the compacted index lists and calls `draw_indirect` — it no longer draws the full array.
//! 2. A **100k-particle** scale benchmark: one resident seed upload, `--steps` stateful steps
//!    with zero particle-state / trail / counter / indirect-arg uploads and zero GPU allocations
//!    in steady state, alive counts and indirect args read back at checkpoints, and hardware
//!    timestamp queries around the four particle compute stages.
//! 3. The real unified renderer (`UnifiedSceneRenderer::render_frame`): off frame, seeded on
//!    frame, quarter-step checkpoints, GPU-profile of the blocking surface-overlay encoder
//!    (indirect particle draws) and final all-dead frame; off/on and on/final pixel diffs, PNG
//!    captures, and the check that a zero-alive indirect draw is pixel-identical to off.
//!
//! This is ENGINE R&D / Track X convergence work — not Tessera, not the editor.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_indirect_scale_proof -- \
//!       --out docs/design/continuum-indirect-scale-v1

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gi_probes::{GiEnvironment, PmremCubemap};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, AdvancedParticlesGpuRunner,
    ParticleCompactionMetrics, ParticleCompactionReadback, ParticleGpuStepTimings,
    ParticleResidencyMetrics, RibbonTrailMesh,
};
use foreplay_render::{
    ClusteredLight3D, GpuAllocMetrics, HardwareDrawItem3D, PerspectiveCamera3D,
    UnifiedPipelineConfig, UnifiedRenderFrameInput, UnifiedRenderFrameOutput, UnifiedSceneRenderer,
    WgpuRenderDevice,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.indirect-scale-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.indirect-scale-manifest/v1";
const DT_SECONDS: f32 = 1.0 / 60.0;
const USAGE: &str = "\
continuum_indirect_scale_proof — GPU alive compaction + indirect particle draw at 100k

USAGE:
    continuum_indirect_scale_proof [--out <dir>] [--particles <n>] [--steps <n>]
                                   [--size <n>] [--seed <u64>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json, manifest.json and PNG captures
                     (default: docs/design/continuum-indirect-scale-v1)
  --particles <n>    Particle storage capacity (default 100000, must be >= 1000)
  --steps <n>        Stateful resident steps for the benchmark and the unified sequence
                     (default 120, must be >= 8; steps must be divisible by 4)
  --size <n>         Square unified capture size in pixels (default 192)
  --seed <u64>       Deterministic SplitMix64 seed for the particle state (default 20261221)
  --repo-root <dir>  Repository root for the static-source checks (default: .)
";

// ------------------------------------------------------------------------------------------
// Deterministic 100k particle state
// ------------------------------------------------------------------------------------------

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) / ((1u64 << 24) as f32)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Build the 100k seed: a deterministic particle cloud in front of the proof camera.
///
/// * every 10th slot is an initial dead slot (so the seed is not "all slots alive");
/// * lifetimes are uniform in `[0.05, 1.95]` s -> the GPU alive count decays over the
///   `--steps` 1/60 s steps from ~90k toward 0 and is strictly non-increasing;
/// * every 8th particle emits a trail (`sections = 1`, `trail_capacity = 2`) so the ribbon
///   compaction path is exercised at scale as well.
fn build_scale_seed(n: usize, seed: u64) -> AdvancedParticleSimInput {
    let mut state = seed;
    let mut particles = Vec::with_capacity(n);
    for i in 0..n {
        if i % 10 == 0 {
            particles.push(AdvancedGpuParticle::dead());
            continue;
        }
        let x = lerp(-1.45, 1.45, unit(&mut state));
        let y = lerp(-0.15, 1.35, unit(&mut state));
        let z = lerp(-0.45, 0.55, unit(&mut state));
        let vx = (unit(&mut state) - 0.5) * 0.5;
        let vy = 0.08 + (unit(&mut state) - 0.5) * 0.35;
        let vz = (unit(&mut state) - 0.5) * 0.3;
        let lifetime = lerp(0.05, 1.95, unit(&mut state));
        let radius = lerp(0.012, 0.028, unit(&mut state));
        let brightness = lerp(0.55, 1.25, unit(&mut state));
        let color = [0.34 * brightness, 0.145 * brightness, 0.045 * brightness];
        let particle_seed = (splitmix64(&mut state) & 0xffff_ffff) as u32;
        particles.push(AdvancedGpuParticle::new(
            Vec3::new(x, y, z),
            Vec3::new(vx, vy, vz),
            lifetime,
            color,
            radius,
            particle_seed,
            i % 8 == 0,
        ));
    }

    let mut sim = AdvancedParticleSimInput::new(particles, 2);
    sim.dt = DT_SECONDS;
    sim.gravity = Vec3::new(0.0, -0.35, 0.0);
    sim.damping = 0.08;
    sim.camera_pos = Vec3::new(0.0, 0.55, 3.6);
    sim.ribbon_mesh = RibbonTrailMesh {
        size: 0.05,
        sections: 1,
        taper_tail: true,
    };
    sim.resident_state = true;
    // Small billboards for the dense 100k cloud (the default scale 1.0 preserves the historic
    // radius clamp exactly for every existing effect/proof).
    sim.render_radius_scale = 0.16;
    sim
}

fn camera() -> PerspectiveCamera3D {
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.55, 3.6), 45.0, 1.0);
    camera.look_at(Vec3::new(0.0, 0.2, 0.0), Vec3::Y);
    camera
}

fn minimal_dark_config() -> UnifiedPipelineConfig {
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.0, 0.0, 0.0], 0.0);
    cfg.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.0; 3]; 6], 16, 5);
    cfg.scene.clear_color = [0.0, 0.0, 0.0, 1.0];
    cfg.scene.shadow.layer_resolution = 512;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_sss = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_decals = false;
    cfg.enable_taa = false;
    cfg
}

fn frame_input(camera: PerspectiveCamera3D, size: u32) -> UnifiedRenderFrameInput {
    let mut input = UnifiedRenderFrameInput::new(size, size, camera);
    input.config = minimal_dark_config();
    // Same dim slab + key light scene as the Wave C/D proofs: the particle billboards are
    // composited into a non-trivial unified view, not a bare background.
    input.draw_items.push(HardwareDrawItem3D::new_cube(
        2.6,
        Mat4::from_translation(Vec3::new(0.0, -1.15, 0.0))
            * Mat4::from_scale(Vec3::new(1.0, 0.12, 1.0)),
        [0.20, 0.22, 0.26, 1.0],
        0.7,
        0.0,
    ));
    input.lights.push(ClusteredLight3D::directional(
        [-0.4, -1.0, -0.35],
        [0.9, 0.95, 1.0],
        1.6,
        false,
    ));
    input
}

// ------------------------------------------------------------------------------------------
// Hashes / JSON helpers
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn sorted_index_digest(indices: &[u32]) -> String {
    let mut sorted = indices.to_vec();
    sorted.sort_unstable();
    sha256_hex(bytemuck::cast_slice::<u32, u8>(&sorted))
}

fn hdr_digest(out: &UnifiedRenderFrameOutput) -> String {
    sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f))
}

fn rgba8_digest(out: &UnifiedRenderFrameOutput) -> String {
    sha256_hex(&out.rgba8)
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

fn residency_delta(after: ParticleResidencyMetrics, before: ParticleResidencyMetrics) -> Value {
    json!({
        "particle_state_uploads": after.particle_state_uploads.saturating_sub(before.particle_state_uploads),
        "particle_state_bytes_uploaded": after.particle_state_bytes_uploaded.saturating_sub(before.particle_state_bytes_uploaded),
        "trail_ring_uploads": after.trail_ring_uploads.saturating_sub(before.trail_ring_uploads),
        "counter_resets": after.counter_resets.saturating_sub(before.counter_resets),
        "uniform_uploads": after.uniform_uploads.saturating_sub(before.uniform_uploads),
        "resident_seeds": after.resident_seeds.saturating_sub(before.resident_seeds),
        "resident_steps": after.resident_steps.saturating_sub(before.resident_steps),
    })
}

fn compaction_json(m: ParticleCompactionMetrics) -> Value {
    json!({
        "alive_compaction_steps": m.alive_compaction_steps,
        "compaction_dispatches": m.compaction_dispatches,
        
        "indirect_arg_cpu_uploads": m.indirect_arg_cpu_uploads,
        "compaction_readbacks": m.compaction_readbacks,
    })
}

fn compaction_delta(after: ParticleCompactionMetrics, before: ParticleCompactionMetrics) -> Value {
    json!({
        "alive_compaction_steps": after.alive_compaction_steps.saturating_sub(before.alive_compaction_steps),
        "compaction_dispatches": after.compaction_dispatches.saturating_sub(before.compaction_dispatches),
        
        "indirect_arg_cpu_uploads": after.indirect_arg_cpu_uploads.saturating_sub(before.indirect_arg_cpu_uploads),
        "compaction_readbacks": after.compaction_readbacks.saturating_sub(before.compaction_readbacks),
    })
}

fn checkpoint_json(step: usize, rb: &ParticleCompactionReadback) -> Value {
    json!({
        "step": step,
        "alive_count": rb.alive_count(),
        "trail_count": rb.trail_count(),
        "billboard_args": rb.billboard_args,
        "ribbon_args": rb.ribbon_args,
        "args_consistent": rb.args_consistent(),
        "particle_slots": rb.particle_slots,
        "sections": rb.sections,
        "alive_index_set_sha256": sorted_index_digest(&rb.alive_indices),
        "trail_index_set_sha256": sorted_index_digest(&rb.trail_indices),
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((p * sorted.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[rank]
}

fn stats_json(samples: &[f64]) -> Value {
    if samples.is_empty() {
        return Value::Null;
    }
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let sum: f64 = s.iter().sum();
    json!({
        "count": s.len(),
        "min_ms": s[0],
        "p50_ms": percentile(&s, 0.50),
        "p95_ms": percentile(&s, 0.95),
        "max_ms": s[s.len() - 1],
        "mean_ms": sum / s.len() as f64,
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct PixelDiff {
    changed_pixels: u64,
    total_pixels: u64,
    mean_abs_channel_delta: f64,
    max_abs_channel_delta: f32,
    on_peak_channel: f32,
    off_peak_channel: f32,
}

impl PixelDiff {
    fn to_json(&self) -> Value {
        json!({
            "changed_pixels": self.changed_pixels,
            "total_pixels": self.total_pixels,
            "changed_fraction": self.changed_pixels as f64 / self.total_pixels.max(1) as f64,
            "mean_abs_channel_delta": self.mean_abs_channel_delta,
            "max_abs_channel_delta": self.max_abs_channel_delta,
            "on_peak_channel": self.on_peak_channel,
            "off_peak_channel": self.off_peak_channel,
        })
    }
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
// Args
// ------------------------------------------------------------------------------------------

struct Args {
    out: PathBuf,
    repo_root: PathBuf,
    particles: usize,
    steps: usize,
    size: u32,
    seed: u64,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-indirect-scale-v1");
    let mut repo_root = PathBuf::from(".");
    let mut particles = 100_000usize;
    let mut steps = 120usize;
    let mut size = 192u32;
    let mut seed = 20_261_221u64;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--out" => out = PathBuf::from(value()?),
            "--repo-root" => repo_root = PathBuf::from(value()?),
            "--particles" => {
                particles = value()?.parse().map_err(|e| format!("--particles: {e}"))?
            }
            "--steps" => steps = value()?.parse().map_err(|e| format!("--steps: {e}"))?,
            "--size" => size = value()?.parse().map_err(|e| format!("--size: {e}"))?,
            "--seed" => seed = value()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if particles < 1000 {
        return Err("--particles must be >= 1000".into());
    }
    if steps < 8 || steps % 4 != 0 {
        return Err("--steps must be >= 8 and divisible by 4".into());
    }
    if size < 32 {
        return Err("--size must be >= 32".into());
    }
    Ok(Args {
        out,
        repo_root,
        particles,
        steps,
        size,
        seed,
    })
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok(sha256_hex(&bytes))
}

fn write_manifest(out_dir: &Path, repo_root: &Path) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for name in [
        "receipt.json",
        "capture-off.png",
        "capture-on.png",
        "capture-on-minus-off.png",
        "capture-on-mid.png",
        "capture-on-final.png",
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
        "crates/foreplay-render/src/gpu_particles_advanced.rs",
        "crates/foreplay-render/src/unified_pipeline.rs",
        "crates/foreplay-player/src/bin/continuum_indirect_scale_proof.rs",
    ] {
        let path = repo_root.join(name);
        sources.push(json!({
            "path": name,
            "sha256": sha256_file(&path)?,
            "bytes": fs::metadata(&path)?.len(),
        }));
    }
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "generated_by": "continuum_indirect_scale_proof",
        "evidence_files": evidence,
        "source_files": sources,
        "note": "README.md is written after the proof run and is intentionally not listed here; every evidence file except receipt/manifest is listed with sha256 + bytes",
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
    if let Err(err) = run() {
        eprintln!("continuum_indirect_scale_proof failed: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(|e| format!("{e}"))?;
    fs::create_dir_all(&args.out)?;
    let out_dir = args.out.clone();

    let gpu = WgpuRenderDevice::new_or_fallback();
    let hardware = gpu.is_hardware_accelerated();
    let adapter_info = gpu.adapter().map(|a| {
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
    let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
        return Err("no wgpu device available (hardware-only proof)".into());
    };
    if !hardware {
        return Err(
            "proof requires a hardware adapter (WgpuRenderDevice::is_hardware_accelerated() == false)"
                .into(),
        );
    }

    // Metal exposes TIMESTAMP_QUERY but not TIMESTAMP_QUERY_INSIDE_ENCODERS; the runner and
    // UnifiedEncoderTimestamps both fall back to per-compute-pass timestamp writes.
    let timestamps_supported = device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        "WgpuRenderDevice::is_hardware_accelerated() == true",
    );

    let seed = build_scale_seed(args.particles, args.seed);

    // ========================================================================================
    // Part 1 — runner-level 100k compute scale benchmark (stateful, resident, GPU-compacted)
    // ========================================================================================
    let mut runner = AdvancedParticlesGpuRunner::new(device, None);
    let t_seed = Instant::now();
    let (seed_step_out, seed_timings) = runner.step_resident_timed(device, queue, &seed)?;
    let seed_wall_ms = t_seed.elapsed().as_secs_f64() * 1_000.0;
    let resid_after_seed = runner.residency_metrics();
    let alloc_after_seed = runner.metrics();
    let compaction_after_seed = runner.compaction_metrics();
    let seed_readback = runner.read_compaction_state(device, queue)?;
    let alloc_after_seed_readback = runner.metrics();

    checks.check(
        "seed_state_uploaded_once",
        resid_after_seed.particle_state_uploads == 1
            && resid_after_seed.trail_ring_uploads == 1
            && resid_after_seed.counter_resets == 1
            && resid_after_seed.resident_seeds == 1
            && resid_after_seed.resident_steps == 1,
        format!(
            "uploads p/t/reset/seeds/steps = {}/{}/{}/{}/{}",
            resid_after_seed.particle_state_uploads,
            resid_after_seed.trail_ring_uploads,
            resid_after_seed.counter_resets,
            resid_after_seed.resident_seeds,
            resid_after_seed.resident_steps
        ),
    );
    checks.check(
        "seed_compacted_on_gpu",
        seed_readback.args_consistent(),
        format!(
            "alive={} args={:?} trail={} ribbon_args={:?}",
            seed_readback.alive_count(),
            seed_readback.billboard_args,
            seed_readback.trail_count(),
            seed_readback.ribbon_args
        ),
    );

    // Calibration window: everything from after the first readback to after the timed loop.
    let mut samples: Vec<ParticleGpuStepTimings> = Vec::new();
    if let Some(t) = seed_timings {
        samples.push(t);
    }
    let win_res_before = runner.residency_metrics();
    let win_alloc_before = runner.metrics();
    let win_comp_before = runner.compaction_metrics();
    let mut checkpoints: Vec<Value> = vec![checkpoint_json(1, &seed_readback)];
    let mut alive_series: Vec<(usize, u32)> = vec![(1, seed_readback.alive_count())];

    let mut step = 1usize;
    while step < args.steps {
        step += 1;
        let (out, timing) = runner.step_resident_timed(device, queue, &seed)?;
        let _ = out;
        if let Some(t) = timing {
            samples.push(t);
        }
        if step % (args.steps / 4) == 0 || step == args.steps {
            let rb = runner.read_compaction_state(device, queue)?;
            checkpoints.push(checkpoint_json(step, &rb));
            alive_series.push((step, rb.alive_count()));
        }
    }
    let win_res_after = runner.residency_metrics();
    let win_alloc_after = runner.metrics();
    let win_comp_after = runner.compaction_metrics();
    let _ = (&win_res_before, &win_alloc_before, &win_comp_before);

    let res_delta_win = json!({
        "particle_state_uploads": win_res_after.particle_state_uploads.saturating_sub(win_res_before.particle_state_uploads),
        "particle_state_bytes_uploaded": win_res_after.particle_state_bytes_uploaded.saturating_sub(win_res_before.particle_state_bytes_uploaded),
        "trail_ring_uploads": win_res_after.trail_ring_uploads.saturating_sub(win_res_before.trail_ring_uploads),
        "counter_resets": win_res_after.counter_resets.saturating_sub(win_res_before.counter_resets),
        "uniform_uploads": win_res_after.uniform_uploads.saturating_sub(win_res_before.uniform_uploads),
        "resident_seeds": win_res_after.resident_seeds.saturating_sub(win_res_before.resident_seeds),
        "resident_steps": win_res_after.resident_steps.saturating_sub(win_res_before.resident_steps),
    });
    let alloc_delta_win = win_alloc_after.delta_since(win_alloc_before);
    let comp_delta_win = json!({
        "alive_compaction_steps": win_comp_after.alive_compaction_steps.saturating_sub(win_comp_before.alive_compaction_steps),
        "compaction_dispatches": win_comp_after.compaction_dispatches.saturating_sub(win_comp_before.compaction_dispatches),
        
        "indirect_arg_cpu_uploads": win_comp_after.indirect_arg_cpu_uploads.saturating_sub(win_comp_before.indirect_arg_cpu_uploads),
        "compaction_readbacks": win_comp_after.compaction_readbacks.saturating_sub(win_comp_before.compaction_readbacks),
    });

    let measured_steps = args.steps - 1;
    checks.check(
        "steady_state_no_state_trail_counter_or_arg_upload",
        res_delta_win["particle_state_uploads"] == 0
            && res_delta_win["trail_ring_uploads"] == 0
            && res_delta_win["counter_resets"] == 0
            && res_delta_win["resident_seeds"] == 0
            && comp_delta_win["indirect_arg_cpu_uploads"] == 0,
        format!(
            "over {measured_steps} timed steps: state_uploads={} trail_uploads={} counter_resets={} seeds={} arg_cpu_uploads={}",
            res_delta_win["particle_state_uploads"],
            res_delta_win["trail_ring_uploads"],
            res_delta_win["counter_resets"],
            res_delta_win["resident_seeds"],
            comp_delta_win["indirect_arg_cpu_uploads"]
        ),
    );
    checks.check(
        "steady_state_zero_gpu_allocation",
        alloc_delta_win.buffers_created == 0
            && alloc_delta_win.textures_created == 0
            && alloc_delta_win.bind_groups_created == 0
            && alloc_delta_win.buffer_bytes_allocated == 0,
        format!(
            "over {measured_steps} timed steps: buffers={} textures={} bind_groups={} bytes={} reuses(b/t/bg)={}/{}/{}",
            alloc_delta_win.buffers_created,
            alloc_delta_win.textures_created,
            alloc_delta_win.bind_groups_created,
            alloc_delta_win.buffer_bytes_allocated,
            alloc_delta_win.buffer_reuses,
            alloc_delta_win.texture_reuses,
            alloc_delta_win.bind_group_reuses,
        ),
    );
    checks.check(
        "compaction_dispatched_on_gpu_every_step",
        comp_delta_win["alive_compaction_steps"] == measured_steps as u64
            && comp_delta_win["compaction_dispatches"] == (measured_steps * 3) as u64
            && comp_delta_win["compaction_readbacks"] == 4,
        format!(
            "alive_compaction_steps={} (x3 raw dispatches = {}) readbacks={} (4 checkpoint readbacks at quarters) uniform_uploads={}",
            comp_delta_win["alive_compaction_steps"],
            comp_delta_win["compaction_dispatches"],
            comp_delta_win["compaction_readbacks"],
            res_delta_win["uniform_uploads"]
        ),
    );
    checks.check(
        "uniform_upload_each_step_only",
        res_delta_win["uniform_uploads"] == measured_steps as u64
            && res_delta_win["resident_steps"] == measured_steps as u64,
        format!(
            "uniform_uploads={} resident_steps={} over {measured_steps} steps (one 112-byte pt_u uniform block per step; particle/trail/args state stays on GPU)",
            res_delta_win["uniform_uploads"], res_delta_win["resident_steps"]
        ),
    );

    let all_checkpoints_consistent = checkpoints
        .iter()
        .all(|c| c["args_consistent"].as_bool() == Some(true));
    checks.check(
        "checkpoint_indirect_args_match_index_lists",
        all_checkpoints_consistent,
        format!("{} checkpoints, args_consistent on all", checkpoints.len()),
    );
    let first_alive = alive_series.first().map(|(_, c)| *c).unwrap_or(0);
    let last_alive = alive_series.last().map(|(_, c)| *c).unwrap_or(u32::MAX);
    let distinct_counts: std::collections::BTreeSet<u32> =
        alive_series.iter().map(|(_, c)| *c).collect();
    checks.check(
        "alive_count_evolves_on_gpu_and_reaches_zero",
        first_alive > last_alive && last_alive == 0 && distinct_counts.len() >= 3,
        format!(
            "alive count at checkpoints: {:?} (distinct={} final={})",
            alive_series,
            distinct_counts.len(),
            last_alive
        ),
    );

    // Set-verification on a fresh runner while the alive count is still non-zero: read the
    // post-step particle array and the compaction list from the same GPU state and compare the
    // alive/trail sets against the CPU `is_alive()` predicate; also prove there are no
    // duplicates / out-of-range indices. (The measured run itself is already all-dead at the
    // final checkpoint, so verifying there would be vacuous.)
    let verify_steps = 20usize.min(args.steps);
    let mut verify_runner = AdvancedParticlesGpuRunner::new(device, None);
    for _ in 0..verify_steps.saturating_sub(1) {
        let _ = verify_runner.step_resident_timed(device, queue, &seed)?;
    }
    let verify_step_out = verify_runner.step_resident_with_readback(device, queue, &seed)?;
    let verify_rb = verify_runner.read_compaction_state(device, queue)?;
    let expected_alive: Vec<u32> = verify_step_out
        .particles
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_alive())
        .map(|(i, _)| i as u32)
        .collect();
    let expected_trail: Vec<u32> = verify_step_out
        .particles
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_alive() && (p.state_meta[0] & 8) != 0)
        .map(|(i, _)| i as u32)
        .collect();
    let mut got_alive = verify_rb.alive_indices.clone();
    got_alive.sort_unstable();
    let mut got_trail = verify_rb.trail_indices.clone();
    got_trail.sort_unstable();
    let no_dup_alive = got_alive.windows(2).all(|w| w[0] != w[1]);
    let in_range = verify_rb
        .alive_indices
        .iter()
        .chain(verify_rb.trail_indices.iter())
        .all(|&i| i < args.particles as u32);
    let set_equal = got_alive == expected_alive && got_trail == expected_trail;
    checks.check(
        "alive_set_matches_cpu_predicate_on_gpu_state",
        set_equal
            && no_dup_alive
            && in_range
            && verify_rb.args_consistent()
            && verify_rb.alive_count() > 0,
        format!(
            "fresh runner after {} steps: alive={} (cpu={}) trail={} (cpu={}) no_dup={} in_range={} args={:?}",
            verify_steps,
            verify_rb.alive_count(),
            expected_alive.len(),
            verify_rb.trail_count(),
            expected_trail.len(),
            no_dup_alive,
            in_range,
            verify_rb.billboard_args
        ),
    );

    // Timing statistics (timestamps if supported, otherwise null + NOT_MEASURED).
    let total_samples: Vec<f64> = samples.iter().map(|t| t.total_ms).collect();
    let step_ms: Vec<f64> = samples.iter().map(|t| t.particle_step_ms).collect();
    let sub_ms: Vec<f64> = samples.iter().map(|t| t.sub_emitter_ms).collect();
    let compact_ms: Vec<f64> = samples.iter().map(|t| t.alive_compaction_ms).collect();
    let trail_ms: Vec<f64> = samples.iter().map(|t| t.trail_geometry_ms).collect();
    let timing_measured = timestamps_supported && total_samples.len() == args.steps;
    checks.check(
        "gpu_timestamps_recorded_for_each_step",
        timing_measured,
        format!(
            "timestamp queries supported={timestamps_supported}, samples={} / {} (seed step + measured loop)",
            total_samples.len(),
            args.steps
        ),
    );
    let total_stats = stats_json(&total_samples);
    let p95_total = if !total_samples.is_empty() {
        total_stats["p95_ms"].as_f64().unwrap_or(f64::NAN)
    } else {
        f64::NAN
    };
    let p50_total = if !total_samples.is_empty() {
        total_stats["p50_ms"].as_f64().unwrap_or(f64::NAN)
    } else {
        f64::NAN
    };
    if timing_measured {
        checks.check(
            "gpu_sim_fits_60hz_step_budget",
            p95_total < 16.666_667,
            format!(
                "p95 GPU particle compute total={p95_total:.4} ms, p50={p50_total:.4} ms vs 16.667 ms step budget (dt=1/60 s)"
            ),
        );
    } else {
        checks.check(
            "gpu_sim_fits_60hz_step_budget",
            false,
            "NOT_MEASURED: timestamp queries unavailable or samples incomplete",
        );
    }

    let seed_readback_json = checkpoint_json(1, &seed_readback);
    eprintln!(
        "[continuum-indirect] timestamp_supported={} measured={} samples={} p50={:.4} ms p95={:.4} ms",
        timestamps_supported,
        timing_measured,
        total_samples.len(),
        p50_total,
        p95_total
    );
    let verify_json = checkpoint_json(verify_steps, &verify_rb);
    let _ = (
        &alloc_after_seed,
        &alloc_after_seed_readback,
        seed_step_out.dispatch_ms,
    );

    // ========================================================================================
    // Part 2 — real unified renderer: off/on pixels, indirect draw, steady-state zero alloc
    // ========================================================================================
    let mut renderer = UnifiedSceneRenderer::new(Some(&gpu));
    let off_input = frame_input(camera(), args.size);
    // first off frame warms the caches; the second is the aligned off baseline
    let _ = renderer.render_frame(Some(&gpu), &off_input)?;
    let off_out = renderer.render_frame(Some(&gpu), &off_input)?;
    let off_hdr_sha = hdr_digest(&off_out);
    let off_rgba_sha = rgba8_digest(&off_out);

    let mut on_input = frame_input(camera(), args.size);
    on_input.particles = Some(seed.clone());

    let alloc_before_seed = renderer.gpu_alloc_metrics();
    let seed_out = renderer.render_frame(Some(&gpu), &on_input)?;
    let unified_alloc_after_seed = renderer.gpu_alloc_metrics();
    let seed_alloc_delta = unified_alloc_after_seed.delta_since(alloc_before_seed);
    let unified_res_after_seed = renderer
        .particle_residency_metrics()
        .ok_or("unified particle runner missing after seed frame")?;
    let unified_comp_after_seed = renderer
        .particle_compaction_metrics()
        .ok_or("unified compaction metrics missing after seed frame")?;
    let unified_rb_seed = renderer
        .particle_compaction_readback(Some(&gpu))
        .ok_or("unified particle runner missing after seed frame")?;
    let unified_rb_seed = unified_rb_seed?;

    checks.check(
        "unified_seed_frame_uploads_state_once",
        unified_res_after_seed.particle_state_uploads == 1
            && unified_res_after_seed.trail_ring_uploads == 1
            && unified_res_after_seed.counter_resets == 1
            && unified_res_after_seed.resident_seeds == 1
            && unified_res_after_seed.resident_steps == 1
            && unified_res_after_seed.uniform_uploads == 1,
        format!(
            "uploads p/t/reset/seeds/steps/uniform = {}/{}/{}/{}/{}/{}; seed alloc delta buffers={} bytes={}",
            unified_res_after_seed.particle_state_uploads,
            unified_res_after_seed.trail_ring_uploads,
            unified_res_after_seed.counter_resets,
            unified_res_after_seed.resident_seeds,
            unified_res_after_seed.resident_steps,
            unified_res_after_seed.uniform_uploads,
            seed_alloc_delta.buffers_created,
            seed_alloc_delta.buffer_bytes_allocated
        ),
    );
    checks.check(
        "unified_seed_indirect_args_consistent",
        unified_rb_seed.args_consistent() && unified_rb_seed.alive_count() > 0,
        format!(
            "alive={} billboard_args={:?} trail={} ribbon_args={:?}",
            unified_rb_seed.alive_count(),
            unified_rb_seed.billboard_args,
            unified_rb_seed.trail_count(),
            unified_rb_seed.ribbon_args
        ),
    );

    // Steady-state window (seed readback buffers are already allocated).
    let steady_alloc_before = renderer.gpu_alloc_metrics();
    let steady_res_before = renderer
        .particle_residency_metrics()
        .ok_or("unified residency metrics missing")?;
    let steady_comp_before = renderer
        .particle_compaction_metrics()
        .ok_or("unified compaction metrics missing")?;

    let mut unified_checkpoints: Vec<Value> = vec![{
        let mut v = checkpoint_json(1, &unified_rb_seed);
        v["frame_step"] = json!(1);
        v
    }];
    let mut unified_alive_series: Vec<(usize, u32)> = vec![(1, unified_rb_seed.alive_count())];
    let mut steady_rows: Vec<Value> = Vec::new();
    let mut sample_step_hashes: Vec<Value> = Vec::new();
    let mut all_steady_zero_alloc = true;
    let mut all_steady_no_state_upload = true;
    let mut all_steady_uniform_one = true;
    let mut on_cur = seed_out.clone();
    let mut mid_capture: Option<UnifiedRenderFrameOutput> = None;
    let mut prev_alloc = renderer.gpu_alloc_metrics();
    let mut prev_res = unified_res_after_seed;
    let mut prev_comp = unified_comp_after_seed;
    let quarter = args.steps / 4;
    let mid_step = args.steps / 2;

    for frame_step in 2..=args.steps {
        let out = renderer.render_frame(Some(&gpu), &on_input)?;
        let cur_alloc = renderer.gpu_alloc_metrics();
        let cur_res = renderer
            .particle_residency_metrics()
            .ok_or("unified residency metrics missing")?;
        let cur_comp = renderer
            .particle_compaction_metrics()
            .ok_or("unified compaction metrics missing")?;
        let da = cur_alloc.delta_since(prev_alloc);
        let res_d = json!({
            "particle_state_uploads": cur_res.particle_state_uploads.saturating_sub(prev_res.particle_state_uploads),
            "trail_ring_uploads": cur_res.trail_ring_uploads.saturating_sub(prev_res.trail_ring_uploads),
            "counter_resets": cur_res.counter_resets.saturating_sub(prev_res.counter_resets),
            "uniform_uploads": cur_res.uniform_uploads.saturating_sub(prev_res.uniform_uploads),
            "resident_seeds": cur_res.resident_seeds.saturating_sub(prev_res.resident_seeds),
            "resident_steps": cur_res.resident_steps.saturating_sub(prev_res.resident_steps),
        });
        let comp_d = compaction_delta(cur_comp, prev_comp);

        let zero_alloc = da.buffers_created == 0
            && da.textures_created == 0
            && da.bind_groups_created == 0
            && da.buffer_bytes_allocated == 0;
        let no_state = res_d["particle_state_uploads"] == 0
            && res_d["trail_ring_uploads"] == 0
            && res_d["counter_resets"] == 0
            && res_d["resident_seeds"] == 0;
        let uniform_one = res_d["uniform_uploads"] == 1;
        all_steady_zero_alloc &= zero_alloc;
        all_steady_no_state_upload &= no_state;
        all_steady_uniform_one &= uniform_one;

        // Keep a compact per-frame record for every frame (hashes + delta flags).
        if frame_step <= 4
            || frame_step == mid_step
            || frame_step == args.steps
            || frame_step % quarter == 0
        {
            steady_rows.push(json!({
                "frame_step": frame_step,
                "hdr_sha256": hdr_digest(&out),
                "rgba8_sha256": rgba8_digest(&out),
                "gpu_alloc_delta": alloc_json(da),
                "residency_delta": res_d,
                "compaction_delta": comp_d,
                "draw_calls": out.telemetry.draw_calls,
            }));
        }
        sample_step_hashes.push(json!({
            "frame_step": frame_step,
            "hdr_sha256": hdr_digest(&out),
        }));

        if frame_step % quarter == 0 || frame_step == args.steps {
            let rb = renderer
                .particle_compaction_readback(Some(&gpu))
                .ok_or("unified particle runner missing at checkpoint")?;
            let rb = rb?;
            let mut cj = checkpoint_json(frame_step, &rb);
            cj["frame_step"] = json!(frame_step);
            unified_checkpoints.push(cj);
            unified_alive_series.push((frame_step, rb.alive_count()));
        }
        if frame_step == mid_step {
            mid_capture = Some(out.clone());
        }
        prev_alloc = cur_alloc;
        prev_res = cur_res;
        prev_comp = cur_comp;
        on_cur = out;
    }

    let steady_alloc_after = renderer.gpu_alloc_metrics();
    let steady_res_after = renderer
        .particle_residency_metrics()
        .ok_or("unified residency metrics missing")?;
    let steady_comp_after = renderer
        .particle_compaction_metrics()
        .ok_or("unified compaction metrics missing")?;
    let steady_alloc_delta = steady_alloc_after.delta_since(steady_alloc_before);
    let steady_res_delta = residency_delta(steady_res_after, steady_res_before);
    let steady_comp_delta = compaction_delta(steady_comp_after, steady_comp_before);
    let steady_frames = args.steps - 1;

    checks.check(
        "unified_steady_frames_zero_gpu_allocation",
        all_steady_zero_alloc
            && steady_alloc_delta.buffers_created == 0
            && steady_alloc_delta.textures_created == 0
            && steady_alloc_delta.bind_groups_created == 0
            && steady_alloc_delta.buffer_bytes_allocated == 0,
        format!(
            "{} steady frames: buffers={} textures={} bind_groups={} bytes={}",
            steady_frames,
            steady_alloc_delta.buffers_created,
            steady_alloc_delta.textures_created,
            steady_alloc_delta.bind_groups_created,
            steady_alloc_delta.buffer_bytes_allocated
        ),
    );
    checks.check(
        "unified_steady_frames_no_state_upload_or_counter_reset",
        all_steady_no_state_upload && all_steady_uniform_one,
        format!(
            "{} steady frames: total state_uploads={} trail_uploads={} counter_resets={} seeds={} uniform_uploads={} resident_steps={} (each frame exactly one uniform upload)",
            steady_frames,
            steady_res_delta["particle_state_uploads"],
            steady_res_delta["trail_ring_uploads"],
            steady_res_delta["counter_resets"],
            steady_res_delta["resident_seeds"],
            steady_res_delta["uniform_uploads"],
            steady_res_delta["resident_steps"]
        ),
    );
    checks.check(
        "unified_compaction_indirect_every_frame",
        steady_comp_delta["alive_compaction_steps"] == steady_frames as u64
            && steady_comp_delta["compaction_dispatches"] == (steady_frames * 3) as u64
            && steady_comp_delta["indirect_arg_cpu_uploads"] == 0,
        format!(
            "{} steady frames: alive_compaction_steps={} compaction_dispatches={} arg_cpu_uploads={} (cumulative cpu uploads={})",
            steady_frames,
            steady_comp_delta["alive_compaction_steps"],
            steady_comp_delta["compaction_dispatches"],
            steady_comp_delta["indirect_arg_cpu_uploads"],
            steady_comp_after.indirect_arg_cpu_uploads
        ),
    );
    let unified_checkpoints_consistent = unified_checkpoints
        .iter()
        .all(|c| c["args_consistent"].as_bool() == Some(true));
    checks.check(
        "unified_checkpoints_args_match_index_lists",
        unified_checkpoints_consistent,
        format!(
            "{} checkpoints: {:?}",
            unified_checkpoints.len(),
            unified_alive_series
        ),
    );
    let unified_first_alive = unified_alive_series.first().map(|(_, c)| *c).unwrap_or(0);
    let unified_last_alive = unified_alive_series
        .last()
        .map(|(_, c)| *c)
        .unwrap_or(u32::MAX);
    checks.check(
        "unified_alive_count_evolves_and_reaches_zero",
        unified_first_alive > unified_last_alive && unified_last_alive == 0,
        format!("alive at unified checkpoints: {:?}", unified_alive_series),
    );

    // Off control after the sequence, then the all-dead frame vs off.
    let off_after = renderer.render_frame(Some(&gpu), &off_input)?;
    let final_out = on_cur;
    let off_after_sha = hdr_digest(&off_after);
    let final_on_sha = hdr_digest(&final_out);
    let final_equals_off =
        final_out.hdr_rgba32f == off_after.hdr_rgba32f && final_out.rgba8 == off_after.rgba8;
    checks.check(
        "unified_all_dead_indirect_draw_equals_off_frame",
        unified_last_alive == 0 && final_equals_off,
        format!(
            "final alive={} final_on_hdr={} off_after_hdr={} byte_identical={}",
            unified_last_alive, final_on_sha, off_after_sha, final_equals_off
        ),
    );

    let diff_on = diff_hdr(&off_out.hdr_rgba32f, &seed_out.hdr_rgba32f);
    let diff_final = diff_hdr(&off_out.hdr_rgba32f, &final_out.hdr_rgba32f);
    checks.check(
        "unified_effect_on_visible_pixel_delta",
        diff_on.changed_pixels > 0 && diff_on.changed_pixels < diff_on.total_pixels,
        format!(
            "off -> seeded-on (after 1 resident step): changed {}/{} pixels, mean|delta|={:.5}, max|delta|={:.3}",
            diff_on.changed_pixels,
            diff_on.total_pixels,
            diff_on.mean_abs_channel_delta,
            diff_on.max_abs_channel_delta
        ),
    );

    // ---- Best-effort GPU profile of the blocking-capture render path. UnifiedEncoderTimestamps
    // uses marker compute passes on backends without TIMESTAMP_QUERY_INSIDE_ENCODERS; on Apple
    // Metal that pre-existing profiler returned "Invalid GPU timestamps for geometry_shadows",
    // so it is recorded as NOT_MEASURED with its exact error instead of failing this proof (the
    // particle compute timings above come from the runner's own timestamp queries).
    let mut profile_json = json!({
        "status": "NOT_MEASURED",
        "reason": "TIMESTAMP_QUERY unavailable",
    });
    if timestamps_supported {
        let attempt = (|| -> Result<Value, Box<dyn Error>> {
            let mut prof_off_renderer = UnifiedSceneRenderer::new(Some(&gpu));
            let _ = prof_off_renderer.profile_frame_blocking_capture(&gpu, &off_input);
            let prof_off = prof_off_renderer.profile_frame_blocking_capture(&gpu, &off_input)?;

            let mut prof_on_input = frame_input(camera(), args.size);
            prof_on_input.particles = Some(seed.clone());
            let mut prof_on_renderer = UnifiedSceneRenderer::new(Some(&gpu));
            let _ = prof_on_renderer.profile_frame_blocking_capture(&gpu, &prof_on_input)?;
            let prof_on = prof_on_renderer.profile_frame_blocking_capture(&gpu, &prof_on_input)?;

            let names = |cmds: &[foreplay_render::unified_pipeline::UnifiedGpuCommandTiming]| {
                cmds.iter()
                    .map(|c| json!({"name": c.name, "elapsed_ms": c.elapsed_ms}))
                    .collect::<Vec<_>>()
            };
            let overlay_on = prof_on
                .commands
                .iter()
                .find(|c| c.name == "surface_overlay")
                .map(|c| c.elapsed_ms);
            let overlay_off = prof_off
                .commands
                .iter()
                .find(|c| c.name == "surface_overlay")
                .map(|c| c.elapsed_ms);
            Ok(json!({
                "status": if overlay_on.is_some() { "measured" } else { "NOT_MEASURED" },
                "off": {
                    "commands": names(&prof_off.commands),
                    "gpu_timeline_span_ms": prof_off.gpu_timeline_span_ms,
                },
                "on_step2": {
                    "commands": names(&prof_on.commands),
                    "gpu_timeline_span_ms": prof_on.gpu_timeline_span_ms,
                    "surface_overlay_ms": overlay_on,
                    "particles_output_present": prof_on.frame.particles_output.is_some(),
                },
                "off_surface_overlay_ms": overlay_off,
                "note": "profile_frame_blocking_capture: hardware timestamp queries around the geometry/shadow, lighting, surface-overlay (indirect particles) and tonemap encoders. The particle compute is submitted separately by the runner and is measured by gpu_step_timings, not by this profile span.",
            }))
        })();
        match attempt {
            Ok(v) => profile_json = v,
            Err(e) => {
                profile_json = json!({
                    "status": "NOT_MEASURED",
                    "reason": format!("UnifiedEncoderTimestamps failed on this backend: {e}"),
                });
            }
        }
    }
    let profile_status = profile_json["status"].as_str().unwrap_or("NOT_MEASURED").to_string();

    // ---- Static source check: the compiled unified draw path really is indirect.
    let unified_src = fs::read_to_string(
        args.repo_root
            .join("crates/foreplay-render/src/unified_pipeline.rs"),
    )?;
    let uses_indirect = unified_src.contains("rpass.draw_indirect(")
        && unified_src.contains("let pi = pt_alive[slot];")
        && unified_src.contains("let slot = vid / verts_per_particle;");
    let has_old_full_array = unified_src.contains("rpass.draw(0..(gpu_particle_count * 6), 0..1)");
    checks.check(
        "unified_source_draws_via_draw_indirect",
        uses_indirect && !has_old_full_array,
        format!(
            "unified_pipeline.rs: draw_indirect present={} pt_alive[slot] present={} old full-array draw present={}",
            unified_src.contains("rpass.draw_indirect("),
            unified_src.contains("let pi = pt_alive[slot];"),
            has_old_full_array
        ),
    );

    // ========================================================================================
    // Captures + receipt
    // ========================================================================================
    let off_png = out_dir.join("capture-off.png");
    let on_png = out_dir.join("capture-on.png");
    let diff_png = out_dir.join("capture-on-minus-off.png");
    let mid_png = out_dir.join("capture-on-mid.png");
    let final_png = out_dir.join("capture-on-final.png");
    save_png(&off_png, args.size, args.size, &off_out.rgba8)?;
    save_png(&on_png, args.size, args.size, &seed_out.rgba8)?;
    save_diff_png(
        &diff_png,
        args.size,
        args.size,
        &off_out.hdr_rgba32f,
        &seed_out.hdr_rgba32f,
    )?;
    if let Some(mid) = &mid_capture {
        save_png(&mid_png, args.size, args.size, &mid.rgba8)?;
    }
    save_png(&final_png, args.size, args.size, &final_out.rgba8)?;

    let gpu_step_timings = json!({
        "supported": timestamps_supported,
        "samples": if timing_measured { total_samples.len() } else { 0 },
        "total_ms": total_stats,
        "particle_step_ms": stats_json(&step_ms),
        "sub_emitter_ms": stats_json(&sub_ms),
        "alive_compaction_ms": stats_json(&compact_ms),
        "trail_geometry_ms": stats_json(&trail_ms),
        "raw_total_ms": if timing_measured { json!(total_samples) } else { Value::Null },
        "scope": "wgpu QueryType::Timestamp, five timestamps around cs_particles_step -> cs_consume_sub_emitters -> cs_reset_draw_args+cs_compact_alive -> cs_build_trail_geometry; readback/wait excluded. The seed/first step is included as sample 0 (timers initialised before it).",
    });

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "slice": "G4c — GPU alive compaction + indirect particle draw for AdvancedParticlesGpuRunner in the unified renderer",
        "status": if checks.all_pass() { "pass" } else { "fail" },
        "adapter_info": adapter_info,
        "hardware_accelerated": hardware,
        "features": {
            "timestamp_query": device.features().contains(wgpu::Features::TIMESTAMP_QUERY),
            "timestamp_query_inside_encoders": device.features().contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
        },
        "config": {
            "particles": args.particles,
            "steps": args.steps,
            "size_px": args.size,
            "seed": args.seed,
            "dt_seconds": DT_SECONDS,
            "trail_capacity": 2,
            "ribbon_sections": 1,
            "seed_alive_fraction_including_initial_dead_slots": "every 10th slot is AdvancedGpuParticle::dead(); lifetimes uniform in [0.05, 1.95] s so the GPU alive count decays to 0 by the final step",
            "layout": "seed.trail_ring = particles * trail_capacity; sim.ribbon_mesh.sections = 1; seed.resident_state = true",
        },
        "benchmark_100k": {
            "seed_step_wall_ms_excluding_setup": seed_wall_ms,
            "seed_step": {
                "residency": residency_json(resid_after_seed),
                "gpu_alloc": alloc_json(alloc_after_seed),
                "compaction": compaction_json(compaction_after_seed),
                "checkpoint": seed_readback_json,
            },
            "alloc_after_seed_readback_staging": alloc_json(alloc_after_seed_readback),
            "steady_window_steps": measured_steps,
            "steady_window_residency_delta": res_delta_win,
            "steady_window_gpu_alloc_delta": alloc_json(alloc_delta_win),
            "steady_window_compaction_delta": comp_delta_win,
            "alive_checkpoints": checkpoints,
            "final_residency_cumulative": residency_json(runner.residency_metrics()),
            "final_gpu_alloc_cumulative": alloc_json(runner.metrics()),
            "final_compaction_cumulative": compaction_json(runner.compaction_metrics()),
            "verification_step_checkpoint": verify_json,
            "gpu_step_timings": gpu_step_timings,
        },
        "scale_gate": {
            "target_particles": args.particles,
            "step_budget_60hz_ms": 16.666_667,
            "wave1_p95_2ms_target_ms": 2.0,
            "p95_gpu_particle_compute_ms": if timing_measured { json!(p95_total) } else { json!("NOT_MEASURED") },
            "p50_gpu_particle_compute_ms": if timing_measured { json!(p50_total) } else { json!("NOT_MEASURED") },
            "p95_within_60hz_step_budget": timing_measured && p95_total < 16.666_667,
            "p95_within_2ms_target": timing_measured && p95_total < 2.0,
            "note": "GPU time only (timestamp queries) for the four particle compute stages at 100k particles; not a full-frame or presentation claim. GPU render-encoder times are under unified.gpu_profile.",
        },
        "unified": {
            "width": args.size,
            "height": args.size,
            "view": "UnifiedSceneRenderer::render_frame (BlockingCapture) — the real unified HDR scene renderer; same slab+key-light+camera scene as the Wave C/D proofs",
            "off": {
                "hdr_sha256": off_hdr_sha,
                "rgba8_sha256": off_rgba_sha,
                "draw_calls": off_out.telemetry.draw_calls,
                "triangles": off_out.telemetry.triangles,
                "particles_output_present": off_out.particles_output.is_some(),
            },
            "seed_on_frame": {
                "hdr_sha256": hdr_digest(&seed_out),
                "rgba8_sha256": rgba8_digest(&seed_out),
                "draw_calls": seed_out.telemetry.draw_calls,
                "triangles": seed_out.telemetry.triangles,
                "particles_output_present": seed_out.particles_output.is_some(),
                "alloc_delta_vs_before": alloc_json(seed_alloc_delta),
                "residency_after": residency_json(unified_res_after_seed),
                "compaction_after": compaction_json(unified_comp_after_seed),
            },
            "steady_window_frames": steady_frames,
            "steady_window_alloc_delta": alloc_json(steady_alloc_delta),
            "steady_window_residency_delta": steady_res_delta,
            "steady_window_compaction_delta": steady_comp_delta,
            "steady_rows": steady_rows,
            "all_step_hdr_hashes": sample_step_hashes,
            "checkpoints": unified_checkpoints,
            "final_residency_cumulative": residency_json(steady_res_after),
            "final_compaction_cumulative": compaction_json(steady_comp_after),
            "final_on_frame_hdr_sha256": final_on_sha,
            "off_after_sequence_hdr_sha256": off_after_sha,
            "final_on_equals_off": final_equals_off,
            "pixel_diff_seed_on_vs_off": diff_on.to_json(),
            "pixel_diff_final_on_vs_off": diff_final.to_json(),
            "gpu_profile": profile_json,
            "triangle_telemetry_note": "telemetry.triangles no longer counts GPU-indirect particle triangles (the count lives on the GPU); use the compaction readback args for the actual drawn vertex count.",
        },
        "captures": {
            "off_png": "capture-off.png",
            "on_png": "capture-on.png",
            "on_minus_off_png": "capture-on-minus-off.png",
            "on_mid_png": "capture-on-mid.png",
            "on_final_png": "capture-on-final.png",
        },
        "not_measured": if profile_status == "measured" {
            json!([])
        } else {
            json!([{
                "what": "unified render-encoder GPU profile (profile_frame_blocking_capture)",
                "status": "NOT_MEASURED",
                "reason": profile_json["reason"],
            }])
        },
        "checks": checks.to_json(),
        "not_claimed": [
            "no cross-backend run: measured on this Apple M5 / Metal host only (WgpuRenderDevice::is_hardware_accelerated() == true)",
            "compacted index-list order is atomic-scheduling order (no stable prefix sum); the alive set/count and indirect args are exact, additive blending is order-independent",
            "no per-frame spawn/burst channel: the authored 100k seed is uploaded once and stepped in place; sub_emitters are still rejected by step_resident (stateless oracle only)",
            "no single GPU timestamp span covers compute + render: particle compute timings are the runner timestamps; the render-encoder timings are the unified blocking-capture profile",
            "telemetry.triangles excludes the GPU-driven indirect particle triangles (only draw_calls is recorded for the indirect draws)",
            "profile_frame / profile_frame_blocking_capture allocate their own query sets/staging buffers per call and are verification-only, excluded from the steady-state zero-allocation claim",
            "no Tessera / editor / nanite / ContinuumWorld / Tier 0–2 / IR recipe changes",
            "no claim about C-02 closure beyond this slice: the remaining gate rows (game event / WorldField input, etc.) are untouched",
        ],
    });

    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    write_manifest(&out_dir, &args.repo_root)?;

    println!("wrote {}", out_dir.join("receipt.json").display());
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    println!(
        "100k GPU particle compute: p50={:.4} ms p95={:.4} ms (timestamp queries={})",
        if timing_measured { p50_total } else { f64::NAN },
        if timing_measured { p95_total } else { f64::NAN },
        timestamps_supported
    );
    println!(
        "off->on: changed {}/{} px; final alive={} final_equals_off={}",
        diff_on.changed_pixels, diff_on.total_pixels, unified_last_alive, final_equals_off
    );
    if !checks.all_pass() {
        return Err(format!(
            "{} checks failed",
            checks.entries.iter().filter(|(_, ok, _)| !ok).count()
        )
        .into());
    }
    println!("PASS: continuum indirect scale (GPU alive compaction + indirect particle draw)");
    Ok(())
}
