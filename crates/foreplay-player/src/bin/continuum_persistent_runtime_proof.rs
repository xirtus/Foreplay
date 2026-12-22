// SPDX-License-Identifier: MPL-2.0
//! Continuum persistent-runtime slice (C-A, first step) proof.
//!
//! This tool exercises the **stateful** path of the cached
//! `AdvancedParticlesGpuRunner`:
//!
//! 1. One authored effect document (`authored_effect.json`) seeds an initial particle state that
//!    is uploaded to the GPU once. Subsequent `step_resident` calls upload only the per-step
//!    uniform/dynamics blocks and step `pt_p` / `pt_tr` / `pt_cnt` in place (no whole-array
//!    particle re-upload, no counter zeroing). The legacy stateless `run` oracle is kept.
//! 2. A stateful multi-step determinism receipt: two fresh runners stepped N times from the same
//!    seed produce identical per-step particle digests, and a CPU reference iterated N times
//!    agrees within tolerance.
//! 3. One real consumer proof: the cached unified renderer
//!    (`UnifiedSceneRenderer::render_frame`) is driven with `UnifiedRenderFrameInput.particles`
//!    whose `resident_state` flag selects the stateful path. Effect-off / effect-on frames are
//!    captured from the same camera and scene; the resident upload/allocation counters prove the
//!    steady-state frames do not re-upload particle state or recreate GPU resources.
//!
//! What this is NOT: no 100k/60Hz claim, no indirect/alive-compaction draw, no IR schema
//! (`ContinuumRecipe`), no production runtime producer. See
//! `docs/design/continuum-persistent-runtime-v1/README.md`.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_persistent_runtime_proof -- \
//!       --out docs/design/continuum-persistent-runtime-v1 [--recipe <path>] [--steps 12]

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_math::{Mat4, Vec3};
use foreplay_render::gi_probes::{GiEnvironment, PmremCubemap};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, AdvancedParticleSimOutput,
    AdvancedParticlesGpuRunner, ParticleResidencyMetrics, RibbonTrailMesh,
    step_advanced_particles_cpu,
};
use foreplay_render::{
    ClusteredLight3D, HardwareDrawItem3D, PerspectiveCamera3D, UnifiedPipelineConfig,
    UnifiedRenderFrameInput, UnifiedRenderFrameOutput, UnifiedSceneRenderer, WgpuRenderDevice,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECIPE_SCHEMA: &str = "continuum.persistent-effect-recipe/v1";
const USAGE: &str = "\
continuum_persistent_runtime_proof — stateful AdvancedParticlesGpuRunner + unified consumer proof

USAGE:
    continuum_persistent_runtime_proof [--out <dir>] [--recipe <path>] [--steps <n>]

  --out <dir>      Output directory for receipt.json + PNG captures
                   (default: docs/design/continuum-persistent-runtime-v1)
  --recipe <path>  Authored effect JSON (default: <out>/authored_effect.json)
  --steps <n>      Number of stateful resident steps per sequence (default 12, min 8)
";

const CAPTURE_SIZE: u32 = 160;

// ------------------------------------------------------------------------------------------
// Authored effect document (data, not a Rust literal)
// ------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Units {
    length: String,
    time: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RibbonRecipe {
    sections: u32,
    size_m: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct EmitterRecipe {
    shape: String,
    center_m: [f32; 3],
    shell_radius_m: f32,
    shell_jitter: f32,
    radial_speed_mps: [f32; 2],
    tangential_speed_mps: [f32; 2],
    lifetime_s: [f32; 2],
    radius_m: [f32; 2],
    color_linear: [f32; 3],
    color_jitter: f32,
    emit_trail: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct BudgetRecipe {
    particle_cap: u32,
    trail_capacity: u32,
    tier: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    schema: String,
    id: String,
    seed: u32,
    units: Units,
    particle_count: u32,
    dt_seconds: f32,
    gravity_mps2: [f32; 3],
    damping_per_second: f32,
    trail_capacity: u32,
    ribbon: RibbonRecipe,
    emitter: EmitterRecipe,
    budget: BudgetRecipe,
}

impl Recipe {
    fn validate(&self) -> Result<(), String> {
        if self.schema != RECIPE_SCHEMA {
            return Err(format!(
                "recipe schema {:?} != {RECIPE_SCHEMA:?}",
                self.schema
            ));
        }
        if self.units.length != "m" || self.units.time != "s" {
            return Err(format!(
                "recipe units must be {{length: m, time: s}}, got {:?}/{:?}",
                self.units.length, self.units.time
            ));
        }
        if self.emitter.shape != "sphere_shell" {
            return Err(format!(
                "unsupported emitter shape {:?} in this proof slice",
                self.emitter.shape
            ));
        }
        if self.particle_count == 0 || self.particle_count > 1_000_000 {
            return Err(format!(
                "particle_count {} out of range",
                self.particle_count
            ));
        }
        if self.budget.particle_cap != self.particle_count {
            return Err(format!(
                "budget.particle_cap {} != particle_count {}",
                self.budget.particle_cap, self.particle_count
            ));
        }
        if self.budget.trail_capacity != self.trail_capacity {
            return Err(format!(
                "budget.trail_capacity {} != trail_capacity {}",
                self.budget.trail_capacity, self.trail_capacity
            ));
        }
        if !(2..=32).contains(&self.trail_capacity) {
            return Err("trail_capacity must be in [2, 32]".into());
        }
        if self.ribbon.sections == 0 || self.ribbon.sections >= self.trail_capacity {
            return Err("ribbon.sections must be in [1, trail_capacity)".into());
        }
        if self.dt_seconds <= 0.0 || self.dt_seconds > 0.25 {
            return Err("dt_seconds out of range".into());
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------
// Deterministic initial-state builder (SplitMix64; no external RNG state)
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

fn camera() -> PerspectiveCamera3D {
    let mut camera = PerspectiveCamera3D::new(Vec3::new(0.0, 0.55, 3.6), 45.0, 1.0);
    camera.look_at(Vec3::new(0.0, 0.2, 0.0), Vec3::Y);
    camera
}

/// Build the authored initial state as an `AdvancedParticleSimInput` with
/// `resident_state = true`: the unified renderer will seed it once and then step in place.
fn seed_input(recipe: &Recipe, camera_eye: Vec3) -> AdvancedParticleSimInput {
    let center = Vec3::from_array(recipe.emitter.center_m);
    let mut state = recipe.seed as u64;
    let n = recipe.particle_count as usize;
    let mut particles = Vec::with_capacity(n);

    for _ in 0..n {
        // Uniform direction on the unit sphere.
        let z = 2.0 * unit(&mut state) - 1.0;
        let phi = std::f32::consts::TAU * unit(&mut state);
        let rxy = (1.0 - z * z).max(0.0).sqrt();
        let dir = Vec3::new(rxy * phi.cos(), z, rxy * phi.sin());

        let shell = recipe.emitter.shell_radius_m
            * (1.0 - recipe.emitter.shell_jitter
                + 2.0 * recipe.emitter.shell_jitter * unit(&mut state));
        let pos = center + dir * shell;

        // Two tangents to the shell direction give a swirl component.
        let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let t1 = dir.cross(axis).normalize_or_zero();
        let t2 = dir.cross(t1);
        let ang = std::f32::consts::TAU * unit(&mut state);
        let tangent = t1 * ang.cos() + t2 * ang.sin();

        let radial = lerp(
            recipe.emitter.radial_speed_mps[0],
            recipe.emitter.radial_speed_mps[1],
            unit(&mut state),
        );
        let swirl = lerp(
            recipe.emitter.tangential_speed_mps[0],
            recipe.emitter.tangential_speed_mps[1],
            unit(&mut state),
        );
        let vel = dir * radial + tangent * swirl;

        let lifetime = lerp(
            recipe.emitter.lifetime_s[0],
            recipe.emitter.lifetime_s[1],
            unit(&mut state),
        );
        let radius = lerp(
            recipe.emitter.radius_m[0],
            recipe.emitter.radius_m[1],
            unit(&mut state),
        );
        let brightness = 1.0 - recipe.emitter.color_jitter
            + 2.0 * recipe.emitter.color_jitter * unit(&mut state);
        let color = [
            recipe.emitter.color_linear[0] * brightness,
            recipe.emitter.color_linear[1] * brightness,
            recipe.emitter.color_linear[2] * brightness,
        ];
        let particle_seed = (splitmix64(&mut state) & 0xffff_ffff) as u32;

        particles.push(AdvancedGpuParticle::new(
            pos,
            vel,
            lifetime,
            color,
            radius,
            particle_seed,
            recipe.emitter.emit_trail,
        ));
    }

    let mut sim = AdvancedParticleSimInput::new(particles, recipe.trail_capacity);
    sim.dt = recipe.dt_seconds;
    sim.gravity = Vec3::from_array(recipe.gravity_mps2);
    sim.damping = recipe.damping_per_second;
    sim.camera_pos = camera_eye;
    sim.ribbon_mesh = RibbonTrailMesh {
        size: recipe.ribbon.size_m,
        sections: recipe.ribbon.sections,
        taper_tail: true,
    };
    sim.resident_state = true;
    sim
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
    // A dim slab + light so the particle billboards are composited into a non-trivial scene.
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

fn particles_digest(particles: &[AdvancedGpuParticle]) -> String {
    sha256_hex(bytemuck::cast_slice::<AdvancedGpuParticle, u8>(particles))
}

fn hdr_digest(out: &UnifiedRenderFrameOutput) -> String {
    sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f))
}

fn rgba8_digest(out: &UnifiedRenderFrameOutput) -> String {
    sha256_hex(&out.rgba8)
}

fn metrics_json(m: ParticleResidencyMetrics) -> Value {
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

fn metric_delta(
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

#[derive(Clone, Copy, Debug, Default)]
struct StepParity {
    max_pos_err: f32,
    max_vel_err: f32,
    max_age_err: f32,
    max_color_err: f32,
    max_radius_err: f32,
    state_meta_mismatch: usize,
    max_trail_err: f32,
    max_ribbon_err: f32,
}

fn compare_step(gpu: &AdvancedParticleSimOutput, cpu: &AdvancedParticleSimOutput) -> StepParity {
    let mut p = StepParity::default();
    if gpu.particles.len() != cpu.particles.len() {
        p.state_meta_mismatch = usize::MAX;
        return p;
    }
    for (g, c) in gpu.particles.iter().zip(cpu.particles.iter()) {
        for k in 0..3 {
            p.max_pos_err = p.max_pos_err.max((g.pos_age[k] - c.pos_age[k]).abs());
            p.max_vel_err = p.max_vel_err.max((g.vel_life[k] - c.vel_life[k]).abs());
            p.max_color_err = p
                .max_color_err
                .max((g.color_size[k] - c.color_size[k]).abs());
        }
        p.max_age_err = p.max_age_err.max((g.pos_age[3] - c.pos_age[3]).abs());
        p.max_age_err = p.max_age_err.max((g.vel_life[3] - c.vel_life[3]).abs());
        p.max_radius_err = p
            .max_radius_err
            .max((g.color_size[3] - c.color_size[3]).abs());
        if g.state_meta != c.state_meta {
            p.state_meta_mismatch += 1;
        }
    }
    for (g, c) in gpu.trail_ring.iter().zip(cpu.trail_ring.iter()) {
        for k in 0..4 {
            p.max_trail_err = p.max_trail_err.max((g[k] - c[k]).abs());
        }
    }
    for (g, c) in gpu.ribbon_vertices.iter().zip(cpu.ribbon_vertices.iter()) {
        for k in 0..4 {
            p.max_ribbon_err = p
                .max_ribbon_err
                .max((g.position_u[k] - c.position_u[k]).abs());
            p.max_ribbon_err = p.max_ribbon_err.max((g.normal_v[k] - c.normal_v[k]).abs());
            p.max_ribbon_err = p.max_ribbon_err.max((g.color[k] - c.color[k]).abs());
        }
    }
    p
}

fn parity_json(step: usize, p: StepParity) -> Value {
    json!({
        "step": step,
        "max_pos_err": p.max_pos_err,
        "max_vel_err": p.max_vel_err,
        "max_age_err": p.max_age_err,
        "max_color_err": p.max_color_err,
        "max_radius_err": p.max_radius_err,
        "state_meta_mismatch": p.state_meta_mismatch,
        "max_trail_err": p.max_trail_err,
        "max_ribbon_err": p.max_ribbon_err,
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
// Stateful runner sequences (readback only here, in the proof harness)
// ------------------------------------------------------------------------------------------

struct ResidentSequence {
    final_output: AdvancedParticleSimOutput,
    digests: Vec<String>,
    outputs: Vec<AdvancedParticleSimOutput>,
}

fn run_resident_sequence(
    device: &WgpuRenderDevice,
    base: &AdvancedParticleSimInput,
    steps: usize,
) -> Result<(ResidentSequence, Vec<ParticleResidencyMetrics>, Vec<f64>), String> {
    let d = device.device().ok_or("no wgpu device")?;
    let q = device.queue().ok_or("no wgpu queue")?;
    let mut runner = AdvancedParticlesGpuRunner::new(d, None);
    let mut digests = Vec::with_capacity(steps);
    let mut metrics = Vec::with_capacity(steps);
    let mut wall_ms = Vec::with_capacity(steps);
    let mut outputs = Vec::with_capacity(steps);
    for _ in 0..steps {
        let t0 = std::time::Instant::now();
        let out = runner
            .step_resident_with_readback(d, q, base)
            .map_err(|e| format!("step_resident_with_readback failed: {e}"))?;
        wall_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        digests.push(particles_digest(&out.particles));
        metrics.push(runner.residency_metrics());
        outputs.push(out);
    }
    let final_output = outputs.last().ok_or("no steps")?.clone();
    Ok((
        ResidentSequence {
            final_output,
            digests,
            outputs,
        },
        metrics,
        wall_ms,
    ))
}

fn run_cpu_sequence(
    base: &AdvancedParticleSimInput,
    steps: usize,
) -> Vec<AdvancedParticleSimOutput> {
    let mut input = base.clone();
    let mut outs = Vec::with_capacity(steps);
    for _ in 0..steps {
        let out = step_advanced_particles_cpu(&input);
        input.particles = out.particles.clone();
        input.trail_ring = out.trail_ring.clone();
        input.child_cursor = out.next_child_cursor;
        outs.push(out);
    }
    outs
}

// ------------------------------------------------------------------------------------------
// Capture diff helpers
// ------------------------------------------------------------------------------------------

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
// main
// ------------------------------------------------------------------------------------------

fn main() {
    match run() {
        Ok(()) => {}
        Err(err) => {
            eprintln!("continuum_persistent_runtime_proof: FAIL: {err}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut out_dir = PathBuf::from("docs/design/continuum-persistent-runtime-v1");
    let mut recipe_arg: Option<PathBuf> = None;
    let mut steps: usize = 12;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().ok_or("--out needs a value")?),
            "--recipe" => {
                recipe_arg = Some(PathBuf::from(args.next().ok_or("--recipe needs a value")?))
            }
            "--steps" => steps = args.next().ok_or("--steps needs a value")?.parse()?,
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
    fs::create_dir_all(&out_dir)?;
    let recipe_path = recipe_arg.unwrap_or_else(|| out_dir.join("authored_effect.json"));
    let recipe_bytes = fs::read(&recipe_path)
        .map_err(|e| format!("read recipe {}: {e}", recipe_path.display()))?;
    let recipe_sha = sha256_hex(&recipe_bytes);
    let recipe: Recipe = serde_json::from_slice(&recipe_bytes)?;
    recipe.validate()?;
    println!(
        "recipe: {} ({}) seed={} count={} steps={steps}",
        recipe.id, recipe.schema, recipe.seed, recipe.particle_count
    );

    let device = WgpuRenderDevice::new_or_fallback();
    let adapter = device.adapter_summary();
    let hardware = device.is_hardware_accelerated();
    println!("adapter: {adapter} (hardware={hardware})");
    let d = device.device().ok_or("no wgpu device")?;
    let q = device.queue().ok_or("no wgpu queue")?;

    let camera = camera();
    let base = seed_input(&recipe, camera.position);

    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        format!("{adapter}; hardware_accelerated={hardware}"),
    );

    // ---------------- stateful multi-step determinism + CPU parity ----------------
    let (seq_a, metrics_a, wall_a) = run_resident_sequence(&device, &base, steps)?;
    let (seq_b, _metrics_b, _wall_b) = run_resident_sequence(&device, &base, steps)?;
    let cpu_seq = run_cpu_sequence(&base, steps);

    let deterministic = seq_a.digests == seq_b.digests;
    checks.check(
        "multi_step_determinism",
        deterministic,
        format!(
            "two fresh runners, {steps} stateful steps, per-step particle SHA-256 equal={deterministic}"
        ),
    );

    // Seed step must upload state exactly once; later steps must not upload state or reset counters.
    let mut seed_upload_deltas = Vec::new();
    let mut prev = ParticleResidencyMetrics::default();
    for m in &metrics_a {
        seed_upload_deltas.push(metric_delta(*m, prev));
        prev = *m;
    }
    let seed_delta = seed_upload_deltas.first().copied().unwrap_or_default();
    let steady_uploads_ok = seed_upload_deltas.iter().skip(1).all(|d| {
        d.particle_state_uploads == 0 && d.trail_ring_uploads == 0 && d.counter_resets == 0
    });
    checks.check(
        "resident_seed_uploads_once",
        seed_delta.particle_state_uploads == 1
            && seed_delta.trail_ring_uploads == 1
            && seed_delta.counter_resets == 1
            && seed_delta.resident_seeds == 1,
        format!(
            "seed delta: {} state uploads, {} trail uploads, {} resets, {} seeds",
            seed_delta.particle_state_uploads,
            seed_delta.trail_ring_uploads,
            seed_delta.counter_resets,
            seed_delta.resident_seeds
        ),
    );
    checks.check(
        "no_per_step_state_upload_or_counter_reset",
        steady_uploads_ok,
        format!(
            "{} post-seed steps: particle_state_uploads delta 0, trail_ring_uploads delta 0, counter_resets delta 0",
            steps - 1
        ),
    );

    // CPU parity per step (tolerance 1e-3 after accumulated float differences).
    let mut parity_rows = Vec::new();
    let mut worst_pos = 0.0_f32;
    let mut worst_vel = 0.0_f32;
    let mut worst_age = 0.0_f32;
    let mut worst_trail = 0.0_f32;
    let mut worst_ribbon = 0.0_f32;
    let mut mismatch_total = 0usize;
    for i in 0..steps {
        let sp = compare_step(&seq_a.outputs[i], &cpu_seq[i]);
        worst_pos = worst_pos.max(sp.max_pos_err);
        worst_vel = worst_vel.max(sp.max_vel_err);
        worst_age = worst_age.max(sp.max_age_err);
        worst_trail = worst_trail.max(sp.max_trail_err);
        worst_ribbon = worst_ribbon.max(sp.max_ribbon_err);
        mismatch_total += sp.state_meta_mismatch;
        parity_rows.push(parity_json(i + 1, sp));
    }
    let cpu_parity_ok =
        worst_pos < 1e-3 && worst_vel < 1e-2 && worst_age < 1e-3 && mismatch_total == 0;
    checks.check(
        "cpu_reference_n_step_parity",
        cpu_parity_ok,
        format!(
            "worst over {steps} steps: pos {worst_pos:.6e}, vel {worst_vel:.6e}, age {worst_age:.6e}, meta mismatches {mismatch_total}"
        ),
    );

    // GPU cumulative counters should equal the sum of CPU per-step counters (no sub-emitter).
    let gpu_final = &seq_a.final_output;
    let cpu_collisions: u32 = cpu_seq.iter().map(|o| o.parent_collisions).sum();
    let cpu_deaths: u32 = cpu_seq.iter().map(|o| o.parent_deaths).sum();
    checks.check(
        "resident_counter_accumulation_matches_cpu_sum",
        gpu_final.parent_collisions == cpu_collisions && gpu_final.parent_deaths == cpu_deaths,
        format!(
            "gpu cumulative collisions={} deaths={} vs cpu sum collisions={} deaths={}",
            gpu_final.parent_collisions, gpu_final.parent_deaths, cpu_collisions, cpu_deaths
        ),
    );

    // Legacy stateless one-step control: same seed, `run_with_readback` must equal resident step 1.
    let mut legacy_runner = AdvancedParticlesGpuRunner::new(d, None);
    let legacy_out = legacy_runner.run_with_readback(d, q, &base)?;
    let legacy_digest = particles_digest(&legacy_out.particles);
    let legacy_one_step_equal = legacy_digest == seq_a.digests[0];
    checks.check(
        "legacy_stateless_first_step_matches_resident_first_step",
        legacy_one_step_equal,
        format!(
            "stateless step digest {} vs resident step 1 digest {}",
            legacy_digest, seq_a.digests[0]
        ),
    );
    // A second stateless call re-uploads state and restarts from the seed (same digest again).
    let legacy_out_2 = legacy_runner.run_with_readback(d, q, &base)?;
    let legacy_again_equal = particles_digest(&legacy_out_2.particles) == legacy_digest;
    let legacy_metrics = legacy_runner.residency_metrics();
    checks.check(
        "stateless_oracle_reuploads_every_call",
        legacy_again_equal
            && legacy_metrics.particle_state_uploads == 2
            && legacy_metrics.counter_resets == 2,
        format!(
            "stateless 2 calls -> uploads={} resets={} (digest restart equal={legacy_again_equal})",
            legacy_metrics.particle_state_uploads, legacy_metrics.counter_resets
        ),
    );

    println!(
        "stateful runner: {steps} steps deterministic={deterministic}; worst cpu parity pos={worst_pos:.3e} vel={worst_vel:.3e}"
    );

    // ---------------- unified renderer consumer proof ----------------
    let mut renderer = UnifiedSceneRenderer::new(Some(&device));
    let input = frame_input(camera, CAPTURE_SIZE);

    // Effect-off: two frames (warmup + measured steady-state off frame).
    let _off_warmup = renderer.render_frame(Some(&device), &input)?;
    let alloc_after_off_warmup = renderer.gpu_alloc_metrics();
    let off = renderer.render_frame(Some(&device), &input)?;
    let off_alloc_delta = renderer
        .gpu_alloc_metrics()
        .delta_since(alloc_after_off_warmup);
    let off_hdr_sha = hdr_digest(&off);
    let off_rgba8_sha = rgba8_digest(&off);
    let off_hdr = off.hdr_rgba32f.clone();
    let off_rgba8 = off.rgba8.clone();
    let off_telemetry = json!({
        "draw_calls": off.telemetry.draw_calls,
        "triangles": off.telemetry.triangles,
    });
    checks.check(
        "off_frame_steady_state_zero_alloc",
        off_alloc_delta.buffers_created == 0
            && off_alloc_delta.textures_created == 0
            && off_alloc_delta.bind_groups_created == 0,
        format!("{off_alloc_delta:?}"),
    );

    // Effect-on: seed frame (one state upload) then steps 2..=steps resident steps.
    let mut on_input = input.clone();
    on_input.particles = Some(base.clone());
    let seed_frame = renderer.render_frame(Some(&device), &on_input)?;
    let seed_residency = renderer
        .particle_residency_metrics()
        .ok_or("no particle runner after seed")?;
    let seed_alloc = renderer.gpu_alloc_metrics();
    let seed_residency_delta = seed_residency;
    checks.check(
        "unified_seed_frame_uploads_state_once",
        seed_residency_delta.particle_state_uploads == 1
            && seed_residency_delta.trail_ring_uploads == 1
            && seed_residency_delta.counter_resets == 1
            && seed_residency_delta.resident_seeds == 1,
        format!(
            "seed frame: uploads={} trail={} resets={} seeds={} steps={}",
            seed_residency_delta.particle_state_uploads,
            seed_residency_delta.trail_ring_uploads,
            seed_residency_delta.counter_resets,
            seed_residency_delta.resident_seeds,
            seed_residency_delta.resident_steps
        ),
    );
    checks.check(
        "unified_seed_frame_draws_particles",
        seed_frame.particles_output.is_some()
            && seed_frame.telemetry.draw_calls > off.telemetry.draw_calls,
        format!(
            "seed frame draw_calls={} vs off draw_calls={}; particles_output={}",
            seed_frame.telemetry.draw_calls,
            off.telemetry.draw_calls,
            seed_frame.particles_output.is_some()
        ),
    );

    let mut steady_frames = Vec::new();
    let mut steady_zero_alloc = true;
    let mut steady_zero_state_upload = true;
    let mut prev_alloc = seed_alloc;
    let mut prev_res = seed_residency;
    let mut capture_out: Option<UnifiedRenderFrameOutput> = None;

    for step in 2..=steps {
        let out = renderer.render_frame(Some(&device), &on_input)?;
        let alloc_now = renderer.gpu_alloc_metrics();
        let res_now = renderer
            .particle_residency_metrics()
            .ok_or("particle runner disappeared")?;
        let alloc_delta = alloc_now.delta_since(prev_alloc);
        let res_delta = metric_delta(res_now, prev_res);
        if alloc_delta.buffers_created != 0
            || alloc_delta.textures_created != 0
            || alloc_delta.bind_groups_created != 0
            || alloc_delta.buffer_bytes_allocated != 0
        {
            steady_zero_alloc = false;
        }
        if res_delta.particle_state_uploads != 0
            || res_delta.trail_ring_uploads != 0
            || res_delta.counter_resets != 0
            || res_delta.resident_seeds != 0
        {
            steady_zero_state_upload = false;
        }
        steady_frames.push(json!({
            "resident_step": step,
            "gpu_alloc_delta": {
                "buffers_created": alloc_delta.buffers_created,
                "textures_created": alloc_delta.textures_created,
                "bind_groups_created": alloc_delta.bind_groups_created,
                "buffer_bytes_allocated": alloc_delta.buffer_bytes_allocated,
                "buffer_reuses": alloc_delta.buffer_reuses,
                "texture_reuses": alloc_delta.texture_reuses,
                "bind_group_reuses": alloc_delta.bind_group_reuses,
            },
            "residency_delta": metrics_json(res_delta),
            "draw_calls": out.telemetry.draw_calls,
            "triangles": out.telemetry.triangles,
        }));
        prev_alloc = alloc_now;
        prev_res = res_now;
        if step == steps {
            capture_out = Some(out);
        }
    }

    let on = capture_out.ok_or("no capture frame")?;
    checks.check(
        "unified_steady_state_zero_gpu_alloc",
        steady_zero_alloc,
        format!(
            "{} post-seed unified frames created 0 buffers/textures/bind groups",
            steps - 1
        ),
    );
    checks.check(
        "unified_steady_state_no_state_upload_or_counter_reset",
        steady_zero_state_upload,
        format!(
            "{} post-seed unified frames: particle_state_uploads=0, trail_ring_uploads=0, counter_resets=0, resident_seeds=0",
            steps - 1
        ),
    );

    let diff = diff_hdr(&off_hdr, &on.hdr_rgba32f);
    let on_hdr_sha = hdr_digest(&on);
    let on_rgba8_sha = rgba8_digest(&on);
    checks.check(
        "effect_on_visible_pixel_delta",
        diff.changed_pixels > 0 && on_hdr_sha != off_hdr_sha && diff.on_peak_channel > diff.off_peak_channel,
        format!(
            "changed_pixels={} / {} mean|delta|={:.6} max|delta|={:.3} on_peak={:.3} off_peak={:.3}",
            diff.changed_pixels,
            diff.total_pixels,
            diff.mean_abs_channel_delta,
            diff.max_abs_channel_delta,
            diff.on_peak_channel,
            diff.off_peak_channel
        ),
    );

    // Save PNGs + diff.
    let off_png = out_dir.join("capture-off.png");
    let on_png = out_dir.join("capture-on.png");
    let diff_png = out_dir.join("capture-on-minus-off.png");
    save_png(&off_png, CAPTURE_SIZE, CAPTURE_SIZE, &off_rgba8)?;
    save_png(&on_png, CAPTURE_SIZE, CAPTURE_SIZE, &on.rgba8)?;
    save_diff_png(
        &diff_png,
        CAPTURE_SIZE,
        CAPTURE_SIZE,
        &off_hdr,
        &on.hdr_rgba32f,
    )?;

    // Toggle the effect off again: the off image must return to the same hash.
    let mut off_again_input = input.clone();
    off_again_input.particles = None;
    let off_again = renderer.render_frame(Some(&device), &off_again_input)?;
    let off_again_equal = hdr_digest(&off_again) == off_hdr_sha;
    checks.check(
        "effect_off_again_restores_off_frame",
        off_again_equal,
        format!(
            "off-again hdr sha {}{} off sha {}",
            hdr_digest(&off_again),
            if off_again_equal { "==" } else { "!=" },
            off_hdr_sha
        ),
    );

    // Unified renderer determinism: replay the same sequence on a fresh renderer and compare the
    // captured on-frame hash.
    let mut renderer2 = UnifiedSceneRenderer::new(Some(&device));
    let mut input2 = frame_input(camera, CAPTURE_SIZE);
    let _ = renderer2.render_frame(Some(&device), &input2)?;
    let _ = renderer2.render_frame(Some(&device), &input2)?;
    input2.particles = Some(base.clone());
    let mut on2: Option<UnifiedRenderFrameOutput> = None;
    for step in 1..=steps {
        let out = renderer2.render_frame(Some(&device), &input2)?;
        if step == steps {
            on2 = Some(out);
        }
    }
    let unified_deterministic = on2
        .as_ref()
        .is_some_and(|o| hdr_digest(o) == on_hdr_sha && rgba8_digest(o) == on_rgba8_sha);
    checks.check(
        "unified_renderer_sequence_deterministic",
        unified_deterministic,
        "fresh UnifiedSceneRenderer replay of the same authored seed + N steps gives the same HDR/RGBA8 capture hash",
    );

    let all_pass = checks.all_pass();
    let receipt = json!({
        "schema": "continuum.persistent-runtime-receipt/v1",
        "slice": "C-A first step: stateful AdvancedParticlesGpuRunner + unified renderer consumer proof",
        "status": if all_pass { "pass" } else { "fail" },
        "adapter": adapter,
        "hardware_accelerated": hardware,
        "recipe": {
            "path": recipe_path.display().to_string(),
            "sha256": recipe_sha,
            "id": recipe.id,
            "schema": recipe.schema,
            "seed": recipe.seed,
            "particle_count": recipe.particle_count,
            "dt_seconds": recipe.dt_seconds,
            "trail_capacity": recipe.trail_capacity,
            "ribbon_sections": recipe.ribbon.sections,
            "budget": { "particle_cap": recipe.budget.particle_cap, "trail_capacity": recipe.budget.trail_capacity, "tier": recipe.budget.tier },
            "note": "authored data document read by the proof; NOT an IR ContinuumRecipe (foreplay-ir untouched)"
        },
        "stateful_runner": {
            "steps": steps,
            "deterministic": deterministic,
            "digests_run_a": seq_a.digests,
            "digests_run_b": seq_b.digests,
            "seed_upload_deltas": seed_upload_deltas.iter().map(|m| metrics_json(*m)).collect::<Vec<_>>(),
            "final_metrics": metrics_json(metrics_a[steps - 1]),
            "cpu_parity_per_step": parity_rows,
            "cpu_parity_worst": {
                "pos_err": worst_pos,
                "vel_err": worst_vel,
                "age_err": worst_age,
                "trail_err": worst_trail,
                "ribbon_err": worst_ribbon,
                "state_meta_mismatch": mismatch_total,
            },
            "gpu_cumulative_counters": {
                "parent_collisions": gpu_final.parent_collisions,
                "parent_deaths": gpu_final.parent_deaths,
                "cpu_sum_parent_collisions": cpu_collisions,
                "cpu_sum_parent_deaths": cpu_deaths,
            },
            "readback_wall_ms_per_step_including_readback": wall_a,
            "legacy_stateless_control": {
                "one_step_digest": legacy_digest,
                "one_step_equals_resident_step_1": legacy_one_step_equal,
                "two_stateless_calls_digest_restarts_equal": legacy_again_equal,
                "stateless_two_call_metrics": metrics_json(legacy_metrics),
            },
        },
        "unified_consumer": {
            "width": CAPTURE_SIZE,
            "height": CAPTURE_SIZE,
            "off": {
                "hdr_sha256": off_hdr_sha,
                "rgba8_sha256": off_rgba8_sha,
                "telemetry": off_telemetry,
            },
            "on": {
                "hdr_sha256": on_hdr_sha,
                "rgba8_sha256": on_rgba8_sha,
                "telemetry": { "draw_calls": on.telemetry.draw_calls, "triangles": on.telemetry.triangles },
                "particles_output_present": on.particles_output.is_some(),
                "resident_step": steps,
            },
            "pixel_diff": {
                "changed_pixels": diff.changed_pixels,
                "total_pixels": diff.total_pixels,
                "mean_abs_channel_delta": diff.mean_abs_channel_delta,
                "max_abs_channel_delta": diff.max_abs_channel_delta,
                "on_peak_channel": diff.on_peak_channel,
                "off_peak_channel": diff.off_peak_channel,
            },
            "seed_residency": metrics_json(seed_residency_delta),
            "steady_frames": steady_frames,
            "final_residency": metrics_json(prev_res),
            "off_again_hash_matches": off_again_equal,
            "deterministic_replay": unified_deterministic,
            "captures": {
                "off_png": off_png.display().to_string(),
                "on_png": on_png.display().to_string(),
                "diff_png": diff_png.display().to_string(),
            },
        },
        "checks": checks.to_json(),
        "not_claimed": [
            "100k particles / 60 Hz / p95 GPU sim < 2 ms: NOT_MEASURED (count is a declared 160-particle spike)",
            "alive compaction + indirect draw: not implemented (full-array draw 0..count*6, dead particles degenerate in-shader)",
            "ContinuumRecipe in foreplay-ir: not added (recipe is a proof-local data document, read by the proof binary)",
            "production runtime.rs producer (unified_scene_input leaving input.particles = None): still open",
            "persistent spawn/burst input channel: not implemented (initial state uploaded once)",
            "persistent sub-emitter: rejected by step_resident (per-step event consumption needs per-step counters)",
            "GPU timestamps / sim timing: NOT_MEASURED (only CPU wall clock incl. readback recorded here)",
            "Tessera/ContinuumWorld/Tier 0-2 integration: untouched"
        ],
    });
    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;

    println!("wrote {}", out_dir.join("receipt.json").display());
    println!(
        "frame delta: changed_pixels={}/{} mean|delta|={:.5} max|delta|={:.3}",
        diff.changed_pixels,
        diff.total_pixels,
        diff.mean_abs_channel_delta,
        diff.max_abs_channel_delta
    );
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    if !all_pass {
        return Err("one or more checks failed".into());
    }
    println!("PASS: continuum persistent-runtime slice (stateful runner + unified consumer proof)");
    Ok(())
}
