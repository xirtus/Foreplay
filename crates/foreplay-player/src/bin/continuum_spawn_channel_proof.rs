// SPDX-License-Identifier: MPL-2.0
//! Continuum spawn / burst channel (Wave F G4d) proof.
//!
//! This binary proves the slice after Wave E G4c's GPU alive compaction + indirect draw:
//!
//! 1. `AdvancedParticleSimInput::resident_capacity` reserves spare resident slots at the seed;
//!    the active slot range is then grown incrementally, without re-seeding and without a
//!    whole-array upload, by either:
//!    * `AdvancedParticlesGpuRunner::append_resident_particles` — a `queue.write_buffer` of
//!      only the new 64-byte particle records (plus the new slots' trail-ring rows), or
//!    * `AdvancedParticlesGpuRunner::burst_resident` — one 80-byte descriptor uploaded and
//!      expanded on the GPU by `cs_expand_particle_burst` into `count` slots, or
//!    * the one-shot `resident_spawns` / `resident_bursts` fields on the per-step input (the
//!      path the unified renderer's frame input uses; `unified_pipeline.rs` needs no particle
//!      logic change).
//!    The next step steps the new slots and the same-frame GPU compaction refreshes the alive
//!    list and both `draw_indirect` argument blocks.
//!
//! 2. A 100,000-slot runner script (60,000 seeded slots → direct append of 10,000 → GPU burst
//!    of 20,000 → 90 steps): alive count increases at both spawns, the alive/args stay
//!    consistent, the seed stays the only full-array upload, steady post-burst steps allocate
//!    nothing, and a second fresh run produces identical per-checkpoint digests.
//!
//! 3. The real unified renderer (`UnifiedSceneRenderer::render_frame`) on a small scene:
//!    a twin control renderer steps the same frames without spawns; the HDR frames are
//!    byte-identical up to the spawn frame, and at the spawn frame (and the frame after) the
//!    only difference is the new particles → pixels changed. Off frames match; a replay of the
//!    whole sequence gives identical HDR hashes.
//!
//! This is ENGINE R&D / Track X convergence work — not Tessera, not the editor.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_spawn_channel_proof -- \
//!       --out docs/design/continuum-spawn-channel-v1

#![forbid(unsafe_code)]
#![recursion_limit = "512"]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use bevy_math::{Mat4, Vec3};
use foreplay_render::gi_probes::{GiEnvironment, PmremCubemap};
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, AdvancedParticlesGpuRunner, ParticleBurst,
    ParticleCompactionMetrics, ParticleResidencyMetrics, ParticleSpawnMetrics,
    ParticleSpawnReceipt, RibbonTrailMesh,
};
use foreplay_render::{
    ClusteredLight3D, GpuAllocMetrics, HardwareDrawItem3D, PerspectiveCamera3D,
    UnifiedPipelineConfig, UnifiedRenderFrameInput, UnifiedRenderFrameOutput, UnifiedSceneRenderer,
    WgpuRenderDevice,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.spawn-channel-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.spawn-channel-manifest/v1";
const DT_SECONDS: f32 = 1.0 / 60.0;

// Part 1 — 100k-style runner script.
const SCALE_CAPACITY: usize = 100_000;
const SCALE_SEED_SLOTS: usize = 60_000;
const SCALE_APPEND_SLOTS: usize = 10_000;
const SCALE_BURST_SLOTS: usize = 20_000;
const SCALE_STEPS: usize = 90;
const APPEND_STEP: usize = 21;
const BURST_STEP: usize = 31;
const SCALE_CHECKPOINTS: [usize; 7] = [1, 20, 21, 30, 31, 60, 90];

// Part 2 — unified renderer pixel proof.
const UNIFIED_SEED_SLOTS: usize = 256;
const UNIFIED_CAPACITY: usize = 512;
const UNIFIED_APPEND_SLOTS: usize = 96;
const UNIFIED_BURST_SLOTS: usize = 96;

const USAGE: &str = "\
continuum_spawn_channel_proof — incremental resident spawn/burst channel (Wave F G4d)

USAGE:
    continuum_spawn_channel_proof [--out <dir>] [--size <n>] [--seed <u64>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json, manifest.json and PNG captures
                     (default: docs/design/continuum-spawn-channel-v1)
  --size <n>         Square unified capture size in pixels (default 160)
  --seed <u64>       Deterministic SplitMix64 seed for the 100k runner state (default 20261221)
  --repo-root <dir>  Repository root for the manifest source hashes (default: .)
";

// ------------------------------------------------------------------------------------------
// Deterministic particle state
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

/// 60,000 seeded slots (every 10th dead → 54,000 alive) with lifetimes uniform in `[0.4, 2.0]`
/// s; 40,000 spare slots are reserved via `resident_capacity` for the spawn channel.
fn build_scale_seed(seed: u64) -> AdvancedParticleSimInput {
    let mut state = seed;
    let mut particles = Vec::with_capacity(SCALE_SEED_SLOTS);
    for i in 0..SCALE_SEED_SLOTS {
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
        let lifetime = lerp(0.4, 2.0, unit(&mut state));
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
    sim.resident_capacity = SCALE_CAPACITY as u32;
    sim.render_radius_scale = 0.16;
    sim
}

/// Host-authored records for the direct incremental append path (slots 60,000..70,000).
fn build_scale_append_particles() -> Vec<AdvancedGpuParticle> {
    let mut state = 0xA11C_E5EE_D001_u64;
    let mut out = Vec::with_capacity(SCALE_APPEND_SLOTS);
    for i in 0..SCALE_APPEND_SLOTS {
        let x = lerp(-0.95, 0.95, unit(&mut state));
        let y = lerp(0.1, 1.25, unit(&mut state));
        let z = lerp(-0.35, 0.45, unit(&mut state));
        let brightness = lerp(0.22, 0.5, unit(&mut state));
        let color = [0.12 * brightness, 0.32 * brightness, 0.85 * brightness];
        out.push(AdvancedGpuParticle::new(
            Vec3::new(x, y, z),
            Vec3::new(0.0, 1.0, 0.0),
            lerp(1.0, 1.6, unit(&mut state)),
            color,
            0.02,
            900_000 + i as u32,
            i % 8 == 0,
        ));
    }
    out
}

/// The GPU burst descriptor for the 100k script (20,000 slots from one 80-byte uniform).
fn build_scale_burst() -> ParticleBurst {
    ParticleBurst::new(
        Vec3::new(0.0, 0.85, 0.1),
        Vec3::new(0.0, 0.9, 0.0),
        1.0,
        SCALE_BURST_SLOTS as u32,
        777_777,
    )
    .with_color([0.1, 0.75, 0.3], 0.02)
    .with_spread(0.45, 0.8, 0.15)
    .with_emit_trail(true)
}

// ------------------------------------------------------------------------------------------
// Part 1 — runner-level script and checkpoint capture
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct SlotProbe {
    alive: bool,
    age: f32,
    lifetime: f32,
    seed: u32,
}

fn slot_probe(particles: &[AdvancedGpuParticle], slot: usize) -> SlotProbe {
    particles
        .get(slot)
        .map_or(SlotProbe::default(), |p| SlotProbe {
            alive: p.is_alive(),
            age: p.pos_age[3],
            lifetime: p.vel_life[3],
            seed: p.state_meta[1],
        })
}

#[derive(Clone, Debug)]
struct ScaleCheckpoint {
    step: usize,
    alive: u32,
    trail: u32,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    args_consistent: bool,
    particle_slots: u32,
    alive_digest: String,
    trail_digest: String,
    particle_digest: String,
    particle_readback_len: u32,
}

struct ScaleScript {
    checkpoints: Vec<ScaleCheckpoint>,
    seed_residency: ParticleResidencyMetrics,
    after_append_residency: ParticleResidencyMetrics,
    after_burst_residency: ParticleResidencyMetrics,
    end_residency: ParticleResidencyMetrics,
    seed_alloc: GpuAllocMetrics,
    after_burst_alloc: GpuAllocMetrics,
    end_alloc: GpuAllocMetrics,
    spawn: ParticleSpawnMetrics,
    compaction: ParticleCompactionMetrics,
    append_receipt: Option<ParticleSpawnReceipt>,
    burst_receipt: Option<ParticleSpawnReceipt>,
    capacity: u32,
    active: u32,
    append_slots_alive: bool,
    burst_slots_alive: bool,
    append_probe: SlotProbe,
    burst_probe_first: SlotProbe,
    burst_probe_last: SlotProbe,
    overflow_rejected: bool,
    active_after_overflow: u32,
    spawn_rejections_after_overflow: u64,
    wall_ms: f64,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn run_scale_script(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    seed: &AdvancedParticleSimInput,
) -> Result<ScaleScript, Box<dyn Error>> {
    let t0 = std::time::Instant::now();
    let mut runner = AdvancedParticlesGpuRunner::new(device, None);
    let mut checkpoints: Vec<ScaleCheckpoint> = Vec::new();
    let mut append_receipt: Option<ParticleSpawnReceipt> = None;
    let mut burst_receipt: Option<ParticleSpawnReceipt> = None;
    let mut append_probe = SlotProbe::default();
    let mut burst_probe_first = SlotProbe::default();
    let mut burst_probe_last = SlotProbe::default();
    let mut append_slots_alive = false;
    let mut burst_slots_alive = false;
    let mut seed_residency = ParticleResidencyMetrics::default();
    let mut seed_alloc = GpuAllocMetrics::default();
    let mut after_append_residency = ParticleResidencyMetrics::default();
    let mut after_burst_residency = ParticleResidencyMetrics::default();
    let mut after_burst_alloc = GpuAllocMetrics::default();

    for step in 1..=SCALE_STEPS {
        if step == APPEND_STEP {
            append_receipt = Some(runner.append_resident_particles(
                device,
                queue,
                &build_scale_append_particles(),
            )?);
        }
        if step == BURST_STEP {
            burst_receipt = Some(runner.burst_resident(device, queue, &build_scale_burst())?);
        }
        let do_readback = SCALE_CHECKPOINTS.contains(&step);
        let out = if do_readback {
            runner.step_resident_with_readback(device, queue, seed)?
        } else {
            runner.step_resident(device, queue, seed)?
        };
        if step == 1 {
            seed_residency = runner.residency_metrics();
            seed_alloc = runner.metrics();
        }
        if step == APPEND_STEP {
            after_append_residency = runner.residency_metrics();
        }
        if step == BURST_STEP {
            after_burst_residency = runner.residency_metrics();
            after_burst_alloc = runner.metrics();
        }
        if do_readback {
            let rb = runner.read_compaction_state(device, queue)?;
            if step == APPEND_STEP {
                let first = SCALE_SEED_SLOTS as u32;
                let last = (SCALE_SEED_SLOTS + SCALE_APPEND_SLOTS - 1) as u32;
                append_slots_alive =
                    rb.alive_indices.contains(&first) && rb.alive_indices.contains(&last);
                append_probe = slot_probe(&out.particles, SCALE_SEED_SLOTS);
            }
            if step == BURST_STEP {
                let first = SCALE_SEED_SLOTS + SCALE_APPEND_SLOTS;
                let last = first + SCALE_BURST_SLOTS - 1;
                burst_slots_alive = rb.alive_indices.contains(&(first as u32))
                    && rb.alive_indices.contains(&(last as u32));
                burst_probe_first = slot_probe(&out.particles, first);
                burst_probe_last = slot_probe(&out.particles, last);
            }
            checkpoints.push(ScaleCheckpoint {
                step,
                alive: rb.alive_count(),
                trail: rb.trail_count(),
                billboard_args: rb.billboard_args,
                ribbon_args: rb.ribbon_args,
                args_consistent: rb.args_consistent(),
                particle_slots: rb.particle_slots,
                alive_digest: sha256_hex(bytemuck::cast_slice::<u32, u8>(&rb.alive_indices)),
                trail_digest: sha256_hex(bytemuck::cast_slice::<u32, u8>(&rb.trail_indices)),
                particle_digest: sha256_hex(bytemuck::cast_slice::<AdvancedGpuParticle, u8>(
                    &out.particles,
                )),
                particle_readback_len: out.particles.len() as u32,
            });
        }
    }

    let end_residency = runner.residency_metrics();
    let end_alloc = runner.metrics();
    let spawn = runner.spawn_metrics();
    let compaction = runner.compaction_metrics();
    let capacity = runner.resident_capacity();
    let active = runner.resident_active_count();
    let overflow: Vec<AdvancedGpuParticle> =
        vec![
            AdvancedGpuParticle::dead();
            SCALE_CAPACITY - SCALE_SEED_SLOTS - SCALE_APPEND_SLOTS - SCALE_BURST_SLOTS + 1
        ];
    let overflow_rejected = runner
        .append_resident_particles(device, queue, &overflow)
        .is_err();
    let active_after_overflow = runner.resident_active_count();
    let spawn_rejections_after_overflow = runner.spawn_metrics().spawn_rejections;

    Ok(ScaleScript {
        checkpoints,
        seed_residency,
        after_append_residency,
        after_burst_residency,
        end_residency,
        seed_alloc,
        after_burst_alloc,
        end_alloc,
        spawn,
        compaction,
        append_receipt,
        burst_receipt,
        capacity,
        active,
        append_slots_alive,
        burst_slots_alive,
        append_probe,
        burst_probe_first,
        burst_probe_last,
        overflow_rejected,
        active_after_overflow,
        spawn_rejections_after_overflow,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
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

fn compaction_json(m: ParticleCompactionMetrics) -> Value {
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

fn spawn_receipt_json(r: ParticleSpawnReceipt) -> Value {
    json!({
        "slot_offset": r.slot_offset,
        "slot_count": r.slot_count,
        "active_count": r.active_count,
        "capacity": r.capacity,
        "particle_state_bytes_uploaded": r.particle_state_bytes_uploaded,
        "trail_ring_bytes_uploaded": r.trail_ring_bytes_uploaded,
        "burst_descriptor_bytes_uploaded": r.burst_descriptor_bytes_uploaded,
        "gpu_burst": r.gpu_burst,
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

fn probe_json(p: SlotProbe) -> Value {
    json!({
        "alive": p.alive,
        "age": p.age,
        "lifetime": p.lifetime,
        "seed": p.seed,
    })
}

fn scale_checkpoint_json(c: &ScaleCheckpoint) -> Value {
    json!({
        "step": c.step,
        "alive_count": c.alive,
        "trail_count": c.trail,
        "billboard_args": c.billboard_args,
        "ribbon_args": c.ribbon_args,
        "args_consistent": c.args_consistent,
        "particle_slots": c.particle_slots,
        "particle_readback_len": c.particle_readback_len,
        "alive_index_set_sha256": c.alive_digest,
        "trail_index_set_sha256": c.trail_digest,
        "particle_state_sha256": c.particle_digest,
    })
}

// ------------------------------------------------------------------------------------------
// Part 2 — unified renderer scene + sequence
// ------------------------------------------------------------------------------------------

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

fn build_unified_seed() -> AdvancedParticleSimInput {
    let mut state = 0x5EED_5151_7E_u64;
    let mut particles = Vec::with_capacity(UNIFIED_SEED_SLOTS);
    for i in 0..UNIFIED_SEED_SLOTS {
        let x = lerp(-1.3, 1.3, unit(&mut state));
        let y = lerp(0.05, 1.1, unit(&mut state));
        let z = lerp(-0.35, 0.35, unit(&mut state));
        let vx = (unit(&mut state) - 0.5) * 0.3;
        let vy = 0.05 + (unit(&mut state) - 0.5) * 0.2;
        let vz = (unit(&mut state) - 0.5) * 0.2;
        let brightness = lerp(0.6, 1.2, unit(&mut state));
        let color = [0.85 * brightness, 0.38 * brightness, 0.12 * brightness];
        particles.push(AdvancedGpuParticle::new(
            Vec3::new(x, y, z),
            Vec3::new(vx, vy, vz),
            6.0,
            color,
            0.06,
            1000 + i as u32,
            i % 8 == 0,
        ));
    }
    let mut sim = AdvancedParticleSimInput::new(particles, 4);
    sim.dt = DT_SECONDS;
    sim.gravity = Vec3::new(0.0, -0.15, 0.0);
    sim.damping = 0.02;
    sim.camera_pos = Vec3::new(0.0, 0.55, 3.6);
    sim.ribbon_mesh = RibbonTrailMesh {
        size: 0.04,
        sections: 2,
        taper_tail: true,
    };
    sim.resident_state = true;
    sim.resident_capacity = UNIFIED_CAPACITY as u32;
    // Smaller billboards than the historic clamp so the added particles read as distinct sprites
    // in the 160x160 capture instead of a saturated blob (renderer-only knob).
    sim.render_radius_scale = 0.5;
    sim
}

fn build_unified_append_particles() -> Vec<AdvancedGpuParticle> {
    let mut state = 0xC0FF_EE00_1234_u64;
    let mut out = Vec::with_capacity(UNIFIED_APPEND_SLOTS);
    for i in 0..UNIFIED_APPEND_SLOTS {
        let x = lerp(-1.2, 1.2, unit(&mut state));
        let y = lerp(0.15, 1.0, unit(&mut state));
        let z = lerp(-0.3, 0.3, unit(&mut state));
        let brightness = lerp(0.35, 0.7, unit(&mut state));
        out.push(AdvancedGpuParticle::new(
            Vec3::new(x, y, z),
            Vec3::new(0.0, 0.35, 0.0),
            6.0,
            [0.12 * brightness, 0.4 * brightness, 1.0 * brightness],
            0.07,
            300_000 + i as u32,
            i % 8 == 0,
        ));
    }
    out
}

fn build_unified_burst() -> ParticleBurst {
    ParticleBurst::new(
        Vec3::new(0.0, 1.15, 0.0),
        Vec3::new(0.0, 0.3, 0.0),
        6.0,
        UNIFIED_BURST_SLOTS as u32,
        8_888,
    )
    .with_color([0.12, 0.6, 0.2], 0.07)
    .with_spread(0.55, 0.35, 0.05)
    .with_emit_trail(true)
}

#[derive(Clone, Debug)]
struct UnifiedFrameSig {
    label: String,
    alive: u32,
    trail: u32,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    args_consistent: bool,
    alive_digest: String,
    trail_digest: String,
    hdr_sha256: String,
    rgba8_sha256: String,
}

fn unified_sig(
    label: &str,
    out: &UnifiedRenderFrameOutput,
    renderer: &mut UnifiedSceneRenderer,
    gpu: &WgpuRenderDevice,
) -> Result<UnifiedFrameSig, Box<dyn Error>> {
    let rb = match renderer.particle_compaction_readback(Some(gpu)) {
        Some(res) => res?,
        None => return Err(format!("{label}: particle runner missing").into()),
    };
    Ok(UnifiedFrameSig {
        label: label.to_string(),
        alive: rb.alive_count(),
        trail: rb.trail_count(),
        billboard_args: rb.billboard_args,
        ribbon_args: rb.ribbon_args,
        args_consistent: rb.args_consistent(),
        alive_digest: sha256_hex(bytemuck::cast_slice::<u32, u8>(&rb.alive_indices)),
        trail_digest: sha256_hex(bytemuck::cast_slice::<u32, u8>(&rb.trail_indices)),
        hdr_sha256: sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f)),
        rgba8_sha256: sha256_hex(&out.rgba8),
    })
}

fn sig_json(s: &UnifiedFrameSig) -> Value {
    json!({
        "label": s.label,
        "alive_count": s.alive,
        "trail_count": s.trail,
        "billboard_args": s.billboard_args,
        "ribbon_args": s.ribbon_args,
        "args_consistent": s.args_consistent,
        "alive_index_set_sha256": s.alive_digest,
        "trail_index_set_sha256": s.trail_digest,
        "hdr_sha256": s.hdr_sha256,
        "rgba8_sha256": s.rgba8_sha256,
    })
}

struct UnifiedSeq {
    off: UnifiedRenderFrameOutput,
    pre: UnifiedRenderFrameOutput,
    spawn_frame: UnifiedRenderFrameOutput,
    after1: UnifiedRenderFrameOutput,
    sigs: Vec<UnifiedFrameSig>,
    alloc_delta_spawn: GpuAllocMetrics,
    alloc_delta_after1: GpuAllocMetrics,
    alloc_delta_after2: GpuAllocMetrics,
    residency: ParticleResidencyMetrics,
    residency_before_spawn: ParticleResidencyMetrics,
    spawn_metrics: ParticleSpawnMetrics,
    compaction: ParticleCompactionMetrics,
    off_hdr_sha256: String,
    off_rgba8_sha256: String,
}

fn run_unified_sequence(
    gpu: &WgpuRenderDevice,
    size: u32,
    with_spawn: bool,
) -> Result<UnifiedSeq, Box<dyn Error>> {
    let mut renderer = UnifiedSceneRenderer::new(Some(gpu));
    let off_input = frame_input(camera(), size);
    let _ = renderer.render_frame(Some(gpu), &off_input)?;
    let off = renderer.render_frame(Some(gpu), &off_input)?;
    let off_hdr_sha256 = sha256_hex(bytemuck::cast_slice::<f32, u8>(&off.hdr_rgba32f));
    let off_rgba8_sha256 = sha256_hex(&off.rgba8);

    let seed = build_unified_seed();
    let mut on_input = frame_input(camera(), size);
    on_input.particles = Some(seed.clone());

    let seed_out = renderer.render_frame(Some(gpu), &on_input)?;
    let sig_seed = unified_sig("seed", &seed_out, &mut renderer, gpu)?;
    let pre_out = renderer.render_frame(Some(gpu), &on_input)?;
    let sig_pre = unified_sig("pre_spawn", &pre_out, &mut renderer, gpu)?;

    let spawn_tick_input = if with_spawn {
        let mut spawned = seed.clone();
        spawned.resident_spawns = build_unified_append_particles();
        spawned.resident_bursts = vec![build_unified_burst()];
        let mut frame = frame_input(camera(), size);
        frame.particles = Some(spawned);
        frame
    } else {
        on_input.clone()
    };

    let alloc_pre_spawn = renderer.gpu_alloc_metrics();
    let residency_before_spawn = renderer
        .particle_residency_metrics()
        .ok_or("unified particle residency metrics missing before spawn")?;
    let spawn_frame = renderer.render_frame(Some(gpu), &spawn_tick_input)?;
    let alloc_post_spawn = renderer.gpu_alloc_metrics();
    let sig_spawn = unified_sig("spawn_frame", &spawn_frame, &mut renderer, gpu)?;

    let after1 = renderer.render_frame(Some(gpu), &on_input)?;
    let alloc_post_after1 = renderer.gpu_alloc_metrics();
    let sig_after1 = unified_sig("after_spawn_1", &after1, &mut renderer, gpu)?;

    let _after2 = renderer.render_frame(Some(gpu), &on_input)?;
    let alloc_post_after2 = renderer.gpu_alloc_metrics();
    let sig_after2 = unified_sig("after_spawn_2", &_after2, &mut renderer, gpu)?;

    let residency = renderer
        .particle_residency_metrics()
        .ok_or("unified particle residency metrics missing after sequence")?;
    let spawn_metrics = renderer
        .particle_spawn_metrics()
        .ok_or("unified particle spawn metrics missing after sequence")?;
    let compaction = renderer
        .particle_compaction_metrics()
        .ok_or("unified particle compaction metrics missing after sequence")?;

    Ok(UnifiedSeq {
        off,
        pre: pre_out,
        spawn_frame,
        after1,
        sigs: vec![sig_seed, sig_pre, sig_spawn, sig_after1, sig_after2],
        alloc_delta_spawn: alloc_post_spawn.delta_since(alloc_pre_spawn),
        alloc_delta_after1: alloc_post_after1.delta_since(alloc_post_spawn),
        alloc_delta_after2: alloc_post_after2.delta_since(alloc_post_after1),
        residency,
        residency_before_spawn,
        spawn_metrics,
        compaction,
        off_hdr_sha256,
        off_rgba8_sha256,
    })
}

// ------------------------------------------------------------------------------------------
// Pixel diff / PNG helpers
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct PixelDiff {
    changed_pixels: u64,
    total_pixels: u64,
    mean_abs_channel_delta: f64,
    max_abs_channel_delta: f32,
    a_peak_channel: f32,
    b_peak_channel: f32,
}

impl PixelDiff {
    fn to_json(&self) -> Value {
        json!({
            "changed_pixels": self.changed_pixels,
            "total_pixels": self.total_pixels,
            "changed_fraction": self.changed_pixels as f64 / self.total_pixels.max(1) as f64,
            "mean_abs_channel_delta": self.mean_abs_channel_delta,
            "max_abs_channel_delta": self.max_abs_channel_delta,
            "a_peak_channel": self.a_peak_channel,
            "b_peak_channel": self.b_peak_channel,
        })
    }
}

fn diff_hdr(a: &[f32], b: &[f32]) -> PixelDiff {
    let mut d = PixelDiff::default();
    let pixels = a.len() / 4;
    d.total_pixels = pixels as u64;
    let mut sum = 0.0_f64;
    for i in 0..pixels {
        let mut pixel_changed = false;
        for c in 0..4 {
            let x = a[i * 4 + c];
            let y = b[i * 4 + c];
            let delta = (y - x).abs();
            sum += delta as f64;
            d.max_abs_channel_delta = d.max_abs_channel_delta.max(delta);
            if delta > 1e-5 {
                pixel_changed = true;
            }
            d.a_peak_channel = d.a_peak_channel.max(x);
            d.b_peak_channel = d.b_peak_channel.max(y);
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

fn save_diff_png(path: &Path, width: u32, height: u32, a: &[f32], b: &[f32]) -> Result<(), String> {
    let mut max_peak = 0.0_f32;
    for i in 0..(width * height) as usize {
        for c in 0..3 {
            max_peak = max_peak.max((b[i * 4 + c] - a[i * 4 + c]).abs());
        }
    }
    let norm = if max_peak > 0.0 { 1.0 / max_peak } else { 1.0 };
    let mut bytes = vec![0u8; (width * height * 4) as usize];
    for i in 0..(width * height) as usize {
        let mut peak = 0.0_f32;
        for c in 0..3 {
            peak = peak.max((b[i * 4 + c] - a[i * 4 + c]).abs());
        }
        // sqrt tonemap after normalising by the largest channel delta in the frame
        let v = (peak * norm).sqrt().min(1.0);
        let byte = (v * 255.0).round() as u8;
        bytes[i * 4] = byte;
        bytes[i * 4 + 1] = byte;
        bytes[i * 4 + 2] = byte;
        bytes[i * 4 + 3] = 255;
    }
    let img = image::RgbaImage::from_raw(width, height, bytes)
        .ok_or_else(|| "diff buffer mismatch".to_string())?;
    img.save(path)
        .map_err(|e| format!("save {}: {e}", path.display()))
}

// ------------------------------------------------------------------------------------------
// Checks / args / manifest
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

    fn total(&self) -> usize {
        self.entries.len()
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

struct Args {
    out: PathBuf,
    repo_root: PathBuf,
    size: u32,
    seed: u64,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-spawn-channel-v1");
    let mut repo_root = PathBuf::from(".");
    let mut size = 160u32;
    let mut seed = 20_261_221u64;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--out" => out = PathBuf::from(value()?),
            "--repo-root" => repo_root = PathBuf::from(value()?),
            "--size" => size = value()?.parse().map_err(|e| format!("--size: {e}"))?,
            "--seed" => seed = value()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if size < 32 {
        return Err("--size must be >= 32".into());
    }
    Ok(Args {
        out,
        repo_root,
        size,
        seed,
    })
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    Ok(sha256_hex(&fs::read(path)?))
}

fn write_manifest(out_dir: &Path, repo_root: &Path) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for name in [
        "receipt.json",
        "capture-off.png",
        "capture-pre-spawn.png",
        "capture-spawn.png",
        "capture-control-spawn.png",
        "capture-spawn-minus-control.png",
        "capture-after-spawn.png",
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
        "crates/foreplay-player/src/bin/continuum_spawn_channel_proof.rs",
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
        "generated_by": "continuum_spawn_channel_proof",
        "evidence_files": evidence,
        "source_files": sources,
        "note": "README.md is written after the proof run and is intentionally not listed; every other evidence file is listed with sha256 + bytes",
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
        eprintln!("continuum_spawn_channel_proof failed: {err}");
        std::process::exit(1);
    }
}

fn digest_series_equal(a: &[ScaleCheckpoint], b: &[ScaleCheckpoint]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.step == y.step
                && x.alive == y.alive
                && x.alive_digest == y.alive_digest
                && x.trail_digest == y.trail_digest
                && x.particle_digest == y.particle_digest
                && x.billboard_args == y.billboard_args
                && x.ribbon_args == y.ribbon_args
        })
}

fn checkpoint_at(s: &ScaleScript, step: usize) -> &ScaleCheckpoint {
    s.checkpoints
        .iter()
        .find(|c| c.step == step)
        .expect("checkpoint")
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

    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware,
        "WgpuRenderDevice::is_hardware_accelerated() == true",
    );
    if !hardware {
        return Err(
            "proof requires a hardware adapter (WgpuRenderDevice::is_hardware_accelerated() == false)"
                .into(),
        );
    }

    // ========================================================================================
    // Part 1 — 100k-slot runner script: seed → append → GPU burst, then steady resident steps
    // ========================================================================================
    let scale_seed = build_scale_seed(args.seed);
    let script_a = run_scale_script(device, queue, &scale_seed)?;
    let script_b = run_scale_script(device, queue, &scale_seed)?;

    let c1 = checkpoint_at(&script_a, 1);
    let c20 = checkpoint_at(&script_a, 20);
    let c21 = checkpoint_at(&script_a, 21);
    let c30 = checkpoint_at(&script_a, 30);
    let c31 = checkpoint_at(&script_a, 31);
    let c60 = checkpoint_at(&script_a, 60);
    let c90 = checkpoint_at(&script_a, 90);

    let append_receipt = script_a.append_receipt.expect("append receipt");
    let burst_receipt = script_a.burst_receipt.expect("burst receipt");
    let post_burst_residency_delta = json!({
        "particle_state_uploads": script_a.end_residency.particle_state_uploads.saturating_sub(script_a.after_burst_residency.particle_state_uploads),
        "particle_state_bytes_uploaded": script_a.end_residency.particle_state_bytes_uploaded.saturating_sub(script_a.after_burst_residency.particle_state_bytes_uploaded),
        "trail_ring_uploads": script_a.end_residency.trail_ring_uploads.saturating_sub(script_a.after_burst_residency.trail_ring_uploads),
        "counter_resets": script_a.end_residency.counter_resets.saturating_sub(script_a.after_burst_residency.counter_resets),
        "uniform_uploads": script_a.end_residency.uniform_uploads.saturating_sub(script_a.after_burst_residency.uniform_uploads),
        "resident_seeds": script_a.end_residency.resident_seeds.saturating_sub(script_a.after_burst_residency.resident_seeds),
        "resident_steps": script_a.end_residency.resident_steps.saturating_sub(script_a.after_burst_residency.resident_steps),
    });
    let post_burst_alloc_delta = script_a.end_alloc.delta_since(script_a.after_burst_alloc);

    checks.check(
        "scale_capacity_100k_and_active_90k",
        script_a.capacity == SCALE_CAPACITY as u32
            && script_a.active
                == (SCALE_SEED_SLOTS + SCALE_APPEND_SLOTS + SCALE_BURST_SLOTS) as u32,
        format!(
            "capacity={} active={} (seed {} + append {} + burst {})",
            script_a.capacity,
            script_a.active,
            SCALE_SEED_SLOTS,
            SCALE_APPEND_SLOTS,
            SCALE_BURST_SLOTS
        ),
    );
    checks.check(
        "seed_initial_alive_count",
        c1.alive == 54_000 && c1.particle_slots == SCALE_CAPACITY as u32,
        format!(
            "step 1 alive={} trail={} args={:?} particle_slots={}",
            c1.alive, c1.trail, c1.billboard_args, c1.particle_slots
        ),
    );
    checks.check(
        "append_receipt_is_incremental_partial_upload",
        append_receipt.slot_offset == SCALE_SEED_SLOTS as u32
            && append_receipt.slot_count == SCALE_APPEND_SLOTS as u32
            && append_receipt.active_count == (SCALE_SEED_SLOTS + SCALE_APPEND_SLOTS) as u32
            && append_receipt.particle_state_bytes_uploaded == (SCALE_APPEND_SLOTS * 64) as u64
            && append_receipt.trail_ring_bytes_uploaded == (SCALE_APPEND_SLOTS * 2 * 16) as u64
            && !append_receipt.gpu_burst
            && script_a.spawn.append_state_uploads == 1
            && script_a.spawn.append_state_bytes_uploaded == (SCALE_APPEND_SLOTS * 64) as u64,
        format!(
            "slots [{}..{}) active={} pt_p={} B pt_tr={} B append_uploads={} append_bytes={}",
            append_receipt.slot_offset,
            append_receipt.slot_offset + append_receipt.slot_count,
            append_receipt.active_count,
            append_receipt.particle_state_bytes_uploaded,
            append_receipt.trail_ring_bytes_uploaded,
            script_a.spawn.append_state_uploads,
            script_a.spawn.append_state_bytes_uploaded
        ),
    );
    checks.check(
        "burst_receipt_is_gpu_descriptor_only",
        burst_receipt.slot_offset == (SCALE_SEED_SLOTS + SCALE_APPEND_SLOTS) as u32
            && burst_receipt.slot_count == SCALE_BURST_SLOTS as u32
            && burst_receipt.active_count
                == (SCALE_SEED_SLOTS + SCALE_APPEND_SLOTS + SCALE_BURST_SLOTS) as u32
            && burst_receipt.particle_state_bytes_uploaded == 0
            && burst_receipt.trail_ring_bytes_uploaded == 0
            && burst_receipt.burst_descriptor_bytes_uploaded == 80
            && burst_receipt.gpu_burst
            && script_a.spawn.burst_dispatches == 1
            && script_a.spawn.burst_descriptor_bytes_uploaded == 80,
        format!(
            "slots [{}..{}) active={} pt_p={} B descriptor={} B gpu_burst={} dispatches={}",
            burst_receipt.slot_offset,
            burst_receipt.slot_offset + burst_receipt.slot_count,
            burst_receipt.active_count,
            burst_receipt.particle_state_bytes_uploaded,
            burst_receipt.burst_descriptor_bytes_uploaded,
            burst_receipt.gpu_burst,
            script_a.spawn.burst_dispatches
        ),
    );
    checks.check(
        "alive_count_increases_with_append",
        c21.alive > c20.alive,
        format!(
            "alive step20={} -> step21 (after 10,000-slot append)={} (+{})",
            c20.alive,
            c21.alive,
            c21.alive as i64 - c20.alive as i64
        ),
    );
    checks.check(
        "alive_count_increases_with_burst",
        c31.alive > c30.alive,
        format!(
            "alive step30={} -> step31 (after 20,000-slot GPU burst)={} (+{})",
            c30.alive,
            c31.alive,
            c31.alive as i64 - c30.alive as i64
        ),
    );
    checks.check(
        "new_slots_join_alive_list",
        script_a.append_slots_alive && script_a.burst_slots_alive,
        format!(
            "append slots 60000 & 69999 alive in step21 list={} ; burst slots 70000 & 89999 alive in step31 list={} ; alive step21={} step31={}",
            script_a.append_slots_alive, script_a.burst_slots_alive, c21.alive, c31.alive
        ),
    );
    let expected_burst_last_seed = 777_777u32.wrapping_add((SCALE_BURST_SLOTS as u32 - 1) * 977);
    checks.check(
        "new_particles_stepped_in_same_frame",
        script_a.append_probe.alive
            && script_a.append_probe.seed == 900_000
            && (script_a.append_probe.age - DT_SECONDS).abs() < 1e-5
            && script_a.burst_probe_first.alive
            && script_a.burst_probe_first.seed == 777_777
            && (script_a.burst_probe_first.age - DT_SECONDS).abs() < 1e-5
            && script_a.burst_probe_last.alive
            && script_a.burst_probe_last.seed == expected_burst_last_seed
            && (script_a.burst_probe_last.age - DT_SECONDS).abs() < 1e-5,
        format!(
            "append slot 60000 alive={} age={} seed={}; burst slot 70000 alive={} age={} seed={}; burst slot 89999 alive={} age={} seed={} (expected {})",
            script_a.append_probe.alive,
            script_a.append_probe.age,
            script_a.append_probe.seed,
            script_a.burst_probe_first.alive,
            script_a.burst_probe_first.age,
            script_a.burst_probe_first.seed,
            script_a.burst_probe_last.alive,
            script_a.burst_probe_last.age,
            script_a.burst_probe_last.seed,
            expected_burst_last_seed
        ),
    );
    checks.check(
        "no_full_state_upload_through_spawn_sequence",
        script_a.end_residency.particle_state_uploads == 1
            && script_a.after_append_residency.particle_state_uploads == 1
            && script_a.after_burst_residency.particle_state_uploads == 1
            && script_a.end_residency.resident_seeds == 1
            && script_a.end_residency.trail_ring_uploads == 1
            && script_a.end_residency.counter_resets == 1
            && script_a.end_residency.particle_state_bytes_uploaded
                == (SCALE_CAPACITY * 64) as u64
            && script_a.spawn.append_state_uploads == 1
            && script_a.spawn.append_state_bytes_uploaded == (SCALE_APPEND_SLOTS * 64) as u64
            && script_a.spawn.burst_descriptor_uploads == 1,
        format!(
            "whole-array pt_p uploads={} (bytes {} at seed only); resident_seeds={} trail_uploads={} counter_resets={}; incrementally: append {} B + descriptor {} B",
            script_a.end_residency.particle_state_uploads,
            script_a.end_residency.particle_state_bytes_uploaded,
            script_a.end_residency.resident_seeds,
            script_a.end_residency.trail_ring_uploads,
            script_a.end_residency.counter_resets,
            script_a.spawn.append_state_bytes_uploaded,
            script_a.spawn.burst_descriptor_bytes_uploaded
        ),
    );
    checks.check(
        "post_burst_steady_zero_alloc_and_upload",
        post_burst_residency_delta["particle_state_uploads"] == 0
            && post_burst_residency_delta["trail_ring_uploads"] == 0
            && post_burst_residency_delta["counter_resets"] == 0
            && post_burst_residency_delta["resident_seeds"] == 0
            && post_burst_residency_delta["particle_state_bytes_uploaded"] == 0
            && post_burst_residency_delta["uniform_uploads"] == (SCALE_STEPS - BURST_STEP) as u64
            && post_burst_residency_delta["resident_steps"] == (SCALE_STEPS - BURST_STEP) as u64
            && post_burst_alloc_delta.buffers_created == 0
            && post_burst_alloc_delta.textures_created == 0
            && post_burst_alloc_delta.bind_groups_created == 0
            && post_burst_alloc_delta.buffer_bytes_allocated == 0,
        format!(
            "steps {}..{}: state_uploads={} trail_uploads={} resets={} seeds={} uniforms={} steps={} buffers_created={} bind_groups_created={} bytes={}",
            BURST_STEP + 1,
            SCALE_STEPS,
            post_burst_residency_delta["particle_state_uploads"],
            post_burst_residency_delta["trail_ring_uploads"],
            post_burst_residency_delta["counter_resets"],
            post_burst_residency_delta["resident_seeds"],
            post_burst_residency_delta["uniform_uploads"],
            post_burst_residency_delta["resident_steps"],
            post_burst_alloc_delta.buffers_created,
            post_burst_alloc_delta.bind_groups_created,
            post_burst_alloc_delta.buffer_bytes_allocated
        ),
    );
    checks.check(
        "all_checkpoint_indirect_args_consistent",
        script_a.checkpoints.iter().all(|c| c.args_consistent),
        format!(
            "{} checkpoints; billboard args: {:?}",
            script_a.checkpoints.len(),
            script_a
                .checkpoints
                .iter()
                .map(|c| (c.step, c.billboard_args[0]))
                .collect::<Vec<_>>()
        ),
    );
    checks.check(
        "alive_decays_after_burst_peak",
        c90.alive < c31.alive && c90.alive > 0 && c60.alive < c31.alive,
        format!(
            "alive: step1={} step20={} step21={} step30={} step31={} step60={} step90={}",
            c1.alive, c20.alive, c21.alive, c30.alive, c31.alive, c60.alive, c90.alive
        ),
    );
    checks.check(
        "compaction_runs_on_gpu_every_step",
        script_a.compaction.alive_compaction_steps == SCALE_STEPS as u64
            && script_a.compaction.compaction_dispatches == (SCALE_STEPS * 3) as u64
            && script_a.compaction.indirect_arg_cpu_uploads == 0,
        format!(
            "compaction_steps={} dispatches={} indirect_arg_cpu_uploads={} readbacks={}",
            script_a.compaction.alive_compaction_steps,
            script_a.compaction.compaction_dispatches,
            script_a.compaction.indirect_arg_cpu_uploads,
            script_a.compaction.compaction_readbacks
        ),
    );
    checks.check(
        "overflow_rejected_without_state_change",
        script_a.overflow_rejected
            && script_a.active_after_overflow == script_a.active
            && script_a.spawn_rejections_after_overflow == 1
            && script_a.spawn.spawn_rejections == 0,
        format!(
            "append of {} slots over capacity rejected={} active before/after={}/{} spawn_rejections={}",
            SCALE_CAPACITY - SCALE_SEED_SLOTS - SCALE_APPEND_SLOTS - SCALE_BURST_SLOTS + 1,
            script_a.overflow_rejected,
            script_a.active,
            script_a.active_after_overflow,
            script_a.spawn_rejections_after_overflow
        ),
    );
    let two_run_equal = digest_series_equal(&script_a.checkpoints, &script_b.checkpoints)
        && script_a.append_receipt == script_b.append_receipt
        && script_a.burst_receipt == script_b.burst_receipt
        && script_a.end_residency == script_b.end_residency
        && script_a.spawn == script_b.spawn;
    checks.check(
        "deterministic_two_run_digests",
        two_run_equal,
        format!(
            "two fresh runners: {} checkpoints; alive digests equal={} particle-state digests equal={}",
            script_a.checkpoints.len(),
            script_a
                .checkpoints
                .iter()
                .zip(script_b.checkpoints.iter())
                .all(|(x, y)| x.alive_digest == y.alive_digest),
            script_a
                .checkpoints
                .iter()
                .zip(script_b.checkpoints.iter())
                .all(|(x, y)| x.particle_digest == y.particle_digest)
        ),
    );

    // ========================================================================================
    // Part 2 — unified renderer: spawn frame vs aligned control, pixels and steady state
    // ========================================================================================
    let unified_main = run_unified_sequence(&gpu, args.size, true)?;
    let unified_control = run_unified_sequence(&gpu, args.size, false)?;
    let unified_replay = run_unified_sequence(&gpu, args.size, true)?;

    let main_seed = &unified_main.sigs[0];
    let main_pre = &unified_main.sigs[1];
    let main_spawn = &unified_main.sigs[2];
    let main_after1 = &unified_main.sigs[3];
    let main_after2 = &unified_main.sigs[4];
    let ctl_seed = &unified_control.sigs[0];
    let ctl_pre = &unified_control.sigs[1];
    let ctl_spawn = &unified_control.sigs[2];
    let ctl_after1 = &unified_control.sigs[3];
    let ctl_after2 = &unified_control.sigs[4];

    let diff_pre = diff_hdr(
        &unified_main.pre.hdr_rgba32f,
        &unified_control.pre.hdr_rgba32f,
    );
    let diff_spawn = diff_hdr(
        &unified_main.spawn_frame.hdr_rgba32f,
        &unified_control.spawn_frame.hdr_rgba32f,
    );
    let diff_after1 = diff_hdr(
        &unified_main.after1.hdr_rgba32f,
        &unified_control.after1.hdr_rgba32f,
    );
    let diff_spawn_vs_pre = diff_hdr(
        &unified_main.pre.hdr_rgba32f,
        &unified_main.spawn_frame.hdr_rgba32f,
    );

    let main_spawn_alloc = unified_main.alloc_delta_spawn;
    let main_after1_alloc = unified_main.alloc_delta_after1;
    let main_after2_alloc = unified_main.alloc_delta_after2;
    let post_spawn_zero_alloc = main_after1_alloc.buffers_created == 0
        && main_after1_alloc.textures_created == 0
        && main_after1_alloc.bind_groups_created == 0
        && main_after1_alloc.buffer_bytes_allocated == 0
        && main_after2_alloc.buffers_created == 0
        && main_after2_alloc.textures_created == 0
        && main_after2_alloc.bind_groups_created == 0
        && main_after2_alloc.buffer_bytes_allocated == 0;

    let replay_equal = unified_main
        .sigs
        .iter()
        .zip(unified_replay.sigs.iter())
        .all(|(a, b)| {
            a.hdr_sha256 == b.hdr_sha256
                && a.rgba8_sha256 == b.rgba8_sha256
                && a.alive == b.alive
                && a.alive_digest == b.alive_digest
        })
        && unified_main.off_hdr_sha256 == unified_replay.off_hdr_sha256;

    checks.check(
        "unified_seed_frame_alive_count",
        main_seed.alive == UNIFIED_SEED_SLOTS as u32 && main_seed.args_consistent,
        format!(
            "seed alive={} args={:?} (resident_capacity={} > seed slots={})",
            main_seed.alive, main_seed.billboard_args, UNIFIED_CAPACITY, UNIFIED_SEED_SLOTS
        ),
    );
    checks.check(
        "unified_spawn_increases_alive_count",
        main_spawn.alive > main_pre.alive
            && main_spawn.alive == main_pre.alive + (UNIFIED_APPEND_SLOTS + UNIFIED_BURST_SLOTS) as u32
            && main_spawn.billboard_args[0] == main_spawn.alive * 6
            && main_after1.alive == main_spawn.alive
            && main_spawn.args_consistent
            && main_after1.args_consistent,
        format!(
            "alive seed={} pre_spawn={} spawn_frame={} (+{}) after_spawn_1={} alive; billboard_args={:?}",
            main_seed.alive,
            main_pre.alive,
            main_spawn.alive,
            main_spawn.alive as i64 - main_pre.alive as i64,
            main_after1.alive,
            main_spawn.billboard_args
        ),
    );
    checks.check(
        "unified_no_full_state_upload",
        unified_main.residency.particle_state_uploads == 1
            && unified_main.residency.resident_seeds == 1
            && unified_main.residency.trail_ring_uploads == 1
            && unified_main.residency.counter_resets == 1
            && unified_main.residency.particle_state_bytes_uploaded
                == (UNIFIED_CAPACITY * 64) as u64
            && unified_main.spawn_metrics.append_state_uploads == 1
            && unified_main.spawn_metrics.append_state_bytes_uploaded
                == (UNIFIED_APPEND_SLOTS * 64) as u64
            && unified_main.spawn_metrics.burst_descriptor_uploads == 1
            && unified_main.spawn_metrics.burst_descriptor_bytes_uploaded == 80
            && unified_main.spawn_metrics.burst_dispatches == 1
            && unified_main.spawn_metrics.spawn_slots_appended
                == (UNIFIED_APPEND_SLOTS + UNIFIED_BURST_SLOTS) as u64,
        format!(
            "unified residency: state_uploads={} state_bytes={} trail_uploads={} resets={} seeds={} uniforms={}; spawn: append_uploads={} append_bytes={} burst_dispatch={} descriptor_bytes={} slots_appended={}",
            unified_main.residency.particle_state_uploads,
            unified_main.residency.particle_state_bytes_uploaded,
            unified_main.residency.trail_ring_uploads,
            unified_main.residency.counter_resets,
            unified_main.residency.resident_seeds,
            unified_main.residency.uniform_uploads,
            unified_main.spawn_metrics.append_state_uploads,
            unified_main.spawn_metrics.append_state_bytes_uploaded,
            unified_main.spawn_metrics.burst_dispatches,
            unified_main.spawn_metrics.burst_descriptor_bytes_uploaded,
            unified_main.spawn_metrics.spawn_slots_appended
        ),
    );
    checks.check(
        "unified_spawn_frame_allocates_no_particle_state_buffer",
        main_spawn_alloc.textures_created == 0
            && main_spawn_alloc.buffers_created <= 1
            && main_spawn_alloc.bind_groups_created <= 1
            && main_spawn_alloc.buffer_bytes_allocated <= 96,
        format!(
            "spawn frame alloc delta: buffers={} (bytes {}) bind_groups={} textures={}",
            main_spawn_alloc.buffers_created,
            main_spawn_alloc.buffer_bytes_allocated,
            main_spawn_alloc.bind_groups_created,
            main_spawn_alloc.textures_created
        ),
    );
    checks.check(
        "unified_post_spawn_zero_gpu_allocation",
        post_spawn_zero_alloc,
        format!(
            "after_spawn_1 delta buffers={} bind_groups={} bytes={}; after_spawn_2 delta buffers={} bind_groups={} bytes={}",
            main_after1_alloc.buffers_created,
            main_after1_alloc.bind_groups_created,
            main_after1_alloc.buffer_bytes_allocated,
            main_after2_alloc.buffers_created,
            main_after2_alloc.bind_groups_created,
            main_after2_alloc.buffer_bytes_allocated
        ),
    );
    checks.check(
        "unified_control_aligned_before_spawn",
        unified_main.off_hdr_sha256 == unified_control.off_hdr_sha256
            && unified_main.off_rgba8_sha256 == unified_control.off_rgba8_sha256
            && main_seed.hdr_sha256 == ctl_seed.hdr_sha256
            && main_pre.hdr_sha256 == ctl_pre.hdr_sha256
            && diff_pre.changed_pixels == 0,
        format!(
            "off hash equal={} seed hash equal={} pre-spawn hash equal={} pre-spawn diff changed={}",
            unified_main.off_hdr_sha256 == unified_control.off_hdr_sha256,
            main_seed.hdr_sha256 == ctl_seed.hdr_sha256,
            main_pre.hdr_sha256 == ctl_pre.hdr_sha256,
            diff_pre.changed_pixels
        ),
    );
    checks.check(
        "unified_spawn_visible_pixels",
        diff_spawn.changed_pixels > 0
            && main_spawn.hdr_sha256 != ctl_spawn.hdr_sha256
            && diff_spawn_vs_pre.changed_pixels > 0,
        format!(
            "spawn frame vs aligned control: changed {}/{} px ({:.3}%), mean |dHDR|={:.6}, max={:.4}; spawn vs previous frame changed {} px",
            diff_spawn.changed_pixels,
            diff_spawn.total_pixels,
            diff_spawn.changed_pixels as f64 / diff_spawn.total_pixels.max(1) as f64 * 100.0,
            diff_spawn.mean_abs_channel_delta,
            diff_spawn.max_abs_channel_delta,
            diff_spawn_vs_pre.changed_pixels
        ),
    );
    checks.check(
        "unified_spawn_visible_next_frame",
        diff_after1.changed_pixels > 0
            && main_after1.hdr_sha256 != ctl_after1.hdr_sha256
            && main_after2.hdr_sha256 != ctl_after2.hdr_sha256,
        format!(
            "after_spawn_1 vs control: changed {}/{} px, mean |dHDR|={:.6}, max={:.4}",
            diff_after1.changed_pixels,
            diff_after1.total_pixels,
            diff_after1.mean_abs_channel_delta,
            diff_after1.max_abs_channel_delta
        ),
    );
    checks.check(
        "unified_replay_deterministic",
        replay_equal,
        format!(
            "fresh renderer replay: {} frames, hdr/alive digests equal={}",
            unified_main.sigs.len(),
            replay_equal
        ),
    );

    eprintln!(
        "[continuum-spawn] scale: capacity={} active={} alive={:?} state_uploads={} append_bytes={} burst_bytes={}",
        script_a.capacity,
        script_a.active,
        script_a
            .checkpoints
            .iter()
            .map(|c| (c.step, c.alive))
            .collect::<Vec<_>>(),
        script_a.end_residency.particle_state_uploads,
        script_a.spawn.append_state_bytes_uploaded,
        script_a.spawn.burst_descriptor_bytes_uploaded
    );
    eprintln!(
        "[continuum-spawn] unified: spawn frame alive={} diff={}/{} px; post-spawn zero-alloc={}; replay={}",
        main_spawn.alive,
        diff_spawn.changed_pixels,
        diff_spawn.total_pixels,
        post_spawn_zero_alloc,
        replay_equal
    );

    // ---- captures ----
    let size = args.size;
    let capture_paths = [
        ("capture-off.png", &unified_main.off.rgba8),
        ("capture-pre-spawn.png", &unified_main.pre.rgba8),
        ("capture-spawn.png", &unified_main.spawn_frame.rgba8),
        (
            "capture-control-spawn.png",
            &unified_control.spawn_frame.rgba8,
        ),
        ("capture-after-spawn.png", &unified_main.after1.rgba8),
    ];
    for (name, rgba8) in capture_paths {
        save_png(&out_dir.join(name), size, size, rgba8)
            .map_err(|e| -> Box<dyn Error> { e.into() })?;
    }
    save_diff_png(
        &out_dir.join("capture-spawn-minus-control.png"),
        size,
        size,
        &unified_control.spawn_frame.hdr_rgba32f,
        &unified_main.spawn_frame.hdr_rgba32f,
    )
    .map_err(|e| -> Box<dyn Error> { e.into() })?;

    // ---- receipt ----
    let status = if checks.all_pass() { "pass" } else { "fail" };
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "generated_by": "continuum_spawn_channel_proof",
        "date": "2026-12-21",
        "board_item": "Wave F G4d — Continuum spawn channel",
        "status": status,
        "checks_passed": checks.passed(),
        "checks_total": checks.total(),
        "checks": checks.to_json(),
        "adapter": adapter_info,
        "config": {
            "scale": {
                "capacity": SCALE_CAPACITY,
                "seed_slots": SCALE_SEED_SLOTS,
                "append_slots": SCALE_APPEND_SLOTS,
                "burst_slots": SCALE_BURST_SLOTS,
                "steps": SCALE_STEPS,
                "append_step": APPEND_STEP,
                "burst_step": BURST_STEP,
                "dt_seconds": DT_SECONDS,
                "splitmix_seed": args.seed,
            },
            "unified": {
                "capture_size": size,
                "seed_slots": UNIFIED_SEED_SLOTS,
                "resident_capacity": UNIFIED_CAPACITY,
                "append_slots": UNIFIED_APPEND_SLOTS,
                "burst_slots": UNIFIED_BURST_SLOTS,
                "frames_after_off": ["seed", "pre_spawn", "spawn_frame", "after_spawn_1", "after_spawn_2"],
            },
        },
        "scale_runner": {
            "seed_alive_count": c1.alive,
            "alive_checkpoints": script_a
                .checkpoints
                .iter()
                .map(|c| json!({"step": c.step, "alive": c.alive, "trail": c.trail}))
                .collect::<Vec<_>>(),
            "checkpoints": script_a.checkpoints.iter().map(scale_checkpoint_json).collect::<Vec<_>>(),
            "append_receipt": spawn_receipt_json(append_receipt),
            "burst_receipt": spawn_receipt_json(burst_receipt),
            "append_probe_slot_60000": probe_json(script_a.append_probe),
            "burst_probe_slot_70000": probe_json(script_a.burst_probe_first),
            "burst_probe_slot_89999": probe_json(script_a.burst_probe_last),
            "active_count": script_a.active,
            "capacity": script_a.capacity,
            "residency_after_seed": residency_json(script_a.seed_residency),
            "residency_after_append": residency_json(script_a.after_append_residency),
            "residency_after_burst": residency_json(script_a.after_burst_residency),
            "residency_end": residency_json(script_a.end_residency),
            "residency_delta_post_burst": post_burst_residency_delta,
            "alloc_after_seed": alloc_json(script_a.seed_alloc),
            "alloc_after_burst": alloc_json(script_a.after_burst_alloc),
            "alloc_end": alloc_json(script_a.end_alloc),
            "alloc_delta_post_burst": alloc_json(post_burst_alloc_delta),
            "spawn_metrics": spawn_metrics_json(script_a.spawn),
            "compaction_metrics": compaction_json(script_a.compaction),
            "overflow_rejected": script_a.overflow_rejected,
            "active_after_overflow": script_a.active_after_overflow,
            "spawn_rejections_after_overflow": script_a.spawn_rejections_after_overflow,
            "wall_ms": script_a.wall_ms,
            "deterministic_two_run": {
                "equal": two_run_equal,
                "checkpoints_a": script_a.checkpoints.iter().map(scale_checkpoint_json).collect::<Vec<_>>(),
                "checkpoints_b": script_b.checkpoints.iter().map(scale_checkpoint_json).collect::<Vec<_>>(),
                "spawn_a": spawn_metrics_json(script_a.spawn),
                "spawn_b": spawn_metrics_json(script_b.spawn),
            },
        },
        "unified": {
            "off_hdr_sha256": unified_main.off_hdr_sha256,
            "off_rgba8_sha256": unified_main.off_rgba8_sha256,
            "frames": unified_main.sigs.iter().map(sig_json).collect::<Vec<_>>(),
            "control_frames": unified_control.sigs.iter().map(sig_json).collect::<Vec<_>>(),
            "replay_frames": unified_replay.sigs.iter().map(sig_json).collect::<Vec<_>>(),
            "spawn_frame_alloc_delta": alloc_json(main_spawn_alloc),
            "after_spawn_1_alloc_delta": alloc_json(main_after1_alloc),
            "after_spawn_2_alloc_delta": alloc_json(main_after2_alloc),
            "post_spawn_zero_alloc": post_spawn_zero_alloc,
            "residency_before_spawn": residency_json(unified_main.residency_before_spawn),
            "residency_end": residency_json(unified_main.residency),
            "spawn_metrics": spawn_metrics_json(unified_main.spawn_metrics),
            "compaction_metrics": compaction_json(unified_main.compaction),
            "diff_pre_spawn_vs_control": diff_pre.to_json(),
            "diff_spawn_vs_control": diff_spawn.to_json(),
            "diff_after_spawn_1_vs_control": diff_after1.to_json(),
            "diff_spawn_vs_pre_spawn": diff_spawn_vs_pre.to_json(),
            "replay_equal": replay_equal,
            "views": "UnifiedSceneRenderer::render_frame (BlockingCapture) — real unified HDR renderer, Wave C/D-style slab + key-light + camera scene; off / seed / pre-spawn / spawn / after-spawn frames",
        },
        "not_claimed": [
            "No sub-emitter consumption on the resident path: step_resident still rejects sub_emitter.is_some(); the existing stateless oracle keeps sub-emitters.",
            "No Tessera / editor / IR scene-node trigger / ContinuumWorld changes; the spawn/burst input is a public runner + frame-input API only.",
            "No GPU timestamp measurement in this slice: wall-clock numbers are harness-only; see continuum-indirect-scale-v1 for the 100k particle-stage timings.",
            "No presentation / frame-time / 60Hz claim in this slice; the runner-level steady steps are what is measured for zero uploads/allocations.",
            "No cross-backend validation: Apple M5 Metal only.",
        ],
        "not_measured": [
            {"item": "gpu_step_ms", "reason": "not measured in this slice (runner timing lives in continuum-indirect-scale-v1)"},
            {"item": "unified_encoder_gpu_profile", "reason": "unchanged from Wave E: pre-existing UnifiedEncoderTimestamps failure on this host"},
            {"item": "sub_emitter_resident", "reason": "not implemented; step_resident still rejects sub_emitter"},
        ],
    });
    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    write_manifest(&out_dir, &args.repo_root)?;

    if !checks.all_pass() {
        let failed = checks
            .entries
            .iter()
            .filter(|(_, ok, _)| !ok)
            .map(|(name, _, _)| name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "{} of {} checks failed: {failed}",
            checks.total() - checks.passed(),
            checks.total()
        )
        .into());
    }
    eprintln!(
        "[continuum-spawn] PASS {}/{} checks -> {}",
        checks.passed(),
        checks.total(),
        out_dir.join("receipt.json").display()
    );
    Ok(())
}
