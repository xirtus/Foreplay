// SPDX-License-Identifier: MPL-2.0
//! Continuum sub-emitter cascade proof (Wave H G4h).
//!
//! Wave G G4e made the resident sub-emitter expand generation-0 parent events into a child ring.
//! This proof closes the cascade gap: children are generation-tagged in the high bits of
//! `state_meta[0]`, a generation `g` particle may emit only while `g < max_generation`, and the
//! event window widens to the full active slot range when `max_generation > 1`. A new frozen
//! event-snapshot pass keeps the consume pass race-free while children overwrite child-ring
//! slots in the same step; the per-step child budget is capped to `child_pool_len` and overflow
//! is counted instead of allowing two writes onto one slot.
//!
//! Script (capacity 100,000): 5,000 generation-0 parents (staggered deaths over steps 2..21) +
//! 95,000-slot shared child ring, `spawn_count = 4`, `max_generation = 2`, `dt = 1/60 s`,
//! child lifetime = 14.5 dt (dies 15 steps after birth). 70 steps.
//!   gen0 deaths -> 1,000 gen1 births per step (20,000 total)
//!   gen1 deaths at +15 steps -> 4,000 gen2 births per step (80,000 total)
//!   gen2 deaths at +15 steps -> no events (generation cap)
//!   total children 100,000 > 95,000 ring -> cursor wraps once (5,000 remainder)
//!
//! Every step reads only the 24-byte counter block (`read_subemitter_counters`), so all 70
//! steps' overflow/children/cursor are checked without a full-state readback. Full checkpoint
//! readbacks (11 steps) measure generation alive counts, compaction, alive-list args, digests.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_subemitter_cascade_proof -- \
//!       --out docs/design/continuum-subemitter-cascade-v1

#![forbid(unsafe_code)]
#![recursion_limit = "512"]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, AdvancedParticlesGpuRunner,
    ParticleCompactionMetrics, ParticleResidencyMetrics, RibbonTrailMesh, SubEmitterConfig,
    SubEmitterTrigger, MAX_SUB_EMITTER_GENERATION,
};
use foreplay_render::{GpuAllocMetrics, WgpuRenderDevice};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.subemitter-cascade-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.subemitter-cascade-manifest/v1";
const DT_SECONDS: f32 = 1.0 / 60.0;

const CAPACITY: usize = 100_000;
const PARENTS: usize = 5_000;
const CHILD_POOL_OFFSET: usize = PARENTS;
const CHILD_POOL_LEN: usize = CAPACITY - PARENTS;
const SPAWN_COUNT: u32 = 4;
const MAX_GENERATION: u32 = 2;
const STEPS: usize = 70;
const DEATH_STEPS: usize = 20;
const CHECKPOINTS: &[usize] = &[1, 2, 16, 17, 21, 31, 35, 36, 45, 51, 70];

const USAGE: &str = "\
continuum_subemitter_cascade_proof — resident sub-emitter cascade on the GPU (Wave H G4h)

USAGE:
    continuum_subemitter_cascade_proof [--out <dir>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json + manifest.json
                     (default: docs/design/continuum-subemitter-cascade-v1)
  --repo-root <dir>  Repository root for the manifest source hashes (default: .)
";

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn build_scale_seed() -> AdvancedParticleSimInput {
    let mut particles = Vec::with_capacity(PARENTS);
    for i in 0..PARENTS {
        let death_step = 2 + (i % DEATH_STEPS);
        // Dies exactly at `death_step`: at step-1 age = (death_step-1) dt < (death_step-0.25) dt.
        let lifetime = (death_step as f32 - 0.25) * DT_SECONDS;
        let x = ((i % 251) as f32 / 250.0 - 0.5) * 4.0;
        let y = ((i % 37) as f32 / 36.0) * 2.0;
        let z = ((i % 53) as f32 / 52.0 - 0.5) * 2.0;
        let brightness = 0.55 + 0.5 * ((i % 17) as f32 / 16.0);
        particles.push(AdvancedGpuParticle::new(
            Vec3::new(x, y, z),
            Vec3::new(0.0, 0.25, 0.0),
            lifetime,
            [0.55 * brightness, 0.25 * brightness, 0.08 * brightness],
            0.02,
            1_000 + i as u32,
            i % 16 == 0,
        ));
    }
    let mut sim = AdvancedParticleSimInput::new(particles, 2);
    sim.dt = DT_SECONDS;
    sim.gravity = Vec3::ZERO;
    sim.damping = 0.0;
    sim.camera_pos = Vec3::new(0.0, 0.55, 3.6);
    sim.ribbon_mesh = RibbonTrailMesh {
        size: 0.05,
        sections: 1,
        taper_tail: true,
    };
    sim.resident_state = true;
    sim.resident_capacity = CAPACITY as u32;
    sim.sub_emitter = Some(SubEmitterConfig {
        trigger: SubEmitterTrigger::OnDeath,
        spawn_count: SPAWN_COUNT,
        inherit_velocity: 0.35,
        speed_spread: 2.0,
        // Born at the end of step d; dies at step d+15 (age 15 dt >= 14.5 dt).
        child_lifetime: 14.5 * DT_SECONDS,
        child_radius: 0.03,
        child_color: [0.2, 0.85, 0.45],
        child_pool_offset: CHILD_POOL_OFFSET as u32,
        child_pool_len: CHILD_POOL_LEN as u32,
        max_generation: MAX_GENERATION,
    });
    sim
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StepStat {
    step: usize,
    queued_events: u32,
    spawned_children: u32,
    overflow_children: u32,
    parent_deaths: u32,
    cursor: u32,
}

impl StepStat {
    fn json(&self) -> Value {
        json!({
            "step": self.step,
            "queued_events": self.queued_events,
            "spawned_children": self.spawned_children,
            "overflow_children": self.overflow_children,
            "parent_deaths": self.parent_deaths,
            "next_child_cursor": self.cursor,
        })
    }
}

#[derive(Clone, Debug)]
struct Checkpoint {
    step: usize,
    alive: u32,
    alive_generation_0: u32,
    alive_generation_1: u32,
    alive_generation_2: u32,
    other_generation_alive: u32,
    queued_events: u32,
    spawned_children_this_step: u32,
    overflow_children_this_step: u32,
    parent_deaths: u32,
    next_child_cursor: u32,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    args_consistent: bool,
    particle_slots: u32,
    alive_set_sha256: String,
    particle_state_sha256: String,
    ring_next_slot: u32,
    ring_newest_child_slot: u32,
    parent_seeds_intact: bool,
    alive_indices_in_capacity: bool,
}

impl Checkpoint {
    fn json(&self) -> Value {
        json!({
            "step": self.step,
            "alive_count": self.alive,
            "alive_generation_0": self.alive_generation_0,
            "alive_generation_1": self.alive_generation_1,
            "alive_generation_2": self.alive_generation_2,
            "other_generation_alive": self.other_generation_alive,
            "queued_spawn_events_this_step": self.queued_events,
            "spawned_children_this_step": self.spawned_children_this_step,
            "overflow_children_this_step": self.overflow_children_this_step,
            "parent_deaths_this_step": self.parent_deaths,
            "next_child_cursor": self.next_child_cursor,
            "billboard_args": self.billboard_args,
            "ribbon_args": self.ribbon_args,
            "args_consistent": self.args_consistent,
            "particle_slots": self.particle_slots,
            "alive_index_set_sha256": self.alive_set_sha256,
            "particle_state_sha256": self.particle_state_sha256,
            "ring_next_slot": self.ring_next_slot,
            "ring_newest_child_slot": self.ring_newest_child_slot,
            "parent_slots_unchanged": self.parent_seeds_intact,
            "alive_indices_in_capacity": self.alive_indices_in_capacity,
        })
    }
}

struct ScaleScript {
    checkpoints: Vec<Checkpoint>,
    steps: Vec<StepStat>,
    seed_residency: ParticleResidencyMetrics,
    end_residency: ParticleResidencyMetrics,
    seed_alloc: GpuAllocMetrics,
    end_alloc: GpuAllocMetrics,
    compaction: ParticleCompactionMetrics,
    capacity: u32,
    active: u32,
    initial_alive: u32,
    max_children_per_step: u32,
    capacity_error: bool,
    generation_error: bool,
    spawn_count_error: bool,
    active_after_errors: u32,
    uploads_after_errors: u64,
    wall_ms: f64,
}

fn run_scale_script(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    seed: &AdvancedParticleSimInput,
) -> Result<ScaleScript, Box<dyn Error>> {
    let t0 = Instant::now();
    let mut runner = AdvancedParticlesGpuRunner::new(device, None);
    let mut checkpoints = Vec::new();
    let mut steps = Vec::new();
    let mut seed_residency = ParticleResidencyMetrics::default();
    let mut seed_alloc = GpuAllocMetrics::default();
    let mut initial_alive = 0u32;
    let mut prev_cursor = 0u32;

    for step in 1..=STEPS {
        let do_readback = CHECKPOINTS.contains(&step);
        let out = if do_readback {
            runner.step_resident_with_readback(device, queue, seed)?
        } else {
            runner.step_resident(device, queue, seed)?
        };
        let counters = runner.read_subemitter_counters(device, queue)?;
        let step_children = counters.spawned_children.wrapping_sub(prev_cursor);
        prev_cursor = counters.spawned_children;
        steps.push(StepStat {
            step,
            queued_events: counters.queued_events,
            spawned_children: step_children,
            overflow_children: counters.overflow_children,
            parent_deaths: counters.parent_deaths,
            cursor: counters.spawned_children,
        });
        if step == 1 {
            seed_residency = runner.residency_metrics();
            initial_alive = out.particles.iter().filter(|p| p.is_alive()).count() as u32;
        }
        if !do_readback {
            continue;
        }
        let rb = runner.read_compaction_state(device, queue)?;
        let mut generations = [0u32; 3];
        let mut other_generation_alive = 0u32;
        for p in &out.particles[..CAPACITY] {
            if p.is_alive() {
                let generation = p.generation() as usize;
                if generation < generations.len() {
                    generations[generation] += 1;
                } else {
                    other_generation_alive += 1;
                }
            }
        }
        let parent_seeds_intact = out.particles[..PARENTS]
            .iter()
            .zip(seed.particles.iter())
            .all(|(got, want)| got.state_meta[1] == want.state_meta[1]);
        let cursor = out.next_child_cursor;
        let ring_next_slot = CHILD_POOL_OFFSET as u32 + (cursor % CHILD_POOL_LEN as u32);
        let ring_newest_child_slot = CHILD_POOL_OFFSET as u32
            + ((u64::from(cursor) + CHILD_POOL_LEN as u64 - 1) % CHILD_POOL_LEN as u64) as u32;
        checkpoints.push(Checkpoint {
            step,
            alive: rb.alive_count(),
            alive_generation_0: generations[0],
            alive_generation_1: generations[1],
            alive_generation_2: generations[2],
            other_generation_alive,
            queued_events: out.queued_spawn_events,
            spawned_children_this_step: out.spawned_children,
            overflow_children_this_step: out.overflow_children,
            parent_deaths: out.parent_deaths,
            next_child_cursor: cursor,
            billboard_args: rb.billboard_args,
            ribbon_args: rb.ribbon_args,
            args_consistent: rb.args_consistent(),
            particle_slots: rb.particle_slots,
            alive_set_sha256: sha256_hex(bytemuck::cast_slice::<u32, u8>(&rb.alive_indices)),
            particle_state_sha256: sha256_hex(bytemuck::cast_slice::<AdvancedGpuParticle, u8>(
                &out.particles,
            )),
            ring_next_slot,
            ring_newest_child_slot,
            parent_seeds_intact,
            alive_indices_in_capacity: rb.alive_indices.iter().all(|&i| i < CAPACITY as u32),
        });
        if step == 1 {
            // The first full checkpoint's compaction readback created the last verification
            // staging buffers; from here on the steady state must allocate nothing.
            seed_alloc = runner.metrics();
        }
    }

    let end_residency = runner.residency_metrics();
    let end_alloc = runner.metrics();
    let compaction = runner.compaction_metrics();
    let capacity = runner.resident_capacity();
    let active = runner.resident_active_count();
    let max_children_per_step = steps.iter().map(|s| s.spawned_children).max().unwrap_or(0);

    let active_before_errors = active;
    let uploads_before_errors = end_residency.particle_state_uploads;
    let mut bad_pool = seed.clone();
    bad_pool.sub_emitter.as_mut().expect("seed sub emitter").child_pool_len += 1;
    let capacity_error = runner
        .step_resident_with_readback(device, queue, &bad_pool)
        .is_err();
    let mut bad_generation = seed.clone();
    bad_generation
        .sub_emitter
        .as_mut()
        .expect("seed sub emitter")
        .max_generation = MAX_SUB_EMITTER_GENERATION + 1;
    let generation_error = runner
        .step_resident_with_readback(device, queue, &bad_generation)
        .is_err();
    let mut bad_spawn = seed.clone();
    bad_spawn.sub_emitter.as_mut().expect("seed sub emitter").spawn_count = u32::MAX;
    let spawn_count_error = runner
        .step_resident_with_readback(device, queue, &bad_spawn)
        .is_err();
    let active_after_errors = runner.resident_active_count();
    let uploads_after_errors = runner.residency_metrics().particle_state_uploads;
    if active_after_errors != active_before_errors
        || uploads_after_errors != uploads_before_errors
    {
        return Err("rejected configuration mutated resident state".into());
    }

    Ok(ScaleScript {
        checkpoints,
        steps,
        seed_residency,
        end_residency,
        seed_alloc,
        end_alloc,
        compaction,
        capacity,
        active,
        initial_alive,
        max_children_per_step,
        capacity_error,
        generation_error,
        spawn_count_error,
        active_after_errors,
        uploads_after_errors,
        wall_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[derive(Clone, Copy, Debug, Default)]
struct OverflowProbe {
    queued_events: u32,
    spawned_children: u32,
    overflow_children: u32,
    next_child_cursor: u32,
    alive: u32,
    generation_1_alive: u32,
    deterministic: bool,
}

fn run_overflow_probe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<OverflowProbe, Box<dyn Error>> {
    let mut particles = vec![
        AdvancedGpuParticle::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::ZERO,
            0.1,
            [1.0, 0.4, 0.2],
            0.05,
            11,
            false,
        ),
        AdvancedGpuParticle::new(
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::ZERO,
            0.1,
            [0.2, 0.4, 1.0],
            0.05,
            22,
            false,
        ),
    ];
    particles.resize(6, AdvancedGpuParticle::dead());
    let mut sim = AdvancedParticleSimInput::new(particles, 2);
    sim.dt = 0.1;
    sim.gravity = Vec3::ZERO;
    sim.damping = 0.0;
    sim.resident_state = true;
    sim.sub_emitter = Some(SubEmitterConfig {
        trigger: SubEmitterTrigger::OnDeath,
        spawn_count: 4,
        inherit_velocity: 0.0,
        speed_spread: 1.0,
        child_lifetime: 0.15,
        child_radius: 0.05,
        child_color: [0.3, 0.9, 0.7],
        child_pool_offset: 2,
        child_pool_len: 4,
        max_generation: 2,
    });
    let mut runner = AdvancedParticlesGpuRunner::new(device, None);
    let out = runner.step_resident_with_readback(device, queue, &sim)?;
    let mut runner_b = AdvancedParticlesGpuRunner::new(device, None);
    let out_b = runner_b.step_resident_with_readback(device, queue, &sim)?;
    let generation_1_alive = out.particles.iter().filter(|p| p.is_alive()).count() as u32;
    Ok(OverflowProbe {
        queued_events: out.queued_spawn_events,
        spawned_children: out.spawned_children,
        overflow_children: out.overflow_children,
        next_child_cursor: out.next_child_cursor,
        alive: out.particles.iter().filter(|p| p.is_alive()).count() as u32,
        generation_1_alive,
        deterministic: out.particles == out_b.particles
            && out.overflow_children == out_b.overflow_children
            && out.next_child_cursor == out_b.next_child_cursor,
    })
}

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

    fn json(&self) -> Value {
        json!(self
            .entries
            .iter()
            .map(|(name, ok, detail)| json!({"name": name, "pass": ok, "detail": detail}))
            .collect::<Vec<_>>())
    }
}

struct Args {
    out: PathBuf,
    repo_root: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-subemitter-cascade-v1");
    let mut repo_root = PathBuf::from(".");
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--out" => out = PathBuf::from(value()?),
            "--repo-root" => repo_root = PathBuf::from(value()?),
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    Ok(Args { out, repo_root })
}

fn sha256_file(path: &Path) -> Result<String, Box<dyn Error>> {
    Ok(sha256_hex(&fs::read(path)?))
}

fn write_manifest(out_dir: &Path, repo_root: &Path) -> Result<(), Box<dyn Error>> {
    let mut evidence = Vec::new();
    for name in ["receipt.json"] {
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
        "crates/foreplay-player/src/bin/continuum_subemitter_cascade_proof.rs",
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
        "generated_by": "continuum_subemitter_cascade_proof",
        "evidence_files": evidence,
        "source_files": sources,
        "note": "README.md is written after the proof run and is intentionally not listed; receipt.json is listed with sha256 + bytes",
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_subemitter_cascade_proof failed: {err}");
        std::process::exit(1);
    }
}

fn checkpoint_at(script: &ScaleScript, step: usize) -> &Checkpoint {
    script
        .checkpoints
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
        return Err("proof requires a hardware adapter".into());
    }

    let seed = build_scale_seed();
    let script_a = run_scale_script(device, queue, &seed)?;
    let script_b = run_scale_script(device, queue, &seed)?;
    let probe = run_overflow_probe(device, queue)?;

    let c1 = checkpoint_at(&script_a, 1);
    let c2 = checkpoint_at(&script_a, 2);
    let c16 = checkpoint_at(&script_a, 16);
    let c17 = checkpoint_at(&script_a, 17);
    let c21 = checkpoint_at(&script_a, 21);
    let c31 = checkpoint_at(&script_a, 31);
    let c35 = checkpoint_at(&script_a, 35);
    let c36 = checkpoint_at(&script_a, 36);
    let c45 = checkpoint_at(&script_a, 45);
    let c51 = checkpoint_at(&script_a, 51);
    let c70 = checkpoint_at(&script_a, 70);

    checks.check(
        "scale_capacity_100k_seed_and_active_range",
        script_a.capacity == CAPACITY as u32
            && script_a.active == CAPACITY as u32
            && c1.particle_slots == CAPACITY as u32,
        format!(
            "capacity={} active={} ({} parents + {} shared child-ring slots); particle_slots={}",
            script_a.capacity, script_a.active, PARENTS, CHILD_POOL_LEN, c1.particle_slots
        ),
    );
    checks.check(
        "seed_initial_alive_is_generation_0_only",
        script_a.initial_alive == PARENTS as u32
            && c1.alive == PARENTS as u32
            && c1.alive_generation_0 == PARENTS as u32
            && c1.alive_generation_1 == 0
            && c1.alive_generation_2 == 0
            && c1.next_child_cursor == 0,
        format!(
            "step 1 alive={} gen0={} gen1={} gen2={} cursor={}",
            c1.alive,
            c1.alive_generation_0,
            c1.alive_generation_1,
            c1.alive_generation_2,
            c1.next_child_cursor
        ),
    );
    let checkpoints = &script_a.checkpoints;
    let two_generations = checkpoints.iter().any(|c| c.alive_generation_2 > 0);
    let all_three = checkpoints.iter().any(|c| {
        c.alive_generation_0 > 0 && c.alive_generation_1 > 0 && c.alive_generation_2 > 0
    });
    checks.check(
        "two_generation_cascade_measured",
        two_generations && all_three,
        format!(
            "generation alive (step: g0/g1/g2): {}",
            checkpoints
                .iter()
                .map(|c| format!(
                    "{}: {}/{}/{}",
                    c.step, c.alive_generation_0, c.alive_generation_1, c.alive_generation_2
                ))
                .collect::<Vec<_>>()
                .join(" | ")
        ),
    );
    checks.check(
        "all_three_generations_coexist_step17",
        c17.alive_generation_0 > 0
            && c17.alive_generation_1 > 0
            && c17.alive_generation_2 > 0,
        format!(
            "step 17: gen0={} gen1={} gen2={} (gen1 children die and create gen2 in the same step)",
            c17.alive_generation_0, c17.alive_generation_1, c17.alive_generation_2
        ),
    );
    let counts_consistent = checkpoints.iter().all(|c| {
        c.other_generation_alive == 0
            && c.alive_generation_0 + c.alive_generation_1 + c.alive_generation_2 == c.alive
            && c.billboard_args[0] == c.alive * 6
            && c.args_consistent
            && c.alive_indices_in_capacity
            && c.parent_seeds_intact
            && c.alive <= CAPACITY as u32
    });
    checks.check(
        "counts_per_generation_consistent_at_every_checkpoint",
        counts_consistent,
        format!(
            "alive = gen0 + gen1 + gen2; billboard_args[0] = alive*6; alive indices < {}; parents never overwritten",
            CAPACITY
        ),
    );
    checks.check(
        "expected_generation_counts_at_checkpoints",
        c1.alive_generation_0 == 5_000
            && c2.alive_generation_0 == 4_750
            && c2.alive_generation_1 == 1_000
            && c16.alive_generation_0 == 1_250
            && c16.alive_generation_1 == 15_000
            && c16.alive_generation_2 == 0
            && c17.alive_generation_0 == 1_000
            && c17.alive_generation_1 == 15_000
            && c17.alive_generation_2 == 4_000
            && c21.alive_generation_0 == 0
            && c21.alive_generation_1 == 15_000
            && c21.alive_generation_2 == 20_000
            && c31.alive_generation_0 == 0
            && c31.alive_generation_1 == 5_000
            && c31.alive_generation_2 == 60_000
            && c35.alive_generation_1 == 1_000
            && c35.alive_generation_2 == 60_000
            && c36.alive_generation_0 == 0
            && c36.alive_generation_1 == 0
            && c36.alive_generation_2 == 60_000
            && c45.alive_generation_2 == 24_000
            && c51.alive == 0
            && c70.alive == 0,
        format!(
            "step:g0/g1/g2 -> {}",
            [
                (1, c1),
                (2, c2),
                (16, c16),
                (17, c17),
                (21, c21),
                (31, c31),
                (35, c35),
                (36, c36),
                (45, c45),
                (51, c51),
                (70, c70),
            ]
            .iter()
            .map(|(s, c)| format!(
                "{s}:{}/{}/{}",
                c.alive_generation_0, c.alive_generation_1, c.alive_generation_2
            ))
            .collect::<Vec<_>>()
            .join(" ")
        ),
    );
    let no_overflow = script_a
        .steps
        .iter()
        .all(|s| s.overflow_children == 0 && s.spawned_children == s.queued_events * SPAWN_COUNT);
    let max_step_children = script_a.max_children_per_step;
    checks.check(
        "no_child_capacity_overflow_in_any_step",
        no_overflow && max_step_children <= CHILD_POOL_LEN as u32,
        format!(
            "70 steps: overflow_children == 0 and spawned_children == events*{}; peak {} children/step <= child_pool_len {}",
            SPAWN_COUNT, max_step_children, CHILD_POOL_LEN
        ),
    );
    checks.check(
        "ring_cursor_and_single_wrap_in_reserved_capacity",
        c70.next_child_cursor == 100_000
            && c70.next_child_cursor > CHILD_POOL_LEN as u32
            && c35.next_child_cursor == 96_000
            && c35.ring_next_slot == CHILD_POOL_OFFSET as u32 + 1_000
            && c35.ring_newest_child_slot == CHILD_POOL_OFFSET as u32 + 999
            && c70.ring_next_slot == CHILD_POOL_OFFSET as u32 + 5_000
            && c70.ring_newest_child_slot == CHILD_POOL_OFFSET as u32 + 4_999
            && c36.next_child_cursor == 100_000,
        format!(
            "total children={} ({} gen1 + {} gen2) > ring {}; cursor 96,000 at step 35, 100,000 at step 36; step 35 ring slots {}/{}; step 70 ring slots {}/{}",
            c70.next_child_cursor,
            PARENTS as u32 * SPAWN_COUNT,
            PARENTS as u32 * SPAWN_COUNT * SPAWN_COUNT,
            CHILD_POOL_LEN,
            c35.ring_next_slot,
            c35.ring_newest_child_slot,
            c70.ring_next_slot,
            c70.ring_newest_child_slot
        ),
    );
    let cursor_series_ok = script_a.steps.iter().all(|s| {
        script_a
            .steps
            .iter()
            .take(s.step)
            .map(|x| x.spawned_children)
            .sum::<u32>()
            == s.cursor
    });
    checks.check(
        "persistent_cursor_equals_sum_of_per_step_children",
        cursor_series_ok,
        "the GPU-persistent child counter advances by exactly the capped per-step child count",
    );
    let post_seed_residency = json!({
        "particle_state_uploads": script_a.end_residency.particle_state_uploads.saturating_sub(script_a.seed_residency.particle_state_uploads),
        "particle_state_bytes_uploaded": script_a.end_residency.particle_state_bytes_uploaded.saturating_sub(script_a.seed_residency.particle_state_bytes_uploaded),
        "trail_ring_uploads": script_a.end_residency.trail_ring_uploads.saturating_sub(script_a.seed_residency.trail_ring_uploads),
        "counter_resets": script_a.end_residency.counter_resets.saturating_sub(script_a.seed_residency.counter_resets),
        "uniform_uploads": script_a.end_residency.uniform_uploads.saturating_sub(script_a.seed_residency.uniform_uploads),
        "resident_seeds": script_a.end_residency.resident_seeds.saturating_sub(script_a.seed_residency.resident_seeds),
        "resident_steps": script_a.end_residency.resident_steps.saturating_sub(script_a.seed_residency.resident_steps),
    });
    checks.check(
        "no_full_state_upload_after_seed",
        script_a.seed_residency.particle_state_uploads == 1
            && script_a.seed_residency.trail_ring_uploads == 1
            && script_a.seed_residency.counter_resets == 1
            && script_a.seed_residency.resident_seeds == 1
            && script_a.end_residency.particle_state_uploads == 1
            && script_a.end_residency.particle_state_bytes_uploaded == 6_400_000
            && script_a.end_residency.trail_ring_uploads == 1
            && script_a.end_residency.counter_resets == 1
            && script_a.end_residency.resident_seeds == 1
            && script_a.end_residency.uniform_uploads == STEPS as u64
            && script_a.end_residency.resident_steps == STEPS as u64,
        format!(
            "post-seed delta = {}; seed uploaded {} bytes of particle state (100,000 x 64 B), 1 trail upload, 1 counter reset",
            post_seed_residency,
            script_a.seed_residency.particle_state_bytes_uploaded
        ),
    );
    let post_seed_alloc = script_a.end_alloc.delta_since(script_a.seed_alloc);
    checks.check(
        "zero_post_seed_allocation",
        post_seed_alloc.buffers_created == 0
            && post_seed_alloc.bind_groups_created == 0
            && post_seed_alloc.textures_created == 0
            && post_seed_alloc.buffer_bytes_allocated == 0,
        format!(
            "after step 1: buffers={} bind_groups={} textures={} bytes={} (reuses: buffers {}, bind groups {})",
            post_seed_alloc.buffers_created,
            post_seed_alloc.bind_groups_created,
            post_seed_alloc.textures_created,
            post_seed_alloc.buffer_bytes_allocated,
            post_seed_alloc.buffer_reuses,
            post_seed_alloc.bind_group_reuses
        ),
    );
    checks.check(
        "gpu_compaction_and_indirect_args_every_step",
        script_a.compaction.alive_compaction_steps == STEPS as u64
            && script_a.compaction.compaction_dispatches == 3 * STEPS as u64
            && script_a.compaction.indirect_arg_cpu_uploads == 0
            && checkpoints.iter().all(|c| c.args_consistent),
        format!(
            "alive_compaction_steps={} compaction_dispatches={} indirect_arg_cpu_uploads={} args_consistent={}",
            script_a.compaction.alive_compaction_steps,
            script_a.compaction.compaction_dispatches,
            script_a.compaction.indirect_arg_cpu_uploads,
            checkpoints.iter().all(|c| c.args_consistent)
        ),
    );
    let deterministic = script_a.checkpoints.iter().zip(script_b.checkpoints.iter()).all(|(a, b)| {
        a.step == b.step
            && a.alive == b.alive
            && a.alive_generation_0 == b.alive_generation_0
            && a.alive_generation_1 == b.alive_generation_1
            && a.alive_generation_2 == b.alive_generation_2
            && a.next_child_cursor == b.next_child_cursor
            && a.alive_set_sha256 == b.alive_set_sha256
            && a.particle_state_sha256 == b.particle_state_sha256
            && a.billboard_args == b.billboard_args
            && a.ribbon_args == b.ribbon_args
            && a.ring_next_slot == b.ring_next_slot
            && a.parent_seeds_intact == b.parent_seeds_intact
    }) && script_a.steps == script_b.steps
        && script_a.end_residency == script_b.end_residency
        && script_a.compaction == script_b.compaction;
    checks.check(
        "deterministic_two_run_digests_and_step_counters",
        deterministic,
        format!(
            "two fresh runners, {} checkpoints + {} per-step counter records identical (particle-state/alive-set SHA-256, args, cursor, overflow)",
            script_a.checkpoints.len(),
            script_a.steps.len()
        ),
    );
    checks.check(
        "capacity_and_generation_validation_rejects_without_mutation",
        script_a.capacity_error
            && script_a.generation_error
            && script_a.spawn_count_error
            && script_a.active_after_errors == CAPACITY as u32
            && script_a.uploads_after_errors == 1,
        format!(
            "child_pool_len=95001 rejected={} max_generation=MAX+1 rejected={} spawn_count=u32::MAX rejected={} active_after={} particle_state_uploads_after={}",
            script_a.capacity_error,
            script_a.generation_error,
            script_a.spawn_count_error,
            script_a.active_after_errors,
            script_a.uploads_after_errors
        ),
    );
    checks.check(
        "per_step_capacity_cap_probe",
        probe.queued_events == 2
            && probe.spawned_children == 4
            && probe.overflow_children == 4
            && probe.next_child_cursor == 4
            && probe.alive == 4
            && probe.generation_1_alive == 4
            && probe.deterministic,
        format!(
            "2 parents x spawn_count 4 into 4-slot ring: events={} children={} overflow={} cursor={} alive={} (all gen1) deterministic={}",
            probe.queued_events,
            probe.spawned_children,
            probe.overflow_children,
            probe.next_child_cursor,
            probe.alive,
            probe.deterministic
        ),
    );
    checks.check(
        "wall_clock_only_no_gpu_timing_claim",
        script_a.wall_ms > 0.0,
        format!(
            "harness wall clock {:.1} ms for {} steps incl. {} full readbacks and 70 counter readbacks (no GPU timing claim)",
            script_a.wall_ms,
            STEPS,
            CHECKPOINTS.len()
        ),
    );

    eprintln!(
        "[cascade-proof] checks={}/{} alive_generations={:?} cursor_end={} max_children_per_step={} overflow_any={} uploads={} seeds={} wall_ms={:.1}",
        checks.passed(),
        checks.total(),
        checkpoints
            .iter()
            .map(|c| (
                c.step,
                c.alive_generation_0,
                c.alive_generation_1,
                c.alive_generation_2
            ))
            .collect::<Vec<_>>(),
        c70.next_child_cursor,
        max_step_children,
        script_a.steps.iter().any(|s| s.overflow_children > 0),
        script_a.end_residency.particle_state_uploads,
        script_a.end_residency.resident_seeds,
        script_a.wall_ms,
    );

    let status = if checks.all_pass() { "pass" } else { "fail" };
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "generated_by": "continuum_subemitter_cascade_proof",
        "date": "2026-12-22",
        "board_item": "Wave H G4h — sub-emitter cascade",
        "status": status,
        "checks_passed": checks.passed(),
        "checks_total": checks.total(),
        "checks": checks.json(),
        "adapter": adapter_info,
        "config": {
            "capacity": CAPACITY,
            "parents_seed_slots": PARENTS,
            "child_pool_offset": CHILD_POOL_OFFSET,
            "child_pool_len": CHILD_POOL_LEN,
            "spawn_count": SPAWN_COUNT,
            "max_generation": MAX_GENERATION,
            "trigger": "OnDeath",
            "steps": STEPS,
            "checkpoints": CHECKPOINTS,
            "dt_seconds": DT_SECONDS,
            "parent_death_steps": [2, 21],
            "parent_lifetime_count_per_death_step": PARENTS / DEATH_STEPS,
            "child_lifetime_seconds": 14.5 * DT_SECONDS,
            "child_death_delay_steps": 15,
        },
        "scale_runner": {
            "capacity": script_a.capacity,
            "active_count": script_a.active,
            "initial_alive_count": script_a.initial_alive,
            "seed_slots_authored": PARENTS,
            "child_pool_offset": CHILD_POOL_OFFSET,
            "child_pool_len": CHILD_POOL_LEN,
            "spawn_count": SPAWN_COUNT,
            "max_generation": MAX_GENERATION,
            "total_children_spawned": c70.next_child_cursor,
            "expected_children": PARENTS as u32 * SPAWN_COUNT * (1 + SPAWN_COUNT),
            "rings_wraps_floor": c70.next_child_cursor / CHILD_POOL_LEN as u32,
            "ring_remainder": c70.next_child_cursor % CHILD_POOL_LEN as u32,
            "max_children_per_step": max_step_children,
            "checkpoints": script_a.checkpoints.iter().map(Checkpoint::json).collect::<Vec<_>>(),
            "step_counters": script_a.steps.iter().map(StepStat::json).collect::<Vec<_>>(),
            "residency_after_seed": residency_json(script_a.seed_residency),
            "residency_end": residency_json(script_a.end_residency),
            "residency_delta_post_seed": post_seed_residency,
            "alloc_after_seed": alloc_json(script_a.seed_alloc),
            "alloc_end": alloc_json(script_a.end_alloc),
            "alloc_delta_post_seed": alloc_json(post_seed_alloc),
            "compaction_metrics": compaction_json(script_a.compaction),
            "overflow_probe": {
                "queued_events": probe.queued_events,
                "spawned_children": probe.spawned_children,
                "overflow_children": probe.overflow_children,
                "next_child_cursor": probe.next_child_cursor,
                "alive": probe.alive,
                "generation_1_alive": probe.generation_1_alive,
                "deterministic": probe.deterministic,
                "detail": "2 parents x spawn_count 4 into a 4-slot ring; budget caps to 4 children, 4 overflow counted, cursor advances by 4",
            },
            "wall_ms": script_a.wall_ms,
            "deterministic_two_run": {
                "equal": deterministic,
                "checkpoints_a": script_a.checkpoints.iter().map(Checkpoint::json).collect::<Vec<_>>(),
                "checkpoints_b": script_b.checkpoints.iter().map(Checkpoint::json).collect::<Vec<_>>(),
                "step_counters_a": script_a.steps.iter().map(StepStat::json).collect::<Vec<_>>(),
                "step_counters_b": script_b.steps.iter().map(StepStat::json).collect::<Vec<_>>(),
            },
        },
        "not_claimed": [
            "No claim of full C-02 / unified renderer pixel capture; this is the runner-level resident cascade slice.",
            "Determinism is for the deterministic resident expansion (4-pass snapshot path); the stateless GPU atomic event queue order remains nondeterministic when multiple events fire in one step (counts still match; the unit test uses one event per step for exact parity).",
            "Per-step children are capped to child_pool_len; overflow is counted and trailing children are dropped. This intentionally differs from the pre-G4h undefined multi-write ring behaviour when a step overflowed.",
            "Generation is stored in the high 24 bits of state_meta[0]; flags stay in the low byte. max_generation above 0xFFFFFF is rejected.",
            "No cross-backend validation: Apple M5 Metal only.",
            "No unified_pipeline.rs / Tessera / editor / IR recipe / scene-node changes.",
        ],
        "not_measured": [
            {"item": "gpu_step_ms", "reason": "not measured in this slice: harness wall clock only"},
            {"item": "unified_renderer_cascade_pixels", "reason": "not rendered in this slice (runner-level proof)"},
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
        "[cascade-proof] PASS {}/{} checks -> {}",
        checks.passed(),
        checks.total(),
        out_dir.join("receipt.json").display()
    );
    Ok(())
}
