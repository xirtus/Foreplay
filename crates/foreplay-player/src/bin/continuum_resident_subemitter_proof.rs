// SPDX-License-Identifier: MPL-2.0
//! Continuum resident sub-emitter proof (Wave G G4e).
//!
//! Wave F G4d made the resident runner accept explicit spawn batches / GPU burst descriptors
//! after a seed. This proof closes the G4e gap: the resident step itself now consumes
//! sub-emitter events (parent death / collision) and spawns children **into the reserved child
//! pool**, on the GPU, without any full-state upload.
//!
//! What is proven here (one 100,000-slot runner script, run twice from fresh runners):
//! * `capacity = 100,000`, 60,000 seeded parents + 40,000 child-pool slots reserved in the same
//!   resident capacity (`child_pool_offset = 60,000`, `child_pool_len = 40,000`). The seed
//!   extends the active/compaction range to cover the pool exactly once.
//! * `OnDeath` parents (staggered lifetimes 0.4–1.9 s, dt = 1/60 s, 120 steps) die across the
//!   run; each death queues one GPU event and spawns `spawn_count = 2` children, so the run
//!   spawns 120,000 children in total into a 40,000-slot ring → the ring wraps ~3×, yet only
//!   slots `[60,000..100,000)` are ever written and parent slots keep their authored seeds.
//! * Per-generation counts at 7 checkpoints: generation 0 (parents alive) + generation 1
//!   (children alive) = compacted alive count; cumulative cursor = 2 × parents dead.
//! * Alive-list head/trail, trail-list head/trail, and ring head (next-write slot) / newest
//!   child slot probes with particle values.
//! * `particle_state_uploads == 1` (the seed), `resident_seeds == 1`, `counter_resets == 1`,
//!   `uniform_uploads == 120` — no full-state upload after the seed. Every post-seed step
//!   allocates no buffer / bind group / texture bytes.
//! * `alive_compaction_steps == 120`, `compaction_dispatches == 360`,
//!   `indirect_arg_cpu_uploads == 0` — alive list + both indirect args are refreshed on GPU
//!   every step and include the fresh children.
//! * Capacity rejection: a child pool ending past `resident_capacity` returns an error and
//!   leaves the active count / upload counters untouched.
//! * Two fresh runners produce identical checkpoint digests (particle state, alive index set,
//!   trail index set, indirect args, counters, cursor, probes).
//!
//! The stateless oracle (`run` / `run_with_readback` with its atomic event queue and the CPU
//! reference) is untouched; the unit tests compare the resident deterministic expansion with
//! `step_advanced_particles_cpu` step by step.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_resident_subemitter_proof -- \
//!       --out docs/design/continuum-resident-subemitter-v1

#![forbid(unsafe_code)]
#![recursion_limit = "512"]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_render::gpu_particles_advanced::{
    AdvancedGpuParticle, AdvancedParticleSimInput, AdvancedParticlesGpuRunner,
    ParticleCompactionMetrics, ParticleResidencyMetrics, RibbonTrailMesh, SubEmitterConfig,
    SubEmitterTrigger,
};
use foreplay_render::{GpuAllocMetrics, WgpuRenderDevice};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.resident-subemitter-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.resident-subemitter-manifest/v1";
const DT_SECONDS: f32 = 1.0 / 60.0;

const SCALE_CAPACITY: usize = 100_000;
const SCALE_PARENTS: usize = 60_000;
const CHILD_POOL_OFFSET: usize = 60_000;
const CHILD_POOL_LEN: usize = 40_000;
const SPAWN_COUNT: u32 = 2;
const SCALE_STEPS: usize = 120;
const SCALE_CHECKPOINTS: [usize; 7] = [1, 20, 30, 45, 60, 90, 120];

const USAGE: &str = "\
continuum_resident_subemitter_proof — resident sub-emitter events on the GPU (Wave G G4e)

USAGE:
    continuum_resident_subemitter_proof [--out <dir>] [--seed <u64>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json + manifest.json
                     (default: docs/design/continuum-resident-subemitter-v1)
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

/// 60,000 parents with staggered lifetimes `[0.4, 1.9]` s + a 40,000-slot child ring reserved
/// behind them (`resident_capacity = 100,000`). Every parent dies exactly once → 120,000
/// children total (2 per death), 3 ring wraps.
fn build_scale_seed(seed: u64) -> AdvancedParticleSimInput {
    let mut state = seed;
    let mut particles = Vec::with_capacity(SCALE_PARENTS);
    for i in 0..SCALE_PARENTS {
        let x = lerp(-1.45, 1.45, unit(&mut state));
        let y = lerp(-0.15, 1.35, unit(&mut state));
        let z = lerp(-0.45, 0.55, unit(&mut state));
        let vx = (unit(&mut state) - 0.5) * 0.5;
        let vy = 0.08 + (unit(&mut state) - 0.5) * 0.35;
        let vz = (unit(&mut state) - 0.5) * 0.3;
        let lifetime = lerp(0.4, 1.9, unit(&mut state));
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
    sim.sub_emitter = Some(SubEmitterConfig {
        trigger: SubEmitterTrigger::OnDeath,
        spawn_count: SPAWN_COUNT,
        inherit_velocity: 0.35,
        speed_spread: 2.0,
        child_lifetime: 3.0,
        child_radius: 0.03,
        child_color: [0.2, 0.85, 0.45],
        child_pool_offset: CHILD_POOL_OFFSET as u32,
        child_pool_len: CHILD_POOL_LEN as u32,
        max_generation: 1,
    });
    sim
}

// ------------------------------------------------------------------------------------------
// Checkpoint capture
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[derive(Clone, Copy, Debug, Default)]
struct Probe {
    alive: bool,
    age: f32,
    lifetime: f32,
    seed: u32,
    radius: f32,
    color: [f32; 3],
}

fn probe_slot(particles: &[AdvancedGpuParticle], slot: usize) -> Probe {
    particles.get(slot).map_or(Probe::default(), |p| Probe {
        alive: p.is_alive(),
        age: p.pos_age[3],
        lifetime: p.vel_life[3],
        seed: p.state_meta[1],
        radius: p.color_size[3],
        color: [p.color_size[0], p.color_size[1], p.color_size[2]],
    })
}

fn probe_json(p: Probe) -> Value {
    json!({
        "alive": p.alive,
        "age": p.age,
        "lifetime": p.lifetime,
        "seed": p.seed,
        "radius": p.radius,
        "color": p.color,
    })
}

#[derive(Clone, Debug)]
struct Checkpoint {
    step: usize,
    alive: u32,
    trail: u32,
    billboard_args: [u32; 4],
    ribbon_args: [u32; 4],
    args_consistent: bool,
    particle_slots: u32,
    parent_alive: u32,
    child_alive: u32,
    queued_events: u32,
    children_this_step: u32,
    parent_deaths: u32,
    next_child_cursor: u32,
    alive_set_sha256: String,
    trail_set_sha256: String,
    particle_state_sha256: String,
    alive_head: Option<u32>,
    alive_trail: Option<u32>,
    trail_head: Option<u32>,
    trail_trail: Option<u32>,
    ring_next_slot: u32,
    ring_newest_slot: u32,
    ring_next_probe: Probe,
    ring_newest_probe: Probe,
    pool_first_probe: Probe,
    pool_last_probe: Probe,
    parent_seeds_intact: bool,
}

fn checkpoint_json(c: &Checkpoint) -> Value {
    json!({
        "step": c.step,
        "alive_count": c.alive,
        "trail_count": c.trail,
        "billboard_args": c.billboard_args,
        "ribbon_args": c.ribbon_args,
        "args_consistent": c.args_consistent,
        "particle_slots": c.particle_slots,
        "generation_0_parents_alive": c.parent_alive,
        "generation_1_children_alive": c.child_alive,
        "queued_spawn_events_this_step": c.queued_events,
        "spawned_children_this_step": c.children_this_step,
        "parent_deaths_this_step": c.parent_deaths,
        "next_child_cursor": c.next_child_cursor,
        "alive_index_set_sha256": c.alive_set_sha256,
        "trail_index_set_sha256": c.trail_set_sha256,
        "particle_state_sha256": c.particle_state_sha256,
        "alive_head_slot": c.alive_head,
        "alive_trail_slot": c.alive_trail,
        "trail_head_slot": c.trail_head,
        "trail_trail_slot": c.trail_trail,
        "ring_next_slot": c.ring_next_slot,
        "ring_newest_child_slot": c.ring_newest_slot,
        "ring_next_probe": probe_json(c.ring_next_probe),
        "ring_newest_child_probe": probe_json(c.ring_newest_probe),
        "pool_first_slot_60000_probe": probe_json(c.pool_first_probe),
        "pool_last_slot_99999_probe": probe_json(c.pool_last_probe),
        "parent_slots_unchanged": c.parent_seeds_intact,
    })
}

struct ScaleScript {
    checkpoints: Vec<Checkpoint>,
    seed_residency: ParticleResidencyMetrics,
    end_residency: ParticleResidencyMetrics,
    seed_alloc: GpuAllocMetrics,
    end_alloc: GpuAllocMetrics,
    compaction: ParticleCompactionMetrics,
    capacity: u32,
    active: u32,
    capacity_after_error: u32,
    overflow_error: bool,
    uploads_after_error: u64,
    max_children_per_step_schedule: u32,
    initial_alive: u32,
    walk_ms: f64,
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

fn run_scale_script(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    seed: &AdvancedParticleSimInput,
) -> Result<ScaleScript, Box<dyn Error>> {
    let t0 = Instant::now();
    let mut runner = AdvancedParticlesGpuRunner::new(device, None);
    let mut checkpoints = Vec::new();
    let mut seed_residency = ParticleResidencyMetrics::default();
    let mut seed_alloc = GpuAllocMetrics::default();
    let mut initial_alive = 0u32;

    for step in 1..=SCALE_STEPS {
        let do_readback = SCALE_CHECKPOINTS.contains(&step);
        let out = if do_readback {
            runner.step_resident_with_readback(device, queue, seed)?
        } else {
            runner.step_resident(device, queue, seed)?
        };
        if step == 1 {
            seed_residency = runner.residency_metrics();
            initial_alive = out.particles.iter().filter(|p| p.is_alive()).count() as u32;
        }
        if !do_readback {
            continue;
        }
        let rb = runner.read_compaction_state(device, queue)?;
        let parents = &out.particles[..SCALE_PARENTS];
        let children = &out.particles[CHILD_POOL_OFFSET..CHILD_POOL_OFFSET + CHILD_POOL_LEN];
        let parent_alive = parents.iter().filter(|p| p.is_alive()).count() as u32;
        let child_alive = children.iter().filter(|p| p.is_alive()).count() as u32;
        let parent_seeds_intact = parents
            .iter()
            .zip(seed.particles.iter())
            .all(|(got, want)| got.state_meta[1] == want.state_meta[1]);
        let cursor = out.next_child_cursor;
        let ring_next_slot = CHILD_POOL_OFFSET as u32 + (cursor % CHILD_POOL_LEN as u32);
        let ring_newest_slot = CHILD_POOL_OFFSET as u32
            + ((u64::from(cursor) + CHILD_POOL_LEN as u64 - 1) % CHILD_POOL_LEN as u64) as u32;
        checkpoints.push(Checkpoint {
            step,
            alive: rb.alive_count(),
            trail: rb.trail_count(),
            billboard_args: rb.billboard_args,
            ribbon_args: rb.ribbon_args,
            args_consistent: rb.args_consistent(),
            particle_slots: rb.particle_slots,
            parent_alive,
            child_alive,
            queued_events: out.queued_spawn_events,
            children_this_step: out.spawned_children,
            parent_deaths: out.parent_deaths,
            next_child_cursor: cursor,
            alive_set_sha256: sha256_hex(bytemuck::cast_slice::<u32, u8>(&rb.alive_indices)),
            trail_set_sha256: sha256_hex(bytemuck::cast_slice::<u32, u8>(&rb.trail_indices)),
            particle_state_sha256: sha256_hex(bytemuck::cast_slice::<AdvancedGpuParticle, u8>(
                &out.particles,
            )),
            alive_head: rb.alive_indices.first().copied(),
            alive_trail: rb.alive_indices.last().copied(),
            trail_head: rb.trail_indices.first().copied(),
            trail_trail: rb.trail_indices.last().copied(),
            ring_next_slot,
            ring_newest_slot,
            ring_next_probe: probe_slot(&out.particles, ring_next_slot as usize),
            ring_newest_probe: probe_slot(&out.particles, ring_newest_slot as usize),
            pool_first_probe: probe_slot(&out.particles, CHILD_POOL_OFFSET),
            pool_last_probe: probe_slot(&out.particles, SCALE_CAPACITY - 1),
            parent_seeds_intact,
        });
        if step == 1 {
            // After the first checkpoint readback: the harness staging buffers (compaction
            // list/args copies) exist from here on and must not be counted as per-step allocs.
            seed_alloc = runner.metrics();
        }
    }

    let end_residency = runner.residency_metrics();
    let end_alloc = runner.metrics();
    let compaction = runner.compaction_metrics();
    let capacity = runner.resident_capacity();
    let active = runner.resident_active_count();

    // A child pool ending past the reserved capacity must be rejected without state change.
    let mut bad = seed.clone();
    let bad_sub = SubEmitterConfig {
        child_pool_len: (CHILD_POOL_LEN + 1) as u32,
        ..seed.sub_emitter.expect("sub emitter")
    };
    bad.sub_emitter = Some(bad_sub);
    let overflow_error = runner
        .step_resident_with_readback(device, queue, &bad)
        .is_err();
    let capacity_after_error = runner.resident_active_count();
    let uploads_after_error = runner.residency_metrics().particle_state_uploads;

    // Deterministic death schedule (from the seed's lifetimes): the maximum number of children
    // a single step can spawn must fit the child pool (collision-free deterministic ring write).
    let mut per_step = vec![0u32; SCALE_STEPS + 2];
    for p in &seed.particles {
        let death_step = (p.vel_life[3] / DT_SECONDS).ceil() as usize;
        per_step[death_step.min(SCALE_STEPS + 1)] += 1;
    }
    let max_children_per_step_schedule =
        per_step.iter().copied().max().unwrap_or(0) * SPAWN_COUNT;

    Ok(ScaleScript {
        checkpoints,
        seed_residency,
        end_residency,
        seed_alloc,
        end_alloc,
        compaction,
        capacity,
        active,
        capacity_after_error,
        overflow_error,
        uploads_after_error,
        max_children_per_step_schedule,
        initial_alive,
        walk_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn checkpoint_at(s: &ScaleScript, step: usize) -> &Checkpoint {
    s.checkpoints
        .iter()
        .find(|c| c.step == step)
        .expect("checkpoint")
}

fn digest_series_equal(a: &[Checkpoint], b: &[Checkpoint]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.step == y.step
                && x.alive == y.alive
                && x.trail == y.trail
                && x.parent_alive == y.parent_alive
                && x.child_alive == y.child_alive
                && x.queued_events == y.queued_events
                && x.children_this_step == y.children_this_step
                && x.parent_deaths == y.parent_deaths
                && x.next_child_cursor == y.next_child_cursor
                && x.alive_set_sha256 == y.alive_set_sha256
                && x.trail_set_sha256 == y.trail_set_sha256
                && x.particle_state_sha256 == y.particle_state_sha256
                && x.billboard_args == y.billboard_args
                && x.ribbon_args == y.ribbon_args
                && x.ring_newest_slot == y.ring_newest_slot
                && x.ring_next_slot == y.ring_next_slot
                && x.ring_newest_probe.seed == y.ring_newest_probe.seed
                && x.ring_next_probe.seed == y.ring_next_probe.seed
                && x.parent_seeds_intact == y.parent_seeds_intact
        })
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
    seed: u64,
}

fn parse_args() -> Result<Args, String> {
    let mut out = PathBuf::from("docs/design/continuum-resident-subemitter-v1");
    let mut repo_root = PathBuf::from(".");
    let mut seed = 20_261_221u64;
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || -> Result<String, String> {
            it.next().ok_or_else(|| format!("missing value for {arg}"))
        };
        match arg.as_str() {
            "--out" => out = PathBuf::from(value()?),
            "--repo-root" => repo_root = PathBuf::from(value()?),
            "--seed" => seed = value()?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    Ok(Args {
        out,
        repo_root,
        seed,
    })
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
        "crates/foreplay-player/src/bin/continuum_resident_subemitter_proof.rs",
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
        "generated_by": "continuum_resident_subemitter_proof",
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

// ------------------------------------------------------------------------------------------
// main
// ------------------------------------------------------------------------------------------

fn main() {
    if let Err(err) = run() {
        eprintln!("continuum_resident_subemitter_proof failed: {err}");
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

    let seed = build_scale_seed(args.seed);
    let script_a = run_scale_script(device, queue, &seed)?;
    let script_b = run_scale_script(device, queue, &seed)?;

    let c1 = checkpoint_at(&script_a, 1);
    let c20 = checkpoint_at(&script_a, 20);
    let c30 = checkpoint_at(&script_a, 30);
    let c45 = checkpoint_at(&script_a, 45);
    let c60 = checkpoint_at(&script_a, 60);
    let c90 = checkpoint_at(&script_a, 90);
    let c120 = checkpoint_at(&script_a, 120);

    // ----- allocation / upload deltas after the seed -----
    let post_seed_alloc = script_a.end_alloc.delta_since(script_a.seed_alloc);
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
        "scale_capacity_100k_seed_and_active_range",
        script_a.capacity == SCALE_CAPACITY as u32
            && script_a.active == SCALE_CAPACITY as u32
            && c1.particle_slots == SCALE_CAPACITY as u32,
        format!(
            "capacity={} active={} ({} parents + {} reserved child-pool slots); particle_slots={}",
            script_a.capacity, script_a.active, SCALE_PARENTS, CHILD_POOL_LEN, c1.particle_slots
        ),
    );
    checks.check(
        "seed_initial_alive_count",
        script_a.initial_alive == SCALE_PARENTS as u32 && c1.alive == SCALE_PARENTS as u32,
        format!(
            "step 1 alive={} (all {} parents; child pool dead at seed) args={:?}",
            c1.alive, SCALE_PARENTS, c1.billboard_args
        ),
    );
    checks.check(
        "generations_start_empty",
        c1.parent_alive == SCALE_PARENTS as u32
            && c1.child_alive == 0
            && c1.queued_events == 0
            && c1.next_child_cursor == 0,
        format!(
            "step 1 gen0(parents alive)={} gen1(children alive)={} events={} cursor={}",
            c1.parent_alive, c1.child_alive, c1.queued_events, c1.next_child_cursor
        ),
    );

    let gen_consistent = script_a.checkpoints.iter().all(|c| {
        c.parent_alive + c.child_alive == c.alive
            && c.billboard_args[0] == c.alive * 6
            && c.ribbon_args[0] == c.trail * 6
            && c.args_consistent
            && c.next_child_cursor == SPAWN_COUNT * (SCALE_PARENTS as u32 - c.parent_alive)
            && c.children_this_step == c.queued_events * SPAWN_COUNT
    });
    checks.check(
        "counts_per_generation_consistent_at_every_checkpoint",
        gen_consistent,
        format!(
            "per checkpoint (step: gen0 parents alive + gen1 children alive = alive; events→children; cursor): {}",
            script_a
                .checkpoints
                .iter()
                .map(|c| format!(
                    "{}: {}+{}={} ; {}→{} ; cursor={}",
                    c.step, c.parent_alive, c.child_alive, c.alive, c.queued_events,
                    c.children_this_step, c.next_child_cursor
                ))
                .collect::<Vec<_>>()
                .join(" | ")
        ),
    );
    checks.check(
        "children_spawned_and_generation_1_ring_full_by_end",
        script_a
            .checkpoints
            .iter()
            .any(|c| c.queued_events > 0 && c.children_this_step > 0)
            && c120.parent_alive == 0
            && c120.next_child_cursor == (SCALE_PARENTS as u32) * SPAWN_COUNT
            && c120.child_alive == CHILD_POOL_LEN as u32
            && c120.alive == CHILD_POOL_LEN as u32
            && c120.queued_events == 0,
        format!(
            "step 120: gen0 alive={} gen1 alive={} cursor={} (={} children over run, {} pool slots), alive={}, final-step events={} (all parents already expired)",
            c120.parent_alive, c120.child_alive, c120.next_child_cursor,
            SCALE_PARENTS as u32 * SPAWN_COUNT, CHILD_POOL_LEN, c120.alive, c120.queued_events
        ),
    );
    let mid = [c20, c30, c45, c60, c90]
        .iter()
        .any(|c| c.queued_events > 0 && c.children_this_step > 0 && c.next_child_cursor > 0);
    checks.check(
        "death_events_spawn_children_mid_run",
        mid,
        format!(
            "cursors: {}",
            script_a
                .checkpoints
                .iter()
                .map(|c| (c.step, c.next_child_cursor, c.queued_events))
                .collect::<Vec<_>>()
                .iter()
                .map(|(s, cur, ev)| format!("step{s}: cursor={cur} events={ev}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    );
    let ring_wrap_events = c120.next_child_cursor > CHILD_POOL_LEN as u32;
    checks.check(
        "child_ring_wrapped_without_growing_capacity",
        ring_wrap_events
            && c90.next_child_cursor > CHILD_POOL_LEN as u32
            && c120.next_child_cursor == (SCALE_PARENTS as u32) * SPAWN_COUNT,
        format!(
            "cursor={} > pool_len={} after {} steps ({} wraps), capacity stays {}",
            c120.next_child_cursor,
            CHILD_POOL_LEN,
            SCALE_STEPS,
            c120.next_child_cursor / CHILD_POOL_LEN as u32,
            script_a.capacity
        ),
    );
    checks.check(
        "no_full_state_upload_after_seed",
        script_a.end_residency.particle_state_uploads == 1
            && script_a.end_residency.particle_state_bytes_uploaded
                == (SCALE_CAPACITY * 64) as u64
            && script_a.end_residency.resident_seeds == 1
            && script_a.end_residency.trail_ring_uploads == 1
            && script_a.end_residency.counter_resets == 1
            && post_seed_residency["particle_state_uploads"] == 0
            && post_seed_residency["particle_state_bytes_uploaded"] == 0
            && post_seed_residency["trail_ring_uploads"] == 0
            && post_seed_residency["counter_resets"] == 0
            && post_seed_residency["resident_seeds"] == 0
            && post_seed_residency["uniform_uploads"] == (SCALE_STEPS - 1) as u64,
        format!(
            "state uploads={} bytes={} at seed only; seeds={} trail_uploads={} counter_resets={}; post-seed state uploads={} bytes={} uniforms={}",
            script_a.end_residency.particle_state_uploads,
            script_a.end_residency.particle_state_bytes_uploaded,
            script_a.end_residency.resident_seeds,
            script_a.end_residency.trail_ring_uploads,
            script_a.end_residency.counter_resets,
            post_seed_residency["particle_state_uploads"],
            post_seed_residency["particle_state_bytes_uploaded"],
            post_seed_residency["uniform_uploads"]
        ),
    );
    checks.check(
        "post_seed_zero_gpu_allocation",
        post_seed_alloc.buffers_created == 0
            && post_seed_alloc.textures_created == 0
            && post_seed_alloc.bind_groups_created == 0
            && post_seed_alloc.buffer_bytes_allocated == 0,
        format!(
            "post-seed delta: buffers={} bind_groups={} textures={} bytes={}",
            post_seed_alloc.buffers_created,
            post_seed_alloc.bind_groups_created,
            post_seed_alloc.textures_created,
            post_seed_alloc.buffer_bytes_allocated
        ),
    );
    checks.check(
        "compaction_and_indirect_args_every_step_on_gpu",
        script_a.compaction.alive_compaction_steps == SCALE_STEPS as u64
            && script_a.compaction.compaction_dispatches == (SCALE_STEPS * 3) as u64
            && script_a.compaction.indirect_arg_cpu_uploads == 0
            && script_a.checkpoints.iter().all(|c| c.args_consistent),
        format!(
            "compaction steps={} dispatches={} indirect_arg_cpu_uploads={} readbacks={}; args_consistent all {} checkpoints",
            script_a.compaction.alive_compaction_steps,
            script_a.compaction.compaction_dispatches,
            script_a.compaction.indirect_arg_cpu_uploads,
            script_a.compaction.compaction_readbacks,
            script_a.checkpoints.len()
        ),
    );
    checks.check(
        "no_writes_outside_child_pool_parents_intact",
        script_a.checkpoints.iter().all(|c| c.parent_seeds_intact),
        format!(
            "all {} parent slots keep authored seeds at all {} checkpoints; children only in [{}..{})",
            SCALE_PARENTS,
            script_a.checkpoints.len(),
            CHILD_POOL_OFFSET,
            CHILD_POOL_OFFSET + CHILD_POOL_LEN
        ),
    );
    checks.check(
        "per_step_children_fit_child_pool",
        script_a.max_children_per_step_schedule <= CHILD_POOL_LEN as u32
            && script_a
                .checkpoints
                .iter()
                .all(|c| c.children_this_step <= CHILD_POOL_LEN as u32),
        format!(
            "deterministic death schedule max children/step = {} <= child_pool_len {}",
            script_a.max_children_per_step_schedule, CHILD_POOL_LEN
        ),
    );
    checks.check(
        "child_pool_capacity_overflow_rejected_without_state_change",
        script_a.overflow_error
            && script_a.capacity_after_error == script_a.active
            && script_a.uploads_after_error == 1,
        format!(
            "child_pool_len {} (+1) rejected={} active before/after={}/{} particle_state_uploads after={}",
            CHILD_POOL_LEN,
            script_a.overflow_error,
            script_a.active,
            script_a.capacity_after_error,
            script_a.uploads_after_error
        ),
    );
    let newest_ok = c120.ring_newest_probe.alive
        && c120.ring_newest_probe.seed != 0
        && (c120.ring_newest_probe.lifetime - 3.0).abs() < 1e-6
        && (c120.ring_newest_probe.radius - 0.03).abs() < 1e-6
        && c120.ring_newest_slot >= CHILD_POOL_OFFSET as u32
        && c120.ring_newest_slot < SCALE_CAPACITY as u32
        && c120.alive_head.is_some()
        && c120.alive_trail.is_some();
    checks.check(
        "head_trail_probe_values",
        newest_ok,
        format!(
            "step 120 alive head={:?} trail={:?} (alive_count={}); trail head={:?} trail={:?}; ring next_slot={} (probe seed={}) newest_child_slot={} (alive={}, seed={}, lifetime={}, radius={})",
            c120.alive_head,
            c120.alive_trail,
            c120.alive,
            c120.trail_head,
            c120.trail_trail,
            c120.ring_next_slot,
            c120.ring_next_probe.seed,
            c120.ring_newest_slot,
            c120.ring_newest_probe.alive,
            c120.ring_newest_probe.seed,
            c120.ring_newest_probe.lifetime,
            c120.ring_newest_probe.radius
        ),
    );
    let all_digests_equal = digest_series_equal(&script_a.checkpoints, &script_b.checkpoints)
        && script_a.end_residency == script_b.end_residency
        && script_a.compaction == script_b.compaction
        && script_a.seed_residency == script_b.seed_residency;
    checks.check(
        "deterministic_two_run_digests",
        all_digests_equal,
        format!(
            "two fresh runners: {} checkpoints; particle-state/alive/trail digests, args, counters, cursor and probes identical = {}",
            script_a.checkpoints.len(),
            all_digests_equal
        ),
    );
    checks.check(
        "timing_is_wall_clock_only",
        script_a.walk_ms > 0.0,
        format!(
            "harness wall clock {:.1} ms for {} steps incl. {} readbacks (no GPU timing claim)",
            script_a.walk_ms,
            SCALE_STEPS,
            SCALE_CHECKPOINTS.len()
        ),
    );

    eprintln!(
        "[continuum-subemitter] capacity={} active={} checkpoints={:?} cursor_end={} uploads={} seeds={} compaction_steps={} determinism={}",
        script_a.capacity,
        script_a.active,
        script_a
            .checkpoints
            .iter()
            .map(|c| (c.step, c.alive, c.parent_alive, c.child_alive, c.next_child_cursor))
            .collect::<Vec<_>>(),
        c120.next_child_cursor,
        script_a.end_residency.particle_state_uploads,
        script_a.end_residency.resident_seeds,
        script_a.compaction.alive_compaction_steps,
        all_digests_equal
    );

    // ---- receipt ----
    let status = if checks.all_pass() { "pass" } else { "fail" };
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "generated_by": "continuum_resident_subemitter_proof",
        "date": "2026-12-21",
        "board_item": "Wave G G4e — resident sub-emitter events",
        "status": status,
        "checks_passed": checks.passed(),
        "checks_total": checks.total(),
        "checks": checks.to_json(),
        "adapter": adapter_info,
        "config": {
            "capacity": SCALE_CAPACITY,
            "parents_seed_slots": SCALE_PARENTS,
            "child_pool_offset": CHILD_POOL_OFFSET,
            "child_pool_len": CHILD_POOL_LEN,
            "spawn_count": SPAWN_COUNT,
            "trigger": "OnDeath",
            "steps": SCALE_STEPS,
            "checkpoints": SCALE_CHECKPOINTS,
            "dt_seconds": DT_SECONDS,
            "parent_lifetime_range": [0.4, 1.9],
            "child_lifetime": 3.0,
            "splitmix_seed": args.seed,
            "resident_capacity": SCALE_CAPACITY,
        },
        "scale_runner": {
            "capacity": script_a.capacity,
            "active_count": script_a.active,
            "initial_alive_count": script_a.initial_alive,
            "seed_slots_authored": SCALE_PARENTS,
            "child_pool_offset": CHILD_POOL_OFFSET,
            "child_pool_len": CHILD_POOL_LEN,
            "spawn_count": SPAWN_COUNT,
            "total_children_spawned": c120.next_child_cursor,
            "ring_wraps": c120.next_child_cursor / CHILD_POOL_LEN as u32,
            "max_children_per_step_schedule": script_a.max_children_per_step_schedule,
            "checkpoints": script_a.checkpoints.iter().map(checkpoint_json).collect::<Vec<_>>(),
            "residency_after_seed": residency_json(script_a.seed_residency),
            "residency_end": residency_json(script_a.end_residency),
            "residency_delta_post_seed": post_seed_residency,
            "alloc_after_seed": alloc_json(script_a.seed_alloc),
            "alloc_end": alloc_json(script_a.end_alloc),
            "alloc_delta_post_seed": alloc_json(post_seed_alloc),
            "compaction_metrics": compaction_json(script_a.compaction),
            "capacity_validation": {
                "overflow_error": script_a.overflow_error,
                "active_before": script_a.active,
                "active_after": script_a.capacity_after_error,
                "uploads_after": script_a.uploads_after_error,
                "detail": "sub_emitter.child_pool_len = 40001 (pool end 100001) > resident capacity 100000",
            },
            "wall_ms": script_a.walk_ms,
            "deterministic_two_run": {
                "equal": all_digests_equal,
                "checkpoints_a": script_a.checkpoints.iter().map(checkpoint_json).collect::<Vec<_>>(),
                "checkpoints_b": script_b.checkpoints.iter().map(checkpoint_json).collect::<Vec<_>>(),
                "residency_a": residency_json(script_a.end_residency),
                "residency_b": residency_json(script_b.end_residency),
            },
        },
        "not_claimed": [
            "No claim of full C-02: this is the resident sub-emitter event slice only (OnDeath script; OnCollision is covered by the unit test).",
            "No stateless-oracle change: run/run_with_readback still use the atomic event-queue consumer (cs_consume_sub_emitters); the deterministic three-pass expansion (GPU_PARTICLES_SUB_EMITTER_WGSL) is resident-only.",
            "Sub-emitters do not cascade: children live at/after child_pool_offset == parent_limit, so they never emit events (same as the oracle's parent_limit rule).",
            "No unified renderer pixel capture / no unified full-frame GPU timing in this slice.",
            "No cross-backend validation: Apple M5 Metal only.",
            "No Tessera/editor/IR recipe/scene-node trigger changes.",
        ],
        "not_measured": [
            {"item": "gpu_step_ms", "reason": "not measured in this slice: harness wall clock only"},
            {"item": "unified_renderer_subemitter_pixels", "reason": "not rendered in this slice (runner-level proof)"},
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
        "[continuum-subemitter] PASS {}/{} checks -> {}",
        checks.passed(),
        checks.total(),
        out_dir.join("receipt.json").display()
    );
    Ok(())
}
