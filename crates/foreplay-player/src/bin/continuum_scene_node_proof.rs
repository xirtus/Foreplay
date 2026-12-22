// SPDX-License-Identifier: MPL-2.0
//! Continuum persistent scene-node proof — Wave M G4p.
//!
//! Proves the 100k IR Continuum recipe is attached through a **persistent scene node**, not a
//! proof-only `attach_continuum_particle_effect` call:
//!
//! ```text
//! IrScene `ContinuumEffect3D` node (saved as .fscn, reloaded from that file)
//!   continuum_recipe = ResourcePath("res://docs/design/continuum-100k-runtime-v1/\
//!                                      continuum.ember_shell.runtime_100k.v1.json")
//!   continuum_enabled = true
//!   continuum_render_radius_scale = 0.16
//!     -> PlayerRuntime::new(scene)            // sync: path -> ContinuumParticleProducer
//!          -> runtime owns the producer (no attach call in this binary)
//!     -> PlayerRuntime::step_frame(1/60)
//!     -> PlayerRuntime::render_offscreen_unified_hdr(192, 192)
//!          -> unified_scene_input -> producer.frame_input(camera_pos, tick)
//!          -> UnifiedRenderFrameInput.particles = Some(resident seed)
//!          -> cached UnifiedSceneRenderer -> AdvancedParticlesGpuRunner::step_resident
//! ```
//!
//! Four runs, all at 192×192 / 24 enabled steps / the 100k recipe:
//!
//! 1. **scene-enabled** — the `.fscn`-persisted scene is loaded with `PlayerRuntime::new`; the
//!    effect node is enabled by its own `continuum_enabled` property (no API call at all) and
//!    the effect is active for all 24 steps. This is the capture shown in the README.
//! 2. **scene-disabled off control** — same persisted scene with `continuum_enabled = false`;
//!    same tick sequence, aligned pixel diff at step 24.
//! 3. **100k-replica** — scene-defined producer, `continuum_enabled = false`, 3 off warm-up
//!    frames, then `set_continuum_particle_effect_enabled(true)` + 24 steps. Its per-step HDR
//!    series must equal the recorded 100k runtime receipt (attach API) step for step.
//! 4. **explicit-attach twin** — the old `PlayerRuntime::new(base_scene)` +
//!    `attach_continuum_particle_effect(producer)` path with the identical tick sequence; its
//!    HDR series must equal run 1 (scene-defined producer).
//!
//! Not claimed: GPU timing, 60 Hz, zero-copy/windowed presentation, editor viewport capture,
//! or C-02 closure. This receipt is only about where the producer comes from.
//!
//! Usage:
//!   cargo run -p foreplay-player --bin continuum_scene_node_proof -- \
//!       --out docs/design/continuum-scene-node-v1 --steps 24 --size 192

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use foreplay_ir::{
    CONTINUUM_EFFECT_ENABLED_PROPERTY, CONTINUUM_EFFECT_NODE_CLASS, CONTINUUM_EFFECT_RECIPE_PROPERTY,
    CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY, ContinuumEffectNode, ContinuumEffectRecipeSource,
    IrScene, IrValue, NodeId,
};
use foreplay_player::PlayerRuntime;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_player::continuum_scene::ContinuumSceneBinding;
use foreplay_player::runtime::create_ir_node;
use foreplay_render::UnifiedRenderFrameOutput;
use foreplay_render::gpu_particles_advanced::{ParticleCompactionReadback, ParticleResidencyMetrics};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.scene-node-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.scene-node-manifest/v1";
const RECIPE_REL_PATH: &str =
    "docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const RECIPE_RES_PATH: &str =
    "res://docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const RECIPE_SHA256: &str =
    "8e8b1c6e27529bc35209f63853657496103b76380c02d7b5fc23117897e5696e";
const SEED_SHA256: &str =
    "05dd768c1b637635c3f2f85c56033a04e1e7a5e95c805866a94a705d4d66c1f5";
const RUNTIME_100K_RECEIPT: &str = "docs/design/continuum-100k-runtime-v1/receipt.json";
const SCENE_FILE: &str = "continuum.ember_shell.scene_100k.fscn";
const TARGET_PARTICLES: u32 = 100_000;
const RENDER_RADIUS_SCALE: f32 = 0.16;
const DT_SECONDS: f32 = 1.0 / 60.0;
const DEFAULT_SIZE: u32 = 192;
const DEFAULT_STEPS: usize = 24;
const EFFECT_NODE_INDEX: u32 = 4;
const USAGE: &str = "\
continuum_scene_node_proof — persistent ContinuumEffect3D scene node -> PlayerRuntime producer

USAGE:
    continuum_scene_node_proof [--out <dir>] [--repo-root <dir>] [--steps <n>] [--size <n>]

  --out <dir>        Output directory for receipt.json, manifest.json, the .fscn scene and PNGs
                     (default: docs/design/continuum-scene-node-v1, relative to --repo-root)
  --repo-root <dir>  Project/asset root (`res://` resolves against it) and manifest source root
                     (default: current directory; the proof chdirs into it before scene sync)
  --steps <n>        Enabled resident steps (default 24, min 12)
  --size <n>         Square capture size in pixels (default 192)
";

// ------------------------------------------------------------------------------------------
// Scene: the 100k proof scene plus one persistent `ContinuumEffect3D` node
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

fn effect_node_id() -> NodeId {
    node_id(EFFECT_NODE_INDEX)
}

fn effect_binding(enabled: bool) -> ContinuumEffectNode {
    ContinuumEffectNode {
        recipe: ContinuumEffectRecipeSource::Path(RECIPE_RES_PATH.to_string()),
        enabled,
        render_radius_scale: Some(RENDER_RADIUS_SCALE),
    }
}

/// The scene without the `ContinuumEffect3D` node: the explicit-attach twin's baseline (and the
/// exact scene shape of the earlier 100k runtime proof).
fn base_scene(name: &str) -> IrScene {
    let mut scene = IrScene::new(name);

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

/// The scene authored with a persistent `ContinuumEffect3D` node (a child of the stage).
fn scene_with_effect(enabled: bool) -> IrScene {
    let mut scene = base_scene("ContinuumSceneNode100k");
    let mut node = effect_binding(enabled).to_ir_node(effect_node_id(), "EmberShell");
    node.parent = Some(node_id(0));
    scene.nodes.insert(effect_node_id(), node);
    scene
}

fn set_scene_effect_enabled(scene: &mut IrScene, enabled: bool) {
    let node = scene
        .nodes
        .get_mut(&effect_node_id())
        .expect("ContinuumEffect3D node");
    node.properties
        .insert(CONTINUUM_EFFECT_ENABLED_PROPERTY.into(), IrValue::Bool(enabled));
}

// ------------------------------------------------------------------------------------------
// Helpers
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

fn save_png(path: &Path, width: u32, height: u32, rgba8: &[u8]) -> Result<(), String> {
    let img = image::RgbaImage::from_raw(width, height, rgba8.to_vec())
        .ok_or_else(|| "rgba8 buffer does not match width*height*4".to_string())?;
    img.save(path)
        .map_err(|e| format!("save {}: {e}", path.display()))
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

fn resize_json(m: ParticleResidencyMetrics) -> Value {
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

fn expected_alive_after(seed: &foreplay_render::gpu_particles_advanced::AdvancedParticleSimInput, step: usize) -> u32 {
    let mut age = 0.0_f32;
    for _ in 0..step {
        age += DT_SECONDS;
    }
    seed.particles
        .iter()
        .filter(|p| (p.state_meta[0] & 1) != 0 && p.vel_life[3] > 0.0 && age < p.vel_life[3])
        .count() as u32
}

/// Verification-only readback of the cached runner's GPU compaction output (after the capture
/// snapshot; not part of the per-frame path and never used by the proof for timing claims).
fn read_compaction(rt: &mut PlayerRuntime) -> Result<ParticleCompactionReadback, Box<dyn Error>> {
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

fn producer_facts(rt: &PlayerRuntime) -> Result<Value, Box<dyn Error>> {
    let p = rt
        .continuum_particle_effect()
        .ok_or("no ContinuumParticleProducer after scene sync")?;
    Ok(json!({
        "recipe_id": p.recipe_id(),
        "recipe_sha256": p.recipe_sha256(),
        "seed_sha256": p.seed_sha256(),
        "particle_count": p.particle_count(),
        "trail_capacity": p.trail_capacity(),
        "ribbon_sections": p.recipe().ribbon.sections,
        "enabled": p.enabled(),
        "render_radius_scale": p.render_radius_scale(),
        "resident_capacity": p.resident_capacity(),
    }))
}

fn binding_json(b: &ContinuumSceneBinding) -> Value {
    json!({
        "node_id": format!("{}:{}", b.node_id.index, b.node_id.generation),
        "node_name": b.node_name,
        "recipe_reference": b.recipe_reference,
        "resolved_recipe_path": b.resolved_recipe_path.as_ref().map(|p| p.display().to_string()),
        "reference_kind": format!("{:?}", b.reference_kind()),
        "recipe_id": b.recipe_id,
        "recipe_sha256": b.recipe_sha256,
        "seed_sha256": b.seed_sha256,
        "enabled": b.enabled,
        "render_radius_scale": b.render_radius_scale,
    })
}

// ------------------------------------------------------------------------------------------
// Runs
// ------------------------------------------------------------------------------------------

struct SceneRun {
    binding: Option<ContinuumSceneBinding>,
    producer: Value,
    hdr: Vec<String>,
    rgba: Vec<String>,
    final_draw_calls: u32,
    final_triangles: u32,
    particles_output_present: bool,
    final_out: UnifiedRenderFrameOutput,
    step1_out: Option<UnifiedRenderFrameOutput>,
    alive_step1: Option<u32>,
    alive_last: Option<u32>,
    residency: Option<Value>,
    scene_error: Option<String>,
    expected_alive_last: Option<u32>,
    hardware_accelerated: bool,
    adapter: String,
}

/// Run `steps` frames of a scene through `PlayerRuntime::new` — **no attach call**.
fn run_scene(scene: IrScene, steps: usize, size: u32) -> Result<SceneRun, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(scene);
    let binding = rt.continuum_scene_binding().cloned();
    let scene_error = rt.continuum_scene_error().map(str::to_string);
    eprintln!(
        "[scene-sync] binding={:?} error={:?} producer_present={}",
        binding.as_ref().map(|b| (b.node_name.clone(), b.enabled, b.resolved_recipe_path.clone())),
        scene_error,
        rt.continuum_particle_effect().is_some()
    );
    let producer = producer_facts(&rt).unwrap_or(Value::Null);
    let expected_alive_last = rt
        .continuum_particle_effect()
        .map(|p| expected_alive_after(p.seed_input(), steps));
    let hardware_accelerated = rt.render_device.is_hardware_accelerated();
    let adapter = rt.render_device.adapter_summary();
    let mut hdr = Vec::with_capacity(steps);
    let mut rgba = Vec::with_capacity(steps);
    let mut final_out = None;
    let mut step1_out = None;
    let mut alive_step1 = None;
    let mut alive_last = None;
    for step in 1..=steps {
        rt.step_frame(DT_SECONDS);
        let out = rt.render_offscreen_unified_hdr(size, size)?;
        hdr.push(hdr_digest(&out));
        rgba.push(rgba8_digest(&out));
        if step == 1 {
            if out.particles_output.is_some() {
                alive_step1 = Some(read_compaction(&mut rt)?.alive_count());
            }
            step1_out = Some(out.clone());
        }
        if step == steps && out.particles_output.is_some() {
            alive_last = Some(read_compaction(&mut rt)?.alive_count());
        }
        final_out = Some(out);
    }
    let final_out = final_out.ok_or("no frame rendered")?;
    let residency = rt
        .render_device
        .unified_renderer_mut()
        .particle_residency_metrics()
        .map(resize_json);
    Ok(SceneRun {
        binding,
        producer,
        hdr,
        rgba,
        final_draw_calls: final_out.telemetry.draw_calls,
        final_triangles: final_out.telemetry.triangles,
        particles_output_present: final_out.particles_output.is_some(),
        final_out,
        step1_out,
        alive_step1,
        alive_last,
        residency,
        scene_error,
        expected_alive_last,
        hardware_accelerated,
        adapter,
    })
}

/// The 100k-proof sequence: `warmup` off frames, enable via the existing API, then `steps`
/// enabled frames. Returns (warmup hdr digests, enabled hdr digests, final rgba digest).
fn run_warmup_then_enabled(
    scene: IrScene,
    warmup: usize,
    steps: usize,
    size: u32,
) -> Result<(Vec<String>, Vec<String>, String), Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(scene);
    let mut warm = Vec::new();
    for _ in 0..warmup {
        rt.step_frame(DT_SECONDS);
        let out = rt.render_offscreen_unified_hdr(size, size)?;
        if out.particles_output.is_some() {
            return Err("disabled warm-up frame unexpectedly carried particles".into());
        }
        warm.push(hdr_digest(&out));
    }
    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("scene-defined producer missing after PlayerRuntime::new".into());
    }
    let mut hdr = Vec::new();
    let mut last_rgba = String::new();
    for _ in 0..steps {
        rt.step_frame(DT_SECONDS);
        let out = rt.render_offscreen_unified_hdr(size, size)?;
        hdr.push(hdr_digest(&out));
        last_rgba = rgba8_digest(&out);
    }
    Ok((warm, hdr, last_rgba))
}

/// The legacy explicit-attach path: `PlayerRuntime::new(base_scene)` + attach API, enabled from
/// the start, same tick sequence as run 1.
fn run_attach_twin(steps: usize, size: u32) -> Result<(Vec<String>, Vec<String>), Box<dyn Error>> {
    let recipe_path = Path::new(RECIPE_REL_PATH);
    let mut producer = ContinuumParticleProducer::from_path(recipe_path)?;
    producer.set_render_radius_scale(RENDER_RADIUS_SCALE)?;
    producer.set_enabled(true);
    let mut rt = PlayerRuntime::new(base_scene("ContinuumSceneNode100kAttachTwin"));
    rt.attach_continuum_particle_effect(producer);
    let mut hdr = Vec::new();
    let mut rgba = Vec::new();
    for _ in 0..steps {
        rt.step_frame(DT_SECONDS);
        let out = rt.render_offscreen_unified_hdr(size, size)?;
        hdr.push(hdr_digest(&out));
        rgba.push(rgba8_digest(&out));
    }
    Ok((hdr, rgba))
}

// ------------------------------------------------------------------------------------------
// Receipt / manifest
// ------------------------------------------------------------------------------------------

struct Checks(Vec<Value>);

impl Checks {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn check(&mut self, name: &str, ok: bool, detail: impl Into<String>) {
        self.0.push(json!({"name": name, "pass": ok, "detail": detail.into()}));
    }
    fn passed(&self) -> usize {
        self.0.iter().filter(|c| c["pass"] == true).count()
    }
    fn failed(&self) -> usize {
        self.0.len() - self.passed()
    }
}

struct Args {
    out: PathBuf,
    repo_root: PathBuf,
    steps: usize,
    size: u32,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        out: PathBuf::from("docs/design/continuum-scene-node-v1"),
        repo_root: PathBuf::from("."),
        steps: DEFAULT_STEPS,
        size: DEFAULT_SIZE,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => args.out = PathBuf::from(it.next().ok_or("--out needs a value")?),
            "--repo-root" => {
                args.repo_root = PathBuf::from(it.next().ok_or("--repo-root needs a value")?)
            }
            "--steps" => {
                args.steps = it
                    .next()
                    .ok_or("--steps needs a value")?
                    .parse()
                    .map_err(|_| "--steps must be an integer")?
            }
            "--size" => {
                args.size = it
                    .next()
                    .ok_or("--size needs a value")?
                    .parse()
                    .map_err(|_| "--size must be an integer")?
            }
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{USAGE}")),
        }
    }
    if args.steps < 12 {
        return Err("--steps must be >= 12".into());
    }
    Ok(args)
}

fn hash_file(path: &Path) -> Result<(u64, String), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok((bytes.len() as u64, sha256_hex(&bytes)))
}

fn main() {
    if let Err(error) = run() {
        eprintln!("continuum_scene_node_proof FAILED: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    // The asset root for `res://` recipe references is the process cwd at PlayerRuntime::new (the
    // normal player convention: launch from the project root). Chdir to --repo-root so the proof
    // is reproducible from any shell directory.
    let repo_root = fs::canonicalize(&args.repo_root)?;
    std::env::set_current_dir(&repo_root)?;
    let out_dir = if args.out.is_absolute() {
        args.out.clone()
    } else {
        repo_root.join(&args.out)
    };
    fs::create_dir_all(&out_dir)?;
    let steps = args.steps;
    let size = args.size;

    // ---- 1. Author the scene in IR, persist it as .fscn, reload from the file ---------------
    let authored_scene = scene_with_effect(true);
    let fscn_text = authored_scene.to_fscn_string();
    let scene_path = out_dir.join(SCENE_FILE);
    fs::write(&scene_path, &fscn_text)?;
    let persisted = IrScene::from_fscn_str(&fs::read_to_string(&scene_path)?)?;
    let persisted_node = persisted
        .nodes
        .get(&effect_node_id())
        .ok_or("persisted scene lost its ContinuumEffect3D node")?;
    let persisted_binding = ContinuumEffectNode::from_node(persisted_node)?
        .ok_or("persisted effect node did not decode")?;
    let scene_sha256 = sha256_hex(fscn_text.as_bytes());

    let mut checks = Checks::new();
    checks.check(
        "scene_file_persists_effect_node_property",
        persisted_node.class_name == CONTINUUM_EFFECT_NODE_CLASS
            && persisted_binding
                == effect_binding(true)
            && fscn_text.contains("continuum_recipe = ResourcePath(\"res://docs/design/"),
        format!(
            "{SCENE_FILE}: class={} continuum_recipe=ResourcePath(\"{RECIPE_RES_PATH}\") \
             continuum_enabled=true continuum_render_radius_scale=0.16, {} bytes",
            persisted_node.class_name,
            fscn_text.len()
        ),
    );

    // ---- 2. Scene-enabled run: PlayerRuntime::new loads the producer from the node ----------
    let scene_run = run_scene(persisted.clone(), steps, size)?;
    let binding = scene_run
        .binding
        .clone()
        .ok_or("scene-enabled run produced no ContinuumSceneBinding")?;
    checks.check(
        "scene_node_resolved_at_runtime_new_without_attach_call",
        scene_run.scene_error.is_none()
            && binding.node_id == effect_node_id()
            && binding.node_name == "EmberShell"
            && binding.enabled
            && (binding.render_radius_scale - RENDER_RADIUS_SCALE).abs() < 1e-6,
        format!(
            "PlayerRuntime::new -> binding node={} name={} enabled={} radius={} resolved={}",
            binding.node_id.index,
            binding.node_name,
            binding.enabled,
            binding.render_radius_scale,
            binding
                .resolved_recipe_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        ),
    );
    checks.check(
        "scene_recipe_is_the_validated_100k_ir_document",
        binding.recipe_id == "continuum.ember_shell.runtime_100k.v1"
            && binding.recipe_sha256 == RECIPE_SHA256
            && binding.seed_sha256 == SEED_SHA256
            && scene_run.producer["particle_count"] == json!(TARGET_PARTICLES)
            && scene_run.producer["trail_capacity"] == json!(8)
            && scene_run.producer["ribbon_sections"] == json!(6),
        format!(
            "recipe_id={} sha={} seed={} particles={} trail={} sections={}",
            binding.recipe_id,
            binding.recipe_sha256,
            binding.seed_sha256,
            scene_run.producer["particle_count"],
            scene_run.producer["trail_capacity"],
            scene_run.producer["ribbon_sections"]
        ),
    );

    // ---- 3. Aligned off control: same persisted scene with continuum_enabled = false -------
    let mut off_scene = persisted.clone();
    set_scene_effect_enabled(&mut off_scene, false);
    let off_run = run_scene(off_scene.clone(), steps, size)?;
    checks.check(
        "disabled_scene_node_keeps_producer_but_emits_no_particles",
        off_run.scene_error.is_none()
            && off_run.binding.as_ref().is_some_and(|b| !b.enabled)
            && off_run.producer["enabled"] == json!(false)
            && !off_run.particles_output_present
            && off_run.final_draw_calls == 2,
        format!(
            "binding.enabled={:?} producer.enabled={} particles_output={} draw_calls={}",
            off_run.binding.as_ref().map(|b| b.enabled),
            off_run.producer["enabled"],
            off_run.particles_output_present,
            off_run.final_draw_calls
        ),
    );

    let on_out = &scene_run.final_out;
    let off_out = &off_run.final_out;
    checks.check(
        "scene_defined_effect_is_active_for_all_steps_in_the_runtime_path",
        scene_run.particles_output_present
            && scene_run.alive_step1 == Some(TARGET_PARTICLES)
            && scene_run.alive_last == Some(47_420)
            && scene_run.alive_last == scene_run.expected_alive_last
            && scene_run.final_draw_calls == 4
            && scene_run.final_triangles == 24,
        format!(
            "alive step1={:?} alive step{}={:?} expected_from_seed_lifetimes={:?} draw_calls={} particles_output={}",
            scene_run.alive_step1, steps, scene_run.alive_last,
            scene_run.expected_alive_last, scene_run.final_draw_calls, scene_run.particles_output_present
        ),
    );
    checks.check(
        "hardware_adapter",
        scene_run.hardware_accelerated,
        format!("{}; hardware_accelerated={}", scene_run.adapter, scene_run.hardware_accelerated),
    );
    let diff = diff_hdr(&off_out.hdr_rgba32f, &on_out.hdr_rgba32f);
    checks.check(
        "scene_defined_effect_changes_pixels_against_aligned_off_control",
        diff.changed_pixels > 0 && on_out.hdr_rgba32f != off_out.hdr_rgba32f,
        format!(
            "{}/{} px changed ({:.2}%), mean abs delta {:.6}, max {:.5}; on peak {:.4} vs off {:.4}",
            diff.changed_pixels,
            diff.total_pixels,
            100.0 * diff.changed_pixels as f64 / diff.total_pixels.max(1) as f64,
            diff.mean_abs_channel_delta,
            diff.max_abs_channel_delta,
            diff.on_peak_channel,
            diff.off_peak_channel
        ),
    );

    // ---- 4. 100k-replica: scene-defined producer, 3 off warm-up frames then enable ---------
    let (warm, replica_hdr, replica_rgba) =
        run_warmup_then_enabled(off_scene.clone(), 3, steps, size)?;
    let receipt_text = fs::read_to_string(RUNTIME_100K_RECEIPT).unwrap_or_default();
    let receipt: Value = serde_json::from_str(&receipt_text).unwrap_or(Value::Null);
    let recorded: Vec<String> = receipt["step_rows"]
        .as_array()
        .map(|rows| {
            rows.iter()
                .filter_map(|row| row["hdr_sha256"].as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let replica_matches = recorded.len() == steps && recorded == replica_hdr;
    checks.check(
        "scene_defined_producer_reproduces_100k_attach_receipt_step_hashes",
        replica_matches && replica_rgba == "65608ef8a6696794866fb6c9b62a8872a76cd99fb7cfcf37ea36f2acf622bd68",
        format!(
            "{} recorded step hdr hashes vs {} scene-defined hashes: match={} final_rgba={} warmup_particles_none={}",
            recorded.len(),
            replica_hdr.len(),
            replica_matches,
            replica_rgba,
            warm.len() == 3
        ),
    );

    // ---- 5. Explicit-attach twin: the old proof API with the same tick sequence ------------
    let (attach_hdr, attach_rgba) = run_attach_twin(steps, size)?;
    checks.check(
        "scene_defined_run_equals_explicit_attach_twin_every_step",
        attach_hdr == scene_run.hdr && attach_rgba == scene_run.rgba,
        format!(
            "{} step HDR + RGBA8 digests equal; first {} last {}",
            scene_run.hdr.len(),
            scene_run.hdr.first().map(String::as_str).unwrap_or_default(),
            scene_run.hdr.last().map(String::as_str).unwrap_or_default()
        ),
    );

    // ---- 6. Deterministic replay of the scene-enabled run ----------------------------------
    let replay = run_scene(persisted.clone(), steps, size)?;
    checks.check(
        "scene_enabled_run_replays_deterministically",
        replay.hdr == scene_run.hdr && replay.rgba == scene_run.rgba,
        format!("{} HDR + {} RGBA8 digests identical on a fresh runtime", replay.hdr.len(), replay.rgba.len()),
    );

    // ---- 7. Persist captures ----------------------------------------------------------------
    let capture_on = out_dir.join("capture-scene-on.png");
    let capture_off = out_dir.join("capture-scene-off.png");
    let capture_diff = out_dir.join("capture-scene-on-minus-off.png");
    let capture_step1 = out_dir.join("capture-scene-step01.png");
    save_png(&capture_on, size, size, &on_out.rgba8)?;
    save_png(&capture_off, size, size, &off_out.rgba8)?;
    save_diff_png(&capture_diff, size, size, &off_out.hdr_rgba32f, &on_out.hdr_rgba32f)?;
    if let Some(step1) = &scene_run.step1_out {
        save_png(&capture_step1, size, size, &step1.rgba8)?;
    }

    // Final residency: one seed, then one uniform upload + resident step per enabled frame.
    if let Some(residency) = &scene_run.residency {
        checks.check(
            "scene_defined_run_seeds_once_and_steps_resident_state",
            residency["particle_state_uploads"] == json!(1)
                && residency["resident_seeds"] == json!(1)
                && residency["resident_steps"] == json!(steps)
                && residency["uniform_uploads"] == json!(steps),
            format!("{residency}"),
        );
    }

    let passed = checks.passed();
    let failed = checks.failed();
    let status = if failed == 0 { "pass" } else { "fail" };

    let receipt_json = json!({
        "schema": RECEIPT_SCHEMA,
        "status": status,
        "slice": "Wave M G4p — persistent ContinuumEffect3D scene node -> PlayerRuntime producer",
        "checks_total": checks.0.len(),
        "checks_passed": passed,
        "checks_failed": failed,
        "checks": checks.0,
        "view": {"size": size, "steps": steps, "dt_seconds": DT_SECONDS, "camera_eye": [0.0, 0.55, 3.6], "camera_target": [0.0, 0.2, 0.0], "camera_fov_deg": 45.0},
        "hardware_accelerated": scene_run.hardware_accelerated,
        "adapter": scene_run.adapter,
        "scene": {
            "file": SCENE_FILE,
            "sha256": scene_sha256,
            "bytes": fscn_text.len(),
            "nodes": [
                {"index": 0, "name": "EffectStage", "class": "Node3D"},
                {"index": 1, "name": "FloorSlab", "class": "MeshInstance3D"},
                {"index": 2, "name": "Key", "class": "DirectionalLight3D"},
                {"index": 3, "name": "ProofCamera", "class": "Camera3D"},
                {"index": 4, "name": "EmberShell", "class": CONTINUUM_EFFECT_NODE_CLASS,
                 "parent": 0, "continuum_recipe": RECIPE_RES_PATH,
                 "continuum_enabled": true, "continuum_render_radius_scale": RENDER_RADIUS_SCALE}
            ],
            "property_roundtrip_equal": persisted_binding == effect_binding(true),
            "continuum_recipe_property": CONTINUUM_EFFECT_RECIPE_PROPERTY,
            "continuum_enabled_property": CONTINUUM_EFFECT_ENABLED_PROPERTY,
            "continuum_render_radius_scale_property": CONTINUUM_EFFECT_RENDER_RADIUS_SCALE_PROPERTY,
        },
        "asset_root": repo_root.display().to_string(),
        "scene_sync": {
            "construction": "PlayerRuntime::new(IrScene::from_fscn_str(scene_file)) — no attach_continuum_particle_effect call in this binary",
            "binding": binding_json(&binding),
            "producer": scene_run.producer,
            "scene_error": scene_run.scene_error,
        },
        "primary_scene_enabled_run": {
            "description": "continuum_enabled=true in the persisted scene; no API enable call; 24 frames from tick 1",
            "steps": steps,
            "hdr_step01": scene_run.hdr.first(),
            "hdr_step_last": scene_run.hdr.last(),
            "rgba8_step_last": scene_run.rgba.last(),
            "hdr_sha256_series": scene_run.hdr,
            "rgba8_sha256_series": scene_run.rgba,
            "alive_step01": scene_run.alive_step1,
            "alive_step_last": scene_run.alive_last,
            "final_draw_calls": scene_run.final_draw_calls,
            "final_triangles_cpu_telemetry": scene_run.final_triangles,
            "particles_output_present": scene_run.particles_output_present,
            "residency": scene_run.residency,
        },
        "off_control_scene_disabled": {
            "description": "same persisted scene, continuum_enabled=false, same 24 ticks",
            "hdr_sha256": off_run.hdr.last(),
            "rgba8_sha256": off_run.rgba.last(),
            "draw_calls": off_run.final_draw_calls,
            "particles_output_present": off_run.particles_output_present,
            "producer": off_run.producer,
            "binding_enabled": off_run.binding.as_ref().map(|b| b.enabled),
        },
        "pixel_diff": {
            "attribution": "aligned step 24 (tick 24): scene-enabled vs scene-disabled twin, both loaded from the same .fscn",
            "changed_pixels": diff.changed_pixels,
            "total_pixels": diff.total_pixels,
            "changed_fraction": diff.changed_pixels as f64 / diff.total_pixels.max(1) as f64,
            "mean_abs_channel_delta": diff.mean_abs_channel_delta,
            "max_abs_channel_delta": diff.max_abs_channel_delta,
            "on_peak_channel": diff.on_peak_channel,
            "off_peak_channel": diff.off_peak_channel,
        },
        "parity_with_100k_attach_receipt": {
            "receipt": RUNTIME_100K_RECEIPT,
            "recorded_steps": recorded.len(),
            "hdr_series_equal": replica_matches,
            "final_rgba8_equal": replica_rgba == "65608ef8a6696794866fb6c9b62a8872a76cd99fb7cfcf37ea36f2acf622bd68",
            "scene_definition": "continuum_enabled=false node; 3 off warm-up frames; PlayerRuntime::set_continuum_particle_effect_enabled(true); 24 enabled steps (tick 4..27), same as the 100k runtime proof",
            "warmup_hdr_sha256": warm,
            "replay_hdr_sha256_series": replica_hdr,
        },
        "parity_with_explicit_attach_twin": {
            "description": "PlayerRuntime::new(base_scene 4 nodes) + attach_continuum_particle_effect(from_path, radius 0.16, enabled) + 24 enabled steps from tick 1",
            "hdr_series_equal": attach_hdr == scene_run.hdr,
            "rgba8_series_equal": attach_rgba == scene_run.rgba,
            "twin_hdr_sha256_series": attach_hdr,
        },
        "deterministic_replay": {
            "fresh_scene_enabled_runtime_matches": replay.hdr == scene_run.hdr && replay.rgba == scene_run.rgba,
            "hdr_sha256_series": replay.hdr,
        },
        "captures": {
            "scene_on_png": format!("{}/capture-scene-on.png", args.out.display()),
            "scene_off_png": format!("{}/capture-scene-off.png", args.out.display()),
            "scene_on_minus_off_png": format!("{}/capture-scene-on-minus-off.png", args.out.display()),
            "scene_step01_png": format!("{}/capture-scene-step01.png", args.out.display()),
        },
        "not_claimed": [
            "GPU timing / 60 Hz presentation",
            "windowed or editor-viewport capture",
            "zero-copy or readback-free frame path",
            "C-02 closure",
            "the editor UI renders a dedicated Continuum inspector (only the shared EditorCommand/property path is wired)"
        ],
    });
    fs::write(out_dir.join("receipt.json"), serde_json::to_string_pretty(&receipt_json)?)?;

    // ---- 8. Manifest of evidence + source files --------------------------------------------
    let mut files = serde_json::Map::new();
    for name in [
        SCENE_FILE,
        "receipt.json",
        "capture-scene-on.png",
        "capture-scene-off.png",
        "capture-scene-on-minus-off.png",
        "capture-scene-step01.png",
        "README.md",
    ] {
        let p = out_dir.join(name);
        if p.exists() {
            let (bytes, sha) = hash_file(&p)?;
            files.insert(name.to_string(), json!({"bytes": bytes, "sha256": sha}));
        }
    }
    let mut sources = serde_json::Map::new();
    for rel in [
        "crates/foreplay-ir/src/continuum_recipe.rs",
        "crates/foreplay-ir/src/lib.rs",
        "crates/foreplay-ir/src/catalog.rs",
        "crates/foreplay-player/src/continuum_scene.rs",
        "crates/foreplay-player/src/continuum_producer.rs",
        "crates/foreplay-player/src/runtime.rs",
        "crates/foreplay-player/src/bin/continuum_scene_node_proof.rs",
    ] {
        let p = repo_root.join(rel);
        if p.exists() {
            let (bytes, sha) = hash_file(&p)?;
            sources.insert(rel.to_string(), json!({"bytes": bytes, "sha256": sha}));
        }
    }
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "slice": "Wave M G4p — Continuum scene node",
        "files": Value::Object(files),
        "sources": Value::Object(sources),
        "recipe": {"path": RECIPE_REL_PATH, "sha256": RECIPE_SHA256},
        "size": size,
        "steps": steps,
        "status": status,
    });
    fs::write(out_dir.join("manifest.json"), serde_json::to_string_pretty(&manifest)?)?;

    println!(
        "continuum_scene_node_proof: status={status} checks={passed}/{} ({} failed) size={size} steps={steps}",
        checks.0.len(),
        failed
    );
    println!(
        "  scene node {}: continuum_recipe={RECIPE_RES_PATH} enabled=true radius={RENDER_RADIUS_SCALE}",
        CONTINUUM_EFFECT_NODE_CLASS
    );
    println!("  on hdr  {} rgba8 {}", scene_run.hdr.last().unwrap(), scene_run.rgba.last().unwrap());
    println!("  off hdr {} rgba8 {}", off_run.hdr.last().unwrap(), off_run.rgba.last().unwrap());
    println!(
        "  changed pixels {} / {} ({:.2}%), alive step1 {:?} -> step{} {:?}",
        diff.changed_pixels,
        diff.total_pixels,
        100.0 * diff.changed_pixels as f64 / diff.total_pixels.max(1) as f64,
        scene_run.alive_step1,
        steps,
        scene_run.alive_last
    );
    println!("  receipt: {}", out_dir.join("receipt.json").display());

    if failed != 0 {
        eprintln!("FAILED CHECKS:");
        for check in &checks.0 {
            if check["pass"] != true {
                eprintln!(" - {}: {}", check["name"], check["detail"]);
            }
        }
        std::process::exit(1);
    }
    Ok(())
}
