// SPDX-License-Identifier: MPL-2.0
//! PlayerRuntime trim-material route proof (Wave F G2c).
//!
//! The Wave D route proof called `UnifiedSceneRenderer::render_frame` directly
//! with a proof-local frame input. This proof takes the next step: the loaded,
//! validated [`TrimMipTailMaterialSet`] is attached to a real public
//! [`PlayerRuntime`], a region is selected, and the runtime's own
//! `unified_scene_input` builder emits the trim quad. The frame is then drawn by
//! the public `PlayerRuntime::render_offscreen_unified_hdr` path:
//!
//! ```text
//! TrimMipTailMaterialSet::load(manifest, Some(spec))            // once, cached
//! PlayerRuntime::attach_trim_mip_tail_materials(set, placement)  // once, disabled
//! PlayerRuntime::select_trim_mip_tail_region(region)
//! PlayerRuntime::set_trim_mip_tail_materials_enabled(true)
//! PlayerRuntime::step_frame(dt)
//! PlayerRuntime::render_offscreen_unified_hdr(w, h)
//!   -> PlayerRuntime::unified_scene_input
//!        -> TrimMipTailRuntimeAttachment::frame_draw   // clones cached Arc, 4 vertices
//!        -> UnifiedRenderFrameInput::imported_pbr_textures[index] = Some(cached Arc)
//!   -> cached UnifiedSceneRenderer::render_frame (imported material cache keyed by Arc ptr)
//! ```
//!
//! The binary records one loader call + its verification/hash counts, the
//! per-frame cached-Arc identity and strong count, per-frame pooled GPU metrics,
//! off -> on -> off captures and pixel deltas against a twin never-attached
//! control runtime (so frame index / temporal history line up), and a
//! fresh-runtime/fresh-set deterministic replay.
//!
//! Not claimed: a live windowed main-loop or editor consumer, asset cook/pack
//! integration, a scene/material asset reference, streaming/lazy loading,
//! atlas gutter repair, sampler LOD instrumentation or a performance claim.

#![forbid(unsafe_code)]
#![recursion_limit = "512"]

use std::error::Error;
use std::fs;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use foreplay_ir::trim_sheet::TrimSheetSpec;
use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::runtime::create_ir_node;
use foreplay_player::trim_mip_tail_materials::{
    TrimMipTailFileVerification, TrimMipTailMaterialSet, TrimMipTailQuadPlacement,
    TrimMipTailRuntimeStats, sha256_hex,
};
use foreplay_player::PlayerRuntime;
use foreplay_render::{GpuAllocMetrics, UnifiedRenderFrameOutput};
use serde_json::{Value, json};

const RECEIPT_SCHEMA: &str = "foreplay.matsynth_trim_mip_tail_runtime_proof.receipt";
const MANIFEST_SCHEMA: &str = "foreplay.matsynth_trim_mip_tail_runtime_proof.manifest";
const DT_SECONDS: f32 = 1.0 / 60.0;
const DEFAULT_WIDTH: u32 = 512;
const DEFAULT_HEIGHT: u32 = 256;
const DEFAULT_REGION: &str = "trim_top_red_plaster_weathered";
const OFF_WARMUP_FRAMES: usize = 2;
const ON_FRAMES: usize = 3;
const OFF_AFTER_FRAMES: usize = 2;
const USAGE: &str = "\
matsynth_trim_mip_tail_runtime_proof - attach TrimMipTailMaterialSet to PlayerRuntime and draw
through PlayerRuntime::render_offscreen_unified_hdr (off / on / off + aligned control + replay)

USAGE:
    cargo run -p foreplay-player --bin matsynth_trim_mip_tail_runtime_proof --locked -- \\
        --fixture <dir> --manifest <mip_tail_manifest.json> --out <dir> \\
        [--width <px>] [--height <px>] [--region <region_id>]

  --fixture <dir>   matsynth-trim-baseline-fixture dir (trim_sheet_spec.json)
  --manifest <path> mip_tail_manifest.json; artifact paths resolve relative to its dir
  --out <dir>       output directory (created if missing)
  --width <px>      offscreen width (default 512)
  --height <px>     offscreen height (default 256)
  --region <id>     loaded region to select for the runtime quad (default
                    trim_top_red_plaster_weathered)
";

#[derive(Clone, Debug)]
struct Args {
    fixture: PathBuf,
    manifest: PathBuf,
    out: PathBuf,
    width: u32,
    height: u32,
    region: String,
}

fn parse_args() -> Result<Args, String> {
    let mut fixture = None;
    let mut manifest = None;
    let mut out = None;
    let mut width = DEFAULT_WIDTH;
    let mut height = DEFAULT_HEIGHT;
    let mut region = DEFAULT_REGION.to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--fixture" => {
                fixture = Some(PathBuf::from(args.next().ok_or("--fixture needs a path")?))
            }
            "--manifest" => {
                manifest = Some(PathBuf::from(args.next().ok_or("--manifest needs a path")?))
            }
            "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
            "--width" => {
                width = args
                    .next()
                    .ok_or("--width needs a number")?
                    .parse::<u32>()
                    .map_err(|_| "--width must be a positive integer")?;
            }
            "--height" => {
                height = args
                    .next()
                    .ok_or("--height needs a number")?
                    .parse::<u32>()
                    .map_err(|_| "--height must be a positive integer")?;
            }
            "--region" => region = args.next().ok_or("--region needs a region id")?,
            other => return Err(format!("unknown argument '{other}'\n{USAGE}")),
        }
    }
    let fixture = fixture.ok_or("--fixture <dir> is required")?;
    let manifest = manifest.ok_or("--manifest <mip_tail_manifest.json> is required")?;
    let out = out.ok_or("--out <dir> is required")?;
    if width == 0 || height == 0 {
        return Err("--width and --height must be positive".into());
    }
    Ok(Args {
        fixture,
        manifest,
        out,
        width,
        height,
        region,
    })
}

// ------------------------------------------------------------------------------------------
// Normal IrScene consumed by the production runtime builder
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: NonZeroU32::new(1).unwrap(),
        index,
    }
}

/// A minimal normal player scene: dark backdrop slab + directional key + a
/// `Camera3D` aimed at the origin. Nothing trim-specific is encoded in the
/// scene: the runtime draws the trim quad from its attached material set.
fn proof_scene() -> IrScene {
    let mut scene = IrScene::new("TrimMipTailRuntimeProof");

    let mut backdrop = create_ir_node(node_id(0), "Backdrop", "MeshInstance3D");
    backdrop
        .properties
        .insert("position".into(), IrValue::Vec3([0.0, 0.0, -0.35]));
    backdrop
        .properties
        .insert("scale".into(), IrValue::Vec3([7.0, 4.5, 0.05]));
    backdrop
        .properties
        .insert("albedo_color".into(), IrValue::Color([0.18, 0.20, 0.24, 1.0]));
    backdrop
        .properties
        .insert("roughness".into(), IrValue::F64(0.75));
    backdrop
        .properties
        .insert("cast_shadows".into(), IrValue::Bool(false));
    scene.nodes.insert(backdrop.id, backdrop);

    let mut key = create_ir_node(node_id(1), "Key", "DirectionalLight3D");
    key.properties
        .insert("direction".into(), IrValue::Vec3([0.58, -0.48, -0.66]));
    key.properties
        .insert("light_color".into(), IrValue::Color([1.0, 0.95, 0.85, 1.0]));
    key.properties
        .insert("light_energy".into(), IrValue::F64(3.4));
    key.properties
        .insert("shadow_enabled".into(), IrValue::Bool(false));
    scene.nodes.insert(key.id, key);

    let mut camera = create_ir_node(node_id(2), "ProofCamera", "Camera3D");
    camera
        .properties
        .insert("position".into(), IrValue::Vec3([0.0, 0.0, 5.2]));
    camera
        .properties
        .insert("target".into(), IrValue::Vec3([0.0, 0.0, 0.0]));
    camera.properties.insert("fov".into(), IrValue::F64(30.0));
    scene.nodes.insert(camera.id, camera);

    scene
}

/// Placement derived from the selected region's physical aspect: 4 m wide, the
/// spec's `physical_rect` aspect preserved, upright at the world origin.
fn placement_for_region(
    spec: &TrimSheetSpec,
    region_id: &str,
) -> Result<(TrimMipTailQuadPlacement, (f32, f32)), Box<dyn Error>> {
    let region = spec
        .regions
        .iter()
        .find(|candidate| candidate.id == region_id)
        .ok_or_else(|| format!("region '{region_id}' is not in trim_sheet_spec"))?;
    let rect = &region.physical_rect;
    if !(rect.width > 0.0 && rect.height > 0.0) {
        return Err(format!("region '{region_id}' has a non-positive physical rect").into());
    }
    let width_m = 4.0_f32;
    let height_m = width_m * rect.height / rect.width;
    Ok((
        TrimMipTailQuadPlacement {
            center: [0.0, 0.0, 0.0],
            width_m,
            height_m,
            yaw_radians: 0.0,
        },
        (rect.width, rect.height),
    ))
}

// ------------------------------------------------------------------------------------------
// Hashing / pixel helpers
// ------------------------------------------------------------------------------------------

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

fn zero_pool_alloc(m: GpuAllocMetrics) -> bool {
    m.buffers_created == 0 && m.textures_created == 0 && m.bind_groups_created == 0
}

fn frame_digests(out: &UnifiedRenderFrameOutput) -> (String, String) {
    (
        sha256_hex(bytemuck::cast_slice::<f32, u8>(&out.hdr_rgba32f)),
        sha256_hex(&out.rgba8),
    )
}

fn nonblack_pixels(rgba8: &[u8]) -> u64 {
    rgba8
        .chunks_exact(4)
        .filter(|pixel| pixel[..3].iter().any(|value| *value != 0))
        .count() as u64
}

fn mean_rgb(rgba8: &[u8]) -> f64 {
    let mut sum = 0_u64;
    let mut count = 0_u64;
    for pixel in rgba8.chunks_exact(4) {
        for value in &pixel[..3] {
            sum += u64::from(*value);
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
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

fn diff_json(d: &PixelDiff) -> Value {
    json!({
        "changed_pixels": d.changed_pixels,
        "total_pixels": d.total_pixels,
        "changed_pixel_fraction": if d.total_pixels > 0 {
            d.changed_pixels as f64 / d.total_pixels as f64
        } else {
            0.0
        },
        "mean_abs_channel_delta": d.mean_abs_channel_delta,
        "max_abs_channel_delta": d.max_abs_channel_delta,
        "on_peak_channel": d.on_peak_channel,
        "off_peak_channel": d.off_peak_channel,
    })
}

fn save_png(path: &Path, width: u32, height: u32, rgba8: &[u8]) -> Result<(), String> {
    let image = image::RgbaImage::from_raw(width, height, rgba8.to_vec())
        .ok_or_else(|| "rgba8 buffer does not match width*height*4".to_string())?;
    image
        .save(path)
        .map_err(|error| format!("save {}: {error}", path.display()))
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
        let value = peak.sqrt().min(1.0);
        let byte = (value * 255.0).round() as u8;
        bytes[i * 4] = byte;
        bytes[i * 4 + 1] = byte;
        bytes[i * 4 + 2] = byte;
        bytes[i * 4 + 3] = 255;
    }
    let image = image::RgbaImage::from_raw(width, height, bytes)
        .ok_or_else(|| "diff buffer mismatch".to_string())?;
    image
        .save(path)
        .map_err(|error| format!("save {}: {error}", path.display()))
}

// ------------------------------------------------------------------------------------------
// Runtime sequence
// ------------------------------------------------------------------------------------------

struct RenderedStep {
    out: UnifiedRenderFrameOutput,
    tick: u64,
    wall_ms: f64,
    delta: GpuAllocMetrics,
}

fn step_render(
    runtime: &mut PlayerRuntime,
    width: u32,
    height: u32,
) -> Result<RenderedStep, Box<dyn Error>> {
    let summary = runtime.step_frame(DT_SECONDS);
    let before = runtime.render_device.unified_renderer_mut().gpu_alloc_metrics();
    let t0 = Instant::now();
    let out = runtime.render_offscreen_unified_hdr(width, height)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let after = runtime.render_device.unified_renderer_mut().gpu_alloc_metrics();
    if !out.used_hardware_gpu {
        return Err("render_offscreen_unified_hdr did not use the hardware GPU".into());
    }
    Ok(RenderedStep {
        out,
        tick: summary.tick,
        wall_ms,
        delta: after.delta_since(before),
    })
}

struct FrameRecord {
    label: String,
    phase: &'static str,
    tick: u64,
    wall_ms: f64,
    delta: GpuAllocMetrics,
    hdr_sha256: String,
    rgba8_sha256: String,
    nonblack_pixels: u64,
    mean_rgb_u8: f64,
    draw_calls: u32,
    triangles: u32,
    total_frame_ms: f64,
    trim_stats: Option<TrimMipTailRuntimeStats>,
    material_ptr: Option<usize>,
    material_strong_count: Option<usize>,
    out: UnifiedRenderFrameOutput,
}

fn make_frame(
    label: String,
    phase: &'static str,
    step: RenderedStep,
    trim_stats: Option<TrimMipTailRuntimeStats>,
    material_ptr: Option<usize>,
    material_strong_count: Option<usize>,
) -> FrameRecord {
    let (hdr_sha256, rgba8_sha256) = frame_digests(&step.out);
    FrameRecord {
        label,
        phase,
        tick: step.tick,
        wall_ms: step.wall_ms,
        delta: step.delta,
        hdr_sha256,
        rgba8_sha256,
        nonblack_pixels: nonblack_pixels(&step.out.rgba8),
        mean_rgb_u8: mean_rgb(&step.out.rgba8),
        draw_calls: step.out.telemetry.draw_calls,
        triangles: step.out.telemetry.triangles,
        total_frame_ms: step.out.total_frame_ms,
        trim_stats,
        material_ptr,
        material_strong_count,
        out: step.out,
    }
}

fn frame_json(frame: &FrameRecord) -> Value {
    json!({
        "label": frame.label,
        "phase": frame.phase,
        "tick": frame.tick,
        "width": frame.out.width,
        "height": frame.out.height,
        "used_hardware_gpu": frame.out.used_hardware_gpu,
        "hdr_sha256": frame.hdr_sha256,
        "rgba8_sha256": frame.rgba8_sha256,
        "nonblack_pixels": frame.nonblack_pixels,
        "mean_rgb_u8": frame.mean_rgb_u8,
        "draw_calls": frame.draw_calls,
        "triangles": frame.triangles,
        "total_frame_ms": frame.total_frame_ms,
        "harness_wall_ms": frame.wall_ms,
        "gpu_alloc_delta": alloc_json(frame.delta),
        "trim_stats": frame.trim_stats.map(|stats| json!({
            "frames_considered": stats.frames_considered,
            "frames_emitted": stats.frames_emitted,
            "material_arc_binds": stats.material_arc_binds,
        })),
        "material_arc_ptr": frame.material_ptr,
        "material_arc_strong_count": frame.material_strong_count,
    })
}

/// Pointer and strong count of the selected region's cached Arc in the runtime's
/// set. Taking the reference from `region()` avoids an extra lookup clone.
fn trim_identity(runtime: &PlayerRuntime, region: &str) -> Option<(usize, usize)> {
    let material = runtime.trim_mip_tail_materials()?.region(region)?;
    Some((
        Arc::as_ptr(&material.material) as usize,
        Arc::strong_count(&material.material),
    ))
}

/// Off warm-up -> attach (disabled, unselected) -> disabled frame -> select +
/// enable -> ON_FRAMES trim frames -> disable -> off again.
fn run_trim_sequence(
    runtime: &mut PlayerRuntime,
    set: TrimMipTailMaterialSet,
    placement: TrimMipTailQuadPlacement,
    region: &str,
    width: u32,
    height: u32,
    expected_ptr: usize,
) -> Result<Vec<FrameRecord>, Box<dyn Error>> {
    let mut frames = Vec::new();

    for index in 1..=OFF_WARMUP_FRAMES {
        let step = step_render(runtime, width, height)?;
        frames.push(make_frame(
            format!("off_warmup_{index}"),
            "off_before_attach",
            step,
            None,
            None,
            None,
        ));
    }

    runtime.attach_trim_mip_tail_materials(set, placement);
    if runtime.trim_mip_tail_materials_enabled() {
        return Err("attachment must start disabled".into());
    }
    if runtime.set_trim_mip_tail_materials_enabled(true) {
        return Err("enabling before selecting a region must be rejected".into());
    }
    if runtime.trim_mip_tail_region().is_some() {
        return Err("attachment must start with no selected region".into());
    }
    if !runtime.select_trim_mip_tail_region(region) {
        return Err(format!("loaded set has no region '{region}'").into());
    }

    let step = step_render(runtime, width, height)?;
    let stats = runtime
        .trim_mip_tail_runtime_stats()
        .ok_or("attachment stats missing")?;
    if stats.frames_emitted != 0 {
        return Err("disabled attachment emitted a trim draw".into());
    }
    let identity = trim_identity(runtime, region);
    frames.push(make_frame(
        "attached_disabled".into(),
        "attached_disabled",
        step,
        Some(stats),
        identity.map(|value| value.0),
        identity.map(|value| value.1),
    ));

    if !runtime.set_trim_mip_tail_materials_enabled(true) {
        return Err("enabling with a selected region failed".into());
    }
    for index in 1..=ON_FRAMES {
        let step = step_render(runtime, width, height)?;
        let stats = runtime
            .trim_mip_tail_runtime_stats()
            .ok_or("attachment stats missing")?;
        let identity = trim_identity(runtime, region).ok_or("selected region missing after frame")?;
        if identity.0 != expected_ptr {
            return Err(format!(
                "cached Arc identity changed on on frame {index}: expected {expected_ptr:#x}, got {:#x}",
                identity.0
            )
            .into());
        }
        frames.push(make_frame(
            format!("on_{index}"),
            "trim_on",
            step,
            Some(stats),
            Some(identity.0),
            Some(identity.1),
        ));
    }

    if !runtime.set_trim_mip_tail_materials_enabled(false) {
        return Err("disable after the trim frames failed".into());
    }
    for index in 1..=OFF_AFTER_FRAMES {
        let step = step_render(runtime, width, height)?;
        let stats = runtime
            .trim_mip_tail_runtime_stats()
            .ok_or("attachment stats missing")?;
        let identity = trim_identity(runtime, region);
        frames.push(make_frame(
            format!("off_after_{index}"),
            "off_after_disable",
            step,
            Some(stats),
            identity.map(|value| value.0),
            identity.map(|value| value.1),
        ));
    }

    Ok(frames)
}

fn run_control_sequence(
    runtime: &mut PlayerRuntime,
    width: u32,
    height: u32,
) -> Result<Vec<FrameRecord>, Box<dyn Error>> {
    let count = OFF_WARMUP_FRAMES + 1 + ON_FRAMES + OFF_AFTER_FRAMES;
    let mut frames = Vec::with_capacity(count);
    for index in 1..=count {
        let step = step_render(runtime, width, height)?;
        frames.push(make_frame(
            format!("control_{index}"),
            "never_attached_control",
            step,
            None,
            None,
            None,
        ));
    }
    Ok(frames)
}

// ------------------------------------------------------------------------------------------
// Checks + artifact helpers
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

fn artifact_record(path: &Path, role: &str) -> Result<Value, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let (width, height) = image::image_dimensions(path)?;
    Ok(json!({
        "role": role,
        "file": path.file_name().and_then(|name| name.to_str()).unwrap_or_default(),
        "width": width,
        "height": height,
        "bytes": bytes.len(),
        "sha256": sha256_hex(&bytes),
    }))
}

fn same_frame(a: &FrameRecord, b: &FrameRecord) -> bool {
    a.hdr_sha256 == b.hdr_sha256 && a.rgba8_sha256 == b.rgba8_sha256
}

fn main() {
    if let Err(error) = run() {
        eprintln!("matsynth_trim_mip_tail_runtime_proof: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = parse_args().map_err(std::io::Error::other)?;

    let spec_bytes = fs::read(args.fixture.join("trim_sheet_spec.json"))?;
    let spec: TrimSheetSpec = serde_json::from_slice(&spec_bytes)?;
    spec.validate().map_err(std::io::Error::other)?;
    let manifest_bytes = fs::read(&args.manifest)?;
    let manifest_sha256 = sha256_hex(&manifest_bytes);
    let spec_sha256 = sha256_hex(&spec_bytes);

    let load_started = Instant::now();
    let set = TrimMipTailMaterialSet::load(&args.manifest, Some(&spec))?;
    let load_ms = load_started.elapsed().as_secs_f64() * 1000.0;
    let loader_calls = 1_u32;
    let verification_at_load: TrimMipTailFileVerification = set.verification();
    let validation_report = set
        .validation_report()
        .cloned()
        .ok_or("loader returned no spec-bound validation report")?;
    let manifest_value = serde_json::to_value(set.manifest())?;
    let selected_region = args.region.clone();
    let selected = set
        .region(&selected_region)
        .ok_or_else(|| format!("loaded material set has no region '{selected_region}'"))?;
    let expected_arc_ptr = Arc::as_ptr(&selected.material) as usize;
    let selected_mip_levels = selected.mip_level_count;
    let selected_level_dimensions = selected.level_dimensions.clone();
    let selected_wrap = (selected.wrap_u, selected.wrap_v);
    let regions_summary: Vec<Value> = set
        .regions()
        .iter()
        .map(|region| {
            json!({
                "region_id": region.region_id,
                "width": region.width,
                "height": region.height,
                "mip_levels": region.mip_level_count,
                "level_dimensions": region.level_dimensions,
                "wrap_u": region.wrap_u,
                "wrap_v": region.wrap_v,
                "material_arc_ptr": Arc::as_ptr(&region.material) as usize,
            })
        })
        .collect();

    let (placement, region_physical_rect) = placement_for_region(&spec, &selected_region)?;

    // Twin runtime: identical scene and identical step/render count, never attaches a set.
    let mut runtime_a = PlayerRuntime::new(proof_scene());
    let mut runtime_control = PlayerRuntime::new(proof_scene());
    let adapter = runtime_a.render_device.adapter_summary();
    let hardware = runtime_a.render_device.is_hardware_accelerated();
    if !hardware {
        return Err("matsynth_trim_mip_tail_runtime_proof requires a hardware GPU".into());
    }
    let adapter_info = runtime_a.render_device.adapter().map(|adapter| {
        let info = adapter.get_info();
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
    let gpu_metrics_before = runtime_a
        .render_device
        .unified_renderer_mut()
        .gpu_alloc_metrics();

    let frames_a = run_trim_sequence(
        &mut runtime_a,
        set,
        placement,
        &selected_region,
        args.width,
        args.height,
        expected_arc_ptr,
    )?;
    if frames_a.len() != OFF_WARMUP_FRAMES + 1 + ON_FRAMES + OFF_AFTER_FRAMES {
        return Err("unexpected runtime A frame count".into());
    }
    let gpu_metrics_after = runtime_a
        .render_device
        .unified_renderer_mut()
        .gpu_alloc_metrics();

    let frames_control = run_control_sequence(&mut runtime_control, args.width, args.height)?;
    if frames_control.len() != frames_a.len() {
        return Err("control and trim sequence frame counts differ".into());
    }

    let set_after = runtime_a
        .trim_mip_tail_materials()
        .ok_or("runtime lost the attached trim material set")?;
    let verification_after = set_after.verification();
    if verification_after != verification_at_load {
        return Err("loader verification counters changed during rendering".into());
    }
    let ptr_after = set_after
        .material(&selected_region)
        .map(|material| Arc::as_ptr(&material) as usize);
    if ptr_after != Some(expected_arc_ptr) {
        return Err("loaded set no longer hands back the selected cached Arc".into());
    }
    let final_stats = runtime_a
        .trim_mip_tail_runtime_stats()
        .ok_or("attachment stats missing after sequence")?;
    let loader_calls_after_main = loader_calls;

    // Fresh runtime + fresh set: same steps, same ticks -> identical frame digests.
    let replay_load_started = Instant::now();
    let set_b = TrimMipTailMaterialSet::load(&args.manifest, Some(&spec))?;
    let replay_load_ms = replay_load_started.elapsed().as_secs_f64() * 1000.0;
    let expected_ptr_b = Arc::as_ptr(
        &set_b
            .material(&selected_region)
            .ok_or("replay set missing selected region")?,
    ) as usize;
    let mut runtime_b = PlayerRuntime::new(proof_scene());
    let frames_b = run_trim_sequence(
        &mut runtime_b,
        set_b,
        placement,
        &selected_region,
        args.width,
        args.height,
        expected_ptr_b,
    )?;
    let replay_deterministic = frames_a.len() == frames_b.len()
        && frames_a
            .iter()
            .zip(frames_b.iter())
            .all(|(a, b)| same_frame(a, b));

    // ---- checks ----------------------------------------------------------------------
    let mut checks = Checks::new();
    checks.check(
        "hardware_adapter",
        hardware && frames_a.iter().all(|frame| frame.out.used_hardware_gpu),
        format!("{adapter}"),
    );
    let contract_ok = validation_report.region_count == 12
        && validation_report.level_count == 84
        && validation_report.artifact_count == 336
        && validation_report.total_artifact_bytes == 32_290_254
        && verification_at_load.files_checked == 336
        && verification_at_load.dimension_checks == 336
        && verification_at_load.total_bytes == 32_290_254
        && set_after.len() == 12
        && selected_mip_levels == 7;
    checks.check(
        "loader_contract_and_hash_stats",
        contract_ok,
        format!(
            "regions=12 levels=84 artifacts=336 bytes={} files_checked={} dimension_checks={} selected_mip_levels={}",
            verification_at_load.total_bytes, verification_at_load.files_checked,
            verification_at_load.dimension_checks, selected_mip_levels
        ),
    );
    let attached_disabled = &frames_a[OFF_WARMUP_FRAMES];
    checks.check(
        "attachment_starts_disabled_and_unselected",
        attached_disabled.phase == "attached_disabled"
            && attached_disabled.trim_stats.map(|stats| stats.frames_emitted) == Some(0)
            && attached_disabled.trim_stats.map(|stats| stats.frames_considered) == Some(1),
        format!(
            "disabled-frame stats: considered={:?} emitted={:?}",
            attached_disabled.trim_stats.map(|stats| stats.frames_considered),
            attached_disabled.trim_stats.map(|stats| stats.frames_emitted)
        ),
    );
    let off_before_match = (0..OFF_WARMUP_FRAMES)
        .all(|index| same_frame(&frames_a[index], &frames_control[index]));
    checks.check(
        "off_before_frames_match_never_attached_control",
        off_before_match,
        format!("{OFF_WARMUP_FRAMES} warm-up off frames compared"),
    );
    checks.check(
        "attached_disabled_frame_matches_control",
        same_frame(attached_disabled, &frames_control[OFF_WARMUP_FRAMES]),
        format!(
            "attached/disabled hdr={} rgba8={}",
            attached_disabled.hdr_sha256, attached_disabled.rgba8_sha256
        ),
    );

    let on_start = OFF_WARMUP_FRAMES + 1;
    let on_indices: Vec<usize> = (on_start..on_start + ON_FRAMES).collect();
    let mut on_stats_ok = true;
    let mut on_identity_ok = true;
    let mut on_draw_delta_ok = true;
    let mut strong_counts = Vec::new();
    for (ordinal, &index) in on_indices.iter().enumerate() {
        let frame = &frames_a[index];
        let stats = frame.trim_stats.ok_or("on frame missing trim stats")?;
        on_stats_ok &= stats.frames_considered == (ordinal as u64 + 2)
            && stats.frames_emitted == ordinal as u64 + 1
            && stats.material_arc_binds == ordinal as u64 + 1;
        on_identity_ok &= frame.material_ptr == Some(expected_arc_ptr);
        let control = &frames_control[index];
        on_draw_delta_ok &= frame.draw_calls == control.draw_calls + 1
            && frame.triangles == control.triangles + 2;
        strong_counts.push(frame.material_strong_count.unwrap_or(0));
    }
    checks.check(
        "trim_frames_emit_one_cached_material_quad_each",
        on_stats_ok && on_identity_ok && on_draw_delta_ok,
        format!(
            "on frames={ON_FRAMES}; frame stats frames_emitted=1..{ON_FRAMES}; \
             material_arc_ptr stable={on_identity_ok}; draw_calls +1 / triangles +2 per on frame={on_draw_delta_ok}"
        ),
    );
    let strong_steady = strong_counts.len() >= 2
        && strong_counts.iter().all(|count| *count == strong_counts[0])
        && strong_counts[0] > attached_disabled.material_strong_count.unwrap_or(usize::MAX);
    checks.check(
        "cached_arc_strong_count_steady_across_on_frames",
        strong_steady,
        format!(
            "strong count: attached_disabled={:?} on frames={strong_counts:?} after off_after={:?}",
            attached_disabled.material_strong_count,
            frames_a.last().and_then(|frame| frame.material_strong_count)
        ),
    );
    checks.check(
        "loader_stats_unchanged_after_runtime_frames",
        verification_after == verification_at_load && ptr_after == Some(expected_arc_ptr),
        format!(
            "loader calls main sequence={loader_calls_after_main}; \
             verification unchanged after {} frames; cached Arc ptr unchanged",
            frames_a.len()
        ),
    );

    let on_diffs: Vec<Value> = on_indices
        .iter()
        .map(|&index| {
            let diff = diff_hdr(
                &frames_control[index].out.hdr_rgba32f,
                &frames_a[index].out.hdr_rgba32f,
            );
            json!({
                "on_frame": frames_a[index].label,
                "control_frame": frames_control[index].label,
                "tick": frames_a[index].tick,
                "hdr_hashes_differ": frames_a[index].hdr_sha256 != frames_control[index].hdr_sha256,
                "rgba8_hashes_differ": frames_a[index].rgba8_sha256 != frames_control[index].rgba8_sha256,
                "diff": diff_json(&diff),
            })
        })
        .collect();
    checks.check(
        "on_frames_change_pixels_vs_aligned_never_attached_control",
        on_indices.iter().all(|&index| {
            frames_a[index].hdr_sha256 != frames_control[index].hdr_sha256
                && frames_a[index].rgba8_sha256 != frames_control[index].rgba8_sha256
        }),
        format!("{ON_FRAMES} on frames differ from same-tick control"),
    );

    let off_after_start = on_start + ON_FRAMES;
    let off_after_match = (off_after_start..frames_a.len())
        .all(|index| same_frame(&frames_a[index], &frames_control[index]));
    checks.check(
        "off_after_disable_matches_control",
        off_after_match,
        format!(
            "{OFF_AFTER_FRAMES} frames after disabling compared; hdr equal={off_after_match}"
        ),
    );

    // Pooled GPU allocation deltas: the frame that adds the trim draw may grow pooled buffers;
    // after that, every subsequent frame in this sequence must reuse (deltas zero).
    let pooled_zero_after_trim_draw = frames_a
        .iter()
        .skip(on_start + 1)
        .all(|frame| zero_pool_alloc(frame.delta));
    let pooled_zero_for_on_steady = frames_a[on_start + 1..on_start + ON_FRAMES]
        .iter()
        .all(|frame| zero_pool_alloc(frame.delta));
    checks.check(
        "steady_frames_zero_pooled_gpu_allocations",
        pooled_zero_after_trim_draw && pooled_zero_for_on_steady,
        format!(
            "after first trim frame: {:?}; on frames 2..{}: {:?}",
            frames_a
                .iter()
                .skip(on_start + 1)
                .map(|frame| alloc_json(frame.delta))
                .collect::<Vec<_>>(),
            ON_FRAMES,
            frames_a[on_start + 1..on_start + ON_FRAMES]
                .iter()
                .map(|frame| alloc_json(frame.delta))
                .collect::<Vec<_>>()
        ),
    );
    checks.check(
        "deterministic_replay_fresh_runtime_fresh_set",
        replay_deterministic,
        format!(
            "runtime B (fresh runtime, fresh loader call) matches all {} frame HDR+RGBA8 hashes",
            frames_b.len()
        ),
    );

    let total_checks = checks.entries.len();
    let passed_checks = checks.passed();
    let all_pass = checks.all_pass();

    // ---- write captures + receipts ----------------------------------------------------
    fs::create_dir_all(&args.out)?;
    let off_png = args.out.join("capture-off.png");
    let on_png = args.out.join("capture-on.png");
    let off_after_png = args.out.join("capture-off-after.png");
    let control_on_png = args.out.join("capture-off-control-on-tick.png");
    let diff_png = args.out.join("capture-on-minus-off.png");
    save_png(&off_png, args.width, args.height, &attached_disabled.out.rgba8)?;
    save_png(&on_png, args.width, args.height, &frames_a[on_indices[ON_FRAMES - 1]].out.rgba8)?;
    save_png(
        &off_after_png,
        args.width,
        args.height,
        &frames_a[off_after_start].out.rgba8,
    )?;
    save_png(
        &control_on_png,
        args.width,
        args.height,
        &frames_control[on_indices[ON_FRAMES - 1]].out.rgba8,
    )?;
    save_diff_png(
        &diff_png,
        args.width,
        args.height,
        &frames_control[on_indices[ON_FRAMES - 1]].out.hdr_rgba32f,
        &frames_a[on_indices[ON_FRAMES - 1]].out.hdr_rgba32f,
    )?;

    let frames_json: Vec<Value> = frames_a.iter().map(frame_json).collect();
    let control_json: Vec<Value> = frames_control.iter().map(frame_json).collect();

    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "format_version": 1,
        "date": "2026-12-21",
        "status": if all_pass { "pass" } else { "fail" },
        "checks_passed": passed_checks,
        "checks_total": total_checks,
        "checks": checks.to_json(),
        "adapter": adapter,
        "adapter_info": adapter_info,
        "scene": {
            "name": "TrimMipTailRuntimeProof",
            "nodes": ["Backdrop MeshInstance3D (7.0 x 4.5 x 0.05 slab at z=-0.35, rgb 0.18/0.20/0.24, roughness 0.75, no shadows)",
                      "Key DirectionalLight3D (travel [0.58,-0.48,-0.66], rgb [1.0,0.95,0.85], energy 3.4, no shadow map)",
                      "ProofCamera Camera3D (position [0,0,5.2], target [0,0,0], fov 30)"],
            "camera": {"position": [0.0, 0.0, 5.2], "target": [0.0, 0.0, 0.0], "fov_y_degrees": 30.0, "projection": "perspective"},
            "pipeline_config": "PlayerRuntime default (UnifiedPipelineConfig::default(), ray_config default off); the runtime's normal unified_scene_input path",
        },
        "runtime": {
            "entry": "PlayerRuntime::render_offscreen_unified_hdr(width, height)",
            "frame_input_builder": "PlayerRuntime::unified_scene_input (private) — now appends TrimMipTailRuntimeAttachment::frame_draw()",
            "attach_api": "PlayerRuntime::attach_trim_mip_tail_materials(TrimMipTailMaterialSet, TrimMipTailQuadPlacement)",
            "select_api": "PlayerRuntime::select_trim_mip_tail_region(region_id) -> bool",
            "enable_api": "PlayerRuntime::set_trim_mip_tail_materials_enabled(bool) -> bool",
            "getter_api": "PlayerRuntime::trim_mip_tail_materials() / trim_mip_tail_runtime_stats() / trim_mip_tail_region()",
            "disabled_by_default": true,
            "unselected_by_default": true,
            "width": args.width,
            "height": args.height,
            "dt_seconds": DT_SECONDS,
            "warmup_off_frames": OFF_WARMUP_FRAMES,
            "on_frames": ON_FRAMES,
            "off_after_frames": OFF_AFTER_FRAMES,
        },
        "placement": {
            "center": placement.center,
            "width_m": placement.width_m,
            "height_m": placement.height_m,
            "yaw_radians": placement.yaw_radians,
            "spec_physical_rect": {"x": region_physical_rect.0, "y": region_physical_rect.1},
            "note": "placement preserves the selected spec region's physical rect aspect; width=4.0 m; UV origin top-left, CCW quad facing +Z",
        },
        "loader": {
            "module": "foreplay_player::trim_mip_tail_materials",
            "call": "TrimMipTailMaterialSet::load(&manifest, Some(&spec))",
            "calls_in_main_sequence": loader_calls_after_main,
            "calls_including_replay": 2,
            "per_frame_loader_or_hash_calls": 0,
            "per_frame_loader_or_hash_calls_scope": "by construction: PlayerRuntime::unified_scene_input only calls TrimMipTailRuntimeAttachment::frame_draw (cached Arc clone + 4 vertices); no load/hash/decode function is reachable from that path. Measured confirmation: loader verification counters and Arc pointer unchanged after every frame; frames_considered/emitted counters show one Arc bind per emitted frame.",
            "manifest_path": args.manifest.display().to_string(),
            "manifest_sha256": manifest_sha256,
            "manifest_bytes": manifest_bytes.len(),
            "fixture_spec_path": args.fixture.join("trim_sheet_spec.json").display().to_string(),
            "fixture_spec_sha256": spec_sha256,
            "load_wall_ms": load_ms,
            "replay_load_wall_ms": replay_load_ms,
            "verification": verification_at_load,
            "validation_report": validation_report,
            "regions_loaded": 12,
            "maps_per_region": 4,
            "mip_levels_per_map": 7,
            "selected_region": selected_region,
            "selected_mip_levels": selected_mip_levels,
            "selected_level_dimensions": selected_level_dimensions,
            "selected_wrap": {"u": selected_wrap.0, "v": selected_wrap.1},
            "regions": regions_summary,
            "manifest_summary": {
                "schema": manifest_value.get("schema"),
                "format_version": manifest_value.get("format_version"),
                "source_asset_id": manifest_value.get("source_asset_id"),
                "max_mip_level": manifest_value.get("max_mip_level"),
                "sampling": manifest_value.get("sampling"),
            },
            "verification_unchanged_after_frames": verification_after == verification_at_load,
            "cached_arc_ptr_expected": expected_arc_ptr,
            "cached_arc_ptr_after_frames": ptr_after,
            "final_runtime_stats": {
                "frames_considered": final_stats.frames_considered,
                "frames_emitted": final_stats.frames_emitted,
                "material_arc_binds": final_stats.material_arc_binds,
            },
        },
        "frames": frames_json,
        "control_frames": control_json,
        "on_off_pixel_diffs": on_diffs,
        "gpu_alloc_metrics": {
            "before": alloc_json(gpu_metrics_before),
            "after_all_frames": alloc_json(gpu_metrics_after),
            "after_all_frames_delta_since_before": alloc_json(gpu_metrics_after.delta_since(gpu_metrics_before)),
            "scope_note": "GpuAllocMetrics instruments the unified renderer's pooled textures/buffers/bind groups only. Imported material textures and bind groups are created through device.create_* in ImportedMaterialLayout::material and are not counted here. Cached-material reuse is evidenced by the stable Arc pointer and strong count across on frames plus the imported-material cache's pointer-keyed lookup.",
        },
        "deterministic_replay": {
            "fresh_runtime": true,
            "fresh_set_loader_calls": 1,
            "replay_load_wall_ms": replay_load_ms,
            "frames_compared": frames_a.len(),
            "all_frame_hdr_and_rgba8_hashes_equal": replay_deterministic,
            "replay_expected_arc_ptr": expected_ptr_b,
        },
        "artifacts": [
            {"role": "off_before_attach (attached_disabled frame)", "file": "capture-off.png"},
            {"role": "on_final (last trim frame)", "file": "capture-on.png"},
            {"role": "off_after_disable", "file": "capture-off-after.png"},
            {"role": "never_attached_control on the final on tick", "file": "capture-off-control-on-tick.png"},
            {"role": "sqrt-tonemapped abs(HDR(on) - HDR(control)) on the final on tick", "file": "capture-on-minus-off.png"},
        ],
        "limitations": [
            "Proof-level runtime integration only: the caller explicitly attaches a loaded set and selects a region via PlayerRuntime APIs. No scene/material asset reference, editor/asset-catalog entry, cook/pack step or automatic producer loads or selects it; the windowed main loop has no trim scene node.",
            "The runtime draws one upright two-triangle quad per frame for one selected region, not a general mesh/material binder. It is opaque, unshadowed, no alpha, no anisotropy/mip bias/POM.",
            "Eager, in-memory set: the loader verified 336 files / 32,290,254 bytes and decoded ~96 MiB RGBA8 up front, then was called once for the main sequence (plus once for the replay). No streaming/lazy load/eviction.",
            "Reuse scope: during consecutive on frames the cached Arc is the same pointer and its strong count is steady (renderer imported-material cache holds it). Imported-material GPU uploads are not instrumented by GpuAllocMetrics. After disabling, the renderer imported-material cache is prepared only from the current frame's referenced materials, so a later re-enable may re-upload the bind group (no file re-read/hash/decode); re-enable was not measured here.",
            "GpuAllocMetrics covers only the renderer's pooled textures/buffers/bind groups; it does not count imported-material device.create_* uploads. Steady-frame zero deltas therefore do not prove zero imported uploads. The stable Arc pointer + strong count + pointer-keyed ImportedMaterialCache::prepare support reuse within the consecutive on frames.",
            "This capture uses PlayerRuntime default pipeline config (SSGI/SSR/SSS/fog/decals enabled, ray config default off) at 512x256 on the proof scene; not a full game scene, GI/shadow/quality or performance claim. Wall times are harness CPU wall clock around render_offscreen_unified_hdr including readback; no GPU timestamp claim.",
            "Packed 12-region atlas gutter is still 0 px and untouched; only the contract's per-region isolated mip chains are consumed. No new mip generation.",
            "No sampler LOD is instrumented: width_minification is an estimate from texture width / on-screen quad width. TAA is off by default here; SSGI/SSR history is why the twin control matters.",
        ],
    });
    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, serde_json::to_vec_pretty(&receipt)?)?;

    let mut artifacts = Vec::new();
    for (path, role) in [
        (&off_png, "runtime off frame (attached, disabled) before on"),
        (&on_png, "runtime on frame, final trim frame"),
        (&off_after_png, "runtime off-after frame after disabling the trim quad"),
        (&control_on_png, "never-attached twin control on the final on tick"),
        (&diff_png, "sqrt-tonemapped abs(HDR(on) - HDR(control)) on the final on tick"),
    ] {
        artifacts.push(artifact_record(path, role)?);
    }
    let receipt_bytes = fs::read(&receipt_path)?;
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "format_version": 1,
        "date": "2026-12-21",
        "status": if all_pass { "pass" } else { "fail" },
        "checks_passed": passed_checks,
        "checks_total": total_checks,
        "adapter": adapter,
        "selected_region": selected_region,
        "loader": {
            "calls_in_main_sequence": loader_calls_after_main,
            "calls_including_replay": 2,
            "verification": verification_at_load,
            "load_wall_ms": load_ms,
            "manifest_sha256": manifest_sha256,
        },
        "receipt": {
            "file": "receipt.json",
            "bytes": receipt_bytes.len(),
            "sha256": sha256_hex(&receipt_bytes),
        },
        "artifacts": artifacts,
        "totals": {
            "frames_recorded_main": frames_a.len(),
            "frames_recorded_control": frames_control.len(),
            "frames_on": ON_FRAMES,
            "on_frames_changed_vs_control": on_diffs.iter().filter(|d| d["hdr_hashes_differ"].as_bool() == Some(true)).count(),
            "deterministic_replay": replay_deterministic,
            "off_after_matches_control": off_after_match,
        },
    });
    fs::write(
        args.out.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;

    println!(
        "status: {} ({}/{} checks); loader 12 regions / {} files verified / {} bytes / {} levels; \
         selected '{}' ({}x{} m quad); frames: {} main, {} control; \
         replay deterministic: {}; off-after matches control: {}",
        if all_pass { "PASS" } else { "FAIL" },
        passed_checks,
        total_checks,
        verification_at_load.files_checked,
        verification_at_load.total_bytes,
        validation_report.level_count,
        selected_region,
        placement.width_m,
        placement.height_m,
        frames_a.len(),
        frames_control.len(),
        replay_deterministic,
        off_after_match
    );
    for (name, ok, detail) in &checks.entries {
        println!("  [{}] {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    if !all_pass {
        return Err(format!("{}/{} checks failed", total_checks - passed_checks, total_checks).into());
    }
    Ok(())
}
