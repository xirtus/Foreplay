// SPDX-License-Identifier: MPL-2.0
//! Continuum C-02 zero-copy parity proof — Wave M G4q.
//!
//! Quantifies the content difference between the two unified readback modes on the real
//! 100k `PlayerRuntime` Continuum scene, and measures the shared-content configuration:
//!
//! * **ZeroCopyGpuOnly** (`render_scene_unified_zero_copy` → `ZeroCopyViewportBridge`):
//!   the live readback-free path. It skips SSGI/SSR/SSS/fog/TAA/decals/`.gdshader`/rays.
//! * **BlockingCapture** (`render_scene_unified_hdr`, default `UnifiedPipelineConfig`):
//!   the offline reference path. For the production 100k scene the *only* live
//!   blocking-only stage is the SSGI/SSR stack (`enable_ssgi`/`enable_ssr` default true;
//!   decals/fog/SSS have no input, TAA is off by default, `.gdshader` draws are empty).
//!
//! Four runs of the same 24-step 100k sequence, same recipe, same clock, fresh runtimes:
//!
//! | run | config | path |
//! |---|---|---|
//! | zero_copy_default | `UnifiedPipelineConfig::default()` | ZeroCopyGpuOnly |
//! | blocking_default | `UnifiedPipelineConfig::default()` | BlockingCapture |
//! | zero_copy_shared | `apply_zero_copy_shared_content_policy()` | ZeroCopyGpuOnly |
//! | blocking_shared | `apply_zero_copy_shared_content_policy()` | BlockingCapture |
//!
//! Comparisons: default zero-copy vs default blocking (the actual production content
//! gap), shared-policy zero-copy vs shared-policy blocking (the equal-content parity
//! test), zero-copy default vs shared (flag invariance), blocking default vs shared
//! (what the SSGI/SSR stage contributes). Uses the public
//! `PlayerRuntime::unified_scene_input()` builder so the same frame input is submitted to
//! both readback modes.
//!
//! Not claimed: GPU timing or 60 Hz; presentation/swapchain. Per-pixel differences are
//! RGBA8 (`Rgba8Unorm`) after tonemap. Zero-copy HDR/depth are not materialised.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use foreplay_ir::{
    CONTINUUM_RECIPE_SCHEMA, ContinuumBudgetTier, ContinuumRecipe, IrScene, IrValue, NodeId,
};
use foreplay_player::PlayerRuntime;
use foreplay_player::continuum_producer::ContinuumParticleProducer;
use foreplay_player::runtime::create_ir_node;
use foreplay_render::gpu_scratch::{
    blocking_readback_map_batches, blocking_readback_mapped_buffers, map_and_wait_read_buffers,
};
use foreplay_render::{UnifiedRenderFrameOutput, ZeroCopyViewportBridge};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const RECEIPT_SCHEMA: &str = "continuum.c02-zero-copy-parity-receipt/v1";
const MANIFEST_SCHEMA: &str = "continuum.c02-zero-copy-parity-manifest/v1";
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
const WARMUP_OFF_FRAMES: usize = 3;
const OFF_AGAIN_FRAMES: usize = 2;

const USAGE: &str = "\
continuum_c02_zero_copy_parity_proof — Wave M G4q zero-copy vs BlockingCapture content parity

USAGE:
    continuum_c02_zero_copy_parity_proof [--out <dir>] [--steps <n>] [--size <n>] [--repo-root <dir>]

  --out <dir>        Output directory for receipt.json, manifest.json and PNG captures
                     (default: docs/design/continuum-c02-zero-copy-parity-v1)
  --steps <n>        Enabled resident steps after the 3 off warm-up frames (default 24, min 2)
  --size <n>         Square capture size in pixels (default 192)
  --repo-root <dir>  Repository root for source hashes in manifest.json (default: .)
";

// ------------------------------------------------------------------------------------------
// Proof scene — identical to the G4n C-02 readback-free proof / 100k runtime scene shape
// ------------------------------------------------------------------------------------------

fn node_id(index: u32) -> NodeId {
    NodeId {
        generation: std::num::NonZeroU32::new(1).unwrap(),
        index,
    }
}

fn proof_scene() -> IrScene {
    let mut scene = IrScene::new("ContinuumC02ZeroCopyParityProof");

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
// Hashing / diff / JSON helpers
// ------------------------------------------------------------------------------------------

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() - 1) as f64 * p).ceil() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

/// Per-pixel RGBA8 diff statistics between two same-size frames.
struct PixelDiff {
    total_pixels: u64,
    changed_pixels: u64,
    mean_abs_channel_delta: f64,
    max_abs_channel_delta: u8,
    peak_p50: f64,
    peak_p95: f64,
    peak_p99: f64,
    exact_bytes_equal: bool,
}

fn diff_rgba8(a: &[u8], b: &[u8]) -> PixelDiff {
    let pixels = a.len().min(b.len()) / 4;
    let mut changed = 0u64;
    let mut sum = 0.0_f64;
    let mut max_delta = 0u8;
    let mut peaks = Vec::with_capacity(pixels);
    for i in 0..pixels {
        let mut pixel_changed = false;
        let mut peak = 0u8;
        for c in 0..4 {
            let delta = a[i * 4 + c].abs_diff(b[i * 4 + c]);
            sum += delta as f64;
            max_delta = max_delta.max(delta);
            if delta > 0 {
                pixel_changed = true;
            }
            if c < 3 {
                peak = peak.max(delta);
            }
        }
        if pixel_changed {
            changed += 1;
        }
        peaks.push(peak as f64);
    }
    peaks.sort_by(|x, y| x.total_cmp(y));
    PixelDiff {
        total_pixels: pixels as u64,
        changed_pixels: changed,
        mean_abs_channel_delta: sum / (pixels.max(1) * 4) as f64,
        max_abs_channel_delta: max_delta,
        peak_p50: percentile(&peaks, 0.50),
        peak_p95: percentile(&peaks, 0.95),
        peak_p99: percentile(&peaks, 0.99),
        exact_bytes_equal: a == b,
    }
}

fn diff_json(a: &[u8], b: &[u8]) -> Value {
    let d = diff_rgba8(a, b);
    json!({
        "total_pixels": d.total_pixels,
        "changed_pixels": d.changed_pixels,
        "changed_percent": if d.total_pixels == 0 { 0.0 } else { d.changed_pixels as f64 * 100.0 / d.total_pixels as f64 },
        "mean_abs_channel_delta": d.mean_abs_channel_delta,
        "max_abs_channel_delta": d.max_abs_channel_delta,
        "per_pixel_peak_rgb_delta_p50": d.peak_p50,
        "per_pixel_peak_rgb_delta_p95": d.peak_p95,
        "per_pixel_peak_rgb_delta_p99": d.peak_p99,
        "exact_bytes_equal": d.exact_bytes_equal,
    })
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
    a: &[u8],
    b: &[u8],
) -> Result<(), String> {
    let mut bytes = vec![0u8; (width * height * 4) as usize];
    for i in 0..(width * height) as usize {
        let mut peak = 0u8;
        for c in 0..3 {
            peak = peak.max(a[i * 4 + c].abs_diff(b[i * 4 + c]));
        }
        let v = ((peak as f64 / 255.0).sqrt() * 255.0).round() as u8;
        bytes[i * 4] = v;
        bytes[i * 4 + 1] = v;
        bytes[i * 4 + 2] = v;
        bytes[i * 4 + 3] = 255;
    }
    let img = image::RgbaImage::from_raw(width, height, bytes)
        .ok_or_else(|| "diff buffer mismatch".to_string())?;
    img.save(path)
        .map_err(|e| format!("save {}: {e}", path.display()))
}

fn timing_summary(wall_ms: &[f64]) -> Value {
    let mut sorted = wall_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = if sorted.is_empty() {
        0.0
    } else {
        sorted.iter().sum::<f64>() / sorted.len() as f64
    };
    json!({
        "count": sorted.len(),
        "min_ms": sorted.first().copied().unwrap_or(0.0),
        "p50_ms": percentile(&sorted, 0.50),
        "p95_ms": percentile(&sorted, 0.95),
        "max_ms": sorted.last().copied().unwrap_or(0.0),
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
        "count": sorted.len(),
        "min": sorted.first().copied().unwrap_or(0),
        "p50": percentile(&sorted.iter().map(|&v| v as f64).collect::<Vec<_>>(), 0.50),
        "p95": percentile(&sorted.iter().map(|&v| v as f64).collect::<Vec<_>>(), 0.95),
        "max": sorted.last().copied().unwrap_or(0),
        "mean": mean,
    })
}

#[derive(Default)]
struct Checks {
    rows: Vec<Value>,
}

impl Checks {
    fn new() -> Self {
        Self::default()
    }

    fn check(&mut self, name: &str, ok: bool, detail: impl Into<String>) {
        self.rows.push(json!({
            "name": name,
            "pass": ok,
            "detail": detail.into(),
        }));
    }

    fn all_pass(&self) -> bool {
        self.rows.iter().all(|r| r["pass"].as_bool() == Some(true))
    }

    fn passed(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r["pass"].as_bool() == Some(true))
            .count()
    }

    fn failed(&self) -> usize {
        self.rows.len() - self.passed()
    }
}

// ------------------------------------------------------------------------------------------
// Run definitions
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderPath {
    ZeroCopy,
    BlockingCapture,
}

impl RenderPath {
    fn name(self) -> &'static str {
        match self {
            RenderPath::ZeroCopy => "zero_copy",
            RenderPath::BlockingCapture => "blocking_capture",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContentVariant {
    Default,
    SharedContent,
}

impl ContentVariant {
    fn name(self) -> &'static str {
        match self {
            ContentVariant::Default => "default",
            ContentVariant::SharedContent => "shared_content",
        }
    }
}

const ALL_RUNS: [(RenderPath, ContentVariant); 4] = [
    (RenderPath::ZeroCopy, ContentVariant::Default),
    (RenderPath::BlockingCapture, ContentVariant::Default),
    (RenderPath::ZeroCopy, ContentVariant::SharedContent),
    (RenderPath::BlockingCapture, ContentVariant::SharedContent),
];

fn run_key(path: RenderPath, variant: ContentVariant) -> String {
    format!("{}_{}", path.name(), variant.name())
}

struct CapturedFrame {
    label: String,
    tick: u64,
    sha256: String,
    rgba8: Vec<u8>,
    wall_ms: f64,
    map_batches: u64,
    mapped_buffers: u64,
    verification_map_batches: u64,
    verification_mapped_buffers: u64,
    draw_calls: u32,
    triangles: u32,
    gdshader_draws_executed: u32,
    particles_output_present: bool,
    ssgi_output_present: bool,
    hiz_mip_count: usize,
    sss_output_present: bool,
    fog_output_present: bool,
    taa_output_present: bool,
    decals_output_present: bool,
    hdr_rgba32f_len: usize,
    hdr_f16: Option<Vec<u16>>,
    depth_ndc_len: usize,
    zero_copy_output_empty: bool,
}

struct RunResult {
    path: RenderPath,
    variant: ContentVariant,
    frames: Vec<CapturedFrame>,
    adapter: String,
    hardware: bool,
    zero_copy_outputs_all_empty: bool,
    alive_after_step_1: Option<u32>,
    alive_after_last_step: Option<u32>,
    final_producer_frames_emitted: u64,
}

struct RenderedFrame {
    out: UnifiedRenderFrameOutput,
    pixels: Vec<u8>,
    wall_ms: f64,
    map_batches: u64,
    mapped_buffers: u64,
    verification_map_batches: u64,
    verification_mapped_buffers: u64,
}

/// Render one frame from the public `PlayerRuntime::unified_scene_input` builder through the
/// requested readback mode and configuration variant. For zero-copy the bridge readback is a
/// verification readback **after** the measured render call.
fn render_once(
    rt: &mut PlayerRuntime,
    bridge: &mut ZeroCopyViewportBridge,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    size: u32,
    path: RenderPath,
    variant: ContentVariant,
) -> Result<RenderedFrame, Box<dyn Error>> {
    let mut input = rt.unified_scene_input(size, size)?;
    if variant == ContentVariant::SharedContent {
        input.config.apply_zero_copy_shared_content_policy();
    }
    let batches_before = blocking_readback_map_batches();
    let buffers_before = blocking_readback_mapped_buffers();
    let t0 = Instant::now();
    let (out, pixels) = match path {
        RenderPath::BlockingCapture => {
            let out = rt.render_device.render_scene_unified_hdr(&input)?;
            let pixels = out.rgba8.clone();
            (out, pixels)
        }
        RenderPath::ZeroCopy => {
            if bridge.texture().is_none() || bridge.dimensions() != (size, size) {
                bridge.ensure_target(device, size, size);
            }
            let out = rt
                .render_device
                .render_scene_unified_zero_copy(&input, bridge)?;
            (out, Vec::new())
        }
    };
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let map_batches = blocking_readback_map_batches() - batches_before;
    let mapped_buffers = blocking_readback_mapped_buffers() - buffers_before;
    let (pixels, verification_map_batches, verification_mapped_buffers) = match path {
        RenderPath::BlockingCapture => (pixels, 0, 0),
        RenderPath::ZeroCopy => {
            let vb = blocking_readback_map_batches();
            let vmb = blocking_readback_mapped_buffers();
            let px = bridge.readback_rgba8(device, queue)?;
            (
                px,
                blocking_readback_map_batches() - vb,
                blocking_readback_mapped_buffers() - vmb,
            )
        }
    };
    Ok(RenderedFrame {
        out,
        pixels,
        wall_ms,
        map_batches,
        mapped_buffers,
        verification_map_batches,
        verification_mapped_buffers,
    })
}


/// Verification-only readback of the pre-tonemap `u_final_hdr` (`Rgba16Float`) texture as
/// raw f16 words (4 per pixel). This is a diagnostic after the measured render call.
fn readback_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    w: u32,
    h: u32,
) -> Result<Vec<u16>, Box<dyn Error>> {
    let unpadded = (w as usize) * 8;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded = unpadded.div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("parity_hdr_readback_staging"),
        size: (padded * h as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("parity_hdr_readback_encoder"),
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded as u32),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));
    map_and_wait_read_buffers(device, &[&staging])?;
    let slice = staging.slice(..);
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("hdr readback map failed: {e}"))?;
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for row in 0..h as usize {
        let start = row * padded;
        let row_bytes = &mapped[start..start + unpadded];
        for chunk in row_bytes.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}

fn diff_hdr_f16(a: &[u16], b: &[u16]) -> Value {
    let n = a.len().min(b.len());
    let mut differing_values = 0u64;
    let mut differing_pixels = 0u64;
    let mut max_ulp = 0u32;
    let mut first = Value::Null;
    for i in 0..n {
        if a[i] != b[i] {
            differing_values += 1;
            let delta = (a[i] as i32 - b[i] as i32).unsigned_abs();
            max_ulp = max_ulp.max(delta);
            if first.is_null() {
                first = json!({"pixel": i / 4, "channel": i % 4, "a_bits": a[i], "b_bits": b[i]});
            }
        }
    }
    for p in 0..(n / 4) {
        if a[p * 4..p * 4 + 4] != b[p * 4..p * 4 + 4] {
            differing_pixels += 1;
        }
    }
    json!({
        "values": n,
        "differing_values": differing_values,
        "differing_pixels": differing_pixels,
        "total_pixels": (n / 4) as u64,
        "max_f16_word_delta": max_ulp,
        "first_example": first,
        "exact": differing_values == 0,
    })
}

fn capture_from_rendered(label: String, tick: u64, f: RenderedFrame, hdr_f16: Option<Vec<u16>>) -> CapturedFrame {
    let zero_copy_output_empty =
        f.out.rgba8.is_empty() && f.out.hdr_rgba32f.is_empty() && f.out.depth_ndc.is_empty();
    CapturedFrame {
        label,
        tick,
        sha256: sha256_hex(&f.pixels),
        rgba8: f.pixels,
        wall_ms: f.wall_ms,
        map_batches: f.map_batches,
        mapped_buffers: f.mapped_buffers,
        verification_map_batches: f.verification_map_batches,
        verification_mapped_buffers: f.verification_mapped_buffers,
        draw_calls: f.out.telemetry.draw_calls,
        triangles: f.out.telemetry.triangles,
        gdshader_draws_executed: f.out.gdshader_draws_executed,
        particles_output_present: f.out.particles_output.is_some(),
        ssgi_output_present: f.out.ssgi_output.is_some(),
        hiz_mip_count: f.out.hiz_mip_count,
        sss_output_present: f.out.sss_output.is_some(),
        fog_output_present: f.out.fog_output.is_some(),
        taa_output_present: f.out.taa_output.is_some(),
        decals_output_present: f.out.decals_output.is_some(),
        hdr_rgba32f_len: f.out.hdr_rgba32f.len(),
        hdr_f16,
        depth_ndc_len: f.out.depth_ndc.len(),
        zero_copy_output_empty,
    }
}

fn read_alive(
    rt: &mut PlayerRuntime,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> Result<Option<u32>, Box<dyn Error>> {
    let renderer = rt.render_device.unified_renderer_mut();
    match renderer.particle_compaction_readback_with_device(device, queue) {
        Some(Ok(rb)) => Ok(Some(rb.alive_count())),
        Some(Err(e)) => Err(format!("particle compaction readback failed: {e}").into()),
        None => Ok(None),
    }
}

fn run_sequence(
    producer_template: &ContinuumParticleProducer,
    size: u32,
    steps: usize,
    path: RenderPath,
    variant: ContentVariant,
) -> Result<RunResult, Box<dyn Error>> {
    let mut rt = PlayerRuntime::new(proof_scene());
    let adapter = rt.render_device.adapter_summary();
    let hardware = rt.render_device.is_hardware_accelerated();
    let device = rt
        .render_device
        .device()
        .cloned()
        .ok_or("no hardware wgpu device for the parity proof")?;
    let queue = rt
        .render_device
        .queue()
        .cloned()
        .ok_or("no hardware wgpu queue for the parity proof")?;
    rt.attach_continuum_particle_effect(producer_template.clone());
    let mut bridge = ZeroCopyViewportBridge::new();
    let mut frames = Vec::new();
    let mut zero_copy_outputs_all_empty = true;

    let mut push_frame = |label: String,
                          tick: u64,
                          f: RenderedFrame,
                          hdr_f16: Option<Vec<u16>>,
                          frames: &mut Vec<CapturedFrame>| {
        if path == RenderPath::ZeroCopy
            && !(f.out.rgba8.is_empty() && f.out.hdr_rgba32f.is_empty() && f.out.depth_ndc.is_empty())
        {
            zero_copy_outputs_all_empty = false;
        }
        frames.push(capture_from_rendered(label, tick, f, hdr_f16));
    };
    let read_final_hdr = |rt: &mut PlayerRuntime| -> Result<Option<Vec<u16>>, Box<dyn Error>> {
        let tex = rt
            .render_device
            .unified_renderer_mut()
            .gpu_cache()
            .linear_hdr_texture()
            .map(|t| t.texture.clone());
        match tex {
            Some(t) => Ok(Some(readback_rgba16f(&device, &queue, &t, size, size)?)),
            None => Ok(None),
        }
    };

    for i in 0..WARMUP_OFF_FRAMES {
        let summary = rt.step_frame(DT_SECONDS);
        let f = render_once(&mut rt, &mut bridge, &device, &queue, size, path, variant)?;
        let hdr = read_final_hdr(&mut rt)?;
        push_frame(format!("off_warmup_{}", i + 1), summary.tick, f, hdr, &mut frames);
    }

    if !rt.set_continuum_particle_effect_enabled(true) {
        return Err("no Continuum producer attached".into());
    }

    let mut alive_after_step_1 = None;
    let mut alive_after_last_step = None;
    for step in 1..=steps {
        let summary = rt.step_frame(DT_SECONDS);
        let f = render_once(&mut rt, &mut bridge, &device, &queue, size, path, variant)?;
        let hdr = read_final_hdr(&mut rt)?;
        push_frame(format!("step_{step:02}"), summary.tick, f, hdr, &mut frames);
        if step == 1 {
            alive_after_step_1 = read_alive(&mut rt, &device, &queue)?;
        }
        if step == steps {
            alive_after_last_step = read_alive(&mut rt, &device, &queue)?;
        }
    }

    if !rt.set_continuum_particle_effect_enabled(false) {
        return Err("the Continuum producer disappeared after the enabled steps".into());
    }
    for i in 0..OFF_AGAIN_FRAMES {
        let summary = rt.step_frame(DT_SECONDS);
        let f = render_once(&mut rt, &mut bridge, &device, &queue, size, path, variant)?;
        let hdr = read_final_hdr(&mut rt)?;
        push_frame(format!("off_again_{}", i + 1), summary.tick, f, hdr, &mut frames);
    }

    let final_producer_frames_emitted = rt
        .continuum_particle_effect()
        .map(|p| p.stats().frames_emitted)
        .unwrap_or(0);

    Ok(RunResult {
        path,
        variant,
        frames,
        adapter,
        hardware,
        zero_copy_outputs_all_empty,
        alive_after_step_1,
        alive_after_last_step,
        final_producer_frames_emitted,
    })
}

// ------------------------------------------------------------------------------------------
// Comparisons
// ------------------------------------------------------------------------------------------

struct RunIndexes {
    off: usize,
    first_step: usize,
    capture: usize,
    off_again: usize,
}

fn run_indexes(steps: usize) -> RunIndexes {
    RunIndexes {
        off: WARMUP_OFF_FRAMES - 1,
        first_step: WARMUP_OFF_FRAMES,
        capture: WARMUP_OFF_FRAMES + steps - 1,
        off_again: WARMUP_OFF_FRAMES + steps + OFF_AGAIN_FRAMES - 1,
    }
}

fn compare_runs(a: &RunResult, b: &RunResult, steps: usize) -> Value {
    let idx = run_indexes(steps);
    let mut all_equal = a.frames.len() == b.frames.len();
    let mut per_step = Vec::new();
    let mut changed_by_frame = Vec::new();
    for (fa, fb) in a.frames.iter().zip(b.frames.iter()) {
        let d = diff_rgba8(&fa.rgba8, &fb.rgba8);
        if !d.exact_bytes_equal {
            all_equal = false;
        }
        changed_by_frame.push(d.changed_pixels);
        if let Some(step) = fa.label.strip_prefix("step_") {
            per_step.push(json!({
                "step": step.parse::<usize>().unwrap_or(0),
                "changed_pixels": d.changed_pixels,
                "total_pixels": d.total_pixels,
                "max_abs_channel_delta": d.max_abs_channel_delta,
                "mean_abs_channel_delta": d.mean_abs_channel_delta,
                "sha256_a": fa.sha256,
                "sha256_b": fb.sha256,
                "equal": d.exact_bytes_equal,
            }));
        }
    }
    let max_changed = changed_by_frame.iter().copied().max().unwrap_or(0);
    let min_changed = changed_by_frame.iter().copied().min().unwrap_or(0);
    let mut hdr_all_equal = true;
    let mut hdr_differing_frames = 0u64;
    let mut hdr_max_values = 0u64;
    let mut hdr_capture = Value::Null;
    for (i, (fa, fb)) in a.frames.iter().zip(b.frames.iter()).enumerate() {
        if let (Some(ha), Some(hb)) = (&fa.hdr_f16, &fb.hdr_f16) {
            let d = diff_hdr_f16(ha, hb);
            if d["exact"] != json!(true) {
                hdr_all_equal = false;
                hdr_differing_frames += 1;
                hdr_max_values = hdr_max_values.max(d["differing_values"].as_u64().unwrap_or(0));
                if i == idx.capture {
                    hdr_capture = d;
                }
            }
        }
    }
    json!({
        "a": run_key(a.path, a.variant),
        "b": run_key(b.path, b.variant),
        "frames_compared": a.frames.len().min(b.frames.len()),
        "all_frames_bitwise_equal": all_equal,
        "changed_pixels_by_frame": changed_by_frame,
        "changed_pixels_min": min_changed,
        "changed_pixels_max": max_changed,
        "off_frame": diff_json(&a.frames[idx.off].rgba8, &b.frames[idx.off].rgba8),
        "step_1": diff_json(
            &a.frames[idx.first_step].rgba8,
            &b.frames[idx.first_step].rgba8
        ),
        "capture_step": diff_json(
            &a.frames[idx.capture].rgba8,
            &b.frames[idx.capture].rgba8
        ),
        "off_again": diff_json(&a.frames[idx.off_again].rgba8, &b.frames[idx.off_again].rgba8),
        "per_step": per_step,
        "hdr_f16_all_frames_equal": hdr_all_equal,
        "hdr_f16_differing_frames": hdr_differing_frames,
        "hdr_f16_max_differing_values_per_frame": hdr_max_values,
        "hdr_f16_capture_step": hdr_capture,
    })
}

fn run_json(run: &RunResult, steps: usize) -> Value {
    let idx = run_indexes(steps);
    let step_rows: Vec<Value> = run.frames[idx.first_step..idx.first_step + steps]
        .iter()
        .enumerate()
        .map(|(i, f)| {
            json!({
                "step": i + 1,
                "tick": f.tick,
                "sha256": f.sha256,
                "wall_ms": f.wall_ms,
                "map_batches": f.map_batches,
                "mapped_buffers": f.mapped_buffers,
                "verification_map_batches": f.verification_map_batches,
                "verification_mapped_buffers": f.verification_mapped_buffers,
                "draw_calls": f.draw_calls,
                "triangles": f.triangles,
                "gdshader_draws_executed": f.gdshader_draws_executed,
                "particles_output_present": f.particles_output_present,
                "ssgi_output_present": f.ssgi_output_present,
                "sss_output_present": f.sss_output_present,
                "fog_output_present": f.fog_output_present,
                "taa_output_present": f.taa_output_present,
                "decals_output_present": f.decals_output_present,
                "hdr_rgba32f_len": f.hdr_rgba32f_len,
                "depth_ndc_len": f.depth_ndc_len,
                "zero_copy_output_empty": f.zero_copy_output_empty,
            })
        })
        .collect();
    let step_walls: Vec<f64> = run.frames[idx.first_step..idx.first_step + steps]
        .iter()
        .map(|f| f.wall_ms)
        .collect();
    let step_batches: Vec<u64> = run.frames[idx.first_step..idx.first_step + steps]
        .iter()
        .map(|f| f.map_batches)
        .collect();
    let step_mapped: Vec<u64> = run.frames[idx.first_step..idx.first_step + steps]
        .iter()
        .map(|f| f.mapped_buffers)
        .collect();
    let verification_batches: u64 = run.frames.iter().map(|f| f.verification_map_batches).sum();
    json!({
        "key": run_key(run.path, run.variant),
        "path": run.path.name(),
        "content_variant": run.variant.name(),
        "adapter": run.adapter,
        "hardware_accelerated": run.hardware,
        "frames": run.frames.len(),
        "off": {
            "tick": run.frames[idx.off].tick,
            "sha256": run.frames[idx.off].sha256,
            "ssgi_output_present": run.frames[idx.off].ssgi_output_present,
            "draw_calls": run.frames[idx.off].draw_calls,
        },
        "step_1": {
            "tick": run.frames[idx.first_step].tick,
            "sha256": run.frames[idx.first_step].sha256,
        },
        "capture_step": {
            "step": steps,
            "tick": run.frames[idx.capture].tick,
            "sha256": run.frames[idx.capture].sha256,
            "ssgi_output_present": run.frames[idx.capture].ssgi_output_present,
            "sss_output_present": run.frames[idx.capture].sss_output_present,
            "fog_output_present": run.frames[idx.capture].fog_output_present,
            "taa_output_present": run.frames[idx.capture].taa_output_present,
            "decals_output_present": run.frames[idx.capture].decals_output_present,
            "gdshader_draws_executed": run.frames[idx.capture].gdshader_draws_executed,
            "draw_calls": run.frames[idx.capture].draw_calls,
            "particles_output_present": run.frames[idx.capture].particles_output_present,
        },
        "off_again": {
            "tick": run.frames[idx.off_again].tick,
            "sha256": run.frames[idx.off_again].sha256,
        },
        "alive_after_step_1": run.alive_after_step_1,
        "alive_after_last_step": run.alive_after_last_step,
        "final_producer_frames_emitted": run.final_producer_frames_emitted,
        "zero_copy_outputs_all_empty": run.zero_copy_outputs_all_empty,
        "step_wall_ms": timing_summary(&step_walls),
        "step_map_batches": u64_summary(&step_batches),
        "step_mapped_buffers": u64_summary(&step_mapped),
        "total_verification_map_batches": verification_batches,
        "step_rows": step_rows,
    })
}

// ------------------------------------------------------------------------------------------
// Stage matrix (code-derived; verified against the measured per-run output presence flags)
// ------------------------------------------------------------------------------------------

fn stage_matrix_json() -> Value {
    json!([
        {
            "stage": "1. frustum + masked hierarchical occlusion culling (CPU)",
            "gpu_passes": [],
            "zero_copy": "runs",
            "blocking_capture": "runs",
            "production_100k": "runs (occluders empty → frustum cull only)",
        },
        {
            "stage": "2. GPU MultiMesh indirect cull",
            "gpu_passes": ["multimesh cull compute + indirect args"],
            "zero_copy": "runs when multimeshes are present; its cull result readback is a blocking map in BOTH modes",
            "blocking_capture": "runs",
            "production_100k": "skipped (multimeshes empty)",
        },
        {
            "stage": "3. GPU particle sim + alive compaction + trail geometry",
            "gpu_passes": [
                "cs_particles_step_pass",
                "cs_compact_block_counts_pass",
                "cs_compact_scan_blocks_pass",
                "cs_compact_scatter_pass",
                "cs_build_trail_geometry_pass"
            ],
            "zero_copy": "runs (resident state, no readback)",
            "blocking_capture": "runs (resident state, no readback)",
            "production_100k": "runs after the producer is enabled (24 steps)",
        },
        {
            "stage": "4. cached unified pipeline acquisition",
            "gpu_passes": [],
            "zero_copy": "runs",
            "blocking_capture": "runs",
            "production_100k": "runs",
        },
        {
            "stage": "5. clustered lights + shadows + G-buffer MRT + unpack",
            "gpu_passes": [
                "unified_cluster_bin_pass",
                "unified_shadow_layer_pass (per shadow layer)",
                "unified_gbuffer_mrt_pass",
                "unified_gbuffer_unpack_pass"
            ],
            "zero_copy": "runs",
            "blocking_capture": "runs",
            "production_100k": "cluster/gbuffer/unpack run; shadow pass count 0 (Key shadow_enabled=false)",
        },
        {
            "stage": "6. clustered decals",
            "gpu_passes": ["cs_bin_decals_clusters", "cs_evaluate_clustered_decals"],
            "zero_copy": "skipped (blocking_cpu gate)",
            "blocking_capture": "runs only if enable_decals && !decals.is_empty()",
            "production_100k": "skipped: enable_decals=true (default) but decals input is empty (runtime never fills it)",
        },
        {
            "stage": "7. direct PBR + probe GI + baked lightmap GI",
            "gpu_passes": [
                "unified_direct_pbr_pass",
                "unified_probe_gi_pass",
                "unified_baked_lightmap_gi_pass (only when baked data is present)"
            ],
            "zero_copy": "runs",
            "blocking_capture": "runs",
            "production_100k": "direct + probe GI run; baked lightmap GI skipped (no lightmap/probe data)",
        },
        {
            "stage": "8. .gdshader draws + CPU particle/trail overlay",
            "gpu_passes": [
                "unified_gdshader_particle_pass",
                "unified_post_gdshader_depth_unpack (only when gdshader draws executed)"
            ],
            "zero_copy": "skipped (blocking_cpu gate); particles are drawn by the stage 13 GPU-only overlay instead",
            "blocking_capture": "runs when gdshader_draws and/or GPU particles are present; CPU overlay composition + readback",
            "production_100k": "blocking: particle overlay drawn here (gdshader_draws empty); zero-copy: particles at stage 13",
        },
        {
            "stage": "9. Hi-Z + visibility-bitmask GTAO/SSIL + Hi-Z SSR",
            "gpu_passes": [
                "cs_hiz_init (mip 0)",
                "cs_hiz_downsample (mips 1..)",
                "cs_visibility_bitmask_gi_pass",
                "cs_hiz_ssr_pass",
                "cs_ssr_temporal_resolve_pass"
            ],
            "zero_copy": "skipped (blocking_cpu gate)",
            "blocking_capture": "runs only if enable_ssgi || enable_ssr",
            "production_100k": "RUNS: enable_ssgi=true and enable_ssr=true are default; THE production 100k content gap",
        },
        {
            "stage": "10. separable subsurface scattering",
            "gpu_passes": ["cs_sss_separable (horizontal + vertical passes)"],
            "zero_copy": "skipped (blocking_cpu gate)",
            "blocking_capture": "runs only if enable_sss && any draw has sss_strength > 1e-4",
            "production_100k": "skipped: enable_sss=true (default) but no draw carries sss_strength (all 0)",
        },
        {
            "stage": "11. froxel volumetric fog",
            "gpu_passes": [
                "cs_fog_inject",
                "cs_fog_temporal_reproject",
                "cs_fog_raymarch_integrate"
            ],
            "zero_copy": "skipped (blocking_cpu gate)",
            "blocking_capture": "runs only if enable_volumetric_fog && !fog_volumes.is_empty()",
            "production_100k": "skipped: enable_volumetric_fog=true (default) but fog_volumes is empty",
        },
        {
            "stage": "12. temporal AA + reactive mask + RCAS",
            "gpu_passes": ["cs_taa_resolve", "cs_taa_rcas"],
            "zero_copy": "skipped (blocking_cpu gate); note enable_taa still selects the jittered projection for both",
            "blocking_capture": "runs only if enable_taa",
            "production_100k": "skipped: enable_taa=false (default)",
        },
        {
            "stage": "12B. Rays House pre-tonemap pipeline",
            "gpu_passes": [
                "unified_pack_rays_house_surface",
                "unified_pre_rays_hdr_combine (zero-copy only)",
                "RayPipeline::execute_pre_tonemap (ray tracing + composite passes)"
            ],
            "zero_copy": "runs rays via GPU HDR combine, but the particle/trail overlay is gated OFF when rays are applied",
            "blocking_capture": "runs rays; particle overlay was already drawn at stage 8",
            "production_100k": "skipped: UnifiedRayConfig::default() enables nothing (runtime ray_config default)",
        },
        {
            "stage": "13. transparent material pass",
            "gpu_passes": ["unified_source_alpha_pass"],
            "zero_copy": "runs when alpha-blended draws are present (NOT skipped in current code)",
            "blocking_capture": "runs",
            "production_100k": "skipped (no transparent draw)",
        },
        {
            "stage": "13. authored grooms",
            "gpu_passes": ["AuthoredGroomPass draws (u_final_hdr + depth)"],
            "zero_copy": "runs when authored_grooms is non-empty (NOT skipped in current code)",
            "blocking_capture": "runs",
            "production_100k": "skipped (no authored groom)",
        },
        {
            "stage": "13. GPU HDR combine (direct + ind_diff + ind_spec → s_linear_hdr + u_final_hdr)",
            "gpu_passes": ["unified_gpu_hdr_combine_pass"],
            "zero_copy": "runs (GPU compute)",
            "blocking_capture": "does NOT run: CPU combined_hdr + write_texture to u_final_hdr",
            "production_100k": "zero-copy only",
        },
        {
            "stage": "13. GPU-only particle/trail overlay",
            "gpu_passes": ["unified_particle_overlay_gpu_only_pass (billboard + ribbon indirect draws)"],
            "zero_copy": "runs when !rays_applied && particles/ribbons present",
            "blocking_capture": "does NOT run (particles are drawn at stage 8)",
            "production_100k": "zero-copy only (added by Wave L G4n)",
        },
        {
            "stage": "13. HDR exposure + tone mapping resolve",
            "gpu_passes": ["unified_tonemap_resolve_pass"],
            "zero_copy": "runs",
            "blocking_capture": "runs",
            "production_100k": "runs in both",
        },
        {
            "stage": "13. GPU copy to ZeroCopyViewportBridge",
            "gpu_passes": ["copy_texture_to_texture (u_ldr → bridge Rgba8Unorm)"],
            "zero_copy": "runs",
            "blocking_capture": "does NOT run",
            "production_100k": "zero-copy only",
        }
    ])
}

// ------------------------------------------------------------------------------------------
// Manifest
// ------------------------------------------------------------------------------------------

fn hash_file(path: &PathBuf) -> Result<(u64, String), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok((bytes.len() as u64, sha256_hex(&bytes)))
}

fn write_manifest(
    out_dir: &PathBuf,
    repo_root: &PathBuf,
    evidence_files: &[PathBuf],
    source_files: &[PathBuf],
    linked_inputs: &[PathBuf],
) -> Result<(), Box<dyn Error>> {
    let rel = |p: &PathBuf| {
        p.strip_prefix(repo_root)
            .unwrap_or(p)
            .to_string_lossy()
            .to_string()
    };
    let mut source = Vec::new();
    for p in source_files {
        let (bytes, sha) = hash_file(p)?;
        source.push(json!({"path": rel(p), "sha256": sha, "bytes": bytes}));
    }
    let mut evidence = Vec::new();
    for p in evidence_files {
        let (bytes, sha) = hash_file(p)?;
        evidence.push(json!({"path": rel(p), "sha256": sha, "bytes": bytes}));
    }
    let mut linked = Vec::new();
    for p in linked_inputs {
        let (bytes, sha) = hash_file(p)?;
        linked.push(json!({"path": rel(p), "sha256": sha, "bytes": bytes}));
    }
    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "slice": "Wave M G4q — C-02 zero-copy vs BlockingCapture content parity",
        "evidence_files": evidence,
        "source_files": source,
        "linked_inputs": linked,
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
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
            eprintln!("continuum_c02_zero_copy_parity_proof: FAIL: {err}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut out_dir = PathBuf::from("docs/design/continuum-c02-zero-copy-parity-v1");
    let mut steps: usize = DEFAULT_STEPS;
    let mut size: u32 = DEFAULT_SIZE;
    let mut repo_root = PathBuf::from(".");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out_dir = PathBuf::from(args.next().ok_or("--out needs a value")?),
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
    if steps < 2 {
        return Err("--steps must be at least 2".into());
    }
    if size < 32 {
        return Err("--size must be at least 32".into());
    }
    fs::create_dir_all(&out_dir)?;

    let recipe = ContinuumRecipe::from_json(RUNTIME_RECIPE_JSON)
        .map_err(|e| format!("100k IR recipe: {e}"))?;
    let recipe_sha = sha256_hex(RUNTIME_RECIPE_JSON.as_bytes());
    let mut producer_seed = ContinuumParticleProducer::from_json_str(RUNTIME_RECIPE_JSON)
        .map_err(|e| format!("100k producer: {e}"))?;
    producer_seed
        .set_render_radius_scale(RENDER_RADIUS_SCALE)
        .map_err(|e| format!("100k producer radius scale: {e}"))?;
    let recipe_on_disk = repo_root.join(RUNTIME_RECIPE_PATH);
    let recipe_matches_on_disk = fs::read(&recipe_on_disk)
        .ok()
        .map(|b| sha256_hex(&b) == recipe_sha)
        .unwrap_or(false);
    println!(
        "recipe: {} count={} trail_cap={} ribbon_sections={} tier={:?} sha={} on_disk_match={}",
        producer_seed.recipe_id(),
        producer_seed.particle_count(),
        producer_seed.trail_capacity(),
        producer_seed.recipe().ribbon.sections,
        producer_seed.recipe().budget.tier,
        &recipe_sha[..12],
        recipe_matches_on_disk
    );

    // ---- Run the four fresh-runtime sequences ----
    let mut runs: Vec<RunResult> = Vec::new();
    for (path, variant) in ALL_RUNS {
        println!(
            "running {} ...",
            run_key(path, variant)
        );
        let run = run_sequence(&producer_seed, size, steps, path, variant)?;
        println!(
            "  done: {} frames; off sha={} step1 sha={} capture sha={}",
            run.frames.len(),
            &run.frames[run_indexes(steps).off].sha256[..12],
            &run.frames[run_indexes(steps).first_step].sha256[..12],
            &run.frames[run_indexes(steps).capture].sha256[..12]
        );
        runs.push(run);
    }
    let find = |path: RenderPath, variant: ContentVariant| -> &RunResult {
        runs.iter()
            .find(|r| r.path == path && r.variant == variant)
            .expect("run present")
    };
    let zc_default = find(RenderPath::ZeroCopy, ContentVariant::Default);
    let bl_default = find(RenderPath::BlockingCapture, ContentVariant::Default);
    let zc_shared = find(RenderPath::ZeroCopy, ContentVariant::SharedContent);
    let bl_shared = find(RenderPath::BlockingCapture, ContentVariant::SharedContent);
    let idx = run_indexes(steps);

    let cmp_default_gap = compare_runs(zc_default, bl_default, steps);
    let cmp_shared_parity = compare_runs(zc_shared, bl_shared, steps);
    let cmp_zc_flag_invariance = compare_runs(zc_default, zc_shared, steps);
    let cmp_blocking_ssgi_contribution = compare_runs(bl_default, bl_shared, steps);

    let adapter = zc_default.adapter.clone();
    let hardware = zc_default.hardware;

    // ---- Checks ----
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
        && recipe_matches_on_disk;
    checks.check(
        "recipe_is_validated_100k_ir_recipe",
        recipe_ok,
        format!(
            "schema={CONTINUUM_RECIPE_SCHEMA} count={} trail={} sections={} tier={:?} recipe_sha={} on_disk={}",
            recipe.particle_count,
            recipe.trail_capacity,
            recipe.ribbon.sections,
            recipe.budget.tier,
            &recipe_sha[..12],
            recipe_matches_on_disk
        ),
    );

    let all_zc_outputs_empty = runs
        .iter()
        .filter(|r| r.path == RenderPath::ZeroCopy)
        .all(|r| r.zero_copy_outputs_all_empty);
    checks.check(
        "zero_copy_frames_materialize_no_cpu_pixels",
        all_zc_outputs_empty,
        "ZeroCopyGpuOnly frames: rgba8 / hdr_rgba32f / depth_ndc all empty on every frame",
    );

    let zc_map_batches: u64 = runs
        .iter()
        .filter(|r| r.path == RenderPath::ZeroCopy)
        .flat_map(|r| r.frames.iter().map(|f| f.map_batches))
        .sum();
    let zc_frames: u64 = runs
        .iter()
        .filter(|r| r.path == RenderPath::ZeroCopy)
        .map(|r| r.frames.len() as u64)
        .sum();
    checks.check(
        "zero_copy_render_call_does_zero_blocking_maps",
        zc_map_batches == 0,
        format!("sum of blocking map batches around {zc_frames} zero-copy render calls = {zc_map_batches}; bridge verification readbacks are separate"),
    );

    let blocking_default_steps = &bl_default.frames[idx.first_step..idx.first_step + steps];
    let blocking_default_batches: Vec<u64> = blocking_default_steps
        .iter()
        .map(|f| f.map_batches)
        .collect();
    checks.check(
        "blocking_default_step_maps_are_measured",
        blocking_default_batches.iter().all(|&b| b > 0),
        format!("BlockingCapture default enabled-step map batches per frame: {:?} (buffers {:?})",
            blocking_default_batches,
            blocking_default_steps.iter().map(|f| f.mapped_buffers).collect::<Vec<_>>()),
    );

    let blocking_shared_batches: Vec<u64> = bl_shared.frames[idx.first_step..idx.first_step + steps]
        .iter()
        .map(|f| f.map_batches)
        .collect();
    checks.check(
        "blocking_shared_step_maps_are_measured",
        blocking_shared_batches.iter().all(|&b| b > 0),
        format!("BlockingCapture shared-content enabled-step map batches per frame: {:?} (buffers {:?})",
            blocking_shared_batches,
            bl_shared.frames[idx.first_step..idx.first_step + steps]
                .iter()
                .map(|f| f.mapped_buffers)
                .collect::<Vec<_>>()),
    );

    let default_blocking_ssgi = bl_default.frames[idx.capture].ssgi_output_present
        && bl_default.frames[idx.off].ssgi_output_present;
    checks.check(
        "blocking_default_runs_ssgi_ssr_stack",
        default_blocking_ssgi,
        format!(
            "BlockingCapture default: ssgi_output_present off={} capture={} (capture hiz_mip_count={})",
            bl_default.frames[idx.off].ssgi_output_present,
            bl_default.frames[idx.capture].ssgi_output_present,
            bl_default.frames[idx.capture].hiz_mip_count
        ),
    );

    let zero_copy_never_ssgi = runs
        .iter()
        .filter(|r| r.path == RenderPath::ZeroCopy)
        .all(|r| r.frames.iter().all(|f| !f.ssgi_output_present && !f.sss_output_present && !f.fog_output_present && !f.taa_output_present && !f.decals_output_present));
    checks.check(
        "zero_copy_never_runs_blocking_only_stages",
        zero_copy_never_ssgi,
        "zero-copy frames: ssgi/sss/fog/taa/decals outputs all None",
    );

    let shared_blocking_no_blocking_only = bl_shared.frames.iter().all(|f| {
        !f.ssgi_output_present
            && !f.sss_output_present
            && !f.fog_output_present
            && !f.taa_output_present
            && !f.decals_output_present
    });
    checks.check(
        "blocking_shared_content_has_no_blocking_only_outputs",
        shared_blocking_no_blocking_only,
        "BlockingCapture + apply_zero_copy_shared_content_policy: ssgi/sss/fog/taa/decals outputs all None",
    );

    checks.check(
        "shared_content_zero_copy_vs_blocking_pixel_exact",
        cmp_shared_parity["all_frames_bitwise_equal"].as_bool() == Some(true),
        format!(
            "all {} frames of both shared-content runs byte-identical RGBA8: {} (max changed pixels/frame {})",
            cmp_shared_parity["frames_compared"],
            cmp_shared_parity["all_frames_bitwise_equal"],
            cmp_shared_parity["changed_pixels_max"]
        ),
    );

    checks.check(
        "zero_copy_output_invariant_to_blocking_only_flags",
        cmp_zc_flag_invariance["all_frames_bitwise_equal"].as_bool() == Some(true),
        format!(
            "ZeroCopyGpuOnly default vs shared-content policy all frames identical: {}",
            cmp_zc_flag_invariance["all_frames_bitwise_equal"]
        ),
    );

    let default_gap_changed = cmp_default_gap["capture_step"]["changed_pixels"]
        .as_u64()
        .unwrap_or(0);
    let default_gap_off_changed = cmp_default_gap["off_frame"]["changed_pixels"]
        .as_u64()
        .unwrap_or(0);
    checks.check(
        "default_production_content_gap_is_measured",
        default_gap_changed > 0 && default_gap_off_changed > 0,
        format!(
            "default config ZeroCopyGpuOnly vs BlockingCapture: off changed={default_gap_off_changed} px, capture step changed={default_gap_changed} px of {} (mean |Δ| {:.4}, max Δ {})",
            cmp_default_gap["capture_step"]["total_pixels"],
            cmp_default_gap["capture_step"]["mean_abs_channel_delta"].as_f64().unwrap_or(0.0),
            cmp_default_gap["capture_step"]["max_abs_channel_delta"]
        ),
    );

    let ssgi_contribution_changed = cmp_blocking_ssgi_contribution["capture_step"]["changed_pixels"]
        .as_u64()
        .unwrap_or(0);
    checks.check(
        "blocking_ssgi_ssr_stage_contribution_is_measured",
        ssgi_contribution_changed > 0,
        format!(
            "BlockingCapture default vs shared-content: capture step changed={ssgi_contribution_changed} px (off={} px), i.e. the SSGI/SSR stack contribution",
            cmp_blocking_ssgi_contribution["off_frame"]["changed_pixels"]
        ),
    );

    // Visible Continuum content: shared zero-copy on (capture step) vs shared zero-copy off
    let zc_shared_off_on = diff_json(
        &zc_shared.frames[idx.off].rgba8,
        &zc_shared.frames[idx.capture].rgba8,
    );
    checks.check(
        "continuum_ember_still_visible_in_shared_content",
        zc_shared_off_on["changed_pixels"].as_u64().unwrap_or(0) > 0,
        format!(
            "shared-content zero-copy off → step {steps}: changed={} px of {} ({}%)",
            zc_shared_off_on["changed_pixels"],
            zc_shared_off_on["total_pixels"],
            zc_shared_off_on["changed_percent"]
        ),
    );

    let alive_ok = zc_default.alive_after_step_1 == Some(100_000)
        && zc_default.alive_after_last_step == Some(47_420)
        && zc_shared.alive_after_last_step == bl_shared.alive_after_last_step
        && bl_default.alive_after_step_1 == zc_default.alive_after_step_1;
    checks.check(
        "alive_counts_match_across_modes_and_prior_receipt",
        alive_ok,
        format!(
            "step 1 alive: zc_default={:?} bl_default={:?} zc_shared={:?} bl_shared={:?}; last step: zc_default={:?} bl_default={:?} zc_shared={:?} bl_shared={:?}",
            zc_default.alive_after_step_1,
            bl_default.alive_after_step_1,
            zc_shared.alive_after_step_1,
            bl_shared.alive_after_step_1,
            zc_default.alive_after_last_step,
            bl_default.alive_after_last_step,
            zc_shared.alive_after_last_step,
            bl_shared.alive_after_last_step
        ),
    );

    // Cross-check against the recorded Wave L G4n receipt hashes.
    let g4n_off = "6d586e614d821df0ff2acea5be53bd307540872a9eddd5d08c5f6342b507c340";
    let g4n_step1 = "9f26554f4016656ef14dfd63220dae9ae8783d6f0ece40b3e72094d82690201a";
    let g4n_step24 = "7f81dd83d8e4990005d301d2a90050a99f3679d2429ff27dc35d022ef75e3ec3";
    let g4n_blocking_step24 = "65608ef8a6696794866fb6c9b62a8872a76cd99fb7cfcf37ea36f2acf622bd68";
    let mut hash_matches = Vec::new();
    if steps == 24 {
        hash_matches.push(("zc_default.off", zc_default.frames[idx.off].sha256 == g4n_off));
        hash_matches.push(("zc_default.step1", zc_default.frames[idx.first_step].sha256 == g4n_step1));
        hash_matches.push(("zc_default.capture", zc_default.frames[idx.capture].sha256 == g4n_step24));
        hash_matches.push(("bl_default.capture", bl_default.frames[idx.capture].sha256 == g4n_blocking_step24));
        let all = hash_matches.iter().all(|(_, ok)| *ok);
        checks.check(
            "g4n_receipt_hashes_reproduced",
            all,
            format!("{:?}", hash_matches),
        );
    }

    checks.check(
        "gdshader_draws_executed_zero_in_production_scene",
        runs.iter().all(|r| r.frames.iter().all(|f| f.gdshader_draws_executed == 0)),
        "production 100k proof scene has no gdshader_draws (input-side zero-copy gap not exercised)",
    );

    let checks_rows = checks.rows.clone();
    let passed = checks.passed();
    let failed = checks.failed();
    let status = if checks.all_pass() { "pass" } else { "fail" };

    // ---- Captures ----
    let capture = idx.capture;
    let off = idx.off;
    let mut capture_files = Vec::new();
    let mut write_capture = |name: &str, run: &RunResult, frame_idx: usize| -> Result<(), Box<dyn Error>> {
        let p = out_dir.join(name);
        save_png(&p, size, size, &run.frames[frame_idx].rgba8)?;
        capture_files.push(p);
        Ok(())
    };
    write_capture("capture-zero-copy-default.png", zc_default, capture)?;
    write_capture("capture-blocking-default.png", bl_default, capture)?;
    write_capture("capture-zero-copy-shared.png", zc_shared, capture)?;
    write_capture("capture-blocking-shared.png", bl_shared, capture)?;
    write_capture("off-zero-copy-default.png", zc_default, off)?;
    write_capture("off-blocking-default.png", bl_default, off)?;

    let diff_files: Vec<(&str, &RunResult, &RunResult)> = vec![
        ("diff-default-zero-copy-vs-blocking.png", zc_default, bl_default),
        ("diff-shared-zero-copy-vs-blocking.png", zc_shared, bl_shared),
        ("diff-blocking-default-vs-shared.png", bl_default, bl_shared),
        ("diff-zero-copy-off-vs-capture.png", zc_shared, zc_shared),
    ];
    for (name, a, b) in diff_files {
        let p = out_dir.join(name);
        let fa = if name.contains("off-vs-capture") { off } else { capture };
        let fb = if name.contains("off-vs-capture") { capture } else { capture };
        save_diff_png_rgba8(&p, size, size, &a.frames[fa].rgba8, &b.frames[fb].rgba8)?;
        capture_files.push(p);
    }

    // ---- Receipt ----
    let comparisons = json!({
        "zero_copy_default_vs_blocking_default": cmp_default_gap,
        "zero_copy_shared_vs_blocking_shared": cmp_shared_parity,
        "zero_copy_default_vs_zero_copy_shared": cmp_zc_flag_invariance,
        "blocking_default_vs_blocking_shared": cmp_blocking_ssgi_contribution,
        "zero_copy_shared_off_vs_capture": zc_shared_off_on,
    });
    let receipt = json!({
        "schema": RECEIPT_SCHEMA,
        "status": status,
        "slice": format!("Wave M G4q — C-02 zero-copy vs BlockingCapture content parity, {steps} enabled 100k steps at {size}x{size}"),
        "date": "2026-12-22",
        "adapter": adapter,
        "hardware_accelerated": hardware,
        "recipe": {
            "id": producer_seed.recipe_id(),
            "sha256": recipe_sha,
            "on_disk_match": recipe_matches_on_disk,
            "particle_count": recipe.particle_count,
            "trail_capacity": recipe.trail_capacity,
            "ribbon_sections": recipe.ribbon.sections,
            "tier": format!("{:?}", recipe.budget.tier),
            "render_radius_scale": RENDER_RADIUS_SCALE,
            "dt_seconds": DT_SECONDS,
        },
        "config": {
            "size": size,
            "steps": steps,
            "warmup_off_frames": WARMUP_OFF_FRAMES,
            "off_again_frames": OFF_AGAIN_FRAMES,
            "default_config": "UnifiedPipelineConfig::default() (+ runtime ray_config default: all rays off)",
            "shared_content_policy": {
                "enabled_flags_cleared": ["enable_decals", "enable_ssgi", "enable_ssr", "enable_sss", "enable_volumetric_fog", "enable_taa"],
                "rays": "UnifiedRayConfig::default() (all disabled)",
                "method": "UnifiedPipelineConfig::apply_zero_copy_shared_content_policy()",
            },
            "scene": "IrScene: EffectStage(Node3D), FloorSlab(MeshInstance3D), Key(DirectionalLight3D shadow_enabled=false), ProofCamera(Camera3D)",
            "clock": "PlayerRuntime::step_frame(1/60) before every render; unified_scene_input sets frame_index=tick_count/time_seconds=tick_count/60",
        },
        "stage_matrix": stage_matrix_json(),
        "runs": runs.iter().map(|r| (run_key(r.path, r.variant), run_json(r, steps))).collect::<serde_json::Map<String, Value>>(),
        "comparisons": comparisons,
        "checks": checks_rows,
        "passed": passed,
        "failed": failed,
        "checks_total": checks.rows.len(),
        "captures": capture_files.iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect::<Vec<_>>(),
        "limits": [
            "RGBA8 (Rgba8Unorm) post-tonemap pixels only; zero-copy does not materialize HDR/depth for comparison.",
            "Host CPU wall only (no GPU timestamp / 60 Hz claim); zero-copy wall excludes the separate verification bridge readback.",
            "Single host/backend: Apple M5 / Metal, hardware path.",
            "No windowed/swapchain present measurement; bridge target is an offscreen GPU texture.",
            "The shared-content policy is opt-in; UnifiedPipelineConfig::default() still enables the blocking-only effects.",
            "Not claimed: SSGI/SSR parity. The blocking-only SSGI/SSR stack is absent from zero-copy and is only measured here.",
            "gdshader_draws are an input-side zero-copy gap not covered by the config-only policy; the production 100k scene has none.",
        ],
        "not_claimed": [
            "GPU timing or 60 Hz frame rate",
            "Windowed presentation / swapchain zero-copy at 100k",
            "SSGI/SSR/SSS/fog/TAA/decals/gdshader parity (they are disabled in the shared-content comparison)",
            "Global renderer parity beyond the measured 192x192 24-step production scene",
        ],
    });
    fs::write(
        out_dir.join("receipt.json"),
        serde_json::to_string_pretty(&receipt)?,
    )?;

    let source_files: Vec<PathBuf> = vec![
        PathBuf::from("crates/foreplay-render/src/unified_pipeline.rs"),
        PathBuf::from("crates/foreplay-render/src/zero_copy_viewport.rs"),
        PathBuf::from("crates/foreplay-player/src/runtime.rs"),
        PathBuf::from("crates/foreplay-player/src/bin/continuum_c02_zero_copy_parity_proof.rs"),
    ];
    let linked_inputs: Vec<PathBuf> = vec![PathBuf::from(RUNTIME_RECIPE_PATH)];
    let mut evidence_files: Vec<PathBuf> = vec![out_dir.join("receipt.json")];
    evidence_files.extend(capture_files.iter().cloned());
    // README (written alongside the receipt) is evidence too when it is already present.
    let readme_path = out_dir.join("README.md");
    if readme_path.exists() {
        evidence_files.push(readme_path);
    }
    let manifest = write_manifest(&out_dir, &repo_root, &evidence_files, &source_files, &linked_inputs);
    // Write manifest after receipt is final; the manifest does not hash itself.
    manifest?;

    println!(
        "continuum_c02_zero_copy_parity_proof: {} ({}/{} checks pass)",
        if status == "pass" { "PASS" } else { "FAIL" },
        passed,
        checks.rows.len()
    );
    if failed > 0 {
        for row in &checks.rows {
            if row["pass"] != json!(true) {
                println!("  FAILED: {} — {}", row["name"], row["detail"]);
            }
        }
        return Err(format!("{failed} check(s) failed").into());
    }
    println!(
        "shared-content parity: bitwise equal across all frames = {}, default content gap captured: changed {} px of {} (mean |Δ| {:.4}, max Δ {})",
        cmp_shared_parity["all_frames_bitwise_equal"],
        cmp_default_gap["capture_step"]["changed_pixels"],
        cmp_default_gap["capture_step"]["total_pixels"],
        cmp_default_gap["capture_step"]["mean_abs_channel_delta"].as_f64().unwrap_or(0.0),
        cmp_default_gap["capture_step"]["max_abs_channel_delta"]
    );
    Ok(())
}
