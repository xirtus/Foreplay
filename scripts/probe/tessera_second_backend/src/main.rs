// SPDX-License-Identifier: MPL-2.0
//! Wave O G3aa — Tessera second-backend probe.
//!
//! Standalone probe crate (own workspace, no engine feature changes):
//!
//! 1. Reads `wgpu::Instance::enabled_backend_features()` (compile-time backend set).
//! 2. Builds an explicit `wgpu::Instance` for `Backends::GL` or `Backends::VULKAN` (or
//!    `Backends::METAL` as the reference) and records `enumerate_adapters` + the exact
//!    `request_adapter` error when no adapter is available.
//! 3. If an adapter exists, requests a device (reporting every attempt/error) and runs:
//!    - a minimal compute shader whose readback is compared to the exact expected
//!      `w[i] = 3*i + 1` output;
//!    - a minimal render pass (fullscreen triangle, constant colour) whose readback must be
//!      the uniform unorm8 colour `[64, 128, 191, 255]`, each channel allowed either nearest
//!      unorm8 value (Vulkan float->UNORM rounding: 127 or 128 for 0.5);
//!    - the Tessera G3n GPU-driven DAG view: displaced-sphere DAG -> validated hierarchy
//!      culler (GPU) -> GPU-produced work items -> indirect compressed VisBuf raster/shade ->
//!      verification readbacks (rgba8 / depth / identity hashes, covered pixels, selection).
//!
//! This is a probe, not a new presentation path. The GPU-driven frame is the same
//! `NaniteClusterHierarchyCullerGpu` / `HardwareCompressedVisBufRenderer::new_gpu_driven`
//! path as `foreplay-render/examples/tessera_gpu_driven_visbuf.rs`; readbacks are
//! verification-only and outside any steady-state claim.
//!
//! Feature flags (Cargo.toml):
//!   `--features vulkan-portability` -> `wgpu/vulkan-portability` (wgpu 30 Apple opt-in;
//!                                       `wgpu/vulkan-portability` is NOT enough on macOS:
//!                                       plain `vulkan` maps to non-Apple deps only)
//!   `--features angle`              -> `wgpu/angle` (Apple's GL/GLES opt-in; plain `gles`
//!                                       is not compiled for Apple in wgpu 30)
//!
//! Runtime (Vulkan on macOS): `VK_DRIVER_FILES` (or `VK_ICD_FILENAMES`) must point at a
//! MoltenVK ICD JSON and `libvulkan.dylib` must be loadable (e.g. Homebrew's prefix/lib on
//! `DYLD_LIBRARY_PATH`). Runtime (GL on macOS): wgpu-hal loads `libEGL.dylib` by filename
//! (see wgpu-hal-30.0.2/src/gles/egl.rs); ANGLE's libEGL/libGLESv2 must be findable.
//!
//! Usage:
//!   tessera-second-backend-probe --out <dir> [--backend metal|vulkan|gl|all]
//!       [--stacks 700] [--slices 720] [--width 1024] [--height 576]
//!       [--skip-dag] [--warmup 1] [--label <text>]

#![forbid(unsafe_code)]

use foreplay_render::det_math::{det_cos, det_sin, det_sin_cos};
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_visbuf_3dgs_sr::GpuVisBufInstance;
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, GlobalGridSnap,
};
use foreplay_render::nanite_cluster_gpu::{
    ClusterBuildConfig, ClusterDagBuildDiagnostics, ClusterDagBuilder, ClusteredMesh,
    GpuClusterInstance, GpuHierarchyCullReadback, NaniteClusterHierarchyCullerGpu,
    NaniteCullParams, hierarchical_cull_clusters_top_down,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuCityLight,
    GpuCompressedClusterWorkItem, GpuDrivenWorkItemReadback, HardwareCompressedVisBufPipeline,
    HardwareCompressedVisBufRenderer, MAT_DEFAULT,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::tessera::TesseraDagVisBufSelection;
use foreplay_render::{HardwareCapabilities, PerspectiveCamera3D};
use serde_json::{Map, Value, json};

const USAGE: &str = "\
tessera-second-backend-probe — Wave O G3aa explicit wgpu backend + GPU-driven DAG probe

USAGE:
    tessera-second-backend-probe --out <dir> [options]

  --out <dir>          Output directory (receipt.json, GPU-driven PNG; required)
  --backend <name>     metal | vulkan | gl | all (default all)
  --stacks <n>         Displaced-sphere latitude segments (default 700)
  --slices <n>         Displaced-sphere longitude segments (default 720)
  --width <px>         Viewport width, multiple of 64 (default 1024)
  --height <px>        Viewport height (default 576)
  --warmup <n>         GPU-driven frames submitted before the verification frame (default 1)
  --skip-dag           Only adapter/device/minimal compute+render readback (default: off)
  --cpu-selected-fallback
                       After the minimal tests, run the GPU VisBuf raster/shade path with a
                       CPU hierarchy cull selection (skips the GPU hierarchy culler shader).
  --label <text>       Receipt label (e.g. metal-default, vulkan-moltenvk)
";

const WGPU_VERSION: &str = "30.0.2";
const MIN_COMPUTE_WORK_ITEMS: u32 = 256;
const MIN_RENDER_WIDTH: u32 = 64;
const MIN_RENDER_HEIGHT: u32 = 36;

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    backend: String,
    stacks: usize,
    slices: usize,
    width: u32,
    height: u32,
    warmup: u32,
    skip_dag: bool,
    cpu_selected_fallback: bool,
    label: String,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out: Option<PathBuf> = None;
        let mut backend = "all".to_string();
        let mut stacks = 700usize;
        let mut slices = 720usize;
        let mut width = 1024u32;
        let mut height = 576u32;
        let mut warmup = 1u32;
        let mut skip_dag = false;
        let mut cpu_selected_fallback = false;
        let mut label = "unlabeled".to_string();

        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut next = |flag: &str| -> Result<String, String> {
                it.next()
                    .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))
            };
            match arg.as_str() {
                "--help" | "-h" => return Err(USAGE.into()),
                "--out" => out = Some(PathBuf::from(next("--out")?)),
                "--backend" => backend = next("--backend")?,
                "--stacks" => {
                    stacks = next("--stacks")?
                        .parse()
                        .map_err(|_| "--stacks must be a positive integer".to_string())?
                }
                "--slices" => {
                    slices = next("--slices")?
                        .parse()
                        .map_err(|_| "--slices must be a positive integer".to_string())?
                }
                "--width" => {
                    width = next("--width")?
                        .parse()
                        .map_err(|_| "--width must be a positive integer".to_string())?
                }
                "--height" => {
                    height = next("--height")?
                        .parse()
                        .map_err(|_| "--height must be a positive integer".to_string())?
                }
                "--warmup" => {
                    warmup = next("--warmup")?
                        .parse()
                        .map_err(|_| "--warmup must be a non-negative integer".to_string())?
                }
                "--skip-dag" => skip_dag = true,
                "--cpu-selected-fallback" => cpu_selected_fallback = true,
                "--label" => label = next("--label")?,
                other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
            }
        }
        let out = out.ok_or_else(|| format!("--out is required\n{USAGE}"))?;
        if stacks < 2 || slices < 3 {
            return Err("--stacks must be >= 2 and --slices >= 3".into());
        }
        if width == 0 || height == 0 || width % 64 != 0 {
            return Err("--width/--height must be positive and --width a multiple of 64".into());
        }
        if backend != "all" && backend_bit(&backend).is_err() {
            return Err(format!(
                "--backend must be metal|vulkan|gl|all, got `{backend}`"
            ));
        }
        Ok(Self {
            out,
            backend,
            stacks,
            slices,
            width,
            height,
            warmup,
            skip_dag,
            cpu_selected_fallback,
            label,
        })
    }
}

fn backend_bit(name: &str) -> Result<wgpu::Backends, String> {
    match name {
        "metal" => Ok(wgpu::Backends::METAL),
        "vulkan" => Ok(wgpu::Backends::VULKAN),
        "gl" => Ok(wgpu::Backends::GL),
        other => Err(format!("unknown backend name `{other}`")),
    }
}

// ---------------------------------------------------------------------------------------------
// Tiny trace logger (no extra dependency): `log` records from wgpu-core's backend init
// failures are exactly what explains "GL drivers/libraries could not be loaded".
// ---------------------------------------------------------------------------------------------
struct StderrLogger;
impl log::Log for StderrLogger {
    fn enabled(&self, _metadata: &log::Metadata<'_>) -> bool {
        true
    }
    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!(
                "[probe-log {} {}] {}",
                record.level(),
                record.target(),
                record.args()
            );
        }
    }
    fn flush(&self) {}
}
static LOGGER: StderrLogger = StderrLogger;

fn init_logging() {
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Debug);
}

// ---------------------------------------------------------------------------------------------
// Hashing helpers (same FNV-1a 64 over little-endian u32 words as the existing receipts).
// ---------------------------------------------------------------------------------------------
fn fnv1a64_words(words: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for word in words {
        for byte in word.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn fnv1a64_u64s(values: &[u64]) -> u64 {
    let mut words = Vec::with_capacity(values.len() * 2);
    for value in values {
        words.push(*value as u32);
        words.push((*value >> 32) as u32);
    }
    fnv1a64_words(&words)
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn unix_utc() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Avoid a date crate. `date -u` is available on the host; fall back to epoch seconds.
    Command::new("date")
        .args(["-u", "-r", &secs.to_string(), "+%Y-%m-%dT%H:%M:%SZ"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("unix:{secs}"))
}

// ---------------------------------------------------------------------------------------------
// Adapter / device JSON helpers
// ---------------------------------------------------------------------------------------------
fn adapter_info_json(info: &wgpu::AdapterInfo) -> Value {
    json!({
        "name": info.name,
        "vendor": info.vendor,
        "device": info.device,
        "backend": format!("{:?}", info.backend),
        "device_type": format!("{:?}", info.device_type),
        "driver": info.driver,
        "driver_info": info.driver_info,
        "subgroup_min_size": info.subgroup_min_size,
        "subgroup_max_size": info.subgroup_max_size,
    })
}

fn limits_json(l: &wgpu::Limits) -> Value {
    json!({
        "max_texture_dimension_1d": l.max_texture_dimension_1d,
        "max_texture_dimension_2d": l.max_texture_dimension_2d,
        "max_texture_array_layers": l.max_texture_array_layers,
        "max_bind_groups": l.max_bind_groups,
        "max_storage_buffers_per_shader_stage": l.max_storage_buffers_per_shader_stage,
        "max_storage_textures_per_shader_stage": l.max_storage_textures_per_shader_stage,
        "max_uniform_buffers_per_shader_stage": l.max_uniform_buffers_per_shader_stage,
        "max_storage_buffer_binding_size": l.max_storage_buffer_binding_size,
        "max_uniform_buffer_binding_size": l.max_uniform_buffer_binding_size,
        "max_buffer_size": l.max_buffer_size,
        "max_compute_workgroup_storage_size": l.max_compute_workgroup_storage_size,
        "max_compute_invocations_per_workgroup": l.max_compute_invocations_per_workgroup,
        "max_compute_workgroup_size_x": l.max_compute_workgroup_size_x,
        "max_compute_workgroup_size_y": l.max_compute_workgroup_size_y,
        "max_compute_workgroup_size_z": l.max_compute_workgroup_size_z,
        "max_compute_workgroups_per_dimension": l.max_compute_workgroups_per_dimension,
    })
}

fn feature_summary(features: wgpu::Features) -> Value {
    let desired = HardwareCapabilities::desired_silicon_features();
    json!({
        "raw_debug": format!("{:?}", features),
        "has_subgroup": features.contains(wgpu::Features::SUBGROUP),
        "has_subgroup_barrier": features.contains(wgpu::Features::SUBGROUP_BARRIER),
        "has_shader_f16": features.contains(wgpu::Features::SHADER_F16),
        "has_multi_draw_indirect_count": features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
        "has_indirect_first_instance": features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
        "has_shader_int64": features.contains(wgpu::Features::SHADER_INT64),
        "has_timestamp_query": features.contains(wgpu::Features::TIMESTAMP_QUERY),
        "has_pipeline_cache": features.contains(wgpu::Features::PIPELINE_CACHE),
        "has_polygon_mode_line": features.contains(wgpu::Features::POLYGON_MODE_LINE),
        "has_texture_adapter_specific_format_features": features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES),
        "desired_silicon_mask_missing": format!("{:?}", desired - features),
    })
}

// ---------------------------------------------------------------------------------------------
// Minimal compute + render readback
// ---------------------------------------------------------------------------------------------
const MIN_COMPUTE_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;

@compute @workgroup_size(64)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&data)) {
        data[i] = data[i] * 3u + 1u;
    }
}
"#;

const MIN_RENDER_WGSL: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[vi], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.25, 0.5, 0.75, 1.0);
}
"#;

fn readback_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Result<Vec<u8>, String> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| format!("device.poll after map_async failed: {e:?}"))?;
    let mapped = rx
        .recv()
        .map_err(|e| format!("map_async channel closed: {e}"))?;
    mapped.map_err(|e| format!("map_async failed: {e:?}"))?;
    let data = {
        let view = slice
            .get_mapped_range()
            .map_err(|e| format!("get_mapped_range failed: {e:?}"))?;
        view.to_vec()
    };
    buffer.unmap();
    Ok(data)
}

fn minimal_compute_readback(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Value, String> {
    let n = MIN_COMPUTE_WORK_ITEMS;
    let input: Vec<u32> = (0..n).collect();
    let expected: Vec<u32> = input.iter().map(|v| v.wrapping_mul(3).wrapping_add(1)).collect();
    let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
    let expected_bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();

    let storage = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe_min_compute_storage"),
        size: u64::from(n) * 4,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    queue.write_buffer(&storage, 0, &input_bytes);

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe_min_compute_wgsl"),
        source: wgpu::ShaderSource::Wgsl(MIN_COMPUTE_WGSL.into()),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("probe_min_compute_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("probe_min_compute_pl"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe_min_compute_pipeline"),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("cs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("probe_min_compute_bg"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage.as_entire_binding(),
        }],
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe_min_compute_staging"),
        size: u64::from(n) * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("probe_min_compute_encoder"),
    });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("probe_min_compute_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&storage, 0, &staging, 0, u64::from(n) * 4);
    queue.submit(Some(encoder.finish()));

    let got_bytes = readback_buffer(device, &staging)?;
    let got: Vec<u32> = got_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let match_expected = got == expected;
    let mut first_mismatch = None;
    if !match_expected {
        for i in 0..got.len().min(expected.len()) {
            if got[i] != expected[i] {
                first_mismatch = Some((i, got[i], expected[i]));
                break;
            }
        }
    }
    Ok(json!({
        "ok": match_expected,
        "n": n,
        "workgroups": n.div_ceil(64),
        "workgroup_size": 64,
        "rule": "w[i] = w[i] * 3 + 1 (u32 wrapping) over 0..255",
        "expected_sha256": sha256_hex(&expected_bytes),
        "readback_sha256": sha256_hex(&got_bytes),
        "match_expected": match_expected,
        "first_mismatch": first_mismatch.map(|(i, got, expected)| json!({"index": i, "got": got, "expected": expected})),
        "readback_words": got.len(),
    }))
}

fn minimal_render_readback(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Value, String> {
    let width = MIN_RENDER_WIDTH;
    let height = MIN_RENDER_HEIGHT;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("probe_min_render_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe_min_render_wgsl"),
        source: wgpu::ShaderSource::Wgsl(MIN_RENDER_WGSL.into()),
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("probe_min_render_pipeline"),
        layout: None,
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    });

    let bytes_per_row = width * 4; // 64 * 4 = 256: COPY_BYTES_PER_ROW_ALIGNMENT
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe_min_render_staging"),
        size: u64::from(bytes_per_row) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("probe_min_render_encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("probe_min_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let got = readback_buffer(device, &staging)?;
    let mut colors: BTreeSet<[u8; 4]> = BTreeSet::new();
    for px in got.chunks_exact(4).take((width * height) as usize) {
        colors.insert([px[0], px[1], px[2], px[3]]);
    }
    let expected = [64u8, 128, 191, 255];
    // Vulkan "Conversion From Floating-Point to Normalized Fixed-Point" (fundamentals.adoc):
    // convertFloatToUint returns EITHER of the two integers closest to f * 255 ("should" round
    // to nearest). 0.5 * 255 = 127.5 is a tie, so 127 and 128 are both conformant (NVK on the
    // x17 gives 127). Accept the two nearest values per channel; record exact-match separately.
    let allowed: [[u8; 2]; 4] = [[63, 64], [127, 128], [191, 192], [255, 255]];
    let all_equal_expected = colors.len() == 1 && colors.contains(&expected);
    let within_rounding_rule = !colors.is_empty()
        && colors.iter().all(|c| (0..4).all(|k| allowed[k].contains(&c[k])));
    Ok(json!({
        "ok": within_rounding_rule,
        "rule": "each channel one of the two unorm8 values nearest shader_color * 255 (Vulkan float->UNORM)",
        "within_rounding_rule": within_rounding_rule,
        "width": width,
        "height": height,
        "format": "Rgba8Unorm",
        "shader_color": [0.25, 0.5, 0.75, 1.0],
        "expected_uniform_rgba8": expected,
        "distinct_rgba8": colors.iter().map(|c| json!(c)).collect::<Vec<_>>(),
        "all_pixels_equal_expected": all_equal_expected,
        "readback_bytes": got.len(),
        "readback_sha256": sha256_hex(&got),
    }))
}

fn minimal_tests(device: &wgpu::Device, queue: &wgpu::Queue) -> Value {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let compute = match minimal_compute_readback(device, queue) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": e}),
    };
    let render = match minimal_render_readback(device, queue) {
        Ok(v) => v,
        Err(e) => json!({"ok": false, "error": e}),
    };
    let validation_error = pollster::block_on(scope.pop()).map(|e| e.to_string());
    let all_ok = validation_error.is_none()
        && compute.get("ok").and_then(Value::as_bool).unwrap_or(false)
        && render.get("ok").and_then(Value::as_bool).unwrap_or(false);
    json!({
        "all_ok": all_ok,
        "compute": compute,
        "render": render,
        "validation_error": validation_error,
    })
}

// ---------------------------------------------------------------------------------------------
// Tessera GPU-driven DAG view (same path as foreplay-render/examples/tessera_gpu_driven_visbuf.rs)
// ---------------------------------------------------------------------------------------------
fn displaced_sphere(
    stacks: usize,
    slices: usize,
    radius: f32,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut normals = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut uvs = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    let rock_radius = |dir: Vec3| -> f32 {
        let n1 = det_sin(dir.x * 3.1 + dir.y * 2.3) * det_cos(dir.z * 2.7);
        let n2 = det_sin(dir.y * 6.7 - dir.z * 5.3) * 0.35;
        radius * (1.0 + 0.14 * n1 + 0.05 * n2)
    };
    for iy in 0..=stacks {
        let v = iy as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = det_sin_cos(theta);
        for ix in 0..=slices {
            let u = ix as f32 / slices as f32;
            let phi = if ix == slices {
                0.0
            } else {
                u * std::f32::consts::TAU
            };
            let (sin_p, cos_p) = det_sin_cos(phi);
            let dir = Vec3::new(sin_t * cos_p, cos_t, sin_t * sin_p).normalize();
            let p = dir * rock_radius(dir);
            positions.push(p.to_array());
            normals.push(dir.to_array());
            uvs.push([u, v]);
        }
    }
    let stride = slices + 1;
    for iy in 0..stacks {
        for ix in 0..slices {
            let a = (iy * stride + ix) as u32;
            let b = (iy * stride + ix + 1) as u32;
            let c = ((iy + 1) * stride + ix) as u32;
            let d = ((iy + 1) * stride + ix + 1) as u32;
            if iy != 0 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if iy != stacks - 1 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    (positions, normals, uvs, indices)
}

struct ViewFrame {
    view_proj: Mat4,
    params: NaniteCullParams,
    shade: CompressedVisBufShadeConfig,
}

fn make_primary_view(radius: f32, aspect: f32, width: u32, height: u32) -> ViewFrame {
    // G3l/G3n primary view index 18: dist = radius * 10, fov 15 deg, offset 0, err 1.0 px.
    let (dist, cam_fov, off, err_px) = (radius * 10.0, 15.0_f32, 0.0_f32, 1.0_f32);
    let eye = Vec3::new(0.0, 0.0, dist);
    let target = Vec3::new(dist * (cam_fov.to_radians() * 0.5).tan() * off, 0.0, 0.0);
    let mut cam = PerspectiveCamera3D::new(eye, cam_fov, aspect);
    cam.near = (dist - radius * 1.3).max(0.1);
    cam.far = dist + radius * 2.5;
    cam.look_at(target, Vec3::Y);
    let view_proj = cam.view_projection_matrix();
    let mut params = NaniteCullParams::new(
        view_proj,
        cam.projection_matrix(),
        eye,
        cam.near,
        width,
        height,
    );
    params.pixel_error_threshold = err_px;
    let shade = CompressedVisBufShadeConfig {
        camera_pos: eye,
        exposure: 1.35,
        sun_dir: Vec3::new(0.42, 0.34, -0.84).normalize(),
        sun_color: Vec3::new(1.0, 0.84, 0.62),
        sun_intensity: 4.2,
        haze_density: 0.003,
        sky_zenith: Vec3::new(0.08, 0.21, 0.55),
        sky_horizon: Vec3::new(0.78, 0.55, 0.38),
        time_sec: 1.0,
    };
    ViewFrame {
        view_proj,
        params,
        shade,
    }
}

/// Canonical per-pixel identity (order-independent of atomic work-item slots), exactly the
/// receipt convention used by `tessera_gpu_driven_visbuf`: background 0; otherwise
/// `(1<<63) | cluster<<32 | instance<<8 | prim`.
fn resolve_identities(
    frame: &CompressedVisBufFrameOutput,
    work_items: &[GpuCompressedClusterWorkItem],
) -> Result<Vec<u64>, String> {
    let mut ids = Vec::with_capacity(frame.work_item_indices.len());
    for (px, &wi) in frame.work_item_indices.iter().enumerate() {
        if frame.depth_bits[px] == 0 {
            if wi != u32::MAX {
                return Err(format!("pixel {px}: background depth but work-item index {wi}"));
            }
            ids.push(0);
            continue;
        }
        if wi == u32::MAX {
            return Err(format!("pixel {px}: covered depth but background work-item index"));
        }
        let item = work_items
            .get(wi as usize)
            .ok_or_else(|| format!("pixel {px}: work-item index {wi} out of range"))?;
        let prim = frame.payloads[px] & 0x3F;
        ids.push(
            (1u64 << 63)
                | ((item.cluster_id as u64) << 32)
                | ((item.instance_id as u64) << 8)
                | prim as u64,
        );
    }
    Ok(ids)
}

/// Slot-for-slot equality between GPU culler visible records and GPU-produced work items.
fn validate_production(
    cull: &GpuHierarchyCullReadback,
    produced: &GpuDrivenWorkItemReadback,
    header_triangles: &[u32],
) -> Result<(), String> {
    if cull.overflow != 0 {
        return Err(format!("hierarchy cull overflow {}", cull.overflow));
    }
    if produced.overflow != 0 {
        return Err(format!("produce pass overflow {}", produced.overflow));
    }
    if cull.selected.len() != cull.selected_count as usize {
        return Err(format!(
            "cull.selected len {} != selected_count {}",
            cull.selected.len(),
            cull.selected_count
        ));
    }
    if produced.selected_count != cull.selected_count || produced.produced_count != cull.selected_count
    {
        return Err(format!(
            "produced {} / selected_count {} != cull.selected_count {}",
            produced.produced_count, produced.selected_count, cull.selected_count
        ));
    }
    if produced.raster_dispatch != [cull.selected_count, 1, 1] {
        return Err(format!(
            "raster dispatch args {:?} != [{}, 1, 1]",
            produced.raster_dispatch, cull.selected_count
        ));
    }
    if produced.work_items.len() < cull.selected_count as usize {
        return Err(format!(
            "work-item capacity {} < selected count {}",
            produced.work_items.len(),
            cull.selected_count
        ));
    }
    for i in 0..cull.selected_count as usize {
        let draw = &cull.selected[i];
        let item = &produced.work_items[i];
        if item.instance_id != draw.instance_index || item.cluster_id != draw.cluster_index {
            return Err(format!(
                "work item {i} = (instance {}, cluster {}) != visible draw (instance {}, cluster {})",
                item.instance_id, item.cluster_id, draw.instance_index, draw.cluster_index
            ));
        }
        if item.const_attr_mask != 0
            || item.const_normal_oct != 0
            || item.const_material_id != 0
            || item.cluster_flags != 0
            || item._pad0 != 0
            || item._pad1 != 0
        {
            return Err(format!("work item {i} has non-zero constant-page fields"));
        }
        let header_tris = *header_triangles
            .get(item.cluster_id as usize)
            .ok_or_else(|| format!("work item {i}: cluster {} outside pool", item.cluster_id))?;
        if header_tris != draw.index_count / 3 {
            return Err(format!(
                "work item {i}: identity pool header {} has {header_tris} tris, draw index_count {} = {} tris",
                item.cluster_id,
                draw.index_count,
                draw.index_count / 3
            ));
        }
    }
    Ok(())
}

fn run_dag_view(device: &wgpu::Device, queue: &wgpu::Queue, args: &Args) -> Value {
    let mut out = Map::new();
    let timings = std::cell::RefCell::new(Map::new());
    let result = (|| -> Result<(), String> {
        // ---- declared device limits matter for the pool size ----------------------------
        timings.borrow_mut().insert(
            "device_max_storage_buffer_binding_size".into(),
            json!(device.limits().max_storage_buffer_binding_size),
        );
        timings.borrow_mut().insert(
            "device_max_buffer_size".into(),
            json!(device.limits().max_buffer_size),
        );

        // ---- 1. dense mesh + validated multi-LOD DAG ------------------------------------
        let t = Instant::now();
        let (positions, normals, uvs, indices) =
            displaced_sphere(args.stacks, args.slices, 5.0);
        let vertex_count = positions.len();
        let triangle_count = indices.len() / 3;
        let (mesh, _dag_diag): (ClusteredMesh, ClusterDagBuildDiagnostics) =
            ClusterDagBuilder::try_build_with_diagnostics(
                &ClusterBuildConfig::default(),
                &positions,
                &normals,
                &uvs,
                &indices,
            )
            .map_err(|e| format!("ClusterDagBuilder::try_build_with_diagnostics: {e:?}"))?;
        let dag_stats = mesh
            .validate_cluster_dag()
            .map_err(|e| format!("validate_cluster_dag: {e}"))?;
        timings
            .borrow_mut()
            .insert("dag_build_ms".into(), json!(t.elapsed().as_secs_f64() * 1000.0));
        out.insert(
            "mesh".into(),
            json!({
                "stacks": args.stacks,
                "slices": args.slices,
                "triangles": triangle_count,
                "vertices": vertex_count,
                "total_clusters": mesh.clusters.len(),
                "lod_count": mesh.lod_cluster_counts.len(),
                "lod_cluster_counts": mesh.lod_cluster_counts,
                "dag_valid": true,
                "dag_stats": format!("{dag_stats:?}"),
            }),
        );

        // ---- 2. static identity-indexed pool (all DAG clusters, no view selection) -----
        let t = Instant::now();
        let mut max_axis_span_m = 0.0_f32;
        for cluster in &mesh.clusters {
            let start = cluster.first_index as usize;
            let end = start + cluster.index_count as usize;
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for &vi in &mesh.indices[start..end] {
                let p = mesh.vertices[vi as usize].pos;
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            for k in 0..3 {
                max_axis_span_m = max_axis_span_m.max(mx[k] - mn[k]);
            }
        }
        let mut grid_snap_exponent = -12i32;
        loop {
            let step = 2.0_f32.powi(grid_snap_exponent);
            let max_cells = (max_axis_span_m / step).ceil() as i64 + 2;
            if max_cells <= 65_535 {
                break;
            }
            grid_snap_exponent += 1;
            if grid_snap_exponent > 0 {
                return Err("no global grid snap exponent fits the cluster span".into());
            }
        }
        let encode_options = ClusterEncodeOptions {
            profile: ClusterVertexProfile::HighPrecision16B,
            global_grid_snap: Some(GlobalGridSnap::power_of_two(grid_snap_exponent)),
        };
        let all_clusters: Vec<(u32, u32)> = (0..mesh.clusters.len() as u32)
            .map(|cluster| (cluster, 0))
            .collect();
        let identity = TesseraDagVisBufSelection::from_dag_selection_with_options(
            &mesh,
            &all_clusters,
            encode_options,
        )
        .map_err(|e| format!("TesseraDagVisBufSelection::from_dag_selection_with_options: {e:?}"))?;
        if identity.packed_pool.headers.len() != mesh.clusters.len() {
            return Err(format!(
                "identity pool has {} headers for {} DAG clusters",
                identity.packed_pool.headers.len(),
                mesh.clusters.len()
            ));
        }
        let header_triangles: Vec<u32> = identity
            .packed_pool
            .headers
            .iter()
            .map(|h| u32::from(h.triangle_count()))
            .collect();
        for (cluster_index, cluster) in mesh.clusters.iter().enumerate() {
            if header_triangles[cluster_index] != cluster.index_count / 3 {
                return Err(format!(
                    "identity pool header {cluster_index} has {} tris, DAG cluster has {}",
                    header_triangles[cluster_index],
                    cluster.index_count / 3
                ));
            }
        }
        timings
            .borrow_mut()
            .insert("identity_pool_ms".into(), json!(t.elapsed().as_secs_f64() * 1000.0));
        out.insert(
            "identity_pool".into(),
            json!({
                "grid_snap_exponent": grid_snap_exponent,
                "max_axis_span_m": max_axis_span_m,
                "headers": identity.packed_pool.headers.len(),
                "vertex_words": identity.packed_pool.vertex_words.len(),
                "index_words": identity.packed_pool.index_words.len(),
                "index_count": identity.index_count,
                "work_items_ignored": identity.work_items.len(),
            }),
        );

        // ---- 3. GPU hierarchy culler + GPU-driven compressed VisBuf renderer -----------
        let culler_instances = vec![GpuClusterInstance::new(
            Mat4::IDENTITY,
            [1.0; 4],
            0,
            mesh.clusters.len() as u32,
            0,
            0,
        )];
        let visbuf_instances = vec![GpuVisBufInstance {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            albedo_roughness: [0.42, 0.36, 0.30, 0.78],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_DEFAULT, 0, 0],
        }];
        let no_lights: Vec<GpuCityLight> = Vec::new();
        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 120.0,
            ..SwRasterConfig::default()
        };

        let t = Instant::now();
        let culler = NaniteClusterHierarchyCullerGpu::new(device, &mesh, &culler_instances)
            .map_err(|e| format!("NaniteClusterHierarchyCullerGpu::new: {e:?}"))?;
        timings
            .borrow_mut()
            .insert("culler_build_ms".into(), json!(t.elapsed().as_secs_f64() * 1000.0));
        let t = Instant::now();
        let renderer = HardwareCompressedVisBufRenderer::new_gpu_driven(
            device,
            args.width,
            args.height,
            &identity.packed_pool,
            &visbuf_instances,
            culler.visbuf_selection_source(),
        )
        .map_err(|e| format!("HardwareCompressedVisBufRenderer::new_gpu_driven: {e:?}"))?;
        timings
            .borrow_mut()
            .insert("renderer_build_ms".into(), json!(t.elapsed().as_secs_f64() * 1000.0));
        out.insert(
            "setup".into(),
            json!({
                "culler": "NaniteClusterHierarchyCullerGpu",
                "renderer": "HardwareCompressedVisBufRenderer::new_gpu_driven",
                "is_gpu_driven": renderer.is_gpu_driven(),
                "max_selected_draws": culler.max_selected_draws(),
                "work_item_capacity": renderer.work_item_count(),
                "cull_workgroups": culler.dispatch_schedule().iter().map(|d| json!({
                    "lod_level": d.lod_level,
                    "workgroups": d.workgroups,
                    "frontier_capacity": d.frontier_capacity,
                })).collect::<Vec<_>>(),
            }),
        );

        // ---- 4. primary view (G3n index 18) + GPU-driven frame --------------------------
        let radius = mesh.mesh_radius.max(1.0);
        let aspect = args.width as f32 / args.height as f32;
        let view = make_primary_view(radius, aspect, args.width, args.height);

        let t = Instant::now();
        let mut validation_error: Option<String> = None;
        for frame_index in 0..(args.warmup + 1) {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tessera_second_backend_probe_frame_encoder"),
            });
            culler
                .encode_cull(queue, &mut enc, &view.params)
                .map_err(|e| format!("culler.encode_cull failed: {e:?}"))?;
            renderer
                .encode_gpu_driven_frame(
                    queue,
                    &mut enc,
                    view.view_proj,
                    &raster_cfg,
                    &view.shade,
                    &no_lights,
                )
                .map_err(|e| format!("renderer.encode_gpu_driven_frame failed: {e:?}"))?;
            queue.submit(Some(enc.finish()));
            if let Some(err) = pollster::block_on(scope.pop()) {
                validation_error = Some(err.to_string());
                out.insert("validation_error".into(), json!(validation_error));
                return Err(format!(
                    "wgpu validation error while submitting GPU-driven frame {frame_index}: {err}"
                ));
            }
        }
        timings
            .borrow_mut()
            .insert("encode_submit_warmup_ms".into(), json!(t.elapsed().as_secs_f64() * 1000.0));

        // ---- 5. verification-only readbacks (outside any steady-state claim) -----------
        let t = Instant::now();
        let cull = culler
            .readback(device, queue)
            .map_err(|e| format!("culler.readback: {e:?}"))?;
        let produced = renderer
            .read_back_gpu_driven_work_items(device, queue)
            .map_err(|e| format!("read_back_gpu_driven_work_items: {e:?}"))?;
        let frame = renderer
            .read_back_frame(device, queue)
            .map_err(|e| format!("read_back_frame: {e:?}"))?;
        timings
            .borrow_mut()
            .insert("verification_readback_ms".into(), json!(t.elapsed().as_secs_f64() * 1000.0));

        validate_production(&cull, &produced, &header_triangles)
            .map_err(|e| format!("validate_production: {e}"))?;

        let gpu_ids = resolve_identities(&frame, &produced.work_items)?;
        let identity_hash = fnv1a64_u64s(&gpu_ids);
        let rgba8_hash = fnv1a64_words(&frame.rgba8);
        let depth_hash = fnv1a64_words(&frame.depth_bits);

        // CPU hierarchy oracle for the same view (selection only).
        let cpu_cut = hierarchical_cull_clusters_top_down(&mesh, &culler_instances, &view.params)
            .map_err(|e| format!("hierarchical_cull_clusters_top_down: {e:?}"))?;
        let mut cpu_keys: Vec<(u32, u32)> = cpu_cut
            .selected
            .iter()
            .map(|d| (d.instance_index, d.cluster_index))
            .collect();
        cpu_keys.sort_unstable();
        let gpu_keys = cull.sorted_selection_keys();
        let selection_matches = cpu_keys == gpu_keys
            && cpu_cut.selected_triangles == cull.selected_triangles()
            && cpu_cut.nodes_visited == cull.nodes_visited();

        let png_path = args.out.join("gpu_driven_primary.png");
        let rgba8_bytes = frame.to_rgba8_bytes();
        image::RgbaImage::from_raw(args.width, args.height, rgba8_bytes.clone())
            .ok_or("could not build RgbaImage from GPU-driven frame")?
            .save(&png_path)
            .map_err(|e| format!("save {png_path:?}: {e}"))?;
        let png_sha256 = sha256_hex(&fs::read(&png_path).map_err(|e| format!("read png: {e}"))?);

        let covered = frame.covered_pixel_count();
        let pixels = (args.width as usize) * (args.height as usize);
        out.insert(
            "result".into(),
            json!({
                "view": "primary (G3n view index 18: dist radius*10, fov 15 deg, err 1.0 px)",
                "viewport": [args.width, args.height],
                "warmup_frames": args.warmup,
                "gpu_selected": cull.selected_count,
                "gpu_selected_triangles": cull.selected_triangles(),
                "gpu_visited_nodes": cull.nodes_visited(),
                "gpu_selected_by_lod": cull.selected_by_lod(),
                "gpu_produced_work_items": produced.produced_count,
                "gpu_raster_dispatch": produced.raster_dispatch,
                "covered_pixels": covered,
                "total_pixels": pixels,
                "covered_pixels_percent": (covered as f64 / pixels as f64) * 100.0,
                "identity_hash": format!("0x{identity_hash:016x}"),
                "rgba8_hash": format!("0x{rgba8_hash:016x}"),
                "depth_hash": format!("0x{depth_hash:016x}"),
                "gpu_selection_matches_cpu_hierarchy_oracle": selection_matches,
                "gpu_work_items_equal_visible_records_slot_for_slot": true,
                "routing_counters": {
                    "sw_clusters": frame.routing_counters.sw_clusters_count,
                    "hw_clusters": frame.routing_counters.hw_clusters_count,
                    "sw_triangles": frame.routing_counters.sw_triangles_count,
                    "hw_triangles": frame.routing_counters.hw_triangles_count,
                    "sw_pixels_written": frame.routing_counters.sw_pixels_written,
                    "culled_triangles": frame.routing_counters.culled_triangles_count,
                    "contested_pixels": frame.routing_counters.contested_pixels_count,
                    "hw_queue_overflow": frame.routing_counters.hw_queue_overflow_count,
                },
                "hw_fallback_dispatch": frame.hw_fallback_dispatch,
                "png": "gpu_driven_primary.png",
                "png_sha256": png_sha256,
                "used_hardware_gpu": frame.used_hardware_gpu,
            }),
        );
        out.insert("timings_ms".into(), Value::Object(timings.borrow().clone()));
        Ok(())
    })();
    out.insert("ok".into(), json!(result.is_ok()));
    if let Err(e) = result {
        out.insert("error".into(), json!(e));
    }
    Value::Object(out)
}


/// Canonical per-pixel identity from a CPU-selected compressed VisBuf frame: its work-item
/// cluster_id indexes the *selected* pool, so map it back through `source_cluster_of_pool`
/// before hashing.
fn resolve_identities_mapped(
    frame: &CompressedVisBufFrameOutput,
    work_items: &[GpuCompressedClusterWorkItem],
    source_cluster_of_pool: &[u32],
) -> Result<Vec<u64>, String> {
    let mut ids = Vec::with_capacity(frame.work_item_indices.len());
    for (px, &wi) in frame.work_item_indices.iter().enumerate() {
        if frame.depth_bits[px] == 0 {
            if wi != u32::MAX {
                return Err(format!("pixel {px}: background depth but work-item index {wi}"));
            }
            ids.push(0);
            continue;
        }
        if wi == u32::MAX {
            return Err(format!("pixel {px}: covered depth but background work-item index"));
        }
        let item = work_items
            .get(wi as usize)
            .ok_or_else(|| format!("pixel {px}: work-item index {wi} out of range"))?;
        let cluster = *source_cluster_of_pool
            .get(item.cluster_id as usize)
            .ok_or_else(|| format!("pixel {px}: cluster_id {} outside source map", item.cluster_id))?;
        let prim = frame.payloads[px] & 0x3F;
        ids.push(
            (1u64 << 63)
                | ((cluster as u64) << 32)
                | ((item.instance_id as u64) << 8)
                | prim as u64,
        );
    }
    Ok(ids)
}

/// Fallback capability test: CPU hierarchy cull selection -> compressed VisBuf GPU raster/shade
/// pipeline (`HardwareCompressedVisBufPipeline::execute`). This is NOT the GPU-driven path (it
/// does not run the GPU hierarchy culler or GPU work-item produce pass); it isolates whether the
/// remaining GPU VisBuf kernels work on a backend whose hierarchy-culler shader fails to compile.
fn run_cpu_selected_dag(device: &wgpu::Device, queue: &wgpu::Queue, args: &Args) -> Value {
    let mut out = Map::new();
    let result = (|| -> Result<(), String> {
        let (positions, normals, uvs, indices) = displaced_sphere(args.stacks, args.slices, 5.0);
        let vertex_count = positions.len();
        let triangle_count = indices.len() / 3;
        let (mesh, _diag): (ClusteredMesh, ClusterDagBuildDiagnostics) =
            ClusterDagBuilder::try_build_with_diagnostics(
                &ClusterBuildConfig::default(),
                &positions,
                &normals,
                &uvs,
                &indices,
            )
            .map_err(|e| format!("ClusterDagBuilder: {e:?}"))?;
        mesh.validate_cluster_dag()
            .map_err(|e| format!("validate_cluster_dag: {e}"))?;

        let mut max_axis_span_m = 0.0_f32;
        for cluster in &mesh.clusters {
            let start = cluster.first_index as usize;
            let end = start + cluster.index_count as usize;
            let mut mn = [f32::INFINITY; 3];
            let mut mx = [f32::NEG_INFINITY; 3];
            for &vi in &mesh.indices[start..end] {
                let p = mesh.vertices[vi as usize].pos;
                for k in 0..3 {
                    mn[k] = mn[k].min(p[k]);
                    mx[k] = mx[k].max(p[k]);
                }
            }
            for k in 0..3 {
                max_axis_span_m = max_axis_span_m.max(mx[k] - mn[k]);
            }
        }
        let mut grid_snap_exponent = -12i32;
        loop {
            let step = 2.0_f32.powi(grid_snap_exponent);
            let max_cells = (max_axis_span_m / step).ceil() as i64 + 2;
            if max_cells <= 65_535 {
                break;
            }
            grid_snap_exponent += 1;
            if grid_snap_exponent > 0 {
                return Err("no global grid snap exponent fits the cluster span".into());
            }
        }
        let encode_options = ClusterEncodeOptions {
            profile: ClusterVertexProfile::HighPrecision16B,
            global_grid_snap: Some(GlobalGridSnap::power_of_two(grid_snap_exponent)),
        };

        let culler_instances = vec![GpuClusterInstance::new(
            Mat4::IDENTITY,
            [1.0; 4],
            0,
            mesh.clusters.len() as u32,
            0,
            0,
        )];
        let visbuf_instances = vec![GpuVisBufInstance {
            model: Mat4::IDENTITY.to_cols_array_2d(),
            albedo_roughness: [0.42, 0.36, 0.30, 0.78],
            emissive_metallic: [0.0; 4],
            material_params: [0, MAT_DEFAULT, 0, 0],
        }];
        let no_lights: Vec<GpuCityLight> = Vec::new();
        let raster_cfg = SwRasterConfig {
            max_sw_raster_extent_px: 120.0,
            ..SwRasterConfig::default()
        };
        let radius = mesh.mesh_radius.max(1.0);
        let aspect = args.width as f32 / args.height as f32;
        let view = make_primary_view(radius, aspect, args.width, args.height);

        let t = Instant::now();
        let cpu_cut = hierarchical_cull_clusters_top_down(&mesh, &culler_instances, &view.params)
            .map_err(|e| format!("hierarchical_cull_clusters_top_down: {e:?}"))?;
        let mut selection: Vec<(u32, u32)> = cpu_cut
            .selected
            .iter()
            .map(|d| (d.cluster_index, d.instance_index))
            .collect();
        selection.sort_unstable();
        let bridge = TesseraDagVisBufSelection::from_dag_selection_with_options(
            &mesh,
            &selection,
            encode_options,
        )
        .map_err(|e| format!("TesseraDagVisBufSelection: {e:?}"))?;
        let cpu_cull_ms = t.elapsed().as_secs_f64() * 1000.0;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let t = Instant::now();
        let pipeline = HardwareCompressedVisBufPipeline::new(device);
        let frame = pipeline
            .execute(
                device,
                queue,
                args.width,
                args.height,
                view.view_proj,
                &raster_cfg,
                &view.shade,
                &bridge.packed_pool,
                &bridge.work_items,
                &visbuf_instances,
                &no_lights,
            )
            .map_err(|e| format!("HardwareCompressedVisBufPipeline::execute: {e:?}"))?;
        let validation_error = pollster::block_on(scope.pop()).map(|e| e.to_string());
        if let Some(err) = &validation_error {
            out.insert("validation_error".into(), json!(err));
        }
        let execute_ms = t.elapsed().as_secs_f64() * 1000.0;

        let ids = resolve_identities_mapped(&frame, &bridge.work_items, &bridge.source_cluster_indices)?;
        let covered = frame.covered_pixel_count();
        let pixels = (args.width as usize) * (args.height as usize);
        let png_path = args.out.join("cpu_selected_fallback_primary.png");
        image::RgbaImage::from_raw(args.width, args.height, frame.to_rgba8_bytes())
            .ok_or("could not build RgbaImage from CPU-selected VisBuf frame")?
            .save(&png_path)
            .map_err(|e| format!("save {png_path:?}: {e}"))?;
        let png_sha256 = sha256_hex(&fs::read(&png_path).map_err(|e| format!("read png: {e}"))?);
        out.insert(
            "result".into(),
            json!({
                "path": "CPU hierarchy cull selection -> TesseraDagVisBufSelection -> HardwareCompressedVisBufPipeline::execute (CPU-uploaded work items; NOT gpu-driven)",
                "mesh": {"stacks": args.stacks, "slices": args.slices, "triangles": triangle_count, "vertices": vertex_count, "total_clusters": mesh.clusters.len()},
                "viewport": [args.width, args.height],
                "cpu_selected": cpu_cut.selected.len(),
                "cpu_selected_triangles": cpu_cut.selected_triangles,
                "cpu_visited_nodes": cpu_cut.nodes_visited,
                "covered_pixels": covered,
                "covered_pixels_percent": (covered as f64 / pixels as f64) * 100.0,
                "identity_hash": format!("0x{:016x}", fnv1a64_u64s(&ids)),
                "rgba8_hash": format!("0x{:016x}", fnv1a64_words(&frame.rgba8)),
                "depth_hash": format!("0x{:016x}", fnv1a64_words(&frame.depth_bits)),
                "routing_counters": {
                    "sw_clusters": frame.routing_counters.sw_clusters_count,
                    "sw_triangles": frame.routing_counters.sw_triangles_count,
                    "sw_pixels_written": frame.routing_counters.sw_pixels_written,
                    "culled_triangles": frame.routing_counters.culled_triangles_count,
                    "contested_pixels": frame.routing_counters.contested_pixels_count,
                },
                "hw_fallback_dispatch": frame.hw_fallback_dispatch,
                "png": "cpu_selected_fallback_primary.png",
                "png_sha256": png_sha256,
                "validation_error": validation_error,
                "timings_ms": {"cpu_cull_and_bridge": cpu_cull_ms, "pipeline_execute": execute_ms},
                "used_hardware_gpu": frame.used_hardware_gpu,
            }),
        );
        Ok(())
    })();
    out.insert("ok".into(), json!(result.is_ok()));
    if let Err(e) = result {
        out.insert("error".into(), json!(e));
    }
    Value::Object(out)
}

// ---------------------------------------------------------------------------------------------
// One backend probe
// ---------------------------------------------------------------------------------------------
fn probe_backend(name: &str, args: &Args) -> Value {
    let mut phase = Map::new();
    phase.insert("backend".into(), json!(name));
    let bit = match backend_bit(name) {
        Ok(b) => b,
        Err(e) => {
            phase.insert("error".into(), json!(e));
            return Value::Object(phase);
        }
    };

    let enabled = wgpu::Instance::enabled_backend_features();
    phase.insert(
        "compile_time_backend_features".into(),
        json!(format!("{enabled:?}")),
    );
    phase.insert("compile_time_enabled".into(), json!(enabled.contains(bit)));

    // Explicit instance for exactly this backend (not `Instance::default()`).
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = bit;
    let instance = wgpu::Instance::new(desc);

    let adapters = pollster::block_on(instance.enumerate_adapters(bit));
    phase.insert(
        "enumerate_adapters".into(),
        json!(adapters
            .iter()
            .map(|a| adapter_info_json(&a.get_info()))
            .collect::<Vec<_>>()),
    );
    phase.insert("adapter_count".into(), json!(adapters.len()));

    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    })) {
        Ok(a) => a,
        Err(e) => {
            phase.insert("request_adapter_ok".into(), json!(false));
            phase.insert("request_adapter_error".into(), json!(e.to_string()));
            phase.insert("outcome".into(), json!("no_adapter"));
            return Value::Object(phase);
        }
    };
    phase.insert("request_adapter_ok".into(), json!(true));
    let info = adapter.get_info();
    phase.insert("adapter".into(), adapter_info_json(&info));

    let adapter_features = adapter.features();
    let adapter_limits = adapter.limits();
    let desired = adapter_features & HardwareCapabilities::desired_silicon_features();
    let stable = desired - wgpu::Features::all_experimental_mask();
    phase.insert("adapter_features".into(), feature_summary(adapter_features));
    phase.insert("adapter_limits".into(), limits_json(&adapter_limits));
    phase.insert(
        "desired_silicon_features_supported".into(),
        json!(format!("{desired:?}")),
    );
    phase.insert(
        "requestable_stable_features".into(),
        json!(format!("{stable:?}")),
    );
    phase.insert(
        "adapter_is_software".into(),
        json!(info.device_type == wgpu::DeviceType::Cpu),
    );

    // ---- request device: try stable-desired + raised limits, then empty + fallback limits
    let fallback_limits = wgpu::Limits {
        max_compute_workgroup_storage_size: adapter_limits
            .max_compute_workgroup_storage_size
            .min(32_768),
        ..wgpu::Limits::default()
    };
    let attempts: Vec<(&str, wgpu::Features, wgpu::Limits)> = vec![
        (
            "stable_desired_features__raised_limits",
            stable,
            HardwareCapabilities::raised_limits_for(&adapter_limits, stable),
        ),
        (
            "empty_features__fallback_limits",
            wgpu::Features::empty(),
            fallback_limits,
        ),
        (
            "empty_features__downlevel_webgl2_limits",
            wgpu::Features::empty(),
            wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter_limits.clone()),
        ),
    ];
    let mut attempt_rows = Vec::new();
    let mut success = None;
    for (label, features, limits) in attempts {
        let res = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("tessera_second_backend_probe_device"),
            required_features: features,
            required_limits: limits.clone(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::default(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }));
        match res {
            Ok((device, queue)) => {
                attempt_rows.push(json!({
                    "label": label,
                    "ok": true,
                    "requested_features": format!("{features:?}"),
                }));
                success = Some((device, queue));
                break;
            }
            Err(e) => {
                attempt_rows.push(json!({
                    "label": label,
                    "ok": false,
                    "requested_features": format!("{features:?}"),
                    "error": e.to_string(),
                }));
            }
        }
    }
    phase.insert("request_device_attempts".into(), json!(attempt_rows));
    let Some((device, queue)) = success else {
        phase.insert("request_device_ok".into(), json!(false));
        phase.insert("outcome".into(), json!("no_device"));
        return Value::Object(phase);
    };
    phase.insert("request_device_ok".into(), json!(true));
    device.set_device_lost_callback(|reason, message| {
        eprintln!("[probe-device-lost] reason={reason:?} message={message}");
    });
    // Optional diagnostic: log uncaptured wgpu errors instead of wgpu's default fatal panic.
    // This lets a backend's first validation error be recorded before any later contagious
    // invalidity (e.g. an invalid buffer) turns into a util::create_buffer_init panic.
    if std::env::var("TESSERA_PROBE_LOG_UNCAPTURED").ok().as_deref() == Some("1") {
        device.on_uncaptured_error(std::sync::Arc::new(|err| {
            eprintln!("[probe-uncaptured] {err}");
        }));
    }
    phase.insert(
        "device_features".into(),
        feature_summary(device.features()),
    );
    phase.insert("device_limits".into(), limits_json(&device.limits()));

    // ---- minimal compute + render readback ---------------------------------------------
    let minimal = minimal_tests(&device, &queue);
    let minimal_ok = minimal
        .get("all_ok")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    phase.insert("minimal_readback".into(), minimal);

    if args.skip_dag {
        phase.insert("minimal_ok".into(), json!(minimal_ok));
        phase.insert("outcome".into(), json!("minimal_only"));
        return Value::Object(phase);
    }

    if args.cpu_selected_fallback {
        // Fallback capability path only (does NOT run the GPU hierarchy culler / GPU work-item
        // produce). Used in its own invocation because a failed culler shader invalidates the
        // device.
        phase.insert("minimal_ok".into(), json!(minimal_ok));
        let fallback = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_cpu_selected_dag(&device, &queue, args)
        })) {
            Ok(v) => v,
            Err(payload) => {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "panic with non-string payload".to_string()
                };
                eprintln!("[probe-panic] run_cpu_selected_dag panicked: {msg}");
                json!({"ok": false, "error": format!("panicked: {msg}")})
            }
        };
        let fallback_ok = fallback.get("ok").and_then(Value::as_bool).unwrap_or(false);
        phase.insert("dag_cpu_selected_fallback".into(), fallback);
        phase.insert("cpu_selected_fallback_ok".into(), json!(fallback_ok));
        phase.insert(
            "outcome".into(),
            json!(if minimal_ok && fallback_ok {
                "cpu_selected_fallback_passed"
            } else {
                "cpu_selected_fallback_failed"
            }),
        );
        return Value::Object(phase);
    }

    // ---- Tessera GPU-driven DAG view ----------------------------------------------------
    // A backend can leave the wgpu device invalid after an earlier backend-level error;
    // record that as a failed probe instead of aborting the whole receipt.
    let dag = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_dag_view(&device, &queue, args)
    })) {
        Ok(v) => v,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "panic with non-string payload".to_string()
            };
            eprintln!("[probe-panic] run_dag_view panicked: {msg}");
            json!({"ok": false, "error": format!("panicked: {msg}")})
        }
    };
    let dag_ok = dag.get("ok").and_then(Value::as_bool).unwrap_or(false);
    phase.insert("dag_gpu_driven".into(), dag);
    phase.insert("minimal_ok".into(), json!(minimal_ok));
    phase.insert("dag_ok".into(), json!(dag_ok));
    phase.insert(
        "outcome".into(),
        json!(if minimal_ok && dag_ok {
            "passed"
        } else if !minimal_ok {
            "minimal_readback_failed"
        } else {
            "dag_gpu_driven_failed"
        }),
    );
    Value::Object(phase)
}

fn env_json() -> Value {
    let mut env = Map::new();
    for key in [
        "VK_DRIVER_FILES",
        "VK_ICD_FILENAMES",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "WGPU_BACKEND",
        "WGPU_ADAPTER_NAME",
    ] {
        env.insert(key.into(), json!(std::env::var(key).ok()));
    }
    Value::Object(env)
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = match Args::parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(2);
        }
    };
    init_logging();
    fs::create_dir_all(&args.out)?;

    let enabled = wgpu::Instance::enabled_backend_features();
    let names: Vec<&str> = if args.backend == "all" {
        vec!["metal", "vulkan", "gl"]
    } else {
        vec![match args.backend.as_str() {
            "metal" => "metal",
            "vulkan" => "vulkan",
            "gl" => "gl",
            _ => unreachable!(),
        }]
    };

    let started = Instant::now();
    let mut phases = Vec::new();
    for name in &names {
        eprintln!("== probe backend: {name}");
        phases.push(probe_backend(name, &args));
    }
    let elapsed = started.elapsed().as_secs_f64();

    let mut receipt = Map::new();
    receipt.insert(
        "schema".into(),
        json!("foreplay.tessera_second_backend_probe.v1"),
    );
    receipt.insert("created_utc".into(), json!(unix_utc()));
    receipt.insert("label".into(), json!(args.label));
    receipt.insert("wgpu_version".into(), json!(WGPU_VERSION));
    receipt.insert(
        "compile_time_backend_features".into(),
        json!(format!("{enabled:?}")),
    );
    receipt.insert("compile_time_has_metal".into(), json!(enabled.contains(wgpu::Backends::METAL)));
    receipt.insert("compile_time_has_vulkan".into(), json!(enabled.contains(wgpu::Backends::VULKAN)));
    receipt.insert("compile_time_has_gl".into(), json!(enabled.contains(wgpu::Backends::GL)));
    receipt.insert("environment".into(), env_json());
    receipt.insert(
        "args".into(),
        json!({
            "backend": args.backend,
            "stacks": args.stacks,
            "slices": args.slices,
            "width": args.width,
            "height": args.height,
            "warmup": args.warmup,
            "skip_dag": args.skip_dag,
            "cpu_selected_fallback": args.cpu_selected_fallback,
        }),
    );
    receipt.insert("elapsed_ms".into(), json!(elapsed * 1000.0));
    receipt.insert("phases".into(), Value::Array(phases));

    let receipt_path = args.out.join("receipt.json");
    fs::write(&receipt_path, serde_json::to_vec_pretty(&Value::Object(receipt))?)?;

    // receipt.sha256 in the repo's sha256sum-compatible format
    let bytes = fs::read(&receipt_path)?;
    let digest = sha256_hex(&bytes);
    fs::write(args.out.join("receipt.sha256"), format!("{digest}  receipt.json\n"))?;
    eprintln!("wrote {}", receipt_path.display());
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tessera-second-backend-probe: {e}");
        std::process::exit(1);
    }
}
