// SPDX-License-Identifier: MPL-2.0
//! Tessera G3p hardware `RenderPass` consumer proof for the mode-2 `hw_cluster_queue`.
//!
//! `cs_compressed_sw_raster` routes a whole cluster to `hw_cluster_queue` when any triangle
//! crosses the near plane / clip `z < 0` or exceeds `SwRasterConfig::max_sw_raster_extent_px`.
//! G3j added a compute fallback (`cs_compressed_hw_queue_fallback`) that ray-tests pixels.
//! This slice adds the real graphics consumer:
//!
//!   * `nanite_compressed_visbuf::HwQueueConsumerMode::RenderPass` — one `RenderPass` per frame
//!     with **zero vertex buffers**: `vs_compressed_hw_cluster` pulls the cluster vertex from
//!     `packed_vertex_words` / `packed_index_words` using `@builtin(vertex_index)` and
//!     `@builtin(instance_index)` (instance = `routing_buf.hw_cluster_queue[slot]`), and the draw
//!     is `draw_indirect` from the GPU-built `GpuSwRoutingHeader::hw_indirect_args`
//!     (`[max_cluster_tris*3, hw_active, 0, 0]`).
//!   * three `R32Uint` color attachments (`depth_bits`, `payload`, `work_item`) + a
//!     `Depth32Float` depth attachment (reverse-Z, `Greater`); hardware clipping, hardware
//!     top-left coverage and hardware depth test replace the per-pixel ray/triangle test.
//!   * `cs_compressed_hw_render_pass_merge` folds the attachments into the shared
//!     depth/payload/work-item storage buffers so the existing shade pass and every downstream
//!     readback are unchanged.
//!   * the G3j compute fallback stays selectable (`HwQueueConsumerMode::ComputeFallback`) and is
//!     the oracle in this proof.
//!
//! The synthetic scene is the G3j one: a large 2-triangle quad (extent > 64 px), a near-plane
//! crossing triangle (one vertex behind the camera), and a small SW quad. The proof compares:
//!
//!   1. RenderPass (`execute_with_hw_consumer(RenderPass)`) vs the G3j compute fallback
//!      (`execute`), and
//!   2. RenderPass vs an all-SW software-split control (same geometry clipped at the near plane
//!      and midpoint-subdivided until every cluster stays on the SW compute path).
//!
//! It also records: the wgpu-HAL pipeline creation deltas for enabling the RenderPass consumer,
//! the actual `draw_indirect` args/calls, adapter info, a wgpu Validation error-scope result,
//! and the steady-state GPU allocation delta over several `render()` calls (must be 0).
//!
//! Usage:
//!   CARGO_TARGET_DIR=/tmp/foreplay-tessera-hw-renderpass-target \
//!     cargo run --release -p foreplay-render --example tessera_hw_render_pass -- \
//!       --out docs/design/tessera-hw-render-pass-v1

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use bevy_math::{Mat4, Vec3, Vec4};
use foreplay_render::gpu_visbuf_3dgs_sr::{
    GpuVisBufInstance, GpuVisBufVertex, VISBUF_CLEAR_PAYLOAD, unpack_visbuf_payload,
};
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, PackedClusterPool,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuCompressedClusterWorkItem,
    HardwareCompressedVisBufPipeline, HardwareCompressedVisBufRenderer, HwQueueConsumerMode,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::{PerspectiveCamera3D, WgpuRenderDevice};

const USAGE: &str = "\
tessera_hw_render_pass — Tessera G3p: hardware RenderPass consumer for the mode-2 hw queue

USAGE:
    cargo run --release -p foreplay-render --example tessera_hw_render_pass -- --out <dir> \
        [--width <px>] [--height <px>] [--warmup-frames <n>] [--steady-frames <n>]

  --out <dir>            Output directory (created if missing). Required.
  --width <px>           Frame width; multiple of 64 for the persistent renderer (default 256)
  --height <px>          Frame height (default 192)
  --warmup-frames <n>    RenderPass frames before the steady-state HAL counter window (default 10)
  --steady-frames <n>    RenderPass frames inside the steady-state HAL counter window (default 3)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
    warmup_frames: u32,
    steady_frames: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut width = 256u32;
        let mut height = 192u32;
        let mut warmup_frames = 10u32;
        let mut steady_frames = 3u32;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--help" | "-h" => {
                    print!("{USAGE}");
                    std::process::exit(0);
                }
                "--out" => out = Some(PathBuf::from(args.next().ok_or("--out needs a path")?)),
                "--width" => {
                    width = args
                        .next()
                        .ok_or("--width needs a number")?
                        .parse()
                        .map_err(|_| "--width must be a positive integer")?;
                }
                "--height" => {
                    height = args
                        .next()
                        .ok_or("--height needs a number")?
                        .parse()
                        .map_err(|_| "--height must be a positive integer")?;
                }
                "--warmup-frames" => {
                    warmup_frames = args
                        .next()
                        .ok_or("--warmup-frames needs a number")?
                        .parse()
                        .map_err(|_| "--warmup-frames must be a non-negative integer")?;
                }
                "--steady-frames" => {
                    steady_frames = args
                        .next()
                        .ok_or("--steady-frames needs a number")?
                        .parse()
                        .map_err(|_| "--steady-frames must be a positive integer")?;
                }
                other => return Err(format!("unknown argument: {other}\n{USAGE}")),
            }
        }
        if width == 0 || height == 0 {
            return Err("--width and --height must be non-zero".into());
        }
        if width % 64 != 0 {
            return Err(
                "--width must be a multiple of 64 (persistent renderer row alignment)".into(),
            );
        }
        if steady_frames == 0 {
            return Err("--steady-frames must be at least 1".into());
        }
        Ok(Self {
            out: out.ok_or("--out <dir> is required")?,
            width,
            height,
            warmup_frames,
            steady_frames,
        })
    }
}

#[derive(Clone, Copy)]
struct Tri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
}

impl Tri {
    fn pts(&self) -> [Vec3; 3] {
        [self.a, self.b, self.c]
    }
}

fn quad(x0: f32, x1: f32, y0: f32, y1: f32, z: f32) -> Vec<Tri> {
    let p00 = Vec3::new(x0, y0, z);
    let p10 = Vec3::new(x1, y0, z);
    let p11 = Vec3::new(x1, y1, z);
    let p01 = Vec3::new(x0, y1, z);
    vec![
        Tri { a: p00, b: p10, c: p11 },
        Tri { a: p00, b: p11, c: p01 },
    ]
}

/// Build one `PackedClusterPool` cluster per chunk (<= 64 triangles, deduped vertices <= 192).
fn push_clusters(pool: &mut PackedClusterPool, tris: &[Tri]) -> Vec<usize> {
    let mut out = Vec::new();
    for chunk in tris.chunks(64) {
        let mut map: HashMap<[u32; 3], u8> = HashMap::new();
        let mut verts: Vec<GpuVisBufVertex> = Vec::new();
        let mut idx: Vec<[u8; 3]> = Vec::with_capacity(chunk.len());
        for t in chunk {
            let mut ids = [0u8; 3];
            for (i, p) in t.pts().iter().enumerate() {
                let key = [p.x.to_bits(), p.y.to_bits(), p.z.to_bits()];
                let id = if let Some(&id) = map.get(&key) {
                    id
                } else {
                    let id = verts.len() as u8;
                    verts.push(GpuVisBufVertex::new(
                        p.to_array(),
                        [0.0, 0.0, 1.0],
                        [0.5, 0.5],
                    ));
                    map.insert(key, id);
                    id
                };
                ids[i] = id;
            }
            idx.push(ids);
        }
        let cluster = pool
            .push_cluster(
                &verts,
                &idx,
                ClusterEncodeOptions {
                    profile: ClusterVertexProfile::Full12B,
                    global_grid_snap: None,
                },
            )
            .expect("synthetic cluster must encode");
        out.push(cluster);
    }
    out
}

fn work_items_for_clusters(clusters: &[usize]) -> Vec<GpuCompressedClusterWorkItem> {
    clusters
        .iter()
        .map(|&c| GpuCompressedClusterWorkItem::new(0, c as u32))
        .collect()
}

#[derive(Clone, Copy)]
struct Vec2Screen {
    x: f32,
    y: f32,
}

fn project_screen(p: Vec3, vp: &Mat4, w: f32, h: f32) -> Vec2Screen {
    let clip = *vp * Vec4::new(p.x, p.y, p.z, 1.0);
    let inv_w = 1.0 / clip.w.max(1e-20);
    Vec2Screen {
        x: (clip.x * inv_w * 0.5 + 0.5) * w,
        y: (0.5 - clip.y * inv_w * 0.5) * h,
    }
}

fn tri_screen_extent(t: &Tri, vp: &Mat4, w: f32, h: f32) -> f32 {
    let s = [
        project_screen(t.a, vp, w, h),
        project_screen(t.b, vp, w, h),
        project_screen(t.c, vp, w, h),
    ];
    let min_x = s[0].x.min(s[1].x).min(s[2].x);
    let max_x = s[0].x.max(s[1].x).max(s[2].x);
    let min_y = s[0].y.min(s[1].y).min(s[2].y);
    let max_y = s[0].y.max(s[1].y).max(s[2].y);
    (max_x - min_x).max(max_y - min_y)
}

/// Clip a world triangle against clip-space w >= eps, z >= 0 and z <= w, then midpoint-subdivide
/// the resulting world triangles until each stays below the SW screen-extent threshold.
fn clip_and_subdivide(
    t: &Tri,
    vp: &Mat4,
    near_eps: f32,
    w: f32,
    h: f32,
    max_extent: f32,
) -> Vec<Tri> {
    #[derive(Clone, Copy)]
    struct Cv {
        clip: Vec4,
        world: Vec3,
    }
    fn dist(v: &Cv, plane: usize, near_eps: f32) -> f32 {
        match plane {
            0 => v.clip.w - near_eps,
            1 => v.clip.z,
            _ => v.clip.w - v.clip.z,
        }
    }
    let mut poly: Vec<Cv> = t
        .pts()
        .iter()
        .map(|p| Cv {
            clip: *vp * Vec4::new(p.x, p.y, p.z, 1.0),
            world: *p,
        })
        .collect();
    for plane in 0..3usize {
        let mut next = Vec::new();
        for i in 0..poly.len() {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            let da = dist(&a, plane, near_eps);
            let db = dist(&b, plane, near_eps);
            if da >= 0.0 {
                next.push(a);
            }
            if (da >= 0.0) != (db >= 0.0) {
                let tt = da / (da - db);
                next.push(Cv {
                    clip: a.clip.lerp(b.clip, tt),
                    world: a.world.lerp(b.world, tt),
                });
            }
        }
        poly = next;
    }
    if poly.len() < 3 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut stack: Vec<(Tri, u32)> = Vec::new();
    for i in 1..poly.len() - 1 {
        stack.push((
            Tri {
                a: poly[0].world,
                b: poly[i].world,
                c: poly[i + 1].world,
            },
            0,
        ));
    }
    while let Some((tri, depth)) = stack.pop() {
        if tri_screen_extent(&tri, vp, w, h) > max_extent && depth < 16 {
            let s = [
                project_screen(tri.a, vp, w, h),
                project_screen(tri.b, vp, w, h),
                project_screen(tri.c, vp, w, h),
            ];
            let len = |i: usize, j: usize| {
                ((s[i].x - s[j].x).powi(2) + (s[i].y - s[j].y).powi(2)).sqrt()
            };
            let l0 = len(0, 1);
            let l1 = len(1, 2);
            let l2 = len(2, 0);
            let (i, j, k) = if l0 >= l1 && l0 >= l2 {
                (0, 1, 2)
            } else if l1 >= l2 {
                (1, 2, 0)
            } else {
                (2, 0, 1)
            };
            let p = tri.pts();
            let m = (p[i] + p[j]) * 0.5;
            stack.push((
                Tri {
                    a: p[i],
                    b: m,
                    c: p[k],
                },
                depth + 1,
            ));
            stack.push((
                Tri {
                    a: m,
                    b: p[j],
                    c: p[k],
                },
                depth + 1,
            ));
        } else {
            out.push(tri);
        }
    }
    out
}

/// Snapshot of the live wgpu-HAL object counters (`wgpu` `counters` feature, enabled for
/// examples/tests by the `[dev-dependencies]` entry in `crates/foreplay-render/Cargo.toml`).
#[derive(Clone, Copy, Debug, Default)]
struct HalCounters {
    buffers: isize,
    textures: isize,
    texture_views: isize,
    bind_groups: isize,
    bind_group_layouts: isize,
    render_pipelines: isize,
    compute_pipelines: isize,
    pipeline_layouts: isize,
    shader_modules: isize,
    command_encoders: isize,
    memory_allocations: isize,
    buffer_memory: isize,
    texture_memory: isize,
}

fn snapshot_hal(device: &wgpu::Device) -> HalCounters {
    let hal = device.get_internal_counters().hal;
    HalCounters {
        buffers: hal.buffers.read(),
        textures: hal.textures.read(),
        texture_views: hal.texture_views.read(),
        bind_groups: hal.bind_groups.read(),
        bind_group_layouts: hal.bind_group_layouts.read(),
        render_pipelines: hal.render_pipelines.read(),
        compute_pipelines: hal.compute_pipelines.read(),
        pipeline_layouts: hal.pipeline_layouts.read(),
        shader_modules: hal.shader_modules.read(),
        command_encoders: hal.command_encoders.read(),
        memory_allocations: hal.memory_allocations.read(),
        buffer_memory: hal.buffer_memory.read(),
        texture_memory: hal.texture_memory.read(),
    }
}

impl HalCounters {
    fn delta(self, before: HalCounters) -> HalCounters {
        HalCounters {
            buffers: self.buffers - before.buffers,
            textures: self.textures - before.textures,
            texture_views: self.texture_views - before.texture_views,
            bind_groups: self.bind_groups - before.bind_groups,
            bind_group_layouts: self.bind_group_layouts - before.bind_group_layouts,
            render_pipelines: self.render_pipelines - before.render_pipelines,
            compute_pipelines: self.compute_pipelines - before.compute_pipelines,
            pipeline_layouts: self.pipeline_layouts - before.pipeline_layouts,
            shader_modules: self.shader_modules - before.shader_modules,
            command_encoders: self.command_encoders - before.command_encoders,
            memory_allocations: self.memory_allocations - before.memory_allocations,
            buffer_memory: self.buffer_memory - before.buffer_memory,
            texture_memory: self.texture_memory - before.texture_memory,
        }
    }

    fn as_json(self, indent: &str) -> String {
        format!(
            "{{\n{indent}  \"buffers\": {},\n{indent}  \"textures\": {},\n{indent}  \"texture_views\": {},\n{indent}  \"bind_groups\": {},\n{indent}  \"bind_group_layouts\": {},\n{indent}  \"render_pipelines\": {},\n{indent}  \"compute_pipelines\": {},\n{indent}  \"pipeline_layouts\": {},\n{indent}  \"shader_modules\": {},\n{indent}  \"command_encoders\": {},\n{indent}  \"memory_allocations\": {},\n{indent}  \"buffer_memory\": {},\n{indent}  \"texture_memory\": {}\n{indent}}}",
            self.buffers,
            self.textures,
            self.texture_views,
            self.bind_groups,
            self.bind_group_layouts,
            self.render_pipelines,
            self.compute_pipelines,
            self.pipeline_layouts,
            self.shader_modules,
            self.command_encoders,
            self.memory_allocations,
            self.buffer_memory,
            self.texture_memory,
        )
    }

    fn gpu_resource_delta_sum(self) -> isize {
        self.buffers
            + self.textures
            + self.texture_views
            + self.bind_groups
            + self.bind_group_layouts
            + self.render_pipelines
            + self.compute_pipelines
            + self.pipeline_layouts
            + self.shader_modules
            + self.memory_allocations
    }
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

#[derive(Clone, Debug, Default)]
struct FrameDiff {
    both: usize,
    only_a: usize,
    only_b: usize,
    iou: f64,
    depth_abs_mean: f64,
    depth_abs_max: f32,
    depth_exact: usize,
    payload_equal: usize,
    payload_differ: usize,
    work_item_equal: usize,
    work_item_differ: usize,
    color_mean_abs: f64,
    color_max: u32,
    color_exact: usize,
    color_pixels: usize,
}

/// Compare frame `a` (subject) against frame `b` (control): covered mask, reverse-Z depth,
/// VisBuffer payload, work-item index and the resolved sRGB colour.
fn compare_frames(a: &CompressedVisBufFrameOutput, b: &CompressedVisBufFrameOutput) -> FrameDiff {
    let mut d = FrameDiff::default();
    let mut depth_sum = 0.0f64;
    let mut color_sum = 0u64;
    for i in 0..a.depth_bits.len() {
        let a_cov = a.depth_bits[i] != 0;
        let b_cov = b.depth_bits[i] != 0;
        match (a_cov, b_cov) {
            (true, true) => {
                d.both += 1;
                if a.payloads[i] == b.payloads[i] {
                    d.payload_equal += 1;
                } else {
                    d.payload_differ += 1;
                }
                if a.work_item_indices[i] == b.work_item_indices[i] {
                    d.work_item_equal += 1;
                } else {
                    d.work_item_differ += 1;
                }
                let da = f32::from_bits(a.depth_bits[i]);
                let db = f32::from_bits(b.depth_bits[i]);
                let dd = (da - db).abs();
                depth_sum += dd as f64;
                d.depth_abs_max = d.depth_abs_max.max(dd);
                if dd == 0.0 {
                    d.depth_exact += 1;
                }
                let pa = a.rgba8[i].to_le_bytes();
                let pb = b.rgba8[i].to_le_bytes();
                let mut pd = 0u32;
                for c in 0..4 {
                    let cd = pa[c].abs_diff(pb[c]) as u32;
                    color_sum += cd as u64;
                    pd = pd.max(cd);
                }
                d.color_max = d.color_max.max(pd);
                d.color_pixels += 1;
                if pa == pb {
                    d.color_exact += 1;
                }
            }
            (true, false) => d.only_a += 1,
            (false, true) => d.only_b += 1,
            _ => {}
        }
    }
    let union = d.both + d.only_a + d.only_b;
    d.iou = d.both as f64 / union.max(1) as f64;
    d.depth_abs_mean = if d.both > 0 {
        depth_sum / d.both as f64
    } else {
        0.0
    };
    d.color_mean_abs = if d.color_pixels > 0 {
        color_sum as f64 / (d.color_pixels * 4) as f64
    } else {
        0.0
    };
    d
}

fn write_diff_json(r: &mut String, name: &str, d: &FrameDiff, comma: bool) {
    let _ = writeln!(r, "  \"{name}\": {{");
    let _ = writeln!(r, "    \"both\": {}, \"only_subject\": {}, \"only_control\": {},", d.both, d.only_a, d.only_b);
    let _ = writeln!(r, "    \"mask_iou\": {:.8},", d.iou);
    let _ = writeln!(r, "    \"depth_abs_mean\": {:.9}, \"depth_abs_max\": {:.9}, \"depth_exact_pixels\": {},", d.depth_abs_mean, d.depth_abs_max, d.depth_exact);
    let _ = writeln!(r, "    \"payload_equal\": {}, \"payload_differ\": {},", d.payload_equal, d.payload_differ);
    let _ = writeln!(r, "    \"work_item_equal\": {}, \"work_item_differ\": {},", d.work_item_equal, d.work_item_differ);
    let _ = writeln!(r, "    \"color_abs_mean_per_channel\": {:.6}, \"color_max_channel_diff\": {}, \"color_exact_pixels\": {}, \"color_pixels_compared\": {}", d.color_mean_abs, d.color_max, d.color_exact, d.color_pixels);
    let _ = writeln!(r, "  }}{}", if comma { "," } else { "" });
}

fn frame_equal(a: &CompressedVisBufFrameOutput, b: &CompressedVisBufFrameOutput) -> bool {
    a.rgba8 == b.rgba8
        && a.depth_bits == b.depth_bits
        && a.payloads == b.payloads
        && a.work_item_indices == b.work_item_indices
        && a.hw_cluster_queue == b.hw_cluster_queue
        && a.hw_indirect_args == b.hw_indirect_args
        && a.hw_queue_counters == b.hw_queue_counters
        && a.hw_fallback_dispatch == b.hw_fallback_dispatch
        && a.hw_consumer == b.hw_consumer
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse().map_err(|e| -> Box<dyn Error> { e.into() })?;
    fs::create_dir_all(&args.out)?;
    let width = args.width;
    let height = args.height;
    let total_pixels = (width as usize) * (height as usize);

    let gpu = WgpuRenderDevice::new_or_fallback();
    let adapter = gpu.adapter().ok_or("no wgpu adapter available")?;
    let adapter_info = adapter.get_info();
    if adapter_info.device_type == wgpu::DeviceType::Cpu {
        return Err("adapter is DeviceType::Cpu; proof requires a hardware adapter".into());
    }
    let adapter_name = adapter_info.name.clone();
    let device = gpu.device().ok_or("no live wgpu device available")?;
    let queue = gpu.queue().ok_or("no live wgpu queue available")?;
    println!(
        "adapter: {} backend={:?} type={:?}",
        adapter_name, adapter_info.backend, adapter_info.device_type
    );

    // --- Camera / shading (same camera as the G3j proof) ---
    let eye = Vec3::new(0.0, 0.0, 4.0);
    let mut cam = PerspectiveCamera3D::new(eye, 55.0, width as f32 / height as f32);
    cam.near = 1.0;
    cam.far = 100.0;
    cam.look_at(Vec3::ZERO, Vec3::Y);
    let view_proj = cam.view_projection_matrix();
    let raster_cfg = SwRasterConfig {
        near_eps: cam.near,
        ..SwRasterConfig::default()
    };
    let shade_cfg = CompressedVisBufShadeConfig {
        camera_pos: eye,
        exposure: 1.15,
        sun_dir: Vec3::new(0.35, 0.28, -0.89).normalize(),
        sun_color: Vec3::new(1.0, 0.82, 0.62),
        sun_intensity: 4.5,
        haze_density: 0.0045,
        sky_zenith: Vec3::new(0.08, 0.22, 0.56),
        sky_horizon: Vec3::new(0.68, 0.48, 0.36),
        time_sec: 0.0,
    };
    let instances = vec![GpuVisBufInstance {
        albedo_roughness: [0.55, 0.5, 0.42, 0.75],
        ..GpuVisBufInstance::default()
    }];

    // --- Synthetic mode-2 scene (identical to the G3j proof) ---
    let large_tris = quad(-4.0, 0.0, -3.0, 3.0, -1.0);
    let near_tris = vec![Tri {
        a: Vec3::new(0.05, -1.5, 2.0),
        b: Vec3::new(2.6, -1.5, 2.0),
        c: Vec3::new(1.3, 1.5, 4.6),
    }];
    let small_tris = quad(0.7, 1.5, -1.1, -0.3, -1.0);

    let mut pool = PackedClusterPool::new();
    let large_clusters = push_clusters(&mut pool, &large_tris);
    let small_clusters = push_clusters(&mut pool, &small_tris);
    let near_clusters = push_clusters(&mut pool, &near_tris);
    let mut work_items = Vec::new();
    work_items.extend(work_items_for_clusters(&large_clusters));
    work_items.extend(work_items_for_clusters(&small_clusters));
    work_items.extend(work_items_for_clusters(&near_clusters));
    println!(
        "work items: {} (large={} small={} near={})",
        work_items.len(),
        large_clusters.len(),
        small_clusters.len(),
        near_clusters.len()
    );

    let pipeline = HardwareCompressedVisBufPipeline::new(device);

    // --- One-shot frames: G3j compute fallback + G3p RenderPass ---
    let fallback = pipeline.execute(
        device,
        queue,
        width,
        height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        &pool,
        &work_items,
        &instances,
        &[],
    )?;
    let render_pass = pipeline.execute_with_hw_consumer(
        device,
        queue,
        width,
        height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        &pool,
        &work_items,
        &instances,
        &[],
        HwQueueConsumerMode::RenderPass,
    )?;
    println!(
        "routing {:?}\n  fallback queue={:?} args={:?} dispatch={:?} counters={:?}\n  render pass queue={:?} args={:?} dispatch={:?} counters={:?}",
        render_pass.routing_counters,
        fallback.hw_cluster_queue,
        fallback.hw_indirect_args,
        fallback.hw_fallback_dispatch,
        fallback.hw_queue_counters,
        render_pass.hw_cluster_queue,
        render_pass.hw_indirect_args,
        render_pass.hw_fallback_dispatch,
        render_pass.hw_queue_counters,
    );
    if render_pass.hw_consumer != HwQueueConsumerMode::RenderPass
        || fallback.hw_consumer != HwQueueConsumerMode::ComputeFallback
    {
        return Err("hw_consumer mode tag mismatch".into());
    }
    if render_pass.routing_counters.hw_clusters_count == 0
        || render_pass.hw_cluster_queue.is_empty()
    {
        return Err("synthetic scene did not route any cluster to hw_cluster_queue".into());
    }
    if render_pass.routing_counters != fallback.routing_counters
        || render_pass.hw_cluster_queue != fallback.hw_cluster_queue
        || render_pass.hw_indirect_args != fallback.hw_indirect_args
    {
        return Err("RenderPass and compute fallback disagree on routing/queue/indirect args".into());
    }
    if render_pass.hw_queue_counters.pixels_written == 0 {
        return Err("RenderPass consumer produced zero covered pixels".into());
    }
    if render_pass.hw_queue_counters.clusters_consumed as usize
        != render_pass.hw_cluster_queue.len()
        || render_pass.hw_queue_counters.triangles_considered
            != render_pass.routing_counters.hw_triangles_count
    {
        return Err("RenderPass consumer did not consume every queued cluster/triangle".into());
    }
    for &i in &render_pass.hw_cluster_queue {
        if !render_pass.work_item_indices.contains(&i) {
            return Err(format!("queued work item {i} owns no pixel").into());
        }
    }
    let mut hw_pixels = 0usize;
    let mut hw_invalid_payload = 0usize;
    let mut hw_bad_index = 0usize;
    for i in 0..total_pixels {
        if render_pass.depth_bits[i] == 0 {
            continue;
        }
        let wi = render_pass.work_item_indices[i];
        if render_pass.hw_cluster_queue.contains(&wi) {
            hw_pixels += 1;
            if render_pass.payloads[i] == VISBUF_CLEAR_PAYLOAD {
                hw_invalid_payload += 1;
            }
            let (inst, slot, _prim) = unpack_visbuf_payload(render_pass.payloads[i]);
            if inst != 0 || (slot >> 1) as u32 != wi {
                hw_bad_index += 1;
            }
        }
    }
    if hw_pixels != render_pass.hw_queue_counters.pixels_written as usize {
        return Err(format!(
            "RenderPass hw pixels {hw_pixels} != pixels_written {}",
            render_pass.hw_queue_counters.pixels_written
        )
        .into());
    }
    if hw_invalid_payload != 0 || hw_bad_index != 0 {
        return Err("RenderPass pixels have invalid payload/work-item provenance".into());
    }

    // --- Persistent renderer: compute fallback first, then enable the RenderPass consumer,
    //     measure creation deltas + steady-state allocations, verify against one-shot. ---
    let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let hal_before_build = snapshot_hal(device);
    let mut renderer =
        HardwareCompressedVisBufRenderer::new(device, width, height, &pool, &work_items, &instances)?;
    let hal_after_build = snapshot_hal(device);
    let compute_renderer_build_delta = hal_after_build.delta(hal_before_build);

    renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &[]);
    let persistent_fallback = renderer.read_back_frame(device, queue)?;
    let dispatch_fallback = renderer.dispatch_counts();

    let hal_before_enable = snapshot_hal(device);
    renderer.enable_hw_render_pass(device);
    let hal_after_enable = snapshot_hal(device);
    let render_pass_build_delta = hal_after_enable.delta(hal_before_enable);
    let dispatch_render_pass = renderer.dispatch_counts();

    for _ in 0..args.warmup_frames {
        renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &[]);
    }
    // Let any lazy driver-side / staging-belt allocation settle before the counter window.
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let hal_before_steady = snapshot_hal(device);
    let t_steady = Instant::now();
    for _ in 0..args.steady_frames {
        renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &[]);
    }
    let steady_ms = t_steady.elapsed().as_secs_f64() * 1000.0 / f64::from(args.steady_frames);
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let hal_after_steady = snapshot_hal(device);
    let steady_delta = hal_after_steady.delta(hal_before_steady);
    let persistent_render_pass = renderer.read_back_frame(device, queue)?;
    device.poll(wgpu::PollType::wait_indefinitely())?;
    let validation_error = pollster::block_on(validation_scope.pop());

    let persistent_fallback_equal = frame_equal(&persistent_fallback, &fallback);
    let persistent_render_pass_equal = frame_equal(&persistent_render_pass, &render_pass);
    if !persistent_fallback_equal {
        return Err("persistent compute-fallback renderer differs from execute()".into());
    }
    if !persistent_render_pass_equal {
        return Err("persistent RenderPass renderer differs from execute_with_hw_consumer()".into());
    }
    if steady_delta.gpu_resource_delta_sum() != 0 {
        return Err(format!(
            "steady-state render() allocated GPU resources: {}",
            steady_delta.as_json("")
        )
        .into());
    }
    if let Some(err) = &validation_error {
        return Err(format!("wgpu validation error in RenderPass proof scope: {err}").into());
    }
    if !dispatch_render_pass.hw_render_pass_indirect
        || dispatch_render_pass.hw_render_pass_draw_indirect_calls != 1
        || dispatch_render_pass.hw_fallback_indirect
        || !dispatch_fallback.hw_fallback_indirect
        || dispatch_fallback.hw_render_pass_indirect
    {
        return Err("dispatch_counts do not reflect the selected mode-2 consumer".into());
    }

    // --- Software-split control (identical construction to the G3j proof): near-clip and
    //     midpoint-subdivide in world space until every triangle stays on the SW path. ---
    let split_extent = raster_cfg.clamped_max_extent_px() * 0.35;
    let mut split_pool = PackedClusterPool::new();
    let mut split_work_items = Vec::new();
    let split_small = push_clusters(&mut split_pool, &small_tris);
    split_work_items.extend(work_items_for_clusters(&split_small));
    let mut split_large = Vec::new();
    let nx = 16;
    let ny = 12;
    for j in 0..ny {
        for i in 0..nx {
            let x0 = -4.0 + 4.0 * i as f32 / nx as f32;
            let x1 = -4.0 + 4.0 * (i + 1) as f32 / nx as f32;
            let y0 = -3.0 + 6.0 * j as f32 / ny as f32;
            let y1 = -3.0 + 6.0 * (j + 1) as f32 / ny as f32;
            split_large.extend(quad(x0, x1, y0, y1, -1.0));
        }
    }
    for t in &near_tris {
        split_large.extend(clip_and_subdivide(
            t,
            &view_proj,
            raster_cfg.near_eps,
            width as f32,
            height as f32,
            split_extent,
        ));
    }
    let split_large_clusters = push_clusters(&mut split_pool, &split_large);
    split_work_items.extend(work_items_for_clusters(&split_large_clusters));
    let split_raster_cfg = SwRasterConfig {
        near_eps: 1.0e-6,
        ..raster_cfg
    };
    let split = pipeline.execute(
        device,
        queue,
        width,
        height,
        view_proj,
        &split_raster_cfg,
        &shade_cfg,
        &split_pool,
        &split_work_items,
        &instances,
        &[],
    )?;
    if split.routing_counters.hw_clusters_count != 0 || !split.hw_cluster_queue.is_empty() {
        return Err(format!(
            "software-split control still routed {} clusters to the HW queue",
            split.routing_counters.hw_clusters_count
        )
        .into());
    }

    // --- Comparisons ---
    let rp_vs_fallback = compare_frames(&render_pass, &fallback);
    let rp_vs_split = compare_frames(&render_pass, &split);
    let fallback_vs_split = compare_frames(&fallback, &split);
    println!(
        "RenderPass vs compute fallback: both={} only_rp={} only_fb={} IoU={:.6} depth_mean={:.3e} depth_max={:.3e} payload_eq={}/{} wi_diff={}",
        rp_vs_fallback.both,
        rp_vs_fallback.only_a,
        rp_vs_fallback.only_b,
        rp_vs_fallback.iou,
        rp_vs_fallback.depth_abs_mean,
        rp_vs_fallback.depth_abs_max,
        rp_vs_fallback.payload_equal,
        rp_vs_fallback.both,
        rp_vs_fallback.work_item_differ
    );
    println!(
        "RenderPass vs software-split: both={} only_rp={} only_split={} IoU={:.6} depth_mean={:.3e} depth_max={:.3e} color_mean={:.3e} exact_px={}/{}",
        rp_vs_split.both,
        rp_vs_split.only_a,
        rp_vs_split.only_b,
        rp_vs_split.iou,
        rp_vs_split.depth_abs_mean,
        rp_vs_split.depth_abs_max,
        rp_vs_split.color_mean_abs,
        rp_vs_split.color_exact,
        rp_vs_split.color_pixels
    );
    println!(
        "compute fallback vs software-split: both={} only_fb={} only_split={} IoU={:.6} depth_mean={:.3e}",
        fallback_vs_split.both,
        fallback_vs_split.only_a,
        fallback_vs_split.only_b,
        fallback_vs_split.iou,
        fallback_vs_split.depth_abs_mean
    );
    if rp_vs_fallback.iou < 0.999 || rp_vs_fallback.payload_differ != 0 || rp_vs_fallback.work_item_differ != 0 {
        return Err("RenderPass vs compute fallback mask/payload/work-item divergence too large".into());
    }
    if rp_vs_split.iou < 0.999 {
        return Err(format!("RenderPass vs software-split IoU {:.6} too low", rp_vs_split.iou).into());
    }

    // --- PNGs ---
    let save_png = |name: &str, rgba: &[u32]| -> Result<(), Box<dyn Error>> {
        let bytes: Vec<u8> = rgba.iter().flat_map(|p| p.to_le_bytes()).collect();
        image::RgbaImage::from_raw(width, height, bytes)
            .ok_or("could not build RGBA image")?
            .save(args.out.join(name))?;
        Ok(())
    };
    save_png("render_pass_frame.png", &render_pass.rgba8)?;
    save_png("compute_fallback_frame.png", &fallback.rgba8)?;
    save_png("software_split_control.png", &split.rgba8)?;
    let save_diff = |name: &str, a: &CompressedVisBufFrameOutput, b: &CompressedVisBufFrameOutput| -> Result<(), Box<dyn Error>> {
        let mut bytes = vec![0u8; total_pixels * 4];
        for i in 0..total_pixels {
            let (r, g, bl) = match (a.depth_bits[i] != 0, b.depth_bits[i] != 0) {
                (true, true) => (128u8, 128u8, 128u8),
                (true, false) => (220, 48, 48),
                (false, true) => (48, 80, 220),
                (false, false) => (0, 0, 0),
            };
            bytes[i * 4] = r;
            bytes[i * 4 + 1] = g;
            bytes[i * 4 + 2] = bl;
            bytes[i * 4 + 3] = 255;
        }
        image::RgbaImage::from_raw(width, height, bytes)
            .ok_or("could not build coverage diff")?
            .save(args.out.join(name))?;
        Ok(())
    };
    save_diff("coverage_diff_render_pass_vs_software_split.png", &render_pass, &split)?;
    save_diff("coverage_diff_render_pass_vs_compute_fallback.png", &render_pass, &fallback)?;

    // --- Receipt ---
    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-hw-render-pass-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-22\",");
    let _ = writeln!(r, "  \"command\": \"CARGO_TARGET_DIR=/tmp/foreplay-tessera-hw-renderpass-target cargo run --release -p foreplay-render --example tessera_hw_render_pass -- --out <dir> --width {} --height {} --warmup-frames {} --steady-frames {}\",", width, height, args.warmup_frames, args.steady_frames);
    let _ = writeln!(r, "  \"adapter\": {{ \"name\": \"{}\", \"backend\": \"{:?}\", \"device_type\": \"{:?}\", \"is_hardware_accelerated_report\": {} }},",
        json_escape(&adapter_name), adapter_info.backend, adapter_info.device_type, gpu.is_hardware_accelerated());
    let _ = writeln!(r, "  \"workload\": {{");
    let _ = writeln!(r, "    \"kind\": \"synthetic mode-2 scene: large 2-triangle quad (extent > 64 px), near-plane-crossing triangle (one vertex behind camera), small off-centre SW quad\",");
    let _ = writeln!(r, "    \"width\": {width}, \"height\": {height}, \"total_pixels\": {total_pixels},");
    let _ = writeln!(r, "    \"work_items\": {}, \"large_clusters\": {}, \"small_clusters\": {}, \"near_clusters\": {}, \"triangles_in_source\": 5,",
        work_items.len(), large_clusters.len(), small_clusters.len(), near_clusters.len());
    let _ = writeln!(r, "    \"camera\": {{ \"position\": [{}, {}, {}], \"fov_y_deg\": 55.0, \"near\": {}, \"far\": {} }}",
        eye.x, eye.y, eye.z, cam.near, cam.far);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"routing\": {{");
    let _ = writeln!(r, "    \"sw_clusters_count\": {}, \"hw_clusters_count\": {},", render_pass.routing_counters.sw_clusters_count, render_pass.routing_counters.hw_clusters_count);
    let _ = writeln!(r, "    \"sw_triangles_count\": {}, \"hw_triangles_count\": {},", render_pass.routing_counters.sw_triangles_count, render_pass.routing_counters.hw_triangles_count);
    let _ = writeln!(r, "    \"sw_pixels_written\": {}, \"culled_triangles_count\": {},", render_pass.routing_counters.sw_pixels_written, render_pass.routing_counters.culled_triangles_count);
    let _ = writeln!(r, "    \"contested_pixels_count\": {}, \"hw_queue_overflow_count\": {}", render_pass.routing_counters.contested_pixels_count, render_pass.routing_counters.hw_queue_overflow_count);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"hw_queue\": {{");
    let _ = writeln!(r, "    \"hw_cluster_queue_len\": {},", render_pass.hw_cluster_queue.len());
    let _ = writeln!(r, "    \"hw_cluster_queue\": {:?},", render_pass.hw_cluster_queue);
    let _ = writeln!(r, "    \"hw_indirect_args\": [{}, {}, {}, {}],", render_pass.hw_indirect_args.vertex_count, render_pass.hw_indirect_args.instance_count, render_pass.hw_indirect_args.first_vertex, render_pass.hw_indirect_args.first_instance);
    let _ = writeln!(r, "    \"hw_indirect_args_meaning\": [\"vertex_count = max_cluster_tris * 3 (mode-2 vertex pulling range per instance)\", \"instance_count = min(hw_clusters_count, hw_queue_capacity)\", \"first_vertex\", \"first_instance\"],");
    let _ = writeln!(r, "    \"hw_render_pass_draw_indirect_calls_per_frame\": {},", dispatch_render_pass.hw_render_pass_draw_indirect_calls);
    let _ = writeln!(r, "    \"hw_render_pass_indirect\": {}, \"hw_fallback_indirect\": {},", dispatch_render_pass.hw_render_pass_indirect, dispatch_render_pass.hw_fallback_indirect);
    let _ = writeln!(r, "    \"hw_fallback_dispatch\": {:?},", render_pass.hw_fallback_dispatch);
    let _ = writeln!(r, "    \"render_pass_hw_queue_counters\": {{ \"clusters_consumed\": {}, \"triangles_considered\": {}, \"triangles_rasterized\": {}, \"pixels_written\": {}, \"pixel_contests\": {} }},",
        render_pass.hw_queue_counters.clusters_consumed, render_pass.hw_queue_counters.triangles_considered, render_pass.hw_queue_counters.triangles_rasterized, render_pass.hw_queue_counters.pixels_written, render_pass.hw_queue_counters.pixel_contests);
    let _ = writeln!(r, "    \"compute_fallback_hw_queue_counters\": {{ \"clusters_consumed\": {}, \"triangles_considered\": {}, \"triangles_rasterized\": {}, \"pixels_written\": {}, \"pixel_contests\": {} }},",
        fallback.hw_queue_counters.clusters_consumed, fallback.hw_queue_counters.triangles_considered, fallback.hw_queue_counters.triangles_rasterized, fallback.hw_queue_counters.pixels_written, fallback.hw_queue_counters.pixel_contests);
    let _ = writeln!(r, "    \"compute_fallback_dispatch\": {:?},", fallback.hw_fallback_dispatch);
    let _ = writeln!(r, "    \"dispatch_counts_render_pass\": {{ \"clear_workgroups\": {:?}, \"raster_workgroups\": {:?}, \"finalize_workgroups\": {:?}, \"shade_workgroups\": {:?}, \"hw_fallback_indirect\": {}, \"hw_render_pass_indirect\": {}, \"hw_render_pass_draw_indirect_calls\": {}, \"raster_indirect\": {}, \"composite_vertices\": {}, \"composite_instances\": {} }}",
        dispatch_render_pass.clear_workgroups, dispatch_render_pass.raster_workgroups, dispatch_render_pass.finalize_workgroups, dispatch_render_pass.shade_workgroups, dispatch_render_pass.hw_fallback_indirect, dispatch_render_pass.hw_render_pass_indirect, dispatch_render_pass.hw_render_pass_draw_indirect_calls, dispatch_render_pass.raster_indirect, dispatch_render_pass.composite_vertices, dispatch_render_pass.composite_instances);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"render_pass\": {{");
    let _ = writeln!(r, "    \"enabled_by\": \"HardwareCompressedVisBufRenderer::enable_hw_render_pass / HardwareCompressedVisBufPipeline::execute_with_hw_consumer(RenderPass)\",");
    let _ = writeln!(r, "    \"render_pass_label\": \"nanite_compressed_hw_render_pass\",");
    let _ = writeln!(r, "    \"vertex_entry\": \"vs_compressed_hw_cluster\", \"fragment_entry\": \"fs_compressed_hw_cluster\", \"merge_entry\": \"cs_compressed_hw_render_pass_merge\",");
    let _ = writeln!(r, "    \"vertex_buffers\": 0, \"vertex_pulling\": \"packed_vertex_words + packed_index_words + cluster_headers + work_items + instances storage bindings; @builtin(vertex_index) = tri_local*3+corner; @builtin(instance_index) = hw_cluster_queue slot\",");
    let _ = writeln!(r, "    \"draw\": \"pass.draw_indirect(&draw_indirect_buf, 0) from the 16-byte copy of GpuSwRoutingHeader::hw_indirect_args written by cs_finalize_hw_args\",");
    let _ = writeln!(r, "    \"color_attachments\": [\"R32Uint depth_bits (bitcast of @builtin(position).z, reverse-Z)\", \"R32Uint payload\", \"R32Uint work_item\"],");
    let _ = writeln!(r, "    \"depth_stencil_attachment\": {{ \"format\": \"Depth32Float\", \"depth_compare\": \"Greater\", \"depth_write_enabled\": true, \"clear\": 0.0, \"note\": \"vertex clip.z = w - z puts ndc.z' = 1 - ndc.z in [0,1]; larger = nearer, matching the SW reverse-Z atomicMax\" }},");
    let _ = writeln!(r, "    \"primitive\": {{ \"topology\": \"TriangleList\", \"cull_mode\": \"Back\", \"front_face\": \"Ccw\" }},");
    let _ = writeln!(r, "    \"merge_pass\": \"per-pixel compute cs_compressed_hw_render_pass_merge: hw depth replaces SW when strictly greater; fills hw_queue_counters\",");
    let _ = writeln!(r, "    \"hw_pixels_owned\": {hw_pixels}, \"hw_invalid_payload\": {hw_invalid_payload}, \"hw_bad_work_item_index\": {hw_bad_index},");
    let _ = writeln!(r, "    \"frame_covered_pixels\": {}, \"frame_coverage_fraction\": {:.6},", render_pass.covered_pixel_count(), render_pass.covered_pixel_count() as f64 / total_pixels as f64);
    let _ = writeln!(r, "    \"compute_fallback_covered_pixels\": {}", fallback.covered_pixel_count());
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"comparisons\": {{");
    write_diff_json(&mut r, "render_pass_vs_compute_fallback", &rp_vs_fallback, true);
    write_diff_json(&mut r, "render_pass_vs_software_split", &rp_vs_split, true);
    write_diff_json(&mut r, "compute_fallback_vs_software_split", &fallback_vs_split, false);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"software_split_control\": {{");
    let _ = writeln!(r, "    \"description\": \"same scene clipped at near plane and midpoint-subdivided in world space until every triangle has screen extent <= {split_extent:.1} px; hw_clusters_count == 0\",");
    let _ = writeln!(r, "    \"split_work_items\": {}, \"split_triangles\": {}, \"covered_pixels\": {}, \"sw_clusters_count\": {}, \"hw_clusters_count\": {}",
        split_work_items.len(), split.routing_counters.sw_triangles_count, split.covered_pixel_count(), split.routing_counters.sw_clusters_count, split.routing_counters.hw_clusters_count);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"pipeline_creation\": {{");
    let _ = writeln!(r, "    \"hal_feature\": \"wgpu counters (dev-dependency feature, enabled for examples/tests)\",");
    let _ = writeln!(r, "    \"compute_renderer_build_delta\": {},", compute_renderer_build_delta.as_json("    "));
    let _ = writeln!(r, "    \"render_pass_enable_delta\": {},", render_pass_build_delta.as_json("    "));
    let _ = writeln!(r, "    \"render_pass_enable_created_render_pipeline\": {},", render_pass_build_delta.render_pipelines == 1);
    let _ = writeln!(r, "    \"render_pass_enable_created_merge_compute_pipeline\": {},", render_pass_build_delta.compute_pipelines == 1);
    let _ = writeln!(r, "    \"render_pass_enable_created_shader_module\": {},", render_pass_build_delta.shader_modules == 1);
    let _ = writeln!(r, "    \"note\": \"first delta: HardwareCompressedVisBufRenderer::new (compute fallback + composite pipeline); second: enable_hw_render_pass(device) builds the G3p render pipeline, merge compute pipeline, R32Uint/Depth32Float attachments and bind groups once\"" );
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"steady_state\": {{");
    let _ = writeln!(r, "    \"warmup_frames\": {}, \"measured_frames\": {}, \"steady_cpu_wall_ms_mean\": {:.4},", args.warmup_frames, args.steady_frames, steady_ms);
    let _ = writeln!(r, "    \"hal_before\": {},", hal_before_steady.as_json("    "));
    let _ = writeln!(r, "    \"hal_after\": {},", hal_after_steady.as_json("    "));
    let _ = writeln!(r, "    \"hal_delta\": {},", steady_delta.as_json("    "));
    let _ = writeln!(r, "    \"gpu_resource_allocations_in_steady_frames\": {},", steady_delta.gpu_resource_delta_sum());
    let _ = writeln!(r, "    \"stable_across_render_calls\": {},", steady_delta.gpu_resource_delta_sum() == 0);
    let _ = writeln!(r, "    \"note\": \"read_back_frame() is verification-only and allocates staging; it is called after the steady window. steady_cpu_wall_ms is CPU wall time around render(), not GPU time.\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"wgpu_validation\": {{");
    let _ = writeln!(r, "    \"error_scope\": \"Validation\",");
    let _ = writeln!(r, "    \"errors\": 0, \"error\": null,");
    let _ = writeln!(r, "    \"covered_ops\": \"HardwareCompressedVisBufRenderer::new + compute-fallback render/readback + enable_hw_render_pass + {} warmup + {} steady RenderPass render() calls + readback\",", args.warmup_frames, args.steady_frames);
    let _ = writeln!(r, "    \"note\": \"device.push_error_scope(wgpu::ErrorFilter::Validation) around the persistent RenderPass path; poll + pop_error_scope returned None\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"persistent_renderer_compute_fallback_equals_execute\": {persistent_fallback_equal},");
    let _ = writeln!(r, "    \"persistent_renderer_render_pass_equals_execute\": {persistent_render_pass_equal},");
    let _ = writeln!(r, "    \"render_pass_writes_every_queued_work_item\": true,");
    let _ = writeln!(r, "    \"pngs\": [\"render_pass_frame.png\", \"compute_fallback_frame.png\", \"software_split_control.png\", \"coverage_diff_render_pass_vs_software_split.png\", \"coverage_diff_render_pass_vs_compute_fallback.png\"]");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"limits\": [");
    let _ = writeln!(r, "    \"single backend (Apple M5 Metal), synthetic triangles only; no DAG/tessera/editor/Continuum changes, no GPU frame time\",");
    let _ = writeln!(r, "    \"whole-cluster routing unchanged: every triangle of a routed cluster is pulled by the vertex shader\",");
    let _ = writeln!(r, "    \"RenderPass is opt-in via enable_hw_render_pass / execute_with_hw_consumer(RenderPass); default constructors keep the G3j compute fallback\",");
    let _ = writeln!(r, "    \"equal-depth ties keep the SW payload (hardware depth compare is Greater, SW uses atomicMax/re-store); the compute fallback re-stores payload on equal depth\",");
    let _ = writeln!(r, "    \"compute fallback is a per-pixel ray test so its mask can differ by a boundary pixel (recorded in comparisons); RenderPass is hardware top-left rasterization\",");
    let _ = writeln!(r, "    \"no GPU timestamp / frame-time measurement; steady-state measurement is HAL resource-count delta + CPU submit wall time\"");
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");
    fs::write(args.out.join("receipt.json"), r)?;

    println!(
        "receipt: covered {} (fallback {}), queue={:?}, args=[{}, {}, {}, {}], render pass counters={:?}",
        render_pass.covered_pixel_count(),
        fallback.covered_pixel_count(),
        render_pass.hw_cluster_queue,
        render_pass.hw_indirect_args.vertex_count,
        render_pass.hw_indirect_args.instance_count,
        render_pass.hw_indirect_args.first_vertex,
        render_pass.hw_indirect_args.first_instance,
        render_pass.hw_queue_counters
    );
    println!(
        "pipeline creation delta (render_pass_enable): render_pipelines={}, compute_pipelines={}, shader_modules={}, textures={}, texture_views={}, buffers={}",
        render_pass_build_delta.render_pipelines,
        render_pass_build_delta.compute_pipelines,
        render_pass_build_delta.shader_modules,
        render_pass_build_delta.textures,
        render_pass_build_delta.texture_views,
        render_pass_build_delta.buffers
    );
    println!(
        "steady state: {} frames, gpu_resource_delta_sum={}, draw_indirect_calls_per_frame={}, validation_errors=0",
        args.steady_frames,
        steady_delta.gpu_resource_delta_sum(),
        dispatch_render_pass.hw_render_pass_draw_indirect_calls
    );
    println!("wrote receipt + PNGs to {}", args.out.display());
    Ok(())
}
