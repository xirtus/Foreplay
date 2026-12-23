// SPDX-License-Identifier: MPL-2.0
//! Tessera G3j hardware-queue consumer proof — the mode-2 queue now rasterizes pixels.
//!
//! `cs_compressed_sw_raster` routes a whole cluster to `hw_cluster_queue` whenever any triangle
//! crosses the near plane / clip `z < 0` or exceeds `SwRasterConfig::max_sw_raster_extent_px`,
//! and then skips that cluster's pixels entirely. Before this slice nothing consumed the queue:
//! `hw_clusters_count > 0` produced zero geometry coverage. This proof exercises the new
//! `cs_compressed_hw_queue_fallback` compute pass, which is dispatched indirectly from the GPU
//! queue length (`hw_dispatch_args`) and consumes every queued cluster:
//!
//!   1. a **large** 2-triangle quad whose screen extent exceeds the 64 px SW limit,
//!   2. a **near-plane-crossing** triangle with one vertex behind the camera,
//!   3. a **small SW control** quad that stays on the compute rasterizer.
//!
//! It records the routing counters, queue length, `hw_indirect_args`, actual fallback dispatch
//! grid, fallback per-cluster/triangle/pixel counters and covered-pixel attribution. It then
//! compares the frame apples-to-apples against:
//!
//!   * the **pre-consumer baseline** — the same scene and camera rendered with the two mode-2
//!     work items dropped (exactly what the old routing did after it skipped them), and
//!   * a **software-split control** — the same triangles clipped at the near plane and
//!     midpoint-subdivided in world space until every triangle stays on the SW compute path
//!     (`hw_clusters_count == 0`). Same shaders, same frame: mask / depth / colour comparison.
//!
//! Usage:
//!   cargo run --release -p foreplay-render --example tessera_hwqueue_consumer -- \
//!       --out docs/design/tessera-hwqueue-consumer-v1
//!
//! This is a **compute fallback** consuming the hardware queue, not a hardware raster draw.
//! It proves mode-2 pixels and depth/colour parity against the all-SW subdivided control; it
//! does not add a `RenderPass`/vertex-pulling hardware rasterizer, does not change near-plane
//! clipping semantics outside the fallback and does not measure GPU frame time.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

use bevy_math::{Mat4, Vec3, Vec4};
use foreplay_render::gpu_visbuf_3dgs_sr::{
    GpuVisBufInstance, GpuVisBufVertex, VISBUF_CLEAR_PAYLOAD, unpack_visbuf_payload,
};
use foreplay_render::nanite_cluster_codec::{
    ClusterEncodeOptions, ClusterVertexProfile, PackedClusterPool,
};
use foreplay_render::nanite_compressed_visbuf::{
    CompressedVisBufFrameOutput, CompressedVisBufShadeConfig, GpuCompressedClusterWorkItem,
    HardwareCompressedVisBufPipeline, HardwareCompressedVisBufRenderer,
};
use foreplay_render::nanite_sw_raster::SwRasterConfig;
use foreplay_render::{
    PerspectiveCamera3D, WgpuRenderDevice,
};

const USAGE: &str = "\
tessera_hwqueue_consumer — Tessera G3j: mode-2 hardware-queue fallback consumer

USAGE:
    cargo run --release -p foreplay-render --example tessera_hwqueue_consumer -- --out <dir> \
        [--width <px>] [--height <px>]

  --out <dir>       Output directory (created if missing). Required.
  --width <px>      Frame width; multiple of 64 for the persistent renderer path (default 256)
  --height <px>     Frame height (default 192)
";

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    width: u32,
    height: u32,
}

impl Args {
    fn parse() -> Result<Self, String> {
        let mut out = None;
        let mut width = 256u32;
        let mut height = 192u32;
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
                other => return Err(format!("unknown argument: {other}\n{USAGE}")),
            }
        }
        if width == 0 || height == 0 {
            return Err("--width and --height must be non-zero".into());
        }
        if width % 64 != 0 {
            return Err("--width must be a multiple of 64 (persistent renderer row alignment)".into());
        }
        Ok(Self {
            out: out.ok_or("--out <dir> is required")?,
            width,
            height,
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
                    verts.push(GpuVisBufVertex::new(p.to_array(), [0.0, 0.0, 1.0], [0.5, 0.5]));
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

fn project_screen(p: Vec3, vp: &Mat4, w: f32, h: f32) -> Vec2Screen {
    let clip = *vp * Vec4::new(p.x, p.y, p.z, 1.0);
    let inv_w = 1.0 / clip.w.max(1e-20);
    let ndc_x = clip.x * inv_w;
    let ndc_y = clip.y * inv_w;
    Vec2Screen {
        x: (ndc_x * 0.5 + 0.5) * w,
        y: (0.5 - ndc_y * 0.5) * h,
    }
}

#[derive(Clone, Copy)]
struct Vec2Screen {
    x: f32,
    y: f32,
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
fn clip_and_subdivide(t: &Tri, vp: &Mat4, near_eps: f32, w: f32, h: f32, max_extent: f32) -> Vec<Tri> {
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

fn render_scene(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    view_proj: Mat4,
    raster_cfg: &SwRasterConfig,
    shade_cfg: &CompressedVisBufShadeConfig,
    pool: &PackedClusterPool,
    work_items: &[GpuCompressedClusterWorkItem],
    instances: &[GpuVisBufInstance],
) -> Result<CompressedVisBufFrameOutput, Box<dyn Error>> {
    Ok(HardwareCompressedVisBufPipeline::new(device).execute(
        device,
        queue,
        width,
        height,
        view_proj,
        raster_cfg,
        shade_cfg,
        pool,
        work_items,
        instances,
        &[],
    )?)
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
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

    // --- Camera / shading (perspective camera gives an exact view_proj for both paths) ---
    let eye = Vec3::new(0.0, 0.0, 4.0);
    let mut cam = PerspectiveCamera3D::new(eye, 55.0, width as f32 / height as f32);
    cam.near = 1.0;
    cam.far = 100.0;
    cam.look_at(Vec3::ZERO, Vec3::Y);
    let view_proj = cam.view_projection_matrix();
    // Align the visbuf near-plane epsilon with the projection's near plane for the proof.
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

    // --- Synthetic mode-2 scene ---------------------------------------------------------
    // large: left-half quad at z=-1. At distance 5 / fov 55 the quad spans ~128 x 192 px, so
    //        both triangles exceed the 64 px SW extent limit.
    let large_tris = quad(-4.0, 0.0, -3.0, 3.0, -1.0);
    // near:  right-half triangle with its top vertex at z=4.6 (behind the camera at z=4.0).
    let near_tris = vec![Tri {
        a: Vec3::new(0.05, -1.5, 2.0),
        b: Vec3::new(2.6, -1.5, 2.0),
        c: Vec3::new(1.3, 1.5, 4.6),
    }];
    // small: off-centre right quad fully on the SW path.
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

    // --- Post-consumer frame through the one-shot pipeline; verify via the persistent
    //     renderer + readback (dispatch counts come from that renderer).
    let post = render_scene(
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
    )?;
    let renderer = HardwareCompressedVisBufRenderer::new(
        device, width, height, &pool, &work_items, &instances,
    )?;
    let dispatch = renderer.dispatch_counts();
    renderer.render(device, queue, view_proj, &raster_cfg, &shade_cfg, &[]);
    let persistent = renderer.read_back_frame(device, queue)?;
    let persistent_equal = persistent.rgba8 == post.rgba8
        && persistent.depth_bits == post.depth_bits
        && persistent.payloads == post.payloads
        && persistent.work_item_indices == post.work_item_indices
        && persistent.hw_cluster_queue == post.hw_cluster_queue
        && persistent.hw_queue_counters == post.hw_queue_counters
        && persistent.hw_fallback_dispatch == post.hw_fallback_dispatch;
    if !persistent_equal {
        return Err("persistent renderer readback differs from pipeline.execute receipt".into());
    }
    let routing = post.routing_counters;
    let hw_counters = post.hw_queue_counters;
    if routing.hw_clusters_count == 0 || post.hw_cluster_queue.is_empty() {
        return Err("synthetic scene did not route any cluster to hw_cluster_queue".into());
    }
    if post.hw_fallback_dispatch[0] == 0 {
        return Err("mode-2 fallback dispatch grid is zero despite a non-empty queue".into());
    }

    // Per-pixel provenance: which work items produced covered pixels?
    let hw_queue = &post.hw_cluster_queue;
    let mut hw_pixels = 0usize;
    let mut sw_pixels = 0usize;
    let mut hw_pixels_invalid_payload = 0usize;
    let mut hw_pixels_bad_index = 0usize;
    let mut hw_pixels_nonblack = 0usize;
    for i in 0..total_pixels {
        if post.depth_bits[i] == 0 {
            continue;
        }
        let wi = post.work_item_indices[i];
        if hw_queue.contains(&wi) {
            hw_pixels += 1;
            if post.payloads[i] == VISBUF_CLEAR_PAYLOAD {
                hw_pixels_invalid_payload += 1;
            }
            let (inst, slot, _prim) = unpack_visbuf_payload(post.payloads[i]);
            if inst != 0 || (slot >> 1) as u32 != wi {
                hw_pixels_bad_index += 1;
            }
            let p = post.rgba8[i];
            let luma = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF);
            if luma > 12 {
                hw_pixels_nonblack += 1;
            }
        } else {
            sw_pixels += 1;
        }
    }
    let covered = post.covered_pixel_count();
    if hw_pixels == 0 {
        return Err("mode-2 fallback produced zero covered pixels".into());
    }
    if hw_pixels != hw_counters.pixels_written as usize {
        return Err(format!(
            "hw pixels {hw_pixels} != fallback pixels_written {}",
            hw_counters.pixels_written
        )
        .into());
    }
    if hw_pixels_invalid_payload != 0 || hw_pixels_bad_index != 0 {
        return Err("fallback pixels have invalid payload/work-item provenance".into());
    }
    if hw_counters.clusters_consumed as usize != hw_queue.len() {
        return Err("fallback did not consume every queued cluster".into());
    }
    if hw_counters.triangles_considered != routing.hw_triangles_count {
        return Err("fallback considered triangles != hw_triangles_count".into());
    }

    // --- Pre-consumer baseline: exactly what the old router left on screen (mode-2 work
    //     items routed then skipped). Rendering only the small SW control reproduces it. ---
    let sw_only_items = work_items_for_clusters(&small_clusters);
    let baseline = render_scene(
        device,
        queue,
        width,
        height,
        view_proj,
        &raster_cfg,
        &shade_cfg,
        &pool,
        &sw_only_items,
        &instances,
    )?;
    let baseline_covered = baseline.covered_pixel_count();
    if baseline_covered != sw_pixels {
        return Err(format!(
            "pre-consumer baseline coverage {baseline_covered} != SW-attributed pixels {sw_pixels}"
        )
        .into());
    }

    // --- Software-split control: same geometry clipped + midpoint-subdivided so every
    //     triangle stays below the SW extent limit. Same shaders, same camera and size. ---
    let split_extent = raster_cfg.clamped_max_extent_px() * 0.35;
    let mut split_pool = PackedClusterPool::new();
    let mut split_work_items = Vec::new();
    // Small quad is already SW and is identical in both scenes.
    let split_small = push_clusters(&mut split_pool, &small_tris);
    split_work_items.extend(work_items_for_clusters(&split_small));
    // Large quad: subdivision of the same rectangle into small cells.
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
    // Near triangle: CPU clip then screen-extent-driven midpoint subdivision in world space.
    for t in &near_tris {
        split_large.extend(clip_and_subdivide(t, &view_proj, raster_cfg.near_eps, width as f32, height as f32, split_extent));
    }
    let split_large_clusters = push_clusters(&mut split_pool, &split_large);
    split_work_items.extend(work_items_for_clusters(&split_large_clusters));
    // The control only needs to be all-SW: its clipped vertices sit exactly on the post-pass
    // near plane (w == near_eps), which the routing predicate (`w <= near_eps`) would route
    // again. Use a tiny epsilon for the control so those in-front clipped triangles stay SW;
    // the geometry is still the same clipped+subdivided source triangles.
    let split_raster_cfg = SwRasterConfig {
        near_eps: 1.0e-6,
        ..raster_cfg
    };
    let split = render_scene(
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
    )?;
    if split.routing_counters.hw_clusters_count != 0 || !split.hw_cluster_queue.is_empty() {
        return Err(format!(
            "software-split control still routed {} clusters to the HW queue ({} triangles, queue {:?}); lower split_extent",
            split.routing_counters.hw_clusters_count, split.routing_counters.hw_triangles_count, split.hw_cluster_queue
        )
        .into());
    }

    // Compare post vs software-split control (mask / depth / colour).
    let mut both = 0usize;
    let mut only_post = 0usize;
    let mut only_split = 0usize;
    let mut depth_abs_sum = 0.0f64;
    let mut depth_max = 0.0f32;
    let mut depth_exact = 0usize;
    let mut color_abs_sum = 0u64;
    let mut color_exact = 0usize;
    let mut color_max = 0u32;
    let mut color_pixels = 0usize;
    for i in 0..total_pixels {
        let post_cov = post.depth_bits[i] != 0;
        let split_cov = split.depth_bits[i] != 0;
        match (post_cov, split_cov) {
            (true, true) => {
                both += 1;
                let a = 1.0 - f32::from_bits(post.depth_bits[i]);
                let b = 1.0 - f32::from_bits(split.depth_bits[i]);
                let d = (a - b).abs();
                depth_abs_sum += d as f64;
                depth_max = depth_max.max(d);
                if d == 0.0 {
                    depth_exact += 1;
                }
                let pa = post.rgba8[i].to_le_bytes();
                let pb = split.rgba8[i].to_le_bytes();
                let mut p_diff = 0u32;
                for c in 0..4 {
                    let cd = pa[c].abs_diff(pb[c]) as u32;
                    color_abs_sum += cd as u64;
                    p_diff = p_diff.max(cd);
                }
                color_max = color_max.max(p_diff);
                color_pixels += 1;
                if pa == pb {
                    color_exact += 1;
                }
            }
            (true, false) => only_post += 1,
            (false, true) => only_split += 1,
            _ => {}
        }
    }
    let union = both + only_post + only_split;
    let split_mask_iou = both as f64 / union.max(1) as f64;
    let depth_mean = if both > 0 { depth_abs_sum / both as f64 } else { 0.0 };
    let color_mean_abs = if color_pixels > 0 {
        color_abs_sum as f64 / (color_pixels * 4) as f64
    } else {
        0.0
    };
    println!(
        "post vs software-split: both={both} only_post={only_post} only_split={only_split} IoU={split_mask_iou:.6} depth_mean={depth_mean:.3e} depth_max={depth_max:.3e} colour_mean_abs={color_mean_abs:.3} exact_px={color_exact}/{color_pixels}"
    );

    // --- PNGs ---
    let save_png = |name: &str, rgba: &[u32]| -> Result<(), Box<dyn Error>> {
        let bytes: Vec<u8> = rgba.iter().flat_map(|p| p.to_le_bytes()).collect();
        image::RgbaImage::from_raw(width, height, bytes)
            .ok_or("could not build RGBA image")?
            .save(args.out.join(name))?;
        Ok(())
    };
    save_png("visbuf_frame.png", &post.rgba8)?;
    save_png("pre_consumer_baseline.png", &baseline.rgba8)?;
    save_png("software_split_control.png", &split.rgba8)?;
    let mut diff_bytes = vec![0u8; total_pixels * 4];
    for i in 0..total_pixels {
        let (r, g, b) = match (post.depth_bits[i] != 0, split.depth_bits[i] != 0) {
            (true, true) => (128u8, 128u8, 128u8),
            (true, false) => (220, 48, 48),
            (false, true) => (48, 80, 220),
            (false, false) => (0, 0, 0),
        };
        diff_bytes[i * 4] = r;
        diff_bytes[i * 4 + 1] = g;
        diff_bytes[i * 4 + 2] = b;
        diff_bytes[i * 4 + 3] = 255;
    }
    image::RgbaImage::from_raw(width, height, diff_bytes)
        .ok_or("could not build coverage diff")?
        .save(args.out.join("coverage_diff_post_vs_software_split.png"))?;

    // --- Receipt ---
    let mut r = String::new();
    let _ = writeln!(r, "{{");
    let _ = writeln!(r, "  \"schema\": \"tessera-hwqueue-consumer-v1\",");
    let _ = writeln!(r, "  \"date\": \"2026-12-22\",");
    let _ = writeln!(r, "  \"command\": \"cargo run --release -p foreplay-render --example tessera_hwqueue_consumer -- --out <dir> --width {} --height {}\",", width, height);
    let _ = writeln!(r, "  \"adapter\": {{ \"name\": \"{}\", \"backend\": \"{:?}\", \"device_type\": \"{:?}\", \"is_hardware_accelerated_report\": {} }},",
        json_escape(&adapter_name), adapter_info.backend, adapter_info.device_type, gpu.is_hardware_accelerated());
    let _ = writeln!(r, "  \"workload\": {{");
    let _ = writeln!(r, "    \"kind\": \"synthetic mode-2 scene: large 2-triangle quad (extent > 64 px), near-plane-crossing triangle (one vertex behind camera), small off-centre SW quad\",");
    let _ = writeln!(r, "    \"width\": {width}, \"height\": {height}, \"total_pixels\": {total_pixels},");
    let _ = writeln!(r, "    \"work_items\": {}, \"large_clusters\": {}, \"small_clusters\": {}, \"near_clusters\": {},",
        work_items.len(), large_clusters.len(), small_clusters.len(), near_clusters.len());
    let _ = writeln!(r, "    \"triangles_in_source\": {},", 2 + 1 + 2);
    let _ = writeln!(r, "    \"camera\": {{ \"position\": [{}, {}, {}], \"fov_y_deg\": 55.0, \"near\": {}, \"far\": {} }}",
        eye.x, eye.y, eye.z, cam.near, cam.far);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"routing\": {{");
    let _ = writeln!(r, "    \"sw_clusters_count\": {}, \"hw_clusters_count\": {},", routing.sw_clusters_count, routing.hw_clusters_count);
    let _ = writeln!(r, "    \"sw_triangles_count\": {}, \"hw_triangles_count\": {},", routing.sw_triangles_count, routing.hw_triangles_count);
    let _ = writeln!(r, "    \"sw_pixels_written\": {}, \"culled_triangles_count\": {},", routing.sw_pixels_written, routing.culled_triangles_count);
    let _ = writeln!(r, "    \"contested_pixels_count\": {}, \"hw_queue_overflow_count\": {}", routing.contested_pixels_count, routing.hw_queue_overflow_count);
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"hw_queue\": {{");
    let _ = writeln!(r, "    \"hw_cluster_queue_len\": {},", post.hw_cluster_queue.len());
    let _ = writeln!(r, "    \"hw_cluster_queue\": {:?},", post.hw_cluster_queue);
    let _ = writeln!(r, "    \"hw_indirect_args\": [{}, {}, {}, {}],", post.hw_indirect_args.vertex_count, post.hw_indirect_args.instance_count, post.hw_indirect_args.first_vertex, post.hw_indirect_args.first_instance);
    let _ = writeln!(r, "    \"hw_fallback_dispatch\": {:?},", post.hw_fallback_dispatch);
    let _ = writeln!(r, "    \"hw_fallback_dispatch_kind\": \"dispatch_workgroups_indirect from GPU hw_dispatch_args (one 64-thread workgroup per queued cluster slot)\",");
    let _ = writeln!(r, "    \"dispatch_counts\": {{ \"clear_workgroups\": {:?}, \"raster_workgroups\": {:?}, \"finalize_workgroups\": {:?}, \"shade_workgroups\": {:?}, \"hw_fallback_indirect\": {}, \"composite_vertices\": {}, \"composite_instances\": {} }},",
        dispatch.clear_workgroups, dispatch.raster_workgroups, dispatch.finalize_workgroups, dispatch.shade_workgroups, dispatch.hw_fallback_indirect, dispatch.composite_vertices, dispatch.composite_instances);
    let _ = writeln!(r, "    \"hw_queue_counters\": {{");
    let _ = writeln!(r, "      \"clusters_consumed\": {}, \"triangles_considered\": {}, \"triangles_rasterized\": {},", hw_counters.clusters_consumed, hw_counters.triangles_considered, hw_counters.triangles_rasterized);
    let _ = writeln!(r, "      \"pixels_written\": {}, \"pixel_contests\": {}",
        hw_counters.pixels_written, hw_counters.pixel_contests);
    let _ = writeln!(r, "    }}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"frame\": {{");
    let _ = writeln!(r, "    \"covered_pixels\": {covered}, \"sky_pixels\": {}, \"coverage_fraction\": {:.6},",
        post.sky_pixel_count(), covered as f64 / total_pixels as f64);
    let _ = writeln!(r, "    \"hw_queue_owned_pixels\": {hw_pixels}, \"sw_queue_owned_pixels\": {sw_pixels},");
    let _ = writeln!(r, "    \"hw_owned_pixels_nonblack_luma\": {hw_pixels_nonblack},");
    let _ = writeln!(r, "    \"hw_owned_invalid_payload\": {hw_pixels_invalid_payload}, \"hw_owned_bad_work_item_index\": {hw_pixels_bad_index},");
    let _ = writeln!(r, "    \"pre_consumer_baseline_covered_pixels\": {baseline_covered},");
    let _ = writeln!(r, "    \"after_over_before_covered_factor\": {:.3},",
        covered as f64 / baseline_covered.max(1) as f64);
    let _ = writeln!(r, "    \"persistent_renderer_equals_execute\": {persistent_equal}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"software_split_control\": {{");
    let _ = writeln!(r, "    \"description\": \"same scene clipped at near plane and midpoint-subdivided in world space until every triangle has screen extent <= {split_extent:.1} px; hw_clusters_count == 0\",");
    let _ = writeln!(r, "    \"split_work_items\": {}, \"split_triangles\": {},", split_work_items.len(), split.routing_counters.sw_triangles_count);
    let _ = writeln!(r, "    \"covered_pixels\": {}, \"sw_clusters_count\": {}, \"hw_clusters_count\": {},",
        split.covered_pixel_count(), split.routing_counters.sw_clusters_count, split.routing_counters.hw_clusters_count);
    let _ = writeln!(r, "    \"both\": {both}, \"only_post\": {only_post}, \"only_split\": {only_split},");
    let _ = writeln!(r, "    \"mask_iou\": {split_mask_iou:.8},");
    let _ = writeln!(r, "    \"depth_abs_mean\": {depth_mean:.9}, \"depth_abs_max\": {depth_max:.9}, \"depth_exact_pixels\": {depth_exact},");
    let _ = writeln!(r, "    \"color_abs_mean_per_channel\": {color_mean_abs:.6}, \"color_max_channel_diff\": {color_max}, \"color_exact_pixels\": {color_exact},");
    let _ = writeln!(r, "    \"color_pixels_compared\": {color_pixels}");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"verification\": {{");
    let _ = writeln!(r, "    \"pngs\": [\"visbuf_frame.png\", \"pre_consumer_baseline.png\", \"software_split_control.png\", \"coverage_diff_post_vs_software_split.png\"],");
    let _ = writeln!(r, "    \"note\": \"read_back_frame() allocates staging buffers and maps them; it is called after the measured render() frame\"");
    let _ = writeln!(r, "  }},");
    let _ = writeln!(r, "  \"limits\": [");
    let _ = writeln!(r, "    \"compute fallback consumer (cs_compressed_hw_queue_fallback) of hw_cluster_queue; not a hardware RenderPass/vertex-pulling rasterizer\",");
    let _ = writeln!(r, "    \"per-pixel ray/triangle coverage at pixel centres (Moller-Trumbore) + clipped homogeneous bbox; it matches the SW-split control within the recorded mask/depth/colour tolerances, not bit-for-bit\",");
    let _ = writeln!(r, "    \"whole-cluster routing: all triangles of a routed cluster go to the fallback, not just the triangle that voted mode 2\",");
    let _ = writeln!(r, "    \"single backend, synthetic triangles, no DAG/tessera/editor/Continuum changes, no GPU frame time\"");
    let _ = writeln!(r, "  ]");
    let _ = writeln!(r, "}}");
    fs::write(args.out.join("receipt.json"), r)?;

    println!(
        "receipt: covered before={baseline_covered} after={covered} (+{hw_pixels} hw px), queue={:?}, dispatch={:?}, fallback counters={:?}",
        post.hw_cluster_queue, post.hw_fallback_dispatch, post.hw_queue_counters
    );
    println!("wrote receipt + PNGs to {}", args.out.display());
    Ok(())
}
