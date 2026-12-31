// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Hardware Metal visual proof & scaling benchmark harness for 10,000 finished
//! `GENNY` people (`xirtus/Foreplay#1056`, Slice `S4`).
//!
//! Run with:
//! ```bash
//! AMOK_1056_OUT_DIR=/tmp/amok-1056-proof \
//!   CARGO_BUILD_JOBS=2 CARGO_TARGET_DIR=/tmp/target-ten-thousand-1056 \
//!   cargo run -p foreplay-render --release --example ten_thousand_people_gate
//! ```

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_core::persona_anim_rig::{FourierHermiteGait448, PgaMotor3D};
use foreplay_persona::crowd_archetype::{DEFAULT_ARCHETYPE_COUNT, FinishedArchetypeBank};
use foreplay_persona::crowd_lod::{
    CrowdLodPolicy, CrowdPersonDescriptor, SwapMaskContext, generate_square_population,
    lod_tier_rank,
};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::crowd_renderer::{
    CrowdFrameStats, CrowdPassMask, CrowdPersonGpu, CrowdRenderer, CrowdRendererConfig, RenderMode,
};
use foreplay_render::perceptual::{compute_psnr_rgba8, compute_ssim_rgba8};
use foreplay_render::persona_crowd_anim_gpu::{
    CrowdAnimParamsGpu, CrowdNpcStateGpu, PersonaCrowdAnimGpuPipeline,
};
use foreplay_render::wgpu_backend::WgpuRenderDevice;
use image::{ImageBuffer, Rgba, RgbaImage};
use serde::Serialize;

const SCALING_COUNTS: [usize; 6] = [8, 16, 64, 256, 1_024, 10_000];
const REF_MAX_COUNT: usize = 256;
const WARMUP_FRAMES: usize = 3;
const TIMED_FRAMES: usize = 10;
const HD_WIDTH: u32 = 1280;
const HD_HEIGHT: u32 = 720;
const WALK_WIDTH: u32 = 640;
const WALK_HEIGHT: u32 = 360;

/// Smooth 24-frame walk-in distances (meters) along the clear `+Z` corridor from
/// `100 m` to `1.6 m`, intentionally sampling every tier and cross-fade band (`52 m`, `26 m`, `10 m`).
const WALKIN_DISTANCES_M: [f32; 24] = [
    100.0, 86.0, 74.0, 64.0, 56.0, 52.0, 48.0, 42.0, 36.0, 31.0, 27.5, 26.0, 24.5, 21.0, 17.5,
    14.5, 11.5, 10.0, 8.5, 6.8, 5.2, 3.8, 2.6, 1.6,
];

#[derive(Debug, Serialize)]
struct ArchetypeSummary {
    index: usize,
    name: String,
    outfit: String,
    is_male: bool,
    height_m: f32,
    hero_tris: usize,
    near_tris: usize,
    crowd_tris: usize,
}

#[derive(Debug, Serialize)]
struct ScalingRow {
    n: usize,
    ref_gpu_ms: Option<f64>,
    fast_gpu_ms: f64,
    cpu_sim_ms: f64,
    pga_gpu_ms: f64,
    total_ms: f64,
    fps: f64,
    speedup_vs_ref: Option<f64>,
    draw_calls_crowd: u32,
    visible_people: u32,
    hero_instances: u32,
    near_instances: u32,
    crowd_instances: u32,
    impostor_instances: u32,
    crossfade_dual_people: u32,
}

#[derive(Debug, Serialize)]
struct ParityReport {
    n: usize,
    width: u32,
    height: u32,
    ref_mean_luminance: f64,
    fast_mean_luminance: f64,
    brightness_delta_pct: f64,
    fg_pixel_count: usize,
    fg_coverage_pct: f64,
    fg_ref_mean_luminance: f64,
    fg_fast_mean_luminance: f64,
    fg_brightness_delta_pct: f64,
    fg_core_brightness_delta_pct: f64,
    psnr_db: f64,
    ssim: f64,
    ref_stats: CrowdFrameStats,
    fast_stats: CrowdFrameStats,
    ref_png: String,
    fast_png: String,
    side_by_side_png: String,
}

#[derive(Debug, Serialize)]
struct WalkFrameReport {
    frame: usize,
    z_m: f32,
    time_s: f32,
    hero_tier: String,
    hero_secondary_tier: Option<String>,
    hero_blend_t: f32,
    mean_luminance: f64,
    adj_luminance_jump_pct: f64,
    gpu_ms: f64,
    visible_people: u32,
    hero_instances: u32,
    near_instances: u32,
    crowd_instances: u32,
    impostor_instances: u32,
    png_path: String,
}

#[derive(Debug, Serialize)]
struct PassIsolationReport {
    view: String,
    full_gpu_ms: f64,
    cull_compute_ms: Option<f64>,
    render_pass_ms: Option<f64>,
    sky_ground_only_ms: Option<f64>,
    shadows_only_delta_ms: Option<f64>,
    skinned_3d_only_delta_ms: Option<f64>,
    impostors_only_delta_ms: Option<f64>,
}

#[derive(Debug, Serialize)]
struct GateMetricsReport {
    adapter: String,
    resolution_hd: [u32; 2],
    archetype_count: usize,
    archetype_build_ms: f64,
    impostor_bake_ms: f64,
    impostor_vram_bytes: u64,
    pose_atlas_bytes: u64,
    unified_3d_mesh_bytes: u64,
    instance_buffers_bytes: u64,
    instances_3d_bytes: u64,
    pending_3d_bytes: u64,
    archetypes: Vec<ArchetypeSummary>,
    scaling_sweep: Vec<ScalingRow>,
    overview_10k_gpu_ms: f64,
    overview_10k_stats: CrowdFrameStats,
    street_10k_gpu_ms: f64,
    street_10k_stats: CrowdFrameStats,
    closeup_10k_gpu_ms: f64,
    closeup_10k_stats: CrowdFrameStats,
    pass_isolation_10k: Vec<PassIsolationReport>,
    pga_10k_zero_readback_ms: f64,
    parity_64: ParityReport,
    parity_256: ParityReport,
    walk_24_max_adj_brightness_jump_pct: f64,
    walk_24_strip_png: String,
    walk_24_frames: Vec<WalkFrameReport>,
    saved_pngs: Vec<String>,
    cpu_sim_note: String,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn mean_luminance_rgba8(rgba: &[u8]) -> f64 {
    let mut sum = 0.0_f64;
    let count = rgba.len() / 4;
    for px in rgba.chunks_exact(4) {
        sum += 0.2126 * f64::from(px[0])
            + 0.7152 * f64::from(px[1])
            + 0.0722 * f64::from(px[2]);
    }
    sum / (count.max(1) as f64 * 255.0)
}

/// Computes crowd-foreground-only mean luminance delta by comparing `ref_rgba` and `fast_rgba`
/// exclusively on pixels where either frame differs from the clean sky+ground backdrop `bg_rgba`,
/// alongside the core overlap (both frames differ from backdrop) shading delta.
fn foreground_luminance_parity_rgba8(
    ref_rgba: &[u8],
    fast_rgba: &[u8],
    bg_rgba: &[u8],
) -> (usize, f64, f64, f64, f64, f64) {
    let total_px = (ref_rgba.len() / 4).max(1);
    let mut fg_count = 0usize;
    let mut ref_sum = 0.0_f64;
    let mut fast_sum = 0.0_f64;
    let mut core_count = 0usize;
    let mut core_ref_sum = 0.0_f64;
    let mut core_fast_sum = 0.0_f64;

    for ((r, f), b) in ref_rgba
        .chunks_exact(4)
        .zip(fast_rgba.chunks_exact(4))
        .zip(bg_rgba.chunks_exact(4))
    {
        let dr = i32::from(r[0]).abs_diff(i32::from(b[0]))
            + i32::from(r[1]).abs_diff(i32::from(b[1]))
            + i32::from(r[2]).abs_diff(i32::from(b[2]));
        let df = i32::from(f[0]).abs_diff(i32::from(b[0]))
            + i32::from(f[1]).abs_diff(i32::from(b[1]))
            + i32::from(f[2]).abs_diff(i32::from(b[2]));
        if dr > 2 || df > 2 {
            let rl =
                0.2126 * f64::from(r[0]) + 0.7152 * f64::from(r[1]) + 0.0722 * f64::from(r[2]);
            let fl =
                0.2126 * f64::from(f[0]) + 0.7152 * f64::from(f[1]) + 0.0722 * f64::from(f[2]);
            fg_count += 1;
            ref_sum += rl;
            fast_sum += fl;
            if dr > 2 && df > 2 {
                core_count += 1;
                core_ref_sum += rl;
                core_fast_sum += fl;
            }
        }
    }

    let coverage_pct = (fg_count as f64 / total_px as f64) * 100.0;
    let fg_ref_lum = ref_sum / (fg_count.max(1) as f64 * 255.0);
    let fg_fast_lum = fast_sum / (fg_count.max(1) as f64 * 255.0);
    let fg_delta_pct = ((fg_fast_lum - fg_ref_lum).abs() / fg_ref_lum.max(1e-6)) * 100.0;
    let core_ref_lum = core_ref_sum / (core_count.max(1) as f64 * 255.0);
    let core_fast_lum = core_fast_sum / (core_count.max(1) as f64 * 255.0);
    let core_delta_pct = ((core_fast_lum - core_ref_lum).abs() / core_ref_lum.max(1e-6)) * 100.0;
    (
        fg_count,
        coverage_pct,
        fg_ref_lum,
        fg_fast_lum,
        fg_delta_pct,
        core_delta_pct,
    )
}

fn save_rgba8_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    let img: RgbaImage = ImageBuffer::from_raw(width, height, rgba.to_vec())
        .expect("RGBA8 buffer dimensions must match width*height*4");
    img.save(path)
        .unwrap_or_else(|e| panic!("failed to save PNG {}: {e}", path.display()));
}

fn stitch_side_by_side(
    left: &[u8],
    right: &[u8],
    width: u32,
    height: u32,
) -> (u32, u32, Vec<u8>) {
    let out_w = width * 2;
    let mut out = vec![0u8; (out_w * height * 4) as usize];
    for y in 0..height as usize {
        let src_row = y * (width as usize) * 4;
        let dst_row = y * (out_w as usize) * 4;
        let row_bytes = (width as usize) * 4;
        out[dst_row..dst_row + row_bytes].copy_from_slice(&left[src_row..src_row + row_bytes]);
        out[dst_row + row_bytes..dst_row + 2 * row_bytes]
            .copy_from_slice(&right[src_row..src_row + row_bytes]);
        // Crisp 2-px warm white divider seam between Reference (left) and Fast (right).
        let seam_x = width as usize;
        for dx in 0..2 {
            let p = dst_row + (seam_x.saturating_sub(1) + dx) * 4;
            out[p] = 245;
            out[p + 1] = 242;
            out[p + 2] = 232;
            out[p + 3] = 255;
        }
    }
    (out_w, height, out)
}

fn downsample_2x_rgba8(src: &[u8], src_w: u32, src_h: u32) -> (u32, u32, Vec<u8>) {
    let dst_w = src_w / 2;
    let dst_h = src_h / 2;
    let mut out = vec![0u8; (dst_w * dst_h * 4) as usize];
    for y in 0..dst_h as usize {
        for x in 0..dst_w as usize {
            let mut acc = [0u32; 4];
            for dy in 0..2 {
                for dx in 0..2 {
                    let idx = ((y * 2 + dy) * (src_w as usize) + (x * 2 + dx)) * 4;
                    for c in 0..4 {
                        acc[c] += u32::from(src[idx + c]);
                    }
                }
            }
            let dst = (y * (dst_w as usize) + x) * 4;
            for c in 0..4 {
                out[dst + c] = (acc[c] / 4) as u8;
            }
        }
    }
    (dst_w, dst_h, out)
}

fn stitch_contact_sheet_6x4(frames: &[Vec<u8>], frame_w: u32, frame_h: u32) -> (u32, u32, Vec<u8>) {
    let cols = 6u32;
    let rows = 4u32;
    let tile_w = frame_w / 2;
    let tile_h = frame_h / 2;
    let sheet_w = cols * tile_w;
    let sheet_h = rows * tile_h;
    let mut sheet = vec![24u8; (sheet_w * sheet_h * 4) as usize];
    for px in sheet.chunks_exact_mut(4) {
        px[3] = 255;
    }

    for (idx, frame) in frames.iter().take(24).enumerate() {
        let (_, _, thumb) = downsample_2x_rgba8(frame, frame_w, frame_h);
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        let ox = (col * tile_w) as usize;
        let oy = (row * tile_h) as usize;
        for y in 0..tile_h as usize {
            let src_start = y * (tile_w as usize) * 4;
            let dst_start = ((oy + y) * (sheet_w as usize) + ox) * 4;
            let row_bytes = (tile_w as usize) * 4;
            sheet[dst_start..dst_start + row_bytes]
                .copy_from_slice(&thumb[src_start..src_start + row_bytes]);
        }
        // 1-px subtle dark border around each tile.
        let mut img = ImageBuffer::<Rgba<u8>, &mut [u8]>::from_raw(sheet_w, sheet_h, &mut sheet)
            .expect("contact sheet buffer");
        for x in ox..(ox + tile_w as usize) {
            img.put_pixel(x as u32, oy as u32, Rgba([28, 30, 34, 255]));
        }
        for y in oy..(oy + tile_h as usize) {
            img.put_pixel(ox as u32, y as u32, Rgba([28, 30, 34, 255]));
        }
    }
    (sheet_w, sheet_h, sheet)
}

/// Benchmarks per-frame CPU crowd simulation update (gait phase progression +
/// LOD hysteresis policy step + GPU descriptor pack) with zero heap allocations.
fn benchmark_cpu_crowd_sim_ms(
    people: &[CrowdPersonDescriptor],
    gpu_buf: &mut [CrowdPersonGpu],
    cam_pos: [f32; 3],
    policy: &CrowdLodPolicy,
) -> f64 {
    let dt = 1.0 / 60.0_f32;
    let swap_ctx = SwapMaskContext::default();
    let mut tiers = vec![foreplay_persona::PersonaLodTier::HeroLod0; people.len()];
    let mut samples = Vec::with_capacity(20);

    for tick in 0..25 {
        let t0 = Instant::now();
        for ((desc, gpu), tier) in people.iter().zip(gpu_buf.iter_mut()).zip(tiers.iter_mut()) {
            let dist = desc.distance_to(cam_pos);
            let step = policy.evaluate_step(*tier, dist, swap_ctx);
            *tier = step.active_tier;
            let next_phase = (gpu.scale_phase_seed[2] + dt * desc.gait_speed).fract();
            gpu.scale_phase_seed[2] = next_phase;
            gpu.arch_cycle_tier_flags[2] = u32::from(lod_tier_rank(step.active_tier));
        }
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        if tick >= 5 {
            samples.push(ms);
        }
    }
    median(&mut samples)
}

/// Benchmarks `PersonaCrowdAnimGpuPipeline::encode_crowd_pga_pass` on hardware Metal
/// (zero-readback GPU-resident path, synced via `PollType::wait_indefinitely()`).
fn benchmark_pga_gpu_ms(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pga: &mut PersonaCrowdAnimGpuPipeline,
    npcs: &[CrowdNpcStateGpu],
) -> f64 {
    let n = npcs.len() as u32;
    let params = CrowdAnimParamsGpu {
        npc_count: n,
        joints_per_npc: 1,
        dt: 1.0 / 60.0,
        time_s: 0.25,
    };
    pga.upload_crowd_inputs(queue, npcs, &params);
    for _ in 0..WARMUP_FRAMES {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gate_pga_warmup"),
        });
        pga.encode_crowd_pga_pass(&mut enc, n);
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
    let mut samples = Vec::with_capacity(TIMED_FRAMES);
    for i in 0..TIMED_FRAMES {
        let frame_params = CrowdAnimParamsGpu {
            npc_count: n,
            joints_per_npc: 1,
            dt: 1.0 / 60.0,
            time_s: 0.25 + (i as f32) * (1.0 / 60.0),
        };
        let t0 = Instant::now();
        pga.upload_crowd_inputs(queue, npcs, &frame_params);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gate_pga_timed"),
        });
        pga.encode_crowd_pga_pass(&mut enc, n);
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }
    median(&mut samples)
}

fn measure_renderer_median_ms(
    renderer: &CrowdRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &PerspectiveCamera3D,
    mode: RenderMode,
) -> f64 {
    let swap_ctx = SwapMaskContext::default();
    for w in 0..WARMUP_FRAMES {
        let _ = renderer.render_frame_timed(
            device,
            queue,
            camera,
            0.10 + (w as f32) * (1.0 / 60.0),
            mode,
            swap_ctx,
        );
    }
    let mut samples = Vec::with_capacity(TIMED_FRAMES);
    for i in 0..TIMED_FRAMES {
        let timing = renderer.render_frame_timed(
            device,
            queue,
            camera,
            0.25 + (i as f32) * (1.0 / 60.0),
            mode,
            swap_ctx,
        );
        samples.push(timing.gpu_ms);
    }
    median(&mut samples)
}

fn tier_name(tier: foreplay_persona::PersonaLodTier) -> &'static str {
    match tier {
        foreplay_persona::PersonaLodTier::HeroLod0 => "HeroLod0",
        foreplay_persona::PersonaLodTier::NearLod1 => "NearLod1",
        foreplay_persona::PersonaLodTier::CrowdLod2 => "CrowdLod2",
        foreplay_persona::PersonaLodTier::ImpostorLod3 => "ImpostorLod3",
    }
}

fn measure_renderer_masked_ts(
    renderer: &CrowdRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    camera: &PerspectiveCamera3D,
    mode: RenderMode,
    mask: CrowdPassMask,
) -> (f64, Option<f64>, Option<f64>) {
    let swap_ctx = SwapMaskContext::default();
    for w in 0..WARMUP_FRAMES {
        let _ = renderer.render_frame_timed_masked(
            device,
            queue,
            camera,
            0.10 + (w as f32) * (1.0 / 60.0),
            mode,
            swap_ctx,
            mask,
        );
    }
    let mut wall = Vec::with_capacity(TIMED_FRAMES);
    let mut cull = Vec::with_capacity(TIMED_FRAMES);
    let mut rpass = Vec::with_capacity(TIMED_FRAMES);
    for i in 0..TIMED_FRAMES {
        let (timing, ts) = renderer.render_frame_timed_masked(
            device,
            queue,
            camera,
            0.25 + (i as f32) * (1.0 / 60.0),
            mode,
            swap_ctx,
            mask,
        );
        wall.push(timing.gpu_ms);
        if let Some(t) = ts {
            cull.push(t.cull_compute_ms);
            rpass.push(t.render_pass_ms);
        }
    }
    (
        median(&mut wall),
        if cull.is_empty() { None } else { Some(median(&mut cull)) },
        if rpass.is_empty() { None } else { Some(median(&mut rpass)) },
    )
}

fn isolate_view_passes(
    renderer: &CrowdRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    camera: &PerspectiveCamera3D,
) -> PassIsolationReport {
    let (full_gpu_ms, cull_ms, full_rpass_ms) = measure_renderer_masked_ts(
        renderer,
        device,
        queue,
        camera,
        RenderMode::FastMultiTier,
        CrowdPassMask::ALL,
    );
    let (sky_wall, _, sky_r) = measure_renderer_masked_ts(
        renderer,
        device,
        queue,
        camera,
        RenderMode::FastMultiTier,
        CrowdPassMask {
            sky_ground: true,
            shadows: false,
            skinned_3d: false,
            impostors: false,
        },
    );
    let (sh_wall, _, sh_r) = measure_renderer_masked_ts(
        renderer,
        device,
        queue,
        camera,
        RenderMode::FastMultiTier,
        CrowdPassMask {
            sky_ground: true,
            shadows: true,
            skinned_3d: false,
            impostors: false,
        },
    );
    let (s3d_wall, _, s3d_r) = measure_renderer_masked_ts(
        renderer,
        device,
        queue,
        camera,
        RenderMode::FastMultiTier,
        CrowdPassMask {
            sky_ground: true,
            shadows: false,
            skinned_3d: true,
            impostors: false,
        },
    );
    let (imp_wall, _, imp_r) = measure_renderer_masked_ts(
        renderer,
        device,
        queue,
        camera,
        RenderMode::FastMultiTier,
        CrowdPassMask {
            sky_ground: true,
            shadows: false,
            skinned_3d: false,
            impostors: true,
        },
    );

    // Apple Metal often leaves RenderPassTimestampWrites at 0 inside mixed encoders; fall back
    // to real GPU-synced wall-clock medians when `full_rpass_ms == 0`.
    let use_rpass_ts = full_rpass_ms.is_some_and(|v| v > 1e-4);
    let (sky_base, sh_val, s3d_val, imp_val) = if use_rpass_ts {
        (sky_r, sh_r, s3d_r, imp_r)
    } else {
        (Some(sky_wall), Some(sh_wall), Some(s3d_wall), Some(imp_wall))
    };
    let delta = |with: Option<f64>, base: Option<f64>| match (with, base) {
        (Some(w), Some(b)) => Some((w - b).max(0.0)),
        _ => None,
    };
    let rep = PassIsolationReport {
        view: label.to_string(),
        full_gpu_ms,
        cull_compute_ms: cull_ms,
        render_pass_ms: if use_rpass_ts { full_rpass_ms } else { None },
        sky_ground_only_ms: sky_base,
        shadows_only_delta_ms: delta(sh_val, sky_base),
        skinned_3d_only_delta_ms: delta(s3d_val, sky_base),
        impostors_only_delta_ms: delta(imp_val, sky_base),
    };
    let src_tag = if use_rpass_ts { "ts" } else { "wall" };
    println!(
        "  [TS {label:<8} ({src_tag})] full={:.2}ms | cull={:.3}ms | sky={:.2}ms +shadow={:.2}ms +3d={:.2}ms +imp={:.2}ms",
        rep.full_gpu_ms,
        rep.cull_compute_ms.unwrap_or(-1.0),
        rep.sky_ground_only_ms.unwrap_or(-1.0),
        rep.shadows_only_delta_ms.unwrap_or(-1.0),
        rep.skinned_3d_only_delta_ms.unwrap_or(-1.0),
        rep.impostors_only_delta_ms.unwrap_or(-1.0),
    );
    rep
}

fn make_camera(pos: Vec3, target: Vec3, fov_deg: f32, width: u32, height: u32) -> PerspectiveCamera3D {
    let mut cam = PerspectiveCamera3D::new(pos, fov_deg, width as f32 / height as f32);
    cam.near = 0.15;
    cam.far = 1600.0;
    cam.look_at(target, Vec3::Y);
    cam
}

fn main() {
    let out_dir = std::env::var("AMOK_1056_OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/amok-1056-proof"));
    fs::create_dir_all(&out_dir)
        .unwrap_or_else(|e| panic!("failed to create output dir {}: {e}", out_dir.display()));

    let render_dev = WgpuRenderDevice::new_or_fallback();
    let adapter_summary = render_dev.adapter_summary();
    let (device, queue) = match (render_dev.device(), render_dev.queue()) {
        (Some(d), Some(q)) => (d, q),
        _ => panic!("hardware Metal/wgpu device required for ten_thousand_people_gate"),
    };

    println!("=============================================================================");
    println!(" Foreplay #1056 — 10,000 Finished GENNY People Hardware Metal Proof Gate (S4)");
    println!("=============================================================================");
    println!("Adapter: {adapter_summary}");
    println!("Out dir: {}", out_dir.display());

    // 1. Build K=4 finished GENNY archetypes + shared GPU pose atlas + Metal impostor bake.
    let t_arch = Instant::now();
    let bank = FinishedArchetypeBank::build(DEFAULT_ARCHETYPE_COUNT);
    let pose_atlas = bank.build_pose_atlas();
    let archetype_build_ms = t_arch.elapsed().as_secs_f64() * 1_000.0;

    let mut archetype_summaries = Vec::with_capacity(bank.archetypes.len());
    for a in &bank.archetypes {
        let [h_tris, n_tris, c_tris] = a.tier_triangle_counts();
        println!(
            "  Archetype[{}] {:<8} ({:<6}, outfit={:<8}, h={:.2}m): Hero={} tris | Near={} tris | Crowd={} tris",
            a.archetype_index,
            a.name,
            if a.is_male { "male" } else { "female" },
            a.outfit_name,
            a.height_m,
            h_tris,
            n_tris,
            c_tris,
        );
        archetype_summaries.push(ArchetypeSummary {
            index: a.archetype_index,
            name: a.name.to_string(),
            outfit: a.outfit_name.to_string(),
            is_male: a.is_male,
            height_m: a.height_m,
            hero_tris: h_tris,
            near_tris: n_tris,
            crowd_tris: c_tris,
        });
    }

    let mut renderer = CrowdRenderer::new(
        device,
        queue,
        &bank,
        &pose_atlas,
        CrowdRendererConfig {
            width: HD_WIDTH,
            height: HD_HEIGHT,
            max_people: 10_000,
            ..CrowdRendererConfig::default()
        },
    )
    .expect("CrowdRenderer creation must succeed on Metal");

    println!(
        "Built {} archetypes in {:.1} ms | PoseAtlas={:.1} KiB | 3D Meshes={:.2} MiB | InstanceBufs={:.2} MiB (3d={:.2} + pending={:.2} + imp) | ImpostorAtlas={:.2} MiB (baked in {:.1} ms)",
        bank.len(),
        archetype_build_ms,
        renderer.pose_atlas_bytes() as f64 / 1024.0,
        renderer.total_3d_mesh_bytes() as f64 / (1024.0 * 1024.0),
        renderer.instance_buffers_bytes() as f64 / (1024.0 * 1024.0),
        renderer.instances_3d_bytes() as f64 / (1024.0 * 1024.0),
        renderer.pending_3d_bytes() as f64 / (1024.0 * 1024.0),
        renderer.impostor_atlas().vram_bytes as f64 / (1024.0 * 1024.0),
        renderer.impostor_atlas().bake_ms,
    );

    let mut pga_pipeline = PersonaCrowdAnimGpuPipeline::new(device, queue)
        .expect("PersonaCrowdAnimGpuPipeline must initialize on Metal");
    let gait = FourierHermiteGait448::default_humanoid();
    pga_pipeline.upload_crowd_gait(queue, &gait);

    let policy = CrowdLodPolicy::default();
    let sweep_cam = make_camera(
        Vec3::new(0.0, 2.6, 16.0),
        Vec3::new(0.0, 1.1, -28.0),
        52.0,
        HD_WIDTH,
        HD_HEIGHT,
    );

    // 2. Scaling Sweep Table (N in {8, 16, 64, 256, 1_024, 10_000} @ 1280x720).
    let mut scaling_rows = Vec::with_capacity(SCALING_COUNTS.len());
    println!("\n### Scaling Sweep (`1280x720`, Metal GPU-synced median of {TIMED_FRAMES} frames)");
    println!(
        "| N | Ref GPU ms | Fast GPU ms | CPU Sim ms | PGA GPU ms | Total ms | FPS | Speedup | Draws | Hero/Near/Crowd/Imp |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|");

    let mut layout_10k_cache = None;
    let mut pga_10k_ms = 0.0;

    for &n in &SCALING_COUNTS {
        let layout = generate_square_population(n, 1056);
        let mut gpu_people: Vec<CrowdPersonGpu> = layout
            .people
            .iter()
            .map(|p| CrowdPersonGpu::from_descriptor(p, &bank, renderer.impostor_atlas()))
            .collect();
        renderer.set_population(device, queue, &gpu_people);

        let cpu_sim_ms = benchmark_cpu_crowd_sim_ms(
            &layout.people,
            &mut gpu_people,
            [sweep_cam.position.x, sweep_cam.position.y, sweep_cam.position.z],
            &policy,
        );

        let pga_npcs: Vec<CrowdNpcStateGpu> = layout
            .people
            .iter()
            .map(|p| CrowdNpcStateGpu {
                phase: p.gait_phase * std::f32::consts::TAU,
                speed_norm: (p.gait_speed - 0.5).clamp(0.0, 1.0),
                blend_alpha: 1.0,
                lod_tier: 2,
                root_motor: PgaMotor3D::from_translation(Vec3::from_array(p.position)),
            })
            .collect();
        let pga_gpu_ms = benchmark_pga_gpu_ms(device, queue, &mut pga_pipeline, &pga_npcs);
        if n == 10_000 {
            pga_10k_ms = pga_gpu_ms;
        }

        // Restore deterministic initial phases before GPU timing.
        renderer.set_layout(device, queue, &layout, &bank);

        let ref_gpu_ms = if n <= REF_MAX_COUNT {
            Some(measure_renderer_median_ms(
                &renderer,
                device,
                queue,
                &sweep_cam,
                RenderMode::ReferenceFullHero,
            ))
        } else {
            None
        };

        let fast_gpu_ms = measure_renderer_median_ms(
            &renderer,
            device,
            queue,
            &sweep_cam,
            RenderMode::FastMultiTier,
        );
        let stats = renderer.readback_stats(device, queue);

        let total_ms = fast_gpu_ms + cpu_sim_ms + pga_gpu_ms;
        let fps = 1_000.0 / total_ms.max(1e-4);
        let speedup_vs_ref = ref_gpu_ms.map(|r| r / fast_gpu_ms.max(1e-4));

        let ref_str = ref_gpu_ms
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "—".to_string());
        let spd_str = speedup_vs_ref
            .map(|v| format!("{v:.2}x"))
            .unwrap_or_else(|| "—".to_string());

        println!(
            "| {n:>6} | {ref_str:>10} | {fast_gpu_ms:>11.2} | {cpu_sim_ms:>10.3} | {pga_gpu_ms:>10.3} | {total_ms:>8.2} | {fps:>6.1} | {spd_str:>7} | {:>5} | {}/{}/{}/{} |",
            stats.draw_calls_crowd_total,
            stats.hero_instances,
            stats.near_instances,
            stats.crowd_instances,
            stats.impostor_instances,
        );

        scaling_rows.push(ScalingRow {
            n,
            ref_gpu_ms,
            fast_gpu_ms,
            cpu_sim_ms,
            pga_gpu_ms,
            total_ms,
            fps,
            speedup_vs_ref,
            draw_calls_crowd: stats.draw_calls_crowd_total,
            visible_people: stats.visible_people,
            hero_instances: stats.hero_instances,
            near_instances: stats.near_instances,
            crowd_instances: stats.crowd_instances,
            impostor_instances: stats.impostor_instances,
            crossfade_dual_people: stats.crossfade_dual_people,
        });

        if n == 10_000 {
            layout_10k_cache = Some(layout);
        }
    }

    let mut saved_pngs: Vec<String> = Vec::new();

    // 3. Side-by-Side Parity Gate (N=64 and N=256, same scene, same second, same camera).
    let run_parity = |renderer: &mut CrowdRenderer,
                      n: usize,
                      cam: PerspectiveCamera3D,
                      saved_pngs: &mut Vec<String>|
     -> ParityReport {
        let swap_ctx = SwapMaskContext::default();

        // Render pixel-exact clean sky+ground backdrop (zero people) for crowd-foreground masking.
        renderer.set_population(device, queue, &[]);
        let bg_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.35,
            RenderMode::FastMultiTier,
            swap_ctx,
        );

        let layout = generate_square_population(n, 1056);
        renderer.set_layout(device, queue, &layout, &bank);

        let ref_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.35,
            RenderMode::ReferenceFullHero,
            swap_ctx,
        );
        let ref_stats = renderer.readback_stats(device, queue);

        let fast_rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam,
            0.35,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        let fast_stats = renderer.readback_stats(device, queue);

        let ref_lum = mean_luminance_rgba8(&ref_rgba);
        let fast_lum = mean_luminance_rgba8(&fast_rgba);
        let delta_pct = ((fast_lum - ref_lum).abs() / ref_lum.max(1e-6)) * 100.0;
        let (fg_pixel_count, fg_coverage_pct, fg_ref_lum, fg_fast_lum, fg_delta_pct, fg_core_delta_pct) =
            foreground_luminance_parity_rgba8(&ref_rgba, &fast_rgba, &bg_rgba);
        let psnr_db = compute_psnr_rgba8(&ref_rgba, &fast_rgba, HD_WIDTH, HD_HEIGHT);
        let ssim = compute_ssim_rgba8(&ref_rgba, &fast_rgba, HD_WIDTH, HD_HEIGHT);

        let ref_path = out_dir.join(format!("ref_{n}.png"));
        let fast_path = out_dir.join(format!("fast_{n}.png"));
        let sbs_path = out_dir.join(format!("side_by_side_{n}.png"));
        save_rgba8_png(&ref_path, HD_WIDTH, HD_HEIGHT, &ref_rgba);
        save_rgba8_png(&fast_path, HD_WIDTH, HD_HEIGHT, &fast_rgba);
        let (sbs_w, sbs_h, sbs_rgba) = stitch_side_by_side(&ref_rgba, &fast_rgba, HD_WIDTH, HD_HEIGHT);
        save_rgba8_png(&sbs_path, sbs_w, sbs_h, &sbs_rgba);

        for p in [&ref_path, &fast_path, &sbs_path] {
            saved_pngs.push(p.display().to_string());
        }

        println!(
            "\n[Parity N={n}] vis={} | Fast tiers H/N/C/I={}/{}/{}/{} | full lum_ref={ref_lum:.4} lum_fast={fast_lum:.4} delta={delta_pct:.3}% | fg ({fg_pixel_count} px, {fg_coverage_pct:.1}%) union_delta={fg_delta_pct:.3}% core_delta={fg_core_delta_pct:.3}% | PSNR={psnr_db:.2} dB | SSIM={ssim:.4}",
            fast_stats.visible_people,
            fast_stats.hero_instances,
            fast_stats.near_instances,
            fast_stats.crowd_instances,
            fast_stats.impostor_instances,
        );

        assert!(
            delta_pct < 1.0,
            "Parity gate failed for N={n}: brightness delta {delta_pct:.3}% >= 1.0%"
        );
        assert!(
            ssim > 0.90,
            "Parity gate failed for N={n}: SSIM {ssim:.4} <= 0.90"
        );

        ParityReport {
            n,
            width: HD_WIDTH,
            height: HD_HEIGHT,
            ref_mean_luminance: ref_lum,
            fast_mean_luminance: fast_lum,
            brightness_delta_pct: delta_pct,
            fg_pixel_count,
            fg_coverage_pct,
            fg_ref_mean_luminance: fg_ref_lum,
            fg_fast_mean_luminance: fg_fast_lum,
            fg_brightness_delta_pct: fg_delta_pct,
            fg_core_brightness_delta_pct: fg_core_delta_pct,
            psnr_db,
            ssim,
            ref_stats,
            fast_stats,
            ref_png: ref_path.display().to_string(),
            fast_png: fast_path.display().to_string(),
            side_by_side_png: sbs_path.display().to_string(),
        }
    };

    // N=64 parity camera: spans HeroLod0 + NearLod1 + CrowdLod2.
    let cam_parity_64 = make_camera(
        Vec3::new(0.0, 3.6, 20.0),
        Vec3::new(0.0, 1.0, -2.0),
        48.0,
        HD_WIDTH,
        HD_HEIGHT,
    );
    let parity_64 = run_parity(&mut renderer, 64, cam_parity_64, &mut saved_pngs);

    // N=256 parity camera: spans NearLod1 + CrowdLod2 + ImpostorLod3 so octahedral impostors are verified vs HeroLod0!
    let cam_parity_256 = make_camera(
        Vec3::new(0.0, 8.5, 48.0),
        Vec3::new(0.0, 1.0, -6.0),
        46.0,
        HD_WIDTH,
        HD_HEIGHT,
    );
    let parity_256 = run_parity(&mut renderer, 256, cam_parity_256, &mut saved_pngs);

    // 4. 10,000 Finished People Hero Visuals (`1280x720`).
    let layout_10k = layout_10k_cache.unwrap_or_else(|| generate_square_population(10_000, 1056));
    renderer.set_layout(device, queue, &layout_10k, &bank);
    let swap_ctx = SwapMaskContext::default();

    // 4a. Elevated wide panorama showing all 10,000 people on the sunlit square.
    let cam_overview = make_camera(
        Vec3::new(0.0, 56.0, 148.0),
        Vec3::new(0.0, 0.0, -10.0),
        52.0,
        HD_WIDTH,
        HD_HEIGHT,
    );
    let overview_10k_gpu_ms = measure_renderer_median_ms(
        &renderer,
        device,
        queue,
        &cam_overview,
        RenderMode::FastMultiTier,
    );
    let overview_rgba = renderer.render_frame_rgba8(
        device,
        queue,
        &cam_overview,
        0.5,
        RenderMode::FastMultiTier,
        swap_ctx,
    );
    let overview_10k_stats = renderer.readback_stats(device, queue);
    let overview_path = out_dir.join("crowd_10k_overview.png");
    save_rgba8_png(&overview_path, HD_WIDTH, HD_HEIGHT, &overview_rgba);
    saved_pngs.push(overview_path.display().to_string());
    println!(
        "\n[10k Overview] gpu={overview_10k_gpu_ms:.2}ms | vis={} H/N/C/I={}/{}/{}/{} -> {}",
        overview_10k_stats.visible_people,
        overview_10k_stats.hero_instances,
        overview_10k_stats.near_instances,
        overview_10k_stats.crowd_instances,
        overview_10k_stats.impostor_instances,
        overview_path.display(),
    );

    // 4b. Street-level eye-height (`1.65 m`) view inside the 10k crowd.
    let cam_street = make_camera(
        Vec3::new(0.0, 1.65, 9.2),
        Vec3::new(0.0, 1.35, -30.0),
        50.0,
        HD_WIDTH,
        HD_HEIGHT,
    );
    let street_10k_gpu_ms = measure_renderer_median_ms(
        &renderer,
        device,
        queue,
        &cam_street,
        RenderMode::FastMultiTier,
    );
    let street_rgba = renderer.render_frame_rgba8(
        device,
        queue,
        &cam_street,
        0.5,
        RenderMode::FastMultiTier,
        swap_ctx,
    );
    let street_10k_stats = renderer.readback_stats(device, queue);
    let street_path = out_dir.join("crowd_10k_street_level.png");
    save_rgba8_png(&street_path, HD_WIDTH, HD_HEIGHT, &street_rgba);
    saved_pngs.push(street_path.display().to_string());
    println!(
        "[10k Street]   gpu={street_10k_gpu_ms:.2}ms | vis={} H/N/C/I={}/{}/{}/{} -> {}",
        street_10k_stats.visible_people,
        street_10k_stats.hero_instances,
        street_10k_stats.near_instances,
        street_10k_stats.crowd_instances,
        street_10k_stats.impostor_instances,
        street_path.display(),
    );

    // 4c. 2.0 m close-up on the hero finished person at (0, 0, 0) with 10k crowd behind.
    let cam_closeup = make_camera(
        Vec3::new(0.24, 1.44, 2.02),
        Vec3::new(0.0, 1.32, 0.0),
        42.0,
        HD_WIDTH,
        HD_HEIGHT,
    );
    let closeup_10k_gpu_ms = measure_renderer_median_ms(
        &renderer,
        device,
        queue,
        &cam_closeup,
        RenderMode::FastMultiTier,
    );
    let closeup_rgba = renderer.render_frame_rgba8(
        device,
        queue,
        &cam_closeup,
        0.0,
        RenderMode::FastMultiTier,
        swap_ctx,
    );
    let closeup_10k_stats = renderer.readback_stats(device, queue);
    let closeup_path = out_dir.join("crowd_10k_hero_closeup.png");
    save_rgba8_png(&closeup_path, HD_WIDTH, HD_HEIGHT, &closeup_rgba);
    saved_pngs.push(closeup_path.display().to_string());
    println!(
        "[10k Close-Up] gpu={closeup_10k_gpu_ms:.2}ms | vis={} H/N/C/I={}/{}/{}/{} -> {}",
        closeup_10k_stats.visible_people,
        closeup_10k_stats.hero_instances,
        closeup_10k_stats.near_instances,
        closeup_10k_stats.crowd_instances,
        closeup_10k_stats.impostor_instances,
        closeup_path.display(),
    );

    println!("\n### Hardware TIMESTAMP_QUERY Pass Isolation (`1280x720`, 10,000 people)");
    let pass_isolation_10k = vec![
        isolate_view_passes(&renderer, device, queue, "overview", &cam_overview),
        isolate_view_passes(&renderer, device, queue, "street", &cam_street),
        isolate_view_passes(&renderer, device, queue, "closeup", &cam_closeup),
    ];

    // Fill-vs-vertex tripwire: compare closeup @ 1280x720 vs 640x360 (4x fewer pixels).
    renderer.resize(device, WALK_WIDTH, WALK_HEIGHT);
    let cam_closeup_half = make_camera(
        Vec3::new(0.24, 1.44, 2.02),
        Vec3::new(0.0, 1.32, 0.0),
        42.0,
        WALK_WIDTH,
        WALK_HEIGHT,
    );
    let closeup_half_ms = measure_renderer_median_ms(
        &renderer,
        device,
        queue,
        &cam_closeup_half,
        RenderMode::FastMultiTier,
    );
    println!(
        "  [Fill-vs-Vert tripwire] closeup 1280x720={closeup_10k_gpu_ms:.2}ms vs 640x360={closeup_half_ms:.2}ms (ratio={:.2}x)",
        closeup_10k_gpu_ms / closeup_half_ms.max(1e-4),
    );

    // 5. 24-Frame Walk-In Sequence (`100 m -> 1.6 m` through 10,000 people @ 640x360 + 1920x720 strip).
    renderer.resize(device, WALK_WIDTH, WALK_HEIGHT);
    let mut walk_frames_rgba: Vec<Vec<u8>> = Vec::with_capacity(24);
    let mut walk_reports: Vec<WalkFrameReport> = Vec::with_capacity(24);
    let mut prev_lum: Option<f64> = None;
    let mut max_adj_jump_pct = 0.0_f64;

    println!("\n### 24-Frame Walk-In Sequence (`100 m -> 1.6 m`, `640x360`, 10,000 people @ 24 fps)");
    println!("| Frame | z (m) | Hero Tier | Blend t | Mean Lum | Adj Jump % | GPU ms | H/N/C/I |");
    println!("|---:|---:|---|---:|---:|---:|---:|---|");

    for (frame_idx, &z_m) in WALKIN_DISTANCES_M.iter().enumerate() {
        let time_s = frame_idx as f32 / 24.0;
        // Gently lower eye height from 1.9 m far out down to 1.50 m right in front of the hero.
        let t_eye = ((z_m - 1.6) / (100.0 - 1.6)).clamp(0.0, 1.0);
        let cam_y = 1.50 + 0.45 * t_eye;
        let target_y = 1.32 - 0.12 * t_eye;
        let cam_walk = make_camera(
            Vec3::new(0.0, cam_y, z_m),
            Vec3::new(0.0, target_y, 0.0),
            50.0,
            WALK_WIDTH,
            WALK_HEIGHT,
        );

        let timing = renderer.render_frame_timed(
            device,
            queue,
            &cam_walk,
            time_s,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        let rgba = renderer.render_frame_rgba8(
            device,
            queue,
            &cam_walk,
            time_s,
            RenderMode::FastMultiTier,
            swap_ctx,
        );
        let stats = renderer.readback_stats(device, queue);

        let mean_lum = mean_luminance_rgba8(&rgba);
        let adj_jump = match prev_lum {
            Some(pl) => ((mean_lum - pl).abs() / pl.max(1e-6)) * 100.0,
            None => 0.0,
        };
        if frame_idx > 0 {
            max_adj_jump_pct = max_adj_jump_pct.max(adj_jump);
        }
        prev_lum = Some(mean_lum);

        let hero_dist = (z_m * z_m + (cam_y - 0.92) * (cam_y - 0.92)).sqrt();
        let hero_blend = policy.evaluate_crossfade(hero_dist);
        let tier_label = match hero_blend.secondary_tier {
            Some(sec) => format!("{}->{}", tier_name(hero_blend.primary_tier), tier_name(sec)),
            None => tier_name(hero_blend.primary_tier).to_string(),
        };

        let frame_path = out_dir.join(format!("walk_{frame_idx:02}.png"));
        save_rgba8_png(&frame_path, WALK_WIDTH, WALK_HEIGHT, &rgba);
        saved_pngs.push(frame_path.display().to_string());
        walk_frames_rgba.push(rgba);

        println!(
            "| {frame_idx:>2} | {z_m:>5.1} | {tier_label:<22} | {:>7.3} | {mean_lum:>8.4} | {adj_jump:>10.2}% | {:>6.2} | {}/{}/{}/{} |",
            hero_blend.blend_t,
            timing.gpu_ms,
            stats.hero_instances,
            stats.near_instances,
            stats.crowd_instances,
            stats.impostor_instances,
        );

        walk_reports.push(WalkFrameReport {
            frame: frame_idx,
            z_m,
            time_s,
            hero_tier: tier_name(hero_blend.primary_tier).to_string(),
            hero_secondary_tier: hero_blend.secondary_tier.map(|t| tier_name(t).to_string()),
            hero_blend_t: hero_blend.blend_t,
            mean_luminance: mean_lum,
            adj_luminance_jump_pct: adj_jump,
            gpu_ms: timing.gpu_ms,
            visible_people: stats.visible_people,
            hero_instances: stats.hero_instances,
            near_instances: stats.near_instances,
            crowd_instances: stats.crowd_instances,
            impostor_instances: stats.impostor_instances,
            png_path: frame_path.display().to_string(),
        });
    }

    let (strip_w, strip_h, strip_rgba) =
        stitch_contact_sheet_6x4(&walk_frames_rgba, WALK_WIDTH, WALK_HEIGHT);
    assert_eq!((strip_w, strip_h), (1920, 720));
    let strip_path = out_dir.join("walk_24_strip.png");
    save_rgba8_png(&strip_path, strip_w, strip_h, &strip_rgba);
    saved_pngs.push(strip_path.display().to_string());
    println!(
        "\n[Walk-In 24] max adjacent-frame brightness jump = {max_adj_jump_pct:.2}% | strip saved -> {}",
        strip_path.display()
    );
    assert!(
        max_adj_jump_pct < 12.0,
        "24-frame walk-in brightness jump spike detected: {max_adj_jump_pct:.2}%"
    );

    // 6. Write complete metrics.json.
    let report = GateMetricsReport {
        adapter: adapter_summary,
        resolution_hd: [HD_WIDTH, HD_HEIGHT],
        archetype_count: bank.len(),
        archetype_build_ms,
        impostor_bake_ms: renderer.impostor_atlas().bake_ms,
        impostor_vram_bytes: renderer.impostor_atlas().vram_bytes,
        pose_atlas_bytes: renderer.pose_atlas_bytes(),
        unified_3d_mesh_bytes: renderer.total_3d_mesh_bytes(),
        instance_buffers_bytes: renderer.instance_buffers_bytes(),
        instances_3d_bytes: renderer.instances_3d_bytes(),
        pending_3d_bytes: renderer.pending_3d_bytes(),
        archetypes: archetype_summaries,
        scaling_sweep: scaling_rows,
        overview_10k_gpu_ms,
        overview_10k_stats,
        street_10k_gpu_ms,
        street_10k_stats,
        closeup_10k_gpu_ms,
        closeup_10k_stats,
        pass_isolation_10k,
        pga_10k_zero_readback_ms: pga_10k_ms,
        parity_64,
        parity_256,
        walk_24_max_adj_brightness_jump_pct: max_adj_jump_pct,
        walk_24_strip_png: strip_path.display().to_string(),
        walk_24_frames: walk_reports,
        saved_pngs,
        cpu_sim_note: "CPU Sim ms measures real per-frame CrowdLodPolicy hysteresis + gait-phase + CrowdPersonGpu update for N people in foreplay-render (foreplay-motion CrowdVitalsSoA/CrowdInstinctBank lives in S1 crate; zero Cargo.toml edits per S4 license/disjoint policy).".to_string(),
    };

    let metrics_path = out_dir.join("metrics.json");
    let json = serde_json::to_string_pretty(&report).expect("serialize metrics.json");
    fs::write(&metrics_path, json)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", metrics_path.display()));

    println!(
        "\n[DONE] Saved {} PNGs + {} (zero GPU buffer reallocs = {})",
        report.saved_pngs.len(),
        metrics_path.display(),
        renderer.gpu_buffer_realloc_count(),
    );
}
