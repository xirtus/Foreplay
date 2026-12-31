// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end zero-readback G7 live GPU crowd closure gate.
//!
//! Chains on ONE single `wgpu::CommandEncoder`:
//! `InstinctCrowdGpuRunner` (`FPINST04` 136-dim, uncond & FiLM `superhero`/`martial`)
//! -> `InstinctSkinPalettePass` (`32`-slot compact `GENNY`, auto-matched via `from_runner`)
//! -> `CrowdRenderer::encode_frame_to_view` (external `wgpu::TextureView`, zero mid-frame readbacks).
//!
//! Run with:
//! ```bash
//! cargo run -p foreplay-render --release --example g7_live_crowd_gate -- \
//!   --model /tmp/instinct-open-weights/instinct_fpinst04_512_qat.fpinst04 \
//!   --out-dir /tmp/g7-live-crowd-gate
//! ```

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_persona::crowd_archetype::FinishedArchetypeBank;
use foreplay_persona::crowd_lod::{SwapMaskContext, generate_square_population};
use foreplay_render::PerspectiveCamera3D;
use foreplay_render::crowd_renderer::{
    CrowdPassMask, CrowdPersonGpu, CrowdRenderer, CrowdRendererConfig, RenderMode,
};
use foreplay_render::instinct_crowd_gpu::{
    FPINST04_FLAG_HAS_ADAPTERS, FPINST04_FLAG_PHASE_CONTACT_AUX, FPINST04_MAGIC, FPINST04_VERSION,
    INSTINCT_AUX_DIM, INSTINCT_IN_DIM, INSTINCT_OUT_DIM, INSTINCT_STYLE_DIM, INSTINCT_STYLE_RANK,
    InstinctCrowdGpuRunner, InstinctGpuNetwork, StyleVector, WeightFormat,
};
use foreplay_render::instinct_skin_palette::{
    GENNY_UNIQUE_SLOTS, INSTINCT_POSE_DIM_FPINST04, InstinctSkinPalettePass, PaletteBoneMap,
};
use foreplay_render::wgpu_backend::WgpuRenderDevice;
use image::{RgbaImage, imageops};

const DEFAULT_MODEL_PATH: &str = "/tmp/instinct-open-weights/instinct_fpinst04_512_qat.fpinst04";
const DEFAULT_OUT_DIR: &str = "/tmp/g7-live-crowd-gate";
const FRAME_WIDTH: u32 = 960;
const FRAME_HEIGHT: u32 = 540;
const ARCHETYPE_COUNT: usize = 4;
const CROWD_COUNT: usize = 6;
const RUNNER_CAPACITY: usize = 64;

const STYLE_UNCOND: StyleVector = [0.0; INSTINCT_STYLE_DIM];
const STYLE_SUPERHERO: StyleVector = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
const STYLE_MARTIAL: StyleVector = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

struct CliArgs {
    model_path: PathBuf,
    out_dir: PathBuf,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut model_path = PathBuf::from(DEFAULT_MODEL_PATH);
    let mut out_dir = PathBuf::from(DEFAULT_OUT_DIR);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --model".to_string())?;
                model_path = PathBuf::from(value);
            }
            "--out-dir" => {
                let value = args
                    .next()
                    .ok_or_else(|| "missing value for --out-dir".to_string())?;
                out_dir = PathBuf::from(value);
            }
            "--help" | "-h" => {
                println!(
                    "Usage: g7_live_crowd_gate [--model <path.fpinst04>] [--out-dir <dir>]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }
    Ok(CliArgs {
        model_path,
        out_dir,
    })
}

fn build_synthetic_fpinst04_bytes() -> Vec<u8> {
    let dims = [INSTINCT_IN_DIM, 128, 128, INSTINCT_POSE_DIM_FPINST04];
    let flags = FPINST04_FLAG_HAS_ADAPTERS | FPINST04_FLAG_PHASE_CONTACT_AUX;
    let mut bytes = FPINST04_MAGIC.to_vec();
    bytes.extend(FPINST04_VERSION.to_le_bytes());
    bytes.extend(flags.to_le_bytes());
    bytes.extend((dims.len() as u32).to_le_bytes());
    for d in dims {
        bytes.extend((d as u32).to_le_bytes());
    }
    bytes.extend((INSTINCT_OUT_DIM as u32).to_le_bytes());
    bytes.extend((INSTINCT_AUX_DIM as u32).to_le_bytes());
    bytes.extend(144u32.to_le_bytes());

    let src = b"synthetic-g7-fallback";
    bytes.extend((src.len() as u32).to_le_bytes());
    bytes.extend(src);
    let meta = br#"{"fallback":true,"phase_contact_aux":true}"#;
    bytes.extend((meta.len() as u32).to_le_bytes());
    bytes.extend(meta);

    let mean = std::iter::repeat_n(0.0_f32, INSTINCT_IN_DIM);
    let scale = std::iter::repeat_n(1.0_f32, INSTINCT_IN_DIM);
    bytes.extend(mean.chain(scale).flat_map(f32::to_le_bytes));

    for (li, pair) in dims.windows(2).enumerate() {
        let (in_d, out_d) = (pair[0], pair[1]);
        for row in 0..out_d {
            for col in 0..in_d {
                let w: f32 = if col == (row * 5 + li * 3 + 1) % in_d {
                    0.38
                } else if col == (row * 7 + li * 2) % in_d {
                    -0.24
                } else {
                    0.0
                };
                bytes.extend(w.to_le_bytes());
            }
        }
        for row in 0..out_d {
            let b: f32 = if li == 2 && row < INSTINCT_OUT_DIM {
                let j = row / 6;
                let c = row % 6;
                let ang = (j as f32 * 0.37 + 0.25).sin() * 0.85;
                match c {
                    0 => ang.cos(),
                    2 => ang.sin(),
                    4 => 1.0,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            bytes.extend(b.to_le_bytes());
        }
    }

    bytes.extend((INSTINCT_STYLE_RANK as u32).to_le_bytes());
    bytes.extend((INSTINCT_STYLE_DIM as u32).to_le_bytes());
    for (li, &h_out) in dims[1..3].iter().enumerate() {
        for r in 0..INSTINCT_STYLE_RANK {
            for d in 0..INSTINCT_STYLE_DIM {
                let v = ((r * 13 + d * 7 + li * 5) % 11) as f32 * 0.09 - 0.35;
                bytes.extend(v.to_le_bytes());
            }
        }
        for r in 0..INSTINCT_STYLE_RANK {
            for j in 0..h_out {
                let v = (((r * 19 + j * 3 + li) % 17) as f32 - 8.0) * 0.05;
                bytes.extend(v.to_le_bytes());
            }
        }
        for r in 0..INSTINCT_STYLE_RANK {
            for j in 0..h_out {
                let v = (((r * 23 + j * 5 + li * 2) % 19) as f32 - 9.0) * 0.07;
                bytes.extend(v.to_le_bytes());
            }
        }
    }
    bytes
}

fn load_model(path: &Path) -> Result<(InstinctGpuNetwork, &'static str), String> {
    if path.exists() {
        let net = InstinctGpuNetwork::from_file(path, WeightFormat::Fp16Packed)?;
        Ok((net, "real_trained"))
    } else {
        eprintln!(
            "WARNING: model not found at {}; using synthetic FPINST04 fallback",
            path.display()
        );
        let bytes = build_synthetic_fpinst04_bytes();
        let net = InstinctGpuNetwork::from_bytes(&bytes, WeightFormat::Fp16Packed)?;
        Ok((net, "synthetic_fallback"))
    }
}

fn build_crowd_inputs() -> Vec<[f32; INSTINCT_IN_DIM]> {
    // Realistic hip-relative 18-D effector targets matching FPINST04 training layout:
    // [LHand, RHand, LFoot, RFoot, Head, UpDir].
    (0..CROWD_COUNT)
        .map(|i| {
            let phase = (i as f32) * std::f32::consts::TAU / (CROWD_COUNT as f32);
            let s = phase.sin();
            let c = phase.cos();
            [
                0.28 + 0.08 * s,
                0.05 + 0.10 * c,
                0.16 + 0.18 * s,
                -0.28 - 0.08 * s,
                0.05 - 0.10 * c,
                0.16 - 0.18 * s,
                0.13,
                -0.95 + 0.07 * s.max(0.0),
                0.20 * s,
                -0.13,
                -0.95 + 0.07 * (-s).max(0.0),
                -0.20 * s,
                0.02 * c,
                0.62 + 0.02 * (2.0 * phase).sin(),
                0.09 + 0.03 * c,
                0.02 * c,
                0.985,
                -0.02,
            ]
        })
        .collect()
}

fn build_crowd_people(
    bank: &FinishedArchetypeBank,
    renderer: &CrowdRenderer,
    live_tagged: bool,
) -> Vec<CrowdPersonGpu> {
    let layout = generate_square_population(CROWD_COUNT, 2107);
    let placements: [([f32; 4], f32); CROWD_COUNT] = [
        ([-1.55, 0.0, 0.35, 0.28], 1.0),
        ([0.0, 0.0, 0.15, 0.0], 1.0),
        ([1.55, 0.0, 0.35, -0.28], 1.0),
        ([-0.95, 0.0, -1.55, 0.18], 1.0),
        ([0.95, 0.0, -1.55, -0.18], 1.0),
        ([0.0, 0.0, -2.55, 0.05], 1.0),
    ];

    layout
        .people
        .iter()
        .take(CROWD_COUNT)
        .enumerate()
        .map(|(i, desc)| {
            let mut p = CrowdPersonGpu::from_descriptor(desc, bank, renderer.impostor_atlas());
            let (pos_yaw, scale) = placements[i];
            p.world_pos_yaw = pos_yaw;
            p.scale_phase_seed[0] = scale;
            p.scale_phase_seed[1] = scale;
            p.scale_phase_seed[2] = (i as f32) * 0.17;
            p.with_live_pose_slot(if live_tagged { Some(i as u32) } else { None })
        })
        .collect()
}

fn readback_texture_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, String> {
    let unpadded_bpr = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("g7_gate_readback_staging"),
        size: u64::from(padded_bpr) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("g7_gate_readback_copy"),
    });
    enc.copy_texture_to_buffer(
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
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| format!("device.poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|_| "readback channel closed".to_string())?
        .map_err(|e| format!("map_async failed: {e:?}"))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("get_mapped_range failed: {e}"))?;
    let mut out = Vec::with_capacity((unpadded_bpr * height) as usize);
    for row in 0..height as usize {
        let start = row * padded_bpr as usize;
        out.extend_from_slice(&mapped[start..start + unpadded_bpr as usize]);
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}

fn readback_timestamps(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    qs: &wgpu::QuerySet,
    resolve_buf: &wgpu::Buffer,
    read_buf: &wgpu::Buffer,
    period_ns: f32,
) -> Result<[f64; 4], String> {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("g7_gate_ts_resolve"),
    });
    enc.resolve_query_set(qs, 0..4, resolve_buf, 0);
    enc.copy_buffer_to_buffer(resolve_buf, 0, read_buf, 0, 32);
    queue.submit(Some(enc.finish()));

    let slice = read_buf.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| format!("timestamp poll failed: {e:?}"))?;
    rx.recv()
        .map_err(|_| "timestamp channel closed".to_string())?
        .map_err(|e| format!("timestamp map_async failed: {e:?}"))?;
    let mapped = slice
        .get_mapped_range()
        .map_err(|e| format!("timestamp get_mapped_range failed: {e}"))?;
    let ticks: &[u64] = bytemuck::cast_slice(&mapped[..32]);
    let ns_to_ms = f64::from(period_ns) * 1e-6;
    let delta = |a: u64, b: u64| if b >= a { (b - a) as f64 * ns_to_ms } else { 0.0 };
    let total_ms = delta(ticks[0], ticks[3]);
    let runner_ms = delta(ticks[0], ticks[1]);
    let palette_ms = delta(ticks[1], ticks[2]);
    let render_ms = delta(ticks[2], ticks[3]);
    drop(mapped);
    read_buf.unmap();
    Ok([total_ms, runner_ms, palette_ms, render_ms])
}

fn frame_stats(rgba: &[u8]) -> (f64, f64) {
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let px = (rgba.len() / 4).max(1) as f64;
    for c in rgba.chunks_exact(4) {
        let luma = (0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]))
            / 255.0;
        sum += luma;
        sum_sq += luma * luma;
    }
    let mean = sum / px;
    let var = (sum_sq / px - mean * mean).max(0.0);
    (mean, var.sqrt())
}

fn diff_pixels(a: &[u8], b: &[u8]) -> (usize, f64) {
    let mut changed = 0usize;
    let mut max_ch = 0u8;
    let mut sum_abs = 0.0_f64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let dr = pa[0].abs_diff(pb[0]);
        let dg = pa[1].abs_diff(pb[1]);
        let db = pa[2].abs_diff(pb[2]);
        let m = dr.max(dg).max(db);
        if m > 0 {
            changed += 1;
        }
        max_ch = max_ch.max(m);
        sum_abs += f64::from(dr) + f64::from(dg) + f64::from(db);
    }
    let _ = max_ch;
    let mae = sum_abs / (a.len() as f64 * 0.75).max(1.0);
    (changed, mae)
}

fn save_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let img = RgbaImage::from_raw(width, height, rgba.to_vec())
        .ok_or_else(|| format!("invalid image buffer for {}", path.display()))?;
    img.save(path)
        .map_err(|e| format!("failed to save {}: {e}", path.display()))
}

struct GateFrame {
    rgba: Vec<u8>,
    wall_ms: f64,
    runner_ts_ms: Option<[f64; 4]>,
    encoder_ts_ms: Option<[f64; 4]>,
}

#[allow(clippy::too_many_arguments)]
fn run_single_encoder_mode(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    runner: &mut InstinctCrowdGpuRunner,
    palette: &InstinctSkinPalettePass,
    renderer: &CrowdRenderer,
    ext_tex: &wgpu::Texture,
    ext_view: &wgpu::TextureView,
    cam: &PerspectiveCamera3D,
    inputs: &[[f32; INSTINCT_IN_DIM]],
    style: Option<&StyleVector>,
    ts_res: Option<(&wgpu::QuerySet, &wgpu::Buffer, &wgpu::Buffer, f32)>,
    label: &str,
) -> Result<GateFrame, String> {
    if let Some(sv) = style {
        runner.set_style_broadcast(queue, sv)?;
    } else {
        runner.clear_style(queue);
    }
    runner.upload_inputs_reuse(queue, inputs);

    // Pure zero-readback single command encoder: runner -> palette -> CrowdRenderer::encode_frame_to_view.
    let t0 = Instant::now();
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some(label),
    });
    if let Some((qs, _, _, _)) = ts_res {
        enc.write_timestamp(qs, 0);
    }
    runner.dispatch(&mut enc, CROWD_COUNT);
    if let Some((qs, _, _, _)) = ts_res {
        enc.write_timestamp(qs, 1);
    }
    palette.encode(queue, &mut enc, CROWD_COUNT);
    if let Some((qs, _, _, _)) = ts_res {
        enc.write_timestamp(qs, 2);
    }
    renderer.encode_frame_to_view(
        &mut enc,
        queue,
        cam,
        0.0,
        RenderMode::ReferenceFullHero,
        SwapMaskContext::default(),
        CrowdPassMask::ALL,
        ext_view,
    );
    if let Some((qs, _, _, _)) = ts_res {
        enc.write_timestamp(qs, 3);
    }
    queue.submit(Some(enc.finish()));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| format!("single-encoder poll failed: {e:?}"))?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    // Resolve GPU pass timestamps AFTER the timed submission completes.
    let runner_ts_ms = runner.resolve_and_read_timestamps_ms(device, queue)?;
    let encoder_ts_ms = if let Some((qs, res_buf, rb_buf, period_ns)) = ts_res {
        Some(readback_timestamps(
            device, queue, qs, res_buf, rb_buf, period_ns,
        )?)
    } else {
        None
    };

    // Capture PNG proof outside the timed encoder so zero readbacks occur mid-frame.
    let rgba = readback_texture_rgba8(device, queue, ext_tex, FRAME_WIDTH, FRAME_HEIGHT)?;
    Ok(GateFrame {
        rgba,
        wall_ms,
        runner_ts_ms,
        encoder_ts_ms,
    })
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("failed to create {}: {e}", args.out_dir.display()))?;

    let render_dev = WgpuRenderDevice::new_or_fallback();
    let (device, queue) = match (render_dev.device(), render_dev.queue()) {
        (Some(d), Some(q)) => (d, q),
        _ => return Err("hardware Metal/wgpu device required for g7_live_crowd_gate".to_string()),
    };
    let val_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

    let has_ts_inside_encoders = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
        && device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

    let ts_resources = if has_ts_inside_encoders {
        let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("g7_gate_encoder_ts"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        });
        let res_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g7_gate_ts_resolve"),
            size: 32,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("g7_gate_ts_readback"),
            size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Some((qs, res_buf, rb_buf, queue.get_timestamp_period()))
    } else {
        None
    };

    let (net, model_source) = load_model(&args.model_path)?;
    let mut runner = InstinctCrowdGpuRunner::new(device, queue, &net, RUNNER_CAPACITY)?;
    if !runner.supports_gpu_film() {
        return Err("loaded model does not support GPU FiLM adapters".to_string());
    }

    let genny_map = PaletteBoneMap::genny_default()?;
    let palette = InstinctSkinPalettePass::from_runner(
        device,
        queue,
        &runner,
        std::slice::from_ref(&genny_map),
    )?;
    if palette.input_out_dim() != runner.output_dim() {
        return Err(format!(
            "palette input_out_dim ({}) != runner output_dim ({})",
            palette.input_out_dim(),
            runner.output_dim()
        ));
    }
    if palette.slot_stride() != GENNY_UNIQUE_SLOTS {
        return Err(format!(
            "unexpected GENNY slot_stride ({})",
            palette.slot_stride()
        ));
    }

    let bank = FinishedArchetypeBank::build(ARCHETYPE_COUNT);
    let pose_atlas = bank.build_pose_atlas();
    let cfg = CrowdRendererConfig {
        width: FRAME_WIDTH,
        height: FRAME_HEIGHT,
        max_people: CROWD_COUNT,
        ..CrowdRendererConfig::default()
    };
    let mut renderer = CrowdRenderer::new(device, queue, &bank, &pose_atlas, cfg)?;
    let ext_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("g7_external_output_color"),
        size: wgpu::Extent3d {
            width: FRAME_WIDTH,
            height: FRAME_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: cfg.color_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let ext_view = ext_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut cam = PerspectiveCamera3D::new(
        Vec3::new(0.0, 1.55, 5.15),
        42.0,
        FRAME_WIDTH as f32 / FRAME_HEIGHT as f32,
    );
    cam.near = 0.15;
    cam.far = 400.0;
    cam.look_at(Vec3::new(0.0, 0.90, -0.35), Vec3::Y);

    let inputs = build_crowd_inputs();
    let baked_people = build_crowd_people(&bank, &renderer, false);
    let live_people = build_crowd_people(&bank, &renderer, true);

    // 1. Baked baseline (untagged people, external view).
    renderer.clear_live_skin_palette(device, queue);
    renderer.set_population(device, queue, &baked_people);
    let mut enc_baked = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("g7_baked_baseline_enc"),
    });
    renderer.encode_frame_to_view(
        &mut enc_baked,
        queue,
        &cam,
        0.0,
        RenderMode::ReferenceFullHero,
        SwapMaskContext::default(),
        CrowdPassMask::ALL,
        &ext_view,
    );
    queue.submit(Some(enc_baked.finish()));
    let baked_rgba = readback_texture_rgba8(device, queue, &ext_tex, FRAME_WIDTH, FRAME_HEIGHT)?;

    // 2. Live zero-readback single-encoder chain: uncond, FiLM superhero, FiLM martial.
    renderer.set_population(device, queue, &live_people);
    renderer.set_live_skin_palette(device, queue, &palette);
    let ts_ref = ts_resources
        .as_ref()
        .map(|(q, r, b, p)| (q, r, b, *p));

    // Warmup once so shader caches & power states stabilize before timing.
    let _ = run_single_encoder_mode(
        device,
        queue,
        &mut runner,
        &palette,
        &renderer,
        &ext_tex,
        &ext_view,
        &cam,
        &inputs,
        None,
        ts_ref,
        "g7_warmup_single_enc",
    )?;

    let uncond = run_single_encoder_mode(
        device,
        queue,
        &mut runner,
        &palette,
        &renderer,
        &ext_tex,
        &ext_view,
        &cam,
        &inputs,
        Some(&STYLE_UNCOND),
        ts_ref,
        "g7_live_uncond_single_enc",
    )?;
    let superhero = run_single_encoder_mode(
        device,
        queue,
        &mut runner,
        &palette,
        &renderer,
        &ext_tex,
        &ext_view,
        &cam,
        &inputs,
        Some(&STYLE_SUPERHERO),
        ts_ref,
        "g7_live_superhero_single_enc",
    )?;
    let martial = run_single_encoder_mode(
        device,
        queue,
        &mut runner,
        &palette,
        &renderer,
        &ext_tex,
        &ext_view,
        &cam,
        &inputs,
        Some(&STYLE_MARTIAL),
        ts_ref,
        "g7_live_martial_single_enc",
    )?;

    // Verify zero validation errors across all passes.
    if let Some(err) = pollster::block_on(val_scope.pop()) {
        return Err(format!("wgpu validation error detected: {err}"));
    }

    // Verify non-black frames and real pixel diffs across baked, live uncond, and FiLM styles.
    let (baked_mean, baked_std) = frame_stats(&baked_rgba);
    let (uncond_mean, uncond_std) = frame_stats(&uncond.rgba);
    let (hero_mean, hero_std) = frame_stats(&superhero.rgba);
    let (martial_mean, martial_std) = frame_stats(&martial.rgba);

    let (diff_baked_uncond, mae_baked_uncond) = diff_pixels(&baked_rgba, &uncond.rgba);
    let (diff_uncond_hero, mae_uncond_hero) = diff_pixels(&uncond.rgba, &superhero.rgba);
    let (diff_uncond_martial, mae_uncond_martial) = diff_pixels(&uncond.rgba, &martial.rgba);
    let (diff_hero_martial, mae_hero_martial) = diff_pixels(&superhero.rgba, &martial.rgba);

    for (name, mean, std) in [
        ("baked", baked_mean, baked_std),
        ("uncond", uncond_mean, uncond_std),
        ("superhero", hero_mean, hero_std),
        ("martial", martial_mean, martial_std),
    ] {
        if !(mean > 0.05 && std > 0.02) {
            return Err(format!(
                "frame {name} failed non-black check (mean={mean:.4}, std={std:.4})"
            ));
        }
    }
    if diff_baked_uncond == 0 || diff_uncond_hero == 0 || diff_uncond_martial == 0 || diff_hero_martial == 0 {
        return Err(format!(
            "expected non-zero pixel diffs: baked_vs_uncond={diff_baked_uncond} uncond_vs_hero={diff_uncond_hero} uncond_vs_martial={diff_uncond_martial} hero_vs_martial={diff_hero_martial}"
        ));
    }

    // Save PNG proofs + side-by-side triptych (`uncond | superhero | martial`).
    let baked_path = args.out_dir.join("g7_baked.png");
    let uncond_path = args.out_dir.join("g7_live_uncond.png");
    let hero_path = args.out_dir.join("g7_live_superhero.png");
    let martial_path = args.out_dir.join("g7_live_martial.png");
    let triptych_path = args.out_dir.join("g7_live_triptych.png");

    save_png(&baked_path, FRAME_WIDTH, FRAME_HEIGHT, &baked_rgba)?;
    save_png(&uncond_path, FRAME_WIDTH, FRAME_HEIGHT, &uncond.rgba)?;
    save_png(&hero_path, FRAME_WIDTH, FRAME_HEIGHT, &superhero.rgba)?;
    save_png(&martial_path, FRAME_WIDTH, FRAME_HEIGHT, &martial.rgba)?;

    let panel_w = FRAME_WIDTH / 2;
    let panel_h = FRAME_HEIGHT / 2;
    let mut triptych = RgbaImage::new(panel_w * 3, panel_h);
    for (idx, rgba) in [&uncond.rgba, &superhero.rgba, &martial.rgba]
        .into_iter()
        .enumerate()
    {
        let src = RgbaImage::from_raw(FRAME_WIDTH, FRAME_HEIGHT, rgba.clone())
            .ok_or_else(|| "triptych image buffer invalid".to_string())?;
        let resized = imageops::resize(&src, panel_w, panel_h, imageops::FilterType::Triangle);
        imageops::overlay(&mut triptych, &resized, i64::from(panel_w * idx as u32), 0);
    }
    triptych
        .save(&triptych_path)
        .map_err(|e| format!("failed to save {}: {e}", triptych_path.display()))?;

    println!(
        "g7_live_crowd_gate PASS | model_source={model_source} path={} dim={} format={} slots={} agents={CROWD_COUNT} res={FRAME_WIDTH}x{FRAME_HEIGHT} ts_runner={} ts_encoder={has_ts_inside_encoders} validation_errors=0",
        args.model_path.display(),
        runner.output_dim(),
        net.format().as_str(),
        palette.slot_stride(),
        runner.supports_timestamps(),
    );
    for (name, frame) in [
        ("uncond", &uncond),
        ("superhero", &superhero),
        ("martial", &martial),
    ] {
        let runner_str = frame
            .runner_ts_ms
            .map(|t| format!("runner_ms={:.3}(l0={:.3},l1={:.3},l2={:.3})", t[0], t[1], t[2], t[3]))
            .unwrap_or_else(|| "runner_ms=n/a".to_string());
        let enc_str = frame
            .encoder_ts_ms
            .map(|t| {
                format!(
                    "enc_gpu_ms={:.3}(run={:.3},pal={:.3},ren={:.3})",
                    t[0], t[1], t[2], t[3]
                )
            })
            .unwrap_or_else(|| "enc_gpu_ms=n/a".to_string());
        println!(
            "  mode={name:<9} wall_ms={:.3} {runner_str} {enc_str}",
            frame.wall_ms
        );
    }
    println!(
        "  luma(baked={baked_mean:.3}/{baked_std:.3}, uncond={uncond_mean:.3}/{uncond_std:.3}, hero={hero_mean:.3}/{hero_std:.3}, martial={martial_mean:.3}/{martial_std:.3})"
    );
    println!(
        "  diff_px(baked_vs_uncond={diff_baked_uncond} mae={mae_baked_uncond:.3}, uncond_vs_hero={diff_uncond_hero} mae={mae_uncond_hero:.3}, uncond_vs_martial={diff_uncond_martial} mae={mae_uncond_martial:.3}, hero_vs_martial={diff_hero_martial} mae={mae_hero_martial:.3})"
    );
    println!("  png={}", baked_path.display());
    println!("  png={}", uncond_path.display());
    println!("  png={}", hero_path.display());
    println!("  png={}", martial_path.display());
    println!("  png={}", triptych_path.display());
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("g7_live_crowd_gate FAIL: {err}");
        std::process::exit(1);
    }
}
