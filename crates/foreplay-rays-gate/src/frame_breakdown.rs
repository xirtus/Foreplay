//! Where a Rays House frame's time goes, measured with GPU timestamps.
//!
//! Two subjects:
//! 1. The full unified renderer with every Rays House feature on (the gate's scene, at any
//!    size): per-stage GPU times from [`RayPipeline`]'s timestamp marks, the unified
//!    renderer's own encoders (geometry, lighting, Rays House seam, tonemap) from
//!    `profile_frame`, and CPU times for submitting the frame and for waiting until the
//!    GPU finished it.
//! 2. The gate's 1080p bench (wavefront ReSTIR PT/PG at 960x540 plus the ForeplaySR
//!    upscale to 1920x1080): GPU time of each half.
//!
//! The CPU clock is passed in, because SexOS's `Instant` only counts whole milliseconds;
//! its gates program passes a calibrated TSC clock.

use std::collections::BTreeMap;

use bevy_math::{Mat4, Vec3};
use foreplay_render::gpu_pathtracer::GpuPathCamera;
use foreplay_render::gpu_visbuf_3dgs_sr::{ForeplaySrConfig, ForeplaySrUpscaler};
use foreplay_render::rays_house::RayBackendKind;
use foreplay_render::rays_house::pipeline::{NrcInferShader, RayShaderChoice};
use foreplay_render::unified_pipeline::{
    UnifiedPipelineConfig, UnifiedRayConfig, UnifiedReadbackMode, UnifiedRenderFrameInput,
    UnifiedSceneRenderer,
};
use foreplay_render::wavefront_restir::{RestirConfig, RestirLight, WavefrontRestirEngine};
use foreplay_render::{
    ClusteredLight3D, GiEnvironment, HardwareDrawItem3D, PerspectiveCamera3D, PmremCubemap,
    WgpuRenderDevice,
};
use wgpu::util::DeviceExt;

/// Milliseconds since some fixed point.
pub type MsClock = fn() -> f64;

/// Median and 95th percentile of one measured quantity.
#[derive(Clone, Debug, PartialEq)]
pub struct MsStat {
    pub name: String,
    pub p50_ms: f64,
    pub p95_ms: f64,
}

/// Result of [`rays_house_frame_breakdown`].
#[derive(Clone, Debug, PartialEq)]
pub struct FrameBreakdownReport {
    pub adapter: String,
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub extra_cubes: u32,
    pub backend_used: Option<RayBackendKind>,
    /// CPU: start of `render_frame_zero_copy` until it returned (encode + submit).
    pub cpu_submit: MsStat,
    /// CPU: start of the frame until the GPU finished it (what a player waits for when
    /// frames are not overlapped).
    pub cpu_until_gpu_done: MsStat,
    /// GPU: first to last Rays House mark.
    pub rays_gpu_total: MsStat,
    /// GPU: each Rays House stage, in frame order.
    pub rays_stages: Vec<MsStat>,
    /// GPU: the unified renderer's measured encoders, from `profile_frame`.
    pub unified_encoders: Vec<MsStat>,
    /// GPU: geometry start to tonemap end, from `profile_frame` (includes Rays House and gaps).
    pub unified_span: MsStat,
    /// Whether per-stage marks could be written on this device.
    pub marks_available: bool,
    /// The gate's 1080p bench: wavefront ReSTIR PT/PG at half size, GPU time.
    pub bench_wavefront_gpu: Option<MsStat>,
    /// The gate's 1080p bench: ForeplaySR upscale to full size, GPU time.
    pub bench_sr_gpu: Option<MsStat>,
    /// The gate's 1080p bench: CPU from first submit until the GPU finished.
    pub bench_cpu_until_gpu_done: Option<MsStat>,
}

impl FrameBreakdownReport {
    /// One line per measured quantity, for logs.
    #[must_use]
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!(
            "breakdown adapter=\"{}\" res={}x{} frames={} extra_cubes={} backend={:?} marks={}",
            self.adapter,
            self.width,
            self.height,
            self.frames,
            self.extra_cubes,
            self.backend_used,
            self.marks_available
        )];
        let mut push = |kind: &str, s: &MsStat| {
            out.push(format!(
                "{kind} {} p50_ms={:.3} p95_ms={:.3}",
                s.name, s.p50_ms, s.p95_ms
            ));
        };
        push("cpu", &self.cpu_submit);
        push("cpu", &self.cpu_until_gpu_done);
        push("gpu", &self.unified_span);
        for s in &self.unified_encoders {
            push("gpu.unified", s);
        }
        push("gpu", &self.rays_gpu_total);
        for s in &self.rays_stages {
            push("gpu.rays", s);
        }
        if let Some(s) = &self.bench_wavefront_gpu {
            push("bench.gpu", s);
        }
        if let Some(s) = &self.bench_sr_gpu {
            push("bench.gpu", s);
        }
        if let Some(s) = &self.bench_cpu_until_gpu_done {
            push("bench.cpu", s);
        }
        out
    }
}

fn stat(name: &str, mut v: Vec<f64>) -> MsStat {
    v.sort_by(f64::total_cmp);
    let pick = |q: f64| {
        if v.is_empty() {
            0.0
        } else {
            v[(((v.len() - 1) as f64) * q).round() as usize]
        }
    };
    MsStat {
        name: name.to_string(),
        p50_ms: pick(0.5),
        p95_ms: pick(0.95),
    }
}

/// The competitive gate's unified scene and Rays House settings at `width` x `height`,
/// plus `extra_cubes` small cubes in a grid for a busier scene.
#[must_use]
pub fn gate_unified_input(width: u32, height: u32, extra_cubes: u32) -> UnifiedRenderFrameInput {
    let mut cam = PerspectiveCamera3D::new(
        Vec3::new(0.0, 2.2, 4.2),
        50.0,
        (width as f32) / (height as f32),
    );
    cam.look_at(Vec3::ZERO, Vec3::Y);
    let mut cfg = UnifiedPipelineConfig::default();
    cfg.scene.gi = GiEnvironment::minimal_ambient([0.02, 0.025, 0.03], 0.25);
    cfg.scene.gi.sky_pmrem = PmremCubemap::from_box_room([[0.05; 3]; 6], 16, 5);
    cfg.scene.shadow.layer_resolution = 256;
    cfg.enable_occlusion_culling = false;
    cfg.enable_multimesh_indirect = false;
    cfg.enable_ssgi = false;
    cfg.enable_ssr = false;
    cfg.enable_sss = false;
    cfg.enable_volumetric_fog = false;
    cfg.enable_decals = false;
    cfg.enable_taa = false;
    cfg.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;
    cfg.rays = UnifiedRayConfig {
        enable_rt_shadows: true,
        enable_restir_di: true,
        enable_rt_gi_bounce: true,
        enable_foreplay_denoiser: true,
        enable_foreplay_sr: true,
        backend: RayBackendKind::WgpuRayQuery,
        trace_resolution_scale: 0.5,
        enable_haar_nrc: true,
        enable_restir_pg: true,
        enable_dgf_clusters: true,
    };
    let mut input = UnifiedRenderFrameInput::new(width, height, cam);
    input.draw_items = vec![
        HardwareDrawItem3D::new_cube(
            1.0,
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0))
                * Mat4::from_scale(Vec3::new(8.0, 1.0, 8.0)),
            [0.8, 0.8, 0.8, 1.0],
            0.7,
            0.0,
        ),
        HardwareDrawItem3D::new_cube(
            1.2,
            Mat4::from_translation(Vec3::new(0.0, 0.6, 0.0)),
            [0.85, 0.4, 0.25, 1.0],
            0.45,
            0.0,
        ),
    ];
    let side = (extra_cubes as f32).sqrt().ceil().max(1.0) as u32;
    for i in 0..extra_cubes {
        let gx = (i % side) as f32 / side as f32 - 0.5;
        let gz = (i / side) as f32 / side as f32 - 0.5;
        input.draw_items.push(HardwareDrawItem3D::new_cube(
            0.12,
            Mat4::from_translation(Vec3::new(gx * 6.0, 0.06, gz * 6.0)),
            [0.3 + 0.5 * (gx + 0.5), 0.5, 0.3 + 0.5 * (gz + 0.5), 1.0],
            0.5,
            0.0,
        ));
    }
    input.lights = vec![ClusteredLight3D::point(
        [0.0, 3.2, 0.0],
        [1.0, 0.95, 0.9],
        24.0,
        15.0,
        true,
    )];
    input.config = cfg;
    input
}

fn wait_gpu(device: &wgpu::Device) {
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
}

/// Measure where a Rays House frame's time goes. `frames` steady frames are measured after
/// 3 warm-up frames; frames are not overlapped (each waits for the GPU).
#[must_use]
pub fn rays_house_frame_breakdown(
    rd: &WgpuRenderDevice,
    width: u32,
    height: u32,
    frames: u32,
    extra_cubes: u32,
    clock: MsClock,
) -> FrameBreakdownReport {
    let adapter = rd.adapter().map(|a| a.get_info().name).unwrap_or_default();
    let (device, queue) = match (rd.device(), rd.queue()) {
        (Some(d), Some(q)) => (d, q),
        _ => {
            return FrameBreakdownReport {
                adapter,
                width,
                height,
                frames: 0,
                extra_cubes,
                backend_used: None,
                cpu_submit: stat("frame_submit", vec![]),
                cpu_until_gpu_done: stat("frame_until_gpu_done", vec![]),
                rays_gpu_total: stat("rays_total", vec![]),
                rays_stages: vec![],
                unified_encoders: vec![],
                unified_span: stat("unified_span", vec![]),
                marks_available: false,
                bench_wavefront_gpu: None,
                bench_sr_gpu: None,
                bench_cpu_until_gpu_done: None,
            };
        }
    };

    let mut unified = UnifiedSceneRenderer::new(Some(rd));
    let mut input = gate_unified_input(width, height, extra_cubes);
    for f in 0..3u32 {
        input.config.frame_index = f;
        let _ = unified.render_frame_zero_copy(Some(rd), &input, None);
        wait_gpu(device);
    }
    let marks_available = unified.ray_pipeline_mut().set_gpu_marks(device, true);

    let mut submit = Vec::new();
    let mut until_done = Vec::new();
    let mut rays_total = Vec::new();
    let mut stage_order: Vec<&'static str> = Vec::new();
    let mut stage_ms: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut backend_used = None;
    for f in 0..frames {
        input.config.frame_index = 3 + f;
        let t0 = clock();
        let out = unified.render_frame_zero_copy(Some(rd), &input, None);
        let t1 = clock();
        wait_gpu(device);
        let t2 = clock();
        if let Ok(o) = &out {
            backend_used = o.rt_backend_used;
        }
        submit.push(t1 - t0);
        until_done.push(t2 - t0);
        if let Some(m) = unified.ray_pipeline_mut().read_gpu_marks(device, queue) {
            rays_total.push(m.total_ms);
            for s in m.stages {
                if !stage_ms.contains_key(s.name) {
                    stage_order.push(s.name);
                }
                stage_ms.entry(s.name).or_default().push(s.ms);
            }
        }
    }
    unified.ray_pipeline_mut().set_gpu_marks(device, false);

    // The unified renderer's own encoders (separate frames: profile_frame waits itself).
    let mut enc_order: Vec<&'static str> = Vec::new();
    let mut enc_ms: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut span = Vec::new();
    for f in 0..frames {
        input.config.frame_index = 3 + frames + f;
        if let Ok(p) = unified.profile_frame(rd, &input) {
            span.push(p.gpu_timeline_span_ms);
            for c in p.commands {
                if !enc_ms.contains_key(c.name) {
                    enc_order.push(c.name);
                }
                enc_ms.entry(c.name).or_default().push(c.elapsed_ms);
            }
        }
    }

    let (bench_wf, bench_sr, bench_cpu) = gate_bench_breakdown(device, queue, frames, clock);

    FrameBreakdownReport {
        adapter,
        width,
        height,
        frames,
        extra_cubes,
        backend_used,
        cpu_submit: stat("frame_submit", submit),
        cpu_until_gpu_done: stat("frame_until_gpu_done", until_done),
        rays_gpu_total: stat("rays_total", rays_total),
        rays_stages: stage_order
            .iter()
            .map(|n| stat(n, stage_ms.remove(n).unwrap_or_default()))
            .collect(),
        unified_encoders: enc_order
            .iter()
            .map(|n| stat(n, enc_ms.remove(n).unwrap_or_default()))
            .collect(),
        unified_span: stat("unified_span", span),
        marks_available,
        bench_wavefront_gpu: bench_wf,
        bench_sr_gpu: bench_sr,
        bench_cpu_until_gpu_done: bench_cpu,
    }
}

/// The competitive gate's 1080p bench, split in its two halves with encoder timestamps.
fn gate_bench_breakdown(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    frames: u32,
    clock: MsClock,
) -> (Option<MsStat>, Option<MsStat>, Option<MsStat>) {
    let need = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    if !device.features().contains(need) {
        return (None, None, None);
    }
    let (tw, th, ow, oh) = (960u32, 540u32, 1920u32, 1080u32);
    let tris = [
        crate::make_quad_tris(4.0, 0.0, [0.0, 1.0, 0.0]),
        crate::make_vertical_wall_tris(4.0, 4.0, -2.5, [0.0, 0.0, 1.0]),
    ]
    .concat();
    let lights = vec![
        RestirLight::point(Vec3::new(0.0, 2.2, -0.5), [1.0, 0.93, 0.86], 28.0),
        RestirLight::point(Vec3::new(-1.8, 2.0, 0.5), [0.6, 0.8, 1.0], 14.0),
    ];
    let cam = GpuPathCamera {
        origin: Vec3::new(0.0, 2.2, 4.2),
        target: Vec3::new(0.0, 0.0, 0.0),
        up: Vec3::Y,
        fov_y_radians: 50.0_f32.to_radians(),
        aspect_ratio: 1.0,
        aperture: 0.0,
        focus_dist: 4.5,
    };
    let cfg = RestirConfig::default();
    let engine = WavefrontRestirEngine::new(cfg);
    let mut adv = engine.advanced.clone();
    adv.enable_restir_pt = true;
    adv.enable_restir_pg = true;
    let mut res = engine.prepare_resident(device, &tris, &[], &[], &lights, tw, th);
    let mut sr = ForeplaySrUpscaler::new(ForeplaySrConfig::new(ow, oh, 0.5));
    let mv = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("breakdown_lowres_mv"),
        contents: bytemuck::cast_slice(&vec![[0.0_f32, 0.0]; (tw * th) as usize]),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("breakdown_bench_ts"),
        ty: wgpu::QueryType::Timestamp,
        count: 3,
    });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("breakdown_bench_resolve"),
        size: 24,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("breakdown_bench_read"),
        size: 24,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let ts = |i: u32| {
        let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("breakdown_bench_ts_enc"),
        });
        e.write_timestamp(&qs, i);
        queue.submit(Some(e.finish()));
    };
    for _ in 0..2 {
        let _ = res.render_frame_resident(device, queue, &cfg, &adv, &cam, None, false);
        let _ = sr.upscale_resident_buffers(device, queue, res.out_hdr_buffer(), &mv, 1);
        wait_gpu(device);
    }
    let ns = f64::from(queue.get_timestamp_period());
    let (mut wf, mut up, mut cpu) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..frames {
        let t0 = clock();
        ts(0);
        let _ = res.render_frame_resident(device, queue, &cfg, &adv, &cam, None, false);
        ts(1);
        let _ = sr.upscale_resident_buffers(device, queue, res.out_hdr_buffer(), &mv, 1);
        ts(2);
        wait_gpu(device);
        cpu.push(clock() - t0);
        let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("breakdown_bench_resolve_enc"),
        });
        e.resolve_query_set(&qs, 0..3, &resolve, 0);
        e.copy_buffer_to_buffer(&resolve, 0, &read, 0, 24);
        queue.submit(Some(e.finish()));
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        wait_gpu(device);
        if rx.recv().ok().and_then(Result::ok).is_some() {
            if let Ok(view) = slice.get_mapped_range() {
                let t: &[u64] = bytemuck::cast_slice(&view);
                wf.push((t[1].saturating_sub(t[0]) as f64) * ns / 1.0e6);
                up.push((t[2].saturating_sub(t[1]) as f64) * ns / 1.0e6);
            }
            read.unmap();
        }
    }
    (
        Some(stat("bench_wavefront_960x540", wf)),
        Some(stat("bench_sr_to_1920x1080", up)),
        Some(stat("bench_until_gpu_done", cpu)),
    )
}

fn read_f32_buffer(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
) -> Option<Vec<f32>> {
    let size = src.size();
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("breakdown_ab_hdr_read"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut e = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("breakdown_ab_hdr_read_enc"),
    });
    e.copy_buffer_to_buffer(src, 0, &read, 0, size);
    queue.submit(Some(e.finish()));
    let slice = read.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    wait_gpu(device);
    rx.recv().ok()?.ok()?;
    let out = bytemuck::cast_slice::<u8, f32>(&slice.get_mapped_range().ok()?).to_vec();
    read.unmap();
    Some(out)
}

/// Channel-wise diff statistics for two linear HDR images from [`shader_ab`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShaderAbDiff {
    pub max_abs_diff: f32,
    pub rmse: f64,
    pub mean: f64,
    pub non_finite_count: usize,
}

/// Compare two linear HDR channel buffers.
///
/// Any non-finite channel (`NaN` or `±Inf`) in either image is counted in `non_finite_count`
/// and forces `rmse = f64::INFINITY` and `max_abs_diff = f32::INFINITY` so broken shaders
/// can never slip through an A/B gate with `rmse == 0.0`.
#[must_use]
pub fn compare_hdr_ab(ia: &[f32], ib: &[f32]) -> Option<ShaderAbDiff> {
    if ia.len() != ib.len() || ia.is_empty() {
        return None;
    }
    let mut max_abs = 0.0f32;
    let mut se = 0.0f64;
    let mut finite_sum = 0.0f64;
    let mut finite_a_count = 0usize;
    let mut non_finite_count = 0usize;
    for (&x, &y) in ia.iter().zip(ib) {
        if x.is_finite() {
            finite_sum += f64::from(x);
            finite_a_count += 1;
        }
        let d = (x - y).abs();
        if !x.is_finite() || !y.is_finite() || !d.is_finite() {
            non_finite_count += 1;
        } else {
            max_abs = max_abs.max(d);
            se += f64::from(d) * f64::from(d);
        }
    }
    let mean = if finite_a_count > 0 {
        finite_sum / finite_a_count as f64
    } else {
        0.0
    };
    if non_finite_count > 0 {
        return Some(ShaderAbDiff {
            max_abs_diff: f32::INFINITY,
            rmse: f64::INFINITY,
            mean,
            non_finite_count,
        });
    }
    let n = ia.len() as f64;
    Some(ShaderAbDiff {
        max_abs_diff: max_abs,
        rmse: (se / n).sqrt(),
        mean,
        non_finite_count: 0,
    })
}

fn stat_if_present(name: &str, v: Vec<f64>) -> Option<MsStat> {
    if v.is_empty() {
        None
    } else {
        Some(stat(name, v))
    }
}

/// Haar-NRC inference: two shader variants on the same scene and frames, fresh renderers.
/// Comparing a variant with itself measures the run-to-run noise of the GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct NrcInferAbReport {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// Name of the first variant.
    pub a_name: String,
    /// Name of the second variant.
    pub b_name: String,
    /// GPU time of the timed stage, first run (`None` when timestamps were unavailable).
    pub a_timing: Option<MsStat>,
    /// GPU time of the timed stage, second run (`None` when timestamps were unavailable).
    pub b_timing: Option<MsStat>,
    /// Largest per-channel difference in the last frame's linear HDR image (`f32::INFINITY` if any sample is non-finite).
    pub max_abs_diff: f32,
    /// RMS difference over the last frame's linear HDR image (`f64::INFINITY` if any sample is non-finite).
    pub rmse: f64,
    /// Mean of finite channels in the first image (to read `rmse` against).
    pub mean: f64,
    /// Number of channel pairs where either image had a non-finite (`NaN`/`Inf`) value or non-finite difference.
    pub non_finite_count: usize,
}

impl NrcInferAbReport {
    #[must_use]
    pub fn line(&self) -> String {
        let fmt_ms = |s: &Option<MsStat>, prefix: &str| match s {
            Some(stat) => format!(
                "{prefix}_p50_ms={:.3} {prefix}_p95_ms={:.3}",
                stat.p50_ms, stat.p95_ms
            ),
            None => format!("{prefix}_p50_ms=unavailable {prefix}_p95_ms=unavailable"),
        };
        format!(
            "nrc_infer_ab a={} b={} res={}x{} frames={} {} {} max_abs_diff={:.6} rmse={:.7} mean={:.5} non_finite={}",
            self.a_name,
            self.b_name,
            self.width,
            self.height,
            self.frames,
            fmt_ms(&self.a_timing, "a"),
            fmt_ms(&self.b_timing, "b"),
            self.max_abs_diff,
            self.rmse,
            self.mean,
            self.non_finite_count
        )
    }
}

/// Render `frames` frames twice, once with each inference shader, and compare.
#[must_use]
pub fn nrc_infer_ab(
    rd: &WgpuRenderDevice,
    width: u32,
    height: u32,
    frames: u32,
    a: NrcInferShader,
    b: NrcInferShader,
) -> Option<NrcInferAbReport> {
    let pick = |s| RayShaderChoice {
        nrc_infer: s,
        ..RayShaderChoice::default()
    };
    let mut r = shader_ab(rd, width, height, frames, pick(a), pick(b), "nrc_infer")?;
    r.a_name = format!("{a:?}");
    r.b_name = format!("{b:?}");
    if let Some(ref mut s) = r.a_timing {
        s.name = r.a_name.clone();
    }
    if let Some(ref mut s) = r.b_timing {
        s.name = r.b_name.clone();
    }
    Some(r)
}

fn build_shader_ab_report(
    width: u32,
    height: u32,
    frames: u32,
    ta: Vec<f64>,
    tb: Vec<f64>,
    ia: &[f32],
    ib: &[f32],
) -> Option<NrcInferAbReport> {
    let diff = compare_hdr_ab(ia, ib)?;
    Some(NrcInferAbReport {
        width,
        height,
        frames,
        a_name: "a".to_string(),
        b_name: "b".to_string(),
        a_timing: stat_if_present("a", ta),
        b_timing: stat_if_present("b", tb),
        max_abs_diff: diff.max_abs_diff,
        rmse: diff.rmse,
        mean: diff.mean,
        non_finite_count: diff.non_finite_count,
    })
}

/// Render `frames` frames twice, once with each shader choice, and compare the last
/// frame's linear HDR image. `stage` names the timed stage (a Rays House mark name).
#[must_use]
pub fn shader_ab(
    rd: &WgpuRenderDevice,
    width: u32,
    height: u32,
    frames: u32,
    a: RayShaderChoice,
    b: RayShaderChoice,
    stage: &str,
) -> Option<NrcInferAbReport> {
    let device = rd.device()?;
    let queue = rd.queue()?;
    // `stage` is a Rays House mark, or one of the unified renderer's encoders (such as
    // "ray_surface_prepare"), timed with `profile_frame`. Every frame stays on the GPU path
    // (a blocking capture would switch the unified renderer to its CPU combine), and the
    // final linear HDR is copied back after the last frame.
    let unified_stage = matches!(
        stage,
        "geometry_shadows"
            | "deferred_lighting"
            | "ray_surface_prepare"
            | "hdr_resolve_and_tonemap"
    );
    let run = |shader: RayShaderChoice| -> Option<(Vec<f64>, Vec<f32>)> {
        let mut unified = UnifiedSceneRenderer::new(Some(rd));
        let mut input = gate_unified_input(width, height, 0);
        input.config.readback_mode = UnifiedReadbackMode::ZeroCopyGpuOnly;
        let mut times = Vec::new();
        for f in 0..frames {
            input.config.frame_index = f;
            if f == 1 {
                // The pipeline exists only after the first frame; frame 0 runs the default.
                let rp = unified.ray_pipeline_mut();
                rp.set_shader_choice(shader);
                rp.set_gpu_marks(device, !unified_stage);
            }
            if f >= 1 && unified_stage {
                if let Ok(p) = unified.profile_frame(rd, &input) {
                    if let Some(c) = p.commands.iter().find(|c| c.name == stage) {
                        times.push(c.elapsed_ms);
                    }
                } else {
                    unified.render_frame(Some(rd), &input).ok()?;
                    wait_gpu(device);
                }
                continue;
            }
            unified.render_frame(Some(rd), &input).ok()?;
            wait_gpu(device);
            if f >= 1 {
                if let Some(m) = unified.ray_pipeline_mut().read_gpu_marks(device, queue) {
                    if let Some(s) = m.stages.iter().find(|s| s.name == stage) {
                        times.push(s.ms);
                    }
                }
            }
        }
        let last = read_f32_buffer(device, queue, unified.resident_handles()?.linear_hdr_buf?)?;
        Some((times, last))
    };
    let (ta, ia) = run(a)?;
    let (tb, ib) = run(b)?;
    build_shader_ab_report(width, height, frames, ta, tb, &ia, &ib)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passes_ab_threshold(diff: &ShaderAbDiff) -> bool {
        diff.rmse <= 5e-3 * diff.mean.max(1e-3)
    }

    #[test]
    fn compare_hdr_ab_fails_on_all_nan_images() {
        let all_nan = vec![f32::NAN; 16];
        let diff = compare_hdr_ab(&all_nan, &all_nan).expect("non-empty equal-length slices");
        assert_eq!(diff.non_finite_count, 16);
        assert!(diff.rmse.is_infinite());
        assert!(diff.max_abs_diff.is_infinite());
        assert!(!passes_ab_threshold(&diff));
    }

    #[test]
    fn compare_hdr_ab_fails_on_single_nan_or_inf_pixel() {
        let mut a = vec![0.5_f32; 16];
        let mut b = vec![0.5_f32; 16];
        b[7] = f32::NAN;
        let diff_nan = compare_hdr_ab(&a, &b).expect("diff");
        assert_eq!(diff_nan.non_finite_count, 1);
        assert!(diff_nan.rmse.is_infinite());
        assert!(!passes_ab_threshold(&diff_nan));

        b[7] = 0.5;
        a[3] = f32::INFINITY;
        b[3] = f32::INFINITY;
        let diff_inf = compare_hdr_ab(&a, &b).expect("diff");
        assert_eq!(diff_inf.non_finite_count, 1);
        assert!(diff_inf.rmse.is_infinite());
        assert!(!passes_ab_threshold(&diff_inf));

        let all_inf = vec![f32::INFINITY; 8];
        let diff_all_inf = compare_hdr_ab(&all_inf, &all_inf).expect("diff");
        assert_eq!(diff_all_inf.non_finite_count, 8);
        assert!(diff_all_inf.rmse.is_infinite());
        assert!(diff_all_inf.mean.is_finite());
        assert!(!passes_ab_threshold(&diff_all_inf));
    }

    #[test]
    fn compare_hdr_ab_reports_exact_finite_metrics_and_rejects_mismatched_lengths() {
        assert!(compare_hdr_ab(&[], &[]).is_none());
        assert!(compare_hdr_ab(&[0.5], &[0.5, 0.5]).is_none());
        let a = [0.25_f32, 0.5, 0.75, 1.0];
        let b = [0.25_f32, 0.5, 0.75, 1.0];
        let diff = compare_hdr_ab(&a, &b).expect("finite diff");
        assert_eq!(diff.non_finite_count, 0);
        assert_eq!(diff.max_abs_diff, 0.0);
        assert_eq!(diff.rmse, 0.0);
        assert!((diff.mean - 0.625).abs() < 1e-12);
    }

    #[test]
    fn build_shader_ab_report_preserves_unavailable_timing() {
        let img = [0.5_f32; 8];
        let unavailable = build_shader_ab_report(2, 1, 2, vec![], vec![], &img, &img)
            .expect("image diff still returned without timestamps");
        assert!(unavailable.a_timing.is_none());
        assert!(unavailable.b_timing.is_none());
        let line = unavailable.line();
        assert!(
            line.contains("a_p50_ms=unavailable a_p95_ms=unavailable b_p50_ms=unavailable b_p95_ms=unavailable"),
            "must not fabricate 0.000 ms timings: {line}"
        );
        assert_eq!(unavailable.non_finite_count, 0);
        assert_eq!(unavailable.rmse, 0.0);

        let partial = build_shader_ab_report(2, 1, 2, vec![], vec![1.0], &img, &img)
            .expect("partial timing preserved");
        assert!(partial.a_timing.is_none());
        assert!(partial.b_timing.is_some());

        let report = build_shader_ab_report(
            2,
            1,
            4,
            vec![1.0, 1.2, 1.4],
            vec![0.8, 0.9, 1.0],
            &img,
            &img,
        )
        .expect("valid samples produce a report");
        let a_stat = report.a_timing.as_ref().expect("a timing present");
        let b_stat = report.b_timing.as_ref().expect("b timing present");
        assert!((a_stat.p50_ms - 1.2).abs() < 1e-12);
        assert!((a_stat.p95_ms - 1.4).abs() < 1e-12);
        assert!((b_stat.p50_ms - 0.9).abs() < 1e-12);
        assert!((b_stat.p95_ms - 1.0).abs() < 1e-12);
        assert!(report.line().contains("a_p50_ms=1.200 a_p95_ms=1.400"));
        assert_eq!(report.non_finite_count, 0);
        assert_eq!(report.rmse, 0.0);
    }
}
