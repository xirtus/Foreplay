//! Continuum C-02 contract run (approved by Andreas 2026-12-22, before any run).
//!
//! Contract, fixed before measuring:
//! * Workload: the exact 100k ember recipe with sustained emission, so about 100,000 particles
//!   stay alive (pass needs >= 95,000 alive at every checked frame after warm-up).
//! * Real window, 1280x720, presenting every frame (no vsync cap: Immediate or Mailbox when the
//!   surface offers it, else Fifo; the mode used is recorded).
//! * 60 warm-up frames, then 600 measured frames.
//! * PASS per run: present-to-present frame interval p95 <= 16.667 ms AND particle step GPU
//!   p95 <= 2 ms AND alive >= 95,000 at every check. C-02 passes only if 3 of 3 runs pass.
//! * Idle machine: the 1-minute load average is recorded before each run; the run refuses to
//!   start above `--max-load` (default 3.0) unless `--ignore-load` is given (then it is marked).
//!
//! Second mode (`--mode full`, a record, not a pass/fail): the same scene through the full
//! unified render path (default config: SSGI, SSR, fog, TAA as configured) at 1280x720 with
//! per-pass GPU times from `profile_scene_unified`, serial (each frame waits for its timings).
//!
//! Particle step GPU time: a second resident runner fed with the same producer stream, timed
//! with `step_resident_timed` (GPU timestamps). Where the device has no in-encoder timestamps
//! (Apple Metal) it falls back to the host wall time of submit + wait for that step alone, an
//! upper bound on GPU time; the receipt names which method was used.
//!
//! Usage:
//!   cargo run --release -p foreplay-player --bin continuum_c02_contract -- \
//!       --out DIR [--mode contract|full] [--runs 3] [--frames 600] [--warmup 60] \
//!       [--width 1280] [--height 720] [--max-load 3.0] [--ignore-load] [--target-alive N]
//!
//! Any setting other than the contract shape (100k, 1280x720, 60 + 600 frames) marks the run
//! `contract_shape: false`, which can never pass.

use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use bevy_math::Vec3;
use foreplay_ir::{ContinuumEffectNode, ContinuumEffectRecipeSource, IrScene, IrValue, NodeId};
use foreplay_player::PlayerRuntime;
use foreplay_player::runtime::create_ir_node;
use foreplay_render::ZeroCopyViewportBridge;
use foreplay_render::gpu_particles_advanced::AdvancedParticlesGpuRunner;
use serde_json::{Value, json};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowAttributes, WindowId};

const RECIPE_RES_PATH: &str =
    "res://docs/design/continuum-100k-runtime-v1/continuum.ember_shell.runtime_100k.v1.json";
const TARGET_ALIVE: u32 = 100_000;
const MIN_ALIVE: u32 = 95_000;
const FRAME_BUDGET_MS: f64 = 16.666_668;
const STEP_LIMIT_MS: f64 = 2.0;
const DT: f32 = 1.0 / 60.0;
const RENDER_RADIUS_SCALE: f32 = 0.16;
const CAMERA: Vec3 = Vec3::new(0.0, 0.55, 3.6);

#[derive(Clone, Debug)]
struct Args {
    out: PathBuf,
    mode: String,
    runs: usize,
    frames: usize,
    warmup: usize,
    width: u32,
    height: u32,
    max_load: f64,
    ignore_load: bool,
    /// Smoke tests only: a contract run must use the default 100,000.
    target_alive: u32,
    /// Smoke tests only: another `res://` recipe (marks the run off-contract).
    recipe_res: String,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        out: PathBuf::from("c02-contract-out"),
        mode: "contract".into(),
        runs: 3,
        frames: 600,
        warmup: 60,
        width: 1280,
        height: 720,
        max_load: 3.0,
        ignore_load: false,
        target_alive: TARGET_ALIVE,
        recipe_res: RECIPE_RES_PATH.to_string(),
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().ok_or(format!("{flag} needs a value"));
        match flag.as_str() {
            "--out" => a.out = PathBuf::from(val()?),
            "--mode" => a.mode = val()?,
            "--runs" => a.runs = val()?.parse().map_err(|e| format!("--runs: {e}"))?,
            "--frames" => a.frames = val()?.parse().map_err(|e| format!("--frames: {e}"))?,
            "--warmup" => a.warmup = val()?.parse().map_err(|e| format!("--warmup: {e}"))?,
            "--width" => a.width = val()?.parse().map_err(|e| format!("--width: {e}"))?,
            "--height" => a.height = val()?.parse().map_err(|e| format!("--height: {e}"))?,
            "--max-load" => a.max_load = val()?.parse().map_err(|e| format!("--max-load: {e}"))?,
            "--ignore-load" => a.ignore_load = true,
            "--recipe-res" => a.recipe_res = val()?,
            "--target-alive" => {
                a.target_alive = val()?.parse().map_err(|e| format!("--target-alive: {e}"))?
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if a.mode != "contract" && a.mode != "full" {
        return Err(format!("--mode must be contract or full, not {}", a.mode));
    }
    Ok(a)
}

fn node_id(index: u32) -> NodeId {
    NodeId { index, generation: std::num::NonZeroU32::MIN }
}

/// The C-02 proof scene (stage, floor slab, key light, camera) with one ContinuumEffect3D node.
fn scene(recipe_res: &str) -> IrScene {
    let mut scene = IrScene::new("ContinuumC02Contract");
    scene.nodes.insert(node_id(0), create_ir_node(node_id(0), "EffectStage", "Node3D"));
    let mut slab = create_ir_node(node_id(1), "FloorSlab", "MeshInstance3D");
    slab.properties.insert("position".into(), IrValue::Vec3([0.0, -1.15, 0.0]));
    slab.properties.insert("scale".into(), IrValue::Vec3([2.6, 0.12, 2.6]));
    slab.properties.insert("albedo_color".into(), IrValue::Color([0.20, 0.22, 0.26, 1.0]));
    slab.properties.insert("roughness".into(), IrValue::F64(0.7));
    scene.nodes.insert(node_id(1), slab);
    let mut key = create_ir_node(node_id(2), "Key", "DirectionalLight3D");
    key.properties.insert("direction".into(), IrValue::Vec3([-0.4, -1.0, -0.35]));
    key.properties.insert("light_color".into(), IrValue::Color([0.9, 0.95, 1.0, 1.0]));
    key.properties.insert("light_energy".into(), IrValue::F64(1.6));
    key.properties.insert("shadow_enabled".into(), IrValue::Bool(false));
    scene.nodes.insert(node_id(2), key);
    let mut cam = create_ir_node(node_id(3), "ProofCamera", "Camera3D");
    cam.properties.insert("position".into(), IrValue::Vec3(CAMERA.to_array()));
    cam.properties.insert("target".into(), IrValue::Vec3([0.0, 0.2, 0.0]));
    cam.properties.insert("fov".into(), IrValue::F64(45.0));
    scene.nodes.insert(node_id(3), cam);
    let mut node = ContinuumEffectNode {
        recipe: ContinuumEffectRecipeSource::Path(recipe_res.to_string()),
        enabled: false,
        render_radius_scale: Some(RENDER_RADIUS_SCALE),
    }
    .to_ir_node(node_id(4), "EmberShell");
    node.parent = Some(node_id(0));
    scene.nodes.insert(node_id(4), node);
    scene
}

fn load_avg_1m() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let s = fs::read_to_string("/proc/loadavg").ok()?;
        s.split_whitespace().next()?.parse().ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let out = std::process::Command::new("sysctl").args(["-n", "vm.loadavg"]).output().ok()?;
        let s = String::from_utf8_lossy(&out.stdout);
        s.trim().trim_start_matches('{').split_whitespace().next()?.parse().ok()
    }
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

fn stats(values: &[f64]) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    json!({
        "n": s.len(),
        "min": s[0],
        "p50": pct(&s, 50.0),
        "p95": pct(&s, 95.0),
        "p99": pct(&s, 99.0),
        "max": s[s.len() - 1],
        "mean": s.iter().sum::<f64>() / s.len() as f64,
    })
}

fn p95(values: &[f64]) -> f64 {
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    pct(&s, 95.0)
}

const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: VsOut;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    o.uv = vec2<f32>(p.x, 1.0 - p.y);
    return o;
}
@fragment fn fs(v: VsOut) -> @location(0) vec4<f32> { return textureSample(src, smp, v.uv); }
"#;

struct Blit {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

impl Blit {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("c02_contract_blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("c02_contract_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("c02_contract_blit_pl"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("c02_contract_blit"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor::default());
        Self { pipeline, layout, sampler }
    }
}

/// One contract run in the open window. Returns the run's receipt.
fn contract_run(
    args: &Args,
    run: usize,
    window: &Arc<Window>,
) -> Result<Value, Box<dyn Error>> {
    let load_before = load_avg_1m();
    if let Some(l) = load_before
        && l > args.max_load
        && !args.ignore_load
    {
        return Err(format!(
            "run {run}: load average {l:.2} > {:.2}; the contract needs an idle machine",
            args.max_load
        )
        .into());
    }
    let mut rt = PlayerRuntime::new(scene(&args.recipe_res));
    let producer = rt
        .continuum_particle_effect_mut()
        .ok_or("scene did not resolve a Continuum producer")?;
    producer.enable_sustained_emission(args.target_alive)?;
    let ring = producer.sustained_emission().map(|s| s.ring_capacity).unwrap_or(0);
    let mut timing_producer = producer.clone();
    timing_producer.set_enabled(true);
    rt.set_continuum_particle_effect_enabled(true);

    let adapter = rt.render_device.adapter().cloned().ok_or("no GPU adapter")?;
    let device = rt.render_device.device().cloned().ok_or("no GPU device")?;
    let queue = rt.render_device.queue().cloned().ok_or("no GPU queue")?;
    let info = adapter.get_info();
    let surface = rt.render_device.instance().create_surface(Arc::clone(window))?;
    let caps = surface.get_capabilities(&adapter);
    let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
    let present_mode = [wgpu::PresentMode::Immediate, wgpu::PresentMode::Mailbox]
        .into_iter()
        .find(|m| caps.present_modes.contains(m))
        .unwrap_or(wgpu::PresentMode::Fifo);
    let size = window.inner_size();
    surface.configure(
        &device,
        &wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
        },
    );
    let blit = Blit::new(&device, format);
    let mut bridge = ZeroCopyViewportBridge::new();
    bridge.ensure_target(&device, args.width, args.height);

    // ---- Phase A: presented frames ----
    let total = args.warmup + args.frames;
    let mut intervals = Vec::with_capacity(args.frames);
    let mut cpu_ms = Vec::with_capacity(args.frames);
    let mut last_present: Option<Instant> = None;
    let mut occluded = 0usize;
    for f in 0..total {
        let t0 = Instant::now();
        rt.step_frame(DT);
        let mut input = rt.unified_scene_input(args.width, args.height)?;
        input.config.apply_zero_copy_shared_content_policy();
        rt.render_device.render_scene_unified_zero_copy(&input, &mut bridge)?;
        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            _ => {
                occluded += 1;
                continue;
            }
        };
        let src = bridge.texture().ok_or("bridge has no texture")?.create_view(
            &wgpu::TextureViewDescriptor {
                format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                ..Default::default()
            },
        );
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("c02_contract_blit_bg"),
            layout: &blit.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&blit.sampler) },
            ],
        });
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("c02_present") });
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("c02_present_blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&blit.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }
        queue.submit(Some(enc.finish()));
        window.pre_present_notify();
        queue.present(frame);
        let now = Instant::now();
        if f >= args.warmup {
            cpu_ms.push((now - t0).as_secs_f64() * 1e3);
            if let Some(prev) = last_present {
                intervals.push((now - prev).as_secs_f64() * 1e3);
            }
        }
        last_present = Some(now);
    }

    // ---- Phase B: particle step GPU time + alive counts on a second runner, same stream ----
    let mut runner = AdvancedParticlesGpuRunner::new(&device, None);
    let mut step_ms = Vec::new();
    let mut alive = Vec::new();
    let mut method = "gpu_timestamps";
    for f in 0..total {
        let sim = timing_producer.frame_input(CAMERA, f as u32).ok_or("timing producer disabled")?;
        let (_, timed) = runner.step_resident_timed(&device, &queue, &sim)?;
        let ms = match timed {
            Some(t) => t.total_ms,
            None => {
                // No in-encoder timestamps (Metal): time this step alone, submit + wait.
                method = "host_wall_submit_to_complete_upper_bound";
                let t0 = Instant::now();
                let sim2 = timing_producer.frame_input(CAMERA, (total + f) as u32).ok_or("disabled")?;
                runner.step_resident(&device, &queue, &sim2)?;
                device.poll(wgpu::PollType::wait_indefinitely())?;
                t0.elapsed().as_secs_f64() * 1e3
            }
        };
        if f >= args.warmup {
            step_ms.push(ms);
            if f % 30 == 0 || f + 1 == total {
                alive.push(runner.read_compaction_state(&device, &queue)?.alive_count());
            }
        }
    }
    let load_after = load_avg_1m();

    let interval_p95 = p95(&intervals);
    let step_p95 = p95(&step_ms);
    let min_alive = alive.iter().copied().min().unwrap_or(0);
    let pass_interval = intervals.len() + 1 >= args.frames && interval_p95 <= FRAME_BUDGET_MS;
    let pass_step = step_p95 <= STEP_LIMIT_MS;
    let min_required = (u64::from(MIN_ALIVE) * u64::from(args.target_alive) / u64::from(TARGET_ALIVE)) as u32;
    let pass_alive = !alive.is_empty() && min_alive >= min_required;
    let contract_shape = args.target_alive == TARGET_ALIVE
        && args.recipe_res == RECIPE_RES_PATH
        && args.width == 1280
        && args.height == 720
        && args.frames == 600
        && args.warmup == 60;
    Ok(json!({
        "run": run,
        "pass": contract_shape && pass_interval && pass_step && pass_alive && occluded == 0,
        "contract_shape": contract_shape,
        "checks": {
            "frame_interval_p95_le_16_667": pass_interval,
            "particle_step_p95_le_2": pass_step,
            "alive_ge_95000": pass_alive,
            "no_skipped_frames": occluded == 0,
        },
        "load_avg_1m": { "before": load_before, "after": load_after, "ignored": args.ignore_load },
        "adapter": { "name": info.name, "backend": format!("{:?}", info.backend), "driver": info.driver, "driver_info": info.driver_info },
        "window": { "inner_size": [size.width, size.height], "render_size": [args.width, args.height], "present_mode": format!("{present_mode:?}"), "format": format!("{format:?}") },
        "sustained": { "target_alive": args.target_alive, "min_alive_required": min_required, "ring_capacity": ring, "alive_checks": alive, "min_alive": min_alive },
        "frame_interval_ms": stats(&intervals),
        "cpu_frame_ms": stats(&cpu_ms),
        "particle_step_ms": stats(&step_ms),
        "particle_step_method": method,
        "skipped_frames": occluded,
    }))
}

/// Full render path record: default config, per-pass GPU times, serial.
fn full_run(args: &Args) -> Result<Value, Box<dyn Error>> {
    let load_before = load_avg_1m();
    let mut rt = PlayerRuntime::new(scene(&args.recipe_res));
    rt.continuum_particle_effect_mut()
        .ok_or("scene did not resolve a Continuum producer")?
        .enable_sustained_emission(args.target_alive)?;
    rt.set_continuum_particle_effect_enabled(true);
    let mut passes: std::collections::BTreeMap<&'static str, Vec<f64>> = Default::default();
    let mut wall = Vec::new();
    let mut span = Vec::new();
    let mut mode = "";
    // On Apple Metal some frames read back stale or inverted pass timestamps (the profiler
    // rejects them: "Invalid GPU timestamps" / "Non-monotonic"; Mozilla bug 2088073). Such a
    // frame is counted and skipped instead of ending the record; any other error still fails.
    let mut invalid_timestamp_frames = 0u32;
    let mut first_invalid: Option<String> = None;
    for f in 0..args.warmup + args.frames {
        rt.step_frame(DT);
        let input = rt.unified_scene_input(args.width, args.height)?;
        let t0 = Instant::now();
        let prof = match rt.render_device.profile_scene_unified(&input) {
            Ok(p) => p,
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("Invalid GPU timestamps") || msg.contains("Non-monotonic GPU timestamp") {
                    if f >= args.warmup {
                        invalid_timestamp_frames += 1;
                        first_invalid.get_or_insert(msg);
                    }
                    continue;
                }
                return Err(e.into());
            }
        };
        if f >= args.warmup {
            wall.push(t0.elapsed().as_secs_f64() * 1e3);
            span.push(prof.gpu_timeline_span_ms);
            mode = prof.timestamp_mode;
            for c in &prof.commands {
                passes.entry(c.name).or_default().push(c.elapsed_ms);
            }
        }
    }
    let per_pass: serde_json::Map<String, Value> =
        passes.iter().map(|(k, v)| ((*k).to_string(), stats(v))).collect();
    Ok(json!({
        "mode": "full_render_path_record",
        "note": "Record only, not a C-02 pass/fail. Serial: each frame waits for its GPU timings, \
                 so wall time is wait-inclusive latency, not pipelined throughput. \
                 The particle compute step runs outside the profiled encoders.",
        "load_avg_1m_before": load_before,
        "render_size": [args.width, args.height],
        "timestamp_mode": mode,
        "frame_wall_ms": stats(&wall),
        "gpu_timeline_span_ms": stats(&span),
        "per_pass_gpu_ms": per_pass,
        "invalid_timestamp_frames": invalid_timestamp_frames,
        "first_invalid_timestamp_error": first_invalid,
        "valid_frames": wall.len(),
    }))
}

struct App {
    args: Args,
    window: Option<Arc<Window>>,
    done: bool,
    result: Result<Value, String>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("Continuum C-02 contract run")
            .with_resizable(false)
            .with_inner_size(winit::dpi::PhysicalSize::new(self.args.width, self.args.height));
        match event_loop.create_window(attrs) {
            Ok(w) => self.window = Some(Arc::new(w)),
            Err(e) => {
                self.result = Err(format!("create window: {e}"));
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if self.done {
            return;
        }
        let Some(window) = self.window.clone() else { return };
        self.done = true;
        let mut runs = Vec::new();
        for run in 1..=self.args.runs {
            eprintln!("[c02] contract run {run}/{}", self.args.runs);
            match contract_run(&self.args, run, &window) {
                Ok(r) => runs.push(r),
                Err(e) => runs.push(json!({ "run": run, "pass": false, "error": e.to_string() })),
            }
        }
        let all = runs.len() == self.args.runs && runs.iter().all(|r| r["pass"] == true);
        self.result = Ok(json!({ "runs": runs, "c02_contract_pass": all }));
        event_loop.exit();
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    fs::create_dir_all(&args.out)?;
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let body = if args.mode == "full" {
        full_run(&args)?
    } else {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        let mut app = App { args: args.clone(), window: None, done: false, result: Err("no run".into()) };
        event_loop.run_app(&mut app)?;
        app.result?
    };
    let receipt = json!({
        "schema": "continuum.c02-contract-receipt/v1",
        "contract": {
            "approved": "Andreas 2026-12-22, before any run",
            "workload": "100k ember recipe, sustained emission, alive >= 95,000",
            "window": [args.width, args.height],
            "warmup_frames": args.warmup,
            "measured_frames": args.frames,
            "frame_interval_p95_limit_ms": FRAME_BUDGET_MS,
            "particle_step_p95_limit_ms": STEP_LIMIT_MS,
            "runs_required": "3 of 3",
            "max_load_avg_1m": args.max_load,
        },
        "mode": args.mode,
        "started_unix_s": started,
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "result": body,
    });
    let path = args.out.join(format!("c02-{}-receipt.json", args.mode));
    fs::write(&path, serde_json::to_string_pretty(&receipt)?)?;
    println!("{}", serde_json::to_string_pretty(&receipt["result"])?);
    eprintln!("wrote {}", path.display());
    Ok(())
}
