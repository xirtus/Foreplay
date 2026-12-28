// SPDX-License-Identifier: MPL-2.0
//! Native Genny and Instinct anatomy scene. Hold Space to squat, 1–3 change
//! layers, arrows orbit, R repeats the motion. Replay receipts use the same
//! rendering and simulation paths as interactive frames.
#[path = "genny_squat/draw.rs"]
mod draw;
#[path = "genny_squat/facewarp.rs"]
mod facewarp;
#[path = "genny_squat/scene.rs"]
mod scene;
#[path = "genny_squat/seat.rs"]
mod seat;
#[path = "genny_squat/upper_face.rs"]
mod upper_face;
#[path = "genny_squat/v5.rs"]
mod v5;

use draw::Draw;
use foreplay_render::{SurfaceSwapchainPresenter, presentation::Retry};
use scene::{DESCENT, DT, FRAMES, Family, PEAK, Scene, View, WARMUP, replay_depth};
use serde_json::json;
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId, WindowLevel},
};

const WIDTH: u32 = 1152;
const HEIGHT: u32 = 768;
const SIDE: f32 = 1.39;
const PROFILE: &str = "Space squat · 1 skin / 2 cutaway / 3 bones · F1 V5 / F2 Caveman / F3 Character · arrows orbit · R replay";
const CHAIR_PROFILE: &str =
    "Space sit / release stand · 1 skin / 2 cutaway / 3 bones · arrows orbit · R replay";
const FRAME_DURATION: Duration = Duration::from_nanos(16_666_667);

struct Args {
    replay: Option<PathBuf>,
    before: bool,
    headless: bool,
    chair: bool,
    record: bool,
    face_preview: Option<PathBuf>,
    facewarp: Option<PathBuf>,
    family: Family,
    bundle: PathBuf,
}

impl Args {
    fn profile(&self) -> &'static str {
        if self.facewarp.is_some() {
            "Genny V5 · FaceWarp replay"
        } else if self.chair {
            CHAIR_PROFILE
        } else {
            PROFILE
        }
    }
}

fn args() -> Result<Args, String> {
    let mut args = Args {
        replay: None,
        before: false,
        headless: false,
        chair: false,
        record: false,
        face_preview: None,
        facewarp: None,
        family: Family::default(),
        bundle: std::env::var_os("GENNY_V5_BUNDLE")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("port_mounts/genny-v5")),
    };
    let mut argv = std::env::args().skip(1);
    while let Some(flag) = argv.next() {
        match flag.as_str() {
            "--replay" => {
                args.replay = Some(PathBuf::from(argv.next().ok_or("--replay DIRECTORY")?))
            }
            "--before" => args.before = true,
            "--bundle" => args.bundle = PathBuf::from(argv.next().ok_or("--bundle DIRECTORY")?),
            "--family" => {
                args.family = Family::parse(&argv.next().ok_or("--family v5|caveman|character")?)?
            }
            "--headless" => args.headless = true,
            "--chair" => args.chair = true,
            "--record" => args.record = true,
            "--facewarp" => {
                args.facewarp = Some(PathBuf::from(argv.next().ok_or("--facewarp PROFILE.json")?));
            }
            "--face-preview" => {
                args.face_preview = Some(PathBuf::from(
                    argv.next().ok_or("--face-preview IMAGE.png")?,
                ))
            }
            _ => {
                return Err(
                    "genny_squat [--chair] [--before] [--replay DIRECTORY [--headless [--record]]] [--face-preview IMAGE.png] [--facewarp PROFILE.json]"
                        .into(),
                );
            }
        }
    }
    if args.headless && args.replay.is_none() {
        return Err("--headless requires --replay DIRECTORY".into());
    }
    if args.chair && args.family != Family::V5 {
        return Err("--chair requires the V5 character".into());
    }
    if args.face_preview.is_some()
        && (args.chair || args.replay.is_some() || args.family != Family::V5)
    {
        return Err("--face-preview uses the V5 character without a scene replay".into());
    }
    if args.facewarp.is_some() && (args.chair || args.replay.is_none() || args.family != Family::V5)
    {
        return Err("--facewarp requires the V5 character and --replay DIRECTORY".into());
    }
    if args.record && !(args.headless && (args.chair || args.facewarp.is_some())) {
        return Err("--record requires --headless and either --chair or --facewarp".into());
    }
    Ok(args)
}

fn device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), String> {
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Foreplay Genny + Instinct"),
        required_features: adapter.features() & wgpu::Features::TIMESTAMP_QUERY,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .map_err(|e| e.to_string())
}

fn adapter(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<wgpu::Adapter, String> {
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        compatible_surface: surface,
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())
}

#[derive(Clone, Copy)]
struct Sample {
    view: View,
    cpu_ms: f64,
    transfer_ms: f64,
    frame_interval_ms: Option<f64>,
    ankle_slide_mm: f32,
    ankle_height_error_mm: f32,
    sole_clearance_mm: f32,
    skin_delta_mm: f32,
    heart_bpm: f32,
    capture: bool,
    tissue_valid: bool,
    contact: Option<seat::ContactMetrics>,
    face: Option<facewarp::Metrics>,
}

struct Run {
    adapter: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    scene: Scene,
    draw: Draw,
    queries: Option<wgpu::QuerySet>,
    samples: Vec<Sample>,
    last_frame: Option<Instant>,
    size: [u32; 2],
    frames: u32,
}
impl Run {
    fn new(
        adapter: &wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
        replay: bool,
        family: Family,
        bundle: &std::path::Path,
        chair: bool,
        profile: Option<&std::path::Path>,
    ) -> Result<Self, String> {
        let info = adapter.get_info();
        eprintln!(
            "Fitting the Genny actor and its anatomical atlas on {} ({:?})",
            info.name, info.backend
        );
        let mut scene = Scene::new(&device, &queue, family, bundle)?;
        let mut draw = Draw::new(&device, &queue, format, scene.ground);
        if let Some(path) = profile {
            scene.enable_facewarp(path)?;
            draw.face_closeup = true;
        }
        let frames = scene.facewarp.as_ref().map_or(
            if chair { seat::SIT_FRAMES } else { FRAMES },
            facewarp::FaceWarp::frames,
        );
        if chair {
            scene.enable_chair()?;
            draw.add_chair(&device, &queue, scene.seat.as_ref().expect("chair enabled"));
        }
        let queries =
            (replay && device.features().contains(wgpu::Features::TIMESTAMP_QUERY)).then(|| {
                device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("Genny squat solver and draw"),
                    ty: wgpu::QueryType::Timestamp,
                    count: frames * 4,
                })
            });
        Ok(Self {
            adapter: format!("{} ({:?})", info.name, info.backend),
            device,
            queue,
            scene,
            draw,
            queries,
            samples: Vec::with_capacity(frames as usize),
            last_frame: None,
            size: [0; 2],
            frames,
        })
    }

    fn depth(&self, frame: u32) -> f32 {
        if self.scene.facewarp.is_some() {
            0.0
        } else if self.scene.seat.is_some() {
            seat::depth(frame)
        } else {
            replay_depth(frame)
        }
    }

    fn draw(
        &mut self,
        texture: &wgpu::Texture,
        depth: f32,
        view: View,
        planted: bool,
        yaw: f32,
        replay: Option<(u32, &std::path::Path, bool)>,
    ) -> Result<(), String> {
        let now = Instant::now();
        let interval = self
            .last_frame
            .replace(now)
            .map(|last| now.duration_since(last).as_secs_f64() * 1000.0);
        let mark = replay.map_or(0, |(frame, _, _)| frame * 4);
        let queries = self.queries.as_ref();
        self.scene.face_frame = mark / 4;
        self.scene.step(
            &self.device,
            &self.queue,
            depth,
            view,
            planted,
            queries.map(|set| (set, mark, mark + 1)),
        )?;
        self.draw
            .upload(&self.device, &self.queue, &self.scene, view);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.draw.encode(
            &self.device,
            &self.queue,
            &mut encoder,
            texture,
            &self.scene,
            view,
            yaw,
            queries.map(|set| (set, mark + 2, mark + 3)),
        );
        self.queue.submit([encoder.finish()]);
        self.size = [texture.width(), texture.height()];

        if let Some((frame, dir, record)) = replay {
            let chair = self.scene.seat.is_some();
            let chair_name = if chair { chair_still(frame) } else { None };
            let face = self.scene.facewarp.as_ref();
            let name = if let Some(warp) = face {
                match frame {
                    0 => Some("neutral"),
                    f if f == warp.peak_frame() => Some("peak"),
                    f if f == warp.last_reference_frame() => Some("release"),
                    f if f + 1 == warp.frames() => Some("recovered"),
                    _ => None,
                }
            } else if chair {
                None
            } else {
                match frame {
                    0 => Some("idle-skin"),
                    f if f == WARMUP + DESCENT / 2 => Some("mid-skin"),
                    f if f == WARMUP + DESCENT => Some("deep-skin"),
                    PEAK => Some("deep-cutaway"),
                    f if f == FRAMES - 1 => Some("recovered-skin"),
                    _ => None,
                }
            };
            self.samples.push(Sample {
                view,
                cpu_ms: now.elapsed().as_secs_f64() * 1000.0,
                transfer_ms: self.scene.transfer_ms,
                frame_interval_ms: interval,
                ankle_slide_mm: self.scene.ankle_slip_mm,
                ankle_height_error_mm: self.scene.ankle_height_mm,
                sole_clearance_mm: self.scene.sole_clearance_mm,
                skin_delta_mm: self.scene.skin_delta_mm,
                heart_bpm: self.scene.heart_bpm,
                capture: name.is_some() || chair_name.is_some() || record && frame % 4 == 0,
                tissue_valid: self.scene.tissue_valid,
                contact: self.scene.contact,
                face: self.scene.face_metrics,
            });
            if let Some(name) = name {
                self.draw.capture(
                    &self.device,
                    &self.queue,
                    &self.scene,
                    view,
                    yaw,
                    &dir.join(format!("{name}.png")),
                )?;
                if face.is_none() && frame == WARMUP + DESCENT {
                    self.draw.capture(
                        &self.device,
                        &self.queue,
                        &self.scene,
                        view,
                        0.70,
                        &dir.join("deep-three-quarter.png"),
                    )?;
                }
                if face.is_none() && frame == PEAK {
                    self.draw.capture(
                        &self.device,
                        &self.queue,
                        &self.scene,
                        View::Bones,
                        yaw,
                        &dir.join("deep-bones.png"),
                    )?;
                }
            }
            if chair_name.is_some() || record && frame % 4 == 0 {
                let layers = [("skin", View::Skin), ("cutaway", View::Cutaway)];
                let layers = if face.is_some() {
                    &layers[..1]
                } else {
                    &layers[..]
                };
                for &(layer, view) in layers {
                    if let Some(name) = chair_name {
                        self.draw.capture(
                            &self.device,
                            &self.queue,
                            &self.scene,
                            view,
                            yaw,
                            &dir.join(format!("{name}-{layer}.png")),
                        )?;
                        if frame == seat::SEATED || frame == seat::STANDING {
                            self.draw.capture(
                                &self.device,
                                &self.queue,
                                &self.scene,
                                view,
                                0.66,
                                &dir.join(format!("{name}-{layer}-oblique.png")),
                            )?;
                        }
                    }
                    if record && frame % 4 == 0 {
                        self.draw.capture(
                            &self.device,
                            &self.queue,
                            &self.scene,
                            view,
                            yaw,
                            &dir.join(format!("motion-{layer}/{:03}.png", frame / 4)),
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn replay_frame(
        &mut self,
        texture: &wgpu::Texture,
        frame: u32,
        dir: &std::path::Path,
        before: bool,
        record: bool,
    ) -> Result<(), String> {
        let face = self.scene.facewarp.is_some();
        let cutaway = if face {
            false
        } else if self.scene.seat.is_some() {
            (94..127).contains(&frame) || chair_still(frame).is_some() || record && frame % 4 == 0
        } else {
            (WARMUP + DESCENT + 2..PEAK + 4).contains(&frame)
        };
        let view = if cutaway { View::Cutaway } else { View::Skin };
        self.draw(
            texture,
            self.depth(frame),
            view,
            !before,
            if face { 0.0 } else { SIDE },
            Some((frame, dir, record)),
        )
    }

    fn finish(&self, dir: &std::path::Path, before: bool, presented: u32) -> Result<(), String> {
        if self.samples.len() as u32 != self.frames {
            return Err("incomplete replay".into());
        }
        let gpu = self.gpu_times()?;
        let view_stats = |view: View| {
            let mut cpu = Vec::new();
            let mut transfer = Vec::new();
            let mut intervals = Vec::new();
            let mut solver = Vec::new();
            let mut raster = Vec::new();
            for (i, sample) in self.samples.iter().enumerate().skip(WARMUP as usize) {
                if sample.view != view || sample.capture {
                    continue;
                }
                cpu.push(sample.cpu_ms);
                transfer.push(sample.transfer_ms);
                if !self.samples[i - 1].capture && self.samples[i - 1].view == view {
                    intervals.extend(sample.frame_interval_ms);
                }
                if let Some((s, r)) = gpu.get(i) {
                    solver.extend(*s);
                    raster.extend(*r);
                }
            }
            json!({"cpu_submit_ms": percentiles(cpu), "cpu_blocking_tissue_read_ms": percentiles(transfer),
                "frame_interval_ms": percentiles(intervals), "gpu_tissue_ms": percentiles(solver), "gpu_draw_ms": percentiles(raster)})
        };
        let max = |read: fn(&Sample) -> f32| self.samples.iter().map(read).fold(0.0, f32::max);
        let mode = match (
            self.scene.facewarp.is_some(),
            self.scene.seat.is_some(),
            before,
        ) {
            (true, _, true) => "facewarp-reference",
            (true, _, false) => "facewarp-tracked",
            (false, false, false) => "planted-squat",
            (false, false, true) => "reference-squat",
            (false, true, false) => "chair-contact",
            (false, true, true) => "chair-reference",
        };
        let receipt = json!({
            "mode": mode,
            "adapter": self.adapter,
            "family": self.scene.family.name(),
            "invalid_tissue_frames": self.samples.iter().filter(|frame| !frame.tissue_valid).count(),
            "size": self.size,
            "frames": self.frames,
            "presented_frames": presented,
            "fixed_hz": 60,
            "timings": {"skin": view_stats(View::Skin), "cutaway": view_stats(View::Cutaway)},
            "max_ankle_slide_mm": max(|s| s.ankle_slide_mm),
            "max_ankle_height_error_mm": max(|s| s.ankle_height_error_mm),
            "min_sole_clearance_mm": self.samples.iter().map(|s| s.sole_clearance_mm).fold(f32::INFINITY, f32::min),
            "max_skin_tissue_correction_mm": max(|s| s.skin_delta_mm),
            "heart_bpm": {"start": self.samples[0].heart_bpm, "peak": max(|s| s.heart_bpm)},
            "capture_frames_excluded_from_timing": true,
            "facewarp": self.scene.facewarp.as_ref().map(|warp| json!({
                "eye_span_m": warp.eye_span_m(),
                "peak_frame": warp.peak_frame(),
                "last_reference_frame": warp.last_reference_frame(),
            })),
            "chair": self.scene.seat.as_ref().map(|seat| json!({
                "seat_height_mm": (seat.top - self.scene.ground) * 1000.0,
                "origin_m": seat.origin.to_array(),
                "seated_frame": seat::SEATED,
                "standing_frame": seat::STANDING,
                "seated": self.samples[seat::SEATED as usize].contact,
                "standing": self.samples[seat::STANDING as usize].contact,
                "max_skin_penetration_mm": self.samples.iter().filter_map(|s| s.contact).map(|s| s.skin_penetration_mm).fold(0.0, f32::max),
            })),
            "frames_data": self.samples.iter().enumerate().map(|(i,s)| json!({
                "frame": i, "depth": self.depth(i as u32), "view": s.view.name(),
                "ankle_slide_mm": s.ankle_slide_mm, "ankle_height_error_mm": s.ankle_height_error_mm,
                "sole_clearance_mm": s.sole_clearance_mm,
                "contact": s.contact,
                "facewarp": s.face,
            })).collect::<Vec<_>>()
        });
        std::fs::write(
            dir.join("receipt.json"),
            serde_json::to_vec_pretty(&receipt).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        println!(
            "{} on {}: {presented}/{} presented. Receipt {}",
            receipt["mode"],
            self.adapter,
            self.frames,
            dir.display()
        );
        Ok(())
    }

    fn gpu_times(&self) -> Result<Vec<(Option<f64>, Option<f64>)>, String> {
        let Some(queries) = &self.queries else {
            return Ok(Vec::new());
        };
        let size = u64::from(self.frames) * 32;
        let resolve = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Genny squat GPU queries"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read = draw::staging(&self.device, size);
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(queries, 0..self.frames * 4, &resolve, 0);
        enc.copy_buffer_to_buffer(&resolve, 0, &read, 0, size);
        self.queue.submit([enc.finish()]);
        let bytes = draw::mapped(&self.device, &read)?;
        let period = f64::from(self.queue.get_timestamp_period()) / 1.0e6;
        Ok(bytes
            .chunks_exact(32)
            .map(|row| {
                let at = |i: usize| {
                    u64::from_le_bytes(row[i * 8..i * 8 + 8].try_into().expect("timestamp"))
                };
                let elapsed =
                    |a, b| (at(a) != 0 && at(b) > at(a)).then(|| (at(b) - at(a)) as f64 * period);
                (elapsed(0, 1), elapsed(2, 3))
            })
            .collect())
    }
}

fn percentiles(mut values: Vec<f64>) -> serde_json::Value {
    if values.is_empty() {
        return serde_json::Value::Null;
    }
    values.sort_by(f64::total_cmp);
    let at = |p: f64| values[((values.len() - 1) as f64 * p).ceil() as usize];
    json!({"samples":values.len(),"p50":at(0.50),"p95":at(0.95)})
}

fn chair_still(frame: u32) -> Option<&'static str> {
    match frame {
        0 => Some("standing-start"),
        70 => Some("lowering"),
        seat::SEATED => Some("seated"),
        seat::RISE => Some("rising"),
        seat::STANDING => Some("standing-end"),
        _ => None,
    }
}

struct App {
    args: Args,
    window: Option<Arc<Window>>,
    surface: Option<SurfaceSwapchainPresenter<'static>>,
    run: Option<Run>,
    present_retry: Retry,
    next_frame: Instant,
    frame: u32,
    presented: u32,
    input: bool,
    depth: f32,
    view: View,
    yaw: f32,
    auto: Option<u32>,
    failure: Option<String>,
}
impl App {
    fn start(&mut self, event: &ActiveEventLoop) -> Result<(), String> {
        let window = Arc::new(
            event
                .create_window(
                    Window::default_attributes()
                        .with_title(format!("Genny + Instinct · {}", self.args.profile()))
                        .with_inner_size(winit::dpi::PhysicalSize::new(WIDTH, HEIGHT))
                        .with_active(true)
                        .with_window_level(if self.args.replay.is_some() {
                            WindowLevel::AlwaysOnTop
                        } else {
                            WindowLevel::Normal
                        }),
                )
                .map_err(|e| e.to_string())?,
        );
        let instance = wgpu::Instance::default();
        let raw = instance
            .create_surface(Arc::clone(&window))
            .map_err(|e| e.to_string())?;
        let adapter = adapter(&instance, Some(&raw))?;
        let (device, queue) = device(&adapter)?;
        let size = window.inner_size();
        let surface =
            SurfaceSwapchainPresenter::new(raw, &adapter, &device, size.width, size.height, false);
        self.run = Some(Run::new(
            &adapter,
            device,
            queue,
            surface.format(),
            self.args.replay.is_some(),
            self.args.family,
            &self.args.bundle,
            self.args.chair,
            self.args.facewarp.as_deref(),
        )?);
        window.set_visible(true);
        window.focus_window();
        self.surface = Some(surface);
        self.window = Some(window);
        self.next_frame = Instant::now();
        Ok(())
    }

    fn switch_family(&mut self, family: Family) -> Result<(), String> {
        let (Some(run), Some(surface)) = (&mut self.run, &self.surface) else {
            return Ok(());
        };
        if self.args.replay.is_some() || self.args.chair || run.scene.family == family {
            return Ok(());
        }
        let new = Scene::new(&run.device, &run.queue, family, &self.args.bundle)?;
        run.draw = Draw::new(&run.device, &run.queue, surface.format(), new.ground);
        run.scene = new;
        self.depth = 0.0;
        self.input = false;
        self.auto = None;
        Ok(())
    }

    fn frame(&mut self, event: &ActiveEventLoop) -> Result<(), String> {
        let (Some(run), Some(surface), Some(window)) =
            (&mut self.run, &mut self.surface, &self.window)
        else {
            return Ok(());
        };
        if self.args.replay.is_some() && self.frame >= run.frames {
            return Ok(());
        }
        let frame = match surface.acquire_frame(&run.device) {
            Ok(frame) => frame,
            Err(error) => {
                self.present_retry
                    .miss(Instant::now(), error, self.args.replay.is_some())?;
                return Ok(());
            }
        };
        if let Some(dir) = &self.args.replay {
            run.replay_frame(&frame.texture, self.frame, dir, self.args.before, false)?;
        } else {
            if let Some(replay) = self.auto {
                self.depth = run.depth(replay);
                self.auto = ((replay + 1) < run.frames).then_some(replay + 1);
            } else {
                let direction = if self.input { 1.0 } else { -1.0 };
                self.depth = (self.depth + direction * DT).clamp(0.0, 1.0);
            }
            run.draw(
                &frame.texture,
                self.depth,
                self.view,
                !self.args.before,
                self.yaw,
                None,
            )?;
        }
        surface.present(&run.queue, frame);
        self.present_retry.presented();
        self.frame += 1;
        self.presented += 1;
        if self.frame % 20 == 0 {
            window.set_title(&format!(
                "Genny {} + Instinct · {} · {:.0} bpm · {} · {}",
                run.scene.family.name(),
                self.view.name(),
                run.scene.heart_bpm,
                run.scene.contact.map_or_else(
                    || format!("{:.1} mm ankle drift", run.scene.ankle_slip_mm),
                    |contact| format!("{:.1} mm seat penetration", contact.skin_penetration_mm),
                ),
                self.args.profile()
            ));
        }
        if self.frame == run.frames
            && let Some(dir) = &self.args.replay
        {
            run.finish(dir, self.args.before, self.presented)?;
            event.exit();
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.start(event)
        {
            self.failure = Some(error);
            event.exit();
        }
    }
    fn window_event(&mut self, event: &ActiveEventLoop, _: WindowId, what: WindowEvent) {
        match what {
            WindowEvent::CloseRequested => event.exit(),
            WindowEvent::Focused(false) => self.input = false,
            WindowEvent::Occluded(false) => self.present_retry.wake(),
            WindowEvent::Resized(size) => {
                if let (Some(surface), Some(run)) = (&mut self.surface, &self.run) {
                    surface.resize(&run.device, size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::KeyboardInput { event: key, .. } => {
                if let PhysicalKey::Code(code) = key.physical_key {
                    let down = key.state.is_pressed();
                    match code {
                        KeyCode::Space => {
                            self.input = down;
                            if down {
                                self.auto = None;
                            }
                        }
                        KeyCode::Escape if down => event.exit(),
                        KeyCode::F1 | KeyCode::F2 | KeyCode::F3 if down && !key.repeat => {
                            let family = match code {
                                KeyCode::F1 => Family::V5,
                                KeyCode::F2 => Family::Caveman,
                                _ => Family::Character,
                            };
                            if let Err(error) = self.switch_family(family) {
                                eprintln!("{error}");
                            }
                        }
                        KeyCode::Digit1 if down => self.view = View::Skin,
                        KeyCode::Digit2 if down => self.view = View::Cutaway,
                        KeyCode::Digit3 if down => self.view = View::Bones,
                        KeyCode::ArrowLeft if down => self.yaw -= 0.12,
                        KeyCode::ArrowRight if down => self.yaw += 0.12,
                        KeyCode::KeyR if down && !key.repeat => self.auto = Some(0),
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(error) = self.frame(event) {
                    self.failure = Some(error);
                    event.exit();
                }
            }
            _ => {}
        }
    }
    fn about_to_wait(&mut self, event: &ActiveEventLoop) {
        let now = Instant::now();
        let next = self
            .present_retry
            .retry_at()
            .map_or(self.next_frame, |retry| retry.max(self.next_frame));
        if now >= next {
            self.next_frame = now + FRAME_DURATION;
            if let Some(window) = &self.window {
                window.request_redraw();
            }
            event.set_control_flow(ControlFlow::WaitUntil(self.next_frame));
        } else {
            event.set_control_flow(ControlFlow::WaitUntil(next));
        }
    }
}

fn main() -> Result<(), String> {
    let args = args()?;
    if let Some(dir) = &args.replay {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        if args.record {
            let layers: &[_] = if args.facewarp.is_some() {
                &["skin"]
            } else {
                &["skin", "cutaway"]
            };
            for layer in layers {
                std::fs::create_dir_all(dir.join(format!("motion-{layer}")))
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    if args.headless || args.face_preview.is_some() {
        let instance = wgpu::Instance::default();
        let adapter = adapter(&instance, None)?;
        let (device, queue) = device(&adapter)?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Genny squat headless replay"),
            size: wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let mut run = Run::new(
            &adapter,
            device,
            queue,
            format,
            args.replay.is_some(),
            args.family,
            &args.bundle,
            args.chair,
            args.facewarp.as_deref(),
        )?;
        if let Some(path) = &args.face_preview {
            run.draw.face_closeup = true;
            let yaw = 0.10;
            run.draw(&texture, 0.0, View::Skin, true, yaw, None)?;
            return run
                .draw
                .capture(&run.device, &run.queue, &run.scene, View::Skin, yaw, path);
        }
        let dir = args.replay.as_deref().expect("replay path validated");
        for frame in 0..run.frames {
            run.replay_frame(&texture, frame, dir, args.before, args.record)?;
        }
        return run.finish(dir, args.before, 0);
    }
    let now = Instant::now();
    println!("{}", args.profile());
    let mut app = App {
        args,
        window: None,
        surface: None,
        run: None,
        present_retry: Retry::default(),
        next_frame: now,
        frame: 0,
        presented: 0,
        input: false,
        depth: 0.0,
        view: View::Skin,
        yaw: 0.82,
        auto: None,
        failure: None,
    };
    let mut events = EventLoop::builder();
    #[cfg(target_os = "macos")]
    {
        use winit::platform::macos::{ActivationPolicy, EventLoopBuilderExtMacOS};
        events.with_activation_policy(ActivationPolicy::Regular);
        events.with_activate_ignoring_other_apps(true);
    }
    events
        .build()
        .map_err(|e| e.to_string())?
        .run_app(&mut app)
        .map_err(|e| e.to_string())?;
    app.failure.map_or(Ok(()), Err)
}
