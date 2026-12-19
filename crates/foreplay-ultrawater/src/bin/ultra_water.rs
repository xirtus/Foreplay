//! Ultra Water in Rust (port of the Gelatin island, MIT, (c) 2026 Humpalumps).
//!
//! Capture: `ultra_water --capture DIR --views "Open ocean,Golden hour" --width 1280 --height 720 --frames N`
//! renders N fixed 1/60 s frames per view (so waves and foam settle) and writes
//! `DIR/<view>.png` (spaces -> '-', lower case).
//!
//! Window: `ultra_water [--view NAME] [--msaa 1|4]`. Free camera like upstream
//! (navigation.js speed): WASD move, Space/E up, Q down, Shift x3, left-drag look.
//! N / P: next / previous release view; T: toggle the tour.
//! J: ride a jet ski (selects 'Jet ski chase', or toggles the chase camera on
//! a jet ski view); while riding W/S throttle, A/D steer (navigation.js ->
//! `JetPilot.steer`), the camera follows (`trackPose` + `followOrbit`);
//! Esc or J leaves the ride (Esc otherwise quits).
//!
//! The whole island (`IslandScene`) is drawn by default; `--sea` draws the open
//! sea alone. `--quality ultra` turns on the native-only Ultra tier
//! (`foreplay_ultrawater::ultra`; desktop is the faithful default).
use foreplay_ultrawater::app::benchmark::{ViewTiming, profile_jet_ski, profile_view};
use foreplay_ultrawater::app::frame::{capture_view, Frame, OpaqueScene, Quality, SceneContext};
use foreplay_ultrawater::app::island::IslandScene;
use foreplay_ultrawater::app::jet_ski_replay::MIN_JET_SKI_REPLAY_STEPS;
use foreplay_ultrawater::app::neptune_ocean::NeptuneOceanStatus;
use foreplay_ultrawater::scene::navigation::NavKey;
use foreplay_ultrawater::app::views::{self, Pose};
use foreplay_ultrawater::build::Build;
use foreplay_ultrawater::gpu::headless::{self, DeviceOptions};
use serde::Serialize;
use std::collections::HashSet;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum OceanChoice {
    Triton,
    TritonRt,
    Neptune,
    NeptuneRt,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum FallsChoice {
    Triton,
    Neptune,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum ClarityChoice {
    Triton,
    Neptune,
}

#[derive(Default)]
struct RayCounts {
    triton: Option<u64>,
    neptune: Option<u64>,
}

#[derive(Debug, Serialize)]
struct BenchmarkRun<'a> {
    adapter: &'a str,
    backend: String,
    quality: &'a str,
    build: &'static str,
    ocean: OceanChoice,
    falls: FallsChoice,
    clarity: ClarityChoice,
    jet_ski_replay: bool,
    live_coast_waves: bool,
    procedural_live_coast: bool,
    width: u32,
    height: u32,
    render_width: u32,
    render_height: u32,
    msaa: u32,
    warmup_frames: u32,
    gpu_allocated_bytes: Option<u64>,
    gpu_reserved_bytes: Option<u64>,
    neptune_rt_triangles: Option<u64>,
    triton_rt_triangles: Option<u64>,
    neptune_ocean_bytes: Option<OceanResourceBytes>,
    neptune_falls_simulation_bytes: Option<usize>,
    views: Vec<ViewTiming>,
}

#[derive(Debug, Serialize)]
struct OceanResourceBytes {
    solver: usize,
    renderer: usize,
    forward_depth: usize,
}

struct Args {
    capture: Option<String>,
    bench_json: Option<String>,
    warmup: u32,
    ocean: OceanChoice,
    falls: FallsChoice,
    clarity: ClarityChoice,
    jet_ski_replay: bool,
    live_coast: bool,
    views: Vec<String>,
    width: u32,
    height: u32,
    frames: u32,
    msaa: Option<u32>,
    sea: bool,
    /// uw4-live: `--build live|src` (default live).
    build: Build,
    /// uw4-beyond: `--quality desktop|ultra|mobile|speed`.
    quality: String,
    /// uw4-beyond: `--ultra "ss=2,angular=768,refl=1,shadow=8192,float=2048,spray=150000"`
    /// overrides single Ultra knobs (implies `--quality ultra`), for A/B costs.
    ultra: Vec<(String, String)>,
}

impl Args {
    fn device_options(&self) -> DeviceOptions {
        DeviceOptions {
            ray_queries: matches!(self.ocean, OceanChoice::TritonRt | OceanChoice::NeptuneRt),
        }
    }

    fn configure_water(&self, frame: &mut Frame) -> Result<RayCounts, String> {
        let mut rays = RayCounts::default();
        match self.ocean {
            OceanChoice::Triton => {}
            OceanChoice::TritonRt => {
                let triangles = frame.enable_triton_rt()?;
                eprintln!("Triton ocean ray queries: {triangles} static triangles");
                rays.triton = Some(triangles);
            }
            OceanChoice::Neptune => frame.enable_neptune_ocean(false)?,
            OceanChoice::NeptuneRt => {
                frame.enable_neptune_ocean(true)?;
                match frame.neptune_ocean_status() {
                    Some(NeptuneOceanStatus::RayTraced { triangles }) if triangles > 0 => {
                        eprintln!("Neptune ocean ray queries: {triangles} static triangles");
                        rays.neptune = Some(triangles);
                    }
                    _ => return Err("no ray-traced Neptune geometry was bound".into()),
                }
            }
        }
        if self.falls == FallsChoice::Neptune {
            frame.enable_neptune_falls()?;
        }
        if self.clarity == ClarityChoice::Neptune {
            frame.enable_neptune_clarity();
        }
        Ok(rays)
    }

    fn quality(&self) -> Quality {
        let q = match self.quality.as_str() {
            "desktop" => Quality::desktop(),
            "ultra" => Quality::ultra(),
            "mobile" => Quality::mobile(),
            "speed" => Quality::speed(),
            other => panic!("unknown --quality {other} (desktop, ultra, mobile, speed)"),
        };
        let mut q = Quality {
            msaa: self.msaa.unwrap_or(q.msaa),
            procedural_live_coast: self.live_coast || self.ocean == OceanChoice::TritonRt,
            ..q
        };
        if !self.ultra.is_empty() {
            let mut u = q.ultra.unwrap_or_else(foreplay_ultrawater::ultra::Ultra::standard);
            for (k, v) in &self.ultra {
                match k.as_str() {
                    "ss" => u.supersample = v.parse().expect("ss"),
                    "angular" => u.ocean_angular = v.parse().expect("angular"),
                    "refl" => u.reflection_scale = v.parse().expect("refl"),
                    "shadow" => u.sun_shadow = v.parse().expect("shadow"),
                    "float" => u.float_shadow = v.parse().expect("float"),
                    "spray" => u.spray_emitters = v.parse().expect("spray"),
                    "whitecaps" => u.whitecaps = v == "1" || v == "true",
                    _ => panic!("unknown --ultra key {k}"),
                }
            }
            q.reflection_scale = u.reflection_scale;
            q.ultra = Some(u);
        }
        q
    }
}

/// The scene builder: the island, or nothing (`--sea`).
fn scenes(sea: bool) -> impl FnOnce(&mut SceneContext<'_>) -> Vec<Box<dyn OpaqueScene>> {
    move |ctx| if sea { Vec::new() } else { IslandScene::build(ctx) }
}

fn parse() -> Args {
    let mut a = Args {
        capture: None, bench_json: None, warmup: 45,
        ocean: OceanChoice::Triton, falls: FallsChoice::Triton,
        clarity: ClarityChoice::Triton, jet_ski_replay: false, live_coast: false,
        views: Vec::new(), width: 1280, height: 720, frames: 120, msaa: None, sea: false, quality: "desktop".into(), ultra: Vec::new(), build: Build::Live };
    let mut frames = None;
    let mut falls = None;
    let mut clarity = None;
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--capture" => a.capture = Some(v()),
            "--views" | "--view" => a.views = v().split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect(),
            "--width" => a.width = v().parse().expect("--width"),
            "--height" => a.height = v().parse().expect("--height"),
            "--frames" => frames = Some(v().parse().expect("--frames")),
            "--jet-ski-replay" => a.jet_ski_replay = true,
            "--live-coast" => a.live_coast = true,
            "--warmup" => a.warmup = v().parse().expect("--warmup"),
            "--bench-json" => a.bench_json = Some(v()),
            "--ocean" => a.ocean = match v().as_str() {
                "triton" => OceanChoice::Triton,
                "triton-rt" => OceanChoice::TritonRt,
                "neptune" => OceanChoice::Neptune,
                "neptune-rt" => OceanChoice::NeptuneRt,
                _ => panic!("--ocean expects triton, triton-rt, neptune or neptune-rt"),
            },
            "--falls" => falls = Some(match v().as_str() {
                "triton" => FallsChoice::Triton,
                "neptune" => FallsChoice::Neptune,
                _ => panic!("--falls expects triton or neptune"),
            }),
            "--clarity" => clarity = Some(match v().as_str() {
                "triton" => ClarityChoice::Triton,
                "neptune" => ClarityChoice::Neptune,
                _ => panic!("--clarity expects triton or neptune"),
            }),
            "--msaa" => a.msaa = Some(v().parse().expect("--msaa")),
            "--quality" => a.quality = v(),
            "--ultra" => {
                a.ultra = v().split(',').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.trim().to_string(), v.trim().to_string())).collect();
                a.quality = "ultra".into();
            }
            "--sea" => a.sea = true,
            "--build" => a.build = Build::parse(&v()).expect("--build live|src"),
            "--help" | "-h" => {
                println!("ultra_water [--capture DIR --views \"A,B\" --width W --height H --frames N] [--view NAME] [--msaa 1|4] [--quality desktop|ultra|mobile|speed] [--sea] [--build live|src]");
                println!("  [--ocean triton|triton-rt|neptune|neptune-rt] [--falls triton|neptune] [--clarity triton|neptune]");
                println!("  triton-rt defaults to Neptune clarity, Neptune falls and Live coastal waves.");
                println!("  --live-coast uses the same coast material fallback for a raster comparison.");
                println!("  Capture profiling: [--bench-json FILE --warmup N --frames N] [--jet-ski-replay]");
                std::process::exit(0);
            }
            _ => panic!("unknown argument {k}"),
        }
    }
    let hybrid = a.ocean == OceanChoice::TritonRt;
    a.falls = falls.unwrap_or(if hybrid { FallsChoice::Neptune } else { FallsChoice::Triton });
    a.clarity = clarity.unwrap_or(if hybrid { ClarityChoice::Neptune } else { ClarityChoice::Triton });
    a.frames = frames.unwrap_or(if a.jet_ski_replay { 180 } else { 120 });
    if a.views.is_empty() {
        a.views.push(if a.jet_ski_replay { "Jet ski chase" } else { "Open ocean" }.into());
    }
    let replay_total = if a.bench_json.is_some() { a.frames.saturating_add(a.warmup) } else { a.frames };
    if a.jet_ski_replay && (a.capture.is_none() || a.views != ["Jet ski chase"] || a.sea || replay_total <= MIN_JET_SKI_REPLAY_STEPS) {
        panic!("--jet-ski-replay needs --capture, the Jet ski chase island view and at least {} total frames", MIN_JET_SKI_REPLAY_STEPS + 1);
    }
    if a.bench_json.is_some() && (a.capture.is_none() || a.views.len() != 1) {
        panic!("--bench-json needs --capture and exactly one view");
    }
    a
}

/// navigation.js keys (`KeyW`, `KeyA`, `KeyS`, `KeyD`).
fn nav_key(code: KeyCode) -> Option<NavKey> {
    match code {
        KeyCode::KeyW => Some(NavKey::W),
        KeyCode::KeyA => Some(NavKey::A),
        KeyCode::KeyS => Some(NavKey::S),
        KeyCode::KeyD => Some(NavKey::D),
        _ => None,
    }
}

fn file_name(view: &str) -> String {
    view.to_lowercase().replace(' ', "-") + ".png"
}

fn window_render_size(quality: Quality, width: u32, height: u32) -> (u32, u32) {
    let scale = |dimension: u32| ((dimension as f32 * quality.resolution).round() as u32).max(1);
    (scale(width), scale(height))
}

fn main() {
    let args = parse();
    if let Some(dir) = &args.capture {
        capture(&args, dir);
        return;
    }
    let event_loop = EventLoop::new().expect("event loop");
    let mut app = App { args, state: None };
    event_loop.run_app(&mut app).expect("run");
}

fn capture(args: &Args, dir: &str) {
    let (device, queue, info) = headless::device_with_options(args.device_options()).expect("GPU");
    eprintln!("adapter {}", info.name);
    device.on_uncaptured_error(Arc::new(|e| panic!("wgpu: {e}")));
    let quality = Quality { build: args.build, ..args.quality() };
    let t0 = std::time::Instant::now();
    let mut frame = Frame::new(&device, &queue, quality, wgpu::TextureFormat::Rgba8Unorm, args.width, args.height, scenes(args.sea));
    let ray_counts = args.configure_water(&mut frame).expect("water backend");
    eprintln!("setup {:.1} s", t0.elapsed().as_secs_f64());
    std::fs::create_dir_all(dir).expect("capture dir");
    let mut timings = Vec::new();
    for v in &args.views {
        let t = std::time::Instant::now();
        let px = if args.jet_ski_replay {
            let (warmup, measured) = if args.bench_json.is_some() { (args.warmup, args.frames) } else { (1, args.frames - 1) };
            let (pixels, timing) = profile_jet_ski(&mut frame, warmup, measured).expect("scripted jet ski replay");
            if let Some(replay) = &timing.jet_ski_replay {
                eprintln!("Jet ski replay: {}", serde_json::to_string(replay).expect("replay telemetry"));
            }
            timings.push(timing);
            pixels
        } else if args.bench_json.is_some() {
            let (pixels, timing) = profile_view(&mut frame, v, args.warmup, args.frames).expect("profile replay");
            eprintln!("{v}: {:.3} ms median drained latency across {} measured frames", timing.latency_ms.median, timing.samples);
            timings.push(timing);
            pixels
        } else {
            let Some(pixels) = capture_view(&mut frame, v, args.frames) else {
                eprintln!("unknown view {v}");
                continue;
            };
            pixels
        };
        let path = std::path::Path::new(dir).join(file_name(v));
        image::save_buffer(&path, &px, args.width, args.height, image::ColorType::Rgba8).expect("png");
        eprintln!("{v}: output {} ({:.1} s including capture)", path.display(), t.elapsed().as_secs_f64());
    }
    if let Some(path) = &args.bench_json {
        let allocator = device.generate_allocator_report();
        let targets = frame.targets.as_ref().expect("capture targets");
        let report = BenchmarkRun {
            adapter: &info.name,
            backend: format!("{:?}", info.backend),
            quality: &args.quality,
            build: if args.build.is_live() { "live" } else { "src" },
            ocean: args.ocean,
            falls: args.falls,
            clarity: args.clarity,
            jet_ski_replay: args.jet_ski_replay,
            live_coast_waves: frame.surface.live && frame.surface.curl.is_some(),
            procedural_live_coast: frame.uses_procedural_live_coast(),
            width: args.width,
            height: args.height,
            render_width: targets.width,
            render_height: targets.height,
            msaa: targets.msaa,
            warmup_frames: args.warmup,
            gpu_allocated_bytes: allocator.as_ref().map(|report| report.total_allocated_bytes),
            gpu_reserved_bytes: allocator.as_ref().map(|report| report.total_reserved_bytes),
            neptune_rt_triangles: ray_counts.neptune,
            triton_rt_triangles: ray_counts.triton,
            neptune_ocean_bytes: frame.neptune_ocean_allocations().map(|bytes| OceanResourceBytes {
                solver: bytes.solver_bytes,
                renderer: bytes.renderer_bytes,
                forward_depth: bytes.depth_bytes,
            }),
            neptune_falls_simulation_bytes: frame.neptune_falls_allocated_simulation_bytes(),
            views: timings,
        };
        std::fs::write(path, serde_json::to_vec_pretty(&report).expect("serialize benchmark")).expect("write benchmark");
    }
}

/// Free camera (yaw/pitch around the eye), integrated like navigation.js `step`.
struct FreeCam {
    yaw: f64,
    pitch: f64,
    vel: [f64; 3],
}

impl FreeCam {
    fn from_pose(p: &Pose) -> Self {
        let d = [p.target[0] - p.eye[0], p.target[1] - p.eye[1], p.target[2] - p.eye[2]];
        Self { yaw: d[2].atan2(d[0]), pitch: d[1].atan2(d[0].hypot(d[2])), vel: [0.0; 3] }
    }

    fn step(&mut self, eye: &mut [f64; 3], keys: &HashSet<KeyCode>, dt: f64) -> Pose {
        let k = |c| keys.contains(&c) as i32 as f64;
        let forward = k(KeyCode::KeyW) - k(KeyCode::KeyS);
        let right = k(KeyCode::KeyD) - k(KeyCode::KeyA);
        let up = k(KeyCode::Space).max(k(KeyCode::KeyE)) - k(KeyCode::KeyQ);
        let boost = keys.contains(&KeyCode::ShiftLeft) || keys.contains(&KeyCode::ShiftRight);
        // navigation.js: speed = clamp(height * .25, 3.6, 75) * (boost ? 3 : 1)
        let speed = (eye[1].abs() * 0.25).clamp(3.6, 75.0) * if boost { 3.0 } else { 1.0 };
        let (s, c) = self.yaw.sin_cos();
        let goal = [speed * (forward * c - right * s), speed * up, speed * (forward * s + right * c)];
        // Analytic response (18 / s) so 30 and 240 Hz cover the same distance.
        let response = 18.0;
        let mix = -(-response * dt).exp_m1();
        let lag = mix / response;
        for i in 0..3 {
            eye[i] += goal[i] * dt + (self.vel[i] - goal[i]) * lag;
            self.vel[i] += (goal[i] - self.vel[i]) * mix;
        }
        let (ps, pc) = self.pitch.sin_cos();
        Pose { eye: *eye, target: [eye[0] + c * pc, eye[1] + ps, eye[2] + s * pc] }
    }
}

struct State {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    frame: Frame,
    cam: FreeCam,
    keys: HashSet<KeyCode>,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
    free: bool,
    last: std::time::Instant,
    view_index: usize,
}

struct App {
    args: Args,
    state: Option<State>,
}

impl App {
    fn select(&mut self, index: usize) {
        let Some(s) = &mut self.state else { return };
        s.view_index = index % views::RELEASE_TOUR.len();
        let name = views::RELEASE_TOUR[s.view_index].0;
        s.frame.select_view(name, false);
        s.cam = FreeCam::from_pose(&s.frame.pose);
        s.free = false;
        s.window.set_title(&format!("Ultra Water (Rust) - {name}"));
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let window = Arc::new(el.create_window(Window::default_attributes().with_title("Ultra Water (Rust)").with_inner_size(winit::dpi::PhysicalSize::new(self.args.width, self.args.height))).expect("window"));
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone()).expect("surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), force_fallback_adapter: false, ..Default::default() })).expect("adapter");
        let (device, queue) = headless::request_device_with_options(&adapter, self.args.device_options()).expect("device");
        let caps = surface.get_capabilities(&adapter);
        // PostFX encodes sRGB itself (AgX + sRGB + dither): take a non-sRGB swap format.
        let format = caps.formats.iter().copied().find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm)).unwrap_or(caps.formats[0].remove_srgb_suffix());
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
        };
        surface.configure(&device, &config);
        let quality = Quality { build: self.args.build, ..self.args.quality() };
        let (render_width, render_height) = window_render_size(quality, config.width, config.height);
        let mut frame = Frame::new(
            &device,
            &queue,
            quality,
            format,
            render_width,
            render_height,
            scenes(self.args.sea),
        );
        self.args.configure_water(&mut frame).expect("water backend");
        let cam = FreeCam::from_pose(&frame.pose);
        self.state = Some(State { window, surface, config, frame, cam, keys: HashSet::new(), dragging: false, last_cursor: None, free: false, last: std::time::Instant::now(), view_index: 0 });
        let start = self.args.views.first().and_then(|v| views::RELEASE_TOUR.iter().position(|(n, _)| n == v)).unwrap_or(13);
        self.select(start);
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let Some(s) = &mut self.state {
                    s.config.width = size.width.max(1);
                    s.config.height = size.height.max(1);
                    s.surface.configure(s.frame.device(), &s.config);
                    let (render_width, render_height) =
                        window_render_size(s.frame.quality, s.config.width, s.config.height);
                    s.frame.sync_target_sizes(render_width, render_height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let Some(s) = &mut self.state else { return };
                if event.state == ElementState::Pressed {
                    if !event.repeat {
                        let idx = s.view_index;
                        match code {
                            KeyCode::KeyN => return self.select(idx + 1),
                            KeyCode::KeyP => return self.select(idx + views::RELEASE_TOUR.len() - 1),
                            KeyCode::KeyT => {
                                s.frame.touring = !s.frame.touring;
                                if s.frame.touring {
                                    s.frame.tour_index = 0;
                                    s.frame.repeat_tour = true;
                                    s.frame.select_view(views::RELEASE_TOUR[0].0, true);
                                    s.free = false;
                                }
                                return;
                            }
                            KeyCode::KeyJ => {
                                s.frame.toggle_ride();
                                s.free = false;
                                return;
                            }
                            KeyCode::Escape => {
                                if !s.frame.leave_ride() {
                                    el.exit();
                                }
                                return;
                            }
                            _ => {}
                        }
                    }
                    let shift = s.keys.contains(&KeyCode::ShiftLeft) || s.keys.contains(&KeyCode::ShiftRight);
                    if s.frame.riding()
                        && let Some(k) = nav_key(code)
                    {
                        if !event.repeat {
                            s.frame.key_down(k, shift);
                        }
                        return;
                    }
                    if matches!(code, KeyCode::KeyW | KeyCode::KeyA | KeyCode::KeyS | KeyCode::KeyD | KeyCode::Space | KeyCode::KeyE | KeyCode::KeyQ) && !s.free {
                        s.free = true;
                        s.cam = FreeCam::from_pose(&s.frame.pose);
                    }
                    s.keys.insert(code);
                } else {
                    s.keys.remove(&code);
                    if let Some(k) = nav_key(code) {
                        let shift = s.keys.contains(&KeyCode::ShiftLeft) || s.keys.contains(&KeyCode::ShiftRight);
                        s.frame.key_up(k, shift);
                    }
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                if let Some(s) = &mut self.state {
                    s.dragging = state == ElementState::Pressed;
                    s.last_cursor = None;
                    if s.dragging && !s.free {
                        s.free = true;
                        s.cam = FreeCam::from_pose(&s.frame.pose);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(s) = &mut self.state
                    && s.dragging
                {
                    if let Some((x, y)) = s.last_cursor {
                        s.cam.yaw += (position.x - x) * 0.004;
                        s.cam.pitch = (s.cam.pitch - (position.y - y) * 0.004).clamp(-1.55, 1.55);
                    }
                    s.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::RedrawRequested => {
                let Some(s) = &mut self.state else { return };
                let now = std::time::Instant::now();
                let dt = (now - s.last).as_secs_f64().min(0.1);
                s.last = now;
                if s.free {
                    let mut eye = s.frame.pose.eye;
                    let pose = s.cam.step(&mut eye, &s.keys, dt);
                    s.frame.set_camera_pose(pose);
                }
                let tex = match s.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                    wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                        s.surface.configure(s.frame.device(), &s.config);
                        return;
                    }
                    _ => return,
                };
                let view = tex.texture.create_view(&Default::default());
                s.frame.render_frame(dt, &view);
                s.window.pre_present_notify();
                s.frame.queue().present(tex);
                s.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(s) = &self.state {
            s.window.request_redraw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_render_size_applies_quality_scale() {
        let mobile = Quality::mobile();
        assert_eq!(window_render_size(mobile, 1280, 720), (768, 432));
        assert_eq!(window_render_size(mobile, 801, 501), (481, 301));
        assert_eq!(window_render_size(mobile, 0, 1), (1, 1));
        assert_eq!(window_render_size(Quality::desktop(), 801, 501), (801, 501));
        assert_eq!(window_render_size(Quality::ultra(), 801, 501), (801, 501));
    }
}
