//! Raindrop macro showcase.
//!
//! Window (default): `raindrop_macro [--set studio|garden] [--showcase | --slowmo F]`
//!   1 / 2        studio drop / garden rain
//!   Space        pause            Left / Right   step (slow-mo time)
//!   S            cycle speed: 1x, 10x, 40x, 200x, 1000x
//!   R            showcase speed ramps (realtime <-> 200x) on / off
//!   Mouse drag   orbit            Wheel          focus distance
//!   [ / ]        f-number         F              print GPU timings
//!
//! Headless capture: `--capture DIR --frames N [--fps 30] [--size 1920x1080]`
//! writes PNG frames plus `receipt.json` (camera, lens, speeds, events,
//! GPU pass timings when the adapter has timestamp queries).
//! Timing only: `--bench N` renders N frames and prints p50/p95 per pass.

use std::sync::Arc;
use std::time::Instant;

use foreplay_raindrops::gpu::{self, EventGpu, FrameParams, Renderer};
use foreplay_raindrops::physics::Impact;
use foreplay_raindrops::scene::{Camera, Schedule, Set, Timeline};

struct Opts {
    set: Set,
    timeline: Timeline,
    capture: Option<String>,
    frames: u32,
    fps: f32,
    width: u32,
    height: u32,
    start_wall: f32,
    bench: u32,
    render_scale: f32,
    f_number: Option<f32>,
}

fn parse() -> Opts {
    let mut o = Opts {
        set: Set::Studio,
        timeline: Timeline::constant(200.0),
        capture: None,
        frames: 60,
        fps: 30.0,
        width: 1920,
        height: 1080,
        start_wall: 0.0,
        bench: 0,
        render_scale: 1.0,
        f_number: None,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_default()
        };
        match a {
            "--set" => o.set = Set::parse(&next(&mut i)).unwrap_or(Set::Studio),
            "--slowmo" => o.timeline = Timeline::constant(next(&mut i).parse().unwrap_or(200.0)),
            "--showcase" => o.timeline = Timeline::showcase(),
            "--capture" => o.capture = Some(next(&mut i)),
            "--frames" => o.frames = next(&mut i).parse().unwrap_or(60),
            "--fps" => o.fps = next(&mut i).parse().unwrap_or(30.0),
            "--start" => o.start_wall = next(&mut i).parse().unwrap_or(0.0),
            "--bench" => o.bench = next(&mut i).parse().unwrap_or(120),
            "--fnumber" => o.f_number = next(&mut i).parse().ok(),
            "--scale" => o.render_scale = next(&mut i).parse().unwrap_or(1.0),
            "--size" => {
                let s = next(&mut i);
                if let Some((w, h)) = s.split_once('x') {
                    o.width = w.parse().unwrap_or(1920);
                    o.height = h.parse().unwrap_or(1080);
                }
            }
            "-h" | "--help" => {
                let help: Vec<&str> = include_str!("raindrop_macro.rs")
                    .lines()
                    .take(14)
                    .map(|l| l.trim_start_matches("//!").trim_start_matches(' '))
                    .collect();
                println!("{}", help.join("\n"));
                std::process::exit(0);
            }
            other => eprintln!("unknown argument {other}"),
        }
        i += 1;
    }
    o
}

fn adapter_and_device(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no GPU adapter");
    let mut features = wgpu::Features::empty();
    if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("raindrop_macro"),
        required_features: features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::default(),
        trace: wgpu::Trace::default(),
        experimental_features: wgpu::ExperimentalFeatures::default(),
    }))
    .expect("device");
    (adapter, device, queue)
}

/// Per-frame state shared by window and capture modes.
struct Show {
    set: Set,
    sched: Schedule,
    camera: Camera,
    timeline: Timeline,
    scratch: Vec<Impact>,
    events: Vec<EventGpu>,
}

impl Show {
    fn new(set: Set, mut timeline: Timeline) -> Self {
        align(&mut timeline, set);
        Self {
            set,
            sched: Schedule::for_set(set),
            camera: Camera::for_set(set),
            timeline,
            scratch: Vec::new(),
            events: Vec::new(),
        }
    }

    fn switch(&mut self, set: Set) {
        self.set = set;
        align(&mut self.timeline, set);
        self.sched = Schedule::for_set(set);
        self.camera = Camera::for_set(set);
    }

    /// Frame parameters at simulation time `sim_t` for a display of `fps`.
    fn params(&mut self, sim_t: f32, factor: f32, fps: f32, frame_index: u32) -> FrameParams {
        gpu::events_for(&self.sched, &self.camera, sim_t, &mut self.scratch, &mut self.events);
        // Shutter: 180 degrees of the display frame in slow motion; at real
        // speed a fast 1/500 s macro shutter so rain reads as short streaks.
        let shutter = (0.5 / fps.max(24.0)).min(if factor < 4.0 { 1.0 / 500.0 } else { 1.0 }) / factor;
        FrameParams {
            set: self.set,
            camera: self.camera,
            t: sim_t,
            shutter,
            frame_index,
            exposure: match self.set {
                Set::Studio => 1.4,
                Set::Garden => 0.8,
            },
            slowmo: factor,
            grain: 0.012,
        }
    }
}

/// Line the showcase's slow-motion hold up with this set's hero impact.
fn align(t: &mut Timeline, set: Set) {
    match set {
        Set::Studio => t.align_hero(0.03, foreplay_raindrops::scene::STUDIO_CYCLE),
        Set::Garden => t.align_hero(0.08, foreplay_raindrops::scene::GARDEN_HERO_PERIOD),
    }
}

fn percentiles(mut v: Vec<f32>) -> (f32, f32) {
    if v.is_empty() {
        return (0.0, 0.0);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    (v[v.len() / 2], v[(v.len() * 95 / 100).min(v.len() - 1)])
}

fn capture(o: &Opts) {
    let instance = wgpu::Instance::default();
    let (adapter, device, queue) = adapter_and_device(&instance, None);
    let info = adapter.get_info();
    eprintln!("adapter: {} ({:?})", info.name, info.backend);
    let w = o.width;
    let h = o.height;
    let rw = ((w as f32) * o.render_scale) as u32;
    let rh = ((h as f32) * o.render_scale) as u32;
    let fmt = wgpu::TextureFormat::Rgba8Unorm;
    let renderer = Renderer::new(&device, &queue, fmt, rw, rh);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("capture"),
        size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let bpr = (rw * 4).div_ceil(256) * 256;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (bpr * rh) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut show = Show::new(o.set, o.timeline.clone());
    if let Some(n) = o.f_number {
        show.camera.f_number = n;
    }
    let dir = o.capture.clone();
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).expect("capture dir");
    }
    let n = if o.bench > 0 { o.bench } else { o.frames };
    let mut timings: Vec<[f32; 3]> = Vec::new();
    let mut frames_json = Vec::new();
    // Submit-to-idle wall time per frame: a fallback when the adapter has no
    // timestamp queries (e.g. Apple Paravirtual on CI runners).
    let mut wall_ms: Vec<f32> = Vec::new();
    let t_start = Instant::now();
    for f in 0..n {
        let wall = o.start_wall + f as f32 / o.fps;
        let factor = show.timeline.factor_at(wall);
        let sim_t = show.timeline.sim_time(wall);
        let fp = show.params(sim_t, factor, o.fps, f);
        let uni = fp.uniform(&show.sched, show.events.len(), rw, rh, false);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        renderer.encode(&queue, &mut enc, &view, &uni, &show.events);
        if dir.is_some() {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(rh) },
                },
                wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            );
        }
        let t_sub = Instant::now();
        queue.submit(Some(enc.finish()));
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        if f >= 3 {
            wall_ms.push(t_sub.elapsed().as_secs_f32() * 1000.0);
        }
        if let Some(t) = renderer.read_timings(&device) {
            timings.push(t);
        } else {
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        }
        if let Some(d) = &dir {
            let slice = readback.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
            rx.recv().expect("map").expect("map ok");
            let data = slice.get_mapped_range().expect("range");
            let mut img = image::RgbaImage::new(rw, rh);
            for y in 0..rh {
                let row = &data[(y * bpr) as usize..(y * bpr + rw * 4) as usize];
                img.as_mut()[(y * rw * 4) as usize..((y + 1) * rw * 4) as usize].copy_from_slice(row);
            }
            drop(data);
            readback.unmap();
            let img = if rw != w || rh != h {
                image::imageops::resize(&img, w, h, image::imageops::FilterType::Lanczos3)
            } else {
                img
            };
            img.save(format!("{d}/frame_{f:04}.png")).expect("save png");
        }
        frames_json.push(format!(
            "{{\"frame\":{f},\"wall_s\":{wall:.5},\"sim_s\":{sim_t:.6},\"slowmo\":{factor:.3},\"shutter_sim_s\":{:.8},\"events\":{}}}",
            fp.shutter,
            show.events.len()
        ));
        if f % 10 == 0 {
            eprintln!("frame {f}/{n} sim {sim_t:.4}s x{factor:.1} events {}", show.events.len());
        }
    }
    let wall_total = t_start.elapsed().as_secs_f32();
    let (h50, h95) = percentiles(timings.iter().map(|t| t[0]).collect());
    let (t50, t95) = percentiles(timings.iter().map(|t| t[1]).collect());
    let (p50, p95) = percentiles(timings.iter().map(|t| t[2]).collect());
    let (g50, g95) = percentiles(timings.iter().map(|t| t[0] + t[1] + t[2]).collect());
    println!(
        "GPU ms p50/p95  height {h50:.3}/{h95:.3}  trace {t50:.3}/{t95:.3}  post {p50:.3}/{p95:.3}  total {g50:.3}/{g95:.3}  ({} frames, {}x{} internal, adapter {})",
        timings.len(),
        rw,
        rh,
        info.name
    );
    let (w50, w95) = percentiles(wall_ms.clone());
    println!("wall ms/frame submit->idle p50/p95 {w50:.3}/{w95:.3}  ({} frames)", wall_ms.len());
    if let Some(d) = &dir {
        let cam = show.camera;
        let receipt = format!(
            "{{\n \"set\":\"{}\",\n \"adapter\":\"{}\",\n \"backend\":\"{:?}\",\n \"size\":[{w},{h}],\n \"internal\":[{rw},{rh}],\n \"fps\":{},\n \"lens\":{{\"focal_mm\":{:.1},\"f_number\":{:.1},\"focus_m\":{:.4},\"magnification\":{:.3},\"fov_y_deg\":{:.3}}},\n \"gpu_ms\":{{\"timestamp_queries\":{},\"height_p50\":{h50:.3},\"height_p95\":{h95:.3},\"trace_p50\":{t50:.3},\"trace_p95\":{t95:.3},\"post_p50\":{p50:.3},\"post_p95\":{p95:.3},\"total_p50\":{g50:.3},\"total_p95\":{g95:.3},\"wall_p50\":{w50:.3},\"wall_p95\":{w95:.3}}},\n \"wall_seconds_incl_readback\":{wall_total:.2},\n \"frames\":[\n  {}\n ]\n}}\n",
            show.set.name(),
            info.name,
            info.backend,
            o.fps,
            cam.focal * 1000.0,
            cam.f_number,
            cam.focus_distance(),
            cam.magnification(),
            cam.fov_y().to_degrees(),
            !timings.is_empty(),
            frames_json.join(",\n  ")
        );
        std::fs::write(format!("{d}/receipt.json"), receipt).expect("receipt");
    }
}

// ------------------------------------------------------------------ window

struct App {
    o: Opts,
    state: Option<WinState>,
}

struct WinState {
    window: Arc<winit::window::Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: Renderer,
    srgb: bool,
    show: Show,
    showcase: bool,
    speed_idx: usize,
    paused: bool,
    sim_t: f32,
    wall: f32,
    last: Instant,
    frame: u32,
    drag: Option<(f64, f64)>,
    mouse: (f64, f64),
    gpu_ms: f32,
    title_at: Instant,
    scale: f32,
}

const SPEEDS: [f32; 5] = [1.0, 10.0, 40.0, 200.0, 1000.0];

impl WinState {
    fn rebuild(&mut self) {
        let rw = ((self.config.width as f32) * self.scale) as u32;
        let rh = ((self.config.height as f32) * self.scale) as u32;
        self.renderer = Renderer::new(&self.device, &self.queue, self.config.format, rw.max(8), rh.max(8));
    }
}

impl winit::application::ApplicationHandler for App {
    fn resumed(&mut self, el: &winit::event_loop::ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = winit::window::Window::default_attributes()
            .with_title("Foreplay raindrops - macro")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(el.create_window(attrs).expect("window"));
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone()).expect("surface");
        let (adapter, device, queue) = adapter_and_device(&instance, Some(&surface));
        let size = window.inner_size();
        let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).expect("surface config");
        let caps = surface.get_capabilities(&adapter);
        if let Some(f) = caps.formats.iter().find(|f| !f.is_srgb()) {
            config.format = *f;
        }
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);
        let srgb = config.format.is_srgb();
        let scale = self.o.render_scale;
        let rw = ((config.width as f32) * scale) as u32;
        let rh = ((config.height as f32) * scale) as u32;
        let renderer = Renderer::new(&device, &queue, config.format, rw.max(8), rh.max(8));
        eprintln!("adapter: {} ({:?}) surface {:?}", adapter.get_info().name, adapter.get_info().backend, config.format);
        let showcase = self.o.timeline.looped;
        let speed_idx = SPEEDS.iter().position(|s| (*s - self.o.timeline.factor_at(0.0)).abs() < 0.5).unwrap_or(3);
        self.state = Some(WinState {
            window,
            surface,
            config,
            device,
            queue,
            renderer,
            srgb,
            show: Show::new(self.o.set, Timeline::showcase()),
            showcase,
            speed_idx,
            paused: false,
            sim_t: 0.0,
            wall: 0.0,
            last: Instant::now(),
            frame: 0,
            drag: None,
            mouse: (0.0, 0.0),
            gpu_ms: 0.0,
            title_at: Instant::now(),
            scale,
        });
    }

    fn window_event(&mut self, el: &winit::event_loop::ActiveEventLoop, _id: winit::window::WindowId, ev: winit::event::WindowEvent) {
        use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
        use winit::keyboard::{Key, NamedKey};
        let Some(st) = self.state.as_mut() else { return };
        match ev {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(sz) => {
                st.config.width = sz.width.max(1);
                st.config.height = sz.height.max(1);
                st.surface.configure(&st.device, &st.config);
                st.rebuild();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => match event.logical_key {
                Key::Named(NamedKey::Escape) => el.exit(),
                Key::Named(NamedKey::Space) => st.paused = !st.paused,
                Key::Named(NamedKey::ArrowRight) => st.sim_t += 0.0005,
                Key::Named(NamedKey::ArrowLeft) => st.sim_t -= 0.0005,
                Key::Character(ref c) => match c.as_str() {
                    "1" => st.show.switch(Set::Studio),
                    "2" => st.show.switch(Set::Garden),
                    "s" | "S" => {
                        st.showcase = false;
                        st.speed_idx = (st.speed_idx + 1) % SPEEDS.len();
                    }
                    "r" | "R" => {
                        st.showcase = !st.showcase;
                        st.wall = 0.0;
                    }
                    "[" => st.show.camera.f_number = (st.show.camera.f_number / 1.26).max(1.4),
                    "]" => st.show.camera.f_number = (st.show.camera.f_number * 1.26).min(32.0),
                    "f" | "F" => println!("GPU frame {:.3} ms", st.gpu_ms),
                    _ => {}
                },
                _ => {}
            },
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                st.drag = if state == ElementState::Pressed { Some(st.mouse) } else { None };
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((x0, y0)) = st.drag {
                    st.show.camera.yaw -= ((position.x - x0) * 0.004) as f32;
                    st.show.camera.pitch = (st.show.camera.pitch + ((position.y - y0) * 0.003) as f32).clamp(0.02, 1.2);
                    st.drag = Some((position.x, position.y));
                }
                st.mouse = (position.x, position.y);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.05,
                };
                st.show.camera.focus_offset = (st.show.camera.focus_offset + d * 0.002).clamp(-0.1, 0.3);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - st.last).as_secs_f32().min(0.1);
                st.last = now;
                let factor = if st.showcase { st.show.timeline.factor_at(st.wall) } else { SPEEDS[st.speed_idx] };
                if !st.paused {
                    st.wall += dt;
                    st.sim_t += dt / factor;
                }
                let fp = st.show.params(st.sim_t, factor, 60.0, st.frame);
                let uni = fp.uniform(&st.show.sched, st.show.events.len(), st.renderer.width, st.renderer.height, st.srgb);
                let frame = match st.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    _ => {
                        st.surface.configure(&st.device, &st.config);
                        st.window.request_redraw();
                        return;
                    }
                };
                let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                let mut enc = st.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
                st.renderer.encode(&st.queue, &mut enc, &view, &uni, &st.show.events);
                st.queue.submit(Some(enc.finish()));
                st.window.pre_present_notify();
                st.queue.present(frame);
                if st.frame % 30 == 0 {
                    if let Some(t) = st.renderer.read_timings(&st.device) {
                        st.gpu_ms = t[0] + t[1] + t[2];
                    }
                }
                if st.title_at.elapsed().as_secs_f32() > 0.25 {
                    st.title_at = now;
                    st.window.set_title(&format!(
                        "Foreplay raindrops - {} - {:.0}x slow motion - f/{:.1} - GPU {:.2} ms - {} drops",
                        st.show.set.name(),
                        factor,
                        st.show.camera.f_number,
                        st.gpu_ms,
                        st.show.events.len()
                    ));
                }
                st.frame += 1;
                st.window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() {
    let o = parse();
    if o.capture.is_some() || o.bench > 0 {
        capture(&o);
        return;
    }
    let el = winit::event_loop::EventLoop::new().expect("event loop");
    let mut app = App { o, state: None };
    el.run_app(&mut app).expect("run");
}
