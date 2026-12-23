// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The forest floor drawn frame by frame, with a bed of leaf mulch to pull apart.
//!
//! `cargo run --release -p foreplay-soil --features app --bin forestlive` opens a window: click
//! to look around, W A S D to walk, Q and E lower and higher, Shift faster; hold the left button
//! to lift a handful of mulch, let go to drop it; Space moves the sun; Esc lets go of the mouse.
//!
//! `--frames N` runs without a window and prints times: `[--size WxH] [--shots DIR] [--still]
//! [--half M] [--sky-maps]`; the last draws every piece into the sky depth maps instead of letting
//! the floor remember its sky light, to compare.
use foreplay_soil::clock::STEPS;
use foreplay_soil::live::LiveFloor;
use foreplay_soil::render::{Shot, read_back};
use foreplay_soil::{Floor, Mulch, Piece, Shapes, Soil, Window, scatter};
use std::path::PathBuf;
use std::time::Instant;

struct Options {
    size: (u32, u32),
    frames: Option<u32>,
    half: f32,
    dir: Option<PathBuf>,
    still: bool,
    sky_maps: bool,
}

fn options() -> Options {
    let mut o = Options {
        size: (1280, 720),
        frames: None,
        half: 1.1,
        dir: None,
        still: false,
        sky_maps: false,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--size" => {
                let s = val();
                let (w, h) = s.split_once('x').expect("WxH");
                o.size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--frames" => o.frames = Some(val().parse().expect("N")),
            "--half" => o.half = val().parse().expect("metres"),
            "--shots" => o.dir = Some(PathBuf::from(val())),
            "--still" => o.still = true,
            "--sky-maps" => o.sky_maps = true,
            _ => {
                eprintln!(
                    "forestlive [--size WxH] [--frames N] [--shots DIR] [--still] [--half M] [--sky-maps]"
                );
                std::process::exit(2);
            }
        }
    }
    o
}

/// The ground, what lies on it, and a bed of mulch.
struct Scene {
    shapes: Shapes,
    soil: Soil,
    floor: Floor,
    mulch: Mulch,
    at: (f32, f32),
}

impl Scene {
    fn new(half: f32) -> Scene {
        let shapes = Shapes::grow(5);
        let soil = Soil::forest(600, 0.01, 11, true);
        let at = (-0.75, 0.62);
        let w = Window {
            x: at.0,
            z: at.1 - 0.1,
            half,
        };
        let floor = scatter(&soil, &shapes, w, 7);
        let bed = (at.0 + 0.55, at.1 - 0.62);
        let mulch = Mulch::lay(&shapes, bed, 0.26, 0.09, 0.8, 3, |x, z| soil.height(x, z));
        Scene {
            shapes,
            soil,
            floor,
            mulch,
            at,
        }
    }

    /// What does not lie flat on the ground: the mulch, with `more` in the hand or dropped.
    fn loose(&self, more: &[Piece]) -> Vec<Piece> {
        let mut all = self.mulch.pieces(&self.shapes);
        all.extend_from_slice(more);
        all
    }
}

fn light(size: (u32, u32), turn: f32) -> Shot {
    let a = turn - 2.309;
    Shot {
        width: size.0,
        height: size.1,
        fov: 40.0,
        sun: [0.743 * a.cos(), 0.62, 0.743 * a.sin()],
        sun_strength: 5.2,
        sun_colour: [1.0, 0.92, 0.80],
        sky_colour: [0.80, 0.88, 0.94],
        exposure: 1.15,
        canopy: 0.42,
        ..Default::default()
    }
}

fn device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
    pieces: usize,
) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        ..Default::default()
    }))
    .expect("graphics adapter");
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: LiveFloor::features(&adapter),
        required_limits: LiveFloor::limits(pieces).using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .expect("device");
    (adapter, dev, queue)
}

fn main() {
    let o = options();
    let scene = Scene::new(o.half);
    match o.frames {
        Some(n) => walk(&o, &scene, n),
        None => window::open(&o, scene),
    }
}

/// Each step's share of a frame, in words for the title bar and the times file.
fn shares(live: &mut LiveFloor) -> String {
    match live.times() {
        Some((ms, _)) => STEPS
            .iter()
            .zip(ms)
            .map(|(name, t)| format!("{name} {t:.1}"))
            .collect::<Vec<_>>()
            .join(", "),
        None => "no step times from this graphics card".into(),
    }
}

/// Add a line to forest-times.txt, in `target` if there is one here.
fn note(line: &str) {
    use std::io::Write;
    let dir = std::path::Path::new("target");
    let dir = if dir.is_dir() { dir } else { ".".as_ref() };
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("forest-times.txt"));
    if let Ok(mut f) = file {
        let _ = writeln!(f, "{line}");
    }
}

/// A slow walk without a window.
fn walk(o: &Options, s: &Scene, frames: u32) {
    let loose = s.loose(&[]);
    let pieces = [&s.floor.pieces[..], &loose].concat();
    let (adapter, dev, queue) = device(&wgpu::Instance::default(), None, pieces.len());
    let mut live = LiveFloor::new(&dev, &s.floor, &s.shapes).expect("live floor");
    if o.sky_maps {
        live.set_pieces(&dev, &pieces).expect("pieces");
    } else {
        live.set_floor(&dev, &s.floor.pieces, None).expect("floor");
        live.set_loose(&dev, &loose).expect("mulch");
    }
    let (x, z) = s.at;
    let y = s.soil.height(x, z);
    println!("{}: {} pieces", adapter.get_info().name, pieces.len());
    let mut times = Vec::new();
    for i in 0..frames {
        let t = if o.still { 0.0 } else { i as f32 / 60.0 };
        let shot = Shot {
            eye: [x + 0.12 + 0.25 * t, y + 0.56, z + 0.58 - 0.1 * t],
            target: [x + 0.12 + 0.25 * t, y + 0.02, z - 0.10 - 0.1 * t],
            ..light(o.size, 0.0)
        };
        let clock = Instant::now();
        let picture = live.draw(&dev, &queue, &shot);
        let _ = dev.poll(wgpu::PollType::wait_indefinitely());
        times.push(clock.elapsed().as_secs_f32() * 1000.0);
        if let (Some(dir), true) = (&o.dir, i + 1 == frames) {
            std::fs::create_dir_all(dir).expect("make shots dir");
            let px = read_back(&dev, &queue, picture);
            let img = image::RgbaImage::from_raw(o.size.0, o.size.1, px).expect("size");
            let path = dir.join(if o.still {
                "live-still.png"
            } else {
                "live-walk.png"
            });
            image::DynamicImage::ImageRgba8(img)
                .to_rgb8()
                .save(&path)
                .expect("write picture");
            println!("wrote {}", path.display());
        }
    }
    let first = times.remove(0);
    times.sort_by(f32::total_cmp);
    if let Some(mid) = times.get(times.len() / 2) {
        let line = format!(
            "{} at {}x{}: first frame {first:.0} ms, then {mid:.1} ms a frame (median of {}); ms by step: {}",
            adapter.get_info().name,
            o.size.0,
            o.size.1,
            times.len(),
            shares(&mut live)
        );
        println!("{line}");
        note(&line);
    }
    for (name, (n, tri)) in ["seen", "sun map", "one sky map"]
        .iter()
        .zip(live.drawn(&dev, &queue, &s.shapes))
    {
        println!("{name}: {n} pieces, {:.2} M triangles", tri as f64 / 1e6);
    }
}

#[cfg(not(feature = "app"))]
mod window {
    pub fn open(_: &super::Options, _: super::Scene) {
        eprintln!("build with --features app for a window, or give --frames N");
        std::process::exit(2);
    }
}

#[cfg(feature = "app")]
mod window {
    use super::{Options, Scene, device, light, note, shares};
    use foreplay_soil::live::LiveFloor;
    use foreplay_soil::render::Shot;
    use foreplay_soil::{Handful, Piece};
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::time::Instant;
    use winit::application::ApplicationHandler;
    use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, EventLoop};
    use winit::keyboard::{KeyCode, PhysicalKey};
    use winit::window::{CursorGrabMode, Window, WindowId};

    /// Draws the picture over the whole window.
    const SHOW: &str = r"
@group(0) @binding(0) var picture: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let at = min(vec2u(p.xy), textureDimensions(picture) - 1u);
    return textureLoad(picture, at, 0);
}
";

    struct Card {
        window: Arc<Window>,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        dev: wgpu::Device,
        queue: wgpu::Queue,
        show: wgpu::RenderPipeline,
        live: LiveFloor,
    }
    struct App {
        size: (u32, u32),
        scene: Scene,
        card: Option<Card>,
        keys: HashSet<KeyCode>,
        mouse: bool,
        eye: [f32; 3],
        yaw: f32,
        pitch: f32,
        sun: f32,
        /// What is in the hand, where it was taken, and what has been dropped.
        hand: Option<(Handful, f32, f32)>,
        dropped: Vec<Piece>,
        last: Instant,
        frames: (u32, Instant),
    }

    pub fn open(o: &Options, scene: Scene) {
        let (x, z) = scene.at;
        let y = scene.soil.height(x, z);
        let mut app = App {
            size: o.size,
            scene,
            card: None,
            keys: HashSet::new(),
            mouse: false,
            // in front of the mulch, looking at it
            eye: [x + 0.30, y + 0.50, z + 0.12],
            yaw: 0.33,
            pitch: -0.50,
            sun: 0.0,
            hand: None,
            dropped: Vec::new(),
            last: Instant::now(),
            frames: (0, Instant::now()),
        };
        EventLoop::new()
            .and_then(|el| el.run_app(&mut app))
            .expect("window");
    }

    impl App {
        fn start(&self, el: &ActiveEventLoop) -> Card {
            let window = Arc::new(
                el.create_window(
                    Window::default_attributes()
                        .with_title("Forest floor")
                        .with_inner_size(winit::dpi::PhysicalSize::new(self.size.0, self.size.1)),
                )
                .expect("window"),
            );
            let instance = wgpu::Instance::default();
            let surface = instance.create_surface(window.clone()).expect("surface");
            let loose = self.scene.loose(&[]);
            let count = self.scene.floor.pieces.len() + loose.len();
            let (adapter, dev, queue) = device(&instance, Some(&surface), count * 2);
            let s = window.inner_size();
            let mut config = surface
                .get_default_config(&adapter, s.width.max(1), s.height.max(1))
                .expect("surface format");
            // the picture is toned for the screen already
            let format = config.format.remove_srgb_suffix();
            config.view_formats = vec![format];
            config.present_mode = wgpu::PresentMode::AutoVsync;
            surface.configure(&dev, &config);
            let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("show"),
                source: wgpu::ShaderSource::Wgsl(SHOW.into()),
            });
            let show = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("show"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
            let mut live =
                LiveFloor::new(&dev, &self.scene.floor, &self.scene.shapes).expect("live floor");
            live.set_floor(&dev, &self.scene.floor.pieces, None)
                .expect("floor");
            live.set_loose(&dev, &loose).expect("mulch");
            Card {
                window,
                surface,
                config,
                dev,
                queue,
                show,
                live,
            }
        }

        fn grab(&mut self, on: bool) {
            self.mouse = on;
            if let Some(c) = &self.card {
                let mode = |m| c.window.set_cursor_grab(m).is_ok();
                if on {
                    let _ = mode(CursorGrabMode::Locked) || mode(CursorGrabMode::Confined);
                } else {
                    mode(CursorGrabMode::None);
                }
                c.window.set_cursor_visible(!on);
            }
        }

        fn ahead(&self) -> [f32; 3] {
            let (s, c) = self.pitch.sin_cos();
            [self.yaw.sin() * c, s, -self.yaw.cos() * c]
        }

        /// Where the eye's ray meets the ground, within reach.
        fn aim(&self) -> Option<(f32, f32)> {
            let d = self.ahead();
            (0..300).map(|i| i as f32 * 0.005).find_map(|t| {
                let q = [0, 1, 2].map(|a| self.eye[a] + d[a] * t);
                let ground = self.scene.soil.height(q[0], q[2]);
                if q[1] > ground + 0.2 {
                    return None;
                }
                let top = self.scene.mulch.top(q[0], q[2]).unwrap_or(ground);
                (q[1] < top).then_some((q[0], q[2]))
            })
        }

        fn lift(&mut self) {
            if let Some((x, z)) = self.aim() {
                let h = self.scene.mulch.pull(x, z, 0.05, 40);
                if !h.sheets.is_empty() {
                    self.hand = Some((h, x, z));
                    self.place();
                }
            }
        }

        /// Put the hand's leaves where it holds them and hand everything to the card.
        fn place(&mut self) {
            let mut more = self.dropped.clone();
            if let Some((h, x, z)) = &self.hand {
                more.extend(h.raised(*x, *z, 0.14));
            }
            let loose = self.scene.loose(&more);
            if let Some(c) = &mut self.card {
                c.live.set_loose(&c.dev, &loose).expect("pieces");
            }
        }

        /// Let go: the leaves settle back about where they were taken. Posed, not simulated.
        fn drop_it(&mut self) {
            if let Some((h, x, z)) = self.hand.take() {
                self.dropped.extend(h.raised(x, z, 0.012));
                self.place();
            }
        }

        fn draw(&mut self) {
            let dt = self.last.elapsed().as_secs_f32().min(0.1);
            self.last = Instant::now();
            let on = |k| f32::from(u8::from(self.keys.contains(&k)));
            let fast = if self.keys.contains(&KeyCode::ShiftLeft) {
                1.2
            } else {
                0.4
            };
            let go = (on(KeyCode::KeyW) - on(KeyCode::KeyS)) * fast * dt;
            let side = (on(KeyCode::KeyD) - on(KeyCode::KeyA)) * fast * dt;
            let up = (on(KeyCode::KeyE) - on(KeyCode::KeyQ)) * fast * dt;
            self.sun += on(KeyCode::Space) * 0.4 * dt;
            let (s, c) = self.yaw.sin_cos();
            self.eye[0] += s * go + c * side;
            self.eye[2] += -c * go + s * side;
            let low = self.scene.soil.height(self.eye[0], self.eye[2]) + 0.12;
            self.eye[1] = (self.eye[1] + up).clamp(low, low + 1.6);
            let d = self.ahead();
            let Some(card) = &mut self.card else { return };
            let size = (card.config.width, card.config.height);
            let shot = Shot {
                eye: self.eye,
                target: std::array::from_fn(|a| self.eye[a] + d[a]),
                ..light(size, self.sun)
            };
            use wgpu::CurrentSurfaceTexture as Got;
            let frame = match card.surface.get_current_texture() {
                Got::Success(t) | Got::Suboptimal(t) => t,
                Got::Outdated | Got::Lost => {
                    card.surface.configure(&card.dev, &card.config);
                    return;
                }
                _ => return,
            };
            let picture = card.live.draw(&card.dev, &card.queue, &shot);
            let group = card.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("show"),
                layout: &card.show.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &picture.create_view(&Default::default()),
                    ),
                }],
            });
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
                format: Some(card.config.format.remove_srgb_suffix()),
                ..Default::default()
            });
            let mut enc = card.dev.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Default::default(),
                    })],
                    ..Default::default()
                });
                pass.set_pipeline(&card.show);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..3, 0..1);
            }
            card.queue.submit([enc.finish()]);
            card.window.pre_present_notify();
            card.queue.present(frame);
            self.frames.0 += 1;
            let t = self.frames.1.elapsed().as_secs_f32();
            if t > 1.0 {
                let fps = self.frames.0 as f32 / t;
                let line = format!(
                    "{fps:.0} fps at {}x{}, ms by step: {}",
                    size.0,
                    size.1,
                    shares(&mut card.live)
                );
                card.window.set_title(&format!("Forest floor: {line}"));
                note(&line);
                self.frames = (0, Instant::now());
            }
        }
    }

    impl ApplicationHandler for App {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            if self.card.is_none() {
                self.card = Some(self.start(el));
            }
        }
        fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
            match e {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::Focused(false) => {
                    self.keys.clear();
                    self.grab(false);
                }
                WindowEvent::Resized(s) => {
                    if let Some(c) = &mut self.card {
                        (c.config.width, c.config.height) = (s.width.max(1), s.height.max(1));
                        c.surface.configure(&c.dev, &c.config);
                    }
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(k) = event.physical_key {
                        if event.state == ElementState::Released {
                            self.keys.remove(&k);
                        } else if k == KeyCode::Escape {
                            self.grab(false);
                        } else {
                            self.keys.insert(k);
                        }
                    }
                }
                WindowEvent::MouseInput {
                    state,
                    button: MouseButton::Left,
                    ..
                } => match (state, self.mouse) {
                    (ElementState::Pressed, false) => self.grab(true),
                    (ElementState::Pressed, true) => self.lift(),
                    (ElementState::Released, _) => self.drop_it(),
                },
                WindowEvent::RedrawRequested => self.draw(),
                _ => {}
            }
        }
        fn device_event(&mut self, _: &ActiveEventLoop, _: winit::event::DeviceId, e: DeviceEvent) {
            if let (DeviceEvent::MouseMotion { delta: (x, y) }, true) = (e, self.mouse) {
                self.yaw += x as f32 * 0.002;
                self.pitch = (self.pitch - y as f32 * 0.002).clamp(-1.5, 0.6);
            }
        }
        fn about_to_wait(&mut self, _: &ActiveEventLoop) {
            if let Some(c) = &self.card {
                c.window.request_redraw();
            }
        }
    }
}
