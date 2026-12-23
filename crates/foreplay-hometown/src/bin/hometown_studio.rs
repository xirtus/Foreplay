// SPDX-License-Identifier: MPL-2.0
//! The building studio.
//!
//! `cargo run --release -p foreplay-hometown --features app --bin hometown-studio` opens a window.
//! Click anything to select it and click again for the larger thing it belongs to; drag to turn,
//! Shift and drag to slide, scroll to come closer, W A S D to move, Escape for the whole view.
//!
//! `--tour DIR` clicks through the studio without a window and writes what the screen shows.

use foreplay_hometown::layout::Brief;
use foreplay_hometown::model::Usage;
use foreplay_hometown::render::Painter;
use foreplay_hometown::studio::Studio;
use std::path::PathBuf;

/// Room for a large office block.
const PARTS: usize = 400_000;

struct Options {
    brief: Brief,
    size: (u32, u32),
    tour: Option<PathBuf>,
}

fn options() -> Options {
    let mut o = Options { brief: Brief::new(Usage::House), size: (1440, 860), tour: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--usage" => {
                let want = val().to_lowercase();
                let u = Usage::ALL.into_iter().find(|u| format!("{u:?}").to_lowercase() == want);
                o.brief = Brief::new(u.unwrap_or_else(|| panic!("no usage {want}")));
            }
            "--size" => {
                let s = val();
                let (w, h) = s.split_once('x').expect("WxH");
                o.size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--tour" => o.tour = Some(PathBuf::from(val())),
            _ => {
                eprintln!("hometown-studio [--usage house|office|...] [--size WxH] [--tour DIR]");
                std::process::exit(2);
            }
        }
    }
    o
}

fn device(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>) -> (wgpu::Adapter, wgpu::Device, wgpu::Queue) {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        ..Default::default()
    }))
    .expect("graphics adapter");
    let (dev, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: Painter::limits(PARTS).using_resolution(adapter.limits()).or_worse_values_from(&adapter.limits()),
        ..Default::default()
    }))
    .expect("device");
    (adapter, dev, queue)
}

fn main() {
    let o = options();
    match &o.tour {
        Some(dir) => tour::run(&o, dir),
        None => window::open(&o),
    }
}

/// Real clicks on the real interface, without a window.
mod tour {
    use super::{Options, Studio, device};
    use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
    use foreplay_hometown::render::read_back;
    use std::path::Path;

    struct Hand {
        dev: wgpu::Device,
        queue: wgpu::Queue,
        out: wgpu::Texture,
        studio: Studio,
        time: f64,
        size: (u32, u32),
    }

    impl Hand {
        fn frame(&mut self, events: Vec<Event>) -> egui::FullOutput {
            self.time += 1.0 / 60.0;
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(Pos2::ZERO, vec2(self.size.0 as f32, self.size.1 as f32))),
                time: Some(self.time),
                events,
                focused: true,
                ..Default::default()
            };
            let view = self.out.create_view(&Default::default());
            self.studio.frame(&self.dev, &self.queue, input, self.size, 1.0 / 60.0, &view, self.out.format())
        }

        fn click(&mut self, at: Pos2) {
            let button = |pressed| Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE };
            self.frame(vec![Event::PointerMoved(at)]);
            self.frame(vec![button(true)]);
            self.frame(vec![button(false)]);
            // a second click soon after would count as a double click
            self.time += 1.0;
        }

        /// Clicks the button or choice that says `words`.
        fn press(&mut self, words: &str) {
            let full = self.words();
            let Some(at) = full.iter().find(|w| w.0 == words).map(|w| w.1) else {
                panic!("nothing on screen says {words:?}, only {:?}", full.iter().map(|w| &w.0).collect::<Vec<_>>());
            };
            self.click(at);
        }

        /// Every word on the screen and where it is.
        fn words(&mut self) -> Vec<(String, Pos2)> {
            self.frame(Vec::new());
            self.studio.seen.clone().unwrap_or_default()
        }

        fn keep(&mut self, dir: &Path, name: &str) {
            for _ in 0..16 {
                self.frame(Vec::new());
            }
            let px = read_back(&self.dev, &self.queue, &self.out);
            let img = image::RgbaImage::from_raw(self.size.0, self.size.1, px).expect("size");
            let path = dir.join(format!("{name}.png"));
            image::DynamicImage::ImageRgba8(img).to_rgb8().save(&path).expect("write picture");
            println!("{} with {:?} selected", path.display(), self.studio.chosen);
        }
    }

    pub fn run(o: &Options, dir: &Path) {
        std::fs::create_dir_all(dir).expect("make the folder");
        let (_, dev, queue) = device(&wgpu::Instance::default(), None);
        let out = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("tour"),
            size: wgpu::Extent3d { width: o.size.0, height: o.size.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut studio = Studio::new(&dev, o.brief).expect("studio");
        studio.seen = Some(Vec::new());
        let mut h = Hand { dev, queue, out, studio, time: 0.0, size: o.size };
        let middle = pos2((o.size.0 as f32 - 312.0) * 0.5, (o.size.1 as f32 - 58.0) * 0.5);
        h.frame(Vec::new());
        h.keep(dir, "1-whole");
        h.press("G");
        h.click(middle);
        h.keep(dir, "2-clicked");
        h.press("Room");
        h.press("Look inside");
        h.keep(dir, "3-room");
        h.press("Empty");
        h.keep(dir, "4-empty");
        h.press("Undo");
        h.press("Stand in it");
        h.keep(dir, "5-standing");
        h.press("Building");
        h.press("Whole view");
        h.keep(dir, "6-building");
        h.press("Earthquake");
        for _ in 0..90 {
            h.frame(Vec::new());
        }
        h.press("Pause");
        h.keep(dir, "7-quake");
        h.press("Put it back");
        h.keep(dir, "8-back");
    }
}

#[cfg(not(feature = "app"))]
mod window {
    pub fn open(_: &super::Options) {
        eprintln!("build with --features app for a window, or give --tour DIR");
        std::process::exit(2);
    }
}

#[cfg(feature = "app")]
mod window {
    use super::{Options, Studio, device};
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use winit::application::ApplicationHandler;
    use winit::event::{StartCause, WindowEvent};
    use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
    use winit::window::{Window, WindowId};

    struct Card {
        window: Arc<Window>,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        dev: wgpu::Device,
        queue: wgpu::Queue,
        studio: Studio,
        input: egui_winit::State,
        last: Instant,
    }

    struct App<'a> {
        options: &'a Options,
        card: Option<Card>,
    }

    pub fn open(o: &Options) {
        let mut app = App { options: o, card: None };
        EventLoop::new().and_then(|el| el.run_app(&mut app)).expect("window");
    }

    impl App<'_> {
        fn start(&self, el: &ActiveEventLoop) -> Card {
            let size = winit::dpi::LogicalSize::new(self.options.size.0, self.options.size.1);
            let window = Arc::new(el.create_window(Window::default_attributes().with_title("Hometown Studio").with_inner_size(size)).expect("window"));
            let instance = wgpu::Instance::default();
            let surface = instance.create_surface(window.clone()).expect("surface");
            let (adapter, dev, queue) = device(&instance, Some(&surface));
            let s = window.inner_size();
            let mut config = surface.get_default_config(&adapter, s.width.max(1), s.height.max(1)).expect("surface format");
            // the picture is toned for the screen already
            config.view_formats = vec![config.format.remove_srgb_suffix()];
            config.present_mode = wgpu::PresentMode::AutoVsync;
            surface.configure(&dev, &config);
            let studio = Studio::new(&dev, self.options.brief).expect("studio");
            let side = dev.limits().max_texture_dimension_2d as usize;
            let input = egui_winit::State::new(studio.egui().clone(), egui::ViewportId::ROOT, &window, Some(window.scale_factor() as f32), None, Some(side));
            Card { window, surface, config, dev, queue, studio, input, last: Instant::now() }
        }
    }

    impl Card {
        /// Paints the window and says how long it may stay as it is.
        fn draw(&mut self) -> Duration {
            use wgpu::CurrentSurfaceTexture as Got;
            let frame = match self.surface.get_current_texture() {
                Got::Success(t) | Got::Suboptimal(t) => t,
                Got::Outdated | Got::Lost => {
                    self.surface.configure(&self.dev, &self.config);
                    return Duration::ZERO;
                }
                _ => return Duration::from_millis(100),
            };
            let format = self.config.format.remove_srgb_suffix();
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(format), ..Default::default() });
            let dt = self.last.elapsed().as_secs_f32();
            self.last = Instant::now();
            let input = self.input.take_egui_input(&self.window);
            let size = (self.config.width, self.config.height);
            let full = self.studio.frame(&self.dev, &self.queue, input, size, dt, &view, format);
            self.input.handle_platform_output(&self.window, full.platform_output);
            self.window.pre_present_notify();
            self.queue.present(frame);
            full.viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |v| v.repaint_delay)
        }
    }

    impl ApplicationHandler for App<'_> {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            if self.card.is_none() {
                self.card = Some(self.start(el));
            }
        }

        fn new_events(&mut self, _: &ActiveEventLoop, cause: StartCause) {
            if let (StartCause::ResumeTimeReached { .. }, Some(c)) = (cause, &self.card) {
                c.window.request_redraw();
            }
        }

        fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
            let Some(c) = &mut self.card else { return };
            if e != WindowEvent::RedrawRequested && c.input.on_window_event(&c.window, &e).repaint {
                c.window.request_redraw();
            }
            match e {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::Resized(s) => {
                    (c.config.width, c.config.height) = (s.width.max(1), s.height.max(1));
                    c.surface.configure(&c.dev, &c.config);
                    c.window.request_redraw();
                }
                WindowEvent::RedrawRequested => {
                    let wait = c.draw();
                    if wait.is_zero() {
                        c.window.request_redraw();
                    } else {
                        el.set_control_flow(Instant::now().checked_add(wait).map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
                    }
                }
                _ => {}
            }
        }
    }
}
