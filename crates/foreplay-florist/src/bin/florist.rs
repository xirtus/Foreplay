// SPDX-License-Identifier: MPL-2.0
//! Florist, the placing tool.
//!
//! `cargo run --release -p foreplay-florist --features app --bin florist` opens the window. Pick
//! something on the left and paint it on the land. Give it a saved world to open that one.
//!
//! `--tour DIR` works through the tool with real clicks and no window, and writes what the screen
//! shows. `--cards DIR` draws the small pictures on the shelf anew.

use foreplay_florist::map::{Extent, Start};
use foreplay_florist::stock::shelf;
use foreplay_florist::tool::Tool;
use std::path::PathBuf;

#[path = "florist/cards.rs"]
mod cards;
#[path = "florist/tour.rs"]
mod tour;

struct Options {
    size: (u32, u32),
    start: Start,
    seed: u64,
    extent: Extent,
    file: Option<PathBuf>,
    tour: Option<PathBuf>,
    cards: Option<PathBuf>,
}

fn options() -> Options {
    let mut o = Options { size: (1500, 900), start: Start::Highland, seed: 7, extent: Extent::Garden, file: None, tour: None, cards: None };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--size" => {
                let s = val();
                let (w, h) = s.split_once('x').expect("WxH");
                o.size = (w.parse().expect("width"), h.parse().expect("height"));
            }
            "--land" => {
                let want = val();
                o.start = Start::ALL.into_iter().find(|s| format!("{s:?}").eq_ignore_ascii_case(&want)).unwrap_or_else(|| panic!("no land {want}"));
            }
            "--map" => {
                let want = val();
                o.extent = Extent::ALL.into_iter().find(|s| format!("{s:?}").eq_ignore_ascii_case(&want)).unwrap_or_else(|| panic!("no map size {want}"));
            }
            "--seed" => o.seed = val().parse().expect("a number"),
            "--tour" => o.tour = Some(PathBuf::from(val())),
            "--cards" => o.cards = Some(PathBuf::from(val())),
            f if !f.starts_with('-') => o.file = Some(f.into()),
            _ => {
                eprintln!("florist [SAVED.florist.json] [--land highland|coast|canyon|badlands|alpine] [--map garden|village|valley|country] [--seed N] [--size WxH] [--tour DIR] [--cards DIR]");
                std::process::exit(2);
            }
        }
    }
    o
}

fn start(dev: &wgpu::Device, o: &Options) -> Tool {
    let mut tool = Tool::sized(dev, shelf(), o.start, o.seed, o.extent).expect("the tool");
    if let Some(f) = &o.file
        && let Err(e) = tool.open(f)
    {
        eprintln!("{}: {e}", f.display());
    }
    tool
}

fn main() {
    let o = options();
    match (&o.tour, &o.cards) {
        (Some(dir), _) => tour::run(&o, dir),
        (_, Some(dir)) => cards::run(dir, std::env::var("ONLY").ok().as_deref()),
        _ => window::show(&o),
    }
}

#[cfg(not(feature = "app"))]
mod window {
    pub fn show(_: &super::Options) {
        eprintln!("build with --features app for a window, or give --tour DIR");
        std::process::exit(2);
    }
}

#[cfg(feature = "app")]
mod window {
    use super::{Options, Tool};
    use foreplay_florist::look::open;
    use foreplay_florist::tool::Card as Gpu;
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
        tool: Tool,
        input: egui_winit::State,
    }

    struct App<'a> {
        options: &'a Options,
        card: Option<Card>,
    }

    pub fn show(o: &Options) {
        let mut app = App { options: o, card: None };
        EventLoop::new().and_then(|el| el.run_app(&mut app)).expect("window");
    }

    impl App<'_> {
        fn start(&self, el: &ActiveEventLoop) -> Card {
            let size = winit::dpi::LogicalSize::new(self.options.size.0, self.options.size.1);
            let window = Arc::new(el.create_window(Window::default_attributes().with_title("Florist").with_inner_size(size)).expect("window"));
            let instance = wgpu::Instance::default();
            let surface = instance.create_surface(window.clone()).expect("surface");
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            }))
            .expect("graphics adapter");
            let (dev, queue) = open(&adapter).expect("graphics device");
            let s = window.inner_size();
            let mut config = surface.get_default_config(&adapter, s.width.max(1), s.height.max(1)).expect("surface format");
            // the picture is toned for the screen already
            config.view_formats = vec![config.format.remove_srgb_suffix()];
            config.present_mode = wgpu::PresentMode::AutoVsync;
            surface.configure(&dev, &config);
            let mut tool = super::start(&dev, self.options);
            // a real graphics card can keep the wind blowing
            tool.alive = adapter.get_info().device_type != wgpu::DeviceType::Cpu;
            let side = dev.limits().max_texture_dimension_2d as usize;
            let input = egui_winit::State::new(tool.egui().clone(), egui::ViewportId::ROOT, &window, Some(window.scale_factor() as f32), None, Some(side));
            Card { window, surface, config, dev, queue, tool, input }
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
            let input = self.input.take_egui_input(&self.window);
            let size = (self.config.width, self.config.height);
            let full = self.tool.frame(Gpu { dev: &self.dev, queue: &self.queue }, input, size, &view, format);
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
