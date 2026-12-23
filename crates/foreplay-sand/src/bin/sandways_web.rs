// SPDX-License-Identifier: MPL-2.0
//! The desert in a browser with WebGPU: the camel race and the walk along the rims. The page draws
//! and plays (`Game`), a worker turns the dunes
//! (`Turner`). `web/build.sh` makes it.

#[cfg(target_arch = "wasm32")]
mod page {
    use foreplay_sand::dunes::live::mount::Stable;
    use foreplay_sand::dunes::live::race::{Race, Rein};
    use foreplay_sand::dunes::live::{Mill, Pack, Sandways, State, Wish};
    use foreplay_sand::dunes::render::{Looks, NEEDS};
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};
    use wasm_bindgen::prelude::*;

    fn failed(e: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&e.to_string())
    }

    /// The dunes, on a thread of their own.
    #[wasm_bindgen]
    #[allow(missing_debug_implementations)]
    pub struct Turner(Mill);

    #[wasm_bindgen]
    impl Turner {
        #[wasm_bindgen(constructor)]
        pub fn new(file: &[u8]) -> Result<Turner, JsValue> {
            console_error_panic_hook::set_once();
            Ok(Self(Mill::new(&Pack::read(file).ok_or_else(|| failed("the game file is not whole"))?.sea)))
        }
        pub fn turn(&mut self, x: f32, z: f32, near: f32) {
            self.0.turn(x, z, near);
        }
        pub fn sand(&self) -> Vec<f32> {
            self.0.dunes.sand.clone()
        }
        pub fn still(&self) -> Vec<f32> {
            self.0.still()
        }
        pub fn slid(&self) -> Vec<f32> {
            self.0.dunes.slid.clone()
        }
        pub fn state(&self) -> Vec<u8> {
            self.0.looks.state.clone()
        }
        pub fn flow(&self) -> Vec<u8> {
            self.0.looks.flow.clone()
        }
    }

    enum Play {
        Race(Box<Race>),
        Walk(Box<Sandways>),
    }

    #[wasm_bindgen]
    #[allow(missing_debug_implementations)]
    pub struct Game {
        dev: wgpu::Device,
        queue: wgpu::Queue,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        game: Play,
        pack: Pack,
        stable: Stable,
        samples: u32,
        /// The camera of the race turned aside by hand, radians.
        side: f32,
        waiting: Arc<AtomicU32>,
        trouble: Arc<Mutex<String>>,
        card: String,
    }

    #[wasm_bindgen]
    impl Game {
        pub async fn open(canvas: web_sys::HtmlCanvasElement, file: Vec<u8>, camels: Vec<u8>, samples: u32, race: bool) -> Result<Game, JsValue> {
            console_error_panic_hook::set_once();
            let pack = Pack::read(&file).ok_or_else(|| failed("the game file is not whole"))?;
            let stable = Stable::read(&camels).ok_or_else(|| failed("the camels' file is not whole"))?;
            let (w, h) = (canvas.width().max(1), canvas.height().max(1));
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::BROWSER_WEBGPU, ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(failed)?;
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })
                .await
                .map_err(failed)?;
            if !adapter.features().contains(NEEDS) {
                return Err(failed("this graphics card cannot smooth 32-bit heights (float32-filterable), which the dunes need"));
            }
            let card = adapter.get_info().name;
            let (dev, queue) = adapter.request_device(&wgpu::DeviceDescriptor { required_features: NEEDS, ..Default::default() }).await.map_err(failed)?;
            let trouble: Arc<Mutex<String>> = Arc::default();
            let first = trouble.clone();
            dev.on_uncaptured_error(Arc::new(move |e| {
                if let Ok(mut t) = first.lock() {
                    if t.is_empty() {
                        *t = e.to_string();
                    }
                }
            }));
            let mut config = surface.get_default_config(&adapter, w, h).ok_or_else(|| failed("the canvas cannot be drawn on"))?;
            config.format = config.format.remove_srgb_suffix();
            surface.configure(&dev, &config);
            let samples = samples.clamp(1, 3);
            let game = Self::begin(&dev, &queue, config.format, samples, &pack, &stable, race);
            Ok(Game { dev, queue, surface, config, game, pack, stable, samples, side: 0.0, waiting: Arc::default(), trouble, card })
        }

        fn begin(dev: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, pack: &Pack, stable: &Stable, race: bool) -> Play {
            let mill = Mill::new(&pack.sea);
            if race {
                Play::Race(Box::new(Race::new(dev, queue, target, samples, &pack.ripples, stable.clone(), &mill)))
            } else {
                Play::Walk(Box::new(Sandways::new(dev, queue, target, samples, pack.clone(), &mill)))
            }
        }

        /// Starts afresh, on a camel or on foot.
        pub fn start(&mut self, race: bool) {
            self.game = Self::begin(&self.dev, &self.queue, self.config.format, self.samples, &self.pack, &self.stable, race);
            self.side = 0.0;
        }

        #[wasm_bindgen(getter)]
        pub fn card(&self) -> String {
            self.card.clone()
        }
        #[wasm_bindgen(getter)]
        pub fn trouble(&self) -> String {
            self.trouble.lock().map(|t| t.clone()).unwrap_or_default()
        }
        #[wasm_bindgen(getter)]
        pub fn waiting(&self) -> u32 {
            self.waiting.load(Relaxed)
        }

        pub fn resize(&mut self, w: u32, h: u32) {
            (self.config.width, self.config.height) = (w.max(1), h.max(1));
            self.surface.configure(&self.dev, &self.config);
        }

        /// The next state of the dunes, from the worker.
        pub fn arrive(&mut self, sand: &[f32], still: Vec<f32>, slid: &[f32], state: Vec<u8>, flow: Vec<u8>, seconds: f32) {
            let looks = Looks { state, flow };
            match &mut self.game {
                Play::Race(g) => g.arrive(&self.queue, sand, still, slid, &looks, seconds),
                Play::Walk(g) => g.arrive(&self.queue, sand, still, slid, &looks, seconds),
            }
        }

        pub fn step(&mut self, right: f32, ahead: f32, run: bool, alone: bool, dt: f32) {
            match &mut self.game {
                Play::Race(g) => {
                    self.side *= (-dt * 0.35).exp();
                    let pace = if run { 1.0 } else { ahead };
                    g.step(&self.queue, &Rein { turn: right, pace, alone }, dt);
                }
                Play::Walk(g) => g.step(&self.queue, &Wish { go: [right, ahead], run, alone }, dt),
            }
        }

        pub fn look(&mut self, round: f32, up: f32, nearer: f32) {
            let (turn, tilt, far, near, wide) = match &mut self.game {
                Play::Race(g) => (&mut self.side, &mut g.tilt, &mut g.far, 4.5, 60.0),
                Play::Walk(g) => (&mut g.turn, &mut g.tilt, &mut g.far, 2.2, 40.0),
            };
            *turn += round;
            *tilt = (*tilt + up).clamp(-0.25, 1.2);
            *far = (*far * nearer).clamp(near, wide);
        }

        /// Keeps the camels behind the line until the player is ready.
        pub fn hold(&mut self, on: bool) {
            if let Play::Race(g) = &mut self.game {
                g.hold = on;
            }
        }

        pub fn pull(&mut self) {
            if let Play::Walk(g) = &mut self.game {
                g.pull();
            }
        }

        pub fn again(&mut self) {
            match &mut self.game {
                Play::Walk(g) => g.again(),
                Play::Race(_) => self.start(true),
            }
        }

        /// x, z, pace of the ground close by, depth, metres to the flag or gate, its direction, flag,
        /// flags, seconds, patience used or breath left (0 to 1), 0 while it goes on, 1 lost, 2 there;
        /// in the race then place, camels and speed.
        pub fn report(&self) -> Vec<f32> {
            match &self.game {
                Play::Walk(g) => {
                    let (far, turn) = g.flag();
                    let state = match g.state {
                        State::Walking => 0.0,
                        State::Lost => 1.0,
                        State::There => 2.0,
                    };
                    vec![g.who.at[0], g.who.at[1], g.pace(), g.who.down, far, turn, g.next as f32, g.flags.len() as f32 - 1.0, g.seconds, (g.stuck / 9.0).min(1.0), state]
                }
                Play::Race(g) => {
                    let ((far, turn), r) = (g.gate(), &g.racers[0]);
                    vec![r.at()[0], r.at()[1], g.pace(), r.down, far, turn - self.side, (r.gates + 1).min(g.gates.len()) as f32, g.gates.len() as f32, r.done.unwrap_or(g.seconds), r.breath, if r.done.is_some() { 2.0 } else { 0.0 }, g.place(0) as f32, g.racers.len() as f32, r.walker.speed]
                }
            }
        }

        pub fn draw(&mut self) -> bool {
            let (wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t)) = self.surface.get_current_texture() else { return false };
            let view = t.texture.create_view(&Default::default());
            let size = (self.config.width, self.config.height);
            match &mut self.game {
                Play::Race(g) => g.draw(&self.dev, &self.queue, &view, size, self.side),
                Play::Walk(g) => g.draw(&self.dev, &self.queue, &view, size),
            }
            self.queue.present(t);
            self.waiting.fetch_add(1, Relaxed);
            let w = self.waiting.clone();
            self.queue.on_submitted_work_done(move || {
                w.fetch_sub(1, Relaxed);
            });
            true
        }
    }
}

fn main() {}
