// SPDX-License-Identifier: MPL-2.0
//! The desert in a browser with WebGPU: the camel race and the walk along the rims. The page draws
//! and plays (`Game`), a worker turns the dunes
//! (`Turner`). `web/build.sh` makes it.

#[cfg(target_arch = "wasm32")]
mod page {
    use foreplay_sand::dunes::live::mount::Stable;
    use foreplay_sand::dunes::live::race::{Race, Rein};
    use foreplay_sand::dunes::live::burial::Stage;
    use foreplay_sand::dunes::live::wall::Wall;
    use foreplay_sand::dunes::live::{Mill, Pack, Sandways, State, Weather, Wish};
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
        pub fn turn(&mut self, x: f32, z: f32, near: f32, clock: f32, wall: &[f32], digs: &[f32]) {
            if let Some(d) = digs.first_chunk::<4>() {
                self.0.scour(*d, clock);
            }
            self.0.lay(Wall::read(wall).as_ref(), clock);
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
        pub async fn open(canvas: web_sys::HtmlCanvasElement, file: Vec<u8>, camels: Vec<u8>, samples: u32, play: u32) -> Result<Game, JsValue> {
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
            let game = Self::begin(&dev, &queue, config.format, samples, &pack, &stable, play);
            Ok(Game { dev, queue, surface, config, game, pack, stable, samples, side: 0.0, waiting: Arc::default(), trouble, card })
        }

        fn begin(dev: &wgpu::Device, queue: &wgpu::Queue, target: wgpu::TextureFormat, samples: u32, pack: &Pack, stable: &Stable, play: u32) -> Play {
            let mill = Mill::new(&pack.sea);
            if play == 0 {
                Play::Race(Box::new(Race::new(dev, queue, target, samples, &pack.ripples, stable.clone(), &mill)))
            } else {
                let mut g = Sandways::new(dev, queue, target, samples, pack.clone(), &mill);
                if play == 2 {
                    g.camp();
                }
                Play::Walk(Box::new(g))
            }
        }

        /// Starts afresh: 0 on a camel, 1 on foot, 2 at a camp with a tornado.
        pub fn start(&mut self, play: u32) {
            self.game = Self::begin(&self.dev, &self.queue, self.config.format, self.samples, &self.pack, &self.stable, play);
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
                Play::Walk(g) => g.step(&self.dev, &self.queue, &Wish { go: [right, ahead], run, alone }, dt),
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
                Play::Race(_) => self.start(0),
            }
        }

        /// Where a tornado digs: x, z, radius, strength.
        pub fn digs(&self) -> Vec<f32> {
            match &self.game {
                Play::Walk(g) => g.tempest.as_ref().map_or(Vec::new(), |t| t.digs().to_vec()),
                Play::Race(_) => Vec::new(),
            }
        }

        /// The clock of the walk, and the wall that stands in the way: nothing if there is none.
        pub fn wall(&self) -> Vec<f32> {
            match &self.game {
                Play::Walk(g) => std::iter::once(g.clock()).chain(g.wall.iter().flat_map(Wall::numbers)).collect(),
                Play::Race(_) => vec![0.0],
            }
        }

        /// x, z, pace of the ground close by, depth, metres to the flag or gate, its direction, flag,
        /// flags, seconds, patience used or breath left (0 to 1), 0 while it goes on, 1 lost, 2 there;
        /// in the race then place, camels and speed; on foot how hard it storms (below 0: it is coming),
        /// 1 thrown down, 2 under the sand, 3 on the way out, air left, how far they are up, where the
        /// sand is thin against the way the camera looks, seconds until the gap in the wall shuts, storms so far, 1 while a tornado has them, and metres
        /// to that tornado (below 0: there is none).
        pub fn report(&self) -> Vec<f32> {
            match &self.game {
                Play::Walk(g) => {
                    let (far, turn) = g.flag();
                    let state = match g.state {
                        State::Walking => 0.0,
                        State::Lost => 1.0,
                        State::There => 2.0,
                    };
                    vec![g.who.at[0], g.who.at[1], g.pace(), g.who.down, far, turn, g.next as f32, g.flags.len() as f32 - 1.0, g.seconds, (g.stuck / 9.0).min(1.0), state,
                        if g.weather == Weather::Coming && g.storm < 0.3 { -1.0 } else { g.storm },
                        g.burial.as_ref().map_or(0.0, |b| match b.stage { Stage::Falling => 1.0, Stage::Under | Stage::Lost => 2.0, Stage::Climbing => 3.0, Stage::Out => 0.0 }),
                        g.burial.as_ref().map_or(1.0, |b| b.air), g.burial.as_ref().map_or(0.0, |b| b.up), g.burial.as_ref().map_or(0.0, |b| b.thin - g.turn),
                        g.wall.map_or(-1.0, |w| w.born + foreplay_sand::dunes::live::wall::SHUTS - g.clock()), g.storms as f32, f32::from(u8::from(g.flight.is_some())), g.tempest.as_ref().map_or(-1.0, |t| t.far(g.who.at))]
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
