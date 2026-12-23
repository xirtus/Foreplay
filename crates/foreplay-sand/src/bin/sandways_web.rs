// SPDX-License-Identifier: MPL-2.0
//! Sandways in a browser with WebGPU. The page draws and plays (`Game`), a worker turns the dunes
//! (`Turner`). `web/build.sh` makes it.

#[cfg(target_arch = "wasm32")]
mod page {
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

    #[wasm_bindgen]
    #[allow(missing_debug_implementations)]
    pub struct Game {
        dev: wgpu::Device,
        queue: wgpu::Queue,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        game: Sandways,
        waiting: Arc<AtomicU32>,
        trouble: Arc<Mutex<String>>,
        card: String,
    }

    #[wasm_bindgen]
    impl Game {
        pub async fn open(canvas: web_sys::HtmlCanvasElement, file: Vec<u8>, samples: u32) -> Result<Game, JsValue> {
            console_error_panic_hook::set_once();
            let pack = Pack::read(&file).ok_or_else(|| failed("the game file is not whole"))?;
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
            let mill = Mill::new(&pack.sea);
            let game = Sandways::new(&dev, &queue, config.format, samples.clamp(1, 3), pack, &mill);
            Ok(Game { dev, queue, surface, config, game, waiting: Arc::default(), trouble, card })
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
            self.game.arrive(&self.queue, sand, still, slid, &Looks { state, flow }, seconds);
        }

        pub fn step(&mut self, right: f32, ahead: f32, run: bool, alone: bool, dt: f32) {
            self.game.step(&self.queue, &Wish { go: [right, ahead], run, alone }, dt);
        }

        pub fn look(&mut self, round: f32, up: f32, nearer: f32) {
            self.game.turn += round;
            self.game.tilt = (self.game.tilt + up).clamp(-0.25, 1.2);
            self.game.far = (self.game.far * nearer).clamp(2.2, 40.0);
        }

        pub fn pull(&mut self) {
            self.game.pull();
        }

        pub fn again(&mut self) {
            self.game.again();
        }

        /// x, z, pace of the ground close by, depth, metres to the flag, its direction, flag, flags,
        /// seconds, patience used (0 to 1), and 0 walking, 1 lost, 2 there.
        pub fn report(&self) -> Vec<f32> {
            let g = &self.game;
            let (far, turn) = g.flag();
            let state = match g.state {
                State::Walking => 0.0,
                State::Lost => 1.0,
                State::There => 2.0,
            };
            vec![g.who.at[0], g.who.at[1], g.pace(), g.who.down, far, turn, g.next as f32, g.flags.len() as f32 - 1.0, g.seconds, (g.stuck / 9.0).min(1.0), state]
        }

        pub fn draw(&mut self) -> bool {
            let (wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t)) = self.surface.get_current_texture() else { return false };
            let view = t.texture.create_view(&Default::default());
            self.game.draw(&self.dev, &self.queue, &view, (self.config.width, self.config.height));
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
