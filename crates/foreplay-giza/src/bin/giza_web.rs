// SPDX-License-Identifier: MPL-2.0
//! The valley in a browser with WebGPU. The page draws (`View`), a worker keeps the sand (`Keeper`).
//! `web/build.sh` makes it.

#[cfg(target_arch = "wasm32")]
mod page {
    use bevy_math::Vec3;
    use foreplay_giza::drift::Drift;
    use foreplay_giza::history::{self, EVENTS};
    use foreplay_giza::stars::{LATITUDE, NAMED, catalogue};
    use foreplay_giza::valley::{Then, Valley};
    use foreplay_giza::{Ages, Pack};
    use foreplay_sand::dunes::render::{Looks, NEEDS};
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};
    use wasm_bindgen::prelude::*;

    fn failed(e: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&e.to_string())
    }

    /// The sand, on a thread of its own.
    #[wasm_bindgen]
    #[allow(missing_debug_implementations)]
    pub struct Keeper {
        drift: Drift,
        looks: Looks,
    }

    #[wasm_bindgen]
    impl Keeper {
        #[wasm_bindgen(constructor)]
        pub fn new(file: &[u8]) -> Result<Keeper, JsValue> {
            console_error_panic_hook::set_once();
            Ok(Self { drift: Drift::new(Ages::read(file).ok_or_else(|| failed("the file of the sand is not whole"))?), looks: Looks { state: Vec::new(), flow: Vec::new() } })
        }
        pub fn go(&mut self, year: f32) {
            self.drift.go(year);
        }
        pub fn storm(&mut self, more: f32) {
            self.drift.storm(more);
        }
        /// The ground; its looks are kept for `state` and `flow`.
        pub fn show(&mut self, x: f32, y: f32, z: f32) -> Vec<f32> {
            let (surface, looks) = self.drift.show([x, y, z]);
            self.looks = looks;
            surface
        }
        pub fn state(&mut self) -> Vec<u8> {
            std::mem::take(&mut self.looks.state)
        }
        pub fn flow(&mut self) -> Vec<u8> {
            std::mem::take(&mut self.looks.flow)
        }
        pub fn under(&self) -> Vec<f32> {
            self.drift.under().to_vec()
        }
    }

    #[wasm_bindgen]
    #[allow(missing_debug_implementations)]
    pub struct View {
        dev: wgpu::Device,
        queue: wgpu::Queue,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        valley: Valley,
        /// The ground on its way from one state to the next.
        from: Vec<f32>,
        to: Vec<f32>,
        way: f32,
        named: Vec<foreplay_giza::stars::Star>,
        samples: u32,
        storm: f32,
        waiting: Arc<AtomicU32>,
        trouble: Arc<Mutex<String>>,
        card: String,
    }

    #[wasm_bindgen]
    impl View {
        pub async fn open(canvas: web_sys::HtmlCanvasElement, file: Vec<u8>, samples: u32) -> Result<View, JsValue> {
            console_error_panic_hook::set_once();
            let pack = Pack::read(&file).ok_or_else(|| failed("the file of the valley is not whole"))?;
            drop(file);
            let (w, h) = (canvas.width().max(1), canvas.height().max(1));
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::BROWSER_WEBGPU, ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(failed)?;
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })
                .await
                .map_err(failed)?;
            if !adapter.features().contains(NEEDS) {
                return Err(failed("this graphics card cannot smooth 32-bit heights (float32-filterable), which the land needs"));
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
            let valley = Valley::new(&dev, &queue, config.format, samples, pack);
            let all = catalogue();
            let named = NAMED.iter().map(|n| all[n.0]).collect();
            Ok(View { dev, queue, surface, config, valley, from: Vec::new(), to: Vec::new(), way: 1.0, named, samples, storm: 0.0, waiting: Arc::default(), trouble, card })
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

        /// Year, degrees that the sun has come since the spring equinox, hour by the sun.
        pub fn at(&mut self, year: f32, season: f32, hour: f32) {
            self.valley.at(&self.queue, Then { year, season, hour });
        }

        /// The way to the light, for the worker.
        pub fn light(&self) -> Vec<f32> {
            self.valley.lamp_way().to_vec()
        }

        /// The ground from the worker; the sand gets there in a while.
        pub fn arrive(&mut self, surface: Vec<f32>, state: Vec<u8>, flow: Vec<u8>) {
            let first = self.to.is_empty();
            self.from = if first { surface.clone() } else { self.valley.ground().to_vec() };
            self.valley.arrive(&self.queue, self.from.clone(), &Looks { state, flow });
            self.to = surface;
            self.way = if first { 1.0 } else { 0.0 };
        }

        /// How hard it storms, 0 to 1.
        pub fn blow(&mut self, storm: f32) {
            self.storm = storm;
        }

        /// The eye: where, how high above the ground (or, with `level`, above the pavement of the Great
        /// Pyramid), which way (from north over east) and how far up it looks, and its angle, degrees.
        #[allow(clippy::too_many_arguments)]
        pub fn eye(&mut self, x: f32, up: f32, z: f32, level: bool, around: f32, rise: f32, fov: f32) {
            let v = &mut self.valley;
            let ground = v.height(x, z);
            let y = if level { up.max(ground + 1.2) } else { ground + up };
            let (a, r) = (around.to_radians(), rise.to_radians());
            v.eye.at = Vec3::new(x, y, z);
            v.eye.to = v.eye.at + Vec3::new(a.sin() * r.cos(), r.sin(), -a.cos() * r.cos()) * 420.0;
            v.eye.fov = fov;
        }

        pub fn height(&self, x: f32, z: f32) -> f32 {
            self.valley.height(x, z)
        }

        /// The names of the stars that have one.
        pub fn names(&self) -> Vec<String> {
            NAMED.iter().map(|n| n.1.to_string()).collect()
        }

        /// Where on the picture they are, x and y from 0 to 1 (below 0: not to be seen), the pole of the
        /// sky last.
        pub fn places(&self) -> Vec<f32> {
            let aspect = self.config.width as f32 / self.config.height as f32;
            let year = f64::from(self.valley.then().year);
            let pole = Vec3::new(0.0, LATITUDE.sin() as f32, -LATITUDE.cos() as f32);
            self.named
                .iter()
                .map(|s| self.valley.stands_at(s.seen(year).0.as_vec3()))
                .chain([pole])
                .flat_map(|w| if w.y > 0.02 && !self.valley.behind_stone(w) { self.valley.on_picture(w, aspect).unwrap_or([-1.0; 2]) } else { [-1.0; 2] })
                .collect()
        }

        pub fn draw(&mut self, dt: f32) -> bool {
            let (wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t)) = self.surface.get_current_texture() else { return false };
            if self.way < 1.0 {
                self.way = (self.way + dt * 1.6).min(1.0);
                self.valley.between(&self.queue, &self.from, &self.to, self.way * self.way * (3.0 - 2.0 * self.way));
            }
            let m = &mut self.valley.mood;
            m.time += dt;
            m.blowing = 0.25 + 1.3 * self.storm;
            m.haze = 0.000035 + 0.0011 * self.storm * self.storm;
            m.sand_gone = (m.sand_gone + dt * (5.0 + 11.0 * self.storm)) % 4096.0;
            m.ripples_gone += dt * 0.004 * (0.3 + 2.0 * self.storm);
            self.valley.air(&self.queue, 1.2 + 3.6 * self.storm);
            let view = t.texture.create_view(&Default::default());
            let mut enc = self.dev.create_command_encoder(&Default::default());
            self.valley.draw(&self.dev, &self.queue, &mut enc, &view, (self.config.width, self.config.height), self.samples);
            self.queue.submit([enc.finish()]);
            self.queue.present(t);
            self.waiting.fetch_add(1, Relaxed);
            let w = self.waiting.clone();
            self.queue.on_submitted_work_done(move || {
                w.fetch_sub(1, Relaxed);
            });
            true
        }

        /// Stones and triangles of the last picture.
        pub fn count(&self) -> Vec<u32> {
            self.valley.count().to_vec()
        }
    }

    /// Years of the events, then their titles and texts.
    #[wasm_bindgen]
    pub fn event_years() -> Vec<f32> {
        EVENTS.iter().map(|e| e.year).collect()
    }
    #[wasm_bindgen]
    pub fn event_words() -> Vec<String> {
        EVENTS.iter().flat_map(|e| [e.title.to_string(), e.text.to_string()]).collect()
    }
    /// How deep the sand lay round the Sphinx, metres, at `n` years evenly from the first to the last.
    #[wasm_bindgen]
    pub fn sand_curve(n: u32) -> Vec<f32> {
        (0..n).map(|k| history::sand(history::FIRST + (history::LAST - history::FIRST) * k as f32 / (n - 1).max(1) as f32).sphinx).collect()
    }
    /// Height of the flood, 0 to 1, and how far the crops are, for a season in degrees.
    #[wasm_bindgen]
    pub fn season(degrees: f32) -> Vec<f32> {
        vec![history::flood(degrees.to_radians()), history::crops(degrees.to_radians())]
    }
}

fn main() {}
