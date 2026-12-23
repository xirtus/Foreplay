// SPDX-License-Identifier: MPL-2.0
//! The scenes of `flame`, live in a browser with WebGPU. `web/build.sh` makes the page.

#[cfg(target_arch = "wasm32")]
mod page {
    use foreplay_flame::show::{HDR, Scene, Stage};
    use foreplay_veil::{Drawn, Veil};

    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};
    use wasm_bindgen::prelude::*;

    /// One canvas with one scene.
    #[wasm_bindgen]
    #[allow(missing_debug_implementations)]
    pub struct Show {
        dev: wgpu::Device,
        queue: wgpu::Queue,
        surface: wgpu::Surface<'static>,
        config: wgpu::SurfaceConfiguration,
        veil: Veil,
        stage: Stage,
        scene: Scene,
        drawn: Drawn,
        /// The mesh of the Eiffel Tower, once it is loaded.
        iron: Vec<u8>,
        picture: u32,
        /// Marks handed to the card that it has not reached yet.
        waiting: Arc<AtomicU32>,
        /// The first thing that went wrong on the card.
        trouble: Arc<Mutex<String>>,
        card: String,
    }

    fn note(to: &Mutex<String>, text: &str) {
        if let Ok(mut t) = to.lock() {
            if t.is_empty() {
                text.clone_into(&mut t);
            }
        }
    }

    fn failed(e: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&e.to_string())
    }

    #[wasm_bindgen]
    impl Show {
        /// Asks for the graphics card and sets up a scene.
        pub async fn open(canvas: web_sys::HtmlCanvasElement, name: String, cells: u32, shrink: u32) -> Result<Show, JsValue> {
            console_error_panic_hook::set_once();
            let (w, h) = (canvas.width().max(1), canvas.height().max(1));
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::BROWSER_WEBGPU, ..wgpu::InstanceDescriptor::new_without_display_handle() });
            let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(failed)?;
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })
                .await
                .map_err(failed)?;
            let info = adapter.get_info();
            let (dev, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default()).await.map_err(failed)?;
            let trouble: Arc<Mutex<String>> = Arc::default();
            let first = trouble.clone();
            dev.on_uncaptured_error(Arc::new(move |e| note(&first, &e.to_string())));
            let first = trouble.clone();
            dev.set_device_lost_callback(move |why, text| note(&first, &format!("the graphics card was lost ({why:?}): {text}")));
            let mut config = surface.get_default_config(&adapter, w, h).ok_or_else(|| failed("the canvas cannot be drawn on"))?;
            config.format = config.format.remove_srgb_suffix();
            surface.configure(&dev, &config);
            let mut veil = Veil::new(&dev, &queue, HDR);
            veil.shrink = shrink;
            let scene = Scene::new(&dev, &queue, &name, cells);
            let drawn = veil.drawn(&dev, scene.gas.room().cells);
            let stage = Stage::new(&dev, &veil, (w, h), config.format);
            Ok(Show { dev, queue, surface, config, veil, stage, scene, drawn, iron: Vec::new(), picture: 0, waiting: Arc::default(), trouble, card: info.name })
        }

        /// The card's name, if the browser tells.
        #[wasm_bindgen(getter)]
        pub fn card(&self) -> String {
            self.card.clone()
        }

        /// What went wrong on the card, if anything.
        #[wasm_bindgen(getter)]
        pub fn trouble(&self) -> String {
            self.trouble.lock().map(|t| t.clone()).unwrap_or_default()
        }

        /// Cells across, up and deep.
        #[wasm_bindgen(getter)]
        pub fn cells(&self) -> Vec<u32> {
            self.scene.gas.room().cells.to_array().to_vec()
        }

        #[wasm_bindgen(getter)]
        pub fn time(&self) -> f32 {
            self.scene.gas.time()
        }

        /// Marks the card has not reached yet, see `mark`.
        #[wasm_bindgen(getter)]
        pub fn waiting(&self) -> u32 {
            self.waiting.load(Relaxed)
        }

        /// Starts a scene from its beginning.
        pub fn scene(&mut self, name: &str, cells: u32) {
            self.scene = Scene::new(&self.dev, &self.queue, name, cells);
            self.drawn = self.veil.drawn(&self.dev, self.scene.gas.room().cells);
        }

        pub fn shrink(&mut self, by: u32) {
            self.veil.shrink = by;
        }

        pub fn resize(&mut self, w: u32, h: u32) {
            (self.config.width, self.config.height) = (w.max(1), h.max(1));
            self.surface.configure(&self.dev, &self.config);
            self.stage = Stage::new(&self.dev, &self.veil, (w.max(1), h.max(1)), self.config.format);
            if !self.iron.is_empty() {
                self.stage.iron(&self.dev, &self.queue, &self.veil, &self.iron);
            }
        }

        /// Hands over the mesh of the Eiffel Tower, `eiffel.bin`. False if the file is not whole.
        pub fn iron(&mut self, file: Vec<u8>) -> bool {
            let fits = self.stage.iron(&self.dev, &self.queue, &self.veil, &file);
            self.iron = if fits { file } else { Vec::new() };
            fits
        }

        /// Moves on by `steps` sixtieths of a second without drawing.
        pub fn step(&mut self, steps: u32) {
            for _ in 0..steps {
                self.scene.step(&self.dev, &self.queue, 1.0 / 60.0);
            }
        }

        /// Draws a picture.
        pub fn draw(&mut self) -> bool {
            let (wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t)) = self.surface.get_current_texture() else { return false };
            let view = t.texture.create_view(&Default::default());
            self.picture += 1;
            self.stage.draw(&self.dev, &self.queue, &self.veil, &mut self.drawn, &self.scene, self.picture, &view);
            self.queue.present(t);
            true
        }

        /// Counts as waiting until the card has finished everything asked so far.
        pub fn mark(&self) {
            self.waiting.fetch_add(1, Relaxed);
            let waiting = self.waiting.clone();
            self.queue.on_submitted_work_done(move || {
                waiting.fetch_sub(1, Relaxed);
            });
        }

        /// Something blows up where the ray through (u, v), 0..1 from the top left, meets the ground.
        pub fn boom(&mut self, u: f32, v: f32, radius: f32) -> bool {
            let at = self.scene.point(u, v, self.shape());
            if let Some(at) = at {
                self.scene.boom(at, radius);
            }
            at.is_some()
        }

        /// Points the breath.
        pub fn aim(&mut self, u: f32, v: f32) {
            self.scene.aim = self.scene.point(u, v, self.shape());
        }

        pub fn let_go(&mut self) {
            self.scene.aim = None;
        }

        /// Sweeps through the air from one place in the picture to another in `dt` seconds.
        pub fn sweep(&mut self, u0: f32, v0: f32, u: f32, v: f32, dt: f32) {
            self.scene.sweep([u0, v0], [u, v], self.shape(), dt);
        }

        pub fn whirl(&mut self, on: bool) {
            self.scene.whirl(on);
        }

        pub fn orbit(&mut self, turn: f32, rise: f32, nearer: f32) {
            self.scene.orbit(turn, rise, nearer);
        }

        pub fn wind(&mut self, x: f32, z: f32) {
            self.scene.air.wind.velocity = [x, z];
        }

        fn shape(&self) -> f32 {
            self.config.width as f32 / self.config.height as f32
        }
    }
}

fn main() {}
