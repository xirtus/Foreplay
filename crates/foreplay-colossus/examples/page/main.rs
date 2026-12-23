// SPDX-License-Identifier: MPL-2.0
//! What the browser page calls. Built by `scripts/colossus_page.sh`; empty on other targets.
#![cfg(target_arch = "wasm32")]

use bevy_math::Vec3;
use foreplay_colossus::live::{Eye, Live};
use foreplay_colossus::mesh::Skinned;
use foreplay_colossus::undertow::{PARTS, Undertow};
use wasm_bindgen::prelude::*;

/// The canvas, the graphics card, and the giant once it is sculpted.
#[wasm_bindgen]
#[allow(missing_debug_implementations)]
pub struct Page {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    dev: wgpu::Device,
    queue: wgpu::Queue,
    parts: Vec<Skinned>,
    live: Option<Live>,
}

fn fail(e: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
impl Page {
    /// Finds the graphics card.
    pub async fn open(canvas: web_sys::HtmlCanvasElement) -> Result<Page, JsValue> {
        console_error_panic_hook::set_once();
        let (w, h) = (canvas.width().max(1), canvas.height().max(1));
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas)).map_err(fail)?;
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), ..Default::default() })
            .await
            .map_err(fail)?;
        let (dev, queue) = adapter.request_device(&wgpu::DeviceDescriptor::default()).await.map_err(fail)?;
        let config = surface.get_default_config(&adapter, w, h).ok_or_else(|| fail("this canvas cannot be drawn to"))?;
        surface.configure(&dev, &config);
        Ok(Page { surface, config, dev, queue, parts: Vec::new(), live: None })
    }

    /// Sculpts the next part of the body. Gives how much is done, 0 to 1.
    pub fn sculpt(&mut self, cell: f32) -> f32 {
        if self.live.is_none() {
            let (skeleton, joints) = Undertow::bones();
            self.parts.push(Undertow::grow_part(&joints, self.parts.len(), cell));
            if self.parts.len() == PARTS {
                let giant = Undertow { skeleton, joints, parts: std::mem::take(&mut self.parts) };
                self.live = Some(Live::with(&self.dev, &self.queue, self.config.format, giant));
                return 1.0;
            }
        }
        self.parts.len() as f32 / PARTS as f32
    }

    /// Triangles in the body.
    pub fn triangles(&self) -> usize {
        self.live.as_ref().map_or(0, |l| l.giant.parts.iter().map(|p| p.indices.len() / 3).sum())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mood(&mut self, roar: f32, rear: f32, glance: f32, gills: f32, breath: f32) {
        if let Some(l) = &mut self.live {
            l.mood.roar = roar;
            l.mood.rear = rear;
            l.mood.glance = glance;
            l.gills = gills;
            l.breath = breath;
        }
    }

    /// Lets time pass; gives how many containers are on the move.
    pub fn step(&mut self, dt: f32) -> usize {
        self.live.as_mut().map_or(0, |l| {
            l.step(dt);
            l.yard.moving()
        })
    }

    pub fn containers(&self) -> usize {
        self.live.as_ref().map_or(0, |l| l.yard.boxes.len())
    }

    pub fn restart(&mut self) {
        if let Some(l) = &mut self.live {
            l.restart();
        }
    }

    /// How far along the quay the giant is, metres.
    pub fn along(&self) -> f32 {
        self.live.as_ref().map_or(0.0, |l| l.at().x)
    }

    /// How hard the ground shakes at a place.
    pub fn shake(&self, x: f32, y: f32, z: f32) -> f32 {
        self.live.as_ref().map_or(0.0, |l| l.shake(Vec3::new(x, y, z)))
    }

    /// How far a camera at a place must rise to be clear of the containers.
    pub fn room(&self, x: f32, y: f32, z: f32) -> f32 {
        self.live.as_ref().map_or(0.0, |l| l.yard.room(Vec3::new(x, y, z)))
    }

    /// Draws one picture of `w` by `h` pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, w: u32, h: u32, x: f32, y: f32, z: f32, tx: f32, ty: f32, tz: f32, fov: f32) {
        let Some(live) = &mut self.live else { return };
        if [w, h] != [self.config.width, self.config.height] {
            (self.config.width, self.config.height) = (w.max(1), h.max(1));
            self.surface.configure(&self.dev, &self.config);
        }
        let (wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t)) = self.surface.get_current_texture() else {
            self.surface.configure(&self.dev, &self.config);
            return;
        };
        let eye = Eye { at: Vec3::new(x, y, z), to: Vec3::new(tx, ty, tz), fov };
        live.draw(&self.dev, &self.queue, &t.texture.create_view(&Default::default()), [self.config.width, self.config.height], self.config.format.is_srgb(), eye);
        self.queue.present(t);
    }
}
