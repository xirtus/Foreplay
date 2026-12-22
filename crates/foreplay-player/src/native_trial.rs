// SPDX-License-Identifier: MPL-2.0
//! Shared 60 Hz runner for compact native template binaries. The entry
//! module supplies its own game, HUD, optional depth scene and verification.
#[path = "presentation.rs"]
mod presentation;
use crate::{Game, Kit, TITLE, game, paint};
use foreplay_render::{SurfaceSwapchainPresenter, WgpuRenderDevice};

use std::{path::PathBuf, sync::Arc, time::Instant};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

pub type Draw = Box<dyn FnMut(&wgpu::Device, &wgpu::Queue, &wgpu::Texture, &Game)>;
struct Canvas {
    scene: Option<Draw>,
    ui: egui::Context,
    renderer: egui_wgpu::Renderer,
}
impl Canvas {
    fn new(d: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let ui = egui::Context::default();
        paint::fonts(&ui);
        Self {
            ui,
            scene: crate::scene(d, format),
            renderer: egui_wgpu::Renderer::new(d, format, Default::default()),
        }
    }
    fn draw(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        t: &wgpu::Texture,
        g: &Game,
        paused: bool,
    ) {
        if let Some(scene) = &mut self.scene {
            scene(d, q, t, g);
        }
        let pixels = [t.width(), t.height()];
        let scale = (pixels[0] as f32 / 1280.).min(pixels[1] as f32 / 720.);
        let area = egui::vec2(pixels[0] as f32, pixels[1] as f32) / scale;
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, area)),
            ..Default::default()
        };
        raw.viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        let mut ui = self.ui.run_ui(raw, |ui| {
            paint::draw(ui, g, (area - egui::vec2(1280., 720.)) * 0.5, paused)
        });
        for (id, changes) in &ui.textures_delta.set {
            for change in changes {
                self.renderer.update_texture(d, q, *id, change);
            }
        }
        let mut encoder = d.create_command_encoder(&Default::default());
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: pixels,
            pixels_per_point: ui.pixels_per_point,
        };
        let jobs = self.ui.tessellate(ui.shapes, ui.pixels_per_point);
        let extra = self
            .renderer
            .update_buffers(d, q, &mut encoder, &jobs, &desc);
        let view = t.create_view(&Default::default());
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if self.scene.is_some() {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        self.renderer
            .render(&mut pass.forget_lifetime(), &jobs, &desc);
        q.submit(extra.into_iter().chain([encoder.finish()]));
        for id in &ui.textures_delta.free {
            self.renderer.free_texture(id);
        }
        ui.textures_delta.clear();
    }
}

fn capture(kit: &Kit, path: PathBuf) -> Result<(), String> {
    let gpu = WgpuRenderDevice::new_or_fallback();
    let d = gpu.device().ok_or("GPU unavailable")?;
    let q = gpu.queue().ok_or("missing queue")?;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut canvas = Canvas::new(d, format);
    let (width, height) = (1280, 720);
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let t = d.create_texture(&wgpu::TextureDescriptor {
        label: Some(TITLE),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let buffer = d.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(4 * width * height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    std::fs::create_dir_all(&path).map_err(|e| e.to_string())?;
    game::verify(kit, |name, g| {
        canvas.draw(d, q, &t, g, false);
        let mut enc = d.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width * 4),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        q.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        d.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        {
            let frame = buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|e| e.to_string())?;
            if frame.chunks_exact(4).any(|p| p[3] != 255)
                || frame.chunks_exact(4).all(|p| p == &frame[..4])
            {
                return Err("invalid capture".into());
            }
            image::save_buffer(
                path.join(format!("{name}.png")),
                &frame,
                width,
                height,
                image::ColorType::Rgba8,
            )
            .map_err(|e| e.to_string())?;
        }
        buffer.unmap();
        Ok(())
    })
}

struct App {
    frames: Option<u32>,
    retry: presentation::Retry,
    g: Game,
    gpu: WgpuRenderDevice,
    window: Option<Arc<Window>>,
    screen: Option<(SurfaceSwapchainPresenter<'static>, Canvas)>,
    last: Instant,
    elapsed: f64,
    paused: bool,
    failure: Option<String>,
}
impl App {
    fn fail(&mut self, e: &ActiveEventLoop, msg: String) {
        self.failure = Some(msg);
        e.exit();
    }
    fn start(&mut self, e: &ActiveEventLoop) -> Result<(), String> {
        let win = Arc::new(
            e.create_window(
                Window::default_attributes()
                    .with_title(TITLE)
                    .with_inner_size(winit::dpi::LogicalSize::new(1280., 720.)),
            )
            .map_err(|e| e.to_string())?,
        );
        let d = self.gpu.device().ok_or("GPU unavailable")?;
        let surface = self
            .gpu
            .instance()
            .create_surface(win.clone())
            .map_err(|e| e.to_string())?;
        let size = win.inner_size();
        let surface = SurfaceSwapchainPresenter::new(
            surface,
            self.gpu.adapter().ok_or("no adapter")?,
            d,
            size.width.max(1),
            size.height.max(1),
            true,
        );
        let canvas = Canvas::new(d, surface.format());
        self.screen = Some((surface, canvas));
        self.window = Some(win);
        self.last = Instant::now();
        Ok(())
    }
    fn frame(&mut self) -> Result<(), String> {
        let now = Instant::now();
        if !self.paused {
            self.elapsed += (now - self.last).as_secs_f64().min(0.2);
        }
        self.last = now;
        while self.elapsed >= 1. / 60. {
            self.g.tick()?;
            self.elapsed -= 1. / 60.;
        }
        let Some((surface, canvas)) = &mut self.screen else {
            return Ok(());
        };
        let d = self.gpu.device().ok_or("missing device")?;
        let q = self.gpu.queue().ok_or("missing queue")?;
        let frame = match surface.acquire_frame(d) {
            Ok(frame) => frame,
            Err(err)=>return self.retry.miss(Instant::now(),err,self.frames.is_some())
                .map_err(|_|format!("No display frame presented ({err}). Use --capture DIR for offscreen verification.")),
        };
        canvas.draw(d, q, &frame.texture, &self.g, self.paused);
        surface.present(q, frame);
        self.retry.presented();
        if let Some(n) = &mut self.frames {
            *n = n.saturating_sub(1);
        }
        Ok(())
    }
}
impl ApplicationHandler for App {
    fn resumed(&mut self, e: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.start(e)
        {
            self.fail(e, error);
        }
    }
    fn window_event(&mut self, e: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => e.exit(),
            WindowEvent::Focused(false) => {
                self.paused = true;
                self.g.interrupt();
            }
            WindowEvent::KeyboardInput { event, .. } if !event.repeat => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    let down = event.state.is_pressed();
                    match key {
                        KeyCode::Escape if down => e.exit(),
                        KeyCode::KeyR if down => match self.g.restart() {
                            Ok(()) => {
                                self.paused = false;
                            }
                            Err(msg) => self.fail(e, msg),
                        },
                        KeyCode::KeyP if down => {
                            self.paused = !self.paused;
                            self.g.interrupt();
                        }
                        _ if !self.paused => self.g.keys.edge(key, down),
                        _ => {}
                    }
                }
            }
            WindowEvent::Resized(size) => {
                if let Some((s, _)) = &mut self.screen
                    && let Some(d) = self.gpu.device()
                {
                    s.resize(d, size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::Occluded(false) => self.retry.wake(),
            WindowEvent::RedrawRequested => {
                if self
                    .retry
                    .retry_at()
                    .is_some_and(|when| Instant::now() < when)
                {
                    return;
                }

                if let Err(msg) = self.frame() {
                    self.fail(e, msg);
                } else if self.frames == Some(0) {
                    println!("Presented smoke frames");
                    e.exit();
                }
            }
            _ => {}
        }
    }
    fn about_to_wait(&mut self, e: &ActiveEventLoop) {
        if let Some(when) = self.retry.retry_at() {
            if Instant::now() < when {
                e.set_control_flow(winit::event_loop::ControlFlow::WaitUntil(when));
                return;
            }
            self.retry.wake();
        }
        e.set_control_flow(winit::event_loop::ControlFlow::Wait);
        if let Some(win) = &self.window {
            win.request_redraw();
        }
    }
}

pub fn run(
    kit: Kit,
    verify: bool,
    dir: Option<PathBuf>,
    frames: Option<u32>,
) -> Result<(), String> {
    if let Some(path) = dir {
        return capture(&kit, path);
    }
    if verify {
        return game::verify(&kit, |_, _| Ok(()));
    }
    let mut app = App {
        frames,
        retry: presentation::Retry::default(),
        g: Game::new(&kit)?,
        gpu: WgpuRenderDevice::new_or_fallback(),
        window: None,
        screen: None,
        last: Instant::now(),
        elapsed: 0.,
        paused: false,
        failure: None,
    };
    EventLoop::new()
        .map_err(|e| e.to_string())?
        .run_app(&mut app)
        .map_err(|e| e.to_string())?;
    if let Some(reason) = app.failure {
        return Err(reason);
    }
    if app.frames.is_some_and(|n| n > 0) {
        return Err("Smoke window closed before presentation".into());
    }
    Ok(())
}
