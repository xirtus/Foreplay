// SPDX-License-Identifier: MPL-2.0
//! Native window, frame pacing, WGPU presentation and repeatable captures.

#[path = "../../presentation.rs"]
mod presentation;

use foreplay_render::{SurfaceSwapchainPresenter, WgpuRenderDevice};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

use super::{Game, TICK_SECONDS, TITLE, audio::Audio, replay, scene::Scene};

pub(super) enum Command {
    Play,
    Verify,
    Smoke,
    Capture(PathBuf),
    CompareBark(PathBuf),
}

struct Canvas {
    scene: Scene,
    ui: egui::Context,
    hud: egui_wgpu::Renderer,
}

impl Canvas {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        game: &Game,
    ) -> Self {
        Self {
            scene: Scene::new(device, queue, format, game),
            ui: egui::Context::default(),
            hud: egui_wgpu::Renderer::new(device, format, Default::default()),
        }
    }

    fn draw(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        texture: &wgpu::Texture,
        game: &Game,
        paused: bool,
    ) {
        self.scene.draw(d, q, texture, game);
        if game.clean_capture {
            return;
        }
        let pixels = [texture.width(), texture.height()];
        let scale = (pixels[0] as f32 / 1280.0)
            .min(pixels[1] as f32 / 800.0)
            .max(0.65);
        let mut raw = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(pixels[0] as f32 / scale, pixels[1] as f32 / scale),
            )),
            ..Default::default()
        };
        raw.viewports
            .get_mut(&egui::ViewportId::ROOT)
            .unwrap()
            .native_pixels_per_point = Some(scale);
        let mut output = self.ui.run_ui(raw, |ui| {
            let mode = match game.player.mode {
                super::Mode::Walking => "Walking",
                super::Mode::Branch => "Bark grip",
                super::Mode::Airborne => "Airborne",
                super::Mode::Flight => "Powered flight",
                super::Mode::Glide => "Glide",
                super::Mode::Grind => "Vine grind",
            };
            game.flow
                .draw(ui, mode, game.player.velocity.length(), paused);
            if let Some(notice) = &game.save_notice {
                let p = ui.max_rect().right_bottom() - egui::vec2(28., 70.);
                ui.painter().text(
                    p,
                    egui::Align2::RIGHT_BOTTOM,
                    notice,
                    egui::FontId::proportional(13.0),
                    egui::Color32::from_rgb(241, 210, 158),
                );
            }
        });
        for (id, changes) in &output.textures_delta.set {
            for delta in changes {
                self.hud.update_texture(d, q, *id, delta);
            }
        }
        let jobs = self.ui.tessellate(output.shapes, output.pixels_per_point);
        let description = egui_wgpu::ScreenDescriptor {
            size_in_pixels: pixels,
            pixels_per_point: output.pixels_per_point,
        };
        let mut transaction = d.create_command_encoder(&Default::default());
        let extra = self
            .hud
            .update_buffers(d, q, &mut transaction, &jobs, &description);
        let view = texture.create_view(&Default::default());
        let pass = transaction.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        self.hud
            .render(&mut pass.forget_lifetime(), &jobs, &description);
        q.submit(extra.into_iter().chain([transaction.finish()]));
        for id in &output.textures_delta.free {
            self.hud.free_texture(id);
        }
        output.textures_delta.clear();
    }
}

fn capture(gpu: WgpuRenderDevice, mut game: Game, directory: &Path) -> Result<(), String> {
    let (d, q) = hardware(&gpu)?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut canvas = Canvas::new(d, q, format, &game);
    let [width, height] = [game.settings.width, game.settings.height];
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = d.create_texture(&wgpu::TextureDescriptor {
        label: Some("Fantasia capture"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let stride = (width * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buffer = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Fantasia capture pixels"),
        size: u64::from(stride) * u64::from(height),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
    replay::run(&mut game, |name, game| {
        canvas.draw(d, q, &texture, game, false);
        let mut encoder = d.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            size,
        );
        q.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        d.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let bytes = {
            let mapped = buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|e| e.to_string())?;
            let bytes = mapped
                .chunks_exact(stride as usize)
                .flat_map(|row| row[..width as usize * 4].iter().copied())
                .collect::<Vec<_>>();
            if bytes.chunks_exact(4).all(|pixel| pixel == &bytes[0..4]) {
                return Err(format!("Render {name} is empty"));
            }
            bytes
        };
        buffer.unmap();
        let path = directory.join(format!("{name}.png"));
        image::save_buffer(&path, &bytes, width, height, image::ColorType::Rgba8)
            .map_err(|e| e.to_string())?;
        println!("Captured {}", path.display());
        Ok(())
    })
}

fn hardware(gpu: &WgpuRenderDevice) -> Result<(&wgpu::Device, &wgpu::Queue), String> {
    gpu.device()
        .zip(gpu.queue())
        .ok_or_else(|| "Fantasia requires a WGPU adapter for interactive play and captures".into())
}

struct App {
    game: Game,
    gpu: WgpuRenderDevice,
    surface: Option<(SurfaceSwapchainPresenter<'static>, Canvas)>,
    window: Option<Arc<Window>>,
    last: Instant,
    accumulator: f32,
    captured: bool,
    focused: bool,
    audio: Option<Audio>,
    retry: presentation::Retry,
    smoke: Option<u32>,
    error: Option<String>,
}

impl App {
    fn init(&mut self, event: &ActiveEventLoop) -> Result<(), String> {
        let window = Arc::new(
            event
                .create_window(
                    Window::default_attributes()
                        .with_title(TITLE)
                        .with_inner_size(winit::dpi::LogicalSize::new(
                            self.game.settings.width,
                            self.game.settings.height,
                        )),
                )
                .map_err(|e| e.to_string())?,
        );
        let (device, queue) = hardware(&self.gpu)?;
        let surface = self
            .gpu
            .instance()
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let size = window.inner_size();
        let surface = SurfaceSwapchainPresenter::new(
            surface,
            self.gpu.adapter().ok_or("No presentation adapter")?,
            device,
            size.width.max(1),
            size.height.max(1),
            true,
        );
        let canvas = Canvas::new(device, queue, surface.format(), &self.game);
        self.surface = Some((surface, canvas));
        window.focus_window();
        self.window = Some(window);
        self.last = Instant::now();
        Ok(())
    }

    fn grab(&mut self, grab: bool) {
        if let Some(window) = &self.window {
            if grab {
                self.captured = window
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
                    .is_ok();
            } else {
                let _ = window.set_cursor_grab(CursorGrabMode::None);
                self.captured = false;
            }
            window.set_cursor_visible(!self.captured);
        }
    }

    fn redraw(&mut self) -> Result<(), String> {
        let now = Instant::now();
        if self.focused {
            self.accumulator += (now - self.last).as_secs_f32().min(0.075);
        }
        self.last = now;
        while self.accumulator >= TICK_SECONDS {
            self.game.tick();
            self.accumulator -= TICK_SECONDS;
        }
        if let Some(audio) = &mut self.audio {
            audio.update(&self.game, self.focused);
        }
        let Some((surface, canvas)) = &mut self.surface else {
            return Ok(());
        };
        let (d, q) = hardware(&self.gpu)?;
        let frame = match surface.acquire_frame(d) {
            Ok(frame) => frame,
            Err(err) => {
                return self.retry.miss(now, err, self.smoke.is_some())
                    .map_err(|_| format!("Fantasia window could not present ({err}). Use --capture DIR for offscreen verification."));
            }
        };
        canvas.draw(d, q, &frame.texture, &self.game, !self.focused);
        surface.present(q, frame);
        self.retry.presented();
        if let Some(n) = &mut self.smoke {
            *n = n.saturating_sub(1);
        }
        Ok(())
    }

    fn fail(&mut self, event: &ActiveEventLoop, message: String) {
        self.error = Some(message);
        event.exit();
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.init(event)
        {
            self.fail(event, error);
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if self.captured
            && self.focused
            && let DeviceEvent::MouseMotion { delta: (x, y) } = event
        {
            self.game.mouse(x as f32, y as f32);
        }
    }

    fn window_event(&mut self, loop_: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => loop_.exit(),
            WindowEvent::Focused(focused) => {
                self.focused = focused;
                if !focused {
                    self.game.interrupt();
                    self.grab(false);
                    self.accumulator = 0.0;
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } if state.is_pressed() && !self.game.flow.is_open() => self.grab(true),
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } if !event.repeat && (!is_synthetic || !event.state.is_pressed()) => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    let down = event.state.is_pressed();
                    if down && key == KeyCode::Escape && !self.game.flow.is_open() {
                        self.grab(false);
                        self.game.interrupt();
                    } else {
                        self.game.input(key, down);
                        if self.game.flow.is_open() && self.captured {
                            self.grab(false);
                        }
                    }
                }
            }
            WindowEvent::Resized(size) => {
                if let Some((surface, _)) = &mut self.surface
                    && let Some(d) = self.gpu.device()
                {
                    surface.resize(d, size.width.max(1), size.height.max(1));
                }
            }
            WindowEvent::Occluded(false) => self.retry.wake(),
            WindowEvent::RedrawRequested => {
                if self.retry.retry_at().is_some_and(|t| Instant::now() < t) {
                    return;
                }
                if let Err(error) = self.redraw() {
                    self.fail(loop_, error);
                } else if self.smoke == Some(0) {
                    println!("Fantasia presented five native frames");
                    loop_.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event: &ActiveEventLoop) {
        if let Some(when) = self.retry.retry_at() {
            if Instant::now() < when {
                event.set_control_flow(ControlFlow::WaitUntil(when));
                return;
            }
            self.retry.wake();
        }
        event.set_control_flow(ControlFlow::Wait);
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

pub(super) fn run(mut game: Game, mode: Command, use_scan: bool) -> Result<(), String> {
    if matches!(mode, Command::Verify) {
        return replay::run(&mut game, |_, _| Ok(()));
    }
    let scan = if use_scan {
        Some(
            game.asset_root
                .as_deref()
                .ok_or("Scan mode needs the original bark maps. Use --assets DIR.")?,
        )
    } else {
        None
    };
    game.bark = Some(super::material::Bark::prepare(scan)?);
    println!(
        "Fantasia bark · {}",
        if use_scan {
            "Poly Haven reference maps"
        } else {
            "MatSynth metasequoia_bark"
        }
    );
    game.traveler = super::traveler::load(game.asset_root.as_deref())?;
    if let Some(actor) = &game.traveler {
        println!(
            "Fantasia mounted authored fairy · {} vertices · {} triangles",
            actor.vertex_count(),
            actor.indices().len() / 3
        );
    }
    if matches!(mode, Command::Play) {
        game.third_person = game.traveler.is_some();
        if game.traveler.is_none() {
            game.save_notice.get_or_insert_with(|| {
                "Fairy model unavailable · use --assets to mount Fantasia assets".into()
            });
        }
    }
    let gpu = WgpuRenderDevice::new_or_fallback();
    if let Command::Capture(directory) = mode {
        return capture(gpu, game, &directory);
    }
    let mut app = App {
        game,
        gpu,
        surface: None,
        window: None,
        last: Instant::now(),
        accumulator: 0.0,
        captured: false,
        focused: true,
        audio: matches!(mode, Command::Play).then(Audio::new),
        retry: Default::default(),
        smoke: matches!(mode, Command::Smoke).then_some(5),
        error: None,
    };
    EventLoop::new()
        .map_err(|e| e.to_string())?
        .run_app(&mut app)
        .map_err(|e| e.to_string())?;
    if let Some(error) = app.error {
        return Err(error);
    }
    if app.smoke.is_some_and(|n| n != 0) {
        return Err("Window closed before the requested Fantasia frames were presented".into());
    }
    Ok(())
}
