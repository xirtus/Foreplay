// SPDX-License-Identifier: MPL-2.0
//! Interactive forest viewer: fly or walk with keyboard + mouse or a
//! gamepad, change season, weather, time of day and let the forest live.
//! Sound comes from foreplay-audio's procedural soundscape (birds by day,
//! crickets at night, rain, wind, leaf-litter and snow footsteps).

use crate::env::Env;
use crate::grow::TreeModel;
use crate::render::{FloraRenderer, Quality, Show, View};
use crate::world::{Forest, Life};
use bevy_math::{Vec2, Vec3};
use foreplay_audio::{CpalAudioDriver, IslandAmbience, IslandSound, IslandSoundscape, StepSurface};
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

pub const HELP: &str = "\
Flora forest viewer
  Move        WASD, Space up, C / Ctrl down, Shift fast, mouse wheel = speed
  Look        click to grab the mouse, Esc to release (Esc again quits)
  F           walk on the ground / fly
  1 2 3 4     spring, summer, autumn, winter     [ ]  nudge the season
  O           seasons run on their own (a year in 6 minutes)
  T / Shift+T one hour later / earlier            L  day runs on its own
  R           rain: off, light, heavy             N  snow weather on/off
  Y (hold)    forest time-lapse (4 years a second; trees die, fall, regrow)
  U           one year passes
  - / =       fewer / more leaves (detail)        V  next camera spot
  H           this help
Gamepad: left stick move, right stick look, triggers up/down, A walk/fly,
  Y rain, X (hold) time-lapse, LB/RB season, d-pad up/down hour, Start help";

/// Camera that flies freely or walks on the terrain.
#[derive(Clone, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub speed: f32,
    pub walking: bool,
    step_dist: f32,
    bob: f32,
}

impl Camera {
    #[must_use]
    pub fn new(pos: Vec3, yaw: f32, pitch: f32) -> Self {
        Self { pos, yaw, pitch, speed: 14.0, walking: false, step_dist: 0.0, bob: 0.0 }
    }

    #[must_use]
    pub fn forward(&self) -> Vec3 {
        Vec3::new(self.yaw.cos() * self.pitch.cos(), self.pitch.sin(), self.yaw.sin() * self.pitch.cos())
    }

    /// Move by `wish` (x right, y up, z forward, each -1..1). Returns true
    /// when a foot touches the ground this step (walking only).
    pub fn update(&mut self, wish: Vec3, fast: bool, dt: f32, forest: &Forest) -> bool {
        let fwd = Vec3::new(self.yaw.cos(), 0.0, self.yaw.sin());
        let right = Vec3::new(-fwd.z, 0.0, fwd.x);
        if self.walking {
            let speed = if fast { 4.6 } else { 1.7 };
            let mut d = (fwd * wish.z + right * wish.x).clamp_length_max(1.0) * speed * dt;
            // trunks are solid: slide around them
            let next = self.pos + d;
            for c in forest.trees_in(Vec2::new(next.x - 3.0, next.z - 3.0), Vec2::new(next.x + 3.0, next.z + 3.0)) {
                if c.fallen {
                    continue;
                }
                let to = Vec2::new(next.x - c.base.x, next.z - c.base.z);
                let min = c.radius + 0.3;
                if to.length() < min {
                    let push = to.normalize_or_zero() * (min - to.length());
                    d.x += push.x;
                    d.z += push.y;
                }
            }
            self.pos += d;
            let moved = Vec2::new(d.x, d.z).length();
            self.bob += moved * 4.1;
            self.pos.y = forest.terrain.height(self.pos.x, self.pos.z) + 1.7 + (self.bob).sin().abs() * 0.035;
            self.step_dist += moved;
            if self.step_dist > if fast { 1.3 } else { 0.75 } {
                self.step_dist = 0.0;
                return true;
            }
            false
        } else {
            let mult = if fast { 5.0 } else { 1.0 };
            let look = self.forward();
            self.pos += (look * wish.z + right * wish.x + Vec3::Y * wish.y) * self.speed * mult * dt;
            let ground = forest.terrain.height(self.pos.x, self.pos.z) + 0.5;
            self.pos.y = self.pos.y.max(ground);
            false
        }
    }
}

struct Gpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    view_format: wgpu::TextureFormat,
    renderer: FloraRenderer,
}

struct Audio {
    mix: IslandSoundscape,
    driver: CpalAudioDriver,
    block: Vec<[f32; 2]>,
}

impl Audio {
    fn start() -> Option<Self> {
        if std::env::var_os("FP_NO_AUDIO").is_some() {
            return None;
        }
        let d = CpalAudioDriver::try_start_default_output(48_000);
        let mix = IslandSoundscape::new(d.sample_rate() as f32);
        eprintln!("[flora] audio {:?} at {} Hz", d.backend(), d.sample_rate());
        Some(Self { mix, driver: d, block: Vec::new() })
    }

    fn pump(&mut self) {
        let rb = self.driver.ring_buffer();
        let lead = (0.06 * self.mix.sample_rate()) as usize;
        let queued = rb.available_read();
        if queued >= lead {
            return;
        }
        let n = (lead - queued).min(rb.available_write());
        self.block.resize(n, [0.0; 2]);
        self.mix.render(&mut self.block);
        self.driver.push_frames(&self.block);
    }
}

pub struct Viewer {
    models: Vec<TreeModel>,
    pub forest: Forest,
    pub env: Env,
    pub cam: Camera,
    quality: Quality,
    gpu: Option<Gpu>,
    keys: HashSet<KeyCode>,
    mouse: Vec2,
    grabbed: bool,
    last: Option<Instant>,
    fps: f32,
    title_t: f32,
    auto_season: bool,
    auto_day: bool,
    spot: usize,
    pads: Option<gilrs::Gilrs>,
    audio: Option<Audio>,
    error: Option<String>,
    pending_upload: bool,
}

impl std::fmt::Debug for Viewer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Viewer").field("cam", &self.cam).finish()
    }
}

impl Viewer {
    #[must_use]
    pub fn new(models: Vec<TreeModel>, forest: Forest, env: Env, quality: Quality) -> Self {
        let s = crate::views::spot(&forest, "glade").or_else(|| crate::views::spot(&forest, "floor")).expect("a spot");
        let cam = Camera::new(s.pos, s.yaw, s.pitch);
        Self {
            models,
            forest,
            env,
            cam,
            quality,
            gpu: None,
            keys: HashSet::new(),
            mouse: Vec2::ZERO,
            grabbed: false,
            last: None,
            fps: 60.0,
            title_t: 0.0,
            auto_season: false,
            auto_day: false,
            spot: 0,
            pads: gilrs::Gilrs::new().ok(),
            audio: None,
            error: None,
            pending_upload: false,
        }
    }

    /// Open the window and run until it closes.
    pub fn run(mut self) -> Result<(), String> {
        println!("{HELP}");
        let el = EventLoop::new().map_err(|e| format!("event loop: {e}"))?;
        el.set_control_flow(ControlFlow::Poll);
        el.run_app(&mut self).map_err(|e| format!("event loop: {e}"))?;
        self.error.map_or(Ok(()), Err)
    }

    fn grab(&mut self, on: bool) {
        let Some(g) = &self.gpu else { return };
        if on {
            let ok = g.window.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| g.window.set_cursor_grab(CursorGrabMode::Confined)).is_ok();
            g.window.set_cursor_visible(!ok);
            self.grabbed = ok;
        } else {
            let _ = g.window.set_cursor_grab(CursorGrabMode::None);
            g.window.set_cursor_visible(true);
            self.grabbed = false;
        }
    }

    fn season_name(&self) -> &'static str {
        match ((self.env.season.rem_euclid(1.0) + 0.125) * 4.0) as u32 % 4 {
            0 => "spring",
            1 => "summer",
            2 => "autumn",
            _ => "winter",
        }
    }

    fn key_pressed(&mut self, code: KeyCode) {
        let shift = self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight);
        match code {
            KeyCode::Digit1 => self.env.season = 0.06,
            KeyCode::Digit2 => self.env.season = 0.28,
            KeyCode::Digit3 => self.env.season = 0.56,
            KeyCode::Digit4 => self.env.season = 0.82,
            KeyCode::BracketLeft => self.env.season = (self.env.season - 0.02).rem_euclid(1.0),
            KeyCode::BracketRight => self.env.season = (self.env.season + 0.02).rem_euclid(1.0),
            KeyCode::KeyO => self.auto_season = !self.auto_season,
            KeyCode::KeyL => self.auto_day = !self.auto_day,
            KeyCode::KeyT => self.env.hour = (self.env.hour + if shift { -1.0 } else { 1.0 }).rem_euclid(24.0),
            KeyCode::KeyR => self.cycle_rain(),
            KeyCode::KeyN => self.env.snow_weather = !self.env.snow_weather,
            KeyCode::KeyU => self.years(1.0),
            KeyCode::KeyF => self.toggle_walk(),
            KeyCode::Minus => self.quality.leaf_density = (self.quality.leaf_density * 0.75).max(0.005),
            KeyCode::Equal => self.quality.leaf_density = (self.quality.leaf_density * 1.33).min(1.0),
            KeyCode::KeyV => self.next_spot(),
            KeyCode::KeyH => println!("{HELP}"),
            _ => {}
        }
    }

    fn cycle_rain(&mut self) {
        self.env.rain = if self.env.rain < 0.1 { 0.4 } else if self.env.rain < 0.7 { 1.0 } else { 0.0 };
    }

    fn toggle_walk(&mut self) {
        self.cam.walking = !self.cam.walking;
        if self.cam.walking {
            self.cam.pitch = self.cam.pitch.clamp(-0.6, 0.6);
        }
    }

    fn next_spot(&mut self) {
        self.spot = (self.spot + 1) % crate::views::NAMES.len();
        if let Some(s) = crate::views::spot(&self.forest, crate::views::NAMES[self.spot]) {
            self.cam.pos = s.pos;
            self.cam.yaw = s.yaw;
            self.cam.pitch = s.pitch;
            self.cam.walking = false;
            println!("spot: {}", crate::views::NAMES[self.spot]);
        }
    }

    fn years(&mut self, y: f32) {
        self.forest.step(y, 0.0);
        self.pending_upload = true;
    }

    fn frame(&mut self) {
        let now = Instant::now();
        let dt = self.last.map_or(1.0 / 60.0, |l| (now - l).as_secs_f32()).min(0.1);
        self.last = Some(now);
        self.fps += (1.0 / dt.max(1e-4) - self.fps) * 0.05;

        // ---- input
        let k = |c: KeyCode| self.keys.contains(&c);
        let mut wish = Vec3::new(
            f32::from(u8::from(k(KeyCode::KeyD))) - f32::from(u8::from(k(KeyCode::KeyA))),
            f32::from(u8::from(k(KeyCode::Space))) - f32::from(u8::from(k(KeyCode::KeyC) || k(KeyCode::ControlLeft))),
            f32::from(u8::from(k(KeyCode::KeyW))) - f32::from(u8::from(k(KeyCode::KeyS))),
        );
        let mut fast = k(KeyCode::ShiftLeft) || k(KeyCode::ShiftRight);
        let mut look = self.mouse * 0.0022;
        self.mouse = Vec2::ZERO;
        let mut lapse = k(KeyCode::KeyY);
        let mut pad_presses = Vec::new();
        if let Some(g) = &mut self.pads {
            while let Some(ev) = g.next_event() {
                if let gilrs::EventType::ButtonPressed(b, _) = ev.event {
                    pad_presses.push(b);
                }
            }
            for (_, pad) in g.gamepads() {
                let dz = |v: f32| if v.abs() < 0.15 { 0.0 } else { v };
                wish.x += dz(pad.value(gilrs::Axis::LeftStickX));
                wish.z += dz(pad.value(gilrs::Axis::LeftStickY));
                let rt = pad.button_data(gilrs::Button::RightTrigger2).map_or(0.0, |b| b.value());
                let lt = pad.button_data(gilrs::Button::LeftTrigger2).map_or(0.0, |b| b.value());
                wish.y += rt - lt;
                look += Vec2::new(dz(pad.value(gilrs::Axis::RightStickX)), -dz(pad.value(gilrs::Axis::RightStickY))) * 2.4 * dt;
                fast |= pad.is_pressed(gilrs::Button::LeftThumb);
                lapse |= pad.is_pressed(gilrs::Button::West);
            }
        }
        for b in pad_presses {
            match b {
                gilrs::Button::South => self.toggle_walk(),
                gilrs::Button::North => self.cycle_rain(),
                gilrs::Button::LeftTrigger => self.env.season = (self.env.season - 0.03).rem_euclid(1.0),
                gilrs::Button::RightTrigger => self.env.season = (self.env.season + 0.03).rem_euclid(1.0),
                gilrs::Button::DPadUp => self.env.hour = (self.env.hour + 1.0).rem_euclid(24.0),
                gilrs::Button::DPadDown => self.env.hour = (self.env.hour - 1.0).rem_euclid(24.0),
                gilrs::Button::DPadRight => self.next_spot(),
                gilrs::Button::Start => println!("{HELP}"),
                _ => {}
            }
        }
        self.cam.yaw += look.x;
        self.cam.pitch = (self.cam.pitch - look.y).clamp(-1.5, 1.5);
        let stepped = self.cam.update(wish, fast, dt, &self.forest);

        // ---- world
        if self.auto_season {
            self.env.season = (self.env.season + dt / 360.0).rem_euclid(1.0);
        }
        if self.auto_day {
            self.env.hour = (self.env.hour + dt * 24.0 / 480.0).rem_euclid(24.0);
        }
        self.env.step(dt);
        let years = if lapse { 4.0 * dt } else { 0.0 };
        let falling = self.forest.plants.iter().any(|p| matches!(p.life, Life::Falling(_)));
        if years > 0.0 || falling {
            self.forest.step(years, dt);
            self.pending_upload = true;
        }
        let light = self.env.light();

        // ---- sound
        if let Some(a) = &mut self.audio {
            let c = self.cam.pos;
            a.mix.set_listener(c, self.cam.forward(), Vec3::ZERO);
            let veg = self.forest.terrain.forest_density(c.x, c.z);
            let ground = self.forest.terrain.height(c.x, c.z);
            a.mix.set_ambience(IslandAmbience {
                distance_to_shore_m: 5000.0,
                wave_energy: 0.0,
                rain: light.weather[0].max(light.weather[3] * 0.3),
                wind_mps: light.wind[2] * 3.0 + (c.y - ground).max(0.0) * 0.02,
                daylight: light.daylight * if light.season[3] > 0.5 { 0.3 } else { 1.0 },
                vegetation: (0.3 + veg * 0.7) * (0.4 + 0.6 * light.season[1].max(0.3)),
                underwater_depth_m: 0.0,
                airspeed_mps: 0.0,
                wingsuit: false,
            });
            if stepped {
                let surface = if light.season[3] > 0.35 {
                    StepSurface::Snow
                } else if light.litter > 0.3 && veg > 0.3 {
                    StepSurface::LeafLitter
                } else if veg > 0.5 {
                    StepSurface::Dirt
                } else {
                    StepSurface::Grass
                };
                a.mix.play(IslandSound::Footstep { pos: c - Vec3::Y * 1.6, surface, speed: if fast { 4.5 } else { 1.7 } });
            }
            a.pump();
        }

        // ---- draw
        let season = self.season_name();
        let Some(g) = &mut self.gpu else { return };
        g.renderer.quality = self.quality;
        if self.pending_upload {
            g.renderer.upload_forest(&self.forest);
            self.pending_upload = false;
        }
        let tex = match g.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                g.surface.configure(&g.renderer.device, &g.config);
                return;
            }
            _ => return,
        };
        let target = tex.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(g.view_format), ..Default::default() });
        let above = self.cam.pos.y - self.forest.terrain.height(self.cam.pos.x, self.cam.pos.z);
        let view = View { pos: self.cam.pos, forward: self.cam.forward(), fov_y: 60f32.to_radians(), width: g.config.width, height: g.config.height, above_ground: above };
        g.renderer.render(&view, &light, &target, Show::default());
        g.window.pre_present_notify();
        g.renderer.queue.present(tex);
        self.title_t += dt;
        if self.title_t > 0.4 {
            self.title_t = 0.0;
            let (t, u, logs) = self.forest.counts();
            let rain = if self.env.rain < 0.1 { "dry" } else if self.env.rain < 0.7 { "light rain" } else { "heavy rain" };
            g.window.set_title(&format!(
                "Flora | {:.0} fps | {} {:02}:{:02} {}{} | year {:.0} | {} trees, {} logs, {} understory | {}",
                self.fps,
                season,
                self.env.hour as u32,
                ((self.env.hour.fract()) * 60.0) as u32,
                rain,
                if self.env.snow_weather { ", snow" } else { "" },
                self.forest.year,
                t,
                logs,
                u,
                if self.cam.walking { "walking" } else { "flying" }
            ));
        }
    }
}

impl ApplicationHandler for Viewer {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gpu.is_some() {
            return;
        }
        let attrs = WindowAttributes::default().with_title("Flora").with_inner_size(winit::dpi::PhysicalSize::new(1600, 900));
        let models = std::mem::take(&mut self.models);
        let quality = self.quality;
        let built = (|| -> Result<Gpu, String> {
            let window = Arc::new(el.create_window(attrs).map_err(|e| format!("window: {e}"))?);
            let instance = wgpu::Instance::default();
            let surface = instance.create_surface(window.clone()).map_err(|e| format!("surface: {e}"))?;
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, compatible_surface: Some(&surface), force_fallback_adapter: false, ..Default::default() }))
                .map_err(|e| format!("adapter: {e:?}"))?;
            eprintln!("[flora] adapter: {}", adapter.get_info().name);
            let (device, queue) = FloraRenderer::request_device(&adapter)?;
            let caps = surface.get_capabilities(&adapter);
            use wgpu::TextureFormat as F;
            let (format, view_format) = [F::Bgra8Unorm, F::Rgba8Unorm]
                .iter()
                .find_map(|f| if caps.formats.contains(f) { Some((*f, *f)) } else if caps.formats.contains(&f.add_srgb_suffix()) { Some((f.add_srgb_suffix(), *f)) } else { None })
                .ok_or("no 8-bit surface format")?;
            let size = window.inner_size();
            let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) { wgpu::PresentMode::Mailbox } else { wgpu::PresentMode::Fifo };
            let config = wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format,
                width: size.width.max(1),
                height: size.height.max(1),
                present_mode,
                alpha_mode: caps.alpha_modes[0],
                view_formats: if view_format != format { vec![view_format] } else { vec![] },
                desired_maximum_frame_latency: 2,
                color_space: wgpu::SurfaceColorSpace::Auto,
            };
            surface.configure(&device, &config);
            let renderer = FloraRenderer::new(device, queue, &models, &self.forest, view_format, quality);
            Ok(Gpu { window, surface, config, view_format, renderer })
        })();
        match built {
            Ok(g) => {
                self.gpu = Some(g);
                self.audio = Audio::start();
            }
            Err(e) => {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.grabbed {
                self.mouse += Vec2::new(dx as f32, dy as f32);
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(s) => {
                if let Some(g) = &mut self.gpu {
                    g.config.width = s.width.max(1);
                    g.config.height = s.height.max(1);
                    g.surface.configure(&g.renderer.device, &g.config);
                }
            }
            WindowEvent::Focused(false) => {
                self.keys.clear();
                self.grab(false);
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } if !self.grabbed => self.grab(true),
            WindowEvent::MouseWheel { delta, .. } => {
                let d = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                self.cam.speed = (self.cam.speed * 1.15f32.powf(d)).clamp(1.0, 600.0);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                if event.state == ElementState::Pressed {
                    if code == KeyCode::Escape && !event.repeat {
                        if self.grabbed {
                            self.grab(false);
                        } else {
                            el.exit();
                        }
                        return;
                    }
                    if !event.repeat {
                        self.key_pressed(code);
                    }
                    self.keys.insert(code);
                } else {
                    self.keys.remove(&code);
                }
            }
            WindowEvent::RedrawRequested => self.frame(),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(g) = &self.gpu {
            g.window.request_redraw();
        }
    }
}
