//! Play loop: the winit window ([`run_window`]) and the deterministic headless
//! scripted runner ([`run_script`]). Both drive a [`Game`] on a fixed 120 Hz
//! clock. Mirrors the LiveApp shape of `athenaion_open_world.rs`
//! (foreplay-player): winit 0.30 `ApplicationHandler`, raw mouse motion with
//! a locked cursor, fixed-step accumulator.

use super::{Game, PlayInput};
use crate::render::{PlayTarget, Renderer};
use crate::scene::Scene;
use crate::settings::{GraphicsSettings, SettingsPanel};
use bevy_math::Vec2;
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
#[cfg(not(target_os = "hermit"))]
use winit::application::ApplicationHandler;
#[cfg(not(target_os = "hermit"))]
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
#[cfg(not(target_os = "hermit"))]
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
#[cfg(not(target_os = "hermit"))]
use winit::keyboard::{KeyCode, PhysicalKey};
#[cfg(not(target_os = "hermit"))]
use winit::window::{CursorGrabMode, Window, WindowAttributes, WindowId};

/// Simulation rate (Hz) shared by the window and the scripted runner.
pub const HZ: u32 = 120;
pub const TICK: f64 = 1.0 / HZ as f64;
/// The window never runs more than this many ticks per presented frame
/// (a long hitch slows the game down instead of spiralling).
const MAX_TICKS_PER_FRAME: u32 = 24;

// ------------------------------------------------------------------ input map

/// A key the game reads, independent of the windowing library (winit on the
/// desktop, the SexOS program's own key codes under [`super::host`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Key {
    W, A, S, D, Up, Down, Left, Right,
    /// Left and right modifiers stay separate so releasing one keeps the other held.
    Space, Shift, ShiftRight, Ctrl, CtrlRight, C, E, F, G, B, K, J, X, V, Q, R, O, P, T, Tab,
    /// Number row 1..=9 (dialogue choices, weapon slots).
    Digit(u8),
}

/// A mouse button the game reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mouse {
    Left,
    Right,
}

#[cfg(not(target_os = "hermit"))]
impl Key {
    /// The game key for a winit physical key (`None` = not bound).
    pub fn from_winit(k: KeyCode) -> Option<Self> {
        Some(match k {
            KeyCode::KeyW => Key::W, KeyCode::KeyA => Key::A, KeyCode::KeyS => Key::S, KeyCode::KeyD => Key::D,
            KeyCode::ArrowUp => Key::Up, KeyCode::ArrowDown => Key::Down, KeyCode::ArrowLeft => Key::Left, KeyCode::ArrowRight => Key::Right,
            KeyCode::Space => Key::Space,
            KeyCode::ShiftLeft => Key::Shift,
            KeyCode::ShiftRight => Key::ShiftRight,
            KeyCode::ControlLeft => Key::Ctrl,
            KeyCode::ControlRight => Key::CtrlRight,
            KeyCode::KeyC => Key::C, KeyCode::KeyE => Key::E, KeyCode::KeyF => Key::F, KeyCode::KeyG => Key::G,
            KeyCode::KeyB => Key::B, KeyCode::KeyK => Key::K, KeyCode::KeyJ => Key::J, KeyCode::KeyX => Key::X,
            KeyCode::KeyV => Key::V, KeyCode::KeyQ => Key::Q, KeyCode::KeyR => Key::R, KeyCode::KeyO => Key::O, KeyCode::KeyP => Key::P, KeyCode::KeyT => Key::T, KeyCode::Tab => Key::Tab,
            KeyCode::Digit1 => Key::Digit(1), KeyCode::Digit2 => Key::Digit(2), KeyCode::Digit3 => Key::Digit(3),
            KeyCode::Digit4 => Key::Digit(4), KeyCode::Digit5 => Key::Digit(5), KeyCode::Digit6 => Key::Digit(6),
            KeyCode::Digit7 => Key::Digit(7), KeyCode::Digit8 => Key::Digit(8), KeyCode::Digit9 => Key::Digit(9),
            _ => return None,
        })
    }
}

/// Raw device state between ticks: held keys plus presses latched since the
/// last tick (a tap shorter than a tick still reaches the game once).
#[derive(Debug, Default)]
pub struct InputState {
    held: HashSet<Key>,
    latched: HashSet<Key>,
    lmb: bool,
    rmb: bool,
    lmb_latch: bool,
    rmb_latch: bool,
    mouse: Vec2,
    /// Radians per mouse count.
    pub sensitivity: f32,
    /// The graphics settings; while it is open it takes the arrow keys.
    pub panel: SettingsPanel,
}

impl InputState {
    pub fn new() -> Self {
        Self { sensitivity: 0.0022, ..Default::default() }
    }

    pub fn key(&mut self, k: Key, down: bool) {
        if down && self.panel.key(k) {
            return;
        }
        if down {
            self.held.insert(k);
            self.latched.insert(k);
        } else {
            self.held.remove(&k);
        }
    }

    pub fn button(&mut self, b: Mouse, down: bool) {
        match b {
            Mouse::Left => {
                self.lmb = down;
                self.lmb_latch |= down;
            }
            Mouse::Right => {
                self.rmb = down;
                self.rmb_latch |= down;
            }
        }
    }

    pub fn mouse_motion(&mut self, dx: f64, dy: f64) {
        self.mouse += Vec2::new(dx as f32, dy as f32);
    }

    /// Look motion not taken by a tick yet (radians, as [`PlayInput::look`]).
    pub fn pending_look(&self) -> Vec2 {
        Vec2::new(self.mouse.x, -self.mouse.y) * self.sensitivity
    }

    /// Release everything (focus lost, cursor released).
    pub fn clear(&mut self) {
        self.held.clear();
        self.latched.clear();
        self.lmb = false;
        self.rmb = false;
        self.mouse = Vec2::ZERO;
    }

    /// The input for the next tick; consumes latched presses and mouse motion.
    pub fn take_tick(&mut self) -> PlayInput {
        let on = |k: Key| self.held.contains(&k) || self.latched.contains(&k);
        let axis = |neg: bool, pos: bool| (pos as i32 - neg as i32) as f32;
        let mv = Vec2::new(axis(on(Key::A) || on(Key::Left), on(Key::D) || on(Key::Right)), axis(on(Key::S) || on(Key::Down), on(Key::W) || on(Key::Up)));
        let choice = (1..=9u8).find(|&d| on(Key::Digit(d))).unwrap_or(0);
        let input = PlayInput {
            mv: mv.clamp_length_max(1.0),
            look: self.pending_look(),
            jump: on(Key::Space),
            sprint: on(Key::Shift) || on(Key::ShiftRight),
            crouch: on(Key::Ctrl) || on(Key::CtrlRight) || on(Key::C),
            interact: on(Key::E),
            vehicle: on(Key::F),
            open: on(Key::O),
            wingsuit: on(Key::G),
            surf: on(Key::B),
            skate: on(Key::K),
            jetpack: on(Key::J),
            dodge: on(Key::X),
            toggle_view: on(Key::V),
            fire: self.lmb || self.lmb_latch,
            aim: self.rmb || self.rmb_latch,
            melee: on(Key::Q),
            reload: on(Key::R),
            inventory: on(Key::Tab),
            thoughts: on(Key::T),
            choice,
        };
        self.latched.clear();
        self.lmb_latch = false;
        self.rmb_latch = false;
        self.mouse = Vec2::ZERO;
        input
    }
}

// ------------------------------------------------------------------ dynamic resolution

/// Holds frame time near a budget by stepping the internal render scale in
/// 5 % steps (so the renderer's per-size target cache sees few sizes).
#[derive(Clone, Copy, Debug)]
pub struct DynRes {
    pub scale: f32,
    pub min: f32,
    pub max: f32,
    /// Frame budget (ms).
    pub budget_ms: f32,
    ema_ms: f32,
    frame_ema: f32,
    cooldown: f32,
    /// How much of the GPU's time goes with the pixels, 0 to 1, by what the last steps did.
    pixels: f32,
    /// The scale and the GPU's time before the step that is being watched.
    before: Option<(f32, f32)>,
}

/// Until a step has shown it: half of the time goes with the pixels.
const PIXELS: f32 = 0.5;

impl DynRes {
    pub fn new(budget_ms: f32, min: f32, max: f32) -> Self {
        Self { scale: max, min, max, budget_ms, ema_ms: budget_ms, frame_ema: budget_ms, cooldown: 0.5, pixels: PIXELS, before: None }
    }

    /// Feed one frame's time (ms); returns the scale for the next frame.
    pub fn update(&mut self, frame_ms: f32) -> f32 {
        self.step(frame_ms, frame_ms, self.budget_ms, 0.78)
    }

    /// The same where the GPU's own time is known and the processor does not wait for it: fewer
    /// pixels help only while the GPU is what takes long. It may use up to nine tenths of the
    /// time the frame takes anyway.
    pub fn update_gpu(&mut self, frame_ms: f32, gpu_ms: f32) -> f32 {
        self.frame_ema += (frame_ms - self.frame_ema) * 0.12;
        let was = self.scale;
        // One step up when it should still fit. Corners cost the same at every size, so in a scene
        // full of them the picture gets sharp again long before a fifth of the time is free.
        let more = ((was + 0.05) / was).powi(2) - 1.0;
        let up = 0.97 / (1.0 + self.pixels * more);
        self.step(frame_ms, gpu_ms, self.budget_ms.max(self.frame_ema * 0.85), up);
        if self.cooldown <= 0.0 || self.scale != was {
            if let Some((scale, ms)) = self.before.take() {
                let (size, time) = ((was / scale).powi(2) - 1.0, self.ema_ms / ms - 1.0);
                self.pixels += ((time / size).clamp(0.1, 1.0) - self.pixels) * 0.5;
            }
        }
        if self.scale != was {
            self.before = Some((was, self.ema_ms));
        }
        self.scale
    }

    /// `up`: the part of the budget under which there is room for more pixels.
    fn step(&mut self, frame_ms: f32, ms: f32, budget: f32, up: f32) -> f32 {
        self.ema_ms += (ms - self.ema_ms) * 0.12;
        self.cooldown -= frame_ms / 1000.0;
        if self.cooldown <= 0.0 {
            let s = if self.ema_ms > budget * 1.06 {
                // big misses drop faster
                self.scale - if self.ema_ms > budget * 1.5 { 0.10 } else { 0.05 }
            } else if self.ema_ms < budget * up {
                self.scale + 0.05
            } else {
                self.scale
            };
            let s = ((s * 20.0).round() / 20.0).clamp(self.min, self.max);
            if s != self.scale {
                self.scale = s;
                self.cooldown = 0.6;
            }
        }
        self.scale
    }
}

// ------------------------------------------------------------------ window

/// Window settings for [`run_window`].
#[derive(Clone, Debug)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    /// Dynamic resolution budget in ms (None = fixed `render_scale`).
    pub budget_ms: Option<f32>,
    /// Fixed internal scale, or the upper bound under dynamic resolution.
    pub render_scale: f32,
    /// Lowest dynamic scale.
    pub min_scale: f32,
    /// How the picture starts out, and the file that keeps what the player changes.
    pub graphics: GraphicsSettings,
    pub graphics_file: Option<PathBuf>,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self { title: "Fernbank Island".into(), width: 1600, height: 900, budget_ms: Some(1000.0 / 60.0), render_scale: 1.0, min_scale: 0.5, graphics: GraphicsSettings::default(), graphics_file: None }
    }
}

#[cfg(not(target_os = "hermit"))]
struct Gpu<R = Renderer> {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    /// Non-sRGB view format the grade writes (may differ from `config.format`).
    view_format: wgpu::TextureFormat,
    renderer: R,
}

#[cfg(not(target_os = "hermit"))]
type WindowDevice = (wgpu::Device, wgpu::Queue, wgpu::TextureFormat);

/// Per-launch state shared between the event loop and the cook.
/// Jobs in other windows and offscreen sessions never share this status.
#[derive(Default)]
pub(crate) struct WindowProgress {
    pub(crate) stopped: std::sync::atomic::AtomicBool,
    phase: std::sync::Mutex<&'static str>,
}

impl WindowProgress {
    #[cfg(not(target_os = "hermit"))]
    fn cancel(&self) {
        self.stopped.store(true, std::sync::atomic::Ordering::Release);
    }

    #[cfg(not(target_os = "hermit"))]
    fn cancelled(&self) -> bool {
        self.stopped.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn stage(&self, message: &'static str) {
        *self.phase.lock().unwrap_or_else(|e| e.into_inner()) = message;
    }
}

/// Own both sides of the startup lifetime. On a failed adapter request or
/// early quit, release the waiting cook and join it before returning to the
/// host. Leaving it detached can keep an entire island and device resident.
#[cfg(not(target_os = "hermit"))]
struct WindowCook<T> {
    device: Option<std::sync::mpsc::SyncSender<WindowDevice>>,
    progress: Arc<WindowProgress>,
    worker: Option<std::thread::JoinHandle<T>>,
}

#[cfg(not(target_os = "hermit"))]
impl<T> WindowCook<T> {
    fn start(
        open: impl FnOnce(std::sync::mpsc::Receiver<WindowDevice>, &WindowProgress) -> T + Send + 'static,
    ) -> Result<Self, String>
    where T: Send + 'static {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let progress = Arc::new(WindowProgress::default());
        let flag = progress.clone();
        let worker = std::thread::Builder::new().name("island-start".into()).stack_size(16 << 20)
            .spawn(move || open(rx, &flag)).map_err(|e| format!("game startup: {e}"))?;
        Ok(Self { device: Some(tx), progress, worker: Some(worker) })
    }

    fn is_finished(&self) -> bool {
        self.worker.as_ref().is_none_or(|w| w.is_finished())
    }

    fn join(mut self) -> std::thread::Result<T> {
        self.worker.take().expect("pending startup").join()
    }
}

#[cfg(not(target_os = "hermit"))]
impl<T> Drop for WindowCook<T> {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.progress.cancel();
            drop(self.device.take());
            let _ = worker.join();
        }
    }
}

#[cfg(not(target_os = "hermit"))]
enum Opening<G> {
    Ready(Box<(Renderer, G)>),
    Worker(WindowCook<Result<(Renderer, G), String>>),
}

#[cfg(not(target_os = "hermit"))]
type OpenGame<G> = Box<dyn FnOnce(wgpu::Device, wgpu::Queue, wgpu::TextureFormat) -> Result<Opening<G>, String>>;

#[cfg(target_os = "macos")]
mod launch_macos;

#[cfg(not(target_os = "hermit"))]
struct LiveApp<G: Game> {
    open: Option<OpenGame<G>>,
    opening: Option<Gpu<Opening<G>>>,
    #[cfg(target_os = "macos")]
    launch: Option<launch_macos::Launch>,
    game: Option<G>,
    probe: bool,
    cfg: WindowConfig,
    gpu: Option<Gpu>,
    input: InputState,
    grabbed: bool,
    acc: f64,
    t: f64,
    last: Option<Instant>,
    dynres: DynRes,
    fps_ema: f32,
    title_timer: f32,
    error: Option<String>,
}

/// An unhidden surface can need a retry. Keep the clock, input and poses
/// untouched until there is a drawable for time zero. Subsequent frames
/// still acquire after CPU preparation to keep that work off the GPU wait.
#[cfg(not(target_os = "hermit"))]
fn begin_redraw<T>(last: &mut Option<Instant>, now: Instant, acquire: impl FnOnce() -> Option<T>) -> Option<(f64, Option<T>)> {
    let first = if last.is_none() { Some(acquire()?) } else { None };
    let dt = last.replace(now).map(|l| now.duration_since(l).as_secs_f64()).unwrap_or(0.0).min(0.25);
    Some((dt, first))
}

/// Metal can decline the first drawable while the window is obscured.
/// Bound retries even if a platform silently skips a redraw request.
#[cfg(not(target_os = "hermit"))]
fn first_request_deadline(flow: ControlFlow, now: Instant) -> Option<Instant> {
    if matches!(flow, ControlFlow::WaitUntil(next) if next > now) {
        return None;
    }
    Some(now + std::time::Duration::from_millis(50))
}

#[cfg(not(target_os = "hermit"))]
impl<G: Game> LiveApp<G> {
    fn grab(&mut self, on: bool) {
        let Some(g) = &self.gpu else { return };
        if on {
            // A background launch may finish after the user changed apps.
            // Never lock a cursor outside the focused game or during a probe.
            if self.probe || !g.window.has_focus() { return; }
            let ok = g.window.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| g.window.set_cursor_grab(CursorGrabMode::Confined)).is_ok();
            g.window.set_cursor_visible(!ok);
            self.grabbed = ok;
        } else {
            let _ = g.window.set_cursor_grab(CursorGrabMode::None);
            g.window.set_cursor_visible(true);
            self.grabbed = false;
            self.input.clear();
        }
    }

    fn redraw(&mut self, el: &ActiveEventLoop) {
        let Some(game) = &mut self.game else { return };
        let Some(g) = &mut self.gpu else { return };
        let acquire = || match g.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => Some(t),
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                g.surface.configure(&g.renderer.device, &g.config);
                None
            }
            _ => None,
        };
        let Some((frame_dt, first)) = begin_redraw(&mut self.last, Instant::now(), &acquire) else { return };
        if first.is_some() {
            el.set_control_flow(ControlFlow::Poll);
        }
        self.acc += frame_dt;
        let mut ticks = 0;
        while self.acc >= TICK && ticks < MAX_TICKS_PER_FRAME {
            let input = self.input.take_tick();
            self.t += TICK;
            game.step_120hz(&input, self.t as f32);
            self.acc -= TICK;
            ticks += 1;
        }
        if ticks == MAX_TICKS_PER_FRAME {
            self.acc = self.acc.min(TICK);
        }
        let alpha = (self.acc / TICK) as f32;
        let ms = frame_dt as f32 * 1000.0;
        if ms > 0.0 {
            self.fps_ema += (1000.0 / ms - self.fps_ema) * 0.1;
        }
        let scale = match self.cfg.budget_ms {
            Some(_) if ms > 0.0 => self.dynres.update(ms),
            Some(_) => self.dynres.scale,
            None => self.cfg.render_scale,
        };
        game.frame_stats(self.fps_ema, ms, scale);
        let mut frame = game.frame(alpha, self.t as f32);
        self.input.panel.draw(&mut frame);
        let Some(tex) = first.or_else(acquire) else { return };
        let view = tex.texture.create_view(&wgpu::TextureViewDescriptor { format: Some(g.view_format), ..Default::default() });
        g.renderer.set_graphics(self.input.panel.settings);
        let mut overlays = game.overlays();
        g.renderer.render_play(&frame, &mut overlays, &PlayTarget { view: &view, format: g.view_format, width: g.config.width, height: g.config.height, render_scale: scale });
        g.window.pre_present_notify();
        g.renderer.queue.present(tex);
        // Optional native startup benchmark. Do not capture the pointer or
        // include steady-state frames, and synchronize only for this probe.
        if self.probe {
            match g.renderer.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }) {
                Ok(_) => eprintln!("{}", serde_json::json!({
                    "schema": "foreplay.island.first-frame/1", "kind": "present",
                    "width": g.config.width, "height": g.config.height,
                    "scale": scale, "triangles": g.renderer.last_tris,
                })),
                Err(e) => self.error = Some(format!("first frame completion: {e:?}")),
            }
            el.exit();
            return;
        }
        self.title_timer += frame_dt as f32;
        if self.title_timer > 0.5 {
            self.title_timer = 0.0;
            g.window.set_title(&format!("{}  |  {:.0} fps  |  {:.0}% res", self.cfg.title, self.fps_ema, scale * 100.0));
        }
    }
}

#[cfg(not(target_os = "hermit"))]
impl<G: Game> ApplicationHandler for LiveApp<G> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.gpu.is_some() || self.opening.is_some() {
            return;
        }
        // The surface chooses the real adapter. Do not expose a blank
        // drawable or capture input while the scene is being prepared.
        let attrs = WindowAttributes::default().with_visible(false).with_title(self.cfg.title.clone()).with_inner_size(winit::dpi::PhysicalSize::new(self.cfg.width, self.cfg.height));
        let built = (|| -> Result<Gpu<Opening<G>>, String> {
            let window = Arc::new(el.create_window(attrs).map_err(|e| format!("window: {e}"))?);
            let instance = wgpu::Instance::default();
            let surface = instance.create_surface(window.clone()).map_err(|e| format!("surface: {e}"))?;
            let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .map_err(|e| format!("adapter: {e:?}"))?;
            eprintln!("[play] adapter: {:?}", adapter.get_info().name);
            let (device, queue) = Renderer::request_device(&adapter)?;
            let caps = surface.get_capabilities(&adapter);
            let (format, view_format) = pick_surface_format(&caps.formats).ok_or("surface has no formats")?;
            let size = window.inner_size();
            // display-rate pacing: Mailbox when offered, else vsync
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
            let open = self.open.take().ok_or("the game was already opened")?;
            let renderer = open(device, queue, view_format)?;
            Ok(Gpu { window, surface, config, view_format, renderer })
        })();
        match built {
            Ok(g) => self.opening = Some(g),
            Err(e) => {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event {
            if self.grabbed {
                self.input.mouse_motion(dx, dy);
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        // The auxiliary launch window can send resize/focus/close events
        // after the game window has taken over. Never route them to play.
        if self.gpu.as_ref().is_some_and(|g| g.window.id() != id) {
            return;
        }
        if self.gpu.is_none() && !matches!(event, WindowEvent::CloseRequested) {
            return;
        }
        match event {
            WindowEvent::CloseRequested => {
                if let Some(g) = &self.opening && let Opening::Worker(job) = &g.renderer {
                    // Keep processing window events until the current batch
                    // has stopped. Joining here can stall the native UI.
                    job.progress.cancel();
                    return;
                }
                el.exit();
            }
            WindowEvent::Occluded(false) if self.last.is_none() => {
                el.set_control_flow(ControlFlow::Poll);
            }
            WindowEvent::Resized(s) => {
                if let Some(g) = &mut self.gpu {
                    g.config.width = s.width.max(1);
                    g.config.height = s.height.max(1);
                    g.surface.configure(&g.renderer.device, &g.config);
                }
            }
            WindowEvent::Focused(false) => self.grab(false),
            WindowEvent::MouseInput { state, button, .. } => {
                if !self.grabbed {
                    if state == ElementState::Pressed && button == MouseButton::Left {
                        self.input.panel.open = false;
                        self.grab(true);
                    }
                    return;
                }
                let b = match button {
                    MouseButton::Left => Mouse::Left,
                    MouseButton::Right => Mouse::Right,
                    _ => return,
                };
                self.input.button(b, state == ElementState::Pressed);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let down = event.state == ElementState::Pressed;
                if code == KeyCode::Escape {
                    if down && !event.repeat {
                        if self.grabbed {
                            self.grab(false);
                            self.input.panel.open = true;
                        } else {
                            el.exit();
                        }
                    }
                    return;
                }
                if !event.repeat {
                    if let Some(k) = Key::from_winit(code) {
                        self.input.key(k, down);
                    }
                }
            }
            WindowEvent::RedrawRequested => self.redraw(el),
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if el.exiting() { return; }
        if let Some(g) = &self.opening {
            if let Opening::Worker(job) = &g.renderer && !job.is_finished() {
                #[cfg(target_os = "macos")]
                if let Some(launch) = &mut self.launch {
                    launch.update(el, &self.cfg.title, &job.progress);
                }
                // Keep the native event loop responsive. No frame ticks or
                // busy polling while the worker is cooking the full scene.
                el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + std::time::Duration::from_millis(20)));
                return;
            }
            let Gpu { window, surface, mut config, view_format, renderer } = self.opening.take().expect("pending surface");
            let result = match renderer {
                Opening::Ready(pair) => Ok(*pair),
                Opening::Worker(job) if job.progress.cancelled() => {
                    // The close request wins even if preparation completed
                    // between the click and this poll. Never open the game.
                    drop(job.join());
                    el.exit();
                    return;
                }
                Opening::Worker(job) => job.join().unwrap_or_else(|_| Err("game startup worker failed".into())),
            };
            let (mut renderer, game) = match result {
                Ok(pair) => pair,
                Err(e) => {
                    self.error = Some(e);
                    el.exit();
                    return;
                }
            };
            // A display or scale change during the cook may have resized the window.
            let size = window.inner_size();
            if (config.width, config.height) != (size.width.max(1), size.height.max(1)) {
                config.width = size.width.max(1);
                config.height = size.height.max(1);
                surface.configure(&renderer.device, &config);
            }
            renderer.live_ocean = true;
            self.game = Some(game);
            window.set_visible(true);
            self.gpu = Some(Gpu { window, surface, config, view_format, renderer });
            // A minimized game may have to wait indefinitely for a drawable.
            // Release both the launch window and its activity on handoff.
            #[cfg(target_os = "macos")]
            drop(self.launch.take());
            if !self.probe { self.grab(true); }
            self.last = None;
            el.set_control_flow(ControlFlow::Poll);
        }
        if let Some(g) = &self.gpu {
            if self.last.is_none() {
                let Some(next) = first_request_deadline(el.control_flow(), Instant::now()) else { return };
                el.set_control_flow(ControlFlow::WaitUntil(next));
            }
            g.window.request_redraw();
        }
    }
}

/// Surface format to configure and the non-sRGB view format the grade writes
/// into (the grade encodes sRGB itself). Prefers 8-bit BGRA/RGBA.
pub fn pick_surface_format(formats: &[wgpu::TextureFormat]) -> Option<(wgpu::TextureFormat, wgpu::TextureFormat)> {
    use wgpu::TextureFormat as F;
    for want in [F::Bgra8Unorm, F::Rgba8Unorm] {
        if formats.contains(&want) {
            return Some((want, want));
        }
        if formats.contains(&want.add_srgb_suffix()) {
            return Some((want.add_srgb_suffix(), want));
        }
    }
    let f = *formats.first()?;
    Some((f, f.remove_srgb_suffix()))
}

/// There is no window of our own on SexOS: a host shows the pictures ([`super::host::HostSession`]).
///
/// # Errors
/// Always.
#[cfg(target_os = "hermit")]
pub fn run_window<G: Game + 'static>(_scene: Arc<Scene>, _game: G, _cfg: WindowConfig) -> Result<(), String> {
    Err("on SexOS a host shows the game (play::host::HostSession)".into())
}

#[cfg(not(target_os = "hermit"))]
/// Open the play window and run `game` until the window closes or Esc is
/// pressed twice (first Esc releases the cursor and shows the graphics
/// settings, a click plays on).
pub fn run_window<G: Game + 'static>(scene: Arc<Scene>, game: G, cfg: WindowConfig) -> Result<(), String> {
    crate::gpu_skin::enable_from_env();
    let settings = cfg.graphics;
    let el = EventLoop::new().map_err(|e| format!("event loop: {e}"))?;
    open_window(el, cfg, move |device, queue, _| {
        let renderer = Renderer::try_with_device(device, queue, &scene, settings)?;
        let mut game = game;
        renderer.prepare_overlays(&mut game.overlays());
        Ok(Opening::Ready(Box::new((renderer, game))))
    })
}

/// The game grows its layout in parallel with native adapter selection.
/// Surface creation, presentation and input stay on the event loop.
#[cfg(not(target_os = "hermit"))]
pub(crate) fn run_window_with<G: Game + Send + 'static>(
    cfg: WindowConfig,
    open: impl FnOnce(std::sync::mpsc::Receiver<WindowDevice>, &WindowProgress) -> Result<(Renderer, G), String> + Send + 'static,
) -> Result<(), String> {
    crate::gpu_skin::enable_from_env();
    let el = EventLoop::new().map_err(|e| format!("event loop: {e}"))?;
    let mut job = WindowCook::start(open)?;
    open_window(el, cfg, move |device, queue, view| {
        job.device.take().expect("first surface").send((device, queue, view))
            .map_err(|_| "game stopped during adapter selection")?;
        Ok(Opening::Worker(job))
    })
}

#[cfg(not(target_os = "hermit"))]
fn open_window<G: Game + 'static>(
    el: EventLoop<()>,
    cfg: WindowConfig,
    open: impl FnOnce(wgpu::Device, wgpu::Queue, wgpu::TextureFormat) -> Result<Opening<G>, String> + 'static,
) -> Result<(), String> {
    el.set_control_flow(ControlFlow::Poll);
    let dynres = DynRes::new(cfg.budget_ms.unwrap_or(16.7), cfg.min_scale, cfg.render_scale);
    let mut input = InputState::new();
    input.panel = SettingsPanel::new(cfg.graphics, cfg.graphics_file.clone());
    let probe = std::env::var("FP_STARTUP_PROBE").is_ok_and(|s| s == "1");
    let mut app = LiveApp {
        open: Some(Box::new(open)), opening: None, game: None,
        #[cfg(target_os = "macos")]
        launch: Some(launch_macos::Launch::begin()),
        probe, cfg, gpu: None, input, grabbed: false, acc: 0.0, t: 0.0,
        last: None, dynres, fps_ema: 60.0, title_timer: 0.0, error: None,
    };
    el.run_app(&mut app).map_err(|e| format!("event loop: {e}"))?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

// ------------------------------------------------------------------ scripted play

/// A button in a script: `true` presses for [`DEFAULT_PRESS`] seconds, a
/// number presses for that many seconds, `false` releases.
#[derive(Clone, Copy, Debug)]
pub enum Press {
    Flag(bool),
    Secs(f32),
}

// by hand: an untagged enum cannot read numbers once any crate of the build turns on serde_json's
// `arbitrary_precision`, as Polymour does
impl<'de> Deserialize<'de> for Press {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        match (v.as_bool(), v.as_f64()) {
            (Some(b), _) => Ok(Self::Flag(b)),
            (_, Some(s)) => Ok(Self::Secs(s as f32)),
            _ => Err(serde::de::Error::custom("a press is true, false or a number of seconds")),
        }
    }
}

/// How long `"jump": true` (and other momentary buttons) stays held.
pub const DEFAULT_PRESS: f32 = 0.1;

/// One timeline entry. Fields left out keep their previous value.
/// Held state: `mv`, `look_rate`, `sprint`, `crouch`, `fire`, `aim`.
/// Momentary: `jump`, `interact`, `vehicle`, `open`, `wingsuit`, `surf`, `skate`, `jetpack`, `dodge`, `view`,
/// `melee`, `reload`, `inventory`, `choice` (pressed for `DEFAULT_PRESS` or
/// the given seconds). `look` adds a one-tick delta (rad); `shot` saves a PNG
/// once every tick up to `t` has run.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptEvent {
    pub t: f32,
    pub mv: Option<[f32; 2]>,
    pub look: Option<[f32; 2]>,
    pub look_rate: Option<[f32; 2]>,
    pub sprint: Option<bool>,
    pub crouch: Option<bool>,
    pub fire: Option<bool>,
    pub aim: Option<bool>,
    pub jump: Option<Press>,
    pub interact: Option<Press>,
    pub vehicle: Option<Press>,
    pub open: Option<Press>,
    pub wingsuit: Option<Press>,
    pub surf: Option<Press>,
    pub skate: Option<Press>,
    pub jetpack: Option<Press>,
    pub dodge: Option<Press>,
    #[serde(alias = "toggle_view")]
    pub view: Option<Press>,
    pub melee: Option<Press>,
    pub reload: Option<Press>,
    pub inventory: Option<Press>,
    pub choice: Option<u8>,
    /// Graphics from here on, for example `falls=clumps,floor=full`.
    pub graphics: Option<String>,
    /// Show or hide the graphics settings.
    pub panel: Option<bool>,
    /// Show or hide the player's numbers and hints.
    pub hud: Option<bool>,
    /// The clock goes on to this hour at once.
    pub hour: Option<f32>,
    /// Whom the camera watches from here on, in the words of `FP_WATCH_LIFE`; nobody when empty.
    pub watch: Option<String>,
    pub shot: Option<String>,
    /// Move the bodies 60 times a second between the shots too, as on a
    /// screen: what happens to the feet then happens in a scripted run.
    pub live: Option<bool>,
}

/// A parsed, time-sorted timeline.
#[derive(Clone, Debug)]
pub struct PlayScript {
    pub events: Vec<ScriptEvent>,
}

impl PlayScript {
    pub fn parse(json: &str) -> Result<Self, String> {
        let mut events: Vec<ScriptEvent> = serde_json::from_str(json).map_err(|e| format!("play script: {e}"))?;
        if let Some(e) = events.iter().find(|e| !e.t.is_finite() || e.t < 0.0) {
            return Err(format!("play script: bad time {}", e.t));
        }
        for g in events.iter().filter_map(|e| e.graphics.as_ref()) {
            GraphicsSettings::default().set(g).map_err(|e| format!("play script: {e}"))?;
        }
        events.sort_by(|a, b| a.t.total_cmp(&b.t));
        Ok(Self { events })
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        Self::parse(&std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?)
    }

    /// Ticks to run: through the last event.
    pub fn ticks(&self) -> u64 {
        self.events.last().map(|e| tick_at(e.t)).unwrap_or(0)
    }
}

/// Index of the last tick that ends at or before `t` (tick n spans ((n-1)/120, n/120]).
fn tick_at(t: f32) -> u64 {
    ((t as f64) * HZ as f64 + 1e-3).floor() as u64
}

/// Turns a [`PlayScript`] into per-tick [`PlayInput`]s (pure, deterministic).
#[derive(Debug)]
pub struct ScriptPlayer {
    events: Vec<ScriptEvent>,
    next: usize,
    held: PlayInput,
    look_rate: Vec2,
    /// Momentary buttons: release tick (exclusive) per button.
    until: [u64; 14],
}

impl ScriptPlayer {
    pub fn new(script: &PlayScript) -> Self {
        Self { events: script.events.clone(), next: 0, held: PlayInput::default(), look_rate: Vec2::ZERO, until: [0; 14] }
    }

    /// Input for tick `n` (1-based; the tick that runs from (n-1)/120 to n/120).
    /// Events with `t <= (n-1)/120` have taken effect. Returns the shots that
    /// are due once this tick has run.
    pub fn tick(&mut self, n: u64) -> (PlayInput, Vec<String>) {
        let mut look = Vec2::ZERO;
        while self.next < self.events.len() && tick_at(self.events[self.next].t) < n {
            let e = self.events[self.next].clone();
            self.next += 1;
            let start = tick_at(e.t) + 1;
            if let Some(m) = e.mv {
                self.held.mv = Vec2::from(m).clamp_length_max(1.0);
            }
            if let Some(l) = e.look {
                look += Vec2::from(l);
            }
            if let Some(r) = e.look_rate {
                self.look_rate = Vec2::from(r);
            }
            if let Some(v) = e.sprint {
                self.held.sprint = v;
            }
            if let Some(v) = e.crouch {
                self.held.crouch = v;
            }
            if let Some(v) = e.fire {
                self.held.fire = v;
            }
            if let Some(v) = e.aim {
                self.held.aim = v;
            }
            let presses = [e.jump, e.interact, e.vehicle, e.wingsuit, e.surf, e.view, e.melee, e.reload, e.inventory, e.choice.map(|c| Press::Flag(c > 0)), e.skate, e.jetpack, e.dodge, e.open];
            for (k, p) in presses.iter().enumerate() {
                if let Some(p) = p {
                    let secs = match *p {
                        Press::Flag(true) => DEFAULT_PRESS,
                        Press::Flag(false) => 0.0,
                        Press::Secs(s) => s.max(0.0),
                    };
                    self.until[k] = start + ((secs as f64 * HZ as f64).round() as u64).max(if secs > 0.0 { 1 } else { 0 });
                }
            }
            if let Some(c) = e.choice {
                self.held.choice = c;
            }
        }
        let on = |k: usize| n < self.until[k];
        let mut input = self.held;
        input.look = look + self.look_rate / HZ as f32;
        input.jump = on(0);
        input.interact = on(1);
        input.vehicle = on(2);
        input.wingsuit = on(3);
        input.surf = on(4);
        input.toggle_view = on(5);
        input.melee = on(6);
        input.reload = on(7);
        input.inventory = on(8);
        input.choice = if on(9) { self.held.choice } else { 0 };
        input.skate = on(10);
        input.jetpack = on(11);
        input.dodge = on(12);
        input.open = on(13);
        let shots = self.events.iter().filter(|e| e.shot.is_some() && tick_at(e.t) == n).filter_map(|e| e.shot.clone()).collect();
        (input, shots)
    }
}

/// One saved shot of a scripted run.
#[derive(Clone, Debug)]
pub struct ShotReport {
    pub name: String,
    pub path: PathBuf,
    pub t: f32,
    /// Wall time to build, render and read back the frame (ms).
    pub frame_ms: f32,
}

/// Run `game` headless through `script` at 120 Hz and save a PNG at every
/// `shot` (`dir/<name>.png`, `width` x `height`, internal `render_scale`).
/// Deterministic: shots render with alpha 0 at whole ticks, and the ocean is
/// re-warmed for each shot's time (`Renderer::live_ocean = false`).
/// A shot at t = 0 renders the initial state, or the hour its event names.
pub fn run_script(renderer: &mut Renderer, game: &mut dyn Game, script: &PlayScript, dir: &Path, width: u32, height: u32, render_scale: f32) -> Result<Vec<ShotReport>, String> {
    crate::gpu_skin::enable_from_env();
    renderer.prepare_overlays(&mut game.overlays());
    run_prepared_script(renderer, game, script, dir, width, height, render_scale)
}

/// IslandStart has already selected skinning and prepared these exact passes
/// during the static upload. Other games use run_script to prepare them here.
pub(crate) fn run_prepared_script(renderer: &mut Renderer, game: &mut dyn Game, script: &PlayScript, dir: &Path, width: u32, height: u32, render_scale: f32) -> Result<Vec<ShotReport>, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    renderer.live_ocean = false;
    let mut player = ScriptPlayer::new(script);
    let mut out = Vec::new();
    let mut panel = SettingsPanel::new(renderer.graphics(), None);
    let numbers = |t: f32| script.events.iter().take_while(|e| tick_at(e.t) <= tick_at(t)).filter_map(|e| e.hud).last().unwrap_or(true);
    let mut shoot = |renderer: &mut Renderer, game: &mut dyn Game, panel: &SettingsPanel, name: &str, t: f32| -> Result<(), String> {
        let t0 = Instant::now();
        let mut frame = game.frame(0.0, t);
        if !numbers(t) {
            frame.hud.clear();
            frame.rects.clear();
            frame.marks.clear();
        }
        panel.draw(&mut frame);
        renderer.set_graphics(panel.settings);
        let mut overlays = game.overlays();
        let img = renderer.render_play_image(&frame, &mut overlays, width, height, render_scale);
        let ms = t0.elapsed().as_secs_f32() * 1000.0;
        let safe: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        let path = dir.join(format!("{safe}.png"));
        img.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!("[play] shot {} t={t:.3}s {:.0} ms", path.display(), ms);
        if let Some(s) = game.tells() {
            eprintln!("[play] {safe} {s}");
        }
        if let Some(g) = &renderer.last_gpu_times {
            let [m, sh, ne] = renderer.last_tris;
            eprintln!("[play] gpu {g} tris main={m} shadow={sh} near={ne}");
        }
        eprintln!("{}", serde_json::json!({
            "schema": "foreplay.player.shot/1", "name": name, "t": t,
            "graphics": renderer.graphics(), "frame_ms": ms, "triangles": renderer.last_tris,
        }));
        out.push(ShotReport { name: name.to_string(), path, t, frame_ms: ms });
        Ok(())
    };
    let settings = |game: &mut dyn Game, panel: &mut SettingsPanel, e: &ScriptEvent| {
        if let Some(h) = e.hour {
            game.goes_on_to(h);
        }
        if let Some(w) = &e.watch {
            game.watches(w);
        }
        if let Some(g) = &e.graphics {
            panel.settings.set(g)?;
        }
        panel.open = e.panel.unwrap_or(panel.open);
        Ok::<_, String>(())
    };
    for e in script.events.iter().filter(|e| tick_at(e.t) == 0) {
        settings(game, &mut panel, e)?;
        if e.hour.is_some() {
            game.step_120hz(&PlayInput::default(), 0.0);
        }
        if let Some(s) = &e.shot {
            shoot(renderer, game, &panel, s, 0.0)?;
        }
    }
    let mut live = script.events.iter().filter(|e| tick_at(e.t) == 0).filter_map(|e| e.live).last().unwrap_or(false);
    for n in 1..=script.ticks() {
        let (input, shots) = player.tick(n);
        let t = (n as f64 * TICK) as f32;
        // The hour first, so that a picture of the same event shows it.
        for e in script.events.iter().filter(|e| tick_at(e.t) == n) {
            settings(game, &mut panel, e)?;
        }
        game.step_120hz(&input, t);
        live = script.events.iter().filter(|e| tick_at(e.t) == n).filter_map(|e| e.live).last().unwrap_or(live);
        if live && shots.is_empty() && n % 2 == 0 {
            game.frame(0.0, t);
        }
        for s in shots {
            shoot(renderer, game, &panel, &s, t)?;
        }
    }
    Ok(out)
}

/// Frame-time benchmark of the live path: `frames` consecutive play frames
/// (live ocean on, the game stepped 1/60 s with no input between frames),
/// each rendered and read back so the GPU work is included. Returns
/// (total ms, CPU encode+submit ms) per frame.
pub fn bench(renderer: &mut Renderer, game: &mut dyn Game, t0: f32, frames: u32, width: u32, height: u32, render_scale: f32) -> Vec<(f32, f32)> {
    renderer.live_ocean = true;
    let mut t = t0;
    let mut out = Vec::new();
    for _ in 0..frames {
        for _ in 0..2 {
            t += TICK as f32;
            game.step_120hz(&PlayInput::default(), t);
        }
        let s = Instant::now();
        let frame = game.frame(0.0, t);
        let mut overlays = game.overlays();
        let _ = renderer.render_play_image(&frame, &mut overlays, width, height, render_scale);
        out.push((s.elapsed().as_secs_f32() * 1000.0, renderer.last_play_stats.cpu_ms));
        if let Some(g) = &renderer.last_gpu_times {
            eprintln!("[bench] gpu {g}");
        }
    }
    renderer.live_ocean = false;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(target_os = "hermit"))]
    #[test]
    fn first_drawable_retries_at_time_zero_then_acquires_late() {
        use std::time::Duration;
        let mut last = None;
        let start = Instant::now();
        let ready = start + Duration::from_secs(1);
        let mut surfaces = [None, None, Some(1), Some(2)].into_iter();
        let mut acquire = || surfaces.next().expect("one drawable per redraw");
        for now in [start, start + Duration::from_millis(500)] {
            assert!(begin_redraw(&mut last, now, &mut acquire).is_none());
            assert_eq!(last, None);
        }
        let (dt, first) = begin_redraw(&mut last, ready, &mut acquire).unwrap();
        assert_eq!((dt, first.or_else(&mut acquire)), (0.0, Some(1)));
        assert_eq!(last, Some(ready));
        let (dt, next) = begin_redraw(&mut last, ready + Duration::from_millis(10), &mut acquire).unwrap();
        assert_eq!((dt, next), (0.01, None));
        assert_eq!(next.or_else(acquire), Some(2));
    }

    #[cfg(not(target_os = "hermit"))]
    #[test]
    fn first_drawable_retries_wait_until_due_but_wake_on_exposure() {
        let now = Instant::now();
        let next = first_request_deadline(ControlFlow::Poll, now).unwrap();
        let waiting = ControlFlow::WaitUntil(next);
        assert!(next > now);
        assert!(first_request_deadline(waiting, now).is_none());
        assert!(first_request_deadline(waiting, next).is_some());
        // Occluded(false) resets the event loop to Poll.
        assert!(first_request_deadline(ControlFlow::Poll, now).is_some());
    }

    #[cfg(not(target_os = "hermit"))]
    #[test]
    fn close_request_survives_a_late_stage_change() {
        let (tx, rx) = std::sync::mpsc::channel();
        let job = WindowCook::start(move |_, progress| {
            rx.recv().unwrap();
            progress.stage("Finishing graphics");
            progress.cancelled()
        }).unwrap();
        job.progress.cancel();
        tx.send(()).unwrap();
        assert!(job.join().unwrap());
    }

    #[cfg(not(target_os = "hermit"))]
    #[test]
    fn launch_progress_is_local_and_finishing_does_not_cancel() {
        let (tx, rx) = std::sync::mpsc::channel();
        let job = WindowCook::start(move |_, progress| {
            progress.stage("Building the island");
            tx.send(()).unwrap();
        }).unwrap();
        let state = job.progress.clone();
        rx.recv().unwrap();
        let other = WindowProgress::default();
        other.stage("Finishing graphics");
        assert_eq!(*state.phase.lock().unwrap(), "Building the island");
        job.join().unwrap();
        assert!(!state.stopped.load(std::sync::atomic::Ordering::Acquire));
    }

    #[cfg(not(target_os = "hermit"))]
    #[test]
    fn closing_during_adapter_selection_stops_and_joins_the_cook() {
        let (tx, rx) = std::sync::mpsc::channel();
        let job = WindowCook::start(move |device, progress| {
            assert!(device.recv().is_err());
            tx.send(progress.stopped.load(std::sync::atomic::Ordering::Acquire)).unwrap();
        }).unwrap();
        drop(job);
        // try_recv also verifies that returning to the host waits for cleanup.
        assert_eq!(rx.try_recv(), Ok(true));
    }

    #[test]
    fn script_parses_and_sorts() {
        let s = PlayScript::parse(r#"[{"t":2.5,"jump":true},{"t":0.0,"mv":[0,1],"sprint":true},{"t":4,"shot":"end"}]"#).unwrap();
        assert_eq!(s.events[0].t, 0.0);
        assert_eq!(s.ticks(), 480);
        assert!(PlayScript::parse(r#"[{"t":1,"bogus":1}]"#).is_err());
        assert!(PlayScript::parse(r#"[{"t":-1}]"#).is_err());
    }

    #[test]
    fn script_holds_and_pulses() {
        let s = PlayScript::parse(r#"[{"t":0,"mv":[0,1],"sprint":true},{"t":1.0,"jump":true,"shot":"a"},{"t":1.5,"sprint":false,"view":0.5,"look":[0.2,0]},{"t":2,"shot":"b"}]"#).unwrap();
        let mut p = ScriptPlayer::new(&s);
        let mut jumps = Vec::new();
        let mut shots = Vec::new();
        let mut views = 0;
        let mut look = 0.0;
        for n in 1..=s.ticks() {
            let (i, sh) = p.tick(n);
            assert_eq!(i.mv, Vec2::new(0.0, 1.0));
            assert_eq!(i.sprint, n <= 180, "tick {n}");
            if i.jump {
                jumps.push(n);
            }
            views += i.toggle_view as u32;
            look += i.look.x;
            for x in sh {
                shots.push((x, n));
            }
        }
        // jump at t = 1.0 holds ticks 121..=132 (0.1 s)
        assert_eq!(jumps.first(), Some(&121));
        assert_eq!(jumps.len(), 12);
        assert_eq!(views, 60);
        assert!((look - 0.2).abs() < 1e-6);
        assert_eq!(shots, vec![("a".to_string(), 120), ("b".to_string(), 240)]);
    }

    #[test]
    fn input_state_latches_taps() {
        let mut s = InputState::new();
        s.key(Key::Space, true);
        s.key(Key::Space, false);
        s.key(Key::W, true);
        s.mouse_motion(10.0, -5.0);
        let a = s.take_tick();
        assert!(a.jump && a.mv.y == 1.0);
        assert!(a.look.x > 0.0 && a.look.y > 0.0);
        let b = s.take_tick();
        assert!(!b.jump && b.mv.y == 1.0 && b.look == Vec2::ZERO);
        // both Shifts held, one released: still sprinting
        s.key(Key::Shift, true);
        s.key(Key::ShiftRight, true);
        s.key(Key::Shift, false);
        assert!(s.take_tick().sprint);
    }

    #[test]
    fn dynres_steps_down_and_up() {
        let mut d = DynRes::new(16.7, 0.5, 1.0);
        for _ in 0..200 {
            d.update(40.0);
        }
        assert_eq!(d.scale, 0.5);
        // 5 ms frames: one 5 % step per 0.6 s cooldown, 10 steps back up
        for _ in 0..2000 {
            d.update(5.0);
        }
        assert_eq!(d.scale, 1.0);
    }

    /// Pixels cost the GPU 14 ms at full size and the rest of its work 6 ms; the frame takes as
    /// long as the slower of the two.
    #[test]
    fn dynres_leaves_the_pixels_when_the_processor_is_slow() {
        let settle = |cpu: f32| {
            let mut d = DynRes::new(16.7, 0.5, 1.0);
            let (mut turns, mut seen) = (0, 0.0);
            for i in 0..3000 {
                let gpu = 6.0 + 28.0 * d.scale * d.scale;
                let was = d.scale;
                d.update_gpu(cpu.max(gpu), gpu);
                if i > 2000 {
                    turns += u32::from(d.scale != was);
                    seen = cpu.max(gpu);
                }
            }
            (d.scale, seen, turns)
        };
        // 34 ms at full size fit into a frame of 40, not into one of 30
        assert_eq!(settle(40.0), (1.0, 40.0, 0));
        let (scale, ms, turns) = settle(30.0);
        assert!((0.7..0.95).contains(&scale) && ms == 30.0 && turns == 0, "{scale} {ms} {turns}");
        // with a fast processor it keeps the budget
        let (scale, ms, turns) = settle(5.0);
        assert!((0.5..0.7).contains(&scale) && ms < 17.8 && turns == 0, "{scale} {ms} {turns}");
    }

    /// Most of the time goes into corners, not pixels. After a slow stretch (loading) the picture
    /// gets sharp again as far as the budget goes, and then it rests.
    #[test]
    fn dynres_gets_sharp_again_after_a_slow_stretch() {
        let mut d = DynRes::new(25.0, 0.5, 1.0);
        let mut turns = 0;
        for i in 0..4000 {
            let gpu = if i < 400 { 45.0 } else { 18.0 + 10.0 * d.scale * d.scale };
            let was = d.scale;
            d.update_gpu(gpu, gpu);
            if i == 400 {
                assert_eq!(was, 0.5);
            }
            turns += u32::from(i > 2500 && d.scale != was);
        }
        assert!((0.75..0.95).contains(&d.scale) && turns == 0, "{} {turns}", d.scale);
    }

    #[test]
    fn surface_format_never_srgb_view() {
        use wgpu::TextureFormat as F;
        assert_eq!(pick_surface_format(&[F::Bgra8UnormSrgb]), Some((F::Bgra8UnormSrgb, F::Bgra8Unorm)));
        assert_eq!(pick_surface_format(&[F::Rgba8Unorm, F::Bgra8UnormSrgb]), Some((F::Bgra8UnormSrgb, F::Bgra8Unorm)));
        assert_eq!(pick_surface_format(&[F::Rgba8Unorm]), Some((F::Rgba8Unorm, F::Rgba8Unorm)));
    }

    /// GPU path end to end (heavy: builds the island and a renderer; run with
    /// `cargo test -p foreplay-showcase -- --ignored gpu_play`): overlays are
    /// prepared once and recorded per frame, dynamic draws stream when the
    /// `Arc` is new every frame and cache when it persists, HUD draws.
    #[test]
    #[ignore]
    fn gpu_play_frames_overlays_and_dynamic_draws() {
        use crate::play::{DynDraw, OverlayPass, PlayFrame};
        use bevy_math::{Mat4, Vec3};

        #[derive(Default)]
        struct Probe {
            prepared: u32,
            recorded: u32,
        }
        impl OverlayPass for Probe {
            fn prepare(&mut self, _d: &wgpu::Device, _q: &wgpu::Queue, f: wgpu::TextureFormat) {
                assert_eq!(f, crate::render::HDR);
                self.prepared += 1;
            }
            fn record(&mut self, _d: &wgpu::Device, _q: &wgpu::Queue, enc: &mut wgpu::CommandEncoder, hdr: &wgpu::TextureView, _depth: &wgpu::TextureView, vp: Mat4, _c: Vec3, _t: f32) {
                assert!(vp.is_finite());
                // an empty load/store pass proves the HDR view is a valid attachment here
                let _ = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("probe"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: hdr, depth_slice: None, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store } })],
                    ..Default::default()
                });
                self.recorded += 1;
            }
        }
        struct G {
            inner: crate::play::game::IslandGame,
            probe: Probe,
        }
        impl Game for G {
            fn step_120hz(&mut self, i: &PlayInput, t: f32) {
                self.inner.step_120hz(i, t)
            }
            fn frame(&mut self, a: f32, t: f32) -> PlayFrame {
                self.inner.frame(a, t)
            }
            fn overlays(&mut self) -> Vec<&mut dyn OverlayPass> {
                vec![&mut self.probe]
            }
        }
        let scene = Arc::new(Scene::build());
        let mut r = Renderer::new(&scene).expect("renderer");
        let mut g = G { inner: crate::play::game::IslandGame::new(scene.clone(), "plaza"), probe: Probe::default() };
        let script = PlayScript::parse(r#"[{"t":0,"mv":[0,1],"shot":"a"},{"t":0.05,"shot":"b"},{"t":0.1,"shot":"c"}]"#).unwrap();
        let dir = std::env::temp_dir().join("fb_gpu_play_test");
        let shots = run_script(&mut r, &mut g, &script, &dir, 160, 90, 1.0).unwrap();
        assert_eq!(shots.len(), 3);
        assert_eq!(g.probe.prepared, 1);
        assert_eq!(g.probe.recorded, 3);
        // Exercise the complete living island before isolating the cache.
        // Its cast streams in asynchronously, so the draw count varies.
        assert!(r.last_play_stats.draws > 2, "missing live island draws");
        let img = image::open(&shots[2].path).unwrap().to_rgba8();
        assert!(img.pixels().any(|p| p[0] > 200 && p[1] > 200 && p[2] > 200), "HUD text missing");

        // Two controlled meshes in the same GPU renderer. A changing paint
        // value prevents the moving-geometry cache reusing the second mesh.
        // Check the promotion frame as well as steady-state streaming.
        let mut frame = g.inner.frame(0.0, 0.1);
        frame.textured.clear();
        let body = Arc::new(crate::play::game::capsule_body());
        let vertices = body.vertices.len();
        for n in 1..=crate::render::KEPT_FROM + 1 {
            let mut fresh = crate::play::game::capsule_body();
            fresh.vertices[0].color[0] = n as f32 * 0.01;
            let at = frame.view.target;
            frame.draws = vec![
                DynDraw { skin: None, mesh: body.clone(), model: Mat4::from_translation(at) },
                DynDraw { skin: None, mesh: Arc::new(fresh), model: Mat4::from_translation(at + Vec3::X) },
            ];
            let _ = r.render_play_image(&frame, &mut [], 160, 90, 1.0);
            let stats = r.last_play_stats;
            assert_eq!(stats.draws, 2);
            assert_eq!(stats.uploads, u32::from(n == crate::render::KEPT_FROM));
            if n >= crate::render::KEPT_FROM {
                assert_eq!(stats.streamed_vertices as usize, vertices);
            }
        }
    }
}
