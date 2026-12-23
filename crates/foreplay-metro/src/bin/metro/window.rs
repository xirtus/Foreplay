// SPDX-License-Identifier: MPL-2.0
//! The game in a window: keys, mouse, speakers.

use bevy_math::Vec2;
use foreplay_metro::bake::dusk;
use foreplay_metro::draw::{Frame, Renderer, open};
use foreplay_metro::level::Which;
use foreplay_metro::pack::Pack;
use foreplay_metro::play::{Game, TICK, Wish};
use foreplay_metro::sound::{Scene, Sound};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode as K, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

type Failure = Box<dyn std::error::Error>;

struct Screen {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    draw: Renderer,
}

struct App<'a> {
    pack: &'a Pack,
    game: Game<'a>,
    screen: Option<Screen>,
    failed: Option<Failure>,
    keys: HashSet<K>,
    held: bool,
    look: Vec2,
    last: Instant,
    behind: f32,
    /// Smoothed seconds a frame, and when it was last shown.
    pace: f32,
    shown: Instant,
    /// Share of the picture points of the window that are drawn.
    scale: f32,
    ears: Option<(Arc<Mutex<Sound>>, cpal::Stream)>,
    steps: f32,
}

/// Opens the window and plays until it is closed.
pub fn play(pack: &Pack, which: Which) -> Result<(), Failure> {
    let el = EventLoop::new()?;
    let mut app = App { pack, game: Game::new(pack, which), screen: None, failed: None, keys: HashSet::new(), held: false, look: Vec2::ZERO, last: Instant::now(), behind: 0.0, pace: 0.016, shown: Instant::now(), scale: 1.0, ears: ears(), steps: 0.0 };
    println!("click to look around; W A S D walk, Shift runs, Space jumps and climbs, C ducks, F11 fills the screen, + and - set the detail, Esc lets go");
    el.run_app(&mut app)?;
    app.failed.map_or(Ok(()), Err)
}

impl App<'_> {
    fn start(&self, el: &ActiveEventLoop) -> Result<Screen, Failure> {
        let window = Arc::new(el.create_window(Window::default_attributes().with_title("Metro").with_inner_size(winit::dpi::LogicalSize::new(1440, 810)))?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(Box::new(el.owned_display_handle())));
        let surface = instance.create_surface(window.clone())?;
        let (adapter, device, queue) = open(Some(&surface), &instance)?;
        let size = window.inner_size();
        let can = surface.get_capabilities(&adapter);
        let format = can.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(can.formats[0]);
        let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).ok_or("this card cannot draw in a window")?;
        config.format = format;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);
        println!("{} draws", adapter.get_info().name);
        let draw = Renderer::new(&device, &queue, self.pack, format);
        Ok(Screen { window, surface, config, device, queue, draw })
    }

    fn hold(&mut self, on: bool) {
        self.held = on;
        if !on {
            self.keys.clear();
        }
        if let Some(s) = &self.screen {
            let grab = if on { s.window.set_cursor_grab(CursorGrabMode::Locked).or_else(|_| s.window.set_cursor_grab(CursorGrabMode::Confined)) } else { s.window.set_cursor_grab(CursorGrabMode::None) };
            if let Err(e) = grab {
                eprintln!("mouse: {e}");
            }
            s.window.set_cursor_visible(!on);
        }
    }

    fn frame(&mut self) {
        let dt = self.last.elapsed().as_secs_f32();
        self.last = Instant::now();
        self.pace += (dt.min(1.0) - self.pace) * 0.05;
        // after a long wait the world does not catch up, it goes on
        self.behind = (self.behind + dt).min(0.1);
        let is = |k: K| f32::from(u8::from(self.keys.contains(&k)));
        let go = Vec2::new(is(K::KeyD) + is(K::ArrowRight) - is(K::KeyA) - is(K::ArrowLeft), is(K::KeyW) + is(K::ArrowUp) - is(K::KeyS) - is(K::ArrowDown)).clamp_length_max(1.0);
        let mut wish = Wish { go, look: self.look, jump: is(K::Space) > 0.0, hurry: is(K::ShiftLeft) > 0.0, crouch: is(K::KeyC) > 0.0 };
        while self.behind >= TICK {
            self.behind -= TICK;
            self.game.step(&wish);
            self.steps = self.steps.max(self.game.footfall.unwrap_or(0.0));
            wish.look = Vec2::ZERO;
            self.look = Vec2::ZERO;
        }
        if let Some((s, _)) = &self.ears {
            let mut scene = Scene::of(&self.game);
            if let Ok(mut s) = s.lock() {
                scene.step(std::mem::take(&mut self.steps));
                s.hear(scene);
            }
        }
        let Some(s) = &mut self.screen else { return };
        let texture = match s.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => return s.surface.configure(&s.device, &s.config),
            _ => return,
        };
        let eye = self.game.eye();
        let (street, under) = self.game.town.sights(eye.at);
        let movers = self.game.movers();
        s.draw.coarse = self.scale;
        s.draw.draw(&Frame { eye, day: dusk(), street, under, movers: &movers, seconds: self.game.time, glow: self.game.town.trains.glow(), adapt: 1.0 - (-dt / 0.6).exp() }, &texture.texture.create_view(&Default::default()), (s.config.width, s.config.height));
        s.window.pre_present_notify();
        s.queue.present(texture);
        if self.shown.elapsed().as_secs_f32() > 1.0 {
            self.shown = Instant::now();
            s.window.set_title(&format!("Metro, {:.0} pictures a second", 1.0 / self.pace.max(1e-4)));
        }
    }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.screen.is_none() {
            match self.start(el) {
                Ok(s) => self.screen = Some(s),
                Err(e) => {
                    self.failed = Some(e);
                    el.exit();
                }
            }
            self.last = Instant::now();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
        match e {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Focused(false) => self.hold(false),
            WindowEvent::Resized(size) => if let Some(s) = &mut self.screen {
                (s.config.width, s.config.height) = (size.width.max(1), size.height.max(1));
                s.surface.configure(&s.device, &s.config);
            },
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(k) = event.physical_key else { return };
                if event.state == ElementState::Released {
                    self.keys.remove(&k);
                    return;
                }
                self.keys.insert(k);
                match k {
                    K::Escape if self.held => self.hold(false),
                    K::Escape if !event.repeat => el.exit(),
                    K::F11 if !event.repeat => if let Some(s) = &self.screen {
                        s.window.set_fullscreen(if s.window.fullscreen().is_some() { None } else { Some(Fullscreen::Borderless(None)) });
                    },
                    K::Minus => self.scale = (self.scale * 1.25).min(6.0),
                    K::Equal => self.scale = (self.scale / 1.25).max(0.5),
                    _ => {}
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } if !self.held => self.hold(true),
            WindowEvent::RedrawRequested => self.frame(),
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: winit::event::DeviceId, e: DeviceEvent) {
        if let (DeviceEvent::MouseMotion { delta: (x, y) }, true) = (e, self.held) {
            self.look -= Vec2::new(x as f32, y as f32) * 0.0021;
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(s) = &self.screen {
            s.window.request_redraw();
        }
    }
}

/// The default speakers; None without any.
fn ears() -> Option<(Arc<Mutex<Sound>>, cpal::Stream)> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    let device = cpal::default_host().default_output_device()?;
    let own = device.default_output_config().ok()?;
    let config = cpal::StreamConfig { channels: 2, sample_rate: own.sample_rate(), buffer_size: cpal::BufferSize::Default };
    let sound = Arc::new(Mutex::new(Sound::new(own.sample_rate() as f32)));
    let s = sound.clone();
    let fill = move |d: &mut [f32]| match s.lock() {
        Ok(mut s) => s.mix(d),
        Err(_) => d.fill(0.0),
    };
    let err = |e| eprintln!("sound: {e}");
    let stream = match own.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(config, move |d: &mut [f32], _: &cpal::OutputCallbackInfo| fill(d), err, None),
        cpal::SampleFormat::I16 => {
            let mut b = Vec::new();
            device.build_output_stream(config, move |d: &mut [i16], _: &cpal::OutputCallbackInfo| {
                b.resize(d.len(), 0.0);
                fill(&mut b);
                d.iter_mut().zip(&b).for_each(|(o, s)| *o = (s * 32767.0) as i16);
            }, err, None)
        }
        _ => return None,
    }.ok()?;
    stream.play().ok()?;
    Some((sound, stream))
}
