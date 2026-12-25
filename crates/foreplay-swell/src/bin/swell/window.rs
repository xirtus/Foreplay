// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The game in a window.
use crate::Failure;
use crate::below::{self, Reins};
use crate::camera::Camera;
use crate::game::Game;
use crate::hud::{Hud, Say, Words};
use crate::score::Score;
use crate::shots;
use crate::sound::{Mix, Speaker};
use bevy_math::Vec3;
use foreplay_swell::dive::world::Dive;
use foreplay_swell::look::Look;
use foreplay_swell::ride::{Controls, Pilot, STEP};
use foreplay_swell::surfer::Surfer;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

pub fn run(name: &str, dive: bool) -> Result<(), Failure> {
    let el = EventLoop::new()?;
    let mut app = App { name: name.to_owned(), dive, run: None, failed: None };
    el.run_app(&mut app)?;
    app.failed.map_or(Ok(()), Err)
}

struct App {
    name: String,
    dive: bool,
    run: Option<Run>,
    failed: Option<Failure>,
}

struct Run {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    look: Look,
    hud: Hud,
    surfer: Surfer,
    game: Game,
    camera: Camera,
    score: Score,
    speaker: Option<Speaker>,
    pads: Option<gilrs::Gilrs>,
    held: HashSet<KeyCode>,
    pop: bool,
    watching: bool,
    help: bool,
    mute: bool,
    /// The dive, once it was grown in the background; whether one is under now; and the hands on it.
    dive: Option<Dive>,
    grows: Option<std::thread::JoinHandle<Option<Dive>>>,
    below: bool,
    reins: Reins,
    minds: bool,
    last: Instant,
    owed: f32,
    /// Share of the window's points that are really drawn, and how long pictures take.
    share: f32,
    took: f32,
    since: f32,
}

impl Run {
    fn new(el: &ActiveEventLoop, name: &str, below: bool) -> Result<Self, Failure> {
        let window = Arc::new(el.create_window(Window::default_attributes().with_title("Swell").with_inner_size(winit::dpi::LogicalSize::new(1440.0, 810.0)))?);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() }))?;
        let size = window.inner_size();
        let mut config = surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)).ok_or("this graphics card cannot draw in the window")?;
        // the picture carries its own curve for the screen
        config.format = config.format.remove_srgb_suffix();
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);
        let mut look = shots::look(device.clone(), queue.clone(), config.format);
        let mut surfer = Surfer::new(name, 9000).ok_or_else(|| format!("nobody in the cast is called {name}"))?;
        let game = Game::new(look.wave.clone(), 10.0, Pilot { play: 0.3, fly: true });
        let places = Arc::clone(&surfer.places);
        let (corners, index) = surfer.draw(STEP);
        look.set_rider(&corners, index, &places);
        game.dress(&mut look, &surfer);
        let who = name.to_owned();
        Ok(Self {
            dive: None,
            grows: Some(std::thread::spawn(move || Dive::new(&who, 20_000, 1.0, below::START))),
            below,
            reins: Reins::default(),
            minds: false,
            hud: Hud::new(&device, config.format),
            window,
            surface,
            config,
            device,
            queue,
            look,
            surfer,
            game,
            camera: Camera::default(),
            score: Score::default(),
            speaker: Speaker::new(),
            pads: gilrs::Gilrs::new().ok(),
            held: HashSet::new(),
            pop: false,
            watching: true,
            help: true,
            mute: false,
            last: Instant::now(),
            owed: 0.0,
            share: 1.0,
            took: 1.0 / 60.0,
            since: 0.0,
        })
    }

    fn hands(&mut self) -> Option<Controls> {
        let on = |a: KeyCode, b: KeyCode| f32::from(u8::from(self.held.contains(&a) || self.held.contains(&b)));
        let mut steer = on(KeyCode::ArrowUp, KeyCode::KeyW) - on(KeyCode::ArrowDown, KeyCode::KeyS);
        let mut go = on(KeyCode::ArrowRight, KeyCode::KeyD) - on(KeyCode::ArrowLeft, KeyCode::KeyA);
        let mut tuck = self.held.contains(&KeyCode::ShiftLeft) || self.held.contains(&KeyCode::ShiftRight);
        let mut grab = self.held.contains(&KeyCode::KeyE);
        if let Some(p) = &mut self.pads {
            while let Some(e) = p.next_event() {
                match e.event {
                    gilrs::EventType::ButtonPressed(gilrs::Button::South, _) => self.pop = true,
                    gilrs::EventType::ButtonPressed(gilrs::Button::North, _) => self.camera.view = self.camera.view.next(),
                    _ => {}
                }
            }
            if let Some((_, g)) = p.gamepads().next() {
                let dead = |v: f32| if v.abs() < 0.14 { 0.0 } else { v };
                steer = (steer + dead(g.value(gilrs::Axis::LeftStickY))).clamp(-1.0, 1.0);
                go = (go + dead(g.value(gilrs::Axis::LeftStickX))).clamp(-1.0, 1.0);
                tuck |= g.is_pressed(gilrs::Button::LeftTrigger2);
                grab |= g.is_pressed(gilrs::Button::RightTrigger2) || g.is_pressed(gilrs::Button::West);
            }
        }
        if steer != 0.0 || go != 0.0 || self.pop {
            if self.watching {
                self.score = Score::default();
            }
            self.watching = false;
        }
        (!self.watching).then(|| Controls::hands(&self.game.ride, &self.game.wave, steer, go, tuck, self.pop, grab))
    }

    /// Under water or back on the board.
    fn go(&mut self, below: bool) {
        self.below = below;
        self.owed = 0.0;
        self.held.clear();
        self.reins.right = false;
        let grab = below && [CursorGrabMode::Locked, CursorGrabMode::Confined].into_iter().any(|g| self.window.set_cursor_grab(g).is_ok());
        if !grab {
            // a window that was closed over the mouse just keeps it
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
        }
        self.window.set_cursor_visible(!below);
    }

    /// The dive is ready: hand it to the picture. Waits for it if one is already on the way down.
    fn take_dive(&mut self) {
        if self.dive.is_none() && self.grows.as_ref().is_some_and(|g| self.below || g.is_finished()) {
            if let Some(mut d) = self.grows.take().and_then(|g| g.join().ok()).flatten() {
                d.dress(&mut self.look);
                self.dive = Some(d);
                self.last = Instant::now();
                if self.below {
                    self.go(true);
                }
            } else {
                self.below = false;
            }
        }
    }

    fn draw(&mut self) {
        self.take_dive();
        let real = self.last.elapsed().as_secs_f32();
        self.last = Instant::now();
        let dt = real.min(0.1);
        self.keep_up(real);
        if self.below { self.draw_dive(dt) } else { self.draw_surf(dt) }
    }

    fn draw_dive(&mut self, dt: f32) {
        let Some(d) = &mut self.dive else { return };
        if let Some(p) = &mut self.pads {
            while let Some(e) = p.next_event() {
                if let gilrs::EventType::ButtonPressed(b, _) = e.event {
                    self.reins.pad_key(d, b);
                }
            }
        }
        let n = below::owed(&mut self.owed, dt);
        let pad = self.pads.as_ref().and_then(|p| p.gamepads().next()).map(|g| g.1);
        if n > 0 {
            let (hands, buttons) = self.reins.read(&self.held, pad, d.figure.armed, dt);
            below::swim(d, hands, buttons, n);
        }
        if let Some(s) = &self.speaker {
            s.set(Mix::dive(d, if self.mute { 0.0 } else { 0.8 }));
            for c in d.cues.drain(..) {
                s.hear(c);
            }
        }
        d.cues.clear();
        d.ahead = self.owed;
        let eye = d.camera(self.reins.right, dt);
        let size = (self.config.width, self.config.height);
        let words = below::words(d, &eye, size.0 as f32 / size.1 as f32, self.help, self.minds);
        let Some(t) = frame(&self.surface, &self.device, &self.config) else { return };
        let view = t.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let d = self.dive.as_mut().expect("the dive that was stepped");
        d.mix(&mut self.look, dt);
        d.draw(&mut self.look, &view, inner(size, self.share), eye, dt);
        self.hud.draw(&self.device, &self.queue, &view, size, &Say::Dive(words));
        self.window.pre_present_notify();
        self.queue.present(t);
    }

    /// Fewer points if the card cannot keep up, more when it can again.
    fn keep_up(&mut self, real: f32) {
        self.took += (real - self.took) * 0.08;
        self.since += real;
        if self.since > 1.2 {
            let want = if self.took > 1.0 / 48.0 { self.share - 0.12 } else if self.took < 1.0 / 58.0 { self.share + 0.06 } else { self.share };
            let want = want.clamp(0.45, 1.0);
            if (want - self.share).abs() > 0.01 {
                self.share = want;
            }
            self.since = 0.0;
        }
    }

    fn draw_surf(&mut self, dt: f32) {
        self.owed += dt;
        while self.owed >= STEP {
            self.owed -= STEP;
            let c = self.hands();
            self.game.step(c, &mut self.surfer);
        }
        self.pop = false;
        for e in self.game.events.drain(..) {
            self.score.hear(e, self.game.time);
        }
        if let Some(s) = &self.speaker {
            s.set(Mix::of(&self.game, if self.mute { 0.0 } else { 0.8 }));
        }
        let Some(t) = frame(&self.surface, &self.device, &self.config) else { return };
        let view = t.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let places = Arc::clone(&self.surfer.places);
        self.game.ahead = self.owed;
        let gone = self.game.gone();
        let (mut corners, index) = self.surfer.draw(dt.max(1e-3));
        for c in &mut corners {
            c.at = (Vec3::from(c.at) + gone).to_array();
        }
        self.look.set_rider(&corners, index, &places);
        let eye = self.camera.look(&self.game, &mut self.surfer, dt);
        let size = (self.config.width, self.config.height);
        self.look.draw(&view, inner(size, self.share), &self.game.moment(eye, &mut self.surfer));
        let r = &self.game.ride;
        let words = Say::Surf(Words { score: &self.score, now: self.game.time, tube: r.tube, strength: self.game.body.strength(), breath: self.game.body.breath(), tired: self.game.body.tired(), speed: (r.vel - r.spot.flow).length(), help: self.help, watching: self.watching });
        self.hud.draw(&self.device, &self.queue, &view, size, &words);
        self.window.pre_present_notify();
        self.queue.present(t);
    }

    fn key(&mut self, el: &ActiveEventLoop, k: KeyCode) {
        if self.below && !matches!(k, KeyCode::Escape | KeyCode::KeyM | KeyCode::KeyH | KeyCode::KeyG | KeyCode::F11 | KeyCode::KeyF) {
            if k == KeyCode::KeyT {
                self.minds = !self.minds;
            }
            if let Some(d) = &mut self.dive {
                self.reins.key(d, k);
            }
            return;
        }
        match k {
            KeyCode::KeyG => self.go(!self.below),
            KeyCode::Escape => el.exit(),
            KeyCode::Space => self.pop = true,
            KeyCode::KeyC => self.camera.view = self.camera.view.next(),
            KeyCode::KeyM => self.mute = !self.mute,
            KeyCode::KeyH => self.help = !self.help,
            KeyCode::KeyP => self.watching = true,
            KeyCode::KeyR => {
                self.game = Game::new(self.look.wave.clone(), 10.0, self.game.pilot);
                self.score = self.score.again();
            }
            KeyCode::F11 | KeyCode::KeyF => self.window.set_fullscreen(self.window.fullscreen().is_none().then_some(Fullscreen::Borderless(None))),
            _ => {}
        }
    }
}

/// The next picture of the window, if it has one now.
fn frame(surface: &wgpu::Surface<'_>, device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> Option<wgpu::SurfaceTexture> {
    use wgpu::CurrentSurfaceTexture as C;
    match surface.get_current_texture() {
        C::Success(t) | C::Suboptimal(t) => Some(t),
        C::Outdated | C::Lost => {
            surface.configure(device, config);
            None
        }
        _ => None,
    }
}

/// The points that are really drawn.
fn inner(size: (u32, u32), share: f32) -> (u32, u32) {
    (((size.0 as f32 * share) as u32).max(16), ((size.1 as f32 * share) as u32).max(16))
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.run.is_none() {
            match Run::new(el, &self.name, self.dive) {
                Ok(r) => self.run = Some(r),
                Err(e) => {
                    self.failed = Some(e);
                    el.exit();
                }
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
        let Some(run) = &mut self.run else { return };
        match e {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::RedrawRequested => run.draw(),
            WindowEvent::Resized(s) => {
                (run.config.width, run.config.height) = (s.width.max(1), s.height.max(1));
                run.surface.configure(&run.device, &run.config);
            }
            WindowEvent::Focused(false) => {
                run.held.clear();
                run.reins.right = false;
            }
            WindowEvent::MouseInput { state, button, .. } if run.below => match button {
                MouseButton::Left if state == ElementState::Pressed => run.reins.click(),
                MouseButton::Right => run.reins.right = state == ElementState::Pressed,
                _ => {}
            },
            WindowEvent::KeyboardInput { event: KeyEvent { physical_key: PhysicalKey::Code(k), state, repeat, .. }, .. } => {
                if state == ElementState::Released {
                    run.held.remove(&k);
                } else if !repeat {
                    run.held.insert(k);
                    run.key(el, k);
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, e: DeviceEvent) {
        if let (Some(run), DeviceEvent::MouseMotion { delta: (x, y) }) = (&mut self.run, e)
            && run.below
            && run.window.has_focus()
        {
            let armed = run.dive.as_ref().map_or(0.0, |d| d.figure.armed);
            run.reins.turn(bevy_math::Vec2::new(x as f32, y as f32), armed);
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(r) = &self.run {
            r.window.request_redraw();
        }
    }
}
