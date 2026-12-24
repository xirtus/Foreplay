// SPDX-License-Identifier: MPL-2.0
//! The island in a window: fly over it or walk its streets.
//!
//! Click to look around, Escape lets go. W A S D move, Space and C rise and sink, Shift is fast,
//! F puts the feet on the ground or takes off again, 1 to 9 jump to the districts. B goes to the
//! block with the car and the house that breaks, E gets in and out: then W and S drive and brake,
//! A and D steer, Space is the handbrake. G calls our giant to the house, T holds a torch to it, R
//! builds it up again. The people and cars in the streets are the island's own: see `life.rs`.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use bevy_math::{Vec2, Vec3, Vec3Swizzles as _};
use foreplay_gameplay::vehicle::VehicleInput;
use foreplay_isla::{DISTRICTS, Isla};
use foreplay_ground::Wind;
use foreplay_tessera_scatter::{ScatterInstance, Sway};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode as K, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::action::Action;
use crate::house::Scene;
use crate::land::{CROWN, SEA};
use crate::life::Life;
use crate::render::{Renderer, Res, Sun, View, look};
use crate::walls::Walls;
use crate::yard::Yard;

/// Height of the eyes above the ground, metres.
const EYES: f32 = 1.68;
/// Half width of the area with sharp shadows.
const LIT: f32 = 900.0;
const DIGITS: [K; 9] = [K::Digit1, K::Digit2, K::Digit3, K::Digit4, K::Digit5, K::Digit6, K::Digit7, K::Digit8, K::Digit9];

struct App<'a> {
    r: Renderer,
    /// Everything drawn; the block's things at the end move.
    shown: Vec<ScatterInstance>,
    action: Option<Action>,
    life: Life,
    /// Grass and leaves round the eyes, and how they move in the wind.
    yard: Yard,
    sways: Vec<Sway>,
    wind: Wind,
    driving: bool,
    isla: &'a Isla,
    size: (u32, u32),
    window: Option<Arc<Window>>,
    keys: HashSet<K>,
    held: bool,
    eye: Vec3,
    /// Left and up, radians.
    turn: Vec2,
    walking: bool,
    walls: Walls<'a>,
    /// Middle of the shadow maps, and whether the sky's maps still show another place.
    lit: Vec3,
    stale: bool,
    last: Instant,
    counted: (u32, Instant),
    failed: Option<String>,
}

impl App<'_> {
    fn ahead(&self) -> Vec3 {
        let (s, c) = self.turn.x.sin_cos();
        let (u, k) = self.turn.y.sin_cos();
        Vec3::new(-s * k, u, -c * k)
    }

    fn step(&mut self, dt: f32) {
        if self.driving {
            return;
        }
        let down = |k| self.keys.contains(&k);
        let axis = |a, b| f32::from(u8::from(down(a))) - f32::from(u8::from(down(b)));
        let mut go = self.ahead();
        if self.walking {
            go = Vec3::new(go.x, 0.0, go.z).normalize_or(Vec3::NEG_Z);
        }
        let right = go.cross(Vec3::Y).normalize_or(Vec3::X);
        let by = go * axis(K::KeyW, K::KeyS) + right * axis(K::KeyD, K::KeyA) + Vec3::Y * axis(K::Space, K::KeyC) * f32::from(u8::from(!self.walking));
        let fast = down(K::ShiftLeft);
        // from the air the pace follows the height
        let pace = if self.walking { if fast { 6.5 } else { 1.7 } } else { (12.0 + self.height() * 0.6).min(260.0) * if fast { 4.0 } else { 1.0 } };
        let by = by.normalize_or_zero() * pace * dt;
        if !self.walking {
            self.eye += by;
            self.eye.y = self.eye.y.max(self.floor() + EYES);
            return;
        }
        // short enough steps that no wall is jumped over
        self.walls.come(self.eye.xz(), 12.0);
        let steps = (by.length() / 0.12).ceil().max(1.0);
        for _ in 0..steps as u32 {
            let p = self.walls.stopped(self.eye.xz() + by.xz() / steps, self.eye.y - EYES);
            (self.eye.x, self.eye.z) = (p.x, p.y);
        }
        let floor = self.walls.floor(self.eye.xz(), self.eye.y - EYES).map_or(self.floor(), |y| y.max(self.floor()));
        self.eye.y += (floor + EYES - self.eye.y) * (1.0 - (-14.0 * dt).exp());
    }

    /// Puts the feet on the nearest open ground.
    fn land(&mut self) {
        let isla = self.isla;
        let p = self.walls.outside(self.eye.xz(), |q| isla.height(q.x, q.y).max(0.0));
        self.eye = Vec3::new(p.x, 0.0, p.y);
        self.eye.y = self.floor() + EYES;
    }

    fn floor(&self) -> f32 {
        self.isla.height(self.eye.x, self.eye.z).max(0.0)
    }
    fn height(&self) -> f32 {
        self.eye.y - self.floor()
    }

    /// Moves the block on, and the eyes with the car.
    fn act(&mut self, dt: f32) -> Res<()> {
        let Some(a) = &mut self.action else { return Ok(()) };
        let down = |k| self.keys.contains(&k);
        let one = |k| f32::from(u8::from(down(k)));
        let drive = if self.driving {
            VehicleInput { throttle: one(K::KeyW), brake: one(K::KeyS), steer: one(K::KeyD) - one(K::KeyA), handbrake: down(K::Space), boost: down(K::ShiftLeft) }
        } else {
            VehicleInput { handbrake: true, ..Default::default() }
        };
        // nothing moves where nobody is
        if self.driving || a.house().distance(self.eye) < 300.0 {
            a.step(dt, &drive, &mut self.r, &mut self.shown)?;
        }
        if self.driving {
            let (at, to) = a.seat();
            // the view swings round behind the car
            let want = (-to.x).atan2(-to.z);
            let off = (want - self.turn.x + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            self.turn.x += off * (1.0 - (-3.0 * dt).exp());
            self.turn.y = self.turn.y.clamp(-0.6, 0.1);
            self.eye = at - self.ahead() * 6.5 + Vec3::Y * 1.3;
            self.eye.y = self.eye.y.max(self.floor() + 0.5);
        }
        Ok(())
    }

    fn picture(&mut self) -> Res<()> {
        let dt = self.last.elapsed().as_secs_f32().min(0.1);
        self.last = Instant::now();
        self.step(dt);
        self.act(dt)?;
        self.life.step(dt, self.eye, self.isla, &mut self.walls, &self.r, &mut self.shown)?;
        if self.height() < 40.0 {
            let action = self.action.as_ref();
            self.yard.step(self.eye, &self.walls, |p| action.is_some_and(|a| a.covers(p)), &self.r, &mut self.shown)?;
        }
        self.wind.advance(dt);
        self.r.wind(self.wind, &self.sways)?;
        let to = self.ahead();
        let want = self.eye + Vec3::new(to.x, 0.0, to.z).normalize_or_zero() * LIT * 0.6;
        if self.lit.xz().distance(want.xz()) > LIT * 0.35 {
            self.lit = Vec3::new(want.x, self.floor() + 40.0, want.z);
            self.stale = true;
        }
        let v = View {
            name: "window",
            cam: look(self.size, self.eye.to_array(), (self.eye + to).to_array(), 62.0, 0.0, 0.25, 30_000.0),
            sun: (self.lit.to_array(), LIT),
            reach: 2400.0,
            exposure: 0.50,
        };
        // all maps of the sky light belong to one place, so they are drawn in one go
        let fresh = self.stale;
        self.r.show(&v, &sun(), &self.shown, |_| fresh)?;
        self.stale = false;
        self.counted.0 += 1;
        let t = self.counted.1.elapsed().as_secs_f32();
        if t > 1.0 {
            if let Some(w) = &self.window {
                w.set_title(&format!("Isla, {:.1} pictures a second", self.counted.0 as f32 / t));
            }
            self.counted = (0, Instant::now());
        }
        Ok(())
    }

    fn hold(&mut self, on: bool) {
        self.held = on;
        if let Some(w) = &self.window {
            if on && w.set_cursor_grab(CursorGrabMode::Locked).is_err() {
                // some desktops can only keep the pointer inside; looking around still works
                let _ = w.set_cursor_grab(CursorGrabMode::Confined);
            }
            if !on {
                let _ = w.set_cursor_grab(CursorGrabMode::None);
            }
            w.set_cursor_visible(!on);
        }
    }
}

fn sun() -> Sun {
    let d = Vec3::new(-0.75, 0.50, 0.25).normalize();
    Sun { dir: d.to_array(), color: [6.2, 5.15, 3.95], ..Default::default() }
}

impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let size = PhysicalSize::new(self.size.0, self.size.1);
        let opened = el
            .create_window(Window::default_attributes().with_title("Isla").with_inner_size(size).with_resizable(false))
            .map_err(|e| e.to_string())
            .and_then(|w| {
                let w = Arc::new(w);
                self.r.open(w.clone()).map_err(|e| e.to_string())?;
                Ok(w)
            });
        match opened {
            Ok(w) => self.window = Some(w),
            Err(e) => {
                self.failed = Some(e);
                el.exit();
            }
        }
        self.last = Instant::now();
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
        match e {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Focused(false) => {
                self.keys.clear();
                self.hold(false);
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(k) = event.physical_key else { return };
                if event.state == ElementState::Released {
                    self.keys.remove(&k);
                    return;
                }
                self.keys.insert(k);
                if event.repeat {
                    return;
                }
                match k {
                    K::Escape if self.held => self.hold(false),
                    K::Escape => el.exit(),
                    K::KeyF => {
                        self.walking = !self.walking;
                        if self.walking {
                            self.land();
                        }
                    }
                    K::KeyB => {
                        if let Some(a) = &self.action {
                            let (at, to) = a.seat();
                            self.driving = false;
                            self.walking = false;
                            self.eye = at - to * 9.0 + Vec3::Y * 3.5;
                            self.turn = Vec2::new((-to.x).atan2(-to.z), -0.2);
                        }
                    }
                    K::KeyG => {
                        if let Some(a) = &mut self.action {
                            a.call();
                        }
                    }
                    K::KeyR => {
                        if let Some(a) = &mut self.action {
                            a.again(&mut self.r);
                        }
                    }
                    K::KeyT => {
                        if let Some(a) = &mut self.action
                            && a.house().distance(self.eye) < 60.0
                        {
                            a.torch(self.eye);
                        }
                    }
                    K::KeyE => {
                        let near = self.action.as_ref().is_some_and(|a| a.seat().0.distance(self.eye) < 14.0);
                        if self.driving {
                            self.driving = false;
                            self.walking = true;
                            self.land();
                        } else if near {
                            self.driving = true;
                            self.turn.y = -0.15;
                        }
                    }
                    _ => {
                        if let Some(d) = DIGITS.iter().position(|d| *d == k).and_then(|i| DISTRICTS.get(i)) {
                            let m = d.middle();
                            self.eye = Vec3::new(m.x, 0.0, m.y);
                            self.eye.y = self.floor() + 90.0;
                            if self.walking {
                                self.land();
                            }
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. } if !self.held => self.hold(true),
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.picture() {
                    self.failed = Some(e.to_string());
                    el.exit();
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: winit::event::DeviceId, e: DeviceEvent) {
        if let (DeviceEvent::MouseMotion { delta: (x, y) }, true) = (e, self.held) {
            self.turn -= Vec2::new(x as f32, y as f32) * 0.0021;
            self.turn.y = self.turn.y.clamp(-1.5, 1.5);
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

/// Opens the window and stays until it is closed.
pub fn open(r: Renderer, s: &Scene, isla: &Isla, action: Option<Action>, mut life: Life, yard: Yard, size: (u32, u32)) -> Res<()> {
    println!("click to look around; W A S D, Space and C to move, Shift faster, F walk or fly, 1 to 9 the districts, B the block with the car, E in and out of it, G the giant, T a torch to the house, R builds it again, Escape to leave");
    let now = Instant::now();
    let still = &s.instances[..yard.first];
    let sways = yard.sways(s.protos.len());
    life.start();
    let mut app = App {
        r,
        shown: s.instances.clone(),
        action,
        life,
        yard,
        sways,
        wind: Wind { velocity: [2.6, 1.1], gusts: 0.7, ..Wind::default() },
        driving: false,
        isla,
        size,
        window: None,
        keys: HashSet::new(),
        held: false,
        eye: Vec3::new(-1250.0, 420.0, 1500.0),
        turn: Vec2::new(-0.75, -0.14),
        walking: false,
        walls: Walls::new(&s.protos, still, &[SEA, CROWN]),
        lit: Vec3::splat(f32::MAX),
        stale: true,
        last: now,
        counted: (0, now),
        failed: None,
    };
    EventLoop::new()?.run_app(&mut app)?;
    app.failed.map_or(Ok(()), |e| Err(e.into()))
}
