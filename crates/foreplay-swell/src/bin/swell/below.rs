// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The dive as it is played: hands on keys, mouse and gamepad, and what the display says.
use crate::hud::Below;
use bevy_math::{EulerRot, Quat, Vec2, Vec3};
use foreplay_swell::dive::swim::{Hands, STEP};
use foreplay_swell::dive::world::{Buttons, Dive, From};
use foreplay_swell::look::Eye;
use std::collections::HashSet;
use winit::keyboard::KeyCode;

/// Where the dive starts: over the reef, on the side of the beach.
pub const START: Vec3 = Vec3::new(-4.0, -3.0, 34.0);

/// What the hands ask for between two pictures.
#[derive(Debug)]
pub struct Reins {
    yaw: f32,
    pitch: f32,
    fire: bool,
    push: bool,
    roll: f32,
    pub right: bool,
    trigger: bool,
}

impl Default for Reins {
    fn default() -> Self {
        Self { yaw: std::f32::consts::PI, pitch: -0.15, fire: false, push: false, roll: 0.0, right: false, trigger: false }
    }
}

impl Reins {
    pub fn aim(&self) -> Vec3 {
        Quat::from_euler(EulerRot::YXZ, self.yaw, -self.pitch, 0.0) * Vec3::Z
    }

    /// The mouse went so many points, or the stick stands so for `dt`.
    pub fn turn(&mut self, by: Vec2, armed: f32) {
        let k = 0.0024 * (1.0 - 0.45 * armed);
        self.yaw -= by.x * k;
        self.pitch = (self.pitch - by.y * k).clamp(-1.50, 1.50);
    }

    pub fn click(&mut self) {
        self.fire = true;
    }

    /// Keys that count once.
    pub fn key(&mut self, d: &mut Dive, k: KeyCode) {
        match k {
            KeyCode::KeyQ => self.push = true,
            KeyCode::KeyL => d.lamp = !d.lamp,
            KeyCode::KeyC => d.from = if d.from == From::Behind { From::Eyes } else { From::Behind },
            KeyCode::KeyZ => self.roll = -1.0,
            KeyCode::KeyX => self.roll = 1.0,
            KeyCode::Enter => self.fire = true,
            _ => {}
        }
    }

    pub fn pad_key(&mut self, d: &mut Dive, b: gilrs::Button) {
        use gilrs::Button as B;
        match b {
            B::RightTrigger => self.push = true,
            B::DPadUp => d.lamp = !d.lamp,
            B::DPadLeft => self.roll = -1.0,
            B::DPadRight => self.roll = 1.0,
            B::North => d.from = if d.from == From::Behind { From::Eyes } else { From::Behind },
            _ => {}
        }
    }

    /// The hands for the next steps, after `dt` seconds of real time.
    pub fn read(&mut self, held: &HashSet<KeyCode>, pad: Option<gilrs::Gamepad<'_>>, armed: f32, dt: f32) -> (Hands, Buttons) {
        let on = |k: KeyCode| f32::from(u8::from(held.contains(&k)));
        let mut go = Vec2::new(on(KeyCode::KeyD) - on(KeyCode::KeyA), on(KeyCode::KeyW) - on(KeyCode::KeyS));
        let mut rise = on(KeyCode::Space) - on(KeyCode::ControlLeft);
        let mut sprint = held.contains(&KeyCode::ShiftLeft) || held.contains(&KeyCode::ShiftRight);
        let mut b = Buttons { draw: self.right || held.contains(&KeyCode::KeyV), reel: held.contains(&KeyCode::KeyR), work: held.contains(&KeyCode::KeyE), ..Default::default() };
        // the arrows look about, for hands without a mouse
        self.turn(Vec2::new(on(KeyCode::ArrowRight) - on(KeyCode::ArrowLeft), on(KeyCode::ArrowDown) - on(KeyCode::ArrowUp)) * dt * 760.0, armed);
        if let Some(g) = pad {
            use gilrs::{Axis as A, Button as B};
            let dead = |v: f32| if v.abs() < 0.14 { 0.0 } else { (v.abs() - 0.14) / 0.86 * v.signum() };
            let stick = |x, y| Vec2::new(dead(g.value(x)), dead(g.value(y)));
            go += stick(A::LeftStickX, A::LeftStickY);
            let look = stick(A::RightStickX, A::RightStickY);
            self.turn(Vec2::new(look.x, -look.y) * look.length() * dt * 1150.0, armed);
            rise += f32::from(u8::from(g.is_pressed(B::South))) - f32::from(u8::from(g.is_pressed(B::East)));
            sprint |= g.is_pressed(B::LeftThumb) || g.is_pressed(B::RightTrigger2) && !g.is_pressed(B::LeftTrigger2);
            b.draw |= g.is_pressed(B::LeftTrigger2);
            b.work |= g.is_pressed(B::West);
            b.reel |= g.is_pressed(B::LeftTrigger);
            let pulled = g.is_pressed(B::RightTrigger2);
            self.fire |= pulled && !self.trigger && b.draw;
            self.trigger = pulled;
        }
        // whoever presses fire with the gun away gets it up first
        b.fire = std::mem::take(&mut self.fire);
        b.push = std::mem::take(&mut self.push);
        (Hands { go: go.clamp_length_max(1.0), rise: rise.clamp(-1.0, 1.0), aim: self.aim(), sprint, roll: std::mem::take(&mut self.roll), steady: b.draw }, b)
    }
}

/// So many steps with the same hands; what counts once is asked for once.
pub fn swim(d: &mut Dive, hands: Hands, buttons: Buttons, steps: usize) {
    for k in 0..steps {
        let first = k == 0;
        d.step(&Hands { roll: if first { hands.roll } else { 0.0 }, ..hands }, &Buttons { fire: buttons.fire && first, push: buttons.push && first, ..buttons });
    }
}

/// Steps owed after `dt` more seconds.
pub fn owed(owed: &mut f32, dt: f32) -> usize {
    *owed += dt;
    let n = (*owed / STEP).floor();
    *owed -= n * STEP;
    n as usize
}

/// What the display shows.
pub fn words(d: &Dive, eye: &Eye, aspect: f32, help: bool, minds: bool) -> Below {
    let aim = (eye.to - eye.at).normalize_or(Vec3::X);
    let here = d.diver.at;
    let bearing = |p: Vec3| {
        let to = (p - here).with_y(0.0).normalize_or(Vec3::Z);
        let flat = aim.with_y(0.0).normalize_or(Vec3::Z);
        (flat.cross(to).y.atan2(flat.dot(to)) * -1.0, p.distance(here))
    };
    let mut marks = Vec::new();
    if let Some(p) = d.finds.mark() {
        marks.push((bearing(p), "Chest"));
    }
    if let Some((_, p)) = d.finds.metal(here) {
        marks.push((bearing(p), "Metal"));
    }
    if let Some(p) = d.sharks.danger() {
        marks.push((bearing(p), "Shark"));
    }
    // over each shark that is near: what it does and why
    let minds = if minds {
        let right = aim.cross(eye.up).normalize_or(Vec3::X);
        let up = right.cross(aim);
        let tall = (eye.fov.to_radians() * 0.5).tan();
        d.sharks
            .all
            .iter()
            .enumerate()
            .filter(|(_, s)| s.body.at().distance(eye.at) < 45.0)
            .filter_map(|(k, s)| {
                let q = s.body.at() + Vec3::Y * 0.6 - eye.at;
                let far = q.dot(aim);
                let p = Vec2::new(q.dot(right) / (far * tall * aspect), q.dot(up) / (far * tall));
                (far > 0.5 && p.abs().max_element() < 1.0).then(|| (p, d.sharks.doing(k).to_owned(), d.sharks.why(k, f64::from(d.time))))
            })
            .collect()
    } else {
        Vec::new()
    };
    Below {
        now: d.time,
        heading: aim.x.atan2(-aim.z),
        depth: d.diver.depth.max(0.0),
        air: d.air(),
        health: d.vitals.health / d.vitals.max_health,
        strength: d.vitals.stamina / d.vitals.max_stamina,
        worth: d.finds.worth,
        charts: d.finds.charts,
        caught: d.caught,
        hint: if d.figure.armed > 0.5 { None } else { d.hint() },
        said: d.said.clone(),
        marks,
        minds,
        armed: d.figure.armed,
        loaded: d.harpoon.ready(),
        sheltered: d.figure.armed > 0.7 && d.sheltered(),
        sore: d.sore,
        faint: d.faint,
        help,
    }
}
