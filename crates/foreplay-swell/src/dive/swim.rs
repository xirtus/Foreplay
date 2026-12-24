// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How a diver moves: thrust in beats from the fins, a body that slips
//! through the water lengthwise and hardly sideways, weight in every turn.
//!
//! The body turns towards where it wants to go, and the water makes the way
//! follow the body: so one glides, carves and coasts. Fins push in pulses, on
//! the beat of the stroke that is drawn (Instinct's strokes). Lungs carry: a
//! breath lifts, the depth takes the lift away again.

use super::site::Site;
use crate::wave::ease;
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_motion::swim::{self, Stroke};

pub const STEP: f32 = 1.0 / 120.0;
/// Litres of air in a full tank, at the pressure of the surface: 11.1 l at 200 bar.
pub const TANK: f32 = 2220.0;

/// What the player wants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hands {
    /// Right, and ahead.
    pub go: Vec2,
    /// Up or down, whatever way one looks.
    pub rise: f32,
    /// Where one looks.
    pub aim: Vec3,
    pub sprint: bool,
    /// Roll over to the left (-1) or to the right (1), once.
    pub roll: f32,
    /// Both hands on the gun: the body stays with the aim.
    pub steady: bool,
}

impl Default for Hands {
    fn default() -> Self {
        Self { go: Vec2::ZERO, rise: 0.0, aim: Vec3::Z, sprint: false, roll: 0.0, steady: false }
    }
}

/// What just happened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// A breath goes out: this much of a full one.
    Bubbles(f32),
    /// Through the surface, up or down, at this speed.
    Surface(f32),
    /// A fin whirled the sand up.
    Silt(Vec3, f32),
    /// Into the reef, this hard.
    Knock(Vec3, f32),
    /// The tank is empty.
    LastBreath,
}

#[derive(Clone, Debug)]
pub struct Diver {
    pub at: Vec3,
    pub vel: Vec3,
    /// The body: its head points along +z, its back up along +y.
    pub turn: Quat,
    /// How it turns, radians a second in the world.
    pub spin: Vec3,
    /// How hard it kicks, 0 to 1, and a sprint 1 to 2.
    pub effort: f32,
    /// Share of each stroke in the pose, and where in its loop each one is.
    pub share: [f32; swim::ALL.len()],
    pub phase: [f32; swim::ALL.len()],
    /// Litres of air left in the tank; none without one.
    pub air: f32,
    pub scuba: bool,
    /// Where in a breath it is (0 to 1; it goes out in the second part), and how full the lungs are.
    pub breath: f32,
    pub lungs: f32,
    /// Water over the middle of the body.
    pub depth: f32,
    /// The deepest so far, and seconds under.
    pub deepest: f32,
    pub under: f32,
    /// What is left of a roll, radians.
    rolling: f32,
    bank: f32,
    wet: bool,
    silt: f32,
}

fn slot(s: Stroke) -> usize {
    swim::ALL.iter().position(|a| *a == s).unwrap_or(0)
}

/// How hard the fins push at this place of the loop, 1 on average.
fn pulse(s: Stroke, x: f32) -> f32 {
    let a = x * std::f32::consts::TAU;
    match s {
        // one push for each leg
        Stroke::Fin => 1.0 + 0.35 * (2.0 * a - 1.9).sin(),
        // a hard one down and a softer one up
        Stroke::Dolphin => 1.0 + 0.75 * (a - 1.7).sin() + 0.2 * (2.0 * a).sin(),
        // one, then a glide
        Stroke::Frog => 5.0 * ease(0.68, 0.76, x) * (1.0 - ease(0.88, 0.97, x)),
        Stroke::Crawl => 1.0 + 0.2 * (2.0 * a).sin(),
        _ => 1.0,
    }
}

impl Diver {
    #[must_use]
    pub fn new(at: Vec3, heading: f32) -> Self {
        let mut share = [0.0; swim::ALL.len()];
        share[slot(Stroke::Hover)] = 1.0;
        Self {
            at,
            vel: Vec3::ZERO,
            turn: Quat::from_rotation_y(heading),
            spin: Vec3::ZERO,
            effort: 0.0,
            share,
            phase: [0.0; swim::ALL.len()],
            air: TANK,
            scuba: true,
            breath: 0.0,
            lungs: 0.5,
            depth: 1.0,
            deepest: 0.0,
            under: 0.0,
            rolling: 0.0,
            bank: 0.0,
            wet: true,
            silt: 0.0,
        }
    }

    /// The way the head points.
    #[must_use]
    pub fn ahead(&self) -> Vec3 {
        self.turn * Vec3::Z
    }

    /// Air to breathe down there.
    #[must_use]
    pub fn breathes(&self) -> bool {
        self.depth < 0.35 || self.scuba && self.air > 0.0
    }

    /// Something hits or drags them.
    pub fn shove(&mut self, by: Vec3, spin: Vec3) {
        self.vel += by;
        self.spin += spin;
    }

    /// One step of [`STEP`] seconds at `time`. `strength` is what the body has left, 0 to 1.
    pub fn step(&mut self, site: &Site, time: f32, h: &Hands, strength: f32, mut hear: impl FnMut(Event)) {
        let dt = STEP;
        let sea = site.sea(self.at.x, self.at.z, time);
        self.depth = sea - self.at.y;
        let on_top = self.depth < 0.42;
        self.under = if on_top { 0.0 } else { self.under + dt };
        self.deepest = self.deepest.max(self.depth);

        // ---- where to
        let look = h.aim.normalize_or(Vec3::Z);
        let right = look.cross(Vec3::Y).normalize_or(self.turn * Vec3::NEG_X);
        let mut to = look * h.go.y + right * h.go.x + Vec3::Y * h.rise;
        let mut want = to.length().min(1.0);
        if on_top && h.rise >= 0.0 && look.y > -0.55 {
            // along the surface, until one looks well down or asks to dive
            to.y = 0.0;
            want = to.length().min(1.0);
        }
        let sprint = h.sprint && strength > 0.03 && want > 0.2;
        let ask = want * if sprint { 2.0 } else { 1.0 };
        self.effort += (ask - self.effort) * (1.0 - (-dt * if ask > self.effort { 3.5 } else { 2.2 }).exp());

        // ---- the body turns there, with weight
        let ahead = self.ahead();
        let way = if h.steady { look } else if want > 0.05 { to.normalize_or(ahead) } else {
            // at rest it levels out, and looks where the eyes look when they turn far
            let flat = look.with_y(look.y * 0.35).normalize_or(ahead);
            if ahead.dot(look) < 0.6 { flat } else { ahead.with_y(ahead.y * 0.4).normalize_or(ahead) }
        };
        let quick = ahead.cross(way);
        // it leans into its turns as a bird does
        let yaw = self.spin.y;
        self.bank += ((-yaw * 0.42 * (0.4 + self.vel.length() * 0.45)).clamp(-1.05, 1.05) - self.bank) * (1.0 - (-dt * 4.0).exp());
        if h.roll != 0.0 && self.rolling == 0.0 {
            self.rolling = h.roll.signum() * std::f32::consts::TAU;
        }
        let steep = ease(0.80, 0.97, ahead.y.abs());
        let up = (Vec3::Y * (1.0 - steep) + self.turn * Vec3::Y * (steep + 1e-3)).normalize_or(Vec3::Y);
        let level = (up - ahead * up.dot(ahead)).normalize_or(self.turn * Vec3::Y);
        let level = Quat::from_axis_angle(ahead, self.bank) * level;
        let own_up = self.turn * Vec3::Y;
        let mut over = own_up.cross(level).dot(ahead).atan2(own_up.dot(level));
        if self.rolling != 0.0 {
            // over and round in most of a second, whatever is level
            let by = (self.rolling.abs() / std::f32::consts::TAU * 9.5 + 2.2) * dt;
            let by = by.min(self.rolling.abs()) * self.rolling.signum();
            self.turn = (Quat::from_axis_angle(ahead, by) * self.turn).normalize();
            self.rolling -= by;
            if self.rolling.abs() < 1e-3 { self.rolling = 0.0 }
            over = 0.0;
        }
        let off = quick.length().atan2(ahead.dot(way));
        let turn_to = quick.normalize_or(if ahead.dot(way) < 0.0 { level } else { Vec3::ZERO }) * off;
        let stiff = if h.steady { 6.5 } else { 3.1 + 0.8 * self.effort.min(1.5) };
        let pull = turn_to * stiff * stiff + ahead * (over * 9.0);
        self.spin += (pull - self.spin * (2.0 * stiff)) * dt;
        self.spin = self.spin.clamp_length_max(5.0);
        self.turn = (Quat::from_scaled_axis(self.spin * dt) * self.turn).normalize();
        let ahead = self.ahead();

        // ---- strokes: which, how much of each, how fast
        let floor = site.floor(self.at.x, self.at.z);
        let low = 1.0 - ease(0.9, 1.8, self.at.y - floor);
        let go = ease(0.06, 0.35, self.effort);
        let mut goal = [0.0f32; swim::ALL.len()];
        if on_top && ahead.y > -0.5 && self.at.y < sea + 0.3 {
            goal[slot(Stroke::Crawl)] = go;
            goal[slot(Stroke::Tread)] = 1.0 - go;
        } else {
            let fast = ease(1.15, 1.6, self.effort);
            // near the sand, slowly: the kick that stirs none of it up
            let soft = low * (1.0 - ease(0.75, 1.0, self.effort)) * (1.0 - fast);
            goal[slot(Stroke::Dolphin)] = go * fast;
            goal[slot(Stroke::Frog)] = go * soft;
            goal[slot(Stroke::Fin)] = go * (1.0 - fast) * (1.0 - soft);
            goal[slot(Stroke::Hover)] = 1.0 - go;
        }
        let mut push = 0.0;
        for (k, s) in swim::ALL.into_iter().enumerate() {
            self.share[k] += (goal[k] - self.share[k]) * (1.0 - (-dt * 4.2).exp());
            let rate = match s {
                Stroke::Hover | Stroke::Tread => 1.0,
                Stroke::Dolphin => 0.75 + 0.35 * (self.effort - 1.0).max(0.0),
                _ => 0.55 + 0.6 * self.effort.min(1.3),
            };
            self.phase[k] += dt * rate / swim::seconds(s);
            if !matches!(s, Stroke::Hover | Stroke::Tread) {
                push += self.share[k] * pulse(s, self.phase[k].rem_euclid(1.0));
            }
        }

        // ---- the water
        let flow = if on_top { site.water(self.at.with_y(sea - 0.3), time) } else { site.water(self.at, time) };
        let through = self.vel - flow;
        let along = through.dot(ahead);
        let side = through - ahead * along;
        // as fast as the drag allows: 1.35 m/s easy, 3.1 m/s in a sprint
        let thrust = push * (0.95 * self.effort.min(1.0).powi(2) * 1.82 + 4.4 * ease(1.0, 2.0, self.effort));
        let mut a = ahead * thrust;
        a -= ahead * (along * along.abs() * 0.95 + along * 0.10);
        a -= side * (side.length() * 4.2 + 1.5);
        // a body that planes turns its sideways slip into way ahead
        a += ahead * (side.length() * 0.35 * along.clamp(0.0, 2.0));
        if want < 0.05 {
            // hands and fins hold the place
            a -= through * 0.45;
        }

        // ---- lungs: a breath lifts, depth presses it small
        let press = 1.0 + self.depth.max(0.0) / 10.0;
        if self.scuba && self.air > 0.0 || on_top {
            let hard = self.effort * 0.5;
            let was = self.breath;
            self.breath = (self.breath + dt * (11.0 + 13.0 * hard) / 60.0).fract();
            let full = if self.breath < 0.42 { ease(0.0, 0.42, self.breath) } else { 1.0 - ease(0.46, 0.92, self.breath) };
            self.lungs = 0.30 + 0.5 * full;
            if !on_top {
                let had = self.air;
                self.air = (self.air - dt / 60.0 * (13.0 + 34.0 * hard) * press).max(0.0);
                if had > 0.0 && self.air <= 0.0 { hear(Event::LastBreath) }
                // out through the regulator, in gushes
                let out = |x: f32| (x * 22.0).floor();
                if self.breath > 0.47 && self.breath < 0.86 && out(self.breath) != out(was) {
                    hear(Event::Bubbles(0.5 + 0.5 * (1.0 - ease(0.47, 0.86, self.breath))));
                }
            }
            // the jacket's air is let in and out by itself; only the breath is felt
            a.y += (self.lungs - 0.55) * 0.30;
        } else {
            // on one breath: light at the top, weightless at ten metres, then the sea takes you down
            self.lungs = (0.95 / press).max(0.15);
            a.y += (self.lungs - 0.475) * 0.62;
        }

        // ---- the surface: out of the water the weight comes back
        let out = ease(0.32, -0.45, self.depth);
        a.y -= 9.81 * out;
        if on_top && h.rise >= 0.0 && ahead.y > -0.45 {
            // floating, the shoulders out
            a.y += ((0.20 - 0.0 - self.depth) * -14.0 - (self.vel.y - flow.y) * 5.0) * (1.0 - out * 0.6);
        }
        if on_top && (h.rise < 0.0 || look.y < -0.55 && want > 0.2) {
            // a duck dive: head down, legs up, and their weight drives it under
            a += Vec3::new(ahead.x, -3.4, ahead.z) * 0.9;
        }
        self.vel += a * dt;
        let was = self.at;
        self.at += self.vel * dt;
        let wet = self.at.y < sea;
        if wet != self.wet {
            self.wet = wet;
            hear(Event::Surface(self.vel.y));
        }

        // ---- the floor and the reef: the whole length of the body stays off them
        for (reach, off) in [(0.0, 0.34), (0.80, 0.24), (-0.85, 0.20)] {
            let p = self.at + ahead * reach;
            let f = site.floor(p.x, p.z);
            if p.y < f + off + 0.9 {
                let n = site.normal(p.x, p.z);
                let into = (f - p.y) * n.y + off;
                if into > 0.0 {
                    self.at += n * into;
                    let hit = -self.vel.dot(n);
                    if hit > 0.0 {
                        self.vel += n * hit * 1.05;
                        self.vel -= (self.vel - flow) * 0.02;
                        if hit > 0.9 { hear(Event::Knock(p, hit)) }
                    }
                    // the ground turns the body along itself
                    self.spin += (ahead * reach).cross(n) * into * 26.0 * dt.sqrt();
                }
            }
        }
        // fins near the sand whirl it up
        self.silt += dt * self.effort * push * low * (1.0 - self.share[slot(Stroke::Frog)] * 0.85);
        if self.silt > 0.16 {
            self.silt = 0.0;
            let p = self.at - ahead * 1.15;
            if site.rock(p.x, p.z) < 0.5 {
                hear(Event::Silt(p.with_y(site.floor(p.x, p.z)), self.effort));
            }
        }
        // the current turns one back at the edge of the place
        let far = Vec2::new(self.at.x, self.at.z).length();
        if far > Site::REACH {
            let back = Vec3::new(-self.at.x, 0.0, -self.at.z) / far;
            self.vel += back * (far - Site::REACH) * 0.9 * dt;
        }
        if !self.at.is_finite() {
            self.at = was;
            self.vel = Vec3::ZERO;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swum(d: &mut Diver, s: &Site, h: Hands, seconds: f32) -> Vec<Event> {
        let mut all = Vec::new();
        let from = d.under;
        for k in 0..(seconds / STEP) as usize {
            d.step(s, from + k as f32 * STEP, &h, 1.0, |e| all.push(e));
        }
        all
    }

    #[test]
    fn it_swims_glides_and_turns_with_weight() {
        let s = Site::reef().expect("the reef");
        let mut d = Diver::new(Vec3::new(0.0, -9.0, -110.0), std::f32::consts::FRAC_PI_2);
        let on = Hands { go: Vec2::Y, aim: Vec3::X, ..Default::default() };
        swum(&mut d, &s, on, 5.0);
        let easy = d.vel.x;
        assert!((0.9..1.8).contains(&easy), "{easy} m/s easy");
        swum(&mut d, &s, Hands { sprint: true, ..on }, 5.0);
        let fast = d.vel.x;
        assert!((2.2..3.8).contains(&fast), "{fast} m/s in a sprint");
        // letting go it glides on, and does not stop dead
        swum(&mut d, &s, Hands { aim: Vec3::X, ..Default::default() }, 1.0);
        assert!((0.5..2.4).contains(&d.vel.x), "{} m/s a second later", d.vel.x);
        // turned right round, the way follows the body
        swum(&mut d, &s, Hands { go: Vec2::Y, aim: Vec3::NEG_X, ..Default::default() }, 0.5);
        assert!(d.vel.x > 0.0, "it has weight");
        swum(&mut d, &s, Hands { go: Vec2::Y, aim: Vec3::NEG_X, ..Default::default() }, 4.0);
        assert!(d.vel.x < -0.8 && d.ahead().x < -0.95, "{} {}", d.vel, d.ahead());
        assert!((d.turn * Vec3::Y).y > 0.8, "back up");
    }

    #[test]
    fn a_roll_goes_all_the_way_round() {
        let s = Site::reef().expect("the reef");
        let mut d = Diver::new(Vec3::new(0.0, -9.0, -110.0), 0.0);
        let mut low = 1.0f32;
        for k in 0..240 {
            d.step(&s, k as f32 * STEP, &Hands { go: Vec2::Y, roll: if k == 0 { 1.0 } else { 0.0 }, ..Default::default() }, 1.0, |_| {});
            low = low.min((d.turn * Vec3::Y).y);
        }
        assert!(low < -0.9 && (d.turn * Vec3::Y).y > 0.9 && d.ahead().z > 0.9);
    }

    #[test]
    fn it_dives_from_the_top_and_never_goes_through_the_reef() {
        let s = Site::reef().expect("the reef");
        let mut d = Diver::new(Vec3::new(12.0, -0.2, 20.0), 0.0);
        swum(&mut d, &s, Hands::default(), 4.0);
        assert!(d.depth < 0.6, "it floats, {} m", d.depth);
        swum(&mut d, &s, Hands { go: Vec2::Y, aim: Vec3::new(0.2, -0.9, 0.2), ..Default::default() }, 4.0);
        assert!(d.depth > 2.0, "{} m down", d.depth);
        let mut way = 0.3f32;
        for k in 0..120 * 60 {
            way += 0.004 * ((k as f32) * 0.01).sin();
            let h = Hands { go: Vec2::Y, aim: Vec3::new(way.cos(), -0.5, way.sin()), sprint: k % 900 < 400, ..Default::default() };
            d.step(&s, k as f32 * STEP, &h, 1.0, |_| {});
            assert!(d.at.y > s.floor(d.at.x, d.at.z) + 0.1 && d.vel.length() < 6.0, "{} {}", d.at, d.vel);
        }
    }

    #[test]
    fn air_goes_faster_deep_down() {
        let s = Site::reef().expect("the reef");
        let used = |y: f32| {
            let mut d = Diver::new(Vec3::new(0.0, y, -120.0), 0.0);
            let e = swum(&mut d, &s, Hands::default(), 20.0);
            assert!(e.iter().any(|e| matches!(e, Event::Bubbles(_))));
            TANK - d.air
        };
        let (top, deep) = (used(-3.0), used(-28.0));
        assert!(deep > 2.2 * top, "{top} {deep}");
        // on one breath the sea lifts at the top and pulls below
        let drift = |y: f32| {
            let mut d = Diver::new(Vec3::new(0.0, y, -120.0), 0.0);
            d.scuba = false;
            swum(&mut d, &s, Hands::default(), 10.0);
            d.at.y - y
        };
        assert!(drift(-4.0) > 0.1 && drift(-24.0) < -0.1, "{} {}", drift(-4.0), drift(-24.0));
    }
}
