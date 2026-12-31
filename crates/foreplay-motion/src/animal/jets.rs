// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Squids: fins for going slowly, jets for going fast, either end first.
//!
//! All speeds and sizes go by the length of the mantle, as squids are measured.
//!
//! Measured:
//! - Brief squids of 7 to 9 cm hold their mantle at 23.3 degrees against the
//!   water less 0.70 for each cm/s, their arms at 46.5 less 1.49, their siphon
//!   at 56.9 less 1.69. Their fins beat over 3.4 cm less 0.13 for each cm/s, until
//!   they stay wrapped about the mantle. Over 15.3 cm/s they only go tail first
//!   (9.0 for the smallest), below it either way. They jet 1.6 to 2.2 times a
//!   second and go some half as fast again after a jet as before the next. Water goes in more slowly
//!   than it comes out (Bartol 2001, doi 10.1242/jeb.204.21.3655).
//! - Turning, brief squids of 7 cm jet 2.1 to 2.3 times a second, beat their fins
//!   2.3 to 2.4 times, and turn by 55 to 81 degrees a second, 102 to 164 at most
//!   (Bartol 2022, doi 10.1242/jeb.244151).
//! - Market squids of 12 cm can keep up 0.4 m/s, and jet away at 1.4 m/s, 2.0 at
//!   most. Their mantle narrows from 32 to 19 mm in a hard jet, where it
//!   measures 30 at rest (O'Dor 1988, J Exp Biol 137:421).
//! - Humboldt squids of 80 cm climb at 0.27 m/s, tilted by 51 degrees, and glide
//!   nearly level. They go at some 0.25 m/s along, and at more than 3 m/s in a
//!   hurry; they breathe 0.33 times a second. Their arms are held tightly
//!   together (Gilly 2012, doi 10.1242/jeb.072538).
//! - Veined squids of 58 cm beat their fins about once a second, and go arms first
//!   for as long as tail first, some 9 s at a time (Flaspohler 2019, doi
//!   10.1242/jeb.198226).
//! - The strike of the tentacles: see [`super::arms::strike`].
//!
//! Guessed: the rates between and beyond those sizes run along a power of the
//! length; how much of a cycle the water takes to come out; how a bigger one
//! turns more slowly; how loose the arms hang when it hovers, how each of them
//! drifts, and how they open before a strike. For anything over a metre, and so
//! for a Kraken, all of it.

use super::{Ask, Animal, arms};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::PI;

/// The part of a cycle in which the water comes out, going easily and jetting away.
const OUT: [f32; 2] = [0.42, 0.30];
/// Seconds the arms open for before the tentacles go, for a mantle of 15 cm.
const OPENS: f32 = 0.18;

/// What one squid can do, by the length of its mantle (m).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    /// Jets and beats of its fins a second.
    pub jets: f32,
    pub fins: f32,
    /// Above this it goes tail first only (m/s).
    pub turns_round: f32,
    /// What it can keep up, and how fast it gets away (m/s).
    pub steady: f32,
    pub dash: f32,
    /// How fast it turns at most (radians a second), going easily.
    pub turn: f32,
}

/// Minimum supported squid mantle length (m) to keep scaling ratios finite.
const MIN_LONG: f32 = 1e-4;
/// Fallback squid mantle length (m) when given a non-finite value.
const DEFAULT_LONG: f32 = 0.15;

#[inline]
fn safe_long(long: f32) -> f32 {
    if long.is_finite() {
        long.max(MIN_LONG)
    } else {
        DEFAULT_LONG
    }
}

#[inline]
fn safe_dt(dt: f32) -> f32 {
    if dt.is_finite() && dt > 0.0 { dt } else { 0.0 }
}

impl Rates {
    #[must_use]
    pub fn of(long: f32) -> Self {
        let long = safe_long(long);
        Self {
            // 2.0 at 8 cm and 0.33 at 80 cm
            jets: 2.0 * (long / 0.08).powf(-0.78),
            // 2.35 at 7.2 cm and 1 at 58 cm
            fins: 2.35 * (long / 0.072).powf(-0.41),
            turns_round: 0.153 * (long / 0.08).sqrt(),
            steady: 0.40 * (long / 0.121).sqrt(),
            // 1.4 at 12 cm and 3.5 at 80 cm
            dash: 1.4 * (long / 0.121).powf(0.49),
            turn: 133.0f32.to_radians() * (long / 0.072).powf(-0.5),
        }
    }
}

/// How it holds itself now.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    /// How far through a wave its fins are, how high they beat (radians), and how
    /// far they are wrapped about the mantle, 0 to 1.
    pub wave: f32,
    pub beat: f32,
    pub wrap: f32,
    /// Half as thick as the mantle is, against rest.
    pub wide: f32,
    /// How far its siphon points to its belly from straight ahead (radians).
    /// Over a quarter turn it points back.
    pub aim: f32,
    /// How far all arms hang to the belly, and to its left, in radians.
    pub sag: f32,
    pub side: f32,
    /// 0 for arms that hang loose, 1 for arms held together in a cone.
    pub tight: f32,
    /// How far they are open to strike, 0 to 1.
    pub flare: f32,
    /// How each arm and tentacle drifts of its own: left and up, radians at its tip.
    pub drift: [Vec2; 10],
    /// How much longer the tentacles are than their skin says: -0.3 drawn in.
    pub strike: f32,
}

/// One squid.
#[derive(Clone, Debug)]
pub struct Squid {
    /// The length of its mantle (m).
    pub long: f32,
    /// Where the middle of it is, how it goes (m/s), and how it is turned: at rest its
    /// arms point down and its back along +Z.
    pub at: Vec3,
    pub vel: Vec3,
    pub turn: Quat,
    rates: Rates,
    /// How it wants to go, eased, and how it is turning.
    want: Vec3,
    spin: Vec3,
    /// Speed against the one at which it goes tail first, eased.
    pace: f32,
    /// 1 going arms first, -1 tail first, and eased.
    first: f32,
    led: f32,
    /// How hard it jets away, eased.
    rush: f32,
    cycle: f32,
    wave: f32,
    time: f32,
    /// Seconds since it was told to strike.
    struck: Option<f32>,
    own: f32,
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let span = b - a;
    if !span.is_finite() || span.abs() < 1e-6 {
        return f32::from(u8::from(x >= b));
    }
    let t = ((x - a) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Turned so that its arms point along `arms` with its back up.
fn facing(arms: Vec3) -> Quat {
    let y = -arms.normalize_or(Vec3::Z);
    let z = (Vec3::Y - y * y.y).normalize_or(Vec3::X);
    Quat::from_mat3(&bevy_math::Mat3::from_cols(y.cross(z), y, z))
}

impl Squid {
    /// `yaw` says where its arms point, 0 for +Z; `own` 0 to 1 makes it unlike others.
    #[must_use]
    pub fn new(long: f32, at: Vec3, yaw: f32, own: f32) -> Self {
        let long = safe_long(long);
        let at = if at.is_finite() { at } else { Vec3::ZERO };
        let yaw = if yaw.is_finite() { yaw } else { 0.0 };
        let own = if own.is_finite() { own } else { 0.0 };
        let turn = facing(Quat::from_rotation_y(yaw) * Vec3::Z);
        Self { long, at, vel: Vec3::ZERO, turn, rates: Rates::of(long), want: Vec3::ZERO, spin: Vec3::ZERO, pace: 0.0, first: 1.0, led: 1.0, rush: 0.0, cycle: own.rem_euclid(1.0), wave: (own * 7.0).rem_euclid(1.0), time: own * 1000.0, struck: None, own }
    }

    #[must_use]
    pub fn rates(&self) -> Rates {
        self.rates
    }

    /// Where its arms point.
    #[must_use]
    pub fn ahead(&self) -> Vec3 {
        self.turn * Vec3::NEG_Y
    }

    /// Where its mouth is: it turns about a place nearly halfway along its mantle.
    #[must_use]
    pub fn mouth(&self) -> Vec3 {
        self.at + self.ahead() * 0.45 * self.long
    }

    /// Let the tentacles go. No while it is still striking.
    pub fn strike(&mut self) -> bool {
        let can = self.struck.is_none();
        if can {
            self.struck = Some(0.0);
        }
        can
    }

    /// How much slower than one of 15 cm.
    fn slow(&self) -> f32 {
        (safe_long(self.long) / 0.15).sqrt()
    }

    /// How steep it holds mantle, arms and siphon against its way, in radians.
    /// A brief squid sinks and has to; a Humboldt squid lies level.
    fn tilts(&self) -> [f32; 3] {
        let w = self.pace;
        let sinks = (1.0 - (safe_long(self.long) / 0.08).max(1.0).log10()).max(0.0);
        [(23.3 - 10.7 * w).max(2.0) * sinks, (46.5 - 22.8 * w).max(2.0) * sinks, (56.9 - 25.9 * w).max(0.0) * (0.4 + 0.6 * sinks)].map(f32::to_radians)
    }

    /// The part of its cycle in which water comes out.
    fn out(&self) -> f32 {
        OUT[0] + (OUT[1] - OUT[0]) * self.rush
    }

    /// On by `dt`: go at `go` (m/s), its arms to `face` if it can. `hurry` jets away.
    pub fn go(&mut self, dt: f32, go: Vec3, face: Option<Vec3>, hurry: bool) {
        let dt = safe_dt(dt);
        if dt == 0.0 {
            return;
        }
        let go = if go.is_finite() { go } else { Vec3::ZERO };
        let face = face.filter(|f| f.is_finite());
        let long = safe_long(self.long);
        let r = self.rates;
        self.time += dt;
        self.rush += (f32::from(u8::from(hurry)) - self.rush) * (1.0 - (-4.0 * r.jets.max(0.3) * dt).exp());
        let top = r.steady + (r.dash - r.steady) * self.rush;
        let go = go.clamp_length_max(if hurry { r.dash } else { r.steady });
        let soft = 1.0 - (-3.0 * r.jets.max(0.3) * (1.0 + self.rush) * dt).exp();
        self.want += (go - self.want) * soft;
        let speed = self.want.length();
        // No faster in how it holds itself than in how it goes.
        self.pace += ((speed / r.turns_round).min(2.2) - self.pace) * (1.0 - (-6.0 * r.jets.max(0.3) * dt).exp());
        let pace = self.pace;

        // Which end goes first, and where that puts its arms.
        let way = self.want.normalize_or(Vec3::ZERO);
        let ahead = self.ahead();
        let goes = smooth(0.05, 0.25, pace);
        let look = face.map(|f| (f - self.at).normalize_or(ahead));
        if pace > 1.0 || hurry && pace > 0.3 {
            self.first = -1.0;
        } else if pace < 0.8 && goes > 0.0 {
            let side = way.dot(look.unwrap_or(ahead));
            // It does not turn round for nothing.
            if side * self.first < -0.2 {
                self.first = side.signum();
            }
        }
        let [lifts, ..] = self.tilts();
        let level = look.unwrap_or(ahead);
        let level = level.with_y(level.y.clamp(-0.5, 0.5) * f32::from(u8::from(face.is_some())));
        let lead = level.normalize_or(Vec3::Z).lerp(way * self.first, goes).normalize_or(ahead);
        // The end that goes first is the higher one.
        let steep = (lead.y.clamp(-1.0, 1.0).asin() + lifts * self.first).clamp(-1.36, 1.36);
        let flat = lead.with_y(0.0).normalize_or(ahead.with_y(0.0).normalize_or(Vec3::Z));
        let to = facing(flat * steep.cos() + Vec3::Y * steep.sin());
        let mut off = to * self.turn.inverse();
        if off.w < 0.0 {
            off = -off;
        }
        let quick = r.turn * (1.0 + 2.5 * self.rush);
        // Critically damped spring (exact closed-form: unconditionally stable for any dt/w).
        let w = quick * std::f32::consts::E / PI;
        let err = -off.to_scaled_axis();
        let push = self.spin + w * err;
        let decay = (-w * dt).exp();
        self.spin = (self.spin - w * push * dt) * decay;
        let next_err = (err + push * dt) * decay;
        self.turn = (Quat::from_scaled_axis(next_err - err) * self.turn).normalize();
        self.led += (self.first - self.led) * (1.0 - (-2.0 * r.fins * dt).exp());

        // Jets push and the water slows it; fins push all the time.
        let rate = r.jets * (1.0 + 0.8 * self.rush);
        self.cycle = (self.cycle + rate * dt).rem_euclid(1.0);
        let out = self.out();
        let jet = if self.cycle < out { PI / (2.0 * out) * (PI * self.cycle / out).sin() } else { 0.0 };
        let share = 0.45 + 0.55 * smooth(0.2, 1.6, pace);
        let push = self.want * (1.0 - share + share * jet);
        let glides = (0.85 / rate).max(1e-4);
        self.vel += (push - self.vel) * (dt / glides).min(1.0);
        self.at += self.vel * dt;
        debug_assert!(speed <= top.max(r.dash) * 1.01);

        self.wave = (self.wave + self.led * r.fins * dt).rem_euclid(1.0);
        if let Some(t) = &mut self.struck {
            *t += dt / (long / 0.15).sqrt();
            if *t > OPENS + 1.4 {
                self.struck = None;
            }
        }
    }

    /// Half as thick as its mantle is, against rest.
    #[must_use]
    pub fn wide(&self) -> f32 {
        let out = self.out();
        let c = self.cycle;
        let full = if c < out { 1.0 - smooth(0.0, out, c) } else { smooth(out, 1.0, c) };
        // Easily it goes 5 % either way, in a hard jet from 1.07 to 0.63.
        let (low, high) = (0.95 + (0.63 - 0.95) * self.rush, 1.05 + 0.02 * self.rush);
        low + (high - low) * full
    }

    #[must_use]
    pub fn held(&self) -> Held {
        let pace = self.pace;
        let [mantle, arm, siphon] = self.tilts();
        let back = 0.5 + 0.5 * self.led;
        let tight = smooth(0.15, 0.9, pace).max(self.rush);
        // What turns it leaves the arms behind.
        let spin = self.turn.inverse() * self.spin / self.rates.turn;
        let (t, loose) = (self.time / self.slow(), 0.22 - 0.18 * tight);
        let drift = std::array::from_fn(|k| {
            let k = k as f32 + 10.0 * self.own;
            let one = |a: f32, b: f32| (t * a * (1.0 + 0.13 * (k * 1.7).sin()) + k * b).sin();
            Vec2::new(0.6 * one(0.83, 2.4) + 0.4 * one(1.37, 5.1), 0.6 * one(0.71, 3.7) + 0.4 * one(1.21, 1.3)) * loose
        });
        let (flare, strike) = self.struck.map_or((0.0, -0.3), |t| {
            let out = arms::strike(t - OPENS) / 0.69;
            (smooth(0.0, OPENS, t) * (1.0 - smooth(OPENS + 0.15, OPENS + 0.8, t)), -0.3 + 0.99 * out)
        });
        Held {
            wave: self.wave,
            // 3.4 cm up and down with fins some 2 cm wide, and less as it goes faster
            beat: 0.9 * (1.0 - 0.58 * pace).clamp(0.12, 1.0) * (1.0 - self.rush),
            wrap: smooth(1.2, 1.9, pace).max(self.rush),
            wide: self.wide(),
            // Tail first it points past the arms, arms first it is bent back.
            aim: (siphon - mantle).max(0.0) * (1.0 - back) + (2.4 - 0.3 * mantle) * back,
            sag: (arm - mantle) * (1.0 - 1.3 * back) + 0.10 * spin.x.clamp(-1.5, 1.5),
            side: 0.45 * spin.z.clamp(-1.5, 1.5),
            tight,
            flare,
            drift,
            strike,
        }
    }
}

impl Animal for Squid {
    fn step(&mut self, dt: f32, ask: Ask) {
        let place = if ask.place.is_finite() { ask.place } else { self.at };
        let off = place - self.at;
        let top = if ask.hurry { self.rates.dash } else { 0.6 * self.rates.steady };
        // It slows down over the length it needs to.
        let go = off * (0.8 * self.rates.jets).min(top / off.length().max(1e-3));
        self.go(dt, go, None, ask.hurry && off.length() > 2.0 * safe_long(self.long));
    }

    fn joints(&self) -> Vec<(Quat, Vec3)> {
        vec![(self.turn, self.at)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 240.0;

    #[test]
    fn it_jets_and_beats_as_measured() {
        for (long, jets, fins) in [(0.072, 2.2, 2.35), (0.58, 0.43, 1.0), (0.80, 0.33, 0.87)] {
            let r = Rates::of(long);
            assert!((r.jets / jets - 1.0).abs() < 0.08 && (r.fins / fins - 1.0).abs() < 0.08, "{long}: {r:?}");
        }
        let (small, big) = (Rates::of(0.121), Rates::of(0.80));
        assert!((small.dash - 1.4).abs() < 0.01 && (3.0..4.0).contains(&big.dash));
    }

    #[test]
    fn it_goes_where_it_is_told_and_faster_after_each_jet() {
        for long in [0.08, 0.15, 0.75, 10.0] {
            let mut s = Squid::new(long, Vec3::ZERO, 0.3, 0.4);
            let r = s.rates();
            let go = Vec3::new(1.0, 0.1, 0.4).normalize() * 0.9 * r.steady;
            let all = (12.0 / r.jets / DT) as usize;
            let (mut low, mut high, mut from) = (f32::MAX, 0.0f32, Vec3::ZERO);
            for i in 0..2 * all {
                s.go(DT, go, None, false);
                if i == all {
                    from = s.at;
                }
                if i > all {
                    (low, high) = (low.min(s.vel.length()), high.max(s.vel.length()));
                }
            }
            let mean = (s.at - from).length() / (all as f32 * DT);
            assert!((mean / go.length() - 1.0).abs() < 0.1, "{long}: {mean}");
            assert!((1.4..2.8).contains(&(high / low)), "{long}: {low} to {high}");
            assert!(s.ahead().dot(go.normalize()) < -0.95, "fast it goes tail first");
        }
    }

    #[test]
    fn slowly_it_goes_with_its_arms_to_what_it_looks_at() {
        for long in [0.15, 0.75] {
            let mut s = Squid::new(long, Vec3::ZERO, 2.0, 0.1);
            let prey = Vec3::Z * 100.0;
            for _ in 0..(40.0 / s.rates().turn / DT) as usize {
                s.go(DT, Vec3::Z * 0.6 * s.rates().turns_round, Some(prey), false);
            }
            assert!(s.ahead().z > 0.9, "{}", s.ahead());
        }
    }

    #[test]
    fn nothing_about_it_jumps() {
        for long in [0.08, 0.75, 10.0] {
            let mut s = Squid::new(long, Vec3::ZERO, 0.0, 0.7);
            let r = s.rates();
            let mut last: Option<(Held, Quat, Vec3)> = None;
            let one = (6.0 / r.jets / DT) as usize;
            for i in 0..8 * one {
                let (go, hurry) = match i / one {
                    0 => (Vec3::ZERO, false),
                    1 => (Vec3::X * r.turns_round * 0.5, false),
                    2 => (Vec3::X * r.steady, false),
                    3 => (Vec3::new(0.3, 0.6, -1.0) * r.steady, false),
                    4 => (Vec3::Z * r.dash, true),
                    5 => (Vec3::NEG_Z * r.turns_round * 0.6, false),
                    _ => (Vec3::ZERO, false),
                };
                if i == 6 * one {
                    s.strike();
                }
                s.go(DT, go, None, hurry);
                let now = s.held();
                if let Some((was, turn, at)) = last {
                    // For each jet's time.
                    let per = DT * r.jets.max(0.3);
                    for (what, a, b) in [("beat", was.beat, now.beat), ("wrap", was.wrap, now.wrap), ("wide", was.wide, now.wide), ("aim", was.aim, now.aim), ("sag", was.sag, now.sag), ("side", was.side, now.side), ("tight", was.tight, now.tight)] {
                        assert!((a - b).abs() < 12.0 * per, "{long}: {what} from {a} to {b} in step {i}");
                    }
                    assert!(turn.angle_between(s.turn) < 5.0 * r.turn * DT, "{long}: turns too fast in step {i}");
                    assert!(at.distance(s.at) < 1.6 * r.dash * DT);
                }
                last = Some((now, s.turn, s.at));
            }
        }
    }

    #[test]
    fn it_strikes_once_and_draws_its_tentacles_in_again() {
        let mut s = Squid::new(0.15, Vec3::ZERO, 0.0, 0.0);
        assert!(s.strike() && !s.strike());
        let mut far = f32::MIN;
        for _ in 0..600 {
            s.go(DT, Vec3::ZERO, None, false);
            far = far.max(s.held().strike);
        }
        assert!(far > 0.6 && (s.held().strike + 0.3).abs() < 0.01 && s.strike());
    }

    #[test]
    fn guards_degenerate_lengths_and_non_finite_steps() {
        for long in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e-8, 1.0] {
            let r = Rates::of(long);
            for v in [r.jets, r.fins, r.turns_round, r.steady, r.dash, r.turn] {
                assert!(v.is_finite() && v > 0.0, "long={long}: {r:?}");
            }
            for dt in [0.0, -1.0, f32::NAN, 1.0 / 120.0, 0.25] {
                let mut s = Squid::new(long, Vec3::ZERO, 0.25, 0.4);
                s.strike();
                s.go(dt, Vec3::new(0.5, 0.2, 0.4), Some(Vec3::Z * 10.0), true);
                s.step(dt, Ask { place: Vec3::new(2.0, 0.5, 1.0), hurry: true });
                let h = s.held();
                assert!(s.at.is_finite() && s.vel.is_finite() && s.turn.is_finite(), "long={long} dt={dt}");
                assert!(h.wave.is_finite() && h.beat.is_finite() && h.wide.is_finite() && h.strike.is_finite());
                assert!(h.drift.iter().all(|d| d.is_finite()), "long={long} dt={dt}");
            }
        }
    }
}
