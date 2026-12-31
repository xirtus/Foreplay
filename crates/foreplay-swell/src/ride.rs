// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A board on the wave.
//!
//! The board is pushed by the water the tank worked out: the flow runs up the
//! face at metres a second, the hull slides along its length and holds against
//! it sideways, gravity pulls down the slope. Trim, stall, pump, snap and air
//! all come out of that. The wave never pulls the board anywhere.

use crate::sheet::{LIP, TROUGH};
use crate::wave::{Spot, Wave, ease};
use bevy_math::{Quat, Vec3};
use foreplay_motion::surf::{CLIMB, POP_UP};

const GRAVITY: f32 = 9.81;
/// The body is stepped this often.
pub const STEP: f32 = 1.0 / 120.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controls {
    /// Turn: 1 up the face, -1 down it.
    pub steer: f32,
    /// Bend and stretch for speed.
    pub pump: bool,
    /// Weight on the tail: slows down.
    pub stall: f32,
    /// Low, for the tube.
    pub tuck: bool,
    /// Jump off the lip.
    pub pop: bool,
    /// Hold the rail in the air.
    pub grab: bool,
    /// Turn in the air.
    pub spin: f32,
}

impl Controls {
    /// How to hold the rail to go at `speed` along the crest and `climb` up the face (m/s).
    /// The hull goes the way it points through the water, and the water runs up the face,
    /// so the nose has to point lower than the way the board is to go.
    #[must_use]
    pub fn line(r: &Ride, speed: f32, climb: f32) -> Self {
        let n = r.spot.normal;
        let slow = speed - r.vel.x;
        let aim = (Vec3::X * speed + r.spot.up * climb - r.spot.flow).normalize_or(r.nose);
        let aim = (aim - n * aim.dot(n)).normalize_or(r.nose);
        let up_face = r.spot.up.dot(r.nose.cross(n)).signum();
        let turn = r.nose.cross(aim).dot(n);
        Self { steer: (-turn * up_face * 3.2).clamp(-1.0, 1.0), stall: (-slow * 0.6).clamp(0.0, 1.0), pump: slow > 0.6, ..Default::default() }
    }

    /// What a player's hands ask for, made into what the board needs. `steer` and `go` run
    /// from -1 to 1: up or down the face, faster or slower than the curl.
    #[must_use]
    pub fn hands(r: &Ride, w: &Wave, steer: f32, go: f32, tuck: bool, pop: bool, grab: bool) -> Self {
        if r.state == State::Paddle {
            return Self { steer: go, pop, ..Default::default() };
        }
        if r.state != State::Water {
            return Self { spin: steer, steer, pop, grab, ..Default::default() };
        }
        let speed = w.peel + 0.3 + 3.2 * go;
        // let go, the board finds its own line low on the face
        let rest = ((r.rung - 143.0) * 0.16).clamp(-2.5, 2.5);
        let climb = rest * (1.0 - steer.abs()) + steer * 8.5;
        Self { tuck: tuck || r.tube > 0.2, pop, grab, ..Self::line(r, speed, climb) }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    #[default]
    Water,
    Air,
    /// Off the board and held under by the wave.
    Down,
    /// Back at the surface, on the way to the board.
    Swim,
    /// Lying on the board: getting on it, then paddling for the wave.
    Paddle,
}

/// What just happened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    /// Came out of the tube after this many seconds in it.
    Tube(f32),
    /// A hard turn; how hard (m/s²).
    Snap(f32),
    TookOff,
    /// The wave has the board: hands down and up on the feet.
    Caught,
    /// Landed clean: seconds in the air, whole turns spun, held the rail.
    Landed { air: f32, turns: f32, grab: bool },
    Fell,
}

#[derive(Clone, Debug)]
pub struct Ride {
    pub state: State,
    pub at: Vec3,
    /// In the world that walks along with the crest line, like [`Spot::flow`].
    pub vel: Vec3,
    /// Way the nose points and the deck faces.
    pub nose: Vec3,
    pub up: Vec3,
    /// Where on the wave the board lies.
    pub rung: f32,
    pub spot: Spot,
    /// Seconds in this state.
    pub held: f32,
    /// How far the body is bent, 0 to 1.
    pub crouch: f32,
    /// How far over the board is on its rail (rad); up the face is over 0.
    pub lean: f32,
    /// Seconds in the tube, 0 outside.
    pub tube: f32,
    /// Sideways push of the water on the hull (m/s²).
    pub push: f32,
    /// How deep the body is held under (m), 0 at the surface.
    pub under: f32,
    /// Where the loose board floats, at the end of its leash.
    pub loose: Vec3,
    /// Turned in this flight (rad).
    pub spun: f32,
    pub grabbed: bool,
    /// How far onto the board they have climbed, and how far up on their feet, 0 to 1.
    pub on: f32,
    pub rise: f32,
    /// The water of the face beside the rider, at the height of the hips.
    pub wall: Vec3,
    /// Waves so far; one more and the ride goes on somewhere else.
    pub waves: u32,
    bite: f32,
    snap: f32,
    drowned: f32,
    out: f32,
    pumped: f32,
    light: f32,
}

/// Metres of leash between the ankle and the board.
const LEASH: f32 = 2.6;
/// Metres from the middle of the board to the hips of somebody who holds on to its tail.
const TAIL: f32 = 1.02;
/// Seconds on the belly before the next wave.
const CATCH: f32 = 1.6;
/// Seconds of [`State::Paddle`] after which the wave to catch is there.
pub const OUT: f32 = CLIMB + CATCH;
/// Seconds of getting the breath back before the swim to the board.
pub const REST: f32 = 1.1;

impl Ride {
    /// Up and riding, `ahead` metres in front of the curl.
    #[must_use]
    pub fn start(w: &Wave, t: f32, ahead: f32) -> Self {
        let x = w.peel * t + ahead;
        let rung = Self::rung_at(w, x, t, 0.45);
        let spot = w.spot(x, rung, t);
        let nose = (Vec3::X + spot.up * -0.25).normalize();
        Self {
            state: State::Water,
            at: spot.at,
            vel: Vec3::new(w.peel * 1.0, 0.0, 0.0),
            nose: (nose - spot.normal * nose.dot(spot.normal)).normalize(),
            up: spot.normal,
            rung,
            spot,
            held: 0.0,
            crouch: 0.2,
            lean: 0.0,
            tube: 0.0,
            push: 0.0,
            spun: 0.0,
            grabbed: false,
            on: 1.0,
            rise: 1.0,
            wall: spot.at,
            waves: 0,
            bite: 0.0,
            snap: 0.0,
            drowned: 0.0,
            out: 0.0,
            pumped: 0.0,
            light: 0.0,
            under: 0.0,
            loose: spot.at,
        }
    }

    /// Lying on the board in front of a wave that comes, paddling for the beach and a
    /// little down the line.
    #[must_use]
    pub fn paddle(w: &Wave, t: f32) -> Self {
        let mut r = Self::start(w, t, 46.0);
        r.state = State::Paddle;
        (r.rise, r.crouch, r.held) = (0.0, 1.0, OUT);
        r.at.z = 13.5;
        r.rung = w.nearest(r.at, t, None);
        r.spot = w.spot(r.at.x, r.rung, t);
        (r.at, r.up, r.loose) = (r.spot.at, r.spot.normal, r.spot.at);
        let nose = Vec3::new(0.30, 0.0, 1.0);
        r.nose = (nose - r.up * nose.dot(r.up)).normalize();
        r.vel = r.spot.flow + r.nose * 1.6;
        r
    }

    /// The rung a share of the way up the open face at `x`.
    #[must_use]
    pub fn rung_at(w: &Wave, x: f32, t: f32, share: f32) -> f32 {
        let share = if share.is_finite() { share } else { 0.5 };
        let (row0, row1, fa, sy, _, _) = w.section_rows(x, t);
        let f0 = 1.0 - fa;
        let y_at = |r: usize| (row0[r].y * f0 + row1[r].y * fa) * sy;
        let (low, high) = (y_at(TROUGH), y_at(LIP));
        let want = low + (high - low) * share;
        (LIP..=TROUGH).rev().find(|&r| y_at(r) >= want).unwrap_or(TROUGH) as f32
    }

    /// Metres ahead of the curl.
    #[must_use]
    pub fn ahead(&self, w: &Wave, t: f32) -> f32 {
        self.at.x - w.peel * t
    }

    /// Height of the crest here.
    fn top(&self, w: &Wave, t: f32) -> f32 {
        w.point(self.at.x, crate::sheet::CREST as f32, t).y
    }

    /// Is there a roof of water over the rider?
    #[must_use]
    pub fn roofed(&self, w: &Wave, t: f32) -> bool {
        let age = w.age(self.at.x, t);
        if age < 0.25 || age > w.sheet.to - 1.0 {
            return false;
        }
        let head = self.at + self.up * 0.8;
        let (row0, row1, fa, sy, sz, bz) = w.section_rows(self.at.x, t);
        let f0 = 1.0 - fa;
        let yz = |r: usize| ((row0[r].y * f0 + row1[r].y * fa) * sy, (row0[r].x * f0 + row1[r].x * fa) * sz + bz);
        let mut last = yz(LIP - 8);
        (LIP - 7..TROUGH).step_by(2).any(|r| {
            let p = yz(r);
            let over = (last.1 - head.z) * (p.1 - head.z) <= 0.0 && last.0.min(p.0) > head.y;
            last = p;
            over
        })
    }

    pub fn step(&mut self, w: &Wave, t: f32, c: &Controls, mut say: impl FnMut(Event)) {
        if !t.is_finite() {
            return;
        }
        let clean = |v: f32| if v.is_finite() { v } else { 0.0 };
        let c = &Controls { steer: clean(c.steer), stall: clean(c.stall), spin: clean(c.spin), ..*c };
        let dt = STEP;
        self.held += dt;
        match self.state {
            State::Water => self.slide(w, t, c, dt, &mut say),
            State::Air => self.fly(w, t, c, dt, &mut say),
            State::Down | State::Swim => self.swim(w, t, c, dt),
            State::Paddle if self.on < 1.0 || self.held < OUT => self.climb(w, t, dt),
            State::Paddle => self.lie(w, t, c, dt, &mut say),
        }
        // the tube counts while the roof is there; a gap of a moment does not end it
        if self.dry() && self.roofed(w, t) {
            self.tube += dt;
            self.out = 0.0;
        } else if self.tube > 0.0 {
            self.out += dt;
            if self.out > 0.5 || !self.dry() {
                if self.tube > 0.5 && self.dry() {
                    say(Event::Tube(self.tube));
                }
                self.tube = 0.0;
            }
        }
    }

    /// On the board, on the water or over it.
    #[must_use]
    pub fn dry(&self) -> bool {
        matches!(self.state, State::Water | State::Air)
    }

    /// How long the wave holds a body under: a tall one longer.
    #[must_use]
    pub fn pinned(w: &Wave) -> f32 {
        1.5 * w.tall.clamp(0.6, 2.0)
    }

    /// How the wave goes on without somebody it let go: out of its foam and into the quiet water behind.
    fn left(&self, w: &Wave) -> Vec3 {
        Vec3::NEG_Z * w.pace() * 0.85 * ease(-24.0, -14.0, self.at.z)
    }

    /// Rolled along by the broken water, let go, up to the surface, and to the board.
    fn swim(&mut self, w: &Wave, t: f32, c: &Controls, dt: f32) {
        let held = self.state == State::Down && self.held < Self::pinned(w);
        // the wave takes the body along while it holds it, and then goes on without it
        let along = if held { Vec3::new(w.peel * 0.35, 0.0, 0.6) } else { self.left(w) };
        let to_board = (self.loose - self.at).with_y(0.0);
        let stroke = if self.state == State::Swim && self.held > REST { to_board.normalize_or_zero() * (to_board.length() - 0.3).clamp(0.0, 1.3) } else { Vec3::ZERO };
        self.vel += (along + stroke - self.vel) * dt * 1.8;
        self.vel.y = 0.0;
        self.at += self.vel * dt;
        self.rung = w.nearest(self.at, t, None);
        self.spot = w.spot(self.at.x, self.rung, t);
        self.tube = 0.0;
        if self.state == State::Down {
            // down with the wave, then up by itself, and faster for somebody who swims
            let rate = if held { (1.7 - self.under) * 1.6 } else { -0.75 - 0.95 * c.steer.max(0.0) };
            self.under = (self.under + rate * dt).max(0.0);
            if !held && self.under <= 0.0 {
                self.state = State::Swim;
                self.held = 0.0;
            }
        }
        let top = self.spot.at.y - self.under;
        self.at.y += (top - self.at.y) * (dt * 7.0).min(1.0);
        self.up = self.up.lerp(Vec3::Y, dt * 3.0).normalize_or(Vec3::Y);
        let way = if stroke.length() > 0.2 { stroke } else { self.nose };
        self.nose = self.nose.lerp(way.with_y(0.0).normalize_or(Vec3::X), dt * 2.5).normalize_or(Vec3::X);
        // the board bobs up and drifts until the leash is tight
        let gone = (self.loose - self.at).with_y(0.0);
        self.loose += (along + Vec3::new(0.5, 0.0, 0.7)) * dt * f32::from(u8::from(self.state == State::Down));
        self.loose += along * dt * f32::from(u8::from(self.state == State::Swim));
        self.loose -= gone.normalize_or_zero() * (gone.length() - LEASH).max(0.0) * (dt * 8.0).min(1.0);
        let float = w.spot(self.loose.x, w.nearest(self.loose, t, None), t).at.y;
        self.loose.y += (float - self.loose.y) * (dt * 4.0).min(1.0);
        let there = to_board.length() < TAIL + 0.03 || self.held > 6.0;
        if self.state == State::Swim && self.held > REST && there {
            self.state = State::Paddle;
            (self.held, self.on, self.rise) = (0.0, 0.0, 0.0);
            self.at = self.loose;
        }
    }

    /// Onto the board and a few strokes to get the breath back; then the next wave comes.
    fn climb(&mut self, w: &Wave, t: f32, dt: f32) {
        self.on = (self.held / CLIMB).min(1.0);
        let along = self.left(w) + self.nose * 1.4 * ease(0.8, 1.0, self.on);
        self.vel += (along - self.vel) * dt * 1.8;
        self.at += self.vel * dt;
        self.rung = w.nearest(self.at, t, None);
        self.spot = w.spot(self.at.x, self.rung, t);
        self.at.y += (self.spot.at.y - self.at.y) * (dt * 7.0).min(1.0);
        self.vel.y = 0.0;
        self.up = self.up.lerp(self.spot.normal, dt * 3.0).normalize_or(Vec3::Y);
        self.nose = (self.nose - self.up * self.nose.dot(self.up)).normalize_or(self.nose);
        self.loose = self.at;
        if self.held + dt >= OUT {
            let waves = self.waves + 1;
            *self = Self::paddle(w, t + dt);
            self.waves = waves;
        }
    }

    /// Paddles for the wave. Its slope takes the board; then the hands go down.
    fn lie(&mut self, w: &Wave, t: f32, c: &Controls, dt: f32, say: &mut impl FnMut(Event)) {
        let long = (self.vel - self.spot.flow).dot(self.nose);
        // arms make two metres a second and nothing above that
        self.vel += self.nose * (1.9 * (1.0 - long / 2.3)).max(0.0) * dt;
        let aim = Vec3::new(0.30 + 0.25 * c.steer.clamp(-1.0, 1.0), 0.0, 1.0);
        let turn = self.nose.cross(aim).dot(self.up).clamp(-0.5, 0.5);
        self.nose = Quat::from_axis_angle(self.up, turn * dt) * self.nose;
        self.slide(w, t, &Controls::default(), dt, say);
        self.crouch = 1.0;
        let steep = 1.0 - self.up.y;
        if self.state == State::Paddle && long > 3.2 && (steep > 0.10 || c.pop) {
            self.state = State::Water;
            self.held = 0.0;
            say(Event::Caught);
        } else if self.rung < crate::sheet::CREST as f32 + 6.0 {
            // it went through under them: there is always another one
            let waves = self.waves + 1;
            *self = Self::paddle(w, t + dt);
            self.waves = waves;
        }
    }

    /// Off the board.
    pub fn fall(&mut self, say: &mut impl FnMut(Event)) {
        if self.dry() {
            self.state = State::Down;
            self.held = 0.0;
            self.under = 0.0;
            (self.on, self.rise) = (0.0, 0.0);
            self.loose = self.at;
            say(Event::Fell);
        }
    }

    fn slide(&mut self, w: &Wave, t: f32, c: &Controls, dt: f32, say: &mut impl FnMut(Event)) {
        let s = w.spot(self.at.x, self.rung, t);
        let n = s.normal;
        if self.state == State::Water {
            self.rise = (self.rise + dt / POP_UP).min(1.0);
        }
        // nobody turns before they stand, and then not at once
        let stands = ease(0.60, 1.0, self.rise);
        let c = &Controls { steer: c.steer * stands, pop: c.pop && self.rise >= 1.0, stall: c.stall * stands, pump: c.pump && self.rise >= 1.0, ..*c };
        let mut nose = (self.nose - n * self.nose.dot(n)).normalize_or(Vec3::X);
        let across = nose.cross(n);
        let through = self.vel - s.flow;
        let (long, side) = (through.dot(nose), through.dot(across));
        let fast = through.length();

        // the hull slides on its length and bites sideways, harder on its rail
        let bend = if c.tuck { 0.85 } else if c.pump { 0.5 + 0.5 * (self.held * 9.0).sin() } else { 0.25 + 0.35 * c.steer.abs() };
        self.crouch += (bend - self.crouch) * (dt / 0.10).min(1.0);
        let grip = 1.0 + 0.45 * self.lean.abs();
        let bite = -side * (1.5 + 0.42 * fast) * grip;
        self.bite = bite.clamp(-38.0, 38.0);
        let drag = long * long.abs() * (0.0125 + 0.05 * c.stall.clamp(0.0, 1.0) - if c.tuck { 0.002 } else { 0.0 }) + 0.08 * long;
        let mut push = across * self.bite - nose * drag;
        // stretching up against a face that curves pushes the board on
        let slope = 1.0 - n.y;
        if c.pump {
            self.pumped = (self.pumped + dt * 2.0).min(1.0);
        } else {
            self.pumped = (self.pumped - dt).max(0.0);
        }
        push += nose * 3.4 * self.pumped * slope.clamp(0.0, 1.0);
        let pull = Vec3::NEG_Y * GRAVITY;
        self.vel += (push + pull - n * pull.dot(n)) * dt;
        self.push = self.bite;

        // the rail turns it, more with speed
        let up_face = s.up.dot(across).signum();
        let rate = c.steer.clamp(-1.0, 1.0) * 3.3 * ease(1.0, 9.0, fast) * (1.0 + 0.4 * c.stall);
        // a hull left alone swings its nose into the flow
        let along = through.normalize_or(nose);
        let vane = nose.cross(along).dot(n) * 1.6 * (1.0 - 0.7 * c.steer.abs());
        nose = Quat::from_axis_angle(n, (-rate * up_face + vane) * dt) * nose;
        self.lean += ((c.steer * 0.62 * ease(1.0, 8.0, fast)).clamp(-0.8, 0.8) - self.lean) * (dt / 0.13).min(1.0);
        let hard = self.bite.abs();
        if hard > 21.0 && self.held > 0.6 {
            self.snap = self.snap.max(hard);
        } else if self.snap > 0.0 && hard < 12.0 {
            say(Event::Snap(self.snap));
            self.snap = 0.0;
        }

        // on with the water; the face lifts or drops away under the hull
        self.at += self.vel * dt;
        let next = w.nearest(self.at, t + dt, Some(self.rung));
        let to = w.spot(self.at.x, next, t + dt);
        let rise = (to.at - w.point(self.at.x, next, t)).dot(to.normal) / dt;
        let into = self.vel.dot(to.normal) - rise;
        let hold = -into / dt + GRAVITY * to.normal.y;
        let off = (self.at - to.at).dot(to.normal);
        let suck = 9.0 + 26.0 * (1.0 - ease(0.35, 0.9, self.at.y / (self.top(w, t)).max(0.5))) + 12.0 * f32::from(u8::from(c.tuck));
        self.light = if hold < -suck && off > 0.0 && fast > 5.0 { self.light + dt } else { 0.0 };
        let leaves = self.light > 0.04 && self.rise >= 1.0;
        let jumps = c.pop && self.held > 0.35 && (next < LIP as f32 + 34.0 || slope > 0.35);
        if leaves || jumps {
            self.state = State::Air;
            self.held = 0.0;
            self.spun = 0.0;
            self.grabbed = false;
            if jumps {
                self.vel += Vec3::Y * 2.4 + to.normal * 1.6;
            }
            if self.at.y > 0.5 * self.top(w, t) {
                // The lip throws the rider with it. How hard is chosen, within reason, so that
                // they come down on the open face and not behind the wave.
                let (y, up) = (self.at.y, self.vel.y);
                let down = 0.45 * self.top(w, t);
                let long = ((up + (up * up + 2.0 * GRAVITY * (y - down).max(0.0)).sqrt()) / GRAVITY).max(0.2);
                // clear of the curl too, which comes on at the speed of the peel
                let along = w.peel + ((4.0 - self.ahead(w, t)) / long).clamp(-1.0, 3.5);
                self.vel.x += (along - self.vel.x).clamp(-4.0, 4.0);
                let x = self.at.x + self.vel.x * long;
                let mut face = w.spot(x, Self::rung_at(w, x, t + long, 0.45), t + long).at;
                // in front of the lip if one is thrown there by then
                face.z = face.z.max(w.spot(x, LIP as f32, t + long).at.z + 0.6);
                self.vel.z += ((face.z - self.at.z) / long - self.vel.z).clamp(-7.0, 7.0);
            }
            self.nose = nose;
            self.up = n;
            say(Event::TookOff);
            return;
        }
        self.at = to.at;
        self.vel -= to.normal * into;
        self.rung = next;
        self.nose = (nose - to.normal * nose.dot(to.normal)).normalize_or(nose);
        self.up = to.normal;
        self.spot = to;
        // the wall at hip height, a hand's reach behind the shoulder
        let wall_x = self.at.x - 0.15;
        let (row0, row1, fa, sy, sz, bz) = w.section_rows(wall_x, t + dt);
        let beside = |r: f32| {
            let (rx, ry) = crate::sheet::Sheet::xy_at_rows(row0, row1, fa, r);
            Vec3::new(wall_x, ry * sy, rx * sz + bz)
        };
        let high = (1..60).map(|k| next - k as f32).take_while(|r| *r > LIP as f32).find(|r| beside(*r).y > self.at.y + 0.80);
        self.wall = high.map_or(self.at + s.up * 9.0, |r| {
            let (over, below) = (beside(r), beside(r + 1.0));
            below.lerp(over, ((self.at.y + 0.80 - below.y) / (over.y - below.y).max(1e-3)).clamp(0.0, 1.0))
        });
        // broken water takes the board away
        if to.white > 0.72 && self.held > 0.5 {
            self.drowned += dt;
        } else {
            self.drowned = (self.drowned - dt).max(0.0);
        }
        if self.drowned > 0.55 || (to.normal.y < -0.35 && fast < 9.0) || self.ahead(w, t) < -26.0 {
            self.fall(say);
        }
    }

    fn fly(&mut self, w: &Wave, t: f32, c: &Controls, dt: f32, say: &mut impl FnMut(Event)) {
        self.vel += Vec3::NEG_Y * GRAVITY * dt;
        self.at += self.vel * dt;
        let turn = c.spin.clamp(-1.0, 1.0) * 7.2 * ease(0.0, 0.16, self.held);
        self.spun += turn * dt;
        self.grabbed |= c.grab;
        self.crouch += (if c.grab { 0.95 } else { 0.55 } - self.crouch) * (dt / 0.09).min(1.0);
        self.lean *= 1.0 - dt * 3.0;
        // the deck turns to meet the water it will come down on
        let r = w.nearest(self.at, t + dt, None);
        let s = w.spot(self.at.x, r, t + dt);
        let gap = (self.at - s.at).dot(s.normal);
        let meet = (1.0 - gap / 2.5).clamp(0.0, 1.0);
        let want = Vec3::Y.lerp(s.normal, meet * 0.9).normalize_or(Vec3::Y);
        self.up = self.up.lerp(want, dt * 4.5).normalize_or(want);
        self.nose = Quat::from_axis_angle(self.up, turn * dt) * self.nose;
        // left alone the nose drops towards the way it goes
        let way = self.vel - s.flow;
        let flat = (way - self.up * way.dot(self.up)).normalize_or(self.nose);
        if c.spin.abs() < 0.1 {
            self.nose = self.nose.lerp(flat, dt * 3.0).normalize_or(flat);
        }
        self.nose = (self.nose - self.up * self.nose.dot(self.up)).normalize_or(self.nose);
        self.rung = r;
        self.spot = s;
        if self.held > 0.08 && gap < 0.0 || self.held > 4.0 {
            let hit = -way.dot(s.normal);
            let straight = self.nose.dot(flat).abs();
            if hit > 10.5 || straight < 0.35 || self.up.dot(s.normal) < 0.25 || s.normal.y < -0.1 {
                self.at = s.at;
                self.fall(say);
                return;
            }
            // tail first is a landing too; it swings round by itself
            if self.nose.dot(flat) < 0.0 {
                self.nose = -self.nose;
            }
            if self.held > 0.35 {
                say(Event::Landed { air: self.held, turns: (self.spun / std::f32::consts::TAU).abs(), grab: self.grabbed });
            }
            self.vel += s.normal * hit;
            self.at = s.at;
            self.state = State::Water;
            self.held = 0.0;
            self.crouch = 1.0;
        }
    }
}

/// A surfer who knows the wave: trims, sets up for the tube, comes out and turns off the top.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pilot {
    /// 0 sit in the tube, 1 carve in front of it.
    pub play: f32,
    /// Goes for the air off the lip every now and then.
    pub fly: bool,
}

impl Pilot {
    #[must_use]
    pub fn steer(&self, r: &Ride, w: &Wave, t: f32) -> Controls {
        if r.state == State::Paddle {
            return Controls::default();
        }
        if !r.dry() {
            return Controls { steer: 1.0, ..Default::default() };
        }
        if r.state == State::Air {
            return Controls { grab: r.held > 0.12, ..Default::default() };
        }
        // a set piece: sit in the tube, come out, drop for speed, climb, and off the lip
        let mut play = self.play;
        if self.fly && r.state == State::Water {
            let beat = t % 20.0;
            play = if beat < 8.0 { 0.0 } else { 1.1 };
            if beat > 13.0 && r.tube == 0.0 && r.ahead(w, t) > 2.0 {
                return if (beat * 0.5).fract() < 0.55 { Controls::hands(r, w, -0.9, 0.8, false, false, false) } else { Controls::hands(r, w, 1.0, 0.5, false, true, false) };
            }
        }
        let ahead = r.ahead(w, t);
        let want = -5.2 + play * 12.0;
        // how fast along the crest, to be where it wants to be
        let speed = w.peel - ((ahead - want) * 0.45).clamp(-3.0, 2.4);
        let slow = speed - r.vel.x;
        // which line on the face: low under the roof, up and down in front of it
        let line = 151.0 - 9.0 * ease(0.0, 6.0, ahead) - play * 21.0 * ease(-1.0, 3.0, ahead) * (t * 1.9).sin() + slow.clamp(-1.0, 2.0) * 3.5;
        let climb = ((r.rung - line) * 0.34).clamp(-6.0, 6.0);
        // under the roof the wall leads round and over: down again in time
        let climb = climb - 7.0 * ease(0.0, 0.3, play) * ease(0.60, 0.2, r.up.y) * ease(3.0, 0.0, ahead);
        Controls {
            tuck: r.tube > 0.0 || (play < 0.3 && ahead < 1.0),
            ..Controls::line(r, speed, climb)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sheet::RUNGS;

    #[test]
    fn a_board_left_alone_stays_on_the_water() {
        let w = Wave::default();
        let mut t = 10.0;
        let mut r = Ride::start(&w, t, 12.0);
        for _ in 0..360 {
            r.step(&w, t, &Controls::default(), |_| {});
            t += STEP;
            assert!(r.at.is_finite() && r.vel.length() < 40.0, "{r:?}");
            if r.state == State::Water {
                assert!((r.nose.dot(r.up)).abs() < 1e-2);
                assert!(r.rung >= 0.0 && r.rung <= (RUNGS - 1) as f32);
            }
        }
    }

    /// The point of it all: somebody who knows the wave gets inside the tube and stays there.
    #[test]
    fn the_pilot_rides_the_tube() {
        let w = Wave::default();
        let mut t = 10.0;
        let mut r = Ride::start(&w, t, 9.0);
        let (mut best, mut falls) = (0.0f32, 0);
        for _ in 0..120 * 25 {
            let c = Pilot::default().steer(&r, &w, t);
            r.step(&w, t, &c, |e| falls += u32::from(e == Event::Fell));
            t += STEP;
            best = best.max(r.tube);
        }
        assert!(best > 4.0, "longest tube {best:.1} s, {falls} falls");
    }

    /// Rides with a player's hands for `long` seconds and gives back what happened.
    fn hands(long: f32, how: impl Fn(&Ride, f32) -> (f32, f32, bool)) -> Vec<Event> {
        let w = Wave::default();
        let (mut t, mut r, mut said) = (10.0, Ride::start(&Wave::default(), 10.0, 9.0), Vec::new());
        while t < 10.0 + long {
            let (steer, go, pop) = how(&r, t);
            let c = Controls::hands(&r, &w, steer, go, false, pop, false);
            r.step(&w, t, &c, |e| said.push(e));
            t += STEP;
        }
        said
    }

    #[test]
    fn letting_go_of_the_keys_keeps_the_board_up() {
        let said = hands(20.0, |_, _| (0.0, 0.0, false));
        assert!(!said.contains(&Event::Fell), "{said:?}");
    }

    #[test]
    fn a_fall_is_held_under_then_swims_to_the_board_and_rides_again() {
        let w = Wave::default();
        let (mut t, mut r) = (10.0, Ride::start(&w, 10.0, 9.0));
        r.fall(&mut |_| {});
        let (mut seen, mut deepest) = (vec![r.state], 0.0f32);
        for _ in 0..120 * 24 {
            r.step(&w, t, &Controls { steer: 1.0, ..Default::default() }, |_| {});
            t += STEP;
            deepest = deepest.max(r.under);
            assert!(r.at.is_finite() && r.loose.is_finite());
            if matches!(r.state, State::Down | State::Swim) {
                assert!(r.at.distance(r.loose) < 6.0, "the leash holds: {r:?}");
            }
            if seen.last() != Some(&r.state) {
                seen.push(r.state);
            }
            if r.state == State::Water {
                break;
            }
        }
        assert_eq!(seen, [State::Down, State::Swim, State::Paddle, State::Water]);
        assert_eq!(r.waves, 1);
        assert!(deepest > 1.0, "{deepest}");
    }

    /// Paddles in at any moment of the wave, gets up, and the pilot has a ride.
    #[test]
    fn a_wave_is_caught_by_paddling_and_ridden() {
        let w = Wave::default();
        for start in [10.0, 13.7, 18.2, 24.9, 31.3] {
            let (mut t, mut r, mut caught, mut said) = (start, Ride::paddle(&w, start), 0.0, Vec::new());
            while t < start + 16.0 {
                let c = Pilot::default().steer(&r, &w, t);
                let was = r.at;
                r.step(&w, t, &c, |e| said.push(e));
                t += STEP;
                assert!(r.at.distance(was) < 0.3, "{t} jumps {r:?}");
                if r.state == State::Paddle {
                    caught = t - start;
                }
            }
            assert!((1.5..8.0).contains(&caught) && r.waves == 0, "caught after {caught}");
            assert!(!said.contains(&Event::Fell) && r.rise >= 1.0, "{start}: {said:?}");
        }
    }

    #[test]
    fn a_player_can_turn_and_fly() {
        let turns = hands(20.0, |_, t| (if (t * 0.55).fract() < 0.5 { 0.8 } else { -0.8 }, 0.1, false));
        assert!(turns.iter().filter(|e| matches!(e, Event::Fell)).count() <= 1, "{turns:?}");
        // down for speed, then straight up and off the lip
        let air = hands(24.0, |r, t| if r.state == State::Air { (0.0, 0.0, false) } else if (t / 4.0).fract() < 0.45 { (-0.9, 0.7, false) } else { (1.0, 0.5, true) });
        assert!(air.iter().any(|e| matches!(e, Event::Landed { .. })), "{air:?}");
    }

    #[test]
    fn ride_step_rejects_nan_controls_and_time() {
        let w = Wave::default();
        let mut r = Ride::start(&w, 10.0, 9.0);
        let bad = Controls { steer: f32::NAN, stall: f32::NAN, spin: f32::INFINITY, ..Default::default() };
        r.step(&w, f32::NAN, &bad, |_| {});
        assert!(r.at.is_finite() && r.vel.is_finite() && r.nose.is_finite());
        for k in 0..120 {
            r.step(&w, 10.0 + k as f32 * STEP, &bad, |_| {});
            assert!(r.at.is_finite() && r.vel.is_finite() && r.nose.is_finite() && r.wall.is_finite(), "step {k}: {r:?}");
        }
    }
}
