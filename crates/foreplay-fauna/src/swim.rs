//! How fish go: a wave that runs down the spine and grows towards the tail,
//! breast fins that row and steer, and a body that has to turn before it can
//! go another way.
//!
//! Dolphins, whales and sharks swim by Instinct ([`foreplay_motion::animal::water`]):
//! measured midlines, and a speed that every beat has to earn. A kind gets it
//! with [`Swimmer::by`], from its [`Way`], its length and where its spine
//! bends; of its [`Stroke`] only `fast`, `slow`, `turn`, `row` and `rises`
//! then count. A new shark takes [`water::REEF_SHARK`] or `WHITE_SHARK`.

use crate::coat::smooth;
use crate::gait::{Effort, Pose};
use crate::wing::Held;
use bevy_math::{Quat, Vec3, vec3};
pub use foreplay_motion::animal::water::{self, Beat, Way};
use foreplay_motion::animal::{Animal, Ask};
use std::f32::consts::{PI, TAU};

/// The way of a kind of fish.
#[derive(Clone, Copy, Debug)]
pub struct Stroke {
    /// Metres a second when it hurries, and when it does not.
    pub fast: f32,
    pub slow: f32,
    /// Beats of the tail a second at its full speed.
    pub rate: f32,
    /// How far the tail swings, in radians from end to end of the spine, and
    /// how much of a wave lies in one joint.
    pub sweep: f32,
    pub lag: f32,
    /// How far the breast fins row when it goes slowly; 0 for one that holds
    /// them out like wings.
    pub row: f32,
    /// The tightest it turns, in radians a second.
    pub turn: f32,
    /// Its tail beats up and down, as that of a whale, not from side to side.
    pub rises: bool,
}

/// One that swims. Its bones are the trunk, the joints of its spine from
/// front to back, and the left and the right breast fin.
#[derive(Clone, Debug)]
pub struct Swimmer {
    pub stroke: Stroke,
    pub at: Vec3,
    /// Which way it looks: 0 is along +z, and it grows to its left.
    pub yaw: f32,
    /// How far its head points up.
    pub tilt: f32,
    /// Metres a second, ahead.
    pub speed: f32,
    phase: f32,
    row: f32,
    pub(crate) bend: f32,
    drift: Vec3,
    pub(crate) time: f32,
    pub rest: Vec<Vec3>,
    /// Out of the water it does not beat its tail.
    pub aloft: bool,
    /// How much larger than `rest` it is drawn, which its beats go by.
    pub size: f32,
    /// How far it should lean to its left, in radians: a quarter turn puts it
    /// on its side, half a turn on its back. It gets there in its own time.
    pub lean: f32,
    /// Hangs nearly still when set, with its nose so far up, in radians.
    pub hang: Option<f32>,
    leaned: f32,
    /// [`Self::bend`] as a heavy body follows it: how it lies in its turn.
    pub(crate) lies: f32,
    /// Where its nose is going, up or down.
    nose: f32,
    hung: f32,
    plays: Option<(Move, f32)>,
    water: Option<Water>,
}

/// What one that swims by Instinct can do besides swimming on, for play or
/// to have a look.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Move {
    /// Round its long axis, once or more, while it swims on.
    Roll { left: bool, turns: u8 },
    /// A push of the beak, the head up at its end.
    Nudge,
    /// Twice up and down with the head.
    Nod,
    /// The head, and all of it, a little to one side for a moment.
    Tilt { left: bool },
}

impl Move {
    /// Seconds, for one of two and a half metres. A roll of 1.4 s is what
    /// dolphins in play took on film; the others are guesses.
    fn takes(self) -> f32 {
        match self {
            Self::Roll { turns, .. } => 0.5 + 1.1 * f32::from(turns.max(1)),
            Self::Nudge => 1.0,
            Self::Nod => 1.6,
            Self::Tilt { .. } => 2.2,
        }
    }
}

/// How a move turns the body at one moment: to its left about its length,
/// its front up, and lengths a second it is pushed ahead.
fn played(what: Move, t: f32) -> [f32; 3] {
    let hill = |a: f32, b: f32, c: f32, d: f32| smooth(a, b, t) * smooth(d, c, t);
    let side = |left: bool| if left { 1.0 } else { -1.0 };
    match what {
        Move::Roll { left, turns } => {
            let round = f32::from(turns.max(1)) * TAU * smooth(0.0, 1.0, t);
            [side(left) * round, 0.0, 0.0]
        }
        Move::Nudge => [
            0.0,
            0.38 * hill(0.35, 0.60, 0.65, 1.0) - 0.16 * hill(0.0, 0.22, 0.25, 0.45),
            0.9 * hill(0.10, 0.32, 0.36, 0.70),
        ],
        Move::Nod => {
            let far = 0.24 * smooth(0.0, 0.12, t) * smooth(1.0, 0.85, t);
            [0.0, far * (2.0 * TAU * t).sin(), 0.0]
        }
        Move::Tilt { left } => [side(left) * 0.60 * hill(0.0, 0.25, 0.70, 1.0), 0.0, 0.0],
    }
}

/// What one that swims by Instinct has besides.
#[derive(Clone, Debug)]
struct Water {
    way: &'static Way,
    beat: Beat,
    /// Metres from its snout to the tip of its tail.
    long: f32,
    /// Where its spine bends, back from the snout, in lengths.
    spine: Vec<f32>,
    /// What sets it apart from the others.
    own: f32,
    /// How far its jaw is let down at rest, for one with soft parts.
    gape: f32,
}

/// The bones of the soft parts of a body, after its spine and breast fins:
/// the jaw, the throat with the belly, the left and right gill cover, the
/// outer halves of the left and right breast fin, of the tail fin and of the
/// back fin, and the root and the upper half of a lure.
pub mod soft {
    pub const JAW: usize = 0;
    pub const BELLY: usize = 1;
    pub const GILLS: usize = 2;
    pub const FINS: usize = 4;
    pub const TAIL: usize = 6;
    pub const BACK: usize = 7;
    pub const LURE: usize = 8;
    pub const ALL: usize = 10;
}

impl Animal for Swimmer {
    fn step(&mut self, dt: f32, ask: Ask) {
        Self::step(self, dt, ask.place, ask.hurry);
    }

    fn joints(&self) -> Vec<(Quat, Vec3)> {
        self.pose().joints
    }
}

impl Swimmer {
    /// Swims by Instinct, the way of its kind, `long` metres from snout to
    /// tail tip and with joints at `spine` lengths back from the snout.
    #[must_use]
    pub fn by(mut self, way: &'static Way, long: f32, spine: &[f32]) -> Self {
        let more = if way.soft.is_some() { soft::ALL } else { 0 };
        debug_assert_eq!(spine.len() + 2 + more, self.rest.len());
        let beat = Beat::new(self.phase);
        self.water = Some(Water {
            way,
            beat,
            long,
            spine: spine.to_vec(),
            own: self.time * 1.9,
            gape: 0.0,
        });
        self
    }

    /// Says how far the jaw is let down, in radians, in the body it wears.
    #[must_use]
    pub fn gaping(mut self, gape: f32) -> Self {
        if let Some(w) = &mut self.water {
            w.gape = gape;
        }
        self
    }

    /// Where it is in its beat, if it swims by Instinct.
    #[must_use]
    pub fn beat(&self) -> Option<&Beat> {
        self.water.as_ref().map(|w| &w.beat)
    }

    #[must_use]
    pub fn new(stroke: Stroke, rest: Vec<Vec3>, at: Vec3, yaw: f32, time: f32) -> Self {
        Self {
            stroke,
            at,
            yaw,
            tilt: 0.0,
            speed: 0.0,
            phase: time.fract(),
            row: (time * 1.7).fract(),
            bend: 0.0,
            drift: Vec3::ZERO,
            time,
            rest,
            aloft: false,
            size: 1.0,
            lean: 0.0,
            hang: None,
            leaned: 0.0,
            lies: 0.0,
            nose: 0.0,
            hung: 0.0,
            plays: None,
            water: None,
        }
    }

    /// Starts a move. Nothing happens, and it says so, while another runs or
    /// when this kind does not swim by Instinct.
    pub fn play(&mut self, what: Move) -> bool {
        let can = self.plays.is_none() && self.water.is_some();
        if can {
            self.plays = Some((what, 0.0));
        }
        can
    }

    /// What it plays now.
    #[must_use]
    pub fn playing(&self) -> Option<Move> {
        self.plays.map(|p| p.0)
    }

    /// On with its lean, its hanging and its move. Gives how far that takes it
    /// ahead, in metres.
    fn plays_on(&mut self, dt: f32) -> f32 {
        let Some(w) = &mut self.water else { return 0.0 };
        let raw_long = w.long * self.size;
        let long = if raw_long.is_finite() {
            raw_long.max(1e-4)
        } else {
            1.0
        };
        // A whale takes longer for all of it than a dolphin.
        let quick = (2.6 / long).sqrt().clamp(0.4, 1.6);
        let soft = |rate: f32| 1.0 - (-rate * quick * dt).exp();
        self.leaned += (self.lean - self.leaned) * soft(2.6);
        self.hung += (f32::from(self.hang.is_some()) - self.hung) * soft(1.8);
        let mut now = [0.0; 3];
        if let Some((what, t)) = self.plays {
            let t = t + dt * quick / what.takes();
            // A full turn ends where it began.
            self.plays = (t < 1.0).then_some((what, t));
            if t < 1.0 {
                now = played(what, t);
            }
        }
        let [round, nod, on] = now;
        // One at its ease never lies quite straight.
        let loll = if w.way.loose.is_some() {
            let own = w.own;
            w.beat.ease
                * 0.20
                * ((self.time * 0.47 + own).sin() + 0.6 * (self.time * 0.83 + 2.0 * own).sin())
        } else {
            0.0
        };
        w.beat.spin = -(self.leaned + round + loll);
        w.beat.nod = nod;
        w.beat.hang = self.hung;
        // The water moves one that hangs, and it rights itself.
        let t = self.time * quick;
        let sway = vec3(
            (t * 0.71 + w.own).sin(),
            0.8 * (t * 0.93 + 2.0 * w.own).sin(),
            (t * 0.58 + 3.0 * w.own).sin(),
        );
        self.at += sway * 0.035 * long * self.hung * dt;
        on * long * dt
    }

    /// Where it heads when it wants to get to `off`, `far` away: at its ease
    /// a dolphin does not swim along a string.
    fn strays(&self, off: Vec3, hurry: bool) -> Vec3 {
        let Some(w) = self
            .water
            .as_ref()
            .filter(|w| w.way.loose.is_some() && !hurry)
        else {
            return off;
        };
        let long = w.long * self.size;
        let much = smooth(1.5 * long, 5.0 * long, off.length()) * (1.0 - self.hung);
        // Slower for a larger one.
        let t = self.time * (2.6 / long).sqrt();
        let aside = 0.30 * (t * 0.52 + w.own).sin() + 0.20 * (t * 0.31 + 2.3 * w.own).sin();
        let up = 0.20 * (t * 0.43 + 1.7 * w.own).sin() + 0.10 * (t * 0.77 + w.own).sin();
        let flat = off.with_y(0.0).length();
        Quat::from_rotation_y(aside * much) * off + Vec3::Y * flat * up * much
    }

    #[must_use]
    pub fn ahead(&self) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        vec3(s, 0.0, c) * self.tilt.cos() + Vec3::Y * self.tilt.sin()
    }

    /// On by `dt` seconds towards `place`, in a hurry or not.
    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let place = if place.is_finite() { place } else { self.at };
        self.time += dt;
        let Stroke {
            fast, slow, turn, ..
        } = self.stroke;
        let fast = if fast.is_finite() { fast.max(1e-4) } else { 1.0 };
        let slow = if slow.is_finite() { slow.max(1e-4) } else { 0.5 };
        let on = self.plays_on(dt);
        let off = self.strays(place - self.at, hurry);
        let far = off.length();
        let flat = off.with_y(0.0).length();
        let most = match &self.water {
            _ if hurry => fast,
            // It has a pace between the two for places a good way off.
            Some(w) if w.way.loose.is_some() => {
                let long = w.long * self.size;
                slow + 0.75 * slow * smooth(3.0 * long, 9.0 * long, far)
            }
            _ => slow,
        };
        let near = smooth(0.4 * slow, 1.5 * slow, far);
        // It looks where it goes; close to its place it only drifts there.
        let miss = (off.x.atan2(off.z) - self.yaw + PI).rem_euclid(TAU) - PI;
        // Startled, one that swims by Instinct whips round.
        let turn = match &self.water {
            Some(w) if hurry => turn * (1.0 + (w.way.snap - 1.0) * smooth(0.6, 1.5, miss.abs())),
            _ => turn,
        };
        // A small fish answers sooner than a whale.
        let eager = self.water.as_ref().map_or(5.0, |w| w.way.quick);
        let keen = if hurry { 2.2 * (eager / 5.0) } else { 2.2 };
        let quick = (miss * keen).clamp(-turn, turn) * smooth(0.10 * slow, 0.7 * slow, flat);
        let soft = |rate: f32| 1.0 - (-rate * dt).exp();
        self.bend += (quick - self.bend) * soft(if hurry { eager } else { 5.0 });
        self.lies += (self.bend - self.lies) * soft(2.5);
        self.yaw += self.bend * dt;
        let up = off.y.atan2(flat.max(0.3 * slow)).clamp(-0.7, 0.7);
        let was = self.tilt;
        let nose = self.hang.map_or(up * near, |h| h);
        self.nose += (nose - self.nose) * soft(8.0);
        self.tilt += (self.nose - self.tilt) * soft(2.0);
        let facing = self.ahead().dot(off.normalize_or(Vec3::Z)).max(0.0);
        let want = most * near * (0.25 + 0.75 * facing * facing) * (1.0 - self.hung);
        if let Some(Water {
            way, beat, long, ..
        }) = &mut self.water
        {
            let long = *long * self.size;
            let want = if self.aloft { 0.0 } else { want };
            let next = beat.step(way, long, dt, self.speed, want, hurry);
            if !self.aloft {
                self.speed = next.min(1.1 * fast);
            }
            let climbs = (self.tilt - was) / dt.max(1e-4);
            beat.bend(way, long, dt, self.speed, self.bend, climbs);
            if self.aloft {
                beat.flies(long, dt, self.speed, self.tilt);
            }
        } else {
            self.speed += (want - self.speed) * soft(if want > self.speed { 2.4 } else { 0.9 });
        }
        // Its flippers stand across to stop it.
        self.speed *= (-1.3 * self.hung * dt).exp();
        let slip = off.clamp_length_max(0.25 * slow) * (1.0 - near);
        self.drift += (slip - self.drift) * soft(1.5);
        self.at += (self.ahead() * self.speed + self.drift) * dt + self.ahead() * on;
        let work = (self.speed / fast).clamp(0.0, 1.0);
        self.phase = (self.phase + dt * self.stroke.rate * (0.16 + 0.84 * work)).fract();
        self.row = (self.row + dt * (1.1 + 1.3 * smooth(0.0, slow, self.speed))).fract();
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        if let Some(w) = &self.water {
            return self.by_instinct(w);
        }
        let t = self.time;
        let Stroke {
            sweep, lag, slow, ..
        } = self.stroke;
        let spine = self.rest.len().saturating_sub(3);
        let work = (self.speed / self.stroke.fast).clamp(0.0, 1.0);
        let hard = (0.16 + 0.84 * smooth(0.0, 0.8, work)) * sweep;
        let wave = |late: f32| (self.phase * TAU - late).sin();
        let lean = (-0.16 * self.bend * self.speed / slow.max(0.01)).clamp(-0.4, 0.4);
        // The head swings a little against the tail.
        let nod = -0.10 * hard * wave(-0.6);
        let (aside, nod) = if self.stroke.rises {
            (0.0, nod)
        } else {
            (nod, 0.0)
        };
        let trunk = Quat::from_rotation_y(self.yaw + aside)
            * Quat::from_rotation_x(-self.tilt + nod + 0.02 * (t * 0.9).sin())
            * Quat::from_rotation_z(lean + 0.03 * (t * 0.7).sin());
        let mut joints = vec![(trunk, self.at)];
        for k in 1..=spine {
            let (up, start) = joints[k - 1];
            let share = k as f32 / (spine * (spine + 1)) as f32 * 2.0;
            // It curves into its turn.
            let curve = -0.30 * self.bend / spine as f32;
            let beat = hard * share * wave(lag * k as f32);
            let turn = if self.stroke.rises {
                Quat::from_rotation_y(curve) * Quat::from_rotation_x(beat)
            } else {
                Quat::from_rotation_y(beat + curve)
            };
            joints.push((
                (up * turn).normalize(),
                start + up * (self.rest[k] - self.rest[k - 1]),
            ));
        }
        let rows = self.stroke.row * (1.0 - 0.85 * smooth(0.25, 0.8, work));
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let k = spine + 1 + i;
            let r = (self.row + 0.08 * i as f32) * TAU;
            // Back flat against the water, forward on edge; laid on when it
            // hurries.
            let shut = 0.75 * self.stroke.row * smooth(0.25, 0.8, work);
            let back = 0.35 * rows * r.sin() + shut + 0.12 * self.bend * side;
            let turn = Quat::from_rotation_y(side * back)
                * Quat::from_rotation_z(side * (0.45 * rows * (r + 0.6).cos()))
                * Quat::from_rotation_x(0.5 * rows * (r + 1.4).cos());
            joints.push((
                (trunk * turn).normalize(),
                self.at + trunk * (self.rest[k] - self.rest[0]),
            ));
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

impl Swimmer {
    /// Adds the bones of its soft parts, each to the one that carries it.
    fn soften(&self, w: &Water, joints: &mut Vec<(Quat, Vec3)>) {
        let Some(flesh) = w.beat.flesh(w.way) else {
            return;
        };
        let n = w.spine.len();
        let long = w.long;
        // Carried by `on`, turned by `turn` and moved aside by `off`.
        let mut add = |k: usize, on: usize, turn: Quat, off: Vec3| {
            let (up, start) = joints[on];
            debug_assert_eq!(joints.len(), n + 2 + k);
            joints.push((
                (up * turn).normalize(),
                start + up * (self.rest[n + 2 + k] - self.rest[on] + off),
            ));
        };
        let still = Quat::IDENTITY;
        let jaw = Quat::from_rotation_x(flesh.jaw - w.gape);
        add(soft::JAW, 0, jaw, Vec3::ZERO);
        // Flesh hangs behind when the body rolls: its deepest part most.
        let down = vec3(0.60 * flesh.sags, -0.045 * flesh.throat, 0.0) * long;
        add(soft::BELLY, 0, still, down);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let out = vec3(side * 0.038 * flesh.gills, 0.0, -0.008 * flesh.gills);
            add(soft::GILLS + i, 0, still, out * long);
        }
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let turn = w.beat.tip_of_breast(w.way, side);
            add(soft::FINS + i, n + i, turn, Vec3::ZERO);
        }
        let tail = Quat::from_rotation_y(-flesh.tail_fin);
        add(soft::TAIL, n - 1, tail, Vec3::ZERO);
        let back = Quat::from_rotation_z(-flesh.back_fin);
        add(soft::BACK, n - 3, back, Vec3::ZERO);
        for (i, a) in flesh.lure.into_iter().enumerate() {
            let turn = Quat::from_rotation_z(-a.y) * Quat::from_rotation_x(a.x);
            let on = if i == 0 { 0 } else { n + 2 + soft::LURE };
            add(soft::LURE + i, on, turn, Vec3::ZERO);
        }
    }

    fn by_instinct(&self, w: &Water) -> Pose {
        let Water {
            way,
            beat,
            long,
            spine,
            ..
        } = w;
        let frame = Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.tilt);
        let safe_size = if self.size.is_finite() {
            self.size.max(1e-4)
        } else {
            1.0
        };
        let speed = self.speed / safe_size;
        let mut joints = beat.spine(way, *long, speed, spine, &self.rest, frame, self.at);
        let (trunk, at) = joints[0];
        // Slow ones row a little with their breast fins.
        let slow = self.stroke.row * (1.0 - smooth(0.6, 1.4, self.speed / self.stroke.slow));
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let r = (self.row + 0.08 * i as f32) * TAU;
            let row = Quat::from_rotation_y(side * 0.35 * slow * r.sin())
                * Quat::from_rotation_z(side * 0.45 * slow * (r + 0.6).cos())
                * Quat::from_rotation_x(0.5 * slow * (r + 1.4).cos());
            let turn = beat.fin_of_breast(way, side);
            let turn = if way.oars.is_some() { turn } else { turn * row };
            joints.push((
                (trunk * turn).normalize(),
                at + trunk * (self.rest[spine.len() + i] - self.rest[0]),
            ));
        }
        self.soften(w, &mut joints);
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

/// What a place of the body hangs on, `x` back from the snout, when the spine
/// bends at `joints`.
#[must_use]
pub fn spine_held(joints: &[f32], x: f32) -> Held {
    let k = joints.iter().skip(1).filter(|&&j| x > j).count();
    // Each joint is spread half way to its neighbours.
    let t = if k + 1 < joints.len() {
        let mid = 0.5 * (joints[k] + joints[k + 1]);
        smooth(mid, joints[k + 1] + joints[k + 1] - mid, x)
    } else {
        1.0
    };
    if k + 1 < joints.len() && t > 0.0 {
        return ([k as u8, k as u8 + 1, 0, 0], [1.0 - t, t, 0.0, 0.0]);
    }
    if k > 0 {
        let mid = 0.5 * (joints[k - 1] + joints[k]);
        let t = smooth(mid, joints[k] + joints[k] - mid, x);
        return ([k as u8 - 1, k as u8, 0, 0], [1.0 - t, t, 0.0, 0.0]);
    }
    ([k as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// Sends one round for a while, for the tests of every kind.
#[cfg(test)]
pub(crate) fn try_out(mut fish: Swimmer, wide: f32) {
    let places = [
        vec3(0.0, 0.0, wide),
        vec3(wide, -0.3 * wide, 0.0),
        vec3(-wide, 0.2 * wide, -wide),
    ];
    for (i, place) in places.into_iter().cycle().take(6).enumerate() {
        let mut near = f32::MAX;
        // Scale the simulated leg budget for slow swimmers that drift by turns
        // (Beat::drifts draws row/drift lengths from [0.4, 1.6] * spells via .fract()).
        let hurry = i % 2 == 0;
        let pace = if hurry { fish.stroke.fast } else { fish.stroke.slow }.max(1e-3);
        let drift_factor = if hurry {
            1.0
        } else {
            fish.water
                .as_ref()
                .and_then(|w| w.way.oars)
                .and_then(|o| o.drifts)
                .map_or(1.0, |d| 1.0 + 4.0 * d.spells[1] / d.spells[0].max(1e-3))
        };
        let secs = 90.0f32.max(fish.at.distance(place) / pace * drift_factor + if drift_factor > 1.0 { 20.0 } else { 0.0 });
        for _ in 0..(60.0 * secs).ceil() as usize {
            let was = (fish.at, fish.yaw);
            fish.step(1.0 / 60.0, place, hurry);
            assert!(
                fish.at.distance(was.0) <= 1.2 * fish.stroke.fast / 60.0,
                "it jumped"
            );
            // A startled fish whips round, others do not.
            let whip = fish.water.as_ref().map_or(1.0, |w| w.way.snap);
            let most = (fish.stroke.turn * whip / 60.0).max(0.08);
            assert!((fish.yaw - was.1).abs() < most, "it spun");
            assert!(
                fish.pose()
                    .joints
                    .iter()
                    .all(|(q, p)| q.is_finite() && p.is_finite())
            );
            near = near.min(fish.at.distance(place));
        }
        assert!(near < 0.12 * wide, "{near} m from its place");
    }
}

/// Whether a body is whole and as long as it should be, for the same tests.
#[cfg(test)]
pub(crate) fn look_over(body: &crate::flesh::Body, pose: &Pose, long: f32) {
    assert_eq!(pose.joints.len(), body.rest.len());
    let n = body.vertices.len() as u32;
    assert!(body.indices.iter().all(|&i| i < n));
    println!("{n} vertices, {} triangles", body.indices.len() / 3);
    for v in &body.vertices {
        assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
        assert!((v.weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
        assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()));
    }
    let zs = body.vertices.iter().map(|v| v.pos.z);
    let is = zs.clone().fold(f32::MIN, f32::max) - zs.fold(f32::MAX, f32::min);
    assert!((is / long - 1.0).abs() < 0.1, "{is} m long");
}

/// Sends one about, slowly, in a hurry, round corners and to a halt, and looks
/// for jerks: how much faster a bone gets from one step to the next, in
/// metres a second. `on` steps it, `pose` gives its bones against its place.
#[cfg(test)]
pub(crate) fn no_jerks(
    name: &str,
    long: f32,
    most: f32,
    mut on: impl FnMut(f32, Vec3, bool) -> (Vec3, Pose),
) {
    let dt = 1.0 / 120.0;
    let places = [
        (vec3(0.0, 0.0, 30.0), false),
        (vec3(-20.0, 3.0, 10.0), true),
        (vec3(0.0, -2.0, -20.0), false),
        (vec3(6.0, 0.0, -18.0), true),
    ];
    let mut was: Vec<Vec<Vec3>> = Vec::new();
    let mut worst = (0.0f32, 0, 0);
    for i in 0..120 * 80 {
        let (place, hurry) = places[i / 2400 % 4];
        let (at, pose) = on(dt, place, hurry);
        was.push(pose.joints.iter().map(|j| (j.1 - at) / long).collect());
        if was.len() > 3 {
            was.remove(0);
        }
        if let [a, b, c] = &was[..] {
            for (k, ((a, b), c)) in a.iter().zip(b).zip(c).enumerate() {
                let hit = (*c - 2.0 * *b + *a).length() / dt;
                if hit > worst.0 {
                    worst = (hit, k, i);
                }
            }
        }
    }
    println!("{name}: {worst:?}");
    assert!(worst.0 < most, "{name}: {worst:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_fish(rises: bool) -> Swimmer {
        let stroke = Stroke {
            fast: 3.0,
            slow: 1.0,
            rate: 2.0,
            sweep: 1.4,
            lag: 0.7,
            row: 0.4,
            turn: 2.0,
            rises,
        };
        // 6 spine bones (0..=5) + 2 pectoral fins (6, 7).
        let rest = vec![
            vec3(0.0, 0.0, 0.4),
            vec3(0.0, 0.0, 0.2),
            vec3(0.0, 0.0, 0.0),
            vec3(0.0, 0.0, -0.2),
            vec3(0.0, 0.0, -0.4),
            vec3(0.0, 0.0, -0.6),
            vec3(0.15, -0.05, 0.2),
            vec3(-0.15, -0.05, 0.2),
        ];
        Swimmer::new(stroke, rest, Vec3::ZERO, 0.0, 0.0)
    }

    #[test]
    fn swimmer_phase_monotonic_and_tail_sweep_nonzero_across_cycle() {
        for rises in [false, true] {
            let mut fish = test_fish(rises);
            let target = vec3(0.0, 0.0, 40.0);
            let mut prev_phase = fish.phase;
            let (mut min_x, mut max_x) = (f32::MAX, f32::MIN);
            let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);

            // Warm up speed so tail sweep reaches full cruise amplitude.
            for _ in 0..90 {
                fish.step(1.0 / 60.0, target, true);
                let delta = (fish.phase - prev_phase).rem_euclid(1.0);
                assert!(
                    (0.0..1.0).contains(&fish.phase) && delta > 0.0 && delta < 0.5,
                    "phase must advance monotonically mod 1: prev={prev_phase} next={} delta={delta}",
                    fish.phase
                );
                prev_phase = fish.phase;
            }

            // Sample 1 full beat cycle at 2.0 Hz (30 ticks at 60 Hz, take 45 ticks to guarantee full wave).
            for _ in 0..45 {
                fish.step(1.0 / 60.0, target, true);
                let pose = fish.pose();
                assert_eq!(pose.joints.len(), fish.rest.len());
                for (q, p) in &pose.joints {
                    assert!(q.is_finite() && p.is_finite());
                    assert!((q.length() - 1.0).abs() < 1e-3, "non-unit joint quat: {q:?}");
                }
                let (trunk_q, trunk_p) = pose.joints[0];
                let tail_local = trunk_q.inverse() * (pose.joints[5].1 - trunk_p);
                min_x = min_x.min(tail_local.x);
                max_x = max_x.max(tail_local.x);
                min_y = min_y.min(tail_local.y);
                max_y = max_y.max(tail_local.y);
            }

            if rises {
                assert!(min_y < -0.02 && max_y > 0.02, "expected vertical fluke sweep: {min_y}..{max_y}");
            } else {
                assert!(min_x < -0.02 && max_x > 0.02, "expected lateral tail sweep: {min_x}..{max_x}");
            }
        }
    }

    #[test]
    fn swimmer_survives_degenerate_dt_and_non_finite_targets() {
        let plain = test_fish(false);
        let way = &water::REEF_SHARK;
        let spine = [0.0_f32, 0.2, 0.4, 0.6, 0.8, 0.95];
        let more = if way.soft.is_some() { soft::ALL } else { 0 };
        let mut rest: Vec<Vec3> = spine.iter().map(|&s| vec3(0.0, 0.0, 1.0 - 2.0 * s)).collect();
        rest.push(vec3(0.25, -0.1, 0.4));
        rest.push(vec3(-0.25, -0.1, 0.4));
        for k in 0..more {
            rest.push(vec3(0.0, -0.05, 0.3 - 0.05 * k as f32));
        }
        let shark = test_fish(false);
        let shark = Swimmer::new(shark.stroke, rest, Vec3::ZERO, 0.0, 0.1).by(way, 2.0, &spine);

        for mut fish in [plain, shark] {
            fish.step(1.0 / 60.0, vec3(0.0, 0.0, 20.0), false);
            let snap = (fish.at, fish.yaw, fish.tilt, fish.speed, fish.phase, fish.time);

            for bad_dt in [0.0_f32, f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -1.0] {
                fish.step(bad_dt, vec3(10.0, 0.0, 10.0), true);
                assert_eq!(
                    (fish.at, fish.yaw, fish.tilt, fish.speed, fish.phase, fish.time),
                    snap,
                    "degenerate dt={bad_dt} must be a no-op"
                );
            }

            fish.step(1.0 / 60.0, Vec3::splat(f32::NAN), true);
            assert!(fish.at.is_finite() && fish.yaw.is_finite() && fish.tilt.is_finite() && fish.speed.is_finite());

            fish.step(10.0, vec3(20.0, 1.0, 5.0), true);
            assert!(fish.at.is_finite() && fish.yaw.is_finite() && fish.tilt.is_finite() && fish.speed.is_finite());
            assert!((0.0..1.0).contains(&fish.phase));
            for (q, p) in fish.pose().joints {
                assert!(q.is_finite() && p.is_finite());
                assert!((q.length() - 1.0).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn swimmer_spine_held_weights_sum_to_one_and_stay_in_bounds() {
        let joints = [0.0_f32, 0.25, 0.5, 0.75, 1.0];
        let mut prev_center = -1.0_f32;
        for x in [-0.1_f32, 0.0, 0.15, 0.35, 0.5, 0.65, 0.85, 1.0, 1.2] {
            let (bones, weights) = spine_held(&joints, x);
            let sum: f32 = weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "x={x} weight sum={sum}");
            let mut center = 0.0_f32;
            for (&b, &w) in bones.iter().zip(weights.iter()) {
                assert!((b as usize) < joints.len(), "x={x} bone oob: {b}");
                assert!(w >= 0.0 && w.is_finite(), "x={x} invalid weight {w}");
                center += joints[b as usize] * w;
            }
            assert!(center + 1e-5 >= prev_center, "x={x} center moved backwards: {center} < {prev_center}");
            prev_center = center;
        }
    }
}
