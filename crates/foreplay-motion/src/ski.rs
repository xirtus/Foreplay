// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Somebody on two skis.
//!
//! Whatever moves them says where their weight is, how long the legs are and
//! how the skis stand ([`Ride`]); this is the body that does it. A ski boot
//! holds the shin, so how deep they bend says how far the hips go back, and
//! the chest comes forward by as much as keeps the weight over the boots.
//! The legs turn under a chest that goes on looking down the hill, and lean
//! further than it. The hand on the side of the next turn sets its pole.

use crate::duo::{Build, Fingers};
use crate::flight::Flight;
use crate::give::Give;
use crate::trick::Trick;
use crate::lounge::{Lounge, Stance, Waits};
use crate::limbs::{Aim, SLANT, One, Shaft, Trunk};
use crate::own::{Style, Upper, smooth};
use crate::skeleton::{Globals, wrap_pi};
use crate::strides::{ANKLE, Carriage, Sole};
use crate::turn::Turning;
use bevy_math::{Mat3, Quat, Vec3};
use std::f32::consts::TAU;

/// From the snow under a ski up to the sole in the boot: ski, binding, boot board.
pub const STACK: f32 = 0.075;
/// The radius of a pole where the hand holds it.
pub const GRIP: f32 = 0.016;
/// How fast a wrist swings a pole round at most, radians a second. A guess: a quick flick.
const WHIPS: f32 = 16.0;
/// And how fast the hand goes to where a pole wants it, metres a second beside the shoulder. A guess.
const HASTE: f32 = 5.0;
/// Seconds a pole takes to its spot, and back from it.
const REACH: f32 = 0.15;
const LEAVE: f32 = 0.24;
/// How much shorter or longer than on film a trick may be.
const TIME: [f32; 2] = [0.72, 1.45];

/// How they ride just now.
#[derive(Clone, Copy, Debug)]
pub struct Ride {
    /// Their weight, at the hips.
    pub at: Vec3,
    /// From between the boots to there.
    pub up: Vec3,
    pub legs: f32,
    pub velocity: Vec3,
    /// The slope under them.
    pub ground: Vec3,
    /// The way the skis point.
    pub yaw: f32,
    /// How long the skis are.
    pub skis: f32,
    /// How far they are tilted, to the left above 0.
    pub edge: f32,
    /// What the snow pushes with, as a share of their weight.
    pub load: f32,
    /// How deep the skis are in the snow.
    pub sunk: f32,
    /// The turn they are after: -1 to the right, 1 to the left.
    pub turn: f32,
    pub tuck: f32,
    /// Sliding sideways to a stop, laid back against it.
    pub stops: f32,
    /// Off the snow.
    pub flies: bool,
    /// Seconds since they left it, and until they are back on it. Before a drop the first is below 0.
    pub flight: [f32; 2],
    /// On a flight without a trick: 0 they fold over their knees, 1 they stay long with their arms up.
    pub tall: f32,
    /// How much of a landing is still in their legs, 1 to 0.
    pub lands: f32,
    /// A trick for this flight, and whether it is done the other way round. It is played if there is time for it.
    pub trick: Option<(&'static Trick, bool)>,
    /// Seconds into a push along with both poles, which stand for the first half second; 0 when they do not push.
    pub shoves: f32,
    /// 1 is feet and knees together, 0 as wide as the hips and wider.
    pub close: f32,
    /// They stand about. It counts once they have stopped.
    pub waits: Option<Waits>,
}

/// A ski, by the spot under the boot: Z to the tip, Y up out of it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ski {
    pub at: Vec3,
    pub turn: Quat,
}

/// A pole from the top of its grip to its tip.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pole {
    pub top: Vec3,
    pub tip: Vec3,
    /// The tip stands in the snow.
    pub set: bool,
}

/// Somebody at this moment. Left, right.
#[derive(Clone, Debug, Default)]
pub struct Skiing {
    pub body: Globals,
    pub fingers: [Fingers; 2],
    pub skis: [Ski; 2],
    pub poles: [Pole; 2],
}

impl Skiing {
    /// `share` of how it was before, joint by joint.
    pub fn fade(&mut self, build: &Build, was: &Self, share: f32) {
        let sk = &build.sk;
        let local = |g: &Globals, j: usize| sk.parents[j].map_or(g.rot[j], |p| g.rot[p].inverse() * g.rot[j]);
        let rot: Vec<Quat> = (0..sk.names.len()).map(|j| local(&self.body, j).slerp(local(&was.body, j), share).normalize()).collect();
        let root = self.body.pos[0].lerp(was.body.pos[0], share);
        sk.fk(root, &rot, &mut self.body);
        for k in 0..2 {
            let (a, b) = (self.skis[k], was.skis[k]);
            self.skis[k] = Ski { at: a.at.lerp(b.at, share), turn: a.turn.slerp(b.turn, share) };
            let (a, b) = (self.poles[k], was.poles[k]);
            let long = a.top.distance(a.tip);
            let top = a.top.lerp(b.top, share);
            let way = (a.tip - a.top).lerp(b.tip - b.top, share).normalize_or(Vec3::NEG_Y);
            self.poles[k] = Pole { top, tip: top + way * long, set: a.set && share < 0.1 };
        }
    }
}

/// How a last pose differs from the one that takes over. It melts away while the new one goes on moving.
///
/// Mixing with a pose that stands still leaps when a joint gets more than half a turn from it; this never does.
#[derive(Clone, Debug)]
pub struct Gap {
    root: Vec3,
    joints: Vec<Quat>,
    skis: [Ski; 2],
    poles: [Quat; 2],
    /// Wrist, turn of the hand and side of the elbow, as the chest sees them.
    hands: [(Vec3, Quat, Vec3); 2],
}

/// Each joint as seen from its parent.
fn locals(build: &Build, g: &Globals) -> Vec<Quat> {
    build.sk.parents.iter().zip(&g.rot).map(|(p, q)| p.map_or(*q, |p| g.rot[p].inverse() * *q)).collect()
}

/// `d` or its twin, whichever is the shorter way.
fn short(d: Quat) -> Quat {
    if d.w < 0.0 { -d } else { d }
}

/// The body on the skis.
#[derive(Clone)]
pub struct Downhill {
    one: One,
    style: Style,
    /// The way the chest faces.
    face: f32,
    bow: f32,
    back: f32,
    /// Hands as seen from their shoulders, and how fast they move.
    hands: [[Vec3; 2]; 2],
    roll: [f32; 2],
    /// The way each pole points, from the hand down.
    down: [Vec3; 2],
    /// How far the snow under its tip has lifted each hand.
    lifts: [f32; 2],
    /// How much higher or lower than the middle each ski is.
    own: [f32; 2],
    /// How far each tail is drawn up behind them, off an edge they fly from.
    tails: [f32; 2],
    /// Which turn it was, and the pole that goes with it: whose, since when, where.
    side: f32,
    plant: [Option<(f32, Vec3)>; 2],
    weight: [f32; 2],
    apart: f32,
    lead: f32,
    air: f32,
    /// What the arms, the back and the legs do on a long flight, and how many there were.
    soars: Flight,
    split: f32,
    /// How much they stand on a wall.
    walls: f32,
    /// The way they face, upright or out from a wall.
    stands: Quat,
    flights: u32,
    /// The trick they are at, the way they went into it, and how much of the body it has.
    does: Option<(&'static Trick, bool, f32)>,
    tricks: f32,
    /// The same for the arms, which begin earlier; and whether the flight is long enough for it.
    reach: f32,
    fits: bool,
    /// The way each elbow points in it, as the chest has it, and how far each forearm is turned.
    elbows: [Option<Vec3>; 2],
    turned: [Option<[Quat; 3]>; 2],
    twists: [f32; 2],
    /// Where in which filmed turn they are, and how far their trunk tilts to a side for it.
    turning: Turning,
    tilts: f32,
    /// How much they lie over the snow with a hand in it.
    low: f32,
    /// How much the free arm goes up because they are nearly down.
    waves: f32,
    /// How far they are in a stop, and to which side they lean in it.
    stops: f32,
    leant: f32,
    /// How much of it is in the arms: a slow stop needs none.
    flung: f32,
    /// Seconds since a roller threw their arms up.
    tossed: f32,
    /// What they do while they stand about, what that is now, and how much of them it has.
    lounge: Lounge,
    stance: Stance,
    idle: f32,
    eyes: Vec3,
    clock: f32,
    /// Waist, back and neck give a little to acceleration and turns.
    give: Option<Give>,
}

/// Where a hand is from its shoulder, out, up and ahead, so many seconds after a roller has thrown them off, and how
/// much of the arm that has. Off film of a ski cross race, 25 pictures a second, where all four racers do it: up and
/// ahead from one seen from the side, out from one who comes at the camera.
fn toss(since: f32) -> (Vec3, f32) {
    const FILM: [[f32; 3]; 7] =
        [[0.14, -0.39, 0.33], [0.19, -0.05, 0.44], [0.19, 0.28, 0.37], [0.15, 0.34, 0.33], [0.15, 0.20, 0.38], [0.15, -0.08, 0.38], [0.14, -0.38, 0.30]];
    // A hand trails what it follows by some hundredths of a second.
    let k = (since + 0.05) / 0.08;
    if k <= 0.0 || k >= 7.5 {
        return (Vec3::ZERO, 0.0);
    }
    let i = (k as usize).min(5);
    let at = Vec3::from(FILM[i]).lerp(FILM[i + 1].into(), (k - i as f32).min(1.0));
    (at, smooth((k / 0.7).min(1.0)) * smooth(((7.5 - k) / 1.5).min(1.0)))
}

/// How far a ski in the air has to dip its tip for the tail to be clear of what lies behind, and no further than the
/// tip has room for, nor than a heel comes up in a boot.
fn clears(at: Vec3, turn: Quat, long: f32, snow: &impl Fn(f32, f32) -> f32) -> f32 {
    const MOST: f32 = 0.80;
    let inside = |dip: f32, spots: &[f32]| {
        let along = turn * Quat::from_rotation_x(dip) * Vec3::Z * long;
        spots.iter().map(|s| at + along * *s).map(|p| snow(p.x, p.z) + 0.03 - p.y).fold(0.0, f32::max)
    };
    let (tail, tip) = ([-0.50, -0.36, -0.22], [0.30, 0.50]);
    // Snow lets a tip in a little.
    let (mut best, room) = ((0.0, inside(0.0, &tail)), inside(0.0, &tip).max(0.18));
    for i in 1..=16 {
        let dip = MOST * i as f32 / 16.0;
        if best.1 <= 0.0 || inside(dip, &tip) > room {
            break;
        }
        let deep = inside(dip, &tail);
        if deep < best.1 - 1e-3 {
            best = (dip, deep);
        }
    }
    best.0
}

impl Downhill {
    #[must_use]
    pub fn new(build: Build, yaw: f32) -> Self {
        let who = (build.size * 1000.0) as usize;
        let give = Give::new(&build.sk);
        let mut one = One::new(build);
        one.calm = true;
        let rest = |s: f32| [Vec3::new(0.15 * s, -0.33, 0.33), Vec3::ZERO];
        Self {
            one,
            style: Style::default(),
            face: yaw,
            bow: 0.4,
            back: 0.0,
            hands: [rest(1.0), rest(-1.0)],
            roll: [0.0; 2],
            down: [Quat::from_rotation_y(yaw) * Vec3::new(0.0, -0.8, -0.6); 2],
            lifts: [0.0; 2],
            own: [0.0; 2],
            tails: [0.0; 2],
            side: 0.0,
            plant: [None; 2],
            weight: [0.0; 2],
            apart: 0.14,
            lead: 0.0,
            air: 0.0,
            soars: Flight { high: 1.0, ..Flight::default() },
            split: 0.0,
            walls: 0.0,
            stands: Quat::IDENTITY,
            flights: 0,
            does: None,
            tricks: 0.0,
            reach: 0.0,
            fits: false,
            elbows: [None; 2],
            turned: [None; 2],
            twists: [0.0; 2],
            turning: Turning::new(who),
            tilts: 0.0,
            low: 0.0, waves: 0.0, stops: 0.0, leant: 1.0, flung: 0.0, tossed: 9.0,
            lounge: Lounge::new(who as u32),
            stance: Stance::default(),
            idle: 0.0,
            eyes: Quat::from_rotation_y(yaw) * Vec3::Z * 10.0,
            clock: 0.0,
            give,
        }
    }

    #[must_use]
    pub fn build(&self) -> &Build {
        &self.one.build
    }

    /// How long their poles are: held upright on the snow, the elbow is square.
    #[must_use]
    pub fn pole(&self) -> f32 {
        1.19 * self.one.build.size
    }

    /// Everything on the snow `dt` seconds later. `snow` is how high it lies.
    pub fn step(&mut self, dt: f32, ride: &Ride, snow: impl Fn(f32, f32) -> f32, now: &mut Skiing) {
        let first = self.clock == 0.0;
        self.clock += dt;
        let size = self.one.build.size;
        let near = |rate: f32| 1.0 - (-rate * dt).exp();
        let flat = ride.velocity.with_y(0.0);
        let fast = flat.length();

        // The skis. The inner one goes ahead in a curve, and is drawn up as far as the slope is up there.
        let ahead = Quat::from_rotation_y(ride.yaw) * Vec3::Z;
        let n = ride.ground;
        let left = n.cross(ahead).normalize_or(Vec3::X);
        let ahead = left.cross(n);
        let flies = f32::from(u8::from(ride.flies));
        self.air += (flies - self.air) * near(if ride.flies { 5.0 } else { 14.0 });
        // A long flight has its own movement. Which arm goes up changes from one to the next.
        let [since, left_] = ride.flight;
        let whole = since.max(0.0) + left_;
        let full = 0.45 - 0.25 * ride.tall;
        let big = if since > -0.16 && whole > 0.0 { ((whole - full) / full).clamp(0.0, 1.0) } else { 0.0 };
        if big > 0.0 && self.soars.big < 0.05 {
            self.flights += 1;
            self.soars.high = if (self.flights + (size * 100.0) as u32).is_multiple_of(2) { 1.0 } else { -1.0 };
        }
        self.soars.big += (big - self.soars.big) * near(if big > self.soars.big { 14.0 } else { 7.0 });
        if big > 0.0 {
            self.soars.tall = ride.tall;
            // Arms that swing up fast trail what they follow by some hundredths of a second.
            self.soars.at = (since + 0.06 * ride.tall) / whole;
        }
        let film = self.soars.moment();
        // A roller that is more than legs can swallow throws them off it still folded, and both arms fly up.
        self.tossed += dt;
        let thrown = ride.flies && (0.02..0.12).contains(&since) && (0.25..0.75).contains(&whole) && ride.legs < 0.80 * size;
        if thrown && fast > 7.0 && self.turning.on < 0.3 && ride.trick.is_none() && self.tossed > 1.5 {
            self.tossed = 0.0;
        }
        self.split += (film.split * self.soars.big * flies - self.split) * near(12.0);
        let apart = (0.060 + (0.022 + 0.034 * self.turning.on * (1.0 - ride.close)) * ride.edge.abs().min(1.0) - 0.02 * (ride.sunk / 0.3).min(1.0)) * (1.0 - 0.30 * ride.close) * size;
        self.apart += (apart - self.apart) * near(6.0);
        self.lead += (0.08 * ride.edge.sin() * size - self.lead) * near(8.0);
        let foot = ride.at - ride.up * ride.legs;
        let level = snow(foot.x, foot.z);
        for (k, ski) in now.skis.iter_mut().enumerate() {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let at = foot + left * (s * self.apart) + ahead * (s * self.lead);
            // Each on its own piece of the slope.
            let own = (snow(at.x, at.z) - level) - (at.y - foot.y);
            // In deep snow both stand on what they have packed, and the wall of the trench is no slope.
            let own = own.clamp(-0.12, 0.12) * (1.0 - 0.7 * ride.close) * size;
            // On a crest or in a hollow the snow under the boot is not where the whole ski is on average.
            let own = (own + (level - foot.y).clamp(-0.05, 0.05)) * (1.0 - self.air) * (1.3 - ride.sunk / 0.15).clamp(0.0, 1.0);
            // A foot follows as fast as a leg can.
            self.own[k] += ((own - self.own[k]) * near(35.0)).clamp(-2.5 * dt, 2.5 * dt);
            let at = at + Vec3::Y * self.own[k];
            // In the air the tips hang back a little, and one more than the other.
            let turn = Quat::from_mat3(&Mat3::from_cols(left, n, ahead)) * Quat::from_rotation_z(-ride.edge) * Quat::from_rotation_x(-0.05 * self.air + 0.03 * s * self.air);
            // On a long flight one foot goes ahead and the other trails, its tip down; the skis cross a little.
            let first = s * self.soars.high < 0.0;
            let (off, dips, swings) = if first { (ahead * 0.20 + n * 0.12, -0.10, 0.10) } else { (n * 0.10 - ahead * 0.32, 0.85, -0.16) };
            let at = at + off * (self.split * size);
            let turn = Quat::from_axis_angle(n, swings * s * self.split) * turn * Quat::from_rotation_x(dips * self.split);
            // Off an edge the tails are still over it: they draw the heels up, so that the skis go by it.
            // Just before they land from a hop the snow under the tails is where they want to be. Slowly over an edge
            // it is still the edge.
            let up = if ride.flies && self.does.is_none() && (ride.flight[1] > 0.15 || ride.tall > 0.0) { clears(at, turn, ride.skis, &snow) } else { 0.0 };
            self.tails[k] += ((up - self.tails[k]) * near(if up > self.tails[k] { 60.0 } else { 7.0 })).clamp(-3.0 * dt, 9.0 * dt);
            let turn = turn * Quat::from_rotation_x(self.tails[k]);
            *ski = Ski { at, turn: turn.normalize() };
        }
        let soles = [0, 1].map(|k: usize| {
            let Ski { at, turn } = now.skis[k];
            Sole { ankle: at + turn * Vec3::new(0.0, STACK + ANKLE * size, -0.03 * size), turn, toe: 0.0 }
        });

        // Standing about.
        let waits = ride.waits.filter(|_| fast < 0.4 && !ride.flies);
        if let Some(w) = waits {
            self.stance = self.lounge.step(dt, w.talks);
        }
        self.idle += (f32::from(u8::from(waits.is_some())) - self.idle).clamp(-3.0 * dt, 1.4 * dt);
        let idle = smooth(self.idle);

        // The chest goes where they go, not where the skis are turned to.
        if fast > 0.8 {
            let to = flat.x.atan2(flat.z);
            // Backwards they look over a shoulder, and the chest goes with it some of the way.
            let off = wrap_pi(to - ride.yaw);
            let to = if off.abs() > 1.7 { ride.yaw + 0.55 * off.signum() } else { to };
            // In a stop the chest is half on the way over the skis, off film.
            let to = to - 0.6 * wrap_pi(to - ride.yaw) * self.stops;
            self.face = wrap_pi(self.face + wrap_pi(to - self.face) * near(2.6));
        } else {
            // Half of the way to whom they talk with; the head does the rest.
            let to = waits.map_or(0.0, |w| wrap_pi((w.looks - ride.at).x.atan2((w.looks - ride.at).z) - ride.yaw).clamp(-1.5, 1.5) * 0.5);
            self.face = wrap_pi(self.face + wrap_pi(ride.yaw + to - self.face) * near(3.0));
        }
        let counter = wrap_pi(self.face - ride.yaw).clamp(-1.15, 1.15);
        self.face = wrap_pi(ride.yaw + counter);

        // What a boot lets them do: the shin leans ahead so much and no further.
        let sk = &self.one.build.sk;
        let [_, shin, ankle] = self.one.joints.legs[0];
        let (thigh, shin) = (sk.offsets[shin].length(), sk.offsets[ankle].length());
        let high = (ride.legs - STACK - ANKLE * size - 0.05 * size).max(0.15 * size);
        let bent = (1.0 - high / (thigh + shin)).clamp(0.0, 1.0);
        let lean = 0.20 + 0.28 * (bent / 0.40).min(1.0);
        let up_thigh = (high - shin * lean.cos()).clamp(-0.6 * thigh, 0.99 * thigh);
        let back = shin * lean.sin() - (thigh * thigh - up_thigh * up_thigh).sqrt() - 0.03 * size;
        self.back = if first { back } else { self.back + (back - self.back) * near(25.0) };
        // Trunk, head and arms are six tenths of them and lie so far above the hips; the thighs count too.
        let bow = (-0.62 * self.back / (0.6 * 0.42 * size)).clamp(0.20, 0.94).asin();
        // What they did on film at this moment of such a turn.
        self.turning.step(dt, ride.up.dot(left).clamp(-1.0, 1.0).asin(), ride.sunk);
        // On the wall of a halfpipe the whole body stands out from it.
        let walls = smooth(((0.76 - n.y) / 0.24).clamp(0.0, 1.0));
        self.walls += (walls - self.walls) * near(12.0);
        let walls = self.walls;
        let turns = self.turning.on * (1.0 - ride.tuck) * (1.0 - self.air) * (1.0 - self.soars.big) * (1.0 - walls) * (1.0 - self.stops);
        let moment = self.turning.moment(0.12);
        let bow = bow + moment.fold * turns;
        let bow = bow.max(1.25 * ride.tuck) + 0.10 * self.air;
        let bow = bow + (film.fold - bow) * self.soars.big;
        // Off film: deep in a landing the chest is up over the boots.
        let bow = bow + (0.22 - bow) * smooth((1.6 * ride.lands).min(1.0));
        // They fall onto both poles, and come up as the arms swing forward again.
        let bow = bow + 0.45 * if ride.shoves > 0.0 { ((ride.shoves / 1.1) * std::f32::consts::PI).sin().powi(2) } else { 0.0 };
        let bow = bow + self.stance.folds * idle;
        self.bow = if first { bow.min(1.30) } else { self.bow + (bow.min(1.30) - self.bow) * near(12.0) };

        // Legs lean, the hips stay nearly level with the snow, so both knees bend about the same.
        let turned = Quat::from_rotation_y(ride.yaw + 0.42 * counter);
        let side = (ride.up.dot(left)).clamp(-1.0, 1.0).asin();
        let over = ride.up.dot(ahead).clamp(-1.0, 1.0).asin();
        let pitch = n.dot(turned * Vec3::Z).clamp(-1.0, 1.0).asin();
        let turn = turned * Quat::from_rotation_x((0.6 * pitch + 0.4 * over).clamp(-0.6, 0.6)) * Quat::from_rotation_z(0.62 * left.y.clamp(-0.7, 0.7).asin() - 0.12 * side) * Quat::from_rotation_x(0.45 * self.bow);
        let on_wall = {
            let z = ahead.reject_from_normalized(ride.up).normalize_or(ahead);
            Quat::from_mat3(&Mat3::from_cols(ride.up.cross(z), ride.up, z)) * Quat::from_rotation_y(0.42 * counter * (1.0 - 0.6 * walls))
        };
        // Hands and eyes go by that too.
        self.stands = Quat::from_rotation_y(self.face).slerp(on_wall, walls);
        let on_wall = on_wall * Quat::from_rotation_x(0.45 * self.bow);
        let turn = turn.slerp(on_wall, walls);
        let mut hips = ride.at + ahead * self.back + left * (self.stance.shift * idle * size);
        // Legs come to their full length slowly: the last few centimetres go softly, and along the leg. Straight down
        // it would be twice as far for somebody who lies in a turn.
        for _ in 0..2 {
            for s in 0..2 {
                hips -= self.one.stretch(s, hips, turn, soles[s].ankle, 0.02 * size);
            }
        }
        let breath = (self.clock * TAU / 2.6).sin();
        // The shoulder of the high arm comes forward and up.
        let twist = self.soars.high * self.soars.big * film.hands[0].y * (1.0 - self.soars.tall);
        let bend = Vec3::new(0.55 * self.bow, 0.06 * side - 0.30 * twist, 0.58 * counter - 0.45 * twist);
        let mut c = Carriage { hips, turn, upper: Upper::standing(&self.style, breath), w: 0.0, bend, soles, knees: [0.05; 2], arms: [[0.15, 0.6, 0.5]; 2] };
        let g = &mut now.body;
        self.one.carry(&c, g);
        // The back bends to a side until the trunk tilts as it did on film.
        let to = moment.side * self.turning.way * self.turning.more();
        // Somebody laid over 60 degrees does not hold the trunk up any more: it follows the legs.
        let low = smooth((side.abs() - 0.78) / 0.22) * turns;
        self.low += (low - self.low) * near(9.0);
        // Another filmed one lies at 70 degrees and more, a hand on the snow, and the free arm goes straight up.
        let waves = smooth((side.abs() - 1.02) / 0.26) * turns;
        self.waves += (waves - self.waves) * near(6.0);
        self.stops += (ride.stops * (1.0 - self.air) - self.stops) * near(7.0);
        if self.stops < 0.1 {
            self.leant = side.signum();
            self.flung = ((fast - 4.0) / 4.0).clamp(0.0, 1.0);
        }
        // The legs lie back against it, and the trunk about half as far.
        let to = to + (0.5 * side - to) * self.stops;
        let to = to + (0.87 * side - to) * self.low * (1.0 - self.stops);
        self.tilts += (to - self.tilts) * near(16.0);
        let turns = turns.max(self.stops);
        if turns > 0.01 {
            let across = Quat::from_rotation_y(self.face) * Vec3::X;
            for _ in 0..2 {
                let [low, high] = [0, 3].map(|i: usize| g.pos[self.one.joints.trunk[i]]);
                let is = (high - low).dot(across).atan2((high - low).y);
                c.bend.y = (c.bend.y + 1.3 * turns * (self.tilts - is)).clamp(-0.6, 0.6);
                self.one.carry(&c, g);
            }
        }

        // Eyes a few turns ahead, on the snow.
        let way = if fast > 1.0 { flat / fast } else { ahead.with_y(0.0).normalize_or(Vec3::Z) };
        let far = 5.0 + 1.1 * fast;
        let spot = ride.at + way * far;
        let spot = spot.with_y(snow(spot.x, spot.z)) - ride.at;
        let (spot, quick) = match waits {
            Some(w) => {
                // At their face, or past it down the hill; a nod is the eyes going down with the head.
                let to = w.looks - ride.at;
                let to = if self.stance.meets { to } else { Quat::from_rotation_y(ride.yaw) * Vec3::new(3.0 * self.stance.shift.signum(), 0.0, 10.0) + n.with_y(0.0) * 14.0 };
                (to - Vec3::Y * (to.with_y(0.0).length() * self.stance.nod), 9.0)
            }
            None => (spot, 5.0),
        };
        self.eyes += (spot - self.eyes) * near(quick);
        self.one.look(self.stands, &Trunk { look: Vec3::ONE, ..Trunk::default() }, ride.at + self.eyes, g);
        let mut arm_give = Quat::IDENTITY;
        if let Some(give) = &mut self.give {
            if self.does.is_some() && self.tricks >= 1.0 && self.reach >= 1.0 {
                give.reset();
            } else {
                let chest = self.one.joints.trunk[3];
                let before = g.rot[chest];
                give.rides(dt, &self.one, g);
                // Keep free arms in the chest's given frame so torso inertia does not twist the shoulder past its limit.
                arm_give = (g.rot[chest] * before.inverse()).normalize();
            }
        }

        if waits.is_some() {
            self.rests(dt, ride, &snow, g);
        } else {
            self.plants(dt, ride, foot, (ahead, left), fast, &snow);
        }
        for k in 0..2 {
            now.poles[k] = self.arm(dt, k, ride, fast, arm_give, &snow, g);
            now.fingers[k] = Fingers { curl: 0.92, ..Fingers::default() };
        }
        self.trick(dt, ride, now);
    }

    /// A filmed trick over what they would do else.
    fn trick(&mut self, dt: f32, ride: &Ride, now: &mut Skiing) {
        let size = self.one.build.size;
        let [since, left] = ride.flight;
        let whole = since + left;
        // The arms go for it before the edge comes, or they would have to jump there once in the air.
        let soon = !ride.flies && (-0.2..=0.05).contains(&since);
        if self.does.is_none()
            && let (Some((t, mirrored)), true) = (ride.trick, soon || (ride.flies && since < 0.12))
        {
            self.does = Some((t, mirrored, 0.0));
        }
        let Some((trick, mirrored, yaw)) = &mut self.does else { return };
        if soon || (ride.flies && since < 0.12) {
            *yaw = ride.velocity.x.atan2(ride.velocity.z);
            self.fits = soon || (TIME[0]..TIME[1]).contains(&(whole / trick.lasts()));
        }
        let (trick, mirrored, yaw) = (*trick, *mirrored, *yaw);
        // In as they leave the snow, out as they reach for it again.
        let on = |yes: bool| f32::from(u8::from(yes && self.fits));
        let (body, arms) = (on(ride.flies && left > 0.12), on((ride.flies && left > 0.12) || soon));
        self.tricks += (body - self.tricks).clamp(-dt / 0.22, dt / 0.12);
        self.reach += (arms - self.reach).clamp(-dt / 0.45, dt / 0.40);
        if self.tricks <= 0.0 && self.reach <= 0.0 {
            (self.does, self.elbows, self.turned, self.twists) = (None, [None; 2], [None; 2], [0.0; 2]);
            return;
        }
        let share = if ride.flies { since / whole.max(0.1) } else { f32::from(u8::from(self.tricks > 0.0)) };
        let shape = trick.at(share, mirrored);
        // The film's lengths are of somebody of 1.78 m, and size 1 is somebody of 1.75 m.
        let k = size * (1.75 / 1.78);
        let turn = Quat::from_rotation_y(yaw) * shape.turn;
        // They turn about their weight, which flies as anything thrown does.
        let ends = [trick.at(0.0, mirrored), trick.at(1.0, mirrored)].map(|s| Quat::from_rotation_y(yaw) * s.turn * s.weight());
        let hips = ride.at + (ends[0].lerp(ends[1], share) - turn * shape.weight()) * k;
        let soles = [0, 1].map(|i: usize| {
            let s = shape.sides[i];
            let up = (turn * (s.knee - s.ankle)).normalize_or(turn * Vec3::Y);
            let z = turn * s.ski;
            let x = up.cross(z).normalize_or(turn * Vec3::X);
            let foot = Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z)).normalize();
            Sole { ankle: hips + turn * s.ankle * k, turn: foot, toe: 0.0 }
        });
        let mut does = now.clone();
        let g = &mut does.body;
        // Who reaches for a ski rounds the back and goes down on that side.
        let holds = trick.holds(share, mirrored);
        let bend = holds.map_or(Vec3::ZERO, |(i, w, _)| Vec3::new(trick.folds, if i == 0 { 0.35 } else { -0.35 }, 0.0) * w);
        let c = Carriage { hips, turn, upper: Upper::standing(&self.style, 0.0), w: 0.0, bend, soles, knees: [0.05; 2], arms: [[0.15, 0.6, 0.5]; 2] };
        self.one.carry(&c, g);
        for (i, sole) in soles.iter().enumerate() {
            let leg = self.one.joints.legs[i];
            let s = shape.sides[i];
            // Thigh and shin point as on film, whatever their length is here.
            let out = Vec3::X * if i == 0 { 0.1 } else { -0.1 };
            let [thigh, shin] = [(leg[1], s.knee - out), (leg[2], s.ankle - s.knee)].map(|(j, way)| way.normalize_or(Vec3::NEG_Y) * self.one.build.sk.offsets[j].length());
            let ankle = g.pos[leg[0]] + turn * (thigh + shin);
            self.one.limb(leg, ankle, turn * (s.knee - s.ankle * 0.5 + Vec3::Z * 0.06), Vec3::NEG_Y, Vec3::Z, g);
            self.one.set(leg[2], sole.turn, g);
            // The ski is where the boot really is.
            let at = g.pos[leg[2]] - sole.turn * Vec3::new(0.0, STACK + ANKLE * size, -0.03 * size);
            does.skis[i] = Ski { at, turn: sole.turn };
        }
        let chest = g.rot[self.one.joints.trunk[3]];
        let near = |rate: f32| 1.0 - (-rate * dt).exp();
        // As they go round, the poles are flung out behind the back and to the head; without that, and before the snow, they hang down.
        let part = 0.08 / whole.max(0.1);
        let [a, b] = [share - part, share + part].map(|x| x.clamp(0.0, 1.0));
        let spin = trick.at(a, mirrored).turn.angle_between(trick.at(b, mirrored).turn) / ((b - a) * whole.max(0.1));
        let spins = smooth(((spin - 1.5) / 2.5).clamp(0.0, 1.0)) * smooth(((left - 0.05) / 0.35).clamp(0.0, 1.0));
        for (i, side) in shape.sides.iter().enumerate() {
            let s = if i == 0 { 1.0 } else { -1.0 };
            let [_, arm, fore, wrist] = self.one.joints.arms[i];
            let long = |j: usize| self.one.build.sk.offsets[j].length();
            let (up, low) = ((turn * side.elbow).normalize_or(chest * Vec3::NEG_Y), (turn * (side.wrist - side.elbow)).normalize_or(chest * Vec3::NEG_Y));
            let to = up * long(fore) + low * long(wrist);
            let to = match holds {
                Some((hand, w, along)) if hand == i => {
                    // The outer edge of the ski, and the fist above it.
                    let ski = does.skis[i];
                    let edge = ski.at + ski.turn * Vec3::new(0.06 * s, 0.01, along * size);
                    let way = (edge - g.pos[arm]).normalize_or(low);
                    to.lerp((edge - way * (0.09 * size) - g.pos[arm]).clamp_length_max(0.985 * (long(fore) + long(wrist))), w)
                }
                _ => to,
            };
            // A nearly straight arm does not say where its elbow points: back, then.
            let bends = up.reject_from_normalized(to.normalize_or(up)) * 2.0 + chest * Vec3::new(0.05 * s, -0.08, -0.25);
            let bends = chest.inverse() * bends.normalize_or(chest * Vec3::NEG_Z);
            let old = self.elbows[i].unwrap_or(bends);
            let bends = old.lerp(bends, near(16.0)).normalize_or(bends);
            self.elbows[i] = Some(bends);
            self.one.limb([arm, fore, wrist], g.pos[arm] + to, chest * bends, Vec3::X * s, Vec3::NEG_Z, g);
            for j in [arm, fore] {
                let up = g.rot[self.one.build.sk.parents[j].expect("a parent")];
                let q = up * self.one.rules.rules[j].map_or(up.inverse() * g.rot[j], |r| r.ease(up.inverse() * g.rot[j]));
                self.one.set(j, q, g);
            }
            // The hand goes on from the forearm, and both turn so that the pole trails.
            let palm = &self.one.build.palms[i];
            let faces = palm.faces.normalize();
            let fingers = Quat::from_axis_angle(faces, -SLANT * s) * palm.fingers.reject_from_normalized(faces).normalize_or(Vec3::X * s);
            let shaft = fingers.cross(faces) * s;
            let hangs = (chest * Vec3::new(0.25 * s, -0.55, -0.60).lerp(Vec3::new(0.40 * s, 0.35, -0.85), spins)).normalize();
            let seen = g.rot[fore].inverse() * hangs;
            let twist = f32::atan2(shaft.cross(seen).x, shaft.y * seen.y + shaft.z * seen.z).clamp(-1.0, 1.0);
            self.twists[i] += (twist - self.twists[i]) * near(9.0);
            self.one.set(fore, g.rot[fore] * Quat::from_rotation_x(0.6 * self.twists[i]), g);
            self.one.set(wrist, g.rot[fore] * Quat::from_rotation_x(0.4 * self.twists[i]), g);
            // Where a limit or a gap in the film would make an arm leap, it goes there as fast as an arm can.
            for (j, was) in [arm, fore, wrist].into_iter().zip(self.turned[i].get_or_insert_with(|| [arm, fore, wrist].map(|j| self.one.own(j, g)))) {
                let want = self.one.own(j, g);
                let gap = was.angle_between(want);
                *was = was.slerp(want, (16.0 * dt / gap.max(1e-4)).min(near(30.0))).normalize();
            }
            for (j, own) in [arm, fore, wrist].into_iter().zip(self.turned[i].expect("just filled")) {
                let up = g.rot[self.one.build.sk.parents[j].expect("a parent")];
                self.one.set(j, up * own, g);
            }
            // It has some play in the fist.
            let down = (g.rot[wrist] * shaft + hangs).normalize_or(hangs);
            let top = g.pos[wrist] + g.rot[wrist] * (palm.at + faces * GRIP) - down * (0.06 * size);
            does.poles[i] = Pole { top, tip: top + down * self.pole(), set: false };
        }
        let (w, reach) = (smooth(self.tricks), smooth(self.reach));
        if w < 1.0 || reach < 1.0 {
            // The arms have a share of their own.
            let sk = &self.one.build.sk;
            let own = |g: &Globals, j: usize| (g.rot[sk.parents[j].unwrap_or(j)].inverse() * g.rot[j]).normalize();
            let joints: Vec<usize> = (0..sk.names.len()).filter(|j| std::iter::successors(Some(*j), |j| sk.parents[*j]).any(|j| self.one.joints.arms.iter().any(|a| a[0] == j))).collect();
            let turns: Vec<Quat> = joints.iter().map(|j| own(&now.body, *j).slerp(own(&does.body, *j), reach)).collect();
            let poles = [0, 1].map(|i| {
                let hand = self.one.joints.arms[i][3];
                let local = |s: &Skiing| s.body.rot[hand].inverse() * (s.poles[i].top - s.body.pos[hand]);
                (local(now).lerp(local(&does), reach), now.poles[i], does.poles[i])
            });
            does.fade(&self.one.build, now, 1.0 - w);
            let mut rot: Vec<Quat> = (0..sk.names.len()).map(|j| sk.parents[j].map_or(does.body.rot[j], |_| own(&does.body, j))).collect();
            for (j, t) in joints.iter().zip(turns) {
                rot[*j] = t;
            }
            sk.fk(does.body.pos[0], &rot, &mut does.body);
            for (i, (at, was, new)) in poles.into_iter().enumerate() {
                let hand = self.one.joints.arms[i][3];
                let top = does.body.pos[hand] + does.body.rot[hand] * at;
                let way = (was.tip - was.top).lerp(new.tip - new.top, reach).normalize_or(Vec3::NEG_Y);
                does.poles[i] = Pole { top, tip: top + way * self.pole(), set: was.set && reach < 0.1 };
            }
        }
        *now = does;
    }

    /// The poles of somebody who stands about: each is set down where the hand goes, and stays there until the hand
    /// goes elsewhere.
    fn rests(&mut self, dt: f32, ride: &Ride, snow: &impl Fn(f32, f32) -> f32, g: &Globals) {
        let size = self.one.build.size;
        for k in 0..2 {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let goal = self.stance.hands[k];
            let tip = g.pos[self.one.joints.arms[k][1]] + self.stands * (goal * size + Vec3::new(-0.06 * s, -0.98, 0.12) * self.pole());
            let there = (self.hands[k][0] - goal).length() < 0.12;
            match self.plant[k] {
                None if self.stance.set[k] && there && self.weight[k] < 0.01 => {
                    self.plant[k] = Some((0.0, tip.with_y(snow(tip.x, tip.z) - 0.04 - (0.9 * ride.sunk).min(0.4 * size))));
                }
                Some((_, spot)) if !self.stance.set[k] || (tip - spot).with_y(0.0).length() > 0.20 * size => self.plant[k] = None,
                _ => {}
            }
            let to = f32::from(u8::from(self.plant[k].is_some()));
            let rate = dt / if to > 0.5 { 0.30 } else { LEAVE };
            self.weight[k] += (to - self.weight[k]).clamp(-rate, rate);
        }
    }

    /// A new turn begins with the pole on its side.
    fn plants(&mut self, dt: f32, ride: &Ride, foot: Vec3, (ahead, left): (Vec3, Vec3), fast: f32, snow: &impl Fn(f32, f32) -> f32) {
        let size = self.one.build.size;
        let side = if ride.turn.abs() > 0.2 { ride.turn.signum() } else { self.side };
        if side != self.side {
            self.side = side;
            let k = usize::from(side < 0.0);
            if fast > 1.5 && !ride.flies && ride.tuck < 0.3 && self.plant[k].is_none() {
                // Where the boots will be, a little down the hill from there.
                let way = ride.velocity.normalize_or(ahead);
                let out = Vec3::Y.cross(way).normalize_or(left);
                let p = foot + ride.velocity * REACH + way * (0.42 * size) + out * (0.38 * side * size);
                self.plant[k] = Some((0.0, p.with_y(snow(p.x, p.z) - 0.04 - (0.9 * ride.sunk).min(0.4 * size))));
            }
        }
        if ride.shoves > 0.0 && ride.shoves < 0.1 && !ride.flies {
            for k in 0..2 {
                if self.plant[k].is_none() {
                    let p = foot + ahead * (0.30 * size) + left * (if k == 0 { 0.30 } else { -0.30 } * size);
                    self.plant[k] = Some((0.0, p.with_y(snow(p.x, p.z) - 0.04 - (0.9 * ride.sunk).min(0.4 * size))));
                }
            }
        }
        for k in 0..2 {
            let mut to = 0.0;
            if let Some((t, spot)) = &mut self.plant[k] {
                *t += dt;
                to = 1.0;
                // Past them, or too long: it comes out.
                let gone = (foot - *spot).dot(ride.velocity.normalize_or(ahead));
                let shoves = ride.shoves > 0.0 && ride.shoves < 0.5;
                if gone > 0.12 * size && !shoves || *t > 0.7 || ride.flies {
                    self.plant[k] = None;
                }
            }
            let rate = if to > 0.5 { dt / REACH } else { dt / LEAVE };
            self.weight[k] += (to - self.weight[k]).clamp(-rate, rate);
        }
    }

    fn arm(&mut self, dt: f32, k: usize, ride: &Ride, fast: f32, arm_give: Quat, snow: &impl Fn(f32, f32) -> f32, g: &mut Globals) -> Pole {
        let size = self.one.build.size;
        let long = self.pole();
        let near = |rate: f32| 1.0 - (-rate * dt).exp();
        let s = if k == 0 { 1.0 } else { -1.0 };
        let shoulder = g.pos[self.one.joints.arms[k][1]];
        let heading = if self.plant[k].is_none() { arm_give * self.stands } else { self.stands };
        let (w, tuck, air) = (smooth(self.weight[k]), ride.tuck, self.air);
        // Before them and apart, where they can see both; wider the less there is to stand on.
        let quiet = Vec3::new(0.14 * s, -0.35, 0.33);
        let open = Vec3::new(0.30 * s, -0.20, 0.30);
        let egg = Vec3::new(-0.10 * s, -0.12, 0.44);
        let reach = Vec3::new(0.12 * s, -0.24, 0.45);
        let turns = self.turning.on * (1.0 - tuck) * (1.0 - air) * (1.0 - self.soars.big);
        let moment = self.turning.moment(0.20);
        let film = if s * self.turning.way > 0.0 { moment.inner } else { moment.outer };
        let quiet = quiet.lerp(Vec3::new(film.x * s, film.y, film.z), turns);
        // Laid right over, the inner hand drags through the snow and the outer one balances it, off film.
        let inner = s * self.turning.way > 0.0;
        // Sliding to a stop: the hand up the hill low behind them, the other over their head, off film.
        let quiet = quiet.lerp(if s * self.leant > 0.0 { Vec3::new(0.20 * s, -0.48, 0.02) } else { Vec3::new(0.32 * s, 0.38, 0.08) }, self.stops * self.flung);
        let quiet = quiet.lerp(if inner { Vec3::new(0.04 * s, -0.52, 0.0) } else { Vec3::new(0.53 * s, 0.06, -0.03).lerp(Vec3::new(0.26 * s, 0.46, -0.05), self.waves) }, self.low * (1.0 - self.stops));
        let goal = quiet.lerp(open, 0.8 * air).lerp(egg, tuck).lerp(reach, 0.8 * w * (1.0 - self.idle));
        let wild = self.soars.moment().hands[usize::from(s * self.soars.high < 0.0)];
        let goal = goal.lerp(Vec3::new(wild.x * s, wild.y, wild.z), self.soars.big);
        // And the hands are out in front of the knees, off the same film.
        let goal = goal.lerp(Vec3::new(0.12 * s, -0.30, 0.38), smooth((1.6 * ride.lands).min(1.0)));
        // Standing about, in one of the ways off film.
        let goal = goal.lerp(self.stance.hands[k], smooth(self.idle));
        // Thrown off a roller, off film; the second arm is a frame or two behind the first.
        let (at, big) = toss(self.tossed - if s * self.soars.high < 0.0 { 0.05 } else { 0.0 });
        let goal = goal.lerp(Vec3::new(at.x * s, at.y, at.z), big);
        // Arms are loose: a push from below sinks them, and they swing back.
        let goal = goal - Vec3::Y * (0.05 * (ride.load - 1.0).clamp(-1.0, 1.5));
        let [at, speed] = &mut self.hands[k];
        let q = 13.0 + ((11.0 + 8.0 * self.soars.tall) * self.soars.big).max(17.0 * big);
        *speed = (*speed + (goal - *at) * (q * q * dt)) / (1.0 + q * dt).powi(2);
        *at += *speed * dt;
        let mut top = shoulder + heading * *at * size;
        if inner && self.low > 0.0 {
            top.y = top.y.max(snow(top.x, top.z) + 0.05);
        }
        // Free, the pole trails back and out; in a tuck it lies under the arm.
        let trail = Vec3::new((0.20 + (0.25 + 0.45 * self.soars.tall) * self.soars.big) * s, -0.62, 0.40 * self.soars.big - 0.30 - 0.45 * (fast / 9.0).min(1.0)).lerp(Vec3::new(0.10 * s, -0.12, -1.0), tuck);
        let mut down = (heading * trail).normalize();
        let mut set = false;
        // The hand holds the shaft a little under its top.
        if let Some((_, spot)) = &mut self.plant[k] {
            let to = (*spot - top).normalize_or(down);
            // Once the tip stands, it is the hand that goes round it. In soft snow the tip sinks further
            // before the hand goes up to the shoulder.
            let mut held = *spot - to * long;
            let high = (held.y - (shoulder.y - 0.16 * size)).clamp(0.0, 1.4 * ride.sunk);
            held.y -= high;
            spot.y -= high * near(20.0);
            let spot = *spot;
            let hand = shoulder + (held - shoulder).clamp_length_max(0.56 * size);
            top = top.lerp(hand, w * w);
            // And it goes there as fast as a hand does, also when the snow has come up under the tip.
            let was = shoulder + heading * *at * size;
            top = was + (top - was).clamp_length_max(HASTE * dt * size);
            down = down.lerp((spot - top).normalize_or(down), w).normalize_or(down);
            set = w > 0.97 && (top + down * long).distance(spot) < 0.08;
            // From where it is now it goes on when the tip comes out.
            let (was, local) = (*at, heading.inverse() * (top - shoulder) / size);
            *at = local;
            *speed = speed.lerp(((local - was) / dt).clamp_length_max(2.5), 0.3);
        } else if w > 0.0 {
            // Out of the snow behind them, tip last.
            down = down.lerp(heading * Vec3::new(0.12 * s, -0.75, -0.62), w).normalize_or(down);
        }
        if set {
            self.lifts[k] -= self.lifts[k] * near(9.0);
        }
        // A pole swings, it does not jump.
        let was = self.down[k];
        // No wrist whips it round at once; a tip that would need that has come loose.
        let whips = |to: Vec3| {
            let turns = was.angle_between(to);
            if turns > WHIPS * dt { (was.slerp(to, WHIPS * dt / turns).normalize_or(to), true) } else { (to, false) }
        };
        down = self.down[k].lerp(down, near(9.0 + 7.0 * self.soars.big + 67.0 * w * f32::from(u8::from(self.plant[k].is_some())))).normalize_or(down);
        let (calm, late) = whips(down);
        down = calm;
        set &= !late;
        if !set {
            // Snow that comes up behind them lifts the hand too, or the wrist would have to bend for all of it.
            let tip = top + down * long;
            let lifts = (0.6 * (snow(tip.x, tip.z) + 0.02 - tip.y)).clamp(0.0, 0.12 * size) * (1.0 - air) * (1.0 - 4.0 * self.soars.big).max(0.0) * (1.0 - w);
            self.lifts[k] += (lifts - self.lifts[k]) * near(if lifts > self.lifts[k] { 9.0 } else { 20.0 });
            top.y += self.lifts[k];
            // It never goes through the snow, but into soft snow on the way to its spot.
            let into = if self.plant[k].is_some() { w * (ride.sunk / 0.15).clamp(0.0, 1.0) } else { 0.0 };
            // Not where the ground is about to end.
            let firm = (1.0 - self.soars.big) * (1.0 - air) * (-ride.flight[0] / 0.2).clamp(0.0, 1.0);
            let under = |tip: Vec3| {
                let deep = snow(tip.x, tip.z) + 0.02 - tip.y;
                deep - into * deep.clamp(0.0, ride.sunk + 0.08)
            };
            for n in 0..4 {
                let tip = top + down * long;
                let deep = under(tip);
                if deep > 0.0 {
                    // Out of a steep bank the pole swings aside and back, not up; what is left then goes up.
                    let steep = |to: Vec3| ((snow(tip.x + to.x, tip.z + to.z) - snow(tip.x - to.x, tip.z - to.z)) / 0.2).clamp(-0.8, 0.8) * firm;
                    let out = Vec3::new(-steep(Vec3::X * 0.1), 1.0, -steep(Vec3::Z * 0.1)).normalize();
                    let out = if n < 3 { out * out.y - heading * Vec3::Z * 0.3 } else { Vec3::Y };
                    down = (down * long + out * deep).normalize();
                }
            }
            // However deep the tip still is when the pole lets go of its spot.
            let (calm, comes) = whips(down);
            down = calm;
            // A pole that stands upright cannot swing out: the hand gives, as fast as a hand does. While the tip is on
            // its way out the hand can wait.
            let gives = (0.4 * under(top + down * long)).clamp(0.0, 0.07 * size) * ((fast - 3.0) / 3.0).clamp(0.0, 1.0) * f32::from(u8::from(!comes));
            self.lifts[k] += gives;
            top.y += gives;
        }
        self.down[k] = down;
        let thumb = -down;
        let grip = top + down * (0.06 * size);
        // Arms spread in a flight have their elbows up.
        let elbow = shoulder.lerp(grip, 0.45) + heading * Vec3::new(0.13 * s, -0.20 + 0.10 * self.soars.big, -0.10) * size;
        let pole = (elbow - shoulder.lerp(grip, 0.5)).normalize_or(Vec3::NEG_Y);
        let mut room = Globals::default();
        let aim = self.one.grasp(dt, k, Shaft { at: grip, thumb, radius: GRIP }, (elbow, pole), (&mut self.roll[k], (-1.2, 1.6)), g, &mut room);
        self.one.arm_along(k, &[(aim, 1.0)], g);
        // The pole is where the hand really got to.
        let palm = &self.one.build.palms[k];
        let wrist = self.one.joints.arms[k][3];
        let is = g.pos[wrist] + g.rot[wrist] * (palm.at + palm.faces.normalize() * GRIP);
        let top = is - down * (0.06 * size);
        Pole { top, tip: top + down * long, set }
    }

    /// Strain of the joint that hurts most, where 1 is the end of its range, and its name.
    #[must_use]
    pub fn strain(&self, now: &Skiing) -> (f32, String) {
        let j = &self.one.joints;
        let legs = j.legs.iter().flat_map(|l| &l[..2]);
        legs.chain(j.arms.iter().flatten())
            .chain(&j.trunk[1..])
            .chain(&j.neck)
            .map(|i| (self.one.rules.pain(&now.body, *i), self.one.build.sk.names[*i].clone()))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or_default()
    }

    /// How `was` differs from `now`, for [`Self::fade`].
    #[must_use]
    pub fn gap(&self, now: &Skiing, was: &Skiing) -> Gap {
        let build = &self.one.build;
        let way = |p: &Pole| (p.tip - p.top).normalize_or(Vec3::NEG_Y);
        Gap {
            root: was.body.pos[0] - now.body.pos[0],
            joints: locals(build, &was.body).into_iter().zip(locals(build, &now.body)).map(|(a, b)| short(a * b.inverse())).collect(),
            skis: [0, 1].map(|k| Ski { at: was.skis[k].at - now.skis[k].at, turn: short(was.skis[k].turn * now.skis[k].turn.inverse()) }),
            poles: [0, 1].map(|k| Quat::from_rotation_arc(way(&now.poles[k]), way(&was.poles[k]))),
            hands: [0, 1].map(|k| {
                let (a, b) = (self.held(k, &was.body), self.held(k, &now.body));
                (a.0 - b.0, short(a.1 * b.1.inverse()), a.2 - b.2)
            }),
        }
    }

    /// Wrist, turn of the hand and side of the elbow, as the chest sees them.
    fn held(&self, k: usize, g: &Globals) -> (Vec3, Quat, Vec3) {
        let chest = self.one.joints.trunk[3];
        let [_, arm, fore, wrist] = self.one.joints.arms[k];
        let (at, turn) = (g.pos[chest], g.rot[chest].inverse());
        let side = (g.pos[fore] - g.pos[arm].lerp(g.pos[wrist], 0.5)).normalize_or(Vec3::NEG_Y);
        (turn * (g.pos[wrist] - at), turn * g.rot[wrist], turn * side)
    }

    /// `share` of the way back to how it was before, with the feet still in their boots.
    pub fn fade(&self, now: &mut Skiing, gap: &Gap, share: f32) {
        let part = |d: Quat| Quat::from_scaled_axis(d.to_scaled_axis() * share);
        let one = &self.one;
        let held = [0, 1].map(|k| self.held(k, &now.body));
        let live = locals(&one.build, &now.body);
        let rot: Vec<Quat> = live.iter().zip(&gap.joints).map(|(q, d)| (part(*d) * *q).normalize()).collect();
        let root = now.body.pos[0] + gap.root * share;
        one.build.sk.fk(root, &rot, &mut now.body);
        // Between two easy poses an arm turned joint by joint may pass a painful one: they move the hand instead.
        for k in 0..2 {
            let g = &mut now.body;
            let chest = one.joints.trunk[3];
            let (at, turn) = (g.pos[chest], g.rot[chest]);
            let ((wrist, hand, side), (dw, dh, ds)) = (held[k], gap.hands[k]);
            for j in one.joints.arms[k] {
                let up = one.build.sk.parents[j].map_or(Quat::IDENTITY, |p| g.rot[p]);
                one.set(j, up * live[j], g);
            }
            one.arm(k, Aim { wrist: at + turn * (wrist + dw * share), turn: turn * part(dh) * hand, pole: turn * (side + ds * share), palm: 0.0 }, g);
            for j in one.joints.arms[k] {
                let up = one.build.sk.parents[j].map_or(Quat::IDENTITY, |p| g.rot[p]);
                let own = one.own(j, g);
                one.set(j, up * live[j].slerp(own, (share * 6.0).min(1.0)), g);
            }
        }
        for k in 0..2 {
            let s = &mut now.skis[k];
            *s = Ski { at: s.at + gap.skis[k].at * share, turn: part(gap.skis[k].turn) * s.turn };
            let p = &mut now.poles[k];
            // The pole is where the hand is.
            let (palm, wrist) = (&self.one.build.palms[k], self.one.joints.arms[k][3]);
            let down = part(gap.poles[k]) * (p.tip - p.top);
            let top = now.body.pos[wrist] + now.body.rot[wrist] * (palm.at + palm.faces.normalize() * GRIP) - down.normalize_or(Vec3::NEG_Y) * (0.06 * self.one.build.size);
            *p = Pole { top, tip: top + down, set: p.set && share < 0.1 };
        }
        let size = self.one.build.size;
        for (leg, Ski { at, turn }) in self.one.joints.legs.into_iter().zip(now.skis) {
            let g = &mut now.body;
            let [hip, knee, ankle] = leg.map(|j| g.pos[j]);
            let boot = at + turn * Vec3::new(0.0, STACK + ANKLE * size, -0.03 * size);
            let foot = g.rot[leg[2]];
            crate::rise::bend(&self.one, leg, boot, knee - hip.lerp(ankle, 0.5), g);
            self.one.set(leg[2], foot, g);
        }
    }

    /// How far each ankle is from where its boot holds it, and each wrist from its pole.
    #[must_use]
    pub fn misses(&self, now: &Skiing) -> [f32; 2] {
        let size = self.one.build.size;
        [0, 1].map(|k| {
            let Ski { at, turn } = now.skis[k];
            let boot = at + turn * Vec3::new(0.0, STACK + ANKLE * size, -0.03 * size);
            boot.distance(now.body.pos[self.one.joints.legs[k][2]])
        })
    }

    /// The bend of each knee, radians.
    #[must_use]
    pub fn knees(&self, now: &Skiing) -> [f32; 2] {
        self.one.joints.legs.map(|[a, b, c]| {
            let p = &now.body.pos;
            (p[b] - p[a]).angle_between(p[c] - p[b])
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_ride(at: Vec3, velocity: Vec3, turn: f32) -> Ride {
        Ride {
            at,
            up: Vec3::Y,
            legs: 0.80,
            velocity,
            ground: Vec3::Y,
            yaw: 0.0,
            skis: 1.8,
            edge: 0.0,
            load: 1.0,
            sunk: 0.0,
            turn,
            tuck: 0.0,
            stops: 0.0,
            flies: false,
            flight: [-9.0, 0.0],
            tall: 0.0,
            lands: 0.0,
            trick: None,
            shoves: 0.0,
            close: 0.0,
            waits: None,
        }
    }

    fn run(rate: f32, seconds: f32, much: f32, ride_at: impl Fn(f32) -> Ride) -> (Vec<[Quat; 2]>, f32, f32, f32) {
        let build = Build::plain(1.75);
        let mut me = Downhill::new(build, 0.0);
        if let Some(g) = &mut me.give {
            g.much = much;
        }
        let chest = me.one.joints.trunk[3];
        let head = me.one.joints.neck[2];
        let mut now = Skiing::default();
        let dt = 1.0 / rate;
        let mut poses = Vec::new();
        let mut max_boot_miss = 0.0f32;
        let mut max_grip_miss = 0.0f32;
        let mut max_plant_drift = 0.0f32;
        let steps = (seconds * rate) as usize;
        for i in 0..steps {
            let t = i as f32 * dt;
            let ride = ride_at(t);
            me.step(dt, &ride, |_, _| 0.0, &mut now);
            let misses = me.misses(&now);
            max_boot_miss = max_boot_miss.max(misses[0].max(misses[1]));
            for k in 0..2 {
                let palm = &me.one.build.palms[k];
                let wrist = me.one.joints.arms[k][3];
                let held = now.body.pos[wrist] + now.body.rot[wrist] * (palm.at + palm.faces.normalize() * GRIP);
                let way = (now.poles[k].tip - now.poles[k].top).normalize_or(Vec3::NEG_Y);
                let grip = now.poles[k].top + way * (0.06 * me.one.build.size);
                max_grip_miss = max_grip_miss.max(held.distance(grip));
                if now.poles[k].set
                    && let Some((_, spot)) = me.plant[k]
                {
                    max_plant_drift = max_plant_drift.max(now.poles[k].tip.distance(spot));
                }
            }
            poses.push([now.body.rot[chest], now.body.rot[head]]);
        }
        (poses, max_boot_miss, max_grip_miss, max_plant_drift)
    }

    fn max_delta(a: &[[Quat; 2]], b: &[[Quat; 2]], range: std::ops::Range<usize>) -> [f32; 2] {
        range.fold([0.0f32; 2], |m, i| [m[0].max(a[i][0].angle_between(b[i][0]).to_degrees()), m[1].max(a[i][1].angle_between(b[i][1]).to_degrees())])
    }

    #[test]
    fn standing_still_stays_still_with_boots_and_grips_pinned() {
        let ride = |_| flat_ride(Vec3::new(0.0, 0.80, 0.0), Vec3::ZERO, 0.0);
        // Let Downhill::new's initial hip/back settle over the first two seconds, then check steady state.
        let (soft, boot, grip, _) = run(60.0, 3.0, 1.0, ride);
        let (stiff, _, _, _) = run(60.0, 3.0, 0.0, ride);
        let d = max_delta(&soft, &stiff, 120..180);
        assert!(d[0] < 0.05 && d[1] < 0.05, "unexpected sway while still: {d:?}");
        assert!(boot < 0.002, "boot miss: {boot}");
        assert!(grip < 0.002, "pole grip miss: {grip}");
    }

    #[test]
    fn hard_stop_gives_waist_and_neck_then_settles_with_grips_pinned() {
        // Ski at 6 m/s then brake to rest over 0.3 s with a leaning stop, holding still afterwards.
        let path = |t: f32| {
            if t < 1.0 {
                (Vec3::new(0.0, 0.80, 6.0 * t), Vec3::new(0.0, 0.0, 6.0))
            } else if t < 1.3 {
                let s = t - 1.0;
                let v = 6.0 * (1.0 - s / 0.3);
                (Vec3::new(0.0, 0.80, 6.0 + 6.0 * s - 10.0 * s * s), Vec3::new(0.0, 0.0, v))
            } else {
                (Vec3::new(0.0, 0.80, 6.9), Vec3::ZERO)
            }
        };
        let ride = |t: f32| {
            let (at, v) = path(t);
            let mut r = flat_ride(at, v, 0.0);
            if (1.0..1.3).contains(&t) {
                r.stops = 1.0;
                r.up = Vec3::new(0.35, 1.0, 0.0).normalize();
                r.edge = 0.35;
            }
            r
        };
        let (soft, boot, grip, _) = run(60.0, 3.0, 1.0, ride);
        let (stiff, _, _, _) = run(60.0, 3.0, 0.0, ride);
        let peak = max_delta(&soft, &stiff, 60..110);
        let settled = max_delta(&soft, &stiff, 160..180);
        assert!(peak[0] > 0.5 && peak[1] > 0.5, "expected clear give on hard stop: {peak:?}");
        assert!(settled[0] < 0.25 && settled[1] < 0.25, "expected give to settle: {settled:?}");
        assert!(boot < 0.002, "boot miss: {boot}");
        assert!(grip < 0.002, "pole grip miss: {grip}");
    }

    #[test]
    fn carve_is_rate_consistent_and_teleport_safe() {
        let carve = |t: f32| {
            let x = 0.6 * (2.5 * t).sin();
            let vx = 1.5 * (2.5 * t).cos();
            let mut r = flat_ride(Vec3::new(x, 0.80, 5.0 * t), Vec3::new(vx, 0.0, 5.0), (2.5 * t).cos().signum());
            r.edge = 0.4 * (2.5 * t).sin();
            r
        };
        let (soft60, boot60, grip60, plant60) = run(60.0, 2.5, 1.0, carve);
        let (stiff60, _, _, stiff_plant60) = run(60.0, 2.5, 0.0, carve);
        let (soft120, boot120, grip120, plant120) = run(120.0, 2.5, 1.0, carve);
        let (stiff120, _, _, stiff_plant120) = run(120.0, 2.5, 0.0, carve);
        let d60 = max_delta(&soft60, &stiff60, 60..150);
        let d120 = max_delta(&soft120, &stiff120, 120..300);
        assert!(d60[0] > 0.1 && d60[1] > 0.1, "expected give during carve: {d60:?}");
        for k in 0..2 {
            assert!((d60[k] - d120[k]).abs() < 0.35 * d60[k].max(0.5), "rate drift [{k}]: {d60:?} vs {d120:?}");
        }
        assert!(boot60 < 0.002 && boot120 < 0.002, "boot miss: {boot60} {boot120}");
        assert!(grip60 < 0.002 && grip120 < 0.002, "grip miss: {grip60} {grip120}");
        assert!(plant60 <= stiff_plant60 + 0.015 && plant120 <= stiff_plant120 + 0.015, "give worsened planted pole tip drift: soft=({plant60},{plant120}) stiff=({stiff_plant60},{stiff_plant120})");

        // Teleport 50 m instantaneously: rotations stay finite and bounded.
        let jump = |t: f32| flat_ride(if t < 0.5 { Vec3::new(0.0, 0.80, 0.0) } else { Vec3::new(50.0, 0.80, 0.0) }, Vec3::ZERO, 0.0);
        let (jsoft, jboot, jgrip, _) = run(60.0, 1.0, 1.0, jump);
        let (jstiff, _, _, _) = run(60.0, 1.0, 0.0, jump);
        let jd = max_delta(&jsoft, &jstiff, 25..60);
        assert!(jd[0].is_finite() && jd[1].is_finite() && jd[0] < 7.0 && jd[1] < 14.0, "teleport spike: {jd:?}");
        assert!(jboot < 0.002 && jgrip < 0.002, "teleport miss: {jboot} {jgrip}");
    }
}
