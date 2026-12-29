// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A snowball fight: both hands go into the snow and close round some of it,
//! press it into a ball, and throw it with the whole body. Between that they
//! duck, get down behind a wall, and start when they are hit.
//!
//! How trunk, head and arms go is measured on people: a playful throw, two
//! ducks and a lift with both hands from the ground (CMU Graphics
//! Lab motion capture database, mocap.cs.cmu.edu, made with funding from NSF
//! EIA-0196217; subjects 141, 139 and 111). They stand in
//! `snowball.bin` as turns of the joints. The feet stand where the snow holds
//! them ([`crate::wade`]) and the legs bend to that, the hands go to where the
//! snow and the ball really are, and the ball leaves with the speed that the
//! hand has. What is guessed, for want of a measurement: how a ball is turned
//! and squeezed between the palms, how much fingers add to the wrist's speed,
//! and how somebody starts who is hit. The hit itself moves nobody: 150 g at
//! 12 m/s are 1.8 Ns.

use crate::duo::{Build, Fingers};
use crate::flow::{Flow, Holds};
use crate::give::Give;
use crate::limbs::{Aim, turn_about};
use crate::own::smooth;
use crate::skeleton::{Globals, wrap_pi};
use crate::wade::{LIFT, SOLE, Snow, Wader, Wading, Wish};
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

mod shovel;
pub use shovel::{LONG, SIDE, Tool};

const GRAVITY: f32 = 9.81;
/// Moments in a second.
const RATE: f32 = 60.0;
const JOINTS: usize = 15;
/// Upper arms, forearms and hands among them, by side: collar bone first.
const ARMS: [usize; 2] = [7, 11];
/// Fingers are faster than the wrist by this. A guess between a push of the
/// whole hand (1.0) and a pitcher's snap (1.3).
const SNAP: f32 = 1.15;
/// The hand comes across the body: at the moment it lets go it moves this far to
/// the left of the way the measured trunk was turned to, radians.
const ACROSS: f32 = 0.17;
/// How heavy the snow of a ball is that was rolled, kg/m³. A guess between settled and wet snow.
const HEAVY: f32 = 400.0;
const GUARD_DECAY: f32 = 1.1;
/// How far the balance moves their hips at most (m): they bend about as deep as hips go already.
const SWAYS: f32 = 0.05;
/// How high a cut block stands, m; its length and depth are told. A guess.
const THICK: f32 = 0.35;
/// Seconds until the hands are quite at what they do next.
const BLEND: f32 = 0.32;

/// How fast a bent back comes up again, radians a second. The chest turns 1.7 times as far: that is
/// the 111 degrees a second of the measured lift, at its fastest.
const STRAIGHTENS: f32 = 1.12;

/// A body from the hips up, by the way they face.
#[derive(Clone, Copy, Debug)]
struct Shape {
    rot: [Quat; JOINTS],
    /// The hips from between the feet, leg lengths; up counts from the soles.
    hips: Vec3,
}

/// Something measured.
struct Take {
    all: Vec<Shape>,
    /// The moment it is about.
    hit: f32,
}

impl Take {
    fn seconds(&self) -> f32 {
        (self.all.len() - 1) as f32 / RATE
    }

    fn at(&self, t: f32) -> Shape {
        let x = (t * RATE).clamp(0.0, (self.all.len() - 1) as f32);
        let i = (x as usize).min(self.all.len() - 2);
        self.all[i].toward(&self.all[i + 1], x - i as f32)
    }
}

impl Shape {
    fn toward(&self, to: &Self, share: f32) -> Self {
        Self { rot: std::array::from_fn(|j| self.rot[j].slerp(to.rot[j], share)), hips: self.hips.lerp(to.hips, share) }
    }
}

/// Deeper than the measured one went: the hips stay further back than that, and the back rounds.
fn stoop(rot: &mut [Quat; JOINTS], dips: f32) {
    for (q, share) in rot.iter_mut().zip([-1.9, -0.8, 0.4, 0.9]) {
        *q = Quat::from_rotation_x(share * dips) * *q;
    }
}

struct Takes {
    scoop: Take,
    throw: Take,
    duck: Take,
    crouch: Take,
    dig: Take,
}

fn takes() -> &'static Takes {
    static TAKES: OnceLock<Takes> = OnceLock::new();
    TAKES.get_or_init(|| {
        let mut rest: &[u8] = include_bytes!("snowball.bin").strip_prefix(b"FPSNOW01").expect("snowball.bin");
        let mut next = || {
            let mut two = || {
                let (a, b) = rest.split_at(2);
                rest = b;
                i16::from_le_bytes([a[0], a[1]])
            };
            let (n, hit) = (two(), two());
            let all = (0..n)
                .map(|_| {
                    let rot = std::array::from_fn(|_| Quat::from_array(std::array::from_fn(|_| f32::from(two()))).normalize());
                    let mut place = || Vec3::from_array(std::array::from_fn(|_| f32::from(two()) / 8192.0));
                    let shape = Shape { rot, hips: place() };
                    // Where their own feet were: ours are in the snow.
                    (place(), place());
                    shape
                })
                .collect();
            Take { all, hit: f32::from(hit) / RATE }
        };
        Takes { scoop: next(), throw: next(), duck: next(), crouch: next(), dig: next() }
    })
}

/// What somebody is told to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// Take snow with both hands and press it into a ball.
    Scoop,
    /// Throw what the right hand has so that it comes down there.
    Throw(Vec3),
    /// Out of the way of a ball.
    Duck,
    /// Down behind something, until told otherwise.
    Hide,
    /// Up again; or let go of the big ball.
    Rise,
    /// Push the big ball ([`Thrower::big`]) the way they walk.
    Push,
    /// Pick up the ball ([`Thrower::big`]) or block before them and keep it.
    Lift,
    /// Put what they carry there: where its middle goes.
    Set(Vec3),
    /// With a shovel ([`Thrower::shovel`]): push it into the snow before them, its edge so far under
    /// the top, and come up with what is on it.
    Dig(f32),
    /// Throw what is on the shovel to the side: so far to the left, radians.
    Heave(f32),
    /// Lay what is on the shovel down there.
    Lay(Vec3),
}

/// Snow in somebody's hands.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub at: Vec3,
    pub turn: Quat,
    pub radius: f32,
    /// How far it is pressed: 0 loose, 1 hard.
    pub pressed: f32,
}

/// Somebody in a snowball fight at this moment.
#[derive(Clone, Debug, Default)]
pub struct Playing {
    pub wading: Wading,
    pub ball: Option<Held>,
    /// What they carry with both hands.
    pub load: Option<Held>,
    pub shovel: Option<Tool>,
    /// The big ball they push: its middle, and for each hand (left, right) how far the snow under it is
    /// from there and how far the palm is off that snow. Fingers lie round it.
    pub rolls: Option<(Vec3, [[f32; 2]; 2])>,
    /// A ball has just left the hand: from where, how fast.
    pub thrown: Option<(Vec3, Vec3, f32)>,
    /// The hands have just closed round snow there.
    pub scooped: Option<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    Free,
    /// When their hands get to the snow on the way down and leave it on the
    /// way up, in the measured lift, and where that is.
    Scoop { down: f32, up: f32, spot: Vec3 },
    Press,
    Throw { to: Vec3, rate: f32 },
    Duck,
    Hide,
    Rise,
    Push,
    Lift { down: f32, up: f32, at: Vec3, r: f32 },
    Set { to: Vec3 },
    Dig { spot: Vec3 },
    Heave { turn: f32 },
    Lay { to: Vec3 },
}

/// A palm on a ball that rolls: it sticks to the snow it is on and goes where that goes, until it is
/// over the top; then it lets go and reaches back for more.
#[derive(Clone, Copy, Debug)]
struct Ride {
    /// Where on the ball, seen from the ball itself.
    on: Vec3,
    /// Seconds since it let go, and where that was: how far up the back, and to the side.
    back: Option<(f32, [f32; 2])>,
}

/// How much of a ball is one that they must bend down to the snow for.
fn small(r: f32) -> f32 {
    1.0 - smooth((r - 0.15) / 0.20)
}

/// Where a palm takes hold of a ball that big and where it lets go, radians up its back. A low ball is
/// worked from above, or no wrist could follow it.
fn holds(r: f32) -> [f32; 2] {
    let small = small(r);
    [0.30 + 0.30 * small, 1.20 + 0.80 * small]
}

/// The cloth of a glove between a palm and the snow.
const PALM: f32 = 0.005;

/// How far they look aside from the way they push, radians: that sets how short they turn.
const BENDS: f32 = 0.075;

/// How fast a ball that big may turn, so that one palm is always on it while the other reaches back.
fn keeps_up(r: f32) -> f32 {
    let [low, high] = holds(r);
    (high - low) / (AGAIN + 0.18)
}

/// Which way from the middle of the ball a palm lies, `up` its back and to the `side`.
fn on_back(up: f32, side: f32) -> Vec3 {
    let k = (1.0 - side * side).max(0.0).sqrt();
    Vec3::new(side, k * up.sin(), -k * up.cos())
}

impl std::fmt::Debug for Thrower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} for {:.2} s, next {:?}", self.act, self.t, self.next)
    }
}

/// Seconds from the belly to where it goes.
const PLACES: f32 = 1.35;
/// How far somebody bends over who ducks through a low doorway, radians.
const DUCK: f32 = 1.05;
/// Seconds from there back down.
const AGAIN: f32 = 0.34;

/// Seconds that hands are in the snow, and that they press.
const DIG: f32 = 0.55;
const PRESS: f32 = 1.75;
/// A handful before and after.
const LOOSE: f32 = 0.066;
const TIGHT: f32 = 0.043;

/// Somebody who throws snow.
#[derive(Clone)]
pub struct Thrower {
    pub legs: Wader,
    act: Act,
    t: f32,
    /// What was asked for while the feet were still on their way.
    next: Option<Order>,
    waits: f32,
    /// Seconds since they began with this.
    since: f32,
    shown: Option<([Quat; JOINTS], Vec3)>,
    /// How much each hand goes by the ball and not by the arm.
    /// the hands have just left what they pushed, to take it another way
    regrips: bool,
    by_ball: [f32; 2],
    ball: Option<Held>,
    palm: Option<Vec3>,
    heels: [f32; 2],
    /// Bent by a hit, and how fast: bow, lean to the left, turn to the left.
    jolt: [Vec3; 2],
    guard: f32,
    clock: f32,
    /// What makes one movement of all of them.
    give: Option<Give>,
    flow: Option<Flow>,
    /// How much the ball is still between both palms.
    both: f32,
    /// The big ball before them, as it lies there: the middle and how big.
    pub big: Option<(Vec3, f32)>,
    /// How that ball is turned, and how far it turns about upright while it rolls one radian.
    pub turns: Quat,
    pub twist: f32,
    /// How far its skin is from its middle under each palm (left, right), where it is not quite round.
    pub skins: Option<[f32; 2]>,
    skins_now: Option<[f32; 2]>,
    /// How fast it goes where they push it.
    goes: Vec3,
    /// The hands have come to it.
    there: bool,
    /// How far the palms that should lie on it are from there, and how much deeper the knees bend for that.
    misses: f32,
    deeper: f32,
    /// The same for each palm by itself.
    slips: [f32; 2],
    /// It is a block, twice as long as its number.
    pub block: bool,
    /// How far the skin of that block is from its middle where the palms lie on it (left, right), and
    /// towards the belly.
    pub ends: Option<[f32; 3]>,
    /// What the palms go by: `ends`, without its jumps.
    ends_now: Option<[f32; 3]>,
    rides: [Ride; 2],
    /// While they are free: where somebody else wants each palm (left, right), which way it faces
    /// and which way its fingers point. The back bends as far as that takes.
    pub palms: Option<[(Vec3, Vec3, Vec3); 2]>,
    load: Option<Held>,
    /// While they are free: how far they duck under something low, 0 to 1.
    pub stoops: f32,
    /// They have a shovel in their hands.
    pub shovel: bool,
    tool: Option<([Vec3; 3], Tool)>,
    tool_left: [Vec3; 3],
    /// Where the shovel stood in the snow (handle, and the way of the shaft) before they took it, and
    /// how far it has come from there.
    stood: Option<([Vec3; 2], f32)>,
    /// How far apart the hands are on the shaft.
    apart: f32,
    /// How much further down than the measured one they must go: their knees do that.
    dips: f32,
    /// How fast they bend over it.
    bows: f32,
    /// Where they look, seen from where they stand.
    sees: Vec3,
    /// How far the hand's way was off the ball's at the last throw, radians.
    pub off: f32,
}

impl Thrower {
    #[must_use]
    pub fn new(build: Build, at: Vec3, yaw: f32, snow: Snow, seed: u32) -> Self {
        let give = Give::new(&build.sk);
        let mut flow = Flow::new(&build.sk);
        if let Some(f) = &mut flow {
            f.sways = SWAYS;
        }
        Self {
            legs: Wader::new(build, at, yaw, snow, seed),
            act: Act::Free,
            t: 0.0,
            next: None,
            waits: 0.0,
            since: 9.0,
            shown: None,
            regrips: false,
            by_ball: [0.0; 2],
            ball: None,
            palm: None,
            heels: [0.0; 2],
            jolt: [Vec3::ZERO; 2],
            guard: 0.0,
            clock: 0.0,
            give,
            flow,
            both: 0.0,
            big: None,
            turns: Quat::IDENTITY,
            twist: 0.0,
            skins: None,
            skins_now: None,
            goes: Vec3::ZERO,
            there: false,
            misses: 0.0,
            deeper: 0.0,
            slips: [0.0; 2],
            block: false,
            ends: None,
            ends_now: None,
            palms: None,
            bows: 0.0,
            load: None,
            stoops: 0.0,
            shovel: false,
            tool: None,
            tool_left: [Vec3::ZERO; 3],
            stood: None,
            apart: 0.2,
            dips: 0.0,
            rides: [Ride { on: Vec3::Y, back: None }; 2],
            sees: Vec3::new(0.0, 0.8, 5.0),
            off: 0.0,
        }
    }

    #[must_use]
    pub fn build(&self) -> &Build {
        &self.legs.one.build
    }

    /// They have the big ball, or the block, in their arms.
    #[must_use]
    pub fn loaded(&self) -> bool {
        self.load.is_some()
    }

    /// How far they have ducked by now, 0 to 1.
    #[must_use]
    pub fn ducked(&self) -> f32 {
        (self.legs.over / DUCK).min(1.0)
    }

    /// What they have in their arms is gone.
    pub fn unload(&mut self) {
        self.load = None;
        if matches!(self.act, Act::Lift { .. } | Act::Set { .. }) {
            self.begin(Act::Free);
        }
        // Nor do they wait to take it, or to put it down.
        self.next = self.next.filter(|n| !matches!(n, Order::Lift | Order::Set(_)));
    }

    /// They have a ball, and nothing else to do.
    #[must_use]
    pub fn armed(&self) -> bool {
        self.ball.is_some() && matches!(self.act, Act::Free | Act::Hide)
    }

    #[must_use]
    pub fn free(&self) -> bool {
        self.act == Act::Free && self.next.is_none()
    }

    #[must_use]
    pub fn hides(&self) -> bool {
        self.act == Act::Hide
    }

    /// Tells them; the feet take their places first.
    pub fn order(&mut self, order: Order) {
        self.next = Some(order);
        self.waits = 0.0;
        self.legs.stance = Some(match order {
            // The foot across from the arm goes ahead.
            Order::Throw(_) => [(Vec3::new(0.09, 0.0, 0.19), 0.05), (Vec3::new(-0.10, 0.0, -0.19), -0.75)],
            Order::Hide => [(Vec3::new(0.15, 0.0, 0.14), 0.12), (Vec3::new(-0.15, 0.0, -0.14), -0.30)],
            // A shoveller's left foot goes a little ahead, for the hand that is lower.
            Order::Dig(_) | Order::Heave(_) | Order::Lay(_) => [(Vec3::new(0.18, 0.0, 0.12), 0.10), (Vec3::new(-0.18, 0.0, -0.12), -0.35)],
            _ => [(Vec3::new(0.18, 0.0, 0.03), 0.18), (Vec3::new(-0.18, 0.0, -0.03), -0.18)],
        });
    }

    /// Whether they are pushing, and where the middle of the ball is by now. It stays where it is until
    /// there is a palm on it.
    #[must_use]
    pub fn pushes(&self) -> Option<Vec3> {
        self.big.filter(|_| self.act == Act::Push).map(|b| b.0)
    }

    /// Which way each palm lies on the ball they push, from its middle and as it is turned
    /// ([`Self::turns`]), and whether it holds on.
    #[must_use]
    pub fn palms_on(&self) -> Option<[(Vec3, bool); 2]> {
        (self.act == Act::Push).then(|| self.rides.map(|r| (r.on, r.back.is_none() && self.grips())))
    }

    /// Both hands have come to the ball.
    fn grips(&self) -> bool {
        self.act == Act::Push && self.there
    }

    /// Where a ball that big belongs.
    fn before(&self, radius: f32) -> Vec3 {
        let (at, yaw, _) = self.legs.place();
        at + Quat::from_rotation_y(yaw) * Vec3::Z * (radius * 0.80 + 0.44 * self.build().size)
    }

    /// The ball falls out of their hand.
    pub fn drop_ball(&mut self) -> Option<Held> {
        self.ball.take()
    }

    /// Where to throw, as long as the ball has not left the hand: whoever is aimed at moves.
    pub fn aim(&mut self, at: Vec3) {
        match (&mut self.act, &mut self.next) {
            (Act::Throw { to, .. }, _) if self.ball.is_some() => *to = at,
            (_, Some(Order::Throw(to))) => *to = at,
            _ => {}
        }
    }

    /// A ball has hit them: the way it flew, and where.
    pub fn struck(&mut self, velocity: Vec3, at: Vec3) {
        let way = Quat::from_rotation_y(-self.legs.yaw) * velocity.normalize_or(Vec3::NEG_Z);
        let side = (Quat::from_rotation_y(-self.legs.yaw) * (at - self.legs.at)).x;
        // Away from it, the shoulder that was hit goes back.
        self.jolt[1] += Vec3::new(2.6 * way.z + 1.2, 2.2 * way.x, (2.4 * side / 0.2).clamp(-2.4, 2.4) * way.z);
        self.guard = 1.0;
    }

    fn begin(&mut self, act: Act) {
        self.act = act;
        self.t = 0.0;
        self.since = 0.0;
    }

    /// Everything `dt` seconds later.
    pub fn step(&mut self, dt: f32, wish: &Wish, snow: Snow, now: &mut Playing) {
        (now.thrown, now.scooped) = (None, None);
        self.clock += dt;
        self.t += dt;
        self.since += dt;
        self.decide(dt, snow);
        let mut wish_look = None;
        let walks = matches!(self.act, Act::Free | Act::Push);
        match self.act {
            Act::Lift { at, .. } if self.load.is_none() => wish_look = Some(at),
            Act::Set { to } | Act::Lay { to } => wish_look = Some(to),
            Act::Dig { spot } => wish_look = Some(spot),
            // The eyes are there before the hands.
            Act::Free => match self.next {
                Some(Order::Lift) => wish_look = self.big.map(|b| b.0),
                Some(Order::Set(to) | Order::Lay(to)) => wish_look = Some(to),
                _ => {}
            },
            _ => {}
        }
        let busy = !walks || self.next.is_some_and(|n| n != Order::Rise);
        let mut wish = *wish;
        if busy {
            wish.velocity = Vec3::ZERO;
        } else {
            self.legs.stance = None;
        }
        self.legs.planted = !walks;
        wish.look = wish_look.or(wish.look);
        if let (Act::Push, Some((at, r))) = (self.act, self.big) {
            wish.look = Some(at + self.legs.place().2 * 1.2);
            // No faster than the hands can follow.
            // And in wide bends: whoever turns short swings the ball aside, out from under the palms.
            let (_, yaw, _) = self.legs.place();
            let go = wish.velocity.with_y(0.0);
            let to = if go.length() > 0.05 { go.x.atan2(go.z) } else { wish.face.unwrap_or(yaw) };
            let (off, on) = (wrap_pi(to - yaw), self.grips());
            wish.face = Some(yaw + if on { off.clamp(-BENDS, BENDS) } else { 0.0 });
            let fast = if on { go.length().min(keeps_up(r) * r) * off.cos().max(0.0) } else { 0.0 };
            wish.velocity = Quat::from_rotation_y(yaw) * Vec3::Z * fast;
            if !on {
                // First they turn to it and step up, or back, to where the arms reach it well.
                let d = (at - self.legs.place().0).with_y(0.0);
                let off = wrap_pi(d.x.atan2(d.z) - yaw);
                let lacks = d.length() - (self.before(r) - self.legs.place().0).with_y(0.0).length();
                wish.face = Some(yaw + off);
                wish.velocity = if lacks.abs() > 0.05 { d.normalize_or_zero() * (2.0 * lacks).clamp(-0.4, 0.4) } else { Vec3::ZERO };
            }
        }
        let aims = match (self.act, self.next) {
            (Act::Throw { to, .. }, _) | (_, Some(Order::Throw(to))) => Some(to),
            _ => None,
        };
        if let Some(to) = aims {
            let d = to - self.legs.at;
            wish.face = Some(d.x.atan2(d.z) - ACROSS);
            wish.look = Some(to);
        }
        if let (Act::Scoop { .. } | Act::Press, Some(ball)) = (self.act, self.ball) {
            wish.look = Some(ball.at);
        } else if let Act::Scoop { spot, .. } = self.act {
            wish.look = Some(spot);
        }
        let load = self.load.map_or(0.0, |l| self.weight_fraction(l));
        // A stationary shovel stroke still costs effort. These weights are
        // animation tuning. The load is already accounted for separately.
        let work = match self.act {
            Act::Heave { .. } | Act::Lift { .. } | Act::Throw { .. } => 0.55,
            Act::Dig { .. } | Act::Push | Act::Scoop { .. } => 0.40,
            Act::Set { .. } | Act::Lay { .. } | Act::Press | Act::Rise => 0.18,
            _ => 0.0,
        };
        self.legs.step_working(dt, &wish, snow, &mut now.wading, 1.5 * load + work);
        self.shape(dt, now);
        self.flows(dt, now);
        self.hands(dt, now);
        self.release(dt, now);
        // Let the action own its contact poses. Send only its remaining
        // carried mass to Genny, without counting the lift effort twice.
        if let Some(held) = self.load {
            let per_hand = 0.5 * self.weight_fraction(held) * 75.0 * self.build().size.powi(3);
            for kg in &mut now.wading.load_kg {
                *kg += per_hand;
            }
        }
        now.wading.recruit(work);
        self.legs.follow_focus(&mut now.wading);
        // Close before the hands come up, then reopen as they guard.
        // Tuning uses the same decay as jolted(), with no second timer.
        let elapsed = (1.0 - self.guard) / GUARD_DECAY;
        now.wading.flinch = smooth(elapsed / 0.045) * smooth((0.21 - elapsed) / 0.12);
    }

    /// What they do now.
    fn decide(&mut self, dt: f32, snow: Snow) {
        let all = takes();
        match self.act {
            Act::Scoop { down, up, .. } if self.t > down + DIG + (2.35 - up) / 1.15 => self.begin(Act::Press),
            Act::Lift { down, up, .. } if self.t > down + DIG + (2.35 - up) / 1.15 => self.begin(Act::Free),
            Act::Set { to } if self.t > self.places(to) + 0.55 => {
                self.by_ball = [0.0; 2];
                self.begin(Act::Free);
            }
            Act::Dig { .. } if self.t > shovel::UP => self.begin(Act::Free),
            Act::Heave { .. } if self.t > shovel::HEAVE => self.begin(Act::Free),
            Act::Lay { .. } if self.t > shovel::LAY => self.begin(Act::Free),
            Act::Press if self.t > PRESS => self.begin(Act::Free),
            Act::Throw { rate, .. } if self.t * rate > all.throw.seconds() - 0.30 => self.begin(Act::Free),
            Act::Duck if self.t > all.duck.seconds() - 0.35 => self.begin(Act::Free),
            Act::Rise if self.t > all.crouch.seconds() - 1.75 => self.begin(Act::Free),
            _ => {}
        }
        let Some(order) = self.next else { return };
        self.waits += dt;
        let ready = matches!(self.act, Act::Free | Act::Hide);
        // Nobody waits for the feet when a ball comes.
        let stands = self.waits > 0.12 && (self.legs.ready() || self.legs.stands() && self.waits > 2.5);
        match order {
            Order::Duck if ready && (self.legs.lands() || self.waits > 0.35) => self.begin(Act::Duck),
            Order::Hide if ready && stands => self.begin(Act::Hide),
            Order::Rise if self.act == Act::Hide => self.begin(Act::Rise),
            Order::Rise if self.act == Act::Push => {
                self.by_ball = [0.0; 2];
                self.begin(Act::Free);
            }
            Order::Push if ready && stands && self.big.is_some() && self.load.is_none() => self.begin(Act::Push),
            Order::Lift if (ready || self.act == Act::Push) && stands && self.load.is_none() => {
                let Some((at, r)) = self.big else { return };
                let (down, up, dips) = self.reach_to(at.y - 0.3 * r);
                self.dips = dips;
                self.by_ball = [0.0; 2];
                self.regrips = self.act == Act::Push;
                self.begin(Act::Lift { down, up, at, r });
                self.t = self.bent_since(down);
            }
            Order::Set(to) if ready && stands && self.load.is_some() => self.begin(Act::Set { to }),
            Order::Dig(deep) if ready && stands && self.has_it() => {
                let size = self.build().size;
                let spot = self.legs.between() + Quat::from_rotation_y(self.legs.yaw) * Quat::from_rotation_y(SIDE) * Vec3::Z * (1.31 * size);
                self.begin(Act::Dig { spot: spot.with_y(snow(spot.x, spot.z, 0.0) - deep) });
            }
            Order::Heave(turn) if ready && stands && self.has_it() => self.begin(Act::Heave { turn }),
            Order::Lay(to) if ready && stands && self.has_it() => self.begin(Act::Lay { to }),
            Order::Rise => {}
            Order::Scoop if ready && stands && self.load.is_none() => {
                let (down, up, dips, spot) = self.reach_snow(snow);
                self.dips = dips;
                self.ball = None;
                self.begin(Act::Scoop { down, up, spot });
                self.t = self.bent_since(down);
            }
            Order::Throw(to) if ready && stands && self.ball.is_some() => {
                let far = (to - self.legs.at).with_y(0.0).length();
                let fast = (6.5 + 0.65 * far).clamp(8.0, 12.0);
                let own = 8.8 * SNAP * self.build().size;
                self.begin(Act::Throw { to, rate: (fast / own).clamp(0.85, 1.20) });
            }
            _ => return,
        }
        self.next = None;
    }

    /// Whoever is bent down already goes on from there: when the measured lift was as far down as they
    /// are now.
    fn bent_since(&self, down: f32) -> f32 {
        let bent = |q: Quat| (q * Vec3::Y).y.clamp(-1.0, 1.0).acos();
        let now = self.shown.map_or(0.0, |(rot, _)| bent(rot[3]));
        let last = (0.8 * down * RATE) as usize;
        (0..last).map(|i| i as f32 / RATE).find(|t| bent(takes().scoop.at(*t).rot[3]) >= now).unwrap_or(last as f32 / RATE)
    }

    /// How far down they must go for the snow beside their feet.
    fn reach_snow(&self, snow: Snow) -> (f32, f32, f32, Vec3) {
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let size = self.build().size;
        let spot = self.legs.between() + heading * Vec3::Z * (0.44 * size);
        let top = snow(spot.x, spot.z, 0.0);
        let (down, up, dips) = self.reach_to(top);
        (down, up, dips, spot.with_y(top - 0.015))
    }

    /// When the hands of the measured lift get so low, and when they come up past that; and how much
    /// is left between them and that at the lowest.
    fn reach_to(&self, top: f32) -> (f32, f32, f32) {
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let size = self.build().size;
        let mut g = Globals::default();
        let take = &takes().scoop;
        let mut high = |t: f32, dips: f32| {
            let mut s = take.at(t);
            stoop(&mut s.rot, dips);
            self.put(&s.rot, self.legs.between() + heading * (s.hips * Vec3::new(1.0, 0.0, 1.0)) + Vec3::Y * self.up(s.hips.y), None, &mut g);
            let arms = &self.legs.one.joints.arms;
            0.5 * (g.pos[arms[0][3]].y + g.pos[arms[1][3]].y) - 0.09 * size
        };
        let down = (6..68).map(|i| i as f32 / RATE).find(|t| high(*t, 0.0) < top).unwrap_or(1.1);
        let up = (78..140).map(|i| i as f32 / RATE).find(|t| high(*t, 0.0) > top).unwrap_or(1.35);
        // A knee over a foot that stands higher bends first: then the back does the rest.
        let hips = self.legs.between().y + self.up(take.at(down).hips.y);
        let sinks = (hips - self.least()).max(0.0);
        let mut dips = 0.0f32;
        for _ in 0..12 {
            dips = (dips + 0.8 * (high(down, dips) - top - dips.min(sinks))).clamp(0.0, 0.45 * size);
        }
        (down, up, dips)
    }

    /// How low the hips may go over the higher foot, before that knee is asked too much.
    fn least(&self) -> f32 {
        self.legs.highest() + 0.56 * self.build().size
    }

    /// Height of the hips over the soles for so many leg lengths.
    fn up(&self, share: f32) -> f32 {
        (SOLE + 0.945 * share) * self.build().size
    }

    /// The measured joints on our own skeleton, by the way they face.
    fn put(&self, rot: &[Quat; JOINTS], hips: Vec3, base: Option<&Globals>, g: &mut Globals) {
        let one = &self.legs.one;
        let sk = &one.build.sk;
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let mut world: Vec<Quat> = base.map_or_else(|| vec![Quat::IDENTITY; sk.len()], |b| b.rot.clone());
        world.resize(sk.len(), Quat::IDENTITY);
        let ours = self.ours();
        for (j, q) in ours.into_iter().zip(rot) {
            world[j] = heading * *q;
        }
        let local: Vec<Quat> = (0..sk.len())
            .map(|j| match sk.parents[j] {
                Some(up) if ours.contains(&j) => world[up].inverse() * world[j],
                None => world[j],
                _ => Quat::IDENTITY,
            })
            .collect();
        sk.fk(hips, &local, g);
    }

    fn ours(&self) -> [usize; JOINTS] {
        let j = &self.legs.one.joints;
        let mut out = [0; JOINTS];
        out[..4].copy_from_slice(&j.trunk);
        out[4..7].copy_from_slice(&j.neck);
        out[7..11].copy_from_slice(&j.arms[0]);
        out[11..].copy_from_slice(&j.arms[1]);
        out
    }

    /// The body as this moment of what they do has it.
    fn shape(&mut self, dt: f32, now: &mut Playing) {
        let all = takes();
        let t = self.t;
        let held = |a: &Take, b: f32| a.at(b);
        let to = match self.act {
            Act::Free | Act::Push | Act::Set { .. } => None,
            Act::Scoop { down, up, .. } | Act::Lift { down, up, .. } => Some(if t < down {
                held(&all.scoop, t)
            } else if t < down + DIG {
                let x = smooth((t - down) / DIG);
                held(&all.scoop, down).toward(&held(&all.scoop, up), x)
            } else {
                held(&all.scoop, up + 1.15 * (t - down - DIG))
            }),
            Act::Press => Some(held(&all.scoop, 2.35 + t)),
            Act::Throw { rate, .. } => Some(held(&all.throw, t * rate)),
            Act::Duck => Some(held(&all.duck, t + 0.10)),
            // Down, and then on the lookout, never quite still.
            Act::Hide => Some(held(&all.crouch, if t < 0.85 { t } else { 1.0 - 0.15 * ((t - 0.85) * TAU / 3.4).cos() })),
            Act::Rise => Some(held(&all.crouch, 1.65 + t)),
            Act::Dig { .. } => Some(held(&all.dig, t)),
            Act::Heave { turn } => {
                // Up with it, and round from the hips to the shoulders.
                let mut s = held(&all.dig, shovel::UP - 0.10 + 0.12 * smooth(t / 0.45));
                let far = turn * shovel::swing(t);
                for (j, q) in s.rot.iter_mut().enumerate() {
                    *q = Quat::from_rotation_y(far * [0.35, 0.55, 0.80].get(j).unwrap_or(&1.0)) * *q;
                }
                Some(s)
            }
            // As far down as the measured one is at the end of the push, less where it lies high.
            Act::Lay { to } => {
                let high = ((to.y - self.legs.at.y) / (0.9 * self.build().size)).clamp(0.0, 1.0);
                let deep = 0.80 + 0.36 * high;
                let x = smooth(t / 0.75) * (1.0 - smooth((t - 0.90) / 0.60));
                Some(held(&all.dig, shovel::UP).toward(&held(&all.dig, deep), x))
            }
        };
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let ours = self.ours();
        let base = &now.wading.body;
        let hips = ours[0];
        let (rot, at) = match to {
            None => (ours.map(|j| heading.inverse() * base.rot[j]), base.pos[hips]),
            Some(s) => {
                let mid = self.legs.between();
                (s.rot, mid + heading * (s.hips * Vec3::new(1.0, 0.0, 1.0) * 0.9 * self.build().size) + Vec3::Y * self.up(s.hips.y))
            }
        };
        let (mut rot, mut at) = (rot, at);
        if let Act::Scoop { down, .. } | Act::Lift { down, .. } = self.act {
            // From where they came into it, `since` ago.
            let from = t - self.since;
            let low = smooth(self.since / (down - from).max(0.1)) * (1.0 - smooth((t - down - DIG) / 0.95));
            stoop(&mut rot, self.dips * low);
            let sinks = (self.dips * low).min((at.y - self.least()).max(0.0));
            at += heading * Vec3::new(0.0, -1.0, -0.22) * sinks;
        }
        self.jolted(dt);
        if to.is_none() && self.jolt[0].length() < 1e-3 && self.guard < 1e-3 {
            self.shown = Some((rot, at));
            self.heels = [0.0; 2];
            // What they do next begins with the eyes where these are.
            self.sees = self.legs.eyes;
            return;
        }
        // Knees and hips give to the feet that the snow holds.
        let turn = heading * rot[0];
        let size = self.build().size;
        for _ in 0..2 {
            for f in 0..2 {
                let ankle = self.legs.reach_down(0.0, at, turn, &mut self.heels.clone())[f].ankle;
                let most = self.legs.one.hips_over(f, at, turn, ankle) + if f == 1 { 0.05 } else { 0.01 } * size;
                at.y = at.y.min(most + 0.02 * size * (1.0 - (-(at.y - most).max(0.0) / (0.02 * size)).exp()));
            }
        }
        let mut heels = self.heels;
        let soles = self.legs.reach_down(dt, at, turn, &mut heels);
        self.heels = heels;
        let mut g = Globals::default();
        self.put(&rot, at, Some(base), &mut g);
        let one = &self.legs.one;
        // Who is hit gives way in the back, a little more the higher up.
        let bend = self.jolt[0];
        for (k, j) in one.joints.trunk.into_iter().enumerate().skip(1) {
            let v = bend * [0.0, 0.25, 0.35, 0.40][k];
            let q = heading * (Quat::from_rotation_y(v.z) * Quat::from_rotation_z(-v.y) * Quat::from_rotation_x(v.x)) * heading.inverse();
            one.rules.spin(&mut g, j, q);
        }
        for k in 0..2 {
            let leg = one.joints.legs[k];
            let sole = soles[k];
            let foot = sole.turn * Vec3::Z;
            let s = if k == 0 { 1.0 } else { -1.0 };
            // Knees go out when they get low.
            let low = ((0.80 * size - (at.y - sole.ankle.y)) / (0.4 * size)).clamp(0.0, 1.0);
            // From side to side, so that it also holds for who bends right over.
            let front = (turn * Vec3::X).cross(Vec3::Y).normalize_or(heading * Vec3::Z);
            let ahead = (Quat::from_rotation_y((0.08 + 0.30 * low) * s) * front + foot.with_y(0.0) * 1.3 + Vec3::Y * low).normalize_or(foot);
            one.limb(leg, sole.ankle, ahead, Vec3::NEG_Y, Vec3::Z, &mut g);
            one.set(leg[2], sole.turn, &mut g);
            if let Some(toe) = one.build.sk.parents.iter().position(|p| *p == Some(leg[2])) {
                one.set(toe, sole.turn * Quat::from_rotation_x(-sole.toe), &mut g);
            }
        }
        // The body was somebody else's: what would hurt this one gives way.
        for j in one.joints.trunk.into_iter().skip(1) {
            one.eased(j, &mut g);
        }
        // Its elbows were no hinges. Ours are, and so the shoulder turns more for the same hand.
        for arm in one.joints.arms {
            let (hand, fore, elbow) = (g.rot[arm[3]], g.rot[arm[2]], g.pos[arm[2]]);
            let wrist = g.pos[arm[3]];
            let s = if arm == one.joints.arms[0] { 1.0 } else { -1.0 };
            one.limb([arm[1], arm[2], arm[3]], wrist, elbow - g.pos[arm[1]], Vec3::X * s, Vec3::NEG_Z, &mut g);
            // The forearm rolls with the hand as it did.
            let twist = turn_about(g.rot[arm[2]].inverse() * fore, Vec3::X);
            one.set(arm[2], g.rot[arm[2]] * Quat::from_rotation_x(twist), &mut g);
            one.set(arm[3], hand, &mut g);
            // A wrist at two ends at once hurts more than at one: it gives twice.
            for j in arm.into_iter().chain([arm[3]]) {
                one.eased(j, &mut g);
            }
        }
        // At what the hands do, and up again.
        let here = self.legs.at;
        let sees = match (self.act, self.ball) {
            (Act::Scoop { spot, .. }, None) => spot,
            (Act::Scoop { .. } | Act::Press, Some(b)) => b.at,
            _ => here + self.legs.eyes,
        };
        self.sees += (sees - here - self.sees) * (1.0 - (-6.0 * dt).exp());
        one.gaze(heading, here + self.sees, &mut g);
        now.wading.body = g;
        self.shown = Some((rot, at));
    }

    fn jolted(&mut self, dt: f32) {
        let q = 8.0;
        let [x, v] = &mut self.jolt;
        *v = (*v - *x * (q * q * dt)) / (1.0 + 1.3 * q * dt);
        *x += *v * dt;
        self.guard = (self.guard - GUARD_DECAY * dt).max(0.0);
    }

    /// Same body-relative load for balance and breathing.
    fn weight_fraction(&self, l: Held) -> f32 {
        let room = if self.block {
            4.0 * l.radius * self.ends.map_or(0.15, |e| e[2]) * THICK
        } else {
            4.0 / 3.0 * PI * l.radius.powi(3)
        };
        (room * HEAVY / (75.0 * self.build().size.powi(3))).min(0.35)
    }

    /// From what they did into what they do now, on their feet all the time.
    fn flows(&mut self, dt: f32, now: &mut Playing) {
        let treads = self.legs.treads();
        let holds = Holds {
            feet: treads.map(|t| t.unwrap_or(0.0)),
            load: self.load.map(|l| (l.at, self.weight_fraction(l))),
            stands: if treads.iter().all(Option::is_some) { 1.0 } else { 0.0 },
            ..Holds::default()
        };
        if let Some(flow) = &mut self.flow {
            let g = &mut now.wading.body;
            flow.body(&self.legs.one.build.sk, dt, &holds, g);
            // Where a hip has no room left the balance does without it.
            let hurts = self.legs.one.joints.legs.iter().map(|l| self.legs.one.rules.pain(g, l[0])).fold(0.0, f32::max);
            flow.sways = (flow.sways + (2.0 * (0.70 - hurts)).clamp(-0.60, 0.10) * dt).clamp(0.0, SWAYS);
        }
        if let Some(give) = &mut self.give {
            // Who throws or works with a shovel holds the back tight for it. How much is a guess.
            let tight = self.shovel || matches!(self.act, Act::Throw { .. });
            give.much += (if tight { 0.1 } else { 1.0 } - give.much) * (1.0 - (-8.0 * dt).exp());
            let (one, g) = (&self.legs.one, &mut now.wading.body);
            give.rides(dt, one, g);
        }
    }

    /// Hands that go by the ball: into the snow, round it, and one that carries it.
    fn hands(&mut self, dt: f32, now: &mut Playing) {
        let size = self.build().size;
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let chest = now.wading.body.pos[self.legs.one.joints.trunk[3]];
        let loads = self.carry(dt, chest);
        let rides = self.ride(dt, chest).or(loads);
        let tool = self.tool(dt, &now.wading.body);
        now.shovel = self.tool.map(|t| t.1);
        let rides = tool.or(rides);
        now.load = self.load;
        let g = &mut now.wading.body;
        let one = &self.legs.one;
        let chest = g.pos[one.joints.trunk[3]];
        // In front of the chest, where they can see it.
        let front = chest + heading * Vec3::new(-0.01, 0.045, 0.335) * size;
        let mut wants = [0.0f32; 2];
        let mut middle = front;
        // From one palm to the other, and between them.
        let (mut across, mut gap, mut fingers) = (Vec3::X, LOOSE, Vec3::new(0.0, 0.15, 1.0));
        let near = 1.0 - (-16.0 * dt).exp();
        match self.act {
            Act::Scoop { down, spot, .. } => {
                let t = self.t;
                let x = ((t - down) / DIG).clamp(0.0, 1.0);
                wants = [smooth((t - 0.15) / (down - 0.1).max(0.1)); 2];
                // Apart into the snow, together under it, up with what is between them.
                let up = smooth((t - down - DIG) / 0.75);
                let dip = 0.055 * (PI * x).sin();
                middle = (spot - Vec3::Y * dip).lerp(front, up);
                gap = LOOSE + 0.105 * (1.0 - smooth(x / 0.8));
                fingers = Vec3::new(0.0, -0.95, 0.6).lerp(fingers, up);
                if x > 0.8 && self.ball.is_none() {
                    self.ball = Some(Held { at: middle, turn: heading, radius: LOOSE, pressed: 0.0 });
                    now.scooped = Some(middle);
                }
            }
            Act::Press => {
                wants = [1.0; 2];
                // Three squeezes, each with the ball turned.
                let n = (self.t / PRESS * 3.0).min(2.999);
                let squeeze = (PI * n.fract()).sin().powi(2);
                let done = smooth(self.t / PRESS);
                let tilt = |k: f32| [0.0, 1.05, -0.85, 0.55][k as usize % 4];
                let roll = tilt(n.floor()) + (tilt(n.floor() + 1.0) - tilt(n.floor())) * smooth(n.fract() / 0.6);
                across = Quat::from_rotation_z(roll) * Vec3::X;
                gap = LOOSE + (TIGHT - LOOSE) * done - 0.004 * squeeze + 0.010 * (1.0 - squeeze) * (1.0 - done);
                middle = front + Vec3::Y * (0.012 * size * (1.0 - squeeze));
                if let Some(b) = &mut self.ball {
                    b.pressed = done;
                    b.radius = LOOSE + (TIGHT - LOOSE) * done;
                    b.turn = heading * Quat::from_rotation_z(roll) * Quat::from_rotation_x(2.2 * self.t);
                }
            }
            _ => {}
        }
        let carries = self.ball.is_some() && matches!(self.act, Act::Free | Act::Hide | Act::Rise);
        for k in 0..2 {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let mut to = wants[k];
            let mut aim = one.palm_on(
                k,
                middle + heading * (across * (s * gap)),
                heading * (across * -s),
                heading * fingers,
                heading * Vec3::new(0.75 * s, -1.0, -0.35),
            );
            if to <= 0.0 && carries && k == 1 {
                // Ready beside the ribs, palm up.
                to = 1.0;
                let p = chest + heading * Vec3::new(-0.20, -0.09, 0.27) * size;
                aim = one.palm_on(1, p, heading * Vec3::new(0.35, 1.0, 0.1).normalize(), heading * Vec3::new(0.25, 0.1, 1.0), heading * Vec3::new(-0.5, -1.0, -0.5));
            } else if to <= 0.0 && self.guard > 0.0 && self.act == Act::Free {
                // Forearms up before the face, a moment after the hit.
                to = smooth((1.0 - self.guard) / 0.22) * smooth(self.guard / 0.55);
                let p = chest + heading * Vec3::new(0.10 * s, 0.31, 0.27) * size;
                aim = one.palm_on(k, p, heading * Vec3::new(-0.3 * s, 0.0, 1.0).normalize(), heading * Vec3::new(-0.25 * s, 1.0, 0.0), heading * Vec3::new(0.7 * s, -1.0, 0.1));
            }
            if let Some((p, n, f)) = rides.map(|r| r[k]) {
                to = 1.0;
                aim = one.palm_on(k, p, n, f, heading * Vec3::new(0.9 * s, -0.55, -0.35));
            }
            let mut w = self.by_ball[k];
            // To the big ball without haste.
            w = if self.regrips { 0.0 } else if rides.is_some() { (w + dt / 0.7).min(1.0) } else { w + (to - w) * near };
            self.by_ball[k] = w;
            let w = if rides.is_some() { smooth(w) } else { w };
            if w > 1e-3 {
                self.arm_part(k, aim, w, g);
                for j in one.joints.arms[k] {
                    one.eased(j, g);
                }
            }
            now.wading.fingers[k] = Fingers { curl: if self.shovel { 0.85 } else if self.ball.is_some() && (k == 1 || wants[k] > 0.0) { 0.42 } else if wants[k] > 0.0 { 0.30 } else { now.wading.fingers[k].curl.max(0.32) }, ..Fingers::default() };
        }
        if let Some(flow) = &mut self.flow {
            let holds = [0, 1].map(|k| if rides.is_some() || wants[k] > 0.0 { self.by_ball[k] } else { 0.0 });
            flow.arms(&one.build.sk, dt, holds, g);
            for j in one.joints.arms.into_iter().flatten() {
                one.eased(j, g);
            }
        }
        self.regrips = false;
        now.rolls = None;
        if let (Act::Push, Some(rides)) = (self.act, rides) {
            let one = &self.legs.one;
            let off = [0, 1].map(|k| {
                let j = one.joints.arms[k][3];
                (g.pos[j] + g.rot[j] * one.build.palms[k].at, rides[k].0)
            });
            if let (Some((at, _)), Some(skins)) = (self.big, self.skins_now) {
                now.rolls = Some((at, [0, 1].map(|k| [skins[k], (off[k].0.distance(at) - skins[k] - PALM).max(0.0)])));
            }
            let off = off.map(|(is, to)| is.distance(to));
            let settled = self.by_ball == [1.0; 2] && self.since > BLEND;
            let held = |k: usize| if self.rides[k].back.is_none() { off[k] } else { 0.0 };
            self.slips = if settled { [held(0), held(1)] } else { [0.0; 2] };
            self.misses = self.slips[0].max(self.slips[1]);
            self.there |= settled && self.misses < 0.02 * size;
        } else {
            self.there = false;
        }
        let one = &self.legs.one;
        // Between the palms, or in the one that has it.
        let palm = |k: usize| {
            let p = &one.build.palms[k];
            let j = one.joints.arms[k][3];
            (g.pos[j] + g.rot[j] * p.at, g.rot[j] * p.faces.normalize())
        };
        if let Some(b) = &mut self.ball {
            let (r, n) = palm(1);
            let one = r + n * (b.radius + 0.006);
            let two = middle;
            self.both = if matches!(self.act, Act::Scoop { .. } | Act::Press) { 1.0 } else { (self.both - dt / 0.25).max(0.0) };
            b.at = one.lerp(two, smooth(self.both));
        }
        now.ball = self.ball;
    }

    /// How low a place to set something down is: 1 on the ground, 0 from the hips up.
    fn lowly(&self, to: Vec3) -> f32 {
        let size = self.build().size;
        smooth((0.75 * size - (to.y - self.legs.between().y)) / (0.5 * size))
    }

    /// Seconds to set something down there: the back takes longer to the ground.
    fn places(&self, to: Vec3) -> f32 {
        PLACES + 0.45 * self.lowly(to)
    }

    /// Both palms under the sides of what they pick up, carry and put down.
    fn carry(&mut self, dt: f32, chest: Vec3) -> Option<[(Vec3, Vec3, Vec3); 2]> {
        let size = self.build().size;
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let t = self.t;
        // Close to the belly: that is easiest on the back.
        let deep = self.ends.filter(|_| self.block).map(|e| e[2]);
        let front = |r: f32| chest + heading * Vec3::new(0.0, -0.24 * size, 0.12 * size + deep.unwrap_or(r));
        let (middle, open, r) = match (self.act, self.load) {
            (Act::Lift { down, up, at, r }, _) => {
                // Quite there when the back is up.
                let long = (2.35 - up) / 1.15;
                if t > down + 0.6 * DIG && self.load.is_none() {
                    self.load = Some(Held { at, turn: heading, radius: r, pressed: 1.0 });
                }
                (at.lerp(front(r), smooth((t - down - DIG) / long)), 0.13 * (1.0 - smooth((t - 0.5 * down) / (0.5 * down + 0.4 * DIG))), r)
            }
            (Act::Set { to }, _) => {
                let r = self.load.map_or(self.big.map_or(0.2, |b| b.1), |l| l.radius);
                let places = self.places(to);
                if t > places {
                    self.load = None;
                }
                // Up past the face and not through it.
                let x = smooth(t / (places - 0.15));
                let past = heading * Vec3::Z * (0.30 * size * (PI * x).sin() * smooth((to.y - chest.y) / (0.3 * size)));
                (front(r).lerp(to, x) + past, 0.12 * smooth((t - places) / 0.4), r)
            }
            (_, Some(l)) => (front(l.radius), 0.0, l.radius),
            _ => {
                self.ends_now = None;
                return None;
            }
        };
        if let Some(l) = &mut self.load {
            (l.at, l.turn) = (middle, heading);
        }
        let ends = self.ends.filter(|_| self.block).unwrap_or([r; 3]);
        let was = self.ends_now.unwrap_or(ends);
        let ends = std::array::from_fn(|k| was[k] + (ends[k] - was[k]) * (1.0 - (-25.0 * dt).exp()));
        self.ends_now = Some(ends);
        Some([(1.0, ends[0]), (-1.0, ends[1])].map(|(s, r)| {
            // Under the sides of a ball, flat on the ends of a block.
            let n = if self.block { Vec3::X * s } else { Vec3::new(s, -0.45, -0.25).normalize() };
            (middle + heading * (n * (r + 0.012) + Vec3::X * (s * open)), heading * -n, heading * Vec3::new(-0.15 * s, -0.25, 1.0))
        }))
    }

    /// Palms on the big ball: where each lies, which way it faces, which way its fingers point.
    fn ride(&mut self, dt: f32, chest: Vec3) -> Option<[(Vec3, Vec3, Vec3); 2]> {
        let size = self.legs.one.build.size;
        let shoulder = chest + Quat::from_rotation_y(self.legs.yaw) * Vec3::Z * 0.02 * size + Vec3::Y * 0.12 * size;
        if let Act::Set { to } = self.act && self.t < self.places(to) {
            // Over their head they reach with the arms alone; down to their feet the knees help.
            let high = smooth((to.y - shoulder.y) / (0.35 * size));
            let low = self.lowly(to);
            let lacks = (shoulder.distance(to) - 0.42 * size) / size;
            let lacks = lacks + (-0.75 * self.legs.over - lacks) * high;
            self.bows += ((4.0 * lacks).clamp(-0.6, 0.72 + 0.4 * low) - self.bows) * (1.0 - (-9.0 * dt).exp());
            self.legs.over = (self.legs.over + self.bows * dt).clamp(0.0, 0.8 + 0.35 * low);
            self.legs.low += (0.22 * size * low - self.legs.low) * (1.0 - (-3.0 * dt).exp());
            return None;
        }
        if let (Act::Free, Some(palms)) = (self.act, self.palms) {
            let lacks = (shoulder.distance(palms[0].0.midpoint(palms[1].0)) - 0.46 * size) / size;
            self.bows += ((4.0 * lacks).clamp(-0.9, 0.9) - self.bows) * (1.0 - (-9.0 * dt).exp());
            self.legs.over = (self.legs.over + self.bows * dt).clamp(0.0, 0.95);
            let low = 0.17 * size * smooth(self.legs.over / 0.95);
            self.legs.low += (low - self.legs.low) * (1.0 - (-3.0 * dt).exp());
            return self.palms;
        }
        if let (Act::Free, true) = (self.act, self.stoops > 0.0) {
            let most = DUCK * self.stoops.min(1.0);
            self.bows += ((3.0 * (most - self.legs.over)).clamp(-0.9, 0.9) - self.bows) * (1.0 - (-9.0 * dt).exp());
            self.legs.over = (self.legs.over + self.bows * dt).clamp(0.0, most.max(self.legs.over));
            self.legs.low += (0.22 * size * self.stoops - self.legs.low) * (1.0 - (-3.0 * dt).exp());
            return None;
        }
        let (Act::Push, Some((at, r))) = (self.act, self.big) else {
            self.legs.apart *= (-3.0 * dt).exp();
            self.legs.lifts = LIFT;
            self.legs.wide = 0.0;
            (self.misses, self.deeper, self.slips) = (0.0, 0.0, [0.0; 2]);
            // A little bent over a shovel. And nobody stands up only to go down again.
            let down = self.next.is_some_and(|n| matches!(n, Order::Lift | Order::Scoop | Order::Dig(_)));
            let bent = if down { self.legs.over } else if self.shovel { 0.25 } else { 0.0 };
            self.bows += ((-3.0 * (self.legs.over - bent)).max(-STRAIGHTENS) - self.bows) * (1.0 - (-9.0 * dt).exp());
            self.legs.over = (self.legs.over + self.bows * dt).max(0.0);
            self.legs.low += (0.0 - self.legs.low) * (1.0 - (-3.0 * dt).exp());
            return None;
        };
        let heading = Quat::from_rotation_y(self.legs.yaw);
        let [low, high] = holds(r);
        let side = (0.17 * size / r).min(0.55);
        // It has weight: it follows them a little later, and only while a palm is on it.
        let at = if self.grips() {
            let to = (self.before(r) - at).with_y(0.0) * 6.0 + self.legs.place().2.with_y(0.0);
            self.goes += (to.clamp_length_max(1.15 * keeps_up(r) * r) - self.goes) * (1.0 - (-14.0 * dt).exp());
            at + self.goes * dt
        } else {
            self.goes = Vec3::ZERO;
            for (k, up) in [low + 0.15, 0.5 * (low + high) + 0.15].into_iter().enumerate() {
                let s = if k == 0 { 1.0 } else { -1.0 };
                self.rides[k] = Ride { on: self.turns.inverse() * (heading * on_back(up, side * s)), back: None };
            }
            at
        };
        self.big = Some((at, r));
        let fast = self.goes.length();
        if fast * dt > 1e-6 {
            let axis = Vec3::new(self.goes.z, 0.0, -self.goes.x) / fast;
            let a = fast * dt / r;
            self.turns = (Quat::from_rotation_y(self.twist * a) * Quat::from_axis_angle(axis, a) * self.turns).normalize();
        }
        let rolls = self.goes.dot(heading * Vec3::Z) / r;
        let lies = |on: Vec3| {
            let n = heading.inverse() * (self.turns * on);
            (n.y.atan2(-n.z), n.x)
        };
        for k in 0..2 {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let other = self.rides[1 - k];
            let ride = &mut self.rides[k];
            if let Some((t, from)) = &mut ride.back {
                *t += dt;
                // It leaves the snow and meets it again at the snow's own speed.
                let x = (*t / AGAIN).min(1.0);
                let sways = rolls * AGAIN * (x - 3.0 * x * x + 2.0 * x * x * x);
                let up = from[0] + (low - from[0]) * smooth(x) + sways;
                let aside = from[1] + (side * s - from[1]) * smooth(x);
                ride.on = self.turns.inverse() * (heading * on_back(up, aside));
                if *t >= AGAIN {
                    ride.back = None;
                }
            } else {
                let (up, x) = lies(ride.on);
                let off = up > high || up < low - 0.5 || !(0.02..0.85).contains(&(x * s));
                // Never both at once, and early enough that the other can hold on until this one is back.
                let next = lies(other.on).0;
                let soon = up > next && up > 0.5 * (low + high) && next + rolls * AGAIN > high;
                // Nor does a palm stay where the arm cannot follow any more.
                let stuck = up > next && up > 0.5 * (low + high) && self.slips[k] > 0.012;
                if (off || soon || stuck) && other.back.is_none() {
                    ride.back = Some((0.0, [up, x]));
                }
            }
        }
        let skins = self.skins.unwrap_or([r; 2]);
        let was = self.skins_now.unwrap_or(skins);
        let skins = std::array::from_fn(|k| was[k] + (skins[k] - was[k]) * (1.0 - (-25.0 * dt).exp()));
        self.skins_now = Some(skins);
        let out = [0, 1].map(|k| {
            let s = if k == 0 { 1.0 } else { -1.0 };
            let ride = self.rides[k];
            let off = ride.back.map_or(0.0, |(t, _)| (PI * (t / AGAIN).min(1.0)).sin().powi(2) * 0.05);
            let (up, _) = lies(ride.on);
            let n = self.turns * ride.on;
            let along = heading * Vec3::new(-0.10 * s, up.cos(), up.sin());
            (at + n * (skins[k] + PALM + off), -n, along)
        });
        // They bend until the arms are neither stretched nor folded up.
        let mid = at + heading * on_back(0.5 * (low + high), 0.0) * r;
        let lacks = (shoulder.distance(mid) - 0.44 * size) / size;
        // Not before they have turned to it: nobody turns about bent down like that.
        let aside = wrap_pi((at - self.legs.at).x.atan2((at - self.legs.at).z) - self.legs.yaw).abs();
        let lacks = if self.there || aside < 0.25 { lacks } else { -0.25 * self.legs.over };
        self.bows += ((4.0 * lacks).clamp(-0.9, 0.9) - self.bows) * (1.0 - (-9.0 * dt).exp());
        let small = small(r);
        let most = 1.10 + 0.10 * small;
        self.legs.over = (self.legs.over + self.bows * dt).clamp(0.0, most);
        // The lower it is, the more the knees do, and the further apart they go.
        // Arms that are still too short with the back all the way down: then the knees must.
        let short = self.misses > 0.012 && self.legs.over > 0.98 * most;
        let more = if short { 5.0 * (self.misses - 0.012).min(0.05) } else { -0.08 };
        self.deeper = (self.deeper + more * dt).clamp(0.0, 0.22 * size);
        let low = (0.09 + 0.02 * small) * size * smooth(self.legs.over / most) + self.deeper;
        // A thigh has no room under a chest that low: the boots go through the snow, not over it.
        self.legs.wide = 0.04 * size;
        self.legs.lifts = 0.15;
        self.legs.apart = 0.30 * small * smooth(self.legs.low / (0.11 * size));
        self.legs.low += (low - self.legs.low) * (1.0 - (-3.0 * dt).exp());
        Some(out)
    }

    /// The arm part of the way to a place, in its joints.
    fn arm_part(&self, k: usize, aim: Aim, share: f32, g: &mut Globals) {
        let one = &self.legs.one;
        let arm = one.joints.arms[k];
        let sk = &one.build.sk;
        let turns = |g: &Globals| arm.map(|j| sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j]));
        let before = turns(g);
        one.arm(k, aim, g);
        if share >= 0.999 {
            return;
        }
        let there = turns(g);
        for (n, j) in arm.into_iter().enumerate() {
            let up = sk.parents[j].map_or(Quat::IDENTITY, |up| g.rot[up]);
            one.set(j, up * before[n].slerp(there[n], share), g);
        }
    }

    /// Lets go at the moment the hand is fastest.
    fn release(&mut self, dt: f32, now: &mut Playing) {
        let g = &now.wading.body;
        let one = &self.legs.one;
        let p = &one.build.palms[1];
        let j = one.joints.arms[1][3];
        let palm = g.pos[j] + g.rot[j] * p.at;
        let hand = self.palm.map_or(Vec3::ZERO, |was| (palm - was) / dt.max(1e-4));
        self.palm = Some(palm);
        let Act::Throw { to, rate } = self.act else { return };
        // The hand comes over from below: it lets go when it moves the way the ball must fly.
        let before = takes().throw.hit - self.t * rate;
        let steep = |v: Vec3| v.y.atan2(v.with_y(0.0).length());
        let flies = self.ball.map_or(0.0, |b| steep(lob(to - b.at, (hand.length() * SNAP).max(4.0))));
        let ahead = hand.dot((to - palm).normalize_or(Vec3::Z)) > 0.7 * 8.8 * rate * self.build().size;
        if before > 0.8 / RATE && !(before < 5.5 / RATE && ahead && steep(hand) < flies + 0.10) {
            return;
        }
        if let Some(ball) = self.ball.take() {
            let fast = (hand.length() * SNAP).max(4.0);
            let v = lob(to - ball.at, fast);
            self.off = v.angle_between(hand);
            now.thrown = Some((ball.at, v, ball.radius));
            now.ball = None;
        }
    }
}

/// The flatter way to throw something to a spot at a speed; faster if it would not get there.
#[must_use]
pub fn lob(to: Vec3, fast: f32) -> Vec3 {
    let (far, up) = (to.with_y(0.0).length().max(0.1), to.y);
    let least = (GRAVITY * (up + (up * up + far * far).sqrt())).sqrt();
    let v2 = fast.max(1.02 * least).powi(2);
    let root = (v2 * v2 - GRAVITY * (GRAVITY * far * far + 2.0 * up * v2)).max(0.0).sqrt();
    let steep = ((v2 - root) / (GRAVITY * far)).atan();
    (to.with_y(0.0) / far * steep.cos() + Vec3::Y * steep.sin()) * v2.sqrt()
}

const _: () = assert!(ARMS[1] + 4 == JOINTS);

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    #[test]
    fn powder_keeps_head_motion_without_moving_the_boots() {
        let snow = |_: f32, _: f32, load: f32| 0.32 - 0.22 * (load * 1.6).min(1.0).sqrt();
        let mut walker = Thrower::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 7);
        let mut stiff = walker.clone();
        stiff.give = None;
        let head = walker.build().sk.find(&["Head"]).unwrap();
        let (mut a, mut b) = (Playing::default(), Playing::default());
        let mut peak = 0.0_f32;
        let mut count = 0;
        for i in 0..960 {
            let wish = Wish { velocity: Vec3::Z * 1.2, ..Default::default() };
            walker.step(1.0 / 120.0, &wish, &snow, &mut a);
            stiff.step(1.0 / 120.0, &wish, &snow, &mut b);
            for (f, other) in a.wading.treads.iter().zip(b.wading.treads) {
                assert_eq!(f.at, other.at);
                count += usize::from(f.lands);
            }
            if i > 240 {
                let angle = a.wading.body.rot[head].angle_between(b.wading.body.rot[head]).to_degrees();
                assert!(angle.is_finite());
                peak = peak.max(angle);
            }
        }
        println!("peak head response {peak:.3} degrees across {count} landings");
        assert!(count >= 6 && (0.1..15.0).contains(&peak));
    }

    #[test]
    fn impact_blink_releases_and_retriggers_on_the_guard_clock() {
        let snow = |_: f32, _: f32, _: f32| 0.0;
        for hz in [30, 60, 120] {
            let mut person = Thrower::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 7);
            let mut now = Playing::default();
            for _ in 0..2 {
                person.struck(Vec3::NEG_Z * 8.0, Vec3::Y * 1.5);
                let mut peak = 0.0_f32;
                for _ in 0..hz / 3 {
                    person.step(1.0 / hz as f32, &Wish::default(), &snow, &mut now);
                    peak = peak.max(now.wading.flinch);
                }
                assert!(peak > 0.95 && now.wading.flinch == 0.0);
            }
        }
    }

    /// Clears a path: cuts, throws to one side and the other, lays one down.
    #[test]
    fn a_shovel_digs_heaves_and_lays() {
        for (n, height) in [(1, 1.62), (2, 1.75), (3, 1.88)] {
            let snow = |_: f32, _: f32, load: f32| 0.30 - 0.12 * (load * 1.6).min(1.0).powf(0.5);
            let mut me = Thrower::new(Build::plain(height), Vec3::ZERO, 0.0, &snow, n);
            me.shovel = true;
            let mut now = Playing::default();
            let mut todo = vec![Order::Lay(Vec3::new(0.3, 0.55, 1.3)), Order::Dig(0.24), Order::Heave(-0.9), Order::Dig(0.24), Order::Heave(0.9), Order::Dig(0.24)];
            let (mut pain, mut off, mut fast, mut jump, mut deep) = ((0.0f32, String::new(), 0.0), (0.0f32, 0.0, 0), vec![], (0.0f32, 0.0, 0), 9.0f32);
            let (mut last, mut before) = ([Vec3::ZERO; 6], [Vec3::ZERO; 6]);
            let (mut cut, mut stiff, mut wood) = (0, 0.0f32, None);
            let mut close = 9.0f32;
            let mut effort = 0.0_f32;
            for f in 0..60 * 16 {
                let t = f as f32 * DT;
                if f > 60 && f % 30 == 0 && me.free() && me.has_it() && let Some(o) = todo.pop() {
                    println!("  {t:.1} {o:?}");
                    me.order(o);
                }
                let wish = Wish { velocity: if t > 13.0 { Vec3::Z * 0.6 } else { Vec3::ZERO }, face: Some(0.0), ..Wish::default() };
                me.step(DT, &wish, &snow, &mut now);
                let g = &now.wading.body;
                let j = me.legs.one.joints;
                if t < 12.0 { effort = effort.max(now.wading.exertion); }
                let tool = now.shovel.unwrap();
                cut += usize::from(tool.cuts);
                deep = deep.min(tool.tip.y);
                if tool.lets_go {
                    fast.push((tool.speed.length() * 10.0).round() / 10.0);
                }
                let at = [g.pos[j.trunk[0]], g.pos[j.neck[2]], g.pos[j.arms[0][3]], g.pos[j.arms[1][3]], tool.tip, tool.grip];
                stiff = stiff.max((tool.tip.distance(tool.grip) - LONG).abs());
                for k in 0..6 {
                    let speed = (at[k] - last[k]) / DT;
                    let change = (speed - before[k]).length() / DT;
                    if f > 5 && change > jump.0 {
                        jump = (change, t, k);
                    }
                    before[k] = speed;
                }
                last = at;
                // The hands stay on the wood.
                let axis = (tool.grip - tool.tip).normalize();
                for k in 0..2 {
                    let p = &me.legs.one.build.palms[k];
                    let h = j.arms[k][3];
                    let palm = g.pos[h] + g.rot[h] * p.at - tool.tip;
                    let d = (palm - axis * palm.dot(axis)).length();
                    if k == 0 && t > 2.0 {
                        close = close.min(LONG - palm.dot(axis));
                    }
                    if t > 0.8 && d > off.0 {
                        off = (d, t, k);
                    }
                }
                let p = me.legs.strain(g);
                if f > 5 && p.0 > pain.0 {
                    pain = (p.0, p.1, t);
                }
                if todo.is_empty() && me.free() && t > 12.0 {
                    wood = Some(t);
                }
            }
            assert!(effort > 0.20, "shovelling effort {effort}");
            println!("{n}: hands {close:.2} apart, pain {pain:.2?}, hands off the wood {off:.3?}, blade at {fast:?} m/s, change of speed {jump:.0?}, deepest {deep:.2}, {cut} moments in the snow, bends {stiff:.4}");
            assert!(todo.is_empty() && fast.len() == 3, "{todo:?} {fast:?}");
            assert!(pain.0 < 1.05 && off.0 < 0.08 && jump.0 < 260.0 && close > 0.15, "{pain:?} {off:?} {jump:?} {close}");
            assert!(fast[..2].iter().all(|v| (3.0..6.5).contains(v)), "{fast:?}");
        }
    }

    /// Pushes balls of every size: the palms lie on them and move with them, no foot goes in.
    #[test]
    fn a_big_ball_rolls_under_the_palms() {
        for (n, height, r) in [(1, 1.62, 0.30), (2, 1.75, 0.38), (3, 1.88, 0.45)] {
            let snow = |_: f32, _: f32, load: f32| 0.30 - 0.12 * (load * 1.6).min(1.0).powf(0.5);
            let mut me = Thrower::new(Build::plain(height), Vec3::ZERO, 0.0, &snow, n);
            let mut now = Playing::default();
            me.big = Some((Vec3::new(0.0, 0.30 + r, r * 0.80 + 0.44 * me.build().size), r));
            let (mut slips, mut off, mut foot, mut pain) = ((0.0f32, 0.0), (0.0f32, 0.0), (9.0f32, 0.0), (0.0f32, String::new(), 0.0));
            let (mut last, mut before, mut jump) = ([Vec3::ZERO; 4], [Vec3::ZERO; 4], [(0.0f32, 0.0f32); 4]);
            let (mut lets_go, mut most) = (0, 0.0f32);
            for f in 0..60 * 12 {
                let t = f as f32 * DT;
                if f == 30 {
                    me.order(Order::Push);
                }
                if f == 60 * 10 {
                    me.order(Order::Rise);
                }
                let wish = Wish { velocity: if (2.0..9.0).contains(&t) { Vec3::Z * 0.42 } else { Vec3::ZERO }, face: Some(0.0), ..Wish::default() };
                let was = me.big.unwrap().0;
                me.step(DT, &wish, &snow, &mut now);
                most = most.max(me.legs.over);
                let moved = me.big.unwrap().0 - was;
                let g = &now.wading.body;
                let j = me.legs.one.joints;
                let at = [j.trunk[0], j.neck[2], j.arms[0][3], j.arms[1][3]].map(|k| g.pos[k]);
                for k in 0..4 {
                    let speed = (at[k] - last[k]) / DT;
                    let change = (speed - before[k]).length() / DT;
                    if f > 5 && change > jump[k].0 {
                        jump[k] = (change, t);
                    }
                    before[k] = speed;
                }
                last = at;
                if (2.0..9.9).contains(&t) {
                    for k in 0..2 {
                        let p = &me.legs.one.build.palms[k];
                        let h = j.arms[k][3];
                        let gap = ((g.pos[h] + g.rot[h] * p.at).distance(me.big.unwrap().0) - r - PALM).abs();
                        if me.rides[k].back.is_none() && gap > off.0 {
                            off = (gap, t);
                        }
                        lets_go += usize::from(me.rides[k].back.is_some_and(|b| b.0 == 0.0));
                        let toe = now.wading.treads[k].at + Quat::from_rotation_y(now.wading.treads[k].yaw) * Vec3::Z * 0.10 + Vec3::Y * 0.04;
                        let d = toe.distance(was) - r;
                        if d < foot.0 {
                            foot = (d, t);
                        }
                    }
                    slips.0 = slips.0.max(moved.length() / DT);
                }
                let p = me.legs.strain(g);
                if f > 5 && p.0 > pain.0 {
                    pain = (p.0, p.1, t);
                }
            }
            println!("{n}: ball {r}, palms off it {off:.3?}, toes from it {foot:.2?}, pain {pain:.2?}, change of speed {jump:.0?}, bent {:.2}, lets go {lets_go}, fastest {:.2}", most, slips.0);
            assert!(off.0 < 0.03 && foot.0 > 0.05 && pain.0 < 1.0 && lets_go > 6, "{off:?} {foot:?} {pain:?}");
            assert!(jump.iter().all(|w| w.0 < 160.0), "{jump:?}");
        }
    }

    /// Picks up the middle of a snowman, carries it over and puts it on top.
    #[test]
    fn a_ball_is_lifted_carried_and_put_on_top() {
        for (n, height, r) in [(1, 1.62, 0.17), (2, 1.75, 0.20), (3, 1.88, 0.22)] {
            let snow = |_: f32, _: f32, load: f32| 0.30 - 0.12 * (load * 1.6).min(1.0).powf(0.5);
            let mut me = Thrower::new(Build::plain(height), Vec3::ZERO, 0.0, &snow, n);
            me.block = n == 2;
            let mut now = Playing::default();
            me.big = Some((Vec3::new(0.0, 0.29 + r, 0.26 + r), r));
            let size = me.build().size;
            let goal = Vec3::new(0.0, 0.30 + 0.70 * size + r * 0.9, 3.0);
            let (mut last, mut before, mut jump) = ([Vec3::ZERO; 5], [Vec3::ZERO; 5], [(0.0f32, 0.0f32); 5]);
            let (mut pain, mut off, mut end) = ((0.0f32, String::new(), 0.0), (0.0f32, 0.0), None);
            let mut lies = me.big.unwrap().0;
            for f in 0..60 * 14 {
                let t = f as f32 * DT;
                if f == 30 {
                    me.order(Order::Lift);
                }
                if f == 60 * 9 {
                    me.order(Order::Set(goal));
                }
                let left = goal.z - 0.62 * size - me.legs.place().0.z;
                let wish = Wish { velocity: if t > 4.5 && t < 9.0 { Vec3::Z * (1.5 * left).clamp(0.0, 0.8) } else { Vec3::ZERO }, face: Some(0.0), ..Wish::default() };
                me.step(DT, &wish, &snow, &mut now);
                let g = &now.wading.body;
                let j = me.legs.one.joints;
                if let Some(l) = now.load {
                    lies = l.at;
                    if t > 0.5 {
                        for k in 0..2 {
                            let p = &me.legs.one.build.palms[k];
                            let h = j.arms[k][3];
                            let gap = ((g.pos[h] + g.rot[h] * p.at).distance(l.at) - r - 0.012).abs();
                            if gap > off.0 {
                                off = (gap, t);
                            }
                        }
                    }
                } else if t > 9.0 && end.is_none() {
                    end = Some(lies);
                }
                let at = [g.pos[j.trunk[0]], g.pos[j.neck[2]], g.pos[j.arms[0][3]], g.pos[j.arms[1][3]], lies];
                for k in 0..5 {
                    let speed = (at[k] - last[k]) / DT;
                    let change = (speed - before[k]).length() / DT;
                    if f > 5 && change > jump[k].0 {
                        jump[k] = (change, t);
                    }
                    before[k] = speed;
                }
                last = at;
                let p = me.legs.strain(g);
                if f > 5 && p.0 > pain.0 {
                    pain = (p.0, p.1, t);
                }
            }
            println!("{n}: load {r}, palms off it {off:.3?}, set {:.3?} from its place, pain {pain:.2?}, change of speed {jump:.1?}", end.map(|e| e.distance(goal)));
            assert!(end.is_some_and(|e| e.distance(goal) < 0.01) && off.0 < 0.045 && pain.0 < 1.0, "{end:?} {off:?} {pain:?}");
            assert!(jump.iter().all(|w| w.0 < 160.0), "{jump:?}");
        }
    }

    /// A block goes onto a wall of every height, from the ground to over their head.
    #[test]
    fn a_block_is_set_low_and_overhead() {
        for (n, height) in [(1, 1.62), (2, 1.78), (3, 1.88)] {
            for (up, r) in [(0.20, 0.42), (0.60, 0.42), (1.00, 0.40), (1.40, 0.36), (1.75, 0.30), (2.02, 0.28)] {
                let snow = |_: f32, _: f32, load: f32| 0.10 - 0.05 * (load * 1.6).min(1.0).powf(0.5);
                let mut me = Thrower::new(Build::plain(height), Vec3::ZERO, 0.0, &snow, n);
                me.block = true;
                me.big = Some((Vec3::new(0.0, 0.30, 0.48), r));
                me.ends = Some([r, r, r * 0.45]);
                let size = me.build().size;
                let ahead = 0.66 + (0.30 - 0.66) * smooth((up - 1.3) / 0.7);
                let goal = Vec3::new(0.0, 0.05 + up * size.min(1.0), ahead * size);
                let mut now = Playing::default();
                let (mut pain, mut off, mut jump) = ((0.0f32, String::new(), 0.0), (0.0f32, 0.0), (0.0f32, 0.0));
                let (mut last, mut before) = ([Vec3::ZERO; 4], [Vec3::ZERO; 4]);
                let mut face = 9.0f32;
                for f in 0..60 * 10 {
                    let t = f as f32 * DT;
                    if f == 20 { me.order(Order::Lift); }
                    if f == 60 * 5 { me.order(Order::Set(goal)); }
                    me.step(DT, &Wish { face: Some(0.0), ..Wish::default() }, &snow, &mut now);
                    let g = &now.wading.body;
                    let j = me.legs.one.joints;
                    if let Some(l) = now.load {
                        face = face.min((g.pos[j.neck[2]] + Vec3::Y * 0.08 - l.at).length());
                        if t > 2.6 {
                            for k in 0..2 {
                                let p = &me.legs.one.build.palms[k];
                                let h = j.arms[k][3];
                                // On the end, and not above it.
                                let d = g.pos[h] + g.rot[h] * p.at - l.at;
                                let gap = (d.x.abs() - r - 0.012).abs().max(d.y.abs() - 0.10).max(d.z.abs() - 0.10);
                                if gap > off.0 { off = (gap, t); }
                            }
                        }
                    }
                    let at = [g.pos[j.trunk[0]], g.pos[j.neck[2]], g.pos[j.arms[0][3]], g.pos[j.arms[1][3]]];
                    for k in 0..4 {
                        let speed = (at[k] - last[k]) / DT;
                        let change = (speed - before[k]).length() / DT;
                        if f > 5 && change > jump.0 { jump = (change, t); }
                        before[k] = speed;
                    }
                    last = at;
                    let p = me.legs.strain(g);
                    if f > 5 && p.0 > pain.0 { pain = (p.0, p.1, t); }
                }
                println!("{n}: {up:.2} m up, palms off {off:.3?}, pain {pain:.2?}, change of speed {jump:.0?}, {face:.2} from the face");
                assert!(now.load.is_none() && off.0 < 0.08 && pain.0 < 0.9 && jump.0 < 160.0 && face > 0.2, "{n} {up}: {off:?} {pain:?} {jump:?} {face}");
            }
        }
    }

    /// Told to lift a block, and then not after all: they walk on.
    #[test]
    fn a_lift_called_off_leaves_them_free() {
        let snow = |_: f32, _: f32, load: f32| 0.10 - 0.05 * (load * 1.6).min(1.0).powf(0.5);
        let mut me = Thrower::new(Build::plain(1.75), Vec3::ZERO, 0.0, &snow, 1);
        let mut now = Playing::default();
        let ahead = Wish { velocity: Vec3::Z * 0.8, ..Wish::default() };
        for f in 0..60 * 4 {
            if f == 60 {
                me.block = true;
                me.big = Some((Vec3::new(0.0, 0.30, 1.2), 0.3));
                me.order(Order::Lift);
            }
            me.step(DT, &ahead, &snow, &mut now);
            if f == 61 {
                assert!(!me.free(), "still on their feet's way to it");
                me.unload();
                me.big = None;
            }
        }
        assert!(me.free() && me.legs.place().0.z > 1.5, "{me:?}");
    }

    /// The hands are where the snow comes from, however deep they stand in it.
    #[test]
    fn hands_reach_the_snow_they_take() {
        for (n, height) in [(1, 1.62), (2, 1.75), (3, 1.88)] {
            for deep in [0.0, 0.08, 0.20, 0.35, 0.50] {
                let snow = move |_: f32, _: f32, load: f32| 0.6 - deep * (load * 1.6).min(1.0).powf(0.5);
                let mut me = Thrower::new(Build::plain(height), Vec3::ZERO, 0.0, &snow, n);
                let mut now = Playing::default();
                me.order(Order::Scoop);
                let mut seen = false;
                for _ in 0..60 * 6 {
                    me.step(DT, &Wish::default(), &snow, &mut now);
                    if let Some(p) = now.scooped {
                        let g = &now.wading.body;
                        let j = me.legs.one.joints;
                        let palm = [0, 1].map(|k| g.pos[j.arms[k][3]] + g.rot[j.arms[k][3]] * me.legs.one.build.palms[k].at);
                        let off = palm[0].midpoint(palm[1]) - p;
                        println!("{n}: {deep:.2} deep, hands {off:.3} from the snow, {:.2} apart, strain {:.2?}", palm[0].distance(palm[1]), me.legs.strain(g));
                        seen = true;
                        assert!(me.legs.strain(g).0 < 1.05);
                        assert!(off.length() < 0.05, "{off}");
                    }
                }
                assert!(seen);
            }
        }
    }

    /// One after the other: scoop, press, hide, throw, duck, be hit. Hands and
    /// head do not jump, nothing hurts, the ball stays with the hand and flies
    /// to where it was thrown.
    #[test]
    fn a_fight_without_a_jump() {
        for (n, height, deep) in [(1, 1.62, 0.35), (2, 1.75, 0.35), (3, 1.88, 0.35), (4, 1.62, 0.05), (5, 1.75, 0.10), (6, 1.88, 0.02)] {
            let snow = move |_: f32, _: f32, load: f32| 0.75 - deep * (load * 1.6).min(1.0).powf(0.5);
            let mut me = Thrower::new(Build::plain(height), Vec3::ZERO, 0.0, &snow, n);
            let mut now = Playing::default();
            let goal = Vec3::new(1.5, 1.6, 7.0);
            let plan = [(0.5, Order::Scoop), (6.0, Order::Hide), (8.0, Order::Rise), (9.5, Order::Throw(goal)), (12.5, Order::Duck), (16.0, Order::Scoop), (21.0, Order::Throw(Vec3::new(2.1, 1.4, 9.8)))];
            let mut i = 0;
            let (mut last, mut worst) = ([Vec3::ZERO; 5], [(0.0f32, 0.0f32); 5]);
            let mut before = [Vec3::ZERO; 5];
            let (mut pain, mut thrown, mut far) = ((0.0f32, String::new(), 0.0), 0, 0.0f32);
            for f in 0..60 * 25 {
                let t = f as f32 * DT;
                if i < plan.len() && t > plan[i].0 {
                    me.order(plan[i].1);
                    i += 1;
                }
                if f == 60 * 15 {
                    me.struck(Vec3::new(0.0, 0.0, -11.0), Vec3::new(0.1, 1.3, 0.1));
                }
                me.step(DT, &Wish::default(), &snow, &mut now);
                let g = &now.wading.body;
                let j = me.legs.one.joints;
                let at = [j.trunk[0], j.neck[2], j.arms[0][3], j.arms[1][3], j.arms[1][2]].map(|k| g.pos[k]);
                let throws = matches!(me.act, Act::Throw { .. });
                for k in 0..5 {
                    let speed = (at[k] - last[k]) / DT;
                    let change = (speed - before[k]).length() / DT;
                    if f > 5 && !throws && change > worst[k].0 {
                        worst[k] = (change, t);
                    }
                    before[k] = speed;
                }
                last = at;
                let p = me.legs.strain(g);
                if f > 5 && p.0 > pain.0 {
                    pain = (p.0, p.1, t);
                }
                if let Some(b) = now.ball {
                    let hand = &me.legs.one.build.palms[1];
                    let palm = g.pos[j.arms[1][3]] + g.rot[j.arms[1][3]] * hand.at;
                    far = far.max(palm.distance(b.at) - b.radius);
                }
                if let Some((p, v, _)) = now.thrown {
                    thrown += 1;
                    let goal = if thrown == 1 { goal } else { Vec3::new(2.1, 1.4, 9.8) };
                    let t = (goal - p).with_y(0.0).length() / v.with_y(0.0).length();
                    let there = p + v * t - Vec3::Y * (0.5 * GRAVITY * t * t);
                    println!("  {n}: thrown at {:.1} m/s from {p:.2}, {:.2} rad off the hand, lands {:.3} away", v.length(), me.off, there.distance(goal));
                    assert!(there.distance(goal) < 0.05 && me.off < 0.45);
                }
            }
            println!("{n}: change of speed of hips, head, hands, elbow {worst:.0?}, pain {pain:.2?}, ball off the palm {far:.3}");
            assert!(thrown == 2 && pain.0 < 1.0 && far < 0.05, "{thrown} {pain:?} {far}");
            assert!(worst.iter().all(|w| w.0 < 160.0), "{worst:?}");
        }
    }
}
