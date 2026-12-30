// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Playing basketball with a real ball ([`crate::ball`]).
//!
//! The hands move the ball only while they touch it. A dribble is a push: the
//! ball falls, bounces and comes back by itself, the hand waits where it will
//! be, gives with it and pushes again. A shot leaves the fingers with the
//! speed the arm gave it, and goes in or does not: how well somebody aims
//! ([`Hooper::skill`]) is the only thing that is drawn.
//!
//! It plays on top of whatever moves the legs: give [`Hooper::step`] the body
//! of a walk or a run and the ball comes along. Without one it stands by
//! itself. [`Practice`] is somebody who shoots, runs after the ball and
//! shoots again.

use crate::ball::{BOUNCE, Ball, GRAVITY, Hoop, RADIUS, Touch, shot};
use crate::duo::{Build, Fingers};
use crate::feeling::Feels;
use crate::give::Give;
use crate::limbs::{Aim, One, Sign, Trunk, ease};
use crate::skeleton::{Globals, wrap_pi};
use crate::using::UseMood;
use bevy_math::{Quat, Vec3};

/// How far from the hips a ball is dribbled at most, and from where on it got
/// away, in bodies of 1.75 m.
const REACH: f32 = 0.64;
const LOSES: f32 = 0.76;

/// How hard a hand slows and pushes the ball in a dribble, m/s².
const PUSH: f32 = 42.0;
/// How fast the ball still rises when the hand meets it, m/s.
const MEET: f32 = 1.3;
/// Metres the ball is pushed over by a shooting arm.
const THROW: f32 = 0.34;

const DIP: f32 = 0.34;
const RISE: f32 = 0.30;
const AFTER: f32 = 0.38;

/// What somebody means to do with the ball.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Want {
    /// Leaves it alone. A ball in the hands is held.
    #[default]
    Nothing,
    /// Takes it when it is near enough, from the air or the floor.
    Get,
    Hold,
    /// With the left (0) or right (1) hand. A change of hands crosses over.
    Dribble(usize),
    Shoot,
}

/// Where the body is and how it moves.
#[derive(Clone, Copy, Debug, Default)]
pub struct Moving<'a> {
    /// The point on the floor between the feet.
    pub at: Vec3,
    pub yaw: f32,
    pub velocity: Vec3,
    /// The body as the legs carry it, in the world, of the build's skeleton.
    pub body: Option<&'a Globals>,
}

/// What is going on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// Without the ball.
    Free,
    Hold,
    /// The hand is on the ball.
    Push,
    /// The ball is on its way to the floor and back. How the hand left it,
    /// how long ago, and how long it takes.
    Air { from: Vec3, speed: Vec3, t: f32, takes: f32 },
    /// The way of the throw, and its speed.
    Shot { t: f32, thrown: Option<(Vec3, Vec3)>, from: Vec3, stood: Vec3 },
    /// The ball has gone, the hand is still up.
    After { t: f32, up: Vec3, ahead: Vec3 },
}

/// What a hand does to the ball, as seen from the body.
#[derive(Clone, Copy, Debug)]
struct Touching {
    /// From the ball's middle to the palm.
    side: Vec3,
    fingers: Vec3,
    elbow: Vec3,
}

/// Somebody at this moment.
#[derive(Clone, Debug, Default)]
pub struct Playing {
    /// In the world.
    pub body: Globals,
    pub fingers: [Fingers; 2],
    /// Which hands are on the ball.
    pub touches: [bool; 2],
    /// The middle of the ball, for fingers to close on.
    pub ball: Vec3,
    /// The ball just left for the basket.
    pub shot: bool,
    /// Emotional tone while holding, aiming, scoring, or missing.
    pub mood: UseMood,
    /// Smoothly blended affect `[happy, sad, angry, afraid, disgusted, surprised, pain]`.
    pub affect: Feels,
}

/// Somebody who plays.
#[derive(Clone)]
pub struct Hooper {
    one: One,
    /// From 0 (never held a ball) to 1 (hardly misses).
    pub skill: f32,
    seed: u32,
    shots: u32,
    phase: Phase,
    hand: usize,
    /// How much each hand is with the ball, and how.
    with: [f32; 2],
    touching: [Touching; 2],
    /// The middle of the ball each hand reaches for, seen from the body.
    reach: [Vec3; 2],
    /// How much of the body is ours, how much the hips/trunk square to `m.yaw`
    /// over locomotion legs, how low it is, how far it bows.
    own: f32,
    turn: f32,
    low: f32,
    bow: f32,
    /// How fast what is held goes to its place.
    pull: Vec3,
    /// From each palm to the ball's skin, just now.
    gap: [f32; 2],
    /// How far the free arm is up to keep others away.
    guard: f32,
    /// The heading before, and how fast it turns.
    yaw: Option<f32>,
    turning: f32,
    /// How fast they were, and how that changes.
    was: Vec3,
    gains: Vec3,
    /// How much further down than usual they have to go for the ball.
    stretch: f32,
    /// Where the hips really are on the floor, and how fast they go.
    place: Option<(Vec3, Vec3)>,
    /// How far the ball has to go to be clear of them, seen from the body.
    crowd: Vec3,
    /// How far the hands that hold the ball are from where it needs them.
    tug: Vec3,
    /// How far the ball in a dribble will be from where it should come up.
    stray: Vec3,
    /// Seconds remaining of `Pleased` after scoring (`Touch::NET`).
    scored_for: f32,
    /// Seconds remaining of `Wry` after rim/backboard hit without scoring.
    wry_for: f32,
    /// Smoothly blended affect channels.
    affect: Feels,
    /// Waist, back and neck give a little to starts, stops, turns and jumps.
    give: Option<Give>,
    /// Previous root position for teleport detection.
    give_root: Option<Vec3>,
}

fn low_enough(low: f32, want: f32) -> bool {
    low > want - 0.06
}

fn toward(was: f32, to: f32, by: f32) -> f32 {
    was + (to - was).clamp(-by, by)
}

/// A curve from a place and speed to another in `takes` seconds.
fn between(from: Vec3, v0: Vec3, to: Vec3, v1: Vec3, x: f32, takes: f32) -> Vec3 {
    let (a, b) = (x * x * (3.0 - 2.0 * x), x * (1.0 - x) * (1.0 - x));
    from + (to - from) * a + v0 * (takes * b) - v1 * (takes * x * x * (1.0 - x))
}

/// A number like those of a bell curve, always the same for the same two.
fn chance(seed: u32, n: u32) -> f32 {
    let mut x = seed.wrapping_mul(0x9E37_79B1) ^ n.wrapping_mul(0x85EB_CA6B);
    let mut sum = 0.0;
    for _ in 0..6 {
        x = (x ^ (x >> 15)).wrapping_mul(0xC2B2_AE35);
        x ^= x >> 13;
        sum += x as f32 / u32::MAX as f32 - 0.5;
    }
    sum * std::f32::consts::SQRT_2
}

/// A dribble whose ball (its middle, over where it lies on the floor) turns
/// round at `top`: how fast it is pushed, how high it leaves the hand, and
/// how long it is away.
fn dribble(top: f32) -> (f32, f32, f32) {
    // The push that brings it back just as fast as the hand likes it.
    let back = |push: f32| {
        let leaves = top - push * push / (2.0 * PUSH);
        let up = BOUNCE * (push * push + 2.0 * GRAVITY * leaves.max(0.0)).sqrt();
        let meets = top - MEET * MEET / (2.0 * PUSH);
        up * up - 2.0 * GRAVITY * meets
    };
    let (mut a, mut b) = (1.0, 7.0);
    for _ in 0..24 {
        let m = 0.5 * (a + b);
        if back(m) < MEET * MEET { a = m } else { b = m }
    }
    let leaves = top - a * a / (2.0 * PUSH);
    let down = (a * a + 2.0 * GRAVITY * leaves.max(0.0)).sqrt();
    let away = (down - a + BOUNCE * down - MEET) / GRAVITY;
    (a, leaves, away)
}

impl Hooper {
    #[must_use]
    pub fn new(build: Build, skill: f32, seed: u32) -> Self {
        let give = Give::new(&build.sk);
        let mut one = One::new(build);
        one.calm = true;
        let rest = Touching { side: Vec3::Y, fingers: Vec3::Z, elbow: Vec3::NEG_Z };
        Self {
            one,
            skill,
            seed,
            shots: 0,
            phase: Phase::Free,
            hand: 1,
            with: [0.0; 2],
            touching: [rest; 2],
            reach: [Vec3::new(0.0, 1.0, 0.35); 2],
            own: 0.0,
            turn: 0.0,
            low: 0.0,
            bow: 0.0,
            pull: Vec3::ZERO,
            gap: [1.0; 2],
            guard: 0.0,
            yaw: None,
            turning: 0.0,
            was: Vec3::ZERO,
            gains: Vec3::ZERO,
            stretch: 0.0,
            place: None,
            crowd: Vec3::ZERO,
            tug: Vec3::ZERO,
            stray: Vec3::ZERO,
            scored_for: 0.0,
            wry_for: 0.0,
            affect: [0.0; 7],
            give,
            give_root: None,
        }
    }

    /// Whether the ball is on its way down or up again.
    #[must_use]
    pub fn dribbles(&self) -> bool {
        matches!(self.phase, Phase::Push | Phase::Air { .. })
    }

    /// Whether the ball is theirs, in the hands or in a dribble.
    #[must_use]
    pub fn has_ball(&self) -> bool {
        !matches!(self.phase, Phase::Free | Phase::After { .. })
    }

    /// Whether they are in the middle of a shot, and should be left to stand.
    #[must_use]
    pub fn shooting(&self) -> bool {
        matches!(self.phase, Phase::Shot { .. } | Phase::After { .. })
    }

    /// From each palm to the skin of the ball, metres.
    #[must_use]
    pub fn gaps(&self) -> [f32; 2] {
        self.gap
    }

    /// Where on the floor they really are: legs that walk by themselves may be
    /// a little ahead of or behind where they were sent.
    #[must_use]
    pub fn place(&self) -> Option<Vec3> {
        self.place.map(|p| p.0)
    }

    /// How far a dribbled ball will come up from where the hand would like it,
    /// in the world: who dribbles steps after it.
    #[must_use]
    pub fn stray(&self) -> Vec3 {
        self.stray
    }

    fn follow(&mut self, dt: f32, m: Moving) -> (Vec3, Vec3) {
        let Some(body) = m.body else {
            self.place = Some((m.at, m.velocity));
            return (m.at, m.velocity);
        };
        let hips = body.pos[0].with_y(m.at.y);
        let (mut at, mut v) = self.place.unwrap_or((hips, m.velocity));
        at = (at + v * dt).with_y(m.at.y);
        let off = hips - at;
        // Hips sway with every step: those small ways are not followed.
        at += off * (1.0 - (-15.0 * dt).exp());
        v += off * (70.0 * dt).min(4.0);
        self.place = Some((at, v));
        (at, v)
    }

    /// Puts the ball in their hands.
    pub fn give(&mut self) {
        self.phase = Phase::Hold;
    }

    /// Opens the hands: the ball falls, and the arms go back to what the body
    /// does. A shot that has begun is finished first.
    pub fn let_go(&mut self) {
        if !self.shooting() {
            self.phase = Phase::Free;
        }
    }

    /// `dt` seconds later. The ball flies by itself or goes with the hands:
    /// do not step it elsewhere while this is called with it. `ours` is
    /// `false` when somebody else has it.
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, dt: f32, m: Moving, want: Want, ball: &mut Ball, ours: bool, hoop: Option<&Hoop>, out: &mut Playing) -> Touch {
        // Where they are off to; the hips come after.
        let soon = m.velocity;
        let (at, velocity) = self.follow(dt, m);
        // How far the legs are behind.
        let ahead = (m.at - at).with_y(0.0);
        let m = Moving { at, velocity, ..m };
        let size = self.one.build.size;
        let yaw = Quat::from_rotation_y(m.yaw);
        let to_body = |p: Vec3| yaw.inverse() * (p - m.at);
        let speed = m.velocity.with_y(0.0).length();
        let mut touch = Touch::default();
        out.shot = false;
        self.scored_for = (self.scored_for - dt).max(0.0);
        self.wry_for = (self.wry_for - dt).max(0.0);
        let rate = wrap_pi(m.yaw - self.yaw.unwrap_or(m.yaw)) / dt.max(1e-3);
        self.yaw = Some(m.yaw);
        self.turning += (rate.clamp(-8.0, 8.0) - self.turning) * (1.0 - (-12.0 * dt).exp());
        let gain = ((m.velocity - self.was) / dt.max(1e-3)).with_y(0.0).clamp_length_max(8.0);
        self.was = m.velocity;
        self.gains += (gain - self.gains) * (1.0 - (-14.0 * dt).exp());
        if let Want::Dribble(h) = want {
            // In a dribble, hands change with the push.
            if !matches!(self.phase, Phase::Air { .. } | Phase::Push) {
                self.hand = h.min(1);
            }
        }
        let hand = self.hand;
        let s = if hand == 0 { 1.0 } else { -1.0 };
        // Where the ball turns round in a dribble.
        let quick = (speed / 5.0).min(1.0);
        let top = (0.81 + 0.10 * quick) * size;
        let spot = Vec3::new(0.31 * s * size, 0.0, (0.32 + 0.15 * quick + 0.5 * (self.bow - 0.25).max(0.0)) * size) + self.crowd;
        // However much the body crowds it: never so far out that the next bounce is lost.
        let spot = spot.clamp_length_max(REACH * size);
        let floor = m.at.y;
        let over = |b: &Ball| b.at.y - floor - RADIUS;

        // What the ball does, and what comes next.
        let mut free = false;
        match self.phase {
            Phase::Free | Phase::After { .. } => {
                if ours {
                    touch = ball.step(dt, floor, hoop);
                }
                if let Phase::After { t, up, ahead } = self.phase {
                    let t = t + dt;
                    self.phase = if t > AFTER + 0.35 { Phase::Free } else { Phase::After { t, up, ahead } };
                }
                let p = to_body(ball.at);
                // From the floor nobody takes it that rushes past.
                let slow = p.y > 0.6 * size || (m.velocity - ball.velocity).with_y(0.0).length() < 1.3;
                let near = slow && p.with_y(0.0).length() < 0.70 * size && p.z > if p.y < 0.5 * size { 0.38 } else { 0.25 } * size && p.y < 2.1 * size;
                if ours && want == Want::Get && matches!(self.phase, Phase::Free) {
                    if near && self.with.iter().all(|w| *w > 0.97) && self.gap.iter().all(|g| *g < 0.07) {
                        self.phase = Phase::Hold;
                        // The hands give with it, but not into the chest.
                        let mut give = yaw.inverse() * (ball.velocity - m.velocity) * 0.4;
                        give.z = give.z.max(-0.3);
                        self.pull = m.velocity + yaw * give;
                    }
                }
                free = true;
            }
            Phase::Hold => {
                // Clear of the chest while that is still down.
                self.carry(dt, m, Vec3::new(0.0, 1.06, 0.31 + 0.40 * self.bow) * size + self.crowd, ball);
                // Where arms do not reach, the ball comes to the hands.
                ball.at += self.tug * (1.0 - (-30.0 * dt).exp());
                let settled = self.with.iter().all(|w| *w > 0.97) && (over(ball) + RADIUS - 1.06 * size).abs() < 0.12;
                match want {
                    Want::Dribble(_) if settled => {
                        self.phase = Phase::Push;
                        self.pull = Vec3::ZERO;
                    }
                    Want::Shoot if settled && hoop.is_some() => self.phase = self.gather(ball, m.at),
                    _ => {}
                }
            }
            Phase::Push => {
                // Given with, then pushed: the same pull all along.
                let (push, ..) = dribble(top);
                let v = ball.velocity;
                let want_at = m.at + yaw * spot;
                let side = (want_at - ball.at).with_y(0.0) * 9.0 + m.velocity;
                let mut flat = v.with_y(0.0);
                flat += (side - flat) * (1.0 - (-14.0 * dt).exp());
                // From a hold it is brought to the side first.
                let ready = v.y < -0.8 || self.with[hand] > 0.97 && self.touching[hand].side.y > 0.85 && (want_at - ball.at).with_y(0.0).length() < 0.16 && over(ball) < top + 0.08;
                let up = if ready || v.y > 0.6 { v.y - PUSH * dt } else { ((top - over(ball)) * 8.0).clamp(-0.7, 0.7) };
                ball.velocity = flat.with_y(up);
                ball.at += self.tug * (1.0 - (-20.0 * dt).exp());
                ball.at += (v + ball.velocity) * 0.5 * dt;
                ball.spin *= (-10.0 * dt).exp();
                match want {
                    Want::Shoot | Want::Hold | Want::Nothing | Want::Get if ball.velocity.y < 0.6 => {
                        self.phase = Phase::Hold;
                        self.pull = ball.velocity;
                    }
                    _ if up <= -push || (up < -1.0 && over(ball) < 0.45 * size) => {
                        // Off it goes, to where the hand will be: the other
                        // one, if it is to change.
                        let mut spot = spot;
                        if let Want::Dribble(h) = want {
                            if h != hand {
                                self.hand = h.min(1);
                                spot.x = -spot.x;
                            }
                        }
                        let y = over(ball).max(0.02);
                        let down = -ball.velocity.y;
                        let ground = (down * down + 2.0 * GRAVITY * y).sqrt();
                        let back = BOUNCE * ground;
                        let meets = (top - back * back / (2.0 * PUSH)) / (1.0 - GRAVITY / PUSH);
                        let rise = (back * back - 2.0 * GRAVITY * meets).max(0.0).sqrt();
                        let takes = (ground - down + back - rise) / GRAVITY;
                        // Legs that set off a beat late go as fast as they are led by the time
                        // it is back.
                        let late = 2.0 * (ahead.dot(soon.normalize_or_zero()) - 0.2);
                        let there = m.at + m.velocity.lerp(soon, 0.5 + 0.5 * late.clamp(0.0, 1.0)) * takes + self.gains * (0.35 * takes * takes) + yaw * Quat::from_rotation_y(0.8 * self.turning * takes) * spot;
                        let flat = (there - ball.at).with_y(0.0) / takes;
                        ball.velocity = flat.with_y(-down);
                        // It rolls over the floor as it bounces, so it goes on.
                        ball.spin = Vec3::Y.cross(flat) / RADIUS;
                        self.phase = Phase::Air {
                            from: to_body(ball.at),
                            speed: yaw.inverse() * (ball.velocity - m.velocity),
                            t: 0.0,
                            takes,
                        };
                    }
                    _ => {}
                }
            }
            Phase::Air { from, speed: v, t, takes } => {
                touch = ball.step(dt, floor, hoop);
                let t = t + dt;
                self.phase = Phase::Air { from, speed: v, t, takes };
                self.stray = (ball.at - m.at + (ball.velocity - m.velocity) * (takes - t).max(0.0) - yaw * spot).with_y(0.0);
                let v = ball.velocity.y;
                let rising = t > 0.35 * takes;
                if rising && (v > 0.0 && over(ball) + v * v / (2.0 * PUSH) >= top || v <= 0.0 && t > 0.6 * takes) {
                    // One that got away has to be fetched.
                    let off = to_body(ball.at).with_y(0.0);
                    if off.length() < LOSES * size && off.z > 0.0 && off.distance(spot.with_y(0.0)) < 0.55 * size {
                        self.phase = Phase::Push;
                    } else {
                        self.phase = Phase::Free;
                    }
                }
            }
            Phase::Shot { mut t, mut thrown, from, stood } => {
                t += dt;
                let hoop = hoop.expect("a shot has a basket");
                let ahead = (hoop.rim - m.at).with_y(0.0).normalize_or(yaw * Vec3::Z);
                let side = Vec3::Y.cross(ahead);
                // The place it leaves from, at the height of the jump.
                let leave = stood + Vec3::Y * ((2.07 + 0.14 * self.skill.min(1.0)) * size) + ahead * (0.34 * size) + side * (0.13 * s * size);
                let (v, spin) = *thrown.get_or_insert_with(|| self.aim(leave, hoop));
                let fast = v.length().max(1.0);
                let long = 2.0 * THROW / fast;
                let set = leave - v / fast * THROW;
                let pocket = m.at + Vec3::Y * (1.12 * size) + ahead * (0.30 * size) + side * (0.08 * s * size);
                let was = ball.at;
                let whole = DIP + RISE;
                ball.at = if t < DIP {
                    from.lerp(pocket, ease(t / DIP))
                } else if t < whole {
                    // Up along the body, not through the face.
                    let x = ease((t - DIP) / RISE);
                    pocket.lerp(set, x) + ahead * (0.17 * size * (6.75 * x * x * (1.0 - x)))
                } else {
                    let x = ((t - whole) / long).min(1.0);
                    set.lerp(leave, x * x)
                };
                ball.velocity = (ball.at - was) / dt.max(1e-4);
                ball.spin = Vec3::ZERO;
                if t >= whole + long {
                    ball.at = leave;
                    (ball.velocity, ball.spin) = (v, spin);
                    // What is left of this moment is flown.
                    touch = ball.step(t - whole - long, floor, Some(hoop));
                    self.shots += 1;
                    out.shot = true;
                    self.phase = Phase::After { t: 0.0, up: leave - m.at, ahead };
                } else {
                    self.phase = Phase::Shot { t, thrown, from, stood };
                }
            }
        }
        if !matches!(self.phase, Phase::Air { .. }) {
            self.stray = Vec3::ZERO;
        }
        out.ball = ball.at;
        self.hands(dt, m, want, ball, free, top);
        self.body(dt, m, want, ball, hoop, out);
        if touch.contains(Touch::NET) {
            self.scored_for = 1.8;
            self.wry_for = 0.0;
        } else if (touch.contains(Touch::RIM) || touch.contains(Touch::BOARD)) && self.scored_for <= 0.0 {
            self.wry_for = 1.5;
        }
        let mood = if self.scored_for > 0.0 {
            UseMood::Pleased
        } else if matches!(self.phase, Phase::Shot { .. }) {
            UseMood::Focus
        } else if self.wry_for > 0.0 {
            UseMood::Wry
        } else if matches!(self.phase, Phase::Hold) {
            UseMood::Focus
        } else {
            UseMood::Neutral
        };
        let target = mood.feels();
        let blend = 1.0 - (-6.0 * dt.max(0.0)).exp();
        for (cur, dst) in self.affect.iter_mut().zip(target) {
            let v = *cur + (dst - *cur) * blend;
            *cur = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        }
        out.mood = mood;
        out.affect = self.affect;
        touch
    }

    /// The shot begins.
    fn gather(&self, ball: &Ball, stood: Vec3) -> Phase {
        Phase::Shot { t: 0.0, thrown: None, from: ball.at, stood }
    }

    /// The ball goes to a place before the body, without a jolt.
    fn carry(&mut self, dt: f32, m: Moving, to: Vec3, ball: &mut Ball) {
        let there = m.at + Quat::from_rotation_y(m.yaw) * to;
        // Like a weight on a spring that does not swing.
        let k = 11.0;
        let v = self.pull - m.velocity;
        let off = ball.at - there;
        let a = (v + off * k) * dt;
        let e = (-k * dt).exp();
        ball.at = there + (off + a) * e;
        self.pull = (v - a * k) * e + m.velocity;
        ball.velocity = self.pull;
        ball.spin *= (-12.0 * dt).exp();
    }

    /// How well they aim today.
    fn aim(&self, from: Vec3, hoop: &Hoop) -> (Vec3, Vec3) {
        let (v, spin) = shot(from, hoop).unwrap_or((Vec3::Y * 5.0, Vec3::ZERO));
        let miss = (1.0 - self.skill).max(0.0);
        let n = 3 * self.shots;
        let side = chance(self.seed, n) * (0.004 + 0.034 * miss);
        let push = chance(self.seed, n + 1) * (0.005 + 0.036 * miss);
        let up = chance(self.seed, n + 2) * (0.006 + 0.03 * miss);
        let across = v.with_y(0.0).cross(Vec3::Y).normalize_or(Vec3::X);
        (Quat::from_rotation_y(side) * Quat::from_axis_angle(across, up) * v * (1.0 + push), spin)
    }

    fn stoop(&self, p: Vec3) -> f32 {
        ((0.98 - p.y / self.one.build.size) / 0.86).clamp(0.0, 1.0)
    }

    /// Where the hands should be.
    #[allow(clippy::too_many_arguments)]
    fn hands(&mut self, dt: f32, m: Moving, want: Want, ball: &Ball, free: bool, top: f32) {
        let size = self.one.build.size;
        let yaw = Quat::from_rotation_y(m.yaw);
        let at = yaw.inverse() * (ball.at - m.at);
        for hand in 0..2 {
            let s = if hand == 0 { 1.0 } else { -1.0 };
            let mine = hand == self.hand;
            let v = |a: [f32; 3]| Vec3::new(a[0] * s, a[1], a[2]);
            // Beside it, elbows out: how one holds a ball.
            let hold = Touching {
                side: v([0.92, -0.12, -0.32]).normalize(),
                fingers: v([-0.25, 0.45, 1.0]),
                elbow: v([1.0, -0.9, -0.5]),
            };
            let mut how = hold;
            let mut to = at;
            let mut on = 1.0;
            let mut rate = if matches!(self.phase, Phase::Free) { 1.0 / 0.40 } else { 1.0 / 0.20 };
            match self.phase {
                Phase::Free => {
                    let far = at.with_y(0.0).length();
                    let get = free && want == Want::Get && far < 1.15 * size && at.y < 2.2 * size;
                    on = f32::from(u8::from(get));
                    if at.y < 0.6 * size {
                        // From the floor, with the hands under it.
                        how.side = v([0.90, -0.30, 0.0]).normalize();
                        how.fingers = v([-0.2, -0.7, 1.0]);
                        how.elbow = v([1.0, 0.5, -0.4]);
                    }
                    if get {
                        // Not further than arms go.
                        to = at.with_y(0.0).clamp_length_max(0.66 * size).with_y(at.y);
                    }
                }
                Phase::Hold => {
                    let x = ease((at.y / size - 0.25) / 0.5);
                    how.side = v([0.90, -0.30, 0.0]).lerp(how.side, x).normalize();
                    how.fingers = v([-0.2, -0.7, 1.0]).lerp(how.fingers, x);
                    how.elbow = v([1.0, 0.5, -0.4]).lerp(how.elbow, x);
                }
                Phase::Push | Phase::Air { .. } => {
                    how = Touching {
                        side: v([0.16, 1.0, -0.20]).normalize(),
                        fingers: v([-0.12, -0.10, 1.0]),
                        elbow: v([0.85, 0.05, -0.9]),
                    };
                    on = f32::from(u8::from(mine));
                    if !mine && matches!(self.phase, Phase::Push) && self.with[hand] > 0.5 && ball.velocity.y > -0.9 && -at.x * s < 0.13 * size {
                        // Lets go when the ball is off to the other side.
                        (how, on) = (hold, 1.0);
                    }
                    rate = if mine { 1.0 / 0.16 } else { 1.0 / 0.28 };
                    if let Phase::Air { from, speed, t, takes } = self.phase {
                        // Waits for it where it comes up.
                        let left = (takes - t).max(0.0);
                        let will = at + (yaw.inverse() * (ball.velocity - m.velocity)).with_y(0.0) * left;
                        let will = will.with_y(top - MEET * MEET / (2.0 * PUSH) + RADIUS);
                        let x = (t / takes).clamp(0.0, 1.0);
                        to = between(from, speed * Vec3::new(0.3, 0.4, 0.3), will, Vec3::Y * MEET, x, takes);
                        // Never behind the back.
                        to.z = to.z.max(0.04 * size);
                    }
                }
                Phase::Shot { t, .. } => {
                    let x = ease(t / (DIP + 0.7 * RISE));
                    if mine {
                        // Turns in under and behind the ball.
                        let (a, b) = (hold.side, v([0.05, -0.50, -0.86]).normalize());
                        how.side = a.lerp(b, x).normalize();
                        how.fingers = hold.fingers.lerp(v([0.0, 1.0, -0.45]), x);
                        how.elbow = hold.elbow.lerp(v([0.22, -1.0, 0.45]), x);
                    } else {
                        how.side = hold.side.lerp(v([0.98, 0.0, -0.1]), x).normalize();
                        how.fingers = hold.fingers.lerp(v([0.0, 1.0, 0.25]), x);
                        how.elbow = hold.elbow.lerp(v([0.9, -0.7, 0.3]), x);
                        // The guiding hand lets go as the arm pushes.
                        if t > DIP + RISE {
                            on = 0.35;
                            rate = 1.0 / 0.25;
                        }
                    }
                }
                Phase::After { t, up, ahead } => {
                    let a = yaw.inverse() * ahead;
                    let up = yaw.inverse() * up;
                    // The wrist folds over and the hand stays up there.
                    let fold = ease(t / 0.16);
                    if mine {
                        how.side = Vec3::new(0.0, -0.50, 0.0).lerp(Vec3::Y * 0.95, fold) - a * (0.86 - 0.55 * fold);
                        how.side = how.side.normalize();
                        how.fingers = (Vec3::Y * 1.0 - a * 0.4).lerp(a - Vec3::Y * 0.55, fold);
                        how.elbow = v([0.3, -1.0, 0.3]);
                        to = up + a * (0.05 * fold * size) - Vec3::Y * ((0.05 + 2.0 * RADIUS) * fold * size);
                        on = f32::from(u8::from(t < AFTER));
                        rate = 1.0 / 0.60;
                    } else {
                        on = 0.0;
                        rate = 1.0 / 0.35;
                        how = self.touching[hand];
                        to = self.reach[hand];
                    }
                }
            }
            if on == 0.0 {
                // It leaves from where it was, in a dribble off the ball too.
                (how, to) = (self.touching[hand], self.reach[hand]);
                if matches!(self.phase, Phase::Push | Phase::Air { .. }) {
                    to += how.side * (0.6 * dt);
                }
            }
            self.with[hand] = toward(self.with[hand], on, rate * dt);
            // A hand that joins comes from where it is easy, one that has the
            // ball goes round it without a jump.
            let soft = if self.with[hand] < 0.05 { 1.0 } else { 1.0 - (-13.0 * dt).exp() };
            let sharp = if matches!(self.phase, Phase::Shot { .. } | Phase::After { .. }) { 1.0 - (-30.0 * dt).exp() } else { soft };
            let was = &mut self.touching[hand];
            was.side = was.side.lerp(how.side, sharp).normalize_or(how.side);
            was.fingers = was.fingers.lerp(how.fingers, sharp);
            was.elbow = was.elbow.lerp(how.elbow, sharp);
            self.reach[hand] = to;
        }
    }

    /// The whole body to go with it.
    fn body(&mut self, dt: f32, m: Moving, want: Want, ball: &mut Ball, hoop: Option<&Hoop>, out: &mut Playing) {
        let size = self.one.build.size;
        let yaw = Quat::from_rotation_y(m.yaw);
        let speed = m.velocity.with_y(0.0).length();
        let at = yaw.inverse() * (ball.at - m.at);
        // How low, how far bowed, how high off the floor, up on the toes.
        let (mut low, mut bow, mut jump, mut toes) = (0.0, 0.03, 0.0, 0.0);
        let mut quick = 5.0;
        // A ball that is far ahead is leant after.
        let reach = (0.9 * (at.z / size - 0.48)).clamp(0.0, 0.4);
        // Hands reach relative to `m.yaw`; when a moving locomotion body's
        // heading lags behind while reaching for or holding the ball, square
        // the hips/trunk up to `m.yaw` while keeping the locomotion feet planted.
        let yaw_lag = m.body.map_or(0.0, |b| wrap_pi(m.yaw - crate::skeleton::yaw_of(b.rot[0])).abs());
        let mut own = f32::from(u8::from(m.body.is_none() || speed < 0.15));
        let mut want_turn = 0.0;
        match self.phase {
            Phase::Free if want == Want::Get && at.with_y(0.0).length() < if at.y < 0.6 * size { 0.80 } else { 1.15 } * size && at.y < 2.2 * size => {
                if at.y < 1.6 * size {
                    // Whose arms are short goes down further.
                    let short = low_enough(self.low, self.stoop(at)) && self.gap.iter().any(|g| *g > 0.045);
                    self.stretch = (self.stretch + if short { 0.9 * dt } else { 0.0 }).min(0.35);
                    low = self.stoop(at) + 0.5 * self.stretch;
                    bow = 0.05 + 1.15 * self.stoop(at) + self.stretch;
                }
                own = f32::from(u8::from(m.body.is_none() || speed < 0.8));
                want_turn = f32::from(u8::from(m.body.is_some() && own < 1.0 && yaw_lag > 0.35));
            }
            Phase::Free => own = f32::from(u8::from(m.body.is_none())),
            Phase::Hold => {
                // Comes up with the ball.
                low = self.stoop(at).max(0.10);
                bow = 0.05 + 1.15 * self.stoop(at).max(0.06) + reach;
                want_turn = f32::from(u8::from(m.body.is_some() && own < 1.0 && yaw_lag > 0.35));
            }
            Phase::Push | Phase::Air { .. } => {
                (low, bow) = (0.20, 0.22 + reach);
                want_turn = f32::from(u8::from(m.body.is_some() && own < 1.0 && yaw_lag > 0.35));
            }
            Phase::Shot { t, .. } => {
                own = 1.0;
                quick = 30.0;
                let x = ease(t / DIP) * (1.0 - ease((t - DIP) / (0.62 * RISE)));
                (low, bow) = (0.10 * (1.0 - ease(t / DIP)) + 0.46 * x, 0.05 + 0.20 * x);
                (jump, toes) = self.jump(t - DIP - 0.62 * RISE);
            }
            Phase::After { t, .. } => {
                own = 1.0;
                quick = 12.0;
                let since = t + RISE * 0.38 + 2.0 * THROW / 8.0;
                (jump, toes) = self.jump(since);
                let land = since - 2.0 * self.up_for();
                low = 0.34 * ease(land / 0.12) * (1.0 - ease((land - 0.12) / 0.4));
                bow = 0.04 + 0.3 * low;
            }
        }
        if !matches!(self.phase, Phase::Free) {
            self.stretch = toward(self.stretch, 0.0, 0.8 * dt);
        }
        let near = 1.0 - (-quick * dt).exp();
        self.guard = toward(self.guard, if self.has_ball() { 0.75 } else { 0.0 }, dt / 0.35);
        self.low += (low - self.low) * near;
        self.bow += (bow - self.bow) * near;
        self.own = toward(self.own, own, dt / 0.22);
        self.turn = toward(self.turn, want_turn, dt / 0.22);
        let watch = match (self.phase, hoop) {
            (Phase::Shot { .. } | Phase::After { .. }, Some(h)) => h.rim,
            (Phase::Free, _) if want == Want::Get => ball.at,
            (Phase::Hold | Phase::Push | Phase::Air { .. }, Some(h)) => h.rim.with_y(m.at.y + 1.9),
            _ => m.at + yaw * Vec3::new(0.0, 1.6 * size, 4.0),
        };
        // The hips make room for the ball too.
        let aside = (self.crowd * -0.5).with_y(0.0).clamp_length_max(0.08 * size);
        let trunk = Trunk {
            shift: Vec3::new(0.0, -0.50 * self.low * size, 0.0) + aside,
            bend: Vec3::new(self.bow, 0.0, 0.0),
            look: Vec3::new(1.0, 1.0, 1.0),
            tilt: 0.0,
        };
        // One foot a little ahead, on the side of the shooting hand.
        let lead = if self.hand == 0 { [0.07, -0.05] } else { [-0.05, 0.07] };
        let wide = 0.03 + 0.13 * self.low;
        let feet = [[lead[0], wide, toes], [lead[1], -wide, toes]];
        let g = &mut out.body;
        self.one.stand((m.at + Vec3::Y * jump, yaw), &trunk, feet, g);
        if let Some(body) = m.body {
            self.join(body, ease(self.own), g);
            if self.own < 1.0 && self.turn > 0.0 {
                self.square_torso(yaw, ease(self.turn), g);
            }
        }
        if self.own < 1.0 {
            self.sink(yaw, yaw * aside, 1.0 - ease(self.own), g);
        }
        self.one.look(yaw, &trunk, watch, g);
        if let Some(give) = &mut self.give {
            if dt.is_finite() && dt > 0.0 {
                let root = g.pos[0];
                if !root.is_finite() {
                    give.reset();
                    self.give_root = None;
                } else if dt > 0.25 {
                    give.reset();
                    self.give_root = Some(root);
                } else {
                    if self.give_root.is_some_and(|prev| prev.distance_squared(root) > (12.0 * dt).max(1.0).powi(2)) {
                        give.reset();
                    }
                    self.give_root = Some(root);
                    give.rides(dt, &self.one, g);
                }
            }
        }
        let pre_arms = g.clone();
        let base_body = (self.own < 1.0 && m.body.is_some()).then_some(&pre_arms);
        self.solve_arms(m, yaw, ball, base_body, out);
        let active_push = match self.phase {
            Phase::Hold | Phase::Push => true,
            Phase::Shot { t, .. } => t < DIP + RISE,
            _ => false,
        };
        let near = active_push || matches!(self.phase, Phase::Air { t, takes, .. } if t > 0.5 * takes);
        let world_push = if near { self.crowded(ball.at, yaw, &out.body) } else { Vec3::ZERO };
        let mut applied = Vec3::ZERO;
        if active_push && world_push.length_squared() > 1e-8 {
            let push = world_push.clamp_length_max((5.5 * dt).clamp(0.02, 0.10));
            ball.at += push;
            out.ball = ball.at;
            applied = push;
            let dir = push.normalize_or_zero();
            let rel_v = (ball.velocity - m.velocity).with_y(0.0);
            let inward = rel_v.dot(dir);
            if inward < 0.0 {
                let bounce = -1.25 * inward * dir;
                ball.velocity += bounce;
                if matches!(self.phase, Phase::Hold) {
                    self.pull += bounce;
                }
            }
            if push.length_squared() > 1e-6 {
                let local_push = yaw.inverse() * push;
                for hand in 0..2 {
                    if self.with[hand] > 0.01 {
                        self.reach[hand] += local_push;
                    }
                }
                out.body.clone_from(&pre_arms);
                self.solve_arms(m, yaw, ball, base_body, out);
            }
        }
        let more = yaw.inverse() * world_push;
        if matches!(self.phase, Phase::Hold) {
            // And off the body it is held in front of.
            let left = world_push - applied;
            self.tug += left * 1.5 + applied * 0.5;
        }
        self.crowd = ((self.crowd + more * (22.0 * dt)) * (-1.5 * dt).exp()).clamp_length_max(0.22 * size);
    }

    /// Solves both arms onto the ball (or swing/guard) and updates palm gaps and `tug`.
    fn solve_arms(&mut self, m: Moving, yaw: Quat, ball: &Ball, base_body: Option<&Globals>, out: &mut Playing) {
        let g = &mut out.body;
        self.tug = Vec3::ZERO;
        for hand in 0..2 {
            let t = self.touching[hand];
            let share = ease(self.with[hand]);
            let palm = m.at + yaw * (self.reach[hand] + t.side * (RADIUS + 0.005));
            let on = self.one.palm_on(hand, palm, yaw * -t.side, yaw * t.fingers, yaw * t.elbow);
            // The other arm keeps people away, or swings with the run.
            let guard = ease(self.guard) * self.own;
            let rest = self.one.gesture(hand, Sign::Rest, 0.0, g);
            let chop = self.one.gesture(hand, Sign::Open, 0.0, g);
            let easy: Aim = rest.toward(chop, guard);
            if self.own >= 1.0 || m.body.is_none() {
                self.one.arm_along(hand, &[(easy, 1.0), (on, share)], g);
            } else if share > 0.0 {
                if let Some(swing) = base_body {
                    self.one.arm_along(hand, &[(easy, 1.0), (on, share)], g);
                    self.arm_between(hand, swing, share.max(ease(self.own)), g);
                } else {
                    let swing = g.clone();
                    self.one.arm_along(hand, &[(easy, 1.0), (on, share)], g);
                    self.arm_between(hand, &swing, share.max(ease(self.own)), g);
                }
            }
            out.fingers[hand] = Fingers {
                curl: 0.30 - 0.12 * share,
                ..Fingers::default()
            };
            self.gap[hand] = (self.palm(hand, g).distance(ball.at) - RADIUS).abs();
            let miss = self.palm(hand, g) - ball.at - yaw * t.side * RADIUS;
            match self.phase {
                Phase::Hold => self.tug += miss * 0.5,
                Phase::Push if hand == self.hand => self.tug += miss.with_y(0.0) * self.with[hand],
                _ => {}
            }
            out.touches[hand] = self.with[hand] > 0.97 && self.gap[hand] < 0.05 && !matches!(self.phase, Phase::Free | Phase::Air { .. } | Phase::After { .. });
        }
    }

    /// Which way the ball has to go, and how far, to be off the trunk, head,
    /// thighs, shins and arms.
    fn crowded(&self, ball: Vec3, yaw: Quat, g: &Globals) -> Vec3 {
        let size = self.one.build.size;
        let j = &self.one.joints;
        let hips = g.pos[0];
        let shape = &self.one.build.shape;
        let thighs = j.legs.map(|l| (g.pos[l[0]], g.pos[l[1]], 0.088));
        let shins = j.legs.map(|l| (g.pos[l[1]], g.pos[l[2]], 0.068));
        let idle = 1 - self.hand;
        let idle_on = self.with[idle] < 0.5;
        let idle_upper = (g.pos[j.arms[idle][1]], g.pos[j.arms[idle][2]], if idle_on { 0.062 } else { -1.0 });
        let idle_fore = (g.pos[j.arms[idle][2]], g.pos[j.arms[idle][3]], if idle_on { 0.055 } else { -1.0 });
        // Of an arm that holds it, the part before the wrist.
        let fore = [0, 1].map(|h| {
            let [_, _, elbow, wrist] = j.arms[h].map(|j| g.pos[j]);
            (elbow, elbow.lerp(wrist, 0.6), if self.with[h] < 0.5 { -1.0 } else { 0.038 })
        });
        let capsules = [thighs[0], thighs[1], shins[0], shins[1], idle_upper, idle_fore, fore[0], fore[1]];
        let want_gap = RADIUS + 0.015;
        let mut p = ball;
        // 3 iterations of Gauss-Seidel projection resolving deepest penetration
        // first so paired constraints (e.g. left/right thighs) never cancel out.
        for _ in 0..3 {
            let mut order: [(usize, f32); 9] = [(0, 0.0); 9];
            let mut count = 0usize;

            let skin_short = want_gap - shape.gap(g, p);
            if skin_short > 0.0 {
                order[count] = (0, skin_short);
                count += 1;
            }
            for (idx, &(a, b, thick)) in capsules.iter().enumerate() {
                if thick < 0.0 {
                    continue;
                }
                let d = b - a;
                let on = a + d * ((p - a).dot(d) / d.length_squared().max(1e-6)).clamp(0.0, 1.0);
                let short = thick * size + want_gap - (p - on).length();
                if short > 0.0 {
                    order[count] = (idx + 1, short);
                    count += 1;
                }
            }
            if count == 0 {
                break;
            }
            order[..count].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut moved = false;
            for &(kind, _) in &order[..count] {
                let fallback = (p - hips).with_y(0.0).normalize_or(yaw * Vec3::Z);
                if kind == 0 {
                    let short = want_gap - shape.gap(g, p);
                    if short > 1e-5 {
                        let e = 0.01;
                        let grad = Vec3::new(
                            shape.gap(g, p + Vec3::X * e) - shape.gap(g, p - Vec3::X * e),
                            0.0,
                            shape.gap(g, p + Vec3::Z * e) - shape.gap(g, p - Vec3::Z * e),
                        );
                        let dir = grad.normalize_or(fallback);
                        p += dir * short;
                        moved = true;
                    }
                } else {
                    let (a, b, thick) = capsules[kind - 1];
                    let d = b - a;
                    let on = a + d * ((p - a).dot(d) / d.length_squared().max(1e-6)).clamp(0.0, 1.0);
                    let short = thick * size + want_gap - (p - on).length();
                    if short > 1e-5 {
                        let dir = (p - on).with_y(0.0).normalize_or(fallback);
                        p += dir * short;
                        moved = true;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        (p - ball).with_y(0.0)
    }

    fn palm(&self, hand: usize, g: &Globals) -> Vec3 {
        let j = self.one.joints.arms[hand][3];
        g.pos[j] + g.rot[j] * self.one.build.palms[hand].at
    }

    /// How long they rise.
    fn up_for(&self) -> f32 {
        (2.0 * self.height() / GRAVITY).sqrt()
    }

    fn height(&self) -> f32 {
        (0.16 + 0.14 * self.skill) * self.one.build.size
    }

    /// How high they are `t` seconds after they push off, and how far up on
    /// their toes.
    fn jump(&self, t: f32) -> (f32, f32) {
        let up = self.up_for();
        let x = (t / up - 1.0).clamp(-1.0, 1.0);
        let toes = 0.07 * ease((t + 0.10) / 0.10) * (1.0 - ease((t - 2.0 * up) / 0.10));
        (self.height() * (1.0 - x * x), toes * self.one.build.size)
    }

    /// `share` of `ours`, the rest of `body`, joint by joint.
    fn join(&self, body: &Globals, share: f32, ours: &mut Globals) {
        if share >= 1.0 {
            return;
        }
        let sk = &self.one.build.sk;
        let local = |g: &Globals, j: usize| sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j]);
        let rot: Vec<Quat> = (0..sk.names.len()).map(|j| local(body, j).slerp(local(ours, j), share)).collect();
        let root = body.pos[0].lerp(ours.pos[0], share);
        sk.fk(root, &rot, ours);
    }

    /// Squares the hips and trunk toward `yaw` while keeping the locomotion
    /// feet planted where the supplied body placed them.
    fn square_torso(&self, yaw: Quat, share: f32, g: &mut Globals) {
        let delta = wrap_pi(crate::skeleton::yaw_of(yaw) - crate::skeleton::yaw_of(g.rot[0]));
        if delta.abs() < 1e-4 {
            return;
        }
        let one = &self.one;
        let legs = one.joints.legs;
        let feet = legs.map(|l| (g.pos[l[2]], g.rot[l[2]], g.pos[l[1]] - g.pos[l[0]].lerp(g.pos[l[2]], 0.5)));
        let q = Quat::from_rotation_y(delta * share);
        one.rules.spin(g, 0, q);
        for (leg, (foot, turn, knee)) in legs.into_iter().zip(feet) {
            let ahead = (knee + yaw * Vec3::Z * 0.05).normalize_or(yaw * Vec3::Z);
            one.limb(leg, foot, ahead, Vec3::NEG_Y, Vec3::Z, g);
            one.set(leg[2], turn, g);
        }
    }

    /// Over a walk or a run: lower in the hips and the chest further down, the
    /// feet stay where they are.
    fn sink(&self, yaw: Quat, aside: Vec3, share: f32, g: &mut Globals) {
        let one = &self.one;
        let legs = one.joints.legs;
        let feet = legs.map(|l| (g.pos[l[2]], g.rot[l[2]], g.pos[l[1]] - g.pos[l[0]].lerp(g.pos[l[2]], 0.5)));
        let down = Vec3::Y * (-0.45 * self.low * share * one.build.size) + aside * share;
        for p in &mut g.pos {
            *p += down;
        }
        let q = Quat::from_axis_angle(yaw * Vec3::X, 0.55 * self.bow * share);
        for j in [one.joints.trunk[1], one.joints.trunk[2]] {
            one.rules.spin(g, j, q);
        }
        for (leg, (foot, turn, knee)) in legs.into_iter().zip(feet) {
            let ahead = (knee + yaw * Vec3::Z * 0.05).normalize_or(yaw * Vec3::Z);
            one.limb(leg, foot, ahead, Vec3::NEG_Y, Vec3::Z, g);
            one.set(leg[2], turn, g);
        }
    }

    /// An arm part of the way from how it is in `was` to how it is in `g`.
    fn arm_between(&self, hand: usize, was: &Globals, share: f32, g: &mut Globals) {
        let sk = &self.one.build.sk;
        let arm = self.one.joints.arms[hand];
        let turns = |g: &Globals| arm.map(|j| sk.parents[j].map_or(g.rot[j], |up| g.rot[up].inverse() * g.rot[j]));
        let (a, b) = (turns(was), turns(g));
        for (i, j) in arm.into_iter().enumerate() {
            let up = sk.parents[j].map_or(Quat::IDENTITY, |up| g.rot[up]);
            self.one.set(j, up * a[i].slerp(b[i], share), g);
        }
    }
}

/// Somebody alone with a ball and a basket: dribbles to a spot, shoots, goes
/// after the ball, and on to the next spot.
#[derive(Clone, Debug)]
pub struct Practice {
    pub at: Vec3,
    pub yaw: f32,
    pub velocity: Vec3,
    /// How fast they go, m/s.
    pub walk: f32,
    seed: u32,
    spot: u32,
    still: f32,
}

impl Practice {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, seed: u32) -> Self {
        Self { at, yaw, velocity: Vec3::ZERO, walk: 2.6, seed, spot: 0, still: 0.0 }
    }

    /// The next place to shoot from.
    #[must_use]
    pub fn spot(&self, hoop: &Hoop) -> Vec3 {
        let a = (self.seed.wrapping_add(self.spot)).wrapping_mul(0x9E37_79B1);
        let (x, y) = ((a >> 16) as f32 / 65535.0, (a & 0xFFFF) as f32 / 65535.0);
        let side = Quat::from_rotation_y((x - 0.5) * 2.2);
        hoop.rim.with_y(self.at.y) + side * hoop.out * (2.4 + 3.6 * y)
    }

    /// Goes on for `dt` seconds: moves itself, and says what to do with the
    /// ball. Pass `at`, `yaw` and `velocity` to [`Hooper::step`].
    pub fn step(&mut self, dt: f32, me: &Hooper, ball: &Ball, hoop: &Hoop) -> Want {
        let spot = self.spot(hoop);
        let here = me.place().unwrap_or(self.at);
        let (go, watch, want) = if me.shooting() {
            self.still = 0.0;
            (None, hoop.rim, Want::Shoot)
        } else if me.has_ball() {
            let far = (spot - here).with_y(0.0).length();
            let turned = self.off(here, hoop.rim) < 0.10;
            if me.low > 0.25 {
                // Up with the ball first.
                (None, here + Quat::from_rotation_y(self.yaw) * Vec3::Z, Want::Hold)
            } else if far > 1.2 && !me.dribbles() && self.off(here, spot) > 0.5 {
                // Turns round on the spot, ball in both hands.
                self.still = 0.0;
                (None, spot, Want::Hold)
            } else if far > if self.still > 0.0 { 0.60 } else { 0.35 } {
                self.still = 0.0;
                // The hand away from the basket.
                let left = (spot - here).cross(hoop.rim - here).y < 0.0;
                (Some(spot), if far > 1.2 { spot } else { hoop.rim }, Want::Dribble(usize::from(!left)))
            } else {
                self.still += dt;
                (None, hoop.rim, if turned && self.still > 0.9 { Want::Shoot } else { Want::Dribble(1) })
            }
        } else {
            // To where it will be, a little short of it.
            let away = (ball.at - here).with_y(0.0);
            let soon = ball.later((away.length() / (2.0 * self.walk)).min(0.8), here.y);
            let to = (soon.at - here).with_y(0.0);
            let stop = to.normalize_or(Vec3::Z) * if soon.at.y - here.y < 0.4 { 0.52 } else { 0.40 };
            if self.still > 0.0 {
                self.still = 0.0;
                self.spot += 1;
            }
            (Some(here + to - stop), ball.at, Want::Get)
        };
        let to = go.map_or(Vec3::ZERO, |g| (g - here).with_y(0.0));
        let fast = if want == Want::Get { 1.35 } else { 1.0 } * self.walk;
        // Runs with a ball that rolls away.
        let along = if want == Want::Get { ball.velocity.with_y(0.0) * 0.8 } else { Vec3::ZERO };
        // With the ball they slow down in time, so that it does not run on.
        let pull = if me.has_ball() { (4.0 * to.length()).sqrt() / to.length().max(0.05) } else { 3.5 };
        let wish = (to * pull + along).clamp_length_max(fast) + (me.stray() - me.stray().clamp_length_max(0.10)) * 5.0;
        self.velocity += (wish - self.velocity).clamp_length_max(if me.low > 0.4 { 9.0 } else if me.has_ball() { 2.6 } else { 7.0 } * dt);
        if me.shooting() {
            self.velocity = Vec3::ZERO;
        }
        self.at += self.velocity * dt;
        // A ball in a dribble has to come along, and one that is held does not go through
        // whoever turns with it.
        self.face(here, watch, if me.dribbles() { 1.8 } else if me.has_ball() { 3.0 } else { 5.0 }, dt);
        if want == Want::Shoot && !me.shooting() && self.velocity.length() > 0.3 { Want::Hold } else { want }
    }

    fn face(&mut self, here: Vec3, watch: Vec3, most: f32, dt: f32) {
        let look = (watch - here).with_y(0.0);
        if look.length() > 0.12 {
            let turn = wrap_pi(look.x.atan2(look.z) - self.yaw);
            self.yaw = wrap_pi(self.yaw + (turn * 8.0).clamp(-most, most) * dt);
        }
    }

    fn off(&self, here: Vec3, p: Vec3) -> f32 {
        let d = p - here;
        wrap_pi(d.x.atan2(d.z) - self.yaw).abs()
    }

    /// Has the ball and is done with this spot.
    pub fn next(&mut self) {
        self.spot += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;

    struct Game {
        me: Hooper,
        go: Practice,
        ball: Ball,
        hoop: Hoop,
        now: Playing,
    }

    impl Game {
        fn new(skill: f32, seed: u32) -> Self {
            let hoop = Hoop::new(Vec3::ZERO, 0.0);
            let mut me = Hooper::new(Build::plain(1.85), skill, seed);
            me.give();
            let go = Practice::new(Vec3::new(1.0, 0.0, 6.0), 3.1, seed);
            Self { me, ball: Ball::at(go.at + Vec3::new(0.0, 1.1, -0.35)), go, hoop, now: Playing::default() }
        }

        fn step(&mut self) -> Touch {
            let want = self.go.step(DT, &self.me, &self.ball, &self.hoop);
            let m = Moving { at: self.go.at, yaw: self.go.yaw, velocity: self.go.velocity, body: None };
            self.me.step(DT, m, want, &mut self.ball, true, Some(&self.hoop), &mut self.now)
        }

        fn palm(&self, hand: usize) -> Vec3 {
            self.me.palm(hand, &self.now.body)
        }
    }

    #[test]
    fn a_dribble_comes_back_to_the_hand() {
        for top in [0.6, 0.76, 0.9] {
            let (push, leaves, away) = dribble(top);
            assert!((3.0..6.0).contains(&push) && leaves > 0.25 && (0.25..0.6).contains(&away), "{top}: {push} {leaves} {away}");
        }
    }

    /// How often they score is up to how well they aim, and nobody else.
    #[test]
    fn practice_pays() {
        let score = |skill: f32| {
            let (mut shots, mut points) = (0, 0);
            for seed in 0..4 {
                let mut g = Game::new(skill, seed);
                let mut open = false;
                for _ in 0..(150.0 / DT) as usize {
                    let touch = g.step();
                    if g.now.shot {
                        (shots, open) = (shots + 1, true);
                    }
                    if open && touch.contains(Touch::NET) {
                        (points, open) = (points + 1, false);
                    }
                }
            }
            println!("skill {skill}: {points} of {shots}");
            (points as f32 / shots as f32, shots)
        };
        let (bad, some, good) = (score(0.2), score(0.6), score(0.95));
        assert!(bad.0 < 0.45 && good.0 > 0.75 && some.0 > bad.0 && some.0 < good.0);
        assert!(bad.1 > 36 && good.1 > 36, "they do get the ball back");
    }

    /// The ball is where the hand is whenever a hand moves it, never jumps,
    /// and nothing hurts.
    #[test]
    fn hands_are_on_the_ball_and_nothing_jumps() {
        let mut g = Game::new(0.7, 3);
        g.step();
        let (mut was, mut ball) = (g.now.clone(), g.ball);
        let (mut off, mut leap, mut pain, mut hop) = ([0.0f32; 4], [0.0f32; 4], [0.0f32; 4], 0.0f32);
        for i in 0..(60.0 / DT) as usize {
            g.step();
            let k = match g.me.phase {
                Phase::Hold => 0,
                Phase::Push | Phase::Air { .. } => 1,
                Phase::Shot { .. } | Phase::After { .. } => 2,
                Phase::Free => 3,
            };
            if i > 30 {
                for hand in 0..2 {
                    if g.now.touches[hand] {
                        off[k] = off[k].max((g.palm(hand).distance(g.ball.at) - RADIUS).abs());
                    }
                    let j = g.me.one.joints.arms[hand];
                    let v = [j[2], j[3]].map(|j| (g.now.body.pos[j] - was.body.pos[j]).length() / DT);
                    leap[k] = leap[k].max(v[0]).max(v[1]);
                    for j in j {
                        pain[k] = pain[k].max(g.me.one.rules.pain(&g.now.body, j));
                    }
                }
                hop = hop.max(g.ball.at.distance(ball.at) / DT);
            }
            (was, ball) = (g.now.clone(), g.ball);
        }
        println!("hold, dribble, shoot, get: off {off:.3?} m, speed {leap:.1?} m/s, pain {pain:.2?}, ball {hop:.1} m/s");
        assert!(off.iter().all(|o| *o < 0.08), "{off:?}");
        assert!(leap.iter().all(|v| *v < 9.0), "{leap:?}");
        assert!(hop < 13.0);
        assert!(pain.iter().all(|p| *p < 1.5), "{pain:?}");
    }

    /// Basketball emits Focus during hold/shot, Pleased after scoring, Wry on
    /// rim/board miss, and Neutral otherwise, with bounded smooth affect.
    #[test]
    fn hoops_mood_and_affect_follow_play() {
        let mut g = Game::new(0.95, 1);
        let mut saw_focus = false;
        let mut saw_pleased = false;
        for _ in 0..(45.0 / DT) as usize {
            g.step();
            assert!(g.now.affect.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
            if matches!(g.me.phase, Phase::Hold | Phase::Shot { .. }) && g.me.scored_for <= 0.0 && g.me.wry_for <= 0.0 {
                assert_eq!(g.now.mood, UseMood::Focus);
                saw_focus = true;
            }
            if g.now.mood == UseMood::Pleased {
                saw_pleased = true;
            }
        }
        assert!(saw_focus && saw_pleased, "focus={saw_focus} pleased={saw_pleased}");

        // Direct rim hit without scoring triggers Wry for ~1.5 s then returns to Neutral.
        let hoop = Hoop::new(Vec3::ZERO, 0.0);
        let mut me = Hooper::new(Build::plain(1.80), 0.1, 7);
        let mut ball = Ball::at(hoop.rim + Vec3::new(0.24, 0.25, 0.0));
        ball.velocity = Vec3::new(0.0, -3.5, 0.0);
        let mut now = Playing::default();
        let m = Moving { at: Vec3::new(0.0, 0.0, 4.0), yaw: std::f32::consts::PI, velocity: Vec3::ZERO, body: None };
        let mut saw_wry = false;
        for _ in 0..90 {
            let touch = me.step(DT, m, Want::Nothing, &mut ball, true, Some(&hoop), &mut now);
            if touch.contains(Touch::RIM) || touch.contains(Touch::BOARD) {
                assert_eq!(now.mood, UseMood::Wry);
                saw_wry = true;
            }
        }
        assert!(saw_wry, "expected rim hit to trigger Wry");
        for _ in 0..120 {
            me.step(DT, m, Want::Nothing, &mut ball, true, Some(&hoop), &mut now);
        }
        assert_eq!(now.mood, UseMood::Neutral);
    }

    /// Crowded clearance resolves measured torso skin and paired thighs cleanly
    /// regardless of facing yaw.
    #[test]
    fn crowded_clears_skin_and_thighs_at_any_yaw() {
        for yaw_angle in [0.0f32, std::f32::consts::FRAC_PI_2, std::f32::consts::PI, -1.2] {
            let yaw = Quat::from_rotation_y(yaw_angle);
            let me = Hooper::new(Build::plain(1.80), 0.8, 2);
            let mut g = Globals::default();
            let trunk = Trunk { shift: Vec3::ZERO, bend: Vec3::ZERO, look: Vec3::ONE, tilt: 0.0 };
            me.one.stand((Vec3::ZERO, yaw), &trunk, [[0.0, 0.08, 0.0], [0.0, -0.08, 0.0]], &mut g);
            // Put the ball right between the thighs / in front of the pelvis.
            let ball = Vec3::new(0.0, 0.72, 0.0) + yaw * Vec3::new(0.0, 0.0, 0.06);
            let push = me.crowded(ball, yaw, &g);
            assert!(push.length() > 0.05, "yaw {yaw_angle}: push {push:?}");
            // Push must point outward along facing forward, never world +Z.
            assert!(push.dot(yaw * Vec3::Z) > 0.04, "yaw {yaw_angle}: push {push:?}");
            let clear = ball + push;
            assert!(me.one.build.shape.gap(&g, clear) >= RADIUS + 0.01, "yaw {yaw_angle}");
        }
    }

    fn run_hoops(rate: f32, seconds: f32, much: f32, move_at: impl Fn(f32) -> (Vec3, Vec3)) -> (Vec<[Quat; 2]>, f32, f32) {
        let mut me = Hooper::new(Build::plain(1.80), 0.8, 5);
        me.give();
        if let Some(g) = &mut me.give {
            g.much = much;
        }
        let hoop = Hoop::new(Vec3::new(0.0, 0.0, -4.0), 0.0);
        let (p0, _) = move_at(0.0);
        let mut prev_at = p0;
        let mut ball = Ball::at(p0 + Vec3::new(0.0, 1.06, 0.35));
        let mut now = Playing::default();
        let chest = me.one.joints.trunk[3];
        let head = me.one.joints.neck[2];
        let legs = me.one.joints.legs;
        let dt = 1.0 / rate;
        let mut poses = Vec::new();
        let mut max_palm_gap = 0.0f32;
        let mut max_foot_drift = 0.0f32;
        let steps = (seconds * rate) as usize;
        for i in 0..steps {
            let t = i as f32 * dt;
            let (at, velocity) = move_at(t);
            if at.distance_squared(prev_at) > 1.0 {
                ball.at += at - prev_at;
            }
            prev_at = at;
            let m = Moving { at, yaw: 0.0, velocity, body: None };
            me.step(dt, m, Want::Hold, &mut ball, true, Some(&hoop), &mut now);
            if i > (0.5 * rate) as usize {
                for hand in 0..2 {
                    if now.touches[hand] {
                        max_palm_gap = max_palm_gap.max(me.gap[hand]);
                    }
                }
                for l in legs {
                    let ankle = now.body.pos[l[2]];
                    let feet_base = at.y;
                    if (ankle.y - feet_base).is_finite() {
                        max_foot_drift = max_foot_drift.max((ankle.y - feet_base - 0.08).abs());
                    }
                }
            }
            poses.push([now.body.rot[chest], now.body.rot[head]]);
        }
        (poses, max_palm_gap, max_foot_drift)
    }

    fn quat_deg(a: Quat, b: Quat) -> f32 {
        let d = a * b.inverse();
        let sin = d.xyz().length();
        2.0 * sin.atan2(d.w.abs()).to_degrees()
    }

    fn max_give_delta(a: &[[Quat; 2]], b: &[[Quat; 2]], range: std::ops::Range<usize>) -> [f32; 2] {
        range.fold([0.0f32; 2], |m, i| {
            [m[0].max(quat_deg(a[i][0], b[i][0])), m[1].max(quat_deg(a[i][1], b[i][1]))]
        })
    }

    #[test]
    fn standing_still() {
        let path = |_| (Vec3::ZERO, Vec3::ZERO);
        // Let initial Hold crouch/bow/ball settle over the first two seconds, then check steady state.
        let (soft, palm, _) = run_hoops(60.0, 3.5, 1.0, path);
        let (stiff, _, _) = run_hoops(60.0, 3.5, 0.0, path);
        let d = max_give_delta(&soft, &stiff, 150..210);
        assert!(d[0] < 0.05 && d[1] < 0.05, "unexpected sway while still: {d:?}");
        assert!(palm < 0.05, "palm gap: {palm}");
    }

    #[test]
    fn hard_stop_or_impulse_gives_and_settles() {
        let path = |t: f32| {
            if t < 1.0 {
                (Vec3::new(0.0, 0.0, 3.0 * t), Vec3::new(0.0, 0.0, 3.0))
            } else if t < 1.25 {
                let s = t - 1.0;
                let v = 3.0 * (1.0 - s / 0.25);
                (Vec3::new(0.0, 0.0, 3.0 + 3.0 * s - 6.0 * s * s), Vec3::new(0.0, 0.0, v))
            } else {
                (Vec3::new(0.0, 0.0, 3.375), Vec3::ZERO)
            }
        };
        let (soft, palm, _) = run_hoops(60.0, 3.0, 1.0, path);
        let (stiff, _, _) = run_hoops(60.0, 3.0, 0.0, path);
        let peak = max_give_delta(&soft, &stiff, 60..105);
        let settled = max_give_delta(&soft, &stiff, 160..180);
        assert!(peak[0] > 0.3 && peak[1] > 0.3, "expected clear give on hard stop: {peak:?}");
        assert!(settled[0] < 0.2 && settled[1] < 0.2, "expected give to settle: {settled:?}");
        assert!(palm < 0.05, "palm gap: {palm}");
    }

    #[test]
    fn rate_consistent_and_teleport_safe() {
        let sway = |t: f32| {
            let x = 0.25 * (3.5 * t).sin();
            let vx = 0.875 * (3.5 * t).cos();
            (Vec3::new(x, 0.0, 1.6 * t), Vec3::new(vx, 0.0, 1.6))
        };
        let (soft60, palm60, _) = run_hoops(60.0, 2.5, 1.0, sway);
        let (stiff60, _, _) = run_hoops(60.0, 2.5, 0.0, sway);
        let (soft120, palm120, _) = run_hoops(120.0, 2.5, 1.0, sway);
        let (stiff120, _, _) = run_hoops(120.0, 2.5, 0.0, sway);
        let d60 = max_give_delta(&soft60, &stiff60, 60..150);
        let d120 = max_give_delta(&soft120, &stiff120, 120..300);
        assert!(d60[0] > 0.1 && d60[1] > 0.1, "expected give during sway: {d60:?}");
        for k in 0..2 {
            assert!((d60[k] - d120[k]).abs() < 0.35 * d60[k].max(0.5), "rate drift [{k}]: {d60:?} vs {d120:?}");
        }
        assert!(palm60 < 0.05 && palm120 < 0.05, "palm gap: {palm60} {palm120}");

        // Teleport 50 m instantaneously (with the held ball): give resets cleanly so the only
        // residual give is the small turn as gaze snaps toward the distant hoop (< 0.2 / 0.5 deg).
        let jump = |t: f32| (if t < 0.5 { Vec3::ZERO } else { Vec3::new(50.0, 0.0, 0.0) }, Vec3::ZERO);
        let (jsoft, _, _) = run_hoops(60.0, 1.0, 1.0, jump);
        let (jstiff, _, _) = run_hoops(60.0, 1.0, 0.0, jump);
        let jd = max_give_delta(&jsoft, &jstiff, 30..60);
        assert!(jd[0].is_finite() && jd[1].is_finite() && jd[0] < 0.2 && jd[1] < 0.5, "teleport spike: {jd:?}");
        // On the exact teleport frame (30), give.reset() keeps chest and head pinned
        // (allowing < 0.02 deg for tiny pre-jump settle differences between soft and stiff runs).
        let frame_of_jump = max_give_delta(&jsoft, &jstiff, 30..31);
        assert!(frame_of_jump[0] < 0.02 && frame_of_jump[1] < 0.02, "jump frame spike: {frame_of_jump:?}");
    }

    /// When locomotion lags behind `m.yaw` during an overhead catch (between
    /// `1.6 * size` and `2.2 * size`), `Hooper` squares up the hips/torso to
    /// `m.yaw` while keeping the locomotion stride feet planted, without crouching.
    #[test]
    fn lagging_body_squares_up_for_overhead_catch() {
        let build = Build::plain(1.60);
        let size = build.size;
        let mut me = Hooper::new(build.clone(), 0.8, 1);
        let trunk = Trunk { shift: Vec3::ZERO, bend: Vec3::ZERO, look: Vec3::ONE, tilt: 0.0 };
        let vel = Vec3::new(0.9, 0.0, 0.0);
        let mut ball = Ball::at(Vec3::ZERO);
        let mut now = Playing::default();
        let mut lagging = Globals::default();
        for step_i in 0..20 {
            let at = vel * (step_i as f32 * DT);
            // Moving locomotion body faces -Z while `m.yaw` faces +X (~105° mismatch), with distinct stride feet.
            me.one.stand((at, Quat::from_rotation_y(-3.05)), &trunk, [[0.25, 0.08, 0.0], [-0.25, -0.08, 0.0]], &mut lagging);
            let m = Moving { at, yaw: 1.40, velocity: vel, body: Some(&lagging) };
            // Hold the ball inside the (1.6 * size, 2.2 * size) overhead window relative to the player.
            ball.at = at + Quat::from_rotation_y(m.yaw) * Vec3::new(-0.15, 1.80 * size, 0.40 * size);
            ball.velocity = vel;
            me.step(DT, m, Want::Get, &mut ball, true, None, &mut now);
        }
        assert!(me.own == 0.0, "moving torso correction must keep full-body own at 0, got {}", me.own);
        assert!(me.turn > 0.99, "expected Hooper to square hips/torso, got turn={}", me.turn);
        assert!(me.stretch == 0.0, "overhead reach must not crouch/stretch, got {}", me.stretch);
        let off = wrap_pi(1.40 - crate::skeleton::yaw_of(now.body.rot[0])).abs();
        assert!(off < 0.05, "hips should square up to m.yaw, off={off:.3} rad");
        for leg in me.one.joints.legs {
            let drift = now.body.pos[leg[2]].distance(lagging.pos[leg[2]]);
            assert!(drift < 0.02, "locomotion foot drifted by {drift:.4} m");
        }
    }
}
