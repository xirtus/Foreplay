// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Two ways to move a character from the same wishes:
//! [`Matcher`] (motion matching + inertialization + foot locks) and
//! [`LoopBaseline`] (looping clips moved by the game, cross-faded).

use crate::control::{Simulation, Wish};
use crate::database::{DIMS, Database, FUTURE_S};
use crate::ik::FootLocks;
use crate::inertia::{Inertializer, PoseVel, ang_vel};
use crate::skeleton::{Globals, wrap_pi, yaw_quat};
use bevy_math::{Quat, Vec3};
use std::sync::Arc;

/// One displayed frame.
#[derive(Clone, Debug, Default)]
pub struct Output {
    /// World hips position.
    pub root: Vec3,
    /// Local rotations, joint 0 in world space.
    pub rot: Vec<Quat>,
    pub globals: Globals,
    /// Feet planted according to the motion being shown.
    pub contact: [bool; 2],
    /// Character ground point and heading.
    pub pos: Vec3,
    pub yaw: f32,
    /// Where the game wanted the character (simulation).
    pub sim_pos: Vec3,
    pub sim_yaw: f32,
    /// Clip name + frame shown (for captions).
    pub clip: String,
    pub frame: usize,
}

fn pose_vel_into(db: &Database, i: usize, out: &mut PoseVel) {
    let f = &db.frames[i];
    let n = if f.runway > 0 || db.frames.get(i + 1).is_some_and(|g| g.clip == f.clip) { (i + 1).min(db.frames.len() - 1) } else { i };
    let g = &db.frames[n];
    let dt = 1.0 / db.fps;
    let same = g.clip == f.clip && n != i;
    out.rot.clone_from(&f.rot);
    out.hips = f.hips;
    out.ang.resize(f.rot.len(), Vec3::ZERO);
    for ((dst, a), b) in out.ang.iter_mut().zip(&f.rot).zip(&g.rot) {
        *dst = if same { ang_vel(*a, *b, dt) } else { Vec3::ZERO };
    }
    out.hips_vel = if same { (g.hips - f.hips) / dt } else { Vec3::ZERO };
}

fn pose_vel(db: &Database, i: usize) -> PoseVel {
    let mut out = PoseVel { rot: Vec::new(), hips: Vec3::ZERO, ang: Vec::new(), hips_vel: Vec3::ZERO };
    pose_vel_into(db, i, &mut out);
    out
}

fn place(db: &Database, pose: &PoseVel, pos: Vec3, yaw: f32, out: &mut Output) {
    let yq = yaw_quat(yaw);
    out.rot.clone_from(&pose.rot);
    out.rot[0] = (yq * pose.rot[0]).normalize();
    out.root = pos + yq * pose.hips;
    db.skeleton.fk(out.root, &out.rot, &mut out.globals);
    out.pos = pos;
    out.yaw = yaw;
}

fn yaw_of_dir(d: Vec3) -> f32 {
    d.x.atan2(d.z)
}

/// Fit a longitudinal deceleration to three successive ground speeds.
/// A single noisy velocity sample cannot start a braking prediction.
#[derive(Default)]
struct Braking {
    previous_drop: f32,
    decel: f32,
}

impl Braking {
    fn observe(&mut self, before: Vec3, now: Vec3, fps: f32) {
        let a = before.with_y(0.0);
        let b = now.with_y(0.0);
        let (u, v) = (a.length(), b.length());
        // A direction change or a full stop ends this history.
        if v < 0.05 || u <= v || a.dot(b) < 0.98 * u * v {
            *self = Self::default();
            return;
        }
        let drop = u - v;
        // The least-squares slope on three equally spaced samples. Reject
        // uneven declines: variable pace can look like a sustained stop.
        self.decel = if drop.min(self.previous_drop) >= 0.75 * drop.max(self.previous_drop) {
            (drop + self.previous_drop) * 0.5 * fps
        } else {
            0.0
        };
        self.previous_drop = drop;
    }

    /// Distance to subtract from the constant-velocity prediction. Extrapolate
    /// only to the first trajectory key, then coast at the remaining speed.
    fn correction(&self, velocity: Vec3, horizon: f32) -> Vec3 {
        if self.decel <= 0.0 {
            return Vec3::ZERO;
        }
        let v = velocity.with_y(0.0);
        let t = horizon.min(FUTURE_S[0]).min(v.length() / self.decel);
        v.normalize_or_zero() * (self.decel * t * (horizon - 0.5 * t))
    }
}

/// Motion matching runtime.
pub struct Matcher {
    pub db: Arc<Database>,
    /// Optional quantized SoA index used for fast exact full-corpus searches.
    pub index: Option<Arc<crate::flow_engine::kdtree::QuantizedSoaIndex>>,
    pub sim: Simulation,
    pub cur: usize,
    /// How much of the way to the next frame is done, and how fast it plays: whoever spares a leg
    /// hurries over it ([`crate::reflex::Aches`]).
    part: f32,
    pub pace: f32,
    pos: Vec3,
    yaw: f32,
    inert: Inertializer,
    locks: FootLocks,
    shown: PoseVel,
    scratch: PoseVel,
    next_scratch: PoseVel,
    since_search: u32,
    /// Search every N frames (3 = 0.1 s at 30 fps).
    pub search_every: u32,
    /// Character is pulled toward the simulation with this halflife, s.
    pub sync_halflife: f32,
    /// Most the character may lag the simulation, metres.
    pub sync_max: f32,
    /// A jump must be better than playing on by this much (feature cost), so
    /// the body does not hop between equals.
    pub stay: f32,
    /// Per clip: may the matcher use it now (empty = all).
    pub allowed: Vec<bool>,
    /// Frames spent moving some other way than facing.
    sideways: u32,
    braking: Braking,
    support_drop: f32,
    /// Maximum pelvis yield, metres. Set to zero to disable assisted reach.
    pub max_support_drop: f32,
    pub transitions: usize,
    pub last_search_us: f64,
}

impl Matcher {
    pub fn new(db: Arc<Database>, start_clip: &str, pos: Vec3, yaw: f32) -> Self {
        let cur = db
            .clip_index(start_clip)
            .map(|c| db.clip_start[c])
            .unwrap_or(0);
        let (joints, shown) = (db.skeleton.len(), pose_vel(&db, cur));
        Self {
            db,
            index: None,
            sim: Simulation::new(pos, yaw),
            cur,
            part: 0.0,
            pace: 1.0,
            pos,
            yaw,
            inert: Inertializer::new(joints, 0.1),
            locks: FootLocks::default(),
            shown,
            scratch: PoseVel { rot: Vec::with_capacity(joints), hips: Vec3::ZERO, ang: Vec::with_capacity(joints), hips_vel: Vec3::ZERO },
            next_scratch: PoseVel { rot: Vec::with_capacity(joints), hips: Vec3::ZERO, ang: Vec::with_capacity(joints), hips_vel: Vec3::ZERO },
            since_search: 0,
            search_every: 3,
            sync_halflife: 1.0,
            sync_max: 0.5,
            stay: 0.5,
            allowed: Vec::new(),
            sideways: 0,
            braking: Braking::default(),
            support_drop: 0.0,
            max_support_drop: 0.05,
            transitions: 0,
            last_search_us: 0.0,
        }
    }

    /// Attach a [`QuantizedSoaIndex`](crate::flow_engine::kdtree::QuantizedSoaIndex)
    /// so full-corpus searches (`allowed.is_empty()`) use L2-resident slab pruning
    /// instead of `O(N * 27)` linear scanning.
    #[must_use]
    pub fn with_index(
        mut self,
        index: Arc<crate::flow_engine::kdtree::QuantizedSoaIndex>,
    ) -> Self {
        self.index = Some(index);
        self
    }

    /// Go into the current clip where leg `foot` (0 = left) comes down, as
    /// after a jump. A clip that never lifts it stays as it is.
    pub fn start_on(&mut self, foot: usize) {
        let clip = self.db.frames[self.cur].clip;
        let end = self.db.clip_start.get(clip + 1).copied().unwrap_or(self.db.frames.len());
        // Not in the first steps, whose speeds are smoothed from one side.
        let from = (self.cur + self.db.fps as usize / 2).max(1);
        let down = |i: &usize| self.db.frames[*i].contact[foot] && !self.db.frames[*i - 1].contact[foot];
        if let Some(i) = (from..end).find(down) {
            (self.cur, self.part) = (i, 0.0);
            pose_vel_into(&self.db, i, &mut self.shown);
        }
    }

    /// When foot `k` (0 = left) comes down, if the motion plays on as it is,
    /// and where its ankle is then: seconds from now, and the place over a
    /// floor at 0. `None` for a foot that stays up for a second.
    #[must_use]
    pub fn landing(&self, k: usize) -> Option<(f32, Vec3)> {
        let db = &*self.db;
        let (mut pos, mut yaw) = (self.pos, self.yaw);
        for n in 0..db.fps as usize {
            let f = db.frames.get(self.cur + n).filter(|f| f.clip == db.frames[self.cur].clip)?;
            if f.contact[k] {
                let at = Vec3::from_slice(&f.raw[k * 3..k * 3 + 3]);
                let frames = (n as f32 - self.part).max(0.0);
                return Some((frames / db.fps / self.pace.max(0.1), pos + yaw_quat(yaw) * at));
            }
            let part = if n == 0 { 1.0 - self.part } else { 1.0 };
            pos += yaw_quat(yaw) * f.step_pos * part;
            yaw += f.step_yaw * part;
        }
        None
    }

    /// Goes on from a pose that something else made (a stumble): `now` and
    /// `before`, a frame earlier, over a floor at 0. Foot `down` has just come
    /// down and stays where it is; `clip` is what to go on with.
    pub fn resume(&mut self, clip: &str, before: &Globals, now: &Globals, down: usize, velocity: Vec3) {
        let db = self.db.clone();
        let local = |g: &Globals, yaw: f32| -> Vec<Quat> {
            (0..g.rot.len())
                .map(|j| match db.skeleton.parents[j] {
                    Some(p) => g.rot[p].inverse() * g.rot[j],
                    None => yaw_quat(yaw).inverse() * g.rot[j],
                }.normalize())
                .collect()
        };
        self.yaw = crate::skeleton::yaw_of(now.rot[0]);
        self.cur = db.clip_index(clip).map_or(self.cur, |c| db.clip_start[c]);
        self.part = 0.0;
        self.start_on(down);
        let to = pose_vel(&db, self.cur);
        self.pos = now.pos[0].with_y(0.0) - yaw_quat(self.yaw) * to.hips.with_y(0.0);
        let dt = 1.0 / db.fps;
        let (rot, was) = (local(now, self.yaw), local(before, self.yaw));
        let back = yaw_quat(self.yaw).inverse();
        let step = db.frames[self.cur].step_pos / dt;
        self.shown = PoseVel {
            ang: was.iter().zip(&rot).map(|(a, b)| ang_vel(*a, *b, dt)).collect(),
            hips: back * (now.pos[0] - self.pos),
            hips_vel: back * ((now.pos[0] - before.pos[0]) / dt) - step,
            rot,
        };
        self.inert.transition(&self.shown, &to);
        self.locks = FootLocks::default();
        self.support_drop = 0.0;
        let shown = now.pos[db.rig.legs[down].ankle];
        let print = &mut self.locks.feet[down];
        (print.weight, print.shown, print.target) = (1.0, shown, shown);
        // Recovery can end far from the last matched step. Do not pull
        // the landed body back toward the simulation from before the fall.
        self.sim.pos = self.pos;
        self.sim.yaw = self.yaw;
        self.sim.acc = Vec3::ZERO;
        self.sim.yaw_vel = 0.0;
        self.sim.vel = velocity;
        self.braking = Braking::default();
        self.since_search = 0;
        self.sideways = 0;
    }

    fn query(&self, wish: &Wish) -> [f32; DIMS] {
        let mut raw = self.db.frames[self.cur].raw;
        let inv = yaw_quat(self.yaw).inverse();
        for (k, (p, y)) in self.sim.predict(wish).iter().enumerate() {
            let lp = inv * (*p - self.pos - self.braking.correction(wish.velocity, FUTURE_S[k]));
            let d = yaw_quat(wrap_pi(*y - self.yaw)) * Vec3::Z;
            raw[15 + k * 2] = lp.x;
            raw[16 + k * 2] = lp.z;
            raw[21 + k * 2] = d.x;
            raw[22 + k * 2] = d.z;
        }
        self.db.norm(&raw)
    }

    /// One frame on from the player's or AI's wish.
    pub fn step(&mut self, wish: &Wish, out: &mut Output) {
        self.braking = Braking::default();
        self.sim.step(wish, 1.0 / self.db.fps);
        self.advance(wish, out, 0.0);
    }

    /// One frame on when the game moves the character itself (a crowd walker
    /// on its route, a networked player): the body follows `pos` / `yaw`.
    pub fn follow(&mut self, pos: Vec3, yaw: f32, velocity: Vec3, out: &mut Output) {
        // A jump (respawn, teleport) is not something to walk to.
        if pos.distance(self.sim.pos) > 2.0 {
            (self.pos, self.yaw) = (pos, yaw);
            self.locks = FootLocks::default();
            self.support_drop = 0.0;
            self.braking = Braking::default();
            self.sim.yaw = yaw;
            self.sim.yaw_vel = 0.0;
            self.sideways = 0;
        } else {
            self.braking.observe(self.sim.vel, velocity, self.db.fps);
            // A partial release of the brake is common. Retain some of
            // the coast forecast instead of assuming full deceleration.
            self.braking.decel *= 0.8;
        }
        // Going another way than facing without turning towards it is moving
        // sideways or backing up, until it goes ahead again; else it is a turn.
        let moving = velocity.length() > 0.3;
        let off = wrap_pi(yaw_of_dir(velocity) - yaw).abs() > 0.45;
        let turning = wrap_pi(yaw - self.sim.yaw).abs() * self.db.fps > 1.5;
        if turning || (moving && !off) {
            self.sideways = 0;
        } else if moving {
            self.sideways += 1;
        }
        self.sim.acc = Vec3::ZERO;
        let rate = wrap_pi(yaw - self.sim.yaw) * self.db.fps;
        self.sim.yaw_vel += (rate - self.sim.yaw_vel) * 0.4;
        (self.sim.pos, self.sim.yaw, self.sim.vel) = (pos, yaw, velocity);
        let facing = if moving {
            self.sim.yaw_vel = 0.0;
            (self.sideways >= 2).then_some(yaw)
        } else if self.sim.yaw_vel.abs() > 0.3 {
            // Turning on the spot: it goes on a little.
            Some(yaw + (self.sim.yaw_vel * 0.3).clamp(-1.0, 1.0))
        } else {
            self.sim.yaw_vel = 0.0;
            Some(yaw)
        };
        // A slow pivot or sideways step can also overextend a planted leg.
        // Keep straight, steady walking under Reflex's existing curb response.
        let demand = if self.sideways >= 2 {
            1.0
        } else {
            (rate.abs() / 1.5).min(1.0)
        };
        self.advance(&Wish { velocity, facing }, out, demand);
    }

    /// Somebody who was carried by something else, such as crutches, is here now and stands or
    /// walks on from here: no steps are made up for the way.
    pub fn set_down(&mut self, pos: Vec3, yaw: f32) {
        (self.pos, self.yaw) = (pos, yaw);
        (self.sim.pos, self.sim.yaw, self.sim.yaw_vel) = (pos, yaw, 0.0);
        self.locks = FootLocks::default();
        self.support_drop = 0.0;
        self.sideways = 0;
    }

    /// Writes the interpolated pose at `self.cur + self.part` into `self.scratch`.
    fn between_into(&mut self) {
        let db = &*self.db;
        pose_vel_into(db, self.cur, &mut self.scratch);
        if self.part > 0.0 && db.frames[self.cur].runway > 0 {
            pose_vel_into(db, self.cur + 1, &mut self.next_scratch);
            for (a, b) in self.scratch.rot.iter_mut().zip(&self.next_scratch.rot) {
                *a = a.slerp(*b, self.part);
            }
            for (a, b) in self.scratch.ang.iter_mut().zip(&self.next_scratch.ang) {
                *a = a.lerp(*b, self.part);
            }
            self.scratch.hips = self.scratch.hips.lerp(self.next_scratch.hips, self.part);
            self.scratch.hips_vel = self.scratch.hips_vel.lerp(self.next_scratch.hips_vel, self.part);
        }
        if self.pace != 1.0 {
            self.scratch.ang.iter_mut().for_each(|a| *a *= self.pace);
            self.scratch.hips_vel *= self.pace;
        }
    }

    fn advance(&mut self, wish: &Wish, out: &mut Output, demand: f32) {
        let dt = 1.0 / self.db.fps;
        // Play on.
        let mut forced = false;
        let mut goes = self.pace.clamp(0.1, 3.0);
        while goes > 1e-4 {
            // Root motion of the frame being left.
            let f = &self.db.frames[self.cur];
            let by = goes.min(1.0 - self.part);
            self.pos += yaw_quat(self.yaw) * f.step_pos * by;
            self.yaw = wrap_pi(self.yaw + f.step_yaw * by);
            goes -= by;
            self.part += by;
            if self.part < 1.0 - 1e-4 {
                continue;
            }
            self.part = 0.0;
            if f.runway == 0 {
                forced = true;
                break;
            }
            self.cur += 1;
            forced = self.db.frames[self.cur].runway == 0;
        }
        let banned = !self.allowed.get(self.db.frames[self.cur].clip).copied().unwrap_or(true);
        forced |= banned || self.db.frames[self.cur].runway == 0;
        self.since_search += 1;
        if forced || self.since_search >= self.search_every {
            self.since_search = 0;
            let q = self.query(wish);
            let allow_sideways = (wish.facing.is_some() && wish.velocity.length() > 0.3)
                || self.db.is_sideways(self.db.frames[self.cur].clip);
            let t0 = std::time::Instant::now();
            let (best, cost) = if self.allowed.is_empty() {
                if let Some(idx) = &self.index {
                    use crate::flow_engine::{FeatureIndex, SearchQuery};
                    let hit = idx.search(&SearchQuery {
                        features: q,
                        allowed_groups: u64::MAX,
                        allow_sideways,
                        max_cost: f32::INFINITY,
                    });
                    if hit.frame < self.db.frames.len() && hit.cost.is_finite() {
                        (hit.frame, hit.cost)
                    } else {
                        self.db.search(&q, &self.allowed, allow_sideways)
                    }
                } else {
                    self.db.search(&q, &self.allowed, allow_sideways)
                }
            } else {
                self.db.search(&q, &self.allowed, allow_sideways)
            };
            self.last_search_us = t0.elapsed().as_secs_f64() * 1e6;
            let cur_cost = if forced { f32::INFINITY } else { self.db.cost(self.cur, &q) };
            let near = self.db.frames[best].clip == self.db.frames[self.cur].clip
                && self.db.frames[best].index.abs_diff(self.db.frames[self.cur].index) <= 3;
            if forced || (!near && cost + self.stay < cur_cost) {
                pose_vel_into(&self.db, best, &mut self.next_scratch);
                self.inert.transition(&self.shown, &self.next_scratch);
                (self.cur, self.part) = (best, 0.0);
                self.transitions += 1;
            }
        }
        // Pull the character toward the simulation (bounded lag).
        // Only a stepping body catches up; one that stands stays where it
        // stands, or its feet would creep.
        let cur_fr = &self.db.frames[self.cur];
        let stepping = (cur_fr.step_pos.length() / dt / 0.5 + cur_fr.step_yaw.abs() / dt).min(1.0);
        let k = (1.0 - (-dt * std::f32::consts::LN_2 / self.sync_halflife).exp()) * stepping;
        self.pos = self.pos.lerp(self.sim.pos, k);
        let lag = self.sim.pos - self.pos;
        if lag.length() > self.sync_max {
            self.pos = self.sim.pos - lag.normalize() * self.sync_max;
        }
        self.yaw = wrap_pi(self.yaw + wrap_pi(self.sim.yaw - self.yaw) * k);
        // Zero-alloc pose evaluation into reusable scratch buffers.
        self.between_into();
        self.inert.apply(&mut self.scratch, dt);
        self.shown.rot.clone_from(&self.scratch.rot);
        self.shown.ang.clone_from(&self.scratch.ang);
        self.shown.hips = self.scratch.hips;
        self.shown.hips_vel = self.scratch.hips_vel;
        place(&self.db, &self.scratch, self.pos, self.yaw, out);
        let fr = &self.db.frames[self.cur];
        out.contact = fr.contact;
        // A straight leg cannot reach a planted ankle by rotating farther.
        // Yield only the missing height and rise more slowly after release.
        // The game trajectory and animated pose remain the two inputs.
        // At walking speeds Reflex already places the body at curbs. Ramp
        // assistance in from the walk/run boundary to the first jog speed.
        let running = ((self.sim.vel.with_y(0.0).length() - 1.95) / (2.5 - 1.95)).clamp(0.0, 1.0);
        let drop = self.locks.support_drop(&self.db.skeleton, self.db.rig.legs, fr.contact, &out.globals)
            .min(self.max_support_drop.max(0.0) * running.max(demand));
        self.support_drop += (drop - self.support_drop).clamp(-0.35 * dt, 0.9 * dt);
        if self.support_drop > 0.0 {
            out.root.y -= self.support_drop;
            for p in &mut out.globals.pos {
                p.y -= self.support_drop;
            }
        }
        self.locks.solve(&self.db.skeleton, self.db.rig.legs, fr.contact, &mut out.rot, out.root, &mut out.globals, dt);
        for (c, f) in out.contact.iter_mut().zip(&self.locks.feet) {
            *c &= !f.wait_lift;
        }
        out.sim_pos = self.sim.pos;
        out.sim_yaw = self.sim.yaw;
        out.clip.clone_from(&self.db.names[fr.clip]);
        out.frame = fr.index;
    }
}

/// A looping clip segment (start..end frames, global db indices).
#[derive(Clone, Copy, Debug)]
struct LoopSeg {
    start: usize,
    len: usize,
    speed: f32,
}

fn find_loop(db: &Database, clip: usize) -> LoopSeg {
    let s = db.clip_start[clip];
    let e = db.clip_start.get(clip + 1).copied().unwrap_or(db.frames.len());
    let n = e.saturating_sub(s);
    if n <= 3 {
        return LoopSeg { start: s, len: n.max(1), speed: 0.0 };
    }
    // Start where the clip moves fastest (the steady part of a gait), or a
    // third in for clips that stand still.
    let spd = |i: usize| (i..(i + 15).min(e - 1)).map(|k| db.frames[k].step_pos.length()).sum::<f32>();
    let lo = s + n / 5;
    let hi = (e - 1).saturating_sub(45).max(lo + 1);
    let fastest = (lo..hi).max_by(|x, y| spd(*x).total_cmp(&spd(*y))).unwrap_or(lo);
    let a = if spd(fastest) > 0.05 { fastest } else { s + n / 3 };
    let mut best = ((a + 30).min(e - 1), f32::INFINITY);
    for b in a + 18..(a + 60).min(e - 2) {
        let c: f32 = (0..15).map(|d| (db.features[a][d] - db.features[b][d]).powi(2)).sum();
        if c < best.1 {
            best = (b, c);
        }
    }
    let len = best.0.saturating_sub(a).max(1);
    let dist: f32 = (a..best.0).map(|i| db.frames[i].step_pos.length()).sum();
    LoopSeg { start: a, len, speed: dist / (len as f32 / db.fps) }
}

/// The "before": idle / walk / jog loops picked by speed, cross-faded over
/// 0.25 s, played faster or slower to match speed; the game moves and turns
/// the body directly. This is how a hand-made cycle or a simple state
/// machine drives a character.
pub struct LoopBaseline<'a> {
    pub db: &'a Database,
    pub sim: Simulation,
    loops: [LoopSeg; 3],
    phase: [f32; 3],
    weight: [f32; 3],
    pub fade: f32,
}

impl<'a> LoopBaseline<'a> {
    pub fn new(db: &'a Database, idle: &str, walk: &str, jog: &str, pos: Vec3, yaw: f32) -> Self {
        let l = |n: &str| find_loop(db, db.clip_index(n).unwrap_or(0));
        let mut loops = [l(idle), l(walk), l(jog)];
        loops[0].speed = 0.0;
        Self { db, sim: Simulation::new(pos, yaw), loops, phase: [0.0; 3], weight: [1.0, 0.0, 0.0], fade: 0.25 }
    }

    pub fn step(&mut self, wish: &Wish, out: &mut Output) {
        let db = self.db;
        let dt = 1.0 / db.fps;
        self.sim.step(wish, dt);
        let speed = Vec3::new(self.sim.vel.x, 0.0, self.sim.vel.z).length();
        let want = if speed < 0.2 { 0 } else if speed < (self.loops[1].speed + self.loops[2].speed) * 0.5 { 1 } else { 2 };
        for k in 0..3 {
            let goal = if k == want { 1.0 } else { 0.0 };
            let r = dt / self.fade;
            self.weight[k] = if goal > self.weight[k] { (self.weight[k] + r).min(goal) } else { (self.weight[k] - r).max(goal) };
            let rate = if k == 0 { 1.0 } else { (speed / self.loops[k].speed.max(0.1)).clamp(0.5, 1.6) };
            let len = self.loops[k].len.max(1) as f32;
            self.phase[k] = (self.phase[k] + rate) % len;
        }
        let total: f32 = self.weight.iter().sum();
        let mut pose: Option<PoseVel> = None;
        let mut acc = 0.0;
        let mut contact = [false; 2];
        let mut top = (self.loops[0].start, -1.0f32);
        if total > 0.0 && total.is_finite() {
            for k in 0..3 {
                let w = self.weight[k] / total;
                if w <= 0.0 {
                    continue;
                }
                let i = (self.loops[k].start + self.phase[k] as usize).min(db.frames.len() - 1);
                let p = pose_vel(db, i);
                if w > top.1 {
                    top = (i, w);
                    contact = db.frames[i].contact;
                }
                acc += w;
                match &mut pose {
                    None => pose = Some(p),
                    Some(q) => {
                        let t = w / acc;
                        for (a, b) in q.rot.iter_mut().zip(&p.rot) {
                            *a = a.slerp(*b, t);
                        }
                        q.hips = q.hips.lerp(p.hips, t);
                    }
                }
            }
        }
        let pose = pose.unwrap_or_else(|| pose_vel(db, self.loops[0].start));
        place(db, &pose, self.sim.pos, self.sim.yaw, out);
        out.contact = contact;
        out.sim_pos = self.sim.pos;
        out.sim_yaw = self.sim.yaw;
        let fr = &db.frames[top.0];
        out.clip.clone_from(&db.names[fr.clip]);
        out.frame = fr.index;
    }
}

#[cfg(test)]
mod temporal {
    use super::*;
    use crate::{metrics::Recorder, own};

    #[test]
    fn sustained_braking_limits_travel_without_reversing() {
        for fps in [30.0, 60.0, 120.0] {
            let mut brake = Braking::default();
            let v = |k: f32| Vec3::Z * (1.0 + k * 6.0 / fps);
            brake.observe(v(2.0), v(1.0), fps);
            assert_eq!(brake.correction(v(1.0), 1.0), Vec3::ZERO);
            brake.observe(v(1.0), v(0.0), fps);
            for h in FUTURE_S {
                let travel = v(0.0) * h - brake.correction(v(0.0), h);
                assert!((travel.z - 1.0 / 12.0).abs() < 1e-5);
            }
            brake.observe(v(0.0), -v(0.0), fps);
            assert_eq!(brake.correction(-v(0.0), 1.0), Vec3::ZERO);
        }
    }

    #[test]
    fn resume_keeps_the_recovered_position_after_a_fall() {
        let style = own::Style::default();
        let db = Arc::new(Database::build(
            own::skeleton(),
            &[("stand".into(), own::stand(&style))],
            crate::database::Weights::default(),
        ));
        let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
        m.sim.acc = Vec3::Z * 4.0;
        m.sim.yaw_vel = 6.0;
        let mut out = Output::default();
        place(&db, &m.shown, Vec3::X * 4.0, 1.0, &mut out);
        let landed = out.root;
        m.resume("stand", &out.globals, &out.globals, 0, Vec3::ZERO);
        m.step(&Wish::default(), &mut out);
        assert!(landed.distance(out.root) < 0.02);
        assert!(wrap_pi(out.yaw - out.sim_yaw).abs() < 0.01);
        assert_eq!(m.sim.vel, Vec3::ZERO);
    }

    #[test]
    fn external_braking_replay() {
        let db = Arc::new(own::database(&own::Style::default()));
        #[derive(Debug)]
        struct Replay {
            stop_cm: f32,
            report: crate::metrics::Report,
            transitions: usize,
            accel: f32,
            drift: f32,
            slips: usize,
            peak: f32,
        }
        let replay = |predict: bool, support: bool, speeds: [f32; 3], frames: usize, path: &str| {
            let mut m = Matcher::new(db.clone(), "stand", Vec3::ZERO, 0.0);
            if !support { m.max_support_drop = 0.0; }
            let mut o = Output::default();
            let mut rec = Recorder::default();
            let mut at = Vec3::ZERO;
            let mut lag = 0.0;
            let mut drift = 0.0;
            let mut slips = 0;
            let mut peak = 0.0_f32;
            for (lap, speed) in speeds.into_iter().enumerate() {
                for frame in 0..120 {
                    let braking = (75.0 - frame as f32) / frames as f32;
                    let v = speed * (frame as f32 / 15.0).min(1.0).min(braking.max(0.0));
                    let (vel, yaw) = match path {
                        "straight" => (Vec3::Z * v, 0.0),
                        "arc" => {
                            let yaw = (lap * 75 + frame.min(75)) as f32 * 1.4 / db.fps;
                            (yaw_quat(yaw) * Vec3::Z * v, yaw)
                        }
                        "side" => (Vec3::X * v, 0.0),
                        "reverse" => (Vec3::Z * v * ((37.5 - frame as f32) / 6.0).clamp(-1.0, 1.0), 0.0),
                        "vary" => (Vec3::Z * v * (0.7 + 0.3 * (frame as f32 * 0.19).sin()), 0.0),
                        _ => unreachable!(),
                    };
                    at += vel / db.fps;
                    if !predict {
                        m.braking = Braking::default();
                    }
                    let before = m.locks.feet;
                    m.follow(at, yaw, vel, &mut o);
                    for (a, b) in before.into_iter().zip(m.locks.feet) {
                        if a.locked && b.locked {
                            // A heel-to-toe roll legitimately moves the ankle over a
                            // fixed sole. Count only movement relative to that target.
                            let err = (b.shown - a.shown) - (b.lock_pos - a.lock_pos);
                            let slide = err.with_y(0.0).length();
                            drift += slide;
                            slips += usize::from(slide > 0.01);
                            peak = peak.max(slide);
                        }
                    }
                    if frame >= 75 {
                        lag += (o.pos - at).length();
                    }
                    rec.push(&o, db.rig.legs);
                }
            }
            Replay {
                stop_cm: lag * 100.0 / 135.0,
                report: rec.report(db.fps),
                transitions: m.transitions,
                accel: rec.angular_acceleration_p99(db.fps),
                drift, slips, peak,
            }
        };
        for (speeds, frames) in [
            ([1.45, 3.7, 5.2], 15),
            ([1.1, 2.9, 4.4], 9),
            ([1.8, 3.2, 5.8], 24),
        ] {
            let baseline = replay(false, false, speeds, frames, "straight");
            let fitted = replay(true, false, speeds, frames, "straight");
            let supported = replay(true, true, speeds, frames, "straight");
            eprintln!("{frames} frames\nconstant {baseline:?}\nfitted {fitted:?}\nsupported {supported:?}");
            assert!(supported.stop_cm < baseline.stop_cm);
            assert!(supported.transitions <= baseline.transitions);
            assert!(supported.accel < baseline.accel);
            assert!(supported.drift < baseline.drift);
            assert_eq!(supported.slips, 0);
            assert!(supported.peak <= fitted.peak + 0.0001);
            if frames == 15 {
                assert!(supported.report.skate_cm_per_s < fitted.report.skate_cm_per_s);
                assert!(supported.report.skate_frames_pct < baseline.report.skate_frames_pct);
            }
        }

        for path in ["arc", "side", "reverse", "vary"] {
            let speeds = [1.5, 3.6, 5.1];
            let baseline = replay(false, false, speeds, 15, path);
            let fitted = replay(true, false, speeds, 15, path);
            let supported = replay(true, true, speeds, 15, path);
            eprintln!("{path}:\nconstant {baseline:?}\nfitted {fitted:?}\nsupported {supported:?}");
            assert!(supported.stop_cm < baseline.stop_cm);
            assert!(supported.report.lag_cm < baseline.report.lag_cm);
            assert_eq!(supported.slips, 0);
            assert!(supported.peak < 0.01);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::own::{self, Style};

    #[test]
    fn loop_baseline_handles_zero_weights_without_nan() {
        let db = own::database(&Style::default());
        let mut base = LoopBaseline::new(&db, "stand", "walk", "jog", Vec3::ZERO, 0.0);
        base.weight = [0.0; 3];
        let mut out = Output::default();
        base.fade = f32::INFINITY;
        base.step(&Wish::default(), &mut out);
        assert!(out.root.is_finite());
        assert!(out.rot.iter().all(|q| q.is_finite()));
    }

    #[test]
    fn matcher_with_index_drives_steady_steps_without_nan() {
        let db = Arc::new(own::database(&Style::default()));
        let idx = Arc::new(
            db.try_build_index()
                .unwrap_or_else(|_| db.build_index_grouped(|_| 1u64)),
        );
        let mut m = Matcher::new(db, "walk", Vec3::ZERO, 0.0).with_index(idx);
        let mut out = Output::default();
        for _ in 0..30 {
            m.step(&Wish { velocity: Vec3::Z * 1.4, facing: None }, &mut out);
            assert!(out.root.is_finite());
            assert!(out.rot.iter().all(|q| q.is_finite()));
        }
    }
}
