//! Extra on-foot moves that close the gaps against Hyper and Voyager:
//!
//! - **Dodge roll** (Hyper `A_Mover_DodgeRoll`, `motion/roll.json`): X on the
//!   ground, about 3.17 m over 0.8667 s, camera-relative stick above 0.1 else
//!   facing, direction still steerable for the first 0.1 s, stops on an
//!   obstacle, a vaultable ledge ahead takes priority (shared key with vault).
//! - **Falling ledge catch** (Hyper `motion/catch.json`: reach 0.75, lift 0.5,
//!   half-height 0.86): hold jump while descending next to a ledge whose top
//!   the hands can reach, and the hero catches it and mantles up.
//! - **Ledge hang** (Jem/Tekkaman three.js game, `abilities/ledge.js`): a
//!   high edge is caught at full arm's length; shimmy along it, jump or push
//!   in to pull up, crouch or pull away to drop. Low edges mantle in one move.
//! - **Landing roll** (Voyager `FpParkourController::resolve_landing`,
//!   foreplay-fps/src/fp_parkour.rs: 8.5 m/s threshold, 0.28 s crouch buffer,
//!   0.48 s roll): tap crouch just before a big impact to roll it off with no
//!   damage and keep running speed.
//! - **Wall run + wall kick** (Voyager `step_wallrun`: 5.2 m/s entry, 0.75 m
//!   detect, 1.45 s, 0.28 gravity, 2.2 m/s entry lift, kick 6.5 out / 7.2 up /
//!   +0.55 flow, 0.35 s same-wall cooldown).
//! - **Coil tuck** (Voyager `CoilJump`: +0.35 m foot clearance): hold crouch in
//!   the air to pull the legs up over an edge.
//! - **Crouch headroom** (Hyper `motion/traversal.json` crouch height 1.2): you
//!   stay crouched (and a slide can't end standing) under a low ceiling.

use super::{Avatar, AvatarEvent, AvatarInput, Pressed};
use crate::math::xz;
use crate::{AvatarMode, WorldQuery};
use bevy_math::{Vec2, Vec3};

/// Hyper dodge roll: distance and clip length (roll.json, A_Mover_DodgeRoll).
pub(crate) const DODGE_DISTANCE: f32 = 3.17;
pub(crate) const DODGE_TIME: f32 = 0.8667;
/// Hyper: input is read for this long before the roll direction locks.
const DODGE_STEER_TIME: f32 = 0.1;
/// Hyper: stick deflection below this rolls along the facing.
const DODGE_INPUT_MIN: f32 = 0.1;

/// Hyper falling ledge catch (catch.json).
const CATCH_REACH: f32 = 0.75;
const CATCH_LIFT: f32 = 0.5;
const CATCH_HALF: f32 = 0.86;

/// Ledge hang (Jem/Tekkaman `ledge.js`): edges higher than this above the
/// feet are hung from; hands-to-feet drop while hanging; shimmy speed.
const HANG_MIN: f32 = 1.45;
const HANG_DROP: f32 = 2.05;
const HANG_SHIMMY: f32 = 1.2;
const HANG_STAMINA: f32 = 0.03;

/// Voyager landing roll.
pub(crate) const ROLL_IMPACT: f32 = 8.5;
pub(crate) const ROLL_WINDOW: f32 = 0.28;
pub(crate) const LANDING_ROLL_TIME: f32 = 0.48;

/// Voyager wall run.
const WALLRUN_MIN_SPEED: f32 = 5.2;
const WALLRUN_DETECT: f32 = 0.4;
const WALLRUN_TIME: f32 = 1.45;
const WALLRUN_GRAVITY: f32 = 0.28;
const WALLRUN_ENTRY_UP: f32 = 2.2;
const WALLRUN_MAX_SPEED: f32 = 9.8;
const WALLKICK_AWAY: f32 = 6.5;
const WALLKICK_UP: f32 = 7.2;
const WALLKICK_FLOW: f32 = 0.55;
const SAME_WALL_COOLDOWN: f32 = 0.35;

/// Voyager coil jump: extra foot clearance with the legs tucked.
pub(crate) const COIL_CLEARANCE: f32 = 0.35;

/// Hyper crouch capsule height (traversal.json).
pub(crate) const CROUCH_HEIGHT: f32 = 1.2;

impl Avatar {
    /// Room to stand up here (nothing solid between crouch height and the head).
    pub(crate) fn headroom(&self, world: &dyn WorldQuery) -> bool {
        let h = self.tuning.height;
        let r = self.tuning.radius * 0.9;
        let points_free = [CROUCH_HEIGHT + 0.05, 0.5 * (CROUCH_HEIGHT + h), h - 0.02]
            .iter()
            .all(|&y| !Self::solid_at(world, self.pos + Vec3::Y * y));
        points_free && !world.blocked_span(self.pos + Vec3::Y * CROUCH_HEIGHT, r, h - CROUCH_HEIGHT)
    }

    /// X on the ground: Hyper dodge roll (or a vault if a low ledge is ahead).
    pub(crate) fn try_dodge(&mut self, inp: &AvatarInput, world: &dyn WorldQuery) -> bool {
        let dir = if inp.mv.length() > DODGE_INPUT_MIN {
            inp.mv.normalize()
        } else {
            self.fwd2()
        };
        // a vaultable ledge on the same key wins (Hyper: vault has priority)
        if let Some(top) = self.ledge_ahead(world, dir, 0.45)
            && top - self.pos.y < 1.15
        {
            let r = self.tuning.radius;
            let to = Vec3::new(
                self.pos.x + dir.x * (r + 0.6),
                top,
                self.pos.z + dir.y * (r + 0.6),
            );
            self.turn_towards(dir, 100.0, 1.0);
            let hs = xz(self.vel).length();
            self.start_mantle(to, 0.32, hs.max(2.5));
            self.emit(AvatarEvent::Vaulted);
            return true;
        }
        self.start_roll(dir, DODGE_DISTANCE / DODGE_TIME, DODGE_TIME, true);
        self.emit(AvatarEvent::DodgeRoll);
        true
    }

    pub(crate) fn start_roll(&mut self, dir: Vec2, speed: f32, dur: f32, steerable: bool) {
        self.roll_dir = dir;
        self.roll_speed = speed;
        self.roll_time = dur;
        self.roll_steer = if steerable { DODGE_STEER_TIME } else { 0.0 };
        self.vel = Vec3::new(dir.x * speed, 0.0, dir.y * speed);
        self.grounded = true;
        self.turn_towards(dir, 100.0, 1.0);
        self.set_mode(AvatarMode::Roll);
    }

    /// One tick of a dodge or landing roll.
    pub(crate) fn step_roll(&mut self, inp: &AvatarInput, world: &dyn WorldQuery, t: f32, dt: f32) {
        if self.try_enter_water(world, t) {
            return;
        }
        if self.mode_time <= self.roll_steer && inp.mv.length() > DODGE_INPUT_MIN {
            self.roll_dir = inp.mv.normalize();
            self.turn_towards(self.roll_dir, 100.0, 1.0);
        }
        // fast out, soft end: hold speed, ease off over the last 30 %
        let u = (self.mode_time / self.roll_time.max(1e-3)).clamp(0.0, 1.0);
        let ease = if u < 0.7 {
            1.0
        } else {
            1.0 - (u - 0.7) / 0.3 * 0.6
        };
        // keep the mean speed so the roll covers its full distance
        let sp = self.roll_speed * ease * 1.0 / 0.91;
        let want = self.roll_dir * sp;
        self.vel.x = want.x;
        self.vel.z = want.y;
        let before = xz(self.pos);
        let _ = self.move_xz(world, want * dt, self.tuning.step);
        let moved = (xz(self.pos) - before).dot(self.roll_dir);
        let blocked = moved < 0.4 * sp * dt;
        self.turn_towards(self.roll_dir, 20.0, dt);
        // ground follow / roll off a ledge
        let floor = world.ground_below(self.pos + Vec3::Y * self.tuning.step);
        if self.pos.y - floor <= 0.35 {
            self.pos.y = floor;
            self.vel.y = 0.0;
        } else {
            self.grounded = false;
            self.peak_y = self.pos.y;
            self.set_mode(AvatarMode::Air);
            return;
        }
        self.stamina = (self.stamina + 0.35 * dt).min(1.0);
        if blocked || u >= 1.0 {
            if blocked {
                self.vel.x = 0.0;
                self.vel.z = 0.0;
            }
            let stand = self.headroom(world);
            self.set_mode(if inp.crouch || !stand {
                AvatarMode::Crouch
            } else {
                AvatarMode::Walk
            });
        }
    }

    /// Hyper falling ledge catch while holding jump on the way down.
    pub(crate) fn try_ledge_catch(&mut self, inp: &AvatarInput, world: &dyn WorldQuery) -> bool {
        if !inp.jump || self.vel.y > 0.0 {
            return false;
        }
        let dir = inp.mv.try_normalize().unwrap_or(self.fwd2());
        let tu = self.tuning;
        for reach in [tu.radius + 0.2, tu.radius + 0.45, CATCH_REACH + 0.05] {
            let p = xz(self.pos) + dir * reach;
            let hands = self.pos.y + tu.height + CATCH_LIFT;
            let top = world.ground_below(Vec3::new(p.x, hands, p.y));
            if top <= self.pos.y + CATCH_HALF || top > hands - 0.02 {
                continue;
            }
            // a real edge: solid just under the top, open air above it
            if !Self::solid_at(world, Vec3::new(p.x, top - 0.15, p.y)) {
                continue;
            }
            let to = Vec3::new(p.x + dir.x * 0.35, top, p.y + dir.y * 0.35);
            if Self::solid_at(world, to + Vec3::Y * 0.1)
                || world.blocked(to + Vec3::Y * 1.0, tu.radius * 0.8)
            {
                continue;
            }
            self.turn_towards(dir, 100.0, 1.0);
            self.emit(AvatarEvent::LedgeCatch);
            if top - self.pos.y > HANG_MIN && inp.mv.dot(dir) <= 0.5 {
                // high edge and not pushing in: hang from it
                self.wall_n = -dir;
                self.hang_top = top;
                self.vel = Vec3::ZERO;
                self.pos.y = top - HANG_DROP;
                self.grounded = false;
                self.set_mode(AvatarMode::Hang);
                return true;
            }
            let dur = 0.35 + 0.18 * (top - self.pos.y);
            self.start_mantle(to, dur, 1.5);
            return true;
        }
        false
    }

    /// The ledge top in front of the hands at the current spot, if it is still
    /// there and level with the one we hang from.
    fn hang_edge(&self, world: &dyn WorldQuery) -> Option<f32> {
        let into = -self.wall_n;
        let p = xz(self.pos) + into * (self.tuning.radius + 0.35);
        let top = world.ground_below(Vec3::new(p.x, self.hang_top + 0.35, p.y));
        let solid = Self::solid_at(world, Vec3::new(p.x, top - 0.15, p.y));
        ((top - self.hang_top).abs() < 0.3 && solid).then_some(top)
    }

    /// One tick hanging from a ledge.
    pub(crate) fn step_hang(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        dt: f32,
    ) {
        let into = -self.wall_n;
        let tangent = Vec2::new(-into.y, into.x);
        let push_in = inp.mv.dot(into);
        if pr.crouch || push_in < -0.6 || self.stamina <= 0.0 {
            self.vel = Vec3::new(self.wall_n.x, 0.0, self.wall_n.y) * 0.8;
            self.air_jumps = 0;
            self.set_mode(AvatarMode::Air);
            return;
        }
        if pr.jump || (push_in > 0.6 && self.mode_time > 0.25) {
            let p = xz(self.pos) + into * (self.tuning.radius + 0.55);
            let to = Vec3::new(p.x, self.hang_top, p.y);
            if !world.blocked(to + Vec3::Y * 0.1, self.tuning.radius * 0.8) {
                self.start_mantle(to, 0.55, 1.5);
                self.emit(AvatarEvent::LedgeMantle);
                // the on-foot step runs the mantle (and the climb pose fits it)
                self.set_mode(AvatarMode::Climb);
                return;
            }
        }
        self.stamina = (self.stamina - HANG_STAMINA * dt).max(0.0);
        let side = inp.mv.dot(tangent);
        self.vel = Vec3::ZERO;
        if side.abs() > 0.2 {
            let before = self.pos;
            let step = tangent * side.signum() * HANG_SHIMMY * dt;
            let _ = self.move_xz(world, step, 0.0);
            match self.hang_edge(world) {
                Some(top) => {
                    self.hang_top = top;
                    let d = (self.pos - before) / dt.max(1e-4);
                    self.vel = Vec3::new(d.x, 0.0, d.z);
                }
                None => self.pos = before,
            }
        }
        if self.hang_edge(world).is_none() {
            self.set_mode(AvatarMode::Air);
            return;
        }
        self.pos.y = self.hang_top - HANG_DROP;
        self.yaw = into.x.atan2(into.y);
        let push = world.push_out(self.pos + Vec3::Y * 0.9, self.tuning.radius);
        self.pos.x += push.x;
        self.pos.z += push.y;
    }

    /// Voyager: attach to a wall beside you at running speed.
    pub(crate) fn try_wallrun(&mut self, world: &dyn WorldQuery) -> bool {
        let hv = xz(self.vel);
        let hs = hv.length();
        if hs < WALLRUN_MIN_SPEED || self.vel.y < -6.0 || self.agl(world) < 0.35 {
            return false;
        }
        let d = hv / hs;
        let right = Vec2::new(d.y, -d.x);
        for side in [right, -right] {
            let p = xz(self.pos) + side * (self.tuning.radius + WALLRUN_DETECT);
            let hit = |y: f32| Self::solid_at(world, Vec3::new(p.x, self.pos.y + y, p.y));
            if !(hit(0.9) && hit(1.5)) {
                continue;
            }
            let n = -side;
            if self.wall_cooldown > 0.0 && n.dot(self.last_wall_n) > 0.9 {
                continue;
            }
            let tangent = Vec2::new(-n.y, n.x);
            let tangent = if tangent.dot(d) < 0.0 {
                -tangent
            } else {
                tangent
            };
            let sp = hs.clamp(WALLRUN_MIN_SPEED, WALLRUN_MAX_SPEED);
            self.wall_n = n;
            self.vel = Vec3::new(
                tangent.x * sp,
                self.vel.y.max(WALLRUN_ENTRY_UP),
                tangent.y * sp,
            );
            self.emit(AvatarEvent::WallRunStart);
            self.set_mode(AvatarMode::WallRun);
            return true;
        }
        false
    }

    /// One tick of a wall run.
    pub(crate) fn step_wallrun(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        dt: f32,
    ) {
        let n = self.wall_n;
        let hv = xz(self.vel);
        let tangent = {
            let t = Vec2::new(-n.y, n.x);
            if t.dot(hv) < 0.0 { -t } else { t }
        };
        let p = xz(self.pos) - n * (self.tuning.radius + WALLRUN_DETECT + 0.1);
        let wall = Self::solid_at(world, Vec3::new(p.x, self.pos.y + 1.0, p.y));
        if pr.jump {
            let fwd = (hv.length() + WALLKICK_FLOW).clamp(6.0, WALLRUN_MAX_SPEED);
            let h = tangent * fwd + n * WALLKICK_AWAY;
            self.vel = Vec3::new(h.x, WALLKICK_UP, h.y);
            self.last_wall_n = n;
            self.wall_cooldown = SAME_WALL_COOLDOWN;
            self.air_jumps = 1;
            self.peak_y = self.pos.y;
            self.turn_towards(h, 100.0, 1.0);
            self.emit(AvatarEvent::WallKick);
            self.set_mode(AvatarMode::Air);
            return;
        }
        if !wall || pr.crouch || self.mode_time >= WALLRUN_TIME {
            self.last_wall_n = n;
            self.wall_cooldown = SAME_WALL_COOLDOWN;
            self.vel.x += n.x * 1.0;
            self.vel.z += n.y * 1.0;
            self.set_mode(AvatarMode::Air);
            return;
        }
        // light gravity, speed along the wall held, gentle forward steer
        self.vel.y -= self.tuning.gravity * WALLRUN_GRAVITY * dt;
        let sp = (hv.length() + inp.mv.dot(tangent).max(0.0) * 0.5 * dt)
            .clamp(WALLRUN_MIN_SPEED * 0.8, WALLRUN_MAX_SPEED);
        let v = tangent * sp;
        self.vel.x = v.x;
        self.vel.z = v.y;
        self.turn_towards(tangent, 20.0, dt);
        let _ = self.move_xz(world, v * dt, 0.12);
        let floor = world.ground_below(self.pos + Vec3::Y * 0.12);
        self.pos.y += self.vel.y * dt;
        if self.pos.y <= floor && self.vel.y <= 0.0 {
            self.land(floor);
        }
        let side = Vec2::new(-n.x, -n.y);
        let right = Vec2::new(self.fwd2().y, -self.fwd2().x);
        self.lean = Vec2::new(0.35 * side.dot(right).signum(), 0.05);
    }
}
