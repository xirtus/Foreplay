//! Jetpack: a backpack thruster that works from any on-foot or airborne mode.
//!
//! Feel model (our own, tuned for a 1.82 m hero at 120 Hz):
//! - Press the jetpack button to light it; press again to cut it.
//! - With no input it hovers: thrust holds height and damps the climb rate,
//!   so the hero hangs in the air like a helicopter in hover.
//! - Jump held = full thrust (net climb about 1.1 g), crouch held = throttle
//!   down to sink, the move stick tilts the pack for horizontal thrust and
//!   sprint is the boost.
//! - Fuel drains with throttle and refills on the ground. When it runs dry the
//!   pack splutters out and the hero falls (open the wingsuit from there).
//! - Touching down is a normal landing; landing hard is a hard landing.
//!
//! Quadratic air drag caps cruise near 16 m/s (27 m/s boosting), so the pack
//! is for getting around a level fast, not for outrunning the wingsuit.

use super::{Avatar, AvatarEvent, AvatarInput, Pressed};
use crate::math::{G, approach_exp, flat, xz};
use crate::{AvatarMode, WorldQuery};
use bevy_math::{Vec2, Vec3};

/// Jetpack feel numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JetpackTuning {
    /// Upward acceleration at full thrust, before gravity (m/s²).
    pub max_lift: f32,
    /// Horizontal thrust acceleration (m/s²).
    pub strafe: f32,
    /// Boost multiplier on horizontal thrust (sprint held).
    pub boost: f32,
    /// Quadratic drag coefficient per metre (a = k·v²).
    pub drag: f32,
    /// Seconds of fuel at full thrust (Hyper `AC_Jetpack` Thruster_Time_Max = 15 s).
    pub burn_time: f32,
    /// Seconds to refill from empty while standing on the ground.
    pub refill_time: f32,
    /// Fuel needed to light the pack.
    pub min_light: f32,
}

impl Default for JetpackTuning {
    fn default() -> Self {
        Self {
            max_lift: 2.1 * G,
            strafe: 11.0,
            boost: 1.8,
            drag: 0.045,
            burn_time: 15.0,
            refill_time: 6.0,
            min_light: 0.12,
        }
    }
}

/// Live jetpack state on the avatar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jetpack {
    pub tuning: JetpackTuning,
    /// 0..1 fuel.
    pub fuel: f32,
    /// 0..1 throttle of the last tick (flame size for the renderer, audio).
    pub throttle: f32,
}

impl Default for Jetpack {
    fn default() -> Self {
        Self {
            tuning: JetpackTuning::default(),
            fuel: 1.0,
            throttle: 0.0,
        }
    }
}

impl Avatar {
    /// Modes the pack can be lit from.
    pub(crate) fn can_light_jetpack(&self) -> bool {
        matches!(
            self.mode,
            AvatarMode::Walk
                | AvatarMode::Sprint
                | AvatarMode::Crouch
                | AvatarMode::Slide
                | AvatarMode::Air
                | AvatarMode::Wingsuit
                | AvatarMode::Parachute
        ) && self.jetpack.fuel >= self.jetpack.tuning.min_light
    }

    /// Light the pack (called on a jetpack press from a mode that allows it).
    pub(crate) fn light_jetpack(&mut self) {
        self.mantle = None;
        if self.grounded {
            // lift-off hop so the pack clears the ground before it settles into hover
            self.vel.y = self.vel.y.max(3.5);
        }
        self.grounded = false;
        self.wing = super::Wing::default();
        self.set_mode(AvatarMode::Jetpack);
        self.emit(AvatarEvent::JetpackOn);
    }

    /// Refuel while not flying (call every tick outside the jetpack mode).
    pub(crate) fn refuel_jetpack(&mut self, dt: f32) {
        self.jetpack.throttle = 0.0;
        if self.grounded {
            let rate = 1.0 / self.jetpack.tuning.refill_time.max(0.1);
            self.jetpack.fuel = (self.jetpack.fuel + rate * dt).min(1.0);
        }
    }

    pub(crate) fn step_jetpack(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        dt: f32,
    ) {
        let jt = self.jetpack.tuning;
        if pr.jetpack {
            self.cut_jetpack(false);
            return;
        }
        // throttle: hover by default, full with jump, low with crouch
        let hover = G / jt.max_lift;
        let climb_damp = (-self.vel.y * 2.5 / jt.max_lift).clamp(-0.6, 0.6);
        let throttle = if inp.jump {
            1.0
        } else if inp.crouch {
            hover * 0.45
        } else {
            (hover + climb_damp).clamp(0.0, 1.0)
        };
        let mv = inp.mv;
        let push = mv.length().min(1.0) * if inp.sprint { jt.boost } else { 1.0 };
        self.jetpack.throttle =
            approach_exp(self.jetpack.throttle, throttle.max(push * 0.5), 14.0, dt);
        let burn = (throttle + 0.35 * push).min(1.6) / jt.burn_time.max(0.1);
        self.jetpack.fuel = (self.jetpack.fuel - burn * dt).max(0.0);
        if self.jetpack.fuel <= 0.0 {
            self.cut_jetpack(true);
            return;
        }

        let h = Vec3::new(mv.x, 0.0, mv.y) * jt.strafe * if inp.sprint { jt.boost } else { 1.0 };
        let sp = self.vel.length();
        let drag = if sp > 1e-3 {
            -self.vel * (jt.drag * sp)
        } else {
            Vec3::ZERO
        };
        let acc = Vec3::new(0.0, throttle * jt.max_lift - G, 0.0) + h + drag;
        self.vel += acc * dt;
        self.pos += self.vel * dt;

        // face where we fly, lean into the thrust (renderer reads `lean`)
        let hv = xz(self.vel);
        if hv.length() > 0.8 {
            self.turn_towards(hv, 4.0, dt);
        } else if mv.length_squared() > 0.01 {
            self.turn_towards(mv, 3.0, dt);
        }
        let f = self.fwd2();
        let right = Vec2::new(f.y, -f.x);
        let target = Vec2::new(mv.dot(right), mv.dot(f)) * 0.35;
        self.lean.x = approach_exp(self.lean.x, target.x, 6.0, dt);
        self.lean.y = approach_exp(self.lean.y, target.y, 6.0, dt);

        self.jetpack_contacts(world);
    }

    /// Engine off: back to a fall (the wingsuit can be opened from there).
    fn cut_jetpack(&mut self, flamed_out: bool) {
        self.jetpack.throttle = 0.0;
        self.emit(if flamed_out {
            AvatarEvent::JetpackEmpty
        } else {
            AvatarEvent::JetpackOff
        });
        self.set_mode(AvatarMode::Air);
        self.grounded = false;
        self.peak_y = self.pos.y;
    }

    fn jetpack_contacts(&mut self, world: &dyn WorldQuery) {
        let t = self.time;
        if world
            .water_at(self.pos + Vec3::Y * 0.5, t)
            .is_some_and(|w| w.height > self.pos.y + 0.6)
        {
            self.emit(AvatarEvent::Splash {
                speed: self.vel.length(),
            });
            self.vel *= 0.25;
            self.jetpack.throttle = 0.0;
            self.set_mode(AvatarMode::Swim);
            return;
        }
        let r = self.tuning.radius;
        if world.blocked(self.pos + Vec3::Y * 0.9, r) {
            let push = world.push_out(self.pos + Vec3::Y * 0.9, r);
            self.pos.x += push.x;
            self.pos.z += push.y;
            let n = push.normalize_or_zero();
            let into = Vec2::new(self.vel.x, self.vel.z).dot(n);
            if into < 0.0 {
                self.vel.x -= n.x * into;
                self.vel.z -= n.y * into;
            }
        }
        let floor = world.ground_below(self.pos + Vec3::Y * 0.3);
        if self.pos.y > floor {
            return;
        }
        if self.vel.y > 0.0 {
            // climbing out of a slope: stay on the surface, keep flying
            self.pos.y = floor;
            return;
        }
        let sink = (-self.vel.y).max(0.0);
        self.pos.y = floor;
        self.vel.y = 0.0;
        self.vel = flat(self.vel) * 0.6;
        self.grounded = true;
        self.jetpack.throttle = 0.0;
        if sink > 11.0 {
            self.emit(AvatarEvent::HardLanding { speed: sink });
            self.recover = 0.35;
        } else {
            self.emit(AvatarEvent::Landed { speed: sink });
        }
        self.set_mode(AvatarMode::Walk);
    }

    /// Jetpack fuel 0..1 and throttle 0..1 (HUD, flame, audio).
    #[must_use]
    pub fn jetpack_gauge(&self) -> (f32, f32) {
        (self.jetpack.fuel, self.jetpack.throttle)
    }
}
