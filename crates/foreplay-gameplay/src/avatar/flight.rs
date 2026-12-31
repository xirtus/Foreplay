//! Wingsuit and parachute.
//!
//! Mirrors `AerodynamicPolar` and `WingsuitAerialController::{step_wingsuit,
//! step_parachute}` (foreplay-fps/src/wingsuit_aerial.rs): thin-wing lift
//! slope with smooth post-stall decay, parabolic drag polar, angle of attack
//! commanded around the best-glide AoA, lift tilted with bank for coordinated
//! turns, and a ram-air canopy that relaxes towards its glide equilibrium with
//! a landing flare. Here the forces act on the real flight path (no velocity
//! re-targeting), so dive-to-climb zooms, stalls and glide ratio fall out of
//! the polar: parasitic drag 0.20 puts best L/D at 2.5:1.

use super::{Avatar, AvatarEvent, AvatarInput, Pressed};
use crate::math::{G, approach_exp, lerp, smoothstep, xz};
use crate::{AvatarMode, WorldQuery};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::PI;

const RHO: f32 = 1.225;
const PILOT_MASS: f32 = 80.0;
const WING_AREA: f32 = 2.25;
const MAX_ROLL: f32 = 0.9;
const CHUTE_MIN_AGL: f32 = 15.0;
const WINGSUIT_MIN_SPEED: f32 = 18.0;
const SAFE_SINK: f32 = 4.5;
const SAFE_SKID: f32 = 24.0;
/// Fastest touchdown (along the ground, m/s) still taken with a roll.
const ROLL_MAX_SKID: f32 = 13.0;
const ROLL_EXIT_SPEED: f32 = 6.0;
/// Seconds the landing roll takes (shoulder over hip, back on the feet).
pub const ROLL_TIME: f32 = 0.9;
const CHUTE_SINK: f32 = 4.8;
const CHUTE_FLARE_SINK: f32 = 1.25;
const CHUTE_CRUISE: f32 = 7.5;

/// Lift/drag polar of the suit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Polar {
    pub zero_lift_aoa: f32,
    pub lift_slope: f32,
    pub stall_aoa: f32,
    pub post_stall_decay: f32,
    pub cd0: f32,
    pub aspect_ratio: f32,
    pub oswald: f32,
    pub post_stall_cd: f32,
}

impl Default for Polar {
    fn default() -> Self {
        Self {
            zero_lift_aoa: -3.0_f32.to_radians(),
            lift_slope: 2.65,
            stall_aoa: 24.0_f32.to_radians(),
            post_stall_decay: 3.4,
            cd0: 0.20,
            aspect_ratio: 2.0,
            oswald: 0.80,
            post_stall_cd: 0.95,
        }
    }
}

impl Polar {
    #[must_use]
    pub fn cl(&self, a: f32) -> f32 {
        let e = a.clamp(-PI * 0.5, PI * 0.5) - self.zero_lift_aoa;
        let se = (self.stall_aoa - self.zero_lift_aoa).max(0.05);
        if e.abs() <= se {
            self.lift_slope * e
        } else {
            let peak = self.lift_slope * se;
            let x = e.abs() - se;
            let decay = (-self.post_stall_decay * x * x).exp();
            let sep = 0.85 * (2.0 * e.abs()).sin().max(0.0);
            e.signum() * (peak * decay + sep * (1.0 - decay))
        }
    }
    #[must_use]
    pub fn cd(&self, a: f32) -> f32 {
        let cl = self.cl(a);
        let induced = cl * cl / (PI * self.aspect_ratio * self.oswald);
        let e = (a - self.zero_lift_aoa).abs();
        let se = (self.stall_aoa - self.zero_lift_aoa).max(0.05);
        let ps = if e > se {
            self.post_stall_cd * (e - se).sin().powi(2)
        } else {
            0.0
        };
        (self.cd0 + induced + ps).max(0.02)
    }
    /// AoA of best glide (induced drag = parasitic drag).
    #[must_use]
    pub fn best_aoa(&self) -> f32 {
        let cl = (self.cd0 * PI * self.aspect_ratio * self.oswald).sqrt();
        (self.zero_lift_aoa + cl / self.lift_slope).clamp(self.zero_lift_aoa, self.stall_aoa)
    }
}

impl Avatar {
    pub(crate) fn open_wingsuit(&mut self) {
        let p = Polar::default();
        let sp = self.vel.length();
        let gamma = if sp > 1.0 && sp.is_finite() && self.vel.y.is_finite() {
            (self.vel.y / sp).clamp(-1.0, 1.0).asin()
        } else {
            -0.5
        };
        self.wing = super::Wing {
            deploy: 0.0,
            aoa: p.best_aoa(),
            roll: 0.0,
            pitch: gamma + p.best_aoa(),
            glide_ratio: 0.0,
            canopy: 0.0,
            flare: 0.0,
        };
        // Spreading the suit turns the fall into flight: like
        // `FernbankLocomotionExt::engage_wingsuit` the airspeed is clamped to a
        // flyable minimum and pointed along the facing, here on a shallow
        // dive path so the polar takes over smoothly.
        let f = self.fwd2();
        let speed = self.vel.length().clamp(WINGSUIT_MIN_SPEED, 40.0);
        let path = (-0.26f32).min(gamma.max(-0.9));
        let (sp, cp) = path.sin_cos();
        self.vel = Vec3::new(f.x * cp * speed, sp * speed, f.y * cp * speed);
        self.wing.pitch = path + p.best_aoa();
        self.emit(AvatarEvent::WingsuitOpen);
        self.set_mode(AvatarMode::Wingsuit);
    }

    fn open_parachute(&mut self) {
        self.wing.canopy = 0.0;
        self.wing.flare = 0.0;
        self.emit(AvatarEvent::ParachuteOpen);
        self.set_mode(AvatarMode::Parachute);
    }

    /// Stick in the flier's frame: (roll right, pitch up).
    fn flight_stick(&self, inp: &AvatarInput) -> (f32, f32) {
        let f = self.fwd2();
        let right = Vec2::new(-f.y, f.x); // forward x up
        (inp.mv.dot(right), -inp.mv.dot(f))
    }

    pub(crate) fn step_flight(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        dt: f32,
    ) {
        if self.mode == AvatarMode::Wingsuit {
            if pr.wingsuit && self.agl(world) >= CHUTE_MIN_AGL {
                self.open_parachute();
            } else {
                self.step_wingsuit(inp, world, dt);
            }
        } else {
            self.step_parachute(inp, dt);
        }
        if matches!(self.mode, AvatarMode::Wingsuit | AvatarMode::Parachute) {
            self.flight_contacts(world);
        }
    }

    fn step_wingsuit(&mut self, inp: &AvatarInput, world: &dyn WorldQuery, dt: f32) {
        let polar = Polar::default();
        let (roll_in, mut pitch_in) = self.flight_stick(inp);
        // landing flare: held jump flares fully; near the ground the pilot
        // flares on their own as the time to impact closes (pitch up, trade
        // airspeed for a level-off), unless the stick is pushed into a dive
        let agl = self.agl(world);
        let tti = agl / (-self.vel.y).max(0.5);
        let dive = (-pitch_in).clamp(0.0, 1.0);
        // starts by time-to-impact, deepens as the ground comes up, and is
        // held once begun (no porpoising back into a dive)
        let auto = if agl < 30.0 && self.mode_time > 1.0 {
            smoothstep(3.2, 1.6, tti).max(smoothstep(12.0, 4.0, agl)) * (1.0 - dive)
        } else {
            0.0
        };
        let auto = if self.wing.flare > 0.25 && dive < 0.3 {
            auto.max(self.wing.flare)
        } else {
            auto
        };
        let before = self.wing.flare;
        self.wing.flare = if inp.jump {
            1.0
        } else {
            approach_exp(self.wing.flare, auto, 8.0, dt).max(auto.min(self.wing.flare))
        };
        if self.wing.flare > 0.5 && before <= 0.5 && self.mode_time > 0.2 {
            self.emit(AvatarEvent::Flare);
        }
        pitch_in = pitch_in.max(self.wing.flare);
        self.wing.deploy = (self.wing.deploy + dt / 0.35).min(1.0);
        let best = polar.best_aoa();
        let aoa_cmd = if pitch_in >= 0.0 {
            lerp(best, polar.stall_aoa + 4.0_f32.to_radians(), pitch_in)
        } else {
            lerp(best, polar.zero_lift_aoa + 1.0_f32.to_radians(), -pitch_in)
        };
        if !self.wing.aoa.is_finite() {
            self.wing.aoa = best;
        }
        if !self.wing.roll.is_finite() {
            self.wing.roll = 0.0;
        }
        self.wing.aoa = approach_exp(self.wing.aoa, aoa_cmd, 5.0, dt);
        self.wing.roll = approach_exp(self.wing.roll, roll_in * MAX_ROLL, 3.5, dt);

        let v = self.vel;
        let sp = v.length().max(0.1);
        let dir = v / sp;
        let mut right = dir.cross(Vec3::Y);
        if right.length_squared() < 1e-6 {
            right = Vec3::new(-self.yaw.cos(), 0.0, self.yaw.sin());
        }
        let right = right.normalize();
        let up = right.cross(dir);
        let (sr, cr) = self.wing.roll.sin_cos();
        let lift_dir = up * cr + right * sr;
        // tuck when diving: smaller area, less drag
        let tuck = (-pitch_in).clamp(0.0, 1.0) * 0.4;
        let area = WING_AREA * (1.0 - tuck) * lerp(0.25, 1.0, self.wing.deploy);
        let cl = polar.cl(self.wing.aoa);
        let cd = polar.cd(self.wing.aoa) * (1.0 - 0.3 * tuck);
        let q = 0.5 * RHO * sp * sp;
        let acc = (lift_dir * (q * area * cl) - dir * (q * area * cd)) / PILOT_MASS
            + Vec3::new(0.0, -G, 0.0);
        self.vel += acc * dt;
        self.wing.glide_ratio = cl / cd;
        let sp_now = self.vel.length();
        let gamma = if sp_now.is_finite() && self.vel.y.is_finite() {
            (self.vel.y / sp_now.max(0.1)).clamp(-1.0, 1.0).asin()
        } else {
            0.0
        };
        let pitch = gamma + self.wing.aoa;
        self.wing.pitch = if pitch.is_finite() { pitch } else { 0.0 };
        let h = xz(self.vel);
        if h.length() > 0.5 {
            self.yaw = h.x.atan2(h.y);
        }
        let roll = if self.wing.roll.is_finite() { self.wing.roll } else { 0.0 };
        self.wing.roll = roll;
        self.lean = Vec2::new(roll, self.wing.pitch);
        self.pos += self.vel * dt;
        self.grounded = false;
    }

    fn step_parachute(&mut self, inp: &AvatarInput, dt: f32) {
        let (roll_in, pitch_in) = self.flight_stick(inp);
        self.wing.canopy = (self.wing.canopy + dt / 0.65).min(1.0);
        let flare = if inp.jump && self.wing.canopy > 0.5 {
            1.0
        } else {
            0.0
        };
        if flare > 0.5 && self.wing.flare < 0.1 {
            self.emit(AvatarEvent::Flare);
        }
        self.wing.flare = approach_exp(self.wing.flare, flare, 6.5, dt);
        let turn = roll_in * 1.45 * self.wing.canopy;
        self.yaw = crate::math::wrap_pi(self.yaw + turn * dt);
        self.wing.roll = approach_exp(self.wing.roll, roll_in * 14f32.to_radians(), 4.5, dt);
        let sink = lerp(CHUTE_SINK, CHUTE_FLARE_SINK, self.wing.flare);
        let fwd = self.fwd2()
            * (CHUTE_CRUISE
                * (1.0 - 0.55 * self.wing.flare)
                * (1.0 - 0.3 * pitch_in.clamp(-0.5, 1.0)))
            .max(1.5);
        let ky = 1.8 + 5.2 * self.wing.canopy + 2.5 * self.wing.flare;
        let kx = 1.2 + 3.6 * self.wing.canopy;
        // freefall until the canopy bites
        let vy_t = lerp(self.vel.y - G * dt, -sink, self.wing.canopy);
        self.vel.y = approach_exp(self.vel.y, vy_t, ky, dt);
        self.vel.x = approach_exp(self.vel.x, fwd.x, kx, dt);
        self.vel.z = approach_exp(self.vel.z, fwd.y, kx, dt);
        self.lean = Vec2::new(self.wing.roll, 0.08 + 0.24 * self.wing.flare);
        self.pos += self.vel * dt;
        self.grounded = false;
    }

    /// Terrain / prop / water contact while flying: land, skid, or crash.
    fn flight_contacts(&mut self, world: &dyn WorldQuery) {
        let t = self.time;
        if world
            .water_at(self.pos + Vec3::Y * 0.5, t)
            .is_some_and(|w| w.height > self.pos.y + 0.6)
        {
            let sp = self.vel.length();
            self.emit(AvatarEvent::Splash { speed: sp });
            self.vel *= 0.25;
            self.set_mode(AvatarMode::Swim);
            return;
        }
        let floor = world.ground_below(self.pos + Vec3::Y * 0.3);
        let hit_prop = world.blocked(self.pos + Vec3::Y * 0.6, self.tuning.radius);
        if self.pos.y > floor && !hit_prop {
            return;
        }
        // judge the touchdown against the ground, not the horizon: skimming a
        // downhill slope is a soft landing even with a high vertical speed
        let n = if (floor - world.height(self.pos.x, self.pos.z)).abs() < 0.05 {
            world.normal(self.pos.x, self.pos.z)
        } else {
            Vec3::Y
        };
        let sink = (-self.vel.dot(n)).max(0.0);
        let skid = (self.vel + n * sink).length();
        self.pos.y = floor.max(self.pos.y.min(floor + 0.01));
        if hit_prop {
            let push = world.push_out(self.pos + Vec3::Y * 0.6, self.tuning.radius);
            self.pos.x += push.x;
            self.pos.z += push.y;
        }
        // a full flare spreads the suit into a belly-first touchdown that
        // takes a harder sink (as a parachute landing fall does)
        let safe = if self.mode == AvatarMode::Parachute {
            sink <= 6.5
        } else {
            sink <= SAFE_SINK + 2.0 * self.wing.flare && skid <= SAFE_SKID
        };
        self.vel.y = 0.0;
        self.grounded = true;
        if safe && !hit_prop {
            self.emit(AvatarEvent::Landed { speed: sink });
            let wingsuit = self.mode == AvatarMode::Wingsuit;
            let dir = xz(self.vel).normalize_or_zero();
            if skid > ROLL_MAX_SKID || (!wingsuit && skid > 9.0) {
                // too fast to roll it off: belly skid / run-out on the ground
                self.slide_dir = dir;
                self.set_mode(AvatarMode::Slide);
            } else if skid > 3.0 || sink > 2.6 {
                // parachute landing fall / shoulder roll: the roll turns the
                // touchdown into rotation, you come up running
                let v = dir * (skid * 0.6).min(ROLL_EXIT_SPEED);
                self.vel.x = v.x;
                self.vel.z = v.y;
                if v.length_squared() > 0.01 {
                    self.yaw = v.x.atan2(v.y);
                }
                self.roll = Some((0.0, ROLL_TIME));
                self.emit(AvatarEvent::LandingRoll { speed: skid });
                self.set_mode(AvatarMode::Walk);
            } else {
                self.set_mode(AvatarMode::Walk);
            }
        } else {
            let sp = (sink * sink + skid * skid).sqrt();
            self.health -= (sp - 8.0).max(0.0) * 3.0;
            self.vel *= 0.35;
            self.emit(AvatarEvent::Crashed { speed: sp });
            self.set_mode(AvatarMode::Wipeout);
        }
    }
}
