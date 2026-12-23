//! On-foot locomotion: walk, sprint, crouch, slide, jump, double jump, vault,
//! wall climb, mantle and landings.
//!
//! Mirrors `Expedition::simulate` + `Expedition::integrate`
//! (foreplay-physics/src/expedition.rs: walk/sprint speeds, 19 m/s² game
//! gravity, 6.35 m/s jump, X/Z sliding against blockers, stamina) and
//! `FernbankLocomotionExt::{try_double_jump, try_sprint_slide, try_ledge_boost,
//! try_wall_climb_step, step_120hz}` (foreplay-player/src/fernbank_locomotion.rs:
//! 7.4 m/s double jump with 2.4 m/s forward burst capped at 12 m/s, 0.55 s
//! slide with 3.2 m/s burst, 2.6 m/s ledge boost, climb stamina 0.14 per wall
//! boost and 0.35/s regen, double-tap-to-wingsuit window).

use super::moves::{COIL_CLEARANCE, CROUCH_HEIGHT, LANDING_ROLL_TIME, ROLL_IMPACT};
use super::{Avatar, AvatarEvent, AvatarInput, Hang, Mantle, Pressed};
use crate::math::{G, flat, smoothstep, xz};
use crate::{AvatarMode, Surface, WorldQuery};
use bevy_math::{Vec2, Vec3};

const DOUBLE_JUMP_FORWARD_BOOST: f32 = 2.4;
const DOUBLE_JUMP_MAX_CURRENT_VY: f32 = 6.0;
const DOUBLE_JUMP_MAX_HORIZ: f32 = 12.0;
/// Hyper sliding.json: planar speed gate to start a slide, exit speed, a
/// 0.2 s boost (spread over time, not a velocity pop) and a one-off stamina cost.
const SLIDE_MIN_ENTRY: f32 = 3.8;
const SLIDE_EXIT: f32 = 2.0;
const SLIDE_BOOST_TIME: f32 = 0.2;
const SLIDE_BOOST_ACCEL: f32 = 16.0;
const SLIDE_COST: f32 = 0.05;
/// Hyper JumpStaminaCosts = 10 of 100.
const JUMP_COST: f32 = 0.10;
/// Deceleration through a landing roll (m/s^2).
const ROLL_DECEL: f32 = 5.5;
const SLIDE_MIN_TIME: f32 = 0.55;
const LEDGE_BOOST_FORWARD: f32 = 2.6;
const WALL_BOOST_UP: f32 = 4.2;
const WALL_BOOST_COST: f32 = 0.14;
const STAMINA_REGEN: f32 = 0.35;
const WINGSUIT_MIN_AGL: f32 = 3.5;
const COYOTE: f32 = 0.1;
const VAULT_MAX: f32 = 1.35;
const HARD_LANDING: f32 = 13.0;
const CRASH_LANDING: f32 = 22.0;
const TERMINAL: f32 = 55.0;
/// Feet-to-hands height when hanging at full reach (1.82 m body).
const HANG_REACH: f32 = 2.12;

/// C2 quintic smoothstep `6u^5 - 15u^4 + 10u^3`.
fn quintic(u: f32) -> f32 {
    let t = u.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Surface grip/speed factors (speed multiplier, acceleration multiplier).
fn surface_factors(s: Surface) -> (f32, f32) {
    match s {
        Surface::Asphalt | Surface::Cobble => (1.0, 1.0),
        Surface::Rock => (0.97, 0.95),
        Surface::Grass => (0.97, 0.9),
        Surface::Dirt => (0.95, 0.85),
        Surface::Sand => (0.84, 0.65),
        Surface::Shallows => (0.6, 0.5),
    }
}

impl Avatar {
    /// Is there solid matter (prop or terrain) at `p`?
    pub(crate) fn solid_at(world: &dyn WorldQuery, p: Vec3) -> bool {
        world.solid(p)
    }

    /// Height above the ground under the feet.
    pub(crate) fn agl(&self, world: &dyn WorldQuery) -> f32 {
        self.pos.y - world.ground_below(self.pos + Vec3::Y * 0.05)
    }

    /// Slide the feet horizontally by `d`, stepping up at most `step`.
    /// Returns the outward wall normal of the last blocker hit, if any.
    pub(crate) fn move_xz(&mut self, world: &dyn WorldQuery, d: Vec2, step: f32) -> Option<Vec2> {
        let len = d.length();
        if len < 1e-7 {
            return None;
        }
        let r = self.tuning.radius;
        let n = ((len / 0.1).ceil() as usize).clamp(1, 32);
        let sub = d / n as f32;
        let cos_max = self.tuning.max_slope_deg.to_radians().cos();
        // low body (crouch, slide, roll) fits under ceilings a standing one can't
        let low = matches!(
            self.mode,
            AvatarMode::Crouch | AvatarMode::Slide | AvatarMode::Roll
        );
        let span = (CROUCH_HEIGHT - step.max(0.05)).max(0.3);
        let mut wall = None;
        for _ in 0..n {
            let mut target = xz(self.pos) + sub;
            // props: push the body circle out, sliding along the wall
            let body = Vec3::new(target.x, self.pos.y + step.max(0.05), target.y);
            let push = if low {
                world.push_out_span(body, r, span)
            } else {
                world.push_out(body, r)
            };
            if push != Vec2::ZERO {
                target += push;
                let wn = push.normalize_or_zero();
                wall = Some(wn);
                let vxz = xz(self.vel);
                let into = vxz.dot(wn);
                if into < 0.0 {
                    self.vel.x -= wn.x * into;
                    self.vel.z -= wn.y * into;
                }
            }
            // terrain / ledges higher than a step are walls; steep rising slopes too
            let free = |q: Vec2, me: &Self| -> bool {
                let g = world.ground_below(Vec3::new(q.x, me.pos.y + step, q.y));
                let rise = g - me.pos.y;
                if rise > step + 1e-3 {
                    return false;
                }
                if rise > 0.03 && step > 0.2 {
                    let nrm = world.normal(q.x, q.y);
                    let terrain = (world.height(q.x, q.y) - g).abs() < 0.05;
                    if terrain && nrm.y < cos_max {
                        return false;
                    }
                }
                let body = Vec3::new(q.x, me.pos.y + step.max(0.05), q.y);
                if low {
                    !world.blocked_span(body, r * 0.98, span)
                } else {
                    !world.blocked(body, r * 0.98)
                }
            };
            if free(target, self) {
                self.pos.x = target.x;
                self.pos.z = target.y;
                continue;
            }
            // axis decomposition (Expedition::integrate): keep the free tangent
            let here = xz(self.pos);
            let mut axes = [Vec2::X, Vec2::Y];
            if sub.y.abs() > sub.x.abs() {
                axes.swap(0, 1);
            }
            let mut moved = false;
            for ax in axes {
                let a = ax.dot(target - here);
                if a.abs() < 1e-6 {
                    continue;
                }
                let q = xz(self.pos) + ax * a;
                if free(q, self) {
                    self.pos.x = q.x;
                    self.pos.z = q.y;
                    moved = true;
                } else {
                    let v = ax.dot(xz(self.vel));
                    self.vel.x -= ax.x * v;
                    self.vel.z -= ax.y * v;
                }
            }
            if !moved || wall.is_none() {
                wall = Some(-sub.normalize_or_zero());
            }
        }
        wall
    }

    /// Enter swimming if the water is chest deep. Returns true if it did.
    pub(crate) fn try_enter_water(&mut self, world: &dyn WorldQuery, t: f32) -> bool {
        let Some(ws) = world.water_at(self.pos + Vec3::Y * 0.9, t) else {
            return false;
        };
        let floor = world.ground_below(self.pos + Vec3::Y * 0.05);
        if ws.height - floor >= 1.35 && ws.height - self.pos.y >= 1.2 {
            let speed = -self.vel.y;
            if speed > 1.0 {
                self.emit(AvatarEvent::Splash { speed });
            }
            self.vel.y *= 0.3;
            self.mantle = None;
            self.grounded = false;
            self.set_mode(AvatarMode::Swim);
            return true;
        }
        false
    }

    /// Obstacle in front: (top height or None if too tall/none, wall normal).
    pub(crate) fn ledge_ahead(&self, world: &dyn WorldQuery, dir: Vec2, reach: f32) -> Option<f32> {
        let probe = xz(self.pos) + dir * (self.tuning.radius + reach);
        let knee = Vec3::new(probe.x, self.pos.y + self.tuning.step + 0.05, probe.y);
        if !Self::solid_at(world, knee) {
            return None;
        }
        let top = world.ground_below(Vec3::new(probe.x, self.pos.y + VAULT_MAX + 0.05, probe.y));
        let above = Vec3::new(probe.x, top + 0.1, probe.y);
        if top > self.pos.y + self.tuning.step
            && !Self::solid_at(world, above)
            && !world.blocked(above, self.tuning.radius * 0.8)
        {
            Some(top)
        } else {
            None
        }
    }

    pub(crate) fn start_mantle(
        &mut self,
        world: &dyn WorldQuery,
        to: Vec3,
        dur: f32,
        exit_speed: f32,
    ) {
        // the edge: march from the feet toward the landing until the top is reached
        let from = self.pos;
        let d = xz(to) - xz(from);
        let n = ((d.length() / 0.04).ceil() as usize).clamp(1, 64);
        let mut edge = to;
        for k in 0..=n {
            let q = xz(from) + d * (k as f32 / n as f32);
            if world.ground_below(Vec3::new(q.x, to.y + 0.08, q.y)) >= to.y - 0.06 {
                edge = Vec3::new(q.x, to.y, q.y);
                break;
            }
        }
        let vault = to.y - from.y < 1.2 && exit_speed > 2.4;
        self.hang = None;
        self.mantle = Some(Mantle {
            from,
            to,
            t: 0.0,
            dur,
            exit_speed,
            edge,
            vault,
        });
        self.vel = Vec3::ZERO;
        self.grounded = false;
    }

    fn step_mantle(&mut self, world: &dyn WorldQuery, dt: f32) {
        let Some(mut m) = self.mantle else { return };
        m.t += dt;
        let u = (m.t / m.dur).clamp(0.0, 1.0);
        // rise first (hands on the ledge), then roll over the top; C2 quintic
        // windows (mirrors `quintic_smoothstep`, foreplay-core/src/motion_warping.rs)
        // so the feet land exactly on `to` with zero velocity and acceleration jumps
        let (rise_end, over_start) = if m.vault { (0.45, 0.1) } else { (0.6, 0.25) };
        let up = quintic(((u) / rise_end).clamp(0.0, 1.0));
        let over = quintic(((u - over_start) / (1.0 - over_start)).clamp(0.0, 1.0));
        let prev = self.pos;
        self.pos = Vec3::new(
            m.from.x + (m.to.x - m.from.x) * over,
            m.from.y + (m.to.y - m.from.y) * up,
            m.from.z + (m.to.z - m.from.z) * over,
        );
        self.vel = (self.pos - prev) / dt.max(1e-4);
        if m.vault {
            // vaults clear the top: a little hop over the obstacle mid-move
            self.pos.y += (u * std::f32::consts::PI).sin() * 0.18;
        }
        if u >= 1.0 {
            self.mantle = None;
            self.pos.y = world.ground_below(self.pos + Vec3::Y * 0.1);
            let f = self.fwd2();
            self.vel = Vec3::new(f.x, 0.0, f.y) * m.exit_speed;
            self.grounded = true;
            self.set_mode(AvatarMode::Walk);
        } else {
            self.mantle = Some(m);
        }
    }

    pub(crate) fn land(&mut self, floor: f32) {
        let impact = (-self.vel.y).max(0.0);
        self.pos.y = floor;
        self.vel.y = 0.0;
        self.grounded = true;
        self.air_jumps = 1;
        self.tuck = false;
        // Voyager timed roll: crouch tapped just before a big impact rolls it off
        if impact >= ROLL_IMPACT && self.roll_buffer > 0.0 && impact < CRASH_LANDING * 1.3 {
            self.roll_buffer = 0.0;
            let hv = xz(self.vel);
            let dir = hv.try_normalize().unwrap_or(self.fwd2());
            let sp = hv.length().clamp(3.5, self.tuning.sprint + 1.5);
            self.emit(AvatarEvent::LandingRoll { speed: impact });
            self.start_roll(dir, sp, LANDING_ROLL_TIME, false);
            return;
        }
        if impact >= CRASH_LANDING {
            self.health -= (impact - HARD_LANDING) * 6.0;
            self.vel *= 0.3;
            self.emit(AvatarEvent::Crashed { speed: impact });
            self.set_mode(AvatarMode::Wipeout);
        } else if impact >= HARD_LANDING {
            self.health -= (impact - HARD_LANDING) * 4.0;
            self.recover = 0.35;
            self.emit(AvatarEvent::HardLanding { speed: impact });
            self.set_mode(AvatarMode::Crouch);
        } else {
            if impact > 1.0 {
                self.emit(AvatarEvent::Landed { speed: impact });
            }
            self.set_mode(AvatarMode::Walk);
        }
    }

    pub(crate) fn step_ground(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        t: f32,
        dt: f32,
    ) {
        // First, or pulling out of the water would end back in it.
        if self.mantle.is_some() {
            self.step_mantle(world, dt);
            return;
        }
        if self.try_enter_water(world, t) {
            return;
        }
        if self.mode == AvatarMode::Climb {
            if self.hang.is_some() {
                self.step_hang(inp, pr, world, dt);
            } else {
                self.step_climb(inp, pr, world, dt);
            }
            return;
        }
        let tu = self.tuning;
        if matches!(
            self.mode,
            AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Slide
        ) {
            self.grounded = true;
        }
        if self.grounded {
            self.step_grounded(inp, pr, world, t, dt);
        } else {
            self.step_air(inp, pr, world, dt);
        }
        let _ = tu;
    }

    fn step_grounded(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        t: f32,
        dt: f32,
    ) {
        let tu = self.tuning;
        self.air_jumps = 1;
        self.coyote = COYOTE;
        self.recover = (self.recover - dt).max(0.0);
        // landing roll: no control until back on the feet, speed bleeds off
        if let Some((t, d)) = self.roll.as_mut() {
            *t += dt;
            if *t >= *d {
                self.roll = None;
            } else {
                self.recover = self.recover.max(dt * 1.5);
            }
        }
        let terrain_h = world.height(self.pos.x, self.pos.z);
        let on_terrain = (self.pos.y - terrain_h).abs() < 0.1;
        let n = if on_terrain {
            world.normal(self.pos.x, self.pos.z)
        } else {
            Vec3::Y
        };
        let steep = n.y < tu.max_slope_deg.to_radians().cos();
        let mut surf = world.surface(self.pos.x, self.pos.z);
        // wading: water over the feet slows you down
        let wade = world
            .water_at(self.pos + Vec3::Y * 0.3, t)
            .map(|w| smoothstep(0.2, 1.2, w.height - self.pos.y))
            .unwrap_or(0.0);
        if wade > 0.3 {
            surf = Surface::Shallows;
        }
        let (sf, af) = surface_factors(surf);
        let hv = xz(self.vel);
        let hs = hv.length();
        let downhill = Vec2::new(n.x, n.z);

        // --- dodge roll (Hyper X)
        if pr.dodge
            && self.recover <= 0.0
            && self.mode != AvatarMode::Slide
            && self.try_dodge(inp, world)
        {
            return;
        }
        let stand_room = self.headroom(world);

        // --- slide (sprint + crouch) and forced slide on steep ground
        if self.mode != AvatarMode::Slide
            && pr.crouch
            && hs >= SLIDE_MIN_ENTRY
            && self.stamina >= SLIDE_COST
            && self.slide_cooldown <= 0.0
            && self.recover <= 0.0
        {
            self.slide_dir = hv / hs;
            self.stamina -= SLIDE_COST;
            self.slide_cooldown = 0.9;
            self.emit(AvatarEvent::SlideStart);
            self.set_mode(AvatarMode::Slide);
        } else if steep && self.mode != AvatarMode::Slide {
            self.set_mode(AvatarMode::Slide);
        }

        if self.mode == AvatarMode::Slide {
            // gravity along the slope minus kinetic friction, weak steering
            let mu = if steep { 0.15 } else { 0.42 };
            let mut v = xz(self.vel);
            v += downhill * G * 1.0 * dt;
            if self.mode_time < SLIDE_BOOST_TIME && !steep {
                v += self.slide_dir * SLIDE_BOOST_ACCEL * dt;
            }
            let sp = v.length();
            if sp > 1e-3 {
                let fr = (mu * G * n.y * dt).min(sp);
                v -= v / sp * fr;
                let steer = inp.mv - v.normalize() * inp.mv.dot(v.normalize());
                v += steer * 3.0 * dt;
            }
            self.vel.x = v.x;
            self.vel.z = v.y;
            if v.length_squared() > 0.04 {
                self.turn_towards(v, 6.0, dt);
            }
            // Hyper: ends below the exit speed, or on release once there is room to stand
            let done = !steep
                && (v.length() < SLIDE_EXIT
                    || (!inp.crouch && self.mode_time > SLIDE_MIN_TIME && stand_room));
            if done {
                self.set_mode(if inp.crouch || !stand_room {
                    AvatarMode::Crouch
                } else {
                    AvatarMode::Walk
                });
            }
        } else {
            // --- walk / sprint / crouch
            // stay down under a low ceiling (Hyper crouch capsule 1.2 m)
            let crouching = (inp.crouch && !inp.sprint) || !stand_room;
            let sprinting =
                inp.sprint && !crouching && self.stamina > 0.02 && inp.mv.length_squared() > 0.04;
            let base = if self.recover > 0.0 {
                0.0
            } else if crouching {
                tu.crouch
            } else if sprinting {
                tu.sprint
            } else {
                tu.walk
            };
            let mut target = inp.mv * base * sf * (1.0 - 0.5 * wade);
            if let Some(dir) = inp.mv.try_normalize() {
                // uphill costs speed, downhill gives a little
                let grade = -downhill.dot(dir) / n.y.max(0.2);
                target *=
                    (1.0 - 0.55 * grade.clamp(0.0, 1.0)) * (1.0 + 0.1 * (-grade).clamp(0.0, 1.0));
            }
            let accel = if self.roll.is_some() {
                ROLL_DECEL
            } else {
                tu.accel * af
            };
            let dv = (target - hv).clamp_length_max(accel * dt);
            self.vel.x += dv.x;
            self.vel.z += dv.y;
            self.last_accel = dv / dt;
            if sprinting {
                self.stamina_over_time(-0.11, dt);
            } else {
                self.stamina_over_time(STAMINA_REGEN, dt);
            }
            let m = if crouching {
                AvatarMode::Crouch
            } else if sprinting && hs > tu.walk * 0.9 {
                AvatarMode::Sprint
            } else {
                AvatarMode::Walk
            };
            if self.recover <= 0.0 {
                self.set_mode(m);
            }
            if let Some(d) = xz(self.vel).try_normalize() {
                if hs > 0.3 {
                    self.turn_towards(d, 12.0, dt);
                }
            } else if let Some(d) = inp.mv.try_normalize() {
                self.turn_towards(d, 10.0, dt);
            }
        }
        // body lean into acceleration (anim)
        let f = self.fwd2();
        let right = Vec2::new(-f.y, f.x);
        let la = self.last_accel;
        self.lean = Vec2::new(
            (la.dot(right) / 40.0).clamp(-0.3, 0.3),
            (la.dot(f) / 60.0).clamp(-0.2, 0.2),
        );

        // --- jump (buffered)
        if self.jump_buffer > 0.0 && self.recover <= 0.0 {
            self.jump_buffer = 0.0;
            // vault / climb a wall straight ahead instead of a jump
            let dir = inp.mv.try_normalize().unwrap_or(self.fwd2());
            if let Some(top) = self.ledge_ahead(world, dir, 0.4) {
                let to = Vec3::new(
                    self.pos.x + dir.x * (tu.radius + 0.55),
                    top,
                    self.pos.z + dir.y * (tu.radius + 0.55),
                );
                self.turn_towards(dir, 100.0, 1.0);
                self.start_mantle(world, to, 0.36, hs.max(2.0));
                self.emit(AvatarEvent::Vaulted);
                return;
            }
            if self.wall_ahead(world, dir) && self.stamina > 0.1 {
                self.begin_climb(world, dir);
                return;
            }
            self.vel.y = tu.jump_speed;
            self.stamina = (self.stamina - JUMP_COST).max(0.0);
            self.grounded = false;
            self.coyote = 0.0;
            self.peak_y = self.pos.y;
            self.emit(AvatarEvent::Jumped);
            self.set_mode(AvatarMode::Air);
            self.step_air(inp, Pressed::default(), world, dt);
            return;
        }

        // --- move
        let d = xz(self.vel) * dt;
        let wall = self.move_xz(world, d, tu.step);
        // auto-vault low obstacles at running speed
        if let (Some(_), Some(dir)) = (wall, inp.mv.try_normalize()) {
            if hs > 3.0 && self.mode != AvatarMode::Slide {
                if let Some(top) = self.ledge_ahead(world, dir, 0.35) {
                    if top - self.pos.y < 1.15 {
                        let to = Vec3::new(
                            self.pos.x + dir.x * (tu.radius + 0.6),
                            top,
                            self.pos.z + dir.y * (tu.radius + 0.6),
                        );
                        self.turn_towards(dir, 100.0, 1.0);
                        self.start_mantle(world, to, 0.3, hs);
                        self.emit(AvatarEvent::Vaulted);
                        return;
                    }
                }
            }
        }
        // --- stick to the ground or fall off ledges
        let floor = world.ground_below(self.pos + Vec3::Y * tu.step);
        let snap = 0.25 + 0.05 * hs;
        if self.pos.y - floor <= snap && self.vel.y <= 0.5 {
            self.pos.y = floor;
            self.vel.y = 0.0;
        } else {
            self.grounded = false;
            self.peak_y = self.pos.y;
            if self.mode == AvatarMode::Slide {
                // keep slide momentum into the air
            }
            self.set_mode(AvatarMode::Air);
        }
    }

    pub(crate) fn wall_ahead(&self, world: &dyn WorldQuery, dir: Vec2) -> bool {
        let p = xz(self.pos) + dir * (self.tuning.radius + 0.25);
        Self::solid_at(world, Vec3::new(p.x, self.pos.y + 1.0, p.y))
            && Self::solid_at(world, Vec3::new(p.x, self.pos.y + 1.7, p.y))
    }

    fn begin_climb(&mut self, world: &dyn WorldQuery, dir: Vec2) {
        let _ = world;
        self.wall_n = -dir;
        self.turn_towards(dir, 100.0, 1.0);
        self.vel = Vec3::ZERO;
        self.grounded = false;
        self.emit(AvatarEvent::ClimbStart);
        self.set_mode(AvatarMode::Climb);
    }

    pub(crate) fn step_air(
        &mut self,
        inp: &AvatarInput,
        pr: Pressed,
        world: &dyn WorldQuery,
        dt: f32,
    ) {
        let tu = self.tuning;
        self.coyote = (self.coyote - dt).max(0.0);
        let agl = self.agl(world);

        // late jump off a ledge (coyote time)
        if pr.jump && self.coyote > 0.0 && self.vel.y <= 0.5 {
            self.vel.y = tu.jump_speed;
            self.coyote = 0.0;
            self.jump_buffer = 0.0;
            self.peak_y = self.pos.y;
            self.emit(AvatarEvent::Jumped);
        } else if pr.jump && self.air_jumps == 0 && self.double_tap > 0.0 && agl >= WINGSUIT_MIN_AGL
        {
            // double-tap after the double jump opens the wingsuit
            self.open_wingsuit();
            return;
        } else if pr.jump && self.air_jumps > 0 && self.vel.y < DOUBLE_JUMP_MAX_CURRENT_VY {
            self.air_jumps -= 1;
            self.jump_buffer = 0.0;
            self.double_tap = 0.3;
            let f = inp.mv.try_normalize().unwrap_or(self.fwd2());
            let mut h = xz(self.vel) + f * DOUBLE_JUMP_FORWARD_BOOST;
            h = h.clamp_length_max(DOUBLE_JUMP_MAX_HORIZ);
            self.vel = Vec3::new(h.x, tu.double_jump_speed, h.y);
            self.peak_y = self.pos.y;
            self.emit(AvatarEvent::DoubleJumped);
        }
        if pr.wingsuit && agl >= WINGSUIT_MIN_AGL {
            self.open_wingsuit();
            return;
        }
        // Hyper falling ledge catch: hold jump on the way down next to an edge
        if self.try_ledge_catch(inp, world) {
            return;
        }
        // Voyager wall run at speed along a wall beside you
        if self.try_wallrun(world) {
            return;
        }
        // grab a wall while holding jump
        if inp.jump
            && self.vel.y < 2.5
            && self.stamina > 0.1
            && let Some(dir) = inp.mv.try_normalize()
            && self.wall_ahead(world, dir)
        {
            self.begin_climb(world, dir);
            return;
        }

        // catch a ledge on the way down: hands reach the top of a wall in front
        if self.vel.y < 1.0 && !inp.crouch && self.stamina > 0.05 {
            let dir = inp.mv.try_normalize().unwrap_or(self.fwd2());
            if let Some((edge_y, n)) = self.ledge_in_reach(world, dir) {
                self.begin_hang(edge_y, n);
                return;
            }
        }
        // air control keeps momentum, steers towards the stick
        if inp.mv.length_squared() > 0.01 {
            let hv = xz(self.vel);
            let target = inp.mv * hv.length().max(tu.walk);
            let dv = (target - hv).clamp_length_max(tu.air_accel * dt);
            self.vel.x += dv.x;
            self.vel.z += dv.y;
            self.turn_towards(inp.mv, 5.0, dt);
        }
        // variable jump height: release early for a short hop
        let g = if self.vel.y > 0.0 && !inp.jump {
            tu.gravity * 1.8
        } else {
            tu.gravity
        };
        self.vel.y = (self.vel.y - g * dt).max(-TERMINAL);

        // Voyager coil jump: crouch in the air tucks the legs over an edge
        self.tuck = inp.crouch && self.vel.y > -4.0;
        let lift = if self.tuck {
            0.12 + COIL_CLEARANCE
        } else {
            0.12
        };
        let d = xz(self.vel) * dt;
        let _ = self.move_xz(world, d, lift);
        let floor_before = world.ground_below(self.pos + Vec3::Y * lift);
        self.pos.y += self.vel.y * dt;
        if self.pos.y <= floor_before && self.vel.y <= 0.0 {
            self.land(floor_before);
            // ledge mantle on landing short of a ledge is handled by step_grounded next tick
        }
        if !self.grounded {
            self.set_mode(AvatarMode::Air);
        }
        self.lean *= 1.0 - 4.0 * dt;
    }

    fn step_climb(&mut self, inp: &AvatarInput, pr: Pressed, world: &dyn WorldQuery, dt: f32) {
        let tu = self.tuning;
        let into = -self.wall_n;
        let tangent = Vec2::new(-into.y, into.x);
        let probe = |h: f32, me: &Self| {
            let p = xz(me.pos) + into * (tu.radius + 0.2);
            Self::solid_at(world, Vec3::new(p.x, me.pos.y + h, p.y))
        };
        // let go
        if pr.crouch || self.stamina <= 0.0 {
            self.vel = Vec3::new(self.wall_n.x, 0.0, self.wall_n.y) * 1.0;
            self.set_mode(AvatarMode::Air);
            return;
        }
        // jump: away from the wall or a boost up it (try_wall_climb_step)
        if pr.jump {
            if inp.mv.dot(self.wall_n) > 0.5 {
                self.vel = Vec3::new(self.wall_n.x * 4.5, 5.8, self.wall_n.y * 4.5);
                self.air_jumps = 1;
                self.yaw = self.wall_n.x.atan2(self.wall_n.y);
                self.peak_y = self.pos.y;
                self.emit(AvatarEvent::Jumped);
                self.set_mode(AvatarMode::Air);
                return;
            }
            if self.stamina >= WALL_BOOST_COST {
                self.stamina -= WALL_BOOST_COST;
                self.vel.y = WALL_BOOST_UP;
                self.air_jumps = 1;
                self.emit(AvatarEvent::WallBoost);
            }
        }
        let up_in = inp.mv.dot(into).clamp(-1.0, 1.0);
        let side_in = inp.mv.dot(tangent);
        let boost = (self.vel.y - 8.0 * dt).max(0.0);
        let vy = (up_in * tu.climb_speed).max(boost.max(if up_in < 0.0 {
            up_in * tu.climb_speed
        } else {
            0.0
        }));
        let vy = if boost > tu.climb_speed { boost } else { vy };
        let lat = tangent * side_in * 1.2;
        self.vel = Vec3::new(lat.x, vy, lat.y);
        let moving = vy.abs() > 0.1 || side_in.abs() > 0.1;
        self.stamina = (self.stamina - if moving { 0.09 } else { 0.03 } * dt).max(0.0);
        if moving {
            self.stamina = (self.stamina - 0.06 * dt).max(0.0);
        }
        // lateral shuffle along the wall, vertical climb
        let _ = self.move_xz(world, lat * dt, 0.1);
        self.pos.y += vy * dt;
        let floor = world.ground_below(self.pos + Vec3::Y * 0.1);
        if self.pos.y <= floor {
            self.pos.y = floor;
            if up_in < 0.0 {
                self.grounded = true;
                self.set_mode(AvatarMode::Walk);
                return;
            }
        }
        // top out: wall at the chest, free at the head -> mantle onto the ledge
        let chest = probe(0.9, self);
        let head = probe(1.75, self);
        if chest && !head {
            let p = xz(self.pos) + into * (tu.radius + 0.5);
            let top = world.ground_below(Vec3::new(p.x, self.pos.y + 1.9, p.y));
            let to = Vec3::new(p.x, top, p.y);
            if top > self.pos.y && !world.blocked(to + Vec3::Y * 0.1, tu.radius * 0.8) {
                self.start_mantle(world, to, 0.45, LEDGE_BOOST_FORWARD);
                self.emit(AvatarEvent::LedgeMantle);
                return;
            }
        }
        if !chest && !probe(0.3, self) {
            self.set_mode(AvatarMode::Air);
        }
        // hug the wall: push out of it and keep facing it
        let push = world.push_out(self.pos + Vec3::Y * 0.9, tu.radius);
        self.pos.x += push.x;
        self.pos.z += push.y;
        self.yaw = into.x.atan2(into.y);
        let _ = flat(self.vel);
    }

    /// A ledge top within hand reach above a wall straight ahead:
    /// (top height, outward normal).
    fn ledge_in_reach(&self, world: &dyn WorldQuery, dir: Vec2) -> Option<(f32, Vec2)> {
        let k = self.tuning.height / 1.82;
        let r = self.tuning.radius;
        let p = xz(self.pos) + dir * (r + 0.22);
        // a wall at the chest
        if !Self::solid_at(world, Vec3::new(p.x, self.pos.y + 1.2 * k, p.y)) {
            return None;
        }
        let q = xz(self.pos) + dir * (r + 0.35);
        let top = world.ground_below(Vec3::new(q.x, self.pos.y + HANG_REACH * k + 0.25, q.y));
        let hands = self.pos.y + HANG_REACH * k;
        if top < hands - 0.35 || top > hands + 0.2 || top < self.pos.y + 1.4 * k {
            return None;
        }
        // room above the edge and nothing between the hands and the top
        let above = Vec3::new(q.x, top + 0.15, q.y);
        if Self::solid_at(world, above)
            || Self::solid_at(world, Vec3::new(xz(self.pos).x, top + 0.1, xz(self.pos).y))
        {
            return None;
        }
        Some((top, -dir))
    }

    pub(crate) fn begin_hang(&mut self, edge_y: f32, wall_n: Vec2) {
        self.hang = Some(Hang { edge_y, wall_n });
        self.wall_n = wall_n;
        self.vel = Vec3::ZERO;
        self.grounded = false;
        self.pos.y = edge_y - HANG_REACH * self.tuning.height / 1.82;
        self.yaw = (-wall_n).x.atan2(-wall_n.y);
        self.emit(AvatarEvent::LedgeGrab);
        self.set_mode(AvatarMode::Climb);
    }

    /// Hanging: shimmy along the edge, pull up (jump / push in), jump away,
    /// or drop (crouch / out of stamina).
    fn step_hang(&mut self, inp: &AvatarInput, pr: Pressed, world: &dyn WorldQuery, dt: f32) {
        let Some(h) = self.hang else { return };
        let tu = self.tuning;
        let k = tu.height / 1.82;
        let into = -h.wall_n;
        let tangent = Vec2::new(-into.y, into.x);
        self.stamina = (self.stamina - 0.025 * dt).max(0.0);
        if pr.crouch || self.stamina <= 0.0 {
            self.hang = None;
            self.vel = Vec3::new(h.wall_n.x, 0.0, h.wall_n.y) * 0.6;
            self.set_mode(AvatarMode::Air);
            return;
        }
        if pr.jump {
            if inp.mv.dot(h.wall_n) > 0.5 {
                // leap off backwards
                self.hang = None;
                self.vel = Vec3::new(h.wall_n.x * 4.0, 5.2, h.wall_n.y * 4.0);
                self.yaw = h.wall_n.x.atan2(h.wall_n.y);
                self.peak_y = self.pos.y;
                self.emit(AvatarEvent::Jumped);
                self.set_mode(AvatarMode::Air);
                return;
            }
            // pull up onto the top
            let p = xz(self.pos) + into * (tu.radius + 0.55);
            let to = Vec3::new(p.x, h.edge_y, p.y);
            if !world.blocked(to + Vec3::Y * 0.1, tu.radius * 0.8) {
                self.start_mantle(world, to, 0.7, 1.2);
                self.emit(AvatarEvent::LedgeMantle);
                return;
            }
        }
        // shimmy: only while the edge continues at the same height
        let side = inp.mv.dot(tangent);
        if side.abs() > 0.2 {
            let step = tangent * side.signum() * 1.1 * dt;
            let q = xz(self.pos) + step;
            let probe = q + into * (tu.radius + 0.35);
            let top = world.ground_below(Vec3::new(probe.x, h.edge_y + 0.3, probe.y));
            let wall = Self::solid_at(
                world,
                Vec3::new(
                    q.x + into.x * (tu.radius + 0.22),
                    self.pos.y + 1.2 * k,
                    q.y + into.y * (tu.radius + 0.22),
                ),
            );
            if (top - h.edge_y).abs() < 0.25
                && wall
                && !world.blocked(Vec3::new(q.x, self.pos.y + 0.3, q.y), tu.radius * 0.9)
            {
                self.pos.x = q.x;
                self.pos.z = q.y;
                self.hang = Some(Hang { edge_y: top, ..h });
                self.pos.y = top - HANG_REACH * k;
            }
            self.gait = (self.gait + dt * 1.2).fract();
        }
        self.vel = Vec3::ZERO;
        self.yaw = into.x.atan2(into.y);
    }

    pub(crate) fn step_wipeout(
        &mut self,
        inp: &AvatarInput,
        world: &dyn WorldQuery,
        t: f32,
        dt: f32,
    ) {
        // in the water: board wipeout tumble, then swim (board on the leash)
        if self.board.is_some()
            || world
                .water_at(self.pos + Vec3::Y * 0.9, t)
                .is_some_and(|w| w.height - self.pos.y > 1.0)
        {
            self.step_board_wipeout(inp, world, t, dt);
            return;
        }
        // on land: ragdoll-ish tumble that skids to a stop, then get up
        let hv = xz(self.vel);
        let sp = hv.length();
        let dec = (6.0 * dt).min(sp);
        if sp > 1e-4 {
            let v = hv - hv / sp * dec;
            self.vel.x = v.x;
            self.vel.z = v.y;
        }
        self.vel.y -= self.tuning.gravity * dt;
        let _ = self.move_xz(world, xz(self.vel) * dt, 0.3);
        let floor = world.ground_below(self.pos + Vec3::Y * 0.3);
        self.pos.y += self.vel.y * dt;
        if self.pos.y <= floor {
            self.pos.y = floor;
            self.vel.y = 0.0;
        }
        if self.mode_time > 1.6 && sp < 0.5 {
            self.grounded = true;
            self.recover = 0.3;
            self.set_mode(AvatarMode::Crouch);
        }
    }
}
