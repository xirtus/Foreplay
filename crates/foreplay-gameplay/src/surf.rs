//! Surfboard rig: paddle → pop-up → ride, carving, pumping, airs, tube
//! balance and wipeouts on a real (CPU) wave field read through
//! [`WorldQuery::water_at`].
//!
//! Feel numbers follow `templates/suprasurfer-3jsurf/surf_feel_spec.json`
//! (`wave_carving`: max speed 15 m/s, 6.75 m/s² throttle, turn rate 4.5 rad/s
//! at low speed falling to 1.35 rad/s at speed, heading pull 8 straight / 4
//! carving; `air_tricks`: 3 m/s ollie, 9 rad/s air yaw, 0.5 rad landing
//! tolerance, 0.75 m/s clean-landing kick; 5 suspension rays). Clean-room
//! Rust: no code from the original JS exists in this repo.
//!
//! Board frame: `yaw` 0 = +Z, positive turns towards +X (left of the rider
//! facing +Z is +X). Steering input +1 = carve right.

use crate::math::{Digest, G, approach_exp, hash11, lerp, smoothstep, wrap_pi, xz, yaw_fwd2};
use crate::{
    CausalSurfaceEvaluation, CausalWorldOverlay, ContactKind, ContactPatch, SIM_DT,
    SurfaceResponse, WaterSample, WorldQuery, apply_contact_to_world_field_with_palette,
    surface_cell_coord,
};
use bevy_math::{Vec2, Vec3};
use foreplay_core::causal_field::{DIRTY_HYDRO, ResponsePalette, WorldField};

pub const MAX_SPEED: f32 = 15.0;
pub const THROTTLE_ACCEL: f32 = 6.75;
pub const TURN_RATE_LOW: f32 = 4.5;
pub const TURN_RATE_HIGH: f32 = 1.35;
pub const HEADING_PULL_STRAIGHT: f32 = 8.0;
pub const HEADING_PULL_CARVING: f32 = 4.0;
pub const OLLIE_SPEED: f32 = 3.0;
pub const AIR_YAW_RATE: f32 = 9.0;
pub const LAND_TOLERANCE: f32 = 0.5;
pub const CLEAN_LANDING_KICK: f32 = 0.75;
pub const PADDLE_MAX: f32 = 2.6;
pub const POP_UP_TIME: f32 = 0.42;

/// Board length / rail half width (m), for the 5 rays.
const NOSE: f32 = 0.95;
const TAIL: f32 = 0.9;
const RAIL: f32 = 0.27;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SurfState {
    #[default]
    Paddle,
    PopUp,
    Ride,
    Air,
    Wipeout,
    /// Ran up the beach / into water too shallow to float the board.
    Beached,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurfInput {
    /// -1 carve left .. +1 carve right.
    pub steer: f32,
    /// 0..1 paddle effort (prone).
    pub paddle: f32,
    /// Press: pop up (paddle) / ollie (ride).
    pub pop: bool,
    /// Press: pump the board.
    pub pump: bool,
    /// Held: tuck low (tube, more speed, less turn).
    pub tuck: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfEvent {
    Caught,
    PopUp,
    Pumped,
    Air,
    CleanLanding { spin: f32 },
    TubeIn,
    TubeOut,
    Wipeout,
    Beached,
}

#[derive(Clone, Debug)]
pub struct SurfBoard {
    /// Board centre on the water.
    pub pos: Vec3,
    pub vel: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub state: SurfState,
    pub state_time: f32,
    /// Tube balance meter -1..1 (fall off past ±1).
    pub balance: f32,
    pub in_tube: bool,
    pub tube_time: f32,
    /// Continuous ride time on the current wave (s).
    pub ride_time: f32,
    pub score: f32,
    /// Spin accumulated in the current air (rad).
    pub air_spin: f32,
    last_pump: f32,
    surf_vy: f32,
    last_h: f32,
    stall: f32,
    caught: bool,
    tick: u32,
}

/// Ray sample result.
struct Rays {
    h: [f32; 5],
    center: WaterSample,
    /// Downhill slope along the board heading (+ = nose down).
    slope_f: f32,
    grad: Vec2,
    depth: f32,
}

impl SurfBoard {
    #[must_use]
    pub fn new(pos: Vec3, yaw: f32, world: &dyn WorldQuery, t: f32) -> Self {
        let h = world.water_at(pos, t).map(|w| w.height).unwrap_or(pos.y);
        Self {
            pos: Vec3::new(pos.x, h, pos.z),
            vel: Vec3::ZERO,
            yaw,
            pitch: 0.0,
            roll: 0.0,
            state: SurfState::Paddle,
            state_time: 0.0,
            balance: 0.0,
            in_tube: false,
            tube_time: 0.0,
            ride_time: 0.0,
            score: 0.0,
            air_spin: 0.0,
            last_pump: -10.0,
            surf_vy: 0.0,
            last_h: h,
            stall: 0.0,
            caught: false,
            tick: 0,
        }
    }

    /// Where the rider's feet are (standing) / hips (prone).
    #[must_use]
    pub fn rider_feet(&self) -> Vec3 {
        self.pos + Vec3::Y * 0.08
    }

    #[must_use]
    pub fn forward(&self) -> Vec2 {
        yaw_fwd2(self.yaw)
    }

    #[must_use]
    pub fn speed(&self) -> f32 {
        xz(self.vel).length()
    }

    /// True once a wave is carrying the board (pop-up allowed).
    #[must_use]
    pub fn caught(&self) -> bool {
        self.caught
    }

    fn set_state(&mut self, s: SurfState) {
        if self.state != s {
            self.state = s;
            self.state_time = 0.0;
        }
    }

    fn rays(&self, world: &dyn WorldQuery, t: f32) -> Option<Rays> {
        let f = self.forward();
        let left = Vec2::new(f.y, -f.x); // +X side when facing +Z
        let c = xz(self.pos);
        let pts = [
            c + f * NOSE,
            c - f * TAIL,
            c + left * RAIL,
            c - left * RAIL,
            c,
        ];
        let mut h = [0.0; 5];
        let mut center = None;
        for (i, p) in pts.iter().enumerate() {
            let w = world.water_at(Vec3::new(p.x, self.pos.y, p.y), t)?;
            h[i] = w.height;
            if i == 4 {
                center = Some(w);
            }
        }
        let center = center?;
        let dfwd = (h[0] - h[1]) / (NOSE + TAIL);
        let dleft = (h[2] - h[3]) / (2.0 * RAIL);
        let grad = f * dfwd + left * dleft;
        // blend with the analytic normal for a smoother gradient
        let ng = Vec2::new(-center.normal.x, -center.normal.z) / center.normal.y.max(0.2);
        let grad = grad * 0.5 + ng * 0.5;
        let depth = h[4] - world.ground_below(Vec3::new(c.x, h[4], c.y));
        Some(Rays {
            h,
            center,
            slope_f: -grad.dot(f),
            grad,
            depth,
        })
    }

    /// Advance one 1/120 s tick.
    pub fn step_120hz(
        &mut self,
        inp: &SurfInput,
        world: &dyn WorldQuery,
        t: f32,
    ) -> Option<SurfEvent> {
        let dt = SIM_DT;
        self.tick = self.tick.wrapping_add(1);
        self.state_time += dt;
        let Some(r) = self.rays(world, t) else {
            self.set_state(SurfState::Beached);
            return Some(SurfEvent::Beached);
        };
        let mut ev = None;
        let hc = r.h[4];
        self.surf_vy = (hc - self.last_h) / dt;
        self.last_h = hc;
        if r.depth < 0.35 && self.state != SurfState::Air {
            self.set_state(SurfState::Beached);
            self.vel *= 0.5;
            return Some(SurfEvent::Beached);
        }
        match self.state {
            SurfState::Paddle | SurfState::PopUp | SurfState::Ride => {
                ev = self.step_water(inp, &r, dt)
            }
            SurfState::Air => ev = self.step_air(inp, &r, dt),
            SurfState::Wipeout | SurfState::Beached => {
                self.vel = self.vel.lerp(
                    Vec3::new(r.center.flow.x, 0.0, r.center.flow.y),
                    1.0 - (-1.5 * dt).exp(),
                );
                if self.state == SurfState::Beached {
                    let patch = self.boundary_patch();
                    if let Some(causal) = world.causal_surface_response(&patch, t) {
                        self.apply_causal_boundary_drag(&causal, dt);
                    }
                }
                self.pos += Vec3::new(self.vel.x, 0.0, self.vel.z) * dt;
                self.pos.y = approach_exp(self.pos.y, hc, 10.0, dt);
                self.roll = approach_exp(self.roll, 2.6, 3.0, dt);
            }
        }
        if !self.pos.is_finite() || !self.vel.is_finite() {
            self.vel = Vec3::ZERO;
            self.pos = Vec3::new(self.pos.x.max(-1e6), hc, self.pos.z.max(-1e6));
            self.set_state(SurfState::Wipeout);
            ev = Some(SurfEvent::Wipeout);
        }
        ev
    }

    fn step_water(&mut self, inp: &SurfInput, r: &Rays, dt: f32) -> Option<SurfEvent> {
        let mut ev = None;
        let f = self.forward();
        let right = Vec2::new(-f.y, f.x);
        let standing = self.state == SurfState::Ride;
        let flow = r.center.flow;
        let mut v = xz(self.vel);
        let rel = v - flow;
        let speed = v.length();
        let rel_f = rel.dot(f);
        let rel_lat = rel.dot(right);

        // --- gravity along the wave face (prone riders catch less of it)
        let g_eff = if standing { 0.95 } else { 0.7 };
        v += -r.grad * G * g_eff * dt;

        // --- propulsion
        match self.state {
            SurfState::Paddle => {
                let thrust = inp.paddle.clamp(0.0, 1.0)
                    * THROTTLE_ACCEL
                    * (1.0 - (rel_f / PADDLE_MAX).clamp(0.0, 1.0));
                v += f * thrust * dt;
            }
            SurfState::Ride if inp.pump => {
                let since = self.state_time - self.last_pump;
                if (0.22..1.2).contains(&since) {
                    let face = smoothstep(0.02, 0.18, r.grad.length());
                    v += f * 0.9 * (0.35 + 0.65 * face);
                    ev = Some(SurfEvent::Pumped);
                    self.score += 5.0;
                }
                self.last_pump = self.state_time;
            }
            _ => {}
        }

        // --- hydrodynamic drag relative to the water
        let (c_lin, c_quad) = if standing {
            let hump = 1.0 - smoothstep(2.0, 4.5, rel_f.abs());
            (
                0.08 + 0.6 * hump + if inp.tuck { -0.03 } else { 0.0 },
                0.012,
            )
        } else {
            (0.55, 0.06)
        };
        let drag_f = (c_lin + c_quad * rel_f.abs()) * rel_f;
        v -= f * drag_f * dt;
        // rail grip: lateral slip decays (drift-carve: weaker when carving hard)
        let carving = inp.steer.abs() > 0.35 && standing;
        let pull = if standing {
            if carving {
                HEADING_PULL_CARVING
            } else {
                HEADING_PULL_STRAIGHT
            }
        } else {
            2.5
        };
        let lat_kill = rel_lat * (1.0 - (-pull * dt).exp());
        v -= right * lat_kill;
        // rail grip turns lateral momentum into forward drive (carving down the line)
        if standing {
            v += f * lat_kill.abs() * 0.35;
        }
        // soft top speed
        let sp = v.length();
        if sp > MAX_SPEED {
            v *= (MAX_SPEED + (sp - MAX_SPEED) * (-3.0 * dt).exp()) / sp;
        }

        // --- steering
        let rate = match self.state {
            SurfState::Ride => {
                lerp(
                    TURN_RATE_LOW,
                    TURN_RATE_HIGH,
                    (speed / MAX_SPEED).clamp(0.0, 1.0),
                ) * if inp.tuck { 0.7 } else { 1.0 }
            }
            SurfState::PopUp => 0.4,
            _ => 1.6,
        };
        self.yaw = wrap_pi(self.yaw - inp.steer.clamp(-1.0, 1.0) * rate * dt);

        // --- vertical: 5-ray suspension on the surface
        let target_y = r.h.iter().sum::<f32>() / 5.0 - if standing { 0.02 } else { 0.06 };
        let ay = 90.0 * (target_y - self.pos.y) - 11.0 * (self.vel.y - self.surf_vy);
        self.vel.y += ay * dt;
        self.vel.x = v.x;
        self.vel.z = v.y;
        self.pos += self.vel * dt;
        let pitch_t = ((r.h[0] - r.h[1]) / (NOSE + TAIL)).atan();
        let carve_roll = if standing {
            -inp.steer * (speed / 10.0).clamp(0.0, 1.0) * 0.55
        } else {
            0.0
        };
        let roll_t = ((r.h[2] - r.h[3]) / (2.0 * RAIL)).atan() * 0.5 + carve_roll;
        self.pitch = approach_exp(self.pitch, pitch_t, 12.0, dt);
        self.roll = approach_exp(self.roll, roll_t, 8.0, dt);

        // --- catching the wave
        let face_push = r.slope_f > 0.04 || flow.dot(f) > 1.5;
        let was = self.caught;
        self.caught = face_push && rel_f > -0.5 && speed > 3.0;
        if self.caught && !was && self.state == SurfState::Paddle {
            ev = Some(SurfEvent::Caught);
        }

        match self.state {
            SurfState::Paddle => {
                if inp.pop && (self.caught || speed > 3.6) {
                    self.set_state(SurfState::PopUp);
                    self.ride_time = 0.0;
                    ev = Some(SurfEvent::PopUp);
                }
            }
            SurfState::PopUp => {
                if self.state_time >= POP_UP_TIME {
                    self.set_state(SurfState::Ride);
                    self.last_pump = -10.0;
                }
            }
            SurfState::Ride => {
                self.ride_time += dt;
                self.score += speed * dt;
                // ollie off the face / launch off the lip
                let launched = self.vel.y - self.surf_vy > 2.2 && self.pos.y > target_y + 0.2;
                if inp.pop || launched {
                    if inp.pop {
                        self.vel.y = self.surf_vy.max(0.0) + OLLIE_SPEED;
                    }
                    self.air_spin = 0.0;
                    self.set_state(SurfState::Air);
                    return Some(SurfEvent::Air);
                }
                if let Some(e) = self.tube_and_wipeouts(inp, r, speed, dt) {
                    return Some(e);
                }
                if speed < 1.2 {
                    self.stall += dt;
                    if self.stall > 0.8 {
                        self.stall = 0.0;
                        self.set_state(SurfState::Paddle);
                    }
                } else {
                    self.stall = 0.0;
                }
            }
            _ => {}
        }
        ev
    }

    /// Tube balance meter, foam-ball and pearling wipeouts.
    fn tube_and_wipeouts(
        &mut self,
        inp: &SurfInput,
        r: &Rays,
        speed: f32,
        dt: f32,
    ) -> Option<SurfEvent> {
        let b = r.center.breaking;
        if self.pitch < -0.6 && speed > 4.0 {
            return Some(self.wipeout());
        }
        if b > 0.78 && !(self.in_tube && inp.tuck) {
            return Some(self.wipeout());
        }
        let tube = b > 0.3 && r.slope_f.abs() > 0.05;
        let mut ev = None;
        if tube && !self.in_tube {
            self.in_tube = true;
            self.tube_time = 0.0;
            ev = Some(SurfEvent::TubeIn);
        } else if !tube && self.in_tube {
            self.in_tube = false;
            self.score += self.tube_time * 50.0;
            ev = Some(SurfEvent::TubeOut);
        }
        if self.in_tube {
            self.tube_time += dt;
            // the lip throws you around; the rider counter-steers
            let k = self.tick;
            let gust = hash11(k / 24) * 0.8 + hash11(k / 7 + 999) * 0.3;
            let push = gust * (0.6 + b) + self.roll * 0.8;
            self.balance += (push + inp.steer * 1.6) * dt * if inp.tuck { 0.7 } else { 1.0 };
            self.balance *= 1.0 - 0.6 * dt;
            if self.balance.abs() > 1.0 {
                return Some(self.wipeout());
            }
        } else {
            self.balance = approach_exp(self.balance, 0.0, 2.0, dt);
        }
        ev
    }

    fn wipeout(&mut self) -> SurfEvent {
        self.in_tube = false;
        self.balance = 0.0;
        self.ride_time = 0.0;
        self.set_state(SurfState::Wipeout);
        SurfEvent::Wipeout
    }

    fn step_air(&mut self, inp: &SurfInput, r: &Rays, dt: f32) -> Option<SurfEvent> {
        self.vel.y -= G * dt;
        let spin = -inp.steer.clamp(-1.0, 1.0) * AIR_YAW_RATE * dt;
        self.yaw = wrap_pi(self.yaw + spin);
        self.air_spin += spin;
        self.pos += self.vel * dt;
        let hc = r.h[4];
        if self.pos.y <= hc && self.vel.y <= self.surf_vy {
            self.pos.y = hc;
            self.vel.y = self.surf_vy;
            let vdir = xz(self.vel);
            let ok = vdir.length() < 0.5
                || wrap_pi(self.yaw - vdir.x.atan2(vdir.y)).abs() < LAND_TOLERANCE;
            if ok {
                let f = self.forward();
                self.vel.x += f.x * CLEAN_LANDING_KICK;
                self.vel.z += f.y * CLEAN_LANDING_KICK;
                let spin = self.air_spin.abs();
                self.score += 100.0 + spin.to_degrees();
                self.set_state(SurfState::Ride);
                return Some(SurfEvent::CleanLanding { spin });
            }
            return Some(self.wipeout());
        }
        None
    }

    /// Contact patch representing the surfboard hull on the shore/water boundary.
    #[must_use]
    pub fn boundary_patch(&self) -> ContactPatch {
        ContactPatch {
            center: self.pos,
            normal: Vec3::Y,
            area_m2: 0.55,
            load_n: 75.0 * G,
            velocity: self.vel,
            kind: ContactKind::Foot,
        }
    }

    /// Queries a [`WorldField`] directly at the surfboard's shore/seabed boundary via
    /// [`CausalSurfaceEvaluation`].
    #[must_use]
    pub fn evaluate_boundary(
        &self,
        field: &WorldField,
        palette: &ResponsePalette,
        water: Option<WaterSample>,
    ) -> Option<CausalSurfaceEvaluation> {
        let coord = surface_cell_coord(field, self.pos);
        let mut cell = *field.get_cell(coord)?;
        if let Some(w) = water
            && w.height > self.pos.y
        {
            cell.set_water_depth_m((w.height - self.pos.y).max(cell.water_depth_m()));
            cell.set_flow_xz(w.flow.x, w.flow.y);
            cell.set_moisture(1.0);
        }
        let patch = self.boundary_patch();
        Some(SurfaceResponse::evaluate_from_causal_cell(
            &cell, palette, &patch,
        ))
    }

    fn apply_causal_boundary_drag(&mut self, causal: &CausalSurfaceEvaluation, dt: f32) {
        let rel = xz(self.vel) - causal.surface.water_flow;
        let speed = rel.length();
        if speed > 1e-4 {
            // Coulomb ground friction + hydroplaning viscous drag scaled to rider+board mass (75 kg).
            let mu = causal.mu_dynamic.max(0.05);
            let decel = mu * G + (causal.hydroplaning_viscous_drag * 0.08) / 75.0;
            let drop = (decel * dt).min(speed);
            let next = rel - (rel / speed) * drop + causal.surface.water_flow;
            self.vel.x = next.x;
            self.vel.z = next.y;
        }
    }

    /// Advances one 1/120 s tick with direct [`WorldField`] shore/boundary coupling:
    /// evaluates [`CausalSurfaceEvaluation`] when approaching or grounded on the beach
    /// boundary, applies causal shore friction/drag, and writes rutting + wetting feedback
    /// back into `field`.
    pub fn step_120hz_causal(
        &mut self,
        inp: &SurfInput,
        world: &dyn WorldQuery,
        field: &mut WorldField,
        palette: &ResponsePalette,
        t: f32,
    ) -> (Option<SurfEvent>, Option<CausalSurfaceEvaluation>) {
        let bridge = CausalWorldOverlay {
            inner: world,
            field,
            palette,
        };
        let ev = self.step_120hz(inp, &bridge, t);
        let water = world.water_at(self.pos, t);
        let depth = water
            .map(|w| w.height - world.ground_below(Vec3::new(self.pos.x, w.height, self.pos.z)))
            .unwrap_or(0.0);
        let eval = if self.state == SurfState::Beached || depth < 0.85 {
            self.evaluate_boundary(field, palette, water)
        } else {
            None
        };
        if self.state == SurfState::Beached {
            let coord = surface_cell_coord(field, self.pos);
            let patch = self.boundary_patch();
            let _ =
                apply_contact_to_world_field_with_palette(field, coord, &patch, palette, SIM_DT);
            if let Some(w) = water
                && let Some(mut cell) = field.get_cell(coord).copied()
            {
                let next_moist = (cell.moisture() + 0.35 * SIM_DT).clamp(0.0, 1.0);
                if next_moist > cell.moisture() {
                    cell.set_moisture(next_moist);
                    cell.set_flow_xz(w.flow.x, w.flow.y);
                    let epoch = field.epoch.wrapping_add(1);
                    field.epoch = epoch;
                    cell.mark_dirty(DIRTY_HYDRO, epoch);
                    field.set_cell(coord, cell);
                }
            }
        }
        (ev, eval)
    }

    /// Recover after a wipeout: back on the board, prone.
    pub fn remount(&mut self) {
        self.balance = 0.0;
        self.pitch = 0.0;
        self.roll = 0.0;
        self.vel *= 0.2;
        self.set_state(SurfState::Paddle);
    }

    #[must_use]
    pub fn digest(&self) -> u64 {
        let mut d = Digest::default();
        d.v3(self.pos);
        d.v3(self.vel);
        d.f(self.yaw);
        d.f(self.balance);
        d.bytes(&[self.state as u8]);
        d.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testworld::TestWorld;
    use foreplay_core::causal_field::{FieldCellCoord, ResponseCardId, WorldFieldCell32};

    #[test]
    fn surf_causal_boundary_queries_world_field_and_wets_beached_shore() {
        // Sloping seafloor rising above y = 0 at z >= 0 -> beach shore at z = 0..10
        let mut world = TestWorld::with_ground(|_, z| (z * 0.12).clamp(-3.0, 2.0));
        world.sea = true;
        let palette = ResponsePalette::curated_default();
        let mut field = WorldField::new(1.0);
        for x in -4..=4 {
            for z in -6..=8 {
                let mut cell = WorldFieldCell32::with_card(ResponseCardId::DryPineNeedles, 22.0);
                cell.set_fuel(0.0);
                cell.set_moisture(0.10);
                cell.set_looseness(0.32);
                field.set_cell(FieldCellCoord { x, y: 0, z }, cell);
            }
        }

        let mut board = SurfBoard::new(Vec3::new(0.5, 0.0, -5.0), 0.0, &world, 0.0);
        board.vel = Vec3::new(0.0, 0.0, 6.5);
        board.state = SurfState::Ride;

        let mut last_eval = None;
        for step in 0..240 {
            let t = step as f32 * SIM_DT;
            let (ev, eval) = board.step_120hz_causal(
                &SurfInput {
                    paddle: 1.0,
                    ..Default::default()
                },
                &world,
                &mut field,
                &palette,
                t,
            );
            if eval.is_some() {
                last_eval = eval;
            }
            if matches!(ev, Some(SurfEvent::Beached)) && board.speed() < 1.0 {
                break;
            }
        }

        assert_eq!(board.state, SurfState::Beached);
        let eval = last_eval.expect("shore boundary CausalSurfaceEvaluation returned");
        assert!(eval.constitutive_weights[1] > eval.constitutive_weights[0]);
        let coord = surface_cell_coord(&field, board.pos);
        let shore_cell = field.get_cell(coord).expect("shore cell populated");
        assert!(shore_cell.rut_depth_m() > 0.0 || shore_cell.compaction() > 0.28);
    }
}
