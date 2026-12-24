//! Engine health, fire and explosion; hinged panels that swing and tear off;
//! bullets and blast waves hitting a car.
//!
//! The engine has 1000 health points (the familiar open-world convention):
//! structural hits to the nose cost the most, any hit costs some, bullets
//! cost a little (more into the engine bay). Under 650 it smokes grey, under
//! 350 black, under 150 the bay catches fire and burns down to zero, then
//! the car explodes: a fireball event for the FX, a blast that throws the
//! shell up and spins it, every panel and most glass torn off, and a burnt
//! wreck that keeps smouldering.
//!
//! Panels whose latch broke ([`Attach::Bent`]) hang on their hinges and
//! swing with the body's acceleration, gravity and airflow: doors fly open
//! under braking and cornering and slam on their stops, a hood flaps up at
//! speed, bumpers sag and drag. A panel that keeps hitting its stop hard, or
//! flaps in a gale for long enough, tears off and tumbles as debris.

use super::damage::{Attach, CRUSH_ZONE_COUNT, GlassState, Pane, PartKind};
use super::bay::Work;
use super::{Vehicle, VehicleEvent};
use crate::math::{Digest, G, hash11};
use bevy_math::Vec3;

pub const ENGINE_MAX: f32 = 1000.0;
pub const SMOKE_GREY: f32 = 650.0;
pub const SMOKE_BLACK: f32 = 350.0;
pub const FIRE: f32 = 150.0;
/// Engine points lost per second while the bay burns.
pub const BURN_RATE: f32 = 22.0;

/// A panel on its hinge: opening angle (rad, 0 = shut) and rate.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hinge {
    pub angle: f32,
    pub omega: f32,
    /// Accumulated fatigue (hard stop hits, flapping); tears at 1.
    pub fatigue: f32,
}

/// Hinged panels in [`Vehicle::hinges`] order.
pub const HINGED: [PartKind; 6] = [
    PartKind::Hood,
    PartKind::Trunk,
    PartKind::DoorLeft,
    PartKind::DoorRight,
    PartKind::BumperFront,
    PartKind::BumperRear,
];

/// Opening limit per hinged panel.
#[must_use]
pub const fn hinge_max(p: PartKind) -> f32 {
    match p {
        PartKind::Hood => 1.15,
        PartKind::Trunk => 1.2,
        PartKind::DoorLeft | PartKind::DoorRight => 1.25,
        PartKind::BumperFront | PartKind::BumperRear => 0.5,
        _ => 0.0,
    }
}

impl Vehicle {
    /// 0 = clean, (0, 1] grey to black smoke.
    #[must_use]
    pub fn smoke_level(&self) -> f32 {
        if self.engine_health >= SMOKE_GREY {
            0.0
        } else {
            ((SMOKE_GREY - self.engine_health) / (SMOKE_GREY - FIRE)).clamp(0.05, 1.0)
        }
    }

    /// The hinge of a panel (None for wheels).
    #[must_use]
    pub fn hinge(&self, p: PartKind) -> Option<Hinge> {
        HINGED.iter().position(|&h| h == p).map(|i| self.hinges[i])
    }

    /// Engine damage from a structural hit (`local` = body-local point).
    pub(super) fn engine_hit(&mut self, local: Vec3, impulse: f32) {
        let nose = (local.z / self.spec.half_extents[2].max(0.1)).clamp(-1.0, 1.0);
        let k = if nose > 0.4 { 1.0 } else { 0.35 };
        let loss = (impulse - super::damage::IMPACT_THRESHOLD).max(0.0) / 70.0 * k
            / self.spec.ram_resistance;
        // (where the parts are known one by one, a blow alone lights no fire: petrol or oil does)
        let least = if self.bay.is_some() { self.engine_health.min(1.4 * FIRE) } else { 0.0 };
        self.engine_health = (self.engine_health - loss).max(0.0);
        // a crushed engine bay cannot be healthier than the crush allows
        self.engine_health = self
            .engine_health
            .min(ENGINE_MAX * (1.0 - self.damage.front_peak * 0.95));
        self.engine_health = self.engine_health.max(least);
    }

    /// A bullet (or any small projectile) hit at world point `p` travelling
    /// along `dir`: a small dent, engine damage (more into the bay), glass.
    pub fn bullet_hit(&mut self, p: Vec3, dir: Vec3, damage: f32) {
        if self.wrecked || !p.is_finite() {
            return;
        }
        let inv = self.rot.inverse();
        let local = inv * (p - self.pos);
        let local_in = (inv * dir).normalize_or(Vec3::NEG_Z);
        // into a tyre: it hisses empty in half a minute, sooner with more holes
        let (r, half) = (self.spec.wheel_radius_m, 0.5 * self.spec.wheel_width_m);
        for (w, c) in self.wheels.iter().zip(&mut self.corners) {
            let axle = self.rot * Vec3::X;
            let out = p - w.hub;
            let across = out.dot(axle);
            let round = (out - axle * across).length();
            if w.attached && !c.bare() && across.abs() < half + 0.03 && (c.rim_m..r + 0.03).contains(&round) {
                c.leak += 0.08;
                return;
            }
        }
        let [hx, hy, hz] = self.spec.half_extents;
        let bay = local.z > hz * 0.45 && local.y < hy * 0.9 && self.bay.is_none();
        if let (Some(b), Some(s)) = (&mut self.bay, &self.shell) {
            b.shot(local + s.origin(), local_in, |fault| self.events.push(VehicleEvent::Failed { fault }));
        }
        self.engine_health = (self.engine_health - damage * if bay { 2.4 } else { 0.5 }).max(0.0);
        if self.damage.dents.len() >= 24 {
            self.damage.dents.remove(0);
        }
        self.damage.dents.push(super::damage::Dent {
            at: local,
            dir: local_in,
            depth: 0.025,
            radius: 0.12,
        });
        if let Some(s) = &mut self.shell
            && !s.crashing()
        {
            // a small deep pock
            s.pock(local, local_in);
        }
        // glass: the pane the round went through
        let roof = hy + self.spec.cabin_height_m * 0.2;
        if local.y > roof * 0.75 {
            let pane = if local.x.abs() > hx * 0.8 {
                if local.x > 0.0 {
                    Pane::Left
                } else {
                    Pane::Right
                }
            } else if local.z > 0.0 {
                Pane::Windshield
            } else {
                Pane::Rear
            };
            // laminated glass keeps the hole and a web round it
            if pane == Pane::Windshield
                && let Some(s) = &mut self.shell
            {
                s.star(local, 0.14);
            }
            let laminated = pane == Pane::Windshield && self.shell.is_some();
            let g = &mut self.damage.glass[pane as usize];
            match *g {
                GlassState::Intact => {
                    *g = GlassState::Cracked;
                    self.events.push(VehicleEvent::GlassCracked { pane });
                }
                GlassState::Cracked if damage > 20.0 && !laminated => {
                    *g = GlassState::Shattered;
                    self.events
                        .push(VehicleEvent::GlassShattered { pane, pos: p });
                }
                _ => {}
            }
        }
        self.damage.revision = self.damage.revision.wrapping_add(1);
    }

    /// A blast wave from `center` (explosion): shove and spin the car, crush
    /// the side facing the blast, hurt the engine.
    pub fn blast(&mut self, center: Vec3, strength: f32) {
        let d = self.pos - center;
        let dist = d.length();
        if dist > 18.0 * strength.sqrt() || dist < 1e-3 {
            return;
        }
        let fall = 1.0 / (1.0 + dist * dist / 9.0);
        let dir = (d / dist + Vec3::Y * 0.7).normalize();
        let dv = 11.0 * strength * fall * (1500.0 / self.spec.mass_kg).sqrt();
        self.vel += dir * dv;
        // lift the near side: the car flips away from the blast
        let side = Vec3::Y.cross(d / dist);
        self.ang += side * dv * 0.55 + Vec3::Y * hash11(self.tick ^ 0xB1A5) * dv * 0.2;
        let impulse = self.spec.mass_kg * dv * 1.4;
        let inv = self.rot.inverse();
        let local = inv * (-d / dist * self.spec.half_extents[0]);
        let local_in = inv * (d / dist);
        let p = self.pos - d / dist;
        self.structural_hit(p, d / dist, local, local_in, impulse);
        self.engine_health = (self.engine_health - 900.0 * fall * strength).max(0.0);
        self.trauma = 1.0;
    }

    /// Fluids, heat and wear under the hood of a car made of parts. True when it catches fire.
    pub(super) fn step_bay(&mut self, torque: f32, most: f32, pedal: f32, dt: f32) -> bool {
        if self.wrecked {
            return false;
        }
        let kw = |t: f32, rpm: f32| t * rpm * std::f32::consts::TAU / 60_000.0;
        let work = Work {
            kw: kw(torque, self.rpm),
            most_kw: kw(most, 0.7 * self.spec.redline_rpm),
            rpm: self.rpm,
            speed: self.vel.length(),
            air_c: self.air_c,
            pedal,
            on: self.occupied,
            sparks: self.striking > 0.0,
        };
        self.striking = (self.striking - dt).max(0.0);
        let Some(b) = &mut self.bay else { return false };
        let lit = b.step(&work, dt, self.tick, |fault| self.events.push(VehicleEvent::Failed { fault }));
        // worn bearings smoke
        self.engine_health = self.engine_health.min(ENGINE_MAX * (1.0 - 0.7 * b.wear)).max(0.0);
        lit
    }

    /// Engine fire, explosion and the burnt wreck.
    pub(super) fn step_engine(&mut self, dt: f32) {
        if self.wrecked {
            self.burn_t += dt;
            return;
        }
        if self.engine_health < FIRE && !self.burning {
            self.burning = true;
            self.damage.engine_fire = true;
        }
        if self.engine_health < SMOKE_GREY {
            self.damage.engine_smoke = true;
        }
        if self.burning {
            self.engine_health = (self.engine_health - BURN_RATE * dt).max(0.0);
            if self.engine_health <= 0.0 {
                self.explode();
            }
        }
    }

    /// Blow the car up now.
    pub fn explode(&mut self) {
        if self.wrecked {
            return;
        }
        self.wrecked = true;
        self.burning = true;
        self.burn_t = 0.0;
        self.engine_health = 0.0;
        let pos = self.pos;
        self.events.push(VehicleEvent::Exploded { pos });
        let seed = self.tick.wrapping_mul(2_654_435_761);
        self.vel += Vec3::new(hash11(seed) * 2.0, 6.5, hash11(seed + 1) * 2.0);
        self.ang += Vec3::new(
            hash11(seed + 2) * 2.5,
            hash11(seed + 3) * 1.0,
            hash11(seed + 4) * 2.5,
        );
        // every panel goes, the glass blows out, the body balloons
        for z in 0..CRUSH_ZONE_COUNT {
            self.damage.zones[z] = (self.damage.zones[z] + 0.35).min(1.0);
        }
        for pane in Pane::ALL {
            if self.damage.glass[pane as usize] != GlassState::Shattered {
                self.damage.glass[pane as usize] = GlassState::Shattered;
                self.events.push(VehicleEvent::GlassShattered { pane, pos });
            }
        }
        let up = self.up();
        for (k, &p) in HINGED.iter().enumerate() {
            if self.damage.parts[p.index()] != Attach::Detached {
                self.damage.parts[p.index()] = Attach::Detached;
                let n = (self.rot * self.part_box(p).0).normalize_or(up) + up;
                self.spawn_debris(p, n.normalize(), 30_000.0 + k as f32 * 1000.0);
            }
        }
        // one wheel blown off, the rest stay on charred rims
        let w = (seed >> 7) as usize % 4;
        let wp = PartKind::wheel(w);
        if self.damage.parts[wp.index()] != Attach::Detached {
            self.damage.parts[wp.index()] = Attach::Detached;
            self.spawn_debris(wp, up, 30_000.0);
        }
        self.damage.revision = self.damage.revision.wrapping_add(1);
        self.trauma = 1.0;
    }

    /// Swing bent panels on their hinges; tear them off when they fatigue.
    pub(super) fn step_hinges(&mut self, dt: f32) {
        let inv = self.rot.inverse();
        let acc = inv * ((self.vel - self.prev_vel) / dt + Vec3::Y * G); // specific force felt by the body
        self.prev_vel = self.vel;
        let v_air = (inv * self.vel).z;
        let q = v_air * v_air;
        let mut tear: Vec<PartKind> = Vec::new();
        for (k, &p) in HINGED.iter().enumerate() {
            if self.damage.parts[p.index()] != Attach::Bent {
                self.hinges[k] = Hinge::default();
                continue;
            }
            let h = &mut self.hinges[k];
            let max = hinge_max(p);
            let a = h.angle;
            let drive = match p {
                // air gets under the lifted front edge; gravity shuts it
                PartKind::Hood => {
                    0.06 * q * (a + 0.12) * v_air.signum().max(0.0) - 0.8 * acc.y * a.cos()
                        + 0.6 * acc.z
                }
                PartKind::Trunk => -0.9 * acc.y * a.cos() + 0.5 * acc.z - 0.6 * acc.y.min(0.0),
                // front-hinged doors: braking / cornering throws them open, airflow slams them
                PartKind::DoorLeft => -1.2 * acc.z + 0.9 * acc.x - 0.004 * q * (a + 0.05),
                PartKind::DoorRight => -1.2 * acc.z - 0.9 * acc.x - 0.004 * q * (a + 0.05),
                // a bumper hanging by one end sags and bounces
                _ => 0.25 * acc.y * a.cos().max(0.2) - 5.0 * a,
            };
            h.omega += (drive - 3.0 * h.omega) * dt;
            h.angle += h.omega * dt;
            if h.angle < 0.0 {
                h.angle = 0.0;
                h.omega = -h.omega * 0.3;
            }
            if h.angle > max {
                // hitting the stop strains the hinge
                h.fatigue += (h.omega.abs() - 1.5).max(0.0) * 0.12;
                h.angle = max;
                h.omega = -h.omega * 0.35;
            }
            // flapping in a gale / dragging along the road wears the hinge out
            let gale = if matches!(
                p,
                PartKind::Hood | PartKind::BumperFront | PartKind::BumperRear
            ) {
                ((q.sqrt() - 24.0) / 20.0).max(0.0)
            } else {
                ((q.sqrt() - 30.0) / 25.0).max(0.0)
            };
            h.fatigue += gale * (h.angle / max) * dt * 0.8;
            if h.fatigue >= 1.0 {
                tear.push(p);
            }
        }
        for p in tear {
            self.damage.parts[p.index()] = Attach::Detached;
            self.damage.revision = self.damage.revision.wrapping_add(1);
            let n = (self.rot * self.part_box(p).0).normalize_or(Vec3::Y);
            self.spawn_debris(p, n, 6000.0);
        }
    }

    pub(super) fn digest_wreck(&self, d: &mut Digest) {
        d.f(self.engine_health);
        d.f(f32::from(
            u8::from(self.burning) + 2 * u8::from(self.wrecked),
        ));
        for h in &self.hinges {
            d.f(h.angle);
            d.f(h.omega);
        }
    }
}
