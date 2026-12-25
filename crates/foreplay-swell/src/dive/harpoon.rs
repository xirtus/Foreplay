// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The spear on its line. Sisko flies it: drag, weight, what it meets first,
//! how much that hurts and whether it glances off. The line is a rope of
//! points; it draws the diver to a rock, a fish to the diver, and a shark
//! drags the diver along until the barbs let go.

use super::shape::{Shape, curve, kind};
use super::site::Site;
use bevy_math::{Quat, Vec2, Vec3};
use sisko_core::ballistics::{BallisticEvent, BallisticObstacle, BallisticSolver, BallisticTarget, HitZone, Projectile, SurfaceMaterial};

/// Metres of line on the reel.
pub const LINE: f32 = 19.0;
/// How fast the spear leaves (m/s); water takes most of it within ten metres.
const MUZZLE: f32 = 36.0;
const DRAG: f32 = 0.055;
/// Steel in sea water keeps this much of its weight.
const WEIGHT: f32 = 0.87;
/// Half the length of the spear.
const HALF: f32 = 0.55;
const POINTS: usize = 22;

/// Somebody a spear can meet. `id` is the game's own.
#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub id: u64,
    pub at: Vec3,
    pub radius: f32,
    pub zone: HitZone,
    pub health: f32,
}

/// What the spear is doing.
#[derive(Clone, Debug)]
pub enum Spear {
    /// In the gun, or being put back into it for so many more seconds.
    Home(f32),
    Flies(Projectile),
    /// Spent, sinking.
    Loose(Vec3),
    /// In something that moves: who, and where on it.
    In(u64, Vec3, Vec3),
    /// In the reef.
    Fast,
    Back,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Heard {
    Hit { id: u64, at: Vec3, way: Vec3, damage: f32, killed: bool, head: bool },
    Rock(Vec3),
    Glances(Vec3),
    /// Back in the gun, with whatever hung on it.
    Home(Option<u64>),
    /// It came out of who it was in.
    Free(u64),
}

#[derive(Clone, Debug)]
pub struct Harpoon {
    pub spear: Spear,
    /// The middle of the spear, and the way its tip points.
    pub at: Vec3,
    pub way: Vec3,
    /// How hard the line pulls, 0 to 1.
    pub tight: f32,
    /// Seconds in something.
    held: f32,
    line: Vec<(Vec3, Vec3)>,
    solver: BallisticSolver,
    tick: u64,
}

impl Default for Harpoon {
    fn default() -> Self {
        Self { spear: Spear::Home(0.0), at: Vec3::ZERO, way: Vec3::Z, tight: 0.0, held: 0.0, line: Vec::new(), solver: BallisticSolver { gravity: Vec3::NEG_Y * 9.81 }, tick: 0 }
    }
}

/// The turn of something that points along `way`.
fn facing(way: Vec3) -> Quat {
    let z = way.normalize_or(Vec3::Z);
    let x = Vec3::Y.cross(z).normalize_or(Vec3::X);
    Quat::from_mat3(&bevy_math::Mat3::from_cols(x, z.cross(x), z))
}

impl Harpoon {
    #[must_use]
    pub fn ready(&self) -> bool {
        matches!(self.spear, Spear::Home(left) if left <= 0.0)
    }

    /// Off it goes. False when there is no spear in the gun.
    pub fn fire(&mut self, muzzle: Vec3, aim: Vec3, with: Vec3) -> bool {
        if !self.ready() {
            return false;
        }
        self.tick += 1;
        let mut p = Projectile::new(self.tick, 0, muzzle, aim, MUZZLE, 62.0, 320.0);
        p.velocity += with;
        p.drag_k = DRAG;
        p.gravity_scale = WEIGHT;
        p.ricochets_remaining = 1;
        p.max_lifetime = 4.0;
        self.spear = Spear::Flies(p);
        self.way = aim.normalize_or(Vec3::Z);
        self.at = muzzle - self.way * HALF;
        self.line = vec![(muzzle, muzzle); POINTS];
        self.held = 0.0;
        true
    }

    /// Lets go of whatever it is in.
    pub fn cut(&mut self) {
        if matches!(self.spear, Spear::In(..) | Spear::Fast) {
            self.spear = Spear::Back;
        }
    }

    /// One step. `reel` winds the line in. `body` gives place and way of somebody by number.
    /// Returns how the line pulls the diver (m/s²), and on whom it pulls how (m/s).
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, site: &Site, time: f32, dt: f32, muzzle: Vec3, reel: bool, marks: &[Mark], body: impl Fn(u64) -> Option<(Vec3, Vec3)>, mut hear: impl FnMut(Heard)) -> (Vec3, Option<(u64, Vec3)>) {
        self.tick += 1;
        let tail = self.at - self.way * HALF;
        let off = tail - muzzle;
        let far = off.length();
        let to_it = off / far.max(1e-3);
        let mut pull = Vec3::ZERO;
        let mut drags = None;
        let mut tight = 0.0f32;
        match &mut self.spear {
            Spear::Home(left) => {
                *left -= dt;
                self.tight = 0.0;
                return (pull, None);
            }
            Spear::Flies(p) => {
                let speed = p.velocity.length();
                let ahead = p.velocity / speed.max(1e-3);
                // what is hard before it, as a face for Sisko
                let wall = site.hit(p.position, ahead, speed * dt * 1.2 + 0.05).map(|t| {
                    let at = p.position + ahead * t;
                    BallisticObstacle { center: at, normal: site.room(at).1, face_radius: 1.5, thickness: 3.0, material: SurfaceMaterial::Concrete }
                });
                let mut targets: Vec<BallisticTarget> = marks
                    .iter()
                    .filter(|m| m.at.distance(p.position) < speed * dt + m.radius + 0.5)
                    .map(|m| BallisticTarget { entity_id: m.id, center: m.at, radius: m.radius, hit_zone: m.zone, surface: SurfaceMaterial::Flesh, health: m.health })
                    .collect();
                let events = self.solver.step_projectile(self.tick, p, dt, wall.as_slice(), &mut targets);
                let (tip, v) = (p.position, p.velocity);
                self.way = v.normalize_or(self.way);
                self.at = tip - self.way * HALF;
                if speed < 4.0 || !p.alive || far > LINE {
                    self.spear = Spear::Loose(if far > LINE { -to_it * 1.5 } else { v });
                }
                for e in events {
                    match e {
                        BallisticEvent::TargetHit { target_id, point, damage, killed, hit_zone, .. } => {
                            hear(Heard::Hit { id: target_id, at: point, way: self.way, damage, killed, head: hit_zone.is_critical() });
                            self.at = point - self.way * (HALF - 0.22);
                            if let Some((p, w)) = body(target_id) {
                                let q = facing(w).inverse();
                                self.spear = Spear::In(target_id, q * (self.at - p), q * self.way);
                                self.held = 0.0;
                            }
                        }
                        BallisticEvent::Ricocheted { point, .. } => hear(Heard::Glances(point)),
                        BallisticEvent::Stopped { point, .. } => {
                            hear(Heard::Rock(point));
                            self.at = point - self.way * (HALF - 0.05);
                            self.spear = Spear::Fast;
                            self.held = 0.0;
                        }
                        BallisticEvent::Penetrated { .. } => {}
                    }
                }
            }
            Spear::Loose(v) => {
                self.held += dt;
                *v += (Vec3::NEG_Y * 9.81 * WEIGHT * 0.5 - *v * 3.5) * dt;
                self.at += *v * dt;
                // the tip goes down first
                self.way = self.way.lerp(Vec3::NEG_Y, dt * 0.9).normalize_or(Vec3::NEG_Y);
                let (room, out) = site.room(self.at + self.way * HALF * 0.9);
                if room < 0.02 {
                    self.at += out * (0.02 - room);
                    *v = Vec3::ZERO;
                }
                if reel || self.held > 1.1 {
                    self.spear = Spear::Back;
                }
            }
            Spear::Fast => {
                self.held += dt;
                if reel {
                    // it draws the diver to where it holds
                    pull = to_it * 9.0 * (far / 1.5).min(1.0);
                    tight = 1.0;
                }
                if far < 0.9 || far > LINE + 1.0 || self.held > 14.0 || !reel && self.held > 3.0 {
                    self.spear = Spear::Back;
                }
            }
            Spear::In(id, on, along) => {
                self.held += dt;
                let id = *id;
                if let Some((p, w)) = body(id) {
                    let q = facing(w);
                    self.at = p + q * *on;
                    self.way = q * *along;
                    let slack = far - if reel { (LINE * 0.35).min(far - 0.4) } else { LINE * 0.75 };
                    if slack > 0.0 {
                        tight = (slack / 3.0 + 0.3).min(1.0);
                        pull = to_it * 7.0 * tight;
                        drags = Some((id, -to_it * (1.0 + 2.2 * tight)));
                    }
                    if far < 0.9 {
                        hear(Heard::Home(Some(id)));
                        self.spear = Spear::Home(0.9);
                    } else if far > LINE + 3.0 {
                        hear(Heard::Free(id));
                        self.spear = Spear::Back;
                    }
                } else {
                    self.spear = Spear::Back;
                }
            }
            Spear::Back => {
                // tail first, through the water
                self.at -= to_it * (9.0 * dt).min(far);
                self.way = self.way.lerp(-to_it, 1.0 - (-dt * 8.0).exp()).normalize_or(-to_it);
                tight = 0.4;
                if far < 0.5 {
                    hear(Heard::Home(None));
                    self.spear = Spear::Home(0.9);
                }
            }
        }
        self.tight += (tight - self.tight) * (1.0 - (-dt * 14.0).exp());

        // the rope: points that keep their speed, held at both ends
        let last = self.line.len().saturating_sub(1);
        if last > 0 {
            let tail = self.at - self.way * HALF;
            let sag = 1.0 + 0.10 * (1.0 - self.tight);
            let rest = muzzle.distance(tail) * sag / last as f32;
            for (p, was) in &mut self.line {
                let v = (*p - *was) * 0.94 + (site.water(*p, time) * 0.4 * dt + Vec3::NEG_Y * 0.25 * dt) * dt * 20.0;
                *was = *p;
                *p += v;
            }
            for _ in 0..12 {
                self.line[0].0 = muzzle;
                self.line[last].0 = tail;
                for k in 0..last {
                    let d = self.line[k + 1].0 - self.line[k].0;
                    let l = d.length().max(1e-5);
                    let fix = d * (0.5 * (l - rest) / l);
                    self.line[k].0 += fix;
                    self.line[k + 1].0 -= fix;
                }
            }
            self.line[0].0 = muzzle;
            self.line[last].0 = tail;
        }
        (pull, drags)
    }

    /// Spear and line, when they are out of the gun.
    /// `off` is how far from where it was stepped its fish is drawn.
    pub fn draw(&self, out: &mut Shape, spear: &Shape, off: Vec3) {
        if matches!(self.spear, Spear::Home(_)) {
            return;
        }
        out.add(spear, self.at + off, facing(self.way));
        let points: Vec<Vec3> = self.line.iter().map(|p| p.0).collect();
        out.sweep(&curve(&points, 66), 5, kind::PLAIN, |_| Vec3::Y, |_| Vec2::splat(0.0032), |_, _| Vec3::new(0.50, 1.0, 0.03));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_flies_sticks_and_comes_home() {
        let site = Site::reef().expect("the reef");
        let me = Vec3::new(0.0, -3.0, 60.0);
        let mut h = Harpoon::default();
        let mut fish = me + Vec3::Z * 6.0;
        assert!(h.fire(me, Vec3::Z, Vec3::ZERO) && !h.fire(me, Vec3::Z, Vec3::ZERO));
        let (mut hit, mut home, mut t) = (0.0, None, 0.0);
        for _ in 0..120 * 12 {
            let caught = matches!(h.spear, Spear::In(..));
            let mark = Mark { id: 7, at: fish, radius: 0.3, zone: HitZone::Torso, health: 20.0 };
            let (_, drags) = h.step(&site, t, 1.0 / 120.0, me, caught, &[mark], |_| Some((fish, Vec3::X)), |e| match e {
                Heard::Hit { damage, killed, .. } => {
                    hit = damage;
                    assert!(killed);
                }
                Heard::Home(who) => home = who.or(home),
                _ => {}
            });
            if let Some((_, v)) = drags {
                fish += v / 120.0;
            }
            t += 1.0 / 120.0;
        }
        // water has slowed it on the way
        assert!(hit > 30.0 && hit < 60.0, "{hit}");
        assert_eq!(home, Some(7));
        assert!(h.ready());
        // into the floor, and it draws the diver there
        assert!(h.fire(me, Vec3::NEG_Y, Vec3::ZERO));
        let mut pull = Vec3::ZERO;
        for _ in 0..60 {
            pull = h.step(&site, t, 1.0 / 120.0, me, true, &[], |_| None, |_| {}).0;
            t += 1.0 / 120.0;
        }
        assert!(matches!(h.spear, Spear::Fast) && pull.y < -3.0, "{:?} {pull}", h.spear);
    }

    #[test]
    fn a_long_shot_runs_out_of_line() {
        let site = Site::reef().expect("the reef");
        let me = Vec3::new(0.0, -5.0, -110.0);
        let mut h = Harpoon::default();
        h.fire(me, Vec3::NEG_Z, Vec3::ZERO);
        let mut far = 0.0f32;
        for k in 0..120 * 8 {
            h.step(&site, k as f32 / 120.0, 1.0 / 120.0, me, false, &[], |_| None, |_| {});
            far = far.max(h.at.distance(me));
            assert!(h.at.is_finite());
        }
        assert!(far > 9.0 && far < LINE + 2.0 && h.ready(), "{far}");
    }
}
