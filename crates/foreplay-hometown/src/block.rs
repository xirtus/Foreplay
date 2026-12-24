// SPDX-License-Identifier: MPL-2.0
//! One block where everything meets: a building of real parts, a car, fire and the giant.
//!
//! - The car breaks what is too weak to stop it and pays for that with speed and dents; the rest
//!   stops the car. Loose pieces bounce off it, are pushed along and dent it when they fall on it.
//! - A burning car sets the building alight, and a fire in the building cooks the car's engine.
//! - The giant's legs are walls to the car, and a foot that comes down on it flattens it.
//!
//! Buildings have Z up, cars have Y up; [`car_side`] and [`house_side`] go between them.

use bevy_math::{Quat, Vec2, Vec3};
use foreplay_gameplay::vehicle::damage::IMPACT_THRESHOLD;
use foreplay_gameplay::vehicle::{Vehicle, VehicleArchetype, VehicleInput};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

use crate::creature::{Bone, Grip};
use crate::fire::Fire;
use crate::ground::Ground;
use crate::parts::Frame;
use crate::wreck::{Limb, Wreck};

/// The step everything moves in, seconds. The car takes two of its own in it.
pub const STEP: f32 = 1.0 / 60.0;
/// How far nails, ties and mortar give before they let go, metres.
const GIVE: f32 = 0.01;
/// The front of a car folds at about this force, newtons; what holds more stays standing.
const FOLDS: f32 = 450_000.0;
/// Share of the work of breaking something that goes into the metal of the car.
const MARKS: f32 = 0.3;
/// Slower than this a car leans on a wall but breaks nothing, m/s.
const TAP: f32 = 2.0;

/// From a building's axes (Z up) to a car's (Y up).
#[must_use]
pub fn car_side(p: Vec3) -> Vec3 {
    Vec3::new(p.x, p.z, -p.y)
}

/// From a car's axes (Y up) to a building's (Z up).
#[must_use]
pub fn house_side(p: Vec3) -> Vec3 {
    Vec3::new(p.x, -p.z, p.y)
}

/// A solid box near the car, in the building's axes.
#[derive(Clone, Copy, Debug)]
struct Solid {
    part: u32,
    center: Vec3,
    turn: Quat,
    half: Vec3,
}

impl Solid {
    /// Nearest point of the box, and whether `p` is inside.
    fn nearest(&self, p: Vec3) -> (Vec3, bool) {
        let q = self.turn.inverse() * (p - self.center);
        let c = q.clamp(-self.half, self.half);
        (self.center + self.turn * c, c == q)
    }

    /// Shortest level way out for a circle at `p`.
    fn out(&self, p: Vec3, r: f32) -> Vec2 {
        let (on, inside) = self.nearest(p);
        if !inside {
            let d = (p - on).truncate();
            let far = d.length();
            // over or under it
            if (p.z - on.z).abs() > 0.02 || far >= r || far < 1e-5 {
                return Vec2::ZERO;
            }
            return d * ((r - far) / far);
        }
        let q = self.turn.inverse() * (p - self.center);
        (0..3)
            .filter_map(|k| {
                let mut axis = Vec3::ZERO;
                axis[k] = if q[k] < 0.0 { -1.0 } else { 1.0 };
                let way = (self.turn * axis).truncate();
                let flat = way.length();
                (flat > 0.5).then(|| way / flat * ((self.half[k] - q[k].abs()) / flat + r))
            })
            .min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
            .unwrap_or_default()
    }
}

/// The block as the car sees it.
struct Street<'a> {
    ground: &'a Ground,
    solids: &'a [Solid],
    bones: &'a [Bone],
}

impl WorldQuery for Street<'_> {
    fn height(&self, x: f32, z: f32) -> f32 {
        self.ground.height(x, -z)
    }

    fn blocked(&self, p: Vec3, r: f32) -> bool {
        self.push_out(p, r) != Vec2::ZERO
    }

    fn push_out(&self, p: Vec3, r: f32) -> Vec2 {
        let q = house_side(p);
        let walls = self.solids.iter().map(|s| s.out(q, r));
        let legs = self.bones.iter().filter(|b| b.solid).map(|b| {
            let ab = b.b - b.a;
            let t = ((q - b.a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            let (on, wide) = (b.a + ab * t, b.ra + (b.rb - b.ra) * t + r);
            let d = q - on;
            let far = d.length();
            if far < wide { d.truncate().normalize_or(Vec2::X) * (wide - far) } else { Vec2::ZERO }
        });
        let most = walls.chain(legs).max_by(|a, b| a.length_squared().total_cmp(&b.length_squared())).unwrap_or_default();
        Vec2::new(most.x, -most.y)
    }

    fn surface(&self, _: f32, _: f32) -> Surface {
        Surface::Asphalt
    }

    fn water(&self, _: f32, _: f32, _: f32) -> Option<WaterSample> {
        None
    }
}

/// See the module's words.
pub struct Block {
    pub wreck: Wreck,
    pub fire: Fire,
    pub car: Vehicle,
    pub ground: Ground,
    pub time: f32,
    /// Parts the car has broken out so far.
    pub smashed: usize,
    movers: Vec<usize>,
    giant: Option<(Grip, Vec<Bone>)>,
    /// Seconds until the burning car lights what is near it again.
    lick: f32,
    /// Heat of the flames on the car, kW a square metre.
    glare: f32,
    solids: Vec<Solid>,
    /// What the parts broken lately cost the car: newton seconds, where and which way, both times that.
    blow: (f32, Vec3, Vec3),
}

impl std::fmt::Debug for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Block").field("time", &self.time).field("smashed", &self.smashed).finish_non_exhaustive()
    }
}

/// The car's body as three thick bars lengthwise, in the building's axes.
fn bars(car: &Vehicle) -> [Limb; 3] {
    let [x, y, z] = car.spec.half_extents;
    let radius = y.min(x * 0.5);
    [-1.0, 0.0, 1.0].map(|k| {
        let end = |s: f32| house_side(car.pos + car.rot * Vec3::new(k * (x - radius), 0.0, s * (z - radius)));
        Limb { a: end(-1.0), b: end(1.0), radius }
    })
}

impl Block {
    /// A building on its ground and a parked car at `at`, looking along `way` (building's axes).
    #[must_use]
    pub fn new(frame: Frame, ground: Ground, car: VehicleArchetype, at: Vec2, way: Vec2) -> Self {
        Self::with_car(frame, ground, |at, yaw, street| Vehicle::new(car, at, yaw, street), at, way)
    }

    /// The same with a car of your own making, for example [`Vehicle::from_parts`]: that one folds
    /// and dents part by part.
    #[must_use]
    pub fn with_car(frame: Frame, ground: Ground, car: impl FnOnce(Vec3, f32, &dyn WorldQuery) -> Vehicle, at: Vec2, way: Vec2) -> Self {
        let mut wreck = Wreck::new(frame, ground.clone(), STEP);
        let street = Street { ground: &ground, solids: &[], bones: &[] };
        let to = car_side(way.extend(0.0));
        let mut car = car(car_side(at.extend(ground.height(at.x, at.y) + 1.0)), to.x.atan2(to.z), &street);
        car.occupied = true;
        let movers = bars(&car).map(|l| wreck.add_mover(l)).to_vec();
        Self { fire: Fire::new(&wreck), wreck, car, ground, time: 0.0, smashed: 0, movers, giant: None, lick: 0.0, glare: 0.0, solids: Vec::new(), blow: Default::default() }
    }

    /// Where the giant's bones are now; the first call brings it in.
    pub fn giant(&mut self, bones: Vec<Bone>) {
        match &mut self.giant {
            None => self.giant = Some((Grip::new(&mut self.wreck, &bones), bones)),
            Some((grip, old)) => {
                grip.follow(&mut self.wreck, &bones);
                if self.car.shell().is_some() {
                    let at = self.car.pos;
                    trample(&mut self.car, self.ground.height(at.x, -at.z), old, &bones);
                } else {
                    stomp(&mut self.car, old, &bones);
                }
                *old = bones;
            }
        }
    }

    /// Moves everything one [`STEP`] on.
    pub fn step(&mut self, drive: &VehicleInput) {
        self.look_round();
        for _ in 0..2 {
            self.ram(STEP * 0.5);
            let bones = self.giant.as_ref().map_or(&[][..], |g| &g.1);
            self.car.step_120hz(drive, &Street { ground: &self.ground, solids: &self.solids, bones });
        }
        for (&n, l) in self.movers.iter().zip(bars(&self.car)) {
            self.wreck.move_limb(n, l.a, l.b);
        }
        self.wreck.step(Vec3::ZERO);
        self.hail();
        self.heat();
        self.time += STEP;
    }

    /// Finds the standing parts the car could touch in this step.
    fn look_round(&mut self) {
        let at = house_side(self.car.pos);
        let reach = Vec3::from(self.car.spec.half_extents).length() + 1.0 + self.car.vel.length() * STEP;
        self.solids.clear();
        for (i, p) in self.wreck.parts.iter().enumerate() {
            if self.wreck.stands(i as u32) && (p.center - at).abs().max_element() < reach + p.half.length() {
                let s = Solid { part: i as u32, center: p.center, turn: p.rotation, half: p.half };
                if s.nearest(at).0.distance(at) < reach {
                    self.solids.push(s);
                }
            }
        }
    }

    /// Breaks what the car runs into in the next `dt` seconds and cannot stop it.
    fn ram(&mut self, dt: f32) {
        let mass = self.car.spec.mass_kg;
        let start = self.car.vel;
        if start.length() < TAP {
            return;
        }
        let half = Vec3::from(self.car.spec.half_extents) + 0.30;
        let (pos, back) = (self.car.pos + start * dt, self.car.rot.inverse());
        let mut hit = Vec::new();
        // where it was struck, which way and how hard, for a car that bends part by part
        let mut dents: Vec<(Vec3, Vec3, f32)> = Vec::new();
        self.solids.retain(|s| {
            // nearest point to the car's middle, then to that point of its body
            let mut on = s.nearest(house_side(pos)).0;
            let mut local = Vec3::ZERO;
            for _ in 0..3 {
                local = (back * (car_side(on) - pos)).clamp(-half, half);
                on = s.nearest(house_side(pos + self.car.rot * local)).0;
            }
            let there = pos + self.car.rot * local;
            if car_side(on).distance(there) > 0.02 {
                return true;
            }
            let v = self.car.vel;
            // only what it drives towards
            let way = (car_side(on) - self.car.pos).with_y(0.0).normalize_or_zero();
            let toward = v.dot(way);
            if toward < TAP {
                return true;
            }
            let own = self.wreck.weight(s.part);
            let holds = self.wreck.strength(s.part);
            // the work of tearing it off, as lost speed, and the push that takes it along
            let work = 2.0 * holds * GIVE / mass;
            if holds > FOLDS || work > toward * toward * 0.9 {
                return true;
            }
            let cost = mass * (toward - (toward * toward - work).sqrt()) + own * toward;
            if cost > mass * toward * 0.7 {
                return true;
            }
            let push = v.normalize_or_zero() * cost;
            if self.car.crashing() {
                self.car.shoved(there, -push);
            }
            self.car.vel -= push / mass;
            // off centre it turns the car
            let arm = there - self.car.pos;
            self.car.ang.y -= arm.cross(push).y / (mass * (half.x * half.x + half.z * half.z) / 3.0);
            // boards that come together leave one mark
            let joules = cost * toward * MARKS;
            match dents.iter_mut().find(|d| d.0.distance_squared(there) < 0.16) {
                Some(d) => d.2 += joules,
                None => dents.push((there, -way, joules)),
            }
            self.blow.0 += cost;
            self.blow.1 += local * cost;
            self.blow.2 -= back * way * cost;
            hit.push((s.part, house_side(v) * 0.75 + Vec3::Z * 0.4));
            false
        });
        // one wall is one blow to the car, however many boards it has
        let (sum, place, way) = self.blow;
        for (at, way, joules) in dents {
            dent(&mut self.car, at, way, joules);
        }
        if sum > 0.0 && (hit.is_empty() || sum > 2.0 * IMPACT_THRESHOLD) {
            let spec = self.car.spec;
            self.car.damage.apply_impact(place / sum, way.normalize_or_zero(), sum, &spec);
            self.blow = Default::default();
        }
        self.smashed += hit.len();
        if !hit.is_empty() {
            self.wreck.knock(&hit);
        }
    }

    /// Loose pieces that hit the car.
    fn hail(&mut self) {
        let (mass, spec, back) = (self.car.spec.mass_kg, self.car.spec, self.car.rot.inverse());
        let half = Vec3::from(spec.half_extents) + 0.15;
        for i in 0..self.wreck.parts.len() as u32 {
            let p = &self.wreck.parts[i as usize];
            let local = back * (car_side(p.center) - self.car.pos);
            if self.wreck.gone[i as usize] || self.wreck.stands(i) || local.abs().cmpgt(half + p.half.min_element()).any() {
                continue;
            }
            let v = car_side(self.wreck.velocity(i)) - self.car.vel;
            let inward = -v.dot(self.car.rot * local.normalize_or_zero());
            let own = self.wreck.weight(i);
            if inward < 2.0 || own < 2.0 {
                continue;
            }
            let at = self.car.pos + self.car.rot * local.clamp(-half, half);
            if self.car.crashing() {
                self.car.shoved(at, v * own);
            }
            self.car.vel += v * (own / (mass + own));
            dent(&mut self.car, at, v.normalize_or_zero(), 0.5 * own * inward * inward);
            self.car.damage.apply_impact(local.clamp(-half, half), back * v.normalize_or_zero(), own * inward, &spec);
        }
    }

    /// Fire goes from the car to the building and back.
    fn heat(&mut self) {
        let at = house_side(self.car.pos);
        self.lick -= STEP;
        if self.lick <= 0.0 {
            self.lick = 0.5;
            if self.car.burning {
                let long = self.car.spec.half_extents[2];
                self.fire.light(&self.wreck, at + Vec3::Z * 0.6, long + 1.0);
            }
            self.glare = self.glare_at(at + Vec3::Z * 0.5);
        }
        let changed = self.wreck.take_changed();
        self.fire.moved(&self.wreck, &changed);
        self.fire.step(&mut self.wreck, STEP);
        // hoses, oil and wiring burn soon in air that hot, and slowly in the glare of flames
        let air = self.fire.air(at + Vec3::Z * 0.5);
        let harm = (air - 250.0).max(0.0) * 0.25 + (self.glare - 10.0).max(0.0);
        self.car.engine_health = (self.car.engine_health - harm * STEP).max(0.0);
    }

    /// Heat that burning parts within 12 m throw on a place, kW a square metre.
    fn glare_at(&self, at: Vec3) -> f32 {
        let near = self.fire.touched().filter(|&i| self.fire.burning(i as usize) && !self.wreck.gone[i as usize]);
        let sum: f32 = near
            .map(|i| &self.wreck.parts[i as usize])
            .filter_map(|p| {
                let far = p.center.distance_squared(at);
                let h = p.half;
                // its largest side, seen from the front
                let side = 4.0 * (h.x * h.y).max(h.y * h.z).max(h.x * h.z);
                (far < 144.0).then(|| side / (std::f32::consts::PI * far.max(1.0)))
            })
            .sum();
        // flames cover each other, so more than all round is not possible
        sum.min(1.0) * 90.0
    }

    /// The giant's bones, if it is here.
    #[must_use]
    pub fn bones(&self) -> &[Bone] {
        self.giant.as_ref().map_or(&[], |g| &g.1)
    }
}

/// Bends the metal of a car made of parts where something struck it.
fn dent(car: &mut Vehicle, at: Vec3, way: Vec3, joules: f32) {
    if car.shell().is_some() && !car.crashing() && joules > 15.0 {
        // from well outside, and no more than a thing that breaks can give to one place
        car.struck(at - way * 1.2, way, 2.6, 0.16, joules.min(2500.0), 0.0);
    }
}

/// A limb of the giant on a car made of parts: every node of it that is inside the limb is pushed out.
fn trample(car: &mut Vehicle, ground: f32, old: &[Bone], now: &[Bone]) {
    for (o, b) in old.iter().zip(now).filter(|(_, b)| b.solid) {
        let (a, ab) = (car_side(b.a), car_side(b.b) - car_side(b.a));
        let (oa, oab) = (car_side(o.a), car_side(o.b) - car_side(o.a));
        let near = |p: Vec3| ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
        let reach = Vec3::from(car.spec.half_extents).length() + 1.0;
        if (a + ab * near(car.pos)).distance(car.pos) > reach + b.ra.max(b.rb) {
            continue;
        }
        car.crushed(ground, |p| {
            let t = near(p);
            let on = a + ab * t;
            let wide = b.ra + (b.rb - b.ra) * t;
            let out = (p - on).try_normalize()?;
            // a car on the ground is pressed down by it, never up into it
            let out = if out.y < 0.0 || on.y > p.y { out } else { out.with_y(0.0).try_normalize()? };
            (p.distance_squared(on) < wide * wide).then(|| (on + out * wide, out, (on - oa - oab * t) / STEP))
        });
    }
}

/// A limb of the giant that comes down on the car or sweeps it away.
fn stomp(car: &mut Vehicle, old: &[Bone], now: &[Bone]) {
    let (spec, back) = (car.spec, car.rot.inverse());
    let half = Vec3::from(spec.half_extents);
    for (o, b) in old.iter().zip(now).filter(|(_, b)| b.solid) {
        let (a, ab) = (car_side(b.a), car_side(b.b) - car_side(b.a));
        let mut on = a;
        let mut t = 0.0;
        for _ in 0..3 {
            let local = (back * (on - car.pos)).clamp(-half, half);
            t = ((car.pos + car.rot * local - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            on = a + ab * t;
        }
        let local = (back * (on - car.pos)).clamp(-half, half);
        let near = car.pos + car.rot * local;
        let deep = b.ra + (b.rb - b.ra) * t - near.distance(on);
        if deep <= 0.0 {
            continue;
        }
        let v = (on - (car_side(o.a) + (car_side(o.b) - car_side(o.a)) * t)) / STEP;
        let way = (near - on).normalize_or(Vec3::NEG_Y);
        let fast = (v - car.vel).dot(way);
        if fast <= 0.5 {
            continue;
        }
        // it weighs a hundred cars, so the car takes on its speed; the ground takes the rest
        car.damage.apply_impact(local, back * way, spec.mass_kg * fast * (1.0 + 4.0 * (-way.y).max(0.0)), &spec);
        let sweep = way.with_y(way.y.max(0.0));
        car.vel += sweep * fast;
        car.engine_health = (car.engine_health - 60.0 * fast * (-way.y).max(0.0)).max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature::Hide;
    use crate::frame::{Detail, build};
    use crate::layout::{Brief, plan};
    use crate::model::Usage;

    /// A wooden house and a car `away` metres in front of its left wall, heading for it at `speed`.
    fn block(away: f32, speed: f32) -> (Block, f32) {
        let b = plan(&Brief::new(Usage::House));
        let (lo, hi, _) = b.extent();
        let (left, line) = (lo[0] as f32, (lo[1] + hi[1]) as f32 * 0.5);
        let frame = build(&b, Detail::for_building(&b));
        let mut s = Block::new(frame, Ground::around(&b), VehicleArchetype::ApexGT, Vec2::new(left - away, line), Vec2::X);
        s.car.vel = car_side(Vec3::X * speed);
        (s, left)
    }

    fn run(s: &mut Block, seconds: f32, drive: &VehicleInput) {
        for _ in 0..(seconds / STEP) as usize {
            s.step(drive);
        }
    }

    #[test]
    fn a_fast_car_breaks_a_wooden_wall_and_pays_for_it() {
        let (mut s, left) = block(6.0, 22.0);
        run(&mut s, 1.5, &VehicleInput::default());
        let at = house_side(s.car.pos);
        let nose = at.x + s.car.spec.half_extents[2] - left;
        println!("{} parts smashed, nose {nose:.1} m past the wall at {:.1} m/s, dents {:?}", s.smashed, s.car.vel.length(), s.car.damage.zones);
        assert!(s.smashed > 5, "{}", s.smashed);
        assert!(nose > 0.8, "it is inside: {at}");
        assert!(s.car.vel.length() < 16.0, "{}", s.car.vel);
        assert!(s.car.damage.zones.iter().any(|z| *z > 0.02));
    }

    #[test]
    fn a_slow_car_only_leans_on_the_wall() {
        let (mut s, left) = block(4.0, 1.5);
        run(&mut s, 3.0, &VehicleInput { throttle: 0.06, ..Default::default() });
        println!("{} smashed, nose at {:.2}", s.smashed, house_side(s.car.pos).x + s.car.spec.half_extents[2] - left);
        assert_eq!(s.smashed, 0);
        assert!(house_side(s.car.pos).x < left);
    }

    #[test]
    fn a_burning_car_sets_the_house_alight() {
        let (mut s, _) = block(2.9, 0.0);
        run(&mut s, 0.5, &VehicleInput { handbrake: true, ..Default::default() });
        assert_eq!(s.fire.touched().count(), 0);
        s.car.engine_health = 0.0;
        s.car.burning = true;
        run(&mut s, 2.0, &VehicleInput { handbrake: true, ..Default::default() });
        assert!(s.fire.touched().count() > 0);
    }

    #[test]
    fn a_burning_house_cooks_the_engine() {
        let (mut s, left) = block(2.6, 0.0);
        let hold = VehicleInput { handbrake: true, ..Default::default() };
        run(&mut s, 0.5, &hold);
        let new = s.car.engine_health;
        let at = house_side(s.car.pos);
        s.fire.light(&s.wreck, Vec3::new(left, at.y, 1.5), 3.0);
        run(&mut s, 12.0, &hold);
        println!("engine {new:.0} to {:.0}, glare {:.0}, air {:.0} C", s.car.engine_health, s.glare, s.fire.air(house_side(s.car.pos) + Vec3::Z * 0.5));
        assert!(s.car.engine_health < new - 50.0);
    }

    #[test]
    fn a_giant_foot_flattens_the_car() {
        let (mut s, _) = block(12.0, 0.0);
        let at = house_side(s.car.pos);
        let foot = |z: f32| vec![Bone { a: at + Vec3::Z * z, b: at + Vec3::Z * (z + 6.0), ra: 1.0, rb: 1.0, hide: Hide::Plates, solid: true }];
        for k in 0..40 {
            s.giant(foot((6.0 - 0.15 * k as f32).max(1.0)));
            s.step(&VehicleInput::default());
        }
        println!("engine {:.0}, dents {:?}", s.car.engine_health, s.car.damage.zones);
        assert!(s.car.engine_health < 700.0);
        assert!(s.car.damage.zones.iter().any(|z| *z > 0.1));
        assert!(s.car.pos.is_finite() && s.car.pos.y < 3.0, "{}", s.car.pos);
    }

    /// A car made of its real parts, `away` metres in front of the wall.
    fn real(away: f32, speed: f32) -> (Block, f32) {
        let b = plan(&Brief::new(Usage::House));
        let (lo, hi, _) = b.extent();
        let (left, line) = (lo[0] as f32, (lo[1] + hi[1]) as f32 * 0.5);
        let car = foreplay_crumple::CARS.iter().find(|c| c.name == "poplin").unwrap();
        let pattern = std::sync::Arc::new(foreplay_crumple::live::Pattern::new(car));
        let make = |at, yaw, street: &dyn WorldQuery| Vehicle::from_parts(pattern, at, yaw, street);
        let mut s = Block::with_car(build(&b, Detail::for_building(&b)), Ground::around(&b), make, Vec2::new(left - away, line), Vec2::X);
        s.car.vel = car_side(Vec3::X * speed);
        (s, left)
    }

    fn bent(s: &Block) -> f32 {
        let shell = s.car.shell().unwrap();
        let new = shell.pattern().skin.points.iter().map(|p| *p - shell.origin());
        shell.skin(s.car.pos, s.car.rot).0.iter().zip(new).map(|(a, b)| a.distance(b)).fold(0.0, f32::max)
    }

    #[test]
    fn a_real_car_goes_into_the_house_and_comes_out_dented() {
        let (mut s, left) = real(6.0, 22.0);
        run(&mut s, 1.5, &VehicleInput::default());
        let nose = house_side(s.car.pos).x + s.car.spec.half_extents[2] - left;
        println!("{} parts smashed, nose {nose:.1} m past the wall at {:.1} m/s, bent {:.2} m, {} scraps", s.smashed, s.car.vel.length(), bent(&s), s.car.shell().unwrap().scraps.len());
        assert!(s.smashed > 5, "{}", s.smashed);
        assert!(nose > 0.8, "{nose}");
        assert!(s.car.vel.length() < 16.0, "{}", s.car.vel);
        assert!(bent(&s) > 0.02);
    }

    #[test]
    fn a_giant_foot_crushes_a_real_car() {
        let (mut s, _) = real(8.0, 0.0);
        run(&mut s, 0.5, &VehicleInput { handbrake: true, ..Default::default() });
        let at = house_side(s.car.pos);
        // the highest metal under the middle of the foot
        let top = |s: &Block| s.car.shell().unwrap().skin(s.car.pos, s.car.rot).0.iter().map(|p| s.car.pos + s.car.rot * *p).filter(|p| house_side(*p).truncate().distance(at.truncate() + Vec2::X * 0.3) < 0.35).map(|p| p.y).fold(f32::MIN, f32::max);
        let roof = top(&s);
        let foot = |z: f32| vec![Bone { a: at + Vec3::new(0.3, 0.0, z), b: at + Vec3::new(0.3, 0.0, z + 8.0), ra: 1.0, rb: 1.4, hide: Hide::Plates, solid: true }];
        for k in 0..60 {
            s.giant(foot((3.4 - 0.12 * k as f32).max(1.1)));
            s.step(&VehicleInput::default());
        }
        let now = top(&s);
        println!("roof from {roof:.2} to {now:.2} m, bent {:.2} m", bent(&s));
        assert!(now < roof - 0.4, "{roof} {now}");
        assert!(s.car.pos.is_finite() && s.car.pos.y < 3.0, "{}", s.car.pos);
    }
}
