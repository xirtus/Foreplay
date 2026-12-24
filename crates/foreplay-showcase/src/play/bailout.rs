//! Out of the car, one way or another. Who wears no belt keeps going when the car stops: hard
//! enough, they go out through the windscreen, or through a side window that has burst as the car
//! rolls, tumble over hoods and road and lie there. The others climb out when their car will not
//! go on: once they have come to and it has stopped, they open the door (one that jams takes
//! longer, a car on its roof is crawled out of), walk a few steps away and look at it. From a
//! burning car they run.
//!
//! This file decides and moves; [`super::riders`] has the bodies and draws them.

use super::drive::Garage;
use super::hero::rig::{Globals, Pose, Proportions, Skeleton};
use super::ragdoll::{sitting, Physique, Ragdoll};
use super::riders::Riders;
use super::traffic::{Aboard, Traffic};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_gameplay::vehicle::damage::Pane;
use foreplay_gameplay::{Vehicle, WorldQuery};
use std::collections::HashMap;

const DT: f32 = 1.0 / 120.0;
/// From the seat to the windscreen, and to the side window (m).
const AHEAD: f32 = 0.55;
const ASIDE: f32 = 0.30;
/// Slower than this, relative to the car, the windscreen (or an airbag) stops a body, and a burst
/// side window does not let it out (m/s).
const GLASS: f32 = 8.0;
const WINDOW: f32 = 3.5;
/// Who comes down harder than this stays down (m/s).
const COLD: f32 = 10.0;
/// People outside at once; the oldest go first when nobody sees them.
const MOST: usize = 12;

/// Somebody without a belt in a car that is crashing: how fast they are going, and how far they
/// have slid from the seat, in the frame of the car.
#[derive(Clone, Copy, Debug)]
struct Loose {
    vel: Vec3,
    slid: Vec3,
}

/// What is known of a car and whoever drives it.
#[derive(Clone, Copy, Debug, Default)]
struct Watch {
    vel: Vec3,
    loose: Option<Loose>,
    /// For how long they have wanted out (s).
    wants: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doing {
    /// In the air, down, or getting up.
    Tumbles,
    ClimbsOut,
    Walks,
    Watches,
}

/// Somebody who was in a car.
#[derive(Clone, Debug)]
pub struct Person {
    pub car: usize,
    pub feet: Vec3,
    pub yaw: f32,
    pub speed: f32,
    pub phys: Physique,
    pub doing: Doing,
    /// Thrown out, not climbed.
    pub thrown: bool,
    /// Where they walk to, and how fast they can.
    to: Vec3,
    pace: f32,
    since: f32,
    skeleton: Box<(Skeleton, Globals)>,
}

impl Person {
    pub fn out_cold(&self) -> bool {
        self.phys.ragdoll.as_ref().is_some_and(|r| r.impact > COLD)
    }
}

#[derive(Debug, Default)]
pub struct Bailout {
    pub people: Vec<Person>,
    watch: HashMap<usize, Watch>,
}

impl Bailout {
    /// One tick after the cars have moved.
    pub fn step(&mut self, garage: &mut Garage, traffic: &mut Traffic, riders: Option<&Riders>, world: &dyn WorldQuery, cam: Vec3, t: f32) {
        let aboard: Vec<Aboard> = traffic.aboard().collect();
        for a in aboard {
            let Some(car) = garage.cars.get(a.car).filter(|c| c.cockpit().is_some()) else { continue };
            let w = self.watch.entry(a.car).or_insert(Watch { vel: car.vel, ..Watch::default() });
            let was = std::mem::replace(&mut w.vel, car.vel);
            if let Some((pane, vel)) = flies(w, a, car, was) {
                let body = body(riders, a.car, car, vel);
                garage.cars[a.car].burst(pane);
                self.add(a.car, body, |p| (p.thrown, p.doing) = (true, Doing::Tumbles), cam);
                traffic.leaves(a.car);
                continue;
            }
            let burns = car.burning || car.wrecked;
            let stuck = a.stranded || car.bay.as_ref().is_some_and(|b| !b.runs() || !b.drives());
            let still = !car.crashing() && car.vel.length() < 0.4 && car.ang.length() < 0.4;
            w.wants = if stuck && still && a.awake { w.wants + DT } else { 0.0 };
            if w.wants < if burns { 0.3 } else { 1.5 } {
                continue;
            }
            let Some(way) = way_out(garage, a.car, world) else { continue };
            // the hand goes to the handle first
            let car = &mut garage.cars[a.car];
            let opens = way.door.is_none_or(|d| car.shell().is_some_and(|s| s.door_is_open(d)) || car.open_door(d, true));
            if opens && way.door.is_some() && w.wants < if burns { 0.6 } else { 2.1 } {
                continue;
            }
            let crawls = car.up().y < 0.3;
            let dur = if burns { 1.6 } else { 2.4 } + if opens && way.door.is_some() { 0.0 } else { 1.0 } + if crawls { 1.0 } else { 0.0 };
            let from = body(riders, a.car, car, Vec3::ZERO);
            let far = if burns { 14.0 } else { 4.0 };
            let (feet, out) = (way.feet, way.out);
            self.add(
                a.car,
                from,
                |p| {
                    let (sk, _) = &*p.skeleton;
                    let seated = p.phys.ragdoll.take().expect("just put there");
                    p.yaw = out.x.atan2(out.z);
                    p.phys.climb(sk, &seated, feet, p.yaw, dur, crawls);
                    (p.feet, p.doing, p.pace, p.to) = (feet, Doing::ClimbsOut, if burns { 3.2 } else { 1.05 }, feet + out * far);
                },
                cam,
            );
            traffic.leaves(a.car);
        }
        for k in 0..self.people.len() {
            let others: Vec<Vec3> = self.people.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, p)| p.feet).collect();
            self.people[k].step(garage, world, &others, t);
        }
    }

    fn add(&mut self, car: usize, (sk, body): (Skeleton, Ragdoll), set: impl FnOnce(&mut Person), cam: Vec3) {
        if self.people.len() >= MOST {
            let far = (0..self.people.len()).max_by(|a, b| self.people[*a].feet.distance(cam).total_cmp(&self.people[*b].feet.distance(cam)));
            self.people.remove(far.unwrap_or(0));
        }
        let stands = Globals::solve(&sk, &Pose::default());
        let mut phys = Physique::default();
        let feet = body.pelvis();
        phys.fall(body);
        let mut p = Person { car, feet, yaw: 0.0, speed: 0.0, phys, doing: Doing::Tumbles, thrown: false, to: feet, pace: 0.8, since: 0.0, skeleton: Box::new((sk, stands)) };
        set(&mut p);
        self.people.push(p);
    }

    /// Where the driver of this car is, once out of it.
    pub fn whereabouts(&self, car: usize) -> Option<Vec3> {
        self.people.iter().find(|p| p.car == car).map(|p| p.phys.ragdoll.as_ref().map_or(p.feet + Vec3::Y * 0.8, |r| r.pelvis()))
    }

    pub fn positions(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.people.iter().map(|p| p.feet)
    }
}

/// The body in this car as it sits there, going at `vel`.
fn body(riders: Option<&Riders>, i: usize, car: &Vehicle, vel: Vec3) -> (Skeleton, Ragdoll) {
    let place = Mat4::from_rotation_translation(car.rot, car.pos);
    if let Some((sk, g, at)) = riders.and_then(|r| r.sits(i)) {
        let body = Ragdoll::from_pose(sk, &g, place * at, vel);
        return (sk.clone(), body);
    }
    let sk = Skeleton::new(Proportions::andreas());
    let hip = car.cockpit().map_or(Vec3::ZERO, |c| c.hip);
    let g = Globals::solve(&sk, &sitting(&sk));
    let body = Ragdoll::from_pose(&sk, &g, place * Mat4::from_translation(hip), vel);
    (sk, body)
}

/// Does the crash throw them out? Through which pane, and how fast they are then going.
fn flies(w: &mut Watch, a: Aboard, car: &Vehicle, was: Vec3) -> Option<(Pane, Vec3)> {
    if a.belt || !(car.crashing() || car.ang.length() > 2.5) {
        w.loose = None;
        return None;
    }
    let c = car.cockpit()?;
    let l = w.loose.get_or_insert(Loose { vel: was, slid: Vec3::ZERO });
    // the seat itself goes round with a car that rolls
    let seat = car.vel + car.ang.cross(car.rot * c.hip);
    let back = car.rot.inverse();
    let rel = back * (l.vel - seat);
    l.slid += rel * DT;
    let side = c.hip.x.signum();
    let out = |rel: Vec3, stops: f32, lift: f32| {
        let left = (1.0 - (stops / rel.length()).powi(2)).max(0.0).sqrt();
        seat + car.rot * (rel * left + Vec3::Y * lift)
    };
    if l.slid.z > AHEAD && rel.z > 0.0 {
        if rel.z > GLASS {
            // up over the wheel and the slope of the hood
            return Some((Pane::Windshield, out(rel, GLASS, 0.16 * rel.z)));
        }
        // the wheel holds them
        w.loose = Some(Loose { vel: seat, slid: Vec3::ZERO });
    } else if side * l.slid.x > ASIDE && side * rel.x > 0.0 {
        let pane = if side > 0.0 { Pane::Left } else { Pane::Right };
        if side * rel.x > WINDOW && car.damage.glass[pane as usize] == foreplay_gameplay::vehicle::damage::GlassState::Shattered {
            return Some((pane, out(rel, 0.5 * WINDOW, 0.0)));
        }
        w.loose = Some(Loose { vel: seat, slid: Vec3::ZERO });
    } else if l.slid.length() > 0.8 {
        w.loose = Some(Loose { vel: seat, slid: Vec3::ZERO });
    }
    None
}

struct WayOut {
    door: Option<usize>,
    feet: Vec3,
    /// Away from the car.
    out: Vec3,
}

/// The nearer side of the car with room to stand, and the door there.
fn way_out(garage: &Garage, i: usize, world: &dyn WorldQuery) -> Option<WayOut> {
    let car = &garage.cars[i];
    let c = car.cockpit()?;
    let hip = car.pos + car.rot * c.hip;
    let across = (car.rot * Vec3::X).with_y(0.0).normalize_or(Vec3::X);
    let upright = car.up().y > 0.3;
    [c.hip.x.signum(), -c.hip.x.signum()].into_iter().find_map(|side| {
        // on its side or roof: whichever way is out from under it
        let out = across * side;
        let mut feet = hip + out * 0.5;
        // step by step until clear of the car
        for _ in 0..20 {
            if car.step_aside(feet.with_y(world.ground_below(hip) + 0.02), 0.22) == Vec3::ZERO {
                break;
            }
            feet += out * 0.08;
        }
        feet.y = world.ground_below(feet.with_y(hip.y + 0.3));
        let clear = !world.blocked(feet + Vec3::Y * 0.3, 0.25) && garage.cars.iter().enumerate().all(|(k, o)| k == i || o.pos.distance(feet) > 8.0 || o.step_aside(feet, 0.25) == Vec3::ZERO);
        (clear && (feet.y - hip.y).abs() < 1.6).then(|| WayOut { door: if upright { car.door_near(hip + out * 0.4, 0.7).filter(|d| car.shell().is_some_and(|s| s.doors()[*d].name.contains("door"))) } else { None }, feet, out })
    })
}

/// How far a point has to go to be out of a car, and how fast the car is going there: a box up to
/// the hood, and one for the cabin.
fn inside(car: &Vehicle, p: Vec3, r: f32) -> Option<(Vec3, Vec3)> {
    let q = car.rot.inverse() * (p - car.pos);
    let [hx, hy, hz] = car.spec.half_extents;
    let roof = hy + car.spec.cabin_height_m;
    let boxes = [(Vec3::new(-hx, -hy, -hz), Vec3::new(hx, hy, hz)), (Vec3::new(-0.8 * hx, hy, -0.55 * hz), Vec3::new(0.8 * hx, roof, 0.2 * hz))];
    boxes.into_iter().find_map(|(lo, hi)| {
        let (lo, hi) = (lo - Vec3::splat(r), hi + Vec3::splat(r));
        if q.cmplt(lo).any() || q.cmpgt(hi).any() {
            return None;
        }
        // (nobody is pushed down through the floor)
        let ways = [Vec3::X * (hi.x - q.x), Vec3::X * (lo.x - q.x), Vec3::Y * (hi.y - q.y), Vec3::Z * (hi.z - q.z), Vec3::Z * (lo.z - q.z)];
        let by = ways.into_iter().min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))?;
        Some((car.rot * by, car.vel + car.ang.cross(p - car.pos)))
    })
}

impl Person {
    fn step(&mut self, garage: &Garage, world: &dyn WorldQuery, others: &[Vec3], t: f32) {
        self.since += DT;
        let fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        let place = Mat4::from_rotation_translation(Quat::from_rotation_y(self.yaw), self.feet);
        let (sk, stands) = &*self.skeleton;
        let cold = self.out_cold();
        let o = self.phys.step(self.feet, fwd * self.speed, self.yaw, world, t, Some((sk, stands, place)), cold);
        if let Some(r) = self.phys.ragdoll.as_mut() {
            let near: Vec<&Vehicle> = garage.cars.iter().enumerate().filter(|(i, c)| c.pos.distance_squared(r.pelvis()) < 49.0 && (*i != self.car || !self.thrown || self.since > 0.3)).map(|x| x.1).collect();
            r.keep_out(|p, rad| near.iter().find_map(|c| inside(c, p, rad)));
        }
        if o.down || o.stood_up {
            if let Some((p, y)) = o.feet {
                (self.feet, self.yaw) = (p, y);
            }
            self.speed = 0.0;
            if o.fell {
                self.doing = Doing::Tumbles;
            }
            if o.stood_up {
                // away from the car, or on along the way out of it
                if self.doing == Doing::Tumbles {
                    let from = garage.cars.get(self.car).map_or(self.feet - fwd, |c| c.pos);
                    self.to = self.feet + (self.feet - from).with_y(0.0).normalize_or(fwd) * 2.0;
                }
                self.doing = Doing::Walks;
                self.since = 0.0;
            }
            return;
        }
        let car = garage.cars.get(self.car);
        let mut want = 0.0;
        let mut face = self.yaw;
        match self.doing {
            Doing::Walks => {
                let to = (self.to - self.feet).with_y(0.0);
                if to.length() < 0.3 || self.since > 12.0 {
                    self.doing = Doing::Watches;
                } else {
                    face = to.x.atan2(to.z);
                    want = self.pace;
                }
            }
            _ => {
                if let Some(c) = car {
                    let to = c.pos - self.feet;
                    face = to.x.atan2(to.z);
                    // it has caught fire after all
                    if c.burning && !c.wrecked && to.length() < 10.0 {
                        self.to = self.feet - to.with_y(0.0).normalize_or(fwd) * 10.0;
                        (self.pace, self.doing, self.since) = (3.2, Doing::Walks, 0.0);
                    }
                }
            }
        }
        let turn = (face - self.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        self.yaw += turn.clamp(-3.0 * DT, 3.0 * DT);
        want *= (1.0 - turn.abs() / 1.2).max(0.0);
        self.speed += (want - self.speed).clamp(-4.0 * DT, 2.0 * DT);
        let fwd = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos());
        let mut next = self.feet + (fwd * self.speed + o.push) * DT;
        let here = self.feet;
        for c in garage.cars.iter().filter(|c| c.pos.distance_squared(here) < 64.0) {
            let aside = c.step_aside(next, 0.22);
            next += aside;
            // a car stands where they were going
            if aside != Vec3::ZERO && self.doing == Doing::Walks && self.to.distance(next) < 2.0 {
                self.doing = Doing::Watches;
            }
        }
        for p in others {
            let gap = (next - *p).with_y(0.0);
            if gap.length() < 0.6 {
                next += gap.normalize_or(Vec3::X) * (0.6 - gap.length()) * 0.5;
            }
        }
        if world.blocked(next + Vec3::Y * 0.3, 0.25) {
            if self.doing == Doing::Walks {
                self.doing = Doing::Watches;
            }
            return;
        }
        self.feet = next.with_y(world.ground_below(next + Vec3::Y * 0.5));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::drive::parts::shell_named;
    use crate::play::world::{test_layout, IslandWorld};

    /// Two cars meet at this speed (km/h); what became of the people after `secs`.
    fn meet(kmh: f32, secs: f32) -> (Garage, Bailout) {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut garage = Garage::new();
        for n in ["denim", "poplin", "poplin", "denim"] {
            garage.push(Vehicle::from_parts(shell_named(n), lay.town.plaza, 0.0, &world), [1.0; 4]);
        }
        let (mut traffic, mut out) = (Traffic::new(lay), Bailout::default());
        traffic.head_on(&mut garage, &world, kmh, 0.4);
        let cam = garage.cars[0].pos;
        for k in 0..(secs / DT) as usize {
            let t = k as f32 * DT;
            let near: Vec<Vec3> = out.positions().collect();
            traffic.step(DT, &mut garage, &world, None, cam, &near);
            garage.step_120hz(None, &world);
            let was: Vec<_> = out.people.iter().map(|p| p.doing).collect();
            out.step(&mut garage, &mut traffic, None, &world, cam, t);
            for (i, p) in out.people.iter().enumerate() {
                assert!(p.feet.is_finite());
                if std::env::var_os("SHOW").is_some() && k % 60 == 0 {
                    let r = p.phys.ragdoll.as_ref();
                    println!("{t:5.2} s: car {} at {:.2} {:?} speed {:.2} to go {:.2} impact {:.1} hips {:.2}", p.car, p.feet - garage.cars[p.car].pos, p.doing, p.speed, p.to.distance(p.feet), r.map_or(0.0, |r| r.impact), r.map_or(Vec3::ZERO, |r| r.pelvis() - garage.cars[p.car].pos));
                }
                if was.get(i) != Some(&p.doing) {
                    let from = garage.cars[p.car].pos;
                    println!("{t:5.2} s: from car {} {:?}, {:.1} m from it, hit {:.1} m/s", p.car, p.doing, p.feet.distance(from), p.phys.ragdoll.as_ref().map_or(0.0, |r| r.impact));
                }
            }
        }
        (garage, out)
    }

    #[test]
    fn who_wears_no_belt_flies_and_the_others_climb_out() {
        let (garage, out) = meet(95.0, 25.0);
        let thrown = out.people.iter().find(|p| p.thrown).expect("the one who nodded off wore no belt");
        assert_eq!(thrown.car, 1);
        assert!(thrown.feet.distance(garage.cars[1].pos) > 2.0);
        assert!(out.people.iter().any(|p| !p.thrown), "somebody climbs out");
        for p in &out.people {
            assert!(p.thrown || matches!(p.doing, Doing::Walks | Doing::Watches), "{:?}", p.doing);
            // nobody stands or lies in a car
            for c in &garage.cars {
                assert!(p.phys.is_ragdoll() || c.step_aside(p.feet, 0.05) == Vec3::ZERO, "in the car: {}", p.feet - c.pos);
            }
        }
    }

    #[test]
    fn one_crawls_from_a_car_on_its_roof_and_runs_from_a_burning_one() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut garage = Garage::new();
        for n in ["denim", "poplin"] {
            garage.push(Vehicle::from_parts(shell_named(n), lay.town.plaza, 0.0, &world), [1.0; 4]);
        }
        let (mut traffic, mut out) = (Traffic::new(lay), Bailout::default());
        // far apart, standing
        traffic.head_on(&mut garage, &world, 0.1, 30.0);
        let roof = &mut garage.cars[0];
        (roof.rot, roof.vel) = (roof.rot * Quat::from_rotation_z(std::f32::consts::PI), Vec3::ZERO);
        roof.pos.y += 0.6;
        garage.cars[1].burning = true;
        let cam = garage.cars[0].pos;
        for k in 0..120 * 12 {
            traffic.step(DT, &mut garage, &world, None, cam, &[]);
            garage.step_120hz(None, &world);
            out.step(&mut garage, &mut traffic, None, &world, cam, k as f32 * DT);
        }
        let of = |car: usize| out.people.iter().find(|p| p.car == car).map(|p| (p.doing, p.feet.distance(garage.cars[car].pos)));
        println!("roof {:?} fire {:?}", of(0), of(1));
        assert!(of(0).is_some_and(|p| p.1 > 1.5 && p.0 != Doing::Tumbles));
        assert!(of(1).is_some_and(|p| p.1 > 8.0));
    }
}
