//! People at the wheel of the traffic. Everyone who drives a car made of parts near the camera is
//! a whole person (`people`), seated by the car's own seat, wheel and pedals (`vehicle::seat`) and
//! thrown about by its crashes like the player. Bodies are built on a worker thread; until theirs
//! is ready, nobody is drawn. Posing one takes some milliseconds, so only one is posed in a frame:
//! whoever has moved in the seat, or has sat still for longest.

use super::crowd::stranger;
use super::drive::Garage;
use super::bailout::Person;
use super::hero::rig::{Globals, Skeleton};
use super::hero::Hero;
use super::people::{GamePerson, FAR_HAIR};
use super::DynDraw;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_gameplay::vehicle::seat::Cockpit;
use foreplay_gameplay::{AnimState, AvatarMode, WorldQuery};
use std::collections::{HashMap, HashSet};
use std::sync::mpsc;

/// Drivers with a body at once.
const MOST: usize = 12;
/// Seen from further off (m), nobody is drawn.
const FAR: f32 = 80.0;
/// Who just sits there is posed anew after so many frames (they blink and breathe).
const STILL: u64 = 12;

struct Rider {
    hero: Hero,
    /// The frame of its skeleton in that of the car, as last posed there.
    sits: Option<Mat4>,
    /// Has left the car: `seen` is in the world.
    out: bool,
    /// As last posed, seen from the car, and in which frame.
    seen: Vec<DynDraw>,
    posed: u64,
    limp: f32,
    /// Lean, limpness and steering wheel as last posed.
    sat: Vec3,
}

pub struct Riders {
    bodies: HashMap<usize, Rider>,
    asked: HashSet<usize>,
    ready: Option<mpsc::Receiver<(usize, Hero)>>,
    frame: u64,
}

impl std::fmt::Debug for Riders {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Riders").field("bodies", &self.bodies.len()).finish()
    }
}

impl Default for Riders {
    fn default() -> Self {
        Self { bodies: HashMap::new(), asked: HashSet::new(), ready: None, frame: 0 }
    }
}

impl Riders {
    /// Build bodies for these cars, one after the other.
    fn ask(&mut self, cars: Vec<usize>) {
        self.asked.extend(&cars);
        let (tx, rx) = mpsc::channel();
        let made = std::thread::Builder::new().name("drivers".into()).spawn(move || {
            for car in cars {
                let one = stranger(0x5ea7 + 7919 * car as u64).and_then(|p| GamePerson::new(p, FAR_HAIR)).and_then(Hero::seated);
                if one.is_some_and(|h| tx.send((car, h)).is_err()) {
                    break;
                }
            }
        });
        self.ready = made.ok().map(|_| rx);
    }

    /// Whoever is `ready` takes a seat; `false` once the last of them has.
    fn take_seats(&mut self) {
        let Some(rx) = &self.ready else { return };
        let wait = std::env::var_os("FP_WAIT_MODELS").is_some();
        loop {
            let got = if wait { rx.recv().map_err(|_| mpsc::TryRecvError::Disconnected) } else { rx.try_recv() };
            match got {
                Ok((car, hero)) => {
                    self.bodies.insert(car, Rider { hero, sits: None, out: false, seen: Vec::new(), posed: 0, limp: 0.0, sat: Vec3::ZERO });
                }
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
        self.ready = None;
    }

    /// How whoever drives this car sits in it: skeleton, joints, and the frame of those in the car's.
    pub fn sits(&self, car: usize) -> Option<(&Skeleton, Globals, Mat4)> {
        let r = self.bodies.get(&car)?;
        Some((r.hero.skeleton(), r.hero.drawn_globals(), r.sits?))
    }

    /// Those who are out of their cars. Two of them are posed in a frame, those who move first.
    pub fn outside(&mut self, people: &mut [Person], eye: Vec3, world: &dyn WorldQuery, t: f32) -> Vec<DynDraw> {
        let mut near: Vec<(f32, &mut Person)> = people.iter_mut().filter(|p| self.bodies.contains_key(&p.car)).map(|p| (p.feet.distance(eye), p)).filter(|x| x.0 < FAR).collect();
        let need = |d: f32, p: &Person, r: &Rider| {
            let waited = (self.frame - r.posed) as f32;
            let moves = p.phys.is_down() && p.phys.ragdoll.as_ref().is_none_or(|b| b.still < 0.3) || p.speed > 0.05;
            if !r.out { f32::MAX } else if moves { waited / d.max(4.0) } else if waited > STILL as f32 { 0.002 * waited } else { 0.0 }
        };
        near.sort_by(|a, b| need(b.0, b.1, &self.bodies[&b.1.car]).total_cmp(&need(a.0, a.1, &self.bodies[&a.1.car])));
        let mut out = Vec::new();
        for (k, (d, p)) in near.into_iter().enumerate() {
            if k < 2 && need(d, p, &self.bodies[&p.car]) > 0.0 {
                let r = self.bodies.get_mut(&p.car).expect("has a body");
                r.hero.set_seat(None);
                let ahead = Vec3::new(p.yaw.sin(), 0.0, p.yaw.cos());
                let anim = AnimState { mode: AvatarMode::Walk, pos: p.feet, yaw: p.yaw, velocity: ahead * p.speed, speed: p.speed, grounded: true, action: -1.0, ..AnimState::default() };
                r.seen = r.hero.pose_with(&anim, world, t, Some(&mut p.phys));
                (r.out, r.posed) = (true, self.frame);
            }
            let r = &self.bodies[&p.car];
            if r.out {
                out.extend(r.seen.iter().map(|d| DynDraw { skin: None, mesh: d.mesh.clone(), model: d.model }));
            }
        }
        out
    }

    /// The people in the cars of `drivers`: which car, and how limp they hang in the belt (0..1).
    pub fn draws(&mut self, drivers: impl Iterator<Item = (usize, f32)>, garage: &Garage, eye: Vec3, world: &dyn WorldQuery, t: f32) -> Vec<DynDraw> {
        self.frame += 1;
        let mut near: Vec<(f32, usize, f32)> = drivers
            .filter_map(|(i, limp)| {
                let car = garage.cars.get(i)?;
                car.cockpit()?;
                let d = car.pos.distance(eye);
                (d < FAR).then_some((d, i, limp))
            })
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(MOST);
        self.take_seats();
        if self.ready.is_none() {
            let new: Vec<usize> = near.iter().map(|n| n.1).filter(|i| !self.asked.contains(i)).collect();
            if !new.is_empty() {
                self.ask(new);
                self.take_seats();
            }
        }
        // how badly each needs it: thrown about most of all, less so further off
        let mut next: Option<(f32, usize)> = None;
        for (d, i, limp) in &near {
            let (Some(r), Some(car)) = (self.bodies.get_mut(i), garage.cars.get(*i)) else { continue };
            r.limp += (limp - r.limp).clamp(-0.02, 0.02);
            let now = Vec3::new(car.lurch().dot(car.rot * Vec3::Z), r.limp, car.helm());
            let waited = self.frame - r.posed;
            let moved = ((now - r.sat) * Vec3::new(20.0, 5.0, 2.0)).length();
            let need = if r.seen.is_empty() { f32::MAX } else { moved * waited as f32 / d.max(4.0) + if waited > STILL { 0.01 * waited as f32 } else { 0.0 } };
            if need > 0.002 && next.is_none_or(|n| n.0 < need) {
                next = Some((need, *i));
            }
        }
        let mut out = Vec::new();
        for (_, i, _) in near {
            let (Some(r), Some(car)) = (self.bodies.get_mut(&i), garage.cars.get(i)) else { continue };
            let Some(c) = car.cockpit() else { continue };
            let place = Mat4::from_rotation_translation(car.rot, car.pos);
            // (when nobody has been seen yet, all of them take their seats at once)
            if next.is_some_and(|n| n.1 == i) || r.seen.is_empty() {
                let f = car.rot * Vec3::Z;
                let yaw = f.x.atan2(f.z);
                r.sat = Vec3::new(car.lurch().dot(f), r.limp, car.helm());
                // thrown at the wheel, and left hanging over it
                let ahead = r.sat.x + 0.35 * r.limp;
                let seat = Cockpit { recline: (c.recline - 1.1 * ahead).clamp(-0.6, 1.2), turned: car.helm(), wheel: c.wheel + garage.wheel_pushed(i), ..*c };
                r.hero.set_seat(Some((seat, Quat::from_rotation_y(-yaw) * car.rot)));
                let anim = AnimState { mode: AvatarMode::Driving, pos: car.pos + car.rot * c.hip, yaw, velocity: car.vel, action: -1.0, ..AnimState::default() };
                let back = place.inverse();
                r.seen = r.hero.pose(&anim, world, t).into_iter().map(|d| DynDraw { skin: None, model: back * d.model, ..d }).collect();
                r.sits = Some(back * r.hero.model());
                r.posed = self.frame;
            }
            out.extend(r.seen.iter().map(|d| DynDraw { skin: None, mesh: d.mesh.clone(), model: place * d.model }));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::world::{test_layout, IslandWorld};
    use foreplay_gameplay::Vehicle;

    #[test]
    fn whoever_drives_sits_inside_the_car() {
        let lay = test_layout();
        let world = IslandWorld::new(lay);
        let mut garage = Garage::new();
        let names = ["poplin", "denim", "batik-v2"];
        for (k, n) in names.into_iter().enumerate() {
            garage.push(Vehicle::from_parts(crate::play::drive::parts::shell_named(n), lay.town.plaza + Vec3::X * 8.0 * k as f32, 0.4, &world), [1.0; 4]);
        }
        let mut riders = Riders::default();
        let seats = || (0..names.len()).map(|i| (i, 0.0));
        riders.draws(seats(), &garage, lay.town.plaza, &world, 0.0);
        while riders.ready.is_some() {
            std::thread::sleep(std::time::Duration::from_millis(20));
            riders.take_seats();
        }
        assert_eq!(riders.bodies.len(), names.len());
        let from = std::time::Instant::now();
        (0..30).for_each(|k| drop(riders.draws(seats(), &garage, lay.town.plaza, &world, k as f32 / 60.0)));
        println!("{:.2} ms a frame for three drivers", from.elapsed().as_secs_f32() * 1000.0 / 30.0);
        for (i, name) in names.into_iter().enumerate() {
            let draws = riders.draws(std::iter::once((i, 0.0)), &garage, lay.town.plaza, &world, 0.1);
            let car = &garage.cars[i];
            let back = Mat4::from_rotation_translation(car.rot, car.pos).inverse();
            let (low, high) = draws.iter().flat_map(|d| d.mesh.vertices.iter().map(move |v| (back * d.model).transform_point3(v.pos.into()))).fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(p), h.max(p)));
            println!("{name}: from {low:.2} to {high:.2}, half the car {:.2?}", car.spec.half_extents);
            let e = car.spec.half_extents;
            assert!(low.x > -e[0] && high.x < e[0] && low.z > -e[2] && high.z < e[2], "{name}: {low} {high}");
            assert!((0.9..1.6).contains(&(high.y - low.y)), "{name}: sits {} m tall", high.y - low.y);
        }
    }
}
