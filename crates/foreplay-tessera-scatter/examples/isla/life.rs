// SPDX-License-Identifier: MPL-2.0
//! The people of the island on their own errands, and their cars. Eris lives their lives, all
//! over the island and all the time; here whoever is out of doors near the eyes gets a body.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles as _};
use foreplay_crumple::kit::{Finish, Trim};
use foreplay_eris::living::city::{City, How, Seen};
use foreplay_eris::living::isla as people;
use foreplay_eris::living::life::{DAY, HOUR, MINUTE, Soul};
use foreplay_isla::Isla;
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype};

use crate::action::instance;
use crate::house::Scene;
use crate::kit::packed;
use crate::passers::{Who, passer, thin};
use crate::render::{Renderer, Res};
use crate::walls::Walls;

/// The material of people and of car paint.
pub const BODY: u32 = 49;
/// How parts of a car shine, as that material knows it.
pub const DULL: f32 = 4.25;
pub const METAL: f32 = 4.5;
pub const GLOSS: f32 = 4.75;
/// Game seconds in a real one: a day is an hour.
const PACE: f32 = 24.0;
/// How far off people and cars are shown, metres.
const FAR: f32 = 170.0;
const FAR_CARS: f32 = 280.0;
/// Most of them at once, and most that share one body.
const PEOPLE: usize = 72;
const CARS: usize = 28;
const ALIKE: usize = 8;

const CAST: [Who; 10] = [
    who("Nova", 0x07070a),
    who("Kwame", 0x060608),
    who("Yuki", 0x08080c),
    who("Finn", 0xd8a640),
    who("Amara", 0x050506),
    who("Luca", 0x0a0a10),
    who("Sky", 0xe06018),
    who("Ren", 0x070709),
    who("Juno", 0x2a1208),
    who("Theo", 0x3a2412),
];

const fn who(name: &'static str, hair: u32) -> Who {
    // the material gives everybody clothes of their own; these only tell the parts apart
    Who { name, top: 0x2090c0, bottom: 0x203050, hair, chin: 0.0, loose: true }
}

/// The shapes of one of the cast, in pairs of body and hair.
struct Figure {
    walk: u32,
    steps: usize,
    /// How far the steps carry (m).
    stride: f32,
    stand: u32,
    breaths: usize,
}

const GARAGE: [&str; 8] = ["muslin", "cashmere", "chambray", "loden", "tweed-v2", "flannel-v2", "canvas-v2", "denim-v2"];

type Made<T> = Result<(T, Scene), String>;

/// Makes shapes in a scene of their own.
fn alone<T>(make: impl FnOnce(&mut Scene) -> Result<T, String>) -> Made<T> {
    let mut own = Scene::default();
    make(&mut own).map(|t| (t, own))
}

fn joined<T>(h: std::thread::ScopedJoinHandle<'_, Made<T>>) -> Made<T> {
    h.join().unwrap_or_else(|_| Err("a shape could not be made".to_owned()))
}

struct CarShape {
    hull: u32,
    wheels: [(u32, Vec3); 4],
    radius: f32,
}

/// Somebody, or somebody's car, with a body.
struct Shown {
    look: usize,
    drives: bool,
    at: Vec2,
    up: f32,
    yaw: f32,
    speed: f32,
    /// Slope along and across, for cars.
    tilt: Vec2,
    /// Metres gone, for the steps and the wheels.
    gone: f32,
    /// Eris's last word on them, and how long ago.
    seen: Seen,
    since: f32,
}

/// Lives the island's lives beside the picture, so that it never waits for them.
struct Lives {
    /// Where the eyes are.
    eye: Arc<Mutex<Option<Vec2>>>,
    out: Arc<Mutex<Vec<Seen>>>,
}

fn locked<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The island's people on their third morning, when they know their way about.
pub fn morning() -> City {
    let mut city = City::on(1, &people::plan().cut(150));
    city.rules.pace = PACE;
    city.advance(2 * DAY + 7 * HOUR + 40 * MINUTE);
    city
}

impl Lives {
    fn start() -> Self {
        let eye = Arc::new(Mutex::new(None::<Vec2>));
        let out = Arc::new(Mutex::new(Vec::new()));
        let (from, to) = (Arc::downgrade(&eye), Arc::downgrade(&out));
        std::thread::spawn(move || {
            let t = Instant::now();
            let mut city = morning();
            println!("{} people live on the island; {:.1?}", city.people(), t.elapsed());
            let mut last = Instant::now();
            let mut watched: Option<Vec2> = None;
            // until the window is gone
            while let (Some(from), Some(to)) = (from.upgrade(), to.upgrade()) {
                let eye = *locked(&from);
                if eye.is_some() != watched.is_some() || eye.zip(watched).is_some_and(|(a, b)| a.distance(b) > 60.0) {
                    city.watch(eye.map(|e| (e, FAR_CARS + 60.0)));
                    watched = eye;
                }
                let dt = last.elapsed().as_secs_f32().min(1.0);
                last = Instant::now();
                city.frame(dt * PACE);
                *locked(&to) = eye.map_or(Vec::new(), |e| city.seen(e, FAR_CARS));
                std::thread::sleep(Duration::from_millis(16).saturating_sub(last.elapsed()));
            }
        });
        Self { eye, out }
    }
}

pub struct Life {
    figures: Vec<Figure>,
    cars: Vec<CarShape>,
    pub first: usize,
    shown: HashMap<(u32, u32), Shown>,
    instances: Vec<ScatterInstance>,
    lives: Option<Lives>,
    clock: f32,
    /// How many copies of each shape there can be.
    pub room: Vec<u32>,
}

/// 0..1, always the same for the same person.
fn own((quarter, id): (u32, u32), k: u32) -> f32 {
    crate::passers::own(quarter.wrapping_mul(9_973) ^ id.wrapping_mul(31).wrapping_add(k * 7_919))
}

fn toward(from: f32, to: f32, part: f32) -> f32 {
    from + ((to - from + PI).rem_euclid(TAU) - PI) * part
}

/// Our finished people for the island's material: skin and hair carry their colours along.
fn figure(s: &mut Scene, w: &Who, index: usize) -> Res<Figure> {
    let mut put = |walks: bool, poses: Option<usize>| -> Res<(u32, usize, f32)> {
        let p = passer(w, index, walks, poses, [BODY; 2])?;
        let first = s.protos.len() as u32;
        let count = p.shapes.len();
        let [skin, hair, ..] = p.colours;
        for [mut body, mut strands] in p.shapes {
            for v in body.lods.iter_mut().flat_map(|l| &mut l.vertices) {
                v.uv = [packed(if v.aux < 0.5 { skin } else { hair }), 0.0];
            }
            for v in strands.lods.iter_mut().flat_map(|l| &mut l.vertices) {
                (v.uv, v.aux) = ([packed(hair), v.uv[0]], 1.1 + v.aux * 0.8);
            }
            s.protos.extend([body, strands]);
        }
        Ok((first, count, p.stride))
    };
    let (walk, steps, stride) = put(true, None)?;
    let (stand, breaths, _) = put(false, Some(4))?;
    Ok(Figure { walk, steps, stride, stand, breaths })
}

/// How a finish looks from the street: the material's number for the part, and its colour. What
/// lies out of sight under the skin or behind the panes has none.
pub fn finish(f: Finish, t: &Trim) -> Option<(f32, [f32; 3])> {
    Some(match f {
        Finish::Paint => (9.0, [0.0; 3]),
        Finish::Second => (GLOSS, t.second),
        Finish::Third => (GLOSS, t.carpet),
        Finish::Moulded => (DULL, t.second),
        Finish::Cladding => (DULL, [0.072, 0.071, 0.075]),
        Finish::Chrome | Finish::Mirror => (METAL, [0.80, 0.81, 0.83]),
        Finish::Silver | Finish::Alloy | Finish::Steel | Finish::Brushed | Finish::Titanium => (METAL, [0.50, 0.50, 0.51]),
        Finish::Glass | Finish::Pane | Finish::Smoked => (GLOSS, [0.012, 0.016, 0.016]),
        Finish::LampGlass | Finish::Fluted => (GLOSS, [0.62, 0.64, 0.66]),
        Finish::RedLens | Finish::Red | Finish::Tape => (GLOSS, [0.42, 0.01, 0.008]),
        Finish::AmberLens | Finish::Amber => (GLOSS, [0.60, 0.17, 0.01]),
        Finish::Tyre | Finish::Rubber | Finish::Black => (DULL, [0.022, 0.021, 0.021]),
        Finish::White => (DULL, [0.58, 0.57, 0.54]),
        Finish::Wood => (GLOSS, [0.24, 0.10, 0.03]),
        Finish::Under => (DULL, [0.03; 3]),
        _ => return None,
    })
}

/// One of our everyday cars, fine enough for the street: the hull and four wheels that turn.
fn car(s: &mut Scene, name: &str) -> Result<CarShape, String> {
    let c = foreplay_crumple::CARS.iter().find(|c| c.name == name).ok_or_else(|| format!("no car is called {name}"))?;
    let (pieces, _) = (c.make)();
    // hull first, then front left, front right, rear left, rear right
    let mut parts: [(Vec<(Vec3, Vec3, f32)>, Vec<[u32; 3]>); 5] = Default::default();
    let mut looks = Vec::new();
    let mut hubs = [Vec3::ZERO; 4];
    for p in &pieces {
        let Some(look) = finish(p.finish, &c.trim) else { continue };
        let (lo, hi) = p.mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), q| (a.min(*q), b.max(*q)));
        let axle = ["front ", "rear "].iter().position(|a| p.name.starts_with(a));
        let turns = [" tyre ", " wheel ", " brake disc "].iter().any(|w| p.name.contains(w));
        let slot = match axle {
            Some(rear) if turns => 1 + 2 * rear + usize::from(lo.x + hi.x < 0.0),
            _ => 0,
        };
        if slot > 0 && p.finish == Finish::Tyre {
            hubs[slot - 1] = (lo + hi) * 0.5;
        }
        let k = looks.iter().position(|l| *l == look).unwrap_or_else(|| {
            looks.push(look);
            looks.len() - 1
        });
        let (points, tris) = &mut parts[slot];
        let n = points.len() as u32;
        points.extend(p.mesh.points.iter().zip(p.mesh.normals()).map(|(&q, normal)| (q, normal, k as f32)));
        tris.extend(p.mesh.tris.iter().map(|t| t.map(|i| i + n)));
    }
    if hubs.contains(&Vec3::ZERO) {
        return Err(format!("{name} lacks a wheel"));
    }
    let middle = (hubs.iter().sum::<Vec3>() * 0.25).with_y(0.0);
    let mut put = |(points, tris): &(Vec<(Vec3, Vec3, f32)>, Vec<[u32; 3]>), from: Vec3| {
        let lods = [(0.018, 90.0), (0.05, 24.0), (0.16, 0.0)].map(|(cell, min_px)| {
            let (mut vertices, indices) = thin(points, tris, |_| cell);
            for v in &mut vertices {
                let (aux, colour) = looks[v.aux as usize];
                (v.pos, v.uv, v.aux) = ((Vec3::from(v.pos) - from).to_array(), [packed(colour), 0.0], aux);
            }
            ScatterLod { vertices, indices, min_px }
        });
        s.protos.push(ScatterPrototype { lods: lods.into(), material: BODY, two_sided: true });
        s.protos.len() as u32 - 1
    };
    let hull = put(&parts[0], middle);
    let wheels = [0, 1, 2, 3].map(|k| (put(&parts[k + 1], hubs[k]), hubs[k] - middle));
    Ok(CarShape { hull, wheels, radius: hubs[0].y })
}

impl Life {
    /// Adds the shapes to the scene, and room for whoever comes by.
    pub fn new(s: &mut Scene) -> Res<Self> {
        let t = Instant::now();
        let before = s.protos.len();
        // each of them takes a while to make, so it is done side by side
        let (figures, cars) = std::thread::scope(|on| {
            let figures: Vec<_> = (0..CAST.len()).map(|i| on.spawn(move || alone(|s| figure(s, &CAST[i], i).map_err(|e| e.to_string())))).collect();
            let cars: Vec<_> = GARAGE.iter().map(|name| on.spawn(move || alone(|s| car(s, name)))).collect();
            (figures.into_iter().map(joined).collect::<Vec<_>>(), cars.into_iter().map(joined).collect::<Vec<_>>())
        });
        let mut add = |own: Scene| {
            let n = s.protos.len() as u32;
            s.protos.extend(own.protos);
            n
        };
        let mut people = Vec::new();
        for made in figures {
            let (mut f, own) = made?;
            let n = add(own);
            f.walk += n;
            f.stand += n;
            people.push(f);
        }
        let mut garage = Vec::new();
        for made in cars {
            let (mut c, own) = made?;
            let n = add(own);
            c.hull += n;
            c.wheels.iter_mut().for_each(|w| w.0 += n);
            garage.push(c);
        }
        let mut room = vec![0; s.protos.len()];
        room[before..].fill(ALIKE as u32);
        let first = s.instances.len();
        let mut life = Self { figures: people, cars: garage, first, shown: HashMap::new(), instances: Vec::new(), lives: None, clock: 0.0, room };
        life.lay();
        s.instances.extend_from_slice(&life.instances);
        println!("{} people and {} cars to show; {:.1?}", CAST.len(), life.cars.len(), t.elapsed());
        Ok(life)
    }

    /// Lets the island's people live on beside the window.
    pub fn start(&mut self) {
        self.lives = Some(Lives::start());
    }

    /// Moves everybody on by `dt` seconds, for eyes at `eye`, and hands the renderer what changed.
    pub fn step(&mut self, dt: f32, eye: Vec3, isla: &Isla, walls: &mut Walls, r: &Renderer, shown: &mut [ScatterInstance]) -> Res<()> {
        let Some(l) = &self.lives else { return Ok(()) };
        // from high up nobody is seen
        let low = eye.y - isla.height(eye.x, eye.z).max(0.0) < 180.0;
        *locked(&l.eye) = low.then_some(eye.xz());
        let seen = locked(&l.out).clone();
        self.follow(dt, eye, &seen, isla, walls);
        shown[self.first..self.first + self.instances.len()].copy_from_slice(&self.instances);
        r.instances(self.first, &self.instances)
    }

    /// Bodies follow what Eris says of them, on the ground that is drawn.
    pub fn follow(&mut self, dt: f32, eye: Vec3, seen: &[Seen], isla: &Isla, walls: &mut Walls) {
        self.clock += dt;
        let eye = eye.xz();
        for s in self.shown.values_mut() {
            s.since += dt;
        }
        let mut near: Vec<&Seen> = seen.iter().filter(|s| matches!(s.soul, Soul::Person(_)) && s.how != How::Lying).filter(|s| s.at.distance(eye) < if s.how == How::Driving { FAR_CARS } else { FAR }).collect();
        near.sort_by(|a, b| a.at.distance_squared(eye).total_cmp(&b.at.distance_squared(eye)));
        for s in near {
            let key = (s.quarter, s.id);
            let drives = s.how == How::Driving;
            if self.shown.get(&key).is_some_and(|b| b.drives != drives) {
                self.shown.remove(&key);
            }
            if let Some(b) = self.shown.get_mut(&key) {
                (b.seen, b.since) = (*s, 0.0);
                continue;
            }
            let Some(look) = self.look(key, drives) else { continue };
            // who has just left comes out at the door
            let at = if !drives && s.from.distance(s.at) < 30.0 { s.from } else { s.at };
            let yaw = if s.way == Vec2::ZERO { own(key, 3) * TAU } else { s.way.x.atan2(s.way.y) };
            let up = isla.height(at.x, at.y) + 0.12;
            self.shown.insert(key, Shown { look, drives, at, up, yaw, speed: 0.0, tilt: Vec2::ZERO, gone: own(key, 4), seen: *s, since: 0.0 });
        }
        walls.come_slowly(eye, 60.0);
        for b in self.shown.values_mut() {
            b.go(dt, isla, walls);
        }
        self.shown.retain(|_, b| {
            let far = b.at.distance(eye) > 15.0 + if b.drives { FAR_CARS } else { FAR };
            // whoever went in is gone when they are through the door
            let inside = b.since > 0.3 && (b.drives || b.since > 14.0 || b.at.distance(b.seen.to) < 1.0);
            !far && !inside
        });
        self.lay();
    }

    /// A free body, the same for the same person where that is possible.
    fn look(&self, key: (u32, u32), drives: bool) -> Option<usize> {
        let (of, most, alike) = if drives { (self.cars.len(), CARS, ALIKE) } else { (self.figures.len(), PEOPLE, ALIKE) };
        let mut taken = vec![0; of];
        self.shown.values().filter(|b| b.drives == drives).for_each(|b| taken[b.look] += 1);
        if taken.iter().sum::<usize>() >= most {
            return None;
        }
        let k = (own(key, 1) * of as f32) as usize;
        (0..of).map(|i| (k + i) % of).find(|&i| taken[i] < alike)
    }

    /// Works out what is drawn.
    fn lay(&mut self) {
        self.instances.clear();
        let hidden = instance(Mat4::ZERO, self.figures[0].walk, 0, 0.0);
        for (&key, b) in &self.shown {
            let seed = (own(key, 2) * 4e9) as u32;
            if b.drives {
                let c = &self.cars[b.look];
                let m = Mat4::from_rotation_translation(b.lean(), Vec3::new(b.at.x, b.up, b.at.y));
                self.instances.push(instance(m, c.hull, seed, 0.0));
                let roll = Mat4::from_rotation_x((b.gone / c.radius) % TAU);
                self.instances.extend(c.wheels.iter().map(|&(p, hub)| instance(m * Mat4::from_translation(hub) * roll, p, seed, 0.0)));
                continue;
            }
            let f = &self.figures[b.look];
            let size = 0.95 + 0.09 * own(key, 5);
            let first = if b.speed > 0.25 {
                let step = (b.gone / (f.stride * size)).rem_euclid(1.0) * f.steps as f32;
                f.walk + 2 * (step as u32 % f.steps as u32)
            } else {
                f.stand + 2 * ((self.clock + own(key, 6) * 4.0) as u32 % f.breaths as u32)
            };
            let m = Mat4::from_scale_rotation_translation(Vec3::splat(size), Quat::from_rotation_y(b.yaw), Vec3::new(b.at.x, b.up, b.at.y));
            self.instances.extend([instance(m, first, seed, 0.0), instance(m, first + 1, seed, 0.0)]);
        }
        let most = 2 * PEOPLE + 5 * CARS;
        self.instances.resize(most, hidden);
    }

    /// Somebody who walks into the light near a place, or a car on its way: the eyes in front of
    /// them, and what they look at.
    pub fn face(&self, near: Vec3, drives: bool, light: Vec3) -> Option<(Vec3, Vec3)> {
        let cost = |b: &Shown| b.at.distance(near.xz()) - 60.0 * Vec2::new(b.yaw.sin(), b.yaw.cos()).dot(light.xz());
        let b = self.shown.values().filter(|b| b.drives == drives && b.speed > 0.8).min_by(|a, b| cost(a).total_cmp(&cost(b)))?;
        let at = Vec3::new(b.at.x, b.up, b.at.y);
        let way = Quat::from_rotation_y(b.yaw - 0.45) * Vec3::Z;
        Some(if drives { (at + way * 8.0 + Vec3::Y * 1.7, at + Vec3::Y * 0.6) } else { (at + way * 3.2 + Vec3::Y * 1.6, at + Vec3::Y * 1.05) })
    }

    pub fn instances(&self) -> &[ScatterInstance] {
        &self.instances
    }
}

impl Shown {
    fn go(&mut self, dt: f32, isla: &Isla, walls: &Walls) {
        let was = self.at;
        let floor = |p: Vec2| {
            let ground = isla.height(p.x, p.y);
            walls.floor(p, ground - 0.1).map_or(ground + 0.12, |y| y.max(ground))
        };
        if self.drives {
            self.at = self.at.lerp(self.seen.at, 1.0 - (-10.0 * dt).exp());
            if self.seen.way != Vec2::ZERO {
                self.yaw = toward(self.yaw, self.seen.way.x.atan2(self.seen.way.y), 1.0 - (-8.0 * dt).exp());
            }
        } else {
            // in at the door when Eris no longer sees them outside
            let goal = if self.since > 0.3 { self.seen.to } else { self.seen.at };
            let to = goal - self.at;
            // a little faster than the others walk, to catch up
            let step = to.length().min(if to.length() > 2.0 { 2.1 } else { 1.5 } * dt);
            self.at += to.normalize_or_zero() * step;
            if to.length() > 40.0 {
                self.at = goal;
            }
            if step > 0.2 * dt {
                self.yaw = toward(self.yaw, to.x.atan2(to.y), 1.0 - (-7.0 * dt).exp());
            }
        }
        let gone = self.at.distance(was).min(60.0 * dt);
        self.gone += gone;
        self.speed += (gone / dt.max(1e-4) - self.speed) * (1.0 - (-8.0 * dt).exp());
        let mut stands = floor(self.at);
        if self.drives {
            // the slope under the wheels
            let (f, s) = (Vec2::new(self.yaw.sin(), self.yaw.cos()) * 1.35, Vec2::new(self.yaw.cos(), -self.yaw.sin()) * 0.8);
            let h = [self.at + f, self.at - f, self.at + s, self.at - s].map(floor);
            stands = (h[0] + h[1]) * 0.5;
            let want = Vec2::new((h[0] - h[1]) / 2.7, (h[2] - h[3]) / 1.6).clamp(Vec2::splat(-0.4), Vec2::splat(0.4));
            self.tilt = self.tilt.lerp(want, 1.0 - (-14.0 * dt).exp());
        }
        // down a hill with the land at once, only steps and kerbs are eased
        self.up += isla.height(self.at.x, self.at.y) - isla.height(was.x, was.y);
        self.up += (stands - self.up) * (1.0 - (-12.0 * dt).exp());
    }

    fn lean(&self) -> Quat {
        Quat::from_rotation_y(self.yaw) * Quat::from_rotation_x(-self.tilt.x.atan()) * Quat::from_rotation_z(self.tilt.y.atan())
    }
}

/// Where most people walk together: the eyes behind them, and what they look at.
pub fn busiest(seen: &[Seen], isla: &Isla) -> Option<(Vec3, Vec3)> {
    let walks: HashSet<usize> = (0..seen.len()).filter(|&i| matches!(seen[i].how, How::Walking | How::Driving) && seen[i].way != Vec2::ZERO).collect();
    let ahead = |a: &Seen, b: &Seen| {
        let d = b.at - a.at;
        let on = d.dot(a.way);
        (0.0..45.0).contains(&on) && d.perp_dot(a.way).abs() < 4.0 + 0.3 * on
    };
    let score = |i: usize| walks.iter().filter(|&&k| ahead(&seen[i], &seen[k])).map(|&k| 1.0 / (6.0 + seen[i].at.distance(seen[k].at))).sum::<f32>();
    let best = walks.iter().copied().filter(|&i| seen[i].how == How::Walking).max_by(|&a, &b| score(a).total_cmp(&score(b)))?;
    let s = &seen[best];
    let on = |p: Vec2, up: f32| Vec3::new(p.x, isla.height(p.x, p.y) + up, p.y);
    Some((on(s.at - s.way * 5.0 + s.way.perp() * 0.9, 1.75), on(s.at + s.way * 14.0 + s.way.perp() * 3.0, 1.1)))
}
