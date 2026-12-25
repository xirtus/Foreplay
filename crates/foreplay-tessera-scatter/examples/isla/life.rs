// SPDX-License-Identifier: MPL-2.0
//! The people of the island on their own errands, and their cars. Eris lives their lives, all
//! over the island and all the time; here whoever is out of doors near the eyes gets a body.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bevy_math::{Mat4, Quat, Vec2, Vec3, Vec3Swizzles as _};
use foreplay_eris::living::city::{City, How, Seen};
use foreplay_eris::living::isla as people;
use foreplay_eris::living::life::{DAY, HOUR, MINUTE, Soul};
use foreplay_isla::Isla;
use foreplay_tessera_scatter::ScatterInstance;

use crate::action::instance;
use crate::cars::{CarShape, car};
use crate::faces::Mien;
use crate::folk::{Figure, Folk};
use crate::house::Scene;
use crate::render::{Renderer, Res};
use crate::walls::Walls;

/// Game seconds in a real one: a day is an hour.
const PACE: f32 = 24.0;
/// How far off people and cars are shown, metres.
const FAR: f32 = 170.0;
const FAR_CARS: f32 = 280.0;
/// Most of them at once, and most that share one body.
const PEOPLE: usize = 72;
const CARS: usize = 28;
const ALIKE: usize = 8;

const CAST: [&str; 10] = ["Selene", "Tunde", "Hana", "Mateo", "Imani", "Viggo", "Paloma", "Kenji", "Noor", "Leander"];
/// Who drives them.
const DRIVERS: [&str; 8] = ["Vesna", "Cyrus", "Zuri", "Haru", "Signe", "Arjun", "Thalia", "Soren"];
const GARAGE: [&str; 8] = ["muslin", "cashmere", "chambray", "loden", "tweed-v2", "flannel-v2", "canvas-v2", "denim-v2"];

type Made<T> = Result<(T, Scene), String>;

/// Makes shapes in a scene of their own.
fn alone<T>(make: impl FnOnce(&mut Scene) -> Res<T>) -> Made<T> {
    let mut own = Scene::default();
    make(&mut own).map(|t| (t, own)).map_err(|e| e.to_string())
}

fn joined<T>(h: std::thread::ScopedJoinHandle<'_, Made<T>>) -> Made<T> {
    h.join().unwrap_or_else(|_| Err("a shape could not be made".to_owned()))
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
    /// The shape of the makeup they left the house with.
    makeup: Option<u32>,
    /// Eris's last word on them, and how long ago.
    seen: Seen,
    since: f32,
    mien: Mien,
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
    /// The first of its shapes in the scene.
    shapes: usize,
    shown: HashMap<(u32, u32), Shown>,
    instances: Vec<ScatterInstance>,
    lives: Option<Lives>,
    clock: f32,
    /// How many copies of each shape there can be.
    pub room: Vec<u32>,
}

/// 0..1, always the same for a seed.
fn hash(i: u32) -> f32 {
    let h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    ((h >> 22) ^ h) as f32 / u32::MAX as f32
}

/// 0..1, always the same for the same person.
fn own((quarter, id): (u32, u32), k: u32) -> f32 {
    hash(quarter.wrapping_mul(9_973) ^ id.wrapping_mul(31).wrapping_add(k * 7_919))
}

/// How tall somebody is beside others with the same body.
fn size(key: (u32, u32)) -> f32 {
    0.95 + 0.09 * own(key, 5)
}

fn toward(from: f32, to: f32, part: f32) -> f32 {
    from + ((to - from + PI).rem_euclid(TAU) - PI) * part
}

impl Life {
    /// Adds the shapes to the scene, and room for whoever comes by.
    pub fn new(s: &mut Scene) -> Res<Self> {
        let t = Instant::now();
        let before = s.protos.len();
        // each of them takes a while to make, so it is done side by side
        let (figures, cars) = std::thread::scope(|on| {
            let figures: Vec<_> = (0..CAST.len()).map(|i| on.spawn(move || alone(|s| Folk::new(CAST[i], i)?.figure(s, CAST[i])))).collect();
            let cars: Vec<_> = GARAGE.iter().zip(DRIVERS).enumerate().map(|(i, (name, driver))| on.spawn(move || alone(|s| car(s, name, driver, i)))).collect();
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
            f.face += n;
            f.hair += n;
            f.makeup.iter_mut().for_each(|m| m.1 += n);
            people.push(f);
        }
        let mut garage = Vec::new();
        for made in cars {
            let (mut c, own) = made?;
            let n = add(own);
            c.hull += n;
            c.panes += n;
            c.driver += n;
            c.wheels.iter_mut().for_each(|w| w.0 += n);
            garage.push(c);
        }
        let mut room = vec![0; s.protos.len()];
        room[before..].fill(ALIKE as u32);
        let first = s.instances.len();
        let mut life = Self { figures: people, cars: garage, first, shapes: before, shown: HashMap::new(), instances: Vec::new(), lives: None, clock: 0.0, room };
        life.lay();
        s.instances.extend_from_slice(&life.instances);
        let points: usize = s.protos[before..].iter().flat_map(|p| &p.lods).map(|l| l.vertices.len()).sum();
        println!("{} people and {} cars to show, {:.1} million points; {:.1?}", CAST.len(), life.cars.len(), points as f32 / 1e6, t.elapsed());
        Ok(life)
    }

    /// The renderer has its own copy of the shapes by now, and nobody else asks for these.
    pub fn sent(&self, s: &mut Scene) {
        for l in s.protos[self.shapes..].iter_mut().flat_map(|p| &mut p.lods) {
            (l.vertices, l.indices) = Default::default();
        }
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
            let makeup = (!drives).then(|| self.figures[look].wears(s)).flatten();
            let mien = Mien::new(u64::from(key.0) << 32 | u64::from(key.1), &s.nature, own(key, 7));
            self.shown.insert(key, Shown { look, makeup, drives, at, up, yaw, speed: 0.0, tilt: Vec2::ZERO, gone: own(key, 4), seen: *s, since: 0.0, mien });
        }
        walls.come_slowly(eye, 60.0);
        for b in self.shown.values_mut() {
            b.go(dt, isla, walls);
            if !b.drives {
                b.mien.go(&b.seen.feels, dt);
            }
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

    /// Where somebody on foot stands, the picture of their step, and where that has the skull.
    fn place(&self, key: (u32, u32), b: &Shown) -> (Mat4, u32, Mat4) {
        let f = &self.figures[b.look];
        let size = size(key);
        let (body, head) = if b.speed > 0.25 {
            let k = ((b.gone / (f.stride * size)).rem_euclid(1.0) * f.heads.len() as f32) as usize % f.heads.len();
            (f.walk + k as u32, f.heads[k])
        } else {
            let k = (self.clock + own(key, 6) * 4.0) as usize % f.still.len();
            (f.stand + k as u32, f.still[k])
        };
        let m = Mat4::from_scale_rotation_translation(Vec3::splat(size), Quat::from_rotation_y(b.yaw), Vec3::new(b.at.x, b.up, b.at.y));
        (m, body, m * Mat4::from(head))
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
                self.instances.extend([c.hull, c.panes, c.driver].map(|p| instance(m, p, seed, 0.0)));
                let roll = Mat4::from_rotation_x((b.gone / c.radius) % TAU);
                self.instances.extend(c.wheels.iter().map(|&(p, hub)| instance(m * Mat4::from_translation(hub) * roll, p, seed, 0.0)));
                continue;
            }
            let (m, body, head) = self.place(key, b);
            let f = &self.figures[b.look];
            let (face, layer) = b.mien.face(b.makeup.is_some());
            self.instances.extend([instance(m, body, seed, 0.0), instance(head, f.hair, seed, 0.0), instance(head, f.face + face, seed, 0.0)]);
            self.instances.extend(b.makeup.map(|p| instance(head, p + layer, seed, 0.0)));
        }
        let most = 4 * PEOPLE + 7 * CARS;
        self.instances.resize(most, hidden);
    }

    /// Somebody who walks into the light near a place, made up if there is one, or a car on its way: the eyes in front of
    /// them, and what they look at.
    pub fn face(&self, near: Vec3, drives: bool, light: Vec3, walls: &Walls) -> Option<(Vec3, Vec3)> {
        let cost = |b: &Shown| b.at.distance(near.xz()) - 60.0 * Vec2::new(b.yaw.sin(), b.yaw.cos()).dot(light.xz()) - if b.makeup.is_some() { 30.0 } else { 0.0 };
        let mut all: Vec<_> = self.shown.values().filter(|b| b.drives == drives && b.speed > 0.8).collect();
        all.sort_by(|a, b| cost(a).total_cmp(&cost(b)));
        let views: Vec<_> = all
            .into_iter()
            .map(|b| {
                let at = Vec3::new(b.at.x, b.up, b.at.y);
                let way = Quat::from_rotation_y(b.yaw - 0.45) * Vec3::Z;
                if drives { (at + way * 6.0 + Vec3::Y * 1.6, at + Vec3::Y * 0.7) } else { (at + way * 2.0 + Vec3::Y * 1.6, at + Vec3::Y * 1.35) }
            })
            .collect();
        views.iter().find(|(eye, to)| walls.clear(*eye, *to)).or(views.first()).copied()
    }

    /// The faces that show most, one for each body and first those in the sun: the eyes close in
    /// front of them, and where they are.
    pub fn feeling(&self, sun: Vec3, walls: &Walls) -> Vec<(Vec3, Vec3)> {
        let mut all: Vec<_> = self
            .shown
            .iter()
            .filter(|(_, b)| !b.drives)
            .map(|(key, b)| {
                let head = self.place(*key, b).2;
                let at = head.transform_point3(self.figures[b.look].eyes) - Vec3::Y * 0.03;
                let ahead = head.transform_vector3(Vec3::Z).normalize();
                let eye = at + head.transform_vector3(Vec3::new(-0.3, 0.05, 1.0)).normalize() * 0.9;
                let lit = ahead.dot(sun) > 0.2 && walls.clear(at + ahead * 0.2, at + sun * 60.0);
                (b.look, walls.clear(eye, at), lit, b.mien.much(), (eye, at))
            })
            .collect();
        all.sort_by(|a, b| (b.1, b.2).cmp(&(a.1, a.2)).then(b.3.total_cmp(&a.3)));
        let mut met = HashSet::new();
        all.retain(|a| met.insert(a.0));
        all.into_iter().map(|a| a.4).collect()
    }

    /// Lines up everybody who can wear makeup at `from`, facing the light, each in the next of
    /// `styles`: the eyes in front of every face, and what they look at.
    pub fn line_up(&mut self, from: Vec2, light: Vec3, isla: &Isla, styles: &[&str]) -> Vec<(Vec3, Vec3)> {
        self.shown.clear();
        let way = light.xz().normalize_or(Vec2::Y);
        let wearers = (0..self.figures.len()).filter(|&i| styles.iter().any(|s| self.figures[i].wearing(s).is_some()));
        let mut views = Vec::new();
        for (k, look) in wearers.collect::<Vec<_>>().into_iter().enumerate() {
            let f = &self.figures[look];
            let at = from + way.perp() * 1.6 * k as f32;
            let up = isla.height(at.x, at.y) + 0.12;
            let yaw = way.x.atan2(way.y) + 0.5;
            let key = (0, k as u32);
            let to = Vec3::new(at.x, up + f.eyes.y * size(key) - 0.03, at.y);
            views.push((to + Quat::from_rotation_y(yaw - 0.25) * Vec3::Z * 1.0, to));
            let seen = Seen { quarter: 0, id: k as u32, soul: Soul::Person(0), how: How::Standing, at, way: Vec2::ZERO, from: at, to: at, feels: Default::default(), nature: Default::default(), made_up: [None; 2] };
            self.shown.insert(key, Shown { look, makeup: f.wearing(styles[k % styles.len()]), drives: false, at, up, yaw, speed: 0.0, tilt: Vec2::ZERO, gone: 0.0, seen, since: 0.0, mien: Mien::new(k as u64, &seen.nature, 1.0) });
        }
        self.lay();
        views
    }

    pub fn instances(&self) -> &[ScatterInstance] {
        &self.instances
    }
}

impl Figure {
    /// The makeup that Eris says somebody with this body has on.
    fn wears(&self, s: &Seen) -> Option<u32> {
        self.wearing(s.made_up[usize::from(self.man)]?.style)
    }

    fn wearing(&self, style: &str) -> Option<u32> {
        self.makeup.iter().find(|m| m.0 == style).map(|m| m.1)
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
