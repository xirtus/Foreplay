// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Who lives on the reef. Bodies and strokes are Fauna's; here is only where
//! each of them wants to be, and what scares it. Sharks think for themselves:
//! see [`super::shark`].

use super::garden::luck;
use super::shape::kind;
use super::site::Site;
use crate::between::Between;
use crate::look::{Beast, Bone, Corner, EYES, Hung, packed};
use crate::sight::see;
use crate::wave::ease;
use bevy_math::{IVec3, Quat, Vec2, Vec3};
use foreplay_eris::play::{self, Act, Around, Play, Sight, Sort, Spirit};
use foreplay_fauna::moon_jelly::Pulse;
use foreplay_motion::animal::flock::{self, Flock, Haunt, Hunter};
use foreplay_fauna::swim::{Move, Swimmer};
use foreplay_fauna::seabird_life::{self, Doing, Wish};
use foreplay_fauna::decapod::{self, Crawler};
use foreplay_fauna::{bony::{self, Near}, cormorant, hammerhead, reef_shark, fur, salmon, sea_otter, shark, skin::Cover, Body, Pose, batray, dolphin, garibaldi, leopard, moon_jelly, turtle, whale};
use std::collections::HashMap;
use std::f32::consts::TAU;

/// The kinds of animal, by their place in [`Zoo::kinds`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    Garibaldi,
    Shark,
    Ray,
    Turtle,
    Jelly,
    Dolphin,
    Whale,
    Calf,
    Salmon,
    Otter,
    Cormorant,
    Leopard,
    BlueTang,
    YellowTang,
    Barber,
    Sardine,
    Jack,
    Lobster,
    Crab,
    Hammerhead,
    ReefShark,
    Angel,
    Wrasse,
    Grouper,
    BlueRock,
    WolfEel,
    Moray,
    Hermit,
}

impl Who {
    pub const ALL: [Self; 28] = [Self::Garibaldi, Self::Shark, Self::Ray, Self::Turtle, Self::Jelly, Self::Dolphin, Self::Whale, Self::Calf, Self::Salmon, Self::Otter, Self::Cormorant, Self::Leopard, Self::BlueTang, Self::YellowTang, Self::Barber, Self::Sardine, Self::Jack, Self::Lobster, Self::Crab, Self::Hammerhead, Self::ReefShark, Self::Angel, Self::Wrasse, Self::Grouper, Self::BlueRock, Self::WolfEel, Self::Moray, Self::Hermit];

    /// Nobody shoots at these: the gun stays shut.
    #[must_use]
    pub fn sheltered(self) -> bool {
        // a great hammerhead harms nobody, and there are few left
        !matches!(self, Self::Shark | Self::ReefShark) && !self.is_fish()
    }

    /// Small, caught on a spear, eaten by sharks.
    #[must_use]
    pub fn is_fish(self) -> bool {
        matches!(self, Self::Salmon | Self::Sardine | Self::Jack | Self::BlueRock) || self.on_reef()
    }

    /// Small, and at home over one piece of reef.
    #[must_use]
    pub fn on_reef(self) -> bool {
        matches!(self, Self::Garibaldi | Self::BlueTang | Self::YellowTang | Self::Barber | Self::Angel | Self::Wrasse | Self::Grouper)
    }

    /// Goes round and round with hundreds of its kind.
    fn mills(self) -> bool {
        matches!(self, Self::Sardine | Self::Jack)
    }

    /// Walks on the floor.
    fn walks(self) -> bool {
        matches!(self, Self::Lobster | Self::Crab | Self::Hermit)
    }

    /// Lies in a crevice and looks out.
    fn dens(self) -> bool {
        matches!(self, Self::WolfEel | Self::Moray)
    }
}

/// One mesh of an animal, and how far away it is good enough (m, for one of size 1).
pub type Cut = (Vec<Hung>, Vec<u32>, f32);

/// A kind of animal at rest.
#[derive(Clone, Debug)]
pub struct Kind {
    pub lods: Vec<Cut>,
    rest: Vec<Vec3>,
    /// Bone, middle, gaze and radius of each eye.
    eyes: Vec<(usize, Vec3, Vec3, f32)>,
    /// Snout to tail (m).
    pub long: f32,
}

/// All kinds, grown once.
#[derive(Clone, Debug)]
pub struct Zoo {
    pub kinds: Vec<Kind>,
}

/// The same skin with fewer corners: those that share a cell of `h` metres become one.
fn coarser((corners, tris): (&[Hung], &[u32]), h: f32) -> (Vec<Hung>, Vec<u32>) {
    let mut cells: HashMap<(IVec3, [bool; 3], u32), u32> = HashMap::new();
    let mut out: Vec<(Hung, f32)> = Vec::new();
    let map: Vec<u32> = corners
        .iter()
        .map(|c| {
            // the two sides of a thin fin stay apart
            let n = Vec3::from(c.skin.normal);
            // an eye keeps its shape longest
            let eye = c.skin.kind >= kind::EYE;
            let h = if eye { h * 0.3 } else { h };
            let key = ((Vec3::from(c.skin.at) / h).floor().as_ivec3(), [n.x > 0.0, n.y > 0.0, n.z > 0.0], if eye { c.skin.kind.to_bits() } else { 0 });
            let at = *cells.entry(key).or_insert_with(|| {
                out.push((Hung { skin: Corner { at: [0.0; 3], normal: [0.0; 3], colour: [0.0; 3], ..c.skin }, ..*c }, 0.0));
                out.len() as u32 - 1
            });
            let (o, n) = &mut out[at as usize];
            for k in 0..3 {
                o.skin.at[k] += c.skin.at[k];
                o.skin.normal[k] += c.skin.normal[k];
                o.skin.colour[k] += c.skin.colour[k];
            }
            *n += 1.0;
            at
        })
        .collect();
    let corners = out
        .into_iter()
        .map(|(mut c, n)| {
            c.skin.at = c.skin.at.map(|v| v / n);
            c.skin.colour = c.skin.colour.map(|v| v / n);
            if c.skin.kind < kind::EYE {
                c.skin.normal = Vec3::from(c.skin.normal).normalize_or(Vec3::Y).to_array();
            } else {
                c.skin.normal = c.skin.normal.map(|v| v / n);
            }
            c
        })
        .collect();
    let tris = tris.chunks_exact(3).map(|t| [map[t[0] as usize], map[t[1] as usize], map[t[2] as usize]]).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).flatten().collect();
    (corners, tris)
}

/// A hide with this on it, as the picture knows it.
fn hide(c: Cover) -> f32 {
    kind::HIDE + 0.05 * c as u32 as f32
}

/// `cells`: the coarser sizes to make, and how far each one is good for.
fn kind_of(body: &Body, k: f32, near: f32, cells: &[(f32, f32)]) -> Kind {
    let mut hung: Vec<Hung> = body
        .vertices
        .iter()
        .map(|v| {
            // what is naked on a bird: horn of bill and claws, and the skin of its feet and lids
            let k = if k == hide(Cover::Barbs) && v.hair == 0.0 { hide(if v.rough < 0.36 { Cover::Horn } else { Cover::Scutes }) } else { k };
            // the plates of a turtle's shell are smooth and hard, the rest of it is leather
            let k = if k == hide(Cover::Leather) && v.rough < 0.34 { hide(Cover::Horn) } else { k };
            // teeth and the mouth of an eel are smooth
            let eel = k == hide(Cover::Mottled) || k == hide(Cover::Slime);
            let inside = eel && v.rough < 0.24;
            // the ink of a wolf eel's hide makes its fins darker than they were dyed
            let light = if k == hide(Cover::Mottled) && v.hair < 0.0 { 1.7 } else { 1.0 };
            let k = if inside { hide(Cover::Wet) } else { k };
            Hung { skin: Corner { at: v.pos.to_array(), normal: v.normal.to_array(), colour: (v.colour * light).to_array(), kind: k }, bones: v.bones, weights: v.weights, grain: packed(v.grain) }
        })
        .collect();
    let mut tris = body.indices.clone();
    for i in see(body, &EYES, &mut hung, &mut tris) {
        hung[i as usize].skin.kind = kind::GLOSS;
    }
    let ends = body.vertices.iter().map(|v| v.pos.z).fold((f32::MAX, f32::MIN), |a, z| (a.0.min(z), a.1.max(z)));
    let mut lods: Vec<Cut> = cells.iter().map(|(h, far)| (coarser((&hung, &tris), *h), *far)).map(|((c, t), f)| (c, t, f)).collect();
    lods.insert(0, (hung, tris, near));
    Kind { lods, rest: body.rest.clone(), eyes: body.eyes.iter().map(|e| (e.bone, e.at, e.gaze, e.radius)).collect(), long: ends.1 - ends.0 }
}

/// One with a coat: `wide` is how much wider its locks become, now that they are bundles of single hairs.
/// `thin`: how many times fewer locks, and how far away that is enough; `cells` are for beyond, without locks.
fn furred(body: &Body, wide: f32, near: f32, thin: &[(usize, f32)], cells: &[(f32, f32)]) -> Kind {
    let mut k = kind_of(body, hide(Cover::Fur), near, &[]);
    let (mut all, tris, _) = k.lods.remove(0);
    let locks: Vec<u32> = body
        .locks
        .iter()
        .flat_map(|r| r.clone().step_by(7))
        .collect();
    let mut is_lock = vec![false; all.len()];
    for (n, first) in locks.iter().enumerate() {
        for j in 0..7 {
            let c = &mut all[*first as usize + j];
            is_lock[*first as usize + j] = true;
            c.skin.kind = kind::LOCK + (n * 5 % 8) as f32 + 0.9 * fur::ALONG[j];
            c.grain[3] = (fur::ACROSS[j] * 127.0) as i8;
        }
    }
    // the shortest hair is only seen on the skin
    let at = |i: u32| body.vertices[i as usize].pos;
    let locks: Vec<u32> = locks
        .into_iter()
        .filter(|i| at(*i).midpoint(at(i + 1)).distance(at(i + 6)) > 0.0055)
        .collect();
    // the skin below; where no hair grows it is bare, with corners of its own
    let mut skin = Vec::new();
    let mut bare: HashMap<u32, u32> = HashMap::new();
    for t in tris.chunks_exact(3).filter(|t| !is_lock[t[0] as usize]) {
        let naked = t.iter().any(|i| {
            body.vertices
                .get(*i as usize)
                .is_some_and(|v| v.hair < 0.0006)
                && all[*i as usize].skin.kind < kind::PLAIN
                && all[*i as usize].skin.kind > kind::HAIR
        });
        skin.extend(t.iter().map(|i| {
            if !naked {
                return *i;
            }
            *bare.entry(*i).or_insert_with(|| {
                let mut c = all[*i as usize];
                c.skin.kind = hide(Cover::Paw);
                all.push(c);
                all.len() as u32 - 1
            })
        }));
    }
    let with = |each: usize, wide: f32| {
        let (mut c, mut t) = (all.clone(), skin.clone());
        for first in locks.iter().step_by(each) {
            // long hair does not lie as even as scales do: each lock goes a little its own way, over its neighbours
            let f = *first as usize;
            let root = (Vec3::from(c[f].skin.at) + Vec3::from(c[f + 1].skin.at)) * 0.5;
            let long = Vec3::from(c[f + 6].skin.at).distance(root);
            let loose = ease(0.004, 0.018, long);
            let luck = |k: usize| luck(f, 700 + k as u32) - 0.5;
            let up = Vec3::from(c[f].skin.normal);
            let turn = Quat::from_axis_angle(up, luck(0) * 0.55 * loose);
            let stretch = 1.0 + loose * (0.12 + 0.7 * luck(1));
            for j in 0..7 {
                let v = &mut c[f + j].skin;
                let along = fur::ALONG[j];
                let off = turn * (Vec3::from(v.at) - root);
                let bend = up.cross(off.normalize_or(Vec3::X))
                    * luck(2)
                    * 0.45
                    * long
                    * along
                    * along
                    * loose;
                v.at = (root + off * stretch + bend + up * luck(3) * 0.07 * long * along * loose)
                    .to_array();
                v.normal = (turn * Vec3::from(v.normal)).to_array();
            }
            for r in 0..3 {
                let (a, b) = (*first as usize + 2 * r, *first as usize + 2 * r + 1);
                let (p, q) = (Vec3::from(c[a].skin.at), Vec3::from(c[b].skin.at));
                let (m, h) = ((p + q) * 0.5, (q - p) * 0.5 * wide);
                (c[a].skin.at, c[b].skin.at) = ((m - h).to_array(), (m + h).to_array());
            }
            t.extend([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6].map(|i| first + i));
        }
        packed_down(&c, &t)
    };
    let (c, t) = with(1, wide);
    k.lods.push((c, t, near));
    for (each, far) in thin {
        let (c, t) = with(*each, wide * (*each as f32).sqrt());
        k.lods.push((c, t, *far));
    }
    k.lods.extend(cells.iter().map(|(h, far)| {
        let (c, t) = coarser((&all, &skin), *h);
        (c, t, *far)
    }));
    k
}

/// Only the corners that some triangle has.
fn packed_down(corners: &[Hung], tris: &[u32]) -> (Vec<Hung>, Vec<u32>) {
    let (mut new, mut out) = (vec![u32::MAX; corners.len()], Vec::new());
    let t = tris
        .iter()
        .map(|i| {
            let n = &mut new[*i as usize];
            if *n == u32::MAX {
                *n = out.len() as u32;
                out.push(corners[*i as usize]);
            }
            *n
        })
        .collect();
    (out, t)
}

/// One that Fauna makes in three sizes: how far each is good for, and the cells of what is seen from farther off.
fn sized(bodies: Vec<Body>, k: f32, far: &[f32], last: (f32, f32)) -> Kind {
    let n = far.len() - 1;
    let mut all: Option<Kind> = None;
    for (j, (mut body, far)) in bodies.into_iter().zip(far).enumerate() {
        // so far off the painted eyes will do
        if j > 0 {
            body.eyes.clear();
        }
        let one = kind_of(&body, k, *far, if j == n { std::slice::from_ref(&last) } else { &[] });
        match &mut all {
            Some(a) => a.lods.extend(one.lods),
            None => all = Some(one),
        }
    }
    all.unwrap_or_else(|| kind_of(&Body::default(), k, 0.0, &[]))
}

fn grow(who: Who) -> Kind {
    let fish = |p: &'static bony::Plan, cover: Cover, far: [f32; 3]| sized([Near::Close, Near::School, Near::Far].map(|n| p.grow(n)).into(), hide(cover), &far, (0.022, 60.0));
    let shell = |p: &'static decapod::Plan| sized([decapod::Near::Close, decapod::Near::Far].map(|n| p.grow(n)).into(), hide(Cover::Horn), &[1.5, 9.0], (0.022, 26.0));
    match who {
        Who::BlueTang => fish(&bony::reef::BLUE_TANG, Cover::Wet, [1.2, 5.0, 14.0]),
        Who::YellowTang => fish(&bony::reef::YELLOW_TANG, Cover::Wet, [1.0, 4.5, 14.0]),
        Who::Barber => fish(&bony::reef::BARBER, Cover::FineScales, [1.0, 4.5, 14.0]),
        Who::Sardine => fish(&bony::open::SARDINE, Cover::FineScales, [0.8, 2.6, 9.0]),
        Who::Jack => fish(&bony::rare::GREEN_JACK, Cover::Wet, [1.6, 6.0, 22.0]),
        Who::Lobster => shell(&decapod::lobster::SPINY),
        Who::Crab => shell(&decapod::crab::DUNGENESS),
        Who::Hermit => sized([decapod::Near::Close, decapod::Near::Far].map(|n| decapod::hermit::BLUEBAND.grow(n)).into(), hide(Cover::Horn), &[0.6, 3.0], (0.007, 9.0)),
        Who::Angel => fish(&bony::cortez::CORTEZ_ANGEL, Cover::FineScales, [2.0, 5.5, 16.0]),
        Who::Wrasse => fish(&bony::cortez::CORTEZ_RAINBOW, Cover::FineScales, [0.9, 3.0, 9.0]),
        Who::Grouper => fish(&bony::cortez::LEOPARD_GROUPER, Cover::FineScales, [4.0, 9.0, 24.0]),
        Who::BlueRock => fish(&bony::cortez::BLUE_ROCKFISH, Cover::FineScales, [2.0, 5.5, 16.0]),
        Who::WolfEel => fish(&bony::eel::WOLF_EEL, Cover::Mottled, [4.0, 9.0, 24.0]),
        Who::Moray => fish(&bony::eel::GREEN_MORAY, Cover::Slime, [4.0, 9.0, 24.0]),
        Who::Hammerhead => kind_of(&hammerhead::GREAT_HAMMERHEAD.grow(), hide(Cover::Denticles), 10.0, &[(0.020, 24.0), (0.055, 90.0)]),
        Who::ReefShark => kind_of(&reef_shark::GREY_REEF.grow(), hide(Cover::Denticles), 6.0, &[(0.012, 16.0), (0.032, 70.0)]),
        Who::Garibaldi => kind_of(&garibaldi::grow(), hide(Cover::Scales), 1.6, &[(0.004, 4.0), (0.011, 11.0), (0.024, 60.0)]),
        Who::Shark => kind_of(&shark::GREAT_WHITE.grow(), hide(Cover::Denticles), 11.0, &[(0.022, 24.0), (0.060, 90.0)]),
        Who::Leopard => kind_of(&leopard::grow(), hide(Cover::Denticles), 5.0, &[(0.012, 14.0), (0.032, 70.0)]),
        Who::Ray => kind_of(&batray::grow(), hide(Cover::Denticles), 5.0, &[(0.016, 14.0), (0.045, 70.0)]),
        Who::Turtle => kind_of(&turtle::grow(), hide(Cover::Leather), 6.0, &[(0.012, 15.0), (0.034, 70.0)]),
        Who::Jelly => {
            let c = moon_jelly::grow();
            let mut k = kind_of(&c.body, kind::GLASS, 3.0, &[]);
            // how much light each place holds back goes where its own colour is weakest
            for (v, stop) in k.lods[0].0.iter_mut().zip(&c.stop) {
                v.skin.kind = kind::GLASS + stop.clamp(0.0, 0.98) * 0.45;
            }
            let (corners, tris, _) = &k.lods[0];
            let (a, b) = coarser((corners, tris), 0.012);
            k.lods.push((a, b, 60.0));
            k
        }
        Who::Dolphin => kind_of(&dolphin::BOTTLENOSE.grow(), hide(Cover::Wet), 12.0, &[(0.035, 30.0), (0.08, 90.0)]),
        Who::Whale => kind_of(&whale::grow(false), hide(Cover::Wet), 40.0, &[(0.25, 200.0)]),
        Who::Salmon => kind_of(&salmon::grow(), hide(Cover::FineScales), 2.5, &[(0.007, 7.0), (0.020, 60.0)]),
        Who::Otter => furred(&sea_otter::grow(90_000), 0.72, 3.0, &[(3, 8.0), (9, 16.0)], &[(0.016, 24.0), (0.040, 70.0)]),
        Who::Cormorant => kind_of(&cormorant::DOUBLE_CRESTED.standing(), hide(Cover::Barbs), 5.0, &[(0.006, 12.0), (0.016, 60.0)]),
        Who::Calf => kind_of(&whale::grow(true), hide(Cover::Wet), 20.0, &[(0.10, 200.0)]),
    }
}

impl Zoo {
    #[must_use]
    pub fn new() -> Self {
        let kinds = std::thread::scope(|s| {
            let all: Vec<_> = Who::ALL.iter().map(|w| s.spawn(|| grow(*w))).collect();
            all.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        Self { kinds }
    }

    #[must_use]
    pub fn kind(&self, who: Who) -> &Kind {
        &self.kinds[who as usize]
    }
}

impl Default for Zoo {
    fn default() -> Self {
        Self::new()
    }
}

/// The part of an animal that moves it, each as Fauna made it.
#[derive(Clone, Debug)]
pub enum Mover {
    Fish(Swimmer),
    /// Bites.
    Hunter(Box<shark::Hunter>),
    Ray(batray::Ray),
    Turtle(turtle::Rower),
    Jelly(Pulse),
    Raft(sea_otter::Raft),
    /// Lies in its hole, its head out.
    Den(Box<Den>),
    /// Walks, and stands with every foot on the floor.
    Floor(Box<(Crawler, Pose)>),
    /// Floats, and dives after fish.
    Bird(Box<seabird_life::Life>),
}

impl Mover {
    #[must_use]
    pub fn at(&self) -> Vec3 {
        match self {
            Self::Fish(s) => s.at,
            Self::Den(d) => d.body.at,
            Self::Hunter(s) => s.way.at,
            Self::Ray(r) => r.way.at,
            Self::Turtle(t) => t.way.at,
            Self::Jelly(j) => j.at,
            Self::Raft(o) => o.at,
            Self::Floor(c) => c.0.at,
            Self::Bird(b) => b.sit.at,
        }
    }

    pub fn put(&mut self, at: Vec3) {
        match self {
            Self::Fish(s) => s.at = at,
            Self::Den(d) => d.body.at = at,
            Self::Hunter(s) => s.way.at = at,
            Self::Ray(r) => r.way.at = at,
            Self::Turtle(t) => t.way.at = at,
            Self::Jelly(j) => j.at = at,
            Self::Raft(o) => o.at = at,
            Self::Floor(c) => c.0.at = at,
            Self::Bird(b) => b.sit.at = at,
        }
    }

    /// The way it points, and how fast it goes.
    #[must_use]
    pub fn way(&self) -> (Vec3, f32) {
        match self {
            Self::Fish(s) => (s.ahead(), s.speed),
            Self::Den(d) => (d.body.ahead(), 0.0),
            Self::Hunter(s) => (s.way.ahead(), s.way.speed),
            Self::Ray(r) => (r.way.ahead(), r.way.speed),
            Self::Turtle(t) => (t.way.ahead(), t.way.speed),
            Self::Jelly(j) => (j.turn * Vec3::Y, j.speed),
            Self::Raft(o) => (Vec3::new(o.yaw.sin(), 0.0, o.yaw.cos()), o.speed),
            Self::Floor(c) => (Vec3::new(c.0.yaw.sin(), 0.0, c.0.yaw.cos()), Vec2::from(c.0.speed).length()),
            Self::Bird(b) => (Vec3::new(b.sit.yaw.sin(), 0.0, b.sit.yaw.cos()), b.sit.speed),
        }
    }

    /// `sea` and `bed` are the height of the water and of the floor at a place (x, z), for those that float and dive.
    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool, sea: impl Fn(Vec2) -> f32, bed: impl Fn(Vec2) -> f32) {
        match self {
            Self::Fish(s) => s.step(dt, place, hurry),
            Self::Den(d) => d.step(dt, hurry),
            Self::Hunter(s) => s.step(dt, place, hurry),
            Self::Ray(r) => r.step(dt, place, hurry),
            Self::Turtle(t) => t.step(dt, place, hurry),
            Self::Jelly(j) => j.step(dt, place),
            Self::Raft(o) => o.step(dt, place, sea),
            Self::Floor(c) => {
                c.0.step(dt, place, hurry);
                c.0.at.y = bed(Vec2::new(c.0.at.x, c.0.at.z));
                c.1 = c.0.pose(&|x, z| bed(Vec2::new(x, z)));
            }
            Self::Bird(b) => {
                // it goes down for a fish, and is left to come up and swallow it
                let hunts = matches!(b.wish, Wish::Fish { .. });
                b.wish = match b.doing {
                    Doing::Sitting if place.y < -0.8 => Wish::Fish { at: place },
                    Doing::Chasing if hunts && place.y < -0.8 => Wish::Fish { at: place },
                    _ => Wish::Sit { at: b.sit.at },
                };
                b.step(dt, |p| bed(Vec2::new(p.x, p.z)), |p| sea(Vec2::new(p.x, p.z)));
                b.news();
            }
        }
    }

    fn pose(&self) -> Pose {
        match self {
            Self::Fish(s) => s.pose(),
            Self::Den(d) => d.body.pose(),
            Self::Hunter(s) => s.pose(),
            Self::Ray(r) => r.pose(),
            Self::Turtle(t) => t.pose(),
            Self::Jelly(j) => j.pose(),
            Self::Raft(o) => o.pose(),
            Self::Floor(c) => c.1.clone(),
            Self::Bird(b) => b.pose(),
        }
    }
}

/// An eel in its hole: it slides out to look round, and back when somebody comes too near.
#[derive(Clone, Debug)]
pub struct Den {
    body: Swimmer,
    /// Where it lies when it is as far out as it comes, and which way it looks then.
    at: Vec3,
    yaw: f32,
    tilt: f32,
    /// How far it comes out (m).
    slide: f32,
    /// How far it has drawn back, 0 to 1.
    back: f32,
    time: f32,
}

impl Den {
    fn step(&mut self, dt: f32, hides: bool) {
        self.time += dt;
        let t = self.time;
        let lazy = 0.24 + 0.24 * (t * 0.17).sin() * (t * 0.071 + 1.0).sin();
        let want = if hides { 1.0 } else { lazy };
        // back in a moment, out again only slowly
        self.back += (want - self.back) * (1.0 - (-dt * if want > self.back + 0.3 { 3.5 } else { 0.5 }).exp());
        let look = 0.13 * (t * 0.31).sin() + 0.07 * (t * 0.83 + 2.0).sin();
        self.body.hang = Some(self.tilt + 0.05 * (t * 0.43).sin());
        self.body.step(dt, self.body.at, false);
        self.body.yaw = self.yaw + look;
        self.body.speed = 0.0;
        let way = Vec3::new(self.yaw.sin(), 0.0, self.yaw.cos()) * self.tilt.cos() + Vec3::Y * self.tilt.sin();
        self.body.at = self.at - way * self.slide * self.back;
    }
}

/// A hole for something `long` and `thick` (m) round `mid`: where its snout is when it looks out, and which way.
/// Its head is in open water, all behind its neck inside the rock, and where it comes out rock stands round it.
fn hole(site: &Site, mid: Vec3, wide: f32, long: f32, thick: f32, id: usize) -> Option<(Vec3, Vec3)> {
    let mut best: Option<(f32, Vec3, Vec3)> = None;
    for j in 0..24_000 {
        let roll = |n| luck(id * 24_001 + j, n);
        let (x, z) = (mid.x + (roll(171) - 0.5) * 2.0 * wide, mid.z + (roll(172) - 0.5) * 2.0 * wide);
        let floor = site.floor(x, z);
        if floor < -19.0 {
            continue;
        }
        let snout = Vec3::new(x, floor + 0.18 + thick + 1.1 * roll(173) * roll(178), z);
        let (far, out) = site.stone(snout);
        if !(0.16..0.42).contains(&far) || site.room(snout).0 < 0.13 + thick {
            continue;
        }
        // out of the rock, more or less
        let a = out.x.atan2(out.z) + 1.4 * (roll(174) - 0.5);
        let way = Vec3::new(a.sin(), 0.10, a.cos()).normalize();
        if !(1..=4).all(|k| site.room(snout + way * 0.25 * k as f32).0 > 0.15) {
            continue;
        }
        // where its neck goes in
        let Some(door) = (3..13).map(|k| 0.04 * k as f32).find(|s| site.stone(snout - way * *s).0 < 0.0) else { continue };
        let hidden = (0..=12).all(|k| {
            let s = door + thick * 1.3 + (long - door - thick * 1.3) * k as f32 / 12.0;
            let thin = thick * (1.2 - 0.8 * s / long);
            site.stone(snout - way * s).0 < -thin || site.floor(snout.x - way.x * s, snout.z - way.z * s) > snout.y - way.y * s + thin + 0.15
        });
        if door < 0.20 || !hidden {
            continue;
        }
        // rock stands round the door
        let (side, lip) = (Vec3::Y.cross(way).normalize(), snout - way * (door - 0.09));
        let round = (0..8).map(|k| {
            let (s, c) = (k as f32 / 8.0 * TAU).sin_cos();
            (0.12 - site.room(lip + (side * c + side.cross(way) * s) * (thick + 0.12)).0).clamp(0.0, 0.2)
        }).sum::<f32>();
        if best.is_none_or(|b| round > b.0) {
            best = Some((round, snout, way));
        }
    }
    best.map(|b| (b.1, b.2))
}

/// One animal.
#[derive(Clone, Debug)]
pub struct Animal {
    pub who: Who,
    pub mover: Mover,
    /// Larger or smaller than Fauna's.
    pub size: f32,
    pub tint: Vec3,
    /// 0 is dead.
    pub health: f32,
    /// How frightened, 0 to 1, and of what place.
    fear: f32,
    from: Vec3,
    own: f32,
    school: usize,
    place: Vec3,
    think: f32,
    /// Fleeing with the others of its school.
    darts: bool,
    /// Seconds it can stay under, for those that breathe air.
    lungs: f32,
    /// How fast rocks and the surface ease it out of their way, in metres a second.
    shove: Vec3,
    /// Which way it is heading for its place, eased.
    heads: Vec3,
    /// How curious and playful it is, for those who are, and what it would like now.
    play: Option<Box<Play>>,
    wish: play::Wish,
    leap: Option<Leap>,
    /// Leaps after a friend at this time.
    joins: Option<f32>,
}

/// One leap out of the water, from the climb until it has levelled out again.
#[derive(Clone, Copy, Debug)]
struct Leap {
    vel: Vec3,
    /// How fast it means to leave the water, and which way.
    out: Vec3,
    /// Its middle has been out.
    flew: bool,
}

/// Where a dolphin broke the surface, going out or coming in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Splash {
    pub at: Vec3,
    pub vel: Vec3,
}

impl Animal {
    /// Its middle, its head and its tail, for something as long as a dolphin.
    fn along(&self) -> [Vec3; 3] {
        let (at, way) = (self.at(), self.mover.way().0 * self.size);
        [at, at + way * 0.65, at - way * 1.1]
    }

    /// Out of the water, or on its way there.
    #[must_use]
    pub fn leaps(&self) -> bool {
        self.leap.is_some()
    }

    /// Just in again, with air still about it.
    #[must_use]
    pub fn sheds(&self) -> bool {
        self.leap.is_some_and(|l| l.flew) && matches!(&self.mover, Mover::Fish(s) if !s.aloft)
    }

    /// Begins to climb for a leap, from where it is. Says whether it can.
    fn takes_off(&mut self, site: &Site, time: f32, diver: Vec3) -> bool {
        let (p, own) = (self.at(), self.own);
        let Mover::Fish(s) = &self.mover else { return false };
        let way = Vec3::new(s.yaw.sin(), 0.0, s.yaw.cos());
        let deep = site.sea(p.x, p.z, time) - p.y;
        // open water ahead, to come down in
        let free = (0..8).all(|k| {
            let q = p + way * 2.0 * k as f32;
            site.floor(q.x, q.z) < -4.5 && q.with_y(0.0).distance(diver.with_y(0.0)) > 3.5
        });
        if self.leap.is_some() || !free || !(1.8..7.0).contains(&deep) {
            return false;
        }
        // as filmed: mostly low and long, its back just out; some clear of the water; in play now and then steep and high
        let roll = |n| luck((time * 8.0) as usize + self.size.to_bits() as usize % 977, n);
        let (up, on) = match roll(162) {
            r if r < 0.5 => (2.8, 6.6),
            r if r < 0.85 => (4.2, 6.4),
            _ => (5.0, 4.4),
        };
        let (up, on) = (up + 0.4 * roll(160) + 0.2 * own, on + 0.8 * (roll(161) - 0.5));
        self.leap = Some(Leap { vel: s.ahead() * s.speed, out: way * on + Vec3::Y * up, flew: false });
        true
    }

    /// On with its leap: the climb, the flight by its weight alone, and the way down until it swims again.
    fn flies(&mut self, dt: f32, site: &Site, time: f32) -> Option<Splash> {
        let mut l = self.leap?;
        let Mover::Fish(s) = &mut self.mover else { return None };
        let sea = site.sea(s.at.x, s.at.z, time);
        let was = s.aloft;
        let at = s.at;
        // its own step keeps the body going; the way is ours
        s.step(dt, at + l.vel.normalize_or(Vec3::Z) * 40.0, true);
        let high = at.y - sea;
        s.aloft = high > 0.0;
        if s.aloft {
            l.vel.y -= 9.81 * dt;
            l.flew = true;
        } else if l.flew {
            // the water takes its speed, and it levels out below
            let to = l.vel.with_y(0.0).normalize_or(Vec3::Z) * 3.4 - Vec3::Y * 0.4;
            l.vel += (to - l.vel) * (1.0 - (-2.4 * dt).exp());
        } else {
            l.vel += (l.out - l.vel).clamp_length_max(9.0 * dt);
        }
        s.at = at + l.vel * dt;
        let to = l.vel.normalize_or(Vec3::Z);
        s.yaw = to.x.atan2(to.z);
        // its body has weight: it turns after its way
        s.tilt += (to.y.clamp(-0.95, 0.95).asin() - s.tilt) * (1.0 - (-14.0 * dt).exp());
        s.speed = l.vel.length();
        self.leap = (!(l.flew && !s.aloft && l.vel.y > -0.7)).then_some(l);
        (s.aloft != was).then_some(Splash { at: at.with_y(sea), vel: l.vel })
    }

    /// What it would like to do goes into the moves of its body. Gives where it turns to.
    fn acts(&mut self, to: Vec3) -> Vec3 {
        let (p, w, own) = (self.at(), self.wish, self.own);
        let Mover::Fish(s) = &mut self.mover else { return to };
        if self.who != Who::Dolphin {
            return to;
        }
        s.lean = w.lean;
        if w.starts {
            let left = own > 0.5;
            match w.act {
                Act::Roll => s.play(Move::Roll { left, turns: if own > 0.7 { 2 } else { 1 } }),
                Act::Nudge => s.play(Move::Nudge),
                Act::Inspect if own > 0.4 => s.play(Move::Tilt { left }),
                Act::Inspect => s.play(Move::Nod),
                _ => false,
            };
        }
        // it looks at things nearly still, and turns its beak to them
        let there = p.distance(to) < if s.hang.is_some() { 2.4 } else { 1.4 };
        let face = w.face.filter(|_| w.act == Act::Inspect && there);
        s.hang = face.map(|f| ((f.y - p.y) / f.distance(p).max(0.1)).clamp(-0.9, 0.9).asin());
        // first it stops, then it turns
        face.filter(|_| s.speed < 0.7).unwrap_or(to)
    }

    /// `id` is its luck: light or dark, bold or shy.
    #[must_use]
    pub fn new(who: Who, mut mover: Mover, size: f32, id: usize) -> Self {
        let place = mover.at();
        if let Mover::Fish(s) = &mut mover {
            // a larger one beats its tail more slowly
            s.size = size;
        }
        Self {
            who,
            mover,
            size,
            tint: Vec3::splat(0.9 + 0.2 * luck(id, 95)),
            health: if who.is_fish() { 12.0 } else { 100.0 },
            fear: 0.0,
            from: Vec3::ZERO,
            own: luck(id, 96),
            school: 0,
            place,
            think: luck(id, 97) * 0.5,
            darts: false,
            lungs: 25.0 + 70.0 * luck(id, 98),
            shove: Vec3::ZERO,
            heads: Vec3::ZERO,
            play: (who == Who::Dolphin).then(|| Box::new(Play::new(Spirit::DOLPHIN.one(id as u32), 2.6 * size, id as u32))),
            wish: play::Wish::default(),
            leap: None,
            joins: None,
        }
    }

    #[must_use]
    pub fn at(&self) -> Vec3 {
        self.mover.at()
    }

    /// What it does out of curiosity or for fun.
    #[must_use]
    pub fn wish(&self) -> play::Wish {
        self.wish
    }

    /// Frightens it: `how` much, by something at `from`.
    pub fn scare(&mut self, how: f32, from: Vec3) {
        if how > self.fear {
            self.fear = how.min(1.0);
            self.from = from;
        }
    }

    /// A place on its body, `along` from the snout (0) to the tail (1).
    #[must_use]
    pub fn spot(&self, zoo: &Zoo, along: f32) -> Vec3 {
        let (way, _) = self.mover.way();
        self.at() + way * zoo.kind(self.who).long * self.size * (0.45 - along)
    }

    /// Its left or its right eye now: the middle, the way it looks, the radius.
    #[must_use]
    pub fn eye(&self, zoo: &Zoo, right: bool) -> Option<(Vec3, Vec3, f32)> {
        let k = zoo.kind(self.who);
        let (bone, at, gaze, r) = *k.eyes.get(usize::from(right))?;
        let (turn, start) = *self.mover.pose().joints.get(bone)?;
        let q = start + turn * (at - k.rest[bone]);
        Some((self.at() + (q - self.at()) * self.size, turn * gaze, r * self.size))
    }

    /// The corner of its skin where something goes in that comes along `way` and has got to `at`.
    #[must_use]
    pub fn entry(&self, zoo: &Zoo, at: Vec3, way: Vec3) -> usize {
        let bones: Vec<(Quat, Vec3)> = self.bones(zoo).collect();
        let all = zoo.kind(self.who).lods.first().map_or(&[][..], |l| &l.0);
        let off = |c: &Hung| {
            let (p, n) = hung(c, &bones, self.size);
            let d = p - at;
            // beside the way it came; the side it would leave by is no good
            (d - way * d.dot(way)).length_squared() + if n.dot(way) < 0.0 { 0.0 } else { 1e3 }
        };
        all.iter().enumerate().map(|(k, c)| (off(c), k)).min_by(|a, b| a.0.total_cmp(&b.0)).map_or(0, |m| m.1)
    }

    /// Where that corner is now, and which way is out.
    #[must_use]
    pub fn corner(&self, zoo: &Zoo, k: usize) -> (Vec3, Vec3) {
        let bones: Vec<(Quat, Vec3)> = self.bones(zoo).collect();
        zoo.kind(self.who).lods.first().and_then(|l| l.0.get(k)).map_or((self.at(), Vec3::Y), |c| hung(c, &bones, self.size))
    }

    /// Five places along it from the snout to the tail, bent as it is now.
    #[must_use]
    pub fn spine(&self, zoo: &Zoo) -> Vec<Vec3> {
        let bones: Vec<(Quat, Vec3)> = self.bones(zoo).collect();
        let k = zoo.kind(self.who);
        [0.02, 0.24, 0.48, 0.74, 0.97]
            .map(|along| {
                let p = Vec3::Z * k.long * (0.45 - along);
                // carried by the bone that is nearest at rest
                let near = k.rest.iter().zip(&bones).min_by(|a, b| a.0.distance_squared(p).total_cmp(&b.0.distance_squared(p)));
                near.map_or(self.at(), |(_, (turn, add))| *turn * p * self.size + *add)
            })
            .to_vec()
    }

    /// The bones and the piece of the picture.
    ///
    /// `seen` are its last two steps, `t` how far it is from one to the other.
    pub fn show(&self, seen: &Between, t: f32, beasts: &mut Vec<Beast>, bones: &mut Vec<Bone>) {
        let first = bones.len() as u32;
        seen.show(t, bones);
        beasts.push(Beast { model: self.who as usize, first, size: self.size, tint: self.tint, at: seen.at(t) });
    }

    /// Keeps the step it has just made, to be drawn.
    pub fn keep(&self, zoo: &Zoo, seen: &mut Between) {
        seen.step(self.at(), self.who as usize, |out| out.extend(self.bones(zoo).map(|(turn, add)| [turn.to_array(), add.extend(0.0).to_array()])));
    }

    /// How each bone turns, and what it adds.
    fn bones(&self, zoo: &Zoo) -> impl Iterator<Item = (Quat, Vec3)> {
        let at = self.at();
        let pose = self.mover.pose();
        // one that died hangs belly up
        let over = Quat::from_axis_angle(self.mover.way().0, if self.health > 0.0 { 0.0 } else { 2.6 });
        let size = self.size;
        pose.joints.into_iter().zip(&zoo.kind(self.who).rest).map(move |((turn, start), rest)| {
            let turn = over * turn;
            (turn, at + over * (start - at) * size - turn * *rest * size)
        })
    }
}

/// A corner on its bones: where, and which way is out.
fn hung(c: &Hung, bones: &[(Quat, Vec3)], size: f32) -> (Vec3, Vec3) {
    let (p, n) = (Vec3::from(c.skin.at) * size, Vec3::from(c.skin.normal));
    let sum = c.bones.iter().zip(&c.weights).filter(|w| *w.1 > 0.0).filter_map(|(b, w)| Some((bones.get(*b as usize)?, *w))).fold((Vec3::ZERO, Vec3::ZERO), |s, ((turn, add), w)| (s.0 + (*turn * p + *add) * w, s.1 + *turn * n * w));
    (sum.0, sum.1.normalize_or(Vec3::Y))
}

/// Animals that keep together.
#[derive(Clone, Debug)]
struct School {
    who: Who,
    at: Vec3,
    to: Vec3,
    wait: f32,
    wide: f32,
    luck: usize,
    /// Those that go by each other and not by a place of their own, and the first of them in `all`.
    flock: Option<(Box<Flock>, usize)>,
}

impl School {
    /// `long` is how long one of them is (m), `speed` how fast they go at their ease.
    fn flocks(&mut self, l: &[Animal], first: usize, long: f32, speed: f32) {
        let mut f = Flock::new(flock::school(long, speed), l.len() - first, self.at, Vec3::X, self.luck as u64);
        for (k, a) in l[first..].iter().enumerate() {
            f.tell(k, a.at(), true);
        }
        self.flock = Some((Box::new(f), first));
    }

    /// Says each of them where to go. `diver` and how near it may come, and what else they fear.
    fn drives(&mut self, all: &mut [Animal], dt: f32, diver: Hunter, danger: Option<Vec3>) {
        let Some((flock, first)) = &mut self.flock else { return };
        let all = &mut all[*first..*first + flock.mates.len()];
        let mut hunters = vec![diver];
        hunters.extend(danger.map(|at| Hunter { at, sees: 4.0 }));
        // a bang or a bite that one of them has just felt
        hunters.extend(all.iter().filter(|a| a.fear > 0.6).max_by(|a, b| a.fear.total_cmp(&b.fear)).map(|a| Hunter { at: a.from, sees: 1.5 }));
        for (k, a) in all.iter().enumerate() {
            flock.tell(k, a.at(), a.health > 0.0);
        }
        flock.step(dt, &Haunt { centre: self.at, round: self.wide + 3.0, between: [self.at.y - 0.9, self.at.y + 0.9] }, &hunters);
        for (k, a) in all.iter_mut().enumerate() {
            let wish = flock.wish(k);
            a.place = a.at() + wish.normalize_or(Vec3::X) * wish.length().max(1.2);
            a.darts = flock.fright(k) > 0.35;
        }
    }
}

/// Numbers of what the dolphins may look at: animals have their own, from 0.
const DIVER: u32 = 1 << 20;
const BUBBLES: u32 = DIVER + 1;

/// Where the big ones pass by, beyond the wall.
const DEEP_LANE: f32 = -118.0;

#[derive(Clone, Debug)]
pub struct Life {
    pub all: Vec<Animal>,
    schools: Vec<School>,
    time: f32,
    turn: usize,
    /// The last cloud of bubbles, and when it was let go.
    puff: (Vec3, f32),
    /// Until when the dolphins have no time to play.
    called: f32,
    /// Where dolphins broke the surface in the last step.
    pub splashes: Vec<Splash>,
}

/// What the animals of the reef should know of this moment.
#[derive(Clone, Copy, Debug)]
pub struct News {
    pub diver: Vec3,
    pub vel: Vec3,
    /// The way they look.
    pub aim: Vec3,
    /// Where a shark means business, if one does.
    pub danger: Option<Vec3>,
}

impl Life {
    /// `many` 1 is the full reef.
    #[must_use]
    pub fn new(site: &Site, many: f32) -> Self {
        let mut l = Self { all: Vec::new(), schools: Vec::new(), time: 0.0, turn: 0, puff: (Vec3::ZERO, -99.0), called: -99.0, splashes: Vec::new() };
        let count = |n: f32| (n * many).ceil() as usize;
        let reef = |k: usize| {
            // a place just over the reef, not too deep
            (0..400).map(|j| (luck(k * 401 + j, 71) * 180.0 - 90.0, luck(k * 401 + j, 72) * 120.0 - 62.0)).find(|(x, z)| site.rock(*x, *z) > 0.4 && site.floor(*x, *z) > -17.0).map_or(Vec3::new(0.0, -8.0, 10.0), |(x, z)| Vec3::new(x, site.floor(x, z) + 1.5, z))
        };
        for s in 0..count(9.0) {
            let at = if s == 0 { Vec3::new(-3.0, site.floor(-3.0, 9.0) + 1.6, 9.0) } else { reef(s) };
            l.schools.push(School { who: Who::Garibaldi, at, to: at, wait: 5.0 * luck(s, 73), wide: 1.1 + 1.2 * luck(s, 74), luck: s, flock: None });
            for k in 0..(6 + (luck(s, 75) * 12.0) as usize) {
                let id = s * 64 + k;
                let p = at + Vec3::new(luck(id, 76) - 0.5, luck(id, 77) * 0.6, luck(id, 78) - 0.5) * 3.0;
                l.add(Who::Garibaldi, Mover::Fish(garibaldi::swimmer(p, luck(id, 79) * TAU, luck(id, 80) * 9.0)), 0.7 + 0.45 * luck(id, 81), s, id);
            }
        }
        // tangs and butterflyfish graze the reef in small bands
        for (n, (who, plan, many)) in [
            (Who::BlueTang, &bony::reef::BLUE_TANG, 12.0),
            (Who::YellowTang, &bony::reef::YELLOW_TANG, 11.0),
            (Who::Barber, &bony::reef::BARBER, 7.0),
            (Who::BlueTang, &bony::reef::BLUE_TANG, 9.0),
            (Who::YellowTang, &bony::reef::YELLOW_TANG, 8.0),
            (Who::Barber, &bony::reef::BARBER, 5.0),
            // angelfish go in pairs, wrasses in bands close over the rock, groupers nearly alone
            (Who::Angel, &bony::cortez::CORTEZ_ANGEL, 2.0),
            (Who::Wrasse, &bony::cortez::CORTEZ_RAINBOW, 16.0),
            (Who::Grouper, &bony::cortez::LEOPARD_GROUPER, 2.0),
            (Who::Angel, &bony::cortez::CORTEZ_ANGEL, 2.0),
            (Who::Wrasse, &bony::cortez::CORTEZ_RAINBOW, 14.0),
            (Who::Angel, &bony::cortez::CORTEZ_ANGEL, 2.0),
            (Who::Grouper, &bony::cortez::LEOPARD_GROUPER, 3.0),
        ].into_iter().enumerate() {
            // the first three are where the dive begins
            let at = if (6..9).contains(&n) { site.over(Vec3::new(-10.0 + 5.0 * (n - 6) as f32, -99.0, 9.0 + 3.0 * (n - 6) as f32), 1.6) } else if n < 3 { site.over(Vec3::new(-7.0 + 5.0 * n as f32, -99.0, 4.0 - 6.0 * n as f32), 1.8) } else {
                // none of these likes cold water
                (0..40).map(|j| reef(40 + n + 60 * j)).find(|p| Site::cold(p.x, p.z) < 0.05).unwrap_or_else(|| reef(40 + n))
            };
            l.schools.push(School { who, at, to: at, wait: 3.0 * luck(n, 141), wide: if who == Who::Grouper { 2.2 } else { 1.3 }, luck: 700 + n, flock: None });
            for k in 0..count(many) {
                let id = 1600 + 32 * n + k;
                let p = at + Vec3::new(luck(id, 142) - 0.5, luck(id, 143) * 0.5, luck(id, 144) - 0.5) * 3.0;
                l.add(who, Mover::Fish(plan.swimmer(p, luck(id, 145) * TAU, luck(id, 146) * 9.0)), 0.8 + 0.4 * luck(id, 147), l.schools.len() - 1, id);
            }
        }
        // a ball of sardines over the reef, and jacks that turn as a tower before the wall
        for (who, plan, at, many, wide) in [(Who::Sardine, &bony::open::SARDINE, Vec3::new(-13.0, -5.2, 22.0), 380.0, 1.9), (Who::Jack, &bony::rare::GREEN_JACK, Vec3::new(9.0, -9.5, -52.0), 70.0, 4.2)] {
            let at = site.over(at, 2.6);
            l.schools.push(School { who, at, to: at, wait: 4.0, wide, luck: 720 + many as usize, flock: None });
            let first = l.all.len();
            for k in 0..count(many) {
                let id = 2000 + 512 * usize::from(who == Who::Jack) + k;
                let a = luck(id, 96) * TAU + k as f32 * 2.4;
                let p = at + Vec3::new(a.cos(), (luck(id, 143) - 0.5) * 0.9, a.sin()) * wide * (0.5 + 0.5 * luck(id, 142));
                l.add(who, Mover::Fish(plan.swimmer(p, -a, luck(id, 146) * 9.0)), 0.85 + 0.3 * luck(id, 147), l.schools.len() - 1, id);
            }
            if who == Who::Sardine && let Some(s) = l.schools.last_mut() {
                s.flocks(&l.all, first, plan.long * 0.001, 0.6);
            }
        }
        // spiny lobsters by the rocks of the reef, crabs on the cold sand
        for (who, plan, many) in [(Who::Lobster, &decapod::lobster::SPINY, 9.0), (Who::Crab, &decapod::crab::DUNGENESS, 8.0), (Who::Hermit, &decapod::hermit::BLUEBAND, 16.0)] {
            for k in 0..count(many) {
                let id = 2800 + 32 * match who { Who::Lobster => 0, Who::Crab => 1, _ => 2 } + k;
                let free = |x: f32, z: f32| (x, z, site.floor(x, z));
                let found = (0..300).map(|j| {
                    let (a, b) = (luck(id * 307 + j, 151) - 0.5, luck(id * 307 + j, 152) - 0.5);
                    if who == Who::Crab { free(Site::COVE.x + a * 34.0, Site::COVE.y + b * 34.0) } else if k < 3 || who == Who::Hermit && k < 9 { free(-3.0 + a * 16.0, 9.0 + b * 16.0) } else { free(a * 150.0, b * 100.0) }
                }).find(|(x, z, y)| {
                    let p = Vec3::new(*x, *y + 0.12, *z);
                    // on level sand, with a rock near that it may go under
                    site.rock(*x, *z) < 0.15 && *y > -18.0 && site.normal(*x, *z).y > 0.95 && site.stone(p).0 > 0.30 && (who == Who::Crab || site.stone(p).0 < 0.9)
                });
                let Some((x, z, y)) = found else { continue };
                let c = Crawler::new(plan, Vec3::new(x, y, z), luck(id, 153) * TAU, luck(id, 154) * 9.0);
                let pose = c.pose(&|x, z| site.floor(x, z));
                l.schools.push(School { who, at: c.at, to: c.at, wait: 1e9, wide: if who == Who::Hermit { 0.16 } else { 0.45 }, luck: id, flock: None });
                l.add(who, Mover::Floor(Box::new((c, pose))), 1.0, l.schools.len() - 1, id);
            }
        }
        // wolf eels in the rocks of the cold cove, morays in those of the reef
        for (who, plan, mid, wide, many) in [(Who::WolfEel, &bony::eel::WOLF_EEL, Vec3::new(Site::COVE.x, 0.0, Site::COVE.y), 27.0, 2.0), (Who::Moray, &bony::eel::GREEN_MORAY, Vec3::new(-2.0, 0.0, 12.0), 34.0, 3.0)] {
            for k in 0..count(many) {
                let id = 2950 + 8 * usize::from(who == Who::Moray) + k;
                let size = 0.9 + 0.2 * luck(id, 161);
                let long = plan.long * 0.001 * size;
                let Some((snout, way)) = hole(site, mid, wide, long, 0.045 * long, id) else { continue };
                // its first joint lies this far behind its snout
                let at = snout - way * long * 0.36;
                let (yaw, tilt) = (way.x.atan2(way.z), way.y.asin());
                let body = plan.swimmer(at, yaw, luck(id, 162) * 9.0);
                l.schools.push(School { who, at, to: at, wait: 1e9, wide: 0.0, luck: id, flock: None });
                l.add(who, Mover::Den(Box::new(Den { body, at, yaw, tilt, slide: 0.16, back: 0.3, time: luck(id, 163) * 50.0 })), size, l.schools.len() - 1, id);
            }
        }
        // blue rockfish hang between the stems of the kelp
        for s in 0..3 {
            let c = Vec2::from_angle(s as f32 * 2.1) * 9.0 + Site::COVE;
            let at = site.over(Vec3::new(c.x, -4.6, c.y), 1.6);
            l.schools.push(School { who: Who::BlueRock, at, to: at, wait: 4.0 * luck(s, 164), wide: 1.9, luck: 740 + s, flock: None });
            for k in 0..count(13.0) {
                let id = 3000 + 32 * s + k;
                let p = at + Vec3::new(luck(id, 165) - 0.5, (luck(id, 166) - 0.5) * 0.7, luck(id, 167) - 0.5) * 3.4;
                l.add(Who::BlueRock, Mover::Fish(bony::cortez::BLUE_ROCKFISH.swimmer(p, luck(id, 168) * TAU, luck(id, 169) * 9.0)), 0.75 + 0.4 * luck(id, 170), l.schools.len() - 1, id);
            }
        }
        let first = l.schools.len();
        for s in 0..2 {
            // rays in a line over the sand
            let at = site.over(Vec3::new(12.0 - 50.0 * s as f32, 0.0, 4.0 + 30.0 * s as f32).with_y(-90.0), 1.4);
            l.schools.push(School { who: Who::Ray, at, to: at, wait: 0.0, wide: 2.6, luck: 100 + s, flock: None });
            for k in 0..count(4.0) {
                let id = 900 + s * 16 + k;
                l.add(Who::Ray, Mover::Ray(batray::Ray::new(at + Vec3::new(k as f32 * 1.7, 0.0, k as f32), 1.0, luck(id, 82) * 5.0)), 1.0 + 0.5 * luck(id, 83), first + s, id);
            }
        }
        for k in 0..count(3.0) {
            let id = 1000 + k;
            let at = reef(300 + k) + Vec3::Y * 1.5;
            l.schools.push(School { who: Who::Turtle, at, to: at, wait: 0.0, wide: 0.0, luck: 200 + k, flock: None });
            l.add(Who::Turtle, Mover::Turtle(turtle::Rower::new(at, luck(id, 84) * TAU, luck(id, 85) * 7.0)), 0.9 + 0.3 * luck(id, 86), l.schools.len() - 1, id);
        }
        // jellies hang in the blue before the wall
        let at = Vec3::new(4.0, -9.0, -86.0);
        l.schools.push(School { who: Who::Jelly, at, to: at, wait: 1e9, wide: 13.0, luck: 300, flock: None });
        for k in 0..count(22.0) {
            let id = 1100 + k;
            let p = at + Vec3::new(luck(id, 87) - 0.5, (luck(id, 88) - 0.5) * 0.6, luck(id, 89) - 0.5) * 26.0;
            l.add(Who::Jelly, Mover::Jelly(Pulse::new(p, Quat::from_rotation_x(0.3), luck(id, 90) * 20.0)), 1.0 + 1.0 * luck(id, 91), l.schools.len() - 1, id);
        }
        let at = Vec3::new(40.0, -5.0, -30.0);
        l.schools.push(School { who: Who::Dolphin, at, to: at, wait: 0.0, wide: 2.4, luck: 400, flock: None });
        for k in 0..count(5.0) {
            let id = 1200 + k;
            l.add(Who::Dolphin, Mover::Fish(dolphin::BOTTLENOSE.swimmer(at + Vec3::new(k as f32 * 2.0, luck(id, 92), k as f32), 1.0, luck(id, 93) * 5.0)), 0.92 + 0.12 * luck(id, 94), l.schools.len() - 1, id);
        }
        // the kelp forest: salmon between the stems, otters asleep in its roof
        let c = Vec3::new(Site::COVE.x, -5.0, Site::COVE.y);
        l.schools.push(School { who: Who::Salmon, at: c, to: c, wait: 0.0, wide: 2.2, luck: 600, flock: None });
        for k in 0..count(18.0) {
            let id = 1400 + k;
            let p = c + Vec3::new(luck(id, 111) - 0.5, (luck(id, 112) - 0.5) * 0.4, luck(id, 113) - 0.5) * 7.0;
            l.add(Who::Salmon, Mover::Fish(salmon::swimmer(p, 1.0, luck(id, 114) * 7.0)), 0.85 + 0.35 * luck(id, 115), l.schools.len() - 1, id);
        }
        l.schools.push(School { who: Who::Otter, at: c.with_y(0.0), to: c.with_y(0.0), wait: 1e9, wide: 3.0, luck: 601, flock: None });
        for k in 0..count(4.0) {
            let id = 1450 + k;
            let a = k as f32 * 1.7;
            l.add(Who::Otter, Mover::Raft(sea_otter::Raft::new(c.with_y(0.0) + Vec3::new(a.cos(), 0.0, a.sin()) * 2.6, a, luck(id, 116) * 20.0)), 0.95 + 0.15 * luck(id, 117), l.schools.len() - 1, id);
        }
        // leopard sharks on the sand under the kelp, harmless to all but crabs
        l.schools.push(School { who: Who::Leopard, at: c, to: c, wait: 0.0, wide: 2.0, luck: 610, flock: None });
        for k in 0..count(5.0) {
            let id = 1500 + k;
            let p = site.over(c + Vec3::new(luck(id, 131) - 0.5, -9.0, luck(id, 132) - 0.5) * 9.0, 0.6);
            l.add(Who::Leopard, Mover::Fish(leopard::swimmer(p, luck(id, 133) * TAU, luck(id, 134) * 7.0)), 0.8 + 0.3 * luck(id, 135), l.schools.len() - 1, id);
        }
        // cormorants fish over the reef and at the edge of the kelp
        for (n, home) in [Vec3::new(4.0, 0.0, 6.0), Vec3::new(82.0, 0.0, 50.0)].into_iter().enumerate() {
            l.schools.push(School { who: Who::Cormorant, at: home, to: home, wait: 1e9, wide: 9.0, luck: 602 + n, flock: None });
            for k in 0..count(3.0) {
                let id = 1470 + 10 * n + k;
                let p = home + Vec3::new(luck(id, 121) - 0.5, 0.0, luck(id, 122) - 0.5) * 12.0;
                let mut b = seabird_life::Life::sitting(&cormorant::DOUBLE_CRESTED, p, luck(id, 123) * TAU, luck(id, 124));
                b.sit.float = 1.0;
                l.add(Who::Cormorant, Mover::Bird(Box::new(b)), 1.0, l.schools.len() - 1, id);
            }
        }
        // a blue whale and her calf, far out
        let at = Vec3::new(-150.0, -15.0, DEEP_LANE);
        l.schools.push(School { who: Who::Whale, at, to: at, wait: 0.0, wide: 0.0, luck: 500, flock: None });
        let s = l.schools.len() - 1;
        l.add(Who::Whale, Mover::Fish(whale::swimmer(false, at, 1.57, 0.0)), 1.0, s, 1300);
        l.add(Who::Calf, Mover::Fish(whale::swimmer(true, at + Vec3::new(-4.0, 3.0, 11.0), 1.57, 2.0)), 1.0, s, 1301);
        l
    }

    fn add(&mut self, who: Who, mover: Mover, size: f32, school: usize, id: usize) {
        self.all.push(Animal { school, ..Animal::new(who, mover, size, id) });
    }

    /// On by `dt` at `time`.
    pub fn step(&mut self, site: &Site, time: f32, dt: f32, news: &News) {
        self.time = time;
        self.turn += 1;
        self.splashes.clear();
        for k in 0..self.schools.len() {
            self.lead(k, site, dt, news);
        }
        self.romp(site, time, news);
        let speed = news.vel.length();
        let pod: Vec<(usize, [Vec3; 3])> = self.all.iter().enumerate().filter(|(_, a)| a.who == Who::Dolphin).map(|(k, a)| (k, a.along())).collect();
        let raft: Vec<(usize, Vec3)> = self.all.iter().enumerate().filter(|(_, a)| a.who == Who::Otter).map(|(k, a)| (k, a.at())).collect();
        let Self { all, schools, splashes, .. } = self;
        for s in schools.iter_mut() {
            s.drives(all, dt, Hunter { at: news.diver, sees: 1.7 + speed * 0.8 }, news.danger);
        }
        for (k, a) in all.iter_mut().enumerate() {
            let s = &schools[a.school];
            let p = a.at();
            if a.health <= 0.0 {
                // it drifts up with the water
                a.mover.put(p + (site.water(p, time) + Vec3::Y * 0.05) * dt);
                continue;
            }
            if a.leaps() {
                splashes.extend(a.flies(dt, site, time));
                continue;
            }
            a.fear = (a.fear - dt * 0.28).max(0.0);
            // an eel sees who comes to its door, not to its tail
            let door = if a.who.dens() { a.mover.way().0 * 0.6 * a.size } else { Vec3::ZERO };
            let near = news.diver.distance(p + door);
            let (shy, brave) = match a.who {
                w if w.on_reef() => (1.3 + speed * 0.8, 0.55),
                Who::Sardine => (1.7 + speed * 0.8, 0.5),
                Who::Jack => (1.6 + speed * 0.6, 0.7),
                Who::Lobster | Who::Crab => (0.7 + speed * 0.3, 0.4),
                Who::Hermit => (0.4 + speed * 0.3, 0.4),
                Who::WolfEel | Who::Moray => (0.9 + speed * 0.5, 0.3),
                Who::BlueRock => (1.8 + speed * 0.8, 0.6),
                Who::Salmon => (2.0 + speed * 0.9, 0.6),
                Who::Ray => (2.4 + speed * 0.7, 0.8),
                Who::Leopard => (1.8 + speed * 0.9, 0.7),
                Who::Turtle => (1.2 + speed * 0.3, 0.5),
                _ => (0.0, 0.0),
            };
            if near < shy {
                a.scare(1.0 - near / shy * brave, news.diver);
            }
            if let Some(d) = news.danger && !matches!(a.who, Who::Jelly | Who::Whale | Who::Calf | Who::Dolphin | Who::Otter | Who::Cormorant) && d.distance(p) < 9.0 {
                a.scare(1.0, d);
            }
            a.think -= dt;
            if a.think <= 0.0 && s.flock.is_none() {
                a.think = 0.25 + 0.6 * a.own;
                a.place = want(a, k, s, site, time);
            }
            let flees = a.fear > 0.12 && s.flock.is_none();
            let to = if flees { p + ((p - a.from).normalize_or(Vec3::X) + Vec3::Y * 0.12) * 4.0 } else { a.place };
            let small = a.who.on_reef() || a.who.mills() || a.who.walks() || a.who.dens() || matches!(a.who, Who::Jelly | Who::Otter | Who::BlueRock);
            let to = if !small {
                // the way round a rock may change from step to step; a heavy body makes one way of it
                let off = ahead_of(site, p, to, 0.7 * a.size) - p;
                a.heads = if a.heads == Vec3::ZERO { off } else { a.heads.lerp(off, 1.0 - (-6.0 * dt).exp()) };
                p + a.heads
            } else if a.shove.length() > 0.02 {
                // round the rock that is in its way
                p + (to - p).clamp_length_max(1.5) + a.shove * 14.0
            } else {
                to
            };
            let hurry = a.darts || a.fear > 0.35 && s.flock.is_none() || a.who == Who::Dolphin && (p.distance(to) > 24.0 || a.wish.hurry);
            let to = a.acts(to);
            let to = to.with_y(to.y.min(site.sea(to.x, to.z, time) - 0.5));
            // near by, whoever walks stands on every ripple of the sand
            let fine = if a.who.walks() { ease(16.0, 12.0, near) } else { 0.0 };
            let bed = |p: Vec2| {
                let h = site.floor(p.x, p.y);
                if fine > 0.0 { h + (site.sand(p.x, p.y) - h) * fine } else { h }
            };
            a.mover.step(dt, to, hurry, |p| site.sea(p.x, p.y, time), bed);
            if a.who == Who::Otter {
                // side by side, not on top of each other
                let off = |q: Vec3| (p - q).with_y(0.0);
                let shove: Vec3 = raft.iter().filter(|o| o.0 != k).map(|o| off(o.1).normalize_or(Vec3::X) * (1.65 - off(o.1).length()).clamp(0.0, 0.8)).sum();
                a.shove += (shove - a.shove) * (1.0 - (-1.5 * dt).exp());
                a.mover.put(a.mover.at() + a.shove * dt);
            }
            if a.who.walks() || a.who.dens() || matches!(a.who, Who::Otter | Who::Cormorant) {
                continue;
            }
            // carried by the surge, off the rocks, under the surface
            let mut q = a.mover.at() + site.water(p, time) * dt * if small { 0.85 } else { 0.3 };
            let body = if small { 0.12 } else { 0.40 * a.size };
            // eased, not knocked: it feels a wall before it is there
            let mut shove = Vec3::ZERO;
            if !matches!(a.who, Who::Whale | Who::Calf) {
                shove = (site.press(q, body + 0.12) * 3.0).clamp_length_max(2.5);
            }
            if a.who == Who::Dolphin {
                // an arm's length from the diver
                let off = q - news.diver;
                shove += off.normalize_or(Vec3::Y) * (2.0 * (2.0 - off.length())).clamp(0.0, 3.0);
                shove += off_the_others(k, &pod);
            }
            let top = site.sea(q.x, q.z, time) - if a.who == Who::Dolphin { 0.35 } else { 0.25 };
            shove.y -= (4.0 * (q.y + 0.25 - top)).clamp(0.0, 6.0);
            a.shove += (shove - a.shove) * (1.0 - (-4.0 * dt).exp());
            q += a.shove * dt;
            q.y = q.y.min(top + 0.35);
            a.mover.put(q);
            if a.who == Who::Turtle {
                a.lungs -= dt;
                if p.y > top - 0.12 {
                    a.lungs = 60.0 + 60.0 * a.own;
                }
            }
        }
    }

    fn lead(&mut self, k: usize, site: &Site, dt: f32, news: &News) {
        let t = self.time;
        let s = &mut self.schools[k];
        let roll = |n: u32| luck((t * 10.0) as usize + s.luck * 977, n);
        s.wait -= dt;
        let (pace, wait): (f32, f32) = match s.who {
            w if w.on_reef() => (0.35, if w == Who::Garibaldi { 14.0 } else { 7.0 }),
            Who::Sardine => (0.30, 9.0),
            Who::Jack => (0.22, 6.0),
            Who::BlueRock => (0.30, 9.0),
            Who::Ray => (0.9, 0.0),
            Who::Salmon => (1.1, 0.0),
            Who::Leopard => (0.45, 0.0),
            Who::Turtle => (0.6, 0.0),
            // as fast as they swim at their ease, or they would sprint after it all day
            Who::Dolphin => (1.7, 0.0),
            Who::Whale => (1.9, 0.0),
            _ => return,
        };
        // the pod waits for those who have found something
        let busy = s.who == Who::Dolphin && self.all.iter().any(|a| a.who == Who::Dolphin && a.wish.to.is_some_and(|id| id >= DIVER));
        let pace = if busy { 0.4 } else { pace };
        let off = s.to - s.at;
        s.at += off.clamp_length_max(pace * dt);
        if off.length() > 1.5 || s.wait > 0.0 {
            return;
        }
        s.wait = wait * (0.5 + roll(1));
        let a = roll(2) * TAU;
        let way = Vec3::new(a.cos(), 0.0, a.sin());
        s.to = match s.who {
            w if w.on_reef() => {
                let p = s.at + way * (2.0 + 5.0 * roll(3));
                if site.rock(p.x, p.z) > 0.3 && site.floor(p.x, p.z) > -20.0 { site.over(p.with_y(-99.0), 0.9 + 1.4 * roll(4)) } else { s.at }
            }
            Who::Sardine => {
                let p = Vec3::new(-13.0, 0.0, 22.0) + way * 9.0 * roll(3);
                site.over(p.with_y(-3.6 - 1.6 * roll(4)), 2.4)
            }
            Who::BlueRock => {
                let p = Site::COVE + Vec2::from_angle(a) * 17.0 * roll(3).sqrt();
                site.over(Vec3::new(p.x, -5.6 + 2.6 * roll(4), p.y), 1.6)
            }
            Who::Jack => site.over(Vec3::new(9.0, -9.5, -52.0) + way * 6.0 * roll(3), 4.5),
            Who::Salmon => {
                let p = Site::COVE + Vec2::from_angle(a) * 21.0 * roll(3).sqrt();
                site.over(Vec3::new(p.x, -2.2 - 4.5 * roll(4), p.y), 1.2)
            }
            Who::Leopard => {
                let p = Site::COVE + Vec2::from_angle(a) * 19.0 * roll(3).sqrt();
                site.over(Vec3::new(p.x, -99.0, p.y), 0.5)
            }
            Who::Ray => (0..8).map(|j| s.at + Vec3::new((a + j as f32).cos(), 0.0, (a + j as f32).sin()) * 22.0).find(|p| site.rock(p.x, p.z) < 0.2 && p.with_y(0.0).length() < 80.0).map_or(Vec3::new(10.0, -10.0, 8.0), |p| site.over(p.with_y(-99.0), 1.2)),
            Who::Turtle => {
                let p = (s.at + way * 18.0).clamp(Vec3::new(-85.0, -99.0, -60.0), Vec3::new(85.0, 0.0, 80.0));
                site.over(p.with_y(-99.0), 1.5 + 3.0 * roll(4)).min(Vec3::new(1e9, -1.2, 1e9))
            }
            // round the reef, and often by the diver: whether one comes to look is its own affair
            Who::Dolphin if roll(5) < 0.55 => news.diver + way * 13.0 + Vec3::Y * 1.0,
            Who::Dolphin => Vec3::new(60.0 * a.cos(), -4.0 - 3.0 * roll(4), 45.0 * a.sin() - 10.0),
            // along the wall and back again, a long way out
            Who::Whale => Vec3::new(if s.at.x > 0.0 { -150.0 } else { 150.0 }, -13.0 - 6.0 * roll(4), DEEP_LANE + 6.0 * roll(3)),
            _ => s.at,
        };
        let floor = site.floor(s.to.x, s.to.z);
        s.to.y = s.to.y.max(floor + 0.8);
    }

    /// What the dolphins would like to do now: look at the diver, at a turtle, at bubbles, or play with each other.
    fn romp(&mut self, site: &Site, time: f32, news: &News) {
        let pod: Vec<usize> = (0..self.all.len()).filter(|k| self.all[*k].play.is_some() && self.all[*k].health > 0.0).collect();
        let now: Vec<(usize, play::Wish, Vec3, Vec3)> = pod.iter().map(|k| { let a = &self.all[*k]; let (way, fast) = a.mover.way(); (*k, a.wish, a.at(), way * fast) }).collect();
        let mut others = vec![Sight::new(DIVER, Sort::Other, news.diver, 0.8).moving(news.vel)];
        let (puff, age) = (self.puff.0, time - self.puff.1);
        if age < 5.0 {
            others.push(Sight::new(BUBBLES, Sort::Toy, puff + Vec3::Y * 0.5 * age, 0.5));
        }
        others.extend(self.all.iter().enumerate().filter(|(_, a)| a.who == Who::Turtle).map(|(k, a)| { let (way, fast) = a.mover.way(); Sight::new(DIVER + 2 + k as u32, Sort::Other, a.at(), 0.5 * a.size).moving(way * fast) }));
        let mut first = None;
        for (k, _, p, _) in &now {
            let near = |q: Vec3| q.distance(*p) < 28.0;
            let mut sights: Vec<Sight> = others.iter().filter(|s| near(s.at) && s.at.y < site.sea(s.at.x, s.at.z, time)).copied().collect();
            if let Some(s) = sights.iter_mut().find(|s| s.id == DIVER) {
                s.heeds = stared(news.diver, news.aim, *p);
            }
            for (j, w, q, vel) in now.iter().filter(|o| o.0 != *k && near(o.2)) {
                let after = f32::from(u8::from(w.act == Act::Chase && w.to == Some(*k as u32)));
                sights.push(Sight::new(*j as u32, Sort::Friend, *q, 1.0).moving(*vel).heeding(after));
            }
            for s in &mut sights {
                s.taken = now.iter().filter(|o| o.1.to == Some(s.id)).count() as u8;
            }
            // too far from the pod: back to it first
            let strays = |p: Vec3| self.schools.iter().any(|s| s.who == Who::Dolphin && s.at.distance(p) > 26.0);
            let (far, on) = (strays(*p), *p + self.all[*k].mover.way().0 * 14.0);
            if far {
                sights.clear();
            }
            // it leaps where there is room to dive for it
            let sea = site.sea(p.x, p.z, time);
            let roof = (!strays(on) && site.floor(p.x, p.z) < -5.5 && p.y > sea - 6.0).then_some(sea);
            let pace = self.all[*k].mover.way().1 / 5.0;
            let around = Around { deep: true, roof, pace, fear: if time < self.called { 1.0 } else if far { 0.5 } else { 0.0 } };
            let a = &mut self.all[*k];
            let ahead = a.mover.way().0;
            if let Some(play) = &mut a.play {
                a.wish = play.step(f64::from(time), *p, ahead, &around, &sights);
                a.think = 0.0;
                if a.leap.is_some() {
                    continue;
                }
                let joins = a.joins.is_some_and(|t| time >= t);
                if joins {
                    a.joins = None;
                    a.takes_off(site, time, news.diver);
                }
                if a.wish.act == Act::Leap && a.wish.go.is_some_and(|g| g.y > sea) {
                    // up it goes, or it thinks better of it
                    if a.takes_off(site, time, news.diver) && a.own < 0.7 {
                        first = Some((*k, *p, ahead));
                    }
                    if let Some(play) = &mut a.play {
                        play.done(f64::from(time));
                    }
                }
                // never through the diver: round them, with room for its flukes
                let room = 1.3 * a.size + 0.8;
                let go = a.wish.go.unwrap_or(p + ahead * 4.0) - *p;
                let on = ((news.diver - p).dot(go) / go.length_squared().max(0.01)).clamp(0.0, 1.0);
                let by = p + go * on - news.diver;
                if by.length() < room {
                    let out = (p - news.diver).normalize_or(-ahead);
                    let side = (by - out * by.dot(out)).normalize_or(Vec3::Y.cross(out).normalize_or(Vec3::X));
                    let near = p.distance(news.diver) < room;
                    a.wish.go = Some(news.diver + (side + out * if near { 1.5 } else { 0.4 }).normalize_or(side) * (room + 0.8));
                }
            }
        }
        // one beside it that goes the same way leaps after it, not in step
        if let Some((k, p, ahead)) = first {
            let beside = |a: &Animal| {
                let off = a.at() - p;
                off.length() < 9.0 && (off - ahead * off.dot(ahead)).length() > 1.2 && a.mover.way().0.dot(ahead) > 0.6
            };
            if let Some(j) = pod.iter().copied().find(|j| *j != k && self.all[*j].leap.is_none() && beside(&self.all[*j])) {
                self.all[j].joins = Some(time + 0.3);
            }
        }
    }

    /// Somebody breathed out at `p`.
    pub fn puff(&mut self, p: Vec3) {
        self.puff = (p, self.time);
    }

    /// A small fish near `p`, alive or dead, for somebody who eats it.
    #[must_use]
    pub fn near(&self, p: Vec3, reach: f32, who: Who) -> Option<usize> {
        (0..self.all.len()).filter(|k| self.all[*k].who == who).map(|k| (k, self.all[k].at().distance(p))).filter(|d| d.1 < reach).min_by(|a, b| a.1.total_cmp(&b.1)).map(|d| d.0)
    }

    /// Number `k` was eaten or caught: another one takes its place, out of a hole in the reef.
    pub fn renew(&mut self, k: usize) {
        let (home, luck_) = (self.schools[self.all[k].school].at, luck(k + self.turn, 99));
        let far = Vec3::new((luck_ * TAU).cos(), 0.1, (luck_ * TAU).sin()) * 9.0;
        let a = &mut self.all[k];
        a.health = 12.0;
        a.fear = 0.0;
        a.mover.put(home + far);
    }

    /// The dolphins come to `p` in a hurry.
    pub fn call_dolphins(&mut self, p: Vec3) {
        self.called = self.time + 3.0;
        for s in self.schools.iter_mut().filter(|s| s.who == Who::Dolphin) {
            // they are never far, and they are fast
            if s.at.distance(p) > 32.0 {
                s.at = p + (s.at - p).normalize_or(Vec3::X) * 32.0;
            }
            s.at += (p - s.at).clamp_length_max(0.12);
            s.to = p;
        }
    }

    /// Everybody goes away from `p` within `reach`.
    pub fn alarm(&mut self, p: Vec3, reach: f32) {
        for a in &mut self.all {
            let far = a.at().distance(p);
            if far < reach && !matches!(a.who, Who::Whale | Who::Calf | Who::Jelly | Who::Otter | Who::Cormorant) {
                a.scare(1.0 - 0.6 * far / reach, p);
            }
        }
    }

    /// Where the school of `who` is, for tests and cameras.
    #[must_use]
    pub fn school(&self, who: Who) -> Option<Vec3> {
        self.schools.iter().find(|s| s.who == who).map(|s| s.at)
    }
}

/// Where one animal wants to be now.
fn want(a: &Animal, k: usize, s: &School, site: &Site, t: f32) -> Vec3 {
    let o = a.own * TAU + k as f32 * 2.4;
    match a.who {
        // its school says where: see `School::drives`
        Who::Sardine => a.place,
        Who::Jack => {
            // each on its own ring, a little ahead of where it is on it, high and low rings leaning over each other
            let (r, h) = (0.45 + 0.55 * luck(k, 142).sqrt(), luck(k, 143) - 0.5);
            let tall = 1.5;
            let wide = s.wide * r * (1.0 - 1.1 * h * h) * (1.0 + 0.10 * (t * 0.23 + h * 5.0).sin());
            let off = a.at() - s.at;
            let ahead = off.z.atan2(off.x) + (0.9 / wide.max(0.6)).min(0.9);
            let lean = 0.25 * (ahead + t * 0.11).sin();
            s.at + Vec3::new(ahead.cos() * wide, (h * tall + lean * r * 0.5) * s.wide + 0.1 * (t * 0.5 + o).sin(), ahead.sin() * wide)
        }
        Who::Lobster | Who::Crab | Who::Hermit => {
            // a few steps, a long rest
            let round = t / 23.0 + a.own * 7.0;
            let n = k * 64 + round.floor() as usize % 64;
            if round.fract() < 0.35 { s.at + Vec3::new(luck(n, 155) - 0.5, 0.0, luck(n, 156) - 0.5) * 2.0 * s.wide } else { a.at() }
        }
        w if w.on_reef() || w == Who::BlueRock => {
            let r = s.wide * (0.4 + 0.8 * a.own);
            let p = s.at + Vec3::new((t * 0.21 + o).cos() * r, 0.5 * (t * 0.33 + o * 1.7).sin(), (t * 0.17 + o * 1.3).sin() * r);
            site.over(p, 0.35)
        }
        Who::Salmon => {
            // each keeps its place in the school, which goes on ahead of them
            let to = (s.to - s.at).normalize_or(Vec3::X);
            let place = Vec3::new(luck(k, 118) - 0.5, (luck(k, 119) - 0.5) * 0.6, luck(k, 120) - 0.5) * s.wide * 2.4;
            site.over(s.at + to * 4.0 + place + Vec3::Y * 0.2 * (t * 0.6 + o).sin(), 0.5)
        }
        Who::Leopard => {
            // each on its own round, close over the floor
            let turn = t * 0.05 * (0.7 + 0.6 * a.own) + o;
            let p = s.at + Vec3::new(turn.cos(), 0.0, (turn * 1.3).sin()) * s.wide * (1.5 + 1.5 * a.own);
            site.over(p.with_y(-99.0), 0.35 + 0.5 * a.own)
        }
        Who::Cormorant => {
            // a dive, a rest on the water, the next dive a little further on
            let round = t / 21.0 + a.own * 5.0;
            let n = k * 64 + round.floor() as usize % 64;
            let p = s.at + Vec3::new(luck(n, 125) - 0.5, 0.0, luck(n, 126) - 0.5) * 2.0 * s.wide;
            let off = (p - a.at()).with_y(0.0).clamp_length_max(9.0);
            if round.fract() < 0.5 { site.over(a.at().with_y(-2.0 - 4.5 * luck(n, 127)) + off, 0.4) } else { a.at().with_y(0.0) }
        }
        // round the middle of the raft, each on its own side
        Who::Otter => s.at + Vec3::new((k as f32 * 1.7).cos(), 0.0, (k as f32 * 1.7).sin()) * s.wide * (0.5 + 0.4 * a.own) + Vec3::new((t * 0.05 + o).cos(), 0.0, (t * 0.04).sin()) * 0.6,
        Who::Ray => {
            // side by side and a little behind, as they fly
            let to = (s.to - s.at).normalize_or(Vec3::X);
            let n = (k % 4) as f32;
            let side = if n as i32 % 2 == 0 { 1.0 } else { -1.0 };
            let p = s.at + to * (3.0 - n * 1.3) + to.cross(Vec3::Y) * side * (n * 0.5).ceil() * 1.8;
            site.over(p.with_y(-99.0), 0.75 + 0.3 * (t * 0.3 + o).sin())
        }
        Who::Turtle if a.lungs < 0.0 => Vec3::new(a.at().x, 0.0, a.at().z) + a.mover.way().0.with_y(0.0) * 5.0,
        Who::Turtle => s.to,
        Who::Jelly => {
            let p = a.at();
            let back = s.at - p;
            if back.length() > s.wide * 1.4 { s.at } else { p + Vec3::new((t * 0.05 + o).cos(), 0.7 * (t * 0.11 + o).sin(), (t * 0.07 + o).sin()) * 2.0 }
        }
        Who::Dolphin if a.wish.go.is_some() => {
            let (p, go) = (a.at(), a.wish.go.unwrap_or(s.at));
            // in a hurry it aims beyond, and so goes at full speed
            let go = if a.wish.hurry { p + (go - p).normalize_or(a.mover.way().0) * (go - p).length().max(10.0) } else { go };
            go.with_y(go.y.max(site.floor(go.x, go.z) + 0.8))
        }
        Who::Dolphin => {
            let to = (s.to - s.at).normalize_or(Vec3::X);
            let n = k % 5;
            s.at + to * (5.0 + 2.0 * (t * 0.31 + o).sin()) + to.cross(Vec3::Y) * (n as f32 - 2.0) * 1.7 + Vec3::Y * (1.2 * (t * 0.43 + o).sin() + 0.4)
        }
        Who::Whale => s.at + (s.to - s.at).normalize_or(Vec3::X) * 22.0,
        Who::Calf => s.at + (s.to - s.at).normalize_or(Vec3::X) * 19.0 + Vec3::new(0.0, 3.2, 9.0),
        _ => a.place,
    }
}

/// How a dolphin gives way to the others of its `pod`, so that none swims through another: they may touch.
fn off_the_others(k: usize, pod: &[(usize, [Vec3; 3])]) -> Vec3 {
    let line = |l: &[Vec3; 3], p: Vec3| {
        let d = l[1] - l[2];
        l[2] + d * ((p - l[2]).dot(d) / d.length_squared().max(0.01)).clamp(0.0, 1.0)
    };
    let Some((_, me)) = pod.iter().find(|o| o.0 == k) else { return Vec3::ZERO };
    pod.iter()
        .filter(|o| o.0 != k && o.1[0].distance(me[0]) < 4.0)
        .map(|(_, other)| {
            // from where they are nearest
            let pairs = me.iter().map(|p| *p - line(other, *p)).chain(other.iter().map(|p| line(me, *p) - *p));
            let off = pairs.min_by(|a, b| a.length().total_cmp(&b.length())).unwrap_or(Vec3::Y);
            off.normalize_or(Vec3::Y) * (3.0 * (0.85 - off.length())).clamp(0.0, 2.5)
        })
        .sum()
}

/// The way to `to` for something broad: up and over what stands before it.
#[must_use]
pub fn ahead_of(site: &Site, p: Vec3, to: Vec3, wide: f32) -> Vec3 {
    let off = to - p;
    let far = off.length();
    if far < 1e-3 {
        return to;
    }
    let way = off / far;
    let look = far.min(4.0 + wide * 3.0);
    let mut lift = 0.0f32;
    let mut side = Vec3::ZERO;
    for k in 1..=5 {
        let q = p + way * look * k as f32 / 5.0;
        let (room, out) = site.room(q);
        let need = wide + 0.25;
        if room < need {
            let hard = (need - room) * (1.3 - 0.2 * k as f32);
            lift = lift.max(hard * 1.6);
            side += out.with_y(0.0) * hard;
        }
    }
    let q = p + way * look + (Vec3::Y * lift + side) * 1.8;
    if lift > 0.0 { q.with_y(q.y.min(-0.4)) } else { to }
}

/// Seen from the side, 1 when `eye` looks straight at `at`.
#[must_use]
pub fn stared(eye: Vec3, aim: Vec3, at: Vec3) -> f32 {
    ease(0.80, 0.97, aim.dot((at - eye).normalize_or(Vec3::Z)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::between::Jerks;
    use crate::dive::garden;

    #[test]
    fn the_reef_lives_and_nobody_swims_through_a_rock() {
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        let mut l = Life::new(&site, 0.4);
        assert!(l.all.len() > 40);
        let from: Vec<Vec3> = l.all.iter().map(Animal::at).collect();
        let (dt, mut t) = (1.0 / 60.0, 0.0);
        let news = News { diver: Vec3::new(0.0, -5.0, 200.0), vel: Vec3::ZERO, aim: Vec3::Z, danger: None };
        let mut deep = 0;
        let mut seen = 0;
        while t < 60.0 {
            l.step(&site, t, dt, &news);
            t += dt;
            for a in &l.all {
                let p = a.at();
                assert!(p.is_finite() && p.y < if a.leaps() { 2.6 } else { 1.2 });
                // eels live in the rock
                if !matches!(a.who, Who::Whale | Who::Calf) && !a.who.dens() {
                    seen += 1;
                    deep += u32::from(site.room(p).0 < -0.12);
                }
            }
        }
        assert!(f64::from(deep) < f64::from(seen) * 0.005, "{deep} of {seen} inside rock");
        let moved = l.all.iter().zip(&from).filter(|(a, p)| a.at().distance(**p) > 0.8).count();
        assert!(moved * 10 > l.all.len() * 7, "{moved} of {}", l.all.len());
        // a diver who comes near is swum away from
        let fish = l.all.iter().position(|a| a.who == Who::Garibaldi).expect("fish");
        let p = l.all[fish].at();
        let news = News { diver: p + Vec3::X * 0.4, vel: Vec3::X * 1.5, aim: Vec3::Z, danger: None };
        for _ in 0..60 {
            l.step(&site, t, dt, &news);
            t += dt;
        }
        assert!(l.all[fish].at().distance(news.diver) > 0.75, "{}", l.all[fish].at().distance(news.diver));
    }

    /// At its ease nothing shakes: from picture to picture no animal is thrown one way and then the other, near
    /// the diver or far off, by a rock or in open water, at the pace of a screen or of a film.
    #[test]
    fn nobody_shakes() {
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        for (every, name) in [(2, "60 pictures a second"), (5, "24 pictures a second")] {
            let mut l = Life::new(&site, 0.4);
            let news = News { diver: Vec3::new(0.0, -5.0, 0.0), vel: Vec3::ZERO, aim: Vec3::X, danger: None };
            let mut last: Vec<Vec<(Vec3, Vec3)>> = vec![Vec::new(); l.all.len()];
            let mut shakes = vec![(0u32, 0.0f32); l.all.len()];
            for k in 0..120 * 40 {
                l.step(&site, l.time + 1.0 / 120.0, 1.0 / 120.0, &news);
                if k % every != 0 {
                    continue;
                }
                for (i, a) in l.all.iter().enumerate() {
                    let v = &mut last[i];
                    v.push((a.at(), a.mover.way().0));
                    if v.len() < 6 {
                        continue;
                    }
                    v.remove(0);
                    // how far each in the middle is off the line between its neighbours: a shake goes to and fro
                    let off = |f: fn(&(Vec3, Vec3)) -> Vec3, k: usize| f(&v[k]) * 2.0 - f(&v[k - 1]) - f(&v[k + 1]);
                    let there = |f: fn(&(Vec3, Vec3)) -> Vec3| {
                        let o = [off(f, 1), off(f, 2), off(f, 3)];
                        let to_and_fro = o[0].dot(o[1]) < 0.0 && o[1].dot(o[2]) < 0.0;
                        if to_and_fro { o.iter().fold(f32::MAX, |a, o| a.min(o.length())) } else { 0.0 }
                    };
                    // when all are under way: a millimetre, or a tenth of a degree. One that sprints surges with
                    // every stroke, so for it a hundredth of its way from picture to picture
                    let (step, turn) = (there(|p| p.0), there(|p| p.1));
                    let much = (v[3].0.distance(v[1].0) * 0.005).max(1e-3);
                    if k > 240 && (step > much || turn > 2e-3) {
                        shakes[i].0 += 1;
                        shakes[i].1 = shakes[i].1.max(step);
                    }
                }
            }
            let mut worst: Vec<_> = shakes.iter().zip(&l.all).filter(|(s, _)| s.0 > 0).map(|(s, a)| (s.0, s.1, a.who)).collect();
            worst.sort_by(|a, b| b.0.cmp(&a.0));
            // a stroke or a turn may look like it once in a while; more is a shake
            assert!(worst.iter().all(|w| w.0 <= 4), "{name}: {:?}", worst[0]);
        }
    }

    /// The dolphins find the diver, look from close by, lose interest and play among themselves, each in its own way.
    #[test]
    fn dolphins_are_curious_and_playful() {
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        let mut l = Life::new(&site, 1.0);
        let me = site.over(Vec3::new(25.0, -5.0, -20.0), 2.0);
        let news = News { diver: me, vel: Vec3::ZERO, aim: Vec3::X, danger: None };
        let (dt, mut t) = (1.0 / 30.0, 0.0f32);
        let mut did: std::collections::BTreeMap<(usize, String), f32> = std::collections::BTreeMap::new();
        let (mut near, mut shakes, mut touch) = (f32::MAX, 0, 0.0);
        let mut turns = std::collections::BTreeMap::new();
        let (mut leaps, mut ins, mut high) = (0, 0, f32::MIN);
        while t < 240.0 {
            if (t % 4.0) < dt {
                l.puff(me + Vec3::Y * 0.4);
            }
            l.step(&site, t, dt, &news);
            t += dt;
            let pod: Vec<[Vec3; 3]> = l.all.iter().filter(|a| a.who == Who::Dolphin).map(Animal::along).collect();
            touch += dt * f32::from(u8::from((0..pod.len()).any(|i| (0..i).any(|j| pod[i].iter().any(|p| pod[j].iter().any(|q| p.distance(*q) < 0.35))))));
            leaps += l.splashes.iter().filter(|s| s.vel.y > 0.0).count();
            ins += l.splashes.iter().filter(|s| s.vel.y < 0.0).count();
            for (k, a) in l.all.iter().enumerate().filter(|(_, a)| a.who == Who::Dolphin) {
                let p = a.at();
                high = high.max(p.y - site.sea(p.x, p.z, t));
                *did.entry((k, format!("{:?}", a.wish().act))).or_default() += dt;
                near = near.min(a.at().distance(me));
                let off = a.at().distance(l.school(Who::Dolphin).expect("a pod"));
                assert!(off < 60.0, "dolphin {k} is lost, {off} m away");
                // steady swimming: the snout never shakes from side to side
                let (way, _) = a.mover.way();
                let e = turns.entry(k).or_insert((way, Vec3::ZERO));
                let turn = way - e.0;
                shakes += usize::from(turn.dot(e.1) < 0.0 && turn.length().min(e.1.length()) > 0.01);
                *e = (way, turn);
            }
        }
        assert!(touch < t * 0.02, "two of them were in one place for {touch} s");
        assert!((2..=24).contains(&leaps), "{leaps} leaps of five dolphins in four minutes");
        assert!((0.7..2.6).contains(&high), "{high} m over the sea");
        assert_eq!(ins, leaps, "who goes out comes in again");
        println!("{leaps} leaps up to {high} m");
        println!("{did:?} as near as {near} m, {shakes} shakes, {touch} s");
        let all = |act: &str| did.iter().filter(|d| d.0.1 == act).map(|d| d.1).sum::<f32>();
        for act in ["Come", "Circle", "Inspect", "Chase", "Lead", "Roll"] {
            assert!(all(act) > 4.0, "{act}: {} s", all(act));
        }
        assert!(all("Roam") > 100.0 && (1.3..3.0).contains(&near), "{} s, {near} m", all("Roam"));
        assert!(shakes < 100, "{shakes} shakes");
        // called, they drop everything
        l.call_dolphins(me);
        l.step(&site, t, dt, &news);
        assert!(l.all.iter().filter(|a| a.who == Who::Dolphin).all(|a| a.wish().act == Act::Roam));
    }

    #[test]
    fn coarser_skins_keep_their_shape() {
        let zoo = grow(Who::Garibaldi);
        for w in zoo.lods.windows(2) {
            assert!(w[1].1.len() < w[0].1.len() * 7 / 10, "{} of {}", w[1].1.len(), w[0].1.len());
        }
        let last = &zoo.lods.last().expect("one").0;
        let long = last.iter().map(|c| c.skin.at[2]).fold(f32::MIN, f32::max) - last.iter().map(|c| c.skin.at[2]).fold(f32::MAX, f32::min);
        assert!((long / zoo.long - 1.0).abs() < 0.15);
    }

    /// Every eel has a hole with rock close by its neck, looks out of it, and draws back from a diver.
    #[test]
    fn eels_look_out_of_their_holes() {
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        let mut l = Life::new(&site, 1.0);
        let eels: Vec<usize> = (0..l.all.len()).filter(|k| l.all[*k].who.dens()).collect();
        let zoo = Zoo { kinds: Who::ALL.map(|w| if w.dens() { grow(w) } else { Kind { lods: Vec::new(), rest: Vec::new(), eyes: Vec::new(), long: 1.0 } }).into() };
        assert_eq!(eels.len(), 5, "holes found");
        for k in eels {
            let mut diver = Vec3::new(0.0, -5.0, 200.0);
            for _ in 0..600 {
                l.step(&site, l.time + 1.0 / 60.0, 1.0 / 60.0, &News { diver, vel: Vec3::ZERO, aim: Vec3::Z, danger: None });
            }
            let spine = l.all[k].spine(&zoo);
            println!("{:?} {spine:?} {:?}", l.all[k].who, spine.iter().map(|p| site.room(*p).0).collect::<Vec<_>>());
            let (who, out) = (l.all[k].who, spine[0]);
            assert!(site.room(out).0 > 0.05, "the snout of {who:?} is in the rock");
            diver = out + l.all[k].mover.way().0 * 0.4;
            for _ in 0..120 {
                l.step(&site, l.time + 1.0 / 60.0, 1.0 / 60.0, &News { diver, vel: Vec3::ZERO, aim: Vec3::Z, danger: None });
            }
            assert!((out - l.all[k].spine(&zoo)[0]).dot(l.all[k].mover.way().0) > 0.04, "{who:?} stays out");
        }
    }

    /// Otters rest side by side: they do not drift into one another.
    #[test]
    fn otters_keep_apart() {
        let site = Site::reef().expect("the reef");
        let mut l = Life::new(&site, 1.0);
        let news = News { diver: Vec3::new(0.0, -5.0, 0.0), vel: Vec3::ZERO, aim: Vec3::X, danger: None };
        for n in 0..120 * 60 {
            l.step(&site, l.time + 1.0 / 60.0, 1.0 / 60.0, &news);
            let raft: Vec<Vec3> = l.all.iter().filter(|a| a.who == Who::Otter).map(Animal::at).collect();
            assert!(raft.len() > 2);
            let near = (0..raft.len()).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| (raft[i] - raft[j]).with_y(0.0).length()).fold(f32::MAX, f32::min);
            assert!(n < 300 || near > 0.95, "two of them are {near} m apart after {} s", n / 60);
        }
    }

    /// The sardines are one school that goes one way, about as close as measured, and opens for a diver.
    #[test]
    fn sardines_keep_together() {
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        let mut l = Life::new(&site, 1.0);
        let dt = 1.0 / 60.0;
        let fish = |l: &Life| l.all.iter().filter(|a| a.who == Who::Sardine).map(|a| (a.at(), a.mover.way().0)).collect::<Vec<_>>();
        let mut news = News { diver: Vec3::new(0.0, -5.0, 200.0), vel: Vec3::ZERO, aim: Vec3::Z, danger: None };
        let (mut order, mut gap, mut far, mut n) = (0.0, 0.0, 0.0f32, 0.0);
        for k in 0..60 * 40 {
            l.step(&site, l.time + dt, dt, &news);
            if k > 600 && k % 60 == 0 {
                let all = fish(&l);
                let many = all.len() as f32;
                let mid = all.iter().map(|a| a.0).sum::<Vec3>() / many;
                order += (all.iter().map(|a| a.1).sum::<Vec3>() / many).length();
                gap += all.iter().enumerate().map(|(i, a)| all.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, b)| a.0.distance(b.0)).fold(f32::MAX, f32::min)).sum::<f32>() / many;
                far = far.max(all.iter().map(|a| a.0.distance(mid)).fold(0.0, f32::max));
                n += 1.0;
            }
        }
        println!("order {} gap {} far {far}", order / n, gap / n / 0.185);
        assert!(order / n > 0.75, "{} go one way", order / n);
        assert!((1.0..2.0).contains(&(gap / n / 0.185)), "{} lengths apart", gap / n / 0.185);
        assert!(far < 7.0, "one is {far} m off");
        let all = fish(&l);
        news.diver = all.iter().map(|a| a.0).sum::<Vec3>() / all.len() as f32;
        for _ in 0..90 {
            l.step(&site, l.time + dt, dt, &news);
        }
        let near = fish(&l).iter().filter(|a| a.0.distance(news.diver) < 0.8).count();
        println!("near {near}");
        assert!(near < 8, "{near} stay with the diver");
    }

    /// No bone of any animal is thrown from one step to the next: a tail that stops dead or a head that snaps
    /// round takes far more push in that step than in those round it.
    #[test]
    fn nobody_jerks() {
        let mut site = Site::reef().expect("the reef");
        garden::set_stones(&mut site);
        let mut l = Life::new(&site, 0.4);
        let me = site.over(Vec3::new(25.0, -5.0, -20.0), 2.0);
        let dt = 1.0 / 60.0;
        let mut past = vec![Jerks::default(); l.all.len()];
        let mut worst: std::collections::BTreeMap<String, (f32, f32, f32)> = std::collections::BTreeMap::new();
        for n in 0..40 * 60 {
            let t = n as f32 * dt;
            let diver = me + Vec3::new((t * 0.3).sin() * 4.0, 0.0, (t * 0.2).cos() * 4.0);
            l.step(&site, l.time + dt, dt, &News { diver, vel: Vec3::ZERO, aim: Vec3::X, danger: None });
            for (a, past) in l.all.iter().zip(&mut past) {
                let push = past.step(&a.mover.pose(), dt);
                // about twice the worst there was when this was written; it was 200 to 700 for those that were seen to jerk
                let most = match a.who {
                    Who::Cormorant => 300.0,
                    Who::Dolphin => 200.0,
                    Who::Whale | Who::Calf | Who::Sardine | Who::Jack => 90.0,
                    _ => 40.0,
                };
                let w = worst.entry(format!("{:?}", a.who)).or_insert((0.0, 0.0, most));
                if n > 120 && push > w.0 {
                    (w.0, w.1) = (push, t);
                }
            }
        }
        for (who, (push, t, most)) in worst {
            assert!(push < most, "a {who} jerks with {push} m/s2 at {t} s");
        }
    }
}
