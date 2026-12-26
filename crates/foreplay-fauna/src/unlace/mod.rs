//! An animal opened up: skin, fat, muscle, bone, organs and blood, each in its
//! place, eaten or rotted as far as asked.
//!
//! To unlace was the hunters' word for cutting up a boar.

pub(crate) mod bones;
mod flayed;
mod gut;
mod guts;
mod under;
pub(crate) mod shapes;

use crate::coat::{noise, smooth};
use crate::flesh::{Body, Vertex, each, facing, field};
use crate::gait::Pose;
use crate::muscle::Muscle;
use crate::organs::{Spot, Tissue, Trunkful};
use crate::plan::{Flesh, Plan, bone};
use bevy_math::{Vec2, Vec3, vec2, vec3};
pub use bones::Hard;
pub use guts::{Guts, Hold};
pub use under::{Fibre, Under};
use bones::Piece;
use gut::{Around, Build, Rope, Tie};
use shapes::{Table, net, rise};
use std::collections::HashMap;

/// What a face of a carcass is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stuff {
    Bone,
    Gristle,
    Tooth,
    /// Red muscle, cut or torn; `on` runs across its fibres.
    Meat,
    /// Fat and the white sheets round the muscles.
    Fat,
    /// The wet lining of chest and belly.
    Lining,
    /// The inside and the torn edge of the skin.
    Hide,
    /// Organs of one piece, wet and smooth.
    Organ,
    /// The small gut, and the great ones with bands and pouches; `on` is how
    /// far along in metres, and the way round.
    Gut,
    Colon,
    /// The sheet that carries the gut.
    Veil,
}

/// A point of it.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub pos: Vec3,
    pub normal: Vec3,
    pub colour: Vec3,
    /// Where it is on what it is made of: across and along the fibres.
    pub on: Vec2,
    pub bones: [u8; 4],
    pub weights: [f32; 4],
}

/// One kind of stuff.
#[derive(Clone, Debug)]
pub struct Layer {
    pub stuff: Stuff,
    pub points: Vec<Point>,
    pub faces: Vec<u32>,
}

impl Layer {
    /// Its points in this pose: where, and facing where. `rest` is where every
    /// bone starts at rest, as in [`Body::rest`].
    pub fn posed(&self, rest: &[Vec3], pose: &Pose) -> Vec<(Vec3, Vec3)> {
        let one = |p: &Point| {
            let (mut at, mut n) = (Vec3::ZERO, Vec3::ZERO);
            for (&b, w) in p.bones.iter().zip(p.weights) {
                let (turn, start) = pose.joints[b as usize];
                at += (start + turn * (p.pos - rest[b as usize])) * w;
                n += turn * p.normal * w;
            }
            (at, n.normalize_or(Vec3::Y))
        };
        self.points.iter().map(one).collect()
    }

    fn scale(&mut self, k: f32) {
        for p in &mut self.points {
            p.pos *= k;
        }
    }
}

/// Where on an animal.
#[derive(Clone, Copy, Debug)]
pub enum Place {
    /// At which vertebra, counted from the first rib; how far to its left, 1 at
    /// the wall of the belly; and how high, from 0, the floor, to 1, the spine.
    Trunk(Spot),
    /// On which leg, as in [`Plan::legs`]; how far down its thigh or upper arm,
    /// 1 at the knee or elbow; and how far outwards and ahead in hip heights.
    Leg(usize, f32, [f32; 2]),
    /// Along one of the bones of [`Plan`], from 0 to 1.
    Bone(usize, f32),
    /// A place at rest, in metres.
    At(Vec3),
}

/// A place that was eaten away.
#[derive(Clone, Copy, Debug)]
pub struct Bite {
    pub at: Place,
    /// Half its width, height and length, in hip heights.
    pub half: [f32; 3],
    /// How deep, in hip heights.
    pub deep: f32,
}

/// What was done to it.
#[derive(Clone, Debug)]
pub struct Opening {
    pub bites: Vec<Bite>,
    /// Organs that are gone, "guts" for all that [`Guts`] moves, or "everything".
    pub gone: Vec<&'static str>,
    /// Guts dragged out: which, how far along from 0 to 1, and to where at
    /// rest, in metres.
    pub dragged: Vec<(&'static str, f32, Vec3)>,
    /// What is down for the animal as it lies, seen from its loin at rest.
    pub down: Vec3,
    /// How thick the meat is that is left on the bones where it was eaten.
    pub scraps: f32,
    /// How much of every rib is chewed off, from its lower end, 0 to 1. At 0
    /// only what lies inside a bite is.
    pub ribs: f32,
    /// How old it is: 0 fresh, about 0.4 wet and rotten, 1 dry leather and bone.
    /// Boars of 80 kg were wet and dark after 380 degree-days and dry leather on
    /// bones after 480 to 3000 (Probst and others 2020).
    pub age: f32,
    /// It is opened only now: its guts still lie as the whole wall held them.
    pub just: bool,
    /// Size of the smallest detail, in metres.
    pub cell: f32,
}

/// An animal as something left it.
#[derive(Debug)]
pub struct Carcass {
    /// What is left of its skin, with its coat: it moves like any [`Body`].
    pub hide: Body,
    pub layers: Vec<Layer>,
}

impl Carcass {
    /// Pulls what is near `from` towards `to`, both at rest: less and less up
    /// to `reach` metres from it. Bones and organs stay.
    pub fn tug(&mut self, from: Vec3, to: Vec3, reach: f32) {
        let moved = |p: Vec3| {
            let t = (1.0 - p.distance(from) / reach).clamp(0.0, 1.0);
            (to - from) * t * t * (3.0 - 2.0 * t)
        };
        for v in &mut self.hide.vertices {
            v.pos += moved(v.pos);
        }
        for l in self.layers.iter_mut().filter(|l| matches!(l.stuff, Stuff::Hide | Stuff::Fat | Stuff::Meat)) {
            for p in &mut l.points {
                p.pos += moved(p.pos);
            }
        }
    }
}

/// What time makes of a colour: blood turns brown and then black, wet flesh
/// green and grey with rot, and at last everything is brown leather.
fn aged(stuff: Stuff, colour: Vec3, p: Vec3, age: f32, seed: u64) -> Vec3 {
    let blot = noise(p * 8.0, seed + 140) + 0.5 * noise(p * 27.0, seed + 141);
    let rot = (age / 0.4).min(1.0);
    let dry = smooth(0.45, 0.9, age);
    let (wet, old) = match stuff {
        Stuff::Bone | Stuff::Gristle | Stuff::Tooth => (vec3(0.42, 0.33, 0.21), vec3(0.335, 0.285, 0.210)),
        Stuff::Meat => (vec3(0.054, 0.032, 0.021), vec3(0.070, 0.040, 0.024)),
        Stuff::Fat => (vec3(0.135, 0.103, 0.064), vec3(0.150, 0.095, 0.052)),
        Stuff::Lining => (vec3(0.095, 0.070, 0.042), vec3(0.085, 0.052, 0.032)),
        Stuff::Hide => (vec3(0.135, 0.090, 0.060), vec3(0.200, 0.128, 0.075)),
        Stuff::Organ => (vec3(0.040, 0.026, 0.020), vec3(0.045, 0.030, 0.021)),
        Stuff::Gut | Stuff::Colon | Stuff::Veil => (vec3(0.165, 0.150, 0.095), vec3(0.120, 0.088, 0.055)),
    };
    if matches!(stuff, Stuff::Gut | Stuff::Colon) {
        // Slime over grey, green and black: no two hand's breadths are alike.
        let n = noise(p * 13.0, seed + 143) + 0.5 * noise(p * 41.0, seed + 144);
        let rotten = vec3(0.115, 0.108, 0.070)
            .lerp(vec3(0.052, 0.060, 0.034), smooth(-0.1, 0.5, blot))
            .lerp(vec3(0.120, 0.066, 0.062), 0.8 * smooth(0.15, 0.6, n))
            .lerp(vec3(0.024, 0.019, 0.014), 0.85 * smooth(-0.05, -0.55, n));
        let shade = (colour.max_element() / 0.3).clamp(0.30, 1.0);
        return colour.lerp(rotten * shade, 0.95 * rot).lerp(old, dry);
    }
    // Green comes up in patches, where bacteria have broken the blood down.
    let green = vec3(0.075, 0.088, 0.042);
    let hard = matches!(stuff, Stuff::Bone | Stuff::Gristle | Stuff::Tooth);
    let wet = wet.lerp(green, if hard { 0.0 } else { 0.55 * smooth(0.0, 0.7, blot) });
    let old = old * (1.0 + 0.28 * blot);
    // A trace of what it was stays longest in the shade.
    colour.lerp(wet * (1.0 + 0.3 * blot), 0.93 * rot).lerp(old, dry)
}

/// Skin with the hair off, in millimetres: 4 on the back of a horse, up to 6
/// on its croup, less on a deer.
const SKIN: f32 = 4.5;

struct Hole {
    at: Vec3,
    half: Vec3,
    deep: f32,
}

/// The animal with its bites, measured from any point.
struct Cut<'a> {
    plan: &'a Plan,
    hollow: Trunkful<'a>,
    holes: Vec<Hole>,
    muscles: Vec<Muscle>,
    mm: f32,
    last_rib: f32,
    bones: Vec<Piece>,
    /// How thick the meat is that is left on bones, in metres.
    scraps: f32,
    age: f32,
}

impl Cut<'_> {
    /// How far inside the edge of the nearest bite, and how deep it is eaten.
    fn eaten(&self, p: Vec3) -> (f32, f32) {
        let (mut most, mut deep) = (-1.0f32, 0.0f32);
        for h in &self.holes {
            let q = (p - h.at) / h.half;
            let r = q.length();
            let d = (1.0 - r) * h.half.min_element().max(0.6 * h.half.max_element());
            if d < -0.12 {
                most = most.max(d);
                continue;
            }
            // Torn, not cut.
            let s = self.plan.seed;
            let d = d + 0.026 * noise(p * 8.0, s + 71) + 0.012 * noise(p * 26.0, s + 72) + 0.004 * noise(p * 80.0, s + 73);
            most = most.max(d);
            // The skin goes first, then what is under it, step by step.
            let step = |from: f32, wide: f32| smooth(from, from + wide, d);
            let first = (SKIN + 3.0) * self.mm;
            let part = 0.55 * (h.deep - first).max(0.0);
            let e = first * step(0.004, 0.010) + part * (0.4 * step(0.022, 0.012) + 0.6 * step(0.040, 0.014)) + (h.deep - first - part).max(0.0) * step(0.058, 0.030);
            deep = deep.max(e * (1.0 + 0.10 * noise(p * 17.0, s + 74)));
        }
        (most, deep)
    }

    /// How far a point is inside the belly or chest, below 0 outside.
    fn within(&self, p: Vec3) -> f32 {
        let z0 = self.hollow.z(self.hollow.count().iter().sum::<f32>() + 1.5);
        let z1 = self.hollow.z(0.4);
        let ends = (p.z - z0).min(z1 - p.z);
        if ends < -0.05 {
            return ends;
        }
        let [low, top] = self.hollow.rise(p.z);
        let y = ((p.y - low) / (top - low)).clamp(0.02, 0.98);
        let wide = self.hollow.wall(p.z, y);
        let (a, b, c) = (wide - p.x.abs(), p.y - low, top - p.y);
        let k = 0.025;
        soft_min(soft_min(a, b, k), soft_min(c, ends, k), k)
    }

    /// Free room in the belly behind the diaphragm while its wall is whole. There is no way out:
    /// the wall is thinner than a step of a table.
    fn closed(&self, p: Vec3) -> f32 {
        let v = self.hollow.vertebra(p.z);
        let [low, top] = self.hollow.rise(p.z);
        let y = ((p.y - low) / (top - low)).clamp(0.0, 1.0);
        let x = p.x / self.hollow.wall(p.z, y).max(0.02);
        let step = self.hollow.z(1.0) - self.hollow.z(2.0);
        self.within(p).min((v - self.hollow.dome(x, y)) * step)
    }

    fn flesh(&self, near: &[Flesh], p: Vec3) -> f32 {
        let out = field(near, p);
        let skin = SKIN * self.mm;
        let (most, deep) = self.eaten(p);
        let mut f = out + skin.max(deep);
        let within = self.within(p);
        if self.age > 0.5 {
            // Nothing soft is left but dry shreds on the bones and between them.
            let shreds = noise(p * 5.0, self.plan.seed + 79) + 0.4 * noise(p * 23.0, self.plan.seed + 80);
            f = if within > -0.05 && p.z > self.last_rib - 0.03 { ((within + 0.0072).abs() - 0.0060).max(0.03 * (0.30 - shreds)).max(out + skin) } else { 1.0 };
        }
        if deep > skin || self.age > 0.5 {
            // What sticks to the bones comes off last.
            let bone = self.bones.iter().filter(|b| b.rib.is_none() && b.at_least(p) < 0.05).map(|b| b.distance(p)).fold(1.0, f32::min);
            let left = self.scraps * (1.0 + 0.6 * noise(p * 22.0, self.plan.seed + 75));
            // On old bones only shreds are left, here and there.
            let left = left + 0.009 * self.age * (noise(p * 9.0, self.plan.seed + 78) - 0.25);
            f = f.min((bone - left).max(out + skin));
        }
        if within > -0.05 && p.z > self.last_rib - 0.03 {
            // Muscle between the ribs holds out longer than the soft belly.
            let gone = most - 0.112 - 0.022 * noise(p * 15.0, self.plan.seed + 76) - 0.008 * noise(p * 60.0, self.plan.seed + 77);
            f = f.min(((within + 0.0072).abs() - 0.0066).max(gone).max(out + skin));
        }
        f.max(within)
    }
}

/// The smaller of two, rounded off where they meet.
fn soft_min(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// The mesh of these bones.
/// `gone` is above 0 where a piece of bone is broken off.
fn cast(all: &[Piece], hard: Hard, cell: f32, gone: &(dyn Fn(&Piece, Vec3) -> f32 + Sync)) -> Layer {
    let some: Vec<&Piece> = all.iter().filter(|p| p.hard == hard).collect();
    let (low, high) = some.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p.low), b.max(p.high)));
    let near = |p: Vec3, far: f32| -> Vec<&Piece> { some.iter().copied().filter(|b| b.at_least(p) < far).collect() };
    let field = |some: &[&Piece], p: Vec3| some.iter().map(|b| b.distance(p).max(gone(b, p))).fold(1.0, f32::min);
    let (points, faces) = net(
        (low - 4.0 * cell, high + 4.0 * cell),
        cell,
        |middle, reach| {
            let here = near(middle, 2.4 * reach);
            (field(&here, middle), here)
        },
        |here, p| field(here, p),
    );
    let points = crate::flesh::each(points.len(), |i| {
        let mut p = points[i];
        let here = near(p, 0.012);
        let n = rise(p, 0.4 * cell, |p| field(&here, p));
        p -= n * (field(&here, p) / n.length_squared().max(0.25)).clamp(-cell, cell);
        let own = here.iter().min_by(|a, b| a.distance(p).total_cmp(&b.distance(p)));
        // Red marrow shows where it is broken.
        let open = own.is_some_and(|o| gone(o, p) > -0.0015);
        Point {
            pos: p,
            normal: n.normalize_or(Vec3::Y),
            colour: match hard {
                Hard::Bone => vec3(0.62, 0.53, 0.38),
                Hard::Gristle => vec3(0.58, 0.55, 0.47),
                Hard::Tooth => vec3(0.66, 0.56, 0.36),
            },
            on: vec2(f32::from(u8::from(open)), 0.0),
            bones: [own.map_or(0, |o| o.on) as u8, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0],
        }
    });
    Layer { stuff: match hard {
            Hard::Bone => Stuff::Bone,
            Hard::Gristle => Stuff::Gristle,
            Hard::Tooth => Stuff::Tooth,
        }, points, faces }
}

impl Plan {
    /// The bones of a hoofed animal, close up: finer than [`Plan::skeleton`].
    pub fn bare_bones(&self, cell: f32) -> Vec<Layer> {
        let k = self.skin.size;
        let mut drawn = self.clone();
        drawn.scale(1.0 / k);
        drawn.skin.size = 1.0;
        let all = drawn.hoofed_bones();
        let mut layers = vec![cast(&all, Hard::Bone, cell / k, &|_, _| -1.0), cast(&all, Hard::Gristle, cell / k, &|_, _| -1.0), cast(&all, Hard::Tooth, cell / k, &|_, _| -1.0)];
        for p in layers.iter_mut().flat_map(|l| &mut l.points) {
            p.pos *= k;
        }
        layers
    }
}

/// Fresh meat, the sheets on it, fat, and blood that has run.
const RED: Vec3 = vec3(0.205, 0.021, 0.016);
const SINEW: Vec3 = vec3(0.60, 0.47, 0.40);
const FAT: Vec3 = vec3(0.70, 0.52, 0.27);
/// Half its iron without oxygen, as in a pool: see `foreplay-ombre`'s blood.
const BLOOD: Vec3 = vec3(0.105, 0.0035, 0.0030);

/// The two nearest muscles: where on the first, how far from its middle, how clear of the other,
/// and which.
fn nearest(muscles: &[Muscle], p: Vec3) -> ([f32; 3], f32, f32, usize) {
    let mut best = ([0.0; 3], f32::MAX, 0);
    let mut next = f32::MAX;
    for (i, m) in muscles.iter().enumerate() {
        let (at, far) = m.fibre(p);
        if far < best.1 {
            next = best.1;
            best = (at, far, i);
        } else if far < next {
            next = far;
        }
    }
    (best.0, best.1, next - best.1, best.2)
}

/// Across the fibres, and how much a bundle stands out there.
fn grained(at: [f32; 3], who: usize, s: u64) -> (Vec2, f32) {
    let on = vec2(at[1] + 0.37 * who as f32, at[2]);
    (on, noise(vec3(on.x * 330.0, on.y * 330.0, at[0] * 9.0), s + 83) + 0.6 * noise(vec3(on.x * 900.0, on.y * 900.0, at[0] * 20.0), s + 84))
}

/// Red muscle, with the white sheet round each.
fn red(p: Vec3, grain: f32, seam: f32, s: u64) -> Vec3 {
    let red = RED * (1.0 + 0.30 * grain + 0.22 * noise(p * 6.0, s + 85));
    let sheet = smooth(0.10, 0.015, seam) * smooth(-0.6, 0.1, noise(p * 19.0, s + 86));
    red.lerp(SINEW, 0.75 * sheet)
}

impl Cut<'_> {
    /// The two nearest muscles: where on the first, and how clear of the other.
    fn on_muscle(&self, p: Vec3) -> ([f32; 3], f32, f32, usize) {
        nearest(&self.muscles, p)
    }

    /// What lies open: the walls that were bitten through, and what is inside
    /// them, all but the organs.
    fn open_flesh(&self, bones: &[Piece], cell: f32) -> Vec<Layer> {
        let s = self.plan.seed;
        // Only where something is missing, and inside the trunk.
        let z = |v: f32| self.hollow.z(v);
        let [ribs, loin] = self.hollow.count();
        let wide = (0..20).map(|i| self.hollow.wall(z(1.0 + i as f32), 0.5)).fold(0.0, f32::max) + 0.02;
        let (mut low, mut high) = (vec3(-wide, self.hollow.rise(z(ribs * 0.5))[0] - 0.03, z(ribs + loin + 2.0)), vec3(wide, self.hollow.rise(z(4.0))[1].max(self.hollow.rise(z(ribs))[1]) + 0.03, z(0.0)));
        for h in &self.holes {
            low = low.min(h.at - h.half - 0.08);
            high = high.max(h.at + h.half + 0.08);
        }
        let all = &self.plan.flesh;
        let (points, faces) = net(
            (low, high),
            cell,
            |middle, reach| {
                let near: Vec<Flesh> = all.iter().filter(|f| f.distance(middle) < 1.4 * reach + f.soft.abs() + 0.07).copied().collect();
                let near = if near.is_empty() { all.clone() } else { near };
                (self.flesh(&near, middle), near)
            },
            |near, p| self.flesh(near, p),
        );
        let ribs: Vec<&Piece> = bones.iter().filter(|b| b.rib.is_some()).collect();
        let made = each(points.len(), |i| {
            let mut p = points[i];
            let near: Vec<Flesh> = all.iter().filter(|f| f.distance(p) < 0.08 + f.soft.abs()).copied().collect();
            let near = if near.is_empty() { all.clone() } else { near };
            let f = |p: Vec3| self.flesh(&near, p);
            let n = rise(p, 0.6 * cell, f);
            p -= n * (f(p) / n.length_squared().max(0.3)).clamp(-cell, cell);
            let mut n = n.normalize_or(Vec3::Y);
            let (edge, _) = self.eaten(p);
            let deep = -field(&near, p) / self.mm;
            let lining = self.within(p).abs() < 0.0022;
            let hidden = edge < -0.030 && !lining;
            let rib = ribs.iter().filter(|b| b.at_least(p) < 0.03).map(|b| b.distance(p)).fold(1.0, f32::min);
            let (at, _, seam, who) = self.on_muscle(p);
            let blot = noise(p * 13.0, s + 80) + 0.5 * noise(p * 41.0, s + 81);
            let mut on = vec2(at[1] + 0.37 * who as f32, at[2]);
            let stuff;
            let mut colour;
            if lining {
                stuff = Stuff::Lining;
                // Muscle seen through a thin wet skin, the ribs pale under it.
                colour = vec3(0.34, 0.085, 0.066) * (1.0 + 0.25 * blot);
                colour = colour.lerp(vec3(0.56, 0.36, 0.29), 0.75 * smooth(0.010, 0.002, rib));
                let [low, top] = self.hollow.rise(p.z);
                let high = (p.y - low) / (top - low);
                colour = colour.lerp(FAT * 0.95, 0.70 * smooth(0.82, 0.95, high + 0.05 * blot));
            } else {
                let skin = deep - SKIN;
                // Fat lies thickest on belly and croup.
                let fat = 2.4 + 2.2 * smooth(-0.3, 0.6, noise(p * 3.0, s + 82)) + 0.35 * blot;
                let is_fat = smooth(fat + 1.6, fat - 0.8, skin);
                let grain = grained(at, who, s).1;
                colour = red(p, grain, seam, s);
                // The walls of the belly are sheets, one on the other.
                let wall = self.wall(p);
                if wall > 0.0 {
                    let t = skin / (self.hollow.thick(p.z) / self.mm - SKIN);
                    for (k, w) in [(0.26, 0.030), (0.52, 0.035), (0.76, 0.030), (0.97, 0.06)] {
                        let k = k + 0.03 * noise(p * 11.0, s + 87);
                        colour = colour.lerp(SINEW, 0.85 * wall * smooth(w, 0.3 * w, (t - k).abs()));
                    }
                }
                let sheen = vec3(0.50, 0.30, 0.26).lerp(FAT, smooth(-0.25, 0.45, noise(p * 7.5, s + 88) + 0.4 * blot));
                colour = colour.lerp(sheen, 0.88 * is_fat);
                colour = colour.lerp(SINEW * 0.9, 0.55 * smooth(0.006, 0.0015, rib));
                n = (n + 0.0 * p).normalize_or(n);
                p -= n * 0.0013 * smooth(0.12, 0.0, seam) * (1.0 - is_fat);
                p += n * 0.0007 * grain * (1.0 - is_fat);
                stuff = if is_fat > 0.5 { Stuff::Fat } else { Stuff::Meat };
            }
            // Blood has run over much of it.
            let run = smooth(0.15, 0.75, noise(p * 10.0, s + 90) + 0.55 * noise(p * 33.0, s + 91));
            colour = colour.lerp(BLOOD, 0.62 * run);
            if stuff == Stuff::Lining {
                on = vec2(p.z, p.y);
            }
            let v = self.plan.hung_on(p);
            (Point { pos: p, normal: n, colour, on, bones: v.0, weights: v.1 }, stuff, hidden)
        });
        let mut layers: Vec<Layer> = [Stuff::Meat, Stuff::Fat, Stuff::Lining].map(|stuff| Layer { stuff, points: Vec::new(), faces: Vec::new() }).into();
        let at: Vec<Vec3> = made.iter().map(|m| m.0.pos).collect();
        let turned = facing(&at, &faces);
        let mut new: Vec<HashMap<u32, u32>> = vec![HashMap::new(); 3];
        for t in faces.chunks(3) {
            if t.iter().all(|&i| made[i as usize].2) {
                continue;
            }
            let of = |stuff| t.iter().filter(|&&i| made[i as usize].1 == stuff).count();
            let k = if of(Stuff::Lining) >= 2 { 2 } else if of(Stuff::Fat) >= 2 { 1 } else { 0 };
            for &i in t {
                let layer = &mut layers[k];
                let id = *new[k].entry(i).or_insert_with(|| {
                    let mut p = made[i as usize].0;
                    p.normal = (p.normal + turned[i as usize]).normalize_or(p.normal);
                    layer.points.push(p);
                    layer.points.len() as u32 - 1
                });
                layer.faces.push(id);
            }
        }
        layers
    }

    /// 1 on the soft wall of the belly, behind the ribs and off the legs.
    fn wall(&self, p: Vec3) -> f32 {
        let end = self.hollow.z(self.hollow.count()[0] - 3.0);
        smooth(end + 0.03, end - 0.03, p.z) * smooth(-0.05, -0.03, self.within(p))
    }

    /// The skin with its holes, its edges drawn back, and the inside of it.
    fn hide(&self, grown: Body) -> (Body, Layer) {
        let mut body = grown;
        let s = self.plan.seed;
        let edge = each(body.vertices.len(), |i| {
            let v = &body.vertices[i];
            // Manes, tails and ears hang on, and so do hooves.
            if v.loose > 0.0 && self.age < 0.5 { -1.0 } else { self.eaten(v.pos).0 }
        });
        let (mut faces, mut inner) = (Vec::with_capacity(body.indices.len()), Vec::new());
        let mut cuts: HashMap<(u32, u32), u32> = HashMap::new();
        let mut rim: Vec<[u32; 2]> = Vec::new();
        let mut far = edge.clone();
        let old = std::mem::take(&mut body.indices);
        let mut moved = vec![0u32; old.len() / 3 + 1];
        for (k, t) in old.chunks(3).enumerate() {
            moved[k] = faces.len() as u32;
            let m = [t[0], t[1], t[2]].map(|i| edge[i as usize]);
            if m.iter().all(|m| *m < 0.0) {
                faces.extend_from_slice(t);
                if m.iter().any(|m| *m > -0.16) {
                    inner.extend_from_slice(t);
                }
                continue;
            }
            if m.iter().all(|m| *m >= 0.0) {
                continue;
            }
            // What is left of a face that the edge runs through.
            let mut left: Vec<(u32, bool)> = Vec::new();
            for i in 0..3 {
                let (a, b) = (t[i], t[(i + 1) % 3]);
                let (ma, mb) = (m[i], m[(i + 1) % 3]);
                if ma < 0.0 {
                    left.push((a, false));
                }
                if (ma < 0.0) != (mb < 0.0) {
                    let id = *cuts.entry((a.min(b), a.max(b))).or_insert_with(|| {
                        let u = ma / (ma - mb);
                        let (p, q) = (body.vertices[a as usize], body.vertices[b as usize]);
                        let near = if u < 0.5 { p } else { q };
                        body.vertices.push(Vertex {
                            pos: p.pos.lerp(q.pos, u),
                            normal: p.normal.lerp(q.normal, u).normalize_or(p.normal),
                            colour: p.colour.lerp(q.colour, u),
                            hair: p.hair + (q.hair - p.hair) * u,
                            ..near
                        });
                        far.push(0.0);
                        body.vertices.len() as u32 - 1
                    });
                    left.push((id, true));
                }
            }
            for i in 1..left.len() - 1 {
                let tri = [left[0].0, left[i].0, left[i + 1].0];
                faces.extend(tri);
                inner.extend(tri);
            }
            for i in 0..left.len() {
                let (a, b) = (left[i], left[(i + 1) % left.len()]);
                if a.1 && b.1 {
                    rim.push([a.0, b.0]);
                }
            }
        }
        *moved.last_mut().expect("one more than faces") = faces.len() as u32;
        for e in &mut body.eyes {
            e.indices = moved[e.indices.start / 3] as usize..moved[e.indices.end / 3] as usize;
        }
        // Skin is under tension: it draws back from a tear and rolls outwards.
        const LONG: f32 = 0.075;
        let slope = each(far.len(), |i| {
            let p = body.vertices[i].pos;
            if far[i] < -LONG || far[i] > 0.02 { Vec3::ZERO } else { rise(p, 0.012, |p| self.eaten(p).0) }
        });
        if self.age > 0.0 {
            // What was under it has run away: it sinks in between the bones. Below
            // knee and hock there was never more than sinew under the skin.
            let sinewy: Vec<usize> = self.plan.legs.iter().flat_map(|l| [l.lower, l.cannon, l.foot]).chain([crate::plan::bone::HEAD]).collect();
            let sinks: Vec<f32> = each(body.vertices.len(), |i| {
                let v = &body.vertices[i];
                if v.loose > 0.0 || far[i] > -0.02 {
                    return 0.0;
                }
                let bone = self.bones.iter().filter(|b| b.at_least(v.pos) < 0.11).map(|b| b.distance(v.pos)).fold(0.11, f32::min);
                let most = 0.050 * smooth(0.1, 0.45, self.age) * smooth(-0.02, -0.16, far[i]);
                let soft: f32 = (0..4).filter(|&k| !sinewy.contains(&usize::from(v.bones[k]))).map(|k| v.weights[k]).sum();
                (0.75 * (bone - 0.012)).clamp(0.0, most) * soft.clamp(0.0, 1.0)
            });
            for (v, d) in body.vertices.iter_mut().zip(&sinks) {
                v.pos -= v.normal * *d;
            }
            let at: Vec<Vec3> = body.vertices.iter().map(|v| v.pos).collect();
            for ((v, n), d) in body.vertices.iter_mut().zip(facing(&at, &body.indices)).zip(&sinks) {
                if *d > 0.0 {
                    v.normal = n.normalize_or(v.normal);
                }
            }
        }
        for (i, v) in body.vertices.iter_mut().enumerate() {
            if far[i] < -LONG || far[i] > 0.02 || v.loose > 0.0 {
                continue;
            }
            let a = (1.0 + far[i].min(0.0) / LONG).powi(2);
            let own = smooth(-0.5, 0.6, noise(v.pos * 5.0, s + 95));
            let g = slope[i] - v.normal * slope[i].dot(v.normal);
            v.pos += v.normal * a * (0.006 + 0.030 * own) - g.normalize_or_zero() * a * (0.012 + 0.020 * own);
            // Wet with blood near the edge.
            let wet = smooth(-0.075, -0.045, far[i] + 0.040 * noise(v.pos * vec3(19.0, 9.0, 19.0), s + 96) + 0.022 * noise(v.pos * 47.0, s + 94)) * (0.75 + 0.25 * noise(v.pos * 30.0, s + 93));
            // White hair takes the red; black hair only shines.
            v.colour = v.colour.lerp(v.colour * vec3(0.36, 0.030, 0.022) + BLOOD * 0.10, wet);
            v.hair *= 1.0 - 0.35 * wet;
        }
        let at: Vec<Vec3> = body.vertices.iter().map(|v| v.pos).collect();
        let turned = facing(&at, &faces);
        for (i, v) in body.vertices.iter_mut().enumerate() {
            if far[i] > -LONG && far[i] <= 0.0 && v.loose == 0.0 {
                v.normal = turned[i].normalize_or(v.normal);
            }
        }
        // Its inside, and the cut edge between the two.
        let mut ids: HashMap<u32, u32> = HashMap::new();
        let mut under = Layer { stuff: Stuff::Hide, points: Vec::new(), faces: Vec::new() };
        let point = |i: u32, deep: f32, under: &mut Layer| {
            let v = &body.vertices[i as usize];
            let p = v.pos - v.normal * deep * self.mm;
            let blot = noise(v.pos * 24.0, s + 97) + 0.5 * noise(v.pos * 70.0, s + 98);
            let colour = vec3(0.56, 0.36, 0.31).lerp(vec3(0.60, 0.48, 0.40), smooth(-0.3, 0.5, blot)).lerp(BLOOD, 0.75 * smooth(0.05, 0.7, noise(v.pos * 15.0, s + 99) + 0.4 * blot));
            under.points.push(Point { pos: p, normal: -v.normal, colour, on: Vec2::ZERO, bones: v.bones, weights: v.weights });
            under.points.len() as u32 - 1
        };
        for t in inner.chunks(3) {
            for i in [t[0], t[2], t[1]] {
                let id = match ids.get(&i) {
                    Some(id) => *id,
                    None => {
                        let id = point(i, SKIN * 0.9, &mut under);
                        ids.insert(i, id);
                        id
                    }
                };
                under.faces.push(id);
            }
        }
        for [a, b] in rim {
            let q = [(a, 0.0), (b, 0.0), (a, SKIN * 0.9), (b, SKIN * 0.9)].map(|(i, d)| point(i, d, &mut under));
            let out = slope[a as usize].normalize_or(Vec3::Y);
            for i in q {
                under.points[i as usize].normal = out;
            }
            under.faces.extend([q[0], q[2], q[1], q[1], q[2], q[3]]);
        }
        body.indices = faces;
        (body, under)
    }
}

const SMALL: Build = Build { name: "small intestine", bands: 0, pouch: [0.0, 0.0], colour: vec3(0.50, 0.215, 0.175), full: vec3(0.38, 0.23, 0.165) };
const CAECUM: Build = Build { name: "caecum", bands: 4, pouch: [1.05, 0.17], colour: vec3(0.45, 0.235, 0.19), full: vec3(0.27, 0.185, 0.130) };
const GREAT: Build = Build { name: "great colon", bands: 4, pouch: [1.0, 0.16], colour: vec3(0.48, 0.240, 0.195), full: vec3(0.29, 0.195, 0.135) };
const LAST: Build = Build { name: "small colon", bands: 2, pouch: [2.0, 0.26], colour: vec3(0.44, 0.27, 0.21), full: vec3(0.20, 0.16, 0.10) };
const BLIND: Build = Build { name: "caecum", bands: 0, pouch: [0.0, 0.0], colour: vec3(0.42, 0.235, 0.185), full: vec3(0.23, 0.185, 0.120) };
const COILED: Build = Build { name: "coiled colon", bands: 0, pouch: [0.0, 0.0], colour: vec3(0.40, 0.215, 0.170), full: vec3(0.21, 0.165, 0.105) };

/// The same for a deer, without its four stomachs: small gut, caecum, colon.
/// No measurement that is free to read was found, so these are guesses, as are
/// the lengths of 15 and 7 m in a doe.
const DEER_HOLDS: [f32; 3] = [36.0, 9.0, 13.0];

/// What the guts of a horse hold, in litres to the thousand kilograms of
/// animal. Together with the stomach they make up the 174 that plains zebras
/// have (56 to 60 kg in stallions of 292 to 324 kg without it, Hoffman and
/// others 2023). How it is shared out follows the room in each after Colin; the
/// small gut is mostly less full than it could be, and by how much is a guess.
const HOLDS: [f32; 4] = [32.0, 30.0, 80.0, 13.0];

impl Cut<'_> {
    /// Whether it chews the cud, with a colon wound up flat.
    fn cud(&self) -> bool {
        self.hollow.gut_ways().iter().any(|w| w.0 == "coiled colon")
    }

    fn ropes(&self) -> Vec<Rope> {
        let ways = self.hollow.gut_ways();
        let mut all = Vec::new();
        // Once they burst they are half empty.
        let left = 1.0 - 0.62 * smooth(0.2, 0.4, self.age);
        let litres = |i: usize| HOLDS[i] * self.plan.mass * 1e-3 * left;
        for (name, points) in ways {
            let way = crate::organs::smooth_line(&points, points.len() * 12);
            // Every part as wide as the others leave it: the great colon is
            // narrow at its hindmost bend, and widest at its end.
            match name {
                "caecum" if self.cud() => all.push(Rope::new(BLIND, &way, |t| 0.7 + 0.5 * smooth(0.1, 0.5, t), DEER_HOLDS[1] * self.plan.mass * 1e-3 * left)),
                "coiled colon" => {
                    let way = winding(&way, 7.6 * self.plan.hip, 0.022, self.plan.seed + 5);
                    all.push(Rope::new(COILED, &way, |t| 1.15 - 0.4 * t, DEER_HOLDS[2] * self.plan.mass * 1e-3 * left));
                }
                "small intestine" if self.cud() => {
                    let way = winding(&way, 16.0 * self.plan.hip, 0.034, self.plan.seed + 6);
                    all.push(Rope::new(SMALL, &way, |_| 1.0, DEER_HOLDS[0] * self.plan.mass * 1e-3 * left));
                }
                "caecum" => all.push(Rope::new(CAECUM, &way, |t| 1.0 - 0.75 * smooth(0.55, 1.0, t), litres(1))),
                "great colon" => all.push(Rope::new(GREAT, &way, |t| 1.0 - 0.5 * smooth(0.40, 0.52, t) + 0.10 * smooth(0.6, 0.7, t) + 0.75 * smooth(0.72, 0.92, t), litres(2))),
                "small colon" => {
                    // Three metres of it, in a horse 3.5.
                    let way = winding(&way, 2.7 * self.plan.hip, 0.07, self.plan.seed + 5);
                    all.push(Rope::new(LAST, &way, |_| 1.0, litres(3)));
                }
                "small intestine" => {
                    // 22 m in a horse.
                    let way = winding(&way, 15.0 * self.plan.hip, 0.05, self.plan.seed + 6);
                    all.push(Rope::new(SMALL, &way, |_| 1.0, litres(0)));
                }
                _ => {}
            }
        }
        all
    }
}

/// How they hang together: the small gut comes from the stomach and
/// ends in the caecum, the great colon starts there, the small one
/// follows and leaves through the pelvis.
fn tied(ropes: &[Rope]) -> Vec<Tie> {
    let of = |name: &str| ropes.iter().position(|r| r.build.name == name).expect("its gut has all its parts");
    let [small, blind] = ["small intestine", "caecum"].map(of);
    let mut ties = vec![((small, 0.0), None), ((small, 1.0), Some((blind, 0.06)))];
    if ropes.iter().any(|r| r.build.name == "great colon") {
        let [great, last] = ["great colon", "small colon"].map(of);
        ties.extend([((great, 0.0), Some((blind, 0.0))), ((last, 0.0), Some((great, 1.0))), ((last, 1.0), None)]);
        // The great colon is one long loop: a short sheet binds its lower
        // half to its upper one all the way to the bend in the middle.
        ties.extend((1..10).map(|i| 0.04 * i as f32).map(|d| ((great, 0.51 - d), Some((great, 0.51 + d)))));
    } else {
        let coiled = of("coiled colon");
        ties.extend([((coiled, 0.0), Some((blind, 0.0))), ((coiled, 1.0), None)]);
    }
    ties
}

/// The same way, wound in small bends until it is as long as asked.
fn winding(way: &[Vec3], long: f32, bend: f32, seed: u64) -> Vec<Vec3> {
    let was: f32 = way.windows(2).map(|w| w[0].distance(w[1])).sum();
    let n = 40 * way.len();
    let more = (long / was).max(1.0);
    // A wave of this height and number is so much longer than its middle line.
    let waves = ((more * more - 1.0).sqrt() * was / (std::f32::consts::TAU * bend * 0.72)).max(1.0);
    (0..n)
        .map(|i| {
            let t = i as f32 / (n - 1) as f32;
            let f = t * (way.len() - 1) as f32;
            let k = (f as usize).min(way.len() - 2);
            let c = way[k].lerp(way[k + 1], f - k as f32);
            let along = (way[k + 1] - way[k]).normalize_or(Vec3::Z);
            let (u, v) = (along.any_orthonormal_vector(), along.cross(along.any_orthonormal_vector()));
            let a = std::f32::consts::TAU * waves * t;
            c + (u * a.sin() + v * (a * 0.37 + 2.0 * noise(vec3(t * 20.0, 0.0, 0.0), seed)).sin() * 0.8) * bend
        })
        .collect()
}

impl Plan {
    /// Bones and weights of anything in the flesh here.
    pub(crate) fn hung_on(&self, p: Vec3) -> ([u8; 4], [f32; 4]) {
        let v = self.dress(p, Vec3::Y);
        (v.bones, v.weights)
    }

    /// The animal, opened as asked. `above` is how far a place, given at rest
    /// beside its loin, is over the ground it lies on.
    pub fn unlaced(&self, how: &Opening, above: &(dyn Fn(Vec3) -> f32 + Sync)) -> Carcass {
        let k = self.skin.size;
        let mut drawn = self.clone();
        drawn.scale(1.0 / k);
        drawn.skin.size = 1.0;
        let plan = &drawn;
        let hollow = plan.hollow();
        let holes = how
            .bites
            .iter()
            .map(|b| {
                let at = match b.at {
                    Place::Trunk(spot) => hollow.at(spot),
                    Place::At(p) => p / k,
                    Place::Bone(i, t) => plan.bones[i].head.lerp(plan.bones[i].tail, t),
                    Place::Leg(i, t, [out, fore]) => {
                        let u = plan.bones[plan.legs[i].upper];
                        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                        u.head.lerp(u.tail, t) + vec3(out * side, 0.0, fore) * plan.hip
                    }
                };
                Hole { at, half: Vec3::from(b.half) * plan.hip, deep: b.deep * plan.hip }
            })
            .collect();
        let last_rib = hollow.z(hollow.count()[0]);
        let mut cut = Cut { plan, last_rib, bones: plan.hoofed_bones(), scraps: how.scraps, age: how.age, hollow, holes, muscles: plan.muscles(), mm: plan.hip / 1.24 * 1e-3 };
        let cell = how.cell / k;
        let bones = cut.bones.clone();
        let mut layers = cut.open_flesh(&bones, cell);
        // Bones only where there is something to see of them.
        for hard in [Hard::Bone, Hard::Gristle, Hard::Tooth] {
            // Ribs are chewed off, each at a place of its own.
            let gone = |b: &Piece, p: Vec3| match b.rib {
                Some(_) if how.ribs > 0.0 => {
                    let far = how.ribs + 0.16 * noise(b.low * 31.0, plan.seed + 102) + 0.02 * noise(p * 90.0, plan.seed + 103);
                    b.low.y + far * (b.high.y - b.low.y) - p.y
                }
                // The breastbone goes with them.
                None if how.ribs > 0.0 && hard == Hard::Gristle && p.y < plan.bones[bone::LOIN].head.y - 0.14 * plan.hip => 1.0,
                Some(_) => cut.eaten(p).0 - 0.140 - 0.035 * noise(b.low * 31.0, plan.seed + 102) - 0.004 * noise(p * 130.0, plan.seed + 103),
                None => -1.0,
            };
            let near: Vec<Piece> = bones.iter().filter(|b| cut.holes.iter().any(|h| (b.low - h.at - h.half).max(h.at - h.half - b.high).max_element() < 0.03)).cloned().collect();
            if near.iter().all(|b| b.hard != hard) {
                continue;
            }
            let mut l = cast(&near, hard, (0.8 * cell).min(0.0026), &gone);
            let seen: Vec<bool> = each(l.points.len(), |i| {
                let p = l.points[i].pos;
                cut.eaten(p).0 > -0.02
            });
            l.faces = l.faces.chunks(3).filter(|t| t.iter().any(|&i| seen[i as usize])).flatten().copied().collect();
            for p in &mut l.points {
                // Still wet and red from the meat that was on it.
                let raw = smooth(-0.5, 0.35, noise(p.pos * 16.0, plan.seed + 100) + 0.4 * noise(p.pos * 60.0, plan.seed + 101));
                p.colour = vec3(0.50, 0.33, 0.26).lerp(vec3(0.26, 0.042, 0.030), 0.9 * raw).lerp(vec3(0.22, 0.018, 0.014), p.on.x);
                p.on.y = 1.0 - how.age.min(1.0);
            }
            layers.push(l);
        }
        // Organs that are still there.
        let roped = plan.equine() || cut.cud();
        let innards = plan.innards((2.0 * cell).max(0.005));
        let mut balls: Vec<(Vec3, f32)> = Vec::new();
        let soft = |t: Tissue| matches!(t, Tissue::Gut | Tissue::Colon);
        let mut organs = Layer { stuff: Stuff::Organ, points: Vec::new(), faces: Vec::new() };
        for o in &innards.organs {
            if roped && soft(o.tissue) || how.gone.contains(&o.name) || matches!(o.tissue, Tissue::Brain | Tissue::Tongue | Tissue::Nerve) || ["arm", "thigh", "leg", "carotid", "jugular"].iter().any(|w| o.name.contains(w)) {
                continue;
            }
            let mut new: HashMap<u32, u32> = HashMap::new();
            let mut taken: std::collections::HashSet<[i32; 3]> = std::collections::HashSet::new();
            for &i in &innards.body.indices[o.indices.clone()] {
                let v = &innards.body.vertices[i as usize];
                let id = *new.entry(i).or_insert_with(|| {
                    let colour = match o.tissue {
                        // Thick white walls; dark blood behind thin ones.
                        Tissue::Artery => vec3(0.62, 0.42, 0.34),
                        Tissue::Vein => vec3(0.13, 0.022, 0.036),
                        _ => v.colour,
                    };
                    if o.litres > 0.05 && taken.insert((v.pos / 0.018).floor().as_ivec3().to_array()) {
                        balls.push((v.pos - v.normal * 0.016, 0.016));
                    }
                    organs.points.push(Point { pos: v.pos, normal: v.normal, colour, on: Vec2::ZERO, bones: v.bones, weights: v.weights });
                    organs.points.len() as u32 - 1
                });
                organs.faces.push(id);
            }
        }
        let empty = how.gone.contains(&"everything");
        if !empty {
            layers.push(organs);
        }
        if roped && !empty && !how.gone.contains(&"guts") {
            let mut ropes = cut.ropes();
            let holes = if how.just { std::mem::take(&mut cut.holes) } else { Vec::new() };
            let wall = |p: Vec3| {
                if how.just {
                    return cut.closed(p);
                }
                // Behind the diaphragm; and free where the wall was eaten.
                let v = cut.hollow.vertebra(p.z);
                let [low, top] = cut.hollow.rise(p.z);
                let y = ((p.y - low) / (top - low)).clamp(0.0, 1.0);
                let x = p.x / cut.hollow.wall(p.z, y).max(0.02);
                let step = cut.hollow.z(1.0) - cut.hollow.z(2.0);
                let gate = (v - cut.hollow.dome(x, y)) * step;
                let own = cut.flesh(&plan.flesh, p);
                if cut.within(p) > 0.0 { own.min(gate) } else { own }
            };
            let over = |p: Vec3| above(p * k) / k;
            let ribs = cut.hollow.count();
            let (z0, z1) = (cut.hollow.z(ribs[0] + ribs[1] + 6.0), cut.hollow.z(3.0));
            let wide = 1.1 * plan.hip;
            let table = Table::new((vec3(-wide, -0.1, z0), vec3(wide, 1.35 * plan.hip, z1)), 0.014, wall);
            cut.holes.extend(holes);
            let wall = |p: Vec3| table.at(p);
            let round = Around { wall: &wall, above: &over, down: how.down, balls: &balls };
            let pulls: Vec<(usize, f32, Vec3)> = how.dragged.iter().filter_map(|d| Some((ropes.iter().position(|r| r.build.name == d.0)?, d.1, d.2 / k))).collect();
            for &(i, t, to) in &pulls {
                ropes[i].drag(t, to);
            }
            let ties = tied(&ropes);
            ropes.iter_mut().for_each(|r| r.slack = smooth(0.2, 0.4, how.age));
            gut::settle(&mut ropes, &round, &ties, 700);
            layers.extend(gut::skins(&ropes, &round, 1.1 * cell, plan.seed + 110));
            for r in ropes.iter().filter(|r| ["small intestine", "small colon"].contains(&r.build.name)) {
                layers.push(gut::veil(r, &round, plan.seed + 120));
            }
        }
        let (mut hide, under) = cut.hide(plan.grow_traced((0.005f32).max(cell)));
        layers.push(under);
        hide.scale(k);
        for l in &mut layers {
            l.scale(k);
            let stuff = l.stuff;
            for p in l.points.iter_mut().filter(|_| how.age > 0.0) {
                p.colour = aged(stuff, p.colour, p.pos, how.age, plan.seed);
            }
        }
        for v in hide.vertices.iter_mut().filter(|v| how.age > 0.0 && v.loose == 0.0) {
            // Hair and the skin's thin top layer slide off in sheets with a ragged
            // edge; what is under them is slimy, first purple and green, then black.
            let n = noise(v.pos * 3.1, plan.seed + 130) + 0.45 * noise(v.pos * 11.0, plan.seed + 131) + 0.22 * noise(v.pos * 37.0, plan.seed + 132);
            let slip = smooth(0.0, 0.07, n + 1.15 * how.age.min(0.5) - 0.42);
            let rim = smooth(0.10, 0.02, (n + 1.15 * how.age.min(0.5) - 0.40).abs()) * 0.6;
            let m = noise(v.pos * 6.0, plan.seed + 133) + 0.5 * noise(v.pos * 23.0, plan.seed + 134);
            let bare = vec3(0.060, 0.036, 0.030)
                .lerp(vec3(0.050, 0.054, 0.032), smooth(0.05, 0.5, m))
                .lerp(vec3(0.098, 0.040, 0.044), smooth(-0.1, -0.5, m))
                .lerp(vec3(0.200, 0.150, 0.105), rim);
            v.hair *= 1.0 - 0.97 * slip;
            v.rough = v.rough + (0.22 - v.rough) * slip;
            v.colour = (v.colour * (1.0 - 0.45 * how.age.min(0.5))).lerp(bare, 0.94 * slip);
        }
        Carcass { hide, layers }
    }
}
