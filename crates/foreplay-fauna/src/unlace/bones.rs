//! The bones of a hoofed animal, piece by piece, as a carcass shows them.
//!
//! Lengths come from the plan. How thick each bone is, and where its heads,
//! crests and processes stand, is given in millimetres of a horse whose femur
//! is 418 mm long (the Arab of `horse.rs`), after Sisson, *The Anatomy of the
//! Domestic Animals* (1914), and photographs of dug-up skeletons. Skull and
//! teeth are those of [`Plan::skeleton`].

use super::shapes::{Part, melt};
use crate::coat::smooth;
use crate::organs::Trunkful;
use crate::plan::{Leg, Plan, bone};
use bevy_math::{Vec3, vec2, vec3};
use std::cell::RefCell;

/// What a hard piece is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hard {
    Bone,
    /// Gristle: the ends of the ribs, the top of the shoulder blade.
    Gristle,
    Tooth,
}

/// One bone.
#[derive(Clone, Debug)]
pub(crate) struct Piece {
    /// The joint it hangs on.
    pub on: usize,
    pub hard: Hard,
    pub parts: Vec<Part>,
    /// How softly its parts run into each other.
    pub soft: f32,
    pub low: Vec3,
    pub high: Vec3,
    /// Which rib from the front, on which side.
    pub rib: Option<(usize, f32)>,
}

impl Piece {
    pub fn distance(&self, p: Vec3) -> f32 {
        self.parts.iter().fold(1.0, |d, s| melt(d, s.distance(p), self.soft))
    }

    /// Never more than the way to it.
    pub fn at_least(&self, p: Vec3) -> f32 {
        let out = (self.low - p).max(p - self.high).max(Vec3::ZERO);
        out.length()
    }
}

/// Ways on one leg bone.
struct Frame {
    from: Vec3,
    to: Vec3,
    along: Vec3,
    /// Away from the middle of the animal, and ahead.
    out: Vec3,
    fore: Vec3,
    mm: f32,
}

impl Frame {
    /// So far along it, and so many millimetres outwards and ahead.
    fn at(&self, t: f32, out: f32, fore: f32) -> Vec3 {
        self.from.lerp(self.to, t) + (self.out * out + self.fore * fore) * self.mm
    }
}

struct Maker<'a> {
    plan: &'a Plan,
    hollow: Trunkful<'a>,
    mm: f32,
    all: RefCell<Vec<Piece>>,
}

impl Maker<'_> {
    fn add(&self, on: usize, hard: Hard, soft: f32, parts: Vec<Part>) {
        let (low, high) = parts.iter().map(Part::bounds).fold((Vec3::MAX, Vec3::MIN), |(a, b), (l, h)| (a.min(l), b.max(h)));
        self.all.borrow_mut().push(Piece { on, hard, parts, soft: soft * self.mm, low, high, rib: None });
    }

    fn rod(&self, a: Vec3, b: Vec3, ra: f32, rb: f32) -> Part {
        self.oval(a, b, Vec3::X, [ra, ra], [rb, rb])
    }

    fn oval(&self, a: Vec3, b: Vec3, side: Vec3, ra: [f32; 2], rb: [f32; 2]) -> Part {
        let k = self.mm;
        Part::Strut { a, b, side, ra: ra.map(|r| r * k), rb: rb.map(|r| r * k) }
    }

    fn plate(&self, at: [Vec3; 3], thick: [f32; 3]) -> Part {
        Part::Plate { at, thick: thick.map(|t| t * self.mm) }
    }

    fn frame(&self, id: usize, side: f32, was: f32) -> Frame {
        let b = self.plan.bones[id];
        let along = (b.tail - b.head).normalize_or(Vec3::NEG_Y);
        let out = Vec3::X * side;
        let out = (out - along * out.dot(along)).normalize();
        let fore = along.cross(out) * -side;
        let fore = if fore.z + 0.3 * fore.y < 0.0 { -fore } else { fore };
        // As thick as its length asks, but never far from the rest.
        let mm = (b.head.distance(b.tail) / was).clamp(0.85 * self.mm, 1.2 * self.mm);
        Frame { from: b.head, to: b.tail, along, out, fore, mm }
    }

    /// The middle of the spine at `z`.
    fn line(&self, z: f32) -> Vec3 {
        let b = &self.plan.bones;
        let y = |z: f32| {
            let id = if z > b[bone::CHEST].head.z {
                bone::CHEST
            } else if z > b[bone::LOIN].head.z {
                bone::LOIN
            } else {
                bone::PELVIS
            };
            let (h, t) = (b[id].head, b[id].tail);
            h.y + (t.y - h.y) * ((z - h.z) / (t.z - h.z)).clamp(-0.2, 1.2)
        };
        let e = 60.0 * self.mm;
        vec3(0.0, 0.25 * y(z - e) + 0.5 * y(z) + 0.25 * y(z + e), z)
    }

    fn on(&self, z: f32) -> usize {
        let b = &self.plan.bones;
        if z > b[bone::CHEST].head.z {
            bone::CHEST
        } else if z > b[bone::LOIN].head.z {
            bone::LOIN
        } else {
            bone::PELVIS
        }
    }

    /// Up from the spine to a little under the skin of the back.
    fn crest(&self, from: Vec3, way: Vec3, deep: f32, most: f32) -> Vec3 {
        let way = way.normalize();
        let skin = crate::muscle::surface(&self.plan.flesh, from, way);
        from + way * (from.distance(skin) - deep * self.mm).clamp(30.0 * self.mm, most * self.mm)
    }

    /// Ribs, breast and the spine of the trunk.
    fn trunk(&self) {
        let [ribs, loin] = self.hollow.count();
        let (n, m) = (ribs as usize, loin as usize);
        let step = self.hollow.z(1.0) - self.hollow.z(2.0);
        for i in 0..n + m {
            let v = i as f32 + 1.0;
            let z = self.hollow.z(v);
            let next = self.hollow.z(v + 1.0);
            let long = z - next;
            let c = self.line(z);
            let along = (self.line(z + 0.5 * long) - self.line(z - 0.5 * long)).normalize();
            let chest = i < n;
            let u = i as f32 / (n - 1) as f32;
            let (a, b) = (c - along * long * 0.43, c + along * long * 0.43);
            let r = if chest { 21.0 } else { 23.0 };
            let mut parts = vec![
                // A waisted drum, and the arch over the cord.
                self.oval(a, c, Vec3::X, [r * 1.1, r], [r * 0.86, r * 0.82]),
                self.oval(c, b, Vec3::X, [r * 0.86, r * 0.82], [r * 1.1, r]),
                self.oval(c + Vec3::Y * 24.0 * self.mm - along * long * 0.3, c + Vec3::Y * 24.0 * self.mm + along * long * 0.3, Vec3::X, [20.0, 13.0], [17.0, 12.0]),
            ];
            // The withers lean far back, the loin a little ahead.
            let lean = if chest { 0.62 - 0.80 * smooth(0.25, 0.95, u) } else { -0.22 };
            let foot = c + Vec3::Y * 26.0 * self.mm;
            let tall = if chest { 235.0 - 150.0 * smooth(0.22, 0.70, u) - 60.0 * smooth(0.12, 0.0, u) } else { 85.0 };
            let top = self.crest(foot, Vec3::Y - along * lean, 16.0, tall);
            let up = (top - foot).normalize();
            // A blade: long from front to back, thin, with a knob on top.
            let deep = if chest { 0.34 } else { 0.42 } * long;
            parts.push(self.plate([foot - along * deep, foot + along * deep * 0.8, top + along * deep * 0.7], [4.5, 4.0, 5.0]));
            parts.push(self.plate([foot - along * deep, top + along * deep * 0.7, top - along * deep * 0.8], [4.5, 5.0, 5.5]));
            parts.push(self.oval(top - along * deep * 0.8 - up * 4.0 * self.mm, top + along * deep * 0.7 - up * 4.0 * self.mm, Vec3::X, [8.0, 7.0], [6.5, 6.0]));
            for s in [-1.0f32, 1.0] {
                let x = Vec3::X * s * self.mm;
                // Joint faces to its neighbours.
                let at = c + Vec3::Y * 33.0 * self.mm;
                parts.push(self.oval(at + x * 13.0 - along * long * 0.52, at + x * 14.0 + along * long * 0.52, Vec3::X, [6.0, 8.0], [6.0, 7.0]));
                if chest {
                    // Where the rib leans on.
                    parts.push(self.oval(c + Vec3::Y * 16.0 * self.mm, c + Vec3::Y * 20.0 * self.mm + x * 42.0, along, [10.0, 9.0], [8.0, 8.0]));
                } else {
                    // The wide flat wings of the loin.
                    let k = [82.0, 104.0, 112.0, 108.0, 92.0, 70.0][(i - n).min(5)];
                    let tip = c + x * k + along * long * 0.10 - Vec3::Y * 2.0 * self.mm;
                    let root = c + x * 16.0 + Vec3::Y * 4.0 * self.mm;
                    parts.push(self.plate([root - along * long * 0.24, root + along * long * 0.24, tip + along * long * 0.17], [6.0, 6.0, 3.6]));
                    parts.push(self.plate([root - along * long * 0.24, tip + along * long * 0.17, tip - along * long * 0.17], [6.0, 3.6, 3.6]));
                }
            }
            let on = self.on(c.z);
            self.add(on, Hard::Bone, 9.0, parts);
            if i > 0 {
                // The disc before it.
                let d = self.line(z + 0.5 * step.min(long));
                let disc = self.oval(d - along * 4.0 * self.mm, d + along * 4.0 * self.mm, Vec3::X, [r * 1.02, r * 0.95], [r * 1.02, r * 0.95]);
                self.add(on, Hard::Gristle, 1.0, vec![disc]);
            }
        }
        self.ribs(n);
    }

    /// The middle of rib `i` at a height from 0, the floor, to 1, the spine.
    fn rib(&self, i: usize, n: usize, s: f32, y: f32) -> Vec3 {
        let u = i as f32 / (n - 1) as f32;
        let mm = self.mm;
        // It sets out sideways, and hangs back on its way down.
        let back = (28.0 + 95.0 * smooth(0.0, 0.45, u)) * (1.0 - y).powf(1.3) + 10.0 * (std::f32::consts::PI * y).sin();
        let z = self.hollow.z(i as f32 + 1.0) - back * mm;
        let [low, top] = self.hollow.rise(z);
        let round = (std::f32::consts::FRAC_PI_2 * (1.0 - y).min(0.30) / 0.30).sin();
        let wide = self.hollow.wall(z, y.min(0.93)) + 7.0 * mm;
        let near = 44.0 * mm;
        let x = if y > 0.70 { near + (wide - near).max(0.0) * round } else { wide };
        let high = low + (top - low) * y;
        // The neck of a rib climbs to the side of its vertebra.
        let home = self.line(z).y + 14.0 * mm;
        let lift = smooth(0.70, 1.0, y);
        vec3(s * x, high + (home - high) * lift * 0.92, z)
    }

    fn ribs(&self, n: usize) {
        // As many reach the breast bone as in a horse, 8 of 18, or a deer, 8 of 13.
        let whole = 8usize;
        let ends = |i: usize| {
            if i < whole {
                0.24 - 0.012 * i as f32
            } else {
                0.17 + 0.36 * ((i - whole + 1) as f32 / (n - whole) as f32).powf(1.25)
            }
        };
        let mut arch = [Vec3::ZERO; 2];
        for i in 0..n {
            let u = i as f32 / (n - 1) as f32;
            for (k, s) in [1.0f32, -1.0].into_iter().enumerate() {
                let end = ends(i);
                let steps = 22;
                let way: Vec<Vec3> = (0..=steps).map(|j| self.rib(i, n, s, 1.0 - (1.0 - end) * j as f32 / steps as f32)).collect();
                let on = self.on(way[4].z);
                // Broad in the middle of the chest, slim at both ends.
                let broad = 7.5 + 5.0 * smooth(0.0, 0.25, u) * smooth(1.0, 0.5, u) - 1.0 * smooth(0.8, 1.0, u);
                let flat = |t: f32| [broad * (0.72 + 0.40 * smooth(0.10, 0.75, t)), 5.2 - 0.6 * t + 2.0 * smooth(0.25, 0.0, t)];
                let mut parts: Vec<Part> = way
                    .windows(2)
                    .enumerate()
                    .map(|(j, w)| {
                        let t = |j: usize| j as f32 / steps as f32;
                        self.oval(w[0], w[1], Vec3::Z, flat(t(j)), flat(t(j + 1)))
                    })
                    .collect();
                // Head and knob on the spine, and a swelling where the gristle starts.
                let c = self.line(way[0].z + 12.0 * self.mm);
                parts.push(self.rod(way[0], c + Vec3::X * s * 20.0 * self.mm + Vec3::Y * 4.0 * self.mm, 7.0, 9.0));
                parts.push(self.rod(way[1] + Vec3::Y * 5.0 * self.mm, way[1] + Vec3::Y * 9.0 * self.mm, 8.0, 7.0));
                let last = way[steps];
                parts.push(self.oval(way[steps - 1], last, Vec3::Z, flat(1.0), [broad * 1.22, 6.4]));
                self.add(on, Hard::Bone, 5.0, parts);
                if let Some(p) = self.all.borrow_mut().last_mut() {
                    p.rib = Some((i, s));
                }
                // The gristle goes on down and ahead.
                let mm = self.mm;
                let to = if i < whole {
                    let z = self.hollow.z(i as f32 * 0.92 + 1.0) - 6.0 * mm;
                    let floor = self.hollow.rise(z)[0];
                    vec3(s * 20.0 * mm, floor + 2.0 * mm, z)
                } else {
                    let bow = arch[k];
                    bow + (last - bow).normalize_or(Vec3::Y) * 26.0 * mm
                };
                let bend = last.lerp(to, 0.5) + (way[steps] - way[steps - 2]).normalize_or(Vec3::NEG_Y) * last.distance(to) * 0.20;
                let mut parts = Vec::new();
                let mut from = last;
                for j in 1..=6 {
                    let t = j as f32 / 6.0;
                    let q = last * (1.0 - t).powi(2) + bend * 2.0 * t * (1.0 - t) + to * t * t;
                    let r = [broad * (1.0 - 0.45 * t), 5.6 - 1.4 * t];
                    parts.push(self.oval(from, q, Vec3::Z, [r[0] + 0.5, r[1]], r));
                    from = q;
                }
                arch[k] = if i < whole { to } else { last.lerp(to, 0.45) };
                self.add(on, Hard::Gristle, 4.0, parts);
                if let Some(p) = self.all.borrow_mut().last_mut() {
                    p.rib = Some((i, s));
                }
            }
        }
        // The breast bone: a keel of six pieces with gristle between them.
        let from = self.hollow.z(0.6);
        let to = self.hollow.z(whole as f32 * 0.92 + 1.2);
        for j in 0..6 {
            let at = |t: f32| {
                let z = from + (to - from) * (j as f32 + t) / 6.0;
                vec3(0.0, self.hollow.rise(z)[0] - 5.0 * self.mm, z)
            };
            let flat = j as f32 / 5.0;
            let r = [8.0 + 14.0 * flat, 17.0 - 6.0 * flat];
            let part = self.oval(at(0.10), at(0.90), Vec3::X, r, r);
            self.add(bone::CHEST, Hard::Bone, 2.0, vec![part]);
            let part = self.oval(at(0.80), at(1.20), Vec3::X, r, r.map(|r| r * 0.96));
            self.add(bone::CHEST, Hard::Gristle, 2.0, vec![part]);
        }
    }

    fn hips(&self) {
        let mm = self.mm;
        let b = self.plan.bones[bone::PELVIS];
        let start = self.hollow.z(self.hollow.count().iter().sum::<f32>() + 0.6);
        let end = b.tail.z + 0.10 * (b.head.z - b.tail.z);
        // The sacrum, five in one.
        let mut parts = Vec::new();
        let at = |z: f32| self.line(z);
        for i in 0..5 {
            let (z, e) = (start + (end - start) * i as f32 / 5.0, start + (end - start) * (i as f32 + 1.0) / 5.0);
            let k = 1.0 - 0.13 * i as f32;
            parts.push(self.oval(at(z), at(e), Vec3::X, [30.0 * k, 17.0 * k], [26.0 * k, 15.0 * k]));
            let foot = at(0.5 * (z + e)) + Vec3::Y * 14.0 * mm;
            let top = self.crest(foot, vec3(0.0, 1.0, -0.42), 14.0, 78.0 - 9.0 * i as f32);
            let deep = 0.34 * (z - e);
            parts.push(self.plate([foot + Vec3::Z * deep, foot - Vec3::Z * deep, top - Vec3::Z * deep], [5.0, 5.0, 5.5]));
            parts.push(self.plate([foot + Vec3::Z * deep, top - Vec3::Z * deep, top + Vec3::Z * deep * 0.6], [5.0, 5.5, 5.0]));
        }
        for s in [-1.0f32, 1.0] {
            let c = at(start - 14.0 * mm);
            parts.push(self.plate([c + Vec3::Z * 16.0 * mm, c - Vec3::Z * 60.0 * mm, c + vec3(s * 92.0, 6.0, 10.0) * mm], [12.0, 9.0, 8.0]));
        }
        self.add(bone::PELVIS, Hard::Bone, 9.0, parts);
        // Down the tail.
        let t = self.plan.bones[bone::TAIL];
        for i in 0..11 {
            let p = |k: f32| t.head.lerp(t.tail, (i as f32 + k) / 11.0 * 0.62);
            let r = 13.0 * (1.0 - 0.07 * i as f32);
            let parts = vec![self.rod(p(0.06), p(0.5), r, r * 0.66), self.rod(p(0.5), p(0.94), r * 0.66, r * 0.95)];
            self.add(bone::TAIL, Hard::Bone, 4.0, parts);
        }
        let mut both = Vec::new();
        for (leg, s) in [(2, 1.0f32), (3, -1.0)] {
            let socket = self.plan.bones[self.plan.legs[leg].upper].head;
            let c = at(start);
            let flesh = &self.plan.flesh;
            let reach = |from: Vec3, way: Vec3, deep: f32| {
                let way = way.normalize();
                let skin = crate::muscle::surface(flesh, from, way);
                from + way * (from.distance(skin) - deep * mm).max(0.0)
            };
            // The point of the hip, of the croup, and of the buttock.
            let hook = reach(c + vec3(s * 60.0, 0.0, 10.0) * mm, vec3(s, 0.06, 0.05), 24.0);
            let croup = c + vec3(s * 30.0, 0.0, -36.0) * mm;
            let croup = self.crest(croup, vec3(s * 0.05, 1.0, 0.0), 22.0, 74.0);
            let seat = reach(socket + vec3(s * 6.0, 6.0, -60.0) * mm, vec3(s * 0.15, 0.10, -1.0), 30.0);
            let neck = socket.lerp((hook + croup) * 0.5, 0.42);
            let cup = socket + vec3(s * 4.0, 6.0, 0.0) * mm;
            both.push(self.plate([hook, croup, neck], [9.0, 8.0, 12.0]));
            both.push(self.oval(hook + vec3(0.0, 26.0, -8.0) * mm, hook + vec3(-s * 4.0, -30.0, 6.0) * mm, Vec3::X, [13.0, 17.0], [12.0, 15.0]));
            both.push(self.oval(hook, croup, Vec3::Y, [12.0, 8.0], [15.0, 11.0]));
            both.push(self.oval(neck, cup, Vec3::Y, [23.0, 14.0], [36.0, 27.0]));
            // Pubis and ischium round the hole in the floor.
            let front = vec3(s * 7.0 * mm, socket.y - 78.0 * mm, socket.z + 18.0 * mm);
            let rear = vec3(s * 9.0 * mm, socket.y - 62.0 * mm, seat.z + 60.0 * mm);
            both.push(self.oval(cup, front, Vec3::Z, [22.0, 14.0], [15.0, 9.0]));
            both.push(self.oval(cup, seat.lerp(cup, 0.25), Vec3::Y, [24.0, 14.0], [20.0, 12.0]));
            both.push(self.oval(front, rear, Vec3::X, [15.0, 11.0], [14.0, 9.0]));
            both.push(self.plate([rear, seat, seat.lerp(cup, 0.42)], [8.0, 13.0, 8.0]));
            both.push(self.plate([rear, front.lerp(rear, 0.55), seat.lerp(cup, 0.30)], [8.0, 8.0, 7.0]));
            both.push(self.oval(seat + vec3(s * 26.0, 10.0, 6.0) * mm, seat + vec3(-s * 12.0, -14.0, 4.0) * mm, Vec3::Y, [13.0, 11.0], [12.0, 10.0]));
        }
        self.add(bone::PELVIS, Hard::Bone, 14.0, both);
    }

    fn fore(&self, leg: Leg, s: f32) {
        if let Some(id) = leg.blade {
            // The shoulder blade: a long thin triangle with a ridge.
            let f = self.frame(id, s, 0.385);
            let top = |fore: f32| f.at(0.02 + 0.10 * (fore / 90.0).abs(), 0.0, fore);
            let low = |fore: f32| f.at(0.86, 0.0, fore);
            let (a, b, c) = (top(-98.0), top(2.0), top(72.0));
            let parts = vec![
                self.plate([a, b, low(-14.0)], [4.0, 3.2, 9.0]),
                self.plate([b, c, low(18.0)], [3.2, 3.6, 9.0]),
                self.plate([b, low(-14.0), low(18.0)], [3.2, 9.0, 9.0]),
                self.oval(a, low(-18.0), f.fore, [6.0, 6.0], [10.0, 9.0]),
                self.oval(f.at(0.80, 0.0, 2.0), f.at(0.985, 0.0, 2.0), f.fore, [23.0, 13.0], [31.0, 24.0]),
                self.oval(f.at(0.90, 0.0, 26.0), f.at(0.965, -4.0, 40.0), f.fore, [13.0, 13.0], [14.0, 13.0]),
                self.plate([f.at(0.10, 0.0, 12.0), f.at(0.45, 24.0, 4.0), f.at(0.78, 0.0, 4.0)], [3.5, 5.0, 3.5]),
                self.oval(f.at(0.34, 20.0, 8.0), f.at(0.54, 20.0, 2.0), f.fore, [6.5, 5.0], [6.5, 5.0]),
            ];
            self.add(id, Hard::Bone, 7.0, parts);
            let parts = vec![self.plate([a, c, f.at(-0.10, 0.0, -14.0)], [4.0, 3.6, 2.4])];
            self.add(id, Hard::Gristle, 3.0, parts);
        }
        // Humerus.
        let f = self.frame(leg.upper, s, 0.314);
        let parts = vec![
            self.rod(f.at(0.02, 0.0, -10.0), f.at(0.05, 0.0, -8.0), 31.0, 30.0),
            self.oval(f.at(-0.02, 26.0, 16.0), f.at(0.12, 24.0, 12.0), f.fore, [21.0, 14.0], [19.0, 13.0]),
            self.oval(f.at(-0.01, -20.0, 24.0), f.at(0.10, -16.0, 16.0), f.fore, [14.0, 13.0], [14.0, 12.0]),
            self.oval(f.at(0.05, 4.0, 0.0), f.at(0.40, 5.0, 0.0), f.out, [31.0, 28.0], [19.0, 21.0]),
            self.oval(f.at(0.40, 5.0, 0.0), f.at(0.72, 0.0, 0.0), f.out, [19.0, 21.0], [18.5, 20.0]),
            self.oval(f.at(0.72, 0.0, 0.0), f.at(0.93, 0.0, 0.0), f.out, [18.5, 20.0], [35.0, 21.0]),
            self.oval(f.at(0.28, 24.0, 6.0), f.at(0.44, 26.0, 8.0), f.along, [16.0, 7.0], [10.0, 6.0]),
            self.oval(f.at(0.955, -35.0, 5.0), f.at(0.955, 0.0, 5.0), f.fore, [23.0, 23.0], [19.0, 19.0]),
            self.oval(f.at(0.955, 0.0, 5.0), f.at(0.955, 33.0, 5.0), f.fore, [19.0, 19.0], [21.0, 21.0]),
            self.oval(f.at(0.84, -26.0, -14.0), f.at(0.97, -28.0, -26.0), f.out, [11.0, 11.0], [10.0, 12.0]),
            self.oval(f.at(0.82, 24.0, -12.0), f.at(0.97, 26.0, -22.0), f.out, [9.0, 10.0], [9.0, 11.0]),
        ];
        self.add(leg.upper, Hard::Bone, 12.0, parts);
        // Radius and ulna, grown together.
        let f = self.frame(leg.lower, s, 0.361);
        let parts = vec![
            self.oval(f.at(0.045, -36.0, 4.0), f.at(0.045, 36.0, 4.0), f.fore, [18.0, 15.0], [18.0, 15.0]),
            self.oval(f.at(0.05, 0.0, 4.0), f.at(0.22, 0.0, 6.0), f.out, [36.0, 20.0], [21.0, 14.0]),
            self.oval(f.at(0.22, 0.0, 6.0), f.at(0.60, 0.0, 8.0), f.out, [21.0, 14.0], [20.0, 13.5]),
            self.oval(f.at(0.60, 0.0, 8.0), f.at(0.88, 0.0, 2.0), f.out, [20.0, 13.5], [30.0, 18.0]),
            self.oval(f.at(0.88, 0.0, 2.0), f.at(0.965, 0.0, 0.0), f.out, [30.0, 18.0], [35.0, 21.0]),
            // The elbow, a tall flat lever.
            self.plate([f.at(0.10, 3.0, -30.0), f.at(-0.19, 0.0, -66.0), f.at(-0.10, 0.0, -34.0)], [9.0, 11.0, 9.0]),
            self.oval(f.at(-0.19, 0.0, -68.0), f.at(-0.13, 0.0, -78.0), f.out, [13.0, 14.0], [11.0, 9.0]),
            self.oval(f.at(0.03, 3.0, -26.0), f.at(0.28, 10.0, -14.0), f.out, [11.0, 14.0], [7.0, 8.0]),
            self.oval(f.at(0.28, 10.0, -14.0), f.at(0.55, 12.0, -4.0), f.out, [7.0, 8.0], [3.0, 4.0]),
        ];
        self.add(leg.lower, Hard::Bone, 9.0, parts);
        // Seven stones in two rows, and one behind.
        let f = self.frame(leg.cannon, s, 0.250);
        for (row, tall) in [(-0.075, 13.0), (0.035, 11.0)] {
            for x in [-21.0, 1.0, 22.0] {
                let part = self.oval(f.at(row - 0.012, x, 2.0), f.at(row + 0.012, x, 2.0), f.out, [11.6, 19.0], [11.6, 19.0]);
                let _ = tall;
                self.add(leg.cannon, Hard::Bone, 1.0, vec![part]);
            }
        }
        let part = self.plate([f.at(-0.10, 10.0, -22.0), f.at(0.03, 10.0, -20.0), f.at(-0.04, 16.0, -48.0)], [7.0, 7.0, 6.0]);
        self.add(leg.cannon, Hard::Bone, 3.0, vec![part]);
        self.cannon(leg, s, 0.250, [18.0, 14.5]);
    }

    /// The cannon with its splints, and the toe below it.
    fn cannon(&self, leg: Leg, s: f32, was: f32, r: [f32; 2]) {
        let f = self.frame(leg.cannon, s, was);
        let cloven = self.plan.skin.stock.is_some() || matches!(self.plan.sight, foreplay_eyes::AnimalEye::Deer | foreplay_eyes::AnimalEye::Elk);
        let w = r[0];
        let parts = vec![
            self.oval(f.at(0.09, 0.0, 0.0), f.at(0.20, 0.0, 0.0), f.out, [27.0, 20.0], [w * 1.05, r[1] * 1.05]),
            self.oval(f.at(0.20, 0.0, 0.0), f.at(0.78, 0.0, 1.0), f.out, [w * 1.05, r[1] * 1.05], [w, r[1] * 0.92]),
            self.oval(f.at(0.78, 0.0, 1.0), f.at(0.94, 0.0, 0.0), f.out, [w, r[1] * 0.92], [24.0, 15.0]),
            self.oval(f.at(0.965, -23.0, 0.0), f.at(0.965, 23.0, 0.0), f.fore, [18.0, 18.0], [18.0, 18.0]),
            self.oval(f.at(0.965, -3.0, 0.0), f.at(0.965, 3.0, 0.0), f.fore, [21.0, 21.0], [21.0, 21.0]),
        ];
        self.add(leg.cannon, Hard::Bone, 7.0, parts);
        if !cloven {
            for x in [-1.0, 1.0] {
                let parts = vec![
                    self.oval(f.at(0.09, x * 20.0, -13.0), f.at(0.24, x * 17.0, -16.0), f.out, [8.0, 9.0], [4.5, 6.0]),
                    self.oval(f.at(0.24, x * 17.0, -16.0), f.at(0.66, x * 14.0, -15.0), f.out, [4.5, 6.0], [2.2, 2.6]),
                    self.rod(f.at(0.665, x * 14.0, -15.0), f.at(0.68, x * 14.0, -15.0), 3.6, 3.2),
                ];
                self.add(leg.cannon, Hard::Bone, 3.0, parts);
            }
        }
        for x in [-11.0, 11.0] {
            let part = self.oval(f.at(0.93, x, -27.0), f.at(1.03, x, -28.0), f.out, [8.0, 9.0], [8.0, 8.0]);
            self.add(leg.cannon, Hard::Bone, 1.0, vec![part]);
        }
        let g = self.frame(leg.foot, s, 0.180);
        let toes: &[f32] = if cloven { &[-13.0, 13.0] } else { &[0.0] };
        for &x in toes {
            let k = if cloven { 0.58 } else { 1.0 };
            let first = vec![
                self.oval(g.at(0.10, x, 0.0), g.at(0.27, x, 0.0), g.out, [27.0 * k, 18.0], [16.5 * k, 12.0]),
                self.oval(g.at(0.27, x, 0.0), g.at(0.47, x, 0.0), g.out, [16.5 * k, 12.0], [23.0 * k, 13.0]),
            ];
            self.add(leg.foot, Hard::Bone, 6.0, first);
            let second = vec![
                self.oval(g.at(0.535, x, 0.0), g.at(0.61, x, 0.0), g.out, [25.0 * k, 16.0], [20.0 * k, 13.0]),
                self.oval(g.at(0.61, x, 0.0), g.at(0.68, x, 0.0), g.out, [20.0 * k, 13.0], [23.0 * k, 14.0]),
            ];
            self.add(leg.foot, Hard::Bone, 5.0, second);
        }
    }

    fn hind(&self, leg: Leg, s: f32) {
        // Femur: the head stands off to the inside, and what the big muscles
        // pull on to the outside.
        let f = self.frame(leg.upper, s, 0.418);
        let parts = vec![
            self.rod(f.at(0.0, 0.0, 0.0), f.at(0.004, 2.0, 0.0), 28.0, 28.0),
            self.oval(f.at(0.01, 4.0, 0.0), f.at(0.08, 42.0, -2.0), f.fore, [20.0, 21.0], [22.0, 28.0]),
            self.oval(f.at(-0.09, 62.0, -18.0), f.at(0.08, 60.0, -12.0), f.fore, [19.0, 12.0], [25.0, 15.0]),
            self.oval(f.at(0.06, 46.0, -4.0), f.at(0.34, 38.0, 0.0), f.out, [33.0, 25.0], [22.0, 21.0]),
            self.oval(f.at(0.34, 38.0, 0.0), f.at(0.66, 20.0, 2.0), f.out, [22.0, 21.0], [20.0, 23.0]),
            self.oval(f.at(0.66, 20.0, 2.0), f.at(0.88, 4.0, 4.0), f.out, [20.0, 23.0], [36.0, 31.0]),
            // The third trochanter, a horse's own.
            self.plate([f.at(0.20, 58.0, 2.0), f.at(0.40, 50.0, 2.0), f.at(0.31, 76.0, 10.0)], [8.0, 7.0, 7.0]),
            self.oval(f.at(0.17, 12.0, -8.0), f.at(0.27, 14.0, -4.0), f.out, [11.0, 8.0], [9.0, 8.0]),
            // Two knuckles behind, and the groove for the kneecap in front.
            self.oval(f.at(0.92, -27.0, -18.0), f.at(0.99, -26.0, -6.0), f.out, [18.0, 27.0], [17.0, 24.0]),
            self.oval(f.at(0.92, 27.0, -18.0), f.at(0.99, 26.0, -6.0), f.out, [18.0, 27.0], [17.0, 24.0]),
            self.oval(f.at(0.82, -22.0, 34.0), f.at(0.96, -18.0, 32.0), f.out, [12.0, 17.0], [11.0, 13.0]),
            self.oval(f.at(0.84, 20.0, 28.0), f.at(0.96, 17.0, 28.0), f.out, [9.0, 14.0], [9.0, 12.0]),
        ];
        self.add(leg.upper, Hard::Bone, 13.0, parts);
        let cap = f.at(0.88, 0.0, 62.0);
        let parts = vec![self.oval(cap - f.along * 22.0 * f.mm, cap + f.along * 24.0 * f.mm, f.out, [30.0, 14.0], [15.0, 12.0])];
        self.add(leg.upper, Hard::Bone, 6.0, parts);
        // Tibia: three-cornered above, flat and twisted below.
        let f = self.frame(leg.lower, s, 0.376);
        let parts = vec![
            self.oval(f.at(0.045, -24.0, -6.0), f.at(0.045, 24.0, -6.0), f.fore, [25.0, 13.0], [25.0, 13.0]),
            self.oval(f.at(0.05, 0.0, -4.0), f.at(0.26, 2.0, 0.0), f.out, [40.0, 30.0], [22.0, 20.0]),
            self.plate([f.at(0.03, 8.0, 36.0), f.at(0.10, 10.0, 10.0), f.at(0.36, 6.0, 18.0)], [12.0, 13.0, 8.0]),
            self.oval(f.at(0.26, 2.0, 0.0), f.at(0.64, 0.0, 2.0), f.out, [22.0, 20.0], [20.0, 15.0]),
            self.oval(f.at(0.64, 0.0, 2.0), f.at(0.90, 0.0, 0.0), f.out, [20.0, 15.0], [31.0, 20.0]),
            self.oval(f.at(0.90, -30.0, 0.0), f.at(0.985, -31.0, 0.0), f.fore, [15.0, 9.0], [12.0, 8.0]),
            self.oval(f.at(0.90, 28.0, -2.0), f.at(0.975, 29.0, -2.0), f.fore, [14.0, 9.0], [11.0, 8.0]),
        ];
        self.add(leg.lower, Hard::Bone, 11.0, parts);
        let parts = vec![self.oval(f.at(0.05, 42.0, -12.0), f.at(0.12, 38.0, -14.0), f.fore, [12.0, 5.0], [6.0, 4.0]), self.rod(f.at(0.12, 38.0, -14.0), f.at(0.42, 24.0, -8.0), 4.0, 1.8)];
        self.add(leg.lower, Hard::Bone, 3.0, parts);
        // The hock: a pulley, the heel, and two flat rows.
        let g = self.frame(leg.cannon, s, 0.296);
        let parts = vec![
            self.oval(g.at(-0.030, -23.0, 8.0), g.at(-0.030, -8.0, 8.0), g.fore, [24.0, 24.0], [19.0, 19.0]),
            self.oval(g.at(-0.030, 8.0, 8.0), g.at(-0.030, 22.0, 8.0), g.fore, [19.0, 19.0], [23.0, 23.0]),
            self.oval(g.at(0.0, -20.0, 2.0), g.at(0.0, 20.0, 2.0), g.fore, [17.0, 13.0], [17.0, 13.0]),
        ];
        self.add(leg.cannon, Hard::Bone, 7.0, parts);
        let parts = vec![
            self.oval(g.at(0.045, 14.0, -18.0), g.at(-0.16, 8.0, -40.0), g.fore, [19.0, 12.0], [14.0, 10.0]),
            self.oval(g.at(-0.16, 8.0, -40.0), g.at(-0.225, 6.0, -44.0), g.fore, [15.0, 11.0], [19.0, 14.0]),
            self.oval(g.at(-0.02, -14.0, -20.0), g.at(-0.03, 10.0, -26.0), g.fore, [12.0, 9.0], [14.0, 10.0]),
        ];
        self.add(leg.cannon, Hard::Bone, 9.0, parts);
        for t in [0.048, 0.080] {
            let part = self.oval(g.at(t - 0.007, 0.0, 0.0), g.at(t + 0.007, 0.0, 0.0), g.out, [27.0, 22.0], [27.0, 22.0]);
            self.add(leg.cannon, Hard::Bone, 1.0, vec![part]);
        }
        self.cannon(leg, s, 0.296, [16.5, 16.5]);
    }

    /// Seven in the neck: the atlas with its wings, the long axis, five more.
    fn neck(&self) {
        let b = &self.plan.bones;
        let (low, mid, top) = (b[bone::NECK].head, b[bone::NAPE].head, b[bone::NAPE].tail);
        let long = low.distance(mid) + mid.distance(top);
        let at = |t: f32| {
            let d = t * long;
            let first = low.distance(mid);
            if d < first { low.lerp(mid, d / first) } else { mid.lerp(top, (d - first) / (long - first)) }
        };
        let way = |t: f32| (at((t + 0.08).min(1.0)) - at((t - 0.08).max(0.0))).normalize();
        let split = low.distance(mid) / long;
        let cuts = [0.02, 0.155, 0.300, 0.450, 0.600, 0.745, 0.910, 0.995];
        for i in 0..7 {
            let (a, z) = (cuts[i] + 0.008, cuts[i + 1] - 0.008);
            let m = 0.5 * (a + z);
            let (along, c) = (way(m), at(m));
            let up = (Vec3::Y - along * along.y).normalize();
            let half = 0.5 * (z - a) * long;
            let id = if m < split { bone::NECK } else { bone::NAPE };
            let mm = self.mm;
            let mut parts = Vec::new();
            if i == 6 {
                parts.push(self.oval(c - along * half * 0.7, c + along * half * 0.7, Vec3::X, [44.0, 27.0], [46.0, 30.0]));
                for s in [-1.0f32, 1.0] {
                    let x = Vec3::X * s * mm;
                    parts.push(self.plate([c + x * 34.0 - along * half, c + x * 34.0 + along * half * 0.8, c + x * 74.0 - up * 12.0 * mm - along * half * 0.7], [9.0, 9.0, 5.0]));
                }
                self.add(id, Hard::Bone, 9.0, parts);
                continue;
            }
            let r = 23.0 - 1.5 * i as f32 * 0.5;
            parts.push(self.oval(c - along * half, c, Vec3::X, [r * 1.12, r * 1.12], [r * 0.80, r * 0.80]));
            parts.push(self.oval(c, c + along * half, Vec3::X, [r * 0.80, r * 0.80], [r * 0.95, r * 0.95]));
            parts.push(self.oval(c + up * 22.0 * mm - along * half * 0.75, c + up * 22.0 * mm + along * half * 0.70, Vec3::X, [24.0, 14.0], [21.0, 13.0]));
            for s in [-1.0f32, 1.0] {
                let x = Vec3::X * s * mm;
                parts.push(self.oval(c + x * 29.0 + up * 22.0 * mm - along * half * 1.05, c + x * 26.0 + up * 26.0 * mm - along * half * 0.35, Vec3::X, [12.0, 13.0], [10.0, 9.0]));
                parts.push(self.oval(c + x * 27.0 + up * 28.0 * mm + along * half * 0.35, c + x * 30.0 + up * 32.0 * mm + along * half * 1.02, Vec3::X, [10.0, 9.0], [12.0, 11.0]));
                parts.push(self.plate([c + x * 16.0 - along * half * 0.6, c + x * 16.0 + along * half * 0.6, c + x * 46.0 - up * 24.0 * mm - along * half * 0.62], [9.0, 8.0, 6.0]));
                parts.push(self.plate([c + x * 16.0 - along * half * 0.2, c + x * 16.0 + along * half * 0.7, c + x * 44.0 - up * 26.0 * mm + along * half * 0.45], [8.0, 8.0, 6.0]));
            }
            let tall = if i == 5 { 62.0 } else if i == 0 { 58.0 } else { 34.0 };
            let foot = c + up * 24.0 * mm;
            let (p, q) = (foot - along * half * 0.70, foot + along * half * if i == 5 { 0.9 } else { 0.4 });
            parts.push(self.plate([p, q, foot + up * (tall - 24.0) * mm - along * half * 0.2], [5.0, 5.0, 6.0]));
            if i == 5 {
                parts.push(self.oval(foot + up * 26.0 * mm - along * half * 0.7, foot + up * 22.0 * mm + along * half * 0.9, Vec3::X, [9.0, 8.0], [6.0, 7.0]));
                parts.push(self.rod(c + along * half, c + along * (half + 22.0 * mm), 12.0, 9.0));
            }
            self.add(id, Hard::Bone, 9.0, parts);
        }
    }

    /// Skull, jaw and teeth. The places are read off a scan of a horse's skull
    /// (matousekfoto, CC BY 4.0, zenodo.org/records/10302350), from the side and
    /// from above, in steps of about 1.16 mm: outwards from the middle, up from the
    /// lower rim of the jaw, and back from the front teeth. Its eye socket goes
    /// round the eye and its front teeth behind the lips.
    fn skull(&self) {
        const SOCKET: [f32; 2] = [208.0, 272.0];
        const TEETH: [f32; 2] = [16.0, 4.0];
        let b = self.plan.bones[bone::HEAD];
        let eye = (0.5 * (self.plan.eyes[0] + self.plan.eyes[1])).with_x(0.0);
        let nose = (b.tail - b.head).with_x(0.0).normalize();
        let tip = crate::muscle::surface(&self.plan.flesh, b.tail - nose * 0.12 * self.plan.hip, nose).with_x(0.0) - nose * 20.0 * self.mm;
        // Of the horse with the measured legs it is 540 mm long.
        let k = 540.0 / 459.0 * self.mm;
        let from = vec2(SOCKET[0] - TEETH[0], SOCKET[1] - TEETH[1]);
        // Turned round the eye until 9 mm of skin lie on the bones of the nose:
        // the middle of those is 145 back and 195 up.
        let aim = vec2(eye.y - tip.y, eye.z - tip.z);
        let lay = |turn: f32| {
            let to = bevy_math::Vec2::from_angle(turn).rotate(aim).normalize() * from.length() * k;
            (to, eye - vec3(0.0, to.x, to.y))
        };
        let free = |turn: f32| {
            let (to, _) = lay(turn);
            let over = eye - vec3(0.0, to.x, to.y) * 0.336 + vec3(0.0, -to.y, to.x).normalize() * 0.192 * from.length() * k;
            -self.plan.outside(over)
        };
        let turn = (-15..=15).map(|i| 0.02 * i as f32).min_by(|a, b| ((free(*a) - 9.0 * self.mm).abs() + 0.004 * a.abs()).total_cmp(&((free(*b) - 9.0 * self.mm).abs() + 0.004 * b.abs()))).unwrap_or(0.0);
        let (to, tip) = lay(turn);
        // Up and back of the skull, in the animal: turned, not mirrored.
        let (f, t) = (from.normalize(), to.normalize());
        let (cos, sin) = (f.dot(vec2(t.x, -t.y)), f.perp_dot(vec2(t.x, -t.y)));
        let up = vec3(0.0, cos, -sin);
        let back = vec3(0.0, -sin, -cos);
        let q = |w: f32, h: f32, s: f32| tip + (Vec3::X * w + up * (h - TEETH[0]) + back * (s - TEETH[1])) * k;
        let strut = |a: [f32; 3], b: [f32; 3], side: Vec3, ra: [f32; 2], rb: [f32; 2]| Part::Strut { a: q(a[0], a[1], a[2]), b: q(b[0], b[1], b[2]), side, ra: ra.map(|r| r * k), rb: rb.map(|r| r * k) };
        let plate = |at: [[f32; 3]; 3], thick: [f32; 3]| Part::Plate { at: at.map(|a| q(a[0], a[1], a[2])), thick: thick.map(|t| t * k) };
        // The long box of face and brain: back, lower and upper edge, half its width.
        let boxes: [[f32; 4]; 12] = [
            [10.0, 20.0, 44.0, 27.0], [40.0, 48.0, 76.0, 23.0], [80.0, 78.0, 118.0, 20.0], [106.0, 82.0, 152.0, 25.0], [132.0, 80.0, 178.0, 36.0], [165.0, 82.0, 199.0, 46.0],
            [205.0, 90.0, 219.0, 53.0], [250.0, 104.0, 237.0, 52.0], [300.0, 150.0, 258.0, 47.0], [340.0, 190.0, 277.0, 50.0], [390.0, 200.0, 285.0, 48.0], [440.0, 212.0, 280.0, 38.0],
        ];
        let mut parts: Vec<Part> = boxes
            .windows(2)
            .map(|w| {
                let [a, b] = [w[0], w[1]];
                strut([0.0, 0.5 * (a[1] + a[2]), a[0]], [0.0, 0.5 * (b[1] + b[2]), b[0]], Vec3::X, [a[3], 0.5 * (a[2] - a[1])], [b[3], 0.5 * (b[2] - b[1])])
            })
            .collect();
        for x in [-1.0f32, 1.0] {
            let bar = |a: [f32; 3], b: [f32; 3], ra: [f32; 2], rb: [f32; 2]| strut([a[0] * x, a[1], a[2]], [b[0] * x, b[1], b[2]], Vec3::X, ra, rb);
            let sheet = |at: [[f32; 3]; 3], thick: [f32; 3]| plate(at.map(|a| [a[0] * x, a[1], a[2]]), thick);
            parts.extend([
                // The two nose bones end in a free point.
                bar([5.0, 139.0, 32.0], [11.0, 164.0, 92.0], [5.0, 3.0], [12.0, 4.5]),
                bar([11.0, 164.0, 92.0], [18.0, 191.0, 145.0], [12.0, 4.5], [18.0, 6.0]),
                // Wall of the upper jaw, over the roots of the teeth.
                bar([32.0, 98.0, 128.0], [46.0, 122.0, 200.0], [9.0, 17.0], [12.0, 24.0]),
                bar([46.0, 122.0, 200.0], [50.0, 140.0, 262.0], [12.0, 24.0], [10.0, 24.0]),
                // The crest of the face runs under the eye and on as its arch.
                bar([45.0, 126.0, 160.0], [63.0, 150.0, 225.0], [7.0, 5.0], [10.0, 7.0]),
                bar([63.0, 150.0, 225.0], [83.0, 172.0, 268.0], [10.0, 8.0], [7.0, 11.0]),
                bar([83.0, 172.0, 268.0], [89.0, 196.0, 306.0], [7.0, 11.0], [6.0, 10.0]),
                bar([89.0, 196.0, 306.0], [84.0, 226.0, 334.0], [6.0, 10.0], [7.0, 8.0]),
                bar([84.0, 226.0, 334.0], [58.0, 226.0, 362.0], [8.0, 8.0], [10.0, 9.0]),
                sheet([[52.0, 110.0, 205.0], [63.0, 150.0, 225.0], [52.0, 185.0, 215.0]], [6.0, 6.0, 6.0]),
                sheet([[63.0, 150.0, 225.0], [66.0, 212.0, 243.0], [50.0, 200.0, 205.0]], [6.0, 6.0, 7.0]),
                sheet([[63.0, 150.0, 225.0], [83.0, 172.0, 268.0], [66.0, 212.0, 243.0]], [6.0, 6.0, 6.0]),
                // Forehead out to the rim of the socket, and the bar behind it.
                sheet([[0.0, 234.0, 245.0], [66.0, 216.0, 243.0], [82.0, 236.0, 272.0]], [7.0, 6.0, 5.0]),
                sheet([[0.0, 234.0, 245.0], [82.0, 236.0, 272.0], [0.0, 262.0, 306.0]], [7.0, 5.0, 7.0]),
                sheet([[82.0, 236.0, 272.0], [80.0, 240.0, 292.0], [0.0, 262.0, 306.0]], [5.0, 5.0, 7.0]),
                bar([66.0, 214.0, 243.0], [83.0, 236.0, 272.0], [5.0, 6.0], [5.0, 5.0]),
                bar([82.0, 238.0, 284.0], [90.0, 208.0, 311.0], [5.0, 9.0], [5.0, 7.0]),
                // Crests of the brain case, and what the neck holds on to.
                bar([34.0, 268.0, 318.0], [5.0, 284.0, 385.0], [4.0, 4.0], [4.0, 5.0]),
                bar([0.0, 285.0, 440.0], [38.0, 262.0, 432.0], [6.0, 6.0], [6.0, 7.0]),
                bar([44.0, 218.0, 412.0], [40.0, 176.0, 438.0], [5.0, 11.0], [3.0, 5.0]),
                bar([15.0, 236.0, 446.0], [21.0, 216.0, 450.0], [10.0, 13.0], [9.0, 11.0]),
                bar([46.0, 226.0, 376.0], [44.0, 222.0, 400.0], [13.0, 14.0], [12.0, 15.0]),
            ]);
        }
        parts.push(plate([[0.0, 276.0, 350.0], [0.0, 291.0, 418.0], [0.0, 270.0, 420.0]], [3.0, 4.0, 6.0]));
        self.add(bone::HEAD, Hard::Bone, 13.0, parts);

        let mut parts = vec![strut([0.0, 18.0, 10.0], [0.0, 24.0, 62.0], Vec3::X, [27.0, 9.0], [15.0, 11.0])];
        for x in [-1.0f32, 1.0] {
            let bar = |a: [f32; 3], b: [f32; 3], ra: [f32; 2], rb: [f32; 2]| strut([a[0] * x, a[1], a[2]], [b[0] * x, b[1], b[2]], Vec3::X, ra, rb);
            let sheet = |at: [[f32; 3]; 3], thick: [f32; 3]| plate(at.map(|a| [a[0] * x, a[1], a[2]]), thick);
            let [a, b, c, d, e, f, g, h] = [[37.0, 20.0, 230.0], [38.0, 76.0, 222.0], [52.0, 12.0, 315.0], [50.0, 116.0, 288.0], [60.0, 34.0, 374.0], [64.0, 110.0, 384.0], [68.0, 198.0, 362.0], [64.0, 192.0, 336.0]];
            parts.extend([
                bar([9.0, 24.0, 62.0], [27.0, 28.0, 124.0], [8.0, 11.0], [9.0, 15.0]),
                bar([27.0, 28.0, 124.0], [35.0, 38.0, 180.0], [9.0, 15.0], [10.0, 23.0]),
                bar([35.0, 38.0, 180.0], [39.0, 47.0, 232.0], [10.0, 23.0], [9.0, 30.0]),
                sheet([a, b, d], [6.0, 7.0, 4.0]),
                sheet([a, d, c], [6.0, 4.0, 6.0]),
                sheet([c, d, f], [5.0, 3.0, 4.5]),
                sheet([c, f, e], [5.0, 4.5, 6.0]),
                sheet([d, f, g], [3.5, 4.5, 5.0]),
                sheet([d, g, h], [3.5, 5.0, 4.0]),
                // The thick rim round the angle.
                bar(a, c, [6.0, 6.0], [7.0, 6.0]),
                bar(c, e, [7.0, 6.0], [8.0, 7.0]),
                bar(e, f, [8.0, 7.0], [6.5, 6.0]),
                bar(f, g, [6.5, 6.0], [6.0, 6.0]),
                bar([54.0, 204.0, 353.0], [84.0, 207.0, 351.0], [6.0, 7.0], [6.0, 7.0]),
                sheet([h, [63.0, 160.0, 312.0], [64.0, 236.0, 322.0]], [4.0, 4.0, 3.0]),
            ]);
        }
        self.add(bone::HEAD, Hard::Bone, 9.0, parts);

        // Six tall teeth in a row above and below, three in front.
        for x in [-1.0f32, 1.0] {
            for i in 0..6 {
                let t = (i as f32 + 0.5) / 6.0;
                let s = 124.0 + 134.0 * t;
                let bite = 58.0 + 48.0 * t;
                let long = [13.5, 11.0, 11.0, 10.5, 10.5, 13.0][i];
                let w = 32.0 + 9.0 * t;
                self.add(bone::HEAD, Hard::Tooth, 1.5, vec![strut([w * x, bite + 24.0, s - 6.0], [w * x, bite + 1.0, s], Vec3::X, [9.0, long], [9.5, long])]);
                self.add(bone::HEAD, Hard::Tooth, 1.5, vec![strut([(w - 4.0) * x, bite - 1.0, s], [(w - 3.0) * x, bite - 22.0, s + 7.0], Vec3::X, [7.0, long], [7.0, long])]);
            }
            for (w, s) in [(5.5, 3.0), (16.0, 5.5), (24.5, 11.0)] {
                self.add(bone::HEAD, Hard::Tooth, 1.0, vec![strut([w * x, 38.0, s + 11.0], [w * x * 0.98, 18.0, s], Vec3::X, [5.6, 4.6], [6.0, 3.6])]);
                self.add(bone::HEAD, Hard::Tooth, 1.0, vec![strut([w * x * 0.98, 16.5, s], [w * x * 0.95, 15.0, s + 20.0], Vec3::X, [5.6, 3.4], [4.6, 4.6])]);
            }
        }
        if std::env::var_os("SAY").is_some() {
            let deep = |w: f32, h: f32, s: f32| -1e3 * self.plan.outside(q(w, h, s));
            println!("skull turned {turn:.2}: {:.0} mm long; under the skin: nose {:.0}, forehead {:.0}, crest {:.0}, cheek {:.0}, angle {:.0}, chin {:.0}", 459.0 * k * 1e3, deep(0.0, 195.0, 145.0), deep(0.0, 250.0, 280.0), deep(0.0, 292.0, 420.0), deep(78.0, 150.0, 225.0), deep(60.0, 28.0, 374.0), deep(0.0, 12.0, 40.0));
        }
    }
}

impl Plan {
    /// Every bone of the head, trunk and legs of a hoofed animal at rest.
    pub(crate) fn hoofed_bones(&self) -> Vec<Piece> {
        let hollow = self.hollow();
        // Of the horse whose bones are measured, 1.24 m at the hip.
        let mm = self.hip / 1.24 * 1e-3;
        let m = Maker { plan: self, hollow, mm, all: RefCell::default() };
        m.trunk();
        m.hips();
        m.neck();
        m.skull();
        for (i, leg) in self.legs.into_iter().enumerate() {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            if leg.front {
                m.fore(leg, s);
            } else {
                m.hind(leg, s);
            }
        }
        m.all.into_inner()
    }
}
