// SPDX-License-Identifier: MPL-2.0
//! What everything here is handed over as: shapes, where they stand, and the bones that move them.
//!
//! Axes: `x` left, `y` up, `z` forward, metres. For rolling stock `y = 0` is the top of the rail.

use crate::look::Finish;
use bevy_math::{Affine3A, Mat3A, Quat, Vec2, Vec3, Vec3A};
pub use foreplay_crumple::shape::{Curve, Mesh, ease};
use std::f32::consts::TAU;

/// One shape, in its own space, with its middle at the origin.
#[derive(Clone, Debug)]
pub struct Shape {
    pub name: String,
    pub mesh: Mesh,
    pub finish: Finish,
    /// Half the size of its box.
    pub half: Vec3,
}

/// A shape put in place.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub shape: u32,
    /// From the shape to its bone.
    pub at: Affine3A,
    /// Index into [`Model::bones`]; 0 is the body.
    pub bone: u16,
    /// Different for every piece, so that no two boards match.
    pub seed: u32,
}

/// Where a door leads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// Out at the left or right side.
    Side(bool),
    /// Through the front or the back end, to the next car.
    End(bool),
    /// From room to room.
    Room,
}

/// A door that turns on its hinges or slides. Its bone rests with the door shut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Door {
    pub bone: u16,
    pub way: Way,
    /// The shut leaf from above, `(x, z)`.
    pub lo: Vec2,
    pub hi: Vec2,
    pub hinge: Vec3,
    /// Turn about the hinge when fully open, radians; 0 for a sliding door.
    pub turn: f32,
    /// The leaf may swing to either side, away from whoever comes.
    pub both_ways: bool,
    /// How far a sliding door runs.
    pub slide: Vec3,
}

impl Door {
    /// The bone when the door is this far open: 0 shut, 1 open, less than 0 the other way round.
    #[must_use]
    pub fn moved(&self, open: f32) -> Affine3A {
        Affine3A::from_translation(self.hinge + self.slide * open.abs()) * Affine3A::from_rotation_y(self.turn * open) * Affine3A::from_translation(-self.hinge)
    }
}

/// Shapes, placements and bones. [`Model::at`] and [`Model::bone`] apply
/// to whatever is put in next.
#[derive(Clone, Debug)]
pub struct Model {
    pub shapes: Vec<Shape>,
    pub placed: Vec<Placed>,
    pub bones: Vec<String>,
    pub doors: Vec<Door>,
    pub at: Affine3A,
    pub bone: u16,
}

impl Default for Model {
    fn default() -> Self {
        Self { shapes: vec![], placed: vec![], bones: vec!["body".into()], doors: vec![], at: Affine3A::IDENTITY, bone: 0 }
    }
}

pub(crate) fn mix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^ (h >> 16)
}

/// The `k`th random number of `seed`, 0..1.
#[must_use]
pub fn chance(seed: u32, k: u32) -> f32 {
    (mix(seed ^ mix(k.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995)) >> 8) as f32 / 16_777_216.0
}

/// Shorthand for a point.
#[must_use]
pub const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// A move without a turn.
#[must_use]
pub fn shift(x: f32, y: f32, z: f32) -> Affine3A {
    Affine3A::from_translation(v(x, y, z))
}

/// A turn about the vertical, then a move.
#[must_use]
pub fn stand(p: Vec3, yaw: f32) -> Affine3A {
    Affine3A::from_rotation_translation(Quat::from_rotation_y(yaw), p)
}

impl Model {
    /// Adds a shape and says which it is. Its mesh is moved so that its middle is the origin;
    /// the move comes back too.
    pub fn shape(&mut self, name: &str, mesh: Mesh, finish: Finish) -> (u32, Vec3) {
        let (lo, hi) = mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), p| (l.min(*p), h.max(*p)));
        let (mid, half) = if mesh.points.is_empty() { (Vec3::ZERO, Vec3::ZERO) } else { ((lo + hi) * 0.5, (hi - lo) * 0.5) };
        self.shapes.push(Shape { name: name.into(), mesh: mesh.moved(-mid), finish, half });
        (self.shapes.len() as u32 - 1, mid)
    }

    fn drop_in(&mut self, shape: u32, at: Affine3A) {
        let n = self.placed.len() as u32;
        self.placed.push(Placed { shape, at: self.at * at, bone: self.bone, seed: mix(n.wrapping_mul(0x9e37_79b9) ^ 0x1234_5677) });
    }

    /// A shape used once, where its mesh already stands.
    pub fn put(&mut self, name: &str, mesh: Mesh, finish: Finish) {
        let (s, mid) = self.shape(name, mesh, finish);
        self.drop_in(s, Affine3A::from_translation(mid));
    }

    /// The same shape in many places; each place moves the mesh as it was drawn.
    pub fn many(&mut self, name: &str, mesh: Mesh, finish: Finish, places: impl IntoIterator<Item = Affine3A>) {
        let (s, mid) = self.shape(name, mesh, finish);
        for p in places {
            self.drop_in(s, p * Affine3A::from_translation(mid));
        }
    }

    /// As drawn, and mirrored to the other side.
    pub fn pair(&mut self, name: &str, mesh: Mesh, finish: Finish) {
        let other = mesh.mirrored();
        self.put(&format!("{name} left"), mesh, finish);
        self.put(&format!("{name} right"), other, finish);
    }

    /// A new bone; what is put in next hangs on it.
    pub fn new_bone(&mut self, name: &str) -> u16 {
        self.bones.push(name.into());
        self.bone = self.bones.len() as u16 - 1;
        self.bone
    }

    /// Everything `draw` puts in goes through one more frame.
    pub fn within(&mut self, at: Affine3A, draw: impl FnOnce(&mut Self)) {
        let old = self.at;
        self.at = old * at;
        draw(self);
        self.at = old;
    }

    /// Hangs a door in the current frame: `leaf` is its box when shut, `hinge` a point on the axis
    /// it turns about by `turn`.
    pub fn hang(&mut self, way: Way, leaf: [Vec3; 2], hinge: Vec3, turn: f32, both_ways: bool, draw: impl FnOnce(&mut Self)) {
        let was = self.bone;
        let bone = self.new_bone(&format!("door {}", self.doors.len()));
        draw(self);
        self.bone = was;
        let (a, b) = (self.at.transform_point3(leaf[0]), self.at.transform_point3(leaf[1]));
        let flat = |p: Vec3| Vec2::new(p.x, p.z);
        self.doors.push(Door { bone, way, lo: flat(a.min(b)), hi: flat(a.max(b)), hinge: self.at.transform_point3(hinge), turn, both_ways, slide: Vec3::ZERO });
    }

    /// Another model, standing at `at` on the current bone. Its bones come along, their names
    /// behind `prefix`; its body joins the current bone.
    pub fn append(&mut self, other: &Self, prefix: &str, at: Affine3A) {
        let (shapes, bones) = (self.shapes.len() as u32, self.bones.len() as u16 - 1);
        self.shapes.extend_from_slice(&other.shapes);
        self.doors.extend(other.doors.iter().map(|d| Door { bone: d.bone + bones, ..*d }));
        self.bones.extend(other.bones[1..].iter().map(|b| format!("{prefix}{b}")));
        for p in &other.placed {
            let bone = if p.bone == 0 { self.bone } else { p.bone + bones };
            let at = if p.bone == 0 { self.at * at * p.at } else { p.at };
            let n = self.placed.len() as u32;
            self.placed.push(Placed { shape: p.shape + shapes, at, bone, seed: mix(p.seed ^ n) });
        }
    }

    /// The same boneless model in many places; its shapes are kept once.
    pub fn copies(&mut self, other: &Self, places: impl IntoIterator<Item = Affine3A>) {
        let shapes = self.shapes.len() as u32;
        self.shapes.extend_from_slice(&other.shapes);
        for at in places {
            for p in &other.placed {
                self.drop_in(p.shape + shapes, at * p.at);
            }
        }
    }

    /// Which bone has this name.
    /// How far to the left the round parts of a bone lie, from its own middle.
    #[must_use]
    pub fn rod_of(&self, bone: u16) -> f32 {
        self.placed.iter().filter(|p| p.bone == bone).max_by(|a, b| {
            let long = |p: &Placed| self.shapes[p.shape as usize].half.z;
            long(a).total_cmp(&long(b))
        }).map_or(0.0, |p| p.at.translation.x)
    }

    #[must_use]
    pub fn bone_of(&self, name: &str) -> Option<u16> {
        self.bones.iter().position(|b| b == name).map(|i| i as u16)
    }

    #[must_use]
    pub fn triangles(&self) -> usize {
        self.placed.iter().map(|p| self.shapes[p.shape as usize].mesh.tris.len()).sum()
    }

    /// Shapes that have points nowhere, or are closed but inside out.
    #[must_use]
    pub fn faults(&self) -> Vec<String> {
        self.shapes.iter().filter_map(|s| {
            let m = &s.mesh;
            if m.points.iter().any(|p| !p.is_finite()) {
                return Some(format!("{}: points nowhere", s.name));
            }
            let v: f32 = m.tris.iter().map(|t| { let p = t.map(|i| m.points[i as usize]); p[0].dot(p[1].cross(p[2])) / 6.0 }).sum();
            (v < 0.0 && m.clone().weld(1e-5).edges().is_empty()).then(|| format!("{}: inside out", s.name))
        }).collect()
    }

    /// Lowest and highest corner with every bone at rest, optionally of the parts whose name
    /// starts with `of`.
    #[must_use]
    pub fn bounds(&self, of: &str) -> (Vec3, Vec3) {
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for p in &self.placed {
            let s = &self.shapes[p.shape as usize];
            if s.name.starts_with(of) {
                let m = p.at.matrix3;
                let r = m.x_axis.abs() * s.half.x + m.y_axis.abs() * s.half.y + m.z_axis.abs() * s.half.z;
                let c = p.at.translation;
                (lo, hi) = (lo.min((c - r).into()), hi.max((c + r).into()));
            }
        }
        (lo, hi)
    }
}

// ---- the workshop: plain shapes that everything is made with ----

/// Box between two corners with rounded edges.
#[must_use]
pub fn boxed(lo: Vec3, hi: Vec3, r: f32) -> Mesh {
    let half = ((hi - lo) * 0.5).abs();
    if r <= 0.0 {
        return slab(half).moved((lo + hi) * 0.5);
    }
    soft(half, r).moved((lo + hi) * 0.5)
}

/// Sharp box.
fn slab(h: Vec3) -> Mesh {
    let mut m = Mesh::default();
    for (a, u, w) in [(Vec3::X, Vec3::Y, Vec3::Z), (Vec3::Y, Vec3::Z, Vec3::X), (Vec3::Z, Vec3::X, Vec3::Y)] {
        for s in [1.0f32, -1.0] {
            let b = m.points.len() as u32;
            m.points.extend([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(p, q)| (a * s + u * p * s + w * q) * h));
            m.tris.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]]);
        }
    }
    m
}

/// Box with a chamfer rounded in two steps: far fewer triangles than [`Mesh::block`].
fn soft(half: Vec3, r: f32) -> Mesh {
    let r = r.min(half.min_element() * 0.98);
    let core = half - Vec3::splat(r);
    let line = |h: f32| [-h, -h + r * 0.293, -h + r, h - r, h - r * 0.293, h];
    let mut m = Mesh::default();
    for (a, u, w) in [(Vec3::X, Vec3::Y, Vec3::Z), (Vec3::Y, Vec3::Z, Vec3::X), (Vec3::Z, Vec3::X, Vec3::Y)] {
        let (lu, lw) = (line(half.dot(u)), line(half.dot(w)));
        for s in [1.0f32, -1.0] {
            let b = m.points.len() as u32;
            for p in lu {
                for q in lw {
                    let p = u * p + w * q + a * (half.dot(a) * s);
                    let c = p.clamp(-core, core);
                    m.points.push(c + (p - c).normalize_or_zero() * r);
                }
            }
            for i in 0..5 {
                for j in 0..5 {
                    // a corner is made three times, once per side; the middle of a side once
                    let k = b + i * 6 + j;
                    let q = if s > 0.0 { [k, k + 6, k + 7, k + 1] } else { [k, k + 1, k + 7, k + 6] };
                    m.tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
                }
            }
        }
    }
    m.weld(1e-6)
}

/// A turned part: axis from `from` along `dir`, profile as (along, radius).
#[must_use]
pub fn turned(from: Vec3, dir: Vec3, profile: &[[f32; 2]], n: usize) -> Mesh {
    let p: Vec<Vec2> = profile.iter().map(|p| Vec2::new(p[0], p[1].max(0.0))).collect();
    Mesh::lathe(&p, n).turned(Quat::from_rotation_arc(Vec3::X, dir.normalize())).moved(from)
}

/// A turned part whose profile is a smooth curve through the given points.
#[must_use]
pub fn turned_smooth(from: Vec3, dir: Vec3, keys: &[[f32; 2]], steps: usize, n: usize) -> Mesh {
    let c = Curve::new(keys);
    let p: Vec<[f32; 2]> = (0..=steps).map(|i| c.at(c.len() * i as f32 / steps as f32)).collect();
    turned(from, dir, &p, n)
}

/// Round bar between two points.
#[must_use]
pub fn rod(a: Vec3, b: Vec3, r: f32) -> Mesh {
    Mesh::tube(&[a, b], r, 14)
}

/// Pipe through points, bends rounded.
#[must_use]
pub fn pipe(points: &[Vec3], bend: f32, r: f32) -> Mesh {
    let mut line = vec![points[0]];
    for w in points.windows(3) {
        let (a, b) = (w[0] - w[1], w[2] - w[1]);
        let k = bend.min(a.length() * 0.49).min(b.length() * 0.49);
        let (p, q) = (w[1] + a.normalize_or_zero() * k, w[1] + b.normalize_or_zero() * k);
        for i in 0..=8 {
            let t = i as f32 / 8.0;
            line.push(p.lerp(w[1], t).lerp(w[1].lerp(q, t), t));
        }
    }
    line.push(points[points.len() - 1]);
    line.dedup_by(|a, b| a.distance(*b) < 1e-4);
    Mesh::tube(&line, r, 12).weld(1e-6)
}

/// Rounds the corners of a closed outline.
#[must_use]
pub fn filleted(outline: &[Vec2], r: f32) -> Vec<Vec2> {
    let n = outline.len();
    let mut out = vec![];
    for i in 0..n {
        let (a, b, c) = (outline[(i + n - 1) % n], outline[i], outline[(i + 1) % n]);
        let k = r.min(a.distance(b) * 0.48).min(c.distance(b) * 0.48);
        let (p, q) = (b + (a - b).normalize_or_zero() * k, b + (c - b).normalize_or_zero() * k);
        for j in 0..=5 {
            let t = j as f32 / 5.0;
            out.push(p.lerp(b, t).lerp(b.lerp(q, t), t));
        }
    }
    out
}

fn area2(p: &[Vec2]) -> f32 {
    (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum()
}

/// Cuts a simple outline into triangles by clipping its ears.
fn ears(p: &[Vec2]) -> Vec<[u32; 3]> {
    let mut left: Vec<u32> = (0..p.len() as u32).collect();
    if area2(p) < 0.0 {
        left.reverse();
    }
    let mut out = vec![];
    let mut stuck = 0;
    let mut i = 0;
    while left.len() > 3 && stuck < left.len() * 2 {
        let n = left.len();
        let (a, b, c) = (left[(i + n - 1) % n], left[i % n], left[(i + 1) % n]);
        let (pa, pb, pc) = (p[a as usize], p[b as usize], p[c as usize]);
        let turn = (pb - pa).perp_dot(pc - pb);
        let free = turn > 1e-12
            && !left.iter().any(|&k| {
                let q = p[k as usize];
                k != a && k != b && k != c && q != pa && q != pb && q != pc
                    && (pb - pa).perp_dot(q - pa) >= 0.0
                    && (pc - pb).perp_dot(q - pb) >= 0.0
                    && (pa - pc).perp_dot(q - pc) >= 0.0
            });
        if free || (turn.abs() <= 1e-12 && stuck > n) {
            if free {
                out.push([a, b, c]);
            }
            left.remove(i % n);
            stuck = 0;
            i = if i % n == 0 { 0 } else { i % n - 1 };
        } else {
            i = (i + 1) % n;
            stuck += 1;
        }
    }
    if left.len() == 3 {
        out.push([left[0], left[1], left[2]]);
    }
    out
}

/// Plate cut to an outline in the `(z, y)` plane (seen from the left side, forward to the
/// viewer's left), from `x0` to `x1`, with holes and a small chamfer of `edge`.
#[must_use]
pub fn plate_x(outline: &[Vec2], holes: &[Vec<Vec2>], x0: f32, x1: f32, edge: f32) -> Mesh {
    plate(outline, holes, x1 - x0, edge).map(|p| v(x0 + p.z, p.y, p.x)).flipped()
}

/// Plate cut to an outline in the `(x, y)` plane from `z = 0` to `z = t`.
#[must_use]
pub fn plate(outline: &[Vec2], holes: &[Vec<Vec2>], t: f32, edge: f32) -> Mesh {
    let mut rim: Vec<Vec2> = outline.to_vec();
    rim.dedup_by(|a, b| a.distance(*b) < 1e-5);
    if rim.len() > 2 && rim[0].distance(rim[rim.len() - 1]) < 1e-5 {
        rim.pop();
    }
    if area2(&rim) < 0.0 {
        rim.reverse();
    }
    let holes: Vec<Vec<Vec2>> = holes.iter().map(|h| {
        let mut h = h.clone();
        h.dedup_by(|a, b| a.distance(*b) < 1e-5);
        if h[0].distance(h[h.len() - 1]) < 1e-5 {
            h.pop();
        }
        if area2(&h) > 0.0 {
            h.reverse();
        }
        h
    }).collect();
    let inset = |p: &[Vec2]| -> Vec<Vec2> {
        let n = p.len();
        (0..n).map(|i| {
            let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
            let (d, e) = ((b - a).normalize_or_zero(), (c - b).normalize_or_zero());
            let m = (d.perp() + e.perp()).normalize_or(d.perp());
            b + m * (edge / m.dot(d.perp()).max(0.4))
        }).collect()
    };
    // bridge the holes into one outline
    let (face_rim, face_holes) = if edge > 0.0 { (inset(&rim), holes.iter().map(|h| inset(h)).collect::<Vec<_>>()) } else { (rim.clone(), holes.clone()) };
    let mut one = face_rim;
    let mut order: Vec<&Vec<Vec2>> = face_holes.iter().collect();
    let right = |h: &[Vec2]| h.iter().map(|p| p.x).fold(f32::MIN, f32::max);
    order.sort_by(|a, b| right(b).total_cmp(&right(a)));
    for h in order {
        let s = (0..h.len()).max_by(|&i, &j| h[i].x.total_cmp(&h[j].x)).unwrap_or(0);
        let hp = h[s];
        // nearest corner of the outline that can be seen from the hole
        let cross = |a: Vec2, b: Vec2, c: Vec2, d: Vec2| {
            let o = |p: Vec2, q: Vec2, r: Vec2| (q - p).perp_dot(r - p);
            o(a, b, c) * o(a, b, d) < 0.0 && o(c, d, a) * o(c, d, b) < 0.0
        };
        let seen = |i: usize| (0..one.len()).all(|k| !cross(hp, one[i], one[k], one[(k + 1) % one.len()]))
            && face_holes.iter().all(|g| (0..g.len()).all(|k| !cross(hp, one[i], g[k], g[(k + 1) % g.len()])));
        let inside = |i: usize| {
            let n = one.len();
            let (a, b, c) = (one[(i + n - 1) % n], one[i], one[(i + 1) % n]);
            let d = hp - b;
            let (l, r) = ((b - a).perp_dot(d) > 0.0, (c - b).perp_dot(d) > 0.0);
            if (b - a).perp_dot(c - b) >= 0.0 { l && r } else { l || r }
        };
        let best = (0..one.len()).filter(|&i| inside(i) && seen(i)).min_by(|&i, &j| one[i].distance_squared(hp).total_cmp(&one[j].distance_squared(hp)))
            .unwrap_or(0);
        let mut next = one[..=best].to_vec();
        next.extend((0..=h.len()).map(|k| h[(s + k) % h.len()]));
        next.extend_from_slice(&one[best..]);
        one = next;
    }
    let tris = ears(&one);
    let mut m = Mesh::default();
    let n = one.len() as u32;
    m.points.extend(one.iter().map(|p| p.extend(t)));
    m.points.extend(one.iter().map(|p| p.extend(0.0)));
    for f in tris {
        m.tris.push(f);
        m.tris.push([f[0] + n, f[2] + n, f[1] + n]);
    }
    let mut skirt = |p: &[Vec2]| {
        let q = if edge > 0.0 { inset(p) } else { p.to_vec() };
        let c = p.len() as u32;
        let rows: Vec<(&[Vec2], f32)> = if edge > 0.0 { vec![(&q, 0.0), (p, edge), (p, t - edge), (&q, t)] } else { vec![(p, 0.0), (p, t)] };
        let b = m.points.len() as u32;
        for (r, z) in &rows {
            m.points.extend(r.iter().map(|p| p.extend(*z)));
        }
        for r in 0..rows.len() as u32 - 1 {
            for i in 0..c {
                let j = (i + 1) % c;
                let (a, d) = (b + r * c, b + (r + 1) * c);
                m.tris.extend([[a + i, a + j, d + j], [a + i, d + j, d + i]]);
            }
        }
    };
    skirt(&rim);
    for h in &holes {
        skirt(h);
    }
    m.weld(1e-6)
}

/// Points of an ellipse, anticlockwise.
#[must_use]
pub fn oval(mid: Vec2, a: f32, b: f32, n: usize) -> Vec<Vec2> {
    (0..n).map(|i| mid + Vec2::from_angle(i as f32 / n as f32 * TAU) * Vec2::new(a, b)).collect()
}

/// Rectangle with corners of radius `r`, anticlockwise.
#[must_use]
pub fn rect(lo: Vec2, hi: Vec2, r: f32) -> Vec<Vec2> {
    let c = [lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)];
    if r <= 0.0 { c.to_vec() } else { filleted(&c, r) }
}

/// Outline of a bar with round eyes at its ends, in the plane of `a` and `b`.
#[must_use]
pub fn link(a: Vec2, ra: f32, b: Vec2, rb: f32, neck: f32) -> Vec<Vec2> {
    let d = (b - a).normalize_or(Vec2::X);
    let n = d.perp();
    let (ta, tb) = ((neck / ra).clamp(-1.0, 1.0).asin(), (neck / rb).clamp(-1.0, 1.0).asin());
    let arc = |c: Vec2, r: f32, from: f32, to: f32| (0..=20).map(move |i| {
        let t = from + (to - from) * i as f32 / 20.0;
        c + (d * t.cos() + n * t.sin()) * r
    });
    let pi = TAU / 2.0;
    arc(b, rb, -(pi - tb), pi - tb).chain(arc(a, ra, ta, TAU - ta)).collect()
}

/// A swept moulding with a closed `(side, up)` section.
#[must_use]
pub fn moulding(line: &[Vec3], section: &[Vec2], up: Vec3) -> Mesh {
    Mesh::sweep(line, section, true, false, |_| up, |_| 1.0)
}

/// A square bolt head or nut with six sides, standing on `from`.
#[must_use]
pub fn hex(from: Vec3, dir: Vec3, across: f32, high: f32) -> Mesh {
    let r = across * 0.577;
    turned(from, dir, &[[0.0, 0.0], [0.0, r], [high * 0.86, r], [high, r * 0.86], [high, 0.0]], 6)
}

/// Head of a rivet, standing on the origin along `+x`.
#[must_use]
pub fn rivet(r: f32) -> Mesh {
    turned(Vec3::ZERO, Vec3::X, &[[-r * 0.1, r], [r * 0.25, r * 0.93], [r * 0.52, r * 0.7], [r * 0.7, r * 0.36], [r * 0.76, 0.0]], 10)
}

/// Turns `+x` to `dir` and moves to `p`: how a rivet or bolt goes on.
#[must_use]
pub fn onto(p: Vec3, dir: Vec3) -> Affine3A {
    Affine3A::from_rotation_translation(Quat::from_rotation_arc(Vec3::X, dir.normalize()), p)
}

/// Evenly spaced points between two, ends included.
pub fn along(a: Vec3, b: Vec3, pitch: f32) -> impl Iterator<Item = Vec3> {
    let n = (a.distance(b) / pitch).round().max(1.0) as usize;
    (0..=n).map(move |i| a.lerp(b, i as f32 / n as f32))
}

/// Frame whose `+z` is `ahead`, with `up` as near as can be.
#[must_use]
pub fn facing(p: Vec3, ahead: Vec3, up: Vec3) -> Affine3A {
    let z = ahead.normalize_or(Vec3::Z);
    let x = up.cross(z).normalize_or(Vec3::X);
    Affine3A { matrix3: Mat3A::from_cols(x.into(), z.cross(x).into(), z.into()), translation: Vec3A::from(p) }
}

/// Corner normals, smooth across creases flatter than `crease` degrees.
#[must_use]
pub fn corner_normals(m: &Mesh, crease: f32) -> Vec<[Vec3; 3]> {
    let limit = crease.to_radians().cos();
    let n_pts = m.points.len();
    let mut face = Vec::with_capacity(m.tris.len());
    let mut face_unit = Vec::with_capacity(m.tris.len());
    let mut counts = vec![0u32; n_pts];
    for t in &m.tris {
        let p0 = m.points[t[0] as usize];
        let f = (m.points[t[1] as usize] - p0).cross(m.points[t[2] as usize] - p0);
        face.push(f);
        face_unit.push(f.normalize_or_zero());
        counts[t[0] as usize] += 1;
        counts[t[1] as usize] += 1;
        counts[t[2] as usize] += 1;
    }
    // Flat 2-pass CSR adjacency: 2 allocations total instead of one Vec per vertex.
    let mut offsets = Vec::with_capacity(n_pts + 1);
    let mut total = 0u32;
    offsets.push(0);
    for &c in &counts {
        total += c;
        offsets.push(total);
    }
    let mut cursor = offsets[..n_pts].to_vec();
    let mut adj = vec![0u32; total as usize];
    for (k, t) in m.tris.iter().enumerate() {
        let ku = k as u32;
        for &i in t {
            let slot = &mut cursor[i as usize];
            adj[*slot as usize] = ku;
            *slot += 1;
        }
    }
    m.tris
        .iter()
        .enumerate()
        .map(|(k, t)| {
            let own = face[k].normalize_or(Vec3::Y);
            t.map(|i| {
                let start = offsets[i as usize] as usize;
                let end = offsets[i as usize + 1] as usize;
                let mut sum = Vec3::ZERO;
                for &j in &adj[start..end] {
                    if face_unit[j as usize].dot(own) >= limit {
                        sum += face[j as usize];
                    }
                }
                sum.normalize_or(own)
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(m: &Mesh) -> f32 {
        m.tris.iter().map(|t| {
            let p = t.map(|i| m.points[i as usize]);
            p[0].dot(p[1].cross(p[2])) / 6.0
        }).sum()
    }

    #[test]
    fn plates_with_holes_are_closed_and_weigh_right() {
        let holes = vec![oval(Vec2::new(0.3, 0.2), 0.1, 0.1, 40), rect(Vec2::new(-0.4, -0.2), Vec2::new(-0.1, 0.1), 0.0)];
        let m = plate(&rect(Vec2::new(-0.5, -0.3), Vec2::new(0.5, 0.4), 0.0), &holes, 0.02, 0.0);
        assert!(m.edges().is_empty(), "{} open edges", m.edges().len());
        let want = (0.7 - 0.0314 - 0.09) * 0.02;
        assert!((volume(&m) - want).abs() < want * 0.01, "{} {want}", volume(&m));
        let m = plate(&rect(Vec2::new(-0.5, -0.3), Vec2::new(0.5, 0.4), 0.05), &holes, 0.02, 0.002);
        assert!(m.edges().is_empty());
        assert!(volume(&m) > 0.0);
    }

    #[test]
    fn boxes_and_links_face_outward() {
        assert!((volume(&boxed(Vec3::ZERO, v(1.0, 2.0, 3.0), 0.0)) - 6.0).abs() < 1e-4);
        let s = volume(&boxed(Vec3::ZERO, v(1.0, 2.0, 3.0), 0.02));
        assert!(s > 5.95 && s < 6.0, "{s}");
        let l = plate(&link(Vec2::ZERO, 0.1, Vec2::new(1.0, 0.0), 0.08, 0.04), &[], 0.05, 0.0);
        assert!(volume(&l) > 0.004 && volume(&l) < 0.008, "{}", volume(&l));
        assert!(volume(&rod(Vec3::ZERO, Vec3::Y, 0.1)) > 0.0);
        assert!(volume(&turned(Vec3::ZERO, Vec3::Y, &[[0.0, 0.0], [0.0, 0.5], [1.0, 0.5], [1.0, 0.0]], 40)) > 0.7);
    }

    #[test]
    fn corner_normals_csr_handles_sharp_creases_and_isolated_points() {
        let mut b = boxed(Vec3::ZERO, Vec3::ONE, 0.0);
        b.points.push(v(9.0, 9.0, 9.0)); // isolated vertex
        let ns = corner_normals(&b, 40.0);
        assert_eq!(ns.len(), b.tris.len());
        for (t, corners) in b.tris.iter().zip(&ns) {
            let p = t.map(|i| b.points[i as usize]);
            let f = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
            for n in corners {
                assert!(n.distance(f) < 1e-4, "{n} vs {f}");
            }
        }
    }
}
