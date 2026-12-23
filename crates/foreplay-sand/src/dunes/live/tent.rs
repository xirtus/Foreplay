// SPDX-License-Identifier: MPL-2.0
//! A black goat-hair tent that a storm can take apart: woven cloth on poles, held by ropes to stakes.
//!
//! Cloth, poles and ropes are points and the lengths between them. Wind presses on every piece of
//! cloth. A rope that is pulled too hard draws its stake or snaps; then the next ones carry more, the
//! poles fall, the seams between the woven strips tear, and what is left flies.

use super::super::render::{ThingVertex, Things, kind};
use bevy_math::Vec3;

/// Mass of woven goat hair, kg/m2.
const CLOTH: f32 = 1.4;
const AIR: f32 = 1.2;
/// How fast a felt pull follows the real one, each small step: a jerk of 30 ms counts.
const PULLS: f32 = 0.14;
/// The least pull that draws a stake out of sand, newtons.
const STAKE: f32 = 900.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Threads: they hold against pulling, hardly against pushing.
    Thread,
    /// Between two woven strips: tears sooner.
    Seam,
    /// Over a corner, against folding flat.
    Fold,
    Rope,
    Pole,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    a: u32,
    b: u32,
    long: f32,
    kind: Kind,
    whole: bool,
    /// What pulls on it, newtons; pushing is below zero.
    pull: f32,
    /// A pole or a rope that no longer holds the cloth: its upper end is a point of its own.
    loose: bool,
}

#[derive(Clone, Debug)]
pub struct Tent {
    pub points: Vec<Vec3>,
    was: Vec<Vec3>,
    normals: Vec<Vec3>,
    uv: Vec<[f32; 2]>,
    /// One over the mass of each point.
    light: Vec<f32>,
    /// Points held fast in the ground: stakes, and the feet of poles.
    fast: Vec<bool>,
    links: Vec<Link>,
    /// Each with the links along two of its sides.
    triangles: Vec<([u32; 3], [u32; 3])>,
    cloth: usize,
    /// Pattern of the weave, and a number of its own.
    look: f32,
    seed: f32,
    /// How much of it still holds, 1 whole.
    pub holds: f32,
    /// It lies still: nothing to work out.
    calm: f32,
    left: f32,
    time: f32,
    /// How far sand has closed over it, 0 to 1.
    under: f32,
    /// Done setting it up: from here on it can break.
    pitched: bool,
}

fn chance(seed: u32, k: u32) -> f32 {
    let mut v = seed.wrapping_mul(0x9e37_79b9) ^ k.wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 15)).wrapping_mul(0x2c1b_3c6d);
    v = (v ^ (v >> 12)).wrapping_mul(0x297a_2d39);
    (v ^ (v >> 15)) as f32 / u32::MAX as f32
}

impl Tent {
    /// Pitched at (`x`, `z`), open towards `facing`, `long` by `deep` metres; `ground` gives heights.
    pub fn pitch(at: [f32; 2], facing: f32, long: f32, deep: f32, seed: u32, ground: &impl Fn([f32; 2]) -> f32) -> Self {
        let (nu, nv) = ((long / 0.42) as usize + 1, (deep / 0.42) as usize + 1);
        let c = |k: u32| chance(seed, k);
        let (s0, c0) = facing.sin_cos();
        let world = |u: f32, v: f32| [at[0] + c0 * v - s0 * u, at[1] + s0 * v + c0 * u];
        // three rows of poles: low at the back, the middle row high, the open front in between
        let bays = (long / 3.0).round().max(2.0) as usize;
        let row = |k: usize| k * (nu - 1) / bays;
        let mid = (nv - 1) * 11 / 20;
        let tall = |i: usize, j: usize| -> f32 {
            let v = j as f32 / (nv - 1) as f32;
            let m = mid as f32 / (nv - 1) as f32;
            let end = (i as f32 / (nu - 1) as f32 * 2.0 - 1.0).abs().powi(4);
            let line = if v < m { 0.85 + (2.25 - 0.85) * v / m } else { 2.25 + (1.75 - 2.25) * (v - m) / (1.0 - m) };
            line - 0.65 * end * (v / m).min(1.0)
        };
        let mut t = Self { points: Vec::new(), was: Vec::new(), normals: Vec::new(), uv: Vec::new(), light: Vec::new(), fast: Vec::new(), links: Vec::new(), triangles: Vec::new(), cloth: nu * nv, look: if c(1) > 0.5 { 3.0 } else { 4.0 }, seed: c(2), holds: 1.0, calm: 0.0, left: 0.0, time: 0.0, under: 0.0, pitched: false };
        let cell = [long / (nu - 1) as f32, deep / (nv - 1) as f32];
        for j in 0..nv {
            for i in 0..nu {
                let (u, v) = (i as f32 * cell[0] - 0.5 * long, j as f32 * cell[1] - 0.5 * deep);
                let p = world(u * 0.965, v * 0.95);
                t.add(Vec3::new(p[0], ground(p) + tall(i, j), p[1]), [i as f32 * cell[0], j as f32 * cell[1]], CLOTH * cell[0] * cell[1], false);
            }
        }
        let id = |i: usize, j: usize| j * nu + i;
        // threads both ways, corners, and the square's two halves
        let mut right = vec![0u32; nu * nv];
        let mut down = vec![0u32; nu * nv];
        for j in 0..nv {
            for i in 0..nu {
                if i + 1 < nu {
                    right[id(i, j)] = t.link(id(i, j), id(i + 1, j), cell[0], Kind::Thread);
                }
                if j + 1 < nv {
                    // strips 0.84 m wide are sewn together side by side
                    down[id(i, j)] = t.link(id(i, j), id(i, j + 1), cell[1], if j % 2 == 1 { Kind::Seam } else { Kind::Thread });
                }
                if i + 2 < nu {
                    t.link(id(i, j), id(i + 2, j), 2.0 * cell[0], Kind::Fold);
                }
                if j + 2 < nv {
                    t.link(id(i, j), id(i, j + 2), 2.0 * cell[1], Kind::Fold);
                }
            }
        }
        for j in 0..nv - 1 {
            for i in 0..nu - 1 {
                let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1));
                let slant = cell[0].hypot(cell[1]);
                let over = t.link(b, c, slant, Kind::Thread);
                t.link(a, d, slant, Kind::Thread);
                t.triangles.push(([a as u32, c as u32, b as u32], [right[a], down[a], over]));
                t.triangles.push(([b as u32, c as u32, d as u32], [over, down[b], right[c]]));
            }
        }
        for k in 0..=bays {
            for j in [0, mid, nv - 1] {
                let i = row(k);
                // a pole stands under the cloth, a little out of line
                let top = t.points[id(i, j)];
                let lean = [0.10 * (chance(seed, (k * 7 + j) as u32) - 0.5), 0.10 * (chance(seed, (k * 13 + j) as u32) - 0.5)];
                let p = [top.x + lean[0], top.z + lean[1]];
                let foot = t.add(Vec3::new(p[0], ground(p) - 0.12, p[1]), [0.0; 2], 2.5, true);
                let long = t.points[foot].distance(top);
                t.link(id(i, j), foot, long, Kind::Pole);
                t.light[id(i, j)] = 1.0 / 2.0;
            }
        }
        // ropes outwards from every pole along the rim
        let mut rope = |i: usize, j: usize, out: [f32; 2]| {
            let from = t.points[id(i, j)];
            let l = 1.7 + 0.5 * chance(seed, (i * 31 + j) as u32);
            let way = world(out[0] * l, out[1] * l);
            let p = [from.x + way[0] - at[0], from.z + way[1] - at[1]];
            let stake = t.add(Vec3::new(p[0], ground(p) + 0.03, p[1]), [0.0; 2], 1.2, true);
            let long = t.points[stake].distance(from) * 0.985;
            t.link(id(i, j), stake, long, Kind::Rope);
        };
        for k in 0..=bays {
            rope(row(k), 0, [0.0, -1.0]);
            rope(row(k), nv - 1, [0.0, 1.0]);
        }
        for j in [0, mid, nv - 1] {
            rope(0, j, [-1.0, 0.0]);
            rope(nu - 1, j, [1.0, 0.0]);
        }
        // ropes are let out until each pulls about as hard as a hand can
        for _ in 0..150 {
            t.step(&|_| Vec3::ZERO, ground, 1.0 / 60.0);
            for l in t.links.iter_mut().filter(|l| l.kind == Kind::Rope && l.pull > 160.0) {
                l.long *= 1.0 + 1e-6 * l.pull.min(2000.0);
            }
        }
        (t.calm, t.pitched) = (0.0, true);
        t
    }

    /// A rug, loose on the sand.
    pub fn rug(at: [f32; 2], facing: f32, seed: u32, ground: &impl Fn([f32; 2]) -> f32) -> Self {
        let mut t = Self::sheet([1.5, 2.6], 0.22, seed);
        let (s, c) = facing.sin_cos();
        for i in 0..t.points.len() {
            let [u, v] = [t.uv[i][0] - 0.75, t.uv[i][1] - 1.3];
            let p = [at[0] + c * v - s * u, at[1] + s * v + c * u];
            t.points[i] = Vec3::new(p[0], ground(p) + 0.02, p[1]);
        }
        t.was.clone_from(&t.points);
        t
    }

    fn sheet([wide, deep]: [f32; 2], cell: f32, seed: u32) -> Self {
        let (nu, nv) = ((wide / cell) as usize + 1, (deep / cell) as usize + 1);
        let cells = [wide / (nu - 1) as f32, deep / (nv - 1) as f32];
        let mut t = Self { points: Vec::new(), was: Vec::new(), normals: Vec::new(), uv: Vec::new(), light: Vec::new(), fast: Vec::new(), links: Vec::new(), triangles: Vec::new(), cloth: nu * nv, look: 5.0, seed: chance(seed, 2), holds: 0.0, calm: 0.0, left: 0.0, time: 0.0, under: 0.0, pitched: true };
        for j in 0..nv {
            for i in 0..nu {
                t.add(Vec3::ZERO, [i as f32 * cells[0], j as f32 * cells[1]], 2.2 * cells[0] * cells[1], false);
            }
        }
        let id = |i: usize, j: usize| j * nu + i;
        let mut sides = vec![[0u32; 2]; nu * nv];
        for j in 0..nv {
            for i in 0..nu {
                if i + 1 < nu {
                    sides[id(i, j)][0] = t.link(id(i, j), id(i + 1, j), cells[0], Kind::Thread);
                }
                if j + 1 < nv {
                    sides[id(i, j)][1] = t.link(id(i, j), id(i, j + 1), cells[1], Kind::Thread);
                }
                if i + 2 < nu {
                    t.link(id(i, j), id(i + 2, j), 2.0 * cells[0], Kind::Fold);
                }
                if j + 2 < nv {
                    t.link(id(i, j), id(i, j + 2), 2.0 * cells[1], Kind::Fold);
                }
            }
        }
        for j in 0..nv - 1 {
            for i in 0..nu - 1 {
                let (a, b, c, d) = (id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1));
                let over = t.link(b, c, cells[0].hypot(cells[1]), Kind::Thread);
                t.triangles.push(([a as u32, c as u32, b as u32], [sides[a][0], sides[a][1], over]));
                t.triangles.push(([b as u32, c as u32, d as u32], [over, sides[b][1], sides[c][0]]));
            }
        }
        t
    }

    fn add(&mut self, p: Vec3, uv: [f32; 2], mass: f32, fast: bool) -> usize {
        self.points.push(p);
        self.was.push(p);
        self.normals.push(Vec3::Y);
        self.uv.push(uv);
        self.light.push(1.0 / mass);
        self.fast.push(fast);
        self.points.len() - 1
    }

    fn link(&mut self, a: usize, b: usize, long: f32, kind: Kind) -> u32 {
        self.links.push(Link { a: a as u32, b: b as u32, long, kind, whole: true, pull: 0.0, loose: false });
        self.links.len() as u32 - 1
    }

    /// Goes on for `dt` seconds. `wind` in m/s at a place, `ground` its height.
    pub fn step(&mut self, wind: &impl Fn(Vec3) -> Vec3, ground: &impl Fn([f32; 2]) -> f32, dt: f32) {
        self.left += dt.min(0.05);
        const H: f32 = 1.0 / 240.0;
        if self.left < H {
            return;
        }
        // the wind once for each step of the game, at every point
        self.time += dt;
        let air: Vec<Vec3> = self.points.iter().map(|p| {
            let w = wind(*p);
            // eddies a metre or two wide ride along in it, and make cloth crack and crumple
            let q = *p * 2.3 - w * self.time * 1.1 + self.seed * 40.0;
            let eddy = Vec3::new((q.y + 1.7 * q.z).sin() + (2.3 * q.z - q.x).cos(), (q.z + 1.3 * q.x).sin() + (2.1 * q.x + q.y).cos(), (q.x + 1.9 * q.y).sin() + (1.7 * q.y - q.z).cos());
            w + eddy * w.length() * 0.17
        }).collect();
        let gale = air.iter().map(|w| w.length_squared()).fold(0.0f32, f32::max).sqrt();
        if self.calm > 2.0 && gale < 9.0 {
            self.left = 0.0;
            return;
        }
        // what lies about slowly goes under: the sand blows over it, here more, there less
        self.under = if self.holds < 0.5 { (self.under + dt * 0.035).min(1.0) } else { 0.0 };
        let floor: Vec<f32> = self.points.iter().map(|p| {
            let q = [p.x * 1.1 + self.seed * 20.0, p.z * 1.3];
            ground([p.x, p.z]) - self.under * (0.10 + 0.16 * (q[0].sin() + (q[1] + 0.6 * q[0]).cos()))
        }).collect();
        let mut moved = 0.0f32;
        while self.left >= H {
            self.left -= H;
            let mut push = vec![Vec3::ZERO; self.points.len()];
            for (f, by) in &self.triangles {
                if by.iter().filter(|l| !self.links[**l as usize].whole).count() > 1 {
                    continue;
                }
                let [a, b, c] = f.map(|i| i as usize);
                let area = (self.points[b] - self.points[a]).cross(self.points[c] - self.points[a]) * 0.5;
                let size = area.length();
                if size < 1e-6 {
                    continue;
                }
                let n = area / size;
                let v = (self.points[a] - self.was[a] + self.points[b] - self.was[b] + self.points[c] - self.was[c]) / (3.0 * H);
                let blow = (air[a] + air[b] + air[c]) / 3.0 - v;
                let on = blow.dot(n);
                // pressure on the face, and a little drag along it
                let force = n * (0.5 * AIR * 1.25 * on * on.abs() * size) + (blow - n * on) * (0.5 * AIR * 0.05 * blow.length() * size);
                for i in [a, b, c] {
                    push[i] += force / 3.0;
                }
            }
            // loose poles and stakes
            for i in self.cloth..self.points.len() {
                let blow = air[i] - (self.points[i] - self.was[i]) / H;
                push[i] += blow * (0.6 * 0.03 * blow.length());
            }
            for i in 0..self.points.len() {
                if self.fast[i] {
                    self.was[i] = self.points[i];
                    continue;
                }
                let p = self.points[i];
                let v = (p - self.was[i]) * (1.0 - 0.35 * H) + (push[i] * self.light[i] - Vec3::Y * 9.81) * H * H;
                self.was[i] = p;
                self.points[i] = p + v.clamp_length_max(60.0 * H);
            }
            for l in &mut self.links {
                l.pull *= 1.0 - PULLS;
            }
            for round in 0..4 {
                for k in 0..self.links.len() {
                    let k = if round % 2 == 0 { k } else { self.links.len() - 1 - k };
                    let l = self.links[k];
                    if !l.whole {
                        continue;
                    }
                    let (a, b) = (l.a as usize, l.b as usize);
                    let d = self.points[b] - self.points[a];
                    let long = d.length().max(1e-5);
                    let off = long - l.long;
                    let stiff = match l.kind {
                        Kind::Pole => 1.0,
                        Kind::Rope if off > 0.0 => 0.9,
                        Kind::Thread | Kind::Seam if off > 0.0 => 0.85,
                        Kind::Thread | Kind::Seam => 0.03,
                        Kind::Fold if off < 0.0 => 0.06,
                        _ => continue,
                    };
                    let w = [a, b].map(|i| if self.fast[i] { 0.0 } else { self.light[i] });
                    let sum = w[0] + w[1];
                    if sum > 0.0 {
                        let by = d * (off / long * stiff / sum);
                        self.links[k].pull += PULLS * off * stiff / sum / (H * H);
                        self.points[a] += by * w[0];
                        self.points[b] -= by * w[1];
                    }
                }
            }
            for i in 0..self.points.len() {
                if !self.fast[i] && self.points[i].y < floor[i] + 0.012 {
                    // sand takes the speed out of what lies on it
                    self.points[i].y = floor[i] + 0.012;
                    let p = self.points[i];
                    let v = p - self.was[i];
                    self.was[i] = p - Vec3::new(v.x * 0.55, 0.0, v.z * 0.55);
                }
                moved = moved.max(self.points[i].distance_squared(self.was[i]));
            }
        }
        if self.pitched {
            self.give();
        }
        self.calm = if moved.sqrt() < 0.10 * H { self.calm + dt } else { 0.0 };
        for n in &mut self.normals {
            *n = Vec3::ZERO;
        }
        for (f, _) in &self.triangles {
            let [a, b, c] = f.map(|i| i as usize);
            let n = (self.points[b] - self.points[a]).cross(self.points[c] - self.points[a]);
            for i in [a, b, c] {
                self.normals[i] += n;
            }
        }
        for n in &mut self.normals {
            *n = n.normalize_or(Vec3::Y);
        }
    }

    /// A pole slips out of the cloth, or a rope snaps: it gets an end of its own.
    fn part(&mut self, k: usize) {
        let l = self.links[k];
        let (a, b) = (self.points[l.a as usize], self.points[l.b as usize]);
        let rope = l.kind == Kind::Rope;
        // of a rope a piece stays on the stake
        let end = self.add(if rope { b.lerp(a, 0.6) } else { a }, [0.0; 2], if rope { 0.2 } else { 2.5 }, false);
        self.was[end] = if rope { self.points[end] } else { self.was[l.a as usize] };
        self.links[k] = Link { a: end as u32, long: if rope { l.long * 0.6 } else { l.long }, pull: 0.0, loose: true, ..l };
    }

    /// What is pulled too hard gives: stakes come out, ropes snap, seams open.
    fn give(&mut self) {
        let (mut ties, mut left) = (0, 0);
        for k in 0..self.links.len() {
            let l = self.links[k];
            let own = chance(k as u32, (self.seed * 1e6) as u32);
            let (a, b) = (l.a as usize, l.b as usize);
            let pull = l.pull;
            match l.kind {
                Kind::Rope => {
                    ties += 1;
                    if !l.loose && pull > STAKE + 900.0 * own {
                        if self.fast[b] && own < 0.6 { self.fast[b] = false } else { self.part(k) }
                    }
                    left += usize::from(!l.loose && self.fast[b]);
                }
                Kind::Pole => {
                    // the foot stays in the sand until the cloth lifts it or it leans too far
                    let up = (self.points[a] - self.points[b]).normalize_or(Vec3::Y).y;
                    if l.loose {
                        self.fast[b] = false;
                        continue;
                    }
                    if self.fast[b] && (pull > 180.0 + 200.0 * own || up < 0.72) {
                        self.fast[b] = false;
                    }
                    // and the pole slips out of its loop
                    if !self.fast[b] && (pull > 60.0 || up < 0.3) {
                        self.part(k);
                    }
                }
                Kind::Seam if pull > 650.0 + 1500.0 * own => self.links[k].whole = false,
                Kind::Thread if pull > 2400.0 + 3500.0 * own => self.links[k].whole = false,
                Kind::Fold if self.points[a].distance(self.points[b]) > 1.7 * l.long => self.links[k].whole = false,
                _ => {}
            }
        }
        if ties > 0 {
            self.holds = left as f32 / ties as f32;
        }
    }

    pub fn show(&self, t: &mut Things) {
        let base = t.vertices.len() as u32;
        for i in 0..self.cloth {
            t.vertices.push(ThingVertex { pos: self.points[i].to_array(), normal: self.normals[i].to_array(), uv: self.uv[i], color: [1.0, 1.0, 1.0, 0.0], kind: [kind::CLOTH, self.look, self.seed, 0.0] });
        }
        // two and two make a square between the threads, which tears as one
        for two in self.triangles.chunks_exact(2) {
            let whole = two.iter().all(|(f, by)| {
                let [a, b, c] = f.map(|i| self.points[i as usize]);
                by.iter().all(|l| self.links[*l as usize].whole) && a.distance_squared(b).max(b.distance_squared(c)).max(c.distance_squared(a)) < 1.0
            });
            if whole {
                t.indices.extend(two.iter().flat_map(|t| t.0).map(|i| i + base));
            }
        }
        for l in &self.links {
            let (a, b) = (self.points[l.a as usize], self.points[l.b as usize]);
            match l.kind {
                Kind::Pole => {
                    let top = a + (a - b).normalize_or(Vec3::Y) * 0.06;
                    super::tube(t, &[b, b.lerp(top, 0.33) + Vec3::X * 0.012, b.lerp(top, 0.68) - Vec3::Z * 0.014, top], Vec3::ZERO, 0.034, false, kind::WOOD);
                }
                Kind::Rope => {
                    let far = a.distance(b);
                    let slack = ((l.long * l.long - far * far).max(0.0) * 0.375).sqrt().min(0.6);
                    let end = a;
                    let line: Vec<Vec3> = (0..=8).map(|k| { let f = k as f32 / 8.0; b.lerp(end, f) - Vec3::Y * 4.0 * slack * f * (1.0 - f) * 0.5 }).collect();
                    super::tube(t, &line, Vec3::ZERO, 0.009, false, kind::ROPE);
                    super::tube(t, &[b - Vec3::Y * 0.22, b + Vec3::Y * 0.10], Vec3::ZERO, 0.022, false, kind::WOOD);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_stands_in_a_breeze_and_a_tornado_takes_it() {
        let ground = |p: [f32; 2]| 0.05 * p[0];
        let mut t = Tent::pitch([3.0, -2.0], 0.8, 9.0, 5.5, 4, &ground);
        let top = |t: &Tent| t.points[..t.cloth].iter().map(|p| p.y - ground([p.x, p.z])).fold(0.0f32, f32::max);
        for k in 0..300 {
            t.step(&|_| Vec3::new(12.0, 0.0, 3.0) * (k as f32 / 60.0).min(1.0), &ground, 1.0 / 60.0);
        }
        let most = t.links.iter().filter(|l| l.kind == Kind::Rope).map(|l| l.pull).fold(0.0f32, f32::max);
        println!("{most} N on the tightest rope, {} m tall", top(&t));
        assert!(t.holds > 0.99, "{} of the ropes hold in a breeze", t.holds);
        assert!((1.7..2.7).contains(&top(&t)), "{} m tall", top(&t));
        let mid = |t: &Tent| t.points[..t.cloth].iter().sum::<Vec3>() / t.cloth as f32;
        let from = mid(&t);
        for _ in 0..240 {
            t.step(&|p| Vec3::new(42.0 + 3.0 * p.z, 14.0, 6.0 - 3.0 * p.x), &ground, 1.0 / 60.0);
        }
        println!("{} left, {} m away", t.holds, mid(&t).distance(from));
        assert!(t.holds < 0.3, "{} of the ropes hold in a tornado", t.holds);
        assert!(mid(&t).distance(from) > 6.0, "{}", mid(&t).distance(from));
        assert!(t.points.iter().all(|p| p.is_finite()));
    }
}
