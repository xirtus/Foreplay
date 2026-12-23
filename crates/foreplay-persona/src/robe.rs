// SPDX-License-Identifier: MPL-2.0
//! Loose clothes that hang by themselves: a wide cloak from the shoulders and a square head cloth
//! held by a cord. Both are sheets that fall on the posed body, slide, fold and lean with the wind;
//! nothing about a fold is drawn by hand.

pub mod puppet;

use bevy_math::{IVec3, Vec3};

/// A sheet of cloth after it has come to rest: a grid of points with normals.
#[derive(Clone, Debug)]
pub struct Sheet {
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Metres along the cloth in both directions.
    pub uv: Vec<[f32; 2]>,
    pub triangles: Vec<[u32; 3]>,
    /// How freely each point can still move in the wind, 0 where it lies on the body.
    pub free: Vec<f32>,
}

/// Signed distance to a body, on a grid.
#[derive(Clone, Debug)]
pub struct Body {
    low: Vec3,
    size: IVec3,
    cell: f32,
    far: Vec<f32>,
}

impl Body {
    /// From points on the skin with normals that face out.
    pub fn new(points: &[Vec3], normals: &[Vec3]) -> Self {
        let cell = 0.016;
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        points.iter().for_each(|p| (lo, hi) = (lo.min(*p), hi.max(*p)));
        let low = lo - 0.12;
        Self::on(points, normals, low, ((hi + 0.12 - low) / cell).ceil().as_ivec3() + 1, cell)
    }

    /// The same on a grid of your own, which must hold all the points.
    pub fn on(points: &[Vec3], normals: &[Vec3], low: Vec3, size: IVec3, cell: f32) -> Self {
        let count = (size.x * size.y * size.z) as usize;
        let mut near = vec![u32::MAX; count];
        let at = |c: IVec3| (c.x + size.x * (c.y + size.y * c.z)) as usize;
        let place = |c: IVec3| low + c.as_vec3() * cell;
        let dist = |c: IVec3, i: u32| if i == u32::MAX { f32::MAX } else { place(c).distance_squared(points[i as usize]) };
        for (i, p) in points.iter().enumerate() {
            let c = ((*p - low) / cell).round().as_ivec3();
            if dist(c, i as u32) < dist(c, near[at(c)]) {
                near[at(c)] = i as u32;
            }
        }
        // the nearest point spreads from cell to cell, there and back
        for turn in 0..4 {
            let back = turn % 2 == 1;
            for k in 0..count as i32 {
                let k = if back { count as i32 - 1 - k } else { k };
                let c = IVec3::new(k % size.x, k / size.x % size.y, k / size.x / size.y);
                let s = if back { 1 } else { -1 };
                let mut best = near[k as usize];
                for o in [IVec3::X, IVec3::Y, IVec3::Z, IVec3::new(1, 1, 0), IVec3::new(0, 1, 1), IVec3::new(1, 0, 1), IVec3::ONE, IVec3::new(-1, 1, 0), IVec3::new(0, -1, 1), IVec3::new(-1, 0, 1)] {
                    let q = c + o * s;
                    if q.cmpge(IVec3::ZERO).all() && q.cmplt(size).all() {
                        let i = near[at(q)];
                        if dist(c, i) < dist(c, best) {
                            best = i;
                        }
                    }
                }
                near[k as usize] = best;
            }
        }
        let far = (0..count as i32)
            .map(|k| {
                let c = IVec3::new(k % size.x, k / size.x % size.y, k / size.x / size.y);
                let i = near[k as usize] as usize;
                let d = place(c) - points[i];
                let side = d.dot(normals[i]);
                if d.length() < cell * 1.5 { side } else { d.length().copysign(side) }
            })
            .collect();
        Self { low, size, cell, far }
    }

    /// The room a body takes under wide clothes: at every height the tightest band round everything
    /// there, legs and arms with the gaps between them. Cloth cannot get caught in it, and one step
    /// of a walk runs evenly into the next.
    pub fn banded(points: &[Vec3], low: Vec3, size: IVec3, cell: f32) -> Self {
        let mut layers = vec![Vec::new(); size.y as usize];
        for p in points {
            let k = ((p.y - low.y) / cell).round() as i32;
            for k in [k - 1, k, k + 1] {
                if (0..size.y).contains(&k) && (p.y - low.y - k as f32 * cell).abs() < cell {
                    layers[k as usize].push([p.x, p.z]);
                }
            }
        }
        let bands: Vec<_> = layers.into_iter().map(band).collect();
        let flat = (size.x * size.z) as usize;
        // distance to the band of each height, below 0 inside
        let near: Vec<Vec<f32>> = bands
            .iter()
            .map(|b| (0..flat as i32).map(|i| beside(b, [low.x + (i % size.x) as f32 * cell, low.z + (i / size.x) as f32 * cell])).collect())
            .collect();
        let mut far = vec![0.0; flat * size.y as usize];
        for z in 0..size.z {
            for y in 0..size.y {
                for x in 0..size.x {
                    let i = (x + size.x * z) as usize;
                    let own = near[y as usize][i];
                    let mut best = own.abs();
                    for k in (y - 6).max(0)..(y + 7).min(size.y) {
                        let there = near[k as usize][i];
                        let side = if own > 0.0 { there.max(0.0) } else { (-there).max(0.0) };
                        best = best.min(side.hypot((k - y) as f32 * cell));
                    }
                    far[(x + size.x * (y + size.y * z)) as usize] = best.copysign(own);
                }
            }
        }
        Self { low, size, cell, far }
    }

}

/// What cloth can lie on.
trait Room {
    /// Distance to the skin (below 0 inside) and the way out.
    fn at(&self, p: Vec3) -> (f32, Vec3);
}

/// [`Room::at`] on a grid of distances.
fn probe(low: Vec3, size: IVec3, cell: f32, p: Vec3, far: impl Fn(usize) -> f32) -> (f32, Vec3) {
    let q = ((p - low) / cell).clamp(Vec3::ZERO, (size - 2).as_vec3() + 0.999);
    let (c, f) = (q.floor().as_ivec3(), q.fract());
    let v: [f32; 8] = std::array::from_fn(|k| {
        let k = k as i32;
        far((c.x + (k & 1) + size.x * (c.y + (k >> 1 & 1) + size.y * (c.z + (k >> 2)))) as usize)
    });
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x = [0, 1, 2, 3].map(|k| mix(v[2 * k], v[2 * k + 1], f.x));
    let dx = [0, 1, 2, 3].map(|k| v[2 * k + 1] - v[2 * k]);
    let d = mix(mix(x[0], x[1], f.y), mix(x[2], x[3], f.y), f.z);
    let gx = mix(mix(dx[0], dx[1], f.y), mix(dx[2], dx[3], f.y), f.z);
    let gy = mix(x[1] - x[0], x[3] - x[2], f.z);
    let gz = mix(x[2], x[3], f.y) - mix(x[0], x[1], f.y);
    let out = ((p - low) / cell - q).length() * cell;
    (d + out, Vec3::new(gx, gy, gz).normalize_or(Vec3::Y))
}

impl Room for Body {
    fn at(&self, p: Vec3) -> (f32, Vec3) {
        probe(self.low, self.size, self.cell, p, |i| self.far[i])
    }
}

/// The tightest closed line round some points, counter-clockwise.
fn band(mut p: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    if p.len() < 3 {
        return Vec::new();
    }
    let turn = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    let half = |all: &mut dyn Iterator<Item = &[f32; 2]>| {
        let mut h: Vec<[f32; 2]> = Vec::new();
        for q in all {
            while h.len() > 1 && turn(h[h.len() - 2], h[h.len() - 1], *q) <= 0.0 {
                h.pop();
            }
            h.push(*q);
        }
        h.pop();
        h
    };
    let mut out = half(&mut p.iter());
    out.extend(half(&mut p.iter().rev()));
    out
}

/// Distance to such a line, below 0 inside.
fn beside(line: &[[f32; 2]], q: [f32; 2]) -> f32 {
    let (mut best, mut inside) = (9.0f32, line.len() > 2);
    for (k, a) in line.iter().enumerate() {
        let b = line[(k + 1) % line.len()];
        let (e, d) = ([b[0] - a[0], b[1] - a[1]], [q[0] - a[0], q[1] - a[1]]);
        let t = ((d[0] * e[0] + d[1] * e[1]) / (e[0] * e[0] + e[1] * e[1]).max(1e-12)).clamp(0.0, 1.0);
        best = best.min((d[0] - e[0] * t).hypot(d[1] - e[1] * t));
        inside &= e[0] * d[1] - e[1] * d[0] >= 0.0;
    }
    if inside { -best } else { best }
}

/// Wool for the desert, kg/m2.
const WEIGHT: f32 = 0.60;

#[derive(Clone, Debug)]
struct Cloth {
    p: Vec<Vec3>,
    old: Vec<Vec3>,
    /// 0 for a point that is held.
    give: Vec<f32>,
    /// Two points, length at rest, share of the error put right at once.
    ties: Vec<(u32, u32, f32, f32)>,
    rows: usize,
    cols: usize,
    round: bool,
    thick: f32,
    /// Ground it can lie on, metres, and seconds gone by.
    floor: f32,
    time: f32,
    /// Where held points sit on the body: one of its points, and the way from there.
    pins: Vec<(u32, u32, Vec3)>,
    /// Steps a second, and rounds of pulling the threads straight in each.
    rate: f32,
    rounds: usize,
    /// Which way it falls, and whether its folds keep apart.
    down: Vec3,
    parts: bool,
}

impl Cloth {
    fn new(rest: &[Vec3], start: Vec<Vec3>, rows: usize, cols: usize, round: bool, soft: f32) -> Self {
        let mut ties = Vec::new();
        let i = |r: usize, c: usize| (r * cols + c % cols) as u32;
        // one kind after the other, first every second one and then those between: neighbours in the
        // list share no point, so that a processor works on several at once
        for (dr, dc, k) in [(0, 1i32, 1.0), (1, 0, 1.0), (1, 1, 0.35), (1, -1, 0.35), (0, 2, soft), (2, 0, soft)] {
            for turn in 0..2 {
                for r in (0..rows - dr).filter(|r| dr == 0 || dc != 0 || r / dr % 2 == turn) {
                    for c in (0..cols).filter(|c| dc == 0 || c / (dc.unsigned_abs() as usize) % 2 == turn) {
                        let to = c as i32 + dc;
                        if round || (0..cols as i32).contains(&to) {
                            ties.push((i(r, c), i(r + dr, (to + cols as i32) as usize), k));
                        }
                    }
                }
            }
        }
        let ties = ties.into_iter().map(|(a, b, k)| (a, b, rest[a as usize].distance(rest[b as usize]), k)).collect();
        Self { old: start.clone(), give: vec![1.0; start.len()], p: start, ties, rows, cols, round, thick: 0.011, floor: 0.0, time: 0.0, pins: Vec::new(), rate: 180.0, rounds: 9, down: Vec3::NEG_Y, parts: true }
    }

    fn normals(&self) -> Vec<Vec3> {
        let (rows, cols) = (self.rows, self.cols);
        let at = |r: usize, c: usize| self.p[r * cols + c];
        let mut n = Vec::with_capacity(self.p.len());
        for r in 0..rows {
            for c in 0..cols {
                let (l, m) = if self.round { ((c + cols - 1) % cols, (c + 1) % cols) } else { (c.saturating_sub(1), (c + 1).min(cols - 1)) };
                let down = at((r + 1).min(rows - 1), c) - at(r.saturating_sub(1), c);
                n.push((at(r, m) - at(r, l)).cross(down).normalize_or(Vec3::Y));
            }
        }
        n
    }

    /// Lets it fall for `seconds` in a wind (m/s), out of the way of the bodies.
    fn fall(&mut self, bodies: &[&dyn Room], wind: Vec3, seconds: f32, drag: f32) {
        let dt = 1.0 / self.rate;
        let steps = (seconds / dt).round() as usize;
        let gale = wind.length();
        for step in 0..steps {
            let n = self.normals();
            self.time += dt;
            let time = self.time;
            for (i, n) in n.iter().copied().enumerate() {
                if self.give[i] == 0.0 {
                    self.old[i] = self.p[i];
                    continue;
                }
                let v = (self.p[i] - self.old[i]) / dt;
                let p = self.p[i];
                // gusts a hand to an arm wide pass along it
                let gust = 1.0 + 0.45 * (p.y * 5.1 + p.z * 3.7 - time * 6.0).sin() + 0.25 * (p.x * 9.0 - p.y * 7.3 + time * 9.0).sin();
                // in the lee of the body there is little of it
                let lee = if gale > 0.1 { bodies.first().map_or(0.0, |b| ((0.16 - b.at(p - wind * (0.22 / gale)).0) / 0.10).clamp(0.0, 1.0)) } else { 0.0 };
                let push = (wind * gust * (1.0 - 0.75 * lee) - v).dot(n);
                // weight, and the wind on both faces
                let a = self.down * 9.81 + n * push * push.abs() * 0.6 / WEIGHT;
                self.old[i] = p;
                self.p[i] += v * dt * (1.0 - drag) + a * dt * dt;
            }
            for _ in 0..self.rounds {
                for &(a, b, rest, k) in &self.ties {
                    let (a, b) = (a as usize, b as usize);
                    let w = self.give[a] + self.give[b];
                    let d = self.p[b] - self.p[a];
                    // (l - rest) / l without the root: the same up to the square of the stretch
                    let (l, r) = (d.length_squared(), rest * rest);
                    let m = d * ((l - r) * k / ((l + r) * w).max(1e-9));
                    self.p[a] += m * self.give[a];
                    self.p[b] -= m * self.give[b];
                }
            }
            for i in 0..self.p.len() {
                if self.give[i] == 0.0 {
                    continue;
                }
                // a hem that reaches the ground lies on it
                if self.p[i].y < self.floor + 0.006 {
                    self.p[i].y = self.floor + 0.006;
                    // and is not thrown up by it where the wearer sinks and the ground comes up
                    self.old[i].y = self.p[i].y;
                }
                for b in bodies {
                    let (d, out) = b.at(self.p[i]);
                    if d < self.thick {
                        self.p[i] += out * (self.thick - d).min(0.03);
                        // cloth on cloth holds
                        let slip = self.p[i] - self.old[i];
                        self.p[i] -= (slip - out * slip.dot(out)) * 0.35;
                    }
                }
            }
            if self.parts && step % 2 == 0 {
                self.part();
            }
        }
    }

    /// Fastens the held points to the body they are on.
    fn pin(&mut self, points: &[Vec3]) {
        self.pins = (0..self.p.len()).filter(|&i| self.give[i] == 0.0).map(|i| pinned(points, i, self.p[i])).collect();
    }

    /// Takes the held points along with the body.
    fn follow(&mut self, points: &[Vec3]) {
        for &(i, k, off) in &self.pins {
            self.p[i as usize] = points[k as usize] + off;
            self.old[i as usize] = self.p[i as usize];
        }
    }

    /// Lies over another sheet: every point that has slipped under it comes out on top.
    fn over(&mut self, under: &[Vec3], axis: [f32; 2]) {
        const ROUND: usize = 40;
        const UP: f32 = 0.035;
        let slot = |p: Vec3| {
            let (x, z) = (p.x - axis[0], p.z - axis[1]);
            let a = ((z.atan2(x) / std::f32::consts::TAU + 1.0).fract() * ROUND as f32) as usize % ROUND;
            (((p.y / UP).max(0.0) as usize).min(79) * ROUND + a, x.hypot(z))
        };
        let mut out = vec![0.0f32; 80 * ROUND];
        for p in under {
            let (k, r) = slot(*p);
            out[k] = out[k].max(r);
        }
        for i in 0..self.p.len() {
            if self.give[i] == 0.0 {
                continue;
            }
            let (k, r) = slot(self.p[i]);
            let short = out[k] + 0.012 - r;
            if out[k] > 0.0 && short > 0.0 {
                let way = Vec3::new(self.p[i].x - axis[0], 0.0, self.p[i].z - axis[1]).normalize_or(Vec3::Z);
                // on the shoulders up is the shorter way
                let m = if short > 0.09 { Vec3::Y * 0.01 + way * 0.02 } else { way * short.min(0.03) };
                self.p[i] += m;
                self.old[i] += m * 0.8;
            }
        }
    }

    /// The last word is the body's: nothing stays inside it, held points included.
    fn clear(&mut self, bodies: &[&dyn Room]) {
        let floor = self.floor;
        for p in &mut self.p {
            for _ in 0..4 {
                for b in bodies {
                    let (d, out) = b.at(*p);
                    *p += out * (0.004 - d).max(0.0);
                }
            }
            p.y = p.y.max(floor + 0.004);
        }
    }

    /// Keeps one fold out of the next.
    fn part(&mut self) {
        let gap = 0.010f32;
        let key = |p: Vec3| (p / gap).floor().as_ivec3();
        let slot = |k: IVec3| (k.x.wrapping_mul(73_856_093) ^ k.y.wrapping_mul(19_349_663) ^ k.z.wrapping_mul(83_492_791)) as u32 as usize & 0xffff;
        let mut head = vec![u32::MAX; 0x10000];
        let mut next = vec![u32::MAX; self.p.len()];
        for (i, p) in self.p.iter().enumerate() {
            let s = slot(key(*p));
            next[i] = std::mem::replace(&mut head[s], i as u32);
        }
        for i in 0..self.p.len() {
            let k = key(self.p[i]);
            for d in 0..27 {
                let mut j = head[slot(k + IVec3::new(d % 3 - 1, d / 3 % 3 - 1, d / 9 - 1))];
                while j != u32::MAX {
                    let o = j as usize;
                    j = next[o];
                    let (r, c) = ((i / self.cols).abs_diff(o / self.cols), (i % self.cols).abs_diff(o % self.cols));
                    if o <= i || (r <= 2 && (c <= 2 || c >= self.cols - 2)) {
                        continue;
                    }
                    let v = self.p[o] - self.p[i];
                    let l = v.length();
                    let w = self.give[i] + self.give[o];
                    if l < gap && l > 1e-6 && w > 0.0 {
                        let m = v * ((gap - l) / l * 0.5 / w);
                        self.p[i] -= m * self.give[i];
                        self.p[o] += m * self.give[o];
                    }
                }
            }
        }
    }

    fn sheet(&self, bodies: &[&dyn Room], uv: Vec<[f32; 2]>) -> Sheet {
        let mut triangles = Vec::new();
        let i = |r: usize, c: usize| (r * self.cols + c % self.cols) as u32;
        for r in 0..self.rows - 1 {
            for c in 0..if self.round { self.cols } else { self.cols - 1 } {
                triangles.push([i(r, c), i(r, c + 1), i(r + 1, c)]);
                triangles.push([i(r, c + 1), i(r + 1, c + 1), i(r + 1, c)]);
            }
        }
        let free = self.p.iter().zip(&self.give).map(|(p, g)| bodies.iter().map(|b| b.at(*p).0).fold(f32::MAX, f32::min).mul_add(4.0, -0.12).clamp(0.0, 1.0) * g).collect();
        Sheet { points: self.p.clone(), normals: self.normals(), uv, triangles, free }
    }
}

fn pinned(points: &[Vec3], i: usize, p: Vec3) -> (u32, u32, Vec3) {
    let k = (0..points.len()).min_by(|&a, &b| points[a].distance_squared(p).total_cmp(&points[b].distance_squared(p))).unwrap_or(0);
    (i as u32, k as u32, p - points[k])
}

/// How the clothes are cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dress {
    /// How wide the cloak falls: 0.3 is slim, 0.5 a half circle.
    pub width: f32,
    /// Hem above the ground, metres.
    pub hem: f32,
    /// Side of the square head cloth, metres.
    pub head_cloth: f32,
    /// Wind in the axes of the body, m/s.
    pub wind: Vec3,
    /// Points along the cloth against the full number: 0.45 for clothes that move live.
    pub fine: f32,
}

impl Default for Dress {
    fn default() -> Self {
        Self { width: 0.36, hem: 0.13, head_cloth: 1.10, wind: Vec3::ZERO, fine: 1.0 }
    }
}

/// Cloak, head cloth, and the cord round the head (a closed line of points).
#[derive(Clone, Debug)]
pub struct Dressed {
    pub cloak: Sheet,
    pub head: Sheet,
    pub cord: Vec<Vec3>,
}

/// Dresses a posed body that stands on y = 0 and looks along +Z.
pub fn dress(points: &[Vec3], normals: &[Vec3], cut: &Dress) -> Dressed {
    Worn::new(points, normals, cut).look().clone()
}

/// Clothes that stay on a body from one moment to the next, for anything that moves.
#[derive(Clone, Debug)]
pub struct Worn {
    cloak: Cloth,
    head: Cloth,
    cord: Vec<(u32, u32, Vec3)>,
    now: Dressed,
}

impl Worn {
    /// Puts them on; takes as long as [`dress`].
    pub fn new(points: &[Vec3], normals: &[Vec3], cut: &Dress) -> Self {
        put_on(points, normals, cut)
    }

    pub fn look(&self) -> &Dressed {
        &self.now
    }

    /// The same body (the same points in the same order) `dt` seconds later, in its own axes. `wind`
    /// is what they feel: the wind less their own speed. `floor` is the height of the ground, above 0
    /// for someone who has sunk into it; the hem then lies on the ground round them.
    pub fn go_on(&mut self, points: &[Vec3], normals: &[Vec3], wind: Vec3, floor: f32, dt: f32) -> &Dressed {
        let body = Body::new(points, normals);
        self.cloak.floor = floor;
        self.cloak.follow(points);
        self.cloak.fall(&[&body], wind, dt, 0.012);
        self.cloak.clear(&[&body]);
        self.now.cloak = self.cloak.sheet(&[&body], std::mem::take(&mut self.now.cloak.uv));
        let shoulders = Body::new(&[points, self.now.cloak.points.as_slice()].concat(), &[normals, self.now.cloak.normals.as_slice()].concat());
        self.head.floor = floor;
        self.head.follow(points);
        self.head.fall(&[&body, &shoulders], wind, dt, 0.012);
        self.head.clear(&[&body]);
        self.now.head = self.head.sheet(&[&body, &shoulders], std::mem::take(&mut self.now.head.uv));
        for (c, &(_, k, off)) in self.now.cord.iter_mut().zip(&self.cord) {
            *c = points[k as usize] + off;
        }
        &self.now
    }
}

fn put_on(points: &[Vec3], normals: &[Vec3], cut: &Dress) -> Worn {
    use std::f32::consts::TAU;
    let body = Body::new(points, normals);
    let tall = points.iter().map(|p| p.y).fold(0.0, f32::max);
    let middle = |y: f32| {
        let s: Vec<_> = points.iter().filter(|p| (p.y - y).abs() < 0.02 && p.x.hypot(p.z) < 0.35).collect();
        s.iter().fold(Vec3::ZERO, |a, p| a + **p) / s.len().max(1) as f32
    };
    // ---- the cloak ----
    let (rows, cols) = ((124.0 * cut.fine) as usize, (210.0 * cut.fine) as usize);
    let neck_y = tall * 0.852;
    let mut neck = middle(neck_y);
    neck.y = neck_y;
    // the neckline lies loosely round the neck
    let collar: Vec<f32> = (0..cols)
        .map(|c| {
            let (s, k) = (c as f32 / cols as f32 * TAU).sin_cos();
            let mut r = 0.03;
            while r < 0.25 && body.at(neck + Vec3::new(k, 0.0, s) * r).0 < 0.018 {
                r += 0.004;
            }
            r.min(0.13)
        })
        .collect();
    let mean = collar.iter().sum::<f32>() / cols as f32;
    let long = tall * 0.852 + 0.10 - cut.hem;
    let ring = |c: usize| {
        let (s, k) = (c as f32 / cols as f32 * TAU).sin_cos();
        Vec3::new(k, 0.0, s)
    };
    let (mut rest, mut start, mut uv) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows {
        let s = long * r as f32 / (rows - 1) as f32;
        for (c, collar) in collar.iter().enumerate() {
            let e = ring(c);
            rest.push(e * (mean + cut.width * s) + Vec3::NEG_Y * s * (1.0 - cut.width * cut.width).sqrt());
            // it starts spread out over the shoulders and falls from there
            let wide = 0.33f32.min(s * 0.97);
            start.push(neck + e * (collar + wide + 0.36 * (s - wide)) + Vec3::NEG_Y * ((s - wide) * 0.93 + wide * 0.10));
            uv.push([c as f32 / cols as f32 * TAU * (mean + cut.width * s * 0.6), s]);
        }
    }
    let mut cloak = Cloth::new(&rest, start, rows, cols, true, 0.30);
    cloak.give[..cols].fill(0.0);
    cloak.fall(&[&body], Vec3::ZERO, 0.9, 0.02);
    cloak.fall(&[&body], cut.wind, 1.1, 0.012);
    cloak.clear(&[&body]);
    cloak.pin(points);
    let cloth = cloak;
    let cloak = cloth.sheet(&[&body], uv);

    // ---- the head cloth ---- a square laid over the head, one edge at the brow
    let over = Body::new(&[points, cloak.points.as_slice()].concat(), &[normals, cloak.normals.as_slice()].concat());
    let n = (118.0 * cut.fine) as usize;
    let brow = tall * 0.948;
    let mut skull = middle(brow);
    skull.y = tall;
    let front = {
        let mut z = 0.02;
        while z < 0.2 && body.at(Vec3::new(skull.x, brow, skull.z + z)).0 < 0.012 {
            z += 0.003;
        }
        z
    };
    let (mut rest, mut uv) = (Vec::new(), Vec::new());
    for r in 0..n {
        for c in 0..n {
            let (a, b) = (r as f32 / (n - 1) as f32, c as f32 / (n - 1) as f32 - 0.5);
            // the front edge hangs from over the brow, the most of it falls down the back
            rest.push(Vec3::new(skull.x + b * cut.head_cloth, tall + 0.03, skull.z + front + 0.045 - a * cut.head_cloth));
            uv.push([b * cut.head_cloth, a * cut.head_cloth]);
        }
    }
    let mut head = Cloth::new(&rest, rest.clone(), n, n, false, 0.22);
    head.thick = 0.008;
    // held on the crown while it falls
    let crown: Vec<usize> = (0..n * n).filter(|&i| (rest[i] - skull).with_y(0.0).length() < 0.02 / cut.fine).collect();
    crown.iter().for_each(|&i| head.give[i] = 0.0);
    head.fall(&[&body, &over], Vec3::ZERO, 0.75, 0.02);
    crown.iter().for_each(|&i| head.give[i] = 1.0);
    // then the cord goes on
    let tilt = |p: Vec3| brow + 0.012 - (p.z - skull.z) * -0.10;
    let mut cord = Vec::new();
    for k in 0..72 {
        let (s, c) = (k as f32 / 72.0 * TAU).sin_cos();
        let mut p = Vec3::new(skull.x, brow, skull.z);
        let mut r = 0.05;
        while r < 0.2 {
            p = Vec3::new(skull.x + c * r, 0.0, skull.z + s * r);
            p.y = tilt(p);
            if body.at(p).0 >= 0.012 {
                break;
            }
            r += 0.002;
        }
        cord.push(p);
    }
    for i in 0..n * n {
        let p = head.p[i];
        let q = p - skull;
        if (p.y - tilt(p)).abs() < 0.007 / cut.fine && q.x.hypot(q.z) < 0.17 {
            // drawn tight against the head
            let (d, out) = body.at(p);
            head.p[i] = p - out * (d - 0.008).max(0.0);
            head.give[i] = 0.0;
        }
    }
    head.fall(&[&body, &over], cut.wind, 0.9, 0.012);
    head.clear(&[&body]);
    head.pin(points);
    let now = Dressed { cloak, head: head.sheet(&[&body, &over], uv), cord };
    let cord = now.cord.iter().map(|p| pinned(points, 0, *p)).collect();
    Worn { cloak: cloth, head, cord, now }
}

/// What shows of a body point under robe and scarf: its place, colour, or `None` for what is always
/// covered. Loose linen trousers, brown leather boots, dark hair.
pub fn under_robe(p: Vec3, n: Vec3, skin: [f32; 3], tall: f32) -> Option<(Vec3, [f32; 3])> {
    let y = p.y / tall;
    let loose = ((y - 0.19) / 0.04).clamp(0.0, 1.0) * 0.012;
    if y < 0.20 {
        Some((p, [0.075, 0.035, 0.016]))
    } else if y < 0.50 {
        Some((p + n * loose, [0.36, 0.27, 0.17]))
    } else if y > 0.872 && y < 0.95 {
        Some((p, if skin[2] > skin[0] * 1.15 { [0.022, 0.012, 0.007] } else { skin }))
    } else {
        None
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A ball on a post stands in for head and shoulders.
    pub fn post() -> (Vec<Vec3>, Vec<Vec3>) {
        let mut p = Vec::new();
        let mut n = Vec::new();
        for i in 0..200 {
            for k in 0..100 {
                let (s, c) = (k as f32 / 100.0 * std::f32::consts::TAU).sin_cos();
                let y = i as f32 / 199.0 * 1.75;
                let r = if y > 1.52 { (0.115f32.powi(2) - (y - 1.635).powi(2)).max(1e-4).sqrt() } else if y > 1.45 { 0.06 } else { 0.16 };
                p.push(Vec3::new(c * r, y, s * r));
                n.push(Vec3::new(c, if y > 1.52 { (y - 1.635) / 0.115 } else { 0.0 }, s).normalize());
            }
        }
        (p, n)
    }

    #[test]
    fn clothes_stay_outside_and_whole() {
        let (p, n) = post();
        let d = dress(&p, &n, &Dress { wind: Vec3::X * 5.0, ..Default::default() });
        let body = Body::new(&p, &n);
        for s in [&d.cloak, &d.head] {
            assert!(s.points.iter().all(|p| p.is_finite()));
            let deep = s.points.iter().map(|p| body.at(*p).0).fold(f32::MAX, f32::min);
            assert!(deep > -0.012, "cloth {deep} m inside the body");
        }
        // it hangs to near the ground and has not torn away
        let low = d.cloak.points.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        assert!((-0.05..0.45).contains(&low), "hem at {low}");
        assert_eq!(d.cord.len(), 72);
    }

    #[test]
    fn clothes_come_along_and_the_hem_lies_on_the_sand() {
        let (p, n) = post();
        let mut w = Worn::new(&p, &n, &Dress::default());
        // up and down as in a walk, then to the hips in sand
        for k in 0..30 {
            let up = Vec3::Y * 0.03 * (k as f32 * 0.6).sin();
            let q: Vec<_> = p.iter().map(|p| *p + up).collect();
            w.go_on(&q, &n, Vec3::X * 7.0, (k as f32 * 0.04).min(0.86), 1.0 / 24.0);
        }
        let d = w.look();
        let low = d.cloak.points.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        assert!((0.86..0.95).contains(&low), "hem at {low}");
        let body = Body::new(&p, &n);
        for s in [&d.cloak, &d.head] {
            let far = s.points.iter().map(|p| body.at(*p).0).fold(0.0, f32::max);
            assert!(s.points.iter().all(|p| p.is_finite()) && far < 1.6, "cloth {far} m away");
        }
    }
}
