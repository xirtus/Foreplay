// SPDX-License-Identifier: MPL-2.0
//! Dust in the air: a small flow of air on a grid. Falling pieces drag the air with them, dusty
//! air is heavier than clean air and rolls out along the ground, and standing walls hold it back.

use bevy_math::Vec3;

/// Cells along x, y and z, edge of a cell and lowest corner.
pub const N: [usize; 3] = [132, 80, 100];
pub const H: f32 = 0.25;
pub const LO: Vec3 = Vec3::new(-12.5, -2.6, -9.5);
const CELLS: usize = N[0] * N[1] * N[2];
const LAYER: usize = N[0] * N[1];
/// Seconds after which a set of drifting noise coordinates starts afresh.
const FRESH: f32 = 1.3;
/// Extinction for each metre that a full texel stands for.
pub const FULL: f32 = 6.0;

/// Dust that gets into the air in one step.
pub struct Puff {
    pub at: Vec3,
    pub v: Vec3,
    pub radius: f32,
    /// Extinction times volume: square metres it can hide.
    pub much: f32,
    /// 0 lime and plaster, 1 brick.
    pub red: f32,
}

/// What the pieces of the house do in each cell: volume in it and that times speed.
pub struct Load {
    pub fill: Vec<f32>,
    pub push: Vec<Vec3>,
}

impl Load {
    pub fn new() -> Self {
        Self { fill: vec![0.0; CELLS], push: vec![Vec3::ZERO; CELLS] }
    }
    pub fn clear(&mut self) {
        self.fill.fill(0.0);
        self.push.fill(Vec3::ZERO);
    }
    pub fn add(&mut self, at: Vec3, volume: f32, v: Vec3) {
        if let Some(i) = cell(at) {
            self.fill[i] += volume;
            self.push[i] += v * volume;
        }
    }
}

fn cell(p: Vec3) -> Option<usize> {
    let q = (p - LO) / H;
    let inside = q.cmpge(Vec3::ZERO).all() && q.cmplt(Vec3::new(N[0] as f32, N[1] as f32, N[2] as f32)).all();
    inside.then(|| q.x as usize + N[0] * (q.y as usize + N[1] * q.z as usize))
}

/// Fills `out`, a slab of cells for each step along z at a time, on a few threads.
fn fill<T: Send>(out: &mut [T], f: impl Fn(usize, usize, usize) -> T + Sync) {
    let slabs = N[2].div_ceil(4);
    std::thread::scope(|s| {
        for (t, part) in out.chunks_mut(LAYER * slabs).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, row) in part.chunks_exact_mut(N[0]).enumerate() {
                    let (y, z) = (j % N[1], t * slabs + j / N[1]);
                    for (x, o) in row.iter_mut().enumerate() {
                        *o = f(x, y, z);
                    }
                }
            });
        }
    });
}

trait Mix: Copy {
    fn mix(self, o: Self, t: f32) -> Self;
}
impl Mix for f32 {
    fn mix(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
}
impl Mix for Vec3 {
    fn mix(self, o: Self, t: f32) -> Self {
        self + (o - self) * t
    }
}

/// Reads between cell values; `p` in cells, value `i` stands at `i`.
fn read<T: Mix>(f: &[T], p: Vec3) -> T {
    let top = Vec3::new(N[0] as f32 - 1.001, N[1] as f32 - 1.001, N[2] as f32 - 1.001);
    let p = p.clamp(Vec3::ZERO, top);
    let (x, y, z) = (p.x as usize, p.y as usize, p.z as usize);
    let (a, b, c) = (p.x - x as f32, p.y - y as f32, p.z - z as f32);
    let i = x + N[0] * (y + N[1] * z);
    let row = |i: usize| f[i].mix(f[i + 1], a);
    let sheet = |i: usize| row(i).mix(row(i + N[0]), b);
    sheet(i).mix(sheet(i + LAYER), c)
}

pub struct Air {
    /// Speed through the low side of each cell along x, y and z.
    v: [Vec<f32>; 3],
    p: Vec<f32>,
    /// Extinction for each metre, and the part of it that is brick.
    pub dust: Vec<f32>,
    red: Vec<f32>,
    /// From each place back to where its air was when the set was fresh.
    drift: [Vec<Vec3>; 2],
    age: [f32; 2],
    solid: Vec<bool>,
}

impl Air {
    pub fn new(solid: impl Fn(Vec3) -> bool) -> Self {
        let zero = || vec![0.0f32; CELLS];
        let mut a = Self {
            v: [zero(), zero(), zero()],
            p: zero(),
            dust: zero(),
            red: zero(),
            drift: [vec![Vec3::ZERO; CELLS], vec![Vec3::ZERO; CELLS]],
            age: [0.0, FRESH * 0.5],
            solid: vec![false; CELLS],
        };
        for (i, s) in a.solid.iter_mut().enumerate() {
            *s = solid(LO + Vec3::new((i % N[0]) as f32 + 0.5, (i / N[0] % N[1]) as f32 + 0.5, (i / LAYER) as f32 + 0.5) * H);
        }
        a
    }

    /// Dust near a place, for what settles there.
    #[allow(dead_code)]
    pub fn at(&self, p: Vec3) -> f32 {
        read(&self.dust, (p - LO) / H - 0.5)
    }

    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self, dt: f32, load: &Load, puffs: &[Puff], wind: Vec3) {
        let stride = [1, N[0], LAYER];
        // new dust, with the push it comes with
        for p in puffs {
            let r = p.radius.max(H * 0.8);
            let (lo, hi) = (((p.at - r * 1.8 - LO) / H).floor(), ((p.at + r * 1.8 - LO) / H).ceil());
            let mut near = Vec::new();
            let mut sum = 0.0;
            for z in (lo.z.max(1.0) as usize)..(hi.z.clamp(1.0, N[2] as f32 - 1.0) as usize) {
                for y in (lo.y.max(1.0) as usize)..(hi.y.clamp(1.0, N[1] as f32 - 1.0) as usize) {
                    for x in (lo.x.max(1.0) as usize)..(hi.x.clamp(1.0, N[0] as f32 - 1.0) as usize) {
                        let i = x + N[0] * (y + N[1] * z);
                        let q = LO + (Vec3::new(x as f32, y as f32, z as f32) + 0.5) * H;
                        let k = (-2.0 * q.distance_squared(p.at) / (r * r)).exp();
                        if !self.solid[i] {
                            sum += k;
                            near.push((i, k));
                        }
                    }
                }
            }
            for (i, k) in near {
                let d = p.much * k / (sum * H * H * H);
                self.dust[i] = (self.dust[i] + d).min(9.0);
                self.red[i] = (self.red[i] + d * p.red).min(9.0);
                let k = k * (d * 0.8).min(0.6);
                for a in 0..3 {
                    self.v[a][i] += (p.v[a] - self.v[a][i]) * k;
                }
            }
        }
        // weight of the dust, and the pieces that drag the air along or stand in its way
        let (solid, dust) = (&self.solid, &self.dust);
        let cell_volume = H * H * H;
        for a in 0..3 {
            let old = std::mem::take(&mut self.v[a]);
            let mut new = vec![0.0f32; CELLS];
            fill(&mut new, |x, y, z| {
                let at = [x, y, z];
                let i = x + N[0] * (y + N[1] * z);
                if at[a] == 0 {
                    return old[i + stride[a]];
                }
                let j = i - stride[a];
                if solid[i] || solid[j] {
                    return 0.0;
                }
                let mut v = old[i];
                if a == 1 {
                    v -= dt * 1.15 * (dust[i] + dust[j]).min(5.0);
                }
                let f = load.fill[i] + load.fill[j];
                if f > 1e-6 {
                    let own = (load.push[i][a] + load.push[j][a]) / f;
                    // a wall of a cell's thickness holds nearly all of it
                    let hold = 1.0 - (-f / (2.0 * cell_volume) * 300.0 * dt).exp();
                    v += (own - v) * hold;
                }
                // a breeze over the roofs, hardly any between the houses
                let high = ((LO.y + y as f32 * H - 4.0) / 8.0).clamp(0.0, 1.0);
                v + (wind[a] * (0.25 + 0.75 * high) - v) * dt * (0.10 + 0.7 * high)
            });
            self.v[a] = new;
        }
        // air does not pile up
        let v = &self.v;
        let mut div = vec![0.0f32; CELLS];
        fill(&mut div, |x, y, z| {
            let i = x + N[0] * (y + N[1] * z);
            if solid[i] || x + 1 == N[0] || y + 1 == N[1] || z + 1 == N[2] {
                return 0.0;
            }
            v[0][i + 1] - v[0][i] + v[1][i + N[0]] - v[1][i] + v[2][i + LAYER] - v[2][i]
        });
        let mut next = vec![0.0f32; CELLS];
        for _ in 0..32 {
            let p = &self.p;
            fill(&mut next, |x, y, z| {
                let i = x + N[0] * (y + N[1] * z);
                if x == 0 || y == 0 || z == 0 || x + 1 == N[0] || y + 1 == N[1] || z + 1 == N[2] || solid[i] {
                    return 0.0;
                }
                let own = p[i];
                let q = |j: usize| if solid[j] { own } else { p[j] };
                (q(i - 1) + q(i + 1) + q(i - N[0]) + q(i + N[0]) + q(i - LAYER) + q(i + LAYER) - div[i]) / 6.0
            });
            std::mem::swap(&mut self.p, &mut next);
        }
        let p = &self.p;
        for a in 0..3 {
            let old = std::mem::take(&mut self.v[a]);
            let mut new = vec![0.0f32; CELLS];
            fill(&mut new, |x, y, z| {
                let i = x + N[0] * (y + N[1] * z);
                if [x, y, z][a] == 0 {
                    return old[i];
                }
                let j = i - stride[a];
                if solid[i] || solid[j] { 0.0 } else { (old[i] - p[i] + p[j]).clamp(-14.0, 14.0) }
            });
            self.v[a] = new;
        }
        // everything goes where the air goes
        let v = &self.v;
        let k = dt / H;
        let speed = |q: Vec3| Vec3::new(read(&v[0], q + Vec3::X * 0.5), read(&v[1], q + Vec3::Y * 0.5), read(&v[2], q + Vec3::Z * 0.5));
        let back = |q: Vec3| {
            let half = q - speed(q) * (k * 0.5);
            q - speed(half) * k
        };
        let at = |x: usize, y: usize, z: usize| Vec3::new(x as f32, y as f32, z as f32);
        let mut trace = vec![Vec3::ZERO; CELLS];
        fill(&mut trace, |x, y, z| back(at(x, y, z)));
        let trace = &trace;
        let moved: Vec<Vec<f32>> = (0..3)
            .map(|a| {
                let half = [Vec3::X, Vec3::Y, Vec3::Z][a] * 0.5;
                let mut new = vec![0.0f32; CELLS];
                fill(&mut new, |x, y, z| {
                    let i = x + N[0] * (y + N[1] * z);
                    // a face lies between two middles
                    let from = if [x, y, z][a] == 0 { trace[i] } else { (trace[i] + trace[i - stride[a]]) * 0.5 };
                    read(&v[a], from + half) * (1.0 - 0.12 * dt)
                });
                new
            })
            .collect();
        let fade = 1.0 - 0.26 * dt;
        let sink = Vec3::Y * (0.30 * k);
        for f in [&mut self.dust, &mut self.red] {
            let mut new = vec![0.0f32; CELLS];
            fill(&mut new, |x, y, z| {
                let i = x + N[0] * (y + N[1] * z);
                let edge = x == 0 || y == 0 || z == 0 || x + 1 == N[0] || y + 1 == N[1] || z + 1 == N[2];
                if edge || solid[i] { 0.0 } else { (read(f, trace[i] + sink) * fade - 0.03 * dt).max(0.0) }
            });
            *f = new;
        }
        for (d, age) in self.drift.iter_mut().zip(&mut self.age) {
            *age += dt;
            if *age >= FRESH {
                *age -= FRESH;
                d.fill(Vec3::ZERO);
            } else {
                let mut new = vec![Vec3::ZERO; CELLS];
                fill(&mut new, |x, y, z| {
                    let i = x + N[0] * (y + N[1] * z);
                    read(d, trace[i]) + (trace[i] - at(x, y, z)) * H
                });
                *d = new;
            }
        }
        let [a, b, c]: [Vec<f32>; 3] = moved.try_into().unwrap_or_else(|_| unreachable!("three axes"));
        self.v = [a, b, c];
    }

    /// Light that comes down to each cell from direction `d`.
    fn shine(&self, d: Vec3, thick: f32) -> Vec<f32> {
        let (sx, sz, long) = (d.x / d.y, d.z / d.y, thick * H / d.y);
        let mut t = vec![1.0f32; CELLS];
        for y in (0..N[1] - 1).rev() {
            for z in 0..N[2] {
                for x in 0..N[0] {
                    let (fx, fz) = (x as f32 + sx, z as f32 + sz);
                    let i = x + N[0] * (y + N[1] * z);
                    let mut from = 1.0;
                    if fx >= 0.0 && fz >= 0.0 && fx < N[0] as f32 - 1.0 && fz < N[2] as f32 - 1.0 {
                        let (x0, z0) = (fx as usize, fz as usize);
                        let (a, b) = (fx - x0 as f32, fz - z0 as f32);
                        let j = x0 + N[0] * (y + 1 + N[1] * z0);
                        from = t[j].mix(t[j + 1], a).mix(t[j + LAYER].mix(t[j + LAYER + 1], a), b);
                    }
                    t[i] = from * (-self.dust[i] * long).exp();
                }
            }
        }
        t
    }

    /// Three volumes of 4 bytes a cell: dust, sun, sky and share of brick; then the two sets of
    /// noise coordinates. The last number is how much the second set counts.
    pub fn volumes(&self, sun: Vec3) -> (Vec<u8>, f32) {
        let light = self.shine(sun, 0.7);
        let dirs = [Vec3::Y, Vec3::new(0.7, 0.7, 0.0), Vec3::new(-0.7, 0.7, 0.0), Vec3::new(0.0, 0.7, 0.7), Vec3::new(0.0, 0.7, -0.7)];
        let sky: Vec<Vec<f32>> = std::thread::scope(|s| {
            let jobs: Vec<_> = dirs.iter().map(|d| s.spawn(|| self.shine(*d, 0.45))).collect();
            jobs.into_iter().filter_map(|j| j.join().ok()).collect()
        });
        let byte = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        let mut out = Vec::with_capacity(CELLS * 12);
        for i in 0..CELLS {
            let d = self.dust[i];
            let up = sky.iter().map(|s| s[i]).sum::<f32>() / sky.len().max(1) as f32;
            out.extend([byte((d / FULL).sqrt()), byte(light[i]), byte(up), byte(self.red[i] / d.max(1e-4))]);
        }
        for d in &self.drift {
            for v in d {
                out.extend([v.x, v.y, v.z, 0.0].map(|x| ((x / 4.0).clamp(-1.0, 1.0) * 127.0) as i8 as u8));
            }
        }
        let weight = |age: f32| 1.0 - (age / FRESH * 2.0 - 1.0).abs();
        let (a, b) = (weight(self.age[0]), weight(self.age[1]));
        (out, b / (a + b).max(1e-3))
    }
}
