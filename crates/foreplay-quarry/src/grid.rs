// SPDX-License-Identifier: MPL-2.0
//! A dense grid of signed distances (metres, positive in the air), and the passes that work on it.

use bevy_math::Vec3;

#[derive(Clone, Debug)]
pub struct Grid {
    pub n: [usize; 3],
    pub origin: Vec3,
    /// Edge of a cell, metres.
    pub h: f32,
    pub v: Vec<f32>,
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().min(16))
}

/// Run `f(z, slice)` over the z layers of `v`, `layer` values each, on all cores.
pub fn layers<T: Send>(v: &mut [T], layer: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let count = v.len() / layer;
    let per = count.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (c, part) in v.chunks_mut(per * layer).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (k, l) in part.chunks_mut(layer).enumerate() {
                    f(c * per + k, l);
                }
            });
        }
    });
}

impl Grid {
    #[must_use]
    pub fn new(lo: Vec3, hi: Vec3, h: f32) -> Self {
        let s = ((hi - lo) / h).ceil();
        let n = [s.x as usize + 1, s.y as usize + 1, s.z as usize + 1];
        Self {
            n,
            origin: lo,
            h,
            v: vec![0.0; n[0] * n[1] * n[2]],
        }
    }
    #[must_use]
    pub fn at(&self, x: usize, y: usize, z: usize) -> f32 {
        self.v[x + self.n[0] * (y + self.n[1] * z)]
    }
    #[must_use]
    pub fn point(&self, x: usize, y: usize, z: usize) -> Vec3 {
        self.origin + Vec3::new(x as f32, y as f32, z as f32) * self.h
    }
    /// Place of the value at an index.
    #[must_use]
    pub fn place(&self, i: usize) -> Vec3 {
        let [nx, ny, _] = self.n;
        self.point(i % nx, i / nx % ny, i / (nx * ny))
    }
    /// The box around the rock.
    #[must_use]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for (i, _) in self.v.iter().enumerate().filter(|(_, d)| **d < 0.0) {
            let p = self.place(i);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        (lo, hi)
    }
    /// Air on the border, so the skin is closed.
    pub fn close(&mut self) {
        let [nx, ny, nz] = self.n;
        let e = self.h * 0.5;
        for (i, d) in self.v.iter_mut().enumerate() {
            let (x, y, z) = (i % nx, i / nx % ny, i / (nx * ny));
            if x < 2 || y < 2 || z < 2 || x + 2 >= nx || y + 2 >= ny || z + 2 >= nz {
                *d = d.max(e);
            }
        }
    }
    /// Rewrite every value from its place, index and old value.
    pub fn update(&mut self, f: impl Fn(Vec3, usize, f32) -> f32 + Sync) {
        let (n, o, h) = (self.n, self.origin, self.h);
        layers(&mut self.v, n[0] * n[1], |z, l| {
            for y in 0..n[1] {
                for x in 0..n[0] {
                    let k = x + n[0] * y;
                    let p = o + Vec3::new(x as f32, y as f32, z as f32) * h;
                    l[k] = f(p, k + z * n[0] * n[1], l[k]);
                }
            }
        });
    }
    /// Trilinear value; the nearest edge value outside the grid.
    #[must_use]
    pub fn sample(&self, p: Vec3) -> f32 {
        self.sample_of(&self.v, p)
    }
    /// The same for another field on this grid.
    #[must_use]
    pub fn sample_of(&self, v: &[f32], p: Vec3) -> f32 {
        let q = (p - self.origin) / self.h;
        let mut i = [0usize; 3];
        let mut t = [0f32; 3];
        for a in 0..3 {
            let c = q[a].clamp(0.0, (self.n[a] - 1) as f32);
            i[a] = (c as usize).min(self.n[a] - 2);
            t[a] = c - i[a] as f32;
        }
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let e = |y: usize, z: usize| {
            let k = i[0] + self.n[0] * (i[1] + y + self.n[1] * (i[2] + z));
            l(v[k], v[k + 1], t[0])
        };
        l(l(e(0, 0), e(1, 0), t[1]), l(e(0, 1), e(1, 1), t[1]), t[2])
    }
    /// Direction of steepest rise at a grid point, length 1 (or 0 on the border).
    #[must_use]
    pub fn slope(&self, i: usize) -> Vec3 {
        let [nx, ny, nz] = self.n;
        let (x, y, z) = (i % nx, i / nx % ny, i / (nx * ny));
        if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
            return Vec3::ZERO;
        }
        let v = &self.v;
        Vec3::new(
            v[i + 1] - v[i - 1],
            v[i + nx] - v[i - nx],
            v[i + nx * ny] - v[i - nx * ny],
        )
        .normalize_or_zero()
    }
    #[must_use]
    pub fn gradient(&self, p: Vec3) -> Vec3 {
        let h = self.h * 0.75;
        let d = |a: Vec3| self.sample(p + a * h) - self.sample(p - a * h);
        Vec3::new(d(Vec3::X), d(Vec3::Y), d(Vec3::Z)) / (2.0 * h)
    }
    /// How much of the neighbourhood of each cell is rock, 0..1, averaged over about `radius`
    /// metres. A flat face gives one half, an edge a quarter, a corner an eighth, a crack more
    /// than a half.
    #[must_use]
    pub fn solid(&self, radius: f32) -> Vec<f32> {
        let k = 1.0 / self.h;
        let mut o: Vec<f32> = self
            .v
            .iter()
            .map(|d| (0.5 - d * k).clamp(0.0, 1.0))
            .collect();
        // two box passes an axis are close to a round falloff
        let r = ((radius * k * 0.62).round() as usize).max(1);
        for axis in 0..3 {
            for _ in 0..2 {
                self.blur(&mut o, axis, r);
            }
        }
        o
    }
    fn blur(&self, v: &mut Vec<f32>, axis: usize, r: usize) {
        let [nx, ny, nz] = self.n;
        let line = |src: &dyn Fn(usize) -> f32, n: usize, put: &mut dyn FnMut(usize, f32)| {
            // air beyond the grid
            let g = |i: isize| {
                if i < 0 || i >= n as isize {
                    0.0
                } else {
                    f64::from(src(i as usize))
                }
            };
            let r = r as isize;
            let w = 1.0 / (2 * r + 1) as f64;
            let mut s: f64 = (-r..=r).map(&g).sum();
            for i in 0..n as isize {
                put(i as usize, (s * w) as f32);
                s += g(i + r + 1) - g(i - r);
            }
        };
        let src = std::mem::take(v);
        let mut out = vec![0.0; src.len()];
        if axis == 2 {
            // work on layers of constant y, then put them back
            let mut t = vec![0.0; src.len()];
            layers(&mut t, nx * nz, |y, l| {
                for x in 0..nx {
                    line(&|z| src[x + nx * (y + ny * z)], nz, &mut |z, q| {
                        l[x + nx * z] = q;
                    });
                }
            });
            layers(&mut out, nx * ny, |z, l| {
                for y in 0..ny {
                    let a = nx * (z + nz * y);
                    l[nx * y..nx * (y + 1)].copy_from_slice(&t[a..a + nx]);
                }
            });
        } else {
            layers(&mut out, nx * ny, |z, l| {
                let s = &src[z * nx * ny..(z + 1) * nx * ny];
                if axis == 0 {
                    for y in 0..ny {
                        line(&|x| s[x + nx * y], nx, &mut |x, q| l[x + nx * y] = q);
                    }
                } else {
                    for x in 0..nx {
                        line(&|y| s[x + nx * y], ny, &mut |y, q| l[x + nx * y] = q);
                    }
                }
            });
        }
        *v = out;
    }
    /// A grid of cells three times as wide. Pits and hairline cracks are averaged away.
    #[must_use]
    pub fn third(&self) -> Self {
        let n = self.n.map(|n| n.div_ceil(3) + 2);
        let mut g = Self {
            n,
            origin: self.origin - Vec3::splat(2.0 * self.h),
            h: self.h * 3.0,
            v: vec![0.0; n[0] * n[1] * n[2]],
        };
        g.update(|_, i, _| {
            let c = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])].map(|c| 3 * c as isize - 2);
            let mut s = 0.0;
            for k in 0..27 {
                let d = [k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1];
                let q: [usize; 3] = std::array::from_fn(|a| {
                    (c[a] + d[a]).clamp(0, self.n[a] as isize - 1) as usize
                });
                // the near skin only, or a deep crack would weigh too much
                s += self.at(q[0], q[1], q[2]).clamp(-3.0 * self.h, 3.0 * self.h);
            }
            s / 27.0
        });
        g
    }
    /// Keep only the largest solid body, so nothing floats: chips and cracks can cut slivers off.
    pub fn keep_largest(&mut self) {
        let [nx, ny, nz] = self.n;
        let mut label = vec![0u32; self.v.len()];
        let (mut best, mut best_n, mut next) = (0, 0usize, 0);
        let mut stack = Vec::new();
        for s in 0..self.v.len() {
            if self.v[s] >= 0.0 || label[s] != 0 {
                continue;
            }
            next += 1;
            let mut count = 0;
            label[s] = next;
            stack.push(s);
            while let Some(k) = stack.pop() {
                count += 1;
                let (x, y, z) = (k % nx, k / nx % ny, k / (nx * ny));
                let mut go = |ok: bool, q: usize| {
                    if ok && self.v[q] < 0.0 && label[q] == 0 {
                        label[q] = next;
                        stack.push(q);
                    }
                };
                go(x > 0, k.wrapping_sub(1));
                go(x + 1 < nx, k + 1);
                go(y > 0, k.wrapping_sub(nx));
                go(y + 1 < ny, k + nx);
                go(z > 0, k.wrapping_sub(nx * ny));
                go(z + 1 < nz, k + nx * ny);
            }
            if count > best_n {
                (best, best_n) = (next, count);
            }
        }
        for (v, l) in self.v.iter_mut().zip(label) {
            if *v < 0.0 && l != best {
                *v = -*v;
            }
        }
    }
}
