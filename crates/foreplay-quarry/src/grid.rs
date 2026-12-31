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
        let [nx, ny, nz] = self.n;
        let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let mut idx = 0usize;
        for z in 0..nz {
            let pz = self.origin.z + z as f32 * self.h;
            for y in 0..ny {
                let py = self.origin.y + y as f32 * self.h;
                for x in 0..nx {
                    if self.v[idx] < 0.0 {
                        let p = Vec3::new(self.origin.x + x as f32 * self.h, py, pz);
                        lo = lo.min(p);
                        hi = hi.max(p);
                    }
                    idx += 1;
                }
            }
        }
        (lo, hi)
    }
    /// Air on the border, so the skin is closed.
    pub fn close(&mut self) {
        let [nx, ny, nz] = self.n;
        let e = self.h * 0.5;
        let nxy = nx * ny;
        for z in 0..nz {
            let z_edge = z < 2 || z + 2 >= nz;
            let z_off = z * nxy;
            if z_edge {
                for d in &mut self.v[z_off..z_off + nxy] {
                    *d = d.max(e);
                }
                continue;
            }
            for y in 0..ny {
                let y_off = z_off + y * nx;
                if y < 2 || y + 2 >= ny {
                    for d in &mut self.v[y_off..y_off + nx] {
                        *d = d.max(e);
                    }
                } else {
                    for x in 0..2.min(nx) {
                        self.v[y_off + x] = self.v[y_off + x].max(e);
                    }
                    for x in nx.saturating_sub(2)..nx {
                        self.v[y_off + x] = self.v[y_off + x].max(e);
                    }
                }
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
        sample_raw(v, self.n, self.origin, self.h, p)
    }
    /// Direction of steepest rise at a grid point, length 1 (or 0 on the border).
    #[must_use]
    pub fn slope(&self, i: usize) -> Vec3 {
        slope_in(&self.v, self.n, i)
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
        let mut out = vec![0.0f32; self.v.len()];
        let mut tmp = vec![0.0f32; self.v.len()];
        self.solid_into(radius, &mut out, &mut tmp);
        out
    }

    /// Reusable-buffer version of [`Grid::solid`]. Fuses `clamp + 2x blur_x + 2x blur_y` inside
    /// L2-resident per-layer scratch buffers, then streams `2x blur_z` with zero transpose.
    pub(crate) fn solid_into(&self, radius: f32, out: &mut Vec<f32>, tmp: &mut Vec<f32>) {
        let len = self.v.len();
        out.resize(len, 0.0);
        tmp.resize(len, 0.0);
        let [nx, ny, _] = self.n;
        let nxy = nx * ny;
        let k = 1.0 / self.h;
        let r = ((radius * k * 0.62).round() as usize).max(1);
        let src = &self.v;
        // Pass 1: fuse clamp + 2x blur_x + 2x blur_y per z-layer in L2-resident scratch.
        layers(tmp, nxy, |z, out_z| {
            let z_src = &src[z * nxy..(z + 1) * nxy];
            let mut scratch = vec![0.0f32; nxy];
            let mut sum = vec![0.0f64; nx];
            for (dst, &d) in scratch.iter_mut().zip(z_src) {
                *dst = (0.5 - d * k).clamp(0.0, 1.0);
            }
            blur_x_slice(&scratch, out_z, nx, ny, r);
            blur_x_slice(out_z, &mut scratch, nx, ny, r);
            blur_y_slice(&scratch, out_z, nx, ny, r, &mut sum);
            blur_y_slice(out_z, &mut scratch, nx, ny, r, &mut sum);
            out_z.copy_from_slice(&scratch);
        });
        // Pass 2: 2x z-axis box blur streaming sequentially through L2-resident layer sums.
        blur_z(tmp, out, self.n, r);
        blur_z(out, tmp, self.n, r);
        std::mem::swap(out, tmp);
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

/// Trilinear sample of raw scalar buffer `v` on grid `(n, origin, h)`.
#[inline]
pub(crate) fn sample_raw(v: &[f32], n: [usize; 3], origin: Vec3, h: f32, p: Vec3) -> f32 {
    let q = (p - origin) / h;
    let mut i = [0usize; 3];
    let mut t = [0f32; 3];
    for a in 0..3 {
        let c = q[a].clamp(0.0, (n[a] - 1) as f32);
        i[a] = (c as usize).min(n[a] - 2);
        t[a] = c - i[a] as f32;
    }
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let e = |y: usize, z: usize| {
        let k = i[0] + n[0] * (i[1] + y + n[1] * (i[2] + z));
        lerp(v[k], v[k + 1], t[0])
    };
    lerp(
        lerp(e(0, 0), e(1, 0), t[1]),
        lerp(e(0, 1), e(1, 1), t[1]),
        t[2],
    )
}

/// Direction of steepest rise in raw SDF buffer `v` at flat index `i` (length 1, or 0 on border).
#[inline]
pub(crate) fn slope_in(v: &[f32], n: [usize; 3], i: usize) -> Vec3 {
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    let z = i / nxy;
    let rem = i - z * nxy;
    let y = rem / nx;
    let x = rem - y * nx;
    if x == 0 || y == 0 || z == 0 || x + 1 == nx || y + 1 == ny || z + 1 == nz {
        return Vec3::ZERO;
    }
    Vec3::new(
        v[i + 1] - v[i - 1],
        v[i + nx] - v[i - nx],
        v[i + nxy] - v[i - nxy],
    )
    .normalize_or_zero()
}

fn blur_x_slice(src: &[f32], dst: &mut [f32], nx: usize, ny: usize, r: usize) {
    let w = 1.0 / (2 * r + 1) as f64;
    let init_end = r.min(nx - 1);
    let mid_end = nx.saturating_sub(r + 1);
    for y in 0..ny {
        let row = &src[y * nx..(y + 1) * nx];
        let out = &mut dst[y * nx..(y + 1) * nx];
        let mut s = 0.0f64;
        for &val in &row[..=init_end] {
            s += f64::from(val);
        }
        if r < mid_end {
            for x in 0..r {
                out[x] = (s * w) as f32;
                s += f64::from(row[x + r + 1]);
            }
            for x in r..mid_end {
                out[x] = (s * w) as f32;
                s += f64::from(row[x + r + 1]) - f64::from(row[x - r]);
            }
            for x in mid_end..nx {
                out[x] = (s * w) as f32;
                s -= f64::from(row[x - r]);
            }
        } else {
            for x in 0..nx {
                out[x] = (s * w) as f32;
                if x + r + 1 < nx {
                    s += f64::from(row[x + r + 1]);
                }
                if x >= r {
                    s -= f64::from(row[x - r]);
                }
            }
        }
    }
}

fn blur_y_slice(
    src: &[f32],
    dst: &mut [f32],
    nx: usize,
    ny: usize,
    r: usize,
    sum: &mut [f64],
) {
    let w = 1.0 / (2 * r + 1) as f64;
    sum.fill(0.0);
    let init_end = r.min(ny - 1);
    for y in 0..=init_end {
        let row = &src[y * nx..(y + 1) * nx];
        for x in 0..nx {
            sum[x] += f64::from(row[x]);
        }
    }
    let mid_end = ny.saturating_sub(r + 1);
    if r < mid_end {
        for y in 0..r {
            let out = &mut dst[y * nx..(y + 1) * nx];
            let add = &src[(y + r + 1) * nx..(y + r + 2) * nx];
            for x in 0..nx {
                out[x] = (sum[x] * w) as f32;
                sum[x] += f64::from(add[x]);
            }
        }
        for y in r..mid_end {
            let out = &mut dst[y * nx..(y + 1) * nx];
            let add = &src[(y + r + 1) * nx..(y + r + 2) * nx];
            let sub = &src[(y - r) * nx..(y - r + 1) * nx];
            for x in 0..nx {
                out[x] = (sum[x] * w) as f32;
                sum[x] += f64::from(add[x]) - f64::from(sub[x]);
            }
        }
        for y in mid_end..ny {
            let out = &mut dst[y * nx..(y + 1) * nx];
            let sub = &src[(y - r) * nx..(y - r + 1) * nx];
            for x in 0..nx {
                out[x] = (sum[x] * w) as f32;
                sum[x] -= f64::from(sub[x]);
            }
        }
    } else {
        for y in 0..ny {
            let out = &mut dst[y * nx..(y + 1) * nx];
            for x in 0..nx {
                out[x] = (sum[x] * w) as f32;
            }
            if y + r + 1 < ny {
                let add = &src[(y + r + 1) * nx..(y + r + 2) * nx];
                for x in 0..nx {
                    sum[x] += f64::from(add[x]);
                }
            }
            if y >= r {
                let sub = &src[(y - r) * nx..(y - r + 1) * nx];
                for x in 0..nx {
                    sum[x] -= f64::from(sub[x]);
                }
            }
        }
    }
}

/// Separable box blur along z (air = 0 outside the grid), chunked so reads and writes stream
/// sequentially through an L2-resident layer sum with zero transpose.
fn blur_z(src: &[f32], dst: &mut [f32], n: [usize; 3], r: usize) {
    let [nx, ny, nz] = n;
    let nxy = nx * ny;
    let w = 1.0 / (2 * r + 1) as f64;
    let n_chunks = (nz / (r.max(1) * 4)).clamp(1, threads());
    let per = nz.div_ceil(n_chunks).max(1);
    std::thread::scope(|sc| {
        for (c, part) in dst.chunks_mut(per * nxy).enumerate() {
            let z0 = c * per;
            let z_len = part.len() / nxy;
            let z1 = z0 + z_len;
            sc.spawn(move || {
                let mut sum = vec![0.0f64; nxy];
                let init_end = (z0 + r).min(nz - 1);
                let init_start = z0.saturating_sub(r);
                for z in init_start..=init_end {
                    let sl = &src[z * nxy..(z + 1) * nxy];
                    for k in 0..nxy {
                        sum[k] += f64::from(sl[k]);
                    }
                }
                for (dz, z) in (z0..z1).enumerate() {
                    let out = &mut part[dz * nxy..(dz + 1) * nxy];
                    for k in 0..nxy {
                        out[k] = (sum[k] * w) as f32;
                    }
                    if z + r + 1 < nz {
                        let add = &src[(z + r + 1) * nxy..(z + r + 2) * nxy];
                        for k in 0..nxy {
                            sum[k] += f64::from(add[k]);
                        }
                    }
                    if z >= r {
                        let sub = &src[(z - r) * nxy..(z - r + 1) * nxy];
                        for k in 0..nxy {
                            sum[k] -= f64::from(sub[k]);
                        }
                    }
                }
            });
        }
    });
}
