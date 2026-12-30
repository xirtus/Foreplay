// SPDX-License-Identifier: MPL-2.0
//! Heavy cloth over people. A garment is cut as a loose shape around someone standing with arms
//! a little away from the body; then they take their pose and the cloth falls with them.

use crate::figure::{Joints, Stance, pose};
use crate::stage::normals;
use bevy_math::{Vec3, Vec3A, vec3};
use foreplay_people::{Person, PersonError};
use std::collections::HashMap;

/// Reusable scratch buffers for [`Near::rebuild`].
#[derive(Default)]
struct NearScratch {
    slots: Vec<u32>,
    fill: Vec<u32>,
}

/// Points in cells of one size.
#[derive(Debug, Default)]
pub struct Near {
    size: f32,
    inv_size: f32,
    mask: usize,
    start: Vec<u32>,
    items: Vec<u32>,
    pos: Vec<Vec3A>,
}

impl Near {
    #[inline]
    fn slot(&self, x: i32, y: i32, z: i32) -> usize {
        let h = (x.wrapping_mul(73_856_093)) ^ (y.wrapping_mul(19_349_663)) ^ (z.wrapping_mul(83_492_791));
        h as u32 as usize & self.mask
    }
    /// Sorts points into cells.
    #[must_use]
    pub fn new(at: &[Vec3], size: f32) -> Self {
        let mut s = Self::default();
        let mut scratch = NearScratch::default();
        s.rebuild(at, size, &mut scratch);
        s
    }
    fn rebuild(&mut self, at: &[Vec3], size: f32, scratch: &mut NearScratch) {
        if at.is_empty() || !size.is_finite() || size <= 0.0 {
            self.size = if size.is_finite() && size > 0.0 { size } else { 0.0 };
            self.inv_size = if self.size > 0.0 { 1.0 / self.size } else { 0.0 };
            self.mask = 0;
            self.start.clear();
            self.items.clear();
            self.pos.clear();
            return;
        }
        let buckets = (at.len().max(16) * 2).next_power_of_two();
        self.size = size;
        self.inv_size = 1.0 / size;
        self.mask = buckets - 1;
        self.start.clear();
        self.start.resize(buckets + 1, 0);
        scratch.slots.clear();
        scratch.slots.reserve(at.len());
        let mut valid = 0usize;
        for &p in at {
            let q = Vec3A::from(p) * self.inv_size;
            if q.is_finite() {
                let [x, y, z] = q.floor().to_array().map(|v| v as i32);
                let k = self.slot(x, y, z);
                scratch.slots.push(k as u32);
                self.start[k + 1] += 1;
                valid += 1;
            } else {
                scratch.slots.push(u32::MAX);
            }
        }
        self.items.resize(valid, 0);
        self.pos.resize(valid, Vec3A::ZERO);
        for i in 1..self.start.len() {
            self.start[i] += self.start[i - 1];
        }
        scratch.fill.clear();
        scratch.fill.extend_from_slice(&self.start);
        for (i, &k) in scratch.slots.iter().enumerate() {
            if k == u32::MAX {
                continue;
            }
            let dst = &mut scratch.fill[k as usize];
            let idx = *dst as usize;
            self.items[idx] = i as u32;
            self.pos[idx] = Vec3A::from(at[i]);
            *dst += 1;
        }
    }
    /// Rebuilds the spatial grid in place from `Vec3A` positions, storing bucket-sorted `pos` for
    /// cache-contiguous L1 queries.
    fn rebuild_a(&mut self, at: &[Vec3A], size: f32, scratch: &mut NearScratch) {
        if at.is_empty() || !size.is_finite() || size <= 0.0 {
            self.size = if size.is_finite() && size > 0.0 { size } else { 0.0 };
            self.inv_size = if self.size > 0.0 { 1.0 / self.size } else { 0.0 };
            self.mask = 0;
            self.start.clear();
            self.items.clear();
            self.pos.clear();
            return;
        }
        let buckets = (at.len().max(16) * 2).next_power_of_two();
        self.size = size;
        self.inv_size = 1.0 / size;
        self.mask = buckets - 1;
        self.start.clear();
        self.start.resize(buckets + 1, 0);
        scratch.slots.clear();
        scratch.slots.reserve(at.len());
        let mut valid = 0usize;
        for &p in at {
            let q = p * self.inv_size;
            if q.is_finite() {
                let [x, y, z] = q.floor().to_array().map(|v| v as i32);
                let k = self.slot(x, y, z);
                scratch.slots.push(k as u32);
                self.start[k + 1] += 1;
                valid += 1;
            } else {
                scratch.slots.push(u32::MAX);
            }
        }
        self.items.resize(valid, 0);
        self.pos.resize(valid, Vec3A::ZERO);
        for i in 1..self.start.len() {
            self.start[i] += self.start[i - 1];
        }
        scratch.fill.clear();
        scratch.fill.extend_from_slice(&self.start);
        for (i, &k) in scratch.slots.iter().enumerate() {
            if k == u32::MAX {
                continue;
            }
            let dst = &mut scratch.fill[k as usize];
            let idx = *dst as usize;
            self.items[idx] = i as u32;
            self.pos[idx] = at[i];
            *dst += 1;
        }
    }
    /// Calls for every point in the cells round `p` (some may be further than a cell away).
    pub fn each(&self, p: Vec3, mut f: impl FnMut(u32)) {
        if self.start.len() <= 1 || self.items.is_empty() || self.inv_size == 0.0 || !p.is_finite() {
            return;
        }
        let q = Vec3A::from(p) * self.inv_size;
        if !q.is_finite() {
            return;
        }
        let [x, y, z] = q.floor().to_array().map(|v| v as i32);
        for dx in -1..=1 {
            let Some(i) = x.checked_add(dx) else { continue };
            for dy in -1..=1 {
                let Some(j) = y.checked_add(dy) else { continue };
                for dz in -1..=1 {
                    let Some(k) = z.checked_add(dz) else { continue };
                    let s = self.slot(i, j, k);
                    let a = self.start[s] as usize;
                    let b = self.start[s + 1] as usize;
                    for &idx in &self.items[a..b] {
                        f(idx);
                    }
                }
            }
        }
    }
    /// The nearest point within a cell's size.
    #[must_use]
    pub fn nearest(&self, at: &[Vec3], p: Vec3) -> Option<u32> {
        if self.start.len() <= 1 || self.items.is_empty() || self.inv_size == 0.0 || !p.is_finite() {
            return None;
        }
        let mut best = (self.size * self.size, None);
        self.each(p, |i| {
            let d = at[i as usize].distance_squared(p);
            if d < best.0 {
                best = (d, Some(i));
            }
        });
        best.1
    }
    /// Cache-contiguous nearest lookup using bucket-sorted `self.pos` with exact center-first
    /// slab pruning (skips any neighbor cell proven farther than the current best squared distance).
    #[inline]
    fn nearest_within_a(&self, p: Vec3A, max_dist_sq: f32) -> Option<(u32, f32)> {
        if self.start.len() <= 1 || self.items.is_empty() || self.inv_size == 0.0 || !p.is_finite() {
            return None;
        }
        let q = p * self.inv_size;
        if !q.is_finite() {
            return None;
        }
        let mut best_sq = max_dist_sq.min(self.size * self.size);
        let mut best_slot = usize::MAX;
        let c = q.floor();
        let frac = q - c;
        let [x, y, z] = c.to_array().map(|v| v as i32);
        let inv_sq = self.inv_size * self.inv_size;

        // Check the center cell first so `best_sq` shrinks before testing any of the 26 neighbors.
        {
            let s = self.slot(x, y, z);
            let a = self.start[s] as usize;
            let b = self.start[s + 1] as usize;
            for slot in a..b {
                let d = self.pos[slot].distance_squared(p);
                if d < best_sq {
                    best_sq = d;
                    best_slot = slot;
                }
            }
        }
        let fx = frac.x;
        let fy = frac.y;
        let fz = frac.z;
        let dx_s = [(-1i32, fx * fx), (0, 0.0), (1, (1.0 - fx) * (1.0 - fx))];
        let dy_s = [(-1i32, fy * fy), (0, 0.0), (1, (1.0 - fy) * (1.0 - fy))];
        let dz_s = [(-1i32, fz * fz), (0, 0.0), (1, (1.0 - fz) * (1.0 - fz))];

        let mut r_cell_sq = best_sq * inv_sq;
        for &(dx, dx2) in &dx_s {
            if dx2 >= r_cell_sq {
                continue;
            }
            let Some(nx) = x.checked_add(dx) else { continue };
            let hx = nx.wrapping_mul(73_856_093);
            for &(dy, dy2) in &dy_s {
                let dxy2 = dx2 + dy2;
                if dxy2 >= r_cell_sq {
                    continue;
                }
                let Some(ny) = y.checked_add(dy) else { continue };
                let hxy = hx ^ ny.wrapping_mul(19_349_663);
                for &(dz, dz2) in &dz_s {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    if dxy2 + dz2 >= r_cell_sq {
                        continue;
                    }
                    let Some(nz) = z.checked_add(dz) else { continue };
                    let s = (hxy ^ nz.wrapping_mul(83_492_791)) as u32 as usize & self.mask;
                    let a = self.start[s] as usize;
                    let b = self.start[s + 1] as usize;
                    for slot in a..b {
                        let d = self.pos[slot].distance_squared(p);
                        if d < best_sq {
                            best_sq = d;
                            best_slot = slot;
                            r_cell_sq = best_sq * inv_sq;
                        }
                    }
                }
            }
        }
        (best_slot != usize::MAX).then(|| (self.items[best_slot], best_sq))
    }
    /// Cache-contiguous neighbor scan for self-collision pairs `(i, j)` with `j > i`, pruning
    /// corner/edge cells outside the exact radius-1 sphere around `p`.
    #[inline]
    fn push_self_pairs(&self, i: usize, p: Vec3A, r_sq: f32, cut: &[Vec3A], out: &mut Vec<(u32, u32)>) {
        if self.start.len() <= 1 || self.items.is_empty() || self.inv_size == 0.0 || !p.is_finite() {
            return;
        }
        let q = p * self.inv_size;
        if !q.is_finite() {
            return;
        }
        let i32_idx = i as u32;
        let cut_i = cut[i];
        let cut_min_sq = 6.0 * r_sq;
        let c = q.floor();
        let frac = q - c;
        let [x, y, z] = c.to_array().map(|v| v as i32);
        let fx = frac.x;
        let fy = frac.y;
        let fz = frac.z;
        let dx_s = [(-1i32, fx * fx), (0, 0.0), (1, (1.0 - fx) * (1.0 - fx))];
        let dy_s = [(-1i32, fy * fy), (0, 0.0), (1, (1.0 - fy) * (1.0 - fy))];
        let dz_s = [(-1i32, fz * fz), (0, 0.0), (1, (1.0 - fz) * (1.0 - fz))];

        for &(dx, dx2) in &dx_s {
            let Some(nx) = x.checked_add(dx) else { continue };
            let hx = nx.wrapping_mul(73_856_093);
            for &(dy, dy2) in &dy_s {
                let dxy2 = dx2 + dy2;
                if dxy2 >= 1.0 {
                    continue;
                }
                let Some(ny) = y.checked_add(dy) else { continue };
                let hxy = hx ^ ny.wrapping_mul(19_349_663);
                for &(dz, dz2) in &dz_s {
                    if dxy2 + dz2 >= 1.0 {
                        continue;
                    }
                    let Some(nz) = z.checked_add(dz) else { continue };
                    let s = (hxy ^ nz.wrapping_mul(83_492_791)) as u32 as usize & self.mask;
                    let a = self.start[s] as usize;
                    let b = self.start[s + 1] as usize;
                    for (&j, &pos_j) in self.items[a..b].iter().zip(&self.pos[a..b]) {
                        if j > i32_idx && pos_j.distance_squared(p) < r_sq && cut_i.distance_squared(cut[j as usize]) > cut_min_sq {
                            out.push((i32_idx, j));
                        }
                    }
                }
            }
        }
    }
}

/// Smooth normals of `Vec3A` positions, reusing `out`.
fn normals_into_a(at: &[Vec3A], tris: &[[u32; 3]], out: &mut Vec<Vec3A>) {
    out.clear();
    out.resize(at.len(), Vec3A::ZERO);
    let len = at.len();
    for t in tris {
        let [i0, i1, i2] = t.map(|i| i as usize);
        if i0 >= len || i1 >= len || i2 >= len {
            continue;
        }
        let a = at[i0];
        let f = (at[i1] - a).cross(at[i2] - a);
        out[i0] += f;
        out[i1] += f;
        out[i2] += f;
    }
    for n in out.iter_mut() {
        *n = n.normalize_or(Vec3A::Y);
    }
}

/// A round bar that may be thicker at one end.
pub type Bar = (Vec3, f32, Vec3, f32);

/// Precomputed capsule bar for fast field evaluation.
#[derive(Clone, Copy)]
struct FastBar {
    a: Vec3,
    d: Vec3,
    inv_len_sq: f32,
    r: f32,
    dr: f32,
}

impl FastBar {
    fn new((a, r, b, s): Bar) -> Self {
        let d = b - a;
        Self { a, d, inv_len_sq: 1.0 / d.length_squared().max(1e-9), r, dr: s - r }
    }
    #[inline]
    fn dist(&self, p: Vec3) -> f32 {
        let t = ((p - self.a).dot(self.d) * self.inv_len_sq).clamp(0.0, 1.0);
        p.distance(self.a + self.d * t) - (self.r + self.dr * t)
    }
}

fn eval_field(bars: &[FastBar], k: f32, inv_k: f32, p: Vec3) -> f32 {
    let mut d = f32::MAX;
    for b in bars {
        let e = b.dist(p);
        let h = (k - (d - e).abs()).max(0.0) * inv_k;
        d = d.min(e) - h * h * k * 0.25;
    }
    d
}

/// Says how far inside the wanted part of a surface a point lies; negative is cut away.
pub type Cut<'a> = Box<dyn Fn(Vec3) -> f32 + Send + Sync + 'a>;
/// How strongly something holds at a point, 0 to 1.
pub type Hold<'a> = Box<dyn Fn(Vec3) -> f32 + Send + Sync + 'a>;

/// One garment. Points are those of the person standing in [`Stance::default`].
pub struct Garment<'a> {
    /// The loose shape: bars melted together.
    pub bars: Vec<Bar>,
    /// How softly they melt together, metres.
    pub melt: f32,
    /// What is kept of the surface.
    pub keep: Cut<'a>,
    /// Where it is fastened to the body.
    pub pinned: Hold<'a>,
    /// How far threads are drawn together there: 0.4 leaves four tenths of the length.
    pub gather: Hold<'a>,
    /// How much larger the cloth is than the shape it was cut round: 1.15 crowds it with folds.
    pub ample: f32,
    /// Size of a mesh, metres.
    pub mesh: f32,
    /// 0 silk, 1 thick wool.
    pub stiff: f32,
    /// Distance kept from what lies beneath, metres.
    pub thick: f32,
    /// Steady push of the wind, metres per second squared.
    pub wind: Vec3,
    /// How strongly it clings to what it lies on, 0 to 1.
    pub cling: f32,
}

impl std::fmt::Debug for Garment<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Garment").field("bars", &self.bars.len()).field("mesh", &self.mesh).finish_non_exhaustive()
    }
}

impl Default for Garment<'_> {
    fn default() -> Self {
        Self { bars: Vec::new(), melt: 0.04, keep: Box::new(|_| 1.0), pinned: Box::new(|_| 0.0), gather: Box::new(|_| 1.0), ample: 1.0, mesh: 0.013, stiff: 0.5, thick: 0.006, wind: Vec3::ZERO, cling: 0.5 }
    }
}

/// A sheet of cloth or skin.
#[derive(Debug, Clone, Default)]
pub struct Sheet {
    pub at: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    /// Where each point was when the cloth was cut.
    pub cut: Vec<Vec3>,
}

impl Garment<'_> {
    /// The cloth as cut: an even mesh over the loose shape.
    #[must_use]
    pub fn sew(&self) -> Sheet {
        let h = self.mesh;
        if self.bars.is_empty() || !h.is_finite() || h <= 0.0 {
            return Sheet::default();
        }
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for &(a, r, b, s) in &self.bars {
            if !a.is_finite() || !b.is_finite() || !r.is_finite() || !s.is_finite() {
                return Sheet::default();
            }
            lo = lo.min(a - r).min(b - s);
            hi = hi.max(a + r).max(b + s);
        }
        if lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
            return Sheet::default();
        }
        lo -= 3.0 * h;
        let n = ((hi - lo) / h).to_array().map(|v| (v.max(0.0) as usize) + 4);
        if n[0] < 2 || n[1] < 2 || n[2] < 2 {
            return Sheet::default();
        }
        let fast_bars: Vec<FastBar> = self.bars.iter().copied().map(FastBar::new).collect();
        let k_melt = self.melt.max(1e-4);
        let inv_k = 1.0 / k_melt;
        let id = |x: usize, y: usize, z: usize| (y * n[2] + z) * n[0] + x;
        let at = |x: usize, y: usize, z: usize| lo + vec3(x as f32, y as f32, z as f32) * h;
        let plane = n[2] * n[0];
        let mut f = vec![0.0f32; n[1] * plane];
        let threads = std::thread::available_parallelism().map_or(1, |v| v.get());
        let rows_per = n[1].div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (chunk_idx, slice) in f.chunks_mut(rows_per * plane).enumerate() {
                let fast_bars = &fast_bars;
                let y_start = chunk_idx * rows_per;
                s.spawn(move || {
                    let y_count = slice.len() / plane;
                    for dy in 0..y_count {
                        let y = y_start + dy;
                        let py = lo.y + y as f32 * h;
                        let y_off = dy * plane;
                        for z in 0..n[2] {
                            let pz = lo.z + z as f32 * h;
                            let z_off = y_off + z * n[0];
                            for x in 0..n[0] {
                                let p = vec3(lo.x + x as f32 * h, py, pz);
                                slice[z_off + x] = eval_field(fast_bars, k_melt, inv_k, p);
                            }
                        }
                    }
                });
            }
        });
        // one point for every cell the surface goes through
        let mut point = vec![u32::MAX; f.len()];
        let mut sheet = Sheet::default();
        for y in 0..n[1] - 1 {
            for z in 0..n[2] - 1 {
                for x in 0..n[0] - 1 {
                    let c: [f32; 8] = std::array::from_fn(|i| f[id(x + (i & 1), y + (i >> 1 & 1), z + (i >> 2))]);
                    let inside = c.iter().filter(|v| **v < 0.0).count();
                    if inside == 0 || inside == 8 {
                        continue;
                    }
                    let (mut sum, mut k) = (Vec3::ZERO, 0.0);
                    for i in 0..8usize {
                        for b in [1, 2, 4] {
                            if i & b == 0 && (c[i] < 0.0) != (c[i | b] < 0.0) {
                                let t = c[i] / (c[i] - c[i | b]);
                                let p = |i: usize| vec3((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32);
                                sum += p(i).lerp(p(i | b), t);
                                k += 1.0;
                            }
                        }
                    }
                    point[id(x, y, z)] = sheet.at.len() as u32;
                    sheet.at.push(at(x, y, z) + sum / k * h);
                }
            }
        }
        let mut quad = |a: u32, b: u32, c: u32, d: u32, flip: bool, odd: bool| {
            let q = if flip { [d, c, b, a] } else { [a, b, c, d] };
            // turn every other diagonal, so that the cloth has no grain
            if odd {
                sheet.tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
            } else {
                sheet.tris.extend([[q[1], q[2], q[3]], [q[1], q[3], q[0]]]);
            }
        };
        for y in 1..n[1] - 1 {
            for z in 1..n[2] - 1 {
                for x in 1..n[0] - 1 {
                    let s = f[id(x, y, z)] < 0.0;
                    let odd = (x + y + z) % 2 == 0;
                    let p = |x, y, z| point[id(x, y, z)];
                    if s != (f[id(x + 1, y, z)] < 0.0) {
                        quad(p(x, y - 1, z - 1), p(x, y, z - 1), p(x, y, z), p(x, y - 1, z), !s, odd);
                    }
                    if s != (f[id(x, y + 1, z)] < 0.0) {
                        quad(p(x - 1, y, z - 1), p(x - 1, y, z), p(x, y, z), p(x, y, z - 1), !s, odd);
                    }
                    if s != (f[id(x, y, z + 1)] < 0.0) {
                        quad(p(x - 1, y - 1, z), p(x, y - 1, z), p(x, y, z), p(x - 1, y, z), !s, odd);
                    }
                }
            }
        }
        // even the points out along the surface
        let mut sum = vec![(Vec3::ZERO, 0.0f32); sheet.at.len()];
        for _ in 0..6 {
            sum.fill((Vec3::ZERO, 0.0));
            for t in &sheet.tris {
                for i in 0..3 {
                    let (a, b) = (t[i] as usize, t[(i + 1) % 3] as usize);
                    sum[a].0 += sheet.at[b];
                    sum[a].1 += 1.0;
                }
            }
            for (p, (s, k)) in sheet.at.iter_mut().zip(&sum) {
                if *k > 0.0 {
                    *p = p.lerp(*s / *k, 0.6);
                    let g = self.slope(&|q| eval_field(&fast_bars, k_melt, inv_k, q), *p);
                    *p -= g * eval_field(&fast_bars, k_melt, inv_k, *p) / g.length_squared().max(1e-6);
                }
            }
        }
        // the scissors
        let side: Vec<f32> = sheet.at.iter().map(|p| (self.keep)(*p)).collect();
        sheet.tris.retain(|t| t.iter().any(|i| side[*i as usize] > 0.0) && t.iter().all(|i| side[*i as usize] > -1.6 * h));
        for (p, s) in sheet.at.iter_mut().zip(&side) {
            if *s < 0.0 && *s > -1.6 * h {
                let g = self.slope(&|q| (self.keep)(q), *p);
                *p -= g * *s / g.length_squared().max(0.05);
            }
        }
        let mut new = vec![u32::MAX; sheet.at.len()];
        let mut kept = Vec::new();
        for t in &mut sheet.tris {
            for i in t {
                if new[*i as usize] == u32::MAX {
                    new[*i as usize] = kept.len() as u32;
                    kept.push(sheet.at[*i as usize]);
                }
                *i = new[*i as usize];
            }
        }
        sheet.cut.clone_from(&kept);
        sheet.at = kept;
        sheet.normals = normals(&sheet.at, &sheet.tris);
        sheet
    }

    fn slope(&self, f: &dyn Fn(Vec3) -> f32, p: Vec3) -> Vec3 {
        let e = self.mesh * 0.25;
        vec3(f(p + Vec3::X * e) - f(p - Vec3::X * e), f(p + Vec3::Y * e) - f(p - Vec3::Y * e), f(p + Vec3::Z * e) - f(p - Vec3::Z * e)) / (2.0 * e)
    }
}

/// Precomputed constraint link between two cloth vertices.
#[derive(Clone, Copy)]
struct Link {
    a: u32,
    b: u32,
    len: f32,
    k_short: f32,
    k_long: f32,
}

struct Falling {
    at: Vec<Vec3A>,
    was: Vec<Vec3A>,
    normals: Vec<Vec3A>,
    cut: Vec<Vec3A>,
    tris: Vec<[u32; 3]>,
    /// Graph-colored vertex-disjoint link batches (each batch sorted by `a` for L1 streaming).
    links: Vec<Link>,
    /// Point of cloth, how strongly it is pinned.
    pins: Vec<(u32, f32)>,
    /// Nearest points beneath: layer, index.
    under: Vec<[u32; 2]>,
    near: Vec<(u32, u32)>,
}

/// Someone in costume.
#[derive(Debug, Clone)]
pub struct Dressed {
    /// The skin.
    pub skin: Sheet,
    /// The garments, in the order given.
    pub clothes: Vec<Sheet>,
    /// Where the joints are.
    pub joints: Joints,
    /// Bones, to carry other things along.
    pub bones: Vec<foreplay_anatomy::pose::Affine>,
}

/// What the figure stands on: height of the ground at x, z.
pub type Ground<'a> = &'a (dyn Fn(f32, f32) -> f32 + Sync);

fn build_falling(g: &Garment) -> Falling {
    let sheet = g.sew();
    let mut raw_links = Vec::with_capacity(sheet.tris.len() * 3);
    let mut edge: HashMap<(u32, u32), u32> = HashMap::with_capacity(sheet.tris.len() * 2);
    let give = (1.0 - g.stiff).clamp(0.0, 1.0);
    let bend_soft = 2e-4 * 60f32.powf(give);
    let bend_base = 0.5 / (1.0 + bend_soft * 40.0);
    let bend_short = bend_base * 0.5;
    let bend_long = bend_base * 0.12;
    for t in &sheet.tris {
        for i in 0..3 {
            let (a, b, c) = (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
            let key = (a.min(b), a.max(b));
            let l = |a: u32, b: u32| {
                let (p, q) = (sheet.at[a as usize], sheet.at[b as usize]);
                p.distance(q) * (g.gather)((p + q) * 0.5) * g.ample
            };
            if let Some(o) = edge.insert(key, c) {
                // across the edge: what makes cloth stiff to bend
                let (u, v) = (o.min(c), o.max(c));
                raw_links.push(Link { a: u, b: v, len: l(o, c), k_short: bend_short, k_long: bend_long });
            } else {
                let (u, v) = (a.min(b), a.max(b));
                raw_links.push(Link { a: u, b: v, len: l(a, b), k_short: 0.5, k_long: 0.5 });
            }
        }
    }
    // no order in which the threads pull may show
    let n = raw_links.len();
    let mut k = 12345u32;
    for i in (1..n).rev() {
        k = k.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        if i % 3 == 0 {
            raw_links.swap(i, i - (k >> 8) as usize % 64.min(i + 1));
        }
    }
    // Greedy bitmask edge coloring: partitions links into vertex-disjoint waves so consecutive
    // iterations have zero store-to-load hazards, then sorts each color by `a` for sequential L1
    // streaming.
    let mut used = vec![0u64; sheet.at.len()];
    let mut colors: Vec<Vec<Link>> = Vec::new();
    let mut overflow = Vec::new();
    for link in raw_links {
        let busy = used[link.a as usize] | used[link.b as usize];
        let color = (!busy).trailing_zeros() as usize;
        if color < 64 {
            used[link.a as usize] |= 1u64 << color;
            used[link.b as usize] |= 1u64 << color;
            if color >= colors.len() {
                colors.resize_with(color + 1, Vec::new);
            }
            colors[color].push(link);
        } else {
            overflow.push(link);
        }
    }
    let mut links = Vec::with_capacity(n);
    for mut bucket in colors {
        bucket.sort_unstable_by_key(|l| l.a);
        links.extend(bucket);
    }
    links.extend(overflow);

    let pins = sheet
        .at
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let w = (g.pinned)(*p);
            (w > 0.01).then_some((i as u32, w))
        })
        .collect();
    let at: Vec<Vec3A> = sheet.at.iter().map(|&p| Vec3A::from(p)).collect();
    let was = at.clone();
    let normals: Vec<Vec3A> = sheet.normals.iter().map(|&p| Vec3A::from(p)).collect();
    let cut: Vec<Vec3A> = sheet.cut.iter().map(|&p| Vec3A::from(p)).collect();
    let under = vec![[u32::MAX; 2]; at.len()];
    Falling { at, was, normals, cut, tris: sheet.tris, under, near: Vec::new(), links, pins }
}

/// Updates per-vertex nearest skin/garment indices and self-collision pairs for one garment layer,
/// draining every worker bucket so shrinking layer counts never leak stale indices across garments.
#[allow(clippy::too_many_arguments)]
fn update_under_and_near(
    at: &[Vec3A],
    cut: &[Vec3A],
    under_map: &Near,
    done_maps: &[Near],
    own: &Near,
    r_sq: f32,
    threads: usize,
    near_buckets: &mut [Vec<(u32, u32)>],
    out_under: &mut [[u32; 2]],
    out_near: &mut Vec<(u32, u32)>,
) {
    out_near.clear();
    if at.len() >= 1024 && threads > 1 && near_buckets.len() >= threads {
        let chunk = at.len().div_ceil(threads).max(1);
        let used = at.len().div_ceil(chunk).min(near_buckets.len());
        std::thread::scope(|sc| {
            for (tid, ((p_chunk, u_chunk), bucket)) in at.chunks(chunk).zip(out_under.chunks_mut(chunk)).zip(near_buckets[..used].iter_mut()).enumerate() {
                let start_i = tid * chunk;
                sc.spawn(move || {
                    bucket.clear();
                    for (off, (&p, u)) in p_chunk.iter().zip(u_chunk.iter_mut()).enumerate() {
                        u[0] = under_map.nearest_within_a(p, f32::MAX).map_or(u32::MAX, |(j, _)| j);
                        u[1] = u32::MAX;
                        let mut best_sq = f32::MAX;
                        for (i, m) in done_maps.iter().enumerate() {
                            if let Some((j, d_sq)) = m.nearest_within_a(p, best_sq) {
                                best_sq = d_sq;
                                u[1] = (i as u32) << 24 | j;
                            }
                        }
                        let i = start_i + off;
                        own.push_self_pairs(i, p, r_sq, cut, bucket);
                    }
                });
            }
        });
        for bucket in &mut near_buckets[..used] {
            out_near.append(bucket);
        }
        for bucket in &mut near_buckets[used..] {
            bucket.clear();
        }
    } else {
        for (i, (&p, u)) in at.iter().zip(out_under.iter_mut()).enumerate() {
            u[0] = under_map.nearest_within_a(p, f32::MAX).map_or(u32::MAX, |(j, _)| j);
            u[1] = u32::MAX;
            let mut best_sq = f32::MAX;
            for (di, m) in done_maps.iter().enumerate() {
                if let Some((j, d_sq)) = m.nearest_within_a(p, best_sq) {
                    best_sq = d_sq;
                    u[1] = (di as u32) << 24 | j;
                }
            }
            own.push_self_pairs(i, p, r_sq, cut, out_near);
        }
    }
}

/// Dresses someone and lets them take their pose.
///
/// # Errors
/// If the skeleton lacks a bone.
pub fn dress(who: &Person, stance: &Stance, clothes: &[&Garment], ground: Ground, seconds: f32) -> Result<Dressed, PersonError> {
    const STEP: f32 = 1.0 / 1200.0;
    const LOOK: usize = 8;
    let start = Stance::default();
    let tris = who.triangles();
    let body = |t: f32, skin: &mut Vec<Vec3A>, skin_n: &mut Vec<Vec3A>| -> Result<(Vec<foreplay_anatomy::pose::Affine>, Joints), PersonError> {
        let (m, j) = pose(who, &start.towards(stance, t))?;
        skin.clear();
        skin.extend(who.skin(&m).into_iter().map(Vec3A::from));
        normals_into_a(skin, tris, skin_n);
        Ok((m, j))
    };
    let mut skin = Vec::new();
    let mut skin_n = Vec::new();
    let (mut bones, mut joints) = body(0.0, &mut skin, &mut skin_n)?;
    let mut falling: Vec<Falling> = if clothes.len() > 1 {
        std::thread::scope(|s| {
            let handles: Vec<_> = clothes.iter().map(|g| s.spawn(move || build_falling(g))).collect();
            handles.into_iter().map(|h| h.join().expect("garment sew")).collect()
        })
    } else {
        clothes.iter().map(|g| build_falling(g)).collect()
    };

    // pins remember their place next to the skin
    let mut scratch = NearScratch::default();
    let mut near = Near::default();
    near.rebuild_a(&skin, 0.12, &mut scratch);
    let holds: Vec<Vec<(u32, f32, u32, Vec3A)>> = falling
        .iter()
        .map(|f| {
            f.pins
                .iter()
                .filter_map(|(i, w)| {
                    let p = f.at[*i as usize];
                    let (k, _) = near.nearest_within_a(p, f32::MAX)?;
                    Some((*i, *w, k, p - skin[k as usize]))
                })
                .collect()
        })
        .collect();
    let frames: Vec<Vec3A> = skin_n.clone();
    let steps = if seconds.is_finite() && seconds > 0.0 { (seconds / STEP) as usize } else { 0 };
    let moving = 0.62;
    let mut under = Near::default();
    under.rebuild_a(&skin, 0.05, &mut scratch);
    // O(K) spatial maps for layers beneath: each layer k < K-1 rebuilds its map once per LOOK step.
    let mut layer_maps: Vec<Near> = (0..falling.len().saturating_sub(1)).map(|_| Near::default()).collect();
    let mut own = Near::default();
    let threads = std::thread::available_parallelism().map_or(1, |v| v.get());
    let mut near_buckets: Vec<Vec<(u32, u32)>> = (0..threads).map(|_| Vec::new()).collect();

    for s in 0..steps {
        let time = s as f32 / steps as f32;
        if s % LOOK == 0 && time < moving + 0.02 {
            let t = (time / moving).min(1.0);
            let t = t * t * (3.0 - 2.0 * t);
            (bones, joints) = body(t, &mut skin, &mut skin_n)?;
            under.rebuild_a(&skin, 0.05, &mut scratch);
        }
        let calm = if time < moving { 0.9985f32 } else { 0.992 };
        let look_step = s % LOOK == 0;
        let normal_step = s % (LOOK * 4) == 0;
        let k_count = falling.len();
        for k in 0..k_count {
            let (done, rest) = falling.split_at_mut(k);
            let f = &mut rest[0];
            let g = clothes[k];
            let pull = Vec3A::from((vec3(0.0, -9.8, 0.0) + g.wind) * STEP * STEP);
            for (p, w) in f.at.iter_mut().zip(&mut f.was) {
                let v = (*p - *w) * calm;
                let l = v.length();
                *w = *p;
                *p += v * (0.004 / l.max(0.004)) + pull;
            }
            let at = &mut f.at;
            for link in &f.links {
                let (a, b) = (link.a as usize, link.b as usize);
                let pa = at[a];
                let pb = at[b];
                let d = pb - pa;
                let n = d.length().max(1e-6);
                let factor = if n < link.len { link.k_short } else { link.k_long };
                let c = d * ((n - link.len) / n * factor);
                at[a] = pa + c;
                at[b] = pb - c;
            }
            if look_step {
                let done_maps = &layer_maps[..k];
                let r = g.mesh * 0.95;
                let r_sq = r * r;
                own.rebuild_a(at, r, &mut scratch);
                update_under_and_near(at, &f.cut, &under, done_maps, &own, r_sq, threads, &mut near_buckets, &mut f.under, &mut f.near);
            }
            let r = g.mesh * 0.85;
            let r_sq = r * r;
            for &(a, b) in &f.near {
                let (a, b) = (a as usize, b as usize);
                let pa = at[a];
                let pb = at[b];
                let d = pb - pa;
                let l_sq = d.length_squared();
                if l_sq < r_sq {
                    let l = l_sq.sqrt().max(1e-6);
                    let c = d * ((l - r) / l * 0.5);
                    at[a] = pa + c;
                    at[b] = pb - c;
                }
            }
            let push = |p: &mut Vec3A, was: &mut Vec3A, q: Vec3A, n: Vec3A, thick: f32, cling: f32| {
                let d = (*p - q).dot(n) - thick;
                if d < 0.0 && d > -0.10 {
                    *p -= n * d.max(-0.004);
                    let slip = *p - *was;
                    let slip = slip - n * slip.dot(n);
                    *p -= slip * cling;
                }
            };
            for ((p, w), u) in at.iter_mut().zip(&mut f.was).zip(&f.under) {
                if u[1] != u32::MAX {
                    let d = &done[(u[1] >> 24) as usize];
                    let j = (u[1] & 0xff_ffff) as usize;
                    push(p, w, d.at[j], d.normals[j], g.thick, g.cling);
                }
                if u[0] != u32::MAX {
                    let j = u[0] as usize;
                    push(p, w, skin[j], skin_n[j], g.thick, g.cling);
                }
                let floor = ground(p.x, p.z) + 0.004;
                if p.y < floor {
                    p.y = floor;
                    p.x -= (p.x - w.x) * 0.7;
                    p.z -= (p.z - w.z) * 0.7;
                }
            }
            for &(i, w, j, off) in &holds[k] {
                let j = j as usize;
                let turn = bevy_math::Quat::from_rotation_arc(Vec3::from(frames[j]).normalize_or(Vec3::Y), Vec3::from(skin_n[j]).normalize_or(Vec3::Y));
                let to = skin[j] + turn * off;
                at[i as usize] = at[i as usize].lerp(to, w * 0.5);
            }
            // Hoisted O(K) rebuild: layer k is now settled for step `s`, so update its
            // spatial map and normals once for all higher layers `k + 1..k_count`.
            if look_step && k + 1 < k_count {
                layer_maps[k].rebuild_a(&f.at, 0.04, &mut scratch);
                if normal_step {
                    normals_into_a(&f.at, &f.tris, &mut f.normals);
                }
            }
        }
    }
    let clothes_out: Vec<Sheet> = falling
        .into_iter()
        .map(|mut f| {
            normals_into_a(&f.at, &f.tris, &mut f.normals);
            Sheet {
                at: f.at.into_iter().map(Vec3::from).collect(),
                normals: f.normals.into_iter().map(Vec3::from).collect(),
                tris: f.tris,
                cut: f.cut.into_iter().map(Vec3::from).collect(),
            }
        })
        .collect();
    let skin_v: Vec<Vec3> = skin.into_iter().map(Vec3::from).collect();
    let skin_n_v: Vec<Vec3> = skin_n.into_iter().map(Vec3::from).collect();
    Ok(Dressed { skin: Sheet { cut: skin_v.clone(), at: skin_v, normals: skin_n_v, tris: tris.to_vec() }, clothes: clothes_out, joints, bones })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_default_and_degenerate_do_not_panic() {
        let empty = Near::default();
        let mut count = 0usize;
        empty.each(Vec3::ZERO, |_| count += 1);
        assert_eq!(count, 0);
        assert_eq!(empty.nearest(&[], Vec3::ZERO), None);
        assert_eq!(empty.nearest_within_a(Vec3A::ZERO, 1.0), None);

        let pts = [vec3(0.0, 0.0, 0.0), vec3(0.02, 0.01, -0.01)];
        for bad_size in [0.0, -0.05, f32::NAN, f32::INFINITY] {
            let n = Near::new(&pts, bad_size);
            n.each(Vec3::ZERO, |_| count += 1);
            assert_eq!(n.nearest(&pts, Vec3::ZERO), None);
        }
        let ok = Near::new(&pts, 0.05);
        assert_eq!(ok.nearest(&pts, Vec3::NAN), None);
        assert_eq!(ok.nearest(&pts, vec3(0.019, 0.01, -0.01)), Some(1));

        let empty_pts = Near::new(&[], 0.05);
        assert_eq!(empty_pts.nearest(&[], Vec3::ZERO), None);
    }

    #[test]
    fn near_huge_coords_do_not_overflow_or_wrap() {
        let origin = [Vec3::ZERO];
        let grid = Near::new(&origin, 0.05);
        let cut = [Vec3A::ZERO];
        let mut pairs = Vec::new();
        for extreme in [
            vec3(1.0e30, 0.0, 0.0),
            vec3(-1.0e30, 0.0, 0.0),
            vec3(0.0, 1.0e30, -1.0e30),
            vec3(1.0e38, -1.0e38, 1.0e38),
        ] {
            assert_eq!(grid.nearest(&origin, extreme), None);
            assert_eq!(grid.nearest_within_a(Vec3A::from(extreme), f32::MAX), None);
            let mut visited = 0usize;
            grid.each(extreme, |_| visited += 1);
            assert!(visited <= 1);
            pairs.clear();
            grid.push_self_pairs(0, Vec3A::from(extreme), 0.05 * 0.05, &cut, &mut pairs);
            assert!(pairs.is_empty());
        }
        // Also verify building a grid containing huge/overflowing coordinates never panics.
        let huge_pts = [Vec3::ZERO, vec3(1.0e30, 0.0, 0.0), vec3(-1.0e30, 0.0, 0.0), vec3(1.0e38, 0.0, 0.0)];
        let huge_grid = Near::new(&huge_pts, 0.05);
        assert_eq!(huge_grid.nearest(&huge_pts, Vec3::ZERO), Some(0));
        assert_eq!(huge_grid.nearest(&huge_pts, vec3(1.0e30, 0.0, 0.0)), Some(1));
        assert_eq!(huge_grid.nearest(&huge_pts, vec3(-1.0e30, 0.0, 0.0)), Some(2));
    }

    #[test]
    fn near_slab_pruning_matches_brute_force() {
        let mut rng = 0x1234_5678u32;
        let mut next = || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / ((1u32 << 24) as f32) * 0.4 - 0.2
        };
        let pts: Vec<Vec3> = (0..400).map(|_| vec3(next(), next(), next())).collect();
        let pts_a: Vec<Vec3A> = pts.iter().map(|&p| Vec3A::from(p)).collect();
        let size = 0.05;
        let mut grid = Near::default();
        let mut scratch = NearScratch::default();
        grid.rebuild_a(&pts_a, size, &mut scratch);

        for _ in 0..200 {
            let q = vec3(next(), next(), next());
            let mut brute_best = (size * size, None);
            for (i, &p) in pts.iter().enumerate() {
                let d = p.distance_squared(q);
                if d < brute_best.0 {
                    brute_best = (d, Some(i as u32));
                }
            }
            let got = grid.nearest_within_a(Vec3A::from(q), f32::MAX).map(|(i, _)| i);
            assert_eq!(got, brute_best.1, "mismatch for query {q:?}");
        }
    }

    #[test]
    fn garment_sew_empty_and_degenerate_do_not_panic() {
        assert!(Garment::default().sew().at.is_empty());
        for bad_mesh in [0.0, -0.01, f32::NAN, f32::INFINITY] {
            let g = Garment { bars: vec![(Vec3::ZERO, 0.1, Vec3::Y, 0.1)], mesh: bad_mesh, ..Garment::default() };
            assert!(g.sew().at.is_empty());
        }
        let g_nan = Garment { bars: vec![(Vec3::NAN, 0.1, Vec3::Y, 0.1)], ..Garment::default() };
        assert!(g_nan.sew().at.is_empty());
    }

    #[test]
    fn dress_non_positive_seconds_does_not_panic() {
        let who = crate::stations::man(7, 1.78, 68.0);
        let stance = Stance::default();
        for secs in [0.0, -1.0, f32::NAN] {
            let d = dress(&who, &stance, &[], &|_, _| 0.0, secs).expect("skeleton valid");
            assert!(d.clothes.is_empty());
            assert!(!d.skin.at.is_empty());
        }
    }

    #[test]
    fn shrinking_garment_near_buckets_never_leaks_stale_indices() {
        let threads = 64usize;
        let mut near_buckets: Vec<Vec<(u32, u32)>> = (0..threads).map(|_| Vec::new()).collect();
        let mut scratch = NearScratch::default();
        let under_map = Near::default();
        let mut own = Near::default();
        let r = 0.02f32;
        let r_sq = r * r;

        // Garment 0: N = 4096 populates all 64 buckets (`chunk = 64`, 64 chunks) with self-pairs.
        let n0 = 4096usize;
        let at0: Vec<Vec3A> = (0..n0).map(|i| Vec3A::new((i / 2) as f32 * 0.005, 0.0, 0.0)).collect();
        let cut0: Vec<Vec3A> = (0..n0).map(|i| Vec3A::new(i as f32 * 0.2, 0.0, 0.0)).collect();
        let mut under0 = vec![[u32::MAX; 2]; n0];
        let mut near0 = Vec::new();
        own.rebuild_a(&at0, r, &mut scratch);
        update_under_and_near(&at0, &cut0, &under_map, &[], &own, r_sq, threads, &mut near_buckets, &mut under0, &mut near0);
        assert!(near0.iter().any(|&(a, b)| a as usize >= 4032 || b as usize >= 4032));
        assert!(near_buckets.iter().all(Vec::is_empty));

        // Garment 1: N = 1025 uses `chunk = ceil(1025 / 64) = 17` -> 61 chunks (< 64 buckets).
        let n1 = 1025usize;
        let at1: Vec<Vec3A> = (0..n1).map(|i| Vec3A::new((i / 2) as f32 * 0.005, 0.0, 0.0)).collect();
        let cut1: Vec<Vec3A> = (0..n1).map(|i| Vec3A::new(i as f32 * 0.2, 0.0, 0.0)).collect();
        let mut under1 = vec![[u32::MAX; 2]; n1];
        let mut near1 = Vec::new();
        // Pre-dirty trailing buckets 61..64 as well to verify stale entries can never survive.
        for b in &mut near_buckets[61..] {
            b.push((4090, 4095));
        }
        own.rebuild_a(&at1, r, &mut scratch);
        update_under_and_near(&at1, &cut1, &under_map, &[], &own, r_sq, threads, &mut near_buckets, &mut under1, &mut near1);
        assert!(!near1.is_empty());
        assert!(near1.iter().all(|&(a, b)| (a as usize) < n1 && (b as usize) < n1));
        assert!(near_buckets.iter().all(Vec::is_empty));
    }
}
