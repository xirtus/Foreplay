// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The skin as the outer surface of the tissue under it.
//!
//! [`SkinField`] blends the posed tissues (bones under their cover of fat,
//! muscle bellies, tendons, fat pads, nails) with the learned body surface,
//! which is shrunk a little so that tissue near the skin shows through. A
//! [`Grid`] samples it; [`surface_nets`] meshes it; [`SkinField::settle`]
//! moves an existing skin mesh onto a newly posed field, so one topology
//! serves every pose (bake once, settle per frame).

use bevy_math::{Mat3, Vec3};

use super::tissue::{smin, ssub, PosedTissue, TissueGroup, TissueKind};

/// A box of samples in a local frame (`axes` columns are the local x, y, z in
/// world space).
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    pub origin: Vec3,
    pub axes: Mat3,
    pub voxel: f32,
    pub dims: [usize; 3],
    pub values: Vec<f32>,
}

impl Grid {
    /// Empty grid covering local box `lo..hi`.
    #[must_use]
    pub fn new(origin: Vec3, axes: Mat3, lo: Vec3, hi: Vec3, voxel: f32, fill: f32) -> Self {
        let n = ((hi - lo) / voxel).ceil();
        let dims = [n.x as usize + 1, n.y as usize + 1, n.z as usize + 1];
        Self {
            origin: origin + axes * lo,
            axes,
            voxel,
            dims,
            values: vec![fill; dims[0] * dims[1] * dims[2]],
        }
    }

    fn at(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    /// World position of sample `(i, j, k)`.
    #[must_use]
    pub fn world(&self, i: usize, j: usize, k: usize) -> Vec3 {
        self.origin + self.axes * (Vec3::new(i as f32, j as f32, k as f32) * self.voxel)
    }

    fn local(&self, p: Vec3) -> Vec3 {
        self.axes.transpose() * (p - self.origin) / self.voxel
    }

    /// Trilinear sample; `outside` beyond the box.
    #[must_use]
    pub fn sample(&self, p: Vec3, outside: f32) -> f32 {
        let l = self.local(p);
        let [nx, ny, nz] = self.dims;
        if l.x < 0.0 || l.y < 0.0 || l.z < 0.0 {
            return outside;
        }
        let (i, j, k) = (l.x as usize, l.y as usize, l.z as usize);
        if i + 1 >= nx || j + 1 >= ny || k + 1 >= nz {
            return outside;
        }
        let f = l - Vec3::new(i as f32, j as f32, k as f32);
        let v = |a, b, c| self.values[self.at(i + a, j + b, k + c)];
        let x00 = v(0, 0, 0) + (v(1, 0, 0) - v(0, 0, 0)) * f.x;
        let x10 = v(0, 1, 0) + (v(1, 1, 0) - v(0, 1, 0)) * f.x;
        let x01 = v(0, 0, 1) + (v(1, 0, 1) - v(0, 0, 1)) * f.x;
        let x11 = v(0, 1, 1) + (v(1, 1, 1) - v(0, 1, 1)) * f.x;
        let y0 = x00 + (x10 - x00) * f.y;
        let y1 = x01 + (x11 - x01) * f.y;
        y0 + (y1 - y0) * f.z
    }

    /// Fills every sample with `f(world position)` on all cores.
    pub fn fill_with(&mut self, f: &(dyn Fn(Vec3) -> f32 + Sync)) {
        let [nx, ny, _] = self.dims;
        let slab = nx * ny;
        if slab == 0 || self.values.is_empty() {
            return;
        }
        let origin = self.origin;
        let step_x = self.axes.x_axis * self.voxel;
        let step_y = self.axes.y_axis * self.voxel;
        let step_z = self.axes.z_axis * self.voxel;
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = self.values.len().div_ceil(threads * 8).div_ceil(slab).max(1) * slab;
        let parts =
            std::sync::Mutex::new(self.values.chunks_mut(chunk).enumerate().collect::<Vec<_>>());
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let item = parts.lock().ok().and_then(|mut p| p.pop());
                    let Some((ci, part)) = item else { break };
                    let k0 = (ci * chunk) / slab;
                    for (dk, slice_z) in part.chunks_mut(slab).enumerate() {
                        let base_z = origin + step_z * (k0 + dk) as f32;
                        for (j, row) in slice_z.chunks_mut(nx).enumerate() {
                            let mut p = base_z + step_y * j as f32;
                            for v in row {
                                *v = f(p);
                                p += step_x;
                            }
                        }
                    }
                });
            }
        });
    }
}

fn closest_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, f32, f32, f32) {
    // Ericson, Real-Time Collision Detection 5.1.5; returns point and barycentrics.
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, 1.0, 0.0, 0.0);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, 0.0, 1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (a + ab * v, 1.0 - v, v, 0.0);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, 0.0, 0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (a + ac * w, 1.0 - w, 0.0, w);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (b + (c - b) * w, 0.0, 1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (a + ab * v + ac * w, 1.0 - v - w, v, w)
}

/// Signed distance to a skin mesh, sampled on `grid`. Exact within `band` of
/// the surface, `±band` beyond. Inside/outside comes from counting crossings
/// along the grid's local `-y`, so the mesh must be closed on that side (a
/// foot cut above the ankle, a hand cut at the forearm with `y` across the
/// palm).
pub fn mesh_sdf(grid: &mut Grid, pos: &[Vec3], tris: &[[u32; 3]], band: f32) {
    let [nx, ny, nz] = grid.dims;
    let vox = grid.voxel;
    if nx == 0 || ny == 0 || nz == 0 || !vox.is_finite() || vox <= 0.0 {
        return;
    }
    let inv_vox = 1.0 / vox;
    let axes_t = grid.axes.transpose();
    let origin = grid.origin;
    let lp: Vec<Vec3> = pos
        .iter()
        .map(|&p| (axes_t * (p - origin)) * inv_vox)
        .collect();
    let bandv = if band.is_finite() && band > 0.0 {
        band * inv_vox
    } else {
        0.0
    };
    let mut dist_sq = vec![bandv * bandv; grid.values.len()];
    for t in tris {
        let (a, b, c) = (lp[t[0] as usize], lp[t[1] as usize], lp[t[2] as usize]);
        let lo = (a.min(b).min(c) - Vec3::splat(bandv))
            .max(Vec3::ZERO)
            .floor();
        let hi = (a.max(b).max(c) + Vec3::splat(bandv)).ceil();
        if hi.x < 0.0 || hi.y < 0.0 || hi.z < 0.0 {
            continue;
        }
        let (i1, j1, k1) = (
            (hi.x as usize).min(nx - 1),
            (hi.y as usize).min(ny - 1),
            (hi.z as usize).min(nz - 1),
        );
        for k in lo.z as usize..=k1 {
            let k_off = k * ny;
            for j in lo.y as usize..=j1 {
                let row_off = (k_off + j) * nx;
                for i in lo.x as usize..=i1 {
                    let p = Vec3::new(i as f32, j as f32, k as f32);
                    let (q, ..) = closest_on_triangle(p, a, b, c);
                    let d2 = (p - q).length_squared();
                    let at = row_off + i;
                    if d2 < dist_sq[at] {
                        dist_sq[at] = d2;
                    }
                }
            }
        }
    }
    // Inside test: crossings of the column below each sample.
    let cell = 4.0_f32;
    let (bx, bz) = (
        (nx as f32 / cell).ceil() as usize + 1,
        (nz as f32 / cell).ceil() as usize + 1,
    );
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); bx * bz];
    for (ti, t) in tris.iter().enumerate() {
        let (a, b, c) = (lp[t[0] as usize], lp[t[1] as usize], lp[t[2] as usize]);
        let lo = a.min(b).min(c);
        let hi = a.max(b).max(c);
        let x0 = (lo.x / cell).floor().max(0.0) as usize;
        let z0 = (lo.z / cell).floor().max(0.0) as usize;
        let x1 = ((hi.x / cell).floor().max(0.0) as usize).min(bx - 1);
        let z1 = ((hi.z / cell).floor().max(0.0) as usize).min(bz - 1);
        for z in z0..=z1 {
            for x in x0..=x1 {
                bins[z * bx + x].push(ti as u32);
            }
        }
    }
    let mut ys = Vec::new();
    for k in 0..nz {
        for i in 0..nx {
            // Nudge off grid lines so rays never run exactly through edges.
            let (px, pz) = (i as f32 + 1.37e-3, k as f32 + 2.91e-3);
            ys.clear();
            let bin = &bins[(pz / cell) as usize * bx + (px / cell) as usize];
            for &ti in bin {
                let t = tris[ti as usize];
                let (a, b, c) = (lp[t[0] as usize], lp[t[1] as usize], lp[t[2] as usize]);
                let d = (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
                if d.abs() < 1e-12 {
                    continue;
                }
                let w1 = ((px - a.x) * (c.z - a.z) - (pz - a.z) * (c.x - a.x)) / d;
                let w2 = ((b.x - a.x) * (pz - a.z) - (b.z - a.z) * (px - a.x)) / d;
                if w1 < 0.0 || w2 < 0.0 || w1 + w2 > 1.0 {
                    continue;
                }
                ys.push(a.y + (b.y - a.y) * w1 + (c.y - a.y) * w2);
            }
            ys.sort_by(f32::total_cmp);
            let mut below = 0;
            for j in 0..ny {
                while below < ys.len() && ys[below] < j as f32 {
                    below += 1;
                }
                let at = (k * ny + j) * nx + i;
                let s = if below % 2 == 1 { -1.0 } else { 1.0 };
                grid.values[at] = s * dist_sq[at].sqrt() * vox;
            }
        }
    }
}

/// Fades the learned body surface out ahead of a plane, so the tissue model
/// alone shapes the skin there (toes: the learned foot is a toeless sock).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fade {
    pub origin: Vec3,
    pub dir: Vec3,
    pub start: f32,
    pub end: f32,
}

/// The skin as a blend of tissues and the learned body surface.
#[derive(Debug, Clone)]
pub struct SkinField {
    /// Posed tissues.
    pub tissues: Vec<PosedTissue>,
    /// Learned body surface distance (optional).
    pub body: Option<Grid>,
    /// How far the learned surface is pulled in, so tissue near the skin
    /// (tendons, bone edges, muscle bellies) shows; lean bodies pull more.
    pub shrink: f32,
    /// How far tissue may lift the skin past the learned surface.
    pub allow: f32,
    /// Softness of that limit.
    pub k_limit: f32,
    /// Shrink goes to zero past this plane (where the new skin meets the
    /// untouched body mesh, so the seam does not step).
    pub shrink_taper: Option<Fade>,
    pub fade: Option<Fade>,
    /// Blend radius within the foot or hand body.
    pub k_body: f32,
    /// Blend radius within one toe or finger.
    pub k_digit: f32,
    /// Blend radius where a digit meets the body (web).
    pub k_join: f32,
    /// Floor height for contact (flattens pressed skin).
    pub floor: Option<f32>,
    /// Digits are held under the learned surface too (hands: the learned
    /// fingers carry the person's volume; feet: off, the toes are new).
    pub limit_digits: bool,
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl SkinField {
    /// Body part, per-digit parts and nail distance at `p`.
    #[must_use]
    pub fn parts(&self, p: Vec3) -> (f32, [f32; 8], Option<f32>) {
        let far = 0.03;
        let mut body = far;
        // Tissue may lift the skin at most `allow` past the learned surface:
        // that surface carries each person's measured volume.
        let mut limit = f32::MIN;
        if let Some(g) = &self.body {
            let taper = self
                .shrink_taper
                .map_or(1.0, |f| 1.0 - smoothstep(f.start, f.end, (p - f.origin).dot(f.dir)));
            let fade = self
                .fade
                .map_or(0.0, |f| smoothstep(f.start, f.end, (p - f.origin).dot(f.dir)) * 0.04);
            let raw = g.sample(p, far);
            body = raw + self.shrink * taper + fade;
            // No limit where the learned surface is faded out (toes).
            limit = raw - self.allow - fade * 10.0;
        }
        // Tissue sinks away near the hand-over to the body mesh, so the seam
        // carries the learned surface only.
        let sink = self
            .shrink_taper
            .map_or(0.0, |f| smoothstep(f.start, f.end, (p - f.origin).dot(f.dir)) * 0.02);
        let mut digits = [f32::MAX; 8];
        let mut nails: Option<f32> = None;
        for t in &self.tissues {
            let reach = (p - t.bound_center).length() - t.bound_radius - t.cover;
            match (t.kind, t.group) {
                (TissueKind::Nail, _) => {
                    if reach < 0.004 {
                        let d = t.sdf(p);
                        nails = Some(nails.map_or(d, |n: f32| n.min(d)));
                    }
                }
                (_, TissueGroup::Body) => {
                    if reach + sink < body + self.k_body {
                        let d = -smin(-(t.skin_sdf(p) + sink), -limit, self.k_limit);
                        body = smin(body, d, self.k_body);
                    }
                }
                (_, TissueGroup::Digit(i)) => {
                    let slot = &mut digits[i as usize & 7];
                    if reach < slot.min(far) + self.k_digit {
                        let mut d = t.skin_sdf(p);
                        if self.limit_digits {
                            d = -smin(-d, -limit, self.k_limit);
                        }
                        *slot = smin(*slot, d, self.k_digit);
                    }
                }
            }
        }
        (body, digits, nails)
    }

    /// Signed distance to the skin (negative inside).
    #[must_use]
    pub fn eval(&self, p: Vec3) -> f32 {
        let (body, digits, nails) = self.parts(p);
        let digit = digits.iter().copied().fold(f32::MAX, f32::min);
        let mut d = if digit < f32::MAX { smin(body, digit, self.k_join) } else { body };
        if let Some(n) = nails {
            // Nail bed: sink the skin under the plate, keep a soft fold
            // around it, then lay the plate on top.
            d = ssub(d, n - 0.00025, 0.0010);
            d = smin(d, n, 0.0005);
        }
        if let Some(y) = self.floor {
            d = d.max(y - p.y);
        }
        d
    }

    /// Gradient by central differences.
    #[must_use]
    pub fn gradient(&self, p: Vec3, h: f32) -> Vec3 {
        let dx = Vec3::new(h, 0.0, 0.0);
        let dy = Vec3::new(0.0, h, 0.0);
        let dz = Vec3::new(0.0, 0.0, h);
        Vec3::new(
            self.eval(p + dx) - self.eval(p - dx),
            self.eval(p + dy) - self.eval(p - dy),
            self.eval(p + dz) - self.eval(p - dz),
        ) / (2.0 * h)
    }

    /// Moves skin vertices onto this field's surface (a few Newton steps).
    pub fn settle(&self, verts: &mut [Vec3], steps: usize) {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = verts.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for part in verts.chunks_mut(chunk) {
                s.spawn(move || {
                    for v in part {
                        let start = *v;
                        for _ in 0..steps {
                            let d = self.eval(*v);
                            if d.abs() < 2e-5 {
                                break;
                            }
                            let g = self.gradient(*v, 2.5e-4);
                            let g2 = g.length_squared();
                            if g2 < 1e-6 {
                                break;
                            }
                            *v -= g * (d / g2).clamp(-0.0015, 0.0015);
                        }
                        // Never jump to another surface (a neighbouring toe).
                        let moved = *v - start;
                        if moved.length() > 0.005 {
                            *v = start + moved.normalize() * 0.005;
                        }
                    }
                });
            }
        });
    }

    /// Samples the field on `grid`.
    pub fn sample_into(&self, grid: &mut Grid) {
        grid.fill_with(&|p| self.eval(p));
    }
}

/// Naive surface nets on a sampled field: one vertex per cell that the
/// surface crosses (mean of the edge crossings), quads across sign-changing
/// edges. Returns world positions and triangles (outward winding).
#[must_use]
pub fn surface_nets(g: &Grid) -> (Vec<Vec3>, Vec<u32>) {
    let [nx, ny, nz] = g.dims;
    let at = |i: usize, j: usize, k: usize| g.values[(k * ny + j) * nx + i];
    let mut cell_vert = vec![u32::MAX; nx * ny * nz];
    let cid = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
    let mut pos = Vec::new();
    const CORNERS: [[usize; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];
    const EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    for k in 0..nz - 1 {
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let v: [f32; 8] = CORNERS.map(|c| at(i + c[0], j + c[1], k + c[2]));
                let inside = v.iter().filter(|&&x| x < 0.0).count();
                if inside == 0 || inside == 8 {
                    continue;
                }
                let mut acc = Vec3::ZERO;
                let mut n = 0.0;
                for e in EDGES {
                    let (a, b) = (v[e[0]], v[e[1]]);
                    if (a < 0.0) != (b < 0.0) {
                        let t = a / (a - b);
                        let ca = Vec3::new(
                            CORNERS[e[0]][0] as f32,
                            CORNERS[e[0]][1] as f32,
                            CORNERS[e[0]][2] as f32,
                        );
                        let cb = Vec3::new(
                            CORNERS[e[1]][0] as f32,
                            CORNERS[e[1]][1] as f32,
                            CORNERS[e[1]][2] as f32,
                        );
                        acc += ca + (cb - ca) * t;
                        n += 1.0;
                    }
                }
                let local = Vec3::new(i as f32, j as f32, k as f32) + acc / n;
                cell_vert[cid(i, j, k)] = pos.len() as u32;
                pos.push(g.origin + g.axes * (local * g.voxel));
            }
        }
    }
    let mut idx = Vec::new();
    let mut quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if [a, b, c, d].contains(&u32::MAX) {
            return;
        }
        if flip {
            idx.extend_from_slice(&[a, c, b, a, d, c]);
        } else {
            idx.extend_from_slice(&[a, b, c, a, c, d]);
        }
    };
    for k in 1..nz - 1 {
        for j in 1..ny - 1 {
            for i in 1..nx - 1 {
                let s0 = at(i, j, k) < 0.0;
                // x edge (i,j,k)-(i+1,j,k): cells sharing it differ in j,k.
                if i + 1 < nx && s0 != (at(i + 1, j, k) < 0.0) {
                    quad(
                        cell_vert[cid(i, j - 1, k - 1)],
                        cell_vert[cid(i, j, k - 1)],
                        cell_vert[cid(i, j, k)],
                        cell_vert[cid(i, j - 1, k)],
                        !s0,
                    );
                }
                if j + 1 < ny && s0 != (at(i, j + 1, k) < 0.0) {
                    quad(
                        cell_vert[cid(i - 1, j, k - 1)],
                        cell_vert[cid(i - 1, j, k)],
                        cell_vert[cid(i, j, k)],
                        cell_vert[cid(i, j, k - 1)],
                        !s0,
                    );
                }
                if k + 1 < nz && s0 != (at(i, j, k + 1) < 0.0) {
                    quad(
                        cell_vert[cid(i - 1, j - 1, k)],
                        cell_vert[cid(i, j - 1, k)],
                        cell_vert[cid(i, j, k)],
                        cell_vert[cid(i - 1, j, k)],
                        !s0,
                    );
                }
            }
        }
    }
    // A left-handed local frame (mirrored right side) flips every winding.
    if g.axes.determinant() < 0.0 {
        for t in idx.chunks_exact_mut(3) {
            t.swap(1, 2);
        }
    }
    (pos, idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_nets_meshes_a_sphere_at_the_right_radius() {
        let mut g = Grid::new(Vec3::ZERO, Mat3::IDENTITY, Vec3::splat(-0.03), Vec3::splat(0.03), 0.002, 0.0);
        g.fill_with(&|p| p.length() - 0.02);
        let (pos, idx) = surface_nets(&g);
        assert!(idx.len() > 300);
        for p in &pos {
            assert!((p.length() - 0.02).abs() < 0.0015, "{p:?}");
        }
        // Outward winding.
        let mut out = 0;
        for t in idx.chunks_exact(3) {
            let (a, b, c) = (pos[t[0] as usize], pos[t[1] as usize], pos[t[2] as usize]);
            if (b - a).cross(c - a).dot(a + b + c) > 0.0 {
                out += 1;
            }
        }
        assert!(out * 10 > idx.len() / 3 * 9);
    }

    #[test]
    fn mesh_sdf_signs_a_closed_box() {
        // Unit cube (metres scaled 0.02) as 12 triangles, outward.
        let s = 0.02;
        let v: Vec<Vec3> = (0..8)
            .map(|i| Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32) * s)
            .collect();
        let quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
        let mut tris = Vec::new();
        for q in quads {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        }
        let mut g = Grid::new(Vec3::ZERO, Mat3::IDENTITY, Vec3::splat(-0.01), Vec3::splat(0.03), 0.001, 0.0);
        mesh_sdf(&mut g, &v, &tris, 0.005);
        assert!(g.sample(Vec3::splat(0.01), 1.0) < -0.004);
        assert!(g.sample(Vec3::new(0.01, 0.01, 0.025), 1.0) > 0.004);
        assert!((g.sample(Vec3::new(0.01, 0.01, 0.022), 1.0) - 0.002).abs() < 0.0006);
    }
}
