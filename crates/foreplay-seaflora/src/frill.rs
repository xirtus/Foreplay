// SPDX-License-Identifier: MPL-2.0
//! Ruffles are not drawn, they are grown. A kelp blade or a sheet of sea lettuce is frilled because
//! its rim grows longer than its middle: the extra length has nowhere to go but out of the plane.
//! [`Frill::grow`] does just that. It starts with a flat sheet, lets the rim grow a little at a
//! time and lets the sheet settle after each step (position based dynamics: threads that keep
//! their length, a weak resistance to folding). The waves come out by themselves, small ones on
//! thin sheets and long ones on thick ones, and no two are alike.
use crate::rng::{Rng, wander};
use bevy_math::Vec3;

/// The recipe of one sheet, in metres.
#[derive(Clone, Copy, Debug)]
pub struct Frill {
    pub length: f32,
    /// From the middle to the rim at the widest place.
    pub half_width: f32,
    /// How wide it is along its length, 0 to 1 each.
    pub outline: fn(f32) -> f32,
    /// How much longer the rim grows than the middle (0.3 is thirty percent).
    pub excess: f32,
    /// How closely the growth keeps to the rim: 2 is spread wide, 8 is only the very edge.
    pub edge: f32,
    /// How much the far end frills like the sides do, 0 to 1: a leaf has a tip, a sheet has not.
    pub crown: f32,
    /// 0 is film, 1 is leather.
    pub stiff: f32,
    /// Threads across and along.
    pub grid: [usize; 2],
}

/// A settled sheet: `x` across, `y` along, `z` out of the plane.
#[derive(Clone, Debug)]
pub struct Sheet {
    pub length: f32,
    grid: [usize; 2],
    points: Vec<Vec3>,
    normals: Vec<Vec3>,
    half: Vec<f32>,
}

impl Frill {
    #[must_use]
    pub fn grow(&self, seed: u64) -> Sheet {
        let [nx, ny] = self.grid;
        let mut rng = Rng::new(seed);
        let at = |i: usize, j: usize| j * nx + i;
        let across = |i: usize| i as f32 / (nx - 1) as f32 * 2.0 - 1.0;
        let half: Vec<f32> = (0..ny)
            .map(|j| self.half_width * (self.outline)(j as f32 / (ny - 1) as f32).max(0.004))
            .collect();
        let row = self.length / (ny - 1) as f32;
        let seeds = [rng.next_u64() as u32, rng.next_u64() as u32];
        let mut p = Vec::with_capacity(nx * ny);
        for (j, &half) in half.iter().enumerate() {
            for i in 0..nx {
                // the first faint waves: which way the sheet will give when it grows too long
                let s = row * j as f32 / self.half_width;
                let side = seeds[usize::from(i * 2 > nx)];
                let wave =
                    wander(s * 1.7, side) + 0.6 * wander(s * 4.1, side ^ 9) + 0.25 * rng.gauss();
                let nudge = wave * 0.10 * self.half_width * self.excess.min(1.0) * across(i).abs();
                p.push(Vec3::new(across(i) * half, row * j as f32, nudge));
            }
        }
        // each rim grows in patches, not evenly; precompute growth factor once (avoids 2,880x powf/vertex)
        let patches: Vec<f32> = (0..ny * 2).map(|_| rng.range(0.55, 1.45)).collect();
        let count = nx * ny;
        let inv_nx = 1.0 / (nx - 1) as f32;
        let inv_ny = 1.0 / (ny - 1) as f32;
        let mut grown = Vec::with_capacity(count);
        for j in 0..ny {
            let end = ((j as f32 * inv_ny - 0.55) / 0.45).max(0.0);
            let end_term = end * end * self.crown;
            let patch_row = (j / 3) * 2;
            for i in 0..nx {
                let u = i as f32 * inv_nx * 2.0 - 1.0;
                let patch = patches[patch_row + usize::from(u > 0.0)];
                grown.push(self.excess * patch * u.abs().max(end_term).powf(self.edge));
            }
        }

        // Split positions into SoA f32 arrays for tight cache locality and SIMD-friendly constraint sweeps.
        let mut px = Vec::with_capacity(count);
        let mut py = Vec::with_capacity(count);
        let mut pz = Vec::with_capacity(count);
        let mut flat_x = Vec::with_capacity(count);
        let mut flat_y = Vec::with_capacity(count);
        for v in &p {
            px.push(v.x);
            py.push(v.y);
            pz.push(v.z);
            flat_x.push(v.x);
            flat_y.push(v.y);
        }

        // Precompute flat edge deltas and cache rest lengths per growth step (steps >= 90 reuse g = 1.0).
        let crown = self.crown;
        let bend_k = 0.02 + 0.3 * self.stiff;
        let h_len = ny * (nx - 1);
        let v_len = (ny - 1) * nx;
        let d_len = (ny - 1) * (nx - 1);
        let bx_len = ny * nx.saturating_sub(2);
        let by_len = ny.saturating_sub(2) * nx;

        let mut rest_h = vec![0.0_f32; h_len];
        let mut rest_v = vec![0.0_f32; v_len];
        let mut rest_d1 = vec![0.0_f32; d_len];
        let mut rest_d2 = vec![0.0_f32; d_len];
        let mut rest_bx = vec![0.0_f32; bx_len];
        let mut rest_by = vec![0.0_f32; by_len];

        let steps = 90;
        let mid_lo = (nx - 1) / 2;
        let mid_hi = nx / 2;
        let update_rest = |g: f32,
                           rest_h: &mut [f32],
                           rest_v: &mut [f32],
                           rest_d1: &mut [f32],
                           rest_d2: &mut [f32],
                           rest_bx: &mut [f32],
                           rest_by: &mut [f32]| {
            let mut hi = 0usize;
            let mut vi = 0usize;
            let mut di = 0usize;
            let mut bxi = 0usize;
            let mut byi = 0usize;
            for j in 0..ny {
                let row_off = j * nx;
                for i in 0..nx {
                    let a = row_off + i;
                    let more = grown[a] * g;
                    let sx = 1.0 + more * crown;
                    let sy = 1.0 + more;
                    let fx = flat_x[a];
                    let fy = flat_y[a];
                    if i + 1 < nx {
                        rest_h[hi] = ((flat_x[a + 1] - fx) * sx).abs();
                        hi += 1;
                    }
                    if j + 1 < ny {
                        let b = a + nx;
                        let dx = (flat_x[b] - fx) * sx;
                        let dy = (flat_y[b] - fy) * sy;
                        rest_v[vi] = (dx * dx + dy * dy).sqrt();
                        vi += 1;
                        if i + 1 < nx {
                            let dx1 = (flat_x[b + 1] - fx) * sx;
                            let dy1 = (flat_y[b + 1] - fy) * sy;
                            rest_d1[di] = (dx1 * dx1 + dy1 * dy1).sqrt();
                            let dx2 = (flat_x[b] - flat_x[a + 1]) * sx;
                            let dy2 = (flat_y[b] - flat_y[a + 1]) * sy;
                            rest_d2[di] = (dx2 * dx2 + dy2 * dy2).sqrt();
                            di += 1;
                        }
                    }
                    if i + 2 < nx {
                        rest_bx[bxi] = ((flat_x[a + 2] - fx) * sx).abs();
                        bxi += 1;
                    }
                    if j + 2 < ny {
                        let b = a + 2 * nx;
                        let dx = (flat_x[b] - fx) * sx;
                        let dy = (flat_y[b] - fy) * sy;
                        rest_by[byi] = (dx * dx + dy * dy).sqrt();
                        byi += 1;
                    }
                }
            }
        };

        let half_stretch = 0.5 * 0.9;
        let half_shear = 0.5 * 0.35;
        let half_bend = 0.5 * bend_k;

        for step in 0..steps + 30 {
            if step <= steps {
                let g = step as f32 / steps as f32;
                update_rest(
                    g,
                    &mut rest_h,
                    &mut rest_v,
                    &mut rest_d1,
                    &mut rest_d2,
                    &mut rest_bx,
                    &mut rest_by,
                );
            }
            for _ in 0..4 {
                // Disjoint striped passes remove consecutive RAW dependencies on the same vertex.
                for j in 0..ny {
                    let h_row = j * (nx - 1);
                    let r = j * nx;
                    for i in (0..nx - 1).step_by(2) {
                        pull_soa(&mut px, &mut py, &mut pz, r + i, r + i + 1, rest_h[h_row + i], half_stretch);
                    }
                    for i in (1..nx - 1).step_by(2) {
                        pull_soa(&mut px, &mut py, &mut pz, r + i, r + i + 1, rest_h[h_row + i], half_stretch);
                    }
                }
                for phase in 0..2 {
                    for j in (phase..ny - 1).step_by(2) {
                        let r = j * nx;
                        let r2 = r + nx;
                        let (ax, bx) = px.split_at_mut(r2);
                        let (ay, by) = py.split_at_mut(r2);
                        let (az, bz) = pz.split_at_mut(r2);
                        pull_slice_soa(
                            (&mut ax[r..r + nx], &mut ay[r..r + nx], &mut az[r..r + nx]),
                            (&mut bx[..nx], &mut by[..nx], &mut bz[..nx]),
                            &rest_v[r..r + nx],
                            half_stretch,
                        );
                    }
                }
                let dm = nx - 1;
                for phase in 0..2 {
                    for j in (phase..ny - 1).step_by(2) {
                        let r = j * nx;
                        let r2 = r + nx;
                        let dr = j * dm;
                        let (ax, bx) = px.split_at_mut(r2);
                        let (ay, by) = py.split_at_mut(r2);
                        let (az, bz) = pz.split_at_mut(r2);
                        pull_slice_soa(
                            (&mut ax[r..r + dm], &mut ay[r..r + dm], &mut az[r..r + dm]),
                            (&mut bx[1..1 + dm], &mut by[1..1 + dm], &mut bz[1..1 + dm]),
                            &rest_d1[dr..dr + dm],
                            half_shear,
                        );
                        pull_slice_soa(
                            (&mut ax[r + 1..r + 1 + dm], &mut ay[r + 1..r + 1 + dm], &mut az[r + 1..r + 1 + dm]),
                            (&mut bx[..dm], &mut by[..dm], &mut bz[..dm]),
                            &rest_d2[dr..dr + dm],
                            half_shear,
                        );
                    }
                }
                if nx > 2 {
                    let bxm = nx - 2;
                    for j in 0..ny {
                        let r = j * nx;
                        let br = j * bxm;
                        for i in 0..bxm {
                            push_soa(&mut px, &mut py, &mut pz, r + i, r + i + 2, rest_bx[br + i], half_bend);
                        }
                    }
                }
                if ny > 2 {
                    for j in 0..ny - 2 {
                        let r = j * nx;
                        let r2 = r + 2 * nx;
                        let (ax, bx) = px.split_at_mut(r2);
                        let (ay, by) = py.split_at_mut(r2);
                        let (az, bz) = pz.split_at_mut(r2);
                        push_slice_soa(
                            (&mut ax[r..r + nx], &mut ay[r..r + nx], &mut az[r..r + nx]),
                            (&mut bx[..nx], &mut by[..nx], &mut bz[..nx]),
                            &rest_by[r..r + nx],
                            half_bend,
                        );
                    }
                }
                // the middle stays a quiet line: whoever lays the sheet bends that line
                for j in 0..ny {
                    let r = j * nx;
                    let off_x = -0.5 * (px[r + mid_lo] + px[r + mid_hi]);
                    let off_y = (row * j as f32 - 0.5 * (py[r + mid_lo] + py[r + mid_hi])) * 0.6;
                    let off_z = -0.5 * (pz[r + mid_lo] + pz[r + mid_hi]) * 0.5;
                    for i in 0..nx {
                        px[r + i] += off_x;
                        py[r + i] += off_y;
                        pz[r + i] += off_z;
                    }
                }
            }
        }
        for k in 0..count {
            p[k] = Vec3::new(px[k], py[k], pz[k]);
        }
        let normals = (0..nx * ny)
            .map(|k| {
                let (i, j) = (k % nx, k / nx);
                let x = p[at((i + 1).min(nx - 1), j)] - p[at(i.saturating_sub(1), j)];
                let y = p[at(i, (j + 1).min(ny - 1))] - p[at(i, j.saturating_sub(1))];
                x.cross(y).normalize_or(Vec3::Z)
            })
            .collect();
        Sheet {
            length: self.length,
            grid: self.grid,
            points: p,
            normals,
            half,
        }
    }
}

#[inline(always)]
fn pull_slice_soa(
    (ax, ay, az): (&mut [f32], &mut [f32], &mut [f32]),
    (bx, by, bz): (&mut [f32], &mut [f32], &mut [f32]),
    rest: &[f32],
    half_k: f32,
) {
    for i in 0..rest.len() {
        let dx = bx[i] - ax[i];
        let dy = by[i] - ay[i];
        let dz = bz[i] - az[i];
        let l2 = dx * dx + dy * dy + dz * dz;
        if l2 > 1e-14 {
            let s = (1.0 - rest[i] / l2.sqrt()) * half_k;
            let mx = dx * s;
            let my = dy * s;
            let mz = dz * s;
            ax[i] += mx;
            ay[i] += my;
            az[i] += mz;
            bx[i] -= mx;
            by[i] -= my;
            bz[i] -= mz;
        }
    }
}

#[inline(always)]
fn push_slice_soa(
    (ax, ay, az): (&mut [f32], &mut [f32], &mut [f32]),
    (bx, by, bz): (&mut [f32], &mut [f32], &mut [f32]),
    rest: &[f32],
    half_k: f32,
) {
    for i in 0..rest.len() {
        let dx = bx[i] - ax[i];
        let dy = by[i] - ay[i];
        let dz = bz[i] - az[i];
        let l2 = dx * dx + dy * dy + dz * dz;
        let r = rest[i];
        if l2 < r * r && l2 > 1e-14 {
            let s = (1.0 - r / l2.sqrt()) * half_k;
            let mx = dx * s;
            let my = dy * s;
            let mz = dz * s;
            ax[i] += mx;
            ay[i] += my;
            az[i] += mz;
            bx[i] -= mx;
            by[i] -= my;
            bz[i] -= mz;
        }
    }
}

#[inline(always)]
fn pull_soa(
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    a: usize,
    b: usize,
    rest: f32,
    half_k: f32,
) {
    let dx = px[b] - px[a];
    let dy = py[b] - py[a];
    let dz = pz[b] - pz[a];
    let l2 = dx * dx + dy * dy + dz * dz;
    if l2 > 1e-14 {
        let s = (1.0 - rest / l2.sqrt()) * half_k;
        let mx = dx * s;
        let my = dy * s;
        let mz = dz * s;
        px[a] += mx;
        py[a] += my;
        pz[a] += mz;
        px[b] -= mx;
        py[b] -= my;
        pz[b] -= mz;
    }
}

#[inline(always)]
fn push_soa(
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    a: usize,
    b: usize,
    rest: f32,
    half_k: f32,
) {
    let dx = px[b] - px[a];
    let dy = py[b] - py[a];
    let dz = pz[b] - pz[a];
    let l2 = dx * dx + dy * dy + dz * dz;
    if l2 < rest * rest && l2 > 1e-14 {
        let s = (1.0 - rest / l2.sqrt()) * half_k;
        let mx = dx * s;
        let my = dy * s;
        let mz = dz * s;
        px[a] += mx;
        py[a] += my;
        pz[a] += mz;
        px[b] -= mx;
        py[b] -= my;
        pz[b] -= mz;
    }
}

impl Sheet {
    /// The point and normal at a place across (-1 to 1) and along (0 to 1).
    #[must_use]
    pub fn at(&self, u: f32, t: f32) -> (Vec3, Vec3) {
        let [nx, ny] = self.grid;
        let x = (u.clamp(-1.0, 1.0) + 1.0) * 0.5 * (nx - 1) as f32;
        let y = t.clamp(0.0, 1.0) * (ny - 1) as f32;
        let (i, j) = ((x as usize).min(nx - 2), (y as usize).min(ny - 2));
        let (f, g) = (x - i as f32, y - j as f32);
        let mix = |v: &[Vec3]| {
            let k = j * nx + i;
            v[k].lerp(v[k + 1], f)
                .lerp(v[k + nx].lerp(v[k + nx + 1], f), g)
        };
        (mix(&self.points), mix(&self.normals).normalize_or(Vec3::Z))
    }

    /// Metres from the middle to the rim, as cut before it ruffled.
    #[must_use]
    pub fn half_width(&self, t: f32) -> f32 {
        let y = t.clamp(0.0, 1.0) * (self.half.len() - 1) as f32;
        let j = (y as usize).min(self.half.len() - 2);
        self.half[j] + (self.half[j + 1] - self.half[j]) * (y - j as f32)
    }

    /// How far the sheet reaches out of its plane at most.
    #[must_use]
    pub fn depth(&self) -> f32 {
        self.points.iter().fold(0.0, |m, p| m.max(p.z.abs()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frill_grow_is_deterministic_finite_and_preserves_midline() {
        let frill = Frill {
            length: 0.17,
            half_width: 0.05,
            outline: |t| 0.08 + 0.92 * (t * 1.35).min(1.0).powf(0.8),
            excess: 0.95,
            edge: 1.7,
            crown: 0.8,
            stiff: 0.25,
            grid: [23, 37],
        };
        let a = frill.grow(11);
        let b = frill.grow(11);
        assert_eq!(a.points, b.points);
        assert_eq!(a.normals, b.normals);
        assert!(a.points.iter().all(|p| p.is_finite()));
        assert!(
            a.normals
                .iter()
                .all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-4)
        );
        let (p0, _) = a.at(0.0, 0.0);
        let (p1, _) = a.at(0.0, 1.0);
        assert!(p0.x.abs() < 1e-4 && p1.x.abs() < 1e-4);
        assert!(p1.y > 0.15 && p1.y < 0.20, "unexpected tip y={}", p1.y);
        assert!(a.depth() > 0.005, "expected out-of-plane ruffles, got {}", a.depth());
    }
}
