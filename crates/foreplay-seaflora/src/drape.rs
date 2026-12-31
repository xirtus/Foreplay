// SPDX-License-Identifier: MPL-2.0
//! Kelp is not a leaf: it has no stiff rib, it hangs in the water like wet cloth. [`Drape`] takes
//! a flat blade, tears it into straps, fixes its base and lets it settle in moving water: threads
//! that keep their length, a rim that has grown longer than the middle, a little weight, drag, and
//! eddies. It is solved once per shape (position based dynamics) and then reused.
use crate::rng::{Rng, wander};
use crate::{Dial, Style};
use bevy_math::{Quat, Vec2, Vec3};
use std::borrow::Cow;

/// What hangs, and the water it hangs in. Metres and seconds.
#[derive(Clone, Copy, Debug)]
pub struct Drape {
    pub length: f32,
    /// From the middle to the rim of the whole blade.
    pub half_width: f32,
    /// How wide the whole blade is along its length, 0 to 1 each.
    pub outline: fn(f32) -> f32,
    /// How many straps the swell has torn it into; 1 leaves it whole.
    pub straps: usize,
    /// How much longer the rims have grown than the middle.
    pub excess: f32,
    /// 0 is film, 1 is thick leather.
    pub stiff: f32,
    /// Which way the base points.
    pub base: Vec3,
    /// How far the base curls over by itself before it hangs, in radians.
    pub curl: f32,
    /// How it sinks, in metres a second squared: 0 floats in place, 0.3 hangs.
    pub weight: f32,
    /// The water while it settles, in metres a second.
    pub stream: Vec3,
    /// Eddies, against the stream.
    pub eddies: f32,
    /// It lies on the ground here, below its base.
    pub floor: f32,
    /// Threads across one strap, and along.
    pub grid: [usize; 2],
}

/// A settled blade; its base is the origin.
#[derive(Clone, Debug)]
pub struct Draped {
    pub straps: usize,
    pub grid: [usize; 2],
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Metres across the whole blade from its middle, and along it, when it lay flat.
    pub flat: Vec<Vec2>,
    /// Half the width of the strap there.
    pub half: Vec<f32>,
}

impl Draped {
    #[must_use]
    pub const fn index(&self, strap: usize, across: usize, along: usize) -> usize {
        (strap * self.grid[1] + along) * self.grid[0] + across
    }

    /// The same blade stiffer or limper, flatter or more ruffled, without solving it again. The
    /// middle of every strap keeps its length.
    pub(crate) fn styled(&self, style: &Style) -> Cow<'_, Self> {
        if style.plain(Dial::Softness) && style.plain(Dial::Ruffle) {
            Cow::Borrowed(self)
        } else {
            let [soft, ruffle] = [Dial::Softness, Dial::Ruffle].map(|d| style.times(d));
            // leather hardly waves: past the usual it takes more to see it
            Cow::Owned(self.reshaped(soft, ruffle + 1.5 * (ruffle - 1.0).max(0.0)))
        }
    }

    fn reshaped(&self, soft: f32, ruffle: f32) -> Self {
        let [nx, ny] = self.grid;
        let mut out = self.clone();
        for k in 0..self.straps {
            let mid = |j: usize| self.points[self.index(k, nx / 2, j)];
            let across =
                |j: usize| self.points[self.index(k, nx - 1, j)] - self.points[self.index(k, 0, j)];
            let start = (mid(2.min(ny - 1)) - mid(0)).normalize_or(Vec3::Y);
            let mut at = mid(0);
            for j in 0..ny {
                let step = mid(j) - mid(j.saturating_sub(1));
                let was = (mid((j + 1).min(ny - 1)) - mid(j.saturating_sub(1))).normalize_or(start);
                // stiff: it goes on the way it starts; limp: its own weight takes it down
                let t = j as f32 / (ny - 1) as f32;
                let to = |d: Vec3| {
                    if soft < 1.0 {
                        (d * soft + start * (1.0 - soft) * (0.35 + 0.65 * d.dot(start).max(0.0)))
                            .normalize_or(start)
                    } else {
                        (d - Vec3::Y * ((soft - 1.0) * 1.6 * ease(t * 2.5))).normalize_or(d)
                    }
                };
                at += to(step.normalize_or(start)) * step.length();
                let turn = Quat::from_rotation_arc(was, to(was));
                // the way across, without its small waves
                let side = (j.saturating_sub(4)..(j + 5).min(ny))
                    .map(across)
                    .sum::<Vec3>()
                    .normalize_or(Vec3::X);
                for i in 0..nx {
                    let q = self.index(k, i, j);
                    let d = self.points[q] - mid(j);
                    let flat = side * d.dot(side);
                    out.points[q] = at + turn * (flat + (d - flat) * ruffle);
                }
            }
        }
        // straps that were one blade stay one blade
        for k in 1..self.straps {
            for j in 0..ny {
                let (a, b) = (self.index(k - 1, nx - 1, j), self.index(k, 0, j));
                if self.points[a].distance_squared(self.points[b]) < 1e-10 {
                    let mid = (out.points[a] + out.points[b]) * 0.5;
                    (out.points[a], out.points[b]) = (mid, mid);
                }
            }
        }
        out.normals = self
            .normals
            .iter()
            .enumerate()
            .map(|(q, n)| {
                // each normal turns the way the cloth round it has turned
                let (i, j, k) = (q % nx, q / nx % ny, q / (nx * ny));
                let frame = |p: &[Vec3]| {
                    let x = p[self.index(k, (i + 1).min(nx - 1), j)]
                        - p[self.index(k, i.saturating_sub(1), j)];
                    let y = p[self.index(k, i, (j + 1).min(ny - 1))]
                        - p[self.index(k, i, j.saturating_sub(1))];
                    let f = x.cross(y).normalize_or(*n);
                    let x = x.normalize_or(f.any_orthonormal_vector());
                    [x, f, x.cross(f)]
                };
                let (was, is) = (frame(&self.points), frame(&out.points));
                (is[0] * n.dot(was[0]) + is[1] * n.dot(was[1]) + is[2] * n.dot(was[2]))
                    .normalize_or(is[1])
            })
            .collect();
        out
    }
}

#[inline(always)]
fn solve_slice_pair(
    (ax, ay, az): (&mut [f32], &mut [f32], &mut [f32]),
    (bx, by, bz): (&mut [f32], &mut [f32], &mut [f32]),
    half_rest: &[f32],
    half_pull: f32,
) {
    let n = half_rest.len();
    for i in 0..n {
        let dx = bx[i] - ax[i];
        let dy = by[i] - ay[i];
        let dz = bz[i] - az[i];
        let l2 = dx * dx + dy * dy + dz * dz;
        let inv = 1.0 / l2.max(1e-12).sqrt();
        let s = half_pull - half_rest[i] * inv;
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

#[inline(always)]
fn solve_pair(
    px: &mut [f32],
    py: &mut [f32],
    pz: &mut [f32],
    a: usize,
    b: usize,
    half_rest: f32,
    half_pull: f32,
) {
    let dx = px[b] - px[a];
    let dy = py[b] - py[a];
    let dz = pz[b] - pz[a];
    let l2 = dx * dx + dy * dy + dz * dz;
    let inv = 1.0 / l2.max(1e-12).sqrt();
    let s = half_pull - half_rest * inv;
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

fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

impl Drape {
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn settle(&self, seed: u64) -> Draped {
        let [nx, ny] = self.grid;
        let n = self.straps.max(1);
        let mut rng = Rng::new(seed ^ 0xD4A9);
        // where the tears run, how deep they go, and how much of each strap has worn away
        let mut edges = vec![-1.0_f32];
        for _ in 0..n {
            edges.push(edges[edges.len() - 1] + rng.range(0.55, 1.45));
        }
        let all = edges[n] + 1.0;
        for e in &mut edges {
            *e = (*e + 1.0) / all * 2.0 - 1.0;
        }
        let mut tears: Vec<f32> = (0..=n).map(|_| rng.range(0.13, 0.46)).collect();
        (tears[0], tears[n]) = (2.0, 2.0);
        let left: Vec<f32> = (0..n)
            .map(|_| if n > 1 { rng.range(0.35, 1.25) } else { 1.0 })
            .collect();
        let at = |k: usize, i: usize, j: usize| (k * ny + j) * nx + i;
        let mut flat = vec![Vec2::ZERO; n * nx * ny];
        let mut half = vec![0.0; n * nx * ny];
        for k in 0..n {
            let wide = edges[k + 1] - edges[k];
            for j in 0..ny {
                let t = j as f32 / (ny - 1) as f32;
                let w = self.half_width * (self.outline)(t).max(0.01);
                let gap = |tear: f32| 0.13 * wide * ease((t - tear) / 0.4);
                let (mut a, mut b) = (edges[k] + gap(tears[k]), edges[k + 1] - gap(tears[k + 1]));
                if n > 1 {
                    // straps end narrow and blunt
                    let end = 0.26 * (b - a) * ((t - 0.72) / 0.28).max(0.0).powi(2);
                    (a, b) = (a + end, b - end);
                }
                let y = if t < 0.5 {
                    t
                } else {
                    0.5 + (t - 0.5) * left[k]
                };
                for i in 0..nx {
                    let u = i as f32 / (nx - 1) as f32;
                    let ragged = if j + 1 == ny {
                        rng.range(-0.012, 0.012)
                    } else {
                        0.0
                    };
                    flat[at(k, i, j)] =
                        Vec2::new((a + (b - a) * u) * w, (y + ragged) * self.length);
                    half[at(k, i, j)] = (b - a) * 0.5 * w;
                }
            }
        }

        let base = self.base.normalize_or(Vec3::Y);
        let side = Vec3::Y.cross(base).normalize_or(Vec3::X);
        let face = side.cross(base);
        // the base is thick: it bends in an arc of its own, cupped like a hand
        let held = if self.curl > 0.0 { (ny / 7).max(2) } else { 2 };
        let arc = held as f32 / (ny - 1) as f32 * self.length;
        let cup = self.half_width * 0.85;
        let mut p: Vec<Vec3> = flat
            .iter()
            .map(|f| {
                let (mut at, mut left) = (Vec3::ZERO, f.y.max(0.0));
                let bend = |s: f32| Quat::from_axis_angle(side, self.curl * (s / arc).min(1.0));
                let bit = arc / 8.0;
                let mut s = 0.0;
                while left > 0.0 {
                    let go = left.min(bit);
                    at += bend(s + go * 0.5) * base * go;
                    (left, s) = (left - go, s + go);
                }
                let out = bend(f.y) * face;
                if self.curl > 0.0 {
                    let a = f.x / cup;
                    at += side * (a.sin() * cup) - out * ((1.0 - a.cos()) * cup);
                } else {
                    at += side * f.x;
                }
                at + out * (rng.gauss() * 0.002 * f.y.min(0.2) / 0.2)
            })
            .collect();
        let count = p.len();
        let mut px = Vec::with_capacity(count);
        let mut py = Vec::with_capacity(count);
        let mut pz = Vec::with_capacity(count);
        for &pt in &p {
            px.push(pt.x);
            py.push(pt.y);
            pz.push(pt.z);
        }
        let start_x = px.clone();
        let start_y = py.clone();
        let start_z = pz.clone();

        // Partition threads into regular per-type rest-length arrays so every vertical/diagonal/bend
        // inner loop runs stride-1 across `i` without carrying `(a, b)` indices or stalling on
        // consecutive writes to the same vertex.
        let mut grown_tab = vec![0.0_f32; n * nx * ny];
        let patches: Vec<f32> = (0..n * ny * 2).map(|_| rng.range(0.3, 1.7)).collect();
        for k in 0..n {
            for j in 0..ny {
                let row_ease = ease((j as f32 / ny as f32 - 0.05) * 5.0);
                let patch_base = (k * ny + j / 3) * 2;
                for i in 0..nx {
                    let u = i as f32 / (nx - 1) as f32 * 2.0 - 1.0;
                    grown_tab[at(k, i, j)] = 1.0
                        + self.excess
                            * u.abs().powf(2.2)
                            * patches[patch_base + usize::from(u > 0.0)]
                            * row_ease;
                }
            }
        }
        let v_stride = (ny - 1) * nx;
        let h_stride = ny * (nx - 1);
        let d_stride = (ny - 1) * (nx - 1);
        let by_stride = ny.saturating_sub(2) * nx;
        let bx_stride = ny * nx.saturating_sub(2);
        let half_d = 0.5 * 0.35;
        let half_by = 0.5 * (0.03 + 0.20 * self.stiff);
        let half_bx = 0.5 * (0.10 + 0.45 * self.stiff);
        let b5_rows = (0..ny.saturating_sub(5))
            .take_while(|&j| 1.0 - ease(j as f32 / ny as f32 * 3.2) > 0.0)
            .count();
        let mut rest_v = vec![0.0_f32; n * v_stride];
        let mut rest_h = vec![0.0_f32; n * h_stride];
        let mut rest_d1 = vec![0.0_f32; n * d_stride];
        let mut rest_d2 = vec![0.0_f32; n * d_stride];
        let mut rest_by = vec![0.0_f32; n * by_stride];
        let mut rest_bx = vec![0.0_f32; n * bx_stride];
        let mut rest_b5 = vec![0.0_f32; n * b5_rows * nx];
        let b5_hp: Vec<f32> = (0..b5_rows)
            .map(|j| 0.5 * 0.75 * (1.0 - ease(j as f32 / ny as f32 * 3.2)) * self.stiff)
            .collect();
        for k in 0..n {
            let kb = k * ny * nx;
            for j in 0..ny {
                for i in 0..nx {
                    let a = kb + j * nx + i;
                    let grown = grown_tab[a];
                    let fa = flat[a];
                    if j + 1 < ny {
                        rest_v[k * v_stride + j * nx + i] = fa.distance(flat[a + nx]) * grown * 0.5;
                    }
                    if i + 1 < nx {
                        rest_h[k * h_stride + j * (nx - 1) + i] = fa.distance(flat[a + 1]) * 0.5;
                        if j + 1 < ny {
                            rest_d1[k * d_stride + j * (nx - 1) + i] =
                                fa.distance(flat[a + nx + 1]) * (0.5 + 0.5 * grown) * half_d;
                        }
                    }
                    if i > 0 && j + 1 < ny {
                        rest_d2[k * d_stride + j * (nx - 1) + (i - 1)] =
                            fa.distance(flat[a + nx - 1]) * (0.5 + 0.5 * grown) * half_d;
                    }
                    if j + 2 < ny {
                        rest_by[k * by_stride + j * nx + i] =
                            fa.distance(flat[a + 2 * nx]) * grown * half_by;
                    }
                    if j < b5_rows {
                        rest_b5[(k * b5_rows + j) * nx + i] =
                            fa.distance(flat[a + 5 * nx]) * b5_hp[j];
                    }
                    if i + 2 < nx {
                        rest_bx[k * bx_stride + j * (nx - 2) + i] =
                            fa.distance(flat[a + 2]) * half_bx;
                    }
                }
            }
        }
        // neighbours are one blade until the tear between them
        let mut welds = Vec::new();
        for (k, tear) in tears.iter().enumerate().take(n).skip(1) {
            for j in 0..ny {
                if j as f32 / (ny - 1) as f32 <= *tear {
                    welds.push((at(k - 1, nx - 1, j), at(k, 0, j)));
                }
            }
        }

        let own: Vec<(f32, u32)> = (0..n)
            .map(|_| (rng.range(0.7, 1.35), rng.next_u64() as u32))
            .collect();
        let eddy = rng.next_u64() as u32;
        let mut vx = vec![0.0_f32; count];
        let mut vy = vec![0.0_f32; count];
        let mut vz = vec![0.0_f32; count];
        let mut old_x = vec![0.0_f32; count];
        let mut old_y = vec![0.0_f32; count];
        let mut old_z = vec![0.0_f32; count];

        let (step, steps) = (0.05_f32, 220);
        let inv_step_damp = 0.98 / step;
        let speed = self.stream.length().max(0.05) * self.eddies;
        let floor = self.floor;
        let held_c = held.min(ny);
        let strap_len = ny * nx;
        let dm = nx - 1;

        for s in 0..steps {
            let now = s as f32 * step;
            old_x.copy_from_slice(&px);
            old_y.copy_from_slice(&py);
            old_z.copy_from_slice(&pz);
            for (k, &(heavy, seed)) in own.iter().enumerate() {
                let kb = k * strap_len;
                let grav = self.weight * heavy;
                for q in kb + held_c * nx..kb + strap_len {
                    let (cx, cy, cz) = (px[q], py[q], pz[q]);
                    let swx = wander(cy * 5.0 + now * 0.12, eddy)
                        + 0.5 * wander(cz * 9.0 - now * 0.1, seed);
                    let swy = wander(cx * 6.5 - now * 0.1, eddy ^ 5)
                        + 0.5 * wander(cx * 8.0 + cz * 3.0, seed ^ 5);
                    let swz = wander(cx * 4.0 + cy * 4.0 + now * 0.14, eddy ^ 9)
                        + 0.8 * wander(cy * 7.0 + cx * 3.0, seed ^ 9);
                    let vnx = vx[q] + (self.stream.x + swx * speed - vx[q]) * (2.2 * step);
                    let vny = vy[q] + ((self.stream.y + swy * speed - vy[q]) * 2.2 - grav) * step;
                    let vnz = vz[q] + (self.stream.z + swz * speed - vz[q]) * (2.2 * step);
                    vx[q] = vnx;
                    vy[q] = vny;
                    vz[q] = vnz;
                    px[q] = cx + vnx * step;
                    py[q] = cy + vny * step;
                    pz[q] = cz + vnz * step;
                }
            }
            // at the end it only has to get its lengths right
            let iters = if s + 20 < steps { 14 } else { 45 };
            for _ in 0..iters {
                for k in 0..n {
                    let kb = k * strap_len;
                    let pxk = &mut px[kb..kb + strap_len];
                    let pyk = &mut py[kb..kb + strap_len];
                    let pzk = &mut pz[kb..kb + strap_len];
                    let rv = &rest_v[k * v_stride..];
                    let rh = &rest_h[k * h_stride..];
                    let rd1 = &rest_d1[k * d_stride..];
                    let rd2 = &rest_d2[k * d_stride..];
                    let rby = &rest_by[k * by_stride..];
                    let rbx = &rest_bx[k * bx_stride..];
                    let rb5 = &rest_b5[k * b5_rows * nx..];

                    // Vertical (even then odd rows) — split_at_mut proves zero aliasing for SIMD.
                    for phase in 0..2 {
                        for j in (phase..ny - 1).step_by(2) {
                            let r = j * nx;
                            let r2 = r + nx;
                            let (ax, bx) = pxk.split_at_mut(r2);
                            let (ay, by) = pyk.split_at_mut(r2);
                            let (az, bz) = pzk.split_at_mut(r2);
                            solve_slice_pair(
                                (&mut ax[r..r + nx], &mut ay[r..r + nx], &mut az[r..r + nx]),
                                (&mut bx[..nx], &mut by[..nx], &mut bz[..nx]),
                                &rv[r..r + nx],
                                0.5,
                            );
                        }
                    }
                    // Horizontal (even then odd columns).
                    for j in 0..ny {
                        let r = j * nx;
                        let ro = j * dm;
                        for i in (0..dm).step_by(2) {
                            solve_pair(pxk, pyk, pzk, r + i, r + i + 1, rh[ro + i], 0.5);
                        }
                        for i in (1..dm).step_by(2) {
                            solve_pair(pxk, pyk, pzk, r + i, r + i + 1, rh[ro + i], 0.5);
                        }
                    }
                    // Diagonals (even then odd rows) — split_at_mut proves zero aliasing for SIMD.
                    for phase in 0..2 {
                        for j in (phase..ny - 1).step_by(2) {
                            let r = j * nx;
                            let r2 = r + nx;
                            let ro = j * dm;
                            let (ax, bx) = pxk.split_at_mut(r2);
                            let (ay, by) = pyk.split_at_mut(r2);
                            let (az, bz) = pzk.split_at_mut(r2);
                            solve_slice_pair(
                                (&mut ax[r..r + dm], &mut ay[r..r + dm], &mut az[r..r + dm]),
                                (&mut bx[1..1 + dm], &mut by[1..1 + dm], &mut bz[1..1 + dm]),
                                &rd1[ro..ro + dm],
                                half_d,
                            );
                            solve_slice_pair(
                                (&mut ax[r + 1..r + 1 + dm], &mut ay[r + 1..r + 1 + dm], &mut az[r + 1..r + 1 + dm]),
                                (&mut bx[..dm], &mut by[..dm], &mut bz[..dm]),
                                &rd2[ro..ro + dm],
                                half_d,
                            );
                        }
                    }
                    // Along-strand bending (j -> j + 2).
                    if ny > 2 {
                        for j in 0..ny - 2 {
                            let r = j * nx;
                            let r2 = r + 2 * nx;
                            let (ax, bx) = pxk.split_at_mut(r2);
                            let (ay, by) = pyk.split_at_mut(r2);
                            let (az, bz) = pzk.split_at_mut(r2);
                            solve_slice_pair(
                                (&mut ax[r..r + nx], &mut ay[r..r + nx], &mut az[r..r + nx]),
                                (&mut bx[..nx], &mut by[..nx], &mut bz[..nx]),
                                &rby[r..r + nx],
                                half_by,
                            );
                        }
                    }
                    // Thick base arc bending (j -> j + 5).
                    for (j, &hp) in b5_hp.iter().enumerate() {
                        let r = j * nx;
                        let r2 = r + 5 * nx;
                        let (ax, bx) = pxk.split_at_mut(r2);
                        let (ay, by) = pyk.split_at_mut(r2);
                        let (az, bz) = pzk.split_at_mut(r2);
                        solve_slice_pair(
                            (&mut ax[r..r + nx], &mut ay[r..r + nx], &mut az[r..r + nx]),
                            (&mut bx[..nx], &mut by[..nx], &mut bz[..nx]),
                            &rb5[r..r + nx],
                            hp,
                        );
                    }
                    // Cross-strand bending (i -> i + 2).
                    if nx > 2 {
                        let bxm = nx - 2;
                        for j in 0..ny {
                            let r = j * nx;
                            let ro = j * bxm;
                            for i in 0..bxm {
                                solve_pair(pxk, pyk, pzk, r + i, r + i + 2, rbx[ro + i], half_bx);
                            }
                        }
                    }
                }
                for &(a, b) in &welds {
                    let mx = (px[a] + px[b]) * 0.5;
                    let my = (py[a] + py[b]) * 0.5;
                    let mz = (pz[a] + pz[b]) * 0.5;
                    px[a] = mx;
                    px[b] = mx;
                    py[a] = my;
                    py[b] = my;
                    pz[a] = mz;
                    pz[b] = mz;
                }
                for k in 0..n {
                    let kb = k * strap_len;
                    let fix_end = kb + held_c * nx;
                    px[kb..fix_end].copy_from_slice(&start_x[kb..fix_end]);
                    py[kb..fix_end].copy_from_slice(&start_y[kb..fix_end]);
                    pz[kb..fix_end].copy_from_slice(&start_z[kb..fix_end]);
                }
                for y in &mut py {
                    *y = y.max(floor);
                }
            }
            for q in 0..count {
                vx[q] = (px[q] - old_x[q]) * inv_step_damp;
                vy[q] = (py[q] - old_y[q]) * inv_step_damp;
                vz[q] = (pz[q] - old_z[q]) * inv_step_damp;
            }
        }
        for q in 0..count {
            p[q] = Vec3::new(px[q], py[q], pz[q]);
        }

        let mut normals = vec![Vec3::ZERO; p.len()];
        for k in 0..n {
            for j in 0..ny {
                for i in 0..nx {
                    let x = p[at(k, (i + 1).min(nx - 1), j)] - p[at(k, i.saturating_sub(1), j)];
                    let y = p[at(k, i, (j + 1).min(ny - 1))] - p[at(k, i, j.saturating_sub(1))];
                    // soft thick rims: the face rolls over at them
                    let u = i as f32 / (nx - 1) as f32 * 2.0 - 1.0;
                    let n = x.cross(y).normalize_or(face);
                    // only where it is torn: above that the straps are one smooth hand
                    let tear = tears[if u < 0.0 { k } else { k + 1 }];
                    let t = j as f32 / (ny - 1) as f32;
                    let open = if tear > 1.0 {
                        1.0
                    } else {
                        ease((t - tear) / 0.12)
                    };
                    normals[at(k, i, j)] =
                        (n + x.normalize_or(side) * (0.42 * open * u.powi(3))).normalize_or(n);
                }
            }
        }
        for &(a, b) in &welds {
            let mid = (normals[a] + normals[b]).normalize_or(face);
            (normals[a], normals[b]) = (mid, mid);
        }
        Draped {
            straps: n,
            grid: self.grid,
            points: p,
            normals,
            flat,
            half,
        }
    }
}

/// Settles many shapes at once, one thread each.
pub(crate) fn settle_all(shapes: Vec<Drape>, seed: u64) -> Vec<Draped> {
    let many = std::thread::available_parallelism().map_or(4, usize::from);
    let mut out = Vec::with_capacity(shapes.len());
    for (c, some) in shapes.chunks(many).enumerate() {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = some
                .iter()
                .enumerate()
                .map(|(k, s)| scope.spawn(move || s.settle(seed + (c * many + k) as u64)))
                .collect();
            out.extend(jobs.into_iter().map(|j| j.join().expect("a blade settles")));
        });
    }
    out
}

/// Puts a settled blade on a plant.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Hung {
    pub at: Vec3,
    pub yaw: f32,
    pub scale: f32,
    /// Coarse levels widen what is left.
    pub wider: f32,
    /// Every how many threads across a strap, along it, and every how many straps.
    pub skip: [usize; 3],
}

impl Hung {
    pub(crate) fn turn(&self) -> Quat {
        Quat::from_rotation_y(self.yaw)
    }
}
