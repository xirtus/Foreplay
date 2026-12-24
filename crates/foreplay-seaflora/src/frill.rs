// SPDX-License-Identifier: MPL-2.0
//! Ruffles are not drawn, they are grown. A kelp blade or a sheet of sea lettuce is frilled because
//! its rim grows longer than its middle: the extra length has nowhere to go but out of the plane.
//! [`Frill::grow`] does just that. It starts with a flat sheet, lets the rim grow a little at a
//! time and lets the sheet settle after each step (position based dynamics: threads that keep
//! their length, a weak resistance to folding). The waves come out by themselves, small ones on
//! thin sheets and long ones on thick ones, and no two are alike.
use crate::rng::{Rng, wander};
use bevy_math::{Vec2, Vec3};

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
        // each rim grows in patches, not evenly
        let patches: Vec<f32> = (0..ny * 2).map(|_| rng.range(0.55, 1.45)).collect();
        let grown = |i: usize, j: usize| {
            let u = across(i);
            let patch = patches[(j / 3) * 2 + usize::from(u > 0.0)];
            // the far end is a rim too
            let end = ((j as f32 / (ny - 1) as f32 - 0.55) / 0.45).max(0.0);
            self.excess * patch * u.abs().max(end * end * self.crown).powf(self.edge)
        };
        let flat = p.clone();
        let steps = 90;
        for step in 0..steps + 30 {
            let g = (step as f32 / steps as f32).min(1.0);
            let rest = |a: usize, b: usize, (i, j): (usize, usize)| {
                let d = flat[b] - flat[a];
                let more = grown(i, j) * g;
                Vec2::new(d.x * (1.0 + more * self.crown), d.y * (1.0 + more)).length()
            };
            for _ in 0..4 {
                for j in 0..ny {
                    for i in 0..nx {
                        let a = at(i, j);
                        if i + 1 < nx {
                            pull(&mut p, a, a + 1, rest(a, a + 1, (i, j)), 0.9);
                        }
                        if j + 1 < ny {
                            pull(&mut p, a, a + nx, rest(a, a + nx, (i, j)), 0.9);
                            if i + 1 < nx {
                                pull(&mut p, a, a + nx + 1, rest(a, a + nx + 1, (i, j)), 0.35);
                                pull(&mut p, a + 1, a + nx, rest(a + 1, a + nx, (i, j)), 0.35);
                            }
                        }
                        // folding brings threads two apart too close: push them back, only weakly
                        let bend = 0.02 + 0.3 * self.stiff;
                        if i + 2 < nx {
                            push(&mut p, a, a + 2, rest(a, a + 2, (i, j)), bend);
                        }
                        if j + 2 < ny {
                            push(&mut p, a, a + 2 * nx, rest(a, a + 2 * nx, (i, j)), bend);
                        }
                    }
                }
                // the middle stays a quiet line: whoever lays the sheet bends that line
                for (j, q) in p.chunks_exact_mut(nx).enumerate() {
                    let mid = (q[(nx - 1) / 2] + q[nx / 2]) * 0.5;
                    let off = Vec3::new(0.0, row * j as f32, 0.0) - mid;
                    for v in q {
                        *v += off * Vec3::new(1.0, 0.6, 0.5);
                    }
                }
            }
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

fn pull(p: &mut [Vec3], a: usize, b: usize, rest: f32, k: f32) {
    let d = p[b] - p[a];
    let l = d.length();
    if l > 1e-7 {
        let m = d * ((l - rest) / l * 0.5 * k);
        p[a] += m;
        p[b] -= m;
    }
}

fn push(p: &mut [Vec3], a: usize, b: usize, rest: f32, k: f32) {
    if p[a].distance_squared(p[b]) < rest * rest {
        pull(p, a, b, rest, k);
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
