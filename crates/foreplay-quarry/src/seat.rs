// SPDX-License-Identifier: MPL-2.0
//! How a rock sits in the ground: what scatter needs to keep grass out of it and moss round it.

use crate::grid::Grid;

/// Height given where no rock stands over the ground.
pub const NO_ROCK: f32 = -1.0e9;

/// A square grid over the ground in the rock's own space, row by row along z, x fastest.
/// The same layout as `iguazu::HeightField`.
#[derive(Clone, Debug, PartialEq)]
pub struct GroundGrid {
    pub width: usize,
    pub depth: usize,
    /// Place of the first value.
    pub origin_xz: [f32; 2],
    /// Step between values, metres.
    pub cell: f32,
    pub values: Vec<f32>,
}

impl GroundGrid {
    /// Bilinear value. Past the border, the border's value plus the way to it, so a
    /// distance stays a distance.
    #[must_use]
    pub fn at(&self, x: f32, z: f32) -> f32 {
        let q = [
            (x - self.origin_xz[0]) / self.cell,
            (z - self.origin_xz[1]) / self.cell,
        ];
        let c = [
            q[0].clamp(0.0, (self.width - 1) as f32),
            q[1].clamp(0.0, (self.depth - 1) as f32),
        ];
        let (dx, dz) = (q[0] - c[0], q[1] - c[1]);
        let i = [
            (c[0] as usize).min(self.width - 2),
            (c[1] as usize).min(self.depth - 2),
        ];
        let t = [c[0] - i[0] as f32, c[1] - i[1] as f32];
        let v = |a: usize, b: usize| self.values[i[0] + a + self.width * (i[1] + b)];
        let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
        l(l(v(0, 0), v(1, 0), t[0]), l(v(0, 1), v(1, 1), t[0]), t[1])
            + (dx * dx + dz * dz).sqrt() * self.cell
    }
}

/// The footprint and the top of whatever a grid holds, `l` metres long, standing on y = 0.
#[must_use]
pub fn seat(g: &Grid, l: f32) -> (GroundGrid, GroundGrid) {
    let [nx, ny, nz] = g.n;
    // a rim of open ground, so the distance is known a little way out
    let rim = ((0.12 * l / g.h) as usize).max(4);
    let side = nx.max(nz) + 2 * rim;
    let (ox, oz) = ((side - nx) / 2, (side - nz) / 2);
    let origin_xz = [g.origin.x - ox as f32 * g.h, g.origin.z - oz as f32 * g.h];
    let make = |values| GroundGrid {
        width: side,
        depth: side,
        origin_xz,
        cell: g.h,
        values,
    };
    let row = |y: f32| (((y - g.origin.y) / g.h).round().max(0.0) as usize).min(ny - 1);
    // The foot is everything over the ground up to a hand's breadth, so a blade of grass does
    // not come up through a low overhang.
    let (y0, y1) = (row(0.0), row(0.05f32.min(0.12 * l)));
    let mut foot = vec![false; side * side];
    let mut top = vec![NO_ROCK; side * side];
    for z in 0..nz {
        for x in 0..nx {
            let k = x + ox + side * (z + oz);
            foot[k] = (y0..=y1).any(|y| g.at(x, y, z) < 0.0);
            for y in (y0..ny - 1).rev() {
                let (a, b) = (g.at(x, y, z), g.at(x, y + 1, z));
                if a < 0.0 {
                    let t = if b > a {
                        (-a / (b - a)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    top[k] = g.origin.y + (y as f32 + t) * g.h;
                    break;
                }
            }
        }
    }
    let to_rock = far(&foot, side);
    let clear: Vec<bool> = foot.iter().map(|f| !f).collect();
    let to_air = far(&clear, side);
    let dist = to_rock
        .iter()
        .zip(&to_air)
        // the border lies half way between the last cell in and the first cell out
        .map(|(a, b)| {
            g.h * if *a > 0.0 {
                a.sqrt() - 0.5
            } else {
                0.5 - b.sqrt()
            }
        })
        .collect();
    (make(dist), make(top))
}

/// Squared distance, in cells, to the nearest set cell (Felzenszwalb and Huttenlocher).
fn far(set: &[bool], n: usize) -> Vec<f32> {
    const BIG: f32 = 1.0e12;
    let mut d: Vec<f32> = set.iter().map(|s| if *s { 0.0 } else { BIG }).collect();
    let mut f = vec![0.0; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0.0f32; n + 1];
    let mut pass = |start: usize, step: usize, d: &mut [f32]| {
        for i in 0..n {
            f[i] = d[start + i * step];
        }
        let mut k = 0;
        v[0] = 0;
        z[0] = f32::NEG_INFINITY;
        z[1] = f32::INFINITY;
        for q in 1..n {
            let meet = |p: usize| {
                (f64::from(f[q]) + (q * q) as f64 - f64::from(f[p]) - (p * p) as f64)
                    / (2 * (q - p)) as f64
            };
            let mut s = meet(v[k]) as f32;
            while s <= z[k] {
                k -= 1;
                s = meet(v[k]) as f32;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f32::INFINITY;
        }
        k = 0;
        for q in 0..n {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let e = q as f32 - v[k] as f32;
            d[start + q * step] = e * e + f[v[k]];
        }
    };
    for x in 0..n {
        pass(x, n, &mut d);
    }
    for y in 0..n {
        pass(y * n, 1, &mut d);
    }
    d
}
