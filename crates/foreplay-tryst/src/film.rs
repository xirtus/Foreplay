// SPDX-License-Identifier: MPL-2.0
//! A sheet of falling water that tears apart, simulated once and played back for ever.
//!
//! Water leaves a ledge as a whole sheet with some turbulence in it. In the air nothing holds it
//! back: slow parts are caught by fast ones and gather into threads, thin parts open into holes,
//! and surface tension draws the threads into beads. Free fall meanwhile stretches the lot. This
//! follows a patch of such a sheet on particles and a grid (the particle-in-cell method, Harlow
//! 1964), in a frame that stretches with the fall, so the patch never leaves its grid.
//!
//! The patch wraps round both ways, along the ledge and in the time the water left it, so
//! [`Film::layers`] can be laid along any ledge: look up `(along / WIDTH, left_at / PERIOD)` in
//! the layer for the water's time in the air. Nothing scrolls and nothing is simulated in the game.

use std::f32::consts::TAU;

/// Metres of ledge the patch covers.
pub const WIDTH: f32 = 4.0;
/// Seconds of flow it covers.
pub const PERIOD: f32 = 1.0;
/// Texels along the ledge and along the fall.
pub const SIZE: [usize; 2] = [256, 512];
/// Moments kept, evenly from the ledge to [`AIR`] seconds later.
pub const LAYERS: usize = 40;
pub const AIR: f32 = 2.0;
/// Speed at the ledge the stretching starts from, m/s.
pub const START_SPEED: f32 = 2.0;

const GRAVITY: f32 = 9.81;
const STEPS_PER_LAYER: usize = 2;
/// Turbulence in the water as it leaves, m/s.
const TURBULENCE: f32 = 0.27;

/// Metres of fall per second of flow, `air` seconds after the ledge.
#[must_use]
pub fn stretch(air: f32) -> f32 {
    START_SPEED.hypot(GRAVITY * air)
}

#[derive(Debug, Clone)]
pub struct Film {
    /// Per layer, how much water stands at each texel against the even sheet: `n / (n + 1)` as a
    /// byte, so 128 is as much as at the ledge and 0 is a hole. Rows run along the fall.
    pub layers: Vec<Vec<u8>>,
}

#[derive(Clone, Copy)]
struct Bit {
    // texels
    at: [f32; 2],
    // m/s against the falling frame
    vel: [f32; 2],
}

/// Waves that fit the patch: a turbulent velocity for any place on it.
struct Eddies(Vec<([f32; 2], f32, [f32; 2])>);

impl Eddies {
    fn new(seed: u32, sizes: [f32; 2], count: usize, rms: f32) -> Self {
        let mut s = seed;
        let mut dice = || {
            s = s.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
            let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
            ((w >> 22) ^ w) as f32 / u32::MAX as f32
        };
        let tall = START_SPEED * PERIOD;
        let mut waves: Vec<_> = (0..count)
            .map(|i| {
                let size = sizes[0] * (sizes[1] / sizes[0]).powf((i as f32 + dice()) / count as f32);
                let turn = dice() * TAU;
                let k = [(turn.cos() * WIDTH / size).round(), (turn.sin() * tall / size).round()];
                // Kolmogorov: speed goes with the cube root of the size
                let speed = size.cbrt();
                let way = dice() * TAU;
                (k, dice() * TAU, [way.cos() * speed, way.sin() * speed])
            })
            .filter(|w| w.0 != [0.0, 0.0])
            .collect();
        let power: f32 = waves.iter().map(|w| 0.25 * (w.2[0].powi(2) + w.2[1].powi(2))).sum();
        for w in &mut waves {
            w.2 = w.2.map(|v| v * rms / power.sqrt().max(1e-6));
        }
        Self(waves)
    }

    /// On every texel.
    fn field(&self) -> Vec<[f32; 2]> {
        let [nx, ny] = SIZE;
        let mut out = vec![[0.0; 2]; nx * ny];
        for (k, phase, v) in &self.0 {
            // cos(a + b) from its parts, so the waves cost no cosine per texel
            let cols: Vec<_> = (0..nx).map(|x| (k[0] * x as f32 / nx as f32 * TAU).sin_cos()).collect();
            for (y, row) in out.chunks_exact_mut(nx).enumerate() {
                let (sy, cy) = (k[1] * y as f32 / ny as f32 * TAU + phase).sin_cos();
                for (o, (sx, cx)) in row.iter_mut().zip(&cols) {
                    let c = cx * cy - sx * sy;
                    o[0] += v[0] * c;
                    o[1] += v[1] * c;
                }
            }
        }
        out
    }
}

/// The four texels round a place, and their shares.
fn corners(at: [f32; 2]) -> [(usize, f32); 4] {
    let [nx, ny] = SIZE;
    let (x, y) = (at[0].floor(), at[1].floor());
    let (u, v) = (at[0] - x, at[1] - y);
    let (x0, y0) = (x as usize % nx, y as usize % ny);
    let (x1, y1) = ((x0 + 1) % nx, (y0 + 1) % ny);
    [(y0 * nx + x0, (1.0 - u) * (1.0 - v)), (y0 * nx + x1, u * (1.0 - v)), (y1 * nx + x0, (1.0 - u) * v), (y1 * nx + x1, u * v)]
}

/// Softens over the neighbours, 1 2 1 each way.
fn soften(n: &[f32]) -> Vec<f32> {
    let [nx, ny] = SIZE;
    let mut a = vec![0.0; n.len()];
    for (o, r) in a.chunks_exact_mut(nx).zip(n.chunks_exact(nx)) {
        for x in 0..nx {
            o[x] = 0.25 * (r[(x + nx - 1) % nx] + r[(x + 1) % nx]) + 0.5 * r[x];
        }
    }
    let mut b = vec![0.0; n.len()];
    for y in 0..ny {
        let (up, down) = ((y + ny - 1) % ny * nx, (y + 1) % ny * nx);
        for x in 0..nx {
            b[y * nx + x] = 0.25 * (a[up + x] + a[down + x]) + 0.5 * a[y * nx + x];
        }
    }
    b
}

impl Film {
    /// Lets a sheet tear apart. A second or two of work on one core.
    #[must_use]
    pub fn tear(seed: u32) -> Self {
        let [nx, ny] = SIZE;
        let start = Eddies::new(seed, [2.0, 0.22], 90, TURBULENCE).field();
        // the air tugs at the sheet, harder the faster it falls
        let tug = Eddies::new(seed ^ 0x5bd1, [0.7, 0.07], 90, 1.0).field();
        // four particles a texel, set out evenly: an even sheet has no grain
        let mut bits: Vec<Bit> = (0..4 * nx * ny)
            .map(|i| {
                let (x, y) = (i % (2 * nx), i / (2 * nx));
                let at = [x as f32 * 0.5 + 0.25, y as f32 * 0.5 + 0.25];
                Bit { at, vel: start[(y / 2) * nx + x / 2] }
            })
            .collect();
        let dt = AIR / ((LAYERS - 1) * STEPS_PER_LAYER) as f32;
        let mut layers = Vec::with_capacity(LAYERS);
        for step in 0..=(LAYERS - 1) * STEPS_PER_LAYER {
            let air = step as f32 * dt;
            let mut n = vec![0.0f32; nx * ny];
            let mut flow = vec![[0.0f32; 2]; nx * ny];
            for b in &bits {
                for (c, w) in corners(b.at) {
                    n[c] += 0.25 * w;
                    flow[c][0] += 0.25 * w * b.vel[0];
                    flow[c][1] += 0.25 * w * b.vel[1];
                }
            }
            let soft = soften(&n);
            if step % STEPS_PER_LAYER == 0 {
                layers.push(soft.iter().map(|n| (n / (n + 1.0) * 255.0).round() as u8).collect());
            }
            // metres per texel, now
            let tall = stretch(air) * PERIOD / ny as f32;
            let cell = [WIDTH / nx as f32, tall];
            let wide = soften(&soften(&soft));
            // the pull of surface tension toward thicker water, and the push back once it is round
            let hold: Vec<f32> = wide.iter().zip(&soft).map(|(w, n)| 0.009 * w.min(5.0) - 0.02 * (n - 7.0).max(0.0)).collect();
            let gust = 0.028 * (GRAVITY * air).powi(2).min(120.0);
            // stretching slows what moves along the fall (it moves into water going its way)
            let slows = stretch(air) / stretch(air + dt);
            for b in &mut bits {
                let (mut mean, mut mass, mut push) = ([0.0; 2], 0.0, [0.0; 2]);
                for (c, w) in corners(b.at) {
                    let (x, y) = (c % nx, c / nx);
                    let dx = hold[y * nx + (x + 1) % nx] - hold[y * nx + (x + nx - 1) % nx];
                    let dy = hold[(y + 1) % ny * nx + x] - hold[(y + ny - 1) % ny * nx + x];
                    // thick water shrugs the air off
                    let light = gust / (0.6 + soft[c]);
                    push[0] += w * (dx / (2.0 * cell[0]) + light * tug[c][0]);
                    push[1] += w * (dy / (2.0 * cell[1]) + light * tug[c][1]);
                    mean[0] += w * flow[c][0];
                    mean[1] += w * flow[c][1];
                    mass += w * n[c];
                }
                // water that meets water goes on together
                let stick = 1.0 - (-dt * 14.0 * mass.min(4.0)).exp();
                for a in 0..2 {
                    b.vel[a] += (mean[a] / mass.max(1e-6) - b.vel[a]) * stick + push[a] * dt;
                }
                b.vel[1] *= slows;
                b.at[0] = (b.at[0] + b.vel[0] * dt / cell[0]).rem_euclid(nx as f32);
                b.at[1] = (b.at[1] + b.vel[1] * dt / cell[1]).rem_euclid(ny as f32);
            }
        }
        Self { layers }
    }

    /// Water against the even sheet at a texel of a layer.
    #[must_use]
    pub fn water(&self, layer: usize, x: usize, y: usize) -> f32 {
        let v = f32::from(self.layers[layer][y * SIZE[0] + x]) / 255.0;
        v / (1.0 - v).max(1.0 / 255.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sheet_leaves_whole_and_tears_into_threads_without_losing_water() {
        let t = std::time::Instant::now();
        let film = Film::tear(7);
        eprintln!("torn in {:?}", t.elapsed());
        if let Ok(dir) = std::env::var("FILM_DUMP") {
            for (i, l) in film.layers.iter().enumerate() {
                std::fs::write(format!("{dir}/{i:02}.raw"), l).unwrap();
            }
        }
        let texels = (SIZE[0] * SIZE[1]) as f32;
        let holes = |l: usize| (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| (x, y))).filter(|&(x, y)| film.water(l, x, y) < 0.25).count() as f32 / texels;
        let total = |l: usize| (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| (x, y))).map(|(x, y)| film.water(l, x, y)).sum::<f32>() / texels;
        assert!(holes(0) < 0.001, "whole at the ledge");
        assert!(holes(8) < holes(20) && holes(20) < holes(LAYERS - 1), "opens as it falls");
        assert!((0.3..0.9).contains(&holes(LAYERS - 1)), "{}", holes(LAYERS - 1));
        for l in [0, 10, 25, LAYERS - 1] {
            assert!((total(l) - 1.0).abs() < 0.05, "layer {l} holds {}", total(l));
        }
    }
}
