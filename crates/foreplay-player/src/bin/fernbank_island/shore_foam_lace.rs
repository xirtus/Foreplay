// SPDX-License-Identifier: MPL-2.0
//! Baked foam lace for the Surf Cove swash: a tileable network of holes whose
//! values are ranked to a standard normal, so "foam covers 30 % of the area"
//! is a plain threshold. The water shader compares the simulated foam density
//! with this field (thickness `T = mean(D) - spread(D) * G`), which replaces
//! the old Voronoi `swash_lace` web that read as an even honeycomb.
//!
//! Ported from Zicore/swash (MIT, Copyright (c) 2026 Zicore), commit
//! 339d120f44c268ef43c3d9b30b94b7cc63fcadc8:
//! Mirrors `seed`, `relax`, `raster_lace`, `histogram`/`cumulate`, `rank_lace`
//! and `finish_lace` (src/render/foam/foamBake.wgsl) with the lace layer
//! parameters of `createFoamTextures` (src/render/foam/foamTextures.ts).
//! Swash bakes on the GPU at start-up; this port runs the same steps once on
//! the CPU at a smaller size. Licence text:
//! docs/design/neptune-swash-shoreline-review/SWASH-LICENSE.txt.

/// World size of one lace tile, metres (Swash `foam_LACE_TILE`).
pub(super) const LACE_TILE_M: f32 = 6.4;
/// Texels per tile edge. 1.25 cm per texel.
pub(super) const LACE_SIZE: usize = 512;
/// Stored values are `G` mapped from [-LACE_RANGE, LACE_RANGE] to 0..1.
pub(super) const LACE_RANGE: f32 = 3.0;

const GRID: usize = 48;
const SALT: u32 = 3;
const R_MIN: f32 = 0.20;
const R_MAX: f32 = 1.45;
const R_POW: f32 = 2.2;
const KEEP: f32 = 1.0;
const CONTACT: f32 = 0.97;
const ATTRACT: f32 = 0.1;
const REACH: f32 = 0.3;
const ROAM: f32 = 1.2;
const CLUSTER: f32 = 0.4;
const CLUSTER_FREQ: f32 = 8.0;
const SMOOTHING: f32 = 12.0;
const RELAX_STEPS: usize = 60;
const BINS: usize = 4096;
/// How far thick foam runs ahead of thin foam, metres per unit of G.
const SKEW_M: f32 = 0.020;

fn pcg(v: [u32; 3]) -> [u32; 3] {
    let mut x = [
        v[0].wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
        v[1].wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
        v[2].wrapping_mul(1_664_525).wrapping_add(1_013_904_223),
    ];
    x[0] = x[0].wrapping_add(x[1].wrapping_mul(x[2]));
    x[1] = x[1].wrapping_add(x[2].wrapping_mul(x[0]));
    x[2] = x[2].wrapping_add(x[0].wrapping_mul(x[1]));
    for value in &mut x {
        *value ^= *value >> 16;
    }
    x[0] = x[0].wrapping_add(x[1].wrapping_mul(x[2]));
    x[1] = x[1].wrapping_add(x[2].wrapping_mul(x[0]));
    x[2] = x[2].wrapping_add(x[0].wrapping_mul(x[1]));
    x
}

fn rand3(c: [u32; 2], key: u32) -> [f32; 3] {
    let r = pcg([c[0], c[1], key.wrapping_add(SALT.wrapping_mul(7919))]);
    r.map(|v| (v >> 8) as f32 / 16_777_216.0)
}

/// Gradient noise with an integer period, about -1..1.
fn noise(p: [f32; 2], period: u32, key: u32) -> f32 {
    let c = [p[0].floor(), p[1].floor()];
    let f = [p[0] - c[0], p[1] - c[1]];
    let w = f.map(|f| f * f * f * (f * (f * 6.0 - 15.0) + 10.0));
    let period_i = period as i32;
    let mut s = 0.0;
    for k in 0..4u32 {
        let o = [k & 1, k >> 1];
        let cell = [
            ((c[0] as i32 + o[0] as i32 + period_i * 64).rem_euclid(period_i)) as u32,
            ((c[1] as i32 + o[1] as i32 + period_i * 64).rem_euclid(period_i)) as u32,
        ];
        let a = rand3(cell, key)[0] * std::f32::consts::TAU;
        let g = a.cos() * (f[0] - o[0] as f32) + a.sin() * (f[1] - o[1] as f32);
        let ux = if o[0] == 1 { w[0] } else { 1.0 - w[0] };
        let uy = if o[1] == 1 { w[1] } else { 1.0 - w[1] };
        s += g * ux * uy;
    }
    s * 1.55
}

#[derive(Clone, Copy)]
struct Disc {
    x: f32,
    y: f32,
    r: f32,
}

fn wrap_index(cx: i32, cy: i32) -> usize {
    let g = GRID as i32;
    (cy.rem_euclid(g) * g + cx.rem_euclid(g)) as usize
}

/// Shift that brings a disc fetched through the wrapped index next to cell c.
fn shift(c: i32) -> f32 {
    (c as f32 / GRID as f32).floor() * GRID as f32
}

fn seed() -> Vec<Disc> {
    let mut discs = Vec::with_capacity(GRID * GRID);
    for y in 0..GRID as u32 {
        for x in 0..GRID as u32 {
            let a = rand3([x, y], 11);
            let b = rand3([x, y], 23);
            let freq = CLUSTER_FREQ;
            let cl = 0.5
                + 0.5
                    * noise(
                        [
                            (x as f32 + 0.5) * freq / GRID as f32,
                            (y as f32 + 0.5) * freq / GRID as f32,
                        ],
                        freq as u32,
                        5,
                    );
            let survive = 1.0 + (2.0 * cl * cl * 1.6 - 1.0) * CLUSTER;
            let alive = b[0] < KEEP * survive;
            let r = R_MIN + (R_MAX - R_MIN) * a[2].powf(R_POW);
            discs.push(Disc {
                x: x as f32 + 0.5 + (a[0] - 0.5) * 0.95,
                y: y as f32 + 0.5 + (a[1] - 0.5) * 0.95,
                r: if alive { r } else { 0.0 },
            });
        }
    }
    discs
}

fn relax(input: &[Disc]) -> Vec<Disc> {
    let mut out = input.to_vec();
    for y in 0..GRID as i32 {
        for x in 0..GRID as i32 {
            let i = (y as usize) * GRID + x as usize;
            let me = input[i];
            if me.r <= 0.0 {
                continue;
            }
            let mut push = [0.0_f32; 2];
            for dy in -3..=3 {
                for dx in -3..=3 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let cx = x + dx;
                    let cy = y + dy;
                    let o = input[wrap_index(cx, cy)];
                    if o.r <= 0.0 {
                        continue;
                    }
                    let d = [me.x - (o.x + shift(cx)), me.y - (o.y + shift(cy))];
                    let l = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-4);
                    let touch = (me.r + o.r) * CONTACT;
                    let share = o.r * o.r / (me.r * me.r + o.r * o.r);
                    if l < touch {
                        let k = (touch - l) * share / l;
                        push[0] += d[0] * k;
                        push[1] += d[1] * k;
                    } else if l < touch + REACH {
                        let k = ATTRACT * (l - touch).min(0.15) * share / l;
                        push[0] -= d[0] * k;
                        push[1] -= d[1] * k;
                    }
                }
            }
            let home = [x as f32 + 0.5, y as f32 + 0.5];
            let px = me.x + (push[0] * 0.55).clamp(-0.25, 0.25);
            let py = me.y + (push[1] * 0.55).clamp(-0.25, 0.25);
            out[i].x = home[0] + (px - home[0]).clamp(-ROAM, ROAM);
            out[i].y = home[1] + (py - home[1]).clamp(-ROAM, ROAM);
        }
    }
    out
}

/// Raw lace field: smooth distance to the nearest holes, largest in the knots
/// where three holes meet, lowest in the middle of big holes.
fn raster_lace(discs: &[Disc], size: usize) -> Vec<f32> {
    let g = GRID as f32;
    let f0 = (g * 0.42).round();
    let f1 = (g * 0.95).round();
    let f2 = (g * 2.3).round();
    let s0 = (g * 0.16).round();
    let s1 = (g * 0.34).round();
    let l0 = (g * 1.25).round();
    let l1 = (g * 2.4).round();
    let r0 = (g * 4.6).round();
    let r1 = (g * 9.7).round();
    let shapes: Vec<[f32; 3]> = (0..discs.len())
        .map(|k| rand3([k as u32, 97], 83))
        .collect();
    let mut raw = vec![0.0_f32; size * size];
    for py in 0..size {
        for px in 0..size {
            let uv = [
                (px as f32 + 0.5) / size as f32,
                (py as f32 + 0.5) / size as f32,
            ];
            let at = |f: f32, key: u32| noise([uv[0] * f, uv[1] * f], f as u32, key);
            let mut p = [uv[0] * g, uv[1] * g];
            p[0] += at(f0, 41) * 0.46 + at(f1, 47) * 0.24 + at(f2, 59) * 0.07;
            p[1] += at(f0, 43) * 0.46 + at(f1, 53) * 0.24 + at(f2, 61) * 0.07;
            let cell = [p[0].floor() as i32, p[1].floor() as i32];
            let mut acc = 0.0_f32;
            for dy in -3..=3 {
                for dx in -3..=3 {
                    let cx = cell[0] + dx;
                    let cy = cell[1] + dy;
                    let k = wrap_index(cx, cy);
                    let o = discs[k];
                    if o.r <= 0.0 {
                        continue;
                    }
                    let shape = shapes[k];
                    let mut d = [p[0] - o.x - shift(cx), p[1] - o.y - shift(cy)];
                    // Elongated along a random direction.
                    let a = shape[0] * std::f32::consts::PI;
                    let e = [a.cos(), a.sin()];
                    let along = (d[0] * e[0] + d[1] * e[1]) * (1.0 / (1.0 + 0.6 * shape[1]) - 1.0);
                    d[0] += e[0] * along;
                    d[1] += e[1] * along;
                    // Each hole is a soft bowl; a weak hole stays shallow and
                    // keeps a veil long after its neighbours are clear.
                    let s = ((d[0] * d[0] + d[1] * d[1]).sqrt() - o.r) / (0.55 + 0.45 * o.r);
                    let soft = if s < 0.0 {
                        let t = ((shape[2] - 0.30) / 0.32).clamp(0.0, 1.0);
                        s * (0.22 + (1.0 - 0.22) * t * t * (3.0 - 2.0 * t))
                    } else {
                        s
                    };
                    acc += (-soft * SMOOTHING).exp();
                }
            }
            let mut v = -acc.max(1e-12).ln() / SMOOTHING;
            // Slow change of the mesh, knots along the threads, ragged edges.
            v += at(s0, 67) * 0.13 + at(s1, 71) * 0.12;
            v += at(l0, 101) * 0.13 + at(l1, 103) * 0.075;
            v += at(r0, 73) * 0.040 + at(r1, 79) * 0.016;
            raw[py * size + px] = 0.5 - v * 0.22;
        }
    }
    raw
}

/// Cumulative distribution of the raw field, smoothed over neighbouring bins
/// so counting noise does not show up as contour lines.
fn cdf(raw: &[f32]) -> Vec<f32> {
    let mut bins = vec![0u32; BINS];
    for &v in raw {
        bins[(v.clamp(0.0, 0.99999) * BINS as f32) as usize] += 1;
    }
    let total = raw.len().max(1) as f32;
    let mut run = 0u32;
    for bin in &mut bins {
        run += *bin;
        *bin = run;
    }
    let w = 48_i32;
    (0..=BINS as i32)
        .map(|i| {
            let mut sum = 0.0_f32;
            for k in -w..=w {
                let j = i + k - 1;
                if j >= 0 {
                    sum += bins[j.min(BINS as i32 - 1) as usize] as f32;
                }
            }
            sum / (2 * w + 1) as f32 / total
        })
        .collect()
}

fn rank(cdf: &[f32], v: f32) -> f32 {
    let x = v.clamp(0.0, 0.99999) * BINS as f32;
    let i = x as usize;
    cdf[i] + (cdf[i + 1] - cdf[i]) * (x - i as f32)
}

/// Inverse normal distribution (rational fit, enough for a texture).
fn probit(u: f32) -> f32 {
    let p = u.clamp(0.0005, 0.9995);
    let q = p.min(1.0 - p);
    let t = (-2.0 * q.ln()).sqrt();
    let z = t
        - (2.515517 + 0.802853 * t + 0.010328 * t * t)
            / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
    if p < 0.5 { -z } else { z }
}

/// Bake the lace: Gaussian rank `G` (mean 0, deviation 1) per texel, row
/// major, `size` x `size`, tileable. +y of the texture is the run-up
/// direction (towards the beach): thick foam leads with a crisp edge.
pub(super) fn bake_lace(size: usize) -> Vec<f32> {
    let mut discs = seed();
    for _ in 0..RELAX_STEPS {
        discs = relax(&discs);
    }
    let raw = raster_lace(&discs, size);
    let cdf = cdf(&raw);
    let n = size as i32;
    let lace_rank = |x: f32, y: f32| -> f32 {
        let cx = x.floor() as i32;
        let cy = y.floor() as i32;
        let a = raw[(cy.rem_euclid(n) * n + cx.rem_euclid(n)) as usize];
        let b = raw[((cy + 1).rem_euclid(n) * n + cx.rem_euclid(n)) as usize];
        probit(rank(&cdf, a + (b - a) * (y - y.floor())))
    };
    let reach = SKEW_M * size as f32 / LACE_TILE_M;
    let mut ranked = vec![0.0_f32; size * size];
    for py in 0..size {
        for px in 0..size {
            let (x, y) = (px as f32, py as f32);
            let mut g = lace_rank(x, y);
            // Low G = thick foam = carried farther: damped fixed point of
            // G = field(y + reach * G).
            for _ in 0..6 {
                g += (lace_rank(x, y + reach * g.clamp(-2.5, 2.5)) - g) * 0.7;
            }
            ranked[py * size + px] = g;
        }
    }
    // Final channel: 3x3 tent filter of G.
    let mut out = vec![0.0_f32; size * size];
    for py in 0..n {
        for px in 0..n {
            let mut mean = 0.0;
            for j in -1..=1_i32 {
                for i in -1..=1_i32 {
                    let w = ((2 - i.abs()) * (2 - j.abs())) as f32 / 16.0;
                    mean += ranked[((py + j).rem_euclid(n) * n + (px + i).rem_euclid(n)) as usize] * w;
                }
            }
            out[(py * n + px) as usize] = mean;
        }
    }
    out
}

/// Encode a baked field to R8 texels with a full box-filtered mip chain
/// (level 0 first). Averaging G at distance turns the lace into its mean
/// veil, which is the correct far response of a thresholded pattern.
pub(super) fn encode_mips(lace: &[f32], size: usize) -> Vec<Vec<u8>> {
    let mut level: Vec<f32> = lace
        .iter()
        .map(|g| ((g / LACE_RANGE) * 0.5 + 0.5).clamp(0.0, 1.0))
        .collect();
    let mut n = size;
    let mut mips = Vec::new();
    loop {
        mips.push(level.iter().map(|v| (v * 255.0).round() as u8).collect());
        if n == 1 {
            break;
        }
        let half = n / 2;
        let mut next = vec![0.0_f32; half * half];
        for y in 0..half {
            for x in 0..half {
                next[y * half + x] = 0.25
                    * (level[2 * y * n + 2 * x]
                        + level[2 * y * n + 2 * x + 1]
                        + level[(2 * y + 1) * n + 2 * x]
                        + level[(2 * y + 1) * n + 2 * x + 1]);
            }
        }
        level = next;
        n = half;
    }
    mips
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shore_foam_lace_is_a_ranked_normal_field() {
        let size = 128;
        let lace = bake_lace(size);
        let n = lace.len() as f32;
        let mean = lace.iter().sum::<f32>() / n;
        let var = lace.iter().map(|g| (g - mean) * (g - mean)).sum::<f32>() / n;
        assert!(mean.abs() < 0.08, "mean {mean}");
        assert!((0.75..1.1).contains(&var.sqrt()), "deviation {}", var.sqrt());
        // A threshold means a share of the area: G < 0 covers about half.
        let below = lace.iter().filter(|g| **g < 0.0).count() as f32 / n;
        assert!((0.42..0.58).contains(&below), "share below 0: {below}");
        // Not a flat field and deterministic.
        assert_eq!(lace, bake_lace(size));
    }

    #[test]
    fn shore_foam_lace_tiles_without_a_seam() {
        let size = 128;
        let lace = bake_lace(size);
        let mut edge = 0.0_f32;
        let mut inner = 0.0_f32;
        for y in 0..size {
            edge += (lace[y * size + size - 1] - lace[y * size]).abs();
            inner += (lace[y * size + size / 2] - lace[y * size + size / 2 - 1]).abs();
        }
        assert!(edge < inner * 1.6, "seam step {edge} vs inner step {inner}");
    }
}
