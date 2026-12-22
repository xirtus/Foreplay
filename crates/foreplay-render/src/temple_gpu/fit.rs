// SPDX-License-Identifier: MPL-2.0
//! Coastal Temple material cooker. All targets below are authored analytic
//! responses, not measurements of real fabrics or a learned texture dataset.
//! The surrounding shader supplies the palette, lighting and lookup tables.
//! Here we fit *multipliers* for those palettes and residuals for two dyes.
//!
//! The 6→8→13 KAN uses prescribed feature edges (periodic coordinates,
//! exposure, abrasion, ridge profile and joint wear). Ridge regression fits
//! all output channels simultaneously against degree-four Chebyshev bases.
//! The seven RGB surfaces each use two contiguous bicubic Bernstein patches.
//! See `kan`, `edge` and `polynomial` in shade.wgsl for the consuming layout.

use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MaterialFit {
    /// Destination, source, then T0..T4, with both layers concatenated.
    pub(crate) kan: [[f32; 760]; 2],
    /// Stone, moss, boards, needles, brass, roof and sky. Each RGB channel
    /// occupies 16 consecutive floats per half, with the split axis varying fastest.
    pub(crate) rgb: [[[f32; 48]; 2]; 7],
}

/// A common fit for all island variants. A seed selects the reflectance
/// of the finish within ±2.5%. Scaling every Bernstein coefficient scales
/// the fitted function itself. Neither the sky nor the dye changes with rain.
pub(crate) fn materials(seed: u32) -> MaterialFit {
    static BASE: OnceLock<MaterialFit> = OnceLock::new();
    let mut result = BASE
        .get_or_init(|| MaterialFit {
            kan: std::array::from_fn(fit_kan),
            rgb: std::array::from_fn(fit_patch),
        })
        .clone();
    let finish = 0.975 + 0.05 * (seed >> 24) as f32 / 255.0;
    for x in result.rgb[..6].iter_mut().flatten().flatten() {
        *x *= finish;
    }
    result
}

// Accumulate only the lower triangle of XᵀX. Multiple right-hand sides
// share the same Cholesky factor. Redundant harmonics such as T2(sin u)
// and -T2(cos u) require a positive ridge for a unique solution.
struct LeastSquares<const N: usize, const C: usize> {
    gram: [[f64; N]; N],
    rhs: [[f64; C]; N],
}

impl<const N: usize, const C: usize> LeastSquares<N, C> {
    fn new() -> Self {
        Self {
            gram: [[0.; N]; N],
            rhs: [[0.; C]; N],
        }
    }

    fn add(&mut self, x: [f64; N], y: [f64; C]) {
        for (i, &xi) in x.iter().enumerate() {
            for (a, &xj) in self.gram[i].iter_mut().zip(&x[..=i]) {
                *a += xi * xj;
            }
            for (b, yc) in self.rhs[i].iter_mut().zip(y) {
                *b += xi * yc;
            }
        }
    }

    fn solve(self) -> [[f64; C]; N] {
        let Self {
            gram: mut a,
            rhs: mut b,
        } = self;
        let ridge = 1e-7 * a[0][0];
        for i in 0..N {
            a[i][i] += ridge;
            for j in 0..=i {
                let dot: f64 = a[i][..j].iter().zip(&a[j]).map(|(x, y)| x * y).sum();
                let d = a[i][j] - dot;
                a[i][j] = if j == i { d.sqrt() } else { d / a[j][j] };
            }
            let (prior, row) = b.split_at_mut(i);
            for (k, rhs) in row[0].iter_mut().enumerate() {
                for (j, r) in prior.iter().enumerate() {
                    *rhs -= a[i][j] * r[k];
                }
                *rhs /= a[i][i];
            }
        }
        for i in (0..N).rev() {
            let (left, later) = b.split_at_mut(i + 1);
            for (k, rhs) in left[i].iter_mut().enumerate() {
                for (row, r) in a[i + 1..].iter().zip(later.iter()) {
                    *rhs -= row[i] * r[k];
                }
                *rhs /= a[i][i];
            }
        }
        b
    }
}

/// Yarn crossings in the red cloak and directional tooling on the bronze.
/// For cloth, paired warp and weft ridges occlude one another. On metal
/// the broader grooves run across the surface with a weaker transverse ripple.
/// Concentrating wear on upward-facing facets couples slope and abrasion.
/// Channels follow the FNTC order: AO, RGB, relief, two tints, specular,
/// three normal offsets, roughness, then grazing response. Base levels are
/// calibrated to retain the previous cloak and bronze color balance.
fn fabric_target(slot: usize, [su, cu, sv, cv, slope, wear]: [f64; 6]) -> [f64; 13] {
    let warp = cu * cu - su * su;
    let weft = cv * cv - sv * sv;
    let ridge = if slot == 0 {
        0.5 * (warp + weft)
    } else {
        0.75 * warp + 0.25 * sv
    };
    let relief = ridge / (1.0 + 0.22 * ridge * ridge);
    let facet = 0.5 * (slope + wear);
    let polish = facet / (1.0 + 0.3 * facet * facet);
    if slot == 0 {
        let crossing = warp * weft;
        [
            0.024 + 0.055 * relief,
            -0.062 + 0.07 * relief + 0.035 * wear,
            0.268 + 0.060 * crossing + 0.070 * polish,
            0.276 + 0.053 * wear + 0.025 * cv,
            0.070 * relief + 0.018 * crossing,
            0.033 + 0.052 * su,
            0.259 + 0.060 * polish,
            0.100 + 0.072 * slope,
            0.182 + 0.065 * su,
            0.092 + 0.055 * sv,
            -0.238 + 0.056 * relief,
            -0.171 - 0.060 * polish + 0.025 * crossing,
            0.067 + 0.030 * cu,
        ]
    } else {
        let patina = (1.0 - wear) / (2.0 + 0.65 * (1.0 + wear));
        [
            0.008 + 0.068 * relief,
            0.237 + 0.072 * (0.42 - patina) + 0.028 * relief,
            0.052 + 0.106 * (patina - 0.42),
            0.082 - 0.072 * polish + 0.025 * sv,
            -0.002 + 0.060 * relief + 0.012 * cv,
            -0.097 + 0.080 * polish,
            -0.068 + 0.065 * slope,
            0.091 + 0.080 * polish + 0.025 * relief,
            0.274 + 0.036 * su,
            0.252 + 0.054 * sv,
            0.081 + 0.064 * relief,
            0.020 + 0.13 * (patina - 0.42),
            -0.005 + 0.045 * cu,
        ]
    }
}

fn chebyshev(x: f64) -> [f64; 4] {
    let xx = x * x;
    [
        x,
        2.0 * xx - 1.0,
        x * (4.0 * xx - 3.0),
        8.0 * xx * (xx - 1.0) + 1.0,
    ]
}

fn feature_edges(slot: usize) -> [[f64; 30]; 8] {
    let mut edges = [[0.0; 30]; 8];
    for (i, row) in edges.iter_mut().take(6).enumerate() {
        row[5 * i + 1] = 1.0;
    }
    if slot == 0 {
        edges[6][7] = 0.5; // T2(cos u)
        edges[6][17] = 0.5; // T2(cos v)
    } else {
        edges[6][7] = 0.75;
        edges[6][11] = 0.25; // sin v
    }
    edges[7][21] = 0.5;
    edges[7][26] = 0.5;
    edges
}

// Sample the unit circle by rational parametrization, avoiding platform
// sin/cos implementations during fitting. Rotate one arc by quarter turns.
fn circle(i: usize) -> [f64; 2] {
    let t = (i % 4) as f64 * 0.25;
    let s = 2.0 * t / (1.0 + t * t);
    let c = (1.0 - t * t) / (1.0 + t * t);
    match i / 4 {
        0 => [s, c],
        1 => [c, -s],
        2 => [-s, -c],
        _ => [-c, s],
    }
}

fn fit_kan(slot: usize) -> [f32; 760] {
    let hidden = feature_edges(slot);
    let mut ls = LeastSquares::<33, 13>::new();
    for u in 0..16 {
        let [su, cu] = circle(u);
        for v in 0..16 {
            let [sv, cv] = circle(v);
            for slope in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                for wear in [-1.0, -0.5, 0.0, 0.5, 1.0] {
                    let input = [su, cu, sv, cv, slope, wear];
                    let mut features = [1.0; 33];
                    for (j, row) in hidden.iter().enumerate() {
                        let mut h = 0.0;
                        for (edge, x) in row.chunks_exact(5).zip(input) {
                            h += edge[0] + edge[1] * x + edge[2] * (2.0 * x * x - 1.0);
                        }
                        features[1 + 4 * j..5 + 4 * j].copy_from_slice(&chebyshev(h));
                    }
                    ls.add(features, fabric_target(slot, input));
                }
            }
        }
    }
    let weights = ls.solve();
    let mut out = [0.0; 760];
    for (dst, src) in out.iter_mut().zip(hidden.iter().flatten()) {
        *dst = *src as f32;
    }
    for (ch, row) in out[240..].chunks_exact_mut(40).enumerate() {
        // All T0 terms are identical. Keep a single intercept per channel.
        row[0] = weights[0][ch] as f32;
        for (i, edge) in row.chunks_exact_mut(5).enumerate() {
            for k in 1..5 {
                edge[k] = weights[4 * i + k][ch] as f32;
            }
        }
    }
    out
}

/// Two normalized masks are supplied per pixel by surface_color. Use a
/// bounded pore response for basalt, a moisture response for foliage, a
/// dark knot core for wood, a cool oxidation veil on brass and edge glaze
/// on tiles. The seventh surface maps sun proximity and elevation to a
/// warm horizon, with the solar disc added separately by the shader.
fn patch_target(id: usize, u: f64, v: f64) -> [f64; 3] {
    if id == 6 {
        let scatter = 1.0 + 0.116 * u * 1.5 / (0.5 + u);
        return [
            0.99 - 1.02 * v + 0.125 * v * v * v,
            0.76 - 0.35 * v - 0.17 * v * v,
            0.53 + 0.34 * v - 0.44 * v * v,
        ]
        .map(|c| c * scatter);
    }
    let base = 0.72 + 0.38 * u + 0.15 * v;
    let pore = (1.0 - u) * (1.0 - v) / (1.0 + 0.8 * u);
    let wet = v / (0.55 + v) - 0.43;
    let knot = (v - 0.5) * (v - 0.5);
    let (weight, tint) = match id {
        0 => (pore - 0.20, [-0.060, -0.043, -0.020]),
        1 => (wet, [-0.065, 0.12, -0.080]),
        2 => (1.0 / (1.0 + 6.0 * knot) - 0.73, [-0.032, -0.058, -0.084]),
        3 => (wet, [-0.042, 0.078, -0.095]),
        4 => (pore - 0.20, [-0.104, 0.058, 0.083]),
        5 => ((u * v).powi(2) - 0.11, [0.046, 0.075, 0.092]),
        _ => unreachable!("seven material slots"),
    };
    tint.map(|c| base + c * weight)
}

fn bernstein(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t]
}

/// Split along the steepest response axis. The seam is a single fitted
/// column shared by both patches, including after binary16 quantisation.
fn fit_patch(id: usize) -> [[f32; 48]; 2] {
    let mut ls = LeastSquares::<28, 3>::new();
    for i in 0..=32 {
        let x = i as f64 / 32.0;
        let side = usize::from(i >= 16);
        let bx = bernstein(x * 2.0 - side as f64);
        for j in 0..=16 {
            let y = j as f64 / 16.0;
            let mut row = [0.; 28];
            for (iy, wy) in bernstein(y).into_iter().enumerate() {
                for (ix, wx) in bx.into_iter().enumerate() {
                    row[iy * 7 + side * 3 + ix] = wx * wy;
                }
            }
            let (u, v) = if matches!(id, 1..=3) { (y, x) } else { (x, y) };
            ls.add(row, patch_target(id, u, v));
        }
    }
    let weights = ls.solve();
    std::array::from_fn(|side| {
        std::array::from_fn(|k| weights[(k % 16) / 4 * 7 + 3 * side + k % 4][k / 16] as f32)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Round finite, small coefficients to the binary16 grid before evaluation.
    // Use arithmetic rather than the renderer codec so the tests stand alone.
    fn half(x: f32) -> f64 {
        assert!(x.is_finite() && x.abs() < 2.0);
        let exponent = ((x.abs().to_bits() >> 23) as i32 - 127).max(-14);
        let unit = 2.0f64.powi(exponent - 10);
        (f64::from(x) / unit).round_ties_even() * unit
    }

    // Independent forward recurrence over the flattened upload layout.
    fn layer<const IN: usize, const OUT: usize>(w: &[f64], input: [f64; IN]) -> [f64; OUT] {
        assert_eq!(w.len(), 5 * IN * OUT);
        std::array::from_fn(|j| {
            let mut y = 0.0;
            for (i, x) in input.iter().enumerate() {
                let offset = 5 * (j * IN + i);
                let mut a = 1.0;
                let mut b = *x;
                y += w[offset] + x * w[offset + 1];
                for k in 2..=4 {
                    (a, b) = (b, 2.0 * x * b - a);
                    y += w[offset + k] * b;
                }
            }
            y
        })
    }

    // Decode with de Casteljau interpolation rather than the fit basis.
    fn cubic(row: &[f64], t: f64) -> f64 {
        let mut p = [row[0], row[1], row[2], row[3]];
        for n in (1..4).rev() {
            for i in 0..n {
                p[i] += t * (p[i + 1] - p[i]);
            }
        }
        p[0]
    }

    #[derive(Default)]
    struct Errors {
        count: usize,
        sum: f64,
        peak: f64,
    }
    impl Errors {
        fn add(&mut self, actual: f64, expected: f64) {
            let d = (actual - expected).abs();
            self.sum += d * d;
            self.count += 1;
            self.peak = self.peak.max(d);
        }
        fn check(&self, name: &str, id: usize, rms_limit: f64, peak_limit: f64) {
            let rms = (self.sum / self.count as f64).sqrt();
            eprintln!(
                "{name} {id}, {} scalars, rms {rms:.7}, peak {:.7}",
                self.count, self.peak
            );
            assert!(rms <= rms_limit && self.peak <= peak_limit);
        }
    }

    #[test]
    fn half_kan_matches_held_out_phases_and_wear() {
        for (slot, raw) in materials(42).kan.iter().enumerate() {
            let w = raw.map(half);
            let mut errs = Errors::default();
            for i in 0..4096 {
                let t = i as f64 + 0.5;
                let (su, cu) = (t * 1.731).sin_cos();
                let (sv, cv) = (t * 2.193).sin_cos();
                let x = [
                    su,
                    cu,
                    sv,
                    cv,
                    2.0 * (t * 0.618034).fract() - 1.0,
                    2.0 * (t * 0.414214).fract() - 1.0,
                ];
                let h: [f64; 8] = layer(&w[..240], x);
                let y: [f64; 13] = layer(&w[240..], h);
                for (value, expected) in y.into_iter().zip(fabric_target(slot, x)) {
                    errs.add(value, expected);
                }
            }
            errs.check("KAN", slot, 0.001, 0.006);
        }
    }

    #[test]
    fn half_patches_match_held_out_grid_including_sky() {
        let cooked = materials(0xff00_0000);
        for (id, raw) in cooked.rgb.iter().enumerate() {
            let mut errs = Errors::default();
            let halves = raw.map(|p| p.map(half));
            for row in 0..12 {
                assert_eq!(halves[0][4 * row + 3], halves[1][4 * row]);
            }
            for i in 0..32 {
                for j in 0..32 {
                    let u = (i as f64 + 0.5) / 32.0;
                    let v = (j as f64 + 0.5) / 32.0;
                    let target = patch_target(id, u, v);
                    let (x, v) = if matches!(id, 1..=3) { (v, u) } else { (u, v) };
                    let side = usize::from(x >= 0.5);
                    let u = x * 2.0 - side as f64;
                    let patch = halves[side];
                    for (ch, values) in patch.chunks_exact(16).enumerate() {
                        let row: [f64; 4] = std::array::from_fn(|k| cubic(&values[4 * k..], u));
                        let finish = if id == 6 { 1.0 } else { 1.025 };
                        errs.add(cubic(&row, v), target[ch] * finish);
                    }
                }
            }
            errs.check("RGB", id, 0.004, 0.012);
        }
    }

    #[test]
    fn refits_repeat_and_finish_does_not_change_the_sky_or_dyes() {
        let a = materials(0);
        let b = materials(u32::MAX);
        assert_eq!(a.kan, std::array::from_fn(fit_kan));
        assert_eq!(a.kan, b.kan);
        assert_eq!(a.rgb[6], b.rgb[6]);
        assert_eq!(a.rgb[6], fit_patch(6));
        for i in 0..6 {
            assert_ne!(a.rgb[i], b.rgb[i]);
        }
    }
}
