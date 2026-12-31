// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A grown iris: the stroma is built the way it forms, in layers, on a polar
//! grid (angle x rho, rho 0 at the pupil margin and 1 at the root):
//!
//! 1. pigment fields: pupillary zone inside the collarette, ciliary zone
//!    outside it, with a wavy border, blotches and a darker root ring;
//! 2. trabeculae: hundreds of explicit fibre strands, fine and straight in the
//!    pupillary zone, coarser and wavier outside, splatted as raised ridges;
//! 3. the collarette: a raised zig-zag ridge about a third of the way out;
//! 4. crypts of Fuchs: lozenge pits beside the collarette and in the
//!    periphery that show the dark posterior layer through thin stroma;
//! 5. contraction furrows: broken concentric grooves in the outer zone;
//! 6. the pupillary ruff: the dark crenellated frill at the pupil margin;
//! 7. iris freckles and (light eyes) pale peripheral spots.
//!
//! The result is height (mm), albedo (linear) and a cavity term, sampled with
//! [`IrisMaps::sample`] by (rho, theta). Because features live in rho, pupil
//! dilation stretches the stroma instead of scaling the picture.

use bevy_math::Vec3;

use crate::noise::{Rng, fbm, hash3, smoothstep};
use crate::pigment::{IrisPreset, POSTERIOR_EPITHELIUM, Pigment, stroma_albedo};

/// Colour cells that lie over the stroma. The bright eyes of birds and the
/// silver ones of fish do not come from melanin: they have yellow and red
/// pigments, and plates of crystal that mirror. Linear reflectance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cells {
    /// Round the pupil.
    pub inner: Vec3,
    /// Out to the root.
    pub outer: Vec3,
    /// The very edge of the pupil.
    pub rim: Vec3,
    /// Bare plates of crystal, where the dark cells over them part: their
    /// colour, and how much of the iris they take.
    pub foil: Vec3,
    pub bare: f32,
    /// Another colour below the pupil, as many dogs and wolves have.
    pub low: Option<Vec3>,
    /// Skin in place of fibres, as an octopus has: the crystal shows between
    /// fine dots of the outer colour. How far the dots cover it, 0..1.
    pub dots: f32,
    /// Smooth mother of pearl in place of fibres, as a squid has: folds of the
    /// crystal over the outer colour. How strong they are, 0..1.
    pub pearl: f32,
    /// How high the folds of that crystal stand, in millimetres: a collar round
    /// the pupil, creases and dents, like foil that was crumpled and smoothed.
    pub folds: f32,
}

impl Cells {
    /// Whether it has skin in place of fibres.
    #[must_use]
    pub fn smooth(&self) -> bool {
        self.dots > 0.0 || self.pearl > 0.0
    }
}

/// How far a point lies in the nearest of many dots of uneven size, 0..1.
fn dot_at(x: f32, y: f32, seed: u32) -> f32 {
    let (cx, cy) = (x.floor() as i32, y.floor() as i32);
    let mut most = 0.0f32;
    for i in cx - 1..=cx + 1 {
        for j in cy - 1..=cy + 1 {
            let own = |k: i32| hash3(i, j, k, seed);
            let (dx, dy) = (i as f32 + own(0) - x, j as f32 + own(1) - y);
            let size = 0.22 + 0.38 * own(2);
            most = most.max(smoothstep(size, 0.55 * size, dx.hypot(dy)));
        }
    }
    most
}

/// Height of folded crystal, 0 to about 1, where the iris bulges out like a
/// ball: the eye of a squid. A collar lies round the pupil, wide and hanging
/// below it; a crease runs behind it, another out from it, and dents between.
fn folded(rho: f32, th: f32, seed: u32) -> f32 {
    let out = 0.35 + 0.65 * rho;
    let (x, y) = (out * th.cos(), out * th.sin());
    let soft = |k: f32, s: u32| fbm(x * k + 9.0, y * k + 9.0, 1.0, 0, 3, seed ^ s);
    let low = smoothstep(-0.5, 0.9, (th + 1.9).cos());
    let edge = 0.10 + 0.26 * low + 0.10 * soft(1.7, 0xf01d);
    let collar = smoothstep(edge + 0.15, edge - 0.09, rho) * (0.12 + 0.88 * low);
    // Its lip is rolled.
    let lip = (-((rho - edge + 0.07) / 0.06).powi(2)).exp();
    let groove = |at: f32, wide: f32| (-((rho - at) / wide).powi(2)).exp();
    let back = smoothstep(0.35, 0.95, (th - 2.75).cos());
    let crease = back * groove(0.66 + 0.10 * (th - 2.75) + 0.05 * soft(1.2, 0xf02d), 0.022);
    let ray = (-(((th + 0.95) + 0.5 * rho + 0.3 * soft(1.5, 0xf03d)) / 0.10).powi(2)).exp()
        * smoothstep(0.05, 0.25, rho)
        * smoothstep(0.85, 0.5, rho);
    let dents = 0.85 * soft(1.1, 0xf04d) + 0.13 * soft(3.0, 0xf05d).abs() + 0.012 * soft(9.0, 0xf06d);
    let ball = 1.9 * (1.0 - rho * rho);
    ball + 0.40 * collar + 0.05 * lip * low - 0.20 * crease + 0.16 * ray + dents * smoothstep(0.0, 0.2, rho)
}

/// Recipe for one iris.
#[derive(Debug, Clone, PartialEq)]
pub struct IrisRecipe {
    /// Pupillary-zone pigment (inside the collarette).
    pub inner: Pigment,
    /// Ciliary-zone pigment (outside the collarette).
    pub outer: Pigment,
    /// Colour cells over it, in place of the two pigments.
    pub cells: Option<Cells>,
    /// Collarette position in rho (0 pupil .. 1 root), about 0.3.
    pub collarette: f32,
    /// Number of trabecula strands.
    pub fibres: u32,
    /// Number of crypts of Fuchs.
    pub crypts: u32,
    /// Number of contraction furrows.
    pub furrows: u32,
    /// Number of iris freckles.
    pub freckles: u32,
    /// Darkening of the outer rim of the iris (0..1).
    pub root_ring: f32,
    /// The pale ring old eyes get, 0 none .. 1 strong.
    pub arcus: f32,
    /// Overall stroma relief (1 = typical).
    pub relief: f32,
    /// Random seed (each eye of a person: same seed with a small offset).
    pub seed: u32,
}

impl IrisRecipe {
    /// Recipe from a named colour.
    #[must_use]
    pub fn preset(p: IrisPreset, seed: u32) -> Self {
        let (inner, outer) = p.pigments();
        let light = outer.eumelanin < 1.0;
        Self {
            inner,
            outer,
            cells: None,
            collarette: 0.32,
            fibres: 3400,
            // Light irises show more open crypts; dark ones a smoother velvet.
            crypts: if light { 20 } else { 12 },
            furrows: if light { 4 } else { 6 },
            freckles: if light { 2 } else { 1 },
            root_ring: if light { 1.0 } else { 0.6 },
            arcus: 0.0,
            relief: 1.0,
            seed,
        }
    }
}

/// Baked iris layers on a polar grid.
#[derive(Debug, Clone, PartialEq)]
pub struct IrisMaps {
    /// Angular samples (wraps).
    pub n_theta: usize,
    /// Radial samples from rho 0 to 1.
    pub n_rho: usize,
    /// Stroma height in mm (positive = toward the cornea).
    pub height: Vec<f32>,
    /// Linear albedo.
    pub albedo: Vec<Vec3>,
    /// Relief shading under soft light (about 0.35..1.45), for bakes.
    pub shade: Vec<f32>,
    /// Cavity / local occlusion 0..1 (1 = open).
    pub cavity: Vec<f32>,
}

/// One sample of the iris.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrisSample {
    /// Height in mm.
    pub height: f32,
    /// Linear albedo.
    pub albedo: Vec3,
    /// Cavity 0..1.
    pub cavity: f32,
    /// Relief shading under soft light, for bakes.
    pub shade: f32,
}

impl IrisMaps {
    /// Grow an iris. `n_theta` x `n_rho` grid (2048 x 384 is plenty for 4K).
    #[must_use]
    pub fn grow(r: &IrisRecipe, n_theta: usize, n_rho: usize) -> Self {
        if n_theta == 0 || n_rho == 0 {
            return Self {
                n_theta,
                n_rho,
                height: Vec::new(),
                albedo: Vec::new(),
                shade: Vec::new(),
                cavity: Vec::new(),
            };
        }
        let n = n_theta * n_rho;
        let tau = std::f32::consts::TAU;
        let mut height = vec![0.0f32; n];
        let mut fibre = vec![0.0f32; n];
        let mut posterior = vec![0.0f32; n];
        let mut mel = vec![1.0f32; n];
        let mut pigment = vec![Pigment::new(0.0, 0.0); n];
        let mut cells = vec![Vec3::ZERO; if r.cells.is_some() { n } else { 0 }];
        let mut rng = Rng::new(r.seed ^ 0x1215);
        let seed = r.seed;
        let idx = |i: usize, j: usize| j * n_theta + i;
        let drho = 1.0 / n_rho.saturating_sub(1).max(1) as f32;
        let dth = tau / n_theta as f32;

        // Collarette radius per angle: wavy with sharper zig-zag teeth.
        let teeth = 9.0 + (rng.f() * 6.0).floor();
        let coll = |th: f32| -> f32 {
            let a = th / tau;
            r.collarette
                + 0.025 * fbm(a * 7.0, 0.3, 0.0, 7, 3, seed ^ 0xc011)
                + 0.03 * fbm(a * 31.0, 0.6, 0.0, 31, 2, seed ^ 0xc012)
                + 0.03 * (th * teeth + 1.7 * fbm(a * 5.0, 1.0, 0.0, 5, 2, seed)).sin().abs()
        };

        // Precompute angle-only [coll, rw, rh, ruff_edge] once over 0..n_theta.
        let angle_params: Vec<[f32; 4]> = (0..n_theta)
            .map(|i| {
                let th = i as f32 * dth;
                let a = th / tau;
                [
                    coll(th),
                    0.026 + 0.012 * fbm(a * 23.0, 2.0, 0.0, 23, 2, seed ^ 0xc013).abs(),
                    0.08 * (0.7 + 0.6 * fbm(a * 13.0, 4.0, 0.0, 13, 2, seed ^ 0xc014).abs()),
                    0.016 + 0.006 * fbm(a * 80.0, 0.0, 1.0, 80, 2, seed ^ 0x2ff),
                ]
            })
            .collect();

        // 1. Pigment fields.
        for j in 0..n_rho {
            let rho = j as f32 * drho;
            for i in 0..n_theta {
                let th = i as f32 * dth;
                let a = th / tau;
                let c = angle_params[i][0];
                // The pupillary-zone colour bleeds unevenly into the ciliary
                // zone: flames along the fibres, no drawn edge.
                let bleed = 0.07 * fbm(a * 40.0, rho * 2.0, 6.0, 40, 3, seed ^ 0xb1ed);
                // Colour cells thin out more slowly the further out they reach.
                let soft = if r.cells.is_some() { (r.collarette - 0.22).max(0.0) * 1.7 } else { 0.0 };
                let inner_t = smoothstep(c + 0.13 + bleed + soft, c - 0.05 - soft, rho).powf(1.3);
                let mut p = r.outer.lerp(r.inner, inner_t);
                // Blotches and radial streaks of pigment.
                let blot = fbm(a * 9.0, rho * 3.0, 0.5, 9, 4, seed ^ 0xb107);
                let streak = fbm(a * 60.0, rho * 1.2, 2.0, 60, 2, seed ^ 0x57e4);
                let bundle = fbm(a * 140.0, rho * 0.8, 5.0, 140, 2, seed ^ 0x5b0d);
                let dose = (1.0 + 0.28 * blot + 0.3 * streak + 0.22 * bundle).max(0.3);
                p = p.scaled(dose);
                // Darker ring at the root.
                let ring = smoothstep(0.82, 1.0, rho) * r.root_ring;
                p.eumelanin += ring * (0.6 + p.eumelanin * 0.5);
                if let Some(c) = r.cells {
                    // More of a pigment is deeper, not only darker.
                    let mut hue = c.outer.lerp(c.inner, inner_t);
                    if c.bare > 0.0 {
                        // In torn patches, most of them above and below.
                        let torn = fbm(a * 11.0, rho * 2.2, 3.0, 11, 5, seed ^ 0xf011);
                        let high = 0.30 * (th.sin().abs() - 0.5);
                        let part = torn + high + 1.1 * (c.bare - 0.5);
                        hue = hue.lerp(c.foil, smoothstep(-0.05, 0.40, part) * (1.0 - 0.6 * inner_t));
                    }
                    if c.dots > 0.0 {
                        // Thick above the pupil, thin below, where it shines.
                        let out = 0.30 + 0.70 * rho;
                        let (x, y) = (out * th.cos(), out * th.sin());
                        let patch = fbm(x * 3.0 + 9.0, y * 3.0 + 9.0, 1.0, 0, 3, seed ^ 0xd075);
                        let much = c.dots + 0.35 * y + 0.55 * patch;
                        let dot = dot_at(x * 26.0, y * 26.0, seed ^ 0xd07).max(0.8 * dot_at(x * 41.0, y * 41.0, seed ^ 0xd08));
                        let wash = smoothstep(0.35, 0.95, much);
                        let skin = c.foil.lerp(c.outer * 1.25, 0.75 * wash);
                        hue = skin.lerp(c.outer, dot * smoothstep(0.05, 0.45, much));
                        // Gold where it meets the pupil.
                        hue = hue.lerp(c.inner, smoothstep(0.09, 0.02, rho));
                    }
                    if c.pearl > 0.0 {
                        let out = 0.35 + 0.65 * rho;
                        let (x, y) = (out * th.cos(), out * th.sin());
                        let soft = |k: f32, s: u32| fbm(x * k + 9.0, y * k + 9.0, 1.0, 0, 3, seed ^ s);
                        // Folds run round the pupil and out from it in bows.
                        let bow = (7.0 * out + 1.2 * (th + 2.6 * out).sin() + 2.4 * soft(1.6, 0x9ea1)).sin();
                        // Silver that shines from one side and greys to the other.
                        let side = (th - 0.5).cos() * smoothstep(0.0, 0.5, rho);
                        let shade = smoothstep(-1.1, 1.9, 0.75 * bow + 1.3 * soft(2.2, 0x9ea2) + 1.0 * side + 0.1);
                        hue = c.outer.lerp(c.foil, 1.0 - c.pearl * (1.0 - shade));
                        // The crystal dips below the pupil and lies in its own shade.
                        let dip = smoothstep(0.55, 0.05, rho) * smoothstep(-0.3, 0.8, -th.sin() + 0.5 * soft(1.3, 0x9ea4));
                        hue = hue.lerp(c.outer * 0.6, 0.9 * c.pearl * dip);
                        // A breath of green and violet in the thin places.
                        let tint = soft(2.3, 0x9ea3);
                        hue *= Vec3::new(1.0 - 0.34 * tint, 1.0 + 0.06 * tint, 1.0 + 0.10 * tint);
                        let edge = if c.folds > 0.0 { 0.24 } else { 0.10 };
                        hue = hue.lerp(c.inner, smoothstep(edge, 0.0, rho));
                    }
                    if let Some(low) = c.low {
                        let down = smoothstep(0.35, 1.0, -th.sin() + 0.35 * bundle);
                        let near = smoothstep(0.95, 0.45, rho);
                        hue = hue.lerp(low, 0.62 * down * near);
                    }
                    cells[idx(i, j)] = if c.smooth() { hue } else { hue.powf(0.55 + 0.45 * dose) * (-1.3 * ring).exp() };
                }
                pigment[idx(i, j)] = p;
            }
        }

        // 2. Trabeculae: explicit strands splatted as ridges.
        let splat = |height: &mut [f32], fibre: &mut [f32], rho: f32, th: f32, w: f32, h: f32| {
            let j = (rho / drho).round() as isize;
            if j < 0 || j >= n_rho as isize {
                return;
            }
            let ci = th / dth;
            let rad = (w * 2.5 / dth).ceil() as isize;
            for di in -rad..=rad {
                let ii = (ci.floor() as isize + di).rem_euclid(n_theta as isize) as usize;
                let d = ((ci.floor() + di as f32) - ci) * dth / w;
                let g = (-d * d).exp();
                let k = idx(ii, j as usize);
                // Max-blend so crossing fibres stack like bundles, not sums.
                height[k] = height[k].max(h * g) + h * g * 0.15;
                fibre[k] = (fibre[k] + g * 0.6).min(1.5);
            }
        };
        for s in 0..r.fibres {
            let pupillary = s % 3 == 0;
            let th0 = rng.f() * tau;
            let c0 = coll(th0);
            let (start, end) = if pupillary {
                (rng.range(0.0, 0.04), c0 + rng.range(-0.02, 0.05))
            } else {
                (c0 + rng.range(-0.05, 0.08), rng.range(0.7, 1.0))
            };
            let wiggle = if pupillary { 0.012 } else { 0.03 };
            let mut w = if pupillary { rng.range(0.004, 0.008) } else { rng.range(0.006, 0.016) };
            let h0 = if pupillary { rng.range(0.012, 0.028) } else { rng.range(0.03, 0.08) };
            let sid = rng.next_u32();
            let mut rho = start;
            while rho < end {
                let wob = fbm(rho * 3.5, sid as f32 * 0.001, 0.0, 0, 2, sid) * wiggle
                    + fbm(rho * 9.0, sid as f32 * 0.002, 3.0, 0, 1, sid ^ 9) * wiggle * 0.15;
                // Angular width shrinks toward the pupil (same mm, smaller radius).
                let th = th0 + wob / (0.35 + rho);
                let taper = smoothstep(start, start + 0.05, rho) * smoothstep(end, end - 0.06, rho);
                splat(&mut height, &mut fibre, rho, th, w, h0 * (0.4 + 0.6 * taper) * r.relief);
                rho += drho;
                w *= 1.0 - 0.3 * drho;
            }
        }

        // 3. Collarette ridge, 6. pupillary ruff.
        for j in 0..n_rho {
            let rho = j as f32 * drho;
            for (i, &[c, rw, rh, ruff_edge]) in angle_params.iter().enumerate() {
                let a = (i as f32 * dth) / tau;
                let k = idx(i, j);
                // A raised, uneven rope: its height and width wander.
                let ridge = (-((rho - c) / rw).powi(2)).exp();
                height[k] += ridge * rh * r.relief;
                fibre[k] += ridge * 0.7;
                let ruff = smoothstep(ruff_edge, ruff_edge - 0.012, rho);
                posterior[k] = posterior[k].max(ruff);
                height[k] += ruff * 0.04;
                // Fine micro-texture.
                height[k] += 0.003 * fbm(a * 300.0, rho * 40.0, 7.0, 300, 2, seed ^ 0x3c3);
            }
        }

        // 4. Crypts of Fuchs.
        for _ in 0..r.crypts {
            let th = rng.f() * tau;
            let near_coll = rng.f() < 0.72;
            let rc = if near_coll {
                coll(th) + rng.normal() * 0.07
            } else {
                rng.range(0.5, 0.88)
            };
            let len = rng.range(0.04, if near_coll { 0.12 } else { 0.08 }); // in rho
            let wid = rng.range(0.4, 1.1); // in mm along the arc
            let depth = rng.range(0.04, 0.1) * r.relief;
            let ri = (rc / drho).round() as isize;
            let rj = (len * 1.5 / drho).ceil() as isize;
            for dj in -rj..=rj {
                let j = ri + dj;
                if j < 0 || j >= n_rho as isize {
                    continue;
                }
                let rho = j as f32 * drho;
                let arc_mm_per_rad = 1.9 + 4.0 * rho; // radius in mm, roughly
                let span = wid * 1.6 / arc_mm_per_rad;
                let ci = th / dth;
                let ri2 = (span / dth).ceil() as isize;
                for di in -ri2..=ri2 {
                    let i = (ci.floor() as isize + di).rem_euclid(n_theta as isize) as usize;
                    let dthv = ((ci.floor() + di as f32) - ci) * dth * arc_mm_per_rad / wid;
                    let dr = (rho - rc) / len;
                    // Lozenge: |x|+|y| norm blended with round.
                    let q = 0.45 * (dthv.abs() + dr.abs()) + 0.55 * (dthv * dthv + dr * dr).sqrt();
                    let wob = fbm(dthv * 2.2 + rc * 31.0, dr * 2.2, th, 0, 2, seed ^ 0xc7);
                    let q = q * (1.0 + 0.35 * wob);
                    let k = idx(i, j as usize);
                    let pit = smoothstep(1.0, 0.35, q);
                    let rim = smoothstep(1.3, 1.0, q) * (1.0 - pit);
                    // Fibres still bridge the pit: keep some of their relief.
                    height[k] = height[k] * (1.0 - pit * 0.55) - pit * depth + rim * depth * 0.15;
                    posterior[k] = posterior[k].max(pit * pit * 0.08);
                    fibre[k] *= 1.0 - pit * 0.45;
                }
            }
        }

        // 5. Contraction furrows: broken concentric grooves.
        for f in 0..r.furrows {
            let rf = 0.62 + 0.33 * (f as f32 + rng.f() * 0.6) / r.furrows.max(1) as f32;
            let off = rng.f();
            let fid = rng.next_u32();
            for i in 0..n_theta {
                let th = i as f32 * dth;
                let a = th / tau;
                let on = smoothstep(0.05, 0.35, fbm(a * 6.0 + off, 0.0, 4.0, 6, 2, fid));
                if on <= 0.0 {
                    continue;
                }
                let rr = rf + 0.012 * fbm(a * 20.0, 1.0, 0.0, 20, 2, fid ^ 5);
                let j0 = ((rr - 0.03) / drho).floor().max(0.0) as usize;
                let j1 = (((rr + 0.03) / drho).ceil() as usize).min(n_rho - 1);
                for j in j0..=j1 {
                    let rho = j as f32 * drho;
                    let g = (-((rho - rr) / 0.014).powi(2)).exp() * on;
                    let k = idx(i, j);
                    height[k] -= g * 0.015 * r.relief;
                    mel[k] *= 1.0 + 0.18 * g;
                }
            }
        }

        // 7. Freckles (dense eumelanin) and pale peripheral spots on light eyes.
        let light = r.outer.eumelanin < 1.0;
        let spots = r.freckles + if light { 14 } else { 0 };
        for s in 0..spots {
            let freckle = s < r.freckles;
            let th = rng.f() * tau;
            let rc = if freckle { rng.range(0.35, 0.9) } else { rng.range(0.78, 0.93) };
            let rad = if freckle { rng.range(0.05, 0.1) } else { rng.range(0.012, 0.022) };
            let ri = (rc / drho).round() as isize;
            let rr = (rad * 1.6 / drho).ceil() as isize;
            for dj in -rr..=rr {
                let j = ri + dj;
                if j < 0 || j >= n_rho as isize {
                    continue;
                }
                let rho = j as f32 * drho;
                let mm = 1.9 + 4.0 * rho;
                let ci = th / dth;
                let span = (rad * 4.0 * 1.6 / mm / dth).ceil() as isize;
                for di in -span..=span {
                    let i = (ci.floor() as isize + di).rem_euclid(n_theta as isize) as usize;
                    let dx = ((ci.floor() + di as f32) - ci) * dth * mm / 4.0;
                    let d = ((dx * dx + (rho - rc).powi(2)).sqrt() / rad).min(2.0);
                    let g = smoothstep(1.0, 0.15, d);
                    let k = idx(i, j as usize);
                    if freckle {
                        // Iris freckles are brown clumps, not black dots.
                        mel[k] *= 1.0 + g * 0.8;
                        pigment[k].eumelanin += g * 0.9;
                    } else {
                        fibre[k] += g * 0.8;
                        height[k] += g * 0.02;
                    }
                }
            }
        }

        // Cavity from height relative to a local average (radial+angular box).
        let mut cavity = vec![1.0f32; n];
        let mut shade = vec![1.0f32; n];
        let blur = blur_polar(&height, n_theta, n_rho, 6, 3);
        for k in 0..n {
            cavity[k] = (1.0 - (blur[k] - height[k]).max(0.0) * 9.0).clamp(0.25, 1.0);
            // Soft-lit relief for painted (baked) use: ridges catch light,
            // pits and gaps between fibres fall into shade.
            shade[k] = (1.0 + (height[k] - blur[k]) * 4.0).clamp(0.6, 1.3);
        }

        // Final albedo.
        let mut albedo = vec![Vec3::ZERO; n];
        let arcus_angle: Vec<(f32, f32)> = if r.arcus > 0.0 {
            (0..n_theta)
                .map(|i| {
                    let a = i as f32 / n_theta as f32;
                    let round = smoothstep(1.0 - 1.2 * r.arcus, 1.15 - 0.55 * r.arcus, (a * tau).sin().abs());
                    let wide = 0.12 + 0.05 * r.arcus + 0.03 * fbm(a * 9.0, 0.0, 8.0, 9, 2, seed ^ 0xa4c5);
                    (round, wide)
                })
                .collect()
        } else {
            Vec::new()
        };
        for k in 0..n {
            let mut p = pigment[k];
            p.eumelanin *= mel[k];
            let f = (0.35 + fibre[k]).min(1.5);
            // Between trabeculae the stroma is thin and reads darker.
            let thin = 0.5 + 0.34 * f.min(1.2);
            let (base, rim) = match r.cells {
                Some(c) => (cells[k] * (thin + 0.12), c.rim),
                None => (stroma_albedo(p, f) * thin, POSTERIOR_EPITHELIUM),
            };
            albedo[k] = base.lerp(rim, posterior[k].clamp(0.0, 1.0));
            if r.arcus > 0.0 {
                // Fat in the cornea, a little in from its edge: first above and
                // below, later all the way round.
                let rho = (k / n_theta) as f32 * drho;
                let (round, wide) = arcus_angle[k % n_theta];
                let ring = smoothstep(0.93 - wide, 0.95 - 0.5 * wide, rho) * smoothstep(1.0, 0.94, rho);
                let milk = ring * round * (0.45 + 0.35 * r.arcus);
                albedo[k] = albedo[k].lerp(Vec3::new(0.50, 0.50, 0.47), milk.min(0.8));
                height[k] *= 1.0 - 0.7 * milk;
            }
        }
        if let Some(c) = r.cells.filter(|c| c.folds > 0.0) {
            for (k, h) in height.iter_mut().enumerate() {
                let (rho, th) = ((k / n_theta) as f32 * drho, (k % n_theta) as f32 * dth);
                *h += c.folds * folded(rho, th, seed);
            }
        }
        Self { n_theta, n_rho, height, albedo, cavity, shade }
    }

    /// Bilinear sample by (rho 0..1, theta radians).
    #[must_use]
    pub fn sample(&self, rho: f32, theta: f32) -> IrisSample {
        if self.n_theta == 0 || self.n_rho == 0 {
            return IrisSample { height: 0.0, albedo: Vec3::ZERO, cavity: 1.0, shade: 1.0 };
        }
        let x = theta.rem_euclid(std::f32::consts::TAU) / std::f32::consts::TAU * self.n_theta as f32 - 0.5;
        let y = rho.clamp(0.0, 1.0) * (self.n_rho - 1) as f32;
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let i0 = (x0 as isize).rem_euclid(self.n_theta as isize) as usize;
        let i1 = (i0 + 1) % self.n_theta;
        let j0 = (y0 as usize).min(self.n_rho - 1);
        let j1 = (j0 + 1).min(self.n_rho - 1);
        let at = |i: usize, j: usize| j * self.n_theta + i;
        let mix = |a: f32, b: f32, c: f32, d: f32| {
            (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy
        };
        let (a, b, c, d) = (at(i0, j0), at(i1, j0), at(i0, j1), at(i1, j1));
        let albedo = (self.albedo[a] * (1.0 - fx) + self.albedo[b] * fx) * (1.0 - fy)
            + (self.albedo[c] * (1.0 - fx) + self.albedo[d] * fx) * fy;
        IrisSample {
            height: mix(self.height[a], self.height[b], self.height[c], self.height[d]),
            albedo,
            cavity: mix(self.cavity[a], self.cavity[b], self.cavity[c], self.cavity[d]),
            shade: mix(self.shade[a], self.shade[b], self.shade[c], self.shade[d]),
        }
    }
}

fn blur_polar(src: &[f32], nt: usize, nr: usize, rt: usize, rr: usize) -> Vec<f32> {
    if nt == 0 || nr == 0 || src.len() < nt * nr {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; src.len()];
    let win_t = 2 * rt + 1;
    let inv_t = 1.0 / win_t as f64;
    let nt_i = nt as isize;
    let rt_i = rt as isize;
    let start_idx = (-rt_i).rem_euclid(nt_i) as usize;
    let enter_idx = (rt_i + 1).rem_euclid(nt_i) as usize;
    let full_wraps = win_t / nt;
    let rem_wraps = win_t % nt;

    for j in 0..nr {
        let row = &src[j * nt..(j + 1) * nt];
        let dst = &mut tmp[j * nt..(j + 1) * nt];
        let mut acc = if full_wraps > 0 {
            row.iter().map(|&v| f64::from(v)).sum::<f64>() * full_wraps as f64
        } else {
            0.0
        };
        let mut idx = start_idx;
        for _ in 0..rem_wraps {
            acc += f64::from(row[idx]);
            idx += 1;
            if idx == nt {
                idx = 0;
            }
        }
        let mut rem_i = start_idx;
        let mut add_i = enter_idx;
        for out_px in dst.iter_mut() {
            *out_px = (acc * inv_t) as f32;
            acc += f64::from(row[add_i]) - f64::from(row[rem_i]);
            add_i += 1;
            if add_i == nt {
                add_i = 0;
            }
            rem_i += 1;
            if rem_i == nt {
                rem_i = 0;
            }
        }
    }

    let mut out = vec![0.0f32; src.len()];
    let mut col_acc = vec![0.0f64; nt];
    let b0 = rr.min(nr - 1);
    for jj in 0..=b0 {
        let row = &tmp[jj * nt..(jj + 1) * nt];
        for (acc, &v) in col_acc.iter_mut().zip(row) {
            *acc += f64::from(v);
        }
    }
    let inv0 = 1.0 / (b0 + 1) as f64;
    for (dst, &acc) in out[..nt].iter_mut().zip(&col_acc) {
        *dst = (acc * inv0) as f32;
    }
    for j in 1..nr {
        if let Some(sub_row) = rr.checked_add(1).and_then(|s| j.checked_sub(s)) {
            let row = &tmp[sub_row * nt..(sub_row + 1) * nt];
            for (acc, &v) in col_acc.iter_mut().zip(row) {
                *acc -= f64::from(v);
            }
        }
        if let Some(add_row) = j.checked_add(rr).filter(|&r| r < nr) {
            let row = &tmp[add_row * nt..(add_row + 1) * nt];
            for (acc, &v) in col_acc.iter_mut().zip(row) {
                *acc += f64::from(v);
            }
        }
        let a = j.saturating_sub(rr);
        let b = j.saturating_add(rr).min(nr - 1);
        let inv = 1.0 / (b - a + 1) as f64;
        for (dst, &acc) in out[j * nt..(j + 1) * nt].iter_mut().zip(&col_acc) {
            *dst = (acc * inv) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blur_polar_reference(src: &[f32], nt: usize, nr: usize, rt: usize, rr: usize) -> Vec<f32> {
        if nt == 0 || nr == 0 {
            return src.to_vec();
        }
        let nt_i = nt as isize;
        let rt_i = rt as isize;
        let mut tmp = vec![0.0f32; src.len()];
        for j in 0..nr {
            let row = &src[j * nt..(j + 1) * nt];
            for i in 0..nt {
                let s: f32 = (0..=2 * rt)
                    .map(|d| row[(i as isize + d as isize - rt_i).rem_euclid(nt_i) as usize])
                    .sum();
                tmp[j * nt + i] = s / (2 * rt + 1) as f32;
            }
        }
        let mut out = vec![0.0f32; src.len()];
        for i in 0..nt {
            for j in 0..nr {
                let (a, b) = (j.saturating_sub(rr), (j + rr).min(nr - 1));
                let s: f32 = (a..=b).map(|jj| tmp[jj * nt + i]).sum();
                out[j * nt + i] = s / (b - a + 1) as f32;
            }
        }
        out
    }

    #[test]
    fn grows_deterministically_with_crypts_and_dark_ruff() {
        let r = IrisRecipe::preset(IrisPreset::Blue, 7);
        let a = IrisMaps::grow(&r, 512, 96);
        let b = IrisMaps::grow(&r, 512, 96);
        assert_eq!(a, b);
        let ruff = a.sample(0.0, 1.0).albedo;
        let mid = a.sample(0.6, 1.0).albedo;
        assert!(ruff.length() < mid.length() * 0.5, "{ruff} {mid}");
        let min_h = a.height.iter().copied().fold(f32::MAX, f32::min);
        assert!(min_h < -0.03, "crypts carve pits: {min_h}");
    }

    #[test]
    fn small_and_empty_grids_do_not_underflow() {
        let r = IrisRecipe::preset(IrisPreset::Blue, 7);
        let small = IrisMaps::grow(&r, 4, 4);
        assert_eq!(small.height.len(), 16);
        assert!(small.height.iter().all(|h| h.is_finite()));
        assert!(small.albedo.iter().all(|c| c.is_finite()));
        assert!(small.cavity.iter().all(|v| v.is_finite()));
        assert!(small.shade.iter().all(|v| v.is_finite()));
        assert!(small.sample(0.5, 1.0).albedo.is_finite());

        let unit = IrisMaps::grow(&r, 1, 1);
        assert_eq!(unit.height.len(), 1);
        assert!(unit.sample(0.0, 0.0).albedo.is_finite());

        for (w, h) in [(0, 4), (4, 0), (0, 0)] {
            let empty = IrisMaps::grow(&r, w, h);
            assert!(empty.height.is_empty());
            assert_eq!(empty.sample(0.5, 1.0).albedo, Vec3::ZERO);
        }
        assert!(blur_polar(&[], 0, 0, 6, 3).is_empty());
        assert!(blur_polar(&[], 4, 0, 6, 3).is_empty());
    }

    #[test]
    fn blur_polar_matches_naive_reference_within_1e_5() {
        for (nt, nr, rt, rr) in [(64, 32, 6, 3), (4, 4, 6, 3), (3, 2, 5, 4)] {
            let src: Vec<f32> = (0..nt * nr)
                .map(|k| ((k * 997) % 100) as f32 * 0.01)
                .collect();
            let got = blur_polar(&src, nt, nr, rt, rr);
            let want = blur_polar_reference(&src, nt, nr, rt, rr);
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "{nt}x{nr} r=({rt},{rr}) max_err={max_err}");
        }
    }
}
