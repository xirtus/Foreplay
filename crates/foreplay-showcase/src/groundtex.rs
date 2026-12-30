//! Land-surface texture set for the terrain and the trees: a painted tropical
//! lawn, beach sand and the CC0 `bark_willow` scan (Poly Haven, see
//! `templates/coastal-materials/attribution.json`).
//!
//! * Layer 0, lawn: a top-down canopy of ~70k tapered grass blades painted
//!   onto a wrapping canvas in height order (lower blades are darker and
//!   occluded), over a thatch / soil underlayer, with the engine's
//!   `ProceduralPbrAtlas` CoastalGrass layer as clump-scale modulation. The
//!   blade heights give the normal map and the cavity AO.
//! * Layer 1, sand: the engine `ProceduralPbrAtlas` Sand layer (wind ripples)
//!   upsampled, plus painted grains: quartz, dark mineral specks and shell
//!   grit, so it reads at the scale of a footprint.
//! * Layer 2, bark: `bark_willow` (diffuse, GL normal, roughness).
//! * Layer 3, paving: worn Dalmatian limestone flags in running-bond rows
//!   (one tile = 4.8 m): slabs 0.35-1 m with thin sand joints, rounded and
//!   chipped arrises, per-slab tilt and tone, fossil pitting, foot-polished
//!   tops (low roughness) and grime toward the joints.
//!
//! Same packing as `rocktex`: albedo sRGB rgb (a = 1); data rg = GL normal xy
//! (0..1), b = roughness, a = AO / relative height.

use crate::mesh::Rng;
use foreplay_render::pbr_material_atlas::{PbrAtlasLayer, ProceduralPbrAtlas};
use image::{Rgba, RgbaImage};

pub const SIZE: u32 = 1024;
pub const LAYERS: u32 = 4;

#[derive(Debug)]
pub struct GroundTextures {
    pub albedo: Vec<RgbaImage>,
    pub data: Vec<RgbaImage>,
}

fn srgb_to_lin(v: f32) -> f32 {
    v.max(0.0).powf(2.2)
}
fn lin_to_u8(v: f32) -> u8 {
    static LUT: std::sync::OnceLock<[[u8; 2]; 4096]> = std::sync::OnceLock::new();
    let bins = LUT.get_or_init(|| {
        let enc = |x: f32| (x.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8;
        std::array::from_fn(|b| [enc(b as f32 / 4096.0), enc((b + 1) as f32 / 4096.0)])
    });
    if (0.0..1.0).contains(&v) {
        let [lo, hi] = bins[(v * 4096.0) as usize];
        if lo == hi {
            return lo;
        }
    }
    (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8
}

/// Bilinear sample of a packed RGBA8 square image at wrapping uv.
fn sample_wrap(px: &[u8], res: u32, u: f32, v: f32, ch: usize) -> f32 {
    let x = u * res as f32 - 0.5;
    let y = v * res as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = (x - x0, y - y0);
    let r = res as i32;
    let at = |i: i32, j: i32| px[((j.rem_euclid(r) * r + i.rem_euclid(r)) as usize) * 4 + ch] as f32 / 255.0;
    let (i, j) = (x0 as i32, y0 as i32);
    let a = at(i, j) * (1.0 - tx) + at(i + 1, j) * tx;
    let b = at(i, j + 1) * (1.0 - tx) + at(i + 1, j + 1) * tx;
    a * (1.0 - ty) + b * ty
}

fn blur_wrap(v: &[f32], n: usize, r: i32) -> Vec<f32> {
    let mut tmp = vec![0.0f32; n * n];
    let mut out = vec![0.0f32; n * n];
    let w = (2 * r + 1) as f32;
    for y in 0..n {
        let row = &v[y * n..(y + 1) * n];
        let mut s: f32 = (-r..=r).map(|d| row[d.rem_euclid(n as i32) as usize]).sum();
        for x in 0..n {
            tmp[y * n + x] = s / w;
            s += row[(x as i32 + r + 1).rem_euclid(n as i32) as usize] - row[(x as i32 - r).rem_euclid(n as i32) as usize];
        }
    }
    for x in 0..n {
        let mut s: f32 = (-r..=r).map(|d| tmp[d.rem_euclid(n as i32) as usize * n + x]).sum();
        for y in 0..n {
            out[y * n + x] = s / w;
            s += tmp[(y as i32 + r + 1).rem_euclid(n as i32) as usize * n + x] - tmp[(y as i32 - r).rem_euclid(n as i32) as usize * n + x];
        }
    }
    out
}

/// Periodic value noise on an n x n lattice over the unit tile.
fn pnoise(u: f32, v: f32, n: i32, seed: u32) -> f32 {
    let h = |i: i32, j: i32| {
        let mut x = (i.rem_euclid(n) as u32).wrapping_mul(0x8da6_b343) ^ (j.rem_euclid(n) as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0x9e37_79b9);
        x ^= x >> 15;
        x = x.wrapping_mul(0x2c1b_3c6d);
        x ^= x >> 12;
        (x & 0xffff) as f32 / 65535.0
    };
    let x = u * n as f32;
    let y = v * n as f32;
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let (tx, ty) = (x - x.floor(), y - y.floor());
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let a = h(i, j) + (h(i + 1, j) - h(i, j)) * sx;
    let b = h(i, j + 1) + (h(i + 1, j + 1) - h(i, j + 1)) * sx;
    a + (b - a) * sy
}

/// Wrapping canvas with colour (linear), height and a "z-buffer" so blades
/// painted later but lower do not cover higher ones.
struct Canvas {
    n: usize,
    col: Vec<[f32; 3]>,
    hgt: Vec<f32>,
}

impl Canvas {
    fn new(n: usize) -> Self {
        Self { n, col: vec![[0.0; 3]; n * n], hgt: vec![0.0; n * n] }
    }

    /// A tapered blade from `p` along `d` (unit) of length `len` px and base
    /// width `w` px; height rises from `h0` at the base to `h1` at the tip.
    /// Uses the exact convex-hull AABB of the quadratic centreline and per-row
    /// `s` / lateral band clipping to skip empty bounding-box pixels.
    #[allow(clippy::too_many_arguments)]
    fn blade(&mut self, p: [f32; 2], d: [f32; 2], curve: f32, len: f32, w: f32, h0: f32, h1: f32, base: [f32; 3], tip: [f32; 3], seed: u32) {
        let n = self.n;
        let mask = n - 1;
        debug_assert!(n.is_power_of_two());
        let perp = [-d[1], d[0]];
        let drift = curve * len;
        let (drift_lo, drift_hi) = if drift >= 0.0 { (0.0, drift) } else { (drift, 0.0) };
        let pad = w * 0.5 + 1.5;
        // Quadratic centreline Bézier control points: B0 = p, B1 = p + 0.5*d*len, B2 = p + d*len + perp*drift.
        let b1 = [p[0] + d[0] * (len * 0.5), p[1] + d[1] * (len * 0.5)];
        let b2 = [p[0] + d[0] * len + perp[0] * drift, p[1] + d[1] * len + perp[1] * drift];
        let min_x = p[0].min(b1[0]).min(b2[0]) - pad;
        let max_x = p[0].max(b1[0]).max(b2[0]) + pad;
        let min_y = p[1].min(b1[1]).min(b2[1]) - pad;
        let max_y = p[1].max(b1[1]).max(b2[1]) + pad;
        let (x0, x1) = (min_x.floor() as i32, max_x.ceil() as i32);
        let (y0, y1) = (min_y.floor() as i32, max_y.ceil() as i32);
        let lat_lo_bound = drift_lo - (w * 0.5 + 0.51);
        let lat_hi_bound = drift_hi + (w * 0.5 + 0.51);
        let seed_off = seed as f32 * 0.13;
        let dc = [tip[0] - base[0], tip[1] - base[1], tip[2] - base[2]];
        let clip_interval = |lo: &mut f32, hi: &mut f32, a: f32, b: f32, min_v: f32, max_v: f32| -> bool {
            if a.abs() < 1e-6 {
                return b >= min_v && b <= max_v;
            }
            let (t0, t1) = ((min_v - b) / a, (max_v - b) / a);
            let (r0, r1) = if a > 0.0 { (t0, t1) } else { (t1, t0) };
            *lo = lo.max(r0);
            *hi = hi.min(r1);
            *lo <= *hi
        };
        for y in y0..=y1 {
            let qy = y as f32 + 0.5 - p[1];
            let (mut xf_lo, mut xf_hi) = (x0 as f32, x1 as f32);
            // Clip against 0 <= s <= 1 and lat_lo_bound <= lat_lin <= lat_hi_bound.
            if !clip_interval(&mut xf_lo, &mut xf_hi, d[0], d[1] * qy - p[0] * d[0] + 0.5 * d[0], -1e-4, len + 1e-4) {
                continue;
            }
            if !clip_interval(&mut xf_lo, &mut xf_hi, perp[0], perp[1] * qy - p[0] * perp[0] + 0.5 * perp[0], lat_lo_bound, lat_hi_bound) {
                continue;
            }
            let row_start = xf_lo.floor() as i32;
            let row_end = xf_hi.ceil() as i32;
            let row_base = (y as usize & mask) * n;
            for x in row_start..=row_end {
                let qx = x as f32 + 0.5 - p[0];
                let s = (qx * d[0] + qy * d[1]) / len;
                if !(0.0..=1.0).contains(&s) {
                    continue;
                }
                // bend: the centre line drifts sideways quadratically
                let lat = qx * perp[0] + qy * perp[1] - curve * s * s * len;
                let half = w * 0.5 * (1.0 - s.powf(1.4)).max(0.04);
                let a = lat.abs();
                if a > half + 0.5 {
                    continue;
                }
                let cov = (half + 0.5 - a).clamp(0.0, 1.0);
                let h = h0 + (h1 - h0) * s;
                let k = row_base + (x as usize & mask);
                if h < self.hgt[k] - 0.02 {
                    continue;
                }
                // midrib ridge, light/dark halves, faint streaks
                let across = lat / half.max(0.3);
                let rib = 1.0 - 0.18 * (1.0 - (across.abs() * 3.0).min(1.0));
                let side = if across > 0.0 { 1.06 } else { 0.92 };
                let streak = 0.94 + 0.12 * ((s * 37.0 + seed_off).sin() * 0.5 + 0.5);
                let t = s.powf(1.5);
                let kk = rib * side * streak;
                let omc = 1.0 - cov;
                let ck = &mut self.col[k];
                ck[0] = ck[0] * omc + (base[0] + dc[0] * t) * kk * cov;
                ck[1] = ck[1] * omc + (base[1] + dc[1] * t) * kk * cov;
                ck[2] = ck[2] * omc + (base[2] + dc[2] * t) * kk * cov;
                // the blade is a thin ridge: round its cross-section into the height
                let hh = h + 0.012 * (1.0 - across * across).max(0.0);
                self.hgt[k] = self.hgt[k] * omc + hh.max(self.hgt[k]) * cov;
            }
        }
    }

    fn disc(&mut self, p: [f32; 2], r: f32, h: f32, col: [f32; 3]) {
        let n = self.n;
        let mask = n - 1;
        debug_assert!(n.is_power_of_two());
        let r_max = r.max(0.5);
        let inv_r = 1.0 / r_max;
        let outer = r + 0.5;
        let outer_sq = outer * outer;
        for y in (p[1] - r - 1.0).floor() as i32..=(p[1] + r + 1.0).ceil() as i32 {
            let dy = y as f32 + 0.5 - p[1];
            let dy_sq = dy * dy;
            let row_base = (y as usize & mask) * n;
            for x in (p[0] - r - 1.0).floor() as i32..=(p[0] + r + 1.0).ceil() as i32 {
                let dx = x as f32 + 0.5 - p[0];
                let d_sq = dx * dx + dy_sq;
                if d_sq >= outer_sq {
                    continue;
                }
                let d = d_sq.sqrt();
                let cov = (outer - d).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                let k = row_base + (x as usize & mask);
                let u = d * inv_r;
                let dome = (1.0 - u * u).max(0.0).sqrt();
                let hh = h + dome * r * 0.004;
                if hh < self.hgt[k] {
                    continue;
                }
                let shade = 0.8 + 0.3 * dome - 0.15 * (dx + dy) * inv_r * 0.5;
                let omc = 1.0 - cov;
                let kc = shade * cov;
                let ck = &mut self.col[k];
                ck[0] = ck[0] * omc + col[0] * kc;
                ck[1] = ck[1] * omc + col[1] * kc;
                ck[2] = ck[2] * omc + col[2] * kc;
                self.hgt[k] = self.hgt[k] * omc + hh * cov;
            }
        }
    }

    /// Pack: albedo sRGB, data = normal xy from the height field (strength
    /// `ns`), roughness from `rough(k)`, AO from the local cavity.
    fn pack(&self, ns: f32, rough: impl Fn(usize) -> f32, ao_k: f32) -> (RgbaImage, RgbaImage) {
        let n = self.n;
        let mask = n - 1;
        debug_assert!(n.is_power_of_two());
        let blur = blur_wrap(&self.hgt, n, 6);
        let mut alb_raw = vec![0u8; n * n * 4];
        let mut dat_raw = vec![0u8; n * n * 4];
        for y in 0..n {
            let ym = (y.wrapping_sub(1) & mask) * n;
            let yp = ((y + 1) & mask) * n;
            let yr = y * n;
            let alb_row = &mut alb_raw[yr * 4..(yr + n) * 4];
            let dat_row = &mut dat_raw[yr * 4..(yr + n) * 4];
            for x in 0..n {
                let k = yr + x;
                let xm = x.wrapping_sub(1) & mask;
                let xp = (x + 1) & mask;
                let dx = (self.hgt[yr + xp] - self.hgt[yr + xm]) * ns;
                let dy = (self.hgt[yp + x] - self.hgt[ym + x]) * ns;
                // GL convention: +y is up the image (v decreasing)
                let (nx, ny, nz) = (-dx, dy, 1.0f32);
                let l = (nx * nx + ny * ny + nz * nz).sqrt();
                let ao = (1.0 + (self.hgt[k] - blur[k]) * ao_k).clamp(0.35, 1.0);
                let c = self.col[k];
                let ap = &mut alb_row[x * 4..x * 4 + 4];
                ap[0] = lin_to_u8(c[0]);
                ap[1] = lin_to_u8(c[1]);
                ap[2] = lin_to_u8(c[2]);
                ap[3] = 255;
                let dp = &mut dat_row[x * 4..x * 4 + 4];
                dp[0] = ((nx / l * 0.5 + 0.5) * 255.0) as u8;
                dp[1] = ((ny / l * 0.5 + 0.5) * 255.0) as u8;
                dp[2] = (rough(k).clamp(0.0, 1.0) * 255.0) as u8;
                dp[3] = (ao * 255.0) as u8;
            }
        }
        (
            RgbaImage::from_raw(n as u32, n as u32, alb_raw).expect("alb size"),
            RgbaImage::from_raw(n as u32, n as u32, dat_raw).expect("dat size"),
        )
    }
}

fn lin(c: [u8; 3]) -> [f32; 3] {
    [srgb_to_lin(c[0] as f32 / 255.0), srgb_to_lin(c[1] as f32 / 255.0), srgb_to_lin(c[2] as f32 / 255.0)]
}

fn jitter(c: [f32; 3], rng: &mut Rng, v: f32, hue: f32) -> [f32; 3] {
    let k = 1.0 + rng.range(-v, v);
    let h = rng.range(-hue, hue);
    [c[0] * k * (1.0 + h), c[1] * k, c[2] * k * (1.0 - h)]
}

/// Tropical lawn (carpet / Bermuda grass), one tile = 1.6 m.
fn paint_lawn(atlas: &ProceduralPbrAtlas) -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let mut cv = Canvas::new(n);
    let grass = atlas.layer(PbrAtlasLayer::CoastalGrass);
    let gres = atlas.resolution;
    // underlayer: soil and thatch, mottled
    let soil = lin([74, 60, 40]);
    let thatch = lin([120, 104, 66]);
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            let m = pnoise(u, v, 24, 11) * 0.6 + pnoise(u, v, 96, 12) * 0.4;
            let k = y * n + x;
            for ch in 0..3 {
                cv.col[k][ch] = soil[ch] + (thatch[ch] - soil[ch]) * m;
            }
            cv.hgt[k] = m * 0.05;
        }
    }
    let mut rng = Rng::new(0x1a_57);
    // grass palette (sRGB): olive-green tropical lawn, not saturated
    let greens = [lin([78, 104, 40]), lin([92, 118, 46]), lin([66, 94, 38]), lin([104, 122, 52]), lin([84, 112, 54])];
    let yellow = lin([150, 146, 78]);
    let straw = lin([158, 136, 90]);
    let dark = lin([38, 58, 26]);
    let total = 72_000;
    // height order: paint low blades first
    let mut blades: Vec<(f32, [f32; 2])> = (0..total).map(|_| (rng.f(), [rng.f() * n as f32, rng.f() * n as f32])).collect();
    blades.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    for (layer, p) in blades {
        let (u, v) = (p[0] / n as f32, p[1] / n as f32);
        // clump modulation from the engine CoastalGrass layer + a dry patch field
        let clump = sample_wrap(&grass.rma_rgba8, gres, u, v, 3);
        let dry = pnoise(u, v, 6, 21);
        if rng.f() > 0.55 + 0.6 * clump {
            continue;
        }
        let a = rng.f() * std::f32::consts::TAU;
        let d = [a.cos(), a.sin()];
        let len = rng.range(14.0, 46.0) * (0.7 + 0.5 * layer);
        let w = rng.range(2.2, 4.6);
        let is_straw = rng.f() < 0.05 + 0.18 * (dry - 0.4).max(0.0) * 2.0;
        let g = *rng.pick(&greens);
        let shade = 0.55 + 0.6 * layer; // deeper blades are in the canopy's shadow
        let base = if is_straw { jitter(straw, &mut rng, 0.15, 0.05) } else { jitter([g[0] * 0.7, g[1] * 0.72, g[2] * 0.7], &mut rng, 0.12, 0.08) };
        let mut tip = if is_straw { jitter(straw, &mut rng, 0.12, 0.04) } else { jitter(g, &mut rng, 0.15, 0.1) };
        if !is_straw && rng.f() < 0.12 + 0.25 * dry {
            tip = [tip[0] * 0.6 + yellow[0] * 0.4, tip[1] * 0.6 + yellow[1] * 0.4, tip[2] * 0.6 + yellow[2] * 0.4];
        }
        let base = [base[0] * shade, base[1] * shade, base[2] * shade];
        let tip = [tip[0] * shade, tip[1] * shade, tip[2] * shade];
        let h0 = layer * 0.6;
        cv.blade(p, d, rng.range(-0.25, 0.25), len, w, h0, h0 + 0.25 + 0.15 * rng.f(), base, tip, rng.next_u64() as u32);
    }
    // a few dark gaps / dead runners
    for _ in 0..900 {
        let p = [rng.f() * n as f32, rng.f() * n as f32];
        let a = rng.f() * std::f32::consts::TAU;
        cv.blade(p, [a.cos(), a.sin()], rng.range(-0.4, 0.4), rng.range(20.0, 60.0), rng.range(1.2, 2.0), 0.05, 0.12, dark, jitter(straw, &mut rng, 0.2, 0.05), 3);
    }
    cv.pack(9.0, |_| 0.9, 4.0)
}

/// Beach sand, one tile = 1.2 m.
fn paint_sand(atlas: &ProceduralPbrAtlas) -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let mut cv = Canvas::new(n);
    let sand = atlas.layer(PbrAtlasLayer::Sand);
    let res = atlas.resolution;
    for y in 0..n {
        for x in 0..n {
            let (u, v) = (x as f32 / n as f32, y as f32 / n as f32);
            let k = y * n + x;
            let h = sample_wrap(&sand.rma_rgba8, res, u, v, 3);
            let c = [sample_wrap(&sand.albedo_rgba8, res, u, v, 0), sample_wrap(&sand.albedo_rgba8, res, u, v, 1), sample_wrap(&sand.albedo_rgba8, res, u, v, 2)];
            // fine grain noise at pixel scale
            let gr = pnoise(u, v, 512, 31) * 0.6 + pnoise(u, v, 256, 32) * 0.4;
            // pull the engine colour toward a pale coral-sand tone
            let target = [0.80, 0.70, 0.52];
            for ch in 0..3 {
                cv.col[k][ch] = srgb_to_lin(c[ch] * 0.45 + target[ch] * 0.55) * (0.86 + 0.28 * gr);
            }
            cv.hgt[k] = h * 0.35 + gr * 0.05;
        }
    }
    let mut rng = Rng::new(0x5a_4d);
    let quartz = lin([226, 214, 186]);
    let mineral = lin([112, 98, 82]);
    let shell = lin([222, 196, 170]);
    let coral = lin([200, 150, 130]);
    for _ in 0..26_000 {
        let p = [rng.f() * n as f32, rng.f() * n as f32];
        let roll = rng.f();
        let (c, r) = if roll < 0.72 {
            (jitter(quartz, &mut rng, 0.1, 0.05), rng.range(0.6, 1.4))
        } else if roll < 0.85 {
            (jitter(mineral, &mut rng, 0.25, 0.1), rng.range(0.5, 1.1))
        } else if roll < 0.97 {
            (jitter(shell, &mut rng, 0.12, 0.05), rng.range(1.0, 2.4))
        } else {
            (jitter(coral, &mut rng, 0.15, 0.08), rng.range(1.2, 3.2))
        };
        let k = ((p[1] as usize) % n) * n + (p[0] as usize) % n;
        let h = cv.hgt[k];
        cv.disc(p, r, h + 0.01, c);
    }
    cv.pack(6.0, |k| 0.86 + 0.1 * (cv.hgt[k] * 3.0).fract(), 3.0)
}

/// Worn limestone flagstones, one tile = [`PAVING_TILE`] metres (wrapping).
pub const PAVING_TILE: f32 = 4.8;

fn paint_paving() -> (RgbaImage, RgbaImage) {
    let n = SIZE as usize;
    let mpp = PAVING_TILE / n as f32; // metres per pixel
    let mut rng = Rng::new(0x9a_71_0e);
    // rows: heights 0.30..0.55 m scaled to fill the tile exactly
    let mut rows: Vec<f32> = Vec::new();
    let mut tot = 0.0;
    while tot < PAVING_TILE - 0.3 {
        let h = rng.range(0.30, 0.55);
        rows.push(h);
        tot += h;
    }
    let k = PAVING_TILE / tot;
    for r in &mut rows {
        *r *= k;
    }
    struct Slab {
        x0: f32,
        w: f32,
        tone: [f32; 3],
        tilt: [f32; 2],
        polish: f32,
        seed: u32,
        round: f32,
        sink: f32,
    }
    let palette = [lin([214, 206, 190]), lin([206, 201, 192]), lin([218, 208, 188]), lin([200, 194, 182]), lin([222, 215, 202])];
    let mut row_y = Vec::new();
    let mut row_slabs: Vec<Vec<Slab>> = Vec::new();
    let mut y = 0.0;
    for (ri, &rh) in rows.iter().enumerate() {
        row_y.push((y, rh));
        y += rh;
        let mut ws = Vec::new();
        let mut t = 0.0;
        while t < PAVING_TILE - 0.35 {
            let w = rng.range(0.38, 1.0);
            ws.push(w);
            t += w;
        }
        let kk = PAVING_TILE / t;
        let phase = rng.f() * PAVING_TILE;
        let mut x = phase;
        let mut slabs = Vec::new();
        for (si, w) in ws.iter().enumerate() {
            let base = *rng.pick(&palette);
            let tone = jitter(base, &mut rng, 0.045, 0.012);
            slabs.push(Slab {
                x0: x,
                w: w * kk,
                tone,
                tilt: [rng.range(-1.0, 1.0) * 0.004, rng.range(-1.0, 1.0) * 0.004],
                polish: rng.range(0.0, 1.0),
                seed: (ri * 131 + si * 7919) as u32 + 17,
                round: rng.range(0.006, 0.02),
                sink: rng.range(-0.003, 0.003),
            });
            x += w * kk;
        }
        row_slabs.push(slabs);
    }
    let joint = lin([92, 84, 70]);
    let moss = lin([70, 82, 40]);
    let mut col = vec![[0.0f32; 3]; n * n];
    let mut hgt = vec![0.0f32; n * n];
    let mut rough = vec![0.9f32; n * n];
    for py in 0..n {
        let wy = (py as f32 + 0.5) * mpp;
        let ri = row_y.iter().position(|&(y0, h)| wy >= y0 && wy < y0 + h).unwrap_or(rows.len() - 1);
        let (y0, rh) = row_y[ri];
        for px in 0..n {
            let wx = (px as f32 + 0.5) * mpp;
            let (u, v) = (wx / PAVING_TILE, wy / PAVING_TILE);
            // which slab: slabs start at x0 (may exceed the tile; wrap)
            let slabs = &row_slabs[ri];
            let mut sl = &slabs[0];
            let mut lx = 0.0;
            for s in slabs {
                let d = (wx - s.x0).rem_euclid(PAVING_TILE);
                if d < s.w {
                    sl = s;
                    lx = d;
                    break;
                }
            }
            let ly = wy - y0;
            // ragged arris: the edge wanders a few mm, corners chip
            let wob = (pnoise(u, v, 160, sl.seed) - 0.5) * 0.006 + (pnoise(u, v, 640, sl.seed + 3) - 0.5) * 0.002;
            let ex = lx.min(sl.w - lx);
            let ey = ly.min(rh - ly);
            let cr = sl.round * 1.6;
            let dcorner = if ex < cr && ey < cr { cr - ((cr - ex).powi(2) + (cr - ey).powi(2)).sqrt() } else { ex.min(ey) };
            let chip = (pnoise(u, v, 90, sl.seed + 9) - 0.72).max(0.0) * 0.05;
            let d = dcorner + wob - chip;
            let jw = 0.004;
            let stone = smooth(jw, jw + 0.0025, d);
            // profile: rounded arris then flat worn top with tilt + gentle dishing
            let edge = (1.0 - (-((d - jw).max(0.0)) / sl.round).exp()).clamp(0.0, 1.0);
            let cx = lx / sl.w - 0.5;
            let cy = ly / rh - 0.5;
            let dish = -(0.25 - cx * cx - cy * cy).max(0.0) * 0.006;
            let grain = (pnoise(u, v, 420, sl.seed + 5) - 0.5) * 0.0012 + (pnoise(u, v, 900, sl.seed + 6) - 0.5) * 0.0006;
            // fossil pitting: sparse small pits
            let pit_n = pnoise(u, v, 700, sl.seed + 11);
            let pit = if pit_n > 0.86 { (pit_n - 0.86) * 0.03 } else { 0.0 };
            let top = 0.012 * edge + sl.tilt[0] * cx + sl.tilt[1] * cy + dish + grain - pit + sl.sink;
            // joint: packed sand a few mm below the arris
            let sand = (pnoise(u, v, 512, 77) - 0.5) * 0.002;
            let jh = -0.004 + sand;
            let k = py * n + px;
            hgt[k] = jh + (top - jh) * stone;
            // colour: slab tone, cloudy mottling, darker veins, grime at the arris
            let mott = pnoise(u, v, 24, sl.seed + 1) * 0.6 + pnoise(u, v, 70, sl.seed + 2) * 0.4;
            let vein = ((pnoise(u, v, 40, sl.seed + 4) * 18.0).sin().abs()).powf(0.15);
            let grime = 1.0 - 0.32 * (1.0 - edge).powf(1.5) - pit * 9.0;
            let speck = if pnoise(u, v, 1000, sl.seed + 8) > 0.9 { 0.82 } else { 1.0 };
            let f = (0.86 + 0.24 * mott) * (0.9 + 0.1 * vein) * grime * speck;
            let sc = [sl.tone[0] * f, sl.tone[1] * f, sl.tone[2] * f * 0.98];
            let mz = (pnoise(u, v, 128, 401) - 0.62).max(0.0) * 3.5;
            let jc = [
                joint[0] * (0.8 + 0.4 * sand * 200.0) * (1.0 - mz) + moss[0] * mz,
                joint[1] * (0.8 + 0.4 * sand * 200.0) * (1.0 - mz) + moss[1] * mz,
                joint[2] * (0.8 + 0.4 * sand * 200.0) * (1.0 - mz) + moss[2] * mz,
            ];
            for ch in 0..3 {
                col[k][ch] = jc[ch] + (sc[ch] - jc[ch]) * stone;
            }
            // foot polish: smooth worn tops, rougher arrises and pits, matte joints
            let tr = 0.34 + 0.22 * sl.polish + 0.12 * (1.0 - edge) + pit * 8.0 + (pnoise(u, v, 60, sl.seed + 12) - 0.5) * 0.12;
            rough[k] = 0.95 + (tr - 0.95) * stone;
        }
    }
    let cv = Canvas { n, col, hgt };
    // height is in metres; one px = mpp metres, so slope = dh / (2 mpp)
    cv.pack(1.0 / (2.0 * mpp), move |k| rough[k], 60.0)
}

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn load(bytes: &[u8]) -> RgbaImage {
    let img = image::load_from_memory(bytes).expect("decode bark").to_rgba8();
    if img.width() != SIZE || img.height() != SIZE {
        image::imageops::resize(&img, SIZE, SIZE, image::imageops::FilterType::Triangle)
    } else {
        img
    }
}

macro_rules! tex {
    ($f:literal) => {
        include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../templates/coastal-materials/", $f))
    };
}

fn bark() -> (RgbaImage, RgbaImage) {
    let diff = load(tex!("bark_willow_diff_1k.jpg"));
    let nor = load(tex!("bark_willow_nor_gl_1k.jpg"));
    let rough = load(tex!("bark_willow_rough_1k.jpg"));
    let n = SIZE as usize;
    let lum: Vec<f32> = diff.as_raw().chunks_exact(4).map(|p| 0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).collect();
    let bl = blur_wrap(&lum, n, 10);
    let mut dat_raw = vec![0u8; n * n * 4];
    for (((dst, p), q), (&l, &b)) in dat_raw.chunks_exact_mut(4).zip(nor.as_raw().chunks_exact(4)).zip(rough.as_raw().chunks_exact(4)).zip(lum.iter().zip(&bl)) {
        let ao = (1.0 + (l - b) / 255.0 * 1.6).clamp(0.4, 1.0);
        dst[0] = p[0];
        dst[1] = p[1];
        dst[2] = q[0];
        dst[3] = (ao * 255.0) as u8;
    }
    (diff, RgbaImage::from_raw(SIZE, SIZE, dat_raw).expect("bark data"))
}

pub fn build() -> GroundTextures {
    let t = std::time::Instant::now();
    let atlas = ProceduralPbrAtlas::generate(256, 0x0F_E2B);
    let (lawn, (sand, bark)) = std::thread::scope(|s| {
        let a = &atlas;
        let h1 = s.spawn(move || paint_lawn(a));
        let h2 = s.spawn(move || paint_sand(a));
        let h3 = s.spawn(paint_paving);
        let b = bark();
        (h1.join().expect("lawn"), (h2.join().expect("sand"), (b, h3.join().expect("paving"))))
    });
    let (bark, paving) = bark;
    crate::load_log::note(&format!("[groundtex] built in {:?}", t.elapsed()));
    GroundTextures { albedo: vec![lawn.0, sand.0, bark.0, paving.0], data: vec![lawn.1, sand.1, bark.1, paving.1] }
}

/// A Matsynth preset as one layer: sRGB colour, and normal x, y with roughness in blue.
fn grow_layer(name: &str) -> (RgbaImage, RgbaImage) {
    let m = matsynth::presets::get(name).expect("a preset Matsynth ships").grow(SIZE as usize);
    let normals = m.normals();
    let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    let at = |x: u32, y: u32| (y * SIZE + x) as usize;
    let albedo = RgbaImage::from_fn(SIZE, SIZE, |x, y| {
        let [r, g, b] = m.albedo[at(x, y)].map(|c| byte(matsynth::material::to_srgb(c)));
        Rgba([r, g, b, 255])
    });
    let data = RgbaImage::from_fn(SIZE, SIZE, |x, y| {
        let n = normals[at(x, y)];
        Rgba([byte(n[0] * 0.5 + 0.5), byte(n[1] * 0.5 + 0.5), byte(m.rough.d[at(x, y)]), 255])
    });
    (albedo, data)
}

/// Extend the existing ground atlas with the three Kotor film reference
/// layers. The loader checks the authored dimensions instead of resizing
/// or silently substituting a missing map.
pub(crate) fn append_film_materials(
    ground: &mut GroundTextures,
    root: &std::path::Path,
) -> Result<(), String> {
    if !root.is_dir() {
        // not there (they are local files): Matsynth grows the road's two asphalts and mossy stone
        let grown = std::thread::scope(|s| {
            let jobs = ["asphalt_01", "worn_asphalt", "mossy_cobblestone"].map(|name| s.spawn(move || grow_layer(name)));
            jobs.map(|job| job.join().expect("a material grows"))
        });
        for (albedo, data) in grown {
            ground.albedo.push(albedo);
            ground.data.push(data);
        }
        return Ok(());
    }
    let read = |asset: &str, channel: &str| -> Result<RgbaImage, String> {
        let path = root.join(format!("{asset}_{channel}_1k.jpg"));
        let image = image::open(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        if image.width() != SIZE || image.height() != SIZE {
            return Err(format!("{} must be {SIZE}×{SIZE}", path.display()));
        }
        Ok(image.into_rgba8())
    };
    for asset in ["asphalt_01", "road_damaged_clean", "mossy_stone_wall"] {
        let albedo = read(asset, "diff")?;
        let normal = read(asset, "nor_gl")?;
        let roughness = read(asset, "rough")?;
        let data = RgbaImage::from_fn(SIZE, SIZE, |x, y| {
            let n = normal.get_pixel(x, y);
            Rgba([n[0], n[1], roughness.get_pixel(x, y)[0], 255])
        });
        ground.albedo.push(albedo);
        ground.data.push(data);
        eprintln!("[groundtex] film reference {asset}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::too_many_arguments)]
    fn blade_ref(cv: &mut Canvas, p: [f32; 2], d: [f32; 2], curve: f32, len: f32, w: f32, h0: f32, h1: f32, base: [f32; 3], tip: [f32; 3], seed: u32) {
        let n = cv.n as i32;
        let r = len + w + 2.0;
        let (x0, x1) = ((p[0] - r).floor() as i32, (p[0] + r).ceil() as i32);
        let (y0, y1) = ((p[1] - r).floor() as i32, (p[1] + r).ceil() as i32);
        let perp = [-d[1], d[0]];
        for y in y0..=y1 {
            for x in x0..=x1 {
                let q = [x as f32 + 0.5 - p[0], y as f32 + 0.5 - p[1]];
                let s = (q[0] * d[0] + q[1] * d[1]) / len;
                if !(0.0..=1.0).contains(&s) {
                    continue;
                }
                let lat = q[0] * perp[0] + q[1] * perp[1] - curve * s * s * len;
                let half = w * 0.5 * (1.0 - s.powf(1.4)).max(0.04);
                let a = lat.abs();
                if a > half + 0.5 {
                    continue;
                }
                let cov = (half + 0.5 - a).clamp(0.0, 1.0);
                let h = h0 + (h1 - h0) * s;
                let k = (y.rem_euclid(n) * n + x.rem_euclid(n)) as usize;
                if h < cv.hgt[k] - 0.02 {
                    continue;
                }
                let across = lat / half.max(0.3);
                let rib = 1.0 - 0.18 * (1.0 - (across.abs() * 3.0).min(1.0));
                let side = if across > 0.0 { 1.06 } else { 0.92 };
                let streak = 0.94 + 0.12 * ((s * 37.0 + seed as f32 * 0.13).sin() * 0.5 + 0.5);
                let t = s.powf(1.5);
                let c = [base[0] + (tip[0] - base[0]) * t, base[1] + (tip[1] - base[1]) * t, base[2] + (tip[2] - base[2]) * t];
                let kk = rib * side * streak;
                for ch in 0..3 {
                    cv.col[k][ch] = cv.col[k][ch] * (1.0 - cov) + c[ch] * kk * cov;
                }
                let hh = h + 0.012 * (1.0 - across * across).max(0.0);
                cv.hgt[k] = cv.hgt[k] * (1.0 - cov) + hh.max(cv.hgt[k]) * cov;
            }
        }
    }

    #[test]
    fn blade_clip_and_srgb_lut_match_reference() {
        for i in 0..=4096 {
            let v = i as f32 / 4096.0;
            assert_eq!(lin_to_u8(v), (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0).round() as u8);
        }
        let mut rng = Rng::new(0xBEEF_1234);
        let mut c_ref = Canvas::new(256);
        let mut c_new = Canvas::new(256);
        for _ in 0..600 {
            let p = [rng.f() * 256.0, rng.f() * 256.0];
            let a = rng.f() * std::f32::consts::TAU;
            let d = [a.cos(), a.sin()];
            let curve = rng.range(-0.4, 0.4);
            let len = rng.range(14.0, 60.0);
            let w = rng.range(1.2, 4.6);
            let h0 = rng.f() * 0.6;
            let h1 = h0 + 0.25 + 0.15 * rng.f();
            let base = [0.1, 0.2, 0.05];
            let tip = [0.2, 0.4, 0.08];
            let seed = rng.next_u64() as u32;
            blade_ref(&mut c_ref, p, d, curve, len, w, h0, h1, base, tip, seed);
            c_new.blade(p, d, curve, len, w, h0, h1, base, tip, seed);
        }
        let (ra, rd) = c_ref.pack(9.0, |_| 0.9, 4.0);
        let (na, nd) = c_new.pack(9.0, |_| 0.9, 4.0);
        assert_eq!(ra.as_raw(), na.as_raw(), "clipped blade albedo must match reference byte-for-byte");
        assert_eq!(rd.as_raw(), nd.as_raw(), "clipped blade data must match reference byte-for-byte");
    }

    #[test]
    fn ground_tiles_png() {
        let t = super::build();
        assert_eq!(t.albedo.len(), super::LAYERS as usize);
        let _ = std::fs::create_dir_all("/tmp/showcase_previews");
        for (i, (a, d)) in t.albedo.iter().zip(t.data.iter()).enumerate() {
            a.save(format!("/tmp/showcase_previews/ground_{i}_albedo.png")).unwrap();
            d.save(format!("/tmp/showcase_previews/ground_{i}_data.png")).unwrap();
        }
        // the lawn is mostly green, not soil: mean green dominates red
        let (mut r, mut g) = (0u64, 0u64);
        for p in t.albedo[0].pixels() {
            r += p[0] as u64;
            g += p[1] as u64;
        }
        assert!(g > r, "lawn not green: r {r} g {g}");
    }
}
