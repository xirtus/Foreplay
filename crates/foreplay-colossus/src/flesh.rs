// SPDX-License-Identifier: MPL-2.0
//! Flesh as a distance field: bones, muscles, folds and hollows melted into one another.

use bevy_math::{Vec3, Vec3A};

/// What a surface is covered with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Hide {
    #[default]
    Skin,
    /// Claws, spines, teeth.
    Horn,
    Eye,
    /// The wet lining of the mouth and gills.
    Mouth,
    /// Gills that make their own light.
    Glow,
    /// Sheets between fin rays, thin enough for the sun to come through.
    Fin,
}

/// A muscle or bone from `a` to `b`, thicker by `belly` in the middle. `flat` squeezes it: its
/// thickness along that direction is multiplied by the vector's length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lump {
    pub joint: usize,
    pub a: Vec3,
    pub b: Vec3,
    pub ra: f32,
    pub rb: f32,
    pub belly: f32,
    pub flat: Option<Vec3>,
    /// How far it melts into its neighbours, metres.
    pub melt: f32,
    /// Cut away instead of added.
    pub hollow: bool,
}

impl Lump {
    #[must_use]
    pub fn new(joint: usize, a: Vec3, b: Vec3, ra: f32, rb: f32) -> Self {
        Self { joint, a, b, ra, rb, belly: 0.0, flat: None, melt: 1.5, hollow: false }
    }

    #[must_use]
    pub fn ball(joint: usize, at: Vec3, r: f32) -> Self {
        Self::new(joint, at, at, r, r)
    }

    #[must_use]
    pub fn belly(self, belly: f32) -> Self {
        Self { belly, ..self }
    }

    #[must_use]
    pub fn flat(self, way: Vec3) -> Self {
        Self { flat: Some(way), ..self }
    }

    #[must_use]
    pub fn melt(self, melt: f32) -> Self {
        Self { melt, ..self }
    }

    #[must_use]
    pub fn cut(self) -> Self {
        Self { hollow: true, ..self }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_finite(&self) -> bool {
        self.a.is_finite()
            && self.b.is_finite()
            && self.ra.is_finite()
            && self.rb.is_finite()
            && self.belly.is_finite()
            && self.melt.is_finite()
            && self.flat.is_none_or(Vec3::is_finite)
    }

    /// Distance to its surface, below zero inside. Never more than the true distance by much.
    #[must_use]
    pub fn distance(&self, p: Vec3) -> f32 {
        let d = self.b - self.a;
        let l2 = d.length_squared();
        let t = if l2 > 0.0 { ((p - self.a).dot(d) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let mut off = p - self.a - d * t;
        let mut r = self.ra + (self.rb - self.ra) * t;
        if self.belly != 0.0 && t > 0.0 && t < 1.0 {
            r += self.belly * (4.0 * t * (1.0 - t)).powf(0.8);
        }
        let Some(f) = self.flat else { return off.length() - r };
        let thin = f.length().max(1e-3);
        let inv_thin = 1.0 / thin;
        let n = f * inv_thin;
        let stretch = inv_thin - 1.0;
        off += n * (off.dot(n) * stretch);
        // the length grew by stretching; give back a step that is safe on both axes
        let k0 = off.length();
        let across = off + n * (off.dot(n) * stretch);
        let k1 = across.length();
        if k1 > 1e-4 && k0 > 1e-4 { k0 * (k0 - r) / k1 } else { (k0 - r) * thin.min(1.0) }
    }

    /// A ball that holds it.
    #[must_use]
    pub fn bound(&self) -> (Vec3, f32) {
        let wide = self.flat.map_or(1.0, |f| f.length().max(1.0));
        ((self.a + self.b) * 0.5, (self.b - self.a).length() * 0.5 + (self.ra.max(self.rb) + self.belly.max(0.0)) * wide)
    }
}

/// Precompiled lump for hot-path SDF evaluation inside mesh generation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastLump {
    pub joint: u16,
    pub a: Vec3,
    pub d: Vec3,
    pub l2: f32,
    pub ra: f32,
    pub dr: f32,
    pub belly: f32,
    pub min_r: f32,
    pub max_r: f32,
    pub max_r_flat: f32,
    pub has_flat: bool,
    pub flat_n: Vec3,
    pub flat_inv_minus_1: f32,
    pub flat_1_minus_inv: f32,
    pub flat_min_thin: f32,
    pub flat_max_thin: f32,
    pub inv_half_sum: f32,
    pub flat_thresh_base: f32,
    pub flat_fallback_d: f32,
    pub flat_fallback_d_sq: f32,
    pub half_len: f32,
    pub melt: f32,
    pub melt_denom: f32,
    pub center: Vec3,
    pub bound_r: f32,
    pub stout_factor: f32,
    pub hold_size: f32,
    pub hold_denom: f32,
}

impl FastLump {
    #[must_use]
    pub(crate) fn from_lump(l: &Lump) -> Self {
        let d = l.b - l.a;
        let l2 = d.length_squared();
        let half_len = l2.sqrt() * 0.5;
        let (center, bound_r) = l.bound();
        let min_r = l.ra.min(l.rb) + l.belly.min(0.0);
        let max_r = l.ra.max(l.rb) + l.belly.max(0.0);
        let (has_flat, flat_n, flat_inv_minus_1, flat_1_minus_inv, flat_min_thin, flat_max_thin, inv_half_sum, flat_thresh_base, flat_fallback_d, flat_len_min1, max_r_flat) = match l.flat {
            Some(f) => {
                let raw_len = f.length();
                let thin = raw_len.max(1e-3);
                let inv_thin = 1.0 / thin;
                let flat_min = thin.min(1.0);
                let flat_max = thin.max(1.0);
                let inv_hs = 0.5 * (thin + inv_thin);
                let thresh_base = half_len + max_r.max(0.0) * flat_max * inv_hs;
                let fallback_d = 1.01e-4 * flat_max * flat_max;
                let mr_flat = max_r.max(0.0) * flat_max;
                (true, f / thin, inv_thin - 1.0, 1.0 - inv_thin, flat_min, flat_max, inv_hs, thresh_base, fallback_d, raw_len.min(1.0), mr_flat)
            }
            None => (false, Vec3::ZERO, 0.0, 0.0, 1.0, 1.0, 1.0, bound_r, 0.0, 1.0, max_r.max(0.0)),
        };
        let stout_r = (l.ra.min(l.rb) + 0.5 * l.belly) * flat_len_min1;
        let stout_factor = ((stout_r - 0.35) / 2.4).clamp(0.0, 1.0);
        let hold_size = (l.ra.max(l.rb) + l.belly).max(0.2);
        let hold_denom = 0.22 * hold_size + 0.4;
        Self {
            joint: l.joint as u16,
            a: l.a,
            d,
            l2,
            ra: l.ra,
            dr: l.rb - l.ra,
            belly: l.belly,
            min_r,
            max_r,
            max_r_flat,
            has_flat,
            flat_n,
            flat_inv_minus_1,
            flat_1_minus_inv,
            flat_min_thin,
            flat_max_thin,
            inv_half_sum,
            flat_thresh_base,
            flat_fallback_d,
            flat_fallback_d_sq: flat_fallback_d * flat_fallback_d,
            half_len,
            melt: l.melt,
            melt_denom: l.melt.max(1e-4),
            center,
            bound_r,
            stout_factor,
            hold_size,
            hold_denom,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn distance(&self, p: Vec3) -> f32 {
        let pa = p - self.a;
        let t = if self.l2 > 0.0 { (pa.dot(self.d) / self.l2).clamp(0.0, 1.0) } else { 0.0 };
        let mut off = pa - self.d * t;
        let mut r = self.ra + self.dr * t;
        if self.belly != 0.0 && t > 0.0 && t < 1.0 {
            r += self.belly * (4.0 * t * (1.0 - t)).powf(0.8);
        }
        if !self.has_flat {
            return off.length() - r;
        }
        off += self.flat_n * off.dot(self.flat_n) * self.flat_inv_minus_1;
        let k0 = off.length();
        let across = off - self.flat_n * off.dot(self.flat_n) * self.flat_1_minus_inv;
        let k1 = across.length();
        if k1 > 1e-4 && k0 > 1e-4 { k0 * (k0 - r) / k1 } else { (k0 - r) * self.flat_min_thin }
    }

    /// Guaranteed lower bound on `self.distance(p)` given a lower bound `d_seg >= 0.0` on
    /// the Euclidean distance from `p` to segment `[a, b]`.
    #[inline]
    #[must_use]
    pub(crate) fn lower_bound_from_seg_dist(&self, d_seg: f32) -> f32 {
        if !self.has_flat {
            return d_seg - self.max_r;
        }
        // Fallback branch `(k0 - r) * flat_min_thin` (taken whenever k0 <= 1e-4 or k1 <= 1e-4,
        // which can happen whenever d_seg / flat_max_thin^2 <= 1e-4).
        let fallback_lo = (d_seg / self.flat_max_thin - self.max_r) * self.flat_min_thin;
        let main_lo = if self.max_r < 0.0 {
            fallback_lo
        } else {
            let b2 = d_seg / self.inv_half_sum - self.max_r * self.flat_max_thin;
            if d_seg >= self.max_r_flat { fallback_lo.max(b2) } else { b2 }
        };
        if d_seg <= self.flat_fallback_d {
            main_lo.min(fallback_lo)
        } else {
            main_lo
        }
    }

    /// Exact `[min, max]` interval enclosing `self.distance(p)` for all `p` with `|p - center| <= radius`.
    #[inline]
    #[must_use]
    pub(crate) fn bounds_on_ball(&self, center: Vec3, radius: f32) -> (f32, f32) {
        let pa = center - self.a;
        let t = if self.l2 > 0.0 { (pa.dot(self.d) / self.l2).clamp(0.0, 1.0) } else { 0.0 };
        let d_seg = (pa - self.d * t).length();
        let d_min = (d_seg - radius).max(0.0);
        let d_max = d_seg + radius;
        let lo = self.lower_bound_from_seg_dist(d_min);
        let hi = if !self.has_flat {
            d_max - self.min_r
        } else {
            let r_term = if self.min_r >= 0.0 { self.min_r * self.flat_min_thin } else { self.min_r * self.flat_max_thin };
            d_max.max(1e-4) - r_term
        };
        (lo, hi)
    }

    /// Evaluates distance to `p`, returning `None` early whenever exact distance is guaranteed `>= margin`.
    #[inline]
    #[must_use]
    pub(crate) fn distance_if_below(&self, p: Vec3, margin: f32) -> Option<f32> {
        if self.can_skip(p, margin) {
            return None;
        }
        let pa = p - self.a;
        let t = if self.l2 > 0.0 { (pa.dot(self.d) / self.l2).clamp(0.0, 1.0) } else { 0.0 };
        let mut off = pa - self.d * t;
        let off_sq = off.length_squared();
        if !self.has_flat {
            let thresh = self.max_r + margin;
            if thresh <= 0.0 || off_sq >= thresh * thresh {
                return None;
            }
            let mut r = self.ra + self.dr * t;
            if self.belly != 0.0 && t > 0.0 && t < 1.0 {
                r += self.belly * (4.0 * t * (1.0 - t)).powf(0.8);
            }
            return Some(off_sq.sqrt() - r);
        }
        if self.max_r < 0.0 || off_sq <= self.flat_fallback_d_sq {
            if self.lower_bound_from_seg_dist(off_sq.sqrt()) >= margin {
                return None;
            }
        } else if margin <= 0.0 {
            if off_sq >= self.max_r_flat * self.max_r_flat {
                return None;
            }
        } else {
            let thresh = (self.max_r * self.flat_max_thin + margin) * self.inv_half_sum;
            if off_sq >= thresh * thresh {
                return None;
            }
        }
        let mut r = self.ra + self.dr * t;
        if self.belly != 0.0 && t > 0.0 && t < 1.0 {
            r += self.belly * (4.0 * t * (1.0 - t)).powf(0.8);
        }
        off += self.flat_n * off.dot(self.flat_n) * self.flat_inv_minus_1;
        let k0 = off.length();
        let across = off - self.flat_n * off.dot(self.flat_n) * self.flat_1_minus_inv;
        let k1 = across.length();
        Some(if k1 > 1e-4 && k0 > 1e-4 { k0 * (k0 - r) / k1 } else { (k0 - r) * self.flat_min_thin })
    }

    /// True if `self.distance(p)` is guaranteed to be at least `margin`, so `melt` cannot change.
    #[inline]
    pub(crate) fn can_skip(&self, p: Vec3, margin: f32) -> bool {
        let dist_sq = (p - self.center).length_squared();
        if !self.has_flat {
            let thresh = self.bound_r + margin;
            thresh <= 0.0 || dist_sq >= thresh * thresh
        } else if self.max_r < 0.0 {
            false
        } else {
            let min_no_fallback = self.half_len + self.flat_fallback_d;
            let thresh = if margin <= 0.0 {
                self.bound_r.max(min_no_fallback)
            } else {
                (self.flat_thresh_base + margin * self.inv_half_sum).max(min_no_fallback)
            };
            dist_sq >= thresh * thresh
        }
    }
}

/// Exact `[min, max]` interval enclosing `body_fast(solids, hollows, p)` for all `p` with `|p - center| <= radius`.
/// Exploits monotonicity of `melt(a, b, k)` (non-decreasing in both arguments) and hollow subtraction.
#[inline]
#[must_use]
pub(crate) fn body_bounds_on_ball(solids: &[FastLump], hollows: &[FastLump], center: Vec3, radius: f32) -> (f32, f32) {
    let Some((first, rest)) = solids.split_first() else {
        return (f32::MAX, f32::MAX);
    };
    let (mut d_lo, mut d_hi) = first.bounds_on_ball(center, radius);
    for l in rest {
        let (own_lo, own_hi) = l.bounds_on_ball(center, radius);
        d_lo = melt_denom(d_lo, own_lo, l.melt, l.melt_denom);
        d_hi = melt_denom(d_hi, own_hi, l.melt, l.melt_denom);
    }
    for l in hollows {
        let (h_lo, h_hi) = l.bounds_on_ball(center, radius);
        d_lo = -melt_denom(-d_lo, h_hi, l.melt, l.melt_denom);
        d_hi = -melt_denom(-d_hi, h_lo, l.melt, l.melt_denom);
    }
    (d_lo, d_hi)
}

/// The smaller of two distances with a round seam `k` wide.
#[must_use]
#[inline]
pub fn melt(a: f32, b: f32, k: f32) -> f32 {
    let diff = (a - b).abs();
    if diff >= k {
        return a.min(b);
    }
    let h = (k - diff) / k.max(1e-4);
    a.min(b) - h * h * k * 0.25
}

#[inline]
fn melt_denom(a: f32, b: f32, k: f32, denom: f32) -> f32 {
    let diff = (a - b).abs();
    if diff >= k {
        return a.min(b);
    }
    let h = (k - diff) / denom;
    a.min(b) - h * h * k * 0.25
}

/// Zero-allocation SDF evaluation on pre-split, precompiled solid and hollow lumps.
#[inline]
#[must_use]
pub(crate) fn body_fast(solids: &[FastLump], hollows: &[FastLump], p: Vec3) -> f32 {
    let Some((first, rest)) = solids.split_first() else {
        return f32::MAX;
    };
    let mut d = first.distance(p);
    for l in rest {
        if let Some(own) = l.distance_if_below(p, d + l.melt.max(0.0)) {
            d = melt_denom(d, own, l.melt, l.melt_denom);
        }
    }
    for l in hollows {
        if let Some(own) = l.distance_if_below(p, -d + l.melt.max(0.0)) {
            d = -melt_denom(-d, own, l.melt, l.melt_denom);
        }
    }
    d
}

/// Distance to the whole body.
#[must_use]
pub fn body<'a>(lumps: impl Iterator<Item = &'a Lump>, p: Vec3) -> f32 {
    let mut d = f32::MAX;
    let mut cut_stack: [Option<&'a Lump>; 64] = [None; 64];
    let mut cut_len = 0usize;
    let mut cut_overflow: Option<Vec<&'a Lump>> = None;
    for l in lumps {
        if l.hollow {
            if cut_len < cut_stack.len() {
                cut_stack[cut_len] = Some(l);
                cut_len += 1;
            } else {
                cut_overflow.get_or_insert_with(Vec::new).push(l);
            }
        } else {
            let own = l.distance(p);
            d = if d == f32::MAX { own } else { melt(d, own, l.melt) };
        }
    }
    if d == f32::MAX {
        return f32::MAX;
    }
    for l in cut_stack[..cut_len].iter().flatten() {
        d = -melt(-d, l.distance(p), l.melt);
    }
    if let Some(extra) = cut_overflow {
        for l in extra {
            d = -melt(-d, l.distance(p), l.melt);
        }
    }
    d
}

#[inline]
fn hash_vec3a(base: u32) -> Vec3A {
    let h1 = base ^ 0x9e37_79b9u32;
    let h1 = (h1 ^ (h1 >> 13)).wrapping_mul(0x5bd1_e995);
    let h2 = base ^ 2u32.wrapping_mul(0x9e37_79b9);
    let h2 = (h2 ^ (h2 >> 13)).wrapping_mul(0x5bd1_e995);
    let h3 = base ^ 3u32.wrapping_mul(0x9e37_79b9);
    let h3 = (h3 ^ (h3 >> 13)).wrapping_mul(0x5bd1_e995);
    Vec3A::new(
        ((h1 ^ (h1 >> 15)) & 0xffff) as f32,
        ((h2 ^ (h2 >> 15)) & 0xffff) as f32,
        ((h3 ^ (h3 >> 15)) & 0xffff) as f32,
    ) / 65535.0
}

/// Smooth noise, 0 to 1, one hill a metre.
#[must_use]
pub fn noise(p: Vec3) -> f32 {
    let c = p.floor();
    let f = p - c;
    let f = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let i = [c.x as i32, c.y as i32, c.z as i32];
    let x0 = (i[0] as u32).wrapping_mul(0x8da6_b343);
    let x1 = (i[0].wrapping_add(1) as u32).wrapping_mul(0x8da6_b343);
    let y0 = (i[1] as u32).wrapping_mul(0xd816_3841);
    let y1 = (i[1].wrapping_add(1) as u32).wrapping_mul(0xd816_3841);
    let z0 = (i[2] as u32).wrapping_mul(0xcb1a_b31f) ^ 7u32.wrapping_mul(0x9e37_79b9);
    let z1 = (i[2].wrapping_add(1) as u32).wrapping_mul(0xcb1a_b31f) ^ 7u32.wrapping_mul(0x9e37_79b9);
    let finish = |h: u32| {
        let h = (h ^ (h >> 13)).wrapping_mul(0x5bd1_e995);
        ((h ^ (h >> 15)) & 0xffff) as f32 / 65535.0
    };
    let l = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let row = |y: u32, z: u32| l(finish(x0 ^ y ^ z), finish(x1 ^ y ^ z), f.x);
    l(l(row(y0, z0), row(y1, z0), f.y), l(row(y0, z1), row(y1, z1), f.y), f.z)
}

/// Cells one metre wide: distance to the nearest middle, and to the seam with the next cell.
#[must_use]
pub fn cells(p: Vec3) -> (f32, f32) {
    let c = p.floor();
    let f = p - c;
    let i = [c.x as i32, c.y as i32, c.z as i32];
    let p_a = Vec3A::from(p);
    // Visit all 8 nearest-octant cells first so d1_sq and d2_sq tighten before outer 19 cells.
    let ox = if f.x < 0.5 { [0, -1, 1] } else { [0, 1, -1] };
    let oy = if f.y < 0.5 { [0, -1, 1] } else { [0, 1, -1] };
    let oz = if f.z < 0.5 { [0, -1, 1] } else { [0, 1, -1] };
    let min_x = [0.0f32, f.x.min(1.0 - f.x).powi(2), f.x.max(1.0 - f.x).powi(2)];
    let min_y = [0.0f32, f.y.min(1.0 - f.y).powi(2), f.y.max(1.0 - f.y).powi(2)];
    let min_z = [0.0f32, f.z.min(1.0 - f.z).powi(2), f.z.max(1.0 - f.z).powi(2)];
    let gx_v = [i[0].wrapping_add(ox[0]), i[0].wrapping_add(ox[1]), i[0].wrapping_add(ox[2])];
    let gy_v = [i[1].wrapping_add(oy[0]), i[1].wrapping_add(oy[1]), i[1].wrapping_add(oy[2])];
    let gz_v = [i[2].wrapping_add(oz[0]), i[2].wrapping_add(oz[1]), i[2].wrapping_add(oz[2])];
    let gx_f = [gx_v[0] as f32, gx_v[1] as f32, gx_v[2] as f32];
    let gy_f = [gy_v[0] as f32, gy_v[1] as f32, gy_v[2] as f32];
    let gz_f = [gz_v[0] as f32, gz_v[1] as f32, gz_v[2] as f32];
    let hx_v = [
        (gx_v[0] as u32).wrapping_mul(0x8da6_b343),
        (gx_v[1] as u32).wrapping_mul(0x8da6_b343),
        (gx_v[2] as u32).wrapping_mul(0x8da6_b343),
    ];
    let hy_v = [
        (gy_v[0] as u32).wrapping_mul(0xd816_3841),
        (gy_v[1] as u32).wrapping_mul(0xd816_3841),
        (gy_v[2] as u32).wrapping_mul(0xd816_3841),
    ];
    let hz_v = [
        (gz_v[0] as u32).wrapping_mul(0xcb1a_b31f),
        (gz_v[1] as u32).wrapping_mul(0xcb1a_b31f),
        (gz_v[2] as u32).wrapping_mul(0xcb1a_b31f),
    ];
    let (mut d1_sq, mut d2_sq) = (81.0f32, 81.0f32);
    // Stage 1: 8 nearest-octant cells
    for kz in 0..2 {
        let mz = min_z[kz];
        if mz >= d2_sq {
            break;
        }
        let zf = gz_f[kz];
        for ky in 0..2 {
            let myz = mz + min_y[ky];
            if myz >= d2_sq {
                break;
            }
            let yf = gy_f[ky];
            let yz_base = hz_v[kz] ^ hy_v[ky];
            for kx in 0..2 {
                if myz + min_x[kx] >= d2_sq {
                    break;
                }
                let q = Vec3A::new(gx_f[kx], yf, zf) + hash_vec3a(yz_base ^ hx_v[kx]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    (d1_sq, d2_sq) = (d_sq, d1_sq);
                } else if d_sq < d2_sq {
                    d2_sq = d_sq;
                }
            }
        }
    }
    // Stage 2: outer 19 cells (kx == 2 || ky == 2 || kz == 2)
    // 2a: kx == 2 with kz < 2, ky < 2 (4 cells)
    if min_x[2] < d2_sq {
        let xf = gx_f[2];
        for kz in 0..2 {
            let mzx = min_z[kz] + min_x[2];
            if mzx >= d2_sq {
                break;
            }
            let zf = gz_f[kz];
            for ky in 0..2 {
                if mzx + min_y[ky] >= d2_sq {
                    break;
                }
                let q = Vec3A::new(xf, gy_f[ky], zf) + hash_vec3a(hz_v[kz] ^ hy_v[ky] ^ hx_v[2]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    (d1_sq, d2_sq) = (d_sq, d1_sq);
                } else if d_sq < d2_sq {
                    d2_sq = d_sq;
                }
            }
        }
    }
    // 2b: ky == 2 with kz < 2, kx in 0..3 (6 cells)
    if min_y[2] < d2_sq {
        let yf = gy_f[2];
        for kz in 0..2 {
            let myz = min_z[kz] + min_y[2];
            if myz >= d2_sq {
                break;
            }
            let zf = gz_f[kz];
            let yz_base = hz_v[kz] ^ hy_v[2];
            for kx in 0..3 {
                if myz + min_x[kx] >= d2_sq {
                    break;
                }
                let q = Vec3A::new(gx_f[kx], yf, zf) + hash_vec3a(yz_base ^ hx_v[kx]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    (d1_sq, d2_sq) = (d_sq, d1_sq);
                } else if d_sq < d2_sq {
                    d2_sq = d_sq;
                }
            }
        }
    }
    // 2c: kz == 2 with ky in 0..3, kx in 0..3 (9 cells)
    if min_z[2] < d2_sq {
        let zf = gz_f[2];
        let mz = min_z[2];
        for ky in 0..3 {
            let myz = mz + min_y[ky];
            if myz >= d2_sq {
                break;
            }
            let yf = gy_f[ky];
            let yz_base = hz_v[2] ^ hy_v[ky];
            for kx in 0..3 {
                if myz + min_x[kx] >= d2_sq {
                    break;
                }
                let q = Vec3A::new(gx_f[kx], yf, zf) + hash_vec3a(yz_base ^ hx_v[kx]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    (d1_sq, d2_sq) = (d_sq, d1_sq);
                } else if d_sq < d2_sq {
                    d2_sq = d_sq;
                }
            }
        }
    }
    let d1 = d1_sq.sqrt();
    let d2 = d2_sq.sqrt();
    (d1, (d2 - d1) * 0.5)
}

/// Nearest cell-center distance only (matches `cells(p).0` using tighter `d1_sq` pruning).
#[must_use]
pub(crate) fn cells_nearest(p: Vec3) -> f32 {
    let c = p.floor();
    let f = p - c;
    let i = [c.x as i32, c.y as i32, c.z as i32];
    let p_a = Vec3A::from(p);
    let ox = if f.x < 0.5 { [0, -1, 1] } else { [0, 1, -1] };
    let oy = if f.y < 0.5 { [0, -1, 1] } else { [0, 1, -1] };
    let oz = if f.z < 0.5 { [0, -1, 1] } else { [0, 1, -1] };
    let min_x = [0.0f32, f.x.min(1.0 - f.x).powi(2), f.x.max(1.0 - f.x).powi(2)];
    let min_y = [0.0f32, f.y.min(1.0 - f.y).powi(2), f.y.max(1.0 - f.y).powi(2)];
    let min_z = [0.0f32, f.z.min(1.0 - f.z).powi(2), f.z.max(1.0 - f.z).powi(2)];
    let gx_v = [i[0].wrapping_add(ox[0]), i[0].wrapping_add(ox[1]), i[0].wrapping_add(ox[2])];
    let gy_v = [i[1].wrapping_add(oy[0]), i[1].wrapping_add(oy[1]), i[1].wrapping_add(oy[2])];
    let gz_v = [i[2].wrapping_add(oz[0]), i[2].wrapping_add(oz[1]), i[2].wrapping_add(oz[2])];
    let hx_v = [
        (gx_v[0] as u32).wrapping_mul(0x8da6_b343),
        (gx_v[1] as u32).wrapping_mul(0x8da6_b343),
        (gx_v[2] as u32).wrapping_mul(0x8da6_b343),
    ];
    let hy_v = [
        (gy_v[0] as u32).wrapping_mul(0xd816_3841),
        (gy_v[1] as u32).wrapping_mul(0xd816_3841),
        (gy_v[2] as u32).wrapping_mul(0xd816_3841),
    ];
    let hz_v = [
        (gz_v[0] as u32).wrapping_mul(0xcb1a_b31f),
        (gz_v[1] as u32).wrapping_mul(0xcb1a_b31f),
        (gz_v[2] as u32).wrapping_mul(0xcb1a_b31f),
    ];
    let mut d1_sq = 81.0f32;
    for kz in 0..2 {
        let mz = min_z[kz];
        if mz >= d1_sq {
            continue;
        }
        let gz_f = gz_v[kz] as f32;
        for ky in 0..2 {
            let myz = mz + min_y[ky];
            if myz >= d1_sq {
                continue;
            }
            let gy_f = gy_v[ky] as f32;
            let yz_base = hz_v[kz] ^ hy_v[ky];
            for kx in 0..2 {
                if myz + min_x[kx] >= d1_sq {
                    continue;
                }
                let q = Vec3A::new(gx_v[kx] as f32, gy_f, gz_f) + hash_vec3a(yz_base ^ hx_v[kx]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    d1_sq = d_sq;
                }
            }
        }
    }
    if min_x[2] < d1_sq {
        let gx_f = gx_v[2] as f32;
        for kz in 0..2 {
            let mzx = min_z[kz] + min_x[2];
            if mzx >= d1_sq {
                continue;
            }
            let gz_f = gz_v[kz] as f32;
            for ky in 0..2 {
                if mzx + min_y[ky] >= d1_sq {
                    continue;
                }
                let q = Vec3A::new(gx_f, gy_v[ky] as f32, gz_f) + hash_vec3a(hz_v[kz] ^ hy_v[ky] ^ hx_v[2]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    d1_sq = d_sq;
                }
            }
        }
    }
    if min_y[2] < d1_sq {
        let gy_f = gy_v[2] as f32;
        for kz in 0..2 {
            let myz = min_z[kz] + min_y[2];
            if myz >= d1_sq {
                continue;
            }
            let gz_f = gz_v[kz] as f32;
            let yz_base = hz_v[kz] ^ hy_v[2];
            for kx in 0..3 {
                if myz + min_x[kx] >= d1_sq {
                    continue;
                }
                let q = Vec3A::new(gx_v[kx] as f32, gy_f, gz_f) + hash_vec3a(yz_base ^ hx_v[kx]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    d1_sq = d_sq;
                }
            }
        }
    }
    if min_z[2] < d1_sq {
        let gz_f = gz_v[2] as f32;
        let mz = min_z[2];
        for ky in 0..3 {
            let myz = mz + min_y[ky];
            if myz >= d1_sq {
                continue;
            }
            let gy_f = gy_v[ky] as f32;
            let yz_base = hz_v[2] ^ hy_v[ky];
            for kx in 0..3 {
                if myz + min_x[kx] >= d1_sq {
                    continue;
                }
                let q = Vec3A::new(gx_v[kx] as f32, gy_f, gz_f) + hash_vec3a(yz_base ^ hx_v[kx]);
                let d_sq = (q - p_a).length_squared();
                if d_sq < d1_sq {
                    d1_sq = d_sq;
                }
            }
        }
    }
    d1_sq.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_hold_on_the_axes() {
        let l = Lump::new(0, Vec3::ZERO, Vec3::X * 10.0, 2.0, 1.0);
        assert!((l.distance(Vec3::new(0.0, 5.0, 0.0)) - 3.0).abs() < 1e-4);
        let f = l.flat(Vec3::Y * 0.5);
        assert!(f.distance(Vec3::new(0.0, 1.0, 0.0)).abs() < 1e-3, "half as thick upwards");
        assert!(f.distance(Vec3::new(0.0, 0.0, 2.0)).abs() < 1e-3, "as thick as before sideways");
        assert!(f.distance(Vec3::new(5.0, 0.0, 0.0)) < 0.0);
    }

    #[test]
    fn a_hollow_takes_flesh_away() {
        let b = [Lump::ball(0, Vec3::ZERO, 3.0), Lump::ball(0, Vec3::X * 3.0, 1.0).melt(0.1).cut()];
        assert!(body(b.iter(), Vec3::X * 2.5) > 0.0);
        assert!(body(b.iter(), Vec3::ZERO) < 0.0);
    }

    #[test]
    fn body_and_fast_match_with_many_hollows_and_all_hollow() {
        let only_hollow = [Lump::ball(0, Vec3::ZERO, 2.0).cut()];
        assert_eq!(body(only_hollow.iter(), Vec3::ZERO), f32::MAX);
        assert_eq!(body_fast(&[], &[FastLump::from_lump(&only_hollow[0])], Vec3::ZERO), f32::MAX);

        let mut lumps = vec![
            Lump::new(0, Vec3::new(-4.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 0.0), 2.5, 1.8).belly(0.7).melt(1.2),
            Lump::new(1, Vec3::new(0.0, -2.0, 0.0), Vec3::new(0.0, 3.0, 0.0), 1.6, 1.1).flat(Vec3::Y * 0.4).melt(0.9),
        ];
        // Add 70 hollows to exercise both the 64-slot stack buffer and overflow path in `body`.
        for k in 0..70 {
            let a = k as f32 * 0.37;
            lumps.push(Lump::ball(0, Vec3::new(a.cos() * 2.2, a.sin() * 1.5, ((k % 5) as f32 - 2.0) * 0.6), 0.35).melt(0.2).cut());
        }
        let solids: Vec<FastLump> = lumps.iter().filter(|l| !l.hollow).map(FastLump::from_lump).collect();
        let hollows: Vec<FastLump> = lumps.iter().filter(|l| l.hollow).map(FastLump::from_lump).collect();
        for ix in -3..=3 {
            for iy in -2..=2 {
                let p = Vec3::new(ix as f32 * 1.1, iy as f32 * 0.9, 0.4);
                let d_pub = body(lumps.iter(), p);
                let d_fast = body_fast(&solids, &hollows, p);
                assert!((d_pub - d_fast).abs() < 1e-5, "p={p:?}: {d_pub} vs {d_fast}");
            }
        }
    }

    #[test]
    fn cells_and_noise_match_naive_and_handle_extreme_coords() {
        fn ref_hash(p: [i32; 3], s: u32) -> f32 {
            let h = (p[0] as u32).wrapping_mul(0x8da6_b343) ^ (p[1] as u32).wrapping_mul(0xd816_3841) ^ (p[2] as u32).wrapping_mul(0xcb1a_b31f) ^ s.wrapping_mul(0x9e37_79b9);
            let h = (h ^ (h >> 13)).wrapping_mul(0x5bd1_e995);
            ((h ^ (h >> 15)) & 0xffff) as f32 / 65535.0
        }
        fn ref_cells(p: Vec3) -> (f32, f32) {
            let c = p.floor();
            let i = [c.x as i32, c.y as i32, c.z as i32];
            let (mut d1, mut d2) = (9.0f32, 9.0f32);
            for k in 0..27 {
                let g = [i[0] + k % 3 - 1, i[1] + k / 3 % 3 - 1, i[2] + k / 9 - 1];
                let q = Vec3::new(g[0] as f32 + ref_hash(g, 1), g[1] as f32 + ref_hash(g, 2), g[2] as f32 + ref_hash(g, 3));
                let d = (q - p).length();
                if d < d1 {
                    (d1, d2) = (d, d1);
                } else {
                    d2 = d2.min(d);
                }
            }
            (d1, (d2 - d1) * 0.5)
        }
        for k in 0..500 {
            let p = Vec3::new(k as f32 * 0.37 - 80.0, (k as f32 * 1.13).sin() * 25.0, (k as f32 * 0.71).cos() * 40.0);
            let (a1, a2) = cells(p);
            let (b1, b2) = ref_cells(p);
            assert!((a1 - b1).abs() < 1e-6, "d1 mismatch at {p:?}: {a1} vs {b1}");
            assert!((a2 - b2).abs() < 1e-6, "seam mismatch at {p:?}: {a2} vs {b2}");
            let cn = cells_nearest(p);
            assert!((cn - b1).abs() < 1e-6, "cells_nearest mismatch at {p:?}: {cn} vs {b1}");
        }
        // Extreme/non-finite inputs must never panic with integer overflow in debug builds.
        for p in [Vec3::splat(f32::MAX), Vec3::splat(f32::MIN), Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)] {
            let _ = noise(p);
            let _ = cells(p);
            let _ = cells_nearest(p);
        }
    }

    #[test]
    fn fast_lump_skip_and_interval_bounds_hold_for_negative_radii_and_extreme_flat() {
        let cases = [
            // P1 #5: negative radius with thin < 1 and large margin
            Lump::new(0, Vec3::ZERO, Vec3::X * 2.0, -5.0, -5.0).flat(Vec3::Y * 0.1).melt(1.0),
            Lump::new(0, Vec3::ZERO, Vec3::X * 2.0, -5.0, -5.0).flat(Vec3::Y * 5.0).melt(1.0),
            // P0: k1 <= 1e-4 fallback with large thin and tiny radius (d=0.9 along flat axis)
            Lump::ball(0, Vec3::ZERO, 1e-5).flat(Vec3::Y * 100.0).melt(0.5),
            Lump::ball(0, Vec3::ZERO, 1e-5).flat(Vec3::Y * 1e-3).melt(0.5),
            // Extreme flat(thin > 1) and flat(thin < 1)
            Lump::new(0, Vec3::ZERO, Vec3::X * 2.0, 2.0, 2.0).flat(Vec3::Y * 5.0).melt(0.5),
            Lump::new(0, Vec3::ZERO, Vec3::X * 2.0, 0.5, 0.5).flat(Vec3::Y * 0.16).melt(0.35),
            // Negative and positive belly + steep taper
            Lump::new(0, Vec3::ZERO, Vec3::X * 2.0, 6.0, 6.0).belly(-5.9).melt(0.5),
            Lump::new(0, Vec3::ZERO, Vec3::X * 0.5, 0.1, 8.0).melt(0.5),
        ];
        // Direct check of the exact thin=100, max_r=1e-5, d=0.9 counterexample:
        let thin100 = Lump::ball(0, Vec3::ZERO, 1e-5).flat(Vec3::Y * 100.0);
        let fl100 = FastLump::from_lump(&thin100);
        let p_axis = Vec3::new(0.0, 0.9, 0.0);
        let exact100 = thin100.distance(p_axis);
        let lb100 = fl100.lower_bound_from_seg_dist(0.9);
        assert!(lb100 <= exact100 + 1e-6, "thin=100 lb={lb100} > exact={exact100}");
        assert!(!fl100.can_skip(p_axis, 0.01), "thin=100 falsely skipped at margin=0.01");
        assert!(fl100.distance_if_below(p_axis, 0.01).is_some(), "thin=100 distance_if_below falsely skipped");

        // Negative melt regression: d=4, own=-2, melt=-10 must yield -2.0, not +4.0.
        let neg_melt_lumps = [
            Lump::ball(0, Vec3::ZERO, 1.0),
            Lump::ball(0, Vec3::X * 5.0, 2.0).melt(-10.0),
        ];
        let neg_solids: Vec<FastLump> = neg_melt_lumps.iter().map(FastLump::from_lump).collect();
        let d_ref = body(neg_melt_lumps.iter(), Vec3::X * 5.0);
        let d_fast = body_fast(&neg_solids, &[], Vec3::X * 5.0);
        assert!((d_ref - (-2.0)).abs() < 1e-5 && (d_fast - d_ref).abs() < 1e-5, "neg melt: ref={d_ref} fast={d_fast}");

        for l in cases {
            let fl = FastLump::from_lump(&l);
            for ix in -4..=4 {
                for iy in -4..=4 {
                    let p = Vec3::new(ix as f32 * 0.7, iy as f32 * 0.7, 0.35);
                    let exact = l.distance(p);
                    assert!((fl.distance(p) - exact).abs() < 1e-5);
                    for margin in [-5.0, 0.0, 0.01, 1.0, 5.0, 10.0] {
                        if let Some(got) = fl.distance_if_below(p, margin) {
                            assert!((got - exact).abs() < 1e-5);
                        } else {
                            assert!(exact >= margin - 1e-4, "false skip: l={l:?} p={p:?} exact={exact} margin={margin}");
                        }
                    }
                }
            }
            // Verify ball interval bounds enclose sampled interior points (including on-axis points).
            for (center, r) in [(Vec3::new(0.5, 0.5, 0.5), 1.5), (Vec3::new(0.0, 0.9, 0.0), 0.1)] {
                let (lo, hi) = fl.bounds_on_ball(center, r);
                for dx in [-0.5f32, 0.0, 0.5] {
                    for dy in [-0.5f32, 0.0, 0.5] {
                        for dz in [-0.5f32, 0.0, 0.5] {
                            let off = Vec3::new(dx, dy, dz) * r;
                            if off.length() <= r {
                                let p = center + off;
                                let exact = l.distance(p);
                                assert!(lo <= exact + 1e-4 && exact <= hi + 1e-4, "ball bound failed: {lo} <= {exact} <= {hi} for {l:?} at {p:?}");
                            }
                        }
                    }
                }
            }
        }
    }
}
