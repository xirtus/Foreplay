// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Takes the grain out of light that came through the skin.
//!
//! That light is smooth by nature, so neighbours that face the same way at the
//! same depth may share it. Shine is shared only with the nearest dots, hair only
//! along each hair, and eyes keep every ray as it fell.

use bevy_math::{Vec2, Vec3};

/// What the rays of one pixel met.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Dot {
    /// Light that is left as it is.
    pub plain: Vec3,
    /// Light out of the skin, summed and squared (its brightness).
    pub soft: Vec3,
    pub squared: f32,
    /// Skin met by the rays: colour, way it faces, place.
    pub colour: Vec3,
    pub facing: Vec3,
    pub place: Vec3,
    /// Rays that met skin first.
    pub skin: f32,
    /// The same, with those its oil mirrored away.
    pub oil: f32,
    /// Light from the rays that met hair first, their number, and which way
    /// the hair runs across the picture (doubled angle, so ends don't matter).
    pub hair: Vec3,
    pub hairs: f32,
    pub along: Vec2,
}

impl Dot {
    /// As if `k` times as many rays had met it.
    pub fn of(self, k: f32) -> Self {
        Self {
            plain: self.plain * k,
            soft: self.soft * k,
            squared: self.squared * k,
            colour: self.colour * k,
            facing: self.facing * k,
            place: self.place * k,
            skin: self.skin * k,
            oil: self.oil * k,
            hair: self.hair * k,
            hairs: self.hairs * k,
            along: self.along * k,
        }
    }
}

/// Light per ray of each dot. `samples` rays went through each.
pub(super) fn clean(dots: &[Dot], width: usize, samples: f32) -> Vec<Vec3> {
    let height = dots.len() / width;
    let luma = |c: Vec3| c.dot(Vec3::new(0.25, 0.6, 0.15));
    // Skin colour is divided out, so freckles and lips stay sharp.
    let colour: Vec<Vec3> = dots.iter().map(|d| (d.colour / d.skin.max(1.0)).max(Vec3::splat(0.01))).collect();
    let mut light: Vec<Vec3> = dots.iter().zip(&colour).map(|(d, c)| d.soft / d.skin.max(1.0) / *c).collect();
    // How far off the mean may be: the spread between rays over their number.
    let mut doubt: Vec<f32> = dots
        .iter()
        .zip(&colour)
        .map(|(d, c)| {
            let n = d.skin.max(1.0);
            let mean = luma(d.soft / n);
            ((d.squared / n - mean * mean).max(0.0) / n + (0.2 * mean).powi(2) / n) / luma(*c).powi(2)
        })
        .collect();
    let facing: Vec<Vec3> = dots.iter().map(|d| d.facing.normalize_or_zero()).collect();
    let place: Vec<Vec3> = dots.iter().map(|d| d.place / d.skin.max(1.0)).collect();
    // Doubt itself is noisy: spread it a little first.
    let steady = |doubt: &[f32], x: usize, y: usize| {
        let (mut s, mut w) = (0.0, 0.0);
        for v in y.saturating_sub(1)..(y + 2).min(height) {
            for u in x.saturating_sub(1)..(x + 2).min(width) {
                if dots[v * width + u].skin > 0.0 {
                    s += doubt[v * width + u];
                    w += 1.0;
                }
            }
        }
        s / f32::max(w, 1.0)
    };
    for pass in 0..4 {
        let step = 1_isize << pass;
        let mut next = light.clone();
        let mut next_doubt = doubt.clone();
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                if dots[i].skin <= 0.0 {
                    continue;
                }
                let sigma = 3.0 * steady(&doubt, x, y).sqrt() + 1e-4;
                let near = 0.0014 * step as f32;
                let (mut sum, mut all, mut off) = (Vec3::ZERO, 0.0, 0.0);
                for dy in -2..=2_isize {
                    for dx in -2..=2_isize {
                        let (u, v) = (x as isize + dx * step, y as isize + dy * step);
                        if u < 0 || v < 0 || u >= width as isize || v >= height as isize {
                            continue;
                        }
                        let j = v as usize * width + u as usize;
                        if dots[j].skin <= 0.0 {
                            continue;
                        }
                        let k = [0.375, 0.25, 0.0625];
                        let mut w = k[dx.unsigned_abs()] * k[dy.unsigned_abs()] * dots[j].skin;
                        w *= facing[i].dot(facing[j]).max(0.0).powi(40);
                        w *= (-((place[i] - place[j]).dot(facing[i]) / near).powi(2)).exp();
                        w *= (-luma(light[i] - light[j]).abs() / sigma).exp();
                        sum += light[j] * w;
                        all += w;
                        off += doubt[j] * w * w;
                    }
                }
                if all > 0.0 {
                    next[i] = sum / all;
                    next_doubt[i] = off / (all * all);
                }
            }
        }
        light = next;
        doubt = next_doubt;
    }
    let mut plain = calm(dots, width);
    // The shine on skin is a sheen, not glitter: share it with the nearest
    // skin that faces the same way.
    let sparks = plain.clone();
    let sheen = |j: usize| dots[j].skin > 0.0 && dots[j].oil > 0.4 * samples && dots[j].oil + dots[j].hairs > 0.99 * samples;
    for (i, own) in plain.iter_mut().enumerate().filter(|(i, _)| sheen(*i)) {
        let (x, y) = (i % width, i / width);
        let (mut sum, mut all) = (Vec3::ZERO, 0.0);
        for v in y.saturating_sub(2)..(y + 3).min(height) {
            for u in x.saturating_sub(2)..(x + 3).min(width) {
                let j = v * width + u;
                if !sheen(j) || (place[i] - place[j]).dot(facing[i]).abs() > 0.0014 {
                    continue;
                }
                let far = (x.abs_diff(u).pow(2) + y.abs_diff(v).pow(2)) as f32;
                let w = (-far / 2.6).exp() * facing[i].dot(facing[j]).max(0.0).powi(30);
                sum += sparks[j] * w;
                all += w * dots[j].oil;
            }
        }
        if all > 0.0 {
            *own = sum / all * dots[i].oil;
        }
    }
    let hair = comb(dots, width);
    let all: Vec<Vec3> = dots
        .iter()
        .enumerate()
        .map(|(i, d)| (plain[i] + hair[i] * d.hairs + light[i] * colour[i] * d.skin) / samples)
        .collect();
    // On skin, a dot unlike all around it is chance. Lines and spots have at
    // least two neighbours like them, and stay.
    (0..all.len())
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let own = luma(all[i]);
            if dots[i].oil < 0.5 * samples || x == 0 || y == 0 || x + 1 == width || y + 1 == height || own <= 0.0 {
                return all[i];
            }
            let mut near = [0.0_f32; 9];
            for (k, n) in near.iter_mut().enumerate() {
                *n = luma(all[(y + k / 3 - 1) * width + x + k % 3 - 1]);
            }
            near[4] = near[0];
            near.sort_by(f32::total_cmp);
            all[i] * (own.clamp(near[2], near[6]) / own)
        })
        .collect()
}

/// Light of the hair, per ray: brightness is shared along each hair, and
/// colour, which changes slowly in hair, with all hair around.
fn comb(dots: &[Dot], width: usize) -> Vec<Vec3> {
    const REACH: isize = 7;
    let height = dots.len() / width;
    let luma = |c: Vec3| c.dot(Vec3::new(0.25, 0.6, 0.15));
    let own = |j: usize| dots[j].hair / dots[j].hairs.max(1.0);
    let at = |x: isize, y: isize| {
        let inside = x >= 0 && y >= 0 && x < width as isize && y < height as isize;
        inside.then(|| y as usize * width + x as usize).filter(|&j| dots[j].hairs > 0.0)
    };
    (0..dots.len())
        .map(|i| {
            let d = &dots[i];
            if d.hairs <= 0.0 {
                return Vec3::ZERO;
            }
            let (x, y) = ((i % width) as f32, (i / width) as f32);
            let way = d.along.normalize_or_zero();
            // How well the hairs of this dot agree on a direction.
            let tidy = d.along.length() / d.hairs;
            let half = 0.5 * way.y.atan2(way.x);
            let step = Vec2::new(half.cos(), -half.sin());
            let (mut bright, mut all) = (0.0, 0.0);
            for k in -REACH..=REACH {
                let q = Vec2::new(x, y) + step * k as f32;
                let Some(j) = at(q.x.round() as isize, q.y.round() as isize) else { continue };
                let same = way.dot(dots[j].along.normalize_or_zero()).max(0.0).powi(8);
                let w = dots[j].hairs * (-(k * k) as f32 / 18.0).exp() * if k == 0 { 1.0 } else { same * tidy * tidy };
                // Roots, so that one bright ray does not rule the rest.
                bright += w * luma(own(j)).sqrt();
                all += w;
            }
            // Where hairs cross there is no direction to follow: share with
            // the nearest dots instead.
            for (u, v) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                if let Some(j) = at(x as isize + u, y as isize + v) {
                    let w = dots[j].hairs * 0.8 * (1.0 - tidy * tidy);
                    bright += w * luma(own(j)).sqrt();
                    all += w;
                }
            }
            let bright = (bright / all).powi(2);
            let mut tone = Vec3::ZERO;
            for v in -4..=4 {
                for u in -4..=4 {
                    if let Some(j) = at(x as isize + u, y as isize + v) {
                        let c = own(j);
                        tone += c / luma(c).max(1e-5).sqrt() * dots[j].hairs * (-((u * u + v * v) as f32) / 10.0).exp();
                    }
                }
            }
            tone * (bright / luma(tone).max(1e-9))
        })
        .collect()
}

/// The light that is not from the skin or hair, without lone sparks: no dot is
/// brighter than the third brightest around it, give or take a little.
fn calm(dots: &[Dot], width: usize) -> Vec<Vec3> {
    let height = dots.len() / width;
    let luma = |c: Vec3| c.dot(Vec3::new(0.25, 0.6, 0.15));
    (0..dots.len())
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let mut near = [0.0_f32; 8];
            let mut n = 0;
            for v in y.saturating_sub(1)..(y + 2).min(height) {
                for u in x.saturating_sub(1)..(x + 2).min(width) {
                    if (u, v) != (x, y) {
                        near[n] = luma(dots[v * width + u].plain);
                        n += 1;
                    }
                }
            }
            near.sort_by(|a, b| b.total_cmp(a));
            let c = dots[i].plain;
            c * (1.15 * near[2] / luma(c).max(1e-6)).min(1.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_goes_and_edges_stay() {
        // Two flat walls that face different ways, unevenly lit by chance.
        let (w, h, n) = (40, 20, 16.0);
        let mut seed = 7u32;
        let mut chance = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let dots: Vec<Dot> = (0..w * h)
            .map(|i| {
                let left = i % w < w / 2;
                let mut d = Dot { skin: n, colour: Vec3::splat(0.5 * n), ..Dot::default() };
                d.facing = if left { Vec3::X } else { Vec3::Z };
                for _ in 0..16 {
                    let v = if left { 0.2 } else { 0.8 } * 2.0 * chance();
                    d.soft += Vec3::splat(v);
                    d.squared += v * v;
                }
                d
            })
            .collect();
        let out = clean(&dots, w, n);
        // Chance alone leaves 14 % of grain in each dot.
        let mut grain = 0.0;
        for (i, c) in out.iter().enumerate() {
            let want = if i % w < w / 2 { 0.2 } else { 0.8 };
            let off = c.x / want - 1.0;
            assert!(off.abs() < 0.2, "{i}: {} for {want}", c.x);
            grain += off * off / out.len() as f32;
        }
        assert!(grain.sqrt() < 0.05, "{}", grain.sqrt());
    }

    #[test]
    fn hair_is_shared_along_and_not_across() {
        // Upright hairs, every other one dark.
        let (w, h) = (20, 40);
        let dots: Vec<Dot> = (0..w * h)
            .map(|i| {
                let light = if i % 2 == 0 { 0.8 } else { 0.1 } * if (i / w) % 2 == 0 { 1.2 } else { 0.8 };
                Dot { hair: Vec3::splat(light), hairs: 1.0, along: -Vec2::X, ..Dot::default() }
            })
            .collect();
        let out = clean(&dots, w, 1.0);
        for y in 10..30 {
            let (a, b) = (out[y * w + 10].x, out[y * w + 11].x);
            assert!((a - 0.8).abs() < 0.06 && (b - 0.1).abs() < 0.01, "{a} {b}");
        }
    }
}
