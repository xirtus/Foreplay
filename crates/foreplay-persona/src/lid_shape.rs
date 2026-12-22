// SPDX-License-Identifier: MPL-2.0
//! The eye opening's outline: an even almond, set directly on the lid margins.
//!
//! Head shapes and sliders move the skin around the eye, but the opening's
//! outline is what makes a gaze calm or odd, so it is drawn as a curve of its
//! own: the upper lid rises to a soft peak over the iris, the lower one is a
//! single shallow bow, and the skin above and below follows.

use bevy_math::Vec3;

use crate::face_space::EyeOpening;

/// How the eye opening is shaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EyeShape {
    /// An even almond with a visible upper lid.
    #[default]
    Almond,
    /// A flatter, narrower opening with a level gaze: the usual one for men.
    Level,
    /// As the head shape and sliders leave it: rounder, with a dipping lower
    /// lid (the earlier look, kept for the sets made with it).
    Round,
}

impl EyeShape {
    /// `almond`, `level` or `round`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "almond" => Some(Self::Almond),
            "level" => Some(Self::Level),
            "round" => Some(Self::Round),
            _ => None,
        }
    }
}

/// Lid height over the line between the corners, as a share of the opening's
/// width, at even steps from the inner corner to the outer one.
struct Outline {
    upper: [f32; 11],
    lower: [f32; 11],
    /// Rise of the outer corner over the inner one, radians.
    tilt: f32,
    /// How far the inner corner dips toward the nose, as a share of the width.
    dip: f32,
}
/// Where along the opening the inner corner's dip ends.
const DIP_END: f32 = 0.24;
const ALMOND: Outline = Outline {
    upper: [
        0.0, 0.104, 0.176, 0.220, 0.237, 0.240, 0.236, 0.218, 0.180, 0.110, 0.0,
    ],
    lower: [
        0.0, 0.016, 0.050, 0.088, 0.113, 0.126, 0.130, 0.122, 0.099, 0.057, 0.0,
    ],
    tilt: 0.08,
    dip: 0.034,
};
const LEVEL: Outline = Outline {
    upper: [
        0.0, 0.085, 0.150, 0.183, 0.196, 0.197, 0.188, 0.160, 0.115, 0.060, 0.0,
    ],
    lower: [
        0.0, 0.018, 0.038, 0.060, 0.076, 0.085, 0.087, 0.080, 0.062, 0.034, 0.0,
    ],
    tilt: 0.065,
    dip: 0.018,
};
/// How far the skin follows above and below, as a share of the width.
const FOLLOW: [f32; 2] = [0.42, 0.36];

fn curve(table: &[f32; 11], u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0) * 10.0;
    let i = (x as usize).min(9);
    let f = x - i as f32;
    // Catmull-Rom, so the lid has no corners between the steps.
    let at = |k: i32| {
        if k < 0 {
            -table[1]
        } else if k > 10 {
            -table[9]
        } else {
            table[k as usize]
        }
    };
    let i = i as i32;
    let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
    b + 0.5 * f * (c - a + f * (2.0 * a - 5.0 * b + 4.0 * c - d + f * (3.0 * (b - c) + d - a)))
}

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Offsets that give both eyes the opening of `shape`, for `positions` in any unit
/// with +y up and +z forward. `closed` is how far the lids are shut (0 .. 1).
#[must_use]
pub fn almond_offsets(
    shape: EyeShape,
    eyes: &[EyeOpening; 2],
    positions: &[Vec3],
    closed: f32,
) -> Vec<(usize, Vec3)> {
    let amount = 1.0 - smooth01((closed - 0.3) / 0.4);
    let mut out = Vec::new();
    let form = match shape {
        EyeShape::Almond => &ALMOND,
        EyeShape::Level => &LEVEL,
        EyeShape::Round => return out,
    };
    if amount <= 0.0 {
        return out;
    }
    for eye in eyes {
        let at = |i: &u32| positions[*i as usize];
        let ends = |a: Option<&u32>, b: Option<&u32>| match (a, b) {
            (Some(a), Some(b)) => (at(a) + at(b)) * 0.5,
            _ => Vec3::ZERO,
        };
        let inner = ends(eye.upper.first(), eye.lower.first());
        let outer = ends(eye.upper.last(), eye.lower.last());
        let width = (outer.x - inner.x) * eye.side;
        if width <= 0.0 {
            continue;
        }
        let along = |p: Vec3| (p.x - inner.x) * eye.side / width;
        // Heights of a margin now, over even steps along the opening.
        let heights = |ids: &[u32]| {
            let mut m: Vec<(f32, f32)> = ids.iter().map(|i| (along(at(i)), at(i).y)).collect();
            m.sort_by(|a, b| a.0.total_cmp(&b.0));
            move |u: f32| {
                let k = m.partition_point(|q| q.0 < u);
                if k == 0 {
                    return m[0].1;
                }
                if k == m.len() {
                    return m[k - 1].1;
                }
                let (a, b) = (m[k - 1], m[k]);
                a.1 + (b.1 - a.1) * (u - a.0) / (b.0 - a.0).max(1e-9)
            }
        };
        let (upper, lower) = (heights(&eye.upper), heights(&eye.lower));
        // People keep part of their own openness and slant.
        let open = (upper(0.5) - lower(0.5)) / ((form.upper[5] + form.lower[5]) * width) / (1.0 - 0.9 * closed).max(0.2);
        let open = 1.0 + 0.3 * (open.clamp(0.7, 1.3) - 1.0);
        let slant = ((outer.y - inner.y) / width).atan();
        let slant = (form.tilt + 0.35 * (slant - form.tilt).clamp(-0.2, 0.2)).tan();
        let middle = 0.5 * (inner.y + outer.y);
        let shut = 1.0 - 1.1 * (closed - 0.2).max(0.0);
        let target = |u: f32| {
            let base = middle + (u.clamp(0.0, 1.0) - 0.5) * width * slant
                - form.dip * width * (1.0 - smooth01(u / DIP_END));
            (
                base + width * open * shut * curve(&form.upper, u),
                base - width * open * curve(&form.lower, u),
            )
        };
        // Lids slide over the eyeball, so height changes depth too.
        let radius = 0.42 * width;
        let bulge = |x: f32, y: f32| {
            let r2 = radius * radius - (x - 0.5).powi(2) * width * width * 0.5;
            (r2 - (y - middle).powi(2))
                .max(0.09 * radius * radius)
                .sqrt()
        };
        for (i, &p) in positions.iter().enumerate() {
            let u = along(p);
            if !(-0.5..=1.5).contains(&u)
                || (p.y - middle).abs() > 0.8 * width
                || p.z < inner.z.min(outer.z) - 0.7 * width
            {
                continue;
            }
            let side = 1.0 - smooth01((-u).max(u - 1.0) / 0.4);
            let v = u.clamp(0.0, 1.0);
            let (now_up, now_low) = (upper(v), lower(v));
            let (new_up, new_low) = target(v);
            let (move_up, move_low) = (new_up - now_up, new_low - now_low);
            let (dy, y0) = if p.y >= now_up {
                (
                    move_up * (1.0 - smooth01((p.y - now_up) / (FOLLOW[0] * width))),
                    now_up,
                )
            } else if p.y <= now_low {
                (
                    move_low * (1.0 - smooth01((now_low - p.y) / (FOLLOW[1] * width))),
                    now_low,
                )
            } else {
                let t = (p.y - now_low) / (now_up - now_low).max(1e-9);
                (move_low + (move_up - move_low) * t, p.y)
            };
            let dy = dy * side;
            let dz = (bulge(v, y0 + dy) - bulge(v, y0)) * side;
            if dy != 0.0 {
                out.push((i, Vec3::new(0.0, dy, dz) * amount));
            }
        }
    }
    out
}

/// Evens out the skin around both lids, where the scans fold and crinkle, and
/// draws one clean crease over each upper lid.
pub fn smooth_lids(eyes: &[EyeOpening; 2], faces: &[[u32; 3]], positions: &mut [Vec3]) {
    /// Crease over the lid margin, as a share of the opening's width.
    const CREASE: f32 = 0.105;
    let mut weight = std::collections::HashMap::new();
    let mut lids: Vec<(usize, f32, f32, f32)> = Vec::new();
    for eye in eyes {
        let line = |ids: &[u32]| {
            let mut line: Vec<Vec3> = ids.iter().map(|&i| positions[i as usize]).collect();
            line.sort_by(|a, b| (a.x * eye.side).total_cmp(&(b.x * eye.side)));
            line
        };
        let (upper, lower) = (line(&eye.upper), line(&eye.lower));
        let (Some(&a), Some(&b)) = (lower.first(), lower.last()) else {
            continue;
        };
        if upper.len() < 2 {
            continue;
        }
        let width = (b.x - a.x) * eye.side;
        let height = |line: &[Vec3], x: f32| {
            let k = line
                .partition_point(|q| q.x * eye.side < x * eye.side)
                .clamp(1, line.len() - 1);
            let (p, q) = (line[k - 1], line[k]);
            p.y + (q.y - p.y) * ((x - p.x) / (q.x - p.x)).clamp(0.0, 1.0)
        };
        for (i, &p) in positions.iter().enumerate() {
            let u = (p.x - a.x) * eye.side / width;
            if !(-0.26..=1.35).contains(&u) || p.z < a.z.min(b.z) - 0.2 * width {
                continue;
            }
            let along = smooth01((u + 0.15) / 0.25) * smooth01((1.35 - u) / 0.25);
            let below = (height(&lower, p.x) - p.y) / width;
            let above = (p.y - height(&upper, p.x)) / width;
            let w = smooth01((below - 0.015) / 0.07) * smooth01((0.55 - below) / 0.2)
                + smooth01((above - 0.02) / 0.06) * smooth01((0.42 - above) / 0.2);
            if w > 0.0 {
                weight.insert(i as u32, w * along);
            }
            // The scans pinch a line into the skin past the inner corner.
            let past = smooth01((0.0 - u) / 0.03) * smooth01((0.16 - (p.y - a.y).abs() / width) / 0.1);
            if past > 0.0 {
                let w = weight.entry(i as u32).or_insert(0.0);
                *w = w.max(past * smooth01((u + 0.26) / 0.1));
            }
            if above > 0.0 && above < 0.4 {
                lids.push((i, u, above, width));
            }
        }
    }
    let mut near: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    for f in faces {
        for k in 0..3 {
            if weight.contains_key(&f[k]) {
                near.entry(f[k])
                    .or_default()
                    .extend([f[(k + 1) % 3], f[(k + 2) % 3]]);
            }
        }
    }
    for _ in 0..22 {
        let next: Vec<(u32, Vec3)> = near
            .iter()
            .map(|(&i, n)| {
                let mean = n.iter().map(|&j| positions[j as usize]).sum::<Vec3>() / n.len() as f32;
                let p = positions[i as usize];
                (i, p + (mean - p) * 0.6 * weight[&i])
            })
            .collect();
        for (i, p) in next {
            positions[i as usize] = p;
        }
    }
    for (i, u, above, width) in lids {
        // The crease meets the lid at the inner corner and runs on past the outer.
        let at = CREASE * (0.45 + 0.55 * smooth01(u / 0.4));
        let run = smooth01((u - 0.02) / 0.2) * smooth01((1.12 - u) / 0.25);
        let groove = (-((above - at) / 0.028).powi(2)).exp();
        let fold = (-((above - at - 0.06) / 0.045).powi(2)).exp();
        positions[i].z += width * run * (0.012 * fold - 0.022 * groove);
        positions[i].y -= width * run * 0.012 * fold;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lower_lid_is_one_shallow_bow() {
        // One lowest point, and no bend sharper than the bow itself.
        let h: Vec<f32> = (0..=100).map(|i| curve(&ALMOND.lower, i as f32 / 100.0)).collect();
        let turns = h
            .windows(3)
            .filter(|w| (w[1] - w[0]) * (w[2] - w[1]) < 0.0)
            .count();
        assert_eq!(turns, 1);
        assert!(h.iter().all(|&v| v < 0.15));
    }
}
