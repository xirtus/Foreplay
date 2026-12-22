// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona's own shape layers on top of the learned shape space.
//!
//! The scan-learned space ([`PersonaShapeSpace`]) covers ordinary bodies
//! well, but scans hold few very large busts and almost no age posture.
//! These layers add what the data cannot:
//!
//! - **Breast volume** ([`PersonaShapeSpace::add_breast_volume`]): grows each
//!   breast as a smooth soft-tissue mass around the most forward point of the
//!   chest, solved to the requested volume per breast (up to gigantomastia),
//!   with gravity sag that rises with size and age.
//! - **Age** ([`apply_age_posture`]): thoracic kyphosis with forward head
//!   posture, glute and belly descent, from 35 to 90 years. Ages are clamped
//!   to 18 and up: Persona makes adult bodies only.
//!
//! [`BodyRecipe`] ties them together with the tape fit.

#![forbid(unsafe_code)]

use crate::shape_space::{PersonaShapeSpace, ShapeTargets, REGION_TORSO};
use bevy_math::Vec3;

/// Youngest age Persona builds. Adult bodies only.
pub const MIN_AGE_YEARS: f32 = 18.0;

/// Everything needed to make one body.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyRecipe {
    /// Tape and mass targets for the learned space.
    pub targets: ShapeTargets,
    /// Age in years (clamped to [`MIN_AGE_YEARS`]..=95).
    pub age_years: f32,
    /// Breast volume to add on each side, litres (about 0.15 per cup size;
    /// 1.5 and up is gigantomastia). Size is set by volume, not tape, because
    /// heavy breasts hang below the chest line where a tape cannot follow.
    pub breast_add_l: f32,
    /// Extra breast ptosis 0..1 on top of what size and age give.
    pub breast_sag: f32,
    /// Pull toward the population mean (0.8 typical, 0.25 for extremes).
    pub regularize: f32,
}

impl BodyRecipe {
    /// Classical statue ideal, male: the proportions of Greek and Renaissance
    /// marble heroes (tall, broad shoulders over a narrow waist, low body
    /// fat, defined but not bulky). About 183 cm, 82 kg, 10 % fat.
    #[must_use]
    pub fn statuesque_male() -> Self {
        let mut t = ShapeTargets::new(183.0, 86.0, 0.97);
        t.body_fat = 0.10;
        t.chest_cm = Some(114.0);
        t.waist_cm = Some(80.0);
        t.hips_cm = Some(97.0);
        t.upper_arm_cm = Some(37.0);
        t.thigh_cm = Some(58.0);
        Self { regularize: 0.3, ..Self::new(t, 27.0) }
    }

    /// Classical statue ideal, female: graceful, soft-athletic marble goddess
    /// (long legs, small high bust, clear waist, full hips). About 172 cm,
    /// 61 kg, 22 % fat.
    #[must_use]
    pub fn statuesque_female() -> Self {
        let mut t = ShapeTargets::new(172.0, 61.0, 0.03);
        t.body_fat = 0.22;
        t.chest_cm = Some(90.0);
        t.underbust_cm = Some(74.0);
        t.waist_cm = Some(67.0);
        t.hips_cm = Some(97.0);
        t.thigh_cm = Some(55.0);
        Self { breast_add_l: 0.15, breast_sag: 0.1, regularize: 0.45, ..Self::new(t, 26.0) }
    }

    /// Statuesque athletic female (the "Amazon" of classical sculpture):
    /// taller and stronger, still lean. About 178 cm, 68 kg, 18 % fat.
    #[must_use]
    pub fn statuesque_athletic_female() -> Self {
        let mut t = ShapeTargets::new(178.0, 68.0, 0.04);
        t.body_fat = 0.18;
        t.chest_cm = Some(94.0);
        t.waist_cm = Some(69.0);
        t.hips_cm = Some(99.0);
        t.upper_arm_cm = Some(29.0);
        t.thigh_cm = Some(58.0);
        Self { breast_add_l: 0.12, breast_sag: 0.1, regularize: 0.4, ..Self::new(t, 27.0) }
    }

    /// A recipe with typical regularisation and no layers.
    #[must_use]
    pub fn new(targets: ShapeTargets, age_years: f32) -> Self {
        Self { targets, age_years, breast_add_l: 0.0, breast_sag: 0.0, regularize: 0.8 }
    }
}

fn smooth01(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Age weight: 0 up to 35 years, 1 at 80 and beyond.
#[must_use]
pub fn age_weight(age_years: f32) -> f32 {
    smooth01((age_years.max(MIN_AGE_YEARS) - 35.0) / 45.0)
}

fn adjacency(n: usize, faces: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut adj = vec![Vec::new(); n];
    for f in faces {
        for (a, b) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            if !adj[a as usize].contains(&b) {
                adj[a as usize].push(b);
            }
            if !adj[b as usize].contains(&a) {
                adj[b as usize].push(a);
            }
        }
    }
    adj
}

fn smooth_field(field: &mut [Vec3], adj: &[Vec<u32>], passes: usize) {
    for _ in 0..passes {
        let prev = field.to_vec();
        for (i, out) in field.iter_mut().enumerate() {
            if adj[i].is_empty() {
                continue;
            }
            let avg = adj[i].iter().map(|&j| prev[j as usize]).sum::<Vec3>() / adj[i].len() as f32;
            *out = prev[i] * 0.5 + avg * 0.5;
        }
    }
}

fn normals(v: &[Vec3], faces: &[[u32; 3]]) -> Vec<Vec3> {
    let mut n = vec![Vec3::ZERO; v.len()];
    for f in faces {
        let (a, b, c) = (v[f[0] as usize], v[f[1] as usize], v[f[2] as usize]);
        let fnrm = (b - a).cross(c - a);
        for &i in f {
            n[i as usize] += fnrm;
        }
    }
    n.into_iter().map(|x| x.normalize_or(Vec3::Z)).collect()
}

fn height_of(v: &[Vec3]) -> (f32, f32) {
    v.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p.y), hi.max(p.y)))
}

impl PersonaShapeSpace {
    /// Makes a body from a recipe: tape fit, height, breast layer, age.
    #[must_use]
    pub fn make_body(&self, recipe: &BodyRecipe) -> Vec<Vec3> {
        let c = self.fit_targets(&recipe.targets, self.components.len(), recipe.regularize);
        let mut v = self.evaluate(&c, recipe.targets.height_cm * 0.01);
        let age_w = age_weight(recipe.age_years);
        if recipe.breast_add_l > 0.0 {
            let sag = (recipe.breast_sag + 0.5 * age_w).clamp(0.0, 1.0);
            self.add_breast_volume(&mut v, recipe.breast_add_l, sag);
        }
        // Lean bodies get a smooth, firm lower belly. The scan space puts a
        // lumpy pouch there when it is pushed to slim waists with full hips.
        let tone = smooth01((0.26 - recipe.targets.body_fat) / 0.12);
        if tone > 0.0 {
            self.smooth_lower_belly(&mut v, tone, 1.0 - recipe.targets.sex_spectrum);
        }
        apply_age_posture(self, &mut v, recipe.age_years);
        v
    }

    /// Smooths the front of the lower belly (navel to pubis), draws a proud
    /// belly back behind the underbust line and lifts a sunken mons pubis
    /// (`mons_lift` 0..1, use 1 for female builds). `strength` 0..1.
    pub fn smooth_lower_belly(&self, v: &mut [Vec3], strength: f32, mons_lift: f32) {
        let strength = strength.clamp(0.0, 1.0);
        if strength <= 0.0 {
            return;
        }
        let (y0, y1) = height_of(v);
        let h = y1 - y0;
        let k = h / 1.727;
        let nrm = normals(v, &self.faces);
        let band = |yt: f32| smooth01((yt - 0.46) / 0.025) * smooth01((0.625 - yt) / 0.03);
        let w: Vec<f32> = v
            .iter()
            .zip(&self.regions)
            .zip(&nrm)
            .map(|((p, &r), n)| {
                if r != REGION_TORSO {
                    return 0.0;
                }
                let side = smooth01((0.12 * k - p.x.abs()) / (0.03 * k));
                let front = smooth01((n.z - 0.1) / 0.35);
                band((p.y - y0) / h) * side * front * strength
            })
            .collect();
        if w.iter().all(|&x| x <= 0.0) {
            return;
        }
        self.shape_belly_profile(v, strength, mons_lift);
        let adj = adjacency(v.len(), &self.faces);
        // Taubin smoothing (no shrink), scaled by the weight.
        for it in 0..60 {
            let f = if it % 2 == 0 { 0.5 } else { -0.53 };
            let prev: Vec<Vec3> = v.to_vec();
            for (i, p) in v.iter_mut().enumerate() {
                if w[i] <= 0.0 || adj[i].is_empty() {
                    continue;
                }
                let avg = adj[i].iter().map(|&j| prev[j as usize]).sum::<Vec3>() / adj[i].len() as f32;
                *p += (avg - prev[i]) * (f * w[i]);
            }
        }
    }

    /// Adds `add_l` litres to each breast. `sag` 0..1 adds ptosis; larger
    /// breasts sag more on their own. Positions are metres, feet at y = 0.
    pub fn add_breast_volume(&self, v: &mut [Vec3], add_l: f32, sag: f32) {
        if add_l <= 0.0 {
            return;
        }
        let start = self.measure(v).volume_l;
        let goal = start + 2.0 * add_l;
        let (y0, y1) = height_of(v);
        let h = y1 - y0;
        let k = h / 1.727;
        let nrm = normals(v, &self.faces);
        // Most forward chest point on each side = breast apex.
        let mut apex = [None::<Vec3>; 2];
        for ((p, &r), n) in v.iter().zip(&self.regions).zip(&nrm) {
            let yt = (p.y - y0) / h;
            if r != REGION_TORSO || !(0.66..=0.78).contains(&yt) || n.z < 0.3 {
                continue;
            }
            let ax = p.x.abs() / k;
            if !(0.035..=0.15).contains(&ax) {
                continue;
            }
            let side = usize::from(p.x > 0.0);
            if apex[side].is_none_or(|a| p.z > a.z) {
                apex[side] = Some(*p);
            }
        }
        let (Some(al), Some(ar)) = (apex[0], apex[1]) else { return };
        let base: Vec<Vec3> = v.to_vec();
        let adj = adjacency(v.len(), &self.faces);
        let apply = |amount: f32, out: &mut [Vec3]| {
            // Footprint on the chest wall grows with volume (roughly as the cube root).
            let r = 0.080 * k * (1.0 + amount / (0.10 * k)).powf(0.40);
            let size = (amount / (0.12 * k)).min(1.5);
            let droop = 0.55 * size + sag;
            let mut disp = vec![Vec3::ZERO; base.len()];
            for (i, (p, &reg)) in base.iter().zip(&self.regions).enumerate() {
                if reg != REGION_TORSO || nrm[i].z < -0.05 {
                    continue;
                }
                let c = if p.x > 0.0 { ar } else { al };
                // Grow radially from a point inside the chest so the mound
                // stays round (a dome, not a shelf), slightly outward.
                let center = c - Vec3::Z * (0.055 * k) + Vec3::new(c.x.signum() * 0.012 * k, 0.0, 0.0);
                let d = *p - c;
                if p.z < center.z - 0.02 * k {
                    continue;
                }
                // Footprint: an ellipse on the chest, reaching further down than up.
                let ry = if d.y > 0.0 { r * 0.95 } else { r * (1.10 + 0.45 * (droop * 0.8).min(1.0)) };
                let q2 = (d.x / (r * 1.05)).powi(2) + (d.y / ry).powi(2);
                if q2 >= 1.0 {
                    continue;
                }
                let w = (1.0 - q2).powi(2) * (3.0 - 2.0 * (1.0 - q2)).clamp(0.0, 1.0) * (1.0 - q2).sqrt();
                let dir = (*p - center).normalize_or(Vec3::Z);
                // Lower pole fills first under gravity.
                let lowerness = smooth01(0.5 - d.y / ry);
                let lower = 1.0 + 0.5 * lowerness * (size + sag).min(1.0);
                // Teardrop: the upper pole slopes, the lower pole is full and
                // carries the weight down; the skin above stretches rather than lifts.
                let slope = 1.0 - 0.45 * (1.0 - lowerness) * (droop * 0.8).min(1.0);
                let fall = droop * (0.45 + 0.55 * lowerness);
                disp[i] = dir * (amount * w * lower * slope) - Vec3::Y * (amount * w * fall);
            }
            smooth_field(&mut disp, &adj, 10);
            for ((o, b), d) in out.iter_mut().zip(&base).zip(&disp) {
                *o = *b + *d;
            }
        };
        // Bisection on the forward amount until the tape reads the target.
        let (mut lo, mut hi) = (0.0_f32, 0.30 * k);
        for _ in 0..22 {
            let mid = 0.5 * (lo + hi);
            apply(mid, v);
            if self.measure(v).volume_l < goal {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        apply(0.5 * (lo + hi), v);
    }
    /// Gives the lower torso a lean profile: just behind the underbust at the
    /// navel, a soft slope to the mons, the mons level with the thigh fronts.
    /// Works per height row from the centreline and fades out to the sides.
    fn shape_belly_profile(&self, v: &mut [Vec3], strength: f32, mons_lift: f32) {
        let (y0, y1) = height_of(v);
        let h = y1 - y0;
        let k = h / 1.727;
        const LO: f32 = 0.47;
        const HI: f32 = 0.70;
        const N: usize = 46;
        let row = |yt: f32| ((yt - LO) / (HI - LO) * N as f32).floor();
        let mut centre = [f32::NAN; N];
        let mut thigh = f32::NAN;
        for p in v.iter() {
            let yt = (p.y - y0) / h;
            let r = row(yt);
            if r < 0.0 || r >= N as f32 {
                continue;
            }
            if p.x.abs() < 0.025 * k {
                let c = &mut centre[r as usize];
                if c.is_nan() || p.z > *c {
                    *c = p.z;
                }
            }
            if (0.495..0.515).contains(&yt) && (0.06 * k..0.10 * k).contains(&p.x.abs()) && (thigh.is_nan() || p.z > thigh) {
                thigh = p.z;
            }
        }
        // Fill gaps, then smooth the row profile.
        let known: Vec<(usize, f32)> = centre.iter().enumerate().filter(|(_, z)| !z.is_nan()).map(|(i, &z)| (i, z)).collect();
        if known.len() < 4 || thigh.is_nan() {
            return;
        }
        for (i, c) in centre.iter_mut().enumerate() {
            if c.is_nan() {
                let after = known.iter().position(|&(j, _)| j > i).unwrap_or(known.len() - 1);
                let before = after.saturating_sub(1);
                let (ja, za) = known[before];
                let (jb, zb) = known[after];
                *c = if jb == ja { za } else { za + (zb - za) * (i as f32 - ja as f32) / (jb as f32 - ja as f32) };
            }
        }
        let at = |yt: f32, prof: &[f32; N]| {
            let f = ((yt - LO) / (HI - LO) * N as f32 - 0.5).clamp(0.0, (N - 1) as f32);
            let i = (f.floor() as usize).min(N - 2);
            prof[i] + (prof[i + 1] - prof[i]) * (f - i as f32)
        };
        let under = at(0.685, &centre);
        let mons_now = at(0.505, &centre);
        let mons = mons_now + (thigh - 0.01 * k - mons_now).max(0.0) * mons_lift.clamp(0.0, 1.0);
        // Lean target profile through (0.685, under), (0.60, under - 1 cm),
        // (0.545, between), (0.505, mons): monotone Hermite through the keys.
        let keys = [(0.505, mons), (0.545, 0.45 * mons + 0.55 * (under - 0.02 * k)), (0.60, under - 0.01 * k), (0.685, under)];
        let target = |yt: f32| {
            let yt = yt.clamp(keys[0].0, keys[3].0);
            let i = (0..3).find(|&i| yt <= keys[i + 1].0).unwrap_or(2);
            let (ya, za) = keys[i];
            let (yb, zb) = keys[i + 1];
            let t = (yt - ya) / (yb - ya);
            za + (zb - za) * smooth01(t)
        };
        let mut delta = [0.0_f32; N];
        for (i, d) in delta.iter_mut().enumerate() {
            let yt = LO + (i as f32 + 0.5) / N as f32 * (HI - LO);
            let mut dz = target(yt) - centre[i];
            if yt > 0.53 {
                dz = dz.min(0.0); // above the mons, only draw back
            }
            *d = dz * smooth01((yt - 0.48) / 0.02) * smooth01((0.685 - yt) / 0.03);
        }
        let nrm = normals(v, &self.faces);
        let mut disp = vec![Vec3::ZERO; v.len()];
        for (i, p) in v.iter().enumerate() {
            if self.regions[i] != REGION_TORSO || nrm[i].z < 0.05 {
                continue;
            }
            let yt = (p.y - y0) / h;
            if !(LO..HI).contains(&yt) {
                continue;
            }
            let side = (-(p.x / (0.075 * k)).powi(2)).exp();
            let front = smooth01((nrm[i].z - 0.05) / 0.4);
            disp[i] = Vec3::Z * (at(yt, &delta) * side * front * strength);
        }
        let adj = adjacency(v.len(), &self.faces);
        smooth_field(&mut disp, &adj, 12);
        for (p, d) in v.iter_mut().zip(&disp) {
            *p += *d;
        }
    }
}

/// Bends the body for age: thoracic kyphosis with the head kept level
/// (forward head posture), glutes and lower belly descend. No change up to 35.
pub fn apply_age_posture(space: &PersonaShapeSpace, v: &mut [Vec3], age_years: f32) {
    let t = age_weight(age_years);
    if t <= 0.0 {
        return;
    }
    let (y0, y1) = height_of(v);
    let h = y1 - y0;
    let nrm = normals(v, &space.faces);
    // Soft tissue descends first, on the upright body.
    for (p, n) in v.iter_mut().zip(&nrm) {
        let yt = (p.y - y0) / h;
        let glute = smooth01(1.0 - ((yt - 0.47) / 0.07).abs()) * smooth01(-n.z * 2.0);
        let belly = smooth01(1.0 - ((yt - 0.56) / 0.05).abs()) * smooth01(n.z * 2.0);
        p.y -= h * t * (0.010 * glute + 0.006 * belly);
        p.z += h * t * 0.008 * belly;
    }
    // Kyphosis: rotate everything above the mid back forward about a pivot on
    // the spine, ramping in over the thorax; the neck counter-rotates so the
    // eyes stay level and the head juts forward.
    let theta = 0.24 * t;
    let yp = y0 + 0.66 * h;
    let zp = v
        .iter()
        .zip(&space.regions)
        .filter(|(p, r)| **r == REGION_TORSO && (p.y - yp).abs() < 0.02 * h)
        .map(|(p, _)| p.z)
        .fold(f32::MAX, f32::min);
    let zp = if zp == f32::MAX { 0.0 } else { zp };
    let yn = y0 + 0.86 * h;
    let rot = |p: Vec3, piv_y: f32, piv_z: f32, a: f32| {
        let (s, c) = a.sin_cos();
        let (dy, dz) = (p.y - piv_y, p.z - piv_z);
        Vec3::new(p.x, piv_y + dy * c - dz * s, piv_z + dy * s + dz * c)
    };
    let neck_pivot = rot(Vec3::new(0.0, yn, zp + 0.06 * h), yp, zp, theta);
    for p in v.iter_mut() {
        let ramp = smooth01((p.y - yp) / (0.16 * h));
        if ramp <= 0.0 {
            continue;
        }
        let head = smooth01((p.y - yn) / (0.04 * h));
        let mut q = rot(*p, yp, zp, theta * ramp);
        if head > 0.0 {
            q = rot(q, neck_pivot.y, neck_pivot.z, -0.85 * theta * head);
        }
        *p = q;
    }
    // Feet back on the floor.
    let (lo, _) = height_of(v);
    for p in v.iter_mut() {
        p.y -= lo;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ages_below_adult_are_clamped() {
        assert_eq!(age_weight(5.0), age_weight(MIN_AGE_YEARS));
        assert_eq!(age_weight(18.0), 0.0);
        assert!(age_weight(60.0) > 0.3 && age_weight(90.0) == 1.0);
    }

    #[test]
    fn density_follows_body_fat() {
        let mut t = ShapeTargets::new(170.0, 70.0, 0.0);
        t.body_fat = 0.05;
        let lean = t.density();
        t.body_fat = 0.50;
        let fat = t.density();
        assert!(lean > 1.08 && fat < 0.99, "{lean} {fat}");
    }

    fn real_space() -> Option<PersonaShapeSpace> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/persona/mhr_lod1_body20.pssp");
        let bytes = std::fs::read(path).ok()?;
        PersonaShapeSpace::from_bytes(&bytes).ok()
    }

    /// Runs when the shape-space file exists (scripts/persona/fetch_mhr.sh).
    #[test]
    fn breast_layer_reaches_large_busts_and_age_bends_forward() {
        let Some(space) = real_space() else {
            eprintln!("skipping: no shape-space file");
            return;
        };
        let mut t = ShapeTargets::new(168.0, 72.0, 0.05);
        t.underbust_cm = Some(78.0);
        t.waist_cm = Some(74.0);
        t.hips_cm = Some(102.0);
        let plain = space.measure(&space.make_body(&BodyRecipe::new(t, 30.0)));
        let mut r = BodyRecipe::new(t, 30.0);
        r.breast_add_l = 1.2;
        let m = space.measure(&space.make_body(&r));
        assert!((m.volume_l - plain.volume_l - 2.4).abs() < 0.1, "{m:?} vs {plain:?}");
        assert!(m.chest_cm > plain.chest_cm + 5.0, "{m:?} vs {plain:?}");
        // Old posture: the head moves forward of the young body's head.
        let young = space.make_body(&BodyRecipe::new(t, 25.0));
        let old = space.make_body(&BodyRecipe::new(t, 85.0));
        let top_z = |v: &[Vec3]| {
            let (_, hi) = height_of(v);
            let near: Vec<&Vec3> = v.iter().filter(|p| p.y > hi - 0.12).collect();
            near.iter().map(|p| p.z).sum::<f32>() / near.len() as f32
        };
        assert!(top_z(&old) > top_z(&young) + 0.03);
        let (_, h_old) = height_of(&old);
        assert!(h_old < 1.68 && h_old > 1.60, "{h_old}");
    }
}
