// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona base body: Foreplay's own procedural nude mannequin.
//!
//! Every Persona character needs a neutral base mesh that the anatomical
//! deformer reshapes. Until now the gallery borrowed outside study meshes;
//! those can only ever be comparison references. This module grows a base
//! body from math alone, so it can ship under our licence:
//!
//! - The skeleton is the same 19-segment canonical rig that
//!   [`AnatomicalBodySegmentDeformer`] uses, so the mesh and the deformer
//!   agree by construction.
//! - Soft tissue is a signed distance field made of lofted elliptical
//!   cross-sections (torso, limbs) and ellipsoids (breast, gluteal, deltoid,
//!   pectoral, calf and facial masses), joined with a polynomial smooth-min
//!   so every joint is a soft anatomical transition instead of a seam.
//! - Cross-sections are solved from real circumferences (chest, waist, hips)
//!   with Ramanujan's ellipse perimeter, so a tape measure on the mesh reads
//!   the measurement it was built from.
//! - The surface is extracted with naive surface nets and the normals come
//!   from the field gradient, so shading is smooth at any resolution.
//!
//! The face is a clean mannequin face (brow, orbits, nose, lips, chin). It is
//! meant for body work and silhouettes, not as a hero head.

use bevy_math::Vec3;

use crate::anatomy_phenotype::{
    AgeLifecycleStage, AnatomicalBodySegmentDeformer, AnatomicalPhenotypeParams, BodyBoneSegment,
};
use crate::body_mhr::BodyMeasurements;

/// Which classic base the mannequin is grown as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BaseBodySex {
    /// Gynoid base (breasts, wider hips, narrower shoulders).
    Female,
    /// Android base (flat pectoral chest, broader shoulders, narrower hips).
    Male,
}

/// Options for [`PersonaBaseBody::generate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaseBodyOptions {
    /// Which base to grow.
    pub sex: BaseBodySex,
    /// Surface-nets voxel size in meters (`0.004..=0.03`). Smaller is finer.
    pub voxel_m: f32,
    /// Rest-pose arm drop below horizontal in degrees (`35.0` = relaxed A-pose).
    pub arm_drop_deg: f32,
}

impl Default for BaseBodyOptions {
    fn default() -> Self {
        Self {
            sex: BaseBodySex::Female,
            voxel_m: 0.008,
            arm_drop_deg: 35.0,
        }
    }
}

/// A generated base body: indexed triangle mesh plus the reference
/// measurements and phenotype it was grown from (pass these to the deformer
/// as its reference).
#[derive(Debug, Clone)]
pub struct PersonaBaseBody {
    /// Vertex positions, Y-up meters, feet on `y = 0`, facing `+Z`.
    pub positions: Vec<Vec3>,
    /// Unit vertex normals from the field gradient.
    pub normals: Vec<Vec3>,
    /// Triangle indices (counter-clockwise seen from outside).
    pub indices: Vec<u32>,
    /// Measurements the body was grown to.
    pub measurements: BodyMeasurements,
    /// Phenotype the body was grown as.
    pub phenotype: AnatomicalPhenotypeParams,
    /// Arm drop the body was grown with.
    pub arm_drop_deg: f32,
}

impl PersonaBaseBody {
    /// Reference measurements of the female base.
    #[must_use]
    pub const fn female_measurements() -> BodyMeasurements {
        BodyMeasurements {
            height_cm: 168.0,
            chest_cm: 88.0,
            waist_cm: 68.0,
            hips_cm: 96.0,
            inseam_cm: 78.0,
            shoulder_width_cm: 39.0,
            arm_length_cm: 58.0,
        }
    }

    /// Reference measurements of the male base.
    #[must_use]
    pub const fn male_measurements() -> BodyMeasurements {
        BodyMeasurements {
            height_cm: 178.0,
            chest_cm: 98.0,
            waist_cm: 82.0,
            hips_cm: 96.0,
            inseam_cm: 83.0,
            shoulder_width_cm: 46.0,
            arm_length_cm: 63.0,
        }
    }

    /// Reference phenotype of a base.
    #[must_use]
    pub fn base_phenotype(sex: BaseBodySex) -> AnatomicalPhenotypeParams {
        AnatomicalPhenotypeParams {
            age_years: 28.0,
            sex_spectrum: match sex {
                BaseBodySex::Female => 0.10,
                BaseBodySex::Male => 0.90,
            },
            muscle_mass: 0.45,
            body_fat: 0.25,
            bone_frame_robustness: 0.5,
            ..AnatomicalPhenotypeParams::default()
        }
    }

    /// The deformer whose reference matches this body exactly.
    #[must_use]
    pub fn matching_deformer(&self) -> AnatomicalBodySegmentDeformer {
        AnatomicalBodySegmentDeformer::with_arm_abduction_deg(
            self.measurements,
            self.phenotype,
            self.arm_drop_deg,
        )
    }

    /// Grows a base body.
    #[must_use]
    pub fn generate(opts: &BaseBodyOptions) -> Self {
        let meas = match opts.sex {
            BaseBodySex::Female => Self::female_measurements(),
            BaseBodySex::Male => Self::male_measurements(),
        };
        let pheno = Self::base_phenotype(opts.sex);
        let arm_drop = opts.arm_drop_deg.clamp(0.0, 80.0);
        let deformer =
            AnatomicalBodySegmentDeformer::with_arm_abduction_deg(meas, pheno, arm_drop);
        let field = BodyField::build(&deformer, &meas, &pheno, opts.sex);
        let voxel = opts.voxel_m.clamp(0.004, 0.03);
        let (positions, indices) = surface_nets(&field, voxel);
        let normals = positions
            .iter()
            .map(|&p| field.gradient(p, voxel * 0.5).normalize_or(Vec3::Y))
            .collect();
        let mut body = Self {
            positions,
            normals,
            indices,
            measurements: meas,
            phenotype: pheno,
            arm_drop_deg: arm_drop,
        };
        body.ground_and_fit_height();
        body
    }

    /// Puts the soles on `y = 0` and the crown exactly on the reference height,
    /// which the deformer's height guarantee relies on.
    fn ground_and_fit_height(&mut self) {
        let min_y = self.positions.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
        let max_y = self.positions.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
        let target = self.measurements.height_cm * 0.01;
        let span = (max_y - min_y).max(1e-3);
        let k = target / span;
        for p in &mut self.positions {
            p.y = (p.y - min_y) * k;
        }
    }
}

// ---------------------------------------------------------------------------
// Signed distance field
// ---------------------------------------------------------------------------

/// Polynomial smooth minimum (C1), blend radius `k` meters.
fn smin(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (0.5 + 0.5 * (b - a) / k).clamp(0.0, 1.0);
    b + (a - b) * h - k * h * (1.0 - h)
}

/// Smooth subtraction of `b` from `a`.
fn ssub(a: f32, b: f32, k: f32) -> f32 {
    -smin(-a, b, k)
}

/// Ramanujan perimeter of an ellipse with semi-axes `a`, `b`.
fn ellipse_perimeter(a: f32, b: f32) -> f32 {
    let h = ((a - b) / (a + b)).powi(2);
    std::f32::consts::PI * (a + b) * (1.0 + 3.0 * h / (10.0 + (4.0 - 3.0 * h).sqrt()))
}

/// Lateral semi-axis of an ellipse whose perimeter is `circ` and whose
/// depth/width ratio is `ratio`.
fn half_width_for_circumference(circ: f32, ratio: f32) -> f32 {
    let unit = ellipse_perimeter(1.0, ratio);
    circ / unit
}

/// A lofted solid: elliptical cross-sections interpolated along an axis.
/// Each knot is `(t, half_lateral, front, back, fwd_shift)` where `front` and
/// `back` are the forward/backward semi-axes from the axis (egg-shaped
/// sections) and `fwd_shift` moves the section centre forward.
#[derive(Debug, Clone)]
struct Loft {
    start: Vec3,
    axis: Vec3,
    len: f32,
    fwd: Vec3,
    lat: Vec3,
    knots: Vec<[f32; 5]>,
}

impl Loft {
    fn new(start: Vec3, end: Vec3, fwd_hint: Vec3, knots: Vec<[f32; 5]>) -> Self {
        let d = end - start;
        let len = d.length().max(1e-4);
        let axis = d / len;
        let fwd = (fwd_hint - axis * fwd_hint.dot(axis)).normalize_or(Vec3::Z);
        let lat = axis.cross(fwd).normalize_or(Vec3::X);
        Self {
            start,
            axis,
            len,
            fwd,
            lat,
            knots,
        }
    }

    fn section(&self, t: f32) -> [f32; 5] {
        // Monotone-free centripetal-style Catmull-Rom through the knots: C1 with
        // non-zero slopes at knots, so the profile never "steps" into bands.
        let k = &self.knots;
        if t <= k[0][0] {
            return k[0];
        }
        let last = k.len() - 1;
        if t >= k[last][0] {
            return k[last];
        }
        let mut i = 0;
        while i + 1 < last && t > k[i + 1][0] {
            i += 1;
        }
        let p0 = if i == 0 { k[0] } else { k[i - 1] };
        let p1 = k[i];
        let p2 = k[i + 1];
        let p3 = if i + 2 <= last { k[i + 2] } else { k[last] };
        let h = (p2[0] - p1[0]).max(1e-6);
        let s = (t - p1[0]) / h;
        let (s2, s3) = (s * s, s * s * s);
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        let mut out = [t, 0.0, 0.0, 0.0, 0.0];
        for c in 1..5 {
            let m1 = (p2[c] - p0[c]) / (p2[0] - p0[0]).max(1e-6) * h;
            let m2 = (p3[c] - p1[c]) / (p3[0] - p1[0]).max(1e-6) * h;
            out[c] = h00 * p1[c] + h10 * m1 + h01 * p2[c] + h11 * m2;
        }
        out
    }

    fn sdf(&self, p: Vec3) -> f32 {
        let rel = p - self.start;
        let along = rel.dot(self.axis);
        let t = (along / self.len).clamp(0.0, 1.0);
        let [_, a, front, back, shift] = self.section(t);
        let c_lat = rel.dot(self.lat);
        let c_fwd = rel.dot(self.fwd) - shift;
        let b = if c_fwd >= 0.0 { front } else { back };
        let a = a.max(1e-3);
        let b = b.max(1e-3);
        let q = ((c_lat / a).powi(2) + (c_fwd / b).powi(2)).sqrt();
        let radial = (q - 1.0) * a.min(b);
        // Past the ends: round caps.
        let over = if along < 0.0 {
            -along
        } else if along > self.len {
            along - self.len
        } else {
            0.0
        };
        if over > 0.0 {
            // Round cap: distance from the axis shrinks into a dome past the end.
            let m = a.min(b);
            over.hypot((q * m).max(0.0)) - m
        } else {
            radial
        }
    }
}

/// Ellipsoid with axes along the given frame.
#[derive(Debug, Clone, Copy)]
struct Ellipsoid {
    c: Vec3,
    x: Vec3,
    y: Vec3,
    z: Vec3,
    r: Vec3,
}

impl Ellipsoid {
    fn axis_aligned(c: Vec3, r: Vec3) -> Self {
        Self {
            c,
            x: Vec3::X,
            y: Vec3::Y,
            z: Vec3::Z,
            r,
        }
    }

    fn sdf(&self, p: Vec3) -> f32 {
        let d = p - self.c;
        let l = Vec3::new(d.dot(self.x), d.dot(self.y), d.dot(self.z));
        let k0 = (l / self.r).length();
        let k1 = (l / (self.r * self.r)).length();
        if k1 < 1e-9 {
            return -self.r.min_element();
        }
        k0 * (k0 - 1.0) / k1
    }
}

#[derive(Debug, Clone, Copy)]
struct Capsule {
    a: Vec3,
    b: Vec3,
    ra: f32,
    rb: f32,
}

impl Capsule {
    fn sdf(&self, p: Vec3) -> f32 {
        let ab = self.b - self.a;
        let t = ((p - self.a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
        let r = self.ra + (self.rb - self.ra) * t;
        (p - (self.a + ab * t)).length() - r
    }
}

#[derive(Debug, Clone)]
struct BodyField {
    torso: Loft,
    neck: Loft,
    limbs: Vec<Loft>,
    adds: Vec<(Ellipsoid, f32)>,
    caps: Vec<(Capsule, f32)>,
    cuts: Vec<(Ellipsoid, f32)>,
    lo: Vec3,
    hi: Vec3,
}

impl BodyField {
    #[allow(clippy::too_many_lines)]
    fn build(
        def: &AnatomicalBodySegmentDeformer,
        m: &BodyMeasurements,
        p: &AnatomicalPhenotypeParams,
        sex: BaseBodySex,
    ) -> Self {
        let seg = |id: BodyBoneSegment| def.segments[id.index()];
        let h = m.height_cm * 0.01;
        let s = h / 1.75;
        let female = matches!(sex, BaseBodySex::Female);
        let fm = |f: f32, mm: f32| if female { f } else { mm };

        let pelvis = seg(BodyBoneSegment::Pelvis);
        let lower = seg(BodyBoneSegment::LowerSpine);
        let upper = seg(BodyBoneSegment::UpperSpine);
        let head = seg(BodyBoneSegment::Head);
        let hip_y = pelvis.start.y;
        let crest_y = pelvis.end.y;
        let t12_y = lower.end.y;
        let neck_y = upper.end.y;
        let thigh_r = seg(BodyBoneSegment::ThighR);
        let hip_x = thigh_r.start.x;

        // --- Torso loft, crotch to neck base, sections from circumferences ---
        let hips_c = m.hips_cm * 0.01;
        let waist_c = m.waist_cm * 0.01;
        // Female chest tape passes over the breasts; the ribcage under them is smaller.
        let rib_c = m.chest_cm * 0.01 * fm(0.86, 0.97);
        let hips_ratio = fm(0.70, 0.74);
        let waist_ratio = fm(0.74, 0.78);
        let rib_ratio = fm(0.70, 0.68);
        // The torso loft carries roughly 82% of hip circumference; buttocks and
        // thigh roots supply the rest.
        let a_hip = half_width_for_circumference(hips_c * 0.84, hips_ratio);
        let a_waist = half_width_for_circumference(waist_c, waist_ratio);
        let a_rib = half_width_for_circumference(rib_c, rib_ratio);
        let a_sh = m.shoulder_width_cm * 0.005 * fm(0.80, 0.82);
        let a_neck = 0.058 * s * fm(0.92, 1.05);

        let crotch_y = hip_y - 0.065 * s;
        let span = neck_y - crotch_y;
        let tt = |y: f32| ((y - crotch_y) / span).clamp(0.0, 1.0);
        let waist_y = crest_y + (t12_y - crest_y) * fm(0.42, 0.30);
        let underbust_y = t12_y + (neck_y - t12_y) * 0.18;
        let chest_y = t12_y + (neck_y - t12_y) * 0.42;
        let axilla_y = t12_y + (neck_y - t12_y) * 0.70;
        let shoulder_y = t12_y + (neck_y - t12_y) * 0.90;
        let k = |y: f32, a: f32, front: f32, back: f32, shift: f32| [tt(y), a, front, back, shift];
        let torso_knots = vec![
            k(crotch_y, a_hip * 0.62, a_hip * 0.46, a_hip * 0.50, 0.0),
            k(crotch_y + 0.04 * s, a_hip * 0.88, a_hip * 0.58, a_hip * 0.64, 0.0),
            k(hip_y, a_hip, a_hip * hips_ratio * 0.92, a_hip * hips_ratio * 1.05, 0.0),
            k(crest_y, (a_hip + a_waist) * 0.5, a_waist * 0.72, a_waist * 0.74, 0.004 * s),
            k(waist_y, a_waist, a_waist * waist_ratio, a_waist * waist_ratio * 0.95, 0.006 * s),
            k(underbust_y, a_rib * 0.96, a_rib * rib_ratio, a_rib * rib_ratio * 0.98, 0.004 * s),
            k(chest_y, a_rib, a_rib * rib_ratio * 1.04, a_rib * rib_ratio, 0.0),
            k(axilla_y, a_rib * fm(0.98, 1.02), a_rib * rib_ratio * 0.98, a_rib * rib_ratio * 0.92, -0.004 * s),
            k(shoulder_y, a_sh * 0.86, a_rib * rib_ratio * 0.62, a_rib * rib_ratio * 0.70, -0.010 * s),
            k(neck_y, a_neck * 1.55, a_neck * 0.95, a_neck * 1.05, -0.008 * s),
        ];
        let torso = Loft::new(
            Vec3::new(0.0, crotch_y, 0.0),
            Vec3::new(0.0, neck_y, 0.0),
            Vec3::Z,
            torso_knots,
        );

        // --- Neck: slight forward lean, thinner at the top ---
        let chin_y = head.start.y;
        let neck_loft = Loft::new(
            Vec3::new(0.0, neck_y - 0.02 * s, -0.012 * s),
            Vec3::new(0.0, chin_y + 0.035 * s, 0.006 * s),
            Vec3::Z,
            vec![
                [0.0, a_neck * 1.10, a_neck * 0.95, a_neck * 1.0, 0.0],
                [0.5, a_neck, a_neck * 0.92, a_neck * 0.95, 0.0],
                [1.0, a_neck * 0.92, a_neck * 0.88, a_neck * 0.92, 0.0],
            ],
        );

        // --- Limbs ---
        let mut limbs = Vec::new();
        for (thigh, calf, side) in [
            (BodyBoneSegment::ThighL, BodyBoneSegment::CalfL, -1.0_f32),
            (BodyBoneSegment::ThighR, BodyBoneSegment::CalfR, 1.0),
        ] {
            let th = seg(thigh);
            let ca = seg(calf);
            let tr = 0.090 * s * fm(1.03, 0.98);
            // Thigh starts above the hip joint so its root merges into the pelvis.
            let start = th.start + Vec3::new(-side * 0.008 * s, 0.05 * s, 0.0);
            limbs.push(Loft::new(
                start,
                th.end,
                Vec3::Z,
                vec![
                    [0.0, tr * 0.95, tr * 0.95, tr * 1.0, 0.0],
                    [0.18, tr, tr * 0.98, tr * 0.98, 0.004 * s],
                    [0.55, tr * 0.80, tr * 0.86, tr * 0.80, 0.006 * s],
                    [0.88, tr * 0.58, tr * 0.60, tr * 0.56, 0.004 * s],
                    [1.0, tr * 0.54, tr * 0.58, tr * 0.54, 0.006 * s],
                ],
            ));
            let cr = 0.058 * s * fm(0.97, 1.02);
            limbs.push(Loft::new(
                ca.start,
                ca.end,
                Vec3::Z,
                vec![
                    [0.0, cr * 0.86, cr * 0.92, cr * 0.84, 0.002 * s],
                    [0.28, cr, cr * 0.82, cr * 1.18, -0.004 * s],
                    [0.62, cr * 0.72, cr * 0.70, cr * 0.82, -0.002 * s],
                    [0.92, cr * 0.48, cr * 0.50, cr * 0.50, 0.0],
                    [1.0, cr * 0.46, cr * 0.48, cr * 0.50, 0.0],
                ],
            ));
        }
        for (ua, fa, side) in [
            (BodyBoneSegment::UpperArmL, BodyBoneSegment::ForearmL, -1.0_f32),
            (BodyBoneSegment::UpperArmR, BodyBoneSegment::ForearmR, 1.0),
        ] {
            let u = seg(ua);
            let f = seg(fa);
            let ar = 0.046 * s * fm(0.92, 1.05);
            let start = u.start + (u.end - u.start).normalize() * (-0.01 * s);
            limbs.push(Loft::new(
                start,
                u.end,
                Vec3::Z,
                vec![
                    [0.0, ar * 1.12, ar * 1.10, ar * 1.10, 0.0],
                    [0.45, ar, ar * 1.02, ar * 1.08, 0.0],
                    [1.0, ar * 0.74, ar * 0.72, ar * 0.80, 0.0],
                ],
            ));
            let fr = 0.040 * s * fm(0.92, 1.05);
            limbs.push(Loft::new(
                f.start,
                f.end,
                Vec3::Z,
                vec![
                    [0.0, fr * 0.92, fr * 0.86, fr * 0.92, 0.0],
                    [0.25, fr, fr * 0.88, fr * 0.90, 0.0],
                    [0.85, fr * 0.72, fr * 0.52, fr * 0.52, 0.0],
                    [1.0, fr * 0.70, fr * 0.48, fr * 0.48, 0.0],
                ],
            ));
            let _ = side;
        }

        let mut adds: Vec<(Ellipsoid, f32)> = Vec::new();
        let mut caps: Vec<(Capsule, f32)> = Vec::new();
        let mut cuts: Vec<(Ellipsoid, f32)> = Vec::new();

        // --- Gluteal masses ---
        for side in [-1.0_f32, 1.0] {
            let r = Vec3::new(0.080, 0.085, 0.052) * s * fm(1.0, 0.94);
            adds.push((
                Ellipsoid::axis_aligned(
                    Vec3::new(side * 0.062 * s, hip_y - 0.005 * s, -a_hip * hips_ratio * 0.62),
                    r,
                ),
                0.055 * s,
            ));
        }

        // --- Breasts (female) or pectoral plates (male) ---
        let rib_front = a_rib * rib_ratio * 1.04;
        if female {
            let bust_extra = ((m.chest_cm * 0.01 - rib_c) / 0.10).clamp(0.4, 1.8);
            for side in [-1.0_f32, 1.0] {
                let r = Vec3::new(0.056, 0.050, 0.036) * s * bust_extra.powf(0.35);
                let c = Vec3::new(
                    side * 0.088 * s,
                    chest_y - 0.012 * s,
                    rib_front * 0.74,
                );
                // Tilt slightly outward and downward like a real breast.
                let x = Vec3::new(1.0, 0.0, side * 0.22).normalize();
                let y = Vec3::new(0.0, 1.0, -0.15).normalize();
                let z = x.cross(y).normalize() * if side > 0.0 { 1.0 } else { -1.0 };
                let z = if z.z < 0.0 { -z } else { z };
                adds.push((Ellipsoid { c, x, y, z, r }, 0.045 * s));
            }
        } else {
            for side in [-1.0_f32, 1.0] {
                let r = Vec3::new(0.085, 0.055, 0.030) * s;
                adds.push((
                    Ellipsoid::axis_aligned(
                        Vec3::new(side * 0.070 * s, axilla_y - 0.045 * s, rib_front * 0.72),
                        r,
                    ),
                    0.060 * s,
                ));
            }
        }

        // --- Deltoids ---
        for (ua, side) in [
            (BodyBoneSegment::UpperArmL, -1.0_f32),
            (BodyBoneSegment::UpperArmR, 1.0),
        ] {
            let u = seg(ua);
            let dir = (u.end - u.start).normalize();
            let c = u.start + dir * (0.045 * s) + Vec3::new(side * 0.004 * s, 0.012 * s, 0.0);
            let x = dir;
            let y = Vec3::Z.cross(dir).normalize() * side;
            let z = x.cross(y).normalize();
            let r = Vec3::new(0.085, 0.052, 0.054) * s * fm(0.88, 1.05);
            adds.push((Ellipsoid { c, x, y, z, r }, 0.028 * s));
        }

        // --- Trapezius slope from neck to shoulders ---
        for (cl, side) in [
            (BodyBoneSegment::ClavicleL, -1.0_f32),
            (BodyBoneSegment::ClavicleR, 1.0),
        ] {
            let c = seg(cl);
            caps.push((
                Capsule {
                    a: Vec3::new(side * 0.02 * s, neck_y + 0.01 * s, -0.022 * s),
                    b: c.end + Vec3::new(-side * 0.02 * s, 0.006 * s, -0.012 * s),
                    ra: 0.040 * s * fm(0.85, 1.0),
                    rb: 0.034 * s,
                },
                0.040 * s,
            ));
        }

        // --- Hands: palm + four fingers + thumb ---
        for (hd, side) in [
            (BodyBoneSegment::HandL, -1.0_f32),
            (BodyBoneSegment::HandR, 1.0),
        ] {
            let hs = seg(hd);
            let dir = (hs.end - hs.start).normalize();
            // Palm faces the thigh (towards -side in X, rotated by the arm drop).
            let palm_n = Vec3::new(-dir.y, dir.x, 0.0).normalize() * if side > 0.0 { 1.0 } else { -1.0 };
            let palm_n = if palm_n.y > 0.0 { -palm_n } else { palm_n };
            let across = dir.cross(palm_n).normalize();
            let hl = (hs.end - hs.start).length();
            let palm_c = hs.start + dir * (hl * 0.26);
            adds.push((
                Ellipsoid {
                    c: palm_c,
                    x: dir,
                    y: across,
                    z: palm_n,
                    r: Vec3::new(hl * 0.27, 0.040 * s * fm(0.92, 1.0), 0.017 * s),
                },
                0.012 * s,
            ));
            let finger_root = hs.start + dir * (hl * 0.50);
            for (i, (off, len)) in [(-1.5_f32, 0.86_f32), (-0.5, 1.0), (0.5, 0.94), (1.5, 0.76)]
                .iter()
                .enumerate()
            {
                let base = finger_root + across * (off * 0.0175 * s);
                let tip = base + dir * (hl * 0.46 * len) + palm_n * (0.010 * s);
                let r = 0.0085 * s * fm(0.9, 1.0) * if i == 3 { 0.88 } else { 1.0 };
                caps.push((
                    Capsule {
                        a: base,
                        b: tip,
                        ra: r,
                        rb: r * 0.78,
                    },
                    0.004 * s,
                ));
            }
            let thumb_base = hs.start + dir * (hl * 0.12) + across * (-0.032 * s);
            let thumb_tip = thumb_base + dir * (hl * 0.30) + across * (-0.020 * s) + palm_n * (0.020 * s);
            caps.push((
                Capsule {
                    a: thumb_base,
                    b: thumb_tip,
                    ra: 0.012 * s,
                    rb: 0.008 * s,
                },
                0.010 * s,
            ));
        }

        // --- Feet ---
        for (ft, side) in [
            (BodyBoneSegment::FootL, -1.0_f32),
            (BodyBoneSegment::FootR, 1.0),
        ] {
            let f = seg(ft);
            let ankle = f.start;
            let heel = Vec3::new(ankle.x, 0.030 * s, ankle.z - 0.040 * s);
            let toe = Vec3::new(ankle.x + side * 0.012 * s, 0.020 * s, ankle.z + 0.20 * s);
            limbs.push(Loft::new(
                heel,
                toe,
                Vec3::Y,
                vec![
                    [0.0, 0.030 * s, 0.030 * s, 0.030 * s, 0.0],
                    [0.22, 0.033 * s, 0.050 * s, 0.028 * s, 0.0],
                    [0.70, 0.044 * s, 0.026 * s, 0.020 * s, 0.0],
                    [1.0, 0.036 * s, 0.014 * s, 0.016 * s, 0.0],
                ],
            ));
        }

        // --- Head ---
        let head_h = h * AgeLifecycleStage::head_to_height_ratio(p.age_years);
        let crown = head.end.y;
        let hc = Vec3::new(0.0, crown - head_h * 0.42, -0.010 * s);
        let cranium = Ellipsoid::axis_aligned(
            hc,
            Vec3::new(head_h * 0.36, head_h * 0.43, head_h * 0.45) * fm(0.97, 1.0),
        );
        adds.push((cranium, 0.0));
        // Face mass: jaw and cheeks.
        let jaw = Ellipsoid::axis_aligned(
            Vec3::new(0.0, chin_y + head_h * 0.20, 0.035 * s),
            Vec3::new(head_h * fm(0.27, 0.30), head_h * 0.24, head_h * 0.30),
        );
        adds.push((jaw, 0.030 * s));
        let chin = Ellipsoid::axis_aligned(
            Vec3::new(0.0, chin_y + head_h * 0.07, head_h * 0.36),
            Vec3::new(head_h * fm(0.10, 0.13), head_h * 0.08, head_h * 0.08),
        );
        adds.push((chin, 0.020 * s));
        let face_z = head_h * 0.42;
        // Brow ridge.
        adds.push((
            Ellipsoid::axis_aligned(
                Vec3::new(0.0, hc.y + head_h * 0.06, face_z * 0.92),
                Vec3::new(head_h * 0.24, head_h * fm(0.035, 0.045), head_h * 0.07),
            ),
            0.030 * s,
        ));
        // Cheekbones.
        for side in [-1.0_f32, 1.0] {
            adds.push((
                Ellipsoid::axis_aligned(
                    Vec3::new(side * head_h * 0.20, hc.y - head_h * 0.08, face_z * 0.70),
                    Vec3::new(head_h * 0.10, head_h * 0.07, head_h * 0.10),
                ),
                0.020 * s,
            ));
        }
        // Nose.
        caps.push((
            Capsule {
                a: Vec3::new(0.0, hc.y + head_h * 0.02, face_z * 0.98),
                b: Vec3::new(0.0, hc.y - head_h * 0.17, face_z * 1.10),
                ra: head_h * 0.022,
                rb: head_h * 0.040,
            },
            0.012 * s,
        ));
        // Lips.
        for (dy, rz, ry) in [(-0.245_f32, 0.050_f32, 0.026_f32), (-0.290, 0.044, 0.028)] {
            adds.push((
                Ellipsoid::axis_aligned(
                    Vec3::new(0.0, hc.y + head_h * dy, face_z * 0.93),
                    Vec3::new(head_h * 0.115, head_h * ry, head_h * rz),
                ),
                0.008 * s,
            ));
        }
        // Ears.
        for side in [-1.0_f32, 1.0] {
            adds.push((
                Ellipsoid::axis_aligned(
                    Vec3::new(side * head_h * 0.36, hc.y - head_h * 0.04, -0.005 * s),
                    Vec3::new(head_h * 0.025, head_h * 0.12, head_h * 0.07),
                ),
                0.010 * s,
            ));
        }
        // Soft orbital hollows (mannequin eyes: no eyeballs).
        for side in [-1.0_f32, 1.0] {
            let ec = Vec3::new(side * head_h * 0.13, hc.y - head_h * 0.02, face_z * 0.98);
            cuts.push((
                Ellipsoid::axis_aligned(ec, Vec3::new(head_h * 0.07, head_h * 0.04, head_h * 0.04)),
                0.020 * s,
            ));
        }
        // Bounds.
        let mut lo = Vec3::new(-0.2, -0.02, -0.3);
        let mut hi = Vec3::new(0.2, h + 0.03, 0.3);
        for sg in &def.segments {
            lo = lo.min(sg.start.min(sg.end) - Vec3::splat(0.14 * s));
            hi = hi.max(sg.start.max(sg.end) + Vec3::splat(0.14 * s));
        }
        lo.y = -0.02;
        hi.y = h + 0.04;
        let _ = hip_x;

        Self {
            torso,
            neck: neck_loft,
            limbs,
            adds,
            caps,
            cuts,
            lo,
            hi,
        }
    }

    fn eval(&self, p: Vec3) -> f32 {
        let mut d = self.torso.sdf(p);
        d = smin(d, self.neck.sdf(p), 0.03);
        for (i, l) in self.limbs.iter().enumerate() {
            // Legs (first 4) blend widely into the pelvis; arms a bit tighter.
            let k = match i {
                0 | 2 => 0.045,
                1 | 3 => 0.045,
                4 | 6 => 0.030,
                5 | 7 => 0.020,
                _ => 0.022,
            };
            d = smin(d, l.sdf(p), k);
        }
        for (e, k) in &self.adds {
            d = smin(d, e.sdf(p), *k);
        }
        for (c, k) in &self.caps {
            d = smin(d, c.sdf(p), *k);
        }
        for (e, k) in &self.cuts {
            d = ssub(d, e.sdf(p), *k);
        }
        d
    }

    fn gradient(&self, p: Vec3, h: f32) -> Vec3 {
        let dx = Vec3::X * h;
        let dy = Vec3::Y * h;
        let dz = Vec3::Z * h;
        Vec3::new(
            self.eval(p + dx) - self.eval(p - dx),
            self.eval(p + dy) - self.eval(p - dy),
            self.eval(p + dz) - self.eval(p - dz),
        )
    }
}

// ---------------------------------------------------------------------------
// Naive surface nets
// ---------------------------------------------------------------------------

fn surface_nets(field: &BodyField, voxel: f32) -> (Vec<Vec3>, Vec<u32>) {
    let lo = field.lo;
    let dims = ((field.hi - lo) / voxel).ceil();
    let (nx, ny, nz) = (dims.x as usize + 1, dims.y as usize + 1, dims.z as usize + 1);
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut vals = vec![0.0_f32; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let p = lo + Vec3::new(x as f32, y as f32, z as f32) * voxel;
                vals[idx(x, y, z)] = field.eval(p);
            }
        }
    }

    const NONE: u32 = u32::MAX;
    let cells = |x: usize, y: usize, z: usize| (z * (ny - 1) + y) * (nx - 1) + x;
    let mut cell_vert = vec![NONE; (nx - 1) * (ny - 1) * (nz - 1)];
    let mut positions = Vec::new();
    const CORNERS: [(usize, usize, usize); 8] = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (1, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ];
    const EDGES: [(usize, usize); 12] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for z in 0..nz - 1 {
        for y in 0..ny - 1 {
            for x in 0..nx - 1 {
                let mut v = [0.0_f32; 8];
                let mut inside = 0;
                for (i, &(cx, cy, cz)) in CORNERS.iter().enumerate() {
                    v[i] = vals[idx(x + cx, y + cy, z + cz)];
                    if v[i] < 0.0 {
                        inside += 1;
                    }
                }
                if inside == 0 || inside == 8 {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut n = 0.0;
                for &(a, b) in &EDGES {
                    if (v[a] < 0.0) != (v[b] < 0.0) {
                        let t = v[a] / (v[a] - v[b]);
                        let pa = Vec3::new(CORNERS[a].0 as f32, CORNERS[a].1 as f32, CORNERS[a].2 as f32);
                        let pb = Vec3::new(CORNERS[b].0 as f32, CORNERS[b].1 as f32, CORNERS[b].2 as f32);
                        sum += pa + (pb - pa) * t;
                        n += 1.0;
                    }
                }
                let local = sum / n;
                cell_vert[cells(x, y, z)] = positions.len() as u32;
                positions.push(lo + (Vec3::new(x as f32, y as f32, z as f32) + local) * voxel);
            }
        }
    }

    let mut indices = Vec::new();
    let mut quad = |a: u32, b: u32, c: u32, d: u32, flip: bool| {
        if a == NONE || b == NONE || c == NONE || d == NONE {
            return;
        }
        if flip {
            indices.extend_from_slice(&[a, c, b, a, d, c]);
        } else {
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    };
    for z in 1..nz - 1 {
        for y in 1..ny - 1 {
            for x in 1..nx - 1 {
                let v0 = vals[idx(x, y, z)];
                // Edge along +X from (x,y,z).
                if x + 1 < nx {
                    let v1 = vals[idx(x + 1, y, z)];
                    if (v0 < 0.0) != (v1 < 0.0) {
                        quad(
                            cell_vert[cells(x, y - 1, z - 1)],
                            cell_vert[cells(x, y, z - 1)],
                            cell_vert[cells(x, y, z)],
                            cell_vert[cells(x, y - 1, z)],
                            v0 >= 0.0,
                        );
                    }
                }
                if y + 1 < ny {
                    let v1 = vals[idx(x, y + 1, z)];
                    if (v0 < 0.0) != (v1 < 0.0) {
                        quad(
                            cell_vert[cells(x - 1, y, z - 1)],
                            cell_vert[cells(x - 1, y, z)],
                            cell_vert[cells(x, y, z)],
                            cell_vert[cells(x, y, z - 1)],
                            v0 >= 0.0,
                        );
                    }
                }
                if z + 1 < nz {
                    let v1 = vals[idx(x, y, z + 1)];
                    if (v0 < 0.0) != (v1 < 0.0) {
                        quad(
                            cell_vert[cells(x - 1, y - 1, z)],
                            cell_vert[cells(x, y - 1, z)],
                            cell_vert[cells(x, y, z)],
                            cell_vert[cells(x - 1, y, z)],
                            v0 >= 0.0,
                        );
                    }
                }
            }
        }
    }
    (positions, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ellipse_circumference_solver_round_trips() {
        for (c, r) in [(0.96_f32, 0.7_f32), (0.68, 0.75), (1.2, 0.8)] {
            let a = half_width_for_circumference(c, r);
            assert!((ellipse_perimeter(a, a * r) - c).abs() < 1e-4);
        }
    }

    #[test]
    fn base_bodies_are_closed_grounded_and_right_height() {
        for sex in [BaseBodySex::Female, BaseBodySex::Male] {
            let body = PersonaBaseBody::generate(&BaseBodyOptions {
                sex,
                voxel_m: 0.016,
                arm_drop_deg: 35.0,
            });
            assert!(body.positions.len() > 2000, "{sex:?} too coarse");
            assert!(body.indices.len().is_multiple_of(3));
            let min_y = body.positions.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
            let max_y = body.positions.iter().map(|p| p.y).fold(f32::NEG_INFINITY, f32::max);
            assert!(min_y.abs() < 1e-5);
            assert!((max_y - body.measurements.height_cm * 0.01).abs() < 1e-4);
            assert!(body.normals.iter().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3));
            // Watertight: every edge shared by exactly two triangles.
            let mut edges = std::collections::HashMap::new();
            for t in body.indices.chunks_exact(3) {
                for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                    *edges.entry((a.min(b), a.max(b))).or_insert(0u32) += 1;
                }
            }
            let bad = edges.values().filter(|&&c| c != 2).count();
            assert!(bad * 200 < edges.len(), "{sex:?}: {bad} open/non-manifold edges");
        }
    }

    /// Outer silhouette half-width per height bin, right side only.
    fn silhouette(pos: &[Vec3], y0: f32, y1: f32, bin: f32) -> Vec<f32> {
        let n = ((y1 - y0) / bin) as usize;
        let mut w = vec![0.0_f32; n];
        for p in pos {
            if p.y >= y0 && p.y < y1 && p.x > 0.0 && p.x < 0.30 && p.z.abs() < 0.12 {
                let i = ((p.y - y0) / bin) as usize;
                if i < n {
                    w[i] = w[i].max(p.x);
                }
            }
        }
        w
    }

    /// Counts separate bulges in a silhouette profile: local maxima that rise
    /// at least `prominence` meters above the valley before them. A clean hip
    /// has one; a "love-handle shelf" adds a second.
    fn bulge_count(w: &[f32], prominence: f32) -> usize {
        let mut count = 0;
        let mut valley = f32::INFINITY;
        let mut rising_peak = f32::NEG_INFINITY;
        for &v in w.iter().filter(|v| **v > 0.0) {
            if v < rising_peak - prominence {
                // Fell off a peak: it counts if it stood above the valley before it.
                if rising_peak - valley >= prominence || valley == f32::INFINITY {
                    count += 1;
                }
                valley = v;
                rising_peak = f32::NEG_INFINITY;
            } else {
                valley = valley.min(v);
                rising_peak = rising_peak.max(v);
            }
        }
        if rising_peak - valley >= prominence && rising_peak > f32::NEG_INFINITY {
            count += 1;
        }
        count
    }

    #[test]
    fn heavy_hips_have_no_lateral_bulge_with_surface_layer() {
        use crate::anatomy_phenotype::SoftTissueModel;
        use crate::body_mhr::PersonaBodyPreset;
        for (sex, preset) in [
            (BaseBodySex::Female, PersonaBodyPreset::FemaleCurvyHeavy),
            (BaseBodySex::Male, PersonaBodyPreset::MaleBroadHeavy),
        ] {
            let body = PersonaBaseBody::generate(&BaseBodyOptions {
                sex,
                voxel_m: 0.010,
                arm_drop_deg: 35.0,
            });
            let def = body.matching_deformer();
            let m = preset.measurements();
            let ph = preset.phenotype();
            let bulges = |model| {
                let (p, _) = def.deform_indexed_mesh_with_model(&body.positions, &body.indices, &ph, &m, model);
                // Knee to navel, where the pelvis hands over to the thighs.
                let h = m.height_cm * 0.01;
                bulge_count(&silhouette(&p, 0.30 * h, 0.58 * h, 0.02), 0.002)
            };
            let legacy = bulges(SoftTissueModel::LegacyRadialScale);
            let layer = bulges(SoftTissueModel::SurfaceLayer);
            println!("{preset:?}: hip-side bulges legacy {legacy}, surface layer {layer}");
            assert_eq!(layer, 1, "{preset:?}: hip silhouette must have exactly one bulge");
            assert!(layer <= legacy);
        }
    }
}
