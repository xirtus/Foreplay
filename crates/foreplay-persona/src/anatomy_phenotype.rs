// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Respectful, artistic life-drawing-grade anatomical phenotype modeling and
//! sparse pose-space correctives for `foreplay-persona`.
//!
//! Draws architectural inspiration from:
//! - `NVlabs/SOMA-X` (Apache-2.0) unified parametric body abstraction
//! - `naver/anny` interpretable all-ages phenotype parameterization
//! - `MPFB2` proportional, skeletal, muscular, and subcutaneous-fat targets
//! - `STAR` (Sparse Trained Articulated Human Body Regressor) local
//!   joint-driven pose correctives without dense global morph bloat

#![forbid(unsafe_code)]

use crate::body_mhr::{BodyMeasurements, ExtremityProfile, PersonaBodyParams};
use crate::skin_optics::SkinComplexionParams;
use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Exact number of classical life-drawing landmarks emitted by [`AnatomicalLandmarkSet`].
pub const ANATOMICAL_LANDMARK_COUNT: usize = 24;

/// Length of the normalized SOMA/Anny-style shape-weight vector emitted by
/// [`SomaUnifiedBodyAdapter::synthesize_body_and_skin`].
///
/// Layout:
/// - `[0]`: normalized age (`age_years / 100.0` in `[0.0, 1.0]`)
/// - `[1]`: continuous sex spectrum (`[0.0, 1.0]`)
/// - `[2]`: muscle mass (`[0.0, 1.0]`)
/// - `[3]`: body fat (`[0.0, 1.0]`)
/// - `[4]`: bone frame robustness (`[0.0, 1.0]`)
/// - `[5]`: shoulder-to-hip bias (`((ratio - 1.25) / 0.60)` in `[-1.0, 1.0]`)
/// - `[6]`: pelvic tilt bias (`pelvic_tilt_deg / 25.0` in `[-1.0, 1.0]`)
/// - `[7]`: ribcage depth bias (`(ribcage_depth - 1.0) / 0.55` in `[-1.0, 1.0]`)
/// - `[8]`: abdominal distension (`[0.0, 1.0]`)
/// - `[9]`: sagittal posture arch (`[-1.0, 1.0]`)
/// - `[10]`: age-blended effective skin elasticity (`[0.0, 1.0]`)
pub const SOMA_SHAPE_WEIGHT_COUNT: usize = 11;

const REFERENCE_AGE_YEARS: f32 = 28.0;
const REFERENCE_SHOULDER_TO_HIP_RATIO: f32 = 1.25;
const MIN_AGE_YEARS: f32 = 0.0;
const MAX_AGE_YEARS: f32 = 120.0;
const MIN_SHOULDER_TO_HIP_RATIO: f32 = 0.75;
const MAX_SHOULDER_TO_HIP_RATIO: f32 = 1.85;
const MIN_PELVIC_TILT_DEG: f32 = -20.0;
const MAX_PELVIC_TILT_DEG: f32 = 25.0;
const MIN_RIBCAGE_DEPTH: f32 = 0.65;
const MAX_RIBCAGE_DEPTH: f32 = 1.55;

#[inline]
fn sanitize_range(value: f32, fallback: f32, min_v: f32, max_v: f32) -> f32 {
    if !value.is_finite() {
        return fallback;
    }
    value.clamp(min_v, max_v)
}

#[inline]
fn sanitize_unit(value: f32, fallback: f32) -> f32 {
    sanitize_range(value, fallback, 0.0, 1.0)
}

#[inline]
fn piecewise_linear(x: f32, knots: &[(f32, f32)]) -> f32 {
    if knots.is_empty() {
        return 0.0;
    }
    if x <= knots[0].0 {
        return knots[0].1;
    }
    for pair in knots.windows(2) {
        let (x0, y0) = pair[0];
        let (x1, y1) = pair[1];
        if x <= x1 {
            let span = (x1 - x0).max(1e-6);
            let t = ((x - x0) / span).clamp(0.0, 1.0);
            return y0 + (y1 - y0) * t;
        }
    }
    knots[knots.len() - 1].1
}

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

#[inline]
fn smootherstep01(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

#[inline]
fn gaussian_c2(x: f32, center: f32, sigma: f32) -> f32 {
    if sigma <= 1e-6 {
        return 0.0;
    }
    let d = (x - center) / sigma;
    (-0.5 * d * d).exp()
}

/// Smooth C∞ approximation to `max(x, 0.0)` with transition knee `k > 0`.
#[inline]
fn softplus_pos(x: f32, k: f32) -> f32 {
    let s = k.max(1e-6);
    0.5 * (x + (x * x + s * s).sqrt())
}

/// Human developmental lifecycle stages for proportional and dermal modeling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AgeLifecycleStage {
    /// Ages `< 13` years.
    Child,
    /// Ages `13..18` years.
    Adolescent,
    /// Ages `18..40` years.
    #[default]
    YoungAdult,
    /// Ages `40..65` years.
    MiddleAged,
    /// Ages `>= 65` years.
    OlderAdult,
}

impl AgeLifecycleStage {
    /// Classifies a chronological age in years into an [`AgeLifecycleStage`].
    ///
    /// Non-finite values default to [`AgeLifecycleStage::YoungAdult`].
    #[must_use]
    pub fn from_age_years(age: f32) -> Self {
        let years = sanitize_range(age, REFERENCE_AGE_YEARS, MIN_AGE_YEARS, MAX_AGE_YEARS);
        if years < 13.0 {
            Self::Child
        } else if years < 18.0 {
            Self::Adolescent
        } else if years < 40.0 {
            Self::YoungAdult
        } else if years < 65.0 {
            Self::MiddleAged
        } else {
            Self::OlderAdult
        }
    }

    /// Returns the classical life-drawing head-height to total-standing-height
    /// ratio (`head_height / total_height`).
    ///
    /// Follows academic proportion canon:
    /// - young child (~6 yrs): `~1:5.5` (`~0.182`)
    /// - adolescent (~14 yrs): `~1:7.0` (`~0.143`)
    /// - adult (25–40 yrs): `~1:7.5–7.75` (`~0.129–0.133`)
    ///
    /// Larger ratios therefore correspond to younger figures (`child > adult`).
    #[must_use]
    pub fn head_to_height_ratio(age: f32) -> f32 {
        let years = sanitize_range(age, REFERENCE_AGE_YEARS, MIN_AGE_YEARS, MAX_AGE_YEARS);
        // Stored as heads-per-total-height for readability against life-drawing canons.
        const HEADS_PER_HEIGHT: [(f32, f32); 8] = [
            (0.0, 4.0),
            (3.0, 5.0),
            (6.0, 5.5),
            (10.0, 6.3),
            (14.0, 7.0),
            (18.0, 7.5),
            (25.0, 7.75),
            (95.0, 7.55),
        ];
        let heads = piecewise_linear(years, &HEADS_PER_HEIGHT);
        1.0 / heads.max(1.0)
    }
}

/// Interpretable, continuous anatomical phenotype parameters spanning all ages
/// and body morphologies in an artistic life-drawing register.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnatomicalPhenotypeParams {
    /// Chronological age in years (`0.0..=120.0`).
    pub age_years: f32,
    /// Continuous non-binary skeletal/soft-tissue spectrum in `[0.0, 1.0]`
    /// (`0.0` = more classically gynoid balance, `0.5` = neutral, `1.0` = more
    /// classically android balance).
    pub sex_spectrum: f32,
    /// Relative skeletal-muscle development in `[0.0, 1.0]`.
    pub muscle_mass: f32,
    /// Relative subcutaneous body-fat fullness in `[0.0, 1.0]`.
    pub body_fat: f32,
    /// Relative skeletal frame breadth and joint robustness in `[0.0, 1.0]`.
    pub bone_frame_robustness: f32,
    /// Target biacromial shoulder breadth relative to hip breadth (`0.75..=1.85`).
    pub shoulder_to_hip_ratio: f32,
    /// Anterior (`+`) / posterior (`-`) pelvic tilt deviation in degrees (`-20.0..=25.0`).
    pub pelvic_tilt_deg: f32,
    /// Anteroposterior ribcage depth multiplier (`0.65..=1.55`, neutral `1.0`).
    pub ribcage_depth: f32,
    /// Anterior abdominal contour factor in `[0.0, 1.0]`.
    pub abdominal_distension: f32,
    /// Sagittal spinal posture arch in `[-1.0, 1.0]`
    /// (`-1.0` = gentle kyphotic flexion, `0.0` = neutral, `1.0` = extended arch).
    pub posture_arch: f32,
    /// Dermal collagen elasticity in `[0.0, 1.0]` (`1.0` = supple/youthful).
    pub skin_elasticity: f32,
}

impl Default for AnatomicalPhenotypeParams {
    fn default() -> Self {
        Self {
            age_years: REFERENCE_AGE_YEARS,
            sex_spectrum: 0.5,
            muscle_mass: 0.45,
            body_fat: 0.25,
            bone_frame_robustness: 0.5,
            shoulder_to_hip_ratio: REFERENCE_SHOULDER_TO_HIP_RATIO,
            pelvic_tilt_deg: 0.0,
            ribcage_depth: 1.0,
            abdominal_distension: 0.0,
            posture_arch: 0.0,
            skin_elasticity: Self::expected_skin_elasticity(REFERENCE_AGE_YEARS),
        }
    }
}

impl AnatomicalPhenotypeParams {
    /// Returns a sanitized copy with every field finite and clamped to valid
    /// anatomical bounds.
    #[must_use]
    pub fn clamped(&self) -> Self {
        let age_years = sanitize_range(
            self.age_years,
            REFERENCE_AGE_YEARS,
            MIN_AGE_YEARS,
            MAX_AGE_YEARS,
        );
        Self {
            age_years,
            sex_spectrum: sanitize_unit(self.sex_spectrum, 0.5),
            muscle_mass: sanitize_unit(self.muscle_mass, 0.45),
            body_fat: sanitize_unit(self.body_fat, 0.25),
            bone_frame_robustness: sanitize_unit(self.bone_frame_robustness, 0.5),
            shoulder_to_hip_ratio: sanitize_range(
                self.shoulder_to_hip_ratio,
                REFERENCE_SHOULDER_TO_HIP_RATIO,
                MIN_SHOULDER_TO_HIP_RATIO,
                MAX_SHOULDER_TO_HIP_RATIO,
            ),
            pelvic_tilt_deg: sanitize_range(
                self.pelvic_tilt_deg,
                0.0,
                MIN_PELVIC_TILT_DEG,
                MAX_PELVIC_TILT_DEG,
            ),
            ribcage_depth: sanitize_range(
                self.ribcage_depth,
                1.0,
                MIN_RIBCAGE_DEPTH,
                MAX_RIBCAGE_DEPTH,
            ),
            abdominal_distension: sanitize_unit(self.abdominal_distension, 0.0),
            posture_arch: sanitize_range(self.posture_arch, 0.0, -1.0, 1.0),
            skin_elasticity: sanitize_unit(
                self.skin_elasticity,
                Self::expected_skin_elasticity(age_years),
            ),
        }
    }

    /// Returns the developmental [`AgeLifecycleStage`] for `self.age_years`.
    #[must_use]
    pub fn lifecycle_stage(&self) -> AgeLifecycleStage {
        AgeLifecycleStage::from_age_years(self.age_years)
    }

    /// Returns the baseline expected dermal elasticity in `[0.0, 1.0]` for a
    /// given chronological age (monotonically decreasing with age).
    #[must_use]
    pub fn expected_skin_elasticity(age_years: f32) -> f32 {
        let years = sanitize_range(age_years, REFERENCE_AGE_YEARS, MIN_AGE_YEARS, MAX_AGE_YEARS);
        const ELASTICITY_KNOTS: [(f32, f32); 7] = [
            (0.0, 0.96),
            (10.0, 0.93),
            (20.0, 0.87),
            (28.0, 0.81),
            (45.0, 0.65),
            (70.0, 0.36),
            (100.0, 0.18),
        ];
        piecewise_linear(years, &ELASTICITY_KNOTS).clamp(0.0, 1.0)
    }
}

/// A single palpable surface/skeletal life-drawing landmark in Y-up meters.
///
/// Coordinate convention matches `body_mhr`: `-X` is anatomical left, `+X` is
/// anatomical right, `+Y` is up, `+Z` is anterior (facing forward).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AnatomicalLandmark {
    /// Canonical snake_case landmark identifier.
    #[serde(skip_deserializing)]
    pub name: &'static str,
    /// Position in character-local Y-up meters.
    pub position_m: Vec3,
}

/// Ordered set of 24 classical life-drawing skeletal landmarks computed from
/// [`BodyMeasurements`] and [`AnatomicalPhenotypeParams`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AnatomicalLandmarkSet {
    /// Computed anatomical landmarks (exactly [`ANATOMICAL_LANDMARK_COUNT`] entries).
    pub landmarks: Vec<AnatomicalLandmark>,
}

impl AnatomicalLandmarkSet {
    /// Computes the 24 classical life-drawing landmarks from `measurements`
    /// and `phenotype` in character-local Y-up meters.
    ///
    /// Convention: `-X` = left, `+X` = right, `+Y` = up, `+Z` = anterior.
    #[must_use]
    pub fn compute(measurements: &BodyMeasurements, phenotype: &AnatomicalPhenotypeParams) -> Self {
        let p = phenotype.clamped();
        let ref_m = BodyMeasurements::default();

        let height_cm = sanitize_range(measurements.height_cm, ref_m.height_cm, 50.0, 250.0);
        let hips_cm = sanitize_range(measurements.hips_cm, ref_m.hips_cm, 40.0, 220.0);
        let shoulder_width_cm = sanitize_range(
            measurements.shoulder_width_cm,
            ref_m.shoulder_width_cm,
            16.0,
            90.0,
        );
        let inseam_cm = sanitize_range(
            measurements.inseam_cm,
            ref_m.inseam_cm,
            height_cm * 0.28,
            height_cm * 0.56,
        );
        let arm_length_cm = sanitize_range(
            measurements.arm_length_cm,
            ref_m.arm_length_cm,
            height_cm * 0.20,
            height_cm * 0.45,
        );
        let chest_cm = sanitize_range(measurements.chest_cm, ref_m.chest_cm, 38.0, 220.0);

        let height_m = height_cm * 0.01;
        let inseam_m = inseam_cm * 0.01;
        let arm_m = arm_length_cm * 0.01;
        let head_ratio = AgeLifecycleStage::head_to_height_ratio(p.age_years);
        let head_m = height_m * head_ratio;

        // Subtle continuous skeletal and soft-tissue breadth factors.
        let bone_scale = 0.90 + 0.20 * p.bone_frame_robustness;
        let sex_shoulder_bias = 0.94 + 0.12 * p.sex_spectrum;
        let sex_pelvis_bias = 1.05 - 0.10 * p.sex_spectrum;
        let shr_factor = p.shoulder_to_hip_ratio / REFERENCE_SHOULDER_TO_HIP_RATIO;

        // Hip width is derived from elliptical circumference proportion; shoulder
        // width scales directly with `shoulder_to_hip_ratio` so artists can dial
        // shoulder/pelvis silhouette balance independently.
        let half_hip_m =
            (hips_cm * 0.01 * 0.168) * bone_scale * sex_pelvis_bias * (1.0 + 0.08 * p.body_fat);
        let half_asis_m = half_hip_m * 0.78;
        let half_crest_m = half_hip_m * 0.90;
        let half_shoulder_m = (shoulder_width_cm * 0.005)
            * bone_scale
            * sex_shoulder_bias
            * (1.0 + 0.06 * p.muscle_mass + 0.03 * p.body_fat)
            * shr_factor;

        // Anteroposterior chest depth driven by chest circumference and ribcage_depth.
        let base_depth_m = (chest_cm * 0.01 * 0.115) * p.ribcage_depth * (1.0 + 0.08 * p.body_fat);
        let anterior_chest_z = base_depth_m * 0.85;
        let posterior_torso_z = -base_depth_m * 0.95;

        // Key vertical elevations anchored to cranial vertex and inseam.
        let cranial_y = height_m;
        let menton_y = (height_m - head_m).max(inseam_m + 0.18 * height_m);
        let neck_len_m = (head_m * 0.36).min(0.08 * height_m);
        let sternal_notch_y = (menton_y - neck_len_m).max(inseam_m + 0.12 * height_m);
        let acromion_y = sternal_notch_y - 0.016 * height_m;
        let c7_y = sternal_notch_y + 0.024 * height_m;
        let xiphoid_y = inseam_m + (sternal_notch_y - inseam_m) * 0.67;
        let t12_y = inseam_m + (sternal_notch_y - inseam_m) * 0.50;
        let l5_y = inseam_m + (sternal_notch_y - inseam_m) * 0.23;
        let iliac_crest_y = inseam_m + 0.095 * height_m;
        let asis_y = inseam_m + 0.052 * height_m;
        let greater_trochanter_y = inseam_m + 0.012 * height_m;
        let pubic_y = inseam_m;
        let patella_y = inseam_m * 0.56;
        let malleolus_y = (0.043 * height_m).clamp(0.025, 0.11);

        // Sagittal posture arch displaces upper spine/head gently forward/back.
        let arch_shift = |elev_norm: f32| -> Vec3 {
            let e = elev_norm.clamp(0.0, 1.0);
            Vec3::new(
                0.0,
                p.posture_arch * 0.008 * e,
                -p.posture_arch * 0.045 * e * e,
            )
        };

        // Pitch helper for pelvic landmarks around the hip pivot.
        let pelvic_pivot = Vec3::new(0.0, greater_trochanter_y, 0.0);
        let tilt_rad = p.pelvic_tilt_deg.to_radians();
        let (tilt_sin, tilt_cos) = tilt_rad.sin_cos();
        let rotate_pelvis = |pt: Vec3| -> Vec3 {
            let rel = pt - pelvic_pivot;
            // Positive anterior pelvic tilt tips anterior (+Z) landmarks slightly downward (-Y)
            // and posterior (-Z) landmarks slightly upward (+Y).
            let y = rel.y * tilt_cos - rel.z * tilt_sin;
            let z = rel.y * tilt_sin + rel.z * tilt_cos;
            Vec3::new(pt.x, (pelvic_pivot.y + y).max(0.0), pelvic_pivot.z + z)
        };

        // Relaxed hanging arm abduction angle (~6 degrees outward from vertical).
        let arm_abduct_sin = 6.0_f32.to_radians().sin();
        let upper_arm_m = arm_m * 0.53;
        let total_arm_m = arm_m;
        let elbow_x = half_shoulder_m + 0.015 + upper_arm_m * arm_abduct_sin;
        let wrist_x = half_shoulder_m + 0.015 + total_arm_m * arm_abduct_sin;
        let olecranon_y = (acromion_y - upper_arm_m * 0.994).max(0.0);
        let radial_styloid_y = (acromion_y - total_arm_m * 0.994).max(0.0);

        let leg_x = (half_hip_m * 0.56).max(0.05);
        let ankle_x = (half_hip_m * 0.50).max(0.045);

        let abdominal_counter = p.abdominal_distension * 0.014;
        let anterior_pelvis_z = base_depth_m * 0.58 + abdominal_counter * 0.35;

        let cranial_vertex = Vec3::new(0.0, cranial_y, -0.01) + arch_shift(1.0);
        let menton =
            Vec3::new(0.0, menton_y, 0.068 * (head_m / 0.228).clamp(0.6, 1.3)) + arch_shift(0.85);
        let c7 = Vec3::new(0.0, c7_y, posterior_torso_z * 0.72) + arch_shift(0.75);
        let sternal_notch =
            Vec3::new(0.0, sternal_notch_y, anterior_chest_z * 0.80) + arch_shift(0.68);
        let xiphoid = Vec3::new(0.0, xiphoid_y, anterior_chest_z + abdominal_counter * 0.85)
            + arch_shift(0.45);
        let t12 = Vec3::new(0.0, t12_y, posterior_torso_z * 0.82) + arch_shift(0.32);
        let l5 = rotate_pelvis(Vec3::new(
            0.0,
            l5_y,
            posterior_torso_z * 0.62 + abdominal_counter * 0.60,
        ));
        let pubic_symphysis = rotate_pelvis(Vec3::new(0.0, pubic_y, anterior_pelvis_z * 0.92));

        let acromion_shift = arch_shift(0.65);
        let acromion_l = Vec3::new(-half_shoulder_m, acromion_y, -0.008) + acromion_shift;
        let acromion_r = Vec3::new(half_shoulder_m, acromion_y, -0.008) + acromion_shift;

        let iliac_crest_l = rotate_pelvis(Vec3::new(-half_crest_m, iliac_crest_y, 0.0));
        let iliac_crest_r = rotate_pelvis(Vec3::new(half_crest_m, iliac_crest_y, 0.0));
        let asis_l = rotate_pelvis(Vec3::new(-half_asis_m, asis_y, anterior_pelvis_z));
        let asis_r = rotate_pelvis(Vec3::new(half_asis_m, asis_y, anterior_pelvis_z));
        let greater_trochanter_l =
            rotate_pelvis(Vec3::new(-half_hip_m, greater_trochanter_y, -0.01));
        let greater_trochanter_r =
            rotate_pelvis(Vec3::new(half_hip_m, greater_trochanter_y, -0.01));

        let arm_shift = arch_shift(0.45);
        let olecranon_l = Vec3::new(-elbow_x, olecranon_y, -0.025) + arm_shift;
        let olecranon_r = Vec3::new(elbow_x, olecranon_y, -0.025) + arm_shift;
        let radial_styloid_l = Vec3::new(-wrist_x, radial_styloid_y, 0.012) + arm_shift;
        let radial_styloid_r = Vec3::new(wrist_x, radial_styloid_y, 0.012) + arm_shift;

        let patella_l = Vec3::new(-leg_x, patella_y, 0.035);
        let patella_r = Vec3::new(leg_x, patella_y, 0.035);
        let lateral_malleolus_l = Vec3::new(-ankle_x - 0.018, malleolus_y, -0.01);
        let lateral_malleolus_r = Vec3::new(ankle_x + 0.018, malleolus_y, -0.01);

        let landmarks = vec![
            AnatomicalLandmark {
                name: "cranial_vertex",
                position_m: cranial_vertex,
            },
            AnatomicalLandmark {
                name: "menton",
                position_m: menton,
            },
            AnatomicalLandmark {
                name: "c7",
                position_m: c7,
            },
            AnatomicalLandmark {
                name: "sternal_notch",
                position_m: sternal_notch,
            },
            AnatomicalLandmark {
                name: "xiphoid",
                position_m: xiphoid,
            },
            AnatomicalLandmark {
                name: "t12",
                position_m: t12,
            },
            AnatomicalLandmark {
                name: "l5",
                position_m: l5,
            },
            AnatomicalLandmark {
                name: "pubic_symphysis",
                position_m: pubic_symphysis,
            },
            AnatomicalLandmark {
                name: "acromion_l",
                position_m: acromion_l,
            },
            AnatomicalLandmark {
                name: "acromion_r",
                position_m: acromion_r,
            },
            AnatomicalLandmark {
                name: "iliac_crest_l",
                position_m: iliac_crest_l,
            },
            AnatomicalLandmark {
                name: "iliac_crest_r",
                position_m: iliac_crest_r,
            },
            AnatomicalLandmark {
                name: "asis_l",
                position_m: asis_l,
            },
            AnatomicalLandmark {
                name: "asis_r",
                position_m: asis_r,
            },
            AnatomicalLandmark {
                name: "greater_trochanter_l",
                position_m: greater_trochanter_l,
            },
            AnatomicalLandmark {
                name: "greater_trochanter_r",
                position_m: greater_trochanter_r,
            },
            AnatomicalLandmark {
                name: "olecranon_l",
                position_m: olecranon_l,
            },
            AnatomicalLandmark {
                name: "olecranon_r",
                position_m: olecranon_r,
            },
            AnatomicalLandmark {
                name: "radial_styloid_l",
                position_m: radial_styloid_l,
            },
            AnatomicalLandmark {
                name: "radial_styloid_r",
                position_m: radial_styloid_r,
            },
            AnatomicalLandmark {
                name: "patella_l",
                position_m: patella_l,
            },
            AnatomicalLandmark {
                name: "patella_r",
                position_m: patella_r,
            },
            AnatomicalLandmark {
                name: "lateral_malleolus_l",
                position_m: lateral_malleolus_l,
            },
            AnatomicalLandmark {
                name: "lateral_malleolus_r",
                position_m: lateral_malleolus_r,
            },
        ];

        Self { landmarks }
    }

    /// Looks up a landmark by its canonical identifier.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&AnatomicalLandmark> {
        self.landmarks.iter().find(|lm| lm.name == name)
    }
}

/// A single STAR-inspired sparse local pose-corrective rule tied to one joint
/// flexion axis and only the mesh vertices near that joint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarSparseCorrectiveRule {
    /// Index into the caller's joint rotation slice.
    pub joint_index: u16,
    /// Local joint axis along which flexion activates this corrective.
    pub axis_local: Vec3,
    /// Signed flexion angle (radians) corresponding to full activation (`1.0`).
    pub trigger_angle_rad: f32,
    /// Indices of mesh vertices local to the flexing joint.
    pub affected_vertices: Vec<u32>,
    /// Per-vertex corrective offsets corresponding 1:1 with `affected_vertices`.
    pub sparse_deltas: Vec<Vec3>,
}

impl StarSparseCorrectiveRule {
    /// Returns `true` when axis, trigger angle, vertex pairings, and deltas are
    /// well-formed and finite.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.axis_local.is_finite()
            && self.axis_local.length_squared() > 1e-8
            && self.trigger_angle_rad.is_finite()
            && self.trigger_angle_rad.abs() > 1e-6
            && self.affected_vertices.len() == self.sparse_deltas.len()
            && self.sparse_deltas.iter().all(|d| d.is_finite())
    }

    /// Computes the smooth activation weight in `[0.0, 1.0]` for `joint_rotation`
    /// using double-cover-safe swing-twist projection onto `axis_local`.
    #[must_use]
    pub fn activation(&self, joint_rotation: Quat) -> f32 {
        if !self.axis_local.is_finite()
            || !self.trigger_angle_rad.is_finite()
            || self.trigger_angle_rad.abs() <= 1e-6
            || !joint_rotation.is_finite()
        {
            return 0.0;
        }
        let axis_len_sq = self.axis_local.length_squared();
        let q_len_sq = joint_rotation.length_squared();
        if axis_len_sq <= 1e-8 || q_len_sq <= 1e-8 {
            return 0.0;
        }

        let axis = self.axis_local * axis_len_sq.sqrt().recip();
        let mut q = joint_rotation * q_len_sq.sqrt().recip();
        // Canonicalize quaternion hemisphere so q and -q yield identical activation.
        if q.w < 0.0 {
            q = -q;
        }

        let q_vec = Vec3::new(q.x, q.y, q.z);
        let twist_proj = q_vec.dot(axis);
        let twist_angle = 2.0 * twist_proj.atan2(q.w);
        let ratio = twist_angle / self.trigger_angle_rad;
        if ratio <= 0.0 || !ratio.is_finite() {
            return 0.0;
        }
        smoothstep01(ratio)
    }
}

/// Evaluates a collection of [`StarSparseCorrectiveRule`]s into a vertex delta
/// buffer without storing or iterating over dense full-mesh corrective bases.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StarSparsePoseCorrective {
    /// Sparse per-joint corrective rules.
    pub rules: Vec<StarSparseCorrectiveRule>,
}

impl StarSparsePoseCorrective {
    /// Creates a new sparse corrective evaluator from `rules`.
    #[must_use]
    pub fn new(rules: Vec<StarSparseCorrectiveRule>) -> Self {
        Self { rules }
    }

    /// Returns the total number of stored `(vertex_index, delta)` sparse entries
    /// across all rules.
    #[must_use]
    pub fn total_sparse_entries(&self) -> usize {
        self.rules
            .iter()
            .map(|r| r.affected_vertices.len().min(r.sparse_deltas.len()))
            .sum()
    }

    /// Clears `out_vertex_deltas` to [`Vec3::ZERO`] and evaluates all active
    /// sparse rules into their local `affected_vertices` indices.
    pub fn evaluate_into(&self, joint_rotations: &[Quat], out_vertex_deltas: &mut [Vec3]) {
        out_vertex_deltas.fill(Vec3::ZERO);
        self.accumulate_into(joint_rotations, out_vertex_deltas);
    }

    /// Accumulates active sparse rule deltas into `out_vertex_deltas` in
    /// O(active sparse entries) time, leaving every untouched vertex slot
    /// completely unmodified.
    pub fn accumulate_into(&self, joint_rotations: &[Quat], out_vertex_deltas: &mut [Vec3]) {
        for rule in &self.rules {
            let Some(&joint_rot) = joint_rotations.get(usize::from(rule.joint_index)) else {
                continue;
            };
            let weight = rule.activation(joint_rot);
            if weight <= 1e-6 {
                continue;
            }
            for (&v_idx, &delta) in rule.affected_vertices.iter().zip(rule.sparse_deltas.iter()) {
                if !delta.is_finite() {
                    continue;
                }
                if let Some(slot) = out_vertex_deltas.get_mut(v_idx as usize) {
                    *slot += delta * weight;
                }
            }
        }
    }
}

/// Canonical humanoid bone segments used by [`AnatomicalBodySegmentDeformer`]
/// for bone-axis length scaling and perpendicular cross-section soft tissue morphing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BodyBoneSegment {
    /// Pelvic girdle from hip pivot line to iliac crest.
    Pelvis = 0,
    /// Lumbar spine and abdominal core.
    LowerSpine = 1,
    /// Thoracic ribcage, pectorals, and latissimus dorsi.
    UpperSpine = 2,
    /// Cervical spine / neck cylinder.
    Neck = 3,
    /// Cranium and jaw (uniformly scaled rigid extremity with subtle cheek fullness).
    Head = 4,
    /// Left clavicle / shoulder girdle (`-X`).
    ClavicleL = 5,
    /// Right clavicle / shoulder girdle (`+X`).
    ClavicleR = 6,
    /// Left upper arm / humerus (`-X`).
    UpperArmL = 7,
    /// Right upper arm / humerus (`+X`).
    UpperArmR = 8,
    /// Left forearm / radius-ulna (`-X`).
    ForearmL = 9,
    /// Right forearm / radius-ulna (`+X`).
    ForearmR = 10,
    /// Left hand (rigid isotropic extremity, `-X`).
    HandL = 11,
    /// Right hand (rigid isotropic extremity, `+X`).
    HandR = 12,
    /// Left thigh / femur (`-X`).
    ThighL = 13,
    /// Right thigh / femur (`+X`).
    ThighR = 14,
    /// Left calf / tibia-fibula (`-X`).
    CalfL = 15,
    /// Right calf / tibia-fibula (`+X`).
    CalfR = 16,
    /// Left foot (rigid isotropic ground-anchored extremity, `-X`).
    FootL = 17,
    /// Right foot (rigid isotropic ground-anchored extremity, `+X`).
    FootR = 18,
}

impl BodyBoneSegment {
    /// Total number of canonical bone segments.
    pub const COUNT: usize = 19;

    /// Ordered table of all canonical bone segments.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Pelvis,
        Self::LowerSpine,
        Self::UpperSpine,
        Self::Neck,
        Self::Head,
        Self::ClavicleL,
        Self::ClavicleR,
        Self::UpperArmL,
        Self::UpperArmR,
        Self::ForearmL,
        Self::ForearmR,
        Self::HandL,
        Self::HandR,
        Self::ThighL,
        Self::ThighR,
        Self::CalfL,
        Self::CalfR,
        Self::FootL,
        Self::FootR,
    ];

    /// Array index in `[0, Self::COUNT)`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns `true` for rigid extremity segments (`Head`, `HandL/R`, `FootL/R`)
    /// whose aspect ratios must be preserved under bone-length scaling.
    #[must_use]
    pub const fn is_rigid_extremity(self) -> bool {
        matches!(
            self,
            Self::Head | Self::HandL | Self::HandR | Self::FootL | Self::FootR
        )
    }
}

/// Rest-pose specification of one bone segment in Y-up character-local meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoneSegmentSpec {
    /// Segment identifier.
    pub id: BodyBoneSegment,
    /// Optional parent segment in the kinematic hierarchy.
    pub parent: Option<BodyBoneSegment>,
    /// Proximal joint endpoint in rest space (meters).
    pub start: Vec3,
    /// Distal joint endpoint in rest space (meters).
    pub end: Vec3,
    /// Characteristic capsule radius (meters) governing soft-skinning falloff.
    pub radius_m: f32,
    /// If `true`, scales isotropically without axial stretching.
    pub rigid_extremity: bool,
}

#[derive(Debug, Clone, Copy)]
struct DeformSegmentFrame {
    id: BodyBoneSegment,
    ref_start: Vec3,
    ref_axis: Vec3,
    ref_len: f32,
    ref_fwd: Vec3,
    ref_lat: Vec3,
    ref_pivot: Vec3,
    tgt_start: Vec3,
    tgt_axis: Vec3,
    tgt_len: f32,
    tgt_fwd: Vec3,
    tgt_lat: Vec3,
    tgt_pivot: Vec3,
    rot: Quat,
    radius_m: f32,
    mid_x: f32,
    rigid_scale: f32,
}

#[derive(Debug, Clone, Copy)]
struct SoftTissueParams {
    chest_ratio: f32,
    waist_ratio: f32,
    hips_ratio: f32,
    bone_delta: f32,
    bone_robustness: f32,
    muscle_delta: f32,
    muscle_mass: f32,
    fat_delta: f32,
    fat_pos: f32,
    sex_spectrum: f32,
    sex_delta: f32,
    male_sculpt_delta: f32,
    female_origin: f32,
    ribcage_ratio: f32,
    abdominal_distension: f32,
    neck_scale: f32,
    torso_hip_y: f32,
    torso_span_y: f32,
    s_hand: f32,
    s_foot: f32,
    /// Radius change implied by the chest/waist/hip tape (meters, `dC / 2pi`).
    d_chest_r: f32,
    d_waist_r: f32,
    d_hips_r: f32,
    /// Trunk capsule radius (meters) that scales fat/muscle-only thickness.
    torso_r: f32,
    /// Which soft-tissue model the evaluator applies.
    model: SoftTissueModel,
}

/// How [`AnatomicalBodySegmentDeformer`] grows soft tissue (fat and muscle).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SoftTissueModel {
    /// Original model: every segment scales its cross-section about its own
    /// bone axis. Neighbouring segments scale about different centre lines,
    /// so where they blend (pelvis to thigh, chest to arm) the surface bulges
    /// or shelves on heavy builds. Kept for comparison renders.
    LegacyRadialScale,
    /// One continuous subcutaneous layer: fat and muscle are a thickness in
    /// meters added along the surface normal. Tape-measure changes map exactly
    /// to thickness (`dC / 2pi`), depots (belly, flanks, hips, glutes, arms,
    /// thighs, bust) redistribute that thickness around the body, and limb
    /// roots inherit the torso layer so joints stay smooth.
    #[default]
    SurfaceLayer,
}

#[inline]
fn smooth_bell(t: f32, center: f32, half_width: f32) -> f32 {
    if half_width <= 1e-6 {
        return 0.0;
    }
    let d = ((t - center).abs() / half_width).clamp(0.0, 1.0);
    1.0 - smoothstep01(d)
}

#[inline]
fn segment_perp_basis(axis: Vec3) -> (Vec3, Vec3) {
    let ref_fwd = if axis.dot(Vec3::Z).abs() < 0.9 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let fwd = (ref_fwd - axis * ref_fwd.dot(axis)).normalize_or(Vec3::Z);
    let lat = axis.cross(fwd).normalize_or(Vec3::X);
    (fwd, lat)
}

/// Bone-axis, segment-local anatomical mesh deformer.
///
/// Replaces global XYZ sine-wave warping with smooth 4-bone capsule skinning:
/// - Scales skeletal bone lengths along bone axes (`height`, `inseam`, `arm_length`)
///   while preserving rigid aspect ratios on `Head`, `HandL/R`, and `FootL/R`
/// - Anchors foot soles strictly to `y = 0.0` and maps cranial vertex cleanly to
///   `height_cm * 0.01`
/// - Expands perpendicular radial cross-sections independently for subcutaneous
///   adipose depots (`body_fat`) and skeletal muscle bellies (`muscle_mass`)
/// - Recomputes smooth normals via the tangent-frame Jacobian of the blended field
///   (or area-weighted triangle normals in [`Self::deform_indexed_mesh`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnatomicalBodySegmentDeformer {
    /// Reference anthropometric measurements matching the undeformed input mesh.
    pub reference_measurements: BodyMeasurements,
    /// Reference phenotype parameters matching the undeformed input mesh.
    pub reference_phenotype: AnatomicalPhenotypeParams,
    /// Rest-pose arm abduction angle below horizontal (`0.0` = T-pose, `84.0` = hanging arms).
    pub arm_abduction_deg: f32,
    /// Canonical 19-segment rest skeleton (`BodyBoneSegment::ALL` order).
    pub segments: [BoneSegmentSpec; BodyBoneSegment::COUNT],
}

impl Default for AnatomicalBodySegmentDeformer {
    fn default() -> Self {
        Self::new(
            BodyMeasurements::default(),
            AnatomicalPhenotypeParams::default(),
        )
    }
}

impl AnatomicalBodySegmentDeformer {
    /// Builds a canonical T-pose deformer calibrated to `reference_measurements`
    /// and `reference_phenotype`.
    #[must_use]
    pub fn new(
        reference_measurements: BodyMeasurements,
        reference_phenotype: AnatomicalPhenotypeParams,
    ) -> Self {
        Self::with_arm_abduction_deg(reference_measurements, reference_phenotype, 0.0)
    }

    /// Builds a canonical deformer with arms pitched downward below horizontal by
    /// `arm_abduction_deg` (`0.0` = T-pose, `30.0` = A-pose, `84.0` = relaxed hanging arms).
    #[must_use]
    pub fn with_arm_abduction_deg(
        reference_measurements: BodyMeasurements,
        reference_phenotype: AnatomicalPhenotypeParams,
        arm_abduction_deg: f32,
    ) -> Self {
        let ref_p = reference_phenotype.clamped();
        let ref_m = sanitize_measurements(&reference_measurements);
        let drop_deg = sanitize_range(arm_abduction_deg, 0.0, -30.0, 90.0);
        let segments = build_canonical_segments(&ref_m, &ref_p, drop_deg);
        Self {
            reference_measurements: ref_m,
            reference_phenotype: ref_p,
            arm_abduction_deg: drop_deg,
            segments,
        }
    }

    /// Builds a deformer using caller-supplied rest-pose bone segments.
    #[must_use]
    pub fn from_segments(
        reference_measurements: BodyMeasurements,
        reference_phenotype: AnatomicalPhenotypeParams,
        segments: [BoneSegmentSpec; BodyBoneSegment::COUNT],
    ) -> Self {
        Self {
            reference_measurements: sanitize_measurements(&reference_measurements),
            reference_phenotype: reference_phenotype.clamped(),
            arm_abduction_deg: 0.0,
            segments,
        }
    }

    /// Deforms `positions` and recomputes smooth `normals` using bone-axis length
    /// scaling and segment-local perpendicular adipose/muscle cross-section shaping.
    ///
    /// Returns `(deformed_positions, deformed_normals)`. Guaranteed finite outputs
    /// even if callers supply extreme or non-finite parameters.
    #[must_use]
    pub fn deform_mesh(
        &self,
        positions: &[Vec3],
        normals: &[Vec3],
        params: &AnatomicalPhenotypeParams,
        meas: &BodyMeasurements,
    ) -> (Vec<Vec3>, Vec<Vec3>) {
        self.deform_mesh_with_model(positions, normals, params, meas, SoftTissueModel::default())
    }

    /// [`Self::deform_mesh`] with an explicit [`SoftTissueModel`].
    #[must_use]
    pub fn deform_mesh_with_model(
        &self,
        positions: &[Vec3],
        normals: &[Vec3],
        params: &AnatomicalPhenotypeParams,
        meas: &BodyMeasurements,
        model: SoftTissueModel,
    ) -> (Vec<Vec3>, Vec<Vec3>) {
        if positions.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let (frames, tissue) = self.build_runtime_frames(params, meas, model);
        let mut out_pos = Vec::with_capacity(positions.len());
        let mut out_nrm = Vec::with_capacity(positions.len());

        let eps = 1.0e-3_f32;
        for (idx, &p_raw) in positions.iter().enumerate() {
            let p = if p_raw.is_finite() { p_raw } else { Vec3::ZERO };
            let n_in = normals
                .get(idx)
                .copied()
                .filter(|n| n.is_finite() && n.length_squared() > 1e-10)
                .map(Vec3::normalize)
                .unwrap_or(Vec3::Y);

            let weights = self.compute_top4_weights(p, &frames);
            let layer = if model == SoftTissueModel::SurfaceLayer {
                n_in * layer_thickness(p, n_in, &weights, &frames, &tissue)
            } else {
                Vec3::ZERO
            };
            let p = p + layer;
            let p_out = eval_weighted_point(p, &weights, &frames, &tissue);
            let safe_p = if p_out.is_finite() { p_out } else { p };

            // Tangent-frame Jacobian recomputes smooth normals without needing indices
            // while holding the vertex's skinning weights fixed for noise-free derivatives.
            let ref_up = if n_in.dot(Vec3::Y).abs() < 0.9 {
                Vec3::Y
            } else {
                Vec3::X
            };
            let t1 = (ref_up - n_in * ref_up.dot(n_in)).normalize_or(Vec3::X);
            let t2 = n_in.cross(t1).normalize_or(Vec3::Z);

            let dp1 = eval_weighted_point(p + t1 * eps, &weights, &frames, &tissue) - safe_p;
            let dp2 = eval_weighted_point(p + t2 * eps, &weights, &frames, &tissue) - safe_p;
            let n_raw = dp1.cross(dp2);
            let n_out = if n_raw.is_finite() && n_raw.length_squared() > 1e-14 {
                n_raw.normalize()
            } else {
                n_in
            };

            out_pos.push(safe_p);
            out_nrm.push(n_out);
        }

        (out_pos, out_nrm)
    }

    /// Deforms an indexed triangle mesh and recomputes area-weighted smooth vertex
    /// normals directly from triangle connectivity.
    #[must_use]
    pub fn deform_indexed_mesh(
        &self,
        positions: &[Vec3],
        indices: &[u32],
        params: &AnatomicalPhenotypeParams,
        meas: &BodyMeasurements,
    ) -> (Vec<Vec3>, Vec<Vec3>) {
        self.deform_indexed_mesh_with_model(positions, indices, params, meas, SoftTissueModel::default())
    }

    /// [`Self::deform_indexed_mesh`] with an explicit [`SoftTissueModel`].
    ///
    /// With [`SoftTissueModel::SurfaceLayer`] the layer thickness is also
    /// smoothed over the mesh (three Laplacian passes), so depots fade into
    /// each other without ridges even on coarse meshes.
    #[must_use]
    pub fn deform_indexed_mesh_with_model(
        &self,
        positions: &[Vec3],
        indices: &[u32],
        params: &AnatomicalPhenotypeParams,
        meas: &BodyMeasurements,
        model: SoftTissueModel,
    ) -> (Vec<Vec3>, Vec<Vec3>) {
        if positions.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let (frames, tissue) = self.build_runtime_frames(params, meas, model);
        let clean: Vec<Vec3> = positions
            .iter()
            .map(|p| if p.is_finite() { *p } else { Vec3::ZERO })
            .collect();
        let weights: Vec<[(usize, f32); 4]> = clean
            .iter()
            .map(|&p| self.compute_top4_weights(p, &frames))
            .collect();
        let mut out_pos = Vec::with_capacity(positions.len());
        if model == SoftTissueModel::SurfaceLayer {
            let ref_n = area_weighted_normals(&clean, indices);
            let mut thick: Vec<f32> = clean
                .iter()
                .zip(ref_n.iter())
                .zip(weights.iter())
                .map(|((&p, &n), w)| layer_thickness(p, n, w, &frames, &tissue))
                .collect();
            smooth_scalar_on_mesh(&mut thick, indices, 3);
            for (i, &p) in clean.iter().enumerate() {
                let q = p + ref_n[i] * thick[i];
                let p_out = eval_weighted_point(q, &weights[i], &frames, &tissue);
                out_pos.push(if p_out.is_finite() { p_out } else { p });
            }
        } else {
            for (i, &p) in clean.iter().enumerate() {
                let p_out = eval_weighted_point(p, &weights[i], &frames, &tissue);
                out_pos.push(if p_out.is_finite() { p_out } else { p });
            }
        }

        let mut accum = vec![Vec3::ZERO; out_pos.len()];
        for tri in indices.chunks_exact(3) {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 < out_pos.len() && i1 < out_pos.len() && i2 < out_pos.len() {
                let fnrm = (out_pos[i1] - out_pos[i0]).cross(out_pos[i2] - out_pos[i0]);
                if fnrm.is_finite() {
                    accum[i0] += fnrm;
                    accum[i1] += fnrm;
                    accum[i2] += fnrm;
                }
            }
        }
        let out_nrm = accum
            .into_iter()
            .map(|n| {
                if n.is_finite() && n.length_squared() > 1e-14 {
                    n.normalize()
                } else {
                    Vec3::Y
                }
            })
            .collect();
        (out_pos, out_nrm)
    }

    fn build_runtime_frames(
        &self,
        params: &AnatomicalPhenotypeParams,
        meas: &BodyMeasurements,
        model: SoftTissueModel,
    ) -> ([DeformSegmentFrame; BodyBoneSegment::COUNT], SoftTissueParams) {
        let p = params.clamped();
        let ref_p = self.reference_phenotype.clamped();
        let ref_m = sanitize_measurements(&self.reference_measurements);
        let m = sanitize_measurements(meas);

        let ref_h = ref_m.height_cm * 0.01;
        let tgt_h = m.height_cm * 0.01;
        let ref_inseam = ref_m.inseam_cm * 0.01;
        let tgt_inseam = (m.inseam_cm * 0.01).clamp(tgt_h * 0.28, tgt_h * 0.56);
        let ref_arm = ref_m.arm_length_cm * 0.01;
        let tgt_arm = (m.arm_length_cm * 0.01).clamp(tgt_h * 0.20, tgt_h * 0.45);
        let ref_half_sh = ref_m.shoulder_width_cm * 0.005;
        let tgt_half_sh = m.shoulder_width_cm * 0.005;

        let chest_ratio = (m.chest_cm / ref_m.chest_cm.max(1.0)).clamp(0.55, 1.85);
        let waist_ratio = (m.waist_cm / ref_m.waist_cm.max(1.0)).clamp(0.55, 1.85);
        let hips_ratio = (m.hips_cm / ref_m.hips_cm.max(1.0)).clamp(0.55, 1.85);

        let bone_delta = p.bone_frame_robustness - ref_p.bone_frame_robustness;
        let muscle_delta = p.muscle_mass - ref_p.muscle_mass;
        let fat_delta = p.body_fat - ref_p.body_fat;
        let fat_pos = fat_delta.max(0.0);
        let sex_delta = p.sex_spectrum - ref_p.sex_spectrum;
        let male_sculpt = smootherstep01((p.sex_spectrum - 0.5) / 0.5);
        let ref_male_sculpt = smootherstep01((ref_p.sex_spectrum - 0.5) / 0.5);
        let male_sculpt_delta = (male_sculpt - ref_male_sculpt).max(0.0);
        let female_origin = smootherstep01((0.55 - ref_p.sex_spectrum) / 0.45);
        let ribcage_ratio = (p.ribcage_depth / ref_p.ribcage_depth.max(0.2)).clamp(0.70, 1.40);
        let neck_scale = (1.0
            + 0.14 * muscle_delta
            + 0.12 * fat_delta
            + 0.10 * bone_delta
            + 0.06 * sex_delta
            + 0.06 * male_sculpt_delta)
            .clamp(0.70, 1.48);

        let torso_hip_y = self.segments[BodyBoneSegment::Pelvis.index()].start.y;
        let torso_neck_base_y = self.segments[BodyBoneSegment::UpperSpine.index()].end.y;
        let torso_span_y = (torso_neck_base_y - torso_hip_y).max(0.25);

        let ref_head_h = ref_h * AgeLifecycleStage::head_to_height_ratio(ref_p.age_years);
        let tgt_head_h = tgt_h * AgeLifecycleStage::head_to_height_ratio(p.age_years);
        let s_head = (tgt_head_h / ref_head_h.max(0.05)).clamp(0.65, 1.35);
        let s_hand = (0.90 + 0.10 * (tgt_h / ref_h.max(0.5)) + 0.08 * bone_delta).clamp(0.75, 1.25);
        let s_foot = (0.90 + 0.10 * (tgt_h / ref_h.max(0.5)) + 0.07 * bone_delta).clamp(0.75, 1.25);

        // Build target skeleton preserving exact standing height (0.0 -> tgt_h),
        // rigid head/hand/foot isotropic scales, and ground-anchored feet.
        let tgt_segs = build_target_segments(
            &ref_m,
            &ref_p,
            &m,
            &p,
            self.arm_abduction_deg,
            s_head,
            s_hand,
            s_foot,
            tgt_h,
            tgt_inseam,
            tgt_arm,
            tgt_half_sh,
            ref_h,
            ref_inseam,
            ref_arm,
            ref_half_sh,
        );

        let mut frames = [DeformSegmentFrame {
            id: BodyBoneSegment::Pelvis,
            ref_start: Vec3::ZERO,
            ref_axis: Vec3::Y,
            ref_len: 1.0,
            ref_fwd: Vec3::Z,
            ref_lat: Vec3::X,
            ref_pivot: Vec3::ZERO,
            tgt_start: Vec3::ZERO,
            tgt_axis: Vec3::Y,
            tgt_len: 1.0,
            tgt_fwd: Vec3::Z,
            tgt_lat: Vec3::X,
            tgt_pivot: Vec3::ZERO,
            rot: Quat::IDENTITY,
            radius_m: 0.1,
            mid_x: 0.0,
            rigid_scale: 1.0,
        }; BodyBoneSegment::COUNT];

        for (i, ref_seg) in self.segments.iter().enumerate() {
            let tgt_seg = tgt_segs[i];
            let ref_delta = ref_seg.end - ref_seg.start;
            let ref_len = ref_delta.length().max(1e-5);
            let ref_axis = ref_delta / ref_len;

            let tgt_delta = tgt_seg.end - tgt_seg.start;
            let tgt_len = tgt_delta.length().max(1e-5);
            let tgt_axis = tgt_delta / tgt_len;

            let rot = Quat::from_rotation_arc(ref_axis, tgt_axis);
            let (ref_fwd, ref_lat) = segment_perp_basis(ref_axis);
            let tgt_fwd = (rot * ref_fwd).normalize_or(Vec3::Z);
            let tgt_lat = (rot * ref_lat).normalize_or(Vec3::X);

            let (ref_pivot, tgt_pivot, rigid_scale) = match ref_seg.id {
                BodyBoneSegment::Head => (ref_seg.start, tgt_seg.start, s_head),
                BodyBoneSegment::HandL | BodyBoneSegment::HandR => {
                    (ref_seg.start, tgt_seg.start, s_hand)
                }
                BodyBoneSegment::FootL | BodyBoneSegment::FootR => (
                    Vec3::new(ref_seg.start.x, 0.0, ref_seg.start.z),
                    Vec3::new(tgt_seg.start.x, 0.0, tgt_seg.start.z),
                    s_foot,
                ),
                _ => (ref_seg.start, tgt_seg.start, 1.0),
            };

            let mid_x = 0.5 * (ref_seg.start.x + ref_seg.end.x);
            frames[i] = DeformSegmentFrame {
                id: ref_seg.id,
                ref_start: ref_seg.start,
                ref_axis,
                ref_len,
                ref_fwd,
                ref_lat,
                ref_pivot,
                tgt_start: tgt_seg.start,
                tgt_axis,
                tgt_len,
                tgt_fwd,
                tgt_lat,
                tgt_pivot,
                rot,
                radius_m: ref_seg.radius_m.max(0.015),
                mid_x,
                rigid_scale,
            };
        }

        let tissue = SoftTissueParams {
            chest_ratio,
            waist_ratio,
            hips_ratio,
            bone_delta,
            bone_robustness: p.bone_frame_robustness,
            muscle_delta,
            muscle_mass: p.muscle_mass,
            fat_delta,
            fat_pos,
            sex_spectrum: p.sex_spectrum,
            sex_delta,
            male_sculpt_delta,
            female_origin,
            ribcage_ratio,
            abdominal_distension: (p.abdominal_distension - ref_p.abdominal_distension)
                .clamp(-1.0, 1.0),
            neck_scale,
            torso_hip_y,
            torso_span_y,
            s_hand,
            s_foot,
            d_chest_r: (m.chest_cm - ref_m.chest_cm) * 0.01 / std::f32::consts::TAU,
            d_waist_r: (m.waist_cm - ref_m.waist_cm) * 0.01 / std::f32::consts::TAU,
            d_hips_r: (m.hips_cm - ref_m.hips_cm) * 0.01 / std::f32::consts::TAU,
            torso_r: self.segments[BodyBoneSegment::Pelvis.index()].radius_m,
            model,
        };

        (frames, tissue)
    }

    fn compute_top4_weights(
        &self,
        p: Vec3,
        frames: &[DeformSegmentFrame; BodyBoneSegment::COUNT],
    ) -> [(usize, f32); 4] {
        // Store (index, normalized_dist_sq) sorted ascending for the closest 4 bones.
        let mut best: [(usize, f32); 4] = [(0, f32::INFINITY); 4];
        let side_ramp = smoothstep01(p.x.abs() / 0.045);

        for (i, frame) in frames.iter().enumerate() {
            let rel = p - frame.ref_start;
            let t = (rel.dot(frame.ref_axis) / frame.ref_len).clamp(0.0, 1.0);
            let mut closest = frame.ref_start + frame.ref_axis * (t * frame.ref_len);
            if matches!(frame.id, BodyBoneSegment::FootL | BodyBoneSegment::FootR) {
                // Measure foot skinning from the low sole-heel line so heel vertices at y=0
                // remain solidly owned by the rigid foot instead of drifting onto the calf.
                let heel = Vec3::new(frame.ref_pivot.x, 0.025, frame.ref_pivot.z - 0.025);
                let toe = Vec3::new(frame.ref_pivot.x, 0.020, frame.ref_pivot.z + 0.195);
                let ft_d = toe - heel;
                let ft_l2 = ft_d.length_squared().max(1e-6);
                let ft_t = ((p - heel).dot(ft_d) / ft_l2).clamp(0.0, 1.0);
                let sole_closest = heel + ft_d * ft_t;
                if (p - sole_closest).length_squared() < (p - closest).length_squared() {
                    closest = sole_closest;
                }
            }
            let mut dist = (p - closest).length();

            // Prevent left/right limb cross-talk while staying C0-continuous across x = 0.
            if frame.mid_x.abs() > 0.03 && p.x * frame.mid_x < 0.0 {
                dist *= 1.0 + 1.35 * side_ramp;
            }
            // Keep hand/foot rigid regions sharply isolated from adjacent wrist/ankle pull.
            let nd = dist / frame.radius_m;
            let nd_sq = nd * nd;

            if nd_sq < best[3].1 {
                best[3] = (i, nd_sq);
                let mut k = 3;
                while k > 0 && best[k].1 < best[k - 1].1 {
                    best.swap(k, k - 1);
                    k -= 1;
                }
            }
        }

        // Convert to smooth Gaussian weights anchored to minimum distance to avoid underflow.
        const SHARPNESS: f32 = 4.5;
        let min_d2 = best[0].1;
        let mut out = [(best[0].0, 1.0_f32), (0, 0.0), (0, 0.0), (0, 0.0)];
        let mut sum = 0.0_f32;
        for (slot, &(idx, d2)) in out.iter_mut().zip(best.iter()) {
            let w = if d2.is_finite() {
                (-(SHARPNESS * (d2 - min_d2))).exp()
            } else {
                0.0
            };
            *slot = (idx, w);
            sum += w;
        }
        if sum > 1e-12 && sum.is_finite() {
            let inv = 1.0 / sum;
            for slot in &mut out {
                slot.1 *= inv;
            }
        } else {
            out = [(best[0].0, 1.0), (0, 0.0), (0, 0.0), (0, 0.0)];
        }
        out
    }
}

fn sanitize_measurements(m: &BodyMeasurements) -> BodyMeasurements {
    let d = BodyMeasurements::default();
    let height_cm = sanitize_range(m.height_cm, d.height_cm, 50.0, 250.0);
    BodyMeasurements {
        height_cm,
        chest_cm: sanitize_range(m.chest_cm, d.chest_cm, 38.0, 220.0),
        waist_cm: sanitize_range(m.waist_cm, d.waist_cm, 30.0, 210.0),
        hips_cm: sanitize_range(m.hips_cm, d.hips_cm, 40.0, 230.0),
        inseam_cm: sanitize_range(m.inseam_cm, d.inseam_cm, height_cm * 0.28, height_cm * 0.56),
        shoulder_width_cm: sanitize_range(m.shoulder_width_cm, d.shoulder_width_cm, 16.0, 90.0),
        arm_length_cm: sanitize_range(
            m.arm_length_cm,
            d.arm_length_cm,
            height_cm * 0.20,
            height_cm * 0.45,
        ),
    }
}

fn build_canonical_segments(
    ref_m: &BodyMeasurements,
    ref_p: &AnatomicalPhenotypeParams,
    arm_drop_deg: f32,
) -> [BoneSegmentSpec; BodyBoneSegment::COUNT] {
    let h = ref_m.height_cm * 0.01;
    let inseam = ref_m.inseam_cm * 0.01;
    let arm = ref_m.arm_length_cm * 0.01;
    let half_sh = ref_m.shoulder_width_cm * 0.005;
    let head_h = h * AgeLifecycleStage::head_to_height_ratio(ref_p.age_years);

    let chin_y = (h - head_h).max(inseam + 0.18 * h);
    let neck_len = (head_h * 0.34).min(0.078 * h);
    let neck_base_y = (chin_y - neck_len).max(inseam + 0.12 * h);
    let shoulder_y = neck_base_y - 0.018 * h;
    let hip_y = inseam + 0.025 * h;
    let pelvis_top_y = inseam + 0.105 * h;
    let t12_y = pelvis_top_y + (neck_base_y - pelvis_top_y) * 0.38;
    let ankle_y = (0.043 * h).clamp(0.025, 0.11);
    let knee_y = ankle_y + (hip_y - ankle_y) * 0.515;

    let hip_x = (ref_m.hips_cm * 0.01 * 0.168 * 0.56).max(0.05);
    let ankle_x = hip_x * 0.90;
    let clav_start_x = 0.025 * (h / 1.75);
    let sh_jx = (half_sh * 0.86).max(clav_start_x + 0.05);
    let upper_arm_len = arm * 0.53;
    let forearm_len = arm * 0.47;
    let hand_len = (0.108 * h).clamp(0.14, 0.24);

    let (drop_sin, drop_cos) = arm_drop_deg.to_radians().sin_cos();
    let dir_l = Vec3::new(-drop_cos, -drop_sin, 0.0);
    let dir_r = Vec3::new(drop_cos, -drop_sin, 0.0);

    let sh_l = Vec3::new(-sh_jx, shoulder_y, 0.0);
    let sh_r = Vec3::new(sh_jx, shoulder_y, 0.0);
    let el_l = sh_l + dir_l * upper_arm_len;
    let el_r = sh_r + dir_r * upper_arm_len;
    let wr_l = el_l + dir_l * forearm_len;
    let wr_r = el_r + dir_r * forearm_len;
    let hd_l = wr_l + dir_l * hand_len;
    let hd_r = wr_r + dir_r * hand_len;

    let chest_r = (ref_m.chest_cm * 0.01 / std::f32::consts::TAU).max(0.08);
    let waist_r = (ref_m.waist_cm * 0.01 / std::f32::consts::TAU).max(0.07);
    let _hip_r = (ref_m.hips_cm * 0.01 / std::f32::consts::TAU).max(0.08);
    // Shared spine capsule radius ensures UpperSpine/Pelvis don't starve LowerSpine at the waist.
    let torso_r = 0.5 * (waist_r + chest_r);
    let s = h / 1.75;

    [
        BoneSegmentSpec {
            id: BodyBoneSegment::Pelvis,
            parent: None,
            start: Vec3::new(0.0, hip_y, 0.0),
            end: Vec3::new(0.0, pelvis_top_y, 0.0),
            radius_m: torso_r,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::LowerSpine,
            parent: Some(BodyBoneSegment::Pelvis),
            start: Vec3::new(0.0, pelvis_top_y, 0.0),
            end: Vec3::new(0.0, t12_y, 0.0),
            radius_m: torso_r,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::UpperSpine,
            parent: Some(BodyBoneSegment::LowerSpine),
            start: Vec3::new(0.0, t12_y, 0.0),
            end: Vec3::new(0.0, neck_base_y, 0.0),
            radius_m: torso_r,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::Neck,
            parent: Some(BodyBoneSegment::UpperSpine),
            start: Vec3::new(0.0, neck_base_y, 0.0),
            end: Vec3::new(0.0, chin_y, 0.0),
            radius_m: 0.056 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::Head,
            parent: Some(BodyBoneSegment::Neck),
            start: Vec3::new(0.0, chin_y, 0.0),
            end: Vec3::new(0.0, h, 0.0),
            radius_m: (head_h * 0.48).max(0.06),
            rigid_extremity: true,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::ClavicleL,
            parent: Some(BodyBoneSegment::UpperSpine),
            start: Vec3::new(-clav_start_x, shoulder_y, 0.0),
            end: sh_l,
            radius_m: 0.068 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::ClavicleR,
            parent: Some(BodyBoneSegment::UpperSpine),
            start: Vec3::new(clav_start_x, shoulder_y, 0.0),
            end: sh_r,
            radius_m: 0.068 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::UpperArmL,
            parent: Some(BodyBoneSegment::ClavicleL),
            start: sh_l,
            end: el_l,
            radius_m: 0.054 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::UpperArmR,
            parent: Some(BodyBoneSegment::ClavicleR),
            start: sh_r,
            end: el_r,
            radius_m: 0.054 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::ForearmL,
            parent: Some(BodyBoneSegment::UpperArmL),
            start: el_l,
            end: wr_l,
            radius_m: 0.042 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::ForearmR,
            parent: Some(BodyBoneSegment::UpperArmR),
            start: el_r,
            end: wr_r,
            radius_m: 0.042 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::HandL,
            parent: Some(BodyBoneSegment::ForearmL),
            start: wr_l,
            end: hd_l,
            radius_m: 0.044 * s,
            rigid_extremity: true,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::HandR,
            parent: Some(BodyBoneSegment::ForearmR),
            start: wr_r,
            end: hd_r,
            radius_m: 0.044 * s,
            rigid_extremity: true,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::ThighL,
            parent: Some(BodyBoneSegment::Pelvis),
            start: Vec3::new(-hip_x, hip_y, 0.0),
            end: Vec3::new(-hip_x * 0.96, knee_y, 0.0),
            radius_m: 0.088 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::ThighR,
            parent: Some(BodyBoneSegment::Pelvis),
            start: Vec3::new(hip_x, hip_y, 0.0),
            end: Vec3::new(hip_x * 0.96, knee_y, 0.0),
            radius_m: 0.088 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::CalfL,
            parent: Some(BodyBoneSegment::ThighL),
            start: Vec3::new(-hip_x * 0.96, knee_y, 0.0),
            end: Vec3::new(-ankle_x, ankle_y, -0.01 * s),
            radius_m: 0.054 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::CalfR,
            parent: Some(BodyBoneSegment::ThighR),
            start: Vec3::new(hip_x * 0.96, knee_y, 0.0),
            end: Vec3::new(ankle_x, ankle_y, -0.01 * s),
            radius_m: 0.054 * s,
            rigid_extremity: false,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::FootL,
            parent: Some(BodyBoneSegment::CalfL),
            start: Vec3::new(-ankle_x, ankle_y, -0.01 * s),
            end: Vec3::new(-ankle_x, 0.018 * s, 0.115 * h),
            radius_m: 0.062 * s,
            rigid_extremity: true,
        },
        BoneSegmentSpec {
            id: BodyBoneSegment::FootR,
            parent: Some(BodyBoneSegment::CalfR),
            start: Vec3::new(ankle_x, ankle_y, -0.01 * s),
            end: Vec3::new(ankle_x, 0.018 * s, 0.115 * h),
            radius_m: 0.062 * s,
            rigid_extremity: true,
        },
    ]
}

#[allow(clippy::too_many_arguments)]
fn build_target_segments(
    ref_m: &BodyMeasurements,
    ref_p: &AnatomicalPhenotypeParams,
    m: &BodyMeasurements,
    p: &AnatomicalPhenotypeParams,
    arm_drop_deg: f32,
    s_head: f32,
    s_hand: f32,
    s_foot: f32,
    tgt_h: f32,
    tgt_inseam: f32,
    tgt_arm: f32,
    tgt_half_sh: f32,
    ref_h: f32,
    ref_inseam: f32,
    _ref_arm: f32,
    _ref_half_sh: f32,
) -> [BoneSegmentSpec; BodyBoneSegment::COUNT] {
    let ref_head_h = ref_h * AgeLifecycleStage::head_to_height_ratio(ref_p.age_years);
    let ref_chin_y = (ref_h - ref_head_h).max(ref_inseam + 0.18 * ref_h);
    let ref_neck_len = (ref_head_h * 0.34).min(0.078 * ref_h);
    let ref_neck_base_y = (ref_chin_y - ref_neck_len).max(ref_inseam + 0.12 * ref_h);
    let ref_shoulder_y = ref_neck_base_y - 0.018 * ref_h;
    let ref_hip_y = ref_inseam + 0.025 * ref_h;
    let ref_pelvis_top_y = ref_inseam + 0.105 * ref_h;
    let ref_t12_y = ref_pelvis_top_y + (ref_neck_base_y - ref_pelvis_top_y) * 0.38;
    let ref_ankle_y = (0.043 * ref_h).clamp(0.025, 0.11);

    let actual_head_h = ref_head_h * s_head;
    let tgt_chin_y = (tgt_h - actual_head_h).max(tgt_inseam + 0.12 * tgt_h);
    let tgt_ankle_y = ref_ankle_y * s_foot;
    let tgt_hip_y = (tgt_inseam + 0.025 * tgt_h).max(tgt_ankle_y + 0.18 * tgt_h);
    let tgt_knee_y = tgt_ankle_y + (tgt_hip_y - tgt_ankle_y) * 0.515;

    let ref_torso_span = (ref_chin_y - ref_hip_y).max(0.20);
    let tgt_torso_span = (tgt_chin_y - tgt_hip_y).max(0.15);
    let torso_scale = tgt_torso_span / ref_torso_span;

    let tgt_pelvis_top_y = tgt_hip_y + (ref_pelvis_top_y - ref_hip_y) * torso_scale;
    let tgt_t12_y = tgt_hip_y + (ref_t12_y - ref_hip_y) * torso_scale;
    let tgt_shoulder_y = tgt_hip_y + (ref_shoulder_y - ref_hip_y) * torso_scale;
    let tgt_neck_base_y = tgt_hip_y + (ref_neck_base_y - ref_hip_y) * torso_scale;

    // Pure sagittal Z shifts for posture_arch & pelvic_tilt keep standing height exact.
    let arch_delta = p.posture_arch - ref_p.posture_arch;
    let z_shift = |elev: f32| -arch_delta * 0.032 * elev * elev;
    let tilt_delta_rad = (p.pelvic_tilt_deg - ref_p.pelvic_tilt_deg).to_radians();
    let pelvis_top_z = (tgt_pelvis_top_y - tgt_hip_y) * tilt_delta_rad.sin() * 0.35;
    let t12_z = z_shift(0.32);
    let neck_base_z = z_shift(0.75);
    let chin_z = z_shift(0.88);
    let head_top_z = z_shift(1.0);

    let hip_sex_bias = 1.0 + 0.06 * (ref_p.sex_spectrum - p.sex_spectrum);
    let tgt_hip_x = (m.hips_cm * 0.01 * 0.168 * 0.56 * hip_sex_bias).max(0.05);
    let tgt_ankle_x = tgt_hip_x * 0.90;
    let tgt_clav_start_x = 0.025 * (tgt_h / 1.75);
    let tgt_sh_jx = (tgt_half_sh * 0.86).max(tgt_clav_start_x + 0.05);

    let (drop_sin, drop_cos) = arm_drop_deg.to_radians().sin_cos();
    let dir_l = Vec3::new(-drop_cos, -drop_sin, 0.0);
    let dir_r = Vec3::new(drop_cos, -drop_sin, 0.0);

    let ref_hand_len = (0.108 * ref_h).clamp(0.14, 0.24);
    let tgt_upper_arm_len = tgt_arm * 0.53;
    let tgt_forearm_len = tgt_arm * 0.47;
    let tgt_hand_len = ref_hand_len * s_hand;

    let sh_l = Vec3::new(-tgt_sh_jx, tgt_shoulder_y, neck_base_z);
    let sh_r = Vec3::new(tgt_sh_jx, tgt_shoulder_y, neck_base_z);
    let el_l = sh_l + dir_l * tgt_upper_arm_len;
    let el_r = sh_r + dir_r * tgt_upper_arm_len;
    let wr_l = el_l + dir_l * tgt_forearm_len;
    let wr_r = el_r + dir_r * tgt_forearm_len;
    let hd_l = wr_l + dir_l * tgt_hand_len;
    let hd_r = wr_r + dir_r * tgt_hand_len;

    let ref_s = ref_h / 1.75;
    let tgt_ankle_z = -0.01 * ref_s * s_foot;
    let foot_end_z = tgt_ankle_z + (0.115 * ref_h + 0.01 * ref_s) * s_foot;

    let mut out = build_canonical_segments(ref_m, ref_p, arm_drop_deg);
    let set = |segs: &mut [BoneSegmentSpec; BodyBoneSegment::COUNT],
               id: BodyBoneSegment,
               start: Vec3,
               end: Vec3| {
        segs[id.index()].start = start;
        segs[id.index()].end = end;
    };

    set(
        &mut out,
        BodyBoneSegment::Pelvis,
        Vec3::new(0.0, tgt_hip_y, 0.0),
        Vec3::new(0.0, tgt_pelvis_top_y, pelvis_top_z),
    );
    set(
        &mut out,
        BodyBoneSegment::LowerSpine,
        Vec3::new(0.0, tgt_pelvis_top_y, pelvis_top_z),
        Vec3::new(0.0, tgt_t12_y, t12_z),
    );
    set(
        &mut out,
        BodyBoneSegment::UpperSpine,
        Vec3::new(0.0, tgt_t12_y, t12_z),
        Vec3::new(0.0, tgt_neck_base_y, neck_base_z),
    );
    set(
        &mut out,
        BodyBoneSegment::Neck,
        Vec3::new(0.0, tgt_neck_base_y, neck_base_z),
        Vec3::new(0.0, tgt_chin_y, chin_z),
    );
    set(
        &mut out,
        BodyBoneSegment::Head,
        Vec3::new(0.0, tgt_chin_y, chin_z),
        Vec3::new(0.0, tgt_h, head_top_z),
    );
    set(
        &mut out,
        BodyBoneSegment::ClavicleL,
        Vec3::new(-tgt_clav_start_x, tgt_shoulder_y, neck_base_z),
        sh_l,
    );
    set(
        &mut out,
        BodyBoneSegment::ClavicleR,
        Vec3::new(tgt_clav_start_x, tgt_shoulder_y, neck_base_z),
        sh_r,
    );
    set(&mut out, BodyBoneSegment::UpperArmL, sh_l, el_l);
    set(&mut out, BodyBoneSegment::UpperArmR, sh_r, el_r);
    set(&mut out, BodyBoneSegment::ForearmL, el_l, wr_l);
    set(&mut out, BodyBoneSegment::ForearmR, el_r, wr_r);
    set(&mut out, BodyBoneSegment::HandL, wr_l, hd_l);
    set(&mut out, BodyBoneSegment::HandR, wr_r, hd_r);
    set(
        &mut out,
        BodyBoneSegment::ThighL,
        Vec3::new(-tgt_hip_x, tgt_hip_y, 0.0),
        Vec3::new(-tgt_hip_x * 0.96, tgt_knee_y, 0.0),
    );
    set(
        &mut out,
        BodyBoneSegment::ThighR,
        Vec3::new(tgt_hip_x, tgt_hip_y, 0.0),
        Vec3::new(tgt_hip_x * 0.96, tgt_knee_y, 0.0),
    );
    set(
        &mut out,
        BodyBoneSegment::CalfL,
        Vec3::new(-tgt_hip_x * 0.96, tgt_knee_y, 0.0),
        Vec3::new(-tgt_ankle_x, tgt_ankle_y, tgt_ankle_z),
    );
    set(
        &mut out,
        BodyBoneSegment::CalfR,
        Vec3::new(tgt_hip_x * 0.96, tgt_knee_y, 0.0),
        Vec3::new(tgt_ankle_x, tgt_ankle_y, tgt_ankle_z),
    );
    set(
        &mut out,
        BodyBoneSegment::FootL,
        Vec3::new(-tgt_ankle_x, tgt_ankle_y, tgt_ankle_z),
        Vec3::new(-tgt_ankle_x, 0.018 * ref_s * s_foot, foot_end_z),
    );
    set(
        &mut out,
        BodyBoneSegment::FootR,
        Vec3::new(tgt_ankle_x, tgt_ankle_y, tgt_ankle_z),
        Vec3::new(tgt_ankle_x, 0.018 * ref_s * s_foot, foot_end_z),
    );

    out
}

fn eval_weighted_point(
    p: Vec3,
    weights: &[(usize, f32); 4],
    frames: &[DeformSegmentFrame; BodyBoneSegment::COUNT],
    tissue: &SoftTissueParams,
) -> Vec3 {
    let mut accum = Vec3::ZERO;
    for &(seg_idx, w) in weights {
        if w <= 1e-7 {
            continue;
        }
        accum += eval_segment_point(p, &frames[seg_idx], tissue) * w;
    }
    accum
}

fn eval_segment_point(p: Vec3, f: &DeformSegmentFrame, t_p: &SoftTissueParams) -> Vec3 {
    match f.id {
        BodyBoneSegment::HandL
        | BodyBoneSegment::HandR
        | BodyBoneSegment::FootL
        | BodyBoneSegment::FootR => {
            // Rigid isotropic scaling preserves hand/foot aspect ratios exactly.
            let local = p - f.ref_pivot;
            f.tgt_pivot + f.rot * (local * f.rigid_scale)
        }
        BodyBoneSegment::Head => {
            // Rigid isotropic cranial scaling + buccal adipose fullness + C² Gaussian
            // male craniofacial sculpting (supraorbital brow ridge, squared mandibular
            // jaw angle, broader mental chin) when `sex_spectrum > 0.5`.
            let local = p - f.ref_pivot;
            let s_local = local * f.rigid_scale;
            let ax = s_local.dot(f.ref_axis);
            let t_norm = (ax / (f.ref_len * f.rigid_scale).max(1e-5)).clamp(0.0, 1.0);
            let r_vec = s_local - f.ref_axis * ax;
            let c_fwd = r_vec.dot(f.ref_fwd);
            let c_lat = r_vec.dot(f.ref_lat);
            let r = (c_fwd * c_fwd + c_lat * c_lat).sqrt();
            let dir_env = smoothstep01(r / 0.005);
            let fwd_frac = if r > 1e-6 {
                (c_fwd / r).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let lat_abs = if r > 1e-6 {
                (c_lat.abs() / r).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cheek_mask = smooth_bell(t_norm, 0.34, 0.22)
                * smoothstep01((fwd_frac - 0.10) / 0.55)
                * smoothstep01((lat_abs - 0.22) / 0.55)
                * dir_env;
            let cheek_offset = if r > 1e-6 {
                (r_vec / r) * (0.0045 * t_p.fat_delta * cheek_mask * f.rigid_scale)
            } else {
                Vec3::ZERO
            };

            let male_face_offset = if t_p.male_sculpt_delta > 1e-6 && dir_env > 1e-6 {
                let frame_k = (0.75 + 0.25 * t_p.bone_robustness)
                    * t_p.male_sculpt_delta
                    * f.rigid_scale
                    * dir_env;
                let lat_sign_smooth = c_lat / (c_lat * c_lat + 0.014 * 0.014).sqrt();

                // Stronger supraorbital brow ridge (glabella + superciliary arches).
                let brow_mask = gaussian_c2(t_norm, 0.58, 0.068)
                    * gaussian_c2(lat_abs, 0.0, 0.56)
                    * smootherstep01((fwd_frac - 0.32) / 0.45);
                let brow_disp = f.ref_fwd * (0.0055 * frame_k * brow_mask);

                // Squared mandibular jaw angle (gonial flare kept below skull equator).
                let jaw_mask = gaussian_c2(t_norm, 0.23, 0.090)
                    * smootherstep01((lat_abs - 0.34) / 0.46)
                    * smootherstep01((fwd_frac + 0.35) / 0.55);
                let jaw_disp = f.ref_lat * (lat_sign_smooth * 0.0056 * frame_k * jaw_mask)
                    + f.ref_fwd * (0.0018 * frame_k * jaw_mask);

                // Broader, slightly stronger chin (mental protuberance).
                let chin_mask =
                    gaussian_c2(t_norm, 0.09, 0.055) * smootherstep01((fwd_frac - 0.22) / 0.50);
                let chin_disp = f.ref_lat * (lat_sign_smooth * 0.0040 * frame_k * chin_mask)
                    + f.ref_fwd * (0.0038 * frame_k * chin_mask);

                brow_disp + jaw_disp + chin_disp
            } else {
                Vec3::ZERO
            };

            f.tgt_pivot + f.rot * (s_local + cheek_offset + male_face_offset)
        }
        _ => {
            let rel = p - f.ref_start;
            let s_along = rel.dot(f.ref_axis);
            let t_raw = s_along / f.ref_len;
            let t = t_raw.clamp(0.0, 1.0);
            let r_vec = rel - f.ref_axis * s_along;
            let mut c_fwd = r_vec.dot(f.ref_fwd);
            let c_lat = r_vec.dot(f.ref_lat);
            let r = (c_fwd * c_fwd + c_lat * c_lat).sqrt();
            // Fade directional anisotropy near r = 0 so the field stays differentiable on axis.
            let dir_env = smoothstep01(r / 0.006);
            let fwd_frac = if r > 1e-6 {
                (c_fwd / r).clamp(-1.0, 1.0) * dir_env
            } else {
                0.0
            };
            let lat_abs = if r > 1e-6 {
                (c_lat.abs() / r).clamp(0.0, 1.0) * dir_env
            } else {
                0.0
            };
            let ant = fwd_frac.max(0.0);
            let post = (-fwd_frac).max(0.0);

            // Unified C² torso axial coordinate spanning hip pivot (0.0) to neck base (1.0)
            // so Pelvis, LowerSpine, and UpperSpine share a single continuous iliac/oblique kernel.
            let u_torso = ((p.y - t_p.torso_hip_y) / t_p.torso_span_y).clamp(-0.20, 1.25);
            let hip_to_waist = smootherstep01((u_torso - 0.06) / 0.30);
            let waist_to_chest = smootherstep01((u_torso - 0.32) / 0.44);
            let unified_torso_base = (t_p.hips_ratio * (1.0 - hip_to_waist)
                + t_p.waist_ratio * hip_to_waist)
                * (1.0 - waist_to_chest)
                + t_p.chest_ratio * waist_to_chest;

            // Wider C² Gaussian kernel across Pelvis + LowerSpine eliminates bumpy love-handle shelves.
            let flank_center = 0.28 + 0.08 * t_p.sex_spectrum;
            let flank_sigma = 0.28 + 0.10 * t_p.sex_spectrum;
            let flank_env = gaussian_c2(u_torso, flank_center, flank_sigma)
                * smootherstep01((0.94 - u_torso) / 0.28);
            let lat_soft = smootherstep01(lat_abs / 0.90) * (0.35 + 0.65 * lat_abs);
            let shared_flank_fat = flank_env
                * lat_soft
                * (0.19 * t_p.fat_pos * (1.12 - 0.24 * t_p.sex_spectrum)
                    - 0.04
                        * t_p.muscle_delta.max(0.0)
                        * (1.0 - t_p.fat_pos)
                        * smootherstep01((u_torso - 0.18) / 0.20));
            let shared_belly_env =
                gaussian_c2(u_torso, 0.31, 0.25) * smootherstep01((0.88 - u_torso) / 0.30);
            let shared_belly_fat =
                ant * shared_belly_env * (0.28 * t_p.fat_delta + 0.24 * t_p.abdominal_distension);
            let shared_lower_back = post
                * gaussian_c2(u_torso, 0.28, 0.26)
                * smootherstep01((0.80 - u_torso) / 0.25)
                * (0.11 * t_p.fat_pos);

            let (mut scale_fwd, mut scale_lat) = match f.id {
                BodyBoneSegment::Pelvis => {
                    let base = unified_torso_base + 0.04 * t_p.bone_delta + 0.08 * t_p.fat_delta;
                    let glute = post
                        * gaussian_c2(u_torso, 0.05, 0.16)
                        * (0.08 * t_p.muscle_delta + 0.14 * t_p.fat_pos - 0.04 * t_p.sex_delta);
                    let hip_adipose_low = lat_soft
                        * gaussian_c2(u_torso, 0.04, 0.18)
                        * (0.06 * t_p.fat_pos * (1.0 - t_p.sex_spectrum));
                    (
                        base + glute + shared_belly_fat + shared_lower_back,
                        base + shared_flank_fat + hip_adipose_low,
                    )
                }
                BodyBoneSegment::LowerSpine => {
                    let base = unified_torso_base + 0.08 * t_p.fat_delta;
                    (
                        base + shared_belly_fat + shared_lower_back,
                        base + shared_flank_fat,
                    )
                }
                BodyBoneSegment::UpperSpine => {
                    let chest_mix = smootherstep01(t / 0.60);
                    let base = unified_torso_base + 0.08 * t_p.fat_delta * (1.0 - chest_mix);
                    let neck_blend = smootherstep01((t - 0.85) / 0.15);
                    let lat_v_taper = lat_abs
                        * gaussian_c2(t, 0.70, 0.24)
                        * (0.14 * t_p.muscle_delta + 0.05 * t_p.sex_delta);
                    let ant_env = smootherstep01(ant / 0.22);

                    // Male C² Gaussian pectoral plate sculpting: smoothly flattens female breast
                    // projection and softens the inframammary crease onto the male ribcage contour
                    // without creases or bumps. Strictly 0.0 when `p.sex_spectrum == ref_p.sex_spectrum`.
                    if t_p.male_sculpt_delta > 1e-6 && c_fwd > 0.0 && ant_env > 1e-6 {
                        let lat_plate = (1.0 - 0.30 * lat_abs * lat_abs).clamp(0.58, 1.0);
                        let rib_plate_fwd = (f.radius_m
                            * (0.76 + 0.05 * t_p.muscle_mass + 0.04 * t_p.fat_pos)
                            * lat_plate)
                            .max(0.055);
                        let g_vert = gaussian_c2(t, 0.50, 0.22)
                            * smootherstep01((t - 0.12) / 0.18)
                            * smootherstep01((0.92 - t) / 0.14);
                        let g_lat = gaussian_c2(lat_abs, 0.0, 0.72)
                            * (1.0 - smootherstep01((lat_abs - 0.68) / 0.28));
                        let pec_w = t_p.male_sculpt_delta * g_vert * g_lat * ant_env;

                        // Pull excess anterior breast projection smoothly down onto the pectoral plane.
                        let excess = softplus_pos(c_fwd - rib_plate_fwd, 0.008);
                        let flattened = c_fwd - excess * (0.88 * pec_w);

                        // When sculpting from a gynoid reference mesh, fill the recessed
                        // inframammary fold smoothly so no horizontal crease remains under the pec.
                        let under_w = t_p.female_origin
                            * t_p.male_sculpt_delta
                            * gaussian_c2(t, 0.34, 0.08)
                            * g_lat
                            * ant_env;
                        let recess = softplus_pos(rib_plate_fwd * 0.90 - flattened, 0.006);
                        c_fwd = (flattened + recess * (0.70 * under_w)).max(0.0);
                    }

                    let bust_env = 1.0 - smootherstep01((t_p.sex_spectrum - 0.25) / 0.35);
                    let pecs = ant
                        * gaussian_c2(t, 0.68, 0.20)
                        * (0.14 * t_p.muscle_delta
                            + 0.025 * t_p.male_sculpt_delta * t_p.muscle_mass);
                    let bust = ant
                        * gaussian_c2(t, 0.56, 0.20)
                        * (0.14 * t_p.fat_pos * bust_env - 0.08 * t_p.male_sculpt_delta);
                    let upper_back = post
                        * gaussian_c2(t, 0.74, 0.24)
                        * (0.09 * t_p.muscle_delta + 0.07 * t_p.fat_pos);
                    let sf = (base * (0.65 + 0.35 * t_p.ribcage_ratio)
                        + shared_belly_fat
                        + shared_lower_back
                        + pecs
                        + bust
                        + upper_back)
                        * (1.0 - neck_blend)
                        + t_p.neck_scale * neck_blend;
                    let sl = (base + shared_flank_fat + lat_v_taper) * (1.0 - neck_blend)
                        + t_p.neck_scale * neck_blend;
                    (sf, sl)
                }
                BodyBoneSegment::Neck => {
                    let taper = smootherstep01((t - 0.70) / 0.30);
                    let base_s = 1.0 + (t_p.neck_scale - 1.0) * (1.0 - 0.35 * taper);
                    // Thicker sternocleidomastoid (SCM) bilateral muscular columns on male builds.
                    let scm_lat = gaussian_c2(lat_abs, 0.62, 0.34);
                    let scm_ant = smootherstep01((fwd_frac + 0.25) / 0.65);
                    let scm_vert = 0.65 + 0.35 * gaussian_c2(t, 0.48, 0.38);
                    let scm = t_p.male_sculpt_delta
                        * (0.07 + 0.06 * t_p.muscle_mass + 0.03 * t_p.bone_robustness)
                        * scm_lat
                        * scm_ant
                        * scm_vert
                        * (1.0 - 0.30 * taper);
                    (base_s + scm * 0.45, base_s + scm)
                }
                BodyBoneSegment::ClavicleL | BodyBoneSegment::ClavicleR => {
                    let trap_dir = (c_lat / r.max(1e-6)) * dir_env;
                    let up_lift = if f.id == BodyBoneSegment::ClavicleR {
                        trap_dir.max(0.0)
                    } else {
                        (-trap_dir).max(0.0)
                    };
                    let base = 1.0
                        + 0.14 * t_p.muscle_delta
                        + 0.09 * t_p.fat_delta
                        + 0.08 * t_p.bone_delta;
                    let trap = 0.08 * t_p.muscle_delta * up_lift * smooth_bell(t, 0.38, 0.45);
                    (base, base + trap)
                }
                BodyBoneSegment::UpperArmL | BodyBoneSegment::UpperArmR => {
                    let base = 1.0
                        + 0.28 * (t_p.chest_ratio - 1.0)
                        + 0.26 * t_p.muscle_delta
                        + 0.24 * t_p.fat_delta
                        + 0.08 * t_p.bone_delta;
                    let deltoid = 0.16 * t_p.muscle_delta * smooth_bell(t, 0.16, 0.28);
                    let biceps = 0.12 * t_p.muscle_delta * smooth_bell(t, 0.50, 0.36);
                    let arm_fat = 0.14 * t_p.fat_pos * smooth_bell(t, 0.45, 0.40);
                    let elbow_taper = smoothstep01((t - 0.72) / 0.28);
                    let full = base + deltoid + biceps + arm_fat;
                    let blended = full * (1.0 - 0.25 * elbow_taper) + base * (0.25 * elbow_taper);
                    (blended, blended)
                }
                BodyBoneSegment::ForearmL | BodyBoneSegment::ForearmR => {
                    let base = 1.0
                        + 0.16 * (t_p.chest_ratio - 1.0)
                        + 0.20 * t_p.muscle_delta
                        + 0.14 * t_p.fat_delta
                        + 0.10 * t_p.bone_delta;
                    let brach = 0.10 * t_p.muscle_delta * smooth_bell(t, 0.28, 0.34);
                    let wrist_blend = smoothstep01((t - 0.55) / 0.45);
                    let s = (base + brach) * (1.0 - wrist_blend) + t_p.s_hand * wrist_blend;
                    (s, s)
                }
                BodyBoneSegment::ThighL | BodyBoneSegment::ThighR => {
                    let base = 1.0
                        + 0.40 * (t_p.hips_ratio - 1.0)
                        + 0.22 * t_p.muscle_delta
                        + 0.24 * t_p.fat_delta
                        + 0.06 * t_p.bone_delta;
                    let quads = ant * smooth_bell(t, 0.48, 0.40) * (0.16 * t_p.muscle_delta);
                    let thigh_fat = smooth_bell(t, 0.28, 0.38)
                        * (0.15 * t_p.fat_pos * (1.12 - 0.30 * t_p.sex_spectrum));
                    let knee_taper = smoothstep01((t - 0.75) / 0.25);
                    let sf = (base + quads + thigh_fat) * (1.0 - 0.22 * knee_taper)
                        + base * (0.22 * knee_taper);
                    let sl =
                        (base + thigh_fat) * (1.0 - 0.22 * knee_taper) + base * (0.22 * knee_taper);
                    (sf, sl)
                }
                BodyBoneSegment::CalfL | BodyBoneSegment::CalfR => {
                    let base = 1.0
                        + 0.22 * (t_p.hips_ratio - 1.0)
                        + 0.20 * t_p.muscle_delta
                        + 0.16 * t_p.fat_delta
                        + 0.08 * t_p.bone_delta;
                    let gastroc = post * smooth_bell(t, 0.34, 0.32) * (0.18 * t_p.muscle_delta);
                    let ankle_blend = smoothstep01((t - 0.58) / 0.42);
                    let sf = (base + gastroc) * (1.0 - ankle_blend) + t_p.s_foot * ankle_blend;
                    let sl = base * (1.0 - ankle_blend) + t_p.s_foot * ankle_blend;
                    (sf, sl)
                }
                BodyBoneSegment::Head
                | BodyBoneSegment::HandL
                | BodyBoneSegment::HandR
                | BodyBoneSegment::FootL
                | BodyBoneSegment::FootR => (f.rigid_scale, f.rigid_scale),
            };

            scale_fwd = scale_fwd.clamp(0.55, 1.90);
            scale_lat = scale_lat.clamp(0.55, 1.90);
            if t_p.model == SoftTissueModel::SurfaceLayer {
                // Soft tissue comes from the surface layer; keep the skeleton map rigid
                // across the section (the male pectoral plate above is shape, not scale),
                // except where a limb hands over to a rigid hand or foot scale.
                let end_scale = match f.id {
                    BodyBoneSegment::ForearmL | BodyBoneSegment::ForearmR => {
                        let k = smoothstep01((t - 0.55) / 0.45);
                        1.0 + (t_p.s_hand - 1.0) * k
                    }
                    BodyBoneSegment::CalfL | BodyBoneSegment::CalfR => {
                        let k = smoothstep01((t - 0.58) / 0.42);
                        1.0 + (t_p.s_foot - 1.0) * k
                    }
                    _ => 1.0,
                };
                scale_fwd = end_scale;
                scale_lat = end_scale;
            }

            let axial_mapped =
                if matches!(f.id, BodyBoneSegment::CalfL | BodyBoneSegment::CalfR) && t_raw > 1.0 {
                    // Preserve isotropic foot scale for any residual calf influence past the ankle.
                    f.tgt_len + (t_raw - 1.0) * f.ref_len * t_p.s_foot
                } else {
                    t_raw * f.tgt_len
                };
            f.tgt_start
                + f.tgt_axis * axial_mapped
                + f.tgt_fwd * (c_fwd * scale_fwd)
                + f.tgt_lat * (c_lat * scale_lat)
        }
    }
}

fn area_weighted_normals(pos: &[Vec3], indices: &[u32]) -> Vec<Vec3> {
    let mut acc = vec![Vec3::ZERO; pos.len()];
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a < pos.len() && b < pos.len() && c < pos.len() {
            let n = (pos[b] - pos[a]).cross(pos[c] - pos[a]);
            if n.is_finite() {
                acc[a] += n;
                acc[b] += n;
                acc[c] += n;
            }
        }
    }
    acc.into_iter().map(|n| n.normalize_or(Vec3::Y)).collect()
}

fn smooth_scalar_on_mesh(values: &mut [f32], indices: &[u32], passes: usize) {
    let n = values.len();
    for _ in 0..passes {
        let mut sum = vec![0.0_f32; n];
        let mut cnt = vec![0.0_f32; n];
        for tri in indices.chunks_exact(3) {
            let t = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if t.iter().any(|&i| i >= n) {
                continue;
            }
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                sum[a] += values[b];
                cnt[a] += 1.0;
                sum[b] += values[a];
                cnt[b] += 1.0;
            }
        }
        for i in 0..n {
            if cnt[i] > 0.0 {
                values[i] = 0.5 * values[i] + 0.5 * sum[i] / cnt[i];
            }
        }
    }
}

/// Segment-local coordinates used by the surface layer.
struct LayerCoords {
    t: f32,
    ant: f32,
    post: f32,
    lat_abs: f32,
}

fn layer_coords(p: Vec3, f: &DeformSegmentFrame) -> LayerCoords {
    let rel = p - f.ref_start;
    let s_along = rel.dot(f.ref_axis);
    let t = (s_along / f.ref_len).clamp(0.0, 1.0);
    let r_vec = rel - f.ref_axis * s_along;
    let c_fwd = r_vec.dot(f.ref_fwd);
    let c_lat = r_vec.dot(f.ref_lat);
    let r = (c_fwd * c_fwd + c_lat * c_lat).sqrt();
    let env = smoothstep01(r / 0.006);
    let fwd_frac = if r > 1e-6 { (c_fwd / r).clamp(-1.0, 1.0) * env } else { 0.0 };
    let lat_abs = if r > 1e-6 { (c_lat.abs() / r).clamp(0.0, 1.0) * env } else { 0.0 };
    LayerCoords {
        t,
        ant: fwd_frac.max(0.0),
        post: (-fwd_frac).max(0.0),
        lat_abs,
    }
}

/// Torso layer thickness (meters) as one continuous function of height and
/// direction around the trunk: tape changes set the mean, depots shape it.
fn torso_layer(p: Vec3, t_p: &SoftTissueParams) -> f32 {
    let u = ((p.y - t_p.torso_hip_y) / t_p.torso_span_y).clamp(-0.35, 1.25);
    let r = (p.x * p.x + p.z * p.z).sqrt();
    let env = smoothstep01(r / 0.01);
    let fwd = if r > 1e-6 { (p.z / r) * env } else { 0.0 };
    let lat_abs = if r > 1e-6 { (p.x.abs() / r) * env } else { 0.0 };
    let ant = fwd.max(0.0);
    let post = (-fwd).max(0.0);

    let hip_to_waist = smootherstep01((u - 0.06) / 0.30);
    let waist_to_chest = smootherstep01((u - 0.32) / 0.44);
    let mean = (t_p.d_hips_r * (1.0 - hip_to_waist) + t_p.d_waist_r * hip_to_waist)
        * (1.0 - waist_to_chest)
        + t_p.d_chest_r * waist_to_chest;
    // Above the chest the trunk narrows into shoulders and neck; the tape there
    // says nothing, so the layer relaxes toward the fat/muscle-only term.
    let shoulder_fade = 1.0 - smootherstep01((u - 0.80) / 0.22);

    let gyn = 1.0 - t_p.sex_spectrum;
    let andr = t_p.sex_spectrum;
    let fat = t_p.fat_pos;
    let md = t_p.muscle_delta;
    let belly_env = gaussian_c2(u, 0.30, 0.20);
    let flank_env = gaussian_c2(u, 0.22 + 0.10 * andr, 0.18);
    let hip_env = gaussian_c2(u, 0.0, 0.16);
    let glute_env = gaussian_c2(u, 0.02, 0.15);
    // A gynoid chest tape passes over the bust: most of its growth goes to the
    // ribcage sides and back, not onto the breasts themselves.
    let bust_band = gaussian_c2(u, 0.68, 0.12) * gyn;
    let a_ant = belly_env * (1.4 * fat * (0.55 + 0.6 * andr) + 2.2 * t_p.abdominal_distension.max(0.0))
        - 0.75 * bust_band;
    let a_lat = flank_env * (0.9 + 0.5 * andr) * fat + hip_env * 0.7 * fat * gyn;
    let a_post = glute_env * 1.2 * fat * (0.5 + gyn) + gaussian_c2(u, 0.45, 0.25) * 0.3 * fat;
    let shape = (1.0 + a_ant.max(-0.9) * ant * ant + a_lat * lat_abs * lat_abs + a_post * post * post)
        / (1.0 + 0.25 * a_ant.max(-0.9) + 0.5 * a_lat + 0.25 * a_post);

    let pecs = ant * gaussian_c2(u, 0.74, 0.12) * (0.018 * md);
    let lats = lat_abs * gaussian_c2(u, 0.66, 0.16) * (0.012 * md);
    let upper_back = post * gaussian_c2(u, 0.82, 0.14) * (0.012 * md + 0.010 * fat);
    let bust = ant
        * gaussian_c2(u, 0.66, 0.10)
        * gaussian_c2(lat_abs, 0.45, 0.30)
        * (0.008 * fat * (1.0 - smootherstep01((t_p.sex_spectrum - 0.25) / 0.35)));

    // Body fat and muscle also thicken the trunk on their own (a fat slider
    // with unchanged tape values still has to read as fuller).
    let tr = t_p.torso_r;
    let own = tr * (0.10 * t_p.fat_delta * (1.0 - 0.5 * waist_to_chest)
        + 0.03 * md * waist_to_chest
        + 0.02 * t_p.bone_delta);
    (mean + own) * shape * shoulder_fade + pecs + lats + upper_back + bust
}

fn limb_layer(c: &LayerCoords, f: &DeformSegmentFrame, t_p: &SoftTissueParams) -> f32 {
    let r = f.radius_m;
    let (md, fd, fat, bd) = (t_p.muscle_delta, t_p.fat_delta, t_p.fat_pos, t_p.bone_delta);
    let t = c.t;
    match f.id {
        BodyBoneSegment::ThighL | BodyBoneSegment::ThighR => {
            let gyn = 1.0 - t_p.sex_spectrum;
            let base = 0.40 * (t_p.hips_ratio - 1.0) + 0.22 * md + 0.24 * fd + 0.06 * bd;
            let quads = c.ant * gaussian_c2(t, 0.48, 0.24) * 0.16 * md;
            let saddle = c.lat_abs * gaussian_c2(t, 0.18, 0.20) * 0.08 * fat * gyn;
            let inner = gaussian_c2(t, 0.30, 0.22) * 0.10 * fat;
            let knee = 1.0 - 0.45 * smootherstep01((t - 0.72) / 0.28);
            r * (base + quads + saddle + inner) * knee
        }
        BodyBoneSegment::CalfL | BodyBoneSegment::CalfR => {
            let base = 0.22 * (t_p.hips_ratio - 1.0) + 0.20 * md + 0.16 * fd + 0.08 * bd;
            let gastroc = c.post * gaussian_c2(t, 0.30, 0.20) * 0.18 * md;
            let ankle = 1.0 - smootherstep01((t - 0.55) / 0.45);
            r * (base + gastroc) * ankle
        }
        BodyBoneSegment::UpperArmL | BodyBoneSegment::UpperArmR => {
            let base = 0.28 * (t_p.chest_ratio - 1.0) + 0.26 * md + 0.24 * fd + 0.08 * bd;
            let deltoid = gaussian_c2(t, 0.15, 0.16) * 0.16 * md;
            let biceps = c.ant * gaussian_c2(t, 0.50, 0.22) * 0.14 * md;
            let triceps_fat = (0.6 + 0.8 * c.post) * gaussian_c2(t, 0.45, 0.26) * 0.14 * fat;
            let elbow = 1.0 - 0.35 * smootherstep01((t - 0.72) / 0.28);
            r * (base + deltoid + biceps + triceps_fat) * elbow
        }
        BodyBoneSegment::ForearmL | BodyBoneSegment::ForearmR => {
            let base = 0.16 * (t_p.chest_ratio - 1.0) + 0.20 * md + 0.14 * fd + 0.10 * bd;
            let brach = gaussian_c2(t, 0.25, 0.20) * 0.10 * md;
            let wrist = 1.0 - smootherstep01((t - 0.50) / 0.50);
            r * (base + brach) * wrist
        }
        BodyBoneSegment::ClavicleL | BodyBoneSegment::ClavicleR => {
            r * (0.14 * md + 0.09 * fd + 0.08 * bd + 0.08 * md * c.lat_abs)
        }
        BodyBoneSegment::Neck => {
            let taper = smootherstep01((t - 0.70) / 0.30);
            let scm = t_p.male_sculpt_delta
                * (0.11 + 0.09 * t_p.muscle_mass + 0.04 * t_p.bone_robustness)
                * gaussian_c2(c.lat_abs, 0.62, 0.34);
            r * ((t_p.neck_scale - 1.0) * (1.0 - 0.35 * taper) + scm * (1.0 - 0.3 * taper))
        }
        _ => 0.0,
    }
}

/// Soft-tissue layer thickness (meters) at a reference-space vertex, blended
/// with the vertex's skin weights. Limb roots fade from the torso layer into
/// their own so hips, shoulders and neck have no seam.
fn layer_thickness(
    p: Vec3,
    n: Vec3,
    weights: &[(usize, f32); 4],
    frames: &[DeformSegmentFrame; BodyBoneSegment::COUNT],
    t_p: &SoftTissueParams,
) -> f32 {
    let mut torso_cache: Option<f32> = None;
    let mut torso = || *torso_cache.get_or_insert_with(|| torso_layer(p, t_p));
    let mut acc = 0.0_f32;
    let mut rigid_w = 0.0_f32;
    for &(i, w) in weights {
        if w <= 1e-7 {
            continue;
        }
        let f = &frames[i];
        if f.id.is_rigid_extremity() && f.id != BodyBoneSegment::Head {
            rigid_w += w;
        }
        let c = layer_coords(p, f);
        let v = match f.id {
            BodyBoneSegment::Pelvis | BodyBoneSegment::LowerSpine | BodyBoneSegment::UpperSpine => {
                torso()
            }
            BodyBoneSegment::ThighL | BodyBoneSegment::ThighR => {
                let k = smootherstep01((c.t - 0.04) / 0.36);
                torso() * (1.0 - k) + limb_layer(&c, f, t_p) * k
            }
            BodyBoneSegment::UpperArmL | BodyBoneSegment::UpperArmR => {
                let k = smootherstep01((c.t - 0.02) / 0.22);
                torso() * (1.0 - k) + limb_layer(&c, f, t_p) * k
            }
            BodyBoneSegment::Head
            | BodyBoneSegment::HandL
            | BodyBoneSegment::HandR
            | BodyBoneSegment::FootL
            | BodyBoneSegment::FootR => 0.0,
            _ => limb_layer(&c, f, t_p),
        };
        acc += v * w;
    }
    // Where two surfaces face each other (inner thighs at the crotch, inner
    // arm against the ribs) a full layer would push skin through skin.
    let hip_y = t_p.torso_hip_y;
    let crotch = gaussian_c2((p.y - hip_y) / t_p.torso_span_y, -0.08, 0.14);
    let medial = if p.x.abs() > 1e-4 {
        (-n.x * p.x.signum()).max(0.0)
    } else {
        0.0
    };
    let squeeze = 1.0 - 0.55 * crotch * medial * smoothstep01(p.x.abs() / 0.03);
    // The neck is thin next to the trunk capsule, so skin weights rarely give it
    // ownership; blend its layer in by height instead so the neck (SCM columns,
    // fat under the jaw) reads correctly.
    let nf = &frames[BodyBoneSegment::Neck.index()];
    let rel = p - nf.ref_start;
    let along = rel.dot(nf.ref_axis) / nf.ref_len;
    let radial = (rel - nf.ref_axis * (along * nf.ref_len)).length();
    let neck_w = smootherstep01((along + 0.15) / 0.30)
        * (1.0 - smootherstep01((along - 0.85) / 0.30))
        * (1.0 - smootherstep01((radial - 1.3 * nf.radius_m) / (0.8 * nf.radius_m)));
    if neck_w > 1e-5 {
        let c = layer_coords(p, nf);
        acc = acc * (1.0 - neck_w) + limb_layer(&c, nf, t_p) * neck_w;
    }
    // Hands, feet and head keep their exact shape; the layer fades out at the
    // wrist, ankle and jaw line instead of swelling the extremity.
    let keep = smootherstep01((0.85 - rigid_w) / 0.55);
    let out = acc * keep * if acc > 0.0 { squeeze } else { 1.0 };
    out.clamp(-0.08, 0.22)
}

/// Stateless adapter translating [`AnatomicalPhenotypeParams`] into Foreplay's
/// MHR [`PersonaBodyParams`] and Separable SSS [`SkinComplexionParams`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SomaUnifiedBodyAdapter;

impl SomaUnifiedBodyAdapter {
    /// Computes the age-blended effective skin elasticity in `[0.05, 1.0]`,
    /// keeping dermal properties age-appropriate while respecting explicit
    /// user overrides in `pheno.skin_elasticity`.
    #[must_use]
    pub fn effective_skin_elasticity(pheno: &AnatomicalPhenotypeParams) -> f32 {
        let p = pheno.clamped();
        let expected = AnatomicalPhenotypeParams::expected_skin_elasticity(p.age_years);
        (0.35 * p.skin_elasticity + 0.65 * expected).clamp(0.05, 1.0)
    }

    /// Synthesizes updated [`PersonaBodyParams`] (measurements, shape weights,
    /// crease intensity) and age-correlated [`SkinComplexionParams`]
    /// (`pore_scale`, `oil_sheen`, `scatter_radius_mm`, `melanin`, and
    /// `hemoglobin_flush`).
    #[must_use]
    pub fn synthesize_body_and_skin(
        pheno: &AnatomicalPhenotypeParams,
        base_meas: &BodyMeasurements,
        base_skin: &SkinComplexionParams,
    ) -> (PersonaBodyParams, SkinComplexionParams) {
        let p = pheno.clamped();
        let ref_m = BodyMeasurements::default();
        let default_skin = SkinComplexionParams::default();

        let base_height = sanitize_range(base_meas.height_cm, ref_m.height_cm, 50.0, 250.0);
        let base_chest = sanitize_range(base_meas.chest_cm, ref_m.chest_cm, 40.0, 200.0);
        let base_waist = sanitize_range(base_meas.waist_cm, ref_m.waist_cm, 32.0, 190.0);
        let base_hips = sanitize_range(base_meas.hips_cm, ref_m.hips_cm, 42.0, 210.0);
        let base_inseam = sanitize_range(base_meas.inseam_cm, ref_m.inseam_cm, 20.0, 130.0);
        let base_shoulder = sanitize_range(
            base_meas.shoulder_width_cm,
            ref_m.shoulder_width_cm,
            18.0,
            80.0,
        );
        let base_arm = sanitize_range(base_meas.arm_length_cm, ref_m.arm_length_cm, 22.0, 105.0);

        // Smooth human growth / mature stature curve relative to adult baseline.
        const AGE_HEIGHT_SCALE_KNOTS: [(f32, f32); 8] = [
            (0.0, 0.34),
            (3.0, 0.54),
            (6.0, 0.66),
            (10.0, 0.79),
            (14.0, 0.92),
            (18.0, 1.00),
            (45.0, 1.00),
            (95.0, 0.96),
        ];
        let age_height_scale = piecewise_linear(p.age_years, &AGE_HEIGHT_SCALE_KNOTS);
        let leg_proportion_scale = piecewise_linear(
            p.age_years,
            &[
                (0.0, 0.78),
                (6.0, 0.89),
                (14.0, 0.97),
                (20.0, 1.00),
                (95.0, 0.99),
            ],
        );

        let bone_bias = p.bone_frame_robustness - 0.5;
        let muscle_bias = p.muscle_mass - 0.45;
        let fat_bias = p.body_fat - 0.25;
        let sex_bias = p.sex_spectrum - 0.5;
        let ribcage_bias = p.ribcage_depth - 1.0;
        let shr_factor =
            (p.shoulder_to_hip_ratio / REFERENCE_SHOULDER_TO_HIP_RATIO).clamp(0.6, 1.5);

        let height_cm = (base_height * age_height_scale).clamp(50.0, 250.0);
        let inseam_cm = (base_inseam * age_height_scale * leg_proportion_scale)
            .clamp(height_cm * 0.28, height_cm * 0.56);
        let chest_cm = (base_chest
            * age_height_scale
            * (1.0
                + 0.14 * bone_bias
                + 0.24 * muscle_bias
                + 0.20 * fat_bias
                + 0.16 * ribcage_bias
                + 0.08 * sex_bias))
            .clamp(40.0, 200.0);
        let waist_cm = (base_waist
            * age_height_scale
            * (1.0
                + 0.10 * bone_bias
                + 0.06 * muscle_bias
                + 0.34 * fat_bias
                + 0.22 * p.abdominal_distension))
            .clamp(32.0, 190.0);
        let hips_cm = (base_hips
            * age_height_scale
            * (1.0 + 0.12 * bone_bias + 0.12 * muscle_bias + 0.26 * fat_bias - 0.12 * sex_bias))
            .clamp(42.0, 210.0);
        let shoulder_width_cm = (base_shoulder
            * age_height_scale
            * (1.0 + 0.14 * bone_bias + 0.16 * muscle_bias + 0.08 * fat_bias + 0.10 * sex_bias)
            * shr_factor)
            .clamp(18.0, 80.0);
        let arm_length_cm =
            (base_arm * age_height_scale * (1.0 + 0.04 * bone_bias)).clamp(22.0, 105.0);

        let effective_elasticity = Self::effective_skin_elasticity(&p);
        let age_norm = (p.age_years / 100.0).clamp(0.0, 1.0);

        let shape_weights = vec![
            age_norm,
            p.sex_spectrum,
            p.muscle_mass,
            p.body_fat,
            p.bone_frame_robustness,
            ((p.shoulder_to_hip_ratio - REFERENCE_SHOULDER_TO_HIP_RATIO) / 0.60).clamp(-1.0, 1.0),
            (p.pelvic_tilt_deg / 25.0).clamp(-1.0, 1.0),
            (ribcage_bias / 0.55).clamp(-1.0, 1.0),
            p.abdominal_distension,
            p.posture_arch,
            effective_elasticity,
        ];

        let extremities = ExtremityProfile {
            hand_scale: (0.88 + 0.12 * age_height_scale + 0.08 * bone_bias).clamp(0.65, 1.25),
            ..ExtremityProfile::default()
        };

        let body = PersonaBodyParams {
            measurements: BodyMeasurements {
                height_cm,
                chest_cm,
                waist_cm,
                hips_cm,
                inseam_cm,
                shoulder_width_cm,
                arm_length_cm,
            },
            extremities,
            shape_weights,
            shoulder_balance: 0.0,
            crease_intensity: (1.0 - effective_elasticity).clamp(0.05, 0.95),
        };

        // Age-correlated skin optics: children have finer pores and lower sebum,
        // young adults peak in sebum/SSS fullness, and lower elasticity in older
        // adults increases pore prominence and yields a drier matte sheen
        // (corresponding to higher effective micro-roughness).
        let base_melanin = sanitize_unit(base_skin.melanin, default_skin.melanin);
        let base_flush = sanitize_unit(base_skin.hemoglobin_flush, default_skin.hemoglobin_flush);
        let base_scatter = sanitize_range(
            base_skin.scatter_radius_mm,
            default_skin.scatter_radius_mm,
            0.05,
            20.0,
        );
        let base_pore = sanitize_range(base_skin.pore_scale, default_skin.pore_scale, 0.05, 16.0);
        let base_oil = sanitize_unit(base_skin.oil_sheen, default_skin.oil_sheen);
        let base_sweat = sanitize_unit(base_skin.sweat_amount, default_skin.sweat_amount);
        let base_freckle = sanitize_unit(base_skin.freckle_density, default_skin.freckle_density);
        let base_ior = sanitize_range(base_skin.ior, default_skin.ior, 1.01, 2.5);

        let pore_age_mult = piecewise_linear(
            p.age_years,
            &[
                (0.0, 0.65),
                (12.0, 0.78),
                (28.0, 1.00),
                (55.0, 1.18),
                (95.0, 1.32),
            ],
        ) * (1.0 + 0.16 * (1.0 - effective_elasticity));
        let sebum_age_mult = piecewise_linear(
            p.age_years,
            &[
                (0.0, 0.52),
                (10.0, 0.62),
                (18.0, 1.10),
                (28.0, 1.00),
                (55.0, 0.72),
                (95.0, 0.45),
            ],
        );
        let sss_elasticity_mult = 0.80 + 0.25 * effective_elasticity;
        let melanin_age_drift = ((p.age_years - REFERENCE_AGE_YEARS).max(0.0) / 72.0) * 0.05;
        let flush_age_mult = 0.88 + 0.14 * effective_elasticity;

        let mut sss_weights = base_skin.separable_sss_weights;
        for (dst, fallback) in sss_weights
            .iter_mut()
            .zip(default_skin.separable_sss_weights.iter())
        {
            if !dst.is_finite() {
                *dst = *fallback;
            }
        }

        let skin = SkinComplexionParams {
            melanin: (base_melanin + melanin_age_drift).clamp(0.0, 1.0),
            hemoglobin_flush: (base_flush * flush_age_mult).clamp(0.0, 1.0),
            scatter_radius_mm: (base_scatter * sss_elasticity_mult).clamp(0.05, 20.0),
            pore_scale: (base_pore * pore_age_mult).clamp(0.05, 16.0),
            oil_sheen: (base_oil * sebum_age_mult * (0.65 + 0.35 * effective_elasticity))
                .clamp(0.0, 1.0),
            sweat_amount: base_sweat,
            freckle_density: base_freckle,
            ior: base_ior,
            separable_sss_weights: sss_weights,
        };

        (body, skin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn lifecycle_stages_and_head_to_height_canon() {
        assert_eq!(
            AgeLifecycleStage::from_age_years(6.0),
            AgeLifecycleStage::Child
        );
        assert_eq!(
            AgeLifecycleStage::from_age_years(15.0),
            AgeLifecycleStage::Adolescent
        );
        assert_eq!(
            AgeLifecycleStage::from_age_years(28.0),
            AgeLifecycleStage::YoungAdult
        );
        assert_eq!(
            AgeLifecycleStage::from_age_years(52.0),
            AgeLifecycleStage::MiddleAged
        );
        assert_eq!(
            AgeLifecycleStage::from_age_years(74.0),
            AgeLifecycleStage::OlderAdult
        );
        assert_eq!(
            AgeLifecycleStage::from_age_years(f32::NAN),
            AgeLifecycleStage::YoungAdult
        );

        let child_ratio = AgeLifecycleStage::head_to_height_ratio(6.0);
        let teen_ratio = AgeLifecycleStage::head_to_height_ratio(14.0);
        let adult_ratio = AgeLifecycleStage::head_to_height_ratio(28.0);
        let older_ratio = AgeLifecycleStage::head_to_height_ratio(75.0);

        assert!(child_ratio.is_finite() && adult_ratio.is_finite());
        assert!(child_ratio > teen_ratio && teen_ratio > adult_ratio);
        assert!(child_ratio > older_ratio);
        // ~1:5.5 child canon (~0.1818) and ~1:7.5-8.0 adult canon (~0.125-0.133).
        assert!((child_ratio - 1.0 / 5.5).abs() < 0.005);
        assert!((1.0 / 8.0..=1.0 / 7.4).contains(&adult_ratio));
    }

    #[test]
    fn landmark_set_emits_24_finite_landmarks_scaling_with_height_and_shr() {
        let base_m = BodyMeasurements::default();
        let base_p = AnatomicalPhenotypeParams::default();
        let set_base = AnatomicalLandmarkSet::compute(&base_m, &base_p);

        assert_eq!(set_base.landmarks.len(), ANATOMICAL_LANDMARK_COUNT);
        assert_eq!(set_base.landmarks.len(), 24);
        let names: HashSet<&str> = set_base.landmarks.iter().map(|l| l.name).collect();
        assert_eq!(names.len(), 24, "landmark names must be unique");
        for lm in &set_base.landmarks {
            assert!(lm.position_m.is_finite(), "non-finite landmark {}", lm.name);
        }

        // Bilateral symmetry in neutral pose.
        let acr_l = set_base.get("acromion_l").unwrap().position_m;
        let acr_r = set_base.get("acromion_r").unwrap().position_m;
        assert!((acr_l.x + acr_r.x).abs() < 1e-5);
        assert!((acr_l.y - acr_r.y).abs() < 1e-5);

        // Head height reflects AgeLifecycleStage::head_to_height_ratio.
        let vertex = set_base.get("cranial_vertex").unwrap().position_m;
        let menton = set_base.get("menton").unwrap().position_m;
        let head_frac = (vertex.y - menton.y) / (base_m.height_cm * 0.01);
        assert!(
            (head_frac - AgeLifecycleStage::head_to_height_ratio(base_p.age_years)).abs() < 1e-4
        );

        // Scaling height_cm scales cranial vertex and vertical elevations proportionally.
        let tall_m = BodyMeasurements {
            height_cm: base_m.height_cm * 1.2,
            inseam_cm: base_m.inseam_cm * 1.2,
            arm_length_cm: base_m.arm_length_cm * 1.2,
            ..base_m
        };
        let set_tall = AnatomicalLandmarkSet::compute(&tall_m, &base_p);
        assert!(
            (set_tall.get("cranial_vertex").unwrap().position_m.y
                - set_base.get("cranial_vertex").unwrap().position_m.y * 1.2)
                .abs()
                < 1e-4
        );
        assert!(
            set_tall.get("patella_l").unwrap().position_m.y
                > set_base.get("patella_l").unwrap().position_m.y * 1.15
        );

        // Increasing shoulder_to_hip_ratio widens acromion span without widening hips.
        let narrow_p = AnatomicalPhenotypeParams {
            shoulder_to_hip_ratio: 0.95,
            ..base_p
        };
        let broad_p = AnatomicalPhenotypeParams {
            shoulder_to_hip_ratio: 1.65,
            ..base_p
        };
        let set_narrow = AnatomicalLandmarkSet::compute(&base_m, &narrow_p);
        let set_broad = AnatomicalLandmarkSet::compute(&base_m, &broad_p);
        let narrow_span = set_narrow.get("acromion_r").unwrap().position_m.x
            - set_narrow.get("acromion_l").unwrap().position_m.x;
        let broad_span = set_broad.get("acromion_r").unwrap().position_m.x
            - set_broad.get("acromion_l").unwrap().position_m.x;
        let hip_narrow = set_narrow.get("greater_trochanter_r").unwrap().position_m.x
            - set_narrow.get("greater_trochanter_l").unwrap().position_m.x;
        let hip_broad = set_broad.get("greater_trochanter_r").unwrap().position_m.x
            - set_broad.get("greater_trochanter_l").unwrap().position_m.x;
        assert!(broad_span > narrow_span * 1.6);
        assert!((hip_narrow - hip_broad).abs() < 1e-5);

        // Non-finite inputs degrade safely into finite landmarks.
        let bad_m = BodyMeasurements {
            height_cm: f32::NAN,
            chest_cm: f32::INFINITY,
            waist_cm: -10.0,
            hips_cm: f32::NEG_INFINITY,
            inseam_cm: f32::NAN,
            shoulder_width_cm: 0.0,
            arm_length_cm: f32::NAN,
        };
        let bad_p = AnatomicalPhenotypeParams {
            age_years: f32::NAN,
            shoulder_to_hip_ratio: f32::INFINITY,
            pelvic_tilt_deg: f32::NEG_INFINITY,
            ribcage_depth: f32::NAN,
            ..Default::default()
        };
        let set_bad = AnatomicalLandmarkSet::compute(&bad_m, &bad_p);
        assert_eq!(set_bad.landmarks.len(), 24);
        assert!(set_bad.landmarks.iter().all(|l| l.position_m.is_finite()));
    }

    #[test]
    fn star_sparse_corrective_is_local_and_scales_smoothly() {
        let affected = vec![3_u32, 7_u32, 11_u32];
        let deltas = vec![
            Vec3::new(0.01, 0.0, 0.02),
            Vec3::new(0.0, 0.015, 0.0),
            Vec3::new(-0.008, 0.004, 0.012),
        ];
        let rule = StarSparseCorrectiveRule {
            joint_index: 1,
            axis_local: Vec3::X,
            trigger_angle_rad: 1.5,
            affected_vertices: affected.clone(),
            sparse_deltas: deltas.clone(),
        };
        assert!(rule.is_valid());

        let corrective = StarSparsePoseCorrective::new(vec![rule]);
        assert_eq!(corrective.total_sparse_entries(), 3);

        let mesh_verts = 64_usize;
        let sentinel = Vec3::new(9.0, -9.0, 9.0);
        let mut accum_out = vec![sentinel; mesh_verts];

        // Zero flexion produces no mutation at all.
        let rest_rots = [Quat::IDENTITY, Quat::IDENTITY];
        corrective.accumulate_into(&rest_rots, &mut accum_out);
        assert!(accum_out.iter().all(|&v| v == sentinel));

        // Orthogonal axis bend does not trigger this rule.
        let ortho_rots = [Quat::IDENTITY, Quat::from_rotation_y(1.2)];
        corrective.accumulate_into(&ortho_rots, &mut accum_out);
        assert!(accum_out.iter().all(|&v| v == sentinel));

        // Partial and full flexion via evaluate_into.
        let mut prev_mag = -1.0_f32;
        for angle in [0.0_f32, 0.35, 0.75, 1.15, 1.5] {
            let mut out = vec![Vec3::ZERO; mesh_verts];
            let rots = [Quat::IDENTITY, Quat::from_rotation_x(angle)];
            corrective.evaluate_into(&rots, &mut out);

            for (idx, &v) in out.iter().enumerate() {
                if !affected.contains(&(idx as u32)) {
                    assert_eq!(v, Vec3::ZERO, "unaffected vertex {idx} must remain zero");
                }
            }
            let mag = out[3].length();
            assert!(
                mag > prev_mag || (angle == 0.0 && mag == 0.0),
                "corrective must increase monotonically with bend angle"
            );
            prev_mag = mag;
        }
        assert!((prev_mag - deltas[0].length()).abs() < 1e-5);

        // Quaternion double-cover (-q) produces identical activation and delta.
        let q_pos = Quat::from_rotation_x(0.8);
        let q_neg = -q_pos;
        let mut out_pos = vec![Vec3::ZERO; mesh_verts];
        let mut out_neg = vec![Vec3::ZERO; mesh_verts];
        corrective.evaluate_into(&[Quat::IDENTITY, q_pos], &mut out_pos);
        corrective.evaluate_into(&[Quat::IDENTITY, q_neg], &mut out_neg);
        assert!((out_pos[3] - out_neg[3]).length() < 1e-6);

        // accumulate_into only mutates affected vertices; sentinels stay intact.
        let mut accum_flex = vec![sentinel; mesh_verts];
        corrective.accumulate_into(&[Quat::IDENTITY, q_pos], &mut accum_flex);
        for (idx, &v) in accum_flex.iter().enumerate() {
            if affected.contains(&(idx as u32)) {
                assert_ne!(v, sentinel);
                assert!((v - (sentinel + out_pos[idx])).length() < 1e-6);
            } else {
                assert_eq!(v, sentinel, "unaffected vertex {idx} must not be touched");
            }
        }
    }

    #[test]
    fn soma_unified_adapter_preserves_bounds_and_age_elasticity() {
        let base_m = BodyMeasurements::default();
        let base_skin = SkinComplexionParams::default();

        let child_p = AnatomicalPhenotypeParams {
            age_years: 7.0,
            ..Default::default()
        };
        let adult_p = AnatomicalPhenotypeParams {
            age_years: 28.0,
            ..Default::default()
        };
        let older_p = AnatomicalPhenotypeParams {
            age_years: 78.0,
            ..Default::default()
        };

        let (child_body, child_skin) =
            SomaUnifiedBodyAdapter::synthesize_body_and_skin(&child_p, &base_m, &base_skin);
        let (adult_body, adult_skin) =
            SomaUnifiedBodyAdapter::synthesize_body_and_skin(&adult_p, &base_m, &base_skin);
        let (older_body, older_skin) =
            SomaUnifiedBodyAdapter::synthesize_body_and_skin(&older_p, &base_m, &base_skin);

        assert_eq!(adult_body.shape_weights.len(), SOMA_SHAPE_WEIGHT_COUNT);
        assert!(child_body.measurements.height_cm < adult_body.measurements.height_cm);
        assert!(older_body.measurements.height_cm <= adult_body.measurements.height_cm);

        // Age-appropriate elasticity decreases with age -> creases increase.
        let e_child = SomaUnifiedBodyAdapter::effective_skin_elasticity(&child_p);
        let e_adult = SomaUnifiedBodyAdapter::effective_skin_elasticity(&adult_p);
        let e_older = SomaUnifiedBodyAdapter::effective_skin_elasticity(&older_p);
        assert!(e_child > e_adult && e_adult > e_older);
        assert!(child_body.crease_intensity < adult_body.crease_intensity);
        assert!(adult_body.crease_intensity < older_body.crease_intensity);

        // Skin optics reflect age progression within finite unit/physical bounds.
        assert!(child_skin.pore_scale < adult_skin.pore_scale);
        assert!(adult_skin.pore_scale < older_skin.pore_scale);
        assert!(adult_skin.oil_sheen > older_skin.oil_sheen);
        assert!(older_skin.melanin >= adult_skin.melanin);
        assert!(child_skin.scatter_radius_mm > older_skin.scatter_radius_mm);

        // Deterministic identity hash for identical inputs.
        let (adult_body_2, _) =
            SomaUnifiedBodyAdapter::synthesize_body_and_skin(&adult_p, &base_m, &base_skin);
        assert_eq!(adult_body.identity_key(), adult_body_2.identity_key());

        // Extreme / non-finite parameters stay strictly finite and bounded.
        let extreme_p = AnatomicalPhenotypeParams {
            age_years: 999.0,
            sex_spectrum: f32::NAN,
            muscle_mass: 10.0,
            body_fat: -5.0,
            bone_frame_robustness: f32::INFINITY,
            shoulder_to_hip_ratio: 100.0,
            pelvic_tilt_deg: -99.0,
            ribcage_depth: 50.0,
            abdominal_distension: 4.0,
            posture_arch: f32::NEG_INFINITY,
            skin_elasticity: -1.0,
        };
        let bad_skin = SkinComplexionParams {
            melanin: f32::NAN,
            hemoglobin_flush: 3.0,
            scatter_radius_mm: -2.0,
            pore_scale: f32::INFINITY,
            oil_sheen: -0.5,
            sweat_amount: 5.0,
            freckle_density: f32::NAN,
            ior: 0.2,
            separable_sss_weights: [Vec3::NAN; 6],
        };
        let (ext_body, ext_skin) =
            SomaUnifiedBodyAdapter::synthesize_body_and_skin(&extreme_p, &base_m, &bad_skin);
        assert!(ext_body.measurements.height_cm.is_finite());
        assert!(
            ext_body
                .shape_weights
                .iter()
                .all(|w| w.is_finite() && (-1.0..=1.0).contains(w))
        );
        assert!((0.0..=1.0).contains(&ext_body.crease_intensity));
        assert!((0.0..=1.0).contains(&ext_skin.melanin));
        assert!((0.0..=1.0).contains(&ext_skin.hemoglobin_flush));
        assert!((0.0..=1.0).contains(&ext_skin.oil_sheen));
        assert!((0.0..=1.0).contains(&ext_skin.sweat_amount));
        assert!((0.0..=1.0).contains(&ext_skin.freckle_density));
        assert!(ext_skin.pore_scale.is_finite() && ext_skin.pore_scale > 0.0);
        assert!(ext_skin.scatter_radius_mm.is_finite() && ext_skin.scatter_radius_mm > 0.0);
        assert!(ext_skin.ior >= 1.01 && ext_skin.ior <= 2.5);
        assert!(ext_skin.separable_sss_weights.iter().all(|w| w.is_finite()));
    }

    /// Generates a synthetic ring-sampled humanoid mesh aligned to the deformer's
    /// canonical rest skeleton, tracking named anatomical ring indices and extremity boxes.
    struct SyntheticHumanoid {
        positions: Vec<Vec3>,
        normals: Vec<Vec3>,
        chest_ring: Vec<usize>,
        waist_ring: Vec<usize>,
        hip_ring: Vec<usize>,
        upper_arm_r_ring: Vec<usize>,
        thigh_r_ring: Vec<usize>,
        head_indices: Vec<usize>,
        hand_r_indices: Vec<usize>,
        foot_r_indices: Vec<usize>,
    }

    fn build_synthetic_humanoid(deformer: &AnatomicalBodySegmentDeformer) -> SyntheticHumanoid {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut push_ring =
            |seg: BodyBoneSegment, t: f32, r_fwd: f32, r_lat: f32, count: usize| -> Vec<usize> {
                let spec = deformer.segments[seg.index()];
                let axis = (spec.end - spec.start).normalize();
                let (fwd, lat) = segment_perp_basis(axis);
                let center = spec.start.lerp(spec.end, t);
                let mut idxs = Vec::with_capacity(count);
                for k in 0..count {
                    let theta = std::f32::consts::TAU * (k as f32) / (count as f32);
                    let (s, c) = theta.sin_cos();
                    let dir_local = fwd * (c * r_fwd) + lat * (s * r_lat);
                    let n = (fwd * (c / r_fwd.max(1e-4)) + lat * (s / r_lat.max(1e-4))).normalize();
                    idxs.push(positions.len());
                    positions.push(center + dir_local);
                    normals.push(n);
                }
                idxs
            };

        let chest_ring = push_ring(BodyBoneSegment::UpperSpine, 0.65, 0.125, 0.175, 24);
        let waist_ring = push_ring(BodyBoneSegment::LowerSpine, 0.60, 0.105, 0.145, 24);
        let hip_ring = push_ring(BodyBoneSegment::Pelvis, 0.35, 0.120, 0.175, 24);
        let upper_arm_r_ring = push_ring(BodyBoneSegment::UpperArmR, 0.45, 0.052, 0.052, 16);
        let thigh_r_ring = push_ring(BodyBoneSegment::ThighR, 0.38, 0.088, 0.084, 16);
        let _calf_ring = push_ring(BodyBoneSegment::CalfR, 0.35, 0.060, 0.056, 16);
        let _forearm_ring = push_ring(BodyBoneSegment::ForearmR, 0.40, 0.038, 0.038, 16);
        let _neck_ring = push_ring(BodyBoneSegment::Neck, 0.50, 0.054, 0.054, 12);

        // Head sphere anchored from chin to cranial vertex (exact height = ref_h).
        let head = deformer.segments[BodyBoneSegment::Head.index()];
        let head_center = head.start.lerp(head.end, 0.5);
        let head_r = 0.5 * (head.end - head.start).length();
        let mut head_indices = Vec::new();
        for lat_i in 0..=8 {
            let phi = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * (lat_i as f32) / 8.0;
            let (sp, cp) = phi.sin_cos();
            let lon_count = if lat_i == 0 || lat_i == 8 { 1 } else { 12 };
            for lon_i in 0..lon_count {
                let theta = std::f32::consts::TAU * (lon_i as f32) / (lon_count as f32);
                let (st, ct) = theta.sin_cos();
                let n = Vec3::new(cp * ct, sp, cp * st).normalize();
                head_indices.push(positions.len());
                positions.push(head_center + n * head_r);
                normals.push(n);
            }
        }

        // Right hand box aligned to HandR segment.
        let hand = deformer.segments[BodyBoneSegment::HandR.index()];
        let hand_axis = (hand.end - hand.start).normalize();
        let (hand_fwd, hand_lat) = segment_perp_basis(hand_axis);
        let mut hand_r_indices = Vec::new();
        for u in [0.0_f32, 1.0_f32] {
            for vf in [-0.042_f32, 0.042_f32] {
                for vl in [-0.016_f32, 0.016_f32] {
                    let pt = hand.start.lerp(hand.end, u) + hand_fwd * vf + hand_lat * vl;
                    let n = (hand_axis * (u * 2.0 - 1.0)
                        + hand_fwd * vf.signum()
                        + hand_lat * vl.signum())
                    .normalize();
                    hand_r_indices.push(positions.len());
                    positions.push(pt);
                    normals.push(n);
                }
            }
        }

        // Right foot box grounded cleanly at y = 0.0.
        let foot = deformer.segments[BodyBoneSegment::FootR.index()];
        let foot_x = foot.start.x;
        let mut foot_r_indices = Vec::new();
        for y in [0.0_f32, 0.070_f32] {
            for x in [foot_x - 0.045, foot_x + 0.045] {
                for z in [-0.040_f32, 0.190_f32] {
                    foot_r_indices.push(positions.len());
                    positions.push(Vec3::new(x, y, z));
                    normals.push(
                        Vec3::new(
                            (x - foot_x).signum(),
                            if y == 0.0 { -1.0 } else { 1.0 },
                            z.signum(),
                        )
                        .normalize(),
                    );
                }
            }
        }

        SyntheticHumanoid {
            positions,
            normals,
            chest_ring,
            waist_ring,
            hip_ring,
            upper_arm_r_ring,
            thigh_r_ring,
            head_indices,
            hand_r_indices,
            foot_r_indices,
        }
    }

    fn ring_circumference(verts: &[Vec3], ring: &[usize]) -> f32 {
        let mut perim = 0.0_f32;
        for i in 0..ring.len() {
            let a = verts[ring[i]];
            let b = verts[ring[(i + 1) % ring.len()]];
            perim += a.distance(b);
        }
        perim
    }

    fn bbox_extents(verts: &[Vec3], idxs: &[usize]) -> Vec3 {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for &i in idxs {
            lo = lo.min(verts[i]);
            hi = hi.max(verts[i]);
        }
        hi - lo
    }

    #[test]
    fn segment_deformer_all_presets_heights_circumferences_and_aspect_ratios() {
        use crate::body_mhr::PersonaBodyPreset;

        let deformer = AnatomicalBodySegmentDeformer::default();
        let mesh = build_synthetic_humanoid(&deformer);

        // Identity check: reference phenotype + measurements leave vertices unchanged.
        let (id_pos, id_nrm) = deformer.deform_mesh(
            &mesh.positions,
            &mesh.normals,
            &deformer.reference_phenotype,
            &deformer.reference_measurements,
        );
        for (a, b) in mesh.positions.iter().zip(id_pos.iter()) {
            assert!((a - b).length() < 1e-5, "identity drift: {a:?} vs {b:?}");
        }
        for (a, b) in mesh.normals.iter().zip(id_nrm.iter()) {
            assert!(
                (a - b).length() < 1e-3,
                "identity normal drift: {a:?} vs {b:?}"
            );
        }

        let base_head_ext = bbox_extents(&mesh.positions, &mesh.head_indices);
        let base_hand_ext = bbox_extents(&mesh.positions, &mesh.hand_r_indices);
        let base_foot_ext = bbox_extents(&mesh.positions, &mesh.foot_r_indices);
        let base_head_ratio = base_head_ext.x / base_head_ext.y;
        let base_hand_ratio = base_hand_ext.x / base_hand_ext.y;
        let base_foot_ratio = base_foot_ext.z / base_foot_ext.y;

        struct PresetMetrics {
            chest: f32,
            waist: f32,
            hips: f32,
            arm: f32,
            thigh: f32,
        }
        let mut metrics = Vec::with_capacity(PersonaBodyPreset::ALL.len());

        for preset in PersonaBodyPreset::ALL {
            let meas = preset.measurements();
            let pheno = preset.phenotype();
            let (out_pos, out_nrm) =
                deformer.deform_mesh(&mesh.positions, &mesh.normals, &pheno, &meas);

            assert_eq!(out_pos.len(), mesh.positions.len());
            assert_eq!(out_nrm.len(), mesh.normals.len());
            for (v, n) in out_pos.iter().zip(out_nrm.iter()) {
                assert!(v.is_finite(), "non-finite vertex for {preset:?}");
                assert!(n.is_finite(), "non-finite normal for {preset:?}");
                assert!(
                    (n.length() - 1.0).abs() < 1e-3,
                    "non-unit normal for {preset:?}"
                );
            }

            let min_y = out_pos.iter().map(|v| v.y).fold(f32::INFINITY, f32::min);
            let max_y = out_pos
                .iter()
                .map(|v| v.y)
                .fold(f32::NEG_INFINITY, f32::max);
            let target_h = meas.height_cm * 0.01;
            assert!(
                min_y.abs() < 1e-4,
                "preset {preset:?} feet not grounded: min_y={min_y}"
            );
            assert!(
                (max_y - target_h).abs() < 1e-3,
                "preset {preset:?} height mismatch: got {max_y}, expected {target_h}"
            );

            // Preserve head, hand, and foot aspect ratios cleanly without stretching.
            let head_ext = bbox_extents(&out_pos, &mesh.head_indices);
            let hand_ext = bbox_extents(&out_pos, &mesh.hand_r_indices);
            let foot_ext = bbox_extents(&out_pos, &mesh.foot_r_indices);
            assert!(
                ((head_ext.x / head_ext.y) - base_head_ratio).abs() < 0.03,
                "preset {preset:?} distorted head aspect ratio: {:?}",
                head_ext
            );
            assert!(
                ((hand_ext.x / hand_ext.y) - base_hand_ratio).abs() < 1e-3,
                "preset {preset:?} distorted hand aspect ratio: {:?}",
                hand_ext
            );
            assert!(
                ((foot_ext.z / foot_ext.y) / base_foot_ratio - 1.0).abs() < 0.01,
                "preset {preset:?} distorted foot aspect ratio: got {:?} (base ratio {base_foot_ratio})",
                foot_ext
            );

            metrics.push(PresetMetrics {
                chest: ring_circumference(&out_pos, &mesh.chest_ring),
                waist: ring_circumference(&out_pos, &mesh.waist_ring),
                hips: ring_circumference(&out_pos, &mesh.hip_ring),
                arm: ring_circumference(&out_pos, &mesh.upper_arm_r_ring),
                thigh: ring_circumference(&out_pos, &mesh.thigh_r_ring),
            });
        }

        // Strict ordering within female presets: PetiteSlender < AthleticToned < CurvyHeavy.
        let (fs, fa, fh) = (&metrics[0], &metrics[1], &metrics[2]);
        assert!(
            fs.chest < fa.chest && fa.chest < fh.chest,
            "female chest order violated"
        );
        assert!(
            fs.waist < fa.waist && fa.waist < fh.waist,
            "female waist order violated"
        );
        assert!(
            fs.hips < fa.hips && fa.hips < fh.hips,
            "female hip order violated"
        );
        assert!(
            fs.arm < fa.arm && fa.arm < fh.arm,
            "female arm order violated"
        );
        assert!(
            fs.thigh < fa.thigh && fa.thigh < fh.thigh,
            "female thigh order violated"
        );

        // Strict ordering within male presets: LeanSlender < AthleticMuscular < BroadHeavy.
        let (ms, ma, mh) = (&metrics[3], &metrics[4], &metrics[5]);
        assert!(
            ms.chest < ma.chest && ma.chest < mh.chest,
            "male chest order violated"
        );
        assert!(
            ms.waist < ma.waist && ma.waist < mh.waist,
            "male waist order violated"
        );
        assert!(
            ms.hips < ma.hips && ma.hips < mh.hips,
            "male hip order violated"
        );
        assert!(
            ms.arm < ma.arm && ma.arm < mh.arm,
            "male arm order violated"
        );
        assert!(
            ms.thigh < ma.thigh && ma.thigh < mh.thigh,
            "male thigh order violated"
        );
    }

    #[test]
    fn segment_deformer_fat_muscle_depots_and_non_finite_safety() {
        let deformer = AnatomicalBodySegmentDeformer::default();
        let mesh = build_synthetic_humanoid(&deformer);
        let base_m = BodyMeasurements::default();

        let lean = AnatomicalPhenotypeParams {
            body_fat: 0.08,
            muscle_mass: 0.25,
            ..Default::default()
        };
        let high_fat = AnatomicalPhenotypeParams {
            body_fat: 0.85,
            muscle_mass: 0.25,
            ..Default::default()
        };
        let muscular = AnatomicalPhenotypeParams {
            body_fat: 0.12,
            muscle_mass: 0.90,
            ..Default::default()
        };

        let (p_lean, _) = deformer.deform_mesh(&mesh.positions, &mesh.normals, &lean, &base_m);
        let (p_fat, _) = deformer.deform_mesh(&mesh.positions, &mesh.normals, &high_fat, &base_m);
        let (p_musc, _) = deformer.deform_mesh(&mesh.positions, &mesh.normals, &muscular, &base_m);

        // Fat substantially increases waist/hip/thigh/arm depots vs lean.
        assert!(
            ring_circumference(&p_fat, &mesh.waist_ring)
                > ring_circumference(&p_lean, &mesh.waist_ring) * 1.08
        );
        assert!(
            ring_circumference(&p_fat, &mesh.hip_ring)
                > ring_circumference(&p_lean, &mesh.hip_ring) * 1.05
        );
        assert!(
            ring_circumference(&p_fat, &mesh.thigh_r_ring)
                > ring_circumference(&p_lean, &mesh.thigh_r_ring) * 1.08
        );
        assert!(
            ring_circumference(&p_fat, &mesh.upper_arm_r_ring)
                > ring_circumference(&p_lean, &mesh.upper_arm_r_ring) * 1.08
        );

        // Muscle builds chest and arms more strongly than waist abdomen.
        let chest_gain = ring_circumference(&p_musc, &mesh.chest_ring)
            / ring_circumference(&p_lean, &mesh.chest_ring);
        let waist_gain = ring_circumference(&p_musc, &mesh.waist_ring)
            / ring_circumference(&p_lean, &mesh.waist_ring);
        let arm_gain = ring_circumference(&p_musc, &mesh.upper_arm_r_ring)
            / ring_circumference(&p_lean, &mesh.upper_arm_r_ring);
        assert!(
            chest_gain > waist_gain,
            "muscle should build chest more than waist: {chest_gain} vs {waist_gain}"
        );
        assert!(
            arm_gain > 1.12,
            "muscle should meaningfully expand upper arm: {arm_gain}"
        );

        // Non-finite inputs degrade safely into strictly finite positions and normals.
        let bad_p = AnatomicalPhenotypeParams {
            age_years: f32::NAN,
            muscle_mass: f32::INFINITY,
            body_fat: f32::NEG_INFINITY,
            bone_frame_robustness: f32::NAN,
            ribcage_depth: -5.0,
            abdominal_distension: 99.0,
            posture_arch: f32::INFINITY,
            ..Default::default()
        };
        let bad_m = BodyMeasurements {
            height_cm: f32::NAN,
            chest_cm: -10.0,
            waist_cm: f32::INFINITY,
            hips_cm: f32::NEG_INFINITY,
            inseam_cm: f32::NAN,
            shoulder_width_cm: 999.0,
            arm_length_cm: f32::NAN,
        };
        let (safe_pos, safe_nrm) =
            deformer.deform_mesh(&mesh.positions, &mesh.normals, &bad_p, &bad_m);
        assert!(safe_pos.iter().all(|v| v.is_finite()));
        assert!(safe_nrm.iter().all(|n| n.is_finite()));
    }

    #[test]
    fn male_pectoral_flattening_is_monotonic_and_crease_free() {
        let ref_m = BodyMeasurements {
            height_cm: 172.0,
            chest_cm: 86.0,
            waist_cm: 64.0,
            hips_cm: 91.0,
            inseam_cm: 80.0,
            shoulder_width_cm: 41.0,
            arm_length_cm: 49.0,
        };
        let ref_p = AnatomicalPhenotypeParams {
            age_years: 26.0,
            sex_spectrum: 0.08,
            muscle_mass: 0.42,
            body_fat: 0.24,
            bone_frame_robustness: 0.42,
            shoulder_to_hip_ratio: 1.15,
            pelvic_tilt_deg: 3.0,
            ribcage_depth: 0.95,
            abdominal_distension: 0.0,
            posture_arch: 0.0,
            skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(26.0),
        };
        let deformer = AnatomicalBodySegmentDeformer::with_arm_abduction_deg(ref_m, ref_p, 35.5);

        // Build a dense anterior sagittal breast meridian over UpperSpine (`t ∈ [0.10, 0.90]`)
        // including a realistic female bust dome (apex near `t = 0.50`, +5.5cm) and subtle
        // inframammary recess (near `t = 0.34`).
        let upper = deformer.segments[BodyBoneSegment::UpperSpine.index()];
        let sample_count = 33_usize;
        let mut positions = Vec::with_capacity(sample_count);
        let mut normals = Vec::with_capacity(sample_count);
        let mut ts = Vec::with_capacity(sample_count);
        for i in 0..sample_count {
            let t = 0.10 + 0.80 * (i as f32) / ((sample_count - 1) as f32);
            let y = upper.start.y + (upper.end.y - upper.start.y) * t;
            let bust_dome = 0.055 * gaussian_c2(t, 0.50, 0.11);
            let infra_recess = -0.012 * gaussian_c2(t, 0.33, 0.05);
            let z = 0.095 + bust_dome + infra_recess;
            // Sample along left-pectoral line (`x = -0.045`) where breast apex peaks.
            positions.push(Vec3::new(-0.045, y, z));
            normals.push(Vec3::new(-0.15, 0.0, 0.99).normalize());
            ts.push(t);
        }

        let apex_idx = ts
            .iter()
            .enumerate()
            .min_by(|a, b| (a.1 - 0.50).abs().total_cmp(&(b.1 - 0.50).abs()))
            .unwrap()
            .0;

        // Sweep sex_spectrum from female (0.08) across neutral (0.5) to full male (1.0)
        // with chest/muscle/fat held constant.
        let mut prev_apex_z = f32::INFINITY;
        let mut female_apex_z = 0.0_f32;
        let mut male_pos = Vec::new();
        for sex in [0.08_f32, 0.50, 0.65, 0.82, 0.95, 1.0] {
            let p = AnatomicalPhenotypeParams {
                sex_spectrum: sex,
                ..ref_p
            };
            let (out_p, out_n) = deformer.deform_mesh(&positions, &normals, &p, &ref_m);
            assert!(out_p.iter().all(|v| v.is_finite()));
            assert!(
                out_n
                    .iter()
                    .all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3)
            );
            let apex_z = out_p[apex_idx].z;
            if sex == 0.08 {
                female_apex_z = apex_z;
            } else if sex <= 0.50 {
                assert!(
                    apex_z <= prev_apex_z + 1e-5,
                    "sex={sex}: anterior chest Z must not increase (got {apex_z}, prev {prev_apex_z})"
                );
            } else {
                assert!(
                    apex_z < prev_apex_z && apex_z < female_apex_z,
                    "sex={sex}: male anterior chest Z must decrease monotonically (got {apex_z}, prev {prev_apex_z}, female {female_apex_z})"
                );
            }
            if sex == 1.0 {
                male_pos = out_p;
            }
            prev_apex_z = apex_z;
        }

        // Significant pectoral flattening (at least 3.5cm reduction off a 5.5cm breast mound).
        assert!(
            female_apex_z - male_pos[apex_idx].z > 0.035,
            "male pectoral plate must substantially flatten female bust ({female_apex_z} vs {})",
            male_pos[apex_idx].z
        );

        // Curvature smoothness check along the flattened male meridian (no sharp creases/spikes).
        let mut max_second_diff = 0.0_f32;
        for w in male_pos.windows(3) {
            let d2 = (w[2].z - 2.0 * w[1].z + w[0].z).abs();
            max_second_diff = max_second_diff.max(d2);
        }
        assert!(
            max_second_diff < 0.008,
            "flattened male pectoral profile must be crease-free (max |d2z| = {max_second_diff})"
        );
    }

    #[test]
    fn male_broad_heavy_iliac_oblique_waist_transition_is_smooth() {
        use crate::body_mhr::PersonaBodyPreset;

        let deformer = AnatomicalBodySegmentDeformer::default();
        let pelvis = deformer.segments[BodyBoneSegment::Pelvis.index()];
        let upper = deformer.segments[BodyBoneSegment::UpperSpine.index()];

        // Sample a smooth lateral torso profile spanning Pelvis -> LowerSpine -> UpperSpine.
        let count = 41_usize;
        let mut positions = Vec::with_capacity(count);
        let mut normals = Vec::with_capacity(count);
        for i in 0..count {
            let u = (i as f32) / ((count - 1) as f32);
            let y = pelvis.start.y + (upper.end.y - pelvis.start.y) * u;
            positions.push(Vec3::new(0.155, y, 0.0));
            normals.push(Vec3::X);
        }

        let heavy_p = PersonaBodyPreset::MaleBroadHeavy.phenotype();
        let heavy_m = PersonaBodyPreset::MaleBroadHeavy.measurements();
        let (out_p, out_n) = deformer.deform_mesh(&positions, &normals, &heavy_p, &heavy_m);
        assert!(out_p.iter().all(|v| v.is_finite()));
        assert!(
            out_n
                .iter()
                .all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3)
        );

        // Sample Pelvis -> LowerSpine -> mid-UpperSpine (0.0..=0.72) to verify the iliac
        // crest, oblique, and waist transition stays smooth (excluding the neck taper at 0.80+).
        let torso_count = ((count as f32) * 0.72).round() as usize;
        let mut max_d2x = 0.0_f32;
        let mut max_idx = 1_usize;
        for (i, w) in out_p[..torso_count].windows(3).enumerate() {
            let d2 = (w[2].x - 2.0 * w[1].x + w[0].x).abs();
            if d2 > max_d2x {
                max_d2x = d2;
                max_idx = i + 1;
            }
        }
        let u_peak = (max_idx as f32) / ((count - 1) as f32);
        assert!(
            max_d2x < 0.004,
            "MaleBroadHeavy lateral iliac/oblique contour must be smooth (max |d2x| = {max_d2x} at idx={max_idx}, u={u_peak:.3}, x=[{:.4}, {:.4}, {:.4}], y={:.3})",
            out_p[max_idx - 1].x,
            out_p[max_idx].x,
            out_p[max_idx + 1].x,
            out_p[max_idx].y,
        );
    }

    #[test]
    fn male_craniofacial_and_scm_neck_sculpting_applies_only_above_half() {
        let deformer = AnatomicalBodySegmentDeformer::default();
        let head = deformer.segments[BodyBoneSegment::Head.index()];
        let neck = deformer.segments[BodyBoneSegment::Neck.index()];
        let head_len = (head.end - head.start).length();

        let brow = Vec3::new(0.0, head.start.y + head_len * 0.58, 0.085);
        let jaw_r = Vec3::new(0.068, head.start.y + head_len * 0.23, 0.020);
        let chin = Vec3::new(0.018, head.start.y + head_len * 0.09, 0.062);
        let scm_r = Vec3::new(
            0.048,
            neck.start.y + (neck.end.y - neck.start.y) * 0.48,
            0.022,
        );
        let positions = [brow, jaw_r, chin, scm_r];
        let normals = [
            Vec3::Z,
            Vec3::new(0.95, 0.0, 0.31).normalize(),
            Vec3::new(0.3, 0.0, 0.95).normalize(),
            Vec3::new(0.9, 0.0, 0.44).normalize(),
        ];

        let base_m = BodyMeasurements::default();
        let neutral_p = AnatomicalPhenotypeParams {
            sex_spectrum: 0.50,
            ..Default::default()
        };
        let male_p = AnatomicalPhenotypeParams {
            sex_spectrum: 0.98,
            ..Default::default()
        };
        let (p_neutral, _) = deformer.deform_mesh(&positions, &normals, &neutral_p, &base_m);
        let (p_male, _) = deformer.deform_mesh(&positions, &normals, &male_p, &base_m);

        assert!(p_male[0].z > p_neutral[0].z + 0.003, "male brow ridge must project forward");
        assert!(p_male[1].x > p_neutral[1].x + 0.003, "male mandibular jaw must widen");
        assert!(p_male[2].x > p_neutral[2].x + 0.001, "male chin must broaden");
        assert!(p_male[2].z > p_neutral[2].z + 0.002, "male chin must project slightly");
        assert!(
            p_male[3].x > p_neutral[3].x + 0.003,
            "male SCM neck must thicken: {} -> {}",
            p_neutral[3].x,
            p_male[3].x
        );
    }
}
