// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Queryable volumetric internal anatomy in any pose.
//!
//! Inspired by *FASCIA: Seeing Beneath the Surface* (arXiv:2611.29970,
//! Nov 2026). Models 12 canonical skeletal landmark capsules diffeomorphically
//! scaled to an [`AnatomyProfile`], updates them pose-covariantly around rest
//! landmark centres, and evaluates continuous subsurface layer depths
//! (skin, adipose, muscle, cortical bone), hormone-aware regional fat depots,
//! bony prominence, local compliance, and effective shear modulus (kPa) with
//! zero steady-state heap allocations.
//!
//! Space: canonical metres, `+Y` up (feet at `y = 0`), facing `+Z`, `+X` left.

#![forbid(unsafe_code)]

use bevy_math::{Quat, Vec3};

/// Reference standing height (m) for canonical landmark coordinates.
const REF_HEIGHT_M: f32 = 1.72;
/// Reference body-mass index (kg/m^2) for mild skeletal frame scaling.
const REF_BMI: f32 = 22.5;

/// Effective shear modulus (kPa) of shallow cortical bony landmarks.
const KPA_BONE: f32 = 45.0;
/// Effective shear modulus (kPa) of firm skeletal muscle.
const KPA_MUSCLE: f32 = 8.5;
/// Effective shear modulus (kPa) of soft subcutaneous adipose tissue.
const KPA_ADIPOSE: f32 = 1.8;

/// Hard upper bound (mm) on projected bony landmark surface relief.
const MAX_RELIEF_MM: f32 = 12.0;

/// E-folding adipose padding thickness (mm) that masks bony landmark relief.
const RELIEF_PAD_SCALE_MM: f32 = 8.5;

/// Canonical palpable bony landmarks tracked beneath the skin surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BonyLandmark {
    /// Left collarbone (sternoclavicular joint to acromion).
    ClavicleLeft,
    /// Right collarbone (sternoclavicular joint to acromion).
    ClavicleRight,
    /// Left scapular spine / upper blade ridge.
    ScapulaLeft,
    /// Right scapular spine / upper blade ridge.
    ScapulaRight,
    /// Central thoracic ribcage volume.
    Ribcage,
    /// Left iliac crest (pelvic brim).
    IliacCrestLeft,
    /// Right iliac crest (pelvic brim).
    IliacCrestRight,
    /// Left kneecap.
    PatellaLeft,
    /// Right kneecap.
    PatellaRight,
    /// Mandibular symphysis / jawline ridge.
    ///
    /// Approximated as a single horizontal capsule across the symphysis/chin
    /// rather than separate left/right mandibular rami.
    Mandible,
    /// Left zygomatic arch (cheekbone).
    ZygomaLeft,
    /// Right zygomatic arch (cheekbone).
    ZygomaRight,
}

impl BonyLandmark {
    /// All 12 canonical bony landmarks in stable index order.
    pub const ALL: [Self; 12] = [
        Self::ClavicleLeft,
        Self::ClavicleRight,
        Self::ScapulaLeft,
        Self::ScapulaRight,
        Self::Ribcage,
        Self::IliacCrestLeft,
        Self::IliacCrestRight,
        Self::PatellaLeft,
        Self::PatellaRight,
        Self::Mandible,
        Self::ZygomaLeft,
        Self::ZygomaRight,
    ];

    /// Stable array index in `0..12` matching [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::ClavicleLeft => 0,
            Self::ClavicleRight => 1,
            Self::ScapulaLeft => 2,
            Self::ScapulaRight => 3,
            Self::Ribcage => 4,
            Self::IliacCrestLeft => 5,
            Self::IliacCrestRight => 6,
            Self::PatellaLeft => 7,
            Self::PatellaRight => 8,
            Self::Mandible => 9,
            Self::ZygomaLeft => 10,
            Self::ZygomaRight => 11,
        }
    }

    /// Spatial falloff radius (mm) for landmark proximity influence.
    const fn falloff_mm(self) -> f32 {
        match self {
            Self::Ribcage => 42.0,
            Self::ScapulaLeft | Self::ScapulaRight => 32.0,
            Self::IliacCrestLeft | Self::IliacCrestRight => 30.0,
            Self::PatellaLeft | Self::PatellaRight => 28.0,
            Self::ClavicleLeft | Self::ClavicleRight => 26.0,
            Self::Mandible | Self::ZygomaLeft | Self::ZygomaRight => 20.0,
        }
    }

    /// Inherent geometric sharpness factor of the bony ridge (`0..=1`).
    const fn sharpness(self) -> f32 {
        match self {
            Self::ClavicleLeft | Self::ClavicleRight => 1.00,
            Self::PatellaLeft | Self::PatellaRight => 0.96,
            Self::IliacCrestLeft | Self::IliacCrestRight => 0.90,
            Self::ZygomaLeft | Self::ZygomaRight => 0.88,
            Self::Mandible => 0.86,
            Self::ScapulaLeft | Self::ScapulaRight => 0.82,
            Self::Ribcage => 0.72,
        }
    }

    /// Minimum fraction of base subcutaneous fat retained right over the crest.
    const fn crest_fat_floor(self) -> f32 {
        match self {
            Self::ClavicleLeft | Self::ClavicleRight => 0.34,
            Self::PatellaLeft | Self::PatellaRight => 0.32,
            Self::ZygomaLeft | Self::ZygomaRight | Self::Mandible => 0.36,
            Self::IliacCrestLeft | Self::IliacCrestRight => 0.42,
            Self::ScapulaLeft | Self::ScapulaRight => 0.48,
            Self::Ribcage => 0.62,
        }
    }

    /// Minimum fraction of base muscle depth retained right over the crest.
    const fn crest_muscle_floor(self) -> f32 {
        match self {
            Self::ClavicleLeft | Self::ClavicleRight => 0.14,
            Self::PatellaLeft | Self::PatellaRight => 0.12,
            Self::IliacCrestLeft | Self::IliacCrestRight => 0.22,
            Self::ZygomaLeft | Self::ZygomaRight | Self::Mandible => 0.18,
            Self::ScapulaLeft | Self::ScapulaRight => 0.34,
            Self::Ribcage => 0.48,
        }
    }

    /// Peak outward surface relief gain (mm) when lean (`body_fat_frac <= 14%`).
    const fn relief_gain_mm(self) -> f32 {
        match self {
            Self::ClavicleLeft | Self::ClavicleRight => 7.5,
            Self::PatellaLeft | Self::PatellaRight => 7.0,
            Self::IliacCrestLeft | Self::IliacCrestRight => 6.5,
            Self::ScapulaLeft | Self::ScapulaRight => 5.5,
            Self::Ribcage => 4.5,
            Self::ZygomaLeft | Self::ZygomaRight => 4.5,
            Self::Mandible => 4.0,
        }
    }
}

/// Anthropometric and endocrine parameters governing volumetric tissue layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyProfile {
    /// Standing height in metres.
    pub height_m: f32,
    /// Total body mass in kilograms.
    pub mass_kg: f32,
    /// Total body-fat fraction (`0.05..=0.55`).
    pub body_fat_frac: f32,
    /// Skeletal muscle mass fraction (`0.20..=0.60`).
    pub muscle_mass_frac: f32,
    /// Regional adipose distribution (`-1.0` estrogenic/gynoid .. `+1.0` androgenic/android).
    pub hormone_balance: f32,
    /// Chronological age in years.
    pub age_years: f32,
}

impl AnatomyProfile {
    /// Low-body-fat athletic build with sharp palpable bony relief.
    #[must_use]
    pub const fn lean_athlete() -> Self {
        Self {
            height_m: 1.80,
            mass_kg: 76.0,
            body_fat_frac: 0.10,
            muscle_mass_frac: 0.48,
            hormone_balance: 0.65,
            age_years: 25.0,
        }
    }

    /// Everyday balanced adult reference build.
    #[must_use]
    pub const fn average() -> Self {
        Self {
            height_m: 1.72,
            mass_kg: 72.0,
            body_fat_frac: 0.22,
            muscle_mass_frac: 0.36,
            hormone_balance: 0.0,
            age_years: 32.0,
        }
    }

    /// Higher-adipose estrogenic/gynoid build with smoothly padded landmarks.
    #[must_use]
    pub const fn curvy() -> Self {
        Self {
            height_m: 1.66,
            mass_kg: 74.0,
            body_fat_frac: 0.32,
            muscle_mass_frac: 0.30,
            hormone_balance: -0.75,
            age_years: 29.0,
        }
    }

    /// Older adult build with modestly thinner dermis and reduced muscle mass.
    #[must_use]
    pub const fn elder() -> Self {
        Self {
            height_m: 1.65,
            mass_kg: 66.0,
            body_fat_frac: 0.27,
            muscle_mass_frac: 0.26,
            hormone_balance: -0.15,
            age_years: 74.0,
        }
    }

    /// Returns a finite, physiologically clamped copy of this profile.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let fallback = Self::average();
        let height_m = finite_or(self.height_m, fallback.height_m).clamp(1.20, 2.30);
        let mass_kg = finite_or(self.mass_kg, fallback.mass_kg).clamp(30.0, 250.0);
        let body_fat_frac = finite_or(self.body_fat_frac, fallback.body_fat_frac).clamp(0.05, 0.55);
        let muscle_mass_frac =
            finite_or(self.muscle_mass_frac, fallback.muscle_mass_frac).clamp(0.20, 0.60);
        let hormone_balance =
            finite_or(self.hormone_balance, fallback.hormone_balance).clamp(-1.0, 1.0);
        let age_years = finite_or(self.age_years, fallback.age_years).clamp(16.0, 110.0);
        Self {
            height_m,
            mass_kg,
            body_fat_frac,
            muscle_mass_frac,
            hormone_balance,
            age_years,
        }
    }

    fn bmi(self) -> f32 {
        let h2 = self.height_m * self.height_m;
        if h2 > 1e-4 {
            (self.mass_kg / h2).clamp(14.0, 50.0)
        } else {
            REF_BMI
        }
    }
}

impl Default for AnatomyProfile {
    fn default() -> Self {
        Self::average()
    }
}

/// World-space capsule representing one palpable bony landmark volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoneCapsule {
    /// Landmark identity.
    pub landmark: BonyLandmark,
    /// First capsule segment endpoint in metres.
    pub a: Vec3,
    /// Second capsule segment endpoint in metres.
    pub b: Vec3,
    /// Capsule cross-sectional radius in metres.
    pub radius_m: f32,
}

impl BoneCapsule {
    /// Midpoint of the capsule segment in metres.
    #[must_use]
    pub fn center(&self) -> Vec3 {
        0.5 * (self.a + self.b)
    }

    /// Exact signed distance from `p` to the capsule surface in metres.
    ///
    /// Positive outside the bone surface, zero on the surface, negative inside.
    /// Returns `f32::INFINITY` if `p` or capsule geometry is non-finite.
    #[must_use]
    pub fn distance_to_point(&self, p: Vec3) -> f32 {
        if !p.is_finite() || !self.a.is_finite() || !self.b.is_finite() {
            return f32::INFINITY;
        }
        let ab = self.b - self.a;
        let ab_len_sq = ab.length_squared();
        let closest = if ab_len_sq > 1e-12 {
            let t = ((p - self.a).dot(ab) / ab_len_sq).clamp(0.0, 1.0);
            self.a + ab * t
        } else {
            self.a
        };
        let r = finite_or(self.radius_m, 0.0).max(0.0);
        let d = (p - closest).length() - r;
        if d.is_finite() { d } else { f32::INFINITY }
    }
}

/// Cumulative subsurface anatomy sample evaluated at a world-space point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnatomyDepthSample {
    /// Cumulative depth from surface to bottom of dermis (mm).
    pub skin_thickness_mm: f32,
    /// Cumulative depth from surface to bottom of subcutaneous adipose (mm).
    pub fat_depth_mm: f32,
    /// Cumulative depth from surface to bottom of skeletal muscle (mm).
    pub muscle_depth_mm: f32,
    /// Cumulative depth from surface to underlying cortical bone (mm).
    pub bone_depth_mm: f32,
    /// Nearest tracked bony landmark.
    pub nearest_landmark: BonyLandmark,
    /// Visual/palpable prominence of the nearest landmark (`0.0` hidden .. `1.0` sharp).
    pub landmark_prominence: f32,
    /// Normalized local tissue compliance (`0.0` hard bone .. `1.0` soft adipose).
    pub local_compliance: f32,
}

/// Pose-covariant volumetric internal anatomy model for one adult body.
#[derive(Clone, Debug)]
pub struct FasciaAnatomyModel {
    profile: AnatomyProfile,
    rest_capsules: [BoneCapsule; 12],
    capsules: [BoneCapsule; 12],
}

impl FasciaAnatomyModel {
    /// Builds all 12 diffeomorphically scaled bone capsules from `profile`.
    #[must_use]
    pub fn from_profile(profile: AnatomyProfile) -> Self {
        let p = profile.sanitized();
        let rest_capsules = build_rest_capsules(p);
        Self {
            profile: p,
            rest_capsules,
            capsules: rest_capsules,
        }
    }

    /// Current posed bone capsules in canonical Y-up metres.
    #[must_use]
    pub fn capsules(&self) -> &[BoneCapsule; 12] {
        &self.capsules
    }

    /// Sanitized anthropometric profile used to construct this model.
    #[must_use]
    pub fn profile(&self) -> AnatomyProfile {
        self.profile
    }

    /// Applies a pose-covariant rigid transform around the landmark's rest centre.
    ///
    /// Always transforms from the rest capsule so repeated per-frame updates
    /// never accumulate numerical drift. Non-finite inputs are sanitized to
    /// identity rotation and zero offset.
    pub fn set_landmark_transform(&mut self, landmark: BonyLandmark, rot: Quat, offset: Vec3) {
        let idx = landmark.index();
        let rest = self.rest_capsules[idx];
        let safe_rot = if rot.is_finite() && rot.length_squared() > 1e-12 {
            rot.normalize()
        } else {
            Quat::IDENTITY
        };
        let safe_offset = if offset.is_finite() {
            offset
        } else {
            Vec3::ZERO
        };
        let center = rest.center();
        self.capsules[idx] = BoneCapsule {
            landmark: rest.landmark,
            a: center + safe_rot * (rest.a - center) + safe_offset,
            b: center + safe_rot * (rest.b - center) + safe_offset,
            radius_m: rest.radius_m,
        };
    }

    /// Resets all 12 landmarks back to their canonical rest pose.
    pub fn reset_pose(&mut self) {
        self.capsules = self.rest_capsules;
    }

    /// Queries subsurface tissue layer depths, landmark prominence, and compliance.
    ///
    /// Guarantees `0.0 <= skin <= fat <= muscle <= bone` with all finite outputs
    /// and zero heap allocations.
    #[must_use]
    pub fn query_depth(&self, world_pos: Vec3) -> AnatomyDepthSample {
        if !world_pos.is_finite() {
            let skin = self.base_skin_mm(0.5, 0.0, 0.0);
            let fat = skin + self.base_fat_mm();
            let muscle = fat + self.base_muscle_mm();
            return AnatomyDepthSample {
                skin_thickness_mm: skin,
                fat_depth_mm: fat,
                muscle_depth_mm: muscle,
                bone_depth_mm: muscle,
                nearest_landmark: BonyLandmark::Ribcage,
                landmark_prominence: 0.0,
                local_compliance: 0.75,
            };
        }

        let (nearest_landmark, nearest_dist_m) = self.nearest_capsule(world_pos);
        let dist_mm = nearest_dist_m.max(0.0) * 1000.0;

        let yn = (world_pos.y / self.profile.height_m).clamp(0.0, 1.5);
        let ax = world_pos.x.abs() / self.profile.height_m;
        let zf = world_pos.z / self.profile.height_m;

        let falloff_mm = nearest_landmark.falloff_mm();
        let ratio = dist_mm / falloff_mm;
        let bone_prox = (-ratio * ratio).exp().clamp(0.0, 1.0);

        let raw_skin_mm = self.base_skin_mm(yn, zf, bone_prox).max(0.0);

        let regional_fat = self.regional_fat_factor(yn, ax, zf);
        let crest_fat_scale = lerp(1.0, nearest_landmark.crest_fat_floor(), bone_prox);
        let raw_fat_mm = (self.base_fat_mm() * regional_fat * crest_fat_scale).max(0.0);

        let regional_muscle = self.regional_muscle_factor(yn, zf);
        let crest_muscle_scale = lerp(1.0, nearest_landmark.crest_muscle_floor(), bone_prox);
        let raw_muscle_mm = (self.base_muscle_mm() * regional_muscle * crest_muscle_scale).max(0.0);

        let fat_mask = (-raw_fat_mm / RELIEF_PAD_SCALE_MM).exp();
        let landmark_prominence = (bone_prox * fat_mask * nearest_landmark.sharpness()).clamp(0.0, 1.0);

        let adipose_ratio =
            (raw_fat_mm / (raw_fat_mm + raw_muscle_mm.max(1.0))).clamp(0.0, 1.0);
        let fat_softness = smoothstep(2.0, 20.0, raw_fat_mm);
        let tissue_compliance = lerp(
            0.45,
            1.0,
            (0.55 * adipose_ratio + 0.45 * fat_softness).clamp(0.0, 1.0),
        );
        let local_compliance =
            (tissue_compliance * (1.0 - landmark_prominence.powf(0.85))).clamp(0.0, 1.0);

        let raw_total_mm = raw_skin_mm + raw_fat_mm + raw_muscle_mm;
        let (skin_thickness_mm, fat_depth_mm, muscle_depth_mm) =
            if dist_mm < raw_total_mm && raw_total_mm > 1e-6 {
                let scale = (dist_mm / raw_total_mm).clamp(0.0, 1.0);
                let s = (raw_skin_mm * scale).clamp(0.0, dist_mm);
                let f = ((raw_skin_mm + raw_fat_mm) * scale).clamp(s, dist_mm);
                let m = dist_mm.max(f);
                (s, f, m)
            } else {
                let s = raw_skin_mm;
                let f = (s + raw_fat_mm).max(s);
                let m = (f + raw_muscle_mm).max(f);
                (s, f, m)
            };
        let bone_depth_mm = dist_mm.max(muscle_depth_mm);

        AnatomyDepthSample {
            skin_thickness_mm,
            fat_depth_mm,
            muscle_depth_mm,
            bone_depth_mm,
            nearest_landmark,
            landmark_prominence,
            local_compliance,
        }
    }

    /// Evaluates effective local shear modulus in kPa (`~1.8` adipose, `~8.5` muscle, `~45.0` bone).
    ///
    /// Suitable for passing directly into `KelvinletDeformer::sample_displacement_with_modulus`.
    /// Performs zero heap allocations.
    #[must_use]
    pub fn local_elasticity_kpa(&self, world_pos: Vec3) -> f32 {
        let c = self.query_depth(world_pos).local_compliance.clamp(0.0, 1.0);
        let ln_kpa = if c <= 0.5 {
            let t = smoothstep(0.0, 0.5, c);
            lerp(KPA_BONE.ln(), KPA_MUSCLE.ln(), t)
        } else {
            let t = smoothstep(0.5, 1.0, c);
            lerp(KPA_MUSCLE.ln(), KPA_ADIPOSE.ln(), t)
        };
        let kpa = ln_kpa.exp();
        if kpa.is_finite() {
            kpa.clamp(KPA_ADIPOSE, KPA_BONE)
        } else {
            KPA_MUSCLE
        }
    }

    /// Projects subtle outward surface relief over shallow bony landmarks.
    ///
    /// Intended for single-pass application to an undeformed rest mesh; calling
    /// it repeatedly on already-displaced vertices compounds outward relief and
    /// shifts each vertex's sampled landmark distance.
    ///
    /// Reveals sharper ridges on lean builds (`body_fat_frac <= 0.14`) and pads
    /// smoothly at higher body fat (`body_fat_frac >= 0.28`). Safely processes
    /// `positions.len().min(normals.len())` vertices, skips non-finite entries,
    /// clamps per-vertex displacement to `<= 12.0 mm`, and returns peak relief (mm).
    pub fn apply_bony_landmark_relief(&self, positions: &mut [Vec3], normals: &[Vec3]) -> f32 {
        let count = positions.len().min(normals.len());
        if count == 0 {
            return 0.0;
        }

        let lean_factor = 1.0 - smoothstep(0.14, 0.28, self.profile.body_fat_frac);
        let pad_factor = smoothstep(0.20, 0.36, self.profile.body_fat_frac);
        let mut peak_mm = 0.0_f32;

        for i in 0..count {
            let pos = positions[i];
            let n = normals[i];
            if !pos.is_finite() || !n.is_finite() {
                continue;
            }
            let n_len_sq = n.length_squared();
            if n_len_sq <= 1e-12 {
                continue;
            }
            let n_unit = n / n_len_sq.sqrt();
            let sample = self.query_depth(pos);
            let ridge_mm =
                sample.landmark_prominence * lean_factor * sample.nearest_landmark.relief_gain_mm();
            let pad_mm = sample.landmark_prominence * pad_factor * 1.4;
            let disp_mm = (ridge_mm + pad_mm).clamp(0.0, MAX_RELIEF_MM);
            if disp_mm > 0.0 {
                let updated = pos + n_unit * (disp_mm * 0.001);
                if updated.is_finite() {
                    positions[i] = updated;
                    peak_mm = peak_mm.max(disp_mm);
                }
            }
        }

        peak_mm
    }

    fn nearest_capsule(&self, p: Vec3) -> (BonyLandmark, f32) {
        let mut best_landmark = self.capsules[0].landmark;
        let mut best_dist = self.capsules[0].distance_to_point(p);
        for cap in &self.capsules[1..] {
            let d = cap.distance_to_point(p);
            if d < best_dist {
                best_dist = d;
                best_landmark = cap.landmark;
            }
        }
        (best_landmark, best_dist)
    }

    fn base_skin_mm(&self, yn: f32, zf: f32, bone_prox: f32) -> f32 {
        let facial = smoothstep(0.84, 0.90, yn);
        let back_torso = smoothstep(0.02, -0.05, zf) * gauss(yn, 0.68, 0.14);
        let mut dermis = lerp(1.90, 1.35, facial);
        dermis = lerp(dermis, 2.60, back_torso * (1.0 - facial));
        dermis = lerp(dermis, 1.45, bone_prox * 0.65);

        // Mild age-related dermal thinning.
        let age_t = smoothstep(35.0, 85.0, self.profile.age_years);
        let age_scale = lerp(1.0, 0.78, age_t);
        (dermis * age_scale).clamp(0.90, 3.50)
    }

    fn base_fat_mm(&self) -> f32 {
        let bf_norm = ((self.profile.body_fat_frac - 0.05) / 0.50).clamp(0.0, 1.0);
        3.0 + bf_norm * 22.0 + bf_norm * bf_norm * 26.0
    }

    fn base_muscle_mm(&self) -> f32 {
        let m_norm = ((self.profile.muscle_mass_frac - 0.20) / 0.40).clamp(0.0, 1.0);
        let age_t = smoothstep(40.0, 85.0, self.profile.age_years);
        let age_scale = lerp(1.0, 0.80, age_t);
        (10.0 + m_norm * 26.0) * age_scale
    }

    fn regional_fat_factor(&self, yn: f32, ax: f32, zf: f32) -> f32 {
        let estrogenic = 0.5 * (1.0 - self.profile.hormone_balance);
        let androgenic = 0.5 * (1.0 + self.profile.hormone_balance);

        let w_ab = gauss(yn, 0.59, 0.075) * smoothstep(-0.02, 0.05, zf);
        let w_gl = gauss(yn, 0.50, 0.080) * smoothstep(0.03, -0.05, zf);
        let w_hip = gauss(yn, 0.52, 0.075) * smoothstep(0.04, 0.09, ax);
        let w_thigh = gauss(yn, 0.41, 0.085);
        let w_chest = gauss(yn, 0.74, 0.065) * smoothstep(0.0, 0.06, zf);
        let w_face = gauss(yn, 0.91, 0.055);
        let w_other = (1.0 - (w_ab + w_gl + w_hip + w_thigh + w_chest + w_face)).clamp(0.0, 1.0);

        let m_ab = 0.55 + 0.95 * androgenic;
        let m_gl = 0.55 + 0.95 * estrogenic;
        let m_hip = 0.60 + 0.85 * estrogenic;
        let m_thigh = 0.65 + 0.65 * estrogenic;
        let m_chest = 0.65 + 0.75 * estrogenic;
        let m_face = 0.38;
        let m_other = 0.78;

        let w_sum = w_ab + w_gl + w_hip + w_thigh + w_chest + w_face + w_other;
        if w_sum > 1e-6 {
            (w_ab * m_ab
                + w_gl * m_gl
                + w_hip * m_hip
                + w_thigh * m_thigh
                + w_chest * m_chest
                + w_face * m_face
                + w_other * m_other)
                / w_sum
        } else {
            m_other
        }
    }

    fn regional_muscle_factor(&self, yn: f32, zf: f32) -> f32 {
        let facial = smoothstep(0.84, 0.90, yn);
        let posterior = smoothstep(0.02, -0.06, zf) * gauss(yn, 0.56, 0.22);
        let thigh = gauss(yn, 0.40, 0.10);
        let body_factor = (0.85 + 0.32 * posterior + 0.22 * thigh).clamp(0.75, 1.35);
        lerp(body_factor, 0.35, facial)
    }
}

fn build_rest_capsules(profile: AnatomyProfile) -> [BoneCapsule; 12] {
    let sy = profile.height_m / REF_HEIGHT_M;
    let bmi_ratio = profile.bmi() / REF_BMI;
    let girth = bmi_ratio.powf(0.28).clamp(0.84, 1.25);
    let frame = bmi_ratio.powf(0.12).clamp(0.92, 1.12);

    let sx = sy * girth;
    let sz = sy * girth;
    let sr = sy * frame;

    // Subtle hormone-linked shoulder vs pelvic frame dimorphism.
    let shoulder_x = 1.0 + 0.055 * profile.hormone_balance;
    let pelvis_x = 1.0 - 0.065 * profile.hormone_balance;

    let cap = |landmark: BonyLandmark, a: [f32; 3], b: [f32; 3], r: f32, x_mul: f32| BoneCapsule {
        landmark,
        a: Vec3::new(a[0] * sx * x_mul, a[1] * sy, a[2] * sz),
        b: Vec3::new(b[0] * sx * x_mul, b[1] * sy, b[2] * sz),
        radius_m: r * sr,
    };

    [
        cap(
            BonyLandmark::ClavicleLeft,
            [0.025, 1.410, 0.095],
            [0.175, 1.425, 0.015],
            0.013,
            shoulder_x,
        ),
        cap(
            BonyLandmark::ClavicleRight,
            [-0.025, 1.410, 0.095],
            [-0.175, 1.425, 0.015],
            0.013,
            shoulder_x,
        ),
        cap(
            BonyLandmark::ScapulaLeft,
            [0.055, 1.340, -0.095],
            [0.155, 1.390, -0.082],
            0.018,
            shoulder_x,
        ),
        cap(
            BonyLandmark::ScapulaRight,
            [-0.055, 1.340, -0.095],
            [-0.155, 1.390, -0.082],
            0.018,
            shoulder_x,
        ),
        cap(
            BonyLandmark::Ribcage,
            [0.000, 1.130, 0.000],
            [0.000, 1.360, 0.000],
            0.118,
            1.0,
        ),
        cap(
            BonyLandmark::IliacCrestLeft,
            [0.115, 0.955, 0.055],
            [0.145, 0.975, -0.035],
            0.020,
            pelvis_x,
        ),
        cap(
            BonyLandmark::IliacCrestRight,
            [-0.115, 0.955, 0.055],
            [-0.145, 0.975, -0.035],
            0.020,
            pelvis_x,
        ),
        cap(
            BonyLandmark::PatellaLeft,
            [0.095, 0.465, 0.052],
            [0.095, 0.495, 0.054],
            0.024,
            1.0,
        ),
        cap(
            BonyLandmark::PatellaRight,
            [-0.095, 0.465, 0.052],
            [-0.095, 0.495, 0.054],
            0.024,
            1.0,
        ),
        cap(
            BonyLandmark::Mandible,
            [-0.048, 1.525, 0.068],
            [0.048, 1.525, 0.068],
            0.018,
            1.0,
        ),
        cap(
            BonyLandmark::ZygomaLeft,
            [0.048, 1.595, 0.078],
            [0.068, 1.598, 0.040],
            0.014,
            1.0,
        ),
        cap(
            BonyLandmark::ZygomaRight,
            [-0.048, 1.595, 0.078],
            [-0.068, 1.598, 0.040],
            0.014,
            1.0,
        ),
    ]
}

#[inline]
fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn gauss(x: f32, center: f32, sigma: f32) -> f32 {
    let d = (x - center) / sigma;
    (-0.5 * d * d).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skin_point_over(model: &FasciaAnatomyModel, landmark: BonyLandmark, dir: Vec3) -> Vec3 {
        let cap = model.capsules()[landmark.index()];
        let n = dir.normalize();
        cap.center() + n * (cap.radius_m + 0.004)
    }

    #[test]
    fn all_twelve_bony_landmark_capsules_built_and_finite() {
        let model = FasciaAnatomyModel::from_profile(AnatomyProfile::default());
        let caps = model.capsules();
        assert_eq!(BonyLandmark::ALL.len(), 12);
        assert_eq!(caps.len(), 12);

        for (idx, &lm) in BonyLandmark::ALL.iter().enumerate() {
            assert_eq!(lm.index(), idx);
            let c = caps[idx];
            assert_eq!(c.landmark, lm);
            assert!(c.a.is_finite());
            assert!(c.b.is_finite());
            assert!(c.radius_m.is_finite() && c.radius_m > 0.0);
        }

        // Canonical left (+X) / right (-X) mirror symmetry.
        let l = caps[BonyLandmark::ClavicleLeft.index()];
        let r = caps[BonyLandmark::ClavicleRight.index()];
        assert!((l.center().x + r.center().x).abs() < 1e-5);
        assert!((l.center().y - r.center().y).abs() < 1e-5);
        assert!((l.center().z - r.center().z).abs() < 1e-5);
    }

    #[test]
    fn body_fat_strictly_decreases_bony_prominence() {
        let mut p_lean = AnatomyProfile::average();
        p_lean.body_fat_frac = 0.10;
        let mut p_high = AnatomyProfile::average();
        p_high.body_fat_frac = 0.32;

        let lean = FasciaAnatomyModel::from_profile(p_lean);
        let high = FasciaAnatomyModel::from_profile(p_high);

        for (lm, dir) in [
            (BonyLandmark::ClavicleLeft, Vec3::new(0.0, 0.3, 1.0)),
            (BonyLandmark::PatellaRight, Vec3::Z),
            (BonyLandmark::IliacCrestLeft, Vec3::new(1.0, 0.2, 0.4)),
            (BonyLandmark::ScapulaRight, Vec3::new(-0.3, 0.2, -1.0)),
        ] {
            let pt = skin_point_over(&lean, lm, dir);
            let s_lean = lean.query_depth(pt);
            let s_high = high.query_depth(pt);
            assert_eq!(s_lean.nearest_landmark, lm);
            assert_eq!(s_high.nearest_landmark, lm);
            assert!(
                s_lean.landmark_prominence > s_high.landmark_prominence + 0.15,
                "expected sharper prominence on lean ({}) vs high fat ({}) at {lm:?}",
                s_lean.landmark_prominence,
                s_high.landmark_prominence
            );
        }
    }

    #[test]
    fn depth_ordering_is_positive_finite_and_monotonic() {
        let profiles = [
            AnatomyProfile::lean_athlete(),
            AnatomyProfile::average(),
            AnatomyProfile::curvy(),
            AnatomyProfile::elder(),
        ];

        for profile in profiles {
            let model = FasciaAnatomyModel::from_profile(profile);
            for ix in -2..=2 {
                for iy in 0..=6 {
                    for iz in -2..=2 {
                        let pt = Vec3::new(ix as f32 * 0.12, iy as f32 * 0.28, iz as f32 * 0.12);
                        let s = model.query_depth(pt);
                        assert!(s.skin_thickness_mm.is_finite());
                        assert!(s.fat_depth_mm.is_finite());
                        assert!(s.muscle_depth_mm.is_finite());
                        assert!(s.bone_depth_mm.is_finite());
                        assert!(s.landmark_prominence.is_finite());
                        assert!(s.local_compliance.is_finite());

                        assert!(0.0 <= s.skin_thickness_mm);
                        assert!(s.skin_thickness_mm <= s.fat_depth_mm);
                        assert!(s.fat_depth_mm <= s.muscle_depth_mm);
                        assert!(s.muscle_depth_mm <= s.bone_depth_mm);
                        assert!((0.0..=1.0).contains(&s.landmark_prominence));
                        assert!((0.0..=1.0).contains(&s.local_compliance));
                    }
                }
            }
        }
    }

    #[test]
    fn pose_transform_moves_only_target_landmark_and_resets() {
        let mut model = FasciaAnatomyModel::from_profile(AnatomyProfile::average());
        let orig_patella = model.capsules()[BonyLandmark::PatellaLeft.index()];
        let orig_clavicle = model.capsules()[BonyLandmark::ClavicleLeft.index()];
        let orig_ribcage = model.capsules()[BonyLandmark::Ribcage.index()];

        let rot = Quat::from_rotation_x(0.6);
        let offset = Vec3::new(0.05, 0.22, 0.30);
        model.set_landmark_transform(BonyLandmark::PatellaLeft, rot, offset);

        let moved_patella = model.capsules()[BonyLandmark::PatellaLeft.index()];
        assert!((moved_patella.center() - (orig_patella.center() + offset)).length() < 1e-5);
        assert_eq!(
            model.capsules()[BonyLandmark::ClavicleLeft.index()],
            orig_clavicle
        );
        assert_eq!(model.capsules()[BonyLandmark::Ribcage.index()], orig_ribcage);

        // Repeating the same call must not drift or accumulate.
        model.set_landmark_transform(BonyLandmark::PatellaLeft, rot, offset);
        let moved_again = model.capsules()[BonyLandmark::PatellaLeft.index()];
        assert!((moved_again.a - moved_patella.a).length() < 1e-6);
        assert!((moved_again.b - moved_patella.b).length() < 1e-6);

        // Moved query point now reads PatellaLeft as shallow bone.
        let moved_query = moved_patella.center() + Vec3::Z * (moved_patella.radius_m + 0.004);
        assert_eq!(
            model.query_depth(moved_query).nearest_landmark,
            BonyLandmark::PatellaLeft
        );

        model.reset_pose();
        assert_eq!(
            model.capsules()[BonyLandmark::PatellaLeft.index()],
            orig_patella
        );
    }

    #[test]
    fn elasticity_contrasts_bone_muscle_and_adipose() {
        let lean = FasciaAnatomyModel::from_profile(AnatomyProfile::lean_athlete());
        let curvy = FasciaAnatomyModel::from_profile(AnatomyProfile::curvy());

        let clavicle_pt = skin_point_over(&lean, BonyLandmark::ClavicleLeft, Vec3::new(0.0, 0.3, 1.0));
        let patella_pt = skin_point_over(&lean, BonyLandmark::PatellaLeft, Vec3::Z);
        let abdomen_fat_pt = Vec3::new(0.0, 0.98, 0.14);
        let thigh_fat_pt = Vec3::new(0.11, 0.69, 0.05);

        let kpa_clavicle = lean.local_elasticity_kpa(clavicle_pt);
        let kpa_patella = lean.local_elasticity_kpa(patella_pt);
        let kpa_abdomen = curvy.local_elasticity_kpa(abdomen_fat_pt);
        let kpa_thigh = curvy.local_elasticity_kpa(thigh_fat_pt);

        assert!(kpa_clavicle > 25.0, "expected stiff clavicle, got {kpa_clavicle}");
        assert!(kpa_patella > 25.0, "expected stiff patella, got {kpa_patella}");
        assert!(kpa_abdomen < 4.5, "expected soft abdomen fat, got {kpa_abdomen}");
        assert!(kpa_thigh < 5.0, "expected soft thigh fat, got {kpa_thigh}");
        assert!(kpa_clavicle > kpa_abdomen * 6.0);
        assert!(kpa_patella > kpa_thigh * 6.0);
    }

    #[test]
    fn hormone_balance_shifts_regional_adipose_depot_ratio() {
        let mut p_est = AnatomyProfile::average();
        p_est.body_fat_frac = 0.26;
        p_est.hormone_balance = -1.0;

        let mut p_and = p_est;
        p_and.hormone_balance = 1.0;

        let est = FasciaAnatomyModel::from_profile(p_est);
        let and = FasciaAnatomyModel::from_profile(p_and);

        let abdomen = Vec3::new(0.0, 1.02, 0.13);
        let hip_glute = Vec3::new(0.145, 0.88, -0.09);

        let est_ab = est.query_depth(abdomen);
        let and_ab = and.query_depth(abdomen);
        let est_hip = est.query_depth(hip_glute);
        let and_hip = and.query_depth(hip_glute);

        let est_ab_fat = est_ab.fat_depth_mm - est_ab.skin_thickness_mm;
        let and_ab_fat = and_ab.fat_depth_mm - and_ab.skin_thickness_mm;
        let est_hip_fat = est_hip.fat_depth_mm - est_hip.skin_thickness_mm;
        let and_hip_fat = and_hip.fat_depth_mm - and_hip.skin_thickness_mm;

        assert!(and_ab_fat > est_ab_fat);
        assert!(est_hip_fat > and_hip_fat);
        assert!((est_hip_fat / est_ab_fat) > (and_hip_fat / and_ab_fat) * 2.0);
    }

    #[test]
    fn bony_landmark_relief_sharper_when_lean_and_bounded() {
        let lean = FasciaAnatomyModel::from_profile(AnatomyProfile::lean_athlete());
        let curvy = FasciaAnatomyModel::from_profile(AnatomyProfile::curvy());

        let build_pts = |model: &FasciaAnatomyModel| {
            let n_clav = Vec3::new(0.0, 0.3, 1.0).normalize();
            let n_pat = Vec3::Z;
            let n_iliac = Vec3::new(1.0, 0.2, 0.4).normalize();
            let positions = vec![
                skin_point_over(model, BonyLandmark::ClavicleLeft, n_clav),
                skin_point_over(model, BonyLandmark::PatellaLeft, n_pat),
                skin_point_over(model, BonyLandmark::IliacCrestLeft, n_iliac),
            ];
            let normals = vec![n_clav, n_pat, n_iliac];
            (positions, normals)
        };

        let (mut lean_pos, lean_nrm) = build_pts(&lean);
        let (mut curvy_pos, curvy_nrm) = build_pts(&curvy);

        let lean_peak = lean.apply_bony_landmark_relief(&mut lean_pos, &lean_nrm);
        let curvy_peak = curvy.apply_bony_landmark_relief(&mut curvy_pos, &curvy_nrm);

        assert!(lean_peak > curvy_peak);
        assert!(lean_peak > 3.0 && lean_peak <= MAX_RELIEF_MM);
        assert!(curvy_peak >= 0.0 && curvy_peak <= MAX_RELIEF_MM);
    }

    #[test]
    fn non_finite_inputs_and_extreme_profiles_are_sanitized() {
        let extreme = AnatomyProfile {
            height_m: f32::NAN,
            mass_kg: f32::INFINITY,
            body_fat_frac: 99.0,
            muscle_mass_frac: -5.0,
            hormone_balance: f32::NEG_INFINITY,
            age_years: 400.0,
        };
        let mut model = FasciaAnatomyModel::from_profile(extreme);
        let p = model.profile();
        assert!((1.20..=2.30).contains(&p.height_m));
        assert!((30.0..=250.0).contains(&p.mass_kg));
        assert!((0.05..=0.55).contains(&p.body_fat_frac));
        assert!((0.20..=0.60).contains(&p.muscle_mass_frac));
        assert!((-1.0..=1.0).contains(&p.hormone_balance));
        assert!((16.0..=110.0).contains(&p.age_years));

        model.set_landmark_transform(
            BonyLandmark::ClavicleLeft,
            Quat::from_xyzw(f32::NAN, 0.0, 0.0, 0.0),
            Vec3::new(f32::INFINITY, f32::NAN, 0.0),
        );
        let cap = model.capsules()[BonyLandmark::ClavicleLeft.index()];
        assert!(cap.a.is_finite() && cap.b.is_finite());

        for bad in [
            Vec3::new(f32::NAN, 1.0, 0.0),
            Vec3::new(0.0, f32::INFINITY, 0.0),
            Vec3::splat(f32::NEG_INFINITY),
        ] {
            let s = model.query_depth(bad);
            assert!(s.skin_thickness_mm.is_finite());
            assert!(s.fat_depth_mm.is_finite());
            assert!(s.muscle_depth_mm.is_finite());
            assert!(s.bone_depth_mm.is_finite());
            assert!(s.skin_thickness_mm <= s.fat_depth_mm);
            assert!(s.fat_depth_mm <= s.muscle_depth_mm);
            assert!(s.muscle_depth_mm <= s.bone_depth_mm);

            let kpa = model.local_elasticity_kpa(bad);
            assert!(kpa.is_finite() && (KPA_ADIPOSE..=KPA_BONE).contains(&kpa));
        }
    }

    #[test]
    fn mismatched_relief_slices_do_not_panic() {
        let model = FasciaAnatomyModel::from_profile(AnatomyProfile::lean_athlete());
        let p0 = skin_point_over(&model, BonyLandmark::ClavicleLeft, Vec3::Z);

        // Empty slices.
        assert_eq!(model.apply_bony_landmark_relief(&mut [], &[]), 0.0);

        // Fewer normals than positions.
        let mut pos_long = vec![p0, Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Y];
        let nrm_short = vec![Vec3::Z];
        let peak_a = model.apply_bony_landmark_relief(&mut pos_long, &nrm_short);
        assert!(peak_a.is_finite() && peak_a <= MAX_RELIEF_MM);

        // Fewer positions than normals, including zero/NaN normal.
        let mut pos_short = vec![p0];
        let nrm_long = vec![Vec3::ZERO, Vec3::NAN, Vec3::Z];
        let peak_b = model.apply_bony_landmark_relief(&mut pos_short, &nrm_long);
        assert_eq!(peak_b, 0.0);
        assert_eq!(pos_short[0], p0);
    }

    #[test]
    fn bone_capsule_exact_signed_distance() {
        let cap = BoneCapsule {
            landmark: BonyLandmark::Ribcage,
            a: Vec3::new(0.0, 1.0, 0.0),
            b: Vec3::new(0.0, 2.0, 0.0),
            radius_m: 0.1,
        };
        assert!((cap.distance_to_point(Vec3::new(0.1, 1.5, 0.0))).abs() < 1e-6);
        assert!((cap.distance_to_point(Vec3::new(0.25, 1.5, 0.0)) - 0.15).abs() < 1e-6);
        assert!((cap.distance_to_point(Vec3::new(0.0, 2.3, 0.0)) - 0.20).abs() < 1e-6);
        assert!((cap.distance_to_point(Vec3::new(0.0, 1.5, 0.0)) + 0.10).abs() < 1e-6);

        // Degenerate point capsule behaves as exact sphere SDF.
        let pt_cap = BoneCapsule {
            landmark: BonyLandmark::PatellaLeft,
            a: Vec3::Y,
            b: Vec3::Y,
            radius_m: 0.05,
        };
        assert!((pt_cap.distance_to_point(Vec3::new(0.0, 1.15, 0.0)) - 0.10).abs() < 1e-6);
        assert!(pt_cap.distance_to_point(Vec3::NAN).is_infinite());
    }

    #[test]
    fn high_fat_close_to_bone_matches_capsule_sdf_distance() {
        let mut profile = AnatomyProfile::average();
        profile.body_fat_frac = 0.50;
        let model = FasciaAnatomyModel::from_profile(profile);
        let cap = model.capsules()[BonyLandmark::ClavicleLeft.index()];
        let pt = skin_point_over(&model, BonyLandmark::ClavicleLeft, Vec3::new(0.0, 0.3, 1.0));
        let expected_mm = cap.distance_to_point(pt).max(0.0) * 1000.0;
        let s = model.query_depth(pt);

        assert_eq!(s.nearest_landmark, BonyLandmark::ClavicleLeft);
        assert!(s.skin_thickness_mm.is_finite() && s.skin_thickness_mm > 0.0);
        assert!(s.fat_depth_mm.is_finite() && s.skin_thickness_mm < s.fat_depth_mm);
        assert!(s.muscle_depth_mm.is_finite() && s.fat_depth_mm < s.muscle_depth_mm);
        assert!(s.bone_depth_mm.is_finite() && s.muscle_depth_mm <= s.bone_depth_mm);
        assert!(
            (s.bone_depth_mm - expected_mm).abs() < 1e-3,
            "expected bone_depth_mm {expected_mm}, got {}",
            s.bone_depth_mm
        );
    }
}
