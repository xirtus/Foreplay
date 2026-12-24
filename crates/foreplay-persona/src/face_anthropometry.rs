// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Clinical 3D craniofacial anthropometry, harmonic sculpt solving, biological
//! fluctuating asymmetry, and natural multi-melanin hair tones for
//! `foreplay-persona`.
//!
//! Grounds procedural and scanned heads in empirical craniofacial norms:
//! - Farkas (1994) 3D craniofacial anthropometry (facial thirds, canthal tilt,
//!   alar/intercanthal, mouth/alar, bizygomatic/bigonial, nasolabial angle)
//! - Pallett, Link & Lee (2010, *Vision Research*) golden ratios
//!   (`eye_to_mouth / face_height ≈ 0.36`, `ipd / bizygomatic_width ≈ 0.46`)
//! - Ricketts Aesthetic Plane (E-line: `pronasale -> pogonion`) lip clearances
//! - Biological Fluctuating Asymmetry (FA): smooth C∞ regional offsets keeping
//!   bilateral RMS asymmetry in the human natural norm (`0.5–1.3 mm`) rather
//!   than a `0.00 mm` mirror-symmetric CG mannequin.

#![forbid(unsafe_code)]

use bevy_math::{Vec2, Vec3};

use crate::face_sculpt::{FaceSculpt, MEAN_HEIGHT_CM};

// ---------------------------------------------------------------------------
// Canonical MHR mean-head landmark anchors (centimetres, feet at y = 0,
// +x = character left, +y = up, +z = forward).
// Aligned with `face_control::HANDLES`, `face_sculpt`, and `scalp_hair`.
// ---------------------------------------------------------------------------

/// Midline hairline (`trichion`, cm on MHR mean).
const ANCHOR_TRICHION: Vec3 = Vec3::new(0.0, 169.3, 11.4);
/// Midline between brows (`glabella`, cm on MHR mean).
const ANCHOR_GLABELLA: Vec3 = Vec3::new(0.0, 164.3, 13.3);
/// Nasal root (`nasion`, cm on MHR mean).
const ANCHOR_NASION: Vec3 = Vec3::new(0.0, 163.0, 13.2);
/// Nose tip (`pronasale`, cm on MHR mean).
const ANCHOR_PRONASALE: Vec3 = Vec3::new(0.0, 159.4, 15.5);
/// Anterior columella underside just behind tip (used for clinical nasolabial angle).
const ANCHOR_COLUMELLA: Vec3 = Vec3::new(0.0, 158.15, 14.95);
/// Nose base / columella-philtrum junction (`subnasale`, cm on MHR mean).
const ANCHOR_SUBNASALE: Vec3 = Vec3::new(0.0, 158.1, 14.2);
/// Upper lip vermilion border peak (`labiale_superius`, cm on MHR mean).
const ANCHOR_LABIALE_SUPERIUS: Vec3 = Vec3::new(0.0, 156.5, 14.4);
/// Interlabial mouth center (`stomion`, cm on MHR mean).
const ANCHOR_STOMION: Vec3 = Vec3::new(0.0, 155.75, 14.3);
/// Lower lip vermilion bottom border (`labiale_inferius`, cm on MHR mean).
const ANCHOR_LABIALE_INFERIUS: Vec3 = Vec3::new(0.0, 154.8, 14.1);
/// Anterior chin prominence (`pogonion`, cm on MHR mean).
const ANCHOR_POGONION: Vec3 = Vec3::new(0.0, 152.2, 13.7);
/// Lowest point of chin (`menton`, cm on MHR mean).
const ANCHOR_MENTON: Vec3 = Vec3::new(0.0, 150.5, 12.0);

/// Left-side (`+x`) bilateral anchors on MHR mean (right side mirrors `-x`).
const ANCHOR_ENDOCANTHION_L: Vec3 = Vec3::new(1.85, 162.05, 12.0);
const ANCHOR_EXOCANTHION_L: Vec3 = Vec3::new(4.75, 162.10, 11.4);
const ANCHOR_ALARE_L: Vec3 = Vec3::new(1.80, 158.70, 13.3);
const ANCHOR_CHEILION_L: Vec3 = Vec3::new(2.50, 155.50, 13.0);
const ANCHOR_ZYGION_L: Vec3 = Vec3::new(7.25, 160.80, 7.6);
const ANCHOR_GONION_L: Vec3 = Vec3::new(6.10, 153.80, 3.8);

/// The 17 geometric `FaceSculpt` sliders tuned by [`solve_harmony_sculpt`].
pub const HARMONY_SLIDERS: [&str; 17] = [
    "eye_spacing",
    "eye_tilt",
    "eye_size",
    "nose_length",
    "nose_width",
    "nose_bridge",
    "nose_tip_up",
    "nose_projection",
    "mouth_width",
    "lip_fullness",
    "upper_lip_ratio",
    "jaw_width",
    "cheekbone_width",
    "chin_length",
    "chin_projection",
    "face_taper",
    "forehead_height",
];

/// Hard magnitude cap for sliders tuned by [`solve_harmony_sculpt`].
const MAX_HARMONY_SLIDER: f32 = 1.25;

// ---------------------------------------------------------------------------
// 1. 16-Landmark Clinical 3D Measurer
// ---------------------------------------------------------------------------

/// Extracted 3D craniofacial landmarks in metres (`[left (+x), right (-x)]` for
/// bilateral pairs).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FacialLandmarks {
    /// Midline hairline.
    pub trichion: Vec3,
    /// Midline between brows.
    pub glabella: Vec3,
    /// Nasal root.
    pub nasion: Vec3,
    /// Nose tip.
    pub pronasale: Vec3,
    /// Nose base (columella-philtrum junction).
    pub subnasale: Vec3,
    /// Upper vermilion border peak.
    pub labiale_superius: Vec3,
    /// Mouth center (interlabial seam).
    pub stomion: Vec3,
    /// Lower vermilion bottom border.
    pub labiale_inferius: Vec3,
    /// Anterior chin prominence.
    pub pogonion: Vec3,
    /// Lowest point of chin.
    pub menton: Vec3,
    /// Inner eye corners `[left, right]`.
    pub endocanthion: [Vec3; 2],
    /// Outer eye corners `[left, right]`.
    pub exocanthion: [Vec3; 2],
    /// Pupil / orbital aperture centers `[left, right]`.
    pub pupil_center: [Vec3; 2],
    /// Outer nose wings `[left, right]`.
    pub alare: [Vec3; 2],
    /// Mouth corners / labial commissures `[left, right]`.
    pub cheilion: [Vec3; 2],
    /// Widest lateral cheekbones `[left, right]`.
    pub zygion: [Vec3; 2],
    /// Jaw angles `[left, right]`.
    pub gonion: [Vec3; 2],
}

/// Internal vertex-index lookup table resolved once against `mean_cm`.
#[derive(Debug, Clone, Copy)]
struct LandmarkRig {
    trichion: usize,
    glabella: usize,
    nasion: usize,
    pronasale: usize,
    columella: usize,
    subnasale: usize,
    labiale_superius: usize,
    stomion: usize,
    labiale_inferius: usize,
    pogonion: usize,
    menton: usize,
    endocanthion: [usize; 2],
    exocanthion: [usize; 2],
    alare: [usize; 2],
    cheilion: [usize; 2],
    zygion: [usize; 2],
    gonion: [usize; 2],
}

impl LandmarkRig {
    fn from_mean(mean_cm: &[Vec3], len: usize) -> Option<Self> {
        let count = mean_cm.len().min(len);
        if count == 0 {
            return None;
        }
        let slice = &mean_cm[..count];
        let nearest = |target: Vec3| -> usize {
            let mut best_i = 0usize;
            let mut best_d2 = f32::INFINITY;
            for (i, &p) in slice.iter().enumerate() {
                let d2 = (p - target).length_squared();
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = i;
                }
            }
            best_i
        };
        let pair = |left_anchor: Vec3| -> [usize; 2] {
            let li = nearest(left_anchor);
            let lm = slice[li];
            let ri = nearest(Vec3::new(-lm.x, lm.y, lm.z));
            [li, ri]
        };
        Some(Self {
            trichion: nearest(ANCHOR_TRICHION),
            glabella: nearest(ANCHOR_GLABELLA),
            nasion: nearest(ANCHOR_NASION),
            pronasale: nearest(ANCHOR_PRONASALE),
            columella: nearest(ANCHOR_COLUMELLA),
            subnasale: nearest(ANCHOR_SUBNASALE),
            labiale_superius: nearest(ANCHOR_LABIALE_SUPERIUS),
            stomion: nearest(ANCHOR_STOMION),
            labiale_inferius: nearest(ANCHOR_LABIALE_INFERIUS),
            pogonion: nearest(ANCHOR_POGONION),
            menton: nearest(ANCHOR_MENTON),
            endocanthion: pair(ANCHOR_ENDOCANTHION_L),
            exocanthion: pair(ANCHOR_EXOCANTHION_L),
            alare: pair(ANCHOR_ALARE_L),
            cheilion: pair(ANCHOR_CHEILION_L),
            zygion: pair(ANCHOR_ZYGION_L),
            gonion: pair(ANCHOR_GONION_L),
        })
    }

    fn sample_positions(&self, positions: &[Vec3]) -> (FacialLandmarks, Vec3) {
        let at = |i: usize| {
            positions
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(Vec3::ZERO)
        };
        let endo = [at(self.endocanthion[0]), at(self.endocanthion[1])];
        let exo = [at(self.exocanthion[0]), at(self.exocanthion[1])];
        let pupil = [(endo[0] + exo[0]) * 0.5, (endo[1] + exo[1]) * 0.5];
        let lm = FacialLandmarks {
            trichion: at(self.trichion),
            glabella: at(self.glabella),
            nasion: at(self.nasion),
            pronasale: at(self.pronasale),
            subnasale: at(self.subnasale),
            labiale_superius: at(self.labiale_superius),
            stomion: at(self.stomion),
            labiale_inferius: at(self.labiale_inferius),
            pogonion: at(self.pogonion),
            menton: at(self.menton),
            endocanthion: endo,
            exocanthion: exo,
            pupil_center: pupil,
            alare: [at(self.alare[0]), at(self.alare[1])],
            cheilion: [at(self.cheilion[0]), at(self.cheilion[1])],
            zygion: [at(self.zygion[0]), at(self.zygion[1])],
            gonion: [at(self.gonion[0]), at(self.gonion[1])],
        };
        (lm, at(self.columella))
    }

    fn sample_sculpted(
        &self,
        base_head: &[Vec3],
        mean_cm: &[Vec3],
        sculpt: &FaceSculpt,
        scale: f32,
    ) -> (FacialLandmarks, Vec3) {
        let at = |i: usize| {
            let b = base_head.get(i).copied().unwrap_or(Vec3::ZERO);
            let m = mean_cm.get(i).copied().unwrap_or(Vec3::ZERO);
            b + sculpt.displacement_cm(m) * scale
        };
        let endo = [at(self.endocanthion[0]), at(self.endocanthion[1])];
        let exo = [at(self.exocanthion[0]), at(self.exocanthion[1])];
        let pupil = [(endo[0] + exo[0]) * 0.5, (endo[1] + exo[1]) * 0.5];
        let lm = FacialLandmarks {
            trichion: at(self.trichion),
            glabella: at(self.glabella),
            nasion: at(self.nasion),
            pronasale: at(self.pronasale),
            subnasale: at(self.subnasale),
            labiale_superius: at(self.labiale_superius),
            stomion: at(self.stomion),
            labiale_inferius: at(self.labiale_inferius),
            pogonion: at(self.pogonion),
            menton: at(self.menton),
            endocanthion: endo,
            exocanthion: exo,
            pupil_center: pupil,
            alare: [at(self.alare[0]), at(self.alare[1])],
            cheilion: [at(self.cheilion[0]), at(self.cheilion[1])],
            zygion: [at(self.zygion[0]), at(self.zygion[1])],
            gonion: [at(self.gonion[0]), at(self.gonion[1])],
        };
        (lm, at(self.columella))
    }
}

/// Target Gaussian band `(mean, sigma, weight)` for a single anthropometric metric.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricBand {
    /// Ideal target value.
    pub target: f32,
    /// Standard deviation / tolerance of the Gaussian bell.
    pub sigma: f32,
    /// Relative weight in the composite harmony score.
    pub weight: f32,
}

impl MetricBand {
    const fn new(target: f32, sigma: f32, weight: f32) -> Self {
        Self {
            target,
            sigma,
            weight,
        }
    }

    fn score(self, value: f32) -> f32 {
        if !value.is_finite() || self.sigma <= 0.0 {
            return 0.0;
        }
        let z = (value - self.target) / self.sigma;
        (-0.5 * z * z).exp()
    }
}

/// Clinical craniofacial target profile used to score and optimize harmony.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonyTarget {
    pub upper_third: MetricBand,
    pub middle_third: MetricBand,
    pub lower_third: MetricBand,
    pub pallett_eye_mouth: MetricBand,
    pub pallett_ipd_width: MetricBand,
    pub mouth_to_alar: MetricBand,
    pub alar_to_intercanthal: MetricBand,
    pub upper_to_lower_lip: MetricBand,
    pub bizygomatic_to_bigonial: MetricBand,
    pub canthal_tilt_deg: MetricBand,
    pub nasolabial_angle_deg: MetricBand,
    pub ricketts_upper_lip_mm: MetricBand,
    pub ricketts_lower_lip_mm: MetricBand,
}

/// Named aesthetic/anatomical harmony profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HarmonyProfile {
    /// Balanced classical feminine proportions.
    ClassicalFemale,
    /// Sculpted high-cheekbone, lifted-canthus editorial feminine proportions.
    EditorialFemale,
    /// Balanced classical masculine proportions with firm jawline.
    ClassicalMale,
    /// Defined high-zygoma, sculpted editorial masculine proportions.
    EditorialMale,
}

impl HarmonyProfile {
    /// Returns the weighted Gaussian clinical targets for this profile.
    #[must_use]
    pub const fn target(self) -> HarmonyTarget {
        match self {
            Self::ClassicalFemale => HarmonyTarget {
                upper_third: MetricBand::new(0.30, 0.045, 1.0),
                middle_third: MetricBand::new(0.34, 0.040, 1.2),
                lower_third: MetricBand::new(0.36, 0.045, 1.2),
                pallett_eye_mouth: MetricBand::new(0.36, 0.035, 2.0),
                pallett_ipd_width: MetricBand::new(0.46, 0.035, 2.0),
                mouth_to_alar: MetricBand::new(1.58, 0.16, 1.5),
                alar_to_intercanthal: MetricBand::new(1.02, 0.14, 1.3),
                upper_to_lower_lip: MetricBand::new(1.60, 0.28, 1.3),
                bizygomatic_to_bigonial: MetricBand::new(1.32, 0.10, 1.6),
                canthal_tilt_deg: MetricBand::new(5.5, 3.5, 1.4),
                nasolabial_angle_deg: MetricBand::new(100.0, 9.0, 1.2),
                ricketts_upper_lip_mm: MetricBand::new(-3.0, 2.5, 1.3),
                ricketts_lower_lip_mm: MetricBand::new(-1.2, 2.2, 1.3),
            },
            Self::EditorialFemale => HarmonyTarget {
                upper_third: MetricBand::new(0.30, 0.045, 1.0),
                middle_third: MetricBand::new(0.34, 0.040, 1.2),
                lower_third: MetricBand::new(0.36, 0.045, 1.2),
                pallett_eye_mouth: MetricBand::new(0.36, 0.035, 2.0),
                pallett_ipd_width: MetricBand::new(0.46, 0.035, 2.0),
                mouth_to_alar: MetricBand::new(1.62, 0.16, 1.5),
                alar_to_intercanthal: MetricBand::new(1.00, 0.14, 1.3),
                upper_to_lower_lip: MetricBand::new(1.52, 0.28, 1.3),
                bizygomatic_to_bigonial: MetricBand::new(1.36, 0.10, 1.8),
                canthal_tilt_deg: MetricBand::new(7.0, 3.5, 1.6),
                nasolabial_angle_deg: MetricBand::new(102.0, 9.0, 1.2),
                ricketts_upper_lip_mm: MetricBand::new(-2.5, 2.5, 1.3),
                ricketts_lower_lip_mm: MetricBand::new(-0.8, 2.2, 1.3),
            },
            Self::ClassicalMale => HarmonyTarget {
                upper_third: MetricBand::new(0.30, 0.045, 1.0),
                middle_third: MetricBand::new(0.34, 0.040, 1.2),
                lower_third: MetricBand::new(0.36, 0.045, 1.2),
                pallett_eye_mouth: MetricBand::new(0.36, 0.035, 2.0),
                pallett_ipd_width: MetricBand::new(0.46, 0.035, 2.0),
                mouth_to_alar: MetricBand::new(1.55, 0.16, 1.5),
                alar_to_intercanthal: MetricBand::new(1.06, 0.14, 1.3),
                upper_to_lower_lip: MetricBand::new(1.60, 0.28, 1.3),
                bizygomatic_to_bigonial: MetricBand::new(1.20, 0.10, 1.6),
                canthal_tilt_deg: MetricBand::new(3.5, 3.0, 1.4),
                nasolabial_angle_deg: MetricBand::new(94.0, 9.0, 1.2),
                ricketts_upper_lip_mm: MetricBand::new(-3.5, 2.5, 1.3),
                ricketts_lower_lip_mm: MetricBand::new(-1.8, 2.2, 1.3),
            },
            Self::EditorialMale => HarmonyTarget {
                upper_third: MetricBand::new(0.30, 0.045, 1.0),
                middle_third: MetricBand::new(0.34, 0.040, 1.2),
                lower_third: MetricBand::new(0.36, 0.045, 1.2),
                pallett_eye_mouth: MetricBand::new(0.36, 0.035, 2.0),
                pallett_ipd_width: MetricBand::new(0.46, 0.035, 2.0),
                mouth_to_alar: MetricBand::new(1.58, 0.16, 1.5),
                alar_to_intercanthal: MetricBand::new(1.04, 0.14, 1.3),
                upper_to_lower_lip: MetricBand::new(1.55, 0.28, 1.3),
                bizygomatic_to_bigonial: MetricBand::new(1.24, 0.10, 1.8),
                canthal_tilt_deg: MetricBand::new(4.5, 3.0, 1.5),
                nasolabial_angle_deg: MetricBand::new(95.0, 9.0, 1.2),
                ricketts_upper_lip_mm: MetricBand::new(-3.0, 2.5, 1.3),
                ricketts_lower_lip_mm: MetricBand::new(-1.5, 2.2, 1.3),
            },
        }
    }
}

/// Full clinical 3D craniofacial anthropometric measurement report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnthropometryReport {
    /// Profile used to evaluate [`Self::harmony_score`].
    pub profile: HarmonyProfile,
    /// Extracted 3D landmarks in metres.
    pub landmarks: FacialLandmarks,
    /// Physiognomic face height (`trichion -> menton`), mm.
    pub face_height_mm: f32,
    /// Bizygomatic facial width (`zygion L <-> R`), mm.
    pub bizygomatic_width_mm: f32,
    /// Bigonial jaw width (`gonion L <-> R`), mm.
    pub bigonial_width_mm: f32,
    /// Intercanthal width (`endocanthion L <-> R`), mm.
    pub intercanthal_width_mm: f32,
    /// Mean left/right eye palpebral fissure width, mm.
    pub eye_fissure_width_mm: f32,
    /// Interpupillary distance (`pupil_center L <-> R`), mm.
    pub ipd_mm: f32,
    /// Nasal alar width (`alare L <-> R`), mm.
    pub alar_width_mm: f32,
    /// Mouth width (`cheilion L <-> R`), mm.
    pub mouth_width_mm: f32,
    /// Philtrum height (`subnasale -> labiale_superius`), mm.
    pub philtrum_mm: f32,
    /// Vertical facial thirds `[upper_frac, middle_frac, lower_frac]` summing to 1.0.
    pub thirds: [f32; 3],
    /// Pallett et al. (2010) vertical ratio `eye_to_mouth / face_height` (norm ~`0.36`).
    pub pallett_eye_mouth_ratio: f32,
    /// Pallett et al. (2010) horizontal ratio `ipd / bizygomatic_width` (norm ~`0.46`).
    pub pallett_ipd_width_ratio: f32,
    /// `mouth_width / alar_width` (norm ~`1.55–1.62`).
    pub mouth_to_alar_ratio: f32,
    /// `alar_width / intercanthal_width` (norm ~`1.00–1.08`).
    pub alar_to_intercanthal_ratio: f32,
    /// `lower_lip_h / upper_lip_h` (norm ~`1.55–1.65`).
    pub upper_to_lower_lip_ratio: f32,
    /// `bizygomatic_width / bigonial_width` (`~1.30–1.38` female, `~1.15–1.24` male).
    pub bizygomatic_to_bigonial_ratio: f32,
    /// Bilateral mean canthal tilt in degrees (`+` = outer corner higher).
    pub canthal_tilt_deg: f32,
    /// Sagittal nasolabial angle in degrees (`95–105°` female, `90–98°` male).
    pub nasolabial_angle_deg: f32,
    /// Signed distance of upper lip behind (`-`) or ahead (`+`) of Ricketts E-line, mm.
    pub ricketts_upper_lip_mm: f32,
    /// Signed distance of lower lip behind (`-`) or ahead (`+`) of Ricketts E-line, mm.
    pub ricketts_lower_lip_mm: f32,
    /// True 3D mirrored Euclidean RMS asymmetry across all 7 bilateral pairs, mm.
    pub bilateral_asymmetry_rms_mm: f32,
    /// True 3D mirrored Euclidean max asymmetry across all 7 bilateral pairs, mm.
    pub bilateral_asymmetry_max_mm: f32,
    /// Composite weighted Gaussian harmony score in `0.0..=100.0`.
    pub harmony_score: f32,
}

impl AnthropometryReport {
    /// Recomputes the composite harmony score against a different [`HarmonyProfile`].
    #[must_use]
    pub fn score_against(&self, profile: HarmonyProfile) -> f32 {
        let t = profile.target();
        let terms = [
            (t.upper_third, self.thirds[0]),
            (t.middle_third, self.thirds[1]),
            (t.lower_third, self.thirds[2]),
            (t.pallett_eye_mouth, self.pallett_eye_mouth_ratio),
            (t.pallett_ipd_width, self.pallett_ipd_width_ratio),
            (t.mouth_to_alar, self.mouth_to_alar_ratio),
            (t.alar_to_intercanthal, self.alar_to_intercanthal_ratio),
            (t.upper_to_lower_lip, self.upper_to_lower_lip_ratio),
            (t.bizygomatic_to_bigonial, self.bizygomatic_to_bigonial_ratio),
            (t.canthal_tilt_deg, self.canthal_tilt_deg),
            (t.nasolabial_angle_deg, self.nasolabial_angle_deg),
            (t.ricketts_upper_lip_mm, self.ricketts_upper_lip_mm),
            (t.ricketts_lower_lip_mm, self.ricketts_lower_lip_mm),
        ];
        let mut weighted = 0.0_f32;
        let mut total_w = 0.0_f32;
        for (band, val) in terms {
            weighted += band.weight * band.score(val);
            total_w += band.weight;
        }
        if total_w > 0.0 {
            (100.0 * weighted / total_w).clamp(0.0, 100.0)
        } else {
            0.0
        }
    }
}

/// Measures all clinical 3D craniofacial metrics on a head mesh (`positions` in
/// metres, `mean_cm` in MHR mean centimetres) scored against `profile`.
#[must_use]
pub fn measure_anthropometry(
    positions: &[Vec3],
    mean_cm: &[Vec3],
    profile: HarmonyProfile,
) -> AnthropometryReport {
    let Some(rig) = LandmarkRig::from_mean(mean_cm, positions.len()) else {
        return empty_report(profile);
    };
    let (lm, columella) = rig.sample_positions(positions);
    report_from_landmarks(lm, columella, profile)
}

fn empty_report(profile: HarmonyProfile) -> AnthropometryReport {
    AnthropometryReport {
        profile,
        landmarks: FacialLandmarks::default(),
        face_height_mm: 0.0,
        bizygomatic_width_mm: 0.0,
        bigonial_width_mm: 0.0,
        intercanthal_width_mm: 0.0,
        eye_fissure_width_mm: 0.0,
        ipd_mm: 0.0,
        alar_width_mm: 0.0,
        mouth_width_mm: 0.0,
        philtrum_mm: 0.0,
        thirds: [1.0 / 3.0; 3],
        pallett_eye_mouth_ratio: 0.0,
        pallett_ipd_width_ratio: 0.0,
        mouth_to_alar_ratio: 0.0,
        alar_to_intercanthal_ratio: 0.0,
        upper_to_lower_lip_ratio: 0.0,
        bizygomatic_to_bigonial_ratio: 0.0,
        canthal_tilt_deg: 0.0,
        nasolabial_angle_deg: 0.0,
        ricketts_upper_lip_mm: 0.0,
        ricketts_lower_lip_mm: 0.0,
        bilateral_asymmetry_rms_mm: 0.0,
        bilateral_asymmetry_max_mm: 0.0,
        harmony_score: 0.0,
    }
}

fn safe_div(num: f32, den: f32) -> f32 {
    if den.abs() > 1e-6 && num.is_finite() && den.is_finite() {
        num / den
    } else {
        0.0
    }
}

fn report_from_landmarks(
    lm: FacialLandmarks,
    columella: Vec3,
    profile: HarmonyProfile,
) -> AnthropometryReport {
    // Vertical thirds and physiognomic face height (mm).
    let upper = (lm.trichion.y - lm.glabella.y).max(1e-5);
    let middle = (lm.glabella.y - lm.subnasale.y).max(1e-5);
    let lower = (lm.subnasale.y - lm.menton.y).max(1e-5);
    let total_h_m = upper + middle + lower;
    let face_height_mm = total_h_m * 1000.0;
    let thirds = [upper / total_h_m, middle / total_h_m, lower / total_h_m];

    // Linear widths & heights (mm).
    let bizygomatic_width_mm = (lm.zygion[0] - lm.zygion[1]).length() * 1000.0;
    let bigonial_width_mm = (lm.gonion[0] - lm.gonion[1]).length() * 1000.0;
    let intercanthal_width_mm = (lm.endocanthion[0] - lm.endocanthion[1]).length() * 1000.0;
    let eye_fissure_l = (lm.exocanthion[0] - lm.endocanthion[0]).length();
    let eye_fissure_r = (lm.exocanthion[1] - lm.endocanthion[1]).length();
    let eye_fissure_width_mm = 0.5 * (eye_fissure_l + eye_fissure_r) * 1000.0;
    let ipd_mm = (lm.pupil_center[0] - lm.pupil_center[1]).length() * 1000.0;
    let alar_width_mm = (lm.alare[0] - lm.alare[1]).length() * 1000.0;
    let mouth_width_mm = (lm.cheilion[0] - lm.cheilion[1]).length() * 1000.0;
    let philtrum_mm = (lm.subnasale.y - lm.labiale_superius.y).max(0.0) * 1000.0;

    // Dimensionless clinical ratios.
    let eye_mid_y = 0.5 * (lm.pupil_center[0].y + lm.pupil_center[1].y);
    let eye_to_mouth_mm = (eye_mid_y - lm.stomion.y).max(0.0) * 1000.0;
    let pallett_eye_mouth_ratio = safe_div(eye_to_mouth_mm, face_height_mm);
    let pallett_ipd_width_ratio = safe_div(ipd_mm, bizygomatic_width_mm);
    let mouth_to_alar_ratio = safe_div(mouth_width_mm, alar_width_mm);
    let alar_to_intercanthal_ratio = safe_div(alar_width_mm, intercanthal_width_mm);

    let upper_lip_h = (lm.labiale_superius.y - lm.stomion.y).max(1e-4);
    let lower_lip_h = (lm.stomion.y - lm.labiale_inferius.y).max(1e-4);
    let upper_to_lower_lip_ratio = safe_div(lower_lip_h, upper_lip_h);
    let bizygomatic_to_bigonial_ratio = safe_div(bizygomatic_width_mm, bigonial_width_mm);

    // Bilateral mean canthal tilt (degrees, + = outer corner higher than inner).
    let tilt_side = |endo: Vec3, exo: Vec3| -> f32 {
        let dx = (exo.x - endo.x).abs().max(1e-5);
        let dy = exo.y - endo.y;
        dy.atan2(dx).to_degrees()
    };
    let canthal_tilt_deg = 0.5
        * (tilt_side(lm.endocanthion[0], lm.exocanthion[0])
            + tilt_side(lm.endocanthion[1], lm.exocanthion[1]));

    // Sagittal nasolabial angle (degrees) at subnasale between columella and upper lip.
    let v_col = Vec2::new(columella.z - lm.subnasale.z, columella.y - lm.subnasale.y);
    let v_lip = Vec2::new(
        lm.labiale_superius.z - lm.subnasale.z,
        lm.labiale_superius.y - lm.subnasale.y,
    );
    let nasolabial_angle_deg = {
        let denom = v_col.length() * v_lip.length();
        if denom > 1e-8 {
            (v_col.dot(v_lip) / denom).clamp(-1.0, 1.0).acos().to_degrees()
        } else {
            95.0
        }
    };

    // Ricketts Aesthetic Plane (E-line: pronasale -> pogonion) in sagittal (z, y) plane.
    // Positive = ahead of E-line (+z), negative = behind E-line (-z).
    let p_e = Vec2::new(lm.pronasale.z, lm.pronasale.y);
    let g_e = Vec2::new(lm.pogonion.z, lm.pogonion.y);
    let e_dir = (g_e - p_e).normalize_or_zero();
    // Forward normal (+z component positive since e_dir.y < 0).
    let mut e_norm = Vec2::new(-e_dir.y, e_dir.x);
    if e_norm.x < 0.0 {
        e_norm = -e_norm;
    }
    let e_dist_mm = |pt: Vec3| -> f32 {
        let q = Vec2::new(pt.z, pt.y) - p_e;
        q.dot(e_norm) * 1000.0
    };
    let ricketts_upper_lip_mm = e_dist_mm(lm.labiale_superius);
    let ricketts_lower_lip_mm = e_dist_mm(lm.labiale_inferius);

    // True 3D mirrored bilateral asymmetry across all 7 bilateral pairs (mm).
    // Midsagittal plane x_mid estimated from bony midline landmarks.
    let x_mid = 0.25 * (lm.glabella.x + lm.nasion.x + lm.pogonion.x + lm.menton.x);
    let pairs = [
        lm.endocanthion,
        lm.exocanthion,
        lm.pupil_center,
        lm.alare,
        lm.cheilion,
        lm.zygion,
        lm.gonion,
    ];
    let mut sum_sq = 0.0_f32;
    let mut max_mm = 0.0_f32;
    for [l, r] in pairs {
        let r_mirrored = Vec3::new(2.0 * x_mid - r.x, r.y, r.z);
        let d_mm = (l - r_mirrored).length() * 1000.0;
        sum_sq += d_mm * d_mm;
        if d_mm > max_mm {
            max_mm = d_mm;
        }
    }
    let bilateral_asymmetry_rms_mm = (sum_sq / pairs.len() as f32).sqrt();
    let bilateral_asymmetry_max_mm = max_mm;

    let mut report = AnthropometryReport {
        profile,
        landmarks: lm,
        face_height_mm,
        bizygomatic_width_mm,
        bigonial_width_mm,
        intercanthal_width_mm,
        eye_fissure_width_mm,
        ipd_mm,
        alar_width_mm,
        mouth_width_mm,
        philtrum_mm,
        thirds,
        pallett_eye_mouth_ratio,
        pallett_ipd_width_ratio,
        mouth_to_alar_ratio,
        alar_to_intercanthal_ratio,
        upper_to_lower_lip_ratio,
        bizygomatic_to_bigonial_ratio,
        canthal_tilt_deg,
        nasolabial_angle_deg,
        ricketts_upper_lip_mm,
        ricketts_lower_lip_mm,
        bilateral_asymmetry_rms_mm,
        bilateral_asymmetry_max_mm,
        harmony_score: 0.0,
    };
    report.harmony_score = report.score_against(profile);
    report
}

// ---------------------------------------------------------------------------
// 2. Clinical Harmony Solver (Bounded Coordinate Descent)
// ---------------------------------------------------------------------------

/// Configurable bounded coordinate-descent solver for [`FaceSculpt`] harmony.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonySolver {
    /// Target craniofacial aesthetic profile.
    pub profile: HarmonyProfile,
    /// Optimization strength in `0.0..=1.0` (bounds slider delta & regularization).
    pub strength: f32,
    /// Maximum coordinate-descent sweeps over the 17 geometric sliders.
    pub max_iters: usize,
    /// Base L2 identity-preservation penalty weight.
    pub regularization: f32,
}

impl HarmonySolver {
    /// Creates a solver with balanced defaults (`strength = 0.75`, `max_iters = 10`).
    #[must_use]
    pub const fn new(profile: HarmonyProfile) -> Self {
        Self {
            profile,
            strength: 0.75,
            max_iters: 10,
            regularization: 0.65,
        }
    }

    /// Solves for a harmonized [`FaceSculpt`] on `base_head` (metres) starting from
    /// `current_sculpt`, returning `(solved_sculpt, before_report, after_report)`.
    #[must_use]
    pub fn solve(
        &self,
        base_head: &[Vec3],
        mean_cm: &[Vec3],
        current_sculpt: &FaceSculpt,
    ) -> (FaceSculpt, AnthropometryReport, AnthropometryReport) {
        solve_harmony_internal(
            base_head,
            mean_cm,
            current_sculpt,
            self.profile,
            self.strength,
            self.max_iters,
            self.regularization,
        )
    }
}

/// Infers metres-per-mean-centimetre scale (`height_m / MEAN_HEIGHT_CM`, ~`0.01`)
/// directly from `base_head` and `mean_cm`.
fn infer_cm_to_m_scale(base_head: &[Vec3], mean_cm: &[Vec3]) -> f32 {
    let n = base_head.len().min(mean_cm.len());
    if n < 2 {
        return 0.01;
    }
    let (mut b_min, mut b_max) = (f32::INFINITY, f32::NEG_INFINITY);
    let (mut m_min, mut m_max) = (f32::INFINITY, f32::NEG_INFINITY);
    for i in 0..n {
        let by = base_head[i].y;
        let my = mean_cm[i].y;
        if by.is_finite() && my.is_finite() {
            if by < b_min {
                b_min = by;
            }
            if by > b_max {
                b_max = by;
            }
            if my < m_min {
                m_min = my;
            }
            if my > m_max {
                m_max = my;
            }
        }
    }
    let bh = b_max - b_min;
    let mh = m_max - m_min;
    if bh > 0.05 && mh > 5.0 {
        (bh / mh).clamp(0.005, 0.02)
    } else {
        1.0 / MEAN_HEIGHT_CM * 1.7259
    }
}

/// Optimizes the 17 key geometric [`FaceSculpt`] sliders via bounded coordinate
/// descent with gentle L2 identity regularization.
///
/// `base_head` is the head mesh in metres before `current_sculpt` is applied
/// (or an already-evaluated head mesh when `current_sculpt` is neutral).
/// Returns `(solved_sculpt, before_report, after_report)`.
#[must_use]
pub fn solve_harmony_sculpt(
    base_head: &[Vec3],
    mean_cm: &[Vec3],
    current_sculpt: &FaceSculpt,
    profile: HarmonyProfile,
    strength: f32,
    max_iters: usize,
) -> (FaceSculpt, AnthropometryReport, AnthropometryReport) {
    let s = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let reg = 1.2 * (1.0 - 0.75 * s);
    solve_harmony_internal(base_head, mean_cm, current_sculpt, profile, s, max_iters, reg)
}

fn solve_harmony_internal(
    base_head: &[Vec3],
    mean_cm: &[Vec3],
    current_sculpt: &FaceSculpt,
    profile: HarmonyProfile,
    strength: f32,
    max_iters: usize,
    regularization: f32,
) -> (FaceSculpt, AnthropometryReport, AnthropometryReport) {
    let strength = if strength.is_finite() {
        strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let reg = if regularization.is_finite() {
        regularization.max(0.0)
    } else {
        0.5
    };
    let Some(rig) = LandmarkRig::from_mean(mean_cm, base_head.len()) else {
        let rep = empty_report(profile);
        return (*current_sculpt, rep, rep);
    };
    let scale = infer_cm_to_m_scale(base_head, mean_cm);
    let (lm_before, col_before) = rig.sample_sculpted(base_head, mean_cm, current_sculpt, scale);
    let before = report_from_landmarks(lm_before, col_before, profile);

    if strength <= 0.0 || max_iters == 0 {
        return (*current_sculpt, before, before);
    }

    let mut orig = [0.0_f32; HARMONY_SLIDERS.len()];
    let mut vals = [0.0_f32; HARMONY_SLIDERS.len()];
    let mut bounds = [(0.0_f32, 0.0_f32); HARMONY_SLIDERS.len()];
    let max_delta = MAX_HARMONY_SLIDER * strength;

    let mut sculpt = *current_sculpt;
    for (idx, &name) in HARMONY_SLIDERS.iter().enumerate() {
        let v0 = current_sculpt.get(name).unwrap_or(0.0);
        orig[idx] = v0;
        let clamped_v0 = v0.clamp(-MAX_HARMONY_SLIDER, MAX_HARMONY_SLIDER);
        let lo = (v0 - max_delta).max(-MAX_HARMONY_SLIDER);
        let hi = (v0 + max_delta).min(MAX_HARMONY_SLIDER);
        let (lo, hi) = if lo <= hi {
            (lo, hi)
        } else {
            (clamped_v0, clamped_v0)
        };
        vals[idx] = v0.clamp(lo, hi);
        bounds[idx] = (lo, hi);
        sculpt.set(name, vals[idx]);
    }

    let eval_obj = |sc: &FaceSculpt, v: &[f32; HARMONY_SLIDERS.len()]| -> (f32, AnthropometryReport) {
        let (lm, col) = rig.sample_sculpted(base_head, mean_cm, sc, scale);
        let rep = report_from_landmarks(lm, col, profile);
        let mut l2 = 0.0_f32;
        for i in 0..HARMONY_SLIDERS.len() {
            let d = v[i] - orig[i];
            l2 += d * d;
        }
        (rep.harmony_score - reg * l2, rep)
    };

    let (mut best_obj, mut best_report) = eval_obj(&sculpt, &vals);
    if best_report.harmony_score < before.harmony_score {
        // Fallback to exact starting point if initial clamping hurt score.
        sculpt = *current_sculpt;
        for (idx, &name) in HARMONY_SLIDERS.iter().enumerate() {
            vals[idx] = orig[idx];
            sculpt.set(name, orig[idx]);
        }
        best_report = before;
        best_obj = before.harmony_score;
    }

    let mut step = (0.35 * strength).max(0.04);
    for _iter in 0..max_iters {
        let mut improved_any = false;
        for (idx, &name) in HARMONY_SLIDERS.iter().enumerate() {
            let cur = vals[idx];
            let (lo, hi) = bounds[idx];
            let mut best_local_v = cur;
            let mut best_local_obj = best_obj;
            let mut best_local_rep = best_report;

            for dir in [1.0_f32, -1.0_f32] {
                let cand = (cur + dir * step).clamp(lo, hi);
                if (cand - cur).abs() < 1e-5 {
                    continue;
                }
                vals[idx] = cand;
                sculpt.set(name, cand);
                let (obj, rep) = eval_obj(&sculpt, &vals);
                if obj > best_local_obj + 1e-5 && rep.harmony_score >= before.harmony_score {
                    best_local_obj = obj;
                    best_local_v = cand;
                    best_local_rep = rep;
                }
            }

            vals[idx] = best_local_v;
            sculpt.set(name, best_local_v);
            if best_local_obj > best_obj + 1e-5 {
                best_obj = best_local_obj;
                best_report = best_local_rep;
                improved_any = true;
            }
        }
        if !improved_any {
            step *= 0.5;
            if step < 0.004 {
                break;
            }
        } else {
            step *= 0.72;
            if step < 0.004 {
                break;
            }
        }
    }

    // Final guarantee: never return a lower harmony score than input.
    if best_report.harmony_score < before.harmony_score {
        (*current_sculpt, before, before)
    } else {
        (sculpt, before, best_report)
    }
}

// ---------------------------------------------------------------------------
// 3. Nature-Matched Biological Fluctuating Asymmetry (FA)
// ---------------------------------------------------------------------------

/// Deterministic SplitMix64 PRNG for zero-dependency biological FA sampling.
#[derive(Debug, Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Samples `±[lo, hi]` with random sign and uniform magnitude.
    fn signed_range(&mut self, lo: f32, hi: f32) -> f32 {
        let sign = if (self.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
        let mag = lo + (hi - lo) * self.next_f32();
        sign * mag
    }
}

/// Biologically calibrated Craniofacial Fluctuating Asymmetry (FA).
///
/// Breaks the uncanny `0.00 mm` mirror-symmetric CGI mannequin look using
/// smooth C∞ Gaussian regional displacements calibrated to measured human
/// bilateral fluctuating asymmetry norms (`0.5–1.3 mm` RMS, `< 1.8 mm` max at
/// `amount = 1.0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluctuatingAsymmetry {
    /// Master intensity: `0.0` = mirror symmetric (bit-exact identity),
    /// `1.0` = natural human norm (`0.5–1.3 mm` RMS), safely clamped `0.0..=1.5`.
    pub amount: f32,
    /// Subtle vertical/tilt asymmetry between L/R orbits (mm).
    pub eye_cant_mm: f32,
    /// Subtle lateral septal/tip drift (`±0.4..0.9 mm`).
    pub nose_drift_mm: f32,
    /// Subtle unilateral cheekbone fullness (`±0.5..1.1 mm`).
    pub malar_bias_mm: f32,
    /// Subtle dominant-side jaw angle mass (`±0.6..1.3 mm`).
    pub gonion_bias_mm: f32,
    /// Subtle resting lip corner offset (`±0.3..0.7 mm`).
    pub commissure_cant_mm: f32,
    /// Subtle unilateral brow arch lift (`±0.4..0.9 mm`).
    pub brow_arch_bias_mm: f32,
}

impl Default for FluctuatingAsymmetry {
    fn default() -> Self {
        Self {
            amount: 0.0,
            eye_cant_mm: 0.0,
            nose_drift_mm: 0.0,
            malar_bias_mm: 0.0,
            gonion_bias_mm: 0.0,
            commissure_cant_mm: 0.0,
            brow_arch_bias_mm: 0.0,
        }
    }
}

impl FluctuatingAsymmetry {
    /// Deterministically samples natural biological fluctuating asymmetry from
    /// `seed`, calibrated to measured human craniofacial FA norms.
    #[must_use]
    pub fn from_seed(seed: u64, amount: f32) -> Self {
        let clamped_amount = if amount.is_finite() {
            amount.clamp(0.0, 1.5)
        } else {
            0.0
        };
        let mut rng = SplitMix64(seed ^ 0xFA57_A570_B101_061C);
        Self {
            amount: clamped_amount,
            eye_cant_mm: rng.signed_range(0.45, 0.85),
            nose_drift_mm: rng.signed_range(0.40, 0.90),
            malar_bias_mm: rng.signed_range(0.50, 1.10),
            gonion_bias_mm: rng.signed_range(0.60, 1.30),
            commissure_cant_mm: rng.signed_range(0.30, 0.70),
            brow_arch_bias_mm: rng.signed_range(0.40, 0.90),
        }
    }

    /// Applies smooth C∞ Gaussian regional fluctuating asymmetry in place.
    ///
    /// - `positions`: head/body vertex positions in metres (same order as `mean_cm`).
    /// - `mean_cm`: MHR mean coordinates in centimetres.
    /// - `scale`: head scale factor relative to the MHR mean head (`1.0` for standard
    ///   metres, or `height_m / (MEAN_HEIGHT_CM * 0.01)`).
    ///
    /// When `self.amount <= 0.0` (or non-finite), `positions` is untouched (bit-exact identity).
    pub fn apply_in_place(&self, positions: &mut [Vec3], mean_cm: &[Vec3], scale: f32) {
        if !self.amount.is_finite() || self.amount <= 0.0 || !scale.is_finite() || scale <= 0.0 {
            return;
        }
        let amt = self.amount.clamp(0.0, 1.5);
        // Convert millimetres into metres scaled by `scale`.
        let k = 0.001 * scale * amt;

        let eye_mm = sanitize(self.eye_cant_mm, 2.0) * k;
        let nose_mm = sanitize(self.nose_drift_mm, 2.0) * k;
        let malar_mm = sanitize(self.malar_bias_mm, 2.5) * k;
        let gonion_mm = sanitize(self.gonion_bias_mm, 2.5) * k;
        let comm_mm = sanitize(self.commissure_cant_mm, 2.0) * k;
        let brow_mm = sanitize(self.brow_arch_bias_mm, 2.0) * k;

        // Precompute regional Gaussian centres (cm) and inverse squared radii (1/cm^2).
        let eye_inv_r2 = inv_r2(Vec3::new(3.0, 2.2, 3.6));
        let nose_c = Vec3::new(0.0, 159.1, 14.3);
        let nose_inv_r2 = inv_r2(Vec3::new(2.5, 2.4, 3.2));
        let malar_inv_r2 = inv_r2(Vec3::new(3.2, 2.8, 4.2));
        let gonion_inv_r2 = inv_r2(Vec3::new(3.0, 3.2, 4.5));
        let comm_inv_r2 = inv_r2(Vec3::new(1.9, 1.5, 2.5));
        let brow_inv_r2 = inv_r2(Vec3::new(2.6, 1.6, 2.8));

        // Unit directional vectors for unilateral fullness/mass biases.
        let malar_dir_l = Vec3::new(0.84, 0.14, 0.52);
        let malar_dir_r = Vec3::new(-0.84, 0.14, 0.52);
        let gonion_dir_l = Vec3::new(0.86, -0.32, 0.39);
        let gonion_dir_r = Vec3::new(-0.86, -0.32, 0.39);
        let comm_dir_l = Vec3::new(0.20, 0.94, -0.27);
        let comm_dir_r = Vec3::new(-0.20, 0.94, -0.27);

        let half_eye = 0.5 * eye_mm;
        let nose_shift = 0.65 * nose_mm;
        let half_malar = 0.5 * malar_mm;
        let half_gonion = 0.5 * gonion_mm;
        let half_comm = 0.5 * comm_mm;
        let half_brow = 0.5 * brow_mm;

        let n = positions.len().min(mean_cm.len());
        for (pos, &m) in positions[..n].iter_mut().zip(&mean_cm[..n]) {
            if !m.is_finite() || !pos.is_finite() {
                continue;
            }
            // Fast AABB reject for torso/limbs/back-of-skull/crown.
            if m.y < 145.5 || m.y > 171.5 || m.z < -2.0 {
                continue;
            }
            let neck_fade = smooth01((m.y - 145.5) * (1.0 / 3.5));
            let mut d = Vec3::ZERO;

            // 1. Orbital cant: antisymmetric vertical offset (+0.5 L, -0.5 R).
            let (we_l, we_r) = gauss_pair(m, 3.3, 162.1, 11.8, eye_inv_r2);
            d.y += half_eye * (we_l - we_r);

            // 2. Nasal septal/tip drift: smooth lateral shift along +x.
            let wn = gauss(m, nose_c, nose_inv_r2);
            d.x += nose_shift * wn;

            // 3. Unilateral malar fullness (+0.5 L, -0.5 R -> mirrored delta ~|malar_bias_mm|).
            let (wm_l, wm_r) = gauss_pair(m, 7.0, 160.7, 8.2, malar_inv_r2);
            d += malar_dir_l * (half_malar * wm_l) - malar_dir_r * (half_malar * wm_r);

            // 4. Dominant-side gonion jaw mass (+0.5 L, -0.5 R -> mirrored delta ~|gonion_bias_mm|).
            let (wg_l, wg_r) = gauss_pair(m, 6.1, 153.8, 3.8, gonion_inv_r2);
            d += gonion_dir_l * (half_gonion * wg_l) - gonion_dir_r * (half_gonion * wg_r);

            // 5. Resting labial commissure cant (+0.5 L, -0.5 R).
            let (wc_l, wc_r) = gauss_pair(m, 2.5, 155.5, 13.0, comm_inv_r2);
            d += comm_dir_l * (half_comm * wc_l) - comm_dir_r * (half_comm * wc_r);

            // 6. Unilateral brow arch lift (+0.5 L, -0.5 R).
            let (wb_l, wb_r) = gauss_pair(m, 4.2, 164.9, 12.2, brow_inv_r2);
            d.y += half_brow * (wb_l - wb_r);

            *pos += d * neck_fade;
        }
    }
}

fn sanitize(v: f32, max_abs: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-max_abs, max_abs)
    } else {
        0.0
    }
}

fn inv_r2(radii: Vec3) -> Vec3 {
    Vec3::new(
        1.0 / (radii.x * radii.x),
        1.0 / (radii.y * radii.y),
        1.0 / (radii.z * radii.z),
    )
}

/// Branchless C∞ `exp(-x)` for `x >= 0`, accurate to ~1e-5 over `[0, 12]`
/// via degree-4 Taylor on `x / 16` followed by 4 squarings (zero libm calls).
#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    if x >= 12.0 {
        return 0.0;
    }
    let u = x * 0.0625;
    let e = 1.0 - u * (1.0 - u * (0.5 - u * (0.166_666_67 - u * 0.041_666_668)));
    let e2 = e * e;
    let e4 = e2 * e2;
    let e8 = e4 * e4;
    e8 * e8
}

#[inline(always)]
fn gauss(p: Vec3, c: Vec3, inv_r2: Vec3) -> f32 {
    let q = p - c;
    let d2 = q.x * q.x * inv_r2.x + q.y * q.y * inv_r2.y + q.z * q.z * inv_r2.z;
    fast_exp_neg(d2)
}

#[inline(always)]
fn gauss_pair(m: Vec3, cx: f32, cy: f32, cz: f32, inv_r2: Vec3) -> (f32, f32) {
    let dy = m.y - cy;
    let dz = m.z - cz;
    let dyz2 = dy * dy * inv_r2.y + dz * dz * inv_r2.z;
    if dyz2 >= 12.0 {
        return (0.0, 0.0);
    }
    let dxl = m.x - cx;
    let dxr = m.x + cx;
    (
        fast_exp_neg(dyz2 + dxl * dxl * inv_r2.x),
        fast_exp_neg(dyz2 + dxr * dxr * inv_r2.x),
    )
}

#[inline]
fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// 4. Natural Multi-Melanin Hair Palette Helper
// ---------------------------------------------------------------------------

/// Physically calibrated natural human hair tones (eumelanin / pheomelanin
/// balance) as linear RGB fibre albedos for photorealistic rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NaturalHairTone {
    /// Rich deep espresso brown.
    Espresso,
    /// Warm medium-dark chestnut brown.
    DarkChestnut,
    /// Natural copper-auburn (pheomelanin-rich).
    WarmAuburn,
    /// Cool desaturated ash blonde.
    AshBlonde,
    /// Warm golden honey blonde.
    HoneyBlonde,
    /// Soft natural off-black (never pure zero void).
    SoftBlack,
    /// Natural silver / salt-and-pepper grey.
    SilverSalt,
}

impl NaturalHairTone {
    /// Every natural hair tone in canonical order.
    pub const ALL: [Self; 7] = [
        Self::Espresso,
        Self::DarkChestnut,
        Self::WarmAuburn,
        Self::AshBlonde,
        Self::HoneyBlonde,
        Self::SoftBlack,
        Self::SilverSalt,
    ];

    /// Linear RGB single-fibre albedo (`[r, g, b]` in `0.0..=1.0`), calibrated
    /// for `foreplay-persona`'s Marschner hair shader (non-neon).
    #[must_use]
    pub const fn linear_rgb(self) -> [f32; 3] {
        match self {
            Self::Espresso => [0.036, 0.020, 0.013],
            Self::DarkChestnut => [0.095, 0.040, 0.020],
            Self::WarmAuburn => [0.195, 0.044, 0.014],
            Self::AshBlonde => [0.342, 0.283, 0.196],
            Self::HoneyBlonde => [0.434, 0.262, 0.095],
            Self::SoftBlack => [0.012, 0.010, 0.010],
            Self::SilverSalt => [0.509, 0.491, 0.474],
        }
    }

    /// Same as [`Self::linear_rgb`] as a [`Vec3`].
    #[must_use]
    pub fn linear_vec3(self) -> Vec3 {
        Vec3::from(self.linear_rgb())
    }

    /// Human-readable palette name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Espresso => "espresso",
            Self::DarkChestnut => "dark_chestnut",
            Self::WarmAuburn => "warm_auburn",
            Self::AshBlonde => "ash_blonde",
            Self::HoneyBlonde => "honey_blonde",
            Self::SoftBlack => "soft_black",
            Self::SilverSalt => "silver_salt",
        }
    }
}
