// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Retaining-ligament contact & micro-strain facial/skin wrinkling.
//!
//! Models *Physics-Based Simulation of Contact-Induced Facial Wrinkling*
//! (arXiv, Jul 2026): epidermal/dermal buckling driven by both FACS muscular
//! compressive strain and external contact pressure/shear piling up against
//! osseocutaneous retaining ligaments that pin the skin to deep fascia.
//!
//! Buckling wavelength follows thin-film-on-compliant-substrate mechanics:
//!
//! `lambda = 2 * pi * h_epi * (E_epi / (3 * E_sub))^(1/3)`
//!
//! where age, hydration, and collagen density modulate the epidermal and
//! subcutaneous moduli as well as static resting crease memory.
//!
//! All coordinates use a normalized, bilaterally symmetric canonical face UV
//! layout in `[0, 1]^2` (`u = 0.5` midline, `v` increasing upward from chin to
//! hairline).

#![forbid(unsafe_code)]

use std::f32::consts::TAU;

use bevy_math::{Vec2, Vec3};
use foreplay_motion::face_instinct::{
    FACE_MUSCLE_CHANNELS, FaceMuscleState, is_bipolar_channel,
};

/// Canonical face width in millimetres used to convert UV spacing to physical phase.
const FACE_WIDTH_MM: f32 = 155.0;
/// Canonical face height in millimetres used to convert UV spacing to physical phase.
const FACE_HEIGHT_MM: f32 = 215.0;
/// Upper bound on simulated wrinkle amplitude in millimetres.
const MAX_AMPLITUDE_MM: f32 = 2.8;
/// Upper bound on tangent-space normal perturbation magnitude.
const MAX_NORMAL_DELTA: f32 = 0.85;
/// Lower bound on crevice ambient occlusion factor.
const MIN_AO_FACTOR: f32 = 0.35;
/// Upper bound on external contact pressure in kPa.
const MAX_PRESSURE_KPA: f32 = 500.0;

// Exact indices into `foreplay_motion::face_instinct::FACE_CHANNEL_NAMES`.
const CH_FRONTALIS_INNER_L: usize = 0;
const CH_FRONTALIS_INNER_R: usize = 1;
const CH_FRONTALIS_OUTER_L: usize = 2;
const CH_FRONTALIS_OUTER_R: usize = 3;
const CH_CORRUGATOR_L: usize = 4;
const CH_CORRUGATOR_R: usize = 5;
const CH_ORBICULARIS_OCULI_L: usize = 8;
const CH_ORBICULARIS_OCULI_R: usize = 9;
const CH_LEVATOR_LABII_AN_L: usize = 12;
const CH_LEVATOR_LABII_AN_R: usize = 13;
const CH_ZYGOMATICUS_MAJOR_L: usize = 16;
const CH_ZYGOMATICUS_MAJOR_R: usize = 17;
const CH_CHEEK_RAISER_L: usize = 28;
const CH_CHEEK_RAISER_R: usize = 29;
const CH_JAW_OPEN: usize = 57;

/// Major facial osseocutaneous retaining ligaments that pin skin against deep fascia,
/// causing compressive and contact-induced wrinkles to pile up at their boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetainingLigament {
    /// Periorbital tether rim framing lateral crow's-feet and infraorbital creases.
    OrbicularisRetaining,
    /// McGregor's patch / zygomatic arch anchor over the lateral malar eminence.
    Zygomatic,
    /// Deep medial fold tether flanking the alar-to-modiolus nasolabial crease.
    Nasolabial,
    /// Osseocutaneous mandibular ligament along the inferior jawline.
    Mandibular,
    /// Pre-auricular platysmal-auricular fascia tether along the posterior cheek.
    PlatysmalAuricular,
    /// Superior galea aponeurotica anchor capping frontalis brow compression.
    ForeheadGalea,
}

impl RetainingLigament {
    /// Canonical list of all six modeled retaining ligaments.
    pub const ALL: [Self; 6] = [
        Self::OrbicularisRetaining,
        Self::Zygomatic,
        Self::Nasolabial,
        Self::Mandibular,
        Self::PlatysmalAuricular,
        Self::ForeheadGalea,
    ];
}

/// Physical skin parameters controlling buckling wavelength, compliance, and
/// resting crease memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinBiomechanics {
    /// Biological skin age in years (sanitized to `12.0..=110.0`).
    pub age_years: f32,
    /// Stratum corneum hydration in `0.0..=1.0` (dry skin is stiffer and creases deeper).
    pub hydration: f32,
    /// Dermal collagen density in `0.0..=1.0` (loss reduces substrate stiffness).
    pub collagen_density: f32,
    /// Effective epidermal layer thickness in millimetres (sanitized to `0.04..=0.30`).
    pub epidermal_thickness_mm: f32,
}

impl SkinBiomechanics {
    /// Healthy young adult skin (`22 yr`): supple, elastic, zero static crease memory.
    #[must_use]
    pub const fn youth() -> Self {
        Self {
            age_years: 22.0,
            hydration: 0.85,
            collagen_density: 0.92,
            epidermal_thickness_mm: 0.085,
        }
    }

    /// Typical mid-adult skin (`38 yr`): subtle resting memory under high strain.
    #[must_use]
    pub const fn adult() -> Self {
        Self {
            age_years: 38.0,
            hydration: 0.65,
            collagen_density: 0.72,
            epidermal_thickness_mm: 0.095,
        }
    }

    /// Mature elder skin (`75 yr`): stiffer epidermis, softer subcutis, wider/deeper folds.
    #[must_use]
    pub const fn elder() -> Self {
        Self {
            age_years: 75.0,
            hydration: 0.42,
            collagen_density: 0.35,
            epidermal_thickness_mm: 0.110,
        }
    }

    /// Returns a finite, anatomically bounded copy of these parameters.
    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            age_years: sanitize_range(self.age_years, 38.0, 12.0, 110.0),
            hydration: sanitize_range(self.hydration, 0.65, 0.0, 1.0),
            collagen_density: sanitize_range(self.collagen_density, 0.72, 0.0, 1.0),
            epidermal_thickness_mm: sanitize_range(
                self.epidermal_thickness_mm,
                0.095,
                0.04,
                0.30,
            ),
        }
    }

    /// Normalized aging coordinate in `[0, 1]` spanning `20..=85` years.
    #[must_use]
    fn age_norm(self) -> f32 {
        ((self.age_years - 20.0) / 65.0).clamp(0.0, 1.0)
    }

    /// Effective epidermal-to-subcutaneous Young's modulus ratio `E_epi / E_sub`.
    #[must_use]
    pub fn stiffness_ratio(self) -> f32 {
        let s = self.sanitized();
        let a = s.age_norm();
        let dry_factor = 1.0 + 1.65 * (1.0 - s.hydration);
        let e_epi_kpa = 85.0 * (1.0 + 1.25 * a) * dry_factor;
        let e_sub_kpa = (18.0 * (0.45 + 0.55 * s.collagen_density) * (1.0 - 0.52 * a)).max(2.5);
        (e_epi_kpa / e_sub_kpa).clamp(2.0, 250.0)
    }

    /// Thin-film buckling wavelength `lambda = 2*pi * h_epi * (E_epi / (3 * E_sub))^(1/3)` in mm.
    #[must_use]
    pub fn buckling_wavelength_mm(self) -> f32 {
        let s = self.sanitized();
        let ratio = s.stiffness_ratio();
        TAU * s.epidermal_thickness_mm * (ratio / 3.0).cbrt()
    }

    /// Static resting crease memory in `[0, 1]`; zero at or below age 24.
    #[must_use]
    pub fn resting_crease_memory(self) -> f32 {
        let s = self.sanitized();
        let age_mem = ((s.age_years - 24.0) / 56.0).clamp(0.0, 1.0);
        (age_mem * age_mem * (0.45 + 0.55 * (1.0 - s.collagen_density))).clamp(0.0, 1.0)
    }

    /// Critical compressive strain threshold required to initiate buckling.
    #[must_use]
    fn critical_strain(self) -> f32 {
        let a = self.age_norm();
        (0.045 + 0.06 * self.collagen_density * self.hydration) * (1.0 - 0.55 * a).max(0.25)
    }

    /// Post-buckling amplitude multiplier capturing dehydration and collagen loss.
    #[must_use]
    fn compliance_gain(self) -> f32 {
        let a = self.age_norm();
        1.0 + 0.65 * (1.0 - self.hydration)
            + 0.55 * (1.0 - self.collagen_density)
            + 0.55 * a
    }
}

impl Default for SkinBiomechanics {
    fn default() -> Self {
        Self::adult()
    }
}

/// External mechanical press (finger, pillow, mask strap, cheek touch) applying
/// localized normal pressure and tangential shear against facial skin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactPress {
    /// Contact center in canonical face UV space `[0, 1]^2`.
    pub center_uv: Vec2,
    /// Contact footprint radius in UV units.
    pub radius_uv: f32,
    /// Peak normal contact pressure in kilopascals.
    pub pressure_kpa: f32,
    /// Optional tangential skin shear direction in UV space (normalized internally).
    pub shear_dir: Vec2,
}

impl ContactPress {
    /// Returns a sanitized copy with finite, bounded coordinates and pressure.
    #[must_use]
    fn sanitized(self) -> Self {
        let cx = sanitize_range(self.center_uv.x, 0.5, 0.0, 1.0);
        let cy = sanitize_range(self.center_uv.y, 0.5, 0.0, 1.0);
        let radius_uv = if self.radius_uv.is_finite() && self.radius_uv > 0.0 {
            self.radius_uv.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pressure_kpa = sanitize_range(self.pressure_kpa, 0.0, 0.0, MAX_PRESSURE_KPA);
        let shear_dir = if self.shear_dir.x.is_finite() && self.shear_dir.y.is_finite() {
            self.shear_dir.normalize_or_zero()
        } else {
            Vec2::ZERO
        };
        Self {
            center_uv: Vec2::new(cx, cy),
            radius_uv,
            pressure_kpa,
            shear_dir,
        }
    }
}

/// Evaluated micro-strain wrinkle state at a single facial UV sample.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WrinkleSample {
    /// Local crest-to-mean wrinkle amplitude in millimetres (`>= 0.0`).
    pub amplitude_mm: f32,
    /// Physical buckling wavelength in millimetres.
    pub wavelength_mm: f32,
    /// Unit-length direction along wrinkle ridge crests in UV space.
    pub ridge_dir: Vec2,
    /// Bounded tangent-space normal perturbation `(du, dv, 0)`.
    pub normal_delta: Vec3,
    /// Crevice ambient occlusion multiplier strictly inside `[0.35, 1.0]`.
    pub ao_factor: f32,
    /// Local retaining-ligament pinning stiffness in `[0, 1]`.
    pub ligament_pinning: f32,
}

/// Ligament anchor descriptor in canonical face UV space.
#[derive(Clone, Copy)]
struct LigamentAnchor {
    kind: RetainingLigament,
    pos: Vec2,
    radii: Vec2,
    stiffness: f32,
}

/// Bilaterally symmetric anatomical retaining-ligament anchors.
const LIGAMENT_ANCHORS: [LigamentAnchor; 11] = [
    // Superior frontalis galea aponeurotica anchor spanning upper forehead.
    LigamentAnchor {
        kind: RetainingLigament::ForeheadGalea,
        pos: Vec2::new(0.50, 0.80),
        radii: Vec2::new(0.24, 0.11),
        stiffness: 0.94,
    },
    // Orbital retaining ligament framing outer/infraorbital eyes.
    LigamentAnchor {
        kind: RetainingLigament::OrbicularisRetaining,
        pos: Vec2::new(0.27, 0.60),
        radii: Vec2::new(0.085, 0.070),
        stiffness: 0.92,
    },
    LigamentAnchor {
        kind: RetainingLigament::OrbicularisRetaining,
        pos: Vec2::new(0.73, 0.60),
        radii: Vec2::new(0.085, 0.070),
        stiffness: 0.92,
    },
    // Zygomatic retaining ligament (McGregor's patch) over lateral malar cheek.
    LigamentAnchor {
        kind: RetainingLigament::Zygomatic,
        pos: Vec2::new(0.24, 0.48),
        radii: Vec2::new(0.085, 0.070),
        stiffness: 0.96,
    },
    LigamentAnchor {
        kind: RetainingLigament::Zygomatic,
        pos: Vec2::new(0.76, 0.48),
        radii: Vec2::new(0.085, 0.070),
        stiffness: 0.96,
    },
    // Nasolabial deep fold tether flanking ala of nose to modiolus.
    LigamentAnchor {
        kind: RetainingLigament::Nasolabial,
        pos: Vec2::new(0.38, 0.42),
        radii: Vec2::new(0.068, 0.095),
        stiffness: 0.90,
    },
    LigamentAnchor {
        kind: RetainingLigament::Nasolabial,
        pos: Vec2::new(0.62, 0.42),
        radii: Vec2::new(0.068, 0.095),
        stiffness: 0.90,
    },
    // Mandibular retaining ligament along the jawline.
    LigamentAnchor {
        kind: RetainingLigament::Mandibular,
        pos: Vec2::new(0.34, 0.20),
        radii: Vec2::new(0.110, 0.075),
        stiffness: 0.91,
    },
    LigamentAnchor {
        kind: RetainingLigament::Mandibular,
        pos: Vec2::new(0.66, 0.20),
        radii: Vec2::new(0.110, 0.075),
        stiffness: 0.91,
    },
    // Platysmal-auricular tether near the ear / posterior cheek border.
    LigamentAnchor {
        kind: RetainingLigament::PlatysmalAuricular,
        pos: Vec2::new(0.10, 0.42),
        radii: Vec2::new(0.075, 0.130),
        stiffness: 0.89,
    },
    LigamentAnchor {
        kind: RetainingLigament::PlatysmalAuricular,
        pos: Vec2::new(0.90, 0.42),
        radii: Vec2::new(0.075, 0.130),
        stiffness: 0.89,
    },
];

/// Evaluates retaining-ligament-pinned facial wrinkling from FACS muscle channels
/// and external surface contacts with zero heap allocations inside [`Self::sample_uv`].
#[derive(Clone, Debug)]
pub struct LigamentWrinkleField {
    bio: SkinBiomechanics,
    muscles: [f32; FACE_MUSCLE_CHANNELS],
    contacts: Vec<ContactPress>,
    cached_wavelength_mm: f32,
    cached_rest_memory: f32,
    cached_critical_strain: f32,
    cached_compliance_gain: f32,
}

impl LigamentWrinkleField {
    /// Creates a new wrinkle field with neutral expression and no active contacts.
    #[must_use]
    pub fn new(bio: SkinBiomechanics) -> Self {
        let sanitized = bio.sanitized();
        Self {
            bio: sanitized,
            muscles: [0.0; FACE_MUSCLE_CHANNELS],
            contacts: Vec::new(),
            cached_wavelength_mm: sanitized.buckling_wavelength_mm(),
            cached_rest_memory: sanitized.resting_crease_memory(),
            cached_critical_strain: sanitized.critical_strain(),
            cached_compliance_gain: sanitized.compliance_gain(),
        }
    }

    /// Updates skin biomechanics and refreshes cached buckling parameters.
    pub fn set_biomechanics(&mut self, bio: SkinBiomechanics) {
        let sanitized = bio.sanitized();
        self.bio = sanitized;
        self.cached_wavelength_mm = sanitized.buckling_wavelength_mm();
        self.cached_rest_memory = sanitized.resting_crease_memory();
        self.cached_critical_strain = sanitized.critical_strain();
        self.cached_compliance_gain = sanitized.compliance_gain();
    }

    /// Returns the active (sanitized) skin biomechanics.
    #[must_use]
    pub const fn biomechanics(&self) -> SkinBiomechanics {
        self.bio
    }

    /// Copies FACS channel activations from a [`FaceMuscleState`].
    pub fn set_face_muscles(&mut self, muscles: &FaceMuscleState) {
        self.set_raw_muscles(&muscles.values);
    }

    /// Copies and sanitizes a raw 65-channel facial muscle array.
    pub fn set_raw_muscles(&mut self, values: &[f32; 65]) {
        for (i, &v) in values.iter().enumerate() {
            self.muscles[i] = if is_bipolar_channel(i) {
                sanitize_range(v, 0.0, -1.0, 1.0)
            } else {
                sanitize_range(v, 0.0, 0.0, 1.0)
            };
        }
    }

    /// Removes all active external contact presses while retaining buffer capacity.
    pub fn clear_contacts(&mut self) {
        self.contacts.clear();
    }

    /// Adds an external contact press (sanitized on insertion).
    pub fn push_contact(&mut self, press: ContactPress) {
        let clean = press.sanitized();
        if clean.radius_uv > 0.0 && clean.pressure_kpa > 0.0 {
            self.contacts.push(clean);
        }
    }

    /// Returns the dominant [`RetainingLigament`] and local pinning stiffness in `[0, 1]`
    /// at canonical face UV `uv`.
    #[must_use]
    pub fn ligament_pinning_at(&self, uv: Vec2) -> (RetainingLigament, f32) {
        let p = sanitize_uv(uv);
        let (anchor_kind, _, pinning) = dominant_ligament(p);
        (anchor_kind, pinning)
    }

    /// Samples wrinkle amplitude, buckling wavelength, ridge direction, tangent normal
    /// perturbation, crevice AO, and ligament pinning at canonical face UV `uv`.
    ///
    /// Performs zero heap allocations.
    #[must_use]
    pub fn sample_uv(&self, uv: Vec2, tangent_phase: f32) -> WrinkleSample {
        let p = sanitize_uv(uv);
        let phase_offset = if tangent_phase.is_finite() {
            tangent_phase.rem_euclid(TAU)
        } else {
            0.0
        };

        let (ligament_kind, anchor_pos, pinning) = dominant_ligament(p);
        let _ = ligament_kind;

        let mut total_strain = 0.0_f32;
        let mut ridge_acc = Vec2::ZERO;
        let mut weight_acc = 0.0_f32;

        // 1. Forehead horizontal expression creases (frontalis channels 0..4).
        let brow_l = 0.55 * self.muscles[CH_FRONTALIS_INNER_L]
            + 0.45 * self.muscles[CH_FRONTALIS_OUTER_L];
        let brow_r = 0.55 * self.muscles[CH_FRONTALIS_INNER_R]
            + 0.45 * self.muscles[CH_FRONTALIS_OUTER_R];
        let brow_local = lerp(brow_l, brow_r, ((p.x - 0.30) / 0.40).clamp(0.0, 1.0));
        let forehead_mask = ellipse_mask(p, Vec2::new(0.50, 0.77), Vec2::new(0.24, 0.11));
        if forehead_mask > 0.0 {
            let s = forehead_mask * (0.42 * brow_local + 0.16 * self.cached_rest_memory);
            accumulate_strain(&mut total_strain, &mut ridge_acc, &mut weight_acc, s, Vec2::X);
        }

        // 2. Glabellar vertical "11" frown creases (corrugator channels 4..6).
        let frown = 0.5 * (self.muscles[CH_CORRUGATOR_L] + self.muscles[CH_CORRUGATOR_R]);
        let glabella_mask = ellipse_mask(p, Vec2::new(0.50, 0.64), Vec2::new(0.068, 0.055));
        if glabella_mask > 0.0 {
            let s = glabella_mask * (0.50 * frown + 0.14 * self.cached_rest_memory);
            accumulate_strain(&mut total_strain, &mut ridge_acc, &mut weight_acc, s, Vec2::Y);
        }

        // 3. Lateral crow's-feet radiating from periorbital rims (smile + cheek + squint).
        let smile_l = self.muscles[CH_ZYGOMATICUS_MAJOR_L];
        let smile_r = self.muscles[CH_ZYGOMATICUS_MAJOR_R];
        let cheek_l = self.muscles[CH_CHEEK_RAISER_L];
        let cheek_r = self.muscles[CH_CHEEK_RAISER_R];
        let squint_l = self.muscles[CH_ORBICULARIS_OCULI_L];
        let squint_r = self.muscles[CH_ORBICULARIS_OCULI_R];
        let crows_l_drive = (0.45 * smile_l + 0.45 * cheek_l + 0.55 * squint_l).clamp(0.0, 1.0);
        let crows_r_drive = (0.45 * smile_r + 0.45 * cheek_r + 0.55 * squint_r).clamp(0.0, 1.0);
        let crows_l_mask = ellipse_mask(p, Vec2::new(0.24, 0.60), Vec2::new(0.085, 0.065));
        let crows_r_mask = ellipse_mask(p, Vec2::new(0.76, 0.60), Vec2::new(0.085, 0.065));
        if crows_l_mask > 0.0 {
            let rad = (p - Vec2::new(0.32, 0.60)).normalize_or_zero();
            let dir = if rad.length_squared() > 0.0 { rad } else { Vec2::X };
            let s = crows_l_mask * (0.42 * crows_l_drive + 0.15 * self.cached_rest_memory);
            accumulate_strain(&mut total_strain, &mut ridge_acc, &mut weight_acc, s, dir);
        }
        if crows_r_mask > 0.0 {
            let rad = (p - Vec2::new(0.68, 0.60)).normalize_or_zero();
            let dir = if rad.length_squared() > 0.0 { rad } else { Vec2::NEG_X };
            let s = crows_r_mask * (0.42 * crows_r_drive + 0.15 * self.cached_rest_memory);
            accumulate_strain(&mut total_strain, &mut ridge_acc, &mut weight_acc, s, dir);
        }

        // 4. Nasolabial fold creases piling up against the Nasolabial retaining ligament.
        let nl_l_drive = (0.68 * smile_l
            + 0.35 * cheek_l
            + 0.25 * self.muscles[CH_LEVATOR_LABII_AN_L])
            .clamp(0.0, 1.0);
        let nl_r_drive = (0.68 * smile_r
            + 0.35 * cheek_r
            + 0.25 * self.muscles[CH_LEVATOR_LABII_AN_R])
            .clamp(0.0, 1.0);
        let nl_l_mask = segment_mask(p, Vec2::new(0.42, 0.49), Vec2::new(0.35, 0.33), 0.075);
        let nl_r_mask = segment_mask(p, Vec2::new(0.58, 0.49), Vec2::new(0.65, 0.33), 0.075);
        if nl_l_mask > 0.0 {
            let dir = Vec2::new(-0.40, -0.92).normalize_or_zero();
            let s = nl_l_mask
                * (0.48 * nl_l_drive + 0.20 * self.cached_rest_memory)
                * (0.80 + 0.45 * pinning);
            accumulate_strain(&mut total_strain, &mut ridge_acc, &mut weight_acc, s, dir);
        }
        if nl_r_mask > 0.0 {
            let dir = Vec2::new(0.40, -0.92).normalize_or_zero();
            let s = nl_r_mask
                * (0.48 * nl_r_drive + 0.20 * self.cached_rest_memory)
                * (0.80 + 0.45 * pinning);
            accumulate_strain(&mut total_strain, &mut ridge_acc, &mut weight_acc, s, dir);
        }

        // 5. Mandibular / jawline micro-creasing under jaw opening and aging.
        let jaw_open = self.muscles[CH_JAW_OPEN];
        let jaw_l_mask = ellipse_mask(p, Vec2::new(0.34, 0.20), Vec2::new(0.115, 0.068));
        let jaw_r_mask = ellipse_mask(p, Vec2::new(0.66, 0.20), Vec2::new(0.115, 0.068));
        let jaw_mask = jaw_l_mask.max(jaw_r_mask);
        if jaw_mask > 0.0 {
            let s = jaw_mask
                * (0.20 * jaw_open + 0.14 * self.cached_rest_memory)
                * (0.85 + 0.35 * pinning);
            let dir = if p.x < 0.5 {
                Vec2::new(0.92, -0.39)
            } else {
                Vec2::new(0.92, 0.39)
            };
            accumulate_strain(&mut total_strain, &mut ridge_acc, &mut weight_acc, s, dir);
        }

        // 6. External ContactPress pile-up amplified by adjacent retaining-ligament pinning.
        for press in &self.contacts {
            let rel = p - press.center_uv;
            let dist = rel.length();
            if dist >= press.radius_uv * 1.45 {
                continue;
            }
            let r_norm = dist / press.radius_uv;
            // Core indentation + pronounced rim buckling pile-up near r/R ~ 0.65..1.05.
            let core = (1.0 - r_norm * 0.85).clamp(0.0, 1.0);
            let rim = (-((r_norm - 0.80) / 0.34).powi(2)).exp();
            let footprint = (0.38 * core + 0.82 * rim).clamp(0.0, 1.0);

            // Normalized pressure response with soft saturation up to 500 kPa.
            let pressure_norm = (press.pressure_kpa / (press.pressure_kpa + 35.0)).clamp(0.0, 1.0);
            // Retaining ligaments prevent sliding so creases pile up at pinned zones.
            let pile_up = 1.0 + 1.35 * pinning;
            let contact_strain = 0.72 * pressure_norm * footprint * pile_up;

            let radial = rel.normalize_or_zero();
            let to_anchor = (anchor_pos - press.center_uv).normalize_or_zero();
            let compression = if press.shear_dir.length_squared() > 0.0 {
                (0.55 * press.shear_dir + 0.30 * radial + 0.15 * to_anchor).normalize_or_zero()
            } else if radial.length_squared() > 0.0 {
                (0.75 * radial + 0.25 * to_anchor).normalize_or_zero()
            } else {
                Vec2::Y
            };
            // Buckling ridges run perpendicular to the local compression direction.
            let ridge = Vec2::new(-compression.y, compression.x).normalize_or_zero();
            let ridge = if ridge.length_squared() > 0.0 {
                ridge
            } else {
                Vec2::X
            };
            accumulate_strain(
                &mut total_strain,
                &mut ridge_acc,
                &mut weight_acc,
                contact_strain,
                ridge,
            );
        }

        // Canonical unit ridge direction (defaults to horizontal when unstrained).
        let ridge_dir = if weight_acc > 1e-6 && ridge_acc.length_squared() > 1e-8 {
            ridge_acc.normalize_or_zero()
        } else {
            Vec2::X
        };
        let ridge_dir = if ridge_dir.length_squared() > 1e-6 {
            ridge_dir
        } else {
            Vec2::X
        };

        let wavelength_mm = self.cached_wavelength_mm;

        // Supercritical post-buckling amplitude plus resting plastic crease memory.
        let excess_strain = (total_strain - self.cached_critical_strain).max(0.0);
        let dynamic_amp = if excess_strain > 0.0 {
            0.48 * wavelength_mm * self.cached_compliance_gain * excess_strain.sqrt()
        } else {
            0.0
        };
        let rest_amp = if self.cached_rest_memory > 0.0 {
            let regional_mask = forehead_mask.max(glabella_mask).max(crows_l_mask).max(crows_r_mask).max(nl_l_mask).max(nl_r_mask).max(jaw_mask);
            0.34 * wavelength_mm * self.cached_rest_memory * regional_mask * (0.65 + 0.35 * pinning)
        } else {
            0.0
        };
        let amplitude_mm = (dynamic_amp + rest_amp).clamp(0.0, MAX_AMPLITUDE_MM);

        if amplitude_mm <= 1e-6 {
            return WrinkleSample {
                amplitude_mm: 0.0,
                wavelength_mm,
                ridge_dir,
                normal_delta: Vec3::ZERO,
                ao_factor: 1.0,
                ligament_pinning: pinning,
            };
        }

        // Evaluate physical wrinkle phase across the ridge normal in a midline-mirrored
        // frame so left/right normal_delta and ao_factor mirror symmetrically around u = 0.5.
        let side_sign = if p.x < 0.5 { -1.0 } else { 1.0 };
        let ridge_mirrored = Vec2::new(ridge_dir.x * side_sign, ridge_dir.y);
        let ridge_canon = if ridge_mirrored.y < -1e-6
            || (ridge_mirrored.y.abs() <= 1e-6 && ridge_mirrored.x < 0.0)
        {
            -ridge_mirrored
        } else {
            ridge_mirrored
        };
        let across_mirrored = Vec2::new(-ridge_canon.y, ridge_canon.x);
        let phys_mm = Vec2::new((p.x - 0.5).abs() * FACE_WIDTH_MM, p.y * FACE_HEIGHT_MM);
        let phase_coord =
            (phys_mm.dot(across_mirrored) / wavelength_mm.max(0.1)) * TAU + phase_offset;
        let wave = phase_coord.sin();
        let slope = phase_coord.cos();
        let across = Vec2::new(across_mirrored.x * side_sign, across_mirrored.y);

        let slope_mag = ((amplitude_mm / wavelength_mm.max(0.2)) * 0.42).clamp(0.0, MAX_NORMAL_DELTA);
        let mut normal_delta = Vec3::new(-across.x * slope * slope_mag, -across.y * slope * slope_mag, 0.0);
        let nlen = normal_delta.length();
        if nlen > MAX_NORMAL_DELTA {
            normal_delta *= MAX_NORMAL_DELTA / nlen;
        }

        let depth_norm = (amplitude_mm / 1.35).clamp(0.0, 1.0);
        let valley_term = 0.35 + 0.65 * (0.5 - 0.5 * wave);
        let ao_factor = (1.0 - (1.0 - MIN_AO_FACTOR) * depth_norm * valley_term)
            .clamp(MIN_AO_FACTOR, 1.0);

        WrinkleSample {
            amplitude_mm,
            wavelength_mm,
            ridge_dir,
            normal_delta,
            ao_factor,
            ligament_pinning: pinning,
        }
    }
}

impl Default for LigamentWrinkleField {
    fn default() -> Self {
        Self::new(SkinBiomechanics::default())
    }
}

/// Evaluates the strongest retaining ligament kind and pinning weight at `p`,
/// blending the effective anchor position smoothly across nearby ligaments.
fn dominant_ligament(p: Vec2) -> (RetainingLigament, Vec2, f32) {
    let mut best_kind = RetainingLigament::Zygomatic;
    let mut best_pos = Vec2::new(0.24, 0.48);
    let mut best_weight = 0.0_f32;
    let mut pos_acc = Vec2::ZERO;
    let mut weight_sum = 0.0_f32;
    for anchor in &LIGAMENT_ANCHORS {
        let dx = (p.x - anchor.pos.x) / anchor.radii.x;
        let dy = (p.y - anchor.pos.y) / anchor.radii.y;
        let d2 = dx * dx + dy * dy;
        let w = anchor.stiffness * (-d2).exp();
        pos_acc += anchor.pos * w;
        weight_sum += w;
        if w > best_weight {
            best_weight = w;
            best_kind = anchor.kind;
            best_pos = anchor.pos;
        }
    }
    let blended_pos = if weight_sum > 1e-12 {
        pos_acc / weight_sum
    } else {
        best_pos
    };
    (best_kind, blended_pos, best_weight.clamp(0.0, 1.0))
}

/// Accumulates strain magnitude and aligns ridge orientation via nematic sign-folding
/// (so `dir` and `-dir` reinforce rather than cancel).
fn accumulate_strain(
    total_strain: &mut f32,
    ridge_acc: &mut Vec2,
    weight_acc: &mut f32,
    strain: f32,
    dir: Vec2,
) {
    if strain <= 0.0 {
        return;
    }
    *total_strain += strain;
    let unit = dir.normalize_or_zero();
    if unit.length_squared() <= 1e-6 {
        return;
    }
    let oriented = if *weight_acc > 0.0 && ridge_acc.dot(unit) < 0.0 {
        -unit
    } else {
        unit
    };
    *ridge_acc += oriented * strain;
    *weight_acc += strain;
}

/// Smooth elliptical Gaussian-like falloff returning `[0, 1]`.
fn ellipse_mask(p: Vec2, center: Vec2, radii: Vec2) -> f32 {
    let dx = (p.x - center.x) / radii.x;
    let dy = (p.y - center.y) / radii.y;
    let d2 = dx * dx + dy * dy;
    if d2 >= 3.2 {
        0.0
    } else {
        (-1.45 * d2).exp().clamp(0.0, 1.0)
    }
}

/// Smooth capsule falloff along segment `a..=b` with half-width `radius`.
fn segment_mask(p: Vec2, a: Vec2, b: Vec2, radius: f32) -> f32 {
    let ab = b - a;
    let denom = ab.length_squared().max(1e-8);
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    let closest = a + ab * t;
    let d = (p - closest).length() / radius.max(1e-4);
    let d2 = d * d;
    if d2 >= 3.2 {
        0.0
    } else {
        (-1.45 * d2).exp().clamp(0.0, 1.0)
    }
}

fn sanitize_range(value: f32, fallback: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback.clamp(min, max)
    }
}

fn sanitize_uv(uv: Vec2) -> Vec2 {
    Vec2::new(
        sanitize_range(uv.x, 0.5, 0.0, 1.0),
        sanitize_range(uv.y, 0.5, 0.0, 1.0),
    )
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn zero_strain_zero_contact_young_skin_is_smooth() {
        let field = LigamentWrinkleField::new(SkinBiomechanics::youth());
        for uv in [
            Vec2::new(0.50, 0.77),
            Vec2::new(0.50, 0.64),
            Vec2::new(0.38, 0.42),
            Vec2::new(0.26, 0.48),
            Vec2::new(0.34, 0.20),
        ] {
            let s = field.sample_uv(uv, 0.35);
            assert!(s.amplitude_mm <= 1e-6, "expected smooth young skin at {uv:?}, got {}", s.amplitude_mm);
            assert_eq!(s.normal_delta, Vec3::ZERO);
            assert!((s.ao_factor - 1.0).abs() <= 1e-6);
        }
    }

    #[test]
    fn elder_skin_buckles_wider_and_deeper_than_youth() {
        let youth_bio = SkinBiomechanics::youth();
        let elder_bio = SkinBiomechanics::elder();
        assert!(
            elder_bio.buckling_wavelength_mm() > youth_bio.buckling_wavelength_mm(),
            "elder wavelength should exceed youth wavelength"
        );
        assert!(elder_bio.resting_crease_memory() > youth_bio.resting_crease_memory());

        let mut youth = LigamentWrinkleField::new(youth_bio);
        let mut elder = LigamentWrinkleField::new(elder_bio);

        // Resting memory alone produces creases on elder skin, none on youth.
        let rest_y = youth.sample_uv(Vec2::new(0.50, 0.77), 0.0);
        let rest_e = elder.sample_uv(Vec2::new(0.50, 0.77), 0.0);
        assert!(rest_e.amplitude_mm > rest_y.amplitude_mm);
        assert!(rest_e.wavelength_mm > rest_y.wavelength_mm);

        // Under identical brow-raise strain, elder creases remain deeper and wider.
        let mut muscles = FaceMuscleState::neutral();
        for c in 0..4 {
            muscles.values[c] = 0.85;
        }
        youth.set_face_muscles(&muscles);
        elder.set_face_muscles(&muscles);
        let sy = youth.sample_uv(Vec2::new(0.50, 0.77), 0.5);
        let se = elder.sample_uv(Vec2::new(0.50, 0.77), 0.5);
        assert!(se.amplitude_mm > sy.amplitude_mm);
        assert!(se.ao_factor < sy.ao_factor);
    }

    #[test]
    fn hydration_and_collagen_modulate_crease_depth() {
        let mut muscles = FaceMuscleState::neutral();
        for c in 0..4 {
            muscles.values[c] = 0.9;
        }

        let hydrated = SkinBiomechanics {
            age_years: 42.0,
            hydration: 0.95,
            collagen_density: 0.80,
            epidermal_thickness_mm: 0.095,
        };
        let dehydrated = SkinBiomechanics {
            hydration: 0.15,
            ..hydrated
        };
        let low_collagen = SkinBiomechanics {
            collagen_density: 0.25,
            ..hydrated
        };

        let mut f_hyd = LigamentWrinkleField::new(hydrated);
        let mut f_dry = LigamentWrinkleField::new(dehydrated);
        let mut f_col = LigamentWrinkleField::new(low_collagen);
        f_hyd.set_face_muscles(&muscles);
        f_dry.set_face_muscles(&muscles);
        f_col.set_face_muscles(&muscles);

        let uv = Vec2::new(0.50, 0.77);
        let s_hyd = f_hyd.sample_uv(uv, 0.2);
        let s_dry = f_dry.sample_uv(uv, 0.2);
        let s_col = f_col.sample_uv(uv, 0.2);

        assert!(s_dry.amplitude_mm > s_hyd.amplitude_mm);
        assert!(s_dry.ao_factor < s_hyd.ao_factor);
        assert!(s_col.amplitude_mm > s_hyd.amplitude_mm);
        assert!(s_col.wavelength_mm > s_hyd.wavelength_mm);
    }

    #[test]
    fn cheek_contact_press_piles_up_near_zygomatic_ligament() {
        let mut field = LigamentWrinkleField::new(SkinBiomechanics::adult());
        field.push_contact(ContactPress {
            center_uv: Vec2::new(0.30, 0.48),
            radius_uv: 0.08,
            pressure_kpa: 45.0,
            shear_dir: Vec2::new(-1.0, 0.0),
        });

        // Rim side facing Zygomatic anchor (0.24, 0.48) has higher pinning and pile-up.
        let near_lig = field.sample_uv(Vec2::new(0.24, 0.48), 0.1);
        let away_from_lig = field.sample_uv(Vec2::new(0.36, 0.48), 0.1);
        let far_forehead = field.sample_uv(Vec2::new(0.50, 0.80), 0.1);

        let (lig, _) = field.ligament_pinning_at(Vec2::new(0.24, 0.48));
        assert_eq!(lig, RetainingLigament::Zygomatic);
        assert!(near_lig.ligament_pinning > away_from_lig.ligament_pinning);
        assert!(near_lig.amplitude_mm > away_from_lig.amplitude_mm);
        assert!(near_lig.amplitude_mm > far_forehead.amplitude_mm);
    }

    #[test]
    fn frown_creates_vertical_glabella_and_brow_raise_creates_horizontal_forehead() {
        let mut field = LigamentWrinkleField::new(SkinBiomechanics::adult());

        // Brow frown (corrugator channels 4..6) -> vertical glabellar ridges.
        let mut frown = FaceMuscleState::neutral();
        frown.values[4] = 1.0;
        frown.values[5] = 1.0;
        field.set_face_muscles(&frown);
        let s_frown = field.sample_uv(Vec2::new(0.50, 0.64), 0.0);
        assert!(s_frown.amplitude_mm > 0.05);
        assert!(
            s_frown.ridge_dir.y.abs() > s_frown.ridge_dir.x.abs(),
            "expected vertical glabellar ridge, got {:?}",
            s_frown.ridge_dir
        );

        // Brow raise (frontalis channels 0..4) -> horizontal forehead ridges.
        let mut raise = FaceMuscleState::neutral();
        for c in 0..4 {
            raise.values[c] = 1.0;
        }
        field.set_face_muscles(&raise);
        let s_raise = field.sample_uv(Vec2::new(0.50, 0.77), 0.0);
        assert!(s_raise.amplitude_mm > 0.05);
        assert!(
            s_raise.ridge_dir.x.abs() > s_raise.ridge_dir.y.abs(),
            "expected horizontal forehead ridge, got {:?}",
            s_raise.ridge_dir
        );
    }

    #[test]
    fn smile_triggers_nasolabial_and_crows_feet_creases() {
        let mut field = LigamentWrinkleField::new(SkinBiomechanics::adult());
        let base_nl = field.sample_uv(Vec2::new(0.39, 0.42), 0.2);
        let base_cf = field.sample_uv(Vec2::new(0.24, 0.60), 0.2);

        let mut smile = FaceMuscleState::neutral();
        smile.values[16] = 1.0;
        smile.values[17] = 1.0;
        field.set_face_muscles(&smile);

        let smile_nl = field.sample_uv(Vec2::new(0.39, 0.42), 0.2);
        let smile_cf = field.sample_uv(Vec2::new(0.24, 0.60), 0.2);

        assert!(smile_nl.amplitude_mm > base_nl.amplitude_mm + 0.05);
        assert!(smile_cf.amplitude_mm > base_cf.amplitude_mm + 0.02);
    }

    #[test]
    fn normal_delta_bounded_and_ao_within_unit_interval() {
        let mut field = LigamentWrinkleField::new(SkinBiomechanics::elder());
        let mut muscles = FaceMuscleState::neutral();
        for v in &mut muscles.values {
            *v = 1.0;
        }
        field.set_face_muscles(&muscles);
        field.push_contact(ContactPress {
            center_uv: Vec2::new(0.25, 0.50),
            radius_uv: 0.22,
            pressure_kpa: 400.0,
            shear_dir: Vec2::new(0.7, 0.7),
        });

        for ix in 0..=10 {
            for iy in 0..=10 {
                let uv = Vec2::new(ix as f32 / 10.0, iy as f32 / 10.0);
                for phase in [0.0, 1.57, 3.14, 4.71] {
                    let s = field.sample_uv(uv, phase);
                    assert!(s.amplitude_mm.is_finite() && s.amplitude_mm >= 0.0);
                    assert!(s.amplitude_mm <= MAX_AMPLITUDE_MM + 1e-5);
                    assert!(s.normal_delta.is_finite());
                    assert!(s.normal_delta.length() <= MAX_NORMAL_DELTA + 1e-4);
                    assert!(
                        (MIN_AO_FACTOR..=1.0).contains(&s.ao_factor),
                        "AO out of bounds: {}",
                        s.ao_factor
                    );
                    assert!((0.0..=1.0).contains(&s.ligament_pinning));
                }
            }
        }
    }

    #[test]
    fn ligament_pinning_covers_all_six_anchors() {
        let field = LigamentWrinkleField::new(SkinBiomechanics::adult());
        let probes = [
            (RetainingLigament::ForeheadGalea, Vec2::new(0.50, 0.80)),
            (RetainingLigament::OrbicularisRetaining, Vec2::new(0.27, 0.60)),
            (RetainingLigament::Zygomatic, Vec2::new(0.24, 0.48)),
            (RetainingLigament::Nasolabial, Vec2::new(0.38, 0.42)),
            (RetainingLigament::Mandibular, Vec2::new(0.34, 0.20)),
            (RetainingLigament::PlatysmalAuricular, Vec2::new(0.10, 0.42)),
        ];

        let mut seen = HashSet::new();
        for (expected, uv) in probes {
            let (got, stiffness) = field.ligament_pinning_at(uv);
            assert_eq!(got, expected, "unexpected ligament at {uv:?}");
            assert!(stiffness > 0.75, "expected high pinning at anchor {expected:?}, got {stiffness}");
            seen.insert(got);
        }
        assert_eq!(seen.len(), RetainingLigament::ALL.len());
    }

    #[test]
    fn sanitizes_non_finite_and_out_of_range_inputs() {
        let bad_bio = SkinBiomechanics {
            age_years: f32::NAN,
            hydration: f32::INFINITY,
            collagen_density: f32::NEG_INFINITY,
            epidermal_thickness_mm: -10.0,
        };
        let mut field = LigamentWrinkleField::new(bad_bio);
        let mut bad_muscles = [f32::NAN; 65];
        bad_muscles[0] = 999.0;
        bad_muscles[4] = f32::INFINITY;
        bad_muscles[16] = -5.0;
        field.set_raw_muscles(&bad_muscles);
        field.push_contact(ContactPress {
            center_uv: Vec2::new(f32::NAN, 42.0),
            radius_uv: f32::INFINITY,
            pressure_kpa: f32::INFINITY,
            shear_dir: Vec2::new(f32::NEG_INFINITY, f32::NAN),
        });

        let (lig, pin) = field.ligament_pinning_at(Vec2::new(f32::NAN, -99.0));
        let _ = lig;
        assert!(pin.is_finite() && (0.0..=1.0).contains(&pin));

        let s = field.sample_uv(Vec2::new(f32::INFINITY, f32::NEG_INFINITY), f32::NAN);
        assert!(s.amplitude_mm.is_finite() && s.amplitude_mm >= 0.0);
        assert!(s.wavelength_mm.is_finite() && s.wavelength_mm > 0.0);
        assert!(s.ridge_dir.is_finite());
        assert!(s.normal_delta.is_finite());
        assert!((MIN_AO_FACTOR..=1.0).contains(&s.ao_factor));
        assert!((0.0..=1.0).contains(&s.ligament_pinning));
    }

    #[test]
    fn symmetric_smile_and_zero_pressure_contact_behave_cleanly() {
        let mut field = LigamentWrinkleField::new(SkinBiomechanics::adult());
        let mut smile = FaceMuscleState::neutral();
        smile.values[16] = 0.8;
        smile.values[17] = 0.8;
        smile.values[28] = 0.5;
        smile.values[29] = 0.5;
        field.set_face_muscles(&smile);

        let left = field.sample_uv(Vec2::new(0.38, 0.42), 0.4);
        let right = field.sample_uv(Vec2::new(0.62, 0.42), 0.4);
        assert!((left.amplitude_mm - right.amplitude_mm).abs() < 1e-4);
        assert!((left.ligament_pinning - right.ligament_pinning).abs() < 1e-4);
        assert!(
            (left.normal_delta.x + right.normal_delta.x).abs() < 1e-4,
            "expected mirrored normal_delta.x: left={}, right={}",
            left.normal_delta.x,
            right.normal_delta.x
        );
        assert!(
            (left.normal_delta.y - right.normal_delta.y).abs() < 1e-4,
            "expected equal normal_delta.y: left={}, right={}",
            left.normal_delta.y,
            right.normal_delta.y
        );
        assert!(
            (left.normal_delta.z - right.normal_delta.z).abs() < 1e-4,
            "expected equal normal_delta.z: left={}, right={}",
            left.normal_delta.z,
            right.normal_delta.z
        );
        assert!(
            (left.ao_factor - right.ao_factor).abs() < 1e-4,
            "expected equal ao_factor: left={}, right={}",
            left.ao_factor,
            right.ao_factor
        );

        field.push_contact(ContactPress {
            center_uv: Vec2::new(0.50, 0.50),
            radius_uv: 0.1,
            pressure_kpa: 0.0,
            shear_dir: Vec2::X,
        });
        let left_after = field.sample_uv(Vec2::new(0.38, 0.42), 0.4);
        assert_eq!(left, left_after);
    }
}
