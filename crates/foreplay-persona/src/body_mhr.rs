// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Parametric MHR (Momentum Human Rig, Apache-2.0 style) body solver.
//!
//! Provides anthropometric body measurements, extremity profiling,
//! calibrated reference-character body presets, deterministic pose-independent
//! identity hashing, and quantized `i16` sparse vertex deformation for neutral
//! character meshes.

#![forbid(unsafe_code)]

use crate::anatomy_phenotype::AnatomicalPhenotypeParams;
use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// Canonical anthropometric body measurements in centimeters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyMeasurements {
    /// Total standing height in centimeters.
    pub height_cm: f32,
    /// Chest circumference in centimeters.
    pub chest_cm: f32,
    /// Waist circumference in centimeters.
    pub waist_cm: f32,
    /// Hip circumference in centimeters.
    pub hips_cm: f32,
    /// Inseam (crotch-to-ankle) length in centimeters.
    pub inseam_cm: f32,
    /// Biacromial shoulder width in centimeters.
    pub shoulder_width_cm: f32,
    /// Acromion-to-wrist arm length in centimeters.
    pub arm_length_cm: f32,
}

impl Default for BodyMeasurements {
    fn default() -> Self {
        Self {
            height_cm: 175.0,
            chest_cm: 96.0,
            waist_cm: 80.0,
            hips_cm: 96.0,
            inseam_cm: 81.0,
            shoulder_width_cm: 44.0,
            arm_length_cm: 61.0,
        }
    }
}

/// Six calibrated reference-character adult body presets spanning diverse statures,
/// skeletal frames, adiposity, and muscular development.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PersonaBodyPreset {
    /// Petite, slender female build (`158 cm`, `48 kg`, narrow frame, low fat/muscle).
    FemalePetiteSlender,
    /// Balanced athletic female build (`170 cm`, `61 kg`, toned musculature).
    #[default]
    FemaleAthleticToned,
    /// Fuller curvy female build (`174 cm`, `86 kg`, fuller bust/hips/thighs/waist).
    FemaleCurvyHeavy,
    /// Lean slender male build (`176 cm`, `64 kg`, lean frame, narrow waist/hips).
    MaleLeanSlender,
    /// Broad V-taper athletic male build (`185 cm`, `90 kg`, muscular chest/arms/quads).
    MaleAthleticMuscular,
    /// Heavy stocky male build (`190 cm`, `112 kg`, broad torso/waist/limbs).
    MaleBroadHeavy,
}

impl PersonaBodyPreset {
    /// Canonical ordered list of all six body presets.
    pub const ALL: [Self; 6] = [
        Self::FemalePetiteSlender,
        Self::FemaleAthleticToned,
        Self::FemaleCurvyHeavy,
        Self::MaleLeanSlender,
        Self::MaleAthleticMuscular,
        Self::MaleBroadHeavy,
    ];

    /// Human-readable display label for UI and diagnostics.
    #[must_use]
    pub const fn display_name(&self) -> &'static str {
        match self {
            Self::FemalePetiteSlender => "Female Petite Slender",
            Self::FemaleAthleticToned => "Female Athletic Toned",
            Self::FemaleCurvyHeavy => "Female Curvy Heavy",
            Self::MaleLeanSlender => "Male Lean Slender",
            Self::MaleAthleticMuscular => "Male Athletic Muscular",
            Self::MaleBroadHeavy => "Male Broad Heavy",
        }
    }

    /// Reference body mass in kilograms.
    #[must_use]
    pub const fn weight_kg(&self) -> f32 {
        match self {
            Self::FemalePetiteSlender => 48.0,
            Self::FemaleAthleticToned => 61.0,
            Self::FemaleCurvyHeavy => 86.0,
            Self::MaleLeanSlender => 64.0,
            Self::MaleAthleticMuscular => 90.0,
            Self::MaleBroadHeavy => 112.0,
        }
    }

    /// Returns the calibrated anthropometric [`BodyMeasurements`] (cm) for this preset.
    #[must_use]
    pub const fn measurements(&self) -> BodyMeasurements {
        match self {
            Self::FemalePetiteSlender => BodyMeasurements {
                height_cm: 158.0,
                chest_cm: 80.0,
                waist_cm: 60.0,
                hips_cm: 86.0,
                inseam_cm: 73.0,
                shoulder_width_cm: 36.0,
                arm_length_cm: 54.0,
            },
            Self::FemaleAthleticToned => BodyMeasurements {
                height_cm: 170.0,
                chest_cm: 90.0,
                waist_cm: 68.0,
                hips_cm: 96.0,
                inseam_cm: 80.0,
                shoulder_width_cm: 41.0,
                arm_length_cm: 59.0,
            },
            Self::FemaleCurvyHeavy => BodyMeasurements {
                height_cm: 174.0,
                chest_cm: 108.0,
                waist_cm: 88.0,
                hips_cm: 118.0,
                inseam_cm: 79.0,
                shoulder_width_cm: 43.0,
                arm_length_cm: 60.0,
            },
            Self::MaleLeanSlender => BodyMeasurements {
                height_cm: 176.0,
                chest_cm: 91.0,
                waist_cm: 74.0,
                hips_cm: 90.0,
                inseam_cm: 82.0,
                shoulder_width_cm: 42.5,
                arm_length_cm: 62.0,
            },
            Self::MaleAthleticMuscular => BodyMeasurements {
                height_cm: 185.0,
                chest_cm: 112.0,
                waist_cm: 84.0,
                hips_cm: 101.0,
                inseam_cm: 86.0,
                shoulder_width_cm: 51.0,
                arm_length_cm: 65.5,
            },
            Self::MaleBroadHeavy => BodyMeasurements {
                height_cm: 190.0,
                chest_cm: 124.0,
                waist_cm: 108.0,
                hips_cm: 116.0,
                inseam_cm: 86.5,
                shoulder_width_cm: 53.5,
                arm_length_cm: 67.5,
            },
        }
    }

    /// Returns the calibrated [`AnatomicalPhenotypeParams`] for this preset.
    #[must_use]
    pub fn phenotype(&self) -> AnatomicalPhenotypeParams {
        match self {
            Self::FemalePetiteSlender => AnatomicalPhenotypeParams {
                age_years: 26.0,
                sex_spectrum: 0.08,
                muscle_mass: 0.28,
                body_fat: 0.17,
                bone_frame_robustness: 0.22,
                shoulder_to_hip_ratio: 1.08,
                pelvic_tilt_deg: 4.0,
                ribcage_depth: 0.88,
                abdominal_distension: 0.0,
                posture_arch: 0.05,
                skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(26.0),
            },
            Self::FemaleAthleticToned => AnatomicalPhenotypeParams {
                age_years: 27.0,
                sex_spectrum: 0.12,
                muscle_mass: 0.68,
                body_fat: 0.20,
                bone_frame_robustness: 0.46,
                shoulder_to_hip_ratio: 1.18,
                pelvic_tilt_deg: 3.0,
                ribcage_depth: 0.96,
                abdominal_distension: 0.0,
                posture_arch: 0.08,
                skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(27.0),
            },
            Self::FemaleCurvyHeavy => AnatomicalPhenotypeParams {
                age_years: 30.0,
                sex_spectrum: 0.05,
                muscle_mass: 0.34,
                body_fat: 0.72,
                bone_frame_robustness: 0.62,
                shoulder_to_hip_ratio: 1.02,
                pelvic_tilt_deg: 6.0,
                ribcage_depth: 1.14,
                abdominal_distension: 0.28,
                posture_arch: 0.04,
                skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(30.0),
            },
            Self::MaleLeanSlender => AnatomicalPhenotypeParams {
                age_years: 26.0,
                sex_spectrum: 0.88,
                muscle_mass: 0.35,
                body_fat: 0.14,
                bone_frame_robustness: 0.34,
                shoulder_to_hip_ratio: 1.32,
                pelvic_tilt_deg: 0.0,
                ribcage_depth: 0.94,
                abdominal_distension: 0.0,
                posture_arch: 0.02,
                skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(26.0),
            },
            Self::MaleAthleticMuscular => AnatomicalPhenotypeParams {
                age_years: 28.0,
                sex_spectrum: 0.96,
                muscle_mass: 0.86,
                body_fat: 0.16,
                bone_frame_robustness: 0.72,
                shoulder_to_hip_ratio: 1.56,
                pelvic_tilt_deg: -1.0,
                ribcage_depth: 1.12,
                abdominal_distension: 0.0,
                posture_arch: 0.10,
                skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(28.0),
            },
            Self::MaleBroadHeavy => AnatomicalPhenotypeParams {
                age_years: 34.0,
                sex_spectrum: 0.92,
                muscle_mass: 0.62,
                body_fat: 0.68,
                bone_frame_robustness: 0.90,
                shoulder_to_hip_ratio: 1.40,
                pelvic_tilt_deg: 1.5,
                ribcage_depth: 1.28,
                abdominal_distension: 0.42,
                posture_arch: 0.0,
                skin_elasticity: AnatomicalPhenotypeParams::expected_skin_elasticity(34.0),
            },
        }
    }

    /// Builds neutral [`PersonaBodyParams`] calibrated for this preset.
    #[must_use]
    pub fn body_params(&self) -> PersonaBodyParams {
        let meas = self.measurements();
        let pheno = self.phenotype();
        let hand_scale =
            (0.90 + 0.10 * (meas.height_cm / 175.0) + 0.08 * (pheno.bone_frame_robustness - 0.5))
                .clamp(0.75, 1.22);
        PersonaBodyParams {
            measurements: meas,
            extremities: ExtremityProfile {
                hand_scale,
                ..ExtremityProfile::default()
            },
            shape_weights: Vec::new(),
            shoulder_balance: 0.0,
            crease_intensity: (1.0 - pheno.skin_elasticity).clamp(0.05, 0.95),
        }
    }
}

/// Parametric controls for hands, fingers, nails, and feet.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExtremityProfile {
    /// Uniform hand scale multiplier (`1.0` = neutral).
    pub hand_scale: f32,
    /// Finger taper factor (`-1.0` = broad, `0.0` = neutral, `1.0` = tapered).
    pub finger_taper: f32,
    /// Nail length extension factor (`0.0` = short, `1.0` = long).
    pub nail_length: f32,
    /// Foot medial arch height factor (`0.0` = flat, `1.0` = high arch).
    pub foot_arch: f32,
    /// Toe splay / spread factor (`-1.0` = narrow, `0.0` = neutral, `1.0` = wide).
    pub toe_spread: f32,
}

impl Default for ExtremityProfile {
    fn default() -> Self {
        Self {
            hand_scale: 1.0,
            finger_taper: 0.0,
            nail_length: 0.25,
            foot_arch: 0.5,
            toe_spread: 0.0,
        }
    }
}

/// Neutral body identity parameters, decoupled from runtime pose and expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaBodyParams {
    /// Anthropometric measurements in centimeters.
    pub measurements: BodyMeasurements,
    /// Hand and foot extremity profile.
    pub extremities: ExtremityProfile,
    /// Weights for sparse MHR shape bases.
    pub shape_weights: Vec<f32>,
    /// Left/right shoulder height asymmetry (`-1.0` = left low, `1.0` = right low).
    pub shoulder_balance: f32,
    /// Skin/muscle crease intensity multiplier (`0.0`..=`1.0`).
    pub crease_intensity: f32,
}

impl Default for PersonaBodyParams {
    fn default() -> Self {
        Self {
            measurements: BodyMeasurements::default(),
            extremities: ExtremityProfile::default(),
            shape_weights: Vec::new(),
            shoulder_balance: 0.0,
            crease_intensity: 0.5,
        }
    }
}

impl PersonaBodyParams {
    /// Computes a deterministic 64-bit FNV-1a identity key from the neutral body
    /// parameters, ignoring runtime pose or facial expression so cached neutral
    /// meshes can be keyed stably across animation frames.
    pub fn identity_key(&self) -> u64 {
        const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

        let mut hash = FNV_OFFSET_BASIS;

        fnv1a_mix_f32(&mut hash, self.measurements.height_cm);
        fnv1a_mix_f32(&mut hash, self.measurements.chest_cm);
        fnv1a_mix_f32(&mut hash, self.measurements.waist_cm);
        fnv1a_mix_f32(&mut hash, self.measurements.hips_cm);
        fnv1a_mix_f32(&mut hash, self.measurements.inseam_cm);
        fnv1a_mix_f32(&mut hash, self.measurements.shoulder_width_cm);
        fnv1a_mix_f32(&mut hash, self.measurements.arm_length_cm);

        fnv1a_mix_f32(&mut hash, self.extremities.hand_scale);
        fnv1a_mix_f32(&mut hash, self.extremities.finger_taper);
        fnv1a_mix_f32(&mut hash, self.extremities.nail_length);
        fnv1a_mix_f32(&mut hash, self.extremities.foot_arch);
        fnv1a_mix_f32(&mut hash, self.extremities.toe_spread);

        fnv1a_mix_bytes(&mut hash, &(self.shape_weights.len() as u64).to_le_bytes());
        for &weight in &self.shape_weights {
            fnv1a_mix_f32(&mut hash, weight);
        }

        fnv1a_mix_f32(&mut hash, self.shoulder_balance);
        fnv1a_mix_f32(&mut hash, self.crease_intensity);

        hash
    }
}

fn fnv1a_mix_bytes(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
}

fn fnv1a_mix_f32(hash: &mut u64, value: f32) {
    // Canonicalize -0.0 to +0.0 and NaN to a single quiet NaN bit pattern.
    let bits = if value.is_nan() {
        0x7fc0_0000_u32
    } else if value == 0.0 {
        0_u32
    } else {
        value.to_bits()
    };
    fnv1a_mix_bytes(hash, &bits.to_le_bytes());
}

/// Single quantized `i16` sparse vertex displacement entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseMorphDelta {
    /// Target vertex index in the neutral mesh.
    pub vertex_index: u32,
    /// Quantized displacement along X, Y, Z.
    pub delta: [i16; 3],
}

/// Sparse MHR shape basis storing quantized `i16` vertex deltas and a shared scale.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseShapeBasis {
    /// Dequantization scale: `displacement = delta as f32 * scale`.
    pub scale: f32,
    /// Non-zero sparse vertex deltas for this shape basis.
    pub deltas: Vec<SparseMorphDelta>,
}

impl SparseShapeBasis {
    pub(crate) fn accumulate(&self, weight: f32, positions: &mut [Vec3]) {
        if weight.abs() <= 1e-6 || self.scale == 0.0 {
            return;
        }
        let factor = self.scale * weight;
        for delta in &self.deltas {
            if let Some(position) = positions.get_mut(delta.vertex_index as usize) {
                *position += Vec3::new(
                    f32::from(delta.delta[0]) * factor,
                    f32::from(delta.delta[1]) * factor,
                    f32::from(delta.delta[2]) * factor,
                );
            }
        }
    }
}

/// Anatomical region classification for extremity and anthropometric modulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BodyRegion {
    /// Head, neck, and torso.
    Torso,
    /// Upper-limb / arm vertices.
    Arm,
    /// Hand and finger vertices.
    Hand,
    /// Lower-limb / leg vertices.
    Leg,
    /// Foot and toe vertices.
    Foot,
}

/// Evaluates neutral MHR body meshes from `PersonaBodyParams`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PersonaBodySolver {
    /// Reference neutral mesh vertex positions (Y-up, meters).
    pub base_vertices: Vec<Vec3>,
    /// Reference anthropometric measurements corresponding to `base_vertices`.
    pub reference_measurements: BodyMeasurements,
    /// Quantized `i16` sparse shape bases.
    pub shape_bases: Vec<SparseShapeBasis>,
    /// Optional per-vertex region tags; if empty, heuristic bounds are used.
    pub vertex_regions: Vec<BodyRegion>,
}

impl PersonaBodySolver {
    /// Creates a new solver from a reference mesh and its reference measurements.
    pub fn from_base_mesh(
        base_vertices: Vec<Vec3>,
        reference_measurements: BodyMeasurements,
    ) -> Self {
        Self {
            base_vertices,
            reference_measurements,
            shape_bases: Vec::new(),
            vertex_regions: Vec::new(),
        }
    }

    /// Appends a pre-quantized sparse shape basis.
    pub fn add_quantized_shape_basis(&mut self, scale: f32, deltas: Vec<SparseMorphDelta>) {
        self.shape_bases.push(SparseShapeBasis { scale, deltas });
    }

    /// Quantizes a dense per-vertex displacement slice into a `SparseShapeBasis`,
    /// omitting vertices whose magnitude is at or below `epsilon`.
    pub fn quantize_dense_basis(dense_deltas: &[Vec3], epsilon: f32) -> SparseShapeBasis {
        let mut max_abs = 0.0_f32;
        for &d in dense_deltas {
            max_abs = max_abs.max(d.x.abs()).max(d.y.abs()).max(d.z.abs());
        }

        if max_abs <= epsilon {
            return SparseShapeBasis {
                scale: 0.0,
                deltas: Vec::new(),
            };
        }

        let scale = max_abs / f32::from(i16::MAX);
        let inv_scale = 1.0 / scale;
        let mut deltas = Vec::new();

        for (idx, &d) in dense_deltas.iter().enumerate() {
            if d.length() <= epsilon {
                continue;
            }
            let qx = (d.x * inv_scale)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            let qy = (d.y * inv_scale)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            let qz = (d.z * inv_scale)
                .round()
                .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16;
            if qx != 0 || qy != 0 || qz != 0 {
                deltas.push(SparseMorphDelta {
                    vertex_index: idx as u32,
                    delta: [qx, qy, qz],
                });
            }
        }

        SparseShapeBasis { scale, deltas }
    }

    /// Computes the shoulder-balance asymmetry offset for a single vertex.
    ///
    /// Positive `shoulder_balance` slightly elevates the left shoulder (`x < 0`)
    /// and lowers the right shoulder (`x > 0`) smoothly across the shoulder band.
    pub fn compute_shoulder_balance_delta(&self, vertex: Vec3, shoulder_balance: f32) -> Vec3 {
        if shoulder_balance.abs() <= 1e-6 {
            return Vec3::ZERO;
        }

        let ref_height_m = (self.reference_measurements.height_cm * 0.01).max(0.5);
        let shoulder_y = ref_height_m * 0.81;
        let band_half_height = ref_height_m * 0.12;
        let y_dist = (vertex.y - shoulder_y).abs();
        if y_dist >= band_half_height {
            return Vec3::ZERO;
        }

        let half_shoulder_m = (self.reference_measurements.shoulder_width_cm * 0.005).max(0.1);
        let y_falloff = 1.0 - (y_dist / band_half_height);
        let x_weight = (vertex.x / half_shoulder_m).clamp(-1.5, 1.5);

        // Max vertical tilt at shoulder tip is 2.5 cm per unit balance.
        let dy = -shoulder_balance * 0.025 * y_falloff * x_weight;
        Vec3::new(0.0, dy, 0.0)
    }

    /// Solves the neutral deformed vertex positions into `out_positions`.
    ///
    /// # Panics
    /// Panics if `out_positions.len() != self.base_vertices.len()`.
    pub fn solve_neutral_vertices(&self, params: &PersonaBodyParams, out_positions: &mut [Vec3]) {
        assert_eq!(
            out_positions.len(),
            self.base_vertices.len(),
            "out_positions length must match base_vertices length"
        );

        let ref_m = &self.reference_measurements;
        let m = &params.measurements;

        let height_scale = (m.height_cm / ref_m.height_cm.max(1.0)).max(0.1);
        let inseam_scale = (m.inseam_cm / ref_m.inseam_cm.max(1.0)).max(0.1);
        let shoulder_scale = (m.shoulder_width_cm / ref_m.shoulder_width_cm.max(1.0)).max(0.1);
        let arm_scale = (m.arm_length_cm / ref_m.arm_length_cm.max(1.0)).max(0.1);
        let chest_scale = (m.chest_cm / ref_m.chest_cm.max(1.0)).max(0.1);
        let waist_scale = (m.waist_cm / ref_m.waist_cm.max(1.0)).max(0.1);
        let hips_scale = (m.hips_cm / ref_m.hips_cm.max(1.0)).max(0.1);

        let ref_height_m = (ref_m.height_cm * 0.01).max(0.5);
        let ref_inseam_m = (ref_m.inseam_cm * 0.01).max(0.2);
        let ref_half_shoulder_m = (ref_m.shoulder_width_cm * 0.005).max(0.1);

        for (idx, (&base, out)) in self
            .base_vertices
            .iter()
            .zip(out_positions.iter_mut())
            .enumerate()
        {
            let region = self.vertex_regions.get(idx).copied().unwrap_or_else(|| {
                classify_region_heuristic(base, ref_height_m, ref_inseam_m, ref_half_shoulder_m)
            });

            // Regional girth interpolation along vertical axis.
            let y_norm = (base.y / ref_height_m).clamp(0.0, 1.0);
            let girth_scale = if y_norm < 0.52 {
                hips_scale
            } else if y_norm < 0.65 {
                let t = (y_norm - 0.52) / 0.13;
                hips_scale * (1.0 - t) + waist_scale * t
            } else if y_norm < 0.80 {
                let t = (y_norm - 0.65) / 0.15;
                waist_scale * (1.0 - t) + chest_scale * t
            } else {
                chest_scale
            };

            let mut pos = match region {
                BodyRegion::Leg => Vec3::new(
                    base.x * girth_scale,
                    base.y * inseam_scale,
                    base.z * girth_scale,
                ),
                BodyRegion::Foot => {
                    let arch_lift = if base.y < 0.08 {
                        params.extremities.foot_arch
                            * 0.01
                            * (1.0 - (base.y / 0.08).clamp(0.0, 1.0))
                    } else {
                        0.0
                    };
                    let toe_x = base.x * (1.0 + params.extremities.toe_spread * 0.08);
                    Vec3::new(
                        toe_x * girth_scale,
                        base.y * inseam_scale + arch_lift,
                        base.z * girth_scale,
                    )
                }
                BodyRegion::Arm => {
                    let lateral_sign = base.x.signum();
                    let arm_offset = (base.x.abs() - ref_half_shoulder_m).max(0.0);
                    let scaled_x = lateral_sign
                        * (ref_half_shoulder_m * shoulder_scale + arm_offset * arm_scale);
                    Vec3::new(scaled_x, base.y * height_scale, base.z * chest_scale)
                }
                BodyRegion::Hand => {
                    let lateral_sign = base.x.signum();
                    let arm_offset = (base.x.abs() - ref_half_shoulder_m).max(0.0);
                    let scaled_x = lateral_sign
                        * (ref_half_shoulder_m * shoulder_scale
                            + arm_offset * arm_scale * params.extremities.hand_scale);
                    let taper = 1.0 - params.extremities.finger_taper * 0.05;
                    let nail = lateral_sign * params.extremities.nail_length * 0.005;
                    Vec3::new(
                        scaled_x + nail,
                        base.y * height_scale,
                        base.z * params.extremities.hand_scale * taper,
                    )
                }
                BodyRegion::Torso => Vec3::new(
                    base.x * (girth_scale * 0.5 + shoulder_scale * 0.5),
                    base.y * height_scale,
                    base.z * girth_scale,
                ),
            };

            pos += self.compute_shoulder_balance_delta(base, params.shoulder_balance);
            *out = pos;
        }

        // Accumulate quantized i16 sparse shape bases.
        for (basis, &weight) in self.shape_bases.iter().zip(params.shape_weights.iter()) {
            basis.accumulate(weight, out_positions);
        }
    }
}

fn classify_region_heuristic(
    vertex: Vec3,
    ref_height_m: f32,
    ref_inseam_m: f32,
    ref_half_shoulder_m: f32,
) -> BodyRegion {
    if vertex.y < 0.09 {
        BodyRegion::Foot
    } else if vertex.y < ref_inseam_m {
        BodyRegion::Leg
    } else if vertex.x.abs() > ref_half_shoulder_m * 1.65 && vertex.y < ref_height_m * 0.85 {
        BodyRegion::Hand
    } else if vertex.x.abs() > ref_half_shoulder_m * 1.05 && vertex.y < ref_height_m * 0.86 {
        BodyRegion::Arm
    } else {
        BodyRegion::Torso
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_key_is_deterministic_and_pose_independent() {
        let a = PersonaBodyParams {
            shape_weights: vec![0.25, -0.5, 0.0],
            ..Default::default()
        };
        let mut b = a.clone();
        // -0.0 must hash identically to +0.0.
        b.shape_weights[2] = -0.0;
        b.shoulder_balance = -0.0;

        assert_eq!(a.identity_key(), b.identity_key());

        // Modifying any neutral measurement changes the identity key.
        let mut c = a.clone();
        c.measurements.height_cm += 0.5;
        assert_ne!(a.identity_key(), c.identity_key());

        let mut d = a.clone();
        d.crease_intensity = 0.9;
        assert_ne!(a.identity_key(), d.identity_key());
    }

    #[test]
    fn anthropometric_scaling_scales_height_and_shoulders() {
        let ref_m = BodyMeasurements::default();
        let base_verts = vec![
            Vec3::new(0.0, 1.75, 0.0),  // head top (Torso)
            Vec3::new(0.22, 1.42, 0.0), // right shoulder (Torso)
            Vec3::new(0.05, 0.40, 0.0), // leg
        ];
        let solver = PersonaBodySolver::from_base_mesh(base_verts, ref_m);

        let mut params = PersonaBodyParams::default();
        params.measurements.height_cm = ref_m.height_cm * 1.2;
        params.measurements.inseam_cm = ref_m.inseam_cm * 1.1;
        params.measurements.shoulder_width_cm = ref_m.shoulder_width_cm * 1.5;

        let mut out = vec![Vec3::ZERO; 3];
        solver.solve_neutral_vertices(&params, &mut out);

        assert!((out[0].y - 1.75 * 1.2).abs() < 1e-4);
        assert!(out[1].x > 0.22);
        assert!((out[2].y - 0.40 * 1.1).abs() < 1e-4);
    }

    #[test]
    fn quantized_sparse_deformation_round_trips_within_i16_tolerance() {
        let base_verts = vec![
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.1, 1.2, 0.05),
            Vec3::new(-0.1, 1.2, -0.05),
        ];
        let mut solver =
            PersonaBodySolver::from_base_mesh(base_verts.clone(), BodyMeasurements::default());

        let dense = vec![
            Vec3::ZERO,
            Vec3::new(0.04, -0.02, 0.03),
            Vec3::new(-0.01, 0.05, 0.0),
        ];
        let basis = PersonaBodySolver::quantize_dense_basis(&dense, 1e-5);
        assert_eq!(basis.deltas.len(), 2);
        let scale = basis.scale;
        solver.add_quantized_shape_basis(basis.scale, basis.deltas);

        let params = PersonaBodyParams {
            shape_weights: vec![1.0],
            ..Default::default()
        };

        let mut out = vec![Vec3::ZERO; 3];
        solver.solve_neutral_vertices(&params, &mut out);

        for i in 0..3 {
            let expected = base_verts[i] + dense[i];
            assert!(
                (out[i] - expected).length() <= scale * 2.0 + 1e-5,
                "vertex {i} mismatch: got {:?}, expected {:?}",
                out[i],
                expected
            );
        }
    }

    #[test]
    fn shoulder_balance_delta_is_antisymmetric() {
        let solver = PersonaBodySolver::from_base_mesh(Vec::new(), BodyMeasurements::default());
        let right = Vec3::new(0.22, 1.42, 0.0);
        let left = Vec3::new(-0.22, 1.42, 0.0);

        let dr = solver.compute_shoulder_balance_delta(right, 0.8);
        let dl = solver.compute_shoulder_balance_delta(left, 0.8);

        assert!(dr.y < 0.0);
        assert!(dl.y > 0.0);
        assert!((dr.y + dl.y).abs() < 1e-6);
        assert_eq!(
            solver.compute_shoulder_balance_delta(right, 0.0),
            Vec3::ZERO
        );
    }

    #[test]
    fn body_presets_have_calibrated_targets_and_strict_ordering() {
        let expected = [
            (PersonaBodyPreset::FemalePetiteSlender, 158.0, 48.0),
            (PersonaBodyPreset::FemaleAthleticToned, 170.0, 61.0),
            (PersonaBodyPreset::FemaleCurvyHeavy, 174.0, 86.0),
            (PersonaBodyPreset::MaleLeanSlender, 176.0, 64.0),
            (PersonaBodyPreset::MaleAthleticMuscular, 185.0, 90.0),
            (PersonaBodyPreset::MaleBroadHeavy, 190.0, 112.0),
        ];
        assert_eq!(expected.len(), PersonaBodyPreset::ALL.len());

        let mut keys = Vec::new();
        for (preset, target_h, target_w) in expected {
            let m = preset.measurements();
            let p = preset.phenotype();
            assert!((m.height_cm - target_h).abs() < 1e-5);
            assert!((preset.weight_kg() - target_w).abs() < 1e-5);
            assert!(m.height_cm.is_finite() && m.chest_cm.is_finite());
            assert!(m.waist_cm.is_finite() && m.hips_cm.is_finite());
            assert!(m.inseam_cm.is_finite() && m.shoulder_width_cm.is_finite());
            assert!(m.arm_length_cm.is_finite());
            assert_eq!(
                p,
                p.clamped(),
                "preset {:?} phenotype must be within bounds",
                preset
            );
            keys.push(preset.body_params().identity_key());
        }

        // All six presets must yield distinct identity keys.
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), 6);

        let f_slender = PersonaBodyPreset::FemalePetiteSlender.measurements();
        let f_ath = PersonaBodyPreset::FemaleAthleticToned.measurements();
        let f_heavy = PersonaBodyPreset::FemaleCurvyHeavy.measurements();
        assert!(f_slender.chest_cm < f_ath.chest_cm && f_ath.chest_cm < f_heavy.chest_cm);
        assert!(f_slender.waist_cm < f_ath.waist_cm && f_ath.waist_cm < f_heavy.waist_cm);
        assert!(f_slender.hips_cm < f_ath.hips_cm && f_ath.hips_cm < f_heavy.hips_cm);
        assert!(
            f_slender.shoulder_width_cm < f_ath.shoulder_width_cm
                && f_ath.shoulder_width_cm < f_heavy.shoulder_width_cm
        );

        let m_slender = PersonaBodyPreset::MaleLeanSlender.measurements();
        let m_ath = PersonaBodyPreset::MaleAthleticMuscular.measurements();
        let m_heavy = PersonaBodyPreset::MaleBroadHeavy.measurements();
        assert!(m_slender.chest_cm < m_ath.chest_cm && m_ath.chest_cm < m_heavy.chest_cm);
        assert!(m_slender.waist_cm < m_ath.waist_cm && m_ath.waist_cm < m_heavy.waist_cm);
        assert!(m_slender.hips_cm < m_ath.hips_cm && m_ath.hips_cm < m_heavy.hips_cm);
        assert!(
            m_slender.shoulder_width_cm < m_ath.shoulder_width_cm
                && m_ath.shoulder_width_cm < m_heavy.shoulder_width_cm
        );

        // Athletic muscular male exhibits strongest V-taper shoulder-to-hip ratio.
        let p_m_ath = PersonaBodyPreset::MaleAthleticMuscular.phenotype();
        assert!(
            p_m_ath.shoulder_to_hip_ratio
                > PersonaBodyPreset::MaleLeanSlender
                    .phenotype()
                    .shoulder_to_hip_ratio
        );
        assert!(
            p_m_ath.shoulder_to_hip_ratio
                > PersonaBodyPreset::MaleBroadHeavy
                    .phenotype()
                    .shoulder_to_hip_ratio
        );
        assert!(p_m_ath.muscle_mass > PersonaBodyPreset::MaleLeanSlender.phenotype().muscle_mass);
    }
}
