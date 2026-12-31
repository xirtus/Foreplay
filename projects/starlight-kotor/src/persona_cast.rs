// SPDX-License-Identifier: MPL-2.0
//! Live `foreplay-persona` Genny human mesh synthesis, `foreplay-polyamour` procedural
//! buddy bots (`Chime-01`, `STATIC-9`, `Aegis-11`), ARKit-52 facial blendshape deformation,
//! and fast binary `.fpcache` (`FPCACHE1`) asset cooking & loading.

use std::f32::consts::{PI, TAU};
use std::fs;
use std::path::Path;

use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_assets::{GlbPrimitiveMode, load_glb_or_gltf_bytes};
use foreplay_persona::body_mhr::{
    BodyMeasurements, BodyRegion, ExtremityProfile, PersonaBodyParams, PersonaBodyPreset,
    PersonaBodySolver,
};
use foreplay_persona::hair_groom::{HairOpticsSheen, HairStrand};
use foreplay_persona::skin_optics::{SkinComplexionParams, pack_skin_optics_vertices};
use foreplay_polyamour::{
    PolyMesh, primitive_cone, primitive_cube, primitive_cylinder, primitive_ico_sphere,
    primitive_torus,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Binary `.fpcache` v1 wire magic (`FPCACHE1`).
pub const FPCACHE_MAGIC: [u8; 8] = *b"FPCACHE1";

/// Maximum cooked albedo texture edge in pixels (downsamples 4K Meshy PNGs to crisp 1024×1024 RGBA8).
pub const FPCACHE_MAX_TEXTURE_DIM: u32 = 1024;

/// Canonical public IDs for all 10 Genny human leads in **The Vibe (Project Starlight)**.
pub const HUMAN_LEAD_IDS: [&str; 10] = [
    "jem", "jennifer", "cassidy", "nadia", "tessa", "vesper", "maren", "lyra", "rio", "vane",
];

/// Pure-Rust watertight/indexed 3D character mesh shared between `persona_cast`,
/// `renderer_pbr`, `starlight-play`, and `examples/render_showcase.rs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesizedCharacterMesh {
    pub character_id: String,
    pub display_name: String,
    pub height_m: f32,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub roughness_metallic: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Per-vertex ARKit-52 `jawOpen` morph delta (meters) for live lip-sync deformation.
    pub jaw_open_deltas: Vec<[f32; 3]>,
    /// Per-vertex ARKit-52 `mouthSmile` morph delta (meters).
    pub smile_deltas: Vec<[f32; 3]>,
    /// Total hair strands/cards synthesized for this character.
    pub hair_strand_count: usize,
    /// Anthropometric identity hash from `foreplay_persona::PersonaBodySolver`.
    pub persona_identity_hash: u64,
}

impl SynthesizedCharacterMesh {
    /// Evaluates deformed vertex positions with live ARKit-52 `jaw_open` and `smile` weights (`0.0..=1.0`).
    #[must_use]
    pub fn evaluate_facial_pose(&self, jaw_open: f32, smile: f32) -> Vec<[f32; 3]> {
        let jaw = jaw_open.clamp(0.0, 1.0);
        let sm = smile.clamp(0.0, 1.0);
        self.positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let jd = self.jaw_open_deltas.get(i).copied().unwrap_or([0.0; 3]);
                let sd = self.smile_deltas.get(i).copied().unwrap_or([0.0; 3]);
                [
                    p[0] + jd[0] * jaw + sd[0] * sm,
                    p[1] + jd[1] * jaw + sd[1] * sm,
                    p[2] + jd[2] * jaw + sd[2] * sm,
                ]
            })
            .collect()
    }

    /// Total indexed triangles in this character mesh.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Maximum vertex displacement magnitude (meters) produced by `jaw_open = 1.0`.
    #[must_use]
    pub fn max_jaw_open_displacement_m(&self) -> f32 {
        self.jaw_open_deltas
            .iter()
            .map(|d| Vec3::from_array(*d).length())
            .fold(0.0_f32, f32::max)
    }

    /// Maximum vertex displacement magnitude (meters) produced by `smile = 1.0`.
    #[must_use]
    pub fn max_smile_displacement_m(&self) -> f32 {
        self.smile_deltas
            .iter()
            .map(|d| Vec3::from_array(*d).length())
            .fold(0.0_f32, f32::max)
    }

    /// Validates vertex attribute alignment, index bounds, and finite geometry.
    pub fn validate_integrity(&self) -> Result<(), String> {
        let n = self.positions.len();
        if n == 0 || self.indices.is_empty() || self.indices.len() % 3 != 0 {
            return Err(format!(
                "mesh `{}` has empty or non-triangle geometry (verts={n}, indices={})",
                self.character_id,
                self.indices.len()
            ));
        }
        if self.normals.len() != n
            || self.colors.len() != n
            || self.roughness_metallic.len() != n
            || self.jaw_open_deltas.len() != n
            || self.smile_deltas.len() != n
        {
            return Err(format!(
                "mesh `{}` vertex attribute buffer length mismatch (positions={n})",
                self.character_id
            ));
        }
        for (i, p) in self.positions.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(format!("non-finite position at vertex {i}"));
            }
            let norm = Vec3::from_array(self.normals[i]);
            if !norm.is_finite() || norm.length_squared() < 0.25 {
                return Err(format!("degenerate normal at vertex {i}: {:?}", self.normals[i]));
            }
        }
        for (i, &idx) in self.indices.iter().enumerate() {
            if (idx as usize) >= n {
                return Err(format!("index[{i}] = {idx} out of bounds ({n})"));
            }
        }
        Ok(())
    }
}

// ============================================================================
// 1. Human Lead Specs (All 10 Genny Persona Leads)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HairStyleKind {
    StarlightFlowingWaves,
    StudioBob,
    SynthLayeredWaves,
    CobaltAsymCut,
    VoluminousCurls,
    NeonSpikes,
    ChromeRockShag,
    CyanAsymBob,
    CosmonautCrop,
    OrbitalSweep,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutfitStyleKind {
    StarlightSkirtAndJacket,
    StudioBlazerAndSlacks,
    KeytarJacketAndSkirt,
    FlightVestAndCargos,
    TunerLongCoat,
    OverlordSpikedTrench,
    RockerLeathers,
    SynthParkaAndSkirt,
    CosmonautFlightsuit,
    OrbitalInfiltratorRig,
}

#[derive(Clone, Copy, Debug)]
struct HumanLeadSpec {
    id: &'static str,
    roster_alias: &'static str,
    display_name: &'static str,
    preset: PersonaBodyPreset,
    height_cm: f32,
    chest_cm: f32,
    waist_cm: f32,
    hips_cm: f32,
    inseam_cm: f32,
    shoulder_width_cm: f32,
    arm_length_cm: f32,
    athletic_weight: f32,
    sculpt_weight: f32,
    skin_melanin: f32,
    skin_flush: f32,
    skin_base_rgb: [f32; 3],
    eye_iris_rgb: [f32; 3],
    lip_rgb: [f32; 3],
    hair_style: HairStyleKind,
    hair_root_rgb: [f32; 3],
    hair_tip_rgb: [f32; 3],
    hair_melanin: f32,
    hair_strand_target: usize,
    outfit_style: OutfitStyleKind,
    jacket_rgb: [f32; 3],
    accent_rgb: [f32; 3],
    bottom_rgb: [f32; 3],
    boot_rgb: [f32; 3],
    has_star_earrings: bool,
}

const HUMAN_LEAD_SPECS: [HumanLeadSpec; 10] = [
    HumanLeadSpec {
        id: "jem",
        roster_alias: "jem",
        display_name: "Star Light",
        preset: PersonaBodyPreset::FemaleAthleticToned,
        height_cm: 172.0,
        chest_cm: 90.0,
        waist_cm: 65.0,
        hips_cm: 95.0,
        inseam_cm: 81.5,
        shoulder_width_cm: 40.5,
        arm_length_cm: 59.5,
        athletic_weight: 0.45,
        sculpt_weight: 0.35,
        skin_melanin: 0.22,
        skin_flush: 0.36,
        skin_base_rgb: [0.91, 0.74, 0.65],
        eye_iris_rgb: [0.22, 0.62, 0.92],
        lip_rgb: [0.88, 0.28, 0.52],
        hair_style: HairStyleKind::StarlightFlowingWaves,
        hair_root_rgb: [0.86, 0.22, 0.56],
        hair_tip_rgb: [0.99, 0.56, 0.84],
        hair_melanin: 0.14,
        hair_strand_target: 168,
        outfit_style: OutfitStyleKind::StarlightSkirtAndJacket,
        jacket_rgb: [0.92, 0.24, 0.60],
        accent_rgb: [0.92, 0.94, 0.99],
        bottom_rgb: [0.84, 0.18, 0.52],
        boot_rgb: [0.94, 0.93, 0.97],
        has_star_earrings: true,
    },
    HumanLeadSpec {
        id: "jennifer",
        roster_alias: "jerrica",
        display_name: "Jennifer",
        preset: PersonaBodyPreset::FemaleAthleticToned,
        height_cm: 170.0,
        chest_cm: 89.0,
        waist_cm: 66.0,
        hips_cm: 94.0,
        inseam_cm: 80.5,
        shoulder_width_cm: 40.0,
        arm_length_cm: 59.0,
        athletic_weight: 0.38,
        sculpt_weight: 0.25,
        skin_melanin: 0.22,
        skin_flush: 0.32,
        skin_base_rgb: [0.90, 0.74, 0.64],
        eye_iris_rgb: [0.22, 0.58, 0.86],
        lip_rgb: [0.76, 0.36, 0.42],
        hair_style: HairStyleKind::StudioBob,
        hair_root_rgb: [0.72, 0.54, 0.28],
        hair_tip_rgb: [0.92, 0.78, 0.48],
        hair_melanin: 0.28,
        hair_strand_target: 144,
        outfit_style: OutfitStyleKind::StudioBlazerAndSlacks,
        jacket_rgb: [0.16, 0.22, 0.36],
        accent_rgb: [0.94, 0.76, 0.40],
        bottom_rgb: [0.12, 0.16, 0.24],
        boot_rgb: [0.18, 0.16, 0.20],
        has_star_earrings: true,
    },
    HumanLeadSpec {
        id: "cassidy",
        roster_alias: "kimber",
        display_name: "Cassidy",
        preset: PersonaBodyPreset::FemalePetiteSlender,
        height_cm: 168.0,
        chest_cm: 85.0,
        waist_cm: 63.0,
        hips_cm: 91.0,
        inseam_cm: 78.5,
        shoulder_width_cm: 38.5,
        arm_length_cm: 57.5,
        athletic_weight: 0.32,
        sculpt_weight: 0.28,
        skin_melanin: 0.18,
        skin_flush: 0.38,
        skin_base_rgb: [0.93, 0.76, 0.67],
        eye_iris_rgb: [0.26, 0.68, 0.52],
        lip_rgb: [0.85, 0.34, 0.40],
        hair_style: HairStyleKind::SynthLayeredWaves,
        hair_root_rgb: [0.78, 0.22, 0.14],
        hair_tip_rgb: [0.96, 0.44, 0.22],
        hair_melanin: 0.26,
        hair_strand_target: 152,
        outfit_style: OutfitStyleKind::KeytarJacketAndSkirt,
        jacket_rgb: [0.88, 0.32, 0.26],
        accent_rgb: [0.96, 0.84, 0.32],
        bottom_rgb: [0.18, 0.14, 0.26],
        boot_rgb: [0.24, 0.18, 0.32],
        has_star_earrings: false,
    },
    HumanLeadSpec {
        id: "nadia",
        roster_alias: "aja",
        display_name: "Nadia",
        preset: PersonaBodyPreset::FemaleAthleticToned,
        height_cm: 173.0,
        chest_cm: 91.0,
        waist_cm: 68.0,
        hips_cm: 95.0,
        inseam_cm: 82.0,
        shoulder_width_cm: 42.0,
        arm_length_cm: 60.5,
        athletic_weight: 0.62,
        sculpt_weight: 0.30,
        skin_melanin: 0.34,
        skin_flush: 0.28,
        skin_base_rgb: [0.84, 0.67, 0.55],
        eye_iris_rgb: [0.20, 0.24, 0.32],
        lip_rgb: [0.74, 0.32, 0.38],
        hair_style: HairStyleKind::CobaltAsymCut,
        hair_root_rgb: [0.08, 0.18, 0.48],
        hair_tip_rgb: [0.18, 0.52, 0.96],
        hair_melanin: 0.36,
        hair_strand_target: 140,
        outfit_style: OutfitStyleKind::FlightVestAndCargos,
        jacket_rgb: [0.12, 0.34, 0.72],
        accent_rgb: [0.84, 0.90, 0.96],
        bottom_rgb: [0.16, 0.20, 0.28],
        boot_rgb: [0.14, 0.16, 0.20],
        has_star_earrings: false,
    },
    HumanLeadSpec {
        id: "tessa",
        roster_alias: "shana",
        display_name: "Tessa",
        preset: PersonaBodyPreset::FemaleCurvyHeavy,
        height_cm: 169.0,
        chest_cm: 96.0,
        waist_cm: 72.0,
        hips_cm: 102.0,
        inseam_cm: 79.0,
        shoulder_width_cm: 41.0,
        arm_length_cm: 58.5,
        athletic_weight: 0.48,
        sculpt_weight: 0.40,
        skin_melanin: 0.72,
        skin_flush: 0.22,
        skin_base_rgb: [0.46, 0.30, 0.22],
        eye_iris_rgb: [0.28, 0.20, 0.14],
        lip_rgb: [0.58, 0.24, 0.36],
        hair_style: HairStyleKind::VoluminousCurls,
        hair_root_rgb: [0.22, 0.10, 0.34],
        hair_tip_rgb: [0.58, 0.26, 0.84],
        hair_melanin: 0.52,
        hair_strand_target: 160,
        outfit_style: OutfitStyleKind::TunerLongCoat,
        jacket_rgb: [0.46, 0.18, 0.68],
        accent_rgb: [0.92, 0.78, 0.36],
        bottom_rgb: [0.20, 0.12, 0.30],
        boot_rgb: [0.26, 0.16, 0.34],
        has_star_earrings: false,
    },
    HumanLeadSpec {
        id: "vesper",
        roster_alias: "pizzazz",
        display_name: "Vesper",
        preset: PersonaBodyPreset::FemaleAthleticToned,
        height_cm: 174.0,
        chest_cm: 91.0,
        waist_cm: 66.0,
        hips_cm: 96.0,
        inseam_cm: 83.0,
        shoulder_width_cm: 42.5,
        arm_length_cm: 61.0,
        athletic_weight: 0.58,
        sculpt_weight: 0.45,
        skin_melanin: 0.20,
        skin_flush: 0.30,
        skin_base_rgb: [0.90, 0.76, 0.68],
        eye_iris_rgb: [0.28, 0.82, 0.36],
        lip_rgb: [0.78, 0.14, 0.24],
        hair_style: HairStyleKind::NeonSpikes,
        hair_root_rgb: [0.16, 0.64, 0.18],
        hair_tip_rgb: [0.68, 0.98, 0.24],
        hair_melanin: 0.16,
        hair_strand_target: 152,
        outfit_style: OutfitStyleKind::OverlordSpikedTrench,
        jacket_rgb: [0.14, 0.12, 0.16],
        accent_rgb: [0.76, 0.96, 0.22],
        bottom_rgb: [0.24, 0.08, 0.14],
        boot_rgb: [0.10, 0.10, 0.12],
        has_star_earrings: false,
    },
    HumanLeadSpec {
        id: "maren",
        roster_alias: "roxy",
        display_name: "Maren",
        preset: PersonaBodyPreset::FemaleAthleticToned,
        height_cm: 171.0,
        chest_cm: 88.0,
        waist_cm: 66.0,
        hips_cm: 93.0,
        inseam_cm: 81.0,
        shoulder_width_cm: 41.0,
        arm_length_cm: 60.0,
        athletic_weight: 0.55,
        sculpt_weight: 0.32,
        skin_melanin: 0.24,
        skin_flush: 0.30,
        skin_base_rgb: [0.89, 0.73, 0.64],
        eye_iris_rgb: [0.46, 0.52, 0.58],
        lip_rgb: [0.72, 0.20, 0.28],
        hair_style: HairStyleKind::ChromeRockShag,
        hair_root_rgb: [0.64, 0.66, 0.72],
        hair_tip_rgb: [0.94, 0.95, 0.98],
        hair_melanin: 0.08,
        hair_strand_target: 148,
        outfit_style: OutfitStyleKind::RockerLeathers,
        jacket_rgb: [0.18, 0.16, 0.20],
        accent_rgb: [0.88, 0.18, 0.26],
        bottom_rgb: [0.14, 0.14, 0.18],
        boot_rgb: [0.16, 0.14, 0.18],
        has_star_earrings: false,
    },
    HumanLeadSpec {
        id: "lyra",
        roster_alias: "stormer",
        display_name: "Lyra",
        preset: PersonaBodyPreset::FemaleAthleticToned,
        height_cm: 169.0,
        chest_cm: 90.0,
        waist_cm: 68.0,
        hips_cm: 96.0,
        inseam_cm: 79.5,
        shoulder_width_cm: 40.0,
        arm_length_cm: 58.5,
        athletic_weight: 0.35,
        sculpt_weight: 0.30,
        skin_melanin: 0.20,
        skin_flush: 0.34,
        skin_base_rgb: [0.92, 0.76, 0.68],
        eye_iris_rgb: [0.22, 0.78, 0.88],
        lip_rgb: [0.74, 0.36, 0.56],
        hair_style: HairStyleKind::CyanAsymBob,
        hair_root_rgb: [0.12, 0.42, 0.68],
        hair_tip_rgb: [0.28, 0.90, 0.98],
        hair_melanin: 0.15,
        hair_strand_target: 144,
        outfit_style: OutfitStyleKind::SynthParkaAndSkirt,
        jacket_rgb: [0.16, 0.24, 0.42],
        accent_rgb: [0.26, 0.90, 0.96],
        bottom_rgb: [0.20, 0.16, 0.32],
        boot_rgb: [0.16, 0.20, 0.30],
        has_star_earrings: false,
    },
    HumanLeadSpec {
        id: "rio",
        roster_alias: "rio",
        display_name: "Rio",
        preset: PersonaBodyPreset::MaleAthleticMuscular,
        height_cm: 182.0,
        chest_cm: 108.0,
        waist_cm: 82.0,
        hips_cm: 98.0,
        inseam_cm: 85.0,
        shoulder_width_cm: 49.0,
        arm_length_cm: 64.5,
        athletic_weight: 0.74,
        sculpt_weight: 0.36,
        skin_melanin: 0.38,
        skin_flush: 0.28,
        skin_base_rgb: [0.80, 0.62, 0.50],
        eye_iris_rgb: [0.34, 0.24, 0.18],
        lip_rgb: [0.66, 0.40, 0.36],
        hair_style: HairStyleKind::CosmonautCrop,
        hair_root_rgb: [0.16, 0.12, 0.10],
        hair_tip_rgb: [0.28, 0.20, 0.16],
        hair_melanin: 0.78,
        hair_strand_target: 132,
        outfit_style: OutfitStyleKind::CosmonautFlightsuit,
        jacket_rgb: [0.88, 0.90, 0.94],
        accent_rgb: [0.92, 0.74, 0.28],
        bottom_rgb: [0.20, 0.24, 0.34],
        boot_rgb: [0.18, 0.20, 0.26],
        has_star_earrings: false,
    },
    HumanLeadSpec {
        id: "vane",
        roster_alias: "andro",
        display_name: "Vane",
        preset: PersonaBodyPreset::MaleLeanSlender,
        height_cm: 179.0,
        chest_cm: 98.0,
        waist_cm: 76.0,
        hips_cm: 93.0,
        inseam_cm: 83.5,
        shoulder_width_cm: 45.5,
        arm_length_cm: 63.0,
        athletic_weight: 0.60,
        sculpt_weight: 0.30,
        skin_melanin: 0.30,
        skin_flush: 0.26,
        skin_base_rgb: [0.84, 0.68, 0.58],
        eye_iris_rgb: [0.32, 0.58, 0.64],
        lip_rgb: [0.68, 0.44, 0.40],
        hair_style: HairStyleKind::OrbitalSweep,
        hair_root_rgb: [0.12, 0.14, 0.20],
        hair_tip_rgb: [0.34, 0.42, 0.56],
        hair_melanin: 0.70,
        hair_strand_target: 136,
        outfit_style: OutfitStyleKind::OrbitalInfiltratorRig,
        jacket_rgb: [0.14, 0.16, 0.22],
        accent_rgb: [0.36, 0.82, 0.96],
        bottom_rgb: [0.10, 0.12, 0.16],
        boot_rgb: [0.12, 0.12, 0.15],
        has_star_earrings: false,
    },
];

fn find_human_spec(id: &str) -> Option<&'static HumanLeadSpec> {
    let key = id.to_ascii_lowercase();
    HUMAN_LEAD_SPECS
        .iter()
        .find(|s| s.id == key || s.roster_alias == key)
}

fn build_body_params(spec: &HumanLeadSpec) -> PersonaBodyParams {
    let mut params = spec.preset.body_params();
    params.measurements = BodyMeasurements {
        height_cm: spec.height_cm,
        chest_cm: spec.chest_cm,
        waist_cm: spec.waist_cm,
        hips_cm: spec.hips_cm,
        inseam_cm: spec.inseam_cm,
        shoulder_width_cm: spec.shoulder_width_cm,
        arm_length_cm: spec.arm_length_cm,
    };
    params.extremities = ExtremityProfile {
        hand_scale: (0.94 + 0.06 * (spec.height_cm / 175.0)).clamp(0.85, 1.12),
        finger_taper: if spec.preset == PersonaBodyPreset::MaleAthleticMuscular {
            -0.15
        } else {
            0.35
        },
        nail_length: if spec.has_star_earrings { 0.45 } else { 0.20 },
        foot_arch: 0.55,
        toe_spread: 0.05,
    };
    params.shape_weights = vec![spec.athletic_weight, spec.sculpt_weight];
    params
}

// ============================================================================
// 2. Smooth Anatomical Human Builder + PersonaBodySolver + HairGroom + ARKit-52
// ============================================================================

struct MeshAccum {
    positions: Vec<Vec3>,
    colors: Vec<[f32; 4]>,
    roughness_metallic: Vec<[f32; 2]>,
    indices: Vec<u32>,
    jaw_deltas: Vec<[f32; 3]>,
    smile_deltas: Vec<[f32; 3]>,
    regions: Vec<BodyRegion>,
}

impl MeshAccum {
    fn new() -> Self {
        Self {
            positions: Vec::with_capacity(4096),
            colors: Vec::with_capacity(4096),
            roughness_metallic: Vec::with_capacity(4096),
            indices: Vec::with_capacity(12288),
            jaw_deltas: Vec::with_capacity(4096),
            smile_deltas: Vec::with_capacity(4096),
            regions: Vec::with_capacity(4096),
        }
    }

    fn push_vertex(
        &mut self,
        pos: Vec3,
        color: [f32; 4],
        rm: [f32; 2],
        region: BodyRegion,
        jaw_delta: [f32; 3],
        smile_delta: [f32; 3],
    ) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(pos);
        self.colors.push(color);
        self.roughness_metallic.push(rm);
        self.regions.push(region);
        self.jaw_deltas.push(jaw_delta);
        self.smile_deltas.push(smile_delta);
        idx
    }

    fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.push_tri(a, b, c);
        self.push_tri(a, c, d);
    }

    /// Appends a smooth lofted tube across `rings` where each ring has `segs` points,
    /// automatically orienting side quads and optional end caps to strictly **outward CCW**
    /// winding regardless of whether rings progress along `+Y`, `-Y`, or any 3D curve.
    fn push_loft_rings(
        &mut self,
        rings: &[Vec<(Vec3, [f32; 4], [f32; 2], BodyRegion, [f32; 3], [f32; 3])>],
        cap_bottom: bool,
        cap_top: bool,
    ) {
        if rings.len() < 2 {
            return;
        }
        let segs = rings[0].len();
        if segs < 3 {
            return;
        }
        let mut ring_starts = Vec::with_capacity(rings.len());
        let mut ring_centers = Vec::with_capacity(rings.len());
        for ring in rings {
            let start = self.positions.len() as u32;
            ring_starts.push(start);
            let center: Vec3 = ring.iter().map(|v| v.0).sum::<Vec3>() / (segs as f32);
            ring_centers.push(center);
            for &(p, c, rm, reg, jd, sd) in ring {
                self.push_vertex(p, c, rm, reg, jd, sd);
            }
        }

        // Measure the signed radial dot product of the default quad winding across all rings.
        // If negative, rings progress in the opposite handedness direction, so flip to outward CCW.
        let mut signed_outward = 0.0_f32;
        for r in 0..(rings.len() - 1) {
            let c0 = ring_centers[r];
            let c1 = ring_centers[r + 1];
            for k in 0..segs {
                let kn = (k + 1) % segs;
                let p00 = rings[r][k].0;
                let p01 = rings[r][kn].0;
                let p10 = rings[r + 1][k].0;
                let p11 = rings[r + 1][kn].0;
                let radial = ((p00 - c0) + (p01 - c0) + (p10 - c1) + (p11 - c1)) * 0.25;
                let n_default = (p01 - p00).cross(p11 - p00);
                signed_outward += n_default.dot(radial);
            }
        }
        let flip_winding = signed_outward < 0.0;

        for r in 0..(rings.len() - 1) {
            let s0 = ring_starts[r];
            let s1 = ring_starts[r + 1];
            for k in 0..segs {
                let kn = (k + 1) % segs;
                if flip_winding {
                    self.push_quad(
                        s0 + k as u32,
                        s1 + k as u32,
                        s1 + kn as u32,
                        s0 + kn as u32,
                    );
                } else {
                    self.push_quad(
                        s0 + k as u32,
                        s0 + kn as u32,
                        s1 + kn as u32,
                        s1 + k as u32,
                    );
                }
            }
        }
        if cap_bottom {
            let first = &rings[0];
            let center = ring_centers[0];
            let cap_outward = ring_centers[0] - ring_centers[1];
            let (_, c, rm, reg, jd, sd) = first[0];
            let c_idx = self.push_vertex(center, c, rm, reg, jd, sd);
            let s0 = ring_starts[0];
            let mut cap_dot = 0.0_f32;
            for k in 0..segs {
                let kn = (k + 1) % segs;
                let n = (first[kn].0 - center).cross(first[k].0 - center);
                cap_dot += n.dot(cap_outward);
            }
            let flip_cap = cap_dot < 0.0;
            for k in 0..segs {
                let kn = (k + 1) % segs;
                if flip_cap {
                    self.push_tri(c_idx, s0 + k as u32, s0 + kn as u32);
                } else {
                    self.push_tri(c_idx, s0 + kn as u32, s0 + k as u32);
                }
            }
        }
        if cap_top {
            let last_idx = rings.len() - 1;
            let last = &rings[last_idx];
            let center = ring_centers[last_idx];
            let cap_outward = ring_centers[last_idx] - ring_centers[last_idx - 1];
            let (_, c, rm, reg, jd, sd) = last[0];
            let c_idx = self.push_vertex(center, c, rm, reg, jd, sd);
            let sn = ring_starts[last_idx];
            let mut cap_dot = 0.0_f32;
            for k in 0..segs {
                let kn = (k + 1) % segs;
                let n = (last[k].0 - center).cross(last[kn].0 - center);
                cap_dot += n.dot(cap_outward);
            }
            let flip_cap = cap_dot < 0.0;
            for k in 0..segs {
                let kn = (k + 1) % segs;
                if flip_cap {
                    self.push_tri(c_idx, sn + kn as u32, sn + k as u32);
                } else {
                    self.push_tri(c_idx, sn + k as u32, sn + kn as u32);
                }
            }
        }
    }

    /// Appends a smooth outward-CCW tapered tube swept along an arbitrary 3D centerline curve
    /// (used for sculpted lips, eyelashes, eyebrows, nose bridge, fingers, thumbs, and bangs).
    #[allow(clippy::type_complexity)]
    fn push_curved_tube(
        &mut self,
        stations: &[(Vec3, f32, f32, [f32; 4], [f32; 2], [f32; 3], [f32; 3])],
        segs: usize,
        ref_up: Vec3,
        region: BodyRegion,
        cap_start: bool,
        cap_end: bool,
    ) {
        if stations.len() < 2 || segs < 3 {
            return;
        }
        let mut rings = Vec::with_capacity(stations.len());
        for (i, &(center, r_u, r_v, col, rm, jd, sd)) in stations.iter().enumerate() {
            let tang = if i == 0 {
                (stations[1].0 - center).normalize_or(Vec3::X)
            } else if i + 1 == stations.len() {
                (center - stations[i - 1].0).normalize_or(Vec3::X)
            } else {
                (stations[i + 1].0 - stations[i - 1].0).normalize_or(Vec3::X)
            };
            let up = if tang.dot(ref_up).abs() > 0.94 {
                if tang.x.abs() < 0.8 { Vec3::X } else { Vec3::Z }
            } else {
                ref_up
            };
            let binorm = tang.cross(up).normalize_or(Vec3::Z);
            let ortho_u = binorm.cross(tang).normalize_or(Vec3::Y);

            let mut ring = Vec::with_capacity(segs);
            for k in 0..segs {
                let th = TAU * (k as f32 / segs as f32);
                let p = center + ortho_u * (r_u * th.cos()) + binorm * (r_v * th.sin());
                ring.push((p, col, rm, region, jd, sd));
            }
            rings.push(ring);
        }
        self.push_loft_rings(&rings, cap_start, cap_end);
    }

    /// Appends a smooth outward-CCW convex half-cylinder arch swept along a 3D spine, oriented
    /// strictly toward `out_dir` with zero buried back-side faces (ideal for sculpted lips,
    /// eyebrows, upper lash lines, nose bridge, teeth, and swept forehead bangs).
    #[allow(clippy::type_complexity)]
    fn push_curved_arch(
        &mut self,
        stations: &[(Vec3, f32, f32, [f32; 4], [f32; 2], [f32; 3], [f32; 3])],
        arch_steps: usize,
        out_dir: Vec3,
        region: BodyRegion,
    ) {
        if stations.len() < 2 || arch_steps < 2 {
            return;
        }
        let cols = arch_steps + 1;
        let mut grid_pos: Vec<Vec<Vec3>> = Vec::with_capacity(stations.len());
        let mut grid_idx: Vec<Vec<u32>> = Vec::with_capacity(stations.len());
        let out_n = out_dir.normalize_or(Vec3::Z);

        for (i, &(center, r_lat, r_out, col, rm, jd, sd)) in stations.iter().enumerate() {
            let tang = if i == 0 {
                (stations[1].0 - center).normalize_or(Vec3::X)
            } else if i + 1 == stations.len() {
                (center - stations[i - 1].0).normalize_or(Vec3::X)
            } else {
                (stations[i + 1].0 - stations[i - 1].0).normalize_or(Vec3::X)
            };
            let local_out = (out_n - tang * out_n.dot(tang)).normalize_or(out_n);
            let local_lat = tang.cross(local_out).normalize_or(Vec3::Y);

            let mut row_pos = Vec::with_capacity(cols);
            let mut row_idx = Vec::with_capacity(cols);
            for c in 0..cols {
                let u = (c as f32 / arch_steps as f32) * 2.0 - 1.0; // -1..1
                let ang = u * (PI * 0.48);
                let p = center + local_lat * (r_lat * ang.sin()) + local_out * (r_out * ang.cos());
                row_pos.push(p);
                row_idx.push(self.push_vertex(p, col, rm, region, jd, sd));
            }
            grid_pos.push(row_pos);
            grid_idx.push(row_idx);
        }

        // Self-orient winding strictly outward toward `out_n`
        let mut signed_out = 0.0_f32;
        for r in 0..(stations.len() - 1) {
            for c in 0..arch_steps {
                let p00 = grid_pos[r][c];
                let p01 = grid_pos[r][c + 1];
                let p11 = grid_pos[r + 1][c + 1];
                signed_out += (p01 - p00).cross(p11 - p00).dot(out_n);
            }
        }
        let flip = signed_out < 0.0;
        for r in 0..(stations.len() - 1) {
            for c in 0..arch_steps {
                let a = grid_idx[r][c];
                let b = grid_idx[r][c + 1];
                let d = grid_idx[r + 1][c + 1];
                let e = grid_idx[r + 1][c];
                if flip {
                    self.push_quad(a, e, d, b);
                } else {
                    self.push_quad(a, b, d, e);
                }
            }
        }
    }

    /// Appends a smooth outward-CCW convex front hemisphere dome facing local `+Z` (transformed by
    /// `rot` around `center`) with zero invisible back-hemisphere triangles buried inside the skull.
    #[allow(clippy::too_many_arguments)]
    fn push_front_dome(
        &mut self,
        center: Vec3,
        radii: Vec3,
        rot: Quat,
        rings: usize,
        segs: usize,
        color: [f32; 4],
        rm: [f32; 2],
        region: BodyRegion,
    ) {
        if rings < 1 || segs < 3 {
            return;
        }
        let apex = center + rot * Vec3::new(0.0, 0.0, radii.z);
        let apex_idx = self.push_vertex(apex, color, rm, region, [0.0; 3], [0.0; 3]);

        let mut ring_starts = Vec::with_capacity(rings);
        for r in 1..=rings {
            let phi = (r as f32 / rings as f32) * (PI * 0.48);
            let sp = phi.sin();
            let cp = phi.cos();
            let start = self.positions.len() as u32;
            ring_starts.push(start);
            for k in 0..segs {
                let th = TAU * (k as f32 / segs as f32);
                let local = Vec3::new(radii.x * sp * th.cos(), radii.y * sp * th.sin(), radii.z * cp);
                let wp = center + rot * local;
                self.push_vertex(wp, color, rm, region, [0.0; 3], [0.0; 3]);
            }
        }
        // Apex fan: outward +Z CCW
        let r0 = ring_starts[0];
        for k in 0..segs {
            let kn = (k + 1) % segs;
            self.push_tri(apex_idx, r0 + k as u32, r0 + kn as u32);
        }
        // Concentric rings: outward +Z CCW
        for r in 0..(rings - 1) {
            let s0 = ring_starts[r];
            let s1 = ring_starts[r + 1];
            for k in 0..segs {
                let kn = (k + 1) % segs;
                self.push_quad(
                    s0 + k as u32,
                    s1 + k as u32,
                    s1 + kn as u32,
                    s0 + kn as u32,
                );
            }
        }
    }

    fn append_polymesh(
        &mut self,
        poly: &PolyMesh,
        transform: Mat4,
        color: [f32; 4],
        rm: [f32; 2],
        region: BodyRegion,
    ) {
        self.append_polymesh_with_deltas(poly, transform, color, rm, region, [0.0; 3], [0.0; 3]);
    }

    #[allow(clippy::too_many_arguments)]
    fn append_polymesh_with_deltas(
        &mut self,
        poly: &PolyMesh,
        transform: Mat4,
        color: [f32; 4],
        rm: [f32; 2],
        region: BodyRegion,
        jaw_delta: [f32; 3],
        smile_delta: [f32; 3],
    ) {
        let tri = poly.triangulate();
        let base = self.positions.len() as u32;
        // Detect inverted local primitive winding via signed volume (e.g. CW torus primitives).
        let mut signed_vol6 = 0.0_f32;
        for t in tri.indices.chunks_exact(3) {
            let a = tri.positions[t[0] as usize];
            let b = tri.positions[t[1] as usize];
            let c = tri.positions[t[2] as usize];
            signed_vol6 += a.dot(b.cross(c));
        }
        let flip = (signed_vol6 < -1e-9) ^ (transform.determinant() < 0.0);
        for &p in &tri.positions {
            let wp = transform.transform_point3(p);
            self.push_vertex(wp, color, rm, region, jaw_delta, smile_delta);
        }
        for t in tri.indices.chunks_exact(3) {
            if flip {
                self.indices.push(base + t[0]);
                self.indices.push(base + t[2]);
                self.indices.push(base + t[1]);
            } else {
                self.indices.push(base + t[0]);
                self.indices.push(base + t[1]);
                self.indices.push(base + t[2]);
            }
        }
    }
}

fn compute_smooth_normals(positions: &[Vec3], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let a = positions[ia];
        let b = positions[ib];
        let c = positions[ic];
        let n = (b - a).cross(c - a);
        if n.length_squared() > 1e-12 {
            accum[ia] += n;
            accum[ib] += n;
            accum[ic] += n;
        }
    }
    accum
        .into_iter()
        .map(|n| n.normalize_or(Vec3::Y).to_array())
        .collect()
}

fn rgba(rgb: [f32; 3]) -> [f32; 4] {
    [
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
        1.0,
    ]
}

fn tint_rgb(rgb: [f32; 3], factor: f32) -> [f32; 3] {
    [
        (rgb[0] * factor).clamp(0.0, 1.0),
        (rgb[1] * factor).clamp(0.0, 1.0),
        (rgb[2] * factor).clamp(0.0, 1.0),
    ]
}

fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let u = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    ]
}

/// Evaluates skin vertex tint using `foreplay_persona::skin_optics::SkinComplexionParams` +
/// 2-byte/vertex packed Separable SSS thickness/scatter attributes.
fn compute_skin_optics_color(
    spec: &HumanLeadSpec,
    complexion: &SkinComplexionParams,
    subsurface_warmth: f32,
) -> ([f32; 4], [f32; 2]) {
    let uniforms = complexion.pack_wgsl_uniforms();
    let packed = pack_skin_optics_vertices(
        &[(complexion.scatter_radius_mm / 3.0).clamp(0.0, 1.0)],
        &[(1.0 - subsurface_warmth * 0.45).clamp(0.1, 1.0)],
    );
    let scatter_norm = f32::from(packed[0].scatter_radius_u8) / 255.0;
    let flush = uniforms.pigment_scatter[1] * subsurface_warmth * (0.65 + 0.35 * scatter_norm);
    let sss_red = uniforms.separable_sss_weights[4][0];
    let r = (spec.skin_base_rgb[0] + flush * 0.16 * sss_red).clamp(0.0, 1.0);
    let g = (spec.skin_base_rgb[1] - flush * 0.04).clamp(0.0, 1.0);
    let b = (spec.skin_base_rgb[2] - flush * 0.05).clamp(0.0, 1.0);
    let roughness = (0.52 - uniforms.surface_optics[0] * 0.25).clamp(0.36, 0.58);
    ([r, g, b, 1.0], [roughness, 0.0])
}

/// Synthesizes a smooth reference human anatomy (Y-up meters, `BodyMeasurements::default()`),
/// solves it through `foreplay_persona::PersonaBodySolver` with quantized `i16` sparse shape bases,
/// attaches signature Starlight outfit geometry + `foreplay_persona::hair_groom` volumetric strands,
/// and encodes non-zero ARKit-52 `jaw_open_deltas` + `smile_deltas` on the lower face.
fn synthesize_human_from_spec(spec: &HumanLeadSpec) -> SynthesizedCharacterMesh {
    let ref_m = BodyMeasurements::default(); // 175 cm neutral reference solved into target lead!
    let ref_h = ref_m.height_cm * 0.01;
    let body_params = build_body_params(spec);
    let identity_hash = body_params.identity_key();
    let pheno = spec.preset.phenotype();
    let is_feminine = pheno.sex_spectrum < 0.5;

    let complexion = SkinComplexionParams {
        melanin: spec.skin_melanin,
        hemoglobin_flush: spec.skin_flush,
        scatter_radius_mm: 1.9,
        pore_scale: 1.0,
        oil_sheen: 0.24,
        sweat_amount: 0.05,
        freckle_density: 0.04,
        ior: 1.4,
        ..SkinComplexionParams::default()
    };
    let (skin_col, skin_rm) = compute_skin_optics_color(spec, &complexion, 0.25);
    let (cheek_col, _) = compute_skin_optics_color(spec, &complexion, 0.95);
    let (nose_col, _) = compute_skin_optics_color(spec, &complexion, 0.72);

    let mut body = MeshAccum::new();

    // ------------------------------------------------------------------------
    // A. Lofted Anatomical Torso + Shoulders + Neck (28 radial × 22 rings)
    // ------------------------------------------------------------------------
    let torso_segs = 28usize;
    let torso_profile: &[(f32, f32, f32, f32, bool)] = &[
        // (y_norm, rx_m, rz_m, z_offset_m, is_skin)
        (0.475, 0.120, 0.092, -0.008, false), // pelvis floor
        (0.505, 0.168, 0.116, -0.012, false), // lower hips / glutes
        (0.535, 0.172, 0.118, -0.010, false), // full hips
        (0.568, 0.152, 0.104, -0.004, false), // upper iliac
        (0.602, 0.130, 0.094, 0.002, false),  // waist pinch
        (0.635, 0.134, 0.098, 0.004, false),  // lower ribs
        (0.672, 0.152, 0.108, 0.008, false),  // mid ribcage
        (0.712, 0.168, 0.118, 0.012, false),  // bust / lower chest
        (0.748, 0.176, 0.116, 0.010, false),  // upper chest
        (0.782, 0.194, 0.104, 0.002, false),  // deltoid/clavicle ridge
        (0.806, 0.145, 0.086, 0.000, false),  // trapezius slope
        (0.822, 0.068, 0.066, 0.004, true),   // collar / neck base
        (0.844, 0.056, 0.058, 0.006, true),   // mid neck
        (0.866, 0.055, 0.058, 0.008, true),   // upper neck into skull base
    ];
    let mut torso_rings = Vec::with_capacity(torso_profile.len());
    for &(yn, rx, rz, z_off, is_skin) in torso_profile {
        let y = yn * ref_h;
        let mut ring = Vec::with_capacity(torso_segs);
        for k in 0..torso_segs {
            let theta = TAU * (k as f32 / torso_segs as f32);
            let ct = theta.cos();
            let st = theta.sin(); // +Z is front (+st > 0)
            // Subtle anatomical bust / pectoral contour on front (+Z) at yn ~ 0.72
            let chest_bump = if (yn - 0.72).abs() < 0.055 && st > 0.15 {
                let b_y = 1.0 - ((yn - 0.72).abs() / 0.055);
                let twin = (ct.abs() - 0.36).abs();
                let lobe = (1.0 - (twin / 0.38).min(1.0)).max(0.0);
                let amp = if is_feminine { 0.032 } else { 0.015 };
                amp * b_y * b_y * st * (0.45 + 0.55 * lobe)
            } else {
                0.0
            };
            // Subtle gluteal curve on back (-Z) at yn ~ 0.52
            let glute_bump = if (yn - 0.52).abs() < 0.045 && st < -0.15 {
                let g_y = 1.0 - ((yn - 0.52).abs() / 0.045);
                let amp = if is_feminine { 0.024 } else { 0.012 };
                -amp * g_y * (-st)
            } else {
                0.0
            };
            let px = rx * ct;
            let pz = z_off + rz * st + chest_bump + glute_bump;
            let (col, rm) = if is_skin {
                (skin_col, skin_rm)
            } else if yn < 0.60 {
                (rgba(spec.bottom_rgb), [0.48, 0.08])
            } else {
                (rgba(spec.jacket_rgb), [0.36, 0.18])
            };
            ring.push((Vec3::new(px, y, pz), col, rm, BodyRegion::Torso, [0.0; 3], [0.0; 3]));
        }
        torso_rings.push(ring);
    }
    body.push_loft_rings(&torso_rings, true, true);

    // ------------------------------------------------------------------------
    // B. High-Res Sculpted Head + Expressive Stylized-AAA Face + ARKit-52 Deltas
    // ------------------------------------------------------------------------
    let head_center = Vec3::new(0.0, ref_h * 0.922, 0.012);
    let head_rx = 0.080;
    let head_ry = 0.114;
    let head_rz = 0.094;
    let head_segs = 40usize;
    let head_rings_count = 30usize;
    let mut head_rings = Vec::with_capacity(head_rings_count);
    let tmj_hinge = Vec3::new(0.0, head_center.y - 0.024, head_center.z - 0.020);
    let mouth_y = head_center.y - 0.049;
    let nose_y = head_center.y - 0.015;
    let eye_y = head_center.y + 0.013;

    // Exact analytic front-face surface Z(x, y) so every facial feature sits cleanly proud (+2..8 mm)
    // with zero possibility of skull triangles occluding eyes, brows, nose, or lips.
    let head_front_z = |x: f32, y: f32| -> f32 {
        let sp = ((y - head_center.y) / head_ry).clamp(-0.98, 0.98);
        let cp = (1.0 - sp * sp).max(0.0).sqrt();
        let jaw_taper = if sp < -0.15 {
            let t = ((-sp - 0.15) / 0.85).clamp(0.0, 1.0);
            let base_taper = if is_feminine { 0.68 } else { 0.80 };
            1.0 - (1.0 - base_taper) * t * t
        } else {
            1.0 + 0.05 * sp.max(0.0)
        };
        let eff_rx = (head_rx * cp * jaw_taper).max(0.015);
        let ct = (x / eff_rx).clamp(-0.98, 0.98);
        let st = (1.0 - ct * ct).max(0.0).sqrt();
        head_center.z + head_rz * cp * st * 0.98
    };

    for r in 0..head_rings_count {
        let v = (r as f32 + 0.5) / (head_rings_count as f32);
        let phi = -PI * 0.48 + v * PI * 0.96;
        let cp = phi.cos();
        let sp = phi.sin();
        let mut ring = Vec::with_capacity(head_segs);

        for k in 0..head_segs {
            let theta = TAU * (k as f32 / head_segs as f32);
            let ct = theta.cos();
            let st = theta.sin(); // +st is front face (+Z)

            let jaw_taper = if sp < -0.15 {
                let t = ((-sp - 0.15) / 0.85).clamp(0.0, 1.0);
                let base_taper = if is_feminine { 0.68 } else { 0.80 };
                1.0 - (1.0 - base_taper) * t * t
            } else {
                1.0 + 0.05 * sp.max(0.0)
            };

            let mut px = head_center.x + head_rx * cp * ct * jaw_taper;
            let mut py = head_center.y + head_ry * sp;
            let mut pz = head_center.z + head_rz * cp * st * (if st > 0.0 { 0.98 } else { 1.08 });

            let mut col = skin_col;
            let rm = skin_rm;
            if st > 0.55 {
                // Gentle orbital contour + brow ridge
                let dy_eye = (py - eye_y).abs();
                let dx_eye = (px.abs() - 0.030).abs();
                if dy_eye < 0.016 && dx_eye < 0.019 {
                    let socket = (1.0 - dy_eye / 0.016) * (1.0 - dx_eye / 0.019);
                    pz -= 0.0045 * socket;
                }
                if (py - (eye_y + 0.020)).abs() < 0.010 && px.abs() < 0.054 {
                    let brow = 1.0 - (py - (eye_y + 0.020)).abs() / 0.010;
                    pz += 0.0050 * brow;
                }

                // Sculpted cheekbones + warm rosy subsurface blush
                let dy_cheek = (py - (nose_y - 0.005)).abs();
                let dx_cheek = (px.abs() - 0.044).abs();
                if dy_cheek < 0.026 && dx_cheek < 0.026 {
                    let ck = (1.0 - dy_cheek / 0.026) * (1.0 - dx_cheek / 0.026);
                    pz += 0.0065 * ck;
                    px += px.signum() * 0.0035 * ck;
                    col = lerp_rgba(col, cheek_col, 0.70 * ck);
                }

                // Subtle recessed mouth bed behind the proud sculpted lips & teeth
                let dx_mouth = px.abs() / 0.024;
                let dy_mouth = (py - mouth_y).abs() / 0.009;
                if dx_mouth < 1.0 && dy_mouth < 1.0 {
                    let m_mask = (1.0 - dx_mouth * dx_mouth) * (1.0 - dy_mouth * dy_mouth);
                    pz -= 0.0045 * m_mask;
                    col = lerp_rgba(col, [0.16, 0.04, 0.08, 1.0], 0.55 * m_mask);
                }
            }

            // Sculpted chin contour
            if sp < -0.66 && st > 0.35 {
                pz += 0.0085 * st;
                py -= 0.0035;
            }

            // === Real ARKit-52 `jawOpen` (-18 mm drop on lower jaw/chin) & `mouthSmile` ===
            let mut jaw_delta = [0.0_f32; 3];
            let mut smile_delta = [0.0_f32; 3];
            if st > 0.10 {
                let below_mouth = ((mouth_y + 0.002 - py) / 0.062).clamp(0.0, 1.0);
                let front_mask = ((st - 0.10) / 0.90).clamp(0.0, 1.0);
                let jaw_w = below_mouth.powf(1.35) * front_mask;
                if jaw_w > 0.01 {
                    let rel = Vec3::new(px, py, pz) - tmj_hinge;
                    let open_angle_rad = 0.22_f32 * jaw_w;
                    let rot_y = rel.y * open_angle_rad.cos() - rel.z * open_angle_rad.sin();
                    let rot_z = rel.y * open_angle_rad.sin() + rel.z * open_angle_rad.cos();
                    let dy = (rot_y - rel.y) - 0.012 * jaw_w;
                    let dz = rot_z - rel.z;
                    jaw_delta = [0.0, dy.clamp(-0.020, 0.0), dz];
                }

                let corner_dist_x = (px.abs() - 0.025).abs();
                let corner_dist_y = (py - (mouth_y + 0.002)).abs();
                if corner_dist_x < 0.036 && corner_dist_y < 0.028 {
                    let wx = 1.0 - corner_dist_x / 0.036;
                    let wy = 1.0 - corner_dist_y / 0.028;
                    let sm_w = wx * wy * front_mask;
                    let sign_x = if px >= 0.0 { 1.0 } else { -1.0 };
                    smile_delta = [sign_x * 0.0085 * sm_w, 0.0080 * sm_w, -0.0040 * sm_w];
                }
            }

            ring.push((
                Vec3::new(px, py, pz),
                col,
                rm,
                BodyRegion::Torso,
                jaw_delta,
                smile_delta,
            ));
        }
        head_rings.push(ring);
    }
    body.push_loft_rings(&head_rings, true, true);

    // Sculpted Outer Ears (outward-facing domes so star earrings hang from real ears!)
    for side in [-1.0_f32, 1.0_f32] {
        let ear_rot = Quat::from_rotation_y(side * (PI * 0.5 - 0.22));
        body.push_front_dome(
            Vec3::new(side * 0.077, head_center.y - 0.006, head_center.z - 0.008),
            Vec3::new(0.015, 0.024, 0.012),
            ear_rot,
            4,
            10,
            skin_col,
            skin_rm,
            BodyRegion::Torso,
        );
    }

    // Sculpted Proud Nose Bridge & Nostril Wings (+16 mm tip proud of face, 100% outward-CCW)
    let nose_stations: Vec<_> = [
        (eye_y + 0.003, 0.0055_f32, 0.0040_f32, 0.0020_f32),
        (eye_y - 0.010, 0.0062, 0.0062, 0.0038),
        (nose_y + 0.002, 0.0072, 0.0084, 0.0070),
        (nose_y - 0.005, 0.0082, 0.0102, 0.0092),
        (nose_y - 0.011, 0.0058, 0.0055, 0.0030),
    ]
    .iter()
    .map(|&(y, r_lat, r_out, z_base)| {
        let z = head_front_z(0.0, y) + z_base;
        (Vec3::new(0.0, y, z), r_lat, r_out, nose_col, skin_rm, [0.0; 3], [0.0; 3])
    })
    .collect();
    body.push_curved_arch(&nose_stations, 6, Vec3::Z, BodyRegion::Torso);
    for side in [-1.0_f32, 1.0_f32] {
        let ax = side * 0.0082;
        let ay = nose_y - 0.0075;
        let az = head_front_z(ax, ay) + 0.0048;
        body.push_front_dome(
            Vec3::new(ax, ay, az),
            Vec3::new(0.0062, 0.0046, 0.0060),
            Quat::from_rotation_y(side * 0.25),
            3,
            8,
            nose_col,
            skin_rm,
            BodyRegion::Torso,
        );
    }

    // Large Expressive Stylized-AAA Eyes Proud of Front Face (+Z, 100% outward-CCW front domes)
    // Sclera -> Vivid Iris -> Luminous Lower-Iris Accent -> Dark Pupil -> Twin White Catchlights -> Upper Lash -> Eyebrow
    let vibrant_iris = [
        (spec.eye_iris_rgb[0] * 1.08).clamp(0.0, 1.0),
        (spec.eye_iris_rgb[1] * 1.12).clamp(0.0, 1.0),
        (spec.eye_iris_rgb[2] * 1.10).clamp(0.0, 1.0),
        1.0,
    ];
    let iris_highlight = [
        (vibrant_iris[0] + 0.30).clamp(0.0, 1.0),
        (vibrant_iris[1] + 0.32).clamp(0.0, 1.0),
        (vibrant_iris[2] + 0.35).clamp(0.0, 1.0),
        1.0,
    ];
    let lash_col = [0.05, 0.03, 0.08, 1.0];
    let brow_col = rgba(tint_rgb(spec.hair_root_rgb, 0.52));

    for side in [-1.0_f32, 1.0_f32] {
        let ex = side * 0.030;
        let ez_skin = head_front_z(ex, eye_y);
        let eye_rot = Quat::from_rotation_y(side * 0.22);

        // 1. Bright pearlescent almond sclera (cleanly proud of orbital skin)
        body.push_front_dome(
            Vec3::new(ex, eye_y, ez_skin + 0.0018),
            Vec3::new(0.0185, 0.0128, 0.0058),
            eye_rot,
            5,
            16,
            [0.98, 0.98, 1.00, 1.0],
            [0.08, 0.02],
            BodyRegion::Torso,
        );
        // 2. Vivid colored iris dome
        body.push_front_dome(
            Vec3::new(ex + side * 0.0010, eye_y - 0.0003, ez_skin + 0.0048),
            Vec3::new(0.0108, 0.0108, 0.0042),
            eye_rot,
            4,
            14,
            vibrant_iris,
            [0.06, 0.06],
            BodyRegion::Torso,
        );
        // 3. Luminous lower-iris crescent ring (anime/AAA depth)
        body.push_front_dome(
            Vec3::new(ex + side * 0.0010, eye_y - 0.0046, ez_skin + 0.0070),
            Vec3::new(0.0076, 0.0042, 0.0024),
            eye_rot,
            3,
            10,
            iris_highlight,
            [0.05, 0.08],
            BodyRegion::Torso,
        );
        // 4. Deep dark pupil
        body.push_front_dome(
            Vec3::new(ex + side * 0.0012, eye_y - 0.0001, ez_skin + 0.0070),
            Vec3::new(0.0054, 0.0058, 0.0030),
            eye_rot,
            3,
            12,
            [0.03, 0.03, 0.07, 1.0],
            [0.04, 0.04],
            BodyRegion::Torso,
        );
        // 5. Crisp twin white specular catchlights
        body.push_front_dome(
            Vec3::new(ex + side * 0.0046, eye_y + 0.0038, ez_skin + 0.0088),
            Vec3::new(0.0031, 0.0031, 0.0020),
            eye_rot,
            2,
            10,
            [1.0, 1.0, 1.0, 1.0],
            [0.02, 0.02],
            BodyRegion::Torso,
        );
        body.push_front_dome(
            Vec3::new(ex - side * 0.0038, eye_y - 0.0036, ez_skin + 0.0086),
            Vec3::new(0.0017, 0.0017, 0.0015),
            eye_rot,
            2,
            8,
            [1.0, 1.0, 1.0, 1.0],
            [0.02, 0.02],
            BodyRegion::Torso,
        );

        // 6. Sculpted dark upper eyelash arch & outer wing
        let mut lash_stations = Vec::with_capacity(7);
        for s in 0..7 {
            let u = s as f32 / 6.0;
            let lx = side * (0.012 + u * 0.037);
            let arch = (u * PI).sin();
            let wing_lift = if u > 0.78 { (u - 0.78) * 0.018 } else { 0.0 };
            let ly = eye_y + 0.0040 + 0.0085 * arch + wing_lift;
            let lz = head_front_z(lx, ly) + 0.0068;
            let rad = 0.0018 + 0.0018 * arch;
            lash_stations.push((Vec3::new(lx, ly, lz), rad, rad * 0.95, lash_col, [0.22, 0.05], [0.0; 3], [0.0; 3]));
        }
        body.push_curved_arch(&lash_stations, 4, Vec3::Z, BodyRegion::Torso);

        // 7. Expressive arched eyebrow
        let mut brow_stations = Vec::with_capacity(7);
        for s in 0..7 {
            let u = s as f32 / 6.0;
            let bx = side * (0.012 + u * 0.040);
            let arch = ((u * 0.92 + 0.04) * PI).sin();
            let by = eye_y + 0.0205 + 0.0062 * arch - 0.0018 * u;
            let bz = head_front_z(bx, by) + 0.0052;
            let r_h = if is_feminine { 0.0026 } else { 0.0038 } * (1.0 - 0.45 * u * u);
            brow_stations.push((Vec3::new(bx, by, bz), r_h, r_h * 0.95, brow_col, [0.38, 0.04], [0.0; 3], [0.0; 3]));
        }
        body.push_curved_arch(&brow_stations, 4, Vec3::Z, BodyRegion::Torso);
    }

    // Sculpted Speaking Mouth: Recessed Dark Inner Cavity + Pearly Teeth + Rose-Pink Upper & Lower Lips
    // 1. Dark inner mouth cavity expanding downward smoothly with ARKit-52 `jawOpen`
    let cavity_segs = 14usize;
    let cavity_col = [0.12, 0.025, 0.055, 1.0];
    let cavity_center_z = head_front_z(0.0, mouth_y) + 0.0018;
    let c_top_idx = body.push_vertex(
        Vec3::new(0.0, mouth_y - 0.001, cavity_center_z),
        cavity_col,
        [0.72, 0.0],
        BodyRegion::Torso,
        [0.0, -0.009, -0.0015],
        [0.0, 0.002, 0.0],
    );
    let mut cavity_ring_indices = Vec::with_capacity(cavity_segs);
    for k in 0..cavity_segs {
        let th = TAU * (k as f32 / cavity_segs as f32);
        let cx = 0.021 * th.cos();
        let cy_off = 0.0046 * th.sin();
        let cy = mouth_y + cy_off;
        let cz = head_front_z(cx, cy) + 0.0016;
        let lower_w = ((-th.sin()).max(0.0)).powf(0.85);
        let corner_w = th.cos().abs();
        let sign_x = if cx >= 0.0 { 1.0 } else { -1.0 };
        let jd = [0.0, -0.0175 * lower_w, -0.0032 * lower_w];
        let sd = [sign_x * 0.0055 * corner_w, 0.0055 * corner_w, -0.0020 * corner_w];
        cavity_ring_indices.push(body.push_vertex(
            Vec3::new(cx, cy, cz),
            cavity_col,
            [0.72, 0.0],
            BodyRegion::Torso,
            jd,
            sd,
        ));
    }
    for k in 0..cavity_segs {
        let kn = (k + 1) % cavity_segs;
        // Outward +Z CCW winding on front plane: (center, k, kn) -> (+x, +y) cross -> +Z!
        body.push_tri(c_top_idx, cavity_ring_indices[k], cavity_ring_indices[kn]);
    }

    // 2. Subtle pearly upper teeth line tucked right under the upper lip
    let mut teeth_stations = Vec::with_capacity(5);
    for s in 0..5 {
        let u = (s as f32 / 4.0) * 2.0 - 1.0; // -1..1
        let tx = u * 0.0145;
        let ty = mouth_y + 0.0020 - 0.0008 * u * u;
        let tz = head_front_z(tx, ty) + 0.0028;
        teeth_stations.push((
            Vec3::new(tx, ty, tz),
            0.0026,
            0.0022,
            [0.97, 0.96, 0.94, 1.0],
            [0.14, 0.02],
            [0.0; 3],
            [u.signum() * 0.002 * u.abs(), 0.002 * u.abs(), 0.0],
        ));
    }
    body.push_curved_arch(&teeth_stations, 4, Vec3::Z, BodyRegion::Torso);

    // 3. Sculpted rose-pink upper lip (with Cupid's bow + smile corner lift)
    let upper_lip_col = rgba(spec.lip_rgb);
    let mut upper_lip_stations = Vec::with_capacity(9);
    for s in 0..9 {
        let u = (s as f32 / 8.0) * 2.0 - 1.0; // -1..1
        let lx = u * 0.025;
        let center_w = (1.0 - u * u).max(0.0);
        let cupids_bow = 0.0016 * ((u.abs() * PI).sin()) - 0.0010 * (1.0 - (u.abs() * 4.0).min(1.0));
        let ly = mouth_y + 0.0044 + cupids_bow - 0.0018 * u * u;
        let lz = head_front_z(lx, ly) + 0.0042;
        let r_h = 0.0022 + 0.0030 * center_w;
        let corner_w = u.abs().powf(1.2);
        let sd = [u.signum() * 0.0070 * corner_w, 0.0075 * corner_w, -0.0032 * corner_w];
        upper_lip_stations.push((
            Vec3::new(lx, ly, lz),
            r_h,
            r_h * 1.10,
            upper_lip_col,
            [0.22, 0.02],
            [0.0; 3],
            sd,
        ));
    }
    body.push_curved_arch(&upper_lip_stations, 5, Vec3::Z, BodyRegion::Torso);

    // 4. Sculpted rose-pink lower lip with real -18 mm ARKit-52 `jawOpen` drop + smile lift!
    let lower_lip_col = rgba(tint_rgb(spec.lip_rgb, 1.08));
    let mut lower_lip_stations = Vec::with_capacity(9);
    for s in 0..9 {
        let u = (s as f32 / 8.0) * 2.0 - 1.0; // -1..1
        let lx = u * 0.0235;
        let center_w = (1.0 - u * u).max(0.0);
        let ly = mouth_y - 0.0036 - 0.0012 * center_w + 0.0026 * u * u;
        let lz = head_front_z(lx, ly) + 0.0038;
        let r_h = 0.0020 + 0.0038 * center_w;
        let corner_w = u.abs().powf(1.2);
        // Drops cleanly -18 mm at lip center and blends smoothly into corners for an open speaking mouth!
        let jd = [0.0, -0.0180 * (0.25 + 0.75 * center_w), -0.0038 * center_w];
        let sd = [u.signum() * 0.0068 * corner_w, 0.0072 * corner_w, -0.0030 * corner_w];
        lower_lip_stations.push((
            Vec3::new(lx, ly, lz),
            r_h,
            r_h * 1.10,
            lower_lip_col,
            [0.20, 0.02],
            jd,
            sd,
        ));
    }
    body.push_curved_arch(&lower_lip_stations, 5, Vec3::Z, BodyRegion::Torso);

    // ------------------------------------------------------------------------
    // C. Smooth Lofted Arms + Articulated Sculpted Hands (Wrists, Palms, Thumbs, Curled Fingers)
    // ------------------------------------------------------------------------
    let arm_segs = 14usize;
    let arm_stations: &[(f32, f32, f32, f32, bool)] = &[
        // (along_t, radius_m, x_offset_m, z_bend_m, is_sleeve)
        (0.00, 0.060, 0.000, 0.000, true),
        (0.14, 0.054, 0.030, -0.004, true),
        (0.32, 0.046, 0.064, -0.008, true),
        (0.52, 0.041, 0.096, 0.004, true),  // elbow
        (0.72, 0.036, 0.124, 0.026, false), // forearm
        (0.87, 0.027, 0.144, 0.044, false), // wrist
    ];
    let shoulder_y = ref_h * 0.785;
    let arm_drop = ref_h * 0.355;
    for side in [-1.0_f32, 1.0_f32] {
        let mut arm_rings = Vec::with_capacity(arm_stations.len());
        for &(t, rad, x_out, z_fwd, is_sleeve) in arm_stations {
            let cx = side * (0.188 + x_out);
            let cy = shoulder_y - t * arm_drop;
            let cz = z_fwd;
            let (col, rm) = if is_sleeve {
                (rgba(spec.jacket_rgb), [0.34, 0.22])
            } else {
                (skin_col, skin_rm)
            };
            let mut ring = Vec::with_capacity(arm_segs);
            for k in 0..arm_segs {
                let theta = TAU * (k as f32 / arm_segs as f32);
                ring.push((
                    Vec3::new(cx + rad * theta.cos(), cy, cz + rad * 0.94 * theta.sin()),
                    col,
                    rm,
                    BodyRegion::Arm,
                    [0.0; 3],
                    [0.0; 3],
                ));
            }
            arm_rings.push(ring);
        }
        body.push_loft_rings(&arm_rings, true, true);

        // Articulated Sculpted Hand: Wrist Cuff -> Flattened Anatomical Palm -> Thumb + 4 Curled Fingers
        let wrist_pos = Vec3::new(side * (0.188 + 0.144), shoulder_y - 0.87 * arm_drop, 0.044);
        let (palm_col, palm_rm) = if spec.has_star_earrings {
            (rgba(spec.accent_rgb), [0.18, 0.82]) // chrome fingerless rock-star gloves
        } else {
            (skin_col, skin_rm)
        };
        let finger_tip_col = skin_col;
        let finger_tip_rm = skin_rm;

        // 1. Anatomical flattened metacarpal palm loft
        let palm_segs = 14usize;
        let palm_levels: &[(f32, f32, f32, f32, f32)] = &[
            // (dy, dx_out, dz_fwd, rx_thick, rz_width)
            (0.002, 0.000, 0.000, 0.018, 0.026),
            (-0.026, 0.004, 0.006, 0.017, 0.036),
            (-0.058, 0.008, 0.011, 0.016, 0.040),
            (-0.082, 0.010, 0.014, 0.013, 0.037),
        ];
        let mut palm_rings = Vec::with_capacity(palm_levels.len());
        for &(dy, dx_out, dz_fwd, rx, rz) in palm_levels {
            let mut ring = Vec::with_capacity(palm_segs);
            for k in 0..palm_segs {
                let th = TAU * (k as f32 / palm_segs as f32);
                ring.push((
                    wrist_pos
                        + Vec3::new(
                            side * dx_out + rx * th.cos(),
                            dy,
                            dz_fwd + rz * th.sin(),
                        ),
                    palm_col,
                    palm_rm,
                    BodyRegion::Hand,
                    [0.0; 3],
                    [0.0; 3],
                ));
            }
            palm_rings.push(ring);
        }
        body.push_loft_rings(&palm_rings, true, true);

        // 2. Opposable sculpted thumb angled forward & inward
        let thumb_base = wrist_pos + Vec3::new(side * -0.008, -0.028, 0.033);
        let thumb_stations = [
            (thumb_base, 0.0095_f32, 0.0090_f32, palm_col, palm_rm, [0.0; 3], [0.0; 3]),
            (
                thumb_base + Vec3::new(side * -0.010, -0.024, 0.022),
                0.0082,
                0.0078,
                finger_tip_col,
                finger_tip_rm,
                [0.0; 3],
                [0.0; 3],
            ),
            (
                thumb_base + Vec3::new(side * -0.018, -0.046, 0.031),
                0.0062,
                0.0060,
                finger_tip_col,
                finger_tip_rm,
                [0.0; 3],
                [0.0; 3],
            ),
        ];
        body.push_curved_tube(&thumb_stations, 8, Vec3::Z, BodyRegion::Hand, true, true);

        // 3. Four articulated gently curled fingers (index, middle, ring, pinky)
        let knuckle_center = wrist_pos + Vec3::new(side * 0.010, -0.080, 0.014);
        for &(z_off, len, base_rad) in &[
            (0.026_f32, 0.064_f32, 0.0078_f32),  // index
            (0.008, 0.072, 0.0082),              // middle
            (-0.010, 0.066, 0.0076),             // ring
            (-0.026, 0.052, 0.0066),             // pinky
        ] {
            let k0 = knuckle_center + Vec3::new(0.0, 0.0, z_off);
            let k1 = k0 + Vec3::new(side * -0.003, -len * 0.42, 0.004);
            let k2 = k1 + Vec3::new(side * -0.011, -len * 0.34, 0.002);
            let k3 = k2 + Vec3::new(side * -0.014, -len * 0.24, -0.002);
            let finger_stations = [
                (k0, base_rad, base_rad, palm_col, palm_rm, [0.0; 3], [0.0; 3]),
                (k1, base_rad * 0.88, base_rad * 0.88, finger_tip_col, finger_tip_rm, [0.0; 3], [0.0; 3]),
                (k2, base_rad * 0.76, base_rad * 0.76, finger_tip_col, finger_tip_rm, [0.0; 3], [0.0; 3]),
                (k3, base_rad * 0.56, base_rad * 0.56, finger_tip_col, finger_tip_rm, [0.0; 3], [0.0; 3]),
            ];
            body.push_curved_tube(&finger_stations, 8, Vec3::Z, BodyRegion::Hand, true, true);
        }
    }

    // ------------------------------------------------------------------------
    // D. Smooth Lofted Legs & Knee-High Chrome-Trimmed Boots (Left & Right)
    // ------------------------------------------------------------------------
    let leg_segs = 16usize;
    let leg_stations: &[(f32, f32, f32, f32, u8, BodyRegion)] = &[
        // (y_norm, rx, rz, z_off, mat_kind: 0=pants, 1=skin, 2=boot, 3=chrome_sole)
        (0.490, 0.088, 0.090, -0.004, 0, BodyRegion::Leg), // upper thigh
        (0.420, 0.078, 0.080, 0.000, 1, BodyRegion::Leg),  // mid thigh
        (0.350, 0.064, 0.066, 0.004, 1, BodyRegion::Leg),  // above knee
        (0.285, 0.056, 0.060, 0.006, 2, BodyRegion::Leg),  // knee / boot cuff
        (0.210, 0.062, 0.066, -0.004, 2, BodyRegion::Leg), // calf muscle
        (0.115, 0.046, 0.050, 0.000, 2, BodyRegion::Leg),  // ankle
        (0.055, 0.048, 0.072, 0.024, 2, BodyRegion::Foot), // vamp / instep
        (0.020, 0.052, 0.116, 0.044, 3, BodyRegion::Foot), // platform sole
        (0.000, 0.050, 0.112, 0.044, 3, BodyRegion::Foot), // ground contact
    ];
    let wears_skirt = matches!(
        spec.outfit_style,
        OutfitStyleKind::StarlightSkirtAndJacket
            | OutfitStyleKind::KeytarJacketAndSkirt
            | OutfitStyleKind::SynthParkaAndSkirt
    );
    for side in [-1.0_f32, 1.0_f32] {
        let hip_x = side * 0.095;
        let mut leg_rings = Vec::with_capacity(leg_stations.len());
        for &(yn, rx, rz, z_off, mat_kind, reg) in leg_stations {
            let y = yn * ref_h;
            let x_spread = hip_x + side * (1.0 - (yn / 0.49).clamp(0.0, 1.0)) * 0.018;
            let (col, rm) = match mat_kind {
                0 => (rgba(spec.bottom_rgb), [0.45, 0.10]),
                1 if wears_skirt => (skin_col, skin_rm),
                1 => (rgba(spec.bottom_rgb), [0.46, 0.10]),
                2 => (rgba(spec.boot_rgb), [0.24, 0.35]),
                _ => (rgba(tint_rgb(spec.accent_rgb, 0.78)), [0.16, 0.85]),
            };
            let mut ring = Vec::with_capacity(leg_segs);
            for k in 0..leg_segs {
                let theta = TAU * (k as f32 / leg_segs as f32);
                ring.push((
                    Vec3::new(x_spread + rx * theta.cos(), y, z_off + rz * theta.sin()),
                    col,
                    rm,
                    reg,
                    [0.0; 3],
                    [0.0; 3],
                ));
            }
            leg_rings.push(ring);
        }
        body.push_loft_rings(&leg_rings, true, true);
    }

    // ------------------------------------------------------------------------
    // E. Solve Neutral Body via `foreplay_persona::PersonaBodySolver` + Sparse Bases
    // ------------------------------------------------------------------------
    let mut solver = PersonaBodySolver::from_base_mesh(body.positions.clone(), ref_m);
    solver.vertex_regions = body.regions.clone();

    // Basis 0: Athletic V-taper / silhouette toning (quantized i16 sparse morph basis)
    let athletic_deltas: Vec<Vec3> = body
        .positions
        .iter()
        .map(|&p| {
            let yn = (p.y / ref_h).clamp(0.0, 1.0);
            if yn > 0.68 && yn < 0.82 {
                Vec3::new(p.x * 0.06, 0.0, p.z * 0.04)
            } else if yn > 0.56 && yn < 0.64 {
                Vec3::new(-p.x * 0.05, 0.0, -p.z * 0.04)
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    let b0 = PersonaBodySolver::quantize_dense_basis(&athletic_deltas, 1e-4);
    solver.add_quantized_shape_basis(b0.scale, b0.deltas);

    // Basis 1: Heroic posture & chest/jaw sculptural poise
    let sculpt_deltas: Vec<Vec3> = body
        .positions
        .iter()
        .map(|&p| {
            let yn = (p.y / ref_h).clamp(0.0, 1.0);
            if yn > 0.70 && yn < 0.86 {
                Vec3::new(0.0, 0.004, 0.006 * (yn - 0.70) / 0.16)
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    let b1 = PersonaBodySolver::quantize_dense_basis(&sculpt_deltas, 1e-4);
    solver.add_quantized_shape_basis(b1.scale, b1.deltas);

    let mut solved_positions = vec![Vec3::ZERO; body.positions.len()];
    solver.solve_neutral_vertices(&body_params, &mut solved_positions);

    // Measure solved bounds so outfit & hair fit the exact solved PersonaBodySolver stature!
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &solved_positions {
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    // Ground feet cleanly at y = 0.0
    for p in &mut solved_positions {
        p.y -= min_y;
    }
    let solved_h = (max_y - min_y).max(1.2);
    let height_scale = solved_h / ref_h;
    let waist_rx = (spec.waist_cm * 0.01 / TAU) * 1.18;
    let waist_rz = (spec.waist_cm * 0.01 / TAU) * 0.88;
    let chest_rx = (spec.chest_cm * 0.01 / TAU) * 1.22;
    let chest_rz = (spec.chest_cm * 0.01 / TAU) * 0.90;
    let solved_head_center = Vec3::new(
        0.0,
        (head_center.y * height_scale).min(solved_h - 0.115),
        head_center.z * (spec.chest_cm / ref_m.chest_cm),
    );

    // Copy solved body into final accumulator
    let mut final_mesh = MeshAccum {
        positions: solved_positions,
        colors: body.colors,
        roughness_metallic: body.roughness_metallic,
        indices: body.indices,
        jaw_deltas: body.jaw_deltas,
        smile_deltas: body.smile_deltas,
        regions: body.regions,
    };

    // ------------------------------------------------------------------------
    // F. Signature Starlight Outfit (Chrome Jacket Collar, Belt, Pleated Skirt, Star Earrings)
    // ------------------------------------------------------------------------
    append_signature_outfit(
        &mut final_mesh,
        spec,
        solved_h,
        waist_rx,
        waist_rz,
        chest_rx,
        chest_rz,
        solved_head_center,
    );

    // ------------------------------------------------------------------------
    // G. Solid Sculpted Hair Cap + Swept Forehead Bangs + Volumetric Hair Ribbons
    // ------------------------------------------------------------------------
    append_hair_scalp_cap_and_bangs(&mut final_mesh, spec, solved_head_center, solved_h);
    let hair_strands = synthesize_hair_groom_strands(spec, solved_head_center, solved_h);
    let hair_strand_count = hair_strands.len();
    append_hair_groom_ribbons(&mut final_mesh, spec, solved_head_center, &hair_strands);

    // Recompute exact smooth vertex normals over the full assembled mesh.
    let normals = compute_smooth_normals(&final_mesh.positions, &final_mesh.indices);
    let positions: Vec<[f32; 3]> = final_mesh.positions.iter().map(|v| v.to_array()).collect();

    SynthesizedCharacterMesh {
        character_id: spec.id.to_string(),
        display_name: spec.display_name.to_string(),
        height_m: solved_h,
        positions,
        normals,
        colors: final_mesh.colors,
        roughness_metallic: final_mesh.roughness_metallic,
        indices: final_mesh.indices,
        jaw_open_deltas: final_mesh.jaw_deltas,
        smile_deltas: final_mesh.smile_deltas,
        hair_strand_count,
        persona_identity_hash: identity_hash,
    }
}

fn lerp_rgba(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let u = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
        1.0,
    ]
}

#[allow(clippy::too_many_arguments)]
fn append_signature_outfit(
    mesh: &mut MeshAccum,
    spec: &HumanLeadSpec,
    solved_h: f32,
    waist_rx: f32,
    waist_rz: f32,
    chest_rx: f32,
    chest_rz: f32,
    head_center: Vec3,
) {
    let chrome_col = rgba(spec.accent_rgb);
    let chrome_rm = [0.14, 0.92];
    let jacket_col = rgba(spec.jacket_rgb);
    let jacket_rm = [0.30, 0.28];

    // 1. Sculpted metallic waist belt + 5-point Starlight buckle
    let belt_y = solved_h * 0.595;
    let belt_segs = 32usize;
    let mut belt_rings = Vec::with_capacity(2);
    for dy in [-0.022_f32, 0.022_f32] {
        let mut ring = Vec::with_capacity(belt_segs);
        for k in 0..belt_segs {
            let th = TAU * (k as f32 / belt_segs as f32);
            ring.push((
                Vec3::new(
                    (waist_rx + 0.015) * th.cos(),
                    belt_y + dy,
                    (waist_rz + 0.015) * th.sin(),
                ),
                chrome_col,
                chrome_rm,
                BodyRegion::Torso,
                [0.0; 3],
                [0.0; 3],
            ));
        }
        belt_rings.push(ring);
    }
    mesh.push_loft_rings(&belt_rings, false, false);

    // Star-shaped front clasp buckle (outward-CCW convex front dome)
    mesh.push_front_dome(
        Vec3::new(0.0, belt_y, waist_rz + 0.016),
        Vec3::new(0.036, 0.036, 0.014),
        Quat::IDENTITY,
        3,
        10,
        rgba(spec.accent_rgb),
        [0.10, 0.95],
        BodyRegion::Torso,
    );

    // 2. Sculpted Chrome-Trimmed Rock-Star Jacket Collar & Shoulder Epaulettes
    let collar_y = solved_h * 0.805;
    let collar_segs = 28usize;
    let mut collar_rings = Vec::with_capacity(3);
    for (idx, (dy, rx_add, rz_add, flare)) in [
        (-0.020_f32, 0.018_f32, 0.016_f32, 0.0_f32),
        (0.024, 0.032, 0.028, 0.012),
        (0.056, 0.044, 0.034, 0.024),
    ]
    .iter()
    .enumerate()
    {
        let mut ring = Vec::with_capacity(collar_segs);
        for k in 0..collar_segs {
            let th = TAU * (k as f32 / collar_segs as f32);
            let ct = th.cos();
            let st = th.sin();
            // Open V-neckline in front (+st)
            let v_drop = if st > 0.25 { -0.055 * (st - 0.25) } else { 0.0 };
            let c = if idx == 2 { chrome_col } else { jacket_col };
            let rm = if idx == 2 { chrome_rm } else { jacket_rm };
            ring.push((
                Vec3::new(
                    (0.088 + rx_add) * ct,
                    collar_y + dy + v_drop,
                    (0.074 + rz_add) * st - flare * (1.0 - st.max(0.0)),
                ),
                c,
                rm,
                BodyRegion::Torso,
                [0.0; 3],
                [0.0; 3],
            ));
        }
        collar_rings.push(ring);
    }
    mesh.push_loft_rings(&collar_rings, false, false);

    // Chrome shoulder pauldrons / lapel accents (outward-CCW convex caps)
    for side in [-1.0_f32, 1.0_f32] {
        let out_dir = Vec3::new(side * 0.72, 0.68, 0.12).normalize();
        let rot = Quat::from_rotation_arc(Vec3::Z, out_dir);
        mesh.push_front_dome(
            Vec3::new(side * (chest_rx + 0.014), solved_h * 0.785, 0.004),
            Vec3::new(0.064, 0.060, 0.034),
            rot,
            4,
            12,
            chrome_col,
            chrome_rm,
            BodyRegion::Torso,
        );
    }

    // 3. Pleated Stage Skirt (or Tailored Coat Tails)
    let wears_skirt = matches!(
        spec.outfit_style,
        OutfitStyleKind::StarlightSkirtAndJacket
            | OutfitStyleKind::KeytarJacketAndSkirt
            | OutfitStyleKind::SynthParkaAndSkirt
    );
    if wears_skirt {
        let skirt_segs = 48usize; // crisp 16-pleat rhythmic fluted skirt
        let skirt_levels = [
            (0.585_f32, 1.06_f32, 0.006_f32, false),
            (0.530, 1.32, 0.014, false),
            (0.470, 1.56, 0.020, false),
            (0.420, 1.72, 0.024, true), // chrome hem trim
        ];
        let mut skirt_rings = Vec::with_capacity(skirt_levels.len());
        for &(yn, flare, pleat_amp, is_hem) in &skirt_levels {
            let y = yn * solved_h;
            let mut ring = Vec::with_capacity(skirt_segs);
            for k in 0..skirt_segs {
                let th = TAU * (k as f32 / skirt_segs as f32);
                let pleat = (th * 16.0).sin() * pleat_amp;
                let rx = waist_rx * flare + pleat;
                let rz = waist_rz * flare + pleat;
                let (col, rm) = if is_hem {
                    (chrome_col, chrome_rm)
                } else {
                    (rgba(spec.bottom_rgb), [0.34, 0.22])
                };
                ring.push((
                    Vec3::new(rx * th.cos(), y, rz * th.sin()),
                    col,
                    rm,
                    BodyRegion::Torso,
                    [0.0; 3],
                    [0.0; 3],
                ));
            }
            skirt_rings.push(ring);
        }
        mesh.push_loft_rings(&skirt_rings, false, false);
    } else if matches!(
        spec.outfit_style,
        OutfitStyleKind::TunerLongCoat | OutfitStyleKind::OverlordSpikedTrench
    ) {
        // Dramatic flowing long coat skirt (open front slit)
        let coat_segs = 32usize;
        let coat_levels = [
            (0.580_f32, 1.12_f32),
            (0.460, 1.34),
            (0.320, 1.52),
        ];
        let mut coat_rings = Vec::with_capacity(coat_levels.len());
        for &(yn, flare) in &coat_levels {
            let y = yn * solved_h;
            let mut ring = Vec::with_capacity(coat_segs);
            for k in 0..coat_segs {
                let th = TAU * (k as f32 / coat_segs as f32);
                let rx = (waist_rx + 0.025) * flare;
                let rz = (waist_rz + 0.025) * flare;
                ring.push((
                    Vec3::new(rx * th.cos(), y, rz * th.sin()),
                    jacket_col,
                    jacket_rm,
                    BodyRegion::Torso,
                    [0.0; 3],
                    [0.0; 3],
                ));
            }
            coat_rings.push(ring);
        }
        mesh.push_loft_rings(&coat_rings, false, false);
    }

    // 4. Chrome Boot Cuff Rings (left & right knees, outward-CCW lofted metallic bands)
    let cuff_segs = 18usize;
    for side in [-1.0_f32, 1.0_f32] {
        let cx = side * 0.104;
        let cy = solved_h * 0.285;
        let cz = 0.005;
        let mut cuff_rings = Vec::with_capacity(3);
        for &(dy, rad) in &[(-0.012_f32, 0.064_f32), (0.0, 0.072), (0.012, 0.064)] {
            let mut ring = Vec::with_capacity(cuff_segs);
            for k in 0..cuff_segs {
                let th = TAU * (k as f32 / cuff_segs as f32);
                ring.push((
                    Vec3::new(cx + rad * th.cos(), cy + dy, cz + rad * th.sin()),
                    chrome_col,
                    chrome_rm,
                    BodyRegion::Leg,
                    [0.0; 3],
                    [0.0; 3],
                ));
            }
            cuff_rings.push(ring);
        }
        mesh.push_loft_rings(&cuff_rings, false, false);
    }

    // 5. Star-Earring Holo-Emitters (Star Light / Jennifer signature!)
    if spec.has_star_earrings {
        let star_core = primitive_ico_sphere(0.014, 1);
        let star_ray = primitive_cone(0.0055, 0.038, 6);
        for side in [-1.0_f32, 1.0_f32] {
            let ear_pos = Vec3::new(
                side * 0.092,
                head_center.y - 0.028,
                head_center.z - 0.002,
            );
            // Slight outward yaw so both glowing 5-point stars face cleanly toward front 3/4 cameras!
            let ear_orient = Quat::from_rotation_y(side * 0.55);
            mesh.append_polymesh(
                &star_core,
                Mat4::from_scale_rotation_translation(
                    Vec3::new(0.48, 1.0, 1.0),
                    ear_orient,
                    ear_pos,
                ),
                [1.0, 0.34, 0.80, 1.0],
                [0.06, 0.92],
                BodyRegion::Torso,
            );
            for pt in 0..5 {
                let ang = TAU * (pt as f32 / 5.0);
                let local_dir = Vec3::new(0.0, ang.cos(), ang.sin());
                let world_dir = ear_orient * local_dir;
                let rot = Quat::from_rotation_arc(Vec3::Y, world_dir);
                mesh.append_polymesh(
                    &star_ray,
                    Mat4::from_scale_rotation_translation(
                        Vec3::ONE,
                        rot,
                        ear_pos + world_dir * 0.015,
                    ),
                    [1.0, 0.56, 0.90, 1.0],
                    [0.05, 0.95],
                    BodyRegion::Torso,
                );
            }
        }
    }
    let _ = chest_rz;
}

/// Sculpted solid scalp hair cap + swept forehead bangs/fringe covering the cranium cleanly
/// (zero bald scalp showing through!) while framing the face and keeping eyes unobstructed.
fn append_hair_scalp_cap_and_bangs(
    mesh: &mut MeshAccum,
    spec: &HumanLeadSpec,
    head_center: Vec3,
    solved_h: f32,
) {
    let scale_h = solved_h / 1.72;
    let cap_segs = 32usize;
    let cap_rings_count = 14usize;
    let mut cap_rings = Vec::with_capacity(cap_rings_count);
    let hair_rm = [0.28, 0.08];

    let cap_rx = 0.089 * scale_h.clamp(0.95, 1.08);
    let cap_ry = 0.123 * scale_h.clamp(0.95, 1.08);
    let cap_rz = 0.105 * scale_h.clamp(0.95, 1.08);

    // Loft from hairline edge (v=0) up to full crown apex (v=1).
    // On the front face (+Z, st > 0), hairline stays high above the brow ridge so the entire face
    // stays open; on the sides & back (-Z), the cap descends smoothly to the nape of the neck!
    for r in 0..cap_rings_count {
        let v = r as f32 / (cap_rings_count - 1) as f32;
        let mut ring = Vec::with_capacity(cap_segs);
        for k in 0..cap_segs {
            let th = TAU * (k as f32 / cap_segs as f32);
            let ct = th.cos();
            let st = th.sin(); // +st = front face (+Z)
            let front_w = st.max(0.0).powf(1.25);
            let back_w = (-st).max(0.0);
            let base_phi = -0.34 - 0.36 * back_w + 0.92 * front_w;
            let phi = base_phi + v * (PI * 0.485 - base_phi);
            let cp = phi.cos();
            let sp = phi.sin();

            // Subtle crown volume lift for lush stylized rock-star silhouette
            let vol = 1.02 + 0.06 * v * (1.0 - 0.4 * front_w) + 0.04 * back_w;
            let px = head_center.x + cap_rx * cp * ct * vol;
            let py = head_center.y + cap_ry * sp * vol + 0.008 * v;
            let pz = head_center.z + cap_rz * cp * st * (if st > 0.0 { 0.99 } else { 1.12 }) * vol;

            let col = rgba(lerp_rgb(
                spec.hair_root_rgb,
                spec.hair_tip_rgb,
                (0.25 + 0.55 * v).clamp(0.0, 1.0),
            ));
            ring.push((Vec3::new(px, py, pz), col, hair_rm, BodyRegion::Torso, [0.0; 3], [0.0; 3]));
        }
        cap_rings.push(ring);
    }
    mesh.push_loft_rings(&cap_rings, false, true);

    // Swept forehead bangs & temple framing locks (asymmetrical stylized part above brows!)
    let bang_count = 11usize;
    let is_short_crop = matches!(spec.hair_style, HairStyleKind::CosmonautCrop);
    for b in 0..bang_count {
        let u = (b as f32 / (bang_count - 1) as f32) * 2.0 - 1.0; // -1..1 left-to-right across brow
        // Part line slightly to character's left (u ~ -0.25) so bangs sweep gracefully outward
        let sweep_dir = if u < -0.25 { -1.0_f32 } else { 1.0_f32 };
        let outer_w = u.abs();
        let root_x = head_center.x + u * 0.062;
        let root_y = head_center.y + 0.098 - 0.016 * outer_w * outer_w;
        let root_z = head_center.z + 0.068 * (1.0 - 0.42 * outer_w * outer_w);

        let drop = if is_short_crop {
            0.036 + 0.018 * outer_w
        } else if outer_w > 0.65 {
            0.145 * scale_h // lush cheek-framing side locks!
        } else {
            (0.044 + 0.032 * outer_w) * scale_h // swept forehead bangs clearing eyes cleanly!
        };

        let mut stations = Vec::with_capacity(5);
        for s in 0..5 {
            let t = s as f32 / 4.0;
            let px = root_x + sweep_dir * (0.022 + 0.028 * outer_w) * t;
            let py = root_y - drop * t + 0.012 * (t * PI).sin();
            let pz = root_z
                + 0.034 * (t * PI * 0.78).sin()
                - 0.018 * outer_w * t
                + 0.012 * (1.0 - t);
            let r_w = (0.0145 * (1.0 - 0.65 * t * t)).max(0.0035);
            let r_t = r_w * 0.58;
            let col = rgba(lerp_rgb(spec.hair_root_rgb, spec.hair_tip_rgb, (0.30 + 0.65 * t).clamp(0.0, 1.0)));
            stations.push((Vec3::new(px, py, pz), r_w, r_t, col, hair_rm, [0.0; 3], [0.0; 3]));
        }
        let bang_out = Vec3::new(u * 0.65, 0.25, 0.90).normalize();
        mesh.push_curved_arch(&stations, 4, bang_out, BodyRegion::Torso);
    }
}

/// Generates `>= 132` real `foreplay_persona::hair_groom::HairStrand` polylines tailored
/// to each lead's hairstyle and subdivided via centripetal Catmull-Rom splines.
fn synthesize_hair_groom_strands(
    spec: &HumanLeadSpec,
    head_center: Vec3,
    solved_h: f32,
) -> Vec<HairStrand> {
    let target = spec.hair_strand_target.max(128);
    let mut strands = Vec::with_capacity(target);

    let (base_length, wave_amp, wave_freq, flare_out, lift_up) = match spec.hair_style {
        HairStyleKind::StarlightFlowingWaves => (0.44_f32, 0.026_f32, 2.2_f32, 0.11_f32, 0.055_f32),
        HairStyleKind::StudioBob => (0.21, 0.010, 1.2, 0.04, 0.025),
        HairStyleKind::SynthLayeredWaves => (0.36, 0.022, 2.0, 0.09, 0.045),
        HairStyleKind::CobaltAsymCut => (0.24, 0.012, 1.4, 0.06, 0.040),
        HairStyleKind::VoluminousCurls => (0.34, 0.036, 4.0, 0.14, 0.065),
        HairStyleKind::NeonSpikes => (0.26, 0.016, 1.6, 0.13, 0.095),
        HairStyleKind::ChromeRockShag => (0.30, 0.020, 2.4, 0.10, 0.050),
        HairStyleKind::CyanAsymBob => (0.25, 0.014, 1.6, 0.07, 0.035),
        HairStyleKind::CosmonautCrop => (0.09, 0.005, 1.0, 0.02, 0.028),
        HairStyleKind::OrbitalSweep => (0.14, 0.009, 1.3, 0.04, 0.034),
    };

    let scale_h = solved_h / 1.72;
    let scalp_rx = 0.083;
    let scalp_ry = 0.114;
    let scalp_rz = 0.098;

    // 3 volumetric depth layers (inner base, mid volume, outer rock-star crown/highlights)
    let golden_angle = PI * (3.0 - 5.0_f32.sqrt());
    for i in 0..target {
        let frac = (i as f32 + 0.5) / (target as f32);
        let layer = (i % 3) as f32; // 0, 1, 2
        let layer_lift = 1.0 + 0.075 * layer;

        // Distribute roots over scalp dome (skip front face window!)
        let theta = (i as f32) * golden_angle;
        let ct = theta.cos();
        let st = theta.sin(); // +st = front face
        let is_front_face = st > 0.42;

        // Elevation angle phi on upper hemisphere; front strands start higher as bangs/fringe!
        let min_phi = if is_front_face { 0.46 } else { -0.22 };
        let phi = min_phi + frac.powf(0.75) * (1.42 - min_phi);
        let cp = phi.cos();
        let sp = phi.sin();

        let root_offset = Vec3::new(
            scalp_rx * cp * ct * layer_lift,
            scalp_ry * sp * layer_lift,
            scalp_rz * cp * st * layer_lift,
        );
        let root_pos = head_center + root_offset;
        let root_normal = root_offset.normalize_or(Vec3::Y);

        // Strand length varies smoothly: bangs shorter in front, lush cascading waves in back & sides
        let strand_len = if is_front_face {
            (base_length * 0.42).min(0.14) * scale_h
        } else {
            base_length * (0.78 + 0.34 * (1.0 - sp).clamp(0.0, 1.0)) * scale_h
        };

        // Outward horizontal sweep direction away from skull center
        let radial_xz = Vec3::new(ct, 0.0, st).normalize_or(Vec3::NEG_Z);
        let tangent_xz = Vec3::new(-st, 0.0, ct);
        let asym_sweep = match spec.hair_style {
            HairStyleKind::CobaltAsymCut | HairStyleKind::CyanAsymBob | HairStyleKind::OrbitalSweep => {
                if ct > 0.0 { 1.35 } else { 0.72 }
            }
            _ => 1.0,
        };

        let segs = 5usize;
        let mut control_points = Vec::with_capacity(segs);
        let mut widths = Vec::with_capacity(segs + 1);
        widths.push(0.0185);

        for s in 1..=segs {
            let t = s as f32 / segs as f32;
            let arch_up = lift_up * (PI * t * 0.75).sin() * (1.0 - 0.5 * t);
            let radial_push = if matches!(spec.hair_style, HairStyleKind::NeonSpikes) {
                flare_out * (0.45 + 0.85 * t)
            } else {
                flare_out * (0.35 + 0.85 * t.sqrt())
            };
            let drop_y = if matches!(spec.hair_style, HairStyleKind::NeonSpikes) {
                strand_len * (0.58 * t * t - 0.14 * t) // swept punk spikes lifting & sweeping cleanly!
            } else if is_front_face {
                strand_len * t * 0.78
            } else {
                strand_len * t * asym_sweep
            };
            let wave = (t * TAU * wave_freq + i as f32 * 0.73).sin() * wave_amp * t;
            // Keep bangs sweeping sideways so eyes & ARKit-52 mouth stay clearly visible!
            let bang_part = if is_front_face {
                let side_sign = if ct >= 0.0 { 1.0 } else { -1.0 };
                Vec3::new(side_sign * 0.058 * t, 0.0, 0.016 * t)
            } else {
                Vec3::ZERO
            };

            let mut p = root_pos
                + radial_xz * radial_push
                + tangent_xz * wave
                + bang_part
                + Vec3::new(0.0, arch_up - drop_y, 0.0);

            // Prevent strands from clipping inside the cranium/neck cylinder
            let dx = p.x - head_center.x;
            let dz = p.z - head_center.z;
            let r_xz = (dx * dx + dz * dz).sqrt();
            let min_r = if p.y > head_center.y - 0.09 { 0.094 } else { 0.076 };
            if r_xz < min_r && r_xz > 1e-4 {
                let push = min_r / r_xz;
                p.x = head_center.x + dx * push;
                p.z = head_center.z + dz * push;
            }
            control_points.push(p);
            widths.push((0.0205 * (1.0 - 0.70 * t * t)).max(0.0040));
        }

        let raw = HairStrand {
            root_pos,
            root_normal,
            control_points,
            widths,
            tint: Vec3::from_array(spec.hair_tip_rgb),
        };
        strands.push(raw.subdivide_catmull_rom(2));
    }

    strands
}

/// Extrudes subdivided `HairStrand` polylines into volumetric outward-CCW arched ribbons shaded
/// via `foreplay_persona::hair_groom::HairOpticsSheen::evaluate_kajiya_kay_sheen`.
fn append_hair_groom_ribbons(
    mesh: &mut MeshAccum,
    spec: &HumanLeadSpec,
    head_center: Vec3,
    strands: &[HairStrand],
) {
    let sheen = HairOpticsSheen {
        base_color: Vec3::from_array(spec.hair_tip_rgb),
        melanin: spec.hair_melanin,
        roughness_longitudinal: 0.24,
        roughness_azimuthal: 0.32,
        shift_angle_rad: 0.055,
        dual_lobe_gain: 0.92,
    };
    let view_dir = Vec3::new(0.15, 0.22, 0.96).normalize();
    let light_dir = Vec3::new(0.45, 0.78, 0.42).normalize();
    let hair_rm = [0.28, 0.08];

    for strand in strands {
        let mut pts = Vec::with_capacity(strand.control_points.len() + 1);
        pts.push(strand.root_pos);
        pts.extend_from_slice(&strand.control_points);
        if pts.len() < 2 {
            continue;
        }
        let n = pts.len();
        let mut prev_left = 0u32;
        let mut prev_mid = 0u32;
        let mut prev_right = 0u32;
        let mut prev_side = Vec3::ZERO;

        for (i, &p) in pts.iter().enumerate() {
            let t_norm = i as f32 / (n - 1) as f32;
            let tang = if i + 1 < n {
                (pts[i + 1] - p).normalize_or(Vec3::NEG_Y)
            } else {
                (p - pts[i - 1]).normalize_or(Vec3::NEG_Y)
            };
            // Always orient each ribbon segment strictly outward from the local head/torso axis
            // (prevents crown strands whose root_normal is +Y from twisting inward as they drape!).
            let ref_center = if p.y > head_center.y - 0.11 {
                head_center
            } else {
                Vec3::new(0.0, p.y, 0.0)
            };
            let radial_out = (p - ref_center).normalize_or(strand.root_normal);
            let mut ridge_out = radial_out - tang * radial_out.dot(tang);
            if ridge_out.length_squared() < 1e-4 {
                let fallback = Vec3::new(p.x - head_center.x, 0.0, p.z - head_center.z)
                    .normalize_or(Vec3::NEG_Z);
                ridge_out = (fallback - tang * fallback.dot(tang)).normalize_or(fallback);
            } else {
                ridge_out = ridge_out.normalize();
            }
            let mut side = tang.cross(ridge_out).normalize_or(Vec3::X);
            if i > 0 && side.dot(prev_side) < 0.0 {
                side = -side;
            }
            prev_side = side;

            let half_w = strand.widths.get(i).copied().unwrap_or(0.010);
            let radial_align = ridge_out.dot(radial_out).clamp(0.08, 1.0);
            let ridge_h = half_w * 0.34 * radial_align;

            let base_rgb = lerp_rgb(spec.hair_root_rgb, spec.hair_tip_rgb, t_norm.powf(0.75));
            let kk = sheen.evaluate_kajiya_kay_sheen(tang, view_dir, light_dir);
            let lit_rgb = [
                (base_rgb[0] + kk.x * 0.24).clamp(0.0, 1.0),
                (base_rgb[1] + kk.y * 0.24).clamp(0.0, 1.0),
                (base_rgb[2] + kk.z * 0.24).clamp(0.0, 1.0),
            ];
            let col = rgba(lit_rgb);
            let ridge_col = rgba(tint_rgb(lit_rgb, 1.08));

            let l_idx = mesh.push_vertex(
                p - side * half_w,
                col,
                hair_rm,
                BodyRegion::Torso,
                [0.0; 3],
                [0.0; 3],
            );
            let m_idx = mesh.push_vertex(
                p + ridge_out * ridge_h,
                ridge_col,
                [0.24, 0.10],
                BodyRegion::Torso,
                [0.0; 3],
                [0.0; 3],
            );
            let r_idx = mesh.push_vertex(
                p + side * half_w,
                col,
                hair_rm,
                BodyRegion::Torso,
                [0.0; 3],
                [0.0; 3],
            );

            if i > 0 {
                // Outward-CCW convex arched ribbon strip: orient each triangle strictly outward
                // against its own local radial vector from the head/torso centerline.
                let mut push_outward_tri = |a: u32, b: u32, c: u32| {
                    let pa = mesh.positions[a as usize];
                    let pb = mesh.positions[b as usize];
                    let pc = mesh.positions[c as usize];
                    let cen = (pa + pb + pc) / 3.0;
                    let ref_c = if cen.y > head_center.y - 0.10 {
                        head_center
                    } else {
                        Vec3::new(0.0, cen.y, 0.0)
                    };
                    if (pb - pa).cross(pc - pa).dot(cen - ref_c) >= 0.0 {
                        mesh.push_tri(a, b, c);
                    } else {
                        mesh.push_tri(a, c, b);
                    }
                };
                push_outward_tri(prev_left, prev_mid, m_idx);
                push_outward_tri(prev_left, m_idx, l_idx);
                push_outward_tri(prev_mid, prev_right, r_idx);
                push_outward_tri(prev_mid, r_idx, m_idx);
            }
            prev_left = l_idx;
            prev_mid = m_idx;
            prev_right = r_idx;
        }
    }
}

// ============================================================================
// 3. Procedural Buddy Bots via `foreplay-polyamour` (0 Meshy Credits)
// ============================================================================

/// Synthesizes **Chime-01 (Mutan)** — cute `0.82 m` retro-futuristic dome/lens/antenna buddy bot
/// using pure `foreplay-polyamour` primitives (0 Meshy credits).
#[must_use]
pub fn synthesize_chime01_bot() -> SynthesizedCharacterMesh {
    let mut m = MeshAccum::new();
    let pearl = [0.93, 0.95, 0.98, 1.0];
    let teal = [0.16, 0.78, 0.86, 1.0];
    let chrome = [0.84, 0.88, 0.94, 1.0];
    let visor_dark = [0.06, 0.10, 0.16, 1.0];
    let cyan_glow = [0.22, 0.96, 1.00, 1.0];
    let gold_accent = [0.98, 0.78, 0.24, 1.0];

    let body_rm = [0.22, 0.35];
    let chrome_rm = [0.12, 0.92];
    let glow_rm = [0.08, 0.15];

    // Hover thruster base + glowing plasma ring (y = 0.0..0.16 m)
    let thruster = primitive_cone(0.14, 0.13, 18);
    m.append_polymesh(
        &thruster,
        Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_x(PI),
            Vec3::new(0.0, 0.08, 0.0),
        ),
        chrome,
        chrome_rm,
        BodyRegion::Foot,
    );
    let hover_ring = primitive_torus(0.16, 0.022, 24, 10);
    m.append_polymesh(
        &hover_ring,
        Mat4::from_translation(Vec3::new(0.0, 0.13, 0.0)),
        cyan_glow,
        glow_rm,
        BodyRegion::Foot,
    );

    // Rounded retro-futuristic ovoid chassis torso (y = 0.16..0.52 m)
    let torso = primitive_ico_sphere(0.20, 2);
    m.append_polymesh(
        &torso,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.05, 0.92, 0.98),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.34, 0.0),
        ),
        pearl,
        body_rm,
        BodyRegion::Torso,
    );
    // Teal equatorial chassis trim ring
    let belt = primitive_torus(0.205, 0.018, 24, 10);
    m.append_polymesh(
        &belt,
        Mat4::from_translation(Vec3::new(0.0, 0.32, 0.0)),
        teal,
        [0.24, 0.65],
        BodyRegion::Torso,
    );
    // Chest harmonic equalizer bars (3 glowing ribs)
    let eq_bar = primitive_cube(0.026);
    for (idx, dx) in [-0.048_f32, 0.0, 0.048].iter().enumerate() {
        let h_scale = [1.4, 2.2, 1.6][idx];
        m.append_polymesh(
            &eq_bar,
            Mat4::from_scale_rotation_translation(
                Vec3::new(0.75, h_scale, 0.45),
                Quat::IDENTITY,
                Vec3::new(*dx, 0.35, 0.195),
            ),
            cyan_glow,
            glow_rm,
            BodyRegion::Torso,
        );
    }

    // Domed retro-futuristic head (y = 0.50..0.74 m)
    let head = primitive_ico_sphere(0.155, 2);
    m.append_polymesh(
        &head,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.08, 0.88, 1.02),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.58, 0.0),
        ),
        pearl,
        body_rm,
        BodyRegion::Torso,
    );
    // Big expressive circular optical lens + chrome bezel + cyan glowing pupil
    let lens_bezel = primitive_torus(0.068, 0.014, 24, 10);
    m.append_polymesh(
        &lens_bezel,
        Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_x(PI * 0.5),
            Vec3::new(0.0, 0.59, 0.148),
        ),
        chrome,
        chrome_rm,
        BodyRegion::Torso,
    );
    let lens_glass = primitive_cylinder(0.062, 0.024, 20);
    m.append_polymesh(
        &lens_glass,
        Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_x(PI * 0.5),
            Vec3::new(0.0, 0.59, 0.142),
        ),
        visor_dark,
        [0.06, 0.25],
        BodyRegion::Torso,
    );
    let pupil = primitive_ico_sphere(0.036, 1);
    m.append_polymesh(
        &pupil,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 1.0, 0.45),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.59, 0.158),
        ),
        cyan_glow,
        glow_rm,
        BodyRegion::Torso,
    );

    // Dual springy antenna masts + glowing gold star-bobbles reaching exact 0.82 m!
    let mast = primitive_cylinder(0.008, 0.13, 10);
    let bobble = primitive_ico_sphere(0.024, 1);
    for side in [-1.0_f32, 1.0_f32] {
        let tilt = Quat::from_rotation_z(side * -0.22);
        m.append_polymesh(
            &mast,
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                tilt,
                Vec3::new(side * 0.075, 0.745, -0.01),
            ),
            chrome,
            chrome_rm,
            BodyRegion::Torso,
        );
        m.append_polymesh(
            &bobble,
            Mat4::from_translation(Vec3::new(side * 0.092, 0.796, -0.01)),
            gold_accent,
            [0.12, 0.88],
            BodyRegion::Torso,
        );
    }

    // Stubby articulated utility arms + magnetic clamps
    let arm_cyl = primitive_cylinder(0.026, 0.18, 12);
    let claw = primitive_torus(0.032, 0.010, 14, 8);
    for side in [-1.0_f32, 1.0_f32] {
        m.append_polymesh(
            &arm_cyl,
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_z(side * -0.35),
                Vec3::new(side * 0.245, 0.34, 0.02),
            ),
            teal,
            [0.24, 0.65],
            BodyRegion::Arm,
        );
        m.append_polymesh(
            &claw,
            Mat4::from_translation(Vec3::new(side * 0.28, 0.24, 0.04)),
            chrome,
            chrome_rm,
            BodyRegion::Hand,
        );
    }

    let normals = compute_smooth_normals(&m.positions, &m.indices);
    let positions: Vec<[f32; 3]> = m.positions.iter().map(|v| v.to_array()).collect();

    SynthesizedCharacterMesh {
        character_id: "chime01".into(),
        display_name: "Chime-01".into(),
        height_m: 0.82,
        positions,
        normals,
        colors: m.colors,
        roughness_metallic: m.roughness_metallic,
        indices: m.indices,
        jaw_open_deltas: m.jaw_deltas,
        smile_deltas: m.smile_deltas,
        hair_strand_count: 0,
        persona_identity_hash: fnv1a_64(b"starlight_chime01_polyamour_bot_v1"),
    }
}

/// Synthesizes **STATIC-9** — sleek `1.88 m` crimson-and-chrome HK-47-inspired assassin/roadie droid
/// using pure `foreplay-polyamour` primitives (0 Meshy credits).
#[must_use]
pub fn synthesize_static9_droid() -> SynthesizedCharacterMesh {
    let mut m = MeshAccum::new();
    let crimson = [0.74, 0.12, 0.16, 1.0];
    let gunmetal = [0.18, 0.20, 0.24, 1.0];
    let chrome = [0.86, 0.88, 0.93, 1.0];
    let amber_eye = [1.00, 0.58, 0.10, 1.0];

    let armor_rm = [0.22, 0.78];
    let gunmetal_rm = [0.34, 0.84];
    let chrome_rm = [0.12, 0.95];
    let eye_rm = [0.08, 0.15];

    // Sleek angular armored legs + hydraulic knees + mag-lock boots (y = 0.0..0.94 m)
    let boot = primitive_cube(0.14);
    let shin = primitive_cylinder(0.056, 0.44, 14);
    let knee = primitive_ico_sphere(0.068, 1);
    let thigh = primitive_cylinder(0.070, 0.44, 14);
    for side in [-1.0_f32, 1.0_f32] {
        let lx = side * 0.135;
        m.append_polymesh(
            &boot,
            Mat4::from_scale_rotation_translation(
                Vec3::new(0.95, 0.62, 1.75),
                Quat::IDENTITY,
                Vec3::new(lx, 0.044, 0.045),
            ),
            gunmetal,
            gunmetal_rm,
            BodyRegion::Foot,
        );
        m.append_polymesh(
            &shin,
            Mat4::from_translation(Vec3::new(lx, 0.30, 0.0)),
            crimson,
            armor_rm,
            BodyRegion::Leg,
        );
        m.append_polymesh(
            &knee,
            Mat4::from_translation(Vec3::new(lx, 0.52, 0.02)),
            chrome,
            chrome_rm,
            BodyRegion::Leg,
        );
        m.append_polymesh(
            &thigh,
            Mat4::from_translation(Vec3::new(lx, 0.74, 0.0)),
            crimson,
            armor_rm,
            BodyRegion::Leg,
        );
    }

    // Tactical narrow pelvis + hydraulic waist spine (y = 0.94..1.20 m)
    let pelvis = primitive_cube(0.24);
    m.append_polymesh(
        &pelvis,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.32, 0.58, 0.82),
            Quat::IDENTITY,
            Vec3::new(0.0, 0.98, 0.0),
        ),
        gunmetal,
        gunmetal_rm,
        BodyRegion::Torso,
    );
    let spine = primitive_cylinder(0.068, 0.22, 14);
    m.append_polymesh(
        &spine,
        Mat4::from_translation(Vec3::new(0.0, 1.14, 0.0)),
        chrome,
        chrome_rm,
        BodyRegion::Torso,
    );

    // Broad crimson armored chestplate + chrome acoustic amp vents (y = 1.24..1.58 m)
    let chest = primitive_cube(0.32);
    m.append_polymesh(
        &chest,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.42, 1.05, 0.78),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.40, 0.01),
        ),
        crimson,
        armor_rm,
        BodyRegion::Torso,
    );
    let core_ring = primitive_torus(0.064, 0.014, 18, 8);
    m.append_polymesh(
        &core_ring,
        Mat4::from_scale_rotation_translation(
            Vec3::ONE,
            Quat::from_rotation_x(PI * 0.5),
            Vec3::new(0.0, 1.43, 0.145),
        ),
        chrome,
        chrome_rm,
        BodyRegion::Torso,
    );
    let core_eye = primitive_ico_sphere(0.042, 1);
    m.append_polymesh(
        &core_eye,
        Mat4::from_translation(Vec3::new(0.0, 1.43, 0.14)),
        amber_eye,
        eye_rm,
        BodyRegion::Torso,
    );

    // Armored pauldrons + articulated hydraulic arms & manipulator claws
    let pauldron = primitive_cone(0.11, 0.16, 12);
    let upper_arm = primitive_cylinder(0.046, 0.34, 12);
    let elbow = primitive_ico_sphere(0.052, 1);
    let forearm = primitive_cylinder(0.042, 0.32, 12);
    let claw = primitive_cone(0.040, 0.10, 6);
    for side in [-1.0_f32, 1.0_f32] {
        m.append_polymesh(
            &pauldron,
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_z(side * -0.52),
                Vec3::new(side * 0.28, 1.54, 0.0),
            ),
            crimson,
            armor_rm,
            BodyRegion::Arm,
        );
        m.append_polymesh(
            &upper_arm,
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_z(side * -0.18),
                Vec3::new(side * 0.31, 1.33, 0.0),
            ),
            gunmetal,
            gunmetal_rm,
            BodyRegion::Arm,
        );
        m.append_polymesh(
            &elbow,
            Mat4::from_translation(Vec3::new(side * 0.34, 1.15, 0.01)),
            chrome,
            chrome_rm,
            BodyRegion::Arm,
        );
        m.append_polymesh(
            &forearm,
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_x(-0.18) * Quat::from_rotation_z(side * -0.10),
                Vec3::new(side * 0.36, 0.98, 0.04),
            ),
            crimson,
            armor_rm,
            BodyRegion::Arm,
        );
        m.append_polymesh(
            &claw,
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::from_rotation_x(PI),
                Vec3::new(side * 0.37, 0.80, 0.07),
            ),
            chrome,
            chrome_rm,
            BodyRegion::Hand,
        );
    }

    // Segmented neck + angular HK-47-inspired assassin skull + twin amber photoreceptors (y = 1.58..1.88 m)
    let neck = primitive_cylinder(0.044, 0.12, 12);
    m.append_polymesh(
        &neck,
        Mat4::from_translation(Vec3::new(0.0, 1.62, 0.01)),
        chrome,
        chrome_rm,
        BodyRegion::Torso,
    );
    let head = primitive_ico_sphere(0.115, 1);
    m.append_polymesh(
        &head,
        Mat4::from_scale_rotation_translation(
            Vec3::new(0.86, 1.12, 1.18),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.75, 0.02),
        ),
        crimson,
        armor_rm,
        BodyRegion::Torso,
    );
    let crest = primitive_cone(0.036, 0.11, 6);
    m.append_polymesh(
        &crest,
        Mat4::from_translation(Vec3::new(0.0, 1.835, 0.01)),
        chrome,
        chrome_rm,
        BodyRegion::Torso,
    );
    let visor_eye = primitive_cube(0.026);
    for side in [-1.0_f32, 1.0_f32] {
        m.append_polymesh(
            &visor_eye,
            Mat4::from_scale_rotation_translation(
                Vec3::new(1.45, 0.42, 0.60),
                Quat::from_rotation_z(side * -0.18),
                Vec3::new(side * 0.042, 1.76, 0.132),
            ),
            amber_eye,
            eye_rm,
            BodyRegion::Torso,
        );
    }

    let normals = compute_smooth_normals(&m.positions, &m.indices);
    let positions: Vec<[f32; 3]> = m.positions.iter().map(|v| v.to_array()).collect();

    SynthesizedCharacterMesh {
        character_id: "static9".into(),
        display_name: "STATIC-9".into(),
        height_m: 1.88,
        positions,
        normals,
        colors: m.colors,
        roughness_metallic: m.roughness_metallic,
        indices: m.indices,
        jaw_open_deltas: m.jaw_deltas,
        smile_deltas: m.smile_deltas,
        hair_strand_count: 0,
        persona_identity_hash: fnv1a_64(b"starlight_static9_polyamour_droid_v1"),
    }
}

/// Synthesizes **Aegis-11 (Pegas)** — sleek heavy companion mech silhouette scaled for deck/showcase.
#[must_use]
pub fn synthesize_pegas_mech() -> SynthesizedCharacterMesh {
    let mut m = MeshAccum::new();
    let pearl_armor = [0.88, 0.90, 0.95, 1.0];
    let cobalt = [0.16, 0.36, 0.78, 1.0];
    let gold = [0.96, 0.78, 0.24, 1.0];
    let scale = 11.4 / 2.28; // exact 11.4 m canonical mech height

    let torso = primitive_cube(0.85 * scale);
    m.append_polymesh(
        &torso,
        Mat4::from_scale_rotation_translation(
            Vec3::new(1.3, 1.0, 0.9),
            Quat::IDENTITY,
            Vec3::new(0.0, 1.45 * scale, 0.0),
        ),
        pearl_armor,
        [0.24, 0.75],
        BodyRegion::Torso,
    );
    let head = primitive_ico_sphere(0.24 * scale, 1);
    m.append_polymesh(
        &head,
        Mat4::from_translation(Vec3::new(0.0, 2.04 * scale, 0.06 * scale)),
        cobalt,
        [0.20, 0.80],
        BodyRegion::Torso,
    );
    let leg = primitive_cylinder(0.18 * scale, 1.15 * scale, 12);
    let arm = primitive_cylinder(0.14 * scale, 0.95 * scale, 12);
    for side in [-1.0_f32, 1.0_f32] {
        m.append_polymesh(
            &leg,
            Mat4::from_translation(Vec3::new(side * 0.32 * scale, 0.575 * scale, 0.0)),
            cobalt,
            [0.26, 0.78],
            BodyRegion::Leg,
        );
        m.append_polymesh(
            &arm,
            Mat4::from_translation(Vec3::new(side * 0.72 * scale, 1.38 * scale, 0.0)),
            gold,
            [0.18, 0.88],
            BodyRegion::Arm,
        );
    }

    let normals = compute_smooth_normals(&m.positions, &m.indices);
    let positions: Vec<[f32; 3]> = m.positions.iter().map(|v| v.to_array()).collect();

    SynthesizedCharacterMesh {
        character_id: "pegas".into(),
        display_name: "Aegis-11".into(),
        height_m: 11.4,
        positions,
        normals,
        colors: m.colors,
        roughness_metallic: m.roughness_metallic,
        indices: m.indices,
        jaw_open_deltas: m.jaw_deltas,
        smile_deltas: m.smile_deltas,
        hair_strand_count: 0,
        persona_identity_hash: fnv1a_64(b"starlight_aegis11_pegas_mech_v1"),
    }
}

// ============================================================================
// 4. Public Synthesis Entry Points & JSON Recipe Export
// ============================================================================

/// Synthesizes **Star Light (`jem`)** using live `foreplay-persona` (`PersonaBodySolver`,
/// `SkinComplexionParams`, `HairStrand` + `HairOpticsSheen`), signature chrome-trimmed outfit,
/// star-earring holo-emitters, pleated skirt, boots, and ARKit-52 `jawOpen` + `mouthSmile` deltas.
#[must_use]
pub fn synthesize_star_light_hero() -> SynthesizedCharacterMesh {
    synthesize_human_from_spec(&HUMAN_LEAD_SPECS[0])
}

/// Synthesizes any of the 10 human leads by public ID (`jem`, `jennifer`, `cassidy`, `nadia`,
/// `tessa`, `vesper`, `maren`, `lyra`, `rio`, `vane`) or roster codename alias (`jerrica`,
/// `kimber`, `aja`, `shana`, `pizzazz`, `roxy`, `stormer`, `andro`).
#[must_use]
pub fn synthesize_human_lead(id: &str) -> Option<SynthesizedCharacterMesh> {
    find_human_spec(id).map(synthesize_human_from_spec)
}

/// Synthesizes all **10 human leads** in canonical order.
#[must_use]
pub fn synthesize_all_10_human_leads() -> Vec<SynthesizedCharacterMesh> {
    HUMAN_LEAD_SPECS
        .iter()
        .map(synthesize_human_from_spec)
        .collect()
}

/// Synthesizes any procedural character in the Starlight core party (all 10 human leads +
/// `chime01`/`mutan` + `static9` + `pegas`/`aegis11`).
#[must_use]
pub fn synthesize_character(id: &str) -> Option<SynthesizedCharacterMesh> {
    if let Some(human) = synthesize_human_lead(id) {
        return Some(human);
    }
    match id.to_ascii_lowercase().as_str() {
        "chime01" | "mutan" => Some(synthesize_chime01_bot()),
        "static9" => Some(synthesize_static9_droid()),
        "pegas" | "aegis11" => Some(synthesize_pegas_mech()),
        _ => None,
    }
}

/// Produces a real, engine-readable JSON recipe document for any procedural persona/bot/mech asset
/// (`res://assets/personas/<id>.persona.json`, `.bot.json`, or `.mech.json`).
#[must_use]
pub fn persona_recipe_json(id: &str) -> Option<Value> {
    if let Some(spec) = find_human_spec(id) {
        let params = build_body_params(spec);
        return Some(json!({
            "schema": "foreplay.starlight.persona.v1",
            "generator": "starlight_kotor::persona_cast::synthesize_human_lead",
            "character_id": spec.id,
            "roster_alias": spec.roster_alias,
            "display_name": spec.display_name,
            "archetype": "HumanLead",
            "coord_frame": "GennyYUpPlusXLeft",
            "meshy_credits_spent": 0,
            "arkit52_lipsync_enabled": true,
            "persona_body_preset": spec.preset.display_name(),
            "persona_identity_hash": format!("{:016x}", params.identity_key()),
            "measurements_cm": {
                "height_cm": spec.height_cm,
                "chest_cm": spec.chest_cm,
                "waist_cm": spec.waist_cm,
                "hips_cm": spec.hips_cm,
                "inseam_cm": spec.inseam_cm,
                "shoulder_width_cm": spec.shoulder_width_cm,
                "arm_length_cm": spec.arm_length_cm
            },
            "skin_optics": {
                "melanin": spec.skin_melanin,
                "hemoglobin_flush": spec.skin_flush,
                "base_rgb": spec.skin_base_rgb,
                "eye_iris_rgb": spec.eye_iris_rgb
            },
            "hair_groom": {
                "strand_count": spec.hair_strand_target,
                "root_rgb": spec.hair_root_rgb,
                "tip_rgb": spec.hair_tip_rgb,
                "melanin": spec.hair_melanin
            },
            "outfit": {
                "jacket_rgb": spec.jacket_rgb,
                "accent_rgb": spec.accent_rgb,
                "bottom_rgb": spec.bottom_rgb,
                "boot_rgb": spec.boot_rgb,
                "star_earring_holo_emitters": spec.has_star_earrings
            }
        }));
    }
    match id.to_ascii_lowercase().as_str() {
        "chime01" | "mutan" => Some(json!({
            "schema": "foreplay.starlight.procedural_bot.v1",
            "generator": "starlight_kotor::persona_cast::synthesize_chime01_bot",
            "character_id": "chime01",
            "roster_alias": "mutan",
            "display_name": "Chime-01",
            "archetype": "MutanCompanionBot",
            "height_m": 0.82,
            "compact_height_m": 0.56,
            "coord_frame": "PersonaMeshyYUpMinusXLeft",
            "meshy_credits_spent": 0,
            "geometry_authority": "foreplay-polyamour"
        })),
        "static9" => Some(json!({
            "schema": "foreplay.starlight.procedural_bot.v1",
            "generator": "starlight_kotor::persona_cast::synthesize_static9_droid",
            "character_id": "static9",
            "roster_alias": "static9",
            "display_name": "STATIC-9",
            "archetype": "AssassinDroid",
            "height_m": 1.88,
            "coord_frame": "ForeplayYUpPlusXLeft",
            "meshy_credits_spent": 0,
            "geometry_authority": "foreplay-polyamour"
        })),
        "pegas" | "aegis11" => Some(json!({
            "schema": "foreplay.starlight.procedural_mech.v1",
            "generator": "starlight_kotor::persona_cast::synthesize_pegas_mech",
            "character_id": "pegas",
            "roster_alias": "aegis11",
            "display_name": "Aegis-11",
            "archetype": "HeavyMechCompanion",
            "height_m": 11.4,
            "coord_frame": "ForeplayYUpPlusXLeft",
            "meshy_credits_spent": 0,
            "geometry_authority": "foreplay-polyamour"
        })),
        _ => None,
    }
}

// ============================================================================
// 5. Fast Binary `.fpcache` (`FPCACHE1`) Cooked Mesh Cache (Zero JSON, < 25 ms!)
// ============================================================================

/// Fast binary `.fpcache` cooked mesh payload (replaces 600–900 ms uncompressed PNG GLB stalls).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CookedMeshCache {
    pub magic: [u8; 8],
    pub source_sha256_prefix: u64,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    pub albedo_width: u32,
    pub albedo_height: u32,
    pub albedo_rgba: Vec<u8>,
}

const FPCACHE_HEADER_BYTES: usize = 8 + 8 + 4 * 5; // 36 bytes

impl CookedMeshCache {
    /// Encodes this cooked mesh directly into a compact little-endian `FPCACHE1` binary buffer
    /// (zero JSON overhead, zero decompression on warm load).
    #[must_use]
    pub fn to_fast_bytes(&self) -> Vec<u8> {
        let v_count = self.positions.len();
        let i_count = self.indices.len();
        let total = FPCACHE_HEADER_BYTES
            + v_count * (12 + 12 + 8)
            + i_count * 4
            + self.albedo_rgba.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&self.magic);
        out.extend_from_slice(&self.source_sha256_prefix.to_le_bytes());
        out.extend_from_slice(&(v_count as u32).to_le_bytes());
        out.extend_from_slice(&(i_count as u32).to_le_bytes());
        out.extend_from_slice(&self.albedo_width.to_le_bytes());
        out.extend_from_slice(&self.albedo_height.to_le_bytes());
        out.extend_from_slice(&(self.albedo_rgba.len() as u32).to_le_bytes());

        #[cfg(all(target_endian = "little", any(feature = "interactive", test)))]
        {
            out.extend_from_slice(bytemuck::cast_slice(&self.positions));
            out.extend_from_slice(bytemuck::cast_slice(&self.normals));
            out.extend_from_slice(bytemuck::cast_slice(&self.uvs));
            out.extend_from_slice(bytemuck::cast_slice(&self.indices));
        }
        #[cfg(not(all(target_endian = "little", any(feature = "interactive", test))))]
        {
            for p in &self.positions {
                out.extend_from_slice(&p[0].to_le_bytes());
                out.extend_from_slice(&p[1].to_le_bytes());
                out.extend_from_slice(&p[2].to_le_bytes());
            }
            for n in &self.normals {
                out.extend_from_slice(&n[0].to_le_bytes());
                out.extend_from_slice(&n[1].to_le_bytes());
                out.extend_from_slice(&n[2].to_le_bytes());
            }
            for uv in &self.uvs {
                out.extend_from_slice(&uv[0].to_le_bytes());
                out.extend_from_slice(&uv[1].to_le_bytes());
            }
            for &idx in &self.indices {
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.albedo_rgba);
        out
    }

    /// Decodes a binary `FPCACHE1` payload directly into [`CookedMeshCache`].
    pub fn from_fast_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < FPCACHE_HEADER_BYTES {
            return Err(format!(
                "truncated .fpcache header: {} < {FPCACHE_HEADER_BYTES} bytes",
                bytes.len()
            ));
        }
        let magic: [u8; 8] = bytes[0..8]
            .try_into()
            .map_err(|_| "failed to read .fpcache magic".to_string())?;
        if magic != FPCACHE_MAGIC {
            return Err(format!(
                "invalid .fpcache magic {:?} (expected {:?})",
                magic, FPCACHE_MAGIC
            ));
        }
        let source_sha256_prefix = u64::from_le_bytes(
            bytes[8..16]
                .try_into()
                .map_err(|_| "invalid sha256 prefix".to_string())?,
        );
        let v_count = read_u32_le(bytes, 16)? as usize;
        let i_count = read_u32_le(bytes, 20)? as usize;
        let albedo_width = read_u32_le(bytes, 24)?;
        let albedo_height = read_u32_le(bytes, 28)?;
        let rgba_len = read_u32_le(bytes, 32)? as usize;

        let pos_bytes = v_count
            .checked_mul(12)
            .ok_or_else(|| "vertex position byte count overflow".to_string())?;
        let norm_bytes = v_count
            .checked_mul(12)
            .ok_or_else(|| "vertex normal byte count overflow".to_string())?;
        let uv_bytes = v_count
            .checked_mul(8)
            .ok_or_else(|| "vertex uv byte count overflow".to_string())?;
        let idx_bytes = i_count
            .checked_mul(4)
            .ok_or_else(|| "index byte count overflow".to_string())?;

        let expected_total = FPCACHE_HEADER_BYTES
            .checked_add(pos_bytes)
            .and_then(|x| x.checked_add(norm_bytes))
            .and_then(|x| x.checked_add(uv_bytes))
            .and_then(|x| x.checked_add(idx_bytes))
            .and_then(|x| x.checked_add(rgba_len))
            .ok_or_else(|| ".fpcache payload size overflow".to_string())?;

        if bytes.len() < expected_total {
            return Err(format!(
                "truncated .fpcache payload: need {expected_total} bytes, got {}",
                bytes.len()
            ));
        }

        let mut cursor = FPCACHE_HEADER_BYTES;
        let positions = read_vec3_slice(&bytes[cursor..cursor + pos_bytes]);
        cursor += pos_bytes;
        let normals = read_vec3_slice(&bytes[cursor..cursor + norm_bytes]);
        cursor += norm_bytes;
        let uvs = read_vec2_slice(&bytes[cursor..cursor + uv_bytes]);
        cursor += uv_bytes;
        let indices = read_u32_slice(&bytes[cursor..cursor + idx_bytes]);
        cursor += idx_bytes;
        let albedo_rgba = bytes[cursor..cursor + rgba_len].to_vec();

        Ok(Self {
            magic,
            source_sha256_prefix,
            positions,
            normals,
            uvs,
            indices,
            albedo_width,
            albedo_height,
            albedo_rgba,
        })
    }

    /// Writes this cooked cache to `cache_path` in compact binary `FPCACHE1` format.
    pub fn save_fast(&self, cache_path: impl AsRef<Path>) -> Result<(), String> {
        let path = cache_path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed creating cache dir `{}`: {e}", parent.display()))?;
        }
        let encoded = self.to_fast_bytes();
        fs::write(path, encoded)
            .map_err(|e| format!("failed writing .fpcache `{}`: {e}", path.display()))
    }

    /// Loads a binary `FPCACHE1` file from disk in `< 25 ms` (zero PNG/JSON overhead).
    pub fn load_fast(cache_path: impl AsRef<Path>) -> Result<Self, String> {
        let path = cache_path.as_ref();
        let bytes = fs::read(path)
            .map_err(|e| format!("failed reading .fpcache `{}`: {e}", path.display()))?;
        Self::from_fast_bytes(&bytes)
    }

    /// Cooks a `.glb` file into a fast binary `.fpcache` at `cache_path`, reusing an existing
    /// warm cache immediately if its `FPCACHE1` header & `source_sha256_prefix` match.
    ///
    /// Oversized embedded 4K PNG/JPEG textures are downsampled cleanly to `<= 1024×1024` RGBA8
    /// so warm GPU upload reloads complete in `< 25 ms`.
    pub fn cook_from_glb_path(
        glb_path: impl AsRef<Path>,
        cache_path: impl AsRef<Path>,
    ) -> Result<Self, String> {
        let glb_path = glb_path.as_ref();
        let cache_path = cache_path.as_ref();

        let glb_bytes = fs::read(glb_path)
            .map_err(|e| format!("failed reading GLB `{}`: {e}", glb_path.display()))?;
        let sha_prefix = sha256_prefix_u64(&glb_bytes);

        // Fast warm-cache hit path: verify 16-byte prefix before reading/re-cooking GLB.
        if cache_path.is_file()
            && let Ok(existing_bytes) = fs::read(cache_path)
            && existing_bytes.len() >= FPCACHE_HEADER_BYTES
            && existing_bytes[0..8] == FPCACHE_MAGIC
            && existing_bytes[8..16] == sha_prefix.to_le_bytes()
            && let Ok(loaded) = Self::from_fast_bytes(&existing_bytes)
        {
            return Ok(loaded);
        }

        let asset = load_glb_or_gltf_bytes(&glb_bytes)
            .map_err(|e| format!("load_glb_or_gltf_bytes failed for `{}`: {e}", glb_path.display()))?;
        let world_mats = asset.compute_node_world_matrices();

        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        let mut emit_mesh_with_mat = |mesh_idx: usize, world_mat: Mat4| {
            let Some(mesh) = asset.meshes.get(mesh_idx) else {
                return;
            };
            let normal_mat = Mat3::from_mat4(world_mat).inverse().transpose();
            for prim in &mesh.primitives {
                let base_v = positions.len() as u32;
                let v_count = prim.positions.len();
                for i in 0..v_count {
                    let wp = world_mat.transform_point3(Vec3::from_array(prim.positions[i]));
                    positions.push(wp.to_array());
                    let wn = if let Some(&n) = prim.normals.get(i) {
                        (normal_mat * Vec3::from_array(n)).normalize_or(Vec3::Y)
                    } else {
                        Vec3::Y
                    };
                    normals.push(wn.to_array());
                    uvs.push(prim.uvs.get(i).copied().unwrap_or([0.0, 0.0]));
                }
                let raw_idx: Vec<u32> = match &prim.indices {
                    Some(ix) => ix.clone(),
                    None => (0..v_count as u32).collect(),
                };
                match prim.mode {
                    GlbPrimitiveMode::Triangles => {
                        for tri in raw_idx.chunks_exact(3) {
                            indices.push(base_v + tri[0]);
                            indices.push(base_v + tri[1]);
                            indices.push(base_v + tri[2]);
                        }
                    }
                    GlbPrimitiveMode::TriangleStrip => {
                        for k in 0..raw_idx.len().saturating_sub(2) {
                            if k % 2 == 0 {
                                indices.push(base_v + raw_idx[k]);
                                indices.push(base_v + raw_idx[k + 1]);
                                indices.push(base_v + raw_idx[k + 2]);
                            } else {
                                indices.push(base_v + raw_idx[k + 1]);
                                indices.push(base_v + raw_idx[k]);
                                indices.push(base_v + raw_idx[k + 2]);
                            }
                        }
                    }
                    GlbPrimitiveMode::TriangleFan => {
                        for k in 1..raw_idx.len().saturating_sub(1) {
                            indices.push(base_v + raw_idx[0]);
                            indices.push(base_v + raw_idx[k]);
                            indices.push(base_v + raw_idx[k + 1]);
                        }
                    }
                    _ => {}
                }
            }
        };

        let mut emitted_any = false;
        for (node_idx, node) in asset.nodes.iter().enumerate() {
            if let Some(mesh_idx) = node.mesh_index {
                let mat = world_mats.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
                emit_mesh_with_mat(mesh_idx, mat);
                emitted_any = true;
            }
        }
        if !emitted_any {
            for mesh_idx in 0..asset.meshes.len() {
                emit_mesh_with_mat(mesh_idx, Mat4::IDENTITY);
            }
        }

        // Kintsugi 0.01x Blender/Mixamo armature scale guard: restore centimeter-scaled
        // character GLBs (e.g. mutan.glb 0.0082m -> 0.8225m, tekkajem 0.0163m -> 1.63m,
        // pegas 0.0207m -> 2.074m) cleanly back to canonical meters.
        if !positions.is_empty() {
            let mut min_p = Vec3::splat(f32::INFINITY);
            let mut max_p = Vec3::splat(f32::NEG_INFINITY);
            for p in &positions {
                let v = Vec3::from_array(*p);
                min_p = min_p.min(v);
                max_p = max_p.max(v);
            }
            let span_y = max_p.y - min_p.y;
            let max_span = (max_p - min_p).max_element();
            if span_y > 1e-4 && max_span < 0.08 {
                for p in &mut positions {
                    p[0] *= 100.0;
                    p[1] *= 100.0;
                    p[2] *= 100.0;
                }
            }
        }

        let fallback_rgba = asset
            .materials
            .first()
            .map(|m| {
                [
                    (m.base_color_factor[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (m.base_color_factor[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (m.base_color_factor[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                    (m.base_color_factor[3].clamp(0.0, 1.0) * 255.0).round() as u8,
                ]
            })
            .unwrap_or([210, 214, 224, 255]);

        let (albedo_width, albedo_height, albedo_rgba) =
            extract_and_downsample_glb_albedo(&glb_bytes, fallback_rgba);

        let cooked = Self {
            magic: FPCACHE_MAGIC,
            source_sha256_prefix: sha_prefix,
            positions,
            normals,
            uvs,
            indices,
            albedo_width,
            albedo_height,
            albedo_rgba,
        };
        cooked.save_fast(cache_path)?;
        Ok(cooked)
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("truncated u32 at offset {offset}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_vec3_slice(slice: &[u8]) -> Vec<[f32; 3]> {
    #[cfg(all(target_endian = "little", any(feature = "interactive", test)))]
    {
        bytemuck::pod_collect_to_vec(slice)
    }
    #[cfg(not(all(target_endian = "little", any(feature = "interactive", test))))]
    {
        let mut out = Vec::with_capacity(slice.len() / 12);
        for c in slice.chunks_exact(12) {
            out.push([
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                f32::from_le_bytes([c[8], c[9], c[10], c[11]]),
            ]);
        }
        out
    }
}

fn read_vec2_slice(slice: &[u8]) -> Vec<[f32; 2]> {
    #[cfg(all(target_endian = "little", any(feature = "interactive", test)))]
    {
        bytemuck::pod_collect_to_vec(slice)
    }
    #[cfg(not(all(target_endian = "little", any(feature = "interactive", test))))]
    {
        let mut out = Vec::with_capacity(slice.len() / 8);
        for c in slice.chunks_exact(8) {
            out.push([
                f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
            ]);
        }
        out
    }
}

fn read_u32_slice(slice: &[u8]) -> Vec<u32> {
    #[cfg(all(target_endian = "little", any(feature = "interactive", test)))]
    {
        bytemuck::pod_collect_to_vec(slice)
    }
    #[cfg(not(all(target_endian = "little", any(feature = "interactive", test))))]
    {
        let mut out = Vec::with_capacity(slice.len() / 4);
        for c in slice.chunks_exact(4) {
            out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        out
    }
}

fn extract_glb_embedded_base_color_bytes(glb_bytes: &[u8]) -> Option<&[u8]> {
    if glb_bytes.len() < 20 || &glb_bytes[0..4] != b"glTF" {
        return None;
    }
    let c0_len = u32::from_le_bytes([glb_bytes[12], glb_bytes[13], glb_bytes[14], glb_bytes[15]])
        as usize;
    if &glb_bytes[16..20] != b"JSON" || 20 + c0_len > glb_bytes.len() {
        return None;
    }
    let json: Value = serde_json::from_slice(&glb_bytes[20..20 + c0_len]).ok()?;
    let bin_offset = 20 + c0_len;
    if bin_offset + 8 > glb_bytes.len() || &glb_bytes[bin_offset + 4..bin_offset + 8] != b"BIN\0" {
        return None;
    }
    let bin_len = u32::from_le_bytes([
        glb_bytes[bin_offset],
        glb_bytes[bin_offset + 1],
        glb_bytes[bin_offset + 2],
        glb_bytes[bin_offset + 3],
    ]) as usize;
    let bin_start = bin_offset + 8;
    let bin = glb_bytes.get(bin_start..(bin_start + bin_len).min(glb_bytes.len()))?;

    let tex_index = json
        .get("materials")
        .and_then(Value::as_array)
        .and_then(|mats| {
            mats.iter().find_map(|m| {
                m.get("pbrMetallicRoughness")
                    .and_then(|p| p.get("baseColorTexture"))
                    .and_then(|t| t.get("index"))
                    .and_then(Value::as_u64)
            })
        })? as usize;
    let img_idx = json
        .get("textures")?
        .as_array()?
        .get(tex_index)?
        .get("source")?
        .as_u64()? as usize;
    let bv_idx = json
        .get("images")?
        .as_array()?
        .get(img_idx)?
        .get("bufferView")?
        .as_u64()? as usize;
    let bv = json.get("bufferViews")?.as_array()?.get(bv_idx)?;
    let byte_offset = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let byte_length = bv.get("byteLength")?.as_u64()? as usize;
    bin.get(byte_offset..byte_offset.checked_add(byte_length)?)
}

/// Box-downsamples an RGBA8 image cleanly so both width & height are `<= max_dim`.
#[cfg(any(feature = "interactive", test))]
fn downsample_rgba8_to_max(
    src_w: u32,
    src_h: u32,
    src: &[u8],
    max_dim: u32,
) -> (u32, u32, Vec<u8>) {
    if src_w <= max_dim && src_h <= max_dim {
        return (src_w, src_h, src.to_vec());
    }
    let scale = (max_dim as f32 / src_w.max(src_h) as f32).min(1.0);
    let dst_w = ((src_w as f32 * scale).round() as u32).clamp(1, max_dim);
    let dst_h = ((src_h as f32 * scale).round() as u32).clamp(1, max_dim);
    let mut dst = vec![0u8; (dst_w * dst_h * 4) as usize];

    for dy in 0..dst_h {
        let y0 = (dy as u64 * src_h as u64 / dst_h as u64) as u32;
        let y1 = (((dy + 1) as u64 * src_h as u64 / dst_h as u64) as u32)
            .max(y0 + 1)
            .min(src_h);
        for dx in 0..dst_w {
            let x0 = (dx as u64 * src_w as u64 / dst_w as u64) as u32;
            let x1 = (((dx + 1) as u64 * src_w as u64 / dst_w as u64) as u32)
                .max(x0 + 1)
                .min(src_w);
            let mut sum = [0u64; 4];
            let mut count = 0u64;
            for sy in y0..y1 {
                let row = (sy * src_w) as usize;
                for sx in x0..x1 {
                    let off = (row + sx as usize) * 4;
                    sum[0] += u64::from(src[off]);
                    sum[1] += u64::from(src[off + 1]);
                    sum[2] += u64::from(src[off + 2]);
                    sum[3] += u64::from(src[off + 3]);
                    count += 1;
                }
            }
            let out_off = ((dy * dst_w + dx) * 4) as usize;
            let div = count.max(1);
            dst[out_off] = (sum[0] / div) as u8;
            dst[out_off + 1] = (sum[1] / div) as u8;
            dst[out_off + 2] = (sum[2] / div) as u8;
            dst[out_off + 3] = (sum[3] / div) as u8;
        }
    }
    (dst_w, dst_h, dst)
}

#[cfg(any(feature = "interactive", test))]
fn extract_and_downsample_glb_albedo(
    glb_bytes: &[u8],
    fallback_rgba: [u8; 4],
) -> (u32, u32, Vec<u8>) {
    if let Some(img_bytes) = extract_glb_embedded_base_color_bytes(glb_bytes)
        && let Ok(dyn_img) = image::load_from_memory(img_bytes)
    {
        let rgba = dyn_img.to_rgba8();
        return downsample_rgba8_to_max(
            rgba.width(),
            rgba.height(),
            rgba.as_raw(),
            FPCACHE_MAX_TEXTURE_DIM,
        );
    }
    solid_4x4_rgba(fallback_rgba)
}

#[cfg(not(any(feature = "interactive", test)))]
fn extract_and_downsample_glb_albedo(
    glb_bytes: &[u8],
    fallback_rgba: [u8; 4],
) -> (u32, u32, Vec<u8>) {
    let _ = extract_glb_embedded_base_color_bytes(glb_bytes);
    solid_4x4_rgba(fallback_rgba)
}

fn solid_4x4_rgba(pixel: [u8; 4]) -> (u32, u32, Vec<u8>) {
    let mut buf = Vec::with_capacity(4 * 4 * 4);
    for _ in 0..16 {
        buf.extend_from_slice(&pixel);
    }
    (4, 4, buf)
}

/// Compact pure-Rust SHA-256 returning the big-endian 64-bit prefix (`H0 || H1`).
fn sha256_prefix_u64(data: &[u8]) -> u64 {
    const K: [u32; 64] = [
        0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
        0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
        0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
        0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
        0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
        0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
        0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
        0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
        0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let process_block = |block: &[u8; 64], h: &mut [u32; 8]| {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let o = i * 4;
            w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    };

    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let block: &[u8; 64] = chunk.try_into().expect("64-byte chunk");
        process_block(block, &mut h);
    }

    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let total_tail_len = if rem.len() + 1 + 8 <= 64 { 64 } else { 128 };
    tail[total_tail_len - 8..total_tail_len].copy_from_slice(&bit_len.to_be_bytes());
    let b0: &[u8; 64] = tail[0..64].try_into().expect("first tail block");
    process_block(b0, &mut h);
    if total_tail_len == 128 {
        let b1: &[u8; 64] = tail[64..128].try_into().expect("second tail block");
        process_block(b1, &mut h);
    }

    (u64::from(h[0]) << 32) | u64::from(h[1])
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ============================================================================
// 6. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::time::Instant;

    #[test]
    fn star_light_hero_uses_foreplay_persona_with_groom_outfit_and_live_arkit52_lipsync() {
        let jem = synthesize_star_light_hero();
        jem.validate_integrity()
            .expect("Star Light mesh must pass full geometry integrity check");

        assert_eq!(jem.character_id, "jem");
        assert_eq!(jem.display_name, "Star Light");
        assert!((jem.height_m - 1.72).abs() < 0.08, "height_m={}", jem.height_m);
        assert!(
            jem.hair_strand_count >= 120,
            "expected >= 120 hair strands, got {}",
            jem.hair_strand_count
        );
        assert_ne!(jem.persona_identity_hash, 0);
        assert!(jem.triangle_count() >= 4_000, "expected high-craft mesh, got {} tris", jem.triangle_count());

        // Verify ARKit-52 jaw_open + smile visibly deform the lower face for live lip-sync!
        let max_jaw = jem.max_jaw_open_displacement_m();
        let max_smile = jem.max_smile_displacement_m();
        assert!(max_jaw > 0.010, "expected visible jaw_open delta > 1 cm, got {max_jaw:.4} m");
        assert!(max_smile > 0.004, "expected visible smile delta > 4 mm, got {max_smile:.4} m");

        let neutral = jem.evaluate_facial_pose(0.0, 0.0);
        let speaking = jem.evaluate_facial_pose(0.8, 0.5);
        assert_eq!(neutral, jem.positions);
        let moved_verts = neutral
            .iter()
            .zip(speaking.iter())
            .filter(|(a, b)| Vec3::from_array(**a).distance(Vec3::from_array(**b)) > 0.002)
            .count();
        assert!(
            moved_verts >= 20,
            "evaluate_facial_pose(0.8, 0.5) must visibly open jaw & pull smile ({moved_verts} vertices moved)"
        );

        // Verify per-vertex metallic chrome trim (earrings, belt, pauldrons, boot trim) exists!
        let metallic_verts = jem
            .roughness_metallic
            .iter()
            .filter(|rm| rm[1] >= 0.80)
            .count();
        assert!(metallic_verts >= 40, "expected metallic chrome trim vertices, got {metallic_verts}");
    }

    #[test]
    fn all_10_human_leads_have_unique_persona_identities_hair_grooms_and_arkit52() {
        let leads = synthesize_all_10_human_leads();
        assert_eq!(leads.len(), 10);

        let mut hashes = BTreeSet::new();
        for mesh in &leads {
            mesh.validate_integrity()
                .unwrap_or_else(|e| panic!("lead `{}` failed integrity: {e}", mesh.character_id));
            assert!(
                mesh.hair_strand_count >= 120,
                "lead `{}` hair_strand_count={} < 120",
                mesh.character_id,
                mesh.hair_strand_count
            );
            assert!(
                mesh.max_jaw_open_displacement_m() > 0.008,
                "lead `{}` missing ARKit-52 jawOpen deltas",
                mesh.character_id
            );
            assert!(
                mesh.max_smile_displacement_m() > 0.003,
                "lead `{}` missing ARKit-52 mouthSmile deltas",
                mesh.character_id
            );
            assert!(
                hashes.insert(mesh.persona_identity_hash),
                "lead `{}` collided persona_identity_hash",
                mesh.character_id
            );
        }

        // Verify roster codename aliases resolve cleanly too!
        assert_eq!(synthesize_human_lead("jerrica").unwrap().character_id, "jennifer");
        assert_eq!(synthesize_human_lead("kimber").unwrap().character_id, "cassidy");
        assert_eq!(synthesize_human_lead("aja").unwrap().character_id, "nadia");
        assert_eq!(synthesize_human_lead("shana").unwrap().character_id, "tessa");
        assert_eq!(synthesize_human_lead("pizzazz").unwrap().character_id, "vesper");
        assert_eq!(synthesize_human_lead("roxy").unwrap().character_id, "maren");
        assert_eq!(synthesize_human_lead("stormer").unwrap().character_id, "lyra");
        assert_eq!(synthesize_human_lead("andro").unwrap().character_id, "vane");
    }

    #[test]
    fn procedural_polyamour_buddy_bots_chime01_static9_and_pegas_validate_cleanly() {
        let chime = synthesize_chime01_bot();
        chime.validate_integrity().expect("Chime-01 mesh valid");
        assert_eq!(chime.character_id, "chime01");
        assert!((chime.height_m - 0.82).abs() < 1e-4);
        assert!(chime.triangle_count() >= 500);

        let static9 = synthesize_static9_droid();
        static9.validate_integrity().expect("STATIC-9 mesh valid");
        assert_eq!(static9.character_id, "static9");
        assert!((static9.height_m - 1.88).abs() < 1e-4);
        assert!(static9.triangle_count() >= 400);

        let pegas = synthesize_pegas_mech();
        pegas.validate_integrity().expect("Aegis-11/Pegas mesh valid");
        assert_eq!(pegas.character_id, "pegas");
        assert!((pegas.height_m - 11.4).abs() < 1e-3);
    }

    #[test]
    fn cooked_mesh_cache_binary_roundtrip_and_fast_warm_load_under_25ms() {
        let temp_dir = std::env::temp_dir().join("starlight_fpcache_test");
        fs::create_dir_all(&temp_dir).unwrap();

        // 1. Verify synthetic 30k-vertex + 1024x1024 RGBA8 round-trip integrity & < 25 ms load.
        let v_count = 12_000usize;
        let i_count = 36_000usize;
        let synth = CookedMeshCache {
            magic: FPCACHE_MAGIC,
            source_sha256_prefix: 0xDEAD_BEEF_CAFE_BABE,
            positions: (0..v_count)
                .map(|i| [i as f32 * 0.001, (i % 100) as f32 * 0.01, -0.5])
                .collect(),
            normals: vec![[0.0, 1.0, 0.0]; v_count],
            uvs: vec![[0.5, 0.5]; v_count],
            indices: (0..i_count as u32).map(|i| i % v_count as u32).collect(),
            albedo_width: 1024,
            albedo_height: 1024,
            albedo_rgba: vec![0x9A; 1024 * 1024 * 4],
        };
        let cache_file = temp_dir.join("synth_1024.fpcache");
        synth.save_fast(&cache_file).expect("save synth .fpcache");

        let t0 = Instant::now();
        let reloaded = CookedMeshCache::load_fast(&cache_file).expect("load synth .fpcache");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        println!(
            "  [fpcache] synth_1024 warm load: {:.2} ms ({} verts, {} tris, {}x{} RGBA8)",
            elapsed_ms,
            reloaded.positions.len(),
            reloaded.indices.len() / 3,
            reloaded.albedo_width,
            reloaded.albedo_height
        );
        assert_eq!(reloaded, synth, "FPCACHE1 binary round-trip must be bit-exact");
        assert!(
            elapsed_ms < 25.0,
            "warm .fpcache load took {elapsed_ms:.2} ms (target < 25 ms)"
        );

        // 2. If the real Platinum Dove exterior GLB is present on disk, cook + warm-reload it too!
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dove_glb = manifest_dir.join("assets/ships/platinum_dove_exterior.glb");
        if dove_glb.is_file() {
            let dove_cache = temp_dir.join("platinum_dove_exterior.fpcache");
            let _ = fs::remove_file(&dove_cache);
            let cooked = CookedMeshCache::cook_from_glb_path(&dove_glb, &dove_cache)
                .expect("cook platinum_dove_exterior.glb");
            assert_eq!(cooked.magic, FPCACHE_MAGIC);
            assert!(!cooked.positions.is_empty());
            assert!(!cooked.indices.is_empty());
            assert!(cooked.albedo_width <= FPCACHE_MAX_TEXTURE_DIM);
            assert!(cooked.albedo_height <= FPCACHE_MAX_TEXTURE_DIM);
            assert_eq!(
                cooked.albedo_rgba.len(),
                (cooked.albedo_width * cooked.albedo_height * 4) as usize
            );

            let t_warm = Instant::now();
            let warm = CookedMeshCache::load_fast(&dove_cache).expect("warm load dove .fpcache");
            let warm_ms = t_warm.elapsed().as_secs_f64() * 1_000.0;
            println!(
                "  [fpcache] platinum_dove_exterior warm load: {:.2} ms ({} verts, {} tris, {}x{} RGBA8)",
                warm_ms,
                warm.positions.len(),
                warm.indices.len() / 3,
                warm.albedo_width,
                warm.albedo_height
            );
            assert_eq!(warm, cooked);
            assert!(
                warm_ms < 25.0,
                "warm load of cooked platinum_dove_exterior.fpcache took {warm_ms:.2} ms (target < 25 ms)"
            );
        }

        let _ = fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn all_persona_meshes_have_outward_ccw_normals() {
        let leads = synthesize_all_10_human_leads();
        assert_eq!(leads.len(), 10);

        for mesh in &leads {
            let h = mesh.height_m;
            let head_center = Vec3::new(0.0, h * 0.922, 0.012);
            let mut total_tris = 0usize;
            let mut outward_tris = 0usize;
            let mut vertex_norm_consistent = 0usize;

            for tri in mesh.indices.chunks_exact(3) {
                let (ia, ib, ic) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let a = Vec3::from_array(mesh.positions[ia]);
                let b = Vec3::from_array(mesh.positions[ib]);
                let c = Vec3::from_array(mesh.positions[ic]);
                let face_n = (b - a).cross(c - a);
                if face_n.length_squared() < 1e-12 {
                    continue;
                }
                let face_n = face_n.normalize();
                let centroid = (a + b + c) / 3.0;
                total_tris += 1;

                // Determine local anatomical limb/body centerline for radial outward check
                let local_center = if centroid.y > h * 0.865 {
                    head_center
                } else if centroid.x.abs() > 0.205 && centroid.z > -0.045 {
                    // Arm / articulated hand centerline along heroic A-pose (arms/hands extend down to ~0.37*h)
                    let shoulder_y = h * 0.785;
                    let arm_drop = h * 0.355;
                    let t = ((shoulder_y - centroid.y) / arm_drop).clamp(0.0, 1.0);
                    let arm_x = centroid.x.signum() * (0.188 + t * 0.155);
                    let arm_z = t * 0.052;
                    let cy = centroid.y.clamp(shoulder_y - arm_drop * 1.12, shoulder_y - 0.01);
                    Vec3::new(arm_x, cy, arm_z)
                } else if centroid.y < h * 0.415 && centroid.x.abs() > 0.02 {
                    let leg_x = centroid.x.signum() * 0.105;
                    let cy = centroid.y.clamp(h * 0.025, h * 0.41);
                    Vec3::new(leg_x, cy, 0.012)
                } else {
                    let cy = centroid.y.clamp(h * 0.49, h * 0.855);
                    Vec3::new(0.0, cy, 0.0)
                };

                let radial = centroid - local_center;
                if face_n.dot(radial) > 0.0 {
                    outward_tris += 1;
                }
                let avg_vn = (Vec3::from_array(mesh.normals[ia])
                    + Vec3::from_array(mesh.normals[ib])
                    + Vec3::from_array(mesh.normals[ic]))
                .normalize_or(Vec3::Y);
                if face_n.dot(avg_vn) > 0.0 {
                    vertex_norm_consistent += 1;
                }
            }

            let outward_pct = (outward_tris as f64 / total_tris.max(1) as f64) * 100.0;
            let vn_pct = (vertex_norm_consistent as f64 / total_tris.max(1) as f64) * 100.0;
            println!(
                "  [outward-ccw] {:<10} tris={:<5} outward={:.2}% ({}/{}) vn_consistent={:.2}%",
                mesh.character_id, total_tris, outward_pct, outward_tris, total_tris, vn_pct
            );
            assert!(
                outward_pct > 95.0,
                "lead `{}` outward CCW ratio {:.2}% <= 95.0% ({}/{})",
                mesh.character_id,
                outward_pct,
                outward_tris,
                total_tris
            );
            assert!(
                vn_pct > 98.0,
                "lead `{}` vertex-normal consistency {:.2}% <= 98.0%",
                mesh.character_id,
                vn_pct
            );
        }

        // Verify Star Light's ARKit-52 speaking pose (0.65, 0.45) produces an unmistakable open
        // mouth drop (> 10 mm downward displacement) and proud eye irises on +Z front face.
        let jem = synthesize_star_light_hero();
        let speaking = jem.evaluate_facial_pose(0.65, 0.45);
        let max_down_drop = jem
            .positions
            .iter()
            .zip(speaking.iter())
            .map(|(rest, pose)| rest[1] - pose[1])
            .fold(0.0_f32, f32::max);
        assert!(
            max_down_drop > 0.010,
            "evaluate_facial_pose(0.65, 0.45) must open lower lip/jaw by > 10 mm (got {:.2} mm)",
            max_down_drop * 1000.0
        );
    }
}
