// SPDX-License-Identifier: GPL-3.0-only

//! Biological body workbench state for Super Persona Studio:
//! - Mirror/asymmetric bilateral controls for all 17 [`Muscle`] groups,
//!   13 bilateral [`FatPad`]s, 15 [`Bone`]s, plus `tone`, `brawn`, and `flesh`,
//!   building a live [`BodyLayers`] value directly.
//! - S3 [`BodyArchetype::ALL`] (10 archetypes), S3 [`VoluntaryFlex`] presets,
//!   pose presets, per-muscle voluntary flex sliders (`0..=1`), vascular pump,
//!   unified 8-region S3 [`SoftTissueRegion`] / [`SoftTissueProfile`] dynamics
//!   (`Chest`, `Belly`, `Flanks`, `Glutes`, `Thighs`, `UpperArms`, `Calves`,
//!   `Cheeks`), and interactive jiggle poke impulses.
//! - Safe Tripo / 3D-scan import & bake command builder targeting
//!   `scripts/people/fit_body.py` via explicit validated `argv` (zero shell
//!   interpolation).

use std::path::Path;
use std::process::Command;

use egui::{RichText, Ui};
use foreplay_people::body_layers::{BONES, BodyLayers, Bone, FAT_PADS, FatPad, MUSCLES, Muscle};
use foreplay_people::{Flex, JiggleControls, MUSCLE_GROUPS, Motion, Person, PersonError, PersonRecipe};
pub use foreplay_people::{
    BodyArchetype, SOFT_TISSUE_REGIONS, SoftTissueProfile, SoftTissueRegion,
    SoftTissueRegionControl, VoluntaryFlex,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use crate::theme::{CHROMA_CYAN_2D, CHROMA_MAGENTA_AI, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL};

mod serde_soft_tissue_region {
    use super::*;

    pub fn serialize<S: Serializer>(
        region: &SoftTissueRegion,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(region.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<SoftTissueRegion, D::Error> {
        let s = String::deserialize(deserializer)?;
        SoftTissueRegion::from_name(&s)
            .ok_or_else(|| D::Error::custom(format!("unknown SoftTissueRegion '{s}'")))
    }
}

mod serde_body_archetype {
    use super::*;

    pub fn serialize<S: Serializer>(
        arch: &BodyArchetype,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(arch.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BodyArchetype, D::Error> {
        let s = String::deserialize(deserializer)?;
        BodyArchetype::ALL
            .into_iter()
            .find(|a| a.name() == s)
            .ok_or_else(|| D::Error::custom(format!("unknown BodyArchetype '{s}'")))
    }
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// Baseline damping ratio matching `foreplay_people::jiggle` and avoiding
/// quadratic damping scaling when combined with `SoftTissueProfile`.
const DEFAULT_REGIONAL_DAMPING: f32 = 0.30;

fn fnv_u64(state: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *state ^= u64::from(byte);
        *state = state.wrapping_mul(FNV_PRIME);
    }
}

fn fnv_f32(state: &mut u64, value: f32) {
    let canonical = if value.is_finite() {
        if value == 0.0 { 0.0 } else { value }
    } else {
        0.0
    };
    fnv_u64(state, &canonical.to_bits().to_le_bytes());
}

fn clamp_finite(value: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(lo, hi)
    } else {
        fallback
    }
}

/// Studio pose presets with physiologically grounded baseline voluntary flex.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StudioPosePreset {
    #[default]
    APose,
    RelaxedStand,
    DoubleBicepsFlex,
    DeepSquat,
    WalkMidstride,
    AthleticSprint,
}

impl StudioPosePreset {
    pub const ALL: [Self; 6] = [
        Self::APose,
        Self::RelaxedStand,
        Self::DoubleBicepsFlex,
        Self::DeepSquat,
        Self::WalkMidstride,
        Self::AthleticSprint,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::APose => "A-Pose",
            Self::RelaxedStand => "Relaxed Stand",
            Self::DoubleBicepsFlex => "Double Biceps Flex",
            Self::DeepSquat => "Deep Squat",
            Self::WalkMidstride => "Walk Midstride",
            Self::AthleticSprint => "Athletic Sprint",
        }
    }

    /// Corresponding looping [`foreplay_people::Motion`] hint, when applicable.
    #[must_use]
    pub const fn motion_hint(self) -> Option<Motion> {
        match self {
            Self::APose => Some(Motion::TPose),
            Self::RelaxedStand => Some(Motion::Idle),
            Self::WalkMidstride => Some(Motion::Walk),
            Self::AthleticSprint => Some(Motion::Run),
            Self::DoubleBicepsFlex | Self::DeepSquat => None,
        }
    }

    /// Default bilateral voluntary muscle activation (`0..=1`) for this pose.
    #[must_use]
    pub fn default_flex_profile(self) -> [[f32; 2]; MUSCLES] {
        let mut flex = [[0.0_f32; 2]; MUSCLES];
        let set_both = |arr: &mut [[f32; 2]; MUSCLES], m: Muscle, v: f32| {
            arr[m as usize] = [v, v];
        };
        let set_lr = |arr: &mut [[f32; 2]; MUSCLES], m: Muscle, l: f32, r: f32| {
            arr[m as usize] = [l, r];
        };
        match self {
            Self::APose => {}
            Self::RelaxedStand => {
                set_both(&mut flex, Muscle::LowerBack, 0.12);
                set_both(&mut flex, Muscle::Quads, 0.10);
                set_both(&mut flex, Muscle::Calves, 0.15);
            }
            Self::DoubleBicepsFlex => {
                set_both(&mut flex, Muscle::Biceps, 1.0);
                set_both(&mut flex, Muscle::Forearms, 0.85);
                set_both(&mut flex, Muscle::Delts, 0.78);
                set_both(&mut flex, Muscle::Lats, 0.72);
                set_both(&mut flex, Muscle::Pecs, 0.65);
                set_both(&mut flex, Muscle::Abs, 0.82);
                set_both(&mut flex, Muscle::Serratus, 0.60);
                set_both(&mut flex, Muscle::Traps, 0.55);
                set_both(&mut flex, Muscle::Triceps, 0.25);
            }
            Self::DeepSquat => {
                set_both(&mut flex, Muscle::Quads, 0.95);
                set_both(&mut flex, Muscle::Glutes, 0.90);
                set_both(&mut flex, Muscle::Hamstrings, 0.70);
                set_both(&mut flex, Muscle::Adductors, 0.68);
                set_both(&mut flex, Muscle::Calves, 0.60);
                set_both(&mut flex, Muscle::LowerBack, 0.75);
                set_both(&mut flex, Muscle::Abs, 0.58);
            }
            Self::WalkMidstride => {
                set_lr(&mut flex, Muscle::Quads, 0.35, 0.12);
                set_lr(&mut flex, Muscle::Hamstrings, 0.15, 0.38);
                set_lr(&mut flex, Muscle::Glutes, 0.18, 0.42);
                set_lr(&mut flex, Muscle::Calves, 0.20, 0.50);
                set_lr(&mut flex, Muscle::Biceps, 0.10, 0.20);
                set_both(&mut flex, Muscle::Abs, 0.20);
            }
            Self::AthleticSprint => {
                set_lr(&mut flex, Muscle::Quads, 0.92, 0.45);
                set_lr(&mut flex, Muscle::Hamstrings, 0.35, 0.90);
                set_lr(&mut flex, Muscle::Glutes, 0.88, 0.38);
                set_lr(&mut flex, Muscle::Calves, 0.95, 0.42);
                set_lr(&mut flex, Muscle::Biceps, 0.40, 0.78);
                set_lr(&mut flex, Muscle::Delts, 0.65, 0.52);
                set_both(&mut flex, Muscle::Abs, 0.70);
                set_both(&mut flex, Muscle::LowerBack, 0.62);
            }
        }
        flex
    }
}

/// Five canonical S3 [`VoluntaryFlex`] presets exposed in Studio.
pub const VOLUNTARY_FLEX_PRESETS: [(&'static str, VoluntaryFlex); 5] = [
    ("Relaxed", VoluntaryFlex::RELAXED),
    ("Double Biceps", VoluntaryFlex::DOUBLE_BICEPS),
    ("Most Muscular", VoluntaryFlex::MOST_MUSCULAR),
    ("Core Brace", VoluntaryFlex::CORE_BRACE),
    ("Sprint Drive", VoluntaryFlex::SPRINT_DRIVE),
];

/// Human-readable UI label for an S3 [`BodyArchetype`].
#[must_use]
pub const fn body_archetype_label(arch: BodyArchetype) -> &'static str {
    match arch {
        BodyArchetype::AverageNatural => "Average Natural",
        BodyArchetype::AthleticSprinter => "Athletic Sprinter",
        BodyArchetype::Powerlifter => "Powerlifter",
        BodyArchetype::Swimmer => "Swimmer",
        BodyArchetype::Dancer => "Dancer",
        BodyArchetype::PlusCurvy => "Plus / Curvy",
        BodyArchetype::LeanEndurance => "Lean Endurance",
        BodyArchetype::BroadShouldered => "Broad-Shouldered",
        BodyArchetype::PearSilhouette => "Pear Silhouette",
        BodyArchetype::SeniorNatural => "Senior Natural",
    }
}

/// Human-readable UI label for an S3 [`SoftTissueRegion`].
#[must_use]
pub const fn soft_tissue_region_label(region: SoftTissueRegion) -> &'static str {
    match region {
        SoftTissueRegion::Chest => "Chest",
        SoftTissueRegion::Belly => "Belly",
        SoftTissueRegion::Flanks => "Flanks",
        SoftTissueRegion::Glutes => "Glutes",
        SoftTissueRegion::Thighs => "Thighs",
        SoftTissueRegion::UpperArms => "Upper Arms",
        SoftTissueRegion::Calves => "Calves",
        SoftTissueRegion::Cheeks => "Cheeks",
    }
}

/// Approximate effective moving tissue mass in kilograms for impulse response.
#[must_use]
pub const fn soft_tissue_effective_mass_kg(region: SoftTissueRegion) -> f32 {
    match region {
        SoftTissueRegion::Chest => 0.85,
        SoftTissueRegion::Belly => 1.60,
        SoftTissueRegion::Flanks => 1.15,
        SoftTissueRegion::Glutes => 1.85,
        SoftTissueRegion::Thighs => 1.25,
        SoftTissueRegion::UpperArms => 0.45,
        SoftTissueRegion::Calves => 0.65,
        SoftTissueRegion::Cheeks => 0.14,
    }
}

/// Natural undamped frequency in Hz at `firmness == 1.0`.
#[must_use]
pub const fn soft_tissue_base_hz(region: SoftTissueRegion) -> f32 {
    match region {
        SoftTissueRegion::Chest => 3.6,
        SoftTissueRegion::Belly => 2.5,
        SoftTissueRegion::Flanks => 3.0,
        SoftTissueRegion::Glutes => 3.1,
        SoftTissueRegion::Thighs => 4.4,
        SoftTissueRegion::UpperArms => 5.0,
        SoftTissueRegion::Calves => 5.4,
        SoftTissueRegion::Cheeks => 6.2,
    }
}

/// Soft-tissue dynamics tuning for one anatomical region.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RegionalSoftTissue {
    /// Stiffness multiplier (`0.2..=3.0`; `2.0` doubles oscillation frequency).
    pub firmness: f32,
    /// Motion amplitude scale (`0.0..=2.0`; `0.0` rigid, `1.0` natural).
    pub jiggle_amount: f32,
    /// Damping ratio (`0.05..=1.2`; `0.30` matches `foreplay_people::jiggle`).
    pub damping: f32,
}

impl Default for RegionalSoftTissue {
    fn default() -> Self {
        Self {
            firmness: 1.0,
            jiggle_amount: 1.0,
            damping: DEFAULT_REGIONAL_DAMPING,
        }
    }
}

impl RegionalSoftTissue {
    /// Converts into [`foreplay_people::JiggleControls`] for runtime stepping.
    #[must_use]
    pub fn to_jiggle_controls(&self, breath: f32, slack: f32) -> JiggleControls {
        JiggleControls {
            amount: clamp_finite(self.jiggle_amount, 0.0, 2.0, 1.0),
            firmness: clamp_finite(self.firmness, 0.2, 3.0, 1.0),
            breath: clamp_finite(breath, 0.0, 2.0, 1.0),
            slack: clamp_finite(slack, 0.0, 1.0, 0.0),
            even: 0.02,
        }
    }

    fn hash_into(&self, state: &mut u64) {
        fnv_f32(state, self.firmness);
        fnv_f32(state, self.jiggle_amount);
        fnv_f32(state, self.damping);
    }
}

/// Recorded impulse event emitted by the interactive Jiggle Poke trigger.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PokeImpulseEvent {
    pub sequence: u64,
    #[serde(with = "serde_soft_tissue_region")]
    pub region: SoftTissueRegion,
    pub impulse_ns: f32,
    pub peak_velocity_mm_s: f32,
}

/// Allowed UV texture-map bake resolutions for `fit_body.py --bake-maps`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BakeMapResolution {
    Res512 = 512,
    #[default]
    Res1024 = 1024,
    Res2048 = 2048,
}

impl BakeMapResolution {
    pub const ALL: [Self; 3] = [Self::Res512, Self::Res1024, Self::Res2048];

    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Res512 => "512",
            Self::Res1024 => "1024",
            Self::Res2048 => "2048",
        }
    }
}

const ALLOWED_SCAN_EXTENSIONS: [&str; 5] = ["glb", "gltf", "obj", "fbx", "ply"];

/// Configuration for the Tripo / 3D-scan import & bake command builder.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScanBakeConfig {
    pub input_model_path: String,
    pub output_dir: String,
    pub preset_name: String,
    pub map_resolution: BakeMapResolution,
    pub face: bool,
    pub face_warp: bool,
    pub wrap: bool,
    pub bake_maps: bool,
}

impl Default for ScanBakeConfig {
    fn default() -> Self {
        Self {
            input_model_path: String::new(),
            output_dir: "out/foreplay-bodies".to_string(),
            preset_name: String::new(),
            map_resolution: BakeMapResolution::Res1024,
            face: true,
            face_warp: true,
            wrap: false,
            bake_maps: true,
        }
    }
}

/// Validated, shell-free `argv` command targeting `scripts/people/fit_body.py`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FitBodyCommand {
    pub program: String,
    pub args: Vec<String>,
}

impl FitBodyCommand {
    /// Converts directly into a shell-free [`std::process::Command`].
    #[must_use]
    pub fn to_process_command(&self) -> Command {
        let mut cmd = Command::new(&self.program);
        cmd.args(&self.args);
        cmd
    }

    /// Formats a POSIX-quoted read-only command preview string for display.
    #[must_use]
    pub fn display_preview(&self) -> String {
        let quote = |arg: &str| -> String {
            if !arg.is_empty()
                && arg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-_./:=+".contains(&b))
            {
                arg.to_string()
            } else {
                format!("'{}'", arg.replace('\'', "'\"'\"'"))
            }
        };
        let mut parts = Vec::with_capacity(self.args.len() + 1);
        parts.push(quote(&self.program));
        for arg in &self.args {
            parts.push(quote(arg));
        }
        parts.join(" ")
    }
}

fn validate_safe_arg(label: &str, value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("{label} must not start with '-' (option injection guard)"));
    }
    if trimmed.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(format!("{label} contains disallowed control characters"));
    }
    Ok(trimmed.to_string())
}

/// Builds a validated, shell-free command targeting `scripts/people/fit_body.py`.
///
/// Enforces allowed scan extensions (`.glb`, `.gltf`, `.obj`, `.fbx`, `.ply`),
/// rejects empty values, control characters, and leading `-` option injection.
pub fn build_fit_body_command(cfg: &ScanBakeConfig) -> Result<FitBodyCommand, String> {
    let input = validate_safe_arg("Input model path", &cfg.input_model_path)?;
    let ext = Path::new(&input)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if !ALLOWED_SCAN_EXTENSIONS.contains(&ext.as_str()) {
        return Err(format!(
            "Unsupported model extension '.{ext}' (expected one of: .glb, .gltf, .obj, .fbx, .ply)"
        ));
    }
    let output_dir = validate_safe_arg("Output directory", &cfg.output_dir)?;

    let mut args = vec![
        "scripts/people/fit_body.py".to_string(),
        input,
        "--out".to_string(),
        output_dir,
    ];
    if !cfg.preset_name.trim().is_empty() {
        let name = validate_safe_arg("Preset name", &cfg.preset_name)?;
        args.push("--name".to_string());
        args.push(name);
    }
    if cfg.face || cfg.face_warp {
        args.push("--face".to_string());
    }
    if cfg.face_warp {
        args.push("--face-warp".to_string());
    }
    if cfg.wrap {
        args.push("--wrap".to_string());
    }
    if cfg.bake_maps {
        args.push("--bake-maps".to_string());
        args.push(cfg.map_resolution.as_u32().to_string());
    }

    Ok(FitBodyCommand {
        program: "python3".to_string(),
        args,
    })
}

/// Complete Studio state for bilateral body variety, voluntary muscle flex,
/// regional soft-tissue dynamics, poke impulses, and scan-bake argv building.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BiologicalBodyStudioState {
    pub mirror_bilateral: bool,
    #[serde(with = "serde_body_archetype")]
    pub selected_archetype: BodyArchetype,
    pub muscles: [[f32; 2]; MUSCLES],
    pub fat_pads: [[f32; 2]; FAT_PADS],
    pub bones: [f32; BONES],
    pub tone: f32,
    pub brawn: f32,
    pub flesh: f32,
    pub body_fat: f32,
    pub pose_preset: StudioPosePreset,
    pub voluntary_flex: [[f32; 2]; MUSCLES],
    pub vascular_pump: f32,
    pub soft_tissue: [RegionalSoftTissue; SOFT_TISSUE_REGIONS],
    #[serde(with = "serde_soft_tissue_region")]
    pub poke_region: SoftTissueRegion,
    pub poke_impulse_ns: f32,
    pub poke_count: u64,
    pub last_poke: Option<PokeImpulseEvent>,
    pub region_disp_mm: [f32; SOFT_TISSUE_REGIONS],
    pub region_vel_mm_s: [f32; SOFT_TISSUE_REGIONS],
    pub scan_bake: ScanBakeConfig,
    pub scan_status: String,
    /// Opt-in live biological body preview rendered straight from
    /// [`foreplay_people::Person`] without requiring a local MHR starter GLB.
    #[serde(default)]
    pub live_biological_preview: bool,
}

impl Default for BiologicalBodyStudioState {
    fn default() -> Self {
        Self {
            mirror_bilateral: true,
            selected_archetype: BodyArchetype::AverageNatural,
            muscles: [[0.0; 2]; MUSCLES],
            fat_pads: [[0.0; 2]; FAT_PADS],
            bones: [0.0; BONES],
            tone: 1.0,
            brawn: 0.0,
            flesh: 0.0,
            body_fat: 0.22,
            pose_preset: StudioPosePreset::APose,
            voluntary_flex: [[0.0; 2]; MUSCLES],
            vascular_pump: 0.0,
            soft_tissue: [RegionalSoftTissue::default(); SOFT_TISSUE_REGIONS],
            poke_region: SoftTissueRegion::Chest,
            poke_impulse_ns: 4.5,
            poke_count: 0,
            last_poke: None,
            region_disp_mm: [0.0; SOFT_TISSUE_REGIONS],
            region_vel_mm_s: [0.0; SOFT_TISSUE_REGIONS],
            scan_bake: ScanBakeConfig::default(),
            scan_status: "Select a .glb/.gltf/.obj/.fbx/.ply scan to validate a fit_body.py command."
                .to_string(),
            live_biological_preview: false,
        }
    }
}

impl BiologicalBodyStudioState {
    /// Sets a muscle group size (`-2.0..=4.0`), mirroring both sides when
    /// `mirror_bilateral` is enabled.
    pub fn set_muscle(&mut self, muscle: Muscle, side: usize, value: f32) {
        let v = clamp_finite(value, -2.0, 4.0, 0.0);
        let idx = muscle as usize;
        if self.mirror_bilateral {
            self.muscles[idx] = [v, v];
        } else {
            self.muscles[idx][side.min(1)] = v;
        }
    }

    /// Sets one fat pad thickness symmetrically on both sides in centimetres (`-2.0..=8.0`).
    pub fn set_fat_pad(&mut self, pad: FatPad, cm: f32) {
        let v = clamp_finite(cm, -2.0, 8.0, 0.0);
        self.fat_pads[pad as usize] = [v, v];
    }

    /// Sets one side of a bilateral fat pad in centimetres (`-2.0..=8.0`),
    /// mirroring both sides when `mirror_bilateral` is enabled.
    pub fn set_fat_pad_side(&mut self, pad: FatPad, side: usize, cm: f32) {
        let v = clamp_finite(cm, -2.0, 8.0, 0.0);
        let idx = pad as usize;
        if self.mirror_bilateral {
            self.fat_pads[idx] = [v, v];
        } else {
            self.fat_pads[idx][side.min(1)] = v;
        }
    }

    /// Sets one bone control in standard deviations (`-4.0..=4.0`).
    pub fn set_bone(&mut self, bone: Bone, sd: f32) {
        self.bones[bone as usize] = clamp_finite(sd, -4.0, 4.0, 0.0);
    }

    /// Sets voluntary muscle flex (`0.0..=1.0`), respecting `mirror_bilateral`.
    pub fn set_flex(&mut self, muscle: Muscle, side: usize, value: f32) {
        let v = clamp_finite(value, 0.0, 1.0, 0.0);
        let idx = muscle as usize;
        if self.mirror_bilateral {
            self.voluntary_flex[idx] = [v, v];
        } else {
            self.voluntary_flex[idx][side.min(1)] = v;
        }
    }

    /// Applies one of S3's 10 [`BodyArchetype`] presets onto bilateral
    /// muscles, fat pads, bones, `tone`, `brawn`, `flesh`, and `body_fat`.
    pub fn apply_archetype(&mut self, arch: BodyArchetype) {
        self.selected_archetype = arch;
        self.load_from_body_layers(&arch.layers());
        let bf = arch.apply_to_recipe(PersonRecipe::default()).body_fat;
        self.body_fat = clamp_finite(bf, 0.04, 0.50, 0.22);
    }

    /// Applies an S3 [`VoluntaryFlex`] preset onto bilateral flex activations
    /// and vascular `pump`.
    pub fn apply_flex_preset(&mut self, preset: VoluntaryFlex) {
        for m in Muscle::ALL {
            let [l, r] = preset.flex(m);
            self.voluntary_flex[m as usize] = [
                clamp_finite(l, 0.0, 1.0, 0.0),
                clamp_finite(r, 0.0, 1.0, 0.0),
            ];
        }
        self.vascular_pump = clamp_finite(preset.pump, 0.0, 1.0, 0.0);
    }

    /// Exports Studio's bilateral voluntary flex activations and vascular pump
    /// as an S3 [`VoluntaryFlex`].
    #[must_use]
    pub fn to_voluntary_flex(&self) -> VoluntaryFlex {
        let mut flex = VoluntaryFlex::RELAXED;
        for m in Muscle::ALL {
            let [l, r] = self.voluntary_flex[m as usize];
            flex.set_flex_side(m, 0, clamp_finite(l, 0.0, 1.0, 0.0));
            flex.set_flex_side(m, 1, clamp_finite(r, 0.0, 1.0, 0.0));
        }
        flex.pump = clamp_finite(self.vascular_pump, 0.0, 1.0, 0.0);
        flex
    }

    /// Switches the pose preset and applies its baseline voluntary flex profile.
    pub fn apply_pose_preset(&mut self, preset: StudioPosePreset) {
        self.pose_preset = preset;
        self.voluntary_flex = preset.default_flex_profile();
    }

    /// Resets all 17 muscles, 13 bilateral fat pads, 15 bones, tone, brawn,
    /// flesh, archetype selection, and body-fat fraction.
    pub fn reset_body_layers(&mut self) {
        self.selected_archetype = BodyArchetype::AverageNatural;
        self.muscles = [[0.0; 2]; MUSCLES];
        self.fat_pads = [[0.0; 2]; FAT_PADS];
        self.bones = [0.0; BONES];
        self.tone = 1.0;
        self.brawn = 0.0;
        self.flesh = 0.0;
        self.body_fat = 0.22;
    }

    /// Builds a real [`foreplay_people::BodyLayers`] value from the Studio state,
    /// preserving full left/right asymmetry for both muscles and fat pads.
    #[must_use]
    pub fn to_body_layers(&self) -> BodyLayers {
        let mut layers = BodyLayers::NONE;
        for m in Muscle::ALL {
            let [l, r] = self.muscles[m as usize];
            layers.set_muscle_side(m, 0, l);
            layers.set_muscle_side(m, 1, r);
        }
        for p in FatPad::ALL {
            let [l, r] = self.fat_pads[p as usize];
            layers.set_fat_side(p, 0, l);
            layers.set_fat_side(p, 1, r);
        }
        for b in Bone::ALL {
            layers.set_bone(b, self.bones[b as usize]);
        }
        layers.tone = clamp_finite(self.tone, 0.0, 3.0, 1.0);
        layers.brawn = clamp_finite(self.brawn, -1.2, 1.5, 0.0);
        layers.flesh = clamp_finite(self.flesh, -1.2, 1.5, 0.0);
        layers
    }

    /// Builds a live [`foreplay_people::Person`] applying `selected_archetype`,
    /// `to_body_layers()`, and `body_fat` for direct GPU previewing without any
    /// local MHR starter GLB.
    pub fn build_preview_person(&self, seed: u64) -> Result<Person, PersonError> {
        let base = PersonRecipe {
            seed,
            ..PersonRecipe::default()
        };
        let mut recipe = self.selected_archetype.apply_to_recipe(base);
        recipe.layers = self.to_body_layers();
        recipe.body_fat = clamp_finite(self.body_fat, 0.04, 0.50, recipe.body_fat);
        Person::new(&recipe)
    }

    /// Loads bilateral muscles, bilateral fat pads, bones, tone, brawn, and
    /// flesh from a [`foreplay_people::BodyLayers`] instance without losing L/R
    /// asymmetry.
    pub fn load_from_body_layers(&mut self, layers: &BodyLayers) {
        for m in Muscle::ALL {
            self.muscles[m as usize] = layers.muscle(m);
        }
        for p in FatPad::ALL {
            self.fat_pads[p as usize] = [layers.fat_side(p, 0), layers.fat_side(p, 1)];
        }
        for b in Bone::ALL {
            self.bones[b as usize] = layers.bone(b);
        }
        self.tone = clamp_finite(layers.tone, 0.0, 3.0, 1.0);
        self.brawn = clamp_finite(layers.brawn, -1.2, 1.5, 0.0);
        self.flesh = clamp_finite(layers.flesh, -1.2, 1.5, 0.0);
    }

    /// Computes S3's live 8-region [`SoftTissueProfile`] directly from
    /// [`Self::to_body_layers`], [`Self::to_voluntary_flex`], and `body_fat`,
    /// applying any user-modified regional slider overrides.
    #[must_use]
    pub fn live_soft_tissue_profile(&self) -> SoftTissueProfile {
        let layers = self.to_body_layers();
        let flex = self.to_voluntary_flex();
        let mut profile = SoftTissueProfile::compute(&layers, &flex, self.body_fat);
        let default = RegionalSoftTissue::default();
        for region in SoftTissueRegion::ALL {
            let cfg = self.soft_tissue[region as usize];
            let modified = (cfg.firmness - default.firmness).abs() > 1e-4
                || (cfg.jiggle_amount - default.jiggle_amount).abs() > 1e-4
                || (cfg.damping - default.damping).abs() > 1e-4;
            if modified {
                let base = profile.base_region(region);
                let firm = clamp_finite(cfg.firmness, 0.2, 3.0, 1.0);
                let jiggle = clamp_finite(cfg.jiggle_amount, 0.0, 2.0, 1.0);
                let damp_scale = clamp_finite(cfg.damping / default.damping, 0.15, 4.0, 1.0);
                profile.set_override(
                    region,
                    Some(SoftTissueRegionControl {
                        stiffness: base.stiffness * firm,
                        damping: base.damping * damp_scale,
                        hang: base.hang * jiggle,
                        firmness: base.firmness * firm,
                    }),
                );
            }
        }
        profile
    }

    /// Maps the 17 Studio voluntary flex channels onto [`foreplay_people::Flex`]
    /// (18 groups; index 17 `hip_flexors` blends `quads` and `abs`).
    #[must_use]
    pub fn to_muscle_rig_flex(&self) -> Flex {
        let mut out = [[0.0_f32; 2]; MUSCLE_GROUPS.len()];
        for i in 0..MUSCLES {
            out[i] = [
                clamp_finite(self.voluntary_flex[i][0], 0.0, 1.0, 0.0),
                clamp_finite(self.voluntary_flex[i][1], 0.0, 1.0, 0.0),
            ];
        }
        let q = out[Muscle::Quads as usize];
        let a = out[Muscle::Abs as usize];
        out[MUSCLES] = [0.5 * (q[0] + a[0]), 0.5 * (q[1] + a[1])];
        out
    }

    /// Fires a physical poke impulse onto `self.poke_region`.
    pub fn trigger_poke(&mut self) -> PokeImpulseEvent {
        let region = self.poke_region;
        let idx = region as usize;
        let impulse_ns = clamp_finite(self.poke_impulse_ns, 0.1, 25.0, 4.5);
        let cfg = self.soft_tissue[idx];
        let amount = clamp_finite(cfg.jiggle_amount, 0.0, 2.0, 1.0);
        let mass = soft_tissue_effective_mass_kg(region).max(0.05);
        let dv_mm_s = (impulse_ns / mass) * 100.0 * amount;
        self.region_vel_mm_s[idx] = (self.region_vel_mm_s[idx] + dv_mm_s).clamp(-2000.0, 2000.0);
        self.poke_count = self.poke_count.wrapping_add(1);
        let event = PokeImpulseEvent {
            sequence: self.poke_count,
            region,
            impulse_ns,
            peak_velocity_mm_s: self.region_vel_mm_s[idx],
        };
        self.last_poke = Some(event);
        event
    }

    /// Advances the damped harmonic oscillator preview for poked soft tissue,
    /// coupled to the live 8-region [`SoftTissueProfile`]. Returns `true` if
    /// any region still has non-negligible motion.
    pub fn step_poke_response(&mut self, dt_sec: f32) -> bool {
        if !dt_sec.is_finite() || dt_sec <= 0.0 {
            return false;
        }
        let dt = dt_sec.clamp(0.0, 0.05);
        const SUBSTEPS: usize = 4;
        let sub_dt = dt / SUBSTEPS as f32;
        let profile = self.live_soft_tissue_profile();
        let mut active = false;
        for region in SoftTissueRegion::ALL {
            let idx = region as usize;
            let ctrl = profile.region(region);
            let firmness = clamp_finite(ctrl.firmness, 0.2, 3.0, 1.0);
            let zeta = clamp_finite(
                DEFAULT_REGIONAL_DAMPING * ctrl.damping,
                0.05,
                1.2,
                DEFAULT_REGIONAL_DAMPING,
            );
            let omega = std::f32::consts::TAU * soft_tissue_base_hz(region) * firmness;
            let mut x = self.region_disp_mm[idx];
            let mut v = self.region_vel_mm_s[idx];
            if x.abs() < 0.01 && v.abs() < 0.1 {
                self.region_disp_mm[idx] = 0.0;
                self.region_vel_mm_s[idx] = 0.0;
                continue;
            }
            for _ in 0..SUBSTEPS {
                let accel = -(omega * omega) * x - 2.0 * zeta * omega * v;
                v = (v + accel * sub_dt).clamp(-2000.0, 2000.0);
                x = (x + v * sub_dt).clamp(-60.0, 60.0);
            }
            self.region_disp_mm[idx] = x;
            self.region_vel_mm_s[idx] = v;
            active = true;
        }
        active
    }

    /// Builds and validates the `fit_body.py` command and updates `scan_status`.
    pub fn build_scan_command(&mut self) -> Result<FitBodyCommand, String> {
        match build_fit_body_command(&self.scan_bake) {
            Ok(cmd) => {
                self.scan_status = format!("Validated ({} args): {}", cmd.args.len(), cmd.display_preview());
                Ok(cmd)
            }
            Err(err) => {
                self.scan_status = format!("Invalid scan command: {err}");
                Err(err)
            }
        }
    }

    /// Deterministic FNV-1a 64-bit hash over all body, archetype, pose, flex,
    /// soft-tissue, and poke state.
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        fnv_u64(
            &mut h,
            &[
                u8::from(self.mirror_bilateral),
                self.selected_archetype as u8,
                self.pose_preset as u8,
            ],
        );
        for pair in &self.muscles {
            fnv_f32(&mut h, pair[0]);
            fnv_f32(&mut h, pair[1]);
        }
        for pair in &self.fat_pads {
            fnv_f32(&mut h, pair[0]);
            fnv_f32(&mut h, pair[1]);
        }
        for &bone in &self.bones {
            fnv_f32(&mut h, bone);
        }
        fnv_f32(&mut h, self.tone);
        fnv_f32(&mut h, self.brawn);
        fnv_f32(&mut h, self.flesh);
        fnv_f32(&mut h, self.body_fat);
        for pair in &self.voluntary_flex {
            fnv_f32(&mut h, pair[0]);
            fnv_f32(&mut h, pair[1]);
        }
        fnv_f32(&mut h, self.vascular_pump);
        for region in &self.soft_tissue {
            region.hash_into(&mut h);
        }
        fnv_u64(&mut h, &self.poke_count.to_le_bytes());
        h
    }

    /// Non-zero FNV-1a 64-bit hash over only the parameters consumed by
    /// `build_preview_person` and `to_voluntary_flex` (`selected_archetype`,
    /// `muscles`, `fat_pads`, `bones`, `tone`, `brawn`, `flesh`, `body_fat`,
    /// `voluntary_flex`, `vascular_pump`). Excludes poke/soft-tissue UI flags
    /// so unrelated edits never thrash biological GPU previews.
    #[must_use]
    pub fn preview_geometry_hash(&self) -> u64 {
        let mut h = FNV_OFFSET_BASIS;
        fnv_u64(&mut h, &[self.selected_archetype as u8]);
        for pair in &self.muscles {
            fnv_f32(&mut h, pair[0]);
            fnv_f32(&mut h, pair[1]);
        }
        for pair in &self.fat_pads {
            fnv_f32(&mut h, pair[0]);
            fnv_f32(&mut h, pair[1]);
        }
        for &bone in &self.bones {
            fnv_f32(&mut h, bone);
        }
        fnv_f32(&mut h, self.tone);
        fnv_f32(&mut h, self.brawn);
        fnv_f32(&mut h, self.flesh);
        fnv_f32(&mut h, self.body_fat);
        for pair in &self.voluntary_flex {
            fnv_f32(&mut h, pair[0]);
            fnv_f32(&mut h, pair[1]);
        }
        fnv_f32(&mut h, self.vascular_pump);
        if h == 0 { 1 } else { h }
    }

    /// Draws the archetype, bilateral body layers, pose, voluntary flex,
    /// 8-region soft tissue, and jiggle poke controls. Returns `true` when
    /// workbench state changed.
    pub fn draw_ui(&mut self, ui: &mut Ui) -> bool {
        let mut changed = false;

        ui.horizontal_wrapped(|ui| {
            ui.checkbox(
                &mut self.live_biological_preview,
                "Live Biological Body Preview (No MHR GLB required)",
            )
            .on_hover_text(
                "Render the live foreplay-people biological body directly with archetype, \
                 bilateral body layers, and voluntary flex — no local MHR starter GLB required.",
            );
        });

        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .checkbox(&mut self.mirror_bilateral, "Mirror L/R")
                .changed();
            if ui.button("Reset Layers").clicked() {
                self.reset_body_layers();
                changed = true;
            }
            let active_muscles = self
                .muscles
                .iter()
                .filter(|p| p[0].abs() > 1e-4 || p[1].abs() > 1e-4)
                .count();
            let active_flex = self
                .voluntary_flex
                .iter()
                .filter(|p| p[0] > 1e-4 || p[1] > 1e-4)
                .count();
            ui.label(
                RichText::new(format!(
                    "17 Muscles ({active_muscles} tuned) · 13 Bilateral Fat Pads · 15 Bones · {active_flex} flexed"
                ))
                .small()
                .monospace()
                .color(CHROMA_CYAN_2D),
            );
        });

        ui.label(
            RichText::new("Body Archetypes (10 Presets)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal_wrapped(|ui| {
            for arch in BodyArchetype::ALL {
                let selected = self.selected_archetype == arch;
                if ui.selectable_label(selected, body_archetype_label(arch)).clicked() {
                    self.apply_archetype(arch);
                    changed = true;
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            changed |= ui
                .add(egui::Slider::new(&mut self.tone, 0.0..=3.0).text("Tone"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.brawn, -1.2..=1.5).text("Brawn"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.flesh, -1.2..=1.5).text("Flesh"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.body_fat, 0.04..=0.50).text("Body Fat"))
                .changed();
            changed |= ui
                .add(egui::Slider::new(&mut self.vascular_pump, 0.0..=1.0).text("Vascular Pump"))
                .changed();
        });

        ui.separator();
        ui.label(
            RichText::new("Voluntary Flex Presets")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal_wrapped(|ui| {
            let current_flex = self.to_voluntary_flex();
            for (label, preset) in VOLUNTARY_FLEX_PRESETS {
                let selected = current_flex == preset;
                if ui.selectable_label(selected, label).clicked() {
                    self.apply_flex_preset(preset);
                    changed = true;
                }
            }
        });

        ui.label(
            RichText::new("Pose Preset & Voluntary Muscle Flex")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal_wrapped(|ui| {
            for preset in StudioPosePreset::ALL {
                let selected = self.pose_preset == preset;
                if ui.selectable_label(selected, preset.label()).clicked() {
                    self.apply_pose_preset(preset);
                    changed = true;
                }
            }
        });

        ui.collapsing("17 Bilateral Muscles (Size + Voluntary Flex)", |ui| {
            egui::ScrollArea::vertical()
                .id_salt("body-studio-muscles")
                .max_height(260.0)
                .show(ui, |ui| {
                    for muscle in Muscle::ALL {
                        let idx = muscle as usize;
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(muscle.name()).monospace().small());
                            if self.mirror_bilateral {
                                let mut size = self.muscles[idx][0];
                                if ui
                                    .add(egui::Slider::new(&mut size, -2.0..=4.0).text("L=R"))
                                    .changed()
                                {
                                    self.set_muscle(muscle, 0, size);
                                    changed = true;
                                }
                                let mut flex = self.voluntary_flex[idx][0];
                                if ui
                                    .add(egui::Slider::new(&mut flex, 0.0..=1.0).text("Flex"))
                                    .changed()
                                {
                                    self.set_flex(muscle, 0, flex);
                                    changed = true;
                                }
                            } else {
                                let mut l = self.muscles[idx][0];
                                let mut r = self.muscles[idx][1];
                                if ui
                                    .add(egui::Slider::new(&mut l, -2.0..=4.0).text("L"))
                                    .changed()
                                {
                                    self.set_muscle(muscle, 0, l);
                                    changed = true;
                                }
                                if ui
                                    .add(egui::Slider::new(&mut r, -2.0..=4.0).text("R"))
                                    .changed()
                                {
                                    self.set_muscle(muscle, 1, r);
                                    changed = true;
                                }
                                let mut fl = self.voluntary_flex[idx][0];
                                let mut fr = self.voluntary_flex[idx][1];
                                if ui
                                    .add(egui::Slider::new(&mut fl, 0.0..=1.0).text("Flex L"))
                                    .changed()
                                {
                                    self.set_flex(muscle, 0, fl);
                                    changed = true;
                                }
                                if ui
                                    .add(egui::Slider::new(&mut fr, 0.0..=1.0).text("Flex R"))
                                    .changed()
                                {
                                    self.set_flex(muscle, 1, fr);
                                    changed = true;
                                }
                            }
                        });
                    }
                });
        });

        ui.collapsing("13 Bilateral Subcutaneous Fat Pads (cm)", |ui| {
            for pad in FatPad::ALL {
                let idx = pad as usize;
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(pad.name()).monospace().small());
                    if self.mirror_bilateral {
                        let mut cm = self.fat_pads[idx][0];
                        if ui
                            .add(egui::Slider::new(&mut cm, -2.0..=8.0).text("L=R"))
                            .changed()
                        {
                            self.set_fat_pad_side(pad, 0, cm);
                            changed = true;
                        }
                    } else {
                        let mut l = self.fat_pads[idx][0];
                        let mut r = self.fat_pads[idx][1];
                        if ui
                            .add(egui::Slider::new(&mut l, -2.0..=8.0).text("L"))
                            .changed()
                        {
                            self.set_fat_pad_side(pad, 0, l);
                            changed = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut r, -2.0..=8.0).text("R"))
                            .changed()
                        {
                            self.set_fat_pad_side(pad, 1, r);
                            changed = true;
                        }
                    }
                });
            }
        });

        ui.collapsing("15 Skeletal Bones (SD)", |ui| {
            for bone in Bone::ALL {
                let mut sd = self.bones[bone as usize];
                if ui
                    .add(egui::Slider::new(&mut sd, -4.0..=4.0).text(bone.name()))
                    .changed()
                {
                    self.set_bone(bone, sd);
                    changed = true;
                }
            }
        });

        let live_profile = self.live_soft_tissue_profile();
        ui.collapsing("Regional Soft-Tissue Dynamics & Jiggle Poke (8 Regions)", |ui| {
            for region in SoftTissueRegion::ALL {
                let idx = region as usize;
                let disp = self.region_disp_mm[idx];
                let ctrl = live_profile.region(region);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(soft_tissue_region_label(region)).strong());
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.soft_tissue[idx].firmness, 0.2..=3.0)
                                .text("Firm"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.soft_tissue[idx].jiggle_amount, 0.0..=2.0)
                                .text("Jiggle"),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.soft_tissue[idx].damping, 0.05..=1.2)
                                .text("Damp"),
                        )
                        .changed();
                    ui.label(
                        RichText::new(format!(
                            "stiff {:.2}× · damp {:.2}× · hang {:.2}× · firm {:.2}× · Δ {disp:+.1} mm",
                            ctrl.stiffness, ctrl.damping, ctrl.hang, ctrl.firmness
                        ))
                        .small()
                        .monospace()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                });
            }
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                for region in SoftTissueRegion::ALL {
                    ui.selectable_value(
                        &mut self.poke_region,
                        region,
                        soft_tissue_region_label(region),
                    );
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::Slider::new(&mut self.poke_impulse_ns, 0.1..=25.0)
                        .suffix(" N·s")
                        .text("Impulse"),
                );
                if ui.button("Poke Soft Tissue").clicked() {
                    self.trigger_poke();
                    changed = true;
                }
                if let Some(ev) = self.last_poke {
                    ui.label(
                        RichText::new(format!(
                            "#{} {} {:.1} N·s → {:+.0} mm/s",
                            ev.sequence,
                            soft_tissue_region_label(ev.region),
                            ev.impulse_ns,
                            ev.peak_velocity_mm_s
                        ))
                        .small()
                        .color(CHROMA_MAGENTA_AI),
                    );
                }
            });
        });

        changed
    }

    /// Draws the Tripo / 3D-scan import & bake command builder.
    pub fn draw_scan_bake_ui(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Tripo / 3D-Scan Import & Bake Command Builder")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(
                "Builds a validated, shell-free argv vector targeting scripts/people/fit_body.py \
                 (.glb, .gltf, .obj, .fbx, .ply).",
            )
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.horizontal(|ui| {
            ui.label("Model:");
            ui.add(
                egui::TextEdit::singleline(&mut self.scan_bake.input_model_path)
                    .hint_text("path/to/scan_or_tripo.glb")
                    .desired_width((ui.available_width() - 80.0).max(160.0)),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Output:");
            ui.add(
                egui::TextEdit::singleline(&mut self.scan_bake.output_dir)
                    .hint_text("out/foreplay-bodies")
                    .desired_width((ui.available_width() - 80.0).max(160.0)),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Name:");
            ui.add(
                egui::TextEdit::singleline(&mut self.scan_bake.preset_name)
                    .hint_text("optional preset name")
                    .desired_width(180.0),
            );
        });

        ui.horizontal_wrapped(|ui| {
            if ui.checkbox(&mut self.scan_bake.face, "--face").changed() && !self.scan_bake.face {
                self.scan_bake.face_warp = false;
            }
            if ui
                .checkbox(&mut self.scan_bake.face_warp, "--face-warp")
                .changed()
                && self.scan_bake.face_warp
            {
                self.scan_bake.face = true;
            }
            ui.checkbox(&mut self.scan_bake.wrap, "--wrap");
            ui.checkbox(&mut self.scan_bake.bake_maps, "--bake-maps");
            for res in BakeMapResolution::ALL {
                ui.selectable_value(&mut self.scan_bake.map_resolution, res, res.label());
            }
        });

        ui.horizontal(|ui| {
            if ui.button("Build Bake Command").clicked() {
                let _ = self.build_scan_command();
            }
            ui.label(
                RichText::new(&self.scan_status)
                    .small()
                    .monospace()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muscle_enum_order_matches_muscle_rig_groups() {
        for (i, muscle) in Muscle::ALL.iter().enumerate() {
            assert_eq!(muscle.name(), MUSCLE_GROUPS[i]);
        }
        assert_eq!(MUSCLE_GROUPS[MUSCLES], "hip_flexors");
    }

    #[test]
    fn bilateral_layers_flex_soft_tissue_and_poke_round_trip() {
        let mut studio = BiologicalBodyStudioState::default();
        assert_eq!(Muscle::ALL.len(), 17);
        assert_eq!(FatPad::ALL.len(), 13);
        assert_eq!(Bone::ALL.len(), 15);
        assert!(studio.to_body_layers().is_none());

        // Mirror mode sets both sides together.
        studio.set_muscle(Muscle::Biceps, 0, 1.8);
        assert_eq!(studio.muscles[Muscle::Biceps as usize], [1.8, 1.8]);

        // Asymmetric mode edits left and right independently.
        studio.mirror_bilateral = false;
        studio.set_muscle(Muscle::Biceps, 1, 0.9);
        assert_eq!(studio.muscles[Muscle::Biceps as usize], [1.8, 0.9]);

        studio.set_fat_pad(FatPad::LowerBelly, 2.5);
        studio.set_bone(Bone::Collarbones, 1.2);
        studio.tone = 1.6;
        studio.brawn = 0.5;
        studio.flesh = -0.2;

        let layers = studio.to_body_layers();
        assert_eq!(layers.muscle(Muscle::Biceps), [1.8, 0.9]);
        assert_eq!(layers.fat(FatPad::LowerBelly), 2.5);
        assert_eq!(layers.fat_side(FatPad::LowerBelly, 0), 2.5);
        assert_eq!(layers.fat_side(FatPad::LowerBelly, 1), 2.5);
        assert_eq!(layers.bone(Bone::Collarbones), 1.2);
        assert_eq!(layers.tone, 1.6);

        let mut restored = BiologicalBodyStudioState::default();
        restored.load_from_body_layers(&layers);
        assert_eq!(restored.to_body_layers(), layers);

        // Pose flex profile + hip_flexors blend + poke damped ring.
        studio.apply_pose_preset(StudioPosePreset::DoubleBicepsFlex);
        let rig_flex = studio.to_muscle_rig_flex();
        assert_eq!(rig_flex[Muscle::Biceps as usize], [1.0, 1.0]);
        assert!(rig_flex[MUSCLES][0] > 0.0);

        studio.poke_region = SoftTissueRegion::Chest;
        studio.poke_impulse_ns = 6.0;
        let ev = studio.trigger_poke();
        assert_eq!(ev.sequence, 1);
        assert!(ev.peak_velocity_mm_s > 0.0);
        assert!(studio.step_poke_response(1.0 / 60.0));
        assert!(studio.region_disp_mm[SoftTissueRegion::Chest as usize] > 0.0);

        let jc = studio.soft_tissue[SoftTissueRegion::Chest as usize].to_jiggle_controls(1.0, 0.2);
        assert!((jc.firmness - 1.0).abs() < 1e-6);
        assert!((jc.amount - 1.0).abs() < 1e-6);

        let json = serde_json::to_string(&studio).expect("body studio serializes");
        let back: BiologicalBodyStudioState =
            serde_json::from_str(&json).expect("body studio deserializes");
        assert_eq!(back, studio);
    }

    #[test]
    fn asymmetric_fat_pads_archetypes_voluntary_flex_and_8_region_profile() {
        assert_eq!(SOFT_TISSUE_REGIONS, 8);
        assert_eq!(SoftTissueRegion::ALL.len(), 8);
        assert!(SoftTissueRegion::ALL.contains(&SoftTissueRegion::Flanks));
        assert!(SoftTissueRegion::ALL.contains(&SoftTissueRegion::Calves));

        let mut studio = BiologicalBodyStudioState::default();
        studio.mirror_bilateral = false;
        studio.set_fat_pad_side(FatPad::Hips, 0, 3.2);
        studio.set_fat_pad_side(FatPad::Hips, 1, 0.7);
        studio.set_fat_pad_side(FatPad::Buttocks, 0, 1.1);
        studio.set_fat_pad_side(FatPad::Buttocks, 1, 2.9);

        let layers = studio.to_body_layers();
        assert_eq!(layers.fat_side(FatPad::Hips, 0), 3.2);
        assert_eq!(layers.fat_side(FatPad::Hips, 1), 0.7);
        assert_eq!(layers.fat_side(FatPad::Buttocks, 0), 1.1);
        assert_eq!(layers.fat_side(FatPad::Buttocks, 1), 2.9);

        let mut restored = BiologicalBodyStudioState::default();
        restored.load_from_body_layers(&layers);
        assert_eq!(restored.fat_pads[FatPad::Hips as usize], [3.2, 0.7]);
        assert_eq!(restored.fat_pads[FatPad::Buttocks as usize], [1.1, 2.9]);
        assert_eq!(restored.to_body_layers(), layers);

        // Serde preserves asymmetric fat pads, BodyArchetype, and Flanks/Calves poke region.
        studio.poke_region = SoftTissueRegion::Flanks;
        studio.apply_archetype(BodyArchetype::Powerlifter);
        let power_profile = studio.live_soft_tissue_profile();
        studio.set_fat_pad_side(FatPad::Flanks, 0, 2.4);
        studio.set_fat_pad_side(FatPad::Flanks, 1, 0.4);
        studio.soft_tissue[SoftTissueRegion::Flanks as usize].firmness = 1.4;
        assert!(
            studio
                .live_soft_tissue_profile()
                .override_for(SoftTissueRegion::Flanks)
                .is_some()
        );
        let json = serde_json::to_string(&studio).expect("studio serializes");
        let back: BiologicalBodyStudioState =
            serde_json::from_str(&json).expect("studio deserializes");
        assert_eq!(back, studio);

        // All 10 S3 BodyArchetype::ALL load losslessly with finite 8-region controls.
        for arch in BodyArchetype::ALL {
            studio.apply_archetype(arch);
            assert_eq!(studio.selected_archetype, arch);
            assert_eq!(studio.to_body_layers(), arch.layers());
            let p = studio.live_soft_tissue_profile();
            for region in SoftTissueRegion::ALL {
                let c = p.region(region);
                assert!(c.stiffness.is_finite() && c.stiffness > 0.0);
                assert!(c.damping.is_finite() && c.damping > 0.0);
                assert!(c.hang.is_finite() && c.hang >= 0.0);
                assert!(c.firmness.is_finite() && c.firmness > 0.0);
            }
        }
        studio.apply_archetype(BodyArchetype::PlusCurvy);
        let curvy_profile = studio.live_soft_tissue_profile();
        assert!(
            power_profile.base_region(SoftTissueRegion::Thighs).stiffness
                > curvy_profile.base_region(SoftTissueRegion::Thighs).stiffness
        );

        // S3 VoluntaryFlex presets round-trip and stiffen flexed regions.
        studio.apply_archetype(BodyArchetype::AverageNatural);
        studio.apply_flex_preset(VoluntaryFlex::RELAXED);
        let relaxed_profile = studio.live_soft_tissue_profile();
        for (_, preset) in VOLUNTARY_FLEX_PRESETS {
            studio.apply_flex_preset(preset);
            assert_eq!(studio.to_voluntary_flex(), preset);
        }
        studio.apply_flex_preset(VoluntaryFlex::MOST_MUSCULAR);
        let flexed_profile = studio.live_soft_tissue_profile();
        assert!(
            flexed_profile.base_region(SoftTissueRegion::Chest).stiffness
                > relaxed_profile.base_region(SoftTissueRegion::Chest).stiffness
        );
        assert!(
            flexed_profile.base_region(SoftTissueRegion::UpperArms).hang
                < relaxed_profile.base_region(SoftTissueRegion::UpperArms).hang
        );
    }

    #[test]
    fn build_fit_body_command_emits_exact_safe_argv() {
        let cfg = ScanBakeConfig {
            input_model_path: "scans/hero portrait (1).glb".to_string(),
            output_dir: "out/hero".to_string(),
            preset_name: "Hero".to_string(),
            map_resolution: BakeMapResolution::Res1024,
            face: true,
            face_warp: true,
            wrap: false,
            bake_maps: true,
        };
        let cmd = build_fit_body_command(&cfg).expect("valid scan config");
        assert_eq!(cmd.program, "python3");
        assert_eq!(
            cmd.args,
            vec![
                "scripts/people/fit_body.py",
                "scans/hero portrait (1).glb",
                "--out",
                "out/hero",
                "--name",
                "Hero",
                "--face",
                "--face-warp",
                "--bake-maps",
                "1024",
            ]
        );
        // Display preview quotes spaces safely without shell execution.
        assert!(cmd.display_preview().contains("'scans/hero portrait (1).glb'"));

        // Rejects option injection and unsupported extensions.
        let mut bad = cfg.clone();
        bad.input_model_path = "--evil.glb".to_string();
        assert!(build_fit_body_command(&bad).is_err());

        let mut bad_ext = cfg;
        bad_ext.input_model_path = "scans/hero.exe".to_string();
        assert!(build_fit_body_command(&bad_ext).is_err());
    }

    #[test]
    fn poke_response_damping_scales_linearly_not_quadratically() {
        let mut base = BiologicalBodyStudioState::default();
        assert!(!base.live_biological_preview);
        let chest = SoftTissueRegion::Chest as usize;
        base.soft_tissue[chest].damping = DEFAULT_REGIONAL_DAMPING;
        base.region_disp_mm[chest] = 0.0;
        base.region_vel_mm_s[chest] = 500.0;

        let mut doubled = base.clone();
        doubled.soft_tissue[chest].damping = DEFAULT_REGIONAL_DAMPING * 2.0;

        let dt = 0.0005;
        assert!(base.step_poke_response(dt));
        assert!(doubled.step_poke_response(dt));

        let dv_base = 500.0 - base.region_vel_mm_s[chest];
        let dv_doubled = 500.0 - doubled.region_vel_mm_s[chest];
        assert!(dv_base > 0.0 && dv_doubled > dv_base);
        let ratio = dv_doubled / dv_base;
        assert!(
            (ratio - 2.0).abs() < 0.08,
            "doubling cfg.damping from 0.30 to 0.60 must scale damping linearly (~2.0x), got {ratio:.3}x"
        );

        // build_preview_person honors archetype, body layers, and body_fat without MHR GLB.
        let mut p_state = BiologicalBodyStudioState::default();
        p_state.apply_archetype(BodyArchetype::Powerlifter);
        p_state.body_fat = 0.16;
        let person = p_state.build_preview_person(1).expect("build preview person");
        assert!((person.recipe.body_fat - 0.16).abs() < 1e-6);
        assert_eq!(person.recipe.layers, p_state.to_body_layers());
        assert_ne!(p_state.preview_geometry_hash(), 0);
    }
}
