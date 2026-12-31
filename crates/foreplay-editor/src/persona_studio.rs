//! Foreplay Persona Studio panel (`foreplay-editor`, GPL-3.0-only).
//!
//! Wraps [`PersonaMcpSession`] from `foreplay_harness::persona_mcp` and renders
//! `egui` controls across 6 tabs (`Body`, `Face`, `Hair`, `Clothing`, `Skin`,
//! `ReaImport`) that strictly dispatch [`PersonaToolCommand`]s rather than
//! mutating Persona state directly.

use egui::{RichText, Ui};
use foreplay_core::metahuman_contextual::FacsControl;
use foreplay_harness::persona_mcp::PersonaMcpSession;
use foreplay_ir::{EditorCommand, IrValue, NodeId};
use foreplay_persona::humanoit_macro::HumanoitMacroState;
use foreplay_persona::provider_jobs::ProviderJobLedger;
use foreplay_persona::runtime_look::RuntimeLookPreviewSummary;
use foreplay_persona::{
    BodyControlGroup, BodyControlId, BodyControlRegistry, BodyControlSide, BodyControlSpec,
    BodyControlSymmetry, PersonaToolCommand, RAW_EXPRESSION_COUNT, ReaBudgetTarget,
    ReaCharacterSpec, ReaExtractionPlan, ReaIngestStatus, ReaSourceKind, SkinComplexionParams,
    SkinWgslUniforms, SpectralSkinEvaluation, TOTAL_PSD_CHANNELS,
    face_library::{PersonaFaceId, PersonaFacePose},
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, mpsc};
use super_persona::{
    CharacterAnimationClip, CharacterFacePose, CharacterGarmentAttachment, CharacterGroomReceipt,
    CommitReceipt, RightsLedger, SuperPersonaIdentitySculpt,
};

use crate::super_persona_body_studio::BiologicalBodyStudioState;
use crate::super_persona_instinct::SuperPersonaInstinctState;
use crate::super_persona_lookdev::StudioLookdevRig;
use crate::super_persona_physiology::PhysiologyActivityPreset;
use crate::super_persona_preview::{
    self, PreviewLook, SuperPersonaMacroPreview, SuperPersonaPreview, locate_local_mhr_starter,
};
use crate::super_persona_session::{
    PreviewDocumentAgreement, PreviewGeometrySource, SuperPersonaSession,
};
use foreplay_render::{
    WgpuRenderDevice,
    persona_portrait::{PortraitLookdevPreset, render_library_face_with_lookdev},
};

use crate::theme::{
    CHROMA_CYAN_2D, CHROMA_MAGENTA_AI, STUDIO_OBSIDIAN_TEXT_MUTED, STUDIO_OBSIDIAN_TEXT_NORMAL,
};

mod dimensional;
mod dimensional_playback;
mod source_intake;
mod wardrobe;
pub(crate) use source_intake::{SceneControl, ScenePerson, load_scene_person};

/// Converts a linear-light sRGB component in `[0.0, 1.0]` to an 8-bit sRGB channel.
fn linear_channel_to_srgb_u8(linear: f32) -> u8 {
    let c = if linear.is_finite() {
        linear.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let srgb = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Converts a live [`SpectralSkinEvaluation`]'s linear dermal albedo to an `egui::Color32` swatch.
fn spectral_albedo_swatch_color32(spectral: &SpectralSkinEvaluation) -> egui::Color32 {
    egui::Color32::from_rgb(
        linear_channel_to_srgb_u8(spectral.albedo_rgb[0]),
        linear_channel_to_srgb_u8(spectral.albedo_rgb[1]),
        linear_channel_to_srgb_u8(spectral.albedo_rgb[2]),
    )
}

/// Renders a compact live 8-Band Spectral Skin Optics readout + dermal albedo swatch.
fn draw_spectral_skin_readout(ui: &mut Ui, spectral: &SpectralSkinEvaluation) {
    let swatch = spectral_albedo_swatch_color32(spectral);
    ui.horizontal_wrapped(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(18.0, 14.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 3.0, swatch);
        ui.painter().rect_stroke(
            rect,
            3.0,
            egui::Stroke::new(1.0, STUDIO_OBSIDIAN_TEXT_MUTED),
            egui::StrokeKind::Inside,
        );
        ui.label(
            RichText::new(format!(
                "8-Band Spectral Skin — Burley MFP R {:.2} / G {:.2} / B {:.2} mm | Cyanosis {:.0}% | Erythema {:.0}% | Roughness {:.2}",
                spectral.subsurface_radii_mm[0],
                spectral.subsurface_radii_mm[1],
                spectral.subsurface_radii_mm[2],
                spectral.cyanosis_index * 100.0,
                spectral.erythema_index * 100.0,
                spectral.specular_roughness,
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
    });
}

/// Case-insensitive match for the Super Persona body-control filter. Matches
/// canonical name, registry label, group label and side label.
fn super_persona_control_matches(spec: &BodyControlSpec, needle: &str) -> bool {
    let needle = needle.trim().to_lowercase();
    if needle.is_empty() {
        return true;
    }
    let side = spec.side.map_or("", BodyControlSide::label);
    format!("{} {} {} {side}", spec.name, spec.label, spec.group.label())
        .to_lowercase()
        .contains(&needle)
}

/// Registry body controls shown for one Studio group, in registry order, after
/// the Super Persona search filter.
fn super_persona_group_controls(
    group: BodyControlGroup,
    filter: &str,
) -> Vec<&'static BodyControlSpec> {
    BodyControlRegistry::in_group(group)
        .filter(|spec| super_persona_control_matches(spec, filter))
        .collect()
}

/// Concise Studio summary of the attached Humanoit 29-control macro snapshot.
fn humanoit_macro_summary(state: &HumanoitMacroState) -> String {
    let count = state.override_count();
    if count == 0 {
        return "Humanoit macro — 0 override(s); upstream defaults (height=173, others 0)"
            .to_string();
    }
    let mut parts: Vec<String> = state
        .overrides()
        .take(6)
        .map(|(id, value)| format!("{}={value}", id.name()))
        .collect();
    if count > parts.len() {
        parts.push(format!("+{} more", count - parts.len()));
    }
    format!("Humanoit macro — {count} override(s): {}", parts.join(", "))
}

/// Concise Studio summary of the attached CharacterDocument animation clip
/// receipts: name, channel/sampler counts and hashes (first 3, then `+N more`).
fn animation_clip_summary(
    clips: Option<&std::collections::BTreeMap<String, CharacterAnimationClip>>,
) -> String {
    let Some(clips) = clips else {
        return "No CharacterDocument attached.".to_string();
    };
    if clips.is_empty() {
        return "No animation clips attached.".to_string();
    }
    let mut parts: Vec<String> = clips
        .values()
        .take(3)
        .map(|clip| {
            format!(
                "{} ({} ch, {} sampler(s), clip sha256 {}, source {} B sha256 {})",
                clip.clip_name,
                clip.channels,
                clip.samplers,
                clip.clip_sha256,
                clip.source_bytes,
                clip.source_sha256
            )
        })
        .collect();
    if clips.len() > parts.len() {
        parts.push(format!("+{} more", clips.len() - parts.len()));
    }
    format!("Animation clips — {}: {}", clips.len(), parts.join("; "))
}

/// Concise Studio summary of the stored identity sculpt snapshot.
fn identity_sculpt_summary(sculpt: Option<&SuperPersonaIdentitySculpt>) -> String {
    let Some(sculpt) = sculpt else {
        return "No identity sculpt.".to_string();
    };
    format!(
        "Identity sculpt — {} rest vertex(s), {} triangle(s); {} sculpt vertex(s), {} sculpt triangle(s)",
        sculpt.rest.len(),
        sculpt.triangles.len(),
        sculpt.sculpt_positions.len(),
        sculpt.sculpt_triangles.len()
    )
}

/// Concise Studio summary of the document-local provider job ledger.
fn provider_job_ledger_summary(ledger: Option<&ProviderJobLedger>) -> String {
    let Some(ledger) = ledger else {
        return "No provider job ledger.".to_string();
    };
    let mut parts: Vec<String> = ledger
        .iter()
        .take(3)
        .map(|(id, job)| format!("{id}: {:?}", job.state()))
        .collect();
    let total = ledger.iter().count();
    if total == 0 {
        return "Provider job ledger — 0 job(s)".to_string();
    }
    if total > parts.len() {
        parts.push(format!("+{} more", total - parts.len()));
    }
    format!(
        "Provider job ledger — {} job(s): {}",
        total,
        parts.join("; ")
    )
}

/// Concise Studio summary of the attached CharacterDocument garment receipts:
/// garment id, relative `.glb` path, byte count and SHA-256 (first 3, then
/// `+N more`).
fn character_garment_summary(
    garments: Option<&std::collections::BTreeMap<String, CharacterGarmentAttachment>>,
) -> String {
    let Some(garments) = garments else {
        return "No CharacterDocument attached.".to_string();
    };
    if garments.is_empty() {
        return "No garment attachments.".to_string();
    }
    let mut parts: Vec<String> = garments
        .iter()
        .take(3)
        .map(|(id, garment)| {
            format!(
                "{id} → {} ({} B, sha256 {})",
                garment.relative_path, garment.bytes, garment.sha256
            )
        })
        .collect();
    if garments.len() > parts.len() {
        parts.push(format!("+{} more", garments.len() - parts.len()));
    }
    format!(
        "Garment attachments — {}: {}",
        garments.len(),
        parts.join("; ")
    )
}

/// Concise Studio summary of the attached CharacterDocument authored-groom
/// receipt: curve packet, byte counts and SHA-256 hashes.
fn character_authored_groom_summary(groom: Option<&CharacterGroomReceipt>) -> String {
    let Some(groom) = groom else {
        return "No authored groom attached.".to_string();
    };
    format!(
        "Authored groom — curves {} ({} B, sha256 {}); binding {} ({} B, sha256 {})",
        groom.curves_relative_path(),
        groom.curves_bytes(),
        groom.curves_sha256(),
        groom.binding_relative_path(),
        groom.binding_bytes(),
        groom.binding_sha256(),
    )
}

/// Concise Studio summary of the attached CharacterDocument rights ledger.
fn character_rights_ledger_summary(ledger: Option<&RightsLedger>) -> String {
    let Some(ledger) = ledger else {
        return "No character rights ledger attached.".to_string();
    };
    if ledger.is_empty() {
        return "Character rights ledger — 0 record(s)".to_string();
    }
    let mut parts: Vec<String> = ledger
        .records()
        .take(3)
        .map(|record| {
            let license = record.license_id.as_deref().unwrap_or("no licence");
            format!(
                "{} ({license}, {:?})",
                record.asset_id, record.redistribution
            )
        })
        .collect();
    if ledger.len() > parts.len() {
        parts.push(format!("+{} more", ledger.len() - parts.len()));
    }
    format!(
        "Character rights ledger — {} record(s): {}",
        ledger.len(),
        parts.join("; ")
    )
}

/// Consumes the Studio's pending "Place pinned CharacterDocument in scene"
/// request and dispatches the built `EditorCommand` through the editor's
/// existing command journal (`ForeplayEditorApp::execute_command`).
///
/// Placement only inserts a scene node that references the attached
/// CharacterDocument revision with the existing `persona_document` /
/// `persona_document_revision` properties. It never mutates the
/// CharacterDocument or the Super Persona program: those stay governed by
/// `SuperPersonaProgram::apply` receipts. Undo/redo of the resulting
/// `EditorCommand` restores the scene node through the normal editor journal.
///
/// Returns the inserted node id when a placement happened.
pub fn consume_super_persona_scene_placement(
    app: &mut crate::ForeplayEditorApp,
) -> Result<Option<NodeId>, String> {
    if !std::mem::take(&mut app.persona_studio_panel.super_persona_place_pending) {
        return Ok(None);
    }
    let Some(scene_file) =
        crate::worldcraft::persona_sandbox::active_scene_file(app).map(Path::to_path_buf)
    else {
        let message = "Save the scene first: a Super Persona placement needs a scene file for the relative CharacterDocument reference.".to_string();
        app.persona_studio_panel.last_status = Some(format!("Error: {message}"));
        return Err(message);
    };
    let command = match app
        .persona_studio_panel
        .super_persona
        .scene_placement_command(&app.session.tree.active_scene, &scene_file)
    {
        Ok(command) => command,
        Err(error) => {
            app.persona_studio_panel.last_status = Some(format!("Error: {error}"));
            return Err(error);
        }
    };
    let (node_id, revision) = match &command {
        EditorCommand::InsertNode { node } => (
            node.id,
            node.properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT_REVISION)
                .and_then(|value| match value {
                    IrValue::I64(revision) => Some(*revision),
                    _ => None,
                })
                .unwrap_or_default(),
        ),
        _ => {
            let message =
                "Super Persona placement must be an EditorCommand::InsertNode".to_string();
            app.persona_studio_panel.last_status = Some(format!("Error: {message}"));
            return Err(message);
        }
    };
    app.execute_command(command);
    if !app.session.tree.active_scene.nodes.contains_key(&node_id) {
        let message =
            "Could not place the Super Persona CharacterDocument in the scene.".to_string();
        app.persona_studio_panel.last_status = Some(format!("Error: {message}"));
        return Err(message);
    }
    app.selected_node = Some(node_id);
    app.persona_studio_panel.last_status = Some(format!(
        "Placed Super Persona CharacterDocument revision {revision} in the scene via EditorCommand"
    ));
    Ok(Some(node_id))
}

/// Camera angle used to review a GLB in Persona Studio.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PersonaSourceAngle {
    #[default]
    Studio,
    Front,
    Profile,
}

/// Source preview mode for the imported character.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum PersonaSourceHair {
    #[default]
    Cards,
    /// Source-card control for the same skeletal head turn used by the groom.
    CardsTurn {
        frame: u16,
    },
    LegacyCutout,
    StrandDetail,
    /// Render guide-driven locks over localized crown and fringe backing.
    VolumetricGroom {
        frame: Option<u16>,
    },
    /// Play the head turn with source gaze, blink, and a restrained smile.
    FacialPerformance {
        frame: u16,
    },
    /// Volumetric groom under an authored source-GLB animation clip sampled at
    /// `time` (e.g. `Persona neck check` / `Persona forearm check`). Bounded
    /// round-45 pose path; defaults never select this variant.
    VolumetricGroomClip {
        clip: &'static str,
        time: f32,
    },
}

/// Inspects a local character source and optionally saves its rest-pose preview.
pub fn inspect_character_source(path: &Path, png: Option<&Path>) -> Result<Vec<String>, String> {
    inspect_character_source_view(path, png, PersonaSourceAngle::Studio, false)
}

/// Inspects a local character source with explicit angle and head framing.
pub fn inspect_character_source_view(
    path: &Path,
    png: Option<&Path>,
    angle: PersonaSourceAngle,
    focus_head: bool,
) -> Result<Vec<String>, String> {
    inspect_character_source_comparison(path, png, angle, focus_head, PersonaSourceHair::Cards)
}

/// Optional per-parameter hair-look overrides for H19 calibration captures.
///
/// `None` fields keep the Studio authored-groom defaults (Round 14):
/// melanin 0.83, pheomelanin redness 0.60, longitudinal roughness 0.55,
/// azimuthal roughness 0.75, cuticle tilt 0.058 rad, dual-lobe gain 1.15,
/// tint 1 / 0.85 / 0.72. `--hair-round12-look` restores the Round-12 values
/// (redness 0.24, tint 1/1/1); `--hair-legacy-look` the Round 9/10 look.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PersonaSourceHairLook {
    pub melanin: Option<f32>,
    pub pheomelanin_redness: Option<f32>,
    pub roughness_longitudinal: Option<f32>,
    pub roughness_azimuthal: Option<f32>,
    pub cuticle_tilt_rad: Option<f32>,
    pub dual_lobe_gain: Option<f32>,
    /// Round 14 hue calibration: linear RGB multiplier for the strand tint.
    pub tint_rgb: Option<[f32; 3]>,
    /// Round 15 H05 probe: multiplier on the dual-scatter (multiple bounce) weight.
    pub dual_scatter_scale: Option<f32>,
    /// Round 17 H06 probe: self-shadow transmittance strength (1 = full).
    pub shadow_strength: Option<f32>,
    /// Round 17 H06 probe: energy-conserving diffuse fill weight.
    pub shadow_fill: Option<f32>,
    /// Round 19 H06 probe: chroma retention of the fill albedo (1 = full,
    /// 0 = achromatic).
    pub shadow_fill_chroma: Option<f32>,
    /// Round 20 H06: derive fill/chroma from the mean source-tint saturation
    /// (1 = on). Defaults on for `--hair-self-shadow` when no manual
    /// shadow_fill / shadow_fill_chroma override is given.
    pub shadow_normalize: Option<f32>,
    /// Round 24 coarse LOD tier: Catmull-Rom sub-segments per authored edge
    /// (1 = compact tier, 2 = Studio default).
    pub hero_subdivisions: Option<u32>,
}

pub fn inspect_character_source_comparison(
    path: &Path,
    png: Option<&Path>,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
) -> Result<Vec<String>, String> {
    inspect_character_source_comparison_with_strand_budget(
        path,
        png,
        angle,
        focus_head,
        hair,
        None,
        false,
        None,
        PersonaSourceHairLook::default(),
    )
}

/// Same as [`inspect_character_source_comparison`], with an explicit authored
/// groom render budget.
///
/// `None` keeps the Studio default (20,000 sampled curves). `Some(0)` renders
/// the same character without its authored groom (the groomless reference
/// used by `hair_metrics.json`). `Some(n)` samples at most `n` of the pinned
/// curves in source order; pass `authored_groom.curve_count()` (68,005 for the
/// pinned Tina study) to draw every curve at the same camera.
///
/// `hair_self_shadow` builds the `HairVolumeVoxelGrid` from the rendered
/// curves and uploads it for Beer-Lambert self-shadowing (H06). It is opt-in
/// because the H06 gate (spec p95/p50 down) is not met yet.
pub fn inspect_character_source_comparison_with_strand_budget(
    path: &Path,
    png: Option<&Path>,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
    strand_budget: Option<usize>,
    hair_self_shadow: bool,
    hair_vertex_colours: Option<&Path>,
    hair_look: PersonaSourceHairLook,
) -> Result<Vec<String>, String> {
    use image::ImageEncoder;

    let mut report = source_intake::inspect_with_hair(
        path,
        angle,
        focus_head,
        hair,
        strand_budget,
        hair_self_shadow,
        hair_vertex_colours,
        hair_look,
    )?;
    if let Some(output) = png {
        let preview = report
            .preview
            .as_ref()
            .ok_or("This source has no GLB preview to save")?;
        let size = source_intake::PREVIEW_SIZE;
        let mut encoded = Vec::new();
        image::codecs::png::PngEncoder::new(&mut encoded)
            .write_image(&preview.rgba, size, size, image::ExtendedColorType::Rgba8)
            .map_err(|error| error.to_string())?;
        use std::io::Write;
        std::fs::File::create_new(output)
            .and_then(|mut file| file.write_all(&encoded))
            .map_err(|error| error.to_string())?;
    }
    report.details.insert(0, report.title);
    Ok(report.details)
}

/// Active sub-tab inside [`PersonaStudioPanel`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum PersonaStudioTab {
    #[default]
    Body,
    Face,
    Hair,
    Clothing,
    Skin,
    ReaImport,
}

impl PersonaStudioTab {
    /// Ordered list of all 6 Persona Studio tabs.
    pub const ALL: [Self; 6] = [
        Self::Body,
        Self::Face,
        Self::Hair,
        Self::Clothing,
        Self::Skin,
        Self::ReaImport,
    ];

    /// Human-readable tab title.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Body => "Body",
            Self::Face => "Face",
            Self::Hair => "Hair",
            Self::Clothing => "Clothing",
            Self::Skin => "Skin",
            Self::ReaImport => "REA Import",
        }
    }
}

/// Quick-pose and scan-calibration presets for the Persona `FaceBoard`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum FaceBoardPreset {
    #[default]
    Neutral,
    Smile,
    Blink,
    JawOpen,
    Surprise,
    Frown,
    VisemeAA,
    VisemeOO,
    ScanCalibrationAPose,
}

impl FaceBoardPreset {
    /// Ordered list of all FaceBoard presets.
    pub const ALL: [Self; 9] = [
        Self::Neutral,
        Self::Blink,
        Self::Smile,
        Self::JawOpen,
        Self::Surprise,
        Self::Frown,
        Self::VisemeAA,
        Self::VisemeOO,
        Self::ScanCalibrationAPose,
    ];

    /// Human-readable button label for the preset.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Neutral => "Neutral",
            Self::Smile => "Smile",
            Self::Blink => "Blink",
            Self::JawOpen => "Jaw open",
            Self::Surprise => "Surprise",
            Self::Frown => "Frown",
            Self::VisemeAA => "Viseme AA",
            Self::VisemeOO => "Viseme OO",
            Self::ScanCalibrationAPose => "Scan Calibration A-Pose",
        }
    }

    /// Target FACS channel weights for this preset.
    #[must_use]
    pub const fn channels(self) -> &'static [(FacsControl, f32)] {
        match self {
            Self::Neutral | Self::ScanCalibrationAPose => &[],
            Self::Blink => PersonaFacePose::Blink.channels(),
            Self::JawOpen => PersonaFacePose::JawOpen.channels(),
            Self::Smile => PersonaFacePose::Smile.channels(),
            Self::Surprise => &[
                (FacsControl::JawOpen, 0.70),
                (FacsControl::BrowInnerUp, 0.85),
                (FacsControl::BrowOuterUpLeft, 0.75),
                (FacsControl::BrowOuterUpRight, 0.75),
                (FacsControl::EyeWideLeft, 0.60),
                (FacsControl::EyeWideRight, 0.60),
            ],
            Self::Frown => &[
                (FacsControl::MouthFrownLeft, 0.80),
                (FacsControl::MouthFrownRight, 0.80),
                (FacsControl::BrowDownLeft, 0.65),
                (FacsControl::BrowDownRight, 0.65),
            ],
            Self::VisemeAA => &[
                (FacsControl::JawOpen, 0.75),
                (FacsControl::MouthLowerDownLeft, 0.30),
                (FacsControl::MouthLowerDownRight, 0.30),
            ],
            Self::VisemeOO => &[
                (FacsControl::JawOpen, 0.35),
                (FacsControl::MouthPucker, 0.85),
                (FacsControl::MouthFunnel, 0.65),
            ],
        }
    }
}

/// Physical fabric presets driving garment XPBD drape and serialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FabricPreset {
    #[default]
    Cotton,
    Silk,
    Denim,
    HeavyWool,
    Leather,
    AthleticMesh,
}

impl FabricPreset {
    pub const ALL: [Self; 6] = [
        Self::Cotton,
        Self::Silk,
        Self::Denim,
        Self::HeavyWool,
        Self::Leather,
        Self::AthleticMesh,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cotton => "Cotton",
            Self::Silk => "Silk",
            Self::Denim => "Denim",
            Self::HeavyWool => "Heavy Wool",
            Self::Leather => "Leather",
            Self::AthleticMesh => "Athletic Mesh",
        }
    }

    /// `(stiffness, damping, areal_weight_gsm, friction)` physical baseline.
    #[must_use]
    pub const fn defaults(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Cotton => (0.72, 0.16, 165.0, 0.48),
            Self::Silk => (0.28, 0.08, 65.0, 0.20),
            Self::Denim => (0.91, 0.24, 410.0, 0.68),
            Self::HeavyWool => (0.84, 0.30, 520.0, 0.74),
            Self::Leather => (0.96, 0.34, 640.0, 0.58),
            Self::AthleticMesh => (0.42, 0.11, 130.0, 0.32),
        }
    }
}

/// Wired garment XPBD drape profile replacing the old dummy stiffness/damping sliders.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FabricDrapeProfile {
    pub preset: FabricPreset,
    pub custom_override: bool,
    /// Stretch/seam stiffness in `0.05..=1.0`.
    pub stiffness: f32,
    /// Velocity drape damping in `0.0..=0.8`.
    pub damping: f32,
    /// Fabric areal mass in grams per square metre (`40..=700 g/m²`).
    pub areal_weight_gsm: f32,
    /// Skin-to-fabric contact friction coefficient (`0.05..=1.0`).
    pub friction: f32,
}

impl Default for FabricDrapeProfile {
    fn default() -> Self {
        Self::from_preset(FabricPreset::Cotton)
    }
}

impl FabricDrapeProfile {
    #[must_use]
    pub const fn from_preset(preset: FabricPreset) -> Self {
        let (stiffness, damping, areal_weight_gsm, friction) = preset.defaults();
        Self {
            preset,
            custom_override: false,
            stiffness,
            damping,
            areal_weight_gsm,
            friction,
        }
    }

    pub fn apply_preset(&mut self, preset: FabricPreset) {
        *self = Self::from_preset(preset);
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Derived XPBD stretch compliance in `m/N` (lower = stiffer seam response).
    #[must_use]
    pub fn xpbd_compliance(&self) -> f32 {
        let s = if self.stiffness.is_finite() {
            self.stiffness.clamp(0.05, 1.0)
        } else {
            0.72
        };
        let mass_kg_m2 = if self.areal_weight_gsm.is_finite() {
            self.areal_weight_gsm.clamp(40.0, 700.0) * 0.001
        } else {
            0.165
        };
        ((1.0 - s).powi(2) * 4.5e-3 + 1.0e-5) / mass_kg_m2.max(0.04)
    }

    /// Derived bending rigidity factor in `0.0..=1.0`.
    #[must_use]
    pub fn bend_stiffness(&self) -> f32 {
        let s = if self.stiffness.is_finite() {
            self.stiffness.clamp(0.05, 1.0)
        } else {
            0.72
        };
        let w_norm = if self.areal_weight_gsm.is_finite() {
            ((self.areal_weight_gsm - 40.0) / 660.0).clamp(0.0, 1.0)
        } else {
            0.2
        };
        (0.55 * s + 0.45 * w_norm).clamp(0.02, 1.0)
    }

    /// Estimated free-hem gravity sag in millimetres under 1 g.
    #[must_use]
    pub fn gravity_sag_mm(&self) -> f32 {
        let d = if self.damping.is_finite() {
            self.damping.clamp(0.0, 0.8)
        } else {
            0.16
        };
        let f = if self.friction.is_finite() {
            self.friction.clamp(0.05, 1.0)
        } else {
            0.48
        };
        let w_norm = if self.areal_weight_gsm.is_finite() {
            (self.areal_weight_gsm / 165.0).clamp(0.25, 4.5)
        } else {
            1.0
        };
        let soft = (1.05 - self.stiffness.clamp(0.05, 1.0)).max(0.05);
        (14.0 * soft * w_norm * (1.0 - 0.15 * f - 0.08 * d)).clamp(0.3, 95.0)
    }

    /// Compact one-line summary for UI telemetry.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let mode = if self.custom_override {
            "custom"
        } else {
            "preset"
        };
        format!(
            "{} ({mode}) · {:.0} g/m² · stiff {:.2} · damp {:.2} · fric {:.2} · bend {:.2} · sag {:.1} mm · comp {:.2e}",
            self.preset.label(),
            self.areal_weight_gsm,
            self.stiffness,
            self.damping,
            self.friction,
            self.bend_stiffness(),
            self.gravity_sag_mm(),
            self.xpbd_compliance(),
        )
    }

    /// Structured serialization summary for garment pipelines and preview manifests.
    #[must_use]
    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "preset": self.preset.label(),
            "custom_override": self.custom_override,
            "stiffness": self.stiffness,
            "damping": self.damping,
            "areal_weight_gsm": self.areal_weight_gsm,
            "friction": self.friction,
            "xpbd_compliance": self.xpbd_compliance(),
            "bend_stiffness": self.bend_stiffness(),
            "gravity_sag_mm": self.gravity_sag_mm(),
        })
    }

    /// Deterministic FNV-1a 64-bit hash folded into preview invalidation stamps.
    #[must_use]
    pub fn revision_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mix_f32 = |state: &mut u64, v: f32| {
            let c = if v.is_finite() && v != 0.0 { v } else { 0.0 };
            mix(state, &c.to_bits().to_le_bytes());
        };
        mix(&mut h, &[self.preset as u8, u8::from(self.custom_override)]);
        mix_f32(&mut h, self.stiffness);
        mix_f32(&mut h, self.damping);
        mix_f32(&mut h, self.areal_weight_gsm);
        mix_f32(&mut h, self.friction);
        h
    }
}

fn skin_params_hash(skin: &SkinComplexionParams) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for v in [skin.melanin, skin.hemoglobin_flush] {
        let c = if v.is_finite() && v != 0.0 { v } else { 0.0 };
        for &b in &c.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StudioPreviewHashes {
    lookdev: u64,
    fabric: u64,
    body_studio: u64,
    skin: u64,
}

impl Default for StudioPreviewHashes {
    fn default() -> Self {
        Self {
            lookdev: StudioLookdevRig::default().render_hash(),
            fabric: FabricDrapeProfile::default().revision_hash(),
            body_studio: BiologicalBodyStudioState::default().state_hash(),
            skin: skin_params_hash(&SkinComplexionParams::default()),
        }
    }
}

/// Dockable Persona Studio editor panel backed by [`PersonaMcpSession`].
#[derive(Debug)]
pub struct PersonaStudioPanel {
    pub session: PersonaMcpSession,
    pub active_tab: PersonaStudioTab,
    pub selected_expression_index: usize,
    pub draft_atlas_cols: u32,
    pub draft_atlas_rows: u32,
    /// Wired fabric drape preset & XPBD parameters for the Clothing tab.
    pub fabric_drape: FabricDrapeProfile,
    /// Physical portrait lens, lighting rig, turntable, and live auto-preview state.
    pub lookdev_rig: StudioLookdevRig,
    /// Accumulated turntable spin clock in seconds for render rate-limiting.
    turntable_clock_s: f64,
    /// Turntable clock value at the last preview render.
    turntable_last_render_s: f64,
    /// Yaw angle (degrees) at the last preview render.
    turntable_last_rendered_yaw_deg: f32,
    /// Wired non-yaw lookdev hash at the last preview render so lens/lighting
    /// edits during auto-spin bypass the turntable throttle immediately.
    turntable_last_non_yaw_hash: u64,
    /// Bilateral 17-muscle/13-fat/15-bone layers, pose flex, soft-tissue & scan-bake state.
    pub body_studio: BiologicalBodyStudioState,
    pub selected_rea_source: ReaSourceKind,
    pub rea_budget: ReaBudgetTarget,
    pub last_rea_plan: Option<ReaExtractionPlan>,
    pub last_status: Option<String>,
    /// Revisioned character-authoring session over a saved Super Persona
    /// project. Independent of the live [`PersonaMcpSession`] above.
    pub super_persona: SuperPersonaSession,
    /// Text contents of the Studio's Super Persona project path field.
    pub super_persona_path_input: String,
    /// Case-insensitive filter for the registry-driven Super Persona body
    /// control list (empty shows every control).
    pub super_persona_control_filter: String,
    /// Text contents of the Super Persona `SetTitle` field.
    pub super_persona_title_input: String,
    /// CharacterDocument path for the Super Persona attach command.
    pub super_persona_character_document_input: String,
    /// JSON object of `control/name -> number` for `SetCharacterControls`.
    pub super_persona_character_controls_json: String,
    /// Path to an `MhpkgLookSpec` look-settings JSON file for `ReplaceLook`.
    pub super_persona_look_input: String,
    /// Path to a `foreplay.persona.humanoit-body-macro/1` JSON file for
    /// `SetHumanoitMacro`.
    pub super_persona_humanoit_macro_input: String,
    /// Set by the "Place pinned CharacterDocument in scene" button during draw;
    /// consumed by the Persona Studio tab viewer after the panel draw.
    pub super_persona_place_pending: bool,
    /// Path to a CharacterDocument rights ledger JSON file, or an inline JSON
    /// object, for `SetCharacterRightsLedger`.
    pub super_persona_rights_ledger_input: String,
    /// `.pgbind` authored-groom binding path relative to the CharacterDocument
    /// folder, for `SetCharacterAuthoredGroom`.
    pub super_persona_groom_binding_input: String,
    /// `.pgdraw` authored-groom curve packet path relative to the
    /// CharacterDocument folder, for `SetCharacterAuthoredGroom`.
    pub super_persona_groom_curves_input: String,
    /// Garment id (map key) for `SetCharacterGarment` / `ClearCharacterGarment`.
    pub super_persona_garment_id_input: String,
    /// `.glb` garment sidecar path relative to the CharacterDocument folder,
    /// for `SetCharacterGarment`.
    pub super_persona_garment_glb_input: String,
    /// Exact source-GLB animation clip name for `SetCharacterAnimationClip` /
    /// `ClearCharacterAnimationClip`.
    pub super_persona_animation_clip_input: String,
    /// Inline `SuperPersonaIdentitySculpt` JSON or a JSON file path for
    /// `SetIdentitySculpt`.
    pub super_persona_identity_sculpt_input: String,
    /// Inline `ProviderJobLedger` JSON or a JSON file path for
    /// `BeginProviderJobSubmission`.
    pub super_persona_provider_ledger_input: String,
    /// Job id inside the provider ledger for `BeginProviderJobSubmission`.
    pub super_persona_provider_job_id_input: String,
    /// Exact request text (UTF-8 bytes) for `BeginProviderJobSubmission`; its
    /// SHA-256 must match the approved request's `payload_digest`.
    pub super_persona_provider_request_input: String,
    /// Text contents of the Studio's local MHR preview-base GLB path field.
    pub super_persona_base_input: String,
    /// Whether the Studio renders the procedural skin look (albedo + normal +
    /// SRMF from `foreplay-persona::skin_synthesis`) instead of clay.
    pub super_persona_preview_skin: bool,
    super_persona_preview_ui: SuperPersonaPreviewUi,
    /// Round-40 opt-in: feed the attached `MhpkgLookSpec` through its typed
    /// `RuntimeLookDocument` preview parameters when rendering the MHR skin
    /// preview. Default false keeps the legacy preview unchanged.
    pub super_persona_preview_use_runtime_look: bool,
    /// Round-35 opt-in DnaV28Character preview checkbox (default false, so
    /// the existing MHR body-controls/macro preview remains the default).
    pub super_persona_dna_v28_preview: bool,
    super_persona_dna_v28_preview_ui: DnaV28PreviewUi,
    /// Multi-bus `.fipack` (`FPACK01` / `FPACK02`) router & OSC/MIDI bus controls.
    pub super_persona_instinct: SuperPersonaInstinctState,
    portrait: FacePreview,
    face_studio: foreplay_face_studio::FaceStudioPanel,
    source_intake: SourceIntake,
}

/// Identity of the derived preview frame a rendered preview belongs to.
///
/// Only includes parameters actually consumed by
/// `render_super_persona_preview()` so unwired fabric drape edits,
/// `live_auto_preview` toggles, or sub-threshold turntable ticks never thrash
/// redundant GPU re-renders.
#[derive(Clone, Debug, PartialEq)]
struct SuperPersonaPreviewStamp {
    revision: u64,
    source_path: PathBuf,
    moved_vertices: usize,
    max_displacement_bits: u32,
    override_count: usize,
    /// False = round-5 clay path, true = procedural skin-look textures.
    skin: bool,
    /// Which persisted state the pixels were rendered from.
    source: PreviewGeometrySource,
    /// Hash of complexion parameters consumed by the preview path.
    skin_hash: u64,
    /// Strictly `StudioLookdevRig::camera_and_lighting_hash()`.
    lookdev_hash: u64,
    /// Non-zero when rendered via Live Biological Body Preview; zero for MHR.
    bio_preview_hash: u64,
}

impl SuperPersonaPreviewStamp {
    fn of(preview: &SuperPersonaPreview, skin: bool) -> Self {
        Self::of_with_hashes(
            preview,
            skin,
            StudioPreviewHashes::default().skin,
            StudioLookdevRig::default().camera_and_lighting_hash(),
        )
    }

    #[allow(dead_code)]
    fn of_with_skin_hash(preview: &SuperPersonaPreview, skin: bool, skin_hash: u64) -> Self {
        Self::of_with_hashes(
            preview,
            skin,
            skin_hash,
            StudioLookdevRig::default().camera_and_lighting_hash(),
        )
    }

    fn of_with_hashes(
        preview: &SuperPersonaPreview,
        skin: bool,
        skin_hash: u64,
        lookdev_hash: u64,
    ) -> Self {
        Self {
            revision: preview.revision,
            source_path: preview.source_path.clone(),
            moved_vertices: preview.moved_vertices,
            max_displacement_bits: preview.max_displacement_m.to_bits(),
            override_count: preview.override_count,
            skin,
            source: PreviewGeometrySource::BodyControls,
            skin_hash,
            lookdev_hash,
            bio_preview_hash: 0,
        }
    }

    #[allow(dead_code)]
    fn of_macro(preview: &SuperPersonaMacroPreview, skin: bool) -> Self {
        Self::of_macro_with_hashes(
            preview,
            skin,
            StudioPreviewHashes::default().skin,
            StudioLookdevRig::default().camera_and_lighting_hash(),
        )
    }

    #[allow(dead_code)]
    fn of_macro_with_skin_hash(
        preview: &SuperPersonaMacroPreview,
        skin: bool,
        skin_hash: u64,
    ) -> Self {
        Self::of_macro_with_hashes(
            preview,
            skin,
            skin_hash,
            StudioLookdevRig::default().camera_and_lighting_hash(),
        )
    }

    fn of_macro_with_hashes(
        preview: &SuperPersonaMacroPreview,
        skin: bool,
        skin_hash: u64,
        lookdev_hash: u64,
    ) -> Self {
        Self {
            revision: preview.revision,
            source_path: preview.source_path.clone(),
            moved_vertices: preview.moved_vertices,
            max_displacement_bits: preview.max_displacement_m.to_bits(),
            override_count: preview.override_count,
            skin,
            source: PreviewGeometrySource::HumanoitMacro,
            skin_hash,
            lookdev_hash,
            bio_preview_hash: 0,
        }
    }

    fn of_biological(
        archetype: foreplay_people::BodyArchetype,
        skin_hash: u64,
        lookdev_hash: u64,
        bio_preview_hash: u64,
    ) -> Self {
        Self {
            revision: 0,
            source_path: PathBuf::from(format!("biological://{}", archetype.name())),
            moved_vertices: 0,
            max_displacement_bits: 0,
            override_count: 0,
            skin: true,
            source: PreviewGeometrySource::BodyControls,
            skin_hash,
            lookdev_hash,
            bio_preview_hash: bio_preview_hash.max(1),
        }
    }
}

/// Studio-local (never persisted) render of the derived MHR preview.
struct SuperPersonaPreviewUi {
    stamp: Option<SuperPersonaPreviewStamp>,
    last_attempted_stamp: Option<SuperPersonaPreviewStamp>,
    size: u32,
    rgba: Option<Vec<u8>>,
    texture: Option<egui::TextureHandle>,
    error: Option<String>,
}

/// Studio-local (never persisted) state for the round-35 opt-in
/// `DnaV28Character` preview (MC Tina face DNA 2.8).
#[derive(Default)]
struct DnaV28PreviewUi {
    frame: Option<crate::dna_v28_preview::DnaV28PreviewFrame>,
    source_path: Option<PathBuf>,
    rgba: Option<Vec<u8>>,
    texture: Option<egui::TextureHandle>,
    error: Option<String>,
}

impl std::fmt::Debug for DnaV28PreviewUi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DnaV28PreviewUi")
            .field("has_frame", &self.frame.is_some())
            .field("source_path", &self.source_path)
            .field("has_rgba", &self.rgba.is_some())
            .field("has_texture", &self.texture.is_some())
            .field("error", &self.error)
            .finish()
    }
}

impl Default for SuperPersonaPreviewUi {
    fn default() -> Self {
        Self {
            stamp: None,
            last_attempted_stamp: None,
            size: super_persona_preview::PREVIEW_RENDER_SIZE,
            rgba: None,
            texture: None,
            error: None,
        }
    }
}

impl std::fmt::Debug for SuperPersonaPreviewUi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SuperPersonaPreviewUi")
            .field("stamp", &self.stamp)
            .field("last_attempted_stamp", &self.last_attempted_stamp)
            .field("size", &self.size)
            .field("has_rgba", &self.rgba.is_some())
            .field("has_texture", &self.texture.is_some())
            .field("error", &self.error)
            .finish()
    }
}

#[derive(Default)]
struct SourceIntake {
    path: String,
    pending: Option<mpsc::Receiver<Result<source_intake::SourceReport, String>>>,
    result: Option<Result<source_intake::SourceReport, String>>,
    texture: Option<egui::TextureHandle>,
    morph_pending: Option<mpsc::Receiver<Result<source_intake::SourcePreview, String>>>,
    morph_dirty: bool,
    morph_status: Option<Result<String, String>>,
    preview_error: Option<String>,
    export_path: String,
    saved_path: Option<PathBuf>,
    angle: PersonaSourceAngle,
    focus_head: bool,
    use_groom_preview: bool,
    facial_performance: bool,
    rendered_facial_pose: Option<source_intake::RenderedFacialPose>,
    rendered_groom: Option<String>,
    groom_frame: u16,
    dimensional_playback: dimensional_playback::DimensionalPlayback,
}

impl std::fmt::Debug for SourceIntake {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceIntake")
            .field("path", &self.path)
            .field("pending", &self.pending.is_some())
            .finish_non_exhaustive()
    }
}

impl SourceIntake {
    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.path = path.to_string_lossy().into_owned();
        let (sender, receiver) = mpsc::sync_channel(1);
        self.pending = Some(receiver);
        self.texture = None;
        self.result = None;
        self.morph_pending = None;
        self.morph_status = None;
        self.preview_error = None;
        self.morph_dirty = false;
        self.saved_path = None;
        self.angle = PersonaSourceAngle::Studio;
        self.focus_head = false;
        self.use_groom_preview = false;
        self.facial_performance = false;
        self.rendered_facial_pose = None;
        self.rendered_groom = None;
        self.groom_frame = 0;
        self.dimensional_playback = Default::default();
        self.export_path = path
            .with_extension("edited.glb")
            .to_string_lossy()
            .into_owned();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = sender.send(source_intake::inspect(
                &path,
                PersonaSourceAngle::Studio,
                false,
            ));
            ctx.request_repaint();
        });
    }

    fn show_preview(&mut self, preview: source_intake::SourcePreview, ui: &Ui) {
        let size = source_intake::PREVIEW_SIZE as usize;
        let frame = egui::ColorImage::from_rgba_unmultiplied([size, size], &preview.rgba);
        if self.dimensional_playback.active()
            && let Some(texture) = &mut self.texture
        {
            texture.set(frame, egui::TextureOptions::LINEAR);
        } else {
            self.texture = Some(ui.ctx().load_texture(
                "persona-character-source",
                frame,
                egui::TextureOptions::LINEAR,
            ));
        }
        self.rendered_facial_pose = preview.facial_pose;
        self.rendered_groom = preview.groom.as_ref().map(ToString::to_string);
        if let Some(groom) = &preview.groom
            && let Some(asset) = self
                .result
                .as_mut()
                .and_then(|report| report.as_mut().ok())
                .and_then(|report| report.editable_glb.as_mut())
        {
            asset.groom.copy_bindings(&groom.recipe);
        }
    }

    fn draw(&mut self, ui: &mut Ui, scene_editor: bool) {
        if let Some(receiver) = &self.pending {
            let reply = match receiver.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("Character intake stopped".into()))
                }
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(mut reply) = reply {
                self.pending = None;
                if let Some(preview) = reply.as_mut().ok().and_then(|report| report.preview.take())
                {
                    self.show_preview(preview, ui);
                }
                if reply
                    .as_ref()
                    .ok()
                    .and_then(|report| report.editable_glb.as_ref())
                    .is_some_and(|asset| asset.dimensions.is_some())
                {
                    self.export_path = Path::new(&self.path)
                        .with_extension("revision")
                        .to_string_lossy()
                        .into_owned();
                }
                if reply
                    .as_ref()
                    .ok()
                    .and_then(|report| report.editable_glb.as_ref())
                    .is_some_and(|asset| asset.groom.is_authored())
                {
                    self.use_groom_preview = true;
                    self.focus_head = true;
                    self.morph_dirty = true;
                }
                self.result = Some(reply);
            }
        }
        if let Some(result) = self.dimensional_playback.poll() {
            match result {
                Ok(preview) => {
                    self.preview_error = None;
                    self.show_preview(preview, ui);
                }
                Err(error) => self.preview_error = Some(error),
            }
        }
        if let Some(receiver) = &self.morph_pending {
            match receiver.try_recv() {
                Ok(Ok(preview)) => {
                    self.morph_pending = None;
                    self.preview_error = None;
                    self.show_preview(preview, ui);
                }
                Ok(Err(error)) => {
                    self.morph_pending = None;
                    self.preview_error = Some(error);
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.morph_pending = None;
                    self.preview_error = Some("Preview stopped".into());
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }

        if !scene_editor {
            ui.horizontal_wrapped(|ui| {
                ui.hyperlink_to("Open Humanoit Editor", "https://humanoit.dev/editor");
                ui.label("Open a Persona character document, rigged GLB, Humanoit project, commercial DCC package, DNA file, or MHPKG.");
            });
            if self.pending.is_none()
                && let Some(path) = ui.input(|input| {
                    input
                        .raw
                        .dropped_files
                        .iter()
                        .map(|file| file.path())
                        .find(|path| {
                            path.is_dir()
                                || path
                                    .file_name()
                                    .and_then(|name| name.to_str())
                                    .is_some_and(|name| name.ends_with(".persona.json"))
                                || path.extension().is_some_and(|extension| {
                                    ["glb", "humanoit", "dna", "mhpkg", "zip"]
                                        .iter()
                                        .any(|kind| extension.eq_ignore_ascii_case(kind))
                                })
                        })
                        .map(Path::to_owned)
                })
            {
                self.open(path, ui.ctx());
            }
            ui.horizontal(|ui| {
                let path = ui.add_enabled(
                    self.pending.is_none(),
                    egui::TextEdit::singleline(&mut self.path)
                        .hint_text("Paste the local file or folder path"),
                );
                let submit = ui.add_enabled(
                    self.pending.is_none() && !self.path.trim().is_empty(),
                    egui::Button::new("Open character source"),
                );
                if submit.clicked()
                    || (submit.enabled()
                        && path.lost_focus()
                        && ui.input(|input| input.key_pressed(egui::Key::Enter)))
                {
                    self.open(PathBuf::from(self.path.trim()), ui.ctx());
                }
            });
        }

        if self.pending.is_some() || self.morph_pending.is_some() {
            ui.spinner();
        }
        if self
            .result
            .as_ref()
            .and_then(|result| result.as_ref().ok())
            .is_some_and(|report| report.editable_glb.is_some())
        {
            ui.horizontal_wrapped(|ui| {
                for (angle, label) in [
                    (PersonaSourceAngle::Studio, "Studio"),
                    (PersonaSourceAngle::Front, "Front"),
                    (PersonaSourceAngle::Profile, "Profile"),
                ] {
                    self.morph_dirty |=
                        ui.selectable_value(&mut self.angle, angle, label).changed();
                }
                self.morph_dirty |= ui.checkbox(&mut self.focus_head, "Focus head").changed();
            });
        }
        if let Some(supports_performance) = self
            .result
            .as_ref()
            .and_then(|result| result.as_ref().ok())
            .filter(|report| report.groom_preview_available)
            .map(|report| report.facial_performance_available)
        {
            ui.horizontal_wrapped(|ui| {
                self.morph_dirty |= ui
                    .checkbox(&mut self.use_groom_preview, "Procedural groom")
                    .changed();
                if self.use_groom_preview {
                    if supports_performance {
                        self.morph_dirty |= ui
                            .checkbox(&mut self.facial_performance, "Facial performance")
                            .changed();
                    }
                    let label = if self.facial_performance {
                        "Performance pose"
                    } else {
                        "Head turn pose"
                    };
                    self.morph_dirty |= ui
                        .add(egui::Slider::new(&mut self.groom_frame, 0..=36).text(label))
                        .changed();
                }
            });
        }
        if let Some(texture) = &self.texture {
            let size = ui.available_width().min(420.0).max(1.0);
            ui.add(egui::Image::new((texture.id(), egui::Vec2::splat(size))));
            if let Some(groom) = &self.rendered_groom {
                ui.label(groom);
            }
            if let Some(pose) = self.rendered_facial_pose {
                ui.label(format!("Rendered frame {} · {pose}", pose.frame))
                    .on_hover_text(
                        "Negative gaze points screen left. A blink of 1.00 is fully closed.",
                    );
            }
        }
        match &mut self.result {
            Some(Ok(report)) => {
                ui.strong(&report.title);
                if scene_editor {
                    ui.collapsing("Asset details", |ui| {
                        for detail in &report.details {
                            ui.label(detail);
                        }
                    });
                } else {
                    for detail in &report.details {
                        ui.label(detail);
                    }
                }
                if let Some(asset) = &mut report.editable_glb {
                    if self.use_groom_preview {
                        let range =
                            source_intake::MIN_GROOM_DENSITY..=source_intake::MAX_GROOM_DENSITY;
                        ui.horizontal_wrapped(|ui| {
                            self.morph_dirty |= ui
                                .add(
                                    egui::Slider::new(
                                        &mut asset.groom.fringe_density,
                                        range.clone(),
                                    )
                                    .text("Fringe density"),
                                )
                                .changed();
                            self.morph_dirty |= ui
                                .add(
                                    egui::Slider::new(&mut asset.groom.body_density, range)
                                        .text("Body density"),
                                )
                                .changed();
                        });
                    }
                    if !asset.nodes.is_empty() {
                        self.morph_dirty |= draw_imported_morphs(ui, asset);
                    }
                    self.morph_dirty |= asset.wardrobe.draw(ui);
                    if let Some((basis, values)) = &mut asset.dimensions {
                        ui.strong("Calibrated body proportions");
                        self.morph_dirty |= ui
                            .add(
                                egui::Slider::new(&mut values.shoulder, -10.0..=10.0)
                                    .text("Shoulder span")
                                    .suffix("%"),
                            )
                            .changed();
                        self.morph_dirty |= ui
                            .add(
                                egui::Slider::new(&mut values.arm, -10.0..=10.0)
                                    .text("Arm length")
                                    .suffix("%"),
                            )
                            .changed();
                        self.morph_dirty |= self.dimensional_playback.draw(ui, basis.duration());
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.export_path)
                                    .hint_text("New Persona project folder"),
                            );
                            let output = Path::new(self.export_path.trim());
                            if ui
                                .add_enabled(
                                    !self.export_path.trim().is_empty()
                                        && self.morph_pending.is_none()
                                        && !self.dimensional_playback.preparing()
                                        && !self.morph_dirty
                                        && self.preview_error.is_none(),
                                    egui::Button::new("Publish body revision"),
                                )
                                .clicked()
                            {
                                self.morph_status = Some(
                                    asset
                                        .publish_dimensions_as(output)
                                        .map(|path| format!("Published {}", path.display())),
                                );
                            }
                        });
                    } else if !asset.nodes.is_empty()
                        || report.groom_preview_available
                        || !asset.wardrobe.is_empty()
                    {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.export_path)
                                    .hint_text("New GLB path"),
                            );
                            let output = Path::new(self.export_path.trim());
                            if ui
                                .add_enabled(
                                    (!self.use_groom_preview
                                        || (self.morph_pending.is_none() && !self.morph_dirty))
                                        && output
                                            .extension()
                                            .and_then(|ext| ext.to_str())
                                            .is_some_and(|ext| ext.eq_ignore_ascii_case("glb")),
                                    egui::Button::new("Save GLB copy"),
                                )
                                .clicked()
                            {
                                let saved = asset.save_as(output);
                                self.saved_path = saved.is_ok().then(|| output.to_owned());
                                self.morph_status = Some(saved.map(|()| "Saved edited GLB".into()));
                            }
                        });
                    } else if scene_editor {
                        ui.label("This GLB has no editable shape controls.");
                    }
                    if self.dimensional_playback.active() {
                        if self.morph_pending.is_none()
                            && self.dimensional_playback.request(
                                asset,
                                self.angle,
                                self.focus_head,
                                self.morph_dirty,
                                ui.ctx(),
                            )
                        {
                            self.morph_dirty = false;
                        }
                    } else if self.morph_dirty && self.morph_pending.is_none() {
                        let hair = if self.use_groom_preview && self.facial_performance {
                            PersonaSourceHair::FacialPerformance {
                                frame: self.groom_frame.saturating_sub(1),
                            }
                        } else if self.use_groom_preview {
                            PersonaSourceHair::VolumetricGroom {
                                frame: self.groom_frame.checked_sub(1),
                            }
                        } else {
                            PersonaSourceHair::Cards
                        };
                        let job = asset.render_job(self.angle, self.focus_head, hair);
                        let (sender, receiver) = mpsc::sync_channel(1);
                        let context = ui.ctx().clone();
                        self.morph_pending = Some(receiver);
                        self.morph_dirty = false;
                        std::thread::spawn(move || {
                            let _ = sender.send(job());
                            context.request_repaint();
                        });
                    }
                }
            }
            Some(Err(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
            None => {}
        }
        match &self.morph_status {
            Some(Ok(status)) => {
                ui.label(status);
            }
            Some(Err(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
            }
            None => {}
        }
        if let Some(error) = &self.preview_error {
            ui.colored_label(ui.visuals().error_fg_color, error);
        }
    }
}

const BODY_PRESET_PREFIX: &str = "Body preset - ";

fn set_body_preset_weight(
    controls: &mut [source_intake::MorphControl],
    selected: usize,
    weight: f32,
) {
    let weight = weight.clamp(0.0, 1.0);
    let other_total: f32 = controls
        .iter()
        .enumerate()
        .filter(|(index, control)| {
            *index != selected && control.name.starts_with(BODY_PRESET_PREFIX)
        })
        .map(|(_, control)| control.weight.clamp(0.0, 1.0))
        .sum();
    let remaining = 1.0 - weight;
    let scale = if other_total > remaining {
        remaining / other_total
    } else {
        1.0
    };
    for (index, control) in controls.iter_mut().enumerate() {
        if control.name.starts_with(BODY_PRESET_PREFIX) {
            control.weight = if index == selected {
                weight
            } else {
                control.weight.clamp(0.0, 1.0) * scale
            };
        }
    }
}

fn draw_body_presets(ui: &mut Ui, controls: &mut [source_intake::MorphControl]) -> bool {
    if !controls
        .iter()
        .any(|control| control.name.starts_with(BODY_PRESET_PREFIX))
    {
        return false;
    }
    ui.strong("Body presets");
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        if ui.button("Base body").clicked() {
            for control in controls.iter_mut() {
                if control.name.starts_with(BODY_PRESET_PREFIX) {
                    control.weight = 0.0;
                }
            }
            changed = true;
        }
        for index in 0..controls.len() {
            if let Some(label) = controls[index].name.strip_prefix(BODY_PRESET_PREFIX)
                && ui.button(label).clicked()
            {
                set_body_preset_weight(controls, index, 1.0);
                changed = true;
            }
        }
    });
    for index in 0..controls.len() {
        if let Some(label) = controls[index].name.strip_prefix(BODY_PRESET_PREFIX) {
            let mut weight = controls[index].weight;
            if ui
                .add(egui::Slider::new(&mut weight, 0.0..=1.0).text(label))
                .changed()
            {
                set_body_preset_weight(controls, index, weight);
                changed = true;
            }
        }
    }
    changed
}

fn draw_imported_morphs(ui: &mut Ui, asset: &mut source_intake::EditableGlb) -> bool {
    let mut changed = false;
    for (index, node) in asset.nodes.iter_mut().enumerate() {
        ui.push_id(index, |ui| {
            changed |= draw_body_presets(ui, &mut node.controls);
            if node
                .controls
                .iter()
                .any(|control| control.name.starts_with("Face - "))
            {
                ui.strong("Face shape");
                for control in &mut node.controls {
                    if let Some(label) = control.name.strip_prefix("Face - ") {
                        changed |= ui
                            .add(egui::Slider::new(&mut control.weight, -1.0..=1.0).text(label))
                            .changed();
                    }
                }
            }
            let has_fit = node
                .controls
                .iter()
                .any(|control| control.name.starts_with("Fit - "));
            if has_fit {
                ui.strong("Reference fit");
                ui.horizontal(|ui| {
                    let base = ui.button("Use base").clicked();
                    let fit = ui.button("Use fit").clicked();
                    if base || fit {
                        for control in &mut node.controls {
                            if control.name.starts_with("Fit - ") {
                                control.weight = if fit { 1.0 } else { 0.0 };
                            }
                        }
                        changed = true;
                    }
                });
                for control in &mut node.controls {
                    if let Some(name) = control.name.strip_prefix("Fit - ") {
                        changed |= ui
                            .add(egui::Slider::new(&mut control.weight, 0.0..=1.0).text(name))
                            .changed();
                    }
                }
            }
            let eye_control = |name: &str| name.starts_with("Blink ") || name.starts_with("Gaze ");
            if node
                .controls
                .iter()
                .any(|control| eye_control(&control.name))
            {
                ui.strong(
                    if node
                        .controls
                        .iter()
                        .any(|control| control.name.starts_with("Blink "))
                    {
                        "Eyelids"
                    } else {
                        "Gaze"
                    },
                );
                let mut opposite = None;
                for control in &mut node.controls {
                    if eye_control(&control.name)
                        && ui
                            .add(
                                egui::Slider::new(&mut control.weight, 0.0..=1.0)
                                    .text(&control.name),
                            )
                            .changed()
                    {
                        changed = true;
                        if control.weight > 0.0 {
                            opposite = match control.name.as_str() {
                                "Gaze left" => Some("Gaze right"),
                                "Gaze right" => Some("Gaze left"),
                                "Gaze up" => Some("Gaze down"),
                                "Gaze down" => Some("Gaze up"),
                                _ => None,
                            };
                        }
                    }
                }
                if let Some(opposite) = opposite {
                    for control in &mut node.controls {
                        if control.name == opposite {
                            control.weight = 0.0;
                        }
                    }
                }
                if ui.button("Reset").clicked() {
                    for control in &mut node.controls {
                        if eye_control(&control.name) {
                            control.weight = 0.0;
                        }
                    }
                    changed = true;
                }
            }
            let other = |name: &str| {
                !name.starts_with("Fit - ")
                    && !name.starts_with("Face - ")
                    && !name.starts_with(BODY_PRESET_PREFIX)
                    && !eye_control(name)
            };
            if node.controls.iter().any(|control| other(&control.name)) {
                ui.collapsing(format!("{} morphs", node.name), |ui| {
                    for control in &mut node.controls {
                        if other(&control.name) {
                            let range = control.weight.min(-1.0)..=control.weight.max(1.0);
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut control.weight, range)
                                        .text(&control.name),
                                )
                                .changed();
                        }
                    }
                });
            }
        });
    }
    changed
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PortraitRequest {
    identity: PersonaFaceId,
    weights: [f32; RAW_EXPRESSION_COUNT],
    skin: SkinComplexionParams,
    lookdev: PortraitLookdevPreset,
}

#[derive(Default)]
struct FacePreview {
    pending: Option<(PortraitRequest, mpsc::Receiver<Result<Vec<u8>, String>>)>,
    completed: Option<PortraitRequest>,
    texture: Option<egui::TextureHandle>,
    error: Option<String>,
}

impl std::fmt::Debug for FacePreview {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FacePreview")
            .field("pending", &self.pending.is_some())
            .field("error", &self.error)
            .finish()
    }
}

impl FacePreview {
    fn draw(&mut self, request: PortraitRequest, ui: &mut Ui) {
        const SIZE: u32 = 384;
        if let Some((sample, receiver)) = &self.pending {
            let reply = match receiver.try_recv() {
                Ok(result) => Some(result),
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("Portrait render stopped".into()))
                }
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(reply) = reply {
                self.completed = Some(*sample);
                self.pending = None;
                self.error = None;
                match reply {
                    Ok(rgba) => {
                        let image =
                            egui::ColorImage::from_rgba_unmultiplied([SIZE as usize; 2], &rgba);
                        self.texture = Some(ui.ctx().load_texture(
                            "persona-live-face",
                            image,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                    Err(error) => {
                        self.texture = None;
                        self.error = Some(error);
                    }
                }
            }
        }
        if self.pending.is_none() && self.completed != Some(request) {
            let (sender, receiver) = mpsc::sync_channel(1);
            self.pending = Some((request, receiver));
            let context = ui.ctx().clone();
            std::thread::spawn(move || {
                static GPU: OnceLock<WgpuRenderDevice> = OnceLock::new();
                let gpu = GPU.get_or_init(WgpuRenderDevice::new_or_fallback);
                let result = render_library_face_with_lookdev(
                    gpu,
                    request.identity,
                    &request.weights,
                    &request.skin,
                    SIZE,
                    SIZE,
                    request.lookdev,
                );
                let _ = sender.send(result);
                context.request_repaint();
            });
        }
        if let Some(texture) = &self.texture
            && self
                .completed
                .is_some_and(|sample| sample.identity == request.identity)
        {
            let size = ui
                .available_width()
                .min(ui.available_height())
                .clamp(32.0, 320.0);
            ui.add(egui::Image::new((texture.id(), egui::Vec2::splat(size))));
        }
        if self.pending.is_some() {
            ui.spinner();
        } else if let Some(error) = &self.error {
            ui.label(error);
        }
    }
}

impl Default for PersonaStudioPanel {
    fn default() -> Self {
        Self::new("HeroPersona")
    }
}

impl PersonaStudioPanel {
    pub(crate) fn open_for_scene(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.select_tab(PersonaStudioTab::ReaImport);
        self.source_intake.open(path, ctx);
    }

    pub(crate) fn saved_scene_copy(&self) -> Option<PathBuf> {
        self.source_intake.saved_path.clone()
    }

    pub(crate) fn draw_scene_source(&mut self, ui: &mut Ui) {
        ui.label("Adjust the character, save a GLB copy, then apply it to this scene.");
        self.source_intake.draw(ui, true);
    }

    pub(crate) fn draw_sandbox_source(&mut self, ui: &mut Ui) {
        self.source_intake.draw(ui, false);
    }

    /// Creates a new [`PersonaStudioPanel`] with a fresh [`PersonaMcpSession`].
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        let lookdev_rig = StudioLookdevRig::default();
        let mut non_yaw_rig = lookdev_rig.clone();
        non_yaw_rig.yaw_deg = 0.0;
        let turntable_last_non_yaw_hash = non_yaw_rig.camera_and_lighting_hash();
        let turntable_last_rendered_yaw_deg = lookdev_rig.yaw_deg;
        Self {
            session: PersonaMcpSession::new(name),
            active_tab: PersonaStudioTab::Body,
            selected_expression_index: 0,
            draft_atlas_cols: 4,
            draft_atlas_rows: 4,
            fabric_drape: FabricDrapeProfile::default(),
            lookdev_rig,
            turntable_clock_s: 0.0,
            turntable_last_render_s: 0.0,
            turntable_last_rendered_yaw_deg,
            turntable_last_non_yaw_hash,
            body_studio: BiologicalBodyStudioState::default(),
            selected_rea_source: ReaSourceKind::UeMetaHumanDna,
            rea_budget: ReaBudgetTarget::default(),
            last_rea_plan: None,
            last_status: None,
            super_persona: SuperPersonaSession::default(),
            super_persona_path_input: String::new(),
            super_persona_control_filter: String::new(),
            super_persona_title_input: String::new(),
            super_persona_character_document_input: String::new(),
            super_persona_character_controls_json: String::new(),
            super_persona_look_input: String::new(),
            super_persona_humanoit_macro_input: String::new(),
            super_persona_place_pending: false,
            super_persona_rights_ledger_input: String::new(),
            super_persona_groom_binding_input: String::new(),
            super_persona_groom_curves_input: String::new(),
            super_persona_garment_id_input: String::new(),
            super_persona_garment_glb_input: String::new(),
            super_persona_animation_clip_input: String::new(),
            super_persona_identity_sculpt_input: String::new(),
            super_persona_provider_ledger_input: String::new(),
            super_persona_provider_job_id_input: String::new(),
            super_persona_provider_request_input: String::new(),
            super_persona_base_input: String::new(),
            super_persona_preview_skin: false,
            super_persona_preview_ui: SuperPersonaPreviewUi::default(),
            super_persona_preview_use_runtime_look: false,
            super_persona_dna_v28_preview: false,
            super_persona_dna_v28_preview_ui: DnaV28PreviewUi::default(),
            super_persona_instinct: SuperPersonaInstinctState::default(),
            portrait: FacePreview::default(),
            face_studio: foreplay_face_studio::FaceStudioPanel::default(),
            source_intake: SourceIntake::default(),
        }
    }

    /// Switches the active Persona Studio tab.
    pub fn select_tab(&mut self, tab: PersonaStudioTab) {
        self.active_tab = tab;
    }

    /// Dispatches a [`PersonaToolCommand`] through [`PersonaMcpSession::execute`]
    /// and records the resulting status message.
    pub fn dispatch(&mut self, cmd: PersonaToolCommand) -> Result<String, String> {
        let result = self.session.execute(cmd);
        match &result {
            Ok(msg) => self.last_status = Some(msg.clone()),
            Err(err) => self.last_status = Some(format!("Error: {err}")),
        }
        result
    }

    /// Opens a saved Super Persona project for revisioned character authoring
    /// from the Studio Body tab. On failure the previously open project is
    /// kept and the error is recorded in [`Self::last_status`].
    pub fn open_super_persona_project(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        // Keep a previously selected MHR preview base across the reopen: the
        // derived preview is re-evaluated for the newly opened project's
        // body controls and never becomes authored state.
        let previous_base = self.super_persona.preview_base().cloned();
        match SuperPersonaSession::open(path) {
            Ok(mut session) => {
                if let Some(base) = previous_base {
                    let _ = session.set_preview_base(base);
                }
                let title = session.title().unwrap_or("(untitled)").to_owned();
                let revision = session.revision().unwrap_or_default();
                let had_preview = session.preview().is_some();
                self.super_persona = session;
                self.super_persona_path_input = path.display().to_string();
                self.super_persona_title_input = title.clone();
                self.last_status = Some(format!(
                    "Opened Super Persona project '{title}' at revision {revision}"
                ));
                if had_preview {
                    let _ = self.render_super_persona_preview();
                }
                Ok(())
            }
            Err(error) => {
                self.last_status = Some(format!("Error: {error}"));
                Err(error)
            }
        }
    }

    /// Reopens this panel's Super Persona project from disk after another
    /// surface (MCP/CLI) committed a newer revision.
    ///
    /// Discards the stale in-memory `SuperPersonaProgram` and rebuilds the
    /// session's whole-state undo/redo stacks from the file's revision ledger
    /// (via [`SuperPersonaSession::open`]). The external revision therefore
    /// becomes visible here and can be undone with
    /// [`PersonaStudioPanel::undo_super_persona`], which commits a new revision
    /// and auto-saves. The previously open project is kept on failure.
    pub fn reload_super_persona_project(&mut self) -> Result<(), String> {
        let Some(path) = self.super_persona.path().map(Path::to_path_buf) else {
            let message = "no Super Persona project is open to reload".to_string();
            self.last_status = Some(format!("Error: {message}"));
            return Err(message);
        };
        let previous_revision = self.super_persona.revision().unwrap_or_default();
        self.open_super_persona_project(&path)?;
        let revision = self.super_persona.revision().unwrap_or_default();
        self.last_status = Some(format!(
            "Reloaded Super Persona project from disk (revision {previous_revision} -> {revision}); undo history rebuilt from the revision ledger"
        ));
        Ok(())
    }

    /// Authors one body control through `SuperPersonaProgram::apply`
    /// (`SuperPersonaCommand::SetBodyControls`) and saves the project. Returns
    /// the receipt revision the program reported.
    pub fn apply_super_persona_body_control(
        &mut self,
        control: BodyControlId,
        value: f32,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.apply_body_control(control, value, None);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ResetBodyControls` through the
    /// revisioned program and saves the project.
    pub fn reset_super_persona_body_controls(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.reset_body_controls(None);
        self.finish_super_persona_command(result)
    }

    /// Undoes the last Super Persona body-control step through the program's
    /// revision ledger (a new revision is created and saved). This never calls
    /// the legacy `PersonaMcpSession` undo used by [`Self::undo`].
    pub fn undo_super_persona(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.undo();
        self.finish_super_persona_command(result)
    }

    /// Redoes the last undone Super Persona body-control step through the
    /// program's revision ledger (a new revision is created and saved).
    pub fn redo_super_persona(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.redo();
        self.finish_super_persona_command(result)
    }

    /// Changes the Super Persona bilateral editing policy (Linked/Independent)
    /// through a new `SetBodyControls` revision.
    pub fn set_super_persona_body_symmetry(
        &mut self,
        symmetry: BodyControlSymmetry,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.set_body_symmetry(symmetry);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::SetTitle` through the revisioned
    /// program and saves the project.
    pub fn set_super_persona_title(&mut self, title: &str) -> Result<CommitReceipt, String> {
        let result = self.super_persona.set_title(title);
        let committed = self.finish_super_persona_command(result);
        if committed.is_ok() {
            self.super_persona_title_input =
                self.super_persona.title().unwrap_or_default().to_owned();
        }
        committed
    }

    /// Opens a CharacterDocument via `CharacterDocument::open` (the source GLB
    /// receipt is verified) and attaches it through
    /// `SuperPersonaCommand::AttachCharacterDocument`.
    pub fn attach_super_persona_character_document(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.attach_character_document(path);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterDocument`.
    pub fn clear_super_persona_character_document(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_character_document();
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::SetCharacterFacePose` with one of the
    /// four typed named presets, then saves and reports the receipt.
    pub fn set_super_persona_character_face_pose(
        &mut self,
        pose: CharacterFacePose,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.set_character_face_pose(pose);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterFacePose`.
    pub fn clear_super_persona_character_face_pose(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_character_face_pose();
        self.finish_super_persona_command(result)
    }

    /// Reads the rights-ledger field: an inline JSON object (starting with
    /// `{`) is parsed directly, otherwise it is treated as a file path. The
    /// typed `RightsLedger` is dispatched through
    /// `SuperPersonaCommand::SetCharacterRightsLedger`, then saved.
    pub fn set_super_persona_character_rights_ledger(
        &mut self,
        input: &str,
    ) -> Result<CommitReceipt, String> {
        let input = input.trim();
        let result = if input.starts_with('{') {
            self.super_persona.set_character_rights_ledger_json(input)
        } else {
            self.super_persona
                .set_character_rights_ledger_from_path(input)
        };
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterRightsLedger`.
    pub fn clear_super_persona_character_rights_ledger(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_character_rights_ledger();
        self.finish_super_persona_command(result)
    }

    /// Validates the `.pgbind` / `.pgdraw` paths (relative to the attached
    /// CharacterDocument folder) through
    /// `CharacterDocument::validated_authored_groom`, dispatches
    /// `SetCharacterAuthoredGroom` with the validated receipt, then saves.
    pub fn set_super_persona_character_authored_groom(
        &mut self,
        binding_relative_path: &str,
        curves_relative_path: &str,
    ) -> Result<CommitReceipt, String> {
        let result = self
            .super_persona
            .set_character_authored_groom(binding_relative_path, curves_relative_path);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterAuthoredGroom`.
    pub fn clear_super_persona_character_authored_groom(
        &mut self,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_character_authored_groom();
        self.finish_super_persona_command(result)
    }

    /// Validates the `garment_id` + `.glb` path (relative to the attached
    /// CharacterDocument folder) through
    /// `CharacterDocument::validated_garment_attachment`, dispatches
    /// `SetCharacterGarment` with the validated receipt, then saves.
    pub fn set_super_persona_character_garment(
        &mut self,
        garment_id: &str,
        garment_glb_relative_path: &str,
    ) -> Result<CommitReceipt, String> {
        let result = self
            .super_persona
            .set_character_garment(garment_id, garment_glb_relative_path);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterGarment { garment_id }`.
    pub fn clear_super_persona_character_garment(
        &mut self,
        garment_id: &str,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_character_garment(garment_id);
        self.finish_super_persona_command(result)
    }

    /// Validates the named animation clip of the attached CharacterDocument's
    /// source GLB, dispatches `SetCharacterAnimationClip`, then saves.
    pub fn set_super_persona_character_animation_clip(
        &mut self,
        clip_name: &str,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.set_character_animation_clip(clip_name);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearCharacterAnimationClip`.
    pub fn clear_super_persona_character_animation_clip(
        &mut self,
        clip_name: &str,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_character_animation_clip(clip_name);
        self.finish_super_persona_command(result)
    }

    /// Sets the identity sculpt from an inline JSON object (starting with `{`)
    /// or a JSON file path, then saves.
    pub fn set_super_persona_identity_sculpt(
        &mut self,
        input: &str,
    ) -> Result<CommitReceipt, String> {
        let input = input.trim();
        let result = if input.starts_with('{') {
            self.super_persona.set_identity_sculpt_json(input)
        } else {
            self.super_persona.set_identity_sculpt_from_path(input)
        };
        self.finish_super_persona_command(result)
    }

    /// Advances the provider job ledger from an inline JSON object (starting
    /// with `{`) or a JSON file path: `BeginProviderJobSubmission { ledger,
    /// job_id, exact_request }`. `exact_request` is passed as its UTF-8 bytes
    /// verbatim (never trimmed). Saves on success.
    pub fn begin_super_persona_provider_job_submission(
        &mut self,
        ledger_input: &str,
        job_id: &str,
        exact_request: &str,
    ) -> Result<CommitReceipt, String> {
        let ledger_input = ledger_input.trim();
        let result = if ledger_input.starts_with('{') {
            self.super_persona.begin_provider_job_submission_json(
                ledger_input,
                job_id,
                exact_request,
            )
        } else {
            self.super_persona.begin_provider_job_submission_from_path(
                ledger_input,
                job_id,
                exact_request,
            )
        };
        self.finish_super_persona_command(result)
    }

    /// Reads the Look JSON path field's file, parses the typed `MhpkgLookSpec`
    /// and dispatches `SuperPersonaCommand::ReplaceLook` through the revisioned
    /// program, then saves.
    pub fn replace_super_persona_look(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.replace_look_from_path(path);
        self.finish_super_persona_command(result)
    }

    /// Reads the Humanoit macro JSON path field's file (schema
    /// `foreplay.persona.humanoit-body-macro/1`, sparse `values`), parses the
    /// typed `HumanoitMacroState` and dispatches
    /// `SuperPersonaCommand::SetHumanoitMacro`, then saves.
    pub fn set_super_persona_humanoit_macro(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.set_humanoit_macro_from_path(path);
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ResetHumanoitMacro` (upstream defaults
    /// height=173, others 0) and saves.
    pub fn reset_super_persona_humanoit_macro(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.reset_humanoit_macro();
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearHumanoitMacro` and saves.
    pub fn clear_super_persona_humanoit_macro(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_humanoit_macro();
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument`
    /// and saves.
    pub fn publish_super_persona_humanoit_macro_to_document(
        &mut self,
    ) -> Result<CommitReceipt, String> {
        let result = self
            .super_persona
            .publish_humanoit_macro_to_character_document();
        self.finish_super_persona_command(result)
    }

    /// Parses the JSON control-map field and dispatches
    /// `SuperPersonaCommand::SetCharacterControls` (requires an attached
    /// CharacterDocument).
    pub fn set_super_persona_character_controls_json(
        &mut self,
        json: &str,
    ) -> Result<CommitReceipt, String> {
        let result = self.super_persona.set_character_controls_json(json);
        self.finish_super_persona_command(result)
    }

    /// Publishes the project's current body-control snapshot into the attached
    /// CharacterDocument (`CharacterDocument::with_revised_body_controls`)
    /// through `SuperPersonaCommand::AttachCharacterDocument`.
    pub fn publish_super_persona_body_controls_to_document(
        &mut self,
    ) -> Result<CommitReceipt, String> {
        let result = self
            .super_persona
            .publish_body_controls_to_character_document();
        self.finish_super_persona_command(result)
    }

    /// Dispatches `SuperPersonaCommand::ClearBodyControls` (removes the body
    /// control snapshot; reset is the separate all-neutral path).
    pub fn clear_super_persona_body_controls(&mut self) -> Result<CommitReceipt, String> {
        let result = self.super_persona.clear_body_controls();
        self.finish_super_persona_command(result)
    }

    /// Loads the selected local MHR starter GLB (read-only) as the Studio's
    /// derived preview base and evaluates the open project's current body
    /// controls against it. The base GLB is never written to; the derived
    /// preview is never saved into the project or revision ledger.
    pub fn load_super_persona_preview_base(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<(), String> {
        let path = path.as_ref();
        match self.super_persona.load_preview_base(path) {
            Ok(()) => {
                self.super_persona_base_input = path.display().to_string();
                if let Some(preview) = self.super_persona.preview() {
                    self.last_status = Some(format!(
                        "MHR preview base loaded: {} verts / {} tris; derived preview at revision {} \
                         · {} moved ({:.1}%) · max {:.2} mm — not authored state",
                        preview.vertices.len(),
                        preview.triangle_count,
                        preview.revision,
                        preview.moved_vertices,
                        preview.moved_fraction() * 100.0,
                        preview.max_displacement_mm(),
                    ));
                } else if self.super_persona.preview_error().is_some() {
                    self.last_status = Some(format!(
                        "MHR preview base loaded; open a Super Persona project to evaluate it ({})",
                        self.super_persona.preview_error().unwrap_or_default()
                    ));
                } else {
                    self.last_status = Some(
                        "MHR preview base loaded; open a Super Persona project to evaluate it"
                            .to_string(),
                    );
                }
                // First render is eager so the Studio shows the evaluated
                // MHR geometry as soon as a base is chosen. A renderer
                // failure (e.g. no wgpu adapter) is recorded on the preview
                // UI and leaves the evaluated geometry summary intact.
                let _ = self.render_super_persona_preview();
                Ok(())
            }
            Err(error) => {
                self.last_status = Some(format!("Error: {error}"));
                Err(error)
            }
        }
    }

    /// Modulates `base` skin complexion with live whole-body physiology and, when
    /// available, the live 8-band [`SpectralSkinEvaluation`] from `LivingPersonaFace`.
    #[must_use]
    pub fn live_preview_skin_complexion(
        &self,
        base: &SkinComplexionParams,
    ) -> SkinComplexionParams {
        let mut live = self.super_persona.physiology_skin_complexion(base);
        if let Some(face_out) = self.super_persona.living_face_output() {
            let s = &face_out.spectral_skin;
            if s.subsurface_radii_mm[0].is_finite() && s.subsurface_radii_mm[0] > 0.0 {
                live.scatter_radius_mm =
                    (0.5 * live.scatter_radius_mm + 0.5 * s.subsurface_radii_mm[0])
                        .clamp(0.05, 20.0);
            }
            if s.erythema_index.is_finite() {
                live.hemoglobin_flush =
                    (live.hemoglobin_flush + 0.12 * s.erythema_index.clamp(0.0, 1.0))
                        .clamp(0.0, 1.0);
            }
            if s.specular_roughness.is_finite() {
                let sheen_boost = ((0.52 - s.specular_roughness).max(0.0) * 0.45).clamp(0.0, 0.25);
                live.oil_sheen = (live.oil_sheen + sheen_boost).clamp(0.0, 1.0);
            }
        }
        live
    }

    /// Builds 128-byte [`SkinWgslUniforms`] for the live preview carrying both
    /// physiology-modulated complexion and 8-band spectral `.w` lanes.
    #[must_use]
    pub fn live_preview_skin_wgsl_uniforms(
        &self,
        base: &SkinComplexionParams,
    ) -> SkinWgslUniforms {
        let live = self.live_preview_skin_complexion(base);
        if let Some(face_out) = self.super_persona.living_face_output() {
            live.pack_wgsl_uniforms_with_spectral(&face_out.spectral_skin)
        } else {
            let sp_o2 = (self.super_persona.physiology_summary().spo2_pct / 100.0).clamp(0.0, 1.0);
            live.to_wgsl_uniforms_spectral(sp_o2)
        }
    }

    fn studio_preview_hashes(&self) -> StudioPreviewHashes {
        StudioPreviewHashes {
            lookdev: self.lookdev_rig.render_hash(),
            fabric: self.fabric_drape.revision_hash(),
            body_studio: self.body_studio.state_hash(),
            skin: skin_params_hash(&self.session.archetype.skin),
        }
    }

    /// Combined hash over Studio inspection/workbench state (lookdev rig,
    /// fabric drape, and biological body workbench) for UI dirty badges.
    ///
    /// Deliberately decoupled from [`SuperPersonaPreviewStamp`] so unwired
    /// turntable ticks, fabric edits, and body-workbench drags never thrash
    /// identical MHR GPU re-renders.
    #[must_use]
    pub fn studio_state_revision_hash(&self) -> u64 {
        let hashes = self.studio_preview_hashes();
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for part in [hashes.lookdev, hashes.fabric, hashes.body_studio] {
            for &b in &part.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    /// Serialized summary of the active garment [`FabricDrapeProfile`].
    #[must_use]
    pub fn garment_summary_json(&self) -> String {
        serde_json::to_string_pretty(&self.fabric_drape.to_json_value())
            .unwrap_or_else(|_| self.fabric_drape.summary_line())
    }

    fn lookdev_non_yaw_hash(&self) -> u64 {
        let mut copy = self.lookdev_rig.clone();
        copy.yaw_deg = 0.0;
        copy.camera_and_lighting_hash()
    }

    fn turntable_allows_auto_render(&self) -> bool {
        if !self.lookdev_rig.turntable_auto_spin {
            return true;
        }
        let elapsed_s = (self.turntable_clock_s - self.turntable_last_render_s).max(0.0);
        let raw_delta = if self.lookdev_rig.yaw_deg.is_finite()
            && self.turntable_last_rendered_yaw_deg.is_finite()
        {
            (self.lookdev_rig.yaw_deg - self.turntable_last_rendered_yaw_deg).rem_euclid(360.0)
        } else {
            180.0
        };
        let yaw_delta_deg = if raw_delta > 180.0 {
            360.0 - raw_delta
        } else {
            raw_delta
        };
        elapsed_s >= 0.10 || yaw_delta_deg >= 2.0
    }

    fn can_auto_render_for_stamp(&self, stamp: &SuperPersonaPreviewStamp) -> bool {
        let only_turntable_yaw_changed = self.lookdev_rig.turntable_auto_spin
            && self
                .super_persona_preview_ui
                .stamp
                .as_ref()
                .is_some_and(|cached| {
                    cached.revision == stamp.revision
                        && cached.source_path == stamp.source_path
                        && cached.moved_vertices == stamp.moved_vertices
                        && cached.max_displacement_bits == stamp.max_displacement_bits
                        && cached.override_count == stamp.override_count
                        && cached.skin == stamp.skin
                        && cached.source == stamp.source
                        && cached.skin_hash == stamp.skin_hash
                        && cached.bio_preview_hash == stamp.bio_preview_hash
                        && self.turntable_last_non_yaw_hash == self.lookdev_non_yaw_hash()
                });
        !only_turntable_yaw_changed || self.turntable_allows_auto_render()
    }

    fn record_preview_render_clock(&mut self) {
        self.turntable_last_render_s = self.turntable_clock_s;
        self.turntable_last_rendered_yaw_deg = self.lookdev_rig.yaw_deg;
        self.turntable_last_non_yaw_hash = self.lookdev_non_yaw_hash();
    }

    fn current_biological_preview_stamp(&self) -> SuperPersonaPreviewStamp {
        SuperPersonaPreviewStamp::of_biological(
            self.body_studio.selected_archetype,
            skin_params_hash(&self.session.archetype.skin),
            self.lookdev_rig.camera_and_lighting_hash(),
            self.body_studio.preview_geometry_hash(),
        )
    }

    fn render_biological_preview_internal(&mut self) -> Result<(), String> {
        let size = self.super_persona_preview_ui.size;
        let attempted_stamp = self.current_biological_preview_stamp();
        let camera = self.lookdev_rig.to_camera_override();
        let lighting = self.lookdev_rig.to_lighting_override();
        let complexion = self.live_preview_skin_complexion(&self.session.archetype.skin);
        let flex = self.body_studio.to_voluntary_flex();
        let rendered = self
            .body_studio
            .build_preview_person(1)
            .map_err(|err| format!("biological preview person build failed: {err:?}"))
            .and_then(|person| {
                super_persona_preview::render_biological_person_preview_rgba(
                    &person,
                    Some(&flex),
                    &complexion,
                    &camera,
                    &lighting,
                    size,
                    size,
                )
            });
        self.super_persona_preview_ui.last_attempted_stamp = Some(attempted_stamp.clone());
        self.record_preview_render_clock();
        match rendered {
            Ok(rgba) => {
                self.super_persona_preview_ui.stamp = Some(attempted_stamp);
                self.super_persona_preview_ui.rgba = Some(rgba);
                self.super_persona_preview_ui.texture = None;
                self.super_persona_preview_ui.error = None;
                Ok(())
            }
            Err(error) => {
                self.super_persona_preview_ui.error = Some(error.clone());
                Err(error)
            }
        }
    }

    /// Invalidates the cached preview stamp and immediately re-renders when a
    /// preview source is active and `lookdev_rig.live_auto_preview` is enabled.
    ///
    /// Call only for parameters consumed by [`Self::render_super_persona_preview`]
    /// (MHR controls, skin look toggle, complexion, biological preview toggle).
    /// Unwired fabric drape edits update [`Self::studio_state_revision_hash`]
    /// without thrashing GPU renders.
    pub fn notify_studio_state_changed(&mut self) {
        self.super_persona_preview_ui.last_attempted_stamp = None;
        let bio_active = self.body_studio.live_biological_preview;
        if (self.super_persona.preview_base().is_some() || bio_active)
            && self.lookdev_rig.live_auto_preview
        {
            let has_frame = bio_active
                || match self.super_persona.preview_geometry_source() {
                    PreviewGeometrySource::BodyControls => self.super_persona.preview().is_some(),
                    PreviewGeometrySource::HumanoitMacro => {
                        self.super_persona.macro_preview().is_some()
                    }
                };
            if has_frame {
                let _ = self.render_super_persona_preview();
            } else {
                self.super_persona_preview_ui.stamp = None;
            }
        } else {
            self.super_persona_preview_ui.stamp = None;
        }
    }

    /// Renders the current derived preview frame headlessly through the
    /// Persona character renderer using the live lookdev camera and lighting
    /// overrides. When `body_studio.live_biological_preview` is enabled (or no
    /// local MHR starter GLB is available), renders the live biological body
    /// directly via [`foreplay_people::Person`].
    pub fn render_super_persona_preview(&mut self) -> Result<(), String> {
        if self.body_studio.live_biological_preview
            || (self.super_persona.preview_base().is_none() && locate_local_mhr_starter().is_none())
        {
            return self.render_biological_preview_internal();
        }
        let Some(base) = self.super_persona.preview_base() else {
            let message =
                "load an MHR preview base and open a Super Persona project first".to_string();
            self.super_persona_preview_ui.error = Some(message.clone());
            return Err(message);
        };
        let size = self.super_persona_preview_ui.size;
        let look = if self.super_persona_preview_skin {
            PreviewLook::Skin
        } else {
            PreviewLook::Clay
        };
        let skin = self.super_persona_preview_skin;
        let skin_hash = skin_params_hash(&self.session.archetype.skin);
        let lookdev_hash = self.lookdev_rig.camera_and_lighting_hash();
        let camera = self.lookdev_rig.to_camera_override();
        let lighting = self.lookdev_rig.to_lighting_override();
        // Round-40: look JSON -> typed RuntimeLookDocument -> preview params.
        // Opt-in only; None keeps the legacy render path byte-identical.
        let runtime_look_document = if self.super_persona_preview_use_runtime_look && skin {
            self.super_persona.look().map(|look| look.to_runtime_look())
        } else {
            None
        };
        let attempted_stamp: SuperPersonaPreviewStamp;
        let rendered = match self.super_persona.preview_geometry_source() {
            PreviewGeometrySource::BodyControls => {
                let Some(preview) = self.super_persona.preview() else {
                    let message = "no body-control preview frame yet".to_string();
                    self.super_persona_preview_ui.error = Some(message.clone());
                    return Err(message);
                };
                attempted_stamp = SuperPersonaPreviewStamp::of_with_hashes(
                    preview,
                    skin,
                    skin_hash,
                    lookdev_hash,
                );
                let (posed_root, posed_tips) = self.super_persona.posed_root_and_tips();
                let pelvis_opt = if self.super_persona.physiology().regional_plugin_enabled {
                    let drive = self
                        .super_persona
                        .physiology()
                        .last_pelvic_drive
                        .unwrap_or_default();
                    let anat_pred = self
                        .super_persona_instinct
                        .predict_bus_checked(
                            crate::super_persona_instinct::ANATOMY_BUS_NAMESPACE,
                            &foreplay_motion::rig_instinct::RigClass::BipedAnatomy,
                            posed_root,
                            &posed_tips,
                        )
                        .ok();
                    Some((
                        &self.super_persona.physiology().pelvic_config,
                        drive,
                        anat_pred,
                    ))
                } else {
                    None
                };
                let look_params = runtime_look_document
                    .as_ref()
                    .map(foreplay_persona::runtime_look::RuntimeLookDocument::preview_params);
                let base_complexion =
                    super_persona_preview::preview_look_complexion(look_params.as_ref());
                let live_complexion = self.live_preview_skin_complexion(&base_complexion);
                super_persona_preview::render_preview_rgba_with_lookdev(
                    base,
                    preview,
                    size,
                    size,
                    look,
                    super_persona_preview::SKIN_PREVIEW_TEXTURE_SIZE,
                    look_params.as_ref(),
                    pelvis_opt.as_ref().map(|(c, d, b)| (*c, d, b.as_deref())),
                    Some(&live_complexion),
                    Some(&camera),
                    Some(&lighting),
                )
                .map(|rgba| (rgba, attempted_stamp.clone()))
            }
            PreviewGeometrySource::HumanoitMacro => {
                let Some(preview) = self.super_persona.macro_preview() else {
                    let message = self
                        .super_persona
                        .preview_error()
                        .map(str::to_owned)
                        .unwrap_or_else(|| {
                            "no Humanoit macro preview frame (attach a macro state and load the MHR static NPZ model)".to_string()
                        });
                    self.super_persona_preview_ui.error = Some(message.clone());
                    return Err(message);
                };
                attempted_stamp = SuperPersonaPreviewStamp::of_macro_with_hashes(
                    preview,
                    skin,
                    skin_hash,
                    lookdev_hash,
                );
                super_persona_preview::render_macro_preview_rgba_with_lookdev(
                    base,
                    preview,
                    size,
                    size,
                    look,
                    super_persona_preview::SKIN_PREVIEW_TEXTURE_SIZE,
                    Some(&camera),
                    Some(&lighting),
                )
                .map(|rgba| (rgba, attempted_stamp.clone()))
            }
        };
        self.super_persona_preview_ui.last_attempted_stamp = Some(attempted_stamp);
        self.record_preview_render_clock();
        match rendered {
            Ok((rgba, stamp)) => {
                self.super_persona_preview_ui.stamp = Some(stamp);
                self.super_persona_preview_ui.rgba = Some(rgba);
                self.super_persona_preview_ui.texture = None;
                self.super_persona_preview_ui.error = None;
                Ok(())
            }
            Err(error) => {
                self.super_persona_preview_ui.error = Some(error.clone());
                Err(error)
            }
        }
    }

    /// Round-40: summary of the attached look's typed RuntimeLookDocument
    /// preview mapping (`applied_source_fields` / `unsupported_source_fields`).
    /// Returned whenever a look is attached, regardless of the opt-in flag.
    #[must_use]
    pub fn runtime_look_preview_summary(&self) -> Option<RuntimeLookPreviewSummary> {
        self.super_persona
            .look()
            .map(|look| look.to_runtime_look().preview_summary())
    }

    /// Round-40: enables/disables the opt-in RuntimeLook preview parameters.
    /// When true, the next render uses `look JSON -> RuntimeLookDocument ->
    /// render_preview_rgba_look_from_runtime_look` (skin roughness, freckle
    /// density, mean accent redness, foundation tint); default remains false.
    pub fn set_super_persona_runtime_look_preview(&mut self, enabled: bool) -> Result<(), String> {
        self.super_persona_preview_use_runtime_look = enabled;
        if self.super_persona_preview_ui.stamp.is_some() {
            self.render_super_persona_preview()?;
        }
        Ok(())
    }

    /// Enables or disables the round-35 opt-in DnaV28Character preview.
    ///
    /// Enabling locates the official MC Tina DNA 2.8 fixture (env override
    /// `FOREPLAY_MC_TINA_FACE_DNA` / `..._BODY_DNA`, else the repository
    /// fixture path), loads it into the owned `DnaV28Character`, calls
    /// `evaluate` + `skin` for neutral raw controls at LOD0, and renders the
    /// frame with the existing Persona offscreen wgpu path. The default
    /// (disabled) preview path is unchanged; the frame is editor memory only.
    pub fn set_super_persona_dna_v28_preview(&mut self, enabled: bool) -> Result<(), String> {
        if !enabled {
            self.super_persona_dna_v28_preview = false;
            self.super_persona_dna_v28_preview_ui = DnaV28PreviewUi::default();
            return Ok(());
        }
        let fixture = crate::dna_v28_preview::locate_mc_tina_dna_fixture().ok_or_else(|| {
            format!(
                "official MC Tina DNA 2.8 fixture not found: set {} (face) and optionally {} \
                 (body), or restore port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna",
                crate::dna_v28_preview::MC_TINA_FACE_DNA_ENV,
                crate::dna_v28_preview::MC_TINA_BODY_DNA_ENV
            )
        })?;
        let character = crate::dna_v28_preview::load_dna_v28_character(&fixture.face)?;
        let raw_control_count = character.document().definition.raw_control_names.len();
        let raw = vec![0.0_f32; raw_control_count];
        let frame = crate::dna_v28_preview::evaluate_dna_v28_preview(&character, &raw, 0)?;
        if frame.mesh_count != crate::dna_v28_preview::MC_TINA_FACE_LOD0_MESHES
            || frame.position_count != crate::dna_v28_preview::MC_TINA_FACE_LOD0_POSITIONS
        {
            return Err(format!(
                "unexpected MC Tina face LOD0 shape: {} meshes / {} positions (expected {} / {})",
                frame.mesh_count,
                frame.position_count,
                crate::dna_v28_preview::MC_TINA_FACE_LOD0_MESHES,
                crate::dna_v28_preview::MC_TINA_FACE_LOD0_POSITIONS
            ));
        }
        let size = self.super_persona_preview_ui.size;
        let rgba = crate::dna_v28_preview::render_dna_v28_preview_rgba(&frame, size, size)?;
        self.super_persona_dna_v28_preview_ui = DnaV28PreviewUi {
            frame: Some(frame),
            source_path: Some(fixture.face),
            rgba: Some(rgba),
            texture: None,
            error: None,
        };
        self.super_persona_dna_v28_preview = true;
        Ok(())
    }

    /// Round-35 Studio section: opt-in DnaV28Character preview. Disabled by
    /// default; the existing MHR body-controls/macro preview remains the
    /// untouched main path.
    fn draw_dna_v28_preview(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.label(
            RichText::new("DnaV28Character preview — MC Tina DNA 2.8 (opt-in)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(
                "Optional canonical v2.8 consumer: loads the official MC Tina face DNA 2.8 \
                 fixture (or FOREPLAY_MC_TINA_FACE_DNA), evaluates and skins it with the owned \
                 DnaV28Character, and renders the Clay result at the same 768×768 preview size. \
                 Off by default; the MHR body-controls/macro preview above is unchanged.",
            )
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        let mut enabled = self.super_persona_dna_v28_preview;
        if ui
            .checkbox(
                &mut enabled,
                "DnaV28Character evaluate/skin preview (official MC Tina DNA 2.8 · Clay)",
            )
            .on_hover_text(
                "MC Tina face DNA 2.8 → DnaV28Character::evaluate(raw, 0) + skin(raw, 0) → \
                 Studio layout mesh (33,845 DNA positions / 9 meshes) → Persona offscreen Clay \
                 render. The official fixture is local and not shipped.",
            )
            .changed()
        {
            match self.set_super_persona_dna_v28_preview(enabled) {
                Ok(()) => {
                    self.last_status = Some(if enabled {
                        "DnaV28Character preview enabled (MC Tina DNA 2.8, Clay)".to_string()
                    } else {
                        "DnaV28Character preview disabled".to_string()
                    });
                }
                Err(error) => {
                    self.super_persona_dna_v28_preview = false;
                    let message = format!("DnaV28 preview unavailable: {error}");
                    self.super_persona_dna_v28_preview_ui.error = Some(message.clone());
                    self.last_status = Some(message);
                }
            }
        }
        if let Some(error) = self.super_persona_dna_v28_preview_ui.error.clone() {
            ui.label(
                RichText::new(format!("DnaV28 preview error: {error}"))
                    .small()
                    .color(CHROMA_MAGENTA_AI),
            );
        }
        if !self.super_persona_dna_v28_preview {
            return;
        }
        if let Some(frame) = self.super_persona_dna_v28_preview_ui.frame.as_ref() {
            ui.label(
                RichText::new(format!(
                    "DnaV28Character preview · LOD{} · {} meshes · {} DNA positions · {} layout \
                     verts / {} tris · {} raw controls · {} joint outputs ({} nonzero) · PSD {} · \
                     {} moved ({:.1}%) · max Δ {:.2} mm",
                    frame.lod,
                    frame.mesh_count,
                    frame.position_count,
                    frame.layout_vertex_count,
                    frame.triangle_count,
                    frame.raw_control_count,
                    frame.joint_output_count,
                    frame.nonzero_joint_outputs,
                    frame.psd_count,
                    frame.moved_vertices,
                    frame.moved_fraction() * 100.0,
                    frame.max_displacement_mm(),
                ))
                .small()
                .monospace()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
            );
        }
        if let Some(source) = self.super_persona_dna_v28_preview_ui.source_path.as_ref() {
            ui.label(
                RichText::new(format!(
                    "DnaV28 source: {} · official MC Tina face DNA 2.8 · \
                     DnaV28Character::evaluate + skin (neutral raw=0, LOD0)",
                    source.display()
                ))
                .small()
                .monospace()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
        if self.super_persona_dna_v28_preview_ui.texture.is_none() {
            if let Some(rgba) = self.super_persona_dna_v28_preview_ui.rgba.as_ref() {
                let size = self.super_persona_preview_ui.size as usize;
                let image = egui::ColorImage::from_rgba_unmultiplied([size, size], rgba);
                self.super_persona_dna_v28_preview_ui.texture = Some(ui.ctx().load_texture(
                    "dna-v28-character-preview",
                    image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        if let Some(texture) = &self.super_persona_dna_v28_preview_ui.texture {
            ui.add(egui::Image::new((texture.id(), egui::vec2(384.0, 384.0))));
        }
    }

    /// Records a Super Persona apply outcome, persists the project after a
    /// success, and reports the receipt / revision in the Studio status line.
    fn finish_super_persona_command(
        &mut self,
        result: Result<CommitReceipt, String>,
    ) -> Result<CommitReceipt, String> {
        match result {
            Ok(receipt) => {
                let save_error = self.super_persona.save().err();
                let changed = if receipt.changed_components.is_empty() {
                    "none".to_string()
                } else {
                    receipt.changed_components.join(", ")
                };
                let mut status = format!(
                    "Super Persona revision {} committed (from {}; changed: {changed}; receipt {})",
                    receipt.new_revision, receipt.previous_revision, receipt.evidence_id
                );
                if let Some(error) = save_error {
                    status.push_str(&format!(" — save failed: {error}"));
                }
                self.last_status = Some(status);
                // The session already re-evaluated the derived preview for
                // this commit (apply/undo/redo/reset all pass through
                // finish here). If the Studio was already showing a rendered
                // MHR image, re-render it so the visible geometry follows the
                // committed revision.
                if self.super_persona_preview_ui.stamp.is_some() {
                    let _ = self.render_super_persona_preview();
                }
                Ok(receipt)
            }
            Err(error) => {
                self.last_status = Some(format!("Error: {error}"));
                Err(error)
            }
        }
    }

    /// Undoes the last dispatched [`PersonaToolCommand`].
    pub fn undo(&mut self) -> bool {
        let ok = self.session.undo();
        if ok {
            self.last_status = Some("Undid last Persona command".to_string());
        }
        ok
    }

    /// Redoes the last undone [`PersonaToolCommand`].
    pub fn redo(&mut self) -> bool {
        let ok = self.session.redo();
        if ok {
            self.last_status = Some("Redid Persona command".to_string());
        }
        ok
    }

    /// Applies a [`FaceBoardPreset`] by dispatching undoable
    /// [`PersonaToolCommand::SetExpressionChannel`] commands through [`Self::dispatch`].
    pub fn apply_face_board_preset(&mut self, preset: FaceBoardPreset) {
        let target_channels = preset.channels();

        for idx in 0..RAW_EXPRESSION_COUNT {
            let current = self.session.expression.raw_expressions[idx];
            if current.abs() > f32::EPSILON
                && !target_channels.iter().any(|(ctrl, _)| ctrl.index() == idx)
            {
                let _ = self.dispatch(PersonaToolCommand::SetExpressionChannel {
                    index: idx,
                    value: 0.0,
                });
            }
        }

        for &(ctrl, value) in target_channels {
            let idx = ctrl.index();
            let current = self.session.expression.raw_expressions[idx];
            if (current - value).abs() > f32::EPSILON {
                let _ =
                    self.dispatch(PersonaToolCommand::SetExpressionChannel { index: idx, value });
            }
        }

        self.last_status = Some(format!("Applied FaceBoard preset: {}", preset.label()));
    }

    /// Generates a clean-room [`ReaExtractionPlan`] for the currently selected source kind.
    pub fn build_rea_plan(&mut self) -> &ReaExtractionPlan {
        let (joint_count, has_808_psd, status) = match self.selected_rea_source {
            ReaSourceKind::UeMetaHumanDna => (256, true, ReaIngestStatus::NeedsAssetRemap),
            ReaSourceKind::HumanoitProject => (128, false, ReaIngestStatus::CleanRoomVerified),
            ReaSourceKind::MhrParametricBody => (96, false, ReaIngestStatus::CleanRoomVerified),
            ReaSourceKind::GlbCharacterScan => (64, false, ReaIngestStatus::CleanRoomVerified),
        };
        let spec = ReaCharacterSpec {
            name: self.session.archetype.name.clone(),
            source_kind: self.selected_rea_source,
            joint_count,
            has_808_psd,
            skin_bytes_per_vertex: 2,
            status,
            notes: vec!["Generated from Persona Studio REA Import".to_string()],
        };
        self.last_rea_plan = Some(ReaExtractionPlan::new(spec, self.rea_budget));
        self.last_status = Some(format!(
            "Built REA extraction plan for {:?}",
            self.selected_rea_source
        ));
        self.last_rea_plan
            .as_ref()
            .expect("last_rea_plan was just set")
    }

    /// Renders the Persona Studio panel UI, dispatching [`PersonaToolCommand`]s
    /// for all state mutations.
    pub fn draw(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("Persona Studio — {}", self.session.archetype.name))
                    .strong()
                    .color(CHROMA_CYAN_2D),
            );
            ui.separator();
            ui.label(
                RichText::new(format!(
                    "ID 0x{:016x}",
                    self.session.archetype.identity_hash
                ))
                .monospace()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(self.session.can_redo(), egui::Button::new("Redo"))
                    .clicked()
                {
                    self.redo();
                }
                if ui
                    .add_enabled(self.session.can_undo(), egui::Button::new("Undo"))
                    .clicked()
                {
                    self.undo();
                }
            });
        });

        ui.separator();

        ui.horizontal_wrapped(|ui| {
            for tab in PersonaStudioTab::ALL {
                let selected = self.active_tab == tab;
                if ui.selectable_label(selected, tab.title()).clicked() {
                    self.select_tab(tab);
                }
            }
        });

        ui.separator();

        match self.active_tab {
            PersonaStudioTab::Body => self.draw_body_tab(ui),
            PersonaStudioTab::Face => self.draw_face_tab(ui),
            PersonaStudioTab::Hair => self.draw_hair_tab(ui),
            PersonaStudioTab::Clothing => self.draw_clothing_tab(ui),
            PersonaStudioTab::Skin => self.draw_skin_tab(ui),
            PersonaStudioTab::ReaImport => self.draw_rea_import_tab(ui),
        }

        if let Some(status) = &self.last_status {
            ui.separator();
            ui.label(
                RichText::new(status)
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
    }

    fn draw_body_tab(&mut self, ui: &mut Ui) {
        let mut height = self.session.archetype.body.measurements.height_cm;
        let mut waist = self.session.archetype.body.measurements.waist_cm;

        ui.label(
            RichText::new("MHR Parametric Body")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let height_changed = ui
            .add(egui::Slider::new(&mut height, 120.0..=220.0).text("Height (cm)"))
            .changed();
        let waist_changed = ui
            .add(egui::Slider::new(&mut waist, 50.0..=140.0).text("Waist (cm)"))
            .changed();
        if height_changed || waist_changed {
            let _ = self.dispatch(PersonaToolCommand::SetBodyMeasurement {
                height_cm: height,
                waist_cm: waist,
            });
            self.notify_studio_state_changed();
        }

        let dt = ui.input(|i| i.stable_dt);
        if self.lookdev_rig.step_turntable(dt) {
            if dt.is_finite() && dt > 0.0 {
                self.turntable_clock_s += f64::from(dt.clamp(0.0, 0.25));
            }
            ui.ctx().request_repaint();
        }
        if self.body_studio.step_poke_response(dt) {
            ui.ctx().request_repaint();
        }

        self.draw_super_persona_body_section(ui);
        ui.collapsing("Studio Lookdev & Portrait Camera", |ui| {
            let lookdev_before = self.lookdev_rig.camera_and_lighting_hash();
            let _ = self.lookdev_rig.draw_ui(ui);
            if self.lookdev_rig.camera_and_lighting_hash() != lookdev_before
                && self.lookdev_rig.live_auto_preview
                && (self.super_persona.preview_base().is_some()
                    || self.body_studio.live_biological_preview)
            {
                ui.ctx().request_repaint();
            }
        });
        ui.collapsing(
            "Biological Body Studio (10 Archetypes · 17 Muscles · 13 Bilateral Fat Pads · 15 Bones · 8-Region Soft Tissue)",
            |ui| {
                let bio_before = self.body_studio.preview_geometry_hash();
                let mode_before = self.body_studio.live_biological_preview;
                let _ = self.body_studio.draw_ui(ui);
                if (self.body_studio.preview_geometry_hash() != bio_before
                    || self.body_studio.live_biological_preview != mode_before)
                    && self.lookdev_rig.live_auto_preview
                    && self.body_studio.live_biological_preview
                {
                    ui.ctx().request_repaint();
                }
            },
        );
        self.draw_super_persona_physiology_panel(ui);
        self.draw_super_persona_instinct_panel(ui);
    }

    /// Studio UI hook for the saved, revisioned Super Persona authoring path.
    ///
    /// Opening a project and changing the body-control slider dispatch through
    /// `SuperPersonaProgram::apply` (never raw document mutation) and display
    /// the returned receipt / revision. The legacy live body sliders above
    /// remain backed by [`PersonaToolCommand`].
    /// Studio UI for the non-body `SuperPersonaProgram` commands: `SetTitle`,
    /// `AttachCharacterDocument` (path → `CharacterDocument::open`),
    /// `SetCharacterControls` (JSON map), `ClearCharacterDocument`, publishing
    /// the current body controls into the attached CharacterDocument, and
    /// `ClearBodyControls`. Every mutation goes through `SuperPersonaProgram::apply`.
    fn current_anatomy_bus_prediction(&self) -> Option<Vec<(bevy_math::Quat, Option<bevy_math::Vec3>)>> {
        if !self.super_persona.physiology().regional_plugin_enabled {
            return None;
        }
        let (root, tips) = self.super_persona.posed_root_and_tips();
        self.super_persona_instinct
            .predict_bus_checked(
                crate::super_persona_instinct::ANATOMY_BUS_NAMESPACE,
                &foreplay_motion::rig_instinct::RigClass::BipedAnatomy,
                root,
                &tips,
            )
            .ok()
    }

    fn draw_super_persona_physiology_panel(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.label(
            RichText::new("Whole-body physiology (LivingBody + FlexingBody)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(
                "Closed-loop circulation, blood gases, breathing, per-joint fatigue, live skin \
                 complexion & LivingPersonaFace. RegionalPlugin / PelvicTissueDrive stays disabled \
                 by default in normal builds.",
            )
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.horizontal_wrapped(|ui| {
            for preset in PhysiologyActivityPreset::ALL {
                let selected = self.super_persona.physiology().preset == preset;
                if ui.selectable_label(selected, preset.label()).clicked() {
                    self.super_persona.physiology_mut().preset = preset;
                }
            }
            if ui.button("Step 1s").clicked() {
                let anat_pred = self.current_anatomy_bus_prediction();
                self.super_persona
                    .step_physiology_with_anatomy_bus(1.0, anat_pred.as_deref());
                self.super_persona_preview_ui.stamp = None;
            }
            if ui.button("Step 30s").clicked() {
                let anat_pred = self.current_anatomy_bus_prediction();
                self.super_persona
                    .step_physiology_with_anatomy_bus(30.0, anat_pred.as_deref());
                self.super_persona_preview_ui.stamp = None;
            }
            if ui.button("Reset").clicked() {
                self.super_persona.reset_physiology();
                self.super_persona_preview_ui.stamp = None;
            }
        });

        let mut env_changed = false;
        ui.horizontal(|ui| {
            ui.label("Altitude (m):");
            env_changed |= ui
                .add(egui::Slider::new(
                    &mut self.super_persona.physiology_mut().altitude_m,
                    0.0..=5500.0,
                ))
                .changed();
        });
        ui.horizontal(|ui| {
            ui.label("Fear:");
            env_changed |= ui
                .add(egui::Slider::new(
                    &mut self.super_persona.physiology_mut().fear,
                    0.0..=1.0,
                ))
                .changed();
        });
        if env_changed {
            self.super_persona_preview_ui.stamp = None;
        }

        ui.horizontal(|ui| {
            let mut plugin_on = self.super_persona.physiology().regional_plugin_enabled;
            if ui
                .checkbox(&mut plugin_on, "RegionalPlugin / PelvicTissueDrive (genny-pelvis)")
                .changed()
            {
                let phys = self.super_persona.physiology_mut();
                phys.regional_plugin_enabled = plugin_on;
                phys.pelvic_config.enabled = plugin_on;
                self.super_persona_instinct.set_anatomy_plugin_enabled(plugin_on);
                self.super_persona_preview_ui.stamp = None;
            }
            if self.super_persona.physiology().regional_plugin_enabled {
                if ui
                    .add(
                        egui::Slider::new(
                            &mut self.super_persona.physiology_mut().preview_pelvis_drive,
                            0.0..=1.0,
                        )
                        .text("drive"),
                    )
                    .changed()
                {
                    self.super_persona_preview_ui.stamp = None;
                }
            }
        });

        if self.super_persona.physiology().regional_plugin_enabled {
            let mut changed = false;
            ui.horizontal(|ui| {
                ui.label("Cage .obj:");
                ui.add(
                    egui::TextEdit::singleline(
                        &mut self.super_persona.physiology_mut().pelvic_obj_path_input,
                    )
                    .hint_text("optional conformed Catmull-Clark .obj path"),
                );
                if ui.button("Load .obj Cage").clicked() {
                    let phys = self.super_persona.physiology_mut();
                    let path = phys.pelvic_obj_path_input.trim().to_owned();
                    match phys.pelvic_config.load_obj_cage(&path) {
                        Ok(()) => {
                            phys.pelvic_load_error = None;
                            changed = true;
                        }
                        Err(e) => {
                            phys.pelvic_load_error = Some(e);
                        }
                    }
                }
                if ui.button("Starter Cage").clicked() {
                    let phys = self.super_persona.physiology_mut();
                    phys.pelvic_config.reset_to_starter_cage();
                    phys.pelvic_load_error = None;
                    changed = true;
                }
            });
            ui.horizontal_wrapped(|ui| {
                let p = &mut self.super_persona.physiology_mut().pelvic_config.params;
                changed |= ui.add(egui::Slider::new(&mut p.aperture_width, 0.0..=1.0).text("aperture")).changed();
                changed |= ui.add(egui::Slider::new(&mut p.hood_coverage, 0.0..=1.0).text("hood")).changed();
                changed |= ui.add(egui::Slider::new(&mut p.outer_fold_fullness, 0.0..=1.0).text("outer_fold")).changed();
                changed |= ui.add(egui::Slider::new(&mut p.inner_fold_projection, 0.0..=1.0).text("inner_fold")).changed();
            });
            if let Some(err) = &self.super_persona.physiology().pelvic_load_error {
                ui.label(RichText::new(err).small().color(egui::Color32::LIGHT_RED));
            }
            if changed {
                let anat_pred = self.current_anatomy_bus_prediction();
                self.super_persona
                    .step_physiology_with_anatomy_bus(0.0, anat_pred.as_deref());
                self.super_persona_preview_ui.stamp = None;
            }
        }

        let summary = self.super_persona.physiology_summary();
        ui.label(
            RichText::new(format!(
                "HR {:.0} bpm | MAP {:.0} mmHg | CVP {:.1} mmHg | SpO2 {:.1}% | Lactate {:.2} mmol/L | Core {:.2}°C | Sweat {:.1} g",
                summary.heart_bpm,
                summary.map_mmhg,
                summary.cvp_mmhg,
                summary.spo2_pct,
                summary.lactate_mmol,
                summary.core_c,
                summary.sweat_g,
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(format!(
                "Fatigue — ankle {:.0}%, knee {:.0}%, trunk {:.0}%, shoulder {:.0}%, elbow {:.0}%, grip {:.0}%, general {:.0}%",
                summary.joint_fatigue[0] * 100.0,
                summary.joint_fatigue[1] * 100.0,
                summary.joint_fatigue[2] * 100.0,
                summary.joint_fatigue[3] * 100.0,
                summary.joint_fatigue[4] * 100.0,
                summary.joint_fatigue[5] * 100.0,
                summary.joint_fatigue[6] * 100.0,
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
        if self.super_persona.poll_face_starter() {
            self.super_persona_preview_ui.stamp = None;
        }
        if !self.super_persona.is_face_starter_ready() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(
                    RichText::new("LivingFace — training starter FaceInstinct in background…")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            });
            ui.ctx().request_repaint();
        }
        if let Some(face_out) = self.super_persona.living_face_output() {
            ui.label(
                RichText::new(format!(
                    "LivingFace — flush {:+.2}, sweat {:.2}, veins {:.2}, pallor {:.2}, jaw {:.2}, effort {:.2}, fear {:.2}",
                    face_out.dermal_flush,
                    face_out.dermal_sweat,
                    face_out.dermal_veins,
                    face_out.pallor,
                    face_out.muscles.jaw_open,
                    face_out.context.effort,
                    face_out.context.fear,
                ))
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
            draw_spectral_skin_readout(ui, &face_out.spectral_skin);
        }
        if let Some(drive) = summary.pelvic_drive {
            ui.label(
                RichText::new(format!(
                    "PelvicTissueDrive — perfusion {:.2}, engorgement {:.2}, compliance {:.2}, moisture {:.2}, pooled {:.3} L | {} ({} v / {} tri, {} anat ch)",
                    drive.perfusion,
                    drive.engorgement,
                    drive.compliance_scale,
                    drive.moisture,
                    summary.pooled_blood_l,
                    summary.pelvic_surface.provider_id,
                    summary.pelvic_surface.vertex_count,
                    summary.pelvic_surface.triangle_count,
                    summary.pelvic_surface.anatomy_bus_channels,
                ))
                .small()
                .color(CHROMA_CYAN_2D),
            );
        } else {
            ui.label(
                RichText::new(format!(
                    "Pelvic surface slot: {} ({} v / {} tri)",
                    summary.pelvic_surface.provider_id,
                    summary.pelvic_surface.vertex_count,
                    summary.pelvic_surface.triangle_count,
                ))
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
    }

    fn draw_super_persona_instinct_panel(&mut self, ui: &mut Ui) {
        if let Some(train_res) = self.super_persona_instinct.poll_folder_training() {
            match train_res {
                Ok(pack_path) => {
                    if let Some(face) = self.super_persona_instinct.face_instinct().cloned() {
                        self.super_persona.set_face_instinct(face);
                    }
                    self.super_persona_preview_ui.stamp = None;
                    self.last_status = Some(format!(
                        "Trained & mounted .fipack from folder: {}",
                        pack_path.display()
                    ));
                }
                Err(err) => {
                    self.last_status = Some(format!("Folder training failed: {err}"));
                }
            }
        }

        ui.separator();
        ui.label(
            RichText::new("Instinct .fipack Bus Router (FPACK01 / FPACK02)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(
                "Load or train a .fipack and toggle OSC/MIDI buses. Retains real FPINST01 core and \
                 FPFACE01 face weights; /rig/biped/anatomy stays silent unless the anatomy plugin is enabled.",
            )
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.horizontal(|ui| {
            let width = (ui.available_width() - 95.0).max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_instinct.pack_path_input)
                    .hint_text("path/to/pack.fipack")
                    .desired_width(width),
            );
            if ui.button("Load .fipack").clicked() {
                let path = self.super_persona_instinct.pack_path_input.trim().to_owned();
                if path.is_empty() {
                    self.last_status = Some("Enter a .fipack path first".to_string());
                } else {
                    match self.super_persona_instinct.load_path(&path) {
                        Ok(()) => {
                            if let Some(face) = self.super_persona_instinct.face_instinct().cloned() {
                                self.super_persona.set_face_instinct(face);
                            }
                            self.super_persona_preview_ui.stamp = None;
                        }
                        Err(err) => {
                            self.super_persona_instinct.last_error = Some(err.clone());
                            self.last_status = Some(err);
                        }
                    }
                }
            }
        });

        ui.horizontal(|ui| {
            let width = (ui.available_width() - 250.0).max(100.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_instinct.train_folder_input)
                    .hint_text("animation folder (BVH/GLB/ARKit CSV)")
                    .desired_width(width),
            );
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_instinct.train_pack_name_input)
                    .hint_text("pack name")
                    .desired_width(95.0),
            );
            if self.super_persona_instinct.train_running {
                if ui.button("Cancel").clicked() {
                    self.super_persona_instinct.cancel_folder_training();
                }
            } else if ui.button("Train .fipack from Folder").clicked() {
                let folder = self
                    .super_persona_instinct
                    .train_folder_input
                    .trim()
                    .to_owned();
                let name = self
                    .super_persona_instinct
                    .train_pack_name_input
                    .trim()
                    .to_owned();
                if let Err(err) =
                    self.super_persona_instinct
                        .start_folder_training(&folder, &name, Some(42))
                {
                    self.last_status = Some(err);
                }
            }
        });
        if self.super_persona_instinct.train_running {
            let text = self
                .super_persona_instinct
                .train_status
                .clone()
                .unwrap_or_else(|| "Training...".to_string());
            ui.add(
                egui::ProgressBar::new(self.super_persona_instinct.train_progress)
                    .text(text)
                    .animate(true),
            );
            ui.ctx().request_repaint();
        } else if let Some(train_status) = &self.super_persona_instinct.train_status {
            ui.label(
                RichText::new(train_status)
                    .small()
                    .color(CHROMA_CYAN_2D),
            );
        }

        let mut anat_enabled = self.super_persona_instinct.anatomy_plugin_enabled;
        if ui
            .checkbox(
                &mut anat_enabled,
                "Enable /rig/biped/anatomy bus (requires anatomy plugin)",
            )
            .changed()
        {
            self.super_persona_instinct
                .set_anatomy_plugin_enabled(anat_enabled);
        }

        let ((hips, _), tips) = self.super_persona.posed_root_and_tips();
        ui.label(
            RichText::new(format!(
                "Live posed root ({:.2}, {:.2}, {:.2}) | head ({:.2}, {:.2}, {:.2})",
                hips.x, hips.y, hips.z, tips[4].x, tips[4].y, tips[4].z
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        let entries = self.super_persona_instinct.bus_entries();
        if entries.is_empty() {
            ui.label(
                RichText::new("No .fipack loaded.")
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        } else {
            for entry in entries {
                ui.horizontal(|ui| {
                    let mut enabled = !entry.muted;
                    let label = format!(
                        "{} ({:?}, {} ch, hash {:016x})",
                        entry.namespace, entry.rig_class, entry.channel_count, entry.schema_hash
                    );
                    if ui.checkbox(&mut enabled, label).changed() {
                        let _ = self
                            .super_persona_instinct
                            .set_bus_muted(&entry.namespace, !enabled);
                    }
                });
            }
        }

        if let Some(status) = &self.super_persona_instinct.last_status {
            ui.label(RichText::new(status).small().color(STUDIO_OBSIDIAN_TEXT_MUTED));
        }
        if let Some(err) = &self.super_persona_instinct.last_error {
            ui.label(RichText::new(err).small().color(CHROMA_MAGENTA_AI));
        }
    }

    fn draw_super_persona_project_commands(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.label(
            RichText::new("Project commands (SuperPersonaProgram)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );

        ui.horizontal(|ui| {
            ui.label("Title");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_title_input)
                    .hint_text("project title"),
            );
            if ui.button("Set title").clicked() {
                let title = self.super_persona_title_input.trim().to_owned();
                let _ = self.set_super_persona_title(&title);
            }
        });

        ui.horizontal(|ui| {
            ui.label("Look JSON");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_look_input)
                    .hint_text("path to MhpkgLookSpec look-settings JSON"),
            );
            if ui.button("Replace look").clicked() {
                let path = self.super_persona_look_input.trim().to_owned();
                let _ = self.replace_super_persona_look(path);
            }
        });
        match self.super_persona.look() {
            Some(look) => {
                ui.label(
                    RichText::new(format!(
                        "Look attached — {} ({}) · preview {} · schema {}",
                        look.asset.name, look.asset.class, look.preview_material_type, look.schema
                    ))
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }
            None => {
                ui.label(
                    RichText::new("No look attached.")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }
        }

        ui.horizontal(|ui| {
            ui.label("CharacterDocument");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_character_document_input)
                    .hint_text("path to Character.persona.json"),
            );
            if ui.button("Attach CharacterDocument").clicked() {
                let path = self
                    .super_persona_character_document_input
                    .trim()
                    .to_owned();
                let _ = self.attach_super_persona_character_document(path);
            }
        });

        let attached = self
            .super_persona
            .program()
            .and_then(|program| program.character_document())
            .map(|document| {
                (
                    document.revision(),
                    document.controls().len(),
                    document.body_controls().is_some(),
                    document.source().relative_path.clone(),
                )
            });
        let has_document = attached.is_some();
        match attached {
            Some((document_revision, control_count, has_body_controls, source)) => {
                let body = if has_body_controls {
                    "attached"
                } else {
                    "none"
                };
                ui.label(
                    RichText::new(format!(
                        "Attached CharacterDocument — revision {document_revision} · \
                         {control_count} control(s) · body controls: {body} · source {source}"
                    ))
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }
            None => {
                ui.label(
                    RichText::new("No CharacterDocument attached.")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }
        }

        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    has_document,
                    egui::Button::new("Publish body controls to CharacterDocument"),
                )
                .on_hover_text(
                    "CharacterDocument::with_revised_body_controls → AttachCharacterDocument via SuperPersonaProgram::apply",
                )
                .clicked()
            {
                let _ = self.publish_super_persona_body_controls_to_document();
            }
            if ui
                .add_enabled(has_document, egui::Button::new("Clear CharacterDocument"))
                .clicked()
            {
                let _ = self.clear_super_persona_character_document();
            }
            if ui.button("Clear body controls").clicked() {
                let _ = self.clear_super_persona_body_controls();
            }
            let can_place = self.super_persona.can_place_character_in_scene();
            if ui
                .add_enabled(
                    can_place,
                    egui::Button::new("Place pinned CharacterDocument in scene"),
                )
                .on_hover_text(
                    "EditorCommand::InsertNode pinning persona_document + persona_document_revision; undoable through the editor command journal",
                )
                .clicked()
            {
                self.super_persona_place_pending = true;
            }
        });

        ui.horizontal(|ui| {
            ui.label("Character controls JSON");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_character_controls_json)
                    .hint_text(r#"{"body/preset/build": 0.5}"#),
            );
            if ui.button("Set character controls").clicked() {
                let json = self.super_persona_character_controls_json.clone();
                let _ = self.set_super_persona_character_controls_json(&json);
            }
        });
        ui.label(
            RichText::new(
                "Character controls JSON is an object of control/name -> number, applied \
                 by SetCharacterControls to the attached CharacterDocument.",
            )
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Character face pose and rights ledger")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let current_pose = self.super_persona.character_face_pose();
        ui.horizontal(|ui| {
            ui.label("Face pose");
            egui::ComboBox::from_id_salt("super_persona_character_face_pose")
                .selected_text(current_pose.map_or("(none)", CharacterFacePose::label))
                .show_ui(ui, |ui| {
                    for pose in CharacterFacePose::ALL {
                        if ui
                            .selectable_label(current_pose == Some(pose), pose.label())
                            .clicked()
                        {
                            let _ = self.set_super_persona_character_face_pose(pose);
                        }
                    }
                });
            if ui
                .add_enabled(current_pose.is_some(), egui::Button::new("Clear face pose"))
                .clicked()
            {
                let _ = self.clear_super_persona_character_face_pose();
            }
        });
        ui.label(
            RichText::new(match current_pose {
                Some(pose) => format!("Face pose — {}", pose.label()),
                None => "No face pose attached.".to_string(),
            })
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.horizontal(|ui| {
            ui.label("Rights ledger JSON");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_rights_ledger_input)
                    .hint_text(r#"path to RightsLedger JSON or inline {"entries": {...}}"#),
            );
            if ui.button("Set rights ledger").clicked() {
                let input = self.super_persona_rights_ledger_input.trim().to_owned();
                let _ = self.set_super_persona_character_rights_ledger(&input);
            }
            if ui.button("Clear rights ledger").clicked() {
                let _ = self.clear_super_persona_character_rights_ledger();
            }
        });
        ui.label(
            RichText::new(character_rights_ledger_summary(
                self.super_persona.character_rights_ledger(),
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Character authored groom (.pgbind / .pgdraw)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.label("Binding .pgbind");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_groom_binding_input)
                    .hint_text("Hair.pgbind (relative to the CharacterDocument file)"),
            );
            ui.label("Curves .pgdraw");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_groom_curves_input)
                    .hint_text("Hair.pgdraw (relative to the CharacterDocument file)"),
            );
        });
        let has_groom = self.super_persona.character_authored_groom().is_some();
        ui.horizontal(|ui| {
            if ui.button("Set validated groom").clicked() {
                let binding = self.super_persona_groom_binding_input.trim().to_owned();
                let curves = self.super_persona_groom_curves_input.trim().to_owned();
                let _ = self.set_super_persona_character_authored_groom(&binding, &curves);
            }
            if ui
                .add_enabled(has_groom, egui::Button::new("Clear groom"))
                .clicked()
            {
                let _ = self.clear_super_persona_character_authored_groom();
            }
        });
        ui.label(
            RichText::new(character_authored_groom_summary(
                self.super_persona.character_authored_groom(),
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Character garments (.glb)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.label("Garment id");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_garment_id_input)
                    .hint_text("coat"),
            );
            ui.label("Garment .glb");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_garment_glb_input)
                    .hint_text("Garments/Coat.glb (relative to the CharacterDocument file)"),
            );
        });
        let has_garment = self
            .super_persona
            .character_garments()
            .is_some_and(|garments| !garments.is_empty());
        ui.horizontal(|ui| {
            if ui.button("Set validated garment").clicked() {
                let garment_id = self.super_persona_garment_id_input.trim().to_owned();
                let glb = self.super_persona_garment_glb_input.trim().to_owned();
                let _ = self.set_super_persona_character_garment(&garment_id, &glb);
            }
            if ui
                .add_enabled(has_garment, egui::Button::new("Clear garment"))
                .clicked()
            {
                let garment_id = self.super_persona_garment_id_input.trim().to_owned();
                let _ = self.clear_super_persona_character_garment(&garment_id);
            }
        });
        ui.label(
            RichText::new(character_garment_summary(
                self.super_persona.character_garments(),
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Character animation clips (from the source GLB)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.label("Clip name");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_animation_clip_input)
                    .hint_text("Walk (exact glTF animation.name)"),
            );
            if ui.button("Set validated animation clip").clicked() {
                let clip_name = self.super_persona_animation_clip_input.trim().to_owned();
                let _ = self.set_super_persona_character_animation_clip(&clip_name);
            }
            if ui.button("Clear clip").clicked() {
                let clip_name = self.super_persona_animation_clip_input.trim().to_owned();
                let _ = self.clear_super_persona_character_animation_clip(&clip_name);
            }
        });
        ui.label(
            RichText::new(animation_clip_summary(self.super_persona.animation_clips()))
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Identity sculpt (SetIdentitySculpt)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.label("Identity sculpt JSON");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_identity_sculpt_input)
                    .hint_text(r#"inline {"rest": [...], "triangles": [...], ...} or a JSON path"#),
            );
            if ui.button("Set identity sculpt").clicked() {
                let input = self.super_persona_identity_sculpt_input.trim().to_owned();
                let _ = self.set_super_persona_identity_sculpt(&input);
            }
        });
        ui.label(
            RichText::new(identity_sculpt_summary(
                self.super_persona.identity_sculpt(),
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Provider job submission (BeginProviderJobSubmission)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.label("Provider job ledger JSON");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_provider_ledger_input)
                    .hint_text(r#"inline {"jobs": {...}} or a JSON path"#),
            );
        });
        ui.horizontal(|ui| {
            ui.label("Job id");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_provider_job_id_input)
                    .hint_text("job-1"),
            );
            ui.label("Exact request text");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_provider_request_input)
                    .hint_text("exact UTF-8 request bytes (sha256 = payload_digest)"),
            );
        });
        ui.horizontal(|ui| {
            if ui.button("Begin provider job submission").clicked() {
                let ledger = self.super_persona_provider_ledger_input.trim().to_owned();
                let job_id = self.super_persona_provider_job_id_input.trim().to_owned();
                let exact_request = self.super_persona_provider_request_input.clone();
                let _ = self.begin_super_persona_provider_job_submission(
                    &ledger,
                    &job_id,
                    &exact_request,
                );
            }
        });
        ui.label(
            RichText::new(provider_job_ledger_summary(
                self.super_persona.provider_job_ledger(),
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.separator();
        ui.label(
            RichText::new("Humanoit macro (foreplay.persona.humanoit-body-macro/1)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.label("Humanoit macro JSON");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_humanoit_macro_input)
                    .hint_text("path to Humanoit 29-macro JSON"),
            );
            if ui.button("Set Humanoit macro").clicked() {
                let path = self.super_persona_humanoit_macro_input.trim().to_owned();
                let _ = self.set_super_persona_humanoit_macro(path);
            }
        });
        match self.super_persona.humanoit_macro() {
            Some(state) => {
                ui.label(
                    RichText::new(humanoit_macro_summary(state))
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }
            None => {
                ui.label(
                    RichText::new("No Humanoit macro attached.")
                        .small()
                        .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                );
            }
        }
        let has_macro = self.super_persona.humanoit_macro().is_some();
        ui.horizontal_wrapped(|ui| {
            if ui.button("Reset Humanoit macro").clicked() {
                let _ = self.reset_super_persona_humanoit_macro();
            }
            if ui.button("Clear Humanoit macro").clicked() {
                let _ = self.clear_super_persona_humanoit_macro();
            }
            if ui
                .add_enabled(
                    has_document && has_macro,
                    egui::Button::new("Publish Humanoit macro to CharacterDocument"),
                )
                .on_hover_text(
                    "SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument via SuperPersonaProgram::apply",
                )
                .clicked()
            {
                let _ = self.publish_super_persona_humanoit_macro_to_document();
            }
        });
    }

    fn draw_super_persona_body_section(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.label(
            RichText::new("Super Persona project (revisioned authoring)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(
                "Open a saved Super Persona project. Every registry body control below is \
                 committed through SuperPersonaProgram::apply and the returned receipt / revision is shown.",
            )
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.horizontal(|ui| {
            let width = (ui.available_width() - 90.0).max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_path_input)
                    .hint_text("project directory or super-persona.project.json")
                    .desired_width(width),
            );
            if ui.button("Open project").clicked() {
                let path = self.super_persona_path_input.trim().to_owned();
                if path.is_empty() {
                    self.last_status = Some("Enter a Super Persona project path first".to_string());
                } else {
                    let _ = self.open_super_persona_project(path);
                }
            }
            if ui
                .add_enabled(
                    self.super_persona.path().is_some(),
                    egui::Button::new("Reload from disk"),
                )
                .on_hover_text(
                    "Discard this stale in-memory Super Persona program and reopen the project file; undo history is rebuilt from the ledger so an external MCP/CLI edit becomes Studio-undoable",
                )
                .clicked()
            {
                let _ = self.reload_super_persona_project();
            }
        });

        let Some(revision) = self.super_persona.revision() else {
            ui.label(
                RichText::new("No Super Persona project open.")
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
            if let Some(error) = self.super_persona.last_error() {
                ui.label(
                    RichText::new(format!("Super Persona error: {error}"))
                        .small()
                        .color(CHROMA_MAGENTA_AI),
                );
            }
            return;
        };

        let title = self
            .super_persona
            .title()
            .unwrap_or("(untitled)")
            .to_owned();
        ui.label(format!("{title} — revision {revision}"));

        ui.horizontal_wrapped(|ui| {
            let can_undo = self.super_persona.can_undo();
            let can_redo = self.super_persona.can_redo();
            if ui
                .add_enabled(can_undo, egui::Button::new("Undo (Super Persona)"))
                .clicked()
            {
                let _ = self.undo_super_persona();
            }
            if ui
                .add_enabled(can_redo, egui::Button::new("Redo (Super Persona)"))
                .clicked()
            {
                let _ = self.redo_super_persona();
            }
            ui.label(
                RichText::new("(program revision ledger; the live Undo/Redo above are separate)")
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        });

        self.draw_super_persona_project_commands(ui);

        self.draw_super_persona_mhr_preview(ui);
        self.draw_dna_v28_preview(ui);

        ui.horizontal_wrapped(|ui| {
            if ui.button("Reset Super Persona body controls").clicked() {
                let _ = self.reset_super_persona_body_controls();
            }
            if ui.button("Save Super Persona project").clicked() {
                match self.super_persona.save() {
                    Ok(path) => {
                        self.last_status =
                            Some(format!("Saved Super Persona project to {}", path.display()));
                    }
                    Err(error) => {
                        self.last_status = Some(format!("Error: {error}"));
                    }
                }
            }
        });

        let mut linked = self.super_persona.body_symmetry() == BodyControlSymmetry::Linked;
        if ui
            .checkbox(&mut linked, "Linked left/right (mirror bilateral controls)")
            .changed()
        {
            let symmetry = if linked {
                BodyControlSymmetry::Linked
            } else {
                BodyControlSymmetry::Independent
            };
            let _ = self.set_super_persona_body_symmetry(symmetry);
        }

        ui.horizontal(|ui| {
            ui.label("Filter body controls");
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_control_filter)
                    .hint_text("name, label, group, or side"),
            );
        });

        let filter = self.super_persona_control_filter.clone();
        let filter_active = !filter.trim().is_empty();
        let total = BodyControlRegistry::len();
        let mut shown = 0usize;

        for group in BodyControlGroup::ALL {
            let specs = super_persona_group_controls(group, &filter);
            if specs.is_empty() {
                continue;
            }
            shown += specs.len();
            let mut header =
                egui::CollapsingHeader::new(format!("{} ({})", group.label(), specs.len()))
                    .id_salt(("super_persona_body_group", group.label()))
                    .default_open(filter_active || group == BodyControlGroup::Proportions);
            if filter_active {
                header = header.open(Some(true));
            }
            header.show(ui, |ui| {
                for spec in specs {
                    ui.push_id(spec.name, |ui| {
                        let mut value = self.super_persona.body_control_value(spec.id);
                        let label = match spec.side {
                            Some(side) => format!("{} · {}", spec.label, side.label()),
                            None => spec.label.to_string(),
                        };
                        let response = ui
                            .add(egui::Slider::new(&mut value, spec.min..=spec.max).text(label))
                            .on_hover_text(format!(
                                "{}\n{}\nrange {} .. {} {}",
                                spec.name,
                                spec.summary,
                                spec.min,
                                spec.max,
                                spec.unit.symbol()
                            ));
                        if response.changed() {
                            let _ = self.apply_super_persona_body_control(spec.id, value);
                        }
                        ui.label(
                            RichText::new(format!(
                                "{} = {:.3} · range [{:.2}, {:.2}] {}",
                                spec.name,
                                value,
                                spec.min,
                                spec.max,
                                spec.unit.symbol()
                            ))
                            .small()
                            .monospace()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                        );
                    });
                }
            });
        }

        if shown == 0 {
            ui.label(format!("No body controls match \"{}\".", filter.trim()));
        }
        ui.label(
            RichText::new(format!("Showing {shown} of {total} body controls"))
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        if let Some(receipt) = self.super_persona.last_receipt() {
            let changed = if receipt.changed_components.is_empty() {
                "none".to_string()
            } else {
                receipt.changed_components.join(", ")
            };
            ui.label(
                RichText::new(format!(
                    "receipt revision {} ← {} · changed: {changed} · actor: {}",
                    receipt.new_revision, receipt.previous_revision, receipt.actor
                ))
                .small()
                .monospace()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
        if let Some(error) = self.super_persona.last_error() {
            ui.label(
                RichText::new(format!("Super Persona error: {error}"))
                    .small()
                    .color(CHROMA_MAGENTA_AI),
            );
        }
    }

    /// Studio Body-tab section for the derived MHR body preview.
    ///
    /// Loads a local MHR Full Body Starter (read-only) as the evaluation
    /// base, shows the derived moved-vertex / max-displacement summary for
    /// the current revision, and renders the deformed 19,455-vertex MHR
    /// geometry headlessly into an `egui` image. The image follows every
    /// committed apply/undo/redo once it has been rendered once.
    fn draw_super_persona_mhr_preview(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.label(
            RichText::new("MHR body preview (derived, never saved)")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(
                "Read-only evaluation of the current project body controls on the Apache-2.0 \
                 MHR Full Body Starter GLB. The derived preview is editor state only — it is \
                 not written to the project JSON or the revision ledger.",
            )
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        ui.horizontal(|ui| {
            let width = (ui.available_width() - 180.0).max(120.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.super_persona_base_input)
                    .hint_text("local path to MHR Full Body Starter.glb")
                    .desired_width(width),
            );
            if ui.button("Load MHR base + preview").clicked() {
                let path = self.super_persona_base_input.trim().to_owned();
                if path.is_empty() {
                    self.last_status = Some("Enter a local MHR starter GLB path first".to_string());
                } else {
                    let _ = self.load_super_persona_preview_base(path);
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button("Find local MHR starter").clicked() {
                match locate_local_mhr_starter() {
                    Some(path) => {
                        self.super_persona_base_input = path.display().to_string();
                        self.last_status =
                            Some(format!("Found local MHR starter at {}", path.display()));
                    }
                    None => {
                        self.last_status = Some(format!(
                            "No local MHR starter found; set {} or type its path",
                            super_persona_preview::MHR_STARTER_ENV
                        ));
                    }
                }
            }
            let base_loaded = self.super_persona.preview_base().is_some();
            let bio_mode = self.body_studio.live_biological_preview;
            let no_mhr_available = !base_loaded && locate_local_mhr_starter().is_none();
            let render_label = if bio_mode {
                "Render biological preview"
            } else if no_mhr_available {
                "Render preview (bio fallback)"
            } else {
                "Render MHR preview"
            };
            let can_render = base_loaded || bio_mode || no_mhr_available;
            if ui
                .add_enabled(can_render, egui::Button::new(render_label))
                .clicked()
            {
                match self.render_super_persona_preview() {
                    Ok(()) => {
                        let msg = if bio_mode || no_mhr_available {
                            "Rendered live biological body preview"
                        } else {
                            "Rendered derived MHR preview"
                        };
                        self.last_status = Some(msg.to_string());
                    }
                    Err(error) => {
                        self.last_status = Some(format!("Error: {error}"));
                    }
                }
            }
            if ui
                .add_enabled(
                    base_loaded || self.super_persona_preview_ui.stamp.is_some(),
                    egui::Button::new("Clear preview"),
                )
                .clicked()
            {
                self.super_persona.clear_preview();
                self.super_persona_preview_ui = SuperPersonaPreviewUi::default();
                self.last_status = Some("Cleared derived MHR preview".to_string());
            }
            if ui
                .checkbox(
                    &mut self.body_studio.live_biological_preview,
                    "Live Biological Body Preview (No MHR GLB required)",
                )
                .on_hover_text(
                    "Renders the live foreplay-people biological body directly with archetype, \
                     bilateral body layers, voluntary flex, and live lookdev camera/lighting.",
                )
                .changed()
            {
                self.notify_studio_state_changed();
            }
            ui.checkbox(&mut self.lookdev_rig.live_auto_preview, "Live auto-preview")
                .on_hover_text(
                    "Automatically refresh the preview when wired parameters (body controls, \
                     skin look, complexion, lens, lighting, orbit, or biological layers) change. \
                     Auto-spin turntable updates are rate-limited (0.10 s / 2.0 deg).",
                );
        });

        let showing_bio_preview = self.body_studio.live_biological_preview
            || (self.super_persona.preview_base().is_none()
                && self
                    .super_persona_preview_ui
                    .stamp
                    .as_ref()
                    .is_some_and(|s| s.bio_preview_hash != 0));
        if showing_bio_preview {
            let bio_stamp = self.current_biological_preview_stamp();
            ui.label(
                RichText::new(format!(
                    "Biological body preview · {} · body_fat {:.0}% · pump {:.0}% · lookdev {} · Studio rev 0x{:08x}",
                    crate::super_persona_body_studio::body_archetype_label(
                        self.body_studio.selected_archetype
                    ),
                    self.body_studio.body_fat * 100.0,
                    self.body_studio.vascular_pump * 100.0,
                    self.lookdev_rig.summary_line(),
                    self.studio_state_revision_hash() & 0xffff_ffff,
                ))
                .small()
                .monospace()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
            );
            let bio_throttled = !self.can_auto_render_for_stamp(&bio_stamp);
            if self.body_studio.live_biological_preview
                && self.super_persona_preview_ui.stamp.as_ref() != Some(&bio_stamp)
                && self.lookdev_rig.live_auto_preview
                && self.super_persona_preview_ui.last_attempted_stamp.as_ref() != Some(&bio_stamp)
                && !bio_throttled
            {
                let _ = self.render_super_persona_preview();
            }
            let show_bio_tex = self.super_persona_preview_ui.stamp.as_ref() == Some(&bio_stamp)
                || (bio_throttled
                    && self
                        .super_persona_preview_ui
                        .stamp
                        .as_ref()
                        .is_some_and(|s| s.bio_preview_hash != 0));
            if show_bio_tex {
                if self.super_persona_preview_ui.texture.is_none() {
                    if let Some(rgba) = self.super_persona_preview_ui.rgba.as_ref() {
                        let size = self.super_persona_preview_ui.size as usize;
                        let image = egui::ColorImage::from_rgba_unmultiplied([size, size], rgba);
                        self.super_persona_preview_ui.texture = Some(ui.ctx().load_texture(
                            "super-persona-mhr-preview",
                            image,
                            egui::TextureOptions::LINEAR,
                        ));
                    }
                }
                if let Some(texture) = &self.super_persona_preview_ui.texture {
                    ui.add(egui::Image::new((texture.id(), egui::vec2(384.0, 384.0))));
                }
            }
            if let Some(error) = self.super_persona_preview_ui.error.clone() {
                ui.label(
                    RichText::new(format!("Biological preview render error: {error}"))
                        .small()
                        .color(CHROMA_MAGENTA_AI),
                );
            }
            return;
        }

        let has_uvs = self
            .super_persona
            .preview_base()
            .is_some_and(|base| base.has_uvs());
        let mut skin_look = self.super_persona_preview_skin;
        if ui
            .add_enabled(
                has_uvs,
                egui::Checkbox::new(
                    &mut skin_look,
                    "Skin look (procedural albedo + normal + SRMF, 512 px tile)",
                ),
            )
            .on_hover_text(
                "foreplay-persona::skin_synthesis generates the albedo/normal/SRMF maps in \
                 memory and maps them through the MHR TEXCOORD_0 atlas (16× repeat). No \
                 external images. Unchecked = untextured clay look.",
            )
            .changed()
        {
            self.super_persona_preview_skin = skin_look;
            self.notify_studio_state_changed();
        }
        if !has_uvs && self.super_persona.preview_base().is_some() {
            ui.label(
                RichText::new(
                    "This preview base has no TEXCOORD_0 UVs; the skin look is unavailable \
                     and the clay look remains the fallback.",
                )
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }

        // Round-40: opt-in RuntimeLook preview parameters from the attached look.
        let look_attached = self.super_persona.look().is_some();
        let mut use_runtime_look = self.super_persona_preview_use_runtime_look;
        if ui
            .add_enabled(
                look_attached && self.super_persona_preview_skin,
                egui::Checkbox::new(
                    &mut use_runtime_look,
                    "Use RuntimeLook preview params (authored look JSON → typed layer consumer)",
                ),
            )
            .on_hover_text(
                "Round-40 opt-in: attached MhpkgLookSpec → RuntimeLookDocument → preview params.                  Applies 12/158 active MC Tina fields: skin roughness, freckle density, mean                  accent redness → hemoglobin flush, foundation colour/intensity tint. Default                  off; the legacy preview stays byte-identical.",
            )
            .changed()
        {
            self.super_persona_preview_use_runtime_look = use_runtime_look;
            if self.super_persona_preview_ui.stamp.is_some() {
                let _ = self.render_super_persona_preview();
            }
            self.last_status = Some(if use_runtime_look {
                "RuntimeLook preview params enabled (opt-in; 12/158 active fields applied)".to_string()
            } else {
                "RuntimeLook preview params disabled".to_string()
            });
        }
        if !look_attached {
            ui.label(
                RichText::new(
                    "Attach an MhpkgLookSpec look JSON (ReplaceLook) to enable RuntimeLook preview params.",
                )
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
        if self.super_persona_preview_use_runtime_look {
            if let Some(summary) = self.runtime_look_preview_summary() {
                ui.label(
                    RichText::new(format!("RuntimeLook preview · {}", summary.summary_line()))
                        .small()
                        .monospace()
                        .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                for line in &summary.applied {
                    ui.label(
                        RichText::new(format!("applied · {line}"))
                            .small()
                            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                    );
                }
            }
        }
        let macro_state_available = self.super_persona.humanoit_macro().is_some();
        let mut macro_preview =
            self.super_persona.preview_geometry_source() == PreviewGeometrySource::HumanoitMacro;
        if ui
            .add_enabled(
                macro_state_available,
                egui::Checkbox::new(
                    &mut macro_preview,
                    "Humanoit macro preview (official MHR v1.2.2 static NPZ)",
                ),
            )
            .on_hover_text(
                "Evaluates the persisted program.humanoit_macro state with MhrStaticModel \
                 (FOREPLAY_MHR_RIG_NPZ / FOREPLAY_MHR_LOD1_NPZ) and maps the 18,439 LOD1 vertices \
                 into the 19,455 Studio GLB order through the validated vertex map. Needs the \
                 official local NPZ files (not shipped).",
            )
            .changed()
        {
            if macro_preview {
                match self.super_persona.load_mhr_static_model_from_env() {
                    Ok(false) => {
                        self.last_status = Some(format!(
                            "MHR static model unavailable: set {} and {} to the local official NPZ files",
                            super_persona_preview::MHR_RIG_NPZ_ENV,
                            super_persona_preview::MHR_LOD1_NPZ_ENV
                        ));
                    }
                    Ok(true) => {
                        match self
                            .super_persona
                            .set_preview_geometry_source(PreviewGeometrySource::HumanoitMacro)
                        {
                            Ok(()) => {
                                self.last_status = Some(
                                    "Humanoit macro preview enabled (MHR static v1.2.2 evaluator)"
                                        .to_string(),
                                );
                                let _ = self.render_super_persona_preview();
                            }
                            Err(error) => {
                                self.last_status = Some(format!("Error: {error}"));
                            }
                        }
                    }
                    Err(error) => {
                        self.last_status = Some(format!("Error: {error}"));
                    }
                }
            } else {
                let _ = self
                    .super_persona
                    .set_preview_geometry_source(PreviewGeometrySource::BodyControls);
                let _ = self.render_super_persona_preview();
            }
        }
        if !macro_state_available {
            ui.label(
                RichText::new(
                    "No persisted Humanoit macro state attached; set one (Humanoit macro JSON) \
                     to enable the macro preview.",
                )
                .small()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
        if let Some(model) = self.super_persona.mhr_static_model() {
            ui.label(
                RichText::new(format!(
                    "MHR static model loaded: GLB→LOD1 map max rest error {:.2e} m · {} neighbour \
                     fallbacks · {}→{} vertices validated against the official triangles",
                    model.glb_map().max_position_error_m(),
                    model.glb_map().neighbor_fallback_vertices(),
                    super_persona_preview::MHR_STATIC_UV_SPLIT_VERTEX_COUNT,
                    super_persona_preview::MHR_STATIC_VERTEX_COUNT,
                ))
                .small()
                .monospace()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }

        if let Some(base) = self.super_persona.preview_base() {
            ui.label(
                RichText::new(format!(
                    "Preview base: {} · {} verts · {} tris · {} bytes GLB (read-only)",
                    base.source_path().display(),
                    base.vertex_count(),
                    base.triangle_count(),
                    base.source_bytes(),
                ))
                .small()
                .monospace()
                .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        }
        if let Some(error) = self.super_persona.preview_error() {
            ui.label(
                RichText::new(format!("MHR preview error: {error}"))
                    .small()
                    .color(CHROMA_MAGENTA_AI),
            );
        }

        let skin_hash = skin_params_hash(&self.session.archetype.skin);
        let lookdev_hash = self.lookdev_rig.camera_and_lighting_hash();
        let (revision, vertices, triangles, moved, max_mm, overrides, stamp, macro_meta) =
            match self.super_persona.preview_geometry_source() {
                PreviewGeometrySource::BodyControls => {
                    let Some(preview) = self.super_persona.preview() else {
                        if self.super_persona.preview_base().is_some() {
                            ui.label(
                                RichText::new("No derived preview frame yet.")
                                    .small()
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            );
                        }
                        return;
                    };
                    (
                        preview.revision,
                        preview.vertices.len(),
                        preview.triangle_count,
                        preview.moved_vertices,
                        preview.max_displacement_mm(),
                        preview.override_count,
                        SuperPersonaPreviewStamp::of_with_hashes(
                            preview,
                            skin_look,
                            skin_hash,
                            lookdev_hash,
                        ),
                        None,
                    )
                }
                PreviewGeometrySource::HumanoitMacro => {
                    let Some(preview) = self.super_persona.macro_preview() else {
                        if self.super_persona.preview_base().is_some() {
                            ui.label(
                                RichText::new("No derived Humanoit macro preview frame yet.")
                                    .small()
                                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
                            );
                        }
                        return;
                    };
                    (
                        preview.revision,
                        preview.vertices.len(),
                        preview.triangle_count,
                        preview.moved_vertices,
                        preview.max_displacement_mm(),
                        preview.override_count,
                        SuperPersonaPreviewStamp::of_macro_with_hashes(
                            preview,
                            skin_look,
                            skin_hash,
                            lookdev_hash,
                        ),
                        Some((preview.lod1_vertex_count, preview.mapping_max_error_m)),
                    )
                }
            };
        let moved_pct = if vertices == 0 {
            0.0
        } else {
            moved as f32 / vertices as f32 * 100.0
        };
        let look_label = if skin_look { "skin" } else { "clay" };
        match macro_meta {
            Some((lod1_vertices, mapping_error_m)) => {
                ui.label(
                    RichText::new(format!(
                        "Humanoit macro preview · {look_label} · revision {revision} · \
                         {vertices} verts (LOD1 {lod1_vertices} → GLB {vertices} order) · \
                         {moved} moved ({moved_pct:.1}%) vs starter rest · max Δ {max_mm:.2} mm · \
                         {overrides} macro overrides · map error {mapping_error_m:.2e} m"
                    ))
                    .small()
                    .monospace()
                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                ui.label(
                    RichText::new(
                        "Preview source: program.humanoit_macro evaluated by MhrStaticModel \
                         (official MHR v1.2.2 static arrays; independent of body_controls). \
                         Derived — not persisted.",
                    )
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
            }
            None => {
                ui.label(
                    RichText::new(format!(
                        "Derived preview · {look_label} · revision {revision} · {vertices} verts / \
                         {triangles} tris · {moved} moved ({moved_pct:.1}%) · max Δ {max_mm:.2} mm · \
                         {overrides} overrides"
                    ))
                    .small()
                    .monospace()
                    .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
                );
                // Source of truth: the preview evaluates the program's authored
                // body_controls; the attached CharacterDocument snapshot is what the
                // Player consumes. Surface whether they agree (e.g. right after
                // PublishBodyControlsToCharacterDocument) or the draft is unpublished.
                let (agreement_text, agreement_color) = match self
                    .super_persona
                    .preview_document_agreement()
                {
                    PreviewDocumentAgreement::NoDocument => (
                        "Preview source: program.body_controls (no CharacterDocument attached).",
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                    ),
                    PreviewDocumentAgreement::DocumentHasNoBodyControls => (
                        "Preview source: program.body_controls. Attached CharacterDocument has no \
                             body_controls (Player legacy path) — publish to attach this snapshot.",
                        STUDIO_OBSIDIAN_TEXT_MUTED,
                    ),
                    PreviewDocumentAgreement::Matches => (
                        "Preview source: program.body_controls == attached CharacterDocument.body_controls \
                             (published; Player evaluates the same snapshot).",
                        STUDIO_OBSIDIAN_TEXT_NORMAL,
                    ),
                    PreviewDocumentAgreement::Differs => (
                        "Preview source: program.body_controls. Draft differs from the attached \
                             CharacterDocument.body_controls — publish to sync the Player snapshot.",
                        CHROMA_MAGENTA_AI,
                    ),
                };
                ui.label(RichText::new(agreement_text).small().color(agreement_color));
            }
        }

        ui.label(
            RichText::new(format!(
                "Lookdev · {} | Fabric · {} | Studio rev 0x{:08x}",
                self.lookdev_rig.summary_line(),
                self.fabric_drape.summary_line(),
                self.studio_state_revision_hash() & 0xffff_ffff,
            ))
            .small()
            .monospace()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );

        let turntable_throttled = !self.can_auto_render_for_stamp(&stamp);
        if self.super_persona_preview_ui.stamp.as_ref() != Some(&stamp)
            && self.lookdev_rig.live_auto_preview
            && self.super_persona.preview_base().is_some()
            && self.super_persona_preview_ui.last_attempted_stamp.as_ref() != Some(&stamp)
            && !turntable_throttled
        {
            let _ = self.render_super_persona_preview();
        }

        let show_mhr_tex = self.super_persona_preview_ui.stamp.as_ref() == Some(&stamp)
            || (turntable_throttled
                && self
                    .super_persona_preview_ui
                    .stamp
                    .as_ref()
                    .is_some_and(|s| s.bio_preview_hash == 0));
        if show_mhr_tex {
            if self.super_persona_preview_ui.texture.is_none() {
                if let Some(rgba) = self.super_persona_preview_ui.rgba.as_ref() {
                    let size = self.super_persona_preview_ui.size as usize;
                    let image = egui::ColorImage::from_rgba_unmultiplied([size, size], rgba);
                    self.super_persona_preview_ui.texture = Some(ui.ctx().load_texture(
                        "super-persona-mhr-preview",
                        image,
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
            if let Some(texture) = &self.super_persona_preview_ui.texture {
                ui.add(egui::Image::new((texture.id(), egui::vec2(384.0, 384.0))));
            }
        } else if self.super_persona_preview_ui.stamp.is_some() {
            let msg = if self.lookdev_rig.live_auto_preview {
                "Auto-preview could not refresh this state yet (see error below) — click Render MHR preview to retry."
            } else {
                "Live auto-preview is off — click Render MHR preview to refresh it for this state."
            };
            ui.label(RichText::new(msg).small().color(STUDIO_OBSIDIAN_TEXT_MUTED));
        }
        if let Some(error) = self.super_persona_preview_ui.error.clone() {
            ui.label(
                RichText::new(format!("MHR preview render error: {error}"))
                    .small()
                    .color(CHROMA_MAGENTA_AI),
            );
        }
    }

    fn draw_face_tab(&mut self, ui: &mut Ui) {
        ui.collapsing("Face Studio: shape a face with the mouse", |ui| {
            let size = egui::Vec2::new(ui.available_width(), 720.0);
            ui.allocate_ui(size, |ui| self.face_studio.ui(ui));
        });
        ui.horizontal_wrapped(|ui| {
            for identity in PersonaFaceId::ALL {
                let selected = self.session.archetype.face_identity == Some(identity);
                if ui.selectable_label(selected, identity.name()).clicked() && !selected {
                    let _ = self.dispatch(PersonaToolCommand::SetFaceIdentity { identity });
                }
            }
        });
        ui.horizontal_wrapped(|ui| {
            for preset in FaceBoardPreset::ALL {
                if ui.button(preset.label()).clicked() {
                    self.apply_face_board_preset(preset);
                }
            }
        });
        ui.collapsing("Expression channels", |ui| {
            self.draw_expression_channels(ui)
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("Portrait lighting:")
                    .small()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
            for preset in crate::super_persona_lookdev::StudioLightRigPreset::ALL {
                let selected = self.lookdev_rig.light_preset == preset;
                if ui.selectable_label(selected, preset.label()).clicked() && !selected {
                    self.lookdev_rig.set_light_preset(preset);
                }
            }
        });
        if let Some(identity) = self.session.archetype.face_identity {
            self.portrait.draw(
                PortraitRequest {
                    identity,
                    weights: self.session.expression.raw_expressions,
                    skin: self.session.archetype.skin,
                    lookdev: self.lookdev_rig.light_preset.to_portrait_lookdev_preset(),
                },
                ui,
            );
        }
    }

    fn draw_expression_channels(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Expression channels")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let max_idx = RAW_EXPRESSION_COUNT.saturating_sub(1);
        ui.add(
            egui::Slider::new(&mut self.selected_expression_index, 0..=max_idx)
                .text("Channel Index"),
        );

        let idx = self.selected_expression_index.min(max_idx);
        let mut weight = self.session.expression.raw_expressions[idx];
        if ui
            .add(egui::Slider::new(&mut weight, 0.0..=1.0).text("Weight"))
            .changed()
        {
            let _ = self.dispatch(PersonaToolCommand::SetExpressionChannel {
                index: idx,
                value: weight,
            });
        }

        for (ctrl, label) in [
            (FacsControl::JawOpen, "JawOpen"),
            (FacsControl::MouthSmileLeft, "MouthSmileLeft"),
            (FacsControl::MouthSmileRight, "MouthSmileRight"),
            (FacsControl::BrowInnerUp, "BrowInnerUp"),
            (FacsControl::EyeBlinkLeft, "EyeBlinkLeft"),
            (FacsControl::EyeBlinkRight, "EyeBlinkRight"),
        ] {
            let ch_idx = ctrl.index();
            let mut val = self.session.expression.raw_expressions[ch_idx];
            if ui
                .add(egui::Slider::new(&mut val, 0.0..=1.0).text(label))
                .changed()
            {
                let _ = self.dispatch(PersonaToolCommand::SetExpressionChannel {
                    index: ch_idx,
                    value: val,
                });
            }
        }

        ui.separator();
        let active_channels = self
            .session
            .expression
            .raw_expressions
            .iter()
            .filter(|&&w| w.abs() > f32::EPSILON)
            .count();
        ui.label(
            RichText::new("RBF / PSD Corrective & Kan-Fascia Summary")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.label(
            RichText::new(format!(
                "Active FACS: {active_channels}/{RAW_EXPRESSION_COUNT} raw -> {TOTAL_PSD_CHANNELS} PSD channels | Kan-Fascia: 38,672 B vs 180 MB MLDeformer"
            ))
            .small()
            .color(STUDIO_OBSIDIAN_TEXT_MUTED),
        );
    }

    fn draw_hair_tab(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Strand-to-Card Atlas Baker")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut self.draft_atlas_cols)
                    .range(1..=16)
                    .prefix("Cols: "),
            );
            ui.add(
                egui::DragValue::new(&mut self.draft_atlas_rows)
                    .range(1..=16)
                    .prefix("Rows: "),
            );
            if ui.button("Bake Hair Cards").clicked() {
                let _ = self.dispatch(PersonaToolCommand::BakeHairCards {
                    atlas_cols: self.draft_atlas_cols,
                    atlas_rows: self.draft_atlas_rows,
                });
            }
        });
        ui.label(format!(
            "Baked Quads: {} ({}x{}, {} bytes)",
            self.session.hair_atlas.quads.len(),
            self.session.hair_atlas.atlas_cols,
            self.session.hair_atlas.atlas_rows,
            self.session.hair_atlas.byte_footprint()
        ));
    }

    fn draw_clothing_tab(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("2D-to-3D Garment Drape & Fabric Profile")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            for preset in FabricPreset::ALL {
                let selected = !self.fabric_drape.custom_override
                    && self.fabric_drape.preset == preset;
                if ui.selectable_label(selected, preset.label()).clicked() {
                    self.fabric_drape.apply_preset(preset);
                    self.last_status = Some(format!(
                        "Applied fabric drape preset: {}",
                        preset.label()
                    ));
                    changed = true;
                }
            }
        });
        let mut slider_changed = false;
        slider_changed |= ui
            .add(
                egui::Slider::new(&mut self.fabric_drape.stiffness, 0.05..=1.0)
                    .text("Seam Stiffness"),
            )
            .changed();
        slider_changed |= ui
            .add(
                egui::Slider::new(&mut self.fabric_drape.damping, 0.0..=0.8)
                    .text("Drape Damping"),
            )
            .changed();
        slider_changed |= ui
            .add(
                egui::Slider::new(&mut self.fabric_drape.areal_weight_gsm, 40.0..=700.0)
                    .suffix(" g/m²")
                    .text("Areal Weight"),
            )
            .changed();
        slider_changed |= ui
            .add(
                egui::Slider::new(&mut self.fabric_drape.friction, 0.05..=1.0)
                    .text("Skin Friction"),
            )
            .changed();
        if slider_changed {
            self.fabric_drape.custom_override = true;
            changed = true;
        }
        ui.label(
            RichText::new(self.fabric_drape.summary_line())
                .small()
                .monospace()
                .color(CHROMA_CYAN_2D),
        );
        ui.horizontal(|ui| {
            if ui.button("Reset Garment Defaults").clicked() {
                self.fabric_drape.reset();
                self.last_status = Some("Reset garment fabric drape to Cotton defaults".to_string());
                changed = true;
            }
        });
        ui.collapsing("Serialized Garment XPBD Summary (JSON)", |ui| {
            ui.label(
                RichText::new(self.garment_summary_json())
                    .small()
                    .monospace()
                    .color(STUDIO_OBSIDIAN_TEXT_MUTED),
            );
        });
        if changed {
            self.last_status = Some(format!(
                "Updated fabric drape (studio rev 0x{:08x}): {}",
                self.studio_state_revision_hash() & 0xffff_ffff,
                self.fabric_drape.summary_line(),
            ));
        }
    }

    fn draw_skin_tab(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("Separable SSS Skin Optics")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        let mut melanin = self.session.archetype.skin.melanin;
        let mut flush = self.session.archetype.skin.hemoglobin_flush;
        let m_changed = ui
            .add(egui::Slider::new(&mut melanin, 0.0..=1.0).text("Melanin"))
            .changed();
        let f_changed = ui
            .add(egui::Slider::new(&mut flush, 0.0..=1.0).text("Hemoglobin Flush"))
            .changed();
        if m_changed || f_changed {
            let _ = self.dispatch(PersonaToolCommand::SetComplexion { melanin, flush });
            self.notify_studio_state_changed();
        }
        ui.separator();
        ui.label(
            RichText::new("8-Band Spectral Skin Optics")
                .strong()
                .color(STUDIO_OBSIDIAN_TEXT_NORMAL),
        );
        if let Some(face_out) = self.super_persona.living_face_output() {
            draw_spectral_skin_readout(ui, &face_out.spectral_skin);
        } else {
            let sp_o2 = (self.super_persona.physiology_summary().spo2_pct / 100.0).clamp(0.0, 1.0);
            let spectral = self.session.archetype.skin.evaluate_spectral(sp_o2);
            draw_spectral_skin_readout(ui, &spectral);
        }
    }

    fn draw_rea_import_tab(&mut self, ui: &mut Ui) {
        egui::ScrollArea::vertical()
            .id_salt("persona-source-intake")
            .show(ui, |ui| {
                self.source_intake.draw(ui, false);
                ui.separator();
                ui.collapsing("Tripo / 3D-Scan Import & Bake Command Builder", |ui| {
                    self.body_studio.draw_scan_bake_ui(ui);
                });
                ui.separator();
                ui.collapsing("Extraction budget estimates", |ui| {
                    self.draw_rea_estimates(ui)
                });
            });
    }

    fn draw_rea_estimates(&mut self, ui: &mut Ui) {
        ui.label(
            RichText::new("REA Clean-Room Character Ingestion")
                .strong()
                .color(CHROMA_MAGENTA_AI),
        );
        ui.horizontal_wrapped(|ui| {
            for (kind, label) in [
                (ReaSourceKind::UeMetaHumanDna, "Reference character DNA"),
                (ReaSourceKind::HumanoitProject, "Humanoit"),
                (ReaSourceKind::MhrParametricBody, "MHR Body"),
                (ReaSourceKind::GlbCharacterScan, "GLB Scan"),
            ] {
                if ui
                    .selectable_label(self.selected_rea_source == kind, label)
                    .clicked()
                {
                    self.selected_rea_source = kind;
                }
            }
        });
        ui.label(format!(
            "Budget: <= {} bones, {} B/vert skin, <= {} tris @ {} us",
            self.rea_budget.max_bone_count,
            self.rea_budget.max_skin_bytes_per_vertex,
            self.rea_budget.max_lod0_triangles,
            self.rea_budget.target_eval_us
        ));
        if ui.button("Build REA Extraction Plan").clicked() {
            self.build_rea_plan();
        }
        if let Some(plan) = &self.last_rea_plan {
            ui.label(format!("Status: {:?}", plan.spec.status));
            for step in &plan.steps {
                ui.label(format!("• {step}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::super_persona_session::STUDIO_BODY_CONTROL;

    const LOOK_FIXTURE: &str = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/mhpkg_look_valid.json"
    ));

    #[test]
    fn body_preset_slider_keeps_blends_convex_and_leaves_face_weights_alone() {
        let mut controls = [
            ("Body preset - Muscular", 0.6),
            ("Face - Chin", -0.35),
            ("Body preset - Heavyset", 0.4),
            ("Body preset - Lean", 0.0),
        ]
        .map(|(name, weight)| source_intake::MorphControl {
            name: name.into(),
            weight,
        });
        set_body_preset_weight(&mut controls, 3, 0.5);
        assert_eq!(
            controls.each_ref().map(|control| control.weight),
            [0.3, -0.35, 0.2, 0.5]
        );

        set_body_preset_weight(&mut controls, 2, 1.0);
        assert_eq!(
            controls.each_ref().map(|control| control.weight),
            [0.0, -0.35, 1.0, 0.0]
        );

        set_body_preset_weight(&mut controls, 2, 0.25);
        assert_eq!(
            controls.map(|control| control.weight),
            [0.0, -0.35, 0.25, 0.0]
        );
    }

    #[test]
    fn tab_transitions_and_rea_plan_generation() {
        let mut panel = PersonaStudioPanel::new("StudioHero");
        assert_eq!(panel.active_tab, PersonaStudioTab::Body);

        for tab in PersonaStudioTab::ALL {
            panel.select_tab(tab);
            assert_eq!(panel.active_tab, tab);
        }

        panel.select_tab(PersonaStudioTab::ReaImport);
        panel.selected_rea_source = ReaSourceKind::HumanoitProject;
        let plan = panel.build_rea_plan();
        assert_eq!(plan.spec.name, "StudioHero");
        assert_eq!(plan.spec.status, ReaIngestStatus::CleanRoomVerified);
        assert!(!plan.steps.is_empty());
    }

    #[test]
    fn command_dispatch_and_undo_redo_update_session() {
        let mut panel = PersonaStudioPanel::new("DispatchHero");
        let initial_height = panel.session.archetype.body.measurements.height_cm;

        panel
            .dispatch(PersonaToolCommand::SetBodyMeasurement {
                height_cm: 192.0,
                waist_cm: 78.0,
            })
            .expect("body command should succeed");
        assert_eq!(panel.session.archetype.body.measurements.height_cm, 192.0);
        assert!(panel.session.can_undo());
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("192.0cm")
        );

        panel
            .dispatch(PersonaToolCommand::SetExpressionChannel {
                index: 10,
                value: 0.65,
            })
            .expect("expression command should succeed");
        assert_eq!(panel.session.expression.raw_expressions[10], 0.65);

        panel
            .dispatch(PersonaToolCommand::SetComplexion {
                melanin: 0.72,
                flush: 0.4,
            })
            .expect("complexion command should succeed");
        assert_eq!(panel.session.archetype.skin.melanin, 0.72);

        panel
            .dispatch(PersonaToolCommand::BakeHairCards {
                atlas_cols: 4,
                atlas_rows: 4,
            })
            .expect("bake command should succeed");
        assert_eq!(panel.session.hair_atlas.atlas_cols, 4);
        assert_eq!(panel.session.hair_atlas.atlas_rows, 4);

        // Undo back to initial height
        assert!(panel.undo());
        assert!(panel.undo());
        assert!(panel.undo());
        assert!(panel.undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            initial_height
        );
        assert!(panel.session.can_redo());

        // Redo first command
        assert!(panel.redo());
        assert_eq!(panel.session.archetype.body.measurements.height_cm, 192.0);
    }

    #[test]
    fn draw_renders_all_tabs_headlessly() {
        let mut panel = PersonaStudioPanel::new("HeadlessUiHero");
        let ctx = egui::Context::default();

        for tab in PersonaStudioTab::ALL {
            panel.select_tab(tab);
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
                panel.draw(ui);
            });
            assert!(!out.shapes.is_empty());
            out.textures_delta.clear();
        }
    }

    #[test]
    fn face_board_presets_dispatch_undoable_commands() {
        use foreplay_persona::PersonaExpressionState;

        let mut panel = PersonaStudioPanel::new("FaceBoardHero");
        assert_eq!(panel.session.expression, PersonaExpressionState::default());

        panel.apply_face_board_preset(FaceBoardPreset::Smile);
        assert!(
            panel.session.expression.raw_expressions[FacsControl::MouthSmileLeft.index()] > 0.5
        );
        assert!(
            panel.session.expression.raw_expressions[FacsControl::MouthSmileRight.index()] > 0.5
        );
        assert!(panel.session.can_undo());

        assert!(panel.session.undo());
        while panel.session.undo() {}
        assert_eq!(panel.session.expression, PersonaExpressionState::default());
    }

    #[test]
    fn studio_super_persona_body_control_hook_commits_receipt_and_saves() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-adoption-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Panel Project")
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut panel = PersonaStudioPanel::new("PanelHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;

        panel.open_super_persona_project(&file).unwrap();
        assert_eq!(panel.super_persona.revision(), Some(0));
        assert!(panel.last_status.as_deref().unwrap().contains("revision 0"));

        let receipt = panel
            .apply_super_persona_body_control(STUDIO_BODY_CONTROL, 0.77)
            .unwrap();
        assert_eq!(receipt.previous_revision, 0);
        assert_eq!(receipt.new_revision, 1);
        assert_eq!(
            receipt.changed_components,
            vec!["body_controls".to_string()]
        );
        assert!(receipt.actor.contains("foreplay-editor"));
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert_eq!(
            panel.super_persona.body_control_value(STUDIO_BODY_CONTROL),
            0.77
        );

        let status = panel.last_status.as_deref().unwrap();
        assert!(
            status.contains("Super Persona revision 1 committed"),
            "{status}"
        );
        assert!(status.contains(&receipt.evidence_id), "{status}");

        // Persisted through the program, not by touching project JSON fields.
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 1);
        assert_eq!(
            reloaded.body_controls().unwrap().value(STUDIO_BODY_CONTROL),
            0.77
        );
        assert_eq!(reloaded.history().last().unwrap().receipt, receipt);

        // The existing live PersonaToolCommand body path is untouched.
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );
        panel
            .dispatch(PersonaToolCommand::SetBodyMeasurement {
                height_cm: 192.0,
                waist_cm: 78.0,
            })
            .unwrap();
        assert_eq!(panel.session.archetype.body.measurements.height_cm, 192.0);
        assert_eq!(panel.super_persona.revision(), Some(1));

        // The Super Persona hook renders inside the Body tab headlessly.
        let ctx = egui::Context::default();
        panel.select_tab(PersonaStudioTab::Body);
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_super_persona_reset_is_a_new_revision() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-reset-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Reset Project")
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut panel = PersonaStudioPanel::new("ResetHero");
        panel.open_super_persona_project(&file).unwrap();
        panel
            .apply_super_persona_body_control(STUDIO_BODY_CONTROL, 0.9)
            .unwrap();
        let receipt = panel.reset_super_persona_body_controls().unwrap();
        assert_eq!(receipt.previous_revision, 1);
        assert_eq!(receipt.new_revision, 2);
        assert_eq!(
            panel.super_persona.body_control_value(STUDIO_BODY_CONTROL),
            STUDIO_BODY_CONTROL.spec().default
        );
        assert_eq!(SuperPersonaProgram::open(&file).unwrap().revision(), 2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn super_persona_body_surface_covers_every_registry_control_by_group() {
        let registry_len = BodyControlRegistry::len();
        assert_eq!(BodyControlId::ALL.len(), registry_len);
        assert!(
            registry_len >= 115,
            "the round-4 surface must cover at least the 115 base controls"
        );

        let mut seen = Vec::new();
        for group in BodyControlGroup::ALL {
            let specs: Vec<_> = BodyControlRegistry::in_group(group).collect();
            assert!(!specs.is_empty(), "{} has no controls", group.label());
            for spec in specs {
                assert_eq!(spec.group, group);
                assert!(spec.max > spec.min, "{} has an empty range", spec.name);
                assert!(
                    (spec.min..=spec.max).contains(&spec.default),
                    "{} default is outside its range",
                    spec.name
                );
                seen.push(spec.id);
            }
        }
        assert_eq!(seen.len(), registry_len);
        let visible: usize = BodyControlGroup::ALL
            .iter()
            .map(|group| super_persona_group_controls(*group, "").len())
            .sum();
        assert_eq!(
            visible, registry_len,
            "unfiltered Studio list must expose every registry control"
        );
        for id in BodyControlId::ALL {
            assert_eq!(
                seen.iter().filter(|&&seen| seen == *id).count(),
                1,
                "{id:?} must be listed exactly once"
            );
        }

        // Filter matches canonical names, labels, group labels and sides.
        let calf = BodyControlRegistry::lookup("calf.left.height").unwrap();
        assert!(super_persona_control_matches(calf, "calf"));
        assert!(super_persona_control_matches(calf, "LEFT"));
        assert!(super_persona_control_matches(calf, "height"));
        assert!(super_persona_control_matches(calf, "Calf"));
        assert!(!super_persona_control_matches(calf, "foot"));
        let proportion = BodyControlRegistry::lookup("proportions.height").unwrap();
        assert!(super_persona_control_matches(proportion, "proportions"));
        assert!(super_persona_control_matches(proportion, " "));
        let filtered: Vec<_> = BodyControlRegistry::all()
            .iter()
            .filter(|spec| super_persona_control_matches(spec, "calf"))
            .collect();
        assert!(!filtered.is_empty());
        assert!(
            filtered
                .iter()
                .all(|spec| spec.group == BodyControlGroup::Calf)
        );

        // Bilateral controls carry a side and a partner; central ones do not.
        assert_eq!(calf.side, Some(BodyControlSide::Left));
        assert_eq!(calf.bilateral_pair().unwrap().name(), "calf.right.height");
        assert_eq!(proportion.side, None);
    }

    #[test]
    fn studio_super_persona_panel_undo_redo_use_revision_ledger_not_live_session() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-undo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Undo Project")
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut panel = PersonaStudioPanel::new("UndoHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        assert!(!panel.session.can_undo());
        assert!(!panel.super_persona.can_undo());

        panel.open_super_persona_project(&file).unwrap();
        let first = panel
            .apply_super_persona_body_control(BodyControlId::BuildMuscleMass, 0.8)
            .unwrap();
        let second = panel
            .apply_super_persona_body_control(BodyControlId::ProportionHeight, 4.0)
            .unwrap();
        let third = panel
            .apply_super_persona_body_control(BodyControlId::HandLeftLength, 1.0)
            .unwrap();
        assert_eq!(
            [first.new_revision, second.new_revision, third.new_revision],
            [1, 2, 3]
        );
        assert_eq!(panel.super_persona.revision(), Some(3));
        assert_eq!(
            panel
                .super_persona
                .body_control_value(BodyControlId::HandRightLength),
            1.0,
            "linked symmetry mirrors the left side"
        );
        // The legacy live session was never touched by the Super Persona path.
        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );

        let undo = panel.undo_super_persona().unwrap();
        assert_eq!((undo.previous_revision, undo.new_revision), (3, 4));
        assert_eq!(panel.super_persona.revision(), Some(4));
        assert_eq!(
            panel
                .super_persona
                .body_control_value(BodyControlId::HandLeftLength),
            0.0
        );
        assert_eq!(
            panel
                .super_persona
                .body_control_value(BodyControlId::ProportionHeight),
            4.0
        );
        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );

        // The existing live Undo path still works and is independent.
        panel
            .dispatch(PersonaToolCommand::SetBodyMeasurement {
                height_cm: 192.0,
                waist_cm: 78.0,
            })
            .unwrap();
        assert!(panel.session.can_undo());
        assert!(panel.undo());
        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );
        assert_eq!(panel.super_persona.revision(), Some(4));

        let redo = panel.redo_super_persona().unwrap();
        assert_eq!((redo.previous_revision, redo.new_revision), (4, 5));
        assert_eq!(
            panel
                .super_persona
                .body_control_value(BodyControlId::HandLeftLength),
            1.0
        );
        assert_eq!(
            panel
                .super_persona
                .body_control_value(BodyControlId::BuildMuscleMass),
            0.8
        );

        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 5);
        let controls = reloaded.body_controls().unwrap();
        assert_eq!(controls.value(BodyControlId::HandLeftLength), 1.0);
        assert_eq!(controls.value(BodyControlId::ProportionHeight), 4.0);
        assert_eq!(controls.value(BodyControlId::BuildMuscleMass), 0.8);

        // Headless draw with the full registry list and an active filter.
        panel.super_persona_control_filter = "hand".to_owned();
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_mhr_preview_follows_apply_undo_redo_and_renders_headless() {
        use super_persona::SuperPersonaProgram;

        let Some(base_path) = locate_local_mhr_starter() else {
            eprintln!(
                "skipping Studio MHR preview test: no local \
                 persona/Persona-Native-Starter/MHR Full Body Starter.glb"
            );
            return;
        };

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio MHR Preview Project")
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut panel = PersonaStudioPanel::new("PreviewHero");
        panel.open_super_persona_project(&file).unwrap();
        assert!(panel.super_persona.preview().is_none());

        panel.load_super_persona_preview_base(&base_path).unwrap();
        assert_eq!(panel.super_persona.revision(), Some(0));
        let preview = panel.super_persona.preview().unwrap();
        assert_eq!(preview.vertices.len(), 19_455);
        assert_eq!(preview.triangle_count, 36_874);
        assert_eq!(preview.moved_vertices, 0);
        assert_eq!(preview.max_displacement_m, 0.0);
        // The first load eagerly renders the neutral geometry headlessly.
        if panel.super_persona_preview_ui.error.is_none() {
            assert_eq!(panel.super_persona_preview_ui.size, 768);
            assert_eq!(
                panel.super_persona_preview_ui.rgba.as_ref().unwrap().len(),
                768 * 768 * 4
            );
            assert_eq!(
                panel.super_persona_preview_ui.stamp,
                Some(SuperPersonaPreviewStamp::of(preview, false))
            );
        }

        let receipt = panel
            .apply_super_persona_body_control(BodyControlId::BuildMuscleMass, 1.0)
            .unwrap();
        assert_eq!(receipt.new_revision, 1);
        {
            let preview = panel.super_persona.preview().unwrap();
            assert_eq!(preview.revision, 1);
            assert_eq!(preview.moved_vertices, 19_455);
            assert!((preview.max_displacement_mm() - 26.885).abs() < 0.05);
            if panel.super_persona_preview_ui.error.is_none() {
                // The visible frame follows the committed revision.
                assert_eq!(
                    panel
                        .super_persona_preview_ui
                        .stamp
                        .as_ref()
                        .map(|s| s.revision),
                    Some(1)
                );
            }
        }

        panel.undo_super_persona().unwrap();
        assert_eq!(panel.super_persona.revision(), Some(2));
        assert_eq!(panel.super_persona.preview().unwrap().moved_vertices, 0);
        panel.redo_super_persona().unwrap();
        assert_eq!(panel.super_persona.revision(), Some(3));
        assert_eq!(
            panel.super_persona.preview().unwrap().moved_vertices,
            19_455
        );

        // Procedural skin look: the studio option renders the same derived
        // geometry through generated albedo/normal/SRMF textures, and the
        // stamp records which look produced the pixels.
        panel.super_persona_preview_skin = true;
        match panel.render_super_persona_preview() {
            Ok(()) => {
                let stamp = panel.super_persona_preview_ui.stamp.clone().unwrap();
                assert!(stamp.skin);
                assert_eq!(stamp.revision, 3);
                assert_eq!(
                    panel.super_persona_preview_ui.rgba.as_ref().unwrap().len(),
                    768 * 768 * 4
                );
                // Clay remains selectable as the fallback look.
                panel.super_persona_preview_skin = false;
                panel.render_super_persona_preview().unwrap();
                assert!(!panel.super_persona_preview_ui.stamp.as_ref().unwrap().skin);
            }
            Err(error) => {
                foreplay_persona::fixtures::skip_or_fail(&format!("skipping studio skin render assertion (no wgpu device?): {error}"));
                panel.super_persona_preview_skin = false;
            }
        }

        // Headless Body-tab draw uploads the staged RGBA into an egui texture.
        panel.super_persona_control_filter = "muscle".to_owned();
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        if panel.super_persona_preview_ui.error.is_none() {
            assert!(panel.super_persona_preview_ui.texture.is_some());
        }
        out.textures_delta.clear();

        // Derived preview never leaks into the authored project.
        let json = std::fs::read_to_string(&file).unwrap();
        assert!(!json.contains("\"preview\""));
        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 3);
        assert_eq!(
            reloaded
                .body_controls()
                .unwrap()
                .value(BodyControlId::BuildMuscleMass),
            1.0
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_humanoit_macro_preview_renders_and_follows_the_committed_revision() {
        use super_persona::SuperPersonaProgram;

        let Some(base_path) = locate_local_mhr_starter() else {
            return;
        };
        let Some((rig_npz, lod1_npz)) = crate::super_persona_preview::mhr_static_env_paths() else {
            eprintln!(
                "skipping Studio Humanoit macro preview test: set {} and {} to the local \
                 official MHR v1.2.2 NPZ files",
                crate::super_persona_preview::MHR_RIG_NPZ_ENV,
                crate::super_persona_preview::MHR_LOD1_NPZ_ENV
            );
            return;
        };

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-macro-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Humanoit Macro Preview Project")
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut panel = PersonaStudioPanel::new("MacroPreviewHero");
        panel.open_super_persona_project(&file).unwrap();
        panel.load_super_persona_preview_base(&base_path).unwrap();
        let receipt = panel
            .super_persona
            .set_humanoit_macro_json(
                r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":50,"muscle":30}}"#,
            )
            .unwrap();
        assert_eq!(receipt.new_revision, 1);
        panel
            .super_persona
            .load_mhr_static_model(&rig_npz, &lod1_npz)
            .unwrap();
        panel
            .super_persona
            .set_preview_geometry_source(PreviewGeometrySource::HumanoitMacro)
            .unwrap();
        let frame = panel.super_persona.macro_preview().cloned().unwrap();
        assert_eq!(frame.revision, 1);
        assert_eq!(frame.override_count, 2);
        assert_eq!(frame.vertices.len(), 19_455);
        assert!(panel.super_persona.preview().is_none());

        // The Studio render path branches to the macro frame and stamps the
        // geometry source; a wgpu failure is reported, not hidden.
        match panel.render_super_persona_preview() {
            Ok(()) => {
                let stamp = panel.super_persona_preview_ui.stamp.clone().unwrap();
                assert_eq!(stamp.source, PreviewGeometrySource::HumanoitMacro);
                assert_eq!(stamp.revision, 1);
                assert_eq!(stamp.override_count, 2);
                assert_eq!(
                    panel.super_persona_preview_ui.rgba.as_ref().unwrap().len(),
                    768 * 768 * 4
                );
            }
            Err(error) => {
                foreplay_persona::fixtures::skip_or_fail(&format!("skipping Studio macro wgpu assertion (no wgpu device?): {error}"));
            }
        }
        panel.super_persona_preview_skin = true;
        let _ = panel.render_super_persona_preview();
        if panel.super_persona_preview_ui.error.is_none() {
            assert!(panel.super_persona_preview_ui.stamp.as_ref().unwrap().skin);
        }
        panel.super_persona_preview_skin = false;

        // A body-controls commit keeps the macro geometry (independent state)
        // but refreshes the derived frame at the new revision.
        let receipt = panel
            .apply_super_persona_body_control(BodyControlId::BuildMuscleMass, 1.0)
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        let after = panel.super_persona.macro_preview().unwrap();
        assert_eq!(after.revision, 2);
        assert_eq!(after.vertices, frame.vertices);

        // Headless Body-tab draw with the macro source active.
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        panel
            .super_persona
            .set_preview_geometry_source(PreviewGeometrySource::BodyControls)
            .unwrap();
        assert!(panel.super_persona.preview().is_some());
        assert!(panel.super_persona.macro_preview().is_none());
        let json = std::fs::read_to_string(&file).unwrap();
        assert!(!json.contains("macro_preview"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_dna_v28_preview_is_opt_in_and_renders_via_checkbox_path() {
        let Some(fixture) = crate::dna_v28_preview::locate_mc_tina_dna_fixture() else {
            eprintln!(
                "skipping Studio DnaV28 preview test: set {} to the official MC Tina face DNA 2.8 \
                 (or restore port_mounts/persona-mc-tina-dna/)",
                crate::dna_v28_preview::MC_TINA_FACE_DNA_ENV
            );
            return;
        };
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-dna-v28-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio DnaV28 Preview Project")
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut panel = PersonaStudioPanel::new("DnaV28PreviewHero");
        panel.open_super_persona_project(&file).unwrap();
        assert!(
            !panel.super_persona_dna_v28_preview,
            "the DnaV28 preview must be opt-in; the existing MHR preview stays the default"
        );
        assert!(panel.super_persona_dna_v28_preview_ui.frame.is_none());

        // The same entry point the checkbox uses; the default preview path is unchanged.
        match panel.set_super_persona_dna_v28_preview(true) {
            Ok(()) => {}
            Err(error) => {
                foreplay_persona::fixtures::skip_or_fail(&format!("skipping Studio DnaV28 preview render assertion: {error}"));
                return;
            }
        }
        assert!(panel.super_persona_dna_v28_preview);
        let frame = panel
            .super_persona_dna_v28_preview_ui
            .frame
            .as_ref()
            .expect("DnaV28 frame");
        assert_eq!(frame.mesh_count, 9);
        assert_eq!(frame.position_count, 33_845);
        assert_eq!(frame.layout_vertex_count, frame.positions.len());
        assert!(frame.triangle_count > 0);
        assert_eq!(frame.raw_control_count, 263);
        assert_eq!(frame.joint_output_count, 7_830);
        assert_eq!(
            panel
                .super_persona_dna_v28_preview_ui
                .source_path
                .as_deref(),
            Some(fixture.face.as_path())
        );
        assert_eq!(
            panel
                .super_persona_dna_v28_preview_ui
                .rgba
                .as_ref()
                .expect("DnaV28 RGBA")
                .len(),
            768 * 768 * 4
        );

        // Headless Body-tab draw runs the checkbox + source label + summary +
        // 384-pt image path and uploads the staged RGBA into an egui texture.
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        assert!(panel.super_persona_dna_v28_preview_ui.texture.is_some());
        out.textures_delta.clear();

        // Turning the checkbox off restores the default state.
        panel.set_super_persona_dna_v28_preview(false).unwrap();
        assert!(!panel.super_persona_dna_v28_preview);
        assert!(panel.super_persona_dna_v28_preview_ui.frame.is_none());
        assert!(panel.super_persona_dna_v28_preview_ui.rgba.is_none());
        assert!(panel.super_persona_dna_v28_preview_ui.texture.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_runtime_look_preview_is_opt_in_and_renders_with_authored_params() {
        use super_persona::SuperPersonaProgram;

        let Some(base_path) = locate_local_mhr_starter() else {
            return;
        };
        let look_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-look.json");
        if !look_path.is_file() {
            eprintln!(
                "skipping Studio RuntimeLook preview test: {} is absent",
                look_path.display()
            );
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-runtime-look-preview-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio RuntimeLook Preview Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let mut panel = PersonaStudioPanel::new("RuntimeLookPreviewHero");
        panel.open_super_persona_project(&file).unwrap();
        panel.load_super_persona_preview_base(&base_path).unwrap();
        assert!(
            !panel.super_persona_preview_use_runtime_look,
            "RuntimeLook preview params must be opt-in"
        );
        assert!(panel.runtime_look_preview_summary().is_none());
        let _ = panel
            .super_persona
            .replace_look_from_path(&look_path)
            .unwrap();
        let summary = panel.runtime_look_preview_summary().unwrap();
        assert_eq!(summary.applied_source_fields.len(), 12);
        assert_eq!(summary.active_fields, 158);
        assert_eq!(summary.unsupported_source_fields.len(), 146);
        assert!(summary.summary_line().contains("applied 4/158"));
        assert!(summary.unavailable_groups.contains(&"wetness".to_string()));

        panel.super_persona_preview_skin = true;
        let legacy = match panel.render_super_persona_preview() {
            Ok(()) => panel.super_persona_preview_ui.rgba.clone().unwrap(),
            Err(error) => {
                foreplay_persona::fixtures::skip_or_fail(&format!("skipping Studio RuntimeLook wgpu render assertion: {error}"));
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        panel.set_super_persona_runtime_look_preview(true).unwrap();
        assert!(panel.super_persona_preview_use_runtime_look);
        let authored = panel.super_persona_preview_ui.rgba.clone().unwrap();
        let changed = legacy
            .chunks_exact(4)
            .zip(authored.chunks_exact(4))
            .filter(|(left, right)| left != right)
            .count();
        assert!(
            changed > 500,
            "opt-in RuntimeLook params must change the preview pixels (changed {changed} px)"
        );
        panel.set_super_persona_runtime_look_preview(false).unwrap();
        assert_eq!(
            panel.super_persona_preview_ui.rgba.as_ref().unwrap(),
            &legacy,
            "disabling RuntimeLook params must restore the legacy frame"
        );

        // Headless Body-tab draw runs the checkbox + summary label path.
        panel.set_super_persona_runtime_look_preview(true).unwrap();
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn studio_character_document_fixture(dir: &Path) -> std::path::PathBuf {
        use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

        let source = dir.join("Assets").join("StudioHero.glb");
        std::fs::create_dir_all(source.parent().unwrap()).unwrap();
        let json = br#"{"asset":{"version":"2.0"}}"#;
        let json_len = json.len().next_multiple_of(4);
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((20 + json_len as u32).to_le_bytes());
        bytes.extend((json_len as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes.resize(20 + json_len, b' ');
        std::fs::write(&source, bytes).unwrap();

        let document = dir.join("StudioHero.persona.json");
        CharacterDocument::create(
            &document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Studio headless test".into(),
            },
        )
        .unwrap();
        document
    }

    #[test]
    fn studio_super_persona_project_command_ui_roundtrips_and_draws_headlessly() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-command-ui-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Command Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let document_path = studio_character_document_fixture(&dir);

        let mut panel = PersonaStudioPanel::new("CommandHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        panel.open_super_persona_project(&file).unwrap();
        assert_eq!(
            panel.super_persona_title_input, "Studio Command Project",
            "opening a project fills the SetTitle field"
        );
        assert!(!panel.session.can_undo());

        let title = panel
            .set_super_persona_title("Studio Command Title")
            .unwrap();
        assert_eq!(title.new_revision, 1);
        assert_eq!(title.changed_components, vec!["title".to_string()]);
        assert_eq!(panel.super_persona_title_input, "Studio Command Title");

        let attach = panel
            .attach_super_persona_character_document(&document_path)
            .unwrap();
        assert_eq!((attach.previous_revision, attach.new_revision), (1, 2));
        assert_eq!(
            panel.super_persona.program().unwrap().character_revision(),
            Some(0)
        );

        panel.super_persona_character_controls_json =
            r#"{"body/preset/build": 0.75, "face/blink_both": 0.25}"#.to_string();
        let controls_json = panel.super_persona_character_controls_json.clone();
        let controls = panel
            .set_super_persona_character_controls_json(&controls_json)
            .unwrap();
        assert_eq!(controls.new_revision, 3);
        assert_eq!(controls.changed_components, vec!["character".to_string()]);
        assert_eq!(
            panel
                .super_persona
                .program()
                .unwrap()
                .character_controls()
                .unwrap()
                .get("body/preset/build"),
            Some(&0.75)
        );

        let body = panel
            .apply_super_persona_body_control(BodyControlId::ProportionHeight, 3.0)
            .unwrap();
        assert_eq!(body.new_revision, 4);
        let publish = panel
            .publish_super_persona_body_controls_to_document()
            .unwrap();
        assert_eq!((publish.previous_revision, publish.new_revision), (4, 5));
        assert_eq!(publish.changed_components, vec!["character".to_string()]);
        let document = panel
            .super_persona
            .program()
            .unwrap()
            .character_document()
            .unwrap()
            .clone();
        assert_eq!(document.revision(), 2);
        assert_eq!(
            document
                .body_controls()
                .unwrap()
                .value(BodyControlId::ProportionHeight),
            3.0
        );
        // The project's own body-control snapshot is unchanged by publishing.
        assert_eq!(
            panel
                .super_persona
                .body_control_value(BodyControlId::ProportionHeight),
            3.0
        );

        // Exercise the whole project-command block plus the registry/filter
        // list in one headless draw (no pointer events are simulated).
        panel.super_persona_character_document_input = document_path.display().to_string();
        panel.super_persona_control_filter = "hand".to_string();
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        let clear = panel.clear_super_persona_character_document().unwrap();
        assert_eq!((clear.previous_revision, clear.new_revision), (5, 6));
        assert!(
            panel
                .super_persona
                .program()
                .unwrap()
                .character_document()
                .is_none()
        );
        let clear_body = panel.clear_super_persona_body_controls().unwrap();
        assert_eq!(
            (clear_body.previous_revision, clear_body.new_revision),
            (6, 7)
        );
        assert!(
            panel
                .super_persona
                .program()
                .unwrap()
                .body_controls()
                .is_none()
        );

        // Legacy live session stays untouched by every Super Persona command.
        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );

        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 7);
        assert_eq!(reloaded.title(), "Studio Command Title");
        assert!(reloaded.character_document().is_none());
        assert!(reloaded.body_controls().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_super_persona_replace_look_path_accepts_valid_and_rejects_bad_schema() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-look-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Look Project")
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut panel = PersonaStudioPanel::new("LookHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        panel.open_super_persona_project(&file).unwrap();
        assert!(panel.super_persona.look().is_none());

        let valid = dir.join("look-valid.json");
        std::fs::write(&valid, LOOK_FIXTURE).unwrap();
        panel.super_persona_look_input = valid.display().to_string();
        let receipt = panel.replace_super_persona_look(&valid).unwrap();
        assert_eq!((receipt.previous_revision, receipt.new_revision), (0, 1));
        assert_eq!(receipt.changed_components, vec!["look".to_string()]);
        let look = panel.super_persona.look().unwrap();
        assert_eq!(look.schema, "foreplay.mhpkg-look/1");
        assert_eq!(look.asset.name, "FixtureCharacter");
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("changed: look")
        );

        // Headless draw exercises the Look JSON row and the look summary line.
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        let bad_schema = dir.join("look-bad-schema.json");
        std::fs::write(
            &bad_schema,
            LOOK_FIXTURE.replacen("foreplay.mhpkg-look/1", "foreplay.mhpkg-look/999", 1),
        )
        .unwrap();
        let error = panel.replace_super_persona_look(&bad_schema).unwrap_err();
        assert!(error.contains("schema"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert_eq!(
            panel.super_persona.look().unwrap().schema,
            "foreplay.mhpkg-look/1"
        );

        let incomplete = dir.join("look-incomplete.json");
        std::fs::write(&incomplete, r#"{"schema":"foreplay.mhpkg-look/1"}"#).unwrap();
        let error = panel.replace_super_persona_look(&incomplete).unwrap_err();
        assert!(error.contains("could not parse look JSON"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(1));

        let error = panel
            .replace_super_persona_look(dir.join("missing-look.json"))
            .unwrap_err();
        assert!(error.contains("could not read look JSON"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(1));

        // Legacy live session untouched.
        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );

        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 1);
        assert_eq!(reloaded.look().unwrap().schema, "foreplay.mhpkg-look/1");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_super_persona_humanoit_macro_ui_roundtrips_and_draws_headlessly() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-humanoit-macro-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Humanoit Macro Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let document_path = studio_character_document_fixture(&dir);

        let mut panel = PersonaStudioPanel::new("MacroHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        panel.open_super_persona_project(&file).unwrap();
        assert!(panel.super_persona.humanoit_macro().is_none());

        let valid = dir.join("humanoit-macro.json");
        std::fs::write(
            &valid,
            r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":50.0,"height":180.0}}"#,
        )
        .unwrap();
        panel.super_persona_humanoit_macro_input = valid.display().to_string();
        let receipt = panel.set_super_persona_humanoit_macro(&valid).unwrap();
        assert_eq!((receipt.previous_revision, receipt.new_revision), (0, 1));
        assert_eq!(
            receipt.changed_components,
            vec!["humanoit_macro".to_string()]
        );
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("changed: humanoit_macro")
        );
        let summary = humanoit_macro_summary(panel.super_persona.humanoit_macro().unwrap());
        assert!(summary.contains("2 override(s)"), "{summary}");
        assert!(summary.contains("frame=50"), "{summary}");
        assert!(summary.contains("height=180"), "{summary}");

        let attach = panel
            .attach_super_persona_character_document(&document_path)
            .unwrap();
        assert_eq!(attach.new_revision, 2);
        let publish = panel
            .publish_super_persona_humanoit_macro_to_document()
            .unwrap();
        assert_eq!((publish.previous_revision, publish.new_revision), (2, 3));
        let document = panel
            .super_persona
            .program()
            .unwrap()
            .character_document()
            .unwrap();
        assert!(document.humanoit_macro().is_some());
        assert_eq!(document.revision(), 1);

        // Headless draw exercises the Humanoit macro block, summary line and
        // the filtered registry list.
        panel.super_persona_control_filter = "hand".to_string();
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        let reset = panel.reset_super_persona_humanoit_macro().unwrap();
        assert_eq!((reset.previous_revision, reset.new_revision), (3, 4));
        let state = panel.super_persona.humanoit_macro().unwrap();
        assert_eq!(state.override_count(), 0);
        assert!(
            humanoit_macro_summary(state).contains("0 override(s)"),
            "{}",
            humanoit_macro_summary(state)
        );

        let bad_schema = dir.join("humanoit-macro-bad-schema.json");
        std::fs::write(
            &bad_schema,
            r#"{"schema":"foreplay.persona.humanoit-body-macro/999","values":{"frame":50.0}}"#,
        )
        .unwrap();
        let error = panel
            .set_super_persona_humanoit_macro(&bad_schema)
            .unwrap_err();
        assert!(error.contains("schema"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(4));

        let error = panel
            .set_super_persona_humanoit_macro(dir.join("missing-macro.json"))
            .unwrap_err();
        assert!(
            error.contains("could not read Humanoit macro JSON"),
            "{error}"
        );
        assert_eq!(panel.super_persona.revision(), Some(4));

        let clear = panel.clear_super_persona_humanoit_macro().unwrap();
        assert_eq!((clear.previous_revision, clear.new_revision), (4, 5));
        assert!(panel.super_persona.humanoit_macro().is_none());
        assert!(
            panel
                .super_persona
                .program()
                .unwrap()
                .character_document()
                .unwrap()
                .humanoit_macro()
                .is_some(),
            "clearing the program snapshot leaves the published document copy"
        );

        // Legacy live session untouched by every Super Persona command.
        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );

        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 5);
        assert!(reloaded.humanoit_macro().is_none());
        assert!(
            reloaded
                .character_document()
                .unwrap()
                .humanoit_macro()
                .is_some()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_super_persona_scene_placement_is_editor_command_and_keeps_character_state() {
        use foreplay_ir::{EditorCommand, IrScene, IrValue};
        use super_persona::{CharacterDocument, SuperPersonaProgram};

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-placement-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Placement Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let document_path = studio_character_document_fixture(&dir);
        let scene_file = dir.join("Scene.fscn");

        let mut app = crate::ForeplayEditorApp::new("Placement Scene");
        app.open_scenes[app.active_scene_index].file_path =
            Some(scene_file.to_string_lossy().into_owned());
        app.persona_studio_panel
            .open_super_persona_project(&file)
            .unwrap();
        let attach = app
            .persona_studio_panel
            .attach_super_persona_character_document(&document_path)
            .unwrap();
        assert_eq!(attach.new_revision, 1);
        assert!(
            app.persona_studio_panel
                .super_persona
                .can_place_character_in_scene()
        );
        assert_eq!(
            app.persona_studio_panel
                .super_persona
                .character_document_path()
                .unwrap(),
            document_path.canonicalize().unwrap().as_path()
        );

        let program_before = app
            .persona_studio_panel
            .super_persona
            .program()
            .unwrap()
            .snapshot()
            .clone();
        let document_before = app
            .persona_studio_panel
            .super_persona
            .program()
            .unwrap()
            .character_document()
            .unwrap()
            .clone();
        let document_bytes_before = std::fs::read(&document_path).unwrap();
        assert!(app.session.tree.active_scene.nodes.is_empty());

        // Building the placement command alone does not touch the scene.
        let command = app
            .persona_studio_panel
            .super_persona
            .scene_placement_command(&app.session.tree.active_scene, &scene_file)
            .unwrap();
        let EditorCommand::InsertNode { node } = &command else {
            panic!("Super Persona placement must be an EditorCommand::InsertNode");
        };
        let node_id = node.id;
        assert_eq!(
            node.properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT),
            Some(&IrValue::String("StudioHero.persona.json".to_string()))
        );
        assert_eq!(
            node.properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT_REVISION),
            Some(&IrValue::I64(0))
        );
        assert!(app.session.tree.active_scene.nodes.is_empty());
        assert_eq!(app.command_history_count, 0);

        // The Studio button sets the pending flag; the tab viewer's dispatcher
        // consumes it and executes through the EditorCommand journal.
        app.persona_studio_panel.super_persona_place_pending = true;
        let placed = crate::persona_studio::consume_super_persona_scene_placement(&mut app)
            .unwrap()
            .expect("a placement request was pending");
        assert_eq!(placed, node_id);
        assert_eq!(app.selected_node, Some(placed));
        assert_eq!(app.command_history_count, 1);
        let placed_node = app.session.tree.active_scene.nodes.get(&placed).unwrap();
        assert!(crate::worldcraft::persona_sandbox::is_person(placed_node));
        assert_eq!(
            placed_node
                .properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT),
            Some(&IrValue::String("StudioHero.persona.json".to_string()))
        );
        assert_eq!(
            placed_node
                .properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT_REVISION),
            Some(&IrValue::I64(0))
        );
        assert_eq!(
            placed_node
                .properties
                .get(crate::super_persona_session::SCENE_LOD_TIER),
            Some(&IrValue::String("HeroLod0".to_string()))
        );
        assert_eq!(placed_node.groups, vec!["persona".to_string()]);
        assert_eq!(
            placed_node.properties.get("position"),
            Some(&IrValue::Vec3([0.0, 1.78 * 0.5, 1.5]))
        );
        assert_eq!(
            placed_node.properties.get("scale"),
            Some(&IrValue::Vec3([1.78; 3]))
        );

        // The pinned scene reference resolves to the exact attached snapshot.
        let relative = match placed_node
            .properties
            .get(crate::worldcraft::persona_sandbox::DOCUMENT)
        {
            Some(IrValue::String(relative)) => relative.clone(),
            _ => panic!("missing persona_document property"),
        };
        let (resolved, resolved_source) =
            CharacterDocument::resolve_scene_reference(&scene_file, &relative, 0).unwrap();
        assert_eq!(&resolved, &document_before);
        assert!(resolved_source.exists());

        // Save/reopen the scene text: the node and both reference properties survive.
        let text = app.session.tree.active_scene.to_fscn_string();
        let round_trip = IrScene::from_fscn_str(&text).unwrap();
        let saved = round_trip.nodes.get(&placed).unwrap();
        assert_eq!(
            saved
                .properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT),
            Some(&IrValue::String(relative.clone()))
        );
        assert_eq!(
            saved
                .properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT_REVISION),
            Some(&IrValue::I64(0))
        );
        let (round_trip_resolved, _) =
            CharacterDocument::resolve_scene_reference(&scene_file, &relative, 0).unwrap();
        assert_eq!(round_trip_resolved, document_before);

        // The scene change is undoable/redoable through the normal journal and
        // never changed character-authoring state or the document file.
        assert_eq!(
            app.persona_studio_panel
                .super_persona
                .program()
                .unwrap()
                .snapshot(),
            &program_before
        );
        assert_eq!(
            app.persona_studio_panel
                .super_persona
                .program()
                .unwrap()
                .character_document()
                .unwrap(),
            &document_before
        );
        assert_eq!(
            std::fs::read(&document_path).unwrap(),
            document_bytes_before
        );
        assert_eq!(app.persona_studio_panel.super_persona.revision(), Some(1));

        app.undo();
        assert!(app.session.tree.active_scene.nodes.is_empty());
        assert_eq!(
            app.persona_studio_panel
                .super_persona
                .program()
                .unwrap()
                .snapshot(),
            &program_before
        );
        app.redo();
        assert_eq!(
            app.session.tree.active_scene.nodes[&placed]
                .properties
                .get(crate::worldcraft::persona_sandbox::DOCUMENT),
            Some(&IrValue::String(relative))
        );

        // A later in-memory document revision that was never written to the
        // document file cannot be pinned: the exact scene ref must resolve.
        app.persona_studio_panel
            .apply_super_persona_body_control(BodyControlId::ProportionHeight, 4.0)
            .unwrap();
        app.persona_studio_panel
            .publish_super_persona_body_controls_to_document()
            .unwrap();
        let error = app
            .persona_studio_panel
            .super_persona
            .scene_placement_command(&app.session.tree.active_scene, &scene_file)
            .unwrap_err();
        assert!(error.contains("is not published"), "{error}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn studio_super_persona_face_pose_and_rights_ledger_ui_roundtrips_headlessly() {
        use super_persona::SuperPersonaProgram;

        const LEDGER: &str = r#"{"entries":{"assets/hero.glb":{"asset_id":"assets/hero.glb","license_id":"LicenseRef-Foreplay-Original","redistribution":"redistributable"}}}"#;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-face-rights-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Face Rights Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let document_path = studio_character_document_fixture(&dir);

        let mut panel = PersonaStudioPanel::new("FaceRightsHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        panel.open_super_persona_project(&file).unwrap();
        panel
            .attach_super_persona_character_document(&document_path)
            .unwrap();
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert!(panel.super_persona.character_face_pose().is_none());
        assert!(panel.super_persona.character_rights_ledger().is_none());

        let pose = panel
            .set_super_persona_character_face_pose(CharacterFacePose::Smile)
            .unwrap();
        assert_eq!(pose.new_revision, 2);
        assert_eq!(pose.changed_components, vec!["character".to_string()]);
        assert_eq!(
            panel.super_persona.character_face_pose(),
            Some(CharacterFacePose::Smile)
        );
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("changed: character")
        );

        panel.super_persona_rights_ledger_input = LEDGER.to_string();
        let input = panel.super_persona_rights_ledger_input.clone();
        let ledger = panel
            .set_super_persona_character_rights_ledger(&input)
            .unwrap();
        assert_eq!(ledger.new_revision, 3);
        assert_eq!(ledger.changed_components, vec!["character".to_string()]);
        assert_eq!(
            panel.super_persona.character_rights_ledger().unwrap().len(),
            1
        );
        let summary =
            character_rights_ledger_summary(panel.super_persona.character_rights_ledger());
        assert!(summary.contains("1 record(s)"), "{summary}");
        assert!(summary.contains("assets/hero.glb"), "{summary}");

        // Headless draw exercises the face-pose ComboBox rows, the rights
        // ledger field and both summaries inside the Project commands block.
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        let error = panel
            .set_super_persona_character_rights_ledger("{not json")
            .unwrap_err();
        assert!(
            error.contains("could not parse character rights ledger JSON"),
            "{error}"
        );
        assert_eq!(panel.super_persona.revision(), Some(3));
        assert_eq!(
            panel.super_persona.character_rights_ledger().unwrap().len(),
            1
        );

        let cleared = panel.clear_super_persona_character_rights_ledger().unwrap();
        assert_eq!(cleared.new_revision, 4);
        assert!(panel.super_persona.character_rights_ledger().is_none());

        let ledger_path = dir.join("rights-ledger.json");
        std::fs::write(&ledger_path, LEDGER).unwrap();
        let from_path = panel
            .set_super_persona_character_rights_ledger(ledger_path.to_string_lossy().as_ref())
            .unwrap();
        assert_eq!(from_path.new_revision, 5);
        assert_eq!(
            panel.super_persona.character_rights_ledger().unwrap().len(),
            1
        );

        let cleared_pose = panel.clear_super_persona_character_face_pose().unwrap();
        assert_eq!(cleared_pose.new_revision, 6);
        assert!(panel.super_persona.character_face_pose().is_none());
        let cleared_ledger = panel.clear_super_persona_character_rights_ledger().unwrap();
        assert_eq!(cleared_ledger.new_revision, 7);
        assert!(panel.super_persona.character_rights_ledger().is_none());

        // Legacy live session untouched, reload reflects the final state.
        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );

        let reloaded = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(reloaded.revision(), 7);
        let document = reloaded.character_document().unwrap();
        assert_eq!(document.face_pose(), None);
        assert!(document.rights_ledger().is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same fixed GLB digest as the Studio CharacterDocument fixture
    /// (`studio_character_document_fixture`).
    const STUDIO_GROOM_GLB_SHA256: &str =
        "d52ea15ab28b6a8dbc5a7623dd23c044eaa0f6460322c22030cc6b976e365637";

    fn studio_groom_packet_bytes() -> (Vec<u8>, Vec<u8>) {
        let digest: Vec<u8> = STUDIO_GROOM_GLB_SHA256
            .as_bytes()
            .chunks(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect();
        let mut binding = b"PGBIND01".to_vec();
        binding.extend_from_slice(&digest);
        for value in [3_u32, 1, 0, 1, 2] {
            binding.extend(value.to_le_bytes());
        }
        for value in [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0] {
            binding.extend(value.to_le_bytes());
        }
        let mut curves = b"PGDRAW01".to_vec();
        curves.extend_from_slice(&digest);
        for value in [1_u32, 3, 0, 2, 0, 1, 2] {
            curves.extend(value.to_le_bytes());
        }
        for value in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.00003,
            0.0, 0.0, 0.08, 0.00002,
        ] {
            curves.extend(value.to_le_bytes());
        }
        (binding, curves)
    }

    fn write_studio_groom_fixture(dir: &Path) {
        let (binding, curves) = studio_groom_packet_bytes();
        std::fs::write(dir.join("Hair.pgbind"), binding).unwrap();
        std::fs::write(dir.join("Hair.pgdraw"), curves).unwrap();
    }

    #[test]
    fn studio_super_persona_authored_groom_ui_roundtrips_headlessly() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-groom-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Groom Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let document_path = studio_character_document_fixture(&dir);

        let mut panel = PersonaStudioPanel::new("GroomHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        panel.open_super_persona_project(&file).unwrap();
        panel
            .attach_super_persona_character_document(&document_path)
            .unwrap();
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert!(panel.super_persona.character_authored_groom().is_none());
        assert_eq!(
            character_authored_groom_summary(panel.super_persona.character_authored_groom()),
            "No authored groom attached."
        );

        // Missing sidecars: error status, no revision, no file change.
        let error = panel
            .set_super_persona_character_authored_groom("Hair.pgbind", "Hair.pgdraw")
            .unwrap_err();
        assert!(
            error.contains("could not validate authored groom"),
            "{error}"
        );
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("could not validate authored groom"),
            "{:?}",
            panel.last_status
        );

        write_studio_groom_fixture(&dir);
        panel.super_persona_groom_binding_input = "Hair.pgbind".to_string();
        panel.super_persona_groom_curves_input = "Hair.pgdraw".to_string();
        let binding = panel.super_persona_groom_binding_input.clone();
        let curves = panel.super_persona_groom_curves_input.clone();
        let receipt = panel
            .set_super_persona_character_authored_groom(&binding, &curves)
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        assert_eq!(receipt.changed_components, vec!["character".to_string()]);
        let groom = panel
            .super_persona
            .character_authored_groom()
            .unwrap()
            .clone();
        assert_eq!(groom.binding_relative_path(), "Hair.pgbind");
        assert_eq!(groom.curves_relative_path(), "Hair.pgdraw");
        let summary =
            character_authored_groom_summary(panel.super_persona.character_authored_groom());
        assert!(summary.contains("Hair.pgdraw"), "{summary}");
        assert!(summary.contains("148 B"), "{summary}");
        assert!(summary.contains(groom.curves_sha256()), "{summary}");
        assert!(summary.contains(groom.binding_sha256()), "{summary}");

        // Auto-save committed the revision and the receipt to disk.
        let autosaved = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(autosaved.revision(), 2);
        assert_eq!(
            autosaved
                .character_document()
                .unwrap()
                .authored_groom()
                .unwrap()
                .curves_relative_path(),
            "Hair.pgdraw"
        );

        // Headless draw with the groom fields and summary populated.
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();

        // Invalid outside-folder path is rejected atomically.
        let outside = dir.parent().unwrap().join(format!(
            "outside-studio-groom-{}-{}.pgbind",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let (binding_bytes, _curves_bytes) = studio_groom_packet_bytes();
        std::fs::write(&outside, binding_bytes).unwrap();
        let escaped = format!("../{}", outside.file_name().unwrap().to_string_lossy());
        let error = panel
            .set_super_persona_character_authored_groom(&escaped, "Hair.pgdraw")
            .unwrap_err();
        assert!(error.contains("under the document folder"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(2));
        assert!(panel.super_persona.character_authored_groom().is_some());
        let _ = std::fs::remove_file(&outside);

        let cleared = panel
            .clear_super_persona_character_authored_groom()
            .unwrap();
        assert_eq!(cleared.new_revision, 3);
        assert!(panel.super_persona.character_authored_groom().is_none());
        assert_eq!(
            SuperPersonaProgram::open(&file).unwrap().revision(),
            3,
            "clear is auto-saved as well"
        );

        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A small, structurally valid, self-contained glTF 2.0 garment GLB with
    /// one skinned triangle (POSITION / JOINTS_0 / WEIGHTS_0 / indices in an
    /// embedded BIN buffer).
    fn studio_garment_glb() -> Vec<u8> {
        let positions: Vec<f32> = vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0];
        let joints: Vec<u16> = vec![0; 12];
        let weights: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let indices: Vec<u16> = vec![0, 1, 2];
        let mut bin = Vec::new();
        for value in &positions {
            bin.extend(value.to_le_bytes());
        }
        for value in &joints {
            bin.extend(value.to_le_bytes());
        }
        for value in &weights {
            bin.extend(value.to_le_bytes());
        }
        for value in &indices {
            bin.extend(value.to_le_bytes());
        }
        let buffer_bytes = bin.len() as u32;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "skin": 0}, {"name": "joint"}],
            "skins": [{"joints": [1]}],
            "meshes": [{
                "name": "Garment",
                "primitives": [{
                    "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                    "indices": 3,
                    "mode": 4
                }]
            }],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [0.5, 0.5, 0.0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                {"buffer": 0, "byteOffset": 60, "byteLength": 48},
                {"buffer": 0, "byteOffset": 108, "byteLength": 6}
            ],
            "buffers": [{"byteLength": buffer_bytes}]
        });
        let mut json = serde_json::to_vec(&json).unwrap();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((total as u32).to_le_bytes());
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes.extend((bin.len() as u32).to_le_bytes());
        bytes.extend(b"BIN\0");
        bytes.extend(bin);
        bytes
    }

    fn write_studio_garment(dir: &Path, relative: &str) -> std::path::PathBuf {
        let path = dir.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, studio_garment_glb()).unwrap();
        path
    }

    #[test]
    fn studio_super_persona_garment_ui_roundtrips_headlessly() {
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-garment-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Garment Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let document_path = studio_character_document_fixture(&dir);

        let mut panel = PersonaStudioPanel::new("GarmentHero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        panel.open_super_persona_project(&file).unwrap();
        panel
            .attach_super_persona_character_document(&document_path)
            .unwrap();
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert!(panel.super_persona.character_garments().unwrap().is_empty());
        assert_eq!(
            character_garment_summary(panel.super_persona.character_garments()),
            "No garment attachments."
        );

        // Missing sidecar: error status, no revision.
        let error = panel
            .set_super_persona_character_garment("coat", "Garments/Coat.glb")
            .unwrap_err();
        assert!(
            error.contains("could not validate garment attachment"),
            "{error}"
        );
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("could not validate garment attachment"),
            "{:?}",
            panel.last_status
        );

        let glb_path = write_studio_garment(&dir, "Garments/Coat.glb");
        let glb_bytes = std::fs::read(&glb_path).unwrap();
        panel.super_persona_garment_id_input = "coat".to_string();
        panel.super_persona_garment_glb_input = "Garments/Coat.glb".to_string();
        let garment_id = panel.super_persona_garment_id_input.clone();
        let glb_input = panel.super_persona_garment_glb_input.clone();
        let receipt = panel
            .set_super_persona_character_garment(&garment_id, &glb_input)
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        assert_eq!(receipt.changed_components, vec!["character".to_string()]);
        let attachment = panel
            .super_persona
            .character_garment("coat")
            .unwrap()
            .clone();
        assert_eq!(attachment.relative_path, "Garments/Coat.glb");
        assert_eq!(attachment.bytes, glb_bytes.len() as u64);
        let summary = character_garment_summary(panel.super_persona.character_garments());
        assert!(summary.contains("coat"), "{summary}");
        assert!(summary.contains("Garments/Coat.glb"), "{summary}");
        assert!(
            summary.contains(&format!("{} B", glb_bytes.len())),
            "{summary}"
        );
        assert!(summary.contains(&attachment.sha256), "{summary}");

        // Auto-save committed the revision and the attachment receipt.
        let autosaved = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(autosaved.revision(), 2);
        assert_eq!(
            autosaved
                .character_document()
                .unwrap()
                .garment_attachment("coat")
                .unwrap()
                .sha256,
            attachment.sha256
        );

        // Headless draw with the garment fields and receipt summary populated.
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut frame = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!frame.shapes.is_empty());
        frame.textures_delta.clear();

        // Outside-folder and absolute paths are rejected atomically.
        let outside = dir.parent().unwrap().join(format!(
            "outside-studio-garment-{}-{}.glb",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&outside, &glb_bytes).unwrap();
        let escaped = format!("../{}", outside.file_name().unwrap().to_string_lossy());
        let error = panel
            .set_super_persona_character_garment("escaped", &escaped)
            .unwrap_err();
        assert!(error.contains("under the document folder"), "{error}");
        let error = panel
            .set_super_persona_character_garment("coat", glb_path.to_string_lossy().as_ref())
            .unwrap_err();
        assert!(error.contains("must be relative"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(2));
        assert!(panel.super_persona.character_garment("coat").is_some());
        let _ = std::fs::remove_file(&outside);

        // Unknown id on clear is a typed error, not a silent no-op.
        let error = panel
            .clear_super_persona_character_garment("unknown")
            .unwrap_err();
        assert!(error.contains("is not attached"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(2));

        let cleared = panel.clear_super_persona_character_garment("coat").unwrap();
        assert_eq!(cleared.new_revision, 3);
        assert!(panel.super_persona.character_garments().unwrap().is_empty());
        assert_eq!(
            character_garment_summary(panel.super_persona.character_garments()),
            "No garment attachments."
        );
        assert_eq!(
            SuperPersonaProgram::open(&file).unwrap().revision(),
            3,
            "clear is auto-saved as well"
        );
        assert!(
            glb_path.exists(),
            "clear does not delete the garment sidecar"
        );

        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Studio CharacterDocument fixture whose source GLB has one named animation
    /// clip ("Walk").
    fn studio_animated_character_document_fixture(dir: &Path) -> std::path::PathBuf {
        use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

        let source = dir.join("Assets").join("StudioAnimHero.glb");
        std::fs::create_dir_all(source.parent().unwrap()).unwrap();
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Root"}],
            "accessors": [
                {"componentType": 5126, "count": 2, "type": "SCALAR",
                 "min": [0.0], "max": [1.0]},
                {"componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "animations": [{
                "name": "Walk",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}]
            }]
        });
        let json_bytes = serde_json::to_vec(&json).unwrap();
        let json_len = json_bytes.len().next_multiple_of(4);
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((20 + json_len as u32).to_le_bytes());
        bytes.extend((json_len as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(&json_bytes);
        bytes.resize(20 + json_len, b' ');
        std::fs::write(&source, bytes).unwrap();

        let document = dir.join("StudioAnimHero.persona.json");
        CharacterDocument::create(
            &document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Studio animation headless test".into(),
            },
        )
        .unwrap();
        document
    }

    fn studio_provider_ledger_approved_json(state: &str) -> String {
        serde_json::json!({
            "jobs": {
                "job-1": {
                    "request": {
                        "provider": "meshy",
                        "operation": "generate",
                        "project": "studio-provider-jobs",
                        "payload_digest": "bfe073ddeba8ee18e3160e6379abd7eaa9d4d34ab63c745cb5f8eda6621bf829",
                        "estimate": {"units": 1, "unit_name": "credits"}
                    },
                    "state": {"state": state}
                }
            }
        })
        .to_string()
    }

    #[test]
    fn studio_super_persona_round32_ui_roundtrips_headlessly() {
        use foreplay_persona::provider_jobs::ProviderJobState;
        use super_persona::SuperPersonaProgram;

        let dir = std::env::temp_dir().join(format!(
            "foreplay-editor-studio-r32-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = SuperPersonaProgram::new_project("Studio Round 32 Project")
            .unwrap()
            .save(&dir)
            .unwrap();
        let document_path = studio_animated_character_document_fixture(&dir);

        let mut panel = PersonaStudioPanel::new("Round32Hero");
        let live_height = panel.session.archetype.body.measurements.height_cm;
        panel.open_super_persona_project(&file).unwrap();
        panel
            .attach_super_persona_character_document(&document_path)
            .unwrap();
        assert_eq!(panel.super_persona.revision(), Some(1));
        assert_eq!(
            animation_clip_summary(panel.super_persona.animation_clips()),
            "No animation clips attached."
        );
        assert_eq!(
            identity_sculpt_summary(panel.super_persona.identity_sculpt()),
            "No identity sculpt."
        );
        assert_eq!(
            provider_job_ledger_summary(panel.super_persona.provider_job_ledger()),
            "No provider job ledger."
        );

        // --- animation clip UI ----------------------------------------------
        panel.super_persona_animation_clip_input = "Walk".to_string();
        let clip_name = panel.super_persona_animation_clip_input.clone();
        let receipt = panel
            .set_super_persona_character_animation_clip(&clip_name)
            .unwrap();
        assert_eq!(receipt.new_revision, 2);
        assert_eq!(receipt.changed_components, vec!["character".to_string()]);
        let clip = panel.super_persona.animation_clip("Walk").unwrap().clone();
        assert_eq!((clip.channels, clip.samplers), (1, 1));
        let summary = animation_clip_summary(panel.super_persona.animation_clips());
        assert!(summary.contains("Walk"), "{summary}");
        assert!(summary.contains("1 ch"), "{summary}");
        assert!(summary.contains(&clip.clip_sha256), "{summary}");

        let error = panel
            .set_super_persona_character_animation_clip("Missing")
            .unwrap_err();
        assert!(
            error.contains("could not validate animation clip"),
            "{error}"
        );
        assert_eq!(panel.super_persona.revision(), Some(2));
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("could not validate animation clip")
        );

        let cleared = panel
            .clear_super_persona_character_animation_clip("Walk")
            .unwrap();
        assert_eq!(cleared.new_revision, 3);
        assert!(panel.super_persona.animation_clip("Walk").is_none());
        assert_eq!(
            animation_clip_summary(panel.super_persona.animation_clips()),
            "No animation clips attached."
        );
        let reset = panel
            .set_super_persona_character_animation_clip("Walk")
            .unwrap();
        assert_eq!(reset.new_revision, 4);

        // --- identity sculpt UI ----------------------------------------------
        let sculpt = serde_json::json!({
            "rest": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "triangles": [[0, 1, 2]],
            "sculpt_positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "sculpt_triangles": [[0, 1, 2]]
        });
        panel.super_persona_identity_sculpt_input = sculpt.to_string();
        let sculpt_input = panel.super_persona_identity_sculpt_input.clone();
        let sculpt_receipt = panel
            .set_super_persona_identity_sculpt(&sculpt_input)
            .unwrap();
        assert_eq!(sculpt_receipt.new_revision, 5);
        assert_eq!(
            sculpt_receipt.changed_components,
            vec!["identity_sculpt".to_string()]
        );
        let summary = identity_sculpt_summary(panel.super_persona.identity_sculpt());
        assert!(summary.contains("3 rest vertex(s)"), "{summary}");
        assert!(summary.contains("1 triangle(s)"), "{summary}");

        let mut bad = sculpt.clone();
        bad["sculpt_triangles"] = serde_json::json!([[2, 1, 0]]);
        let error = panel
            .set_super_persona_identity_sculpt(&bad.to_string())
            .unwrap_err();
        assert!(error.contains("topology mismatch"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(5));
        assert!(
            panel
                .last_status
                .as_deref()
                .unwrap_or_default()
                .contains("topology mismatch")
        );

        // --- provider job submission UI --------------------------------------
        let draft = studio_provider_ledger_approved_json("draft");
        let error = panel
            .begin_super_persona_provider_job_submission(
                &draft,
                "job-1",
                "provider exact request bytes",
            )
            .unwrap_err();
        assert!(error.contains("job not approved"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(5));

        let approved = studio_provider_ledger_approved_json("approved");
        panel.super_persona_provider_ledger_input = approved.clone();
        panel.super_persona_provider_job_id_input = "job-1".to_string();
        panel.super_persona_provider_request_input = "provider exact request bytes".to_string();
        let ledger_input = panel.super_persona_provider_ledger_input.clone();
        let job_id = panel.super_persona_provider_job_id_input.clone();
        let exact_request = panel.super_persona_provider_request_input.clone();
        let submission = panel
            .begin_super_persona_provider_job_submission(&ledger_input, &job_id, &exact_request)
            .unwrap();
        assert_eq!(submission.new_revision, 6);
        assert_eq!(
            submission.changed_components,
            vec!["provider_job_ledger".to_string()]
        );
        let summary = provider_job_ledger_summary(panel.super_persona.provider_job_ledger());
        assert!(summary.contains("job-1"), "{summary}");
        assert!(summary.contains("Submitting"), "{summary}");

        let error = panel
            .begin_super_persona_provider_job_submission(
                &ledger_input,
                &job_id,
                "different request bytes",
            )
            .unwrap_err();
        assert!(error.contains("job not approved"), "{error}");
        assert_eq!(panel.super_persona.revision(), Some(6));

        // Headless draw with all round-32 fields/summaries populated.
        panel.select_tab(PersonaStudioTab::Body);
        let ctx = egui::Context::default();
        let mut frame = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
        assert!(!frame.shapes.is_empty());
        frame.textures_delta.clear();

        // Auto-save has committed every revision to disk.
        let autosaved = SuperPersonaProgram::open(&file).unwrap();
        assert_eq!(autosaved.revision(), 6);
        let snapshot = autosaved.snapshot();
        assert_eq!(
            snapshot
                .character_document
                .as_ref()
                .unwrap()
                .animation_clip("Walk")
                .unwrap()
                .channels,
            1
        );
        assert!(snapshot.identity_sculpt.is_some());
        assert!(matches!(
            snapshot
                .provider_job_ledger
                .as_ref()
                .unwrap()
                .get("job-1")
                .unwrap()
                .state(),
            ProviderJobState::Submitting
        ));

        let cleared = panel
            .clear_super_persona_character_animation_clip("Walk")
            .unwrap();
        assert_eq!(cleared.new_revision, 7);
        assert_eq!(
            SuperPersonaProgram::open(&file).unwrap().revision(),
            7,
            "clear is auto-saved as well"
        );

        assert!(!panel.session.can_undo());
        assert_eq!(
            panel.session.archetype.body.measurements.height_cm,
            live_height
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn super_persona_spectral_skin_telemetry_and_preview_uniforms() {
        let mut panel = PersonaStudioPanel::new("SpectralHero");
        let base = SkinComplexionParams::default();

        // Step resting physiology and verify live spectral uniforms + swatch.
        panel
            .super_persona
            .step_physiology_with_anatomy_bus(1.0, None);
        let rest_u = panel.live_preview_skin_wgsl_uniforms(&base);
        assert_eq!(std::mem::size_of::<SkinWgslUniforms>(), 128);
        assert!(rest_u.has_spectral_optics());
        let rest_mfp = rest_u.spectral_burley_mfp_mm();
        assert!(rest_mfp[0] > rest_mfp[1] && rest_mfp[1] >= rest_mfp[2] && rest_mfp[2] > 0.0);

        // Step exerted high-altitude run to drive flush, sweat, and hypoxia shifts.
        panel.super_persona.physiology_mut().preset = PhysiologyActivityPreset::Run;
        panel.super_persona.physiology_mut().altitude_m = 4800.0;
        panel
            .super_persona
            .step_physiology_with_anatomy_bus(60.0, None);
        let exerted_u = panel.live_preview_skin_wgsl_uniforms(&base);
        let exerted_complexion = panel.live_preview_skin_complexion(&base);
        assert!(exerted_u.has_spectral_optics());
        assert!(
            exerted_u.spectral_roughness() < rest_u.spectral_roughness(),
            "exerted sweat must lower spectral roughness ({} < {})",
            exerted_u.spectral_roughness(),
            rest_u.spectral_roughness()
        );
        assert!(
            exerted_complexion.hemoglobin_flush >= base.hemoglobin_flush,
            "exerted complexion must include live dermal flush"
        );

        // Verify linear-to-sRGB dermal albedo swatch produces visible non-black skin color.
        let spectral = panel
            .super_persona
            .living_face_output()
            .map(|o| o.spectral_skin)
            .unwrap_or_else(|| {
                let sp_o2 =
                    (panel.super_persona.physiology_summary().spo2_pct / 100.0).clamp(0.0, 1.0);
                base.evaluate_spectral(sp_o2)
            });
        let swatch = spectral_albedo_swatch_color32(&spectral);
        assert!(swatch.r() > swatch.b(), "dermal skin swatch should be warm ({swatch:?})");

        // Headless egui draw on both Body (Physiology panel) and Skin tabs renders cleanly.
        let ctx = egui::Context::default();
        for tab in [PersonaStudioTab::Body, PersonaStudioTab::Skin] {
            panel.select_tab(tab);
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
            assert!(!out.shapes.is_empty());
            out.textures_delta.clear();
        }
    }

    #[test]
    fn super_persona_fabric_drape_presets_and_live_auto_preview_stamp_invalidation() {
        use crate::super_persona_lookdev::{StudioLensPreset, StudioLightRigPreset};
        use foreplay_people::body_layers::Muscle;

        let mut panel = PersonaStudioPanel::new("StudioLookdevHero");
        assert!(panel.lookdev_rig.live_auto_preview);

        // All 6 fabric presets produce distinct, finite physical parameters & JSON summaries.
        let mut prev_hashes = std::collections::BTreeSet::new();
        for preset in FabricPreset::ALL {
            panel.fabric_drape.apply_preset(preset);
            assert!(panel.fabric_drape.xpbd_compliance().is_finite());
            assert!(panel.fabric_drape.bend_stiffness().is_finite());
            assert!(panel.fabric_drape.gravity_sag_mm().is_finite());
            let json = panel.garment_summary_json();
            assert!(json.contains(preset.label()));
            assert!(prev_hashes.insert(panel.fabric_drape.revision_hash()));
        }
        assert_eq!(prev_hashes.len(), 6);

        // Studio inspection revision hash tracks lookdev, lens, light, fabric,
        // turntable, and body workbench edits for UI dirty badges.
        let base_hashes = panel.studio_preview_hashes();
        let rev0 = panel.studio_state_revision_hash();

        panel.lookdev_rig.set_lens_preset(StudioLensPreset::Telephoto135mm);
        let after_lens = panel.studio_preview_hashes();
        let rev1 = panel.studio_state_revision_hash();
        assert_ne!(after_lens.lookdev, base_hashes.lookdev);
        assert_ne!(rev1, rev0);

        // Lighting preset maps to live GPU PortraitLookdevPreset and invalidates PortraitRequest.
        assert_eq!(
            panel.lookdev_rig.light_preset.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::StudioNeutral
        );
        let portrait_before = PortraitRequest {
            identity: PersonaFaceId::Dario,
            weights: panel.session.expression.raw_expressions,
            skin: panel.session.archetype.skin,
            lookdev: panel.lookdev_rig.light_preset.to_portrait_lookdev_preset(),
        };
        panel.lookdev_rig.set_light_preset(StudioLightRigPreset::RembrandtWarm);
        let after_light = panel.studio_preview_hashes();
        let rev2 = panel.studio_state_revision_hash();
        assert_ne!(after_light.lookdev, after_lens.lookdev);
        assert_ne!(rev2, rev1);
        let portrait_after = PortraitRequest {
            identity: PersonaFaceId::Dario,
            weights: panel.session.expression.raw_expressions,
            skin: panel.session.archetype.skin,
            lookdev: panel.lookdev_rig.light_preset.to_portrait_lookdev_preset(),
        };
        assert_eq!(portrait_after.lookdev, PortraitLookdevPreset::RembrandtWarm);
        assert_ne!(portrait_after, portrait_before);

        panel.lookdev_rig.set_light_preset(StudioLightRigPreset::RimDrama);
        assert_eq!(
            panel.lookdev_rig.light_preset.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::RimDrama
        );
        panel.lookdev_rig.set_light_preset(StudioLightRigPreset::DaylightNeutral);
        assert_eq!(
            panel.lookdev_rig.light_preset.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::DaylightSoft
        );
        panel.lookdev_rig.set_light_preset(StudioLightRigPreset::CinemaNoir);
        assert_eq!(
            panel.lookdev_rig.light_preset.to_portrait_lookdev_preset(),
            PortraitLookdevPreset::RimDrama
        );

        panel.fabric_drape.apply_preset(FabricPreset::Silk);
        let after_fabric = panel.studio_preview_hashes();
        let rev3 = panel.studio_state_revision_hash();
        assert_ne!(after_fabric.fabric, after_light.fabric);
        assert_ne!(rev3, rev2);

        panel.body_studio.set_muscle(Muscle::Pecs, 0, 1.5);
        let after_body = panel.studio_preview_hashes();
        let rev4 = panel.studio_state_revision_hash();
        assert_ne!(after_body.body_studio, after_fabric.body_studio);
        assert_ne!(rev4, rev3);

        // Wired lookdev_hash tracks camera_and_lighting_hash(); unwired fabric
        // edits and sub-threshold turntable ticks must not invalidate or thrash
        // cached preview stamps.
        let cached_lookdev_hash = panel.lookdev_rig.camera_and_lighting_hash();
        let cached_stamp = SuperPersonaPreviewStamp {
            revision: 0,
            source_path: PathBuf::from("dummy.glb"),
            moved_vertices: 0,
            max_displacement_bits: 0,
            override_count: 0,
            skin: false,
            source: PreviewGeometrySource::BodyControls,
            skin_hash: base_hashes.skin,
            lookdev_hash: cached_lookdev_hash,
            bio_preview_hash: 0,
        };
        panel.super_persona_preview_ui.stamp = Some(cached_stamp.clone());
        panel.record_preview_render_clock();

        // Unwired fabric edit leaves stamp's wired lookdev/bio/skin hashes intact.
        panel.fabric_drape.apply_preset(FabricPreset::Denim);
        assert_eq!(panel.lookdev_rig.camera_and_lighting_hash(), cached_lookdev_hash);
        assert_eq!(panel.super_persona_preview_ui.stamp.as_ref(), Some(&cached_stamp));

        // Sub-threshold turntable spin tick (< 0.10 s and < 2.0 deg) is rate-limited.
        panel.lookdev_rig.turntable_auto_spin = true;
        let rev_before_spin = panel.studio_state_revision_hash();
        let ctx = egui::Context::default();
        panel.select_tab(PersonaStudioTab::Body);
        let mut tiny_spin = egui::RawInput::default();
        tiny_spin.predicted_dt = 0.02;
        let mut out = ctx.run_ui(tiny_spin, |ui| panel.draw(ui));
        out.textures_delta.clear();
        assert_ne!(panel.studio_state_revision_hash(), rev_before_spin);
        assert!(!panel.turntable_allows_auto_render());
        assert_eq!(
            panel.super_persona_preview_ui.stamp.as_ref(),
            Some(&cached_stamp),
            "sub-threshold turntable ticks must not invalidate cached MHR preview stamps"
        );

        // Crossing the 0.10 s / 2.0 deg threshold allows the next turntable refresh.
        let mut step_spin = egui::RawInput::default();
        step_spin.predicted_dt = 0.15;
        let mut out = ctx.run_ui(step_spin, |ui| panel.draw(ui));
        out.textures_delta.clear();
        assert!(panel.turntable_allows_auto_render());
        assert_ne!(panel.lookdev_rig.camera_and_lighting_hash(), cached_lookdev_hash);
        panel.lookdev_rig.turntable_auto_spin = false;

        // Wired bio_preview_hash updates with archetype/body edits.
        let bio_stamp_before = panel.current_biological_preview_stamp();
        assert_ne!(bio_stamp_before.bio_preview_hash, 0);
        panel
            .body_studio
            .apply_archetype(foreplay_people::BodyArchetype::Powerlifter);
        let bio_stamp_after = panel.current_biological_preview_stamp();
        assert_ne!(bio_stamp_after.bio_preview_hash, bio_stamp_before.bio_preview_hash);

        // Wired complexion changes shift skin_hash and invalidate stale MHR stamps.
        panel
            .dispatch(PersonaToolCommand::SetComplexion {
                melanin: 0.72,
                flush: 0.55,
            })
            .expect("complexion update");
        let after_skin = panel.studio_preview_hashes();
        assert_ne!(after_skin.skin, after_body.skin);
        assert_ne!(after_skin.skin, cached_stamp.skin_hash);
        panel.notify_studio_state_changed();
        assert!(panel.super_persona_preview_ui.stamp.is_none());

        // Headless draw across Body, Clothing, Skin, and ReaImport renders cleanly.
        for tab in [
            PersonaStudioTab::Body,
            PersonaStudioTab::Clothing,
            PersonaStudioTab::Skin,
            PersonaStudioTab::ReaImport,
        ] {
            panel.select_tab(tab);
            let mut out = ctx.run_ui(egui::RawInput::default(), |ui| panel.draw(ui));
            assert!(!out.shapes.is_empty());
            out.textures_delta.clear();
        }
    }
}
