//! Player draw data for file-backed, revision-pinned Persona characters.

mod animation;
mod cloth_playback;
mod eyes;
mod glb;
mod groom;
mod face_hair;
mod hair_contact;
mod hair_fill;
mod hairline_fuzz;
mod preview;
mod regional_normals;
mod scalp_underlay;
mod secondary_motion;
mod tissue_quality;

#[cfg(test)]
mod body_controls_tests;
#[cfg(test)]
mod take_tests;

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

pub use preview::{PersonaClipFrame, PersonaClipPreview};
pub use tissue_quality::{PersonaTissueBudget, PersonaTissueQuality};

use bevy_math::{EulerRot, Quat, Vec3};
use foreplay_ir::{IrNode, IrScene, IrValue, NodeId};
use crate::persona_runtime::select_lod_tier;
use foreplay_persona::PersonaLodTier;
use foreplay_persona::authored_groom::AuthoredGroom;
use foreplay_persona::body_controls::BodyControlState;
use foreplay_persona::contact_correction::ContactCorrectionReceipt;
use foreplay_persona::secondary_motion::SecondaryMotionRegionId;
use foreplay_persona::secondary_motion::garment::GarmentContactMetrics;
use foreplay_render::unified_pipeline::UnifiedAuthoredGroomDraw;
use foreplay_render::{HardwareDrawItem3D, ImportedPbrTextures, PerspectiveCamera3D};
use secondary_motion::ActorPlacement;
use super_persona::{CharacterDocument, ControlTake};
use tissue_quality::{Candidate, QualitySelector, TissueView};

/// Diagnostic from one authored tetrahedral region on the current simulation tick.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PersonaTissueMetrics {
    pub region: SecondaryMotionRegionId,
    pub cage_points: usize,
    pub tetrahedra: usize,
    pub max_relative_volume_error: f32,
    pub minimum_volume_ratio: f32,
    pub max_clearance_violation_m: f32,
    pub inversion_rollbacks: u64,
    pub displacement_rollbacks: u64,
    pub failed_ticks: u64,
    pub unsatisfied_contact_ticks: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub garment: Option<GarmentContactMetrics>,
}

#[derive(Debug)]
pub(crate) struct PersonaDraw {
    pub(crate) item: HardwareDrawItem3D,
    pub(crate) maps: Option<Arc<ImportedPbrTextures>>,
    /// Subsurface scattering strength for the unified pass (skin draws).
    pub(crate) sss_strength: f32,
}

/// Summary of a pinned document's body-control evaluation applied to the
/// character rest positions at load time.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct PersonaBodyControlSummary {
    /// Rest-pose vertices displaced by the evaluation.
    pub moved_vertices: usize,
    /// Largest per-vertex displacement from the rest base, in metres.
    pub max_displacement_m: f32,
}

/// Counts of the persisted G5-4 contact-correction receipt applied to the
/// live Player portable-persona geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PersonaContactCorrectionReport {
    pub receipt_hair_offsets: usize,
    pub receipt_root_offsets: usize,
    pub receipt_cloth_offsets: usize,
    pub hair_offsets_applied: usize,
    pub root_offsets_applied: usize,
    pub cloth_offsets_applied: usize,
    pub cloth_offsets_skipped: usize,
    pub rendered_strands: usize,
    pub rendered_strand_budget: usize,
    pub cloth_playback_vertices: usize,
}

#[derive(Debug)]
pub struct PersonaInstance {
    pub revision: u64,
    pub controls: BTreeMap<String, f32>,
    pub source_skins: usize,
    pub source_clips: usize,
    /// The pinned document's attached body-control snapshot. `Some` means the
    /// snapshot was evaluated into the character's rest positions at load
    /// time; `None` is the document-absent (legacy) path.
    pub body_controls: Option<BodyControlState>,
    /// Evaluation summary for `body_controls` (absent when the document has no
    /// attached state).
    pub body_control_summary: Option<PersonaBodyControlSummary>,
    /// Canonical Persona LOD tier. The `persona_lod_tier` scene-reference
    /// property seeds it at load (absent = `HeroLod0`); the latest camera view
    /// may then update it via `PortablePersonaScene::update_lod_tiers`.
    pub lod_tier: PersonaLodTier,
    /// Persisted G5-4 contact-correction receipt loaded from the document's
    /// GroomReceipt. Applied to authored-groom strands on every prepared draw
    /// (and to the cloth playback draw at load).
    contact_correction: Option<ContactCorrectionReceipt>,
    contact_correction_cloth_applied: usize,
    contact_correction_cloth_skipped: usize,
    /// The exact body-control-evaluated rest positions of the canonical MHR
    /// body primitive for the pinned document's `body_controls` snapshot
    /// (before Player staging normalization, morphs, skinning or animation).
    /// `None` when the document has no attached body-control state.
    body_control_rest_positions: Option<Vec<Vec3>>,
    draws: Vec<PersonaDraw>,
    draw_sources: Vec<(usize, usize)>,
    /// Authored ChaosCloth/Tina draw indices in source order (top then shorts).
    cloth_draws: Vec<usize>,
    playback: Option<glb::Playback>,
    groom: Option<groom::PortableGroom>,
    take: Option<PortableTake>,
    height: f32,
    waist: f32,
    tissue_bounds: Option<(Vec3, f32)>,
    /// Optional opt-in precomputed garment playback (scene node property
    /// `persona_cloth_playback`). None on the default path.
    cloth_playback: Option<cloth_playback::ClothPlayback>,
}

impl PersonaInstance {
    /// World-space placement origin used by the LOD camera-distance check.
    pub fn placement_origin(&self, node: &IrNode) -> Vec3 {
        placement(node, self.height).origin
    }

    /// Applies the persisted G5-4 contact-correction receipt from the
    /// document's GroomReceipt to the live Player geometry.
    ///
    /// Hair/roots use `ContactCorrectionReceipt::apply_to_sampled_strands` in
    /// `PortableGroom::draw`. Cloth offsets are applied across every authored
    /// cloth draw in source order (Tina top then shorts), matching the receipt's
    /// global top+shorts vertex order. This is independent of whether a
    /// persona_cloth_playback sidecar is present.
    fn apply_contact_correction(
        &mut self,
        receipt: ContactCorrectionReceipt,
    ) -> Result<(), String> {
        if let Some(groom) = &mut self.groom {
            groom.set_contact_correction(Some(&receipt));
        }
        self.contact_correction = Some(receipt.clone());
        self.contact_correction_cloth_applied = 0;
        self.contact_correction_cloth_skipped = receipt.cloth_offsets.len();
        if !receipt.cloth_offsets.is_empty() {
            let normalization_height = self
                .groom
                .as_ref()
                .map(|groom| groom.scalp.height)
                .filter(|height| height.is_finite() && *height > 1e-5)
                .ok_or("G5-4 contact correction requires a groom normalization height for cloth")?;
            let mut positions: Vec<[f32; 3]> = Vec::new();
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            for &draw_index in &self.cloth_draws {
                let draw = self
                    .draws
                    .get(draw_index)
                    .ok_or("G5-4 contact correction cloth draw is missing")?;
                let start = positions.len();
                positions.extend(draw.item.vertices.iter().map(|vertex| vertex.position));
                ranges.push((draw_index, start));
            }
            if positions.is_empty() {
                return Err(
                    "G5-4 contact correction has cloth offsets but the document has no authored cloth draws"
                        .into(),
                );
            }
            let mut scaled = receipt.clone();
            for offset in &mut scaled.cloth_offsets {
                for channel in &mut offset.offset_m {
                    *channel /= normalization_height;
                }
            }
            scaled.apply_to_cloth_positions(&mut positions)?;
            for (draw_index, start) in ranges {
                let draw = &mut self.draws[draw_index];
                let end = start + draw.item.vertices.len();
                for (vertex, position) in draw
                    .item
                    .vertices
                    .iter_mut()
                    .zip(&positions[start..end])
                {
                    vertex.position = *position;
                }
            }
            self.contact_correction_cloth_applied = receipt.cloth_offsets.len();
            self.contact_correction_cloth_skipped = 0;
        }
        Ok(())
    }

    /// Counts for the last prepared groom draw plus the cloth playback apply.
    /// `hair_offsets_applied`/`root_offsets_applied` come from the most recent
    /// `groom_draw` call (the receipt's sampled-1000 basis mapped to the
    /// current rendered budget). `None` when the document had no contact
    /// correction.
    pub fn contact_correction_report(&self) -> Option<PersonaContactCorrectionReport> {
        let receipt = self.contact_correction.as_ref()?;
        let (hair_offsets_applied, root_offsets_applied) = self
            .groom
            .as_ref()
            .and_then(|groom| groom.contact_correction_applied())
            .unwrap_or((0, 0));
        Some(PersonaContactCorrectionReport {
            receipt_hair_offsets: receipt.hair_offsets.len(),
            receipt_root_offsets: receipt.root_offsets.len(),
            receipt_cloth_offsets: receipt.cloth_offsets.len(),
            hair_offsets_applied,
            root_offsets_applied,
            cloth_offsets_applied: self.contact_correction_cloth_applied,
            cloth_offsets_skipped: self.contact_correction_cloth_skipped,
            rendered_strands: self
                .groom
                .as_ref()
                .map(|groom| groom.rendered_curve_budget())
                .unwrap_or(0),
            rendered_strand_budget: self
                .groom
                .as_ref()
                .map(|groom| groom.rendered_curve_budget())
                .unwrap_or(0),
            cloth_playback_vertices: self
                .cloth_playback
                .as_ref()
                .map(|playback| playback.vertex_count)
                .unwrap_or(0),
        })
    }

    /// Human-readable runtime log line mirroring the Studio round-82 apply log.
    pub fn contact_correction_log(&self) -> Option<String> {
        let report = self.contact_correction_report()?;
        Some(format!(
            "G5-4 contact correction · applied {} hair point offsets + {} root offsets to {} rendered strands (budget {}, receipt sampled-1000 basis); {} cloth offsets applied across authored cloth draws ({} playback vertices, {} skipped)",
            report.hair_offsets_applied,
            report.root_offsets_applied,
            report.rendered_strands,
            report.rendered_strand_budget,
            report.cloth_offsets_applied,
            report.cloth_playback_vertices,
            report.cloth_offsets_skipped,
        ))
    }

    /// Current simulated tier and render blend for this character's authored tissue.
    pub fn tissue_quality(&self) -> Option<PersonaTissueQuality> {
        self.playback
            .as_ref()
            .and_then(glb::Playback::tissue_quality)
    }

    fn tissue_candidate(&self, node: &IrNode, elapsed: f64, view: TissueView) -> Option<Candidate> {
        let (center, radius) = self.tissue_bounds?;
        let pose = placement(node, self.height_at(self.sampled_controls(elapsed)));
        let world_center = pose.matrix().transform_point3(center);
        Some(Candidate {
            id: node.id,
            projected_px: view
                .projected_diameter(world_center, radius * pose.scale.abs().max_element())?,
            work: self.playback.as_ref()?.close_up_work(),
        })
    }

    fn sampled_controls(&self, elapsed: f64) -> Option<&BTreeMap<String, f32>> {
        self.take
            .as_ref()
            .map(|take| take.take.sample_at(elapsed, take.looping))
    }

    fn height_at(&self, controls: Option<&BTreeMap<String, f32>>) -> f32 {
        controls
            .and_then(|frame| frame.get("body/height"))
            .map_or(self.height, |value| value.clamp(-1.0, 1.0))
    }

    fn advance_secondary_motion(&mut self, node: Option<&IrNode>, elapsed: f64) {
        if self.playback.is_none() {
            return;
        }
        let placement =
            node.map(|node| placement(node, self.height_at(self.sampled_controls(elapsed))));
        if let Some(playback) = &mut self.playback {
            playback.advance_secondary_motion(elapsed, placement, self.take.as_ref());
        }
    }

    pub fn selected_clip(&self) -> Option<&str> {
        self.playback.as_ref().and_then(glb::Playback::clip_name)
    }

    /// The evaluated rest positions of the canonical MHR body primitive for
    /// the pinned document's `body_controls` snapshot.
    ///
    /// These are the raw `evaluate_body_controls` vertices Player applies at
    /// load time, before the staging normalization / morph / skinning / pose
    /// path. Use this to confirm a preview evaluates the exact runtime state.
    #[must_use]
    pub fn body_control_rest_positions(&self) -> Option<&[Vec3]> {
        self.body_control_rest_positions.as_deref()
    }

    /// Scene-relative path of the independently sampled control take.
    pub fn selected_take(&self) -> Option<&str> {
        self.take.as_ref().map(|take| take.path.as_str())
    }

    /// Source curve and root counts for the optional authored groom.
    pub fn authored_groom_counts(&self) -> Option<(usize, usize)> {
        self.groom.as_ref().map(groom::PortableGroom::counts)
    }

    /// Effective authored-groom curve budget drawn by the unified hero-strand
    /// pass (all 68,005 for Tina by default; 8,000 under the legacy env flag).
    pub fn authored_groom_rendered_curves(&self) -> Option<usize> {
        self.groom
            .as_ref()
            .map(groom::PortableGroom::rendered_curve_budget)
    }
}

#[derive(Debug)]
struct PortableTake {
    path: String,
    take: ControlTake,
    looping: bool,
}

#[derive(Debug, Default)]
pub struct PortablePersonaScene {
    instances: BTreeMap<NodeId, PersonaInstance>,
    tissue_selector: QualitySelector,
}

impl PortablePersonaScene {
    /// Stage every authored document before running the scene. The scene carries a
    /// file-relative document path and a pinned revision; no path is rewritten.
    pub fn load(scene_path: &Path, scene: &IrScene) -> Result<Self, String> {
        let mut instances = BTreeMap::new();
        for (&id, node) in &scene.nodes {
            if !node.properties.contains_key("persona_document") {
                continue;
            }
            let instance = load_instance(scene_path, node)
                .map_err(|error| format!("Persona on '{}': {error}", node.name))?;
            instances.insert(id, instance);
        }
        Ok(Self {
            instances,
            tissue_selector: QualitySelector::default(),
        })
    }

    pub fn instances(&self) -> &BTreeMap<NodeId, PersonaInstance> {
        &self.instances
    }

    /// Selects the canonical Persona LOD tier for every loaded instance from
    /// the node placement and `camera_position` (same thresholds as the
    /// Persona runtime's `select_lod_tier`). Updates only the `lod_tier`
    /// selection state; revision, controls, skinning, groom and cloth state
    /// are left untouched. Returns the chosen tiers.
    ///
    /// Published persona documents currently carry a single authored
    /// resolution, so no alternate LOD draw set exists yet: every tier binds
    /// the same draws and no geometry pop is introduced.
    pub fn update_lod_tiers(
        &mut self,
        scene: &IrScene,
        camera_position: Vec3,
    ) -> BTreeMap<NodeId, PersonaLodTier> {
        let mut selected = BTreeMap::new();
        for (&id, instance) in &mut self.instances {
            let Some(node) = scene.nodes.get(&id) else {
                continue;
            };
            let distance = camera_position.distance(placement(node, instance.height).origin);
            let tier = select_lod_tier(distance);
            instance.lod_tier = tier;
            if let Some(groom) = &mut instance.groom {
                groom.set_lod_tier(tier);
            }
            selected.insert(id, tier);
        }
        selected
    }

    /// Current LOD tier of every loaded instance (initially `HeroLod0` until
    /// the first `update_lod_tiers` call).
    pub fn lod_tiers(&self) -> BTreeMap<NodeId, PersonaLodTier> {
        self.instances
            .iter()
            .map(|(&id, instance)| (id, instance.lod_tier))
            .collect()
    }

    /// Replace the authored-groom per-tier curve budget ladder
    /// `[HeroLod0, NearLod1, CrowdLod2, ImpostorLod3]` for every loaded
    /// instance that has authored groom. The ladder must be non-increasing.
    /// Used by the G7-2 predeclared-ladder capture harness.
    pub fn set_authored_groom_lod_budget_ladder(
        &mut self,
        ladder: [usize; 4],
    ) -> Result<(), String> {
        for instance in self.instances.values_mut() {
            if let Some(groom) = &mut instance.groom {
                groom.set_lod_budget_ladder(ladder)?;
            }
        }
        Ok(())
    }

    /// Supply the current view for portable tissue selection on subsequent simulation ticks.
    pub fn set_tissue_view(
        &mut self,
        camera: PerspectiveCamera3D,
        viewport_height: u32,
        camera_cut: bool,
    ) {
        self.tissue_selector.set_view(
            TissueView {
                camera,
                viewport_height,
            },
            camera_cut,
        );
    }

    /// Set deterministic admission constraints for future camera-driven ticks.
    pub fn set_tissue_budget(&mut self, budget: PersonaTissueBudget) -> Result<(), String> {
        if !budget.valid() {
            return Err("Tissue screen thresholds must be finite and ordered with a positive retain threshold".into());
        }
        self.tissue_selector.budget = budget;
        Ok(())
    }

    pub(crate) fn advance_secondary_motion(&mut self, scene: &IrScene, elapsed: f64) {
        let view = self.tissue_selector.view;
        let camera_cut = view.is_some_and(|view| {
            let candidates = self.instances.iter().filter_map(|(id, instance)| {
                instance.tissue_candidate(scene.nodes.get(id)?, elapsed, view)
            });
            self.tissue_selector.select(candidates)
        });
        for (id, instance) in &mut self.instances {
            if let Some(playback) = &mut instance.playback {
                playback.set_tissue_quality(
                    view.map(|_| self.tissue_selector.selected(*id)),
                    camera_cut,
                );
            }
            instance.advance_secondary_motion(scene.nodes.get(id), elapsed);
        }
    }

    fn advance_actor(&mut self, node: &IrNode, elapsed: f64) {
        if let Some(instance) = self.instances.get_mut(&node.id) {
            instance.advance_secondary_motion(Some(node), elapsed);
        }
    }

    pub(crate) fn draws(
        &self,
        node: &IrNode,
        elapsed: f64,
    ) -> Option<impl Iterator<Item = PersonaDraw> + '_> {
        let instance = self.instances.get(&node.id)?;
        let controls = instance.sampled_controls(elapsed);
        let height = instance.height_at(controls);
        let waist = controls
            .and_then(|frame| frame.get("body/waist"))
            .map_or(instance.waist, |value| value.clamp(-1.0, 1.0));
        let transform = placement(node, height).matrix();
        let playback = instance
            .playback
            .as_ref()
            .map(|playback| (playback, playback.sample(elapsed)));
        let cloth_playback = instance.cloth_playback.as_ref();
        Some(instance.draws.iter().enumerate().map(move |(index, draw)| {
            let mut item = draw.item.clone();
            if let Some((playback, pose)) = &playback {
                playback.deform(index, pose.as_ref(), controls, waist, &mut item);
            }
            if let Some(cloth) = cloth_playback {
                let _ = cloth.apply(index, elapsed, &transform, &mut item);
            }
            item.model_matrix = transform;
            PersonaDraw {
                item,
                maps: draw.maps.clone(),
                sss_strength: draw.sss_strength,
            }
        }))
    }

    pub(crate) fn groom_draw(
        &self,
        node: &IrNode,
        drawn: &[HardwareDrawItem3D],
    ) -> Result<Option<UnifiedAuthoredGroomDraw>, String> {
        let Some(groom) = self
            .instances
            .get(&node.id)
            .and_then(|instance| instance.groom.as_ref())
        else {
            return Ok(None);
        };
        let scalp = drawn
            .get(groom.scalp.draw)
            .ok_or("Missing animated scalp for the authored groom")?;
        groom.draw(scalp).map(Some)
    }
}

fn load_instance(scene_path: &Path, node: &IrNode) -> Result<PersonaInstance, String> {
    let Some(IrValue::String(reference)) = node.properties.get("persona_document") else {
        return Err("expected a scene-relative persona_document path".into());
    };
    let Some(IrValue::I64(revision)) = node.properties.get("persona_document_revision") else {
        return Err("expected an integer persona_document_revision".into());
    };
    let revision =
        u64::try_from(*revision).map_err(|_| "expected a nonnegative Persona revision")?;
    let (document, bytes, authored_groom) =
        CharacterDocument::read_scene_source_with_groom(scene_path, reference, revision)
            .map_err(|error| error.to_string())?;
    let contact_correction = document
        .authored_groom()
        .and_then(|receipt| receipt.contact_correction())
        .cloned();
    let take = load_take(scene_path, node)?;
    let mut instance = stage_instance(
        node,
        revision,
        document.controls().clone(),
        &bytes,
        authored_groom,
        take,
        document.body_controls(),
    )?;
    if let Some(value) = node.properties.get("persona_cloth_playback") {
        let IrValue::String(reference) = value else {
            return Err("persona_cloth_playback must be a scene-relative path".into());
        };
        if reference.is_empty() {
            return Err("persona_cloth_playback must not be empty".into());
        }
        let path = scene_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(reference);
        let playback = cloth_playback::ClothPlayback::read(&path)?;
        let Some(source) = instance.draw_sources.get(playback.draw_index) else {
            return Err(format!(
                "persona_cloth_playback draw {} is not in this character",
                playback.draw_index
            ));
        };
        if *source != (playback.source_node, playback.source_primitive) {
            return Err(format!(
                "persona_cloth_playback draw {} source is {source:?}, header says ({}, {})",
                playback.draw_index, playback.source_node, playback.source_primitive
            ));
        }
        let Some(draw) = instance.draws.get(playback.draw_index) else {
            return Err("persona_cloth_playback draw is missing".into());
        };
        if draw.item.vertices.len() != playback.vertex_count {
            return Err(format!(
                "persona_cloth_playback has {} vertices, draw has {}",
                playback.vertex_count,
                draw.item.vertices.len()
            ));
        }
        instance.cloth_playback = Some(playback);
    }
    if let Some(contact_correction) = contact_correction {
        instance.apply_contact_correction(contact_correction)?;
    }
    Ok(instance)
}

/// Reads the selected LOD tier from a placed Persona's scene reference.
///
/// `persona_lod_tier` is optional; an old scene without it keeps the default
/// `HeroLod0`. The four values are the exact [`PersonaLodTier`] variant names.
fn selected_lod_tier(node: &IrNode) -> Result<PersonaLodTier, String> {
    match node.properties.get("persona_lod_tier") {
        None => Ok(PersonaLodTier::HeroLod0),
        Some(IrValue::String(value)) => match value.as_str() {
            "HeroLod0" => Ok(PersonaLodTier::HeroLod0),
            "NearLod1" => Ok(PersonaLodTier::NearLod1),
            "CrowdLod2" => Ok(PersonaLodTier::CrowdLod2),
            "ImpostorLod3" => Ok(PersonaLodTier::ImpostorLod3),
            _ => Err(
                "persona_lod_tier must be one of HeroLod0, NearLod1, CrowdLod2, ImpostorLod3".into(),
            ),
        },
        Some(_) => {
            Err("persona_lod_tier must be a string (HeroLod0, NearLod1, CrowdLod2, ImpostorLod3)".into())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_instance(
    node: &IrNode,
    revision: u64,
    mut controls: BTreeMap<String, f32>,
    bytes: &[u8],
    authored_groom: Option<AuthoredGroom>,
    take: Option<PortableTake>,
    body_controls: Option<&BodyControlState>,
) -> Result<PersonaInstance, String> {
    let initial_lod_tier = selected_lod_tier(node)?;
    if let Some(overrides) = node.properties.get("persona_live_controls") {
        let IrValue::Map(overrides) = overrides else {
            return Err("persona_live_controls must be a map".into());
        };
        for (name, value) in overrides {
            let weight = match value {
                IrValue::F64(value) => *value as f32,
                IrValue::I64(value) => *value as f32,
                _ => return Err(format!("control '{name}' must be numeric")),
            };
            if !weight.is_finite() {
                return Err(format!("control '{name}' must be finite"));
            }
            controls.insert(name.clone(), weight);
        }
    }

    let mut applied = BTreeSet::new();
    let height = body_control(&mut controls, &mut applied, "body/height");
    let waist = body_control(&mut controls, &mut applied, "body/waist");
    let selected_clip = match node.properties.get("persona_clip") {
        None => None,
        Some(IrValue::String(clip)) if !clip.is_empty() => {
            let looping = match node.properties.get("persona_clip_loop") {
                None => true,
                Some(IrValue::Bool(looping)) => *looping,
                _ => return Err("persona_clip_loop must be a boolean".into()),
            };
            Some((clip.as_str(), looping))
        }
        _ => return Err("persona_clip must name a nonempty source animation".into()),
    };
    let first_sample = take.as_ref().map(|take| &take.take.samples[0]);
    let use_close_up = match node.properties.get("persona_tissue_quality") {
        None => true,
        Some(IrValue::String(value)) if value == "auto" => true,
        Some(IrValue::String(value)) if value == "spring" => false,
        _ => return Err("persona_tissue_quality must be auto or spring".into()),
    };
    let mut staged = glb::stage_with_quality(
        bytes,
        &mut controls,
        &mut applied,
        waist,
        selected_clip,
        first_sample,
        authored_groom.is_some(),
        use_close_up,
        body_controls,
    )?;
    if let Some(unused) = controls.keys().find(|name| !applied.contains(*name)) {
        return Err(format!("source GLB cannot drive control '{unused}'"));
    }
    if let Some(unused) = first_sample.and_then(|sample| {
        sample.keys().find(|name| {
            !matches!(name.as_str(), "body/height" | "body/waist")
                && !staged.take_morphs.contains(*name)
        })
    }) {
        return Err(format!("source GLB cannot drive take control '{unused}'"));
    }
    let groom = authored_groom
        .zip(staged.scalp)
        .map(|(groom, scalp)| {
            let eye_edges: Vec<_> = staged
                .eye_edge_draws
                .iter()
                .map(|&draw| &staged.draws[draw].item)
                .collect();
            groom::PortableGroom::new(groom, scalp, &staged.draws[scalp.draw].item, &eye_edges)
        })
        .transpose()?;
    if let Some(groom) = &groom
        && scalp_underlay::enabled()
    {
        let scalp = groom.scalp();
        match groom.paint_scalp_underlay(&mut staged.draws[scalp.draw]) {
            Some(report) => eprintln!(
                "persona scalp underlay: {} texels from {} covered head vertices, rgb {:?}",
                report.texels_painted, report.vertices_covered, report.rgb_srgb
            ),
            None => eprintln!("persona scalp underlay: head has no albedo map, skipped"),
        }
    }
    let tissue_bounds = staged
        .playback
        .as_ref()
        .filter(|playback| playback.close_up_work() > 0)
        .and_then(|_| tissue_bounds(&staged.draws));
    Ok(PersonaInstance {
        revision,
        controls,
        source_skins: staged.source_skins,
        source_clips: staged.source_clips,
        body_controls: body_controls.cloned(),
        body_control_summary: staged.body_control_summary.map(
            |(moved_vertices, max_displacement_m)| PersonaBodyControlSummary {
                moved_vertices,
                max_displacement_m,
            },
        ),
        body_control_rest_positions: staged.body_control_rest_positions,
        lod_tier: initial_lod_tier,
        contact_correction: None,
        contact_correction_cloth_applied: 0,
        contact_correction_cloth_skipped: 0,
        draws: staged.draws,
        draw_sources: staged.draw_sources,
        cloth_draws: staged.cloth_draws,
        playback: staged.playback,
        groom,
        take,
        height,
        waist,
        tissue_bounds,
        cloth_playback: None,
    })
}

fn tissue_bounds(draws: &[PersonaDraw]) -> Option<(Vec3, f32)> {
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    for vertex in draws.iter().flat_map(|draw| &draw.item.vertices) {
        let position = Vec3::from_array(vertex.position);
        if !position.is_finite() {
            return None;
        }
        minimum = minimum.min(position);
        maximum = maximum.max(position);
    }
    let center = (minimum + maximum) * 0.5;
    let radius = (maximum - minimum).length() * 0.5;
    // Include headroom for ordinary rig and body-control motion of the staged mesh.
    (center.is_finite() && radius.is_finite() && radius > 0.0).then_some((center, radius * 1.2))
}

fn load_take(scene_path: &Path, node: &IrNode) -> Result<Option<PortableTake>, String> {
    let Some(reference) = node.properties.get("persona_take") else {
        if node.properties.contains_key("persona_take_sha256")
            || node.properties.contains_key("persona_take_loop")
        {
            return Err("A take digest or loop flag requires persona_take.".into());
        }
        return Ok(None);
    };
    let IrValue::String(path) = reference else {
        return Err("persona_take must be a scene-relative path.".into());
    };
    let Some(IrValue::String(digest)) = node.properties.get("persona_take_sha256") else {
        return Err("persona_take_sha256 must pin the selected take.".into());
    };
    let looping = match node.properties.get("persona_take_loop") {
        None => false,
        Some(IrValue::Bool(looping)) => *looping,
        _ => return Err("persona_take_loop must be a boolean.".into()),
    };
    let (take, _) = ControlTake::resolve_scene_reference(scene_path, path, digest)?;
    Ok(Some(PortableTake {
        path: path.clone(),
        take,
        looping,
    }))
}

fn body_control(
    controls: &mut BTreeMap<String, f32>,
    applied: &mut BTreeSet<String>,
    key: &str,
) -> f32 {
    controls.get_mut(key).map_or(0.0, |value| {
        *value = value.clamp(-1.0, 1.0);
        applied.insert(key.into());
        *value
    })
}

fn placement(node: &IrNode, height: f32) -> ActorPlacement {
    let vector = |property, default| match node.properties.get(property) {
        Some(IrValue::Vec3(values)) => Vec3::from_array(*values),
        _ => default,
    };
    let rotation = match node.properties.get("rotation") {
        Some(IrValue::Quat(values)) => {
            let quaternion = Quat::from_array(*values);
            if quaternion.is_finite() && quaternion.length_squared() > 1e-8 {
                quaternion.normalize()
            } else {
                Quat::IDENTITY
            }
        }
        Some(IrValue::Vec3([x, y, z])) => Quat::from_euler(EulerRot::XYZ, *x, *y, *z),
        _ => Quat::IDENTITY,
    };
    let vertical = 1.0 + height * 0.25;
    let scale = vector("scale", Vec3::ONE);
    ActorPlacement {
        origin: vector("position", Vec3::ZERO)
            + rotation * (scale * Vec3::Y * ((vertical - 1.0) * 0.5)),
        rotation,
        scale: scale * Vec3::new(1.0, vertical, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::{borrow::Cow, fs};
    use super_persona::{CharacterSourceOrigin, CharacterSourceProvenance};

    pub(super) fn triangle_source() -> Vec<u8> {
        let positions = [-0.4_f32, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0, 0.0];
        let deltas = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0];
        let json = br#"{
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"extras":{"targetNames":["Gaze right"]},"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}]}],
            "buffers":[{"byteLength":72}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.4,0,0],"max":[0.4,1,0]},
                {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0.5,0,0]}
            ]
        }"#;
        gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Borrowed(json),
            bin: Some(Cow::Owned(
                positions
                    .into_iter()
                    .chain(deltas)
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )),
        }
        .to_vec()
        .unwrap()
    }

    pub(super) fn animated_triangle() -> Vec<u8> {
        let bytes = triangle_source();
        let source = gltf::binary::Glb::from_slice(&bytes).unwrap();
        let mut json: serde_json::Value = serde_json::from_slice(&source.json).unwrap();
        json["nodes"][0]["skin"] = 0.into();
        json["nodes"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"name": "Joint"}));
        json["scenes"][0]["nodes"] = serde_json::json!([0, 1]);
        json["skins"] = serde_json::json!([{"joints": [1]}]);
        let attributes = &mut json["meshes"][0]["primitives"][0]["attributes"];
        attributes["JOINTS_0"] = 2.into();
        attributes["WEIGHTS_0"] = 3.into();
        let mut bin = source.bin.unwrap().into_owned();
        bin.extend([0; 12]);
        for values in [[1.0_f32, 0.0, 0.0, 0.0]; 3] {
            bin.extend(values.into_iter().flat_map(f32::to_le_bytes));
        }
        bin.extend(
            [0.0_f32, 1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        json["buffers"][0]["byteLength"] = bin.len().into();
        for (offset, length) in [(72, 12), (84, 48), (132, 8), (140, 24)] {
            json["bufferViews"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!({
                    "buffer": 0, "byteOffset": offset, "byteLength": length
                }));
        }
        json["accessors"].as_array_mut().unwrap().extend([
            serde_json::json!({"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"}),
            serde_json::json!({"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"}),
            serde_json::json!({"bufferView": 4, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]}),
            serde_json::json!({"bufferView": 5, "componentType": 5126, "count": 2, "type": "VEC3"}),
        ]);
        json["animations"] = serde_json::json!([{
            "name": "Slide",
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}],
            "samplers": [{"input": 4, "output": 5, "interpolation": "LINEAR"}]
        }]);
        gltf::binary::Glb {
            header: source.header,
            json: Cow::Owned(serde_json::to_vec(&json).unwrap()),
            bin: Some(Cow::Owned(bin)),
        }
        .to_vec()
        .unwrap()
    }

    /// Triangle GLB whose only primitive is the authored `head_lod0_mesh`
    /// scalp expected by the groom path.
    fn groom_head_triangle() -> Vec<u8> {
        let bytes = triangle_source();
        let source = gltf::binary::Glb::from_slice(&bytes).unwrap();
        let mut json: serde_json::Value = serde_json::from_slice(&source.json).unwrap();
        json["meshes"][0]["primitives"][0]["extras"] =
            serde_json::json!({"sourceMeshName": "head_lod0_mesh"});
        gltf::binary::Glb {
            header: source.header,
            json: Cow::Owned(serde_json::to_vec(&json).unwrap()),
            bin: source.bin,
        }
        .to_vec()
        .unwrap()
    }

    /// Minimal valid PGBIND01/PGDRAW01 pair with `count` roots and curves over
    /// the triangle (2-point curves, all sharing the same triangle corners).
    fn groom_packets(glb: &[u8], count: usize) -> (Vec<u8>, Vec<u8>) {
        let digest = Sha256::digest(glb);
        let mut binding = b"PGBIND01".to_vec();
        binding.extend_from_slice(&digest);
        binding.extend_from_slice(&3_u32.to_le_bytes());
        binding.extend_from_slice(&(count as u32).to_le_bytes());
        for _ in 0..count {
            for value in [0_u32, 1, 2] {
                binding.extend_from_slice(&value.to_le_bytes());
            }
            for value in [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0] {
                binding.extend_from_slice(&value.to_le_bytes());
            }
        }
        let mut curves = b"PGDRAW01".to_vec();
        curves.extend_from_slice(&digest);
        curves.extend_from_slice(&(count as u32).to_le_bytes());
        curves.extend_from_slice(&3_u32.to_le_bytes());
        for source in 0..count {
            curves.extend_from_slice(&(source as u32).to_le_bytes());
            curves.extend_from_slice(&2_u32.to_le_bytes());
            for value in [0_u32, 1, 2] {
                curves.extend_from_slice(&value.to_le_bytes());
            }
            for value in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
                curves.extend_from_slice(&value.to_le_bytes());
            }
            for value in [0.2_f32, 0.3, 0.4] {
                curves.extend_from_slice(&value.to_le_bytes());
            }
            for value in [0.0_f32, 0.0, 0.0, 0.00003, 0.0, 0.0, 0.08, 0.00002] {
                curves.extend_from_slice(&value.to_le_bytes());
            }
        }
        (binding, curves)
    }

    #[test]
    fn portable_persona_clip_skins_the_committed_morph_and_keeps_rest_opt_in() {
        let bytes = animated_triangle();
        let controls = || BTreeMap::from([("face/gaze_right".into(), 0.4)]);
        let rest = glb::stage(
            &bytes,
            &mut controls(),
            &mut BTreeSet::new(),
            0.0,
            None,
            None,
            false,
        )
        .unwrap();
        assert!(rest.playback.is_none());
        assert_eq!(rest.draws[0].item.vertices[2].position[0], 0.2);
        let posed = glb::stage(
            &bytes,
            &mut controls(),
            &mut BTreeSet::new(),
            0.0,
            Some(("Slide", false)),
            None,
            false,
        )
        .unwrap();
        let playback = posed.playback.as_ref().unwrap();
        let mut item = posed.draws[0].item.clone();
        playback.deform(0, playback.sample(0.5).as_ref(), None, 0.0, &mut item);
        assert!((item.vertices[2].position[0] - 0.45).abs() < 1e-6);
        assert!((item.vertices[0].position[0] - (-0.15)).abs() < 1e-6);
        playback.deform(0, playback.sample(1.5).as_ref(), None, 0.0, &mut item);
        assert!((item.vertices[2].position[0] - 0.7).abs() < 1e-6);
        let looping = glb::stage(
            &bytes,
            &mut controls(),
            &mut BTreeSet::new(),
            0.0,
            Some(("Slide", true)),
            None,
            false,
        )
        .unwrap();
        let playback = looping.playback.as_ref().unwrap();
        playback.deform(0, playback.sample(1.5).as_ref(), None, 0.0, &mut item);
        assert!((item.vertices[2].position[0] - 0.45).abs() < 1e-6);
        assert!(
            glb::stage(
                &bytes,
                &mut controls(),
                &mut BTreeSet::new(),
                0.0,
                Some(("Missing", true)),
                None,
                false,
            )
            .unwrap_err()
            .contains("no clip named")
        );
    }

    fn secondary_motion_scenes(root: &Path) -> (NodeId, IrScene, IrScene) {
        use foreplay_persona::secondary_motion::SecondaryMotionProfile;
        use foreplay_polyamour::persona_bridge::attach_secondary_motion;

        let id = NodeId::new(1, 1).unwrap();
        let mut actor = crate::runtime::create_ir_node(id, "Actor", "MeshInstance3D");
        actor
            .properties
            .insert("persona_document_revision".into(), IrValue::I64(0));
        actor
            .properties
            .insert("persona_clip".into(), IrValue::String("Slide".into()));
        actor
            .properties
            .insert("persona_clip_loop".into(), IrValue::Bool(false));
        let profile: SecondaryMotionProfile = serde_json::from_value(serde_json::json!({
            "version": 1, "regions": [{
                "id": "breast_left",
                "anchor_node": 1,
                "anchor_offset_m": [0.15, 0.0, 0.05],
                "frequency_hz": [4.0, 5.0, 6.0],
                "damping_ratio": [0.35, 0.5, 0.5],
                "max_offset_m": 0.06,
                "targets": [{"node": 0, "primitive": 0, "weights": [
                    {"vertex": 0, "weight": 0.5}, {"vertex": 2, "weight": 1.0}
                ]}]
            }]
        }))
        .unwrap();
        let source = animated_triangle();
        let profiled = attach_secondary_motion(&source, &profile).unwrap();
        let build_scene = |name: &str, bytes: &[u8]| {
            let source_path = root.join(format!("{name}.glb"));
            let document = format!("{name}.persona.json");
            fs::write(&source_path, bytes).unwrap();
            CharacterDocument::create(
                &root.join(&document),
                &source_path,
                CharacterSourceProvenance {
                    origin: CharacterSourceOrigin::Local,
                    label: "synthetic fixture".into(),
                },
            )
            .unwrap();
            let mut actor = actor.clone();
            actor
                .properties
                .insert("persona_document".into(), IrValue::String(document));
            let mut scene = IrScene::new("Secondary motion");
            scene.nodes.insert(id, actor);
            scene
        };
        (
            id,
            build_scene("base", &source),
            build_scene("tissue", &profiled),
        )
    }

    fn secondary_motion_fixture_dir() -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "persona-motion-{}-{}-{}",
            std::process::id(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        fs::create_dir(&root).unwrap();
        root
    }

    #[test]
    fn camera_budget_drives_portable_handoff_without_changing_first_spring_frame() {
        use foreplay_persona::secondary_motion::SecondaryMotionProfile;
        use foreplay_polyamour::persona_bridge::attach_secondary_motion;

        let id = NodeId::new(1, 1).unwrap();
        let mut actor = crate::runtime::create_ir_node(id, "Actor", "MeshInstance3D");
        actor
            .properties
            .insert("persona_clip".into(), IrValue::String("Slide".into()));
        actor
            .properties
            .insert("persona_clip_loop".into(), IrValue::Bool(false));
        let profile: SecondaryMotionProfile = serde_json::from_value(serde_json::json!({
            "version": 2, "regions": [{
                "id":"breast_left", "anchor_node":1, "anchor_offset_m":[0.1,0.0,0.05],
                "frequency_hz":[4.0,5.0,6.0], "damping_ratio":[0.35,0.5,0.5], "max_offset_m":0.06,
                "targets":[{"node":0,"primitive":0,"weights":[{"vertex":0,"weight":0.5},{"vertex":2,"weight":1.0}]}],
                "close_up": {
                    "rest_points_m":[[0,0,0],[0.1,0,0],[0,0.1,0],[0,0,0.1]],
                    "tetrahedra":[[0,1,2,3]], "pinned_points":[0,1,2],
                    "surfaces":[{"node":0,"primitive":0,"bindings":[{"vertex":2,"cage":{"tetrahedron":0,"weights":[0.0,0.0,0.0,1.0]}}]}]
                }
            }]
        })).unwrap();
        let glb = attach_secondary_motion(&animated_triangle(), &profile).unwrap();
        let make_runtime = |spring| {
            let mut node = actor.clone();
            if spring {
                node.properties.insert(
                    "persona_tissue_quality".into(),
                    IrValue::String("spring".into()),
                );
            }
            let instance =
                stage_instance(&node, 0, BTreeMap::new(), &glb, None, None, None).unwrap();
            let mut scene = IrScene::new("Camera tissue budget");
            scene.nodes.insert(id, node);
            let mut runtime = crate::runtime::PlayerRuntime::new(scene);
            runtime.set_portable_personas(PortablePersonaScene {
                instances: BTreeMap::from([(id, instance)]),
                ..Default::default()
            });
            runtime
        };
        let mut camera_runtime = make_runtime(false);
        let mut spring_runtime = make_runtime(true);
        let status = |runtime: &crate::runtime::PlayerRuntime| {
            runtime.portable_personas().instances()[&id]
                .tissue_quality()
                .unwrap()
        };
        let draw = |runtime: &crate::runtime::PlayerRuntime, elapsed: f64| {
            let node = &runtime.scene_tree.active_scene.nodes[&id];
            runtime
                .portable_personas()
                .draws(node, elapsed)
                .unwrap()
                .next()
                .unwrap()
                .item
                .vertices
                .into_iter()
                .map(|vertex| vertex.position)
                .collect::<Vec<_>>()
        };
        assert_eq!(status(&camera_runtime).close_up_weight, 1.0);
        assert_eq!(status(&spring_runtime).close_up_work_units, 0);
        let camera = PerspectiveCamera3D::new(Vec3::Z * 3.0, 60.0, 1.0);
        camera_runtime.set_persona_tissue_view(camera, 720, true);
        spring_runtime.set_persona_tissue_view(camera, 720, true);
        let dt = 1.0 / 120.0;
        camera_runtime.step_frame(dt);
        spring_runtime.step_frame(dt);
        let first = status(&camera_runtime);
        assert!(first.simulating_close_up);
        assert_eq!(first.close_up_weight, 0.0);
        assert_eq!(
            draw(&camera_runtime, f64::from(dt)),
            draw(&spring_runtime, f64::from(dt))
        );
        camera_runtime.run_headless_ticks(16, dt);
        spring_runtime.run_headless_ticks(16, dt);
        assert_eq!(status(&camera_runtime).close_up_weight, 1.0);
        assert!(!status(&spring_runtime).simulating_close_up);
        assert_ne!(
            draw(&camera_runtime, f64::from(dt) * 17.0),
            draw(&spring_runtime, f64::from(dt) * 17.0)
        );
        camera_runtime
            .set_persona_tissue_budget(PersonaTissueBudget {
                max_work_units: 0,
                ..Default::default()
            })
            .unwrap();
        camera_runtime.step_frame(dt);
        let retired = status(&camera_runtime);
        assert!(!retired.simulating_close_up);
        assert!(retired.close_up_weight > 0.0 && retired.close_up_weight < 1.0);

        camera_runtime
            .set_persona_tissue_budget(PersonaTissueBudget::default())
            .unwrap();
        camera_runtime.step_frame(dt);
        let reselected = status(&camera_runtime);
        assert!(!reselected.simulating_close_up);
        assert!(reselected.close_up_weight < retired.close_up_weight);
        camera_runtime.run_headless_ticks(7, dt);
        spring_runtime.run_headless_ticks(9, dt);
        let fresh = status(&camera_runtime);
        assert!(fresh.simulating_close_up);
        assert_eq!(fresh.close_up_weight, 0.0);
        let elapsed_reselect = f64::from(dt) * 26.0;
        assert_eq!(
            draw(&camera_runtime, elapsed_reselect),
            draw(&spring_runtime, elapsed_reselect)
        );

        camera_runtime.set_persona_tissue_view(
            PerspectiveCamera3D::new(Vec3::new(10.0, 0.0, 3.0), 60.0, 1.0),
            720,
            true,
        );
        camera_runtime.step_frame(dt);
        assert_eq!(status(&camera_runtime).close_up_weight, 0.0);

        let camera_id = NodeId::new(2, 1).unwrap();
        let mut view_node = crate::runtime::create_ir_node(camera_id, "Camera", "Camera3D");
        view_node
            .properties
            .insert("position".into(), IrValue::Vec3([0.0, 0.0, 1.5]));
        camera_runtime
            .scene_tree
            .active_scene
            .nodes
            .insert(camera_id, view_node);
        camera_runtime
            .set_persona_tissue_budget(PersonaTissueBudget::default())
            .unwrap();
        let elapsed = f64::from(dt) * 27.0;
        let before_render = draw(&camera_runtime, elapsed);
        camera_runtime
            .render_offscreen_unified_hdr(160, 160)
            .unwrap();
        assert_eq!(draw(&camera_runtime, elapsed), before_render);
        camera_runtime.step_frame(dt);
        let admitted_from_render = status(&camera_runtime);
        assert!(admitted_from_render.simulating_close_up);
        assert_eq!(admitted_from_render.close_up_weight, 0.0);

        camera_runtime.run_headless_ticks(16, dt);
        assert_eq!(status(&camera_runtime).close_up_weight, 1.0);
        camera_runtime
            .scene_tree
            .active_scene
            .nodes
            .get_mut(&id)
            .unwrap()
            .properties
            .insert("position".into(), IrValue::Vec3([0.4, 0.0, 0.0]));
        camera_runtime.step_frame(dt);
        assert_eq!(status(&camera_runtime).close_up_weight, 0.0);
    }

    #[test]
    fn secondary_motion_from_polyamour_runs_on_pinned_persona_player_ticks() {
        let root = secondary_motion_fixture_dir();
        let scene_path = root.join("Cast.fscn");
        let (id, base, tissue) = secondary_motion_scenes(&root);
        let positions_at = |scene: &IrScene, hz: u32, ticks: u32, looping: bool| {
            let mut scene = scene.clone();
            scene
                .nodes
                .get_mut(&id)
                .unwrap()
                .properties
                .insert("persona_clip_loop".into(), IrValue::Bool(looping));
            let staged = PortablePersonaScene::load(&scene_path, &scene).unwrap();
            let mut runtime = crate::runtime::PlayerRuntime::new(scene.clone());
            runtime.set_portable_personas(staged);
            let dt = 1.0 / hz as f32;
            runtime.run_headless_ticks(ticks, dt);
            let draw = || {
                runtime
                    .portable_personas()
                    .draws(&scene.nodes[&id], f64::from(dt) * f64::from(ticks))
                    .unwrap()
                    .next()
                    .unwrap()
                    .item
                    .vertices
                    .iter()
                    .map(|vertex| Vec3::from_array(vertex.position))
                    .collect::<Vec<_>>()
            };
            let first = draw();
            assert_eq!(first, draw(), "drawing must not advance the simulation");
            first
        };

        assert_eq!(
            positions_at(&base, 60, 0, false),
            positions_at(&tissue, 60, 0, false)
        );
        let neutral = positions_at(&base, 60, 2, false);
        let animated = positions_at(&tissue, 60, 2, false);
        let displacement = animated[2] - neutral[2];
        assert!(displacement.x < -0.005 && displacement.length() <= 0.06 + 1e-6);
        assert_eq!(animated[1], neutral[1]);
        assert!(((animated[0] - neutral[0]) - 0.5 * displacement).length() < 1e-6);
        let node = &tissue.nodes[&id];
        let source = root.join("tissue.glb");
        let mut imported = node.clone();
        imported.properties.remove("persona_document");
        imported.properties.remove("persona_document_revision");
        let mut moving = crate::runtime::PlayerRuntime::new(tissue.clone());
        moving.set_portable_personas(PortablePersonaScene::load(&scene_path, &tissue).unwrap());
        let dt = 1.0 / 60.0;
        moving.run_headless_ticks(2, dt);
        let moved_position = IrValue::Vec3([-0.025, 0.0, 0.0]);
        moving
            .scene_tree
            .active_scene
            .nodes
            .get_mut(&id)
            .unwrap()
            .properties
            .insert("position".into(), moved_position.clone());
        moving.step_frame(dt);
        let moved_node = &moving.scene_tree.active_scene.nodes[&id];
        let moved = moving
            .portable_personas()
            .draws(moved_node, f64::from(dt) * 3.0)
            .unwrap()
            .next()
            .unwrap()
            .item;
        assert!((moved.vertices[2].position[0] - positions_at(&tissue, 60, 3, false)[2].x) > 0.005);
        for (path, node) in [(Some(scene_path.as_path()), node), (None, &imported)] {
            let mut preview = PersonaClipPreview::open(path, &source, node).unwrap();
            preview.advance(dt);
            preview.advance(dt);
            let frame = preview.frame(node).unwrap();
            let sampled = frame.meshes[0]
                .0
                .vertices
                .iter()
                .map(|vertex| Vec3::from_array(vertex.position))
                .collect::<Vec<_>>();
            assert_eq!(sampled, animated);
            let mut node = node.clone();
            node.properties
                .insert("position".into(), moved_position.clone());
            preview.advance_for(&node, dt);
            let frame = preview.frame(&node).unwrap();
            let mesh = &frame.meshes[0].0;
            assert_eq!(mesh.vertices[2].position, moved.vertices[2].position);
            assert_eq!(mesh.model_matrix, moved.model_matrix);
        }
        for hz in [30, 120] {
            let sampled = positions_at(&tissue, hz, hz / 30, false);
            assert!(sampled[2].distance(animated[2]) < 1e-6);
        }
        assert_eq!(
            positions_at(&base, 60, 60, true),
            positions_at(&tissue, 60, 60, true)
        );
        let settled = positions_at(&tissue, 60, 180, false);
        assert!(settled[2].distance(positions_at(&base, 60, 180, false)[2]) < 1e-6);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn secondary_motion_responds_to_actor_placement_without_a_clip() {
        use foreplay_physics::rapier_backend::{BodyType, RigidBodyConfig3D};

        let root = secondary_motion_fixture_dir();
        let scene_path = root.join("Cast.fscn");
        let (id, mut base, mut tissue) = secondary_motion_scenes(&root);
        for scene in [&mut base, &mut tissue] {
            let actor = scene.nodes.get_mut(&id).unwrap();
            actor.properties.remove("persona_clip");
            actor
                .properties
                .insert("scale".into(), IrValue::Vec3([1.7, 1.4, 0.9]));
            actor.properties.insert(
                "rotation".into(),
                IrValue::Quat(Quat::from_rotation_y(0.6).to_array()),
            );
        }
        let make_player = |scene: &IrScene| {
            let staged = PortablePersonaScene::load(&scene_path, scene).unwrap();
            let mut runtime = crate::runtime::PlayerRuntime::new(scene.clone());
            runtime.set_portable_personas(staged);
            runtime
        };
        let draw = |runtime: &crate::runtime::PlayerRuntime| {
            runtime
                .portable_personas()
                .draws(&runtime.scene_tree.active_scene.nodes[&id], 0.0)
                .unwrap()
                .next()
                .unwrap()
                .item
        };
        let vertex_delta =
            |actual: &HardwareDrawItem3D, neutral: &HardwareDrawItem3D, vertex: usize| {
                let a = Vec3::from_array(actual.vertices[vertex].position);
                let b = Vec3::from_array(neutral.vertices[vertex].position);
                actual.model_matrix.transform_vector3(a - b)
            };
        let trace = |hz: u32, turn: bool| {
            let mut base = make_player(&base);
            let mut tissue = make_player(&tissue);
            let dt = 1.0 / hz as f32;
            assert!(
                tissue.portable_personas().instances()[&id]
                    .selected_clip()
                    .is_none()
            );
            let mut samples = Vec::new();
            for tick in 1..=hz * 2 {
                let phase = (tick as f32 / hz as f32).min(0.2);
                for runtime in [&mut base, &mut tissue] {
                    let actor = runtime.scene_tree.active_scene.nodes.get_mut(&id).unwrap();
                    if turn {
                        actor.properties.insert(
                            "rotation".into(),
                            IrValue::Quat(Quat::from_rotation_y(0.6 + 3.0 * phase).to_array()),
                        );
                    } else {
                        actor
                            .properties
                            .insert("position".into(), IrValue::Vec3([phase * 0.6, 0.0, 0.0]));
                    }
                    runtime.step_frame(dt);
                }
                if tick % (hz / 30) == 0 {
                    let (actual, neutral) = (draw(&tissue), draw(&base));
                    assert_eq!(actual.model_matrix, neutral.model_matrix);
                    assert_eq!(actual.indices, neutral.indices);
                    assert_eq!(actual.vertices[1].position, neutral.vertices[1].position);
                    let displacement = vertex_delta(&actual, &neutral, 2);
                    assert!(vertex_delta(&actual, &neutral, 0).distance(displacement * 0.5) < 1e-6);
                    samples.push(displacement);
                }
            }
            for runtime in [&mut base, &mut tissue] {
                runtime
                    .scene_tree
                    .active_scene
                    .nodes
                    .get_mut(&id)
                    .unwrap()
                    .properties
                    .insert("position".into(), IrValue::Vec3([20.0, 0.0, 0.0]));
                runtime.step_frame(dt);
            }
            assert_eq!(vertex_delta(&draw(&tissue), &draw(&base), 2), Vec3::ZERO);
            samples
        };
        let translation = trace(30, false);
        let turn = trace(30, true);
        assert!(translation[0].x < -0.005);
        assert!(translation.iter().skip(6).any(|delta| delta.x > 0.003));
        assert!(turn[0].length() > 0.001);
        for samples in [&translation, &turn] {
            assert!(samples.last().unwrap().length() < 1e-6);
        }
        for hz in [60, 120] {
            for ((translated, turned), (expected_translation, expected_turn)) in trace(hz, false)
                .iter()
                .zip(trace(hz, true).iter())
                .zip(translation.iter().zip(&turn))
            {
                assert!(translated.distance(*expected_translation) < 1e-6);
                assert!(turned.distance(*expected_turn) < 1e-5);
            }
        }
        let mut physical_base = make_player(&base);
        let mut physical_tissue = make_player(&tissue);
        for runtime in [&mut physical_base, &mut physical_tissue] {
            runtime.physics_space.add_rigid_body(
                id,
                &RigidBodyConfig3D {
                    body_type: BodyType::KinematicVelocityBased,
                    linear_velocity: Vec3::X * 0.6,
                    ..Default::default()
                },
            );
            runtime.step_frame(1.0 / 60.0);
            assert!(runtime.physics_space.get_body_position(id).unwrap().x > 0.0);
        }
        assert!(
            vertex_delta(&draw(&physical_tissue), &draw(&physical_base), 2).x < -0.005,
            "the same Player tick must use the placement produced by physics",
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn portable_persona_relocates_a_pinned_revision_and_draws_committed_geometry() {
        let root = std::env::temp_dir().join(format!(
            "player-persona-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let draft = root.join("draft");
        fs::create_dir_all(draft.join("Characters")).unwrap();
        let document_path = draft.join("Characters/Hero.persona.json");
        let glb_path = draft.join("Characters/Hero.glb");
        let bytes = triangle_source();
        fs::write(&glb_path, &bytes).unwrap();
        CharacterDocument::create(
            &document_path,
            &glb_path,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Local,
                label: "fixture".into(),
            },
        )
        .unwrap();
        CharacterDocument::publish_controls(
            &document_path,
            0,
            BTreeMap::from([("face/gaze_right".into(), 0.4)]),
        )
        .unwrap();
        CharacterDocument::publish_controls(
            &document_path,
            1,
            BTreeMap::from([("face/gaze_right".into(), 0.8)]),
        )
        .unwrap();

        let id = NodeId::new(1, 1).unwrap();
        let mut actor = crate::runtime::create_ir_node(id, "Actor", "MeshInstance3D");
        actor
            .properties
            .insert("position".into(), IrValue::Vec3([0.0, 0.5, 0.0]));
        actor.properties.insert(
            "persona_document".into(),
            IrValue::String("Characters/Hero.persona.json".into()),
        );
        actor
            .properties
            .insert("persona_document_revision".into(), IrValue::I64(1));
        actor.properties.insert(
            "persona_live_controls".into(),
            IrValue::Map(BTreeMap::from([("body/height".into(), IrValue::F64(1.0))])),
        );
        let mut scene = IrScene::new("Playable portable character");
        scene.nodes.insert(id, actor);
        fs::write(draft.join("Cast.fscn"), scene.to_fscn_string()).unwrap();
        let installed = root.join("installed");
        fs::rename(&draft, &installed).unwrap();
        let path = installed.join("Cast.fscn");
        let read = IrScene::from_fscn_str(&fs::read_to_string(&path).unwrap()).unwrap();
        let staged = PortablePersonaScene::load(&path, &read).unwrap();
        let instance = &staged.instances()[&id];
        assert_eq!(instance.revision, 1);
        assert_eq!(instance.controls["face/gaze_right"], 0.4);
        let draw = staged.draws(&read.nodes[&id], 0.0).unwrap().next().unwrap();
        assert_eq!(draw.item.vertices.len(), 3);
        assert_eq!(draw.item.vertices[2].position, [0.2, 0.5, 0.0]);
        assert_eq!(
            draw.item
                .model_matrix
                .transform_point3(Vec3::new(0.2, 0.5, 0.0))
                .y,
            1.25
        );
        assert_eq!(
            fs::read(installed.join("Characters/Hero.glb")).unwrap(),
            bytes
        );

        let mut missing_revision = read.clone();
        missing_revision
            .nodes
            .get_mut(&id)
            .unwrap()
            .properties
            .insert("persona_document_revision".into(), IrValue::I64(42));
        assert!(
            PortablePersonaScene::load(&path, &missing_revision)
                .unwrap_err()
                .contains("current revision is 2")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn portable_persona_lod_tiers_select_by_distance_and_preserve_loaded_state() {
        let root = std::env::temp_dir().join(format!(
            "player-persona-lod-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let draft = root.join("draft");
        fs::create_dir_all(draft.join("Characters")).unwrap();
        let document_path = draft.join("Characters/Hero.persona.json");
        let glb_path = draft.join("Characters/Hero.glb");
        fs::write(&glb_path, animated_triangle()).unwrap();
        CharacterDocument::create(
            &document_path,
            &glb_path,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Local,
                label: "lod fixture".into(),
            },
        )
        .unwrap();

        let id = NodeId::new(1, 1).unwrap();
        let mut actor = crate::runtime::create_ir_node(id, "Actor", "MeshInstance3D");
        actor.properties.insert(
            "persona_document".into(),
            IrValue::String("Characters/Hero.persona.json".into()),
        );
        actor
            .properties
            .insert("persona_document_revision".into(), IrValue::I64(0));
        actor.properties.insert(
            "persona_live_controls".into(),
            IrValue::Map(BTreeMap::from([("body/height".into(), IrValue::F64(1.0))])),
        );
        let mut scene = IrScene::new("Portable LOD tier fixture");
        scene.nodes.insert(id, actor);
        fs::write(draft.join("Cast.fscn"), scene.to_fscn_string()).unwrap();
        let path = draft.join("Cast.fscn");
        let mut read = IrScene::from_fscn_str(&fs::read_to_string(&path).unwrap()).unwrap();

        let staged = PortablePersonaScene::load(&path, &read).unwrap();
        let source = staged.instances()[&id].draw_sources[0];
        let vertex_count = staged.instances()[&id].draws[0].item.vertices.len();

        // Add a small valid FPCLOTH1 sidecar so cloth-playback state is part of
        // the state-preservation check across LOD tiers.
        let mut cloth = Vec::new();
        cloth.extend_from_slice(b"FPCLOTH1");
        cloth.extend_from_slice(&2_u32.to_le_bytes());
        cloth.extend_from_slice(&(vertex_count as u32).to_le_bytes());
        cloth.extend_from_slice(&0_u32.to_le_bytes());
        cloth.extend_from_slice(&(source.0 as u32).to_le_bytes());
        cloth.extend_from_slice(&(source.1 as u32).to_le_bytes());
        cloth.extend_from_slice(&24.0_f32.to_le_bytes());
        for frame in 0..2 {
            for vertex in 0..vertex_count {
                for channel in 0..3 {
                    let value = 0.01 * (frame as f32 + 1.0) + 0.0001 * (vertex as f32 + channel as f32);
                    cloth.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        fs::write(draft.join("Characters/Hero.cloth"), cloth).unwrap();
        read.nodes
            .get_mut(&id)
            .unwrap()
            .properties
            .insert(
                "persona_cloth_playback".into(),
                IrValue::String("Characters/Hero.cloth".into()),
            );
        let mut staged = PortablePersonaScene::load(&path, &read).unwrap();
        let instance = &staged.instances()[&id];
        assert!(instance.cloth_playback.is_some());
        assert!(instance.source_skins > 0);
        assert!(instance.source_clips > 0);
        assert_eq!(instance.lod_tier, PersonaLodTier::HeroLod0);

        let snapshot = |instance: &PersonaInstance| {
            (
                instance.revision,
                instance.controls.clone(),
                instance.source_skins,
                instance.source_clips,
                instance.body_controls.clone(),
                instance.body_control_summary,
                instance.body_control_rest_positions.clone(),
                instance.authored_groom_counts(),
                instance.authored_groom_rendered_curves(),
                instance
                    .cloth_playback
                    .as_ref()
                    .map(|cloth| (cloth.frame_count(), cloth.vertex_count, cloth.draw_index)),
                instance.draw_sources.clone(),
            )
        };
        let before = snapshot(&staged.instances()[&id]);

        let origin = placement(&read.nodes[&id], staged.instances()[&id].height).origin;
        let mut geometry = Vec::new();
        for (distance, expected) in [
            (0.0_f32, PersonaLodTier::HeroLod0),
            (5.999, PersonaLodTier::HeroLod0),
            (6.0, PersonaLodTier::NearLod1),
            (17.999, PersonaLodTier::NearLod1),
            (18.0, PersonaLodTier::CrowdLod2),
            (44.999, PersonaLodTier::CrowdLod2),
            (45.0, PersonaLodTier::ImpostorLod3),
        ] {
            let selected = staged.update_lod_tiers(&read, origin + Vec3::Z * distance);
            assert_eq!(selected[&id], expected, "distance {distance}");
            assert_eq!(staged.instances()[&id].lod_tier, expected);
            assert_eq!(staged.lod_tiers()[&id], expected);
            assert_eq!(
                snapshot(&staged.instances()[&id]),
                before,
                "state must be preserved across the tier change at {distance}m"
            );
            let positions: Vec<[f32; 3]> = staged
                .draws(&read.nodes[&id], 0.0)
                .unwrap()
                .next()
                .unwrap()
                .item
                .vertices
                .iter()
                .map(|vertex| vertex.position)
                .collect();
            geometry.push(positions);
        }
        // No alternate LOD draw set is authored: all tiers bind the same
        // geometry and cloth playback, so the transition introduces no pop.
        assert!(geometry.windows(2).all(|pair| pair[0] == pair[1]));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn portable_persona_lod_tiers_reduce_authored_groom_cost_and_restore_on_hero() {
        const CURVES: usize = 16;
        let root = std::env::temp_dir().join(format!(
            "player-persona-groom-lod-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let draft = root.join("draft");
        fs::create_dir_all(draft.join("Characters")).unwrap();
        let document_path = draft.join("Characters/Hero.persona.json");
        let glb_path = draft.join("Characters/Hero.glb");
        let glb = groom_head_triangle();
        fs::write(&glb_path, &glb).unwrap();

        let document = CharacterDocument::create(
            &document_path,
            &glb_path,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Local,
                label: "groom lod fixture".into(),
            },
        )
        .unwrap();
        let (binding, curves) = groom_packets(&glb, CURVES);
        let binding_path = draft.join("Characters/Hair.pgbind");
        let curves_path = draft.join("Characters/Hair.pgdraw");
        fs::write(&binding_path, &binding).unwrap();
        fs::write(&curves_path, &curves).unwrap();
        let receipt = document
            .validated_authored_groom(&document_path, &binding_path, &curves_path)
            .unwrap();
        let revised = document
            .with_revised_authored_groom(Some(receipt))
            .unwrap();
        assert_eq!(revised.revision(), 1);
        fs::write(
            &document_path,
            serde_json::to_vec_pretty(&revised).unwrap(),
        )
        .unwrap();

        let id = NodeId::new(1, 1).unwrap();
        let mut actor = crate::runtime::create_ir_node(id, "Actor", "MeshInstance3D");
        actor.properties.insert(
            "persona_document".into(),
            IrValue::String("Characters/Hero.persona.json".into()),
        );
        actor
            .properties
            .insert("persona_document_revision".into(), IrValue::I64(1));
        let mut scene = IrScene::new("Portable groom LOD fixture");
        scene.nodes.insert(id, actor);
        fs::write(draft.join("Cast.fscn"), scene.to_fscn_string()).unwrap();
        let path = draft.join("Cast.fscn");
        let read = IrScene::from_fscn_str(&fs::read_to_string(&path).unwrap()).unwrap();

        let mut staged = PortablePersonaScene::load(&path, &read).unwrap();
        let instance = &staged.instances()[&id];
        assert_eq!(instance.authored_groom_counts(), Some((CURVES, CURVES)));
        assert_eq!(instance.authored_groom_rendered_curves(), Some(CURVES));

        let node = &read.nodes[&id];
        let origin = placement(node, instance.height).origin;
        let segment_count = |scene: &PortablePersonaScene| {
            let drawn: Vec<_> = scene.draws(node, 0.0).unwrap().map(|draw| draw.item).collect();
            scene
                .groom_draw(node, &drawn)
                .unwrap()
                .unwrap()
                .segment_count()
        };
        // Hero at 0 m: full authored curve count.
        staged.update_lod_tiers(&read, origin);
        assert_eq!(staged.instances()[&id].lod_tier, PersonaLodTier::HeroLod0);
        assert_eq!(staged.instances()[&id].authored_groom_rendered_curves(), Some(CURVES));
        assert_eq!(segment_count(&staged), CURVES);

        // Near 6 m → 8 curves, Crowd 18 m → 4, Impostor 45 m → 1 (1/16, contract v2).
        for (distance, tier, budget, segments) in [
            (6.0_f32, PersonaLodTier::NearLod1, CURVES / 2, CURVES / 2),
            (18.0, PersonaLodTier::CrowdLod2, CURVES / 4, CURVES / 4),
            (45.0, PersonaLodTier::ImpostorLod3, CURVES / 16, CURVES / 16),
        ] {
            staged.update_lod_tiers(&read, origin + Vec3::Z * distance);
            let instance = &staged.instances()[&id];
            assert_eq!(instance.lod_tier, tier);
            assert_eq!(instance.authored_groom_rendered_curves(), Some(budget));
            assert_eq!(segment_count(&staged), segments, "tier {tier:?}");
            // Loaded character state is unchanged apart from the intended
            // groom budget; the groom source counts and draw sources survive.
            assert_eq!(instance.authored_groom_counts(), Some((CURVES, CURVES)));
            assert_eq!(instance.revision, 1);
        }
        // Returning to Hero restores the full budget (cache invalidated both ways).
        staged.update_lod_tiers(&read, origin);
        assert_eq!(staged.instances()[&id].authored_groom_rendered_curves(), Some(CURVES));
        assert_eq!(segment_count(&staged), CURVES);

        fs::remove_dir_all(root).unwrap();
    }

    fn round82_contact_document_path() -> Option<std::path::PathBuf> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../port_mounts/persona-g6-1-matrix-round49/Tina.round82-contact.persona.json",
        );
        if !path.is_file() {
            eprintln!(
                "skipping G5-4 Player contact-correction test: {} is absent",
                path.display()
            );
            return None;
        }
        Some(path)
    }

    #[test]
    fn contact_correction_receipt_applies_to_player_authored_groom_and_reopens() {
        let Some(document_path) = round82_contact_document_path() else {
            return;
        };
        // Reopen the persisted round-82 document: GroomReceipt must carry the
        // optional contact_correction receipt with its 124/1000/459 offsets.
        let document = CharacterDocument::open(&document_path).unwrap();
        assert_eq!(document.revision(), 1);
        let receipt = document
            .authored_groom()
            .and_then(|groom| groom.contact_correction())
            .cloned()
            .expect("round82 document must carry the contact correction receipt");
        assert_eq!(receipt.hair_offsets.len(), 124);
        assert_eq!(receipt.root_offsets.len(), 1000);
        assert_eq!(receipt.cloth_offsets.len(), 459);

        let scene_dir = document_path.parent().unwrap();
        let scene_path = scene_dir.join("g7-round83-hair-scene.fscn");
        let id = NodeId::new(1, 1).unwrap();
        let mut actor = crate::runtime::create_ir_node(id, "Tina G5-4 contact", "MeshInstance3D");
        actor.properties.insert(
            "persona_document".into(),
            IrValue::String("Tina.round82-contact.persona.json".into()),
        );
        actor
            .properties
            .insert("persona_document_revision".into(), IrValue::I64(1));
        let mut scene = IrScene::new("G5-4 Player contact correction");
        scene.nodes.insert(id, actor);

        let mut loaded = PortablePersonaScene::load(&scene_path, &scene).unwrap();
        let instance = &loaded.instances()[&id];
        assert_eq!(instance.revision, 1);
        let before = instance.contact_correction_report().unwrap();
        assert_eq!(before.receipt_hair_offsets, 124);
        assert_eq!(before.receipt_root_offsets, 1000);
        assert_eq!(before.receipt_cloth_offsets, 459);
        assert_eq!(before.hair_offsets_applied, 0);
        assert_eq!(before.rendered_strands, 68005);

        let node = &scene.nodes[&id];
        let drawn: Vec<_> = loaded
            .draws(node, 0.0)
            .unwrap()
            .map(|draw| draw.item)
            .collect();
        let groom_draw = loaded.groom_draw(node, &drawn).unwrap().unwrap();
        assert!(groom_draw.segment_count() > 0);
        let report = loaded.instances()[&id].contact_correction_report().unwrap();
        assert!(report.hair_offsets_applied >= 124);
        assert!(report.root_offsets_applied >= 1000);
        assert_eq!(report.rendered_strands, 68005);
        assert_eq!(report.rendered_strand_budget, 68005);
        assert_eq!(report.cloth_offsets_applied, 459);
        assert_eq!(report.cloth_offsets_skipped, 0);
        let log = loaded.instances()[&id].contact_correction_log().unwrap();
        assert!(log.contains("applied 124 hair point offsets + 1000 root offsets to 68005 rendered strands"), "{log}");
        assert!(log.contains("receipt sampled-1000 basis"), "{log}");

        // Verify the receipt still applies at the actual Player tier budgets
        // through the real camera-distance update path (default 1/2, 1/4, 1/16
        // ladder for this 68,005-curve groom).
        let origin = loaded.instances()[&id].placement_origin(node);
        for (distance, expected_tier, expected_budget, expect_applied) in [
            (6.0_f32, PersonaLodTier::NearLod1, 34_002usize, true),
            (18.0, PersonaLodTier::CrowdLod2, 17_001, true),
            (45.0, PersonaLodTier::ImpostorLod3, 4_250, true),
        ] {
            loaded.update_lod_tiers(&scene, origin + Vec3::Z * distance);
            assert_eq!(loaded.instances()[&id].lod_tier, expected_tier);
            let drawn: Vec<_> = loaded
                .draws(node, 0.0)
                .unwrap()
                .map(|draw| draw.item)
                .collect();
            let _ = loaded.groom_draw(node, &drawn).unwrap().unwrap();
            let tier_report = loaded.instances()[&id].contact_correction_report().unwrap();
            assert_eq!(tier_report.rendered_strand_budget, expected_budget, "{expected_tier:?}");
            assert_eq!(tier_report.rendered_strands, expected_budget, "{expected_tier:?}");
            if expect_applied {
                assert!(tier_report.hair_offsets_applied > 0, "{expected_tier:?}");
                assert!(tier_report.root_offsets_applied > 0, "{expected_tier:?}");
                // Every rendered strand is settled, not only the receipt's
                // 1,000-strand sample.
                assert!(tier_report.root_offsets_applied <= tier_report.rendered_strands);
            } else {
                assert_eq!(tier_report.hair_offsets_applied, 0);
                assert_eq!(tier_report.root_offsets_applied, 0);
            }
            eprintln!(
                "G5-4 tier budget check: {:?} budget {} → hair {} root {}",
                expected_tier,
                tier_report.rendered_strand_budget,
                tier_report.hair_offsets_applied,
                tier_report.root_offsets_applied,
            );
        }
    }

    #[test]
    fn contact_correction_applies_to_player_cloth_playback_and_survives_save_reopen() {
        let Some(round82_document_path) = round82_contact_document_path() else {
            return;
        };
        let receipt = CharacterDocument::open(&round82_document_path)
            .unwrap()
            .authored_groom()
            .unwrap()
            .contact_correction()
            .unwrap()
            .clone();
        let g1_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-tina-g1-runtime");
        let g1_document_path = g1_dir.join("Tina.persona.json");
        if !g1_document_path.is_file() || !g1_dir.join("g1_cloth_playback.fpcloth").is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping G5-4 Player cloth playback test: Tina g1 cloth-fixture absent"));
            return;
        }
        // Persist the contact correction into a fresh revision of the Tina
        // document that has the cloth playback scene + sidecar. This is the
        // save step; loading below starts from reopened JSON.
        let base = CharacterDocument::open(&g1_document_path).unwrap();
        let groom_receipt = base
            .authored_groom()
            .unwrap()
            .clone()
            .with_contact_correction(Some(receipt))
            .unwrap();
        let revised = base.with_revised_authored_groom(Some(groom_receipt)).unwrap();
        assert_eq!(revised.revision(), 1);
        let temporary_name = format!(
            ".Tina.g7-round83-contact-{}-{}.persona.json",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let temporary_document = g1_dir.join(&temporary_name);
        fs::write(&temporary_document, serde_json::to_vec_pretty(&revised).unwrap()).unwrap();

        let make_scene = |document_name: &str, revision: i64| {
            let id = NodeId::new(1, 1).unwrap();
            let mut actor =
                crate::runtime::create_ir_node(id, "Tina cloth contact", "MeshInstance3D");
            actor.properties.insert(
                "persona_document".into(),
                IrValue::String(document_name.into()),
            );
            actor
                .properties
                .insert("persona_document_revision".into(), IrValue::I64(revision));
            actor.properties.insert(
                "persona_cloth_playback".into(),
                IrValue::String("g1_cloth_playback.fpcloth".into()),
            );
            let mut scene = IrScene::new("G5-4 Player cloth contact correction");
            scene.nodes.insert(id, actor);
            (id, scene)
        };

        let scene_path = g1_dir.join("g7-round83-unused-scene.fscn");
        let (id, scene) = make_scene(&temporary_name, 1);
        let loaded = PortablePersonaScene::load(&scene_path, &scene).unwrap();
        let instance = &loaded.instances()[&id];
        assert!(instance.cloth_playback.is_some());
        let report = instance.contact_correction_report().unwrap();
        assert_eq!(report.receipt_cloth_offsets, 459);
        assert_eq!(report.cloth_playback_vertices, 5184);
        assert_eq!(report.cloth_offsets_applied, 459);
        assert_eq!(report.cloth_offsets_skipped, 0);

        // Geometry proof: the corrected cloth playback draw differs from the
        // uncorrected baseline at an offset vertex (the cloth playback frame 0
        // offsets are the same for both documents).
        let (baseline_id, baseline_scene) = make_scene("Tina.persona.json", 0);
        let baseline = PortablePersonaScene::load(&scene_path, &baseline_scene).unwrap();
        let corrected_draw = loaded
            .draws(&scene.nodes[&id], 0.0)
            .unwrap()
            .nth(8)
            .unwrap();
        let baseline_draw = baseline
            .draws(&baseline_scene.nodes[&baseline_id], 0.0)
            .unwrap()
            .nth(8)
            .unwrap();
        let vertex = 374usize;
        let corrected = corrected_draw.item.vertices[vertex].position;
        let untouched = baseline_draw.item.vertices[vertex].position;
        assert_ne!(corrected, untouched, "contact correction must move cloth vertex 374");
        assert!(corrected.iter().zip(untouched).all(|(value, base)| value.is_finite() && base.is_finite()));

        // Shorts draw (global cloth order 5184..11216): a shorts-only receipt
        // offset must also move its local vertex, proving the 159 non-top
        // offsets are applied in the live Player load rather than skipped.
        let shorts_global = instance
            .cloth_draws
            .get(1)
            .copied()
            .expect("Tina has a shorts cloth draw");
        let shorts_local = 9063usize - 5184;
        let shorts_corrected = loaded
            .draws(&scene.nodes[&id], 0.0)
            .unwrap()
            .nth(shorts_global)
            .unwrap()
            .item
            .vertices[shorts_local]
            .position;
        let shorts_untouched = baseline
            .draws(&baseline_scene.nodes[&baseline_id], 0.0)
            .unwrap()
            .nth(shorts_global)
            .unwrap()
            .item
            .vertices[shorts_local]
            .position;
        assert_ne!(shorts_corrected, shorts_untouched, "contact correction must move shorts vertex 9063");

        // Reopen after the save: the document on disk still carries the receipt
        // and a fresh load applies the same 300 top offsets / 159 clipped ones.
        let reopened = CharacterDocument::open(&temporary_document).unwrap();
        assert_eq!(reopened.revision(), 1);
        assert_eq!(
            reopened
                .authored_groom()
                .unwrap()
                .contact_correction()
                .unwrap()
                .cloth_offsets
                .len(),
            459
        );
        let reloaded = PortablePersonaScene::load(&scene_path, &scene).unwrap();
        let reloaded_report = reloaded.instances()[&id].contact_correction_report().unwrap();
        assert_eq!(reloaded_report.cloth_offsets_applied, 459);
        assert_eq!(reloaded_report.cloth_offsets_skipped, 0);

        fs::remove_file(&temporary_document).unwrap();
    }
}
