//! Read-only intake of user-supplied character assets.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    fs,
    io::Read,
    path::Path,
    sync::{Arc, OnceLock},
};

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_assets::glb::{
    GlbAlphaMode, GlbInterpolation, GlbPrimitiveMode, GlbSkin, GlbTrackValues, load_glb_or_gltf_bytes,
};
use foreplay_persona::{
    MhpkgCharacterPlan, MhpkgInspection, MhpkgTextureRole, SkinComplexionParams,
    authored_groom::AuthoredGroom,
    dna_interchange::DnaInterchangeIndex,
    inspect_mhpkg,
    metahuman_dcc::{DccPreview, import_dcc, import_dcc_zip, import_package_preview},
};
use foreplay_render::{
    HardwareDrawItem3D, ImportedImage, ImportedPbrTextures, WgpuRenderDevice,
    persona_gpu::{
        PersonaCharacterSubmesh, PersonaGpuFrameDispatch, PersonaImportedSurface, PersonaMeshInput,
    },
    persona_hair_gpu::{GroomFollowerGpu, GroomGuideRowGpu, PersonaGroomGpu},
};

use super::{
    PersonaSourceAngle, PersonaSourceHair,
    dimensional::{Basis, Dimensions},
    wardrobe::Wardrobe,
};

mod groom;
mod groom_authoring;
mod performance;
mod scalp;
#[cfg(test)]
mod wardrobe_test;

pub(super) use groom_authoring::{
    GroomPreview, MAX_DENSITY as MAX_GROOM_DENSITY, MIN_DENSITY as MIN_GROOM_DENSITY,
};
use groom_authoring::{GroomRecipe, GroomRoots, PrimitiveId};

pub(super) const PREVIEW_SIZE: u32 = 512;
const MAX_SOURCE_BYTES: u64 = 256 * 1024 * 1024;
/// Default authored-groom preview budget for the Studio source intake.
///
/// Shared with the portable Player runtime: every pinned curve
/// (`AUTHORED_GROOM_ALL_CURVES`; Tina MessyWavy = 68,005). [`inspect_with_hair`]
/// accepts an explicit override: `Some(0)` is the groomless reference,
/// `Some(20000)` / `Some(68005)` reproduce the old captures.
const STUDIO_AUTHORED_STRAND_BUDGET: usize =
    foreplay_persona::authored_groom::AUTHORED_GROOM_ALL_CURVES;

/// Resolves an explicit authored-groom capture budget against the Studio default.
fn resolved_authored_strand_budget(requested: Option<usize>) -> usize {
    requested.unwrap_or(STUDIO_AUTHORED_STRAND_BUDGET)
}
const AUTHORED_HEAD_MESH: &str = "head_lod0_mesh";

#[derive(Debug)]
pub(super) struct SourceReport {
    pub title: String,
    pub details: Vec<String>,
    pub preview: Option<SourcePreview>,
    pub editable_glb: Option<EditableGlb>,
    pub groom_preview_available: bool,
    pub facial_performance_available: bool,
    loaded_groom: GroomRecipe,
}

#[derive(Debug)]
pub(super) struct SourcePreview {
    pub rgba: Vec<u8>,
    pub facial_pose: Option<RenderedFacialPose>,
    pub groom: Option<GroomPreview>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RenderedFacialPose {
    pub frame: u16,
    gaze: f32,
    blink: f32,
    smile: f32,
    authored_smile: bool,
}

impl RenderedFacialPose {
    fn new(frame: u16, pose: performance::Pose, authored_smile: bool) -> Self {
        Self {
            frame,
            gaze: pose.gaze,
            blink: pose.blink,
            smile: if authored_smile {
                pose.authored_smile_weight()
            } else {
                pose.smile
            },
            authored_smile,
        }
    }
}

impl std::fmt::Display for RenderedFacialPose {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let smile = if self.authored_smile {
            "source smile"
        } else {
            "fitted smile"
        };
        write!(
            f,
            "gaze {:+.2} · blink {:.2} · {smile} {:.2}",
            self.gaze, self.blink, self.smile
        )
    }
}

#[derive(Clone, Debug)]
pub(super) struct MorphControl {
    pub name: String,
    pub weight: f32,
}

#[derive(Clone, Debug)]
pub(super) struct MorphNode {
    index: usize,
    pub name: String,
    pub controls: Vec<MorphControl>,
}

#[derive(Debug)]
pub(super) struct EditableGlb {
    bytes: Arc<[u8]>,
    pub nodes: Vec<MorphNode>,
    pub groom: GroomRecipe,
    authored_groom: Option<Arc<AuthoredGroom>>,
    pub dimensions: Option<(Arc<Basis>, Dimensions)>,
    pub wardrobe: Wardrobe,
}

impl EditableGlb {
    pub fn render_job(
        &self,
        angle: PersonaSourceAngle,
        focus_head: bool,
        hair: PersonaSourceHair,
    ) -> impl FnOnce() -> Result<SourcePreview, String> + Send + use<> {
        let bytes = self.bytes.clone();
        let nodes = self.nodes.clone();
        let groom = self.groom.clone();
        let authored_groom = self.authored_groom.clone();
        let dimensions = self.dimensions.clone();
        let wardrobe = self.wardrobe.clone();
        move || {
            let bytes = if let Some((basis, values)) = dimensions {
                Arc::from(
                    basis
                        .bake(values, false)?
                        .to_vec()
                        .map_err(|error| error.to_string())?,
                )
            } else {
                bytes
            };
            let bytes = if wardrobe.edited() {
                let mut glb = foreplay_assets::parse_glb_from_slice_checked(&bytes)
                    .map_err(|error| error.to_string())?;
                let mut json =
                    serde_json::from_slice(&glb.json).map_err(|error| error.to_string())?;
                wardrobe.write(&mut json)?;
                glb.json =
                    Cow::Owned(serde_json::to_vec(&json).map_err(|error| error.to_string())?);
                Arc::from(glb.to_vec().map_err(|error| error.to_string())?)
            } else {
                bytes
            };
            let mut report = empty_report(String::new());
            inspect_glb_geometry(
                &bytes,
                &mut report,
                Some(&nodes),
                angle,
                focus_head,
                hair,
                None,
                Some(groom),
                authored_groom.as_deref(),
                None,
                false,
                None,
                super::PersonaSourceHairLook::default(),
                None,
            )?;
            report
                .preview
                .ok_or_else(|| "Character has no preview".into())
        }
    }

    pub(super) fn dimensional_draft(
        &self,
    ) -> Option<(
        (Dimensions, Vec<f32>),
        impl FnOnce() -> Result<Vec<u8>, String> + use<>,
    )> {
        let (basis, values) = self.dimensions.clone()?;
        let nodes = self.nodes.clone();
        let groom = self.groom.clone();
        let wardrobe = self.wardrobe.clone();
        let weights = nodes
            .iter()
            .flat_map(|node| &node.controls)
            .map(|control| control.weight)
            .chain(wardrobe.colors())
            .collect();
        Some(((values, weights), move || {
            let mut glb = basis.bake(values, true)?;
            Self::write_editable_state(&mut glb, &nodes, &groom, &wardrobe)?;
            glb.to_vec().map_err(|error| error.to_string())
        }))
    }

    /// Save authored control values in a separate GLB with the original binary payload.
    pub fn save_as(&self, output: &Path) -> Result<(), String> {
        if self.authored_groom.is_some() {
            return Err("Keep the authored groom with its source-pinned Persona document.".into());
        }
        let mut glb = if let Some((basis, values)) = &self.dimensions {
            basis.bake(*values, true)?
        } else {
            foreplay_assets::parse_glb_from_slice_checked(&self.bytes)
                .map_err(|e| e.to_string())?
        };
        Self::write_editable_state(&mut glb, &self.nodes, &self.groom, &self.wardrobe)?;
        let mut file = fs::File::create_new(output).map_err(|e| e.to_string())?;
        if let Err(error) = glb.to_writer(&mut file) {
            drop(file);
            let _ = fs::remove_file(output);
            return Err(error.to_string());
        }
        Ok(())
    }

    fn write_editable_state(
        glb: &mut gltf::binary::Glb<'_>,
        nodes: &[MorphNode],
        groom: &GroomRecipe,
        wardrobe: &Wardrobe,
    ) -> Result<(), String> {
        let mut json: serde_json::Value =
            serde_json::from_slice(&glb.json).map_err(|e| e.to_string())?;
        for node in nodes {
            let values: Vec<_> = node.controls.iter().map(|control| control.weight).collect();
            if values.iter().any(|value| !value.is_finite()) {
                return Err("Morph weights must be finite".into());
            }
            json["nodes"][node.index]["weights"] = serde_json::json!(values);
        }
        groom.write(&mut json)?;
        wardrobe.write(&mut json)?;
        glb.json = Cow::Owned(serde_json::to_vec(&json).map_err(|e| e.to_string())?);
        Ok(())
    }

    pub(super) fn publish_dimensions_as(
        &self,
        folder: &Path,
    ) -> Result<std::path::PathBuf, String> {
        use std::io::Write;
        use super_persona::{CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance};

        let Some((_, values)) = &self.dimensions else {
            return Err("Open a calibrated body workspace first".into());
        };
        fs::create_dir(folder).map_err(|error| error.to_string())?;
        let source = folder.join("Character.glb");
        let document = folder.join("Character.persona.json");
        let scene = folder.join("Scene.fscn");
        let result = (|| {
            self.save_as(&source)?;
            let label = format!(
                "Andreas shoulders {:+.2}% arms {:+.2}%",
                values.shoulder, values.arm
            );
            CharacterDocument::create(
                &document,
                &source,
                CharacterSourceProvenance {
                    origin: CharacterSourceOrigin::Humanoit,
                    label: label.clone(),
                },
            )
            .map_err(|error| error.to_string())?;
            let scene_text = format!(
                "[foreplay_scene name=\"{label}\" format=1]\n\n\
                 [node id=\"1:1\" name=\"Andreas\" type=\"MeshInstance3D\" groups=[\"persona\"]]\n\
                 persona_document = \"Character.persona.json\"\n\
                 persona_document_revision = 0\n\
                 persona_clip = \"Humanoit dimensional flex\"\n\
                 persona_clip_loop = false\n\
                 position = Vec3(0, 0.89, 0)\n\
                 scale = Vec3(1.78, 1.78, 1.78)\n"
            );
            fs::File::create_new(&scene)
                .and_then(|mut file| file.write_all(scene_text.as_bytes()))
                .map_err(|error| error.to_string())?;
            Ok(scene.clone())
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(folder);
        }
        result
    }
}

fn empty_report(title: String) -> SourceReport {
    SourceReport {
        title,
        details: Vec::new(),
        preview: None,
        editable_glb: None,
        groom_preview_available: false,
        facial_performance_available: false,
        loaded_groom: GroomRecipe::default(),
    }
}

pub(super) fn inspect(
    path: &Path,
    angle: PersonaSourceAngle,
    focus_head: bool,
) -> Result<SourceReport, String> {
    inspect_with_hair(
        path,
        angle,
        focus_head,
        PersonaSourceHair::Cards,
        None,
        false,
        None,
        super::PersonaSourceHairLook::default(),
    )
}

pub(super) fn inspect_with_hair(
    path: &Path,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
    strand_budget: Option<usize>,
    hair_self_shadow: bool,
    hair_vertex_colours: Option<&Path>,
    mut hair_look: super::PersonaSourceHairLook,
) -> Result<SourceReport, String> {
    let title = path
        .file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned();
    let mut report = empty_report(title);
    if report.title.ends_with(".persona.json") {
        let document =
            super_persona::CharacterDocument::open(path).map_err(|error| error.to_string())?;
        let source = document
            .verified_source_path(path)
            .map_err(|error| error.to_string())?;
        let bytes = read_source(&source)?;
        if bytes.len() as u64 != document.source().bytes
            || foreplay_assets::fernbank_cook::sha256_hex(&bytes) != document.source().sha256
        {
            return Err("Character source changed before the renderer could open it.".into());
        }
        let groom = document
            .verified_authored_groom(path, &bytes)
            .map_err(|error| error.to_string())?;
        let contact_correction = document
            .authored_groom()
            .and_then(|receipt| receipt.contact_correction())
            .cloned();
        if let Some(receipt) = &contact_correction {
            report.details.push(format!(
                "G5-4 contact correction · persisted receipt round {} · {} hair point offsets · {} root offsets · {} cloth offsets (opt-in; authored asset unchanged)",
                receipt.round,
                receipt.hair_offsets.len(),
                receipt.root_offsets.len(),
                receipt.cloth_offsets.len()
            ));
        }
        // Round 43: honor the persisted authored-groom strand LOD
        // (render_config.strand_lod_subdivisions) unless a CLI look override
        // set hero_subdivisions explicitly.
        if hair_look.hero_subdivisions.is_none()
            && let Some(receipt) = document.authored_groom()
        {
            let subdivisions = receipt.render_config().strand_lod_subdivisions;
            hair_look.hero_subdivisions = Some(subdivisions);
            report.details.push(format!(
                "Authored groom strand LOD · {subdivisions} subdivisions (persisted render_config)"
            ));
        }
        // Round-67: persisted card shading (receipt card_melanin) becomes the look
        // melanin unless an explicit CLI override set it.
        if hair_look.melanin.is_none()
            && let Some(cards) = document.authored_groom().and_then(|r| r.cards())
            && let Some(m) = cards.card_melanin
        {
            hair_look.melanin = Some(m);
            report.details.push(format!(
                "G5 card shading · card_melanin {m} (persisted GroomCardsReceipt)"
            ));
        }
        if hair_look.pheomelanin_redness.is_none()
            && let Some(cards) = document.authored_groom().and_then(|r| r.cards())
            && let Some(r) = cards.card_redness
        {
            hair_look.pheomelanin_redness = Some(r);
            report.details.push(format!(
                "G5 card shading · card_redness {r} (persisted GroomCardsReceipt)"
            ));
        }
        let nodes = if document.controls().is_empty() {
            None
        } else {
            let gltf = foreplay_assets::parse_gltf_from_slice_checked(&bytes)
                .map_err(|error| error.to_string())?;
            let mut nodes = morph_controls(&gltf.document);
            let mut applied = std::collections::BTreeSet::new();
            for control in nodes.iter_mut().flat_map(|node| &mut node.controls) {
                let (key, _) = scene_control(&control.name, control.weight);
                if let Some(&weight) = document.controls().get(&key) {
                    control.weight = weight;
                    applied.insert(key);
                }
            }
            let inactive = document
                .controls()
                .keys()
                .filter(|key| !applied.contains(*key))
                .cloned()
                .collect::<Vec<_>>();
            if !inactive.is_empty() {
                report.details.push(format!(
                    "Saved scene controls outside this source preview · {}",
                    inactive.join(", ")
                ));
            }
            Some(nodes)
        };
        report
            .details
            .push(format!("Persona revision {}", document.revision()));
        open_editable_glb_with_groom(
            bytes,
            &mut report,
            angle,
            focus_head,
            hair,
            groom,
            nodes,
            strand_budget,
            hair_self_shadow,
            hair_vertex_colours,
            hair_look,
            contact_correction.as_ref(),
        )?;
        return Ok(report);
    }
    if path.is_dir() {
        report.details = inspect_dcc_folder(path)?;
        if path.join("head.dna").is_file() && path.join("body.dna").is_file() {
            match import_dcc(path) {
                Ok(preview) => {
                    open_dna_preview(preview, &mut report, "DCC package", angle, focus_head, hair)?
                }
                Err(error) => report
                    .details
                    .push(format!("DCC package preview unavailable · {error}")),
            }
        } else {
            report.details.push("To preview character geometry, open the export folder containing head.dna and body.dna.".into());
        }
        return Ok(report);
    }

    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("glb") => {
            open_editable_glb(read_source(path)?, &mut report, angle, focus_head, hair)?;
        }
        Some("dna") => report.details.push(inspect_dna(path)?),
        Some("humanoit") => {
            use foreplay_persona::humanoit_project::{HumanoitAttachmentKind, HumanoitProject};
            let file = fs::File::open(path).map_err(|error| error.to_string())?;
            let project = HumanoitProject::read(file).map_err(|error| error.to_string())?;
            let collections = [
                ("Wardrobe", project.wardrobe.is_some()),
                ("Faces", project.faces.is_some()),
                ("Lips", project.lips.is_some()),
            ];
            let present = collections
                .into_iter()
                .filter_map(|(name, available)| available.then_some(name))
                .collect::<Vec<_>>();
            report.details.push(format!(
                "Humanoit project · {} source attachments",
                project.attachments.len()
            ));
            if !present.is_empty() {
                report
                    .details
                    .push(format!("Saved collections · {}", present.join(", ")));
            }
            for (slot, attachment) in project.attachments {
                let format = match attachment.kind {
                    HumanoitAttachmentKind::Glb => "GLB".into(),
                    HumanoitAttachmentKind::Dna {
                        version: [major, minor],
                    } => format!("DNA {major}.{minor}"),
                    HumanoitAttachmentKind::Other => "Reference".into(),
                };
                report
                    .details
                    .push(format!("{slot} · {} · {format}", attachment.name));
            }
            report.details.push(
                "Open the character's rigged GLB export to preview its fitted appearance.".into(),
            );
        }
        Some("mhpkg") => {
            let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
            let package = inspect_mhpkg(&mut file).map_err(|e| e.to_string())?;
            report.title = package.name.clone();
            report.details = mhpkg_details(&package);
            match import_package_preview(&mut file, &package) {
                Ok(preview) => {
                    open_dna_preview(preview, &mut report, "Package DNA", angle, focus_head, hair)?
                }
                Err(error) => report
                    .details
                    .push(format!("Package DNA preview unavailable · {error}")),
            }
        }
        Some("zip") => {
            let preview = import_dcc_zip(path).map_err(|error| error.to_string())?;
            open_dna_preview(
                preview,
                &mut report,
                "DCC package ZIP",
                angle,
                focus_head,
                hair,
            )?;
        }
        _ => {
            return Err(
                "Choose a Persona document, character GLB, Humanoit project, commercial DCC package or ZIP, DNA file, or MHPKG.".into(),
            );
        }
    }
    Ok(report)
}

fn open_dna_preview(
    preview: DccPreview,
    report: &mut SourceReport,
    source: &str,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
) -> Result<(), String> {
    let import = preview.report;
    report.details.push(format!(
        "{source} preview · {} LOD0 meshes · {} facial controls",
        import.meshes.len(),
        import.face_controls.len(),
    ));
    report.details.push(format!(
        "Head DNA {}.{} · {} joints · Body DNA {}.{} · {} joints · {} shared bind joints",
        import.version[0],
        import.version[1],
        import.head_joints,
        import.body_version[0],
        import.body_version[1],
        import.body_joints,
        import.shared_bind_joints,
    ));
    if let Some(warning) = import.assembly_warning {
        report.details.push(warning.into());
    }
    if !import.body_pose_clips.is_empty() {
        report.details.push(format!(
            "Rig checks · {}",
            import.body_pose_clips.join(", ")
        ));
    }
    let textured = import
        .meshes
        .iter()
        .filter(|mesh| !mesh.texture_roles.is_empty())
        .count();
    report
        .details
        .push(format!("Authored texture bindings · {textured} meshes"));
    if !import.omitted_shader_meshes.is_empty() {
        report.details.push(format!(
            "Omitted shader-dependent surfaces · {}",
            import.omitted_shader_meshes.join(", "),
        ));
    }
    report.details.push(
        "The preview GLB contains the DCC skins and baked facial targets. Groom and outfit assembly requires separate bindings.".into(),
    );
    open_editable_glb(preview.glb, report, angle, focus_head, hair)
}

fn open_editable_glb(
    bytes: Vec<u8>,
    report: &mut SourceReport,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
) -> Result<(), String> {
    open_editable_glb_with_groom(
        bytes,
        report,
        angle,
        focus_head,
        hair,
        None,
        None,
        None,
        false,
        None,
        super::PersonaSourceHairLook::default(),
        None,
    )
}

fn open_editable_glb_with_groom(
    bytes: Vec<u8>,
    report: &mut SourceReport,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
    authored_groom: Option<AuthoredGroom>,
    overrides: Option<Vec<MorphNode>>,
    strand_budget: Option<usize>,
    hair_self_shadow: bool,
    hair_vertex_colours: Option<&Path>,
    hair_look: super::PersonaSourceHairLook,
    contact_correction: Option<&foreplay_persona::contact_correction::ContactCorrectionReceipt>,
) -> Result<(), String> {
    let dimensions = Basis::open(&bytes)?.map(|basis| (Arc::new(basis), Dimensions::default()));
    let wardrobe = Wardrobe::open(&bytes)?;
    if dimensions.is_some() && authored_groom.is_some() {
        return Err("The calibrated body workspace does not support recoupling a groom".into());
    }
    let nodes = inspect_glb_geometry(
        &bytes,
        report,
        overrides.as_deref(),
        angle,
        focus_head,
        hair,
        None,
        None,
        authored_groom.as_ref(),
        strand_budget,
        hair_self_shadow,
        hair_vertex_colours,
        hair_look,
        contact_correction,
    )?;
    let mut groom = std::mem::take(&mut report.loaded_groom);
    if let Some(preview) = report
        .preview
        .as_ref()
        .and_then(|preview| preview.groom.as_ref())
    {
        groom.copy_bindings(&preview.recipe);
    }
    report.editable_glb = Some(EditableGlb {
        bytes: bytes.into(),
        nodes: overrides.unwrap_or(nodes),
        groom,
        authored_groom: authored_groom.map(Arc::new),
        dimensions,
        wardrobe,
    });
    Ok(())
}

fn read_source(path: &Path) -> Result<Vec<u8>, String> {
    let metadata = fs::metadata(path).map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() > MAX_SOURCE_BYTES {
        return Err(format!(
            "{} must be a regular file of at most 256 MiB",
            path.display()
        ));
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|file| file.take(MAX_SOURCE_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        return Err(format!("{} exceeds 256 MiB", path.display()));
    }
    Ok(bytes)
}

const MH_PKG_TOP_CLASSES: usize = 6;

/// Builds the read-only `.mhpkg` report from the UAsset class summary, the
/// path-heuristic import plan and the validated indexed DNA streams. Bundle
/// membership and texture roles are plan heuristics, not verified reference
/// edges. Nothing here decodes geometry or textures: mesh/texture preview still
/// requires an exported commercial DCC package.
fn mhpkg_details(package: &MhpkgInspection) -> Vec<String> {
    let mut details = vec![
        format!(
            "{} · {} · commercial software reference {}",
            package.name, package.asset_type, package.engine_version
        ),
        format!("Object: {}", package.object_path),
        format!(
            "{} UAssets · {} archive entries",
            package.uasset_entry_count, package.archive_entry_count
        ),
    ];

    let mut classes: Vec<_> = package.class_counts.iter().collect();
    classes.sort_by(|(left_name, left_count), (right_name, right_count)| {
        right_count
            .cmp(left_count)
            .then_with(|| left_name.cmp(right_name))
    });
    if !classes.is_empty() {
        let shown = classes.len().min(MH_PKG_TOP_CLASSES);
        let mut line = format!(
            "Top classes: {}",
            classes[..shown]
                .iter()
                .map(|(name, count)| format!("{name} ×{count}"))
                .collect::<Vec<_>>()
                .join(" · ")
        );
        if classes.len() > shown {
            line.push_str(&format!(" · +{} more classes", classes.len() - shown));
        }
        details.push(line);
    }

    let plan = MhpkgCharacterPlan::from_inspection(package);
    details.push(format!(
        "Import plan (path heuristic) · groom bundles: {} · outfit bundles: {} · plan warnings: {}",
        plan.groom_bundle_count(),
        plan.outfit_bundle_count(),
        plan.warnings.len()
    ));
    for (designation, dna) in [
        ("face", plan.face_dna.as_ref()),
        ("body", plan.body_dna.as_ref()),
    ] {
        details.push(match dna {
            Some(dna) => format!(
                "DNA role {designation} · {}",
                mhpkg_basename(&dna.asset.path)
            ),
            None => format!("DNA role {designation} · unresolved"),
        });
    }
    let role_counts = MhpkgTextureRole::ALL
        .iter()
        .map(|role| format!("{} {}", role.as_str(), plan.texture_role_count(*role)))
        .collect::<Vec<_>>()
        .join(" · ");
    details.push(format!(
        "Texture roles (path heuristic) · {} total · {role_counts}",
        plan.texture_role_counts.total
    ));

    if package.dna_streams.is_empty() {
        details.push("Embedded DNA: none indexed".into());
    } else {
        details.push(format!(
            "Embedded DNA · {} indexed streams",
            package.dna_streams.len()
        ));
        for stream in &package.dna_streams {
            details.push(format!(
                "{} · DNA {}.{} · offset {} · {} bytes · {} layers",
                mhpkg_basename(&stream.asset_path),
                stream.version[0],
                stream.version[1],
                stream.offset,
                stream.byte_len,
                stream.layers.len()
            ));
        }
    }

    details.push(if package.dna_streams.is_empty() {
        "Open a commercial DCC package export to supply the head and body DNA.".into()
    } else {
        "Package appearance assets require separate material and attachment bindings.".into()
    });
    details
}

fn mhpkg_basename(path: &str) -> &str {
    Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(path)
}

fn inspect_dna(path: &Path) -> Result<String, String> {
    let index = DnaInterchangeIndex::read(&read_source(path)?)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!(
        "{} · DNA {}.{} · {} layers",
        path.file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy(),
        index.version[0],
        index.version[1],
        index.layers.len()
    ))
}

fn inspect_dcc_folder(root: &Path) -> Result<Vec<String>, String> {
    let mut pending = vec![root.to_path_buf()];
    let mut dna = Vec::new();
    let (mut textures, mut metadata, mut visited) = (0, 0, 0);
    while let Some(folder) = pending.pop() {
        for entry in fs::read_dir(folder).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            let path = entry.path();
            visited += 1;
            if visited > 4096 {
                return Err(
                    "Select the exported character folder directly (maximum 4,096 entries).".into(),
                );
            }
            if kind.is_symlink() {
                continue;
            }
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() {
                match path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(str::to_ascii_lowercase)
                    .as_deref()
                {
                    Some("dna") => dna.push(inspect_dna(&path)?),
                    Some("png") => textures += 1,
                    Some("json") => metadata += 1,
                    _ => {}
                }
            }
        }
    }
    if dna.is_empty() {
        return Err(
            "No indexed DNA files found. Use the commercial DCC application's character export."
                .into(),
        );
    }
    dna.sort_unstable();
    let mut details = vec![format!(
        "DCC folder · {} DNA · {textures} PNG · {metadata} JSON",
        dna.len()
    )];
    details.append(&mut dna);
    Ok(details)
}

struct PreviewMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<bevy_math::Vec2>,
    indices: Vec<u32>,
    colors: Vec<[f32; 4]>,
    tangents: Vec<[f32; 4]>,
    hair: bool,
    material: Option<usize>,
    alpha_override: Option<GlbAlphaMode>,
    scene_morphs: Vec<SceneMorph>,
}

pub(crate) use super_persona::CharacterControl as SceneControl;
use super_persona::authored_morph_control as scene_control;

#[derive(Debug)]
struct SceneMorph {
    key: String,
    control: SceneControl,
    deltas: Vec<(usize, Vec3)>,
}

#[derive(Debug, Default)]
pub(crate) struct ScenePerson {
    pub controls: BTreeMap<String, SceneControl>,
    pub source_skins: usize,
    pub source_clips: usize,
    pub clip_names: Vec<String>,
    parts: Vec<ScenePersonPart>,
}

#[derive(Debug)]
struct ScenePersonPart {
    fallback: HardwareDrawItem3D,
    source_blend_indices: Option<Vec<u32>>,
    morphs: Vec<SceneMorph>,
    material: Option<SceneSourceMaterial>,
}

#[derive(Debug)]
struct SceneSourceMaterial {
    maps: Arc<ImportedPbrTextures>,
    color_factor: [f32; 4],
    metallic_factor: f32,
    vertex_colors: Vec<[f32; 4]>,
}

impl ScenePerson {
    pub(crate) fn draw(
        &self,
        transform: Mat4,
        weights: &BTreeMap<String, f32>,
    ) -> Vec<foreplay_render::HardwareDrawItem3D> {
        self.deform_parts(transform, weights, false)
    }

    fn deform_parts(
        &self,
        transform: Mat4,
        weights: &BTreeMap<String, f32>,
        source_blend: bool,
    ) -> Vec<HardwareDrawItem3D> {
        let height = weights.get("body/height").copied().unwrap_or(0.0);
        let waist = weights.get("body/waist").copied().unwrap_or(0.0);
        let vertical = 1.0 + height * 0.25;
        let body = transform
            * Mat4::from_scale_rotation_translation(
                Vec3::new(1.0, vertical, 1.0),
                bevy_math::Quat::IDENTITY,
                Vec3::new(0.0, (vertical - 1.0) * 0.5, 0.0),
            );
        self.parts
            .iter()
            .map(|part| {
                let mut item = part.fallback.clone();
                if source_blend && let Some(indices) = &part.source_blend_indices {
                    item.indices.clone_from(indices);
                    item.cast_shadows = false;
                }
                item.model_matrix = body;
                let mut changed = false;
                for morph in &part.morphs {
                    let Some(value) = weights.get(&morph.key) else {
                        continue;
                    };
                    let weight = *value - self.controls[&morph.key].default;
                    if weight.abs() <= 1e-6 {
                        continue;
                    }
                    for &(index, delta) in &morph.deltas {
                        let point = &mut item.vertices[index].position;
                        *point = (Vec3::from_array(*point) + delta * weight).to_array();
                    }
                    changed |= !morph.deltas.is_empty();
                }
                if waist.abs() > 1e-6 {
                    for vertex in &mut item.vertices {
                        let [x, y, z] = vertex.position;
                        let across = (1.0 - (x.abs() - 0.11).max(0.0) / 0.06).clamp(0.0, 1.0);
                        let band = (1.0 - ((y - 0.06) / 0.15).abs()).clamp(0.0, 1.0);
                        let blend = across * band * band * (3.0 - 2.0 * band);
                        vertex.position = [
                            x * (1.0 + 0.25 * waist * blend),
                            y,
                            z * (1.0 + 0.19 * waist * blend),
                        ];
                        changed |= blend > 0.0;
                    }
                }
                if changed {
                    let points = item
                        .vertices
                        .iter()
                        .map(|v| Vec3::from_array(v.position))
                        .collect::<Vec<_>>();
                    let normals =
                        foreplay_persona::face_library::mesh_normals(&points, &item.indices);
                    for (vertex, normal) in item.vertices.iter_mut().zip(normals) {
                        vertex.normal = normal.to_array();
                    }
                }
                item
            })
            .collect()
    }

    pub(crate) fn draw_textured(
        &self,
        transform: Mat4,
        weights: &BTreeMap<String, f32>,
    ) -> Vec<(HardwareDrawItem3D, Option<Arc<ImportedPbrTextures>>)> {
        self.deform_parts(transform, weights, true)
            .into_iter()
            .zip(&self.parts)
            .map(|(mut item, part)| {
                let maps = part.material.as_ref().map(|material| {
                    item.albedo_color = material.color_factor;
                    item.metallic = material.metallic_factor;
                    for (index, vertex) in item.vertices.iter_mut().enumerate() {
                        vertex.color = material
                            .vertex_colors
                            .get(index)
                            .copied()
                            .unwrap_or([1.0; 4]);
                    }
                    Arc::clone(&material.maps)
                });
                (item, maps)
            })
            .collect()
    }
}

fn morph_controls(document: &gltf::Document) -> Vec<MorphNode> {
    document
        .nodes()
        .filter_map(|node| {
            let mesh = node.mesh()?;
            let count = mesh.primitives().next()?.morph_targets().len();
            if count == 0 {
                return None;
            }
            let names = mesh
                .extras()
                .as_ref()
                .and_then(|extras| serde_json::from_str::<serde_json::Value>(extras.get()).ok());
            let defaults = node
                .weights()
                .or_else(|| mesh.weights())
                .unwrap_or_default();
            let controls = (0..count)
                .map(|index| MorphControl {
                    name: names
                        .as_ref()
                        .and_then(|extras| extras["targetNames"][index].as_str())
                        .map_or_else(|| format!("Morph {}", index + 1), str::to_owned),
                    weight: defaults.get(index).copied().unwrap_or_default(),
                })
                .collect();
            Some(MorphNode {
                index: node.index(),
                name: node.name().or_else(|| mesh.name()).unwrap_or("Mesh").into(),
                controls,
            })
        })
        .collect()
}

/// In glTF the world joint transforms already place skinned vertices in the
/// scene. The mesh node transform only places vertices that have no skin weights.
fn skin_palette(skin: &GlbSkin, world: &[Mat4]) -> Result<Vec<Mat4>, String> {
    let binds = skin.inverse_bind_mat4s();
    if binds.len() < skin.joints.len() {
        return Err("Skin is missing inverse bind matrices for some joints".into());
    }
    skin.joints
        .iter()
        .zip(binds)
        .map(|(&node, bind)| {
            world
                .get(node)
                .map(|joint| *joint * bind)
                .ok_or_else(|| "Skin joint node is missing".into())
        })
        .collect()
}

fn skin_transforms(
    primitive: &gltf::Primitive<'_>,
    bin: Option<&[u8]>,
    palette: &[Mat4],
    count: usize,
    mesh_transform: Mat4,
) -> Result<Vec<Mat4>, String> {
    let reader = primitive.reader(|buffer| if buffer.index() == 0 { bin } else { None });
    let mut sums = vec![Mat4::ZERO; count];
    let mut totals = vec![0.0; count];
    for (attribute, _) in primitive.attributes() {
        let gltf::Semantic::Joints(set) = attribute else {
            continue;
        };
        let joints = reader
            .read_joints(set)
            .ok_or("Cannot read skin joints")?
            .into_u16();
        let weights = reader
            .read_weights(set)
            .ok_or("Cannot read skin weights")?
            .into_f32();
        if joints.len() != count || weights.len() != count {
            return Err("Skin attribute vertex count differs from the base mesh".into());
        }
        for ((sum, total), (joints, weights)) in
            sums.iter_mut().zip(&mut totals).zip(joints.zip(weights))
        {
            for (joint, weight) in joints.into_iter().zip(weights) {
                if !weight.is_finite() || weight < 0.0 {
                    return Err("Invalid skin weight".into());
                }
                if weight > 0.0 {
                    *sum += *palette
                        .get(usize::from(joint))
                        .ok_or("Skin joint index is out of range")?
                        * weight;
                    *total += weight;
                }
            }
        }
    }
    for (sum, total) in sums.iter_mut().zip(totals) {
        *sum = if total > 0.0 {
            *sum * total.recip()
        } else {
            mesh_transform
        };
    }
    Ok(sums)
}

fn read_texture(texture: gltf::Texture<'_>, bin: Option<&[u8]>) -> Option<image::RgbaImage> {
    let gltf::image::Source::View { view, .. } = texture.source().source() else {
        return None;
    };
    let bytes = bin?.get(view.offset()..view.offset().checked_add(view.length())?)?;
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(96 * 1024 * 1024);
    reader.limits(limits);
    Some(reader.decode().ok()?.into_rgba8())
}

struct PreviewTextures {
    albedo: Option<image::RgbaImage>,
    normal: Option<image::RgbaImage>,
    surface: Option<(image::RgbaImage, u32)>,
    roughness_factor: f32,
    metallic_factor: f32,
    anisotropy: [f32; 2],
    anisotropy_texture: Option<image::RgbaImage>,
    eye: bool,
}

impl PreviewTextures {
    fn imported(&self, blend_double_sided: Option<bool>) -> Option<Arc<ImportedPbrTextures>> {
        let copy = |image: &image::RgbaImage| {
            ImportedImage::new(image.width(), image.height(), image.as_raw().clone())
        };
        let primary_surface = self.surface.as_ref().filter(|(_, uv_set)| *uv_set == 0);
        (self.albedo.is_some()
            || self.normal.is_some()
            || primary_surface.is_some()
            || blend_double_sided.is_some())
        .then(|| {
            let textures = ImportedPbrTextures {
                albedo: self.albedo.as_ref().and_then(copy),
                normal: self.normal.as_ref().and_then(copy),
                roughness: primary_surface
                    .and_then(|(image, _)| copy(image))
                    .map(ImportedImage::with_packed_metallic_roughness),
                ..Default::default()
            };
            let textures = if let Some(double_sided) = blend_double_sided {
                textures
                    .with_alpha_blend(double_sided)
                    .with_blended_anisotropy(
                        self.anisotropy[0],
                        self.anisotropy[1],
                        self.anisotropy_texture.as_ref().and_then(copy),
                    )
            } else {
                textures
            };
            Arc::new(textures)
        })
    }

    fn take_skin_surface(&mut self) -> Option<image::RgbaImage> {
        // The skin preview uses SRMF. The unified viewport uses the raw glTF map.
        let (mut image, _) = self.surface.take()?;
        for pixel in image.pixels_mut() {
            let roughness = (f32::from(pixel.0[1]) * self.roughness_factor).round() as u8;
            *pixel = image::Rgba([128, roughness, 255, 128]);
        }
        Some(image)
    }

    fn read(
        material: gltf::Material<'_>,
        bin: Option<&[u8]>,
        source: &serde_json::Value,
        document: &gltf::Document,
    ) -> Self {
        let pbr = material.pbr_metallic_roughness();
        let albedo = pbr
            .base_color_texture()
            .and_then(|info| read_texture(info.texture(), bin));
        let normal = material.normal_texture().and_then(|info| {
            let mut image = read_texture(info.texture(), bin)?;
            let scale = info.scale();
            if scale != 1.0 {
                for pixel in image.pixels_mut() {
                    for component in &mut pixel.0[..2] {
                        let center = 127.5;
                        *component = (center + (f32::from(*component) - center) * scale)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                }
            }
            Some(image)
        });
        let surface = pbr
            .metallic_roughness_texture()
            .and_then(|info| Some((read_texture(info.texture(), bin)?, info.tex_coord())));
        let eye = material
            .extras()
            .as_ref()
            .and_then(|extras| serde_json::from_str::<serde_json::Value>(extras.get()).ok())
            .and_then(|extras| extras["personaEye"].as_bool())
            .unwrap_or(false);
        let extension = &source["materials"][material.index().unwrap_or(usize::MAX)]["extensions"]
            ["KHR_materials_anisotropy"];
        let anisotropy = [
            extension["anisotropyStrength"]
                .as_f64()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0) as f32,
            extension["anisotropyRotation"].as_f64().unwrap_or(0.0) as f32,
        ];
        let anisotropy_texture = (extension["anisotropyTexture"]["texCoord"]
            .as_u64()
            .unwrap_or(0)
            == 0)
            .then(|| extension["anisotropyTexture"]["index"].as_u64())
            .flatten()
            .and_then(|index| document.textures().nth(index as usize))
            .and_then(|texture| read_texture(texture, bin));
        Self {
            albedo,
            normal,
            surface,
            roughness_factor: pbr.roughness_factor(),
            metallic_factor: pbr.metallic_factor(),
            anisotropy,
            anisotropy_texture,
            eye,
        }
    }
}

/// Recover the longitudinal UV rows independently for each connected card.
fn card_rows(mesh: &PreviewMesh) -> Vec<(usize, Vec<[usize; 2]>)> {
    fn representative(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    let mut parents: Vec<_> = (0..mesh.positions.len()).collect();
    for tri in mesh.indices.chunks_exact(3) {
        let root = representative(&mut parents, tri[0] as usize);
        for &vertex in &tri[1..] {
            let other = representative(&mut parents, vertex as usize);
            parents[other] = root;
        }
    }
    let mut cards = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for i in 0..parents.len() {
        let component = representative(&mut parents, i);
        cards.entry(component).or_default().push(i);
    }
    let mut guides = Vec::new();
    for (card, mut vertices) in cards {
        if vertices.len() < 10 {
            continue;
        }
        vertices.sort_by(|a, b| mesh.uvs[*a].y.total_cmp(&mesh.uvs[*b].y));
        let mut rows = Vec::new();
        let mut start = 0;
        while start < vertices.len() {
            let row_y = mesh.uvs[vertices[start]].y;
            let end =
                start + vertices[start..].partition_point(|&i| mesh.uvs[i].y <= row_y + 0.00002);
            let mut row = vertices[start..end].iter().copied();
            let Some(first) = row.next() else {
                break;
            };
            let (low, high) = row.fold((first, first), |(lo, hi), i| {
                (
                    if mesh.uvs[i].x < mesh.uvs[lo].x {
                        i
                    } else {
                        lo
                    },
                    if mesh.uvs[i].x > mesh.uvs[hi].x {
                        i
                    } else {
                        hi
                    },
                )
            });
            if low != high && mesh.positions[low].distance_squared(mesh.positions[high]) > 1e-8 {
                rows.push([low, high]);
            }
            start = end;
        }
        if !(5..=48).contains(&rows.len()) {
            continue;
        }
        let center = |[a, b]: [usize; 2]| mesh.positions[a].lerp(mesh.positions[b], 0.5);
        if center(rows[0]).y < center(rows[rows.len() - 1]).y {
            rows.reverse();
        }
        if center(rows[0]).distance(center(rows[rows.len() - 1])) < 0.025 {
            continue;
        }
        guides.push((card, rows));
    }
    guides
}

/// Comparative hybrid groom. Build detail fibers following the source cards.
fn strand_preview(mesh: &PreviewMesh) -> Vec<foreplay_persona::HairStrand> {
    let mut strands = Vec::new();
    for (card, rows) in card_rows(mesh) {
        for (lane, fraction) in [(0, 0.16_f32), (1, 0.81_f32)] {
            let mut points = Vec::with_capacity(rows.len() + 1);
            let mut normals = Vec::with_capacity(rows.len());
            for (i, [a, b]) in rows.iter().copied().enumerate() {
                let s = i as f32 / (rows.len() - 1) as f32;
                let across = fraction + 0.065 * (s * 5.1 + card as f32 * 0.38).sin();
                let normal = mesh.normals[a]
                    .lerp(mesh.normals[b], across)
                    .normalize_or(Vec3::Y);
                let lift = (0.00014 + 0.00105 * s * s)
                    * (0.52 + 0.48 * (s * 11.0 + card as f32).cos()).abs();
                points.push(mesh.positions[a].lerp(mesh.positions[b], across) + normal * lift);
                normals.push(normal);
            }
            if (card + lane * 5) % 7 == 0 {
                let tip = points[points.len() - 1];
                let along = (tip - points[points.len() - 2]).normalize_or_zero();
                points.push(tip + along * 0.0075 + normals[normals.len() - 1] * 0.0025);
            }
            let count = points.len();
            let [a, b] = rows[rows.len() / 2];
            let color = |i| {
                let [r, g, b, _] = mesh
                    .colors
                    .get(i)
                    .copied()
                    .unwrap_or([0.44, 0.31, 0.19, 1.0]);
                Vec3::new(r, g, b)
            };
            let tint = color(a).lerp(color(b), fraction);
            let lightness = tint.dot(Vec3::new(0.21, 0.72, 0.07));
            let silver = Vec3::new(0.68, 0.71, 0.76) * (0.68 + 0.32 * lightness);
            let width_variation = 0.80 + 0.20 * ((card + lane) as f32).sin().abs();
            let widths = (0..count)
                .map(|i| {
                    let t = i as f32 / (count - 1) as f32;
                    let emergence = (t * 4.0).min(1.0);
                    (0.000011 + 0.000014 * emergence * (1.0 - t.powi(2))) * width_variation
                })
                .collect();
            strands.push(foreplay_persona::HairStrand {
                root_pos: points[0],
                root_normal: normals[0],
                control_points: points,
                widths,
                tint: silver
                    .lerp(tint, 0.18)
                    .clamp(Vec3::splat(0.13), Vec3::splat(0.8)),
            });
        }
    }
    strands
}

fn texture_data(texture: &image::RgbaImage) -> (&[u8], u32, u32) {
    (
        texture.as_raw().as_slice(),
        texture.width(),
        texture.height(),
    )
}

#[cfg(test)]
fn inspect_glb(
    bytes: &[u8],
    report: &mut SourceReport,
    overrides: Option<&[MorphNode]>,
    angle: PersonaSourceAngle,
    focus_head: bool,
) -> Result<Vec<MorphNode>, String> {
    inspect_glb_hair(
        bytes,
        report,
        overrides,
        angle,
        focus_head,
        PersonaSourceHair::Cards,
    )
}

#[cfg(test)]
fn inspect_glb_hair(
    bytes: &[u8],
    report: &mut SourceReport,
    overrides: Option<&[MorphNode]>,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
) -> Result<Vec<MorphNode>, String> {
    inspect_glb_geometry(
        bytes,
        report,
        overrides,
        angle,
        focus_head,
        hair,
        None,
        None,
        None,
        None,
        false,
        None,
        super::PersonaSourceHairLook::default(),
        None,
    )
}

pub(crate) fn load_scene_person(path: &Path) -> Result<ScenePerson, String> {
    let bytes = read_source(path)?;
    let mut person = ScenePerson::default();
    inspect_glb_geometry(
        &bytes,
        &mut empty_report(String::new()),
        None,
        PersonaSourceAngle::Studio,
        false,
        PersonaSourceHair::Cards,
        Some(&mut person),
        None,
        None,
        None,
        false,
        None,
        super::PersonaSourceHairLook::default(),
        None,
    )?;
    Ok(person)
}

fn inspect_glb_geometry(
    bytes: &[u8],
    report: &mut SourceReport,
    overrides: Option<&[MorphNode]>,
    angle: PersonaSourceAngle,
    focus_head: bool,
    hair: PersonaSourceHair,
    scene_items: Option<&mut ScenePerson>,
    groom_override: Option<GroomRecipe>,
    authored_groom: Option<&AuthoredGroom>,
    strand_budget: Option<usize>,
    hair_self_shadow: bool,
    hair_vertex_colours: Option<&Path>,
    hair_look: super::PersonaSourceHairLook,
    contact_correction: Option<&foreplay_persona::contact_correction::ContactCorrectionReceipt>,
) -> Result<Vec<MorphNode>, String> {
    let asset = load_glb_or_gltf_bytes(bytes).map_err(|e| e.to_string())?;
    let glb = foreplay_assets::parse_glb_from_slice_checked(bytes).map_err(|e| e.to_string())?;
    let document = gltf::Document::from_json(
        gltf::json::deserialize::from_slice(&glb.json).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let source: serde_json::Value = serde_json::from_slice(&glb.json).map_err(|e| e.to_string())?;
    let mut textures: Vec<_> = document
        .materials()
        .map(|material| PreviewTextures::read(material, glb.bin.as_deref(), &source, &document))
        .collect();

    let nodes = overrides.is_none().then(|| morph_controls(&document));
    let authored_weights = overrides.or(nodes.as_deref()).unwrap_or_default();
    let authored_smile = performance::has_authored_smile(authored_weights);
    report.facial_performance_available = performance::supports(authored_weights);
    let performance = match hair {
        PersonaSourceHair::FacialPerformance { frame } => {
            if !report.facial_performance_available {
                return Err("Facial performance preview requires the source body, gaze and lash blink targets".into());
            }
            Some(performance::Pose::at_frame(frame))
        }
        _ => None,
    };
    let animated_weights = performance.map(|pose| pose.morphs(authored_weights));
    let weights = animated_weights.as_deref().unwrap_or(authored_weights);
    let world = asset.compute_node_world_matrices();
    let groom_preview = authored_groom.is_none()
        && matches!(
            hair,
            PersonaSourceHair::VolumetricGroom { .. }
                | PersonaSourceHair::FacialPerformance { .. }
                | PersonaSourceHair::VolumetricGroomClip { .. }
        );
    let turn_frame = match hair {
        PersonaSourceHair::CardsTurn { frame } | PersonaSourceHair::FacialPerformance { frame } => {
            Some(frame)
        }
        PersonaSourceHair::VolumetricGroom { frame } => frame,
        _ => None,
    };
    let rig = groom::TurnRig::from_skeleton(&asset.nodes, &world);
    if turn_frame.is_some() && rig.is_none() {
        return Err("Head-turn preview needs a named Head joint in the source skeleton".into());
    }
    let clip_pose_world = match hair {
        PersonaSourceHair::VolumetricGroomClip { clip, time } => {
            Some(sample_glb_clip_world(&asset, clip, time)?)
        }
        _ => None,
    };
    let posed_world = clip_pose_world.or_else(|| {
        turn_frame
            .zip(rig.as_ref())
            .map(|(frame, rig)| rig.skin_world(&asset.nodes, &world, frame))
    });
    let head_delta = turn_frame
        .zip(rig.as_ref())
        .map(|(frame, rig)| rig.head_delta(frame));
    let inverse_turn = head_delta.map_or(Mat4::IDENTITY, |delta| delta.inverse());
    let mut neutral_eye_bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    let mut meshes = Vec::new();
    let mut source_primitives = Vec::new();
    let mut authored_scalp = None;
    for (node, source_node) in asset.nodes.iter().zip(document.nodes()) {
        let Some(mesh) = node.mesh_index.and_then(|index| asset.meshes.get(index)) else {
            continue;
        };
        let gltf_mesh = source_node.mesh().ok_or("Missing character mesh")?;
        let controls = weights.iter().find(|entry| entry.index == node.index);
        for (primitive, gltf_primitive) in mesh.primitives.iter().zip(gltf_mesh.primitives()) {
            if primitive.mode != GlbPrimitiveMode::Triangles || primitive.positions.is_empty() {
                continue;
            }
            let stylable_cards = groom_preview
                && primitive.material_index.is_some_and(|index| {
                    asset.materials[index].alpha_mode == GlbAlphaMode::Blend
                        && textures[index].anisotropy_texture.is_some()
                });
            let frame_world = if stylable_cards {
                &world
            } else {
                posed_world.as_ref().unwrap_or(&world)
            };
            let transform = frame_world[node.index];
            let normal_transform = transform.inverse().transpose();
            let palette = node
                .skin_index
                .and_then(|index| asset.skins.get(index))
                .map(|skin| skin_palette(skin, frame_world))
                .transpose()?;
            let mut positions: Vec<_> = primitive
                .positions
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect();
            let indices = primitive
                .indices
                .clone()
                .unwrap_or_else(|| (0..positions.len() as u32).collect());
            if indices.len() % 3 != 0
                || indices
                    .iter()
                    .any(|&index| index as usize >= positions.len())
                || positions.iter().any(|p| !p.is_finite())
            {
                return Err("Invalid triangle geometry in character GLB".into());
            }
            if performance.is_some()
                && performance::is_eye_node(node.name.as_deref())
                && palette.is_none()
            {
                for &p in &positions {
                    let rest = world[node.index].transform_point3(p);
                    neutral_eye_bounds.0 = neutral_eye_bounds.0.min(rest);
                    neutral_eye_bounds.1 = neutral_eye_bounds.1.max(rest);
                }
            }
            let mut moved = Vec::new();
            let reader = gltf_primitive.reader(|buffer| {
                if buffer.index() == 0 {
                    glb.bin.as_deref()
                } else {
                    None
                }
            });
            let colors = reader
                .read_colors(0)
                .map(|colors| colors.into_rgba_f32().collect())
                .unwrap_or_default();
            if let Some(controls) = controls {
                for ((delta, _, _), control) in reader.read_morph_targets().zip(&controls.controls)
                {
                    let Some(delta) = delta.filter(|_| control.weight != 0.0) else {
                        continue;
                    };
                    if delta.len() != positions.len() {
                        return Err("Morph target vertex count differs from the base mesh".into());
                    }
                    moved.resize(positions.len(), false);
                    for ((position, moved), displacement) in
                        positions.iter_mut().zip(&mut moved).zip(delta)
                    {
                        let displacement = Vec3::from_array(displacement) * control.weight;
                        *position += displacement;
                        *moved |= displacement != Vec3::ZERO;
                    }
                }
            }
            let skin_transforms = palette
                .as_ref()
                .map(|palette| {
                    skin_transforms(
                        &gltf_primitive,
                        glb.bin.as_deref(),
                        palette,
                        positions.len(),
                        transform,
                    )
                })
                .transpose()?;
            let mut scene_morphs = Vec::new();
            if scene_items.is_some()
                && let Some(controls) = controls
            {
                for ((delta, _, _), authored) in reader.read_morph_targets().zip(&controls.controls)
                {
                    let Some(delta) = delta else { continue };
                    if delta.len() != positions.len() || !authored.weight.is_finite() {
                        return Err("Invalid character morph".into());
                    }
                    let (key, control) = scene_control(&authored.name, authored.weight);
                    let deltas = delta
                        .enumerate()
                        .filter_map(|(index, delta)| {
                            let delta = Vec3::from_array(delta);
                            if delta == Vec3::ZERO {
                                return None;
                            }
                            let matrix = skin_transforms
                                .as_ref()
                                .map_or(transform, |skin| skin[index]);
                            Some((index, matrix.transform_vector3(delta)))
                        })
                        .collect::<Vec<_>>();
                    if deltas.iter().any(|(_, delta)| !delta.is_finite()) {
                        return Err("Invalid transformed character morph".into());
                    }
                    if !deltas.is_empty() {
                        scene_morphs.push(SceneMorph {
                            key,
                            control,
                            deltas,
                        });
                    }
                }
            }
            for (index, position) in positions.iter_mut().enumerate() {
                let matrix = skin_transforms
                    .as_ref()
                    .map_or(transform, |skin| skin[index]);
                *position = matrix.transform_point3(*position);
            }
            if let Some(pose) = performance.filter(|pose| pose.smile > 0.0 && !authored_smile) {
                if node.name.as_deref() == Some(performance::FACE_MESH) {
                    moved.resize(positions.len(), false);
                    let head = head_delta.unwrap_or(Mat4::IDENTITY);
                    for (position, moved) in positions.iter_mut().zip(&mut moved) {
                        let rest = inverse_turn.transform_point3(*position);
                        let animated = pose.deform(rest);
                        if animated != rest {
                            *position = head.transform_point3(animated);
                            *moved = true;
                        }
                    }
                }
            }
            if positions.iter().any(|point| !point.is_finite()) {
                return Err("Invalid transformed character geometry".into());
            }
            let source_mesh_name = source["meshes"][gltf_mesh.index()]["primitives"]
                [gltf_primitive.index()]["extras"]["sourceMeshName"]
                .as_str();
            if authored_groom.is_some()
                && source_mesh_name.or(node.name.as_deref()) == Some(AUTHORED_HEAD_MESH)
            {
                if authored_scalp.replace(meshes.len()).is_some() {
                    return Err("Authored groom needs one LOD0 head primitive".into());
                }
            }
            let normals = if primitive.normals.len() != positions.len() {
                foreplay_persona::face_library::mesh_normals(&positions, &indices)
            } else {
                let mut authored: Vec<_> = primitive
                    .normals
                    .iter()
                    .enumerate()
                    .map(|(index, &normal)| {
                        let matrix = skin_transforms
                            .as_ref()
                            .map_or(normal_transform, |skin| skin[index].inverse().transpose());
                        matrix
                            .transform_vector3(normal.into())
                            .normalize_or(Vec3::Y)
                    })
                    .collect();
                if moved.iter().any(|&moved| moved) {
                    let recomputed =
                        foreplay_persona::face_library::mesh_normals(&positions, &indices);
                    for triangle in indices.chunks_exact(3) {
                        if triangle.iter().any(|&vertex| moved[vertex as usize]) {
                            for &vertex in triangle {
                                let vertex = vertex as usize;
                                authored[vertex] = recomputed[vertex];
                            }
                        }
                    }
                }
                authored
            };
            let uvs = if primitive.uvs.len() == positions.len() {
                primitive.uvs.iter().copied().map(Into::into).collect()
            } else {
                vec![bevy_math::Vec2::ZERO; positions.len()]
            };
            let transforms = skin_transforms.as_deref();
            let tangents = if primitive.tangents.len() == positions.len() {
                primitive
                    .tangents
                    .iter()
                    .zip(&normals)
                    .enumerate()
                    .map(|(index, (v, n))| {
                        let matrix = transforms.map_or(transform, |skin| skin[index]);
                        let t = matrix.transform_vector3(Vec3::new(v[0], v[1], v[2]));
                        let t = (t - *n * n.dot(t)).normalize_or_zero();
                        let mirror = if matrix.determinant().is_sign_negative() {
                            -1.0
                        } else {
                            1.0
                        };
                        t.extend(v[3] * mirror).to_array()
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let mat_name = primitive
                .material_index
                .and_then(|i| asset.materials.get(i))
                .and_then(|m| m.name.as_deref())
                .unwrap_or_default();
            let names =
                format!("{} {mat_name}", node.name.as_deref().unwrap_or_default()).to_lowercase();
            let hair = ["hair", "groom", "lash", "brow"]
                .into_iter()
                .any(|role| names.contains(role))
                || primitive
                    .material_index
                    .and_then(|i| textures.get(i))
                    .is_some_and(|m| m.anisotropy_texture.is_some());
            source_primitives.push(PrimitiveId {
                node: node.index as u32,
                primitive: gltf_primitive.index() as u32,
            });
            meshes.push(PreviewMesh {
                positions,
                normals,
                indices,
                colors,
                tangents,
                hair,
                uvs,
                material: primitive.material_index,
                alpha_override: None,
                scene_morphs,
            });
        }
    }
    if meshes.is_empty() {
        return Err("No triangular meshes to preview in this GLB".into());
    }
    if let Some(contact_correction) = contact_correction {
        // Receipt cloth vertex order is global over the two Tina outfit meshes
        // (top then shorts), exactly the source-primitive order below.
        let cloth_meshes: Vec<usize> = source_primitives
            .iter()
            .enumerate()
            .filter_map(|(index, primitive)| {
                asset
                    .nodes
                    .get(primitive.node as usize)
                    .and_then(|node| node.name.as_deref())
                    .is_some_and(|name| name.starts_with("Tina"))
                    .then_some(index)
            })
            .collect();
        if cloth_meshes.is_empty() {
            return Err("G5-4 contact correction present but no cloth meshes found".into());
        }
        let mut cloth_positions: Vec<bevy_math::Vec3> = cloth_meshes
            .iter()
            .flat_map(|index| meshes[*index].positions.iter().copied())
            .collect();
        contact_correction
            .apply_to_cloth_vec3(&mut cloth_positions)
            .map_err(|error| error.to_string())?;
        let mut cursor = 0usize;
        for index in cloth_meshes {
            let count = meshes[index].positions.len();
            meshes[index].positions.copy_from_slice(&cloth_positions[cursor..cursor + count]);
            cursor += count;
        }
        report.details.push(format!(
            "G5-4 contact correction · applied {} cloth vertex offsets across {} cloth meshes ({} vertices)",
            contact_correction.cloth_offsets.len(),
            source_primitives.iter().filter(|p| asset.nodes.get(p.node as usize).and_then(|n| n.name.as_deref()).is_some_and(|name| name.starts_with("Tina"))).count(),
            cloth_positions.len()
        ));
    }
    if let Some(person) = scene_items {
        person.source_skins = asset.skins.len();
        person.source_clips = asset.animations.len();
        person.clip_names = asset
            .animations
            .iter()
            .map(|clip| clip.name.clone())
            .collect();
        let (min, max) = meshes.iter().flat_map(|mesh| &mesh.positions).fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(min, max), &point| (min.min(point), max.max(point)),
        );
        let center = (min + max) * 0.5;
        let height = max.y - min.y;
        if !height.is_finite() || height <= 1e-5 {
            return Err("Character has no usable upright height".into());
        }
        let imported = textures
            .iter()
            .zip(&asset.materials)
            .map(|(maps, material)| {
                let blended =
                    (material.alpha_mode == GlbAlphaMode::Blend).then_some(material.double_sided);
                maps.imported(blended)
            })
            .collect::<Vec<_>>();
        for mesh in meshes {
            let material = mesh.material.and_then(|index| asset.materials.get(index));
            let albedo = mesh
                .material
                .and_then(|index| textures.get(index))
                .and_then(|maps| maps.albedo.as_ref());
            let factor = material.map_or([1.0; 4], |mat| mat.base_color_factor);
            let sample = |uv: bevy_math::Vec2| {
                albedo.map_or([1.0; 4], |image| {
                    let x = (uv.x.clamp(0.0, 1.0) * (image.width() - 1) as f32).round() as u32;
                    let y = (uv.y.clamp(0.0, 1.0) * (image.height() - 1) as f32).round() as u32;
                    image.get_pixel(x, y).0.map(|byte| f32::from(byte) / 255.0)
                })
            };
            let vertices = mesh
                .positions
                .iter()
                .enumerate()
                .map(|(i, &point)| {
                    let rgba = sample(mesh.uvs[i]);
                    let tint = mesh.colors.get(i).copied().unwrap_or([1.0; 4]);
                    foreplay_render::HardwareVertex3D {
                        position: ((point - center) / height).to_array(),
                        normal: mesh.normals[i].to_array(),
                        uv: mesh.uvs[i].to_array(),
                        color: std::array::from_fn(|channel| {
                            if channel == 3 {
                                1.0
                            } else {
                                rgba[channel].powf(2.2) * factor[channel] * tint[channel]
                            }
                        }),
                        ..Default::default()
                    }
                })
                .collect();
            let opaque = material.is_none_or(|mat| mat.alpha_mode == GlbAlphaMode::Opaque);
            let indices = mesh
                .indices
                .chunks_exact(3)
                .filter(|tri| {
                    opaque
                        || sample(
                            (mesh.uvs[tri[0] as usize]
                                + mesh.uvs[tri[1] as usize]
                                + mesh.uvs[tri[2] as usize])
                                / 3.0,
                        )[3] >= 0.35
                })
                .flatten()
                .copied()
                .collect::<Vec<_>>();
            let source_blend_indices = material
                .is_some_and(|mat| mat.alpha_mode == GlbAlphaMode::Blend)
                .then_some(mesh.indices);
            if !indices.is_empty() || source_blend_indices.is_some() {
                let item = foreplay_render::HardwareDrawItem3D {
                    vertices,
                    indices,
                    model_matrix: Mat4::IDENTITY,
                    albedo_color: [1.0; 4],
                    roughness: material.map_or(0.65, |mat| mat.roughness_factor),
                    metallic: 0.0,
                    emission: [0.0; 3],
                    skin_palette_index: None,
                    cast_shadows: true,
                };
                let mut morphs = mesh.scene_morphs;
                for morph in &mut morphs {
                    person
                        .controls
                        .entry(morph.key.clone())
                        .or_insert_with(|| morph.control.clone());
                    for (_, delta) in &mut morph.deltas {
                        *delta /= height;
                    }
                }
                let material = mesh.material.and_then(|index| {
                    let maps = imported.get(index)?.as_ref()?;
                    let textures = &textures[index];
                    Some(SceneSourceMaterial {
                        maps: Arc::clone(maps),
                        color_factor: factor,
                        metallic_factor: if maps.roughness.is_some() {
                            textures.metallic_factor
                        } else {
                            0.0
                        },
                        vertex_colors: mesh.colors,
                    })
                });
                person.parts.push(ScenePersonPart {
                    fallback: item,
                    source_blend_indices,
                    morphs,
                    material,
                });
            }
        }
        if person.parts.is_empty() {
            return Err("Character has no visible triangles".into());
        }
        return Ok(nodes.unwrap_or_default());
    }
    report.details.push(format!(
        "GLB · {} meshes · {} skins · {} animation clips",
        asset.meshes.len(),
        asset.skins.len(),
        asset.animations.len()
    ));
    if !weights.is_empty() {
        let count: usize = weights.iter().map(|node| node.controls.len()).sum();
        report
            .details
            .push(format!("{count} editable morph weights"));
    }
    report
        .details
        .push("Preview with embedded source materials.".into());
    let eye_bounds = if neutral_eye_bounds.0.is_finite() {
        neutral_eye_bounds
    } else {
        meshes
            .iter()
            .filter(|mesh| {
                mesh.material
                    .and_then(|i| textures.get(i))
                    .is_some_and(|m| m.eye)
            })
            .flat_map(|mesh| &mesh.positions)
            .fold(neutral_eye_bounds, |(lo, hi), &p| {
                let p = inverse_turn.transform_point3(p);
                (lo.min(p), hi.max(p))
            })
    };
    let facial_pose = match (hair, performance) {
        (PersonaSourceHair::FacialPerformance { frame }, Some(pose)) => {
            let rendered = RenderedFacialPose::new(frame, pose, authored_smile);
            report
                .details
                .push(format!("Facial performance · {rendered}"));
            Some(rendered)
        }
        _ => None,
    };
    let recipe = match groom_override {
        Some(recipe) => recipe,
        None => GroomRecipe::read(&source)?,
    };
    report.loaded_groom = recipe.clone();
    let mut roots = GroomRoots::new(recipe);
    if groom_preview {
        let minimum_y = (eye_bounds.0.y + eye_bounds.1.y) * 0.5;
        // Restrict root projection to the authored skin above eye height.
        // Skip fitting when the source lacks a reliable scalp reference.
        if minimum_y.is_finite() {
            for (&id, mesh) in source_primitives.iter().zip(&meshes) {
                if is_groom_skin(mesh, &asset.materials) {
                    roots.surface(id, &mesh.positions, &mesh.indices, inverse_turn, minimum_y);
                }
            }
        }
    }
    let mut gpu_groom = PersonaGroomGpu::default();
    let mut volume_guides = Vec::new();
    let mut guide_count = 0;
    let mut bang_count = 0;
    let mut fringe_followers = 0;
    let mut contact_count = 0;
    for (&id, mesh) in source_primitives.iter().zip(&mut meshes) {
        let Some(index) = mesh.material else { continue };
        if !mesh.hair
            || asset.materials[index].alpha_mode != GlbAlphaMode::Blend
            || textures[index].anisotropy_texture.is_none()
        {
            continue;
        }
        report.groom_preview_available = authored_groom.is_none();
        if !groom_preview {
            continue;
        }
        let eye = (eye_bounds.0 + eye_bounds.1) * 0.5;
        let eye = if eye.is_finite() {
            eye
        } else {
            mesh.positions
                .iter()
                .copied()
                .max_by(|a, b| a.y.total_cmp(&b.y))
                .unwrap_or(Vec3::ZERO)
                - Vec3::Y * 0.125
                + Vec3::Z * 0.08
        };
        let eye_span = eye_bounds.1.x - eye_bounds.0.x;
        let eye_span = if eye_span.is_finite() && eye_span > 0.001 {
            eye_span
        } else {
            0.085
        };
        let baked = groom::generate(
            mesh,
            textures[index].albedo.as_ref().map(texture_data),
            (eye, eye_span),
            rig.as_ref(),
            turn_frame,
            &mut gpu_groom,
            id,
            &mut roots,
        );
        if baked.guide_count > 0 {
            mesh.colors = baked.backing_colors;
            // Only the root and fringe backing remains. Cull the fully covered
            // sheet segments from the transparent pass altogether.
            mesh.indices = mesh
                .indices
                .chunks_exact(3)
                .filter(|tri| tri.iter().any(|&v| mesh.colors[v as usize][3] > 0.003))
                .flatten()
                .copied()
                .collect();
        }
        if let Some(delta) = head_delta {
            for p in &mut mesh.positions {
                *p = delta.transform_point3(*p);
            }
            for n in &mut mesh.normals {
                *n = delta.transform_vector3(*n);
            }
            for t in &mut mesh.tangents {
                *t = delta
                    .transform_vector3(Vec3::new(t[0], t[1], t[2]))
                    .extend(t[3])
                    .to_array();
            }
        }
        volume_guides.extend(baked.volume_guides);
        guide_count += baked.guide_count;
        bang_count += baked.bangs;
        fringe_followers += baked.fringe_followers;
        contact_count += baked.contacts;
    }
    if groom_preview && guide_count > 0 {
        let mut painted = 0;
        let mut inner_shell = Vec::new();
        for mesh in &mut meshes {
            if is_groom_skin(mesh, &asset.materials) {
                painted += scalp::paint(mesh, inverse_turn, eye_bounds);
                inner_shell.extend(scalp::dense_interior(
                    mesh,
                    inverse_turn,
                    eye_bounds,
                    &gpu_groom.rows,
                ));
            }
        }
        if !inner_shell.is_empty() {
            let triangles = inner_shell
                .iter()
                .map(|mesh| mesh.indices.len() / 3)
                .sum::<usize>();
            report.details.push(format!(
                "Dense hair interior · {triangles} scalp-conforming triangles"
            ));
            meshes.extend(inner_shell);
        }
        if painted > 0 {
            let fill = groom::fill_temples(eye_bounds, rig.as_ref(), turn_frame, &mut gpu_groom);
            let crown = groom::blend_crown(eye_bounds, rig.as_ref(), turn_frame, &mut gpu_groom);
            report.details.push(format!(
                "Scalp undercoat · {painted} vertices · {fill} temple fill fibers"
            ));
            report
                .details
                .push(format!("Crown overlap · {crown} swept fibers"));
        }
    }
    if groom_preview {
        meshes.retain(|mesh| !mesh.indices.is_empty());
    }
    let skin_surfaces: Vec<_> = textures
        .iter_mut()
        .map(PreviewTextures::take_skin_surface)
        .collect();
    let submeshes: Vec<_> = meshes
        .iter()
        .map(|mesh| {
            let material = mesh.material.and_then(|index| asset.materials.get(index));
            let maps = mesh.material.and_then(|index| textures.get(index));
            let mode = mesh
                .alpha_override
                .unwrap_or_else(|| material.map_or(GlbAlphaMode::Opaque, |mat| mat.alpha_mode));
            let alpha_cutoff = match mode {
                GlbAlphaMode::Opaque => 0.0,
                GlbAlphaMode::Mask { cutoff } => cutoff,
                GlbAlphaMode::Blend if hair == PersonaSourceHair::LegacyCutout => 0.10,
                GlbAlphaMode::Blend => 0.0,
            };
            PersonaCharacterSubmesh {
                mesh: PersonaMeshInput {
                    positions: &mesh.positions,
                    normals: &mesh.normals,
                    uvs: &mesh.uvs,
                    indices: &mesh.indices,
                    albedo_rgba: maps.and_then(|maps| maps.albedo.as_ref()).map(texture_data),
                    normal_rgba: maps.and_then(|maps| maps.normal.as_ref()).map(texture_data),
                    srmf_rgba: mesh
                        .material
                        .and_then(|index| skin_surfaces.get(index)?.as_ref())
                        .map(texture_data),
                    authored_skin: None,
                },
                base_color_tint: material.map_or([1.0; 4], |mat| mat.base_color_factor),
                alpha_cutoff,
                is_hair_or_eyelash: if hair == PersonaSourceHair::LegacyCutout {
                    mode != GlbAlphaMode::Opaque
                } else {
                    mesh.hair
                },
                is_eye: maps.is_some_and(|maps| maps.eye),
            }
        })
        .collect();
    static GPU: OnceLock<WgpuRenderDevice> = OnceLock::new();
    let gpu = GPU.get_or_init(WgpuRenderDevice::new_or_fallback);
    let mut dispatch = PersonaGpuFrameDispatch::from_persona(
        &SkinComplexionParams::default(),
        foreplay_persona::PersonaLodTier::HeroLod0,
        &[],
        &[],
    );
    if let Some(authored_groom) = authored_groom {
        let scalp =
            &meshes[authored_scalp.ok_or("Missing authored LOD0 head for groom")?].positions;
        let strand_budget = resolved_authored_strand_budget(strand_budget);
        let mut strands = authored_groom
            .strands_at_pose(scalp, strand_budget)
            .map_err(|error| error.to_string())?;
        if let Some(contact_correction) = contact_correction {
            let (hair_applied, roots_applied) = contact_correction
                .apply_to_sampled_strands(&mut strands, authored_groom.curve_count())
                .map_err(|error| error.to_string())?;
            report.details.push(format!(
                "G5-4 contact correction · applied {hair_applied} hair point offsets + {roots_applied} root offsets to {} rendered strands (budget {strand_budget}, receipt sampled-1000 basis)",
                strands.len()
            ));
        }
        // Round-64 G5-2: optional dump of the Studio-authored-groom seat strands
        // (same vec used for the hero upload) for offline card baking.
        if let Ok(dump) = std::env::var("FOREPLAY_G5_DUMP_STRANDS") {
            let bytes = serde_json::to_vec(&strands).map_err(|error| error.to_string())?;
            std::fs::write(&dump, bytes).map_err(|error| error.to_string())?;
            report.details.push(format!(
                "G5 Studio authored-groom strand dump · {} strands → {dump}",
                strands.len()
            ));
        }
        let count = strands.len();
        report.details.push(format!(
            "Authored groom · {count} rendered curves · {} packed · {} pinned roots",
            authored_groom.curve_count(),
            authored_groom.root_count()
        ));
        // The Studio hero pass packs two Catmull-Rom sub-segments per source edge
        // into `HeroStrandSegmentGpu`. Keep the budget receipt next to the
        // render log so it can be read without guessing from the PNG.
        let hero_subdivisions = hair_look.hero_subdivisions.unwrap_or(2).clamp(1, 4) as usize;
        let edges: usize = strands
            .iter()
            .map(|strand| strand.control_points.len())
            .sum();
        let segments = edges.saturating_mul(hero_subdivisions);
        let segment_bytes = segments * std::mem::size_of::<foreplay_render::HeroStrandSegmentGpu>();
        let capacity_bytes = segments.next_power_of_two().max(16)
            * std::mem::size_of::<foreplay_render::HeroStrandSegmentGpu>();
        report.details.push(format!(
            "Authored groom segments · {segments} packed segments · {segment_bytes} bytes · {capacity_bytes} capacity bytes"
        ));
        // H06: the hero strand pass already samples a 3D density volume for
        // Beer-Lambert self-shadowing (`sample_hair_self_shadow`), but the
        // authored-groom preview used to pass `None` and therefore never
        // uploaded density. Build the real volume from the rendered curves;
        // an empty strand list (budget 0) stays the groomless reference.
        let volume = if !hair_self_shadow || strands.is_empty() {
            None
        } else {
            let started = std::time::Instant::now();
            let volume = foreplay_persona::HairVolumeVoxelGrid::from_strands(
                &strands,
                [32, 32, 32],
                0.016,
                2.0,
                0.0,
            );
            report.details.push(format!(
                "Authored groom volume · 32x32x32 · max density {:.3} · {:.1} ms",
                volume.max_density,
                started.elapsed().as_secs_f64() * 1000.0
            ));
            Some(volume)
        };
        // H02: optional per-vertex source colour (linear RGB f32x3, source vertex
        // order, the same array the PGDRAW mean tint was derived from). Requires the
        // full curve set so the flat array maps 1:1 to `strands_at_pose` output.
        let vertex_tints = if let Some(colour_path) = hair_vertex_colours {
            if count != authored_groom.curve_count() {
                return Err(format!(
                    "hair vertex colours need the full curve set: {count} rendered of {} packed; pass --strand-budget {}",
                    authored_groom.curve_count(),
                    authored_groom.curve_count()
                ));
            }
            let raw = fs::read(colour_path)
                .map_err(|error| format!("hair vertex colour file: {error}"))?;
            let point_count: usize = strands
                .iter()
                .map(|strand| strand.control_points.len() + 1)
                .sum();
            if raw.len() != point_count * 12 {
                return Err(format!(
                    "hair vertex colour file has {} bytes, expected {} (3 × f32 × {point_count} points)",
                    raw.len(),
                    point_count * 12
                ));
            }
            let mut tints = Vec::with_capacity(strands.len());
            let mut cursor = 0usize;
            for strand in &strands {
                let points = strand.control_points.len() + 1;
                let mut strand_tints = Vec::with_capacity(points);
                for _ in 0..points {
                    let offset = cursor * 12;
                    let x = f32::from_le_bytes(raw[offset..offset + 4].try_into().unwrap());
                    let y = f32::from_le_bytes(raw[offset + 4..offset + 8].try_into().unwrap());
                    let z = f32::from_le_bytes(raw[offset + 8..offset + 12].try_into().unwrap());
                    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
                        return Err(format!("non-finite hair vertex colour at point {cursor}"));
                    }
                    strand_tints.push(Vec3::new(x, y, z));
                    cursor += 1;
                }
                tints.push(strand_tints);
            }
            report.details.push(format!(
                "Authored groom vertex colour · {point_count} points from {}",
                colour_path.display()
            ));
            Some(tints)
        } else {
            None
        };
        // Round 13: the authored-groom look default lives in
        // foreplay_persona::authored_groom::AuthoredGroomLook and is shared
        // with the portable Player runtime. Default = ROUND14 (redness 0.60 +
        // tint 1/0.85/0.72 over the Round-12 roughness 0.55/0.75);
        // `--hair-round12-look` restores Round 12; `--hair-legacy-look` the
        // Round 9/10 hair-card sheen defaults.
        let authored_look = foreplay_persona::authored_groom::AuthoredGroomLook::default();
        // Round 14 hue calibration: an optional linear-RGB tint multiplier on
        // the per-strand tint (default [1,1,1] = unchanged). The per-vertex
        // colour path bypasses strand tints, so tint does not apply there.
        let look_tint_rgb = hair_look.tint_rgb.unwrap_or(authored_look.tint_rgb);
        if look_tint_rgb != [1.0, 1.0, 1.0] {
            foreplay_persona::authored_groom::AuthoredGroomLook {
                tint_rgb: look_tint_rgb,
                ..authored_look
            }
            .tint_strands(&mut strands);
        }
        let h06_mean_tint = if strands.is_empty() {
            None
        } else {
            Some(
                strands
                    .iter()
                    .fold(bevy_math::Vec3::ZERO, |acc, strand| acc + strand.tint)
                    / strands.len() as f32,
            )
        };
        dispatch = dispatch
            .with_hair_appearance(
                [1.0; 3],
                authored_look.melanin,
                authored_look.pheomelanin_redness,
            )
            .with_hero_strands(strands, volume);
        dispatch.hero_strand_vertex_tints = vertex_tints;
        // Round-62 G5-2 opt-in derived-card capture (env only; default unchanged).
        if let Ok(cards_path) = std::env::var("FOREPLAY_G5_CARDS_GEOMETRY") {
            let json = std::fs::read_to_string(&cards_path).map_err(|error| error.to_string())?;
            let atlas: foreplay_persona::HairCardAtlas =
                serde_json::from_str(&json).map_err(|error| error.to_string())?;
            dispatch.hair_card_count = atlas.quads.len() as u32;
            dispatch.hair_cards =
                foreplay_render::PersonaGpuFrameDispatch::pack_hair_card_quads(&atlas.quads);
            dispatch.hair_atlas_dims = [atlas.atlas_cols, atlas.atlas_rows];
            if let Ok(tex_path) = std::env::var("FOREPLAY_G5_CARDS_ATLAS") {
                let bytes = std::fs::read(&tex_path).map_err(|error| error.to_string())?;
                dispatch.hair_texture_atlas = Some((bytes, 1024, 1024));
            }
            if std::env::var("FOREPLAY_G5_CARDS_ONLY").ok().as_deref() == Some("1") {
                dispatch.hero_strands.clear();
                dispatch.hero_strand_vertex_tints = None;
                dispatch.hero_groom = None;
            }
            if let Ok(v) = std::env::var("FOREPLAY_G5_CARDS_SPEC")
                && let Ok(v) = v.parse::<f32>()
            {
                dispatch.hair_sheen.dual_lobe_gain = v.max(0.0);
            }
            if let Ok(v) = std::env::var("FOREPLAY_G5_CARDS_MELANIN")
                && let Ok(v) = v.parse::<f32>()
            {
                dispatch.hair_sheen.melanin = v.clamp(0.0, 1.0);
            }
            report.details.push(format!(
                "G5 derived cards attached · {} quads · atlas {}x{} (env FOREPLAY_G5_CARDS_GEOMETRY)",
                atlas.quads.len(), atlas.atlas_cols, atlas.atlas_rows
            ));
        }
        dispatch.hair_sheen.melanin = authored_look.melanin;
        dispatch.hair_sheen.roughness_longitudinal = authored_look.roughness_longitudinal;
        dispatch.hair_sheen.roughness_azimuthal = authored_look.roughness_azimuthal;
        dispatch.hair_sheen.shift_angle_rad = authored_look.cuticle_tilt_rad;
        dispatch.hair_sheen.dual_lobe_gain = authored_look.specular_scale;
        // H19: explicit look overrides.
        if let Some(v) = hair_look.melanin {
            dispatch.hair_sheen.melanin = v.clamp(0.0, 1.0);
        }
        if let Some(v) = hair_look.pheomelanin_redness {
            dispatch.hair_redness = v.clamp(0.0, 1.0);
        }
        if let Some(v) = hair_look.roughness_longitudinal {
            dispatch.hair_sheen.roughness_longitudinal = v.clamp(0.03, 1.0);
        }
        if let Some(v) = hair_look.roughness_azimuthal {
            dispatch.hair_sheen.roughness_azimuthal = v.clamp(0.03, 1.0);
        }
        if let Some(v) = hair_look.cuticle_tilt_rad {
            dispatch.hair_sheen.shift_angle_rad = v.clamp(-0.35, 0.35);
        }
        if let Some(v) = hair_look.dual_lobe_gain {
            dispatch.hair_sheen.dual_lobe_gain = v.max(0.0);
        }
        // Round-66 G5-2: card-only shading env overrides (after H19 so they win).
        if std::env::var("FOREPLAY_G5_CARDS_GEOMETRY").is_ok() {
            if let Ok(v) = std::env::var("FOREPLAY_G5_CARDS_SPEC")
                && let Ok(v) = v.parse::<f32>()
            {
                dispatch.hair_sheen.dual_lobe_gain = v.max(0.0);
            }
            if let Ok(v) = std::env::var("FOREPLAY_G5_CARDS_MELANIN")
                && let Ok(v) = v.parse::<f32>()
            {
                dispatch.hair_sheen.melanin = v.clamp(0.0, 1.0);
            }
        }
        dispatch.hair_dual_scatter_scale = hair_look
            .dual_scatter_scale
            .unwrap_or(authored_look.dual_scatter_scale)
            .max(0.0);
        // Round 17 H06: full-strength self-shadow plus the calibrated
        // energy-conserving diffuse fill (3.0) by default when
        // `--hair-self-shadow` is on; `--hair-look shadow_fill=0.0` restores
        // the Round-10/15 full-strength H06 that failed the spec gate.
        dispatch.hero_strand_subdivisions = hero_subdivisions as u32;
        dispatch.hero_shadow_strength = hair_look.shadow_strength.unwrap_or(1.0).clamp(0.0, 1.0);
        // Round 20: source-tint-derived H06 fill. `r = tint_saturation / ref`
        // (HS V saturation of the mean tint after tint_strands); then
        // chroma retention c = 1/r and fill = 3 * r^0.75. Wavy has r = 1
        // (the Round-17 fill 3 / chroma 1 state); the bun tint is ~3.13x
        // more saturated -> fill ~6.98, c ~0.319. Enabled by default for
        // --hair-self-shadow when neither manual shadow_fill nor
        // shadow_fill_chroma is supplied.
        let h06_normalize = hair_look.shadow_normalize.map(|v| v > 0.5).unwrap_or(
            hair_self_shadow
                && hair_look.shadow_fill.is_none()
                && hair_look.shadow_fill_chroma.is_none(),
        );
        let mut shadow_fill =
            hair_look
                .shadow_fill
                .unwrap_or(if hair_self_shadow { 3.0 } else { 0.0 });
        let mut shadow_chroma = hair_look.shadow_fill_chroma.unwrap_or(1.0).clamp(0.0, 1.0);
        if let Some(mean) = h06_mean_tint.filter(|_| h06_normalize && hair_self_shadow) {
            let (derived_fill, derived_chroma) =
                foreplay_persona::authored_groom::h06_shadow_normalization(mean);
            shadow_fill = derived_fill;
            shadow_chroma = derived_chroma;
            report.details.push(format!(
                "Authored hair shadow normalise · mean tint {:.4}/{:.4}/{:.4} · fill {:.3} · chroma {:.3}",
                mean.x, mean.y, mean.z, shadow_fill, shadow_chroma
            ));
        }
        if let Some(v) = hair_look.shadow_fill {
            shadow_fill = v;
        }
        if let Some(v) = hair_look.shadow_fill_chroma {
            shadow_chroma = v;
        }
        dispatch.hero_shadow_fill = shadow_fill.max(0.0);
        dispatch.hero_shadow_fill_chroma = shadow_chroma.clamp(0.0, 1.0);
        report.details.push(format!(
            "Authored hair look · melanin {:.4} · redness {:.4} · rough_long {:.4} · rough_az {:.4} · tilt {:.4} · gain {:.4} · tint {:.3}/{:.3}/{:.3} · dual {:.3}",
            dispatch.hair_sheen.melanin,
            dispatch.hair_redness,
            dispatch.hair_sheen.roughness_longitudinal,
            dispatch.hair_sheen.roughness_azimuthal,
            dispatch.hair_sheen.shift_angle_rad,
            dispatch.hair_sheen.dual_lobe_gain,
            look_tint_rgb[0],
            look_tint_rgb[1],
            look_tint_rgb[2],
            dispatch.hair_dual_scatter_scale,
        ));
        dispatch.hero_strand_radii_m = [0.00001, 0.00025];
        dispatch.lod_budget.max_hair_strands =
            dispatch.lod_budget.max_hair_strands.max(count as u32);
    }
    let bounds = focus_head.then(|| {
        let (low, high) = head_framing(&submeshes, eye_bounds);
        if authored_groom.is_some() && angle != PersonaSourceAngle::Front {
            let (lo, hi) = dispatch
                .hero_strands
                .iter()
                .flat_map(|strand| std::iter::once(&strand.root_pos).chain(&strand.control_points))
                .fold((low, high), |(lo, hi), &point| {
                    (lo.min(point), hi.max(point))
                });
            let margin = (hi - lo) * 0.035;
            (lo - margin, hi + margin)
        } else if turn_frame.is_some()
            && (performance.is_none() || angle == PersonaSourceAngle::Studio)
        {
            let span = high - low;
            (
                low - span * Vec3::new(0.23, 0.37, 0.19),
                high + span * Vec3::new(0.23, 0.02, 0.19),
            )
        } else {
            (low, high)
        }
    });
    let colors = meshes
        .iter()
        .map(|mesh| mesh.colors.as_slice())
        .collect::<Vec<_>>();
    let surfaces: Vec<_> = meshes
        .iter()
        .map(|mesh| {
            let material = mesh.material.and_then(|i| asset.materials.get(i));
            let textures = mesh.material.and_then(|i| textures.get(i));
            let mode = mesh
                .alpha_override
                .unwrap_or_else(|| material.map_or(GlbAlphaMode::Opaque, |mat| mat.alpha_mode));
            PersonaImportedSurface {
                alpha_blend: mode == GlbAlphaMode::Blend,
                double_sided: mesh.alpha_override.is_none()
                    && material.is_none_or(|m| m.double_sided),
                roughness: if mesh.alpha_override.is_some() {
                    0.85
                } else {
                    material.map_or(0.6, |m| m.roughness_factor)
                },
                tangents: &mesh.tangents,
                anisotropy: textures.map_or([0.0; 2], |m| m.anisotropy),
                anisotropy_rgba: textures
                    .and_then(|m| m.anisotropy_texture.as_ref())
                    .map(texture_data),
            }
        })
        .collect();
    if authored_groom.is_none() && hair == PersonaSourceHair::StrandDetail {
        let strands: Vec<_> = meshes
            .iter()
            .zip(&surfaces)
            .filter(|(mesh, surface)| mesh.hair && surface.anisotropy_rgba.is_some())
            .flat_map(|(mesh, _)| strand_preview(mesh))
            .take(2300)
            .collect();
        if strands.is_empty() {
            return Err(
                "This preview needs a textured hair-card groom with longitudinal UV rows".into(),
            );
        }
        report.details.push(format!(
            "{} Persona detail strands sampled from card geometry",
            strands.len()
        ));
        let volume = foreplay_persona::HairVolumeVoxelGrid::from_strands(
            &strands,
            [24, 28, 24],
            0.012,
            1.1,
            2.8,
        );
        dispatch = dispatch.with_hero_strands(strands, Some(volume));
        dispatch.hero_strand_radii_m = [0.000010, 0.000031];
        dispatch.hair_sheen.melanin = 0.08;
        dispatch.hair_redness = 0.05;
        dispatch.hair_sheen.roughness_longitudinal = 0.38;
        dispatch.hair_sheen.roughness_azimuthal = 0.48;
        dispatch.hair_sheen.dual_lobe_gain = 0.21;
    }
    if groom_preview {
        if gpu_groom.followers.is_empty() {
            return Err(
                "This groom preview needs a textured hair-card mesh with longitudinal UV rows"
                    .into(),
            );
        }
        report.details.push(format!(
            "{guide_count} guides ({bang_count} fringe) · {} GPU followers ({fringe_followers} fringe) · {} GPU segments · {contact_count} projected body contacts",
            gpu_groom.followers.len(), gpu_groom.segment_count(),
        ));
        report.details.push(format!(
            "{} bytes of guide rows and follower recipes staged",
            gpu_groom.rows.len() * std::mem::size_of::<GroomGuideRowGpu>()
                + gpu_groom.followers.len() * std::mem::size_of::<GroomFollowerGpu>()
        ));
        let mut volume = foreplay_persona::HairVolumeVoxelGrid::from_strands(
            &volume_guides,
            [28, 32, 28],
            0.016,
            2.0,
            0.0,
        );
        // This is the rendering density for a preview, independent of solver pressure.
        let attenuation = 0.40;
        for density in &mut volume.density {
            *density *= attenuation;
        }
        volume.max_density *= attenuation;
        if let Some(rig) = &rig {
            gpu_groom.colliders = rig.gpu_colliders();
        }
        dispatch.hero_groom = Some(gpu_groom);
        dispatch.hero_hair_voxel_grid = Some(volume);
        dispatch.hero_strand_radii_m = [0.00002, 0.00068];
        dispatch.hero_strand_dense_groom = true;
        dispatch.hair_sheen.melanin = 0.020;
        dispatch.hair_redness = 0.025;
        dispatch.hair_sheen.roughness_longitudinal = 0.41;
        dispatch.hair_sheen.roughness_azimuthal = 0.53;
        dispatch.hair_sheen.dual_lobe_gain = 0.23;
    }
    let view = match angle {
        PersonaSourceAngle::Studio => [18.0, 4.0],
        PersonaSourceAngle::Front => [0.0, 0.0],
        PersonaSourceAngle::Profile => [90.0, 0.0],
    };
    let render_started = std::time::Instant::now();
    let rgba = if hair == PersonaSourceHair::LegacyCutout {
        gpu.render_persona_character_view_rgba(
            &dispatch,
            &submeshes,
            [PREVIEW_SIZE; 2],
            view,
            bounds,
            &colors,
        )?
    } else {
        gpu.render_persona_imported_view_rgba(
            &dispatch,
            &submeshes,
            [PREVIEW_SIZE; 2],
            view,
            bounds,
            &colors,
            &surfaces,
        )?
    };
    report.details.push(format!(
        "Preview capture · {:.1} ms",
        render_started.elapsed().as_secs_f64() * 1000.0
    ));
    let groom = groom_preview.then(|| roots.finish());
    if let Some(receipt) = &groom {
        report.details.push(receipt.to_string());
    }
    report.preview = Some(SourcePreview {
        rgba,
        facial_pose,
        groom,
    });
    Ok(nodes.unwrap_or_default())
}

fn is_groom_skin(mesh: &PreviewMesh, materials: &[foreplay_assets::glb::GlbMaterial]) -> bool {
    !mesh.hair
        && mesh
            .material
            .and_then(|i| materials.get(i))
            .is_some_and(|material| {
                material.alpha_mode == GlbAlphaMode::Opaque
                    && material.name.as_deref().is_some_and(|name| {
                        [
                            "character surface",
                            "skin",
                            "face skin",
                            "head skin",
                            "body skin",
                        ]
                        .iter()
                        .any(|skin| name.eq_ignore_ascii_case(skin))
                    })
            })
}

fn head_framing(
    submeshes: &[PersonaCharacterSubmesh<'_>],
    (eye_min, eye_max): (Vec3, Vec3),
) -> (Vec3, Vec3) {
    let bounds = |eye_only: bool| {
        submeshes
            .iter()
            .filter(|mesh| !eye_only || mesh.is_eye)
            .flat_map(|mesh| mesh.mesh.positions)
            .fold(
                (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                |(min, max), &point| (min.min(point), max.max(point)),
            )
    };
    let (min, max) = bounds(false);
    let height = (max.y - min.y).max(0.001);
    let eye_center = (eye_min + eye_max) * 0.5;
    if eye_center.is_finite() {
        let eye_span = eye_max.x - eye_min.x;
        let radius = (eye_span * 1.6).max(height * 0.075);
        let center = eye_center + Vec3::new(0.0, 0.0, -radius * 0.45);
        return (center - Vec3::splat(radius), center + Vec3::splat(radius));
    }
    let bottom = max.y - height * 0.20;
    submeshes
        .iter()
        .flat_map(|mesh| mesh.mesh.positions)
        .filter(|point| point.y >= bottom)
        .fold(
            (
                Vec3::new(f32::INFINITY, bottom, f32::INFINITY),
                Vec3::splat(f32::NEG_INFINITY),
            ),
            |(min, max), &point| (min.min(point), max.max(point)),
        )
}

fn resolve_posed_world_matrix(
    nodes: &[foreplay_assets::glb::GlbNode],
    trs: &[([f32; 3], [f32; 4], [f32; 3])],
    idx: usize,
    cache: &mut [Option<Mat4>],
    visiting: &mut [bool],
) -> Mat4 {
    if let Some(mat) = cache[idx] {
        return mat;
    }
    let (translation, rotation, scale) = trs[idx];
    let local = Mat4::from_scale_rotation_translation(
        Vec3::from_array(scale),
        Quat::from_array(rotation).normalize(),
        Vec3::from_array(translation),
    );
    if visiting[idx] {
        return local;
    }
    visiting[idx] = true;
    let world = match nodes[idx].parent {
        Some(parent_idx) if parent_idx < nodes.len() => {
            resolve_posed_world_matrix(nodes, trs, parent_idx, cache, visiting) * local
        }
        _ => local,
    };
    visiting[idx] = false;
    cache[idx] = Some(world);
    world
}

/// Round-45 bounded pose path: samples one authored source-GLB animation clip
/// at `time` using linear/step keyframe interpolation (the same rules as the
/// Player's portable-persona pose sampler) and returns posed node world
/// matrices. Used only by `PersonaSourceHair::VolumetricGroomClip`.
fn sample_glb_clip_world(
    asset: &foreplay_assets::glb::LoadedGlbAsset,
    clip_name: &str,
    time: f32,
) -> Result<Vec<Mat4>, String> {
    let clip = asset
        .animations
        .iter()
        .find(|clip| clip.name == clip_name)
        .ok_or_else(|| format!("GLB has no clip named '{clip_name}'"))?;
    if clip.duration <= 0.0 || !clip.duration.is_finite() {
        return Err(format!("clip '{clip_name}' has no valid duration"));
    }
    let time = time.clamp(0.0, clip.duration);
    // Extract only the POD local TRS transforms; borrow topology (`parent`) directly from
    // `&asset.nodes` instead of cloning every `GlbNode` (names + child Vecs).
    let mut trs: Vec<([f32; 3], [f32; 4], [f32; 3])> = asset
        .nodes
        .iter()
        .map(|node| (node.translation, node.rotation, node.scale))
        .collect();
    for track in &clip.tracks {
        let times = &track.timestamps;
        if track.target_node >= trs.len() || times.is_empty() {
            return Err(format!("clip '{clip_name}' has unusable keyframes"));
        }
        let right = times.partition_point(|key| *key <= time);
        let (left, right_index, fraction) = if right == 0 {
            (0, 0, 0.0_f32)
        } else {
            let left = right - 1;
            if right == times.len() || track.interpolation == GlbInterpolation::Step {
                (left, left, 0.0_f32)
            } else {
                (
                    left,
                    right,
                    (time - times[left]) / (times[right] - times[left]),
                )
            }
        };
        let (translation, rotation, scale) = &mut trs[track.target_node];
        match &track.values {
            GlbTrackValues::Translations(values) => {
                if right_index >= values.len() || left >= values.len() {
                    return Err(format!("clip '{clip_name}' translation keyframes mismatch"));
                }
                let a = Vec3::from_array(values[left]);
                let b = Vec3::from_array(values[right_index]);
                *translation = a.lerp(b, fraction).to_array();
            }
            GlbTrackValues::Scales(values) => {
                if right_index >= values.len() || left >= values.len() {
                    return Err(format!("clip '{clip_name}' scale keyframes mismatch"));
                }
                let a = Vec3::from_array(values[left]);
                let b = Vec3::from_array(values[right_index]);
                *scale = a.lerp(b, fraction).to_array();
            }
            GlbTrackValues::Rotations(values) => {
                if right_index >= values.len() || left >= values.len() {
                    return Err(format!("clip '{clip_name}' rotation keyframes mismatch"));
                }
                let a = Quat::from_array(values[left]).normalize();
                let b = Quat::from_array(values[right_index]).normalize();
                *rotation = a.slerp(b, fraction).to_array();
            }
            GlbTrackValues::MorphWeights(_) => {
                return Err(format!(
                    "clip '{clip_name}' animates morph weights; not used by the pose path"
                ));
            }
        }
    }
    let mut cache: Vec<Option<Mat4>> = vec![None; trs.len()];
    let mut visiting = vec![false; trs.len()];
    for idx in 0..trs.len() {
        resolve_posed_world_matrix(&asset.nodes, &trs, idx, &mut cache, &mut visiting);
    }
    Ok(cache
        .into_iter()
        .map(|m| m.unwrap_or(Mat4::IDENTITY))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_strand_budget_defaults_to_the_studio_preview_and_honours_overrides() {
        assert_eq!(
            resolved_authored_strand_budget(None),
            foreplay_persona::authored_groom::AUTHORED_GROOM_ALL_CURVES
        );
        assert_eq!(resolved_authored_strand_budget(None), usize::MAX);
        assert_eq!(resolved_authored_strand_budget(Some(0)), 0);
        assert_eq!(resolved_authored_strand_budget(Some(68_005)), 68_005);
    }

    #[test]
    fn sample_glb_clip_world_resolves_hierarchy_without_cloning_nodes() {
        use foreplay_assets::glb::{
            GlbAnimationClip, GlbAnimationProperty, GlbAnimationTrack, GlbNode, LoadedGlbAsset,
        };

        let asset = LoadedGlbAsset {
            default_scene: None,
            scenes: Vec::new(),
            nodes: vec![
                GlbNode {
                    index: 0,
                    name: Some("Root".into()),
                    parent: None,
                    children: vec![1],
                    translation: [1.0, 0.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
                GlbNode {
                    index: 1,
                    name: Some("Head".into()),
                    parent: Some(0),
                    children: Vec::new(),
                    translation: [0.0, 2.0, 0.0],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0, 1.0, 1.0],
                    mesh_index: None,
                    skin_index: None,
                    camera_index: None,
                },
            ],
            meshes: Vec::new(),
            materials: Vec::new(),
            skins: Vec::new(),
            animations: vec![GlbAnimationClip {
                name: "nod".into(),
                duration: 1.0,
                tracks: vec![
                    GlbAnimationTrack {
                        target_node: 0,
                        property: GlbAnimationProperty::Translation,
                        interpolation: GlbInterpolation::Linear,
                        timestamps: vec![0.0, 1.0],
                        values: GlbTrackValues::Translations(vec![
                            [1.0, 0.0, 0.0],
                            [3.0, 0.0, 0.0],
                        ]),
                    },
                    GlbAnimationTrack {
                        target_node: 1,
                        property: GlbAnimationProperty::Scale,
                        interpolation: GlbInterpolation::Step,
                        timestamps: vec![0.0, 1.0],
                        values: GlbTrackValues::Scales(vec![[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]]),
                    },
                ],
            }],
        };

        let world = sample_glb_clip_world(&asset, "nod", 0.5).expect("clip samples");
        assert_eq!(world.len(), 2);
        let expected_root = Mat4::from_translation(Vec3::new(2.0, 0.0, 0.0));
        let expected_head = expected_root
            * Mat4::from_scale_rotation_translation(
                Vec3::splat(2.0),
                Quat::IDENTITY,
                Vec3::new(0.0, 2.0, 0.0),
            );
        assert!(world[0].abs_diff_eq(expected_root, 1e-5));
        assert!(world[1].abs_diff_eq(expected_head, 1e-5));
    }

    #[test]
    #[ignore = "requires the local original Petite 01 export"]
    fn sandbox_keeps_the_original_petite_hair_and_brow_cards() {
        let path = std::env::var_os("FOREPLAY_PETITE_FIXTURE").unwrap();
        let person = load_scene_person(Path::new(&path)).unwrap();
        let fallback = person.draw(Mat4::IDENTITY, &BTreeMap::new());
        let textured = person.draw_textured(Mat4::IDENTITY, &BTreeMap::new());
        let mut blended_counts = Vec::new();
        for ((part, fallback), (item, maps)) in person.parts.iter().zip(fallback).zip(textured) {
            if let Some(source_indices) = &part.source_blend_indices {
                assert_eq!(item.indices, *source_indices);
                assert!(!item.cast_shadows);
                assert!(maps.is_some_and(|maps| maps.albedo.is_some()));
                assert!(fallback.indices.len() <= item.indices.len());
                blended_counts.push(item.indices.len() / 3);
            } else {
                assert_eq!(item.indices, fallback.indices);
                assert_eq!(item.cast_shadows, fallback.cast_shadows);
            }
        }
        assert!(blended_counts.contains(&30_794), "{blended_counts:?}");
        assert!(blended_counts.contains(&14_976), "{blended_counts:?}");
    }

    #[test]
    #[ignore = "requires local commercial DCC or reference-character package fixtures and native GPU"]
    fn native_metahuman_dcc_previews_and_saves_facial_targets() {
        let source = std::env::var_os("FOREPLAY_METAHUMAN_DCC_FIXTURE").unwrap();
        let output =
            std::path::PathBuf::from(std::env::var_os("FOREPLAY_METAHUMAN_DCC_OUTPUT").unwrap());
        let front = PersonaSourceAngle::Front;
        let neutral = inspect(Path::new(&source), front, true).unwrap();
        assert!(neutral.details.iter().any(|line| {
            line.contains("DCC package preview") || line.contains("Package DNA preview")
        }));
        let original_pixels = neutral.preview.unwrap().rgba;
        let mut edited = neutral.editable_glb.unwrap();
        let mut found = 0;
        for control in edited.nodes.iter_mut().flat_map(|node| &mut node.controls) {
            if control.name == "Jaw open" {
                control.weight = 0.8;
                found += 1;
            }
        }
        assert!(found > 0);
        let posed_pixels = edited.render_job(front, true, PersonaSourceHair::Cards)()
            .unwrap()
            .rgba;
        assert_ne!(original_pixels, posed_pixels);
        edited.save_as(&output).unwrap();
        let reopened = inspect(&output, front, true).unwrap();
        assert_eq!(reopened.preview.unwrap().rgba, posed_pixels);
        let reopened_asset = reopened.editable_glb.unwrap();
        let weights = reopened_asset
            .nodes
            .iter()
            .flat_map(|node| &node.controls)
            .filter(|control| control.name == "Jaw open")
            .map(|control| control.weight);
        assert!(weights.eq(std::iter::repeat_n(0.8, found)));
    }

    #[test]
    #[ignore = "requires a local textured character GLB and native GPU"]
    fn native_groom_recipe_reopens_with_the_same_guide_roots() {
        let input = std::env::var_os("FOREPLAY_GROOM_FIXTURE").unwrap();
        let out = std::path::PathBuf::from(std::env::var_os("FOREPLAY_GROOM_CAPTURE").unwrap());
        std::fs::create_dir_all(&out).unwrap();
        let inspect = |path: &Path, frame| {
            inspect_with_hair(
                path,
                PersonaSourceAngle::Profile,
                true,
                PersonaSourceHair::VolumetricGroom { frame: Some(frame) },
                None,
                false,
                None,
                crate::persona_studio::PersonaSourceHairLook::default(),
            )
            .unwrap()
        };
        let save_png = |name, preview: &SourcePreview| {
            image::save_buffer(
                out.join(name),
                &preview.rgba,
                PREVIEW_SIZE,
                PREVIEW_SIZE,
                image::ColorType::Rgba8,
            )
            .unwrap()
        };

        let source = inspect(Path::new(&input), 8);
        let original = source.preview.unwrap();
        assert!(original.groom.as_ref().unwrap().fitted > 0);
        save_png("Petite-original-profile.png", &original);
        let mut asset = source.editable_glb.unwrap();
        asset.groom.fringe_density = 0.65;
        asset.groom.body_density = 0.85;
        let edited = asset.render_job(
            PersonaSourceAngle::Profile,
            true,
            PersonaSourceHair::VolumetricGroom { frame: Some(8) },
        )()
        .unwrap();
        assert_ne!(original.rgba, edited.rgba);
        let edited_receipt = edited.groom.as_ref().unwrap();
        assert_eq!(edited_receipt.fitted, 0);
        assert_eq!(
            edited_receipt.restored,
            original.groom.as_ref().unwrap().fitted
        );
        let output = out.join("Petite-editable-groom.glb");
        asset.save_as(&output).unwrap();
        let reopened = inspect(&output, 8).preview.unwrap();
        let receipt = reopened.groom.as_ref().unwrap();
        assert_eq!(receipt.recipe, edited_receipt.recipe);
        assert_eq!(receipt.restored, edited_receipt.restored);
        assert_eq!(receipt.unresolved, edited_receipt.unresolved);
        assert_eq!(reopened.rgba, edited.rgba);
        save_png("Petite-reopened-profile.png", &reopened);
        let turned = inspect(&output, 26).preview.unwrap();
        assert_eq!(turned.groom.as_ref().unwrap().restored, receipt.restored);
        save_png("Petite-reopened-turn-profile.png", &turned);
        println!("edited fringe 0.65 · body 0.85 · {receipt} · matched render bytes");
    }

    #[test]
    fn facial_pose_receipt_uses_the_applied_smile_weight_and_source() {
        let blink = performance::Pose::at_frame(15);
        let native = RenderedFacialPose::new(15, blink, true);
        let fitted = RenderedFacialPose::new(15, blink, false);
        assert_eq!(native.frame, 15);
        assert_eq!(native.smile, blink.authored_smile_weight());
        assert_eq!(fitted.smile, blink.smile);
        assert_eq!(
            native.to_string(),
            "gaze +0.40 · blink 1.00 · source smile 0.26"
        );
        assert_eq!(
            fitted.to_string(),
            "gaze +0.40 · blink 1.00 · fitted smile 0.36"
        );
    }

    #[test]
    fn source_intake_updates_the_pose_receipt_with_the_preview() {
        use crate::persona_studio::SourceIntake;
        use std::sync::mpsc;

        let mut intake = SourceIntake::default();
        let ctx = egui::Context::default();
        let published_pose = RenderedFacialPose::new(15, performance::Pose::at_frame(15), true);
        let render = |intake: &mut SourceIntake, result: Result<SourcePreview, String>| {
            let (sender, receiver) = mpsc::sync_channel(1);
            sender.send(result).unwrap();
            intake.morph_pending = Some(receiver);
            let mut output = ctx.run_ui(egui::RawInput::default(), |ui| intake.draw(ui, false));
            output.textures_delta.clear();
        };
        render(
            &mut intake,
            Ok(SourcePreview {
                groom: None,
                rgba: vec![0; (PREVIEW_SIZE.pow(2) * 4) as usize],
                facial_pose: Some(published_pose),
            }),
        );
        assert_eq!(intake.rendered_facial_pose.map(|pose| pose.frame), Some(15));

        render(&mut intake, Err("Preview failed".into()));
        assert_eq!(intake.rendered_facial_pose.map(|pose| pose.frame), Some(15));

        render(
            &mut intake,
            Ok(SourcePreview {
                groom: None,
                rgba: vec![255; (PREVIEW_SIZE.pow(2) * 4) as usize],
                facial_pose: None,
            }),
        );
        assert!(intake.rendered_facial_pose.is_none());
    }

    #[test]
    fn glb_source_renders_an_untextured_triangle_in_its_rest_pose() {
        let mut json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.5,0.0,0.0],"max":[0.5,1.0,0.0]}]}"#.to_vec();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut glb = b"glTF".to_vec();
        glb.extend(2_u32.to_le_bytes());
        glb.extend((12 + 8 + json.len() as u32 + 8 + 36).to_le_bytes());
        glb.extend((json.len() as u32).to_le_bytes());
        glb.extend(b"JSON");
        glb.extend(json);
        glb.extend(36_u32.to_le_bytes());
        glb.extend(b"BIN\0");
        for value in [-0.5_f32, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0] {
            glb.extend(value.to_le_bytes());
        }

        let mut report = empty_report("Triangle".into());
        inspect_glb(&glb, &mut report, None, PersonaSourceAngle::Studio, false)
            .expect("valid GLB preview");
        assert!(report.details[0].contains("1 meshes"));
        let preview = report.preview.expect("preview bytes");
        assert!(preview.facial_pose.is_none());
        let preview = preview.rgba;
        assert_eq!(preview.len(), (PREVIEW_SIZE.pow(2) * 4) as usize);
        assert_ne!(
            &preview[..4],
            &preview[preview.len() / 2 + (PREVIEW_SIZE as usize / 2) * 4..][..4]
        );

        let mut colored = gltf::binary::Glb::from_slice(&glb).unwrap();
        let mut json: serde_json::Value = serde_json::from_slice(&colored.json).unwrap();
        json["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = serde_json::json!(1);
        json["buffers"][0]["byteLength"] = serde_json::json!(72);
        json["bufferViews"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "buffer": 0, "byteOffset": 36, "byteLength": 36
            }));
        json["accessors"]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({
                "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"
            }));
        let mut binary = colored.bin.take().unwrap().into_owned();
        binary.extend(
            [1.0_f32, 0.0, 0.0]
                .repeat(3)
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        colored.bin = Some(Cow::Owned(binary));
        colored.json = Cow::Owned(serde_json::to_vec(&json).unwrap());
        let mut tinted = empty_report("Triangle with vertex color".into());
        inspect_glb(
            &colored.to_vec().unwrap(),
            &mut tinted,
            None,
            PersonaSourceAngle::Studio,
            false,
        )
        .expect("COLOR_0 GLB preview");
        assert_ne!(tinted.preview.unwrap().rgba, preview);
    }

    #[test]
    fn saved_morph_weights_reopen_and_change_the_preview() {
        let source = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "weights": [0.25]}],
            "meshes": [{
                "weights": [0.75], "extras": {"targetNames": ["Fit - Chest"]},
                "primitives": [{"attributes": {"POSITION": 0}, "targets": [{"POSITION": 1}]}]
            }],
            "buffers": [{"byteLength": 72}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 36}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [-0.5, 0.0, 0.0], "max": [0.5, 1.0, 0.0]},
                {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [0.35, 0.0, 0.0]}
            ]
        });
        let vertices: [f32; 18] = [
            -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.35, 0.0,
            0.0,
        ];
        let binary: Vec<_> = vertices.into_iter().flat_map(f32::to_le_bytes).collect();
        let original = gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Owned(serde_json::to_vec(&source).unwrap()),
            bin: Some(Cow::Borrowed(&binary)),
        }
        .to_vec()
        .unwrap();
        let mut initial = empty_report("Morph fixture".into());
        let nodes = inspect_glb(
            &original,
            &mut initial,
            None,
            PersonaSourceAngle::Studio,
            false,
        )
        .unwrap();
        let mut asset = EditableGlb {
            bytes: original.into(),
            nodes,
            groom: GroomRecipe::default(),
            authored_groom: None,
            dimensions: None,
            wardrobe: Wardrobe::default(),
        };
        assert_eq!(asset.nodes[0].controls[0].weight, 0.25);
        assert_eq!(asset.nodes[0].controls[0].name, "Fit - Chest");
        asset.nodes[0].controls[0].weight = 1.0;

        let preview =
            asset.render_job(PersonaSourceAngle::Studio, false, PersonaSourceHair::Cards)()
                .unwrap();
        assert_ne!(initial.preview.unwrap().rgba, preview.rgba);
        assert!(preview.facial_pose.is_none());
        let front =
            asset.render_job(PersonaSourceAngle::Front, false, PersonaSourceHair::Cards)().unwrap();
        let profile =
            asset.render_job(PersonaSourceAngle::Profile, false, PersonaSourceHair::Cards)()
                .unwrap();
        let focused =
            asset.render_job(PersonaSourceAngle::Front, true, PersonaSourceHair::Cards)().unwrap();
        assert_ne!(front.rgba, profile.rgba);
        assert_ne!(front.rgba, focused.rgba);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("persona-morph-{}-{nonce}.glb", std::process::id()));
        asset.save_as(&path).unwrap();
        assert!(asset.save_as(&path).is_err());
        let written = fs::read(&path).unwrap();
        let reopened = inspect(&path, PersonaSourceAngle::Studio, false).unwrap();
        fs::remove_file(&path).unwrap();
        let glb = gltf::binary::Glb::from_slice(&written).unwrap();
        assert_eq!(glb.bin.as_deref(), Some(binary.as_slice()));
        assert_eq!(
            reopened.editable_glb.unwrap().nodes[0].controls[0].weight,
            1.0
        );
        assert_eq!(reopened.preview.unwrap().rgba, preview.rgba);
    }

    fn synthetic_mhpkg_inspection() -> MhpkgInspection {
        use foreplay_persona::{
            MhpkgAssetData, MhpkgCharacterDetails, MhpkgDnaLayer, MhpkgDnaStream, MhpkgFileList,
            MhpkgManifest, MhpkgUAssetRecord, MhpkgVerificationReport,
        };

        let class_counts = [
            ("Texture2D", 97),
            ("MetaHumanCharacter", 1),
            ("GroomAsset", 3),
            ("SkeletalMesh", 10),
            ("ChaosOutfitAsset", 3),
            ("ControlRigBlueprint", 3),
            ("StaticMesh", 33),
            ("DNA", 2),
            ("ChaosClothAsset", 3),
            ("Texture2DArray", 1),
            ("MaterialFunction", 66),
            ("Skeleton", 6),
            ("Material", 13),
            ("PhysicsAsset", 6),
            ("MaterialInstanceConstant", 15),
            ("SkeletalMeshLODSettings", 2),
            ("AnimBlueprint", 1),
            ("Dataflow", 4),
            ("MetaHumanWardrobeItem", 6),
            ("GroomBindingAsset", 3),
            ("ControlRigShapeLibrary", 1),
            ("SubsurfaceProfile", 1),
        ]
        .into_iter()
        .map(|(class_name, count)| (class_name.to_string(), count))
        .collect::<std::collections::BTreeMap<_, _>>();
        let layers = || {
            (0..11)
                .map(|index| MhpkgDnaLayer {
                    tag: format!("layer{index}"),
                    version: [1, 1],
                    bytes: 0..1,
                })
                .collect::<Vec<_>>()
        };
        let dna_streams = vec![
            MhpkgDnaStream {
                asset_path: "MC_Tina/Face/SKM_Face_DNA.uasset".into(),
                offset: 2_136,
                byte_len: 11_046_526,
                version: [2, 8],
                layers: layers(),
            },
            MhpkgDnaStream {
                asset_path: "MC_Tina/Body/SKM_NewMetaHumanCharacter_BodyMesh_DNA.uasset".into(),
                offset: 2_238,
                byte_len: 4_563_067,
                version: [2, 8],
                layers: layers(),
            },
        ];
        let mut uassets = Vec::new();
        for (class_name, count) in &class_counts {
            for index in 0..*count {
                let path = match class_name.as_str() {
                    "MetaHumanCharacter" => format!("MC_Tina/MC_Tina_{index}.uasset"),
                    "DNA" => dna_streams[index].asset_path.clone(),
                    "GroomAsset" => format!("MC_Tina/Fab/Groom{index}/Groom.uasset"),
                    "ChaosOutfitAsset" => format!("MC_Tina/Fab/Outfit{index}/Outfit.uasset"),
                    "ChaosClothAsset" => format!("MC_Tina/Fab/Outfit{index}/Cloth.uasset"),
                    "Texture2D" => match index {
                        0..33 => format!("Tex/head/Head_{index}.uasset"),
                        33..55 => format!("MC_Tina/Fab/Groom{}/T_Groom_{index}.uasset", index % 3),
                        55..85 => {
                            format!("MC_Tina/Fab/Outfit{}/T_Outfit_{index}.uasset", index % 3)
                        }
                        85..95 => {
                            format!("MC_Tina/Fab/Outfit0/Placeholders/T_Flat_{index}.uasset")
                        }
                        _ => format!("MC_Tina/Other/T_Mystery_{index}.uasset"),
                    },
                    _ => format!("MC_Tina/Common/{class_name}_{index}.uasset"),
                };
                uassets.push(MhpkgUAssetRecord {
                    path,
                    package_class: class_name.clone(),
                    bytes: 10,
                    header_bytes: 0,
                });
            }
        }
        MhpkgInspection {
            name: "MC_Tina".into(),
            asset_type: "Character".into(),
            object_path: "/Game/Tina/MC_Tina.MC_Tina".into(),
            engine_version: "5.8".into(),
            archive_entry_count: 282,
            uasset_entry_count: 280,
            file_list_entry_count: 280,
            archive_total_bytes: 1_535_073_547,
            uasset_total_bytes: 1_534_848_356,
            manifest_total_size: 1_534_848_356,
            manifest_total_matches_uasset_sum: true,
            file_list_matches_archive_uassets: true,
            class_counts,
            uassets,
            dna_streams,
            manifest: MhpkgManifest {
                name: "MC_Tina".into(),
                asset_type: "Character".into(),
                asset_data: MhpkgAssetData {
                    object_path: "/Game/Tina/MC_Tina.MC_Tina".into(),
                },
                dependent_packages: Vec::new(),
                details: MhpkgCharacterDetails {
                    engine_version: "5.8".into(),
                    is_editable_character: true,
                    ..MhpkgCharacterDetails::default()
                },
                total_size: 1_534_848_356,
                verification_report: MhpkgVerificationReport::default(),
                package_redirects: Default::default(),
            },
            file_list: MhpkgFileList::default(),
        }
    }

    #[test]
    fn mhpkg_details_summarizes_classes_and_both_dna_streams() {
        let package = synthetic_mhpkg_inspection();
        let details = mhpkg_details(&package);
        assert_eq!(
            details[0],
            "MC_Tina · Character · commercial software reference 5.8"
        );
        assert_eq!(details[1], "Object: /Game/Tina/MC_Tina.MC_Tina");
        assert_eq!(details[2], "280 UAssets · 282 archive entries");
        let classes = details
            .iter()
            .find(|line| line.starts_with("Top classes: "))
            .expect("class summary");
        assert!(classes.contains("Texture2D ×97"));
        assert!(classes.contains("MaterialFunction ×66"));
        assert!(classes.contains("StaticMesh ×33"));
        assert!(classes.contains("MaterialInstanceConstant ×15"));
        assert!(classes.contains("Material ×13"));
        assert!(classes.contains("SkeletalMesh ×10"));
        assert!(classes.ends_with(" · +16 more classes"));
        assert_eq!(package.uassets.len(), 280);
        let plan = details
            .iter()
            .find(|line| line.starts_with("Import plan (path heuristic)"))
            .expect("import plan summary");
        assert!(plan.contains("groom bundles: 3"));
        assert!(plan.contains("outfit bundles: 3"));
        assert!(plan.contains("plan warnings: 1"));
        assert!(
            details
                .iter()
                .any(|line| line == "DNA role face · SKM_Face_DNA.uasset")
        );
        assert!(details.iter().any(|line| {
            line == "DNA role body · SKM_NewMetaHumanCharacter_BodyMesh_DNA.uasset"
        }));
        assert_eq!(
            details
                .iter()
                .find(|line| line.starts_with("Texture roles (path heuristic)"))
                .expect("texture role summary"),
            "Texture roles (path heuristic) · 97 total · skin 33 · groom 22 · outfit 30 · placeholder 10 · unknown 2"
        );
        assert!(
            details
                .iter()
                .any(|line| line == "Embedded DNA · 2 indexed streams")
        );
        let dna: Vec<_> = details
            .iter()
            .filter(|line| line.contains(" · DNA 2.8 · offset "))
            .collect();
        assert_eq!(dna.len(), 2);
        assert!(dna[0].starts_with(
            "SKM_Face_DNA.uasset · DNA 2.8 · offset 2136 · 11046526 bytes · 11 layers"
        ));
        assert!(dna[1].starts_with(
            "SKM_NewMetaHumanCharacter_BodyMesh_DNA.uasset · DNA 2.8 · offset 2238 · 4563067 bytes · 11 layers"
        ));
        assert!(
            details
                .last()
                .unwrap()
                .contains("separate material and attachment bindings")
        );
    }

    #[test]
    fn mhpkg_details_without_dna_streams_still_requires_dcc_export() {
        let mut package = synthetic_mhpkg_inspection();
        package.dna_streams.clear();
        let details = mhpkg_details(&package);
        assert!(
            details
                .iter()
                .any(|line| line == "Embedded DNA: none indexed")
        );
        assert!(
            !details
                .iter()
                .any(|line| line.contains(" · DNA 2.8 · offset "))
        );
        assert!(
            details
                .last()
                .unwrap()
                .contains("Open a commercial DCC package export to supply the head and body DNA")
        );
    }

    #[test]
    fn mhpkg_details_marks_missing_dna_roles_as_unresolved() {
        let mut package = synthetic_mhpkg_inspection();
        package.dna_streams.clear();
        package.class_counts.remove("DNA");
        package.uassets.retain(|asset| asset.package_class != "DNA");
        package.uasset_entry_count = package.uassets.len();
        let details = mhpkg_details(&package);
        assert_eq!(package.uasset_entry_count, 278);
        assert!(
            details
                .iter()
                .any(|line| line == "DNA role face · unresolved")
        );
        assert!(
            details
                .iter()
                .any(|line| line == "DNA role body · unresolved")
        );
        assert!(
            details
                .iter()
                .any(|line| line == "Embedded DNA: none indexed")
        );
        assert!(details.iter().any(|line| line.contains("plan warnings: 3")));
    }

    #[test]
    fn skin_preview_uses_joint_world_space_and_inverse_bind() {
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
            "buffers": [{"byteLength": 32}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 12},
                {"buffer": 0, "byteOffset": 12, "byteLength": 4},
                {"buffer": 0, "byteOffset": 16, "byteLength": 16}
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]},
                {"bufferView": 1, "componentType": 5121, "count": 1, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5126, "count": 1, "type": "VEC4"}
            ]
        });
        let doc = gltf::Document::from_json(serde_json::from_value(json).unwrap()).unwrap();
        let primitive = doc.meshes().next().unwrap().primitives().next().unwrap();
        let mut bin = vec![0; 16];
        bin[13] = 1;
        bin.extend(
            [0.75_f32, 0.25, 0.0, 0.0]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
        let mesh_transform = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let world = [
            Mat4::from_translation(Vec3::X * 2.0),
            Mat4::from_translation(Vec3::X * 8.0),
        ];
        let skin = GlbSkin {
            name: None,
            skeleton_root: None,
            joints: vec![0, 1],
            inverse_bind_matrices: vec![
                Mat4::from_translation(-Vec3::X).to_cols_array_2d(),
                Mat4::from_translation(-Vec3::X * 3.0).to_cols_array_2d(),
            ],
        };
        let palette = skin_palette(&skin, &world).unwrap();
        let transforms =
            skin_transforms(&primitive, Some(&bin), &palette, 1, mesh_transform).unwrap();
        assert_eq!(
            transforms[0].transform_point3(Vec3::Y),
            Vec3::new(2.0, 1.0, 0.0)
        );
    }

    #[test]
    fn dimensional_studio_preview_and_publish_from_calibrated_local_source() {
        use crate::persona_studio::SourceIntake;
        use egui::accesskit::{Action, ActionData, ActionRequest, TreeId};
        use std::time::{Duration, Instant};

        let Some(path) = std::env::var_os("FOREPLAY_PERSONA_DIMENSIONAL_STUDIO_FIXTURE") else {
            eprintln!(
                "Set FOREPLAY_PERSONA_DIMENSIONAL_STUDIO_FIXTURE to the local calibrated Andreas GLB"
            );
            return;
        };
        let path = Path::new(&path);
        let original = fs::read(path).unwrap();
        let ctx = egui::Context::default();
        ctx.enable_accesskit();
        let mut intake = SourceIntake::default();
        intake.open(path.to_owned(), &ctx);
        let captured_preview = std::cell::RefCell::new(None);
        let frame = |intake: &mut SourceIntake, events| {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1200.0, 1000.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| intake.draw(ui, false),
            );
            if let Some(texture) = &intake.texture
                && let Some(delta) = output
                    .textures_delta
                    .set
                    .get(&texture.id())
                    .and_then(|deltas| deltas.last())
            {
                let egui::ImageData::Color(image) = &delta.image;
                *captured_preview.borrow_mut() = Some(image.clone());
            }
            output.textures_delta.clear();
            output
        };
        let limit = Instant::now() + Duration::from_secs(45);
        while intake.pending.is_some() && Instant::now() < limit {
            frame(&mut intake, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        let initial = intake.texture.as_ref().expect("rendered source").id();
        let nodes = frame(&mut intake, vec![])
            .platform_output
            .accesskit_update
            .unwrap()
            .nodes;
        let action = |label, action, data| {
            let target_node = nodes
                .iter()
                .find(|(_, node)| node.label() == Some(label))
                .unwrap_or_else(|| panic!("Missing Studio control {label}"))
                .0;
            egui::Event::AccessKitActionRequest(ActionRequest {
                action,
                data,
                target_node,
                target_tree: TreeId::ROOT,
            })
        };
        frame(
            &mut intake,
            vec![
                action(
                    "Shoulder span",
                    Action::SetValue,
                    Some(ActionData::NumericValue(3.75)),
                ),
                action(
                    "Arm length",
                    Action::SetValue,
                    Some(ActionData::NumericValue(-6.25)),
                ),
            ],
        );
        let (basis, values) = intake
            .result
            .as_ref()
            .unwrap()
            .as_ref()
            .unwrap()
            .editable_glb
            .as_ref()
            .unwrap()
            .dimensions
            .as_ref()
            .unwrap();
        assert_eq!(
            *values,
            Dimensions {
                shoulder: 3.75,
                arm: -6.25
            }
        );
        assert!(
            basis
                .bake(
                    Dimensions {
                        shoulder: 11.0,
                        arm: 0.0
                    },
                    false
                )
                .is_err()
        );
        let limit = Instant::now() + Duration::from_secs(45);
        while intake.morph_pending.is_some() && Instant::now() < limit {
            frame(&mut intake, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_ne!(intake.texture.as_ref().unwrap().id(), initial);
        assert!(intake.preview_error.is_none());
        frame(&mut intake, vec![action("Play flex", Action::Click, None)]);
        let wait = |intake: &mut SourceIntake, expected, time: Option<f64>| {
            let deadline = Instant::now() + Duration::from_secs(45);
            loop {
                frame(intake, vec![]);
                assert!(intake.preview_error.is_none(), "{:?}", intake.preview_error);
                if let Some((shape, presented_at)) = intake.dimensional_playback.presented_state()
                    && shape == expected
                    && time.is_none_or(|time| (time - presented_at).abs() < 0.001)
                {
                    return presented_at;
                }
                assert!(Instant::now() < deadline, "No matching Studio flex frame");
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let before_time = wait(
            &mut intake,
            Dimensions {
                shoulder: 3.75,
                arm: -6.25,
            },
            None,
        );
        frame(
            &mut intake,
            vec![
                action(
                    "Shoulder span",
                    Action::SetValue,
                    Some(ActionData::NumericValue(-4.0)),
                ),
                action(
                    "Arm length",
                    Action::SetValue,
                    Some(ActionData::NumericValue(7.0)),
                ),
            ],
        );
        assert!(intake.dimensional_playback.playing());
        let updated = Dimensions {
            shoulder: -4.0,
            arm: 7.0,
        };
        let updated_time = wait(&mut intake, updated, None);
        assert!(updated_time > 0.0, "editing reset the running flex");
        eprintln!(
            "Studio updated both dimensions during playback: {before_time:.3} s → {updated_time:.3} s"
        );
        let nodes = frame(&mut intake, vec![])
            .platform_output
            .accesskit_update
            .unwrap()
            .nodes;
        let motion_action = |label, action, data| {
            let target_node = nodes
                .iter()
                .find(|(_, node)| node.label() == Some(label))
                .unwrap_or_else(|| panic!("Missing Studio control {label}"))
                .0;
            egui::Event::AccessKitActionRequest(ActionRequest {
                action,
                data,
                target_node,
                target_tree: TreeId::ROOT,
            })
        };
        frame(
            &mut intake,
            vec![motion_action("Pause flex", Action::Click, None)],
        );
        assert!(!intake.dimensional_playback.playing());
        frame(
            &mut intake,
            vec![motion_action(
                "Flex time",
                Action::SetValue,
                Some(ActionData::NumericValue(0.5)),
            )],
        );
        wait(&mut intake, updated, Some(0.5));
        assert!(!intake.dimensional_playback.preparing());
        let (_, shown_time, posed_draft) = intake.dimensional_playback.presented().unwrap();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let requested_output = std::env::var_os("FOREPLAY_PERSONA_DIMENSIONAL_STUDIO_OUTPUT");
        let destination = requested_output.as_ref().map_or_else(
            || std::env::temp_dir().join(format!("persona-dimensions-{stamp}")),
            std::path::PathBuf::from,
        );
        intake.export_path = destination.to_string_lossy().into_owned();
        frame(
            &mut intake,
            vec![action("Publish body revision", Action::Click, None)],
        );
        assert!(matches!(intake.morph_status, Some(Ok(_))));
        if requested_output.is_some() {
            let captured = captured_preview.borrow();
            let image = captured.as_ref().unwrap();
            let pixels = image
                .pixels
                .iter()
                .flat_map(|pixel| pixel.to_srgba_unmultiplied())
                .collect::<Vec<_>>();
            image::save_buffer(
                destination.join("Studio - Mid-flex.png"),
                &pixels,
                PREVIEW_SIZE,
                PREVIEW_SIZE,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
        let saved = fs::read_to_string(destination.join("Scene.fscn")).unwrap();
        assert!(saved.contains("persona_clip = \"Humanoit dimensional flex\""));
        let (document, bytes) = super_persona::CharacterDocument::read_scene_source(
            &destination.join("Scene.fscn"),
            "Character.persona.json",
            0,
        )
        .unwrap();
        let published = load_glb_or_gltf_bytes(&bytes).unwrap();
        assert_eq!(document.revision(), 0);
        assert_eq!(published.skins[0].joints.len(), 342);
        assert_eq!(published.animations.len(), 1);
        assert!(Basis::open(&bytes).unwrap().is_none());
        let scene = foreplay_ir::IrScene::from_fscn_str(&saved).unwrap();
        let node = scene.nodes.values().next().unwrap();
        let clip = foreplay_player::portable_persona::PersonaClipPreview::open(
            Some(&destination.join("Scene.fscn")),
            &destination.join("Character.glb"),
            node,
        )
        .unwrap();
        let posed_revision = clip.kinematic_frame_at(node, shown_time).unwrap();
        let rest = clip.kinematic_frame_at(node, 0.0).unwrap();
        let mut changed = 0;
        for (((draft, _), (saved, _)), (rest, _)) in posed_draft
            .meshes
            .iter()
            .zip(&posed_revision.meshes)
            .zip(&rest.meshes)
        {
            assert_eq!(draft.indices, saved.indices);
            for ((draft, saved), rest) in draft
                .vertices
                .iter()
                .zip(&saved.vertices)
                .zip(&rest.vertices)
            {
                assert_eq!(draft.position, saved.position);
                assert_eq!(draft.uv, saved.uv);
                changed += usize::from(draft.position != rest.position);
            }
        }
        assert!(changed > 10_000, "Published frame should be posed");
        eprintln!(
            "{changed} posed vertices differed from rest; Studio and published Player positions and UVs matched exactly."
        );
        frame(
            &mut intake,
            vec![action("Publish body revision", Action::Click, None)],
        );
        assert!(matches!(intake.morph_status, Some(Err(_))));
        assert_eq!(fs::read(path).unwrap(), original);
        if requested_output.is_none() {
            fs::remove_dir_all(destination).unwrap();
        }
    }


    #[test]
    fn round82_contact_correction_receipt_roundtrips_and_preview_logs_apply() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let input = root.join("port_mounts/persona-g6-1-matrix-round49/Tina.persona.json");
        let receipt_path = root.join("docs/persona/research/g5-4-contact-correction-receipt-round80.json");
        if !input.is_file() || !receipt_path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping round82 contact-correction document roundtrip: fixture absent"));
            return;
        }
        let receipt = foreplay_persona::contact_correction::ContactCorrectionReceipt::from_json_str(
            &fs::read_to_string(&receipt_path).unwrap(),
        )
        .unwrap();
        let document = super_persona::CharacterDocument::open(&input).unwrap();
        let groom = document
            .authored_groom()
            .unwrap()
            .clone()
            .with_contact_correction(Some(receipt.clone()))
            .unwrap();
        let revised = document.with_revised_authored_groom(Some(groom)).unwrap();
        let out_path = input.parent().unwrap().join("Tina.round82-contact.persona.json");
        fs::write(&out_path, serde_json::to_vec_pretty(&revised).unwrap()).unwrap();
        let reopened = super_persona::CharacterDocument::open(&out_path).unwrap();
        let persisted = reopened
            .authored_groom()
            .unwrap()
            .contact_correction()
            .unwrap();
        assert_eq!(persisted, &receipt);
        assert_eq!(persisted.hair_offsets.len(), 124);
        assert_eq!(persisted.root_offsets.len(), 1000);
        assert_eq!(persisted.cloth_offsets.len(), 459);

        let report = inspect_with_hair(
            &out_path,
            PersonaSourceAngle::Studio,
            false,
            PersonaSourceHair::Cards,
            Some(68_005),
            false,
            None,
            crate::persona_studio::PersonaSourceHairLook::default(),
        )
        .unwrap();
        let logs = report.details.join("\n");
        assert!(logs.contains("G5-4 contact correction · persisted receipt round 80"), "{logs}");
        assert!(logs.contains("G5-4 contact correction · applied 124 hair point offsets + 1000 root offsets"), "{logs}");
        assert!(logs.contains("G5-4 contact correction · applied 459 cloth vertex offsets"), "{logs}");
        eprintln!("G5_4_PREVIEW_LOGS\n{}", logs.lines().filter(|line| line.contains("G5-4 contact correction")).collect::<Vec<_>>().join("\n"));
    }
}
