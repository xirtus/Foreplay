// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Source-preserving handoff from an explicitly paired Humanoit project and GLB.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{Cursor, Read, Write},
    path::Path,
};

use foreplay_persona::humanoit_project::{
    HumanoitProject, HumanoitProjectError, HumanoitRecipeEdits,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::{
    CharacterDocument, CharacterDocumentError, CharacterSourceOrigin, CharacterSourceProvenance,
    authored_morph_control,
};

const MAX_SOURCE_BYTES: u64 = 256_000_000;
const RECEIPT: &str = "Humanoit Handoff.json";
const ARCHIVE: &str = "Source.humanoit";
const GLB: &str = "Character.glb";
const DOCUMENT: &str = "Character.persona.json";
const SCHEMA: &str = "foreplay.persona.humanoit-handoff/1";
const RECIPE_SCHEMA: &str = "foreplay.persona.humanoit-recipe-edit/1";

#[derive(Debug, Error)]
pub enum HandoffError {
    #[error("Humanoit handoff I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Archive(#[from] HumanoitProjectError),
    #[error(transparent)]
    Character(#[from] CharacterDocumentError),
    #[error("Humanoit handoff JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("expected a self-contained GLB 2.0 with at least one mesh")]
    Glb,
    #[error("Humanoit handoff input exceeds its size budget")]
    Size,
    #[error("Humanoit handoff does not match the preserved assets and pinned revision")]
    Receipt,
    #[error("Humanoit expression export requires a verified neutral-export handoff")]
    NeutralExportRequired,
    #[error("Humanoit expression '{0}' cannot represent the edited morphs")]
    Expression(String),
    #[error("Humanoit recipe edit uses revision {expected}; current revision is {current}")]
    StaleRecipe { expected: u64, current: u64 },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportPose {
    PreserveExportedPose,
    NeutralExport,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MappingStatus {
    Applied,
    KeptExportedPose,
    MissingTarget,
    AmbiguousTarget,
    RawExpressionOverride,
    OverlappingExpressionControls,
    OutOfRange,
    Unsupported,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
pub struct ExpressionMapping {
    pub setting: String,
    pub authored_value: Value,
    pub control: Option<String>,
    pub status: MappingStatus,
}

#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SourceReceipt {
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HandoffReport {
    schema: String,
    pub project_name: String,
    pub source_project: SourceReceipt,
    pub source_glb: SourceReceipt,
    pub pose: ExportPose,
    pub glb_expression_controls: BTreeSet<String>,
    pub mappings: Vec<ExpressionMapping>,
    pub preserved_only: Vec<String>,
    pub applied_controls: BTreeMap<String, f32>,
    pub character_revision: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ProjectExport {
    pub character_revision: u64,
    pub expression_edits: BTreeMap<String, f32>,
    pub persona_only_controls: Vec<String>,
    pub archive: SourceReceipt,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RecipeEdit {
    schema: String,
    source_project_sha256: String,
    source_glb_sha256: String,
    character_revision: u64,
    edits: HumanoitRecipeEdits,
}

#[derive(Debug, Serialize)]
pub struct RecipeRevision {
    pub character_revision: u64,
    pub archive: SourceReceipt,
    pub recipe: HumanoitRecipeEdits,
}

struct ExpressionChannel {
    setting: &'static str,
    negative: &'static [&'static str],
    positive: &'static [&'static str],
}

const EXPRESSIONS: &[ExpressionChannel] = &[
    ExpressionChannel {
        setting: "lookX",
        negative: &["face/gaze_left"],
        positive: &["face/gaze_right"],
    },
    ExpressionChannel {
        setting: "lookY",
        negative: &["face/gaze_down"],
        positive: &["face/gaze_up"],
    },
    ExpressionChannel {
        setting: "blink",
        negative: &[],
        positive: &["face/blink", "face/blink_both"],
    },
    ExpressionChannel {
        setting: "blinkL",
        negative: &[],
        positive: &["face/blink_left"],
    },
    ExpressionChannel {
        setting: "blinkR",
        negative: &[],
        positive: &["face/blink_right"],
    },
    ExpressionChannel {
        setting: "jawOpen",
        negative: &[],
        positive: &["face/jaw_open"],
    },
];

pub fn inspect(
    archive: &Path,
    glb: &Path,
    pose: ExportPose,
) -> Result<HandoffReport, HandoffError> {
    prepare(archive, glb, pose).map(|(report, _, _)| report)
}

/// Copies the source pair into a new, independently relocatable folder and
/// publishes the mapped controls on its Persona character document.
pub fn publish(
    archive: &Path,
    glb: &Path,
    folder: &Path,
    pose: ExportPose,
) -> Result<HandoffReport, HandoffError> {
    let (mut report, archive_bytes, glb_bytes) = prepare(archive, glb, pose)?;
    fs::create_dir(folder)?;
    let result = (|| {
        save_file(&folder.join(ARCHIVE), &archive_bytes)?;
        let glb_file = folder.join(GLB);
        save_file(&glb_file, &glb_bytes)?;
        drop(archive_bytes);
        drop(glb_bytes);
        let document_file = folder.join(DOCUMENT);
        let document = CharacterDocument::create_verified(
            &document_file,
            &glb_file,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: report.project_name.clone(),
            },
            &report.source_glb.sha256,
            report.source_glb.bytes,
        )?;
        let document = CharacterDocument::publish_controls(
            &document_file,
            document.revision(),
            report.applied_controls.clone(),
        )?;
        report.character_revision = Some(document.revision());
        save_file(&folder.join(RECEIPT), &serde_json::to_vec_pretty(&report)?)?;
        verify(folder)?;
        Ok(report)
    })();
    if result.is_err() {
        // The bundle directory was created by this operation.
        let _ = fs::remove_dir_all(folder);
    }
    result
}

/// Recomputes the mapping against both preserved source files and checks the
/// exact pinned Persona revision even after later control publication.
pub fn verify(folder: &Path) -> Result<HandoffReport, HandoffError> {
    let receipt: HandoffReport = serde_json::from_slice(&read(&folder.join(RECEIPT), 4_194_304)?)?;
    let actual = inspect(&folder.join(ARCHIVE), &folder.join(GLB), receipt.pose)?;
    let revision = receipt.character_revision.ok_or(HandoffError::Receipt)?;
    let (document, path) =
        CharacterDocument::resolve_scene_reference(&folder.join("Scene.fscn"), DOCUMENT, revision)?;
    let mut expected = actual;
    expected.source_project.name = receipt.source_project.name.clone();
    expected.source_glb.name = receipt.source_glb.name.clone();
    expected.character_revision = Some(revision);
    if receipt != expected
        || path != folder.join(GLB).canonicalize()?
        || document.controls() != &receipt.applied_controls
        || document.source().provenance.origin != CharacterSourceOrigin::Humanoit
        || document.source().provenance.label != receipt.project_name
    {
        return Err(HandoffError::Receipt);
    }
    Ok(receipt)
}

/// Save a new editable project from the latest published Persona control revision.
/// The neutral source GLB and the original project/receipt are left in the bundle.
pub fn save_project(folder: &Path, output: &Path) -> Result<ProjectExport, HandoffError> {
    let original = verify(folder)?;
    if original.pose != ExportPose::NeutralExport {
        return Err(HandoffError::NeutralExportRequired);
    }
    let (document, archive) = current_pair(folder, &original)?;
    let controls = document.controls();
    let weight =
        |values: &BTreeMap<String, f32>, name: &str| values.get(name).copied().unwrap_or_default();
    let mut edits = BTreeMap::new();
    for channel in EXPRESSIONS {
        let names = channel.negative.iter().chain(channel.positive);
        if !names
            .clone()
            .any(|name| weight(controls, name) != weight(&original.applied_controls, name))
        {
            continue;
        }
        let error = || HandoffError::Expression(channel.setting.into());
        if original.mappings.iter().any(|mapping| {
            mapping.setting == channel.setting && mapping.status != MappingStatus::Applied
        }) {
            return Err(error());
        }
        let mut active = names
            .map(|name| (*name, weight(controls, name)))
            .filter(|(_, value)| *value != 0.0);
        let amount = if let Some((name, value)) = active.next() {
            if active.next().is_some() || !(0.0..=1.0).contains(&value) {
                return Err(error());
            }
            if channel.negative.contains(&name) {
                -value
            } else {
                value
            }
        } else {
            0.0
        };
        edits.insert(channel.setting.into(), amount);
    }
    let projected = |name: &str| {
        EXPRESSIONS
            .iter()
            .any(|channel| channel.negative.contains(&name) || channel.positive.contains(&name))
    };
    let archive = HumanoitProject::rewrite_expression(&archive, &edits)?;
    let project = HumanoitProject::read(Cursor::new(&archive))?;
    let (_, reapplied) = expression_mappings(
        &project.document["head"],
        &original.glb_expression_controls,
        ExportPose::NeutralExport,
    );
    let expected: BTreeMap<_, _> = controls
        .iter()
        .filter(|(name, value)| **value != 0.0 && projected(name))
        .map(|(name, value)| (name.clone(), *value))
        .collect();
    if let Some(control) = expected
        .keys()
        .chain(reapplied.keys())
        .find(|name| expected.get(*name) != reapplied.get(*name))
    {
        return Err(HandoffError::Expression(control.clone()));
    }
    save_file(output, &archive)?;
    Ok(ProjectExport {
        character_revision: document.revision(),
        expression_edits: edits,
        persona_only_controls: controls
            .keys()
            .filter(|name| !projected(name))
            .cloned()
            .collect(),
        archive: receipt(output, &archive),
    })
}

/// Opens a typed offline recipe edit at the latest published character revision.
/// The edit file contains an empty patch so source defaults and absent fields
/// stay distinct. The returned snapshot exposes the saved authored values.
pub fn checkout_recipe(folder: &Path, edit_path: &Path) -> Result<RecipeRevision, HandoffError> {
    let original = verify(folder)?;
    let (document, archive) = current_pair(folder, &original)?;
    let project = HumanoitProject::read(Cursor::new(&archive))?;
    let edit = RecipeEdit {
        schema: RECIPE_SCHEMA.into(),
        source_project_sha256: original.source_project.sha256.clone(),
        source_glb_sha256: original.source_glb.sha256,
        character_revision: document.revision(),
        edits: HumanoitRecipeEdits::default(),
    };
    save_file(edit_path, &serde_json::to_vec_pretty(&edit)?)?;
    Ok(RecipeRevision {
        character_revision: document.revision(),
        archive: original.source_project,
        recipe: HumanoitRecipeEdits::from_project(&project.document),
    })
}

/// Saves a new Humanoit project from a source-bound recipe edit. Saved recipe
/// values are evaluated by Humanoit when reopened or re-exported.
pub fn save_recipe(
    folder: &Path,
    edit_path: &Path,
    output: &Path,
) -> Result<RecipeRevision, HandoffError> {
    let edit: RecipeEdit = serde_json::from_slice(&read(edit_path, 64 * 1024)?)?;
    let original = verify(folder)?;
    if edit.schema != RECIPE_SCHEMA
        || edit.source_project_sha256 != original.source_project.sha256
        || edit.source_glb_sha256 != original.source_glb.sha256
    {
        return Err(HandoffError::Receipt);
    }
    let (document, archive) = current_pair(folder, &original)?;
    if document.revision() != edit.character_revision {
        return Err(HandoffError::StaleRecipe {
            expected: edit.character_revision,
            current: document.revision(),
        });
    }
    let archive = HumanoitProject::rewrite_recipe(&archive, &edit.edits)?;
    let project = HumanoitProject::read(Cursor::new(&archive))?;
    save_file(output, &archive)?;
    Ok(RecipeRevision {
        character_revision: document.revision(),
        archive: receipt(output, &archive),
        recipe: HumanoitRecipeEdits::from_project(&project.document),
    })
}

fn current_pair(
    folder: &Path,
    original: &HandoffReport,
) -> Result<(CharacterDocument, Vec<u8>), HandoffError> {
    let document = CharacterDocument::open(&folder.join(DOCUMENT))?;
    if document.source().relative_path != GLB
        || document.source().sha256 != original.source_glb.sha256
        || document.source().bytes != original.source_glb.bytes
        || document.source().provenance.origin != CharacterSourceOrigin::Humanoit
        || document.source().provenance.label != original.project_name
        || document.revision() < original.character_revision.ok_or(HandoffError::Receipt)?
    {
        return Err(HandoffError::Receipt);
    }
    let archive = read(&folder.join(ARCHIVE), MAX_SOURCE_BYTES)?;
    if receipt(&folder.join(ARCHIVE), &archive).sha256 != original.source_project.sha256 {
        return Err(HandoffError::Receipt);
    }
    Ok((document, archive))
}

fn prepare(
    archive: &Path,
    glb: &Path,
    pose: ExportPose,
) -> Result<(HandoffReport, Vec<u8>, Vec<u8>), HandoffError> {
    let archive_bytes = read(archive, MAX_SOURCE_BYTES)?;
    let glb_bytes = read(glb, MAX_SOURCE_BYTES)?;
    let project = HumanoitProject::read(Cursor::new(&archive_bytes))?;
    let controls = glb_controls(&glb_bytes)?;
    let head = &project.document["head"];
    let (mappings, applied_controls) = expression_mappings(head, &controls, pose);
    let mut preserved_only = Vec::new();
    for (key, label) in [
        ("look", "skin, eyes, hair, makeup and wardrobe appearance"),
        ("targets", "body targets"),
        ("scale", "body scale"),
        ("pose", "body pose"),
        ("layers", "clothing layers"),
        ("digits", "hand and foot settings"),
    ] {
        if meaningful(&project.document[key]) {
            preserved_only.push(label.into());
        }
    }
    if meaningful(head) {
        preserved_only.push("head sculpt, fit and topology-specific settings".into());
    }
    if has_raw_expression(head) {
        preserved_only.push("raw expression overrides".into());
    }
    if !project.attachments.is_empty() {
        preserved_only.push("embedded DNA and authored references".into());
    }
    if project.wardrobe.is_some() || project.faces.is_some() || project.lips.is_some() {
        preserved_only.push("authoring libraries".into());
    }
    let report = HandoffReport {
        schema: SCHEMA.into(),
        project_name: project.document["name"]
            .as_str()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .unwrap_or("Humanoit character")
            .into(),
        source_project: receipt(archive, &archive_bytes),
        source_glb: receipt(glb, &glb_bytes),
        pose,
        glb_expression_controls: controls,
        applied_controls,
        mappings,
        preserved_only,
        character_revision: None,
    };
    Ok((report, archive_bytes, glb_bytes))
}

fn has_raw_expression(head: &Value) -> bool {
    head["rawExpression"]
        .as_object()
        .is_some_and(|raw| !raw.is_empty())
}

fn expression_mappings(
    head: &Value,
    controls: &BTreeSet<String>,
    pose: ExportPose,
) -> (Vec<ExpressionMapping>, BTreeMap<String, f32>) {
    let has_raw = has_raw_expression(head);
    let expression = &head["expression"];
    let overlaps_blink = expression["blink"]
        .as_f64()
        .is_some_and(|value| value != 0.0)
        && ["blinkL", "blinkR"]
            .iter()
            .any(|name| expression[name].as_f64().is_some_and(|value| value != 0.0));
    let mut mappings = Vec::new();
    let mut applied_controls = BTreeMap::new();
    if let Some(settings) = expression.as_object() {
        for (setting, value) in settings {
            if value.as_f64() == Some(0.0) {
                continue;
            }
            let (control, status) =
                if overlaps_blink && matches!(setting.as_str(), "blink" | "blinkL" | "blinkR") {
                    (None, MappingStatus::OverlappingExpressionControls)
                } else {
                    resolve_expression(setting, value, controls, has_raw, pose)
                };
            if let (Some(control), MappingStatus::Applied) = (&control, status) {
                applied_controls.insert(control.clone(), value.as_f64().unwrap().abs() as f32);
            }
            mappings.push(ExpressionMapping {
                setting: setting.clone(),
                authored_value: value.clone(),
                control,
                status,
            });
        }
    } else if !expression.is_null() && expression.as_str() != Some("neutral") {
        mappings.push(ExpressionMapping {
            setting: "expression preset".into(),
            authored_value: expression.clone(),
            control: None,
            status: MappingStatus::Unsupported,
        });
    }
    (mappings, applied_controls)
}

fn meaningful(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
        _ => true,
    }
}

fn resolve_expression(
    setting: &str,
    value: &Value,
    available: &BTreeSet<String>,
    raw: bool,
    pose: ExportPose,
) -> (Option<String>, MappingStatus) {
    let amount = value.as_f64().unwrap_or(f64::NAN);
    let Some(channel) = EXPRESSIONS
        .iter()
        .find(|channel| channel.setting == setting)
    else {
        return (None, MappingStatus::Unsupported);
    };
    let minimum = if channel.negative.is_empty() {
        0.0
    } else {
        -1.0
    };
    if !(minimum..=1.0).contains(&amount) {
        return (None, MappingStatus::OutOfRange);
    }
    let candidates = if amount < 0.0 {
        channel.negative
    } else {
        channel.positive
    };
    let targets: Vec<_> = candidates
        .iter()
        .filter(|name| available.contains(**name))
        .collect();
    match targets.as_slice() {
        [] => (None, MappingStatus::MissingTarget),
        [control] => {
            let status = if raw {
                MappingStatus::RawExpressionOverride
            } else if pose == ExportPose::PreserveExportedPose {
                MappingStatus::KeptExportedPose
            } else {
                MappingStatus::Applied
            };
            (Some((**control).into()), status)
        }
        _ => (None, MappingStatus::AmbiguousTarget),
    }
}

fn glb_controls(bytes: &[u8]) -> Result<BTreeSet<String>, HandoffError> {
    if bytes.get(..8) != Some(b"glTF\x02\0\0\0") || bytes.get(16..20) != Some(b"JSON") {
        return Err(HandoffError::Glb);
    }
    let read_u32 = |start| {
        bytes
            .get(start..start + 4)
            .map(|raw| u32::from_le_bytes(raw.try_into().unwrap()) as usize)
    };
    let length = read_u32(8).ok_or(HandoffError::Glb)?;
    let json_length = read_u32(12).ok_or(HandoffError::Glb)?;
    if length != bytes.len()
        || json_length == 0
        || json_length % 4 != 0
        || json_length > 16 * 1024 * 1024
    {
        return Err(HandoffError::Glb);
    }
    let document: Value =
        serde_json::from_slice(bytes.get(20..20 + json_length).ok_or(HandoffError::Glb)?)?;
    if document["asset"]["version"].as_str() != Some("2.0")
        || ["buffers", "images"].iter().any(|key| {
            document[key].as_array().is_some_and(|entries| {
                entries.iter().any(|entry| {
                    entry.get("uri").is_some_and(|uri| {
                        !uri.as_str().is_some_and(|uri| uri.starts_with("data:"))
                    })
                })
            })
        })
    {
        return Err(HandoffError::Glb);
    }
    let meshes = document["meshes"]
        .as_array()
        .filter(|meshes| !meshes.is_empty())
        .ok_or(HandoffError::Glb)?;
    let mut controls = BTreeSet::new();
    for mesh in meshes {
        let Some(names) = mesh["extras"]["targetNames"].as_array() else {
            continue;
        };
        let Some(primitives) = mesh["primitives"].as_array() else {
            continue;
        };
        for (index, name) in names.iter().enumerate() {
            let Some(name) = name.as_str() else { continue };
            if !primitives.iter().any(|primitive| {
                primitive["targets"]
                    .as_array()
                    .and_then(|targets| targets.get(index))
                    .is_some_and(|target| target["POSITION"].is_u64())
            }) {
                continue;
            }
            let (control, _) = authored_morph_control(name, 0.0);
            if control.starts_with("face/") && control != "face/morph" {
                controls.insert(control);
            }
        }
    }
    Ok(controls)
}

fn receipt(path: &Path, bytes: &[u8]) -> SourceReceipt {
    SourceReceipt {
        name: path
            .file_name()
            .unwrap_or(path.as_os_str())
            .to_string_lossy()
            .into_owned(),
        sha256: format!("{:x}", Sha256::digest(bytes)),
        bytes: bytes.len() as u64,
    }
}

fn read(path: &Path, limit: u64) -> Result<Vec<u8>, HandoffError> {
    if !fs::metadata(path)?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "expected a regular file",
        )
        .into());
    }
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(HandoffError::Size);
    }
    Ok(bytes)
}

fn save_file(path: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    let mut file = File::create_new(path)?;
    let result = file.write_all(bytes).and_then(|()| file.sync_all());
    if result.is_err() {
        drop(file);
        let _ = fs::remove_file(path);
    }
    result
}
