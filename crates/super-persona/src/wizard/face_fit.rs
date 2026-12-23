//! Review pinned offline face-control proposals against the chosen assets.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{MAX_SNAPSHOT, PersonaWizard, Review, Stage, WizardError, folder, unique_id, verify};
use crate::{authored_morph_control, fit_landmarks_to_proposal};

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct FitErrorSummary {
    pub samples: usize,
    pub baseline_rms_pixels: f64,
    pub fitted_rms_pixels: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FaceFitCandidate {
    pub relative_path: String,
    pub sha256: String,
    pub controls: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controls_at_bounds: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub authored_prior_pixels: Option<f64>,
    pub holdout: BTreeMap<String, FitErrorSummary>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rejected_by_view: BTreeMap<String, usize>,
    pub review: Review,
}

#[derive(Deserialize)]
struct View {
    holdout: FitErrorSummary,
}

#[derive(Deserialize)]
struct RejectedMark {
    view: String,
    vertex: usize,
}

#[derive(Deserialize)]
struct Proposal {
    schema: String,
    source_sha256: String,
    reference_sha256: BTreeMap<String, String>,
    node: usize,
    primitive: usize,
    controls: BTreeMap<String, f32>,
    #[serde(default)]
    authored_prior_pixels: Option<f64>,
    views: BTreeMap<String, View>,
    #[serde(default)]
    rejected_marks: Vec<RejectedMark>,
}

fn read_proposal(source: &Path) -> Result<Vec<u8>, WizardError> {
    let mut bytes = Vec::new();
    if !source.is_file()
        || source
            .extension()
            .is_none_or(|extension| extension != "json")
    {
        return Err(WizardError::FitProposal);
    }
    File::open(source)?
        .take(MAX_SNAPSHOT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_SNAPSHOT {
        return Err(WizardError::FitProposal);
    }
    Ok(bytes)
}

fn validate_controls(source: &Path, proposal: &Proposal) -> Result<usize, WizardError> {
    let mut file = File::open(source)?;
    let mut header = [0; 20];
    file.read_exact(&mut header)?;
    let length = u32::from_le_bytes(header[12..16].try_into().expect("GLB JSON size"));
    if &header[16..20] != b"JSON" || length > 16 * 1024 * 1024 {
        return Err(WizardError::FitControls);
    }
    let mut info = vec![0; length as usize];
    file.read_exact(&mut info)?;
    let gltf: Value = serde_json::from_slice(&info)?;
    let node = &gltf["nodes"][proposal.node];
    let mesh = node["mesh"].as_u64().ok_or(WizardError::FitControls)?;
    let mesh = &gltf["meshes"][mesh as usize];
    let targets = mesh["primitives"][proposal.primitive]["targets"]
        .as_array()
        .ok_or(WizardError::FitControls)?;
    let names = mesh["extras"]["targetNames"]
        .as_array()
        .ok_or(WizardError::FitControls)?;
    let weights = node["weights"]
        .as_array()
        .or_else(|| mesh["weights"].as_array());
    let mut authored = BTreeMap::new();
    for (index, (target, name)) in targets.iter().zip(names).enumerate() {
        let Some(name) = name.as_str().filter(|_| target["POSITION"].is_u64()) else {
            continue;
        };
        let default = weights
            .and_then(|values| values.get(index))
            .and_then(Value::as_f64)
            .unwrap_or_default() as f32;
        let (key, control) = authored_morph_control(name, default);
        if proposal.controls.contains_key(&key) && authored.insert(key, control).is_some() {
            return Err(WizardError::FitControls);
        }
    }
    if proposal.controls.is_empty() || proposal.controls.len() > 64 {
        return Err(WizardError::FitControls);
    }
    let mut at_bounds = 0;
    for (name, &amount) in &proposal.controls {
        let control = authored.get(name).ok_or(WizardError::FitControls)?;
        if !name.starts_with("face/")
            || !amount.is_finite()
            || amount < control.min
            || amount > control.max
        {
            return Err(WizardError::FitControls);
        }
        at_bounds += usize::from(amount == control.min || amount == control.max);
    }
    Ok(at_bounds)
}

pub(super) fn load(
    wizard: &PersonaWizard,
    snapshot: &Path,
    file: &Path,
) -> Result<(FaceFitCandidate, BTreeMap<String, f32>), WizardError> {
    let file = file.canonicalize()?;
    let relative_path = file
        .strip_prefix(folder(snapshot))
        .map_err(|_| WizardError::SourcePath)?
        .components()
        .map(|part| part.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()
        .ok_or(WizardError::SourcePath)?
        .join("/");
    let bytes = read_proposal(&file)?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    validate(wizard, snapshot, relative_path, sha256, &bytes)
}

pub(super) fn generate(
    wizard: &PersonaWizard,
    snapshot: &Path,
    request: &Path,
) -> Result<Vec<u8>, WizardError> {
    let request = request.canonicalize()?;
    if !request.starts_with(folder(snapshot))
        || !request.is_file()
        || request.extension().is_none_or(|part| part != "json")
    {
        return Err(WizardError::SourcePath);
    }
    for stage in [Stage::Front, Stage::Profile] {
        let reference = wizard
            .stages
            .get(&stage)
            .ok_or(WizardError::Missing(stage))?;
        if reference.review != Review::Approved {
            return Err(WizardError::ReviewRequired(vec![stage]));
        }
    }
    let assembly = wizard
        .stages
        .get(&Stage::Assembly)
        .ok_or(WizardError::Missing(Stage::Assembly))?;
    let source = verify(snapshot, Stage::Assembly, assembly)?;
    fit_landmarks_to_proposal(&source, &request)
        .map_err(|error| WizardError::LandmarkFit(error.to_string()))
}

pub(super) fn save_generated(
    wizard: &PersonaWizard,
    snapshot: &Path,
    bytes: &[u8],
) -> Result<FaceFitCandidate, WizardError> {
    let sha256 = format!("{:x}", Sha256::digest(bytes));
    if let Some(previous) = &wizard.face_fit
        && previous.sha256 == sha256
        && let Ok((candidate, _)) = load(
            wizard,
            snapshot,
            &folder(snapshot).join(&previous.relative_path),
        )
        && candidate.sha256 == sha256
    {
        return Ok(candidate);
    }
    let relative_path = format!("{}.face-fit.json", unique_id());
    let (candidate, _) = validate(wizard, snapshot, relative_path, sha256, bytes)?;
    let output = folder(snapshot).join(&candidate.relative_path);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&output)?;
    if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(output);
        return Err(error.into());
    }
    Ok(candidate)
}

fn validate(
    wizard: &PersonaWizard,
    snapshot: &Path,
    relative_path: String,
    sha256: String,
    bytes: &[u8],
) -> Result<(FaceFitCandidate, BTreeMap<String, f32>), WizardError> {
    if bytes.len() as u64 > MAX_SNAPSHOT {
        return Err(WizardError::FitProposal);
    }
    let proposal: Proposal = serde_json::from_slice(bytes)?;
    if proposal.schema != "persona.face-fit-proposal/1"
        || proposal.reference_sha256.len() != 2
        || proposal.views.len() != 2
        || proposal.rejected_marks.len() > 512
        || proposal
            .authored_prior_pixels
            .is_some_and(|pixels| !pixels.is_finite() || pixels < 0.0)
    {
        return Err(WizardError::FitProposal);
    }
    let mut holdout = BTreeMap::new();
    for (name, stage) in [("front", Stage::Front), ("profile", Stage::Profile)] {
        let candidate = wizard
            .stages
            .get(&stage)
            .ok_or(WizardError::Missing(stage))?;
        if candidate.review != Review::Approved {
            return Err(WizardError::ReviewRequired(vec![stage]));
        }
        if proposal.reference_sha256.get(name) != Some(&candidate.sha256) {
            return Err(WizardError::FitReferences);
        }
        verify(snapshot, stage, candidate)?;
        let error = &proposal
            .views
            .get(name)
            .ok_or(WizardError::FitProposal)?
            .holdout;
        if error.samples == 0
            || [error.baseline_rms_pixels, error.fitted_rms_pixels]
                .into_iter()
                .any(|value| !value.is_finite() || value < 0.0)
        {
            return Err(WizardError::FitProposal);
        }
        holdout.insert(name.into(), error.clone());
    }
    let mut rejected_by_view = BTreeMap::new();
    let mut unique_rejections = BTreeSet::new();
    for mark in &proposal.rejected_marks {
        if !holdout.contains_key(&mark.view) || !unique_rejections.insert((&mark.view, mark.vertex))
        {
            return Err(WizardError::FitProposal);
        }
        *rejected_by_view.entry(mark.view.clone()).or_default() += 1;
    }
    let assembly = wizard
        .stages
        .get(&Stage::Assembly)
        .ok_or(WizardError::Missing(Stage::Assembly))?;
    if proposal.source_sha256 != assembly.sha256 {
        return Err(WizardError::FitReferences);
    }
    let source = verify(snapshot, Stage::Assembly, assembly)?;
    let at_bounds = validate_controls(&source, &proposal)?;
    Ok((
        FaceFitCandidate {
            relative_path,
            sha256,
            controls: proposal.controls.len(),
            controls_at_bounds: Some(at_bounds),
            authored_prior_pixels: proposal.authored_prior_pixels,
            holdout,
            rejected_by_view,
            review: Review::Pending,
        },
        proposal.controls,
    ))
}
