// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Durable offline workflow for references, review, and character publication.

mod face_fit;

use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use foreplay_persona::provider_jobs::{
    ArtifactFormat, Provider, ProviderJobLedger, ProviderJobState,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

pub use face_fit::{FaceFitCandidate, FitErrorSummary};

use crate::{
    CharacterDocument, CharacterDocumentError, CharacterSourceOrigin, CharacterSourceProvenance,
};

pub const WIZARD_SCHEMA: &str = "foreplay.persona.wizard/1";
const MAX_SNAPSHOT: u64 = 1_048_576;
const MAX_SOURCE: u64 = 256 * 1024 * 1024;
static SAVE_IDS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Stage {
    Front,
    Profile,
    Preview,
    Body,
    Face,
    Hair,
    Outfit,
    Assembly,
}

impl Stage {
    fn accepts(self, format: ArtifactFormat) -> bool {
        match self {
            Self::Front | Self::Profile | Self::Preview => {
                matches!(format, ArtifactFormat::Png | ArtifactFormat::Jpeg)
            }
            Self::Body | Self::Face | Self::Hair | Self::Outfit | Self::Assembly => {
                format == ArtifactFormat::Glb
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Review {
    Pending,
    Approved,
    ChangesRequested,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderReceipt {
    pub job_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub task: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub provider: Provider,
    pub request_digest: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    pub relative_path: String,
    pub format: ArtifactFormat,
    pub bytes: u64,
    pub sha256: String,
    pub provenance: CharacterSourceProvenance,
    pub provider_receipt: Option<ProviderReceipt>,
    pub review: Review,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PersonaWizard {
    schema: String,
    pub project_id: String,
    pub title: String,
    pub revision: u64,
    pub stages: BTreeMap<Stage, Candidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_fit: Option<FaceFitCandidate>,
}

#[derive(Debug, Error)]
pub enum WizardError {
    #[error("wizard I/O: {0}")]
    Io(#[from] io::Error),
    #[error("wizard JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("character publication: {0}")]
    Character(#[from] CharacterDocumentError),
    #[error("expected a local .wizard.json beneath an existing folder")]
    SnapshotPath,
    #[error("wizard already exists")]
    Exists,
    #[error("wizard snapshot exceeds its size budget or has an unsupported schema")]
    Snapshot,
    #[error("expected wizard revision {expected}, current revision is {current}")]
    Conflict { expected: u64, current: u64 },
    #[error("wizard revision exhausted")]
    Revision,
    #[error("enter a nonempty title and source label under 256 bytes")]
    Label,
    #[error("source must be a regular file inside the wizard folder")]
    SourcePath,
    #[error("candidate has an invalid format or size for {0:?}")]
    Format(Stage),
    #[error("candidate for {0:?} is missing")]
    Missing(Stage),
    #[error("candidate for {0:?} changed after intake")]
    Changed(Stage),
    #[error(
        "the provider receipt is missing, belongs to another wizard, or does not match the asset"
    )]
    Receipt,
    #[error("review required for stages {0:?}")]
    ReviewRequired(Vec<Stage>),
    #[error("use a calibrated face fit JSON with two reference receipts and holdout measurements")]
    FitProposal,
    #[error("the fitted proposal does not match the reviewed reference images or assembly GLB")]
    FitReferences,
    #[error("the fitted proposal contains unknown or out-of-range face controls")]
    FitControls,
    #[error("review the fitted controls before approving or publishing the assembly")]
    FitReview,
    #[error("calibrated landmarks: {0}")]
    LandmarkFit(String),
}

impl PersonaWizard {
    pub fn create(path: &Path, title: &str) -> Result<Self, WizardError> {
        let path = snapshot_path(path)?;
        let _lock = lock(&path)?;
        match fs::symlink_metadata(&path) {
            Ok(_) => return Err(WizardError::Exists),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        if !valid_label(title) {
            return Err(WizardError::Label);
        }
        let wizard = Self {
            schema: WIZARD_SCHEMA.into(),
            project_id: unique_id(),
            title: title.into(),
            revision: 0,
            stages: BTreeMap::new(),
            face_fit: None,
        };
        wizard.save(&path)?;
        Ok(wizard)
    }

    pub fn open(path: &Path) -> Result<Self, WizardError> {
        Self::read(&snapshot_path(path)?)
    }

    pub fn record_local(
        path: &Path,
        expected: u64,
        stage: Stage,
        source: &Path,
        provenance: CharacterSourceProvenance,
    ) -> Result<Self, WizardError> {
        Self::update(path, expected, |wizard, path| {
            wizard.put(stage, candidate(path, stage, source, provenance)?);
            Ok(())
        })
    }

    /// Attach a result previously downloaded and verified by the provider ledger.
    /// This path performs no network operations.
    pub fn attach_provider(
        path: &Path,
        expected: u64,
        stage: Stage,
        source: &Path,
        ledger: &ProviderJobLedger,
        job_id: &str,
    ) -> Result<Self, WizardError> {
        Self::update(path, expected, |wizard, path| {
            let job = ledger.get(job_id).map_err(|_| WizardError::Receipt)?;
            let (task, response_id, artifact) = match job.state() {
                ProviderJobState::Ready { task, artifact } => (task.clone(), None, artifact),
                ProviderJobState::ResponseReady { response, artifact } => {
                    (String::new(), response.clone(), artifact)
                }
                _ => return Err(WizardError::Receipt),
            };
            let provider = job.request().provider;
            let (origin, label) = match provider {
                Provider::Meshy => (CharacterSourceOrigin::Meshy, "Meshy"),
                Provider::Tripo => (CharacterSourceOrigin::Tripo, "Tripo"),
                Provider::NanoBanana => (CharacterSourceOrigin::Other, "Nano Banana"),
            };
            let mut record = candidate(
                path,
                stage,
                source,
                CharacterSourceProvenance {
                    origin,
                    label: format!("{label} result"),
                },
            )?;
            if job.request().project != wizard.project_id
                || artifact.format != record.format
                || artifact.sha256 != record.sha256
                || artifact.bytes != record.bytes
            {
                return Err(WizardError::Receipt);
            }
            record.provider_receipt = Some(ProviderReceipt {
                job_id: job_id.into(),
                task,
                response_id,
                provider,
                request_digest: job.review_digest(),
            });
            wizard.put(stage, record);
            Ok(())
        })
    }

    pub fn review(
        path: &Path,
        expected: u64,
        stage: Stage,
        decision: Review,
    ) -> Result<Self, WizardError> {
        Self::update(path, expected, |wizard, path| {
            let candidate = wizard
                .stages
                .get(&stage)
                .ok_or(WizardError::Missing(stage))?;
            if decision == Review::Approved {
                if stage == Stage::Assembly {
                    wizard.verify_inputs(path)?;
                    wizard.verified_face_fit(path, true)?;
                }
                verify(path, stage, candidate)?;
            }
            if candidate.review != decision {
                wizard
                    .stages
                    .get_mut(&stage)
                    .expect("review stage exists")
                    .review = decision;
                if stage != Stage::Assembly {
                    wizard.invalidate_assembly();
                }
                if matches!(stage, Stage::Front | Stage::Profile) {
                    wizard.invalidate_face_fit();
                }
            }
            Ok(())
        })
    }

    pub fn clear(path: &Path, expected: u64, stage: Stage) -> Result<Self, WizardError> {
        Self::update(path, expected, |wizard, _| {
            if wizard.stages.remove(&stage).is_some() {
                if stage != Stage::Assembly {
                    wizard.invalidate_assembly();
                }
                if matches!(stage, Stage::Front | Stage::Profile | Stage::Assembly) {
                    wizard.invalidate_face_fit();
                }
            }
            Ok(())
        })
    }

    /// Stages preventing an assembly review. Absent optional inputs are skipped.
    pub fn pending_inputs(&self) -> Vec<Stage> {
        let mut blocked: Vec<_> = self
            .stages
            .iter()
            .filter(|(stage, value)| **stage != Stage::Assembly && value.review != Review::Approved)
            .map(|(&stage, _)| stage)
            .collect();
        if !self.stages.contains_key(&Stage::Body) {
            blocked.push(Stage::Body);
        }
        blocked.sort();
        blocked
    }

    pub fn publish(
        path: &Path,
        expected: u64,
        output: &Path,
    ) -> Result<CharacterDocument, WizardError> {
        let path = snapshot_path(path)?;
        let _lock = lock(&path)?;
        let wizard = Self::read(&path)?;
        wizard.check_revision(expected)?;
        wizard.verify_inputs(&path)?;
        let assembly = wizard
            .stages
            .get(&Stage::Assembly)
            .ok_or(WizardError::Missing(Stage::Assembly))?;
        if assembly.review != Review::Approved {
            return Err(WizardError::ReviewRequired(vec![Stage::Assembly]));
        }
        let source = verify(&path, Stage::Assembly, assembly)?;
        let controls = wizard.verified_face_fit(&path, true)?;
        Ok(CharacterDocument::create_verified_with_controls(
            output,
            &source,
            assembly.provenance.clone(),
            &assembly.sha256,
            assembly.bytes,
            controls,
        )?)
    }

    /// Records measurements and author-assigned controls without changing the GLB.
    pub fn record_face_fit(
        path: &Path,
        expected: u64,
        proposal: &Path,
    ) -> Result<Self, WizardError> {
        Self::update(path, expected, |wizard, path| {
            let (candidate, _) = face_fit::load(wizard, path, proposal)?;
            wizard.put_face_fit(candidate);
            Ok(())
        })
    }

    /// Fit a local landmark request with the Wizard's pinned assembly and attach
    /// a pending proposal. The computation runs outside the project write lock.
    pub fn generate_face_fit(
        path: &Path,
        expected: u64,
        request: &Path,
    ) -> Result<Self, WizardError> {
        let path = snapshot_path(path)?;
        let wizard = Self::read(&path)?;
        wizard.check_revision(expected)?;
        let bytes = face_fit::generate(&wizard, &path, request)?;
        Self::update(&path, expected, |wizard, path| {
            let candidate = face_fit::save_generated(wizard, path, &bytes)?;
            wizard.put_face_fit(candidate);
            Ok(())
        })
    }

    fn put_face_fit(&mut self, mut candidate: FaceFitCandidate) {
        if let Some(old) = &self.face_fit {
            candidate.review = old.review;
            let mut previous = old.clone();
            // Fill derived measurements absent from older snapshots.
            previous.controls_at_bounds =
                previous.controls_at_bounds.or(candidate.controls_at_bounds);
            previous.authored_prior_pixels = previous
                .authored_prior_pixels
                .or(candidate.authored_prior_pixels);
            if previous.rejected_by_view.is_empty() {
                previous
                    .rejected_by_view
                    .clone_from(&candidate.rejected_by_view);
            }
            if candidate == previous {
                self.face_fit = Some(candidate);
                return;
            }
            candidate.review = Review::Pending;
        }
        self.face_fit = Some(candidate);
        self.invalidate_assembly();
    }

    pub fn review_face_fit(
        path: &Path,
        expected: u64,
        review: Review,
    ) -> Result<Self, WizardError> {
        Self::update(path, expected, |wizard, path| {
            if review == Review::Approved {
                wizard.verified_face_fit(path, false)?;
            }
            let candidate = wizard.face_fit.as_mut().ok_or(WizardError::FitProposal)?;
            if candidate.review != review {
                candidate.review = review;
                wizard.invalidate_assembly();
            }
            Ok(())
        })
    }

    pub fn clear_face_fit(path: &Path, expected: u64) -> Result<Self, WizardError> {
        Self::update(path, expected, |wizard, _| {
            if wizard.face_fit.take().is_some() {
                wizard.invalidate_assembly();
            }
            Ok(())
        })
    }

    fn verified_face_fit(
        &self,
        path: &Path,
        require_review: bool,
    ) -> Result<BTreeMap<String, f32>, WizardError> {
        let Some(fit) = &self.face_fit else {
            return Ok(BTreeMap::new());
        };
        if require_review && fit.review != Review::Approved {
            return Err(WizardError::FitReview);
        }
        let relative = Path::new(&fit.relative_path);
        if relative.as_os_str().is_empty()
            || relative
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(WizardError::SourcePath);
        }
        let (mut checked, controls) = face_fit::load(self, path, &folder(path).join(relative))?;
        checked.review = fit.review;
        if fit.controls_at_bounds.is_none() {
            checked.controls_at_bounds = None;
        }
        if fit.authored_prior_pixels.is_none() {
            checked.authored_prior_pixels = None;
        }
        if fit.rejected_by_view.is_empty() {
            checked.rejected_by_view.clear();
        }
        if &checked != fit {
            return Err(WizardError::FitProposal);
        }
        Ok(controls)
    }

    fn check_revision(&self, expected: u64) -> Result<(), WizardError> {
        if self.revision != expected {
            return Err(WizardError::Conflict {
                expected,
                current: self.revision,
            });
        }
        Ok(())
    }

    fn verify_inputs(&self, path: &Path) -> Result<(), WizardError> {
        let blocked = self.pending_inputs();
        if !blocked.is_empty() {
            return Err(WizardError::ReviewRequired(blocked));
        }
        for (&stage, candidate) in &self.stages {
            if stage != Stage::Assembly {
                verify(path, stage, candidate)?;
            }
        }
        Ok(())
    }

    fn put(&mut self, stage: Stage, candidate: Candidate) {
        if self.stages.get(&stage).is_some_and(|existing| {
            existing.sha256 == candidate.sha256
                && existing.relative_path == candidate.relative_path
                && existing.provenance == candidate.provenance
                && existing.provider_receipt == candidate.provider_receipt
        }) {
            return;
        }
        self.stages.insert(stage, candidate);
        if stage != Stage::Assembly {
            self.invalidate_assembly();
        }
        if matches!(stage, Stage::Front | Stage::Profile | Stage::Assembly) {
            self.invalidate_face_fit();
        }
    }

    fn invalidate_face_fit(&mut self) {
        if let Some(fit) = &mut self.face_fit {
            fit.review = Review::Pending;
        }
    }

    fn invalidate_assembly(&mut self) {
        if let Some(assembly) = self.stages.get_mut(&Stage::Assembly) {
            assembly.review = Review::Pending;
        }
    }

    fn update(
        path: &Path,
        expected: u64,
        edit: impl FnOnce(&mut Self, &Path) -> Result<(), WizardError>,
    ) -> Result<Self, WizardError> {
        let path = snapshot_path(path)?;
        let _lock = lock(&path)?;
        let mut wizard = Self::read(&path)?;
        wizard.check_revision(expected)?;
        let previous = wizard.clone();
        edit(&mut wizard, &path)?;
        if wizard != previous {
            wizard.revision = expected.checked_add(1).ok_or(WizardError::Revision)?;
            wizard.save(&path)?;
        }
        Ok(wizard)
    }

    fn read(path: &Path) -> Result<Self, WizardError> {
        if !fs::symlink_metadata(path)?.is_file() {
            return Err(WizardError::SnapshotPath);
        }
        let mut bytes = Vec::new();
        File::open(path)?
            .take(MAX_SNAPSHOT + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_SNAPSHOT {
            return Err(WizardError::Snapshot);
        }
        let wizard: Self = serde_json::from_slice(&bytes)?;
        if wizard.schema != WIZARD_SCHEMA
            || !valid_label(&wizard.title)
            || !valid_label(&wizard.project_id)
        {
            return Err(WizardError::Snapshot);
        }
        Ok(wizard)
    }

    fn save(&self, path: &Path) -> Result<(), WizardError> {
        let bytes = serde_json::to_vec_pretty(self)?;
        if bytes.len() as u64 > MAX_SNAPSHOT {
            return Err(WizardError::Snapshot);
        }
        let temp = path.with_file_name(format!(".{}.tmp", unique_id()));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        let result = file.write_all(&bytes).and_then(|()| file.sync_all());
        drop(file);
        let result = result.and_then(|()| fs::rename(&temp, path));
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result?;
        #[cfg(unix)]
        File::open(folder(path))?.sync_all()?;
        Ok(())
    }
}

fn unique_id() -> String {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let sequence = SAVE_IDS.fetch_add(1, Ordering::Relaxed);
    format!("wizard-{}-{stamp:x}-{sequence}", std::process::id())
}

fn valid_label(label: &str) -> bool {
    !label.trim().is_empty() && label.len() <= 256 && !label.chars().any(char::is_control)
}

fn folder(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn snapshot_path(path: &Path) -> Result<PathBuf, WizardError> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| name.ends_with(".wizard.json") && name.len() > ".wizard.json".len())
        .ok_or(WizardError::SnapshotPath)?;
    Ok(folder(path).canonicalize()?.join(name))
}

fn lock(path: &Path) -> Result<File, WizardError> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path.with_file_name(".persona-wizard.lock"))?;
    file.lock()?;
    Ok(file)
}

fn candidate(
    path: &Path,
    stage: Stage,
    source: &Path,
    provenance: CharacterSourceProvenance,
) -> Result<Candidate, WizardError> {
    if !valid_label(&provenance.label) {
        return Err(WizardError::Label);
    }
    let source = source.canonicalize()?;
    let path_relative = source
        .strip_prefix(folder(path))
        .map_err(|_| WizardError::SourcePath)?;
    let relative_path = path_relative
        .components()
        .map(|component| component.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()
        .ok_or(WizardError::SourcePath)?
        .join("/");
    let (format, bytes, sha256) = source_receipt(stage, &source)?;
    Ok(Candidate {
        relative_path,
        format,
        bytes,
        sha256,
        provenance,
        provider_receipt: None,
        review: Review::Pending,
    })
}

fn verify(path: &Path, stage: Stage, candidate: &Candidate) -> Result<PathBuf, WizardError> {
    let source = resolve_candidate(path, candidate)?;
    let (format, bytes, sha256) = source_receipt(stage, &source)?;
    if candidate.format != format || candidate.bytes != bytes || candidate.sha256 != sha256 {
        return Err(WizardError::Changed(stage));
    }
    Ok(source)
}

pub(crate) fn resolve_candidate(
    path: &Path,
    candidate: &Candidate,
) -> Result<PathBuf, WizardError> {
    let relative = Path::new(&candidate.relative_path);
    if relative.as_os_str().is_empty()
        || relative
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
    {
        return Err(WizardError::SourcePath);
    }
    let source = folder(path).join(relative).canonicalize()?;
    if !source.starts_with(folder(path)) {
        return Err(WizardError::SourcePath);
    }
    Ok(source)
}

fn source_receipt(stage: Stage, path: &Path) -> Result<(ArtifactFormat, u64, String), WizardError> {
    let metadata = fs::metadata(path)?;
    let length = metadata.len();
    if !metadata.is_file() || !(12..=MAX_SOURCE).contains(&length) {
        return Err(WizardError::Format(stage));
    }
    let mut file = File::open(path)?;
    let mut header = [0; 12];
    file.read_exact(&mut header)?;
    let format = if header.starts_with(b"glTF\x02\x00\x00\x00")
        && u32::from_le_bytes(header[8..12].try_into().expect("GLB length")) as u64 == length
    {
        ArtifactFormat::Glb
    } else if header.starts_with(b"\x89PNG\r\n\x1a\n") {
        ArtifactFormat::Png
    } else if header.starts_with(&[0xff, 0xd8, 0xff]) {
        ArtifactFormat::Jpeg
    } else {
        return Err(WizardError::Format(stage));
    };
    if !stage.accepts(format) {
        return Err(WizardError::Format(stage));
    }
    let mut digest = Sha256::new();
    digest.update(header);
    let mut count = 12;
    let mut remaining = file.take(MAX_SOURCE + 1);
    let mut chunk = [0; 65_536];
    loop {
        let read = remaining.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        digest.update(&chunk[..read]);
        count += read as u64;
    }
    if count != length {
        return Err(WizardError::Format(stage));
    }
    Ok((format, length, format!("{:x}", digest.finalize())))
}
