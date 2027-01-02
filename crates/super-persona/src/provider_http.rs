// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Native provider transport for wizard drafts, approvals and resumable GLB jobs.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

use foreplay_persona::provider_jobs::{
    ArtifactFormat, CostEstimate, Operation, Provider, ProviderJobError, ProviderJobLedger,
    ProviderJobState, ProviderRequest, ProviderStatus,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;
use ureq::{Agent, Body, http::Response};

use crate::{
    CharacterDocumentError,
    character::glb_receipt,
    wizard::{PersonaWizard, Stage, WizardError},
};

mod capability;
pub mod nano_banana;
mod references;
mod tripo;

pub use capability::{
    PROVIDER_CAPABILITY_LEDGER_SCHEMA, ProviderCapability, ProviderCapabilityLedger,
    ProviderCapabilityState,
};
use references::ReferenceImage;
pub use references::{ReferenceReceipt, ReferenceView};

const JSON_LIMIT: u64 = 1_048_576;
const GLB_LIMIT: u64 = 256_000_000;

#[derive(Debug, Error)]
pub enum ProviderHttpError {
    #[error(transparent)]
    Ledger(#[from] ProviderJobError),
    #[error(
        "provider capability is not granted for this job; approve or explicitly grant it first"
    )]
    CapabilityNotGranted,
    #[error("provider capability was revoked; future provider work is blocked")]
    CapabilityRevoked,
    #[error(transparent)]
    Wizard(#[from] WizardError),
    #[error("provider file I/O: {0}")]
    Io(#[from] io::Error),
    #[error("invalid provider JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error(
        "supply a nonempty prompt up to 800 characters or approved reference views, and an explicit model; textured generation also requires a texture model"
    )]
    InvalidPayload,
    #[error(
        "Tripo requires a nonempty prompt up to 1024 characters or approved reference views, and a dated model version; PBR requires textures"
    )]
    InvalidTripoPayload,
    #[error("supply a supported Nano Banana model ID and a text prompt up to 8,192 bytes")]
    InvalidImageRequest,
    #[error(
        "select at most one front and one profile view; Meshy needs front first and Tripo needs front followed by one profile"
    )]
    ReferenceViews,
    #[error(
        "use a valid reviewed PNG or JPEG image within the provider's dimension and size limits"
    )]
    ReferenceImage,
    #[error("Nano Banana did not return a decodable PNG or JPEG image")]
    InvalidImageResponse,
    #[error("no completed response was saved locally; the submission remains unresolved")]
    NoImageResponse,
    #[error(
        "expected a new image path with the matching extension inside the wizard folder, or an identical existing image"
    )]
    ImageOutput,
    #[error("Tripo returned API error code {0}")]
    TripoErrorCode(u32),
    #[error("the generated output expired at the provider")]
    Expired,
    #[error(
        "provider response was malformed, used an unexpected task ID, or used an unsupported status"
    )]
    InvalidReceipt,
    #[error("provider receipt input differs from the approved request")]
    RecoveryMismatch,
    #[error(
        "the provider returned HTTP {status}; retry after {retry_after_seconds} seconds where applicable"
    )]
    Response {
        status: u16,
        retry_after_seconds: u64,
    },
    #[error("the provider request did not return a usable HTTP response")]
    Transport,
    #[error("the provider returned a GLB URL outside its asset host")]
    AssetHost,
    #[error("expected a self-contained GLB 2.0 model: {0}")]
    Glb(#[from] CharacterDocumentError),
    #[error("the ledger or response exceeds its size budget")]
    Size,
    #[error("set {0} for provider network commands")]
    Credential(&'static str),
    #[error(
        "expected a new .glb path inside the wizard folder, or a byte-identical saved download"
    )]
    Output,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MeshyTextRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt: Option<String>,
    ai_model: String,
    should_texture: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    texture_model: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    reference_views: Vec<ReferenceView>,
}

#[derive(Deserialize)]
struct MeshyTask {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    status: String,
    #[serde(default)]
    input: Value,
    #[serde(default)]
    output: Value,
}

impl MeshyTask {
    fn status(&self) -> Result<ProviderStatus, ProviderHttpError> {
        let status = match self.status.as_str() {
            "PENDING" | "IN_PROGRESS" => ProviderStatus::InProgress,
            "SUCCEEDED" => ProviderStatus::OutputAvailable,
            "FAILED" => ProviderStatus::Failed,
            "CANCELED" => ProviderStatus::Cancelled,
            _ => return Err(ProviderHttpError::InvalidReceipt),
        };
        Ok(status)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Generator {
    Meshy,
    Tripo,
}

impl Generator {
    pub fn credential_env(self) -> &'static str {
        match self {
            Self::Meshy => "MESHY_API_KEY",
            Self::Tripo => "TRIPO_API_KEY",
        }
    }

    fn endpoint(self, references: bool) -> (&'static str, &'static str, u16) {
        match (self, references) {
            (Self::Meshy, false) => ("https://api.meshy.ai/openapi/v2", "text-to-3d", 202),
            (Self::Meshy, true) => ("https://api.meshy.ai/openapi/v2", "multi-image-to-3d", 202),
            (Self::Tripo, false) => (
                "https://openapi.tripo3d.com/v3",
                "generation/text-to-model",
                200,
            ),
            (Self::Tripo, true) => (
                "https://openapi.tripo3d.com/v3",
                "generation/multiview-to-model",
                200,
            ),
        }
    }

    fn provider(self) -> Provider {
        match self {
            Self::Meshy => Provider::Meshy,
            Self::Tripo => Provider::Tripo,
        }
    }

    fn credit_label(self) -> &'static str {
        match self {
            Self::Meshy => "Meshy credits",
            Self::Tripo => "Tripo credits",
        }
    }

    fn asset_origins(self) -> &'static [&'static str] {
        match self {
            Self::Meshy => &["https://assets.meshy.ai/"],
            Self::Tripo => &["https://cdn.tripo3d.com/", "https://cdn.tripo3d.ai/"],
        }
    }
}

struct PreparedGeneration {
    payload: Vec<u8>,
    references: Vec<ReferenceImage>,
}

impl PreparedGeneration {
    fn operation(&self) -> Operation {
        if self.references.is_empty() {
            Operation::Generate
        } else {
            Operation::GenerateFromReferences
        }
    }
}

struct Task {
    id: String,
    status: ProviderStatus,
    matching_values: Value,
    output_url: Option<String>,
    expired: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProviderHttpReceipt {
    pub ledger: PathBuf,
    pub review_digest: String,
    pub request: ProviderRequest,
    pub state: ProviderJobState,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_after_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_task_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub references: Vec<ReferenceReceipt>,
}

#[derive(Debug)]
pub struct ProviderJobs {
    generator: Generator,
    files: WizardJobFiles,
}

impl ProviderJobs {
    pub fn open(wizard_path: &Path, generator: Generator) -> Result<Self, ProviderHttpError> {
        Ok(Self {
            generator,
            files: WizardJobFiles::open(wizard_path)?,
        })
    }

    /// Prepare a job and show the digest covering the model, prompt and caller's estimate.
    pub fn plan(
        &self,
        job: &str,
        request_file: &Path,
        credits: u64,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        self.plan_request(job, &request_file_bytes(request_file)?, credits)
    }

    pub fn plan_request(
        &self,
        job: &str,
        request: &[u8],
        credits: u64,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let payload = self.payload_request(request)?;
        let mut store = self.files.lock()?;
        store.ledger.draft(
            job,
            ProviderRequest {
                provider: self.generator.provider(),
                operation: payload.operation(),
                project: self.files.project.clone(),
                payload_digest: digest(&payload.payload),
                estimate: CostEstimate {
                    units: credits,
                    unit_name: self.generator.credit_label().into(),
                },
            },
        )?;
        store.save()?;
        let mut receipt = store.receipt(job, None)?;
        let request: Value = serde_json::from_slice(&payload.payload)?;
        let model_key = if self.generator == Generator::Meshy {
            "ai_model"
        } else {
            "model"
        };
        receipt.model = request[model_key].as_str().map(str::to_owned);
        if self.generator == Generator::Tripo {
            receipt.external_task_id = request["external_task_id"].as_str().map(str::to_owned);
        }
        receipt.references = payload
            .references
            .into_iter()
            .map(|image| image.receipt)
            .collect();
        Ok(receipt)
    }

    pub fn approve(
        &self,
        job: &str,
        review_digest: &str,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        store.ledger.approve(job, review_digest)?;
        let request = store.ledger.get(job)?.request().clone();
        store
            .capabilities
            .grant_on_approval(job, &request, review_digest);
        store.save()?;
        store.receipt(job, None)
    }

    /// Returns the persisted capability for this job (including a revocation),
    /// or `None` if this job has never been approved/granted.
    pub fn capability(&self, job: &str) -> Result<Option<ProviderCapability>, ProviderHttpError> {
        let store = self.files.lock()?;
        self.check_job(&store, job)?;
        Ok(store.capabilities.get(job).cloned())
    }

    /// Explicitly grants transport for this job and exact review digest. This
    /// does not approve a Draft job; `approve` is still required for network.
    /// It can re-grant after `revoke_capability`.
    pub fn grant_capability(
        &self,
        job: &str,
        review_digest: &str,
    ) -> Result<ProviderCapability, ProviderHttpError> {
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        let record = store.ledger.get(job)?;
        if record.review_digest() != review_digest {
            return Err(ProviderJobError::ApprovalMismatch.into());
        }
        let capability = store
            .capabilities
            .grant(job, record.request(), review_digest);
        store.save()?;
        Ok(capability)
    }

    /// Revokes the job's provider capability. Future submit/poll/recover/
    /// download transport checks return `CapabilityRevoked` before networking.
    pub fn revoke_capability(&self, job: &str) -> Result<ProviderCapability, ProviderHttpError> {
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        let Some(capability) = store.capabilities.revoke(job) else {
            return Err(ProviderHttpError::CapabilityNotGranted);
        };
        store.save()?;
        Ok(capability)
    }

    pub fn status(&self, job: &str) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let store = self.files.lock()?;
        self.check_job(&store, job)?;
        store.receipt(job, None)
    }

    pub fn submit(
        &self,
        client: &ProviderClient,
        job: &str,
        request_file: &Path,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        self.submit_request(client, job, &request_file_bytes(request_file)?)
    }

    pub fn submit_request(
        &self,
        client: &ProviderClient,
        job: &str,
        request: &[u8],
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let payload = self.payload_request(request)?;
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        self.check_client(client)?;
        store.ledger.begin_submission(job, &payload.payload)?;
        // Check capability before saving the Submitting intent or any network
        // call. A failed check leaves the persisted ledger at Approved.
        store.require_capability(job)?;
        store.save()?;

        let wire = match client.generation_body(&payload) {
            Ok(wire) => wire,
            Err(error) => {
                // The paid task endpoint has yet to be called. The artist may
                // explicitly retry with the same approval after an upload failure.
                store.ledger.record_rejected_submission(job)?;
                store.save()?;
                return Err(error);
            }
        };
        let (task, retry) = match client.create(
            &wire,
            payload.operation() == Operation::GenerateFromReferences,
        ) {
            Err(
                error @ ProviderHttpError::Response {
                    status: 400 | 401 | 402 | 403 | 429,
                    ..
                },
            ) => {
                store.ledger.record_rejected_submission(job)?;
                store.save()?;
                return Err(error);
            }
            result => result?,
        };
        store.ledger.record_task(job, &task.id)?;
        store.ledger.record_status(job, &task.id, task.status)?;
        store.save()?;
        store.receipt(job, Some(retry))
    }

    /// Recover a task ID from the provider account after an interrupted submission.
    pub fn recover(
        &self,
        client: &ProviderClient,
        job: &str,
        request_file: &Path,
        task_id: &str,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        self.recover_request(client, job, &request_file_bytes(request_file)?, task_id)
    }

    pub fn recover_request(
        &self,
        client: &ProviderClient,
        job: &str,
        request: &[u8],
        task_id: &str,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let approved_payload = self.payload_request(request)?;
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        let local = store.ledger.get(job)?;
        if local.state() != &ProviderJobState::Submitting {
            return Err(ProviderJobError::InvalidTransition.into());
        }
        if local.request().payload_digest != digest(&approved_payload.payload) {
            return Err(ProviderJobError::ApprovalMismatch.into());
        }
        self.check_client(client)?;
        store.require_capability(job)?;
        let references = approved_payload.operation() == Operation::GenerateFromReferences;
        let (task, retry) = client.read(task_id, references)?;
        let approved: serde_json::Map<String, Value> =
            serde_json::from_slice(&approved_payload.payload)?;
        let matches_input = match self.generator {
            Generator::Meshy => approved.iter().all(|(key, value)| {
                key == "reference_views" || task.matching_values.get(key) == Some(value)
            }),
            Generator::Tripo => task.matching_values.as_str().is_some_and(|external_id| {
                approved.get("external_task_id").and_then(Value::as_str) == Some(external_id)
            }),
        };
        if !matches_input
            || store.ledger.iter().any(|(other_id, other)| {
                other_id != job
                    && other.request().provider == self.generator.provider()
                    && matches!(other.state(),
                    ProviderJobState::InProgress { task }
                    | ProviderJobState::OutputAvailable { task }
                    | ProviderJobState::Ready { task, .. }
                    | ProviderJobState::Failed { task }
                    | ProviderJobState::Cancelled { task }
                    if task == task_id)
            })
        {
            return Err(ProviderHttpError::RecoveryMismatch);
        }
        store.ledger.record_task(job, task_id)?;
        store.ledger.record_status(job, task_id, task.status)?;
        store.save()?;
        store.receipt(job, Some(retry))
    }

    pub fn poll(
        &self,
        client: &ProviderClient,
        job: &str,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        let saved = store.ledger.get(job)?;
        let ProviderJobState::InProgress { task } = saved.state() else {
            return store.receipt(job, None);
        };
        self.check_client(client)?;
        store.require_capability(job)?;
        let (latest, retry) = client.read(
            task,
            saved.request().operation == Operation::GenerateFromReferences,
        )?;
        let status = latest.status;
        store.ledger.record_status(job, &latest.id, status)?;
        store.save()?;
        store.receipt(job, (status == ProviderStatus::InProgress).then_some(retry))
    }

    pub fn download(
        &self,
        client: &ProviderClient,
        job: &str,
        destination: &Path,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        let folder = parent(destination).canonicalize()?;
        if destination
            .extension()
            .is_none_or(|ext| !ext.eq_ignore_ascii_case("glb"))
            || !folder.starts_with(&self.files.wizard_folder)
        {
            return Err(ProviderHttpError::Output);
        }
        let destination = folder.join(destination.file_name().ok_or(ProviderHttpError::Output)?);
        if let ProviderJobState::Ready { artifact, .. } = store.ledger.get(job)?.state() {
            if file_matches(&destination, &artifact.sha256, artifact.bytes)? {
                return store.receipt(job, None);
            }
            return Err(ProviderHttpError::Output);
        }
        let saved = store.ledger.get(job)?;
        let ProviderJobState::OutputAvailable { task } = saved.state() else {
            return Err(ProviderJobError::InvalidTransition.into());
        };
        self.check_client(client)?;
        store.require_capability(job)?;
        let (latest, _) = client.read(
            task,
            saved.request().operation == Operation::GenerateFromReferences,
        )?;
        if latest.expired {
            return Err(ProviderHttpError::Expired);
        }
        if latest.status != ProviderStatus::OutputAvailable {
            return Err(ProviderHttpError::InvalidReceipt);
        }
        let asset_url = latest
            .output_url
            .as_deref()
            .ok_or(ProviderHttpError::InvalidReceipt)?;
        let bytes = client.download_glb(asset_url)?;
        let mut staged = tempfile::NamedTempFile::new_in(&folder)?;
        staged.write_all(&bytes)?;
        staged.as_file().sync_all()?;
        let (sha256, byte_count) = glb_receipt(staged.path())?;
        store
            .ledger
            .record_download(job, &latest.id, ArtifactFormat::Glb, &bytes)?;
        if let Err(error) = staged.persist_noclobber(&destination) {
            if error.error.kind() != io::ErrorKind::AlreadyExists {
                return Err(error.error.into());
            }
            if !file_matches(&destination, &sha256, byte_count)? {
                return Err(ProviderHttpError::Output);
            }
        }
        sync_folder(&folder)?;
        store.save()?;
        store.receipt(job, None)
    }

    pub fn attach(
        &self,
        job: &str,
        expected_wizard_revision: u64,
        stage: Stage,
        output: &Path,
    ) -> Result<PersonaWizard, ProviderHttpError> {
        let store = self.files.lock()?;
        self.check_job(&store, job)?;
        Ok(PersonaWizard::attach_provider(
            &self.files.wizard_path,
            expected_wizard_revision,
            stage,
            output,
            &store.ledger,
            job,
        )?)
    }

    fn payload_request(&self, bytes: &[u8]) -> Result<PreparedGeneration, ProviderHttpError> {
        if bytes.len() > REQUEST_LIMIT as usize {
            return Err(ProviderHttpError::Size);
        }
        match self.generator {
            Generator::Meshy => meshy_payload(bytes, &self.files),
            Generator::Tripo => tripo::payload(bytes, &self.files),
        }
    }

    fn check_client(&self, client: &ProviderClient) -> Result<(), ProviderHttpError> {
        if self.generator != client.generator {
            return Err(ProviderJobError::Invalid.into());
        }
        Ok(())
    }

    fn check_job(&self, store: &LockedLedger<'_>, job: &str) -> Result<(), ProviderHttpError> {
        let request = store.ledger.get(job)?.request();
        if request.project != self.files.project
            || request.provider != self.generator.provider()
            || !matches!(
                request.operation,
                Operation::Generate | Operation::GenerateFromReferences
            )
        {
            return Err(ProviderJobError::Invalid.into());
        }
        Ok(())
    }
}

#[derive(Debug)]
struct WizardJobFiles {
    wizard_path: PathBuf,
    wizard_folder: PathBuf,
    ledger: PathBuf,
    capabilities: PathBuf,
    project: String,
}

impl WizardJobFiles {
    fn open(wizard_path: &Path) -> Result<Self, ProviderHttpError> {
        let project = PersonaWizard::open(wizard_path)?.project_id;
        let wizard_folder = parent(wizard_path).canonicalize()?;
        let wizard_path =
            wizard_folder.join(wizard_path.file_name().ok_or(WizardError::SnapshotPath)?);
        let ledger = sibling_with_extension(&wizard_folder, &wizard_path, "jobs.json")?;
        let capabilities =
            sibling_with_extension(&wizard_folder, &wizard_path, "capabilities.json")?;
        Ok(Self {
            wizard_path,
            wizard_folder,
            ledger,
            capabilities,
            project,
        })
    }

    fn lock(&self) -> Result<LockedLedger<'_>, ProviderHttpError> {
        let lock_path = sibling_with_extension(&self.wizard_folder, &self.ledger, "lock")?;
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path)?;
        lock.lock()?;
        let ledger = match fs::symlink_metadata(&self.ledger) {
            Ok(metadata) if metadata.is_file() => {
                let bytes = read_limited(File::open(&self.ledger)?, JSON_LIMIT)?;
                serde_json::from_slice(&bytes)?
            }
            Ok(_) => return Err(ProviderHttpError::Output),
            Err(error) if error.kind() == io::ErrorKind::NotFound => ProviderJobLedger::default(),
            Err(error) => return Err(error.into()),
        };
        let capabilities = match fs::symlink_metadata(&self.capabilities) {
            Ok(metadata) if metadata.is_file() => {
                let bytes = read_limited(File::open(&self.capabilities)?, JSON_LIMIT)?;
                let capabilities: ProviderCapabilityLedger = serde_json::from_slice(&bytes)?;
                if !capabilities.valid_for(&self.project) {
                    return Err(ProviderJobError::Invalid.into());
                }
                capabilities
            }
            Ok(_) => return Err(ProviderHttpError::Output),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                ProviderCapabilityLedger::new(&self.project)
            }
            Err(error) => return Err(error.into()),
        };
        Ok(LockedLedger {
            path: &self.ledger,
            capabilities_path: &self.capabilities,
            ledger,
            capabilities,
            _lock: lock,
        })
    }
}

struct LockedLedger<'a> {
    path: &'a Path,
    capabilities_path: &'a Path,
    ledger: ProviderJobLedger,
    capabilities: ProviderCapabilityLedger,
    _lock: File,
}

impl LockedLedger<'_> {
    fn save(&self) -> Result<(), ProviderHttpError> {
        save_json_atomic(self.path, &self.ledger)?;
        save_json_atomic(self.capabilities_path, &self.capabilities)
    }

    /// Checks the persisted job-scoped capability immediately before a
    /// network or job-progress step. Revocation persists across reopen and is
    /// rejected even if the provider job is already approved.
    fn require_capability(&self, job: &str) -> Result<(), ProviderHttpError> {
        let record = self.ledger.get(job)?;
        let Some(capability) = self.capabilities.get(job) else {
            return Err(ProviderHttpError::CapabilityNotGranted);
        };
        if capability.state == ProviderCapabilityState::Revoked {
            return Err(ProviderHttpError::CapabilityRevoked);
        }
        if capability.project != record.request().project
            || capability.provider != record.request().provider
            || capability.operation != record.request().operation
            || capability.review_digest != record.review_digest()
        {
            return Err(ProviderHttpError::CapabilityNotGranted);
        }
        Ok(())
    }

    fn receipt(
        &self,
        job: &str,
        retry_after_seconds: Option<u64>,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let job = self.ledger.get(job)?;
        Ok(ProviderHttpReceipt {
            ledger: self.path.into(),
            review_digest: job.review_digest(),
            request: job.request().clone(),
            state: job.state().clone(),
            retry_after_seconds,
            external_task_id: None,
            model: None,
            references: Vec::new(),
        })
    }
}

fn save_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), ProviderHttpError> {
    let bytes = serde_json::to_vec_pretty(value)?;
    if bytes.len() as u64 > JSON_LIMIT {
        return Err(ProviderHttpError::Size);
    }
    let folder = parent(path);
    let mut staged = tempfile::NamedTempFile::new_in(folder)?;
    staged.write_all(&bytes)?;
    staged.as_file().sync_all()?;
    staged.persist(path).map_err(|error| error.error)?;
    sync_folder(folder)
}

pub struct ProviderClient {
    generator: Generator,
    agent: Agent,
    authorization: String,
    api: String,
    assets: Vec<String>,
}

impl std::fmt::Debug for ProviderClient {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("ProviderClient").finish_non_exhaustive()
    }
}

impl ProviderClient {
    pub fn new(generator: Generator, api_key: &str) -> Result<Self, ProviderHttpError> {
        if api_key.is_empty() || !api_key.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(ProviderHttpError::Credential(generator.credential_env()));
        }
        let config = Agent::config_builder()
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(120)))
            .build();
        Ok(Self {
            generator,
            agent: config.into(),
            authorization: format!("Bearer {api_key}"),
            api: generator.endpoint(false).0.into(),
            assets: generator
                .asset_origins()
                .iter()
                .map(|origin| (*origin).into())
                .collect(),
        })
    }

    #[doc(hidden)]
    #[cfg(feature = "provider-http-test-support")]
    pub fn loopback_fixture(
        generator: Generator,
        address: std::net::SocketAddr,
    ) -> Result<Self, ProviderHttpError> {
        if !address.ip().is_loopback() {
            return Err(ProviderHttpError::AssetHost);
        }
        let mut client = Self::new(generator, "fixture-key")?;
        let origin = format!("http://{address}");
        let suffix = match generator {
            Generator::Meshy => "/openapi/v2",
            Generator::Tripo => "/v3",
        };
        client.api = format!("{origin}{suffix}");
        client.assets = vec![format!("{origin}/assets/")];
        client.agent = Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(4)))
            .build()
            .into();
        Ok(client)
    }

    fn generation_body<'a>(
        &self,
        approved: &'a PreparedGeneration,
    ) -> Result<std::borrow::Cow<'a, [u8]>, ProviderHttpError> {
        if approved.references.is_empty() {
            return Ok(std::borrow::Cow::Borrowed(&approved.payload));
        }
        let mut body: serde_json::Map<String, Value> = serde_json::from_slice(&approved.payload)?;
        match self.generator {
            Generator::Meshy => {
                body.remove("reference_views");
            }
            Generator::Tripo => {
                let mut inputs = Vec::new();
                for image in &approved.references {
                    let token = tripo::upload(self, image)?;
                    let mut view = serde_json::Map::new();
                    view.insert(image.receipt.view.label().into(), Value::String(token));
                    inputs.push(Value::Object(view));
                }
                body.insert("inputs".into(), Value::Array(inputs));
            }
        }
        Ok(std::borrow::Cow::Owned(serde_json::to_vec(&body)?))
    }

    fn create(&self, payload: &[u8], references: bool) -> Result<(Task, u64), ProviderHttpError> {
        let (_, route, expected) = self.generator.endpoint(references);
        let response = self
            .agent
            .post(format!("{}/{route}", self.api))
            .header("Authorization", &self.authorization)
            .header("Content-Type", "application/json")
            .send(payload)
            .map_err(|_| ProviderHttpError::Transport)?;
        self.task_response(response, expected, true, references)
    }

    fn read(&self, task_id: &str, references: bool) -> Result<(Task, u64), ProviderHttpError> {
        if !task_id_valid(task_id) {
            return Err(ProviderHttpError::InvalidReceipt);
        }
        let response = self
            .agent
            .get(format!("{}/tasks/{task_id}", self.api))
            .header("Authorization", &self.authorization)
            .call()
            .map_err(|_| ProviderHttpError::Transport)?;
        let receipt = self.task_response(response, 200, false, references)?;
        if receipt.0.id != task_id {
            return Err(ProviderHttpError::InvalidReceipt);
        }
        Ok(receipt)
    }

    fn task_response(
        &self,
        response: Response<Body>,
        expected: u16,
        create: bool,
        references: bool,
    ) -> Result<(Task, u64), ProviderHttpError> {
        let (body, retry) = checked_response(response, expected)?;
        // A Meshy task may echo the submitted inline images as JSON strings.
        let limit = if references && self.generator == Generator::Meshy {
            56_000_000
        } else {
            JSON_LIMIT
        };
        let bytes = read_limited(body.into_reader(), limit).map_err(|error| match error {
            ProviderHttpError::Io(_) => ProviderHttpError::Transport,
            other => other,
        })?;
        let task = match self.generator {
            Generator::Meshy => meshy_task(&bytes, references),
            Generator::Tripo => tripo::task(&bytes, create, references),
        }?;
        if !task_id_valid(&task.id) {
            return Err(ProviderHttpError::InvalidReceipt);
        }
        Ok((task, retry))
    }

    fn download_glb(&self, url: &str) -> Result<Vec<u8>, ProviderHttpError> {
        if !self.assets.iter().any(|origin| url.starts_with(origin)) {
            return Err(ProviderHttpError::AssetHost);
        }
        let response = self
            .agent
            .get(url)
            .call()
            .map_err(|_| ProviderHttpError::Transport)?;
        let (body, _) = checked_response(response, 200)?;
        read_limited(body.into_reader(), GLB_LIMIT).map_err(|error| match error {
            ProviderHttpError::Io(_) => ProviderHttpError::Transport,
            other => other,
        })
    }
}

fn meshy_payload(
    bytes: &[u8],
    files: &WizardJobFiles,
) -> Result<PreparedGeneration, ProviderHttpError> {
    let request: MeshyTextRequest = serde_json::from_slice(bytes)?;
    let has_references = !request.reference_views.is_empty();
    let valid_model = |name: &str| {
        !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.'))
            && !name.ends_with("latest")
    };
    let valid_input = if has_references {
        request.prompt.is_none()
    } else {
        request
            .prompt
            .as_ref()
            .is_some_and(|text| !text.trim().is_empty() && text.chars().count() <= 800)
    };
    if !valid_input
        || !valid_model(&request.ai_model)
        || request.should_texture != request.texture_model.is_some()
        || request
            .texture_model
            .as_deref()
            .is_some_and(|name| !valid_model(name))
    {
        return Err(ProviderHttpError::InvalidPayload);
    }
    if has_references && request.reference_views.first() != Some(&ReferenceView::Front) {
        return Err(ProviderHttpError::ReferenceViews);
    }
    let references = files.references(&request.reference_views)?;
    if references.iter().any(|image| {
        image.width < 32
            || image.height < 32
            || u64::from(image.width) * u64::from(image.height) > 178_956_970
    }) {
        return Err(ProviderHttpError::ReferenceImage);
    }
    let mut body = serde_json::to_value(request)?;
    body["target_formats"] = serde_json::json!(["glb"]);
    if has_references {
        body["image_urls"] = serde_json::json!(
            references
                .iter()
                .map(|image| format!("data:{};base64,{}", image.mime, image.base64()))
                .collect::<Vec<_>>()
        );
    }
    Ok(PreparedGeneration {
        payload: serde_json::to_vec(&body)?,
        references,
    })
}

fn checked_response(
    response: Response<Body>,
    expected: u16,
) -> Result<(Body, u64), ProviderHttpError> {
    let status = response.status().as_u16();
    let retry_after_seconds = response
        .headers()
        .get("Retry-After")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse().ok())
        .unwrap_or(5);
    if status != expected {
        return Err(ProviderHttpError::Response {
            status,
            retry_after_seconds,
        });
    }
    Ok((response.into_body(), retry_after_seconds))
}

fn meshy_task(bytes: &[u8], references: bool) -> Result<Task, ProviderHttpError> {
    let task: MeshyTask =
        serde_json::from_slice(bytes).map_err(|_| ProviderHttpError::InvalidReceipt)?;
    if task.kind
        != if references {
            "multi-image-to-3d"
        } else {
            "text-to-3d"
        }
    {
        return Err(ProviderHttpError::InvalidReceipt);
    }
    Ok(Task {
        status: task.status()?,
        id: task.id,
        matching_values: task.input,
        output_url: task.output["model_urls"]["glb"].as_str().map(str::to_owned),
        expired: false,
    })
}

fn task_id_valid(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

fn read_limited(reader: impl Read, limit: u64) -> Result<Vec<u8>, ProviderHttpError> {
    let mut bytes = Vec::new();
    reader.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(ProviderHttpError::Size);
    }
    Ok(bytes)
}

const REQUEST_LIMIT: u64 = 16_384;

fn request_file_bytes(path: &Path) -> Result<Vec<u8>, ProviderHttpError> {
    read_limited(File::open(path)?, REQUEST_LIMIT)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn sibling_with_extension(
    folder: &Path,
    path: &Path,
    extension: &str,
) -> Result<PathBuf, ProviderHttpError> {
    if extension.is_empty() || extension.contains('/') || extension.contains('\\') {
        return Err(WizardError::SnapshotPath.into());
    }
    let sibling = path.with_extension(extension);
    let file_name = sibling.file_name().ok_or(WizardError::SnapshotPath)?;
    Ok(folder.join(file_name))
}

fn sync_folder(_folder: &Path) -> Result<(), ProviderHttpError> {
    #[cfg(unix)]
    File::open(_folder)?.sync_all()?;
    Ok(())
}

fn file_matches(path: &Path, sha256: &str, len: u64) -> Result<bool, ProviderHttpError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && metadata.len() == len => {
            let (actual_digest, actual_size) = glb_receipt(path)?;
            Ok(actual_digest == sha256 && actual_size == len)
        }
        Ok(_) => Ok(false),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod w14a_path_tests {
    use super::*;

    #[test]
    fn sibling_with_extension_returns_typed_error_for_paths_without_filename() {
        let folder = Path::new("/tmp");
        for invalid in [Path::new(""), Path::new("/"), Path::new("."), Path::new("..")] {
            let err = sibling_with_extension(folder, invalid, "jobs.json").unwrap_err();
            assert!(
                matches!(err, ProviderHttpError::Wizard(WizardError::SnapshotPath)),
                "unexpected error for {invalid:?}: {err:?}"
            );
        }
        let bad_ext = sibling_with_extension(folder, Path::new("/tmp/cast.wizard.json"), "a/b")
            .unwrap_err();
        assert!(matches!(
            bad_ext,
            ProviderHttpError::Wizard(WizardError::SnapshotPath)
        ));

        let valid =
            sibling_with_extension(folder, Path::new("/tmp/Cast.wizard.json"), "jobs.json")
                .unwrap();
        assert_eq!(valid, Path::new("/tmp/Cast.wizard.jobs.json"));
        let caps = sibling_with_extension(
            folder,
            Path::new("/tmp/Cast.wizard.json"),
            "capabilities.json",
        )
        .unwrap();
        assert_eq!(caps, Path::new("/tmp/Cast.wizard.capabilities.json"));
    }

    #[test]
    fn provider_jobs_open_rejects_root_or_empty_path_without_panicking() {
        assert!(ProviderJobs::open(Path::new("/"), Generator::Meshy).is_err());
        assert!(ProviderJobs::open(Path::new(""), Generator::Tripo).is_err());
    }
}

#[cfg(test)]
mod tests;
