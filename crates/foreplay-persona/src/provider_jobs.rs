// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persistent workflow for model and reference-image jobs. The host persists
//! each transition before its external side effect and passes downloaded bytes
//! back for local verification. Network transport and credentials live outside
//! the ledger.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    Meshy,
    Tripo,
    NanoBanana,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    ImagePreview,
    Generate,
    GenerateFromReferences,
    Remesh,
    Retexture,
    RigCheck,
    Rig,
    Animate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFormat {
    Glb,
    Png,
    Jpeg,
    Json,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CostEstimate {
    /// Provider credits or currency minor units, as labeled for review by the host.
    pub units: u64,
    pub unit_name: String,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderRequest {
    pub provider: Provider,
    pub operation: Operation,
    /// Application document reference, stable across process restarts.
    pub project: String,
    /// SHA-256 of the exact request prepared by the host, including model and inputs.
    pub payload_digest: String,
    pub estimate: CostEstimate,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderArtifact {
    pub format: ArtifactFormat,
    pub bytes: u64,
    pub sha256: String,
}

impl ProviderArtifact {
    fn read(format: ArtifactFormat, bytes: &[u8]) -> Result<Self, ProviderJobError> {
        let matches_format = match format {
            ArtifactFormat::Glb => bytes.starts_with(b"glTF"),
            ArtifactFormat::Png => bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            ArtifactFormat::Jpeg => bytes.starts_with(&[0xff, 0xd8, 0xff]),
            ArtifactFormat::Json => serde_json::from_slice::<serde_json::Value>(bytes).is_ok(),
        };
        if !matches_format {
            return Err(ProviderJobError::ArtifactMismatch);
        }
        Ok(Self {
            format,
            bytes: bytes.len() as u64,
            sha256: digest(bytes),
        })
    }

    /// Verify the local bytes again just before passing them to character intake.
    pub fn verify(&self, bytes: &[u8]) -> Result<(), ProviderJobError> {
        if self.bytes != bytes.len() as u64 || self.sha256 != digest(bytes) {
            return Err(ProviderJobError::ArtifactMismatch);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ProviderJobState {
    Draft,
    Approved,
    /// On restart reconcile this intent with the provider before any retry.
    Submitting,
    InProgress {
        task: String,
    },
    OutputAvailable {
        task: String,
    },
    Ready {
        task: String,
        artifact: ProviderArtifact,
    },
    ResponseReady {
        response: Option<String>,
        artifact: ProviderArtifact,
    },
    Failed {
        task: String,
    },
    Cancelled {
        task: String,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProviderStatus {
    InProgress,
    OutputAvailable,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderJob {
    request: ProviderRequest,
    state: ProviderJobState,
}

impl ProviderJob {
    pub fn request(&self) -> &ProviderRequest {
        &self.request
    }

    pub fn state(&self) -> &ProviderJobState {
        &self.state
    }

    /// Bind approval to the specific payload, destination, operation and quote shown to the user.
    pub fn review_digest(&self) -> String {
        digest(&serde_json::to_vec(&self.request).expect("provider request serializes"))
    }
}

/// Document-local JSON snapshot. A project store can persist this value without
/// saving provider credentials, signed output URLs, prompts or source bytes.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderJobLedger {
    jobs: BTreeMap<String, ProviderJob>,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum ProviderJobError {
    #[error("invalid provider job, request, estimate or task ID")]
    Invalid,
    #[error("job ID belongs to a different request")]
    ConflictingJobId,
    #[error("an equivalent request is still running or awaiting reconciliation")]
    UnresolvedDuplicate,
    #[error("no provider job with this ID")]
    UnknownJob,
    #[error("the job approval does not match the reviewed request")]
    ApprovalMismatch,
    #[error("provider job transition is invalid for its current state")]
    InvalidTransition,
    #[error("the result does not match its expected format or receipt")]
    ArtifactMismatch,
}

impl ProviderJobLedger {
    pub fn get(&self, id: &str) -> Result<&ProviderJob, ProviderJobError> {
        self.jobs.get(id).ok_or(ProviderJobError::UnknownJob)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &ProviderJob)> {
        self.jobs.iter().map(|(id, job)| (id.as_str(), job))
    }

    pub fn draft(
        &mut self,
        id: &str,
        request: ProviderRequest,
    ) -> Result<&ProviderJob, ProviderJobError> {
        if !valid_text(id) || !valid_request(&request) {
            return Err(ProviderJobError::Invalid);
        }
        let job = self
            .jobs
            .entry(id.to_owned())
            .or_insert_with(|| ProviderJob {
                request: request.clone(),
                state: ProviderJobState::Draft,
            });
        if job.request != request {
            return Err(ProviderJobError::ConflictingJobId);
        }
        Ok(job)
    }

    pub fn approve(&mut self, id: &str, reviewed_digest: &str) -> Result<(), ProviderJobError> {
        let job = self.get_mut(id)?;
        if job.review_digest() != reviewed_digest {
            return Err(ProviderJobError::ApprovalMismatch);
        }
        match job.state {
            ProviderJobState::Draft => job.state = ProviderJobState::Approved,
            ProviderJobState::Approved => {}
            _ => return Err(ProviderJobError::InvalidTransition),
        }
        Ok(())
    }

    /// Persist the returned state before sending the request. A second call
    /// rejects the intent even after loading a saved snapshot from disk.
    pub fn begin_submission(
        &mut self,
        id: &str,
        exact_request: &[u8],
    ) -> Result<(), ProviderJobError> {
        let job = self.get(id)?;
        if job.state != ProviderJobState::Approved {
            return Err(ProviderJobError::InvalidTransition);
        }
        if job.request.payload_digest != digest(exact_request) {
            return Err(ProviderJobError::ApprovalMismatch);
        }
        let duplicate = self.iter().any(|(other_id, other)| {
            other_id != id
                && other.request.provider == job.request.provider
                && other.request.operation == job.request.operation
                && other.request.project == job.request.project
                && other.request.payload_digest == job.request.payload_digest
                && matches!(
                    other.state,
                    ProviderJobState::Submitting
                        | ProviderJobState::InProgress { .. }
                        | ProviderJobState::OutputAvailable { .. }
                )
        });
        if duplicate {
            return Err(ProviderJobError::UnresolvedDuplicate);
        }
        self.get_mut(id)?.state = ProviderJobState::Submitting;
        Ok(())
    }

    /// Saves the provider receipt after either direct response or reconciliation.
    /// The local ID is stable through both paths.
    pub fn record_task(&mut self, id: &str, task: &str) -> Result<(), ProviderJobError> {
        if !valid_text(task) {
            return Err(ProviderJobError::Invalid);
        }
        let job = self.get_mut(id)?;
        match &job.state {
            ProviderJobState::Submitting => {
                job.state = ProviderJobState::InProgress {
                    task: task.to_owned(),
                }
            }
            ProviderJobState::InProgress { task: existing } if existing == task => {}
            _ => return Err(ProviderJobError::InvalidTransition),
        }
        Ok(())
    }

    /// Restore approval when the provider confirms it rejected the create request
    /// before creating a task. Transport failures require task reconciliation.
    pub fn record_rejected_submission(&mut self, id: &str) -> Result<(), ProviderJobError> {
        let job = self.get_mut(id)?;
        if job.state != ProviderJobState::Submitting {
            return Err(ProviderJobError::InvalidTransition);
        }
        job.state = ProviderJobState::Approved;
        Ok(())
    }

    pub fn record_status(
        &mut self,
        id: &str,
        task: &str,
        status: ProviderStatus,
    ) -> Result<(), ProviderJobError> {
        let job = self.get_mut(id)?;
        match &job.state {
            ProviderJobState::InProgress { task: expected } if expected == task => {}
            _ => return Err(ProviderJobError::InvalidTransition),
        }
        let task = task.to_owned();
        job.state = match status {
            ProviderStatus::InProgress => ProviderJobState::InProgress { task },
            ProviderStatus::OutputAvailable => ProviderJobState::OutputAvailable { task },
            ProviderStatus::Failed => ProviderJobState::Failed { task },
            ProviderStatus::Cancelled => ProviderJobState::Cancelled { task },
        };
        Ok(())
    }

    pub fn record_download(
        &mut self,
        id: &str,
        task: &str,
        format: ArtifactFormat,
        bytes: &[u8],
    ) -> Result<ProviderArtifact, ProviderJobError> {
        let job = self.get_mut(id)?;
        match &job.state {
            ProviderJobState::OutputAvailable { task: expected } if expected == task => {}
            _ => return Err(ProviderJobError::InvalidTransition),
        }
        if !valid_output(job.request.operation, format)
            || bytes.is_empty()
            || bytes.len() > 256_000_000
        {
            return Err(ProviderJobError::ArtifactMismatch);
        }
        let artifact = ProviderArtifact::read(format, bytes)?;
        job.state = ProviderJobState::Ready {
            task: task.to_owned(),
            artifact: artifact.clone(),
        };
        Ok(artifact)
    }

    /// Commit a synchronous image response without inventing an async task ID.
    pub fn record_image_response(
        &mut self,
        id: &str,
        response: Option<&str>,
        format: ArtifactFormat,
        bytes: &[u8],
    ) -> Result<(), ProviderJobError> {
        let job = self.get_mut(id)?;
        if job.request.provider != Provider::NanoBanana
            || job.request.operation != Operation::ImagePreview
            || job.state != ProviderJobState::Submitting
        {
            return Err(ProviderJobError::InvalidTransition);
        }
        if response.is_some_and(|id| !valid_text(id)) {
            return Err(ProviderJobError::Invalid);
        }
        if !valid_output(job.request.operation, format)
            || bytes.is_empty()
            || bytes.len() > 256_000_000
        {
            return Err(ProviderJobError::ArtifactMismatch);
        }
        let artifact = ProviderArtifact::read(format, bytes)?;
        job.state = ProviderJobState::ResponseReady {
            response: response.map(str::to_owned),
            artifact,
        };
        Ok(())
    }

    fn get_mut(&mut self, id: &str) -> Result<&mut ProviderJob, ProviderJobError> {
        self.jobs.get_mut(id).ok_or(ProviderJobError::UnknownJob)
    }
}

fn valid_request(request: &ProviderRequest) -> bool {
    valid_text(&request.project)
        && valid_text(&request.estimate.unit_name)
        && request.payload_digest.len() == 64
        && request
            .payload_digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        && (request.provider != Provider::NanoBanana
            || request.operation == Operation::ImagePreview)
}

fn valid_output(operation: Operation, format: ArtifactFormat) -> bool {
    match operation {
        Operation::ImagePreview => matches!(format, ArtifactFormat::Png | ArtifactFormat::Jpeg),
        Operation::RigCheck => format == ArtifactFormat::Json,
        _ => format == ArtifactFormat::Glb,
    }
}

fn valid_text(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= 256 && !text.chars().any(char::is_control)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
