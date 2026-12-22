// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Synchronous Gemini GenerateContent image previews with local response recovery.

use std::io::Cursor;

use base64::{Engine, engine::general_purpose::STANDARD};

use super::*;

const API: &str = "https://generativelanguage.googleapis.com/v1beta";
const RESPONSE_LIMIT: u64 = 32 * 1024 * 1024;
const IMAGE_LIMIT: u64 = 20 * 1024 * 1024;
const INLINE_REQUEST_LIMIT: usize = 20_000_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TextRequest {
    model: String,
    prompt: String,
    #[serde(default)]
    reference_views: Vec<ReferenceView>,
}

#[derive(Serialize)]
struct PreparedRequest {
    model: String,
    body: Value,
    #[serde(skip)]
    references: Vec<ReferenceReceipt>,
}

impl PreparedRequest {
    fn read(bytes: &[u8], files: &WizardJobFiles) -> Result<Self, ProviderHttpError> {
        if bytes.len() > REQUEST_LIMIT as usize {
            return Err(ProviderHttpError::Size);
        }
        let request: TextRequest = serde_json::from_slice(bytes)?;
        if request.prompt.trim().is_empty()
            || request.prompt.len() > 8_192
            || !matches!(
                request.model.as_str(),
                "gemini-3.1-flash-image"
                    | "gemini-3.1-flash-lite-image"
                    | "gemini-3-pro-image"
                    | "gemini-2.5-flash-image"
            )
        {
            return Err(ProviderHttpError::InvalidImageRequest);
        }
        let images = files.references(&request.reference_views)?;
        let encoded_bytes: usize = images
            .iter()
            .map(|image| image.bytes.len().div_ceil(3) * 4)
            .sum();
        if encoded_bytes + request.prompt.len() >= INLINE_REQUEST_LIMIT {
            return Err(ProviderHttpError::Size);
        }
        let mut parts = Vec::new();
        for image in &images {
            parts.push(serde_json::json!({ "text": format!("Reference view: {}.", image.receipt.view.label()) }));
            parts.push(serde_json::json!({
                "inlineData": { "mimeType": image.mime, "data": image.base64() }
            }));
        }
        parts.push(serde_json::json!({ "text": request.prompt }));
        Ok(Self {
            model: request.model,
            body: serde_json::json!({
                "contents": [{ "role": "user", "parts": parts }],
                "generationConfig": { "responseModalities": ["IMAGE"] }
            }),
            references: images.into_iter().map(|image| image.receipt).collect(),
        })
    }

    fn review_payload(&self) -> Result<Vec<u8>, ProviderHttpError> {
        let payload = serde_json::to_vec(self)?;
        if payload.len() > INLINE_REQUEST_LIMIT {
            return Err(ProviderHttpError::Size);
        }
        Ok(payload)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CachedResponse {
    review_digest: String,
    response_id: Option<String>,
    format: ArtifactFormat,
    image_sha256: String,
    encoded: String,
}

impl CachedResponse {
    fn read(path: &Path) -> Result<Self, ProviderHttpError> {
        match File::open(path) {
            Ok(file) => Ok(serde_json::from_slice(&read_limited(
                file,
                RESPONSE_LIMIT,
            )?)?),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                Err(ProviderHttpError::NoImageResponse)
            }
            Err(error) => Err(error.into()),
        }
    }

    fn bytes(&self, review_digest: &str) -> Result<Vec<u8>, ProviderHttpError> {
        if self.review_digest != review_digest {
            return Err(ProviderHttpError::RecoveryMismatch);
        }
        let bytes = decode_image(&self.encoded)?;
        if digest(&bytes) != self.image_sha256 {
            return Err(ProviderJobError::ArtifactMismatch.into());
        }
        Ok(bytes)
    }
}

#[derive(Debug)]
pub struct NanoBananaJobs {
    files: WizardJobFiles,
}

impl NanoBananaJobs {
    pub fn open(wizard: &Path) -> Result<Self, ProviderHttpError> {
        Ok(Self {
            files: WizardJobFiles::open(wizard)?,
        })
    }

    pub fn plan(
        &self,
        job: &str,
        request_file: &Path,
        estimated_cents: u64,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        self.plan_request(job, &request_file_bytes(request_file)?, estimated_cents)
    }

    pub fn plan_request(
        &self,
        job: &str,
        request: &[u8],
        estimated_cents: u64,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let request = PreparedRequest::read(request, &self.files)?;
        let mut store = self.files.lock()?;
        store.ledger.draft(
            job,
            ProviderRequest {
                provider: Provider::NanoBanana,
                operation: Operation::ImagePreview,
                project: self.files.project.clone(),
                payload_digest: digest(&request.review_payload()?),
                estimate: CostEstimate {
                    units: estimated_cents,
                    unit_name: "US cents".into(),
                },
            },
        )?;
        store.save()?;
        let mut receipt = store.receipt(job, None)?;
        receipt.model = Some(request.model);
        receipt.references = request.references;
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

    /// Returns the persisted capability for this job (including a revocation).
    pub fn capability(&self, job: &str) -> Result<Option<ProviderCapability>, ProviderHttpError> {
        let store = self.files.lock()?;
        self.check_job(&store, job)?;
        Ok(store.capabilities.get(job).cloned())
    }

    /// Explicitly grants transport for this finalized image job and review
    /// digest. It can re-grant after `revoke_capability`.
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

    /// Revokes the job's provider capability. Future network submission and
    /// cached-response recovery are blocked with `CapabilityRevoked`.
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
        client: &NanoBananaClient,
        job: &str,
        request_file: &Path,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        self.submit_request(client, job, &request_file_bytes(request_file)?)
    }

    pub fn submit_request(
        &self,
        client: &NanoBananaClient,
        job: &str,
        request: &[u8],
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let request = PreparedRequest::read(request, &self.files)?;
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        store
            .ledger
            .begin_submission(job, &request.review_payload()?)?;
        // Capability is checked before saving Submitting or calling the network.
        store.require_capability(job)?;
        store.save()?;

        let review_digest = store.ledger.get(job)?.review_digest();
        let result = match client.generate(&request, review_digest) {
            Err(
                error @ ProviderHttpError::Response {
                    status: 400 | 401 | 403 | 429,
                    ..
                },
            ) => {
                store.ledger.record_rejected_submission(job)?;
                store.save()?;
                return Err(error);
            }
            result => result?,
        };

        let path = self.cache_path(job);
        let mut staged = tempfile::NamedTempFile::new_in(&self.files.wizard_folder)?;
        serde_json::to_writer(&mut staged, &result)?;
        staged.as_file().sync_all()?;
        staged
            .persist_noclobber(&path)
            .map_err(|error| error.error)?;
        sync_folder(&self.files.wizard_folder)?;
        finish_response(&mut store, job, &result)
    }

    /// Restore a completed response previously saved by this project. This never calls Google.
    pub fn recover(&self, job: &str) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let mut store = self.files.lock()?;
        self.check_job(&store, job)?;
        if matches!(
            store.ledger.get(job)?.state(),
            ProviderJobState::ResponseReady { .. }
        ) {
            return store.receipt(job, None);
        }
        if store.ledger.get(job)?.state() != &ProviderJobState::Submitting {
            return Err(ProviderJobError::InvalidTransition.into());
        }
        store.require_capability(job)?;
        let result = CachedResponse::read(&self.cache_path(job))?;
        finish_response(&mut store, job, &result)
    }

    pub fn export(
        &self,
        job: &str,
        destination: &Path,
    ) -> Result<ProviderHttpReceipt, ProviderHttpError> {
        let store = self.files.lock()?;
        self.check_job(&store, job)?;
        let saved_job = store.ledger.get(job)?;
        let ProviderJobState::ResponseReady { response, artifact } = saved_job.state() else {
            return Err(ProviderJobError::InvalidTransition.into());
        };
        let folder = parent(destination).canonicalize()?;
        let extension = destination
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        let extension_ok = match artifact.format {
            ArtifactFormat::Png => extension.eq_ignore_ascii_case("png"),
            ArtifactFormat::Jpeg => {
                extension.eq_ignore_ascii_case("jpg") || extension.eq_ignore_ascii_case("jpeg")
            }
            _ => false,
        };
        if !extension_ok || !folder.starts_with(&self.files.wizard_folder) {
            return Err(ProviderHttpError::ImageOutput);
        }
        let result = CachedResponse::read(&self.cache_path(job))?;
        let bytes = result.bytes(&saved_job.review_digest())?;
        if &result.response_id != response || result.format != artifact.format {
            return Err(ProviderJobError::ArtifactMismatch.into());
        }
        artifact.verify(&bytes)?;
        let path = folder.join(
            destination
                .file_name()
                .ok_or(ProviderHttpError::ImageOutput)?,
        );
        let mut staged = tempfile::NamedTempFile::new_in(&folder)?;
        staged.write_all(&bytes)?;
        staged.as_file().sync_all()?;
        if let Err(error) = staged.persist_noclobber(&path) {
            if error.error.kind() != io::ErrorKind::AlreadyExists {
                return Err(error.error.into());
            }
            if !fs::symlink_metadata(&path)?.is_file()
                || artifact
                    .verify(&read_limited(File::open(&path)?, IMAGE_LIMIT)?)
                    .is_err()
            {
                return Err(ProviderHttpError::ImageOutput);
            }
        }
        sync_folder(&folder)?;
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

    fn cache_path(&self, job: &str) -> PathBuf {
        let key = format!("{}\n{job}", self.files.project);
        self.files
            .wizard_folder
            .join(format!(".persona-image-{}.json", digest(key.as_bytes())))
    }

    fn check_job(&self, store: &LockedLedger<'_>, job: &str) -> Result<(), ProviderHttpError> {
        let request = store.ledger.get(job)?.request();
        if request.project != self.files.project
            || request.provider != Provider::NanoBanana
            || request.operation != Operation::ImagePreview
        {
            return Err(ProviderJobError::Invalid.into());
        }
        Ok(())
    }
}

fn finish_response(
    store: &mut LockedLedger<'_>,
    job: &str,
    result: &CachedResponse,
) -> Result<ProviderHttpReceipt, ProviderHttpError> {
    let review_digest = store.ledger.get(job)?.review_digest();
    let bytes = result.bytes(&review_digest)?;
    validate_image(result.format, &bytes)?;
    store.ledger.record_image_response(
        job,
        result.response_id.as_deref(),
        result.format,
        &bytes,
    )?;
    store.save()?;
    store.receipt(job, None)
}

pub struct NanoBananaClient {
    api: String,
    agent: Agent,
    key: String,
}

impl std::fmt::Debug for NanoBananaClient {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("NanoBananaClient").finish_non_exhaustive()
    }
}

impl NanoBananaClient {
    pub fn new(api_key: &str) -> Result<Self, ProviderHttpError> {
        if api_key.is_empty() || !api_key.bytes().all(|value| value.is_ascii_graphic()) {
            return Err(ProviderHttpError::Credential("GEMINI_API_KEY"));
        }
        let agent = Agent::config_builder()
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(120)))
            .build()
            .into();
        Ok(Self {
            api: API.into(),
            agent,
            key: api_key.into(),
        })
    }

    fn generate(
        &self,
        request: &PreparedRequest,
        review_digest: String,
    ) -> Result<CachedResponse, ProviderHttpError> {
        let response = self
            .agent
            .post(format!(
                "{}/models/{}:generateContent",
                self.api, request.model
            ))
            .header("x-goog-api-key", &self.key)
            .header("Content-Type", "application/json")
            .send(serde_json::to_vec(&request.body)?.as_slice())
            .map_err(|_| ProviderHttpError::Transport)?;
        let (body, _) = checked_response(response, 200)?;
        let bytes =
            read_limited(body.into_reader(), RESPONSE_LIMIT).map_err(|error| match error {
                ProviderHttpError::Io(_) => ProviderHttpError::Transport,
                other => other,
            })?;
        let response: Value =
            serde_json::from_slice(&bytes).map_err(|_| ProviderHttpError::InvalidReceipt)?;
        let parts = response["candidates"][0]["content"]["parts"]
            .as_array()
            .ok_or(ProviderHttpError::InvalidImageResponse)?;
        let (format, encoded) = parts
            .iter()
            .filter(|part| part["thought"].as_bool() != Some(true))
            .find_map(|part| {
                let data = &part["inlineData"];
                let format = match data["mimeType"].as_str()? {
                    "image/png" => ArtifactFormat::Png,
                    "image/jpeg" => ArtifactFormat::Jpeg,
                    _ => return None,
                };
                Some((format, data["data"].as_str()?))
            })
            .ok_or(ProviderHttpError::InvalidImageResponse)?;
        let bytes = decode_image(encoded)?;
        validate_image(format, &bytes)?;
        Ok(CachedResponse {
            review_digest,
            response_id: response["responseId"].as_str().map(str::to_owned),
            format,
            image_sha256: digest(&bytes),
            encoded: encoded.into(),
        })
    }
}

fn decode_image(encoded: &str) -> Result<Vec<u8>, ProviderHttpError> {
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|_| ProviderHttpError::InvalidImageResponse)?;
    if bytes.len() as u64 > IMAGE_LIMIT {
        return Err(ProviderHttpError::Size);
    }
    Ok(bytes)
}

fn validate_image(format: ArtifactFormat, bytes: &[u8]) -> Result<(), ProviderHttpError> {
    let format = match format {
        ArtifactFormat::Png => image::ImageFormat::Png,
        ArtifactFormat::Jpeg => image::ImageFormat::Jpeg,
        _ => return Err(ProviderHttpError::InvalidImageResponse),
    };
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    reader
        .decode()
        .map(|_| ())
        .map_err(|_| ProviderHttpError::InvalidImageResponse)
}

#[cfg(test)]
mod tests;
