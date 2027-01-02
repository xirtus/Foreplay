// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Tripo v3 text and reference-image generation.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    JSON_LIMIT, PreparedGeneration, ProviderClient, ProviderHttpError, ProviderStatus,
    ReferenceImage, ReferenceView, Task, WizardJobFiles, checked_response, digest, read_limited,
    task_id_valid,
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TextRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prompt: Option<String>,
    model: String,
    texture: bool,
    #[serde(default)]
    pbr: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    reference_views: Vec<ReferenceView>,
}

#[derive(Deserialize)]
struct Envelope {
    code: u32,
    #[serde(default)]
    data: Value,
}

pub(super) fn payload(
    bytes: &[u8],
    files: &WizardJobFiles,
) -> Result<PreparedGeneration, ProviderHttpError> {
    let mut request: TextRequest = serde_json::from_slice(bytes)?;
    let views = std::mem::take(&mut request.reference_views);
    let valid_input = if views.is_empty() {
        request
            .prompt
            .as_ref()
            .is_some_and(|prompt| !prompt.trim().is_empty() && prompt.chars().count() <= 1024)
    } else {
        request.prompt.is_none()
    };
    let dated_model = request.model.len() <= 64
        && request
            .model
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.'))
        && request
            .model
            .rsplit_once('-')
            .is_some_and(|(name, version)| {
                !name.is_empty()
                    && version.len() == 8
                    && version.bytes().all(|byte| byte.is_ascii_digit())
            });
    if !valid_input || !dated_model || request.pbr && !request.texture {
        return Err(ProviderHttpError::InvalidTripoPayload);
    }
    if !views.is_empty()
        && !matches!(
            views.as_slice(),
            [
                ReferenceView::Front,
                ReferenceView::Left | ReferenceView::Right
            ]
        )
    {
        return Err(ProviderHttpError::ReferenceViews);
    }
    let references = files.references(&views)?;
    let mut body = serde_json::to_value(request)?;
    if !references.is_empty() {
        // File tokens are issued only after approval. Bind the approved input
        // identity to each checked view and exact local byte digest.
        body["inputs"] = serde_json::to_value(
            references
                .iter()
                .map(|image| &image.receipt)
                .collect::<Vec<_>>(),
        )?;
    }
    let external_id = digest(&serde_json::to_vec(&(&files.project, &body))?);
    body["external_task_id"] = Value::String(external_id);
    Ok(PreparedGeneration {
        payload: serde_json::to_vec(&body)?,
        references,
    })
}

pub(super) fn upload(
    client: &ProviderClient,
    image: &ReferenceImage,
) -> Result<String, ProviderHttpError> {
    let prefix = image
        .receipt
        .sha256
        .get(..48)
        .filter(|s| s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or(ProviderHttpError::ReferenceImage)?;
    let boundary = format!("persona-{prefix}");
    let start = format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{}.{}\"\r\nContent-Type: {}\r\n\r\n",
        image.receipt.view.label(),
        image.extension,
        image.mime,
    );
    let end = format!("\r\n--{boundary}--\r\n");
    let mut body = Vec::with_capacity(start.len() + image.bytes.len() + end.len());
    body.extend_from_slice(start.as_bytes());
    body.extend_from_slice(&image.bytes);
    body.extend_from_slice(end.as_bytes());
    let response = client
        .agent
        .post(format!("{}/files", client.api))
        .header("Authorization", &client.authorization)
        .header(
            "Content-Type",
            format!("multipart/form-data; boundary={boundary}"),
        )
        .send(body.as_slice())
        .map_err(|_| ProviderHttpError::Transport)?;
    let (response, _) = checked_response(response, 200)?;
    let receipt: Envelope =
        serde_json::from_slice(&read_limited(response.into_reader(), JSON_LIMIT)?)
            .map_err(|_| ProviderHttpError::InvalidReceipt)?;
    if receipt.code != 0 {
        return Err(ProviderHttpError::TripoErrorCode(receipt.code));
    }
    receipt.data["file_token"]
        .as_str()
        .filter(|token| task_id_valid(token))
        .map(str::to_owned)
        .ok_or(ProviderHttpError::InvalidReceipt)
}

pub(super) fn task(
    bytes: &[u8],
    create: bool,
    references: bool,
) -> Result<Task, ProviderHttpError> {
    let receipt: Envelope =
        serde_json::from_slice(bytes).map_err(|_| ProviderHttpError::InvalidReceipt)?;
    if receipt.code != 0 {
        return Err(ProviderHttpError::TripoErrorCode(receipt.code));
    }
    let data = receipt.data;
    let id = data["task_id"]
        .as_str()
        .ok_or(ProviderHttpError::InvalidReceipt)?
        .to_owned();
    let status = if create {
        ProviderStatus::InProgress
    } else {
        let expected = if references {
            "multiview_to_model"
        } else {
            "text_to_model"
        };
        if data["type"].as_str() != Some(expected) {
            return Err(ProviderHttpError::InvalidReceipt);
        }
        match data["status"].as_str() {
            Some("queued" | "running") => ProviderStatus::InProgress,
            Some("success") => ProviderStatus::OutputAvailable,
            Some("failed" | "banned" | "expired") => ProviderStatus::Failed,
            Some("cancelled") => ProviderStatus::Cancelled,
            _ => return Err(ProviderHttpError::InvalidReceipt),
        }
    };
    Ok(Task {
        id,
        status,
        matching_values: data["external_task_id"].clone(),
        output_url: data["output"]["model_url"].as_str().map(str::to_owned),
        expired: data["files_expired"].as_bool().unwrap_or(false),
    })
}
