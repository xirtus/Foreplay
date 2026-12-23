// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::io::Cursor;

use base64::{Engine, engine::general_purpose::STANDARD};

use super::*;
use crate::wizard::{Review, Stage, resolve_candidate};

const MAX_REFERENCE_BYTES: u64 = 20_000_000;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceView {
    Front,
    Left,
    Right,
}

impl ReferenceView {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    fn stage(self) -> Stage {
        match self {
            Self::Front => Stage::Front,
            Self::Left | Self::Right => Stage::Profile,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ReferenceReceipt {
    pub view: ReferenceView,
    pub sha256: String,
    pub bytes: u64,
}

pub(super) struct ReferenceImage {
    pub(super) receipt: ReferenceReceipt,
    pub(super) mime: &'static str,
    pub(super) extension: &'static str,
    pub(super) bytes: Vec<u8>,
    pub(super) width: u32,
    pub(super) height: u32,
}

impl ReferenceImage {
    pub(super) fn base64(&self) -> String {
        STANDARD.encode(&self.bytes)
    }
}

impl WizardJobFiles {
    pub(super) fn references(
        &self,
        views: &[ReferenceView],
    ) -> Result<Vec<ReferenceImage>, ProviderHttpError> {
        if views.is_empty() {
            return Ok(vec![]);
        }
        if views.len() > 2 || (views.len() == 2 && views[0].stage() == views[1].stage()) {
            return Err(ProviderHttpError::ReferenceViews);
        }
        let wizard = PersonaWizard::open(&self.wizard_path)?;
        if wizard.project_id != self.project {
            return Err(ProviderJobError::ApprovalMismatch.into());
        }
        views
            .iter()
            .map(|&view| {
                let stage = view.stage();
                let candidate = wizard
                    .stages
                    .get(&stage)
                    .ok_or(WizardError::Missing(stage))?;
                if candidate.review != Review::Approved {
                    return Err(WizardError::ReviewRequired(vec![stage]).into());
                }
                let (mime, extension, format) = match candidate.format {
                    ArtifactFormat::Png => ("image/png", "png", image::ImageFormat::Png),
                    ArtifactFormat::Jpeg => ("image/jpeg", "jpg", image::ImageFormat::Jpeg),
                    _ => return Err(ProviderHttpError::ReferenceImage),
                };
                // Verify the exact buffer later used for encoding or multipart upload.
                let source = resolve_candidate(&self.wizard_path, candidate)?;
                let bytes = read_limited(File::open(source)?, MAX_REFERENCE_BYTES)?;
                if bytes.len() as u64 != candidate.bytes || digest(&bytes) != candidate.sha256 {
                    return Err(WizardError::Changed(stage).into());
                }
                let (width, height) = image::ImageReader::with_format(Cursor::new(&bytes), format)
                    .into_dimensions()
                    .map_err(|_| ProviderHttpError::ReferenceImage)?;
                Ok(ReferenceImage {
                    receipt: ReferenceReceipt {
                        view,
                        sha256: candidate.sha256.clone(),
                        bytes: candidate.bytes,
                    },
                    mime,
                    extension,
                    bytes,
                    width,
                    height,
                })
            })
            .collect()
    }
}
