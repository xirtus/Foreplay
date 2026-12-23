// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Minimal source-asset rights ledger and redistributable-export gate.
//!
//! The ledger records a licence id and redistribution class per asset. A
//! caller supplies the set of known licence ids. Any asset whose licence id is
//! missing or not in that set is refused, and so is any asset not marked
//! [`RedistributionClass::Redistributable`]. The only way to obtain a
//! [`RedistributableExport`] is through
//! [`RightsPolicy::gate_redistributable_export`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// What an asset's rights record allows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RedistributionClass {
    /// May be included in a redistributable export.
    Redistributable,
    /// Local/user-project use only; never included in a redistributable export.
    UserProjectOnly,
    /// Unknown or unspecified; treated as not redistributable.
    #[default]
    Unknown,
}

/// One source asset's rights record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RightsRecord {
    /// Stable source asset identifier (for example `sha256:<hex>`).
    pub asset_id: String,
    /// Licence identifier. `None` is an unknown licence and blocks export.
    #[serde(default)]
    pub license_id: Option<String>,
    /// Redistribution class. Missing/unknown values default to `Unknown`.
    #[serde(default)]
    pub redistribution: RedistributionClass,
    /// Optional notice text identifier.
    #[serde(default)]
    pub notice_id: Option<String>,
    /// Optional consent record identifier (for real-person likeness sources).
    #[serde(default)]
    pub consent_id: Option<String>,
}

impl RightsRecord {
    /// Creates a record with the common fields and no notice/consent ids.
    #[must_use]
    pub fn new(
        asset_id: impl Into<String>,
        license_id: impl Into<String>,
        redistribution: RedistributionClass,
    ) -> Self {
        Self {
            asset_id: asset_id.into(),
            license_id: Some(license_id.into()),
            redistribution,
            notice_id: None,
            consent_id: None,
        }
    }
}

/// A deterministic, asset-id-keyed rights ledger.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RightsLedger {
    #[serde(default)]
    entries: BTreeMap<String, RightsRecord>,
}

impl RightsLedger {
    /// Creates an empty ledger.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces the rights record for its `asset_id` and returns the
    /// previous record, if any.
    pub fn insert(&mut self, record: RightsRecord) -> Option<RightsRecord> {
        self.entries.insert(record.asset_id.clone(), record)
    }

    /// Looks up a rights record by asset id.
    #[must_use]
    pub fn get(&self, asset_id: &str) -> Option<&RightsRecord> {
        self.entries.get(asset_id)
    }

    /// Returns the recorded assets in deterministic asset-id order.
    pub fn records(&self) -> impl Iterator<Item = &RightsRecord> {
        self.entries.values()
    }

    /// Number of recorded assets.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether this ledger has no records.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Applies [`RightsPolicy::gate_redistributable_export`] to this ledger.
    pub fn gate_redistributable_export(
        &self,
        policy: &RightsPolicy,
    ) -> Result<RedistributableExport, RightsPolicyError> {
        policy.gate_redistributable_export(self)
    }

    /// Validates ledger integrity before it is stored in a character document
    /// or gated for export.
    ///
    /// Every map key must match its record's `asset_id`, and the asset id must
    /// be a non-empty, at-most-512-byte string without control characters.
    /// Licence ids are deliberately not rejected here: a missing, empty or
    /// unrecognised licence is a rights-gate refusal
    /// ([`RightsPolicyError::UnknownLicense`]), not a malformed ledger.
    pub fn validate(&self) -> Result<(), RightsLedgerError> {
        for (key, record) in &self.entries {
            if record.asset_id != *key {
                return Err(RightsLedgerError::KeyMismatch {
                    key: key.clone(),
                    asset_id: record.asset_id.clone(),
                });
            }
            if key.trim().is_empty() || key.len() > 512 || key.chars().any(char::is_control) {
                return Err(RightsLedgerError::InvalidAssetId(key.clone()));
            }
        }
        Ok(())
    }
}

/// Reasons a [`RightsLedger`] was rejected as malformed.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RightsLedgerError {
    #[error("rights ledger asset id `{0}` is empty, too long or contains a control character")]
    InvalidAssetId(String),
    #[error("rights ledger key `{key}` does not match record asset_id `{asset_id}`")]
    KeyMismatch { key: String, asset_id: String },
}

/// The set of licence ids the caller recognises for redistributable export.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RightsPolicy {
    known_license_ids: BTreeSet<String>,
}

impl RightsPolicy {
    /// Builds a policy from known licence ids. Unknown ids are refused.
    #[must_use]
    pub fn new(known_license_ids: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            known_license_ids: known_license_ids.into_iter().map(Into::into).collect(),
        }
    }

    /// Whether `license_id` is in this policy's known set.
    #[must_use]
    pub fn knows_license(&self, license_id: &str) -> bool {
        self.known_license_ids.contains(license_id)
    }

    /// The export gate: returns the cleared asset list only when every ledger
    /// record has a known licence id and a `Redistributable` class.
    ///
    /// # Errors
    ///
    /// Returns [`RightsPolicyError::UnknownLicense`] for a missing, empty or
    /// unrecognised licence id, and [`RightsPolicyError::NotRedistributable`]
    /// for a known licence whose redistribution class is narrower.
    pub fn gate_redistributable_export(
        &self,
        ledger: &RightsLedger,
    ) -> Result<RedistributableExport, RightsPolicyError> {
        let mut asset_ids = Vec::with_capacity(ledger.len());
        for record in ledger.records() {
            let Some(license_id) = record.license_id.as_deref() else {
                return Err(RightsPolicyError::UnknownLicense {
                    asset_id: record.asset_id.clone(),
                    license_id: None,
                });
            };
            if license_id.trim().is_empty() || !self.knows_license(license_id) {
                return Err(RightsPolicyError::UnknownLicense {
                    asset_id: record.asset_id.clone(),
                    license_id: record.license_id.clone(),
                });
            }
            if record.redistribution != RedistributionClass::Redistributable {
                return Err(RightsPolicyError::NotRedistributable {
                    asset_id: record.asset_id.clone(),
                    redistribution: record.redistribution,
                });
            }
            asset_ids.push(record.asset_id.clone());
        }
        Ok(RedistributableExport { asset_ids })
    }
}

/// A gate-approved asset list that may be used for a redistributable export.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedistributableExport {
    /// Cleared asset ids in deterministic ledger order.
    pub asset_ids: Vec<String>,
}

/// Reasons a redistributable export is refused.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum RightsPolicyError {
    /// The asset has no licence id, an empty one, or an id the policy does not know.
    #[error(
        "asset '{asset_id}' has unknown licence {license_id:?}; refusing redistributable export"
    )]
    UnknownLicense {
        asset_id: String,
        license_id: Option<String>,
    },
    /// The asset's licence does not permit redistributable export.
    #[error(
        "asset '{asset_id}' is not redistributable ({redistribution:?}); refusing redistributable export"
    )]
    NotRedistributable {
        asset_id: String,
        redistribution: RedistributionClass,
    },
}

impl From<RightsPolicyError> for crate::project::SuperPersonaError {
    fn from(error: RightsPolicyError) -> Self {
        Self::RightsViolation(error.to_string())
    }
}
