// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persisted provider capability grants and revocations.
//!
//! A capability is scoped to one provider job: its project, provider,
//! operation, and exact review digest. `approve` grants it, an explicit
//! `grant_capability` can grant it (or re-grant after revocation), and
//! `revoke_capability` persists a revocation that blocks future provider work
//! before any transport call. Local read-only status stays available.

use std::collections::BTreeMap;

use foreplay_persona::provider_jobs::{Operation, Provider, ProviderRequest};
use serde::{Deserialize, Serialize};

/// Schema tag for the per-wizard provider capability ledger.
pub const PROVIDER_CAPABILITY_LEDGER_SCHEMA: &str =
    "foreplay.super-persona.provider-capability-ledger/1";

/// Whether the capability is currently granted or revoked.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderCapabilityState {
    Granted,
    Revoked,
}

/// One job-scoped provider transport capability.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderCapability {
    pub job: String,
    pub project: String,
    pub provider: Provider,
    pub operation: Operation,
    /// Exact job approval digest this capability was granted for.
    pub review_digest: String,
    pub state: ProviderCapabilityState,
}

/// Document-local capability grants. Never contains provider credentials.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProviderCapabilityLedger {
    pub schema: String,
    pub project: String,
    #[serde(default)]
    pub capabilities: BTreeMap<String, ProviderCapability>,
}

impl ProviderCapabilityLedger {
    /// Empty ledger for one wizard project.
    #[must_use]
    pub fn new(project: &str) -> Self {
        Self {
            schema: PROVIDER_CAPABILITY_LEDGER_SCHEMA.to_string(),
            project: project.to_string(),
            capabilities: BTreeMap::new(),
        }
    }

    /// Rejects a ledger with a foreign schema/project or inconsistent record.
    #[must_use]
    pub fn valid_for(&self, project: &str) -> bool {
        self.schema == PROVIDER_CAPABILITY_LEDGER_SCHEMA
            && self.project == project
            && self
                .capabilities
                .iter()
                .all(|(job, capability)| capability.job == *job && capability.project == project)
    }

    /// Returns a job's capability record, including a revoked record.
    #[must_use]
    pub fn get(&self, job: &str) -> Option<&ProviderCapability> {
        self.capabilities.get(job)
    }

    /// Explicitly grants (or re-grants) a job capability for an exact review
    /// digest. This only grants transport; it does not approve a Draft job.
    pub fn grant(
        &mut self,
        job: &str,
        request: &ProviderRequest,
        review_digest: &str,
    ) -> ProviderCapability {
        let capability =
            self.capabilities
                .entry(job.to_string())
                .or_insert_with(|| ProviderCapability {
                    job: job.to_string(),
                    project: request.project.clone(),
                    provider: request.provider,
                    operation: request.operation,
                    review_digest: review_digest.to_string(),
                    state: ProviderCapabilityState::Granted,
                });
        capability.project.clone_from(&request.project);
        capability.provider = request.provider;
        capability.operation = request.operation;
        capability.review_digest = review_digest.to_string();
        capability.state = ProviderCapabilityState::Granted;
        capability.clone()
    }

    /// Called by `approve`: an absent or granted capability is granted for the
    /// reviewed request. An existing revocation is deliberately preserved;
    /// resuming provider work after revocation requires explicit `grant`.
    pub fn grant_on_approval(&mut self, job: &str, request: &ProviderRequest, review_digest: &str) {
        if self
            .get(job)
            .is_some_and(|capability| capability.state == ProviderCapabilityState::Revoked)
        {
            return;
        }
        self.grant(job, request, review_digest);
    }

    /// Marks an existing capability revoked. Returns `None` when the job has
    /// no capability record to revoke.
    pub fn revoke(&mut self, job: &str) -> Option<ProviderCapability> {
        let capability = self.capabilities.get_mut(job)?;
        capability.state = ProviderCapabilityState::Revoked;
        Some(capability.clone())
    }
}
