// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Argument parsing and execution for the `super-persona program-*` CLI.
//!
//! Every mutating command opens the saved project with
//! [`SuperPersonaProgram::open`], applies one revision-checked command through
//! `SuperPersonaProgram::apply` (or `undo`), and saves the same path again.
//! No command edits project JSON directly.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use foreplay_persona::body_controls::{BodyControlId, BodyControlRegistry, BodyControlState};
use foreplay_persona::humanoit_macro::{HumanoitMacroId, HumanoitMacroState};
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use foreplay_persona::provider_jobs::{Operation, Provider, ProviderJobLedger};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    CharacterAnimationClip, CharacterDocument, CharacterFacePose, CharacterGarmentAttachment,
    CharacterGroomReceipt, CommitReceipt, RightsLedger, SuperPersonaChange, SuperPersonaCommand,
    SuperPersonaIdentitySculpt, SuperPersonaProgram,
};

/// The editing options accepted by the `program-*` commands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MutationOptions {
    /// Emit complete machine-readable JSON instead of the text receipt.
    pub json: bool,
    /// Actor recorded in the revision receipt. Defaults to `cli`.
    pub actor: String,
    /// Optional idempotency key; replaying the same command returns its
    /// original receipt without creating another revision.
    pub request_id: Option<String>,
}

impl Default for MutationOptions {
    fn default() -> Self {
        Self {
            json: false,
            actor: "cli".to_string(),
            request_id: None,
        }
    }
}

/// One parsed `program-*` invocation.
#[derive(Clone, Debug, PartialEq)]
pub enum ProgramCliCommand {
    Show {
        path: PathBuf,
        json: bool,
    },
    SetTitle {
        path: PathBuf,
        expected: u64,
        title: String,
        options: MutationOptions,
    },
    ReplaceLook {
        path: PathBuf,
        expected: u64,
        look: MhpkgLookSpec,
        options: MutationOptions,
    },
    SetBodyControls {
        path: PathBuf,
        expected: u64,
        controls: BodyControlState,
        options: MutationOptions,
    },
    SetBodyControl {
        path: PathBuf,
        expected: u64,
        control: BodyControlId,
        value: f32,
        options: MutationOptions,
    },
    SetCharacterControls {
        path: PathBuf,
        expected: u64,
        controls: BTreeMap<String, f32>,
        options: MutationOptions,
    },
    ClearCharacterDocument {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    AttachCharacter {
        path: PathBuf,
        expected: u64,
        document_path: PathBuf,
        options: MutationOptions,
    },
    ResetBodyControls {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    ClearBodyControls {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    PublishBodyControlsToCharacterDocument {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    SetHumanoitMacro {
        path: PathBuf,
        expected: u64,
        state: HumanoitMacroState,
        options: MutationOptions,
    },
    ResetHumanoitMacro {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    ClearHumanoitMacro {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    PublishHumanoitMacroToCharacterDocument {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    SetCharacterFacePose {
        path: PathBuf,
        expected: u64,
        pose: CharacterFacePose,
        options: MutationOptions,
    },
    ClearCharacterFacePose {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    SetCharacterRightsLedger {
        path: PathBuf,
        expected: u64,
        ledger: RightsLedger,
        options: MutationOptions,
    },
    ClearCharacterRightsLedger {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    SetCharacterAuthoredGroom {
        path: PathBuf,
        expected: u64,
        groom: CharacterGroomReceipt,
        options: MutationOptions,
    },
    ClearCharacterAuthoredGroom {
        path: PathBuf,
        expected: u64,
        options: MutationOptions,
    },
    SetCharacterGarment {
        path: PathBuf,
        expected: u64,
        garment: CharacterGarmentAttachment,
        options: MutationOptions,
    },
    ClearCharacterGarment {
        path: PathBuf,
        expected: u64,
        garment_id: String,
        options: MutationOptions,
    },
    SetCharacterAnimationClip {
        path: PathBuf,
        expected: u64,
        clip: CharacterAnimationClip,
        options: MutationOptions,
    },
    ClearCharacterAnimationClip {
        path: PathBuf,
        expected: u64,
        clip_name: String,
        options: MutationOptions,
    },
    SetIdentitySculpt {
        path: PathBuf,
        expected: u64,
        sculpt: SuperPersonaIdentitySculpt,
        options: MutationOptions,
    },
    BeginProviderJobSubmission {
        path: PathBuf,
        expected: u64,
        ledger: ProviderJobLedger,
        job_id: String,
        exact_request: Vec<u8>,
        options: MutationOptions,
    },
    Undo {
        path: PathBuf,
        expected: u64,
        json: bool,
    },
}

/// A compact, portable view of the editable program state. The full edit log
/// and source-package inspection are intentionally omitted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProgramSummary {
    pub schema: String,
    pub project_id: String,
    pub revision: u64,
    pub parent_revision: Option<u64>,
    pub title: String,
    pub look: Option<MhpkgLookSpec>,
    pub body_controls: Option<BodyControlState>,
    pub body_control_override_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub humanoit_macro: Option<HumanoitMacroState>,
    #[serde(default)]
    pub humanoit_macro_override_count: usize,
    pub character_document: Option<CharacterDocument>,
    pub history_len: usize,
}

impl ProgramSummary {
    /// Builds the summary from the current in-memory program state.
    #[must_use]
    pub fn from_program(program: &SuperPersonaProgram) -> Self {
        Self {
            schema: program.snapshot().schema.clone(),
            project_id: program.project_id().to_string(),
            revision: program.revision(),
            parent_revision: program.parent_revision(),
            title: program.title().to_string(),
            look: program.look().cloned(),
            body_controls: program.body_controls().cloned(),
            body_control_override_count: program
                .body_controls()
                .map_or(0, BodyControlState::override_count),
            humanoit_macro: program.humanoit_macro().cloned(),
            humanoit_macro_override_count: program
                .humanoit_macro()
                .map_or(0, HumanoitMacroState::override_count),
            character_document: program.character_document().cloned(),
            history_len: program.history().len(),
        }
    }
}

/// Result of a successful mutating command: its receipt plus the saved state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProgramOutcome {
    pub command: String,
    pub receipt: CommitReceipt,
    pub program: ProgramSummary,
}

/// Returns whether `command` is one of the `program-*` subcommands.
#[must_use]
pub fn is_program_command(command: &str) -> bool {
    matches!(
        command,
        "program-show"
            | "program-set-title"
            | "program-replace-look"
            | "program-set-body-controls"
            | "program-set-body-control"
            | "program-reset-body-controls"
            | "program-clear-body-controls"
            | "program-publish-body-controls-to-character-document"
            | "program-set-character-controls"
            | "program-clear-character-document"
            | "program-attach-character"
            | "program-set-humanoit-macro"
            | "program-reset-humanoit-macro"
            | "program-clear-humanoit-macro"
            | "program-publish-humanoit-macro-to-character-document"
            | "program-set-character-face-pose"
            | "program-clear-character-face-pose"
            | "program-set-character-rights-ledger"
            | "program-clear-character-rights-ledger"
            | "program-set-character-authored-groom"
            | "program-clear-character-authored-groom"
            | "program-set-character-garment"
            | "program-clear-character-garment"
            | "program-set-character-animation-clip"
            | "program-clear-character-animation-clip"
            | "program-set-identity-sculpt"
            | "program-begin-provider-job-submission"
            | "program-undo"
    )
}

fn parse_expected(text: &str) -> Result<u64, String> {
    text.parse::<u64>()
        .map_err(|_| format!("expected revision must be an unsigned integer, got '{text}'"))
}

/// Parses the shared `<project.json> <expected-revision>` mutation shape used
/// by clear/reset/publish commands.
fn parse_expected_only(
    command: &str,
    args: &[String],
    usage: &str,
    build: impl FnOnce(PathBuf, u64, MutationOptions) -> ProgramCliCommand,
) -> Result<ProgramCliCommand, String> {
    let (positional, options) = parse_options(args, true, command)?;
    let [path, expected] = positional.as_slice() else {
        return Err(usage.to_string());
    };
    Ok(build(
        PathBuf::from(path),
        parse_expected(expected)?,
        options,
    ))
}

fn parse_options(
    args: &[String],
    allow_mutation_options: bool,
    command: &str,
) -> Result<(Vec<String>, MutationOptions), String> {
    let mut positional = Vec::new();
    let mut options = MutationOptions::default();
    let mut literal = false;
    let mut index = 0;
    while index < args.len() {
        let argument = args[index].as_str();
        if literal {
            positional.push(argument.to_string());
            index += 1;
            continue;
        }
        match argument {
            "--" => literal = true,
            "--json" => options.json = true,
            "--actor" if allow_mutation_options => {
                index += 1;
                let actor = args
                    .get(index)
                    .ok_or_else(|| "--actor needs a value".to_string())?;
                if actor.is_empty() {
                    return Err("--actor must not be empty".to_string());
                }
                options.actor = actor.clone();
            }
            "--request-id" if allow_mutation_options => {
                index += 1;
                let request_id = args
                    .get(index)
                    .ok_or_else(|| "--request-id needs a value".to_string())?;
                if request_id.is_empty() {
                    return Err("--request-id must not be empty".to_string());
                }
                options.request_id = Some(request_id.clone());
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option '{other}' for {command}"));
            }
            other => positional.push(other.to_string()),
        }
        index += 1;
    }
    Ok((positional, options))
}

fn parse_body_control_value(text: &str) -> Result<f32, String> {
    let value = text
        .parse::<f32>()
        .map_err(|_| format!("body control value must be a finite number, got '{text}'"))?;
    if !value.is_finite() {
        return Err(format!(
            "body control value must be a finite number, got '{text}'"
        ));
    }
    Ok(value)
}

/// Parses either a JSON object mapping canonical body-control names to values
/// or a serialized [`BodyControlState`] object.
///
/// A serialized state is recognized by its `schema`, `symmetry` or `values`
/// member. A bare map starts from `BodyControlState::new()` and calls the
/// existing checked `set` API for each member in key order.
pub fn parse_body_controls_json(text: &str) -> Result<BodyControlState, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid body-controls JSON: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "body controls must be a JSON object".to_string())?;
    let serialized_state = object.contains_key("schema")
        || object.contains_key("symmetry")
        || object.contains_key("values");
    if serialized_state {
        return serde_json::from_value(value)
            .map_err(|error| format!("invalid BodyControlState JSON: {error}"));
    }

    let mut state = BodyControlState::new();
    for (name, value) in object {
        let spec = BodyControlRegistry::lookup(name).ok_or_else(|| {
            format!(
                "unknown body control '{name}' (expected a canonical dotted name such as 'proportions.height')"
            )
        })?;
        let number = value
            .as_f64()
            .ok_or_else(|| format!("body control '{name}' must have a numeric value"))?;
        let value = number as f32;
        if !value.is_finite() {
            return Err(format!("body control '{name}' value must be finite"));
        }
        state
            .set(spec.id, value)
            .map_err(|error| format!("invalid body control '{name}': {error}"))?;
    }
    state
        .validate()
        .map_err(|error| format!("invalid body controls: {error}"))?;
    Ok(state)
}

fn parse_character_controls_json(text: &str) -> Result<BTreeMap<String, f32>, String> {
    serde_json::from_str(text).map_err(|error| format!("invalid character controls JSON: {error}"))
}

/// Parses either a serialized [`HumanoitMacroState`] object (`schema` and/or
/// `values` present) or a bare map of upstream Humanoit macro ids to values.
///
/// A bare map starts from `HumanoitMacroState::new()` and calls the checked
/// `set` API for each entry in key order. The same parser is used by the
/// harness MCP surface so both transports accept identical state JSON.
pub fn parse_humanoit_macro_json(text: &str) -> Result<HumanoitMacroState, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid humanoit macro JSON: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "humanoit macro must be a JSON object".to_string())?;
    let serialized_state = object.contains_key("schema") || object.contains_key("values");
    if serialized_state {
        return serde_json::from_value(value)
            .map_err(|error| format!("invalid HumanoitMacroState JSON: {error}"));
    }

    let mut state = HumanoitMacroState::new();
    for (name, value) in object {
        let id: HumanoitMacroId = name
            .parse()
            .map_err(|error| format!("unknown humanoit macro '{name}': {error}"))?;
        let number = value
            .as_f64()
            .ok_or_else(|| format!("humanoit macro '{name}' must have a numeric value"))?;
        let value = number as f32;
        if !value.is_finite() {
            return Err(format!("humanoit macro '{name}' value must be finite"));
        }
        state
            .set(id, value)
            .map_err(|error| format!("invalid humanoit macro '{name}': {error}"))?;
    }
    state
        .validate()
        .map_err(|error| format!("invalid humanoit macro: {error}"))?;
    Ok(state)
}

/// Parses a snake_case `CharacterFacePose` label (`neutral`, `blink`, `smile`,
/// `jaw_open`) through the typed serde representation.
pub fn parse_character_face_pose(text: &str) -> Result<CharacterFacePose, String> {
    serde_json::from_value(Value::String(text.to_string()))
        .map_err(|error| format!("invalid character face pose '{text}': {error}"))
}

/// Parses a typed `CharacterGroomReceipt` JSON object. Both the receipt and
/// its nested payload structs deny unknown fields; the program additionally
/// validates paths, byte bounds and the source binding before commit.
pub fn parse_character_groom_json(text: &str) -> Result<CharacterGroomReceipt, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid character groom JSON: {error}"))?;
    serde_json::from_value(value)
        .map_err(|error| format!("invalid CharacterGroomReceipt JSON: {error}"))
}

/// Parses a typed `CharacterGarmentAttachment` JSON object. The attachment
/// struct denies unknown fields, and its structural validator (garment id,
/// portable `.glb` relative path, digest/length bounds) runs before apply.
pub fn parse_character_garment_json(text: &str) -> Result<CharacterGarmentAttachment, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid character garment JSON: {error}"))?;
    let attachment: CharacterGarmentAttachment = serde_json::from_value(value)
        .map_err(|error| format!("invalid CharacterGarmentAttachment JSON: {error}"))?;
    attachment
        .validate()
        .map_err(|error| format!("invalid CharacterGarmentAttachment: {error}"))?;
    Ok(attachment)
}

/// Parses a typed `CharacterAnimationClip` JSON object. The type denies
/// unknown fields; its structural validator runs before apply.
pub fn parse_character_animation_clip_json(text: &str) -> Result<CharacterAnimationClip, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid character animation clip JSON: {error}"))?;
    let clip: CharacterAnimationClip = serde_json::from_value(value)
        .map_err(|error| format!("invalid CharacterAnimationClip JSON: {error}"))?;
    clip.validate()
        .map_err(|error| format!("invalid CharacterAnimationClip: {error}"))?;
    Ok(clip)
}

/// Parses an identity sculpt JSON object with exactly the four topology
/// arrays and validates its topology through the shared program validator.
pub fn parse_identity_sculpt_json(text: &str) -> Result<SuperPersonaIdentitySculpt, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid identity sculpt JSON: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "identity sculpt must be a JSON object".to_string())?;
    if let Some(field) = object.keys().find(|field| {
        !matches!(
            field.as_str(),
            "rest" | "triangles" | "sculpt_positions" | "sculpt_triangles"
        )
    }) {
        return Err(format!("unknown identity sculpt field '{field}'"));
    }
    let sculpt: SuperPersonaIdentitySculpt = serde_json::from_value(value)
        .map_err(|error| format!("invalid SuperPersonaIdentitySculpt JSON: {error}"))?;
    SuperPersonaProgram::validate_identity_sculpt_topology(
        &sculpt.rest,
        &sculpt.triangles,
        &sculpt.sculpt_positions,
        &sculpt.sculpt_triangles,
    )
    .map_err(|error| format!("invalid identity sculpt: {error}"))?;
    Ok(sculpt)
}

/// Parses JSON bytes for the provider job `exact_request` as a strict byte
/// array (integers 0..=255).
pub fn parse_exact_request_json(text: &str) -> Result<Vec<u8>, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid exact_request JSON: {error}"))?;
    let array = value
        .as_array()
        .ok_or_else(|| "exact_request must be a JSON array of bytes 0..=255".to_string())?;
    let mut bytes = Vec::with_capacity(array.len());
    for item in array {
        let Some(number) = item.as_u64() else {
            return Err("exact_request items must be integers 0..=255".to_string());
        };
        let Some(byte) = u8::try_from(number).ok() else {
            return Err("exact_request items must be integers 0..=255".to_string());
        };
        bytes.push(byte);
    }
    Ok(bytes)
}

fn reject_unknown_provider_fields(
    object: &serde_json::Map<String, Value>,
    allowed: &[&str],
    what: &str,
) -> Result<(), String> {
    if let Some(field) = object
        .keys()
        .find(|field| !allowed.contains(&field.as_str()))
    {
        return Err(format!("unknown {what} field '{field}'"));
    }
    Ok(())
}

fn provider_job_text(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= 256 && !text.chars().any(char::is_control)
}

fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn validate_provider_ledger_shape(value: &Value) -> Result<(), String> {
    let ledger = value
        .as_object()
        .ok_or_else(|| "provider job ledger must be a JSON object".to_string())?;
    reject_unknown_provider_fields(ledger, &["jobs"], "provider job ledger")?;
    let jobs = ledger
        .get("jobs")
        .ok_or_else(|| "provider job ledger must contain a 'jobs' object".to_string())?
        .as_object()
        .ok_or_else(|| "provider job ledger 'jobs' must be an object".to_string())?;
    for (job_id, job) in jobs {
        if !provider_job_text(job_id) {
            return Err(format!("invalid provider job id '{job_id}'"));
        }
        let job = job
            .as_object()
            .ok_or_else(|| format!("provider job '{job_id}' must be a JSON object"))?;
        reject_unknown_provider_fields(job, &["request", "state"], "provider job")?;
        let request = job
            .get("request")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("provider job '{job_id}' needs a request object"))?;
        reject_unknown_provider_fields(
            request,
            &[
                "provider",
                "operation",
                "project",
                "payload_digest",
                "estimate",
            ],
            "provider job request",
        )?;
        let estimate = request
            .get("estimate")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("provider job '{job_id}' needs an estimate object"))?;
        reject_unknown_provider_fields(estimate, &["units", "unit_name"], "provider job estimate")?;
        let state = job
            .get("state")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("provider job '{job_id}' state must be a tagged object"))?;
        let state_name = state
            .get("state")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("provider job '{job_id}' state needs a string 'state' tag"))?;
        let allowed: &[&str] = match state_name {
            "draft" | "approved" | "submitting" => &["state"],
            "in_progress" | "output_available" | "failed" | "cancelled" => &["state", "task"],
            "ready" => &["state", "task", "artifact"],
            "response_ready" => &["state", "response", "artifact"],
            other => return Err(format!("unknown provider job state '{other}'")),
        };
        reject_unknown_provider_fields(state, allowed, "provider job state")?;
        if let Some(task) = state.get("task")
            && !task.is_null()
            && !task.as_str().is_some_and(provider_job_text)
        {
            return Err(format!("invalid provider job task for '{job_id}'"));
        }
        if let Some(response) = state.get("response")
            && !response.is_null()
            && !response.as_str().is_some_and(provider_job_text)
        {
            return Err(format!("invalid provider job response for '{job_id}'"));
        }
        if let Some(artifact) = state.get("artifact") {
            let artifact = artifact
                .as_object()
                .ok_or_else(|| format!("provider job '{job_id}' artifact must be an object"))?;
            reject_unknown_provider_fields(
                artifact,
                &["format", "bytes", "sha256"],
                "provider job artifact",
            )?;
            if !artifact
                .get("sha256")
                .and_then(Value::as_str)
                .is_some_and(is_sha256_hex)
            {
                return Err(format!(
                    "invalid provider job artifact sha256 for '{job_id}'"
                ));
            }
        }
    }
    Ok(())
}

/// Strict parser for a serialized [`ProviderJobLedger`]. Unknown fields at the
/// ledger, job, request, estimate, state and artifact levels are rejected, and
/// request identifiers, digests and provider/operation compatibility are
/// validated before apply.
pub fn parse_provider_job_ledger_json(text: &str) -> Result<ProviderJobLedger, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid provider job ledger JSON: {error}"))?;
    validate_provider_ledger_shape(&value)?;
    let ledger: ProviderJobLedger = serde_json::from_value(value)
        .map_err(|error| format!("invalid ProviderJobLedger JSON: {error}"))?;
    for (job_id, job) in ledger.iter() {
        if !provider_job_text(job_id) {
            return Err(format!("invalid provider job id '{job_id}'"));
        }
        let request = job.request();
        if !provider_job_text(&request.project)
            || !provider_job_text(&request.estimate.unit_name)
            || !is_sha256_hex(&request.payload_digest)
            || (request.provider == Provider::NanoBanana
                && request.operation != Operation::ImagePreview)
        {
            return Err(format!("invalid provider job request for '{job_id}'"));
        }
    }
    Ok(ledger)
}

/// Strict parser for a canonical serialized [`RightsLedger`]:
/// `{"entries": {<asset_id>: {asset_id, license_id?, redistribution?,
/// notice_id?, consent_id?}}}`. Unlike the plain derived serde form, unknown
/// top-level and record fields are rejected. Key/record identity and asset-id
/// integrity are checked by `RightsLedger::validate`. The same parser is used
/// by the harness MCP surface.
pub fn parse_rights_ledger_json(text: &str) -> Result<RightsLedger, String> {
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("invalid rights ledger JSON: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "rights ledger must be a JSON object".to_string())?;
    if let Some(key) = object.keys().find(|key| key.as_str() != "entries") {
        return Err(format!("unknown rights ledger field '{key}'"));
    }
    let entries = object
        .get("entries")
        .ok_or_else(|| "rights ledger must contain an 'entries' object".to_string())?
        .as_object()
        .ok_or_else(|| "rights ledger 'entries' must be an object".to_string())?;
    for (key, record) in entries {
        let record = record
            .as_object()
            .ok_or_else(|| format!("rights ledger record '{key}' must be a JSON object"))?;
        if let Some(field) = record.keys().find(|field| {
            !matches!(
                field.as_str(),
                "asset_id" | "license_id" | "redistribution" | "notice_id" | "consent_id"
            )
        }) {
            return Err(format!(
                "unknown rights ledger record field '{field}' for asset '{key}'"
            ));
        }
        let asset_id = record
            .get("asset_id")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("rights ledger record '{key}' needs a string asset_id"))?;
        if asset_id != key {
            return Err(format!(
                "rights ledger key '{key}' does not match record asset_id '{asset_id}'"
            ));
        }
    }
    let ledger: RightsLedger = serde_json::from_value(value)
        .map_err(|error| format!("invalid rights ledger JSON: {error}"))?;
    ledger
        .validate()
        .map_err(|error| format!("invalid rights ledger: {error}"))?;
    Ok(ledger)
}

/// Parses one complete `program-*` argument vector (including the subcommand).
pub fn parse_program_cli_args(args: &[String]) -> Result<ProgramCliCommand, String> {
    let Some(command) = args.first().map(String::as_str) else {
        return Err("missing program subcommand".to_string());
    };
    match command {
        "program-show" => {
            let (positional, options) = parse_options(&args[1..], false, command)?;
            let [path] = positional.as_slice() else {
                return Err("usage: super-persona program-show <project.json> [--json]".to_string());
            };
            Ok(ProgramCliCommand::Show {
                path: PathBuf::from(path),
                json: options.json,
            })
        }
        "program-set-title" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, title] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-title <project.json> <expected-revision> <title> [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetTitle {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                title: title.clone(),
                options,
            })
        }
        "program-replace-look" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, look_path] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-replace-look <project.json> <expected-revision> <look.json> [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            let look_text = std::fs::read_to_string(look_path)
                .map_err(|error| format!("could not read look JSON '{look_path}': {error}"))?;
            let look = MhpkgLookSpec::from_json_str(&look_text)
                .map_err(|error| format!("invalid look JSON: {error}"))?;
            Ok(ProgramCliCommand::ReplaceLook {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                look,
                options,
            })
        }
        "program-set-body-controls" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, controls] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-body-controls <project.json> <expected-revision> '<controls-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetBodyControls {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                controls: parse_body_controls_json(controls)?,
                options,
            })
        }
        "program-set-body-control" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, control, value] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-body-control <project.json> <expected-revision> <control-id> <value> [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            let spec = BodyControlRegistry::lookup(control).ok_or_else(|| {
                format!(
                    "unknown body control '{control}' (expected a canonical dotted name such as 'proportions.height')"
                )
            })?;
            Ok(ProgramCliCommand::SetBodyControl {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                control: spec.id,
                value: parse_body_control_value(value)?,
                options,
            })
        }
        "program-set-character-controls" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, controls] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-character-controls <project.json> <expected-revision> '<controls-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetCharacterControls {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                controls: parse_character_controls_json(controls)?,
                options,
            })
        }
        "program-clear-character-document" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-clear-character-document <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ClearCharacterDocument {
                path,
                expected,
                options,
            },
        ),
        "program-attach-character" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, document] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-attach-character <project.json> <expected-revision> <document.persona.json> [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::AttachCharacter {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                document_path: PathBuf::from(document),
                options,
            })
        }
        "program-reset-body-controls" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-reset-body-controls <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ResetBodyControls {
                path,
                expected,
                options,
            },
        ),
        "program-clear-body-controls" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-clear-body-controls <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ClearBodyControls {
                path,
                expected,
                options,
            },
        ),
        "program-publish-body-controls-to-character-document" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-publish-body-controls-to-character-document <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::PublishBodyControlsToCharacterDocument {
                path,
                expected,
                options,
            },
        ),
        "program-set-humanoit-macro" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, state] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-humanoit-macro <project.json> <expected-revision> '<macro-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetHumanoitMacro {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                state: parse_humanoit_macro_json(state)?,
                options,
            })
        }
        "program-reset-humanoit-macro" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-reset-humanoit-macro <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ResetHumanoitMacro {
                path,
                expected,
                options,
            },
        ),
        "program-clear-humanoit-macro" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-clear-humanoit-macro <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ClearHumanoitMacro {
                path,
                expected,
                options,
            },
        ),
        "program-publish-humanoit-macro-to-character-document" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-publish-humanoit-macro-to-character-document <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::PublishHumanoitMacroToCharacterDocument {
                path,
                expected,
                options,
            },
        ),
        "program-set-character-face-pose" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, pose] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-character-face-pose <project.json> <expected-revision> <pose> [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetCharacterFacePose {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                pose: parse_character_face_pose(pose)?,
                options,
            })
        }
        "program-clear-character-face-pose" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-clear-character-face-pose <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ClearCharacterFacePose {
                path,
                expected,
                options,
            },
        ),
        "program-set-character-rights-ledger" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, ledger] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-character-rights-ledger <project.json> <expected-revision> '<ledger-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetCharacterRightsLedger {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                ledger: parse_rights_ledger_json(ledger)?,
                options,
            })
        }
        "program-clear-character-rights-ledger" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-clear-character-rights-ledger <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ClearCharacterRightsLedger {
                path,
                expected,
                options,
            },
        ),
        "program-set-character-authored-groom" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, groom] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-character-authored-groom <project.json> <expected-revision> '<groom-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetCharacterAuthoredGroom {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                groom: parse_character_groom_json(groom)?,
                options,
            })
        }
        "program-clear-character-authored-groom" => parse_expected_only(
            command,
            &args[1..],
            "usage: super-persona program-clear-character-authored-groom <project.json> <expected-revision> [--json] [--actor <name>] [--request-id <id>]",
            |path, expected, options| ProgramCliCommand::ClearCharacterAuthoredGroom {
                path,
                expected,
                options,
            },
        ),
        "program-set-character-garment" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, garment] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-character-garment <project.json> <expected-revision> '<garment-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetCharacterGarment {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                garment: parse_character_garment_json(garment)?,
                options,
            })
        }
        "program-clear-character-garment" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, garment_id] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-clear-character-garment <project.json> <expected-revision> <garment-id> [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            if garment_id.is_empty() {
                return Err("garment id must not be empty".to_string());
            }
            Ok(ProgramCliCommand::ClearCharacterGarment {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                garment_id: garment_id.clone(),
                options,
            })
        }
        "program-set-character-animation-clip" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, clip] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-character-animation-clip <project.json> <expected-revision> '<clip-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetCharacterAnimationClip {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                clip: parse_character_animation_clip_json(clip)?,
                options,
            })
        }
        "program-clear-character-animation-clip" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, clip_name] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-clear-character-animation-clip <project.json> <expected-revision> <clip-name> [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            if clip_name.is_empty() {
                return Err("clip name must not be empty".to_string());
            }
            Ok(ProgramCliCommand::ClearCharacterAnimationClip {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                clip_name: clip_name.clone(),
                options,
            })
        }
        "program-set-identity-sculpt" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, sculpt] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-set-identity-sculpt <project.json> <expected-revision> '<sculpt-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::SetIdentitySculpt {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                sculpt: parse_identity_sculpt_json(sculpt)?,
                options,
            })
        }
        "program-begin-provider-job-submission" => {
            let (positional, options) = parse_options(&args[1..], true, command)?;
            let [path, expected, ledger, job_id, exact_request] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-begin-provider-job-submission <project.json> <expected-revision> '<ledger-json>' <job-id> '<exact-request-json>' [--json] [--actor <name>] [--request-id <id>]"
                        .to_string(),
                );
            };
            if job_id.is_empty() {
                return Err("job id must not be empty".to_string());
            }
            Ok(ProgramCliCommand::BeginProviderJobSubmission {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                ledger: parse_provider_job_ledger_json(ledger)?,
                job_id: job_id.clone(),
                exact_request: parse_exact_request_json(exact_request)?,
                options,
            })
        }
        "program-undo" => {
            let (positional, options) = parse_options(&args[1..], false, command)?;
            let [path, expected] = positional.as_slice() else {
                return Err(
                    "usage: super-persona program-undo <project.json> <expected-revision> [--json]"
                        .to_string(),
                );
            };
            Ok(ProgramCliCommand::Undo {
                path: PathBuf::from(path),
                expected: parse_expected(expected)?,
                json: options.json,
            })
        }
        other => Err(format!("unknown program subcommand '{other}'")),
    }
}

fn compact_json<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "null".to_string())
}

fn render_summary_text(summary: &ProgramSummary) -> String {
    let mut text = String::new();
    let _ = writeln!(text, "schema: {}", summary.schema);
    let _ = writeln!(text, "project_id: {}", summary.project_id);
    let _ = writeln!(text, "revision: {}", summary.revision);
    let _ = writeln!(
        text,
        "parent_revision: {}",
        summary
            .parent_revision
            .map_or_else(|| "none".to_string(), |revision| revision.to_string())
    );
    let _ = writeln!(text, "title: {}", summary.title);
    let _ = writeln!(text, "look: {}", compact_json(&summary.look));
    let _ = writeln!(
        text,
        "body_controls: {}",
        compact_json(&summary.body_controls)
    );
    let _ = writeln!(
        text,
        "body_control_override_count: {}",
        summary.body_control_override_count
    );
    let _ = writeln!(
        text,
        "humanoit_macro: {}",
        compact_json(&summary.humanoit_macro)
    );
    let _ = writeln!(
        text,
        "humanoit_macro_override_count: {}",
        summary.humanoit_macro_override_count
    );
    let _ = writeln!(
        text,
        "character_document: {}",
        compact_json(&summary.character_document)
    );
    let _ = writeln!(text, "history_len: {}", summary.history_len);
    text
}

fn render_outcome_text(outcome: &ProgramOutcome) -> String {
    let mut text = String::new();
    let receipt = &outcome.receipt;
    let _ = writeln!(text, "command: {}", outcome.command);
    let _ = writeln!(text, "previous_revision: {}", receipt.previous_revision);
    let _ = writeln!(text, "new_revision: {}", receipt.new_revision);
    let _ = writeln!(text, "actor: {}", receipt.actor);
    let _ = writeln!(
        text,
        "request_id: {}",
        receipt.request_id.as_deref().unwrap_or("none")
    );
    let _ = writeln!(
        text,
        "changed_components: {}",
        if receipt.changed_components.is_empty() {
            "none".to_string()
        } else {
            receipt.changed_components.join(",")
        }
    );
    let _ = writeln!(
        text,
        "invalidated_derived: {}",
        if receipt.invalidated_derived.is_empty() {
            "none".to_string()
        } else {
            receipt.invalidated_derived.join(",")
        }
    );
    let _ = writeln!(text, "warnings: {}", receipt.warnings.len());
    let _ = writeln!(text, "unresolved: {}", receipt.unresolved.len());
    let _ = writeln!(text, "evidence_id: {}", receipt.evidence_id);
    text.push_str("--- program ---\n");
    text.push_str(&render_summary_text(&outcome.program));
    text
}

fn render_outcome(outcome: &ProgramOutcome, json: bool) -> Result<String, String> {
    if json {
        let mut text = serde_json::to_string_pretty(outcome).map_err(|error| error.to_string())?;
        text.push('\n');
        Ok(text)
    } else {
        Ok(render_outcome_text(outcome))
    }
}

fn render_summary(summary: &ProgramSummary, json: bool) -> Result<String, String> {
    if json {
        let mut text = serde_json::to_string_pretty(summary).map_err(|error| error.to_string())?;
        text.push('\n');
        Ok(text)
    } else {
        Ok(render_summary_text(summary))
    }
}

fn commit_and_render(
    path: &Path,
    mut program: SuperPersonaProgram,
    expected: u64,
    command: SuperPersonaCommand,
    command_name: &str,
    options: &MutationOptions,
) -> Result<String, String> {
    let receipt = program
        .apply(
            expected,
            command,
            options.actor.as_str(),
            options.request_id.as_deref(),
        )
        .map_err(|error| error.to_string())?;
    program.save(path).map_err(|error| error.to_string())?;
    let outcome = ProgramOutcome {
        command: command_name.to_string(),
        receipt,
        program: ProgramSummary::from_program(&program),
    };
    render_outcome(&outcome, options.json)
}

fn open_and_commit(
    path: &Path,
    expected: u64,
    command: SuperPersonaCommand,
    command_name: &str,
    options: &MutationOptions,
) -> Result<String, String> {
    let program = SuperPersonaProgram::open(path).map_err(|error| error.to_string())?;
    commit_and_render(path, program, expected, command, command_name, options)
}

/// Executes a parsed command, opening and saving the project JSON in place.
///
/// The returned string is deterministic and newline-terminated; JSON mode is
/// therefore directly parseable by a shell or harness.
pub fn execute_program_cli_command(command: ProgramCliCommand) -> Result<String, String> {
    match command {
        ProgramCliCommand::Show { path, json } => {
            let program = SuperPersonaProgram::open(&path).map_err(|error| error.to_string())?;
            render_summary(&ProgramSummary::from_program(&program), json)
        }
        ProgramCliCommand::SetTitle {
            path,
            expected,
            title,
            options,
        } => {
            let program = SuperPersonaProgram::open(&path).map_err(|error| error.to_string())?;
            commit_and_render(
                &path,
                program,
                expected,
                SuperPersonaCommand::SetTitle { title },
                "program-set-title",
                &options,
            )
        }
        ProgramCliCommand::ReplaceLook {
            path,
            expected,
            look,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ReplaceLook { look },
            "program-replace-look",
            &options,
        ),
        ProgramCliCommand::SetBodyControls {
            path,
            expected,
            controls,
            options,
        } => {
            let program = SuperPersonaProgram::open(&path).map_err(|error| error.to_string())?;
            commit_and_render(
                &path,
                program,
                expected,
                SuperPersonaCommand::SetBodyControls { controls },
                "program-set-body-controls",
                &options,
            )
        }
        ProgramCliCommand::SetBodyControl {
            path,
            expected,
            control,
            value,
            options,
        } => {
            let program = SuperPersonaProgram::open(&path).map_err(|error| error.to_string())?;
            // Reconstruct an idempotent replay's complete SetBodyControls
            // command from the ledger entry's pre-command state, matching the
            // harness set_body_control behavior even after later revisions.
            let replay_base = options.request_id.as_deref().and_then(|request_id| {
                program
                    .history()
                    .iter()
                    .rev()
                    .find(|record| record.request_id.as_deref() == Some(request_id))
                    .and_then(|record| match &record.change {
                        SuperPersonaChange::Command(SuperPersonaCommand::SetBodyControls {
                            ..
                        }) => Some(record.before.body_controls.clone()),
                        _ => None,
                    })
            });
            let mut controls = match replay_base {
                Some(state) => state.unwrap_or_default(),
                None => program.body_controls().cloned().unwrap_or_default(),
            };
            controls
                .set(control, value)
                .map_err(|error| format!("invalid body control '{}': {error}", control.name()))?;
            commit_and_render(
                &path,
                program,
                expected,
                SuperPersonaCommand::SetBodyControls { controls },
                "program-set-body-control",
                &options,
            )
        }
        ProgramCliCommand::SetCharacterControls {
            path,
            expected,
            controls,
            options,
        } => {
            let program = SuperPersonaProgram::open(&path).map_err(|error| error.to_string())?;
            commit_and_render(
                &path,
                program,
                expected,
                SuperPersonaCommand::SetCharacterControls { controls },
                "program-set-character-controls",
                &options,
            )
        }
        ProgramCliCommand::ClearCharacterDocument {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearCharacterDocument,
            "program-clear-character-document",
            &options,
        ),
        ProgramCliCommand::AttachCharacter {
            path,
            expected,
            document_path,
            options,
        } => {
            let document =
                CharacterDocument::open(&document_path).map_err(|error| error.to_string())?;
            let program = SuperPersonaProgram::open(&path).map_err(|error| error.to_string())?;
            commit_and_render(
                &path,
                program,
                expected,
                SuperPersonaCommand::AttachCharacterDocument { document },
                "program-attach-character",
                &options,
            )
        }
        ProgramCliCommand::ResetBodyControls {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ResetBodyControls,
            "program-reset-body-controls",
            &options,
        ),
        ProgramCliCommand::ClearBodyControls {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearBodyControls,
            "program-clear-body-controls",
            &options,
        ),
        ProgramCliCommand::PublishBodyControlsToCharacterDocument {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::PublishBodyControlsToCharacterDocument,
            "program-publish-body-controls-to-character-document",
            &options,
        ),
        ProgramCliCommand::SetHumanoitMacro {
            path,
            expected,
            state,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::SetHumanoitMacro { state },
            "program-set-humanoit-macro",
            &options,
        ),
        ProgramCliCommand::ResetHumanoitMacro {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ResetHumanoitMacro,
            "program-reset-humanoit-macro",
            &options,
        ),
        ProgramCliCommand::ClearHumanoitMacro {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearHumanoitMacro,
            "program-clear-humanoit-macro",
            &options,
        ),
        ProgramCliCommand::PublishHumanoitMacroToCharacterDocument {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::PublishHumanoitMacroToCharacterDocument,
            "program-publish-humanoit-macro-to-character-document",
            &options,
        ),
        ProgramCliCommand::SetCharacterFacePose {
            path,
            expected,
            pose,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::SetCharacterFacePose { pose },
            "program-set-character-face-pose",
            &options,
        ),
        ProgramCliCommand::ClearCharacterFacePose {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearCharacterFacePose,
            "program-clear-character-face-pose",
            &options,
        ),
        ProgramCliCommand::SetCharacterRightsLedger {
            path,
            expected,
            ledger,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::SetCharacterRightsLedger { ledger },
            "program-set-character-rights-ledger",
            &options,
        ),
        ProgramCliCommand::ClearCharacterRightsLedger {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearCharacterRightsLedger,
            "program-clear-character-rights-ledger",
            &options,
        ),
        ProgramCliCommand::SetCharacterAuthoredGroom {
            path,
            expected,
            groom,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::SetCharacterAuthoredGroom { groom },
            "program-set-character-authored-groom",
            &options,
        ),
        ProgramCliCommand::ClearCharacterAuthoredGroom {
            path,
            expected,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearCharacterAuthoredGroom,
            "program-clear-character-authored-groom",
            &options,
        ),
        ProgramCliCommand::SetCharacterGarment {
            path,
            expected,
            garment,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::SetCharacterGarment { garment },
            "program-set-character-garment",
            &options,
        ),
        ProgramCliCommand::ClearCharacterGarment {
            path,
            expected,
            garment_id,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearCharacterGarment { garment_id },
            "program-clear-character-garment",
            &options,
        ),
        ProgramCliCommand::SetCharacterAnimationClip {
            path,
            expected,
            clip,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::SetCharacterAnimationClip { clip },
            "program-set-character-animation-clip",
            &options,
        ),
        ProgramCliCommand::ClearCharacterAnimationClip {
            path,
            expected,
            clip_name,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::ClearCharacterAnimationClip { clip_name },
            "program-clear-character-animation-clip",
            &options,
        ),
        ProgramCliCommand::SetIdentitySculpt {
            path,
            expected,
            sculpt,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::SetIdentitySculpt { sculpt },
            "program-set-identity-sculpt",
            &options,
        ),
        ProgramCliCommand::BeginProviderJobSubmission {
            path,
            expected,
            ledger,
            job_id,
            exact_request,
            options,
        } => open_and_commit(
            &path,
            expected,
            SuperPersonaCommand::BeginProviderJobSubmission {
                ledger,
                job_id,
                exact_request,
            },
            "program-begin-provider-job-submission",
            &options,
        ),
        ProgramCliCommand::Undo {
            path,
            expected,
            json,
        } => {
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| error.to_string())?;
            let receipt = program.undo(expected).map_err(|error| error.to_string())?;
            program.save(&path).map_err(|error| error.to_string())?;
            let outcome = ProgramOutcome {
                command: "program-undo".to_string(),
                receipt,
                program: ProgramSummary::from_program(&program),
            };
            render_outcome(&outcome, json)
        }
    }
}

/// Parses and executes one complete `program-*` invocation.
pub fn run_program_cli_args(args: &[String]) -> Result<String, String> {
    execute_program_cli_command(parse_program_cli_args(args)?)
}
