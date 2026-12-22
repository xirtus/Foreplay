//! Revisioned `SuperPersonaProgram` RPC/MCP surface for the Foreplay harness.
//!
//! This module is additive to the legacy `persona_command` /
//! [`crate::persona_mcp::PersonaMcpSession`] surface. Every request names a
//! saved Super Persona project under one of the harness's allowed roots,
//! opens it through [`SuperPersonaProgram::open`], applies at most one
//! revision-checked command through [`SuperPersonaProgram::apply`] or
//! [`SuperPersonaProgram::undo`], and persists the result through
//! [`SuperPersonaProgram::save`]. Project JSON is never edited directly, and
//! no in-memory program state is cached between requests: the saved project
//! and its append-only edit log are the source of truth.
//!
//! Allowed roots default to the harness Super Persona temp directory and can
//! be extended with [`SuperPersonaMcp::add_allowed_root`] or with the
//! `FOREPLAY_HARNESS_SUPER_PERSONA_ROOTS` environment variable (a list of
//! directories separated by the platform path separator). Paths are
//! canonicalized before use; symlink or `..` escapes outside an allowed root
//! are rejected.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use foreplay_persona::body_controls::{BodyControlRegistry, BodyControlState};
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use foreplay_persona::provider_jobs::ProviderJobState;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use super_persona::program_cli::{
    ProgramSummary, parse_body_controls_json, parse_character_animation_clip_json,
    parse_character_face_pose, parse_character_garment_json, parse_character_groom_json,
    parse_exact_request_json, parse_humanoit_macro_json, parse_identity_sculpt_json,
    parse_provider_job_ledger_json, parse_rights_ledger_json,
};
use super_persona::{
    CharacterDocument, CommitReceipt, RedistributionClass, RightsPolicy,
    SUPER_PERSONA_EXPORT_MANIFEST_FILE, SUPER_PERSONA_PROJECT_FILE, SuperPersonaChange,
    SuperPersonaCommand, SuperPersonaError, SuperPersonaProgram,
};

/// Default actor recorded in revision receipts when a request omits `actor`.
pub const DEFAULT_ACTOR: &str = "foreplay-harness.mcp";

/// Environment variable with extra allowed project roots (platform path list).
pub const ALLOWED_ROOTS_ENV: &str = "FOREPLAY_HARNESS_SUPER_PERSONA_ROOTS";

/// Directory used as the default allowed root, under the system temp dir.
fn default_allowed_root() -> PathBuf {
    std::env::temp_dir().join("foreplay_harness_super_persona")
}

/// Environment variable overriding the JSON selection-state file used by
/// default `HarnessSession`s.
pub const SELECTION_STATE_ENV: &str = "FOREPLAY_HARNESS_SUPER_PERSONA_SELECTION_FILE";
/// Default file for the persistent selected character/revision session state.
fn default_selection_state_file() -> PathBuf {
    default_allowed_root().join("selection-state.json")
}

/// The selected character/revision snapshot persisted by the harness session.
///
/// It pins the canonical project path, project revision/id/title and the
/// attached CharacterDocument's revision and source receipt. The selection is
/// a read-only locator/snapshot: selecting does not open or mutate the
/// SuperPersonaProgram, and no program state is cached beyond this metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SuperPersonaSelection {
    pub project_path: String,
    pub project_id: String,
    pub project_revision: u64,
    pub title: String,
    pub character_document_revision: u64,
    pub character_source_relative_path: String,
    pub character_source_sha256: String,
    pub character_source_bytes: u64,
    /// Absolute path to the source `.persona.json` file remembered from
    /// attach/select; used as the default document-folder context for export
    /// package verification.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub character_document_path: Option<String>,
}

impl SuperPersonaSelection {
    fn from_program(
        path: &Path,
        program: &SuperPersonaProgram,
        character_document_path: Option<String>,
    ) -> Result<Self, String> {
        let document = program.character_document().ok_or_else(|| {
            "cannot select a character: no character document is attached".to_string()
        })?;
        let path_text = path
            .to_str()
            .ok_or_else(|| "project path is not valid UTF-8".to_string())?;
        let source = document.source();
        Ok(Self {
            project_path: path_text.to_string(),
            project_id: program.project_id().to_string(),
            project_revision: program.revision(),
            title: program.title().to_string(),
            character_document_revision: document.revision(),
            character_source_relative_path: source.relative_path.clone(),
            character_source_sha256: source.sha256.clone(),
            character_source_bytes: source.bytes,
            character_document_path,
        })
    }
}

/// Deterministic 128-bit target token for a persisted selection snapshot.
/// It covers every selection field (project path/id/revision/title, document
/// revision, source receipt and optional document path), so reselecting after
/// a project change yields a different OSC address target.
#[must_use]
pub fn selection_target_token(selection: &SuperPersonaSelection) -> String {
    let bytes = serde_json::to_vec(selection)
        .expect("SuperPersonaSelection JSON serialization is infallible");
    let digest = super_persona::ControlTake::sha256(&bytes);
    format!("sp1-{}", &digest[..32])
}

const METHODS: [&str; 36] = [
    "super_persona_show",
    "super_persona_set_title",
    "super_persona_replace_look",
    "super_persona_set_body_control",
    "super_persona_set_body_controls",
    "super_persona_reset_body_controls",
    "super_persona_clear_body_controls",
    "super_persona_attach_character_document",
    "super_persona_set_character_control",
    "super_persona_set_character_controls",
    "super_persona_clear_character_document",
    "super_persona_publish_body_controls_to_character_document",
    "super_persona_set_humanoit_macro",
    "super_persona_reset_humanoit_macro",
    "super_persona_clear_humanoit_macro",
    "super_persona_publish_humanoit_macro_to_character_document",
    "super_persona_set_character_face_pose",
    "super_persona_clear_character_face_pose",
    "super_persona_set_character_rights_ledger",
    "super_persona_clear_character_rights_ledger",
    "super_persona_set_character_authored_groom",
    "super_persona_clear_character_authored_groom",
    "super_persona_set_character_garment",
    "super_persona_clear_character_garment",
    "super_persona_set_character_animation_clip",
    "super_persona_clear_character_animation_clip",
    "super_persona_set_identity_sculpt",
    "super_persona_begin_provider_job_submission",
    "super_persona_provider_job_status",
    "super_persona_export_gate_status",
    "super_persona_export_revision_package",
    "super_persona_select_character",
    "super_persona_get_selection",
    "super_persona_clear_selection",
    "super_persona_undo",
    "super_persona_save",
];

/// Harness-side path policy and dispatcher for the Super Persona methods.
///
/// The type carries only the allowed-root configuration; the open program is
/// always loaded from disk for a request and saved before the response is
/// returned.
#[derive(Clone, Debug)]
pub struct SuperPersonaMcp {
    allowed_roots: Vec<PathBuf>,
    selection: RefCell<Option<SuperPersonaSelection>>,
    selection_state_path: Option<PathBuf>,
    /// Per-project document-folder context remembered from a successful
    /// attach in this state. This is never a program cache; it only records
    /// the file path for sidecar/export context.
    character_document_paths: RefCell<BTreeMap<String, String>>,
}

impl SuperPersonaMcp {
    /// Creates the default-root state (no disk access yet).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a root policy from explicitly supplied directories.
    ///
    /// Roots are canonicalized when a path is resolved, so non-existent
    /// roots simply do not authorize anything.
    #[must_use]
    pub fn with_allowed_roots(roots: Vec<PathBuf>) -> Self {
        Self {
            allowed_roots: roots,
            selection: RefCell::new(None),
            selection_state_path: None,
            character_document_paths: RefCell::new(BTreeMap::new()),
        }
    }

    fn remember_character_document_path(&self, project_path: &Path, document_path: &Path) {
        if let (Some(project), Some(document)) = (project_path.to_str(), document_path.to_str()) {
            self.character_document_paths
                .borrow_mut()
                .insert(project.to_string(), document.to_string());
        }
    }

    fn remembered_character_document_path(&self, project_path: &str) -> Option<String> {
        self.character_document_paths
            .borrow()
            .get(project_path)
            .cloned()
    }

    /// Configures the JSON file used to persist selection/revision state.
    ///
    /// This is harness configuration, not an MCP parameter. With this set,
    /// select/clear write the selection atomically and a freshly constructed
    /// state with the same file reloads it lazily.
    pub fn set_selection_state_file(&mut self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        if !path.is_absolute() {
            return Err(format!(
                "selection state file '{}' must be an absolute path",
                path.display()
            ));
        }
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "cannot create selection state directory '{}': {error}",
                    parent.display()
                )
            })?;
        }
        self.selection_state_path = Some(path.to_path_buf());
        Ok(())
    }

    /// The configured persistent selection state file, if any.
    #[must_use]
    pub fn selection_state_file(&self) -> Option<&Path> {
        self.selection_state_path.as_deref()
    }

    /// Resolves the destination of a not-yet-existing export package under an
    /// allowed root. The existing parent is canonicalized so symlink/`..`
    /// escapes are rejected before the core exporter stages any files.
    fn resolve_export_destination(&self, method: &str, raw: &str) -> Result<PathBuf, String> {
        if raw.trim().is_empty() {
            return Err(format!("{method}: 'destination' must not be empty"));
        }
        let input = Path::new(raw);
        if !input.is_absolute() {
            return Err(format!(
                "{method}: export destination '{raw}' must be an absolute path"
            ));
        }
        let parent = input
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .ok_or_else(|| format!("{method}: export destination '{raw}' has no parent folder"))?;
        let canonical_parent = fs::canonicalize(parent).map_err(|error| {
            format!(
                "{method}: cannot resolve export destination parent '{}': {error}",
                parent.display()
            )
        })?;
        if !self.is_within_allowed_roots(&canonical_parent) {
            return Err(format!(
                "{method}: export destination '{}' is outside the allowed Super Persona roots",
                canonical_parent.display()
            ));
        }
        let file_name = input
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                format!("{method}: export destination '{raw}' must have a UTF-8 folder name")
            })?;
        if file_name.is_empty() || file_name == "." || file_name == ".." {
            return Err(format!(
                "{method}: export destination '{raw}' has an invalid folder name"
            ));
        }
        let destination = canonical_parent.join(file_name);
        if destination.exists() {
            return Err(format!(
                "{method}: export destination already exists: {}",
                destination.display()
            ));
        }
        Ok(destination)
    }

    pub(crate) fn load_selection(
        &self,
        method: &str,
    ) -> Result<Option<SuperPersonaSelection>, String> {
        let Some(path) = &self.selection_state_path else {
            return Ok(self.selection.borrow().clone());
        };
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => {
                return Err(format!(
                    "{method}: cannot read selection state '{}': {error}",
                    path.display()
                ));
            }
        };
        let selection: Option<SuperPersonaSelection> =
            serde_json::from_slice(&bytes).map_err(|error| {
                format!(
                    "{method}: invalid selection state '{}': {error}",
                    path.display()
                )
            })?;
        *self.selection.borrow_mut() = selection.clone();
        Ok(selection)
    }

    fn persist_selection(
        &self,
        method: &str,
        selection: Option<SuperPersonaSelection>,
    ) -> Result<(), String> {
        if let Some(path) = &self.selection_state_path {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!(
                        "{method}: cannot create selection state directory '{}': {error}",
                        parent.display()
                    )
                })?;
            }
            let bytes = serde_json::to_vec_pretty(&selection)
                .map_err(|error| format!("{method}: cannot encode selection state: {error}"))?;
            let file_name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("selection-state.json");
            let temporary = path.with_file_name(format!(".{file_name}.tmp-{}", std::process::id()));
            fs::write(&temporary, bytes).map_err(|error| {
                format!(
                    "{method}: cannot write selection state '{}': {error}",
                    temporary.display()
                )
            })?;
            if let Err(error) = fs::rename(&temporary, path) {
                let _ = fs::remove_file(&temporary);
                return Err(format!(
                    "{method}: cannot replace selection state '{}': {error}",
                    path.display()
                ));
            }
        }
        *self.selection.borrow_mut() = selection;
        Ok(())
    }

    /// Canonicalizes and adds one existing directory as an allowed root.
    pub fn add_allowed_root(&mut self, root: impl AsRef<Path>) -> Result<(), String> {
        let root = root.as_ref();
        let canonical = fs::canonicalize(root).map_err(|error| {
            format!(
                "invalid Super Persona allowed root '{}': {error}",
                root.display()
            )
        })?;
        if !canonical.is_dir() {
            return Err(format!(
                "Super Persona allowed root '{}' is not a directory",
                canonical.display()
            ));
        }
        let already_present = self.allowed_roots.iter().any(|existing| {
            fs::canonicalize(existing).ok().as_deref() == Some(canonical.as_path())
        });
        if !already_present {
            self.allowed_roots.push(canonical);
        }
        Ok(())
    }

    /// The configured allowed roots, in insertion order.
    #[must_use]
    pub fn allowed_roots(&self) -> &[PathBuf] {
        &self.allowed_roots
    }

    fn is_within_allowed_roots(&self, resolved: &Path) -> bool {
        self.allowed_roots.iter().any(|root| {
            fs::canonicalize(root).is_ok_and(|canonical_root| resolved.starts_with(canonical_root))
        })
    }

    /// Resolves `path` to the actual project JSON file and enforces the root
    /// policy. A directory must contain `super-persona.project.json`; a file
    /// path must end in `.json`. Canonicalization rejects escapes via `..` and
    /// via symlinks pointing outside the allowed roots.
    fn resolve_project_file(&self, method: &str, raw: &str) -> Result<PathBuf, String> {
        if raw.trim().is_empty() {
            return Err(format!("{method}: 'path' must not be empty"));
        }
        let input = Path::new(raw);
        if !input.is_absolute() {
            return Err(format!(
                "{method}: project path '{raw}' must be an absolute path"
            ));
        }
        let resolved = fs::canonicalize(input)
            .map_err(|error| format!("{method}: cannot resolve project path '{raw}': {error}"))?;
        if !self.is_within_allowed_roots(&resolved) {
            return Err(format!(
                "{method}: project path '{}' is outside the allowed Super Persona roots",
                resolved.display()
            ));
        }
        let file = if resolved.is_dir() {
            let candidate = resolved.join(SUPER_PERSONA_PROJECT_FILE);
            if !candidate.exists() {
                return Err(format!(
                    "{method}: directory '{}' has no {SUPER_PERSONA_PROJECT_FILE}",
                    resolved.display()
                ));
            }
            fs::canonicalize(&candidate).map_err(|error| {
                format!(
                    "{method}: cannot resolve project file '{}': {error}",
                    candidate.display()
                )
            })?
        } else {
            let is_json = resolved
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("json"));
            if !resolved.is_file() || !is_json {
                return Err(format!(
                    "{method}: project path must be a directory containing {SUPER_PERSONA_PROJECT_FILE} or a .json project file"
                ));
            }
            resolved
        };
        if !file.is_file() {
            return Err(format!(
                "{method}: '{}' is not a project file",
                file.display()
            ));
        }
        if !self.is_within_allowed_roots(&file) {
            return Err(format!(
                "{method}: project file '{}' resolves outside the allowed Super Persona roots",
                file.display()
            ));
        }
        Ok(file)
    }

    /// Resolves an attachment path to a `.persona.json` file inside an
    /// allowed root. The document is still loaded/validated with
    /// [`CharacterDocument::open`], which also verifies its source GLB and
    /// enforces that the source stays under the document directory.
    fn resolve_character_document_path(&self, method: &str, raw: &str) -> Result<PathBuf, String> {
        if raw.trim().is_empty() {
            return Err(format!(
                "{method}: 'character_document_path' must not be empty"
            ));
        }
        let input = Path::new(raw);
        if !input.is_absolute() {
            return Err(format!(
                "{method}: character document path '{raw}' must be an absolute path"
            ));
        }
        let resolved = fs::canonicalize(input).map_err(|error| {
            format!("{method}: cannot resolve character document path '{raw}': {error}")
        })?;
        if !self.is_within_allowed_roots(&resolved) {
            return Err(format!(
                "{method}: character document '{}' is outside the allowed Super Persona roots",
                resolved.display()
            ));
        }
        if !resolved.is_file() {
            return Err(format!(
                "{method}: character document '{}' is not a file",
                resolved.display()
            ));
        }
        let is_persona_document = resolved
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name.len() > ".persona.json".len() && name.ends_with(".persona.json")
            });
        if !is_persona_document {
            return Err(format!(
                "{method}: character document path must be a .persona.json file"
            ));
        }
        Ok(resolved)
    }
}

impl Default for SuperPersonaMcp {
    fn default() -> Self {
        let selection_state_path = std::env::var_os(SELECTION_STATE_ENV)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .unwrap_or_else(default_selection_state_file);
        let mut state = Self {
            allowed_roots: vec![default_allowed_root()],
            selection: RefCell::new(None),
            selection_state_path: Some(selection_state_path),
            character_document_paths: RefCell::new(BTreeMap::new()),
        };
        if let Some(raw) = std::env::var_os(ALLOWED_ROOTS_ENV) {
            for root in std::env::split_paths(&raw) {
                if let Ok(canonical) = fs::canonicalize(&root)
                    && canonical.is_dir()
                    && !state.allowed_roots.contains(&canonical)
                {
                    state.allowed_roots.push(canonical);
                }
            }
        }
        state
    }
}

/// Whether `method` is one of the Super Persona RPC methods (with or without
/// the `foreplay/` prefix used by other harness methods).
#[must_use]
pub fn is_method(method: &str) -> bool {
    let method = method.strip_prefix("foreplay/").unwrap_or(method);
    METHODS.contains(&method)
}

/// Discoverable MCP tool schemas for the Super Persona methods.
#[must_use]
pub fn schemas() -> Vec<Value> {
    let path = json!({
        "type": "string",
        "minLength": 1,
        "description": "Optional absolute path to a saved Super Persona project directory (containing super-persona.project.json) or .json project file inside an allowed root. When omitted, the selected character/revision snapshot's project_path is the default target."
    });
    let expected_revision = json!({
        "type": "integer",
        "minimum": 0,
        "description": "Revision the caller last observed. A mismatch is rejected with stale revision and no mutation."
    });
    let actor = json!({
        "type": "string",
        "minLength": 1,
        "description": "Actor recorded in the revision ledger. Defaults to 'foreplay-harness.mcp'."
    });
    let request_id = json!({
        "type": "string",
        "minLength": 1,
        "description": "Optional idempotency key. Replaying the same command with the same id returns the original receipt without a new revision."
    });
    let mutation = |extra: Value, extra_required: &[&str]| {
        let mut properties = Map::new();
        properties.insert("path".to_string(), path.clone());
        properties.insert("expected_revision".to_string(), expected_revision.clone());
        if let Value::Object(extra_properties) = extra {
            properties.extend(extra_properties);
        }
        properties.insert("actor".to_string(), actor.clone());
        properties.insert("request_id".to_string(), request_id.clone());
        let mut required = vec!["expected_revision"];
        required.extend_from_slice(extra_required);
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false
        })
    };
    let read_status = |extra: Value, extra_required: &[&str]| {
        let mut properties = Map::new();
        properties.insert("path".to_string(), path.clone());
        properties.insert("expected_revision".to_string(), expected_revision.clone());
        if let Value::Object(extra_properties) = extra {
            properties.extend(extra_properties);
        }
        let mut required = vec!["expected_revision"];
        required.extend_from_slice(extra_required);
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false
        })
    };
    let title_schema = mutation(
        json!({
            "title": {"type": "string", "description": "New project title (non-empty, at most 200 characters)."}
        }),
        &["title"],
    );
    let look_schema = mutation(
        json!({
            "look": {
                "type": "object",
                "description": "Complete foreplay.mhpkg-look/1 MhpkgLookSpec object; deserialized into the typed look spec before program validation."
            }
        }),
        &["look"],
    );
    let single_control_schema = mutation(
        json!({
            "control": {"type": "string", "description": "Canonical body-control name such as 'build.muscle_mass'."},
            "value": {"type": "number", "description": "Finite value validated against the control's registry range."}
        }),
        &["control", "value"],
    );
    let all_controls_schema = mutation(
        json!({
            "controls": {
                "type": "object",
                "description": "Either a bare map of canonical body-control names to numbers, or a serialized BodyControlState ({schema, symmetry, values})."
            }
        }),
        &["controls"],
    );
    let attach_schema = mutation(
        json!({
            "character_document_path": {
                "type": "string",
                "minLength": 1,
                "description": "Absolute path to a .persona.json CharacterDocument inside an allowed root; loaded and source-verified with CharacterDocument::open."
            }
        }),
        &["character_document_path"],
    );
    let single_character_control_schema = mutation(
        json!({
            "control": {"type": "string", "description": "Character control-map key such as 'body/preset/build' or 'face/blink_both'."},
            "value": {"type": "number", "description": "Finite control value. The complete map is validated by the program."}
        }),
        &["control", "value"],
    );
    let all_character_controls_schema = mutation(
        json!({
            "controls": {
                "type": "object",
                "description": "Complete replacement map of character control names (strings) to finite numbers."
            }
        }),
        &["controls"],
    );
    let humanoit_macro_schema = mutation(
        json!({
            "state": {
                "type": "object",
                "description": "Serialized HumanoitMacroState ({schema: 'foreplay.persona.humanoit-body-macro/1', values: {<plain upstream Humanoit macro id>: number, ...}}) or a bare map of upstream Humanoit macro ids to numbers. Parsed with the shared validating parser (29 controls; height range 145..210, others -100..100).",
                "properties": {
                    "schema": {
                        "type": "string",
                        "description": "Must be 'foreplay.persona.humanoit-body-macro/1' when supplied."
                    },
                    "values": {
                        "type": "object",
                        "description": "Sparse map of Humanoit upstream macro ids (e.g. 'height', 'frame', 'muscle') to finite numbers.",
                        "additionalProperties": {"type": "number"}
                    }
                },
                "additionalProperties": false
            }
        }),
        &["state"],
    );
    let character_face_pose_schema = mutation(
        json!({
            "pose": {
                "type": "string",
                "enum": ["neutral", "blink", "smile", "jaw_open"],
                "description": "Named CharacterFacePose preset applied to the attached CharacterDocument through SetCharacterFacePose."
            }
        }),
        &["pose"],
    );
    let character_rights_ledger_schema = mutation(
        json!({
            "ledger": {
                "type": "object",
                "description": "Strict canonical serialized RightsLedger: an object with only an 'entries' map of asset_id -> RightsRecord. Each record's asset_id must equal its map key; unknown fields, unknown redistribution classes and malformed asset ids are rejected.",
                "properties": {
                    "entries": {
                        "type": "object",
                        "description": "Deterministic asset_id -> RightsRecord map.",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "asset_id": {"type": "string"},
                                "license_id": {"type": ["string", "null"]},
                                "redistribution": {
                                    "type": "string",
                                    "enum": ["redistributable", "user-project-only", "unknown"]
                                },
                                "notice_id": {"type": ["string", "null"]},
                                "consent_id": {"type": ["string", "null"]}
                            },
                            "required": ["asset_id"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["entries"],
                "additionalProperties": false
            }
        }),
        &["ledger"],
    );
    let character_groom_schema = mutation(
        json!({
            "groom": {
                "type": "object",
                "description": "Typed CharacterGroomReceipt JSON. Receipt and nested binding/curves payloads deny unknown fields; the program validates portable relative paths, digests, byte bounds and source_sha256/source_bytes against the attached document's source before commit.",
                "properties": {
                    "binding": {
                        "type": "object",
                        "properties": {
                            "relative_path": {"type": "string"},
                            "sha256": {"type": "string"},
                            "bytes": {"type": "integer", "minimum": 0}
                        },
                        "required": ["relative_path", "sha256", "bytes"],
                        "additionalProperties": false
                    },
                    "curves": {
                        "type": "object",
                        "properties": {
                            "relative_path": {"type": "string"},
                            "sha256": {"type": "string"},
                            "bytes": {"type": "integer", "minimum": 0}
                        },
                        "required": ["relative_path", "sha256", "bytes"],
                        "additionalProperties": false
                    },
                    "source_sha256": {"type": "string"},
                    "source_bytes": {"type": "integer", "minimum": 1}
                },
                "required": ["binding", "curves"],
                "additionalProperties": false
            }
        }),
        &["groom"],
    );
    let character_garment_schema = mutation(
        json!({
            "garment": {
                "type": "object",
                "description": "Typed CharacterGarmentAttachment JSON. The attachment denies unknown fields; structural validation requires a stable garment id, portable relative .glb path, lowercase sha256 and bounded byte count.",
                "properties": {
                    "garment_id": {"type": "string", "minLength": 1},
                    "relative_path": {"type": "string", "minLength": 1},
                    "sha256": {"type": "string", "minLength": 64, "maxLength": 64},
                    "bytes": {"type": "integer", "minimum": 20, "maximum": 67108864}
                },
                "required": ["garment_id", "relative_path", "sha256", "bytes"],
                "additionalProperties": false
            }
        }),
        &["garment"],
    );
    let clear_character_garment_schema = mutation(
        json!({
            "garment_id": {
                "type": "string",
                "minLength": 1,
                "description": "Stable garment id to remove; it must be attached to the CharacterDocument."
            }
        }),
        &["garment_id"],
    );
    let character_animation_clip_schema = mutation(
        json!({
            "clip": {
                "type": "object",
                "description": "Typed CharacterAnimationClip receipt (denies unknown fields): exact source GLB animation name, source digest/bytes, clip definition digest, channel/sampler counts.",
                "properties": {
                    "clip_name": {"type": "string", "minLength": 1},
                    "source_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
                    "source_bytes": {"type": "integer", "minimum": 1},
                    "clip_sha256": {"type": "string", "minLength": 64, "maxLength": 64},
                    "channels": {"type": "integer", "minimum": 1},
                    "samplers": {"type": "integer", "minimum": 1}
                },
                "required": [
                    "clip_name", "source_sha256", "source_bytes", "clip_sha256",
                    "channels", "samplers"
                ],
                "additionalProperties": false
            }
        }),
        &["clip"],
    );
    let clear_character_animation_clip_schema = mutation(
        json!({
            "clip_name": {
                "type": "string",
                "minLength": 1,
                "description": "Exact attached animation clip name to remove."
            }
        }),
        &["clip_name"],
    );
    let identity_sculpt_schema = mutation(
        json!({
            "sculpt": {
                "type": "object",
                "description": "Typed SuperPersonaIdentitySculpt: exactly rest, triangles, sculpt_positions and sculpt_triangles. The four arrays are validated against the shared identity-sculpt topology contract before apply.",
                "properties": {
                    "rest": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
                    "triangles": {"type": "array", "items": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 3, "maxItems": 3}},
                    "sculpt_positions": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}},
                    "sculpt_triangles": {"type": "array", "items": {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 3, "maxItems": 3}}
                },
                "required": ["rest", "triangles", "sculpt_positions", "sculpt_triangles"],
                "additionalProperties": false
            }
        }),
        &["sculpt"],
    );
    let begin_provider_job_submission_schema = mutation(
        json!({
            "ledger": {
                "type": "object",
                "description": "Strict serialized ProviderJobLedger: an object with only a 'jobs' map of job_id -> {request, state}; unknown fields at every level, unknown job states and malformed request digests are rejected.",
                "properties": {
                    "jobs": {
                        "type": "object",
                        "description": "Map of job ids to ProviderJob records.",
                        "additionalProperties": {"type": "object"}
                    }
                },
                "required": ["jobs"],
                "additionalProperties": false
            },
            "job_id": {"type": "string", "minLength": 1, "description": "Approved job id to advance to Submitting."},
            "exact_request": {
                "type": "array",
                "description": "Exact request bytes as a JSON array of integers 0..=255; its SHA-256 must match request.payload_digest.",
                "items": {"type": "integer", "minimum": 0, "maximum": 255}
            }
        }),
        &["ledger", "job_id", "exact_request"],
    );
    let provider_job_status_schema = read_status(
        json!({
            "job_id": {
                "type": "string",
                "minLength": 1,
                "description": "Optional exact provider job id; when omitted all persisted jobs are returned."
            }
        }),
        &[],
    );
    let export_gate_status_schema = read_status(
        json!({
            "known_license_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "description": "The licence ids the caller recognises for redistributable export. A ledger licence id outside this set blocks export."
            }
        }),
        &["known_license_ids"],
    );
    let select_character_schema = read_status(
        json!({
            "character_document_path": {
                "type": "string",
                "minLength": 1,
                "description": "Optional absolute .persona.json path supplying the document-folder context. When omitted, the path remembered by attach or the previous selection is reused and kept in the selection snapshot."
            }
        }),
        &[],
    );
    let export_revision_package_schema = read_status(
        json!({
            "known_license_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "description": "The licence ids the caller recognises for redistributable export. The rights gate must accept every ledger record."
            },
            "destination": {
                "type": "string",
                "minLength": 1,
                "description": "Absolute path for the new self-contained export package folder, whose existing parent must be inside an allowed Super Persona root. The destination must not exist."
            },
            "character_document_path": {
                "type": "string",
                "minLength": 1,
                "description": "Optional absolute .persona.json path giving document-folder context for the source GLB, groom, garment and animation sidecars. When omitted, the selected snapshot's remembered character_document_path is used."
            }
        }),
        &["known_license_ids", "destination"],
    );
    let selection_schema = json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    });
    let simple_schema = || mutation(json!({}), &[]);
    vec![
        json!({
            "name": "super_persona_show",
            "description": "Open a saved Super Persona project under an allowed harness root and return its revisioned program summary (no mutation).",
            "inputSchema": {
                "type": "object",
                "properties": {"path": path.clone()},
                "additionalProperties": false
            },
            "annotations": {"readOnlyHint": true}
        }),
        json!({
            "name": "super_persona_set_title",
            "description": "Apply one revision-checked SetTitle command to a saved Super Persona project and persist it. Returns the program receipt and summary.",
            "inputSchema": title_schema
        }),
        json!({
            "name": "super_persona_replace_look",
            "description": "Apply one revision-checked ReplaceLook command using a typed MhpkgLookSpec object and persist the project.",
            "inputSchema": look_schema
        }),
        json!({
            "name": "super_persona_set_body_control",
            "description": "Apply one revision-checked SetBodyControls command changing a single canonical body control to a value and persist the project.",
            "inputSchema": single_control_schema
        }),
        json!({
            "name": "super_persona_set_body_controls",
            "description": "Apply one revision-checked SetBodyControls command from a control map or serialized BodyControlState and persist the project.",
            "inputSchema": all_controls_schema
        }),
        json!({
            "name": "super_persona_reset_body_controls",
            "description": "Apply one revision-checked ResetBodyControls command (canonical all-neutral linked state kept attached as a snapshot) and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_clear_body_controls",
            "description": "Apply one revision-checked ClearBodyControls command (remove the attached body-control snapshot) and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_attach_character_document",
            "description": "Load a .persona.json CharacterDocument with CharacterDocument::open from an allowed root, verify its source, apply AttachCharacterDocument and persist the project.",
            "inputSchema": attach_schema
        }),
        json!({
            "name": "super_persona_set_character_control",
            "description": "Apply one revision-checked SetCharacterControls command that copies the attached CharacterDocument's complete control map and sets a single control.",
            "inputSchema": single_character_control_schema
        }),
        json!({
            "name": "super_persona_set_character_controls",
            "description": "Apply one revision-checked SetCharacterControls command replacing the attached CharacterDocument's complete control map with the supplied map.",
            "inputSchema": all_character_controls_schema
        }),
        json!({
            "name": "super_persona_clear_character_document",
            "description": "Apply one revision-checked ClearCharacterDocument command removing the attached CharacterDocument snapshot, and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_publish_body_controls_to_character_document",
            "description": "Apply one revision-checked PublishBodyControlsToCharacterDocument command copying program body_controls into the attached CharacterDocument (requires both) and persist.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_set_humanoit_macro",
            "description": "Apply one revision-checked SetHumanoitMacro command from a typed HumanoitMacroState JSON object and persist the project. Separate from the 128-control body_controls state.",
            "inputSchema": humanoit_macro_schema
        }),
        json!({
            "name": "super_persona_reset_humanoit_macro",
            "description": "Apply one revision-checked ResetHumanoitMacro command (upstream defaults: height 173, all other macros 0) while keeping a Humanoit macro snapshot attached, and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_clear_humanoit_macro",
            "description": "Apply one revision-checked ClearHumanoitMacro command removing the program-level Humanoit macro snapshot, and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_publish_humanoit_macro_to_character_document",
            "description": "Apply one revision-checked PublishHumanoitMacroToCharacterDocument command copying the program humanoit_macro snapshot into the attached CharacterDocument (requires both) and persist.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_set_character_face_pose",
            "description": "Apply one revision-checked SetCharacterFacePose command setting a named CharacterFacePose preset on the attached CharacterDocument and persist the project.",
            "inputSchema": character_face_pose_schema
        }),
        json!({
            "name": "super_persona_clear_character_face_pose",
            "description": "Apply one revision-checked ClearCharacterFacePose command removing the attached CharacterDocument's face-pose preset, and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_set_character_rights_ledger",
            "description": "Apply one revision-checked SetCharacterRightsLedger command replacing the attached CharacterDocument's rights ledger from strict canonical JSON, and persist the project.",
            "inputSchema": character_rights_ledger_schema
        }),
        json!({
            "name": "super_persona_clear_character_rights_ledger",
            "description": "Apply one revision-checked ClearCharacterRightsLedger command removing the attached CharacterDocument's rights ledger, and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_set_character_authored_groom",
            "description": "Apply one revision-checked SetCharacterAuthoredGroom command attaching a typed, source-validated CharacterGroomReceipt to the attached CharacterDocument and persist the project.",
            "inputSchema": character_groom_schema
        }),
        json!({
            "name": "super_persona_clear_character_authored_groom",
            "description": "Apply one revision-checked ClearCharacterAuthoredGroom command removing the attached CharacterDocument's authored-groom receipt, and persist the project.",
            "inputSchema": simple_schema()
        }),
        json!({
            "name": "super_persona_set_character_garment",
            "description": "Apply one revision-checked SetCharacterGarment command attaching or replacing a validated CharacterGarmentAttachment on the attached CharacterDocument, and persist the project.",
            "inputSchema": character_garment_schema
        }),
        json!({
            "name": "super_persona_clear_character_garment",
            "description": "Apply one revision-checked ClearCharacterGarment command removing the named attached garment from the CharacterDocument, and persist the project.",
            "inputSchema": clear_character_garment_schema
        }),
        json!({
            "name": "super_persona_set_character_animation_clip",
            "description": "Apply one revision-checked SetCharacterAnimationClip command adding or replacing a validated animation clip on the attached CharacterDocument, and persist the project.",
            "inputSchema": character_animation_clip_schema
        }),
        json!({
            "name": "super_persona_clear_character_animation_clip",
            "description": "Apply one revision-checked ClearCharacterAnimationClip command removing the named animation clip from the attached CharacterDocument, and persist the project.",
            "inputSchema": clear_character_animation_clip_schema
        }),
        json!({
            "name": "super_persona_set_identity_sculpt",
            "description": "Apply one revision-checked SetIdentitySculpt command storing a topology-validated identity sculpt snapshot on the project, and persist it.",
            "inputSchema": identity_sculpt_schema
        }),
        json!({
            "name": "super_persona_begin_provider_job_submission",
            "description": "Apply one revision-checked BeginProviderJobSubmission command advancing an approved document-local provider job to Submitting after checking the exact request bytes, and persist the project.",
            "inputSchema": begin_provider_job_submission_schema
        }),
        json!({
            "name": "super_persona_provider_job_status",
            "description": "Read the persisted provider-job status ledger of a saved Super Persona project without writing it. Returns every job or one requested job_id, with its typed ProviderJobState and review digest. Requires the caller's expected_revision.",
            "inputSchema": provider_job_status_schema,
            "annotations": {"readOnlyHint": true}
        }),
        json!({
            "name": "super_persona_export_gate_status",
            "description": "Evaluate the read-only publish/export-gate status of a saved Super Persona project against a caller-supplied licence policy. Reports allowed, blockers and, when allowed, the export receipt; writes nothing. Requires the caller's expected_revision.",
            "inputSchema": export_gate_status_schema,
            "annotations": {"readOnlyHint": true}
        }),
        json!({
            "name": "super_persona_export_revision_package",
            "description": "Real publish/export flow: after checking expected_revision and the rights gate, call SuperPersonaProgram::export_revision_package to write a new self-contained package folder via the core staged exporter. Returns the package path, manifest, manifest path and digests; project bytes are unchanged.",
            "inputSchema": export_revision_package_schema
        }),
        json!({
            "name": "super_persona_select_character",
            "description": "Select and persist the project's attached character/revision snapshot in this harness session (optionally JSON-file-backed), after checking expected_revision. Does not mutate the SuperPersonaProgram or its project bytes.",
            "inputSchema": select_character_schema
        }),
        json!({
            "name": "super_persona_get_selection",
            "description": "Read the persisted selected character/revision snapshot from this harness session (or its configured selection state file). No mutation.",
            "inputSchema": selection_schema,
            "annotations": {"readOnlyHint": true}
        }),
        json!({
            "name": "super_persona_clear_selection",
            "description": "Clear the selected character/revision snapshot from this harness session and its configured selection state file. Does not mutate the SuperPersonaProgram or its project bytes.",
            "inputSchema": selection_schema
        }),
        json!({
            "name": "super_persona_undo",
            "description": "Create the next revision whose content equals the state before the most recent committed revision, persist it and return the receipt and summary. Undo has no request id and records actor 'undo'.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": path.clone(),
                    "expected_revision": expected_revision.clone()
                },
                "required": ["expected_revision"],
                "additionalProperties": false
            }
        }),
        json!({
            "name": "super_persona_save",
            "description": "Re-open and re-save an already validated Super Persona project through the program API. Optionally rejects a stale expected_revision before writing.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": path,
                    "expected_revision": expected_revision
                },
                "additionalProperties": false
            }
        }),
    ]
}

fn allow_keys(method: &str, object: &Map<String, Value>, allowed: &[&str]) -> Result<(), String> {
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(format!("{method}: unknown parameter '{key}'"));
    }
    Ok(())
}

fn required_known_license_ids(
    method: &str,
    object: &Map<String, Value>,
) -> Result<Vec<String>, String> {
    match object.get("known_license_ids") {
        None => Err(format!("{method}: missing 'known_license_ids'")),
        Some(Value::Array(items)) => {
            let mut ids = Vec::with_capacity(items.len());
            for item in items {
                let Some(id) = item.as_str() else {
                    return Err(format!(
                        "{method}: 'known_license_ids' items must be strings"
                    ));
                };
                if id.is_empty() {
                    return Err(format!(
                        "{method}: 'known_license_ids' items must not be empty"
                    ));
                }
                ids.push(id.to_string());
            }
            Ok(ids)
        }
        Some(_) => Err(format!("{method}: 'known_license_ids' must be an array")),
    }
}

/// Returns the explicit `path` when supplied, otherwise the persistent
/// selected character/revision snapshot's project path. Missing path and
/// missing selection are a deterministic invalid-params error.
fn optional_target_path(
    state: &SuperPersonaMcp,
    method: &str,
    object: &Map<String, Value>,
) -> Result<String, String> {
    match object.get("path") {
        Some(Value::String(path)) if !path.is_empty() => Ok(path.clone()),
        Some(Value::String(_)) => Err(format!("{method}: 'path' must not be empty")),
        Some(_) => Err(format!("{method}: 'path' must be a string")),
        None => state
            .load_selection(method)?
            .map(|selection| selection.project_path)
            .ok_or_else(|| format!("{method}: missing 'path' and no character is selected")),
    }
}

fn optional_character_document_path(
    state: &SuperPersonaMcp,
    method: &str,
    object: &Map<String, Value>,
) -> Result<Option<PathBuf>, String> {
    match object.get("character_document_path") {
        None => Ok(None),
        Some(Value::String(value)) if !value.is_empty() => {
            Ok(Some(state.resolve_character_document_path(method, value)?))
        }
        Some(Value::String(_)) => Err(format!(
            "{method}: 'character_document_path' must not be empty"
        )),
        Some(_) => Err(format!(
            "{method}: 'character_document_path' must be a string"
        )),
    }
}

fn required_string(
    method: &str,
    object: &Map<String, Value>,
    name: &str,
) -> Result<String, String> {
    match object.get(name) {
        Some(Value::String(value)) if !value.is_empty() => Ok(value.clone()),
        Some(Value::String(_)) => Err(format!("{method}: '{name}' must not be empty")),
        Some(_) => Err(format!("{method}: '{name}' must be a string")),
        None => Err(format!("{method}: missing '{name}'")),
    }
}

fn required_revision(method: &str, object: &Map<String, Value>) -> Result<u64, String> {
    match object.get("expected_revision") {
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("{method}: 'expected_revision' must be a non-negative integer")),
        None => Err(format!("{method}: missing 'expected_revision'")),
    }
}

fn optional_actor(method: &str, object: &Map<String, Value>) -> Result<String, String> {
    match object.get("actor") {
        None => Ok(DEFAULT_ACTOR.to_string()),
        Some(Value::String(actor)) if !actor.is_empty() => Ok(actor.clone()),
        Some(Value::String(_)) => Err(format!("{method}: 'actor' must not be empty")),
        Some(_) => Err(format!("{method}: 'actor' must be a string")),
    }
}

fn optional_request_id(
    method: &str,
    object: &Map<String, Value>,
) -> Result<Option<String>, String> {
    match object.get("request_id") {
        None => Ok(None),
        Some(Value::String(request_id)) if !request_id.is_empty() => Ok(Some(request_id.clone())),
        Some(Value::String(_)) => Err(format!("{method}: 'request_id' must not be empty")),
        Some(_) => Err(format!("{method}: 'request_id' must be a string")),
    }
}

fn show_value(path: &Path, program: &SuperPersonaProgram) -> Value {
    json!({
        "success": true,
        "path": path.display().to_string(),
        "program": ProgramSummary::from_program(program),
    })
}

fn outcome_value(
    command: &str,
    path: &Path,
    receipt: &CommitReceipt,
    program: &SuperPersonaProgram,
) -> Value {
    json!({
        "success": true,
        "path": path.display().to_string(),
        "command": command,
        "receipt": receipt,
        "program": ProgramSummary::from_program(program),
    })
}

/// Applies one typed command through the program and persists the project.
fn apply_and_save(
    method: &str,
    path: &Path,
    program: &mut SuperPersonaProgram,
    expected: u64,
    command: SuperPersonaCommand,
    actor: &str,
    request_id: Option<&str>,
) -> Result<Value, String> {
    let receipt = program
        .apply(expected, command, actor, request_id)
        .map_err(|error| format!("{method}: {error}"))?;
    program
        .save(path)
        .map_err(|error| format!("{method}: {error}"))?;
    Ok(outcome_value(method, path, &receipt, program))
}

fn check_expected_revision(
    method: &str,
    program: &SuperPersonaProgram,
    expected: u64,
) -> Result<(), String> {
    if program.revision() != expected {
        return Err(format!(
            "{method}: stale revision: expected {expected}, actual {}",
            program.revision()
        ));
    }
    Ok(())
}

fn provider_job_state_name(state: &ProviderJobState) -> &'static str {
    match state {
        ProviderJobState::Draft => "draft",
        ProviderJobState::Approved => "approved",
        ProviderJobState::Submitting => "submitting",
        ProviderJobState::InProgress { .. } => "in_progress",
        ProviderJobState::OutputAvailable { .. } => "output_available",
        ProviderJobState::Ready { .. } => "ready",
        ProviderJobState::ResponseReady { .. } => "response_ready",
        ProviderJobState::Failed { .. } => "failed",
        ProviderJobState::Cancelled { .. } => "cancelled",
    }
}

fn export_gate_status_value(
    path: &Path,
    program: &SuperPersonaProgram,
    known_license_ids: &[String],
) -> Value {
    let policy = RightsPolicy::new(known_license_ids.iter().cloned());
    let gate = program.export_character_document(&policy);

    let mut blockers = Vec::new();
    let mut document_present = false;
    let mut ledger_present = false;
    let mut rights_record_count = 0usize;
    match program.character_document() {
        None => blockers.push(json!({
            "code": "no_character_document",
            "message": "cannot gate redistributable export: no character document is attached"
        })),
        Some(document) => {
            document_present = true;
            match document.rights_ledger() {
                None => blockers.push(json!({
                    "code": "no_rights_ledger",
                    "message": "cannot gate redistributable export: no character rights ledger is attached"
                })),
                Some(ledger) => {
                    ledger_present = true;
                    rights_record_count = ledger.len();
                    for record in ledger.records() {
                        match record.license_id.as_deref() {
                            Some(license_id)
                                if !license_id.trim().is_empty()
                                    && policy.knows_license(license_id) => {}
                            Some(license_id) => blockers.push(json!({
                                "code": "unknown_license",
                                "asset_id": record.asset_id,
                                "license_id": license_id
                            })),
                            None => blockers.push(json!({
                                "code": "unknown_license",
                                "asset_id": record.asset_id,
                                "license_id": null
                            })),
                        }
                        if record.redistribution != RedistributionClass::Redistributable {
                            blockers.push(json!({
                                "code": "not_redistributable",
                                "asset_id": record.asset_id,
                                "redistribution": record.redistribution
                            }));
                        }
                    }
                }
            }
        }
    }

    let (allowed, export_receipt, gate_error) = match gate {
        Ok(receipt) => (true, Some(json!(receipt)), Value::Null),
        Err(error) => (false, None, json!(error.to_string())),
    };
    if !allowed && blockers.is_empty() {
        blockers.push(json!({
            "code": "gate_refused",
            "message": gate_error
        }));
    }
    json!({
        "success": true,
        "path": path.display().to_string(),
        "project_id": program.project_id(),
        "revision": program.revision(),
        "document_present": document_present,
        "ledger_present": ledger_present,
        "rights_record_count": rights_record_count,
        "known_license_ids": known_license_ids,
        "allowed": allowed,
        "publish_ready": allowed,
        "export_receipt": export_receipt,
        "gate_error": gate_error,
        "blockers": blockers,
    })
}

/// Handles one Super Persona method call. `params` must be an object (or
/// null for an empty object). Errors are deterministic plain-text messages;
/// the RPC layer maps them to `-32602 Invalid params`.
pub fn dispatch(state: &SuperPersonaMcp, method: &str, params: &Value) -> Result<Value, String> {
    let method = method.strip_prefix("foreplay/").unwrap_or(method);
    let empty = Value::Object(Map::new());
    let object = match params {
        Value::Null => empty.as_object().expect("empty object"),
        Value::Object(object) => object,
        _ => return Err(format!("{method}: params must be an object")),
    };
    match method {
        "super_persona_show" => {
            allow_keys(method, object, &["path"])?;
            let raw_path = optional_target_path(state, method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            Ok(show_value(&path, &program))
        }
        "super_persona_set_title" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "title", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let title = required_string(method, object, "title")?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            let receipt = program
                .apply(
                    expected,
                    SuperPersonaCommand::SetTitle { title },
                    &actor,
                    request_id.as_deref(),
                )
                .map_err(|error| format!("{method}: {error}"))?;
            program
                .save(&path)
                .map_err(|error| format!("{method}: {error}"))?;
            Ok(outcome_value(method, &path, &receipt, &program))
        }
        "super_persona_replace_look" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "look", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let look_value = object
                .get("look")
                .ok_or_else(|| format!("{method}: missing 'look'"))?;
            let look: MhpkgLookSpec = serde_json::from_value(look_value.clone())
                .map_err(|error| format!("{method}: invalid look specification: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ReplaceLook { look },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_set_body_control" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "control",
                    "value",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let control = required_string(method, object, "control")?;
            let spec = BodyControlRegistry::lookup(&control).ok_or_else(|| {
                format!(
                    "{method}: unknown body control '{control}' (expected a canonical dotted name such as 'build.muscle_mass')"
                )
            })?;
            let number = object
                .get("value")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("{method}: 'value' must be a number"))?;
            let value = number as f32;
            if !value.is_finite() {
                return Err(format!("{method}: 'value' must be finite"));
            }
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            // For an idempotent replay the full SetBodyControls command must be
            // reconstructed against the state that preceded the original
            // request, otherwise a later revision would change the derived
            // command and turn the replay into an idempotency conflict.
            let replay_base = request_id.as_deref().and_then(|request_id| {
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
            controls.set(spec.id, value).map_err(|error| {
                format!("{method}: invalid body control '{}': {error}", spec.name)
            })?;
            let receipt = program
                .apply(
                    expected,
                    SuperPersonaCommand::SetBodyControls { controls },
                    &actor,
                    request_id.as_deref(),
                )
                .map_err(|error| format!("{method}: {error}"))?;
            program
                .save(&path)
                .map_err(|error| format!("{method}: {error}"))?;
            Ok(outcome_value(method, &path, &receipt, &program))
        }
        "super_persona_set_body_controls" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "controls",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let controls_value = object
                .get("controls")
                .ok_or_else(|| format!("{method}: missing 'controls'"))?;
            let controls: BodyControlState = parse_body_controls_json(&controls_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            let receipt = program
                .apply(
                    expected,
                    SuperPersonaCommand::SetBodyControls { controls },
                    &actor,
                    request_id.as_deref(),
                )
                .map_err(|error| format!("{method}: {error}"))?;
            program
                .save(&path)
                .map_err(|error| format!("{method}: {error}"))?;
            Ok(outcome_value(method, &path, &receipt, &program))
        }
        "super_persona_reset_body_controls" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ResetBodyControls,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_body_controls" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearBodyControls,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_attach_character_document" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "character_document_path",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let raw_document_path = required_string(method, object, "character_document_path")?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let document_path =
                state.resolve_character_document_path(method, &raw_document_path)?;
            let document = CharacterDocument::open(&document_path)
                .map_err(|error| format!("{method}: {error}"))?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            let outcome = apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::AttachCharacterDocument { document },
                &actor,
                request_id.as_deref(),
            )?;
            state.remember_character_document_path(&path, &document_path);
            Ok(outcome)
        }
        "super_persona_set_character_control" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "control",
                    "value",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let control = required_string(method, object, "control")?;
            let number = object
                .get("value")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("{method}: 'value' must be a number"))?;
            let value = number as f32;
            if !value.is_finite() {
                return Err(format!("{method}: 'value' must be finite"));
            }
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            // Like the single body-control helper, an idempotent replay must
            // rebuild the complete map from the ledger entry's pre-command
            // document so a later revision cannot change the derived command.
            let replay_base = request_id.as_deref().and_then(|request_id| {
                program
                    .history()
                    .iter()
                    .rev()
                    .find(|record| record.request_id.as_deref() == Some(request_id))
                    .and_then(|record| match &record.change {
                        SuperPersonaChange::Command(
                            SuperPersonaCommand::SetCharacterControls { .. },
                        ) => Some(
                            record
                                .before
                                .character_document
                                .as_ref()
                                .map(|document| document.controls().clone()),
                        ),
                        _ => None,
                    })
            });
            let mut controls = match replay_base {
                Some(base) => base.unwrap_or_default(),
                None => program.character_controls().cloned().unwrap_or_default(),
            };
            controls.insert(control, value);
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetCharacterControls { controls },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_set_character_controls" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "controls",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let controls_value = object
                .get("controls")
                .ok_or_else(|| format!("{method}: missing 'controls'"))?;
            let controls: BTreeMap<String, f32> = serde_json::from_value(controls_value.clone())
                .map_err(|error| format!("{method}: invalid character controls: {error}"))?;
            if let Some((name, _)) = controls.iter().find(|(_, value)| !value.is_finite()) {
                return Err(format!(
                    "{method}: character control '{name}' value must be finite"
                ));
            }
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetCharacterControls { controls },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_character_document" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearCharacterDocument,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_publish_body_controls_to_character_document" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            let receipt = program
                .publish_body_controls_to_character_document(
                    expected,
                    &actor,
                    request_id.as_deref(),
                )
                .map_err(|error| format!("{method}: {error}"))?;
            program
                .save(&path)
                .map_err(|error| format!("{method}: {error}"))?;
            Ok(outcome_value(method, &path, &receipt, &program))
        }
        "super_persona_set_humanoit_macro" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "state", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let state_value = object
                .get("state")
                .ok_or_else(|| format!("{method}: missing 'state'"))?;
            let macro_state = parse_humanoit_macro_json(&state_value.to_string())
                .map_err(|error| format!("{method}: invalid humanoit macro state: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetHumanoitMacro { state: macro_state },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_reset_humanoit_macro" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ResetHumanoitMacro,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_humanoit_macro" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearHumanoitMacro,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_publish_humanoit_macro_to_character_document" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            let receipt = program
                .publish_humanoit_macro_to_character_document(
                    expected,
                    &actor,
                    request_id.as_deref(),
                )
                .map_err(|error| format!("{method}: {error}"))?;
            program
                .save(&path)
                .map_err(|error| format!("{method}: {error}"))?;
            Ok(outcome_value(method, &path, &receipt, &program))
        }
        "super_persona_set_character_face_pose" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "pose", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let pose_value = object
                .get("pose")
                .ok_or_else(|| format!("{method}: missing 'pose'"))?;
            let pose_text = pose_value
                .as_str()
                .ok_or_else(|| format!("{method}: 'pose' must be a string"))?;
            let pose = parse_character_face_pose(pose_text)
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetCharacterFacePose { pose },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_character_face_pose" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearCharacterFacePose,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_set_character_rights_ledger" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "ledger", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let ledger_value = object
                .get("ledger")
                .ok_or_else(|| format!("{method}: missing 'ledger'"))?;
            let ledger = parse_rights_ledger_json(&ledger_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetCharacterRightsLedger { ledger },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_character_rights_ledger" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearCharacterRightsLedger,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_set_character_authored_groom" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "groom", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let groom_value = object
                .get("groom")
                .ok_or_else(|| format!("{method}: missing 'groom'"))?;
            let groom = parse_character_groom_json(&groom_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetCharacterAuthoredGroom { groom },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_character_authored_groom" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearCharacterAuthoredGroom,
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_set_character_garment" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "garment",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let garment_value = object
                .get("garment")
                .ok_or_else(|| format!("{method}: missing 'garment'"))?;
            let garment = parse_character_garment_json(&garment_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetCharacterGarment { garment },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_character_garment" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "garment_id",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let garment_id = required_string(method, object, "garment_id")?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearCharacterGarment { garment_id },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_set_character_animation_clip" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "clip", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let clip_value = object
                .get("clip")
                .ok_or_else(|| format!("{method}: missing 'clip'"))?;
            let clip = parse_character_animation_clip_json(&clip_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetCharacterAnimationClip { clip },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_clear_character_animation_clip" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "clip_name",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let clip_name = required_string(method, object, "clip_name")?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::ClearCharacterAnimationClip { clip_name },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_set_identity_sculpt" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "sculpt", "actor", "request_id"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let sculpt_value = object
                .get("sculpt")
                .ok_or_else(|| format!("{method}: missing 'sculpt'"))?;
            let sculpt = parse_identity_sculpt_json(&sculpt_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::SetIdentitySculpt { sculpt },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_begin_provider_job_submission" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "ledger",
                    "job_id",
                    "exact_request",
                    "actor",
                    "request_id",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let ledger_value = object
                .get("ledger")
                .ok_or_else(|| format!("{method}: missing 'ledger'"))?;
            let ledger = parse_provider_job_ledger_json(&ledger_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let job_id = required_string(method, object, "job_id")?;
            let exact_request_value = object
                .get("exact_request")
                .ok_or_else(|| format!("{method}: missing 'exact_request'"))?;
            let exact_request = parse_exact_request_json(&exact_request_value.to_string())
                .map_err(|error| format!("{method}: {error}"))?;
            let actor = optional_actor(method, object)?;
            let request_id = optional_request_id(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            apply_and_save(
                method,
                &path,
                &mut program,
                expected,
                SuperPersonaCommand::BeginProviderJobSubmission {
                    ledger,
                    job_id,
                    exact_request,
                },
                &actor,
                request_id.as_deref(),
            )
        }
        "super_persona_provider_job_status" => {
            allow_keys(method, object, &["path", "expected_revision", "job_id"])?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let job_id = match object.get("job_id") {
                None | Some(Value::Null) => None,
                Some(Value::String(job_id)) if !job_id.is_empty() => Some(job_id.clone()),
                Some(Value::String(_)) => {
                    return Err(format!("{method}: 'job_id' must not be empty"));
                }
                Some(_) => return Err(format!("{method}: 'job_id' must be a string")),
            };
            let path = state.resolve_project_file(method, &raw_path)?;
            let program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            check_expected_revision(method, &program, expected)?;
            let ledger = program.snapshot().provider_job_ledger.as_ref();
            let mut jobs = Vec::new();
            if let Some(ledger) = ledger {
                for (id, job) in ledger.iter() {
                    if job_id.as_deref().is_some_and(|wanted| wanted != id) {
                        continue;
                    }
                    jobs.push(json!({
                        "job_id": id,
                        "state_name": provider_job_state_name(job.state()),
                        "state": job.state(),
                        "review_digest": job.review_digest(),
                        "request": job.request(),
                    }));
                }
            }
            if let Some(requested) = &job_id
                && jobs.is_empty()
            {
                return Err(format!("{method}: provider job '{requested}' not found"));
            }
            Ok(json!({
                "success": true,
                "path": path.display().to_string(),
                "project_id": program.project_id(),
                "revision": program.revision(),
                "ledger_present": ledger.is_some(),
                "job_count": jobs.len(),
                "requested_job_id": job_id,
                "jobs": jobs,
            }))
        }
        "super_persona_export_gate_status" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "known_license_ids"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let known_license_ids = required_known_license_ids(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            check_expected_revision(method, &program, expected)?;
            Ok(export_gate_status_value(
                &path,
                &program,
                &known_license_ids,
            ))
        }
        "super_persona_export_revision_package" => {
            allow_keys(
                method,
                object,
                &[
                    "path",
                    "expected_revision",
                    "known_license_ids",
                    "destination",
                    "character_document_path",
                ],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let known_license_ids = required_known_license_ids(method, object)?;
            let raw_destination = required_string(method, object, "destination")?;
            let explicit_document_path = optional_character_document_path(state, method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let previous_selection = state.load_selection(method)?;
            let program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            check_expected_revision(method, &program, expected)?;
            let path_text = path
                .to_str()
                .ok_or_else(|| format!("{method}: project path is not valid UTF-8"))?
                .to_string();
            let document_path = match explicit_document_path {
                Some(document_path) => document_path,
                None => {
                    let remembered = state
                        .remembered_character_document_path(&path_text)
                        .or_else(|| {
                            previous_selection
                                .as_ref()
                                .filter(|previous| previous.project_path == path_text)
                                .and_then(|previous| previous.character_document_path.clone())
                        })
                        .ok_or_else(|| {
                            format!(
                                "{method}: no character_document_path was supplied and the selection has no remembered document path"
                            )
                        })?;
                    state.resolve_character_document_path(method, &remembered)?
                }
            };
            let destination = state.resolve_export_destination(method, &raw_destination)?;
            let policy = RightsPolicy::new(known_license_ids.iter().cloned());
            let manifest = program
                .export_revision_package(&policy, &document_path, &destination)
                .map_err(|error| format!("{method}: {error}"))?;
            let manifest_path = destination.join(SUPER_PERSONA_EXPORT_MANIFEST_FILE);
            let digests = json!({
                "canonical_digest": &manifest.canonical_digest,
                "editable_digest": &manifest.editable_digest,
                "provenance_digest": &manifest.provenance_digest,
                "project_sha256": &manifest.project_sha256,
                "character_document_sha256": &manifest.character_document_sha256,
                "reference_byte_ledger_sha256": &manifest.reference_byte_ledger_sha256,
            });
            let manifest_json = serde_json::to_value(&manifest)
                .map_err(|error| format!("{method}: cannot encode export manifest: {error}"))?;
            Ok(json!({
                "success": true,
                "path": destination.display().to_string(),
                "package_path": destination.display().to_string(),
                "manifest_path": manifest_path.display().to_string(),
                "project_path": path.display().to_string(),
                "character_document_path": document_path.display().to_string(),
                "revision": manifest.revision,
                "cleared_asset_ids": &manifest.cleared_asset_ids,
                "file_count": manifest.files.len(),
                "digests": digests,
                "manifest": manifest_json,
            }))
        }
        "super_persona_select_character" => {
            allow_keys(
                method,
                object,
                &["path", "expected_revision", "character_document_path"],
            )?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let previous_selection = state.load_selection(method)?;
            let program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            check_expected_revision(method, &program, expected)?;
            let path_text = path
                .to_str()
                .ok_or_else(|| format!("{method}: project path is not valid UTF-8"))?
                .to_string();
            let explicit_document_path = optional_character_document_path(state, method, object)?;
            if let Some(document_path) = &explicit_document_path {
                let loaded = CharacterDocument::open(document_path)
                    .map_err(|error| format!("{method}: {error}"))?;
                let selected = program
                    .character_document()
                    .expect("character document presence checked above");
                if loaded.source().sha256 != selected.source().sha256
                    || loaded.source().relative_path != selected.source().relative_path
                {
                    return Err(format!(
                        "{method}: character document source does not match the selected program document"
                    ));
                }
            }
            let character_document_path = match explicit_document_path {
                Some(document_path) => Some(document_path),
                None => state
                    .remembered_character_document_path(&path_text)
                    .or_else(|| {
                        previous_selection
                            .as_ref()
                            .filter(|previous| previous.project_path == path_text)
                            .and_then(|previous| previous.character_document_path.clone())
                    })
                    .map(PathBuf::from),
            };
            let selection = SuperPersonaSelection::from_program(
                &path,
                &program,
                character_document_path
                    .and_then(|document_path| document_path.to_str().map(str::to_string)),
            )
            .map_err(|error| format!("{method}: {error}"))?;
            state.persist_selection(method, Some(selection.clone()))?;
            let selection_token = selection_target_token(&selection);
            Ok(json!({
                "success": true,
                "selection": selection,
                "selection_token": selection_token,
                "persisted": state.selection_state_path.is_some(),
            }))
        }
        "super_persona_get_selection" => {
            allow_keys(method, object, &[])?;
            let selection = state.load_selection(method)?;
            let selection_token = selection.as_ref().map(selection_target_token);
            Ok(json!({
                "success": true,
                "selected": selection.is_some(),
                "selection": selection,
                "selection_token": selection_token,
            }))
        }
        "super_persona_clear_selection" => {
            allow_keys(method, object, &[])?;
            let previous = state.load_selection(method)?;
            state.persist_selection(method, None)?;
            Ok(json!({
                "success": true,
                "cleared": previous.is_some(),
                "selection": null,
                "selection_token": null,
            }))
        }
        "super_persona_undo" => {
            allow_keys(method, object, &["path", "expected_revision"])?;
            let raw_path = optional_target_path(state, method, object)?;
            let expected = required_revision(method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let mut program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            let receipt = program
                .undo(expected)
                .map_err(|error| format!("{method}: {error}"))?;
            program
                .save(&path)
                .map_err(|error| format!("{method}: {error}"))?;
            Ok(outcome_value(method, &path, &receipt, &program))
        }
        "super_persona_save" => {
            allow_keys(method, object, &["path", "expected_revision"])?;
            let raw_path = optional_target_path(state, method, object)?;
            let path = state.resolve_project_file(method, &raw_path)?;
            let program =
                SuperPersonaProgram::open(&path).map_err(|error| format!("{method}: {error}"))?;
            if let Some(value) = object.get("expected_revision") {
                let expected = value.as_u64().ok_or_else(|| {
                    format!("{method}: 'expected_revision' must be a non-negative integer")
                })?;
                if expected != program.revision() {
                    let error = SuperPersonaError::StaleRevision {
                        expected,
                        actual: program.revision(),
                    };
                    return Err(format!("{method}: {error}"));
                }
            }
            program
                .save(&path)
                .map_err(|error| format!("{method}: {error}"))?;
            Ok(json!({
                "success": true,
                "path": path.display().to_string(),
                "command": method,
                "saved": true,
                "program": ProgramSummary::from_program(&program),
            }))
        }
        other => Err(format!("unknown Super Persona method '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_persona::humanoit_macro::{HumanoitMacroId, HumanoitMacroState};
    use foreplay_persona::provider_jobs::{
        CostEstimate, Operation, Provider, ProviderJobLedger, ProviderJobState, ProviderRequest,
    };
    use std::time::{SystemTime, UNIX_EPOCH};
    use super_persona::{
        CharacterSourceOrigin, CharacterSourceProvenance, RedistributionClass, RightsLedger,
        RightsRecord, SuperPersonaIdentitySculpt,
    };

    fn glb_bytes(json: &[u8]) -> Vec<u8> {
        let json_len = json.len().next_multiple_of(4);
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((20 + json_len as u32).to_le_bytes());
        bytes.extend((json_len as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes.resize(20 + json_len, b' ');
        bytes
    }

    fn assert_f32(actual: &Value, expected: f64) {
        let actual = actual.as_f64().expect("numeric JSON value");
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    /// Creates a real, source-verified CharacterDocument fixture under `root`.
    fn character_fixture(root: &Path) -> PathBuf {
        fs::create_dir_all(root).expect("fixture root");
        let source = root.join("Assets/Hero GLB.glb");
        fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        fs::write(
            &source,
            glb_bytes(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .expect("write GLB");
        let document = root.join("Hero.persona.json");
        CharacterDocument::create(
            &document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Harness super persona fixture".into(),
            },
        )
        .expect("create character document");
        document
    }

    fn decode_hex_digest(hex: &str) -> Vec<u8> {
        assert!(hex.len() % 2 == 0, "even-length hex digest");
        (0..hex.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).expect("hex digest digit"))
            .collect()
    }

    /// Writes the minimal valid PGBIND01/PGDRAW01 sidecar pair under the
    /// document folder and returns their paths.
    fn write_valid_authored_groom(document_path: &Path) -> (PathBuf, PathBuf) {
        let document = CharacterDocument::open(document_path).expect("open document for groom");
        let digest = decode_hex_digest(&document.source().sha256);
        let mut binding = b"PGBIND01".to_vec();
        binding.extend_from_slice(&digest);
        for word in [3_u32, 1, 0, 1, 2] {
            binding.extend_from_slice(&word.to_le_bytes());
        }
        for value in [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0] {
            binding.extend_from_slice(&value.to_le_bytes());
        }
        let mut curves = b"PGDRAW01".to_vec();
        curves.extend_from_slice(&digest);
        for word in [1_u32, 3, 0, 2, 0, 1, 2] {
            curves.extend_from_slice(&word.to_le_bytes());
        }
        for value in [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.3, 0.4, 0.0, 0.0, 0.0, 0.00003,
            0.0, 0.0, 0.08, 0.00002,
        ] {
            curves.extend_from_slice(&value.to_le_bytes());
        }
        let directory = document_path.parent().expect("document parent");
        let binding_file = directory.join("Hair.pgbind");
        let curves_file = directory.join("Hair.pgdraw");
        fs::write(&binding_file, binding).expect("write binding sidecar");
        fs::write(&curves_file, curves).expect("write curves sidecar");
        (binding_file, curves_file)
    }

    /// Small structurally valid self-contained skinned garment GLB.
    fn garment_glb_bytes() -> Vec<u8> {
        let positions: Vec<f32> = vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0];
        let joints: Vec<u16> = vec![0; 12];
        let weights: Vec<f32> = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let indices: Vec<u16> = vec![0, 1, 2];
        let mut bin = Vec::new();
        for value in &positions {
            bin.extend(value.to_le_bytes());
        }
        for value in &joints {
            bin.extend(value.to_le_bytes());
        }
        for value in &weights {
            bin.extend(value.to_le_bytes());
        }
        for value in &indices {
            bin.extend(value.to_le_bytes());
        }
        let buffer_bytes = bin.len() as u32;
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let json = serde_json::json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "skin": 0}, {"name": "joint"}],
            "skins": [{"joints": [1]}],
            "meshes": [{
                "name": "Garment",
                "primitives": [{
                    "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                    "indices": 3,
                    "mode": 4
                }]
            }],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0.0, 0.0, 0.0], "max": [0.5, 0.5, 0.0]},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 36},
                {"buffer": 0, "byteOffset": 36, "byteLength": 24},
                {"buffer": 0, "byteOffset": 60, "byteLength": 48},
                {"buffer": 0, "byteOffset": 108, "byteLength": 6}
            ],
            "buffers": [{"byteLength": buffer_bytes}]
        });
        let mut json = serde_json::to_vec(&json).expect("serialize garment glTF JSON");
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let total = 12 + 8 + json.len() + 8 + bin.len();
        let mut bytes = b"glTF".to_vec();
        bytes.extend(2_u32.to_le_bytes());
        bytes.extend((total as u32).to_le_bytes());
        bytes.extend((json.len() as u32).to_le_bytes());
        bytes.extend(b"JSON");
        bytes.extend(json);
        bytes.extend((bin.len() as u32).to_le_bytes());
        bytes.extend(b"BIN\0");
        bytes.extend(bin);
        bytes
    }

    /// Creates a source-verified CharacterDocument whose GLB has one named
    /// animation clip ("Walk").
    fn character_fixture_with_animation(root: &Path) -> PathBuf {
        fs::create_dir_all(root).expect("animation fixture root");
        let source = root.join("Assets/Animated GLB.glb");
        fs::create_dir_all(source.parent().expect("source parent")).expect("asset dir");
        let animation_source = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "Root"}],
            "accessors": [
                {"componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]},
                {"componentType": 5126, "count": 2, "type": "VEC3"}
            ],
            "animations": [{
                "name": "Walk",
                "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                "samplers": [{"input": 0, "output": 1, "interpolation": "LINEAR"}]
            }]
        });
        fs::write(
            &source,
            glb_bytes(&serde_json::to_vec(&animation_source).expect("animation GLB JSON")),
        )
        .expect("write animated GLB");
        let document = root.join("Animated.persona.json");
        CharacterDocument::create(
            &document,
            &source,
            CharacterSourceProvenance {
                origin: CharacterSourceOrigin::Humanoit,
                label: "Harness animation fixture".into(),
            },
        )
        .expect("create animated character document");
        document
    }

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "foreplay_harness_super_persona_{label}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn rejects_paths_outside_allowed_roots_and_relative_paths() {
        let allowed = temp_dir("allowed");
        let outside = temp_dir("outside");
        let project = outside.join("super-persona.project.json");
        SuperPersonaProgram::new_project("Outside project")
            .expect("new project")
            .save(&project)
            .expect("save outside project");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);

        let absolute = json!({"path": project.display().to_string()});
        let error = dispatch(&state, "super_persona_show", &absolute)
            .expect_err("an outside project must be rejected");
        assert!(
            error.contains("outside the allowed Super Persona roots"),
            "{error}"
        );

        let relative = json!({"path": "super-persona.project.json"});
        let error = dispatch(&state, "super_persona_show", &relative)
            .expect_err("a relative path must be rejected");
        assert!(error.contains("must be an absolute path"), "{error}");

        // Adding the directory as an allowed root makes the same path usable.
        let mut state = state;
        state.add_allowed_root(&outside).expect("add root");
        let value = dispatch(&state, "super_persona_show", &absolute).expect("allowed show");
        assert_eq!(value["program"]["title"], "Outside project");
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escape_from_allowed_root() {
        let allowed = temp_dir("symlink_allowed");
        let outside = temp_dir("symlink_outside");
        SuperPersonaProgram::new_project("Linked project")
            .expect("new project")
            .save(&outside.join("super-persona.project.json"))
            .expect("save linked project");
        std::os::unix::fs::symlink(&outside, allowed.join("escape")).expect("symlink");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let params = json!({"path": allowed.join("escape").display().to_string()});
        let error = dispatch(&state, "super_persona_show", &params)
            .expect_err("a symlink escape must be rejected");
        assert!(
            error.contains("outside the allowed Super Persona roots"),
            "{error}"
        );
    }

    #[test]
    fn rejects_unknown_parameters_and_missing_expected_revision() {
        let allowed = temp_dir("params");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Params project")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed]);
        let params = json!({"path": project_dir.display().to_string(), "bogus": true});
        let error = dispatch(&state, "super_persona_show", &params)
            .expect_err("unknown parameter must be rejected");
        assert!(error.contains("unknown parameter 'bogus'"), "{error}");

        let params = json!({
            "path": project_dir.display().to_string(),
            "title": "No revision"
        });
        let error = dispatch(&state, "super_persona_set_title", &params)
            .expect_err("missing expected_revision must be rejected");
        assert!(error.contains("missing 'expected_revision'"), "{error}");
    }

    #[test]
    fn character_document_and_body_lifecycle_commands_roundtrip() {
        let allowed = temp_dir("lifecycle");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Lifecycle")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let document_path = character_fixture(&allowed);
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document,
                "actor": "attach-test",
                "request_id": "attach-1"
            }),
        )
        .expect("attach character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);
        assert_eq!(
            attached["receipt"]["changed_components"],
            json!(["character"])
        );
        assert_eq!(attached["program"]["character_document"]["revision"], 0);

        let single = dispatch(
            &state,
            "super_persona_set_character_control",
            &json!({
                "path": path,
                "expected_revision": 1,
                "control": "body/preset/build",
                "value": -0.4,
                "request_id": "char-single-1"
            }),
        )
        .expect("set one character control");
        assert_eq!(single["receipt"]["new_revision"], 2);
        assert_eq!(single["program"]["character_document"]["revision"], 1);
        assert_f32(
            &single["program"]["character_document"]["controls"]["body/preset/build"],
            -0.4,
        );

        // Replaying the same request id from the stale original revision still
        // returns the original receipt without creating a revision.
        let replay = dispatch(
            &state,
            "super_persona_set_character_control",
            &json!({
                "path": path,
                "expected_revision": 1,
                "control": "body/preset/build",
                "value": -0.4,
                "request_id": "char-single-1"
            }),
        )
        .expect("replay character control");
        assert_eq!(replay["receipt"], single["receipt"]);
        assert_eq!(replay["program"]["revision"], 2);

        // Character control keys are validated by the program.
        let bad_control = dispatch(
            &state,
            "super_persona_set_character_control",
            &json!({
                "path": path,
                "expected_revision": 2,
                "control": "invalid_control_name",
                "value": 0.1
            }),
        )
        .expect_err("invalid character control must be rejected");
        assert!(
            bad_control.contains("invalid character control name or value"),
            "{bad_control}"
        );

        let complete = dispatch(
            &state,
            "super_persona_set_character_controls",
            &json!({
                "path": path,
                "expected_revision": 2,
                "controls": {
                    "body/preset/build": 0.5,
                    "face/blink_both": 0.25
                }
            }),
        )
        .expect("set complete character control map");
        assert_eq!(complete["receipt"]["new_revision"], 3);
        assert_eq!(complete["program"]["character_document"]["revision"], 2);
        assert_f32(
            &complete["program"]["character_document"]["controls"]["body/preset/build"],
            0.5,
        );
        assert_f32(
            &complete["program"]["character_document"]["controls"]["face/blink_both"],
            0.25,
        );

        let publish_without_body = dispatch(
            &state,
            "super_persona_publish_body_controls_to_character_document",
            &json!({"path": path, "expected_revision": 3}),
        )
        .expect_err("publish without body controls must fail");
        assert!(
            publish_without_body.contains("no body controls are attached"),
            "{publish_without_body}"
        );

        let body = dispatch(
            &state,
            "super_persona_set_body_controls",
            &json!({
                "path": path,
                "expected_revision": 3,
                "controls": {"build.muscle_mass": 0.6}
            }),
        )
        .expect("set body controls");
        assert_eq!(body["receipt"]["new_revision"], 4);

        let published = dispatch(
            &state,
            "super_persona_publish_body_controls_to_character_document",
            &json!({
                "path": path,
                "expected_revision": 4,
                "actor": "publisher",
                "request_id": "publish-1"
            }),
        )
        .expect("publish body controls");
        assert_eq!(published["receipt"]["new_revision"], 5);
        assert_eq!(
            published["receipt"]["changed_components"],
            json!(["character"])
        );
        assert_f32(
            &published["program"]["character_document"]["body_controls"]["values"]["build.muscle_mass"],
            0.6,
        );
        assert_f32(
            &published["program"]["body_controls"]["values"]["build.muscle_mass"],
            0.6,
        );

        let reset = dispatch(
            &state,
            "super_persona_reset_body_controls",
            &json!({"path": path, "expected_revision": 5}),
        )
        .expect("reset body controls");
        assert_eq!(reset["receipt"]["new_revision"], 6);
        assert_eq!(
            reset["receipt"]["changed_components"],
            json!(["body_controls"])
        );
        assert_eq!(reset["program"]["body_control_override_count"], 0);
        assert!(reset["program"]["body_controls"].is_object());
        assert_f32(
            &reset["program"]["character_document"]["body_controls"]["values"]["build.muscle_mass"],
            0.6,
        );

        let clear_body = dispatch(
            &state,
            "super_persona_clear_body_controls",
            &json!({"path": path, "expected_revision": 6}),
        )
        .expect("clear body controls");
        assert_eq!(clear_body["receipt"]["new_revision"], 7);
        assert!(clear_body["program"]["body_controls"].is_null());

        let clear_document = dispatch(
            &state,
            "super_persona_clear_character_document",
            &json!({"path": path, "expected_revision": 7}),
        )
        .expect("clear character document");
        assert_eq!(clear_document["receipt"]["new_revision"], 8);
        assert!(clear_document["program"]["character_document"].is_null());
        assert_eq!(clear_document["program"]["history_len"], 8);

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload project");
        assert_eq!(reloaded.revision(), 8);
        assert_eq!(reloaded.history().len(), 8);
        assert!(reloaded.character_document().is_none());
        assert!(reloaded.body_controls().is_none());
    }

    #[test]
    fn character_document_paths_are_confined_and_must_be_persona_json() {
        let allowed = temp_dir("doc_allowed");
        let outside = temp_dir("doc_outside");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Confined attachments")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let outside_document = character_fixture(&outside);
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();

        let denied = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": outside_document.display().to_string()
            }),
        )
        .expect_err("outside character document must be rejected");
        assert!(
            denied.contains("outside the allowed Super Persona roots"),
            "{denied}"
        );

        let raw_json = project_dir.join(SUPER_PERSONA_PROJECT_FILE);
        let wrong_kind = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": raw_json.display().to_string()
            }),
        )
        .expect_err("raw project JSON must not be accepted as a character document");
        assert!(wrong_kind.contains(".persona.json"), "{wrong_kind}");

        // A tampered source GLB makes CharacterDocument::open reject the
        // attachment before the program is applied.
        let tampered = allowed.join("tampered");
        let tampered_document = character_fixture(&tampered);
        fs::write(
            tampered.join("Assets/Hero GLB.glb"),
            glb_bytes(br#"{"asset":{"version":"2.0"},"extras":{"tone":"b"}}"#),
        )
        .expect("tamper source");
        let source_changed = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": tampered_document.display().to_string()
            }),
        )
        .expect_err("tampered source GLB must be rejected");
        assert!(
            source_changed.contains("source GLB changed"),
            "{source_changed}"
        );

        let unchanged = dispatch(&state, "super_persona_show", &json!({"path": path}))
            .expect("show after rejected attachments");
        assert_eq!(unchanged["program"]["revision"], 0);
        assert!(unchanged["program"]["character_document"].is_null());

        // Unknown or missing parameters remain strictly rejected for the new
        // character-document command.
        let unknown = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": outside_document.display().to_string(),
                "bogus": true
            }),
        )
        .expect_err("unknown parameter must be rejected");
        assert!(unknown.contains("unknown parameter 'bogus'"), "{unknown}");
    }

    #[test]
    fn humanoit_macro_lifecycle_publish_and_reload_roundtrip() {
        let allowed = temp_dir("humanoit_macro");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Humanoit macro project")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let document_path = character_fixture(&allowed);
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let mut macro_state = HumanoitMacroState::new();
        macro_state
            .set(HumanoitMacroId::Frame, 40.0)
            .expect("set frame macro");
        let macro_json = serde_json::to_value(&macro_state).expect("serialize macro state");

        // The typed HumanoitMacroState deserializer validates range before any
        // program mutation.
        let invalid = dispatch(
            &state,
            "super_persona_set_humanoit_macro",
            &json!({
                "path": path,
                "expected_revision": 0,
                "state": {
                    "schema": "foreplay.persona.humanoit-body-macro/1",
                    "values": {"frame": 500.0}
                }
            }),
        )
        .expect_err("out-of-range macro must be rejected");
        assert!(
            invalid.contains("invalid humanoit macro state"),
            "{invalid}"
        );

        let unknown_id = dispatch(
            &state,
            "super_persona_set_humanoit_macro",
            &json!({
                "path": path,
                "expected_revision": 0,
                "state": {"values": {"notARealMacro": 1.0}}
            }),
        )
        .expect_err("unknown macro id must be rejected");
        assert!(
            unknown_id.contains("invalid humanoit macro state"),
            "{unknown_id}"
        );

        let missing_state = dispatch(
            &state,
            "super_persona_set_humanoit_macro",
            &json!({"path": path, "expected_revision": 0}),
        )
        .expect_err("missing state must be rejected");
        assert!(missing_state.contains("missing 'state'"), "{missing_state}");

        let unknown_param = dispatch(
            &state,
            "super_persona_set_humanoit_macro",
            &json!({
                "path": path,
                "expected_revision": 0,
                "state": macro_json,
                "bogus": true
            }),
        )
        .expect_err("unknown parameter must be rejected");
        assert!(
            unknown_param.contains("unknown parameter 'bogus'"),
            "{unknown_param}"
        );

        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document,
                "request_id": "macro-attach-1"
            }),
        )
        .expect("attach character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);

        let set = dispatch(
            &state,
            "super_persona_set_humanoit_macro",
            &json!({
                "path": path,
                "expected_revision": 1,
                "state": macro_json,
                "actor": "macro-test",
                "request_id": "macro-set-1"
            }),
        )
        .expect("set humanoit macro");
        assert_eq!(set["receipt"]["new_revision"], 2);
        assert_eq!(
            set["receipt"]["changed_components"],
            json!(["humanoit_macro"])
        );
        assert_eq!(set["program"]["humanoit_macro_override_count"], 1);
        assert_f32(&set["program"]["humanoit_macro"]["values"]["frame"], 40.0);
        assert!(set["program"]["body_controls"].is_null());

        // Same request id and state from the stale revision replays the
        // original receipt without a new revision.
        let replay = dispatch(
            &state,
            "super_persona_set_humanoit_macro",
            &json!({
                "path": path,
                "expected_revision": 1,
                "state": serde_json::to_value(&macro_state).expect("serialize macro state"),
                "actor": "macro-test",
                "request_id": "macro-set-1"
            }),
        )
        .expect("replay humanoit macro set");
        assert_eq!(replay["receipt"], set["receipt"]);
        assert_eq!(replay["program"]["revision"], 2);

        let reset = dispatch(
            &state,
            "super_persona_reset_humanoit_macro",
            &json!({"path": path, "expected_revision": 2}),
        )
        .expect("reset humanoit macro");
        assert_eq!(reset["receipt"]["new_revision"], 3);
        assert_eq!(reset["program"]["humanoit_macro_override_count"], 0);
        assert!(reset["program"]["humanoit_macro"].is_object());

        let undo = dispatch(
            &state,
            "super_persona_undo",
            &json!({"path": path, "expected_revision": 3}),
        )
        .expect("undo humanoit macro reset");
        assert_eq!(undo["receipt"]["new_revision"], 4);
        assert_eq!(undo["program"]["humanoit_macro_override_count"], 1);
        assert_f32(&undo["program"]["humanoit_macro"]["values"]["frame"], 40.0);

        let cleared = dispatch(
            &state,
            "super_persona_clear_humanoit_macro",
            &json!({"path": path, "expected_revision": 4}),
        )
        .expect("clear humanoit macro");
        assert_eq!(cleared["receipt"]["new_revision"], 5);
        assert!(cleared["program"]["humanoit_macro"].is_null());

        let publish_without_macro = dispatch(
            &state,
            "super_persona_publish_humanoit_macro_to_character_document",
            &json!({"path": path, "expected_revision": 5}),
        )
        .expect_err("publish without macro state must fail");
        assert!(
            publish_without_macro.contains("no humanoit macro state is attached"),
            "{publish_without_macro}"
        );

        let set_again = dispatch(
            &state,
            "super_persona_set_humanoit_macro",
            &json!({
                "path": path,
                "expected_revision": 5,
                "state": serde_json::to_value(&macro_state).expect("serialize macro state")
            }),
        )
        .expect("set humanoit macro again");
        assert_eq!(set_again["receipt"]["new_revision"], 6);

        let published = dispatch(
            &state,
            "super_persona_publish_humanoit_macro_to_character_document",
            &json!({
                "path": path,
                "expected_revision": 6,
                "actor": "macro-publisher",
                "request_id": "macro-publish-1"
            }),
        )
        .expect("publish humanoit macro");
        assert_eq!(published["receipt"]["new_revision"], 7);
        assert_eq!(
            published["receipt"]["changed_components"],
            json!(["character"])
        );
        assert_eq!(published["program"]["character_document"]["revision"], 1);
        assert_f32(
            &published["program"]["character_document"]["humanoit_macro"]["values"]["frame"],
            40.0,
        );
        assert!(published["program"]["body_controls"].is_null());
        assert_eq!(published["program"]["humanoit_macro_override_count"], 1);

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload project");
        assert_eq!(reloaded.revision(), 7);
        assert_eq!(reloaded.history().len(), 7);
        assert_eq!(
            reloaded
                .humanoit_macro()
                .expect("reloaded macro snapshot")
                .override_count(),
            1
        );
        assert!(
            reloaded
                .character_document()
                .expect("reloaded character document")
                .humanoit_macro()
                .is_some()
        );
        assert!(reloaded.body_controls().is_none());

        let clear_document = dispatch(
            &state,
            "super_persona_clear_character_document",
            &json!({"path": path, "expected_revision": 7}),
        )
        .expect("clear character document");
        assert_eq!(clear_document["receipt"]["new_revision"], 8);

        let publish_without_document = dispatch(
            &state,
            "super_persona_publish_humanoit_macro_to_character_document",
            &json!({"path": path, "expected_revision": 8}),
        )
        .expect_err("publish without character document must fail");
        assert!(
            publish_without_document.contains("no character document is attached"),
            "{publish_without_document}"
        );

        let after_failures = dispatch(&state, "super_persona_show", &json!({"path": path}))
            .expect("show after failures");
        assert_eq!(after_failures["program"]["revision"], 8);
    }

    #[test]
    fn character_authored_groom_commands_roundtrip() {
        let allowed = temp_dir("authored_groom");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Authored groom")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let document_path = character_fixture(&allowed);
        let (binding_file, curves_file) = write_valid_authored_groom(&document_path);
        let document = CharacterDocument::open(&document_path).expect("open document");
        let receipt = document
            .validated_authored_groom(&document_path, &binding_file, &curves_file)
            .expect("validated authored groom");
        let groom_json = serde_json::to_value(&receipt).expect("serialize groom receipt");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();
        let document_string = document_path.display().to_string();

        let no_document = dispatch(
            &state,
            "super_persona_set_character_authored_groom",
            &json!({
                "path": path,
                "expected_revision": 0,
                "groom": groom_json
            }),
        )
        .expect_err("authored groom needs an attached character document");
        assert!(
            no_document.contains("no character document is attached"),
            "{no_document}"
        );

        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document_string
            }),
        )
        .expect("attach character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);

        let set = dispatch(
            &state,
            "super_persona_set_character_authored_groom",
            &json!({
                "path": path,
                "expected_revision": 1,
                "groom": groom_json,
                "actor": "groom-test",
                "request_id": "groom-set-1"
            }),
        )
        .expect("set authored groom");
        assert_eq!(set["receipt"]["new_revision"], 2);
        assert_eq!(set["receipt"]["changed_components"], json!(["character"]));
        assert_eq!(
            set["program"]["character_document"]["authored_groom"]["binding"]["relative_path"],
            "Hair.pgbind"
        );
        assert_eq!(
            set["program"]["character_document"]["authored_groom"]["curves"]["relative_path"],
            "Hair.pgdraw"
        );
        assert_eq!(
            set["program"]["character_document"]["authored_groom"]["source_sha256"],
            document.source().sha256.as_str()
        );
        assert_eq!(set["program"]["character_document"]["revision"], 1);

        let replay = dispatch(
            &state,
            "super_persona_set_character_authored_groom",
            &json!({
                "path": path,
                "expected_revision": 1,
                "groom": serde_json::to_value(&receipt).expect("serialize groom receipt"),
                "actor": "groom-test",
                "request_id": "groom-set-1"
            }),
        )
        .expect("replay authored groom");
        assert_eq!(replay["receipt"], set["receipt"]);
        assert_eq!(replay["program"]["revision"], 2);

        let mut unknown_field = serde_json::to_value(&receipt).expect("serialize groom receipt");
        unknown_field["bogus"] = json!(true);
        let invalid = dispatch(
            &state,
            "super_persona_set_character_authored_groom",
            &json!({
                "path": path,
                "expected_revision": 2,
                "groom": unknown_field
            }),
        )
        .expect_err("unknown groom receipt field must be rejected");
        assert!(
            invalid.contains("invalid CharacterGroomReceipt JSON"),
            "{invalid}"
        );

        let mut forged_source = serde_json::to_value(&receipt).expect("serialize groom receipt");
        forged_source["source_sha256"] = json!("f".repeat(64));
        let source_mismatch = dispatch(
            &state,
            "super_persona_set_character_authored_groom",
            &json!({
                "path": path,
                "expected_revision": 2,
                "groom": forged_source
            }),
        )
        .expect_err("source mismatch must be rejected");
        assert!(
            source_mismatch.to_lowercase().contains("source"),
            "{source_mismatch}"
        );
        let after_failures = dispatch(&state, "super_persona_show", &json!({"path": path}))
            .expect("show after rejected grooms");
        assert_eq!(after_failures["program"]["revision"], 2);

        let cleared = dispatch(
            &state,
            "super_persona_clear_character_authored_groom",
            &json!({"path": path, "expected_revision": 2}),
        )
        .expect("clear authored groom");
        assert_eq!(cleared["receipt"]["new_revision"], 3);
        assert!(cleared["program"]["character_document"]["authored_groom"].is_null());

        let undo = dispatch(
            &state,
            "super_persona_undo",
            &json!({"path": path, "expected_revision": 3}),
        )
        .expect("undo authored groom clear");
        assert_eq!(undo["receipt"]["new_revision"], 4);
        assert_eq!(
            undo["program"]["character_document"]["authored_groom"]["binding"]["relative_path"],
            "Hair.pgbind"
        );

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload project");
        assert_eq!(reloaded.revision(), 4);
        assert_eq!(reloaded.history().len(), 4);
        assert_eq!(
            reloaded
                .character_document()
                .expect("reloaded document")
                .authored_groom()
                .expect("reloaded authored groom")
                .binding_relative_path(),
            "Hair.pgbind"
        );
    }

    #[test]
    fn character_garment_commands_roundtrip() {
        let allowed = temp_dir("character_garment");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Character garment")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let document_path = character_fixture(&allowed);
        let garment_dir = allowed.join("Outfits");
        fs::create_dir_all(&garment_dir).expect("garment dir");
        let garment_path = garment_dir.join("Top.glb");
        fs::write(&garment_path, garment_glb_bytes()).expect("write garment GLB");
        let document = CharacterDocument::open(&document_path).expect("open document");
        let attachment = document
            .validated_garment_attachment(&document_path, "outfit_top", &garment_path)
            .expect("validated garment attachment");
        let garment_json = serde_json::to_value(&attachment).expect("serialize garment");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();
        let document_string = document_path.display().to_string();

        let no_document = dispatch(
            &state,
            "super_persona_set_character_garment",
            &json!({
                "path": path,
                "expected_revision": 0,
                "garment": garment_json
            }),
        )
        .expect_err("garment needs an attached character document");
        assert!(
            no_document.contains("no character document is attached"),
            "{no_document}"
        );

        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document_string
            }),
        )
        .expect("attach character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);

        let set = dispatch(
            &state,
            "super_persona_set_character_garment",
            &json!({
                "path": path,
                "expected_revision": 1,
                "garment": garment_json,
                "actor": "garment-test",
                "request_id": "garment-set-1"
            }),
        )
        .expect("set character garment");
        assert_eq!(set["receipt"]["new_revision"], 2);
        assert_eq!(set["receipt"]["changed_components"], json!(["character"]));
        assert_eq!(
            set["program"]["character_document"]["garments"]["outfit_top"]["garment_id"],
            "outfit_top"
        );
        assert_eq!(
            set["program"]["character_document"]["garments"]["outfit_top"]["relative_path"],
            "Outfits/Top.glb"
        );
        assert_eq!(set["program"]["character_document"]["revision"], 1);

        let replay = dispatch(
            &state,
            "super_persona_set_character_garment",
            &json!({
                "path": path,
                "expected_revision": 1,
                "garment": serde_json::to_value(&attachment).expect("serialize garment"),
                "actor": "garment-test",
                "request_id": "garment-set-1"
            }),
        )
        .expect("replay character garment");
        assert_eq!(replay["receipt"], set["receipt"]);
        assert_eq!(replay["program"]["revision"], 2);

        let mut unknown_field = serde_json::to_value(&attachment).expect("serialize garment");
        unknown_field["bogus"] = json!(true);
        let invalid = dispatch(
            &state,
            "super_persona_set_character_garment",
            &json!({
                "path": path,
                "expected_revision": 2,
                "garment": unknown_field
            }),
        )
        .expect_err("unknown garment field must be rejected");
        assert!(
            invalid.contains("invalid CharacterGarmentAttachment JSON"),
            "{invalid}"
        );

        let mut invalid_id = serde_json::to_value(&attachment).expect("serialize garment");
        invalid_id["garment_id"] = json!("bad id!");
        let invalid_id = dispatch(
            &state,
            "super_persona_set_character_garment",
            &json!({
                "path": path,
                "expected_revision": 2,
                "garment": invalid_id
            }),
        )
        .expect_err("invalid garment id must be rejected");
        assert!(
            invalid_id.contains("invalid CharacterGarmentAttachment"),
            "{invalid_id}"
        );

        let missing_id = dispatch(
            &state,
            "super_persona_clear_character_garment",
            &json!({"path": path, "expected_revision": 2}),
        )
        .expect_err("missing garment_id must be rejected");
        assert!(missing_id.contains("missing 'garment_id'"), "{missing_id}");

        let cleared = dispatch(
            &state,
            "super_persona_clear_character_garment",
            &json!({
                "path": path,
                "expected_revision": 2,
                "garment_id": "outfit_top"
            }),
        )
        .expect("clear character garment");
        assert_eq!(cleared["receipt"]["new_revision"], 3);
        assert!(cleared["program"]["character_document"]["garments"].is_null());

        let missing_attachment = dispatch(
            &state,
            "super_persona_clear_character_garment",
            &json!({
                "path": path,
                "expected_revision": 3,
                "garment_id": "outfit_top"
            }),
        )
        .expect_err("clearing an unknown garment must fail");
        assert!(
            missing_attachment.contains("is not attached"),
            "{missing_attachment}"
        );
        let after_failures = dispatch(&state, "super_persona_show", &json!({"path": path}))
            .expect("show after failed garment clears");
        assert_eq!(after_failures["program"]["revision"], 3);

        let undo = dispatch(
            &state,
            "super_persona_undo",
            &json!({"path": path, "expected_revision": 3}),
        )
        .expect("undo garment clear");
        assert_eq!(undo["receipt"]["new_revision"], 4);
        assert_eq!(
            undo["program"]["character_document"]["garments"]["outfit_top"]["garment_id"],
            "outfit_top"
        );

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload project");
        assert_eq!(reloaded.revision(), 4);
        assert_eq!(reloaded.history().len(), 4);
        let reloaded_document = reloaded
            .character_document()
            .expect("reloaded character document");
        assert_eq!(reloaded_document.garment_attachments().len(), 1);
        assert_eq!(
            reloaded_document
                .garment_attachment("outfit_top")
                .expect("reloaded garment")
                .relative_path,
            "Outfits/Top.glb"
        );
    }

    #[test]
    fn character_animation_clip_commands_roundtrip() {
        let allowed = temp_dir("animation_clip");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Animation clip")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let document_path = character_fixture_with_animation(&allowed);
        let document = CharacterDocument::open(&document_path).expect("open document");
        let clip = document
            .validated_animation_clip(&document_path, "Walk")
            .expect("validated animation clip");
        let clip_json = serde_json::to_value(&clip).expect("serialize animation clip");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();
        let document_string = document_path.display().to_string();

        let no_document = dispatch(
            &state,
            "super_persona_set_character_animation_clip",
            &json!({
                "path": path,
                "expected_revision": 0,
                "clip": clip_json
            }),
        )
        .expect_err("animation clip needs an attached character document");
        assert!(
            no_document.contains("no character document is attached"),
            "{no_document}"
        );

        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document_string
            }),
        )
        .expect("attach animated character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);

        let set = dispatch(
            &state,
            "super_persona_set_character_animation_clip",
            &json!({
                "path": path,
                "expected_revision": 1,
                "clip": clip_json,
                "actor": "clip-test",
                "request_id": "clip-set-1"
            }),
        )
        .expect("set animation clip");
        assert_eq!(set["receipt"]["new_revision"], 2);
        assert_eq!(set["receipt"]["changed_components"], json!(["character"]));
        assert_eq!(
            set["program"]["character_document"]["animations"]["Walk"]["clip_name"],
            "Walk"
        );
        assert_eq!(set["program"]["character_document"]["revision"], 1);

        let replay = dispatch(
            &state,
            "super_persona_set_character_animation_clip",
            &json!({
                "path": path,
                "expected_revision": 1,
                "clip": serde_json::to_value(&clip).expect("serialize clip"),
                "actor": "clip-test",
                "request_id": "clip-set-1"
            }),
        )
        .expect("replay animation clip");
        assert_eq!(replay["receipt"], set["receipt"]);
        assert_eq!(replay["program"]["revision"], 2);

        let mut unknown_field = serde_json::to_value(&clip).expect("serialize clip");
        unknown_field["bogus"] = json!(true);
        let invalid = dispatch(
            &state,
            "super_persona_set_character_animation_clip",
            &json!({
                "path": path,
                "expected_revision": 2,
                "clip": unknown_field
            }),
        )
        .expect_err("unknown clip field must be rejected");
        assert!(
            invalid.contains("invalid CharacterAnimationClip JSON"),
            "{invalid}"
        );

        let mut invalid_clip = serde_json::to_value(&clip).expect("serialize clip");
        invalid_clip["channels"] = json!(0);
        let invalid_channels = dispatch(
            &state,
            "super_persona_set_character_animation_clip",
            &json!({
                "path": path,
                "expected_revision": 2,
                "clip": invalid_clip
            }),
        )
        .expect_err("zero channels must be rejected");
        assert!(
            invalid_channels.contains("invalid CharacterAnimationClip"),
            "{invalid_channels}"
        );

        let cleared = dispatch(
            &state,
            "super_persona_clear_character_animation_clip",
            &json!({
                "path": path,
                "expected_revision": 2,
                "clip_name": "Walk"
            }),
        )
        .expect("clear animation clip");
        assert_eq!(cleared["receipt"]["new_revision"], 3);
        assert!(cleared["program"]["character_document"]["animations"].is_null());

        let missing = dispatch(
            &state,
            "super_persona_clear_character_animation_clip",
            &json!({
                "path": path,
                "expected_revision": 3,
                "clip_name": "Walk"
            }),
        )
        .expect_err("clearing an unknown clip must fail");
        assert!(missing.contains("is not attached"), "{missing}");
        let after_failures = dispatch(&state, "super_persona_show", &json!({"path": path}))
            .expect("show after failed clip clears");
        assert_eq!(after_failures["program"]["revision"], 3);

        let undo = dispatch(
            &state,
            "super_persona_undo",
            &json!({"path": path, "expected_revision": 3}),
        )
        .expect("undo animation clip clear");
        assert_eq!(undo["receipt"]["new_revision"], 4);
        assert_eq!(
            undo["program"]["character_document"]["animations"]["Walk"]["clip_name"],
            "Walk"
        );

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload project");
        assert_eq!(reloaded.revision(), 4);
        assert_eq!(reloaded.history().len(), 4);
        let reloaded_document = reloaded
            .character_document()
            .expect("reloaded character document");
        assert_eq!(reloaded_document.animation_clips().len(), 1);
        assert!(reloaded_document.animation_clip("Walk").is_some());
    }

    #[test]
    fn identity_sculpt_and_provider_job_submission_commands_roundtrip() {
        let allowed = temp_dir("identity_jobs");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Identity sculpt and provider jobs")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();

        let rest = vec![[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let triangles = vec![[0_u32, 1, 2]];
        let sculpt = SuperPersonaIdentitySculpt {
            rest: rest.clone(),
            triangles: triangles.clone(),
            sculpt_positions: rest.clone(),
            sculpt_triangles: triangles.clone(),
        };
        let sculpt_json = serde_json::to_value(&sculpt).expect("serialize sculpt");
        let mut bad_sculpt = sculpt.clone();
        bad_sculpt.sculpt_triangles = vec![[2_u32, 1, 0]];
        let bad_sculpt_json = serde_json::to_value(&bad_sculpt).expect("serialize bad sculpt");

        let topology = dispatch(
            &state,
            "super_persona_set_identity_sculpt",
            &json!({"path": path, "expected_revision": 0, "sculpt": bad_sculpt_json}),
        )
        .expect_err("mismatched identity sculpt topology must be rejected");
        assert!(topology.to_lowercase().contains("topology"), "{topology}");

        let mut unknown_sculpt = serde_json::to_value(&sculpt).expect("serialize sculpt");
        unknown_sculpt["bogus"] = json!(true);
        let unknown_field = dispatch(
            &state,
            "super_persona_set_identity_sculpt",
            &json!({"path": path, "expected_revision": 0, "sculpt": unknown_sculpt}),
        )
        .expect_err("unknown identity sculpt field must be rejected");
        assert!(
            unknown_field.contains("unknown identity sculpt field 'bogus'"),
            "{unknown_field}"
        );

        let set_sculpt = dispatch(
            &state,
            "super_persona_set_identity_sculpt",
            &json!({
                "path": path,
                "expected_revision": 0,
                "sculpt": sculpt_json,
                "actor": "sculpt-test",
                "request_id": "sculpt-set-1"
            }),
        )
        .expect("set identity sculpt");
        assert_eq!(set_sculpt["receipt"]["new_revision"], 1);
        assert_eq!(
            set_sculpt["receipt"]["changed_components"],
            json!(["identity_sculpt"])
        );
        let sculpt_replay = dispatch(
            &state,
            "super_persona_set_identity_sculpt",
            &json!({
                "path": path,
                "expected_revision": 0,
                "sculpt": serde_json::to_value(&sculpt).expect("serialize sculpt"),
                "actor": "sculpt-test",
                "request_id": "sculpt-set-1"
            }),
        )
        .expect("replay identity sculpt");
        assert_eq!(sculpt_replay["receipt"], set_sculpt["receipt"]);

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload sculpt");
        assert_eq!(reloaded.snapshot().identity_sculpt.as_ref(), Some(&sculpt));

        let undo_sculpt = dispatch(
            &state,
            "super_persona_undo",
            &json!({"path": path, "expected_revision": 1}),
        )
        .expect("undo identity sculpt");
        assert_eq!(undo_sculpt["receipt"]["new_revision"], 2);
        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload after sculpt undo");
        assert!(reloaded.snapshot().identity_sculpt.is_none());

        let exact_request = b"provider exact request bytes".to_vec();
        let digest = super_persona::ControlTake::sha256(&exact_request);
        let request = ProviderRequest {
            provider: Provider::Meshy,
            operation: Operation::Generate,
            project: "harness-provider-job".to_string(),
            payload_digest: digest,
            estimate: CostEstimate {
                units: 1,
                unit_name: "credits".to_string(),
            },
        };
        let mut ledger = ProviderJobLedger::default();
        ledger.draft("job-1", request).expect("draft provider job");
        let exact_request_json = serde_json::to_value(&exact_request).expect("serialize request");

        let unapproved_ledger = serde_json::to_value(&ledger).expect("serialize ledger");
        let not_approved = dispatch(
            &state,
            "super_persona_begin_provider_job_submission",
            &json!({
                "path": path,
                "expected_revision": 2,
                "ledger": unapproved_ledger,
                "job_id": "job-1",
                "exact_request": exact_request_json
            }),
        )
        .expect_err("draft provider job must be rejected");
        assert!(
            not_approved.to_lowercase().contains("not approved"),
            "{not_approved}"
        );

        let review_digest = ledger.get("job-1").expect("draft job").review_digest();
        ledger
            .approve("job-1", &review_digest)
            .expect("approve provider job");
        let approved_ledger = serde_json::to_value(&ledger).expect("serialize ledger");
        let wrong_exact_request =
            serde_json::to_value(b"wrong exact request".to_vec()).expect("serialize request");
        let mismatch = dispatch(
            &state,
            "super_persona_begin_provider_job_submission",
            &json!({
                "path": path,
                "expected_revision": 2,
                "ledger": approved_ledger,
                "job_id": "job-1",
                "exact_request": wrong_exact_request
            }),
        )
        .expect_err("wrong exact request bytes must be rejected");
        assert!(mismatch.to_lowercase().contains("approval"), "{mismatch}");

        let mut unknown_ledger_field = serde_json::to_value(&ledger).expect("serialize ledger");
        unknown_ledger_field["extra"] = json!(true);
        let unknown_ledger = dispatch(
            &state,
            "super_persona_begin_provider_job_submission",
            &json!({
                "path": path,
                "expected_revision": 2,
                "ledger": unknown_ledger_field,
                "job_id": "job-1",
                "exact_request": exact_request_json
            }),
        )
        .expect_err("unknown provider ledger field must be rejected");
        assert!(
            unknown_ledger.contains("unknown provider job ledger field 'extra'"),
            "{unknown_ledger}"
        );

        let submitted = dispatch(
            &state,
            "super_persona_begin_provider_job_submission",
            &json!({
                "path": path,
                "expected_revision": 2,
                "ledger": serde_json::to_value(&ledger).expect("serialize ledger"),
                "job_id": "job-1",
                "exact_request": serde_json::to_value(&exact_request).expect("serialize request"),
                "actor": "job-test",
                "request_id": "job-submit-1"
            }),
        )
        .expect("begin provider job submission");
        assert_eq!(submitted["receipt"]["new_revision"], 3);
        assert_eq!(
            submitted["receipt"]["changed_components"],
            json!(["provider_job_ledger"])
        );
        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload provider job");
        let stored_ledger = reloaded
            .snapshot()
            .provider_job_ledger
            .as_ref()
            .expect("reloaded provider job ledger");
        assert!(matches!(
            stored_ledger.get("job-1").expect("stored job").state(),
            ProviderJobState::Submitting
        ));

        let job_replay = dispatch(
            &state,
            "super_persona_begin_provider_job_submission",
            &json!({
                "path": path,
                "expected_revision": 2,
                "ledger": serde_json::to_value(&ledger).expect("serialize ledger"),
                "job_id": "job-1",
                "exact_request": serde_json::to_value(&exact_request).expect("serialize request"),
                "actor": "job-test",
                "request_id": "job-submit-1"
            }),
        )
        .expect("replay provider job submission");
        assert_eq!(job_replay["receipt"], submitted["receipt"]);
        assert_eq!(job_replay["program"]["revision"], 3);

        let sculpt_again = dispatch(
            &state,
            "super_persona_set_identity_sculpt",
            &json!({
                "path": path,
                "expected_revision": 3,
                "sculpt": serde_json::to_value(&sculpt).expect("serialize sculpt")
            }),
        )
        .expect("set identity sculpt after provider job");
        assert_eq!(sculpt_again["receipt"]["new_revision"], 4);

        let undo_sculpt_again = dispatch(
            &state,
            "super_persona_undo",
            &json!({"path": path, "expected_revision": 4}),
        )
        .expect("undo identity sculpt again");
        assert_eq!(undo_sculpt_again["receipt"]["new_revision"], 5);
        let reloaded = SuperPersonaProgram::open(&project_dir).expect("final reload");
        assert_eq!(reloaded.revision(), 5);
        assert!(reloaded.snapshot().identity_sculpt.is_none());
        let stored_ledger = reloaded
            .snapshot()
            .provider_job_ledger
            .as_ref()
            .expect("provider ledger survives sculpt undo");
        assert!(matches!(
            stored_ledger.get("job-1").expect("stored job").state(),
            ProviderJobState::Submitting
        ));
    }

    #[test]
    fn status_tools_are_strict_read_only_and_report_jobs_and_export_gate() {
        let allowed = temp_dir("status_tools");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Status tools")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let project_file = project_dir.join(super_persona::SUPER_PERSONA_PROJECT_FILE);
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();

        let original = fs::read(&project_file).expect("original project bytes");
        let initial_jobs = dispatch(
            &state,
            "super_persona_provider_job_status",
            &json!({"path": path, "expected_revision": 0}),
        )
        .expect("empty provider job status");
        assert_eq!(initial_jobs["ledger_present"], false);
        assert_eq!(initial_jobs["job_count"], 0);
        assert_eq!(initial_jobs["jobs"], json!([]));
        let initial_gate = dispatch(
            &state,
            "super_persona_export_gate_status",
            &json!({"path": path, "expected_revision": 0, "known_license_ids": []}),
        )
        .expect("export gate status without a document");
        assert_eq!(initial_gate["allowed"], false);
        assert_eq!(initial_gate["publish_ready"], false);
        assert_eq!(initial_gate["document_present"], false);
        assert_eq!(initial_gate["blockers"][0]["code"], "no_character_document");
        assert_eq!(fs::read(&project_file).expect("unchanged bytes"), original);

        let document_path = character_fixture(&allowed);
        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document_path.display().to_string()
            }),
        )
        .expect("attach character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);
        let gate_without_ledger = dispatch(
            &state,
            "super_persona_export_gate_status",
            &json!({"path": path, "expected_revision": 1, "known_license_ids": []}),
        )
        .expect("export gate status without a ledger");
        assert_eq!(gate_without_ledger["allowed"], false);
        assert_eq!(gate_without_ledger["document_present"], true);
        assert_eq!(gate_without_ledger["ledger_present"], false);
        assert_eq!(
            gate_without_ledger["blockers"][0]["code"],
            "no_rights_ledger"
        );

        let mut ledger = RightsLedger::new();
        ledger.insert(RightsRecord::new(
            "asset-a",
            "LicenseRef-Known-A",
            RedistributionClass::Redistributable,
        ));
        ledger.insert(RightsRecord::new(
            "asset-b",
            "LicenseRef-Known-B",
            RedistributionClass::Redistributable,
        ));
        let rights_set = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 1,
                "ledger": serde_json::to_value(&ledger).expect("serialize rights ledger")
            }),
        )
        .expect("set rights ledger");
        assert_eq!(rights_set["receipt"]["new_revision"], 2);
        let after_rights = fs::read(&project_file).expect("project bytes at revision 2");

        let denied = dispatch(
            &state,
            "super_persona_export_gate_status",
            &json!({
                "path": path,
                "expected_revision": 2,
                "known_license_ids": ["LicenseRef-Known-A"]
            }),
        )
        .expect("gate denied by unknown licence");
        assert_eq!(denied["allowed"], false);
        assert_eq!(denied["blockers"].as_array().unwrap().len(), 1);
        assert_eq!(denied["blockers"][0]["code"], "unknown_license");
        assert_eq!(denied["blockers"][0]["asset_id"], "asset-b");
        assert_eq!(denied["blockers"][0]["license_id"], "LicenseRef-Known-B");
        assert_eq!(denied["export_receipt"], Value::Null);
        assert!(
            denied["gate_error"]
                .as_str()
                .unwrap()
                .contains("unknown licence")
        );
        assert_eq!(
            fs::read(&project_file).expect("unchanged after denial"),
            after_rights
        );

        let allowed_gate = dispatch(
            &state,
            "super_persona_export_gate_status",
            &json!({
                "path": path,
                "expected_revision": 2,
                "known_license_ids": ["LicenseRef-Known-A", "LicenseRef-Known-B"]
            }),
        )
        .expect("gate allowed");
        assert_eq!(allowed_gate["allowed"], true);
        assert_eq!(allowed_gate["publish_ready"], true);
        assert_eq!(allowed_gate["blockers"], json!([]));
        assert_eq!(allowed_gate["export_receipt"]["revision"], 2);
        assert_eq!(
            allowed_gate["export_receipt"]["asset_ids"],
            json!(["asset-a", "asset-b"])
        );
        assert_eq!(
            allowed_gate["export_receipt"]["canonical_digest"]
                .as_str()
                .unwrap()
                .len(),
            64
        );
        assert_eq!(
            fs::read(&project_file).expect("unchanged after allow"),
            after_rights
        );

        let invalid_ids = dispatch(
            &state,
            "super_persona_export_gate_status",
            &json!({
                "path": path,
                "expected_revision": 2,
                "known_license_ids": "LicenseRef-Known-A"
            }),
        )
        .expect_err("known_license_ids must be an array");
        assert!(invalid_ids.contains("'known_license_ids' must be an array"));
        let unknown_param = dispatch(
            &state,
            "super_persona_provider_job_status",
            &json!({"path": path, "expected_revision": 2, "extra": true}),
        )
        .expect_err("unknown status parameter must be rejected");
        assert!(unknown_param.contains("unknown parameter 'extra'"));

        let exact_request = b"status tool exact request".to_vec();
        let request = ProviderRequest {
            provider: Provider::Meshy,
            operation: Operation::Generate,
            project: "status-tools-provider".to_string(),
            payload_digest: super_persona::ControlTake::sha256(&exact_request),
            estimate: CostEstimate {
                units: 1,
                unit_name: "credits".to_string(),
            },
        };
        let mut job_ledger = ProviderJobLedger::default();
        job_ledger.draft("job-1", request).expect("draft job");
        let review = job_ledger.get("job-1").expect("job").review_digest();
        job_ledger.approve("job-1", &review).expect("approve job");
        let submitted = dispatch(
            &state,
            "super_persona_begin_provider_job_submission",
            &json!({
                "path": path,
                "expected_revision": 2,
                "ledger": serde_json::to_value(&job_ledger).expect("serialize ledger"),
                "job_id": "job-1",
                "exact_request": serde_json::to_value(&exact_request).expect("serialize request"),
                "request_id": "status-job-1"
            }),
        )
        .expect("begin provider job submission");
        assert_eq!(submitted["receipt"]["new_revision"], 3);
        let after_submit = fs::read(&project_file).expect("project bytes at revision 3");

        let jobs = dispatch(
            &state,
            "super_persona_provider_job_status",
            &json!({"path": path, "expected_revision": 3}),
        )
        .expect("provider job status");
        assert_eq!(jobs["success"], true);
        assert_eq!(jobs["ledger_present"], true);
        assert_eq!(jobs["job_count"], 1);
        assert_eq!(jobs["jobs"][0]["job_id"], "job-1");
        assert_eq!(jobs["jobs"][0]["state_name"], "submitting");
        assert_eq!(jobs["jobs"][0]["state"]["state"], "submitting");
        assert_eq!(jobs["jobs"][0]["request"]["provider"], "meshy");
        assert_eq!(
            jobs["jobs"][0]["request"]["payload_digest"],
            super_persona::ControlTake::sha256(&exact_request)
        );
        assert!(jobs["jobs"][0]["review_digest"].as_str().is_some());
        assert_eq!(
            fs::read(&project_file).expect("unchanged by job status"),
            after_submit
        );

        let one_job = dispatch(
            &state,
            "super_persona_provider_job_status",
            &json!({"path": path, "expected_revision": 3, "job_id": "job-1"}),
        )
        .expect("single provider job status");
        assert_eq!(one_job["job_count"], 1);
        assert_eq!(one_job["requested_job_id"], "job-1");
        let missing_job = dispatch(
            &state,
            "super_persona_provider_job_status",
            &json!({"path": path, "expected_revision": 3, "job_id": "missing"}),
        )
        .expect_err("missing job id must be reported");
        assert!(missing_job.contains("provider job 'missing' not found"));
        let stale = dispatch(
            &state,
            "super_persona_provider_job_status",
            &json!({"path": path, "expected_revision": 2}),
        )
        .expect_err("stale status read must fail");
        assert!(stale.contains("stale revision: expected 2, actual 3"));
        let stale_gate = dispatch(
            &state,
            "super_persona_export_gate_status",
            &json!({
                "path": path,
                "expected_revision": 2,
                "known_license_ids": ["LicenseRef-Known-A", "LicenseRef-Known-B"]
            }),
        )
        .expect_err("stale export gate status read must fail");
        assert!(stale_gate.contains("stale revision: expected 2, actual 3"));
        assert_eq!(
            fs::read(&project_file).expect("all status reads unchanged"),
            after_submit
        );
    }

    #[test]
    fn selection_state_is_strict_revision_checked_and_persistent() {
        let allowed = temp_dir("selection_state");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Selection state")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let project_file = project_dir.join(super_persona::SUPER_PERSONA_PROJECT_FILE);
        let selection_file = allowed.join("session/selection-state.json");
        let mut state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        state
            .set_selection_state_file(&selection_file)
            .expect("selection state file");
        let path = project_dir.display().to_string();
        let document_path = character_fixture(&allowed);
        let document = CharacterDocument::open(&document_path).expect("open document");
        let source_sha = document.source().sha256.clone();
        let document_revision = document.revision();

        let none =
            dispatch(&state, "super_persona_get_selection", &json!({})).expect("empty selection");
        assert_eq!(none["selected"], false);
        assert_eq!(none["selection"], Value::Null);
        let unexpected = dispatch(
            &state,
            "super_persona_get_selection",
            &json!({"path": path}),
        )
        .expect_err("get_selection takes no params");
        assert!(unexpected.contains("unknown parameter 'path'"));

        let no_document = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"path": path, "expected_revision": 0}),
        )
        .expect_err("selection needs an attached document");
        assert!(no_document.contains("no character document is attached"));

        let before_attach = fs::read(&project_file).expect("project bytes before attach");
        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document_path.display().to_string()
            }),
        )
        .expect("attach character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);
        let after_attach = fs::read(&project_file).expect("project bytes after attach");
        assert_ne!(before_attach, after_attach);

        let stale_select = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"path": path, "expected_revision": 0}),
        )
        .expect_err("stale selection must fail");
        assert!(stale_select.contains("stale revision: expected 0, actual 1"));
        assert_eq!(
            dispatch(&state, "super_persona_get_selection", &json!({})).unwrap()["selected"],
            false
        );

        let selected = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"path": path, "expected_revision": 1}),
        )
        .expect("select character");
        assert_eq!(selected["persisted"], true);
        assert_eq!(selected["selection"]["project_revision"], 1);
        assert_eq!(
            selected["selection"]["character_document_revision"],
            document_revision
        );
        assert_eq!(selected["selection"]["character_source_sha256"], source_sha);
        assert_eq!(
            selected["selection"]["character_source_relative_path"],
            "Assets/Hero GLB.glb"
        );
        assert!(
            selected["selection"]["project_id"]
                .as_str()
                .unwrap()
                .starts_with("sp_")
        );
        assert_eq!(selected["selection"]["title"], "Selection state");
        assert_eq!(
            selected["selection"]["project_path"],
            fs::canonicalize(&project_file)
                .unwrap()
                .display()
                .to_string()
        );
        assert_eq!(fs::read(&project_file).unwrap(), after_attach);
        assert!(selection_file.is_file());

        let read_back =
            dispatch(&state, "super_persona_get_selection", &json!({})).expect("read selection");
        assert_eq!(read_back["selected"], true);
        assert_eq!(read_back["selection"], selected["selection"]);

        let mut reopened = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        reopened
            .set_selection_state_file(&selection_file)
            .expect("selection state file");
        let persisted = dispatch(&reopened, "super_persona_get_selection", &json!({}))
            .expect("load persisted selection");
        assert_eq!(persisted["selection"], selected["selection"]);

        let retitled = dispatch(
            &state,
            "super_persona_set_title",
            &json!({"path": path, "expected_revision": 1, "title": "Selection state revised"}),
        )
        .expect("retitle project");
        assert_eq!(retitled["receipt"]["new_revision"], 2);
        let still_selected = dispatch(&state, "super_persona_get_selection", &json!({}))
            .expect("old selection snapshot");
        assert_eq!(still_selected["selection"]["project_revision"], 1);
        let stale_again = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"path": path, "expected_revision": 1}),
        )
        .expect_err("selection after a revision change must stale-conflict");
        assert!(stale_again.contains("stale revision: expected 1, actual 2"));
        let selected_again = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"path": path, "expected_revision": 2}),
        )
        .expect("reselect at current revision");
        assert_eq!(selected_again["selection"]["project_revision"], 2);
        assert_eq!(
            selected_again["selection"]["title"],
            "Selection state revised"
        );

        let cleared =
            dispatch(&state, "super_persona_clear_selection", &json!({})).expect("clear selection");
        assert_eq!(cleared["cleared"], true);
        assert_eq!(cleared["selection"], Value::Null);
        assert_eq!(
            dispatch(&state, "super_persona_get_selection", &json!({})).unwrap()["selected"],
            false
        );
        let after_clear = dispatch(&reopened, "super_persona_get_selection", &json!({}))
            .expect("reload cleared selection");
        assert_eq!(after_clear["selected"], false);
        let cleared_again = dispatch(&reopened, "super_persona_clear_selection", &json!({}))
            .expect("clear missing selection is idempotent");
        assert_eq!(cleared_again["cleared"], false);

        fs::write(&selection_file, br#"{"project_path":"x"}"#)
            .expect("write malformed persisted selection");
        let malformed = dispatch(&reopened, "super_persona_get_selection", &json!({}))
            .expect_err("malformed persisted selection must be rejected strictly");
        assert!(malformed.contains("invalid selection state"), "{malformed}");
    }

    #[test]
    fn character_face_pose_and_rights_ledger_commands_roundtrip() {
        let allowed = temp_dir("face_rights");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Face pose and rights")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let document_path = character_fixture(&allowed);
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let path = project_dir.display().to_string();
        let document = document_path.display().to_string();

        let mut rights_ledger = RightsLedger::new();
        rights_ledger.insert(RightsRecord::new(
            "assets/hero.glb",
            "LicenseRef-Foreplay-Original",
            RedistributionClass::Redistributable,
        ));
        let ledger_json = serde_json::to_value(&rights_ledger).expect("serialize rights ledger");

        let no_document_pose = dispatch(
            &state,
            "super_persona_set_character_face_pose",
            &json!({"path": path, "expected_revision": 0, "pose": "smile"}),
        )
        .expect_err("face pose needs an attached character document");
        assert!(
            no_document_pose.contains("no character document is attached"),
            "{no_document_pose}"
        );
        let no_document_ledger = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({"path": path, "expected_revision": 0, "ledger": ledger_json}),
        )
        .expect_err("rights ledger needs an attached character document");
        assert!(
            no_document_ledger.contains("no character document is attached"),
            "{no_document_ledger}"
        );

        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document
            }),
        )
        .expect("attach character document");
        assert_eq!(attached["receipt"]["new_revision"], 1);

        let pose = dispatch(
            &state,
            "super_persona_set_character_face_pose",
            &json!({
                "path": path,
                "expected_revision": 1,
                "pose": "smile",
                "actor": "pose-test",
                "request_id": "pose-set-1"
            }),
        )
        .expect("set face pose");
        assert_eq!(pose["receipt"]["new_revision"], 2);
        assert_eq!(pose["receipt"]["changed_components"], json!(["character"]));
        assert_eq!(pose["program"]["character_document"]["face_pose"], "smile");
        assert_eq!(pose["program"]["character_document"]["revision"], 1);
        assert!(pose["program"]["character_document"]["rights_ledger"].is_null());

        let replay = dispatch(
            &state,
            "super_persona_set_character_face_pose",
            &json!({
                "path": path,
                "expected_revision": 1,
                "pose": "smile",
                "actor": "pose-test",
                "request_id": "pose-set-1"
            }),
        )
        .expect("replay face pose");
        assert_eq!(replay["receipt"], pose["receipt"]);
        assert_eq!(replay["program"]["revision"], 2);

        let invalid_pose = dispatch(
            &state,
            "super_persona_set_character_face_pose",
            &json!({"path": path, "expected_revision": 2, "pose": "wink"}),
        )
        .expect_err("unknown face pose must be rejected");
        assert!(
            invalid_pose.contains("invalid character face pose"),
            "{invalid_pose}"
        );

        let cleared_pose = dispatch(
            &state,
            "super_persona_clear_character_face_pose",
            &json!({"path": path, "expected_revision": 2}),
        )
        .expect("clear face pose");
        assert_eq!(cleared_pose["receipt"]["new_revision"], 3);
        assert!(cleared_pose["program"]["character_document"]["face_pose"].is_null());
        assert_eq!(cleared_pose["program"]["character_document"]["revision"], 2);

        let rights = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 3,
                "ledger": ledger_json,
                "actor": "rights-test",
                "request_id": "rights-set-1"
            }),
        )
        .expect("set rights ledger");
        assert_eq!(rights["receipt"]["new_revision"], 4);
        assert_eq!(
            rights["receipt"]["changed_components"],
            json!(["character"])
        );
        assert_eq!(
            rights["program"]["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]
                ["asset_id"],
            "assets/hero.glb"
        );
        assert_eq!(
            rights["program"]["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]
                ["redistribution"],
            "redistributable"
        );
        assert_eq!(rights["program"]["character_document"]["revision"], 3);

        let rights_replay = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 3,
                "ledger": serde_json::to_value(&rights_ledger).expect("serialize ledger"),
                "actor": "rights-test",
                "request_id": "rights-set-1"
            }),
        )
        .expect("replay rights ledger");
        assert_eq!(rights_replay["receipt"], rights["receipt"]);
        assert_eq!(rights_replay["program"]["revision"], 4);

        // Strict parser: reject unknown top-level and record fields, key/record
        // mismatches, malformed asset ids and unknown redistribution classes.
        let unknown_top = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 4,
                "ledger": {"entries": {}, "extra": true}
            }),
        )
        .expect_err("unknown ledger field must be rejected");
        assert!(
            unknown_top.contains("unknown rights ledger field 'extra'"),
            "{unknown_top}"
        );

        let unknown_record_field = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 4,
                "ledger": {
                    "entries": {
                        "assets/hero.glb": {
                            "asset_id": "assets/hero.glb",
                            "license_id": "LicenseRef-Foreplay-Original",
                            "extra": 1
                        }
                    }
                }
            }),
        )
        .expect_err("unknown rights record field must be rejected");
        assert!(
            unknown_record_field.contains("unknown rights ledger record field 'extra'"),
            "{unknown_record_field}"
        );

        let key_mismatch = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 4,
                "ledger": {
                    "entries": {
                        "assets/other.glb": {"asset_id": "assets/hero.glb"}
                    }
                }
            }),
        )
        .expect_err("key mismatch must be rejected");
        assert!(
            key_mismatch.contains("does not match record asset_id"),
            "{key_mismatch}"
        );

        let bad_asset_id = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 4,
                "ledger": {"entries": {"   ": {"asset_id": "   "}}}
            }),
        )
        .expect_err("invalid asset id must be rejected");
        assert!(
            bad_asset_id.contains("rights ledger asset id"),
            "{bad_asset_id}"
        );

        let bad_class = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "path": path,
                "expected_revision": 4,
                "ledger": {
                    "entries": {
                        "assets/hero.glb": {
                            "asset_id": "assets/hero.glb",
                            "redistribution": "not-a-class"
                        }
                    }
                }
            }),
        )
        .expect_err("unknown redistribution class must be rejected");
        assert!(
            bad_class.contains("invalid rights ledger JSON"),
            "{bad_class}"
        );

        let after_failures = dispatch(&state, "super_persona_show", &json!({"path": path}))
            .expect("show after invalid ledgers");
        assert_eq!(after_failures["program"]["revision"], 4);
        assert_eq!(
            after_failures["program"]["character_document"]["rights_ledger"]["entries"]
                .as_object()
                .expect("rights entries")
                .len(),
            1
        );

        let cleared_rights = dispatch(
            &state,
            "super_persona_clear_character_rights_ledger",
            &json!({"path": path, "expected_revision": 4}),
        )
        .expect("clear rights ledger");
        assert_eq!(cleared_rights["receipt"]["new_revision"], 5);
        assert!(cleared_rights["program"]["character_document"]["rights_ledger"].is_null());

        let undo = dispatch(
            &state,
            "super_persona_undo",
            &json!({"path": path, "expected_revision": 5}),
        )
        .expect("undo rights clear");
        assert_eq!(undo["receipt"]["new_revision"], 6);
        assert_eq!(
            undo["program"]["character_document"]["rights_ledger"]["entries"]["assets/hero.glb"]["asset_id"],
            "assets/hero.glb"
        );
        assert!(undo["program"]["character_document"]["face_pose"].is_null());

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload project");
        assert_eq!(reloaded.revision(), 6);
        assert_eq!(reloaded.history().len(), 6);
        let document = reloaded
            .character_document()
            .expect("reloaded character document");
        assert!(document.face_pose().is_none());
        assert_eq!(
            document
                .rights_ledger()
                .expect("reloaded rights ledger")
                .len(),
            1
        );
    }

    #[test]
    fn replace_look_roundtrips_a_typed_look_when_reference_fixture_is_present() {
        let look_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-look.json");
        let Ok(look_text) = fs::read_to_string(&look_path) else {
            eprintln!(
                "skipping ReplaceLook harness test: {} is absent",
                look_path.display()
            );
            return;
        };
        let mut look: Value = serde_json::from_str(&look_text).expect("parse look fixture");
        let original_name = look["asset"]["name"].as_str().unwrap_or("look").to_string();
        look["asset"]["name"] = Value::String(format!("{original_name}_harness"));

        let allowed = temp_dir("look");
        let project_dir = allowed.join("look_project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Look project")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let state = SuperPersonaMcp::with_allowed_roots(vec![allowed]);
        let path = project_dir.display().to_string();

        let replaced = dispatch(
            &state,
            "super_persona_replace_look",
            &json!({
                "path": path,
                "expected_revision": 0,
                "look": look,
                "actor": "look-test"
            }),
        )
        .expect("replace look");
        assert_eq!(replaced["receipt"]["new_revision"], 1);
        assert_eq!(replaced["receipt"]["changed_components"], json!(["look"]));
        assert_eq!(
            replaced["program"]["look"]["schema"],
            "foreplay.mhpkg-look/1"
        );

        let invalid = dispatch(
            &state,
            "super_persona_replace_look",
            &json!({"path": path, "expected_revision": 1, "look": {}}),
        )
        .expect_err("empty look must fail typed deserialization");
        assert!(invalid.contains("invalid look specification"), "{invalid}");

        let reloaded = SuperPersonaProgram::open(&project_dir).expect("reload look project");
        assert_eq!(reloaded.revision(), 1);
        assert!(reloaded.look().is_some());
    }

    #[test]
    fn schema_exposes_every_dispatched_method() {
        let names: Vec<String> = schemas()
            .iter()
            .filter_map(|schema| schema["name"].as_str().map(str::to_owned))
            .collect();
        assert_eq!(names.len(), METHODS.len());
        for method in METHODS {
            assert!(names.contains(&method.to_string()), "missing {method}");
            assert!(is_method(method));
            assert!(is_method(&format!("foreplay/{method}")));
        }
        for schema in schemas() {
            assert_eq!(schema["inputSchema"]["type"], "object", "{schema}");
            if schema["inputSchema"]["properties"].get("path").is_some() {
                assert!(
                    !schema["inputSchema"]["required"]
                        .as_array()
                        .is_some_and(|required| required.iter().any(|item| item == "path")),
                    "path must be optional in {}",
                    schema["name"]
                );
            }
        }
        assert!(!is_method("persona_command"));
    }
    #[test]
    fn selection_default_target_and_export_revision_package_roundtrip() {
        let allowed = temp_dir("default_target_export");
        let project_dir = allowed.join("project");
        fs::create_dir_all(&project_dir).expect("project dir");
        SuperPersonaProgram::new_project("Default target export")
            .expect("new project")
            .save(&project_dir)
            .expect("save project");
        let project_file = project_dir.join(super_persona::SUPER_PERSONA_PROJECT_FILE);
        let document_path = character_fixture(&allowed);
        let selection_file = allowed.join("session/selection.json");
        let mut state = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        state
            .set_selection_state_file(&selection_file)
            .expect("selection state file");
        let path = project_dir.display().to_string();
        let document_text = document_path.display().to_string();

        let attached = dispatch(
            &state,
            "super_persona_attach_character_document",
            &json!({
                "path": path,
                "expected_revision": 0,
                "character_document_path": document_text
            }),
        )
        .expect("attach document");
        assert_eq!(attached["receipt"]["new_revision"], 1);
        let selected = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"path": path, "expected_revision": 1}),
        )
        .expect("select character");
        assert_eq!(
            selected["selection"]["character_document_path"],
            fs::canonicalize(&document_path)
                .unwrap()
                .display()
                .to_string()
        );

        let shown = dispatch(&state, "super_persona_show", &json!({}))
            .expect("show selected default target");
        assert_eq!(shown["program"]["revision"], 1);
        assert_eq!(
            shown["path"],
            fs::canonicalize(&project_file)
                .unwrap()
                .display()
                .to_string()
        );
        let no_path_selected = dispatch(&state, "super_persona_set_title", &json!({}))
            .expect_err("expected_revision is still required");
        assert!(
            no_path_selected.contains("missing 'expected_revision'"),
            "{no_path_selected}"
        );
        let retitled = dispatch(
            &state,
            "super_persona_set_title",
            &json!({"expected_revision": 1, "title": "Selected default path title"}),
        )
        .expect("mutate through selected default target");
        assert_eq!(retitled["receipt"]["new_revision"], 2);
        assert_eq!(retitled["program"]["title"], "Selected default path title");

        let stale_default = dispatch(
            &state,
            "super_persona_set_title",
            &json!({"expected_revision": 1, "title": "Stale via selection"}),
        )
        .expect_err("stale revision via selection must fail");
        assert!(
            stale_default.contains("stale revision: expected 1, actual 2"),
            "{stale_default}"
        );
        let current_show =
            dispatch(&state, "super_persona_show", &json!({})).expect("show after stale failure");
        assert_eq!(current_show["program"]["revision"], 2);
        assert_eq!(
            current_show["program"]["title"],
            "Selected default path title"
        );

        let reselected = dispatch(
            &state,
            "super_persona_select_character",
            &json!({"expected_revision": 2}),
        )
        .expect("reselect default target without path");
        assert_eq!(reselected["selection"]["project_revision"], 2);
        assert!(reselected["selection"]["character_document_path"].is_string());

        let mut rights = RightsLedger::new();
        rights.insert(RightsRecord::new(
            "assets/hero.glb",
            "MPL-2.0",
            RedistributionClass::Redistributable,
        ));
        let rights_set = dispatch(
            &state,
            "super_persona_set_character_rights_ledger",
            &json!({
                "expected_revision": 2,
                "ledger": serde_json::to_value(&rights).expect("serialize rights")
            }),
        )
        .expect("set rights through selection");
        assert_eq!(rights_set["receipt"]["new_revision"], 3);
        let no_path_status = dispatch(
            &state,
            "super_persona_provider_job_status",
            &json!({"expected_revision": 3}),
        )
        .expect("provider status through selection");
        assert_eq!(no_path_status["revision"], 3);
        let gate_status = dispatch(
            &state,
            "super_persona_export_gate_status",
            &json!({"expected_revision": 3, "known_license_ids": ["MPL-2.0"]}),
        )
        .expect("gate status through selection");
        assert_eq!(gate_status["allowed"], true);

        let package_bytes_before = fs::read(&project_file).expect("project bytes before export");
        let export_destination = fs::canonicalize(&allowed)
            .expect("canonical allowed root")
            .join("exported package");
        let exported = dispatch(
            &state,
            "super_persona_export_revision_package",
            &json!({
                "expected_revision": 3,
                "known_license_ids": ["MPL-2.0"],
                "destination": export_destination.display().to_string()
            }),
        )
        .expect("export package through selected default target");
        assert_eq!(exported["success"], true);
        assert_eq!(exported["path"], export_destination.display().to_string());
        assert_eq!(
            exported["manifest_path"],
            export_destination
                .join(super_persona::SUPER_PERSONA_EXPORT_MANIFEST_FILE)
                .display()
                .to_string()
        );
        assert_eq!(
            exported["manifest"]["schema"],
            super_persona::SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA
        );
        assert_eq!(exported["manifest"]["revision"], 3);
        assert_eq!(
            exported["manifest"]["project_id"],
            exported["manifest"]["project_id"]
        );
        assert_eq!(exported["revision"], 3);
        assert_eq!(exported["cleared_asset_ids"], json!(["assets/hero.glb"]));
        assert!(exported["file_count"].as_u64().unwrap() >= 3);
        for digest in [
            "canonical_digest",
            "editable_digest",
            "provenance_digest",
            "project_sha256",
            "character_document_sha256",
            "reference_byte_ledger_sha256",
        ] {
            assert_eq!(
                exported["digests"][digest].as_str().unwrap().len(),
                64,
                "digest {digest}"
            );
        }
        assert!(
            export_destination
                .join("super-persona.export.json")
                .is_file()
        );
        assert_eq!(
            fs::read(&project_file).expect("project bytes after export"),
            package_bytes_before
        );
        let loaded = super_persona::load_revision_package(&export_destination)
            .expect("exported package loads self-contained");
        assert_eq!(loaded.manifest.revision, 3);
        assert_eq!(
            loaded.manifest.project_id,
            exported["manifest"]["project_id"].as_str().unwrap()
        );

        let before_stale_export =
            fs::read(&project_file).expect("project bytes before stale export");
        let stale_export = dispatch(
            &state,
            "super_persona_export_revision_package",
            &json!({
                "expected_revision": 2,
                "known_license_ids": ["MPL-2.0"],
                "destination": allowed.join("stale-export").display().to_string()
            }),
        )
        .expect_err("stale export must fail before staging");
        assert!(stale_export.contains("stale revision: expected 2, actual 3"));
        assert!(!allowed.join("stale-export").exists());
        let duplicate_export = dispatch(
            &state,
            "super_persona_export_revision_package",
            &json!({
                "expected_revision": 3,
                "known_license_ids": ["MPL-2.0"],
                "destination": export_destination.display().to_string()
            }),
        )
        .expect_err("existing export destination must fail");
        assert!(
            duplicate_export.contains("already exists"),
            "{duplicate_export}"
        );
        let outside_destination = allowed
            .parent()
            .expect("allowed root parent")
            .join(format!("foreplay-outside-export-{}", std::process::id()));
        let outside_export = dispatch(
            &state,
            "super_persona_export_revision_package",
            &json!({
                "expected_revision": 3,
                "known_license_ids": ["MPL-2.0"],
                "destination": outside_destination.display().to_string()
            }),
        )
        .expect_err("outside-root export destination must fail");
        assert!(
            outside_export.contains("outside the allowed Super Persona roots"),
            "{outside_export}"
        );
        assert_eq!(
            fs::read(&project_file).expect("project bytes after refused exports"),
            before_stale_export
        );
        let wrong_license = dispatch(
            &state,
            "super_persona_export_revision_package",
            &json!({
                "expected_revision": 3,
                "known_license_ids": ["Other-License"],
                "destination": allowed.join("wrong-license-export").display().to_string()
            }),
        )
        .expect_err("rights gate must refuse unknown licence");
        assert!(
            wrong_license.to_lowercase().contains("rights"),
            "{wrong_license}"
        );
        assert!(!allowed.join("wrong-license-export").exists());

        let fresh = SuperPersonaMcp::with_allowed_roots(vec![allowed.clone()]);
        let no_document_path = dispatch(
            &fresh,
            "super_persona_export_revision_package",
            &json!({
                "path": path,
                "expected_revision": 3,
                "known_license_ids": ["MPL-2.0"],
                "destination": allowed.join("no-document-path-export").display().to_string()
            }),
        )
        .expect_err("a fresh state without selection needs character_document_path");
        assert!(
            no_document_path.contains("no character_document_path was supplied"),
            "{no_document_path}"
        );
        let explicit_export_destination = allowed.join("explicit-export");
        let explicit = dispatch(
            &fresh,
            "super_persona_export_revision_package",
            &json!({
                "path": path,
                "expected_revision": 3,
                "known_license_ids": ["MPL-2.0"],
                "destination": explicit_export_destination.display().to_string(),
                "character_document_path": document_text
            }),
        )
        .expect("explicit document-folder context enables export");
        assert_eq!(explicit["manifest"]["revision"], 3);
        let _ = std::fs::remove_file(&selection_file);
    }
}
