#![forbid(unsafe_code)]
//! Typed recipe interface for `.fhda` assets (`FhdaInterface`).
//!
//! `.fhda` is Foreplay's own recipe format. Version 1 of [`crate::sop_dag::FhdaAsset`]
//! already validates parameter *bindings* (a promoted key writes one field of
//! one SOP node). This module adds the authored *interface* that turns a
//! recipe into a reusable tool:
//!
//! * typed input/output ports with geometry expectations (domain, element
//!   counts, required attributes) checked before a cook;
//! * [`ParamSpec`]: type, label, unit, hard range (rejects) and soft range
//!   (slider hint), enum menus, defaults, help, folders, `visible_when` /
//!   `enabled_when` conditions, and float/colour ramps;
//! * named presets (partial value sets validated like user input);
//! * an interface version with explicit migration steps (rename, retype,
//!   remove, default change) so recipes saved against an older interface
//!   still load with the same behaviour;
//! * one schema, three generated products: path-addressed validation
//!   diagnostics, a plain-data UI description ([`UiForm`]) an editor renders
//!   without bespoke code, and Markdown docs.
//!
//! Design notes (what we do differently from node-graph DCC assets): the
//! conditions are structured data, not a string mini-language, so they are
//! validated against the schema at load time; the resolved value set has a
//! deterministic digest ([`ResolvedParams::digest`]) so the editor UI and the
//! harness can prove they cook the same thing; and the interface is plain
//! serde data that round-trips bit-exactly through JSON.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::geo_detail::{AttrDomain, AttrType, GeoDetail};
use crate::sop_dag::{CookReport, FhdaAsset, FhdaParamType, FhdaParamValue, SopCache, SopError};

/// Version of the `FhdaInterface` serialization schema itself (not the
/// author-controlled [`FhdaInterface::interface_version`]).
pub const FHDA_INTERFACE_SCHEMA_VERSION: u32 = 1;

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

// ---------------------------------------------------------------------------
// Ports
// ---------------------------------------------------------------------------

/// Broad geometry family a port accepts or produces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryKind {
    /// No constraint on the geometry family.
    #[default]
    Any,
    /// Polygon mesh: at least one primitive is expected.
    Mesh,
    /// Point cloud: points, primitives optional.
    Points,
    /// Sparse SDF / VDB volume attachment expected.
    Volume,
}

/// One attribute a port requires on its geometry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttrRequirement {
    pub name: String,
    pub domain: AttrDomain,
    /// `None` accepts any attribute type.
    #[serde(default)]
    pub ty: Option<AttrType>,
}

/// What a port expects from (input) or promises about (output) its geometry.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeometryExpectation {
    pub kind: GeometryKind,
    pub min_points: usize,
    pub min_prims: usize,
    pub required_attrs: Vec<AttrRequirement>,
}

/// A typed input or output port.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortSpec {
    pub name: String,
    pub label: String,
    #[serde(default)]
    pub help: String,
    /// Inputs only: a cook without this input is rejected.
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub expects: GeometryExpectation,
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/// Physical unit shown next to a value and recorded in generated docs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamUnit {
    #[default]
    None,
    Metres,
    Degrees,
    Radians,
    Seconds,
    Kilograms,
    Percent,
    PxPerMetre,
    Custom(String),
}

impl ParamUnit {
    /// Short suffix for UI and docs (`""` for unitless).
    pub fn suffix(&self) -> &str {
        match self {
            Self::None => "",
            Self::Metres => "m",
            Self::Degrees => "deg",
            Self::Radians => "rad",
            Self::Seconds => "s",
            Self::Kilograms => "kg",
            Self::Percent => "%",
            Self::PxPerMetre => "px/m",
            Self::Custom(s) => s,
        }
    }
}

/// Closed numeric interval `[min, max]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumRange {
    pub min: f64,
    pub max: f64,
}

impl NumRange {
    pub const fn new(min: f64, max: f64) -> Self {
        Self { min, max }
    }
    fn is_valid(&self) -> bool {
        self.min.is_finite() && self.max.is_finite() && self.min <= self.max
    }
    fn contains(&self, v: f64) -> bool {
        v >= self.min && v <= self.max
    }
}

/// One entry of an enum menu: a stable token stored in recipes plus a label.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MenuItem {
    pub token: String,
    pub label: String,
    #[serde(default)]
    pub help: String,
}

/// Ramp channel type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RampKind {
    Float,
    Color,
}

/// Interpolation from one ramp key to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RampInterp {
    Constant,
    #[default]
    Linear,
    Smooth,
}

/// One ramp key. `value` has one entry for float ramps and three (RGB) for
/// colour ramps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RampKey {
    pub pos: f64,
    pub value: Vec<f64>,
    #[serde(default)]
    pub interp: RampInterp,
}

/// Parameter type plus type-specific metadata.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKind {
    Float {
        #[serde(default)]
        unit: ParamUnit,
        /// Values outside are rejected before cooking.
        #[serde(default)]
        hard: Option<NumRange>,
        /// Slider range only; values outside are accepted.
        #[serde(default)]
        soft: Option<NumRange>,
        #[serde(default)]
        step: f64,
    },
    Int {
        #[serde(default)]
        unit: ParamUnit,
        #[serde(default)]
        hard: Option<NumRange>,
        #[serde(default)]
        soft: Option<NumRange>,
    },
    Bool,
    String {
        #[serde(default)]
        multiline: bool,
    },
    Vec3 {
        #[serde(default)]
        unit: ParamUnit,
        /// Applied to each component.
        #[serde(default)]
        hard: Option<NumRange>,
    },
    /// Linear RGB in `[0, 1]`.
    Color,
    Enum {
        items: Vec<MenuItem>,
    },
    Ramp {
        ramp: RampKind,
    },
}

/// Discriminant of [`ParamKind`] (used by migrations and diagnostics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamKindTag {
    Float,
    Int,
    Bool,
    String,
    Vec3,
    Color,
    Enum,
    Ramp,
}

impl ParamKind {
    pub fn tag(&self) -> ParamKindTag {
        match self {
            Self::Float { .. } => ParamKindTag::Float,
            Self::Int { .. } => ParamKindTag::Int,
            Self::Bool => ParamKindTag::Bool,
            Self::String { .. } => ParamKindTag::String,
            Self::Vec3 { .. } => ParamKindTag::Vec3,
            Self::Color => ParamKindTag::Color,
            Self::Enum { .. } => ParamKindTag::Enum,
            Self::Ramp { .. } => ParamKindTag::Ramp,
        }
    }
}

/// A concrete parameter value. Externally tagged so JSON stays unambiguous.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ParamValue {
    Float(f64),
    Int(i64),
    Bool(bool),
    String(String),
    Vec3([f64; 3]),
    Color([f64; 3]),
    /// Menu token.
    Enum(String),
    Ramp(Vec<RampKey>),
}

impl ParamValue {
    pub fn tag(&self) -> ParamKindTag {
        match self {
            Self::Float(_) => ParamKindTag::Float,
            Self::Int(_) => ParamKindTag::Int,
            Self::Bool(_) => ParamKindTag::Bool,
            Self::String(_) => ParamKindTag::String,
            Self::Vec3(_) => ParamKindTag::Vec3,
            Self::Color(_) => ParamKindTag::Color,
            Self::Enum(_) => ParamKindTag::Enum,
            Self::Ramp(_) => ParamKindTag::Ramp,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            Self::Bool(b) => Some(f64::from(u8::from(*b))),
            _ => None,
        }
    }
}

/// Structured condition over other parameters' resolved values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Condition {
    Eq {
        param: String,
        value: ParamValue,
    },
    Ne {
        param: String,
        value: ParamValue,
    },
    /// Numeric `>` (float, int or bool as 0/1).
    Gt {
        param: String,
        value: f64,
    },
    /// Numeric `<`.
    Lt {
        param: String,
        value: f64,
    },
    All(Vec<Condition>),
    Any(Vec<Condition>),
    Not(Box<Condition>),
}

impl Condition {
    fn referenced_params<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Self::Eq { param, .. }
            | Self::Ne { param, .. }
            | Self::Gt { param, .. }
            | Self::Lt { param, .. } => out.push(param),
            Self::All(list) | Self::Any(list) => {
                for c in list {
                    c.referenced_params(out);
                }
            }
            Self::Not(c) => c.referenced_params(out),
        }
    }

    /// Evaluates against resolved values. Unknown params evaluate as false
    /// (the interface validator rejects such conditions up front).
    pub fn eval(&self, values: &BTreeMap<String, ParamValue>) -> bool {
        match self {
            Self::Eq { param, value } => values.get(param) == Some(value),
            Self::Ne { param, value } => values.get(param).is_some_and(|v| v != value),
            Self::Gt { param, value } => values
                .get(param)
                .and_then(ParamValue::as_f64)
                .is_some_and(|v| v > *value),
            Self::Lt { param, value } => values
                .get(param)
                .and_then(ParamValue::as_f64)
                .is_some_and(|v| v < *value),
            Self::All(list) => list.iter().all(|c| c.eval(values)),
            Self::Any(list) => list.iter().any(|c| c.eval(values)),
            Self::Not(c) => !c.eval(values),
        }
    }

    fn describe(&self) -> String {
        match self {
            Self::Eq { param, value } => format!("`{param}` = {}", value_text(value)),
            Self::Ne { param, value } => format!("`{param}` != {}", value_text(value)),
            Self::Gt { param, value } => format!("`{param}` > {value}"),
            Self::Lt { param, value } => format!("`{param}` < {value}"),
            Self::All(list) => list
                .iter()
                .map(Condition::describe)
                .collect::<Vec<_>>()
                .join(" and "),
            Self::Any(list) => format!(
                "({})",
                list.iter()
                    .map(Condition::describe)
                    .collect::<Vec<_>>()
                    .join(" or ")
            ),
            Self::Not(c) => format!("not ({})", c.describe()),
        }
    }
}

/// A folder (UI group). Parameters reference it by `id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderSpec {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub collapsed: bool,
}

/// One promoted parameter of a recipe interface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamSpec {
    pub key: String,
    pub label: String,
    pub kind: ParamKind,
    pub default: ParamValue,
    #[serde(default)]
    pub help: String,
    /// Folder id; `None` = top level.
    #[serde(default)]
    pub folder: Option<String>,
    #[serde(default)]
    pub visible_when: Option<Condition>,
    #[serde(default)]
    pub enabled_when: Option<Condition>,
    /// Key of the [`FhdaAsset`] parameter binding this value drives. `None`
    /// means the value is interface-only (e.g. a mode switch read by
    /// conditions or by wrangle channels).
    #[serde(default)]
    pub binds: Option<String>,
}

/// A named partial value set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    pub label: String,
    #[serde(default)]
    pub values: BTreeMap<String, ParamValue>,
}

// ---------------------------------------------------------------------------
// Migrations
// ---------------------------------------------------------------------------

/// One edit to stored recipe values between two interface versions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MigrationOp {
    /// The key was renamed; stored values move to the new key.
    Rename { from: String, to: String },
    /// The type changed; stored values are converted (see [`convert_value`]).
    Retype { key: String, to: ParamKindTag },
    /// The default changed. Recipes that relied on the old implicit default
    /// get `old_default` written explicitly, so they keep cooking the same.
    ChangeDefault {
        key: String,
        old_default: ParamValue,
    },
    /// The parameter was removed; stored values are dropped with a note.
    Remove { key: String },
}

/// Edits that take stored values from `from_version` to `to_version`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MigrationStep {
    pub from_version: u32,
    pub to_version: u32,
    pub ops: Vec<MigrationOp>,
}

/// Parameter values as saved in a recipe instance (overrides only).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StoredValues {
    pub interface_version: u32,
    #[serde(default)]
    pub values: BTreeMap<String, ParamValue>,
}

/// What a migration did, step by step.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MigrationReport {
    pub from_version: u32,
    pub to_version: u32,
    pub notes: Vec<String>,
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

/// Machine-readable diagnostic code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagCode {
    UnsupportedSchema,
    EmptyName,
    DuplicateName,
    UnknownFolder,
    BadRange,
    DefaultInvalid,
    EmptyMenu,
    UnknownParam,
    WrongType,
    OutOfRange,
    NotFinite,
    UnknownEnumToken,
    BadRamp,
    BadCondition,
    BadMigration,
    UnknownBinding,
    BindingTypeMismatch,
    UnboundAssetParam,
    PortMismatch,
    MissingInput,
    GeometryMismatch,
    NewerThanInterface,
}

/// One validation finding with a dotted path to the offending item.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterfaceDiagnostic {
    pub path: String,
    pub code: DiagCode,
    pub message: String,
}

impl std::fmt::Display for InterfaceDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {:?}: {}", self.path, self.code, self.message)
    }
}

fn diag(
    path: impl Into<String>,
    code: DiagCode,
    message: impl Into<String>,
) -> InterfaceDiagnostic {
    InterfaceDiagnostic {
        path: path.into(),
        code,
        message: message.into(),
    }
}

/// Failure of an interface-driven operation.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum FhdaInterfaceError {
    #[error("interface validation failed with {} diagnostic(s); first: {}", .0.len(), .0.first().map(ToString::to_string).unwrap_or_default())]
    Invalid(Vec<InterfaceDiagnostic>),
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("cook failed: {0}")]
    Cook(SopError),
}

// ---------------------------------------------------------------------------
// The interface
// ---------------------------------------------------------------------------

/// The authored, typed interface of one `.fhda` recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FhdaInterface {
    pub schema_version: u32,
    /// Asset name this interface belongs to.
    pub asset: String,
    /// Author-controlled interface version; bump with a [`MigrationStep`].
    pub interface_version: u32,
    #[serde(default)]
    pub summary: String,
    #[serde(default)]
    pub inputs: Vec<PortSpec>,
    #[serde(default)]
    pub outputs: Vec<PortSpec>,
    #[serde(default)]
    pub folders: Vec<FolderSpec>,
    #[serde(default)]
    pub params: Vec<ParamSpec>,
    #[serde(default)]
    pub presets: Vec<Preset>,
    #[serde(default)]
    pub migrations: Vec<MigrationStep>,
}

/// A complete, validated value set: every parameter has a value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedParams {
    pub asset: String,
    pub interface_version: u32,
    pub values: BTreeMap<String, ParamValue>,
}

impl ResolvedParams {
    /// Deterministic FNV-1a digest of the canonical JSON encoding. Any client
    /// (editor UI, harness, MCP) resolving the same values gets the same digest.
    pub fn digest(&self) -> u64 {
        let json = serde_json::to_string(self).unwrap_or_default();
        let mut h = FNV_OFFSET_BASIS;
        for b in json.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(FNV_PRIME);
        }
        h
    }
}

impl FhdaInterface {
    pub fn new(asset: impl Into<String>, interface_version: u32) -> Self {
        Self {
            schema_version: FHDA_INTERFACE_SCHEMA_VERSION,
            asset: asset.into(),
            interface_version,
            summary: String::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            folders: Vec::new(),
            params: Vec::new(),
            presets: Vec::new(),
            migrations: Vec::new(),
        }
    }

    pub fn param(&self, key: &str) -> Option<&ParamSpec> {
        self.params.iter().find(|p| p.key == key)
    }

    pub fn to_json(&self) -> Result<String, FhdaInterfaceError> {
        self.check()?;
        serde_json::to_string_pretty(self)
            .map_err(|e| FhdaInterfaceError::Serialization(e.to_string()))
    }

    pub fn from_json(json: &str) -> Result<Self, FhdaInterfaceError> {
        let iface: Self = serde_json::from_str(json)
            .map_err(|e| FhdaInterfaceError::Serialization(e.to_string()))?;
        iface.check()?;
        Ok(iface)
    }

    fn check(&self) -> Result<(), FhdaInterfaceError> {
        let d = self.validate();
        if d.is_empty() {
            Ok(())
        } else {
            Err(FhdaInterfaceError::Invalid(d))
        }
    }

    /// Validates the interface itself. Empty result = valid.
    pub fn validate(&self) -> Vec<InterfaceDiagnostic> {
        let mut out = Vec::new();
        if self.schema_version != FHDA_INTERFACE_SCHEMA_VERSION {
            out.push(diag(
                "schema_version",
                DiagCode::UnsupportedSchema,
                format!(
                    "schema {} is not supported (expected {FHDA_INTERFACE_SCHEMA_VERSION})",
                    self.schema_version
                ),
            ));
            return out;
        }
        if self.asset.trim().is_empty() {
            out.push(diag("asset", DiagCode::EmptyName, "asset name is empty"));
        }
        for (list, label) in [(&self.inputs, "inputs"), (&self.outputs, "outputs")] {
            let mut seen = BTreeSet::new();
            for (i, port) in list.iter().enumerate() {
                let path = format!("{label}[{i}]");
                if port.name.trim().is_empty() {
                    out.push(diag(
                        format!("{path}.name"),
                        DiagCode::EmptyName,
                        "port name is empty",
                    ));
                } else if !seen.insert(port.name.as_str()) {
                    out.push(diag(
                        format!("{path}.name"),
                        DiagCode::DuplicateName,
                        format!("duplicate port '{}'", port.name),
                    ));
                }
            }
        }
        let mut folders = BTreeSet::new();
        for (i, f) in self.folders.iter().enumerate() {
            if f.id.trim().is_empty() {
                out.push(diag(
                    format!("folders[{i}].id"),
                    DiagCode::EmptyName,
                    "folder id is empty",
                ));
            } else if !folders.insert(f.id.as_str()) {
                out.push(diag(
                    format!("folders[{i}].id"),
                    DiagCode::DuplicateName,
                    format!("duplicate folder '{}'", f.id),
                ));
            }
        }
        let mut keys = BTreeSet::new();
        for p in &self.params {
            if p.key.trim().is_empty() {
                out.push(diag(
                    "params[]",
                    DiagCode::EmptyName,
                    "parameter key is empty",
                ));
            } else if !keys.insert(p.key.as_str()) {
                out.push(diag(
                    format!("params.{}", p.key),
                    DiagCode::DuplicateName,
                    format!("duplicate parameter '{}'", p.key),
                ));
            }
        }
        for p in &self.params {
            let path = format!("params.{}", p.key);
            if let Some(folder) = &p.folder
                && !folders.contains(folder.as_str())
            {
                out.push(diag(
                    format!("{path}.folder"),
                    DiagCode::UnknownFolder,
                    format!("folder '{folder}' is not declared"),
                ));
            }
            match &p.kind {
                ParamKind::Float {
                    hard, soft, step, ..
                } => {
                    for (r, n) in [(hard, "hard"), (soft, "soft")] {
                        if let Some(r) = r
                            && !r.is_valid()
                        {
                            out.push(diag(
                                format!("{path}.kind.{n}"),
                                DiagCode::BadRange,
                                "range must be finite with min <= max",
                            ));
                        }
                    }
                    if !step.is_finite() || *step < 0.0 {
                        out.push(diag(
                            format!("{path}.kind.step"),
                            DiagCode::BadRange,
                            "step must be finite and >= 0",
                        ));
                    }
                }
                ParamKind::Int { hard, soft, .. } => {
                    for (r, n) in [(hard, "hard"), (soft, "soft")] {
                        if let Some(r) = r
                            && !r.is_valid()
                        {
                            out.push(diag(
                                format!("{path}.kind.{n}"),
                                DiagCode::BadRange,
                                "range must be finite with min <= max",
                            ));
                        }
                    }
                }
                ParamKind::Vec3 { hard: Some(r), .. } if !r.is_valid() => {
                    out.push(diag(
                        format!("{path}.kind.hard"),
                        DiagCode::BadRange,
                        "range must be finite with min <= max",
                    ));
                }
                ParamKind::Enum { items } => {
                    if items.is_empty() {
                        out.push(diag(
                            format!("{path}.kind.items"),
                            DiagCode::EmptyMenu,
                            "enum menu has no items",
                        ));
                    }
                    let mut tokens = BTreeSet::new();
                    for (i, item) in items.iter().enumerate() {
                        if item.token.trim().is_empty() || !tokens.insert(item.token.as_str()) {
                            out.push(diag(
                                format!("{path}.kind.items[{i}]"),
                                DiagCode::DuplicateName,
                                format!("empty or duplicate menu token '{}'", item.token),
                            ));
                        }
                    }
                }
                _ => {}
            }
            for d in self.check_value(&format!("{path}.default"), p, &p.default) {
                out.push(InterfaceDiagnostic {
                    code: DiagCode::DefaultInvalid,
                    message: format!("default is invalid: {}", d.message),
                    ..d
                });
            }
            for (cond, n) in [
                (&p.visible_when, "visible_when"),
                (&p.enabled_when, "enabled_when"),
            ] {
                if let Some(cond) = cond {
                    let mut refs = Vec::new();
                    cond.referenced_params(&mut refs);
                    for r in refs {
                        if r == p.key {
                            out.push(diag(
                                format!("{path}.{n}"),
                                DiagCode::BadCondition,
                                "condition references its own parameter",
                            ));
                        } else if !keys.contains(r) {
                            out.push(diag(
                                format!("{path}.{n}"),
                                DiagCode::BadCondition,
                                format!("condition references unknown parameter '{r}'"),
                            ));
                        }
                    }
                }
            }
        }
        let mut preset_names = BTreeSet::new();
        for preset in &self.presets {
            let path = format!("presets.{}", preset.name);
            if preset.name.trim().is_empty() || !preset_names.insert(preset.name.as_str()) {
                out.push(diag(
                    &path,
                    DiagCode::DuplicateName,
                    format!("empty or duplicate preset '{}'", preset.name),
                ));
            }
            out.extend(self.check_values(&format!("{path}.values"), &preset.values));
        }
        let mut expected_from = None::<u32>;
        let mut sorted: Vec<&MigrationStep> = self.migrations.iter().collect();
        sorted.sort_by_key(|s| s.from_version);
        for (i, step) in sorted.iter().enumerate() {
            let path = format!("migrations[{i}]");
            if step.to_version <= step.from_version || step.to_version > self.interface_version {
                out.push(diag(
                    &path,
                    DiagCode::BadMigration,
                    format!(
                        "step {} -> {} must go forward and end at or before interface version {}",
                        step.from_version, step.to_version, self.interface_version
                    ),
                ));
            }
            if let Some(expected) = expected_from
                && step.from_version != expected
            {
                out.push(diag(
                    &path,
                    DiagCode::BadMigration,
                    format!(
                        "migration chain gap: expected a step from {expected}, found {}",
                        step.from_version
                    ),
                ));
            }
            expected_from = Some(step.to_version);
        }
        if let Some(last) = expected_from
            && last != self.interface_version
        {
            out.push(diag(
                "migrations",
                DiagCode::BadMigration,
                format!(
                    "migration chain ends at {last}, interface is at {}",
                    self.interface_version
                ),
            ));
        }
        out
    }

    fn check_value(
        &self,
        path: &str,
        spec: &ParamSpec,
        value: &ParamValue,
    ) -> Vec<InterfaceDiagnostic> {
        let mut out = Vec::new();
        let wrong = |out: &mut Vec<InterfaceDiagnostic>| {
            out.push(diag(
                path,
                DiagCode::WrongType,
                format!("expected {:?}, got {:?}", spec.kind.tag(), value.tag()),
            ));
        };
        let range_check = |out: &mut Vec<InterfaceDiagnostic>,
                           v: f64,
                           hard: &Option<NumRange>,
                           unit: &ParamUnit| {
            if !v.is_finite() {
                out.push(diag(path, DiagCode::NotFinite, "value is not finite"));
            } else if let Some(r) = hard
                && !r.contains(v)
            {
                out.push(diag(
                    path,
                    DiagCode::OutOfRange,
                    format!("{v} is outside [{}, {}] {}", r.min, r.max, unit.suffix()),
                ));
            }
        };
        match (&spec.kind, value) {
            (ParamKind::Float { hard, unit, .. }, ParamValue::Float(v)) => {
                range_check(&mut out, *v, hard, unit)
            }
            (ParamKind::Int { hard, unit, .. }, ParamValue::Int(v)) => {
                range_check(&mut out, *v as f64, hard, unit)
            }
            (ParamKind::Bool, ParamValue::Bool(_))
            | (ParamKind::String { .. }, ParamValue::String(_)) => {}
            (ParamKind::Vec3 { hard, unit }, ParamValue::Vec3(v)) => {
                for c in v {
                    range_check(&mut out, *c, hard, unit);
                }
            }
            (ParamKind::Color, ParamValue::Color(c)) => {
                for v in c {
                    range_check(
                        &mut out,
                        *v,
                        &Some(NumRange::new(0.0, 1.0)),
                        &ParamUnit::None,
                    );
                }
            }
            (ParamKind::Enum { items }, ParamValue::Enum(token)) => {
                if !items.iter().any(|i| &i.token == token) {
                    out.push(diag(
                        path,
                        DiagCode::UnknownEnumToken,
                        format!(
                            "'{token}' is not one of: {}",
                            items
                                .iter()
                                .map(|i| i.token.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    ));
                }
            }
            (ParamKind::Ramp { ramp }, ParamValue::Ramp(keys)) => {
                let width = match ramp {
                    RampKind::Float => 1,
                    RampKind::Color => 3,
                };
                if keys.is_empty() {
                    out.push(diag(path, DiagCode::BadRamp, "ramp needs at least one key"));
                }
                let mut last = f64::NEG_INFINITY;
                for (i, k) in keys.iter().enumerate() {
                    if !k.pos.is_finite() || !(0.0..=1.0).contains(&k.pos) || k.pos < last {
                        out.push(diag(
                            format!("{path}[{i}].pos"),
                            DiagCode::BadRamp,
                            "ramp key positions must be finite, in [0, 1] and non-decreasing",
                        ));
                    }
                    last = k.pos;
                    if k.value.len() != width || k.value.iter().any(|v| !v.is_finite()) {
                        out.push(diag(
                            format!("{path}[{i}].value"),
                            DiagCode::BadRamp,
                            format!("{ramp:?} ramp keys need {width} finite component(s)"),
                        ));
                    }
                }
            }
            _ => wrong(&mut out),
        }
        out
    }

    fn check_values(
        &self,
        path: &str,
        values: &BTreeMap<String, ParamValue>,
    ) -> Vec<InterfaceDiagnostic> {
        let mut out = Vec::new();
        for (key, value) in values {
            let vpath = format!("{path}.{key}");
            match self.param(key) {
                Some(spec) => out.extend(self.check_value(&vpath, spec, value)),
                None => out.push(diag(
                    vpath,
                    DiagCode::UnknownParam,
                    format!("'{key}' is not a parameter of '{}'", self.asset),
                )),
            }
        }
        out
    }

    /// Fills defaults, applies `preset` (if any) then `overrides`, and
    /// validates everything. Nothing is clamped: out-of-range values are
    /// rejected with a path-addressed diagnostic.
    pub fn resolve(
        &self,
        preset: Option<&str>,
        overrides: &BTreeMap<String, ParamValue>,
    ) -> Result<ResolvedParams, Vec<InterfaceDiagnostic>> {
        let mut diags = self.validate();
        if !diags.is_empty() {
            return Err(diags);
        }
        let mut values: BTreeMap<String, ParamValue> = self
            .params
            .iter()
            .map(|p| (p.key.clone(), p.default.clone()))
            .collect();
        if let Some(name) = preset {
            match self.presets.iter().find(|p| p.name == name) {
                Some(p) => values.extend(p.values.clone()),
                None => diags.push(diag(
                    format!("preset.{name}"),
                    DiagCode::UnknownParam,
                    format!("unknown preset '{name}'"),
                )),
            }
        }
        diags.extend(self.check_values("values", overrides));
        values.extend(overrides.iter().map(|(k, v)| (k.clone(), v.clone())));
        if diags.is_empty() {
            Ok(ResolvedParams {
                asset: self.asset.clone(),
                interface_version: self.interface_version,
                values,
            })
        } else {
            Err(diags)
        }
    }

    /// Migrates values stored against an older interface version, then
    /// validates them. Newer-than-interface values are rejected.
    pub fn migrate(
        &self,
        stored: &StoredValues,
    ) -> Result<(StoredValues, MigrationReport), Vec<InterfaceDiagnostic>> {
        let mut report = MigrationReport {
            from_version: stored.interface_version,
            to_version: self.interface_version,
            notes: Vec::new(),
        };
        if stored.interface_version > self.interface_version {
            return Err(vec![diag(
                "interface_version",
                DiagCode::NewerThanInterface,
                format!(
                    "values were saved for interface v{} but '{}' is v{}",
                    stored.interface_version, self.asset, self.interface_version
                ),
            )]);
        }
        let mut values = stored.values.clone();
        let mut version = stored.interface_version;
        while version < self.interface_version {
            let Some(step) = self.migrations.iter().find(|s| s.from_version == version) else {
                return Err(vec![diag(
                    "migrations",
                    DiagCode::BadMigration,
                    format!("no migration step from interface v{version}"),
                )]);
            };
            for (i, op) in step.ops.iter().enumerate() {
                let path = format!(
                    "migrations.v{}->v{}.ops[{i}]",
                    step.from_version, step.to_version
                );
                match op {
                    MigrationOp::Rename { from, to } => {
                        if let Some(v) = values.remove(from) {
                            values.insert(to.clone(), v);
                            report
                                .notes
                                .push(format!("v{version}: renamed '{from}' -> '{to}'"));
                        }
                    }
                    MigrationOp::Retype { key, to } => {
                        if let Some(v) = values.remove(key) {
                            let enum_items = self.param(key).and_then(|p| match &p.kind {
                                ParamKind::Enum { items } => Some(items.as_slice()),
                                _ => None,
                            });
                            match convert_value(&v, *to, enum_items) {
                                Some(nv) => {
                                    report.notes.push(format!(
                                        "v{version}: retyped '{key}' {:?} -> {:?}",
                                        v.tag(),
                                        to
                                    ));
                                    values.insert(key.clone(), nv);
                                }
                                None => {
                                    return Err(vec![diag(
                                        path,
                                        DiagCode::BadMigration,
                                        format!(
                                            "cannot convert '{key}' from {:?} to {to:?}",
                                            v.tag()
                                        ),
                                    )]);
                                }
                            }
                        }
                    }
                    MigrationOp::ChangeDefault { key, old_default } => {
                        if !values.contains_key(key) {
                            values.insert(key.clone(), old_default.clone());
                            report.notes.push(format!(
                                "v{version}: pinned old default of '{key}' to keep behaviour"
                            ));
                        }
                    }
                    MigrationOp::Remove { key } => {
                        if values.remove(key).is_some() {
                            report
                                .notes
                                .push(format!("v{version}: dropped removed parameter '{key}'"));
                        }
                    }
                }
            }
            version = step.to_version;
        }
        let diags = self.check_values("values", &values);
        if !diags.is_empty() {
            return Err(diags);
        }
        Ok((
            StoredValues {
                interface_version: self.interface_version,
                values,
            },
            report,
        ))
    }

    /// Checks interface ↔ asset bindings: every `binds` names an asset
    /// parameter with a compatible type and every asset parameter is driven.
    pub fn check_bindings(&self, asset: &FhdaAsset) -> Vec<InterfaceDiagnostic> {
        let mut out = Vec::new();
        let mut bound = BTreeSet::new();
        for p in &self.params {
            let Some(b) = &p.binds else { continue };
            let path = format!("params.{}.binds", p.key);
            match asset.params.iter().find(|ap| &ap.key == b) {
                None => out.push(diag(
                    path,
                    DiagCode::UnknownBinding,
                    format!("asset '{}' has no parameter '{b}'", asset.name),
                )),
                Some(ap) => {
                    bound.insert(b.as_str());
                    if !binding_compatible(p.kind.tag(), ap.kind) {
                        out.push(diag(
                            path,
                            DiagCode::BindingTypeMismatch,
                            format!(
                                "{:?} cannot drive asset parameter of type {:?}",
                                p.kind.tag(),
                                ap.kind
                            ),
                        ));
                    }
                }
            }
        }
        for ap in &asset.params {
            if !bound.contains(ap.key.as_str()) {
                out.push(diag(
                    format!("asset.params.{}", ap.key),
                    DiagCode::UnboundAssetParam,
                    "asset parameter is not exposed by the interface (it will cook at its default)",
                ));
            }
        }
        if asset.inputs.len() != self.inputs.len() {
            out.push(diag(
                "inputs",
                DiagCode::PortMismatch,
                format!(
                    "interface declares {} input(s), asset has {}",
                    self.inputs.len(),
                    asset.inputs.len()
                ),
            ));
        }
        out
    }

    /// Checks one geometry against an input port's expectation.
    pub fn check_input_geometry(
        &self,
        port_index: usize,
        geo: &GeoDetail,
    ) -> Vec<InterfaceDiagnostic> {
        let Some(port) = self.inputs.get(port_index) else {
            return vec![diag(
                format!("inputs[{port_index}]"),
                DiagCode::PortMismatch,
                "no such input port",
            )];
        };
        check_geometry(&format!("inputs.{}", port.name), &port.expects, geo)
    }

    /// Validates values and input geometry, then cooks the asset. Invalid
    /// values or geometry never reach the cook.
    pub fn cook(
        &self,
        asset: &FhdaAsset,
        inputs: &[Arc<GeoDetail>],
        resolved: &ResolvedParams,
        cache: &mut SopCache,
    ) -> Result<(Arc<GeoDetail>, CookReport), FhdaInterfaceError> {
        let mut diags: Vec<_> = self
            .check_bindings(asset)
            .into_iter()
            .filter(|d| d.code != DiagCode::UnboundAssetParam)
            .collect();
        diags.extend(self.check_values("values", &resolved.values));
        for (i, port) in self.inputs.iter().enumerate() {
            match inputs.get(i) {
                Some(geo) => diags.extend(self.check_input_geometry(i, geo)),
                None if port.required => diags.push(diag(
                    format!("inputs.{}", port.name),
                    DiagCode::MissingInput,
                    "required input is not connected",
                )),
                None => {}
            }
        }
        if !diags.is_empty() {
            return Err(FhdaInterfaceError::Invalid(diags));
        }
        let overrides = self.asset_overrides(resolved);
        let (geo, report) = asset
            .cook(inputs, &overrides, cache)
            .map_err(FhdaInterfaceError::Cook)?;
        let out_diags = self
            .outputs
            .first()
            .map(|port| check_geometry(&format!("outputs.{}", port.name), &port.expects, &geo))
            .unwrap_or_default();
        if !out_diags.is_empty() {
            return Err(FhdaInterfaceError::Invalid(out_diags));
        }
        Ok((geo, report))
    }

    /// Converts resolved interface values to the asset's binding overrides.
    pub fn asset_overrides(&self, resolved: &ResolvedParams) -> BTreeMap<String, FhdaParamValue> {
        let mut out = BTreeMap::new();
        for p in &self.params {
            let (Some(b), Some(v)) = (&p.binds, resolved.values.get(&p.key)) else {
                continue;
            };
            let fv = match (&p.kind, v) {
                (_, ParamValue::Float(x)) => FhdaParamValue::Float(*x as f32),
                (_, ParamValue::Int(x)) => {
                    FhdaParamValue::Int((*x).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
                }
                (_, ParamValue::Bool(x)) => FhdaParamValue::Bool(*x),
                (_, ParamValue::String(s)) | (_, ParamValue::Enum(s)) => {
                    FhdaParamValue::String(s.clone())
                }
                (_, ParamValue::Vec3(x)) | (_, ParamValue::Color(x)) => {
                    FhdaParamValue::Vec3(x.map(|c| c as f32))
                }
                (_, ParamValue::Ramp(_)) => continue,
            };
            out.insert(b.clone(), fv);
        }
        out
    }

    // -----------------------------------------------------------------------
    // Generated UI description
    // -----------------------------------------------------------------------

    /// Plain-data UI description an editor renders generically. With
    /// `values`, the `visible` / `enabled` flags reflect those values;
    /// otherwise they reflect defaults.
    pub fn ui_form(&self, values: Option<&ResolvedParams>) -> UiForm {
        let defaults: BTreeMap<String, ParamValue> = self
            .params
            .iter()
            .map(|p| (p.key.clone(), p.default.clone()))
            .collect();
        let current = values.map(|r| &r.values).unwrap_or(&defaults);
        let widget_for = |p: &ParamSpec| UiWidget {
            key: p.key.clone(),
            label: p.label.clone(),
            tooltip: p.help.clone(),
            unit: param_unit(&p.kind).suffix().to_owned(),
            control: control_for(&p.kind),
            value: current
                .get(&p.key)
                .cloned()
                .unwrap_or_else(|| p.default.clone()),
            default: p.default.clone(),
            visible: p.visible_when.as_ref().is_none_or(|c| c.eval(current)),
            enabled: p.enabled_when.as_ref().is_none_or(|c| c.eval(current)),
            visible_when: p.visible_when.clone(),
            enabled_when: p.enabled_when.clone(),
        };
        let mut sections = vec![UiSection {
            id: String::new(),
            label: String::new(),
            collapsed: false,
            widgets: self
                .params
                .iter()
                .filter(|p| p.folder.is_none())
                .map(widget_for)
                .collect(),
        }];
        for f in &self.folders {
            sections.push(UiSection {
                id: f.id.clone(),
                label: f.label.clone(),
                collapsed: f.collapsed,
                widgets: self
                    .params
                    .iter()
                    .filter(|p| p.folder.as_deref() == Some(f.id.as_str()))
                    .map(widget_for)
                    .collect(),
            });
        }
        sections.retain(|s| !s.widgets.is_empty());
        UiForm {
            title: self.asset.clone(),
            interface_version: self.interface_version,
            inputs: self
                .inputs
                .iter()
                .map(|p| (p.name.clone(), p.label.clone()))
                .collect(),
            outputs: self
                .outputs
                .iter()
                .map(|p| (p.name.clone(), p.label.clone()))
                .collect(),
            presets: self
                .presets
                .iter()
                .map(|p| (p.name.clone(), p.label.clone()))
                .collect(),
            sections,
            values_digest: values.map(ResolvedParams::digest),
        }
    }

    // -----------------------------------------------------------------------
    // Generated Markdown docs
    // -----------------------------------------------------------------------

    /// Markdown reference page generated from the schema.
    pub fn to_markdown(&self) -> String {
        let mut md = format!(
            "# {} (interface v{})\n\n",
            self.asset, self.interface_version
        );
        if !self.summary.is_empty() {
            md.push_str(&self.summary);
            md.push_str("\n\n");
        }
        for (list, title) in [(&self.inputs, "Inputs"), (&self.outputs, "Outputs")] {
            if list.is_empty() {
                continue;
            }
            md.push_str(&format!("## {title}\n\n| port | label | required | expects | help |\n|---|---|---|---|---|\n"));
            for p in list {
                md.push_str(&format!(
                    "| `{}` | {} | {} | {} | {} |\n",
                    p.name,
                    p.label,
                    if p.required { "yes" } else { "no" },
                    describe_expectation(&p.expects),
                    p.help
                ));
            }
            md.push('\n');
        }
        md.push_str("## Parameters\n\n");
        let mut groups: Vec<(Option<&str>, &str)> = vec![(None, "General")];
        groups.extend(
            self.folders
                .iter()
                .map(|f| (Some(f.id.as_str()), f.label.as_str())),
        );
        for (id, label) in groups {
            let ps: Vec<&ParamSpec> = self
                .params
                .iter()
                .filter(|p| p.folder.as_deref() == id)
                .collect();
            if ps.is_empty() {
                continue;
            }
            md.push_str(&format!("### {label}\n\n| key | label | type | default | range | help |\n|---|---|---|---|---|---|\n"));
            for p in ps {
                let mut help = p.help.clone();
                if let Some(c) = &p.visible_when {
                    help.push_str(&format!(" Shown when {}.", c.describe()));
                }
                if let Some(c) = &p.enabled_when {
                    help.push_str(&format!(" Enabled when {}.", c.describe()));
                }
                if let ParamKind::Enum { items } = &p.kind {
                    help.push_str(" Options: ");
                    help.push_str(
                        &items
                            .iter()
                            .map(|i| format!("`{}` ({})", i.token, i.label))
                            .collect::<Vec<_>>()
                            .join(", "),
                    );
                    help.push('.');
                }
                md.push_str(&format!(
                    "| `{}` | {} | {} | {} | {} | {} |\n",
                    p.key,
                    p.label,
                    type_text(&p.kind),
                    value_text(&p.default),
                    range_text(&p.kind),
                    help.trim()
                ));
            }
            md.push('\n');
        }
        if !self.presets.is_empty() {
            md.push_str("## Presets\n\n");
            for p in &self.presets {
                let vals = p
                    .values
                    .iter()
                    .map(|(k, v)| format!("`{k}` = {}", value_text(v)))
                    .collect::<Vec<_>>()
                    .join(", ");
                md.push_str(&format!("- **{}** (`{}`): {vals}\n", p.label, p.name));
            }
            md.push('\n');
        }
        if !self.migrations.is_empty() {
            md.push_str("## Version history\n\n");
            for s in &self.migrations {
                md.push_str(&format!("- v{} -> v{}: ", s.from_version, s.to_version));
                md.push_str(
                    &s.ops
                        .iter()
                        .map(|op| match op {
                            MigrationOp::Rename { from, to } => {
                                format!("renamed `{from}` to `{to}`")
                            }
                            MigrationOp::Retype { key, to } => format!("`{key}` is now {to:?}"),
                            MigrationOp::ChangeDefault { key, old_default } => {
                                format!(
                                    "default of `{key}` changed (was {})",
                                    value_text(old_default)
                                )
                            }
                            MigrationOp::Remove { key } => format!("removed `{key}`"),
                        })
                        .collect::<Vec<_>>()
                        .join("; "),
                );
                md.push('\n');
            }
        }
        md
    }
}

/// Converts a stored value to another type for [`MigrationOp::Retype`].
/// Returns `None` when no lossless-enough conversion exists.
pub fn convert_value(
    v: &ParamValue,
    to: ParamKindTag,
    enum_items: Option<&[MenuItem]>,
) -> Option<ParamValue> {
    use ParamKindTag as T;
    use ParamValue as V;
    Some(match (v, to) {
        (_, t) if v.tag() == t => v.clone(),
        (V::Int(i), T::Float) => V::Float(*i as f64),
        (V::Float(f), T::Int) if f.is_finite() => V::Int(f.round() as i64),
        (V::Bool(b), T::Int) => V::Int(i64::from(*b)),
        (V::Bool(b), T::Float) => V::Float(f64::from(u8::from(*b))),
        (V::Int(i), T::Bool) => V::Bool(*i != 0),
        (V::Float(f), T::Vec3) => V::Vec3([*f; 3]),
        (V::Vec3(c), T::Color) => V::Color(*c),
        (V::Color(c), T::Vec3) => V::Vec3(*c),
        (V::String(s), T::Enum) => V::Enum(s.clone()),
        (V::Enum(s), T::String) => V::String(s.clone()),
        // A legacy integer menu index becomes the token at that position.
        (V::Int(i), T::Enum) => V::Enum(enum_items?.get(usize::try_from(*i).ok()?)?.token.clone()),
        (V::Float(f), T::Ramp) => V::Ramp(vec![RampKey {
            pos: 0.0,
            value: vec![*f],
            interp: RampInterp::Linear,
        }]),
        _ => return None,
    })
}

fn binding_compatible(tag: ParamKindTag, asset: FhdaParamType) -> bool {
    matches!(
        (tag, asset),
        (ParamKindTag::Float, FhdaParamType::Float)
            | (ParamKindTag::Int, FhdaParamType::Int)
            | (ParamKindTag::Bool, FhdaParamType::Bool)
            | (
                ParamKindTag::String | ParamKindTag::Enum,
                FhdaParamType::String
            )
            | (
                ParamKindTag::Vec3 | ParamKindTag::Color,
                FhdaParamType::Vec3
            )
    )
}

fn check_geometry(
    path: &str,
    e: &GeometryExpectation,
    geo: &GeoDetail,
) -> Vec<InterfaceDiagnostic> {
    let mut out = Vec::new();
    let kind_ok = match e.kind {
        GeometryKind::Any => true,
        GeometryKind::Mesh => geo.prim_count > 0,
        GeometryKind::Points => geo.point_count > 0,
        GeometryKind::Volume => !geo.vdb_volumes.is_empty(),
    };
    if !kind_ok {
        out.push(diag(
            path,
            DiagCode::GeometryMismatch,
            format!("expected {:?} geometry", e.kind),
        ));
    }
    if geo.point_count < e.min_points {
        out.push(diag(
            path,
            DiagCode::GeometryMismatch,
            format!(
                "needs at least {} point(s), got {}",
                e.min_points, geo.point_count
            ),
        ));
    }
    if geo.prim_count < e.min_prims {
        out.push(diag(
            path,
            DiagCode::GeometryMismatch,
            format!(
                "needs at least {} primitive(s), got {}",
                e.min_prims, geo.prim_count
            ),
        ));
    }
    for req in &e.required_attrs {
        match geo.domain_attrs(req.domain).get(&req.name) {
            None => out.push(diag(
                format!("{path}.attrs.{}", req.name),
                DiagCode::GeometryMismatch,
                format!("missing {:?} attribute '{}'", req.domain, req.name),
            )),
            Some(col) => {
                if let Some(ty) = req.ty
                    && col.kind() != ty
                {
                    out.push(diag(
                        format!("{path}.attrs.{}", req.name),
                        DiagCode::GeometryMismatch,
                        format!(
                            "attribute '{}' is {:?}, expected {ty:?}",
                            req.name,
                            col.kind()
                        ),
                    ));
                }
            }
        }
    }
    out
}

fn describe_expectation(e: &GeometryExpectation) -> String {
    let mut parts = vec![format!("{:?}", e.kind).to_lowercase()];
    if e.min_points > 0 {
        parts.push(format!(">= {} points", e.min_points));
    }
    if e.min_prims > 0 {
        parts.push(format!(">= {} prims", e.min_prims));
    }
    for a in &e.required_attrs {
        parts.push(format!("{:?} `{}`", a.domain, a.name).to_lowercase());
    }
    parts.join(", ")
}

fn param_unit(kind: &ParamKind) -> ParamUnit {
    match kind {
        ParamKind::Float { unit, .. }
        | ParamKind::Int { unit, .. }
        | ParamKind::Vec3 { unit, .. } => unit.clone(),
        _ => ParamUnit::None,
    }
}

fn type_text(kind: &ParamKind) -> String {
    let unit = param_unit(kind);
    let base = format!("{:?}", kind.tag()).to_lowercase();
    if unit.suffix().is_empty() {
        base
    } else {
        format!("{base} ({})", unit.suffix())
    }
}

fn range_text(kind: &ParamKind) -> String {
    let r = |r: &Option<NumRange>| r.map(|r| format!("[{}, {}]", r.min, r.max));
    match kind {
        ParamKind::Float { hard, soft, .. } | ParamKind::Int { hard, soft, .. } => {
            match (r(hard), r(soft)) {
                (Some(h), Some(s)) => format!("{h}, slider {s}"),
                (Some(h), None) => h,
                (None, Some(s)) => format!("slider {s}"),
                (None, None) => "-".into(),
            }
        }
        ParamKind::Vec3 { hard, .. } => r(hard).unwrap_or_else(|| "-".into()),
        ParamKind::Color => "[0, 1]".into(),
        _ => "-".into(),
    }
}

fn value_text(v: &ParamValue) -> String {
    match v {
        ParamValue::Float(f) => format!("{f}"),
        ParamValue::Int(i) => format!("{i}"),
        ParamValue::Bool(b) => format!("{b}"),
        ParamValue::String(s) => format!("\"{s}\""),
        ParamValue::Enum(s) => format!("`{s}`"),
        ParamValue::Vec3(c) | ParamValue::Color(c) => format!("({}, {}, {})", c[0], c[1], c[2]),
        ParamValue::Ramp(k) => format!("ramp ({} keys)", k.len()),
    }
}

fn control_for(kind: &ParamKind) -> UiControl {
    match kind {
        ParamKind::Float {
            hard, soft, step, ..
        } => {
            let slider = soft.or(*hard).unwrap_or(NumRange::new(0.0, 1.0));
            UiControl::Slider {
                min: slider.min,
                max: slider.max,
                step: *step,
                integer: false,
                lock_min: hard.map(|h| h.min),
                lock_max: hard.map(|h| h.max),
            }
        }
        ParamKind::Int { hard, soft, .. } => {
            let slider = soft.or(*hard).unwrap_or(NumRange::new(0.0, 10.0));
            UiControl::Slider {
                min: slider.min,
                max: slider.max,
                step: 1.0,
                integer: true,
                lock_min: hard.map(|h| h.min),
                lock_max: hard.map(|h| h.max),
            }
        }
        ParamKind::Bool => UiControl::Toggle,
        ParamKind::String { multiline } => UiControl::Text {
            multiline: *multiline,
        },
        ParamKind::Vec3 { .. } => UiControl::Vector3,
        ParamKind::Color => UiControl::ColorPicker,
        ParamKind::Enum { items } => UiControl::Dropdown {
            items: items
                .iter()
                .map(|i| (i.token.clone(), i.label.clone()))
                .collect(),
        },
        ParamKind::Ramp { ramp } => UiControl::RampEditor { ramp: *ramp },
    }
}

/// Generic control an editor draws for a parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiControl {
    Slider {
        min: f64,
        max: f64,
        step: f64,
        integer: bool,
        /// Hard limits: the editor must not let a value past these.
        lock_min: Option<f64>,
        lock_max: Option<f64>,
    },
    Toggle,
    Text {
        multiline: bool,
    },
    Vector3,
    ColorPicker,
    /// `(token, label)` pairs.
    Dropdown {
        items: Vec<(String, String)>,
    },
    RampEditor {
        ramp: RampKind,
    },
}

/// One rendered parameter row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiWidget {
    pub key: String,
    pub label: String,
    pub tooltip: String,
    pub unit: String,
    pub control: UiControl,
    pub value: ParamValue,
    pub default: ParamValue,
    pub visible: bool,
    pub enabled: bool,
    /// Carried so the editor can re-evaluate live without the schema.
    pub visible_when: Option<Condition>,
    pub enabled_when: Option<Condition>,
}

/// One folder of widgets (the unnamed top-level section has an empty id).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiSection {
    pub id: String,
    pub label: String,
    pub collapsed: bool,
    pub widgets: Vec<UiWidget>,
}

/// Complete plain-data form for one recipe interface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiForm {
    pub title: String,
    pub interface_version: u32,
    pub inputs: Vec<(String, String)>,
    pub outputs: Vec<(String, String)>,
    pub presets: Vec<(String, String)>,
    pub sections: Vec<UiSection>,
    /// Digest of the values the form was built from (same as the harness's).
    pub values_digest: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sop_dag::{FhdaInputPort, FhdaParamDef, SopDag, SopOp};

    fn float(unit: ParamUnit, hard: Option<(f64, f64)>, soft: Option<(f64, f64)>) -> ParamKind {
        ParamKind::Float {
            unit,
            hard: hard.map(|(a, b)| NumRange::new(a, b)),
            soft: soft.map(|(a, b)| NumRange::new(a, b)),
            step: 0.01,
        }
    }

    fn spec(key: &str, kind: ParamKind, default: ParamValue) -> ParamSpec {
        ParamSpec {
            key: key.into(),
            label: key.replace('_', " "),
            kind,
            default,
            help: String::new(),
            folder: None,
            visible_when: None,
            enabled_when: None,
            binds: None,
        }
    }

    /// A "lift" asset: Transform node whose translate is driven by `offset`.
    fn lift_asset() -> FhdaAsset {
        let mut dag = SopDag::new();
        let input = dag.add_node("in", SopOp::InputPort { port_index: 0 });
        let xf = dag.add_node(
            "lift",
            SopOp::Transform {
                translate: [0.0, 1.0, 0.0],
                rotate_deg: [0.0; 3],
                scale: [1.0; 3],
            },
        );
        dag.connect(input, 0, xf, 0).unwrap();
        dag.set_display_node(xf).unwrap();
        let mut asset = FhdaAsset::new("Lift", dag);
        asset.inputs.push(FhdaInputPort {
            name: "geo".into(),
            label: "Geometry".into(),
            required: true,
        });
        asset.params.push(FhdaParamDef {
            key: "offset".into(),
            label: "Offset".into(),
            kind: FhdaParamType::Vec3,
            default: FhdaParamValue::Vec3([0.0, 1.0, 0.0]),
            min: -100.0,
            max: 100.0,
            step: 0.1,
            semantic_hint: "translation".into(),
            target_node: xf,
            target_field: "translate".into(),
        });
        asset
    }

    /// Interface v3 of a rock-ish recipe; v1 called `radius` `size`, v2 had
    /// `mode` as an int menu index, v3 changed the `roughness` default.
    fn rock_interface() -> FhdaInterface {
        let mut i = FhdaInterface::new("Boulder", 3);
        i.summary = "Bedded boulder with a typed interface.".into();
        i.inputs.push(PortSpec {
            name: "geo".into(),
            label: "Geometry".into(),
            help: "Points to lift.".into(),
            required: true,
            expects: GeometryExpectation {
                kind: GeometryKind::Points,
                min_points: 1,
                ..Default::default()
            },
        });
        i.outputs.push(PortSpec {
            name: "out".into(),
            label: "Result".into(),
            help: String::new(),
            required: false,
            expects: GeometryExpectation::default(),
        });
        i.folders.push(FolderSpec {
            id: "shape".into(),
            label: "Shape".into(),
            collapsed: false,
        });
        i.folders.push(FolderSpec {
            id: "surface".into(),
            label: "Surface".into(),
            collapsed: true,
        });
        let mut radius = spec(
            "radius",
            float(ParamUnit::Metres, Some((0.05, 20.0)), Some((0.1, 4.0))),
            ParamValue::Float(1.0),
        );
        radius.folder = Some("shape".into());
        radius.help = "Boulder radius.".into();
        i.params.push(radius);
        let mut mode = spec(
            "mode",
            ParamKind::Enum {
                items: vec![
                    MenuItem {
                        token: "round".into(),
                        label: "Rounded".into(),
                        help: String::new(),
                    },
                    MenuItem {
                        token: "bedded".into(),
                        label: "Bedded".into(),
                        help: String::new(),
                    },
                ],
            },
            ParamValue::Enum("round".into()),
        );
        mode.folder = Some("shape".into());
        i.params.push(mode);
        let mut dip = spec(
            "bedding_dip",
            float(ParamUnit::Degrees, Some((0.0, 90.0)), None),
            ParamValue::Float(20.0),
        );
        dip.folder = Some("shape".into());
        dip.visible_when = Some(Condition::Eq {
            param: "mode".into(),
            value: ParamValue::Enum("bedded".into()),
        });
        i.params.push(dip);
        let mut rough = spec(
            "roughness",
            float(ParamUnit::None, Some((0.0, 1.0)), None),
            ParamValue::Float(0.35),
        );
        rough.folder = Some("surface".into());
        i.params.push(rough);
        let mut moss = spec("moss", ParamKind::Bool, ParamValue::Bool(false));
        moss.folder = Some("surface".into());
        i.params.push(moss);
        let mut moss_tint = spec(
            "moss_tint",
            ParamKind::Color,
            ParamValue::Color([0.2, 0.4, 0.1]),
        );
        moss_tint.folder = Some("surface".into());
        moss_tint.enabled_when = Some(Condition::Eq {
            param: "moss".into(),
            value: ParamValue::Bool(true),
        });
        i.params.push(moss_tint);
        let mut profile = spec(
            "profile",
            ParamKind::Ramp {
                ramp: RampKind::Float,
            },
            ParamValue::Ramp(vec![
                RampKey {
                    pos: 0.0,
                    value: vec![0.0],
                    interp: RampInterp::Smooth,
                },
                RampKey {
                    pos: 1.0,
                    value: vec![1.0],
                    interp: RampInterp::Linear,
                },
            ]),
        );
        profile.folder = Some("surface".into());
        i.params.push(profile);
        let mut offset = spec(
            "offset",
            ParamKind::Vec3 {
                unit: ParamUnit::Metres,
                hard: Some(NumRange::new(-100.0, 100.0)),
            },
            ParamValue::Vec3([0.0, 1.0, 0.0]),
        );
        offset.binds = Some("offset".into());
        i.params.push(offset);
        i.presets.push(Preset {
            name: "pebble".into(),
            label: "Pebble".into(),
            values: BTreeMap::from([
                ("radius".into(), ParamValue::Float(0.1)),
                ("roughness".into(), ParamValue::Float(0.1)),
            ]),
        });
        i.presets.push(Preset {
            name: "ledge".into(),
            label: "Bedded ledge".into(),
            values: BTreeMap::from([
                ("radius".into(), ParamValue::Float(6.0)),
                ("mode".into(), ParamValue::Enum("bedded".into())),
                ("bedding_dip".into(), ParamValue::Float(35.0)),
            ]),
        });
        i.migrations.push(MigrationStep {
            from_version: 1,
            to_version: 2,
            ops: vec![
                MigrationOp::Rename {
                    from: "size".into(),
                    to: "radius".into(),
                },
                MigrationOp::Remove {
                    key: "legacy_seed".into(),
                },
            ],
        });
        i.migrations.push(MigrationStep {
            from_version: 2,
            to_version: 3,
            ops: vec![
                MigrationOp::Retype {
                    key: "mode".into(),
                    to: ParamKindTag::Enum,
                },
                MigrationOp::ChangeDefault {
                    key: "roughness".into(),
                    old_default: ParamValue::Float(0.5),
                },
            ],
        });
        i
    }

    #[test]
    fn fhda_interface_validates_and_round_trips_json() {
        let i = rock_interface();
        assert!(i.validate().is_empty(), "{:?}", i.validate());
        let json = i.to_json().unwrap();
        let back = FhdaInterface::from_json(&json).unwrap();
        assert_eq!(back, i);
        assert_eq!(back.to_json().unwrap(), json, "serialization is stable");
    }

    #[test]
    fn fhda_interface_schema_errors_have_paths() {
        let mut i = rock_interface();
        i.params[0].folder = Some("nope".into());
        i.params[1].default = ParamValue::Enum("cube".into());
        i.params[2].visible_when = Some(Condition::Eq {
            param: "ghost".into(),
            value: ParamValue::Bool(true),
        });
        i.presets[0]
            .values
            .insert("radius".into(), ParamValue::Float(99.0));
        i.migrations.remove(1);
        let d = i.validate();
        let has = |path: &str, code| d.iter().any(|x| x.path == path && x.code == code);
        assert!(
            has("params.radius.folder", DiagCode::UnknownFolder),
            "{d:#?}"
        );
        assert!(
            has("params.mode.default", DiagCode::DefaultInvalid),
            "{d:#?}"
        );
        assert!(
            has("params.bedding_dip.visible_when", DiagCode::BadCondition),
            "{d:#?}"
        );
        assert!(
            has("presets.pebble.values.radius", DiagCode::OutOfRange),
            "{d:#?}"
        );
        assert!(d.iter().any(|x| x.code == DiagCode::BadMigration), "{d:#?}");
        assert!(FhdaInterface::from_json(&serde_json::to_string(&i).unwrap()).is_err());
    }

    #[test]
    fn fhda_interface_resolve_rejects_bad_values_before_cook() {
        let i = rock_interface();
        let bad = BTreeMap::from([
            ("radius".into(), ParamValue::Float(50.0)),
            ("mode".into(), ParamValue::Enum("cube".into())),
            ("moss".into(), ParamValue::Int(1)),
            ("spikes".into(), ParamValue::Bool(true)),
        ]);
        let d = i.resolve(None, &bad).unwrap_err();
        let has = |path: &str, code| d.iter().any(|x| x.path == path && x.code == code);
        assert!(has("values.radius", DiagCode::OutOfRange));
        assert!(has("values.mode", DiagCode::UnknownEnumToken));
        assert!(has("values.moss", DiagCode::WrongType));
        assert!(has("values.spikes", DiagCode::UnknownParam));
        // Soft range is only a slider hint.
        let ok = i
            .resolve(
                None,
                &BTreeMap::from([("radius".into(), ParamValue::Float(10.0))]),
            )
            .unwrap();
        assert_eq!(ok.values["radius"], ParamValue::Float(10.0));
    }

    #[test]
    fn fhda_interface_presets_and_digest_agree_between_ui_and_harness() {
        let i = rock_interface();
        let ledge = i.resolve(Some("ledge"), &BTreeMap::new()).unwrap();
        assert_eq!(ledge.values["mode"], ParamValue::Enum("bedded".into()));
        assert_eq!(ledge.values["roughness"], ParamValue::Float(0.35));
        // Same values through overrides instead of a preset: same digest.
        let manual = i
            .resolve(
                None,
                &BTreeMap::from([
                    ("radius".into(), ParamValue::Float(6.0)),
                    ("mode".into(), ParamValue::Enum("bedded".into())),
                    ("bedding_dip".into(), ParamValue::Float(35.0)),
                ]),
            )
            .unwrap();
        assert_eq!(ledge.digest(), manual.digest());
        let form = i.ui_form(Some(&ledge));
        assert_eq!(form.values_digest, Some(ledge.digest()));
        let dip = form
            .sections
            .iter()
            .flat_map(|s| &s.widgets)
            .find(|w| w.key == "bedding_dip")
            .unwrap();
        assert!(dip.visible, "bedded mode shows dip");
        let tint = form
            .sections
            .iter()
            .flat_map(|s| &s.widgets)
            .find(|w| w.key == "moss_tint")
            .unwrap();
        assert!(!tint.enabled);
        let defaults_form = i.ui_form(None);
        let dip = defaults_form
            .sections
            .iter()
            .flat_map(|s| &s.widgets)
            .find(|w| w.key == "bedding_dip")
            .unwrap();
        assert!(!dip.visible, "round mode hides dip");
        let radius = defaults_form
            .sections
            .iter()
            .flat_map(|s| &s.widgets)
            .find(|w| w.key == "radius")
            .unwrap();
        assert_eq!(radius.unit, "m");
        assert!(
            matches!(radius.control, UiControl::Slider { min, lock_max: Some(m), .. } if min == 0.1 && m == 20.0)
        );
        // The form is plain data and round-trips.
        let json = serde_json::to_string(&form).unwrap();
        assert_eq!(serde_json::from_str::<UiForm>(&json).unwrap(), form);
    }

    #[test]
    fn fhda_interface_migrates_v1_recipe_with_same_behaviour() {
        let i = rock_interface();
        // v1 recipe: called the radius `size`, stored a removed param, and
        // relied on the old implicit roughness default 0.5.
        let v1 = StoredValues {
            interface_version: 1,
            values: BTreeMap::from([
                ("size".into(), ParamValue::Float(2.5)),
                ("legacy_seed".into(), ParamValue::Int(7)),
                ("mode".into(), ParamValue::Int(1)),
            ]),
        };
        let (migrated, report) = i.migrate(&v1).unwrap();
        assert_eq!(migrated.interface_version, 3);
        assert_eq!(migrated.values["radius"], ParamValue::Float(2.5));
        assert_eq!(migrated.values["mode"], ParamValue::Enum("bedded".into()));
        assert_eq!(
            migrated.values["roughness"],
            ParamValue::Float(0.5),
            "old default pinned"
        );
        assert!(!migrated.values.contains_key("legacy_seed"));
        assert_eq!(report.notes.len(), 4, "{:?}", report.notes);
        let resolved = i.resolve(None, &migrated.values).unwrap();
        assert_eq!(resolved.values["roughness"], ParamValue::Float(0.5));
        // A v3 recipe without roughness takes the new default.
        let v3 = StoredValues {
            interface_version: 3,
            values: BTreeMap::new(),
        };
        assert!(i.migrate(&v3).unwrap().0.values.is_empty());
        // Newer than the interface: named diagnostic.
        let v9 = StoredValues {
            interface_version: 9,
            values: BTreeMap::new(),
        };
        assert_eq!(
            i.migrate(&v9).unwrap_err()[0].code,
            DiagCode::NewerThanInterface
        );
        // Serde round trip of stored values.
        let json = serde_json::to_string(&v1).unwrap();
        assert_eq!(serde_json::from_str::<StoredValues>(&json).unwrap(), v1);
    }

    #[test]
    fn fhda_interface_generates_markdown_docs() {
        let md = rock_interface().to_markdown();
        assert!(md.starts_with("# Boulder (interface v3)"));
        assert!(md.contains("### Shape"));
        assert!(md.contains("| `radius` | radius | float (m) | 1 | [0.05, 20], slider [0.1, 4] | Boulder radius. |"), "{md}");
        assert!(md.contains("Shown when `mode` = `bedded`."));
        assert!(md.contains("**Bedded ledge** (`ledge`)"));
        assert!(md.contains("v1 -> v2: renamed `size` to `radius`"));
    }

    #[test]
    fn fhda_interface_binds_and_cooks_asset() {
        let asset = lift_asset();
        let i = rock_interface();
        assert!(
            i.check_bindings(&asset).is_empty(),
            "{:?}",
            i.check_bindings(&asset)
        );
        let mut broken = i.clone();
        broken
            .params
            .iter_mut()
            .find(|p| p.key == "offset")
            .unwrap()
            .binds = Some("nope".into());
        let d = broken.check_bindings(&asset);
        assert!(d.iter().any(|x| x.code == DiagCode::UnknownBinding));
        assert!(
            d.iter()
                .any(|x| x.code == DiagCode::UnboundAssetParam && x.path == "asset.params.offset")
        );

        let mut geo = GeoDetail::default();
        geo.add_point(bevy_math::Vec3::ZERO);
        let geo = Arc::new(geo);
        let resolved = i
            .resolve(
                None,
                &BTreeMap::from([("offset".into(), ParamValue::Vec3([0.0, 0.0, 2.0]))]),
            )
            .unwrap();
        let mut cache = SopCache::new();
        let (out, _) = i.cook(&asset, &[geo], &resolved, &mut cache).unwrap();
        let p = out.point_position(0);
        assert_eq!([p.x, p.y, p.z], [0.0, 0.0, 2.0]);
        // Empty geometry violates the port expectation and never cooks.
        let err = i
            .cook(
                &asset,
                &[Arc::new(GeoDetail::default())],
                &resolved,
                &mut cache,
            )
            .unwrap_err();
        assert!(
            matches!(err, FhdaInterfaceError::Invalid(d) if d[0].code == DiagCode::GeometryMismatch)
        );
        let err = i.cook(&asset, &[], &resolved, &mut cache).unwrap_err();
        assert!(
            matches!(err, FhdaInterfaceError::Invalid(d) if d[0].code == DiagCode::MissingInput)
        );
    }
}
