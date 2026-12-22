//! `Mudcrab` / `OpenMW`-Style Load-Order Mod-Overlay Virtual Filesystem (`MPL-2.0`).
//!
//! Stacks ordered [`ModLayer`]s (`base`, `dlc`, `user_mod_1..N`) with deterministic
//! load-order winner resolution for:
//! - Virtual `res://` file payloads (including file replacement and tombstones)
//! - Structured gameplay records supporting full insertion, per-field delta
//!   patching (`override_field` without clobbering untouched fields), field
//!   removal, and `tombstone_delete` (plus re-insertion by higher-priority mods)
//! - Per-record and per-field provenance (`winning_layer_of`, `winning_layer_of_field`)
//! - Deterministic 64-bit FNV-1a load-order digest for multiplayer/save parity checks.

use foreplay_ir::IrValue;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0100_0000_01b3;

/// Errors returned by [`ModLayer`] and [`ModOverlayVfs`] operations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ModVfsError {
    #[error("mod layer name cannot be empty")]
    EmptyLayerName,
    #[error("duplicate mod layer name `{0}`")]
    DuplicateLayer(String),
    #[error("mod layer `{0}` not found")]
    LayerNotFound(String),
    #[error("layer insertion index {index} out of bounds (len={len})")]
    IndexOutOfBounds { index: usize, len: usize },
    #[error("invalid virtual `res://` path `{0}`")]
    InvalidVirtualPath(String),
}

/// Normalizes a virtual `res://` path, rejecting traversal (`..`) and foreign schemes.
pub fn normalize_res_path(raw: &str) -> Result<String, ModVfsError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ModVfsError::InvalidVirtualPath(raw.to_owned()));
    }

    let body = if let Some(after_scheme) = trimmed.strip_prefix("res://") {
        after_scheme
    } else if trimmed.contains("://") {
        return Err(ModVfsError::InvalidVirtualPath(raw.to_owned()));
    } else {
        trimmed
    };

    let normalized_slashes = body.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for seg in normalized_slashes.split('/') {
        match seg {
            "" | "." => {}
            ".." => return Err(ModVfsError::InvalidVirtualPath(raw.to_owned())),
            other => parts.push(other),
        }
    }

    if parts.is_empty() {
        return Err(ModVfsError::InvalidVirtualPath(raw.to_owned()));
    }

    Ok(format!("res://{}", parts.join("/")))
}

/// Overlay action for a virtual `res://` file inside a [`ModLayer`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileOverlayEntry {
    /// File bytes provided or overridden by this layer.
    Present(Vec<u8>),
    /// Tombstone deleting/hiding any lower-priority definition of this path.
    Tombstone,
}

/// Ordered record mutation inside a [`ModLayer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecordMutation {
    /// Inserts or fully replaces a record (also resurrects a previously tombstoned record).
    Insert {
        kind: String,
        fields: BTreeMap<String, IrValue>,
    },
    /// Delta-patches a single field on an active record without replacing untouched fields.
    OverrideField { field: String, value: IrValue },
    /// Delta-removes a single field from an active record.
    RemoveField { field: String },
    /// Deletes a record so lower-priority definitions are hidden unless re-inserted later.
    TombstoneDelete,
}

/// Single ordered mod layer (`base`, `dlc`, `user_mod_1..N`) in a [`ModOverlayVfs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModLayer {
    pub name: String,
    pub enabled: bool,
    pub files: BTreeMap<String, FileOverlayEntry>,
    pub record_ops: BTreeMap<String, Vec<RecordMutation>>,
}

impl ModLayer {
    /// Creates an enabled [`ModLayer`] with the given name.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            enabled: true,
            files: BTreeMap::new(),
            record_ops: BTreeMap::new(),
        }
    }

    /// Sets whether this layer participates in overlay resolution.
    #[must_use]
    pub fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Inserts or replaces a virtual `res://` file payload in this layer.
    pub fn insert_file(&mut self, res_path: &str, bytes: Vec<u8>) -> Result<(), ModVfsError> {
        let key = normalize_res_path(res_path)?;
        self.files.insert(key, FileOverlayEntry::Present(bytes));
        Ok(())
    }

    /// Tombstones (deletes) a virtual `res://` file in this layer.
    pub fn tombstone_delete_file(&mut self, res_path: &str) -> Result<(), ModVfsError> {
        let key = normalize_res_path(res_path)?;
        self.files.insert(key, FileOverlayEntry::Tombstone);
        Ok(())
    }

    /// Inserts (or fully defines) a structured gameplay record in this layer.
    pub fn insert_record(
        &mut self,
        record_id: impl Into<String>,
        kind: impl Into<String>,
        fields: BTreeMap<String, IrValue>,
    ) {
        self.record_ops
            .entry(record_id.into())
            .or_default()
            .push(RecordMutation::Insert {
                kind: kind.into(),
                fields,
            });
    }

    /// Delta-overrides a single field on `record_id` without touching other fields.
    pub fn override_field(
        &mut self,
        record_id: impl Into<String>,
        field: impl Into<String>,
        value: IrValue,
    ) {
        self.record_ops
            .entry(record_id.into())
            .or_default()
            .push(RecordMutation::OverrideField {
                field: field.into(),
                value,
            });
    }

    /// Delta-removes a single field from `record_id`.
    pub fn remove_field(&mut self, record_id: impl Into<String>, field: impl Into<String>) {
        self.record_ops
            .entry(record_id.into())
            .or_default()
            .push(RecordMutation::RemoveField {
                field: field.into(),
            });
    }

    /// Marks `record_id` as deleted via a tombstone in this layer.
    pub fn tombstone_delete(&mut self, record_id: impl Into<String>) {
        self.record_ops
            .entry(record_id.into())
            .or_default()
            .push(RecordMutation::TombstoneDelete);
    }
}

/// Resolved gameplay record merged across all enabled mod layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedModRecord {
    pub id: String,
    pub kind: String,
    pub fields: BTreeMap<String, IrValue>,
    /// Highest-priority enabled layer that inserted or mutated this live record.
    pub winning_layer: String,
    /// Per-field provenance mapping each field name to the layer that set its winning value.
    pub field_origins: BTreeMap<String, String>,
}

/// Detailed resolution status for a structured gameplay record.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecordOverlayStatus {
    /// Never defined in any enabled layer.
    Missing,
    /// Active after applying inserts and delta overrides in load order.
    Active(ResolvedModRecord),
    /// Deleted by a tombstone in `deleted_by_layer` (and not re-inserted afterwards).
    Tombstoned { deleted_by_layer: String },
}

/// Detailed resolution status for a virtual `res://` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileOverlayStatus<'a> {
    /// Not defined in any enabled layer.
    Missing,
    /// Active file payload supplied by `winning_layer`.
    Present {
        bytes: &'a [u8],
        winning_layer: &'a str,
    },
    /// Hidden/deleted by a tombstone in `deleted_by_layer`.
    Tombstoned { deleted_by_layer: &'a str },
}

/// Ordered `Mudcrab` / `OpenMW` Mod-Overlay Virtual Filesystem.
///
/// Layers are stacked in ascending priority order (`0` = lowest, e.g. `base`;
/// `len - 1` = highest, e.g. `user_mod_N`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModOverlayVfs {
    layers: Vec<ModLayer>,
}

impl ModOverlayVfs {
    /// Creates an empty [`ModOverlayVfs`].
    #[must_use]
    pub fn new() -> Self {
        Self { layers: Vec::new() }
    }

    /// Constructs a [`ModOverlayVfs`] from an ordered sequence of layers (`base`, `dlc`, `user_mod_1..N`).
    pub fn from_layers(layers: impl IntoIterator<Item = ModLayer>) -> Result<Self, ModVfsError> {
        let mut vfs = Self::new();
        for layer in layers {
            vfs.push_layer(layer)?;
        }
        Ok(vfs)
    }

    /// Appends a higher-priority layer to the top of the load order.
    pub fn push_layer(&mut self, layer: ModLayer) -> Result<(), ModVfsError> {
        self.validate_new_layer(&layer)?;
        self.layers.push(layer);
        Ok(())
    }

    /// Inserts a layer at `index` in the load order (`0` = lowest priority).
    pub fn insert_layer(&mut self, index: usize, layer: ModLayer) -> Result<(), ModVfsError> {
        if index > self.layers.len() {
            return Err(ModVfsError::IndexOutOfBounds {
                index,
                len: self.layers.len(),
            });
        }
        self.validate_new_layer(&layer)?;
        self.layers.insert(index, layer);
        Ok(())
    }

    fn validate_new_layer(&self, layer: &ModLayer) -> Result<(), ModVfsError> {
        if layer.name.trim().is_empty() {
            return Err(ModVfsError::EmptyLayerName);
        }
        if self
            .layers
            .iter()
            .any(|existing| existing.name == layer.name)
        {
            return Err(ModVfsError::DuplicateLayer(layer.name.clone()));
        }
        Ok(())
    }

    /// Returns ordered layers from lowest to highest priority.
    #[must_use]
    pub fn layers(&self) -> &[ModLayer] {
        &self.layers
    }

    /// Looks up a layer by name.
    #[must_use]
    pub fn layer(&self, name: &str) -> Option<&ModLayer> {
        self.layers.iter().find(|l| l.name == name)
    }

    /// Looks up a mutable layer by name.
    pub fn layer_mut(&mut self, name: &str) -> Option<&mut ModLayer> {
        self.layers.iter_mut().find(|l| l.name == name)
    }

    fn layer_mut_or_err(&mut self, name: &str) -> Result<&mut ModLayer, ModVfsError> {
        self.layer_mut(name)
            .ok_or_else(|| ModVfsError::LayerNotFound(name.to_owned()))
    }

    /// Enables or disables a layer without removing it from the load order.
    pub fn set_layer_enabled(&mut self, name: &str, enabled: bool) -> Result<(), ModVfsError> {
        let layer = self.layer_mut_or_err(name)?;
        layer.enabled = enabled;
        Ok(())
    }

    /// Moves an existing layer to `new_index` in the load order.
    pub fn move_layer(&mut self, name: &str, new_index: usize) -> Result<(), ModVfsError> {
        if new_index >= self.layers.len() {
            return Err(ModVfsError::IndexOutOfBounds {
                index: new_index,
                len: self.layers.len(),
            });
        }
        let old_index = self
            .layers
            .iter()
            .position(|l| l.name == name)
            .ok_or_else(|| ModVfsError::LayerNotFound(name.to_owned()))?;
        let layer = self.layers.remove(old_index);
        self.layers.insert(new_index, layer);
        Ok(())
    }

    /// Inserts or replaces a virtual `res://` file in `layer_name`.
    pub fn insert_file(
        &mut self,
        layer_name: &str,
        res_path: &str,
        bytes: Vec<u8>,
    ) -> Result<(), ModVfsError> {
        self.layer_mut_or_err(layer_name)?
            .insert_file(res_path, bytes)
    }

    /// Tombstones (deletes) a virtual `res://` file in `layer_name`.
    pub fn tombstone_delete_file(
        &mut self,
        layer_name: &str,
        res_path: &str,
    ) -> Result<(), ModVfsError> {
        self.layer_mut_or_err(layer_name)?
            .tombstone_delete_file(res_path)
    }

    /// Inserts a structured gameplay record into `layer_name`.
    pub fn insert_record(
        &mut self,
        layer_name: &str,
        record_id: impl Into<String>,
        kind: impl Into<String>,
        fields: BTreeMap<String, IrValue>,
    ) -> Result<(), ModVfsError> {
        self.layer_mut_or_err(layer_name)?
            .insert_record(record_id, kind, fields);
        Ok(())
    }

    /// Delta-patches a single field on `record_id` in `layer_name` without replacing untouched fields.
    pub fn override_field(
        &mut self,
        layer_name: &str,
        record_id: impl Into<String>,
        field: impl Into<String>,
        value: IrValue,
    ) -> Result<(), ModVfsError> {
        self.layer_mut_or_err(layer_name)?
            .override_field(record_id, field, value);
        Ok(())
    }

    /// Delta-removes a single field on `record_id` in `layer_name`.
    pub fn remove_field(
        &mut self,
        layer_name: &str,
        record_id: impl Into<String>,
        field: impl Into<String>,
    ) -> Result<(), ModVfsError> {
        self.layer_mut_or_err(layer_name)?
            .remove_field(record_id, field);
        Ok(())
    }

    /// Deletes `record_id` via tombstone in `layer_name`.
    pub fn tombstone_delete(
        &mut self,
        layer_name: &str,
        record_id: impl Into<String>,
    ) -> Result<(), ModVfsError> {
        self.layer_mut_or_err(layer_name)?
            .tombstone_delete(record_id);
        Ok(())
    }

    /// Resolves a virtual `res://` file payload using load-order winner semantics.
    #[must_use]
    pub fn resolve_file(&self, res_path: &str) -> Option<&[u8]> {
        match self.file_status(res_path).ok()? {
            FileOverlayStatus::Present { bytes, .. } => Some(bytes),
            FileOverlayStatus::Tombstoned { .. } | FileOverlayStatus::Missing => None,
        }
    }

    /// Returns detailed file resolution status (present, tombstoned, or missing).
    pub fn file_status(&self, res_path: &str) -> Result<FileOverlayStatus<'_>, ModVfsError> {
        let key = normalize_res_path(res_path)?;
        for layer in self.layers.iter().rev() {
            if !layer.enabled {
                continue;
            }
            if let Some(entry) = layer.files.get(&key) {
                return Ok(match entry {
                    FileOverlayEntry::Present(bytes) => FileOverlayStatus::Present {
                        bytes: bytes.as_slice(),
                        winning_layer: layer.name.as_str(),
                    },
                    FileOverlayEntry::Tombstone => FileOverlayStatus::Tombstoned {
                        deleted_by_layer: layer.name.as_str(),
                    },
                });
            }
        }
        Ok(FileOverlayStatus::Missing)
    }

    /// Returns the winning enabled layer name for a virtual `res://` file, or `None` if missing/tombstoned.
    #[must_use]
    pub fn winning_layer_of_file(&self, res_path: &str) -> Option<&str> {
        match self.file_status(res_path).ok()? {
            FileOverlayStatus::Present { winning_layer, .. } => Some(winning_layer),
            FileOverlayStatus::Tombstoned { .. } | FileOverlayStatus::Missing => None,
        }
    }

    /// Lists all active (non-tombstoned) virtual `res://` files sorted deterministically
    /// along with their winning layer name.
    #[must_use]
    pub fn list_active_files(&self) -> Vec<(String, &str)> {
        let mut all_paths = BTreeSet::new();
        for layer in &self.layers {
            if layer.enabled {
                for path in layer.files.keys() {
                    all_paths.insert(path.clone());
                }
            }
        }

        let mut out = Vec::new();
        for path in all_paths {
            if let Some(winner) = self.winning_layer_of_file(&path) {
                out.push((path, winner));
            }
        }
        out
    }

    /// Resolves a structured gameplay record by applying inserts, delta field overrides,
    /// field removals, and tombstones across enabled layers in load order.
    #[must_use]
    pub fn resolve_record(&self, record_id: &str) -> Option<ResolvedModRecord> {
        match self.record_status(record_id) {
            RecordOverlayStatus::Active(rec) => Some(rec),
            RecordOverlayStatus::Missing | RecordOverlayStatus::Tombstoned { .. } => None,
        }
    }

    /// Returns detailed status (active, tombstoned, or missing) for `record_id`.
    #[must_use]
    pub fn record_status(&self, record_id: &str) -> RecordOverlayStatus {
        enum State {
            Missing,
            Active {
                kind: String,
                fields: BTreeMap<String, IrValue>,
                field_origins: BTreeMap<String, String>,
                winning_layer: String,
            },
            Tombstoned {
                deleted_by: String,
            },
        }

        let mut state = State::Missing;

        for layer in &self.layers {
            if !layer.enabled {
                continue;
            }
            let Some(ops) = layer.record_ops.get(record_id) else {
                continue;
            };

            for op in ops {
                match op {
                    RecordMutation::Insert { kind, fields } => {
                        let mut field_origins = BTreeMap::new();
                        for key in fields.keys() {
                            field_origins.insert(key.clone(), layer.name.clone());
                        }
                        state = State::Active {
                            kind: kind.clone(),
                            fields: fields.clone(),
                            field_origins,
                            winning_layer: layer.name.clone(),
                        };
                    }
                    RecordMutation::OverrideField { field, value } => {
                        if let State::Active {
                            fields,
                            field_origins,
                            winning_layer,
                            ..
                        } = &mut state
                        {
                            fields.insert(field.clone(), value.clone());
                            field_origins.insert(field.clone(), layer.name.clone());
                            *winning_layer = layer.name.clone();
                        }
                    }
                    RecordMutation::RemoveField { field } => {
                        if let State::Active {
                            fields,
                            field_origins,
                            winning_layer,
                            ..
                        } = &mut state
                            && fields.remove(field).is_some()
                        {
                            field_origins.remove(field);
                            *winning_layer = layer.name.clone();
                        }
                    }
                    RecordMutation::TombstoneDelete => {
                        state = State::Tombstoned {
                            deleted_by: layer.name.clone(),
                        };
                    }
                }
            }
        }

        match state {
            State::Missing => RecordOverlayStatus::Missing,
            State::Tombstoned { deleted_by } => RecordOverlayStatus::Tombstoned {
                deleted_by_layer: deleted_by,
            },
            State::Active {
                kind,
                fields,
                field_origins,
                winning_layer,
            } => RecordOverlayStatus::Active(ResolvedModRecord {
                id: record_id.to_owned(),
                kind,
                fields,
                winning_layer,
                field_origins,
            }),
        }
    }

    /// Lists all active (non-tombstoned) resolved gameplay records in deterministic ID order.
    #[must_use]
    pub fn list_active_records(&self) -> Vec<ResolvedModRecord> {
        let mut all_ids = BTreeSet::new();
        for layer in &self.layers {
            if layer.enabled {
                for id in layer.record_ops.keys() {
                    all_ids.insert(id.as_str());
                }
            }
        }

        let mut out = Vec::new();
        for id in all_ids {
            if let Some(rec) = self.resolve_record(id) {
                out.push(rec);
            }
        }
        out
    }

    /// Returns the winning layer name for a live record `record_id`, or `None` if missing/tombstoned.
    #[must_use]
    pub fn winning_layer_of_record(&self, record_id: &str) -> Option<&str> {
        let mut winning_idx: Option<usize> = None;

        for (idx, layer) in self.layers.iter().enumerate() {
            if !layer.enabled {
                continue;
            }
            let Some(ops) = layer.record_ops.get(record_id) else {
                continue;
            };
            for op in ops {
                match op {
                    RecordMutation::Insert { .. } => {
                        winning_idx = Some(idx);
                    }
                    RecordMutation::OverrideField { .. } => {
                        if winning_idx.is_some() {
                            winning_idx = Some(idx);
                        }
                    }
                    RecordMutation::RemoveField { .. } => {
                        if winning_idx.is_some() {
                            winning_idx = Some(idx);
                        }
                    }
                    RecordMutation::TombstoneDelete => {
                        winning_idx = None;
                    }
                }
            }
        }

        winning_idx.map(|idx| self.layers[idx].name.as_str())
    }

    /// Returns the winning layer name for a specific `field` inside live `record_id`.
    #[must_use]
    pub fn winning_layer_of_field(&self, record_id: &str, field: &str) -> Option<&str> {
        let mut record_alive = false;
        let mut field_winner_idx: Option<usize> = None;

        for (idx, layer) in self.layers.iter().enumerate() {
            if !layer.enabled {
                continue;
            }
            let Some(ops) = layer.record_ops.get(record_id) else {
                continue;
            };
            for op in ops {
                match op {
                    RecordMutation::Insert { fields, .. } => {
                        record_alive = true;
                        field_winner_idx = fields.contains_key(field).then_some(idx);
                    }
                    RecordMutation::OverrideField { field: f, .. }
                        if record_alive && f == field =>
                    {
                        field_winner_idx = Some(idx);
                    }
                    RecordMutation::RemoveField { field: f } if record_alive && f == field => {
                        field_winner_idx = None;
                    }
                    RecordMutation::TombstoneDelete => {
                        record_alive = false;
                        field_winner_idx = None;
                    }
                    _ => {}
                }
            }
        }

        field_winner_idx.map(|idx| self.layers[idx].name.as_str())
    }

    /// Returns the winning enabled layer name for either a `res://` virtual path or a record ID.
    #[must_use]
    pub fn winning_layer_of(&self, target: &str) -> Option<&str> {
        if target.trim_start().starts_with("res://") {
            return self.winning_layer_of_file(target);
        }
        self.winning_layer_of_record(target)
            .or_else(|| self.winning_layer_of_file(target))
    }

    /// Computes a deterministic 64-bit FNV-1a digest over the full ordered mod stack
    /// (layer names, enabled flags, virtual file payloads/tombstones, and record mutations).
    #[must_use]
    pub fn load_order_digest(&self) -> u64 {
        let mut hasher = Fnv1a64::new();
        hasher.write_usize(self.layers.len());
        for layer in &self.layers {
            hasher.write_str(&layer.name);
            hasher.write_u8(u8::from(layer.enabled));
            if !layer.enabled {
                continue;
            }
            hasher.write_usize(layer.files.len());
            for (path, entry) in &layer.files {
                hasher.write_str(path);
                match entry {
                    FileOverlayEntry::Present(bytes) => {
                        hasher.write_u8(1);
                        hasher.write_usize(bytes.len());
                        hasher.write_bytes(bytes);
                    }
                    FileOverlayEntry::Tombstone => {
                        hasher.write_u8(2);
                    }
                }
            }

            hasher.write_usize(layer.record_ops.len());
            for (rec_id, ops) in &layer.record_ops {
                hasher.write_str(rec_id);
                hasher.write_usize(ops.len());
                for op in ops {
                    match op {
                        RecordMutation::Insert { kind, fields } => {
                            hasher.write_u8(1);
                            hasher.write_str(kind);
                            hasher.write_usize(fields.len());
                            for (k, v) in fields {
                                hasher.write_str(k);
                                hash_ir_value(&mut hasher, v);
                            }
                        }
                        RecordMutation::OverrideField { field, value } => {
                            hasher.write_u8(2);
                            hasher.write_str(field);
                            hash_ir_value(&mut hasher, value);
                        }
                        RecordMutation::RemoveField { field } => {
                            hasher.write_u8(3);
                            hasher.write_str(field);
                        }
                        RecordMutation::TombstoneDelete => {
                            hasher.write_u8(4);
                        }
                    }
                }
            }
        }
        hasher.finish()
    }

    /// Computes [`Self::load_order_digest`] formatted as 16 lowercase hex characters.
    #[must_use]
    pub fn load_order_digest_hex(&self) -> String {
        format!("{:016x}", self.load_order_digest())
    }
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    fn new() -> Self {
        Self(FNV1A_OFFSET_BASIS)
    }

    fn write_u8(&mut self, b: u8) {
        self.0 ^= u64::from(b);
        self.0 = self.0.wrapping_mul(FNV1A_PRIME);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }

    fn write_usize(&mut self, n: usize) {
        self.write_bytes(&(n as u64).to_le_bytes());
    }

    fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.write_bytes(s.as_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        let canonical = if v == 0.0 { 0.0f32 } else { v };
        self.write_bytes(&canonical.to_le_bytes());
    }

    fn write_f64(&mut self, v: f64) {
        let canonical = if v == 0.0 { 0.0f64 } else { v };
        self.write_bytes(&canonical.to_le_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn hash_ir_value(h: &mut Fnv1a64, val: &IrValue) {
    match val {
        IrValue::Nil => h.write_u8(0),
        IrValue::Bool(b) => {
            h.write_u8(1);
            h.write_u8(u8::from(*b));
        }
        IrValue::I64(i) => {
            h.write_u8(2);
            h.write_bytes(&i.to_le_bytes());
        }
        IrValue::F64(f) => {
            h.write_u8(3);
            h.write_f64(*f);
        }
        IrValue::String(s) => {
            h.write_u8(4);
            h.write_str(s);
        }
        IrValue::Vec2(v) => {
            h.write_u8(5);
            for &x in v {
                h.write_f32(x);
            }
        }
        IrValue::Vec3(v) => {
            h.write_u8(6);
            for &x in v {
                h.write_f32(x);
            }
        }
        IrValue::Quat(q) => {
            h.write_u8(7);
            for &x in q {
                h.write_f32(x);
            }
        }
        IrValue::Color(c) => {
            h.write_u8(8);
            for &x in c {
                h.write_f32(x);
            }
        }
        IrValue::NodePath(p) => {
            h.write_u8(9);
            h.write_str(p);
        }
        IrValue::ResourcePath(p) => {
            h.write_u8(10);
            h.write_str(p);
        }
        IrValue::Array(items) => {
            h.write_u8(11);
            h.write_usize(items.len());
            for item in items {
                hash_ir_value(h, item);
            }
        }
        IrValue::Map(map) => {
            h.write_u8(12);
            h.write_usize(map.len());
            for (k, v) in map {
                h.write_str(k);
                hash_ir_value(h, v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn three_layer_base_dlc_user_mod_delta_overrides_and_tombstones() {
        let mut base = ModLayer::new("base");
        base.insert_file("res://textures/iron_sword.png", b"base-tex".to_vec())
            .unwrap();
        base.insert_file("res://audio/slash.ogg", b"base-sfx".to_vec())
            .unwrap();
        base.insert_file("res://scripts/obsolete.gd", b"old".to_vec())
            .unwrap();

        let mut sword_fields = BTreeMap::new();
        sword_fields.insert("damage".to_owned(), IrValue::I64(10));
        sword_fields.insert("weight".to_owned(), IrValue::F64(4.5));
        sword_fields.insert("value".to_owned(), IrValue::I64(25));
        sword_fields.insert(
            "mesh".to_owned(),
            IrValue::ResourcePath("res://meshes/iron_sword.glb".to_owned()),
        );
        base.insert_record("weapon:iron_sword", "Weapon", sword_fields);

        let mut wolf_fields = BTreeMap::new();
        wolf_fields.insert("hp".to_owned(), IrValue::I64(80));
        wolf_fields.insert("faction".to_owned(), IrValue::String("wild".to_owned()));
        base.insert_record("npc:timber_wolf", "Creature", wolf_fields);

        let mut dlc = ModLayer::new("dlc");
        dlc.insert_file("res://textures/iron_sword.png", b"dlc-hd-tex".to_vec())
            .unwrap();
        dlc.override_field("weapon:iron_sword", "damage", IrValue::I64(14));
        dlc.tombstone_delete("npc:timber_wolf");

        let mut user_mod = ModLayer::new("user_mod_1");
        user_mod.override_field("weapon:iron_sword", "value", IrValue::I64(60));
        user_mod
            .tombstone_delete_file("res://scripts/obsolete.gd")
            .unwrap();

        let vfs = ModOverlayVfs::from_layers([base, dlc, user_mod])
            .expect("3-layer mod stack should construct");

        // File overlay resolution & winners
        assert_eq!(
            vfs.resolve_file("res://textures/iron_sword.png"),
            Some(b"dlc-hd-tex".as_slice())
        );
        assert_eq!(
            vfs.winning_layer_of("res://textures/iron_sword.png"),
            Some("dlc")
        );
        assert_eq!(
            vfs.resolve_file("res://audio/slash.ogg"),
            Some(b"base-sfx".as_slice())
        );
        assert_eq!(vfs.winning_layer_of("res://audio/slash.ogg"), Some("base"));
        // Tombstoned file is hidden
        assert_eq!(vfs.resolve_file("res://scripts/obsolete.gd"), None);
        assert_eq!(vfs.winning_layer_of("res://scripts/obsolete.gd"), None);
        assert_eq!(
            vfs.file_status("res://scripts/obsolete.gd").unwrap(),
            FileOverlayStatus::Tombstoned {
                deleted_by_layer: "user_mod_1"
            }
        );

        // Record delta-field patching preserves untouched fields from lower layers
        let sword = vfs
            .resolve_record("weapon:iron_sword")
            .expect("sword record should resolve");
        assert_eq!(sword.kind, "Weapon");
        assert_eq!(sword.fields.get("damage"), Some(&IrValue::I64(14)));
        assert_eq!(sword.fields.get("weight"), Some(&IrValue::F64(4.5)));
        assert_eq!(sword.fields.get("value"), Some(&IrValue::I64(60)));
        assert_eq!(
            sword.fields.get("mesh"),
            Some(&IrValue::ResourcePath(
                "res://meshes/iron_sword.glb".to_owned()
            ))
        );
        assert_eq!(sword.winning_layer, "user_mod_1");
        assert_eq!(
            vfs.winning_layer_of("weapon:iron_sword"),
            Some("user_mod_1")
        );
        assert_eq!(
            vfs.winning_layer_of_field("weapon:iron_sword", "damage"),
            Some("dlc")
        );
        assert_eq!(
            vfs.winning_layer_of_field("weapon:iron_sword", "weight"),
            Some("base")
        );
        assert_eq!(
            vfs.winning_layer_of_field("weapon:iron_sword", "value"),
            Some("user_mod_1")
        );

        // Tombstoned record is deleted
        assert!(vfs.resolve_record("npc:timber_wolf").is_none());
        assert_eq!(vfs.winning_layer_of("npc:timber_wolf"), None);
        assert_eq!(
            vfs.record_status("npc:timber_wolf"),
            RecordOverlayStatus::Tombstoned {
                deleted_by_layer: "dlc".to_owned()
            }
        );

        // Higher-priority mod can resurrect a tombstoned record via insert_record
        let mut vfs_resurrected = vfs.clone();
        let mut mod2 = ModLayer::new("user_mod_2");
        let mut boss_wolf = BTreeMap::new();
        boss_wolf.insert("hp".to_owned(), IrValue::I64(250));
        mod2.insert_record("npc:timber_wolf", "BossCreature", boss_wolf);
        vfs_resurrected.push_layer(mod2).unwrap();

        let wolf = vfs_resurrected
            .resolve_record("npc:timber_wolf")
            .expect("re-inserted wolf should resolve");
        assert_eq!(wolf.kind, "BossCreature");
        assert_eq!(wolf.fields.get("hp"), Some(&IrValue::I64(250)));
        assert_eq!(wolf.fields.get("faction"), None);
        assert_eq!(
            vfs_resurrected.winning_layer_of("npc:timber_wolf"),
            Some("user_mod_2")
        );

        // Deterministic FNV-1a digest changes when load order or overrides change
        let digest_a = vfs.load_order_digest();
        let digest_a_hex = vfs.load_order_digest_hex();
        assert_eq!(digest_a_hex.len(), 16);
        assert_eq!(digest_a, vfs.clone().load_order_digest());
        assert_ne!(digest_a, vfs_resurrected.load_order_digest());

        let mut reordered = vfs.clone();
        reordered.move_layer("dlc", 2).unwrap();
        assert_ne!(digest_a, reordered.load_order_digest());
        assert_eq!(
            reordered
                .resolve_record("weapon:iron_sword")
                .unwrap()
                .winning_layer,
            "dlc"
        );

        // Disabling user_mod_1 reverts `value` back to base (25) while keeping dlc `damage` (14)
        let mut disabled_test = vfs.clone();
        disabled_test
            .set_layer_enabled("user_mod_1", false)
            .unwrap();
        let sword_no_user = disabled_test.resolve_record("weapon:iron_sword").unwrap();
        assert_eq!(sword_no_user.fields.get("damage"), Some(&IrValue::I64(14)));
        assert_eq!(sword_no_user.fields.get("value"), Some(&IrValue::I64(25)));
        assert_eq!(sword_no_user.winning_layer, "dlc");

        // Patching a tombstoned record without re-insert must not resurrect it
        disabled_test
            .override_field("user_mod_1", "npc:timber_wolf", "hp", IrValue::I64(999))
            .unwrap();
        disabled_test.set_layer_enabled("user_mod_1", true).unwrap();
        assert!(disabled_test.resolve_record("npc:timber_wolf").is_none());
    }

    #[test]
    fn rejects_traversal_paths_and_duplicate_layers() {
        let mut layer = ModLayer::new("base");
        assert!(matches!(
            layer.insert_file("res://../secrets.bin", vec![1]),
            Err(ModVfsError::InvalidVirtualPath(_))
        ));
        assert!(matches!(
            layer.insert_file("port://rom/file.bin", vec![1]),
            Err(ModVfsError::InvalidVirtualPath(_))
        ));
        assert_eq!(
            normalize_res_path("res:///meshes\\hero.glb").unwrap(),
            "res://meshes/hero.glb"
        );

        let mut vfs = ModOverlayVfs::new();
        vfs.push_layer(ModLayer::new("base")).unwrap();
        assert!(matches!(
            vfs.push_layer(ModLayer::new("base")),
            Err(ModVfsError::DuplicateLayer(_))
        ));
    }
}
